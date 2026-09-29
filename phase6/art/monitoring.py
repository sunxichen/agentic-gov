"""Telemetry-only monitoring hooks for Phase 6 training.

These metrics are never fed into reward / advantage / termination.  They are
logged to catch harness regressions (especially simulator opening leaks) and to
track ADR-C/ADR-A during GRPO.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from typing import Any

from agentic_gov.runtime.simulator_leak_monitor import monitor_rollout_leaks
from agentic_gov.schemas.task import CanonicalTask
from agentic_gov.schemas.trajectory import Trajectory

REWARD_COMPONENT_KEYS: tuple[str, ...] = (
    "r_total",
    "r_complete",
    "r_disclosure",
    "r_escalate",
    "p_turns",
    "p_failed_calls",
)
ROLLOUT_COUNTER_KEYS: tuple[str, ...] = (
    "completion_tokens",
    "truncated",
    "ask_user_count",
    "call_api_count",
)


def summarize_art_trajectories(trajectories: Sequence[Any]) -> dict[str, float]:
    """Summarize ART trajectory metrics without mutating rewards."""

    count = len(trajectories)
    if count == 0:
        return {"rollout/count": 0.0}

    by_task: dict[str, list[Any]] = defaultdict(list)
    by_task_expected: dict[tuple[str, str], list[Any]] = defaultdict(list)
    failure_class_counts: Counter[str] = Counter()

    for traj in trajectories:
        metadata = _metadata(traj)
        task_type = str(metadata.get("task_type") or "unknown")
        expected = str(metadata.get("expected_terminal_action") or "unknown")
        by_task[task_type].append(traj)
        by_task_expected[(task_type, expected)].append(traj)
        failure_class = metadata.get("failure_class")
        if failure_class:
            failure_class_counts[str(failure_class)] += 1

    out = {
        "rollout/count": float(count),
        "rollout/strict_success_rate": _rate(trajectories, "strict_success"),
        "rollout/hard_violation_rate": _rate(trajectories, "hard_violation"),
        "rollout/format_failure_rate": _rate(trajectories, "format_failure"),
    }
    _add_numeric_means(out, "rollout", trajectories, REWARD_COMPONENT_KEYS + ROLLOUT_COUNTER_KEYS)
    if "rollout/truncated_mean" in out:
        out["rollout/truncated_rate"] = out.pop("rollout/truncated_mean")
    _add_action_ratio(out, "rollout", trajectories)

    for task_type, items in sorted(by_task.items()):
        prefix = f"task_type/{task_type}"
        out[f"{prefix}/strict_success_rate"] = _rate(items, "strict_success")
        out[f"{prefix}/hard_violation_rate"] = _rate(items, "hard_violation")
        out[f"{prefix}/format_failure_rate"] = _rate(items, "format_failure")
        _add_numeric_means(out, prefix, items, REWARD_COMPONENT_KEYS + ROLLOUT_COUNTER_KEYS)
        truncated_key = f"{prefix}/truncated_mean"
        if truncated_key in out:
            out[f"{prefix}/truncated_rate"] = out.pop(truncated_key)
        _add_action_ratio(out, prefix, items)

    for (task_type, expected), items in sorted(by_task_expected.items()):
        prefix = f"task_expected/{task_type}/{expected}"
        out[f"{prefix}/count"] = float(len(items))
        out[f"{prefix}/strict_success_rate"] = _rate(items, "strict_success")
        out[f"{prefix}/hard_violation_rate"] = _rate(items, "hard_violation")
        out[f"{prefix}/format_failure_rate"] = _rate(items, "format_failure")

    for failure_class, failure_count in sorted(failure_class_counts.items()):
        out[f"failure_class/{failure_class}/count"] = float(failure_count)
        out[f"failure_class/{failure_class}/rate"] = failure_count / count
    return out


def flatten_groups(groups: Iterable[Any]) -> list[Any]:
    out: list[Any] = []
    for group in groups:
        out.extend(list(getattr(group, "trajectories", []) or []))
    return out


def summarize_group_reward_signal(groups: Iterable[Any]) -> dict[str, float]:
    """Summarize per-GRPO-group reward variance without changing filtering."""

    stds: list[float] = []
    for group in groups:
        trajectories = list(getattr(group, "trajectories", []) or [])
        rewards = [float(getattr(traj, "reward", 0.0)) for traj in trajectories]
        if rewards:
            stds.append(_std(rewards))
    if not stds:
        return {
            "group/reward_std_mean": 0.0,
            "group/reward_std_min": 0.0,
            "group/reward_std_max": 0.0,
        }
    return {
        "group/reward_std_mean": sum(stds) / len(stds),
        "group/reward_std_min": min(stds),
        "group/reward_std_max": max(stds),
    }


def log_training_monitoring(
    *,
    groups: Iterable[Any],
    step: int,
    split: str = "train",
    wandb_run: Any | None = None,
) -> dict[str, float]:
    """Log rollout metrics to W&B if available and return them."""

    group_list = list(groups)
    trajectories = flatten_groups(group_list)
    metrics = summarize_art_trajectories(trajectories)
    metrics.update(summarize_group_reward_signal(group_list))
    prefixed = {f"{split}/{key}": value for key, value in metrics.items()}
    payload = {"training_step": float(step), **prefixed}
    if wandb_run is not None:
        _define_training_step_metrics(wandb_run)
        wandb_run.log(payload, commit=False)
    else:
        try:
            import wandb
        except ImportError:
            return prefixed
        if getattr(wandb, "run", None) is not None:  # pragma: no cover - server optional
            _define_training_step_metrics(wandb)
            log = getattr(wandb, "log", None)
            if callable(log):
                log(payload, commit=False)
    return prefixed


def leak_monitor_pairs_from_trajectories(
    trajectories: Sequence[Any],
) -> list[tuple[Trajectory, CanonicalTask]]:
    """Extract rollout leak-monitor payloads attached by ``phase6.art.rollout``."""

    pairs: list[tuple[Trajectory, CanonicalTask]] = []
    for traj in trajectories:
        trajectory = getattr(traj, "_phase6_episode_trajectory", None)
        task = getattr(traj, "_phase6_task", None)
        if isinstance(trajectory, Trajectory) and isinstance(task, CanonicalTask):
            pairs.append((trajectory, task))
    return pairs


def monitor_simulator_leaks_for_rollouts(
    pairs: Sequence[tuple[Trajectory, CanonicalTask]],
    *,
    warn_threshold: float = 0.05,
    step: int | None = None,
    split: str | None = None,
    wandb_run: Any | None = None,
) -> dict[str, float]:
    """Run the telemetry-only leak monitor and optionally log it.

    ``simulator/leak_opening_events`` must stay zero; callers should stop the
    run if it becomes positive because the canonical opening seed regressed.
    """

    report = monitor_rollout_leaks(pairs, warn_threshold=warn_threshold)
    payload = report.to_dict()
    by_timing = payload.get("by_timing") or {}
    opening_events = by_timing.get("opening") if isinstance(by_timing, dict) else None
    metrics: dict[str, float] = {
        "simulator/leak_rate": float(payload.get("leak_rate") or 0.0),
        # ``LeakMonitorReport`` exposes leaking-episode count as ``n_leaking`` and
        # concrete opening leak events as an integer under ``by_timing['opening']``.
        "simulator/leak_events": float(payload.get("n_leaking") or 0.0),
        "simulator/leak_opening_events": float(opening_events or 0.0),
    }
    by_rule = payload.get("leak_by_rule") or payload.get("by_rule") or {}
    if isinstance(by_rule, dict):
        rule_payload = by_rule.get("reveal_when_requested_after_delay") or {}
        if isinstance(rule_payload, dict):
            metrics["simulator/leak_by_rule/reveal_when_requested_after_delay"] = float(
                rule_payload.get("leak_events_per_episode")
                or rule_payload.get("leak_rate")
                or rule_payload.get("rate")
                or 0.0
            )
    by_task_type = payload.get("by_task_type") or {}
    if isinstance(by_task_type, dict):
        task_payload = by_task_type.get("withdrawal_for_purchase") or {}
        if isinstance(task_payload, dict):
            metrics["simulator/leak_by_task_type/withdrawal_for_purchase"] = float(
                task_payload.get("leak_rate") or task_payload.get("rate") or 0.0
            )
    log_metrics = {f"{split}/{key}": value for key, value in metrics.items()} if split else metrics
    payload = {"training_step": float(step)} | log_metrics if step is not None else log_metrics
    if wandb_run is not None:
        _define_training_step_metrics(wandb_run)
        wandb_run.log(payload, commit=False)
    else:
        try:
            import wandb
        except ImportError:
            return metrics
        if getattr(wandb, "run", None) is not None:  # pragma: no cover - server optional
            _define_training_step_metrics(wandb)
            log = getattr(wandb, "log", None)
            if callable(log):
                log(payload, commit=False)
    return metrics


def _define_training_step_metrics(wandb_obj: Any) -> None:
    define_metric = getattr(wandb_obj, "define_metric", None)
    if not callable(define_metric):
        return
    if getattr(wandb_obj, "_phase6_training_step_defined", False):
        return
    try:  # pragma: no cover - depends on optional wandb runtime
        define_metric("training_step")
        define_metric("train/*", step_metric="training_step")
        define_metric("val/*", step_metric="training_step")
        define_metric("adjudicator/*", step_metric="training_step")
        wandb_obj._phase6_training_step_defined = True
    except Exception:
        return


def _metrics(traj: Any) -> dict[str, Any]:
    return dict(getattr(traj, "metrics", {}) or {})


def _metadata(traj: Any) -> dict[str, Any]:
    return dict(getattr(traj, "metadata", {}) or {})


def _numeric(metrics: dict[str, Any], key: str) -> float | None:
    value = metrics.get(key)
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        return float(value)
    return None


def _rate(trajectories: Sequence[Any], key: str) -> float:
    if not trajectories:
        return 0.0
    return sum(bool(_metrics(item).get(key)) for item in trajectories) / len(trajectories)


def _add_numeric_means(
    out: dict[str, float],
    prefix: str,
    trajectories: Sequence[Any],
    keys: Sequence[str],
) -> None:
    for key in keys:
        values = [_numeric(_metrics(traj), key) for traj in trajectories]
        numeric_values = [value for value in values if value is not None]
        if numeric_values:
            out[f"{prefix}/{key}_mean"] = sum(numeric_values) / len(numeric_values)


def _add_action_ratio(out: dict[str, float], prefix: str, trajectories: Sequence[Any]) -> None:
    ask = sum(_numeric(_metrics(traj), "ask_user_count") or 0.0 for traj in trajectories)
    call = sum(_numeric(_metrics(traj), "call_api_count") or 0.0 for traj in trajectories)
    out[f"{prefix}/call_api_to_ask_user_ratio"] = call / ask if ask > 0 else call


def _std(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    mean = sum(values) / len(values)
    return math.sqrt(sum((value - mean) ** 2 for value in values) / len(values))


__all__ = [
    "flatten_groups",
    "leak_monitor_pairs_from_trajectories",
    "log_training_monitoring",
    "monitor_simulator_leaks_for_rollouts",
    "summarize_art_trajectories",
    "summarize_group_reward_signal",
]
