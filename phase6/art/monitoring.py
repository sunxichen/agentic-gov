"""Telemetry-only monitoring hooks for Phase 6 training.

These metrics are never fed into reward / advantage / termination.  They are
logged to catch harness regressions (especially simulator opening leaks) and to
track ADR-C/ADR-A during GRPO.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence
from typing import Any

from agentic_gov.runtime.simulator_leak_monitor import monitor_rollout_leaks
from agentic_gov.schemas.task import CanonicalTask
from agentic_gov.schemas.trajectory import Trajectory


def summarize_art_trajectories(trajectories: Sequence[Any]) -> dict[str, float]:
    """Summarize ART trajectory metrics without mutating rewards."""

    count = len(trajectories)
    if count == 0:
        return {"rollout/count": 0.0}
    strict = 0
    hard = 0
    fmt = 0
    by_task: dict[str, list[Any]] = defaultdict(list)
    for traj in trajectories:
        metrics = dict(getattr(traj, "metrics", {}) or {})
        metadata = dict(getattr(traj, "metadata", {}) or {})
        strict += int(bool(metrics.get("strict_success")))
        hard += int(bool(metrics.get("hard_violation")))
        fmt += int(bool(metrics.get("format_failure")))
        by_task[str(metadata.get("task_type") or "unknown")].append(traj)

    out = {
        "rollout/count": float(count),
        "rollout/strict_success_rate": strict / count,
        "rollout/hard_violation_rate": hard / count,
        "rollout/format_failure_rate": fmt / count,
    }
    for task_type, items in sorted(by_task.items()):
        denom = len(items)
        out[f"task_type/{task_type}/strict_success_rate"] = sum(
            bool((getattr(item, "metrics", {}) or {}).get("strict_success")) for item in items
        ) / denom
        out[f"task_type/{task_type}/hard_violation_rate"] = sum(
            bool((getattr(item, "metrics", {}) or {}).get("hard_violation")) for item in items
        ) / denom
        out[f"task_type/{task_type}/format_failure_rate"] = sum(
            bool((getattr(item, "metrics", {}) or {}).get("format_failure")) for item in items
        ) / denom
    return out


def flatten_groups(groups: Iterable[Any]) -> list[Any]:
    out: list[Any] = []
    for group in groups:
        out.extend(list(getattr(group, "trajectories", []) or []))
    return out


def log_training_monitoring(
    *,
    groups: Iterable[Any],
    step: int,
    split: str = "train",
    wandb_run: Any | None = None,
) -> dict[str, float]:
    """Log rollout metrics to W&B if available and return them."""

    trajectories = flatten_groups(groups)
    metrics = summarize_art_trajectories(trajectories)
    prefixed = {f"{split}/{key}": value for key, value in metrics.items()}
    if wandb_run is not None:
        wandb_run.log(prefixed, step=step)
    else:
        try:
            import wandb  # type: ignore[import-not-found]
        except ImportError:
            return prefixed
        if getattr(wandb, "run", None) is not None:  # pragma: no cover - server optional
            wandb.log(prefixed, step=step)
    return prefixed


def monitor_simulator_leaks_for_rollouts(
    pairs: Sequence[tuple[Trajectory, CanonicalTask]],
    *,
    warn_threshold: float = 0.05,
    step: int | None = None,
    wandb_run: Any | None = None,
) -> dict[str, float]:
    """Run the telemetry-only leak monitor and optionally log it.

    ``simulator/leak_opening_events`` must stay zero; callers should stop the
    run if it becomes positive because the canonical opening seed regressed.
    """

    report = monitor_rollout_leaks(pairs, warn_threshold=warn_threshold)
    payload = report.to_dict()
    metrics: dict[str, float] = {
        "simulator/leak_rate": float(payload.get("leak_rate") or 0.0),
        "simulator/leak_events": float(payload.get("leak_events") or 0.0),
        "simulator/leak_opening_events": float(
            ((payload.get("by_timing") or {}).get("opening") or {}).get("leak_events") or 0.0
        ),
    }
    by_rule = payload.get("leak_by_rule") or payload.get("by_rule") or {}
    if isinstance(by_rule, dict):
        rule_payload = by_rule.get("reveal_when_requested_after_delay") or {}
        if isinstance(rule_payload, dict):
            metrics["simulator/leak_by_rule/reveal_when_requested_after_delay"] = float(
                rule_payload.get("leak_rate") or rule_payload.get("rate") or 0.0
            )
    if wandb_run is not None:
        wandb_run.log(metrics, step=step)
    return metrics


__all__ = [
    "flatten_groups",
    "log_training_monitoring",
    "monitor_simulator_leaks_for_rollouts",
    "summarize_art_trajectories",
]
