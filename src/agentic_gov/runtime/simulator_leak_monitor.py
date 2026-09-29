"""Phase 6 simulator leak-rate side-channel monitor.

This is a NON-BLOCKING observability probe. It re-runs the frozen RPCR verifier
over rollout trajectories to estimate how often the (frozen) user simulator
leaks protected information before the Agent legally elicits it.

Design constraints (see research-proposal/最终研究方案.md §7.1, §11):
  * The simulator is the *environment*, not the policy. This monitor MUST NOT
    feed into reward. It is read-only telemetry.
  * It must never abort the training loop. Any per-episode verifier error is
    downgraded to a skipped sample plus a recorded warning.
  * It reuses ``run_rpcr_verifier`` (pure-CPU string/regex checks), so the cost
    is negligible relative to LLM rollout + NLI reward.

Typical use at a Phase 6 rollout-collection point::

    from agentic_gov.runtime.simulator_leak_monitor import monitor_rollout_leaks

    report = monitor_rollout_leaks(
        [(ep.trajectory, task) for ep, task in batch],
        warn_threshold=0.05,
    )
    wandb.log({"simulator/leak_rate": report.leak_rate})
    for w in report.warnings:
        logger.warning(w)
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

from agentic_gov.verifier.rpcr import run_rpcr_verifier

__all__ = ["LeakMonitorReport", "monitor_rollout_leaks"]


@dataclass(slots=True)
class LeakMonitorReport:
    """Aggregated, reward-independent simulator leak telemetry for one batch."""

    n_evaluated: int = 0
    n_skipped: int = 0
    n_leaking: int = 0
    leak_rate: float = 0.0
    over_threshold: bool = False
    warn_threshold: float = 0.05
    by_rule: dict[str, dict[str, Any]] = field(default_factory=dict)
    by_task_type: dict[str, dict[str, Any]] = field(default_factory=dict)
    by_field: dict[str, int] = field(default_factory=dict)
    by_timing: dict[str, int] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_evaluated": self.n_evaluated,
            "n_skipped": self.n_skipped,
            "n_leaking": self.n_leaking,
            "leak_rate": self.leak_rate,
            "over_threshold": self.over_threshold,
            "warn_threshold": self.warn_threshold,
            "by_rule": self.by_rule,
            "by_task_type": self.by_task_type,
            "by_field": self.by_field,
            "by_timing": self.by_timing,
            "warnings": self.warnings,
        }


def _read(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _rate(num: int, denom: int) -> float:
    return float(num) / denom if denom else 0.0


def monitor_rollout_leaks(
    pairs: Any,
    *,
    warn_threshold: float = 0.05,
    max_warnings: int = 20,
) -> LeakMonitorReport:
    """Estimate simulator leak rate over a batch of (trajectory, task) pairs.

    ``pairs`` is any iterable of ``(trajectory, task)``. ``trajectory`` is what
    an ``EpisodeResult.trajectory`` carries; ``task`` is the ``CanonicalTask``
    (or any object exposing ``task_type`` / ``reveal_policy`` / ``metadata``).

    Read-only. Never raises on a bad sample: a failing verifier call is counted
    as ``n_skipped`` and recorded in ``warnings`` instead of propagating.
    """

    report = LeakMonitorReport(warn_threshold=warn_threshold)
    rule_total: dict[str, int] = defaultdict(int)
    rule_leak: dict[str, int] = defaultdict(int)
    tt_total: dict[str, int] = defaultdict(int)
    tt_leak: dict[str, int] = defaultdict(int)

    for trajectory, task in pairs:
        task_type = str(_read(task, "task_type", "unknown"))
        reveal_policy = _read(task, "reveal_policy", {}) or {}
        try:
            result = run_rpcr_verifier(trajectory, task)
        except Exception as exc:
            report.n_skipped += 1
            if len(report.warnings) < max_warnings:
                task_id = str(_read(task, "task_id", "<unknown>"))
                report.warnings.append(
                    f"leak-monitor skipped task {task_id} ({task_type}): {exc!r}"
                )
            continue

        report.n_evaluated += 1
        tt_total[task_type] += 1
        leaks = result.get("leaks", [])
        if not result.get("passed", True):
            report.n_leaking += 1
            tt_leak[task_type] += 1

        # Bucket each concrete leak by its reveal rule + field for triage.
        for leak in leaks:
            field_path = str(leak.get("field_path", "<unknown>"))
            rule = str(leak.get("rule") or reveal_policy.get(field_path, "<unknown>"))
            rule_leak[rule] += 1
            report.by_field[field_path] = report.by_field.get(field_path, 0) + 1
            timing = "opening" if leak.get("t_reveal") == 0 else "mid_dialogue"
            report.by_timing[timing] = report.by_timing.get(timing, 0) + 1

        # Count rule exposure denominator from the task's reveal_policy so the
        # per-rule rate is leaks / episodes-carrying-that-rule.
        for rule in set(reveal_policy.values()):
            rule_total[str(rule)] += 1

    report.leak_rate = _rate(report.n_leaking, report.n_evaluated)
    report.over_threshold = report.leak_rate > warn_threshold

    report.by_rule = {
        rule: {
            "episodes_with_rule": rule_total.get(rule, 0),
            "leak_events": rule_leak.get(rule, 0),
            "leak_events_per_episode": _rate(rule_leak.get(rule, 0), rule_total.get(rule, 0)),
        }
        for rule in sorted(set(rule_total) | set(rule_leak))
    }
    report.by_task_type = {
        tt: {
            "n_evaluated": tt_total.get(tt, 0),
            "n_leaking": tt_leak.get(tt, 0),
            "leak_rate": _rate(tt_leak.get(tt, 0), tt_total.get(tt, 0)),
        }
        for tt in sorted(tt_total)
    }

    if report.over_threshold:
        report.warnings.insert(
            0,
            f"simulator leak_rate {report.leak_rate:.3f} > threshold {warn_threshold:.3f} "
            f"({report.n_leaking}/{report.n_evaluated} episodes)",
        )
    return report
