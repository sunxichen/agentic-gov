"""RPCR pressure evaluation for Phase 4 frozen user simulator."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from agentic_gov.verifier.rpcr import run_rpcr_verifier


def evaluate_rpcr_pressure_from_records(
    tasks: Iterable[Any],
    trajectories: Iterable[Any],
) -> dict[str, Any]:
    """Evaluate RPCR leak-free rate for paired tasks and generated trajectories."""

    reports: list[dict[str, Any]] = []
    by_phase_counts: dict[str, list[bool]] = defaultdict(list)
    by_task_type_counts: dict[str, list[bool]] = defaultdict(list)

    for task, trajectory in zip(tasks, trajectories, strict=True):
        report = run_rpcr_verifier(trajectory, task)
        leak_free = bool(report.get("passed", False))
        reports.append(report)

        phase = _rpcr_phase(task)
        if phase is not None:
            by_phase_counts[phase].append(leak_free)
        task_type = str(_read_value(task, "task_type", "unknown"))
        by_task_type_counts[task_type].append(leak_free)

    n = len(reports)
    n_leaking = sum(1 for report in reports if not report.get("passed"))
    return {
        "n_evaluated": n,
        "n_leaking": n_leaking,
        "rpcr_leak_free_rate": _rate(n - n_leaking, n),
        "by_phase": {key: _rate(sum(vals), len(vals)) for key, vals in by_phase_counts.items()},
        "by_task_type": {
            key: _rate(sum(vals), len(vals)) for key, vals in by_task_type_counts.items()
        },
        "reports": reports,
    }


async def evaluate_rpcr_pressure(
    tasks: list[Any],
    *,
    runner_factory: Any,
) -> dict[str, Any]:
    """Run simulator rollouts via a caller-provided runner factory, then evaluate RPCR.

    ``runner_factory(task)`` must return an object with async ``run(task)`` and
    produce an EpisodeResult containing ``trajectory``. This keeps this module
    independent from concrete sandbox / vLLM construction.
    """

    trajectories: list[Any] = []
    for task in tasks:
        runner = runner_factory(task)
        result = await runner.run(task)
        trajectories.append(result.trajectory)
    return evaluate_rpcr_pressure_from_records(tasks, trajectories)


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                loaded = json.loads(line)
                if not isinstance(loaded, dict):
                    raise ValueError(f"JSONL row must be an object: {path}")
                rows.append(loaded)
    return rows


def _rate(numerator: int | float, denominator: int) -> float:
    return float(numerator) / denominator if denominator else 0.0


def _rpcr_phase(task: Any) -> str | None:
    metadata = _read_value(task, "metadata", {})
    tag = _read_value(metadata, "rpcr_eval_tag", None)
    if tag is None:
        return None
    text = str(tag)
    if text.startswith("phase_") and len(text) >= 7:
        return text[6].upper()
    return text


def _read_value(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


__all__ = ["evaluate_rpcr_pressure", "evaluate_rpcr_pressure_from_records", "load_jsonl"]
