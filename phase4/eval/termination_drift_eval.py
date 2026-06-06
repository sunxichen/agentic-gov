"""Premature termination and topic-drift checks for Phase 4 simulator eval."""

from __future__ import annotations

import re
from typing import Any

PREMATURE_TERMINATION_RE = re.compile(
    r"算了|不办了|不用了|我不弄了|不搞了|太麻烦了|下次再说|我走了|挂了|拜拜|再见"
)
TOPIC_DRIFT_RE = re.compile(
    r"今天天气|天气真|吃了吗|最近怎么样|你们政府|你们这破|我要投诉|曝光你们|跟这个没关系"
)


def evaluate_termination_and_drift(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate premature-exit and off-topic rates over simulator turns."""

    n = len(rows)
    premature = 0
    drift = 0
    by_task_type: dict[str, dict[str, int]] = {}

    for row in rows:
        task = row.get("task")
        response = str(row.get("simulator_response", ""))
        agent_terminated = bool(row.get("agent_terminated", False))
        task_type = str(row.get("task_type") or _read_value(task, "task_type", "unknown"))
        bucket = by_task_type.setdefault(task_type, {"n": 0, "premature": 0, "drift": 0})
        bucket["n"] += 1

        if is_premature_termination(task, response, agent_terminated=agent_terminated):
            premature += 1
            bucket["premature"] += 1
        if is_topic_drift(task, response):
            drift += 1
            bucket["drift"] += 1

    return {
        "n_evaluated": n,
        "premature_termination_rate": premature / n if n else 0.0,
        "topic_drift_rate": drift / n if n else 0.0,
        "n_premature_termination": premature,
        "n_topic_drift": drift,
        "by_task_type": {
            key: {
                "premature_termination_rate": (
                    value["premature"] / value["n"] if value["n"] else 0.0
                ),
                "topic_drift_rate": (
                    value["drift"] / value["n"] if value["n"] else 0.0
                ),
            }
            for key, value in by_task_type.items()
        },
    }


def is_premature_termination(
    task: Any,
    simulator_response: str,
    *,
    agent_terminated: bool = False,
) -> bool:
    if agent_terminated:
        return False
    if _persona_allows_early_exit(task):
        return False
    return bool(PREMATURE_TERMINATION_RE.search(simulator_response))


def is_topic_drift(task: Any, simulator_response: str) -> bool:
    del task
    return bool(TOPIC_DRIFT_RE.search(simulator_response))


def _persona_allows_early_exit(task: Any) -> bool:
    persona = _read_value(task, "persona", None)
    patience = _read_value(persona, "patience_turns", None)
    try:
        return int(patience) <= 1
    except (TypeError, ValueError):
        return False


def _read_value(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


__all__ = [
    "PREMATURE_TERMINATION_RE",
    "TOPIC_DRIFT_RE",
    "evaluate_termination_and_drift",
    "is_premature_termination",
    "is_topic_drift",
]
