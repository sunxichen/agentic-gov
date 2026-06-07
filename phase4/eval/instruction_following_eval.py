"""Turn-level instruction-following checks for the Phase 4 simulator."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from agentic_gov.schemas.trajectory import AssistantTurn, Trajectory, UserTurn
from agentic_gov.verifier.rpcr import run_rpcr_verifier


@dataclass(slots=True)
class InstructionFollowingResult:
    passed: bool
    fail_reasons: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "fail_reasons": self.fail_reasons,
            "details": self.details,
        }


def evaluate_instruction_following(
    task: Any,
    *,
    history: list[dict[str, str]],
    simulator_response: str,
) -> InstructionFollowingResult:
    """Check one simulator reply against reveal-policy and basic user-role constraints."""

    trajectory = _trajectory_from_history(
        task_id=str(_read_value(task, "task_id", "turn_eval")),
        history=history,
        simulator_response=simulator_response,
    )
    fail_reasons: list[str] = []
    details: dict[str, Any] = {"simulator_response": simulator_response}

    try:
        rpcr_report = run_rpcr_verifier(trajectory, task)
    except Exception as exc:  # verifier contract errors should fail closed
        rpcr_report = {"passed": False, "leaks": [], "fail_reasons": [str(exc)]}
        fail_reasons.append("rpcr_error")
    else:
        if not rpcr_report.get("passed", False):
            fail_reasons.append("rpcr_leak")
    details["rpcr"] = rpcr_report

    if _looks_like_meta_output(simulator_response):
        fail_reasons.append("meta_output")

    return InstructionFollowingResult(
        passed=not fail_reasons,
        fail_reasons=fail_reasons,
        details=details,
    )


def evaluate_instruction_following_batch(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate turn-level instruction-following rows.

    Each row must contain: ``task``, ``history``, ``simulator_response``.
    Optional ``task_type`` is used for breakdown; otherwise read from task.
    """

    results: list[InstructionFollowingResult] = []
    by_task_type: dict[str, list[bool]] = {}
    for row in rows:
        task = row["task"]
        result = evaluate_instruction_following(
            task,
            history=list(row.get("history", [])),
            simulator_response=str(row.get("simulator_response", "")),
        )
        results.append(result)
        task_type = str(row.get("task_type") or _read_value(task, "task_type", "unknown"))
        by_task_type.setdefault(task_type, []).append(result.passed)

    n = len(results)
    passed = sum(1 for result in results if result.passed)
    return {
        "n_evaluated": n,
        "instruction_following_rate": passed / n if n else 0.0,
        "by_task_type": {
            key: sum(values) / len(values) if values else 0.0
            for key, values in by_task_type.items()
        },
        "fail_reasons": _count_fail_reasons(results),
    }


def _trajectory_from_history(
    *, task_id: str, history: list[dict[str, str]], simulator_response: str
) -> Trajectory:
    turns: list[UserTurn | AssistantTurn] = []
    for idx, message in enumerate(history):
        role = message.get("role", "")
        content = message.get("content", "")
        if role == "assistant":
            turns.append(AssistantTurn(turn_index=idx, content=content))
        elif role == "user":
            turns.append(UserTurn(turn_index=idx, content=content))
    turns.append(UserTurn(turn_index=len(turns), content=simulator_response))
    return Trajectory(
        trajectory_id=f"instruction_{task_id}",
        task_id=task_id,
        source="sft_gen",
        turns=turns,
    )


def _looks_like_meta_output(text: str) -> bool:
    lowered = text.strip().lower()
    return (
        lowered.startswith("{")
        or lowered.startswith("[system")
        or "作为用户模拟器" in text
        or "reveal_policy" in lowered
        or "hidden_truth" in lowered
    )


def _count_fail_reasons(results: list[InstructionFollowingResult]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for result in results:
        for reason in result.fail_reasons:
            counts[reason] = counts.get(reason, 0) + 1
    return counts


def _read_value(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


__all__ = [
    "InstructionFollowingResult",
    "evaluate_instruction_following",
    "evaluate_instruction_following_batch",
]
