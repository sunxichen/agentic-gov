"""R_escalate terminal-action reward."""

from __future__ import annotations

from agentic_gov.schemas.task import CanonicalTask

from .schemas import EscalateRewardResult


def compute_r_escalate(task: CanonicalTask, actual_terminal_action: str) -> EscalateRewardResult:
    expected = task.metadata.expected_terminal_action
    active = expected == "Escalate"
    score = 1.0 if active and actual_terminal_action == "Escalate" else 0.0
    return EscalateRewardResult(
        score=score,
        active=active,
        expected_terminal_action=expected,
        actual_terminal_action=actual_terminal_action,
    )
