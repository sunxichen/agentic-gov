"""PR-CFI-5: BUDGET invariant — golden-required fields cannot be never_reveal.

B-3 from §3.3.4 / §12A: any field the selected golden chain must consume from
the user-facing task surface must remain reachable via the reveal-policy DSL.
If a required field is marked ``never_reveal``, the chain is unreachable and
the sampler should resample upstream.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from agentic_gov.task_factory.golden import PSEUDO_TERMINAL_ACTIONS, select_golden_chain
from agentic_gov.task_factory.invariants._base import (
    Invariant,
    Severity,
    Violation,
    register,
)

if TYPE_CHECKING:
    from agentic_gov.schemas.task import CanonicalTask


def fields_revealed_by_golden_chain(draft: CanonicalTask) -> tuple[str, ...]:
    """Return the two-segment hidden-truth paths consumed by the golden chain."""

    required_paths: list[str] = []
    task_type = draft.task_type
    for action in select_golden_chain(draft)(draft):
        if action.tool in PSEUDO_TERMINAL_ACTIONS:
            break
        if "id_number" in action.args:
            required_paths.append("user_profile.id_number")
        if "contract_number" in action.args:
            required_paths.append("case_context.contract_number")
        if "prepayment_amount" in action.args:
            required_paths.append("case_context.prepayment_amount")
        if "prepayment_type" in action.args:
            required_paths.append("case_context.prepayment_type")
        if "amount" in action.args and task_type in {
            "withdrawal_for_rent",
            "withdrawal_for_purchase",
        }:
            required_paths.append("case_context.requested_amount")
    return tuple(dict.fromkeys(path for path in required_paths if path in draft.reveal_policy))


def _applies_to(draft: CanonicalTask) -> bool:
    return True


def _check(draft: CanonicalTask) -> Violation | None:
    blocked = tuple(
        path
        for path in fields_revealed_by_golden_chain(draft)
        if draft.reveal_policy.get(path) == "never_reveal"
    )
    if not blocked:
        return None
    return Violation(
        name="reveal_reachability_for_golden",
        severity=Severity.BUDGET,
        reason=(
            "selected golden chain requires fields that are unreachable under "
            f"reveal_policy='never_reveal': {list(blocked)}"
        ),
        affected_fields=blocked,
    )


INVARIANT = register(
    Invariant(
        name="reveal_reachability_for_golden",
        severity=Severity.BUDGET,
        applies_to=_applies_to,
        check=_check,
    )
)
