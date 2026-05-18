"""PR-CFI-5: BUDGET invariant — persona patience must cover chain length.

B-1 from §3.3.4: the sampler must not emit a task whose persona runs out of
patience before the canonical golden chain can complete. We derive the minimum
required turns from the selected golden chain itself:

    min_required_turns = len(golden_chain) + 1

The final ``+1`` reserves one user/assistant exchange for the terminal
explanation after the last golden-chain step. This invariant is a Phase-2
fallback only; Phase 1 sampler filtering should prevent it from firing in
production.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from agentic_gov.task_factory.golden import select_golden_chain
from agentic_gov.task_factory.invariants._base import (
    Invariant,
    Severity,
    Violation,
    register,
)

if TYPE_CHECKING:
    from agentic_gov.schemas.task import CanonicalTask


def derive_min_required_turns(draft: CanonicalTask) -> int:
    """Return the minimum patience budget implied by the selected golden chain."""

    chain = select_golden_chain(draft)(draft)
    return len(chain) + 1


def _applies_to(draft: CanonicalTask) -> bool:
    return True


def _check(draft: CanonicalTask) -> Violation | None:
    min_required_turns = derive_min_required_turns(draft)
    if draft.persona.patience_turns >= min_required_turns:
        return None
    return Violation(
        name="patience_vs_min_required_turns",
        severity=Severity.BUDGET,
        reason=(
            f"persona.patience_turns={draft.persona.patience_turns} is below "
            f"min_required_turns={min_required_turns}"
        ),
        affected_fields=("persona.patience_turns", "metadata.expected_terminal_action"),
    )


INVARIANT = register(
    Invariant(
        name="patience_vs_min_required_turns",
        severity=Severity.BUDGET,
        applies_to=_applies_to,
        check=_check,
    )
)
