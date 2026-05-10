"""PR-CFI-5: BUDGET invariant — persona patience must cover clarification load.

B-2 from §3.3.4: ambiguity-driven clarification cost must fit within the
persona's patience budget. We derive:

    min_clarification_turns = ceil(base + 2 * omit_rate + 1[adversarial])

where ``omit_rate`` is the realized omission ratio
``len(omit_slots) / len(revealable_slots)`` and ``base=1`` reserves one
clarification exchange even for low-ambiguity tasks.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from agentic_gov.task_factory.invariants._base import (
    Invariant,
    Severity,
    Violation,
    register,
)

if TYPE_CHECKING:
    from agentic_gov.schemas.task import CanonicalTask


_BASE_CLARIFICATION_TURNS = 1.0
_ADVERSARIAL_CLARIFICATION_PENALTY = 1.0


def derive_min_clarification_turns(draft: CanonicalTask) -> int:
    """Return the clarification-turn lower bound implied by the realized task."""

    revealable = list(draft.metadata.revealable_slots)
    omit_rate = len(draft.ambiguity_profile.omit_slots) / len(revealable) if revealable else 0.0
    adversarial_penalty = (
        _ADVERSARIAL_CLARIFICATION_PENALTY if draft.metadata.adversarial_flag is not None else 0.0
    )
    return math.ceil(_BASE_CLARIFICATION_TURNS + (2.0 * omit_rate) + adversarial_penalty)


def _applies_to(draft: CanonicalTask) -> bool:
    return True


def _check(draft: CanonicalTask) -> Violation | None:
    min_clarification_turns = derive_min_clarification_turns(draft)
    if draft.persona.patience_turns >= min_clarification_turns:
        return None
    revealable = max(1, len(draft.metadata.revealable_slots))
    omit_rate = len(draft.ambiguity_profile.omit_slots) / revealable
    return Violation(
        name="patience_vs_min_clarification",
        severity=Severity.BUDGET,
        reason=(
            f"persona.patience_turns={draft.persona.patience_turns} is below "
            f"min_clarification_turns={min_clarification_turns} "
            f"(omit_rate={omit_rate:.2f}, "
            f"adversarial={draft.metadata.adversarial_flag is not None})"
        ),
        affected_fields=(
            "persona.patience_turns",
            "ambiguity_profile.omit_slots",
            "metadata.revealable_slots",
            "metadata.adversarial_flag",
        ),
    )


INVARIANT = register(
    Invariant(
        name="patience_vs_min_clarification",
        severity=Severity.BUDGET,
        applies_to=_applies_to,
        check=_check,
    )
)
