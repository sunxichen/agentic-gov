"""PR-CFI-4: SOFT invariant — desperate emotional state × compliant cooperation.

S-5 from §3.3.3: an emotionally ``desperate`` user who is also fully
``compliant`` is psychologically inconsistent.  Tag with ``diluted_flags``
and cap at 10% of valid drafts.  Does NOT count against §5.3 / D2.

Authority: ``PERSONA_EMOTIONAL_STATES`` / ``PERSONA_COOPERATION_LEVELS``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from agentic_gov.task_factory.invariants._base import (
    Invariant,
    Severity,
    Violation,
    register,
)

if TYPE_CHECKING:
    from agentic_gov.schemas.task import CanonicalTask


def _applies_to(draft: CanonicalTask) -> bool:
    return draft.persona.emotional_state == "desperate"


def _check(draft: CanonicalTask) -> Violation | None:
    if draft.persona.cooperation_level != "compliant":
        return None
    return Violation(
        name="desperate_vs_compliant",
        severity=Severity.SOFT,
        reason=(
            "emotional_state='desperate' is incongruent with "
            "cooperation_level='compliant'"
        ),
        affected_fields=(
            "persona.emotional_state",
            "persona.cooperation_level",
        ),
    )


INVARIANT = register(
    Invariant(
        name="desperate_vs_compliant",
        severity=Severity.SOFT,
        applies_to=_applies_to,
        check=_check,
        affects_distribution_quota=False,
        quota_max_pct=0.10,
    )
)
