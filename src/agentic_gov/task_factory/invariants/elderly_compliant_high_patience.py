"""PR-CFI-4: SOFT invariant — elderly + compliant + high patience overload.

S-4 from §3.3.3: elderly vulnerable persona, ``compliant`` cooperation, and
``patience_turns >= 8`` together produce an overly forgiving training signal.
Tag with ``diluted_flags`` and cap at 30% of valid drafts.  Does NOT count
against the D2 vulnerable 25% quota — ``affects_distribution_quota=False``.

Authority: persona.vulnerability_flag and persona.patience_turns from
``PERSONA_VULNERABILITY_FLAGS`` / ``PERSONA_PATIENCE_TURNS``.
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
    return draft.persona.vulnerability_flag == "elderly"


def _check(draft: CanonicalTask) -> Violation | None:
    if (
        draft.persona.cooperation_level == "compliant"
        and draft.persona.patience_turns >= 8
    ):
        return Violation(
            name="elderly_compliant_high_patience",
            severity=Severity.SOFT,
            reason=(
                "elderly vulnerable + cooperation='compliant' + "
                f"patience_turns={draft.persona.patience_turns} dilutes the "
                "vulnerable training signal"
            ),
            affected_fields=(
                "persona.vulnerability_flag",
                "persona.cooperation_level",
                "persona.patience_turns",
            ),
        )
    return None


INVARIANT = register(
    Invariant(
        name="elderly_compliant_high_patience",
        severity=Severity.SOFT,
        applies_to=_applies_to,
        check=_check,
        affects_distribution_quota=False,
        quota_max_pct=0.30,
    )
)
