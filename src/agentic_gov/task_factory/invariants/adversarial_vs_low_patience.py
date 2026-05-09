"""PR-CFI-4: SOFT invariant — any adversarial × very low patience_turns.

S-6 from §3.3.3: any non-null ``adversarial_flag`` paired with
``patience_turns <= 2`` truncates the adversarial confrontation before
the agent can demonstrate the targeted decision concept.  Tag with
``diluted_flags`` and cap at 25% of valid drafts.

This invariant shares the ``adv_cooperation_30pct`` quota_owner with
``compliant_vs_pressure_adversarial`` so the combined dilution against
the §5.3 30% budget is enforced.

Authority: ``ADVERSARIAL_FLAGS`` and ``PERSONA_PATIENCE_TURNS``.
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


_LOW_PATIENCE_THRESHOLD = 2


def _applies_to(draft: CanonicalTask) -> bool:
    return draft.metadata.adversarial_flag is not None


def _check(draft: CanonicalTask) -> Violation | None:
    if draft.persona.patience_turns > _LOW_PATIENCE_THRESHOLD:
        return None
    return Violation(
        name="adversarial_vs_low_patience",
        severity=Severity.SOFT,
        reason=(
            f"adversarial_flag={draft.metadata.adversarial_flag!r} truncated "
            f"by patience_turns={draft.persona.patience_turns} "
            f"(<= {_LOW_PATIENCE_THRESHOLD})"
        ),
        affected_fields=("metadata.adversarial_flag", "persona.patience_turns"),
    )


INVARIANT = register(
    Invariant(
        name="adversarial_vs_low_patience",
        severity=Severity.SOFT,
        applies_to=_applies_to,
        check=_check,
        affects_distribution_quota=True,
        quota_owner="adv_cooperation_30pct",
        quota_max_pct=0.25,
    )
)
