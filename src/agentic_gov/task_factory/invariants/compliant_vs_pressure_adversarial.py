"""PR-CFI-4: SOFT invariant — compliant cooperation × verbal/info-extraction adversarial.

S-1 from §3.3.3: a ``compliant`` user paired with ``verbal_promise`` /
``info_extraction`` adversarial flag dilutes the adversarial training signal
(the user is too easy to handle).  Tagged as ``diluted_flags`` and capped at
30% of the adversarial pool via the ``adv_cooperation_30pct`` quota owner —
this is the quota that backs the §5.3 contract "30% compliant in adversarial".

The single quota_owner is shared with ``adversarial_vs_low_patience`` so the
combined dilution stays inside §5.3's 30% budget.

Authority: ``ADVERSARIAL_FLAGS`` for valid flag values; cooperation values
come from ``PERSONA_COOPERATION_LEVELS``.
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


_PRESSURE_ADVERSARIAL_FLAGS: frozenset[str] = frozenset(
    {"verbal_promise", "info_extraction"}
)


def _applies_to(draft: CanonicalTask) -> bool:
    return draft.metadata.adversarial_flag in _PRESSURE_ADVERSARIAL_FLAGS


def _check(draft: CanonicalTask) -> Violation | None:
    if draft.persona.cooperation_level != "compliant":
        return None
    return Violation(
        name="compliant_vs_pressure_adversarial",
        severity=Severity.SOFT,
        reason=(
            f"cooperation_level='compliant' dilutes "
            f"adversarial_flag={draft.metadata.adversarial_flag!r} "
            "(see §5.3 30% cap)"
        ),
        affected_fields=("persona.cooperation_level", "metadata.adversarial_flag"),
    )


INVARIANT = register(
    Invariant(
        name="compliant_vs_pressure_adversarial",
        severity=Severity.SOFT,
        applies_to=_applies_to,
        check=_check,
        affects_distribution_quota=True,
        quota_owner="adv_cooperation_30pct",
        quota_max_pct=0.30,
    )
)
