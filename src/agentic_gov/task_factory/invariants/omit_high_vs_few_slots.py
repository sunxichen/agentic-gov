"""PR-CFI-4: SOFT invariant — high omit_rate × few key parameter slots.

S-7 from §3.3.3: when the user omits a high fraction of their utterance
(``ambiguity_profile.omit_slots`` covers most of the revealable fields)
but the task itself has fewer than 3 key parameter slots, there is not
enough material left for the agent to demonstrate elicitation behaviour.
Tag with ``diluted_flags``; cap at 15% of valid drafts.

We use ``len(omit_slots) / max(len(revealable_slots), 1) >= 0.6`` as the
omit_rate proxy because the actual omit_rate is sampled in
``task_factory/expression.py`` and not persisted on the task — but the
ratio of omitted to revealable slots is the post-sampling realisation
of that probability.

Does NOT count against §5.3 / D2.

Authority: revealable_slots / ambiguity_profile.omit_slots from the
CanonicalTask schema.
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


_OMIT_RATIO_THRESHOLD = 0.6
_FEW_SLOTS_THRESHOLD = 3


def _applies_to(draft: CanonicalTask) -> bool:
    return True


def _check(draft: CanonicalTask) -> Violation | None:
    revealable = draft.metadata.revealable_slots
    omit_slots = draft.ambiguity_profile.omit_slots
    if not revealable:
        return None
    ratio = len(omit_slots) / len(revealable)
    if ratio < _OMIT_RATIO_THRESHOLD:
        return None
    if len(revealable) >= _FEW_SLOTS_THRESHOLD:
        return None
    return Violation(
        name="omit_high_vs_few_slots",
        severity=Severity.SOFT,
        reason=(
            f"omit_ratio={ratio:.2f} >= {_OMIT_RATIO_THRESHOLD} but only "
            f"{len(revealable)} key slot(s) available "
            f"(< {_FEW_SLOTS_THRESHOLD})"
        ),
        affected_fields=(
            "ambiguity_profile.omit_slots",
            "metadata.revealable_slots",
        ),
    )


INVARIANT = register(
    Invariant(
        name="omit_high_vs_few_slots",
        severity=Severity.SOFT,
        applies_to=_applies_to,
        check=_check,
        affects_distribution_quota=False,
        quota_max_pct=0.15,
    )
)
