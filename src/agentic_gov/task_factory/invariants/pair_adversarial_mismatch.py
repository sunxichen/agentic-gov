"""PR-CFI-4: SOFT invariant — A/B contrast pair adversarial_flag mismatch.

S-8 from §3.3.3: minimal-pair contrast tasks must control all covariates
between sides A and B except the boundary factor.  When one side carries a
non-null ``adversarial_flag`` and the other does not (or they carry
different flags), the boundary signal becomes confounded.  Tag with
``diluted_flags`` and cap at 5% of valid drafts.

Cross-side state is supplied via ``BatchInvariantContext.pair_adversarial_flags``,
mapping ``pair_id`` to the partner side's already-accepted adversarial_flag.
The sampler records an accepted first side through
``BatchInvariantContext.record_accept(..., draft=accepted_draft)``; this
invariant only reads that state so rejected drafts cannot pollute later
pair checks.

Does NOT count against §5.3 / D2.

Authority: ``ADVERSARIAL_FLAGS`` / ``PAIR_ID_PATTERN`` (constants.py).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from agentic_gov.task_factory.invariants._base import (
    BatchInvariantContext,
    Invariant,
    Severity,
    Violation,
    register,
)

if TYPE_CHECKING:
    from agentic_gov.schemas.task import CanonicalTask


def _applies_to(draft: CanonicalTask) -> bool:
    return draft.metadata.pair_id is not None


def check_with_context(
    draft: CanonicalTask, context: BatchInvariantContext | None
) -> Violation | None:
    """Return a Violation if the partner side's flag disagrees with this draft.

    The check is intentionally side-effect free.  Pair state is recorded only
    after the caller accepts a draft, via ``BatchInvariantContext.record_accept``.
    """
    if context is None:
        return None
    pair_id = draft.metadata.pair_id
    if pair_id is None:
        return None
    own_flag = draft.metadata.adversarial_flag
    if pair_id not in context.pair_adversarial_flags:
        # No accepted partner has been recorded yet.
        return None
    partner_flag = context.pair_adversarial_flags[pair_id]
    if partner_flag == own_flag:
        return None
    return Violation(
        name="pair_adversarial_mismatch",
        severity=Severity.SOFT,
        reason=(
            f"pair_id={pair_id!r}: side {draft.metadata.pair_side!r} "
            f"adversarial_flag={own_flag!r} differs from partner "
            f"{partner_flag!r}"
        ),
        affected_fields=("metadata.adversarial_flag", "metadata.pair_id"),
    )


def _check(draft: CanonicalTask) -> Violation | None:
    # The actual cross-side comparison happens via ``check_with_context``.
    # This fallback is present only to satisfy the Invariant descriptor shape.
    return None


INVARIANT = register(
    Invariant(
        name="pair_adversarial_mismatch",
        severity=Severity.SOFT,
        applies_to=_applies_to,
        check=_check,
        check_with_context=check_with_context,
        requires_batch_context=True,
        affects_distribution_quota=False,
        quota_max_pct=0.05,
    )
)
