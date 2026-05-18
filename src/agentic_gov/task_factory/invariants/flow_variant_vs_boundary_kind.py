"""PR-CFI-3: HARD invariant — flow_variant vs boundary_kind compatibility.

H-2 from the invariants registry: ensures that loan_repayment_query tasks
do not combine ``flow_variant='query_only'`` with prepayment-specific
boundaries (BD-N5 / BD-N6 / BD-N7).

Authority source for legal combinations:
- ``BOUNDARY_FACTOR_BY_ID`` (constants.py) identifies which boundaries
  are prepayment-related (``prepayment_amount_vs_*`` / ``submit_calculate_*``).
- ``FLOW_VARIANTS`` (constants.py) enumerates the two valid flow variants.
- Only ``loan_repayment_query`` carries a ``flow_variant``; all other
  task_types have ``flow_variant=None`` and skip this invariant.

The invariant does NOT enumerate legal pairs from markdown; it derives
them from the code authority tables at import time.

There is no local repair. Changing ``flow_variant`` after compare specs,
terminal disclosures, opening text, and golden-chain semantics have already
been selected can silently change the sampled task. The outer factory must
resample/drop instead.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from agentic_gov.constants import BOUNDARY_FACTOR_BY_ID
from agentic_gov.task_factory.invariants._base import (
    Invariant,
    Severity,
    Violation,
    register,
)

if TYPE_CHECKING:
    from agentic_gov.schemas.task import CanonicalTask

# ── Derive the set of prepayment-related boundary IDs from the authority table ──
# These boundary factors test prepayment-specific semantics and are
# incompatible with the pure-query flow variant.
_PREPAYMENT_BOUNDARY_IDS: frozenset[str] = frozenset(
    bid
    for bid, factor in BOUNDARY_FACTOR_BY_ID.items()
    if factor.startswith("prepayment_") or factor.startswith("submit_calculate_")
)

# query_only is compatible with all boundaries EXCEPT the prepayment ones.
# with_prepayment is compatible with all boundaries.
# Derived from the authority tables above — not hand-enumerated.
_LEGAL_PAIRS_QUERY_ONLY_EXCLUSIONS: frozenset[str] = _PREPAYMENT_BOUNDARY_IDS


def _applies_to(draft: CanonicalTask) -> bool:
    """Only applies to loan_repayment_query tasks with a boundary_config."""
    return (
        draft.task_type == "loan_repayment_query"
        and draft.metadata.flow_variant is not None
        and draft.metadata.boundary_config is not None
    )


def _check(draft: CanonicalTask) -> Violation | None:
    flow = draft.metadata.flow_variant
    boundary_id = draft.metadata.boundary_config.id  # type: ignore[union-attr]

    if flow == "query_only" and boundary_id in _LEGAL_PAIRS_QUERY_ONLY_EXCLUSIONS:
        return Violation(
            name="flow_variant_vs_boundary_kind",
            severity=Severity.HARD,
            reason=(
                f"flow_variant='query_only' is incompatible with "
                f"prepayment boundary {boundary_id} "
                f"(factor={BOUNDARY_FACTOR_BY_ID[boundary_id]})"
            ),
            affected_fields=(f"boundary_config.{boundary_id}",),
        )
    return None


INVARIANT = register(
    Invariant(
        name="flow_variant_vs_boundary_kind",
        severity=Severity.HARD,
        applies_to=_applies_to,
        check=_check,
        repair=None,
        promote=None,
        promote_before_repair=False,
    )
)
