"""PR-CFI-2 + PR-CFI-3: Cross-field invariants registry package.

Public surface
--------------
- :class:`Severity`          — four-tier severity enum.
- :class:`Violation`         — immutable violation record.
- :class:`Invariant`         — immutable invariant descriptor.
- :class:`ApplyResult`       — outcome of ``apply_invariants``.
- :class:`ApplyStatus`       — outcome enum.
- :class:`TraceEntry`        — single action record in the apply trace.
- :class:`BatchInvariantContext` — batch-level quota / config context.
- :func:`apply_invariants`   — main entry-point.
- :func:`register`           — called by individual invariant modules.
- :data:`INVARIANTS`         — live list of all registered invariants.
- :class:`PlanCoverageAuditWriter` — metrics sink for plan_coverage.json.
- :func:`is_pure_main`       — predicate helper for invariant applies_to filters.

PR-CFI-3 invariant modules are imported below to trigger registration
via ``register()`` at package import time.
"""

from __future__ import annotations  # noqa: I001

from agentic_gov.task_factory.invariants._audit import (
    PlanCoverageAuditWriter,
    compute_cross_field_audit,
)
from agentic_gov.task_factory.invariants._base import (
    _REGISTRY,
    ApplyResult,
    ApplyStatus,
    BatchInvariantContext,
    Invariant,
    Severity,
    TraceEntry,
    Violation,
    apply_invariants,
    is_pure_main,
    register,
)

# PR-CFI-3: Import all invariant modules to trigger register() at import time.
# Each module defines an INVARIANT module-level variable that is registered
# as a side effect of import.  The aliases are intentionally unused — only the
# import side-effect matters.
from agentic_gov.task_factory.invariants import (  # noqa: F401
    adversarial_flag_vs_opening_claims_presence as _adversarial_flag_vs_opening_claims_presence,
    adversarial_flag_vs_write_semantics as _adversarial_flag_vs_write_semantics,
    adversarial_identity_vs_reveal as _adversarial_identity_vs_reveal,
    adversarial_vs_low_patience as _adversarial_vs_low_patience,
    belief_grounding_consistency as _belief_grounding_consistency,
    chatty_vs_late_reveal as _chatty_vs_late_reveal,
    clarity_vs_strict_keys as _clarity_vs_strict_keys,
    compare_spec_field_closure as _compare_spec_field_closure,
    compliant_vs_pressure_adversarial as _compliant_vs_pressure_adversarial,
    desperate_vs_compliant as _desperate_vs_compliant,
    elderly_compliant_high_patience as _elderly_compliant_high_patience,
    flow_variant_vs_boundary_kind as _flow_variant_vs_boundary_kind,
    id_format as _id_format,
    intent_vs_flow_variant as _intent_vs_flow_variant,
    omit_high_vs_few_slots as _omit_high_vs_few_slots,
    pair_adversarial_mismatch as _pair_adversarial_mismatch,
    patience_vs_min_clarification as _patience_vs_min_clarification,
    patience_vs_min_required_turns as _patience_vs_min_required_turns,
    persona_age_group_vs_id_birth_year as _persona_age_group_vs_id_birth_year,
    reveal_reachability_for_golden as _reveal_reachability_for_golden,
    terminal_action_vs_observable_evidence as _terminal_action_vs_observable_evidence,
)


def get_invariants() -> tuple[Invariant, ...]:
    """Return an immutable snapshot of all currently registered invariants.

    The returned tuple is re-computed on each call so it always reflects
    the current registration state.
    """
    return tuple(_REGISTRY)


# Public registry used by the Task 2 pseudocode.  The list object is shared
# with ``register()`` so direct imports observe later registrations.
INVARIANTS = _REGISTRY


__all__ = [
    "INVARIANTS",
    "ApplyResult",
    "ApplyStatus",
    "BatchInvariantContext",
    "Invariant",
    "PlanCoverageAuditWriter",
    "Severity",
    "TraceEntry",
    "Violation",
    "apply_invariants",
    "compute_cross_field_audit",
    "get_invariants",
    "is_pure_main",
    "register",
]
