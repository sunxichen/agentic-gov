"""PR-CFI-2: Cross-field invariants registry package.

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

Individual invariant modules (PR-CFI-3 and later) live alongside this package
and call ``register()`` at import time.  They are **not** imported here
automatically — callers that need the full registry must ensure those modules
are imported first.
"""

from __future__ import annotations

from agentic_gov.task_factory.invariants._audit import PlanCoverageAuditWriter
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
    "get_invariants",
    "is_pure_main",
    "register",
]
