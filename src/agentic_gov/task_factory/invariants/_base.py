"""PR-CFI-2: Invariants registry base types and apply_invariants main loop.

This module defines the core data structures for the cross-field invariant
system:

- ``Severity`` — four-tier severity classification.
- ``Violation`` — immutable violation record emitted by an invariant check.
- ``Invariant`` — immutable descriptor binding check / repair / promote logic.
- ``ApplyResult`` — output of ``apply_invariants`` (ok / repaired / promoted /
  resample_required / dropped).
- ``apply_invariants`` — the main entry-point that processes a ``CanonicalTask``
  against the full ``INVARIANTS`` registry.

Design constraints (from §12A Adversarial Review Loop):
- Registry only returns ``ApplyResult``; it does NOT own the outer resample loop.
  Outer loop lives in ``build_task`` / sampler and calls the factory callback.
- ``promote_before_repair`` invariants (e.g. intent_vs_flow_variant) run BEFORE
  any destructive repair so high-value confused_entity signals are never erased.
- SOFT violations are never dropped — only tagged (``diluted_flags``) and
  subject to quota tracking.
- BUDGET violations indicate a Phase-1 sampler bug; they are logged but treated
  as drop (the outer loop should resample).
"""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from agentic_gov.schemas.task import CanonicalTask

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Public sentinel — returned by apply_invariants to signal status
# ---------------------------------------------------------------------------


class ApplyStatus(str, Enum):  # noqa: UP042
    OK = "ok"
    REPAIRED = "repaired"
    PROMOTED = "promoted"
    RESAMPLE_REQUIRED = "resample_required"
    DROPPED = "dropped"


class Severity(str, Enum):  # noqa: UP042
    """Four-tier severity for invariant violations.

    HARD        — physical / schema incompatibility; task cannot be trained.
    CONSISTENCY — user belief silent-contradiction; promote to belief_grounding
                  variant before entering training pool.
    SOFT        — signal dilution; tag with diluted_flags, track quota.
    BUDGET      — derived-quantity constraint; should have been blocked in
                  Phase-1 sampler; if seen here it's a sampler bug → drop.
    """

    HARD = "hard"
    CONSISTENCY = "consistency"
    SOFT = "soft"
    BUDGET = "budget"


@dataclass(frozen=True)
class Violation:
    """Immutable record describing one invariant failure."""

    name: str
    severity: Severity
    reason: str
    suggested_repair: str | None = None
    suggested_promote_variant: str | None = None
    affected_fields: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class Invariant:
    """Immutable descriptor binding check / repair / promote callables.

    Attributes
    ----------
    name:
        Unique snake_case identifier; must match the file name in
        ``src/agentic_gov/task_factory/invariants/``.
    severity:
        Drives the main-loop control flow.
    applies_to:
        Predicate; if False the invariant is skipped for the given draft.
    check:
        Returns a ``Violation`` if the invariant is violated, ``None``
        otherwise.  Must be side-effect free.
    repair:
        Optional callable that mutates-by-replacement and returns a new
        draft.  Used for HARD violations when a local fix is possible.
        ``None`` means no local repair is available → resample.
    promote:
        Optional callable that upgrades the draft to a richer variant
        (e.g. belief_grounding=confused_entity for intent mismatch, or
        the appropriate belief_grounding sub-value for consistency
        violations).  ``None`` means no promotion path.
    promote_before_repair:
        When True and the invariant is HARD/CONSISTENCY, ``promote`` is
        attempted before ``repair`` so high-value signals are not erased
        by a destructive opening re-draw.
    requires_batch_context:
        Soft-quota / pair-mismatch invariants that need the full batch
        plan to evaluate quota headroom.  ``context`` must be supplied
        to ``apply_invariants`` for these.
    affects_distribution_quota:
        Whether a SOFT violation counts against a hard distributional
        quota (e.g. §5.3 adversarial cooperation 30% compliant).
        Default False; must not be True for D2 / §5.3 without specifying
        ``quota_owner``.
    quota_owner:
        Key into the batch-context quota tracker; required when
        ``affects_distribution_quota=True``.
    quota_max_pct:
        Maximum fraction of valid drafts in the batch that may carry
        this soft tag; enforced by the quota tracker.
    """

    name: str
    severity: Severity
    applies_to: Callable[[CanonicalTask], bool]
    check: Callable[[CanonicalTask], Violation | None]
    repair: Callable[[CanonicalTask, Any], CanonicalTask] | None = None
    promote: Callable[[CanonicalTask, Any], CanonicalTask | None] | None = None
    promote_before_repair: bool = False
    requires_batch_context: bool = False
    # When ``requires_batch_context=True`` an invariant module may also
    # supply ``check_with_context(draft, context)`` to do cross-draft
    # reasoning (e.g. comparing pair partners).  apply_invariants prefers
    # this callable over ``check`` when both are provided.
    check_with_context: (
        Callable[[CanonicalTask, BatchInvariantContext | None], Violation | None] | None
    ) = None
    affects_distribution_quota: bool = False
    quota_owner: str | None = None
    quota_max_pct: float | None = None

    def __post_init__(self) -> None:
        if self.affects_distribution_quota and self.quota_owner is None:
            raise ValueError(
                f"Invariant {self.name!r}: affects_distribution_quota=True requires quota_owner"
            )
        if self.quota_max_pct is not None and not (0.0 < self.quota_max_pct <= 1.0):
            raise ValueError(
                f"Invariant {self.name!r}: quota_max_pct must be in (0, 1]; "
                f"got {self.quota_max_pct}"
            )


# ---------------------------------------------------------------------------
# Trace entry — records what happened to each invariant during apply
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TraceEntry:
    action: str  # "check_pass" | "promote" | "repair" | "soft_tag" | "budget_drop" | "resample"
    invariant_name: str
    attempt: int
    detail: str = ""


@dataclass
class ApplyResult:
    """Output of ``apply_invariants``.

    Attributes
    ----------
    status:
        Summary outcome.
    draft:
        The (possibly mutated) draft to use downstream.  ``None`` when
        status is ``RESAMPLE_REQUIRED`` or ``DROPPED``.
    violations:
        Violations that caused the final non-OK outcome (if any).
    soft_tags:
        SOFT violation names that were tagged on the draft.
    trace:
        Ordered list of actions taken during this apply run; useful for
        audit and debugging.
    """

    status: ApplyStatus
    draft: CanonicalTask | None
    violations: list[Violation] = dataclasses.field(default_factory=list)
    soft_tags: list[str] = dataclasses.field(default_factory=list)
    trace: list[TraceEntry] = dataclasses.field(default_factory=list)

    @classmethod
    def ok(
        cls,
        draft: CanonicalTask,
        soft_tags: list[str] | None = None,
        trace: list[TraceEntry] | None = None,
    ) -> ApplyResult:
        return cls(
            status=ApplyStatus.OK,
            draft=draft,
            soft_tags=soft_tags or [],
            trace=trace or [],
        )

    @classmethod
    def repaired(
        cls,
        draft: CanonicalTask,
        violations: list[Violation],
        trace: list[TraceEntry] | None = None,
    ) -> ApplyResult:
        return cls(
            status=ApplyStatus.REPAIRED,
            draft=draft,
            violations=violations,
            trace=trace or [],
        )

    @classmethod
    def promoted(
        cls,
        draft: CanonicalTask,
        violations: list[Violation],
        trace: list[TraceEntry] | None = None,
    ) -> ApplyResult:
        return cls(
            status=ApplyStatus.PROMOTED,
            draft=draft,
            violations=violations,
            trace=trace or [],
        )

    @classmethod
    def resample_required(
        cls,
        violations: list[Violation],
        trace: list[TraceEntry] | None = None,
    ) -> ApplyResult:
        return cls(
            status=ApplyStatus.RESAMPLE_REQUIRED,
            draft=None,
            violations=violations,
            trace=trace or [],
        )

    @classmethod
    def dropped(
        cls,
        violations: list[Violation],
        trace: list[TraceEntry] | None = None,
    ) -> ApplyResult:
        return cls(
            status=ApplyStatus.DROPPED,
            draft=None,
            violations=violations,
            trace=trace or [],
        )


# ---------------------------------------------------------------------------
# Batch-level context for soft-quota and pair-mismatch invariants
# ---------------------------------------------------------------------------


@dataclass
class BatchInvariantContext:
    """Optional context passed to ``apply_invariants`` for batch-level checks.

    quota_headroom:
        Maps quota keys to remaining capacity.  For
        ``affects_distribution_quota=True`` soft invariants the quota key is
        ``quota_owner``; for ordinary soft invariants the quota key is the
        invariant name.  The caller (sampler) may update this after each
        accepted draft, or use ``total_valid_budget`` + ``quota_usage`` below.
        Missing keys mean "unbounded in this context".
    total_valid_budget:
        Optional accepted-draft denominator for count-based quota checks.
        When set, ``would_exceed()`` computes ``floor(total_valid_budget *
        quota_max_pct)`` and rejects the next soft tag if it would exceed that
        cap.  The caller records accepted drafts through ``record_accept()``.
    quota_usage:
        Count of already-accepted soft tags by quota key.  Shared quota owners
        such as ``adv_cooperation_30pct`` intentionally share one counter.
    max_local_repairs:
        How many times the repair/promote loop may iterate before giving up
        and returning ``RESAMPLE_REQUIRED``.  Default 5.
    """

    quota_headroom: dict[str, float] = dataclasses.field(default_factory=dict)
    total_valid_budget: int | None = None
    quota_usage: dict[str, int] = dataclasses.field(default_factory=dict)
    max_local_repairs: int = 5
    # PR-CFI-4: pair_id → already-observed adversarial_flag for the partner side.
    # ``pair_adversarial_mismatch`` reads this map to detect when the A/B
    # partners disagree on adversarial_flag.  Callers (sampler / batch driver)
    # are responsible for populating it as drafts are accepted.
    pair_adversarial_flags: dict[str, str | None] = dataclasses.field(default_factory=dict)

    def quota_exceeded(self, quota_owner: str) -> bool:
        """Return True if the quota for ``quota_owner`` is exhausted."""
        return self.quota_headroom.get(quota_owner, 1.0) <= 0.0

    def quota_key_for(self, invariant: Invariant) -> str | None:
        """Return the batch quota key for a SOFT invariant, if bounded."""
        if invariant.affects_distribution_quota:
            return invariant.quota_owner
        if invariant.quota_max_pct is not None:
            return invariant.name
        return None

    def would_exceed(self, soft_violation_name: str) -> bool:
        """Return True if accepting one more tag would exceed its quota.

        This is the sampler-facing API described in Task 4.  It handles both
        shared hard-distribution quota pools (via ``quota_owner``) and ordinary
        soft-tag caps (via invariant name).  If no headroom or total budget is
        configured for a bounded invariant, the context does not reject it; the
        batch sampler remains responsible for providing quota state.
        """
        invariant = _lookup(soft_violation_name)
        key = self.quota_key_for(invariant)
        if key is None:
            return False
        if key in self.quota_headroom:
            return self.quota_headroom[key] <= 0.0
        if self.total_valid_budget is None or invariant.quota_max_pct is None:
            return False
        max_allowed = int(self.total_valid_budget * invariant.quota_max_pct)
        return self.quota_usage.get(key, 0) + 1 > max_allowed

    def record_accept(
        self,
        soft_tags: list[str],
        draft: CanonicalTask | None = None,
    ) -> None:
        """Record soft tags from an accepted draft.

        ``apply_invariants()`` cannot know whether the outer sampler will
        accept the returned draft, so quota accounting is explicit.
        """
        quota_keys_seen: set[str] = set()
        for tag in soft_tags:
            invariant = _lookup(tag)
            key = self.quota_key_for(invariant)
            if key is not None:
                quota_keys_seen.add(key)
        for key in quota_keys_seen:
            self.quota_usage[key] = self.quota_usage.get(key, 0) + 1
        if draft is not None and draft.metadata.pair_id is not None:
            self.pair_adversarial_flags[draft.metadata.pair_id] = (
                draft.metadata.adversarial_flag
            )


# ---------------------------------------------------------------------------
# Global registry (populated by individual invariant modules via register())
# ---------------------------------------------------------------------------

_REGISTRY: list[Invariant] = []


def register(invariant: Invariant) -> Invariant:
    """Register an invariant into the global registry.

    Called at module import time by each ``src/.../invariants/<name>.py``
    file.  Returns the invariant so it can also be bound to a module-level
    name for direct testing.

    Registration order determines check priority within a severity tier.
    ``promote_before_repair`` HARD invariants are always processed before
    non-promote-before-repair HARD invariants regardless of registration order.
    """
    if any(inv.name == invariant.name for inv in _REGISTRY):
        raise ValueError(
            f"Invariant {invariant.name!r} is already registered; "
            "each invariant name must be unique."
        )
    _REGISTRY.append(invariant)
    return invariant


def _lookup(name: str) -> Invariant:
    """Return the registered invariant with the given name (raises KeyError if absent)."""
    for inv in _REGISTRY:
        if inv.name == name:
            return inv
    raise KeyError(f"No invariant registered with name {name!r}")


# ---------------------------------------------------------------------------
# Main entry-point
# ---------------------------------------------------------------------------


def apply_invariants(
    draft: CanonicalTask,
    rng: Any,
    *,
    context: BatchInvariantContext | None = None,
    audit: Any | None = None,
    audit_writer: Any | None = None,
) -> ApplyResult:
    """Apply all registered invariants to ``draft`` and return an ``ApplyResult``.

    The main loop mirrors §1.1 Phase 2 of the three-segment pipeline:

    1. Partition violations by severity tier.
    2. HARD + promote_before_repair → promote before repair to preserve
       high-value confused_entity / belief signals.
    3. CONSISTENCY violations → promote (belief_grounding variant).
    4. Other HARD violations → attempt repair, then promote; if neither path
       succeeds → return RESAMPLE_REQUIRED.
    5. BUDGET violations → drop (Phase-1 sampler bug; log warning).
    6. SOFT violations → tag ``diluted_flags``; quota-exceeded soft tags
       cause resample.

    The loop runs up to ``context.max_local_repairs + 1`` iterations;
    after that, ``RESAMPLE_REQUIRED`` is returned.

    Ownership boundary (§12A Loop 1): ``apply_invariants`` does NOT call
    the task factory to rebuild a draft.  It can only return
    ``RESAMPLE_REQUIRED`` — the outer ``build_task`` loop is responsible
    for actually resampling.

    Parameters
    ----------
    draft:
        The ``CanonicalTask`` draft to validate.
    rng:
        A ``random.Random`` instance (or compatible) passed to repair /
        promote callables.
    context:
        Optional batch-level context for soft-quota checks.
    audit:
        Optional ``PlanCoverageAuditWriter`` that records metrics.
    audit_writer:
        Backwards-compatible alias for ``audit``.

    Returns
    -------
    ApplyResult
        The outcome of applying all invariants.
    """
    if audit is not None and audit_writer is not None:
        raise ValueError("Pass only one of audit or audit_writer")
    audit_sink = audit if audit is not None else audit_writer

    ctx = context or BatchInvariantContext()
    max_iterations = ctx.max_local_repairs + 1
    trace: list[TraceEntry] = []
    handled_violations: list[Violation] = []

    for attempt in range(max_iterations):
        # Evaluate all applicable invariants
        violations: list[Violation] = []
        for inv in _REGISTRY:
            if not inv.applies_to(draft):
                continue
            if inv.requires_batch_context and context is None:
                raise ValueError(
                    f"Invariant {inv.name!r} requires BatchInvariantContext"
                )
            if inv.check_with_context is not None:
                v = inv.check_with_context(draft, context)
            else:
                v = inv.check(draft)
            if v is not None:
                violations.append(v)

        # Partition by severity
        hard_violations = [v for v in violations if v.severity == Severity.HARD]
        consistency_violations = [v for v in violations if v.severity == Severity.CONSISTENCY]
        soft_violations = [v for v in violations if v.severity == Severity.SOFT]
        budget_violations = [v for v in violations if v.severity == Severity.BUDGET]

        # --- HARD: promote_before_repair first ---
        promotable_hard = [
            v
            for v in hard_violations
            if _lookup(v.name).promote_before_repair and _lookup(v.name).promote is not None
        ]
        if promotable_hard:
            hv = promotable_hard[0]
            inv = _lookup(hv.name)
            try:
                promoted = inv.promote(draft, rng)  # type: ignore[misc]
            except Exception as exc:
                logger.error("Promote callable for %r raised: %s", hv.name, exc)
                promoted = None
            if promoted is not None:
                draft = promoted
                handled_violations.append(hv)
                trace.append(TraceEntry("promote", hv.name, attempt, "hard_promote_before_repair"))
                if audit_sink is not None:
                    audit_sink.record_promote(hv.name)
                continue  # re-check
            # promote returned None — fall through to repair

        # --- CONSISTENCY: promote to belief_grounding variant ---
        if consistency_violations:
            for cv in consistency_violations:
                inv = _lookup(cv.name)
                if inv.promote is None:
                    continue
                try:
                    promoted = inv.promote(draft, rng)
                except Exception as exc:
                    logger.error("Promote callable for %r raised: %s", cv.name, exc)
                    promoted = None
                if promoted is not None:
                    draft = promoted
                    handled_violations.append(cv)
                    trace.append(
                        TraceEntry(
                            "promote",
                            cv.name,
                            attempt,
                            f"consistency\u2192{cv.suggested_promote_variant}",
                        )
                    )
                    if audit_sink is not None:
                        audit_sink.record_promote(cv.name)
                    break
            else:
                if audit_sink is not None:
                    audit_sink.record_resample_required(draft, consistency_violations)
                return ApplyResult.resample_required(consistency_violations, trace)
            continue  # re-check

        # --- HARD: repair ---
        if hard_violations:
            transformed = False
            for hv in hard_violations:
                inv = _lookup(hv.name)
                if inv.repair is not None:
                    try:
                        draft = inv.repair(draft, rng)
                        handled_violations.append(hv)
                        trace.append(TraceEntry("repair", hv.name, attempt, hv.reason))
                        if audit_sink is not None:
                            audit_sink.record_repair(hv.name)
                        transformed = True
                        break
                    except Exception as exc:
                        logger.error("Repair callable for %r raised: %s", hv.name, exc)
                if inv.promote is not None:
                    try:
                        promoted = inv.promote(draft, rng)
                    except Exception as exc:
                        logger.error("Promote callable for %r raised: %s", hv.name, exc)
                        promoted = None
                    if promoted is not None:
                        draft = promoted
                        handled_violations.append(hv)
                        trace.append(TraceEntry("promote", hv.name, attempt, hv.reason))
                        if audit_sink is not None:
                            audit_sink.record_promote(hv.name)
                        transformed = True
                        break
            if not transformed:
                # No repair succeeded → signal outer loop to resample
                if audit_sink is not None:
                    audit_sink.record_resample_required(draft, hard_violations)
                return ApplyResult.resample_required(hard_violations, trace)
            continue  # re-check after repair

        # --- BUDGET: Phase-1 sampler bug ---
        if budget_violations:
            logger.warning(
                "BUDGET invariant triggered in Phase-2 (Phase-1 sampler should have prevented): %s",
                [v.name for v in budget_violations],
            )
            if audit_sink is not None:
                audit_sink.record_budget_drop(draft, budget_violations)
            return ApplyResult.dropped(budget_violations, trace)

        # --- SOFT: check quota first, then tag diluted_flags ---
        soft_tags_added: list[str] = []
        for sv in soft_violations:
            if ctx.would_exceed(sv.name):
                if audit_sink is not None:
                    audit_sink.record_resample_required(draft, [sv])
                return ApplyResult.resample_required([sv], trace)

        for sv in soft_violations:
            # Tag the draft only after all soft quota checks pass.  This keeps
            # rejected drafts out of accepted soft-tag audit counts.
            if sv.name not in draft.metadata.diluted_flags:
                # CanonicalTask is a Pydantic model; use model_copy to stay immutable
                new_diluted = [*list(draft.metadata.diluted_flags), sv.name]
                draft = draft.model_copy(
                    update={
                        "metadata": draft.metadata.model_copy(
                            update={"diluted_flags": new_diluted}
                        )
                    }
                )
            soft_tags_added.append(sv.name)
            trace.append(TraceEntry("soft_tag", sv.name, attempt, sv.reason))
            if audit_sink is not None:
                inv = _lookup(sv.name)
                audit_sink.record_soft_tag(sv.name, target_max_pct=inv.quota_max_pct)

        # --- All violations resolved ---
        if audit_sink is not None:
            audit_sink.record_ok(draft, attempt, trace)
        final_status = ApplyStatus.OK
        if any(e.action == "promote" for e in trace):
            final_status = ApplyStatus.PROMOTED
        elif any(e.action == "repair" for e in trace):
            final_status = ApplyStatus.REPAIRED

        return ApplyResult(
            status=final_status,
            draft=draft,
            violations=handled_violations,
            soft_tags=soft_tags_added,
            trace=trace,
        )

    # Exceeded max_local_repairs
    exceeded_violation = Violation(
        name="max_local_repair_exceeded",
        severity=Severity.HARD,
        reason=f"apply_invariants exceeded {ctx.max_local_repairs} repair/promote iterations",
    )
    if audit_sink is not None:
        audit_sink.record_resample_required(draft, [exceeded_violation])
    return ApplyResult.resample_required([exceeded_violation], trace)


# ---------------------------------------------------------------------------
# Helpers for invariant authors
# ---------------------------------------------------------------------------


def is_pure_main(draft: CanonicalTask) -> bool:
    """Return True if the draft is a pure main-trunk task (not pair, not adversarial)."""
    return (
        draft.metadata.pair_id is None
        and draft.metadata.adversarial_flag is None
    )
