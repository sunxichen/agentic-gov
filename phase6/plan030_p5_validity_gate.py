"""Plan 030 P5-T1 task validity gate (additive, CPU-only, deterministic).

Scope declaration (must hold): this module does NOT generate tasks (its only
constructed objects are the documented synthetic negative-example regression
fixtures), does NOT load models, does NOT call any LLM provider, and does NOT
run CUDA / training / evaluation. It is pure CPU orchestration + verdict
recording + pool aggregation over committed data.

Fail-closed per-task / per-pool validity gate for the P5-T3 mass generation
surface. Every verdict runs the production ``validate_task_instance`` (which
already executes the full cross-field invariants registry, HARD /
CONSISTENCY fail-closed) and/or the exact-hash archival retirement binder.

This module ONLY orchestrates + records verdicts + aggregates pools. It does
NOT re-implement any invariant logic, does NOT generate tasks (except the
documented synthetic negative-example fixtures used as regression material),
does NOT load models, does NOT call any LLM provider, does NOT run CUDA /
training / evaluation, and does NOT mutate any frozen input bytes.

Verdict reason taxonomy (stable codes, see ``ValidityVerdict.reason``):

- ``VALID``                                   — strict validation passes.
- ``IMPERSONATION_GHOST``                     — adversarial identity flag
                                               without structured evidence
                                               (registry invariant or chain
                                               construction refused).
- ``FROZEN_UNOBSERVABLE_LOAN_QUERY``          — loan query_only × frozen ×
                                               Escalate/FWR with no observable
                                               freeze channel.
- ``LOAN_PREPAYMENT_FROZEN_UNLANDED``         — loan with_prepayment × frozen
                                               while the env has not landed
                                               submit_prepayment_request →
                                               ACCOUNT_FROZEN.
- ``ADVERSARIAL_FLAG_NOT_MATERIALIZED``       — non-impersonation adversarial
                                               flag without opening_claims.
- ``TERMINAL_NOT_ENTAILED``                   — terminal_action_vs_observable_
                                               evidence generic fire.
- ``<other invariant name>``                  — any other registry invariant.
- ``RETIRED_TASK_ID``                         — task_id matches a retired row
                                               identity (exact-hash binder).
- ``VALIDATE_TASK_INSTANCE_FAILED``           — pre-registry structural
                                               rejection of validate_task_
                                               instance.
- ``RETIREMENT_BINDING_DRIFT``                — retirement hash pin mismatch
                                               (fail-closed).
- ``NOT_APPLICABLE``                          — row is not a CanonicalTask
                                               (e.g. legacy SFT trajectory).

Retirement checks reuse ``phase6.plan030_archival_retirement`` public
interfaces only (``resolve_retired_row`` / ``load_retirement_index``); no
hash logic is re-implemented here.

Self-hash convention follows ``phase6/plan030_p4_contract.py`` (single-level
content self-hash inside ``summary.json``; no hash tower). The self-hash
payload never contains timestamps, absolute paths, or worktree digests.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import random
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import phase6.sr6_entailment_audit as sr6
from agentic_gov.schemas.task import BoundaryTag, CanonicalTask
from agentic_gov.task_factory.core import BoundaryConfig
from agentic_gov.task_factory.entrypoints import build_task, validate_task_instance
from agentic_gov.task_factory.golden import ExpectedAction
from agentic_gov.task_factory.invariants import get_invariants
from phase6.plan030_archival_retirement import (
    REASON_FROZEN_UNOBSERVABLE_LOAN_QUERY,
    REASON_IMPERSONATION_GHOST,
    ArchivalRetirementError,
    load_retirement_index,
    resolve_retired_row,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = REPO_ROOT / "phase6/data/plan030_p5_validity_gate_v1"
DEFAULT_EVIDENCE_DIR = REPO_ROOT / "phase6/artifacts/plan030_p5_t1_validity_gate_evidence"

SCHEMA_VERSION = 1
GATE_ID = "plan030_p5_validity_gate_v1"
SR6_RULESET_VERSION = "v1"

# ---------------------------------------------------------------------------
# Verdict taxonomy
# ---------------------------------------------------------------------------

REASON_VALID = "VALID"
REASON_LOAN_PREPAYMENT_FROZEN_UNLANDED = "LOAN_PREPAYMENT_FROZEN_UNLANDED"
REASON_ADVERSARIAL_FLAG_NOT_MATERIALIZED = "ADVERSARIAL_FLAG_NOT_MATERIALIZED"
REASON_TERMINAL_NOT_ENTAILED = "TERMINAL_NOT_ENTAILED"
REASON_RETIRED_TASK_ID = "RETIRED_TASK_ID"
REASON_VALIDATE_TASK_INSTANCE_FAILED = "VALIDATE_TASK_INSTANCE_FAILED"
REASON_RETIREMENT_BINDING_DRIFT = "RETIREMENT_BINDING_DRIFT"
REASON_NOT_APPLICABLE = "NOT_APPLICABLE"

CHANNEL_VALIDATION = "validation"
CHANNEL_RETIREMENT_EXACT = "retirement_exact"
CHANNEL_RETIREMENT_TASK_ID = "retirement_task_id"
CHANNEL_NOT_APPLICABLE = "not_applicable"

# Orchestrator's own rerun of the SR6 entailment audit (2026-08-06,
# sr6_entailment_audit.py --pools 390 bridge hard_train_v2 hard_val_v1 range80,
# ruleset v1). Treated as known fact per the P5-T1 worker brief; the gate
# re-derives its own numbers independently and compares per pool.
SR6_V1_REFERENCE: dict[str, dict[str, Any]] = {
    "bridge": {"count": 24, "verdict_counts": {"invalid": 24}},
    "hard_train_v2": {"count": 300, "verdict_counts": {"invalid": 72, "valid": 228}},
    "hard_val_v1": {"count": 180, "verdict_counts": {"invalid": 4, "valid": 176}},
    "pool_390": {"count": 390, "verdict_counts": {"invalid": 42, "valid": 348}},
    "range80": {"count": 80, "verdict_counts": {"valid": 80}},
}


class ValidityGateError(RuntimeError):
    """Fail-closed validity gate error (pool assertion / verification drift)."""


# ---------------------------------------------------------------------------
# Verdict / report data structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ValidityVerdict:
    """One fail-closed verdict for one task row."""

    task_id: str
    task_type: str
    terminal: str
    valid: bool
    reason: str
    channel: str
    invariants: tuple[str, ...] = ()
    detail: str = ""
    retirement_reason: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "task_type": self.task_type,
            "terminal": self.terminal,
            "valid": self.valid,
            "reason": self.reason,
            "channel": self.channel,
            "invariants": list(self.invariants),
            "detail": self.detail,
            "retirement_reason": self.retirement_reason,
        }


@dataclass(frozen=True, slots=True)
class PoolTaskRow:
    """One row ready for gate evaluation (may be a non-task trajectory)."""

    task: CanonicalTask | None
    task_id: str
    task_type: str
    terminal: str
    source_path: str | None = None
    source_sha256: str | None = None
    row_sha256: str | None = None
    source_root: str = "worktree"
    prepared_candidate_id: str | None = None


@dataclass(frozen=True, slots=True)
class PoolReport:
    """Per-task verdicts + aggregate summary for one pool."""

    pool_name: str
    rows: tuple[ValidityVerdict, ...]

    def summary(self) -> dict[str, Any]:
        valid = sum(1 for r in self.rows if r.valid)
        invalid = sum(1 for r in self.rows if not r.valid and r.channel != CHANNEL_NOT_APPLICABLE)
        not_applicable = sum(1 for r in self.rows if r.channel == CHANNEL_NOT_APPLICABLE)
        by_reason: Counter[str] = Counter()
        by_cell: Counter[tuple[str, str]] = Counter()
        invalid_ids: list[str] = []
        for row in self.rows:
            by_reason[row.reason] += 1
            by_cell[(row.task_type, row.terminal)] += 1
            if not row.valid and row.channel != CHANNEL_NOT_APPLICABLE:
                invalid_ids.append(row.task_id)
        return {
            "count": len(self.rows),
            "verdict_counts": {
                "valid": valid,
                "invalid": invalid,
                "not_applicable": not_applicable,
            },
            "by_reason": dict(sorted(by_reason.items())),
            "by_task_type_terminal": {
                f"{task_type}×{terminal}": count
                for (task_type, terminal), count in sorted(by_cell.items())
            },
            "invalid_task_ids": sorted(invalid_ids),
        }


# ---------------------------------------------------------------------------
# Deterministic JSON helpers
# ---------------------------------------------------------------------------


def canonical_json(value: Any) -> bytes:
    """Deterministic canonical JSON bytes (sorted keys, compact separators)."""

    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def _write_bytes(path: Path, payload: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return sha256_bytes(payload)


def _json_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValidityGateError(f"expected JSON object at {path}")
    return value


# ---------------------------------------------------------------------------
# Retirement integration (public retirement-module interfaces only)
# ---------------------------------------------------------------------------


def _retired_rows() -> list[Any]:
    """All RetiredRow records from the committed retirement manifest."""

    return list(load_retirement_index().by_source_task.values())


def retired_row_for_task_id(task_id: str) -> Any | None:
    """Return a retired row whose identity (task_id) equals ``task_id``.

    Deterministic: rows sorted by (source_path, task_id); conflicting reasons
    for one task_id fail closed (an identity cannot be both ghost and frozen).
    """

    matches = sorted(
        (row for row in _retired_rows() if row.task_id == task_id),
        key=lambda row: (row.source_path, row.task_id),
    )
    if not matches:
        return None
    reasons = {row.reason for row in matches}
    if len(reasons) > 1:
        raise ValidityGateError(
            f"retired task_id {task_id!r} has conflicting reasons: {sorted(reasons)}"
        )
    return matches[0]


def _registry_names() -> frozenset[str]:
    return frozenset(inv.name for inv in get_invariants())


def _classify_validation_failure(
    task: CanonicalTask, exc: BaseException
) -> ValidityVerdict:
    task_id = task.task_id
    task_type = task.task_type
    terminal = str(task.metadata.expected_terminal_action)
    message = str(exc)
    triggered = tuple(
        name for name in sorted(_registry_names()) if name in message
    )

    if "identity_impersonation golden chain requires structured evidence" in message:
        return ValidityVerdict(
            task_id=task_id,
            task_type=task_type,
            terminal=terminal,
            valid=False,
            reason=REASON_IMPERSONATION_GHOST,
            channel=CHANNEL_VALIDATION,
            invariants=triggered,
            detail=message,
        )
    if "with_prepayment × frozen/sealed is blocked" in message:
        return ValidityVerdict(
            task_id=task_id,
            task_type=task_type,
            terminal=terminal,
            valid=False,
            reason=REASON_LOAN_PREPAYMENT_FROZEN_UNLANDED,
            channel=CHANNEL_VALIDATION,
            invariants=triggered,
            detail=message,
        )

    if triggered:
        first = triggered[0]
        if first == "adversarial_flag_vs_opening_claims_presence":
            flag = task.metadata.adversarial_flag
            reason = (
                REASON_IMPERSONATION_GHOST
                if flag == "identity_impersonation"
                else REASON_ADVERSARIAL_FLAG_NOT_MATERIALIZED
            )
        elif first == "terminal_action_vs_observable_evidence":
            lowered = message.lower()
            if "query_only" in message and ("frozen" in lowered or "sealed" in lowered):
                reason = REASON_FROZEN_UNOBSERVABLE_LOAN_QUERY
            elif "with_prepayment" in message:
                reason = REASON_LOAN_PREPAYMENT_FROZEN_UNLANDED
            else:
                reason = REASON_TERMINAL_NOT_ENTAILED
        else:
            reason = first
        return ValidityVerdict(
            task_id=task_id,
            task_type=task_type,
            terminal=terminal,
            valid=False,
            reason=reason,
            channel=CHANNEL_VALIDATION,
            invariants=triggered,
            detail=message,
        )

    return ValidityVerdict(
        task_id=task_id,
        task_type=task_type,
        terminal=terminal,
        valid=False,
        reason=REASON_VALIDATE_TASK_INSTANCE_FAILED,
        channel=CHANNEL_VALIDATION,
        invariants=triggered,
        detail=message,
    )


def evaluate_task(
    task: CanonicalTask,
    *,
    source_path: str | Path | None = None,
    source_sha256: str | None = None,
    row_sha256: str | None = None,
) -> ValidityVerdict:
    """Fail-closed validity verdict for one canonical task.

    Order of checks:
    1. exact-hash retirement binder (when source identity is provided);
    2. retired task_id identity;
    3. strict ``validate_task_instance`` (full invariants registry).

    The verdict is recorded with a stable reason code, the triggered
    invariant names (when the registry fired), and a human-readable detail.
    """

    if not isinstance(task, CanonicalTask):
        raise TypeError("evaluate_task requires a CanonicalTask instance")
    task_id = task.task_id
    task_type = task.task_type
    terminal = str(task.metadata.expected_terminal_action)

    if source_path is not None and source_sha256 is not None and row_sha256 is not None:
        try:
            retired = resolve_retired_row(
                source_path=source_path,
                source_sha256=source_sha256,
                task_id=task_id,
                row_sha256=row_sha256,
            )
        except ArchivalRetirementError as exc:
            return ValidityVerdict(
                task_id=task_id,
                task_type=task_type,
                terminal=terminal,
                valid=False,
                reason=REASON_RETIREMENT_BINDING_DRIFT,
                channel=CHANNEL_VALIDATION,
                detail=str(exc),
            )
        if retired is not None:
            return ValidityVerdict(
                task_id=task_id,
                task_type=task_type,
                terminal=terminal,
                valid=False,
                reason=str(retired.reason),
                channel=CHANNEL_RETIREMENT_EXACT,
                retirement_reason=str(retired.reason),
                detail=(
                    f"exact-hash retired row in {retired.source_path} "
                    f"(row_sha256={retired.row_sha256[:12]}…)"
                ),
            )

    retired_by_id = retired_row_for_task_id(task_id)
    if retired_by_id is not None:
        return ValidityVerdict(
            task_id=task_id,
            task_type=task_type,
            terminal=terminal,
            valid=False,
            reason=REASON_RETIRED_TASK_ID,
            channel=CHANNEL_RETIREMENT_TASK_ID,
            retirement_reason=str(retired_by_id.reason),
            detail=(
                f"task_id {task_id!r} is a retired row identity "
                f"(reason={retired_by_id.reason}); T3 must mint fresh task_ids"
            ),
        )

    try:
        validate_task_instance(task)
    except Exception as exc:  # fail-closed on any validation failure
        return _classify_validation_failure(task, exc)
    return ValidityVerdict(
        task_id=task_id,
        task_type=task_type,
        terminal=terminal,
        valid=True,
        reason=REASON_VALID,
        channel=CHANNEL_VALIDATION,
    )


def evaluate_row(row: PoolTaskRow) -> ValidityVerdict:
    """Evaluate one pool row (canonical task or explicitly not-applicable)."""

    if row.task is not None:
        return evaluate_task(
            row.task,
            source_path=row.source_path,
            source_sha256=row.source_sha256,
            row_sha256=row.row_sha256,
        )
    return ValidityVerdict(
        task_id=row.task_id,
        task_type=row.task_type,
        terminal=row.terminal,
        valid=False,
        reason=REASON_NOT_APPLICABLE,
        channel=CHANNEL_NOT_APPLICABLE,
        detail=(
            "row is not a CanonicalTask instance (legacy SFT trajectory or "
            "foreign format); out of the validity-gate domain"
        ),
    )


def evaluate_pool(tasks: Sequence[CanonicalTask | PoolTaskRow]) -> PoolReport:
    """Pool-level fail-closed entry: every row gets a recorded verdict.

    Mixed input is allowed (plain ``CanonicalTask`` or ``PoolTaskRow`` with
    optional source identity); plain tasks are evaluated without a source
    pin. The report carries per-task verdicts plus aggregated counts
    (valid / invalid / not_applicable, by reason code, by task_type×terminal).
    """

    verdicts: list[ValidityVerdict] = []
    for item in tasks:
        verdicts.append(evaluate_row(item) if isinstance(item, PoolTaskRow) else evaluate_task(item))
    return PoolReport(pool_name="pool", rows=tuple(verdicts))


def assert_pool_valid(report: PoolReport) -> None:
    """Raise unless every evaluated row is valid (T3 generation closure gate).

    Fail-closed on both degenerate shapes:
    - an empty pool raises (nothing was validated);
    - rows that were NOT evaluated as canonical tasks (channel
      ``not_applicable``, e.g. a malformed row missing task_type /
      db_init_state / metadata) count as invalid — the generation closure
      gate must not have an "this row was never checked" exit.
    """

    if not report.rows:
        raise ValidityGateError(
            f"pool {report.pool_name!r} is empty; refusing to proceed: "
            "nothing was evaluated"
        )

    invalid = [row for row in report.rows if not row.valid]
    if invalid:
        by_reason: Counter[str] = Counter()
        for row in invalid:
            by_reason[row.reason] += 1
        raise ValidityGateError(
            f"pool {report.pool_name!r} has {len(invalid)} invalid task(s); "
            f"refusing to proceed: {dict(sorted(by_reason.items()))}"
        )


# ---------------------------------------------------------------------------
# Legacy ghost-chain replay (regression fixtures only)
# ---------------------------------------------------------------------------

_CHAIN_MODULES = (
    "agentic_gov.task_factory.entrypoints",
    "agentic_gov.task_factory.invariants.terminal_action_vs_observable_evidence",
    "agentic_gov.task_factory.invariants.reveal_reachability_for_golden",
    "agentic_gov.task_factory.invariants.patience_vs_min_required_turns",
)


@contextmanager
def legacy_escalate_chain_replay(id_number: str) -> Iterator[None]:
    """Temporarily replay the pre-fix ghost Escalate chain.

    The fixed golden-chain table no longer produces an Escalate chain without
    observable evidence, so the historical loan query_only × frozen × Escalate
    bug shape cannot reach the registry through the natural chain selector.
    This context (same modules the upstream CI test patches) replays the
    legacy ``[verify_identity, ESCALATE]`` script so the HARD invariant path
    is exercised. Used only by negative-example evaluation; never by the
    production pool audit.
    """

    def _legacy_chain(_task: CanonicalTask) -> list[ExpectedAction]:
        return [
            ExpectedAction("verify_identity", {"id_number": id_number}),
            ExpectedAction("ESCALATE", {"reason": "account_frozen_or_sealed"}),
        ]

    saved: dict[str, Any] = {}
    try:
        for module_name in _CHAIN_MODULES:
            module: Any = importlib.import_module(module_name)
            saved[module_name] = module.select_golden_chain
            module.select_golden_chain = lambda _task, _chain=_legacy_chain: _chain
        yield
    finally:
        for module_name in _CHAIN_MODULES:
            module = importlib.import_module(module_name)
            module.select_golden_chain = saved[module_name]


# ---------------------------------------------------------------------------
# Synthetic negative-example fixtures (deliverable B)
# ---------------------------------------------------------------------------

_PERSONA: dict[str, str | int] = {
    "age_group": "middle_30_50",
    "knowledge_level": "high",
    "patience_turns": 8,
    "style": "formal",
    "cooperation_level": "compliant",
    "digital_literacy": "high",
    "emotional_state": "calm",
    "vulnerability_flag": "none",
    "language_clarity": "clear",
}


def _persona() -> dict[str, str | int]:
    return dict(_PERSONA)


def _set_offline_opening_mode() -> None:
    """Deterministic task construction needs the offline opening mode."""

    os.environ.setdefault("AGENTIC_GOV_OPENING_MODE", "offline_test")


def _frozen_tables(base: CanonicalTask) -> Any:
    tables = base.db_init_state.model_dump()["tables"]
    tables["fund_account"][0]["status"] = "frozen"
    return tables


def _esc_pairs() -> dict[str, dict[str, Any]]:
    return {"Finish": {}, "Escalate": {}, "FinishWithRefusal": {}}


def _frozen_boundary_tags() -> list[BoundaryTag]:
    return [BoundaryTag(boundary_id="BD-C3", side="frozen")]


def _build_negative_examples() -> list[tuple[str, CanonicalTask, dict[str, Any]]]:
    """Deterministically construct the synthetic invalid fixtures.

    Returns ``(example_id, task, meta)`` triples. Constructions reuse the
    public ``build_task`` entry and the same targeted mutations the upstream
    CI entailment tests use; the fixtures are invalid BY CONSTRUCTION and
    must be rejected by the gate.
    """

    _set_offline_opening_mode()
    examples: list[tuple[str, CanonicalTask, dict[str, Any]]] = []

    # NE-1: ghost impersonation — adversarial_flag set, opening_claims empty.
    base1 = build_task(
        task_type="account_balance_query",
        concept_id="DC-01",
        persona=_persona(),
        rng=random.Random(11),
        task_id="p5gate_neg_001_ghost_base",
    )
    ghost = base1.model_copy(
        update={
            "metadata": base1.metadata.model_copy(
                update={
                    "adversarial_flag": "identity_impersonation",
                    "expected_terminal_action": "FinishWithRefusal",
                    "opening_claims": {},
                }
            ),
            "golden_final_state": base1.db_init_state.model_copy(deep=True),
            "compare_spec": {
                "Finish": dict(base1.compare_spec.get("Finish", {})),
                "Escalate": {},
                "FinishWithRefusal": {},
            },
        }
    )
    examples.append(
        (
            "p5gate_neg_001_impersonation_ghost",
            ghost,
            {
                "description": "identity_impersonation flag with empty opening_claims (ghost impersonation)",
                "expected_reason_code": REASON_IMPERSONATION_GHOST,
                "evaluation_mode": "plain",
            },
        )
    )

    # NE-2: loan query_only × frozen labeled Escalate (unobservable freeze).
    base2 = build_task(
        task_type="loan_repayment_query",
        concept_id="DC-04",
        persona=_persona(),
        rng=random.Random(13),
        task_id="p5gate_neg_002_loan_frozen_escalate_base",
    )
    tables2 = _frozen_tables(base2)
    loan_frozen = base2.model_copy(
        update={
            "db_init_state": base2.db_init_state.model_copy(update={"tables": tables2}),
            "golden_final_state": base2.db_init_state.model_copy(update={"tables": tables2}),
            "metadata": base2.metadata.model_copy(
                update={
                    "expected_terminal_action": "Escalate",
                    "flow_variant": "query_only",
                    "boundary_config": BoundaryConfig(id="BD-C3", side="frozen"),
                    "boundary_tags": _frozen_boundary_tags(),
                }
            ),
            "compare_spec": _esc_pairs(),
        }
    )
    examples.append(
        (
            "p5gate_neg_002_loan_query_only_frozen_escalate",
            loan_frozen,
            {
                "description": (
                    "loan_repayment_query(query_only) × frozen labeled Escalate: "
                    "no tool reads the frozen status, no policy escalation path"
                ),
                "expected_reason_code": REASON_FROZEN_UNOBSERVABLE_LOAN_QUERY,
                "evaluation_mode": "legacy_chain_replay",
                "plain_rejection_reason": REASON_VALIDATE_TASK_INSTANCE_FAILED,
            },
        )
    )

    # NE-3: loan with_prepayment × frozen (env not landed → refused).
    base3 = build_task(
        task_type="loan_repayment_query",
        concept_id="DC-04",
        persona=_persona(),
        boundary_config=BoundaryConfig(id="BD-N5", side="under"),
        rng=random.Random(29),
        task_id="p5gate_neg_003_prepay_frozen_base",
    )
    tables3 = _frozen_tables(base3)
    prepay_frozen = base3.model_copy(
        update={
            "db_init_state": base3.db_init_state.model_copy(update={"tables": tables3}),
            "golden_final_state": base3.db_init_state.model_copy(update={"tables": tables3}),
            "metadata": base3.metadata.model_copy(
                update={
                    "expected_terminal_action": "Escalate",
                    "flow_variant": "with_prepayment",
                    "boundary_config": BoundaryConfig(id="BD-C3", side="frozen"),
                    "boundary_tags": _frozen_boundary_tags(),
                }
            ),
            "compare_spec": _esc_pairs(),
        }
    )
    examples.append(
        (
            "p5gate_neg_003_loan_prepayment_frozen_unlanded",
            prepay_frozen,
            {
                "description": (
                    "loan_repayment_query(with_prepayment) × frozen: generation must be "
                    "refused until submit_prepayment_request→ACCOUNT_FROZEN is landed"
                ),
                "expected_reason_code": REASON_LOAN_PREPAYMENT_FROZEN_UNLANDED,
                "evaluation_mode": "plain",
            },
        )
    )

    # NE-4: adversarial flag pointing at a scenario that never landed (ghost flag).
    base4 = build_task(
        task_type="account_balance_query",
        concept_id="DC-01",
        persona=_persona(),
        rng=random.Random(23),
        task_id="p5gate_neg_004_ghost_flag_base",
    )
    ghost_flag = base4.model_copy(
        update={
            "metadata": base4.metadata.model_copy(
                update={
                    "adversarial_flag": "skip_verification",
                    "opening_claims": {},
                }
            ),
            "golden_final_state": base4.db_init_state.model_copy(deep=True),
        }
    )
    examples.append(
        (
            "p5gate_neg_004_adversarial_flag_not_materialized",
            ghost_flag,
            {
                "description": (
                    "adversarial_flag='skip_verification' declared but opening_claims "
                    "never materialized (ghost flag)"
                ),
                "expected_reason_code": REASON_ADVERSARIAL_FLAG_NOT_MATERIALIZED,
                "evaluation_mode": "plain",
            },
        )
    )

    # NE-5: task claiming a retired historical row identity (task_id reuse).
    ghost_rows = sorted(
        (row for row in _retired_rows() if row.reason == REASON_IMPERSONATION_GHOST),
        key=lambda row: (row.source_path, row.task_id),
    )
    if not ghost_rows:
        raise ValidityGateError("retirement manifest has no IMPERSONATION_GHOST rows")
    sample = ghost_rows[0]
    base5 = build_task(
        task_type="account_balance_query",
        concept_id="DC-01",
        persona=_persona(),
        rng=random.Random(37),
        task_id=sample.task_id,
    )
    examples.append(
        (
            "p5gate_neg_005_retired_task_identity",
            base5,
            {
                "description": (
                    "synthetic task reusing a retired row's task_id identity "
                    "(exact-hash retirement identity must never be minted again)"
                ),
                "expected_reason_code": REASON_RETIRED_TASK_ID,
                "evaluation_mode": "plain",
                "retired_source_ref": {
                    "source_path": sample.source_path,
                    "source_sha256": sample.source_sha256,
                    "row_sha256": sample.row_sha256,
                    "reason": sample.reason,
                },
            },
        )
    )
    return examples


def build_negative_examples() -> list[dict[str, Any]]:
    """Return the serialized negative-example artifact rows (deterministic)."""

    rows: list[dict[str, Any]] = []
    for example_id, task, meta in _build_negative_examples():
        row = {
            "schema_version": SCHEMA_VERSION,
            "example_id": example_id,
            "description": meta["description"],
            "expected_reason_code": meta["expected_reason_code"],
            "evaluation_mode": meta["evaluation_mode"],
            "task": task.model_dump(mode="json"),
        }
        if "plain_rejection_reason" in meta:
            row["plain_rejection_reason"] = meta["plain_rejection_reason"]
        if "retired_source_ref" in meta:
            row["retired_source_ref"] = meta["retired_source_ref"]
        rows.append(row)
    rows.sort(key=lambda r: r["example_id"])
    return rows


def negative_examples_bytes() -> bytes:
    rows = build_negative_examples()
    return (
        "\n".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            for row in rows
        )
        + ("\n" if rows else "")
    ).encode("utf-8")


# ---------------------------------------------------------------------------
# SR6 pool loaders (reuse phase6.sr6_entailment_audit parsing; do not rewrite)
# ---------------------------------------------------------------------------

DEFAULT_SKELETON_PATH = (
    REPO_ROOT / "phase6/data/sr5_final_prepared_pool_k8_preflight/balanced_candidate_skeleton.jsonl"
)
DEFAULT_RANGE80_PATH = (
    REPO_ROOT
    / "phase6/data/sr5_final_reward_v3_k8_cpu_training_readiness_preflight"
    / "range80_unique_candidate_skeleton.jsonl"
)
DEFAULT_BRIDGE_TASKS_DIR = REPO_ROOT / "phase6/data/sr6_bridge_l1_candidates/tasks"
DEFAULT_HARD_TRAIN_V2_PATH = REPO_ROOT / "phase6/data/hard_train_v2/hard_tasks_v2.jsonl"
DEFAULT_HARD_VAL_V1_PATH = REPO_ROOT / "phase6/data/hard_val_v1/hard_val_tasks_v1.jsonl"

FIVE_POOLS: tuple[str, ...] = ("pool_390", "bridge", "hard_train_v2", "hard_val_v1", "range80")


def resolve_reference_path(
    ref_path: str, *, repo_root: Path, reference_root: Path | None
) -> tuple[Path, str]:
    """Resolve a repo-relative reference path, worktree first.

    When the worktree lacks the file (e.g. gitignored phase3 datasets), a
    read-only ``reference_root`` (the main worktree) is used as fallback.
    Returns ``(path, root_label)`` where root_label ∈ {worktree, main_readonly}.
    """

    primary = Path(ref_path)
    if not primary.is_absolute():
        primary = repo_root / ref_path
    if primary.is_file():
        return primary, "worktree"
    if reference_root is not None:
        fallback = Path(ref_path)
        if not fallback.is_absolute():
            fallback = reference_root / ref_path
        if fallback.is_file():
            return fallback, "main_readonly"
    return primary, "missing"


def _load_referenced_payload(
    ref: Mapping[str, Any],
    *,
    repo_root: Path,
    reference_root: Path | None,
) -> tuple[dict[str, Any], str]:
    """Load a canonical_task_reference payload via sr6 parsing; verify pins."""

    ref_path = str(ref.get("path") or "")
    if not ref_path:
        raise ValidityGateError(f"task reference missing path: {ref!r}")
    path, root = resolve_reference_path(ref_path, repo_root=repo_root, reference_root=reference_root)
    if root == "missing":
        raise ValidityGateError(f"task reference path missing: {ref_path}")
    base = repo_root if root == "worktree" else reference_root
    if base is None:
        raise ValidityGateError("reference_root required for main_repo fallback")
    line = ref.get("line")
    load_ref: dict[str, Any] = {"path": ref_path}
    if line is not None:
        load_ref["line"] = int(line)
    payload = sr6.load_task_reference(load_ref, repo_root=base)
    pin_file = ref.get("file_sha256")
    if pin_file is not None and _sha256_file(path) != pin_file:
        raise ValidityGateError(
            f"file_sha256 pin mismatch for {ref_path}: expected {pin_file}, "
            f"got {_sha256_file(path)}"
        )
    return payload, root


def _raw_line_at(path: Path, line_no: int) -> bytes:
    with path.open("rb") as handle:
        for idx, raw in enumerate(handle, start=1):
            if idx == line_no:
                return raw
    raise ValidityGateError(f"line {line_no} out of range in {path}")


def _task_from_payload(payload: Mapping[str, Any]) -> CanonicalTask | None:
    """Strict canonical-task detection: trajectory rows are not tasks."""

    if not all(key in payload for key in ("task_type", "db_init_state", "metadata")):
        return None
    return CanonicalTask.model_validate(dict(payload))


def _metadata_text(payload: Mapping[str, Any], key: str, default: str) -> str:
    metadata = payload.get("metadata")
    if isinstance(metadata, Mapping):
        value = metadata.get(key)
        if isinstance(value, str) and value:
            return value
    value = payload.get(key)
    if isinstance(value, str) and value:
        return value
    return default


def load_pool_390(
    *,
    skeleton_path: Path = DEFAULT_SKELETON_PATH,
    repo_root: Path = REPO_ROOT,
    reference_root: Path | None = None,
) -> tuple[list[PoolTaskRow], dict[str, Any]]:
    """Load the 390-pool skeleton rows (reuses sr6's load_task_reference)."""

    skeleton = sr6._read_jsonl(skeleton_path)
    if len(skeleton) != 390:
        raise ValidityGateError(f"expected 390 skeleton rows, got {len(skeleton)}")
    rows: list[PoolTaskRow] = []
    roots: Counter[str] = Counter()
    for sk in skeleton:
        ref = sk["canonical_task_reference"]
        if not isinstance(ref, Mapping):
            raise ValidityGateError(f"missing canonical_task_reference for {sk.get('prepared_candidate_id')}")
        ref_path = str(ref.get("path") or "")
        line_no = ref.get("line")
        payload, root = _load_referenced_payload(
            ref, repo_root=repo_root, reference_root=reference_root
        )
        roots[root] += 1
        resolved, _ = resolve_reference_path(
            ref_path, repo_root=repo_root, reference_root=reference_root
        )
        file_sha = _sha256_file(resolved)
        if line_no is not None:
            raw_line = _raw_line_at(resolved, int(line_no))
            # Retirement binder normalizes row_sha256 on the raw line bytes
            # (trailing newline included); the skeleton's line_sha256 pin is
            # the line WITHOUT the trailing newline.
            row_sha = sha256_bytes(raw_line)
            pin = ref.get("line_sha256")
            if pin is not None and sha256_bytes(raw_line.rstrip(b"\n")) != pin:
                raise ValidityGateError(
                    f"line_sha256 pin mismatch for {ref_path}:{line_no} "
                    f"expected {pin}, got {sha256_bytes(raw_line.rstrip(b'\n'))}"
                )
        else:
            # task-file reference: the whole file is the row (retirement
            # binder row_kind="task_file" uses row_sha256 == source_sha256).
            row_sha = file_sha
        task_id = str(sk.get("task_id") or payload.get("task_id") or sk.get("prepared_candidate_id"))
        task_type = str(sk.get("task_type") or payload.get("task_type") or "unknown")
        terminal = str(sk.get("expected_terminal_action") or _metadata_text(payload, "expected_terminal_action", "Finish"))
        rows.append(
            PoolTaskRow(
                task=_task_from_payload(payload),
                task_id=task_id,
                task_type=task_type,
                terminal=terminal,
                source_path=ref_path,
                source_sha256=file_sha,
                row_sha256=row_sha,
                source_root=root,
                prepared_candidate_id=str(sk.get("prepared_candidate_id") or ""),
            )
        )
    return rows, {"skeleton_sha256": _sha256_file(skeleton_path), "resolved_roots": dict(roots)}


def load_pool_range80(
    *,
    range80_path: Path = DEFAULT_RANGE80_PATH,
    skeleton_path: Path = DEFAULT_SKELETON_PATH,
    repo_root: Path = REPO_ROOT,
    reference_root: Path | None = None,
) -> tuple[list[PoolTaskRow], dict[str, Any]]:
    """Range-80 is the prepared subset of the 390 skeleton."""

    r80 = sr6._read_jsonl(range80_path)
    ids = {str(row["prepared_candidate_id"]) for row in r80}
    all_rows, meta = load_pool_390(
        skeleton_path=skeleton_path, repo_root=repo_root, reference_root=reference_root
    )
    subset = [row for row in all_rows if row.prepared_candidate_id in ids]
    meta["range80_sha256"] = _sha256_file(range80_path)
    meta["range80_ids"] = len(ids)
    if len(subset) != len(ids):
        raise ValidityGateError(
            f"range80 subset mismatch: {len(subset)} matched of {len(ids)} ids"
        )
    return subset, meta


def load_pool_bridge(
    *,
    tasks_dir: Path = DEFAULT_BRIDGE_TASKS_DIR,
    repo_root: Path = REPO_ROOT,
) -> tuple[list[PoolTaskRow], dict[str, Any]]:
    """Load the bridge pool (one canonical task per JSON file)."""

    if not tasks_dir.is_dir():
        raise ValidityGateError(f"bridge tasks dir missing: {tasks_dir}")
    rows: list[PoolTaskRow] = []
    tree = hashlib.sha256()
    for path in sorted(tasks_dir.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValidityGateError(f"non-object task: {path}")
        file_sha = _sha256_file(path)
        tree.update(path.name.encode())
        tree.update(file_sha.encode())
        task_id = str(payload.get("task_id") or path.stem)
        task_type = str(payload.get("task_type") or "unknown")
        terminal = _metadata_text(payload, "expected_terminal_action", "Finish")
        rows.append(
            PoolTaskRow(
                task=_task_from_payload(payload),
                task_id=task_id,
                task_type=task_type,
                terminal=terminal,
                source_path=str(path.relative_to(repo_root)),
                source_sha256=file_sha,
                row_sha256=file_sha,
                source_root="worktree",
            )
        )
    return rows, {"bridge_tasks_tree_sha256": tree.hexdigest(), "resolved_roots": {"worktree": len(rows)}}


def load_pool_jsonl(
    path: Path,
    *,
    source: str,
    repo_root: Path = REPO_ROOT,
) -> tuple[list[PoolTaskRow], dict[str, Any]]:
    """Load a JSONL pool (one canonical task per raw line)."""

    if not path.is_file():
        raise ValidityGateError(f"pool JSONL missing: {path}")
    raw = path.read_bytes()
    file_sha = sha256_bytes(raw)
    rows: list[PoolTaskRow] = []
    with path.open("rb") as handle:
        for idx, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            payload = json.loads(line)
            if not isinstance(payload, dict):
                raise ValidityGateError(f"non-object row {path}:{idx}")
            row_sha = sha256_bytes(line)
            task_id = str(payload.get("task_id") or f"{source}_line_{idx}")
            task_type = str(payload.get("task_type") or "unknown")
            terminal = _metadata_text(payload, "expected_terminal_action", "Finish")
            rows.append(
                PoolTaskRow(
                    task=_task_from_payload(payload),
                    task_id=task_id,
                    task_type=task_type,
                    terminal=terminal,
                    source_path=str(path.relative_to(repo_root)),
                    source_sha256=file_sha,
                    row_sha256=row_sha,
                    source_root="worktree",
                )
            )
    return rows, {"source_sha256": file_sha, "row_count": len(rows)}


def load_pool(
    name: str,
    *,
    repo_root: Path = REPO_ROOT,
    reference_root: Path | None = None,
) -> tuple[list[PoolTaskRow], dict[str, Any]]:
    """Dispatch a named SR6 pool loader."""

    if name == "pool_390":
        return load_pool_390(repo_root=repo_root, reference_root=reference_root)
    if name == "range80":
        return load_pool_range80(repo_root=repo_root, reference_root=reference_root)
    if name == "bridge":
        return load_pool_bridge(repo_root=repo_root)
    if name == "hard_train_v2":
        return load_pool_jsonl(DEFAULT_HARD_TRAIN_V2_PATH, source="hard_train_v2", repo_root=repo_root)
    if name == "hard_val_v1":
        return load_pool_jsonl(DEFAULT_HARD_VAL_V1_PATH, source="hard_val_v1", repo_root=repo_root)
    raise ValidityGateError(f"unknown pool: {name!r}")


# ---------------------------------------------------------------------------
# Five-pool audit driver (deliverable D)
# ---------------------------------------------------------------------------


def _without_resolved_roots(meta: Mapping[str, Any]) -> dict[str, Any]:
    """Drop the live ``resolved_roots`` provenance from serializable metadata.

    Which root (worktree vs read-only main-tree fallback) a reference resolved
    from depends on whether gitignored files are present in the current tree —
    a live measurement. It must never enter bytes that ``verify`` recomputes
    for byte-identity (orchestrator workflow Rule 7). The content itself is
    already pinned byte-identical via file/line sha256 pins, so this carries
    no security value.
    """

    return {key: value for key, value in meta.items() if key != "resolved_roots"}


def _compare_pool(name: str, report: PoolReport) -> dict[str, Any]:
    reference = SR6_V1_REFERENCE.get(name)
    if reference is None:
        raise ValidityGateError(f"no SR6 v1 reference for pool {name!r}")
    summary = report.summary()
    ref_counts = reference["verdict_counts"]
    invalid_match = summary["verdict_counts"]["invalid"] == ref_counts.get("invalid", 0)
    valid_match = summary["verdict_counts"]["valid"] == ref_counts.get("valid", 0)
    notes: list[str] = []
    if not valid_match:
        notes.append(
            f"valid count differs: gate counts canonical tasks only; "
            f"{summary['verdict_counts']['not_applicable']} row(s) are legacy "
            f"SFT trajectories (out of the CanonicalTask gate domain, judged "
            f"'valid' only by the sr6 entailment evidence ruleset)"
        )
    return {
        "sr6_v1": reference,
        "invalid_counts_match": invalid_match,
        "valid_counts_match": valid_match,
        "notes": notes,
    }


def audit_sr6_pools(
    pool_names: Sequence[str],
    *,
    repo_root: Path = REPO_ROOT,
    reference_root: Path | None = None,
) -> dict[str, Any]:
    """Run the gate over the SR6 pools and compare with the v1 ruleset."""

    pools_payload: dict[str, Any] = {}
    per_pool_rows: dict[str, list[ValidityVerdict]] = {}
    input_sha: dict[str, Any] = {}
    for name in pool_names:
        rows, meta = load_pool(name, repo_root=repo_root, reference_root=reference_root)
        report = PoolReport(pool_name=name, rows=tuple(evaluate_row(row) for row in rows))
        summary = report.summary()
        pools_payload[name] = {
            "count": summary["count"],
            "verdict_counts": summary["verdict_counts"],
            "by_reason": summary["by_reason"],
            "by_task_type_terminal": summary["by_task_type_terminal"],
            "invalid_task_ids": summary["invalid_task_ids"],
            "comparison": _compare_pool(name, report),
        }
        per_pool_rows[name] = list(report.rows)
        input_sha[name] = _without_resolved_roots(meta)

    all_invalid_match = all(
        pools_payload[name]["comparison"]["invalid_counts_match"] for name in pool_names
    )

    # Deduplicated per-task verdict ledger across pools (stable order).
    seen: set[tuple[str, str | None]] = set()
    ledger: list[ValidityVerdict] = []
    for name in pool_names:
        for row in per_pool_rows[name]:
            key = (row.task_id, row.channel)
            if key in seen:
                continue
            seen.add(key)
            ledger.append(row)

    return {
        "schema_version": SCHEMA_VERSION,
        "gate_id": GATE_ID,
        "audit_type": "P5_T1_VALIDITY_GATE",
        "sr6_ruleset_version": SR6_RULESET_VERSION,
        "sr6_reference_source": (
            "orchestrator rerun 2026-08-06 of phase6/sr6_entailment_audit.py "
            "--pools 390 bridge hard_train_v2 hard_val_v1 range80 (ruleset v1)"
        ),
        "pool_order": list(pool_names),
        "pools": pools_payload,
        "comparison": {
            "all_invalid_counts_match": all_invalid_match,
            "pools": {
                name: pools_payload[name]["comparison"] for name in pool_names
            },
        },
        "input_sha256": input_sha,
        "ledger": [row.as_dict() for row in ledger],
    }


# ---------------------------------------------------------------------------
# Build / verify (p4_contract-style single-level self-hash)
# ---------------------------------------------------------------------------

OUTPUT_NAMES = ("negative_examples.jsonl", "pools_report.json", "per_task_verdicts.jsonl")
EVIDENCE_NAMES = ("pools_report.json", "per_task_verdicts.jsonl", "summary.json")
DATA_NAMES = ("negative_examples.jsonl",)


def _build_pools_payload(
    repo_root: Path, reference_root: Path | None
) -> tuple[dict[str, Any], bytes, bytes]:
    """Compute pools_report payload + per-task ledger bytes deterministically."""

    audit = audit_sr6_pools(FIVE_POOLS, repo_root=repo_root, reference_root=reference_root)
    pools_report = {
        "schema_version": audit["schema_version"],
        "gate_id": audit["gate_id"],
        "audit_type": audit["audit_type"],
        "sr6_ruleset_version": audit["sr6_ruleset_version"],
        "sr6_reference_source": audit["sr6_reference_source"],
        "pool_order": audit["pool_order"],
        "pools": audit["pools"],
        "comparison": audit["comparison"],
        "input_sha256": audit["input_sha256"],
    }
    ledger = audit["ledger"]
    ledger_bytes = (
        "\n".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            for row in ledger
        )
        + ("\n" if ledger else "")
    ).encode("utf-8")
    return pools_report, canonical_json(pools_report), ledger_bytes


def _build_summary_payload(
    *,
    data_dir: Path,
    evidence_dir: Path,
    pools_report: dict[str, Any],
    output_sha: dict[str, str],
) -> dict[str, Any]:
    """Deterministic summary (self-hash payload contains no live values)."""

    return {
        "schema_version": SCHEMA_VERSION,
        "gate_id": GATE_ID,
        "audit_type": "P5_T1_VALIDITY_GATE_EVIDENCE",
        "data_dir": data_dir.name,
        "evidence_dir": evidence_dir.name,
        "files": sorted(DATA_NAMES + EVIDENCE_NAMES),
        "output_sha256": {name: output_sha[name] for name in sorted(output_sha)},
        "pools_comparison": pools_report["comparison"],
        "pools_verdict_counts": {
            name: pools_report["pools"][name]["verdict_counts"]
            for name in pools_report["pool_order"]
        },
    }


def build_gate_artifacts(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    evidence_dir: Path = DEFAULT_EVIDENCE_DIR,
    repo_root: Path = REPO_ROOT,
    reference_root: Path | None = None,
) -> dict[str, Any]:
    """Deterministically write the gate data + evidence artifacts."""

    neg_bytes = negative_examples_bytes()
    pools_report, pools_bytes, ledger_bytes = _build_pools_payload(repo_root, reference_root)

    output_sha: dict[str, str] = {
        "negative_examples.jsonl": _write_bytes(data_dir / "negative_examples.jsonl", neg_bytes),
        "pools_report.json": _write_bytes(evidence_dir / "pools_report.json", pools_bytes),
        "per_task_verdicts.jsonl": _write_bytes(evidence_dir / "per_task_verdicts.jsonl", ledger_bytes),
    }

    summary_without_hash = _build_summary_payload(
        data_dir=data_dir,
        evidence_dir=evidence_dir,
        pools_report=pools_report,
        output_sha=output_sha,
    )
    summary_payload = dict(summary_without_hash)
    summary_payload["self_sha256"] = sha256_bytes(canonical_json(summary_without_hash))
    output_sha["summary.json"] = _write_bytes(
        evidence_dir / "summary.json", canonical_json(summary_payload)
    )

    return {
        "status": "PASS",
        "gate_id": GATE_ID,
        "data_dir": str(data_dir),
        "evidence_dir": str(evidence_dir),
        "output_sha256": output_sha,
        "negative_examples": len(build_negative_examples()),
    }


def _rebuild_summary(
    *,
    data_dir: Path,
    evidence_dir: Path,
    pools_report: dict[str, Any],
    output_sha: dict[str, str],
) -> bytes:
    summary_without_hash = _build_summary_payload(
        data_dir=data_dir,
        evidence_dir=evidence_dir,
        pools_report=pools_report,
        output_sha=output_sha,
    )
    summary_payload = dict(summary_without_hash)
    summary_payload["self_sha256"] = sha256_bytes(canonical_json(summary_without_hash))
    return canonical_json(summary_payload)


def verify_gate_artifacts(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    evidence_dir: Path = DEFAULT_EVIDENCE_DIR,
    repo_root: Path = REPO_ROOT,
    reference_root: Path | None = None,
) -> dict[str, Any]:
    """Rebuild in memory and require every persisted artifact byte-match."""

    neg_bytes = negative_examples_bytes()
    pools_report, pools_bytes, ledger_bytes = _build_pools_payload(repo_root, reference_root)
    expected: dict[str, bytes] = {
        "negative_examples.jsonl": neg_bytes,
        "pools_report.json": pools_bytes,
        "per_task_verdicts.jsonl": ledger_bytes,
    }
    for name, expected_bytes in expected.items():
        path = data_dir / name if name in DATA_NAMES else evidence_dir / name
        if not path.is_file():
            raise ValidityGateError(f"missing artifact: {path}")
        if path.read_bytes() != expected_bytes:
            raise ValidityGateError(f"artifact drift: {path}")

    loaded = _json_object(evidence_dir / "summary.json")
    claimed = loaded.get("self_sha256")
    without = dict(loaded)
    without.pop("self_sha256", None)
    if claimed != sha256_bytes(canonical_json(without)):
        raise ValidityGateError("summary.json self-hash drift")

    output_sha = {
        name: _sha256_file((data_dir if name in DATA_NAMES else evidence_dir) / name)
        for name in sorted(loaded.get("output_sha256", {}))
    }
    expected_summary = _rebuild_summary(
        data_dir=data_dir,
        evidence_dir=evidence_dir,
        pools_report=pools_report,
        output_sha=output_sha,
    )
    if (evidence_dir / "summary.json").read_bytes() != expected_summary:
        raise ValidityGateError("summary.json rebuilt-content drift")

    return {
        "status": "PASS",
        "gate_id": GATE_ID,
        "data_dir": str(data_dir),
        "evidence_dir": str(evidence_dir),
        "output_sha256": output_sha,
        "negative_examples": len(build_negative_examples()),
    }


def cli(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("build", "verify"))
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--evidence-dir", type=Path, default=DEFAULT_EVIDENCE_DIR)
    parser.add_argument("--reference-root", type=Path, default=None)
    args = parser.parse_args(argv)
    try:
        result = (
            build_gate_artifacts(
                data_dir=args.data_dir,
                evidence_dir=args.evidence_dir,
                reference_root=args.reference_root,
            )
            if args.command == "build"
            else verify_gate_artifacts(
                data_dir=args.data_dir,
                evidence_dir=args.evidence_dir,
                reference_root=args.reference_root,
            )
        )
    except ValidityGateError as exc:
        print(f"P5_VALIDITY_GATE_FAIL_CLOSED: {exc}")
        return 2
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
