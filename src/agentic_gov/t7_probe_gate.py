"""Phase 6 T7 new-instance probe-gate: candidate manifest + sidecar classifier.

This module implements the **data-side admission gate** for all accepted T5
hard instances.  It is split into two pure-function seams that are independent
of model execution:

1. **Candidate manifest** — enumerates every accepted T5 hard instance exactly
   once in a deterministic JSONL manifest, carrying the fields the T1 probe
   runner needs (task ID, family ID, task type, expected terminal action,
   source artifact/version, pair bookkeeping, ...).

2. **Post-probe classifier** — joins candidate rows to a complete T1 sidecar by
   exact task ID, validates sidecar integrity, and routes each admission unit
   to one of three buckets:

   * ``learnable`` → training manifest
   * ``too_hard``  → curriculum queue
   * ``easy``      → canary manifest

**Fail-closed default**: :func:`classify_candidates` with ``strict=True``
(default) admits **nothing** unless every candidate joins exactly.  Any
missing, duplicate, extra, malformed, inconsistent, or pair-incomplete
rejection causes the entire batch to fail closed.  Use ``strict=False`` for a
diagnostics-only partial mode that admits joinable candidates while collecting
rejections.

No unprobed task may enter the training manifest.  Contrast-pair atomicity
(D6/T3) is preserved: an admission unit is never split across buckets in a way
that violates the pair contract ("any side learnable → whole pair kept").

The classifier never imports or calls model execution code.  It consumes only
JSONL rows.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

# Reuse T5 invariants and T1 sidecar constants without importing probe execution.
from agentic_gov.hard_instance_generator import (
    SYNTHESIS_STAGE,
    assert_family_disjoint,
    load_reserved_families,
    resolve_stream1_dataset_root,
)

# ---------------------------------------------------------------------------
# Constants — mirror T1 sidecar schema without importing free_rollout_eval.
# ---------------------------------------------------------------------------

LearnabilityBucket = Literal["easy", "learnable", "too_hard"]

LEARNABILITY_BUCKETS: frozenset[str] = frozenset({"easy", "learnable", "too_hard"})

BUCKET_LEARNABLE: LearnabilityBucket = "learnable"
BUCKET_TOO_HARD: LearnabilityBucket = "too_hard"
BUCKET_EASY: LearnabilityBucket = "easy"

# Required sidecar fields that every row must carry.
REQUIRED_SIDECAR_FIELDS: frozenset[str] = frozenset(
    {
        "task_id",
        "task_type",
        "expected_terminal_action",
        "k",
        "success_count",
        "pass_rate",
        "learnability_bucket",
        "pass_criterion",
        "probe_checkpoint",
        "probe_date",
    }
)

# Destination labels for routed outputs.
DEST_TRAINING = "training_manifest"
DEST_CURRICULUM = "curriculum_queue"
DEST_CANARY = "canary_manifest"

BUCKET_TO_DESTINATION: dict[str, str] = {
    BUCKET_LEARNABLE: DEST_TRAINING,
    BUCKET_TOO_HARD: DEST_CURRICULUM,
    BUCKET_EASY: DEST_CANARY,
}

# Source artifact identifiers for the committed T5 batch.
DEFAULT_SOURCE_ARTIFACT = "hard_instances_v1"
DEFAULT_SOURCE_VERSION = "v1"


class SidecarJoinError(ValueError):
    """Raised when a sidecar row fails strict join validation."""


# ---------------------------------------------------------------------------
# Candidate row
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CandidateRow:
    """One deterministic candidate for the T7 probe gate."""

    task_id: str
    family_id: str
    task_type: str
    expected_terminal_action: str
    synthesis_dimension: str
    concept_id: str
    recovery_code: str | None
    flow_variant: str | None
    pair_id: str | None
    pair_side: str | None
    naturalization_of: str | None
    source_artifact: str
    source_version: str
    generator_seed: int
    policy_id: str
    policy_version: str

    # ---- derived helpers ------------------------------------------------

    @property
    def admission_unit_key(self) -> str:
        """Return the pair-safe admission unit key.

        Tasks without ``pair_id`` are individual units keyed by task_id.
        Paired tasks share a unit keyed by the canonical pair identity so the
        classifier can enforce atomicity.
        """

        if self.pair_id:
            if self.pair_id.endswith("__nat"):
                canonical = self.naturalization_of or self.pair_id.removesuffix("__nat")
                return f"pair:{canonical}"
            return f"pair:{self.pair_id}"
        return f"task:{self.task_id}"

    def to_jsonable(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Candidate manifest construction
# ---------------------------------------------------------------------------


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(dict(row), ensure_ascii=False, sort_keys=True) + "\n")


def build_candidate_manifest(
    hard_tasks_path: Path,
    generation_manifest_path: Path,
    *,
    source_artifact: str = DEFAULT_SOURCE_ARTIFACT,
    source_version: str = DEFAULT_SOURCE_VERSION,
) -> list[CandidateRow]:
    """Build a deterministic candidate manifest from committed T5 artifacts.

    Reads ``hard_tasks_v1.jsonl`` (the accepted task payloads) and
    ``generation_manifest.jsonl`` (the audit records) and produces one
    :class:`CandidateRow` per accepted task, sorted by ``task_id`` for
    deterministic output.

    Raises :class:`ValueError` if the two files disagree on accepted task sets
    or if duplicates are found.
    """

    tasks = _read_jsonl(hard_tasks_path)
    manifest_rows = _read_jsonl(generation_manifest_path)

    # Index accepted manifest rows by task_id.
    accepted_manifest: dict[str, dict[str, Any]] = {}
    for row in manifest_rows:
        if not row.get("accepted"):
            continue
        tid = str(row.get("task_id") or "")
        if not tid:
            raise ValueError("generation_manifest has accepted row with empty task_id")
        if tid in accepted_manifest:
            raise ValueError(f"duplicate accepted task_id in generation_manifest: {tid!r}")
        accepted_manifest[tid] = row

    # Index task payloads by task_id.
    task_payloads: dict[str, dict[str, Any]] = {}
    for task in tasks:
        tid = str(task.get("task_id") or "")
        if not tid:
            raise ValueError("hard_tasks_v1.jsonl has row with empty task_id")
        if tid in task_payloads:
            raise ValueError(f"duplicate task_id in hard_tasks_v1.jsonl: {tid!r}")
        task_payloads[tid] = task

    # The accepted manifest set and the task payload set must be identical.
    manifest_ids = set(accepted_manifest)
    payload_ids = set(task_payloads)
    if manifest_ids != payload_ids:
        only_manifest = sorted(manifest_ids - payload_ids)
        only_payload = sorted(payload_ids - manifest_ids)
        raise ValueError(
            "generation_manifest accepted set != hard_tasks payload set; "
            f"only_in_manifest={only_manifest[:5]} only_in_payload={only_payload[:5]}"
        )

    candidates: list[CandidateRow] = []
    for tid in sorted(task_payloads):
        task = task_payloads[tid]
        rec = accepted_manifest[tid]
        md = task.get("metadata") or {}

        pair_id = md.get("pair_id")
        pair_side = md.get("pair_side")
        naturalization_of = md.get("naturalization_of")

        candidate = CandidateRow(
            task_id=tid,
            family_id=str(md.get("family_id") or rec.get("family_id") or ""),
            task_type=str(task.get("task_type") or rec.get("task_type") or ""),
            expected_terminal_action=str(
                md.get("expected_terminal_action") or rec.get("expected_terminal_action") or ""
            ),
            synthesis_dimension=str(rec.get("synthesis_dimension") or ""),
            concept_id=str(rec.get("concept_id") or ""),
            recovery_code=rec.get("recovery_code"),
            flow_variant=rec.get("flow_variant"),
            pair_id=pair_id if isinstance(pair_id, str) and pair_id else None,
            pair_side=pair_side if isinstance(pair_side, str) and pair_side else None,
            naturalization_of=(
                naturalization_of
                if isinstance(naturalization_of, str) and naturalization_of
                else None
            ),
            source_artifact=source_artifact,
            source_version=source_version,
            generator_seed=int(rec.get("seed") or 0),
            policy_id=str(task.get("policy_id") or ""),
            policy_version=str(task.get("policy_version") or ""),
        )

        # Validate non-empty required fields (Fix 5).
        _validate_candidate_fields(candidate)
        candidates.append(candidate)

    return candidates


def _validate_candidate_fields(row: CandidateRow) -> None:
    """Validate that a CandidateRow has non-empty required fields."""

    empty_fields: list[str] = []
    for field_name in (
        "task_id",
        "family_id",
        "task_type",
        "expected_terminal_action",
        "synthesis_dimension",
        "concept_id",
        "source_artifact",
        "source_version",
        "policy_id",
        "policy_version",
    ):
        val = getattr(row, field_name)
        if not isinstance(val, str) or not val:
            empty_fields.append(field_name)
    if empty_fields:
        raise ValueError(
            f"CandidateRow task_id={row.task_id!r} has empty required fields: {empty_fields}"
        )


def validate_candidate_manifest(
    candidates: Sequence[CandidateRow],
    *,
    reserved_families: set[str] | None = None,
    generation_summary_path: Path | None = None,
) -> dict[str, Any]:
    """Validate candidate uniqueness, family disjointness, and payload invariants.

    Family disjointness proof is required.  When ``reserved_families`` is
    provided (live Stream1 dataset available), it is used for a live overlap
    check.  When it is ``None``, the committed ``generation_summary.json`` at
    ``generation_summary_path`` is loaded as fallback evidence.  If neither is
    available, a :class:`ValueError` is raised — the summary must prove
    disjointness with a nonzero reserved-family count.

    Returns a summary dict suitable for the manifest sidecar.  Raises on any
    invariant violation.
    """

    task_ids = [c.task_id for c in candidates]
    if len(set(task_ids)) != len(task_ids):
        dupes = sorted({tid for tid in task_ids if task_ids.count(tid) > 1})
        raise ValueError(f"duplicate task_id in candidate manifest: {dupes[:5]}")

    family_ids = [c.family_id for c in candidates]
    if len(set(family_ids)) != len(family_ids):
        dupes = sorted({fid for fid in family_ids if family_ids.count(fid) > 1})
        raise ValueError(f"duplicate family_id in candidate manifest: {dupes[:5]}")

    if not all(fid.startswith("fam_hard_v1_") for fid in family_ids):
        bad = [fid for fid in family_ids if not fid.startswith("fam_hard_v1_")]
        raise ValueError(f"family_id prefix invariant violated: {bad[:5]}")

    # Validate non-empty required fields on every candidate (Fix 5).
    for c in candidates:
        _validate_candidate_fields(c)

    # Family disjointness from val/eval_holdout.
    family_disjoint: dict[str, Any]
    if reserved_families is not None:
        new_families = set(family_ids)
        overlap = sorted(new_families & reserved_families)
        if overlap:
            raise ValueError(f"candidate families overlap val/eval_holdout: {overlap[:5]}")
        family_disjoint = {
            "new_family_count": len(new_families),
            "reserved_family_count": len(reserved_families),
            "overlap_count": len(overlap),
            "overlap_sample": overlap[:10],
            "ok": not overlap,
            "evidence_source": "stream1_live",
        }
    elif generation_summary_path is not None and generation_summary_path.is_file():
        # Fallback: load the committed T5 generation summary's family_disjoint
        # section as proof.  This carries the reserved_family_count from the
        # machine where T5 was generated (with Stream1 available).
        summary_data = json.loads(generation_summary_path.read_text(encoding="utf-8"))
        fd = summary_data.get("family_disjoint") or {}
        reserved_count = int(fd.get("reserved_family_count") or 0)
        overlap_count = int(fd.get("overlap_count") or 0)
        ok = bool(fd.get("ok")) and reserved_count > 0 and overlap_count == 0
        if not ok:
            raise ValueError(
                "generation_summary family_disjoint proof is invalid or has "
                f"reserved_family_count={reserved_count} (must be > 0)"
            )
        family_disjoint = {
            "new_family_count": int(fd.get("new_family_count") or len(set(family_ids))),
            "reserved_family_count": reserved_count,
            "overlap_count": overlap_count,
            "overlap_sample": list(fd.get("overlap_sample") or []),
            "ok": True,
            "evidence_source": "generation_summary",
        }
    else:
        raise ValueError(
            "family disjointness proof required: provide reserved_families "
            "(Stream1 dataset) or generation_summary_path"
        )

    return {
        "candidate_count": len(candidates),
        "unique_task_ids": len(set(task_ids)),
        "unique_family_ids": len(set(family_ids)),
        "family_disjoint": family_disjoint,
        "source_artifact": candidates[0].source_artifact if candidates else "",
        "source_version": candidates[0].source_version if candidates else "",
    }


def write_candidate_manifest(
    candidates: Sequence[CandidateRow],
    output_path: Path,
    *,
    validation_summary: Mapping[str, Any] | None = None,
) -> Path:
    """Write deterministic candidate manifest JSONL (sorted keys per line)."""

    rows: list[dict[str, Any]] = [c.to_jsonable() for c in candidates]
    _write_jsonl(output_path, rows)

    if validation_summary is not None:
        sidecar_path = output_path.with_suffix(".summary.json")
        sidecar_path.write_text(
            json.dumps(dict(validation_summary), ensure_ascii=False, indent=2, sort_keys=True)
            + "\n",
            encoding="utf-8",
        )

    return output_path


# ---------------------------------------------------------------------------
# Sidecar join + classification
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ClassifiedRow:
    """A candidate joined with its sidecar and routed to a bucket/destination."""

    candidate: CandidateRow
    sidecar: dict[str, Any]
    individual_bucket: str  # bucket from the sidecar row
    routed_bucket: str  # bucket after pair-atomicity resolution
    destination: str  # DEST_TRAINING / DEST_CURRICULUM / DEST_CANARY
    pair_override: bool  # True if pair-atomicity changed the individual bucket
    pair_unit_key: str


@dataclass
class ClassificationResult:
    """Full output of :func:`classify_candidates`."""

    learnable: list[ClassifiedRow]
    too_hard: list[ClassifiedRow]
    easy: list[ClassifiedRow]
    rejected: list[dict[str, Any]]
    count_table: list[dict[str, Any]]
    summary: dict[str, Any]
    ok: bool = field(default=True)
    strict: bool = field(default=True)


def _validate_sidecar_row(
    row: dict[str, Any],
    *,
    expected_probe_checkpoint: str,
) -> None:
    """Validate a single sidecar row's structure and consistency."""

    tid = str(row.get("task_id") or "")

    # Required fields presence.
    missing = sorted(REQUIRED_SIDECAR_FIELDS - set(row))
    if missing:
        raise SidecarJoinError(f"sidecar row task_id={tid!r} missing required fields: {missing}")

    # task_id must be a non-empty string.
    if not tid:
        raise SidecarJoinError("sidecar row has empty task_id")

    # learnability_bucket must be valid.
    bucket = row.get("learnability_bucket")
    if not isinstance(bucket, str) or bucket not in LEARNABILITY_BUCKETS:
        raise SidecarJoinError(
            f"sidecar row task_id={tid!r} has invalid learnability_bucket={bucket!r}"
        )

    # k and success_count must be non-negative ints, success_count <= k, k >= 1.
    k_val = row.get("k")
    sc_val = row.get("success_count")
    if type(k_val) is not int or k_val < 1:
        raise SidecarJoinError(
            f"sidecar row task_id={tid!r} has invalid k={k_val!r} (must be int >= 1)"
        )
    if type(sc_val) is not int or sc_val < 0:
        raise SidecarJoinError(
            f"sidecar row task_id={tid!r} has invalid success_count={sc_val!r} (must be int >= 0)"
        )
    if sc_val > k_val:
        raise SidecarJoinError(
            f"sidecar row task_id={tid!r} has success_count={sc_val} > k={k_val}"
        )

    # pass_rate consistency.
    expected_rate = sc_val / k_val
    actual_rate = row.get("pass_rate")
    if not isinstance(actual_rate, (int, float)):
        raise SidecarJoinError(
            f"sidecar row task_id={tid!r} has non-numeric pass_rate={actual_rate!r}"
        )
    if abs(float(actual_rate) - expected_rate) > 1e-9:
        raise SidecarJoinError(
            f"sidecar row task_id={tid!r} pass_rate={actual_rate} != "
            f"success_count/k={expected_rate}"
        )

    # probe_checkpoint must match expected policy.
    checkpoint = row.get("probe_checkpoint")
    if not isinstance(checkpoint, str) or not checkpoint:
        raise SidecarJoinError(f"sidecar row task_id={tid!r} has empty probe_checkpoint")
    if checkpoint != expected_probe_checkpoint:
        raise SidecarJoinError(
            f"sidecar row task_id={tid!r} probe_checkpoint={checkpoint!r} != "
            f"expected={expected_probe_checkpoint!r}"
        )

    # pass_criterion must be a non-empty string.
    pc = row.get("pass_criterion")
    if not isinstance(pc, str) or not pc:
        raise SidecarJoinError(f"sidecar row task_id={tid!r} has empty pass_criterion")

    # probe_date must be a non-empty string.
    pd_val = row.get("probe_date")
    if not isinstance(pd_val, str) or not pd_val:
        raise SidecarJoinError(f"sidecar row task_id={tid!r} has empty probe_date")

    # task_type and expected_terminal_action must be non-empty strings.
    tt = row.get("task_type")
    if not isinstance(tt, str) or not tt:
        raise SidecarJoinError(f"sidecar row task_id={tid!r} has empty task_type")
    eta = row.get("expected_terminal_action")
    if not isinstance(eta, str) or not eta:
        raise SidecarJoinError(f"sidecar row task_id={tid!r} has empty expected_terminal_action")

    # Bucket consistency with success_count/k (redundant but catches tampering).
    expected_bucket: str
    if sc_val == k_val:
        expected_bucket = BUCKET_EASY
    elif sc_val == 0:
        expected_bucket = BUCKET_TOO_HARD
    else:
        expected_bucket = BUCKET_LEARNABLE
    if bucket != expected_bucket:
        raise SidecarJoinError(
            f"sidecar row task_id={tid!r} learnability_bucket={bucket!r} inconsistent "
            f"with success_count={sc_val}/k={k_val} (expected {expected_bucket!r})"
        )


def _resolve_pair_bucket(buckets: Sequence[str]) -> tuple[str, bool]:
    """Resolve a pair unit's routed bucket from individual member buckets.

    T3/D6 policy: any side learnable → whole pair to training.  If no side is
    learnable but any side is too_hard → whole pair to curriculum.  Otherwise
    (all easy) → canary.

    Returns ``(routed_bucket, override)`` where ``override`` is True if the
    routed bucket differs from at least one individual bucket.
    """

    unique = set(buckets)
    if BUCKET_LEARNABLE in unique:
        routed = BUCKET_LEARNABLE
    elif BUCKET_TOO_HARD in unique:
        routed = BUCKET_TOO_HARD
    else:
        routed = BUCKET_EASY
    override = any(b != routed for b in buckets)
    return routed, override


def classify_candidates(
    candidates: Sequence[CandidateRow],
    sidecar_rows: Sequence[dict[str, Any]],
    *,
    expected_probe_checkpoint: str,
    strict: bool = True,
) -> ClassificationResult:
    """Join candidates to sidecar rows and route to buckets.

    This is the **strict pure-function/file seam**.

    **Fail-closed default** (``strict=True``): if any candidate is missing,
    any sidecar is duplicate/extra/malformed/inconsistent, or any pair unit is
    incomplete, the result has ``ok=False`` and **no candidates are admitted**
    — ``learnable``, ``too_hard``, and ``easy`` are all empty.  The ``rejected``
    list is populated for diagnostics.  This is the S3 admission default: no
    partial pool is ever written.

    **Diagnostics-only partial mode** (``strict=False``): candidates that join
    successfully are classified and admitted; rejected candidates appear in
    ``rejected``.  ``ok`` is still ``False`` if any rejection exists.

    The function never silently admits an unprobed task.
    """

    if not candidates:
        raise ValueError("candidates must be non-empty")
    if not expected_probe_checkpoint:
        raise ValueError("expected_probe_checkpoint must be a non-empty string")

    candidate_by_id: dict[str, CandidateRow] = {}
    for c in candidates:
        if c.task_id in candidate_by_id:
            raise ValueError(f"duplicate candidate task_id: {c.task_id!r}")
        candidate_by_id[c.task_id] = c

    # --- validate and index sidecar rows ---
    sidecar_by_id: dict[str, dict[str, Any]] = {}
    rejected: list[dict[str, Any]] = []
    # Track task_ids that appeared in any sidecar row (even if rejected).
    seen_task_ids: set[str] = set()
    # Track task_ids that were seen as duplicates (Fix 3: both copies rejected).
    duplicate_task_ids: set[str] = set()

    # Cross-row consistency trackers (Fix 4).
    reference_pass_criterion: str | None = None
    reference_probe_date: str | None = None
    reference_sampling_params: Any = None

    for raw in sidecar_rows:
        tid = str(raw.get("task_id") or "")
        seen_task_ids.add(tid)

        # Structural validation.
        try:
            _validate_sidecar_row(raw, expected_probe_checkpoint=expected_probe_checkpoint)
        except SidecarJoinError as exc:
            rejected.append(
                {
                    "task_id": tid,
                    "reason": str(exc),
                    "category": "malformed",
                }
            )
            continue

        # Duplicate task_id in sidecar (Fix 3: reject both copies).
        if tid in sidecar_by_id or tid in duplicate_task_ids:
            # Remove the first copy from the valid set.
            sidecar_by_id.pop(tid, None)
            duplicate_task_ids.add(tid)
            rejected.append(
                {
                    "task_id": tid,
                    "reason": f"duplicate sidecar row for task_id={tid!r}",
                    "category": "duplicate",
                }
            )
            continue

        # Extra row: task_id not in candidates.
        if tid not in candidate_by_id:
            rejected.append(
                {
                    "task_id": tid,
                    "reason": f"sidecar row has no matching candidate for task_id={tid!r}",
                    "category": "extra",
                }
            )
            continue

        # Cross-check consistency: task_type and expected_terminal_action.
        cand = candidate_by_id[tid]
        if str(raw["task_type"]) != cand.task_type:
            rejected.append(
                {
                    "task_id": tid,
                    "reason": (
                        f"sidecar task_type={raw['task_type']!r} != "
                        f"candidate task_type={cand.task_type!r}"
                    ),
                    "category": "inconsistent",
                }
            )
            continue
        if str(raw["expected_terminal_action"]) != cand.expected_terminal_action:
            rejected.append(
                {
                    "task_id": tid,
                    "reason": (
                        f"sidecar expected_terminal_action="
                        f"{raw['expected_terminal_action']!r} != "
                        f"candidate expected_terminal_action="
                        f"{cand.expected_terminal_action!r}"
                    ),
                    "category": "inconsistent",
                }
            )
            continue

        # Cross-row consistency (Fix 4): pass_criterion, probe_date,
        # sampling_params must be uniform across the complete sidecar.
        row_pc = raw.get("pass_criterion")
        row_pd = raw.get("probe_date")
        row_sp = raw.get("sampling_params")

        if reference_pass_criterion is None:
            reference_pass_criterion = row_pc
            reference_probe_date = row_pd
            reference_sampling_params = row_sp
        else:
            sp_mismatch = False
            if row_sp != reference_sampling_params:
                sp_mismatch = True
            if row_pc != reference_pass_criterion or row_pd != reference_probe_date or sp_mismatch:
                rejected.append(
                    {
                        "task_id": tid,
                        "reason": (
                            f"sidecar row has inconsistent contract values: "
                            f"pass_criterion={row_pc!r} (expected {reference_pass_criterion!r}), "
                            f"probe_date={row_pd!r} (expected {reference_probe_date!r}), "
                            f"sampling_params_match={not sp_mismatch}"
                        ),
                        "category": "inconsistent",
                    }
                )
                continue

        sidecar_by_id[tid] = raw

    # --- reject candidates with missing sidecar rows ---
    rejected_task_ids: set[str] = {r["task_id"] for r in rejected}
    for tid in candidate_by_id:
        if tid not in sidecar_by_id and tid not in seen_task_ids and tid not in duplicate_task_ids:
            rejected.append(
                {
                    "task_id": tid,
                    "reason": f"missing sidecar row for task_id={tid!r}",
                    "category": "missing",
                }
            )
            rejected_task_ids.add(tid)

    # --- pair-atomicity resolution ---
    classified_by_id: dict[str, ClassifiedRow] = {}

    all_units: dict[str, list[str]] = defaultdict(list)
    for tid, cand in candidate_by_id.items():
        all_units[cand.admission_unit_key].append(tid)

    for unit_key, member_ids in all_units.items():
        members_with_sidecar = [tid for tid in member_ids if tid in sidecar_by_id]
        members_without_sidecar = [tid for tid in member_ids if tid not in sidecar_by_id]

        if members_without_sidecar:
            for tid in members_without_sidecar:
                if tid not in rejected_task_ids:
                    rejected.append(
                        {
                            "task_id": tid,
                            "reason": (
                                f"admission unit {unit_key!r} incomplete: "
                                f"no valid sidecar for member {tid!r}"
                            ),
                            "category": "missing",
                        }
                    )
                    rejected_task_ids.add(tid)
            for tid in members_with_sidecar:
                if tid not in rejected_task_ids:
                    rejected.append(
                        {
                            "task_id": tid,
                            "reason": (
                                f"admission unit {unit_key!r} incomplete: "
                                f"pair partner missing valid sidecar"
                            ),
                            "category": "pair_incomplete",
                        }
                    )
                    rejected_task_ids.add(tid)
            continue

        individual_buckets: list[str] = []
        for tid in member_ids:
            individual_buckets.append(str(sidecar_by_id[tid]["learnability_bucket"]))

        routed_bucket, override = _resolve_pair_bucket(individual_buckets)
        destination = BUCKET_TO_DESTINATION[routed_bucket]

        for i, tid in enumerate(member_ids):
            classified_by_id[tid] = ClassifiedRow(
                candidate=candidate_by_id[tid],
                sidecar=dict(sidecar_by_id[tid]),
                individual_bucket=individual_buckets[i],
                routed_bucket=routed_bucket,
                destination=destination,
                pair_override=override,
                pair_unit_key=unit_key,
            )

    # Determine if the batch is fully OK.
    has_rejections = bool(rejected)
    ok = not has_rejections

    # Fail-closed: in strict mode, if any rejection exists, admit nothing.
    if strict and has_rejections:
        learnable: list[ClassifiedRow] = []
        too_hard: list[ClassifiedRow] = []
        easy: list[ClassifiedRow] = []
        count_table: list[dict[str, Any]] = []
    else:
        learnable = []
        too_hard = []
        easy = []
        for tid in sorted(classified_by_id):
            cr = classified_by_id[tid]
            if cr.routed_bucket == BUCKET_LEARNABLE:
                learnable.append(cr)
            elif cr.routed_bucket == BUCKET_TOO_HARD:
                too_hard.append(cr)
            else:
                easy.append(cr)
        count_table = build_classification_count_table(list(classified_by_id.values()))

    summary = _classification_summary(
        learnable=learnable,
        too_hard=too_hard,
        easy=easy,
        rejected=rejected,
        expected_probe_checkpoint=expected_probe_checkpoint,
        ok=ok,
        strict=strict,
    )

    return ClassificationResult(
        learnable=learnable,
        too_hard=too_hard,
        easy=easy,
        rejected=rejected,
        count_table=count_table,
        summary=summary,
        ok=ok,
        strict=strict,
    )


def build_classification_count_table(
    classified: Sequence[ClassifiedRow],
) -> list[dict[str, Any]]:
    """Produce task_type x expected_terminal_action x learnability_bucket counts."""

    counter: Counter[tuple[str, str, str]] = Counter()
    for cr in classified:
        counter[
            (cr.candidate.task_type, cr.candidate.expected_terminal_action, cr.routed_bucket)
        ] += 1

    rows = [
        {
            "task_type": task_type,
            "expected_terminal_action": terminal,
            "learnability_bucket": bucket,
            "count": count,
        }
        for (task_type, terminal, bucket), count in sorted(counter.items())
    ]
    return rows


def _classification_summary(
    *,
    learnable: Sequence[ClassifiedRow],
    too_hard: Sequence[ClassifiedRow],
    easy: Sequence[ClassifiedRow],
    rejected: Sequence[dict[str, Any]],
    expected_probe_checkpoint: str,
    ok: bool,
    strict: bool,
) -> dict[str, Any]:
    total_admitted = len(learnable) + len(too_hard) + len(easy)
    pair_overrides = sum(1 for cr in [*learnable, *too_hard, *easy] if cr.pair_override)
    rejected_by_cat: Counter[str] = Counter(r["category"] for r in rejected)
    return {
        "expected_probe_checkpoint": expected_probe_checkpoint,
        "ok": ok,
        "strict": strict,
        "total_admitted": total_admitted,
        "learnable_count": len(learnable),
        "too_hard_count": len(too_hard),
        "easy_count": len(easy),
        "rejected_count": len(rejected),
        "rejected_by_category": dict(rejected_by_cat),
        "pair_override_count": pair_overrides,
        "destinations": {
            DEST_TRAINING: len(learnable),
            DEST_CURRICULUM: len(too_hard),
            DEST_CANARY: len(easy),
        },
    }


# ---------------------------------------------------------------------------
# Output writers
# ---------------------------------------------------------------------------


def _classified_to_jsonable(cr: ClassifiedRow) -> dict[str, Any]:
    """Flatten a ClassifiedRow into a JSON-safe dict for manifest output."""

    return {
        "task_id": cr.candidate.task_id,
        "family_id": cr.candidate.family_id,
        "task_type": cr.candidate.task_type,
        "expected_terminal_action": cr.candidate.expected_terminal_action,
        "synthesis_dimension": cr.candidate.synthesis_dimension,
        "concept_id": cr.candidate.concept_id,
        "recovery_code": cr.candidate.recovery_code,
        "flow_variant": cr.candidate.flow_variant,
        "pair_id": cr.candidate.pair_id,
        "pair_side": cr.candidate.pair_side,
        "naturalization_of": cr.candidate.naturalization_of,
        "source_artifact": cr.candidate.source_artifact,
        "source_version": cr.candidate.source_version,
        "generator_seed": cr.candidate.generator_seed,
        "policy_id": cr.candidate.policy_id,
        "policy_version": cr.candidate.policy_version,
        "admission_unit_key": cr.pair_unit_key,
        "individual_bucket": cr.individual_bucket,
        "routed_bucket": cr.routed_bucket,
        "destination": cr.destination,
        "pair_override": cr.pair_override,
        "k": cr.sidecar.get("k"),
        "success_count": cr.sidecar.get("success_count"),
        "pass_rate": cr.sidecar.get("pass_rate"),
        "pass_criterion": cr.sidecar.get("pass_criterion"),
        "probe_checkpoint": cr.sidecar.get("probe_checkpoint"),
        "probe_date": cr.sidecar.get("probe_date"),
    }


def write_classification_outputs(
    result: ClassificationResult,
    output_dir: Path,
) -> dict[str, Path]:
    """Write training manifest, curriculum queue, canary manifest, count table,
    rejected report, and summary to ``output_dir``.

    When ``result.ok`` is ``False`` and ``result.strict`` is ``True``
    (fail-closed mode), admitted manifests are written as **empty files** so
    no partial pool is ever consumable.  The rejected report and summary are
    always written for diagnostics.
    """

    output_dir.mkdir(parents=True, exist_ok=True)

    training_path = output_dir / f"{DEST_TRAINING}.jsonl"
    curriculum_path = output_dir / f"{DEST_CURRICULUM}.jsonl"
    canary_path = output_dir / f"{DEST_CANARY}.jsonl"
    count_path = output_dir / "classification_count_table.json"
    rejected_path = output_dir / "rejected_report.json"
    summary_path = output_dir / "classification_summary.json"

    # In strict fail-closed mode with rejections, write empty admitted
    # manifests so no partial pool is consumable.
    if result.strict and not result.ok:
        _write_jsonl(training_path, [])
        _write_jsonl(curriculum_path, [])
        _write_jsonl(canary_path, [])
    else:
        _write_jsonl(training_path, [_classified_to_jsonable(cr) for cr in result.learnable])
        _write_jsonl(curriculum_path, [_classified_to_jsonable(cr) for cr in result.too_hard])
        _write_jsonl(canary_path, [_classified_to_jsonable(cr) for cr in result.easy])

    count_path.write_text(
        json.dumps(result.count_table, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    rejected_path.write_text(
        json.dumps(
            {
                "rejected_count": len(result.rejected),
                "rejected_by_category": dict(Counter(r["category"] for r in result.rejected)),
                "rejected_rows": list(result.rejected),
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    summary_path.write_text(
        json.dumps(result.summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    return {
        DEST_TRAINING: training_path,
        DEST_CURRICULUM: curriculum_path,
        DEST_CANARY: canary_path,
        "count_table": count_path,
        "rejected_report": rejected_path,
        "summary": summary_path,
    }


# ---------------------------------------------------------------------------
# Convenience: load candidate manifest from disk
# ---------------------------------------------------------------------------


def load_candidate_manifest(path: Path) -> list[CandidateRow]:
    """Load a candidate manifest JSONL back into CandidateRow objects."""

    rows = _read_jsonl(path)
    candidates: list[CandidateRow] = []
    for row in rows:
        candidates.append(CandidateRow(**row))
    return candidates


__all__ = [
    "BUCKET_EASY",
    "BUCKET_LEARNABLE",
    "BUCKET_TOO_HARD",
    "BUCKET_TO_DESTINATION",
    "DEFAULT_SOURCE_ARTIFACT",
    "DEFAULT_SOURCE_VERSION",
    "DEST_CANARY",
    "DEST_CURRICULUM",
    "DEST_TRAINING",
    "LEARNABILITY_BUCKETS",
    "REQUIRED_SIDECAR_FIELDS",
    "SYNTHESIS_STAGE",
    "CandidateRow",
    "ClassificationResult",
    "ClassifiedRow",
    "SidecarJoinError",
    "assert_family_disjoint",
    "build_candidate_manifest",
    "build_classification_count_table",
    "classify_candidates",
    "load_candidate_manifest",
    "load_reserved_families",
    "resolve_stream1_dataset_root",
    "validate_candidate_manifest",
    "write_candidate_manifest",
    "write_classification_outputs",
]
