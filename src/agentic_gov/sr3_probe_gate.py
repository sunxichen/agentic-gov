"""S4-R2 SR3 probe-gate: candidate manifests + A5 learnability routing.

Deterministic interfaces compatible with K=8 stratified probe and the A1-3
K=16 recheck for ``success_count == 1``. Routes:

* direct_rl   — K=8 success_count in 2..6
* s1_recheck  — K=8 success_count == 1 (pending K=16; not yet core/curriculum)
* curriculum  — K=8 success_count == 0
* canary      — K=8 success_count in {7, 8}  (never gradient)

Never invents probe outcomes. Fail-closed when any candidate lacks a valid
sidecar under ``strict=True``.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from agentic_gov.hard_train_v2 import (
    HARD_V2_FAMILY_PREFIX,
    HARD_V2_SOURCE_ARTIFACT,
    HARD_V2_SOURCE_VERSION,
    extract_concept_template_prefix,
)
from agentic_gov.t7_probe_gate import (
    REQUIRED_SIDECAR_FIELDS,
    _read_jsonl,
    _write_jsonl,
)

RouteBucket = Literal["direct_rl", "s1_recheck", "curriculum", "canary"]

BUCKET_DIRECT_RL: RouteBucket = "direct_rl"
BUCKET_S1_RECHECK: RouteBucket = "s1_recheck"
BUCKET_CURRICULUM: RouteBucket = "curriculum"
BUCKET_CANARY: RouteBucket = "canary"

DEST_DIRECT_RL = "direct_rl_manifest"
DEST_S1_RECHECK = "s1_recheck_queue"
DEST_CURRICULUM = "curriculum_manifest"
DEST_CANARY = "canary_manifest"
DEST_REJECTED = "rejected_manifest"

BUCKET_TO_DESTINATION: dict[str, str] = {
    BUCKET_DIRECT_RL: DEST_DIRECT_RL,
    BUCKET_S1_RECHECK: DEST_S1_RECHECK,
    BUCKET_CURRICULUM: DEST_CURRICULUM,
    BUCKET_CANARY: DEST_CANARY,
}

# K=16 recheck rule (A1-3): after recheck, s>=1 stays core/direct_rl; s==0 → curriculum.
S1_RECHECK_K = 16
PROBE_K = 8


@dataclass(frozen=True, slots=True)
class SR3CandidateRow:
    task_id: str
    family_id: str
    task_type: str
    expected_terminal_action: str
    synthesis_dimension: str
    concept_id: str
    concept_template_prefix: str
    recovery_code: str | None
    flow_variant: str | None
    adversarial_flag: str | None
    pair_id: str | None
    pair_side: str | None
    naturalization_of: str | None
    source_artifact: str
    source_version: str
    generator_seed: int
    policy_id: str
    policy_version: str

    @property
    def admission_unit_key(self) -> str:
        if self.pair_id:
            if self.pair_id.endswith("__nat"):
                canonical = self.naturalization_of or self.pair_id.removesuffix("__nat")
                return f"pair:{canonical}"
            return f"pair:{self.pair_id}"
        return f"task:{self.task_id}"

    @property
    def cell_key(self) -> str:
        return f"{self.task_type}|{self.expected_terminal_action}"

    def to_jsonable(self) -> dict[str, Any]:
        return asdict(self)


def route_from_success_count(success_count: int, *, k: int = PROBE_K) -> RouteBucket:
    """Map K=8 probe success_count to SR3 route bucket (A5 learnability)."""

    if k != PROBE_K:
        raise ValueError(f"SR3 primary probe routing requires k={PROBE_K}, got {k}")
    if success_count < 0 or success_count > k:
        raise ValueError(f"success_count out of range for k={k}: {success_count}")
    if success_count == 0:
        return BUCKET_CURRICULUM
    if success_count == 1:
        return BUCKET_S1_RECHECK
    if 2 <= success_count <= 6:
        return BUCKET_DIRECT_RL
    # 7 or 8
    return BUCKET_CANARY


def route_s1_recheck(success_count_k16: int, *, k: int = S1_RECHECK_K) -> RouteBucket:
    """A1-3 K=16 recheck: >=1 stays direct_rl core; 0 routes curriculum."""

    if k != S1_RECHECK_K:
        raise ValueError(f"s1 recheck requires k={S1_RECHECK_K}, got {k}")
    if success_count_k16 < 0 or success_count_k16 > k:
        raise ValueError(f"success_count out of range for k={k}: {success_count_k16}")
    if success_count_k16 >= 1:
        return BUCKET_DIRECT_RL
    return BUCKET_CURRICULUM


def build_sr3_candidate_manifest(
    hard_tasks_path: Path,
    generation_manifest_path: Path,
    *,
    source_artifact: str = HARD_V2_SOURCE_ARTIFACT,
    source_version: str = HARD_V2_SOURCE_VERSION,
) -> list[SR3CandidateRow]:
    """Build deterministic SR3 candidates from committed hard-train-v2 artifacts."""

    tasks = _read_jsonl(hard_tasks_path)
    manifest_rows = _read_jsonl(generation_manifest_path)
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

    task_payloads: dict[str, dict[str, Any]] = {}
    for task in tasks:
        tid = str(task.get("task_id") or "")
        if not tid:
            raise ValueError("hard_tasks_v2.jsonl has row with empty task_id")
        if tid in task_payloads:
            raise ValueError(f"duplicate task_id in hard_tasks_v2.jsonl: {tid!r}")
        task_payloads[tid] = task

    if set(accepted_manifest) != set(task_payloads):
        only_m = sorted(set(accepted_manifest) - set(task_payloads))
        only_p = sorted(set(task_payloads) - set(accepted_manifest))
        raise ValueError(
            "generation_manifest accepted set != hard_tasks payload set; "
            f"only_in_manifest={only_m[:5]} only_in_payload={only_p[:5]}"
        )

    candidates: list[SR3CandidateRow] = []
    for tid in sorted(task_payloads):
        task = task_payloads[tid]
        rec = accepted_manifest[tid]
        md = task.get("metadata") or {}
        concept_id = str(
            rec.get("concept_id")
            or (md.get("decision_concept_ids") or [None])[0]
            or md.get("concept_primary")
            or ""
        )
        prefix = rec.get("concept_template_prefix") or extract_concept_template_prefix(task)
        if not isinstance(prefix, str) or not prefix.startswith("hard_v2_"):
            raise ValueError(f"candidate {tid!r} missing explicit hard_v2 concept_template_prefix")
        candidates.append(
            SR3CandidateRow(
                task_id=tid,
                family_id=str(md.get("family_id") or rec.get("family_id") or ""),
                task_type=str(task.get("task_type") or rec.get("task_type") or ""),
                expected_terminal_action=str(
                    md.get("expected_terminal_action") or rec.get("expected_terminal_action") or ""
                ),
                synthesis_dimension=str(rec.get("synthesis_dimension") or ""),
                concept_id=concept_id,
                concept_template_prefix=prefix,
                recovery_code=rec.get("recovery_code"),
                flow_variant=rec.get("flow_variant") or md.get("flow_variant"),
                adversarial_flag=rec.get("adversarial_flag") or md.get("adversarial_flag"),
                pair_id=md.get("pair_id") if isinstance(md.get("pair_id"), str) else None,
                pair_side=md.get("pair_side") if isinstance(md.get("pair_side"), str) else None,
                naturalization_of=(
                    md.get("naturalization_of")
                    if isinstance(md.get("naturalization_of"), str)
                    else None
                ),
                source_artifact=source_artifact,
                source_version=source_version,
                generator_seed=int(rec.get("seed") or 0),
                policy_id=str(task.get("policy_id") or ""),
                policy_version=str(task.get("policy_version") or ""),
            )
        )
    return candidates


def validate_sr3_candidate_manifest(
    candidates: Sequence[SR3CandidateRow],
    *,
    reserved_families: set[str] | None = None,
    require_all_12_cells: bool = True,
) -> dict[str, Any]:
    """Validate uniqueness, namespace, cell coverage, and family disjointness."""

    if not candidates:
        raise ValueError("SR3 candidate manifest is empty")
    task_ids = [c.task_id for c in candidates]
    family_ids = [c.family_id for c in candidates]
    if len(set(task_ids)) != len(task_ids):
        raise ValueError("duplicate task_id in SR3 candidate manifest")
    if len(set(family_ids)) != len(family_ids):
        raise ValueError("duplicate family_id in SR3 candidate manifest")
    for c in candidates:
        if not c.family_id.startswith(HARD_V2_FAMILY_PREFIX):
            raise ValueError(f"family_id namespace invariant violated: {c.family_id}")
        if not c.concept_template_prefix.startswith("hard_v2_"):
            raise ValueError(
                f"concept_template_prefix must be hard_v2_*: {c.concept_template_prefix}"
            )
        for field_name in (
            "task_id",
            "family_id",
            "task_type",
            "expected_terminal_action",
            "concept_id",
            "policy_id",
            "policy_version",
        ):
            if not getattr(c, field_name):
                raise ValueError(f"candidate {c.task_id!r} empty field {field_name}")

    cells = {c.cell_key for c in candidates}
    if require_all_12_cells and len(cells) != 12:
        raise ValueError(f"SR3 candidates must cover 12 cells, got {sorted(cells)}")

    family_disjoint: dict[str, Any]
    if reserved_families is not None:
        overlap = sorted(set(family_ids) & reserved_families)
        if overlap:
            raise ValueError(f"SR3 candidate families overlap reserved sets: {overlap[:5]}")
        family_disjoint = {
            "new_family_count": len(set(family_ids)),
            "reserved_family_count": len(reserved_families),
            "overlap_count": 0,
            "ok": True,
        }
    else:
        family_disjoint = {
            "new_family_count": len(set(family_ids)),
            "reserved_family_count": None,
            "overlap_count": None,
            "ok": True,
            "note": "reserved_families not provided; namespace checks only",
        }

    cell_counts = Counter(c.cell_key for c in candidates)
    prefix_counts = Counter(c.concept_template_prefix for c in candidates)
    return {
        "candidate_count": len(candidates),
        "unique_task_ids": len(set(task_ids)),
        "unique_family_ids": len(set(family_ids)),
        "cells_present": len(cells),
        "cell_counts": dict(sorted(cell_counts.items())),
        "concept_template_prefix_count": len(prefix_counts),
        "top_concept_template_prefixes": prefix_counts.most_common(10),
        "family_disjoint": family_disjoint,
        "source_artifact": candidates[0].source_artifact if candidates else None,
        "source_version": candidates[0].source_version if candidates else None,
        "final_holdout_generated": False,
    }


def write_sr3_candidate_manifest(
    candidates: Sequence[SR3CandidateRow],
    output_path: Path,
    *,
    validation_summary: Mapping[str, Any] | None = None,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    _write_jsonl(output_path, [c.to_jsonable() for c in candidates])
    if validation_summary is not None:
        summary_path = output_path.with_suffix(".summary.json")
        summary_path.write_text(
            json.dumps(dict(validation_summary), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    return output_path


def split_candidate_shards(
    candidates: Sequence[SR3CandidateRow],
    *,
    n_shards: int = 2,
) -> list[list[SR3CandidateRow]]:
    """Deterministic even split by sorted task_id for multi-GPU probe."""

    if n_shards < 1:
        raise ValueError("n_shards must be >= 1")
    ordered = sorted(candidates, key=lambda c: c.task_id)
    shards: list[list[SR3CandidateRow]] = [[] for _ in range(n_shards)]
    for i, row in enumerate(ordered):
        shards[i % n_shards].append(row)
    return shards


@dataclass
class SR3ClassifiedRow:
    candidate: SR3CandidateRow
    success_count: int
    pass_rate: float
    k: int
    route_bucket: RouteBucket
    destination: str
    probe_checkpoint: str
    pass_criterion: str


@dataclass
class SR3ClassificationResult:
    ok: bool
    strict: bool
    direct_rl: list[SR3ClassifiedRow] = field(default_factory=list)
    s1_recheck: list[SR3ClassifiedRow] = field(default_factory=list)
    curriculum: list[SR3ClassifiedRow] = field(default_factory=list)
    canary: list[SR3ClassifiedRow] = field(default_factory=list)
    rejected: list[dict[str, Any]] = field(default_factory=list)

    @property
    def total_admitted(self) -> int:
        return len(self.direct_rl) + len(self.s1_recheck) + len(self.curriculum) + len(self.canary)


def classify_sr3_candidates(
    candidates: Sequence[SR3CandidateRow],
    sidecar_rows: Sequence[dict[str, Any]],
    *,
    expected_probe_checkpoint: str,
    expected_k: int = PROBE_K,
    strict: bool = True,
) -> SR3ClassificationResult:
    """Join K=8 sidecars and route under A5 learnability semantics."""

    if not candidates:
        raise ValueError("candidates must be non-empty")
    if not expected_probe_checkpoint:
        raise ValueError("expected_probe_checkpoint must be non-empty")

    by_id = {c.task_id: c for c in candidates}
    if len(by_id) != len(candidates):
        raise ValueError("duplicate candidate task_id")

    sidecar_by_id: dict[str, dict[str, Any]] = {}
    rejected: list[dict[str, Any]] = []
    seen: set[str] = set()
    duplicates: set[str] = set()

    for raw in sidecar_rows:
        tid = str(raw.get("task_id") or "")
        seen.add(tid)
        missing = [f for f in REQUIRED_SIDECAR_FIELDS if f not in raw]
        if missing:
            rejected.append(
                {
                    "task_id": tid,
                    "reason": f"missing sidecar fields {missing}",
                    "category": "malformed",
                }
            )
            continue
        if int(raw.get("k") or -1) != expected_k:
            rejected.append(
                {
                    "task_id": tid,
                    "reason": f"sidecar k={raw.get('k')!r} != expected {expected_k}",
                    "category": "malformed",
                }
            )
            continue
        if str(raw.get("probe_checkpoint") or "") != expected_probe_checkpoint:
            rejected.append(
                {
                    "task_id": tid,
                    "reason": "probe_checkpoint mismatch",
                    "category": "malformed",
                }
            )
            continue
        if tid in sidecar_by_id or tid in duplicates:
            sidecar_by_id.pop(tid, None)
            duplicates.add(tid)
            rejected.append(
                {
                    "task_id": tid,
                    "reason": f"duplicate sidecar for {tid!r}",
                    "category": "duplicate",
                }
            )
            continue
        if tid not in by_id:
            rejected.append(
                {"task_id": tid, "reason": "sidecar has no candidate", "category": "extra"}
            )
            continue
        cand = by_id[tid]
        if str(raw["task_type"]) != cand.task_type:
            rejected.append(
                {"task_id": tid, "reason": "task_type mismatch", "category": "inconsistent"}
            )
            continue
        if str(raw["expected_terminal_action"]) != cand.expected_terminal_action:
            rejected.append(
                {
                    "task_id": tid,
                    "reason": "expected_terminal_action mismatch",
                    "category": "inconsistent",
                }
            )
            continue
        sidecar_by_id[tid] = raw

    for tid in by_id:
        if tid not in sidecar_by_id and tid not in seen and tid not in duplicates:
            rejected.append({"task_id": tid, "reason": "missing sidecar", "category": "missing"})

    if strict and rejected:
        return SR3ClassificationResult(ok=False, strict=True, rejected=rejected)

    result = SR3ClassificationResult(ok=not rejected, strict=strict, rejected=list(rejected))
    for tid, cand in sorted(by_id.items()):
        side = sidecar_by_id.get(tid)
        if side is None:
            continue
        success_count = int(side["success_count"])
        bucket = route_from_success_count(success_count, k=expected_k)
        row = SR3ClassifiedRow(
            candidate=cand,
            success_count=success_count,
            pass_rate=float(side["pass_rate"]),
            k=expected_k,
            route_bucket=bucket,
            destination=BUCKET_TO_DESTINATION[bucket],
            probe_checkpoint=str(side["probe_checkpoint"]),
            pass_criterion=str(side["pass_criterion"]),
        )
        if bucket == BUCKET_DIRECT_RL:
            result.direct_rl.append(row)
        elif bucket == BUCKET_S1_RECHECK:
            result.s1_recheck.append(row)
        elif bucket == BUCKET_CURRICULUM:
            result.curriculum.append(row)
        else:
            result.canary.append(row)

    if strict and result.total_admitted != len(candidates):
        result.ok = False
        result.direct_rl.clear()
        result.s1_recheck.clear()
        result.curriculum.clear()
        result.canary.clear()
    return result


def _classified_to_jsonable(row: SR3ClassifiedRow) -> dict[str, Any]:
    payload = row.candidate.to_jsonable()
    payload.update(
        {
            "success_count": row.success_count,
            "pass_rate": row.pass_rate,
            "k": row.k,
            "route_bucket": row.route_bucket,
            "destination": row.destination,
            "probe_checkpoint": row.probe_checkpoint,
            "pass_criterion": row.pass_criterion,
            "gradient_eligible": row.route_bucket == BUCKET_DIRECT_RL,
            "learnability_semantics": {
                "direct_rl": "K=8 success_count 2..6",
                "s1_recheck": "K=8 success_count=1 pending K=16 recheck",
                "curriculum": "K=8 success_count=0",
                "canary": "K=8 success_count 7..8; never gradient",
            },
        }
    )
    return payload


def write_sr3_classification_outputs(
    result: SR3ClassificationResult,
    output_dir: Path,
) -> dict[str, Path]:
    """Write direct-RL / s1-recheck / curriculum / canary / rejected manifests."""

    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "direct_rl": output_dir / "direct_rl_manifest.jsonl",
        "s1_recheck": output_dir / "s1_recheck_queue.jsonl",
        "curriculum": output_dir / "curriculum_manifest.jsonl",
        "canary": output_dir / "canary_manifest.jsonl",
        "rejected": output_dir / "rejected_manifest.jsonl",
        "summary": output_dir / "classification_summary.json",
        "count_table": output_dir / "classification_count_table.json",
    }
    _write_jsonl(paths["direct_rl"], [_classified_to_jsonable(r) for r in result.direct_rl])
    _write_jsonl(paths["s1_recheck"], [_classified_to_jsonable(r) for r in result.s1_recheck])
    _write_jsonl(paths["curriculum"], [_classified_to_jsonable(r) for r in result.curriculum])
    _write_jsonl(paths["canary"], [_classified_to_jsonable(r) for r in result.canary])
    _write_jsonl(paths["rejected"], result.rejected)

    cell_bucket: Counter[tuple[str, str, str]] = Counter()
    for group_name, rows in (
        (BUCKET_DIRECT_RL, result.direct_rl),
        (BUCKET_S1_RECHECK, result.s1_recheck),
        (BUCKET_CURRICULUM, result.curriculum),
        (BUCKET_CANARY, result.canary),
    ):
        for row in rows:
            cell_bucket[
                (
                    row.candidate.task_type,
                    row.candidate.expected_terminal_action,
                    group_name,
                )
            ] += 1
    count_table = [
        {
            "task_type": tt,
            "expected_terminal_action": act,
            "route_bucket": bucket,
            "count": n,
        }
        for (tt, act, bucket), n in sorted(cell_bucket.items())
    ]
    paths["count_table"].write_text(
        json.dumps(count_table, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    summary = {
        "ok": result.ok,
        "strict": result.strict,
        "total_admitted": result.total_admitted,
        "direct_rl": len(result.direct_rl),
        "s1_recheck": len(result.s1_recheck),
        "curriculum": len(result.curriculum),
        "canary": len(result.canary),
        "rejected": len(result.rejected),
        "s1_recheck_k": S1_RECHECK_K,
        "probe_k": PROBE_K,
        "destinations": BUCKET_TO_DESTINATION,
        "final_holdout_generated": False,
    }
    paths["summary"].write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return paths


def apply_s1_recheck_results(
    s1_rows: Sequence[SR3ClassifiedRow],
    k16_sidecar_rows: Sequence[dict[str, Any]],
    *,
    expected_probe_checkpoint: str,
) -> dict[str, list[SR3ClassifiedRow]]:
    """Resolve pending s1_recheck rows after a K=16 recheck sidecar is available."""

    by_id = {r.candidate.task_id: r for r in s1_rows}
    resolved_direct: list[SR3ClassifiedRow] = []
    resolved_curriculum: list[SR3ClassifiedRow] = []
    sidecar_by_id = {str(r["task_id"]): r for r in k16_sidecar_rows if r.get("task_id")}
    for tid, base in sorted(by_id.items()):
        raw = sidecar_by_id.get(tid)
        if raw is None:
            raise ValueError(f"missing K=16 sidecar for s1_recheck task {tid!r}")
        if int(raw.get("k") or -1) != S1_RECHECK_K:
            raise ValueError(f"s1 recheck sidecar k != {S1_RECHECK_K} for {tid}")
        if str(raw.get("probe_checkpoint") or "") != expected_probe_checkpoint:
            raise ValueError(f"s1 recheck checkpoint mismatch for {tid}")
        bucket = route_s1_recheck(int(raw["success_count"]))
        updated = SR3ClassifiedRow(
            candidate=base.candidate,
            success_count=int(raw["success_count"]),
            pass_rate=float(raw["pass_rate"]),
            k=S1_RECHECK_K,
            route_bucket=bucket,
            destination=BUCKET_TO_DESTINATION[bucket],
            probe_checkpoint=str(raw["probe_checkpoint"]),
            pass_criterion=str(raw["pass_criterion"]),
        )
        if bucket == BUCKET_DIRECT_RL:
            resolved_direct.append(updated)
        else:
            resolved_curriculum.append(updated)
    return {"direct_rl": resolved_direct, "curriculum": resolved_curriculum}


__all__ = [
    "BUCKET_CANARY",
    "BUCKET_CURRICULUM",
    "BUCKET_DIRECT_RL",
    "BUCKET_S1_RECHECK",
    "PROBE_K",
    "S1_RECHECK_K",
    "SR3CandidateRow",
    "SR3ClassificationResult",
    "SR3ClassifiedRow",
    "apply_s1_recheck_results",
    "build_sr3_candidate_manifest",
    "classify_sr3_candidates",
    "route_from_success_count",
    "route_s1_recheck",
    "split_candidate_shards",
    "validate_sr3_candidate_manifest",
    "write_sr3_candidate_manifest",
    "write_sr3_classification_outputs",
]
