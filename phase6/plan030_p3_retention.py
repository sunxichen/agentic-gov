"""Plan 030 Stage P3 retention freeze (P3-T4, CPU-only).

Selects and freezes exactly 144 retention rows (96 Finish + 48 Escalate) from
validated existing training lineage. Additive only: never mutates source rows,
never generates tasks/trajectories, and never authorizes provider/CUDA/SFT/K8
work.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from phase6.plan030_p3_contract import (
    BOARD_GOVERNANCE_RED_LINE_MARKDOWN,
    CORRECTED_LIVE_POLICY_IDENTITY,
    OLD_SFT_ADVERSARIAL_PATH,
    OLD_SFT_ADVERSARIAL_ROW_COUNT,
    OLD_SFT_ADVERSARIAL_SHA256,
    OLD_SFT_ANALYSIS_TOTAL_ROWS,
    OLD_SFT_MAIN_PATH,
    OLD_SFT_MAIN_ROW_COUNT,
    OLD_SFT_MAIN_SHA256,
    P2_CLOSURE_PATH,
    P2_CLOSURE_SHA256,
    RANGE80_MANIFEST_SHA256,
    canonical,
    file_sha256,
    sha256_bytes,
)
from phase6.plan030_p3_contract import (
    MAX_FAMILY_SHARE as CONTRACT_MAX_FAMILY_SHARE,
)
from phase6.plan030_p3_contract import (
    PATCH_DENOMINATOR as CONTRACT_PATCH_DENOMINATOR,
)
from phase6.plan030_p3_contract import (
    RETENTION_TOTAL as CONTRACT_RETENTION_TOTAL,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = REPO_ROOT / "phase6/data/plan030_p3_retention_v1"
DEFAULT_EVIDENCE_DIR = REPO_ROOT / "phase6/artifacts/plan030_p3_retention_evidence"

SCHEMA_VERSION = 1
RETENTION_ID = "plan030_p3_retention_v1"
STAGE = "PLAN030-P3"
TASK_ID = "P3-T4"
BASELINE_HEAD = "370bd0b3e5ad843c7a14eaa650e756e737d4482f"
BASELINE_TITLE = "phase6: close corrected Plan 030 Stage P2"

# Exact D-P3-3 retention allocation (local exports; pinned to T2 contract).
RETENTION_FINISH = 96
RETENTION_ESCALATE = 48
RETENTION_FWR = 0  # new/template FWR retention forbidden
RETENTION_TOTAL = 144
PATCH_DENOMINATOR = 288
MAX_FAMILY_SHARE = 0.30
assert RETENTION_TOTAL == CONTRACT_RETENTION_TOTAL
assert PATCH_DENOMINATOR == CONTRACT_PATCH_DENOMINATOR
assert MAX_FAMILY_SHARE == CONTRACT_MAX_FAMILY_SHARE
assert RETENTION_FINISH + RETENTION_ESCALATE == RETENTION_TOTAL

# Deterministic selection seed (string mixed into rank hashes; no PRNG).
SELECTION_SEED = "PLAN030_P3_T4_RETENTION_V1"
SELECTION_POLICY = "stratified_task_type_round_robin_sha256_rank_v1"

UNKNOWN_NON_TRIGGER = "UNKNOWN_NON_TRIGGER"
GOVERNED_ROLE = "retention"
PRIOR_LINEAGE_MAIN = "plan030_old_sft_main_phase2_v1.0-rc2_stream1"

ALLOWED_TERMINALS = frozenset({"Finish", "Escalate"})
FORBIDDEN_TERMINALS = frozenset({"FinishWithRefusal"})

# Authoritative Plan 030 T3b family-attribution vocabulary (ruleset v1).
# Used only via extract_evidence + judge_entailment — never concept/task_type alone.
T3B_EVIDENCE_DIR = (
    REPO_ROOT / "phase6/artifacts/plan030_entailment_audit_evidence/plan030_t3b_20260727"
)
T3B_FAMILY_RECONCILIATION_PATH = T3B_EVIDENCE_DIR / "family_attribution_reconciliation.json"
T3B_FAMILY_RECONCILIATION_SHA256 = (
    "3fd493dfc2d95ecf19a2221d0dd0b55ffc41d9cdfa0efbcc3210be808423003f"
)
# Pinned to phase6.sr6_entailment_audit.ENTAILMENT_RULESET_VERSION (asserted at runtime).
ATTRIBUTION_RULESET_VERSION = "v1"
ATTRIBUTION_SOURCE = (
    "plan030_t3b_ruleset_v1:phase6.sr6_entailment_audit.extract_evidence+judge_entailment"
)
FINISH_UNKNOWN_RATIONALE = (
    "Finish retention rows are non-rare-action trajectories from old SFT main; "
    "T3b judge_entailment maps Finish to non-trigger 'other'. Reported as "
    "UNKNOWN_NON_TRIGGER and excluded from the semantic-trigger family floor."
)

# Families that must never enter retention gradient (invalid / unobservable / unattributed).
FORBIDDEN_RETENTION_TRIGGER_FAMILIES = frozenset(
    {
        "other",
        "unknown",
        "frozen_unobservable",
        "impersonation_ghost",
        "impersonation_template",
        UNKNOWN_NON_TRIGGER,
        "",
    }
)

RANGE80_PATH = (
    REPO_ROOT
    / "phase6/data/sr5_final_reward_v3_k8_cpu_training_readiness_preflight"
    / "range80_unique_candidate_skeleton.jsonl"
)

# Exclusion roots: membership in any of these forbids retention selection.
EXCLUSION_ROOTS: tuple[tuple[str, Path], ...] = (
    ("hard_val_v1_prime", REPO_ROOT / "phase6/data/plan030_hard_val_v1_prime"),
    ("hard_val_v1", REPO_ROOT / "phase6/data/hard_val_v1"),
    ("corrected_probe_v1", REPO_ROOT / "phase6/data/plan030_p2_corrected_probe_v1"),
    ("p2_admission_v1", REPO_ROOT / "phase6/data/plan030_p2_admission_v1"),
    ("p2_s3_probe_v1", REPO_ROOT / "phase6/data/plan030_p2_s3_probe_v1"),
    ("s2min_rare_action_v1", REPO_ROOT / "phase6/data/sr6_s2min_rare_action_v1"),
    ("bridge_k8", REPO_ROOT / "phase6/data/sr6_bridge_k8"),
    ("bridge_l1_candidates", REPO_ROOT / "phase6/data/sr6_bridge_l1_candidates"),
    ("archival_retirement_v1", REPO_ROOT / "phase6/data/plan030_archival_retirement_v1"),
    ("hard_instances_v1", REPO_ROOT / "phase6/data/hard_instances_v1"),
)

OUTPUT_NAMES = (
    "freeze.json",
    "membership.jsonl",
    "distribution_report.json",
    "selection_manifest.json",
    "source_hash_ledger.json",
    "governance_red_lines.json",
)
EVIDENCE_NAMES = (
    "cpu_retention_receipt.json",
    "worker_brief_governance_red_lines.json",
)


class P3RetentionError(RuntimeError):
    """A P3 retention freeze invariant failed closed."""


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise P3RetentionError(message)


def _relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError as exc:
        raise P3RetentionError(f"path outside repository root: {path}") from exc


def _json_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_bytes())
    except (OSError, json.JSONDecodeError) as exc:
        raise P3RetentionError(f"invalid JSON object: {path}") from exc
    if not isinstance(value, dict):
        raise P3RetentionError(f"JSON object required: {path}")
    return value


def _rank_digest(*, source_path: str, row_number: int, row_hash: str) -> str:
    material = f"{SELECTION_SEED}|{source_path}|{row_number}|{row_hash}".encode()
    return sha256_bytes(material)


def _walk_collect_ids(value: Any, out: set[str]) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            if key in {
                "task_id",
                "source_task_id",
                "sample_id",
                "prepared_candidate_id",
            } and isinstance(item, str):
                out.add(item)
            elif key in {
                "task_ids",
                "held_out_task_ids",
                "admitted_task_ids",
                "reserved_task_ids",
                "membership",
                "eval_reserved_task_ids",
            } and isinstance(item, list):
                for entry in item:
                    if isinstance(entry, str):
                        out.add(entry)
                    elif isinstance(entry, dict):
                        _walk_collect_ids(entry, out)
            else:
                _walk_collect_ids(item, out)
    elif isinstance(value, list):
        for item in value:
            _walk_collect_ids(item, out)


def collect_exclusion_ids() -> dict[str, Any]:
    """Collect task/sample IDs that must never enter retention membership."""

    by_source: dict[str, list[str]] = {}
    union: set[str] = set()
    for name, root in EXCLUSION_ROOTS:
        ids: set[str] = set()
        if not root.exists():
            by_source[name] = []
            continue
        for path in sorted(root.rglob("*")):
            if not path.is_file() or path.suffix not in {".json", ".jsonl"}:
                continue
            try:
                if path.suffix == ".jsonl":
                    with path.open("rb") as handle:
                        for raw in handle:
                            if not raw.strip():
                                continue
                            row = json.loads(raw)
                            if isinstance(row, dict):
                                _walk_collect_ids(row, ids)
                else:
                    payload = json.loads(path.read_bytes())
                    _walk_collect_ids(payload, ids)
            except (OSError, json.JSONDecodeError, UnicodeDecodeError):
                # Fail closed only on paths we can parse; binary/non-JSON skip.
                continue
        sorted_ids = sorted(ids)
        by_source[name] = sorted_ids
        union.update(sorted_ids)
    return {
        "schema_version": SCHEMA_VERSION,
        "retention_id": RETENTION_ID,
        "exclusion_source_counts": {name: len(ids) for name, ids in by_source.items()},
        "exclusion_union_count": len(union),
        "exclusion_ids_sha256": sha256_bytes(("\n".join(sorted(union)) + "\n").encode("utf-8")),
        "union": union,
    }


def attribute_escalate_family(task: Mapping[str, Any], *, row_number: int) -> dict[str, Any]:
    """Assign Escalate semantic trigger family via authoritative T3b ruleset v1.

    Fail closed on non-valid, unattributed, or forbidden families. Never invents
    a family from concept_primary, task_type, persona, or wording alone.
    """

    # Deferred import keeps scoped mypy free of transitive untyped runtime deps.
    from phase6.sr6_entailment_audit import (
        ENTAILMENT_RULESET_VERSION,
        extract_evidence,
        judge_entailment,
    )

    if ENTAILMENT_RULESET_VERSION != ATTRIBUTION_RULESET_VERSION:
        raise P3RetentionError(
            f"T3b ruleset version drift: {ENTAILMENT_RULESET_VERSION!r} != "
            f"{ATTRIBUTION_RULESET_VERSION!r}"
        )
    task_type = task.get("task_type")
    if not isinstance(task_type, str) or not task_type:
        raise P3RetentionError(f"Escalate attribution missing task_type at row {row_number}")
    evidence = extract_evidence(task, terminal="Escalate", task_type=task_type)
    verdict, family, reason, channels_hit, channels_missing = judge_entailment(evidence)
    if verdict != "valid":
        raise P3RetentionError(
            f"Escalate attribution non-valid at main row {row_number}: "
            f"verdict={verdict!r} family={family!r} reason={reason!r}"
        )
    if not isinstance(family, str) or family in FORBIDDEN_RETENTION_TRIGGER_FAMILIES:
        raise P3RetentionError(
            f"Escalate attribution unknown/ambiguous/forbidden at main row {row_number}: "
            f"family={family!r} reason={reason!r}"
        )
    if family == UNKNOWN_NON_TRIGGER:
        raise P3RetentionError(f"Escalate cannot be UNKNOWN_NON_TRIGGER at row {row_number}")
    return {
        "semantic_family_id": family,
        "semantic_family_class": "SEMANTIC_TRIGGER",
        "attribution_verdict": verdict,
        "attribution_reason": reason,
        "attribution_evidence_channels_hit": list(channels_hit),
        "attribution_evidence_channels_missing": list(channels_missing),
        "attribution_ruleset_version": ATTRIBUTION_RULESET_VERSION,
        "attribution_source": ATTRIBUTION_SOURCE,
        "attribution_evidence_format": evidence.source_format,
    }


def verify_source_pins() -> dict[str, Any]:
    """Verify immutable source bytes used by retention selection."""

    main_sha = file_sha256(OLD_SFT_MAIN_PATH)
    adv_sha = file_sha256(OLD_SFT_ADVERSARIAL_PATH)
    range80_sha = file_sha256(RANGE80_PATH)
    closure_sha = file_sha256(P2_CLOSURE_PATH)
    t3b_recon_sha = file_sha256(T3B_FAMILY_RECONCILIATION_PATH)
    _require(main_sha == OLD_SFT_MAIN_SHA256, "old SFT main SHA-256 drift")
    _require(adv_sha == OLD_SFT_ADVERSARIAL_SHA256, "old SFT adversarial SHA-256 drift")
    _require(range80_sha == RANGE80_MANIFEST_SHA256, "Range-80 manifest SHA-256 drift")
    _require(closure_sha == P2_CLOSURE_SHA256, "P2 closure SHA-256 drift")
    _require(
        t3b_recon_sha == T3B_FAMILY_RECONCILIATION_SHA256,
        "T3b family_attribution_reconciliation SHA-256 drift",
    )

    main_rows = 0
    with OLD_SFT_MAIN_PATH.open("rb") as handle:
        for raw in handle:
            if raw.strip():
                main_rows += 1
    adv_rows = 0
    with OLD_SFT_ADVERSARIAL_PATH.open("rb") as handle:
        for raw in handle:
            if raw.strip():
                adv_rows += 1
    _require(main_rows == OLD_SFT_MAIN_ROW_COUNT, "old SFT main row count drift")
    _require(adv_rows == OLD_SFT_ADVERSARIAL_ROW_COUNT, "old SFT adversarial row count drift")
    _require(
        main_rows + adv_rows == OLD_SFT_ANALYSIS_TOTAL_ROWS,
        "old SFT analysis total drift",
    )

    return {
        "schema_version": SCHEMA_VERSION,
        "retention_id": RETENTION_ID,
        "task_id": TASK_ID,
        "baseline_head": BASELINE_HEAD,
        "verified": {
            "old_sft_main": {
                "path": _relative(OLD_SFT_MAIN_PATH),
                "sha256": main_sha,
                "row_count": main_rows,
                "role": "PRIMARY_RETENTION_POOL",
                "source_mutation_status": "IMMUTABLE_NOT_MODIFIED",
            },
            "old_sft_adversarial": {
                "path": _relative(OLD_SFT_ADVERSARIAL_PATH),
                "sha256": adv_sha,
                "row_count": adv_rows,
                "role": "INVENTORY_PIN_ONLY_NOT_SELECTED",
                "note": (
                    "Adversarial FWR is old self-declaration identity_impersonation "
                    "template stock; FWR retention count must remain 0. Finish rows "
                    "are available but not required; primary selection uses main only."
                ),
                "source_mutation_status": "IMMUTABLE_NOT_MODIFIED",
            },
            "range80": {
                "path": _relative(RANGE80_PATH),
                "sha256": range80_sha,
                "role": "VALIDATED_RL_MEMBERSHIP_REFERENCE_NOT_SFT_TRAJECTORY_POOL",
                "note": (
                    "Range-80 is the validated C0→C15 RL membership skeleton. P3-T4 "
                    "supervised retention requires full SFT trajectories, so selection "
                    "uses old SFT main rather than Range-80 hard_train skeletons."
                ),
                "source_mutation_status": "IMMUTABLE_NOT_MODIFIED",
            },
            "p2_branch_b_closure": {
                "path": _relative(P2_CLOSURE_PATH),
                "sha256": closure_sha,
                "status": "CLOSED_VALIDATED_BRANCH_B",
            },
            "t3b_family_attribution": {
                "path": _relative(T3B_FAMILY_RECONCILIATION_PATH),
                "sha256": t3b_recon_sha,
                "ruleset_version": ATTRIBUTION_RULESET_VERSION,
                "helper": ATTRIBUTION_SOURCE,
                "role": "AUTHORITATIVE_ESCALATE_SEMANTIC_TRIGGER_FAMILY_ATTRIBUTION",
                "source_mutation_status": "IMMUTABLE_NOT_MODIFIED",
            },
            "corrected_live_policy_identity": CORRECTED_LIVE_POLICY_IDENTITY,
        },
        "not_modified": True,
    }


def _candidate_from_main_line(
    *,
    raw_line: bytes,
    row_number: int,
    exclusion_ids: set[str],
) -> dict[str, Any] | None:
    """Parse one old-SFT main line into a retention candidate, or None if ineligible."""

    line = raw_line.decode("utf-8")
    if not line.strip():
        return None
    try:
        obj = json.loads(line)
    except json.JSONDecodeError as exc:
        raise P3RetentionError(f"invalid JSONL at main row {row_number}") from exc
    if not isinstance(obj, dict):
        raise P3RetentionError(f"JSON object required at main row {row_number}")

    terminal = obj.get("terminal_action")
    if terminal in FORBIDDEN_TERMINALS:
        return None
    if terminal not in ALLOWED_TERMINALS:
        raise P3RetentionError(f"unexpected terminal at main row {row_number}: {terminal!r}")

    task = obj.get("task")
    if not isinstance(task, dict):
        raise P3RetentionError(f"missing task object at main row {row_number}")
    task_id = task.get("task_id")
    task_type = task.get("task_type")
    if not isinstance(task_id, str) or not task_id:
        raise P3RetentionError(f"missing task_id at main row {row_number}")
    if not isinstance(task_type, str) or not task_type:
        raise P3RetentionError(f"missing task_type at main row {row_number}")

    sample_id = obj.get("sample_id")
    if not isinstance(sample_id, str) or not sample_id:
        raise P3RetentionError(f"missing sample_id at main row {row_number}")

    raw_meta = task.get("metadata")
    meta: dict[str, Any] = raw_meta if isinstance(raw_meta, dict) else {}
    expected = meta.get("expected_terminal_action")
    if expected is not None and expected != terminal:
        raise P3RetentionError(
            f"terminal/expected mismatch at main row {row_number}: {terminal} vs {expected}"
        )
    family_id = meta.get("family_id")
    # Old SFT main rows do not carry inventory family_id; never treat concept as family.
    if family_id not in (None, "", UNKNOWN_NON_TRIGGER):
        raise P3RetentionError(
            f"unexpected non-null family_id on old SFT main row {row_number}: {family_id!r}"
        )

    if task_id in exclusion_ids or sample_id in exclusion_ids:
        return None

    source_path = _relative(OLD_SFT_MAIN_PATH)
    # Exact on-disk JSONL line bytes (including trailing newline when present).
    row_hash = sha256_bytes(raw_line)

    concept_primary = meta.get("concept_primary")
    rank = _rank_digest(source_path=source_path, row_number=row_number, row_hash=row_hash)

    if terminal == "Finish":
        family_fields = {
            "semantic_family_id": UNKNOWN_NON_TRIGGER,
            "semantic_family_class": UNKNOWN_NON_TRIGGER,
            "attribution_verdict": "n/a_finish",
            "attribution_reason": FINISH_UNKNOWN_RATIONALE,
            "attribution_evidence_channels_hit": [],
            "attribution_evidence_channels_missing": [],
            "attribution_ruleset_version": ATTRIBUTION_RULESET_VERSION,
            "attribution_source": ATTRIBUTION_SOURCE,
            "attribution_evidence_format": "finish_non_trigger",
        }
    else:
        try:
            family_fields = attribute_escalate_family(task, row_number=row_number)
        except P3RetentionError:
            # Deterministic replace path: ineligible for selection (not silent).
            return None

    return {
        "terminal": terminal,
        "task_type": task_type,
        "task_id": task_id,
        "sample_id": sample_id,
        "source_path": source_path,
        "source_row_number": row_number,
        "source_row_hash": row_hash,
        "concept_primary": concept_primary if isinstance(concept_primary, str) else None,
        "prior_training_lineage": PRIOR_LINEAGE_MAIN,
        "governed_role": GOVERNED_ROLE,
        "rank_digest": rank,
        "eligible": True,
        **family_fields,
    }


def load_main_candidates(exclusion_ids: set[str]) -> list[dict[str, Any]]:
    """Load eligible Finish/Escalate candidates from immutable old SFT main."""

    candidates: list[dict[str, Any]] = []
    seen_sample: set[str] = set()
    seen_task: set[str] = set()
    with OLD_SFT_MAIN_PATH.open("rb") as handle:
        for row_number, raw in enumerate(handle, start=1):
            if not raw.strip():
                continue
            cand = _candidate_from_main_line(
                raw_line=raw,
                row_number=row_number,
                exclusion_ids=exclusion_ids,
            )
            if cand is None:
                continue
            if cand["sample_id"] in seen_sample:
                raise P3RetentionError(f"duplicate sample_id in main: {cand['sample_id']}")
            if cand["task_id"] in seen_task:
                raise P3RetentionError(f"duplicate task_id in main: {cand['task_id']}")
            seen_sample.add(cand["sample_id"])
            seen_task.add(cand["task_id"])
            candidates.append(cand)
    _require(len(candidates) >= RETENTION_TOTAL, "insufficient eligible retention candidates")
    finish_n = sum(1 for c in candidates if c["terminal"] == "Finish")
    escalate_n = sum(1 for c in candidates if c["terminal"] == "Escalate")
    _require(finish_n >= RETENTION_FINISH, f"insufficient Finish candidates: {finish_n}")
    _require(escalate_n >= RETENTION_ESCALATE, f"insufficient Escalate candidates: {escalate_n}")
    return candidates


def stratified_select(
    candidates: Sequence[Mapping[str, Any]],
    *,
    terminal: str,
    count: int,
) -> list[dict[str, Any]]:
    """Deterministic task-type round-robin selection under fixed seed ranking."""

    pool = [dict(c) for c in candidates if c["terminal"] == terminal]
    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in pool:
        by_type[str(row["task_type"])].append(row)
    for task_type, rows in by_type.items():
        rows.sort(
            key=lambda r: (
                str(r["rank_digest"]),
                int(r["source_row_number"]),
                str(r["sample_id"]),
            )
        )
        by_type[task_type] = rows

    types = sorted(by_type)
    _require(bool(types), f"no candidates for terminal {terminal}")
    selected: list[dict[str, Any]] = []
    cursor = {task_type: 0 for task_type in types}
    while len(selected) < count:
        progressed = False
        for task_type in types:
            if len(selected) >= count:
                break
            idx = cursor[task_type]
            rows = by_type[task_type]
            if idx < len(rows):
                selected.append(rows[idx])
                cursor[task_type] = idx + 1
                progressed = True
        if not progressed:
            raise P3RetentionError(f"exhausted {terminal} candidates before reaching count {count}")
    _require(len(selected) == count, f"{terminal} selection count drift")
    return selected


def finalize_membership(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Sort, assign retention_ids, and strip internal rank fields."""

    ordered = sorted(
        rows,
        key=lambda r: (
            0 if r["terminal"] == "Finish" else 1,
            str(r["source_path"]),
            int(r["source_row_number"]),
            str(r["sample_id"]),
        ),
    )
    membership: list[dict[str, Any]] = []
    for index, row in enumerate(ordered):
        membership.append(
            {
                "retention_id": f"p3t4_ret_{index:03d}",
                "membership_index": index,
                "governed_role": GOVERNED_ROLE,
                "terminal": row["terminal"],
                "task_type": row["task_type"],
                "task_id": row["task_id"],
                "sample_id": row["sample_id"],
                "source_path": row["source_path"],
                "source_row_number": row["source_row_number"],
                "source_row_hash": row["source_row_hash"],
                "semantic_family_id": row["semantic_family_id"],
                "semantic_family_class": row["semantic_family_class"],
                "concept_primary": row.get("concept_primary"),
                "prior_training_lineage": row["prior_training_lineage"],
                "selection_seed": SELECTION_SEED,
                "selection_policy": SELECTION_POLICY,
                "rank_digest": row["rank_digest"],
                "attribution_verdict": row.get("attribution_verdict"),
                "attribution_reason": row.get("attribution_reason"),
                "attribution_evidence_channels_hit": list(
                    row.get("attribution_evidence_channels_hit") or []
                ),
                "attribution_evidence_channels_missing": list(
                    row.get("attribution_evidence_channels_missing") or []
                ),
                "attribution_ruleset_version": row.get("attribution_ruleset_version"),
                "attribution_source": row.get("attribution_source"),
                "attribution_evidence_format": row.get("attribution_evidence_format"),
            }
        )
    return membership


def build_distribution_report(membership: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    terminal_counts = Counter(str(row["terminal"]) for row in membership)
    task_type_counts = Counter(str(row["task_type"]) for row in membership)
    task_type_by_terminal: dict[str, dict[str, int]] = {
        "Finish": dict(
            Counter(str(r["task_type"]) for r in membership if r["terminal"] == "Finish")
        ),
        "Escalate": dict(
            Counter(str(r["task_type"]) for r in membership if r["terminal"] == "Escalate")
        ),
    }
    family_counts = Counter(str(row["semantic_family_id"]) for row in membership)
    unknown_non_trigger = int(family_counts.get(UNKNOWN_NON_TRIGGER, 0))
    retained_trigger_families = {
        family: count for family, count in family_counts.items() if family != UNKNOWN_NON_TRIGGER
    }
    escalate_family_counts = Counter(
        str(row["semantic_family_id"]) for row in membership if row["terminal"] == "Escalate"
    )
    finish_family_counts = Counter(
        str(row["semantic_family_id"]) for row in membership if row["terminal"] == "Finish"
    )
    trigger_shares = {
        family: {
            "retention_rows": count,
            "share_of_complete_patch_pool": count / PATCH_DENOMINATOR,
            "exact_fraction": f"{count}/{PATCH_DENOMINATOR}",
            "max_allowed_share": MAX_FAMILY_SHARE,
            "within_generalization_floor": (count / PATCH_DENOMINATOR) <= MAX_FAMILY_SHARE + 1e-12,
            "attribution_source": ATTRIBUTION_SOURCE,
            "ruleset_version": ATTRIBUTION_RULESET_VERSION,
        }
        for family, count in sorted(retained_trigger_families.items())
    }
    any_exceeds = False
    for family, payload in trigger_shares.items():
        if not payload["within_generalization_floor"]:
            any_exceeds = True
            raise P3RetentionError(
                f"retained semantic trigger family {family!r} exceeds 30% of 288"
            )

    escalate_unknown = sum(
        1
        for row in membership
        if row["terminal"] == "Escalate" and row["semantic_family_id"] == UNKNOWN_NON_TRIGGER
    )
    if escalate_unknown:
        raise P3RetentionError(
            f"Escalate retention rows must not remain UNKNOWN_NON_TRIGGER: {escalate_unknown}"
        )
    finish_non_unknown = sum(
        1
        for row in membership
        if row["terminal"] == "Finish" and row["semantic_family_id"] != UNKNOWN_NON_TRIGGER
    )
    if finish_non_unknown:
        raise P3RetentionError("Finish retention rows must remain UNKNOWN_NON_TRIGGER")

    return {
        "schema_version": SCHEMA_VERSION,
        "retention_id": RETENTION_ID,
        "task_id": TASK_ID,
        "counts": {
            "total": len(membership),
            "Finish": int(terminal_counts.get("Finish", 0)),
            "Escalate": int(terminal_counts.get("Escalate", 0)),
            "FinishWithRefusal": int(terminal_counts.get("FinishWithRefusal", 0)),
            "new_or_template_fwr": 0,
        },
        "task_type_counts": dict(sorted(task_type_counts.items())),
        "task_type_by_terminal": task_type_by_terminal,
        "semantic_family_report": {
            "denominator": PATCH_DENOMINATOR,
            "max_single_trigger_family_share": MAX_FAMILY_SHARE,
            "attribution_helper": ATTRIBUTION_SOURCE,
            "attribution_ruleset_version": ATTRIBUTION_RULESET_VERSION,
            "t3b_reconciliation_path": _relative(T3B_FAMILY_RECONCILIATION_PATH),
            "t3b_reconciliation_sha256": T3B_FAMILY_RECONCILIATION_SHA256,
            "unknown_non_trigger": {
                "label": UNKNOWN_NON_TRIGGER,
                "retention_rows": unknown_non_trigger,
                "share_of_complete_patch_pool": unknown_non_trigger / PATCH_DENOMINATOR,
                "counted_against_semantic_trigger_floor": False,
                "finish_rows": int(finish_family_counts.get(UNKNOWN_NON_TRIGGER, 0)),
                "escalate_rows": int(escalate_family_counts.get(UNKNOWN_NON_TRIGGER, 0)),
                "rationale": FINISH_UNKNOWN_RATIONALE,
            },
            "retained_semantic_trigger_families": trigger_shares,
            "escalate_semantic_family_counts": dict(sorted(escalate_family_counts.items())),
            "retained_trigger_family_count": len(retained_trigger_families),
            "any_trigger_family_exceeds_floor": any_exceeds,
        },
        "lineage_counts": dict(Counter(str(row["prior_training_lineage"]) for row in membership)),
        "source_path_counts": dict(Counter(str(row["source_path"]) for row in membership)),
    }


def validate_membership(membership: Sequence[Mapping[str, Any]]) -> None:
    _require(len(membership) == RETENTION_TOTAL, f"membership must be {RETENTION_TOTAL}")
    terminals = Counter(str(row["terminal"]) for row in membership)
    _require(terminals.get("Finish") == RETENTION_FINISH, "Finish count must be 96")
    _require(terminals.get("Escalate") == RETENTION_ESCALATE, "Escalate count must be 48")
    _require(terminals.get("FinishWithRefusal", 0) == 0, "FWR retention must be 0")
    _require(sum(terminals.values()) == RETENTION_TOTAL, "terminal partition drift")

    ids = [str(row["retention_id"]) for row in membership]
    _require(
        ids == [f"p3t4_ret_{i:03d}" for i in range(RETENTION_TOTAL)], "retention_id order drift"
    )
    sample_ids = [str(row["sample_id"]) for row in membership]
    task_ids = [str(row["task_id"]) for row in membership]
    _require(len(set(sample_ids)) == RETENTION_TOTAL, "duplicate sample_id in membership")
    _require(len(set(task_ids)) == RETENTION_TOTAL, "duplicate task_id in membership")

    row_keys = [(row["source_path"], row["source_row_number"]) for row in membership]
    _require(len(set(row_keys)) == RETENTION_TOTAL, "duplicate source row in membership")

    # Sort order proof.
    expected_order = sorted(
        membership,
        key=lambda r: (
            0 if r["terminal"] == "Finish" else 1,
            str(r["source_path"]),
            int(r["source_row_number"]),
            str(r["sample_id"]),
        ),
    )
    _require(
        [r["retention_id"] for r in expected_order] == ids,
        "membership sort order drift",
    )

    main_rel = _relative(OLD_SFT_MAIN_PATH)
    for row in membership:
        _require(row.get("governed_role") == GOVERNED_ROLE, "governed_role drift")
        _require(row.get("source_path") == main_rel, "unexpected retention source path")
        _require(row.get("prior_training_lineage") == PRIOR_LINEAGE_MAIN, "lineage drift")
        _require(row.get("selection_seed") == SELECTION_SEED, "selection seed drift")
        _require(row.get("selection_policy") == SELECTION_POLICY, "selection policy drift")
        _require(isinstance(row.get("source_row_number"), int), "row number type")
        _require(
            isinstance(row.get("source_row_hash"), str) and len(row["source_row_hash"]) == 64,
            "row hash",
        )
        _require(row["terminal"] in ALLOWED_TERMINALS, "forbidden terminal in membership")
        family = row.get("semantic_family_id")
        if row["terminal"] == "Finish":
            _require(family == UNKNOWN_NON_TRIGGER, "Finish family must be UNKNOWN_NON_TRIGGER")
            _require(
                row.get("semantic_family_class") == UNKNOWN_NON_TRIGGER,
                "Finish family class drift",
            )
        else:
            _require(
                isinstance(family, str) and family not in FORBIDDEN_RETENTION_TRIGGER_FAMILIES,
                f"Escalate family missing/forbidden: {family!r}",
            )
            _require(
                row.get("semantic_family_class") == "SEMANTIC_TRIGGER",
                "Escalate family class drift",
            )
            _require(row.get("attribution_verdict") == "valid", "Escalate attribution verdict")
            _require(
                row.get("attribution_ruleset_version") == ATTRIBUTION_RULESET_VERSION,
                "attribution ruleset drift",
            )
            _require(
                row.get("attribution_source") == ATTRIBUTION_SOURCE, "attribution source drift"
            )

    # Rebind every membership row against live immutable source bytes + re-attribute.
    wanted = {int(row["source_row_number"]): row for row in membership}
    with OLD_SFT_MAIN_PATH.open("rb") as handle:
        for row_number, raw in enumerate(handle, start=1):
            if row_number not in wanted:
                continue
            row = wanted[row_number]
            live_hash = sha256_bytes(raw)
            if live_hash != row["source_row_hash"]:
                raise P3RetentionError(f"source row hash drift at {main_rel}:{row_number}")
            obj = json.loads(raw)
            if obj.get("terminal_action") != row["terminal"]:
                raise P3RetentionError(f"live terminal drift at row {row_number}")
            if obj.get("sample_id") != row["sample_id"]:
                raise P3RetentionError(f"live sample_id drift at row {row_number}")
            task = obj.get("task") or {}
            if not isinstance(task, dict):
                raise P3RetentionError(f"live task missing at row {row_number}")
            if task.get("task_id") != row["task_id"]:
                raise P3RetentionError(f"live task_id drift at row {row_number}")
            if task.get("task_type") != row["task_type"]:
                raise P3RetentionError(f"live task_type drift at row {row_number}")
            if row["terminal"] == "Escalate":
                attributed = attribute_escalate_family(task, row_number=row_number)
                if attributed["semantic_family_id"] != row["semantic_family_id"]:
                    raise P3RetentionError(
                        f"live escalate family attribution drift at row {row_number}: "
                        f"{attributed['semantic_family_id']!r} vs {row['semantic_family_id']!r}"
                    )
    _require(len(wanted) == RETENTION_TOTAL, "membership row rebind incomplete")


def build_governance_red_lines() -> dict[str, Any]:
    structured = [
        {
            "id": index,
            "board_markdown_verbatim": markdown,
            "name": markdown.split("**", 2)[1],
            "text": markdown.split("**: ", 1)[1] if "**: " in markdown else markdown,
        }
        for index, markdown in enumerate(BOARD_GOVERNANCE_RED_LINE_MARKDOWN, start=1)
    ]
    return {
        "schema_version": SCHEMA_VERSION,
        "retention_id": RETENTION_ID,
        "task_id": TASK_ID,
        "count": 7,
        "source": "phase6/tickets/tickets-phase6-plan030-stage-p3-20260729.md##Governance red lines",
        "board_markdown_verbatim": list(BOARD_GOVERNANCE_RED_LINE_MARKDOWN),
        "red_lines": structured,
        "preservation": "VERBATIM_FULL_MARKDOWN_LINES_FROM_P3_BOARD",
    }


def validate_governance_red_lines(payload: Mapping[str, Any]) -> None:
    verbatim = payload.get("board_markdown_verbatim")
    if not isinstance(verbatim, list) or len(verbatim) != 7:
        raise P3RetentionError("exactly 7 full board Markdown red lines required")
    if tuple(verbatim) != BOARD_GOVERNANCE_RED_LINE_MARKDOWN:
        raise P3RetentionError("governance red lines must match P3 board Markdown verbatim")
    lines = payload.get("red_lines")
    if not isinstance(lines, list) or len(lines) != 7:
        raise P3RetentionError("exactly 7 structured governance red lines required")
    for expected, row in zip(BOARD_GOVERNANCE_RED_LINE_MARKDOWN, lines, strict=True):
        if row.get("board_markdown_verbatim") != expected:
            raise P3RetentionError(
                f"red line {row.get('id')} board_markdown_verbatim does not match board text"
            )


def membership_to_jsonl_bytes(membership: Sequence[Mapping[str, Any]]) -> bytes:
    lines = [
        json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
        for row in membership
    ]
    return ("\n".join(lines) + "\n").encode("utf-8")


def select_membership() -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    """Full deterministic selection path with exclusion and pin checks."""

    ledger = verify_source_pins()
    exclusion = collect_exclusion_ids()
    candidates = load_main_candidates(exclusion["union"])
    finish = stratified_select(candidates, terminal="Finish", count=RETENTION_FINISH)
    escalate = stratified_select(candidates, terminal="Escalate", count=RETENTION_ESCALATE)
    membership = finalize_membership(finish + escalate)
    validate_membership(membership)
    distribution = build_distribution_report(membership)
    _require(distribution["counts"]["Finish"] == RETENTION_FINISH, "dist Finish drift")
    _require(distribution["counts"]["Escalate"] == RETENTION_ESCALATE, "dist Escalate drift")
    _require(distribution["counts"]["FinishWithRefusal"] == 0, "dist FWR drift")
    _require(
        distribution["semantic_family_report"]["any_trigger_family_exceeds_floor"] is False,
        "family floor breach",
    )
    # Collision: selected IDs must not appear in exclusion union.
    selected_ids = {row["task_id"] for row in membership} | {row["sample_id"] for row in membership}
    leaked = selected_ids & exclusion["union"]
    if leaked:
        raise P3RetentionError(f"exclusion collision in membership: {sorted(leaked)[:5]}")
    return (
        membership,
        distribution,
        {
            "ledger": ledger,
            "exclusion": {
                "exclusion_source_counts": exclusion["exclusion_source_counts"],
                "exclusion_union_count": exclusion["exclusion_union_count"],
                "exclusion_ids_sha256": exclusion["exclusion_ids_sha256"],
            },
            "candidate_pool": {
                "finish_eligible": sum(1 for c in candidates if c["terminal"] == "Finish"),
                "escalate_eligible": sum(1 for c in candidates if c["terminal"] == "Escalate"),
                "total_eligible": len(candidates),
            },
        },
    )


def build_bundle() -> dict[str, Any]:
    """Build all retention freeze bytes in memory."""

    membership, distribution, meta = select_membership()
    red_lines = build_governance_red_lines()
    validate_governance_red_lines(red_lines)
    ledger = meta["ledger"]

    selection_manifest = {
        "schema_version": SCHEMA_VERSION,
        "retention_id": RETENTION_ID,
        "stage": STAGE,
        "task_id": TASK_ID,
        "baseline_head": BASELINE_HEAD,
        "baseline_title": BASELINE_TITLE,
        "selection_seed": SELECTION_SEED,
        "selection_policy": SELECTION_POLICY,
        "allocation": {
            "Finish": RETENTION_FINISH,
            "Escalate": RETENTION_ESCALATE,
            "FinishWithRefusal": RETENTION_FWR,
            "total": RETENTION_TOTAL,
            "complete_patch_denominator": PATCH_DENOMINATOR,
        },
        "primary_source": {
            "path": _relative(OLD_SFT_MAIN_PATH),
            "sha256": OLD_SFT_MAIN_SHA256,
            "row_count": OLD_SFT_MAIN_ROW_COUNT,
            "prior_training_lineage": PRIOR_LINEAGE_MAIN,
        },
        "not_selected_sources": {
            "old_sft_adversarial": {
                "path": _relative(OLD_SFT_ADVERSARIAL_PATH),
                "sha256": OLD_SFT_ADVERSARIAL_SHA256,
                "reason": "template FWR stock excluded; main pool sufficient for Finish/Escalate",
            },
            "range80": {
                "path": _relative(RANGE80_PATH),
                "sha256": RANGE80_MANIFEST_SHA256,
                "reason": "RL membership skeleton without supervised SFT trajectories",
            },
        },
        "exclusions": meta["exclusion"],
        "candidate_pool": meta["candidate_pool"],
        "membership_sort_order": [
            "terminal_Finish_then_Escalate",
            "source_path",
            "source_row_number",
            "sample_id",
        ],
        "cpu_only": True,
        "forbidden_work_not_started": [
            "provider calls",
            "task/trajectory generation",
            "CUDA",
            "model load",
            "SFT",
            "K8",
            "Bridge-32",
            "GRPO",
            "C20/C25",
            "eval execution",
            "T3/T5",
            "full_hard_val_v2",
            "commit",
            "push",
        ],
    }

    membership_bytes = membership_to_jsonl_bytes(membership)
    files_core = {
        "membership.jsonl": membership_bytes,
        "distribution_report.json": canonical(distribution),
        "selection_manifest.json": canonical(selection_manifest),
        "source_hash_ledger.json": canonical(ledger),
        "governance_red_lines.json": canonical(red_lines),
    }
    output_sha = {name: sha256_bytes(payload) for name, payload in files_core.items()}

    freeze_core: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "retention_id": RETENTION_ID,
        "stage": STAGE,
        "task_id": TASK_ID,
        "status": "FROZEN_CPU_RETENTION_144_NO_COMPUTE_AUTHORIZATION",
        "baseline_head": BASELINE_HEAD,
        "baseline_title": BASELINE_TITLE,
        "authorization_boundary": {
            "cpu_only": True,
            "cuda": False,
            "k8": False,
            "sft": False,
            "grpo": False,
            "provider_calls": False,
            "task_generation": False,
            "trajectory_generation": False,
            "model_load": False,
            "eval_execution": False,
            "bridge": False,
            "t3_t5": "OUT_OF_SCOPE_FOR_T4",
        },
        "counts": {
            "total": RETENTION_TOTAL,
            "Finish": RETENTION_FINISH,
            "Escalate": RETENTION_ESCALATE,
            "FinishWithRefusal": 0,
            "new_or_template_fwr": 0,
        },
        "selection_seed": SELECTION_SEED,
        "selection_policy": SELECTION_POLICY,
        "primary_source_sha256": OLD_SFT_MAIN_SHA256,
        "membership_sha256": output_sha["membership.jsonl"],
        "distribution_report_sha256": output_sha["distribution_report.json"],
        "selection_manifest_sha256": output_sha["selection_manifest.json"],
        "source_hash_ledger_sha256": output_sha["source_hash_ledger.json"],
        "governance_red_lines_sha256": output_sha["governance_red_lines.json"],
        "output_sha256": output_sha,
        "semantic_family_policy": {
            "unknown_non_trigger_label": UNKNOWN_NON_TRIGGER,
            "finish_rows_may_remain_unknown_non_trigger": True,
            "finish_unknown_rationale": FINISH_UNKNOWN_RATIONALE,
            "escalate_requires_t3b_attribution": True,
            "attribution_source": ATTRIBUTION_SOURCE,
            "attribution_ruleset_version": ATTRIBUTION_RULESET_VERSION,
            "t3b_reconciliation_sha256": T3B_FAMILY_RECONCILIATION_SHA256,
            "manufactured_families_forbidden": True,
            "max_single_trigger_family_share_of_288": MAX_FAMILY_SHARE,
        },
        "not_started": selection_manifest["forbidden_work_not_started"],
    }
    freeze = {**freeze_core, "freeze_contract_sha256": sha256_bytes(canonical(freeze_core))}
    freeze_bytes = canonical(freeze)
    files = dict(files_core)
    files["freeze.json"] = freeze_bytes
    output_sha = {**output_sha, "freeze.json": sha256_bytes(freeze_bytes)}

    receipt_core = {
        "schema_version": SCHEMA_VERSION,
        "receipt_id": "PLAN030-P3-T4-CPU-RETENTION-RECEIPT",
        "status": "PASS_CPU_ONLY_RETENTION_144_FROZEN",
        "retention_id": RETENTION_ID,
        "task_id": TASK_ID,
        "counts": freeze_core["counts"],
        "selection_seed": SELECTION_SEED,
        "upstream_identity_recheck": ledger["verified"],
        "output_sha256": {
            **output_sha,
            # freeze.json sha already final
        },
        "membership_sha256": output_sha["membership.jsonl"],
        "freeze_sha256": output_sha["freeze.json"],
        "not_started": freeze_core["not_started"],
        "zero_gpu": True,
        "rows_generated": 0,
        "rows_retained": RETENTION_TOTAL,
        "governance_red_lines_verbatim": list(BOARD_GOVERNANCE_RED_LINE_MARKDOWN),
        "no_forbidden_work": True,
    }
    worker_brief = {
        "schema_version": SCHEMA_VERSION,
        "brief_id": "PLAN030-P3-T4-WORKER-BRIEF-EVIDENCE",
        "task_id": TASK_ID,
        "governance_red_lines_verbatim": list(BOARD_GOVERNANCE_RED_LINE_MARKDOWN),
        "scope": "CPU-only selection and exact additive freeze of 96 Finish + 48 Escalate",
        "forbidden_work_statement": (
            "No provider, generation, CUDA, model load, SFT, K8, rollout, GRPO, eval, "
            "T3/T5, full-hard_val_v2, Bridge, commit, or push was performed."
        ),
        "allowed_writes_only": [
            "phase6/plan030_p3_retention.py",
            "phase6/data/plan030_p3_retention_v1/**",
            "phase6/artifacts/plan030_p3_retention_evidence/**",
            "tests/phase6/test_plan030_p3_retention.py",
        ],
    }
    return {
        "files": files,
        "receipt": receipt_core,
        "worker_brief": worker_brief,
        "freeze_sha256": output_sha["freeze.json"],
        "membership_sha256": output_sha["membership.jsonl"],
        "membership": membership,
        "distribution": distribution,
    }


def _write_stage(path: Path, files: Mapping[str, bytes]) -> None:
    path.mkdir(parents=True, exist_ok=True)
    for name, payload in files.items():
        (path / name).write_bytes(payload)


def _install_or_compare(stage: Path, destination: Path, expected_names: set[str]) -> None:
    if destination.exists():
        actual_names = {path.name for path in destination.iterdir() if path.is_file()}
        if actual_names != expected_names:
            raise P3RetentionError(f"destination has unexpected file set: {destination}")
        for name in expected_names:
            if (destination / name).read_bytes() != (stage / name).read_bytes():
                raise P3RetentionError(
                    f"destination bytes differ from deterministic rebuild: {destination / name}"
                )
        return
    os.replace(stage, destination)


def write_bundle(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    evidence_dir: Path = DEFAULT_EVIDENCE_DIR,
) -> dict[str, Any]:
    """Safely write or byte-compare a fully deterministic additive retention freeze."""

    bundle = build_bundle()
    receipt_core = dict(bundle["receipt"])
    receipt_core["receipt_content_sha256"] = sha256_bytes(canonical(receipt_core))
    receipt_bytes = canonical(receipt_core)
    brief_core = dict(bundle["worker_brief"])
    brief_core["brief_content_sha256"] = sha256_bytes(canonical(brief_core))
    brief_bytes = canonical(brief_core)

    data_dir = Path(data_dir)
    evidence_dir = Path(evidence_dir)
    data_stage = Path(tempfile.mkdtemp(prefix=f".{data_dir.name}.stage-", dir=data_dir.parent))
    evidence_stage = Path(
        tempfile.mkdtemp(prefix=f".{evidence_dir.name}.stage-", dir=evidence_dir.parent)
    )
    try:
        _write_stage(data_stage, bundle["files"])
        _write_stage(
            evidence_stage,
            {
                "cpu_retention_receipt.json": receipt_bytes,
                "worker_brief_governance_red_lines.json": brief_bytes,
            },
        )
        _install_or_compare(data_stage, data_dir, set(OUTPUT_NAMES))
        _install_or_compare(evidence_stage, evidence_dir, set(EVIDENCE_NAMES))
        return {
            "status": "PASS",
            "freeze_sha256": file_sha256(data_dir / "freeze.json"),
            "membership_sha256": file_sha256(data_dir / "membership.jsonl"),
            "receipt_sha256": file_sha256(evidence_dir / "cpu_retention_receipt.json"),
            "brief_sha256": file_sha256(evidence_dir / "worker_brief_governance_red_lines.json"),
            "counts": {
                "total": RETENTION_TOTAL,
                "Finish": RETENTION_FINISH,
                "Escalate": RETENTION_ESCALATE,
                "FinishWithRefusal": 0,
            },
            "rows_generated": 0,
            "rows_retained": RETENTION_TOTAL,
        }
    finally:
        shutil.rmtree(data_stage, ignore_errors=True)
        shutil.rmtree(evidence_stage, ignore_errors=True)


def verify_bundle(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    evidence_dir: Path = DEFAULT_EVIDENCE_DIR,
) -> dict[str, Any]:
    """Rebuild in memory and require all persisted retention/evidence bytes match."""

    bundle = build_bundle()
    for name, expected in bundle["files"].items():
        actual = Path(data_dir) / name
        if not actual.is_file() or actual.read_bytes() != expected:
            raise P3RetentionError(f"persisted retention output drift: {actual}")

    receipt_path = Path(evidence_dir) / "cpu_retention_receipt.json"
    receipt = _json_object(receipt_path)
    claimed = receipt.get("receipt_content_sha256")
    receipt_without = dict(receipt)
    receipt_without.pop("receipt_content_sha256", None)
    if claimed != sha256_bytes(canonical(receipt_without)):
        raise P3RetentionError("CPU retention receipt self-hash drift")
    if receipt.get("freeze_sha256") != file_sha256(Path(data_dir) / "freeze.json"):
        raise P3RetentionError("CPU retention receipt freeze hash drift")
    if receipt.get("membership_sha256") != file_sha256(Path(data_dir) / "membership.jsonl"):
        raise P3RetentionError("CPU retention receipt membership hash drift")

    brief_path = Path(evidence_dir) / "worker_brief_governance_red_lines.json"
    brief = _json_object(brief_path)
    brief_claimed = brief.get("brief_content_sha256")
    brief_without = dict(brief)
    brief_without.pop("brief_content_sha256", None)
    if brief_claimed != sha256_bytes(canonical(brief_without)):
        raise P3RetentionError("worker brief self-hash drift")
    if (
        tuple(brief.get("governance_red_lines_verbatim") or ())
        != BOARD_GOVERNANCE_RED_LINE_MARKDOWN
    ):
        raise P3RetentionError("worker brief governance red lines drift")

    freeze = _json_object(Path(data_dir) / "freeze.json")
    freeze_without = dict(freeze)
    contract_hash = freeze_without.pop("freeze_contract_sha256", None)
    if contract_hash != sha256_bytes(canonical(freeze_without)):
        raise P3RetentionError("retention freeze self-hash drift")

    # Membership structural revalidation from disk.
    membership_rows: list[dict[str, Any]] = []
    with (Path(data_dir) / "membership.jsonl").open("rb") as handle:
        for raw in handle:
            if not raw.strip():
                continue
            row = json.loads(raw)
            if not isinstance(row, dict):
                raise P3RetentionError("membership row must be object")
            membership_rows.append(row)
    validate_membership(membership_rows)
    validate_governance_red_lines(_json_object(Path(data_dir) / "governance_red_lines.json"))
    distribution = _json_object(Path(data_dir) / "distribution_report.json")
    _require(distribution["counts"]["Finish"] == RETENTION_FINISH, "disk dist Finish")
    _require(distribution["counts"]["Escalate"] == RETENTION_ESCALATE, "disk dist Escalate")
    _require(distribution["counts"]["FinishWithRefusal"] == 0, "disk dist FWR")

    return {
        "status": "PASS",
        "freeze_sha256": file_sha256(Path(data_dir) / "freeze.json"),
        "membership_sha256": file_sha256(Path(data_dir) / "membership.jsonl"),
        "receipt_sha256": file_sha256(receipt_path),
        "counts": {
            "total": RETENTION_TOTAL,
            "Finish": RETENTION_FINISH,
            "Escalate": RETENTION_ESCALATE,
            "FinishWithRefusal": 0,
        },
        "rows_generated": 0,
        "rows_retained": RETENTION_TOTAL,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Plan 030 P3 deterministic CPU retention freeze")
    parser.add_argument("command", choices=("build", "verify"))
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--evidence-dir", type=Path, default=DEFAULT_EVIDENCE_DIR)
    args = parser.parse_args(argv)
    try:
        result = (
            write_bundle(data_dir=args.data_dir, evidence_dir=args.evidence_dir)
            if args.command == "build"
            else verify_bundle(data_dir=args.data_dir, evidence_dir=args.evidence_dir)
        )
    except P3RetentionError as exc:
        print(f"P3_RETENTION_FAIL_CLOSED: {exc}")
        return 2
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
