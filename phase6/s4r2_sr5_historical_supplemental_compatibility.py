"""CPU-only compatibility preflight for the historical paid purchase-FWR supplement.

The 16 historical records remain an independent, candidate-only supplemental
tier.  This module authenticates their already-persisted bytes and computes
conditional arithmetic only; it does not replay, judge, admit, probe, or merge
them into the immutable 960-row canonical core.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from phase6.s4r2_sr5_core_payload_provenance import HARD_TASK_INPUT_FIELDS

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "phase6/data/sr5_purchase_fwr_l1l2_redesign_wave1"
EVIDENCE_DIR = REPO_ROOT / "phase6/artifacts/s4r2_sr5_purchase_fwr_l1l2_redesign_evidence"
CORE_PAYLOAD_DIR = REPO_ROOT / "phase6/artifacts/s4r2_sr5_core_payload_provenance_dev_evidence"
BALANCE_DIR = REPO_ROOT / "phase6/artifacts/s4r2_sr5_core_balance_preflight_dev_evidence"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "phase6/artifacts/s4r2_sr5_historical_supplemental_compatibility_preflight_evidence"

TASKS_PATH = DATA_DIR / "tasks.jsonl"
FREEZE_PATH = DATA_DIR / "request_freeze.json"
FREEZE_SHA_PATH = DATA_DIR / "request_freeze.sha256"
GENERATION_MANIFEST_PATH = DATA_DIR / "generation_manifest.jsonl"
VALIDATION_PATH = DATA_DIR / "validation_report.json"
LADDER_PATH = DATA_DIR / "combined_ladder_manifest.json"
BUNDLE_VALIDATION_PATH = EVIDENCE_DIR / "bundle_validation_report.json"
LADDER_EVIDENCE_PATH = EVIDENCE_DIR / "ladder_structure_report.json"
V3_REPORT_PATH = EVIDENCE_DIR / "sr5a_v3_report.json"
V3_RECORDS_PATH = EVIDENCE_DIR / "sr5a_v3_records.jsonl"
HISTORICAL_HASHES_PATH = EVIDENCE_DIR / "hashes.json"
CORE_INVENTORY_PATH = CORE_PAYLOAD_DIR / "recovered_task_provenance_inventory.jsonl"
RANGE_SKELETON_PATH = BALANCE_DIR / "maximal_range_existing_only_skeleton.jsonl"
CENTER_SKELETON_PATH = BALANCE_DIR / "maximal_exact_center_existing_only_skeleton.jsonl"

ACTIONS = ("Finish", "Escalate", "FinishWithRefusal")
CORE_AVAILABLE = {"Finish": 831, "Escalate": 101, "FinishWithRefusal": 28}
CONDITIONAL_STATUS = "CONDITIONAL_OWNER_ACCEPTANCE_REQUIRED_PRE_K8_PENDING_NOT_ADMISSION"
UNKNOWN = "UNKNOWN"


class HistoricalSupplementalCompatibilityError(ValueError):
    """Raised when persisted supplemental bytes or core bindings drift."""


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_path(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _canonical_bytes(value: Any, *, newline: bool = False) -> bytes:
    text = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return (text + "\n" if newline else text).encode("utf-8")


def _canonical_sha256(value: Any) -> str:
    return _sha256_bytes(_canonical_bytes(value))


def _relative(path: Path) -> str:
    try:
        return path.relative_to(REPO_ROOT).as_posix()
    except ValueError as exc:
        raise HistoricalSupplementalCompatibilityError(f"path outside repository: {path}") from exc


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise HistoricalSupplementalCompatibilityError(f"required input missing: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise HistoricalSupplementalCompatibilityError(f"JSON object required: {path}")
    return value


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise HistoricalSupplementalCompatibilityError(f"required input missing: {path}")
    rows: list[dict[str, Any]] = []
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        try:
            value = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise HistoricalSupplementalCompatibilityError(f"invalid JSONL at {path}:{line_no}") from exc
        if not isinstance(value, dict):
            raise HistoricalSupplementalCompatibilityError(f"non-object JSONL row at {path}:{line_no}")
        rows.append(
            {
                "line": line_no,
                "line_sha256": _sha256_bytes(raw.encode("utf-8")),
                "line_with_newline_sha256": _sha256_bytes((raw + "\n").encode("utf-8")),
                "value": value,
            }
        )
    return rows


def _reference(path: Path, wrapped: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "path": _relative(path),
        "file_sha256": _sha256_path(path),
        "line": int(wrapped["line"]),
        "line_sha256": str(wrapped["line_sha256"]),
    }


def _index(rows: Sequence[Mapping[str, Any]], field: str, label: str) -> dict[str, Mapping[str, Any]]:
    output: dict[str, Mapping[str, Any]] = {}
    for row in rows:
        value = row["value"]
        key = value.get(field) if isinstance(value, Mapping) else None
        if not isinstance(key, str) or not key:
            raise HistoricalSupplementalCompatibilityError(f"{label}: missing {field}")
        if key in output:
            raise HistoricalSupplementalCompatibilityError(f"{label}: duplicate {field}={key!r}")
        output[key] = row
    return output


def _verify_historical_ledger() -> dict[str, str]:
    ledger = _read_json(HISTORICAL_HASHES_PATH)
    expected = {
        "data/combined_ladder_manifest.json": DATA_DIR / "combined_ladder_manifest.json",
        "data/generation_manifest.jsonl": GENERATION_MANIFEST_PATH,
        "data/generation_summary.json": DATA_DIR / "generation_summary.json",
        "data/request_freeze.json": FREEZE_PATH,
        "data/request_freeze.sha256": FREEZE_SHA_PATH,
        "data/tasks.jsonl": TASKS_PATH,
        "data/validation_report.json": VALIDATION_PATH,
        "evidence/bundle_validation_report.json": BUNDLE_VALIDATION_PATH,
        "evidence/ladder_structure_report.json": LADDER_EVIDENCE_PATH,
        "evidence/sr5a_v3_records.jsonl": V3_RECORDS_PATH,
        "evidence/sr5a_v3_report.json": V3_REPORT_PATH,
    }
    for key, path in expected.items():
        if ledger.get(key) != _sha256_path(path):
            raise HistoricalSupplementalCompatibilityError(f"historical ledger mismatch: {key}")
    return {key: str(ledger[key]) for key in sorted(expected)}


def _load_historical_bundle() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Authenticate persisted existence/status only; never re-evaluate historical conclusions."""

    ledger = _verify_historical_ledger()
    tasks = _read_jsonl(TASKS_PATH)
    manifests = _index(_read_jsonl(GENERATION_MANIFEST_PATH), "task_id", "generation manifest")
    freeze = _read_json(FREEZE_PATH)
    ladder = _read_json(LADDER_PATH)
    ladder_evidence = _read_json(LADDER_EVIDENCE_PATH)
    validation = _read_json(VALIDATION_PATH)
    bundle = _read_json(BUNDLE_VALIDATION_PATH)
    v3_report = _read_json(V3_REPORT_PATH)
    v3_records = _read_jsonl(V3_RECORDS_PATH)
    frozen_digest = FREEZE_SHA_PATH.read_text(encoding="utf-8").strip()
    if frozen_digest != _sha256_path(FREEZE_PATH):
        raise HistoricalSupplementalCompatibilityError("request_freeze.sha256 does not bind request_freeze.json")
    if len(tasks) != 16 or len(manifests) != 16 or len(freeze.get("requests", [])) != 16:
        raise HistoricalSupplementalCompatibilityError("historical supplemental task/request count is not exactly 16")
    required_status = {
        "candidate_only": True,
        "owner_accepted": False,
        "packet_eligible": False,
        "probed": False,
        "training_authorized": False,
    }
    for name, document in (("bundle", bundle), ("ladder", ladder), ("v3_report", v3_report)):
        for field, expected in required_status.items():
            observed = document.get(field)
            # v3 report spells selected negatives as not_* fields.
            if field not in document and field in {"packet_eligible", "probed", "training_authorized"}:
                inverse = {"packet_eligible": "not_packet_eligible", "probed": "not_k8_k32_probed", "training_authorized": "not_training_authorized"}[field]
                observed = not bool(document.get(inverse))
            if observed != expected:
                raise HistoricalSupplementalCompatibilityError(
                    f"historical {name} status mismatch: {field}={observed!r}"
                )
    if validation.get("accepted_count") != 16 or not validation.get("ok"):
        raise HistoricalSupplementalCompatibilityError("historical validation report does not bind 16 accepted task bytes")
    new_entries = [entry for entry in ladder.get("entries", []) if entry.get("source_role") == "new_redesign"]
    if ladder != ladder_evidence or len(new_entries) != 16:
        raise HistoricalSupplementalCompatibilityError("historical ladder artifacts differ or lack 16 new_redesign entries")
    level_counts = Counter(str(entry.get("level")) for entry in new_entries)
    if level_counts != {"L1": 8, "L2": 8}:
        raise HistoricalSupplementalCompatibilityError(f"historical ladder levels mismatch: {dict(level_counts)}")
    requests = {str(row["task_id"]): row for row in freeze["requests"]}
    ladder_by_id = {str(entry["task_id"]): entry for entry in new_entries}
    if len(v3_records) != 32 or Counter(str(row["value"]["task_id"]) for row in v3_records) != {
        str(row["value"]["task_id"]): 2 for row in tasks
    }:
        raise HistoricalSupplementalCompatibilityError("historical v3 record count/task membership does not bind 16x2 records")

    recovered: list[dict[str, Any]] = []
    for wrapped in sorted(tasks, key=lambda row: str(row["value"]["task_id"])):
        task = wrapped["value"]
        task_id = str(task.get("task_id") or "")
        metadata = task.get("metadata")
        manifest = manifests.get(task_id)
        request = requests.get(task_id)
        ladder_entry = ladder_by_id.get(task_id)
        if not isinstance(metadata, Mapping) or manifest is None or request is None or ladder_entry is None:
            raise HistoricalSupplementalCompatibilityError(f"supplemental task linkage missing: {task_id!r}")
        task_sha = str(wrapped["line_with_newline_sha256"])
        if task_sha != manifest["value"].get("task_sha256") or task_sha != ladder_entry.get("task_sha256"):
            raise HistoricalSupplementalCompatibilityError(f"supplemental task SHA mismatch: {task_id}")
        if task_id != request.get("task_id") or task.get("task_type") != request.get("recipe", {}).get("task_type"):
            raise HistoricalSupplementalCompatibilityError(f"supplemental task/request mismatch: {task_id}")
        if metadata.get("family_id") != request.get("metadata_family_id") or metadata.get("family_id") != ladder_entry.get("family_id"):
            raise HistoricalSupplementalCompatibilityError(f"supplemental family mismatch: {task_id}")
        if metadata.get("expected_terminal_action") != "FinishWithRefusal":
            raise HistoricalSupplementalCompatibilityError(f"supplemental non-FWR task: {task_id}")
        level = request.get("level")
        if level not in {"L1", "L2"} or level != ladder_entry.get("level"):
            raise HistoricalSupplementalCompatibilityError(f"supplemental level mismatch: {task_id}")
        missing_input = [field for field in HARD_TASK_INPUT_FIELDS if field not in task]
        if missing_input:
            raise HistoricalSupplementalCompatibilityError(f"supplemental task missing input fields: {missing_input}")
        row = {
            "schema_version": 1,
            "supplemental_tier": "HISTORICAL_PAID_PURCHASE_FWR_L1L2_INDEPENDENT",
            "status": CONDITIONAL_STATUS,
            "task_id": task_id,
            "family_id": metadata["family_id"],
            "task_type": task["task_type"],
            "expected_terminal_action": metadata["expected_terminal_action"],
            "structural_level": level,
            "empirical_difficulty_status": "NOT_MEASURED_NO_K8",
            "task_provenance": {
                "task_source": _reference(TASKS_PATH, wrapped),
                "historical_task_sha256": task_sha,
                "canonical_payload_json_sha256": _canonical_sha256(task),
                "canonical_task_input_schema": "canonical_hard_task_scenario_v1",
                "canonical_task_input_sha256": _canonical_sha256(
                    {field: task[field] for field in HARD_TASK_INPUT_FIELDS}
                ),
                "request_freeze": {
                    "path": _relative(FREEZE_PATH),
                    "file_sha256": _sha256_path(FREEZE_PATH),
                    "request_id": request["request_id"],
                    "request_level": level,
                },
                "generation_manifest": _reference(GENERATION_MANIFEST_PATH, manifest),
                "ladder_entry": {
                    "path": _relative(LADDER_PATH),
                    "file_sha256": _sha256_path(LADDER_PATH),
                    "entry_task_sha256": ladder_entry["task_sha256"],
                    "source_role": ladder_entry["source_role"],
                },
            },
            "historical_status": required_status,
            "reward_v3_k8_eligibility": {
                "status": UNKNOWN,
                "reason": "Historical CPU-only v3 matched-terminal records are not K8 outcomes and are not reused as eligibility.",
            },
        }
        row["supplemental_row_sha256"] = _canonical_sha256(row)
        recovered.append(row)
    return recovered, {
        "historical_hash_ledger": ledger,
        "request_freeze_sha256": frozen_digest,
        "bundle_validation": bundle,
        "validation": validation,
        "ladder": {
            "new_redesign_count": len(new_entries),
            "level_counts": dict(sorted(level_counts.items())),
            "status": ladder["status"],
            "empirical_difficulty_status": ladder["empirical_difficulty_status"],
        },
        "v3_record_status": {
            "record_count": len(v3_records),
            "status": v3_report["status"],
            "not_k8_k32_probed": v3_report["not_k8_k32_probed"],
            "owner_accepted": v3_report["owner_accepted"],
        },
    }


def _load_core_comparison_inputs() -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]], dict[str, str]]:
    core = _read_jsonl(CORE_INVENTORY_PATH)
    if len(core) != 960:
        raise HistoricalSupplementalCompatibilityError("canonical core payload inventory must have 960 rows")
    by_id = {str(row["value"]["stable_identity"]["task_id"]): row["value"] for row in core}
    if len(by_id) != 960:
        raise HistoricalSupplementalCompatibilityError("canonical core has duplicate task IDs")
    skeletons: dict[str, list[dict[str, Any]]] = {}
    for name, path, expected_count in (
        ("maximal_range_existing_only", RANGE_SKELETON_PATH, 140),
        ("maximal_exact_center_existing_only", CENTER_SKELETON_PATH, 112),
    ):
        rows = [wrapped["value"] for wrapped in _read_jsonl(path)]
        if len(rows) != expected_count:
            raise HistoricalSupplementalCompatibilityError(f"{name} count drift")
        selected_ids = {str(row["stable_identity"]["task_id"]) for row in rows}
        if not selected_ids <= set(by_id):
            raise HistoricalSupplementalCompatibilityError(f"{name} has task outside canonical core")
        skeletons[name] = [by_id[task_id] for task_id in selected_ids]
    return list(by_id.values()), skeletons, {
        "recovered_task_provenance_inventory.jsonl": _sha256_path(CORE_INVENTORY_PATH),
        "maximal_range_existing_only_skeleton.jsonl": _sha256_path(RANGE_SKELETON_PATH),
        "maximal_exact_center_existing_only_skeleton.jsonl": _sha256_path(CENTER_SKELETON_PATH),
    }


def _collision_counts(supplemental: Sequence[Mapping[str, Any]], target: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    sup_ids = {str(row["task_id"]) for row in supplemental}
    sup_families = {str(row["family_id"]) for row in supplemental}
    sup_full = {str(row["task_provenance"]["canonical_payload_json_sha256"]) for row in supplemental}
    sup_input = {str(row["task_provenance"]["canonical_task_input_sha256"]) for row in supplemental}
    target_ids = {str(row["stable_identity"]["task_id"]) for row in target}
    target_families = {str(row["family_id"]) for row in target}
    target_full = {str(row["payload_recovery"]["canonical_payload_json_sha256"]) for row in target}
    comparable = [
        row
        for row in target
        if row["payload_recovery"].get("canonicalization_schema") == "canonical_hard_task_scenario_v1"
    ]
    target_input = {str(row["payload_recovery"]["canonical_task_input_sha256"]) for row in comparable}
    return {
        "target_candidate_count": len(target),
        "task_id_collision_count": len(sup_ids & target_ids),
        "family_collision_count": len(sup_families & target_families),
        "canonical_full_payload_exact_collision_count": len(sup_full & target_full),
        "canonical_task_input_exact_collision_count": len(sup_input & target_input),
        "canonical_task_input_comparable_target_count": len(comparable),
        "canonical_task_input_cross_schema_unknown_target_count": len(target) - len(comparable),
        "cross_schema_status": (
            "UNKNOWN_FOR_STREAM1_SHAREGPT_VS_HARD_SCENARIO_NO_FUZZY_COMPARISON"
            if len(target) != len(comparable)
            else "NOT_APPLICABLE_ALL_TARGETS_USE_COMPARABLE_HARD_SCHEMA"
        ),
        "method": "EXACT_TASK_ID_FAMILY_AND_CANONICAL_SHA256_ONLY_NO_FUZZY_OR_PROVIDER",
    }


def _conditional_vectors() -> dict[str, Any]:
    conditional = {**CORE_AVAILABLE, "FinishWithRefusal": CORE_AVAILABLE["FinishWithRefusal"] + 16}
    # Saturate the scarce FWR count, then Escalate to its 30% range ceiling;
    # Finish is the residual. This matches the existing-only range skeleton's
    # deterministic action-count convention without selecting/admitting rows.
    range_total = conditional["FinishWithRefusal"] * 5
    range_vector = {
        "FinishWithRefusal": conditional["FinishWithRefusal"],
        "Escalate": math.floor(range_total * 0.30),
        "Finish": range_total - conditional["FinishWithRefusal"] - math.floor(range_total * 0.30),
    }
    center_total = conditional["FinishWithRefusal"] * 4
    center_vector = {
        "Finish": center_total // 2,
        "Escalate": center_total // 4,
        "FinishWithRefusal": center_total // 4,
    }
    if range_vector != {"Finish": 110, "Escalate": 66, "FinishWithRefusal": 44} or center_vector != {"Finish": 88, "Escalate": 44, "FinishWithRefusal": 44}:
        raise HistoricalSupplementalCompatibilityError("conditional arithmetic drift")
    retain_escalate = CORE_AVAILABLE["Escalate"]
    range_retain_total = math.ceil(retain_escalate / 0.30)
    range_retain_fwr = math.ceil(range_retain_total * 0.20)
    center_retain_total = retain_escalate * 4
    return {
        "core_only_available": CORE_AVAILABLE,
        "conditional_core_plus_16_available": conditional,
        "conditional_maximal_range_pre_k8_skeleton": {
            "total": range_total,
            "actions": range_vector,
            "shares": {action: range_vector[action] / range_total for action in ACTIONS},
        },
        "conditional_maximal_exact_center_pre_k8_skeleton": {
            "total": center_total,
            "actions": center_vector,
            "shares": {action: center_vector[action] / center_total for action in ACTIONS},
        },
        "retain_all_101_core_escalate": {
            "range_lower": {
                "total": range_retain_total,
                "actions": {
                    "Finish": range_retain_total - retain_escalate - range_retain_fwr,
                    "Escalate": retain_escalate,
                    "FinishWithRefusal": range_retain_fwr,
                },
                "core_only_minimum_new_fwr": range_retain_fwr - CORE_AVAILABLE["FinishWithRefusal"],
                "conditional_reuse_minimum_new_fwr": range_retain_fwr - conditional["FinishWithRefusal"],
            },
            "exact_center": {
                "total": center_retain_total,
                "actions": {"Finish": retain_escalate * 2, "Escalate": retain_escalate, "FinishWithRefusal": retain_escalate},
                "core_only_minimum_new_fwr": retain_escalate - CORE_AVAILABLE["FinishWithRefusal"],
                "conditional_reuse_minimum_new_fwr": retain_escalate - conditional["FinishWithRefusal"],
            },
        },
        "boundary": "CONDITIONAL_ARITHMETIC_ONLY_OWNER_ACCEPTANCE_REQUIRED_SUPPLEMENTAL_NOT_MERGED_INTO_CORE_960",
    }


def _owner_addendum(conditional: Mapping[str, Any]) -> dict[str, Any]:
    retain = conditional["retain_all_101_core_escalate"]
    return {
        "schema_version": 1,
        "document_type": "OWNER_DECISION_ADDENDUM_NOT_HANDOFF",
        "status": "CPU_ONLY_CONDITIONAL_SUPPLEMENTAL_REUSE_NO_AUTHORIZATION_GRANTED",
        "options": {
            "A_core_only": {
                "authorization": "NOT_REQUIRED_FOR_ARITHMETIC_ONLY",
                "maximal_range_pre_k8_skeleton": {"total": 140, "actions": {"Finish": 70, "Escalate": 42, "FinishWithRefusal": 28}},
                "maximal_exact_center_pre_k8_skeleton": {"total": 112, "actions": {"Finish": 56, "Escalate": 28, "FinishWithRefusal": 28}},
                "risk": "No explicit L1/L2 in core; all 960 Reward-v3 outcomes remain UNKNOWN.",
            },
            "B_core_plus_16_conditional_reuse": {
                "authorization": "OWNER_ACCEPTANCE_REQUIRED",
                "supplemental_count": 16,
                "conditional_maximal_range_pre_k8_skeleton": conditional["conditional_maximal_range_pre_k8_skeleton"],
                "conditional_maximal_exact_center_pre_k8_skeleton": conditional["conditional_maximal_exact_center_pre_k8_skeleton"],
                "risk": "Historical 16 remain candidate-only, not K8-probed, not admitted, and not training-authorized.",
            },
            "C_reuse_then_minimum_range_new_generation": {
                "authorization": "AUTHORIZATION_REQUIRED",
                "total": retain["range_lower"]["total"],
                "actions": retain["range_lower"]["actions"],
                "minimum_new_fwr_after_conditional_reuse": retain["range_lower"]["conditional_reuse_minimum_new_fwr"],
                "risk": "Math does not create K8 eligibility; any new data requires separate provider/design authorization.",
            },
            "D_reuse_then_exact_center_new_generation": {
                "authorization": "AUTHORIZATION_REQUIRED",
                "total": retain["exact_center"]["total"],
                "actions": retain["exact_center"]["actions"],
                "minimum_new_fwr_after_conditional_reuse": retain["exact_center"]["conditional_reuse_minimum_new_fwr"],
                "risk": "Math does not create K8 eligibility; any new data requires separate provider/design authorization.",
            },
        },
        "invariants": {
            "canonical_core_960_unchanged": True,
            "supplemental_is_independent_tier": True,
            "reward_v3_k8": "UNKNOWN_NOT_INFERRED_FROM_HISTORICAL_V3_RECORDS",
            "escalate_explicit_l1_l2_in_core": 0,
            "no_provider_k8_cuda_training_or_10_step_packet": True,
        },
    }


def build_historical_supplemental_compatibility() -> dict[str, Any]:
    """Authenticate the 16 historical rows and calculate conditional reuse only."""

    supplemental, historical = _load_historical_bundle()
    core, skeletons, core_hashes = _load_core_comparison_inputs()
    collisions = {"canonical_core_960": _collision_counts(supplemental, core)}
    collisions.update({name: _collision_counts(supplemental, rows) for name, rows in skeletons.items()})
    if any(
        report[key] != 0
        for report in collisions.values()
        for key in (
            "task_id_collision_count",
            "family_collision_count",
            "canonical_full_payload_exact_collision_count",
            "canonical_task_input_exact_collision_count",
        )
    ):
        raise HistoricalSupplementalCompatibilityError("exact supplemental/core collision found; conditional reuse blocked")
    conditional = _conditional_vectors()
    addendum = _owner_addendum(conditional)
    report = {
        "schema_version": 1,
        "status": "CPU_ONLY_HISTORICAL_SUPPLEMENTAL_COMPATIBILITY_PREFLIGHT_NO_REVIEW_REPLAY",
        "scope": "Existence/content/status/provenance authentication and exact compatibility only; historical conclusions are not re-judged.",
        "historical_supplemental_authenticity": historical,
        "supplemental_count": len(supplemental),
        "supplemental_action_level_counts": {
            "action": dict(Counter(row["expected_terminal_action"] for row in supplemental)),
            "structural_level": dict(Counter(row["structural_level"] for row in supplemental)),
        },
        "collision_checks": collisions,
        "conditional_reuse_arithmetic": conditional,
        "compatibility_boundary": {
            "canonical_core_960_modified": False,
            "supplemental_merged_into_core": False,
            "supplemental_status": CONDITIONAL_STATUS,
            "historical_v3_records_are_k8_eligibility": False,
            "improves": "FinishWithRefusal structural L1/L2 supplemental availability only if owner accepts the 16 independent rows",
            "does_not_improve": "Escalate explicit L1/L2 remains 0 in the canonical core",
        },
        "input_hashes": {
            **historical["historical_hash_ledger"],
            **core_hashes,
        },
        "authorization_boundary": {
            "cpu_only": True,
            "provider_calls": False,
            "data_generation": False,
            "k8_started": False,
            "probe_executed": False,
            "cuda": False,
            "training": False,
            "final_holdout_accessed": False,
            "final_eval_data_accessed": False,
            "third_review_started": False,
        },
    }
    return {"supplemental_inventory": supplemental, "report": report, "owner_addendum": addendum}


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> str:
    path.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows), encoding="utf-8")
    return _sha256_path(path)


def _write_json(path: Path, value: Any) -> str:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return _sha256_path(path)


def write_historical_supplemental_compatibility(output_dir: Path) -> dict[str, str]:
    """Write additive evidence only; never overwrite historical or core artifacts."""

    if output_dir.exists():
        raise HistoricalSupplementalCompatibilityError(f"refusing to overwrite evidence destination: {output_dir}")
    output_dir.mkdir(parents=True)
    data = build_historical_supplemental_compatibility()
    hashes = {
        "historical_supplemental_inventory.jsonl": _write_jsonl(
            output_dir / "historical_supplemental_inventory.jsonl", data["supplemental_inventory"]
        ),
        "historical_supplemental_compatibility_report.json": _write_json(
            output_dir / "historical_supplemental_compatibility_report.json", data["report"]
        ),
        "owner_decision_addendum.json": _write_json(output_dir / "owner_decision_addendum.json", data["owner_addendum"]),
    }
    hashes["manifest.json"] = _write_json(
        output_dir / "manifest.json",
        {
            "schema_version": 1,
            "status": "CPU_ONLY_HISTORICAL_SUPPLEMENTAL_COMPATIBILITY_PREFLIGHT_NO_REVIEW_REPLAY",
            "files": dict(sorted(hashes.items())),
            "write_policy": "new evidence only; canonical core and prior balance evidence untouched",
        },
    )
    return dict(sorted(hashes.items()))


def cli(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CPU-only historical supplemental compatibility preflight")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)
    print(json.dumps(write_historical_supplemental_compatibility(args.output_dir), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
