"""CPU-only recovery of existing core task payload provenance and zero cells.

This is an additive audit over the immutable 960-row core-reorganization
artifact.  It reads only explicitly named train/dev payload files, binds every
recovered payload by file and line hash, and never turns legacy probe evidence
into difficulty or Reward-v3 evidence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from functools import lru_cache
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from phase6.s4r2_final_eval_contract import (
    RECOVERY_C0_C15_TRAINING_ACTION_CENTER,
    RECOVERY_C0_C15_TRAINING_ACTION_SHARES,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CORE_EVIDENCE_DIR = REPO_ROOT / "phase6/artifacts/s4r2_sr5_core_reorganization_dev_evidence"
CORE_INVENTORY_PATH = CORE_EVIDENCE_DIR / "canonical_core_inventory.jsonl"
CORE_REPORT_PATH = CORE_EVIDENCE_DIR / "core_reorganization_report.json"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "phase6/artifacts/s4r2_sr5_core_payload_provenance_dev_evidence"

SOURCES = ("hard_train_v2", "historical_t2", "historical_t7_hard")
ACTIONS = tuple(RECOVERY_C0_C15_TRAINING_ACTION_SHARES)
UNKNOWN = "UNKNOWN"
STREAM1_TRAIN_DIR = REPO_ROOT / "phase3/datasets/stream1_v1.0/splits/train"
STREAM1_ALLOWED_PAYLOAD_FILES = frozenset(
    {
        "agent_sft_main.jsonl",
        "agent_sft_contrast_pairs.jsonl",
        "agent_sft_naturalized_pairs.jsonl",
        "agent_sft_adversarial.jsonl",
    }
)
HARD_PAYLOAD_PATHS = {
    "historical_t7_hard": REPO_ROOT / "phase6/data/hard_instances_v1/hard_tasks_v1.jsonl",
    "hard_train_v2": REPO_ROOT / "phase6/data/hard_train_v2/hard_tasks_v2.jsonl",
}
# This projection is intentionally source-schema based, not semantic: it
# retains the explicitly named scenario fields from CanonicalTask and excludes
# identity/route bookkeeping (task_id, split, metadata) and the separately
# recorded explicit difficulty field.
HARD_TASK_INPUT_FIELDS = (
    "ambiguity_profile",
    "compare_spec",
    "db_init_state",
    "domain",
    "forbidden_side_effects",
    "golden_final_state",
    "hidden_truth",
    "mandatory_disclosures",
    "opening_message",
    "persona",
    "policy_id",
    "policy_params",
    "policy_version",
    "reveal_policy",
    "sandbox_overrides",
    "task_type",
)


class CorePayloadProvenanceError(ValueError):
    """Raised when prior evidence or a recoverable source payload disagrees."""


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


@lru_cache(maxsize=32)
def _sha256_path(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _canonical_bytes(value: Any) -> bytes:
    """Canonical JSON: UTF-8, sorted object keys, compact separators, arrays retained."""

    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _canonical_sha256(value: Any) -> str:
    return _sha256_bytes(_canonical_bytes(value))


def _relative(path: Path) -> str:
    try:
        return path.relative_to(REPO_ROOT).as_posix()
    except ValueError as exc:
        raise CorePayloadProvenanceError(f"path outside repository: {path}") from exc


def _assert_non_final_path(path: Path) -> None:
    """Reject final/holdout paths before opening them."""

    if any("final" in part.lower() or "holdout" in part.lower() for part in path.parts):
        raise CorePayloadProvenanceError(f"final/holdout path is forbidden: {path}")


@lru_cache(maxsize=16)
def _read_jsonl(path: Path) -> tuple[dict[str, Any], ...]:
    """Read each fixed provenance input once per process; callers never mutate rows."""

    _assert_non_final_path(path)
    if not path.is_file():
        raise CorePayloadProvenanceError(f"required input missing: {path}")
    rows: list[dict[str, Any]] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise CorePayloadProvenanceError(f"invalid JSONL at {path}:{line_no}") from exc
        if not isinstance(value, dict):
            raise CorePayloadProvenanceError(f"non-object JSONL row at {path}:{line_no}")
        rows.append({"line": line_no, "line_sha256": _sha256_bytes(line.encode("utf-8")), "value": value})
    return tuple(rows)


def _reference(path: Path, wrapped: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "path": _relative(path),
        "file_sha256": _sha256_path(path),
        "line": int(wrapped["line"]),
        "line_sha256": str(wrapped["line_sha256"]),
    }


def _index(rows: Iterable[Mapping[str, Any]], *, field: str, label: str) -> dict[str, Mapping[str, Any]]:
    indexed: dict[str, Mapping[str, Any]] = {}
    for wrapped in rows:
        value = wrapped["value"]
        key = value.get(field) if isinstance(value, Mapping) else None
        if not isinstance(key, str) or not key:
            raise CorePayloadProvenanceError(f"{label}: missing {field}")
        if key in indexed:
            raise CorePayloadProvenanceError(f"{label}: duplicate {field}={key!r}")
        indexed[key] = wrapped
    return indexed


@lru_cache(maxsize=16)
def _index_jsonl(path: Path, field: str) -> dict[str, Mapping[str, Any]]:
    """Index a fixed input once; duplicate/missing keys fail before recovery continues."""

    return _index(_read_jsonl(path), field=field, label=str(path))


@lru_cache(maxsize=16)
def _line_index(path: Path) -> dict[int, Mapping[str, Any]]:
    return {int(row["line"]): row for row in _read_jsonl(path)}


def _load_core_inputs() -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    """Load and validate the prior immutable core evidence before any recovery."""

    wrapped_rows = _read_jsonl(CORE_INVENTORY_PATH)
    rows = [wrapped["value"] for wrapped in wrapped_rows]
    report_path = CORE_REPORT_PATH
    _assert_non_final_path(report_path)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if not isinstance(report, dict):
        raise CorePayloadProvenanceError("core report must be an object")
    if len(rows) != 960 or report.get("candidate_count") != 960:
        raise CorePayloadProvenanceError("prior core evidence does not bind exactly 960 candidates")
    source_counts = Counter(str(row.get("source")) for row in rows)
    if source_counts != {"hard_train_v2": 102, "historical_t2": 651, "historical_t7_hard": 207}:
        raise CorePayloadProvenanceError(f"unexpected prior source counts: {dict(source_counts)}")
    actions = Counter(str(row.get("expected_terminal_action")) for row in rows)
    if actions != {"Finish": 831, "Escalate": 101, "FinishWithRefusal": 28}:
        raise CorePayloadProvenanceError(f"unexpected prior terminal-action counts: {dict(actions)}")
    readiness = report.get("reward_v3_readiness")
    if not isinstance(readiness, Mapping) or readiness.get("unknown_candidate_count") != 960:
        raise CorePayloadProvenanceError("prior Reward-v3 UNKNOWN guard is missing")
    if report.get("stage1_120_task_panel", {}).get("status") != "PANEL_SCOPED_NO_GO_NOT_APPLIED_TO_960_CORE":
        raise CorePayloadProvenanceError("prior Stage-1 panel scope guard is missing")
    abf = report.get("gap_analysis", {}).get("abf_finish_direct_gradient_exposure", {})
    if abf.get("required_share") != 0.0 or abf.get("actual_admitted_share") != 0.0:
        raise CorePayloadProvenanceError("prior ABF direct-gradient zero-exposure guard is missing")
    return rows, report, {
        "canonical_core_inventory.jsonl": _sha256_path(CORE_INVENTORY_PATH),
        "core_reorganization_report.json": _sha256_path(CORE_REPORT_PATH),
    }


def _validated_loader_manifest_row(core_row: Mapping[str, Any]) -> Mapping[str, Any]:
    """Re-open the exact prior loader-input line and verify all bindings."""

    ref = core_row.get("provenance", {}).get("loader_input")
    if not isinstance(ref, Mapping):
        raise CorePayloadProvenanceError("core row lacks loader-input provenance")
    path_value = ref.get("path")
    line = ref.get("line")
    if not isinstance(path_value, str) or not isinstance(line, int) or line < 1:
        raise CorePayloadProvenanceError("core row has malformed loader-input reference")
    path = REPO_ROOT / path_value
    matched = _line_index(path).get(line)
    if matched is None or _sha256_path(path) != ref.get("file_sha256") or matched["line_sha256"] != ref.get("line_sha256"):
        raise CorePayloadProvenanceError(f"prior loader-input provenance no longer binds: {path}:{line}")
    value = matched["value"]
    stable = core_row.get("stable_identity", {})
    for field, expected in (
        ("task_id", stable.get("task_id")),
        ("task_type", core_row.get("task_type")),
        ("expected_terminal_action", core_row.get("expected_terminal_action")),
        ("family_id", core_row.get("family_id")),
    ):
        if value.get(field) != expected:
            raise CorePayloadProvenanceError(f"loader row/core mismatch field={field} task_id={expected!r}")
    return value


def _stream1_payload(core_row: Mapping[str, Any], manifest_row: Mapping[str, Any]) -> tuple[Mapping[str, Any], dict[str, Any], dict[str, Any]]:
    source_file = manifest_row.get("source_file")
    sample_id = manifest_row.get("sample_id")
    if not isinstance(source_file, str) or source_file not in STREAM1_ALLOWED_PAYLOAD_FILES:
        raise CorePayloadProvenanceError(f"historical_t2 has unsupported source_file={source_file!r}")
    if not isinstance(sample_id, str) or not sample_id:
        raise CorePayloadProvenanceError("historical_t2 manifest has no sample_id join key")
    path = STREAM1_TRAIN_DIR / source_file
    payload = _index_jsonl(path, "sample_id").get(sample_id)
    if payload is None:
        raise CorePayloadProvenanceError(f"historical_t2 payload not found sample_id={sample_id!r}")
    value = payload["value"]
    messages = value.get("messages")
    tools = value.get("tools")
    if not isinstance(messages, list) or not all(isinstance(item, Mapping) for item in messages):
        raise CorePayloadProvenanceError(f"stream1 payload has invalid messages sample_id={sample_id!r}")
    if not isinstance(tools, str):
        raise CorePayloadProvenanceError(f"stream1 payload has non-string tools sample_id={sample_id!r}")
    try:
        parsed_tools = json.loads(tools)
    except json.JSONDecodeError as exc:
        raise CorePayloadProvenanceError(f"stream1 payload has invalid tools JSON sample_id={sample_id!r}") from exc
    task_input = {
        "messages": messages,
        "tools": parsed_tools,
    }
    return value, _reference(path, payload), {
        "canonicalization_schema": "stream1_sharegpt_messages_tools_v1",
        "task_input": task_input,
        "field_availability": {"messages": "AVAILABLE", "tools": "AVAILABLE_JSON_STRING"},
        "join": {"manifest_field": "sample_id", "value": sample_id, "payload_field": "sample_id"},
    }


def _hard_payload(core_row: Mapping[str, Any]) -> tuple[Mapping[str, Any], dict[str, Any], dict[str, Any]]:
    source = str(core_row["source"])
    path = HARD_PAYLOAD_PATHS[source]
    task_id = str(core_row["stable_identity"]["task_id"])
    payload = _index_jsonl(path, "task_id").get(task_id)
    if payload is None:
        raise CorePayloadProvenanceError(f"{source} payload not found task_id={task_id!r}")
    value = payload["value"]
    metadata = value.get("metadata")
    if not isinstance(metadata, Mapping):
        raise CorePayloadProvenanceError(f"{source} payload has invalid metadata task_id={task_id!r}")
    for field, expected in (
        ("task_type", core_row["task_type"]),
        ("family_id", core_row["family_id"]),
        ("expected_terminal_action", core_row["expected_terminal_action"]),
    ):
        observed = value.get(field) if field == "task_type" else metadata.get(field)
        if observed != expected:
            raise CorePayloadProvenanceError(f"{source} payload/core mismatch field={field} task_id={task_id!r}")
    missing = [field for field in HARD_TASK_INPUT_FIELDS if field not in value]
    if missing:
        raise CorePayloadProvenanceError(f"{source} payload missing canonical task-input fields: {missing}")
    difficulty = value.get("difficulty")
    difficulty_info = (
        {
            "status": "EXPLICIT",
            "field_name": "difficulty",
            "value": difficulty,
        }
        if isinstance(difficulty, str) and difficulty
        else {"status": "UNKNOWN_NO_EXPLICIT_DIFFICULTY_OR_L1_L2_FIELD"}
    )
    return value, _reference(path, payload), {
        "canonicalization_schema": "canonical_hard_task_scenario_v1",
        "task_input": {field: value[field] for field in HARD_TASK_INPUT_FIELDS},
        "field_availability": {field: "AVAILABLE" for field in HARD_TASK_INPUT_FIELDS},
        "join": {"manifest_field": "task_id", "value": task_id, "payload_field": "task_id"},
        "difficulty": difficulty_info,
    }


def _difficulty_unknown() -> dict[str, Any]:
    return {"status": "UNKNOWN_NO_EXPLICIT_DIFFICULTY_OR_L1_L2_FIELD"}


def _recover_row(core_row: Mapping[str, Any], *, core_input_hashes: Mapping[str, str], line: int) -> dict[str, Any]:
    source = str(core_row.get("source"))
    if source not in SOURCES:
        raise CorePayloadProvenanceError(f"unexpected source={source!r}")
    manifest_row = _validated_loader_manifest_row(core_row)
    if source == "historical_t2":
        payload, payload_ref, recovered = _stream1_payload(core_row, manifest_row)
        difficulty = _difficulty_unknown()
    else:
        payload, payload_ref, recovered = _hard_payload(core_row)
        difficulty = recovered.pop("difficulty", _difficulty_unknown())
    payload_hash = _canonical_sha256(payload)
    task_input_hash = _canonical_sha256(recovered.pop("task_input"))
    row = {
        "schema_version": 1,
        "stable_identity": core_row["stable_identity"],
        "source": source,
        "task_type": core_row["task_type"],
        "expected_terminal_action": core_row["expected_terminal_action"],
        "family_id": core_row["family_id"],
        "prior_core_inventory": {
            "path": _relative(CORE_INVENTORY_PATH),
            "file_sha256": core_input_hashes["canonical_core_inventory.jsonl"],
            "line": line,
            "prior_inventory_row_sha256": core_row["inventory_row_sha256"],
        },
        "payload_recovery": {
            "status": "RECOVERED",
            "payload_source": payload_ref,
            "canonical_payload_json_sha256": payload_hash,
            "canonical_task_input_sha256": task_input_hash,
            **recovered,
        },
        "explicit_difficulty": difficulty,
        "reward_v3_eligibility": {
            "status": UNKNOWN,
            "reason": "Inherited fail-closed prior-core status; no Reward-v3 outcome was read or inferred.",
        },
    }
    row["recovered_inventory_row_sha256"] = _canonical_sha256(row)
    return row


def _groups(rows: Sequence[Mapping[str, Any]], key: str) -> dict[str, list[Mapping[str, Any]]]:
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        if key == "raw_line":
            value = row["payload_recovery"]["payload_source"]["line_sha256"]
        elif key == "canonical_json":
            value = row["payload_recovery"]["canonical_payload_json_sha256"]
        elif key == "task_input":
            payload = row["payload_recovery"]
            value = f"{payload['canonicalization_schema']}:{payload['canonical_task_input_sha256']}"
        elif key == "task_id":
            value = str(row["stable_identity"]["task_id"])
        else:
            raise CorePayloadProvenanceError(f"unknown grouping key={key}")
        grouped[value].append(row)
    return {value: members for value, members in grouped.items() if len(members) > 1}


def _annotate_duplicates(rows: list[dict[str, Any]]) -> dict[str, Any]:
    raw_groups = _groups(rows, "raw_line")
    canonical_groups = _groups(rows, "canonical_json")
    input_groups = _groups(rows, "task_input")
    task_id_groups = _groups(rows, "task_id")
    cross_source_input = {
        key: members
        for key, members in input_groups.items()
        if len({str(member["source"]) for member in members}) > 1
    }
    cross_source_task_id = {
        key: members
        for key, members in task_id_groups.items()
        if len({str(member["source"]) for member in members}) > 1
    }
    comparable_sources = {"hard_train_v2", "historical_t7_hard"}
    for row in rows:
        raw = row["payload_recovery"]["payload_source"]["line_sha256"]
        canonical = row["payload_recovery"]["canonical_payload_json_sha256"]
        payload = row["payload_recovery"]
        input_key = f"{payload['canonicalization_schema']}:{payload['canonical_task_input_sha256']}"
        task_id = row["stable_identity"]["task_id"]
        source = row["source"]
        row["deduplication"] = {
            "raw_line_duplicate_group": f"raw:{raw}" if raw in raw_groups else UNKNOWN,
            "canonical_json_duplicate_group": (
                f"canonical_json:{canonical}" if canonical in canonical_groups else UNKNOWN
            ),
            "canonical_task_input_duplicate_group": (
                f"task_input:{input_key}" if input_key in input_groups else UNKNOWN
            ),
            "task_id_collision_group": f"task_id:{task_id}" if task_id in task_id_groups else UNKNOWN,
            "cross_source_task_id_overlap_group": (
                f"task_id:{task_id}" if task_id in cross_source_task_id else UNKNOWN
            ),
            "cross_source_task_input_overlap_group": (
                f"task_input:{input_key}" if input_key in cross_source_input else UNKNOWN
            ),
            "cross_source_task_input_status": (
                "UNKNOWN_NO_COMPATIBLE_CROSS_SOURCE_TASK_INPUT_SCHEMA"
                if source == "historical_t2"
                else "NO_OBSERVED_COMPARABLE_CROSS_SOURCE_TASK_INPUT_OVERLAP"
            ),
            "disposition": "RETAIN_AS_AUDITABLE_RAW_CANDIDATE_NO_SILENT_DEDUPLICATION",
        }
        row["recovered_inventory_row_sha256"] = _canonical_sha256(
            {name: value for name, value in row.items() if name != "recovered_inventory_row_sha256"}
        )

    def summary(groups: Mapping[str, Sequence[Mapping[str, Any]]], definition: str) -> dict[str, Any]:
        return {
            "group_count": len(groups),
            "candidate_count_in_groups": sum(len(group) for group in groups.values()),
            "definition": definition,
        }

    return {
        "raw_line_duplicate": summary(raw_groups, "same recovered payload source line SHA-256"),
        "canonical_json_duplicate": summary(
            canonical_groups, "same parsed payload serialized as canonical JSON"
        ),
        "canonical_task_input_duplicate": summary(
            input_groups, "same schema-tagged canonical task-input JSON SHA-256"
        ),
        "task_id_collision": summary(task_id_groups, "same task_id independent of source"),
        "cross_source_overlap": {
            "task_id": summary(cross_source_task_id, "same task_id across sources"),
            "canonical_task_input": summary(
                cross_source_input,
                "same comparable schema-tagged canonical task-input SHA-256 across sources",
            ),
            "unknown_schema_pair": ["historical_t2 x hard_train_v2", "historical_t2 x historical_t7_hard"],
            "unknown_reason": (
                "Stream1 ShareGPT messages/tools and canonical hard-task scenario schemas are not "
                "semantically normalized or fuzzily compared."
            ),
        },
        "disposition": "NO_CANDIDATE_DELETED_MERGED_OR_RELABELED",
    }


def _difficulty_value(row: Mapping[str, Any]) -> str:
    difficulty = row["explicit_difficulty"]
    return str(difficulty["value"]) if difficulty.get("status") == "EXPLICIT" else UNKNOWN


def _dense_matrix(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    task_types = sorted({str(row["task_type"]) for row in rows})
    difficulties = sorted({_difficulty_value(row) for row in rows})
    counts = Counter(
        (str(row["source"]), str(row["task_type"]), str(row["expected_terminal_action"]), _difficulty_value(row))
        for row in rows
    )
    return [
        {
            "source": source,
            "task_type": task_type,
            "expected_terminal_action": action,
            "explicit_difficulty_or_unknown": difficulty,
            "candidate_count": counts[(source, task_type, action, difficulty)],
            "zero_status": (
                "ZERO_STRUCTURAL_CELL" if counts[(source, task_type, action, difficulty)] == 0 else "OBSERVED"
            ),
            "zero_interpretation": "STRUCTURAL_ABSENCE_ONLY_NO_FAMILY_QUOTA_OR_ADMISSION_DECISION",
        }
        for source in SOURCES
        for task_type in task_types
        for action in ACTIONS
        for difficulty in difficulties
    ]


def _family_matrices(rows: Sequence[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    family_counts = Counter(
        (str(row["source"]), str(row["task_type"]), _difficulty_value(row), str(row["family_id"]))
        for row in rows
    )
    action_counts = Counter(
        (
            str(row["source"]),
            str(row["task_type"]),
            _difficulty_value(row),
            str(row["family_id"]),
            str(row["expected_terminal_action"]),
        )
        for row in rows
    )
    observed = [
        {
            "source": source,
            "task_type": task_type,
            "explicit_difficulty_or_unknown": difficulty,
            "family_id": family_id,
            "candidate_count": count,
        }
        for (source, task_type, difficulty, family_id), count in sorted(family_counts.items())
    ]
    zero_matrix = [
        {
            "source": source,
            "task_type": task_type,
            "explicit_difficulty_or_unknown": difficulty,
            "family_id": family_id,
            "expected_terminal_action": action,
            "candidate_count": action_counts[(source, task_type, difficulty, family_id, action)],
            "zero_status": (
                "ZERO_STRUCTURAL_CELL"
                if action_counts[(source, task_type, difficulty, family_id, action)] == 0
                else "OBSERVED"
            ),
            "zero_interpretation": "STRUCTURAL_ABSENCE_ONLY_NO_FAMILY_QUOTA_OR_ADMISSION_DECISION",
        }
        for source, task_type, difficulty, family_id in sorted(family_counts)
        for action in ACTIONS
    ]
    return observed, zero_matrix


def _global_action_reference(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    counts = Counter(str(row["expected_terminal_action"]) for row in rows)
    return {
        action: {
            "candidate_count": counts[action],
            "candidate_share": counts[action] / total,
            "contract_range": {
                "low": RECOVERY_C0_C15_TRAINING_ACTION_SHARES[action][0],
                "high": RECOVERY_C0_C15_TRAINING_ACTION_SHARES[action][1],
            },
            "contract_center": RECOVERY_C0_C15_TRAINING_ACTION_CENTER[action],
            "lower_share_shortfall_count_at_960_reference": max(
                0.0, RECOVERY_C0_C15_TRAINING_ACTION_SHARES[action][0] * total - counts[action]
            ),
            "center_count_delta_at_960_reference": counts[action]
            - RECOVERY_C0_C15_TRAINING_ACTION_CENTER[action] * total,
        }
        for action in ACTIONS
    }


def build_payload_provenance_recovery() -> dict[str, Any]:
    """Recover only existing non-final train/dev payloads for the fixed 960 core rows."""

    core_rows, prior_report, core_hashes = _load_core_inputs()
    rows = [
        _recover_row(core_row, core_input_hashes=core_hashes, line=line)
        for line, core_row in enumerate(core_rows, 1)
    ]
    if len(rows) != 960:
        raise CorePayloadProvenanceError(f"expected 960 recovered rows, found {len(rows)}")
    duplicates = _annotate_duplicates(rows)
    dense = _dense_matrix(rows)
    observed_families, family_zero = _family_matrices(rows)
    source_recovery: dict[str, Any] = {}
    for source in SOURCES:
        source_rows = [row for row in rows if row["source"] == source]
        paths = Counter(row["payload_recovery"]["payload_source"]["path"] for row in source_rows)
        source_recovery[source] = {
            "candidate_count": len(source_rows),
            "found_count": sum(row["payload_recovery"]["status"] == "RECOVERED" for row in source_rows),
            "not_found_count": sum(row["payload_recovery"]["status"] != "RECOVERED" for row in source_rows),
            "payload_paths": [
                {
                    "path": path,
                    "file_sha256": next(
                        row["payload_recovery"]["payload_source"]["file_sha256"]
                        for row in source_rows
                        if row["payload_recovery"]["payload_source"]["path"] == path
                    ),
                    "recovered_candidate_count": count,
                }
                for path, count in sorted(paths.items())
            ],
        }
    difficulty_counts = Counter(
        "EXPLICIT" if row["explicit_difficulty"]["status"] == "EXPLICIT" else "UNKNOWN" for row in rows
    )
    explicit_values = Counter(
        str(row["explicit_difficulty"]["value"])
        for row in rows
        if row["explicit_difficulty"]["status"] == "EXPLICIT"
    )
    l1_l2 = sum(
        1
        for row in rows
        if row["explicit_difficulty"].get("field_name") in {"L1", "L2", "l1", "l2"}
    )
    family_zero_by_action = Counter(
        row["expected_terminal_action"]
        for row in family_zero
        if row["zero_status"] == "ZERO_STRUCTURAL_CELL"
    )
    dense_zero_by_action = Counter(
        row["expected_terminal_action"]
        for row in dense
        if row["zero_status"] == "ZERO_STRUCTURAL_CELL"
    )
    return {
        "inventory_rows": rows,
        "dense_matrix": dense,
        "observed_family_counts": observed_families,
        "family_action_zero_matrix": family_zero,
        "report": {
            "schema_version": 1,
            "status": "CPU_ONLY_PAYLOAD_PROVENANCE_RECOVERY_NO_K8_NO_TRAINING",
            "scope": "Existing non-final/non-holdout train payloads only for the immutable 960-row canonical core.",
            "candidate_count": len(rows),
            "prior_core_evidence": {
                "paths_and_hashes": core_hashes,
                "prior_status": prior_report["status"],
            },
            "payload_recovery": source_recovery,
            "canonicalization": {
                "canonical_json": "UTF-8 JSON; object keys sorted; compact separators; array order retained.",
                "stream1_sharegpt_messages_tools_v1": (
                    "Exact task-input projection is {messages, parsed tools JSON}; sample_id is a join key only."
                ),
                "canonical_hard_task_scenario_v1": {
                    "fields": list(HARD_TASK_INPUT_FIELDS),
                    "excludes": ["task_id", "split", "metadata", "difficulty"],
                    "reason": "Identity/route bookkeeping and separately recovered difficulty are not part of this exact scenario projection.",
                },
                "fail_closed": "Missing join, duplicate join key, invalid source field, or source/core mismatch raises without writing evidence.",
            },
            "difficulty_recovery": {
                "explicit_candidate_count": difficulty_counts["EXPLICIT"],
                "unknown_candidate_count": difficulty_counts["UNKNOWN"],
                "explicit_field_value_counts": dict(sorted(explicit_values.items())),
                "explicit_l1_l2_candidate_count": l1_l2,
                "escalate_fwr_explicit_l1_l2_available": 0,
                "escalate_fwr_evidence_gap": (
                    "No recovered row exposes an explicit L1/L2 field; explicit difficulty='hard' is retained as-is and is not mapped to L1/L2."
                ),
            },
            "deduplication": duplicates,
            "structural_zero_cells": {
                "dense_matrix_cell_count": len(dense),
                "dense_zero_cell_count": sum(row["zero_status"] == "ZERO_STRUCTURAL_CELL" for row in dense),
                "dense_zero_cell_count_by_action": dict(sorted(dense_zero_by_action.items())),
                "family_action_cell_count": len(family_zero),
                "family_action_zero_cell_count": sum(
                    row["zero_status"] == "ZERO_STRUCTURAL_CELL" for row in family_zero
                ),
                "family_action_zero_cell_count_by_action": dict(sorted(family_zero_by_action.items())),
                "largest_structural_zero_action": max(ACTIONS, key=lambda action: family_zero_by_action[action]),
                "zero_interpretation": "Zero is observed structural absence only; it creates no family quota, admission, relabeling, or generation instruction.",
            },
            "global_action_reference_arithmetic": _global_action_reference(rows),
            "finish_boundary": {
                "raw_finish_candidate_count": 831,
                "status": "RAW_AUDIT_POOL_ONLY_NO_ADMISSION_DECISION",
            },
            "inherited_guards": {
                "abf_account_balance_query_finish_direct_gradient_required_share": 0.00,
                "reward_v3": "UNKNOWN_960_FAIL_CLOSED",
                "stage1_120_task_panel": "PANEL_SCOPED_NO_GO_NOT_APPLIED_TO_960_CORE",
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
            },
        },
    }


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> str:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    return _sha256_path(path)


def _write_json(path: Path, value: Any) -> str:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return _sha256_path(path)


def write_payload_provenance_recovery(output_dir: Path) -> dict[str, str]:
    """Write only a new evidence directory and refuse to overwrite any existing evidence."""

    if output_dir.exists():
        raise CorePayloadProvenanceError(f"refusing to overwrite evidence destination: {output_dir}")
    output_dir.mkdir(parents=True)
    data = build_payload_provenance_recovery()
    hashes = {
        "recovered_task_provenance_inventory.jsonl": _write_jsonl(
            output_dir / "recovered_task_provenance_inventory.jsonl", data["inventory_rows"]
        ),
        "dense_source_task_action_difficulty_matrix.jsonl": _write_jsonl(
            output_dir / "dense_source_task_action_difficulty_matrix.jsonl", data["dense_matrix"]
        ),
        "observed_family_counts.jsonl": _write_jsonl(
            output_dir / "observed_family_counts.jsonl", data["observed_family_counts"]
        ),
        "family_action_zero_matrix.jsonl": _write_jsonl(
            output_dir / "family_action_zero_matrix.jsonl", data["family_action_zero_matrix"]
        ),
        "provenance_recovery_report.json": _write_json(output_dir / "provenance_recovery_report.json", data["report"]),
    }
    hashes["manifest.json"] = _write_json(
        output_dir / "manifest.json",
        {
            "schema_version": 1,
            "status": "CPU_ONLY_PAYLOAD_PROVENANCE_RECOVERY_NO_K8_NO_TRAINING",
            "candidate_count": len(data["inventory_rows"]),
            "files": dict(sorted(hashes.items())),
            "write_policy": "new evidence only; no prior evidence overwritten",
        },
    )
    return dict(sorted(hashes.items()))


def cli(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Recover CPU-only core task payload provenance and zero-cell matrices")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)
    print(json.dumps(write_payload_provenance_recovery(args.output_dir), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
