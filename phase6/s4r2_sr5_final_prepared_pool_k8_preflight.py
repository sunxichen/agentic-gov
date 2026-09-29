"""CPU-only final prepared-pool integration and Reward-v3 K=8 execution preflight.

This module deliberately prepares no rollout corpus, initializes no CUDA/backend,
and makes no provider call.  It keeps the canonical 960, accepted historical 16,
and accepted live 50 as separately provenance-bound tiers while creating a
hash-bound 390-row PRE-K8 candidate skeleton and its 3,120-episode schedule.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from agentic_gov.reward.config import frozen_v2_bundle_sha256
from agentic_gov.reward.schemas import RewardConfig
from agentic_gov.reward.v3_config_binding import V3_REWARD_FORMULA_VERSION, build_v3_config_binding
from phase6.s4r2_final_eval_contract import abf_finish_cell
from phase6.s4r2_sr5_mixed_rare_action_live import (
    DEFAULT_DATA_DIR as LIVE_DATA_DIR,
    DEFAULT_EVIDENCE_DIR as LIVE_EVIDENCE_DIR,
    validate_persisted_run,
)
from phase6.s4r2_sr5_supplemental_acceptance_preflight import (
    CORE_INVENTORY_PATH,
    CORE_TIER,
    PRE_K8_STATUS,
    SUPPLEMENTAL_INVENTORY_PATH,
    SUPPLEMENTAL_TIER,
    UNKNOWN,
    _canonical,
    _file_sha,
    _load_authenticated_inputs,
    _select_action_rows,
    _sha,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = REPO_ROOT / "phase6/data/sr5_final_prepared_pool_k8_preflight"
DEFAULT_EVIDENCE_DIR = REPO_ROOT / "phase6/artifacts/s4r2_sr5_final_prepared_pool_k8_preflight_evidence"
LIVE_SUMMARY_PATH = LIVE_EVIDENCE_DIR / "generation_summary.json"
LIVE_HASHES_PATH = LIVE_EVIDENCE_DIR / "hashes.json"
LIVE_FREEZE_PATH = LIVE_DATA_DIR / "request_freeze.json"
LIVE_RECORDS_DIR = LIVE_DATA_DIR / "request_records"
LIVE_TASKS_DIR = LIVE_DATA_DIR / "tasks"

LIVE_TIER = "AUTHORIZED_GENERATED_SUPPLEMENTAL_PRE_K8_CANDIDATE_50_INDEPENDENT"
POOL_STATUS = "PRE_K8_PENDING_NOT_ADMISSION_OR_GRADIENT_ELIGIBILITY"
SKELETON_STATUS = "PRE_K8_PENDING_BALANCED_CANDIDATE_SKELETON_NOT_ADMISSION_OR_GRADIENT_ELIGIBILITY"
FREEZE_STATUS = "FROZEN_CPU_ONLY_REWARD_V3_K8_EXECUTION_BLOCKED_PRE_EXECUTION"
K = 8
POOL_TOTAL = 1026
SKELETON_VECTOR = {"Finish": 195, "Escalate": 117, "FinishWithRefusal": 78}
SKELETON_TOTAL = sum(SKELETON_VECTOR.values())
EPISODE_TOTAL = SKELETON_TOTAL * K
REWARD_BINDING_ID = "sr5-final-prepared-pool-k8-v3-r1"


class FinalPreparedPoolK8PreflightError(RuntimeError):
    """An immutable input, exact identity, or K8 contract is unsafe."""


def _read_canonical_json(path: Path) -> dict[str, Any]:
    try:
        payload = path.read_bytes()
        value = json.loads(payload)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise FinalPreparedPoolK8PreflightError(f"invalid JSON input: {path}") from exc
    if not isinstance(value, dict) or _canonical(value) != payload:
        raise FinalPreparedPoolK8PreflightError(f"canonical JSON object required: {path}")
    return value


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    try:
        payload = path.read_bytes()
    except OSError as exc:
        raise FinalPreparedPoolK8PreflightError(f"missing JSONL input: {path}") from exc
    if not payload.endswith(b"\n"):
        raise FinalPreparedPoolK8PreflightError(f"newline-terminated JSONL required: {path}")
    rows: list[dict[str, Any]] = []
    for number, line in enumerate(payload.splitlines(keepends=True), 1):
        try:
            row = json.loads(line)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise FinalPreparedPoolK8PreflightError(f"invalid JSONL at {path}:{number}") from exc
        if not isinstance(row, dict) or _canonical(row) != line:
            raise FinalPreparedPoolK8PreflightError(f"noncanonical JSONL at {path}:{number}")
        rows.append(row)
    return rows


def _no_success_count(value: Any) -> bool:
    if isinstance(value, Mapping):
        return "success_count" not in value and all(_no_success_count(item) for item in value.values())
    if isinstance(value, list):
        return all(_no_success_count(item) for item in value)
    return True


def _is_abf_finish(row: Mapping[str, Any]) -> bool:
    return (str(row["task_type"]), str(row["expected_terminal_action"])) == abf_finish_cell()


def _live_input_identity() -> dict[str, str]:
    summary = validate_persisted_run(LIVE_DATA_DIR, LIVE_EVIDENCE_DIR)
    if (
        summary.get("status") != "GENERATED_CANDIDATE_PRE_K8_NOT_ADMITTED"
        or summary.get("accepted_count") != 50
        or summary.get("rejected_count") != 0
        or summary.get("actual_provider_attempt_count") != 50
        or summary.get("freeze_sha256") != "54ff32c54157f374db5c6bff8997712dba8fc7b625739cc2378f51d6853d8205"
    ):
        raise FinalPreparedPoolK8PreflightError("accepted live 50 validation facts drifted")
    required = (LIVE_SUMMARY_PATH, LIVE_HASHES_PATH, LIVE_FREEZE_PATH)
    return {path.relative_to(REPO_ROOT).as_posix(): _file_sha(path) for path in required}


def _core_prepared(row: Mapping[str, Any]) -> dict[str, Any]:
    recovered = row.get("payload_recovery")
    identity = row.get("stable_identity")
    if not isinstance(recovered, Mapping) or not isinstance(identity, Mapping):
        raise FinalPreparedPoolK8PreflightError("core payload/identity provenance is malformed")
    schema = recovered.get("canonicalization_schema")
    payload_hash = recovered.get("canonical_payload_json_sha256")
    input_hash = recovered.get("canonical_task_input_sha256")
    source = recovered.get("payload_source")
    if (
        not isinstance(schema, str)
        or schema not in {"canonical_hard_task_scenario_v1", "stream1_sharegpt_messages_tools_v1"}
        or not isinstance(payload_hash, str)
        or not isinstance(input_hash, str)
        or not isinstance(source, Mapping)
    ):
        raise FinalPreparedPoolK8PreflightError("core canonical-payload identity is unavailable")
    result = {
        "schema_version": 1,
        "prepared_candidate_id": str(identity["canonical_candidate_id"]),
        "prepared_tier": CORE_TIER,
        "tier_source": "canonical_core_payload_provenance",
        "status": POOL_STATUS,
        "task_id": str(identity["task_id"]),
        "source": str(row["source"]),
        "task_type": str(row["task_type"]),
        "expected_terminal_action": str(row["expected_terminal_action"]),
        "family_id": str(row["family_id"]),
        "structural_level": "UNKNOWN_NO_EXPLICIT_L1_L2_IN_CORE",
        "reward_v3_k8_eligibility": UNKNOWN,
        "empirical_learnability": "NOT_MEASURED_NO_K8",
        "native_provenance_row_sha256": str(row["recovered_inventory_row_sha256"]),
        "full_payload_identity": {"schema": schema, "sha256": payload_hash, "comparability": "EXACT_WITH_SAME_SCHEMA_ONLY"},
        "canonical_task_input_identity": {"schema": schema, "sha256": input_hash, "comparability": "EXACT_WITH_SAME_SCHEMA_ONLY"},
        "canonical_task_reference": {
            "path": str(source.get("path")), "line": source.get("line"), "line_sha256": source.get("line_sha256"),
            "file_sha256": source.get("file_sha256"), "availability": "REFERENCED_NOT_COPIED",
        },
        "tier_boundary": "CANONICAL_CORE_960_UNCHANGED_NOT_MERGED",
    }
    result["prepared_row_sha256"] = _sha(_canonical(result))
    return result


def _historical_prepared(row: Mapping[str, Any]) -> dict[str, Any]:
    provenance = row.get("task_provenance")
    if not isinstance(provenance, Mapping):
        raise FinalPreparedPoolK8PreflightError("historical supplemental provenance is malformed")
    schema, payload_hash, input_hash = (
        provenance.get("canonical_task_input_schema"),
        provenance.get("canonical_payload_json_sha256"),
        provenance.get("canonical_task_input_sha256"),
    )
    source = provenance.get("task_source")
    if (
        schema != "canonical_hard_task_scenario_v1"
        or not isinstance(payload_hash, str)
        or not isinstance(input_hash, str)
        or not isinstance(source, Mapping)
    ):
        raise FinalPreparedPoolK8PreflightError("historical supplemental canonical identity is unavailable")
    result = {
        "schema_version": 1,
        "prepared_candidate_id": f"historical-supplemental:{row['task_id']}",
        "prepared_tier": SUPPLEMENTAL_TIER,
        "tier_source": "owner_accepted_historical_paid_purchase_fwr",
        "status": POOL_STATUS,
        "task_id": str(row["task_id"]),
        "source": "historical_paid_purchase_fwr",
        "task_type": str(row["task_type"]),
        "expected_terminal_action": str(row["expected_terminal_action"]),
        "family_id": str(row["family_id"]),
        "structural_level": str(row["structural_level"]),
        "reward_v3_k8_eligibility": UNKNOWN,
        "empirical_learnability": "NOT_MEASURED_NO_K8",
        "native_provenance_row_sha256": str(row["supplemental_row_sha256"]),
        "full_payload_identity": {"schema": schema, "sha256": payload_hash, "comparability": "EXACT_WITH_SAME_SCHEMA_ONLY"},
        "canonical_task_input_identity": {"schema": schema, "sha256": input_hash, "comparability": "EXACT_WITH_SAME_SCHEMA_ONLY"},
        "canonical_task_reference": {
            "path": str(source.get("path")), "line": source.get("line"), "line_sha256": source.get("line_sha256"),
            "file_sha256": source.get("file_sha256"), "availability": "REFERENCED_NOT_COPIED",
        },
        "tier_boundary": "ACCEPTED_HISTORICAL_SUPPLEMENTAL_INDEPENDENT_NOT_MERGED_INTO_CORE",
    }
    result["prepared_row_sha256"] = _sha(_canonical(result))
    return result


def _live_prepared() -> list[dict[str, Any]]:
    records = _read_jsonl_records()
    result: list[dict[str, Any]] = []
    for record in records:
        if record.get("state") != "ACCEPTED" or record.get("candidate_status") != "GENERATED_CANDIDATE_PRE_K8_NOT_ADMITTED":
            raise FinalPreparedPoolK8PreflightError("live record is not an accepted PRE-K8 candidate")
        task_id = record.get("task_id")
        task_path = record.get("task_path")
        if not isinstance(task_id, str) or not isinstance(task_path, str):
            raise FinalPreparedPoolK8PreflightError("live record lacks task identity/path")
        payload = (LIVE_DATA_DIR / task_path).read_bytes()
        if _sha(payload) != record.get("task_sha256"):
            raise FinalPreparedPoolK8PreflightError("live task payload hash no longer binds accepted record")
        task = json.loads(payload)
        metadata = task.get("metadata") if isinstance(task, Mapping) else None
        if not isinstance(metadata, Mapping) or metadata.get("family_id") != record.get("metadata_family_id"):
            raise FinalPreparedPoolK8PreflightError("live task family does not bind record")
        result_row = {
            "schema_version": 1,
            "prepared_candidate_id": f"live-supplemental:{task_id}",
            "prepared_tier": LIVE_TIER,
            "tier_source": "authorized_deepseek_v4_flash_live_generation_50_of_50_accepted",
            "status": POOL_STATUS,
            "task_id": task_id,
            "source": "authorized_live_supplemental_generation",
            "task_type": str(record["task_type"]),
            "expected_terminal_action": str(record["expected_terminal_action"]),
            "family_id": str(record["metadata_family_id"]),
            "structural_level": str(record["structural_level"]),
            "reward_v3_k8_eligibility": UNKNOWN,
            "empirical_learnability": "NOT_MEASURED_NO_K8",
            "native_provenance_row_sha256": str(record["record_sha256"]),
            "full_payload_identity": {
                "schema": "canonical_task_pydantic_json_v1", "sha256": str(record["task_sha256"]),
                "comparability": "EXACT_WITH_SAME_SCHEMA_ONLY",
            },
            "canonical_task_input_identity": {
                "schema": "UNKNOWN_NOT_COMPARABLE_WITH_CANONICAL_HARD_TASK_SCENARIO_V1", "sha256": UNKNOWN,
                "comparability": "UNKNOWN_CROSS_SCHEMA_NOT_FUZZY_COMPARED",
            },
            "canonical_task_reference": {
                "path": (LIVE_DATA_DIR / task_path).relative_to(REPO_ROOT).as_posix(), "line": None,
                "line_sha256": str(record["task_sha256"]), "file_sha256": str(record["task_sha256"]),
                "availability": "PERSISTED_ACCEPTED_LIVE_PAYLOAD",
            },
            "tier_boundary": "AUTHORIZED_GENERATED_CANDIDATE_INDEPENDENT_NOT_ADMITTED",
        }
        result_row["prepared_row_sha256"] = _sha(_canonical(result_row))
        result.append(result_row)
    return sorted(result, key=lambda item: str(item["prepared_candidate_id"]))


def _read_jsonl_records() -> list[dict[str, Any]]:
    paths = sorted(LIVE_RECORDS_DIR.glob("*.json"))
    if len(paths) != 50:
        raise FinalPreparedPoolK8PreflightError("live run must retain exactly 50 request records")
    return [_read_canonical_json(path) for path in paths]


def _deduplicate(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Only identical values in the same declared schema are comparable; no fuzzy dedup."""
    checks = {
        "task_id": [("all_exact_string", str(row["task_id"]), row) for row in rows],
        "family_id": [("all_exact_string", str(row["family_id"]), row) for row in rows],
        "full_payload": [
            (str(row["full_payload_identity"]["schema"]), str(row["full_payload_identity"]["sha256"]), row)
            for row in rows
        ],
        "canonical_task_input": [
            (str(row["canonical_task_input_identity"]["schema"]), str(row["canonical_task_input_identity"]["sha256"]), row)
            for row in rows if row["canonical_task_input_identity"]["sha256"] != UNKNOWN
        ],
    }
    report: dict[str, Any] = {}
    for name, values in checks.items():
        groups: dict[tuple[str, str], list[str]] = defaultdict(list)
        for schema, value, row in values:
            groups[(schema, value)].append(str(row["prepared_candidate_id"]))
        repeated = []
        cross_tier = []
        for (schema, value), ids in sorted(groups.items()):
            if len(ids) < 2:
                continue
            tiers = sorted({str(next(row["prepared_tier"] for row in rows if row["prepared_candidate_id"] == candidate_id)) for candidate_id in ids})
            group = {"schema": schema, "value": value, "prepared_candidate_ids": sorted(ids), "prepared_tiers": tiers}
            repeated.append(group)
            if len(tiers) > 1:
                cross_tier.append(group)
        if cross_tier:
            raise FinalPreparedPoolK8PreflightError(f"cross-tier exact {name} collision; no row may be silently deleted")
        report[name] = {
            "exact_comparison_only": True,
            "comparable_schema_groups": {schema: sum(1 for key in groups if key[0] == schema) for schema in sorted({key[0] for key in groups})},
            "cross_tier_collision_count": 0,
            "cross_tier_collision_groups": [],
            "intra_tier_exact_reuse_count": len(repeated),
            "intra_tier_exact_reuse_groups": repeated,
            "intra_tier_disposition": "RETAINED_NO_SILENT_DEDUPLICATION",
        }
    report["cross_schema_not_compared"] = {
        "policy": "UNKNOWN_NOT_FUZZY_COMPARED",
        "full_payload_schema_pairs": [
            "canonical_hard_task_scenario_v1 vs stream1_sharegpt_messages_tools_v1",
            "canonical_hard_task_scenario_v1 vs canonical_task_pydantic_json_v1",
            "stream1_sharegpt_messages_tools_v1 vs canonical_task_pydantic_json_v1",
        ],
        "canonical_task_input_schema_pairs": [
            "canonical_hard_task_scenario_v1 vs stream1_sharegpt_messages_tools_v1",
            "canonical_hard_task_scenario_v1 vs UNKNOWN_NOT_COMPARABLE_WITH_CANONICAL_HARD_TASK_SCENARIO_V1",
            "stream1_sharegpt_messages_tools_v1 vs UNKNOWN_NOT_COMPARABLE_WITH_CANONICAL_HARD_TASK_SCENARIO_V1",
        ],
        "live_row_count": 50,
    }
    report["disposition"] = "NO_EXACT_COLLISIONS_ALL_1026_ROWS_RETAINED_AUDITABLE"
    return report


def _select_skeleton(pool: Sequence[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rare = [row for row in pool if row["expected_terminal_action"] in {"Escalate", "FinishWithRefusal"}]
    finish_candidates = [row for row in pool if row["expected_terminal_action"] == "Finish" and not _is_abf_finish(row)]
    selected_finish = _select_action_rows(finish_candidates, SKELETON_VECTOR["Finish"])
    selected_ids = {str(row["prepared_candidate_id"]) for row in rare} | {str(row["prepared_candidate_id"]) for row in selected_finish}
    selected: list[dict[str, Any]] = []
    unselected: list[dict[str, Any]] = []
    for row in pool:
        common = {
            "schema_version": 1,
            "prepared_candidate_id": row["prepared_candidate_id"], "prepared_tier": row["prepared_tier"],
            "tier_source": row["tier_source"], "task_id": row["task_id"], "source": row["source"],
            "task_type": row["task_type"], "expected_terminal_action": row["expected_terminal_action"],
            "family_id": row["family_id"], "structural_level": row["structural_level"],
            "native_provenance_row_sha256": row["native_provenance_row_sha256"],
            "full_payload_identity": row["full_payload_identity"],
            "canonical_task_input_identity": row["canonical_task_input_identity"],
            "canonical_task_reference": row["canonical_task_reference"],
            "reward_v3_k8_eligibility": UNKNOWN, "empirical_learnability": "NOT_MEASURED_NO_K8",
        }
        if str(row["prepared_candidate_id"]) in selected_ids:
            item = {**common, "status": SKELETON_STATUS,
                "selection_basis": "RETAIN_ALL_RARE_ACTIONS_PLUS_FINISH_COVERAGE_FIRST_STABLE_SHA256_NO_SUCCESS_COUNT",
                "admission_boundary": "NOT_ADMISSION_NOT_GRADIENT_ELIGIBLE_NOT_TRAINING_PACKET"}
            item["skeleton_row_sha256"] = _sha(_canonical(item))
            selected.append(item)
        else:
            item = {**common, "status": POOL_STATUS,
                "unselected_reason": "ABF_FINISH_DIRECT_GRADIENT_ZERO_GUARD_EXCLUDED" if _is_abf_finish(row) else "NOT_SELECTED_FINISH_COVERAGE_FIRST_STABLE_SHA256",
                "audit_boundary": "RETAINED_PREPARED_CANDIDATE_NOT_DELETED_OR_RELABELED"}
            item["audit_queue_row_sha256"] = _sha(_canonical(item))
            unselected.append(item)
    selected.sort(key=lambda item: str(item["prepared_candidate_id"]))
    unselected.sort(key=lambda item: str(item["prepared_candidate_id"]))
    if len(selected) != 390 or len(unselected) != 636:
        raise FinalPreparedPoolK8PreflightError("balanced skeleton / audit queue cardinality drifted")
    if Counter(item["expected_terminal_action"] for item in selected) != Counter(SKELETON_VECTOR):
        raise FinalPreparedPoolK8PreflightError("balanced skeleton action vector drifted")
    if any(_is_abf_finish(item) for item in selected):
        raise FinalPreparedPoolK8PreflightError("ABF account_balance_query × Finish must be zero in skeleton")
    if not _no_success_count(selected) or not _no_success_count(unselected):
        raise FinalPreparedPoolK8PreflightError("legacy success_count is prohibited")
    return selected, unselected


def _coverage(selected: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    explicit = [item for item in selected if item["structural_level"] in {"L1", "L2"}]
    action_level = Counter((item["expected_terminal_action"], item["structural_level"]) for item in explicit)
    required = {
        ("Escalate", "L1"): 8, ("Escalate", "L2"): 8,
        ("FinishWithRefusal", "L1"): 25, ("FinishWithRefusal", "L2"): 25,
    }
    if dict(action_level) != required:
        raise FinalPreparedPoolK8PreflightError("explicit rare-action structural L1/L2 counts drifted")
    return {
        "tier_counts": dict(sorted(Counter(item["prepared_tier"] for item in selected).items())),
        "source_counts": dict(sorted(Counter(item["source"] for item in selected).items())),
        "task_type_counts": dict(sorted(Counter(item["task_type"] for item in selected).items())),
        "family_count": len({item["family_id"] for item in selected}),
        "source_task_family_coverage_count": len({(item["source"], item["task_type"], item["family_id"]) for item in selected}),
        "explicit_structural_levels": {
            "Escalate": {"L1": 8, "L2": 8, "total": 16},
            "FinishWithRefusal": {"L1": 25, "L2": 25, "total": 50},
            "interpretation": "STRUCTURAL_RECIPE_OR_HISTORICAL_LABELS_ONLY_NOT_EMPIRICAL_LEARNABILITY",
        },
        "core_structural_level": "UNKNOWN_NO_EXPLICIT_L1_L2_IN_CORE",
        "abf_account_balance_query_finish_selected": 0,
    }


def _reward_binding() -> dict[str, Any]:
    config = RewardConfig(reward_formula_version=V3_REWARD_FORMULA_VERSION, nli_bundle_sha256=frozen_v2_bundle_sha256())
    binding = build_v3_config_binding(config, binding_id=REWARD_BINDING_ID)
    return {
        "reward_formula_version": V3_REWARD_FORMULA_VERSION,
        "binding_id": binding.binding_id,
        "config_sha256": binding.config_sha256,
        "canonical_config_sha256": _sha(binding.canonical_config_json.encode("utf-8")),
        "frozen_nli_bundle_sha256": frozen_v2_bundle_sha256(),
    }


def _episode_schedule(skeleton: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for candidate in skeleton:
        for rollout_index in range(K):
            row = {
                "schema_version": 1,
                "episode_id": f"SR5-FINAL-K8:{candidate['task_id']}:{rollout_index}",
                "task_id": candidate["task_id"],
                "prepared_candidate_id": candidate["prepared_candidate_id"],
                "rollout_index": rollout_index,
                "expected_terminal_action": candidate["expected_terminal_action"],
                "skeleton_row_sha256": candidate["skeleton_row_sha256"],
                "status": "K8_EPISODE_PENDING_NOT_EXECUTED",
            }
            row["episode_row_sha256"] = _sha(_canonical(row))
            rows.append(row)
    if len(rows) != EPISODE_TOTAL or len({row["episode_id"] for row in rows}) != EPISODE_TOTAL:
        raise FinalPreparedPoolK8PreflightError("K8 schedule must contain exactly 390 × 8 unique episodes")
    return rows


def _runtime_requirements(binding: Mapping[str, Any]) -> dict[str, Any]:
    # These are read from the old combined preflight as *requirements inventory only*;
    # its 120-task curriculum/panel is expressly not reused.
    return {
        "execution_mode": "LOCAL_GPU_VLLM_AGENT_AND_FROZEN_SIMULATOR_REQUIRED",
        "provider_calls_authorized_or_required": False,
        "external_provider_call_budget": 0,
        "proposed_runtime_models_not_verified_or_authorized": {
            "agent_checkpoint": "pre-rl-sft:qwen3-4b:checkpoint-720:merged_4b_ckpt720",
            "agent_model_path": "/root/autodl-tmp/checkpoints/agent_sft/qwen3_4b_lora_r128/merged_4b_ckpt720",
            "simulator_model_path": "/root/autodl-tmp/models/modelscope/Qwen__Qwen3-4B",
            "simulator_lora_path": "/root/autodl-tmp/checkpoints/simulator_sft/qwen3_4b_lora_r64/checkpoint-2070",
            "source": "combined_k8_preflight_runtime_inventory_only_not_reused_panel",
        },
        "episode_budget": {"tasks": 390, "k": 8, "episodes": 3120, "max_turns_per_episode": 15},
        "local_model_generation_upper_bound": {
            "agent": 46800, "simulator": 46800, "combined": 93600,
            "derivation": "3120 episodes × max 15 turns × agent/simulator; upper safety ceiling, not an execution estimate",
        },
        "gpu_budget": {
            "required_devices": "TWO_GPU_LOCAL_VLLM_LAYOUT_TO_BE_REVALIDATED_BY_FUTURE_STAGE0",
            "max_gpu_wallclock": "NOT_SET_OWNER_MUST_AUTHORIZE_A_HARD_WALLCLOCK_CAP",
            "cuda_initialized": False,
        },
        "reward_v3_binding_required": dict(binding),
        "current_runtime_binding_status": "BLOCKED_PRE_EXECUTION",
        "blockers": [
            "free_rollout_eval_has_no_Reward_v3_binding_id_or_config_sha256_input",
            "free_rollout_eval_emits_legacy_strict_success_and_r_complete_only_not_R_state_R_terminal_R_complete",
            "current_resume_skips_by_detail_row_without_requiring_hash-bound_matching_trajectory_row",
            "existing_combined_K8_analyzer_is_fixed_to_120_task_curriculum_panel_and_must_not_be_reused",
            "remote_model_tokenizer_Stream1_and_two_GPU_identity_not_revalidated_for_this_freeze",
            "no_owner_K8_CUDA_execution_authorization_or_hard_GPU_wallclock_cap",
        ],
        "minimal_cpu_only_repairs_before_execution": [
            "add a new freeze-specific runner adapter that validates Reward-v3 binding before backend initialization",
            "persist one hash-bound paired detail+trajectory record per scheduled episode and fail closed on missing/mismatched structured terminal action",
            "resume only after schedule hash plus both paired records validate; never replay an already persisted episode",
            "add a generic freeze-bound Reward-v3 analyzer; do not call the legacy 120-task analyzer",
            "CPU fake-backend tests: missing structured action, mismatch, duplicate, incomplete pair, bad binding, and resume ledger drift",
        ],
    }


def _k8_contract(binding: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "authoritative_reward": dict(binding),
        "terminal_evidence": {
            "reported_terminal_field": "terminated_by",
            "final_structured_action_path": "trajectory.turns[last assistant].action.action_type",
            "comparison": "EXACT_CASE_SENSITIVE_EQUALITY",
            "missing_or_malformed_or_nonterminal": "FAIL_CLOSED_REJECT_EXECUTION_EVIDENCE_AND_NO_CLASSIFICATION",
            "reported_structured_mismatch": "FAIL_CLOSED_REJECT_EXECUTION_EVIDENCE_AND_NO_CLASSIFICATION",
        },
        "outcome_formula": "R_complete = R_state × R_terminal",
        "classification_after_exact_complete_k8_only": {
            "2_to_6": "GRADIENT_CANDIDATE_ONLY_NOT_ADMISSION_NOT_TRAINING",
            "7_to_8": "MONITORING_ONLY_NEVER_GRADIENT",
            "0_to_1": "NON_GRADIENT",
        },
        "legacy_success_count": "FORBIDDEN_NOT_READ_NOT_WRITTEN_NOT_USED",
        "not_authorized": ["admission", "training", "10_step_packet", "final_holdout", "final_eval"],
    }


def build_final_prepared_pool_k8_preflight() -> dict[str, Any]:
    """Build deterministic CPU-only artifacts in memory after validating all three tiers."""
    core, historical, base_hashes = _load_authenticated_inputs()
    live_hashes = _live_input_identity()
    pool = sorted([*(_core_prepared(row) for row in core), *(_historical_prepared(row) for row in historical), *_live_prepared()], key=lambda item: str(item["prepared_candidate_id"]))
    if len(pool) != POOL_TOTAL or Counter(item["prepared_tier"] for item in pool) != Counter({CORE_TIER: 960, SUPPLEMENTAL_TIER: 16, LIVE_TIER: 50}):
        raise FinalPreparedPoolK8PreflightError("prepared pool must be exactly independent 960 + 16 + 50")
    if Counter(item["expected_terminal_action"] for item in pool) != Counter({"Finish": 831, "Escalate": 117, "FinishWithRefusal": 78}):
        raise FinalPreparedPoolK8PreflightError("three-tier action facts must be 831/117/78")
    if any(item["reward_v3_k8_eligibility"] != UNKNOWN or item["status"] != POOL_STATUS for item in pool):
        raise FinalPreparedPoolK8PreflightError("every prepared row must remain Reward-v3 UNKNOWN PRE-K8")
    if not _no_success_count(pool):
        raise FinalPreparedPoolK8PreflightError("success_count is forbidden from final prepared pool")
    dedup = _deduplicate(pool)
    skeleton, queue = _select_skeleton(pool)
    coverage = _coverage(skeleton)
    binding = _reward_binding()
    schedule = _episode_schedule(skeleton)
    skeleton_sha = _sha(b"".join(_canonical(row) for row in skeleton))
    schedule_sha = _sha(b"".join(_canonical(row) for row in schedule))
    freeze = {
        "schema_version": 1,
        "status": FREEZE_STATUS,
        "freeze_id": "sr5-final-prepared-pool-reward-v3-k8-390x8-r1",
        "prepared_pool_count": 1026,
        "prepared_pool_tiers": {CORE_TIER: 960, SUPPLEMENTAL_TIER: 16, LIVE_TIER: 50},
        "skeleton": {"count": 390, "action_vector": SKELETON_VECTOR, "sha256": skeleton_sha, "file": "balanced_candidate_skeleton.jsonl"},
        "unselected_audit_queue": {"count": 636, "file": "unselected_audit_queue.jsonl"},
        "episodes": {"k": 8, "count": 3120, "schedule_sha256": schedule_sha, "file": "k8_episode_schedule.jsonl"},
        "reward_v3_k8_contract": _k8_contract(binding),
        "runtime_requirements": _runtime_requirements(binding),
        "tier_input_hashes": {"base_960_16": base_hashes, "live_50": live_hashes},
        "deduplication": {"report_file": "deduplication_report.json", "all_exact_collisions_fail_closed": True, "cross_schema": "UNKNOWN_NOT_FUZZY_COMPARED"},
        "authorization_boundary": {
            "cpu_only_preflight": True, "k8_executed": False, "probe_executed": False, "provider_calls": False,
            "cuda": False, "training": False, "admission": False, "gradient_eligibility": False,
            "ten_step_packet": False, "final_holdout_accessed": False, "final_eval_accessed": False,
        },
    }
    if not _no_success_count(freeze):
        raise FinalPreparedPoolK8PreflightError("K8 freeze must not contain success_count")
    report = {
        "schema_version": 1,
        "status": "CPU_ONLY_FINAL_PREPARED_POOL_INTEGRATION_K8_PREFLIGHT_BLOCKED_PRE_EXECUTION",
        "prepared_pool": {"count": 1026, "tiers": freeze["prepared_pool_tiers"], "actions": {"Finish": 831, "Escalate": 117, "FinishWithRefusal": 78}, "all_reward_v3_k8": UNKNOWN},
        "deduplication": dedup,
        "balanced_skeleton": {"count": 390, "actions": SKELETON_VECTOR, "shares": {"Finish": 0.5, "Escalate": 0.3, "FinishWithRefusal": 0.2}, "coverage": coverage, "status": SKELETON_STATUS},
        "unselected_audit_queue_count": 636,
        "k8": {"freeze_status": FREEZE_STATUS, "episodes": 3120, "k": 8, "runtime_binding_status": "BLOCKED_PRE_EXECUTION"},
        "legacy_120_task_curriculum": "NOT_READ_AS_INPUT_NOT_REUSED_NOT_A_GATE_FOR_THIS_390_TASK_FREEZE",
        "authorization_boundary": freeze["authorization_boundary"],
    }
    owner_packet = {
        "schema_version": 1,
        "document_type": "OWNER_K8_EXECUTION_AUTHORIZATION_PACKET_NOT_AUTHORIZATION",
        "status": "BLOCKED_PRE_EXECUTION_OWNER_AUTHORIZATION_AND_RUNTIME_REPAIR_REQUIRED",
        "exact_freeze_sha256": _sha(_canonical(freeze)),
        "freeze_file": "reward_v3_k8_execution_freeze.json",
        "exact_episode_budget": 3120,
        "execution_method": freeze["runtime_requirements"]["execution_mode"],
        "models_and_budgets": freeze["runtime_requirements"],
        "checkpoint_resume_paid_data_protection": {
            "fresh_output_directory_required": True,
            "schedule_hash_must_match_before_resume": True,
            "one_paired_detail_and_trajectory_record_per_episode": True,
            "resume_may_skip_only_validated_complete_episode_pair": True,
            "no_dynamic_episode_addition_or_replacement": True,
            "no_external_provider_calls": True,
            "no_reuse_of_live_generation_provider_authorization": True,
        },
        "failure_boundaries": {
            "terminal_missing_or_mismatch": "FAIL_CLOSED_NO_K8_CLASSIFICATION",
            "binding_or_input_hash_drift": "FAIL_CLOSED_NO_BACKEND_INITIALIZATION",
            "runtime_model_or_remote_identity_drift": "FAIL_CLOSED_NO_CUDA_EXECUTION",
            "gpu_wallclock_budget_absent": "BLOCKED_PRE_EXECUTION",
        },
        "not_authorized": ["K8_execution_now", "CUDA", "provider_calls", "training", "admission", "gradient", "10_step_packet", "final_holdout", "final_eval", "commit", "push"],
    }
    return {"pool": pool, "skeleton": skeleton, "queue": queue, "schedule": schedule, "dedup": dedup, "freeze": freeze, "report": report, "owner_packet": owner_packet}


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> str:
    payload = b"".join(_canonical(row) for row in rows)
    path.write_bytes(payload)
    return _sha(payload)


def _write_json(path: Path, value: Mapping[str, Any]) -> str:
    payload = _canonical(value)
    path.write_bytes(payload)
    return _sha(payload)


def _ledger(data_dir: Path, evidence_dir: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    for base, prefix in ((data_dir, "data"), (evidence_dir, "evidence")):
        for path in sorted(base.rglob("*")):
            if path.is_file() and path.name != "hashes.json":
                result[f"{prefix}/{path.relative_to(base).as_posix()}"] = _file_sha(path)
    return result


def write_final_prepared_pool_k8_preflight(data_dir: Path = DEFAULT_DATA_DIR, evidence_dir: Path = DEFAULT_EVIDENCE_DIR) -> dict[str, str]:
    """Publish fresh additive data/evidence only; refuse destination reuse."""
    if data_dir.exists() or evidence_dir.exists():
        raise FinalPreparedPoolK8PreflightError("refusing to overwrite final pool/K8 preflight destination")
    payload = build_final_prepared_pool_k8_preflight()
    staging_parent = data_dir.parent
    staging_parent.mkdir(parents=True, exist_ok=True)
    evidence_dir.parent.mkdir(parents=True, exist_ok=True)
    data_stage = Path(tempfile.mkdtemp(prefix=f".{data_dir.name}.staging-", dir=staging_parent))
    evidence_stage = Path(tempfile.mkdtemp(prefix=f".{evidence_dir.name}.staging-", dir=evidence_dir.parent))
    try:
        _write_jsonl(data_stage / "prepared_pool.jsonl", payload["pool"])
        _write_jsonl(data_stage / "balanced_candidate_skeleton.jsonl", payload["skeleton"])
        _write_jsonl(data_stage / "unselected_audit_queue.jsonl", payload["queue"])
        _write_jsonl(data_stage / "k8_episode_schedule.jsonl", payload["schedule"])
        _write_json(data_stage / "reward_v3_k8_execution_freeze.json", payload["freeze"])
        _write_json(evidence_stage / "deduplication_report.json", payload["dedup"])
        _write_json(evidence_stage / "integration_report.json", payload["report"])
        _write_json(evidence_stage / "owner_k8_authorization_packet.json", payload["owner_packet"])
        _write_json(evidence_stage / "hashes.json", _ledger(data_stage, evidence_stage))
        if data_dir.exists() or evidence_dir.exists():
            raise FinalPreparedPoolK8PreflightError("destination appeared during staging")
        os.replace(data_stage, data_dir)
        data_stage = None  # type: ignore[assignment]
        os.replace(evidence_stage, evidence_dir)
        evidence_stage = None  # type: ignore[assignment]
        return validate_final_prepared_pool_k8_preflight(data_dir, evidence_dir)
    finally:
        if data_stage is not None:
            shutil.rmtree(data_stage, ignore_errors=True)
        if evidence_stage is not None:
            shutil.rmtree(evidence_stage, ignore_errors=True)


def validate_final_prepared_pool_k8_preflight(data_dir: Path = DEFAULT_DATA_DIR, evidence_dir: Path = DEFAULT_EVIDENCE_DIR) -> dict[str, str]:
    """Read-only CPU replay; validates hashes and deterministic reconstruction."""
    rebuilt = build_final_prepared_pool_k8_preflight()
    expected_rows = {
        "prepared_pool.jsonl": rebuilt["pool"], "balanced_candidate_skeleton.jsonl": rebuilt["skeleton"],
        "unselected_audit_queue.jsonl": rebuilt["queue"], "k8_episode_schedule.jsonl": rebuilt["schedule"],
    }
    for name, rows in expected_rows.items():
        if _read_jsonl(data_dir / name) != rows:
            raise FinalPreparedPoolK8PreflightError(f"persisted {name} differs from deterministic rebuild")
    for name, value in {
        "reward_v3_k8_execution_freeze.json": rebuilt["freeze"],
        "deduplication_report.json": rebuilt["dedup"], "integration_report.json": rebuilt["report"],
        "owner_k8_authorization_packet.json": rebuilt["owner_packet"],
    }.items():
        path = data_dir / name if name.endswith("freeze.json") else evidence_dir / name
        if _read_canonical_json(path) != value:
            raise FinalPreparedPoolK8PreflightError(f"persisted {name} differs from deterministic rebuild")
    ledger = _read_canonical_json(evidence_dir / "hashes.json")
    actual = _ledger(data_dir, evidence_dir)
    if ledger != actual:
        raise FinalPreparedPoolK8PreflightError("final pool/K8 ledger is incomplete or stale")
    return dict(sorted(ledger.items()))


def cli(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write", action="store_true")
    group.add_argument("--validate", action="store_true")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--evidence-dir", type=Path, default=DEFAULT_EVIDENCE_DIR)
    args = parser.parse_args(argv)
    result = write_final_prepared_pool_k8_preflight(args.data_dir, args.evidence_dir) if args.write else validate_final_prepared_pool_k8_preflight(args.data_dir, args.evidence_dir)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
