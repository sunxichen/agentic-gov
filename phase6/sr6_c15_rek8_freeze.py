"""C15 checkpoint-bound curriculum re-K8 freeze (158 × 8).

Additive CPU freeze only.  Does not claim SFT seed-paired or replay-equivalent
generation.  Does not start C30, admission, training, final holdout/eval.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from phase6.sr5_final_reward_v3_k8_runtime import (
    EXPECTED_BINDING_ID,
    EXPECTED_CONFIG_SHA256,
    FreezeContract,
    FreezeRuntimeError,
    _canonical,
    _is_sha,
    _sha,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SOURCE_SKELETON = REPO_ROOT / "phase6/data/sr5_final_prepared_pool_k8_preflight/balanced_candidate_skeleton.jsonl"
SOURCE_FREEZE = REPO_ROOT / "phase6/data/sr5_final_prepared_pool_k8_preflight/reward_v3_k8_execution_freeze.json"
CLASSIFICATION_PATH = REPO_ROOT / (
    "phase6/artifacts/sr5_final_reward_v3_k8_cuda_execution_evidence/"
    "sr5_final_reward_v3_k8_20260724_014656/classification_report.json"
)
RANGE80_PATH = REPO_ROOT / (
    "phase6/data/sr5_final_reward_v3_k8_cpu_training_readiness_preflight/"
    "range80_unique_candidate_skeleton.jsonl"
)
DEFAULT_DATA_DIR = REPO_ROOT / "phase6/data/sr6_c15_rek8_curriculum"
DEFAULT_EVIDENCE_DIR = REPO_ROOT / "phase6/artifacts/sr6_c15_rek8_curriculum_freeze_evidence"

K = 8
CANDIDATE_COUNT = 158
EPISODE_COUNT = CANDIDATE_COUNT * K  # 1264
WORKER_EPISODES = EPISODE_COUNT // 2  # 632
PANEL_PROMOTION = "PROMOTION_QUEUE"
PANEL_RETENTION = "RETENTION_SATURATION_PANEL"
SFT_NON_GRADIENT = "NON_GRADIENT"
SFT_GRADIENT = "GRADIENT_CANDIDATE_ONLY_NOT_ADMISSION_NOT_TRAINING"
EXPECTED_PROMOTION_ACTIONS = {"Finish": 13, "Escalate": 16, "FinishWithRefusal": 49}
EXPECTED_RETENTION_ACTIONS = {"Finish": 40, "Escalate": 24, "FinishWithRefusal": 16}
EXPECTED_UNION_ACTIONS = {"Finish": 53, "Escalate": 40, "FinishWithRefusal": 65}
AUTHORIZED_GENERATED_SOURCE = "authorized_live_supplemental_generation"
AUTHORIZED_GENERATED_COUNT = 47
C15_RUN_NAME = "c0c15_0724_084538"
C15_CHECKPOINT = "0015"
C15_CHECKPOINT_CONTENT_SHA256 = "b8de4fa4606bc439fd7d3300bb6b90e20bf216c148140a9b989818ea142fb390"
C15_REMOTE_RUN = "/root/autodl-tmp/agentic-gov-runs/c0c15_0724_084538"
SOURCE_FREEZE_SHA256 = "a4d564a69c144c9dfd32f464c75ae9da99d6e58b93af2083b216a49cdd06b352"
# Filled after first deterministic write; validate against file bytes.
EXPECTED_C15_FREEZE_SHA256: str | None = None
EPISODE_PREFIX = "C15-REK8"
FREEZE_ID = "c15-rek8-curriculum-routing-158x8-r1"


class C15Rek8FreezeError(RuntimeError):
    """Unsafe freeze construction or validation failure."""


def _file_sha(path: Path) -> str:
    return _sha(path.read_bytes())


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_bytes())
    if not isinstance(value, dict):
        raise C15Rek8FreezeError(f"JSON object required: {path}")
    return value


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for number, line in enumerate(path.read_bytes().splitlines(keepends=True), 1):
        row = json.loads(line)
        if not isinstance(row, dict) or _canonical(row) != line:
            raise C15Rek8FreezeError(f"noncanonical JSONL at {path}:{number}")
        rows.append(row)
    return rows


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> str:
    payload = b"".join(_canonical(dict(row)) for row in rows)
    path.write_bytes(payload)
    return _sha(payload)


def _write_json(path: Path, value: Mapping[str, Any]) -> str:
    payload = _canonical(dict(value))
    path.write_bytes(payload)
    return _sha(payload)


def _abf_zero(rows: Sequence[Mapping[str, Any]]) -> None:
    if any(
        str(row.get("task_type")) == "account_balance_query"
        and str(row.get("expected_terminal_action")) == "Finish"
        for row in rows
    ):
        raise C15Rek8FreezeError("ABF account_balance_query×Finish must be exactly 0")


def _build_panels() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    classification = _read_json(CLASSIFICATION_PATH)
    source_skeleton_rows = _read_jsonl(SOURCE_SKELETON)
    range80_rows = _read_jsonl(RANGE80_PATH)
    source_freeze = _read_json(SOURCE_FREEZE)
    if _file_sha(SOURCE_FREEZE) != SOURCE_FREEZE_SHA256:
        raise C15Rek8FreezeError("source SFT K8 freeze hash drifted")
    reward = source_freeze.get("reward_v3_k8_contract", {}).get("authoritative_reward", {})
    if (
        not isinstance(reward, Mapping)
        or reward.get("binding_id") != EXPECTED_BINDING_ID
        or reward.get("config_sha256") != EXPECTED_CONFIG_SHA256
    ):
        raise C15Rek8FreezeError("Reward-v3 identity drifted on source freeze")

    skeleton_by_id = {str(row["prepared_candidate_id"]): row for row in source_skeleton_rows}
    if len(skeleton_by_id) != 390:
        raise C15Rek8FreezeError("source skeleton is not exact 390")
    class_by_id = {
        str(row["prepared_candidate_id"]): row
        for row in classification["candidates"]
        if isinstance(row, Mapping)
    }
    if len(class_by_id) != 390:
        raise C15Rek8FreezeError("source classification is not exact 390")

    promotion: list[dict[str, Any]] = []
    for candidate_id, class_row in sorted(class_by_id.items()):
        if class_row.get("classification") != SFT_NON_GRADIENT:
            continue
        base = skeleton_by_id[candidate_id]
        if class_row.get("valid_unique_episode_count") != 8 or class_row.get("k") != 8:
            raise C15Rek8FreezeError(f"promotion candidate incomplete K8: {candidate_id}")
        score = class_row.get("r_complete_one_count")
        if not isinstance(score, int) or not 0 <= score <= 1:
            raise C15Rek8FreezeError(f"promotion score not in 0-1: {candidate_id}")
        promotion.append(_panel_row(base, class_row, panel_role=PANEL_PROMOTION))

    if len(promotion) != 78:
        raise C15Rek8FreezeError(f"expected 78 NON_GRADIENT promotion rows, got {len(promotion)}")
    promo_actions = Counter(row["expected_terminal_action"] for row in promotion)
    if dict(promo_actions) != EXPECTED_PROMOTION_ACTIONS:
        raise C15Rek8FreezeError(f"promotion action vector drifted: {dict(promo_actions)}")
    generated = sum(1 for row in promotion if row["source"] == AUTHORIZED_GENERATED_SOURCE)
    if generated != AUTHORIZED_GENERATED_COUNT:
        raise C15Rek8FreezeError(f"authorized generated count drifted: {generated}")

    retention: list[dict[str, Any]] = []
    range80_ids: set[str] = set()
    for row in range80_rows:
        candidate_id = str(row["prepared_candidate_id"])
        range80_ids.add(candidate_id)
        base = skeleton_by_id[candidate_id]
        class_row = class_by_id[candidate_id]
        if class_row.get("classification") != SFT_GRADIENT:
            raise C15Rek8FreezeError(f"range80 candidate not SFT gradient: {candidate_id}")
        if class_row.get("valid_unique_episode_count") != 8:
            raise C15Rek8FreezeError(f"range80 incomplete K8: {candidate_id}")
        score = class_row.get("r_complete_one_count")
        if not isinstance(score, int) or not 2 <= score <= 6:
            raise C15Rek8FreezeError(f"range80 score not in 2-6: {candidate_id}")
        retention.append(_panel_row(base, class_row, panel_role=PANEL_RETENTION, range80_row=row))

    if len(retention) != 80:
        raise C15Rek8FreezeError(f"expected 80 range80 retention rows, got {len(retention)}")
    ret_actions = Counter(row["expected_terminal_action"] for row in retention)
    if dict(ret_actions) != EXPECTED_RETENTION_ACTIONS:
        raise C15Rek8FreezeError(f"retention action vector drifted: {dict(ret_actions)}")

    promo_ids = {row["prepared_candidate_id"] for row in promotion}
    if promo_ids & range80_ids:
        raise C15Rek8FreezeError("promotion and retention panels are not disjoint")

    # Exclusions (must not appear): monitoring 111, unknown 26, remaining gradient 95.
    excluded_classes = Counter(str(row["classification"]) for row in class_by_id.values())
    if excluded_classes.get("MONITORING_ONLY_NEVER_GRADIENT") != 111:
        raise C15Rek8FreezeError("source monitoring count drifted")
    if excluded_classes.get("UNKNOWN_FAIL_CLOSED") != 26:
        raise C15Rek8FreezeError("source unknown count drifted")
    remaining_gradient = 175 - 80
    if remaining_gradient != 95:
        raise C15Rek8FreezeError("remaining gradient exclusion arithmetic drifted")
    selected = promo_ids | range80_ids
    if len(selected) != CANDIDATE_COUNT:
        raise C15Rek8FreezeError("union is not exact 158")
    for candidate_id, class_row in class_by_id.items():
        if candidate_id in selected:
            continue
        status = class_row["classification"]
        if status not in {
            "MONITORING_ONLY_NEVER_GRADIENT",
            "UNKNOWN_FAIL_CLOSED",
            SFT_GRADIENT,
        }:
            raise C15Rek8FreezeError(f"unexpected excluded class {status} for {candidate_id}")

    skeleton = sorted(promotion + retention, key=lambda row: str(row["prepared_candidate_id"]))
    union_actions = Counter(row["expected_terminal_action"] for row in skeleton)
    if dict(union_actions) != EXPECTED_UNION_ACTIONS:
        raise C15Rek8FreezeError(f"union action vector drifted: {dict(union_actions)}")
    _abf_zero(skeleton)

    meta = {
        "promotion_count": 78,
        "retention_count": 80,
        "authorized_generated_in_promotion": generated,
        "excluded": {
            "monitoring_111": 111,
            "unknown_26": 26,
            "remaining_untrained_gradient_95": 95,
        },
        "source_freeze_sha256": SOURCE_FREEZE_SHA256,
        "reward_v3": {
            "binding_id": EXPECTED_BINDING_ID,
            "config_sha256": EXPECTED_CONFIG_SHA256,
            "freeze_sha256_source_sft_k8": SOURCE_FREEZE_SHA256,
        },
        "c15_identity": {
            "run_name": C15_RUN_NAME,
            "checkpoint": C15_CHECKPOINT,
            "final_checkpoint_content_sha256": C15_CHECKPOINT_CONTENT_SHA256,
            "remote_run": C15_REMOTE_RUN,
            "start": "fresh SFT merged_4b_ckpt720",
        },
        "not_claimed": [
            "seed_paired_with_sft_k8",
            "replay_equivalent_generation",
            "automatic_admission",
            "automatic_training",
            "C30",
        ],
    }
    return skeleton, meta


def _panel_row(
    base: Mapping[str, Any],
    class_row: Mapping[str, Any],
    *,
    panel_role: str,
    range80_row: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    row = {
        "schema_version": 1,
        "record_type": "c15_rek8_curriculum_candidate",
        "prepared_candidate_id": base["prepared_candidate_id"],
        "task_id": base["task_id"],
        "expected_terminal_action": base["expected_terminal_action"],
        "source": base["source"],
        "task_type": base["task_type"],
        "prepared_tier": base["prepared_tier"],
        "tier_source": base["tier_source"],
        "structural_level": base["structural_level"],
        "family_id": base["family_id"],
        "full_payload_identity": base["full_payload_identity"],
        "canonical_task_input_identity": base["canonical_task_input_identity"],
        "canonical_task_reference": base["canonical_task_reference"],
        "native_provenance_row_sha256": base["native_provenance_row_sha256"],
        "source_skeleton_row_sha256": base["skeleton_row_sha256"],
        "source_skeleton_status": base["status"],
        "source_admission_boundary": base["admission_boundary"],
        "panel_role": panel_role,
        "sft_k8": {
            "k": class_row["k"],
            "valid_unique_episode_count": class_row["valid_unique_episode_count"],
            "r_complete_one_count": class_row["r_complete_one_count"],
            "classification": class_row["classification"],
            "reason": class_row["reason"],
            "source_classification_report": str(
                CLASSIFICATION_PATH.relative_to(REPO_ROOT)
            ),
        },
        "c15_checkpoint": {
            "run_name": C15_RUN_NAME,
            "checkpoint": C15_CHECKPOINT,
            "content_sha256": C15_CHECKPOINT_CONTENT_SHA256,
            "remote_run": C15_REMOTE_RUN,
        },
        "reward_v3_identity": {
            "binding_id": EXPECTED_BINDING_ID,
            "config_sha256": EXPECTED_CONFIG_SHA256,
            "source_sft_k8_freeze_sha256": SOURCE_FREEZE_SHA256,
        },
        "sampling_claim": "C15_INDEPENDENT_K8_ROUTING_SAMPLE_NOT_SEED_PAIRED_NOT_REPLAY_EQUIVALENT",
        "authorization_boundary": (
            "C15_REK8_ROUTING_ONLY_NOT_ADMISSION_NOT_TRAINING_NOT_C30_NOT_FINAL"
        ),
        "weight": "FORBIDDEN_NO_WEIGHTING",
        "multiplicity": 1,
    }
    if range80_row is not None:
        row["range80_candidate_record_sha256"] = range80_row.get("candidate_record_sha256")
        row["range80_selection_label"] = range80_row.get("selection_label")
    row["skeleton_row_sha256"] = _sha(_canonical(row))
    return row


def _build_schedule(skeleton: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    schedule: list[dict[str, Any]] = []
    for row in skeleton:
        task_id = str(row["task_id"])
        candidate = str(row["prepared_candidate_id"])
        for index in range(K):
            episode = {
                "schema_version": 1,
                "episode_id": f"{EPISODE_PREFIX}:{task_id}:{index}",
                "prepared_candidate_id": candidate,
                "task_id": task_id,
                "rollout_index": index,
                "expected_terminal_action": row["expected_terminal_action"],
                "panel_role": row["panel_role"],
                "skeleton_row_sha256": row["skeleton_row_sha256"],
                "status": "K8_EPISODE_PENDING_NOT_EXECUTED",
                "sampling_claim": "C15_INDEPENDENT_K8_ROUTING_SAMPLE_NOT_SEED_PAIRED_NOT_REPLAY_EQUIVALENT",
            }
            episode["episode_row_sha256"] = _sha(_canonical(episode))
            schedule.append(episode)
    if len(schedule) != EPISODE_COUNT:
        raise C15Rek8FreezeError("schedule is not exact 1264")
    if len({row["episode_id"] for row in schedule}) != EPISODE_COUNT:
        raise C15Rek8FreezeError("episode_id collision")
    return schedule


def build_freeze_artifacts() -> dict[str, Any]:
    skeleton, meta = _build_panels()
    schedule = _build_schedule(skeleton)
    skeleton_bytes = b"".join(_canonical(row) for row in skeleton)
    schedule_bytes = b"".join(_canonical(row) for row in schedule)
    skeleton_sha = _sha(skeleton_bytes)
    schedule_sha = _sha(schedule_bytes)
    freeze = {
        "schema_version": 1,
        "freeze_id": FREEZE_ID,
        "status": "FROZEN_C15_REK8_CPU_READY_FOR_OWNER_AUTHORIZED_CUDA",
        "authorization_boundary": {
            "cpu_only_preflight": True,
            "cuda": False,
            "provider_calls": False,
            "admission": False,
            "training": False,
            "c30": False,
            "final_holdout_accessed": False,
            "final_eval_accessed": False,
            "seed_paired_claim": False,
            "replay_equivalent_claim": False,
        },
        "panel": {
            "promotion_queue": {
                "role": PANEL_PROMOTION,
                "count": 78,
                "source": "SFT K8 complete NON_GRADIENT 0-1/8",
                "actions": EXPECTED_PROMOTION_ACTIONS,
                "authorized_generated": AUTHORIZED_GENERATED_COUNT,
            },
            "retention_saturation": {
                "role": PANEL_RETENTION,
                "count": 80,
                "source": "exact Range80 training manifest",
                "actions": EXPECTED_RETENTION_ACTIONS,
            },
            "union": {
                "count": CANDIDATE_COUNT,
                "actions": EXPECTED_UNION_ACTIONS,
                "k": K,
                "episodes": EPISODE_COUNT,
                "disjoint": True,
            },
            "excluded": meta["excluded"],
        },
        "c15_identity": meta["c15_identity"],
        "reward_v3_k8_contract": {
            "authoritative_reward": {
                "binding_id": EXPECTED_BINDING_ID,
                "config_sha256": EXPECTED_CONFIG_SHA256,
                "canonical_config_sha256": EXPECTED_CONFIG_SHA256,
                "reward_formula_version": "phase6_reward_v3_terminal_gated_outcome",
            },
            "outcome_formula": "R_complete = R_state × R_terminal",
            "legacy_success_count": "FORBIDDEN_NOT_READ_NOT_WRITTEN_NOT_USED",
            "source_sft_k8_freeze_sha256": SOURCE_FREEZE_SHA256,
            "classification_after_exact_complete_k8_only": {
                "promotion_queue": {
                    "0_to_1": "HOLD",
                    "2_to_6": "P1_PROMOTION_CANDIDATE_ONLY",
                    "7_to_8": "MONITORING",
                },
                "trained_range80": {
                    "0_to_1": "REGRESSION_HOLD",
                    "2_to_6": "RETAIN_CANDIDATE_ONLY",
                    "7_to_8": "SATURATED_MONITORING",
                },
                "incomplete": "UNKNOWN",
            },
            "not_authorized": [
                "admission",
                "training",
                "C30",
                "final_holdout",
                "final_eval",
                "automatic_admission",
            ],
        },
        "skeleton": {
            "count": CANDIDATE_COUNT,
            "file": "c15_rek8_candidate_skeleton.jsonl",
            "sha256": skeleton_sha,
            "action_vector": EXPECTED_UNION_ACTIONS,
        },
        "episodes": {
            "count": EPISODE_COUNT,
            "k": K,
            "file": "c15_rek8_episode_schedule.jsonl",
            "schedule_sha256": schedule_sha,
            "max_turns_per_episode": 15,
            "partition": {"worker_episodes": WORKER_EPISODES, "workers": 2},
        },
        "sampling": {
            "claim": "C15_INDEPENDENT_K8_ROUTING_SAMPLE",
            "not_claimed": meta["not_claimed"],
            "reason": (
                "Prior SFT K8 runtime recorded episode seeds but executor discarded "
                "seed before backend generation; this freeze is an independent C15 "
                "checkpoint-bound routing sample."
            ),
        },
        "runtime_requirements": {
            "execution_mode": "LOCAL_GPU_VLLM_AGENT_WITH_C15_ADAPTER_AND_FROZEN_SIMULATOR",
            "external_provider_call_budget": 0,
            "provider_fallback": False,
            "agent_base": "/root/autodl-tmp/checkpoints/agent_sft/qwen3_4b_lora_r128/merged_4b_ckpt720",
            "agent_adapter_checkpoint": C15_CHECKPOINT,
            "agent_adapter_content_sha256": C15_CHECKPOINT_CONTENT_SHA256,
            "simulator_model": "/root/autodl-tmp/models/modelscope/Qwen__Qwen3-4B",
            "simulator_lora": "/root/autodl-tmp/checkpoints/simulator_sft/qwen3_4b_lora_r64/checkpoint-2070",
            "hard_wallclock_cap_seconds": "OWNER_MONITORED_NO_TOTAL_CAP",
            "reuse": [
                "phase6/sr5_final_reward_v3_k8_runtime.py",
                "phase6/sr5_final_reward_v3_k8_executor.py patterns",
                "phase6/free_rollout_eval.py task corpus helpers",
            ],
            "do_not_reuse": ["legacy 120-task combined analyzer"],
        },
        "input_hashes": {
            str(SOURCE_SKELETON.relative_to(REPO_ROOT)): _file_sha(SOURCE_SKELETON),
            str(SOURCE_FREEZE.relative_to(REPO_ROOT)): _file_sha(SOURCE_FREEZE),
            str(CLASSIFICATION_PATH.relative_to(REPO_ROOT)): _file_sha(CLASSIFICATION_PATH),
            str(RANGE80_PATH.relative_to(REPO_ROOT)): _file_sha(RANGE80_PATH),
        },
    }
    return {
        "skeleton": skeleton,
        "schedule": schedule,
        "freeze": freeze,
        "meta": meta,
        "skeleton_sha256": skeleton_sha,
        "schedule_sha256": schedule_sha,
    }


def write_freeze(
    data_dir: Path = DEFAULT_DATA_DIR,
    evidence_dir: Path = DEFAULT_EVIDENCE_DIR,
) -> dict[str, str]:
    if data_dir.exists() or evidence_dir.exists():
        raise C15Rek8FreezeError("refusing to overwrite existing freeze destinations")
    payload = build_freeze_artifacts()
    data_dir.parent.mkdir(parents=True, exist_ok=True)
    evidence_dir.parent.mkdir(parents=True, exist_ok=True)
    data_stage = Path(tempfile.mkdtemp(prefix=f".{data_dir.name}.staging-", dir=data_dir.parent))
    evidence_stage = Path(
        tempfile.mkdtemp(prefix=f".{evidence_dir.name}.staging-", dir=evidence_dir.parent)
    )
    try:
        skel_sha = _write_jsonl(data_stage / "c15_rek8_candidate_skeleton.jsonl", payload["skeleton"])
        sched_sha = _write_jsonl(data_stage / "c15_rek8_episode_schedule.jsonl", payload["schedule"])
        freeze = dict(payload["freeze"])
        freeze["skeleton"] = dict(freeze["skeleton"])
        freeze["episodes"] = dict(freeze["episodes"])
        freeze["skeleton"]["sha256"] = skel_sha
        freeze["episodes"]["schedule_sha256"] = sched_sha
        freeze_sha = _write_json(data_stage / "c15_rek8_execution_freeze.json", freeze)
        receipt = {
            "schema_version": 1,
            "status": "C15_REK8_CPU_FREEZE_WRITTEN",
            "freeze_id": FREEZE_ID,
            "freeze_sha256": freeze_sha,
            "skeleton_sha256": skel_sha,
            "schedule_sha256": sched_sha,
            "candidate_count": CANDIDATE_COUNT,
            "episode_count": EPISODE_COUNT,
            "k": K,
            "actions": EXPECTED_UNION_ACTIONS,
            "promotion_count": 78,
            "retention_count": 80,
            "authorized_generated_in_promotion": AUTHORIZED_GENERATED_COUNT,
            "binding_id": EXPECTED_BINDING_ID,
            "config_sha256": EXPECTED_CONFIG_SHA256,
            "source_sft_k8_freeze_sha256": SOURCE_FREEZE_SHA256,
            "c15_checkpoint_content_sha256": C15_CHECKPOINT_CONTENT_SHA256,
            "sampling_claim": "C15_INDEPENDENT_K8_ROUTING_SAMPLE_NOT_SEED_PAIRED_NOT_REPLAY_EQUIVALENT",
            "authorization_boundary": freeze["authorization_boundary"],
            "not_started": ["CUDA", "C30", "admission", "training", "final_holdout", "final_eval"],
        }
        receipt_sha = _write_json(evidence_stage / "cpu_freeze_receipt.json", receipt)
        hashes = {
            "data/c15_rek8_candidate_skeleton.jsonl": skel_sha,
            "data/c15_rek8_episode_schedule.jsonl": sched_sha,
            "data/c15_rek8_execution_freeze.json": freeze_sha,
            "evidence/cpu_freeze_receipt.json": receipt_sha,
        }
        _write_json(evidence_stage / "hashes.json", hashes)
        if data_dir.exists() or evidence_dir.exists():
            raise C15Rek8FreezeError("destination appeared while staging")
        os.replace(data_stage, data_dir)
        data_stage = None  # type: ignore[assignment]
        os.replace(evidence_stage, evidence_dir)
        evidence_stage = None  # type: ignore[assignment]
        return dict(sorted(hashes.items()))
    finally:
        if data_stage is not None:
            shutil.rmtree(data_stage, ignore_errors=True)
        if evidence_stage is not None:
            shutil.rmtree(evidence_stage, ignore_errors=True)


def load_c15_freeze_contract(
    freeze_path: Path | None = None,
    skeleton_path: Path | None = None,
    schedule_path: Path | None = None,
) -> FreezeContract:
    """Validate C15 re-K8 freeze (158×8) into a runtime FreezeContract."""
    freeze_path = freeze_path or (DEFAULT_DATA_DIR / "c15_rek8_execution_freeze.json")
    skeleton_path = skeleton_path or (DEFAULT_DATA_DIR / "c15_rek8_candidate_skeleton.jsonl")
    schedule_path = schedule_path or (DEFAULT_DATA_DIR / "c15_rek8_episode_schedule.jsonl")
    freeze_bytes = freeze_path.read_bytes()
    freeze_sha = _sha(freeze_bytes)
    freeze = json.loads(freeze_bytes)
    if not isinstance(freeze, dict) or _canonical(freeze) != freeze_bytes:
        raise FreezeRuntimeError("C15 freeze JSON is not canonical")
    skeleton = _read_jsonl(skeleton_path)
    schedule = _read_jsonl(schedule_path)
    reward = freeze.get("reward_v3_k8_contract", {}).get("authoritative_reward", {})
    skeleton_spec, episode_spec = freeze.get("skeleton"), freeze.get("episodes")
    if not isinstance(reward, Mapping) or not isinstance(skeleton_spec, Mapping) or not isinstance(episode_spec, Mapping):
        raise FreezeRuntimeError("C15 freeze lacks reward/skeleton/episodes")
    if reward.get("binding_id") != EXPECTED_BINDING_ID or reward.get("config_sha256") != EXPECTED_CONFIG_SHA256:
        raise FreezeRuntimeError("C15 freeze Reward-v3 identity drifted")
    skeleton_hash, schedule_hash = _file_sha(skeleton_path), _file_sha(schedule_path)
    if skeleton_spec.get("sha256") != skeleton_hash or episode_spec.get("schedule_sha256") != schedule_hash:
        raise FreezeRuntimeError("C15 freeze skeleton/schedule hash mismatch")
    if len(skeleton) != CANDIDATE_COUNT or len(schedule) != EPISODE_COUNT or episode_spec.get("k") != K:
        raise FreezeRuntimeError("C15 freeze must be exactly 158 candidates × K=8")
    candidate_ids = {row.get("prepared_candidate_id") for row in skeleton}
    if len(candidate_ids) != CANDIDATE_COUNT:
        raise FreezeRuntimeError("C15 skeleton candidate identity is malformed")
    vector = Counter(row.get("expected_terminal_action") for row in skeleton)
    if dict(vector) != EXPECTED_UNION_ACTIONS:
        raise FreezeRuntimeError("C15 skeleton action vector drifted")
    roles = Counter(row.get("panel_role") for row in skeleton)
    if dict(roles) != {PANEL_PROMOTION: 78, PANEL_RETENTION: 80}:
        raise FreezeRuntimeError("C15 panel_role counts drifted")
    _abf_zero(skeleton)
    expected_keys = {(row["prepared_candidate_id"], index) for row in skeleton for index in range(K)}
    actual_keys: set[tuple[Any, Any]] = set()
    for row in schedule:
        key = (row.get("prepared_candidate_id"), row.get("rollout_index"))
        if key in actual_keys or key not in expected_keys or row.get("status") != "K8_EPISODE_PENDING_NOT_EXECUTED":
            raise FreezeRuntimeError("C15 schedule has duplicate, extra, or malformed episode")
        actual_keys.add(key)
    if actual_keys != expected_keys or len({row.get("episode_id") for row in schedule}) != EPISODE_COUNT:
        raise FreezeRuntimeError("C15 schedule is not an exact 158 × 8 bijection")
    if freeze.get("c15_identity", {}).get("final_checkpoint_content_sha256") != C15_CHECKPOINT_CONTENT_SHA256:
        raise FreezeRuntimeError("C15 checkpoint content hash drifted in freeze")
    return FreezeContract(
        freeze_sha,
        EXPECTED_BINDING_ID,
        EXPECTED_CONFIG_SHA256,
        skeleton_hash,
        schedule_hash,
        tuple(skeleton),
        tuple(schedule),
    )


def deterministic_two_worker_partition(contract: FreezeContract) -> dict[str, tuple[str, ...]]:
    """Exact 632+632 partition by frozen schedule order (candidates stay whole)."""
    if len(contract.schedule) != EPISODE_COUNT:
        raise FreezeRuntimeError("C15 partition requires exact 1264-episode schedule")
    ordered_candidates: list[str] = []
    seen: set[str] = set()
    for row in contract.schedule:
        candidate = str(row["prepared_candidate_id"])
        if candidate not in seen:
            ordered_candidates.append(candidate)
            seen.add(candidate)
    if len(ordered_candidates) != CANDIDATE_COUNT:
        raise FreezeRuntimeError("C15 partition candidate order is not exact 158-bijection")
    mid = CANDIDATE_COUNT // 2  # 79
    shard_candidates = {
        "0": set(ordered_candidates[:mid]),
        "1": set(ordered_candidates[mid:]),
    }
    partitions: dict[str, list[str]] = {"0": [], "1": []}
    for row in contract.schedule:
        candidate = str(row["prepared_candidate_id"])
        if candidate in shard_candidates["0"]:
            partitions["0"].append(str(row["episode_id"]))
        else:
            partitions["1"].append(str(row["episode_id"]))
    if len(partitions["0"]) != WORKER_EPISODES or len(partitions["1"]) != WORKER_EPISODES:
        raise FreezeRuntimeError("C15 deterministic partition is not 632+632")
    if set(partitions["0"]) & set(partitions["1"]):
        raise FreezeRuntimeError("C15 deterministic partition overlaps")
    if set(partitions["0"]) | set(partitions["1"]) != {str(row["episode_id"]) for row in contract.schedule}:
        raise FreezeRuntimeError("C15 deterministic partition does not cover the schedule")
    return {key: tuple(value) for key, value in partitions.items()}


def cli(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write", action="store_true")
    group.add_argument("--validate", action="store_true")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--evidence-dir", type=Path, default=DEFAULT_EVIDENCE_DIR)
    args = parser.parse_args(argv)
    if args.write:
        hashes = write_freeze(args.data_dir, args.evidence_dir)
        contract = load_c15_freeze_contract(
            args.data_dir / "c15_rek8_execution_freeze.json",
            args.data_dir / "c15_rek8_candidate_skeleton.jsonl",
            args.data_dir / "c15_rek8_episode_schedule.jsonl",
        )
        partition = deterministic_two_worker_partition(contract)
        print(
            json.dumps(
                {
                    "status": "WRITTEN",
                    "hashes": hashes,
                    "freeze_sha256": contract.freeze_sha256,
                    "partition": {"0": len(partition["0"]), "1": len(partition["1"])},
                },
                sort_keys=True,
            )
        )
        return 0
    contract = load_c15_freeze_contract(
        args.data_dir / "c15_rek8_execution_freeze.json",
        args.data_dir / "c15_rek8_candidate_skeleton.jsonl",
        args.data_dir / "c15_rek8_episode_schedule.jsonl",
    )
    partition = deterministic_two_worker_partition(contract)
    print(
        json.dumps(
            {
                "status": "VALID",
                "freeze_sha256": contract.freeze_sha256,
                "skeleton_sha256": contract.skeleton_sha256,
                "schedule_sha256": contract.schedule_sha256,
                "partition": {"0": len(partition["0"]), "1": len(partition["1"])},
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
