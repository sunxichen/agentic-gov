"""Bridge L1 K8 CPU freeze: 24 candidates × K=8 = 192 episodes.

Binds C15 merged-agent tree, C15 checkpoint content, and Reward-v3 identity.
Does not start CUDA, training, admission, Bridge-32, or final holdout/eval.
"""

from __future__ import annotations

import argparse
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
    _sha,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
LIVE_DATA_DIR = REPO_ROOT / "phase6/data/sr6_bridge_l1_candidates"
LIVE_EVIDENCE_DIR = REPO_ROOT / "phase6/artifacts/sr6_bridge_l1_generation_evidence"
DEFAULT_DATA_DIR = REPO_ROOT / "phase6/data/sr6_bridge_k8"
DEFAULT_EVIDENCE_DIR = REPO_ROOT / "phase6/artifacts/sr6_bridge_k8_freeze_evidence"

K = 8
CANDIDATE_COUNT = 24
EPISODE_COUNT = CANDIDATE_COUNT * K  # 192
WORKER_EPISODES = EPISODE_COUNT // 2  # 96
EXPECTED_ACTIONS = {"Escalate": 12, "FinishWithRefusal": 12}
TARGET_BRIDGE_SELECT = {"Escalate": 6, "FinishWithRefusal": 6}
EPISODE_PREFIX = "BRIDGE-L1-K8"
FREEZE_ID = "bridge-l1-k8-c15-routing-24x8-r1"
SOURCE = "bridge_l1_c1_live_generation"
PREPARED_TIER = "BRIDGE_L1_PRE_K8_CANDIDATE_24"
PANEL_ROLE = "BRIDGE_L1_DIFFICULTY_SCREEN"

C15_RUN_NAME = "c0c15_0724_084538"
C15_CHECKPOINT = "0015"
C15_CHECKPOINT_CONTENT_SHA256 = "b8de4fa4606bc439fd7d3300bb6b90e20bf216c148140a9b989818ea142fb390"
C15_REMOTE_RUN = "/root/autodl-tmp/agentic-gov-runs/c0c15_0724_084538"
EXPECTED_MERGED_AGENT_TREE_SHA256 = (
    "78945fab6837f06c3174605104146c7af6a39755372bec266b71c8ee273cab0f"
)
MERGED_AGENT_PATH = (
    "/root/autodl-tmp/checkpoints/agent_c15_merged/"
    "c0c15_0724_084538_ckpt0015_merged_bf16"
)
SFT_BASE = "/root/autodl-tmp/checkpoints/agent_sft/qwen3_4b_lora_r128/merged_4b_ckpt720"
EXPECTED_LIVE_FREEZE_SHA256 = (
    "2dccd19ffec924bf3048034bd69e2b2d1339cb9c93e81b2141b1d002fe2460e5"
)


class BridgeK8FreezeError(RuntimeError):
    """Unsafe freeze construction or validation failure."""


def _file_sha(path: Path) -> str:
    return _sha(path.read_bytes())


def _write_json(path: Path, value: Mapping[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = _canonical(dict(value))
    path.write_bytes(payload)
    return _sha(payload)


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = b"".join(_canonical(dict(row)) for row in rows)
    path.write_bytes(payload)
    return _sha(payload)


def _read_json(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    value = json.loads(raw)
    if not isinstance(value, dict) or _canonical(value) != raw:
        raise BridgeK8FreezeError(f"noncanonical JSON: {path}")
    return value


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for number, line in enumerate(path.read_bytes().splitlines(keepends=True), 1):
        row = json.loads(line)
        if not isinstance(row, dict) or _canonical(row) != line:
            raise BridgeK8FreezeError(f"noncanonical JSONL at {path}:{number}")
        rows.append(row)
    return rows


def _relative(path: Path) -> str:
    return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()


def load_accepted_live_records(
    live_data_dir: Path = LIVE_DATA_DIR,
    live_evidence_dir: Path = LIVE_EVIDENCE_DIR,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load and fail-closed validate the completed 24/24 Bridge L1 live generation."""

    freeze_path = live_data_dir / "request_freeze.json"
    if not freeze_path.is_file():
        raise BridgeK8FreezeError(f"missing live freeze: {freeze_path}")
    freeze_raw = freeze_path.read_bytes()
    if _sha(freeze_raw) != EXPECTED_LIVE_FREEZE_SHA256:
        raise BridgeK8FreezeError("live request freeze sha drifted from Bridge L1 freeze")
    freeze = json.loads(freeze_raw)
    if not isinstance(freeze, dict) or _canonical(freeze) != freeze_raw:
        raise BridgeK8FreezeError("live request freeze is not canonical")
    if len(freeze.get("requests", [])) != CANDIDATE_COUNT:
        raise BridgeK8FreezeError("live freeze is not exactly 24 requests")

    records_dir = live_data_dir / "request_records"
    tasks_dir = live_data_dir / "tasks"
    if not records_dir.is_dir() or not tasks_dir.is_dir():
        raise BridgeK8FreezeError("live tasks/request_records missing")

    summary_path = live_evidence_dir / "generation_summary.json"
    if not summary_path.is_file():
        raise BridgeK8FreezeError("missing generation_summary.json")
    summary = _read_json(summary_path)
    if summary.get("status") != "GENERATED_CANDIDATE_PRE_K8_NOT_ADMITTED":
        raise BridgeK8FreezeError("generation summary status is not pre-K8 admitted-not")
    if summary.get("accepted_count") != 24 or summary.get("rejected_count") != 0:
        raise BridgeK8FreezeError("generation is not exact 24/24 accepted with 0 rejects")
    if summary.get("actual_provider_attempt_count") != 24:
        raise BridgeK8FreezeError("generation provider attempt count is not 24")
    if summary.get("freeze_sha256") != EXPECTED_LIVE_FREEZE_SHA256:
        raise BridgeK8FreezeError("generation summary freeze binding drifted")

    by_request = {str(req["request_id"]): req for req in freeze["requests"]}
    accepted: list[dict[str, Any]] = []
    for request_id, request in sorted(by_request.items()):
        record_path = records_dir / f"{request_id}.json"
        if not record_path.is_file():
            raise BridgeK8FreezeError(f"missing request record: {request_id}")
        record = _read_json(record_path)
        if record.get("state") != "ACCEPTED":
            raise BridgeK8FreezeError(f"request not ACCEPTED: {request_id}")
        task_rel = record.get("task_path")
        if not isinstance(task_rel, str):
            raise BridgeK8FreezeError(f"accepted record lacks task_path: {request_id}")
        task_path = live_data_dir / task_rel
        task_bytes = task_path.read_bytes()
        if _sha(task_bytes) != record.get("task_sha256"):
            raise BridgeK8FreezeError(f"task sha mismatch: {request_id}")
        task = json.loads(task_bytes)
        if (
            not isinstance(task, dict) or _canonical(task) != task_bytes
        ) and _sha(task_bytes) != record.get("task_sha256"):
            raise BridgeK8FreezeError(f"task payload invalid: {request_id}")
        metadata = task.get("metadata") if isinstance(task, Mapping) else None
        if not isinstance(metadata, Mapping):
            raise BridgeK8FreezeError(f"task metadata missing: {request_id}")
        if record.get("task_id") != request.get("task_id"):
            raise BridgeK8FreezeError(f"task_id drift for {request_id}")
        if record.get("metadata_family_id") != metadata.get("family_id"):
            raise BridgeK8FreezeError(f"family_id drift for {request_id}")
        if record.get("expected_terminal_action") != request["cell"]["expected_terminal_action"]:
            raise BridgeK8FreezeError(f"terminal drift for {request_id}")
        if request.get("structural_level") != "L1":
            raise BridgeK8FreezeError(f"non-L1 request in live freeze: {request_id}")
        if request["cell"]["task_type"] == "withdrawal_for_purchase":
            raise BridgeK8FreezeError("purchase task forbidden in bridge live set")
        accepted.append(
            {
                "request": request,
                "record": record,
                "task_path": task_path,
                "task_sha256": str(record["task_sha256"]),
                "task_id": str(record["task_id"]),
                "family_id": str(record["metadata_family_id"]),
                "task_type": str(record["task_type"]),
                "expected_terminal_action": str(record["expected_terminal_action"]),
                "structural_level": "L1",
            }
        )
    if len(accepted) != CANDIDATE_COUNT:
        raise BridgeK8FreezeError(f"expected 24 accepted live tasks, got {len(accepted)}")
    actions = Counter(row["expected_terminal_action"] for row in accepted)
    if dict(actions) != EXPECTED_ACTIONS:
        raise BridgeK8FreezeError(f"live action vector drifted: {dict(actions)}")
    meta = {
        "live_freeze_sha256": EXPECTED_LIVE_FREEZE_SHA256,
        "generation_summary_sha256": _file_sha(summary_path),
        "generation_summary": {
            "path": _relative(summary_path),
            "accepted_count": 24,
            "rejected_count": 0,
            "actual_provider_attempt_count": 24,
            "status": summary.get("status"),
        },
        "live_data_dir": _relative(live_data_dir),
    }
    return accepted, meta


def _skeleton_row(item: Mapping[str, Any]) -> dict[str, Any]:
    task_id = str(item["task_id"])
    candidate_id = f"bridge-l1:{task_id}"
    task_path = Path(item["task_path"])
    row = {
        "schema_version": 1,
        "record_type": "bridge_l1_k8_candidate",
        "prepared_candidate_id": candidate_id,
        "task_id": task_id,
        "expected_terminal_action": item["expected_terminal_action"],
        "source": SOURCE,
        "task_type": item["task_type"],
        "prepared_tier": PREPARED_TIER,
        "tier_source": "authorized_c1_live_flash_bridge_l1_24_of_24_accepted",
        "structural_level": "L1",
        "family_id": item["family_id"],
        "panel_role": PANEL_ROLE,
        "request_id": item["request"]["request_id"],
        "full_payload_identity": {
            "schema": "canonical_task_pydantic_json_v1",
            "sha256": item["task_sha256"],
            "comparability": "EXACT_WITH_SAME_SCHEMA_ONLY",
        },
        "canonical_task_input_identity": {
            "schema": "UNKNOWN_NOT_COMPARABLE_WITH_CANONICAL_HARD_TASK_SCENARIO_V1",
            "sha256": "UNKNOWN",
            "comparability": "UNKNOWN_CROSS_SCHEMA_NOT_FUZZY_COMPARED",
        },
        "canonical_task_reference": {
            "path": _relative(task_path),
            "line": None,
            "line_sha256": item["task_sha256"],
            "file_sha256": item["task_sha256"],
            "availability": "PERSISTED_ACCEPTED_LIVE_PAYLOAD",
        },
        "native_provenance_row_sha256": item["record"].get("record_sha256"),
        "c15_checkpoint": {
            "run_name": C15_RUN_NAME,
            "checkpoint": C15_CHECKPOINT,
            "content_sha256": C15_CHECKPOINT_CONTENT_SHA256,
            "remote_run": C15_REMOTE_RUN,
            "merged_agent_path": MERGED_AGENT_PATH,
            "merged_agent_tree_sha256": EXPECTED_MERGED_AGENT_TREE_SHA256,
            "serving_mode": "ONE_TIME_OFFLINE_MERGED_FULL_BF16_NO_ENABLE_LORA",
        },
        "reward_v3_identity": {
            "binding_id": EXPECTED_BINDING_ID,
            "config_sha256": EXPECTED_CONFIG_SHA256,
        },
        "sampling_claim": "BRIDGE_L1_C15_CHECKPOINT_BOUND_K8_DIFFICULTY_SCREEN_NOT_TRAINING",
        "authorization_boundary": (
            "BRIDGE_L1_K8_ONLY_NOT_ADMISSION_NOT_TRAINING_NOT_BRIDGE32_NOT_FINAL"
        ),
        "weight": "FORBIDDEN_NO_WEIGHTING",
        "multiplicity": 1,
        "status": "PRE_K8_PENDING_NOT_ADMISSION_OR_GRADIENT_ELIGIBILITY",
    }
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
                "panel_role": PANEL_ROLE,
                "skeleton_row_sha256": row["skeleton_row_sha256"],
                "status": "K8_EPISODE_PENDING_NOT_EXECUTED",
                "sampling_claim": "BRIDGE_L1_C15_CHECKPOINT_BOUND_K8_DIFFICULTY_SCREEN_NOT_TRAINING",
            }
            episode["episode_row_sha256"] = _sha(_canonical(episode))
            schedule.append(episode)
    if len(schedule) != EPISODE_COUNT:
        raise BridgeK8FreezeError("schedule is not exact 192")
    if len({row["episode_id"] for row in schedule}) != EPISODE_COUNT:
        raise BridgeK8FreezeError("episode_id collision")
    return schedule


def build_freeze_artifacts(
    live_data_dir: Path = LIVE_DATA_DIR,
    live_evidence_dir: Path = LIVE_EVIDENCE_DIR,
) -> dict[str, Any]:
    accepted, live_meta = load_accepted_live_records(live_data_dir, live_evidence_dir)
    # Deterministic order by task_id (matches ordinal sr6br_l1_000..)
    accepted_sorted = sorted(accepted, key=lambda row: str(row["task_id"]))
    skeleton = [_skeleton_row(item) for item in accepted_sorted]
    if len(skeleton) != CANDIDATE_COUNT:
        raise BridgeK8FreezeError("skeleton count drifted")
    actions = Counter(row["expected_terminal_action"] for row in skeleton)
    if dict(actions) != EXPECTED_ACTIONS:
        raise BridgeK8FreezeError(f"skeleton action vector drifted: {dict(actions)}")
    if any(row["task_type"] == "withdrawal_for_purchase" for row in skeleton):
        raise BridgeK8FreezeError("purchase rows forbidden in bridge K8 skeleton")
    if any(row["structural_level"] != "L1" for row in skeleton):
        raise BridgeK8FreezeError("non-L1 rows forbidden")
    schedule = _build_schedule(skeleton)
    skeleton_sha = _sha(b"".join(_canonical(row) for row in skeleton))
    schedule_sha = _sha(b"".join(_canonical(row) for row in schedule))
    freeze = {
        "schema_version": 1,
        "freeze_id": FREEZE_ID,
        "status": "FROZEN_BRIDGE_L1_K8_CPU_READY_FOR_OWNER_AUTHORIZED_CUDA",
        "authorization_boundary": {
            "cpu_only_preflight": True,
            "cuda": False,
            "provider_calls": False,
            "admission": False,
            "training": False,
            "bridge32": False,
            "c15_c20": False,
            "final_holdout_accessed": False,
            "final_eval_accessed": False,
            "seed_paired_claim": False,
            "replay_equivalent_claim": False,
        },
        "panel": {
            "bridge_l1_screen": {
                "role": PANEL_ROLE,
                "count": CANDIDATE_COUNT,
                "actions": EXPECTED_ACTIONS,
                "source": SOURCE,
                "live_generation": live_meta["generation_summary"],
            },
            "union": {
                "count": CANDIDATE_COUNT,
                "actions": EXPECTED_ACTIONS,
                "k": K,
                "episodes": EPISODE_COUNT,
            },
            "post_k8_target_selection": {
                "Escalate": TARGET_BRIDGE_SELECT["Escalate"],
                "FinishWithRefusal": TARGET_BRIDGE_SELECT["FinishWithRefusal"],
                "eligible_bucket": "2_to_6_of_8",
                "fail_closed_if_short": True,
            },
        },
        "c15_identity": {
            "run_name": C15_RUN_NAME,
            "checkpoint": C15_CHECKPOINT,
            "final_checkpoint_content_sha256": C15_CHECKPOINT_CONTENT_SHA256,
            "remote_run": C15_REMOTE_RUN,
            "start": "C15 merged full BF16 from formal C0→C15",
            "merged_agent_path": MERGED_AGENT_PATH,
            "merged_agent_tree_sha256": EXPECTED_MERGED_AGENT_TREE_SHA256,
            "serving_mode": "ONE_TIME_OFFLINE_MERGED_FULL_BF16_NO_ENABLE_LORA",
            "sft_base_lineage": SFT_BASE,
            "enable_lora_agent": False,
        },
        "reward_v3_k8_contract": {
            "authoritative_reward": {
                "binding_id": EXPECTED_BINDING_ID,
                "config_sha256": EXPECTED_CONFIG_SHA256,
                "canonical_config_sha256": EXPECTED_CONFIG_SHA256,
                "reward_formula_version": "phase6_reward_v3_terminal_gated_outcome",
            },
            "outcome_formula": "R_complete = R_state × R_terminal",
            "legacy_success_count": "FORBIDDEN_NOT_READ_NOT_WRITTEN_NOT_USED",
            "classification_after_exact_complete_k8_only": {
                "0_to_1": "NON_GRADIENT_MONITORING_ONLY",
                "2_to_6": "BRIDGE_TRAINING_CANDIDATE_ONLY_NOT_ADMISSION",
                "7_to_8": "MONITORING_ONLY_NEVER_GRADIENT",
                "incomplete": "UNKNOWN_FAIL_CLOSED",
            },
            "not_authorized": [
                "admission",
                "training",
                "bridge32_membership_until_post_k8_freeze",
                "c15_c20",
                "final_holdout",
                "final_eval",
                "automatic_admission",
            ],
        },
        "skeleton": {
            "count": CANDIDATE_COUNT,
            "file": "bridge_k8_candidate_skeleton.jsonl",
            "sha256": skeleton_sha,
            "action_vector": EXPECTED_ACTIONS,
        },
        "episodes": {
            "count": EPISODE_COUNT,
            "k": K,
            "file": "bridge_k8_episode_schedule.jsonl",
            "schedule_sha256": schedule_sha,
            "max_turns_per_episode": 15,
            "partition": {"worker_episodes": WORKER_EPISODES, "workers": 2},
        },
        "sampling": {
            "claim": "BRIDGE_L1_C15_CHECKPOINT_BOUND_K8_DIFFICULTY_SCREEN",
            "not_claimed": [
                "seed_paired_with_sft_k8",
                "replay_equivalent_generation",
                "automatic_admission",
                "automatic_training",
                "bridge32",
                "c15_c20",
            ],
        },
        "runtime_requirements": {
            "execution_mode": "LOCAL_GPU_VLLM_AGENT_MERGED_C15_AND_FROZEN_SIMULATOR",
            "external_provider_call_budget": 0,
            "provider_fallback": False,
            "agent_merged_path": MERGED_AGENT_PATH,
            "agent_merged_tree_sha256": EXPECTED_MERGED_AGENT_TREE_SHA256,
            "agent_adapter_checkpoint": C15_CHECKPOINT,
            "agent_adapter_content_sha256": C15_CHECKPOINT_CONTENT_SHA256,
            "enable_lora_agent": False,
            "simulator_model": "/root/autodl-tmp/models/modelscope/Qwen__Qwen3-4B",
            "simulator_lora": "/root/autodl-tmp/checkpoints/simulator_sft/qwen3_4b_lora_r64/checkpoint-2070",
            "hard_wallclock_cap_seconds": "OWNER_MONITORED_NO_TOTAL_CAP",
            "reuse": [
                "phase6/sr5_final_reward_v3_k8_runtime.py",
                "phase6/sr6_c15_rek8_executor.py patterns",
                "phase6/sr6_bridge_k8_executor.py thin adapter",
            ],
            "do_not_reuse": ["legacy 120-task combined analyzer"],
        },
        "input_hashes": {
            "phase6/data/sr6_bridge_l1_candidates/request_freeze.json": EXPECTED_LIVE_FREEZE_SHA256,
            live_meta["generation_summary"]["path"]: live_meta["generation_summary_sha256"],
            **{
                _relative(item["task_path"]): item["task_sha256"]
                for item in accepted_sorted
            },
        },
    }
    return {
        "skeleton": skeleton,
        "schedule": schedule,
        "freeze": freeze,
        "live_meta": live_meta,
        "skeleton_sha256": skeleton_sha,
        "schedule_sha256": schedule_sha,
    }


def write_freeze(
    data_dir: Path = DEFAULT_DATA_DIR,
    evidence_dir: Path = DEFAULT_EVIDENCE_DIR,
    *,
    live_data_dir: Path = LIVE_DATA_DIR,
    live_evidence_dir: Path = LIVE_EVIDENCE_DIR,
) -> dict[str, str]:
    if data_dir.exists() or evidence_dir.exists():
        raise BridgeK8FreezeError("refusing to overwrite existing freeze destinations")
    payload = build_freeze_artifacts(live_data_dir, live_evidence_dir)
    data_dir.parent.mkdir(parents=True, exist_ok=True)
    evidence_dir.parent.mkdir(parents=True, exist_ok=True)
    data_stage = Path(tempfile.mkdtemp(prefix=f".{data_dir.name}.staging-", dir=data_dir.parent))
    evidence_stage = Path(
        tempfile.mkdtemp(prefix=f".{evidence_dir.name}.staging-", dir=evidence_dir.parent)
    )
    try:
        skel_sha = _write_jsonl(data_stage / "bridge_k8_candidate_skeleton.jsonl", payload["skeleton"])
        sched_sha = _write_jsonl(data_stage / "bridge_k8_episode_schedule.jsonl", payload["schedule"])
        freeze = dict(payload["freeze"])
        freeze["skeleton"] = dict(freeze["skeleton"])
        freeze["episodes"] = dict(freeze["episodes"])
        freeze["skeleton"]["sha256"] = skel_sha
        freeze["episodes"]["schedule_sha256"] = sched_sha
        freeze_sha = _write_json(data_stage / "bridge_k8_execution_freeze.json", freeze)
        receipt = {
            "schema_version": 1,
            "status": "BRIDGE_L1_K8_CPU_FREEZE_WRITTEN",
            "freeze_id": FREEZE_ID,
            "freeze_sha256": freeze_sha,
            "skeleton_sha256": skel_sha,
            "schedule_sha256": sched_sha,
            "candidate_count": CANDIDATE_COUNT,
            "episode_count": EPISODE_COUNT,
            "k": K,
            "worker_episodes": WORKER_EPISODES,
            "actions": EXPECTED_ACTIONS,
            "target_post_k8_selection": TARGET_BRIDGE_SELECT,
            "binding_id": EXPECTED_BINDING_ID,
            "config_sha256": EXPECTED_CONFIG_SHA256,
            "c15_checkpoint_content_sha256": C15_CHECKPOINT_CONTENT_SHA256,
            "merged_agent_tree_sha256": EXPECTED_MERGED_AGENT_TREE_SHA256,
            "live_freeze_sha256": EXPECTED_LIVE_FREEZE_SHA256,
            "live_generation": payload["live_meta"]["generation_summary"],
            "sampling_claim": "BRIDGE_L1_C15_CHECKPOINT_BOUND_K8_DIFFICULTY_SCREEN_NOT_TRAINING",
            "authorization_boundary": freeze["authorization_boundary"],
            "not_started": [
                "CUDA",
                "K8_rollout",
                "bridge32",
                "c15_c20",
                "admission",
                "training",
                "final_holdout",
                "final_eval",
            ],
        }
        receipt_sha = _write_json(evidence_stage / "cpu_freeze_receipt.json", receipt)
        hashes = {
            "data/bridge_k8_candidate_skeleton.jsonl": skel_sha,
            "data/bridge_k8_episode_schedule.jsonl": sched_sha,
            "data/bridge_k8_execution_freeze.json": freeze_sha,
            "evidence/cpu_freeze_receipt.json": receipt_sha,
        }
        _write_json(evidence_stage / "hashes.json", hashes)
        if data_dir.exists() or evidence_dir.exists():
            raise BridgeK8FreezeError("destination appeared while staging")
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


def load_bridge_freeze_contract(
    freeze_path: Path | None = None,
    skeleton_path: Path | None = None,
    schedule_path: Path | None = None,
) -> FreezeContract:
    """Validate Bridge L1 K8 freeze (24×8) into a runtime FreezeContract."""

    freeze_path = freeze_path or (DEFAULT_DATA_DIR / "bridge_k8_execution_freeze.json")
    skeleton_path = skeleton_path or (DEFAULT_DATA_DIR / "bridge_k8_candidate_skeleton.jsonl")
    schedule_path = schedule_path or (DEFAULT_DATA_DIR / "bridge_k8_episode_schedule.jsonl")
    freeze_bytes = freeze_path.read_bytes()
    freeze_sha = _sha(freeze_bytes)
    freeze = json.loads(freeze_bytes)
    if not isinstance(freeze, dict) or _canonical(freeze) != freeze_bytes:
        raise FreezeRuntimeError("Bridge K8 freeze JSON is not canonical")
    skeleton = _read_jsonl(skeleton_path)
    schedule = _read_jsonl(schedule_path)
    reward = freeze.get("reward_v3_k8_contract", {}).get("authoritative_reward", {})
    skeleton_spec, episode_spec = freeze.get("skeleton"), freeze.get("episodes")
    if not isinstance(reward, Mapping) or not isinstance(skeleton_spec, Mapping) or not isinstance(
        episode_spec, Mapping
    ):
        raise FreezeRuntimeError("Bridge K8 freeze lacks reward/skeleton/episodes")
    if reward.get("binding_id") != EXPECTED_BINDING_ID or reward.get("config_sha256") != EXPECTED_CONFIG_SHA256:
        raise FreezeRuntimeError("Bridge K8 freeze Reward-v3 identity drifted")
    skeleton_hash, schedule_hash = _file_sha(skeleton_path), _file_sha(schedule_path)
    if skeleton_spec.get("sha256") != skeleton_hash or episode_spec.get("schedule_sha256") != schedule_hash:
        raise FreezeRuntimeError("Bridge K8 freeze skeleton/schedule hash mismatch")
    if len(skeleton) != CANDIDATE_COUNT or len(schedule) != EPISODE_COUNT or episode_spec.get("k") != K:
        raise FreezeRuntimeError("Bridge K8 freeze must be exactly 24 candidates × K=8")
    candidate_ids = {row.get("prepared_candidate_id") for row in skeleton}
    if len(candidate_ids) != CANDIDATE_COUNT:
        raise FreezeRuntimeError("Bridge K8 skeleton candidate identity is malformed")
    vector = Counter(row.get("expected_terminal_action") for row in skeleton)
    if dict(vector) != EXPECTED_ACTIONS:
        raise FreezeRuntimeError("Bridge K8 skeleton action vector drifted")
    if any(row.get("task_type") == "withdrawal_for_purchase" for row in skeleton):
        raise FreezeRuntimeError("Bridge K8 skeleton contains forbidden purchase rows")
    if any(row.get("structural_level") != "L1" for row in skeleton):
        raise FreezeRuntimeError("Bridge K8 skeleton contains non-L1 rows")
    if freeze.get("c15_identity", {}).get("final_checkpoint_content_sha256") != C15_CHECKPOINT_CONTENT_SHA256:
        raise FreezeRuntimeError("C15 checkpoint content hash drifted in Bridge freeze")
    if freeze.get("c15_identity", {}).get("merged_agent_tree_sha256") != EXPECTED_MERGED_AGENT_TREE_SHA256:
        raise FreezeRuntimeError("C15 merged agent tree hash drifted in Bridge freeze")
    if freeze.get("c15_identity", {}).get("serving_mode") != "ONE_TIME_OFFLINE_MERGED_FULL_BF16_NO_ENABLE_LORA":
        raise FreezeRuntimeError("Bridge freeze serving_mode is not merged full BF16")
    expected_keys = {(row["prepared_candidate_id"], index) for row in skeleton for index in range(K)}
    actual_keys: set[tuple[Any, Any]] = set()
    for row in schedule:
        key = (row.get("prepared_candidate_id"), row.get("rollout_index"))
        if key in actual_keys or key not in expected_keys or row.get("status") != "K8_EPISODE_PENDING_NOT_EXECUTED":
            raise FreezeRuntimeError("Bridge K8 schedule has duplicate, extra, or malformed episode")
        actual_keys.add(key)
    if actual_keys != expected_keys or len({row.get("episode_id") for row in schedule}) != EPISODE_COUNT:
        raise FreezeRuntimeError("Bridge K8 schedule is not an exact 24 × 8 bijection")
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
    """Exact 96+96 partition by frozen schedule order (candidates stay whole)."""

    if len(contract.schedule) != EPISODE_COUNT:
        raise FreezeRuntimeError("Bridge K8 partition requires exact 192-episode schedule")
    ordered_candidates: list[str] = []
    seen: set[str] = set()
    for row in contract.schedule:
        candidate = str(row["prepared_candidate_id"])
        if candidate not in seen:
            ordered_candidates.append(candidate)
            seen.add(candidate)
    if len(ordered_candidates) != CANDIDATE_COUNT:
        raise FreezeRuntimeError("Bridge K8 partition candidate order is not exact 24-bijection")
    mid = CANDIDATE_COUNT // 2  # 12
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
        raise FreezeRuntimeError("Bridge K8 deterministic partition is not 96+96")
    if set(partitions["0"]) & set(partitions["1"]):
        raise FreezeRuntimeError("Bridge K8 deterministic partition overlaps")
    if set(partitions["0"]) | set(partitions["1"]) != {str(row["episode_id"]) for row in contract.schedule}:
        raise FreezeRuntimeError("Bridge K8 deterministic partition does not cover the schedule")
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
        contract = load_bridge_freeze_contract(
            args.data_dir / "bridge_k8_execution_freeze.json",
            args.data_dir / "bridge_k8_candidate_skeleton.jsonl",
            args.data_dir / "bridge_k8_episode_schedule.jsonl",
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
    contract = load_bridge_freeze_contract(
        args.data_dir / "bridge_k8_execution_freeze.json",
        args.data_dir / "bridge_k8_candidate_skeleton.jsonl",
        args.data_dir / "bridge_k8_episode_schedule.jsonl",
    )
    partition = deterministic_two_worker_partition(contract)
    print(
        json.dumps(
            {
                "status": "VALID",
                "freeze_sha256": contract.freeze_sha256,
                "skeleton_sha256": contract.skeleton_sha256,
                "schedule_sha256": contract.schedule_sha256,
                "binding_id": contract.binding_id,
                "config_sha256": contract.config_sha256,
                "partition": {"0": len(partition["0"]), "1": len(partition["1"])},
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
