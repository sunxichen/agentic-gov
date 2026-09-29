"""Manifest-bound additive P4-T3/T6 executor for the T5 diagnostic K8.

This module is the runtime authority for the already-materialized T5 handoff.
It owns only C15-FWRP2 treatment execution: 24 gradient-authorized Bridge-L1
candidates, K=8, treatment-only, and exactly 192 episode rows.  Static receipt,
manifest, packet, schedule, path, tree, budget, and environment gates run before
any backend import.  CUDA, model loading, inference, providers, training, and
formal evaluation are never performed by CPU preflight or dry-run commands.
"""

from __future__ import annotations

import argparse
import asyncio
import ctypes
import fcntl
import hashlib
import json
import os
import secrets
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from phase6 import plan030_p4_t5_diagnostic_k8_preflight as t5
from phase6.sr5_final_reward_v3_k8_runtime import (
    EXPECTED_BINDING_ID as _EXPECTED_BINDING_ID,
)
from phase6.sr5_final_reward_v3_k8_runtime import (
    OWNER_MONITORED_NO_TOTAL_CAP,
    _atomic_write,
    load_resumable_pairs,
    run_freeze_bound_k8_adapter,
    runtime_code_sha256,
    validate_execution_identity,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
EVIDENCE_ROOT = REPO_ROOT / "phase6/artifacts/plan030_p4_t5_diagnostic_k8_evidence"
DEFAULT_OWNER_RECEIPT = EVIDENCE_ROOT / "diagnostic_k8_owner_receipt.json"
DEFAULT_RUNTIME_MANIFEST = EVIDENCE_ROOT / "runtime_manifest.json"
DEFAULT_SIMULATOR_REBIND_RECEIPT = EVIDENCE_ROOT / "diagnostic_k8_simulator_rebind_receipt.json"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "phase6/artifacts/plan030_p4_t5_runtime_output"
DEFAULT_DATA_DIR = REPO_ROOT / "phase6/data/sr6_bridge_k8"
DEFAULT_SCHEDULE = DEFAULT_DATA_DIR / "bridge_k8_episode_schedule.jsonl"


# These are copied from the completed T5 handoff and are independently checked
# against the receipt/manifest.  They are not imported from either legacy
# executor or the legacy P4 launcher.
def _materialized_evidence_sha256(field: str) -> str:
    evidence_hashes = EVIDENCE_ROOT / "evidence_hashes.json"
    if not evidence_hashes.is_file():
        return ""
    try:
        payload = json.loads(evidence_hashes.read_bytes())
    except (OSError, json.JSONDecodeError):
        return ""
    value = payload.get(field)
    return value if isinstance(value, str) else ""


T5_OWNER_RECEIPT_SHA256 = _materialized_evidence_sha256("owner_receipt_sha256")
T5_RUNTIME_MANIFEST_SHA256 = _materialized_evidence_sha256("manifest_sha256")
T5_SIMULATOR_REBIND_RECEIPT_SHA256 = _materialized_evidence_sha256(
    "simulator_rebind_receipt_sha256"
)
FWRP2_CHECKPOINT_PATH = t5.REMOTE_TREATMENT_PATH
FWRP2_TREE_SHA256 = t5.C15_FWRP2_TREE_SHA256
FWRP2_REMOTE_HOST = "autodl-container-7a464891ed-4ec95147"
FWRP2_SOURCE_GIT_HEAD = "0632e4282d50bf60155dfac98cf9b6af0068d6a9"
BRIDGE_FREEZE_SHA256 = t5.BRIDGE_FREEZE_SHA256
CANDIDATE_REQUEST_FREEZE_SHA256 = t5.CANDIDATE_REQUEST_FREEZE_SHA256
SCHEDULE_SHA256 = t5.SCHEDULE_SHA256
SCHEDULE_ROWS = t5.SCHEDULE_ROWS
CANDIDATE_COUNT = t5.CANDIDATE_COUNT
K = t5.K
WORKER_EPISODES = 96
T5_DIAGNOSTIC_SCOPE = t5.T5_DIAGNOSTIC_SCOPE
FROZEN_SIMULATOR = t5.FROZEN_SIMULATOR
FROZEN_REWARD = t5.FROZEN_REWARD

# Runtime paths are authoritative only because they are also checked against the
# frozen T5 packet/manifest contract below.
SIMULATOR_MODEL_PATH = "/root/autodl-tmp/models/modelscope/Qwen__Qwen3-4B"
SIMULATOR_LORA_PATH = "/root/autodl-tmp/checkpoints/simulator_sft/qwen3_4b_lora_r64/checkpoint-2070"
STREAM1_PATH = "/root/autodl-tmp/data/stream1_v1.0/stream1_final"

OWNER_APPROVAL_ENV = "PLAN030_P4_T5_DIAGNOSTIC_K8_OWNER_APPROVAL"
LIVE_EXECUTION_ENV = "PLAN030_P4_T5_DIAGNOSTIC_K8_LIVE_EXECUTION"
MODULE_NAME = "phase6.plan030_p4_t6_fwrp2_executor"
EXPECTED_BINDING_ID = _EXPECTED_BINDING_ID
GPU_LOCK_PATH = Path("/tmp/plan030-p4-t5-diagnostic-k8-gpu.lock")
GPU_LEASE_PATH = Path("/tmp/plan030-p4-t5-diagnostic-k8-gpu.lease.json")
GPU_RESIDUAL_MEMORY_TOLERANCE_MIB = 1.0
_GPU_LOCK_HANDLE: Any | None = None


class Fwrp2ExecutorError(RuntimeError):
    """A FWRP2 static identity, safety, or runtime lifecycle gate failed."""


def canonical(value: Any) -> bytes:
    return (
        json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        + "\n"
    ).encode("utf-8")


def _sha_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha_file(path: Path) -> str:
    if not path.is_file() or path.is_symlink():
        raise Fwrp2ExecutorError(f"regular file required: {path}")
    return _sha_bytes(path.read_bytes())


def _is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(char in "0123456789abcdef" for char in value)
    )


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise Fwrp2ExecutorError(message)


def _resolve_repo_bound_path(value: str) -> Path:
    path = Path(value)
    return (REPO_ROOT / path if not path.is_absolute() else path).resolve()


def _read_jsonl(path: Path, label: str) -> list[dict[str, Any]]:
    _require(path.is_file() and not path.is_symlink(), f"{label} missing or symlink: {path}")
    rows: list[dict[str, Any]] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        _require(bool(line.strip()), f"blank {label} row: {number}")
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise Fwrp2ExecutorError(f"invalid {label} row: {number}") from exc
        _require(isinstance(value, dict), f"{label} row must be an object: {number}")
        assert isinstance(value, dict)
        rows.append(value)
    return rows


def _checkpoint_tree_sha256(root: Path) -> str:
    _require(root.is_dir() and not root.is_symlink(), f"checkpoint tree missing: {root}")
    records: list[str] = []
    for path in sorted(root.rglob("*"), key=lambda item: item.as_posix()):
        _require(not path.is_symlink(), f"checkpoint tree contains symlink: {path}")
        if path.is_file():
            relative = path.relative_to(root).as_posix()
            if any(part.startswith(".") for part in Path(relative).parts):
                continue
            records.append(f"{relative}\0{_sha_file(path)}\n")
    _require(bool(records), f"checkpoint tree has no regular files: {root}")
    return _sha_bytes("".join(records).encode("utf-8"))


@dataclass(frozen=True, slots=True)
class Fwrp2Contract:
    """Exact T5 packet/schedule interpretation used by the generic runner."""

    freeze_sha256: str
    binding_id: str
    config_sha256: str
    skeleton_sha256: str
    schedule_sha256: str
    skeleton: tuple[dict[str, Any], ...]
    schedule: tuple[dict[str, Any], ...]
    diagnostic_scope: dict[str, Any]

    @property
    def schedule_by_id(self) -> dict[str, dict[str, Any]]:
        return {str(row["episode_id"]): row for row in self.schedule}


def _validate_schedule_rows(rows: Sequence[Mapping[str, Any]]) -> None:
    _require(len(rows) == SCHEDULE_ROWS, "FWRP2 schedule must contain exactly 192 rows")
    task_ids: set[str] = set()
    keys: set[tuple[str, int]] = set()
    for row in rows:
        row_text = json.dumps(dict(row), ensure_ascii=False, sort_keys=True).lower()
        _require("probe48" not in row_text, "probe48 eval-only row is forbidden")
        _require("absdel32" not in row_text, "absdel32 eval-only row is forbidden")
        task_id = row.get("task_id")
        rollout_index = row.get("rollout_index")
        _require(
            isinstance(task_id, str) and task_id.startswith("sr6br_l1_"), "FWRP2 task scope drift"
        )
        assert isinstance(task_id, str)
        _require(
            isinstance(rollout_index, int) and 0 <= rollout_index < K, "FWRP2 rollout index drift"
        )
        assert isinstance(rollout_index, int)
        _require(
            row.get("panel_role") == "BRIDGE_L1_DIFFICULTY_SCREEN",
            "FWRP2 panel role drift",
        )
        _require(
            row.get("sampling_claim")
            == "BRIDGE_L1_C15_CHECKPOINT_BOUND_K8_DIFFICULTY_SCREEN_NOT_TRAINING",
            "FWRP2 sampling claim drift",
        )
        _require(
            row.get("status") == "K8_EPISODE_PENDING_NOT_EXECUTED",
            "FWRP2 schedule already executed",
        )
        key = (task_id, rollout_index)
        _require(key not in keys, "FWRP2 schedule has duplicate candidate replicate")
        keys.add(key)
        task_ids.add(task_id)
    _require(len(task_ids) == CANDIDATE_COUNT, "FWRP2 schedule candidate count drift")
    _require(
        all(sum(1 for row in rows if row.get("task_id") == task_id) == K for task_id in task_ids),
        "FWRP2 schedule is not exact K8 per task",
    )


def load_fwrp2_contract(
    *,
    packet_path: Path = t5.DEFAULT_PACKET_PATH,
    amendment_path: Path = t5.DEFAULT_AMENDMENT_PATH,
    schedule_path: Path = DEFAULT_SCHEDULE,
) -> Fwrp2Contract:
    """Validate the frozen T5 packet and construct a treatment-only contract."""

    packet = t5.validate_frozen_packet(
        packet_path=packet_path,
        amendment_path=amendment_path,
        schedule_path=schedule_path,
    )
    rows = _read_jsonl(schedule_path, "FWRP2 schedule")
    _require(_sha_file(schedule_path) == SCHEDULE_SHA256, "FWRP2 schedule SHA drift")
    _validate_schedule_rows(rows)
    expected_ids = set(packet["candidates"]["task_ids"])
    _require(
        {str(row["task_id"]) for row in rows} == expected_ids, "FWRP2 candidate task IDs drift"
    )
    skeleton = tuple({"prepared_candidate_id": task_id} for task_id in sorted(expected_ids))
    return Fwrp2Contract(
        freeze_sha256=BRIDGE_FREEZE_SHA256,
        binding_id=EXPECTED_BINDING_ID,
        config_sha256=FROZEN_REWARD["config_sha256"],
        skeleton_sha256=CANDIDATE_REQUEST_FREEZE_SHA256,
        schedule_sha256=SCHEDULE_SHA256,
        skeleton=skeleton,
        schedule=tuple(dict(row) for row in rows),
        diagnostic_scope=dict(T5_DIAGNOSTIC_SCOPE),
    )


def partition_fwrp2_workers(contract: Fwrp2Contract) -> dict[str, tuple[str, ...]]:
    """Partition frozen candidate order into exactly 96+96 episode IDs."""

    ordered: list[str] = []
    seen: set[str] = set()
    for row in contract.schedule:
        candidate = str(row["task_id"])
        if candidate not in seen:
            ordered.append(candidate)
            seen.add(candidate)
    _require(len(ordered) == CANDIDATE_COUNT, "FWRP2 partition candidate count drift")
    halves = {"0": set(ordered[: CANDIDATE_COUNT // 2]), "1": set(ordered[CANDIDATE_COUNT // 2 :])}
    result: dict[str, list[str]] = {"0": [], "1": []}
    for row in contract.schedule:
        task_id = str(row["task_id"])
        episode_id = str(row["episode_id"])
        shard = "0" if task_id in halves["0"] else "1"
        result[shard].append(episode_id)
    _require(len(result["0"]) == WORKER_EPISODES, "FWRP2 worker 0 must contain 96 episodes")
    _require(len(result["1"]) == WORKER_EPISODES, "FWRP2 worker 1 must contain 96 episodes")
    _require(not (set(result["0"]) & set(result["1"])), "FWRP2 worker partitions overlap")
    return {key: tuple(value) for key, value in result.items()}


def validate_checkpoint_binding(
    checkpoint_path: Path,
    *,
    observed_tree_sha256: str | None = None,
) -> dict[str, str]:
    """Require the exact merged treatment path and accepted tree identity."""

    _require(str(checkpoint_path) == FWRP2_CHECKPOINT_PATH, "FWRP2 checkpoint path is not exact")
    observed = observed_tree_sha256 or _checkpoint_tree_sha256(checkpoint_path)
    _require(observed == FWRP2_TREE_SHA256, "FWRP2 checkpoint tree is not exact")
    return {"path": FWRP2_CHECKPOINT_PATH, "tree_sha256": observed}


def _derive_wallclock_budget_gate(
    receipt: Mapping[str, Any], manifest: Mapping[str, Any]
) -> dict[str, Any]:
    """Derive only the existing no-total-cap constraint; never invent seconds."""

    for payload in (receipt, manifest):
        claimed = payload.get("hard_wallclock_cap_seconds")
        _require(
            claimed is None or claimed == OWNER_MONITORED_NO_TOTAL_CAP,
            "receipt-bound wall-clock constraint drift",
        )
    _require(manifest.get("max_cuda_sessions") == 1, "FWRP2 CUDA session ceiling drift")
    _require(manifest.get("external_provider_call_budget") == 0, "FWRP2 provider budget drift")
    return {
        "wallclock_constraint": OWNER_MONITORED_NO_TOTAL_CAP,
        "wallclock_constraint_source": "derived_from_absence_of_numeric_cap_in_bound_receipt_and_manifest",
        "max_cuda_sessions": 1,
        "external_provider_call_budget": 0,
    }


def validate_simulator_rebind_receipt(
    *,
    receipt_path: Path,
    receipt_sha256: str,
    manifest_path: Path,
    manifest_sha256: str,
    original_owner_receipt_sha256: str,
) -> dict[str, Any]:
    """Validate the additive owner decision that changes only simulator-base identity."""

    _require(_sha_file(receipt_path) == receipt_sha256, "simulator rebind receipt SHA mismatch")
    payload = json.loads(receipt_path.read_bytes())
    _require(
        payload.get("document_type") == "PLAN030_P4_T5_SIMULATOR_REBIND_OWNER_RECEIPT",
        "simulator rebind receipt document type drift",
    )
    _require(payload.get("execution_started") is False, "simulator rebind receipt execution drift")
    _require(payload.get("provider_calls") == 0, "simulator rebind receipt provider drift")
    _require(payload.get("training") is False, "simulator rebind receipt training drift")
    _require(payload.get("formal_eval") is False, "simulator rebind receipt formal-eval drift")
    _require(payload.get("bridge32_freeze") is False, "simulator rebind receipt Bridge-32 drift")
    _require(payload.get("diagnostic_scope") == T5_DIAGNOSTIC_SCOPE, "simulator rebind scope drift")
    _require(payload.get("previous_simulator") == FROZEN_SIMULATOR, "simulator rebind source drift")
    effective = payload.get("effective_simulator")
    _require(isinstance(effective, Mapping), "simulator rebind effective identity missing")
    assert isinstance(effective, Mapping)
    _require(_is_sha256(effective.get("model_tree_sha256")), "simulator rebind base hash missing")
    _require(
        effective.get("model_tree_sha256") != FROZEN_SIMULATOR["model_tree_sha256"],
        "simulator rebind is not a rebind",
    )
    _require(
        effective.get("lora_tree_sha256") == FROZEN_SIMULATOR["lora_tree_sha256"],
        "simulator rebind LoRA drift",
    )
    _require(
        effective.get("tokenizer_tree_sha256") == FROZEN_SIMULATOR["tokenizer_tree_sha256"],
        "simulator rebind tokenizer drift",
    )
    _require(
        effective.get("stream1_tree_sha256") == FROZEN_SIMULATOR["stream1_tree_sha256"],
        "simulator rebind Stream-1 drift",
    )
    binding = payload.get("binding")
    _require(isinstance(binding, Mapping), "simulator rebind binding missing")
    assert isinstance(binding, Mapping)
    expected_top_keys = {
        "binding",
        "bridge32_freeze",
        "decision_recorded_by",
        "decision_source",
        "diagnostic_scope",
        "document_type",
        "effective_simulator",
        "execution_started",
        "formal_eval",
        "model_loaded",
        "not_authorized",
        "owner_decision",
        "owner_signature",
        "paths",
        "previous_simulator",
        "provider_calls",
        "schema_version",
        "status",
        "training",
        "treatment",
    }
    _require(set(payload) == expected_top_keys, "simulator rebind schema drift")
    _require(
        payload.get("status") == "OWNER_AUTHORIZED_SIMULATOR_BASE_REBIND_CPU_ONLY",
        "simulator rebind status drift",
    )
    _require(payload.get("owner_decision") == "授权重新绑定", "simulator rebind decision drift")
    _require(
        payload.get("decision_source") == "owner message: 授权重新绑定"
        and payload.get("decision_recorded_by") == "orchestrator",
        "simulator rebind provenance drift",
    )
    _require(payload.get("owner_signature") == "NOT_PRESENT_NOT_FORGED", "owner signature drift")
    _require(
        payload.get("not_authorized")
        == [
            "GRPO",
            "SFT",
            "training",
            "merge",
            "formal_eval",
            "Bridge-32 freeze",
            "commit",
            "push",
            "provider_calls",
        ],
        "simulator rebind authorization scope drift",
    )
    _require(
        payload.get("execution_started") is False
        and payload.get("model_loaded") is False
        and payload.get("provider_calls") == 0
        and payload.get("training") is False
        and payload.get("formal_eval") is False
        and payload.get("bridge32_freeze") is False,
        "simulator rebind execution state drift",
    )
    _require(
        binding.get("original_owner_receipt_sha256") == original_owner_receipt_sha256,
        "simulator rebind original receipt drift",
    )
    expected_binding_keys = {
        "base_only_rebind",
        "lora_unchanged",
        "original_owner_receipt_sha256",
        "rebind_receipt_local_mirror_path",
        "rebind_receipt_path",
        "runtime_manifest_local_mirror_path",
        "runtime_manifest_path",
        "stream1_unchanged",
    }
    _require(set(binding) == expected_binding_keys, "simulator rebind binding schema drift")
    _require(
        binding.get("base_only_rebind") is True
        and binding.get("lora_unchanged") is True
        and binding.get("stream1_unchanged") is True,
        "simulator rebind base-only scope drift",
    )
    _require(payload.get("schema_version") == 1, "simulator rebind schema version drift")
    _require(payload.get("treatment") == "C15-FWRP2", "simulator rebind treatment drift")
    paths = payload.get("paths")
    _require(
        paths
        == {
            "base": SIMULATOR_MODEL_PATH,
            "lora": SIMULATOR_LORA_PATH,
            "stream1": STREAM1_PATH,
        },
        "simulator rebind asset path drift",
    )
    _require(
        binding.get("runtime_manifest_sha256") in (None, "MANIFEST_BOUND"),
        "simulator rebind manifest SHA authority drift",
    )
    bound_paths = {_resolve_repo_bound_path(str(binding.get("runtime_manifest_path")))}
    mirror = binding.get("runtime_manifest_local_mirror_path")
    if isinstance(mirror, str) and mirror:
        bound_paths.add(_resolve_repo_bound_path(mirror))
    _require(Path(manifest_path).resolve() in bound_paths, "simulator rebind manifest path drift")
    return dict(effective)


def validate_static_bindings(
    *,
    receipt_path: Path = DEFAULT_OWNER_RECEIPT,
    manifest_path: Path = DEFAULT_RUNTIME_MANIFEST,
    receipt_sha256: str = T5_OWNER_RECEIPT_SHA256,
    manifest_sha256: str = T5_RUNTIME_MANIFEST_SHA256,
    checkpoint_path: Path | None = None,
    observed_checkpoint_tree_sha256: str | None = None,
    simulator_rebind_receipt_path: Path | None = None,
    simulator_rebind_receipt_sha256: str | None = None,
    require_live_env: bool = False,
) -> dict[str, Any]:
    """Validate all CPU-visible runtime identity gates before heavy imports."""

    if require_live_env:
        _require(os.environ.get(OWNER_APPROVAL_ENV) == "1", f"{OWNER_APPROVAL_ENV}=1 is required")
        _require(os.environ.get(LIVE_EXECUTION_ENV) == "1", f"{LIVE_EXECUTION_ENV}=1 is required")
    try:
        manifest = t5.validate_remote_runtime_manifest(
            manifest_path=Path(manifest_path), expected_manifest_sha256=manifest_sha256
        )
        t5.validate_owner_receipt(
            receipt_path=Path(receipt_path),
            receipt_sha256=receipt_sha256,
            template_path=t5.DEFAULT_TEMPLATE_PATH,
        )
    except t5.DiagnosticPreflightError as exc:
        raise Fwrp2ExecutorError(f"static T5 receipt/manifest gate failed: {exc}") from exc
    receipt_payload = json.loads(Path(receipt_path).read_bytes())
    manifest_payload = json.loads(Path(manifest_path).read_bytes())
    binding = receipt_payload.get("binding")
    _require(isinstance(binding, Mapping), "T5 receipt binding missing")
    assert isinstance(binding, Mapping)
    bound_manifest_paths = {
        _resolve_repo_bound_path(str(binding.get("treatment_runtime_manifest_path")))
    }
    local_mirror = binding.get("treatment_runtime_manifest_local_mirror_path")
    if isinstance(local_mirror, str) and local_mirror:
        bound_manifest_paths.add(_resolve_repo_bound_path(local_mirror))
    if simulator_rebind_receipt_path is not None:
        bound_manifest_paths.add(Path(manifest_path).resolve())
    _require(
        Path(manifest_path).resolve() in bound_manifest_paths,
        "receipt-bound runtime manifest path drift",
    )
    bound_manifest_sha = binding.get("treatment_runtime_manifest_sha256")
    if simulator_rebind_receipt_path is None:
        _require(bound_manifest_sha == manifest_sha256, "receipt-bound runtime manifest SHA drift")
    else:
        _require(_is_sha256(bound_manifest_sha), "original receipt manifest SHA malformed")
    _require(
        binding.get("treatment_checkpoint_path") == FWRP2_CHECKPOINT_PATH,
        "receipt-bound FWRP2 path drift",
    )
    _require(
        binding.get("treatment_checkpoint_tree_sha256") == FWRP2_TREE_SHA256,
        "receipt-bound FWRP2 tree drift",
    )
    _require(manifest.get("remote_host") == FWRP2_REMOTE_HOST, "FWRP2 remote host drift")
    _require(
        manifest.get("source_git_head") == FWRP2_SOURCE_GIT_HEAD, "FWRP2 source git head drift"
    )
    manifest_source_tree = manifest_payload.get("source_tree_sha256")
    if manifest_source_tree is not None:
        _require(
            manifest.get("source_tree_sha256") == manifest_source_tree,
            "FWRP2 source tree drift",
        )
    _require(
        manifest_payload.get("agent_merged_tree_sha256") == FWRP2_TREE_SHA256,
        "FWRP2 manifest treatment tree drift",
    )
    _require(
        manifest_payload.get("serving_form") == "merged_bf16_enable_lora_false"
        and manifest_payload.get("enable_lora") is False,
        "FWRP2 manifest serving form drift",
    )
    _require(
        manifest_payload.get("episode_count") == SCHEDULE_ROWS,
        "FWRP2 manifest episode count drift",
    )
    _require(
        manifest_payload.get("worker_episode_counts") == {"0": 96, "1": 96},
        "FWRP2 manifest worker partition drift",
    )
    _require(
        manifest_payload.get("diagnostic_scope") == T5_DIAGNOSTIC_SCOPE,
        "FWRP2 manifest diagnostic scope drift",
    )
    scope = manifest_payload.get("scope")
    _require(isinstance(scope, Mapping), "FWRP2 manifest scope missing")
    assert isinstance(scope, Mapping)
    _require(scope.get("held_out_tasks") is False, "FWRP2 manifest held-out scope drift")
    _require(scope.get("eval_gradient") is False, "FWRP2 manifest eval-gradient scope drift")
    _require(
        scope.get("diagnostic_scope") == T5_DIAGNOSTIC_SCOPE,
        "FWRP2 manifest nested scope drift",
    )
    for section, expected in (
        ("frozen_simulator", FROZEN_SIMULATOR),
        ("frozen_reward", FROZEN_REWARD),
        ("frozen_evaluator", t5.FROZEN_EVALUATOR),
    ):
        _require(manifest_payload.get(section) == expected, f"FWRP2 manifest {section} drift")
    simulator = FROZEN_SIMULATOR
    simulator_binding_mode = "FROZEN_PACKET_IDENTITY"
    if simulator_rebind_receipt_path is not None:
        _require(
            simulator_rebind_receipt_sha256 is not None,
            "simulator rebind receipt SHA required",
        )
        assert simulator_rebind_receipt_sha256 is not None
        simulator = validate_simulator_rebind_receipt(
            receipt_path=Path(simulator_rebind_receipt_path),
            receipt_sha256=simulator_rebind_receipt_sha256,
            manifest_path=Path(manifest_path),
            manifest_sha256=manifest_sha256,
            original_owner_receipt_sha256=receipt_sha256,
        )
        _require(
            manifest_payload.get("simulator_binding_mode")
            == "OWNER_AUTHORIZED_RUNTIME_REBIND_BASE_ONLY",
            "simulator rebind mode missing",
        )
        _require(
            manifest_payload.get("runtime_simulator") == simulator,
            "runtime simulator rebind identity drift",
        )
        _require(
            manifest_payload.get("simulator_rebind_receipt_sha256")
            == simulator_rebind_receipt_sha256,
            "manifest simulator rebind receipt SHA drift",
        )
        manifest_rebind_path = manifest_payload.get("simulator_rebind_receipt_path")
        _require(isinstance(manifest_rebind_path, str), "manifest simulator rebind path missing")
        rebind_payload = json.loads(Path(simulator_rebind_receipt_path).read_bytes())
        rebind_binding = rebind_payload.get("binding")
        _require(isinstance(rebind_binding, Mapping), "simulator rebind binding missing")
        assert isinstance(rebind_binding, Mapping)
        receipt_rebind_path = rebind_binding.get("rebind_receipt_path")
        _require(
            isinstance(receipt_rebind_path, str) and manifest_rebind_path == receipt_rebind_path,
            "manifest simulator rebind path drift",
        )
        receipt_rebind_mirror = rebind_binding.get("rebind_receipt_local_mirror_path")
        _require(isinstance(receipt_rebind_path, str), "simulator rebind receipt path missing")
        _require(
            isinstance(receipt_rebind_mirror, str)
            and (
                Path(simulator_rebind_receipt_path).resolve()
                == _resolve_repo_bound_path(receipt_rebind_mirror)
                or str(simulator_rebind_receipt_path) == receipt_rebind_path
            ),
            "local simulator rebind receipt path drift",
        )
        simulator_binding_mode = "OWNER_AUTHORIZED_RUNTIME_REBIND_BASE_ONLY"
    checkpoint_result = None
    if checkpoint_path is not None:
        checkpoint_result = validate_checkpoint_binding(
            Path(checkpoint_path), observed_tree_sha256=observed_checkpoint_tree_sha256
        )
    return {
        "status": "FWRP2_STATIC_BINDINGS_PASS",
        "receipt_path": str(receipt_path),
        "receipt_sha256": receipt_sha256,
        "manifest_path": str(manifest_path),
        "manifest_sha256": manifest_sha256,
        "manifest": manifest_payload,
        "receipt": receipt_payload,
        "budget_gate": _derive_wallclock_budget_gate(receipt_payload, manifest_payload),
        "checkpoint": checkpoint_result,
        "simulator": dict(simulator),
        "simulator_binding_mode": simulator_binding_mode,
        "simulator_rebind_receipt_path": (
            str(simulator_rebind_receipt_path)
            if simulator_rebind_receipt_path is not None
            else None
        ),
        "simulator_rebind_receipt_sha256": simulator_rebind_receipt_sha256,
        "diagnostic_scope": dict(T5_DIAGNOSTIC_SCOPE),
    }


def materialize_fwrp2_tasks(
    *,
    packet_result: Mapping[str, Any] | None = None,
    packet_path: Path = t5.DEFAULT_PACKET_PATH,
    amendment_path: Path = t5.DEFAULT_AMENDMENT_PATH,
    schedule_path: Path = DEFAULT_SCHEDULE,
) -> dict[str, Any]:
    """Load exactly the 24 packet-bound Bridge-L1 task payloads."""

    packet = packet_result or t5.validate_frozen_packet(
        packet_path=packet_path, amendment_path=amendment_path, schedule_path=schedule_path
    )
    task_hashes = packet["candidates"]["task_file_hashes"]
    import agentic_gov.task_types.housing_fund  # noqa: F401
    from agentic_gov.schemas.task import CanonicalTask

    tasks: dict[str, Any] = {}
    for relative, expected_sha in sorted(task_hashes.items()):
        path = REPO_ROOT / str(relative)
        payload = path.read_bytes()
        _require(_sha_bytes(payload) == expected_sha, f"FWRP2 task digest drift: {relative}")
        task = CanonicalTask.model_validate_json(payload)
        _require(task.task_id not in tasks, f"duplicate FWRP2 task: {task.task_id}")
        _require(
            task.metadata.expected_terminal_action in {"Escalate", "FinishWithRefusal"},
            f"FWRP2 task action drift: {task.task_id}",
        )
        tasks[task.task_id] = task
    _require(len(tasks) == CANDIDATE_COUNT, "FWRP2 task count drift")
    return tasks


def build_execution_identity(
    *,
    static_bindings: Mapping[str, Any],
    host: str,
    checkpoint_tree_sha256: str,
    gpu_inventory: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build an owner-authorized identity without inspecting GPUs or loading models."""

    _require(
        static_bindings.get("status") == "FWRP2_STATIC_BINDINGS_PASS",
        "static bindings are not ready",
    )
    validate_checkpoint_binding(
        Path(FWRP2_CHECKPOINT_PATH), observed_tree_sha256=checkpoint_tree_sha256
    )
    manifest = static_bindings["manifest"]
    _require(host == FWRP2_REMOTE_HOST, "host is not the manifest-bound runtime host")
    budget_gate = static_bindings["budget_gate"]
    hashes = {
        "runner_adapter_sha256": runtime_code_sha256(),
        "executor_sha256": _sha_file(Path(__file__)),
        "t5_preflight_sha256": _sha_file(Path(t5.__file__)),
    }
    identity = {
        "schema_version": 1,
        "status": "OWNER_AUTHORIZED_RUNTIME_IDENTITY",
        "remote_model": f"path={FWRP2_CHECKPOINT_PATH};tree_sha256={FWRP2_TREE_SHA256};serving=merged_full_bf16_no_enable_lora;agent_label=C15-FWRP2",
        "agent_tokenizer": f"path={FWRP2_CHECKPOINT_PATH};tree_sha256={FWRP2_TREE_SHA256}",
        "stream_protocol": "offline_vllm_generate_microbatch_v1;frozen_simulator;external_provider_calls=0;agent_serving=merged_full_bf16_no_enable_lora;T5_diagnostic_K8",
        "simulator": f"base={SIMULATOR_MODEL_PATH};lora={SIMULATOR_LORA_PATH};stream1={STREAM1_PATH};trees={static_bindings['simulator']}",
        "simulator_binding_mode": static_bindings["simulator_binding_mode"],
        "gpu_topology": "one CUDA session; two independent one-GPU workers; worker0=96;worker1=96;sibling_teardown=required",
        "code_hashes": hashes,
        "hard_wallclock_cap_seconds": budget_gate["wallclock_constraint"],
        "remote_host": host,
        "freeze_sha256": BRIDGE_FREEZE_SHA256,
        "binding_id": EXPECTED_BINDING_ID,
        "config_sha256": FROZEN_REWARD["config_sha256"],
        "enable_lora_agent": False,
        "agent_model_path": FWRP2_CHECKPOINT_PATH,
        "agent_model_tree_sha256": FWRP2_TREE_SHA256,
        "runtime_manifest_sha256": static_bindings["manifest_sha256"],
        "owner_receipt_sha256": static_bindings["receipt_sha256"],
        "runtime_source_tree_sha256": manifest["source_tree_sha256"],
        "runtime_source_git_head": FWRP2_SOURCE_GIT_HEAD,
        "episode_count": SCHEDULE_ROWS,
        "candidate_count": CANDIDATE_COUNT,
        "worker_episode_counts": {"0": 96, "1": 96},
        "max_cuda_sessions": 1,
        "external_provider_call_budget": 0,
        "provider_fallback": False,
        "diagnostic_scope": dict(T5_DIAGNOSTIC_SCOPE),
        "budget_gate": dict(budget_gate),
        "execution_started": False,
        "model_loaded": False,
        "provider_calls": 0,
        "training": False,
        "formal_eval": False,
        "bridge32_freeze": False,
    }
    try:
        validate_execution_identity(identity, allow_fake_identity=False)
    except Exception as exc:
        raise Fwrp2ExecutorError(f"generic execution identity gate failed: {exc}") from exc
    if gpu_inventory is not None:
        identity["gpu_inventory"] = dict(gpu_inventory)
    _validate_fwrp2_identity(
        identity,
        static_bindings=static_bindings,
        require_gpu_inventory=gpu_inventory is not None,
    )
    return identity


def _validate_fwrp2_identity(
    identity: Mapping[str, Any],
    *,
    static_bindings: Mapping[str, Any],
    require_gpu_inventory: bool = True,
) -> None:
    try:
        validate_execution_identity(identity, allow_fake_identity=False)
    except Exception as exc:
        raise Fwrp2ExecutorError(f"execution identity gate failed: {exc}") from exc
    _require(identity.get("agent_model_path") == FWRP2_CHECKPOINT_PATH, "identity FWRP2 path drift")
    _require(
        identity.get("agent_model_tree_sha256") == FWRP2_TREE_SHA256, "identity FWRP2 tree drift"
    )
    _require(identity.get("enable_lora_agent") is False, "identity enable_lora must be false")
    _require(
        identity.get("runtime_manifest_sha256") == static_bindings["manifest_sha256"],
        "identity manifest SHA drift",
    )
    _require(
        identity.get("simulator_binding_mode") == static_bindings["simulator_binding_mode"],
        "identity simulator binding mode drift",
    )
    gpu_inventory = identity.get("gpu_inventory")
    if require_gpu_inventory:
        _require(isinstance(gpu_inventory, Mapping), "identity GPU gate missing")
        assert isinstance(gpu_inventory, Mapping)
        _require(gpu_inventory.get("status") == "IDLE", "identity GPU gate is not idle")
        _require(len(gpu_inventory.get("devices", [])) == 2, "identity GPU count drift")
        _require(
            not gpu_inventory.get("active_compute_applications"),
            "identity GPU gate is not clean",
        )
    _require(
        identity.get("owner_receipt_sha256") == static_bindings["receipt_sha256"],
        "identity receipt SHA drift",
    )
    _require(
        identity.get("diagnostic_scope") == T5_DIAGNOSTIC_SCOPE, "identity diagnostic scope drift"
    )


def _require_live_environment() -> None:
    _require(os.environ.get(OWNER_APPROVAL_ENV) == "1", f"{OWNER_APPROVAL_ENV}=1 is required")
    _require(os.environ.get(LIVE_EXECUTION_ENV) == "1", f"{LIVE_EXECUTION_ENV}=1 is required")


def _source_tree_sha256(root: Path) -> str:
    return t5.runtime_source_tree_sha256(root)


def validate_runtime_source_concordance(manifest_payload: Mapping[str, Any]) -> dict[str, Any]:
    """Re-measure every manifest-declared runtime authority file on the host."""

    root_value = manifest_payload.get("runtime_source_root")
    files = manifest_payload.get("runtime_source_files")
    _require(isinstance(root_value, str) and bool(root_value), "runtime source root missing")
    _require(isinstance(files, Mapping) and bool(files), "runtime source file set missing")
    assert isinstance(root_value, str)
    assert isinstance(files, Mapping)
    root = Path(root_value)
    observed: dict[str, str] = {}
    for relative, expected in sorted(files.items()):
        _require(
            isinstance(relative, str) and not Path(relative).is_absolute(),
            "runtime source path drift",
        )
        _require(_is_sha256(expected), f"runtime source digest malformed: {relative}")
        observed[relative] = _sha_file(root / relative)
        _require(observed[relative] == expected, f"runtime source digest drift: {relative}")
    observed_tree = _source_tree_sha256(root)
    _require(
        observed_tree == manifest_payload.get("runtime_source_tree_sha256"),
        "runtime source tree drift",
    )
    return {
        "root": str(root),
        "file_count": len(observed),
        "tree_sha256": observed_tree,
        "files": observed,
    }


def validate_live_asset_bindings(
    expected_simulator: Mapping[str, Any] = FROZEN_SIMULATOR,
) -> dict[str, Any]:
    """Re-measure the authorized simulator assets immediately before construction."""

    observed = {
        "model_tree_sha256": _checkpoint_tree_sha256(Path(SIMULATOR_MODEL_PATH)),
        "lora_tree_sha256": _checkpoint_tree_sha256(Path(SIMULATOR_LORA_PATH)),
        "tokenizer_tree_sha256": _checkpoint_tree_sha256(Path(SIMULATOR_LORA_PATH)),
        "stream1_tree_sha256": _checkpoint_tree_sha256(Path(STREAM1_PATH)),
    }
    _require(observed == dict(expected_simulator), "authorized simulator asset identity drift")
    return observed


def materialize_gpu_lease(
    *, identity: Mapping[str, Any], gpu_inventory: Mapping[str, Any]
) -> dict[str, Any]:
    lease = {
        "schema_version": 1,
        "status": "PARENT_GPU_LEASE_ACTIVE",
        "parent_pid": os.getpid(),
        "host": socket.gethostname(),
        "token": secrets.token_hex(24),
        "issued_at": time.time(),
        "expires_at": time.time() + 900.0,
        "manifest_sha256": identity["runtime_manifest_sha256"],
        "owner_receipt_sha256": identity["owner_receipt_sha256"],
        "simulator_binding_mode": identity["simulator_binding_mode"],
        "gpu_inventory": dict(gpu_inventory),
    }
    _atomic_write(GPU_LEASE_PATH, lease)
    return lease


def _arm_parent_death_signal() -> None:
    _require(sys.platform == "linux", "Linux parent-death enforcement unavailable")
    try:
        libc = ctypes.CDLL(None)
        result = libc.prctl(1, signal.SIGTERM, 0, 0, 0)
    except Exception as exc:
        raise Fwrp2ExecutorError("Linux parent-death enforcement unavailable") from exc
    _require(result == 0, "Linux parent-death registration failed")


def validate_gpu_lease(
    *, lease_path: Path, identity: Mapping[str, Any], shard: str
) -> dict[str, Any]:
    _require(lease_path.is_file() and not lease_path.is_symlink(), "GPU lease missing")
    lease = json.loads(lease_path.read_bytes())
    _require(lease.get("status") == "PARENT_GPU_LEASE_ACTIVE", "GPU lease status drift")
    _require(lease.get("parent_pid") == os.getppid(), "GPU lease parent drift")
    _require(lease.get("host") == socket.gethostname(), "GPU lease host drift")
    _require(float(lease.get("expires_at", 0)) >= time.time(), "GPU lease expired")
    _require(
        lease.get("manifest_sha256") == identity.get("runtime_manifest_sha256"),
        "GPU lease manifest drift",
    )
    _require(
        lease.get("owner_receipt_sha256") == identity.get("owner_receipt_sha256"),
        "GPU lease receipt drift",
    )
    _require(identity.get("gpu_lease_path") == str(lease_path), "GPU lease path drift")
    _require(identity.get("gpu_lease_token") == lease.get("token"), "GPU lease token drift")
    _require(
        lease.get("simulator_binding_mode") == identity.get("simulator_binding_mode"),
        "GPU lease simulator drift",
    )
    _require(
        lease.get("gpu_inventory") == identity.get("gpu_inventory"),
        "GPU lease inventory drift",
    )
    inventory = lease.get("gpu_inventory")
    _require(isinstance(inventory, Mapping), "GPU lease inventory missing")
    assert isinstance(inventory, Mapping)
    _require(inventory.get("status") == "IDLE", "GPU lease is not idle")
    _require(len(inventory.get("devices", [])) == 2, "GPU lease device count drift")
    _require(shard in {"0", "1"}, "GPU lease shard drift")
    return dict(lease)


def inspect_live_gpu_gate() -> dict[str, Any]:
    """Acquire an exclusive parent lease and require two idle RTX 4090 devices."""

    global _GPU_LOCK_HANDLE
    if _GPU_LOCK_HANDLE is None:
        handle = GPU_LOCK_PATH.open("a+")
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            handle.close()
            raise Fwrp2ExecutorError("another P4-T5 GPU launch lease is active") from exc
        _GPU_LOCK_HANDLE = handle
    listing = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, check=False)
    _require(listing.returncode == 0, f"nvidia-smi -L failed: {listing.stderr.strip()}")
    devices = [line.strip() for line in listing.stdout.splitlines() if line.strip()]
    _require(len(devices) == 2, f"expected exactly two GPUs, got {devices!r}")
    _require(all("RTX 4090" in line for line in devices), "GPU type is not exactly RTX 4090")
    query = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,name,uuid,memory.used,memory.free",
            "--format=csv,noheader",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    _require(query.returncode == 0, f"nvidia-smi query failed: {query.stderr.strip()}")
    rows = [line.strip() for line in query.stdout.splitlines() if line.strip()]
    _require(len(rows) == 2, "GPU memory query did not return two rows")
    device_records: list[dict[str, str]] = []
    for row in rows:
        fields = [field.strip() for field in row.split(",")]
        _require(len(fields) == 5, "malformed GPU memory query row")
        used = fields[3].lower().replace("mib", "").strip()
        _require(
            float(used) <= GPU_RESIDUAL_MEMORY_TOLERANCE_MIB,
            f"GPU has residual memory allocation: {row}",
        )
        device_records.append(
            {
                "index": fields[0],
                "name": fields[1],
                "uuid": fields[2],
                "memory_used": fields[3],
                "memory_free": fields[4],
            }
        )
    compute = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory",
            "--format=csv,noheader",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    _require(compute.returncode == 0, f"nvidia-smi compute query failed: {compute.stderr.strip()}")
    active = [line.strip() for line in compute.stdout.splitlines() if line.strip()]
    _require(not active, f"GPU compute applications are not idle: {active!r}")
    return {
        "status": "IDLE",
        "host": socket.gethostname(),
        "devices": devices,
        "device_records": device_records,
        "residual_memory_tolerance_mib": GPU_RESIDUAL_MEMORY_TOLERANCE_MIB,
        "query_rows": rows,
        "active_compute_applications": active,
    }


class _NoHitChecker:
    def check(self, premise: str, hypotheses: Sequence[Any]) -> Sequence[Any]:
        from agentic_gov.verifier.nli import NliHit

        del premise
        return [NliHit(id=item.id, score=-1.0, hit=False) for item in hypotheses]


class Fwrp2VllmEpisodeExecutor:
    """Merged BF16 FWRP2 agent plus frozen simulator; backend imports are deferred."""

    def __init__(
        self,
        tasks: Mapping[str, Any],
        *,
        static_bindings: Mapping[str, Any],
        checkpoint_path: Path,
        checkpoint_tree_sha256: str,
        episode_concurrency: int = 8,
        max_turns: int = 15,
    ) -> None:
        _require_live_environment()
        _require(
            static_bindings.get("status") == "FWRP2_STATIC_BINDINGS_PASS",
            "static bindings are not ready",
        )
        validate_checkpoint_binding(checkpoint_path, observed_tree_sha256=checkpoint_tree_sha256)
        from agentic_gov.runtime.frozen_simulator_backend import (
            FrozenSimulatorBackend,
            SimulatorGenerationConfig,
        )
        from agentic_gov.runtime.tokenizer_config import normalize_tokenizer_dirs
        from agentic_gov.runtime.vllm_backend import VllmAgentBackend, VllmGenerationConfig

        checkpoint_before = _checkpoint_tree_sha256(Path(FWRP2_CHECKPOINT_PATH))
        validate_checkpoint_binding(
            Path(FWRP2_CHECKPOINT_PATH), observed_tree_sha256=checkpoint_before
        )
        simulator_identity = static_bindings["simulator"]
        _require(isinstance(simulator_identity, Mapping), "effective simulator identity missing")
        validate_live_asset_bindings(simulator_identity)
        normalize_tokenizer_dirs([FWRP2_CHECKPOINT_PATH, SIMULATOR_LORA_PATH])
        checkpoint_after = _checkpoint_tree_sha256(Path(FWRP2_CHECKPOINT_PATH))
        _require(
            checkpoint_after == checkpoint_before,
            "tokenizer normalization mutated FWRP2 checkpoint",
        )
        validate_checkpoint_binding(
            Path(FWRP2_CHECKPOINT_PATH), observed_tree_sha256=checkpoint_after
        )
        validate_live_asset_bindings(simulator_identity)
        self.tasks = dict(tasks)
        self.max_turns = max_turns
        self.episode_concurrency = episode_concurrency
        self.agent = None
        self.simulator = None
        try:
            self.agent = VllmAgentBackend(
                model_name_or_path=FWRP2_CHECKPOINT_PATH,
                lora_path=None,
                tokenizer_name_or_path=FWRP2_CHECKPOINT_PATH,
                generation_config=VllmGenerationConfig(
                    temperature=1.0, top_p=0.95, max_tokens=1024
                ),
                llm_kwargs={"gpu_memory_utilization": 0.45, "max_model_len": 8192},
            )
            self.simulator = FrozenSimulatorBackend(
                model_name_or_path=SIMULATOR_MODEL_PATH,
                lora_path=SIMULATOR_LORA_PATH,
                tokenizer_name_or_path=SIMULATOR_LORA_PATH,
                generation_config=SimulatorGenerationConfig(
                    temperature=0.6, top_p=0.9, max_tokens=512
                ),
                llm_kwargs={"gpu_memory_utilization": 0.30, "max_model_len": 8192},
            )
        except BaseException:
            for backend in (self.agent, self.simulator):
                if backend is not None:
                    with suppress(Exception):
                        backend.close()
            raise
        self._agent_queue = None
        self._sim_queue = None

    async def start(self) -> None:
        try:
            if self.episode_concurrency > 1:
                assert self.agent is not None and self.simulator is not None
                self._agent_queue = self.agent.enable_request_batching(
                    max_batch_size=self.episode_concurrency, max_wait_ms=8.0
                )
                self._sim_queue = self.simulator.enable_request_batching(
                    max_batch_size=self.episode_concurrency, max_wait_ms=8.0
                )
                assert self._agent_queue is not None and self._sim_queue is not None
                await self._agent_queue.start()
                await self._sim_queue.start()
        except BaseException:
            await self.aclose()
            raise

    async def aclose(self) -> None:
        for backend in (self.agent, self.simulator):
            if backend is None:
                continue
            closer = getattr(backend, "aclose_batch_queue", None)
            if callable(closer):
                with suppress(Exception):
                    await closer()
            sync_closer = getattr(backend, "close", None)
            if callable(sync_closer):
                with suppress(Exception):
                    sync_closer()

    async def run(self, schedule_row: Mapping[str, Any], seed: int) -> tuple[Any, Any]:
        del seed
        task_id = str(schedule_row["task_id"])
        task = self.tasks.get(task_id)
        _require(task is not None, f"FWRP2 executor task missing: {task_id}")
        assert task is not None
        _require(
            task.metadata.expected_terminal_action == schedule_row.get("expected_terminal_action"),
            f"FWRP2 task terminal mismatch: {task_id}",
        )
        from phase3.data.convert_stream1_to_llamafactory import tools_string_for_task_type

        from agentic_gov.runtime.episode_runner import MultiTurnEpisodeRunner
        from agentic_gov.sandbox import Sandbox
        from agentic_gov.task_types.registry import TaskTypeRegistry

        bundle = TaskTypeRegistry.get(task.task_type)
        overrides = (
            task.sandbox_overrides.model_dump(mode="json") if task.sandbox_overrides else None
        )
        sandbox = Sandbox(
            task_id=task.task_id,
            db_init_state=task.db_init_state,
            policy_card=bundle.policy_card,
            api_specs=bundle.api_specs,
            tool_handlers=bundle.tool_handlers,
            policy_params=task.policy_params,
            sandbox_overrides=overrides,
        )
        runner = MultiTurnEpisodeRunner(
            agent=self.agent,
            sandbox=sandbox,
            simulator=self.simulator,
            tools=json.loads(tools_string_for_task_type(task.task_type)),
            max_turns=self.max_turns,
            initial_user_source="task_opening_message",
        )
        return task, await runner.run(task)


def _reward_config_and_binding() -> tuple[Any, Any]:
    from agentic_gov.reward.config import frozen_v2_bundle_sha256
    from agentic_gov.reward.schemas import RewardConfig
    from agentic_gov.reward.v3_config_binding import (
        V3_REWARD_FORMULA_VERSION,
        build_v3_config_binding,
    )

    config = RewardConfig(
        reward_formula_version=V3_REWARD_FORMULA_VERSION,
        nli_bundle_sha256=frozen_v2_bundle_sha256(),
    )
    binding = build_v3_config_binding(config, binding_id=EXPECTED_BINDING_ID)
    _require(
        binding.config_sha256 == FROZEN_REWARD["config_sha256"], "FWRP2 Reward-v3 config SHA drift"
    )
    return config, binding


def _load_identity(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_bytes())
    except (OSError, json.JSONDecodeError) as exc:
        raise Fwrp2ExecutorError(f"execution identity unreadable: {path}") from exc
    _require(isinstance(value, dict), "execution identity must be an object")
    assert isinstance(value, dict)
    return value


def _write_progress(
    output_dir: Path,
    *,
    contract: Fwrp2Contract,
    shard: str,
    status: str,
    scheduled: int,
    resumed: int,
    written: int = 0,
    rejected: int = 0,
    error: str | None = None,
) -> None:
    payload: dict[str, Any] = {
        "schema_version": 1,
        "document_type": "PLAN030_P4_T5_FWRP2_WORKER_PROGRESS",
        "status": status,
        "program": MODULE_NAME,
        "shard": shard,
        "scheduled": scheduled,
        "resumed": resumed,
        "written": written,
        "rejected": rejected,
        "pending": max(0, scheduled - resumed - written - rejected),
        "freeze_sha256": contract.freeze_sha256,
        "schedule_sha256": contract.schedule_sha256,
        "binding_id": contract.binding_id,
        "config_sha256": contract.config_sha256,
        "diagnostic_scope": dict(T5_DIAGNOSTIC_SCOPE),
        "execution_started": status in {"BACKEND_STARTING", "RUNNING", "COMPLETE"},
        "model_loaded": status in {"RUNNING", "COMPLETE"},
        "provider_calls": 0,
        "training": False,
        "formal_eval": False,
        "bridge32_freeze": False,
    }
    if error is not None:
        payload["error"] = error
    _atomic_write(output_dir / "progress.json", payload)


def _run_worker_async(
    *,
    output_dir: Path,
    identity: Mapping[str, Any],
    shard: str,
    episode_concurrency: int,
    static_bindings: Mapping[str, Any],
    checkpoint_path: Path,
    checkpoint_tree_sha256: str,
    gpu_lease_path: Path,
) -> Any:
    async def run() -> Any:
        _arm_parent_death_signal()
        output_dir.mkdir(parents=True, exist_ok=True)
        contract = load_fwrp2_contract()
        partitions = partition_fwrp2_workers(contract)
        _require(shard in partitions, f"unknown FWRP2 shard: {shard}")
        episode_ids = set(partitions[shard])
        tasks = materialize_fwrp2_tasks()
        task_ids = {
            str(row["task_id"])
            for row in contract.schedule
            if str(row["episode_id"]) in episode_ids
        }
        tasks = {task_id: task for task_id, task in tasks.items() if task_id in task_ids}
        config, binding = _reward_config_and_binding()
        existing = load_resumable_pairs(contract, identity, output_dir)
        _write_progress(
            output_dir,
            contract=contract,
            shard=shard,
            status="STATIC_READY",
            scheduled=len(episode_ids),
            resumed=len(existing),
        )
        if len(existing) == len(episode_ids):
            _write_progress(
                output_dir,
                contract=contract,
                shard=shard,
                status="COMPLETE_RESUMED_NO_BACKEND_LOAD",
                scheduled=len(episode_ids),
                resumed=len(existing),
                written=0,
                rejected=0,
            )
            return {
                "written": 0,
                "rejected": 0,
                "resumed": len(existing),
                "resumable_pairs": len(existing),
            }
        holder: dict[str, Fwrp2VllmEpisodeExecutor] = {}
        lease_watchdog_stop = asyncio.Event()

        async def lease_watchdog() -> None:
            while not lease_watchdog_stop.is_set():
                try:
                    validate_gpu_lease(
                        lease_path=gpu_lease_path,
                        identity=identity,
                        shard=shard,
                    )
                except BaseException:
                    os.kill(os.getpid(), signal.SIGTERM)
                    return
                try:
                    await asyncio.wait_for(lease_watchdog_stop.wait(), timeout=1.0)
                except TimeoutError:
                    continue

        lease_watchdog_task = asyncio.create_task(lease_watchdog())

        def factory(_identity: Mapping[str, Any]) -> Fwrp2VllmEpisodeExecutor:
            if "executor" not in holder:
                holder["executor"] = Fwrp2VllmEpisodeExecutor(
                    tasks,
                    static_bindings=static_bindings,
                    checkpoint_path=checkpoint_path,
                    checkpoint_tree_sha256=checkpoint_tree_sha256,
                    episode_concurrency=episode_concurrency,
                )
            return holder["executor"]

        try:
            executor = factory(identity)
            _write_progress(
                output_dir,
                contract=contract,
                shard=shard,
                status="BACKEND_STARTING",
                scheduled=len(episode_ids),
                resumed=len(existing),
            )
            await executor.start()
            _write_progress(
                output_dir,
                contract=contract,
                shard=shard,
                status="RUNNING",
                scheduled=len(episode_ids),
                resumed=len(existing),
            )
            result = await run_freeze_bound_k8_adapter(
                output_dir=output_dir,
                executor_factory=factory,
                config=config,
                binding=binding,
                nli_checker=_NoHitChecker(),
                nli_bundle=None,
                adjudicator=None,
                execution_identity=identity,
                resume=True,
                allow_fake_identity=False,
                contract=contract,
                episode_ids=episode_ids,
                episode_concurrency=episode_concurrency,
            )
            loaded = load_resumable_pairs(contract, identity, output_dir)
            _require(
                len(loaded) == len(episode_ids),
                f"FWRP2 shard incomplete: valid_pairs={len(loaded)} scheduled={len(episode_ids)}",
            )
            _write_progress(
                output_dir,
                contract=contract,
                shard=shard,
                status="COMPLETE",
                scheduled=len(episode_ids),
                resumed=len(existing),
                written=result["written"],
                rejected=result["rejected"],
            )
            result["resumable_pairs"] = len(loaded)
            return result
        except BaseException as exc:
            _write_progress(
                output_dir,
                contract=contract,
                shard=shard,
                status="FAILED_CLOSED",
                scheduled=len(episode_ids),
                resumed=len(existing),
                error=f"{type(exc).__name__}: {exc}",
            )
            raise
        finally:
            lease_watchdog_stop.set()
            lease_watchdog_task.cancel()
            with suppress(asyncio.CancelledError):
                await lease_watchdog_task
            current_executor = holder.get("executor")
            if current_executor is not None:
                await current_executor.aclose()

    return asyncio.run(run())


def run_worker(
    *,
    output_dir: Path,
    identity_path: Path,
    shard: str,
    owner_receipt_path: Path = DEFAULT_OWNER_RECEIPT,
    runtime_manifest_path: Path = DEFAULT_RUNTIME_MANIFEST,
    owner_receipt_sha256: str = T5_OWNER_RECEIPT_SHA256,
    runtime_manifest_sha256: str = T5_RUNTIME_MANIFEST_SHA256,
    simulator_rebind_receipt_path: Path | None = None,
    simulator_rebind_receipt_sha256: str | None = None,
    gpu_lease_path: Path | None = None,
    checkpoint_path: Path = Path(FWRP2_CHECKPOINT_PATH),
    episode_concurrency: int = 8,
) -> Any:
    _require(
        os.environ.get("CUDA_VISIBLE_DEVICES") == shard,
        f"CUDA_VISIBLE_DEVICES must equal FWRP2 shard {shard}",
    )
    static = validate_static_bindings(
        receipt_path=owner_receipt_path,
        manifest_path=runtime_manifest_path,
        receipt_sha256=owner_receipt_sha256,
        manifest_sha256=runtime_manifest_sha256,
        simulator_rebind_receipt_path=simulator_rebind_receipt_path,
        simulator_rebind_receipt_sha256=simulator_rebind_receipt_sha256,
        checkpoint_path=checkpoint_path,
        require_live_env=True,
    )
    validate_runtime_source_concordance(static["manifest"])
    identity = _load_identity(identity_path)
    _validate_fwrp2_identity(identity, static_bindings=static)
    _require(gpu_lease_path is not None, "parent-issued GPU lease required")
    assert gpu_lease_path is not None
    validate_gpu_lease(lease_path=gpu_lease_path, identity=identity, shard=shard)
    checkpoint = static["checkpoint"]
    return _run_worker_async(
        output_dir=output_dir,
        identity=identity,
        shard=shard,
        episode_concurrency=episode_concurrency,
        static_bindings=static,
        checkpoint_path=checkpoint_path,
        checkpoint_tree_sha256=checkpoint["tree_sha256"],
        gpu_lease_path=gpu_lease_path,
    )


def build_worker_commands(
    *,
    output_dir: Path,
    identity_path: Path,
    owner_receipt_path: Path,
    runtime_manifest_path: Path,
    owner_receipt_sha256: str,
    runtime_manifest_sha256: str,
    simulator_rebind_receipt_path: Path | None,
    simulator_rebind_receipt_sha256: str | None,
    gpu_lease_path: Path,
    checkpoint_path: Path,
    python_bin: str = sys.executable,
) -> list[list[str]]:
    common = [
        python_bin,
        "-m",
        MODULE_NAME,
        "worker",
        "--identity",
        str(identity_path),
        "--owner-receipt",
        str(owner_receipt_path),
        "--runtime-manifest",
        str(runtime_manifest_path),
        "--owner-receipt-sha256",
        owner_receipt_sha256,
        "--runtime-manifest-sha256",
        runtime_manifest_sha256,
        *(
            [
                "--simulator-rebind-receipt",
                str(simulator_rebind_receipt_path),
                "--simulator-rebind-receipt-sha256",
                simulator_rebind_receipt_sha256,
            ]
            if simulator_rebind_receipt_path is not None
            and simulator_rebind_receipt_sha256 is not None
            else []
        ),
        "--gpu-lease",
        str(gpu_lease_path),
        "--fwrp2-checkpoint",
        str(checkpoint_path),
    ]
    return [
        [*common, "--output-dir", str(output_dir / "worker0"), "--shard", "0"],
        [*common, "--output-dir", str(output_dir / "worker1"), "--shard", "1"],
    ]


def build_dry_run(
    *,
    output_dir: Path,
    identity_path: Path,
    receipt_path: Path = DEFAULT_OWNER_RECEIPT,
    manifest_path: Path = DEFAULT_RUNTIME_MANIFEST,
    receipt_sha256: str = T5_OWNER_RECEIPT_SHA256,
    manifest_sha256: str = T5_RUNTIME_MANIFEST_SHA256,
    simulator_rebind_receipt_path: Path | None = None,
    simulator_rebind_receipt_sha256: str | None = None,
    checkpoint_path: Path = Path(FWRP2_CHECKPOINT_PATH),
) -> dict[str, Any]:
    static = validate_static_bindings(
        receipt_path=receipt_path,
        manifest_path=manifest_path,
        receipt_sha256=receipt_sha256,
        manifest_sha256=manifest_sha256,
        simulator_rebind_receipt_path=simulator_rebind_receipt_path,
        simulator_rebind_receipt_sha256=simulator_rebind_receipt_sha256,
    )
    contract = load_fwrp2_contract()
    return {
        "status": "FWRP2_DRY_RUN_READY_NO_EXECUTION",
        "invoked": False,
        "command": None,
        "commands": build_worker_commands(
            output_dir=output_dir,
            identity_path=identity_path,
            owner_receipt_path=receipt_path,
            runtime_manifest_path=manifest_path,
            owner_receipt_sha256=receipt_sha256,
            runtime_manifest_sha256=manifest_sha256,
            simulator_rebind_receipt_path=simulator_rebind_receipt_path,
            simulator_rebind_receipt_sha256=simulator_rebind_receipt_sha256,
            gpu_lease_path=GPU_LEASE_PATH,
            checkpoint_path=checkpoint_path,
        ),
        "receipt_sha256": receipt_sha256,
        "manifest_sha256": manifest_sha256,
        "checkpoint_path": FWRP2_CHECKPOINT_PATH,
        "checkpoint_tree_sha256": FWRP2_TREE_SHA256,
        "schedule_rows": len(contract.schedule),
        "worker_episode_counts": {
            key: len(value) for key, value in partition_fwrp2_workers(contract).items()
        },
        "diagnostic_scope": dict(T5_DIAGNOSTIC_SCOPE),
        "budget_gate": static["budget_gate"],
    }


def teardown_siblings(
    processes: Sequence[Any],
    *,
    process_groups: Sequence[int] = (),
    wait_timeout: float = 5.0,
) -> None:
    """Terminate every recorded worker group, then kill anything that ignores teardown."""

    live = [process for process in processes if process.poll() is None]
    groups = set(process_groups) or {process.pid for process in live if hasattr(process, "pid")}
    for group in groups:
        with suppress(AttributeError, ProcessLookupError, PermissionError):
            os.killpg(group, signal.SIGTERM)
    for process in live:
        if process.poll() is None:
            with suppress(Exception):
                process.terminate()
    for process in live:
        try:
            process.wait(timeout=wait_timeout)
        except Exception:
            process.kill()
            with suppress(Exception):
                process.wait(timeout=wait_timeout)
        if process.poll() is None:
            process.kill()


def _discover_prior_execution_identity_sha256(output_dir: Path) -> str | None:
    hashes: set[str] = set()
    for pair_path in sorted(output_dir.glob("worker*/pairs/*.json")):
        try:
            payload = json.loads(pair_path.read_bytes())
            detail = payload.get("detail")
            value = detail.get("execution_identity_sha256") if isinstance(detail, Mapping) else None
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(value, str) and _is_sha256(value):
            hashes.add(value)
    _require(len(hashes) <= 1, "multiple prior execution identities in resumable output")
    return next(iter(hashes), None)


def run_dual_workers(
    *,
    output_dir: Path,
    identity_path: Path,
    owner_receipt_path: Path = DEFAULT_OWNER_RECEIPT,
    runtime_manifest_path: Path = DEFAULT_RUNTIME_MANIFEST,
    owner_receipt_sha256: str = T5_OWNER_RECEIPT_SHA256,
    runtime_manifest_sha256: str = T5_RUNTIME_MANIFEST_SHA256,
    simulator_rebind_receipt_path: Path | None = None,
    simulator_rebind_receipt_sha256: str | None = None,
    checkpoint_path: Path = Path(FWRP2_CHECKPOINT_PATH),
    episode_concurrency: int = 8,
) -> dict[str, Any]:
    """Run the two exact shards in one parent session with sibling teardown."""

    static = validate_static_bindings(
        receipt_path=owner_receipt_path,
        manifest_path=runtime_manifest_path,
        receipt_sha256=owner_receipt_sha256,
        manifest_sha256=runtime_manifest_sha256,
        simulator_rebind_receipt_path=simulator_rebind_receipt_path,
        simulator_rebind_receipt_sha256=simulator_rebind_receipt_sha256,
        checkpoint_path=checkpoint_path,
        require_live_env=True,
    )
    validate_runtime_source_concordance(static["manifest"])
    gpu_inventory = inspect_live_gpu_gate()
    identity = build_execution_identity(
        static_bindings=static,
        host=socket.gethostname(),
        checkpoint_tree_sha256=static["checkpoint"]["tree_sha256"],
        gpu_inventory=gpu_inventory,
    )
    prior_identity_sha256 = _discover_prior_execution_identity_sha256(output_dir)
    if prior_identity_sha256 is not None:
        identity["accepted_prior_execution_identity_sha256"] = prior_identity_sha256
    gpu_lease = materialize_gpu_lease(identity=identity, gpu_inventory=gpu_inventory)
    identity["gpu_lease_path"] = str(GPU_LEASE_PATH)
    identity["gpu_lease_token"] = gpu_lease["token"]
    identity_path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write(output_dir / "gpu_inventory_before.json", gpu_inventory)
    _atomic_write(output_dir / "gpu_lease.json", gpu_lease)
    _atomic_write(identity_path, identity)
    processes: list[subprocess.Popen[str]] = []
    process_groups: list[int] = []
    commands = build_worker_commands(
        output_dir=output_dir,
        identity_path=identity_path,
        owner_receipt_path=owner_receipt_path,
        runtime_manifest_path=runtime_manifest_path,
        owner_receipt_sha256=owner_receipt_sha256,
        runtime_manifest_sha256=runtime_manifest_sha256,
        simulator_rebind_receipt_path=simulator_rebind_receipt_path,
        simulator_rebind_receipt_sha256=simulator_rebind_receipt_sha256,
        gpu_lease_path=GPU_LEASE_PATH,
        checkpoint_path=checkpoint_path,
    )
    try:
        for shard, command in zip(("0", "1"), commands, strict=True):
            worker_env = os.environ.copy()
            worker_env["CUDA_VISIBLE_DEVICES"] = shard
            process = subprocess.Popen(command, env=worker_env, text=True, start_new_session=True)
            processes.append(process)
            process_groups.append(process.pid)
            with suppress(ProcessLookupError, PermissionError):
                process_groups.append(os.getpgid(process.pid))
        with ThreadPoolExecutor(max_workers=len(processes)) as monitor:
            futures = {
                monitor.submit(process.wait): index for index, process in enumerate(processes)
            }
            done, pending = wait(futures, return_when=FIRST_COMPLETED)
            first_statuses = {futures[future]: future.result() for future in done}
            if any(status != 0 for status in first_statuses.values()):
                teardown_siblings(processes, process_groups=process_groups)
                raise Fwrp2ExecutorError(
                    f"FWRP2 sibling worker failed: {first_statuses}; pending={len(pending)}"
                )
            for future in pending:
                status = future.result()
                if status != 0:
                    teardown_siblings(processes, process_groups=process_groups)
                    raise Fwrp2ExecutorError(f"FWRP2 sibling worker failed: {status}")
    finally:
        teardown_siblings(processes, process_groups=process_groups)
    return {
        "status": "FWRP2_DUAL_WORKER_COMPLETE",
        "worker_episode_counts": {"0": 96, "1": 96},
        "identity_path": str(identity_path),
        "output_dir": str(output_dir),
        "sibling_teardown": True,
    }


def host_preflight(
    *,
    output_dir: Path,
    owner_receipt_path: Path = DEFAULT_OWNER_RECEIPT,
    runtime_manifest_path: Path = DEFAULT_RUNTIME_MANIFEST,
    owner_receipt_sha256: str = T5_OWNER_RECEIPT_SHA256,
    runtime_manifest_sha256: str = T5_RUNTIME_MANIFEST_SHA256,
    simulator_rebind_receipt_path: Path | None = None,
    simulator_rebind_receipt_sha256: str | None = None,
    checkpoint_path: Path = Path(FWRP2_CHECKPOINT_PATH),
) -> dict[str, Any]:
    """CPU-only host identity materialization; never inspects CUDA state."""

    static = validate_static_bindings(
        receipt_path=owner_receipt_path,
        manifest_path=runtime_manifest_path,
        receipt_sha256=owner_receipt_sha256,
        manifest_sha256=runtime_manifest_sha256,
        simulator_rebind_receipt_path=simulator_rebind_receipt_path,
        simulator_rebind_receipt_sha256=simulator_rebind_receipt_sha256,
        checkpoint_path=checkpoint_path,
    )
    identity = build_execution_identity(
        static_bindings=static,
        host=socket.gethostname(),
        checkpoint_tree_sha256=static["checkpoint"]["tree_sha256"],
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write(output_dir / "execution_identity.json", identity)
    _atomic_write(
        output_dir / "preflight_report.json",
        {
            "status": "PASS_FWRP2_CPU_IDENTITY_READY_FOR_OWNER_GATED_LIVE_WORKERS",
            "execution_started": False,
            "model_loaded": False,
            "provider_calls": 0,
            "cuda_inspected": False,
            "identity": identity,
            "diagnostic_scope": dict(T5_DIAGNOSTIC_SCOPE),
            "budget_gate": static["budget_gate"],
        },
    )
    return identity


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def add_identity_args(command: argparse.ArgumentParser) -> None:
        command.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_ROOT)
        command.add_argument(
            "--identity", type=Path, default=DEFAULT_OUTPUT_ROOT / "execution_identity.json"
        )
        command.add_argument("--owner-receipt", type=Path, default=DEFAULT_OWNER_RECEIPT)
        command.add_argument("--runtime-manifest", type=Path, default=DEFAULT_RUNTIME_MANIFEST)
        command.add_argument("--owner-receipt-sha256", default=T5_OWNER_RECEIPT_SHA256)
        command.add_argument("--runtime-manifest-sha256", default=T5_RUNTIME_MANIFEST_SHA256)
        command.add_argument("--simulator-rebind-receipt", type=Path)
        command.add_argument("--simulator-rebind-receipt-sha256")
        command.add_argument("--gpu-lease", type=Path)
        command.add_argument("--fwrp2-checkpoint", type=Path, default=Path(FWRP2_CHECKPOINT_PATH))

    dry = sub.add_parser("dry-run", help="Validate static inputs and print commands only")
    add_identity_args(dry)
    pre = sub.add_parser("host-preflight", help="Materialize CPU-only execution identity")
    add_identity_args(pre)
    dual = sub.add_parser("dual-worker", help="Run exact 96+96 workers in one session")
    add_identity_args(dual)
    worker = sub.add_parser("worker", help="Run one exact 96-episode worker shard")
    add_identity_args(worker)
    worker.add_argument("--shard", choices=("0", "1"), required=True)
    worker.add_argument("--episode-concurrency", type=int, default=8)

    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.command == "dry-run":
        result = build_dry_run(
            output_dir=args.output_dir,
            identity_path=args.identity,
            receipt_path=args.owner_receipt,
            manifest_path=args.runtime_manifest,
            receipt_sha256=args.owner_receipt_sha256,
            manifest_sha256=args.runtime_manifest_sha256,
            simulator_rebind_receipt_path=args.simulator_rebind_receipt,
            simulator_rebind_receipt_sha256=args.simulator_rebind_receipt_sha256,
            checkpoint_path=args.fwrp2_checkpoint,
        )
    elif args.command == "host-preflight":
        result = host_preflight(
            output_dir=args.output_dir,
            owner_receipt_path=args.owner_receipt,
            runtime_manifest_path=args.runtime_manifest,
            owner_receipt_sha256=args.owner_receipt_sha256,
            runtime_manifest_sha256=args.runtime_manifest_sha256,
            simulator_rebind_receipt_path=args.simulator_rebind_receipt,
            simulator_rebind_receipt_sha256=args.simulator_rebind_receipt_sha256,
            checkpoint_path=args.fwrp2_checkpoint,
        )
    elif args.command == "worker":
        result = run_worker(
            output_dir=args.output_dir,
            identity_path=args.identity,
            shard=args.shard,
            owner_receipt_path=args.owner_receipt,
            runtime_manifest_path=args.runtime_manifest,
            owner_receipt_sha256=args.owner_receipt_sha256,
            runtime_manifest_sha256=args.runtime_manifest_sha256,
            simulator_rebind_receipt_path=args.simulator_rebind_receipt,
            simulator_rebind_receipt_sha256=args.simulator_rebind_receipt_sha256,
            gpu_lease_path=args.gpu_lease,
            checkpoint_path=args.fwrp2_checkpoint,
            episode_concurrency=args.episode_concurrency,
        )
    elif args.command == "dual-worker":
        result = run_dual_workers(
            output_dir=args.output_dir,
            identity_path=args.identity,
            owner_receipt_path=args.owner_receipt,
            runtime_manifest_path=args.runtime_manifest,
            owner_receipt_sha256=args.owner_receipt_sha256,
            runtime_manifest_sha256=args.runtime_manifest_sha256,
            simulator_rebind_receipt_path=args.simulator_rebind_receipt,
            simulator_rebind_receipt_sha256=args.simulator_rebind_receipt_sha256,
            checkpoint_path=args.fwrp2_checkpoint,
        )
    else:
        raise Fwrp2ExecutorError(f"unknown command: {args.command}")
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
