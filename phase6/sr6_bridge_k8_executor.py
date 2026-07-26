"""Thin Bridge L1 K8 CUDA executor: reuses C15 re-K8 backends, 24×8 only.

Loads tasks exclusively from the Bridge L1 live payload tree.  Does not copy the
C15 executor body; host/worker/merge call into shared runtime helpers with a
Bridge freeze contract and 96+96 partition.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import socket
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

# Side-effect registration for TaskTypeRegistry.
import agentic_gov.task_types.housing_fund  # noqa: F401
from agentic_gov.schemas.task import CanonicalTask
from phase6.sr5_final_reward_v3_k8_runtime import (
    EXPECTED_BINDING_ID,
    EXPECTED_CONFIG_SHA256,
    OWNER_MONITORED_NO_TOTAL_CAP,
    FreezeContract,
    _atomic_write,
    load_resumable_pairs,
    run_freeze_bound_k8_adapter,
    runtime_code_sha256,
    validate_execution_identity,
)
from phase6.sr6_bridge_k8_freeze import (
    C15_CHECKPOINT,
    C15_CHECKPOINT_CONTENT_SHA256,
    C15_RUN_NAME,
    CANDIDATE_COUNT,
    DEFAULT_DATA_DIR,
    EPISODE_COUNT,
    EXPECTED_MERGED_AGENT_TREE_SHA256,
    WORKER_EPISODES,
    deterministic_two_worker_partition,
    load_bridge_freeze_contract,
)
from phase6.sr6_c15_rek8_executor import (
    AGENT_MODEL,
    DEFAULT_ADAPTER_CANDIDATES,
    HISTORICAL_TREE,
    SFT_BASE_FOR_LINEAGE,
    SIMULATOR_BASE,
    SIMULATOR_LORA,
    STREAM1_DIR,
    STREAM_PROTOCOL,
    C15VllmEpisodeExecutor,
    _load_identity,
    _NoHitChecker,
    _sha256_tree_v1,
    _sha_file,
    _utc_now,
    inventory_gpus,
    reward_config_and_binding,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUNTIME_AMENDMENT = (
    REPO_ROOT
    / "phase6/artifacts/sr6_bridge_k8_freeze_evidence/runtime_identity_amendment_20260726.json"
)
DEFAULT_OWNER_RECEIPT = REPO_ROOT / "phase6/artifacts/sr6_bridge_k8_owner_cuda_receipt.json"
MERGE_RECEIPT_PATH = (
    REPO_ROOT / "phase6/artifacts/sr6_c15_rek8_merge_gates_evidence/C15_MERGE_RECEIPT.json"
)


class BridgeK8ExecutorError(RuntimeError):
    """Host preflight or freeze-bound executor failure (fail closed)."""


def _read_json(path: Path, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise BridgeK8ExecutorError(f"{label} missing: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BridgeK8ExecutorError(f"{label} is unreadable: {path}") from exc
    if not isinstance(payload, dict):
        raise BridgeK8ExecutorError(f"{label} must be a JSON object")
    return payload


def load_runtime_amendment(
    path: Path,
    *,
    freeze_sha256: str,
) -> tuple[dict[str, Any], str]:
    payload = _read_json(path, "runtime identity amendment")
    digest = _sha_file(path)
    expected = {
        "schema_version": 1,
        "status": "AUTHORIZED_BRIDGE_K8_CLONE_RUNTIME_IDENTITY_AMENDMENT",
        "program": "bridge_l1_k8",
        "remote_host": "autodl-container-ajgk0b7384-b6d788f0",
        "freeze_sha256": freeze_sha256,
        "binding_id": EXPECTED_BINDING_ID,
        "config_sha256": EXPECTED_CONFIG_SHA256,
        "merge_receipt_tree_sha256": EXPECTED_MERGED_AGENT_TREE_SHA256,
        "serving_tree_sha256": "2cae82a50928eab499b20876e67ab0e0731dded69d5e1ae8b9cc93e69af9927b",
        "agent_weight_sha256": "0d38f30aaad49a1cc5a791bc82558e2f4e3bebc62c15d7fb3bcf44edba25a51a",
        "c15_checkpoint_content_sha256": C15_CHECKPOINT_CONTENT_SHA256,
        "enable_lora_agent": False,
        "episode_count": EPISODE_COUNT,
        "candidate_count": CANDIDATE_COUNT,
    }
    for key, value in expected.items():
        if payload.get(key) != value:
            raise BridgeK8ExecutorError(
                f"runtime identity amendment {key} drifted: {payload.get(key)!r} != {value!r}"
            )
    transition = payload.get("normalization_transition")
    if not isinstance(transition, Mapping):
        raise BridgeK8ExecutorError("runtime identity amendment lacks normalization transition")
    expected_transition = {
        "only_changed_relative_path": "tokenizer_config.json",
        "merge_receipt_sha256": "579073f506a3f85caed232bb91617cfb93028408d1f43ffaf66f3fc1aee9a9af",
        "serving_sha256": "b185a6c9e20d14bd07e5faf942cd6b30458a1fdc6b9fcd926888eac527f82d38",
    }
    for key, value in expected_transition.items():
        if transition.get(key) != value:
            raise BridgeK8ExecutorError(f"runtime identity amendment transition {key} drifted")
    normalization_path = REPO_ROOT / "src/agentic_gov/runtime/tokenizer_config.py"
    if transition.get("normalization_code_sha256") != _sha_file(normalization_path):
        raise BridgeK8ExecutorError("tokenizer normalization code hash drifted")
    if payload.get("merge_receipt_sha256") != _sha_file(MERGE_RECEIPT_PATH):
        raise BridgeK8ExecutorError("C15 merge receipt hash drifted")
    satellite = payload.get("satellite_tree_sha256")
    if not isinstance(satellite, Mapping):
        raise BridgeK8ExecutorError("runtime identity amendment lacks satellite tree pins")
    required_satellite = {
        "c15_adapter": "f905323bb7789656c13d5c10139894480f64f1156bb81be38dac36c30666f123",
        "simulator_model": HISTORICAL_TREE["simulator_model"],
        "simulator_lora": HISTORICAL_TREE["simulator_lora"],
        "simulator_tokenizer": HISTORICAL_TREE["simulator_tokenizer"],
        "stream1_dir": HISTORICAL_TREE["stream1_dir"],
    }
    if dict(satellite) != required_satellite:
        raise BridgeK8ExecutorError("runtime identity amendment satellite tree pins drifted")
    return payload, digest


def validate_owner_receipt(
    path: Path,
    *,
    receipt_sha256: str,
    amendment_sha256: str,
    freeze_sha256: str,
    schedule_sha256: str,
) -> dict[str, Any]:
    payload = _read_json(path, "owner CUDA receipt")
    actual = _sha_file(path)
    if actual != receipt_sha256:
        raise BridgeK8ExecutorError(
            f"owner CUDA receipt SHA drifted: {actual} != {receipt_sha256}"
        )
    expected = {
        "schema_version": 1,
        "document_type": "OWNER_AUTHORIZED_BRIDGE_L1_K8_CUDA_EXECUTION",
        "status": "AUTHORIZED_FOR_EXACT_BRIDGE_L1_K8_ONLY",
        "program": "bridge_l1_k8",
        "freeze_sha256": freeze_sha256,
        "schedule_sha256": schedule_sha256,
        "runtime_identity_amendment_sha256": amendment_sha256,
        "binding_id": EXPECTED_BINDING_ID,
        "config_sha256": EXPECTED_CONFIG_SHA256,
        "remote_host": "autodl-container-ajgk0b7384-b6d788f0",
        "episode_count": EPISODE_COUNT,
        "candidate_count": CANDIDATE_COUNT,
        "worker_episodes": WORKER_EPISODES,
        "gpu_count": 2,
        "external_provider_call_budget": 0,
    }
    for key, value in expected.items():
        if payload.get(key) != value:
            raise BridgeK8ExecutorError(
                f"owner CUDA receipt {key} drifted: {payload.get(key)!r} != {value!r}"
            )
    boundary = payload.get("authorization_boundary")
    expected_boundary = {
        "bridge_l1_k8_cuda": True,
        "admission": False,
        "bridge32": False,
        "training": False,
        "c15_c20": False,
        "c30": False,
        "final_holdout": False,
        "final_eval": False,
        "commit": False,
        "push": False,
    }
    if boundary != expected_boundary:
        raise BridgeK8ExecutorError("owner CUDA receipt authorization boundary drifted")
    return payload


def code_hashes() -> dict[str, str]:
    paths = {
        "runner_adapter_sha256": REPO_ROOT / "phase6/sr5_final_reward_v3_k8_runtime.py",
        "executor_sha256": Path(__file__),
        "c15_executor_sha256": REPO_ROOT / "phase6/sr6_c15_rek8_executor.py",
        "freeze_module_sha256": REPO_ROOT / "phase6/sr6_bridge_k8_freeze.py",
        "analyze_module_sha256": REPO_ROOT / "phase6/sr6_bridge_k8_analyze.py",
        "free_rollout_eval_sha256": REPO_ROOT / "phase6/free_rollout_eval.py",
        "reward_terminal_sha256": REPO_ROOT / "src/agentic_gov/reward/terminal.py",
        "reward_complete_sha256": REPO_ROOT / "src/agentic_gov/reward/complete.py",
        "reward_v3_binding_sha256": REPO_ROOT / "src/agentic_gov/reward/v3_config_binding.py",
    }
    return {name: _sha_file(path) for name, path in paths.items() if path.is_file()}


def remeasure_runtime_models(amendment: Mapping[str, Any]) -> dict[str, Any]:
    paths = {
        "agent_model": Path(AGENT_MODEL),
        "agent_tokenizer": Path(AGENT_MODEL),
        "simulator_model": Path(SIMULATOR_BASE),
        "simulator_lora": Path(SIMULATOR_LORA),
        "simulator_tokenizer": Path(SIMULATOR_LORA),
        "stream1_dir": Path(STREAM1_DIR),
    }
    measured: dict[str, Any] = {
        name: _sha256_tree_v1(path) for name, path in paths.items()
    }
    serving_tree = str(amendment["serving_tree_sha256"])
    for name in ("agent_model", "agent_tokenizer"):
        if measured[name]["tree_sha256"] != serving_tree:
            raise BridgeK8ExecutorError(
                f"{name} serving tree drifted: {measured[name]['tree_sha256']} != {serving_tree}"
            )
    merge_receipt = _read_json(MERGE_RECEIPT_PATH, "C15 merge receipt")
    merge_ledger = merge_receipt.get("output", {}).get("file_ledger")
    current_ledger = measured["agent_model"]["file_digests"]
    if not isinstance(merge_ledger, Mapping):
        raise BridgeK8ExecutorError("C15 merge receipt lacks output file ledger")
    if set(current_ledger) != set(merge_ledger):
        raise BridgeK8ExecutorError("merged C15 file set drifted")
    transition = amendment["normalization_transition"]
    changed_path = str(transition["only_changed_relative_path"])
    for relative, expected_sha in merge_ledger.items():
        if relative == changed_path:
            continue
        if current_ledger.get(relative) != expected_sha:
            raise BridgeK8ExecutorError(f"merged C15 file drifted: {relative}")
    if current_ledger.get(changed_path) != transition["serving_sha256"]:
        raise BridgeK8ExecutorError("merged C15 tokenizer_config serving digest drifted")
    if current_ledger.get("model.safetensors") != amendment["agent_weight_sha256"]:
        raise BridgeK8ExecutorError("merged C15 model weight digest drifted")

    satellite = amendment["satellite_tree_sha256"]
    for name in ("simulator_model", "simulator_lora", "simulator_tokenizer", "stream1_dir"):
        if measured[name]["tree_sha256"] != satellite[name]:
            raise BridgeK8ExecutorError(f"{name} tree drifted")
    adapter_path = Path(DEFAULT_ADAPTER_CANDIDATES[0])
    adapter_tree = _sha256_tree_v1(adapter_path)
    if adapter_tree["tree_sha256"] != satellite["c15_adapter"]:
        raise BridgeK8ExecutorError("C15 adapter lineage tree drifted")
    measured["c15_adapter_lineage"] = {
        **{key: value for key, value in adapter_tree.items() if key != "file_digests"},
        "formal_receipt_checkpoint_content_sha256": C15_CHECKPOINT_CONTENT_SHA256,
        "untouched_original": True,
    }
    measured["sft_base_lineage_path"] = SFT_BASE_FOR_LINEAGE
    return measured


def materialize_bridge_tasks(
    contract: FreezeContract, *, repo_root: Path = REPO_ROOT
) -> dict[str, CanonicalTask]:
    """Resolve skeleton rows only from Bridge L1 live task JSON files."""

    tasks: dict[str, CanonicalTask] = {}
    for skeleton_row in contract.skeleton:
        candidate = str(skeleton_row["prepared_candidate_id"])
        task_id = str(skeleton_row["task_id"])
        expected = str(skeleton_row["expected_terminal_action"])
        ref = skeleton_row.get("canonical_task_reference")
        if not isinstance(ref, Mapping):
            raise BridgeK8ExecutorError(f"skeleton lacks task reference: {candidate}")
        path = repo_root / str(ref["path"])
        if not path.is_file() or path.suffix != ".json":
            raise BridgeK8ExecutorError(f"bridge task payload missing: {path}")
        payload = path.read_bytes()
        digest = hashlib.sha256(payload).hexdigest()
        if digest != ref.get("file_sha256") or digest != skeleton_row.get("full_payload_identity", {}).get(
            "sha256"
        ):
            raise BridgeK8ExecutorError(f"bridge task sha drift for {candidate}")
        task = CanonicalTask.model_validate_json(payload)
        if task.task_id != task_id:
            raise BridgeK8ExecutorError(f"resolved task_id drift for {candidate}")
        if task.metadata.expected_terminal_action != expected:
            if task.metadata.expected_terminal_action is None:
                task = task.model_copy(
                    update={
                        "metadata": task.metadata.model_copy(
                            update={"expected_terminal_action": expected}
                        )
                    }
                )
            else:
                raise BridgeK8ExecutorError(
                    f"task expected_terminal_action mismatch for {candidate}: "
                    f"{task.metadata.expected_terminal_action} != {expected}"
                )
        if task.metadata.family_id != skeleton_row.get("family_id"):
            raise BridgeK8ExecutorError(f"family_id drift for {candidate}")
        tasks[task_id] = task
    if len(tasks) != CANDIDATE_COUNT:
        raise BridgeK8ExecutorError(f"expected {CANDIDATE_COUNT} unique bridge tasks, got {len(tasks)}")
    return tasks


def build_execution_identity(
    *,
    gpu_inventory: Mapping[str, Any],
    models: Mapping[str, Any],
    freeze_sha256: str,
    amendment: Mapping[str, Any],
    amendment_sha256: str,
    owner_receipt_sha256: str,
) -> dict[str, Any]:
    host = socket.gethostname()
    if host != amendment["remote_host"]:
        raise BridgeK8ExecutorError(
            f"host {host!r} is not the authorized execution host {amendment['remote_host']!r}"
        )
    if gpu_inventory.get("status") != "IDLE":
        raise BridgeK8ExecutorError("GPUs are not idle; refusing paid workload")
    hashes = code_hashes()
    if hashes.get("runner_adapter_sha256") != runtime_code_sha256():
        raise BridgeK8ExecutorError("runner adapter code hash internal mismatch")
    devices = gpu_inventory["devices"]
    identity = {
        "schema_version": 1,
        "status": "OWNER_AUTHORIZED_RUNTIME_IDENTITY",
        "remote_model": (
            f"path={AGENT_MODEL};tree_sha256={models['agent_model']['tree_sha256']};"
            f"serving=merged_full_bf16_no_enable_lora;"
            f"lineage_c15_run={C15_RUN_NAME};lineage_c15_checkpoint={C15_CHECKPOINT};"
            f"lineage_formal_pin={C15_CHECKPOINT_CONTENT_SHA256};"
            f"sft_base_lineage={SFT_BASE_FOR_LINEAGE};program=bridge_l1_k8"
        ),
        "agent_tokenizer": (
            f"path={AGENT_MODEL};tree_sha256={models['agent_tokenizer']['tree_sha256']}"
        ),
        "stream_protocol": STREAM_PROTOCOL,
        "simulator": (
            "base=/root/autodl-tmp/models/modelscope/Qwen__Qwen3-4B;"
            f"base_tree={models['simulator_model']['tree_sha256']};"
            "lora=/root/autodl-tmp/checkpoints/simulator_sft/qwen3_4b_lora_r64/checkpoint-2070;"
            f"lora_tree={models['simulator_lora']['tree_sha256']};"
            f"tokenizer_tree={models['simulator_tokenizer']['tree_sha256']}"
        ),
        "gpu_topology": (
            "two independent one-GPU vLLM workers; device_mapping={0:0,1:1}; "
            f"gpu0={devices[0]['uuid']}/{devices[0]['name']}/{devices[0]['memory_total']}; "
            f"gpu1={devices[1]['uuid']}/{devices[1]['name']}/{devices[1]['memory_total']}"
        ),
        "code_hashes": hashes,
        "hard_wallclock_cap_seconds": OWNER_MONITORED_NO_TOTAL_CAP,
        "remote_host": host,
        "freeze_sha256": freeze_sha256,
        "binding_id": EXPECTED_BINDING_ID,
        "config_sha256": EXPECTED_CONFIG_SHA256,
        "c15_checkpoint_content_sha256": C15_CHECKPOINT_CONTENT_SHA256,
        "merge_receipt_tree_sha256": EXPECTED_MERGED_AGENT_TREE_SHA256,
        "merged_agent_tree_sha256": amendment["serving_tree_sha256"],
        "agent_weight_sha256": amendment["agent_weight_sha256"],
        "runtime_identity_amendment_sha256": amendment_sha256,
        "owner_cuda_receipt_sha256": owner_receipt_sha256,
        "enable_lora_agent": False,
        "program": "bridge_l1_k8",
        "episode_count": EPISODE_COUNT,
        "candidate_count": CANDIDATE_COUNT,
        "measured_models": {
            key: {k: v for k, v in value.items() if k != "file_digests"}
            if isinstance(value, dict)
            else value
            for key, value in models.items()
        },
        "gpu_inventory": dict(gpu_inventory),
        "total_wallclock_timer": False,
        "external_provider_calls": 0,
        "provider_fallback": False,
        "sampling_claim": "BRIDGE_L1_C15_CHECKPOINT_BOUND_K8_DIFFICULTY_SCREEN_NOT_TRAINING",
        "measured_at_utc": _utc_now(),
    }
    validate_execution_identity(identity, allow_fake_identity=False)
    return identity


def write_partition_manifest(
    contract: FreezeContract,
    path: Path,
    *,
    amendment: Mapping[str, Any],
    amendment_sha256: str,
) -> dict[str, Any]:
    partition = deterministic_two_worker_partition(contract)
    payload = {
        "schema_version": 1,
        "program": "bridge_l1_k8",
        "freeze_sha256": contract.freeze_sha256,
        "schedule_sha256": contract.schedule_sha256,
        "binding_id": contract.binding_id,
        "config_sha256": contract.config_sha256,
        "worker_episodes": {"0": len(partition["0"]), "1": len(partition["1"])},
        "episode_ids": {"0": list(partition["0"]), "1": list(partition["1"])},
        "topology": "two independent single-GPU workers; no tensor parallelism",
        "c15_checkpoint_content_sha256": C15_CHECKPOINT_CONTENT_SHA256,
        "merge_receipt_tree_sha256": EXPECTED_MERGED_AGENT_TREE_SHA256,
        "merged_agent_tree_sha256": amendment["serving_tree_sha256"],
        "agent_weight_sha256": amendment["agent_weight_sha256"],
        "runtime_identity_amendment_sha256": amendment_sha256,
    }
    _atomic_write(path, payload)
    return payload


def run_host_preflight(
    output_dir: Path,
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    amendment_path: Path = DEFAULT_RUNTIME_AMENDMENT,
    owner_receipt_path: Path = DEFAULT_OWNER_RECEIPT,
    owner_receipt_sha256: str,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    contract = load_bridge_freeze_contract(
        data_dir / "bridge_k8_execution_freeze.json",
        data_dir / "bridge_k8_candidate_skeleton.jsonl",
        data_dir / "bridge_k8_episode_schedule.jsonl",
    )
    if len(contract.schedule) != EPISODE_COUNT:
        raise BridgeK8ExecutorError("freeze schedule is not exact 192")
    freeze = json.loads((data_dir / "bridge_k8_execution_freeze.json").read_text(encoding="utf-8"))
    if freeze.get("c15_identity", {}).get("serving_mode") != "ONE_TIME_OFFLINE_MERGED_FULL_BF16_NO_ENABLE_LORA":
        raise BridgeK8ExecutorError("freeze serving_mode is not merged full BF16")
    if freeze.get("c15_identity", {}).get("merged_agent_tree_sha256") != EXPECTED_MERGED_AGENT_TREE_SHA256:
        raise BridgeK8ExecutorError("freeze merged agent tree SHA drifted")
    amendment, amendment_sha256 = load_runtime_amendment(
        amendment_path,
        freeze_sha256=contract.freeze_sha256,
    )
    validate_owner_receipt(
        owner_receipt_path,
        receipt_sha256=owner_receipt_sha256,
        amendment_sha256=amendment_sha256,
        freeze_sha256=contract.freeze_sha256,
        schedule_sha256=contract.schedule_sha256,
    )
    # Prove tasks resolve before GPU work.
    materialize_bridge_tasks(contract)
    gpu = inventory_gpus(require_idle=True)
    models = remeasure_runtime_models(amendment)
    identity = build_execution_identity(
        gpu_inventory=gpu,
        models=models,
        freeze_sha256=contract.freeze_sha256,
        amendment=amendment,
        amendment_sha256=amendment_sha256,
        owner_receipt_sha256=owner_receipt_sha256,
    )
    partition = write_partition_manifest(
        contract,
        output_dir / "partition_manifest.json",
        amendment=amendment,
        amendment_sha256=amendment_sha256,
    )
    _atomic_write(output_dir / "gpu_inventory_before.json", gpu)
    _atomic_write(
        output_dir / "model_identity_remeasure.json",
        {
            key: ({k: v for k, v in value.items() if k != "file_digests"} if isinstance(value, dict) else value)
            for key, value in models.items()
        },
    )
    _atomic_write(output_dir / "execution_identity.json", identity)
    _atomic_write(
        output_dir / "preflight_report.json",
        {
            "schema_version": 1,
            "status": "PASS_READY_FOR_DUAL_WORKER_BRIDGE_L1_K8_MERGED",
            "program": "bridge_l1_k8",
            "freeze_sha256": contract.freeze_sha256,
            "binding_id": EXPECTED_BINDING_ID,
            "config_sha256": EXPECTED_CONFIG_SHA256,
            "c15_checkpoint_content_sha256": C15_CHECKPOINT_CONTENT_SHA256,
            "merged_agent_path": AGENT_MODEL,
            "merge_receipt_tree_sha256": EXPECTED_MERGED_AGENT_TREE_SHA256,
            "merged_agent_tree_sha256": amendment["serving_tree_sha256"],
            "agent_weight_sha256": amendment["agent_weight_sha256"],
            "runtime_identity_amendment_sha256": amendment_sha256,
            "owner_cuda_receipt_sha256": owner_receipt_sha256,
            "enable_lora_agent": False,
            "candidate_count": CANDIDATE_COUNT,
            "episode_count": EPISODE_COUNT,
            "hard_wallclock_cap_seconds": OWNER_MONITORED_NO_TOTAL_CAP,
            "total_wallclock_timer": False,
            "partition_worker_episodes": partition["worker_episodes"],
            "gpu_status": gpu["status"],
            "measured_at_utc": _utc_now(),
            "external_provider_calls": 0,
            "sampling_claim": "BRIDGE_L1_C15_CHECKPOINT_BOUND_K8_DIFFICULTY_SCREEN_NOT_TRAINING",
        },
    )
    return identity


async def _run_worker_async(
    *,
    output_dir: Path,
    identity: Mapping[str, Any],
    shard: str,
    episode_concurrency: int,
    data_dir: Path,
    amendment_path: Path,
) -> dict[str, int]:
    contract = load_bridge_freeze_contract(
        data_dir / "bridge_k8_execution_freeze.json",
        data_dir / "bridge_k8_candidate_skeleton.jsonl",
        data_dir / "bridge_k8_episode_schedule.jsonl",
    )
    amendment, amendment_sha256 = load_runtime_amendment(
        amendment_path,
        freeze_sha256=contract.freeze_sha256,
    )
    partition = deterministic_two_worker_partition(contract)
    if shard not in partition:
        raise BridgeK8ExecutorError(f"unknown shard {shard!r}")
    episode_ids = set(partition[shard])
    if len(episode_ids) != WORKER_EPISODES:
        raise BridgeK8ExecutorError(f"shard {shard} is not exact {WORKER_EPISODES} episodes")
    tasks = materialize_bridge_tasks(contract)
    shard_task_ids = {
        str(row["task_id"]) for row in contract.schedule if str(row["episode_id"]) in episode_ids
    }
    tasks = {task_id: task for task_id, task in tasks.items() if task_id in shard_task_ids}
    config, binding = reward_config_and_binding()
    measured = remeasure_runtime_models(amendment)
    if identity.get("merged_agent_tree_sha256") != measured["agent_model"]["tree_sha256"]:
        raise BridgeK8ExecutorError("execution identity serving tree drifted before worker")
    if identity.get("agent_weight_sha256") != amendment["agent_weight_sha256"]:
        raise BridgeK8ExecutorError("execution identity agent weight drifted before worker")
    if identity.get("runtime_identity_amendment_sha256") != amendment_sha256:
        raise BridgeK8ExecutorError("execution identity amendment SHA drifted before worker")
    if identity.get("remote_host") != socket.gethostname():
        raise BridgeK8ExecutorError("execution identity host drifted before worker")
    if identity.get("enable_lora_agent") is not False:
        raise BridgeK8ExecutorError("execution identity must set enable_lora_agent=false")
    executor_holder: dict[str, C15VllmEpisodeExecutor] = {}

    def factory(_identity: Mapping[str, Any]) -> C15VllmEpisodeExecutor:
        if "executor" not in executor_holder:
            executor_holder["executor"] = C15VllmEpisodeExecutor(
                tasks,
                max_turns=15,
                episode_concurrency=episode_concurrency,
            )
        return executor_holder["executor"]

    executor = factory(identity)
    await executor.start()
    try:
        return await run_freeze_bound_k8_adapter(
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
    finally:
        await executor.aclose()


def run_worker(
    *,
    output_dir: Path,
    identity_path: Path,
    shard: str,
    episode_concurrency: int = 8,
    data_dir: Path = DEFAULT_DATA_DIR,
    amendment_path: Path = DEFAULT_RUNTIME_AMENDMENT,
) -> dict[str, int]:
    identity = _load_identity(identity_path)
    import asyncio

    return asyncio.run(
        _run_worker_async(
            output_dir=output_dir,
            identity=identity,
            shard=shard,
            episode_concurrency=episode_concurrency,
            data_dir=data_dir,
            amendment_path=amendment_path,
        )
    )


def merge_pairs(
    shard_dirs: Sequence[Path], merged_dir: Path, identity: Mapping[str, Any], data_dir: Path
) -> int:
    contract = load_bridge_freeze_contract(
        data_dir / "bridge_k8_execution_freeze.json",
        data_dir / "bridge_k8_candidate_skeleton.jsonl",
        data_dir / "bridge_k8_episode_schedule.jsonl",
    )
    validate_execution_identity(identity, allow_fake_identity=False)
    merged_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for shard_dir in shard_dirs:
        pairs = shard_dir / "pairs"
        if not pairs.exists():
            continue
        for path in sorted(pairs.glob("*.json")):
            target = merged_dir / "pairs" / path.name
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                if target.read_bytes() != path.read_bytes():
                    raise BridgeK8ExecutorError(f"conflicting pair for {path.name}")
            else:
                target.write_bytes(path.read_bytes())
            count += 1
    loaded = load_resumable_pairs(contract, identity, merged_dir)
    if len(loaded) != count:
        raise BridgeK8ExecutorError("merged pair ledger is inconsistent")
    return count


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    pre = sub.add_parser("host-preflight", help="Remeasure GPU/merged-model/code identity")
    pre.add_argument("--output-dir", type=Path, required=True)
    pre.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    pre.add_argument("--runtime-amendment", type=Path, default=DEFAULT_RUNTIME_AMENDMENT)
    pre.add_argument("--owner-receipt", type=Path, default=DEFAULT_OWNER_RECEIPT)
    pre.add_argument("--owner-receipt-sha256", required=True)

    worker = sub.add_parser("worker", help="Run one single-GPU shard of Bridge L1 K8")
    worker.add_argument("--output-dir", type=Path, required=True)
    worker.add_argument("--identity", type=Path, required=True)
    worker.add_argument("--shard", choices=("0", "1"), required=True)
    worker.add_argument("--episode-concurrency", type=int, default=8)
    worker.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    worker.add_argument("--runtime-amendment", type=Path, default=DEFAULT_RUNTIME_AMENDMENT)

    merge = sub.add_parser("merge-pairs", help="Merge shard pair directories")
    merge.add_argument("--shard0", type=Path, required=True)
    merge.add_argument("--shard1", type=Path, required=True)
    merge.add_argument("--merged-dir", type=Path, required=True)
    merge.add_argument("--identity", type=Path, required=True)
    merge.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)

    args = parser.parse_args(argv)
    if args.command == "host-preflight":
        identity = run_host_preflight(
            args.output_dir,
            data_dir=args.data_dir,
            amendment_path=args.runtime_amendment,
            owner_receipt_path=args.owner_receipt,
            owner_receipt_sha256=args.owner_receipt_sha256,
        )
        print(json.dumps({"status": "PASS", "identity_status": identity["status"]}, sort_keys=True))
        return 0
    if args.command == "worker":
        summary = run_worker(
            output_dir=args.output_dir,
            identity_path=args.identity,
            shard=args.shard,
            episode_concurrency=args.episode_concurrency,
            data_dir=args.data_dir,
            amendment_path=args.runtime_amendment,
        )
        print(json.dumps(summary, sort_keys=True))
        return 0
    if args.command == "merge-pairs":
        identity = _load_identity(args.identity)
        count = merge_pairs([args.shard0, args.shard1], args.merged_dir, identity, args.data_dir)
        print(json.dumps({"merged_pairs": count}, sort_keys=True))
        return 0
    raise BridgeK8ExecutorError(f"unknown command {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
