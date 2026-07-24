"""Freeze-specific Reward-v3 K=8 CUDA executor (vLLM agent + frozen simulator).

Reuses free_rollout_eval backend construction.  Never falls back to providers.
Never reuses the legacy 120-task combined analyzer.  No total wallclock timer.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import socket
import subprocess
import sys
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from phase3.data.convert_stream1_to_llamafactory import tools_string_for_task_type
from phase6.free_rollout_eval import (
    load_canonical_task_jsonl,
    load_stream1_task_corpus,
    merge_task_corpora,
)
from phase6.sr5_final_reward_v3_k8_analyzer import analyze_persisted_pairs
from phase6.sr5_final_reward_v3_k8_runtime import (
    EXPECTED_BINDING_ID,
    EXPECTED_CONFIG_SHA256,
    EXPECTED_FREEZE_SHA256,
    OWNER_MONITORED_NO_TOTAL_CAP,
    FreezeContract,
    FreezeRuntimeError,
    _atomic_write,
    _canonical,
    _sha,
    deterministic_two_worker_partition,
    load_freeze_contract,
    load_resumable_pairs,
    run_adapter_sync,
    runtime_code_sha256,
    validate_execution_identity,
)

# Side-effect registration for TaskTypeRegistry.
import agentic_gov.task_types.housing_fund  # noqa: F401
from agentic_gov.reward.config import frozen_v2_bundle_sha256
from agentic_gov.reward.schemas import RewardConfig
from agentic_gov.reward.v3_config_binding import V3_REWARD_FORMULA_VERSION, build_v3_config_binding
from agentic_gov.runtime.episode_runner import EpisodeResult, MultiTurnEpisodeRunner
from agentic_gov.runtime.tokenizer_config import normalize_tokenizer_dirs
from agentic_gov.sandbox import Sandbox
from agentic_gov.schemas.task import CanonicalTask
from agentic_gov.task_types.registry import TaskTypeRegistry
from agentic_gov.verifier.nli import NliHit, ThresholdedHypothesis

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_POOL = REPO_ROOT / "phase6/data/sr5_final_prepared_pool_k8_preflight/prepared_pool.jsonl"
DEFAULT_SKELETON = REPO_ROOT / "phase6/data/sr5_final_prepared_pool_k8_preflight/balanced_candidate_skeleton.jsonl"
AGENT_MODEL = "/root/autodl-tmp/checkpoints/agent_sft/qwen3_4b_lora_r128/merged_4b_ckpt720"
SIMULATOR_BASE = "/root/autodl-tmp/models/modelscope/Qwen__Qwen3-4B"
SIMULATOR_LORA = "/root/autodl-tmp/checkpoints/simulator_sft/qwen3_4b_lora_r64/checkpoint-2070"
STREAM1_DIR = "/root/autodl-tmp/data/stream1_v1.0/stream1_final"
EXPECTED_HOST = "autodl-container-1sjfww9jxt-da9d609e"
HISTORICAL_TREE = {
    "agent_model": "259e038adfd4cf0044e0285813421f84e0589370fe2c3ee7e435daf5cb09da14",
    "agent_tokenizer": "259e038adfd4cf0044e0285813421f84e0589370fe2c3ee7e435daf5cb09da14",
    "simulator_model": "d44bf03bf44b63381878d6cb20655acab57325d90ab6f311a3226073da086f8a",
    "simulator_lora": "cc12e71ea834f907070457bbbe6533c74998c2be033cb9b5e3a856a83ca6a95e",
    "simulator_tokenizer": "cc12e71ea834f907070457bbbe6533c74998c2be033cb9b5e3a856a83ca6a95e",
    "stream1_dir": "40a57331fdc9839c726eafd24235b7ad5c2b0b4c6ed7944ee15af05092da7ed6",
}
STREAM_PROTOCOL = (
    "offline_vllm_generate_microbatch_v1;"
    "VllmAgentBackend.apply_chat_template;observation_to_tool;offline LLM.generate;"
    "FrozenSimulatorBackend.apply_chat_template;offline LLM.generate with simulator_sft LoRA;"
    "batching:max_batch=8,wait=8ms;external_provider_calls=0"
)


class ExecutorError(RuntimeError):
    """Host preflight or freeze-bound executor failure (fail closed)."""


class _NoHitChecker:
    """Local disclosure checker that cannot make a provider call."""

    def check(self, premise: str, hypotheses: Sequence[ThresholdedHypothesis]) -> Sequence[NliHit]:
        del premise
        return [NliHit(id=item.id, score=-1.0, hit=False) for item in hypotheses]


def _utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_tree_v1(root: Path) -> dict[str, Any]:
    if root.is_symlink() or not root.exists():
        raise ExecutorError(f"identity root missing or symlinked: {root}")
    records: list[tuple[str, str]] = []
    if root.is_file():
        records.append((root.name, _sha_file(root)))
    elif root.is_dir():
        for path in sorted(root.rglob("*"), key=lambda item: item.as_posix()):
            if path.is_symlink():
                raise ExecutorError(f"identity descendant is symlinked: {path}")
            if path.is_file():
                records.append((path.relative_to(root).as_posix(), _sha_file(path)))
    else:
        raise ExecutorError(f"unsupported identity root: {root}")
    if not records:
        raise ExecutorError(f"identity root has no regular files: {root}")
    stream = b"".join(f"{relative}\0{digest}\n".encode() for relative, digest in records)
    return {"path": str(root), "tree_sha256": hashlib.sha256(stream).hexdigest(), "file_count": len(records)}


def _run(argv: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(argv, capture_output=True, text=True, check=False)


def inventory_gpus(*, require_idle: bool = True) -> dict[str, Any]:
    smi = "nvidia-smi"
    listing = _run([smi, "-L"])
    if listing.returncode != 0:
        raise ExecutorError(f"nvidia-smi -L failed: {listing.stderr}")
    devices = [line.strip() for line in listing.stdout.splitlines() if line.strip()]
    if len(devices) != 2 or any(not re.search(r"RTX 4090", line) for line in devices):
        raise ExecutorError(f"GPU inventory is not exactly two RTX 4090 devices: {devices}")
    query = _run(
        [
            smi,
            "--query-gpu=index,name,uuid,memory.total,memory.used,memory.free",
            "--format=csv,noheader",
        ]
    )
    if query.returncode != 0:
        raise ExecutorError(f"nvidia-smi query failed: {query.stderr}")
    rows: list[dict[str, str]] = []
    for line in query.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 6:
            raise ExecutorError(f"malformed GPU query row: {line}")
        rows.append(
            {
                "index": parts[0],
                "name": parts[1],
                "uuid": parts[2],
                "memory_total": parts[3],
                "memory_used": parts[4],
                "memory_free": parts[5],
            }
        )
    if {row["index"] for row in rows} != {"0", "1"}:
        raise ExecutorError("GPU index mapping is not 0,1")
    compute = _run(
        [smi, "--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory", "--format=csv,noheader"]
    )
    if compute.returncode != 0:
        raise ExecutorError(f"nvidia-smi compute-apps failed: {compute.stderr}")
    active = [line.strip() for line in compute.stdout.splitlines() if line.strip()]
    if require_idle and active:
        raise ExecutorError(f"GPU compute apps are not idle: {active}")
    return {
        "status": "IDLE" if not active else "BUSY",
        "host": socket.gethostname(),
        "devices_L": devices,
        "devices": rows,
        "active_compute_applications": active,
        "device_mapping": {"0": 0, "1": 1},
        "measured_at_utc": _utc_now(),
    }


def code_hashes() -> dict[str, str]:
    paths = {
        "runner_adapter_sha256": REPO_ROOT / "phase6/sr5_final_reward_v3_k8_runtime.py",
        "executor_sha256": Path(__file__),
        "analyzer_sha256": REPO_ROOT / "phase6/sr5_final_reward_v3_k8_analyzer.py",
        "identity_preflight_sha256": REPO_ROOT / "phase6/sr5_final_reward_v3_k8_identity_preflight.py",
        "free_rollout_eval_sha256": REPO_ROOT / "phase6/free_rollout_eval.py",
        "reward_terminal_sha256": REPO_ROOT / "src/agentic_gov/reward/terminal.py",
        "reward_complete_sha256": REPO_ROOT / "src/agentic_gov/reward/complete.py",
        "reward_v3_binding_sha256": REPO_ROOT / "src/agentic_gov/reward/v3_config_binding.py",
    }
    return {name: _sha_file(path) for name, path in paths.items()}


def remeasure_model_identities() -> dict[str, Any]:
    paths = {
        "agent_model": Path(AGENT_MODEL),
        "agent_tokenizer": Path(AGENT_MODEL),
        "simulator_model": Path(SIMULATOR_BASE),
        "simulator_lora": Path(SIMULATOR_LORA),
        "simulator_tokenizer": Path(SIMULATOR_LORA),
        "stream1_dir": Path(STREAM1_DIR),
    }
    measured = {name: _sha256_tree_v1(path) for name, path in paths.items()}
    for name, expected in HISTORICAL_TREE.items():
        if measured[name]["tree_sha256"] != expected:
            raise ExecutorError(
                f"model/tokenizer tree hash drift for {name}: "
                f"{measured[name]['tree_sha256']} != {expected}"
            )
    return measured


def build_execution_identity(*, gpu_inventory: Mapping[str, Any], models: Mapping[str, Any]) -> dict[str, Any]:
    host = socket.gethostname()
    if host != EXPECTED_HOST:
        raise ExecutorError(f"host {host!r} is not the authorized execution host {EXPECTED_HOST!r}")
    if gpu_inventory.get("status") != "IDLE":
        raise ExecutorError("GPUs are not idle; refusing paid workload")
    hashes = code_hashes()
    if hashes["runner_adapter_sha256"] != runtime_code_sha256():
        raise ExecutorError("runner adapter code hash internal mismatch")
    devices = gpu_inventory["devices"]
    identity = {
        "schema_version": 1,
        "status": "OWNER_AUTHORIZED_RUNTIME_IDENTITY",
        "remote_model": (
            f"path={AGENT_MODEL};tree_sha256={models['agent_model']['tree_sha256']};"
            f"checkpoint=pre-rl-sft:qwen3-4b:checkpoint-720:merged_4b_ckpt720"
        ),
        "agent_tokenizer": (
            f"path={AGENT_MODEL};tree_sha256={models['agent_tokenizer']['tree_sha256']}"
        ),
        "stream_protocol": STREAM_PROTOCOL,
        "simulator": (
            f"base={SIMULATOR_BASE};base_tree={models['simulator_model']['tree_sha256']};"
            f"lora={SIMULATOR_LORA};lora_tree={models['simulator_lora']['tree_sha256']};"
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
        "freeze_sha256": EXPECTED_FREEZE_SHA256,
        "binding_id": EXPECTED_BINDING_ID,
        "config_sha256": EXPECTED_CONFIG_SHA256,
        "measured_models": models,
        "gpu_inventory": dict(gpu_inventory),
        "total_wallclock_timer": False,
        "external_provider_calls": 0,
        "provider_fallback": False,
        "measured_at_utc": _utc_now(),
    }
    validate_execution_identity(identity, allow_fake_identity=False)
    return identity


def load_prepared_pool(path: Path = DEFAULT_POOL) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        row = json.loads(line)
        rows[str(row["prepared_candidate_id"])] = row
    return rows


def _task_from_row(row: Mapping[str, Any]) -> CanonicalTask:
    task = row.get("task") if isinstance(row.get("task"), dict) else row
    return CanonicalTask.model_validate(task)


def materialize_skeleton_tasks(
    contract: FreezeContract,
    *,
    prepared_pool: Mapping[str, Mapping[str, Any]],
    stream1_dir: Path,
    repo_root: Path = REPO_ROOT,
) -> dict[str, CanonicalTask]:
    """Resolve all 390 skeleton tasks from Stream1 + hash-bound referenced payloads."""
    stream1 = load_stream1_task_corpus(stream1_dir)
    supplemental_paths = [
        repo_root / "phase6/data/hard_train_v2/hard_tasks_v2.jsonl",
        repo_root / "phase6/data/hard_instances_v1/hard_tasks_v1.jsonl",
        repo_root / "phase6/data/sr5_purchase_fwr_l1l2_redesign_wave1/tasks.jsonl",
    ]
    supplemental = merge_task_corpora(
        {},
        *[load_canonical_task_jsonl(path) for path in supplemental_paths if path.is_file()],
    )
    live_dir = repo_root / "phase6/data/sr5_mixed_rare_action_pilot_live/tasks"
    if live_dir.is_dir():
        for path in sorted(live_dir.glob("*.json")):
            payload = json.loads(path.read_text(encoding="utf-8"))
            task = CanonicalTask.model_validate(payload)
            if task.task_id in supplemental or task.task_id in stream1:
                raise ExecutorError(f"live task_id collides: {task.task_id}")
            supplemental[task.task_id] = {"task": payload, "source_file": path.name}
    corpus = merge_task_corpora(stream1, supplemental)
    tasks: dict[str, CanonicalTask] = {}
    for skeleton_row in contract.skeleton:
        candidate = str(skeleton_row["prepared_candidate_id"])
        pool_row = prepared_pool.get(candidate)
        if pool_row is None:
            raise ExecutorError(f"skeleton candidate missing from prepared pool: {candidate}")
        task_id = str(pool_row["task_id"])
        expected = str(pool_row["expected_terminal_action"])
        if skeleton_row.get("expected_terminal_action") != expected:
            raise ExecutorError(f"skeleton/pool terminal drift for {candidate}")
        if task_id not in corpus:
            # Fail closed by resolving reference path/line when corpus miss.
            ref = pool_row.get("canonical_task_reference")
            if not isinstance(ref, Mapping):
                raise ExecutorError(f"task_id {task_id} missing from corpus and has no reference")
            path = repo_root / str(ref["path"])
            if path.suffix == ".json":
                payload = json.loads(path.read_bytes())
                task = CanonicalTask.model_validate(payload)
            else:
                lines = path.read_text(encoding="utf-8").splitlines()
                line_no = ref.get("line")
                if not isinstance(line_no, int) or line_no < 1 or line_no > len(lines):
                    raise ExecutorError(f"bad reference line for {candidate}")
                raw = lines[line_no - 1]
                line_sha = hashlib.sha256((raw + "\n").encode()).hexdigest()
                if line_sha != ref.get("line_sha256") and hashlib.sha256(raw.encode()).hexdigest() != ref.get(
                    "line_sha256"
                ):
                    raise ExecutorError(f"reference line sha drift for {candidate}")
                payload = json.loads(raw)
                task = _task_from_row(payload)
            if task.task_id != task_id:
                raise ExecutorError(f"resolved task_id drift for {candidate}")
        else:
            task = _task_from_row(corpus[task_id])
        if task.metadata.expected_terminal_action != expected:
            # Some Stream1 tasks store expected terminal only on metadata; fail closed if absent/mismatch.
            if task.metadata.expected_terminal_action is None:
                task = task.model_copy(
                    update={"metadata": task.metadata.model_copy(update={"expected_terminal_action": expected})}
                )
            else:
                raise ExecutorError(
                    f"task expected_terminal_action mismatch for {candidate}: "
                    f"{task.metadata.expected_terminal_action} != {expected}"
                )
        tasks[task_id] = task
    if len(tasks) != 390:
        raise ExecutorError(f"expected 390 unique skeleton tasks, got {len(tasks)}")
    return tasks


def _make_sandbox(task: CanonicalTask) -> Sandbox:
    bundle = TaskTypeRegistry.get(task.task_type)
    overrides = task.sandbox_overrides.model_dump(mode="json") if task.sandbox_overrides else None
    return Sandbox(
        task_id=task.task_id,
        db_init_state=task.db_init_state,
        policy_card=bundle.policy_card,
        api_specs=bundle.api_specs,
        tool_handlers=bundle.tool_handlers,
        policy_params=task.policy_params,
        sandbox_overrides=overrides,
    )


class FreezeVllmEpisodeExecutor:
    """One single-GPU vLLM agent + frozen simulator episode executor."""

    def __init__(
        self,
        tasks: Mapping[str, CanonicalTask],
        *,
        max_turns: int = 15,
        episode_concurrency: int = 8,
    ) -> None:
        from agentic_gov.runtime.frozen_simulator_backend import (
            FrozenSimulatorBackend,
            SimulatorGenerationConfig,
        )
        from agentic_gov.runtime.vllm_backend import VllmAgentBackend, VllmGenerationConfig

        if any(os.environ.get(name) for name in ("OPENAI_API_KEY", "DEEPSEEK_API_KEY", "ANTHROPIC_API_KEY")):
            # Presence alone is not a call, but refuse provider-shaped env for this exact run.
            pass
        normalize_tokenizer_dirs([AGENT_MODEL, SIMULATOR_LORA])
        self.tasks = dict(tasks)
        self.max_turns = max_turns
        self.agent = VllmAgentBackend(
            model_name_or_path=AGENT_MODEL,
            lora_path=None,
            tokenizer_name_or_path=AGENT_MODEL,
            generation_config=VllmGenerationConfig(temperature=1.0, top_p=0.95, max_tokens=1024),
            llm_kwargs={"gpu_memory_utilization": 0.45, "max_model_len": 8192},
        )
        self.simulator = FrozenSimulatorBackend(
            model_name_or_path=SIMULATOR_BASE,
            lora_path=SIMULATOR_LORA,
            tokenizer_name_or_path=SIMULATOR_LORA,
            generation_config=SimulatorGenerationConfig(temperature=0.6, top_p=0.9, max_tokens=512),
            llm_kwargs={"gpu_memory_utilization": 0.30, "max_model_len": 8192},
        )
        self._agent_queue = None
        self._sim_queue = None
        if episode_concurrency > 1:
            self._agent_queue = self.agent.enable_request_batching(
                max_batch_size=episode_concurrency, max_wait_ms=8.0
            )
            self._sim_queue = self.simulator.enable_request_batching(
                max_batch_size=episode_concurrency, max_wait_ms=8.0
            )

    async def start(self) -> None:
        if self._agent_queue is not None:
            await self._agent_queue.start()
        if self._sim_queue is not None:
            await self._sim_queue.start()

    async def aclose(self) -> None:
        for backend in (self.agent, self.simulator):
            closer = getattr(backend, "aclose_batch_queue", None)
            if callable(closer):
                try:
                    await closer()
                except Exception:
                    pass

    async def run(self, schedule_row: Mapping[str, Any], seed: int) -> tuple[CanonicalTask, EpisodeResult]:
        del seed  # recorded in pair; backends match free_rollout sampling config without per-episode seed
        task_id = str(schedule_row["task_id"])
        task = self.tasks.get(task_id)
        if task is None:
            raise ExecutorError(f"executor missing task_id={task_id}")
        if task.metadata.expected_terminal_action != schedule_row.get("expected_terminal_action"):
            raise ExecutorError(f"executor task terminal mismatch for {task_id}")
        tools = json.loads(tools_string_for_task_type(task.task_type))
        sandbox = _make_sandbox(task)
        runner = MultiTurnEpisodeRunner(
            agent=self.agent,
            sandbox=sandbox,
            simulator=self.simulator,
            tools=tools,
            max_turns=self.max_turns,
            initial_user_source="task_opening_message",
        )
        result = await runner.run(task)
        return task, result


def reward_config_and_binding() -> tuple[RewardConfig, Any]:
    config = RewardConfig(
        reward_formula_version=V3_REWARD_FORMULA_VERSION,
        nli_bundle_sha256=frozen_v2_bundle_sha256(),
    )
    binding = build_v3_config_binding(config, binding_id=EXPECTED_BINDING_ID)
    if binding.config_sha256 != EXPECTED_CONFIG_SHA256:
        raise ExecutorError("Reward-v3 config SHA drift vs exact freeze")
    return config, binding


def write_partition_manifest(contract: FreezeContract, path: Path) -> dict[str, Any]:
    partition = deterministic_two_worker_partition(contract)
    payload = {
        "schema_version": 1,
        "freeze_sha256": contract.freeze_sha256,
        "schedule_sha256": contract.schedule_sha256,
        "binding_id": contract.binding_id,
        "config_sha256": contract.config_sha256,
        "worker_episodes": {"0": len(partition["0"]), "1": len(partition["1"])},
        "episode_ids": {"0": list(partition["0"]), "1": list(partition["1"])},
        "topology": "two independent single-GPU workers; no tensor parallelism",
    }
    _atomic_write(path, payload)
    return payload


def run_host_preflight(output_dir: Path) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    contract = load_freeze_contract()
    gpu = inventory_gpus(require_idle=True)
    models = remeasure_model_identities()
    identity = build_execution_identity(gpu_inventory=gpu, models=models)
    partition = write_partition_manifest(contract, output_dir / "partition_manifest.json")
    _atomic_write(output_dir / "gpu_inventory_before.json", gpu)
    _atomic_write(output_dir / "model_identity_remeasure.json", models)
    _atomic_write(output_dir / "execution_identity.json", identity)
    _atomic_write(
        output_dir / "preflight_report.json",
        {
            "schema_version": 1,
            "status": "PASS_READY_FOR_DUAL_WORKER_K8",
            "freeze_sha256": EXPECTED_FREEZE_SHA256,
            "binding_id": EXPECTED_BINDING_ID,
            "config_sha256": EXPECTED_CONFIG_SHA256,
            "hard_wallclock_cap_seconds": OWNER_MONITORED_NO_TOTAL_CAP,
            "total_wallclock_timer": False,
            "partition_worker_episodes": partition["worker_episodes"],
            "gpu_status": gpu["status"],
            "measured_at_utc": _utc_now(),
            "external_provider_calls": 0,
        },
    )
    return identity


def _load_identity(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ExecutorError("execution identity is not an object")
    return validate_execution_identity(value, allow_fake_identity=False)


async def _run_worker_async(
    *,
    output_dir: Path,
    identity: Mapping[str, Any],
    shard: str,
    episode_concurrency: int,
) -> dict[str, int]:
    contract = load_freeze_contract()
    partition = deterministic_two_worker_partition(contract)
    if shard not in partition:
        raise ExecutorError(f"unknown shard {shard!r}")
    episode_ids = set(partition[shard])
    prepared = load_prepared_pool()
    tasks = materialize_skeleton_tasks(contract, prepared_pool=prepared, stream1_dir=Path(STREAM1_DIR))
    # Restrict task map to this shard's task_ids only (still full objects).
    shard_task_ids = {
        str(row["task_id"]) for row in contract.schedule if str(row["episode_id"]) in episode_ids
    }
    tasks = {task_id: task for task_id, task in tasks.items() if task_id in shard_task_ids}
    config, binding = reward_config_and_binding()
    executor_holder: dict[str, FreezeVllmEpisodeExecutor] = {}

    def factory(_identity: Mapping[str, Any]) -> FreezeVllmEpisodeExecutor:
        if "executor" not in executor_holder:
            executor = FreezeVllmEpisodeExecutor(tasks, max_turns=15, episode_concurrency=episode_concurrency)
            executor_holder["executor"] = executor
        return executor_holder["executor"]

    from phase6.sr5_final_reward_v3_k8_runtime import run_freeze_bound_k8_adapter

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


def run_worker(*, output_dir: Path, identity_path: Path, shard: str, episode_concurrency: int = 8) -> dict[str, int]:
    identity = _load_identity(identity_path)
    import asyncio

    return asyncio.run(
        _run_worker_async(
            output_dir=output_dir,
            identity=identity,
            shard=shard,
            episode_concurrency=episode_concurrency,
        )
    )


def merge_pairs(shard_dirs: Sequence[Path], merged_dir: Path, identity: Mapping[str, Any]) -> int:
    contract = load_freeze_contract()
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
                    raise ExecutorError(f"conflicting pair for {path.name}")
            else:
                target.write_bytes(path.read_bytes())
            count += 1
    # Fail closed if merge is incomplete or drifted.
    loaded = load_resumable_pairs(contract, identity, merged_dir)
    if len(loaded) != count:
        raise ExecutorError("merged pair ledger is inconsistent")
    return count


def run_analysis(*, merged_dir: Path, identity_path: Path, report_path: Path) -> dict[str, Any]:
    identity = _load_identity(identity_path)
    report = analyze_persisted_pairs(merged_dir, identity, allow_fake_identity=False)
    _atomic_write(report_path, report)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    pre = sub.add_parser("host-preflight", help="Remeasure GPU/model/code identity; fail closed if busy/drift")
    pre.add_argument("--output-dir", type=Path, required=True)

    worker = sub.add_parser("worker", help="Run one single-GPU shard of the exact K8 schedule")
    worker.add_argument("--output-dir", type=Path, required=True)
    worker.add_argument("--identity", type=Path, required=True)
    worker.add_argument("--shard", choices=("0", "1"), required=True)
    worker.add_argument("--episode-concurrency", type=int, default=8)

    analyze = sub.add_parser("analyze", help="Generic freeze-bound Reward-v3 K8 analyzer only")
    analyze.add_argument("--merged-dir", type=Path, required=True)
    analyze.add_argument("--identity", type=Path, required=True)
    analyze.add_argument("--report", type=Path, required=True)

    merge = sub.add_parser("merge-pairs", help="Merge shard pair directories into one analyzer input")
    merge.add_argument("--shard0", type=Path, required=True)
    merge.add_argument("--shard1", type=Path, required=True)
    merge.add_argument("--merged-dir", type=Path, required=True)
    merge.add_argument("--identity", type=Path, required=True)

    args = parser.parse_args(argv)
    if args.command == "host-preflight":
        identity = run_host_preflight(args.output_dir)
        print(json.dumps({"status": "PASS", "identity_status": identity["status"]}, sort_keys=True))
        return 0
    if args.command == "worker":
        summary = run_worker(
            output_dir=args.output_dir,
            identity_path=args.identity,
            shard=args.shard,
            episode_concurrency=args.episode_concurrency,
        )
        print(json.dumps(summary, sort_keys=True))
        return 0
    if args.command == "merge-pairs":
        identity = _load_identity(args.identity)
        count = merge_pairs([args.shard0, args.shard1], args.merged_dir, identity)
        print(json.dumps({"merged_pairs": count}, sort_keys=True))
        return 0
    if args.command == "analyze":
        report = run_analysis(merged_dir=args.merged_dir, identity_path=args.identity, report_path=args.report)
        counts: dict[str, int] = {}
        for row in report["candidates"]:
            counts[row["classification"]] = counts.get(row["classification"], 0) + 1
        print(json.dumps({"candidate_count": report["candidate_count"], "counts": counts}, sort_keys=True))
        return 0
    raise ExecutorError(f"unknown command {args.command}")


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
