"""C15 re-K8 CUDA executor: fresh SFT base + exact C15 adapter, dual-GPU 1264.

Reuses free_rollout_eval backends and sr5_final_reward_v3_k8_runtime adapter.
Never reuses legacy 120-task analyzer.  Provider fallback forbidden.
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
from phase6.sr5_final_reward_v3_k8_runtime import (
    EXPECTED_BINDING_ID,
    EXPECTED_CONFIG_SHA256,
    OWNER_MONITORED_NO_TOTAL_CAP,
    FreezeContract,
    FreezeRuntimeError,
    _atomic_write,
    load_resumable_pairs,
    run_freeze_bound_k8_adapter,
    runtime_code_sha256,
    validate_execution_identity,
)
from phase6.sr6_c15_rek8_freeze import (
    C15_CHECKPOINT,
    C15_CHECKPOINT_CONTENT_SHA256,
    C15_REMOTE_RUN,
    C15_RUN_NAME,
    CANDIDATE_COUNT,
    DEFAULT_DATA_DIR,
    EPISODE_COUNT,
    WORKER_EPISODES,
    deterministic_two_worker_partition,
    load_c15_freeze_contract,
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
# ADR D3: one-time offline merged full BF16; never serve C15 via enable_lora.
AGENT_MODEL = (
    "/root/autodl-tmp/checkpoints/agent_c15_merged/"
    "c0c15_0724_084538_ckpt0015_merged_bf16"
)
EXPECTED_MERGED_AGENT_TREE_SHA256 = (
    "78945fab6837f06c3174605104146c7af6a39755372bec266b71c8ee273cab0f"
)
SFT_BASE_FOR_LINEAGE = "/root/autodl-tmp/checkpoints/agent_sft/qwen3_4b_lora_r128/merged_4b_ckpt720"
DEFAULT_ADAPTER_CANDIDATES = (
    f"{C15_REMOTE_RUN}/.art/agentic-gov-phase6-grpo/models/agent-grpo-{C15_RUN_NAME}/checkpoints/{C15_CHECKPOINT}",
)
SIMULATOR_BASE = "/root/autodl-tmp/models/modelscope/Qwen__Qwen3-4B"
SIMULATOR_LORA = "/root/autodl-tmp/checkpoints/simulator_sft/qwen3_4b_lora_r64/checkpoint-2070"
STREAM1_DIR = "/root/autodl-tmp/data/stream1_v1.0/stream1_final"
EXPECTED_HOST = "autodl-container-1sjfww9jxt-da9d609e"
HISTORICAL_TREE = {
    "agent_model": EXPECTED_MERGED_AGENT_TREE_SHA256,
    "agent_tokenizer": EXPECTED_MERGED_AGENT_TREE_SHA256,
    "simulator_model": "d44bf03bf44b63381878d6cb20655acab57325d90ab6f311a3226073da086f8a",
    "simulator_lora": "cc12e71ea834f907070457bbbe6533c74998c2be033cb9b5e3a856a83ca6a95e",
    "simulator_tokenizer": "cc12e71ea834f907070457bbbe6533c74998c2be033cb9b5e3a856a83ca6a95e",
    "stream1_dir": "40a57331fdc9839c726eafd24235b7ad5c2b0b4c6ed7944ee15af05092da7ed6",
}
STREAM_PROTOCOL = (
    "offline_vllm_generate_microbatch_v1;"
    "VllmAgentBackend.apply_chat_template;observation_to_tool;offline LLM.generate;"
    "FrozenSimulatorBackend.apply_chat_template;offline LLM.generate with simulator_sft LoRA;"
    "batching:max_batch=8,wait=8ms;external_provider_calls=0;"
    "agent_serving=merged_full_bf16_no_enable_lora;"
    f"lineage_c15={C15_RUN_NAME}:{C15_CHECKPOINT}:{C15_CHECKPOINT_CONTENT_SHA256}"
)


class ExecutorError(RuntimeError):
    """Host preflight or freeze-bound executor failure (fail closed)."""


class _NoHitChecker:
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
    return {
        "path": str(root),
        "tree_sha256": hashlib.sha256(stream).hexdigest(),
        "file_count": len(records),
        "file_digests": {relative: digest for relative, digest in records},
    }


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
        "freeze_module_sha256": REPO_ROOT / "phase6/sr6_c15_rek8_freeze.py",
        "analyze_module_sha256": REPO_ROOT / "phase6/sr6_c15_rek8_analyze.py",
        "free_rollout_eval_sha256": REPO_ROOT / "phase6/free_rollout_eval.py",
        "reward_terminal_sha256": REPO_ROOT / "src/agentic_gov/reward/terminal.py",
        "reward_complete_sha256": REPO_ROOT / "src/agentic_gov/reward/complete.py",
        "reward_v3_binding_sha256": REPO_ROOT / "src/agentic_gov/reward/v3_config_binding.py",
    }
    return {name: _sha_file(path) for name, path in paths.items() if path.is_file()}


def resolve_adapter_path(explicit: str | None = None) -> Path:
    candidates = [Path(explicit)] if explicit else [Path(p) for p in DEFAULT_ADAPTER_CANDIDATES]
    # Also scan .art tree for numbered checkpoint dirs matching C15_CHECKPOINT.
    art_root = Path(C15_REMOTE_RUN) / ".art"
    if art_root.is_dir():
        for path in sorted(art_root.rglob(C15_CHECKPOINT)):
            if path.is_dir():
                candidates.append(path)
    seen: set[str] = set()
    for path in candidates:
        key = str(path)
        if key in seen:
            continue
        seen.add(key)
        if path.is_dir() and any(path.iterdir()):
            return path
    raise ExecutorError(
        f"C15 adapter checkpoint {C15_CHECKPOINT} not found under {C15_REMOTE_RUN}"
    )


def adapter_content_sha256(adapter_path: Path) -> dict[str, Any]:
    """Content hash over all regular files under the adapter checkpoint dir."""
    measured = _sha256_tree_v1(adapter_path)
    # Prefer a single-file content digest if the receipt used file-level content SHA.
    # Fail closed unless measured tree or a known marker matches the pinned identity.
    if measured["tree_sha256"] == C15_CHECKPOINT_CONTENT_SHA256:
        return {**measured, "match_mode": "tree_sha256", "matched": True}
    # Fallback: hash of concatenated sorted file digests without paths (content-only bag).
    bag = hashlib.sha256(
        b"".join(f"{digest}\n".encode() for digest in sorted(measured["file_digests"].values()))
    ).hexdigest()
    if bag == C15_CHECKPOINT_CONTENT_SHA256:
        return {**measured, "content_bag_sha256": bag, "match_mode": "content_bag", "matched": True}
    # Fallback: adapter_model.safetensors sole content hash (common ART pin).
    for name in ("adapter_model.safetensors", "model.safetensors", "pytorch_model.bin"):
        target = adapter_path / name
        if target.is_file():
            digest = _sha_file(target)
            if digest == C15_CHECKPOINT_CONTENT_SHA256:
                return {
                    **measured,
                    "primary_weight_file": name,
                    "primary_weight_sha256": digest,
                    "match_mode": "primary_weight_file",
                    "matched": True,
                }
    # Fallback: hash of all weight bytes in name-sorted order.
    weight_files = [
        path
        for path in sorted(adapter_path.rglob("*"))
        if path.is_file() and path.suffix in {".safetensors", ".bin", ".pt", ".pth"}
    ]
    if weight_files:
        digest = hashlib.sha256()
        for path in weight_files:
            digest.update(path.name.encode())
            digest.update(b"\0")
            with path.open("rb") as handle:
                while chunk := handle.read(8 * 1024 * 1024):
                    digest.update(chunk)
            digest.update(b"\n")
        weight_sha = digest.hexdigest()
        if weight_sha == C15_CHECKPOINT_CONTENT_SHA256:
            return {
                **measured,
                "weight_stream_sha256": weight_sha,
                "weight_files": [p.name for p in weight_files],
                "match_mode": "weight_stream",
                "matched": True,
            }
    raise ExecutorError(
        "C15 adapter content hash mismatch: "
        f"tree={measured['tree_sha256']} bag={bag} "
        f"expected={C15_CHECKPOINT_CONTENT_SHA256} path={adapter_path}"
    )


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
    # Lineage: original C15 adapter remains on disk and is never mutated.
    adapter_path = resolve_adapter_path(None)
    adapter_tree = _sha256_tree_v1(adapter_path)
    measured["c15_adapter_lineage"] = {
        **{k: v for k, v in adapter_tree.items() if k != "file_digests"},
        "formal_receipt_checkpoint_content_sha256": C15_CHECKPOINT_CONTENT_SHA256,
        "untouched_original": True,
    }
    measured["sft_base_lineage_path"] = SFT_BASE_FOR_LINEAGE
    return measured


def build_execution_identity(
    *,
    gpu_inventory: Mapping[str, Any],
    models: Mapping[str, Any],
    freeze_sha256: str,
) -> dict[str, Any]:
    host = socket.gethostname()
    if host != EXPECTED_HOST:
        raise ExecutorError(f"host {host!r} is not the authorized execution host {EXPECTED_HOST!r}")
    if gpu_inventory.get("status") != "IDLE":
        raise ExecutorError("GPUs are not idle; refusing paid workload")
    hashes = code_hashes()
    if hashes.get("runner_adapter_sha256") != runtime_code_sha256():
        raise ExecutorError("runner adapter code hash internal mismatch")
    devices = gpu_inventory["devices"]
    identity = {
        "schema_version": 1,
        "status": "OWNER_AUTHORIZED_RUNTIME_IDENTITY",
        "remote_model": (
            f"path={AGENT_MODEL};tree_sha256={models['agent_model']['tree_sha256']};"
            f"serving=merged_full_bf16_no_enable_lora;"
            f"lineage_c15_run={C15_RUN_NAME};lineage_c15_checkpoint={C15_CHECKPOINT};"
            f"lineage_formal_pin={C15_CHECKPOINT_CONTENT_SHA256};"
            f"sft_base_lineage={SFT_BASE_FOR_LINEAGE}"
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
        "freeze_sha256": freeze_sha256,
        "binding_id": EXPECTED_BINDING_ID,
        "config_sha256": EXPECTED_CONFIG_SHA256,
        "c15_checkpoint_content_sha256": C15_CHECKPOINT_CONTENT_SHA256,
        "merged_agent_tree_sha256": EXPECTED_MERGED_AGENT_TREE_SHA256,
        "enable_lora_agent": False,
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
        "sampling_claim": "C15_INDEPENDENT_K8_ROUTING_SAMPLE_NOT_SEED_PAIRED_NOT_REPLAY_EQUIVALENT",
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
    if len(tasks) != CANDIDATE_COUNT:
        raise ExecutorError(f"expected {CANDIDATE_COUNT} unique skeleton tasks, got {len(tasks)}")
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


class C15VllmEpisodeExecutor:
    """One single-GPU vLLM agent (merged full C15 BF16, no enable_lora) + frozen simulator."""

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

        normalize_tokenizer_dirs([AGENT_MODEL, SIMULATOR_LORA])
        self.tasks = dict(tasks)
        self.max_turns = max_turns
        # ADR D3: dense merged full model only — lora_path must stay None.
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
        del seed  # recorded in pair; not consumed by backends (same as SFT K8)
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
        "c15_checkpoint_content_sha256": C15_CHECKPOINT_CONTENT_SHA256,
    }
    _atomic_write(path, payload)
    return payload


def run_host_preflight(
    output_dir: Path,
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    contract = load_c15_freeze_contract(
        data_dir / "c15_rek8_execution_freeze.json",
        data_dir / "c15_rek8_candidate_skeleton.jsonl",
        data_dir / "c15_rek8_episode_schedule.jsonl",
    )
    if len(contract.schedule) != EPISODE_COUNT:
        raise ExecutorError("freeze schedule is not exact 1264")
    # Fail closed if freeze still points at LoRA serving.
    freeze = json.loads((data_dir / "c15_rek8_execution_freeze.json").read_text(encoding="utf-8"))
    if freeze.get("c15_identity", {}).get("serving_mode") != "ONE_TIME_OFFLINE_MERGED_FULL_BF16_NO_ENABLE_LORA":
        raise ExecutorError("freeze serving_mode is not merged full BF16")
    if freeze.get("c15_identity", {}).get("merged_agent_tree_sha256") != EXPECTED_MERGED_AGENT_TREE_SHA256:
        raise ExecutorError("freeze merged agent tree SHA drifted")
    gpu = inventory_gpus(require_idle=True)
    models = remeasure_model_identities()
    identity = build_execution_identity(
        gpu_inventory=gpu,
        models=models,
        freeze_sha256=contract.freeze_sha256,
    )
    partition = write_partition_manifest(contract, output_dir / "partition_manifest.json")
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
            "status": "PASS_READY_FOR_DUAL_WORKER_C15_REK8_MERGED",
            "freeze_sha256": contract.freeze_sha256,
            "binding_id": EXPECTED_BINDING_ID,
            "config_sha256": EXPECTED_CONFIG_SHA256,
            "c15_checkpoint_content_sha256": C15_CHECKPOINT_CONTENT_SHA256,
            "merged_agent_path": AGENT_MODEL,
            "merged_agent_tree_sha256": EXPECTED_MERGED_AGENT_TREE_SHA256,
            "enable_lora_agent": False,
            "hard_wallclock_cap_seconds": OWNER_MONITORED_NO_TOTAL_CAP,
            "total_wallclock_timer": False,
            "partition_worker_episodes": partition["worker_episodes"],
            "gpu_status": gpu["status"],
            "measured_at_utc": _utc_now(),
            "external_provider_calls": 0,
            "sampling_claim": "C15_INDEPENDENT_K8_ROUTING_SAMPLE_NOT_SEED_PAIRED_NOT_REPLAY_EQUIVALENT",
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
    data_dir: Path,
) -> dict[str, int]:
    contract = load_c15_freeze_contract(
        data_dir / "c15_rek8_execution_freeze.json",
        data_dir / "c15_rek8_candidate_skeleton.jsonl",
        data_dir / "c15_rek8_episode_schedule.jsonl",
    )
    partition = deterministic_two_worker_partition(contract)
    if shard not in partition:
        raise ExecutorError(f"unknown shard {shard!r}")
    episode_ids = set(partition[shard])
    prepared = load_prepared_pool()
    tasks = materialize_skeleton_tasks(contract, prepared_pool=prepared, stream1_dir=Path(STREAM1_DIR))
    shard_task_ids = {
        str(row["task_id"]) for row in contract.schedule if str(row["episode_id"]) in episode_ids
    }
    tasks = {task_id: task for task_id, task in tasks.items() if task_id in shard_task_ids}
    config, binding = reward_config_and_binding()
    # Re-verify merged agent tree immediately before backend init.
    measured = _sha256_tree_v1(Path(AGENT_MODEL))
    if measured["tree_sha256"] != EXPECTED_MERGED_AGENT_TREE_SHA256:
        raise ExecutorError(
            f"merged agent tree drift before worker: {measured['tree_sha256']} "
            f"!= {EXPECTED_MERGED_AGENT_TREE_SHA256}"
        )
    if identity.get("enable_lora_agent") is not False:
        raise ExecutorError("execution identity must set enable_lora_agent=false")
    executor_holder: dict[str, C15VllmEpisodeExecutor] = {}

    def factory(_identity: Mapping[str, Any]) -> C15VllmEpisodeExecutor:
        if "executor" not in executor_holder:
            executor = C15VllmEpisodeExecutor(
                tasks,
                max_turns=15,
                episode_concurrency=episode_concurrency,
            )
            executor_holder["executor"] = executor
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
        )
    )


def merge_pairs(shard_dirs: Sequence[Path], merged_dir: Path, identity: Mapping[str, Any], data_dir: Path) -> int:
    contract = load_c15_freeze_contract(
        data_dir / "c15_rek8_execution_freeze.json",
        data_dir / "c15_rek8_candidate_skeleton.jsonl",
        data_dir / "c15_rek8_episode_schedule.jsonl",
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
                    raise ExecutorError(f"conflicting pair for {path.name}")
            else:
                target.write_bytes(path.read_bytes())
            count += 1
    loaded = load_resumable_pairs(contract, identity, merged_dir)
    if len(loaded) != count:
        raise ExecutorError("merged pair ledger is inconsistent")
    return count


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    pre = sub.add_parser("host-preflight", help="Remeasure GPU/merged-model/code identity")
    pre.add_argument("--output-dir", type=Path, required=True)
    pre.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)

    worker = sub.add_parser("worker", help="Run one single-GPU shard of the C15 re-K8 schedule")
    worker.add_argument("--output-dir", type=Path, required=True)
    worker.add_argument("--identity", type=Path, required=True)
    worker.add_argument("--shard", choices=("0", "1"), required=True)
    worker.add_argument("--episode-concurrency", type=int, default=8)
    worker.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)

    merge = sub.add_parser("merge-pairs", help="Merge shard pair directories")
    merge.add_argument("--shard0", type=Path, required=True)
    merge.add_argument("--shard1", type=Path, required=True)
    merge.add_argument("--merged-dir", type=Path, required=True)
    merge.add_argument("--identity", type=Path, required=True)
    merge.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)

    args = parser.parse_args(argv)
    if args.command == "host-preflight":
        identity = run_host_preflight(args.output_dir, data_dir=args.data_dir)
        print(json.dumps({"status": "PASS", "identity_status": identity["status"]}, sort_keys=True))
        return 0
    if args.command == "worker":
        summary = run_worker(
            output_dir=args.output_dir,
            identity_path=args.identity,
            shard=args.shard,
            episode_concurrency=args.episode_concurrency,
            data_dir=args.data_dir,
        )
        print(json.dumps(summary, sort_keys=True))
        return 0
    if args.command == "merge-pairs":
        identity = _load_identity(args.identity)
        count = merge_pairs([args.shard0, args.shard1], args.merged_dir, identity, args.data_dir)
        print(json.dumps({"merged_pairs": count}, sort_keys=True))
        return 0
    raise ExecutorError(f"unknown command {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
