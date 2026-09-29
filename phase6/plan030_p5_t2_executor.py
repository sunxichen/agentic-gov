"""P5-T2 difficulty-calibration probe CUDA executor (thin T2 adaptation).

Thin T2-specific adaptation of the sr6 c15rek8 K8 executor
(``phase6/sr6_c15_rek8_executor.py`` - which is C15-bound and cannot be
reused as-is: it hard-codes the C15 merged-tree check, the C15 adapter hash,
and the 1,264-episode C15 schedule).  This module consumes the T2 freeze
(``p5_t2_execution_freeze.json`` + ``p5_t2_episode_schedule.jsonl``, 1,152
episodes) and drives the same backend building blocks
(``VllmAgentBackend`` + ``FrozenSimulatorBackend`` + sandbox +
``MultiTurnEpisodeRunner``) on the ckpt720 merged agent base.

Scope declaration: this module itself never loads a model and never touches a
GPU - backends are constructed only inside the executor factory invoked by the
worker, after every host preflight gate has passed (same seam as the sr5/sr6
K8 runtime).  Provider fallback is forbidden; seeds are recorded but never
consumed by backends.

The c15rek8 executor file remains untouched (frozen P4 mechanism, read-only).
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import re
import socket
import subprocess
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from phase3.data.convert_stream1_to_llamafactory import tools_string_for_task_type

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
from phase6.plan030_p5_t2_freeze import (
    AGENT_IDENTITY,
    AGENT_PATH,
    CANDIDATE_COUNT,
    DEFAULT_EVIDENCE_DIR,
    EPISODE_COUNT,
    FREEZE_FILE,
    PACKET_SELF_SHA256,
    SAMPLING_CLAIM_FULL,
    SCHEDULE_FILE,
    SIMULATOR_BASE,
    SIMULATOR_LORA,
    SKELETON_FILE,
    K,
    deterministic_two_worker_partition,
    load_t2_freeze_contract,
)
from phase6.sr5_final_reward_v3_k8_runtime import (
    EXPECTED_BINDING_ID,
    EXPECTED_CONFIG_SHA256,
    OWNER_MONITORED_NO_TOTAL_CAP,
    FreezeContract,
    _atomic_write,
    _canonical,
    _sha,
    load_resumable_pairs,
    run_freeze_bound_k8_adapter,
    runtime_code_sha256,
    validate_execution_identity,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = REPO_ROOT / "phase6/data/plan030_p5_t3a_pilot_live_v1/tasks.jsonl"
DEFAULT_PACKET = (
    REPO_ROOT / "phase6/artifacts/plan030_p5_t2_probe_spec_evidence/probe_request_packet.json"
)
DEFAULT_RECEIPT = (
    REPO_ROOT
    / "phase6/artifacts/plan030_p5_t2_probe_evidence/owner_probe_gpu_authorization_receipt.json"
)
DEFAULT_DATA_DIR = DEFAULT_EVIDENCE_DIR
RESULTS_FILE = "episode_results.jsonl"

__all__ = [
    "AGENT_IDENTITY",
    "AGENT_PATH",
    "CANDIDATE_COUNT",
    "DEFAULT_EVIDENCE_DIR",
    "DEFAULT_MANIFEST",
    "DEFAULT_PACKET",
    "DEFAULT_RECEIPT",
    "EPISODE_COUNT",
    "FREEZE_FILE",
    "PACKET_SELF_SHA256",
    "RESULTS_FILE",
    "SAMPLING_CLAIM_FULL",
    "SCHEDULE_FILE",
    "SIMULATOR_BASE",
    "SIMULATOR_LORA",
    "SKELETON_FILE",
    "K",
    "T2ExecutorError",
    "build_execution_identity",
    "code_hashes",
    "deterministic_two_worker_partition",
    "emit_episode_results",
    "inventory_gpus",
    "main",
    "materialize_t2_tasks",
    "merge_pairs",
    "remeasure_model_identities",
    "reward_config_and_binding",
    "run_host_preflight",
    "run_worker",
    "verify_receipt_binding",
    "write_partition_manifest",
]

STREAM_PROTOCOL = (
    "offline_vllm_generate_microbatch_v1;"
    "VllmAgentBackend.apply_chat_template;observation_to_tool;offline LLM.generate;"
    "FrozenSimulatorBackend.apply_chat_template;offline LLM.generate with simulator_sft LoRA;"
    "batching:max_batch=8,wait=8ms;external_provider_calls=0;"
    "agent_serving=merged_full_bf16_no_enable_lora;"
    f"agent_identity={AGENT_IDENTITY}"
)


class T2ExecutorError(RuntimeError):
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
        raise T2ExecutorError(f"identity root missing or symlinked: {root}")
    records: list[tuple[str, str]] = []
    if root.is_file():
        records.append((root.name, _sha_file(root)))
    elif root.is_dir():
        for path in sorted(root.rglob("*"), key=lambda item: item.as_posix()):
            if path.is_symlink():
                raise T2ExecutorError(f"identity descendant is symlinked: {path}")
            if path.is_file():
                records.append((path.relative_to(root).as_posix(), _sha_file(path)))
    else:
        raise T2ExecutorError(f"unsupported identity root: {root}")
    if not records:
        raise T2ExecutorError(f"identity root has no regular files: {root}")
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
    """nvidia-smi inventory of exactly two idle RTX 4090 devices (GPU host)."""
    smi = "nvidia-smi"
    listing = _run([smi, "-L"])
    if listing.returncode != 0:
        raise T2ExecutorError(f"nvidia-smi -L failed: {listing.stderr}")
    devices = [line.strip() for line in listing.stdout.splitlines() if line.strip()]
    if len(devices) != 2 or any(not re.search(r"RTX 4090", line) for line in devices):
        raise T2ExecutorError(f"GPU inventory is not exactly two RTX 4090 devices: {devices}")
    query = _run(
        [
            smi,
            "--query-gpu=index,name,uuid,memory.total,memory.used,memory.free",
            "--format=csv,noheader",
        ]
    )
    if query.returncode != 0:
        raise T2ExecutorError(f"nvidia-smi query failed: {query.stderr}")
    rows: list[dict[str, str]] = []
    for line in query.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 6:
            raise T2ExecutorError(f"malformed GPU query row: {line}")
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
        raise T2ExecutorError("GPU index mapping is not 0,1")
    compute = _run(
        [
            smi,
            "--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory",
            "--format=csv,noheader",
        ]
    )
    if compute.returncode != 0:
        raise T2ExecutorError(f"nvidia-smi compute-apps failed: {compute.stderr}")
    active = [line.strip() for line in compute.stdout.splitlines() if line.strip()]
    if require_idle and active:
        raise T2ExecutorError(f"GPU compute apps are not idle: {active}")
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
        "freeze_module_sha256": REPO_ROOT / "phase6/plan030_p5_t2_freeze.py",
        "analyze_module_sha256": REPO_ROOT / "phase6/plan030_p5_t2_analyze.py",
        "free_rollout_eval_sha256": REPO_ROOT / "phase6/free_rollout_eval.py",
        "reward_terminal_sha256": REPO_ROOT / "src/agentic_gov/reward/terminal.py",
        "reward_complete_sha256": REPO_ROOT / "src/agentic_gov/reward/complete.py",
        "reward_v3_binding_sha256": REPO_ROOT / "src/agentic_gov/reward/v3_config_binding.py",
    }
    return {name: _sha_file(path) for name, path in paths.items() if path.is_file()}


def remeasure_model_identities() -> dict[str, Any]:
    """Measure agent (ckpt720 merged) + simulator trees; no C15 merged checks."""
    paths = {
        "agent_model": Path(AGENT_PATH),
        "agent_tokenizer": Path(AGENT_PATH),
        "simulator_model": Path(SIMULATOR_BASE),
        "simulator_lora": Path(SIMULATOR_LORA),
        "simulator_tokenizer": Path(SIMULATOR_LORA),
    }
    return {name: _sha256_tree_v1(path) for name, path in paths.items()}


def build_execution_identity(
    *,
    gpu_inventory: Mapping[str, Any],
    models: Mapping[str, Any],
    freeze_sha256: str,
    receipt: Mapping[str, Any],
) -> dict[str, Any]:
    if gpu_inventory.get("status") != "IDLE":
        raise T2ExecutorError("GPUs are not idle; refusing paid workload")
    hashes = code_hashes()
    if hashes.get("runner_adapter_sha256") != runtime_code_sha256():
        raise T2ExecutorError("runner adapter code hash internal mismatch")
    devices = gpu_inventory["devices"]
    identity = {
        "schema_version": 1,
        "status": "OWNER_AUTHORIZED_RUNTIME_IDENTITY",
        "remote_model": (
            f"path={AGENT_PATH};tree_sha256={models['agent_model']['tree_sha256']};"
            f"serving=merged_full_bf16_no_enable_lora;identity={AGENT_IDENTITY}"
        ),
        "agent_tokenizer": (
            f"path={AGENT_PATH};tree_sha256={models['agent_tokenizer']['tree_sha256']}"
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
        "remote_host": socket.gethostname(),
        "freeze_sha256": freeze_sha256,
        "binding_id": EXPECTED_BINDING_ID,
        "config_sha256": EXPECTED_CONFIG_SHA256,
        "agent_identity": AGENT_IDENTITY,
        "agent_lora_path": None,
        "enable_lora_agent": False,
        "measured_models": {
            key: {k: v for k, v in value.items() if k != "file_digests"}
            if isinstance(value, dict)
            else value
            for key, value in models.items()
        },
        "gpu_inventory": dict(gpu_inventory),
        "owner_decision_id": receipt.get("owner_decision_id"),
        "total_wallclock_timer": False,
        "external_provider_calls": 0,
        "provider_fallback": False,
        "sampling_claim": SAMPLING_CLAIM_FULL,
        "measured_at_utc": _utc_now(),
    }
    validate_execution_identity(identity, allow_fake_identity=False)
    return identity


def _require_receipt(condition: bool, message: str) -> None:
    if not condition:
        raise T2ExecutorError(f"GPU receipt binding FAIL-CLOSED: {message}")


def verify_receipt_binding(
    packet: Mapping[str, Any],
    receipt: Mapping[str, Any],
    contract: FreezeContract,
) -> dict[str, Any]:
    """Fail-closed check of the orchestrator-recorded GPU receipt vs freeze."""
    del contract
    exact = receipt.get("exact_bindings")
    if not isinstance(exact, Mapping):
        raise T2ExecutorError("GPU receipt lacks exact_bindings")
    _require_receipt(
        exact.get("probe_packet_sha256") == packet.get("packet_self_sha256"),
        "receipt probe packet sha drift",
    )
    _require_receipt(
        exact.get("probe_packet_sha256") == PACKET_SELF_SHA256,
        "receipt binds a different packet self-sha",
    )
    _require_receipt(exact.get("episodes") == EPISODE_COUNT, "receipt episodes drift")
    _require_receipt(exact.get("k") == K, "receipt k drift")
    _require_receipt(exact.get("min_per_cell") == 12, "receipt min_per_cell drift")
    _require_receipt(exact.get("target_count") == CANDIDATE_COUNT, "receipt target_count drift")
    _require_receipt(exact.get("checkpoint") == AGENT_IDENTITY, "receipt checkpoint identity drift")
    _require_receipt(exact.get("agent_path") == AGENT_PATH, "receipt agent path drift")
    _require_receipt(
        exact.get("judge_config_sha256") == EXPECTED_CONFIG_SHA256,
        "receipt judge config sha drift",
    )
    _require_receipt(exact.get("simulator_base") == SIMULATOR_BASE, "receipt simulator base drift")
    _require_receipt(exact.get("simulator_lora") == SIMULATOR_LORA, "receipt simulator lora drift")
    _require_receipt(
        receipt.get("status") == "AUTHORIZED_P5_T2_PROBE_GPU_ONLY",
        "receipt status is not owner-authorized GPU-only",
    )
    _require_receipt(
        receipt.get("decision_recorded_by") == "orchestrator",
        "receipt must be orchestrator-recorded",
    )
    _require_receipt(
        receipt.get("self_authorization_forbidden") is True,
        "receipt must forbid self-authorization",
    )
    boundaries = receipt.get("authorization_boundaries")
    _require_receipt(isinstance(boundaries, Mapping), "receipt lacks authorization_boundaries")
    assert isinstance(boundaries, Mapping)
    for key, value in boundaries.items():
        if key != "pilot_families_barred_from_final_holdout":
            _require_receipt(value is False, f"receipt forbidden authorization drift: {key}")
    _require_receipt(
        boundaries.get("pilot_families_barred_from_final_holdout") is True,
        "pilot families must be barred from the final holdout",
    )
    return {
        "owner_decision_id": receipt.get("owner_decision_id"),
        "host": exact.get("host"),
        "gpus": exact.get("gpus"),
        "published_commit": exact.get("published_commit"),
        "scope": exact.get("scope"),
        "episodes": exact.get("episodes"),
        "k": exact.get("k"),
        "judge_config_sha256": exact.get("judge_config_sha256"),
        "probe_packet_sha256": exact.get("probe_packet_sha256"),
        "pilot_manifest_sha256": exact.get("pilot_manifest_sha256"),
    }


def materialize_t2_tasks(contract: FreezeContract, manifest_path: Path) -> dict[str, CanonicalTask]:
    """Materialize the 144 pilot CanonicalTasks and bind them to the freeze."""
    tasks: dict[str, CanonicalTask] = {}
    for line_no, line in enumerate(manifest_path.read_bytes().splitlines(), 1):
        if not line.strip():
            raise T2ExecutorError(f"blank pilot manifest row: line {line_no}")
        payload = json.loads(line)
        task_payload = payload.get("task")
        if not isinstance(task_payload, Mapping):
            raise T2ExecutorError(f"pilot manifest row {line_no}: no task payload")
        task = CanonicalTask.model_validate(dict(task_payload))
        skeleton_row = next(
            (row for row in contract.skeleton if row["task_id"] == task.task_id), None
        )
        if skeleton_row is None:
            raise T2ExecutorError(f"manifest task {task.task_id} not in T2 freeze skeleton")
        if task.metadata.expected_terminal_action != skeleton_row.get("expected_terminal_action"):
            raise T2ExecutorError(f"task terminal mismatch for {task.task_id}")
        if str(task.task_type) != skeleton_row.get("task_type"):
            raise T2ExecutorError(f"task_type mismatch for {task.task_id}")
        if str(task.metadata.family_id) != skeleton_row.get("family_id"):
            raise T2ExecutorError(f"family mismatch for {task.task_id}")
        if str(payload.get("difficulty_level")) != skeleton_row.get("difficulty_level"):
            raise T2ExecutorError(f"difficulty mismatch for {task.task_id}")
        tasks[task.task_id] = task
    if len(tasks) != CANDIDATE_COUNT:
        raise T2ExecutorError(f"expected {CANDIDATE_COUNT} unique pilot tasks, got {len(tasks)}")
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


class P5T2VllmEpisodeExecutor:
    """One single-GPU vLLM agent (ckpt720 merged base, no LoRA) + frozen simulator."""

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

        normalize_tokenizer_dirs([AGENT_PATH, SIMULATOR_LORA])
        self.tasks = dict(tasks)
        self.max_turns = max_turns
        # ADR D3: dense merged full model only - lora_path must stay None.
        self.agent = VllmAgentBackend(
            model_name_or_path=AGENT_PATH,
            lora_path=None,
            tokenizer_name_or_path=AGENT_PATH,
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
                with contextlib.suppress(Exception):
                    await closer()

    async def run(self, schedule_row: Mapping[str, Any], seed: int) -> tuple[CanonicalTask, EpisodeResult]:
        del seed  # recorded in pair; never consumed by backends (same policy as sr6 K8)
        task_id = str(schedule_row["task_id"])
        task = self.tasks.get(task_id)
        if task is None:
            raise T2ExecutorError(f"executor missing task_id={task_id}")
        if task.metadata.expected_terminal_action != schedule_row.get("expected_terminal_action"):
            raise T2ExecutorError(f"executor task terminal mismatch for {task_id}")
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
        raise T2ExecutorError("Reward-v3 config SHA drift vs exact freeze")
    return config, binding


def _load_contract(data_dir: Path) -> FreezeContract:
    return load_t2_freeze_contract(
        data_dir / FREEZE_FILE,
        data_dir / SKELETON_FILE,
        data_dir / SCHEDULE_FILE,
    )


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
        "agent_identity": AGENT_IDENTITY,
    }
    _atomic_write(path, payload)
    return payload


def run_host_preflight(
    output_dir: Path,
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    packet_path: Path = DEFAULT_PACKET,
    receipt_path: Path = DEFAULT_RECEIPT,
    manifest_path: Path = DEFAULT_MANIFEST,
    gpu_inventory: Mapping[str, Any] | None = None,
    models: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """T2 host preflight; all gates fail closed before any backend construction.

    ``gpu_inventory`` / ``models`` are injectable for CPU tests; when None the
    live nvidia-smi / model-tree measurements are taken (GPU host only).
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    contract = _load_contract(data_dir)
    if len(contract.schedule) != EPISODE_COUNT:
        raise T2ExecutorError(f"freeze schedule is not exact {EPISODE_COUNT}")
    freeze = json.loads((data_dir / FREEZE_FILE).read_text(encoding="utf-8"))
    if freeze.get("agent_identity", {}).get("checkpoint_identity") != AGENT_IDENTITY:
        raise T2ExecutorError("freeze agent identity is not the ckpt720 identity")
    packet = json.loads(packet_path.read_bytes())
    if not isinstance(packet, dict) or packet.get("packet_self_sha256") != PACKET_SELF_SHA256:
        raise T2ExecutorError("probe packet self-sha drift")
    receipt = json.loads(receipt_path.read_bytes())
    if not isinstance(receipt, dict):
        raise T2ExecutorError("GPU receipt is not an object")
    receipt_facts = verify_receipt_binding(packet, receipt, contract)
    if socket.gethostname() != receipt_facts.get("host"):
        raise T2ExecutorError(
            f"host {socket.gethostname()!r} is not the authorized host "
            f"{receipt_facts.get('host')!r}"
        )
    # Manifest content identity must reproduce the packet's manifest_sha256.
    from phase6.plan030_p5_t2_freeze import load_t2_manifest

    _manifest_rows, manifest_meta = load_t2_manifest(manifest_path)
    if manifest_meta["manifest_sha256"] != packet["task_manifest"]["manifest_sha256"]:
        raise T2ExecutorError("pilot manifest content identity drifts from the probe packet")
    source_verified = manifest_meta["source_sha256"] == packet["task_manifest"]["source_sha256"]

    gpu = dict(gpu_inventory) if gpu_inventory is not None else inventory_gpus(require_idle=True)
    measured = dict(models) if models is not None else remeasure_model_identities()
    identity = build_execution_identity(
        gpu_inventory=gpu,
        models=measured,
        freeze_sha256=contract.freeze_sha256,
        receipt=receipt,
    )
    partition = write_partition_manifest(contract, output_dir / "partition_manifest.json")
    _atomic_write(output_dir / "gpu_inventory_before.json", gpu)
    _atomic_write(
        output_dir / "model_identity_remeasure.json",
        {
            key: ({k: v for k, v in value.items() if k != "file_digests"} if isinstance(value, dict) else value)
            for key, value in measured.items()
        },
    )
    _atomic_write(output_dir / "execution_identity.json", identity)
    _atomic_write(
        output_dir / "preflight_report.json",
        {
            "schema_version": 1,
            "status": "PASS_READY_FOR_DUAL_WORKER_P5_T2_K8",
            "freeze_sha256": contract.freeze_sha256,
            "binding_id": EXPECTED_BINDING_ID,
            "config_sha256": EXPECTED_CONFIG_SHA256,
            "agent_identity": AGENT_IDENTITY,
            "agent_path": AGENT_PATH,
            "agent_lora_path": None,
            "packet_self_sha256": PACKET_SELF_SHA256,
            "owner_decision_id": receipt_facts["owner_decision_id"],
            "hard_wallclock_cap_seconds": OWNER_MONITORED_NO_TOTAL_CAP,
            "total_wallclock_timer": False,
            "partition_worker_episodes": partition["worker_episodes"],
            "gpu_status": gpu["status"],
            "manifest_source_sha256_verified": source_verified,
            "manifest_source_sha256": manifest_meta["source_sha256"],
            "manifest_sha256": manifest_meta["manifest_sha256"],
            "measured_at_utc": _utc_now(),
            "external_provider_calls": 0,
            "sampling_claim": SAMPLING_CLAIM_FULL,
        },
    )
    return identity


def _load_identity(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise T2ExecutorError("execution identity is not an object")
    return validate_execution_identity(value, allow_fake_identity=False)


async def _run_worker_async(
    *,
    output_dir: Path,
    identity: Mapping[str, Any],
    shard: str,
    episode_concurrency: int,
    data_dir: Path,
    manifest_path: Path,
) -> dict[str, int]:
    contract = _load_contract(data_dir)
    partition = deterministic_two_worker_partition(contract)
    if shard not in partition:
        raise T2ExecutorError(f"unknown shard {shard!r}")
    episode_ids = set(partition[shard])
    tasks = materialize_t2_tasks(contract, manifest_path)
    shard_task_ids = {
        str(row["task_id"]) for row in contract.schedule if str(row["episode_id"]) in episode_ids
    }
    tasks = {task_id: task for task_id, task in tasks.items() if task_id in shard_task_ids}
    config, binding = reward_config_and_binding()
    if identity.get("enable_lora_agent") is not False:
        raise T2ExecutorError("execution identity must set enable_lora_agent=false")
    executor_holder: dict[str, P5T2VllmEpisodeExecutor] = {}

    def factory(_identity: Mapping[str, Any]) -> P5T2VllmEpisodeExecutor:
        if "executor" not in executor_holder:
            executor = P5T2VllmEpisodeExecutor(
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
    manifest_path: Path = DEFAULT_MANIFEST,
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
            manifest_path=manifest_path,
        )
    )


def emit_episode_results(
    contract: FreezeContract,
    merged_dir: Path,
    identity: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Derive per-episode result rows (analyzer input contract) from merged pairs.

    One row per pair detail (status COMPLETE) plus one row per rejected episode
    (status INFRA_FAILURE, valid=false).  Rows are the analyzer's input
    contract: episode_id / task_id / rollout_index / strict_success (0|1) /
    r_complete / r_terminal / r_state / valid / reason / episode_seed / ...
    """
    pairs = load_resumable_pairs(contract, identity, merged_dir)
    rows: list[dict[str, Any]] = []
    for episode_id in sorted(pairs):
        pair = pairs[episode_id]
        detail = pair.get("detail")
        if not isinstance(detail, Mapping):
            raise T2ExecutorError(f"pair {episode_id} lacks detail")
        schedule_row = contract.schedule_by_id.get(episode_id)
        if schedule_row is None:
            raise T2ExecutorError(f"pair episode not in frozen schedule: {episode_id}")
        strict = detail.get("strict_success_fact")
        if not isinstance(strict, bool):
            raise T2ExecutorError(f"pair {episode_id} strict_success_fact must be bool")
        row: dict[str, Any] = {
            "schema_version": 1,
            "record_type": "p5_t2_episode_result",
            "episode_id": episode_id,
            "task_id": str(schedule_row["task_id"]),
            "rollout_index": int(schedule_row["rollout_index"]),
            "episode_row_sha256": schedule_row.get("episode_row_sha256"),
            "episode_seed": schedule_row.get("episode_seed"),
            "expected_terminal_action": str(schedule_row["expected_terminal_action"]),
            "status": "COMPLETE",
            "valid": True,
            "strict_success": int(strict),
            "r_complete": float(detail["R_complete"]),
            "r_terminal": float(detail["R_terminal"]),
            "r_state": float(detail["R_state"]),
            "pair_seed": int(detail["seed"]),
            "reason": "COMPLETE_PAIR_VALIDATED",
            "freeze_sha256": contract.freeze_sha256,
            "schedule_sha256": contract.schedule_sha256,
            "binding_id": contract.binding_id,
            "config_sha256": contract.config_sha256,
        }
        row["result_row_sha256"] = _sha(_canonical(row))
        rows.append(row)
    rejected = _collect_rejected(merged_dir)
    for item in rejected:
        episode_id = str(item.get("episode_id") or "")
        schedule_row = contract.schedule_by_id.get(episode_id)
        if schedule_row is None:
            raise T2ExecutorError(f"rejected episode not in frozen schedule: {episode_id}")
        row = {
            "schema_version": 1,
            "record_type": "p5_t2_episode_result",
            "episode_id": episode_id,
            "task_id": str(schedule_row["task_id"]),
            "rollout_index": int(schedule_row["rollout_index"]),
            "episode_row_sha256": schedule_row.get("episode_row_sha256"),
            "episode_seed": schedule_row.get("episode_seed"),
            "expected_terminal_action": str(schedule_row["expected_terminal_action"]),
            "status": "INFRA_FAILURE",
            "valid": False,
            "strict_success": None,
            "r_complete": None,
            "r_terminal": None,
            "r_state": None,
            "reason": f"REJECTED:{item.get('reason', 'UNKNOWN')}",
            "freeze_sha256": contract.freeze_sha256,
            "schedule_sha256": contract.schedule_sha256,
            "binding_id": contract.binding_id,
            "config_sha256": contract.config_sha256,
        }
        row["result_row_sha256"] = _sha(_canonical(row))
        rows.append(row)
    rows.sort(key=lambda item: str(item["episode_id"]))
    ids = [str(row["episode_id"]) for row in rows]
    if len(set(ids)) != len(ids):
        raise T2ExecutorError("episode results contain duplicate episode_ids")
    payload = b"".join(_canonical(row) for row in rows)
    (merged_dir / RESULTS_FILE).write_bytes(payload)
    return rows


def _collect_rejected(merged_dir: Path) -> list[dict[str, Any]]:
    rejects: list[dict[str, Any]] = []
    candidates = [merged_dir / "rejected_episodes.jsonl"]
    candidates += sorted(merged_dir.glob("shard*_rejected_episodes.jsonl"))
    for path in candidates:
        if path.is_file():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rejects.append(json.loads(line))
    return rejects


def merge_pairs(
    shard_dirs: Sequence[Path],
    merged_dir: Path,
    identity: Mapping[str, Any],
    data_dir: Path,
    *,
    allow_fake_identity: bool = False,
) -> int:
    """Merge dual-shard pair evidence, validate the ledger, emit episode results."""
    contract = _load_contract(data_dir)
    validate_execution_identity(identity, allow_fake_identity=allow_fake_identity)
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
                    raise T2ExecutorError(f"conflicting pair for {path.name}")
            else:
                target.write_bytes(path.read_bytes())
            count += 1
    for shard_dir in shard_dirs:
        rejected = shard_dir / "rejected_episodes.jsonl"
        if rejected.is_file():
            target = merged_dir / f"{shard_dir.name}_rejected_episodes.jsonl"
            if target.exists():
                raise T2ExecutorError(f"rejected-episode ledger already exists: {target}")
            target.write_bytes(rejected.read_bytes())
    loaded = load_resumable_pairs(contract, identity, merged_dir)
    if len(loaded) != count:
        raise T2ExecutorError("merged pair ledger is inconsistent")
    emit_episode_results(contract, merged_dir, identity)
    return count


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    pre = sub.add_parser("host-preflight", help="Remeasure GPU/agent/simulator/code identity")
    pre.add_argument("--output-dir", type=Path, required=True)
    pre.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    pre.add_argument("--packet", type=Path, default=DEFAULT_PACKET)
    pre.add_argument("--receipt", type=Path, default=DEFAULT_RECEIPT)
    pre.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)

    worker = sub.add_parser("worker", help="Run one single-GPU shard of the T2 schedule")
    worker.add_argument("--output-dir", type=Path, required=True)
    worker.add_argument("--identity", type=Path, required=True)
    worker.add_argument("--shard", choices=("0", "1"), required=True)
    worker.add_argument("--episode-concurrency", type=int, default=8)
    worker.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    worker.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)

    merge = sub.add_parser("merge-pairs", help="Merge shard pair directories + emit results")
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
            packet_path=args.packet,
            receipt_path=args.receipt,
            manifest_path=args.manifest,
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
            manifest_path=args.manifest,
        )
        print(json.dumps(summary, sort_keys=True))
        return 0
    if args.command == "merge-pairs":
        identity = _load_identity(args.identity)
        count = merge_pairs([args.shard0, args.shard1], args.merged_dir, identity, args.data_dir)
        print(json.dumps({"merged_pairs": count, "results": RESULTS_FILE}, sort_keys=True))
        return 0
    raise T2ExecutorError(f"unknown command {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
