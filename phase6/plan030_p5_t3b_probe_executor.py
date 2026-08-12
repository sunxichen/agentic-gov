"""P5-T3b learnability probe CUDA executor (thin T3b adaptation).

Thin T3b-specific adaptation of the T2 probe executor
(``plan030_p5_t2_executor.py``): consumes the T3b freeze
(``p5_t3b_probe_execution_freeze.json`` + ``p5_t3b_episode_schedule.jsonl``,
14,400 episodes, wave-1 subset 2,880) and drives the same backend building
blocks (``VllmAgentBackend`` + ``FrozenSimulatorBackend`` + sandbox +
``MultiTurnEpisodeRunner``) on the ckpt720 merged agent base, with the JRA
hybrid judge chain enabled (``LocalTransformersNliChecker`` + frozen bundle +
``OpenAIAdjudicator`` deepseek-v4-flash on) per the GPU receipt.

Scope declaration: this module itself never loads a model and never touches a
GPU - backends are constructed only inside the executor factory invoked by
the worker, after every host preflight gate has passed (same seam as the
sr5/sr6 K8 runtime).  Provider fallback is forbidden; seeds are recorded but
never consumed by backends.  ``run_host_preflight`` on a non-authorized host
fails closed (CPU-side self-check exercises this with injected inventories).
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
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
from agentic_gov.reward.schemas import RewardConfig
from agentic_gov.reward.v3_config_binding import build_v3_config_binding
from agentic_gov.runtime.episode_runner import EpisodeResult, MultiTurnEpisodeRunner
from agentic_gov.runtime.tokenizer_config import normalize_tokenizer_dirs
from agentic_gov.sandbox import Sandbox
from agentic_gov.schemas.task import CanonicalTask
from agentic_gov.task_types.registry import TaskTypeRegistry
from agentic_gov.verifier.nli import load_frozen_bundle
from phase6.plan030_p5_jra import build_jra_attestation
from phase6.plan030_p5_t3b_probe_freeze import (
    AGENT_IDENTITY,
    AGENT_PATH,
    DEFAULT_EVIDENCE_DIR,
    DEFAULT_MEMBERS,
    DEFAULT_RECEIPT,
    EPISODE_COUNT,
    FREEZE_FILE,
    RECEIPT_SHA256,
    SAMPLING_CLAIM_FULL,
    SCHEDULE_FILE,
    SIMULATOR_BASE,
    SIMULATOR_LORA,
    SKELETON_FILE,
    TRAIN_COUNT,
    WAVE1_EPISODES,
    WAVE1_SCHEDULE_FILE,
    K,
    deterministic_two_worker_partition,
    load_t3b_freeze_contract,
    sha256_bytes,
)
from phase6.sr5_final_reward_v3_k8_runtime import (
    EXPECTED_BINDING_ID,
    EXPECTED_CONFIG_SHA256,
    OWNER_MONITORED_NO_TOTAL_CAP,
    FreezeContract,
    _atomic_write,
    _canonical,
    load_resumable_pairs,
    run_freeze_bound_k8_adapter,
    runtime_code_sha256,
    validate_execution_identity,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_FILE = "episode_results.jsonl"
STREAM_PROTOCOL = "vllm-openai-compat-stream-json"

__all__ = [
    "AGENT_IDENTITY",
    "AGENT_PATH",
    "DEFAULT_EVIDENCE_DIR",
    "EPISODE_COUNT",
    "FREEZE_FILE",
    "RESULTS_FILE",
    "SAMPLING_CLAIM_FULL",
    "SCHEDULE_FILE",
    "SIMULATOR_BASE",
    "SIMULATOR_LORA",
    "SKELETON_FILE",
    "K",
    "T3bExecutorError",
    "build_execution_identity",
    "deterministic_two_worker_partition",
    "emit_episode_results",
    "inventory_gpus",
    "main",
    "materialize_t3b_tasks",
    "merge_pairs",
    "read_episode_ids_file",
    "remeasure_model_identities",
    "resolve_episode_ids",
    "run_host_preflight",
    "run_worker",
]


class T3bExecutorError(RuntimeError):
    pass


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _run(argv: list[str]) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(argv, capture_output=True, text=True, timeout=120)
    except subprocess.TimeoutExpired as exc:
        raise T3bExecutorError(f"subprocess timed out: {argv}") from exc


def _sha_file(path: Path) -> str:
    if not path.is_file():
        return ""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sha256_tree_v1(path: Path) -> dict[str, Any]:
    if not path.is_dir():
        raise T3bExecutorError(f"model tree missing: {path}")
    digests: dict[str, str] = {}
    for p in sorted(path.rglob("*")):
        if p.is_file():
            rel = p.relative_to(path).as_posix()
            digests[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    tree = hashlib.sha256(
        _canonical({k: v for k, v in sorted(digests.items())})
    ).hexdigest()
    return {"tree_sha256": tree, "file_digests": digests}


def inventory_gpus(*, require_idle: bool = True) -> dict[str, Any]:
    """nvidia-smi inventory of exactly two idle RTX 4090 devices (GPU host)."""
    smi = "nvidia-smi"
    listing = _run([smi, "-L"])
    if listing.returncode != 0:
        raise T3bExecutorError(f"nvidia-smi -L failed: {listing.stderr}")
    devices = [line.strip() for line in listing.stdout.splitlines() if line.strip()]
    if len(devices) != 2 or any(not re.search(r"RTX 4090", line) for line in devices):
        raise T3bExecutorError(f"GPU inventory is not exactly two RTX 4090 devices: {devices}")
    query = _run(
        [
            smi,
            "--query-gpu=index,name,uuid,memory.total,memory.used,memory.free",
            "--format=csv,noheader",
        ]
    )
    if query.returncode != 0:
        raise T3bExecutorError(f"nvidia-smi query failed: {query.stderr}")
    rows: list[dict[str, str]] = []
    for line in query.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 6:
            raise T3bExecutorError(f"malformed GPU query row: {line}")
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
    compute = _run(
        [smi, "--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory", "--format=csv,noheader"]
    )
    if compute.returncode != 0:
        raise T3bExecutorError(f"nvidia-smi compute-apps failed: {compute.stderr}")
    active = [line.strip() for line in compute.stdout.splitlines() if line.strip()]
    if require_idle and active:
        raise T3bExecutorError(f"GPU compute apps are not idle: {active}")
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
        "freeze_module_sha256": REPO_ROOT / "phase6/plan030_p5_t3b_probe_freeze.py",
        "jra_module_sha256": REPO_ROOT / "phase6/plan030_p5_jra.py",
        "reward_v3_binding_sha256": REPO_ROOT / "src/agentic_gov/reward/v3_config_binding.py",
    }
    return {name: _sha_file(path) for name, path in paths.items() if path.is_file()}


def remeasure_model_identities() -> dict[str, Any]:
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
        raise T3bExecutorError("GPUs are not idle; refusing paid workload")
    hashes = code_hashes()
    if hashes.get("runner_adapter_sha256") != runtime_code_sha256():
        raise T3bExecutorError("runner adapter code hash internal mismatch")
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
        raise T3bExecutorError(f"GPU receipt binding FAIL-CLOSED: {message}")


# Container hostnames authorized for probe/smoke execution. Historical pin
# retained; 2026-08-12 power-on replaced the AutoDL container.
AUTHORIZED_PROBE_HOSTS: frozenset[str] = frozenset(
    {
        "autodl-container-7a464891ed-4ec95147",
        "autodl-container-97da5x9ggp-052a8ea1",
    }
)

T3B_PROBE_RECEIPT_TYPE = (
    "ORCHESTRATOR_RECORDED_OWNER_P5_T3B_LEARNABILITY_PROBE_GPU_AUTHORIZATION_RECEIPT"
)
T4_EPISODE_SMOKE_RECEIPT_TYPE = (
    "ORCHESTRATOR_RECORDED_OWNER_P5_T4_EPISODE_PATH_SMOKE_RECEIPT"
)
T4_SMOKE_EPISODE_BUDGET_MAX = 64


def verify_receipt_binding(
    receipt: Mapping[str, Any],
    contract: FreezeContract,
) -> dict[str, Any]:
    """Fail-closed check of the orchestrator-recorded GPU receipt vs freeze."""
    del contract
    exact = receipt.get("exact_bindings")
    if not isinstance(exact, Mapping):
        raise T3bExecutorError("GPU receipt lacks exact_bindings")
    doc_type = str(receipt.get("document_type") or "")
    _require_receipt(
        receipt.get("decision_recorded_by") == "orchestrator",
        "receipt must be orchestrator-recorded",
    )
    _require_receipt(exact.get("agent") is not None, "receipt agent binding missing")
    # the receipt's agent field is a human-readable binding; the frozen
    # checkpoint path is the machine-verifiable identity
    _require_receipt("merged_4b_ckpt720" in str(exact.get("agent")), "receipt agent path drift")
    _require_receipt("ckpt720" in str(exact.get("agent")), "receipt agent checkpoint drift")
    host_token = str(exact.get("host") or "").split("（")[0].split("(")[0].strip()
    _require_receipt(host_token in AUTHORIZED_PROBE_HOSTS, "receipt host drift")
    judge = str(exact.get("judge_chain") or "")
    _require_receipt("LocalTransformersNliChecker" in judge, "receipt judge chain NLI drift")
    _require_receipt(
        "OpenAIAdjudicator" in judge and "deepseek-v4-flash" in judge,
        "receipt adjudicator drift",
    )

    if doc_type == T3B_PROBE_RECEIPT_TYPE:
        _require_receipt(
            receipt.get("status") == "AUTHORIZED_P5_T3B_LEARNABILITY_PROBE_ONLY",
            "receipt status drift",
        )
        _require_receipt(
            exact.get("episode_budget") == EPISODE_COUNT,
            "receipt episode budget drift",
        )
        return {
            "owner_decision_id": str(receipt.get("owner_decision_id")),
            "host": host_token,
            "host_raw": str(exact.get("host")),
            "episode_budget": exact.get("episode_budget"),
            "wave1_episodes": exact.get("wave1"),
            "mode": "t3b_full_probe",
        }

    if doc_type == T4_EPISODE_SMOKE_RECEIPT_TYPE:
        _require_receipt(
            receipt.get("status") == "AUTHORIZED_P5_T4_EPISODE_PATH_SMOKE_ONLY",
            "t4 smoke receipt status drift",
        )
        budget = exact.get("episode_budget")
        _require_receipt(
            isinstance(budget, int)
            and 1 <= int(budget) <= T4_SMOKE_EPISODE_BUDGET_MAX,
            f"t4 smoke episode budget must be 1..{T4_SMOKE_EPISODE_BUDGET_MAX}",
        )
        return {
            "owner_decision_id": str(receipt.get("owner_decision_id")),
            "host": host_token,
            "host_raw": str(exact.get("host")),
            "episode_budget": int(budget),
            "wave1_episodes": exact.get("wave1"),
            "mode": "t4_episode_smoke",
        }

    raise T3bExecutorError(f"receipt document type drift: {doc_type!r}")


def _load_contract(data_dir: Path) -> FreezeContract:
    return load_t3b_freeze_contract(
        data_dir / FREEZE_FILE,
        data_dir / SKELETON_FILE,
        data_dir / SCHEDULE_FILE,
        wave1_path=data_dir / WAVE1_SCHEDULE_FILE,
    )


def read_episode_ids_file(path: Path) -> set[str]:
    """Read one episode_id per line (blank lines / whitespace ignored).

    Fail-closed: an empty file or a file with no valid ids raises (the caller
    must never run an empty subset silently).
    """
    if not path.is_file():
        raise T3bExecutorError(f"episode-ids file missing: {path}")
    ids: set[str] = set()
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        token = line.strip()
        if not token:
            continue
        if any(ch.isspace() for ch in token):
            raise T3bExecutorError(
                f"episode-ids file line {line_no} is not a bare episode_id: {token!r}"
            )
        ids.add(token)
    if not ids:
        raise T3bExecutorError(f"episode-ids file contains no episode ids: {path}")
    return ids


def resolve_episode_ids(
    data_dir: Path,
    *,
    wave1_only: bool = False,
    episode_ids_file: Path | None = None,
) -> set[str] | None:
    """Resolve the episode subset for a worker invocation (fail-closed).

    ``--wave1-only`` and ``--episode-ids-file`` are mutually exclusive; an
    episode-ids file is validated against the frozen schedule (unknown ids are
    rejected, never silently dropped).  ``None`` means "the full schedule".
    """
    if wave1_only and episode_ids_file is not None:
        raise T3bExecutorError("--wave1-only and --episode-ids-file are mutually exclusive")
    contract = _load_contract(data_dir)
    if episode_ids_file is not None:
        episode_ids = read_episode_ids_file(episode_ids_file)
        schedule_ids = {str(row["episode_id"]) for row in contract.schedule}
        unknown = episode_ids - schedule_ids
        if unknown:
            raise T3bExecutorError(
                f"episode-ids file references unknown episode ids "
                f"(not in the frozen schedule): {sorted(unknown)[:5]}"
            )
        return episode_ids
    if wave1_only:
        wave1 = [row for row in contract.schedule if str(row.get("wave")) == "1"]
        episode_ids = {str(row["episode_id"]) for row in wave1}
        if len(episode_ids) != WAVE1_EPISODES:
            raise T3bExecutorError(f"wave-1 episode set {len(episode_ids)} != {WAVE1_EPISODES}")
        return episode_ids
    return None


def write_partition_manifest(contract: FreezeContract, path: Path) -> dict[str, Any]:
    partition = deterministic_two_worker_partition(contract)
    manifest = {
        "schema_version": 1,
        "freeze_sha256": contract.freeze_sha256,
        "worker_episodes": len(partition["0"]),
        "shards": partition,
    }
    _atomic_write(path, manifest)
    return manifest


def run_host_preflight(
    output_dir: Path,
    *,
    data_dir: Path = DEFAULT_EVIDENCE_DIR,
    receipt_path: Path = DEFAULT_RECEIPT,
    members_path: Path = DEFAULT_MEMBERS,
    gpu_inventory: Mapping[str, Any] | None = None,
    models: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """T3b host preflight; all gates fail closed before any backend construction."""
    output_dir.mkdir(parents=True, exist_ok=True)
    contract = _load_contract(data_dir)
    if len(contract.schedule) != EPISODE_COUNT:
        raise T3bExecutorError(f"freeze schedule is not exact {EPISODE_COUNT}")
    freeze = json.loads((data_dir / FREEZE_FILE).read_text(encoding="utf-8"))
    if freeze.get("agent_identity", {}).get("checkpoint_identity") != AGENT_IDENTITY:
        raise T3bExecutorError("freeze agent identity is not the ckpt720 identity")
    receipt_raw = receipt_path.read_bytes()
    receipt = json.loads(receipt_raw)
    if not isinstance(receipt, dict):
        raise T3bExecutorError("GPU receipt is not an object")
    receipt_facts = verify_receipt_binding(receipt, contract)
    # Full T3b probe still pins the historical receipt bytes; T4 episode-path
    # smoke uses a separate receipt bound by content-sha on the CLI path.
    if receipt_facts.get("mode") == "t3b_full_probe":
        if sha256_bytes(receipt_raw) != RECEIPT_SHA256:
            raise T3bExecutorError("GPU receipt SHA-256 drift (not pinned)")
    if socket.gethostname() != receipt_facts.get("host"):
        raise T3bExecutorError(
            f"host {socket.gethostname()!r} is not the authorized host "
            f"{receipt_facts.get('host')!r}"
        )
    membership_sha = freeze.get("membership_binding", {}).get("sha256")
    if sha256_bytes(members_path.read_bytes()) != membership_sha:
        raise T3bExecutorError("membership manifest content identity drifts from the freeze")
    # M2 (reviewer): adjudicator env gate — the authorized host must carry the
    # OpenAI-compatible env, otherwise the hybrid chain would silently fail
    # open to local NLI (B4 data pollution); missing env fails closed here.
    if not (os.environ.get("OPENAI_API_KEY") or os.environ.get("OPENAI_KEY")):
        raise T3bExecutorError("adjudicator env gate: OPENAI_API_KEY is not set")
    if not os.environ.get("OPENAI_BASE_URL"):
        raise T3bExecutorError("adjudicator env gate: OPENAI_BASE_URL is not set")
    if not os.environ.get("OPENAI_MODEL"):
        raise T3bExecutorError("adjudicator env gate: OPENAI_MODEL is not set")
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
            "status": "PASS_READY_FOR_DUAL_WORKER_P5_T3B_K8",
            "freeze_sha256": contract.freeze_sha256,
            "binding_id": EXPECTED_BINDING_ID,
            "config_sha256": EXPECTED_CONFIG_SHA256,
            "agent_identity": AGENT_IDENTITY,
            "agent_path": AGENT_PATH,
            "agent_lora_path": None,
            "receipt_sha256": RECEIPT_SHA256,
            "owner_decision_id": receipt_facts["owner_decision_id"],
            "hard_wallclock_cap_seconds": OWNER_MONITORED_NO_TOTAL_CAP,
            "total_wallclock_timer": False,
            "partition_worker_episodes": partition["worker_episodes"],
            "gpu_status": gpu["status"],
            "membership_sha256": membership_sha,
            "membership_source_sha256_verified": True,
        },
    )
    return identity


def materialize_t3b_tasks(contract: FreezeContract, members_path: Path) -> dict[str, CanonicalTask]:
    """Materialize the 1,800 train CanonicalTasks and bind them to the freeze."""
    tasks: dict[str, CanonicalTask] = {}
    for line_no, line in enumerate(members_path.read_bytes().splitlines(), 1):
        if not line.strip():
            raise T3bExecutorError(f"blank membership row: line {line_no}")
        payload = json.loads(line)
        # B1 (reviewer): the membership manifest carries 3,100 rows
        # (train/dev/holdout) — only the train rows are in the probe skeleton
        if str(payload.get("split")) != "train":
            continue
        task_payload = payload.get("task")
        if not isinstance(task_payload, Mapping):
            raise T3bExecutorError(f"membership row {line_no}: no task payload")
        task = CanonicalTask.model_validate(dict(task_payload))
        skeleton_row = next(
            (row for row in contract.skeleton if row["task_id"] == task.task_id), None
        )
        if skeleton_row is None:
            raise T3bExecutorError(f"membership task {task.task_id} not in T3b freeze skeleton")
        if str(task.metadata.expected_terminal_action) != skeleton_row.get("expected_terminal_action"):
            raise T3bExecutorError(f"task terminal mismatch for {task.task_id}")
        if str(task.task_type) != skeleton_row.get("task_type"):
            raise T3bExecutorError(f"task_type mismatch for {task.task_id}")
        if str(task.metadata.family_id) != skeleton_row.get("family_id"):
            raise T3bExecutorError(f"family mismatch for {task.task_id}")
        if str(payload.get("difficulty_level")) != skeleton_row.get("difficulty_level"):
            raise T3bExecutorError(f"difficulty mismatch for {task.task_id}")
        if payload.get("split") != "train":
            raise T3bExecutorError(f"non-train task in probe pool: {task.task_id}")
        tasks[task.task_id] = task
    if len(tasks) != TRAIN_COUNT:
        raise T3bExecutorError(f"expected {TRAIN_COUNT} unique train tasks, got {len(tasks)}")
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


class P5T3BVllmEpisodeExecutor:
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
        task = self.tasks[str(schedule_row["task_id"])]
        tools = json.loads(tools_string_for_task_type(task.task_type))
        runner = MultiTurnEpisodeRunner(
            agent=self.agent,
            simulator=self.simulator,
            sandbox=_make_sandbox(task),
            tools=tools,
            max_turns=self.max_turns,
            initial_user_source="task_opening_message",
        )
        return task, await runner.run(task)


def _load_identity(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise T3bExecutorError("execution identity is not an object")
    return validate_execution_identity(value, allow_fake_identity=False)


def _judge_chain() -> tuple[Any, Any, Any, Any]:
    """JRA hybrid chain per the receipt: real NLI checker + frozen bundle +
    OpenAIAdjudicator (deepseek-v4-flash) ON.  Returns
    (checker, bundle, adjudicator, attestation) so the caller can run the
    runtime gates (R1) before any episode is scored."""
    if not (os.environ.get("OPENAI_API_KEY") or os.environ.get("OPENAI_KEY")):
        raise T3bExecutorError("adjudicator env gate: OPENAI_API_KEY is not set")
    if not os.environ.get("OPENAI_BASE_URL"):
        raise T3bExecutorError("adjudicator env gate: OPENAI_BASE_URL is not set")
    attestation = build_jra_attestation(
        mode="probe",
        adjudicator_on=True,
        binding_id=EXPECTED_BINDING_ID,
        config_sha256=EXPECTED_CONFIG_SHA256,
    )
    checker, adjudicator = attestation.build_judge()
    return checker, load_frozen_bundle(), adjudicator, attestation


async def _run_worker_async(
    *,
    output_dir: Path,
    identity: Mapping[str, Any],
    shard: str,
    episode_concurrency: int,
    data_dir: Path,
    members_path: Path,
    episode_ids: set[str] | None = None,
) -> dict[str, int]:
    contract = _load_contract(data_dir)
    partition = deterministic_two_worker_partition(contract, episode_ids=episode_ids)
    if shard not in partition:
        raise T3bExecutorError(f"unknown shard {shard!r}")
    shard_episode_ids = set(partition[shard])
    tasks = materialize_t3b_tasks(contract, members_path)
    shard_task_ids = {
        str(row["task_id"]) for row in contract.schedule if str(row["episode_id"]) in shard_episode_ids
    }
    tasks = {task_id: task for task_id, task in tasks.items() if task_id in shard_task_ids}
    config, binding = reward_config_and_binding()
    if identity.get("enable_lora_agent") is not False:
        raise T3bExecutorError("execution identity must set enable_lora_agent=false")
    executor_holder: dict[str, P5T3BVllmEpisodeExecutor] = {}

    def factory(_identity: Mapping[str, Any]) -> P5T3BVllmEpisodeExecutor:
        if "executor" not in executor_holder:
            executor = P5T3BVllmEpisodeExecutor(
                tasks,
                max_turns=15,
                episode_concurrency=episode_concurrency,
            )
            executor_holder["executor"] = executor
        return executor_holder["executor"]

    checker, bundle, adjudicator, attestation = _judge_chain()
    # R1 (reviewer): JRA runtime gates + canary BEFORE any episode scoring —
    # missing env / key / model drift / untrusted checker fail closed here,
    # so the 14,400-episode campaign can never silently run with a broken
    # adjudicator (hybrid fail-open pollution).
    attestation.assert_runtime(os.environ, checker=checker, adjudicator=adjudicator)
    attestation.assert_canary(checker, adjudicator)
    executor = factory(identity)
    await executor.start()
    try:
        return await run_freeze_bound_k8_adapter(
            output_dir=output_dir,
            executor_factory=factory,
            config=config,
            binding=binding,
            nli_checker=checker,
            nli_bundle=bundle,
            adjudicator=adjudicator,
            execution_identity=identity,
            resume=True,
            allow_fake_identity=False,
            contract=contract,
            episode_ids=shard_episode_ids,
            episode_concurrency=episode_concurrency,
        )
    finally:
        await executor.aclose()


def reward_config_and_binding() -> tuple[RewardConfig, Any]:
    config = RewardConfig(reward_formula_version="phase6_reward_v3_terminal_gated_outcome")
    binding = build_v3_config_binding(config, binding_id=EXPECTED_BINDING_ID)
    if binding.config_sha256 != EXPECTED_CONFIG_SHA256:
        raise T3bExecutorError("reward v3 config sha drifted")
    return config, binding


def run_worker(
    *,
    output_dir: Path,
    identity_path: Path,
    shard: str,
    episode_concurrency: int = 8,
    data_dir: Path = DEFAULT_EVIDENCE_DIR,
    members_path: Path = DEFAULT_MEMBERS,
    wave1_only: bool = False,
    episode_ids_file: Path | None = None,
) -> dict[str, int]:
    identity = _load_identity(identity_path)
    import asyncio

    episode_ids = resolve_episode_ids(
        data_dir,
        wave1_only=wave1_only,
        episode_ids_file=episode_ids_file,
    )
    return asyncio.run(
        _run_worker_async(
            output_dir=output_dir,
            identity=identity,
            shard=shard,
            episode_concurrency=episode_concurrency,
            data_dir=data_dir,
            members_path=members_path,
            episode_ids=episode_ids,
        )
    )


def _judge_infra_markers(pair: Mapping[str, Any]) -> list[str]:
    """Scan a merged pair's trajectory reward-breakdown concepts for silent
    adjudicator-failure markers (hybrid chain records them instead of raising;
    the reviewer R1.2 catch: without this audit they would be written as
    normal COMPLETE pairs and pollute the B4 data)."""
    markers: list[str] = []
    trajectory = pair.get("trajectory")
    if not isinstance(trajectory, Mapping):
        return markers
    breakdown = trajectory.get("reward_breakdown")
    if not isinstance(breakdown, Mapping):
        return markers
    concepts = breakdown.get("concepts")
    if not isinstance(concepts, list):
        return markers
    for concept in concepts:
        if not isinstance(concept, Mapping):
            continue
        reason = concept.get("reason_code")
        if isinstance(reason, str) and reason.startswith("adjudicator_error:"):
            markers.append(f"{concept.get('hypothesis_id', '?')}:{reason}")
        if concept.get("source") == "local_nli_adjudicator_error_fallback":
            markers.append(f"{concept.get('hypothesis_id', '?')}:silent_adjudicator_error_fallback")
    return markers


def _rejected_rows(merged_dir: Path, contract: FreezeContract) -> list[dict[str, Any]]:
    """INFRA rows from the merged shards' rejected_episodes.jsonl ledgers."""
    rows: list[dict[str, Any]] = []
    for ledger in sorted(merged_dir.glob("*_rejected_episodes.jsonl")):
        for line in ledger.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            payload = json.loads(line)
            episode_id = str(payload.get("episode_id") or "")
            schedule_row = contract.schedule_by_id.get(episode_id)
            if schedule_row is None:
                raise T3bExecutorError(f"rejected episode not in frozen schedule: {episode_id}")
            rows.append(
                {
                    "schema_version": 1,
                    "record_type": "p5_t3b_episode_result",
                    "episode_id": episode_id,
                    "task_id": str(schedule_row["task_id"]),
                    "cell": str(schedule_row["cell"]),
                    "difficulty_level": str(schedule_row["difficulty_level"]),
                    "wave": int(schedule_row.get("wave") or 2),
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
                    "pair_seed": None,
                    "reason": str(payload.get("reason") or payload.get("disposition")),
                    "freeze_sha256": contract.freeze_sha256,
                    "schedule_sha256": contract.schedule_sha256,
                }
            )
    return rows


def emit_episode_results(
    contract: FreezeContract,
    merged_dir: Path,
    identity: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Derive per-episode result rows (analyzer input contract) from merged pairs.

    One row per pair detail (status COMPLETE) plus one row per rejected
    episode (from the shard rejected_episodes.jsonl ledgers, status
    INFRA_FAILURE, valid=false) plus one row per judge-infra pair (silent
    adjudicator-failure markers in the trajectory breakdown, reason
    JUDGE_INFRA_FAILURE, valid=false — the reviewer M1/R1.2 fix: the adapter
    never persists failed pairs with a status field, so the old phantom
    INFRA loop is gone).
    """
    pairs = load_resumable_pairs(contract, identity, merged_dir)
    rows: list[dict[str, Any]] = []
    for episode_id in sorted(pairs):
        pair = pairs[episode_id]
        detail = pair.get("detail")
        if not isinstance(detail, Mapping):
            raise T3bExecutorError(f"pair {episode_id} lacks detail")
        schedule_row = contract.schedule_by_id.get(episode_id)
        if schedule_row is None:
            raise T3bExecutorError(f"pair episode not in frozen schedule: {episode_id}")
        strict = detail.get("strict_success_fact")
        if not isinstance(strict, bool):
            raise T3bExecutorError(f"pair {episode_id} strict_success_fact must be bool")
        base = {
            "schema_version": 1,
            "record_type": "p5_t3b_episode_result",
            "episode_id": episode_id,
            "task_id": str(schedule_row["task_id"]),
            "cell": str(schedule_row["cell"]),
            "difficulty_level": str(schedule_row["difficulty_level"]),
            "wave": int(schedule_row.get("wave") or 2),
            "rollout_index": int(schedule_row["rollout_index"]),
            "episode_row_sha256": schedule_row.get("episode_row_sha256"),
            "episode_seed": schedule_row.get("episode_seed"),
            "expected_terminal_action": str(schedule_row["expected_terminal_action"]),
            "freeze_sha256": contract.freeze_sha256,
            "schedule_sha256": contract.schedule_sha256,
        }
        markers = _judge_infra_markers(pair)
        if markers:
            rows.append(
                {
                    **base,
                    "status": "JUDGE_INFRA_FAILURE",
                    "valid": False,
                    "strict_success": None,
                    "r_complete": None,
                    "r_terminal": None,
                    "r_state": None,
                    "pair_seed": int(detail["seed"]),
                    "reason": "JUDGE_INFRA_FAILURE;" + ";".join(markers[:4]),
                }
            )
            continue
        rows.append(
            {
                **base,
                "status": "COMPLETE",
                "valid": True,
                "strict_success": int(strict),
                "r_complete": float(detail["R_complete"]),
                "r_terminal": float(detail["R_terminal"]),
                "r_state": float(detail["R_state"]),
                "pair_seed": int(detail["seed"]),
                "reason": "COMPLETE_PAIR_VALIDATED",
            }
        )
    rows.extend(_rejected_rows(merged_dir, contract))
    merged_dir.mkdir(parents=True, exist_ok=True)
    # JSONL per T2 contract: one JSON object per line (analyzer reads line-wise)
    (merged_dir / RESULTS_FILE).write_bytes(b"".join(_canonical(row) for row in rows))
    return rows


def merge_pairs(
    shard_dirs: Sequence[Path],
    merged_dir: Path,
    identity: Mapping[str, Any],
    data_dir: Path,
    *,
    allow_fake_identity: bool = False,
    expected_episodes: int | None = None,
) -> int:
    """Merge dual-shard pair evidence, validate the ledger, emit episode results.

    m6 (reviewer): when ``expected_episodes`` is given, the merged pair count
    must reach it (fail-closed) — a half-run shard can no longer merge
    silently into UNKNOWN-classified tasks.
    """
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
                    raise T3bExecutorError(f"conflicting pair for {path.name}")
            else:
                target.write_bytes(path.read_bytes())
            count += 1
    for shard_dir in shard_dirs:
        rejected = shard_dir / "rejected_episodes.jsonl"
        if rejected.is_file():
            target = merged_dir / f"{shard_dir.name}_rejected_episodes.jsonl"
            if target.exists():
                raise T3bExecutorError(f"rejected-episode ledger already exists: {target}")
            target.write_bytes(rejected.read_bytes())
    loaded = load_resumable_pairs(contract, identity, merged_dir)
    if len(loaded) != count:
        raise T3bExecutorError("merged pair ledger is inconsistent")
    if expected_episodes is not None and count < expected_episodes:
        raise T3bExecutorError(
            f"merged pair coverage {count} < expected {expected_episodes} "
            f"(half-run shard merged silently)"
        )
    emit_episode_results(contract, merged_dir, identity)
    return count


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    pre = sub.add_parser("host-preflight", help="Remeasure GPU/agent/simulator/code identity")
    pre.add_argument("--output-dir", type=Path, required=True)
    pre.add_argument("--data-dir", type=Path, default=DEFAULT_EVIDENCE_DIR)
    pre.add_argument("--receipt", type=Path, default=DEFAULT_RECEIPT)
    pre.add_argument("--members", type=Path, default=DEFAULT_MEMBERS)

    worker = sub.add_parser("worker", help="Run one single-GPU shard of the T3b schedule")
    worker.add_argument("--output-dir", type=Path, required=True)
    worker.add_argument("--identity", type=Path, required=True)
    worker.add_argument("--shard", choices=("0", "1"), required=True)
    worker.add_argument("--episode-concurrency", type=int, default=8)
    worker.add_argument("--wave1-only", action="store_true")
    worker.add_argument(
        "--episode-ids-file",
        type=Path,
        default=None,
        help=(
            "file with one episode_id per line (mutually exclusive with "
            "--wave1-only); unknown ids fail closed"
        ),
    )
    worker.add_argument("--data-dir", type=Path, default=DEFAULT_EVIDENCE_DIR)
    worker.add_argument("--members", type=Path, default=DEFAULT_MEMBERS)

    merge = sub.add_parser("merge-pairs", help="Merge shard pair directories + emit results")
    merge.add_argument("--shard0", type=Path, required=True)
    merge.add_argument("--shard1", type=Path, required=True)
    merge.add_argument("--merged-dir", type=Path, required=True)
    merge.add_argument("--identity", type=Path, required=True)
    merge.add_argument("--expected-episodes", type=int, default=None)
    merge.add_argument("--data-dir", type=Path, default=DEFAULT_EVIDENCE_DIR)

    args = parser.parse_args(argv)
    if args.command == "host-preflight":
        identity = run_host_preflight(
            args.output_dir,
            data_dir=args.data_dir,
            receipt_path=args.receipt,
            members_path=args.members,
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
            members_path=args.members,
            wave1_only=args.wave1_only,
            episode_ids_file=args.episode_ids_file,
        )
        print(json.dumps(summary, sort_keys=True))
        return 0
    if args.command == "merge-pairs":
        identity = _load_identity(args.identity)
        count = merge_pairs(
            [args.shard0, args.shard1],
            args.merged_dir,
            identity,
            args.data_dir,
            expected_episodes=args.expected_episodes,
        )
        print(json.dumps({"merged_pairs": count, "results": RESULTS_FILE}, sort_keys=True))
        return 0
    raise T3bExecutorError(f"unknown command {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
