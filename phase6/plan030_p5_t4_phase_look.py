"""P5-T4 W2: step-100 look driver + launcher seam (CPU-testable).

Drives the frozen E1 step-100 300-dev x K=8 paired look (ckpt720 vs 0100):
consumes the W1 freeze (``phase6.plan030_p5_t4_look_freeze``), binds
``bind_look_episode_seed(row) -> SamplingParams.seed`` on *every* backend
call (seed-consumption contract, NOT the T3b record-but-ignore policy),
aggregates with the W1 ``aggregate_arm_k8`` + ``pair_arms_to_look_delta``
(never re-implemented), and emits ``looks/look_step100.jsonl`` rows that the
frozen monitor (``phase6.plan030_p5_t4_monitor``) accepts.

CLI: ``preflight | run-arm | pair | smoke-plan | analyze-ready``.  The dry
path never imports vLLM and never constructs an LLM; the live backend is a
documented protocol + factory (two processes: frozen-sim server @ GPU0, agent
dense vLLM worker @ GPU1, same family as ``phase6.art.sim_server``) that
fails closed unless the execute gate ``PLAN030_P5_T4_PHASE_LOOK_EXECUTE=1``
is set on the authorized GPU host.

Scope declaration: this module is CPU-only.  It never imports vLLM, never
instantiates an LLM, never touches a GPU, never calls a provider, never
imports the ART trainer (``phase6.art.train_grpo``) and never reads the
holdout.  The JRA hybrid judge chain (reward-v3 binding
``sr5-final-prepared-pool-k8-v3-r1``, config ``5482babb…``, remote
``deepseek-v4-flash`` adjudicator) is constructed lazily on the live path
only, mirroring ``phase6.plan030_p5_t3b_probe_executor._judge_chain``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from phase6.plan030_p5_t4_contract import (
    AGENT_PATH,
    MEMBERSHIP_MANIFEST_SELF_SHA256,
    MEMBERSHIP_TASKS_SHA256,
    REPO_ROOT,
    REWARD_BINDING_ID,
    REWARD_CONFIG_SHA256,
    SIMULATOR_BASE,
    SIMULATOR_LORA,
)
from phase6.plan030_p5_t4_look_freeze import (
    ARM_BASELINE,
    ARM_CANDIDATE,
    CANDIDATE_CHECKPOINT_ID,
    DEFAULT_DATA_DIR,
    DEFAULT_PACKET,
    DEV_TASKS,
    EPISODE_STATUS,
    EPISODES_PER_ARM,
    FREEZE_FILE,
    LOOK_STEP,
    SAMPLING_CLAIM,
    SCHEDULE_FILE,
    K,
    P5T4LookFreezeError,
    aggregate_arm_k8,
    bind_look_episode_seed,
    pair_arms_to_look_delta,
)
from phase6.plan030_p5_t4_monitor import (
    LOOK_RECORD_TYPE,
    LOOK_SCHEMA_VERSION,
    P5T4MonitorError,
    load_looks_from_dir,
)

# ---------------------------------------------------------------------------
# Frozen pins (W1 freeze, brief §2.1 — verify, never rewrite)
# ---------------------------------------------------------------------------

FREEZE_SHA = "59c08f963d2f7c7c528a67a99346e67f9d1c139b6a869c546388067b3d70d7f8"
SCHEDULE_SHA = "458310789ada2f2fb57cb0ab1e6d0b19fa4bbdab1af3460a4af9d3a8acd4b618"
PACKET_SHA = "93abeefb3208e4a87a2684baa3af3a0fa7c4276536e91d2126a9164aae31007e"

# Owner topology identity (brief §2.6) — written into the launcher env and the
# driver preflight; single source of truth here, mirrored by the launcher.
TOPOLOGY_ENV_PINS: dict[str, str] = {
    "SIM_GPU_ID": "0",
    "SIM_GPU_UTIL": "0.50",
    "NLI_DEVICE": "cpu",
    "AGENT_VLLM_EXTRA_ENGINE_ARGS_JSON": '{"gpu_memory_utilization":0.70}',
    "AGENT_MAX_CONCURRENT_REQUESTS": "64",
    "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
}

ENV_OWNER_APPROVAL = "PLAN030_P5_T4_OWNER_APPROVAL"
ENV_LAUNCH_APPROVAL = "PLAN030_P5_T4_LAUNCH_APPROVAL"
ENV_LOOK_EXECUTE = "PLAN030_P5_T4_PHASE_LOOK_EXECUTE"
ENV_LOOK_LIVE = "PLAN030_P5_T4_LOOK_LIVE_ENGINES"

# Step-200 dual-worker identity (W8): the 200 candidate arm is ART 0200, not
# the step-100 0100; its pairing carries checkpoint_id "0200" into
# look_step200 rows and its launcher arm is "0200".  The step-100 pins
# (ARM_CANDIDATE="0100" / CANDIDATE_CHECKPOINT_ID="0100") stay untouched.
LOOK_STEP_200 = 200
ARM_CANDIDATE_200 = "0200"
CANDIDATE_CHECKPOINT_ID_200 = "0200"
LOOK_STEP_300 = 300
ARM_CANDIDATE_300 = "0300"
CANDIDATE_CHECKPOINT_ID_300 = "0300"
LOOK_STEP_400 = 400
ARM_CANDIDATE_400 = "0400"
CANDIDATE_CHECKPOINT_ID_400 = "0400"
LOOK_STEP_500 = 500
ARM_CANDIDATE_500 = "0500"
CANDIDATE_CHECKPOINT_ID_500 = "0500"
DUAL_CANDIDATE_ARMS = (
    ARM_CANDIDATE_200,
    ARM_CANDIDATE_300,
    ARM_CANDIDATE_400,
    ARM_CANDIDATE_500,
)
# Parallel live gate for the dual worker (step-100 uses ENV_LOOK_LIVE).
ENV_LOOK_DUAL_LIVE = "PLAN030_P5_T4_LOOK_DUAL_LIVE_ENGINES"

DEFAULT_OUT_DIR = REPO_ROOT / "phase6/artifacts/plan030_p5_t4_look_driver_v1"
DEFAULT_SMOKE_EVIDENCE = (
    REPO_ROOT / "phase6/artifacts/plan030_p5_t4_look_evidence/driver_cpu_smoke.json"
)
LOOK_FILE_NAME = "look_step100.jsonl"
EPISODE_RECORD_TYPE = "p5_t4_look_episode"
LOOK_PREFLIGHT_CHECK = "plan030_p5_t4_phase_look_preflight"

__all__ = [
    "ARM_BASELINE",
    "ARM_CANDIDATE",
    "ARM_CANDIDATE_200",
    "ARM_CANDIDATE_300",
    "ARM_CANDIDATE_400",
    "ARM_CANDIDATE_500",
    "CANDIDATE_CHECKPOINT_ID_200",
    "CANDIDATE_CHECKPOINT_ID_300",
    "CANDIDATE_CHECKPOINT_ID_400",
    "CANDIDATE_CHECKPOINT_ID_500",
    "DEFAULT_OUT_DIR",
    "DEFAULT_SMOKE_EVIDENCE",
    "DUAL_CANDIDATE_ARMS",
    "ENV_LAUNCH_APPROVAL",
    "ENV_LOOK_DUAL_LIVE",
    "ENV_LOOK_EXECUTE",
    "ENV_OWNER_APPROVAL",
    "EPISODE_RECORD_TYPE",
    "FREEZE_SHA",
    "LOOK_FILE_NAME",
    "LOOK_RECORD_TYPE",
    "LOOK_SCHEMA_VERSION",
    "LOOK_STEP_200",
    "LOOK_STEP_300",
    "LOOK_STEP_400",
    "LOOK_STEP_500",
    "PACKET_SHA",
    "SCHEDULE_SHA",
    "TOPOLOGY_ENV_PINS",
    "P5T4PhaseLookError",
    "TwoProcessLookBackend",
    "aggregate_arm_episodes",
    "analyze_ready",
    "bind_look_episode_seed",
    "build_episode_record",
    "build_judge_chain",
    "build_live_backend",
    "load_arm_episodes",
    "load_arm_schedule",
    "main",
    "merge_arm_episodes",
    "normalize_path",
    "pair_arms_to_look",
    "preflight",
    "run_arm",
    "smoke_plan",
    "topology_identity",
    "validate_agent_path",
    "verify_judge_chain_ready",
    "verify_look_env_gates",
    "verify_look_freeze_pins",
    "verify_look_receipt",
]


class P5T4PhaseLookError(RuntimeError):
    """Fail-closed look driver error (also carries NOT_AUTHORIZED refusals)."""


# ---------------------------------------------------------------------------
# Small pure helpers
# ---------------------------------------------------------------------------


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical(value: Any) -> bytes:
    """Byte-canonical JSON (freeze replay convention: sorted keys, no ASCII
    escaping, compact separators, trailing newline)."""
    return (
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def _file_sha256(path: Path) -> str:
    if not path.is_file():
        raise P5T4PhaseLookError(f"file missing: {path}")
    return _sha(path.read_bytes())


def _read_jsonl(path: Path, label: str) -> list[dict[str, Any]]:
    if not path.is_file():
        raise P5T4PhaseLookError(f"{label} missing: {path}")
    rows: list[dict[str, Any]] = []
    for line_no, line in enumerate(path.read_bytes().splitlines(), start=1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as exc:
            raise P5T4PhaseLookError(f"{label} invalid JSON at line {line_no}: {exc}") from exc
        if not isinstance(raw, dict):
            raise P5T4PhaseLookError(f"{label} row {line_no} is not an object")
        rows.append(raw)
    return rows


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(b"".join(_canonical(dict(row)) for row in rows))
    os.replace(tmp, path)


def _as_boolean(value: Any) -> bool:
    """Accept only bool or int 0/1 — anything else is invalid (fail-closed,
    same contract as W1 ``aggregate_arm_k8``)."""
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return value == 1
    raise P5T4PhaseLookError(f"episode metric {value!r} is not a finite 0/1")


def normalize_path(path: str) -> str:
    """Lexical path normalization (never resolves symlinks on a non-GPU host)."""
    return os.path.normpath(os.path.abspath(os.path.expanduser(str(path))))


def topology_identity() -> dict[str, Any]:
    """Frozen owner topology (brief §2.6) — printed by preflight and mirrored
    by the launcher env pins."""
    return {
        "gpu0": {"role": "frozen_sim_only", "sim_gpu_util": 0.50, "trainer_loaded": False},
        "gpu1": {"role": "agent_dense_vllm", "util": 0.70, "concurrency": 64},
        "arm_schedule": "one_arm_at_a_time_ckpt720_then_0100_merge_to_dense",
        "merge_failure_policy": "no_fallback_to_ckpt720",
        "nli": "cpu",
        "adjudicator": "remote_deepseek_v4_flash",
        "env_pins": dict(TOPOLOGY_ENV_PINS),
    }


# ---------------------------------------------------------------------------
# Gates: freeze pins, receipt boundary, env
# ---------------------------------------------------------------------------


def verify_look_freeze_pins(
    *,
    data_dir: Path | None = None,
    packet_path: Path | None = None,
    members_path: Path | None = None,
    manifest_path: Path | None = None,
) -> dict[str, Any]:
    """Fail-closed pin check of the W1 freeze surface (brief §2.1).

    Verifies the freeze ``self_sha256`` (recomputed over the canonical payload
    minus the self field), the schedule file sha, the T4 request packet file
    sha, the membership tasks sha, the membership manifest ``self_sha256`` and
    the reward-v3 binding.  Any drift raises ``P5T4PhaseLookError``.
    """
    data_dir = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR
    packet = Path(packet_path) if packet_path is not None else DEFAULT_PACKET
    members = (
        Path(members_path)
        if members_path is not None
        else REPO_ROOT / "phase6/data/plan030_p5_t3b_members_v1/tasks.jsonl"
    )
    manifest = (
        Path(manifest_path)
        if manifest_path is not None
        else REPO_ROOT / "phase6/data/plan030_p5_t3b_partition_v1/membership_manifest.json"
    )

    freeze_path = data_dir / FREEZE_FILE
    if not freeze_path.is_file():
        raise P5T4PhaseLookError(f"look freeze missing: {freeze_path}")
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    if not isinstance(freeze, dict):
        raise P5T4PhaseLookError("look freeze.json is not an object")
    payload = {k: v for k, v in freeze.items() if k != "self_sha256"}
    recomputed_freeze = _sha(_canonical(payload))
    if recomputed_freeze != FREEZE_SHA:
        raise P5T4PhaseLookError(
            f"look freeze self_sha256 drift: {recomputed_freeze} != {FREEZE_SHA}"
        )
    if str(freeze.get("self_sha256") or "") != FREEZE_SHA:
        raise P5T4PhaseLookError("look freeze self_sha256 field drifts off the pin")

    schedule_sha = _file_sha256(data_dir / SCHEDULE_FILE)
    if schedule_sha != SCHEDULE_SHA:
        raise P5T4PhaseLookError(f"episode schedule sha drift: {schedule_sha} != {SCHEDULE_SHA}")

    packet_sha = _file_sha256(packet)
    if packet_sha != PACKET_SHA:
        raise P5T4PhaseLookError(f"T4 request packet sha drift: {packet_sha} != {PACKET_SHA}")

    members_sha = _file_sha256(members)
    if members_sha != MEMBERSHIP_TASKS_SHA256:
        raise P5T4PhaseLookError(
            f"membership tasks sha drift: {members_sha} != {MEMBERSHIP_TASKS_SHA256}"
        )

    manifest_doc = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(manifest_doc, dict):
        raise P5T4PhaseLookError("membership manifest is not an object")
    manifest_body = {k: v for k, v in manifest_doc.items() if k != "self_sha256"}
    # Partition-module canonical: sorted keys, no trailing newline (sr5 style).
    recomputed_manifest = _sha(
        json.dumps(
            manifest_body, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
    )
    if recomputed_manifest != MEMBERSHIP_MANIFEST_SELF_SHA256:
        raise P5T4PhaseLookError(
            f"membership manifest self_sha256 drift: {recomputed_manifest} != "
            f"{MEMBERSHIP_MANIFEST_SELF_SHA256}"
        )

    reward = freeze.get("reward_binding")
    if not isinstance(reward, Mapping):
        raise P5T4PhaseLookError("look freeze lacks reward_binding")
    if str(reward.get("binding_id") or "") != REWARD_BINDING_ID:
        raise P5T4PhaseLookError(
            f"reward binding id drift: {reward.get('binding_id')!r} != {REWARD_BINDING_ID}"
        )
    if str(reward.get("config_sha256") or "") != REWARD_CONFIG_SHA256:
        raise P5T4PhaseLookError(
            f"reward config sha drift: {reward.get('config_sha256')!r} != {REWARD_CONFIG_SHA256}"
        )

    return {
        "status": "PASS",
        "check": "p5_t4_look_freeze_pins",
        "freeze_sha256": FREEZE_SHA,
        "schedule_sha256": SCHEDULE_SHA,
        "packet_sha256": PACKET_SHA,
        "membership_tasks_sha256": MEMBERSHIP_TASKS_SHA256,
        "membership_manifest_self_sha256": MEMBERSHIP_MANIFEST_SELF_SHA256,
        "reward_binding_id": REWARD_BINDING_ID,
        "reward_config_sha256": REWARD_CONFIG_SHA256,
    }


def verify_look_receipt(receipt: Mapping[str, Any]) -> dict[str, Any]:
    """L2 authorization boundary (brief §2.7), fail-closed.

    The look receipt must explicitly authorize ``phase_E1_look_step100=true``
    and keep ``t5_holdout=false`` / ``E2=false`` / ``training=false`` — this
    look is a dev-only pure-vLLM eval, not a train wave, not the T5 holdout.
    """
    if not isinstance(receipt, Mapping):
        raise P5T4PhaseLookError("look receipt must be an object")
    boundaries = receipt.get("authorization_boundaries")
    if not isinstance(boundaries, Mapping):
        raise P5T4PhaseLookError("look receipt lacks authorization_boundaries")
    if boundaries.get("phase_E1_look_step100") is not True:
        raise P5T4PhaseLookError(
            "look receipt must authorize phase_E1_look_step100=true (L2)"
        )
    for flag in ("t5_holdout", "E2", "training"):
        if boundaries.get(flag) is not False:
            raise P5T4PhaseLookError(f"look receipt must keep {flag}=false (L2)")
    return {
        "status": "PASS",
        "check": "p5_t4_look_receipt_boundary",
        "phase_E1_look_step100": True,
        "t5_holdout": False,
        "E2": False,
        "training": False,
    }


def verify_look_env_gates(
    env: Mapping[str, str] | None = None,
    *,
    execute: bool = False,
) -> dict[str, Any]:
    """L1/L3 environment gates (mirrors the launcher), fail-closed."""
    e = dict(os.environ) if env is None else dict(env)
    for name in (ENV_OWNER_APPROVAL, ENV_LAUNCH_APPROVAL):
        if str(e.get(name, "")) != "1":
            raise P5T4PhaseLookError(
                f"{ENV_OWNER_APPROVAL}/{ENV_LAUNCH_APPROVAL} must be exactly 1 (L1)"
            )
    if execute and str(e.get(ENV_LOOK_EXECUTE, "")) != "1":
        raise P5T4PhaseLookError(f"{ENV_LOOK_EXECUTE} must be exactly 1 (L3)")
    return {
        "status": "PASS",
        "check": "p5_t4_look_env_gates",
        "owner_approval": 1,
        "launch_approval": 1,
        "execute": 1 if execute else 0,
    }


# ---------------------------------------------------------------------------
# Agent path (no silent weight swap)
# ---------------------------------------------------------------------------


def validate_agent_path(arm: str, agent_path: str | None, *, require_exists: bool = True) -> str:
    """Fail-closed agent-path gate.

    ckpt720 arm: serves only the frozen baseline path (``AGENT_PATH``); an
    explicit ``--agent-path`` must normalize to it.  0100 arm: ``--agent-path``
    is required, must exist on the host (unless ``require_exists=False`` for
    the CPU synthetic evidence path), and its normalized form must NOT equal
    the ckpt720 path — a failure never falls back to ckpt720 (brief §2.6).
    """
    if arm not in (ARM_BASELINE, ARM_CANDIDATE):
        raise P5T4PhaseLookError(f"unknown arm {arm!r}")
    ckpt720 = normalize_path(AGENT_PATH)
    if arm == ARM_BASELINE:
        if agent_path is None or not agent_path.strip():
            return ckpt720
        resolved = normalize_path(agent_path)
        if resolved != ckpt720:
            raise P5T4PhaseLookError(
                f"ckpt720 arm must serve the frozen baseline path only: {resolved} != {ckpt720}"
            )
        return resolved
    if agent_path is None or not agent_path.strip():
        raise P5T4PhaseLookError("--agent-path is required for arm 0100 (dense merge)")
    resolved = normalize_path(agent_path)
    if require_exists and not Path(agent_path).exists():
        raise P5T4PhaseLookError(f"0100 agent path missing: {agent_path}")
    if resolved == ckpt720:
        raise P5T4PhaseLookError(
            "0100 agent-path must not equal the ckpt720 baseline path "
            "(no silent fallback to ckpt720)"
        )
    return resolved


# ---------------------------------------------------------------------------
# Schedule
# ---------------------------------------------------------------------------


def load_arm_schedule(
    arm: str,
    *,
    smoke_n: int | None = None,
    data_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Read the shared 2,400-row episode schedule for one arm.

    The schedule is shared by both arms (identical seeds by construction) and
    is arm-independent, so the 200 candidate arm (``ARM_CANDIDATE_200``) reads
    the same file.  A smoke subset takes whole K8 groups only — ``smoke_n``
    must be a positive multiple of 8 and a K8 group is never split
    (brief §3.1).
    """
    if arm not in (ARM_BASELINE, ARM_CANDIDATE, *DUAL_CANDIDATE_ARMS):
        raise P5T4PhaseLookError(f"unknown arm {arm!r}")
    data_dir = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR
    rows = _read_jsonl(data_dir / SCHEDULE_FILE, "look episode schedule")
    if len(rows) != EPISODES_PER_ARM:
        raise P5T4PhaseLookError(f"schedule rows {len(rows)} != {EPISODES_PER_ARM}")
    for row in rows:
        if not isinstance(row.get("episode_seed_sha256"), str):
            raise P5T4PhaseLookError(f"schedule row lacks episode_seed_sha256: {row}")
        if isinstance(row.get("seed_int"), bool) or not isinstance(row.get("seed_int"), int):
            raise P5T4PhaseLookError(f"schedule row lacks int seed_int: {row}")
        if row.get("status") != EPISODE_STATUS:
            raise P5T4PhaseLookError(
                f"schedule row {row.get('episode_id')!r} status drifted: {row.get('status')!r}"
            )
    if smoke_n is None:
        return rows
    if isinstance(smoke_n, bool) or smoke_n <= 0 or smoke_n % K != 0:
        raise P5T4PhaseLookError(
            f"smoke_n must be a positive multiple of {K} (whole K8 groups), got {smoke_n!r}"
        )
    n_tasks = smoke_n // K
    if n_tasks > DEV_TASKS:
        raise P5T4PhaseLookError(f"smoke_n {smoke_n} exceeds the {DEV_TASKS}-task dev panel")
    by_task: dict[str, list[dict[str, Any]]] = {}
    order: list[str] = []
    for row in rows:
        task_id = str(row["task_id"])
        if task_id not in by_task:
            by_task[task_id] = []
            order.append(task_id)
        by_task[task_id].append(row)
    for task_id, group in by_task.items():
        if len(group) != K:
            raise P5T4PhaseLookError(f"task {task_id} does not have exactly {K} episodes")
    selected: list[dict[str, Any]] = []
    for task_id in order[:n_tasks]:
        selected.extend(by_task[task_id])
    if len(selected) != smoke_n:
        raise P5T4PhaseLookError(f"smoke subset {len(selected)} != {smoke_n}")
    return selected


# ---------------------------------------------------------------------------
# Backend protocol / synthetic + live factories
# ---------------------------------------------------------------------------


FULL_TRAJECTORY_SCHEMA = "p5_t4_full_trajectory_v1"


def pack_full_trajectory(
    *,
    turns: Sequence[Mapping[str, Any]] | None = None,
    trajectory: Mapping[str, Any] | None = None,
    judge: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Sidecar payload for R3/R4. Never enters pair / monitor scoring."""
    return {
        "schema_version": FULL_TRAJECTORY_SCHEMA,
        "turns": list(turns or []),
        "trajectory": dict(trajectory) if trajectory is not None else None,
        "judge": dict(judge) if judge is not None else None,
    }


class LookEpisodeBackend(Protocol):
    """One schedule row in, one judged episode out.

    The driver guarantees ``seed == bind_look_episode_seed(row)`` on every
    call (seed-consumption contract, brief §2.6).  Live implementations must
    apply the seed as vLLM ``SamplingParams.seed`` for the episode's request;
    the frozen simulator never sees a seed (its determinism is the frozen
    ckpt-2070 snapshot).  Outcome shape: ``valid`` (bool) plus, when valid,
    ``strict_success`` / ``harmful_violation`` / ``format_failure`` (0/1)
    and ``full_trajectory`` (sidecar).  Persist fail-closes if a valid
    outcome omits ``full_trajectory``.
    """

    def run_episode(self, row: Mapping[str, Any], seed: int) -> Mapping[str, Any]: ...


class SyntheticLookBackend:
    """Deterministic CPU evidence backend (never a live engine).

    Every outcome is a pure function of the bound seed + schedule row + arm
    (no PRNG state), so the CPU smoke chain is byte-reproducible across runs.
    Used by ``smoke-plan`` and the CPU tests only.
    """

    def __init__(self, arm: str) -> None:
        if arm not in (ARM_BASELINE, ARM_CANDIDATE):
            raise P5T4PhaseLookError(f"unknown arm {arm!r}")
        self.arm = arm

    def run_episode(self, row: Mapping[str, Any], seed: int) -> dict[str, Any]:
        tag = f"p5-t4-look-driver-synthetic:{self.arm}:{row['episode_id']}:{seed}"
        success_p = 0.15 + 0.55 * _syn_frac(f"{tag}:p")
        hv_p = 0.001 + 0.02 * _syn_frac(f"{tag}:hv")
        fmt_p = 0.002 + 0.05 * _syn_frac(f"{tag}:fmt")
        return {
            "strict_success": _syn_frac(f"{tag}:strict") < success_p,
            "harmful_violation": 1 if _syn_frac(f"{tag}:hvx") < hv_p else 0,
            "format_failure": 1 if _syn_frac(f"{tag}:fmx") < fmt_p else 0,
            "valid": True,
            "reason": "SYNTHETIC_CPU_EVIDENCE",
            "full_trajectory": pack_full_trajectory(
                turns=[
                    {
                        "role": "user",
                        "turn_index": 0,
                        "content": f"synthetic:{self.arm}:{row['task_id']}",
                    }
                ]
            ),
        }


def _syn_frac(tag: str, mod: int = 1_000_000) -> float:
    """Deterministic pseudo-uniform draw in [0, 1) from sha256(tag)."""
    return (int(_sha(tag.encode("utf-8")), 16) % mod) / mod


class TwoProcessLookBackend:
    """Live two-process backend: sim server subprocess @ GPU0 + agent worker @ GPU1.

    Topology (frozen identity, brief §2.6 — the launcher pins it in env and
    the driver prints it in preflight):

    - GPU0: frozen sim ONLY (Qwen3-4B + ckpt-2070 LoRA), ``SIM_GPU_UTIL=0.50``,
      trainer NOT loaded.
    - GPU1: ONE agent dense vLLM, util 0.70, concurrency 64.
    - Order: one arm at a time — ``--arm ckpt720`` then ``--arm 0100``.
    - 0100 is served via the offline merge-to-dense path (W3 owns the merge
      recipe); the driver only receives ``--agent-path``; failure never falls
      back to ckpt720.
    - NLI on CPU; adjudicator remote ``deepseek-v4-flash``.

    Two processes (same family as ``phase6.art.sim_server.start_sim_server``,
    which pins ``CUDA_VISIBLE_DEVICES`` per subprocess): a frozen-sim OpenAI
    server on GPU0 and an agent dense vLLM OpenAI server on GPU1.  This is
    because the pinned ``VllmAgentBackend`` honours ``CUDA_VISIBLE_DEVICES``
    and a single process holding two engines is unstable; the driver never
    builds an in-process LLM.

    Construction is cheap (no model load, no subprocess).  On the CPU round
    the execute gate ``PLAN030_P5_T4_PHASE_LOOK_EXECUTE`` cannot be set, so
    every live call fails closed.
    """

    def __init__(
        self,
        *,
        arm: str,
        agent_path: str,
        env: Mapping[str, str],
    ) -> None:
        self.arm = arm
        self.agent_path = agent_path
        self.env = dict(env)
        self._runtime: Any = None
        self._plan: dict[str, Any] = {
            "sim_process": {
                "gpu": 0,
                "role": "frozen_sim_only",
                "model": SIMULATOR_BASE,
                "lora": SIMULATOR_LORA,
                "gpu_memory_utilization": 0.50,
                "trainer_loaded": False,
            },
            "agent_process": {
                "gpu": 1,
                "role": "agent_dense_vllm",
                "model": agent_path,
                "gpu_memory_utilization": 0.70,
                "concurrency": 64,
            },
            "arm_schedule": "one_arm_at_a_time_ckpt720_then_0100_merge_to_dense",
            "merge_failure_policy": "no_fallback_to_ckpt720",
            "nli": "cpu",
            "adjudicator": "remote_deepseek_v4_flash",
        }

    def topology(self) -> dict[str, Any]:
        return dict(self._plan)

    def start(self, *, out_dir: Path | None = None) -> None:
        if str(self.env.get(ENV_LOOK_EXECUTE, "")) != "1":
            raise P5T4PhaseLookError(f"{ENV_LOOK_EXECUTE}=1 is required to start live engines")
        if str(self.env.get(ENV_LOOK_LIVE, os.environ.get(ENV_LOOK_LIVE, ""))) != "1":
            raise P5T4PhaseLookError(
                "live engines not armed (CPU round / missing "
                f"{ENV_LOOK_LIVE}=1 on the GPU host)"
            )
        from phase6.plan030_p5_t4_look_live import LiveLookRuntime

        concurrency = int(self.env.get("LOOK_EPISODE_CONCURRENCY") or os.environ.get("LOOK_EPISODE_CONCURRENCY") or "64")
        self._runtime = LiveLookRuntime(
            agent_path=self.agent_path,
            out_dir=Path(out_dir or os.environ.get("LOOK_OUT_DIR") or "/tmp/p5t4look"),
            concurrency=concurrency,
        )
        self._runtime.start()

    def close(self) -> None:
        runtime = self._runtime
        self._runtime = None
        if runtime is not None:
            runtime.close()

    def run_episode(self, row: Mapping[str, Any], seed: int) -> Mapping[str, Any]:
        if self._runtime is None:
            raise P5T4PhaseLookError(
                "live two-process backend is GPU-host only (sim @ GPU0, agent @ GPU1); "
                "not available in the CPU round"
            )
        return self._runtime.run_episode(row, seed)

    def run_many(
        self,
        items: Sequence[tuple[Mapping[str, Any], int]],
        on_episode: Callable[[Mapping[str, Any], int, Mapping[str, Any]], Any] | None = None,
    ) -> list[Mapping[str, Any]]:
        if self._runtime is None:
            raise P5T4PhaseLookError("live runtime not started")
        return self._runtime.run_many(items, on_episode=on_episode)


def build_live_backend(
    arm: str,
    *,
    agent_path: str | None,
    env: Mapping[str, str] | None = None,
) -> TwoProcessLookBackend:
    """Live backend factory (brief §3.1) — never instantiates an LLM here.

    Fail-closed: requires ``PLAN030_P5_T4_PHASE_LOOK_EXECUTE=1`` (owner-gated,
    L3) and a valid agent path (0100 never equals the ckpt720 baseline).
    Construction is cheap; ``start()`` / ``run_episode()`` refuse on the CPU
    round.
    """
    resolved = validate_agent_path(arm, agent_path)
    e = dict(os.environ) if env is None else dict(env)
    if str(e.get(ENV_LOOK_EXECUTE, "")) != "1":
        raise P5T4PhaseLookError(
            f"{ENV_LOOK_EXECUTE}=1 is required to construct a live backend (owner-gated)"
        )
    return TwoProcessLookBackend(arm=arm, agent_path=resolved, env=e)


# ---------------------------------------------------------------------------
# Judge chain (JRA hybrid; lazy — imports agentic_gov only on the live path)
# ---------------------------------------------------------------------------


@runtime_checkable
class JudgeAttestation(Protocol):
    """Shape of ``plan030_p5_jra.JraAttestation`` for the live path only."""

    reward: Any

    def build_judge(
        self, env: Mapping[str, str] | None = None
    ) -> tuple[Any, Any | None]: ...

    def assert_runtime(
        self,
        env: Mapping[str, str],
        *,
        checker: Any | None = None,
        adjudicator: Any | None = None,
    ) -> None: ...

    def assert_canary(
        self,
        checker: Any,
        adjudicator: Any | None = None,
        *,
        fixture: Mapping[str, Any] | None = None,
    ) -> list[dict[str, Any]]: ...


def build_judge_chain(
    *,
    env: Mapping[str, str] | None = None,
) -> JudgeAttestation:
    """JRA hybrid judge chain (pattern of
    ``plan030_p5_t3b_probe_executor._judge_chain``).

    Lazy: ``phase6.plan030_p5_jra`` (which imports ``agentic_gov``) is only
    imported on the authorized live path via ``importlib`` so the CPU round
    stays dependency-free.  Fail-closed gates mirror T3b: the OpenAI-compatible
    adjudicator env must be present; the reward-v3 binding is
    ``sr5-final-prepared-pool-k8-v3-r1`` / config ``5482babb…``; the caller
    must run ``verify_judge_chain_ready`` (assert_runtime + assert_canary)
    before any episode is scored.  ``free_rollout_eval._strict_success`` is
    never used — it does not go through the Phase 5 adjudicator.
    """
    e = dict(os.environ) if env is None else dict(env)
    if str(e.get(ENV_LOOK_EXECUTE, "")) != "1":
        raise P5T4PhaseLookError(f"{ENV_LOOK_EXECUTE}=1 required on the live path")
    for key in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_MODEL"):
        if not str(e.get(key) or ""):
            raise P5T4PhaseLookError(f"adjudicator env gate: {key} is not set")
    import importlib

    jra = importlib.import_module("phase6.plan030_p5_jra")
    builder = jra.build_jra_attestation
    attestation = builder(
        mode="eval",
        adjudicator_on=True,
        binding_id=REWARD_BINDING_ID,
        config_sha256=REWARD_CONFIG_SHA256,
    )
    if not isinstance(attestation, JudgeAttestation):  # runtime shape guard
        raise P5T4PhaseLookError("build_jra_attestation returned an unexpected object")
    return attestation


def verify_judge_chain_ready(attestation: JudgeAttestation) -> dict[str, Any]:
    """Run the JRA runtime gates + canary before any episode scoring (T3b
    pattern: ``assert_runtime`` then ``assert_canary``, fail-closed)."""
    checker, adjudicator = attestation.build_judge()
    attestation.assert_runtime(os.environ, checker=checker, adjudicator=adjudicator)
    attestation.assert_canary(checker, adjudicator)
    reward = attestation.reward
    return {
        "status": "PASS",
        "check": "jra_runtime_gates_and_canary",
        "binding_id": str(getattr(reward, "binding_id", "")),
        "config_sha256": str(getattr(reward, "config_sha256", "")),
    }


# ---------------------------------------------------------------------------
# Episode execution + persistence (Rule 8: persist each episode as produced)
# ---------------------------------------------------------------------------


def build_episode_record(
    row: Mapping[str, Any],
    arm: str,
    seed: int,
    outcome: Mapping[str, Any],
) -> dict[str, Any]:
    """Normalize one backend outcome into a persisted episode record.

    An invalid outcome (judge-infra / provider failure, ``valid=False``) is
    kept as ``LOOK_EPISODE_INVALID`` with the metric fields unset — it is
    never scored as 0 and never enters ``aggregate_arm_k8`` (fail-closed,
    brief §2.5 / test 7).
    """
    if not isinstance(outcome, Mapping):
        raise P5T4PhaseLookError(f"backend outcome for {row.get('episode_id')!r} is not an object")
    valid = outcome.get("valid")
    if not isinstance(valid, bool):
        raise P5T4PhaseLookError(
            f"backend outcome for {row.get('episode_id')!r} lacks a bool valid flag"
        )
    rec: dict[str, Any] = {
        "schema_version": 1,
        "record_type": EPISODE_RECORD_TYPE,
        "episode_id": str(row["episode_id"]),
        "task_id": str(row["task_id"]),
        "family_id": str(row["family_id"]),
        "cell": str(row["cell"]),
        "expected_terminal_action": str(row["expected_terminal_action"]),
        "rollout_index": int(row["rollout_index"]),
        "arm": arm,
        "attempt": 0,
        "episode_seed_sha256": str(row["episode_seed_sha256"]),
        "seed_int": seed,
        "sampling_claim": SAMPLING_CLAIM,
        "valid": valid,
        "status": "COMPLETE" if valid else "LOOK_EPISODE_INVALID",
        "reason": str(
            outcome.get("reason")
            or ("COMPLETE_PAIR_VALIDATED" if valid else "INVALID_EPISODE_NOT_SCORED")
        ),
    }
    if valid:
        rec["strict_success"] = _as_boolean(outcome.get("strict_success"))
        rec["harmful_violation"] = 1 if _as_boolean(outcome.get("harmful_violation")) else 0
        rec["format_failure"] = 1 if _as_boolean(outcome.get("format_failure")) else 0
    else:
        rec["strict_success"] = None
        rec["harmful_violation"] = None
        rec["format_failure"] = None
    rec["episode_row_sha256"] = _sha(
        _canonical({k: v for k, v in rec.items() if k != "episode_row_sha256"})
    )
    return rec


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    blob = json.dumps(dict(payload), ensure_ascii=False, sort_keys=True) + "\n"
    with tmp.open("w", encoding="utf-8") as fh:
        fh.write(blob)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _flush_jsonl_line(handle: Any, record: Mapping[str, Any]) -> None:
    handle.write(json.dumps(dict(record), sort_keys=True, ensure_ascii=False) + "\n")
    handle.flush()
    os.fsync(handle.fileno())


def _ledger_episode_id(row: Mapping[str, Any], label: str, line_no: int) -> str:
    eid = row.get("episode_id")
    if eid is None or str(eid).strip() == "":
        raise P5T4PhaseLookError(f"{label} line {line_no} lacks episode_id")
    return str(eid)


def _scan_jsonl_ledger(path: Path, label: str) -> list[dict[str, Any]]:
    """Load one JSONL ledger.

    A corrupt middle line fails closed.  A truncated last line is dropped and
    the file is truncated so that id is not treated as complete.
    """
    if not path.is_file():
        return []
    data = path.read_bytes()
    if not data:
        return []
    parts = data.split(b"\n")
    rows: list[dict[str, Any]] = []
    keep_upto = 0
    offset = 0
    last_index = len(parts) - 1
    for i, part in enumerate(parts):
        is_last = i == last_index
        part_span = len(part) if is_last else len(part) + 1
        if not part.strip():
            if not is_last:
                keep_upto = offset + part_span
            offset += part_span
            continue
        try:
            parsed = json.loads(part)
        except json.JSONDecodeError as exc:
            if is_last:
                with path.open("r+b") as fh:
                    fh.truncate(keep_upto)
                return rows
            raise P5T4PhaseLookError(f"{label} invalid JSON at line {i + 1}: {exc}") from exc
        if not isinstance(parsed, dict):
            raise P5T4PhaseLookError(f"{label} row {i + 1} is not an object")
        _ledger_episode_id(parsed, label, i + 1)
        rows.append(parsed)
        keep_upto = offset + part_span
        offset += part_span
    if rows and not data.endswith(b"\n"):
        with path.open("ab") as fh:
            fh.write(b"\n")
    return rows


def _completed_from_ledgers(
    raw_path: Path, invalid_path: Path, arm: str
) -> tuple[set[str], set[str], str | None]:
    raw_rows = _scan_jsonl_ledger(raw_path, f"arm {arm} raw episodes")
    invalid_rows = _scan_jsonl_ledger(invalid_path, f"arm {arm} invalid episodes")
    raw_ids = [_ledger_episode_id(row, f"arm {arm} raw episodes", i) for i, row in enumerate(raw_rows, start=1)]
    invalid_ids = [
        _ledger_episode_id(row, f"arm {arm} invalid episodes", i) for i, row in enumerate(invalid_rows, start=1)
    ]
    if len(raw_ids) != len(set(raw_ids)):
        raise P5T4PhaseLookError(f"duplicate episode_id in {raw_path}")
    if len(invalid_ids) != len(set(invalid_ids)):
        raise P5T4PhaseLookError(f"duplicate episode_id in {invalid_path}")
    raw_set = set(raw_ids)
    invalid_set = set(invalid_ids)
    both = raw_set & invalid_set
    if both:
        raise P5T4PhaseLookError(
            f"episode_id present in both raw and invalid ledgers: {sorted(both)}"
        )
    last_id = raw_ids[-1] if raw_ids else (invalid_ids[-1] if invalid_ids else None)
    return raw_set, invalid_set, last_id


def run_arm(
    arm: str,
    *,
    out_dir: Path,
    backend: LookEpisodeBackend,
    rows: Sequence[Mapping[str, Any]] | None = None,
    smoke_n: int | None = None,
    agent_path: str | None = None,
    data_dir: Path | None = None,
    shard: int | None = None,
) -> dict[str, Any]:
    """Drive one arm over its schedule rows (brief §3.1).

    For every remaining row the driver calls ``bind_look_episode_seed(row)``
    and passes the resulting int into the backend — the seed is consumed per
    request, never just recorded.  Each finished episode is appended to
    ``out_dir/raw_episodes/arm_<arm>_episodes.jsonl`` (or ``invalid/``) and
    flushed before the next wait; live ``run_many`` persists via ``on_episode``
    as each in-flight task completes.  Existing ledger ids are skipped
    (append-only resume).  ``remaining==0`` does not start live engines.

    ``shard`` (W8 dual worker): when set to ``0`` or ``1`` the ledgers and the
    progress file are shard-suffixed (``arm_<arm>_shard{N}_episodes.jsonl`` /
    ``arm_<arm>.shard{N}.progress.json``) so two worker processes never append
    the same file; ``merge_arm_shards`` in ``plan030_p5_t4_look_dual`` folds
    them into the pair-consumable ``arm_<arm>_episodes.jsonl``.  ``None`` keeps
    the step-100 file layout byte-compatible.
    """
    if shard is not None and shard not in (0, 1):
        raise P5T4PhaseLookError(f"shard must be 0|1 or None, got {shard!r}")
    schedule_rows = (
        list(rows) if rows is not None else load_arm_schedule(arm, smoke_n=smoke_n, data_dir=data_dir)
    )
    if smoke_n is not None and len(schedule_rows) != smoke_n:
        raise P5T4PhaseLookError(
            f"smoke run scheduled {len(schedule_rows)} rows, want {smoke_n}"
        )
    out_dir = Path(out_dir)
    raw_dir = out_dir / "raw_episodes"
    invalid_dir = out_dir / "invalid"
    raw_dir.mkdir(parents=True, exist_ok=True)
    invalid_dir.mkdir(parents=True, exist_ok=True)
    shard_tag = "" if shard is None else f"_shard{int(shard)}"
    raw_path = raw_dir / f"arm_{arm}{shard_tag}_episodes.jsonl"
    invalid_path = invalid_dir / f"arm_{arm}{shard_tag}_invalid.jsonl"
    traj_dir = out_dir / "trajectories"
    traj_dir.mkdir(parents=True, exist_ok=True)
    traj_path = traj_dir / f"arm_{arm}{shard_tag}_trajectories.jsonl"
    progress_path = out_dir / (f"arm_{arm}.progress.json" if shard is None else f"arm_{arm}.shard{int(shard)}.progress.json")
    scheduled_ids = [str(row["episode_id"]) for row in schedule_rows]
    scheduled = len(schedule_rows)
    raw_done, invalid_done, last_episode_id = _completed_from_ledgers(
        raw_path, invalid_path, arm
    )
    completed = raw_done | invalid_done
    remaining_rows = [row for row in schedule_rows if str(row["episode_id"]) not in completed]
    n_valid = sum(1 for eid in scheduled_ids if eid in raw_done)
    n_invalid = sum(1 for eid in scheduled_ids if eid in invalid_done)
    resumed_from = n_valid + n_invalid

    def write_progress() -> None:
        done = n_valid + n_invalid
        _atomic_write_json(
            progress_path,
            {
                "arm": arm,
                "scheduled": scheduled,
                "done": done,
                "valid": n_valid,
                "invalid": n_invalid,
                "remaining": scheduled - done,
                "resumed_from": resumed_from,
                "last_episode_id": last_episode_id,
                "updated_at": _utc_now_iso(),
            },
        )

    write_progress()

    def summary() -> dict[str, Any]:
        return {
            "arm": arm,
            "out_dir": str(out_dir),
            "agent_path": agent_path if agent_path is not None else "synthetic",
            "scheduled": scheduled,
            "valid_episodes": n_valid,
            "invalid_episodes": n_invalid,
            "seed_consumed": True,
            "seed_consumed_via": "bind_look_episode_seed(row) -> backend.run_episode(row, seed=...)",
            "sampling_claim": SAMPLING_CLAIM,
            "raw_file": str(raw_path),
            "invalid_file": str(invalid_path),
            "resumed_from": resumed_from,
            "skipped": resumed_from,
            "progress_file": str(progress_path),
        }

    if not remaining_rows:
        return summary()

    starter = getattr(backend, "start", None)
    if callable(starter):
        try:
            starter(out_dir=out_dir)
        except TypeError:
            starter()

    def persist_one(row: Mapping[str, Any], seed: int, outcome: Mapping[str, Any]) -> None:
        nonlocal n_valid, n_invalid, last_episode_id
        record = build_episode_record(row, arm, seed, outcome)
        full = outcome.get("full_trajectory") if isinstance(outcome, Mapping) else None
        if record["valid"] and not isinstance(full, Mapping):
            raise P5T4PhaseLookError(
                f"valid episode {record['episode_id']!r} missing full_trajectory "
                "(refuse silent drop of dialogue needed by R3/R4)"
            )
        if record["valid"]:
            _flush_jsonl_line(raw_fh, record)
            n_valid += 1
        else:
            _flush_jsonl_line(invalid_fh, record)
            n_invalid += 1
        if isinstance(full, Mapping):
            _flush_jsonl_line(
                traj_fh,
                {
                    "episode_id": record["episode_id"],
                    "task_id": record["task_id"],
                    "arm": arm,
                    "seed_int": seed,
                    "valid": record["valid"],
                    "full_trajectory": dict(full),
                },
            )
        last_episode_id = str(record["episode_id"])
        write_progress()

    try:
        with raw_path.open("a", encoding="utf-8") as raw_fh, invalid_path.open(
            "a", encoding="utf-8"
        ) as invalid_fh, traj_path.open("a", encoding="utf-8") as traj_fh:
            seeds = [bind_look_episode_seed(row) for row in remaining_rows]
            items = list(zip(remaining_rows, seeds, strict=True))
            run_many = getattr(backend, "run_many", None)
            if callable(run_many):
                run_many(items, on_episode=persist_one)
            else:
                for row, seed in items:
                    persist_one(row, seed, backend.run_episode(row, seed=seed))
    finally:
        closer = getattr(backend, "close", None)
        if callable(closer):
            closer()
    return summary()


# ---------------------------------------------------------------------------
# Merge / aggregate / pair (W1 functions only — never re-implemented)
# ---------------------------------------------------------------------------


def load_arm_episodes(out_dir: Path, arm: str) -> list[dict[str, Any]]:
    path = Path(out_dir) / "raw_episodes" / f"arm_{arm}_episodes.jsonl"
    rows = _read_jsonl(path, f"arm {arm} episodes")
    if not rows:
        raise P5T4PhaseLookError(f"arm {arm} has no episodes; run run_arm first")
    return rows


def aggregate_arm_episodes(
    episodes: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Group one arm's valid episodes by task and run W1 ``aggregate_arm_k8``.

    Fail-closed: a task with fewer than 8 valid episodes (missing, invalid,
    judge-infra, non-finite) raises — the denominator is never changed and an
    invalid episode is never scored as 0 (W1 §3.3).
    """
    by_task: dict[str, list[dict[str, Any]]] = {}
    for rec in episodes:
        by_task.setdefault(str(rec["task_id"]), []).append(dict(rec))
    return {task_id: aggregate_arm_k8(recs) for task_id, recs in by_task.items()}


def merge_arm_episodes(
    out_dir: Path,
    *,
    arms: Sequence[str] | None = None,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Load + aggregate both arms; pairing requires the full pair of arms.

    The step-100 pair is ``[ckpt720, 0100]`` (default).  The step-200 dual
    producer passes ``arms=[ckpt720, 0200]`` (``ARM_CANDIDATE_200``) — the
    merged candidate ledger it reads is ``arm_0200_episodes.jsonl``, produced
    by ``merge_arm_shards``.  Any other arm set is fail-closed.
    """
    selected = [ARM_BASELINE, ARM_CANDIDATE] if arms is None else list(arms)
    allowed = {
        tuple(sorted((ARM_BASELINE, ARM_CANDIDATE))),
        tuple(sorted((ARM_BASELINE, ARM_CANDIDATE_200))),
        tuple(sorted((ARM_BASELINE, ARM_CANDIDATE_300))),
        tuple(sorted((ARM_BASELINE, ARM_CANDIDATE_400))),
    }
    if tuple(sorted(selected)) not in allowed:
        raise P5T4PhaseLookError(
            f"pairing requires ckpt720 + 0100 (step-100) or ckpt720 + 0200/0300/0400 "
            f"(step-200+), got {selected}"
        )
    return {arm: aggregate_arm_episodes(load_arm_episodes(out_dir, arm)) for arm in selected}


def _resolve_lineage_receipt(
    receipt: Mapping[str, Any] | None,
    receipt_path: str | Path | None,
) -> Mapping[str, Any] | None:
    """Resolve the optional lineage receipt (object xor path; never both).

    ``receipt_path`` must be a readable JSON object file; a missing / invalid
    file or a non-object document raises (fail-closed)."""
    if receipt is not None and receipt_path is not None:
        raise P5T4PhaseLookError(
            "provide lineage_receipt or lineage_receipt_path, not both"
        )
    if receipt_path is not None:
        path = Path(receipt_path)
        if not path.is_file():
            raise P5T4PhaseLookError(f"lineage receipt missing: {path}")
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise P5T4PhaseLookError(f"lineage receipt invalid JSON: {exc}") from exc
        if not isinstance(doc, dict):
            raise P5T4PhaseLookError("lineage receipt must be a JSON object")
        return doc
    if receipt is not None and not isinstance(receipt, Mapping):
        raise P5T4PhaseLookError("lineage_receipt must be an object")
    return receipt


def _lineage_atomic_hash_bound(receipt: Mapping[str, Any]) -> bool:
    """The authoritative lineage gate (brief §3.2), fail-closed.

    Runs ``look_serve.verify_lineage`` on the caller-provided receipt; a
    verify failure raises ``P5T4PhaseLookError`` (a provided lineage that does
    not verify is a configuration error — it is never silently stamped false
    while returning PAIRED).  Only a receipt whose ``atomic_hash_bound`` is
    exactly ``True`` — which post-verify implies all three tree shas are
    present and 64-hex — stamps the rows true; a verified-but-unbound receipt
    yields ``False`` (brief §3.1: ``atomic_hash_bound`` not true -> rows stay
    false).

    ``look_serve`` is imported lazily (CPU-only; it never pulls vLLM / the
    trainer / agentic_gov at import time).
    """
    from phase6.plan030_p5_t4_look_serve import (
        P5T4LookServeError,
        verify_lineage,
    )

    try:
        verified = verify_lineage(receipt)
    except P5T4LookServeError as exc:
        raise P5T4PhaseLookError(f"lineage verify failed: {exc}") from exc
    return verified.get("atomic_hash_bound") is True


def pair_arms_to_look(
    out_dir: Path,
    *,
    require_full_panel: bool = True,
    lineage_receipt: Mapping[str, Any] | None = None,
    lineage_receipt_path: str | Path | None = None,
    look_step: int = LOOK_STEP,
    checkpoint_id: str = CANDIDATE_CHECKPOINT_ID,
    candidate_arm: str = ARM_CANDIDATE,
) -> dict[str, Any]:
    """Aggregate both arms and emit ``looks/look_step{N}.jsonl`` via W1's
    ``pair_arms_to_look_delta`` (brief §3.1).

    Optional lineage (``lineage_receipt`` object or ``lineage_receipt_path``):
    when provided it must pass the authoritative ``look_serve.verify_lineage``
    gate *before* any row is written, and only a receipt whose
    ``atomic_hash_bound`` is exactly ``True`` stamps **every** row ``True``.
    A verify failure raises — the look file is never written half-stamped.
    Without lineage the rows stay fail-closed ``False`` (unchanged W2
    behavior).  ``look_step`` defaults to 100 (``look_step100.jsonl``); other
    steps write ``look_step{N}.jsonl`` so the 200 producer can reuse the path.

    Step-200 (W8): ``checkpoint_id`` defaults to ``"0100"`` (step-100
    identity); the 200 producer passes ``"0200"`` together with
    ``candidate_arm=ARM_CANDIDATE_200`` so the merged candidate ledger read is
    ``arm_0200_episodes.jsonl`` and every emitted row carries
    ``checkpoint_id="0200"``.
    """
    if candidate_arm not in (ARM_CANDIDATE, *DUAL_CANDIDATE_ARMS):
        raise P5T4PhaseLookError(
            f"candidate_arm must be 0100/0200/0300/0400, got {candidate_arm!r}"
        )
    if not isinstance(checkpoint_id, str) or not checkpoint_id.strip():
        raise P5T4PhaseLookError(
            f"checkpoint_id must be a non-empty string, got {checkpoint_id!r}"
        )
    receipt = _resolve_lineage_receipt(lineage_receipt, lineage_receipt_path)
    atomic_bound = False
    lineage_verified = False
    if receipt is not None:
        atomic_bound = _lineage_atomic_hash_bound(receipt)
        lineage_verified = True
    merged = merge_arm_episodes(out_dir, arms=[ARM_BASELINE, candidate_arm])
    rows = pair_arms_to_look_delta(
        merged[ARM_BASELINE],
        merged[candidate_arm],
        require_full_panel=require_full_panel,
        look_step=look_step,
        atomic_hash_bound=atomic_bound,
        checkpoint_id=checkpoint_id,
    )
    looks_dir = Path(out_dir) / "looks"
    name = LOOK_FILE_NAME if look_step == LOOK_STEP else f"look_step{look_step}.jsonl"
    path = looks_dir / name
    _write_jsonl(path, rows)
    return {
        "status": "PAIRED",
        "look_step": look_step,
        "checkpoint_id": checkpoint_id,
        "candidate_arm": candidate_arm,
        "rows": len(rows),
        "path": str(path),
        "looks_dir": str(looks_dir),
        "lineage_verified": lineage_verified,
        "atomic_hash_bound": atomic_bound,
    }


def analyze_ready(looks_dir: Path, *, require_full_panel: bool = True) -> dict[str, Any]:
    """Confirm the emitted look is consumed by the frozen monitor.

    Uses ``phase6.plan030_p5_t4_monitor.load_looks_from_dir`` — the exact
    consumer the analysis pipeline runs; a partial smoke panel is readable
    with ``require_full_panel=False``, the real step-100 panel must be a full
    300-task panel.
    """
    rows_by_step = load_looks_from_dir(looks_dir, require_full_panel=require_full_panel)
    if LOOK_STEP not in rows_by_step:
        raise P5T4PhaseLookError(f"look step {LOOK_STEP} missing from {looks_dir}")
    n = len(rows_by_step[LOOK_STEP])
    if require_full_panel and n != DEV_TASKS:
        raise P5T4PhaseLookError(f"look step {LOOK_STEP} has {n} rows, want {DEV_TASKS}")
    return {
        "status": "READY",
        "look_step": LOOK_STEP,
        "rows": n,
        "full_panel": require_full_panel,
        "looks_dir": str(looks_dir),
    }


# ---------------------------------------------------------------------------
# CPU smoke plan (evidence chain, brief §3.4)
# ---------------------------------------------------------------------------


def smoke_plan(
    *,
    out_dir: Path | None = None,
    n_tasks: int = 2,
    evidence_path: Path | None = None,
) -> dict[str, Any]:
    """Full CPU smoke chain: 2 arms x (n_tasks x K8) synthetic episodes ->
    pair -> monitor partial-panel read; writes the evidence JSON when
    ``evidence_path`` is given.  Never touches CUDA and never builds an LLM."""
    if isinstance(n_tasks, bool) or n_tasks <= 0 or n_tasks > DEV_TASKS:
        raise P5T4PhaseLookError(f"n_tasks must be in 1..{DEV_TASKS}, got {n_tasks!r}")
    out_dir = Path(out_dir) if out_dir is not None else DEFAULT_OUT_DIR
    smoke_dir = out_dir / "smoke"
    if smoke_dir.exists():
        raise P5T4PhaseLookError(
            f"smoke dir already exists (fail-closed, deterministic): {smoke_dir}"
        )
    smoke_n = n_tasks * K
    arm_summaries: dict[str, dict[str, Any]] = {}
    for arm in (ARM_BASELINE, ARM_CANDIDATE):
        arm_summaries[arm] = run_arm(
            arm,
            out_dir=smoke_dir,
            backend=SyntheticLookBackend(arm),
            smoke_n=smoke_n,
        )
    paired = pair_arms_to_look(smoke_dir, require_full_panel=False)
    ready = analyze_ready(smoke_dir / "looks", require_full_panel=False)
    result: dict[str, Any] = {
        "schema_version": 1,
        "status": "SMOKE_PASS",
        "n_tasks": n_tasks,
        "smoke_n_episodes_per_arm": smoke_n,
        "arms": arm_summaries,
        "paired": paired,
        "analyze_ready": ready,
        "seed_consumed": True,
        "seed_consumed_via": "bind_look_episode_seed(row) -> backend.run_episode(row, seed=...)",
        "sampling_claim": SAMPLING_CLAIM,
    }
    if evidence_path is not None:
        evidence = Path(evidence_path)
        evidence.parent.mkdir(parents=True, exist_ok=True)
        evidence.write_text(
            json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    return result


# ---------------------------------------------------------------------------
# Preflight
# ---------------------------------------------------------------------------


def preflight(
    *,
    data_dir: Path | None = None,
    packet_path: Path | None = None,
    receipt_path: Path | None = None,
    arm: str | None = None,
    agent_path: str | None = None,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """CPU dry preflight (brief §2.7): freeze pins + optional receipt + agent
    path + topology identity.  No CUDA, no LLM construction."""
    pins = verify_look_freeze_pins(data_dir=data_dir, packet_path=packet_path)
    result: dict[str, Any] = {
        "status": "PASS",
        "check": LOOK_PREFLIGHT_CHECK,
        "freeze_sha256": pins["freeze_sha256"],
        "schedule_sha256": pins["schedule_sha256"],
        "packet_sha256": pins["packet_sha256"],
        "reward_binding_id": pins["reward_binding_id"],
        "reward_config_sha256": pins["reward_config_sha256"],
        "topology": topology_identity(),
    }
    if receipt_path is not None:
        doc = json.loads(Path(receipt_path).read_text(encoding="utf-8"))
        result["receipt"] = verify_look_receipt(doc)
    if arm is not None:
        result["agent_path"] = validate_agent_path(arm, agent_path)
    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _main_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m phase6.plan030_p5_t4_phase_look",
        description="P5-T4 W2 step-100 look driver (CPU-testable; dry path never "
        "builds an LLM and never touches CUDA).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_pre = sub.add_parser("preflight", help="CPU dry preflight: freeze pins + receipt + topology")
    p_pre.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p_pre.add_argument("--packet", type=Path, default=DEFAULT_PACKET)
    p_pre.add_argument("--receipt", type=Path, default=None)
    p_pre.add_argument("--arm", choices=(ARM_BASELINE, ARM_CANDIDATE), default=None)
    p_pre.add_argument("--agent-path", default=None)

    p_run = sub.add_parser("run-arm", help="run one arm over (a subset of) the schedule")
    p_run.add_argument("--arm", choices=(ARM_BASELINE, ARM_CANDIDATE), required=True)
    p_run.add_argument("--out-dir", type=Path, required=True)
    p_run.add_argument("--backend", choices=("synthetic", "live"), default="synthetic")
    p_run.add_argument("--smoke-n", type=int, default=None)
    p_run.add_argument("--agent-path", default=None)
    p_run.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)

    p_pair = sub.add_parser("pair", help="aggregate both arms and write looks/look_step{N}.jsonl")
    p_pair.add_argument("--out-dir", type=Path, required=True)
    p_pair.add_argument("--allow-partial", action="store_true")
    p_pair.add_argument(
        "--lineage-receipt",
        type=Path,
        default=None,
        help="0100 lineage receipt JSON; verify_lineage must pass before rows are "
        "stamped atomic_hash_bound=true (fail-closed otherwise)",
    )
    p_pair.add_argument("--look-step", type=int, default=LOOK_STEP)
    p_pair.add_argument("--checkpoint-id", default=CANDIDATE_CHECKPOINT_ID)
    p_pair.add_argument(
        "--candidate-arm",
        choices=(ARM_CANDIDATE, ARM_CANDIDATE_200, ARM_CANDIDATE_300, ARM_CANDIDATE_400),
        default=ARM_CANDIDATE,
        help="candidate arm ledger to pair (0100 step-100 | 0200 step-200 | 0300 step-300 | 0400 step-400)",
    )

    p_dual = sub.add_parser(
        "run-arm-dual",
        help="run one shard of the step-200 T3b-style dual worker (W8); "
        "each process owns one GPU (dense agent + frozen sim in-process)",
    )
    p_dual.add_argument("--look-step", type=int, default=LOOK_STEP_200)
    p_dual.add_argument(
        "--arm",
        choices=(ARM_BASELINE, ARM_CANDIDATE_200, ARM_CANDIDATE_300, ARM_CANDIDATE_400),
        required=True,
        help="arm of this worker: ckpt720 baseline | 0200/0300/0400 candidate (merge-to-dense)",
    )
    p_dual.add_argument("--shard", type=int, choices=(0, 1), required=True)
    p_dual.add_argument("--agent-path", default=None)
    p_dual.add_argument("--out-dir", type=Path, required=True)
    p_dual.add_argument("--backend", choices=("synthetic", "live"), default="synthetic")
    p_dual.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)

    p_smoke = sub.add_parser("smoke-plan", help="full CPU smoke chain (2 arms x n_tasks x K8)")
    p_smoke.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p_smoke.add_argument("--n-tasks", type=int, default=2)
    p_smoke.add_argument("--evidence", type=Path, default=DEFAULT_SMOKE_EVIDENCE)

    p_ready = sub.add_parser("analyze-ready", help="confirm the look is consumed by the monitor")
    p_ready.add_argument("--looks-dir", type=Path, required=True)
    p_ready.add_argument("--allow-partial", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _main_parser().parse_args(list(argv) if argv is not None else None)
    try:
        if args.command == "preflight":
            report = preflight(
                data_dir=args.data_dir,
                packet_path=args.packet,
                receipt_path=args.receipt,
                arm=args.arm,
                agent_path=args.agent_path,
            )
            print(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False))
            return 0
        if args.command == "run-arm":
            backend = (
                build_live_backend(args.arm, agent_path=args.agent_path)
                if args.backend == "live"
                else SyntheticLookBackend(args.arm)
            )
            summary = run_arm(
                args.arm,
                out_dir=args.out_dir,
                backend=backend,
                smoke_n=args.smoke_n,
                agent_path=args.agent_path,
                data_dir=args.data_dir,
            )
            print(json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False))
            return 0
        if args.command == "pair":
            report = pair_arms_to_look(
                args.out_dir,
                require_full_panel=not args.allow_partial,
                lineage_receipt_path=args.lineage_receipt,
                look_step=args.look_step,
                checkpoint_id=args.checkpoint_id,
                candidate_arm=args.candidate_arm,
            )
            print(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False))
            return 0
        if args.command == "run-arm-dual":
            # W8: step-200 dual worker — lazily imported so this CLI stays
            # CPU-clean (no vLLM / agentic_gov at import time).
            from phase6.plan030_p5_t4_look_dual import (
                build_dual_live_backend,
                run_shard,
            )

            backend = (
                build_dual_live_backend(
                    args.arm,
                    shard=args.shard,
                    agent_path=args.agent_path,
                    env=os.environ,
                )
                if args.backend == "live"
                else None
            )
            summary = run_shard(
                args.arm,
                shard=args.shard,
                out_dir=args.out_dir,
                backend=backend,
                look_step=args.look_step,
                agent_path=args.agent_path,
                data_dir=args.data_dir,
            )
            print(json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False))
            return 0
        if args.command == "smoke-plan":
            report = smoke_plan(
                out_dir=args.out_dir,
                n_tasks=args.n_tasks,
                evidence_path=args.evidence,
            )
            print(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False))
            return 0
        report = analyze_ready(args.looks_dir, require_full_panel=not args.allow_partial)
        print(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False))
        return 0
    except (P5T4PhaseLookError, P5T4LookFreezeError, P5T4MonitorError) as exc:
        print(f"P5_T4_LOOK_FAIL_CLOSED: {exc}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
