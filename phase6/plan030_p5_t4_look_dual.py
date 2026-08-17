"""P5-T4 W8: step-200 look — T3b-style dual worker (CPU-testable).

Implements the step-200 paired 300-dev x K=8 look on the E2 run (ART 0200
candidate) as a **dual-worker** eval stack, per the owner decision 2026-08-14
(brief §0/§3): every GPU card runs the *dense agent + frozen simulator in the
same process* (T3b same-card shape, NOT the step-100 eval-dedicated split where
GPU0 serves the sim and GPU1 the agent), and the 300 tasks are cut into two
shards by **whole K8 groups** (first 150 tasks / last 150 tasks in schedule
first-appearance order), 1,200 episodes per shard.  One arm at a time:
``ckpt720`` then ``0200`` (merge-to-dense; the real 0200 merge is NOT
implemented here).  The step-100 ``LiveLookRuntime`` stays untouched.

This module is CPU-only: it never imports vLLM / agentic_gov / the ART trainer
at import time and never touches a GPU.  The real dual live engine is built
only inside ``DualShardLiveRuntime.start()`` behind the owner execute gate
``PLAN030_P5_T4_PHASE_LOOK_EXECUTE=1`` plus the parallel live gate
``PLAN030_P5_T4_LOOK_DUAL_LIVE_ENGINES=1`` (step-100 uses
``PLAN030_P5_T4_LOOK_LIVE_ENGINES``).  CPU tests drive the fake
``SyntheticDualLookBackend`` through the same ``run_shard`` seam.

Layout (per shard process):

- shard 0 writes ``raw_episodes/arm_<arm>_shard0_episodes.jsonl``
  (``invalid/arm_<arm>_shard0_invalid.jsonl``) and ``arm_<arm>.shard0.progress.json``
- shard 1 writes the ``..._shard1_...`` siblings
- ``merge_arm_shards`` folds both into the pair-consumable
  ``arm_<arm>_episodes.jsonl`` (duplicate ``episode_id`` -> fail-closed); the
  two worker processes never append the same file.
- ``pair`` consumes only the merged ledgers with ``look_step=200`` /
  ``checkpoint_id="0200"`` / candidate arm ``0200``.

Seeds are consumed, never just recorded (§2.6): every episode binds
``bind_look_episode_seed(row) -> SamplingParams.seed`` via
``set_request_seed`` + ``SeededVllmAgentBackend`` (NOT the T3b
record-but-ignore policy).
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from phase6.plan030_p5_t4_contract import (
    AGENT_PATH,
    REPO_ROOT,
    REWARD_BINDING_ID,
    REWARD_CONFIG_SHA256,
    SIMULATOR_BASE,
    SIMULATOR_LORA,
)
from phase6.plan030_p5_t4_look_freeze import (
    DEFAULT_DATA_DIR,
    DEFAULT_PACKET,
    K,
    P5T4LookFreezeError,
)
from phase6.plan030_p5_t4_phase_look import (
    ARM_BASELINE,
    ARM_CANDIDATE,
    ARM_CANDIDATE_200,
    ARM_CANDIDATE_300,
    ARM_CANDIDATE_400,
    ARM_CANDIDATE_500,
    CANDIDATE_CHECKPOINT_ID_200,
    CANDIDATE_CHECKPOINT_ID_500,
    DUAL_CANDIDATE_ARMS,
    ENV_LOOK_DUAL_LIVE,
    ENV_LOOK_EXECUTE,
    LOOK_STEP_200,
    LOOK_STEP_300,
    LOOK_STEP_400,
    LOOK_STEP_500,
    LookEpisodeBackend,
    P5T4PhaseLookError,
    build_judge_chain,
    load_arm_schedule,
    normalize_path,
    pack_full_trajectory,
    run_arm,
    verify_judge_chain_ready,
    verify_look_freeze_pins,
)

# ---------------------------------------------------------------------------
# Dual-worker identity pins (brief §3.1 / §3.2)
# ---------------------------------------------------------------------------

DUAL_PREFLIGHT_CHECK = "plan030_p5_t4_phase_look_200_dual_preflight"

# T3b same-card evidence (brief §2.5): agent 0.45 / sim 0.30 per card.
DUAL_AGENT_GPU_UTIL = 0.45
DUAL_SIM_GPU_UTIL = 0.30
# Concurrency per card is 8 — never the step-100 64 (that was the split-card
# worker where one card only held the agent; brief §6 red line).
DUAL_CONCURRENCY_PER_CARD = 8

# Full-panel shard shape: 300 tasks -> 150 + 150, each 150 x K8 = 1200 episodes.
FULL_PANEL_TASKS_PER_SHARD = 150
FULL_PANEL_EPISODES_PER_SHARD = FULL_PANEL_TASKS_PER_SHARD * K  # 1200

# W17 steering-96 (E4/E5 look amendment, decision 2026-08-17): when the E4
# (step-400) look runs on the frozen 96-task stratified panel it is cut into
# 48 + 48 task shards (96 x K8 = 768 whole panel; 384 episodes per shard).
# The 200/300 default full-panel shape (150 + 150 / 1200) is untouched.
STEERING_96_TASKS_PER_SHARD = 48
STEERING_96_EPISODES_PER_SHARD = STEERING_96_TASKS_PER_SHARD * K  # 384
STEERING_96_PANEL_TASKS = 96
STEERING_96_PANEL_EPISODES = STEERING_96_PANEL_TASKS * K  # 768
PANEL_FULL = "full"
PANEL_STEERING_96 = "96"

DEFAULT_OUT_DIR_200 = REPO_ROOT / "phase6/artifacts/plan030_p5_t4_look_step200_driver_v1"
DEFAULT_SMOKE_EVIDENCE_200 = (
    REPO_ROOT / "phase6/artifacts/plan030_p5_t4_look_evidence/driver_cpu_smoke_200.json"
)

__all__ = [
    "ARM_BASELINE",
    "ARM_CANDIDATE",
    "ARM_CANDIDATE_200",
    "ARM_CANDIDATE_500",
    "CANDIDATE_CHECKPOINT_ID_200",
    "CANDIDATE_CHECKPOINT_ID_500",
    "DUAL_AGENT_GPU_UTIL",
    "DUAL_CONCURRENCY_PER_CARD",
    "DUAL_PREFLIGHT_CHECK",
    "DUAL_SIM_GPU_UTIL",
    "ENV_LOOK_DUAL_LIVE",
    "FULL_PANEL_EPISODES_PER_SHARD",
    "FULL_PANEL_TASKS_PER_SHARD",
    "LOOK_STEP_200",
    "LOOK_STEP_500",
    "STEERING_96_EPISODES_PER_SHARD",
    "STEERING_96_PANEL_EPISODES",
    "STEERING_96_PANEL_TASKS",
    "STEERING_96_TASKS_PER_SHARD",
    "DualShardLiveRuntime",
    "P5T4LookDualError",
    "SyntheticDualLookBackend",
    "build_dual_live_backend",
    "deterministic_two_worker_partition",
    "dual_topology_identity",
    "filter_steering_96_schedule",
    "main",
    "merge_arm_shards",
    "partition_identity",
    "preflight",
    "resolve_dual_panel",
    "run_shard",
    "validate_dual_agent_path",
    "verify_look200_receipt",
]


class P5T4LookDualError(RuntimeError):
    """Fail-closed step-200 dual-worker error."""


# ---------------------------------------------------------------------------
# Pure helpers (self-contained, same conventions as the look family)
# ---------------------------------------------------------------------------


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical(value: Any) -> bytes:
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


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(b"".join(_canonical(dict(row)) for row in rows))
    os.replace(tmp, path)


def _read_jsonl(path: Path, label: str) -> list[dict[str, Any]]:
    if not path.is_file():
        raise P5T4LookDualError(f"{label} missing: {path}")
    rows: list[dict[str, Any]] = []
    for line_no, line in enumerate(path.read_bytes().splitlines(), start=1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as exc:
            raise P5T4LookDualError(f"{label} invalid JSON at line {line_no}: {exc}") from exc
        if not isinstance(raw, dict):
            raise P5T4LookDualError(f"{label} row {line_no} is not an object")
        rows.append(raw)
    return rows


def _syn_frac(tag: str, mod: int = 1_000_000) -> float:
    """Deterministic pseudo-uniform draw in [0, 1) from sha256(tag)."""
    return (int(_sha(tag.encode("utf-8")), 16) % mod) / mod


# ---------------------------------------------------------------------------
# §3.1 Two-worker partition (whole K8 groups, exact halves, pure/deterministic)
# ---------------------------------------------------------------------------


def deterministic_two_worker_partition(
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, tuple[dict[str, Any], ...]]:
    """Split look schedule rows into two shards by whole-K8 task groups.

    Same spirit as T3b's ``deterministic_two_worker_partition`` but look
    specific: it consumes look schedule rows keyed by ``task_id`` (the look
    schedule fields, NOT the T3b ``FreezeContract``) and keeps every K8 group
    on one shard.  Task order = first appearance in ``rows`` (schedule order,
    i.e. members-file order, matching the T3b candidate-order semantics).

    Fail-closed: an empty set, a task group that is not exactly ``K`` rows, or
    an odd task count (unequal halves) all raise — a task is never split
    across cards and the two shards always hold equal episode counts (300 ->
    150+150; a test panel of 2 -> 1+1 or 4 -> 2+2).
    """
    by_task: dict[str, list[dict[str, Any]]] = {}
    order: list[str] = []
    for row in rows:
        if not isinstance(row, Mapping):
            raise P5T4LookDualError("partition row is not an object")
        task_id = str(row.get("task_id") or "").strip()
        if not task_id:
            raise P5T4LookDualError("partition row lacks a task_id")
        if not str(row.get("episode_id") or "").strip():
            raise P5T4LookDualError(f"partition row for task {task_id} lacks an episode_id")
        if task_id not in by_task:
            by_task[task_id] = []
            order.append(task_id)
        by_task[task_id].append(dict(row))
    for task_id, group in by_task.items():
        if len(group) != K:
            raise P5T4LookDualError(
                f"task {task_id!r} does not have exactly {K} episodes "
                f"(got {len(group)}); a K8 group is never split across shards"
            )
    n_tasks = len(order)
    if n_tasks == 0:
        raise P5T4LookDualError("empty episode set for dual-shard partition")
    if n_tasks % 2 != 0:
        raise P5T4LookDualError(
            f"odd task count {n_tasks} cannot form exact halves (fail-closed); "
            f"dual-shard requires an even task count so every shard holds whole "
            f"K8 groups with equal episode counts"
        )
    mid = n_tasks // 2
    shard0_tasks = set(order[:mid])
    rows0 = tuple(row for row in rows if str(row["task_id"]) in shard0_tasks)
    rows1 = tuple(row for row in rows if str(row["task_id"]) not in shard0_tasks)
    ids0 = {str(r["episode_id"]) for r in rows0}
    ids1 = {str(r["episode_id"]) for r in rows1}
    if len(rows0) != len(rows1) or len(rows0) != len(rows) // 2:
        raise P5T4LookDualError(
            f"partition is not exact halves ({len(rows0)}+{len(rows1)} episodes)"
        )
    if ids0 & ids1:
        raise P5T4LookDualError("partition shards overlap (episode ids intersect)")
    if ids0 | ids1 != {str(r["episode_id"]) for r in rows}:
        raise P5T4LookDualError("partition is not a bijection over the episode set")
    return {"0": rows0, "1": rows1}


def partition_identity(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Human/machine readable partition description (preflight + tests)."""
    partition = deterministic_two_worker_partition(rows)
    total_ids = {str(r["episode_id"]) for r in rows}
    result: dict[str, Any] = {
        "total_tasks": len({str(r["task_id"]) for r in rows}),
        "total_episodes": len(rows),
        "equal_episode_halves": True,
        "tasks_split_across_shards": [],
    }
    for shard in ("0", "1"):
        shard_rows = partition[shard]
        result[f"shard{shard}"] = {
            "tasks": len({str(r["task_id"]) for r in shard_rows}),
            "episodes": len(shard_rows),
            "task_ids": sorted({str(r["task_id"]) for r in shard_rows}),
        }
    if result[f"shard0"]["episodes"] != result[f"shard1"]["episodes"]:
        raise P5T4LookDualError("partition identity reports unequal shard sizes")
    for task_id in {str(r["task_id"]) for r in rows}:
        shards_with_task = [
            s
            for s in ("0", "1")
            if task_id in set(result[f"shard{s}"]["task_ids"])
        ]
        if len(shards_with_task) != 1:
            raise P5T4LookDualError(f"task {task_id!r} present in shards {shards_with_task}")
    if sum(result[f"shard{s}"]["episodes"] for s in ("0", "1")) != len(total_ids):
        raise P5T4LookDualError("partition identity episode sum drifted")
    return result


# ---------------------------------------------------------------------------
# W17 steering-96 additive filter (E4/E5 look amendment, additive only)
# ---------------------------------------------------------------------------


def resolve_dual_panel(look_step: int, panel: str | None) -> str:
    """Decide the dual-worker panel for a look step (W17 additive).

    Explicit ``--panel full|96`` wins; otherwise the default is ``96`` for the
    step-400 (E4) look and ``full`` for 200/300, keeping the prior default path
    untouched.
    """
    if panel in (PANEL_FULL, PANEL_STEERING_96):
        return panel
    if panel is not None:
        raise P5T4LookDualError(f"panel must be {PANEL_FULL}|{PANEL_STEERING_96}, got {panel!r}")
    return PANEL_STEERING_96 if int(look_step) in (LOOK_STEP_400, LOOK_STEP_500) else PANEL_FULL


def _steering_96_task_ids() -> set[str]:
    """The frozen 96-task footer task ids (read-only, from the W16 manifest)."""
    from phase6.plan030_p5_t4_look_96 import build_or_load_manifest

    manifest = build_or_load_manifest()
    return {str(p["task_id"]) for p in manifest["ordered_tasks"]}


def filter_steering_96_schedule(
    rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Filter a full schedule to the frozen 96-task steering panel (W17).

    Pure/additive: consumes whole K8 groups for exactly the 96 frozen task ids
    (768 rows).  Fail-closed on anything other than 96 tasks / exactly K rows
    per task.
    """
    task_ids = _steering_96_task_ids()
    if len(task_ids) != STEERING_96_PANEL_TASKS:
        raise P5T4LookDualError(
            f"steering-96 panel has {len(task_ids)} tasks, want {STEERING_96_PANEL_TASKS}"
        )
    filtered = [dict(r) for r in rows if str(r.get("task_id")) in task_ids]
    per_task: dict[str, int] = {}
    for r in filtered:
        tid = str(r["task_id"])
        per_task[tid] = per_task.get(tid, 0) + 1
    if len(per_task) != STEERING_96_PANEL_TASKS or any(
        c != K for c in per_task.values()
    ):
        raise P5T4LookDualError(
            f"steering-96 filtered set not exactly {STEERING_96_PANEL_TASKS} tasks x K={K}: "
            f"{len(per_task)} tasks, per-task counts drifted: {sorted(per_task.items())}"
        )
    if len(filtered) != STEERING_96_PANEL_EPISODES:
        raise P5T4LookDualError(
            f"steering-96 filtered rows {len(filtered)} != {STEERING_96_PANEL_EPISODES} (768)"
        )
    return filtered


# ---------------------------------------------------------------------------
# §3.2 Agent path (no silent fallback to ckpt720)
# ---------------------------------------------------------------------------


def validate_dual_agent_path(
    arm: str,
    agent_path: str | None,
    *,
    require_exists: bool = True,
) -> str:
    """Fail-closed agent-path gate for the step-200 dual worker.

    ``ckpt720`` arm serves only the frozen baseline path (``AGENT_PATH``); an
    explicit ``--agent-path`` must normalize to it.  ``0200`` arm:
    ``--agent-path`` is required, must exist on the host (unless
    ``require_exists=False`` for CPU synthetic evidence), and its normalized
    form must NOT equal the ckpt720 path — otherwise the worker raises
    ``REFUSES_SILENT_FALLBACK_TO_CKPT720`` (dense is an eval derivative; a
    failure never falls back to baseline weights, brief §1 / §3.2).
    """
    if arm not in (ARM_BASELINE, *DUAL_CANDIDATE_ARMS):
        raise P5T4PhaseLookError(f"unknown arm {arm!r} (dual worker serves ckpt720|0200|0300|0400|0500)")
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
        raise P5T4PhaseLookError("--agent-path is required for arm 0200/0300/0400/0500 (merge-to-dense)")
    resolved = normalize_path(agent_path)
    if resolved == ckpt720:
        raise P5T4PhaseLookError(
            "REFUSES_SILENT_FALLBACK_TO_CKPT720: arm 0200/0300/0400/0500 agent-path must not equal "
            "the ckpt720 baseline path (no silent fallback)"
        )
    if require_exists and not Path(agent_path).exists():
        raise P5T4PhaseLookError(f"0200/0300/0400/0500 agent path missing: {agent_path}")
    return resolved


# ---------------------------------------------------------------------------
# §3.2 CPU fake backend (same hash-derived recipe as phase_look, armed for 0200)
# ---------------------------------------------------------------------------


class SyntheticDualLookBackend:
    """Deterministic CPU evidence backend for the step-200 dual worker.

    Every outcome is a pure function of the bound seed + schedule row + arm
    (no PRNG state), byte-reproducible across runs/hosts — evidence only; the
    live engine overwrites these with judged episodes on the GPU window.
    """

    def __init__(self, arm: str) -> None:
        if arm not in (ARM_BASELINE, *DUAL_CANDIDATE_ARMS):
            raise P5T4PhaseLookError(f"unknown arm {arm!r}")
        self.arm = arm

    def run_episode(self, row: Mapping[str, Any], seed: int) -> dict[str, Any]:
        tag = f"p5-t4-look-dual-synthetic:{self.arm}:{row['episode_id']}:{seed}"
        success_p = 0.15 + 0.55 * _syn_frac(f"{tag}:p")
        hv_p = 0.001 + 0.02 * _syn_frac(f"{tag}:hv")
        fmt_p = 0.002 + 0.05 * _syn_frac(f"{tag}:fmt")
        return {
            "strict_success": _syn_frac(f"{tag}:strict") < success_p,
            "harmful_violation": 1 if _syn_frac(f"{tag}:hvx") < hv_p else 0,
            "format_failure": 1 if _syn_frac(f"{tag}:fmx") < fmt_p else 0,
            "valid": True,
            "reason": "SYNTHETIC_CPU_EVIDENCE_DUAL_WORKER",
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


# ---------------------------------------------------------------------------
# §3.2 Live single-GPU worker (dense agent + frozen sim, same card)
# ---------------------------------------------------------------------------

MAX_TURNS = 15


class DualShardLiveRuntime:
    """T3b-style single-GPU worker (step-200): dense agent + frozen sim.

    One process occupies ONE GPU: ``CUDA_VISIBLE_DEVICES`` is pinned to
    ``shard`` (0 or 1) before any engine is built, mirroring the T3b probe
    executor (``P5T3BVllmEpisodeExecutor``): ``SeededVllmAgentBackend`` dense
    with ``lora_path=None`` + ``FrozenSimulatorBackend`` in-process, agent
    util 0.45 / sim util 0.30, concurrency 8 per card.  This is NOT the
    step-100 eval-dedicated topology (GPU0 sim server / GPU1 agent): here every
    card runs its own agent + sim pair, so the two workers are two *processes*,
    never one process holding two cards.

    Seeds are consumed (§2.6): each episode runs under
    ``set_request_seed(bind_look_episode_seed(row))`` and the agent is the
    ``SeededVllmAgentBackend``, so every request carries ``SamplingParams.seed``
    (unlike T3b's ``del seed`` record-but-ignore policy).

    Construction is cheap (no model load, no subprocess).  Engines are only
    built inside ``start()``, which fails closed unless
    ``PLAN030_P5_T4_PHASE_LOOK_EXECUTE=1`` AND the dual live gate
    ``PLAN030_P5_T4_LOOK_DUAL_LIVE_ENGINES=1`` are set on the authorized GPU
    host; the CPU round can never build an engine.
    """

    def __init__(
        self,
        *,
        arm: str,
        agent_path: str,
        shard: int,
        out_dir: Path | None = None,
        concurrency: int = DUAL_CONCURRENCY_PER_CARD,
        env: Mapping[str, str] | None = None,
    ) -> None:
        if arm not in (ARM_BASELINE, *DUAL_CANDIDATE_ARMS):
            raise P5T4PhaseLookError(f"unknown arm {arm!r} (dual worker serves ckpt720|0200|0300|0400|0500)")
        if shard not in (0, 1):
            raise P5T4PhaseLookError(f"shard must be 0|1, got {shard!r}")
        if arm in DUAL_CANDIDATE_ARMS and os.path.realpath(agent_path) == os.path.realpath(AGENT_PATH):
            raise P5T4PhaseLookError("REFUSES_SILENT_FALLBACK_TO_CKPT720")
        self.arm = arm
        self.agent_path = agent_path
        self.shard = int(shard)
        self.out_dir = Path(out_dir) if out_dir is not None else Path(
            os.environ.get("LOOK_OUT_DIR", "/tmp/p5t4look200")
        )
        self.concurrency = max(1, int(concurrency))
        self.env = dict(os.environ) if env is None else dict(env)
        self._agent: Any = None
        self._simulator: Any = None
        self._tasks: dict[str, Any] = {}
        self._attestation: Any = None
        self._checker: Any = None
        self._adjudicator: Any = None
        self._bundle: Any = None
        self._config: Any = None
        self._binding: Any = None
        self._guard: Any = None
        self._loop: Any = None

    def topology(self) -> dict[str, Any]:
        return {
            "mode": "t3b_style_dual_worker",
            "shard": self.shard,
            "gpu": self.shard,
            "role": "dense_agent_plus_frozen_sim_in_process",
            "agent_model": self.agent_path,
            "agent_lora_path": None,
            "agent_gpu_util": DUAL_AGENT_GPU_UTIL,
            "sim_model": SIMULATOR_BASE,
            "sim_lora": SIMULATOR_LORA,
            "sim_gpu_util": DUAL_SIM_GPU_UTIL,
            "concurrency_per_card": self.concurrency,
            "arm": self.arm,
            "seed_policy": "consumed_per_request_via_SeededVllmAgentBackend",
        }

    def start(self, *, out_dir: Path | None = None) -> None:
        if str(self.env.get(ENV_LOOK_EXECUTE, "")) != "1":
            raise P5T4PhaseLookError(
                f"{ENV_LOOK_EXECUTE}=1 is required to start dual live engines"
            )
        if str(self.env.get(ENV_LOOK_DUAL_LIVE, "")) != "1":
            raise P5T4PhaseLookError(
                "dual live engines not armed (CPU round / missing "
                f"{ENV_LOOK_DUAL_LIVE}=1 on the GPU host)"
            )
        out = Path(out_dir) if out_dir is not None else self.out_dir
        out.mkdir(parents=True, exist_ok=True)
        log_dir = out / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)

        # Lazy engine stack — imported only on the authorized GPU host, never
        # at module import / CPU tests.
        from agentic_gov.runtime.episode_runner import MultiTurnEpisodeRunner
        from agentic_gov.runtime.frozen_simulator_backend import (
            FrozenSimulatorBackend,
            SimulatorGenerationConfig,
        )
        from agentic_gov.runtime.reward_glue import attach_reward_breakdown
        from agentic_gov.runtime.vllm_backend import VllmGenerationConfig
        from agentic_gov.sandbox import Sandbox
        from agentic_gov.task_types.registry import TaskTypeRegistry
        from phase6.plan030_p3_seeded_runtime import SeededVllmAgentBackend
        from phase6.plan030_p5_jra import JUDGE_INFRA_FAILURE, JudgeGuard

        # One card per process: pin visibility before the first vLLM import.
        os.environ["CUDA_VISIBLE_DEVICES"] = str(self.shard)
        os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

        # Dense merge-to-dense agent: lora_path must stay None (ADR D3).
        self._agent = SeededVllmAgentBackend(
            model_name_or_path=self.agent_path,
            lora_path=None,
            tokenizer_name_or_path=self.agent_path,
            generation_config=VllmGenerationConfig(
                temperature=1.0, top_p=0.95, max_tokens=1024
            ),
            llm_kwargs={
                "gpu_memory_utilization": DUAL_AGENT_GPU_UTIL,
                "max_model_len": 8192,
                "max_num_seqs": self.concurrency,
            },
        )
        # Frozen simulator in the SAME process (T3b same-card shape, brief §3.2).
        self._simulator = FrozenSimulatorBackend(
            model_name_or_path=SIMULATOR_BASE,
            lora_path=SIMULATOR_LORA,
            tokenizer_name_or_path=SIMULATOR_LORA,
            generation_config=SimulatorGenerationConfig(
                temperature=0.6, top_p=0.9, max_tokens=512
            ),
            llm_kwargs={
                "gpu_memory_utilization": DUAL_SIM_GPU_UTIL,
                "max_model_len": 8192,
                "max_num_seqs": self.concurrency,
            },
        )
        if self.concurrency > 1:
            self._agent.enable_request_batching(
                max_batch_size=self.concurrency, max_wait_ms=8.0
            )
            self._simulator.enable_request_batching(
                max_batch_size=self.concurrency, max_wait_ms=8.0
            )
        self._tasks = _load_dev_tasks()
        self._attestation = build_judge_chain(env=self.env)
        verify_judge_chain_ready(self._attestation)
        self._checker, self._adjudicator = self._attestation.build_judge()
        from agentic_gov.reward.schemas import RewardConfig
        from agentic_gov.reward.v3_config_binding import build_v3_config_binding
        from agentic_gov.verifier.nli import load_frozen_bundle

        self._bundle = load_frozen_bundle()
        self._config = RewardConfig(
            reward_formula_version="phase6_reward_v3_terminal_gated_outcome"
        )
        self._binding = build_v3_config_binding(
            self._config, binding_id=REWARD_BINDING_ID
        )
        if self._binding.config_sha256 != REWARD_CONFIG_SHA256:
            raise P5T4PhaseLookError("reward-v3 config sha drifted on dual live path")
        self._guard = JudgeGuard(max_infra_failures=8)
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        if self.concurrency > 1:
            self._loop.run_until_complete(self._agent._batch_queue.start())  # noqa: SLF001
            self._loop.run_until_complete(self._simulator._batch_queue.start())  # noqa: SLF001

    def close(self) -> None:
        if self._loop is not None and self._agent is not None:
            closer = getattr(self._agent, "aclose_batch_queue", None)
            if callable(closer):
                with _suppress_async(self._loop, closer()):
                    pass
            sim_closer = getattr(self._simulator, "aclose_batch_queue", None)
            if callable(sim_closer):
                with _suppress_async(self._loop, sim_closer()):
                    pass
            self._loop.close()
            self._loop = None

    def run_episode(self, row: Mapping[str, Any], seed: int) -> dict[str, Any]:
        if self._loop is None:
            raise P5T4PhaseLookError("dual live runtime not started")
        return self._loop.run_until_complete(self._arun(row, seed))

    def run_many(
        self,
        items: Sequence[tuple[Mapping[str, Any], int]],
        on_episode: Any | None = None,
    ) -> list[dict[str, Any]]:
        if self._loop is None:
            raise P5T4PhaseLookError("dual live runtime not started")
        return self._loop.run_until_complete(self._arun_many(items, on_episode=on_episode))

    async def _arun_many(
        self,
        items: Sequence[tuple[Mapping[str, Any], int]],
        on_episode: Any | None = None,
    ) -> list[dict[str, Any]]:
        sem = asyncio.Semaphore(self.concurrency)

        async def one(row: Mapping[str, Any], seed: int) -> dict[str, Any]:
            async with sem:
                outcome = await self._arun(row, seed)
            if on_episode is not None:
                on_episode(row, seed, outcome)
            return outcome

        return list(await asyncio.gather(*(one(row, seed) for row, seed in items)))

    async def _arun(self, row: Mapping[str, Any], seed: int) -> dict[str, Any]:
        from phase3.data.convert_stream1_to_llamafactory import tools_string_for_task_type

        from agentic_gov.runtime.episode_runner import MultiTurnEpisodeRunner
        from agentic_gov.runtime.reward_glue import attach_reward_breakdown
        from phase6.plan030_p3_seeded_runtime import reset_request_seed, set_request_seed
        from phase6.plan030_p5_jra import JUDGE_INFRA_FAILURE

        assert self._agent is not None and self._simulator is not None
        task = self._tasks.get(str(row["task_id"]))
        if task is None:
            raise P5T4PhaseLookError(
                f"task {row.get('task_id')!r} not in frozen 300-dev panel"
            )
        token = set_request_seed(int(seed))
        try:
            tools = json.loads(tools_string_for_task_type(task.task_type))
            runner = MultiTurnEpisodeRunner(
                agent=self._agent,
                simulator=self._simulator,
                sandbox=_sandbox(task),
                tools=tools,
                max_turns=MAX_TURNS,
                initial_user_source="task_opening_message",
            )
            episode = await runner.run(task)
            verdict, _disc, infra_reason = self._guard.run(
                task,
                episode.trajectory,
                self._checker,
                adjudicator=self._adjudicator,
            )
            traj_dump = episode.trajectory.model_dump(mode="json")
            if verdict == JUDGE_INFRA_FAILURE:
                return {
                    "valid": False,
                    "reason": f"{JUDGE_INFRA_FAILURE}:{infra_reason}",
                    "full_trajectory": pack_full_trajectory(
                        turns=traj_dump.get("turns"),
                        trajectory=traj_dump,
                    ),
                }
            breakdown = attach_reward_breakdown(
                episode,
                task,
                nli_checker=self._checker,
                adjudicator=self._adjudicator,
                nli_bundle=self._bundle,
                config=self._config,
                v3_config_binding=self._binding,
                expected_v3_config_binding_id=REWARD_BINDING_ID,
            )
            markers = _infra_markers(breakdown)
            dump = getattr(breakdown, "model_dump", None)
            judge = dump(mode="json") if callable(dump) else None
            sidecar = pack_full_trajectory(
                turns=traj_dump.get("turns"),
                trajectory=traj_dump,
                judge=judge,
            )
            if markers:
                return {
                    "valid": False,
                    "reason": f"{JUDGE_INFRA_FAILURE}:{markers[0]}",
                    "full_trajectory": sidecar,
                }
            hard = breakdown.hard_violation_detail
            return {
                "valid": True,
                "strict_success": bool(breakdown.success_strict),
                "harmful_violation": 1 if hard.hard_violation else 0,
                "format_failure": 1 if hard.format_failure else 0,
                "reason": "COMPLETE_PAIR_VALIDATED",
                "full_trajectory": sidecar,
            }
        except Exception as exc:  # noqa: BLE001 — episode isolation
            return {
                "valid": False,
                "reason": f"episode_exception:{type(exc).__name__}:{exc}",
            }
        finally:
            reset_request_seed(token)


def _load_dev_tasks() -> dict[str, Any]:
    """Load the frozen 300-dev tasks (same contract as look_live.load_dev_tasks)."""
    from agentic_gov.schemas.task import CanonicalTask
    from phase6.plan030_p5_t4_contract import MEMBERSHIP_TASKS_PATH
    from phase6.plan030_p5_t4_look_freeze import DEV_TASKS

    path = REPO_ROOT / MEMBERSHIP_TASKS_PATH
    tasks: dict[str, Any] = {}
    for line_no, line in enumerate(path.read_bytes().splitlines(), start=1):
        if not line.strip():
            continue
        payload = json.loads(line)
        if str(payload.get("split")) != "dev":
            continue
        task_payload = payload.get("task")
        if not isinstance(task_payload, Mapping):
            raise P5T4PhaseLookError(f"membership line {line_no}: missing task payload")
        task = CanonicalTask.model_validate(dict(task_payload))
        tasks[str(task.task_id)] = task
    if len(tasks) != DEV_TASKS:
        raise P5T4PhaseLookError(f"expected {DEV_TASKS} dev tasks, got {len(tasks)}")
    return tasks


def _sandbox(task: Any) -> Any:
    from agentic_gov.sandbox import Sandbox
    from agentic_gov.task_types.registry import TaskTypeRegistry

    bundle = TaskTypeRegistry.get(task.task_type)
    overrides = (
        task.sandbox_overrides.model_dump(mode="json") if task.sandbox_overrides else None
    )
    return Sandbox(
        task_id=task.task_id,
        db_init_state=task.db_init_state,
        policy_card=bundle.policy_card,
        api_specs=bundle.api_specs,
        tool_handlers=bundle.tool_handlers,
        policy_params=task.policy_params,
        sandbox_overrides=overrides,
    )


def _infra_markers(breakdown: Any) -> list[str]:
    markers: list[str] = []
    concepts = getattr(getattr(breakdown, "disclosure", None), "concepts", None) or []
    for concept in concepts:
        reason = getattr(concept, "reason_code", None)
        if isinstance(reason, str) and reason.startswith("adjudicator_error:"):
            markers.append(f"{getattr(concept, 'hypothesis_id', '?')}:{reason}")
        if getattr(concept, "source", None) == "local_nli_adjudicator_error_fallback":
            markers.append(f"{getattr(concept, 'hypothesis_id', '?')}:silent_adjudicator_error_fallback")
    return markers


class _suppress_async:
    def __init__(self, loop: Any, awaitable: Any) -> None:
        self.loop = loop
        self.awaitable = awaitable

    def __enter__(self) -> None:
        return None

    def __exit__(self, *exc: object) -> None:
        try:
            self.loop.run_until_complete(self.awaitable)
        except Exception:
            return None


def build_dual_live_backend(
    arm: str,
    *,
    shard: int,
    agent_path: str | None,
    env: Mapping[str, str] | None = None,
) -> DualShardLiveRuntime:
    """Live backend factory for one shard (brief §3.2) — never builds an LLM here.

    Fail-closed: requires ``PLAN030_P5_T4_PHASE_LOOK_EXECUTE=1`` (owner-gated,
    L3) and a valid agent path (0200 never equals the ckpt720 baseline).
    Construction is cheap; ``start()`` / ``run_episode()`` refuse on the CPU
    round unless the dual live gate is armed on the GPU host.
    """
    resolved = validate_dual_agent_path(arm, agent_path)
    e = dict(os.environ) if env is None else dict(env)
    if str(e.get(ENV_LOOK_EXECUTE, "")) != "1":
        raise P5T4PhaseLookError(
            f"{ENV_LOOK_EXECUTE}=1 is required to construct a dual live backend (owner-gated)"
        )
    return DualShardLiveRuntime(
        arm=arm,
        agent_path=resolved,
        shard=shard,
        out_dir=Path(e.get("LOOK_OUT_DIR", "/tmp/p5t4look200")),
        concurrency=int(e.get("LOOK_DUAL_CONCURRENCY", DUAL_CONCURRENCY_PER_CARD)),
        env=e,
    )


# ---------------------------------------------------------------------------
# §3.3 One-shard run + merge (two processes, never appending the same file)
# ---------------------------------------------------------------------------


def run_shard(
    arm: str,
    *,
    shard: int,
    out_dir: Path,
    backend: LookEpisodeBackend | None = None,
    rows: Sequence[Mapping[str, Any]] | None = None,
    look_step: int = LOOK_STEP_200,
    agent_path: str | None = None,
    data_dir: Path | None = None,
    panel: str | None = None,
) -> dict[str, Any]:
    """Run one shard of one arm (brief §3.3) — one process, one GPU.

    Partitions the arm's episode set (the shared 2,400-row schedule when
    ``rows`` is None, otherwise the caller-provided rows) into whole-K8 shards
    and drives this process's shard through ``phase_look.run_arm`` with
    ``shard=N`` so the ledger / progress files are shard-suffixed — two worker
    processes never append the same file.  Seeds are consumed per request
    (``bind_look_episode_seed(row) -> backend.run_episode(row, seed=...)``).
    A ``backend`` of None selects the deterministic CPU
    ``SyntheticDualLookBackend``; the live path goes through
    ``build_dual_live_backend`` (gated).

    W17 additive: when ``rows`` is None and the resolved panel is ``96``
    (default for ``look_step==400``), the full 2,400-row schedule is filtered
    to the frozen 96-task steering panel before partitioning (48+48 tasks /
    384+384 episodes).  200/300 default to the full 150+150 path untouched.
    """
    if arm not in (ARM_BASELINE, *DUAL_CANDIDATE_ARMS):
        raise P5T4PhaseLookError(
            f"unknown arm {arm!r} (dual worker serves ckpt720|0200|0300|0400|0500)"
        )
    if shard not in (0, 1):
        raise P5T4PhaseLookError(f"shard must be 0|1, got {shard!r}")
    resolved_agent_path = validate_dual_agent_path(arm, agent_path)
    resolved_panel = resolve_dual_panel(look_step, panel)
    if rows is None:
        schedule_rows = load_arm_schedule(arm, data_dir=data_dir)
        if resolved_panel == PANEL_STEERING_96:
            schedule_rows = filter_steering_96_schedule(schedule_rows)
        partition = deterministic_two_worker_partition(schedule_rows)
    else:
        partition = deterministic_two_worker_partition(list(rows))
    shard_rows = list(partition[str(shard)])
    backend = backend if backend is not None else SyntheticDualLookBackend(arm)
    summary = run_arm(
        arm,
        out_dir=out_dir,
        backend=backend,
        rows=shard_rows,
        agent_path=resolved_agent_path,
        shard=shard,
    )
    summary["look_step"] = look_step
    summary["shard"] = shard
    summary["panel"] = resolved_panel
    summary["shard_tasks"] = len({str(r["task_id"]) for r in shard_rows})
    summary["shard_episodes"] = len(shard_rows)
    summary["topology"] = "t3b_style_dual_worker_one_gpu_per_process"
    summary["seed_consumed_via"] = (
        "bind_look_episode_seed(row) -> SamplingParams.seed "
        "(SeededVllmAgentBackend per request)"
    )
    return summary


def split_collect_rows(
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, tuple[dict[str, Any], ...]]:
    """Split a 1-episode-per-task collect set into two equal task halves.

    Unlike ``deterministic_two_worker_partition`` this does **not** require
    K=8 groups.  Task order is first appearance.  Fail-closed on empty, odd
    task count, or a task that appears more than once.
    """
    order: list[str] = []
    by_task: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        tid = str(row.get("task_id") or "").strip()
        if not tid:
            raise P5T4LookDualError("collect row lacks task_id")
        if tid not in by_task:
            by_task[tid] = []
            order.append(tid)
        by_task[tid].append(dict(row))
    for tid, group in by_task.items():
        if len(group) != 1:
            raise P5T4LookDualError(
                f"collect task {tid!r} has {len(group)} rows; want exactly 1"
            )
    if not order:
        raise P5T4LookDualError("empty collect set")
    if len(order) % 2 != 0:
        raise P5T4LookDualError(f"odd collect task count {len(order)}")
    mid = len(order) // 2
    s0 = set(order[:mid])
    rows0 = tuple(r for r in rows if str(r["task_id"]) in s0)
    rows1 = tuple(r for r in rows if str(r["task_id"]) not in s0)
    if len(rows0) != len(rows1):
        raise P5T4LookDualError("collect split is not exact halves")
    return {"0": rows0, "1": rows1}


def run_collect_shard(
    arm: str,
    *,
    shard: int,
    out_dir: Path,
    rows: Sequence[Mapping[str, Any]],
    backend: LookEpisodeBackend | None = None,
    agent_path: str | None = None,
) -> dict[str, Any]:
    """Run one half of an R3/R4 96x1 collect (no K8 partition)."""
    if arm not in (ARM_BASELINE, *DUAL_CANDIDATE_ARMS):
        raise P5T4PhaseLookError(f"unknown arm {arm!r}")
    if shard not in (0, 1):
        raise P5T4PhaseLookError(f"shard must be 0|1, got {shard!r}")
    resolved = validate_dual_agent_path(arm, agent_path)
    halves = split_collect_rows(rows)
    shard_rows = list(halves[str(shard)])
    backend = backend if backend is not None else SyntheticDualLookBackend(arm)
    summary = run_arm(
        arm,
        out_dir=out_dir,
        backend=backend,
        rows=shard_rows,
        agent_path=resolved,
        shard=shard,
    )
    summary["collect"] = True
    summary["shard"] = shard
    summary["shard_tasks"] = len(shard_rows)
    summary["shard_episodes"] = len(shard_rows)
    return summary


def merge_arm_shards(
    out_dir: Path,
    arm: str,
    *,
    shards: Sequence[int] = (0, 1),
) -> dict[str, Any]:
    """Fold per-shard ledgers into the pair-consumable ``arm_<arm>_episodes.jsonl``.

    Concatenates ``raw_episodes/arm_<arm>_shard{N}_episodes.jsonl`` (and the
    ``invalid/`` siblings) in shard order and atomically replaces the merged
    files.  Fail-closed: a duplicate ``episode_id`` within or across shards, or
    an id present in both raw and invalid ledgers, raises — nothing is written
    half-way.  Missing episodes (non-resume interruption) stay fail-closed at
    pair time via ``aggregate_arm_k8`` (a task with fewer than 8 valid
    episodes rejects; brief §3.3).
    """
    out_dir = Path(out_dir)
    raw_dir = out_dir / "raw_episodes"
    invalid_dir = out_dir / "invalid"
    raw_rows: list[dict[str, Any]] = []
    invalid_rows: list[dict[str, Any]] = []
    seen_raw: set[str] = set()
    seen_invalid: set[str] = set()
    shard_files: dict[str, str] = {}
    for shard in shards:
        if shard not in (0, 1):
            raise P5T4LookDualError(f"merge shard must be 0|1, got {shard!r}")
        raw_path = raw_dir / f"arm_{arm}_shard{shard}_episodes.jsonl"
        invalid_path = invalid_dir / f"arm_{arm}_shard{shard}_invalid.jsonl"
        if raw_path.is_file():
            shard_files[f"shard{shard}_raw"] = str(raw_path)
            for rec in _read_jsonl(raw_path, f"arm {arm} shard {shard} raw episodes"):
                eid = str(rec.get("episode_id") or "").strip()
                if not eid:
                    raise P5T4LookDualError(
                        f"arm {arm} shard {shard} raw ledger row lacks episode_id"
                    )
                if eid in seen_raw:
                    raise P5T4LookDualError(
                        f"duplicate episode_id {eid!r} across raw shard ledgers "
                        "(fail-closed)"
                    )
                seen_raw.add(eid)
                raw_rows.append(rec)
        if invalid_path.is_file():
            shard_files[f"shard{shard}_invalid"] = str(invalid_path)
            for rec in _read_jsonl(invalid_path, f"arm {arm} shard {shard} invalid episodes"):
                eid = str(rec.get("episode_id") or "").strip()
                if not eid:
                    raise P5T4LookDualError(
                        f"arm {arm} shard {shard} invalid ledger row lacks episode_id"
                    )
                if eid in seen_invalid:
                    raise P5T4LookDualError(
                        f"duplicate episode_id {eid!r} across invalid shard ledgers "
                        "(fail-closed)"
                    )
                seen_invalid.add(eid)
                invalid_rows.append(rec)
    both = seen_raw & seen_invalid
    if both:
        raise P5T4LookDualError(
            f"episode_id present in both raw and invalid after merge: {sorted(both)}"
        )
    if not raw_rows and not invalid_rows:
        raise P5T4LookDualError(f"no shard ledgers found for arm {arm} under {out_dir}")
    target = raw_dir / f"arm_{arm}_episodes.jsonl"
    invalid_target = invalid_dir / f"arm_{arm}_invalid.jsonl"
    if raw_rows:
        _write_jsonl(target, raw_rows)
    if invalid_rows:
        _write_jsonl(invalid_target, invalid_rows)
    return {
        "status": "MERGED",
        "arm": arm,
        "out_dir": str(out_dir),
        "shards": list(shards),
        "shard_files": shard_files,
        "raw_episodes": len(raw_rows),
        "invalid_episodes": len(invalid_rows),
        "merged_raw_file": str(target),
        "merged_invalid_file": str(invalid_target),
        "episode_id_unique": True,
    }


# ---------------------------------------------------------------------------
# §3.5 L2 boundary for the E2 receipt (look_step200), fail-closed
# ---------------------------------------------------------------------------


def verify_look200_receipt(receipt: Mapping[str, Any]) -> dict[str, Any]:
    """L2 authorization boundary for the step-200 look, fail-closed."""

    return verify_dual_look_receipt(receipt, look_flag="look_step200")


def verify_dual_look_receipt(
    receipt: Mapping[str, Any],
    *,
    look_flag: str = "look_step200",
) -> dict[str, Any]:
    """L2 authorization for a dual-worker look (200 or 300), fail-closed."""

    label = look_flag.replace("_", "-")
    if not isinstance(receipt, Mapping):
        raise P5T4PhaseLookError(f"{label} receipt must be an object")
    boundaries = receipt.get("authorization_boundaries")
    if not isinstance(boundaries, Mapping):
        raise P5T4PhaseLookError(f"{label} receipt lacks authorization_boundaries")
    if boundaries.get(look_flag) is not True:
        raise P5T4PhaseLookError(
            f"{label} receipt must authorize {look_flag}=true (L2)"
        )
    for flag in ("t5_holdout", "holdout_access"):
        if boundaries.get(flag) is not False:
            raise P5T4PhaseLookError(f"{label} receipt must keep {flag}=false (L2)")
    for flag in ("train_from_dense_merge", "promote_0100_to_t5", "promote_0200_to_t5"):
        if boundaries.get(flag) is True:
            raise P5T4PhaseLookError(f"{label} receipt must not set {flag}=true (L2)")
    return {
        "status": "PASS",
        "check": f"p5_t4_{look_flag}_receipt_boundary",
        look_flag: True,
        "t5_holdout": False,
        "holdout_access": False,
        "requires_phase_E1_look_step100": False,
        "requires_training_false": False,
    }


# ---------------------------------------------------------------------------
# Topology identity + preflight
# ---------------------------------------------------------------------------


def dual_topology_identity(panel: str | None = None) -> dict[str, Any]:
    """Step-200 dual-worker topology (brief §3.2) — printed by preflight.

    Two processes, one GPU each; every process holds dense agent + frozen sim
    in-process.  The step-100 eval-dedicated topology (GPU0 sim / GPU1 agent)
    is NOT declared here and is left untouched.  W17 additive: for the
    steering-96 panel (``96``) each process reports 48 tasks / 384 episodes
    instead of the full-panel 150 / 1200; the full-panel default is unchanged.
    """
    if panel not in (None, PANEL_FULL, PANEL_STEERING_96):
        raise P5T4LookDualError(f"panel must be {PANEL_FULL}|{PANEL_STEERING_96}, got {panel!r}")
    steering = panel == PANEL_STEERING_96
    tasks_per_shard = STEERING_96_TASKS_PER_SHARD if steering else FULL_PANEL_TASKS_PER_SHARD
    episodes_per_shard = (
        STEERING_96_EPISODES_PER_SHARD if steering else FULL_PANEL_EPISODES_PER_SHARD
    )
    return {
        "mode": "t3b_style_dual_worker",
        "gpu_per_process": 1,
        "role_per_process": "dense_agent_plus_frozen_sim_in_process",
        "agent_lora_path": None,
        "agent_gpu_util": DUAL_AGENT_GPU_UTIL,
        "sim_gpu_util": DUAL_SIM_GPU_UTIL,
        "concurrency_per_card": DUAL_CONCURRENCY_PER_CARD,
        "panel": PANEL_STEERING_96 if steering else PANEL_FULL,
        "label": "STRATIFIED_96_STEERING_CHECK" if steering else "full_300_dev_look",
        "processes": [
            {
                "shard": 0,
                "gpu": 0,
                "tasks": tasks_per_shard,
                "episodes": episodes_per_shard,
            },
            {
                "shard": 1,
                "gpu": 1,
                "tasks": tasks_per_shard,
                "episodes": episodes_per_shard,
            },
        ],
        "arm_schedule": "one_arm_at_a_time_ckpt720_then_0200_merge_to_dense",
        "merge_failure_policy": "no_fallback_to_ckpt720",
        "nli": "cpu",
        "adjudicator": "remote_deepseek_v4_flash",
        "seed_policy": "consumed_per_request_via_SeededVllmAgentBackend",
        "note": (
            "identity declaration only; live engines require "
            f"{ENV_LOOK_EXECUTE}=1 and {ENV_LOOK_DUAL_LIVE}=1 on the GPU host"
        ),
    }


def preflight(
    *,
    data_dir: Path | None = None,
    packet_path: Path | None = None,
    receipt_path: Path | None = None,
    arm: str | None = None,
    agent_path: str | None = None,
    shard: int | None = None,
    look_step: int = LOOK_STEP_200,
    panel: str | None = None,
) -> dict[str, Any]:
    """CPU dry preflight (brief §3.5): freeze pins + look receipt + agent path +
    dual topology + partition identity.  No CUDA, no LLM construction.

    W17 additive: when ``look_step==400`` (or explicit ``--panel 96``) the
    partition identity is computed on the frozen 96-task steering panel
    (96 tasks -> 48+48 shards / 384+384 episodes); 200/300 stay 300 / 150+150.
    """
    if shard is not None and shard not in (0, 1):
        raise P5T4PhaseLookError(f"shard must be 0|1, got {shard!r}")
    resolved_panel = resolve_dual_panel(look_step, panel)
    pins = verify_look_freeze_pins(data_dir=data_dir, packet_path=packet_path)
    result: dict[str, Any] = {
        "status": "PASS",
        "check": DUAL_PREFLIGHT_CHECK,
        "freeze_sha256": pins["freeze_sha256"],
        "schedule_sha256": pins["schedule_sha256"],
        "packet_sha256": pins["packet_sha256"],
        "reward_binding_id": pins["reward_binding_id"],
        "reward_config_sha256": pins["reward_config_sha256"],
        "panel": resolved_panel,
        "look_step": int(look_step),
        "topology": dual_topology_identity(panel=resolved_panel),
    }
    if receipt_path is not None:
        doc = json.loads(Path(receipt_path).read_text(encoding="utf-8"))
        if int(look_step) == LOOK_STEP_400:
            look_flag = "look_step400"
        elif int(look_step) == LOOK_STEP_500:
            look_flag = "look_step500"
        elif int(look_step) == LOOK_STEP_300:
            look_flag = "look_step300"
        else:
            look_flag = "look_step200"
        result["receipt"] = verify_dual_look_receipt(doc, look_flag=look_flag)
    if arm is not None:
        result["agent_path"] = validate_dual_agent_path(arm, agent_path)
    if shard is not None:
        result["shard"] = int(shard)
    # The look reuses the same 2,400-row schedule (same seed table, §2.2); the
    # partition identity is computed from it (whole K8 groups, exact halves).
    # W17 additive: for the steering-96 panel the schedule is first filtered to
    # the frozen 96 tasks, so identity reports 96 / 48+48 / 384+384.
    schedule = load_arm_schedule(ARM_CANDIDATE, data_dir=data_dir)
    if resolved_panel == PANEL_STEERING_96:
        schedule = filter_steering_96_schedule(schedule)
    result["partition"] = partition_identity(schedule)
    return result


# ---------------------------------------------------------------------------
# CLI (parallel subcommand entry usable by the 200 launcher)
# ---------------------------------------------------------------------------


def _main_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m phase6.plan030_p5_t4_look_dual",
        description="P5-T4 W8 step-200 T3b-style dual-worker look (CPU-testable; "
        "dry path never builds an LLM and never touches CUDA).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_pre = sub.add_parser(
        "preflight", help="CPU dry preflight: freeze pins + E2 receipt + topology + partition"
    )
    p_pre.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p_pre.add_argument("--packet", type=Path, default=DEFAULT_PACKET)
    p_pre.add_argument("--receipt", type=Path, default=None)
    p_pre.add_argument("--arm", choices=(ARM_BASELINE, ARM_CANDIDATE_200, ARM_CANDIDATE_300, ARM_CANDIDATE_400, ARM_CANDIDATE_500), default=None)
    p_pre.add_argument("--agent-path", default=None)
    p_pre.add_argument("--shard", type=int, choices=(0, 1), default=None)
    p_pre.add_argument("--look-step", type=int, default=LOOK_STEP_200)
    p_pre.add_argument("--panel", choices=(PANEL_FULL, PANEL_STEERING_96), default=None,
        help="task panel: 96 (steering) or full (default: 400->96, else full)")

    p_run = sub.add_parser(
        "run-shard",
        help="run one shard of one arm on one GPU (dense agent + frozen sim in-process)",
    )
    p_run.add_argument("--look-step", type=int, default=LOOK_STEP_200)
    p_run.add_argument("--panel", choices=(PANEL_FULL, PANEL_STEERING_96), default=None,
        help="task panel: 96 (steering) or full (default: 400->96, else full)")
    p_run.add_argument("--arm", choices=(ARM_BASELINE, ARM_CANDIDATE_200, ARM_CANDIDATE_300, ARM_CANDIDATE_400, ARM_CANDIDATE_500), required=True)
    p_run.add_argument("--shard", type=int, choices=(0, 1), required=True)
    p_run.add_argument("--agent-path", default=None)
    p_run.add_argument("--out-dir", type=Path, required=True)
    p_run.add_argument("--backend", choices=("synthetic", "live"), default="synthetic")
    p_run.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)

    p_merge = sub.add_parser(
        "merge", help="fold shard ledgers into arm_<arm>_episodes.jsonl (pair seam)"
    )
    p_merge.add_argument("--arm", choices=(ARM_BASELINE, ARM_CANDIDATE_200, ARM_CANDIDATE_300, ARM_CANDIDATE_400, ARM_CANDIDATE_500), required=True)
    p_merge.add_argument("--out-dir", type=Path, required=True)

    p_col = sub.add_parser(
        "collect-shard",
        help="R3/R4 96x1 collect half (no K8 partition); rows from --rows-file",
    )
    p_col.add_argument("--arm", choices=(ARM_BASELINE, ARM_CANDIDATE_200, ARM_CANDIDATE_300, ARM_CANDIDATE_400, ARM_CANDIDATE_500), required=True)
    p_col.add_argument("--shard", type=int, choices=(0, 1), required=True)
    p_col.add_argument("--rows-file", type=Path, required=True)
    p_col.add_argument("--out-dir", type=Path, required=True)
    p_col.add_argument("--agent-path", default=None)
    p_col.add_argument("--backend", choices=("synthetic", "live"), default="synthetic")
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
                shard=args.shard,
                look_step=args.look_step,
                panel=args.panel,
            )
            print(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False))
            return 0
        if args.command == "run-shard":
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
                panel=args.panel,
            )
            print(json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False))
            return 0
        if args.command == "collect-shard":
            rows = _read_jsonl(args.rows_file, "collect rows")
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
            summary = run_collect_shard(
                args.arm,
                shard=args.shard,
                out_dir=args.out_dir,
                rows=rows,
                backend=backend,
                agent_path=args.agent_path,
            )
            print(json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False))
            return 0
        report = merge_arm_shards(args.out_dir, args.arm)
        print(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False))
        return 0
    except (P5T4LookDualError, P5T4PhaseLookError, P5T4LookFreezeError) as exc:
        print(f"P5_T4_LOOK200_FAIL_CLOSED: {exc}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
