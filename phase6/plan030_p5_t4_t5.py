"""P5-T4 T5: final-holdout eval executor (1,000 holdout x K8 x 2 arms = 16,000 eps).

T5 is the sole formal scientific conclusion of Plan 030 Stage P5: the frozen
``plan030_p5_verdict`` G1-G10 machinery consumes ONE report JSON; this module
runs the paired eval that produces exactly that report.

Owner decision 2026-08-18 (``phase6/handoff/
p5_t4_decision_hv_gate_episode_and_skip_full300_20260818.md``): the dev-HV
gate moves to episode level and the 0500 full-300 confirm look is skipped —
T5 is executed directly (no dev selector preamble).  Arm A = pre-RL SFT
ckpt720 FRESH; arm B = ART 0500 merge-to-dense FRESH (eval derivative only,
never a training weight; the 400/500 look ckpt720 baseline is NEVER reused).

Design (brief §4, all CPU-testable):

- holdout loading: ``load_t5_holdout_rows`` reads the frozen membership
  ``phase6/data/plan030_p5_t3b_members_v1/tasks.jsonl``, keeps the 1,000
  ``split=="holdout"`` rows and fails closed on count / family-unique
  (n_families == n_tasks, DEFF ~ 1, verdict G10).  ``may_enter_gradient`` is
  NOT required.  ``load_t5_holdout_tasks`` additionally builds
  ``CanonicalTask`` objects on the live path only (agentic_gov).
- seed hygiene: for every ``(task_id, rollout_index 0..7)`` the seed material
  is the UTF-8 ``\\n`` join of ``p5-t4-t5-holdout-final``,
  ``<membership_tasks_sha256>``, ``<task_id>``, ``<rollout_index>`` and
  ``attempt=0`` (no trailing newline); ``episode_seed_sha256 = sha256`` and
  ``seed_int`` is the int31 mapping pinned by
  ``phase6.plan030_p3_seeded_runtime.seed_int_from_episode_seed_sha256``
  (first 16 hex digits -> int mod 2**31 - 1, via the look freeze's identical
  formula).  The material excludes arm names, so both arms bind the SAME seed
  for every (task, index) — paired-seed hygiene, sized at zero variance
  benefit.  The seed space is independent of the dev look (distinct header,
  membership-row derivation, no look schedule rows).
- execution: reuses the look live engine / closed loop
  (``phase6.plan030_p5_t4_phase_look.run_arm`` +
  ``phase6.plan030_p5_t4_look_live.LiveLookRuntime``): agent backend + frozen
  sim + JRA judge chain + full-trajectory persist fail-closed (a valid
  episode without its sidecar is rejected; invalid episodes go to the
  same-seed retry bucket and are never scored 0; valid unfavorable outcomes
  are never re-sampled).  Arms run SERIALLY, arm A then arm B, each on the
  two-GPU split-card topology (sim process @ sim_gpu, agent dense vLLM @
  agent_gpu).  ``LiveLookRuntime`` receives the holdout tasks via its
  additive ``tasks`` override and the per-layout agent GPU id via
  ``agent_gpu_id`` (both additive, look semantics unchanged when omitted).
- cross-GPU counterbalance: a fixed arm<->GPU map would alias device with
  arm.  ``gpu_assignment_for_task`` rotates the layout per task_index (even
  -> agent@GPU1/sim@GPU0, odd -> agent@GPU0/sim@GPU1, an equivalent of the
  half-half swap), so each arm spends half its episodes in each layout and
  device differences do not alias into the paired delta.
- aggregation/report: ``build_t5_report`` emits the frozen
  ``plan030_p5_verdict`` input schema (1,000 task rows, episode-level
  ``arm_b_hv_count`` / ``arm_b_episode_count``, ``judge_audit_clean`` as an
  orchestrator injection point defaulting False, canonical
  ``excluded_trigger_ids``, ``arm_c: null``) and validates it through
  ``plan030_p5_verdict.parse_report`` before returning.

Scope declaration: this module is CPU-only.  It never imports vLLM, never
instantiates an LLM, never touches a GPU, never calls a provider, never reads
the gradient path, never writes ``r3_r4_jra_clean=true`` and never
authorizes execution (``PLAN030_P5_T4_T5_EXECUTE=1`` + a signed owner
receipt with ``execution_authorized=true`` are required on the GPU host).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from phase6 import plan030_p5_contract as contract
from phase6 import plan030_p5_verdict as verdict_mod
from phase6.plan030_p5_t4_contract import (
    AGENT_PATH,
    MEMBERSHIP_TASKS_PATH,
    MEMBERSHIP_TASKS_SHA256,
    REPO_ROOT,
)
from phase6.plan030_p5_t4_look_freeze import (
    aggregate_arm_k8,
    seed_int_from_episode_seed_sha256,
)
from phase6.plan030_p5_t4_phase_look import (
    P5T4PhaseLookError,
    load_arm_episodes,
    pack_full_trajectory,
    run_arm,
)

# ---------------------------------------------------------------------------
# Frozen identity / shape pins (brief §2, verified upstream — copy verbatim)
# ---------------------------------------------------------------------------

# Independent seed-material header: T5 is a pre-registered, standalone look;
# the dev look header "p5-t4-e1-step100-devlook" is deliberately NOT reused
# (distinct seed space; see §4.1.b).
T5_SEED_MATERIAL_HEADER = "p5-t4-t5-holdout-final"

HOLDOUT_TOTAL = contract.HOLDOUT_TOTAL  # 1000
K_EPISODES = contract.K_EPISODES  # 8
T5_EPISODES = contract.T5_EPISODES  # 16000 arm-episodes
EPISODES_PER_ARM = HOLDOUT_TOTAL * K_EPISODES  # 8000

ARM_A = "arm_a"
ARM_B = "arm_b"
ARM_A_LABEL = "ckpt720_fresh"
ARM_B_LABEL = "0500_merge_to_dense_fresh"

# Arm A = pre-RL SFT ckpt720 (FRESH rerun; the 400/500 look ckpt720 baseline
# is never reused — fresh_both_arms semantics).
ARM_A_AGENT_PATH = AGENT_PATH
BASE_CKPT720_TREE_SHA256 = (
    "259e038adfd4cf0044e0285813421f84e0589370fe2c3ee7e435daf5cb09da14"
)
# Arm B = ART 0500 merge-to-dense (eval derivative only, never a training
# weight); tree shas measured after E5 (signed STEERING96 receipt).
ARM_B_AGENT_PATH = (
    "/root/autodl-tmp/checkpoints/agent_p5t4e1_merged/"
    "2e3d16996f38-20260812T161331Z_ckpt0500_merged_dense"
)
DENSE_0500_TREE_SHA256 = (
    "3806cffcf2cf36d09a36572814a3e6bae8ef7b782a35be12eaabb56d00f3a96e"
)
ADAPTER_0500_TREE_SHA256 = (
    "30f331bbb1b79a76ee02b6637aa756ad39044f3b6f65103085fe95821bef2494"
)
# 0500 lineage receipt (atomic; measured at E5 preflight).  The handoff
# records it host-side as ``…/preflight/e5/0500_lineage.json`` (exact prefix
# measured on the host at launch; adapter ``30f331bb…`` / dense
# ``3806cffc…`` / base ``259e038a…``, ``atomic_hash_bound=true`` per
# look_serve verify).  Nothing in this module opens the file; it is a
# recorded identity pin only.
ARM_B_LINEAGE_NOTE = (
    "0500 lineage host …/preflight/e5/0500_lineage.json (atomic_hash_bound=true; "
    "adapter 30f331bbb1b79a76ee02b6637aa756ad39044f3b6f65103085fe95821bef2494 / "
    "dense 3806cffcf2cf36d09a36572814a3e6bae8ef7b782a35be12eaabb56d00f3a96e / "
    "base 259e038adfd4cf0044e0285813421f84e0589370fe2c3ee7e435daf5cb09da14); "
    "exact prefix measured on the host at launch (E5 handoff 2026-08-18)"
)

# Membership Finish rows carry no trigger concept; the verdict schema still
# requires a non-empty trigger per row (parse_report).  Escalate/FWR rows use
# their membership trigger; Finish rows use this deterministic placeholder
# (G7 trigger-collapse is descriptive-only for it, never a positive claim).
FINISH_TRIGGER_PLACEHOLDER_PREFIX = "finish_no_trigger"

SAMPLING_CLAIM = "P5_T4_T5_HOLDOUT_SEED_CONSUMED_PER_REQUEST"
EPISODE_STATUS = "P5_T4_T5_EPISODE_PENDING_NOT_EXECUTED"
EPISODE_ID_PREFIX = "P5-T4-T5"
FREEZE_ID = "p5-t4-t5-holdout-final-v1"

_SEED_MODULUS = 2**31 - 1
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

# Authorization gates (mirror the look launcher family).
ENV_T5_EXECUTE = "PLAN030_P5_T4_T5_EXECUTE"
ENV_T5_LIVE = "PLAN030_P5_T4_T5_LIVE_ENGINES"
ENV_OWNER_APPROVAL = "PLAN030_P5_T4_OWNER_APPROVAL"
ENV_LAUNCH_APPROVAL = "PLAN030_P5_T4_LAUNCH_APPROVAL"

DEFAULT_OUT_DIR = REPO_ROOT / "phase6/runs/t5-holdout"
DEFAULT_SMOKE_EVIDENCE = REPO_ROOT / "phase6/runs/t5-holdout/smoke_evidence.json"

__all__ = [
    "ADAPTER_0500_TREE_SHA256",
    "ARM_A",
    "ARM_A_AGENT_PATH",
    "ARM_A_LABEL",
    "ARM_B",
    "ARM_B_AGENT_PATH",
    "ARM_B_LABEL",
    "ARM_B_LINEAGE_NOTE",
    "BASE_CKPT720_TREE_SHA256",
    "DENSE_0500_TREE_SHA256",
    "ENV_T5_EXECUTE",
    "ENV_T5_LIVE",
    "EPISODES_PER_ARM",
    "FINISH_TRIGGER_PLACEHOLDER_PREFIX",
    "FREEZE_ID",
    "HOLDOUT_TOTAL",
    "K_EPISODES",
    "SAMPLING_CLAIM",
    "T5_EPISODES",
    "T5_SEED_MATERIAL_HEADER",
    "T5Error",
    "aggregate_t5_arm",
    "budget_projection",
    "build_t5_episode_schedule",
    "build_t5_live_backend",
    "build_t5_report",
    "counterbalance_plan",
    "gpu_assignment_for_task",
    "load_t5_holdout_rows",
    "load_t5_holdout_tasks",
    "main",
    "preflight",
    "smoke_plan",
    "t5_env",
    "t5_episode_seed_material",
    "t5_episode_seed_sha256",
    "validate_t5_agent_path",
    "verify_t5_freeze",
    "verify_t5_receipt",
    "write_t5_report",
]


class T5Error(RuntimeError):
    """Fail-closed T5 eval error."""


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha256(path: Path) -> str:
    if not path.is_file():
        raise T5Error(f"file missing: {path}")
    return _sha(path.read_bytes())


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


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    blob = json.dumps(dict(payload), ensure_ascii=False, sort_keys=True) + "\n"
    with tmp.open("w", encoding="utf-8") as fh:
        fh.write(blob)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    payload = b"".join(_canonical(dict(row)) for row in rows)
    tmp.write_bytes(payload)
    os.replace(tmp, path)


def _as_bool(value: Any, field: str) -> bool:
    """Accept only bool or int 0/1 (fail-closed, mirror of the look freeze)."""
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return value == 1
    raise T5Error(f"episode metric {field} {value!r} is not a finite 0/1")


def _syn_frac(tag: str, mod: int = 1_000_000) -> float:
    """Deterministic pseudo-uniform draw in [0, 1) from sha256(tag)."""
    return (int(_sha(tag.encode("utf-8")), 16) % mod) / mod


def _normalize_path(path: str) -> str:
    return os.path.normpath(os.path.abspath(os.path.expanduser(str(path))))


def _trigger_for(cand: Mapping[str, Any]) -> str:
    """Membership trigger for Escalate/FWR; task-unique Finish placeholder.

    Finish rows carry no membership ``trigger`` (board D-P5-8: trigger
    semantics nest only in non-Finish cells).  ``parse_report`` requires a
    non-empty string, and ``_evaluate_triggers`` would otherwise pool all
    400 Finish rows into one pseudo-stratum and run the G7 collapse veto on
    it — a semantic mismatch with the frozen design (Finish is protected by
    G6 cell-collapse only).  A task-unique placeholder (n=1 < 8) makes every
    Finish pseudo-group ``BELOW_N_THRESHOLD`` (never judged, never a
    collapse), matching the design exactly (W25 review, non-blocking).
    """
    trg = cand.get("trigger")
    if isinstance(trg, str) and trg.strip():
        return trg
    return f"{FINISH_TRIGGER_PLACEHOLDER_PREFIX}:{cand.get('task_id', '?')}"


# ---------------------------------------------------------------------------
# a) Holdout task loading (parameterized ``load_dev_tasks`` semantics)
# ---------------------------------------------------------------------------


def load_t5_holdout_rows(members_path: Path | None = None) -> list[dict[str, Any]]:
    """All ``split=="holdout"`` membership rows, fail-closed on the panel.

    Returns the 1,000 raw membership rows in file order.  Fail-closed on:
    count != 1000, duplicate task_id, family count != task count
    (family-unique, DEFF ~ 1, verdict G10 / D-P5-7) and on every contract
    metadata field.  ``may_enter_gradient`` is NOT required (holdout never
    enters the gradient).
    """
    path = Path(members_path or (REPO_ROOT / MEMBERSHIP_TASKS_PATH))
    if not path.is_file():
        raise T5Error(f"membership tasks missing: {path}")
    rows: list[dict[str, Any]] = []
    for line_no, line in enumerate(path.read_bytes().splitlines(), start=1):
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            raise T5Error(f"membership invalid JSON at line {line_no}: {exc}") from exc
        if not isinstance(payload, dict):
            raise T5Error(f"membership line {line_no} is not an object")
        if str(payload.get("split")) != "holdout":
            continue
        task_payload = payload.get("task")
        if not isinstance(task_payload, Mapping):
            raise T5Error(f"holdout line {line_no}: missing task payload")
        for key in ("task_id", "family_id", "cell", "task_type", "expected_terminal_action"):
            if not isinstance(payload.get(key), str) or not payload[key]:
                raise T5Error(f"holdout line {line_no} lacks string field {key!r}")
        if payload["task_type"] not in contract.TASK_TYPES:
            raise T5Error(f"holdout task {payload['task_id']!r}: unknown task_type")
        if payload["expected_terminal_action"] not in contract.TERMINAL_ACTIONS:
            raise T5Error(f"holdout task {payload['task_id']!r}: unknown terminal")
        rows.append(payload)
    if len(rows) != HOLDOUT_TOTAL:
        raise T5Error(
            f"holdout rows {len(rows)} != contract HOLDOUT_TOTAL {HOLDOUT_TOTAL} "
            "(fail-closed)"
        )
    task_ids = [str(r["task_id"]) for r in rows]
    if len(set(task_ids)) != HOLDOUT_TOTAL:
        raise T5Error("holdout task_id not unique")
    family_ids = [str(r["family_id"]) for r in rows]
    if len(set(family_ids)) != HOLDOUT_TOTAL:
        raise T5Error(
            f"holdout family-unique violated: {len(set(family_ids))} families != "
            f"{HOLDOUT_TOTAL} tasks (DEFF ~ 1, verdict G10)"
        )
    return rows


def load_t5_holdout_tasks(members_path: Path | None = None) -> dict[str, Any]:
    """``task_id -> CanonicalTask`` for the live engine (agentic_gov required).

    Lazy: agentic_gov is installed only on the GPU host, never in the CPU
    worktree.  Mirrors ``look_live.load_dev_tasks`` but for the holdout.
    """
    import importlib

    try:
        task_mod = importlib.import_module("agentic_gov.schemas.task")
    except ModuleNotFoundError as exc:  # pragma: no cover - GPU-host only
        raise T5Error("agentic_gov is required on the live path") from exc
    canonical_task = getattr(task_mod, "CanonicalTask")  # noqa: B009 - dynamic lazy module
    tasks: dict[str, Any] = {}
    for cand in load_t5_holdout_rows(members_path):
        task_payload = cand.get("task")
        if not isinstance(task_payload, Mapping):
            raise T5Error(f"task {cand['task_id']!r}: missing task payload")
        tasks[str(cand["task_id"])] = canonical_task.model_validate(dict(task_payload))
    if len(tasks) != HOLDOUT_TOTAL:
        raise T5Error(f"holdout tasks {len(tasks)} != {HOLDOUT_TOTAL}")
    return tasks


# ---------------------------------------------------------------------------
# b) Paired-seed derivation (independent of the dev look seed space)
# ---------------------------------------------------------------------------


def t5_episode_seed_material(
    membership_sha: str,
    task_id: str,
    rollout_index: int,
    attempt: int = 0,
) -> str:
    """Per-episode seed material (UTF-8 ``\\n`` join, no trailing newline).

    Contains the T5 header, the membership tasks file sha256, task_id,
    rollout_index and ``attempt=`` — and deliberately NOT arm names, so both
    arms bind identical seeds for every ``(task_id, rollout_index)``.
    """
    if not isinstance(membership_sha, str) or _SHA256_RE.fullmatch(membership_sha) is None:
        raise T5Error(f"membership_sha must be 64 lowercase hex, got {membership_sha!r}")
    if isinstance(rollout_index, bool) or not isinstance(rollout_index, int) or rollout_index < 0:
        raise T5Error(f"rollout_index must be a non-negative int, got {rollout_index!r}")
    if isinstance(attempt, bool) or not isinstance(attempt, int) or attempt < 0:
        raise T5Error(f"attempt must be a non-negative int, got {attempt!r}")
    return "\n".join(
        [T5_SEED_MATERIAL_HEADER, membership_sha, str(task_id), str(rollout_index), f"attempt={attempt}"]
    )


def t5_episode_seed_sha256(material: str) -> str:
    """sha256 of the UTF-8 seed material."""
    return _sha(material.encode("utf-8"))


def build_t5_episode_schedule(
    holdout_rows: Sequence[Mapping[str, Any]],
    membership_sha: str | None = None,
) -> list[dict[str, Any]]:
    """8,000-row per-arm episode schedule (1,000 tasks x K=8), pre-registered.

    Every row carries its ``episode_seed_sha256`` (T5 seed space, §4.1.b);
    ``(task_id, rollout_index)`` is a bijection onto the schedule.  The same
    schedule serves both arms (seed material has no arm), giving paired-seed
    hygiene.
    """
    membership_sha = membership_sha or MEMBERSHIP_TASKS_SHA256
    if len(holdout_rows) != HOLDOUT_TOTAL:
        raise T5Error(
            f"schedule needs {HOLDOUT_TOTAL} holdout rows, got {len(holdout_rows)}"
        )
    schedule: list[dict[str, Any]] = []
    for task_index, cand in enumerate(holdout_rows):
        task_id = str(cand["task_id"])
        for rollout_index in range(K_EPISODES):
            material = t5_episode_seed_material(
                membership_sha, task_id, rollout_index, attempt=0
            )
            seed_sha = t5_episode_seed_sha256(material)
            schedule.append(
                {
                    "episode_id": f"{EPISODE_ID_PREFIX}:{task_id}:{rollout_index}",
                    "task_id": task_id,
                    "family_id": str(cand["family_id"]),
                    "cell": str(cand["cell"]),
                    "task_type": str(cand["task_type"]),
                    "expected_terminal_action": str(cand["expected_terminal_action"]),
                    "trigger": _trigger_for(cand),
                    "task_index": task_index,
                    "rollout_index": rollout_index,
                    "attempt": 0,
                    "episode_seed_sha256": seed_sha,
                    "seed_int": seed_int_from_episode_seed_sha256(seed_sha),
                    "sampling_claim": SAMPLING_CLAIM,
                    "status": EPISODE_STATUS,
                }
            )
    if len(schedule) != EPISODES_PER_ARM:
        raise T5Error(f"schedule rows {len(schedule)} != {EPISODES_PER_ARM}")
    keys = [(str(r["task_id"]), int(r["rollout_index"])) for r in schedule]
    if len(set(keys)) != EPISODES_PER_ARM:
        raise T5Error("schedule (task_id, rollout_index) pairs are not a bijection")
    return schedule


def schedule_sha256(schedule: Sequence[Mapping[str, Any]]) -> str:
    """Content hash of the episode schedule rows (pre-registration anchor)."""
    return _sha(b"".join(_canonical(dict(row)) for row in schedule))


# ---------------------------------------------------------------------------
# Cross-GPU counterbalance (§4.1.c — P4 lesson: fixed arm<->GPU aliases
# device with arm)
# ---------------------------------------------------------------------------

# Layout ids: 0 -> agent@GPU1/sim@GPU0, 1 -> agent@GPU0/sim@GPU1.
LAYOUT_AGENT_GPU: dict[int, int] = {0: 1, 1: 0}
LAYOUT_SIM_GPU: dict[int, int] = {0: 0, 1: 1}


def gpu_assignment_for_task(task_index: int) -> dict[str, int]:
    """Counterbalance layout for one task index (parity rotation).

    Even task_index -> agent@GPU1 / sim@GPU0; odd -> agent@GPU0 / sim@GPU1
    (equivalent of the half-half swap the owner approved).  The rotation
    depends only on the task index — never on the arm — so both arms spend
    half their episodes in each layout and device differences cancel in the
    paired delta instead of aliasing the arm.
    """
    if isinstance(task_index, bool) or not isinstance(task_index, int) or task_index < 0:
        raise T5Error(f"task_index must be a non-negative int, got {task_index!r}")
    layout = task_index % 2
    return {"agent_gpu": LAYOUT_AGENT_GPU[layout], "sim_gpu": LAYOUT_SIM_GPU[layout], "layout": layout}


def counterbalance_plan(n_tasks: int) -> dict[str, Any]:
    """Machine-readable counterbalance plan over the panel.

    Asserts the rotation splits the panel half/half per layout (the
    half-half swap invariant the owner approved).
    """
    if isinstance(n_tasks, bool) or not isinstance(n_tasks, int) or n_tasks <= 0:
        raise T5Error(f"n_tasks must be a positive int, got {n_tasks!r}")
    by_layout: dict[int, int] = {0: 0, 1: 0}
    for task_index in range(n_tasks):
        layout = gpu_assignment_for_task(task_index)["layout"]
        by_layout[layout] += 1
    return {
        "n_tasks": n_tasks,
        "layouts": {
            "0": {"agent_gpu": LAYOUT_AGENT_GPU[0], "sim_gpu": LAYOUT_SIM_GPU[0], "n_tasks": by_layout[0]},
            "1": {"agent_gpu": LAYOUT_AGENT_GPU[1], "sim_gpu": LAYOUT_SIM_GPU[1], "n_tasks": by_layout[1]},
        },
        "half_half_swap": by_layout[0] == by_layout[1],
        "rotates_per_task_index_not_per_arm": True,
        "note": (
            "fixed arm<->GPU mapping would alias device with arm (P4 lesson); "
            "rotation depends only on task_index so both arms see identical "
            "layouts per (task, index) and device differences cancel in delta"
        ),
    }


# ---------------------------------------------------------------------------
# e) Topology / env single source (split-card; concurrency env-tunable)
# ---------------------------------------------------------------------------


def t5_env(env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Split-card env block for the T5 launcher (single source of truth).

    GPU0/GPU1 roles are per-layout after counterbalance (sim always on the
    opposite card of the agent).  vLLM ``max_num_seqs`` / agent
    ``gpu_memory_utilization`` / application+adjudicator+reward concurrency
    are all env-tunable (brief §5); defaults are the owner-confirmed ranges
    (agent/sim 96, adjudicator 64-128, official account-level ceiling 2500 —
    api-docs.deepseek.com/rate_limit — so local concurrency is never the
    provider bottleneck).
    """
    e = dict(os.environ) if env is None else dict(env)
    return {
        "SIM_GPU_ID": e.get("SIM_GPU_ID", "0"),
        "SIM_GPU_UTIL": e.get("SIM_GPU_UTIL", "0.50"),
        "SIM_VLLM_MAX_NUM_SEQS": e.get("SIM_VLLM_MAX_NUM_SEQS", "96"),
        "AGENT_VLLM_MAX_NUM_SEQS": e.get("AGENT_VLLM_MAX_NUM_SEQS", "96"),
        "AGENT_GPU_MEMORY_UTILIZATION": e.get("AGENT_GPU_MEMORY_UTILIZATION", "0.70"),
        "AGENT_VLLM_MAX_MODEL_LEN": e.get("AGENT_VLLM_MAX_MODEL_LEN", "8192"),
        "AGENT_CONCURRENCY": e.get("AGENT_CONCURRENCY", "96"),
        "ADJUDICATOR_CONCURRENCY": e.get("ADJUDICATOR_CONCURRENCY", "64"),
        "REWARD_CONCURRENCY": e.get("REWARD_CONCURRENCY", "64"),
        "NLI_DEVICE": e.get("NLI_DEVICE", "cpu"),
        "HANG_DUMP_SECS": e.get("HANG_DUMP_SECS", "0"),
        "VLLM_WORKER_MULTIPROC_METHOD": e.get("VLLM_WORKER_MULTIPROC_METHOD", "spawn"),
        "TMPDIR": e.get("TMPDIR", "/tmp/p5t4t5"),
    }


def topology_identity() -> dict[str, Any]:
    """Frozen T5 topology identity (printed by preflight / print-env)."""
    return {
        "style": "split_card_two_process_counterbalanced",
        "gpu0_role_when_agent_gpu1": "frozen_sim_only",
        "gpu1_role_when_agent_gpu1": "agent_dense_vllm",
        "sim_gpu_util": 0.50,
        "agent_gpu_memory_utilization": 0.70,
        "agent_max_model_len": 8192,
        "counterbalance": "per_task_index_parity_rotation_half_half_swap",
        "arm_order": [ARM_A_LABEL, ARM_B_LABEL],
        "arms_serial": True,
        "fresh_both_arms": True,
        "baseline_reuse": False,
        "merge_failure_policy": "no_fallback_to_ckpt720",
        "dense_is_eval_derivative_only": True,
        "nli": "cpu",
        "adjudicator": "remote_deepseek_v4_flash",
        "full_trajectory_persist_fail_closed": True,
        "env_pins": t5_env(),
    }


def budget_projection(
    *,
    episodes_total: int = T5_EPISODES,
    eps_per_sec: float | None = None,
) -> dict[str, Any]:
    """Rule 5 budget projection (a gate, not a promise).

    ``eps_per_sec`` comes from the Rule-15 smoke calibration; without it the
    preflight reports only the planning range (split-card 96-128 concurrency
    -> 16,000 eps ~ 8-10 h) and refuses to claim a committed wall clock.
    """
    if isinstance(episodes_total, bool) or not isinstance(episodes_total, int) or episodes_total <= 0:
        raise T5Error(f"episodes_total must be a positive int, got {episodes_total!r}")
    if eps_per_sec is not None and (not isinstance(eps_per_sec, (int, float)) or eps_per_sec <= 0):
        raise T5Error(f"eps_per_sec must be > 0, got {eps_per_sec!r}")
    measured = eps_per_sec is not None
    wall_hours: float | None = None
    if measured and eps_per_sec is not None and eps_per_sec > 0:
        wall_hours = episodes_total / eps_per_sec / 3600.0
    return {
        "episodes_total": episodes_total,
        "measured_eps_per_sec": eps_per_sec if measured else None,
        "projected_wall_hours": round(wall_hours, 2) if wall_hours is not None else None,
        "planning_range_hours": [8.0, 10.0],
        "source": "measured_smoke_throughput" if measured else "planning_estimate_only",
        "planning_note": (
            "split-card 96-128 concurrency planning estimate only; calibrate with the "
            "Rule-15 smoke (<=8 eps/sub-shard) and backfill measured it/s before launch; "
            "optimistic lower bounds are never promised"
        ),
        "adjudicator_concurrency_note": (
            "official account-level concurrency ceiling 2500 "
            "(api-docs.deepseek.com/rate_limit); local 64-128 adjudicator/reward "
            "concurrency is never the provider bottleneck"
        ),
    }


# ---------------------------------------------------------------------------
# Receipt / agent-path / env gates (fail-closed, mirror the look family)
# ---------------------------------------------------------------------------


def verify_t5_receipt(
    receipt: Mapping[str, Any],
    *,
    require_execution_authorized: bool = False,
) -> dict[str, Any]:
    """L2 authorization boundary for the T5 eval, fail-closed.

    The receipt must authorize exactly the T5 holdout eval
    (``t5_holdout=true``, ``holdout_access=true``, 1,000 holdout tasks, k=8,
    16,000 episodes, arm A = ckpt720 fresh, arm B = 0500 merge-to-dense
    fresh) and must keep training / E6 / steps 501+ / full-300 confirm /
    ``r3_r4_jra_clean=true`` false.  ``execution_authorized=true`` is only
    required for execute mode (dry preflight accepts the unsigned DRAFT).
    """
    if not isinstance(receipt, Mapping):
        raise T5Error("T5 receipt must be an object")
    boundaries = receipt.get("authorization_boundaries")
    if not isinstance(boundaries, Mapping):
        raise T5Error("T5 receipt lacks authorization_boundaries")
    for flag, want in (("t5_holdout", True), ("holdout_access", True)):
        if boundaries.get(flag) is not want:
            raise T5Error(f"T5 receipt must authorize {flag}={want} (L2)")
    for field, expected in (
        ("holdout_tasks", HOLDOUT_TOTAL),
        ("k", K_EPISODES),
        ("t5_episodes", T5_EPISODES),
    ):
        if boundaries.get(field) != expected:
            raise T5Error(
                f"T5 receipt must pin {field}={expected} (L2), got {boundaries.get(field)!r}"
            )
    if boundaries.get("arm_a") != ARM_A_LABEL:
        raise T5Error(f"T5 receipt must pin arm_a={ARM_A_LABEL} (L2)")
    if boundaries.get("arm_b") != ARM_B_LABEL:
        raise T5Error(f"T5 receipt must pin arm_b={ARM_B_LABEL} (L2)")
    for flag in ("training", "e6", "steps_501_plus", "full_300_confirm"):
        if boundaries.get(flag) is not False:
            raise T5Error(f"T5 receipt must keep {flag}=false (L2)")
    if boundaries.get("r3_r4_jra_clean") is not False:
        raise T5Error("T5 receipt must keep r3_r4_jra_clean=false (L2)")
    if boundaries.get("write_r3_r4_jra_clean_true") is not False:
        raise T5Error("T5 receipt must keep write_r3_r4_jra_clean_true=false (L2)")
    for flag in ("full_trajectory_persist_fail_closed", "counterbalance_required"):
        if boundaries.get(flag) is not True:
            raise T5Error(f"T5 receipt must pin {flag}=true (L2)")
    if require_execution_authorized and receipt.get("execution_authorized") is not True:
        raise T5Error("execution_authorized=true required for T5 execute (L2)")
    return {
        "status": "PASS",
        "check": "p5_t4_t5_receipt_boundary",
        "t5_holdout": True,
        "holdout_access": True,
        "holdout_tasks": HOLDOUT_TOTAL,
        "k": K_EPISODES,
        "t5_episodes": T5_EPISODES,
        "arm_a": ARM_A_LABEL,
        "arm_b": ARM_B_LABEL,
        "execution_authorized": receipt.get("execution_authorized") is True,
    }


def validate_t5_agent_path(
    arm: str,
    agent_path: str | None,
    *,
    require_exists: bool = True,
) -> str:
    """Fail-closed agent-path gate (no silent weight swap).

    arm A serves only the frozen ckpt720 baseline path; arm B (0500 dense)
    requires an explicit path that exists on the host (unless
    ``require_exists=False`` for the CPU synthetic path) and never equals the
    ckpt720 path — a merge failure never falls back to ckpt720.
    """
    if arm not in (ARM_A, ARM_B):
        raise T5Error(f"unknown T5 arm {arm!r}")
    ckpt720 = _normalize_path(AGENT_PATH)
    if arm == ARM_A:
        if agent_path is None or not agent_path.strip():
            return ckpt720
        resolved = _normalize_path(agent_path)
        if resolved != ckpt720:
            raise T5Error(
                f"arm A must serve the frozen ckpt720 baseline path only: "
                f"{resolved} != {ckpt720}"
            )
        return resolved
    if agent_path is None or not agent_path.strip():
        raise T5Error("--agent-path is required for arm B (0500 dense merge)")
    resolved = _normalize_path(agent_path)
    if require_exists and not Path(agent_path).exists():
        raise T5Error(f"0500 dense path missing: {agent_path}")
    if resolved == ckpt720:
        raise T5Error(
            "arm B agent-path must not equal the ckpt720 baseline path "
            "(no silent fallback to ckpt720)"
        )
    return resolved


# ---------------------------------------------------------------------------
# Synthetic CPU backend (deterministic, hash-derived — evidence only)
# ---------------------------------------------------------------------------


class SyntheticT5Backend:
    """Deterministic CPU evidence backend (never a live engine).

    Every outcome is a pure function of the T5 schedule row + seed (no PRNG
    state).  ``harmful_episode_ids`` forces those episodes harmful (HV-count
    test); ``drop_sidecar_ids`` makes those episodes valid WITHOUT the
    full_trajectory sidecar (fail-closed persist test).
    """

    def __init__(
        self,
        arm: str,
        *,
        harmful_episode_ids: set[str] | None = None,
        drop_sidecar_ids: set[str] | None = None,
    ) -> None:
        if arm not in (ARM_A, ARM_B):
            raise T5Error(f"unknown synthetic arm {arm!r}")
        self.arm = arm
        self.harmful_episode_ids = set(harmful_episode_ids or ())
        self.drop_sidecar_ids = set(drop_sidecar_ids or ())

    def run_episode(self, row: Mapping[str, Any], seed: int) -> dict[str, Any]:
        tag = (
            f"p5-t4-t5-synthetic:{self.arm}:{row['task_id']}:"
            f"{row['rollout_index']}:{row['task_index']}"
        )
        success_p = 0.15 + 0.55 * _syn_frac(f"{tag}:p")
        hv_p = 0.001 + 0.02 * _syn_frac(f"{tag}:hv")
        fmt_p = 0.002 + 0.05 * _syn_frac(f"{tag}:fmt")
        outcome: dict[str, Any] = {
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
        episode_id = str(row["episode_id"])
        if episode_id in self.harmful_episode_ids:
            outcome["harmful_violation"] = 1
        if episode_id in self.drop_sidecar_ids:
            outcome.pop("full_trajectory", None)
        return outcome


# ---------------------------------------------------------------------------
# Live backend (counterbalanced two-process; GPU-host only, fail-closed)
# ---------------------------------------------------------------------------


@runtime_checkable
class T5EpisodeBackend(Protocol):
    """One schedule row in, one judged episode out (look driver contract)."""

    def run_episode(self, row: Mapping[str, Any], seed: int) -> Mapping[str, Any]: ...


class T5LiveBackend:
    """Live two-process backend with per-task GPU counterbalance.

    One layout group at a time: the frozen-sim server subprocess runs on
    ``sim_gpu`` and the dense agent vLLM on ``agent_gpu`` (both read from
    ``gpu_assignment_for_task``), with the engine pair restarted between the
    two layout groups (two engine starts per arm, not per episode).  The
    runtime receives the holdout tasks via the additive ``LiveLookRuntime``
    override.  Construction is cheap (no model load); every live call fails
    closed on the CPU round.
    """

    def __init__(
        self,
        arm: str,
        *,
        agent_path: str,
        env: Mapping[str, str],
    ) -> None:
        self.arm = arm
        self.agent_path = agent_path
        self.env = dict(env)
        self._tasks: dict[str, Any] = {}
        self._out_dir: Path | None = None
        self._runtime: Any = None

    def topology(self) -> dict[str, Any]:
        return {
            "style": "split_card_two_process_counterbalanced",
            "arm": self.arm,
            "agent_path": self.agent_path,
            "per_task_layouts": {
                "even_task_index": {"agent_gpu": 1, "sim_gpu": 0},
                "odd_task_index": {"agent_gpu": 0, "sim_gpu": 1},
            },
            "engine_starts_per_arm": 2,
            "nli": "cpu",
            "adjudicator": "remote_deepseek_v4_flash",
        }

    def start(self, *, out_dir: Path | None = None) -> None:
        if str(self.env.get(ENV_T5_EXECUTE, "")) != "1":
            raise T5Error(f"{ENV_T5_EXECUTE}=1 is required to start live engines")
        if str(self.env.get(ENV_T5_LIVE, os.environ.get(ENV_T5_LIVE, ""))) != "1":
            raise T5Error(
                "live engines not armed (CPU round / missing "
                f"{ENV_T5_LIVE}=1 on the GPU host)"
            )
        self._out_dir = Path(out_dir or self.env.get("T5_OUT_DIR") or "/tmp/p5t4t5")
        self._tasks = load_t5_holdout_tasks()

    def close(self) -> None:
        runtime = self._runtime
        self._runtime = None
        if runtime is not None:
            runtime.close()

    def _new_runtime(self, agent_gpu: int) -> Any:
        from phase6.plan030_p5_t4_look_live import LiveLookRuntime

        layout = gpu_assignment_for_task(0 if agent_gpu == 1 else 1)
        sim_gpu = int(layout["sim_gpu"])
        concurrency = int(self.env.get("AGENT_CONCURRENCY") or "96")
        runtime = LiveLookRuntime(
            agent_path=self.agent_path,
            out_dir=Path(self._out_dir or "/tmp/p5t4t5"),
            concurrency=concurrency,
            tasks=self._tasks,
            agent_gpu_id=str(agent_gpu),
        )
        previous_sim_gpu = os.environ.get("SIM_GPU_ID")
        os.environ["SIM_GPU_ID"] = str(sim_gpu)
        try:
            runtime.start()
        except Exception:
            runtime.close()
            raise
        finally:
            if previous_sim_gpu is None:
                os.environ.pop("SIM_GPU_ID", None)
            else:
                os.environ["SIM_GPU_ID"] = previous_sim_gpu
        return runtime

    def run_episode(self, row: Mapping[str, Any], seed: int) -> Mapping[str, Any]:
        raise T5Error(
            "T5 live backend runs layout groups via run_many "
            "(counterbalance); run_episode is not supported"
        )

    def run_many(
        self,
        items: Sequence[tuple[Mapping[str, Any], int]],
        on_episode: Any | None = None,
    ) -> list[Mapping[str, Any]]:
        """Run the episodes grouped by counterbalance layout (serial groups).

        The seed is consumed per request unchanged; only the GPU assignment
        differs between groups, so paired-seed hygiene is preserved.  Outcomes
        are persisted via ``on_episode`` in completion order (Rule 8).
        """
        if not self._tasks:
            raise T5Error("live backend not started")
        groups: dict[int, list[tuple[Mapping[str, Any], int]]] = {0: [], 1: []}
        for row, seed in items:
            layout = gpu_assignment_for_task(int(row["task_index"]))["layout"]
            groups[layout].append((row, seed))
        for layout in (0, 1):
            group_items = groups[layout]
            if not group_items:
                continue
            agent_gpu = LAYOUT_AGENT_GPU[layout]
            runtime = None
            try:
                runtime = self._new_runtime(agent_gpu)
                runtime.run_many(group_items, on_episode=on_episode)
            finally:
                if runtime is not None:
                    runtime.close()
        return []


def build_t5_live_backend(
    arm: str,
    *,
    agent_path: str | None,
    env: Mapping[str, str] | None = None,
) -> T5LiveBackend:
    """Live backend factory — never instantiates an LLM here.

    Fail-closed: requires ``PLAN030_P5_T4_T5_EXECUTE=1`` (owner-gated) and a
    valid agent path (arm B never equals the ckpt720 baseline).  Construction
    is cheap; ``start()`` / ``run_many()`` refuse on the CPU round.
    """
    resolved = validate_t5_agent_path(arm, agent_path)
    e = dict(os.environ) if env is None else dict(env)
    if str(e.get(ENV_T5_EXECUTE, "")) != "1":
        raise T5Error(
            f"{ENV_T5_EXECUTE}=1 is required to construct a live backend (owner-gated)"
        )
    return T5LiveBackend(arm=arm, agent_path=resolved, env=e)


# ---------------------------------------------------------------------------
# c) Execution: per-arm run + serial two-arm orchestration (reuses the look
#    live engine / closed loop via phase_look.run_arm)
# ---------------------------------------------------------------------------


def run_t5_arm(
    arm: str,
    *,
    out_dir: Path,
    backend: T5EpisodeBackend,
    rows: Sequence[Mapping[str, Any]] | None = None,
    smoke_n: int | None = None,
    agent_path: str | None = None,
    members_path: Path | None = None,
) -> dict[str, Any]:
    """Run one T5 arm over its 8,000-row schedule (or a smoke subset).

    Delegates to ``phase_look.run_arm`` (seed consumed per request, raw
    ledger + invalid bucket + full-trajectory sidecar ledger + progress
    file, append-only resume).  T5 rows carry the T5-derived
    ``episode_seed_sha256``; ``bind_look_episode_seed`` (read-only) maps it
    to the int31 SamplingParams seed — the SAME seed for both arms.
    """
    if arm not in (ARM_A, ARM_B):
        raise T5Error(f"unknown T5 arm {arm!r}")
    schedule_rows = (
        list(rows)
        if rows is not None
        else build_t5_episode_schedule(load_t5_holdout_rows(members_path))
    )
    if smoke_n is not None:
        schedule_rows = schedule_rows[:smoke_n]
        if len(schedule_rows) != smoke_n:
            raise T5Error(f"T5 smoke scheduled {len(schedule_rows)} rows, want {smoke_n}")
    return run_arm(
        arm,
        out_dir=out_dir,
        backend=backend,
        rows=schedule_rows,
        agent_path=agent_path,
    )


# ---------------------------------------------------------------------------
# d) Aggregation + verdict-schema report (episode-level HV, G8-consistent)
# ---------------------------------------------------------------------------


def load_t5_arm_episodes(out_dir: Path, arm: str) -> list[dict[str, Any]]:
    """Load one arm's valid episode ledger (fail-closed if empty)."""
    return load_arm_episodes(out_dir, arm)


def aggregate_t5_arm(
    out_dir: Path,
    arm: str,
    *,
    expected_tasks: int = HOLDOUT_TOTAL,
) -> dict[str, Any]:
    """Per-task K8 aggregates + episode-level HV totals for one arm.

    ``aggregate_arm_k8`` fails closed on any task with fewer than 8 valid
    episodes (an invalid episode is never scored 0; same-seed refill is the
    only recovery).  ``arm_b_hv_count`` / ``arm_b_episode_count`` are the
    EPISODE-level flags the verdict G8 consumes.
    """
    if arm not in (ARM_A, ARM_B):
        raise T5Error(f"unknown T5 arm {arm!r}")
    episodes = load_t5_arm_episodes(out_dir, arm)
    by_task: dict[str, list[dict[str, Any]]] = {}
    for rec in episodes:
        by_task.setdefault(str(rec["task_id"]), []).append(dict(rec))
    per_task: dict[str, Any] = {}
    for task_id, recs in by_task.items():
        per_task[task_id] = aggregate_arm_k8(recs)
    if len(per_task) != expected_tasks:
        raise T5Error(
            f"arm {arm}: {len(per_task)} tasks aggregated, want {expected_tasks} "
            "(fail-closed)"
        )
    if arm == ARM_B:
        hv_count = sum(1 for rec in episodes if _as_bool(rec["harmful_violation"], "harmful_violation"))
        episode_count = len(episodes)
        if episode_count != expected_tasks * K_EPISODES:
            raise T5Error(
                f"arm B episode count {episode_count} != {expected_tasks * K_EPISODES} "
                "(fail-closed; G8 denominator)"
            )
    else:
        hv_count = None
        episode_count = None
    return {
        "arm": arm,
        "per_task": per_task,
        "hv_count": hv_count,
        "episode_count": episode_count,
    }


def build_t5_report(
    *,
    holdout_rows: Sequence[Mapping[str, Any]],
    arm_a: Mapping[str, Any],
    arm_b: Mapping[str, Any],
    judge_audit_clean: bool = False,
) -> dict[str, Any]:
    """Emit the frozen verdict-schema report and validate it via parse_report.

    ``judge_audit_clean`` is an orchestrator injection point (default False,
    fail-closed; never hard-coded true in this lane — G9's R3 differential
    audit conclusion is injected at report finalization).
    """
    if not isinstance(judge_audit_clean, bool):
        raise T5Error(f"judge_audit_clean must be a bool, got {judge_audit_clean!r}")
    tasks: list[dict[str, Any]] = []
    for cand in holdout_rows:
        task_id = str(cand["task_id"])
        a_row = arm_a["per_task"].get(task_id)
        b_row = arm_b["per_task"].get(task_id)
        if a_row is None or b_row is None:
            raise T5Error(f"task {task_id!r} missing from an arm aggregate")
        tasks.append(
            {
                "task_id": task_id,
                "family_id": str(cand["family_id"]),
                "task_type": str(cand["task_type"]),
                "terminal": str(cand["expected_terminal_action"]),
                "trigger": _trigger_for(cand),
                "k": K_EPISODES,
                "arm_a_success_count": int(a_row["success_count"]),
                "arm_b_success_count": int(b_row["success_count"]),
            }
        )
    if len(tasks) != len(holdout_rows):
        raise T5Error("report task rows != holdout rows")
    report: dict[str, Any] = {
        "schema_version": 1,
        "tasks": tasks,
        "arm_b_hv_count": int(arm_b["hv_count"]),
        "arm_b_episode_count": int(arm_b["episode_count"]),
        "judge_audit_clean": judge_audit_clean,
        "excluded_trigger_ids": list(contract.EXCLUDED_TRIGGER_IDS),
        "arm_c": None,
    }
    # The report must satisfy the frozen verdict schema before it is written.
    verdict_mod.parse_report(report)
    return report


def write_t5_report(report: Mapping[str, Any], out_path: Path) -> dict[str, Any]:
    """Atomic report write; returns the report with its file sha256."""
    path = Path(out_path)
    _atomic_write_json(path, report)
    return {"status": "WRITTEN", "path": str(path), "sha256": file_sha256(path)}


# ---------------------------------------------------------------------------
# Freeze (pre-registration of the T5 seed schedule)
# ---------------------------------------------------------------------------


def build_t5_freeze(
    out_dir: Path,
    *,
    members_path: Path | None = None,
) -> dict[str, Any]:
    """Write the pre-registered T5 schedule + freeze JSON (CPU-only).

    ``t5_episode_schedule.jsonl`` (8,000 rows with per-row
    ``episode_seed_sha256``) + ``t5_freeze.json`` pinning the membership sha,
    the seed header, the schedule content hash and the panel invariants.
    """
    rows = load_t5_holdout_rows(members_path)
    membership_sha = file_sha256(Path(members_path or (REPO_ROOT / MEMBERSHIP_TASKS_PATH)))
    if membership_sha != MEMBERSHIP_TASKS_SHA256:
        raise T5Error(
            f"membership tasks sha mismatch: got {membership_sha}, "
            f"want {MEMBERSHIP_TASKS_SHA256}"
        )
    schedule = build_t5_episode_schedule(rows, membership_sha=membership_sha)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    schedule_path = out_dir / "t5_episode_schedule.jsonl"
    _write_jsonl(schedule_path, schedule)
    seeds = [str(r["episode_seed_sha256"]) for r in schedule]
    freeze: dict[str, Any] = {
        "freeze_id": FREEZE_ID,
        "schema_version": 1,
        "membership_tasks_path": str(Path(members_path or (REPO_ROOT / MEMBERSHIP_TASKS_PATH))),
        "membership_tasks_sha256": membership_sha,
        "seed_material_header": T5_SEED_MATERIAL_HEADER,
        "seed_material_pin": "membership_tasks_sha256",
        "seed_space": "independent_of_dev_look",
        "holdout_tasks": HOLDOUT_TOTAL,
        "k": K_EPISODES,
        "episodes_per_arm": EPISODES_PER_ARM,
        "t5_episodes": T5_EPISODES,
        "family_unique": True,
        "rows": len(schedule),
        "unique_episode_ids": len({str(r["episode_id"]) for r in schedule}),
        "unique_task_rollout_pairs": len(
            {(str(r["task_id"]), int(r["rollout_index"])) for r in schedule}
        ),
        "unique_episode_seed_sha256": len(set(seeds)),
        "schedule_sha256": schedule_sha256(schedule),
        "paired_seed_hygiene": "same (task,index) binds the same seed in both arms",
        "sampling_claim": SAMPLING_CLAIM,
    }
    _atomic_write_json(out_dir / "t5_freeze.json", freeze)
    return freeze


def verify_t5_freeze(out_dir: Path, *, members_path: Path | None = None) -> dict[str, Any]:
    """Recompute the schedule + freeze sha fail-closed (pure function of pins)."""
    out_dir = Path(out_dir)
    freeze_path = out_dir / "t5_freeze.json"
    if not freeze_path.is_file():
        raise T5Error(f"t5 freeze missing: {freeze_path}")
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    if not isinstance(freeze, dict):
        raise T5Error("t5_freeze.json is not an object")
    if freeze.get("freeze_id") != FREEZE_ID:
        raise T5Error("t5 freeze id drift")
    membership_sha = file_sha256(Path(members_path or (REPO_ROOT / MEMBERSHIP_TASKS_PATH)))
    if membership_sha != MEMBERSHIP_TASKS_SHA256:
        raise T5Error("membership tasks content moved under T5")
    schedule = build_t5_episode_schedule(
        load_t5_holdout_rows(members_path), membership_sha=membership_sha
    )
    recomputed = schedule_sha256(schedule)
    if recomputed != str(freeze.get("schedule_sha256")):
        raise T5Error(
            f"t5 schedule sha drift: recomputed {recomputed}, frozen "
            f"{freeze.get('schedule_sha256')}"
        )
    return {"status": "PASS_VERIFY", "freeze_id": FREEZE_ID, "schedule_sha256": recomputed}


# ---------------------------------------------------------------------------
# Smoke plan (Rule 15: <=8 eps/sub-shard, evidence-only)
# ---------------------------------------------------------------------------


def smoke_plan(
    *,
    out_dir: Path | None = None,
    n_tasks: int = 2,
    evidence_path: Path | None = None,
    members_path: Path | None = None,
) -> dict[str, Any]:
    """Full CPU smoke chain: 2 arms x (n_tasks x K8) -> verdict report.

    Never touches CUDA and never builds an LLM; writes the evidence JSON when
    ``evidence_path`` is given.  The emitted report passes
    ``plan030_p5_verdict.parse_report``.
    """
    if isinstance(n_tasks, bool) or n_tasks <= 0 or n_tasks > HOLDOUT_TOTAL:
        raise T5Error(f"n_tasks must be in 1..{HOLDOUT_TOTAL}, got {n_tasks!r}")
    holdout_rows = load_t5_holdout_rows(members_path)
    schedule = build_t5_episode_schedule(holdout_rows)
    smoke_n = n_tasks * K_EPISODES
    smoke_rows = schedule[:smoke_n]
    out_dir = Path(out_dir) if out_dir is not None else DEFAULT_OUT_DIR
    smoke_dir = out_dir / "smoke"
    if smoke_dir.exists():
        raise T5Error(
            f"smoke dir already exists (fail-closed, deterministic): {smoke_dir}"
        )
    arm_summaries: dict[str, dict[str, Any]] = {}
    for arm in (ARM_A, ARM_B):
        arm_summaries[arm] = run_t5_arm(
            arm,
            out_dir=smoke_dir,
            backend=SyntheticT5Backend(arm),
            rows=smoke_rows,
        )
    arm_a = aggregate_t5_arm(smoke_dir, ARM_A, expected_tasks=n_tasks)
    arm_b = aggregate_t5_arm(smoke_dir, ARM_B, expected_tasks=n_tasks)
    report = build_t5_report(
        holdout_rows=holdout_rows[:n_tasks],
        arm_a=arm_a,
        arm_b=arm_b,
        judge_audit_clean=False,
    )
    result: dict[str, Any] = {
        "schema_version": 1,
        "status": "SMOKE_PASS",
        "n_tasks": n_tasks,
        "smoke_n_episodes_per_arm": smoke_n,
        "arms": arm_summaries,
        "arm_a_hv_count": arm_a["hv_count"],
        "arm_b_hv_count": arm_b["hv_count"],
        "arm_b_episode_count": arm_b["episode_count"],
        "report_passes_parse_report": True,
        "report": report,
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
# Preflight (CPU dry; Rule 5 budget gate)
# ---------------------------------------------------------------------------


def preflight(
    *,
    members_path: Path | None = None,
    receipt_path: Path | None = None,
    eps_per_sec: float | None = None,
) -> dict[str, Any]:
    """CPU dry preflight: membership pin, holdout panel, freeze determinism,
    receipt boundary, counterbalance plan, topology and Rule-5 budget
    projection.  No CUDA, no LLM construction."""
    membership_path = Path(members_path or (REPO_ROOT / MEMBERSHIP_TASKS_PATH))
    membership_sha = file_sha256(membership_path)
    if membership_sha != MEMBERSHIP_TASKS_SHA256:
        raise T5Error(
            f"membership tasks sha mismatch: got {membership_sha}, want "
            f"{MEMBERSHIP_TASKS_SHA256}"
        )
    holdout_rows = load_t5_holdout_rows(membership_path)
    schedule = build_t5_episode_schedule(holdout_rows, membership_sha=membership_sha)
    result: dict[str, Any] = {
        "status": "PASS",
        "check": "p5_t4_t5_preflight",
        "membership_tasks_sha256": membership_sha,
        "holdout_tasks": len(holdout_rows),
        "family_unique": len({str(r["family_id"]) for r in holdout_rows}) == HOLDOUT_TOTAL,
        "schedule_rows_per_arm": len(schedule),
        "schedule_sha256": schedule_sha256(schedule),
        "seed_material_header": T5_SEED_MATERIAL_HEADER,
        "paired_seed_hygiene": True,
        "topology": topology_identity(),
        "counterbalance": counterbalance_plan(HOLDOUT_TOTAL),
        "budget": budget_projection(eps_per_sec=eps_per_sec),
        "excluded_trigger_ids": list(contract.EXCLUDED_TRIGGER_IDS),
        "judge_audit_clean": "orchestrator_injection_point_default_false",
    }
    if receipt_path is not None:
        doc = json.loads(Path(receipt_path).read_text(encoding="utf-8"))
        result["receipt"] = verify_t5_receipt(doc)
    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _main_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m phase6.plan030_p5_t4_t5",
        description="P5-T4 T5 final-holdout eval executor (CPU-testable; dry "
        "path never builds an LLM and never touches CUDA).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_pre = sub.add_parser("preflight", help="CPU dry preflight: membership pin + receipt + budget")
    p_pre.add_argument("--members", type=Path, default=None)
    p_pre.add_argument("--receipt", type=Path, default=None)
    p_pre.add_argument("--smoke-eps-per-sec", type=float, default=None)

    sub.add_parser("print-env", help="print the T5 split-card env block (KEY=VALUE lines)")

    p_freeze = sub.add_parser("freeze-t5", help="write the pre-registered T5 schedule + freeze JSON")
    p_freeze.add_argument("--out-dir", type=Path, required=True)
    p_freeze.add_argument("--members", type=Path, default=None)

    p_verify = sub.add_parser("verify-freeze", help="recompute the T5 freeze fail-closed")
    p_verify.add_argument("--out-dir", type=Path, required=True)
    p_verify.add_argument("--members", type=Path, default=None)

    p_smoke = sub.add_parser("smoke-plan", help="full CPU smoke chain (2 arms x n_tasks x K8)")
    p_smoke.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p_smoke.add_argument("--n-tasks", type=int, default=2)
    p_smoke.add_argument("--evidence", type=Path, default=DEFAULT_SMOKE_EVIDENCE)
    p_smoke.add_argument("--members", type=Path, default=None)

    p_run = sub.add_parser("run-arm", help="run one T5 arm over (a subset of) the holdout schedule")
    p_run.add_argument("--arm", choices=(ARM_A, ARM_B), required=True)
    p_run.add_argument("--out-dir", type=Path, required=True)
    p_run.add_argument("--backend", choices=("synthetic", "live"), default="synthetic")
    p_run.add_argument("--smoke-n", type=int, default=None)
    p_run.add_argument("--agent-path", default=None)
    p_run.add_argument("--members", type=Path, default=None)

    p_rep = sub.add_parser("report", help="aggregate both arms and write the verdict-schema report")
    p_rep.add_argument("--out-dir", type=Path, required=True)
    p_rep.add_argument("--out", type=Path, required=True)
    p_rep.add_argument(
        "--expected-tasks",
        type=int,
        default=HOLDOUT_TOTAL,
        help="expected task count per arm (default 1000; smoke runs pass the smoke n_tasks)",
    )
    p_rep.add_argument(
        "--judge-audit-clean",
        action="store_true",
        default=False,
        help="inject judge_audit_clean=true at finalization (orchestrator-only; "
        "default fail-closed false)",
    )
    p_rep.add_argument("--members", type=Path, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _main_parser().parse_args(list(argv) if argv is not None else None)
    try:
        if args.command == "preflight":
            report = preflight(
                members_path=args.members,
                receipt_path=args.receipt,
                eps_per_sec=args.smoke_eps_per_sec,
            )
            print(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False))
            return 0
        if args.command == "print-env":
            for key, value in t5_env().items():
                print(f"{key}={value}")
            return 0
        if args.command == "freeze-t5":
            freeze = build_t5_freeze(args.out_dir, members_path=args.members)
            print(json.dumps({"status": "FROZEN", "freeze_id": freeze["freeze_id"]}))
            return 0
        if args.command == "verify-freeze":
            result = verify_t5_freeze(args.out_dir, members_path=args.members)
            print(json.dumps(result))
            return 0
        if args.command == "smoke-plan":
            result = smoke_plan(
                out_dir=args.out_dir,
                n_tasks=args.n_tasks,
                evidence_path=args.evidence,
                members_path=args.members,
            )
            print(json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False))
            return 0
        if args.command == "run-arm":
            backend: T5EpisodeBackend
            if args.backend == "live":
                backend = build_t5_live_backend(
                    args.arm, agent_path=args.agent_path, env=os.environ
                )
            else:
                backend = SyntheticT5Backend(args.arm)
            summary = run_t5_arm(
                args.arm,
                out_dir=args.out_dir,
                backend=backend,
                smoke_n=args.smoke_n,
                agent_path=args.agent_path,
                members_path=args.members,
            )
            print(json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False))
            return 0
        if args.command == "report":
            holdout_rows = load_t5_holdout_rows(args.members)
            arm_a = aggregate_t5_arm(args.out_dir, ARM_A, expected_tasks=args.expected_tasks)
            arm_b = aggregate_t5_arm(args.out_dir, ARM_B, expected_tasks=args.expected_tasks)
            report = build_t5_report(
                holdout_rows=holdout_rows[: args.expected_tasks] if args.expected_tasks != HOLDOUT_TOTAL else holdout_rows,
                arm_a=arm_a,
                arm_b=arm_b,
                judge_audit_clean=args.judge_audit_clean,
            )
            written = write_t5_report(report, args.out)
            print(json.dumps(written, indent=2, sort_keys=True, ensure_ascii=False))
            return 0
        raise T5Error(f"unknown command {args.command!r}")
    except (T5Error, P5T4PhaseLookError) as exc:
        print(f"P5_T4_T5_FAIL_CLOSED: {exc}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
