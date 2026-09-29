"""P5-T4 Phase D disposable 10-step GRPO smoke: schedule-derived exact manifest + runtime gate.

Phase D is the packet ladder's disposable mechanical smoke: 10 optimizer steps x
8 submitted groups x K=8 = **640 rollouts**, fresh ckpt720 start, no scientific
claim, no E-wave semantics.  It must run on the **historical ART train path**
(minloop_launcher MODE=train -> train_grpo), NOT the T3b dual-worker probe
topology used by Phase B/C.

This module is the thin T4 adapter over that historical path (CPU-only; no CUDA
is ever touched here):

1. ``build-manifest``: derives an exact candidate manifest from the **frozen T4
   schedule** steps 1..10 (via ``plan030_p5_t4_train_driver.groups_for_step``
   semantics) joined with the frozen membership ``tasks.jsonl``.  The manifest is
   written in exact step/slot order so the historical cyclic sampler maps ART
   train step N -> T4 schedule step N+1 exactly (80 scenarios -> 10 steps, no
   wraparound).  The file sha256 is deterministic (frozen inputs) and pinned in
   ``PHASE_D_MANIFEST_SHA256`` below; rebuilds drift-fail closed.
2. ``load-t4-phase-d``: loader used by the ``train_grpo`` exact-manifest branch
   (mode ``t4_phase_d``); re-verifies the pinned sha, the gradient predicate
   (``split == "train" AND may_enter_gradient == true``), per-step group counts
   and ordering, then emits ``RLTaskScenario`` in exact manifest order.
3. ``verify-gate``: CPU mirror of the reward-v3 runtime gate for the T4 Phase D
   surface (binding/config from the frozen T4 contract; manifest + schedule
   shas pinned here; phase-D runtime token).  The launcher runs it before any
   CUDA; minloop_launcher enforces the same surface at train start.

Frozen inputs (both sha-pinned by ``plan030_p5_t4_contract``): the 500-step
schedule ``plan030_p5_t4_schedule_v1`` and membership
``plan030_p5_t3b_members_v1/tasks.jsonl``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from phase6.art.rl_task_pool import RLTaskScenario
from phase6.plan030_p5_t4_contract import (
    GROUPS_PER_STEP,
    K,
    MEMBERSHIP_TASKS_SHA256,
    REPO_ROOT,
    REWARD_BINDING_ID,
    REWARD_CONFIG_SHA256,
)
from phase6.plan030_p5_t4_packet import verify_packet
from phase6.plan030_p5_t4_schedule import DEFAULT_OUT_DIR as SCHEDULE_OUT_DIR
from phase6.plan030_p5_t4_schedule import P5T4ScheduleError, verify_schedule
from phase6.plan030_p5_t4_train_driver import P5T4TrainDriverError

PHASE_D_STEPS = 10  # packet ladder: D | disposable 10-step GRPO smoke | 640
PHASE_D_GROUPS_PER_STEP = GROUPS_PER_STEP  # 8 (submitted groups per step)
PHASE_D_GROUP_SIZE_K = K  # 8
PHASE_D_ROLLOUTS = PHASE_D_STEPS * PHASE_D_GROUPS_PER_STEP * PHASE_D_GROUP_SIZE_K  # 640
PHASE_D_TOTAL_GROUPS = PHASE_D_STEPS * PHASE_D_GROUPS_PER_STEP  # 80

FREEZE_ID = "p5-t4-phase-d-manifest-v1"
EXACT_MANIFEST_MODE = "t4_phase_d"

# Phase-D reward-v3 runtime authorization token (owner-gated; distinct from the
# SR6 smoke/formal tokens so a T4 smoke can never masquerade as an SR6 surface).
T4_PHASE_D_V3_RUNTIME_TOKEN = "p5-t4-phase-d-disposable-10step-v1"

MANIFEST_FILENAME = "phase_d_exact_manifest.jsonl"
META_FILENAME = "phase_d_manifest_meta.json"

# Frozen schedule meta sha (phase6/data/plan030_p5_t4_schedule_v1/schedule_meta.json).
PHASE_D_SCHEDULE_SHA256 = (
    "4a333760b28f860d6167354f490e97f231230ee16016d498786b41d707aec849"
)

# Pinned sha of the deterministic Phase-D manifest built from the frozen
# schedule steps 1..10 + frozen membership (see build_phase_d_manifest).  Any
# regeneration of schedule/membership drifts this value and fails closed.
PHASE_D_MANIFEST_SHA256 = (
    "3b9125643cbee42ab55b077ce5e98b19034fdf1c007da56f418848c015d239ed"
)


class P5T4PhaseDError(RuntimeError):
    """Fail-closed Phase D adapter error."""


def _sha_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _canonical_line(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _file_sha256(path: Path) -> str:
    return _sha_bytes(path.read_bytes())


def _load_membership_by_task(membership_path: Path) -> dict[str, dict[str, Any]]:
    sha = _file_sha256(membership_path)
    if sha != MEMBERSHIP_TASKS_SHA256:
        raise P5T4PhaseDError(
            "membership tasks.jsonl sha drift: "
            f"got {sha}, want {MEMBERSHIP_TASKS_SHA256}"
        )
    out: dict[str, dict[str, Any]] = {}
    for line in membership_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        tid = str(row.get("task_id") or "")
        if not tid or tid in out:
            raise P5T4PhaseDError(f"membership task_id missing/duplicate: {tid!r}")
        out[tid] = row
    return out


def _load_schedule_steps(
    steps: int,
    *,
    schedule_dir: Path,
) -> list[dict[str, Any]]:
    """Return schedule rows for steps 1..``steps`` in exact (step, slot) order.

    Uses the same frozen schedule verification as the T4 train driver, then the
    same per-step grouping (``groups_for_step`` equivalent) so Phase D consumes
    schedule steps 1..10 exactly.
    """

    if not (1 <= steps <= 500):
        raise P5T4PhaseDError(f"steps must be in 1..500, got {steps}")
    try:
        meta = verify_schedule(out_dir=schedule_dir)
    except P5T4ScheduleError as exc:
        raise P5T4PhaseDError(f"schedule verification failed closed: {exc}") from exc
    if meta.get("schedule_sha256") != PHASE_D_SCHEDULE_SHA256:
        raise P5T4PhaseDError(
            "schedule meta sha drift: "
            f"got {meta.get('schedule_sha256')}, want {PHASE_D_SCHEDULE_SHA256}"
        )
    groups_path = schedule_dir / "schedule_groups.jsonl"
    rows: list[dict[str, Any]] = []
    for line in groups_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if int(row.get("step", 0)) <= steps:
            rows.append(row)
    rows.sort(key=lambda r: (int(r.get("step", 0)), int(r.get("slot", 0))))
    per_step: dict[int, int] = Counter(int(r.get("step", 0)) for r in rows)
    for step in range(1, steps + 1):
        if per_step.get(step) != PHASE_D_GROUPS_PER_STEP:
            raise P5T4PhaseDError(
                f"schedule step {step} has {per_step.get(step)} groups, "
                f"want {PHASE_D_GROUPS_PER_STEP}"
            )
    return rows


def build_phase_d_manifest(
    out_dir: Path,
    *,
    steps: int = PHASE_D_STEPS,
    membership_path: Path | None = None,
    schedule_dir: Path | None = None,
) -> dict[str, Any]:
    """Build the exact Phase-D manifest (frozen surface) and write it + meta.

    Manifest rows are the membership rows (which already satisfy
    ``RLTaskScenario.from_manifest_and_task`` field shape) enriched with
    ``phase_d_step/slot/role/band`` audit fields, written in exact schedule
    order.  The resulting file sha256 is deterministic and must equal the pinned
    ``PHASE_D_MANIFEST_SHA256``.
    """

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    schedule_dir = Path(schedule_dir) if schedule_dir is not None else SCHEDULE_OUT_DIR
    membership_path = (
        Path(membership_path)
        if membership_path is not None
        else REPO_ROOT / "phase6/data/plan030_p5_t3b_members_v1/tasks.jsonl"
    )
    verify_packet()  # fail closed if the packet is not intact
    membership = _load_membership_by_task(membership_path)
    rows = _load_schedule_steps(steps, schedule_dir=schedule_dir)

    manifest_rows: list[dict[str, Any]] = []
    seen_in_step: set[str] = set()
    current_step = 0
    for row in rows:
        step = int(row.get("step", 0))
        if step != current_step:
            current_step = step
            seen_in_step = set()
        tid = str(row.get("task_id") or "")
        if tid in seen_in_step:
            raise P5T4PhaseDError(f"duplicate task in schedule step {step}: {tid}")
        seen_in_step.add(tid)
        member = membership.get(tid)
        if member is None:
            raise P5T4PhaseDError(f"schedule task missing from membership: {tid}")
        if member.get("split") != "train":
            raise P5T4PhaseDError(
                f"schedule task not train split (gradient gate): {tid}"
            )
        if member.get("may_enter_gradient") is not True:
            raise P5T4PhaseDError(
                f"schedule task not gradient-eligible (may_enter_gradient): {tid}"
            )
        if not isinstance(member.get("task"), dict):
            raise P5T4PhaseDError(f"membership row lacks canonical task payload: {tid}")
        out_row = dict(member)
        out_row["phase_d_step"] = step
        out_row["phase_d_slot"] = int(row.get("slot", 0))
        out_row["phase_d_role"] = row.get("role")
        out_row["phase_d_band"] = row.get("band")
        manifest_rows.append(out_row)

    if len(manifest_rows) != PHASE_D_TOTAL_GROUPS:
        raise P5T4PhaseDError(
            f"manifest rows {len(manifest_rows)} != {PHASE_D_TOTAL_GROUPS}"
        )

    manifest_path = out_dir / MANIFEST_FILENAME
    body = "".join(_canonical_line(r) + "\n" for r in manifest_rows)
    manifest_path.write_text(body, encoding="utf-8")
    manifest_sha = _sha_bytes(body.encode("utf-8"))
    if manifest_sha != PHASE_D_MANIFEST_SHA256:
        raise P5T4PhaseDError(
            "Phase-D manifest sha drift (schedule/membership regenerated?): "
            f"got {manifest_sha}, want {PHASE_D_MANIFEST_SHA256}"
        )

    role_counts = Counter(r["phase_d_role"] for r in manifest_rows)
    band_counts = Counter(r["phase_d_band"] for r in manifest_rows)
    meta = {
        "freeze_id": FREEZE_ID,
        "mode": EXACT_MANIFEST_MODE,
        "steps": steps,
        "groups_per_step": PHASE_D_GROUPS_PER_STEP,
        "group_size_k": PHASE_D_GROUP_SIZE_K,
        "total_groups": len(manifest_rows),
        "total_rollouts": len(manifest_rows) * PHASE_D_GROUP_SIZE_K,
        "schedule_sha256": PHASE_D_SCHEDULE_SHA256,
        "membership_tasks_sha256": MEMBERSHIP_TASKS_SHA256,
        "manifest_sha256": manifest_sha,
        "manifest_path": str(manifest_path),
        "binding_id": REWARD_BINDING_ID,
        "config_sha256": REWARD_CONFIG_SHA256,
        "role_counts": dict(sorted(role_counts.items())),
        "band_counts": dict(sorted(band_counts.items())),
    }
    meta_path = out_dir / META_FILENAME
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return meta


@dataclass(frozen=True)
class PhaseDLoaded:
    """Loaded T4 Phase-D surface (mirrors the SR6 loader result shape)."""

    scenarios: list[RLTaskScenario]
    manifest_sha256: str
    binding_id: str
    config_sha256: str
    freeze_id: str
    train_steps: int
    groups_per_step: int
    group_size_k: int


def load_t4_phase_d_scenarios(manifest_path: Path) -> PhaseDLoaded:
    """Load the exact Phase-D manifest into order-preserving RLTaskScenarios.

    Re-verifies the pinned sha and the per-step ordering invariant: row index
    ``i`` belongs to schedule step ``i // groups_per_step + 1`` with slots
    ascending.  The historical cyclic sampler then maps ART step N -> schedule
    step N+1 exactly for a 10-step run (80 scenarios, no wraparound).
    """

    manifest_path = Path(manifest_path)
    if not manifest_path.is_file():
        raise P5T4PhaseDError(f"phase-D manifest missing: {manifest_path}")
    manifest_sha = _file_sha256(manifest_path)
    if manifest_sha != PHASE_D_MANIFEST_SHA256:
        raise P5T4PhaseDError(
            "phase-D manifest file sha mismatch: "
            f"got {manifest_sha}, want {PHASE_D_MANIFEST_SHA256}"
        )
    rows: list[dict[str, Any]] = []
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rows.append(json.loads(line))
    if len(rows) != PHASE_D_TOTAL_GROUPS:
        raise P5T4PhaseDError(
            f"phase-D manifest rows {len(rows)} != {PHASE_D_TOTAL_GROUPS}"
        )
    scenarios: list[RLTaskScenario] = []
    for idx, row in enumerate(rows):
        step = int(row.get("phase_d_step", 0))
        expected_step = idx // PHASE_D_GROUPS_PER_STEP + 1
        slot = int(row.get("phase_d_slot", -1))
        if step != expected_step or slot != idx % PHASE_D_GROUPS_PER_STEP:
            raise P5T4PhaseDError(
                f"phase-D manifest out of order at index {idx}: "
                f"step/slot {step}/{slot}, want {expected_step}/{idx % PHASE_D_GROUPS_PER_STEP}"
            )
        if row.get("split") != "train" or row.get("may_enter_gradient") is not True:
            raise P5T4PhaseDError(
                f"phase-D manifest gradient gate broken at index {idx}: {row.get('task_id')}"
            )
        task = row.get("task")
        if not isinstance(task, dict):
            raise P5T4PhaseDError(f"phase-D manifest missing task payload at index {idx}")
        scenarios.append(RLTaskScenario.from_manifest_and_task(row, task))
    return PhaseDLoaded(
        scenarios=scenarios,
        manifest_sha256=manifest_sha,
        binding_id=REWARD_BINDING_ID,
        config_sha256=REWARD_CONFIG_SHA256,
        freeze_id=FREEZE_ID,
        train_steps=PHASE_D_STEPS,
        groups_per_step=PHASE_D_GROUPS_PER_STEP,
        group_size_k=PHASE_D_GROUP_SIZE_K,
    )


def verify_phase_d_runtime_gate(env: dict[str, str] | None = None) -> dict[str, Any]:
    """CPU mirror of the reward-v3 gate for the T4 Phase-D surface.

    Env keys mirror minloop_launcher's ``_assert_v3_runtime_gate`` so the
    launcher and the live train start enforce exactly the same surface.
    """

    e = {k: v for k, v in (os.environ if env is None else env).items()}
    formula = e.get("REWARD_FORMULA_VERSION", "phase5_reward_v1")
    token = e.get("PHASE6_REWARD_V3_RUNTIME_AUTHORIZATION", "")
    binding_id = e.get("REWARD_V3_BINDING_ID", "")
    config_sha = e.get("REWARD_V3_CONFIG_SHA256", "")
    manifest_sha = e.get("EXACT_CANDIDATE_MANIFEST_SHA256", "")
    manifest_path = e.get("EXACT_CANDIDATE_MANIFEST_PATH", "")
    mode = e.get("EXACT_MANIFEST_MODE", "smoke").strip() or "smoke"
    schedule_sha = e.get("EXACT_FORMAL_SCHEDULE_SHA256", "")

    problems: list[str] = []
    if formula != "phase6_reward_v3_terminal_gated_outcome":
        problems.append(f"REWARD_FORMULA_VERSION={formula!r} != v3 terminal-gated")
    if mode != EXACT_MANIFEST_MODE:
        problems.append(f"EXACT_MANIFEST_MODE={mode!r} != {EXACT_MANIFEST_MODE!r}")
    if binding_id != REWARD_BINDING_ID:
        problems.append(f"REWARD_V3_BINDING_ID={binding_id!r} != {REWARD_BINDING_ID}")
    if config_sha != REWARD_CONFIG_SHA256:
        problems.append(f"REWARD_V3_CONFIG_SHA256={config_sha!r} != {REWARD_CONFIG_SHA256}")
    if manifest_sha != PHASE_D_MANIFEST_SHA256:
        problems.append(
            f"EXACT_CANDIDATE_MANIFEST_SHA256={manifest_sha!r} != pinned {PHASE_D_MANIFEST_SHA256}"
        )
    if not manifest_path.strip():
        problems.append("EXACT_CANDIDATE_MANIFEST_PATH empty")
    if schedule_sha != PHASE_D_SCHEDULE_SHA256:
        problems.append(
            f"EXACT_FORMAL_SCHEDULE_SHA256={schedule_sha!r} != pinned {PHASE_D_SCHEDULE_SHA256}"
        )
    if token != T4_PHASE_D_V3_RUNTIME_TOKEN:
        problems.append("PHASE6_REWARD_V3_RUNTIME_AUTHORIZATION missing/wrong T4 token")
    if problems:
        raise P5T4PhaseDError("Phase-D runtime gate refused: " + "; ".join(problems))
    return {
        "status": "PASS",
        "check": "plan030_p5_t4_phase_d_runtime_gate",
        "mode": mode,
        "binding_id": binding_id,
        "config_sha256": config_sha,
        "manifest_sha256": manifest_sha,
        "schedule_sha256": schedule_sha,
        "freeze_id": FREEZE_ID,
    }


def phase_d_env() -> dict[str, str]:
    """Single source of truth for the Phase-D env block (minus run-root paths)."""

    return {
        "TRAIN_STEPS": str(PHASE_D_STEPS),
        "GROUPS_PER_STEP": str(PHASE_D_GROUPS_PER_STEP),
        "GROUP_SIZE_K": str(PHASE_D_GROUP_SIZE_K),
        "MAX_TRAIN_TASKS": str(PHASE_D_TOTAL_GROUPS),
        "VAL_INTERVAL_STEPS": "0",
        "MAX_VAL_TASKS": "0",
        "DEDICATED": "1",
        "SIM_GPU_ID": "0",
        "SIM_GPU_UTIL": "0.30",
        "SIM_MAX_MODEL_LEN": "8192",
        "NLI_DEVICE": "cpu",
        "START_NLI_SERVICE": "1",
        "NLI_MICRO_BATCH_WINDOW_MS": "5",
        "NLI_MAX_BATCH_PAIRS": "128",
        "ART_ROLLOUT_WEIGHTS_MODE": "merged",
        "AGENT_VLLM_EXTRA_ENGINE_ARGS_JSON": '{"gpu_memory_utilization":0.70}',
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "MERGED_AGENT": "/root/autodl-tmp/checkpoints/agent_sft/qwen3_4b_lora_r128/merged_4b_ckpt720",
        "SIM_BASE": "/root/autodl-tmp/models/modelscope/Qwen__Qwen3-4B",
        "SIM_TOKENIZER": "/root/autodl-tmp/checkpoints/simulator_sft/qwen3_4b_lora_r64/checkpoint-2070",
        "SIM_LORA": "/root/autodl-tmp/checkpoints/simulator_sft/qwen3_4b_lora_r64/checkpoint-2070",
        "LR": "1e-5",
        "LR_SCHEDULE": "cosine_decay",
        "LR_START": "1e-5",
        "LR_END": "3e-6",
        "KL_PENALTY_COEF": "0.08",
        "SEED": "20260609",
        "INCLUDE_LORA_CONFIG": "1",
        "LORA_RANK": "128",
        "LORA_ALPHA": "64",
        "MAX_LORA_RANK": "128",
        "MAX_SEQ_LENGTH": "8192",
        "MAX_TURNS": "15",
        "AGENT_TEMP": "1.0",
        "AGENT_TOP_P": "0.95",
        "AGENT_MAX_TOKENS": "1024",
        "REWARD_FORMULA_VERSION": "phase6_reward_v3_terminal_gated_outcome",
        "REWARD_V3_BINDING_ID": REWARD_BINDING_ID,
        "REWARD_V3_CONFIG_SHA256": REWARD_CONFIG_SHA256,
        "PHASE6_REWARD_V3_RUNTIME_AUTHORIZATION": T4_PHASE_D_V3_RUNTIME_TOKEN,
        "EXACT_MANIFEST_MODE": EXACT_MANIFEST_MODE,
        "EXACT_CANDIDATE_MANIFEST_SHA256": PHASE_D_MANIFEST_SHA256,
        "EXACT_FORMAL_SCHEDULE_SHA256": PHASE_D_SCHEDULE_SHA256,
        "USE_ADJUDICATOR": "1",
        "AGENTIC_GOV_ADJUDICATOR_MODEL": "deepseek-v4-flash",
        "AGENT_MAX_CONCURRENT_REQUESTS": "64",
        "ADJUDICATOR_MAX_CONCURRENCY": "8",
        "REWARD_MAX_CONCURRENCY": "16",
        "LEARNABILITY_POOL_ENABLED": "0",
        "VARIANCE_AWARE_SAMPLING": "0",
        "PHASE6_F2_DESAT_SURFACE": "0",
        "PHASE6_A4_RESIDUAL_ACCOUNTING": "0",
        "PHASE6_GRAD_GUARD_ENABLED": "1",
        "PHASE6_TRAIN_FUSE_ENABLED": "1",
        "PHASE6_FUSE_CALIBRATION_ENABLED": "1",
        "PHASE6_FUSE_CALIBRATION_STEPS": "10",
        # Exact budget: base 10x8x8=640 episodes.  On-demand A-class quality
        # probes would spend beyond the ceiling, so probe is off for the
        # disposable smoke ("probe means pause" per expert consult §6.4).
        "PHASE6_FUSE_PROBE_ENABLED": "0",
        "PHASE6_FUSE_PROBE_TASK_COUNT": "50",
        "PHASE6_FUSE_FORMAT_FAILURE_THRESHOLD": "0.05",
        "PHASE6_FUSE_HARD_VIOLATION_THRESHOLD": "0.05",
        "PHASE6_FUSE_QUALITY_CONSECUTIVE_STEPS": "2",
        "PHASE6_FUSE_GRAD_NORM_MULTIPLIER": "7.0",
        "PHASE6_FUSE_GRAD_NORM_ABS_FLOOR": "2.0",
        "PHASE6_FUSE_GRAD_NORM_CONSECUTIVE_STEPS": "2",
        "PHASE6_FUSE_GRAD_NORM_MIN_HISTORY": "5",
        "PHASE6_FUSE_ENTROPY_MULTIPLIER": "2.5",
        "PHASE6_FUSE_ENTROPY_ABS_FLOOR": "0.8",
        "PHASE6_FUSE_ENTROPY_CONSECUTIVE_STEPS": "2",
        "PHASE6_FUSE_ENTROPY_MIN_HISTORY": "5",
        "PHASE6_FUSE_PROB_RATIO_MAX_THRESHOLD": "4.0",
        "PHASE6_FUSE_CLIP_FRAC_HIGH_THRESHOLD": "0.001",
        # Merged-mode NCCL cleanup policy (summary-first hard exit) — the
        # historical phase6_full_grpo.sh also sets these when merged is on.
        "PHASE6_SKIP_ART_CLOSE_ON_SUCCESS": "1",
        "PHASE6_MERGED_CLEANUP_GRACE_SECS": "5",
        "HANG_DUMP_SECS": "600",
    }


def _shell_quote(value: str) -> str:
    """Single-quote a value for shell sourcing (safe for JSON/embedded quotes)."""

    return "'" + value.replace("'", "'\\''") + "'"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="P5-T4 Phase D adapter (CPU-only; never touches CUDA)"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser("build-manifest", help="build exact Phase-D manifest from frozen surface")
    p_build.add_argument("--out-dir", type=Path, required=True)
    p_build.add_argument("--steps", type=int, default=PHASE_D_STEPS)
    p_build.add_argument("--membership-path", type=Path, default=None)
    p_build.add_argument("--schedule-dir", type=Path, default=None)

    p_load = sub.add_parser("load-check", help="verify + load the Phase-D manifest (CPU)")
    p_load.add_argument("--manifest", type=Path, required=True)

    p_gate = sub.add_parser("verify-gate", help="verify Phase-D runtime gate env surface")
    p_gate.add_argument("--env-file", type=Path, default=None, help="env file (KEY=VALUE lines)")

    p_env = sub.add_parser("print-env", help="print Phase-D env block (audit; no secrets)")

    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        if args.command == "build-manifest":
            meta = build_phase_d_manifest(
                args.out_dir,
                steps=args.steps,
                membership_path=args.membership_path,
                schedule_dir=args.schedule_dir,
            )
            print(json.dumps(meta, ensure_ascii=False, indent=2, sort_keys=True))
        elif args.command == "load-check":
            loaded = load_t4_phase_d_scenarios(args.manifest)
            print(
                json.dumps(
                    {
                        "status": "PASS",
                        "scenarios": len(loaded.scenarios),
                        "manifest_sha256": loaded.manifest_sha256,
                        "binding_id": loaded.binding_id,
                        "freeze_id": loaded.freeze_id,
                        "first_task": loaded.scenarios[0].task_id,
                        "last_task": loaded.scenarios[-1].task_id,
                    },
                    ensure_ascii=False,
                    indent=2,
                    sort_keys=True,
                )
            )
        elif args.command == "verify-gate":
            env: dict[str, str] = {}
            if args.env_file is not None:
                for line in args.env_file.read_text(encoding="utf-8").splitlines():
                    line = line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    key, _, value = line.partition("=")
                    env[key.strip()] = value.strip()
            report = verify_phase_d_runtime_gate(env)
            print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
        else:
            for key, value in sorted(phase_d_env().items()):
                print(f"export {key}={_shell_quote(value)}")
    except (P5T4PhaseDError, P5T4TrainDriverError) as exc:
        print(json.dumps({"status": "FAIL_CLOSED", "error": str(exc)}) + "\n")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
