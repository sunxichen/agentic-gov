"""P5-T4 Phase E3 continuation (ART steps 201–300): resume 0200, schedule 201–300.

E3 is the third formal training wave: resume the existing E1/E2 ART run
(checkpoint 0200 + optimizer/LR/RNG/sampler) and train 100 more optimizer
steps.  ART ``TRAIN_STEPS`` is the *lifetime* cap (300).  The exact
manifest is schedule steps 201–300 (800 groups × K=8 = 6400 base rollouts).
Cyclic mapping: ART step N → ``(N * 8) % 800`` on this 800-row list, so
ART step 200 (first E3 step) lands on schedule step 201, and ART step 299
(the last E3 step) lands on schedule step 300.  ART step 199 would wrap
onto the end of this 800-list; E3 never starts there.

Topology is unchanged from E1/E2: ART dedicated (GPU0 trainer+sim, GPU1 agent,
``ART_ROLLOUT_WEIGHTS_MODE=merged``).  Look@300 is a separate window and is
NOT launched from this adapter or its launcher.  ``HANG_DUMP_SECS=0`` is the
E3+ training default (Owner decision #4).

CPU-only: this module never touches CUDA.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from phase6.art.rl_task_pool import RLTaskScenario
from phase6.plan030_p5_t4_contract import (
    GROUPS_PER_STEP,
    MEMBERSHIP_TASKS_SHA256,
    REPO_ROOT,
    REWARD_BINDING_ID,
    REWARD_CONFIG_SHA256,
    K,
)
from phase6.plan030_p5_t4_packet import verify_packet
from phase6.plan030_p5_t4_phase_e1 import PHASE_E1_SCHEDULE_SHA256
from phase6.plan030_p5_t4_schedule import DEFAULT_OUT_DIR as SCHEDULE_OUT_DIR
from phase6.plan030_p5_t4_schedule import P5T4ScheduleError, verify_schedule

PHASE_E3_FIRST_STEP = 201
PHASE_E3_LAST_STEP = 300
PHASE_E3_WAVE_STEPS = 100
PHASE_E3_ART_TRAIN_STEPS = 300  # lifetime ART cap; resume from 0200
PHASE_E3_GROUPS_PER_STEP = GROUPS_PER_STEP  # 8
PHASE_E3_GROUP_SIZE_K = K  # 8
PHASE_E3_TOTAL_GROUPS = PHASE_E3_WAVE_STEPS * PHASE_E3_GROUPS_PER_STEP  # 800
PHASE_E3_ROLLOUTS = PHASE_E3_TOTAL_GROUPS * PHASE_E3_GROUP_SIZE_K  # 6400

FREEZE_ID = "p5-t4-phase-e3-manifest-v1"
EXACT_MANIFEST_MODE = "t4_phase_e3"
T4_PHASE_E3_V3_RUNTIME_TOKEN = "p5-t4-phase-e3-wave-steps-201-300-v1"

MANIFEST_FILENAME = "phase_e3_exact_manifest.jsonl"
META_FILENAME = "phase_e3_manifest_meta.json"

PHASE_E3_SCHEDULE_SHA256 = PHASE_E1_SCHEDULE_SHA256

# Pinned after the first deterministic build (see tests / build-manifest).
PHASE_E3_MANIFEST_SHA256 = (
    "ca8b3db3785043de2246836d0aa7212d9f874aef43926f6ae57ac377facf7411"
)

E1_RUN_ROOT = "/root/autodl-tmp/agentic-gov-runs/p5-t4/2e3d16996f38-20260812T161331Z"
E1_ART_MODEL_NAME = "agent-grpo-p5t4e1-2e3d16996f38-20260812T161331Z"
E1_RUN_NAME = "2e3d16996f38-20260812T161331Z"


class P5T4PhaseE3Error(RuntimeError):
    """Fail-closed Phase E3 adapter error."""


def _sha_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _canonical_line(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _file_sha256(path: Path) -> str:
    return _sha_bytes(path.read_bytes())


def _load_membership_by_task(membership_path: Path) -> dict[str, dict[str, Any]]:
    sha = _file_sha256(membership_path)
    if sha != MEMBERSHIP_TASKS_SHA256:
        raise P5T4PhaseE3Error(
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
            raise P5T4PhaseE3Error(f"membership task_id missing/duplicate: {tid!r}")
        out[tid] = row
    return out


def _load_schedule_step_range(
    *,
    first: int,
    last: int,
    schedule_dir: Path,
) -> list[dict[str, Any]]:
    if not (1 <= first <= last <= 500):
        raise P5T4PhaseE3Error(f"invalid step range {first}..{last}")
    try:
        meta = verify_schedule(out_dir=schedule_dir)
    except P5T4ScheduleError as exc:
        raise P5T4PhaseE3Error(f"schedule verification failed closed: {exc}") from exc
    if meta.get("schedule_sha256") != PHASE_E3_SCHEDULE_SHA256:
        raise P5T4PhaseE3Error(
            "schedule meta sha drift: "
            f"got {meta.get('schedule_sha256')}, want {PHASE_E3_SCHEDULE_SHA256}"
        )
    groups_path = schedule_dir / "schedule_groups.jsonl"
    rows: list[dict[str, Any]] = []
    for line in groups_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        step = int(row.get("step", 0))
        if first <= step <= last:
            rows.append(row)
    rows.sort(key=lambda r: (int(r.get("step", 0)), int(r.get("slot", 0))))
    per_step: dict[int, int] = Counter(int(r.get("step", 0)) for r in rows)
    for step in range(first, last + 1):
        if per_step.get(step) != PHASE_E3_GROUPS_PER_STEP:
            raise P5T4PhaseE3Error(
                f"schedule step {step} has {per_step.get(step)} groups, "
                f"want {PHASE_E3_GROUPS_PER_STEP}"
            )
    return rows


def build_phase_e3_manifest(
    out_dir: Path,
    *,
    membership_path: Path | None = None,
    schedule_dir: Path | None = None,
) -> dict[str, Any]:
    """Build the exact Phase-E3 manifest (schedule 201–300) and write it + meta."""

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    schedule_dir = Path(schedule_dir) if schedule_dir is not None else SCHEDULE_OUT_DIR
    membership_path = (
        Path(membership_path)
        if membership_path is not None
        else REPO_ROOT / "phase6/data/plan030_p5_t3b_members_v1/tasks.jsonl"
    )
    verify_packet()
    membership = _load_membership_by_task(membership_path)
    rows = _load_schedule_step_range(
        first=PHASE_E3_FIRST_STEP,
        last=PHASE_E3_LAST_STEP,
        schedule_dir=schedule_dir,
    )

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
            raise P5T4PhaseE3Error(f"duplicate task in schedule step {step}: {tid}")
        seen_in_step.add(tid)
        member = membership.get(tid)
        if member is None:
            raise P5T4PhaseE3Error(f"schedule task missing from membership: {tid}")
        if member.get("split") != "train":
            raise P5T4PhaseE3Error(f"schedule task not train split: {tid}")
        if member.get("may_enter_gradient") is not True:
            raise P5T4PhaseE3Error(f"schedule task not gradient-eligible: {tid}")
        if not isinstance(member.get("task"), dict):
            raise P5T4PhaseE3Error(f"membership row lacks canonical task payload: {tid}")
        out_row = dict(member)
        out_row["phase_e3_step"] = step
        out_row["phase_e3_slot"] = int(row.get("slot", 0))
        out_row["phase_e3_role"] = row.get("role")
        out_row["phase_e3_band"] = row.get("band")
        manifest_rows.append(out_row)

    if len(manifest_rows) != PHASE_E3_TOTAL_GROUPS:
        raise P5T4PhaseE3Error(
            f"manifest rows {len(manifest_rows)} != {PHASE_E3_TOTAL_GROUPS}"
        )

    manifest_path = out_dir / MANIFEST_FILENAME
    body = "".join(_canonical_line(r) + "\n" for r in manifest_rows)
    manifest_path.write_text(body, encoding="utf-8")
    manifest_sha = _sha_bytes(body.encode("utf-8"))
    if PHASE_E3_MANIFEST_SHA256 != "0" * 64 and manifest_sha != PHASE_E3_MANIFEST_SHA256:
        raise P5T4PhaseE3Error(
            "Phase-E3 manifest sha drift: "
            f"got {manifest_sha}, want {PHASE_E3_MANIFEST_SHA256}"
        )

    role_counts = Counter(r["phase_e3_role"] for r in manifest_rows)
    band_counts = Counter(r["phase_e3_band"] for r in manifest_rows)
    meta = {
        "freeze_id": FREEZE_ID,
        "mode": EXACT_MANIFEST_MODE,
        "first_step": PHASE_E3_FIRST_STEP,
        "last_step": PHASE_E3_LAST_STEP,
        "art_train_steps": PHASE_E3_ART_TRAIN_STEPS,
        "groups_per_step": PHASE_E3_GROUPS_PER_STEP,
        "group_size_k": PHASE_E3_GROUP_SIZE_K,
        "total_groups": len(manifest_rows),
        "total_rollouts": len(manifest_rows) * PHASE_E3_GROUP_SIZE_K,
        "schedule_sha256": PHASE_E3_SCHEDULE_SHA256,
        "membership_tasks_sha256": MEMBERSHIP_TASKS_SHA256,
        "manifest_sha256": manifest_sha,
        "manifest_path": str(manifest_path),
        "binding_id": REWARD_BINDING_ID,
        "config_sha256": REWARD_CONFIG_SHA256,
        "role_counts": dict(sorted(role_counts.items())),
        "band_counts": dict(sorted(band_counts.items())),
        "prior_phase": "E2",
        "resume_from": "ART_0200",
        "scientific_wave": True,
        "step_range": "201-300",
    }
    (out_dir / META_FILENAME).write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return meta


@dataclass(frozen=True)
class PhaseE3Loaded:
    scenarios: list[RLTaskScenario]
    manifest_sha256: str
    binding_id: str
    config_sha256: str
    freeze_id: str
    train_steps: int
    groups_per_step: int
    group_size_k: int


def load_t4_phase_e3_scenarios(manifest_path: Path) -> PhaseE3Loaded:
    manifest_path = Path(manifest_path)
    if not manifest_path.is_file():
        raise P5T4PhaseE3Error(f"phase-E3 manifest missing: {manifest_path}")
    manifest_sha = _file_sha256(manifest_path)
    if PHASE_E3_MANIFEST_SHA256 != "0" * 64 and manifest_sha != PHASE_E3_MANIFEST_SHA256:
        raise P5T4PhaseE3Error(
            "phase-E3 manifest file sha mismatch: "
            f"got {manifest_sha}, want {PHASE_E3_MANIFEST_SHA256}"
        )
    rows: list[dict[str, Any]] = []
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rows.append(json.loads(line))
    if len(rows) != PHASE_E3_TOTAL_GROUPS:
        raise P5T4PhaseE3Error(
            f"phase-E3 manifest rows {len(rows)} != {PHASE_E3_TOTAL_GROUPS}"
        )
    scenarios: list[RLTaskScenario] = []
    for idx, row in enumerate(rows):
        step = int(row.get("phase_e3_step", 0))
        expected_step = PHASE_E3_FIRST_STEP + idx // PHASE_E3_GROUPS_PER_STEP
        slot = int(row.get("phase_e3_slot", -1))
        if step != expected_step or slot != idx % PHASE_E3_GROUPS_PER_STEP:
            raise P5T4PhaseE3Error(
                f"phase-E3 manifest out of order at index {idx}: "
                f"step/slot {step}/{slot}, want {expected_step}/{idx % PHASE_E3_GROUPS_PER_STEP}"
            )
        if row.get("split") != "train" or row.get("may_enter_gradient") is not True:
            raise P5T4PhaseE3Error(
                f"phase-E3 manifest gradient gate broken at index {idx}: {row.get('task_id')}"
            )
        task = row.get("task")
        if not isinstance(task, dict):
            raise P5T4PhaseE3Error(f"phase-E3 manifest missing task payload at index {idx}")
        scenarios.append(RLTaskScenario.from_manifest_and_task(row, task))
    return PhaseE3Loaded(
        scenarios=scenarios,
        manifest_sha256=manifest_sha,
        binding_id=REWARD_BINDING_ID,
        config_sha256=REWARD_CONFIG_SHA256,
        freeze_id=FREEZE_ID,
        train_steps=PHASE_E3_ART_TRAIN_STEPS,
        groups_per_step=PHASE_E3_GROUPS_PER_STEP,
        group_size_k=PHASE_E3_GROUP_SIZE_K,
    )


def verify_phase_e3_runtime_gate(env: dict[str, str] | None = None) -> dict[str, Any]:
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
    if PHASE_E3_MANIFEST_SHA256 != "0" * 64 and manifest_sha != PHASE_E3_MANIFEST_SHA256:
        problems.append(
            f"EXACT_CANDIDATE_MANIFEST_SHA256={manifest_sha!r} != pinned {PHASE_E3_MANIFEST_SHA256}"
        )
    if not manifest_path.strip():
        problems.append("EXACT_CANDIDATE_MANIFEST_PATH empty")
    if schedule_sha != PHASE_E3_SCHEDULE_SHA256:
        problems.append(
            f"EXACT_FORMAL_SCHEDULE_SHA256={schedule_sha!r} != {PHASE_E3_SCHEDULE_SHA256}"
        )
    if token != T4_PHASE_E3_V3_RUNTIME_TOKEN:
        problems.append("PHASE6_REWARD_V3_RUNTIME_AUTHORIZATION missing/wrong T4 E3 token")
    if problems:
        raise P5T4PhaseE3Error("Phase-E3 runtime gate refused: " + "; ".join(problems))
    return {
        "status": "PASS",
        "check": "plan030_p5_t4_phase_e3_runtime_gate",
        "mode": mode,
        "binding_id": binding_id,
        "config_sha256": config_sha,
        "manifest_sha256": manifest_sha,
        "schedule_sha256": schedule_sha,
        "freeze_id": FREEZE_ID,
    }


def phase_e3_env() -> dict[str, str]:
    """Single source of truth for the Phase-E3 env block (minus run-root paths)."""

    return {
        "TRAIN_STEPS": str(PHASE_E3_ART_TRAIN_STEPS),
        "GROUPS_PER_STEP": str(PHASE_E3_GROUPS_PER_STEP),
        "GROUP_SIZE_K": str(PHASE_E3_GROUP_SIZE_K),
        "MAX_TRAIN_TASKS": str(PHASE_E3_TOTAL_GROUPS),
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
        "PHASE6_REWARD_V3_RUNTIME_AUTHORIZATION": T4_PHASE_E3_V3_RUNTIME_TOKEN,
        "EXACT_MANIFEST_MODE": EXACT_MANIFEST_MODE,
        "EXACT_CANDIDATE_MANIFEST_SHA256": PHASE_E3_MANIFEST_SHA256,
        "EXACT_FORMAL_SCHEDULE_SHA256": PHASE_E3_SCHEDULE_SHA256,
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
        "PHASE6_FUSE_PROBE_ENABLED": "1",
        "PHASE6_FUSE_PROBE_TASK_COUNT": "60",
        "PHASE6_FUSE_PROBE_FORMAT_FAILURE_THRESHOLD": "0.116",
        "PHASE6_FUSE_PROBE_HARD_VIOLATION_THRESHOLD": "0.116",
        "PHASE6_FUSE_FORMAT_FAILURE_THRESHOLD": "0.05",
        "PHASE6_FUSE_HARD_VIOLATION_THRESHOLD": "0.05",
        "PHASE6_FUSE_QUALITY_CONSECUTIVE_STEPS": "1000000",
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
        "PHASE6_SKIP_ART_CLOSE_ON_SUCCESS": "1",
        "PHASE6_MERGED_CLEANUP_GRACE_SECS": "5",
        # Owner decision #4: HANG_DUMP_SECS=0 is the E3+ training default.
        # Do not silently restore 600.
        "HANG_DUMP_SECS": "0",
    }


def _shell_quote(value: str) -> str:
    return "'" + value.replace("'", "'\\''") + "'"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="P5-T4 Phase E3 adapter (CPU-only; never touches CUDA)"
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p_build = sub.add_parser("build-manifest", help="build exact Phase-E3 manifest")
    p_build.add_argument("--out-dir", type=Path, required=True)
    p_build.add_argument("--membership-path", type=Path, default=None)
    p_build.add_argument("--schedule-dir", type=Path, default=None)
    p_load = sub.add_parser("load-check", help="verify + load the Phase-E3 manifest (CPU)")
    p_load.add_argument("--manifest", type=Path, required=True)
    p_gate = sub.add_parser("verify-gate", help="verify Phase-E3 runtime gate env surface")
    p_gate.add_argument("--env-file", type=Path, default=None)
    sub.add_parser("print-env", help="print Phase-E3 env block (audit; no secrets)")
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        if args.command == "build-manifest":
            meta = build_phase_e3_manifest(
                args.out_dir,
                membership_path=args.membership_path,
                schedule_dir=args.schedule_dir,
            )
            print(json.dumps(meta, ensure_ascii=False, indent=2, sort_keys=True))
        elif args.command == "load-check":
            loaded = load_t4_phase_e3_scenarios(args.manifest)
            print(
                json.dumps(
                    {
                        "status": "PASS",
                        "scenarios": len(loaded.scenarios),
                        "manifest_sha256": loaded.manifest_sha256,
                        "binding_id": loaded.binding_id,
                    },
                    indent=2,
                    sort_keys=True,
                )
            )
        elif args.command == "verify-gate":
            env = None
            if args.env_file is not None:
                env = {}
                for line in Path(args.env_file).read_text(encoding="utf-8").splitlines():
                    line = line.strip()
                    if line.startswith("export "):
                        line = line[len("export ") :]
                    if "=" not in line:
                        continue
                    key, _, val = line.partition("=")
                    env[key] = val.strip().strip("'\"")
            print(json.dumps(verify_phase_e3_runtime_gate(env), indent=2, sort_keys=True))
        elif args.command == "print-env":
            for key, value in phase_e3_env().items():
                print(f"export {key}={_shell_quote(value)}")
        return 0
    except P5T4PhaseE3Error as exc:
        print(f"P5_T4_E3_FAIL_CLOSED: {exc}", flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
