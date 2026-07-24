#!/usr/bin/env bash
# Formal C0→C15 Range-80 exact schedule. Fresh SFT only; never resume SR6 smoke.
set -euo pipefail

export REPO="${REPO:-/root/agentic-gov}"
cd "$REPO"

# Short name for vLLM IPC path limit.
TS="$(date -u +%m%d_%H%M%S)"
export RUN_NAME="${RUN_NAME:-c0c15_${TS}}"
export RUN_ROOT="${RUN_ROOT:-/root/autodl-tmp/agentic-gov-runs}"
export RUN_DIR="${RUN_DIR:-$RUN_ROOT/$RUN_NAME}"
export ART_DIR="${ART_DIR:-$RUN_DIR/.art}"
export ART_MODEL_NAME="${ART_MODEL_NAME:-agent-grpo-$RUN_NAME}"
export ART_PROJECT="${ART_PROJECT:-agentic-gov-phase6-grpo}"
export OUTPUT_PATH="${OUTPUT_PATH:-$RUN_DIR/summary.json}"
export TMPDIR="${TMPDIR:-/root/autodl-tmp/vt/$RUN_NAME}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$TMPDIR/triton}"

# Fail closed if ART dir already exists (prevents accidental smoke resume).
if [ -d "$ART_DIR" ]; then
  echo "REFUSING: ART_DIR already exists ($ART_DIR). Fresh SFT start requires empty run." >&2
  exit 2
fi
# Refuse any explicit smoke checkpoint path
if [ -n "${SMOKE_CHECKPOINT_PATH:-}" ] || [ -n "${RESUME_FROM_SMOKE:-}" ]; then
  echo "REFUSING: smoke checkpoint resume is forbidden for formal C0→C15" >&2
  exit 2
fi

mkdir -p "$RUN_DIR/logs" "$RUN_DIR/preflight" "$RUN_DIR/evidence" "$TMPDIR" "$TRITON_CACHE_DIR"

export EXACT_CANDIDATE_MANIFEST_PATH="${EXACT_CANDIDATE_MANIFEST_PATH:-$REPO/phase6/data/sr5_final_reward_v3_k8_cpu_training_readiness_preflight/range80_unique_candidate_skeleton.jsonl}"
export EXACT_CANDIDATE_MANIFEST_SHA256=ac4f21e7ab1fad10ec4960d1504b6d903772b6942a3c7b656f41c9f4fbce6191
export EXACT_MANIFEST_MODE=formal_c0_c15
export EXACT_FORMAL_SCHEDULE_PATH="${EXACT_FORMAL_SCHEDULE_PATH:-$REPO/phase6/artifacts/sr6_c0_c15_cpu_formal_preflight_20260724/range80_c0_c15_audit_schedule.jsonl}"
export EXACT_FORMAL_SCHEDULE_SHA256=337208c3c3921f95a822b17f008a5a2c05726138c2cd50621ed4c270f9983709
export EXACT_MANIFEST_STREAM1_TASK_DIR="${EXACT_MANIFEST_STREAM1_TASK_DIR:-/root/autodl-tmp/data/stream1_v1.0/stream1_final}"
export STREAM1_TASK_DIR="$EXACT_MANIFEST_STREAM1_TASK_DIR"
export EXACT_EXPOSURE_LEDGER_PATH="${EXACT_EXPOSURE_LEDGER_PATH:-$RUN_DIR/step_exposure_ledger.jsonl}"

export REWARD_FORMULA_VERSION=phase6_reward_v3_terminal_gated_outcome
export REWARD_V3_BINDING_ID=sr5-final-prepared-pool-k8-v3-r1
export REWARD_V3_CONFIG_SHA256=5482babb477eec3a03f5a97884bb1c49fed555a42bc195269ece0bfc9669aba9
export REWARD_V3_FREEZE_SHA256=a4d564a69c144c9dfd32f464c75ae9da99d6e58b93af2083b216a49cdd06b352
export PHASE6_REWARD_V3_RUNTIME_AUTHORIZATION=formal-range80-c0-c15-v1

export MERGED_AGENT="${MERGED_AGENT:-/root/autodl-tmp/checkpoints/agent_sft/qwen3_4b_lora_r128/merged_4b_ckpt720}"
export SIM_BASE="${SIM_BASE:-/root/autodl-tmp/models/modelscope/Qwen__Qwen3-4B}"
export SIM_TOKENIZER="${SIM_TOKENIZER:-/root/autodl-tmp/checkpoints/simulator_sft/qwen3_4b_lora_r64/checkpoint-2070}"
export SIM_LORA="${SIM_LORA:-/root/autodl-tmp/checkpoints/simulator_sft/qwen3_4b_lora_r64/checkpoint-2070}"

export TRAIN_STEPS=15
export GROUPS_PER_STEP=8
export GROUP_SIZE_K=8
export MAX_TRAIN_TASKS=80
export VAL_INTERVAL_STEPS=0
export MAX_VAL_TASKS=0
export MAX_TURNS=15
export AGENT_TEMP=1.0
export AGENT_TOP_P=0.95
export AGENT_MAX_TOKENS=1024
export AGENT_MAX_CONCURRENT_REQUESTS=64
export SIM_MAX_MODEL_LEN=8192
export SEED=20260609

export LR=1e-5
export LR_SCHEDULE=cosine_decay
export LR_START=1e-5
export LR_END=3e-6
export KL_PENALTY_COEF=0.08
export ART_ROLLOUT_WEIGHTS_MODE=merged

export LEARNABILITY_POOL_ENABLED=0
export VARIANCE_AWARE_SAMPLING=0
export PHASE6_F2_DESAT_SURFACE=0
export PHASE6_A4_RESIDUAL_ACCOUNTING=0
unset LEARNABILITY_V2_ROUTE_PATH || true
unset LEARNABILITY_SIDECAR_PATH || true

export PHASE6_GRAD_GUARD_ENABLED=1
export PHASE6_GRAD_GUARD_ROLLING_WINDOW=20
export PHASE6_GRAD_GUARD_MIN_HISTORY=3
export PHASE6_GRAD_GUARD_MULTIPLIER=10.0
export PHASE6_GRAD_GUARD_ABS_FLOOR=2.0
export PHASE6_GRAD_GUARD_SKIP_WARN_WINDOW=20
export PHASE6_GRAD_GUARD_SKIP_WARN_THRESHOLD=3

export PHASE6_TRAIN_FUSE_ENABLED=1
export PHASE6_FUSE_CALIBRATION_ENABLED=1
export PHASE6_FUSE_CALIBRATION_STEPS=10
export PHASE6_FUSE_FORMAT_FAILURE_THRESHOLD=0.05
export PHASE6_FUSE_HARD_VIOLATION_THRESHOLD=0.05
export PHASE6_FUSE_QUALITY_CONSECUTIVE_STEPS=2
export PHASE6_FUSE_PROBE_ENABLED=1
export PHASE6_FUSE_PROBE_TASK_COUNT=50
export PHASE6_FUSE_GRAD_NORM_MULTIPLIER=7.0
export PHASE6_FUSE_GRAD_NORM_ABS_FLOOR=2.0
export PHASE6_FUSE_GRAD_NORM_CONSECUTIVE_STEPS=2
export PHASE6_FUSE_GRAD_NORM_MIN_HISTORY=5
export PHASE6_FUSE_ENTROPY_MULTIPLIER=2.5
export PHASE6_FUSE_ENTROPY_ABS_FLOOR=0.8
export PHASE6_FUSE_ENTROPY_CONSECUTIVE_STEPS=2
export PHASE6_FUSE_ENTROPY_MIN_HISTORY=5
export PHASE6_FUSE_PROB_RATIO_MAX_THRESHOLD=4.0
export PHASE6_FUSE_CLIP_FRAC_HIGH_THRESHOLD=0.001

{
  echo "run_name=$RUN_NAME"
  echo "run_dir=$RUN_DIR"
  echo "mode=formal_c0_c15"
  echo "train_steps=$TRAIN_STEPS"
  echo "manifest_sha256=$EXACT_CANDIDATE_MANIFEST_SHA256"
  echo "schedule_sha256=$EXACT_FORMAL_SCHEDULE_SHA256"
  echo "binding_id=$REWARD_V3_BINDING_ID"
  echo "merged_agent=$MERGED_AGENT"
  echo "fresh_sft_only=1"
  echo "smoke_resume_forbidden=1"
  echo "started_at_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
} >"$RUN_DIR/preflight/launch_identity.env"

# Copy owner policy receipt into run evidence
cp -f "$REPO/phase6/artifacts/sr6_c0_c15_cpu_formal_preflight_20260724/owner_policy_receipt_range80_c0_c15.json" \
  "$RUN_DIR/preflight/owner_policy_receipt_range80_c0_c15.json"

export PYTHONPATH="$REPO/src:$REPO:${PYTHONPATH:-}"
export PYTHON_BIN="${PYTHON_BIN:-/root/autodl-tmp/src/OpenPipe-ART-main/.venv/bin/python}"
"$PYTHON_BIN" -m phase6.sr6_c0_range80_manifest_loader \
  --mode formal_c0_c15 \
  --manifest "$EXACT_CANDIDATE_MANIFEST_PATH" \
  --schedule "$EXACT_FORMAL_SCHEDULE_PATH" \
  --stream1-task-dir "$EXACT_MANIFEST_STREAM1_TASK_DIR" \
  --out "$RUN_DIR/preflight/dry_preflight.json"

nvidia-smi --query-gpu=index,name,uuid,memory.used,memory.total,utilization.gpu --format=csv \
  >"$RUN_DIR/preflight/gpu_before.csv"
"$PYTHON_BIN" - <<'PY'
import json, os, subprocess, time
from pathlib import Path
run_dir = Path(os.environ["RUN_DIR"])
raw = subprocess.check_output([
    "nvidia-smi",
    "--query-gpu=index,name,uuid,memory.used,memory.total,utilization.gpu",
    "--format=csv,noheader",
], text=True)
devices = []
for line in raw.strip().splitlines():
    parts = [p.strip() for p in line.split(",")]
    devices.append({
        "index": parts[0], "name": parts[1], "uuid": parts[2],
        "memory_used": parts[3], "memory_total": parts[4], "utilization_gpu": parts[5],
    })
    used = int(parts[3].split()[0])
    util = int(parts[5].split()[0])
    if used > 256 or util > 0:
        raise SystemExit(f"GPU not idle: {line}")
lease = {
    "lease_id": "formal-range80-c0-c15",
    "claimed_gpus": [0, 1],
    "devices": devices,
    "claimed_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "owner": "formal-c0-c15-cuda-agent",
    "fresh_sft_only": True,
}
(run_dir / "preflight" / "gpu_lease.json").write_text(json.dumps(lease, indent=2) + "\n")
print(json.dumps(lease, indent=2))
PY

export ART_SRC="${ART_SRC:-/root/autodl-tmp/src/OpenPipe-ART-main}"
export PATH="$ART_SRC/vllm_runtime/.venv/bin:$PATH"
export HF_HOME="${HF_HOME:-/root/autodl-tmp/hf-home}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME/transformers}"

exec bash "$REPO/scripts/phase6_full_grpo.sh"
