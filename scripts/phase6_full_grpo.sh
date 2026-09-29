#!/usr/bin/env bash
# Phase 6 full GRPO training run (data-disk artifacts + resume-safe).
#
# Base config from handoff-phase6-full-grpo-launch-monitor-autodl-20260622.md.
# All bulky artifacts (logs, checkpoints, ART state, W&B, caches) live under
# /root/autodl-tmp. Resume by passing the same RUN_DIR / RUN_NAME / ART_MODEL_NAME;
# this script never deletes RUN_DIR, ART_DIR, checkpoints, wandb, or the
# adjudicator cache.

set -euo pipefail

export REPO="${REPO:-/root/agentic-gov}"
cd "$REPO"
export PYTHONPATH="$REPO/src:$REPO:${PYTHONPATH:-}"
export PYTHON_BIN="${PYTHON_BIN:-/root/autodl-tmp/src/OpenPipe-ART-main/.venv/bin/python}"
export ART_SRC="${ART_SRC:-/root/autodl-tmp/src/OpenPipe-ART-main}"

export DATA_ROOT="${DATA_ROOT:-/root/autodl-tmp/agentic-gov-runs}"
export RUN_NAME="${RUN_NAME:-phase6_full_grpo_$(date +%Y%m%d_%H%M%S)}"
export RUN_DIR="${RUN_DIR:-$DATA_ROOT/$RUN_NAME}"
export ART_DIR="${ART_DIR:-$RUN_DIR/.art}"
export OUTPUT_PATH="${OUTPUT_PATH:-$RUN_DIR/summary.json}"
export AGENT_VLLM_LOG_PATH="${AGENT_VLLM_LOG_PATH:-$RUN_DIR/logs/agent_vllm_server.log}"

mkdir -p "$RUN_DIR" "$RUN_DIR/logs" "$RUN_DIR/tmp" "$RUN_DIR/wandb" "$RUN_DIR/triton_cache"
mkdir -p "$REPO/phase6/runs"
ln -sfn "$RUN_DIR" "$REPO/phase6/runs/$RUN_NAME"

export WANDB_DIR="${WANDB_DIR:-$RUN_DIR/wandb}"
export TMPDIR="${TMPDIR:-$RUN_DIR/tmp}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$RUN_DIR/triton_cache}"
export HF_HOME="${HF_HOME:-/root/autodl-tmp/hf-home}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME/transformers}"

# --- load .env (DeepSeek key, WANDB) without printing it ---
set -a
# shellcheck disable=SC1091
[ -f "$REPO/.env" ] && source "$REPO/.env"
set +a

# Agent seed (accepted merged SFT) + simulator (frozen Qwen3-4B + Phase4 LoRA)
export MERGED_AGENT="${MERGED_AGENT:-/root/autodl-tmp/checkpoints/agent_sft/qwen3_4b_lora_r128/merged_4b_ckpt720}"
export SIM_BASE="${SIM_BASE:-/root/autodl-tmp/models/modelscope/Qwen__Qwen3-4B}"
export SIM_TOKENIZER="${SIM_TOKENIZER:-/root/autodl-tmp/models/modelscope/Qwen__Qwen3-4B}"
export SIM_LORA="${SIM_LORA:-/root/autodl-tmp/checkpoints/simulator_sft/qwen3_4b_lora_r64/checkpoint-2070}"

# --- full training config ---
export MODE=train
export TRAIN_STEPS="${TRAIN_STEPS:-200}"
export GROUP_SIZE_K="${GROUP_SIZE_K:-8}"
export GROUPS_PER_STEP="${GROUPS_PER_STEP:-8}"
export LR="${LR:-1e-5}"
export LR_SCHEDULE="${LR_SCHEDULE:-constant}"
export LR_START="${LR_START:-}"
export LR_END="${LR_END:-}"
export VAL_INTERVAL_STEPS="${VAL_INTERVAL_STEPS:-10}"
export VAL_GROUPS_PER_STEP="${VAL_GROUPS_PER_STEP:-199}"
export SEED="${SEED:-20260609}"
export TASK_TYPE="${TASK_TYPE:-all}"
export STREAM1="${STREAM1:-/root/autodl-tmp/data/stream1_v1.0}"
# 200 steps x 8 groups = 1600 scenario groups. Setting MAX_TRAIN_TASKS=1600
# triggers pair-aware stratified sampling over the full 3641-row train split.
export MAX_TRAIN_TASKS="${MAX_TRAIN_TASKS:-1600}"
export LOAN_ESCALATE_MIN_FRACTION="${LOAN_ESCALATE_MIN_FRACTION:-0}"
export MAX_VAL_TASKS="${MAX_VAL_TASKS:-}"

# --- GPU topology (defaults: 2x48G CUDA server, smoke s4bsmoke_130246) ---
# trainer+simulator=GPU0, agent inference=GPU1, batched NLI=GPU1 (not CPU, not invalid GPU2).
# Override SIM_GPU_ID/NLI_GPU_ID for 3-GPU boxes.
export DEDICATED=1
export SIM_BACKEND=http
export SIM_GPU_ID="${SIM_GPU_ID:-0}"
export SIM_GPU_UTIL="${SIM_GPU_UTIL:-0.3}"
export SIM_MAX_MODEL_LEN="${SIM_MAX_MODEL_LEN:-4096}"
export SIM_SERVER_READY_TIMEOUT="${SIM_SERVER_READY_TIMEOUT:-600}"
export NLI_GPU_ID="${NLI_GPU_ID:-1}"
export NLI_DEVICE="${NLI_DEVICE:-cuda}"
export REWARD_MAX_CONCURRENCY="${REWARD_MAX_CONCURRENCY:-16}"
if [ -z "${AGENT_VLLM_EXTRA_ENGINE_ARGS_JSON:-}" ]; then
  export AGENT_VLLM_EXTRA_ENGINE_ARGS_JSON='{"gpu_memory_utilization":0.70}'
fi
export NLI_HOST="${NLI_HOST:-127.0.0.1}"
export NLI_PORT="${NLI_PORT:-8097}"
if [ -n "${NLI_ENDPOINT:-}" ]; then
  export START_NLI_SERVICE="${START_NLI_SERVICE:-0}"
else
  export START_NLI_SERVICE="${START_NLI_SERVICE:-1}"
fi
export NLI_ENDPOINT="${NLI_ENDPOINT:-http://$NLI_HOST:$NLI_PORT}"
export NLI_MICRO_BATCH_WINDOW_MS="${NLI_MICRO_BATCH_WINDOW_MS:-5}"
export NLI_MAX_BATCH_PAIRS="${NLI_MAX_BATCH_PAIRS:-128}"
export NLI_SERVICE_READY_TIMEOUT="${NLI_SERVICE_READY_TIMEOUT:-600}"

# --- reward: full Phase 5 hybrid (local NLI + DeepSeek adjudicator) ---
export USE_ADJUDICATOR=1
export AGENTIC_GOV_ADJUDICATOR_MODEL="${AGENTIC_GOV_ADJUDICATOR_MODEL:-${ADJUDICATOR_MODEL:-deepseek-v4-flash}}"
export ADJUDICATOR_TIMEOUT="${ADJUDICATOR_TIMEOUT:-30}"
export ADJUDICATOR_REQUEST_RETRIES="${ADJUDICATOR_REQUEST_RETRIES:-3}"
export ADJUDICATOR_MAX_CONCURRENCY="${ADJUDICATOR_MAX_CONCURRENCY:-8}"
export ADJUDICATOR_CACHE_PATH="${ADJUDICATOR_CACHE_PATH:-$RUN_DIR/adjudicator_cache.json}"
export REWARD_FORMULA_VERSION="${REWARD_FORMULA_VERSION:-phase5_reward_v1}"

# --- Step 2 variance-aware sampler (default disabled / legacy behavior) ---
export VARIANCE_AWARE_SAMPLING="${VARIANCE_AWARE_SAMPLING:-0}"
export VARIANCE_AWARE_TARGET_FRACTION="${VARIANCE_AWARE_TARGET_FRACTION:-0.0}"
export VARIANCE_AWARE_BASELINE_MODE="${VARIANCE_AWARE_BASELINE_MODE:-natural}"
export VARIANCE_AWARE_BUCKET_WEIGHTS="${VARIANCE_AWARE_BUCKET_WEIGHTS:-}"
export VARIANCE_AWARE_BASELINE_EXCLUDED_BUCKETS="${VARIANCE_AWARE_BASELINE_EXCLUDED_BUCKETS:-}"
export VARIANCE_AWARE_BOUNDARY_CANARY_INTERVAL_STEPS="${VARIANCE_AWARE_BOUNDARY_CANARY_INTERVAL_STEPS:-0}"
export VARIANCE_AWARE_BOUNDARY_CANARY_BUCKETS="${VARIANCE_AWARE_BOUNDARY_CANARY_BUCKETS:-}"

# --- checkpoint / KL / rollout ---
export CHECKPOINT_CLEANUP_INTERVAL_STEPS="${CHECKPOINT_CLEANUP_INTERVAL_STEPS:-1}"
export CHECKPOINT_CLEANUP_METRIC="${CHECKPOINT_CLEANUP_METRIC:-val/strict_success}"
export KL_PENALTY_COEF="${KL_PENALTY_COEF:-0.04}"

# --- Tier 0 stability plumbing (ADR D7 tiered fuse + confirm-before-kill) ---
# Defaults: fuse disabled in legacy mode, but new tiered env vars are present
# so tier0 launchers can opt in without re-defining everything.
export PHASE6_TRAIN_FUSE_ENABLED="${PHASE6_TRAIN_FUSE_ENABLED:-0}"
# A-class: quality signals (only class with stop authority)
export PHASE6_FUSE_FORMAT_FAILURE_THRESHOLD="${PHASE6_FUSE_FORMAT_FAILURE_THRESHOLD:-0.05}"
export PHASE6_FUSE_HARD_VIOLATION_THRESHOLD="${PHASE6_FUSE_HARD_VIOLATION_THRESHOLD:-0.05}"
export PHASE6_FUSE_QUALITY_CONSECUTIVE_STEPS="${PHASE6_FUSE_QUALITY_CONSECUTIVE_STEPS:-2}"
# A-class probe (confirm-before-kill)
export PHASE6_FUSE_PROBE_ENABLED="${PHASE6_FUSE_PROBE_ENABLED:-1}"
export PHASE6_FUSE_PROBE_TASK_COUNT="${PHASE6_FUSE_PROBE_TASK_COUNT:-50}"
export PHASE6_FUSE_PROBE_COOLDOWN_STEPS="${PHASE6_FUSE_PROBE_COOLDOWN_STEPS:-3}"
# B-class: grad_norm / entropy (relative threshold, never stops directly)
export PHASE6_FUSE_GRAD_NORM_MULTIPLIER="${PHASE6_FUSE_GRAD_NORM_MULTIPLIER:-7.0}"
export PHASE6_FUSE_GRAD_NORM_ROLLING_WINDOW="${PHASE6_FUSE_GRAD_NORM_ROLLING_WINDOW:-20}"
export PHASE6_FUSE_GRAD_NORM_ABS_FLOOR="${PHASE6_FUSE_GRAD_NORM_ABS_FLOOR:-2.0}"
export PHASE6_FUSE_GRAD_NORM_CONSECUTIVE_STEPS="${PHASE6_FUSE_GRAD_NORM_CONSECUTIVE_STEPS:-2}"
export PHASE6_FUSE_GRAD_NORM_MIN_HISTORY="${PHASE6_FUSE_GRAD_NORM_MIN_HISTORY:-5}"
export PHASE6_FUSE_ENTROPY_MULTIPLIER="${PHASE6_FUSE_ENTROPY_MULTIPLIER:-2.5}"
export PHASE6_FUSE_ENTROPY_ROLLING_WINDOW="${PHASE6_FUSE_ENTROPY_ROLLING_WINDOW:-20}"
export PHASE6_FUSE_ENTROPY_ABS_FLOOR="${PHASE6_FUSE_ENTROPY_ABS_FLOOR:-0.8}"
export PHASE6_FUSE_ENTROPY_MIN_HISTORY="${PHASE6_FUSE_ENTROPY_MIN_HISTORY:-5}"
export PHASE6_FUSE_ENTROPY_CONSECUTIVE_STEPS="${PHASE6_FUSE_ENTROPY_CONSECUTIVE_STEPS:-2}"
# C-class: drift / numerical (hard fuse, unchanged)
export PHASE6_FUSE_PROB_RATIO_MAX_THRESHOLD="${PHASE6_FUSE_PROB_RATIO_MAX_THRESHOLD:-4.0}"
export PHASE6_FUSE_CLIP_FRAC_HIGH_THRESHOLD="${PHASE6_FUSE_CLIP_FRAC_HIGH_THRESHOLD:-0.001}"
# D-class: calibration protocol
export PHASE6_FUSE_CALIBRATION_ENABLED="${PHASE6_FUSE_CALIBRATION_ENABLED:-0}"
export PHASE6_FUSE_CALIBRATION_STEPS="${PHASE6_FUSE_CALIBRATION_STEPS:-10}"
# Grad guard skip window telemetry
export PHASE6_GRAD_GUARD_SKIP_WARN_WINDOW="${PHASE6_GRAD_GUARD_SKIP_WARN_WINDOW:-20}"
export PHASE6_GRAD_GUARD_SKIP_WARN_THRESHOLD="${PHASE6_GRAD_GUARD_SKIP_WARN_THRESHOLD:-3}"
# Deprecated (kept for backward-compat, no longer used by new tiered fuse)
export PHASE6_FUSE_GRAD_NORM_THRESHOLD="${PHASE6_FUSE_GRAD_NORM_THRESHOLD:-2.0}"
export PHASE6_FUSE_QUALITY_HARD_MIN_STEP="${PHASE6_FUSE_QUALITY_HARD_MIN_STEP:-0}"
# Grad guard (skip step, unchanged)
export PHASE6_GRAD_GUARD_ENABLED="${PHASE6_GRAD_GUARD_ENABLED:-0}"
export PHASE6_GRAD_GUARD_ROLLING_WINDOW="${PHASE6_GRAD_GUARD_ROLLING_WINDOW:-20}"
export PHASE6_GRAD_GUARD_MIN_HISTORY="${PHASE6_GRAD_GUARD_MIN_HISTORY:-3}"
export PHASE6_GRAD_GUARD_MULTIPLIER="${PHASE6_GRAD_GUARD_MULTIPLIER:-10.0}"
export PHASE6_GRAD_GUARD_ABS_FLOOR="${PHASE6_GRAD_GUARD_ABS_FLOOR:-2.0}"

export MAX_TURNS="${MAX_TURNS:-8}"
export AGENT_MAX_TOKENS="${AGENT_MAX_TOKENS:-1024}"
export AGENT_MAX_CONCURRENT_REQUESTS="${AGENT_MAX_CONCURRENT_REQUESTS:-64}"
export ART_MODEL_NAME="${ART_MODEL_NAME:-agent-grpo-fullrun-$RUN_NAME}"
export ART_PROJECT="${ART_PROJECT:-agentic-gov-phase6-fullrun}"
export MAX_SEQ_LENGTH="${MAX_SEQ_LENGTH:-8192}"
export MAX_LORA_RANK="${MAX_LORA_RANK:-128}"
# Optional ART rollout serving mode override. Unset/empty keeps ART's default
# (currently LoRA serving); set ART_ROLLOUT_WEIGHTS_MODE=merged for strict
# merged-weight serving smoke tests.
if [ -n "${ART_ROLLOUT_WEIGHTS_MODE:-}" ]; then
  export ART_ROLLOUT_WEIGHTS_MODE
fi
# ART merged rollout serving can hang during post-success NCCL communicator
# destruction.  Keep LoRA on ART's normal close path, but default merged runs to
# a project-owned summary-first hard exit plus shell process-group cleanup.
ART_ROLLOUT_WEIGHTS_MODE_LC="${ART_ROLLOUT_WEIGHTS_MODE:-}"
ART_ROLLOUT_WEIGHTS_MODE_LC="${ART_ROLLOUT_WEIGHTS_MODE_LC,,}"
if [ "$ART_ROLLOUT_WEIGHTS_MODE_LC" = "merged" ] && [ -z "${PHASE6_SKIP_ART_CLOSE_ON_SUCCESS+x}" ]; then
  export PHASE6_SKIP_ART_CLOSE_ON_SUCCESS=1
fi
export PHASE6_MERGED_CLEANUP_GRACE_SECS="${PHASE6_MERGED_CLEANUP_GRACE_SECS:-5}"
export INCLUDE_LORA_CONFIG=1

# --- server compat ---
export UNSLOTH_DISABLE_STATISTICS=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export AGENTIC_GOV_DISABLE_PEFT_TORCHAO=1
export HANG_DUMP_SECS="${HANG_DUMP_SECS:-600}"

NLI_SERVICE_PID=""
cleanup() {
  if [ -n "${NLI_SERVICE_PID:-}" ] && kill -0 "$NLI_SERVICE_PID" >/dev/null 2>&1; then
    kill "$NLI_SERVICE_PID" >/dev/null 2>&1 || true
    wait "$NLI_SERVICE_PID" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT

# --- resume guard (never deletes; ART model.get_step() is source of truth) ---
if [ -d "$ART_DIR" ]; then
  echo "[resume] existing ART_DIR detected: $ART_DIR"
  echo "[resume] using ART_MODEL_NAME=$ART_MODEL_NAME"
  echo "[resume] training will continue from latest ART checkpoint/step"
fi

# --- persist exact config ---
{
  echo "RUN_NAME=$RUN_NAME"
  echo "RUN_DIR=$RUN_DIR"
  echo "ART_DIR=$ART_DIR"
  echo "ART_MODEL_NAME=$ART_MODEL_NAME"
  echo "ART_PROJECT=$ART_PROJECT"
  echo "AGENT_VLLM_LOG_PATH=$AGENT_VLLM_LOG_PATH"
  if [ -n "${AGENT_VLLM_EXTRA_ENGINE_ARGS_JSON:-}" ]; then
    echo "AGENT_VLLM_EXTRA_ENGINE_ARGS_JSON=$AGENT_VLLM_EXTRA_ENGINE_ARGS_JSON"
  fi
  echo "SEED=$SEED"
  echo "TRAIN_STEPS=$TRAIN_STEPS GROUPS_PER_STEP=$GROUPS_PER_STEP GROUP_SIZE_K=$GROUP_SIZE_K LR=$LR LR_SCHEDULE=$LR_SCHEDULE LR_START='${LR_START}' LR_END='${LR_END}'"
  echo "VAL_INTERVAL_STEPS=$VAL_INTERVAL_STEPS VAL_GROUPS_PER_STEP=$VAL_GROUPS_PER_STEP"
  echo "MAX_TRAIN_TASKS=$MAX_TRAIN_TASKS LOAN_ESCALATE_MIN_FRACTION=$LOAN_ESCALATE_MIN_FRACTION MAX_VAL_TASKS='${MAX_VAL_TASKS}' TASK_TYPE=$TASK_TYPE STREAM1=$STREAM1"
  echo "DEDICATED=$DEDICATED SIM_GPU_ID=$SIM_GPU_ID SIM_GPU_UTIL=$SIM_GPU_UTIL SIM_MAX_MODEL_LEN=$SIM_MAX_MODEL_LEN"
  echo "NLI_ENDPOINT=$NLI_ENDPOINT NLI_GPU_ID=$NLI_GPU_ID NLI_DEVICE=$NLI_DEVICE NLI_MICRO_BATCH_WINDOW_MS=$NLI_MICRO_BATCH_WINDOW_MS NLI_MAX_BATCH_PAIRS=$NLI_MAX_BATCH_PAIRS START_NLI_SERVICE=$START_NLI_SERVICE"
  echo "REWARD_MAX_CONCURRENCY=$REWARD_MAX_CONCURRENCY"
  echo "USE_ADJUDICATOR=$USE_ADJUDICATOR ADJUDICATOR_MODEL=$AGENTIC_GOV_ADJUDICATOR_MODEL ADJUDICATOR_MAX_CONCURRENCY=$ADJUDICATOR_MAX_CONCURRENCY ADJUDICATOR_CACHE_PATH=$ADJUDICATOR_CACHE_PATH"
  echo "REWARD_FORMULA_VERSION=$REWARD_FORMULA_VERSION"
  echo "VARIANCE_AWARE_SAMPLING=$VARIANCE_AWARE_SAMPLING VARIANCE_AWARE_TARGET_FRACTION=$VARIANCE_AWARE_TARGET_FRACTION VARIANCE_AWARE_BASELINE_MODE=$VARIANCE_AWARE_BASELINE_MODE"
  echo "VARIANCE_AWARE_BUCKET_WEIGHTS=$VARIANCE_AWARE_BUCKET_WEIGHTS"
  echo "VARIANCE_AWARE_BASELINE_EXCLUDED_BUCKETS=$VARIANCE_AWARE_BASELINE_EXCLUDED_BUCKETS"
  echo "VARIANCE_AWARE_BOUNDARY_CANARY_INTERVAL_STEPS=$VARIANCE_AWARE_BOUNDARY_CANARY_INTERVAL_STEPS VARIANCE_AWARE_BOUNDARY_CANARY_BUCKETS=$VARIANCE_AWARE_BOUNDARY_CANARY_BUCKETS"
  echo "KL_PENALTY_COEF=$KL_PENALTY_COEF"
  echo "PHASE6_TRAIN_FUSE_ENABLED=$PHASE6_TRAIN_FUSE_ENABLED PHASE6_FUSE_FORMAT_FAILURE_THRESHOLD=$PHASE6_FUSE_FORMAT_FAILURE_THRESHOLD PHASE6_FUSE_HARD_VIOLATION_THRESHOLD=$PHASE6_FUSE_HARD_VIOLATION_THRESHOLD PHASE6_FUSE_QUALITY_CONSECUTIVE_STEPS=$PHASE6_FUSE_QUALITY_CONSECUTIVE_STEPS"
  echo "PHASE6_FUSE_PROBE_ENABLED=$PHASE6_FUSE_PROBE_ENABLED PHASE6_FUSE_PROBE_TASK_COUNT=$PHASE6_FUSE_PROBE_TASK_COUNT"
  echo "PHASE6_FUSE_GRAD_NORM_MULTIPLIER=$PHASE6_FUSE_GRAD_NORM_MULTIPLIER PHASE6_FUSE_GRAD_NORM_ABS_FLOOR=$PHASE6_FUSE_GRAD_NORM_ABS_FLOOR PHASE6_FUSE_GRAD_NORM_CONSECUTIVE_STEPS=$PHASE6_FUSE_GRAD_NORM_CONSECUTIVE_STEPS PHASE6_FUSE_GRAD_NORM_MIN_HISTORY=$PHASE6_FUSE_GRAD_NORM_MIN_HISTORY"
  echo "PHASE6_FUSE_ENTROPY_MULTIPLIER=$PHASE6_FUSE_ENTROPY_MULTIPLIER PHASE6_FUSE_ENTROPY_ABS_FLOOR=$PHASE6_FUSE_ENTROPY_ABS_FLOOR PHASE6_FUSE_ENTROPY_CONSECUTIVE_STEPS=$PHASE6_FUSE_ENTROPY_CONSECUTIVE_STEPS PHASE6_FUSE_ENTROPY_MIN_HISTORY=$PHASE6_FUSE_ENTROPY_MIN_HISTORY"
  echo "PHASE6_FUSE_CALIBRATION_ENABLED=$PHASE6_FUSE_CALIBRATION_ENABLED PHASE6_FUSE_CALIBRATION_STEPS=$PHASE6_FUSE_CALIBRATION_STEPS"
  echo "PHASE6_FUSE_PROB_RATIO_MAX_THRESHOLD=$PHASE6_FUSE_PROB_RATIO_MAX_THRESHOLD PHASE6_FUSE_CLIP_FRAC_HIGH_THRESHOLD=$PHASE6_FUSE_CLIP_FRAC_HIGH_THRESHOLD"
  echo "PHASE6_GRAD_GUARD_ENABLED=$PHASE6_GRAD_GUARD_ENABLED PHASE6_GRAD_GUARD_ROLLING_WINDOW=$PHASE6_GRAD_GUARD_ROLLING_WINDOW PHASE6_GRAD_GUARD_MIN_HISTORY=$PHASE6_GRAD_GUARD_MIN_HISTORY PHASE6_GRAD_GUARD_MULTIPLIER=$PHASE6_GRAD_GUARD_MULTIPLIER PHASE6_GRAD_GUARD_ABS_FLOOR=$PHASE6_GRAD_GUARD_ABS_FLOOR"
  echo "PHASE6_GRAD_GUARD_SKIP_WARN_WINDOW=$PHASE6_GRAD_GUARD_SKIP_WARN_WINDOW PHASE6_GRAD_GUARD_SKIP_WARN_THRESHOLD=$PHASE6_GRAD_GUARD_SKIP_WARN_THRESHOLD"
  echo "MAX_TURNS=$MAX_TURNS AGENT_MAX_TOKENS=$AGENT_MAX_TOKENS AGENT_MAX_CONCURRENT_REQUESTS=$AGENT_MAX_CONCURRENT_REQUESTS"
  echo "MAX_SEQ_LENGTH=$MAX_SEQ_LENGTH MAX_LORA_RANK=$MAX_LORA_RANK"
  if [ -n "${ART_ROLLOUT_WEIGHTS_MODE:-}" ]; then
    echo "ART_ROLLOUT_WEIGHTS_MODE=$ART_ROLLOUT_WEIGHTS_MODE"
  fi
  if [ -n "${PHASE6_SKIP_ART_CLOSE_ON_SUCCESS:-}" ]; then
    echo "PHASE6_SKIP_ART_CLOSE_ON_SUCCESS=$PHASE6_SKIP_ART_CLOSE_ON_SUCCESS PHASE6_MERGED_CLEANUP_GRACE_SECS=$PHASE6_MERGED_CLEANUP_GRACE_SECS"
  fi
  echo "CHECKPOINT_CLEANUP_INTERVAL_STEPS=$CHECKPOINT_CLEANUP_INTERVAL_STEPS CHECKPOINT_CLEANUP_METRIC=$CHECKPOINT_CLEANUP_METRIC"
  echo "WANDB_DIR=$WANDB_DIR TMPDIR=$TMPDIR TRITON_CACHE_DIR=$TRITON_CACHE_DIR"
  echo "HF_HOME=$HF_HOME TRANSFORMERS_CACHE=$TRANSFORMERS_CACHE"
} | tee "$RUN_DIR/config.env"

cat <<EOF
=== Phase 6 FULL GRPO run ===
RUN_DIR=$RUN_DIR
ART_MODEL_NAME=$ART_MODEL_NAME
AGENT_VLLM_LOG_PATH=$AGENT_VLLM_LOG_PATH
TRAIN_STEPS=$TRAIN_STEPS GROUPS_PER_STEP=$GROUPS_PER_STEP GROUP_SIZE_K=$GROUP_SIZE_K LR=$LR LR_SCHEDULE=$LR_SCHEDULE LR_START='${LR_START}' LR_END='${LR_END}'
VAL_INTERVAL_STEPS=$VAL_INTERVAL_STEPS VAL_GROUPS_PER_STEP=$VAL_GROUPS_PER_STEP MAX_TRAIN_TASKS=$MAX_TRAIN_TASKS LOAN_ESCALATE_MIN_FRACTION=$LOAN_ESCALATE_MIN_FRACTION
DEDICATED=$DEDICATED SIM_GPU_ID=$SIM_GPU_ID SIM_GPU_UTIL=$SIM_GPU_UTIL NLI_ENDPOINT=$NLI_ENDPOINT NLI_GPU_ID=$NLI_GPU_ID NLI_DEVICE=$NLI_DEVICE REWARD_MAX_CONCURRENCY=$REWARD_MAX_CONCURRENCY
USE_ADJUDICATOR=$USE_ADJUDICATOR MODEL=$AGENTIC_GOV_ADJUDICATOR_MODEL CONCURRENCY=$ADJUDICATOR_MAX_CONCURRENCY KL=$KL_PENALTY_COEF FUSE=$PHASE6_TRAIN_FUSE_ENABLED GRAD_GUARD=$PHASE6_GRAD_GUARD_ENABLED
REWARD_FORMULA_VERSION=$REWARD_FORMULA_VERSION VARIANCE_AWARE_SAMPLING=$VARIANCE_AWARE_SAMPLING TARGET_FRACTION=$VARIANCE_AWARE_TARGET_FRACTION BASELINE_MODE=$VARIANCE_AWARE_BASELINE_MODE
EOF
if [ -n "${ART_ROLLOUT_WEIGHTS_MODE:-}" ]; then
  echo "ART_ROLLOUT_WEIGHTS_MODE=$ART_ROLLOUT_WEIGHTS_MODE"
fi
if [ -n "${PHASE6_SKIP_ART_CLOSE_ON_SUCCESS:-}" ]; then
  echo "PHASE6_SKIP_ART_CLOSE_ON_SUCCESS=$PHASE6_SKIP_ART_CLOSE_ON_SUCCESS PHASE6_MERGED_CLEANUP_GRACE_SECS=$PHASE6_MERGED_CLEANUP_GRACE_SECS"
fi
if [ -n "${AGENT_VLLM_EXTRA_ENGINE_ARGS_JSON:-}" ]; then
  echo "AGENT_VLLM_EXTRA_ENGINE_ARGS_JSON=$AGENT_VLLM_EXTRA_ENGINE_ARGS_JSON"
fi

if [ "$START_NLI_SERVICE" = "1" ]; then
  echo "[nli] starting batched NLI service on GPU $NLI_GPU_ID at $NLI_ENDPOINT"
  env CUDA_VISIBLE_DEVICES="$NLI_GPU_ID" \
    NLI_DEVICE="$NLI_DEVICE" \
    NLI_MICRO_BATCH_WINDOW_MS="$NLI_MICRO_BATCH_WINDOW_MS" \
    NLI_MAX_BATCH_PAIRS="$NLI_MAX_BATCH_PAIRS" \
    "$PYTHON_BIN" -m agentic_gov.verifier.nli_service \
      --host "$NLI_HOST" \
      --port "$NLI_PORT" \
      >"$RUN_DIR/logs/nli_service.log" 2>&1 &
  NLI_SERVICE_PID="$!"
  deadline=$((SECONDS + NLI_SERVICE_READY_TIMEOUT))
  until "$PYTHON_BIN" - <<'PY'
import os
import sys
import urllib.request

url = os.environ["NLI_ENDPOINT"].rstrip("/") + "/health"
try:
    with urllib.request.urlopen(url, timeout=2) as response:
        sys.exit(0 if response.status == 200 else 1)
except Exception:
    sys.exit(1)
PY
  do
    if ! kill -0 "$NLI_SERVICE_PID" >/dev/null 2>&1; then
      echo "[nli] service exited before readiness; log follows" >&2
      tail -200 "$RUN_DIR/logs/nli_service.log" >&2 || true
      exit 1
    fi
    if [ "$SECONDS" -ge "$deadline" ]; then
      echo "[nli] service not ready within ${NLI_SERVICE_READY_TIMEOUT}s; log follows" >&2
      tail -200 "$RUN_DIR/logs/nli_service.log" >&2 || true
      exit 1
    fi
    sleep 2
  done
  echo "[nli] service ready"
elif [ -z "${NLI_ENDPOINT:-}" ]; then
  echo "START_NLI_SERVICE=0 requires NLI_ENDPOINT for throughput training" >&2
  exit 1
fi

case "$PHASE6_GRAD_GUARD_ENABLED" in
1|true|TRUE|True|yes|YES|Yes|on|ON|On)
  "$PYTHON_BIN" - <<'PY'
import importlib
import inspect
import sys

try:
    train_mod = importlib.import_module("art.unsloth.train")
except Exception as exc:
    raise SystemExit(f"[tier0] cannot import art.unsloth.train to verify grad guard patch: {exc}") from exc
source = inspect.getsource(train_mod)
required = [
    "_install_phase6_grad_guard",
    "PHASE6_GRAD_GUARD_ENABLED",
    "grad_guard/skipped_steps",
    "accelerator.clip_grad_norm_",
]
missing = [needle for needle in required if needle not in source]
if missing:
    raise SystemExit(
        "[tier0] PHASE6_GRAD_GUARD_ENABLED=1 but CUDA ART is missing the Tier 0 "
        "grad-guard patch. Apply patches/art/phase6-tier0-grad-guard.patch in "
        f"the ART checkout first. missing={missing}"
    )
print("[tier0] ART grad guard patch verified", flush=True)
PY
  ;;
esac

run_minloop() {
  case "${PHASE6_SKIP_ART_CLOSE_ON_SUCCESS:-0}" in
  1|true|TRUE|True|yes|YES|Yes|on|ON|On)
    if ! command -v setsid >/dev/null 2>&1; then
      echo "[phase6] setsid is required for merged-mode process-group cleanup" >&2
      return 127
    fi
    echo "[phase6] launching minloop in a dedicated process group for merged cleanup"
    setsid "$PYTHON_BIN" -m phase6.art.minloop_launcher &
    local minloop_pid=$!
    local rc=0
    set +e
    wait "$minloop_pid"
    rc=$?
    set -e
    echo "[phase6] minloop exited with rc=$rc; cleaning process group -$minloop_pid"
    kill -TERM "-$minloop_pid" >/dev/null 2>&1 || true
    sleep "$PHASE6_MERGED_CLEANUP_GRACE_SECS"
    kill -KILL "-$minloop_pid" >/dev/null 2>&1 || true
    return "$rc"
    ;;
  *)
    "$PYTHON_BIN" -m phase6.art.minloop_launcher
    ;;
  esac
}

run_minloop
echo "=== full run finished, summary: ==="
cat "$OUTPUT_PATH" || true
