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
export MERGED_AGENT="${MERGED_AGENT:-/root/autodl-tmp/checkpoints/agent_sft/qwen3_8b_lora_r128/merged_artenv_peft_20260614_180212}"
export SIM_BASE="${SIM_BASE:-/root/autodl-tmp/models/modelscope/Qwen__Qwen3-4B}"
export SIM_TOKENIZER="${SIM_TOKENIZER:-/root/autodl-tmp/models/modelscope/Qwen__Qwen3-4B}"
export SIM_LORA="${SIM_LORA:-/root/autodl-tmp/checkpoints/simulator_sft/qwen3_4b_lora_r64/checkpoint-2070}"

# --- full training config ---
export MODE=train
export TRAIN_STEPS="${TRAIN_STEPS:-200}"
export GROUP_SIZE_K="${GROUP_SIZE_K:-8}"
export GROUPS_PER_STEP="${GROUPS_PER_STEP:-8}"
export LR="${LR:-1e-5}"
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

# --- 3-GPU topology: trainer=GPU0, agent inference=GPU1, simulator=GPU2 ---
export DEDICATED=1
export SIM_BACKEND=http
export SIM_GPU_ID="${SIM_GPU_ID:-2}"
export SIM_GPU_UTIL="${SIM_GPU_UTIL:-0.6}"
export SIM_MAX_MODEL_LEN="${SIM_MAX_MODEL_LEN:-4096}"
export SIM_SERVER_READY_TIMEOUT="${SIM_SERVER_READY_TIMEOUT:-600}"
export NLI_DEVICE="${NLI_DEVICE:-cpu}"

# --- reward: full Phase 5 hybrid (local NLI + DeepSeek adjudicator) ---
export USE_ADJUDICATOR=1
export AGENTIC_GOV_ADJUDICATOR_MODEL="${AGENTIC_GOV_ADJUDICATOR_MODEL:-deepseek-v4-flash}"
export ADJUDICATOR_TIMEOUT="${ADJUDICATOR_TIMEOUT:-30}"
export ADJUDICATOR_REQUEST_RETRIES="${ADJUDICATOR_REQUEST_RETRIES:-3}"
export ADJUDICATOR_MAX_CONCURRENCY="${ADJUDICATOR_MAX_CONCURRENCY:-4}"
export ADJUDICATOR_CACHE_PATH="${ADJUDICATOR_CACHE_PATH:-$RUN_DIR/adjudicator_cache.json}"

# --- checkpoint / KL / rollout ---
export CHECKPOINT_CLEANUP_INTERVAL_STEPS="${CHECKPOINT_CLEANUP_INTERVAL_STEPS:-1}"
export CHECKPOINT_CLEANUP_METRIC="${CHECKPOINT_CLEANUP_METRIC:-val/strict_success}"
export KL_PENALTY_COEF="${KL_PENALTY_COEF:-0.04}"

export MAX_TURNS="${MAX_TURNS:-8}"
export AGENT_MAX_TOKENS="${AGENT_MAX_TOKENS:-1024}"
export AGENT_MAX_CONCURRENT_REQUESTS="${AGENT_MAX_CONCURRENT_REQUESTS:-4}"
export ART_MODEL_NAME="${ART_MODEL_NAME:-agent-grpo-fullrun-$RUN_NAME}"
export ART_PROJECT="${ART_PROJECT:-agentic-gov-phase6-fullrun}"
export MAX_SEQ_LENGTH="${MAX_SEQ_LENGTH:-8192}"
export MAX_LORA_RANK="${MAX_LORA_RANK:-128}"
export INCLUDE_LORA_CONFIG=1

# --- server compat ---
export UNSLOTH_DISABLE_STATISTICS=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export AGENTIC_GOV_DISABLE_PEFT_TORCHAO=1
export HANG_DUMP_SECS="${HANG_DUMP_SECS:-600}"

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
  echo "SEED=$SEED"
  echo "TRAIN_STEPS=$TRAIN_STEPS GROUPS_PER_STEP=$GROUPS_PER_STEP GROUP_SIZE_K=$GROUP_SIZE_K LR=$LR"
  echo "VAL_INTERVAL_STEPS=$VAL_INTERVAL_STEPS VAL_GROUPS_PER_STEP=$VAL_GROUPS_PER_STEP"
  echo "MAX_TRAIN_TASKS=$MAX_TRAIN_TASKS LOAN_ESCALATE_MIN_FRACTION=$LOAN_ESCALATE_MIN_FRACTION MAX_VAL_TASKS='${MAX_VAL_TASKS}' TASK_TYPE=$TASK_TYPE STREAM1=$STREAM1"
  echo "DEDICATED=$DEDICATED SIM_GPU_ID=$SIM_GPU_ID SIM_GPU_UTIL=$SIM_GPU_UTIL SIM_MAX_MODEL_LEN=$SIM_MAX_MODEL_LEN NLI_DEVICE=$NLI_DEVICE"
  echo "USE_ADJUDICATOR=$USE_ADJUDICATOR ADJUDICATOR_MODEL=$AGENTIC_GOV_ADJUDICATOR_MODEL ADJUDICATOR_MAX_CONCURRENCY=$ADJUDICATOR_MAX_CONCURRENCY"
  echo "KL_PENALTY_COEF=$KL_PENALTY_COEF"
  echo "MAX_TURNS=$MAX_TURNS AGENT_MAX_TOKENS=$AGENT_MAX_TOKENS AGENT_MAX_CONCURRENT_REQUESTS=$AGENT_MAX_CONCURRENT_REQUESTS"
  echo "MAX_SEQ_LENGTH=$MAX_SEQ_LENGTH MAX_LORA_RANK=$MAX_LORA_RANK"
  echo "CHECKPOINT_CLEANUP_INTERVAL_STEPS=$CHECKPOINT_CLEANUP_INTERVAL_STEPS CHECKPOINT_CLEANUP_METRIC=$CHECKPOINT_CLEANUP_METRIC"
  echo "WANDB_DIR=$WANDB_DIR TMPDIR=$TMPDIR TRITON_CACHE_DIR=$TRITON_CACHE_DIR"
  echo "HF_HOME=$HF_HOME TRANSFORMERS_CACHE=$TRANSFORMERS_CACHE"
} | tee "$RUN_DIR/config.env"

cat <<EOF
=== Phase 6 FULL GRPO run ===
RUN_DIR=$RUN_DIR
ART_MODEL_NAME=$ART_MODEL_NAME
TRAIN_STEPS=$TRAIN_STEPS GROUPS_PER_STEP=$GROUPS_PER_STEP GROUP_SIZE_K=$GROUP_SIZE_K LR=$LR
VAL_INTERVAL_STEPS=$VAL_INTERVAL_STEPS VAL_GROUPS_PER_STEP=$VAL_GROUPS_PER_STEP MAX_TRAIN_TASKS=$MAX_TRAIN_TASKS LOAN_ESCALATE_MIN_FRACTION=$LOAN_ESCALATE_MIN_FRACTION
DEDICATED=$DEDICATED SIM_GPU_ID=$SIM_GPU_ID SIM_GPU_UTIL=$SIM_GPU_UTIL NLI_DEVICE=$NLI_DEVICE
USE_ADJUDICATOR=$USE_ADJUDICATOR MODEL=$AGENTIC_GOV_ADJUDICATOR_MODEL CONCURRENCY=$ADJUDICATOR_MAX_CONCURRENCY KL=$KL_PENALTY_COEF
EOF

"$PYTHON_BIN" -m phase6.art.minloop_launcher
echo "=== full run finished, summary: ==="
cat "$OUTPUT_PATH" || true
