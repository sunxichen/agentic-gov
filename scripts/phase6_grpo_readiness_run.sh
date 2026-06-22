#!/usr/bin/env bash
# Phase 6 GRPO full-run readiness validation (2-step minloop).
#
# Validates, on the CUDA server, the readiness items that could only be proven
# by a real run:
#   - B1/B2: DeepSeek adjudicator wired into reward (USE_ADJUDICATOR=1) via to_thread
#   - B3:    TASK_TYPE=all + unbounded MAX_VAL_TASKS -> assert_val_covers_phase6_buckets runs
#   - S1:    3-GPU topology (trainer=GPU0, agent inference=GPU1, simulator+NLI=GPU2)
#   - S2:    checkpoint cleanup / best-checkpoint selection
#   - S5:    NLI on GPU (cuda:2)
#   - S6:    leak metrics flushed to W&B (offline)
#
# Usage:
#   nohup bash scripts/phase6_grpo_readiness_run.sh > <log> 2>&1 &

set -euo pipefail

export REPO="${REPO:-/root/agentic-gov}"
cd "$REPO"
export PYTHONPATH="$REPO/src:$REPO:${PYTHONPATH:-}"
export PYTHON_BIN="${PYTHON_BIN:-/root/autodl-tmp/src/OpenPipe-ART-main/.venv/bin/python}"
export ART_SRC="${ART_SRC:-/root/autodl-tmp/src/OpenPipe-ART-main}"

RUN_NAME="${RUN_NAME:-grpo_readiness_3gpu_$(date +%Y%m%d_%H%M%S)}"
export RUN_DIR="$REPO/phase6/runs/$RUN_NAME"
export ART_DIR="$RUN_DIR/.art"
export OUTPUT_PATH="$RUN_DIR/summary.json"
mkdir -p "$RUN_DIR/logs"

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

# --- 3-GPU topology: trainer=GPU0, agent inference=GPU1, simulator=GPU2 ---
export DEDICATED=1
export SIM_BACKEND=http
export SIM_GPU_ID="${SIM_GPU_ID:-2}"
export SIM_GPU_UTIL="${SIM_GPU_UTIL:-0.6}"
export SIM_MAX_MODEL_LEN="${SIM_MAX_MODEL_LEN:-4096}"
export SIM_SERVER_READY_TIMEOUT=600
export NLI_DEVICE="${NLI_DEVICE:-cuda:2}"

# --- reward: full Phase 5 hybrid (local NLI + DeepSeek adjudicator) ---
export USE_ADJUDICATOR=1
export AGENTIC_GOV_ADJUDICATOR_MODEL="${AGENTIC_GOV_ADJUDICATOR_MODEL:-deepseek-v4-flash}"
export ADJUDICATOR_TIMEOUT="${ADJUDICATOR_TIMEOUT:-30}"
export ADJUDICATOR_REQUEST_RETRIES="${ADJUDICATOR_REQUEST_RETRIES:-3}"
export ADJUDICATOR_MAX_CONCURRENCY="${ADJUDICATOR_MAX_CONCURRENCY:-4}"
export ADJUDICATOR_CACHE_PATH="$RUN_DIR/adjudicator_cache.json"

# --- full 4-task-type pool; unbounded val so the bucket guard fires ---
export MODE=train
export TRAIN_STEPS="${TRAIN_STEPS:-2}"
export GROUPS_PER_STEP="${GROUPS_PER_STEP:-2}"
export GROUP_SIZE_K="${GROUP_SIZE_K:-4}"
export TASK_TYPE="${TASK_TYPE:-all}"
export MAX_TRAIN_TASKS="${MAX_TRAIN_TASKS:-}"
export MAX_VAL_TASKS="${MAX_VAL_TASKS:-}"
export VAL_INTERVAL_STEPS="${VAL_INTERVAL_STEPS:-1}"
export VAL_GROUPS_PER_STEP="${VAL_GROUPS_PER_STEP:-4}"
export SEED="${SEED:-20260609}"

# --- checkpoint hygiene ---
export CHECKPOINT_CLEANUP_INTERVAL_STEPS="${CHECKPOINT_CLEANUP_INTERVAL_STEPS:-1}"
export CHECKPOINT_CLEANUP_METRIC="${CHECKPOINT_CLEANUP_METRIC:-val/strict_success}"

# --- rollout / model ---
export MAX_TURNS="${MAX_TURNS:-8}"
export AGENT_MAX_TOKENS="${AGENT_MAX_TOKENS:-1024}"
export AGENT_MAX_CONCURRENT_REQUESTS="${AGENT_MAX_CONCURRENT_REQUESTS:-2}"
export ART_MODEL_NAME="${ART_MODEL_NAME:-agent-grpo-readiness-3gpu}"
export ART_PROJECT="${ART_PROJECT:-agentic-gov-phase6-grpo}"
export MAX_SEQ_LENGTH="${MAX_SEQ_LENGTH:-8192}"
export MAX_LORA_RANK="${MAX_LORA_RANK:-128}"
export INCLUDE_LORA_CONFIG=1

# --- server compat ---
export UNSLOTH_DISABLE_STATISTICS=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export AGENTIC_GOV_DISABLE_PEFT_TORCHAO=1
export HANG_DUMP_SECS="${HANG_DUMP_SECS:-900}"

cat <<EOF
=== Phase 6 GRPO readiness run ===
RUN_DIR=$RUN_DIR
TASK_TYPE=$TASK_TYPE MAX_TRAIN_TASKS='${MAX_TRAIN_TASKS}' MAX_VAL_TASKS='${MAX_VAL_TASKS}'
TRAIN_STEPS=$TRAIN_STEPS GROUPS_PER_STEP=$GROUPS_PER_STEP GROUP_SIZE_K=$GROUP_SIZE_K
DEDICATED=$DEDICATED SIM_GPU_ID=$SIM_GPU_ID SIM_GPU_UTIL=$SIM_GPU_UTIL NLI_DEVICE=$NLI_DEVICE
USE_ADJUDICATOR=$USE_ADJUDICATOR MODEL=$AGENTIC_GOV_ADJUDICATOR_MODEL CONCURRENCY=$ADJUDICATOR_MAX_CONCURRENCY
EOF

"$PYTHON_BIN" -m phase6.art.minloop_launcher
echo "=== readiness run finished, summary: ==="
cat "$OUTPUT_PATH" || true
