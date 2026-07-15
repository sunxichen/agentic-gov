#!/usr/bin/env bash
# Phase 6 strict on-policy 4B baseline launcher.
#
# Frozen strict baseline run using the 4B merged SFT checkpoint.
# Uses ART LocalBackend.train with stock CISPO loss + token-level IS.
#
# Topology (2x RTX A6000): GPU0 = trainer + simulator, GPU1 = agent inference.
# NLI runs as a CUDA micro-batching HTTP service on GPU1 (2-GPU smoke defaults).
#
# Adapted from handoff template: START_NLI_SERVICE=1 (CPU) instead of 0,
# matching the server's known-good 2-GPU config (see
# launch_phase6_stage_breakdown_legacy_cpu_nli.sh).

set -euo pipefail

export RUN_NAME="${RUN_NAME:-phase6_strict_4b_$(date +%Y%m%d_%H%M%S)}"
export MERGED_AGENT="${MERGED_AGENT:-/root/autodl-tmp/checkpoints/agent_sft/qwen3_4b_lora_r128/merged_4b_ckpt720}"

# 2-GPU topology: trainer+simulator on GPU0, agent inference on GPU1.
export DEDICATED="${DEDICATED:-1}"
export SIM_GPU_ID="${SIM_GPU_ID:-0}"
# Keep simulator memory low enough to coexist with trainer on GPU0 for 8x8 strict runs.
export SIM_GPU_UTIL="${SIM_GPU_UTIL:-0.3}"
export NLI_DEVICE="${NLI_DEVICE:-cuda}"
export NLI_GPU_ID="${NLI_GPU_ID:-1}"
export REWARD_MAX_CONCURRENCY="${REWARD_MAX_CONCURRENCY:-16}"
if [ -z "${AGENT_VLLM_EXTRA_ENGINE_ARGS_JSON:-}" ]; then
  export AGENT_VLLM_EXTRA_ENGINE_ARGS_JSON='{"gpu_memory_utilization":0.70}'
fi
export START_NLI_SERVICE="${START_NLI_SERVICE:-1}"
export NLI_ENDPOINT="${NLI_ENDPOINT:-http://127.0.0.1:8097}"

# Strict baseline training config (frozen, do not change).
export TRAIN_STEPS="${TRAIN_STEPS:-200}"
export GROUPS_PER_STEP="${GROUPS_PER_STEP:-8}"
export GROUP_SIZE_K="${GROUP_SIZE_K:-8}"
export AGENT_MAX_CONCURRENT_REQUESTS="${AGENT_MAX_CONCURRENT_REQUESTS:-64}"
export LR="${LR:-1e-5}"
export LR_SCHEDULE="${LR_SCHEDULE:-constant}"
export LR_START="${LR_START:-}"
export LR_END="${LR_END:-}"
export KL_PENALTY_COEF="${KL_PENALTY_COEF:-0.04}"
# Optional: ART_ROLLOUT_WEIGHTS_MODE=merged switches rollout serving to ART's
# merged-weight path. Leave unset to preserve the current strict baseline default.
if [ -n "${ART_ROLLOUT_WEIGHTS_MODE:-}" ]; then
  export ART_ROLLOUT_WEIGHTS_MODE
fi

exec "$(dirname "$0")/phase6_full_grpo.sh"
