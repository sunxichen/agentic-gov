#!/usr/bin/env bash
# Phase 6 Tier 0 strict/k=0 RL stability run.
#
# This is the stop-loss run from
# handoff/handoff-phase6-rl-effectiveness-recovery-tier0-tier1-tier2-20260707.md:
# - 50 strict steps, no async semantics
# - LR decay 1e-5 -> 3e-6
# - stronger KL penalty control default 0.08
# - ART-side pre-clip grad guard enabled
# - run fuse/checkpoint discipline enabled
#
# Required before launch on CUDA server when PHASE6_GRAD_GUARD_ENABLED=1:
#   cd /root/autodl-tmp/src/OpenPipe-ART-main
#   git apply /root/agentic-gov/patches/art/phase6-tier0-grad-guard.patch

set -euo pipefail

export RUN_NAME="${RUN_NAME:-phase6_strict_4b_tier0_$(date +%Y%m%d_%H%M%S)}"
export MERGED_AGENT="${MERGED_AGENT:-/root/autodl-tmp/checkpoints/agent_sft/qwen3_4b_lora_r128/merged_4b_ckpt720}"

# 2-GPU CUDA defaults (smoke s4bsmoke_130246: full VAL_GROUPS_PER_STEP=199 stable).
export SIM_GPU_ID="${SIM_GPU_ID:-0}"
export SIM_GPU_UTIL="${SIM_GPU_UTIL:-0.3}"
export NLI_DEVICE="${NLI_DEVICE:-cuda}"
export NLI_GPU_ID="${NLI_GPU_ID:-1}"
export START_NLI_SERVICE="${START_NLI_SERVICE:-1}"
export NLI_ENDPOINT="${NLI_ENDPOINT:-http://127.0.0.1:8097}"
export REWARD_MAX_CONCURRENCY="${REWARD_MAX_CONCURRENCY:-16}"
if [ -z "${AGENT_VLLM_EXTRA_ENGINE_ARGS_JSON:-}" ]; then
  export AGENT_VLLM_EXTRA_ENGINE_ARGS_JSON='{"gpu_memory_utilization":0.70}'
fi

# Tier 0 primary run: strict 50-step stop-loss.
export TRAIN_STEPS="${TRAIN_STEPS:-50}"
export GROUPS_PER_STEP="${GROUPS_PER_STEP:-8}"
export GROUP_SIZE_K="${GROUP_SIZE_K:-8}"
export AGENT_MAX_CONCURRENT_REQUESTS="${AGENT_MAX_CONCURRENT_REQUESTS:-64}"

# LR decay: exact handoff intent, 1e-5 down to 3e-6 by final step.
export LR="${LR:-1e-5}"
export LR_SCHEDULE="${LR_SCHEDULE:-cosine_decay}"
export LR_START="${LR_START:-1e-5}"
export LR_END="${LR_END:-3e-6}"

# KL strengthening ablation default. Override to 0.10 for the second control.
export KL_PENALTY_COEF="${KL_PENALTY_COEF:-0.08}"

# Tier 0 ART-side optimizer fuse. phase6_full_grpo.sh verifies the ART patch is present.
export PHASE6_GRAD_GUARD_ENABLED="${PHASE6_GRAD_GUARD_ENABLED:-1}"
export PHASE6_GRAD_GUARD_ROLLING_WINDOW="${PHASE6_GRAD_GUARD_ROLLING_WINDOW:-20}"
export PHASE6_GRAD_GUARD_MIN_HISTORY="${PHASE6_GRAD_GUARD_MIN_HISTORY:-3}"
export PHASE6_GRAD_GUARD_MULTIPLIER="${PHASE6_GRAD_GUARD_MULTIPLIER:-10.0}"
export PHASE6_GRAD_GUARD_ABS_FLOOR="${PHASE6_GRAD_GUARD_ABS_FLOOR:-2.0}"

# Run-level tiered stop conditions (ADR D7: tiered fuse + confirm-before-kill).
export PHASE6_TRAIN_FUSE_ENABLED="${PHASE6_TRAIN_FUSE_ENABLED:-1}"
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
export PHASE6_FUSE_ENTROPY_ABS_FLOOR="${PHASE6_FUSE_ENTROPY_ABS_FLOOR:-0.8}"
# C-class: drift / numerical (hard fuse, unchanged)
export PHASE6_FUSE_PROB_RATIO_MAX_THRESHOLD="${PHASE6_FUSE_PROB_RATIO_MAX_THRESHOLD:-4.0}"
export PHASE6_FUSE_CLIP_FRAC_HIGH_THRESHOLD="${PHASE6_FUSE_CLIP_FRAC_HIGH_THRESHOLD:-0.001}"
# D-class: calibration (enable for first run after pool/reward/sampler change)
export PHASE6_FUSE_CALIBRATION_ENABLED="${PHASE6_FUSE_CALIBRATION_ENABLED:-0}"
export PHASE6_FUSE_CALIBRATION_STEPS="${PHASE6_FUSE_CALIBRATION_STEPS:-10}"
# Grad guard skip window telemetry
export PHASE6_GRAD_GUARD_SKIP_WARN_WINDOW="${PHASE6_GRAD_GUARD_SKIP_WARN_WINDOW:-20}"
export PHASE6_GRAD_GUARD_SKIP_WARN_THRESHOLD="${PHASE6_GRAD_GUARD_SKIP_WARN_THRESHOLD:-3}"

# Validate every 10 steps and keep the best val/strict_success checkpoint, not the tail.
export VAL_INTERVAL_STEPS="${VAL_INTERVAL_STEPS:-10}"
export VAL_GROUPS_PER_STEP="${VAL_GROUPS_PER_STEP:-199}"
export CHECKPOINT_CLEANUP_INTERVAL_STEPS="${CHECKPOINT_CLEANUP_INTERVAL_STEPS:-10}"
export CHECKPOINT_CLEANUP_METRIC="${CHECKPOINT_CLEANUP_METRIC:-val/strict_success}"

exec "$(dirname "$0")/phase6_full_grpo.sh"
