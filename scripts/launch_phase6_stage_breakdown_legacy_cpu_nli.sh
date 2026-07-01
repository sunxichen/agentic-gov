#!/usr/bin/env bash
# Phase 6 throughput data-gathering run (NO autoshutdown).
#
# Purpose: under the LEGACY per-rollout ART gather path, with PHASE6_STAGE_BREAKDOWN
# instrumentation on, gather per-stage rollout busy-time (agent/simulator/sandbox/reward)
# so the dominant stage can be identified before any further optimization.
#
# Topology (2x RTX A6000): GPU0 = trainer + simulator, GPU1 = agent inference.
# NLI runs as a CPU micro-batching HTTP service to avoid contending with the
# simulator on GPU0.

set -euo pipefail

export REPO="${REPO:-/root/agentic-gov}"
cd "$REPO"

# --- run identity: fresh, never resumes a prior ART dir ---
export RUN_NAME="${RUN_NAME:-phase6_stage_breakdown_legacy_cpunli_$(date +%Y%m%d_%H%M%S)}"
export ART_MODEL_NAME="${ART_MODEL_NAME:-agent-grpo-$RUN_NAME}"

# --- experiment flags: legacy rollout + stage breakdown instrumentation ---
export PHASE6_LEGACY_ROLLOUT=1
export PHASE6_STAGE_BREAKDOWN=1

# --- short validation scale ---
export TRAIN_STEPS=15
export VAL_INTERVAL_STEPS=999
export VAL_GROUPS_PER_STEP=199
export GROUPS_PER_STEP=8
export GROUP_SIZE_K=8
export AGENT_MAX_CONCURRENT_REQUESTS=64

# --- data / seed / sampling base ---
export SEED=20260609
export TASK_TYPE=all
export STREAM1=/root/autodl-tmp/data/stream1_v1.0
export MAX_TRAIN_TASKS=1600
export MAX_VAL_TASKS=
export LOAN_ESCALATE_MIN_FRACTION=0

# --- 2-GPU topology: trainer+simulator on GPU0, agent inference on GPU1 ---
export SIM_GPU_ID=0
export SIM_GPU_UTIL=0.25
export SIM_MAX_MODEL_LEN=4096
export TMPDIR=/root/autodl-tmp/vt

# --- NLI: CPU micro-batching service (avoid GPU0 contention) ---
export START_NLI_SERVICE=1
export NLI_ENDPOINT=http://127.0.0.1:8097
export NLI_HOST=127.0.0.1
export NLI_PORT=8097
export NLI_DEVICE=cpu
export NLI_GPU_ID=""
export NLI_MICRO_BATCH_WINDOW_MS=5
export NLI_MAX_BATCH_PAIRS=128

# --- reward / adjudicator ---
export USE_ADJUDICATOR=1
export ADJUDICATOR_MODEL=deepseek-v4-flash
export AGENTIC_GOV_ADJUDICATOR_MODEL=deepseek-v4-flash
export ADJUDICATOR_MAX_CONCURRENCY=8
export ADJUDICATOR_TIMEOUT=30
export ADJUDICATOR_REQUEST_RETRIES=3
export REWARD_FORMULA_VERSION=phase6_reward_v2_quality_ceiling_1

# --- Step 2 variance-aware mixture sampler (varmix rewardv2 diag config) ---
export VARIANCE_AWARE_SAMPLING=1
export VARIANCE_AWARE_TARGET_FRACTION=0.375
export VARIANCE_AWARE_BASELINE_MODE=reduced_zero_signal
export VARIANCE_AWARE_BUCKET_WEIGHTS='loan_repayment_query|Finish=0.74,withdrawal_for_purchase|Finish=0.26'
export VARIANCE_AWARE_BASELINE_EXCLUDED_BUCKETS='loan_repayment_query|Escalate,withdrawal_for_purchase|Escalate,withdrawal_for_rent|Escalate,loan_repayment_query|FinishWithRefusal,withdrawal_for_purchase|FinishWithRefusal,withdrawal_for_rent|FinishWithRefusal,account_balance_query|FinishWithRefusal'
export VARIANCE_AWARE_BOUNDARY_CANARY_INTERVAL_STEPS=4
export VARIANCE_AWARE_BOUNDARY_CANARY_BUCKETS='loan_repayment_query|Escalate,withdrawal_for_rent|Escalate,withdrawal_for_purchase|Escalate'

# --- run the full-grpo script directly: NO autoshutdown (data analysis follows) ---
exec bash scripts/phase6_full_grpo.sh
