#!/usr/bin/env bash
# Launch the Phase 6 Step-2 variance-aware sampler + Reward v2 50-step diagnostic
# on this 2x RTX 4090 box, then auto-shutdown when the run finishes.
#
# Fresh run: timestamped RUN_NAME / ART_MODEL_NAME, never resumes a prior ART dir.
# Overrides the in-script 3-GPU defaults (SIM_GPU_ID=2, SIM_GPU_UTIL=0.6) which are
# wrong for trainer+simulator co-located on GPU0.

set -euo pipefail

export REPO="${REPO:-/root/agentic-gov}"
cd "$REPO"

# --- run identity: fresh by default, or resume by passing an existing RUN_NAME ---
export RUN_NAME="${RUN_NAME:-phase6_grpo_varmix_rewardv2_diag_$(date +%Y%m%d_%H%M%S)}"
export ART_MODEL_NAME="${ART_MODEL_NAME:-agent-grpo-fullrun-$RUN_NAME}"

# --- training scale: 50-step diagnostic ---
export TRAIN_STEPS=50
export GROUPS_PER_STEP=8
export GROUP_SIZE_K=8
export VAL_INTERVAL_STEPS=10
export VAL_GROUPS_PER_STEP=199

# --- data / seed / sampling base ---
export SEED=20260609
export TASK_TYPE=all
export STREAM1=/root/autodl-tmp/data/stream1_v1.0
export MAX_TRAIN_TASKS=1600
export MAX_VAL_TASKS=
export LOAN_ESCALATE_MIN_FRACTION=0

# --- 2-GPU topology: trainer+simulator+NLI on GPU0, agent inference on GPU1 ---
export SIM_GPU_ID=0
export SIM_GPU_UTIL=0.25
export AGENT_MAX_CONCURRENT_REQUESTS=64
export ADJUDICATOR_MAX_CONCURRENCY=8
export TMPDIR=/root/autodl-tmp/vt

# --- NLI micro-batching service on GPU0 (override 3-GPU default NLI_GPU_ID=2) ---
export NLI_GPU_ID=0
export NLI_DEVICE=cuda
export NLI_MICRO_BATCH_WINDOW_MS=5
export NLI_MAX_BATCH_PAIRS=128

# --- Step 2 variance-aware mixture sampler ---
export VARIANCE_AWARE_SAMPLING=1
export VARIANCE_AWARE_TARGET_FRACTION=0.375
export VARIANCE_AWARE_BASELINE_MODE=reduced_zero_signal
export VARIANCE_AWARE_BUCKET_WEIGHTS='loan_repayment_query|Finish=0.74,withdrawal_for_purchase|Finish=0.26'
export VARIANCE_AWARE_BASELINE_EXCLUDED_BUCKETS='loan_repayment_query|Escalate,withdrawal_for_purchase|Escalate,withdrawal_for_rent|Escalate,loan_repayment_query|FinishWithRefusal,withdrawal_for_purchase|FinishWithRefusal,withdrawal_for_rent|FinishWithRefusal,account_balance_query|FinishWithRefusal'
export VARIANCE_AWARE_BOUNDARY_CANARY_INTERVAL_STEPS=4
export VARIANCE_AWARE_BOUNDARY_CANARY_BUCKETS='loan_repayment_query|Escalate,withdrawal_for_rent|Escalate,withdrawal_for_purchase|Escalate'

# --- Reward v2 quality ceiling 1.0 ---
export REWARD_FORMULA_VERSION=phase6_reward_v2_quality_ceiling_1

# --- adjudicator (telemetry only; no verifier/P02 change) ---
export USE_ADJUDICATOR=1
export ADJUDICATOR_MODEL=deepseek-v4-flash
export AGENTIC_GOV_ADJUDICATOR_MODEL="${AGENTIC_GOV_ADJUDICATOR_MODEL:-${ADJUDICATOR_MODEL}}"
export ADJUDICATOR_TIMEOUT=30
export ADJUDICATOR_REQUEST_RETRIES=3

# --- run the full-grpo script and ALWAYS shutdown afterwards ---
exec bash scripts/phase6_full_grpo_autoshutdown.sh
