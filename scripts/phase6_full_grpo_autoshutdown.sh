#!/usr/bin/env bash
# Wrapper: launch full GRPO run, capture logs, then ALWAYS shutdown the instance
# (cost priority). Shutdown happens on both success and failure after logs flush.

set -euo pipefail

export REPO="${REPO:-/root/agentic-gov}"
cd "$REPO"

export DATA_ROOT="${DATA_ROOT:-/root/autodl-tmp/agentic-gov-runs}"
export RUN_NAME="${RUN_NAME:-phase6_full_grpo_$(date +%Y%m%d_%H%M%S)}"
export RUN_DIR="${RUN_DIR:-$DATA_ROOT/$RUN_NAME}"
mkdir -p "$RUN_DIR/logs"

LOG="$RUN_DIR/logs/train.nohup.log"
STATUS="$RUN_DIR/exit_status.txt"

{
  echo "=== full GRPO autoshutdown wrapper start $(date -Is) ==="
  echo "RUN_DIR=$RUN_DIR"
  echo "RUN_NAME=$RUN_NAME"
  echo "LOG=$LOG"
} | tee -a "$LOG"

# --- attempt 1 ---
set +e
bash scripts/phase6_full_grpo.sh 2>&1 | tee -a "$LOG"
rc=${PIPESTATUS[0]}
set -e

# --- attempt 2: retry-once-resume on failure (transient unsloth segfault recovery) ---
if [ "$rc" -ne 0 ]; then
  echo "=== first attempt failed (exit_code=$rc), retrying resume once after 30s cooldown ===" | tee -a "$LOG"
  sleep 30
  # Clear any stale GPU processes before retry
  pkill -9 -f "art-vllm-runtime\|vllm.entrypoints\|minloop_launcher" 2>/dev/null || true
  sleep 5
  set +e
  bash scripts/phase6_full_grpo.sh 2>&1 | tee -a "$LOG"
  rc=${PIPESTATUS[0]}
  set -e
  echo "=== retry attempt finished (exit_code=$rc) ===" | tee -a "$LOG"
fi

{
  echo "exit_code=$rc"
  echo "attempts=$([ "$rc" -ne 0 ] && echo 2 || echo 1)"
  echo "finished_at=$(date -Is)"
} | tee "$STATUS" | tee -a "$LOG"

sync
/usr/bin/shutdown -h now
