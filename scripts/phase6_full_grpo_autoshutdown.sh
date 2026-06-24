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

set +e
bash scripts/phase6_full_grpo.sh 2>&1 | tee -a "$LOG"
rc=${PIPESTATUS[0]}
set -e

{
  echo "exit_code=$rc"
  echo "finished_at=$(date -Is)"
} | tee "$STATUS" | tee -a "$LOG"

sync
/usr/bin/shutdown -h now
