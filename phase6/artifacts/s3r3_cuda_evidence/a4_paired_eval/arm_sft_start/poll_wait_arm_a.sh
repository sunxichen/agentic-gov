#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/../preflight/session_env.sh"
PID0=$(cat "$RUN_DIR/arm_sft_start/pid0.txt")
PID1=$(cat "$RUN_DIR/arm_sft_start/pid1.txt")
LOG="$RUN_DIR/arm_sft_start/progress.log"
echo "poll_wait_v2_start $(date -u +%Y-%m-%dT%H:%M:%SZ) pid0=$PID0 pid1=$PID1" >> "$LOG"

while kill -0 "$PID0" 2>/dev/null || kill -0 "$PID1" 2>/dev/null; do
  r0=0; r1=0
  [ -f "$RUN_DIR/arm_sft_start/shard_gpu0/free_rollout_detail.jsonl" ] && r0=$(wc -l < "$RUN_DIR/arm_sft_start/shard_gpu0/free_rollout_detail.jsonl")
  [ -f "$RUN_DIR/arm_sft_start/shard_gpu1/free_rollout_detail.jsonl" ] && r1=$(wc -l < "$RUN_DIR/arm_sft_start/shard_gpu1/free_rollout_detail.jsonl")
  a0=0; a1=0
  kill -0 "$PID0" 2>/dev/null && a0=1 || true
  kill -0 "$PID1" 2>/dev/null && a1=1 || true
  mem=$(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits 2>/dev/null | tr '\n' ';')
  echo "$(date -u +%H:%M:%S) armA rows0=$r0/912 rows1=$r1/912 alive=$a0,$a1 gpu=$mem" >> "$LOG"
  sleep 60
done

# Both PIDs gone — determine exit codes fail-closed via artifacts
infer_ec() {
  local s=$1
  local rep="$RUN_DIR/arm_sft_start/shard_gpu$s/free_rollout_report.json"
  local det="$RUN_DIR/arm_sft_start/shard_gpu$s/free_rollout_detail.jsonl"
  local logf="$RUN_DIR/arm_sft_start/shard_gpu$s/launch.log"
  local rows=0
  [ -f "$det" ] && rows=$(wc -l < "$det")
  # Fail closed: require report + exactly 912 rows
  if [ -f "$rep" ] && [ "$rows" -eq 912 ]; then
    # Check for terminal traceback after "Traceback" near end
    if tail -n 100 "$logf" | grep -q "Traceback (most recent call last)"; then
      # If traceback AND report still exists with 912, prefer report (wrote before crash?) - fail closed
      if ! grep -q '"n_rows"\|"num_rows"\|"total"' "$rep" 2>/dev/null; then
        echo 1; return
      fi
    fi
    echo 0
    return
  fi
  echo 1
}

EC0=$(infer_ec 0)
EC1=$(infer_ec 1)
printf 'arm_sft_start shard_exit_codes pid0=%s ec0=%s pid1=%s ec1=%s method=poll_artifact_failclosed\n' \
  "$PID0" "$EC0" "$PID1" "$EC1" | tee "$RUN_DIR/arm_sft_start/shard_exit_codes.txt"
echo "arm_a_finished_at=$(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee "$RUN_DIR/arm_sft_start/finished_at.txt"
echo "ARM_A_POLL_DONE ec0=$EC0 ec1=$EC1" | tee -a "$LOG"
# Marker for outer waiters
echo "$EC0" > "$RUN_DIR/arm_sft_start/ec0.txt"
echo "$EC1" > "$RUN_DIR/arm_sft_start/ec1.txt"
touch "$RUN_DIR/arm_sft_start/POLL_DONE"
