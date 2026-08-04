#!/usr/bin/env bash
set -euo pipefail
C=/root/autodl-tmp/p4-gpuc-control/96d64fe-eval-resume1
RUN=/root/autodl-tmp/runs/plan030_p4_gpuc/2bdfb5c17994-20260803T133152Z
PID=$(cat "$C/eval_resume.pid")
NOW=$(date -u +%Y-%m-%dT%H:%M:%SZ)
{
  echo "STOP_REQUESTED_AT_UTC=$NOW"
  echo "REASON=OWNER_REQUESTED_AUTODL_INSTANCE_SHUTDOWN"
  echo "RUNNER_PID=$PID"
  echo "RUNNER_ALIVE_BEFORE=$([ -e /proc/$PID ] && echo true || echo false)"
  echo "COMPLETED_EPISODE_FILES_BEFORE=$(find "$RUN/eval" -maxdepth 1 -type f -name '*_episodes.jsonl' | wc -l)"
  echo "COMPLETED_EPISODE_LINES_BEFORE=$(find "$RUN/eval" -maxdepth 1 -type f -name '*_episodes.jsonl' -exec cat {} + 2>/dev/null | wc -l)"
  echo "EVAL_REPORT_PRESENT_BEFORE=$([ -f "$RUN/eval/eval_driver_report.json" ] && echo true || echo false)"
  echo "PIPELINE_REPORT_PRESENT_BEFORE=$([ -f "$RUN/pipeline_report.json" ] && echo true || echo false)"
  echo "PROCESS_TREE_BEFORE"
  ps -eo pid,ppid,pgid,sid,stat,cmd | awk -v sid="$PID" '$4==sid || $1==sid {print}' || true
  echo "GPU_PROCESSES_BEFORE"
  nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory --format=csv,noheader 2>/dev/null || true
} > "$C/owner_shutdown_pre_stop.txt"

if kill -0 "$PID" 2>/dev/null; then
  kill -TERM -- "-$PID" 2>/dev/null || true
  pkill -TERM -s "$PID" 2>/dev/null || true
fi
for _ in $(seq 1 90); do
  if ! ps -eo sid= | awk -v sid="$PID" '$1==sid {found=1} END{exit found?0:1}'; then
    break
  fi
  sleep 1
done
if ps -eo sid= | awk -v sid="$PID" '$1==sid {found=1} END{exit found?0:1}'; then
  pkill -KILL -s "$PID" 2>/dev/null || true
  sleep 3
fi
for _ in $(seq 1 60); do
  ACTIVE=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null || true)
  [ -z "${ACTIVE//[[:space:]]/}" ] && break
  sleep 1
done
ACTIVE=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null || true)
if [ -n "${ACTIVE//[[:space:]]/}" ]; then
  echo "STOP_FAILED_RESIDUAL_GPU_PIDS=$ACTIVE" >&2
  exit 12
fi
{
  echo "STOP_COMPLETED_AT_UTC=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "RUNNER_ALIVE_AFTER=$([ -e /proc/$PID ] && echo true || echo false)"
  echo "COMPLETED_EPISODE_FILES_AFTER=$(find "$RUN/eval" -maxdepth 1 -type f -name '*_episodes.jsonl' | wc -l)"
  echo "COMPLETED_EPISODE_LINES_AFTER=$(find "$RUN/eval" -maxdepth 1 -type f -name '*_episodes.jsonl' -exec cat {} + 2>/dev/null | wc -l)"
  echo "EVAL_REPORT_PRESENT_AFTER=$([ -f "$RUN/eval/eval_driver_report.json" ] && echo true || echo false)"
  echo "PIPELINE_REPORT_PRESENT_AFTER=$([ -f "$RUN/pipeline_report.json" ] && echo true || echo false)"
  echo "GPU_STATE_AFTER"
  nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
} > "$C/owner_shutdown_post_stop.txt"
sha256sum "$C/eval_resume.log" "$C/owner_shutdown_pre_stop.txt" "$C/owner_shutdown_post_stop.txt" > "$C/owner_shutdown_hashes.sha256"
find "$RUN/eval" -maxdepth 1 -type f \( -name '*_episodes.jsonl' -o -name '*_panel_manifest.json' \) -print0 | sort -z | xargs -0 -r sha256sum > "$C/completed_eval_files_at_shutdown.sha256"
echo CONTROLLED_STOP=PASS
cat "$C/owner_shutdown_post_stop.txt"
echo HASHES
cat "$C/owner_shutdown_hashes.sha256"
echo COMPLETED_FILES
cat "$C/completed_eval_files_at_shutdown.sha256"
