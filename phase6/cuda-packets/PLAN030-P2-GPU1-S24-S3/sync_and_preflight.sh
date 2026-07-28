#!/usr/bin/env bash
# Exact-input Plan030 P2 GPU-1 packet sync. Never deletes or checks out remotely.
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "$0")/../../.." && pwd)}"
REMOTE_HOST="${REMOTE_HOST:-}"
REMOTE_REPO="${REMOTE_REPO:-/root/autodl-tmp/agentic-gov}"

usage() {
  cat <<'EOF'
Usage: sync_and_preflight.sh [--sync-only]
       sync_and_preflight.sh --remote-preflight --i-have-owner-approval

Sync copies only exact listed paths with rsync; it never removes remote files
or performs a remote destructive operation. Remote preflight remains CPU-only and requires a
written owner receipt and PLAN030_P2_GPU1_OWNER_APPROVAL=1.
EOF
}

quote() { printf '%q' "$1"; }
INPUTS=(
  phase6/plan030_p2_s3_probe_freeze.py
  phase6/plan030_p2_s3_probe_executor.py
  phase6/plan030_p2_s3_probe_report.py
  phase6/plan030_s24_simulator_smoke_executor.py
  phase6/plan030_s24_simulator_smoke_report.py
  phase6/data/sr6_s2min_rare_action_v1/
  phase6/data/plan030_s24_simulator_smoke/
  phase6/data/plan030_p2_admission_v1/
  phase6/data/plan030_p2_s3_probe_v1/
  phase6/cuda-packets/PLAN030-P2-GPU1-S24-S3/
)

require_inputs() {
  local item
  for item in "${INPUTS[@]}"; do
    [[ -e "$REPO_ROOT/$item" ]] || { echo "REFUSING: required packet input missing" >&2; exit 4; }
  done
}

sync_inputs() {
  [[ -n "$REMOTE_HOST" ]] || { echo "REFUSING: REMOTE_HOST is required" >&2; exit 3; }
  require_inputs
  (
    cd "$REPO_ROOT"
    # --relative keeps paths bounded beneath REMOTE_REPO. No removal option.
    rsync -a --mkpath --protect-args --relative "${INPUTS[@]}" "$REMOTE_HOST:$REMOTE_REPO/"
  )
  echo "SYNC COMPLETE: exact packet inputs copied; no remote command ran."
}

mode="sync"
case "${1:-}" in
  ""|--sync-only) ;;
  --remote-preflight) mode="preflight"; shift ;;
  -h|--help) usage; exit 0 ;;
  *) echo "REFUSING: unknown argument" >&2; exit 2 ;;
esac
if [[ "$mode" == "sync" ]]; then sync_inputs; exit 0; fi
[[ "${1:-}" == "--i-have-owner-approval" && "$#" == 1 ]] || { echo "REFUSING: acknowledgement required" >&2; exit 3; }
[[ "${PLAN030_P2_GPU1_OWNER_APPROVAL:-0}" == 1 ]] || { echo "REFUSING: owner environment gate unset" >&2; exit 3; }
: "${OWNER_RECEIPT:?REFUSING: owner receipt path required}"
: "${OWNER_RECEIPT_SHA256:?REFUSING: owner receipt SHA-256 required}"
: "${RUN_ROOT:?REFUSING: owner-bound run root required}"
[[ -n "$REMOTE_HOST" ]] || { echo "REFUSING: REMOTE_HOST is required" >&2; exit 3; }
LOCAL_COMMIT="$(git -C "$REPO_ROOT" rev-parse HEAD)"
sync_inputs
REMOTE_COMMAND="cd -- $(quote "$REMOTE_REPO") && test \$(git rev-parse HEAD) = $(quote "$LOCAL_COMMIT") && test -z \"\$(git status --porcelain --untracked-files=all)\" && PYTHONPATH=$(quote "$REMOTE_REPO/src:$REMOTE_REPO") $(quote "${REMOTE_PYTHON_BIN:-$REMOTE_REPO/.venv/bin/python}") -m phase6.plan030_p2_s3_probe_executor --cpu-dry-run --receipt $(quote "$OWNER_RECEIPT") --receipt-sha256 $(quote "$OWNER_RECEIPT_SHA256") --packet $(quote "$REMOTE_REPO/phase6/cuda-packets/PLAN030-P2-GPU1-S24-S3/task_packet.md") --data-dir $(quote "$REMOTE_REPO/phase6/data/plan030_p2_s3_probe_v1") --admission-dir $(quote "$REMOTE_REPO/phase6/data/plan030_p2_admission_v1") --implementation-commit $(quote "$LOCAL_COMMIT") --i-have-owner-approval"
ssh "$REMOTE_HOST" "$REMOTE_COMMAND"
echo "REMOTE CPU preflight passed. STOP: no model, S2.4, or S3 execution ran."
