#!/usr/bin/env bash
# Plan030 S2.4 packet: exact-input sync only by default; no rollout is bundled.
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "$0")/../../.." && pwd)}"
REMOTE_REPO="${REMOTE_REPO:-/root/autodl-tmp/agentic-gov}"
REMOTE_HOST="${REMOTE_HOST:-}"

usage() {
  cat <<'EOF'
Usage:
  sync_and_preflight.sh [--sync-only]
      Sync only the exact S2.4 code, immutable source, freeze, evidence, and
      packet inputs to REMOTE_HOST:REMOTE_REPO, then stop.
  sync_and_preflight.sh --remote-preflight --i-have-owner-approval
      Sync those exact inputs, then run CPU-only host-preflight in that same
      remote checkout. This never launches a model, simulator, GPU, or smoke.

REMOTE_REPO defaults to /root/autodl-tmp/agentic-gov. REMOTE_HOST is required
for either mode. Remote preflight additionally requires the owner environment
gate, APPROVAL_RECEIPT_SHA256, model/simulator identities, ARTIFACT_ROOT, and a
pre-existing REMOTE_APPROVAL_RECEIPT path on that same host. No receipt contents are copied
or printed by this script.
EOF
}

quote() {
  printf '%q' "$1"
}

INPUTS=(
  phase6/plan030_s24_simulator_smoke_freeze.py
  phase6/plan030_s24_simulator_smoke_executor.py
  phase6/plan030_s24_simulator_smoke_report.py
  phase6/data/sr6_s2min_rare_action_v1/
  phase6/data/plan030_s24_simulator_smoke/
  phase6/artifacts/plan030_s24_simulator_smoke_freeze_evidence/
  phase6/cuda-packets/PLAN030-S24-SIMULATOR-SMOKE/
)

ensure_sync_inputs() {
  local input
  for input in "${INPUTS[@]}"; do
    if [[ ! -e "$REPO_ROOT/$input" ]]; then
      echo "REFUSING: required sync input is missing" >&2
      exit 4
    fi
  done
}

sync_exact_inputs() {
  if [[ -z "$REMOTE_HOST" ]]; then
    echo "REFUSING: REMOTE_HOST is required for sync-only transfer" >&2
    exit 3
  fi
  ensure_sync_inputs
  (
    cd "$REPO_ROOT"
    # --relative preserves repo-relative paths; no --delete or remote command
    # can mutate unrelated checkout content.
    rsync -a --mkpath --protect-args --relative "${INPUTS[@]}" "$REMOTE_HOST:$REMOTE_REPO/"
  )
  echo "SYNC-ONLY COMPLETE: exact S2.4 inputs copied to $REMOTE_HOST:$REMOTE_REPO; no remote command ran."
}

mode="sync-only"
case "${1:-}" in
  ""|--sync-only) ;;
  --remote-preflight) mode="remote-preflight"; shift ;;
  --help|-h) usage; exit 0 ;;
  *) echo "REFUSING: unknown argument" >&2; usage >&2; exit 2 ;;
esac

if [[ "$mode" == "sync-only" ]]; then
  sync_exact_inputs
  exit 0
fi

ACK=0
for arg in "$@"; do
  case "$arg" in
    --i-have-owner-approval) ACK=1 ;;
    *) echo "REFUSING: unknown remote-preflight argument" >&2; exit 2 ;;
  esac
done
if [[ "$ACK" != 1 ]]; then
  echo "REFUSING: missing --i-have-owner-approval" >&2
  exit 3
fi
if [[ "${PLAN030_S24_SIMULATOR_SMOKE_OWNER_APPROVAL:-0}" != 1 ]]; then
  echo "REFUSING: written owner approval environment gate is not set" >&2
  exit 3
fi
: "${APPROVAL_RECEIPT_SHA256:?REFUSING: caller-supplied receipt SHA-256 required}"
: "${MODEL_IDENTITY_JSON:?REFUSING: model identity declaration required}"
: "${SIMULATOR_IDENTITY_JSON:?REFUSING: simulator identity declaration required}"
: "${ARTIFACT_ROOT:?REFUSING: owner-supplied retained artifact root required}"
: "${REMOTE_APPROVAL_RECEIPT:?REFUSING: remote written approval receipt path required}"
if [[ -z "$REMOTE_HOST" ]]; then
  echo "REFUSING: REMOTE_HOST is required for remote preflight" >&2
  exit 3
fi

LOCAL_COMMIT="$(git -C "$REPO_ROOT" rev-parse HEAD)"
sync_exact_inputs

REMOTE_FREEZE="$REMOTE_REPO/phase6/data/plan030_s24_simulator_smoke/smoke_freeze.json"
REMOTE_PACKET="$REMOTE_REPO/phase6/cuda-packets/PLAN030-S24-SIMULATOR-SMOKE/launch_s24_simulator_smoke.sh"
REMOTE_PYTHON_BIN="${REMOTE_PYTHON_BIN:-$REMOTE_REPO/.venv/bin/python}"
REMOTE_ARTIFACT_ROOT="${REMOTE_ARTIFACT_ROOT:-$ARTIFACT_ROOT}"
REMOTE_COMMAND="cd -- $(quote "$REMOTE_REPO") && test \$(git rev-parse HEAD) = $(quote "$LOCAL_COMMIT") && test -z \"\$(git status --porcelain --untracked-files=all)\" && test -n $(quote "$REMOTE_ARTIFACT_ROOT") && PYTHONPATH=$(quote "$REMOTE_REPO/src:$REMOTE_REPO") $(quote "$REMOTE_PYTHON_BIN") -m phase6.plan030_s24_simulator_smoke_executor host-preflight --freeze $(quote "$REMOTE_FREEZE") --approval-receipt $(quote "$REMOTE_APPROVAL_RECEIPT") --approval-receipt-sha256 $(quote "$APPROVAL_RECEIPT_SHA256") --packet $(quote "$REMOTE_PACKET") --model-identity $(quote "$MODEL_IDENTITY_JSON") --simulator-identity $(quote "$SIMULATOR_IDENTITY_JSON")"
ssh "$REMOTE_HOST" "$REMOTE_COMMAND"
echo "REMOTE CPU preflight passed in $REMOTE_REPO. STOP: no smoke execution is authorized or bundled."
