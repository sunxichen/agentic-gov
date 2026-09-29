#!/usr/bin/env bash
# Plan030 S2.4 simulator smoke packet. Prepare-only until a receipt is verified.
set -euo pipefail

if [[ "$#" -eq 0 ]]; then
  echo "SYNC-ONLY STOP: no current authorization and no smoke execution is bundled." >&2
  exit 0
fi

ACK=0
for arg in "$@"; do
  case "$arg" in
    --i-have-owner-approval) ACK=1 ;;
    --help|-h)
      cat <<'EOF'
Usage (CPU preflight only; no execution adapter is bundled):
  PLAN030_S24_SIMULATOR_SMOKE_OWNER_APPROVAL=1 bash launch_s24_simulator_smoke.sh \
    --i-have-owner-approval

Required environment: APPROVAL_RECEIPT, APPROVAL_RECEIPT_SHA256, MODEL_IDENTITY_JSON, SIMULATOR_IDENTITY_JSON, ARTIFACT_ROOT.
The caller must provide the receipt's exact SHA-256; the receipt must bind exact commit, packet SHA, freeze SHA, 20 tasks, model and
simulator identities, and the one-episode/no-training scope. Flags/env alone do
not authorize execution. No token/key/secret value may be placed in a receipt.
No simulator retraining, GPU/model launch, external provider call, or free-rollout occurs here.
EOF
      exit 0 ;;
  esac
done
if [[ "$ACK" != 1 ]]; then
  echo "REFUSING: missing --i-have-owner-approval" >&2
  exit 3
fi
if [[ "${PLAN030_S24_SIMULATOR_SMOKE_OWNER_APPROVAL:-0}" != 1 ]]; then
  echo "REFUSING: set PLAN030_S24_SIMULATOR_SMOKE_OWNER_APPROVAL=1 after written owner approval" >&2
  exit 3
fi
: "${APPROVAL_RECEIPT:?REFUSING: written approval receipt path required}"
: "${APPROVAL_RECEIPT_SHA256:?REFUSING: caller-supplied receipt SHA-256 required}"
: "${MODEL_IDENTITY_JSON:?REFUSING: model identity declaration required}"
: "${SIMULATOR_IDENTITY_JSON:?REFUSING: simulator identity declaration required}"
: "${ARTIFACT_ROOT:?REFUSING: owner-supplied retained artifact root required}"

REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "$0")/../../.." && pwd)}"
PACKET="$REPO_ROOT/phase6/cuda-packets/PLAN030-S24-SIMULATOR-SMOKE/launch_s24_simulator_smoke.sh"
FREEZE="$REPO_ROOT/phase6/data/plan030_s24_simulator_smoke/smoke_freeze.json"
PYTHON_BIN="${PYTHON_BIN:-$REPO_ROOT/.venv/bin/python}"
cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT/src:$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"

# CPU-only: validates source, freeze, commit, exact schedule and receipt before
# any lazy deployment model loader can be reached. ARTIFACT_ROOT is required for
# a future adapter to atomically retain transcript/evidence pairs; this packet
# does not start a smoke or create deployment artifacts.
"$PYTHON_BIN" -m phase6.plan030_s24_simulator_smoke_executor host-preflight \
  --freeze "$FREEZE" --approval-receipt "$APPROVAL_RECEIPT" \
  --approval-receipt-sha256 "$APPROVAL_RECEIPT_SHA256" --packet "$PACKET" \
  --model-identity "$MODEL_IDENTITY_JSON" --simulator-identity "$SIMULATOR_IDENTITY_JSON"
echo "CPU preflight passed. STOP: no deployment adapter or free-rollout is launched by this packet."
