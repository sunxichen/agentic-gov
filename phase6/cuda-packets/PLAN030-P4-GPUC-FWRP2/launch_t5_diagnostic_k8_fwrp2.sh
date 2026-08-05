#!/usr/bin/env bash
# Thin owner-gated wrapper for the additive T5 diagnostic K8 FWRP2 authority.
set -euo pipefail

[[ "${PLAN030_P4_T5_DIAGNOSTIC_K8_OWNER_APPROVAL:-0}" == 1 ]] || {
  echo "REFUSING: ${PLAN030_P4_T5_DIAGNOSTIC_K8_OWNER_APPROVAL} unset" >&2
  exit 3
}
[[ "${PLAN030_P4_T5_DIAGNOSTIC_K8_LIVE_EXECUTION:-0}" == 1 ]] || {
  echo "REFUSING: ${PLAN030_P4_T5_DIAGNOSTIC_K8_LIVE_EXECUTION} unset" >&2
  exit 3
}
[[ "${1:-}" == "--i-have-owner-approval" && "$#" == 1 ]] || {
  echo "usage: launch_t5_diagnostic_k8_fwrp2.sh --i-have-owner-approval" >&2
  exit 3
}

: "${OWNER_RECEIPT:?REFUSING: exact T5 owner receipt path required}"
: "${OWNER_RECEIPT_SHA256:?REFUSING: exact T5 owner receipt SHA required}"
: "${RUNTIME_MANIFEST:?REFUSING: exact T5 runtime manifest path required}"
: "${RUNTIME_MANIFEST_SHA256:?REFUSING: exact T5 runtime manifest SHA required}"
: "${SIMULATOR_REBIND_RECEIPT:?REFUSING: exact simulator rebind receipt path required}"
: "${SIMULATOR_REBIND_RECEIPT_SHA256:?REFUSING: exact simulator rebind receipt SHA required}"

ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python}"
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT/phase6/artifacts/plan030_p4_t5_runtime_output}"
IDENTITY_PATH="${IDENTITY_PATH:-$OUTPUT_DIR/execution_identity.json}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-/root/autodl-tmp/runs/plan030_p4_gpuc/2bdfb5c17994-20260803T133152Z/merged/C15-FWRP2}"

cd "$ROOT"
export PYTHONPATH="$ROOT/src:$ROOT${PYTHONPATH:+:$PYTHONPATH}"
exec "$PYTHON_BIN" -m phase6.plan030_p4_t6_fwrp2_executor dual-worker \
  --output-dir "$OUTPUT_DIR" \
  --identity "$IDENTITY_PATH" \
  --owner-receipt "$OWNER_RECEIPT" \
  --runtime-manifest "$RUNTIME_MANIFEST" \
  --owner-receipt-sha256 "$OWNER_RECEIPT_SHA256" \
  --runtime-manifest-sha256 "$RUNTIME_MANIFEST_SHA256" \
  --simulator-rebind-receipt "$SIMULATOR_REBIND_RECEIPT" \
  --simulator-rebind-receipt-sha256 "$SIMULATOR_REBIND_RECEIPT_SHA256" \
  --fwrp2-checkpoint "$CHECKPOINT_PATH"
