#!/usr/bin/env bash
# PLAN030 P3 GPU-A launcher: receipt + digests → GPU idle → train → eval → residual.
# Fails closed without owner environment gates. CPU preflight never loads models.
set -euo pipefail

[[ "${PLAN030_P3_GPUA_OWNER_APPROVAL:-0}" == 1 ]] || {
  echo 'REFUSING: PLAN030_P3_GPUA_OWNER_APPROVAL unset' >&2
  exit 3
}
[[ "${1:-}" == "--i-have-owner-approval" && "$#" == 1 ]] || {
  echo 'usage: launch_gpua_fwrp.sh --i-have-owner-approval' >&2
  exit 3
}
: "${OWNER_RECEIPT:?REFUSING: canonical owner receipt path required}"
: "${OWNER_RECEIPT_SHA256:?REFUSING: exact out-of-band receipt SHA required}"
: "${RUN_ROOT:?REFUSING: receipt-bound new run root required}"

ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-/root/autodl-tmp/src/OpenPipe-ART-main/.venv/bin/python}"
cd "$ROOT"
export PYTHONPATH="$ROOT/src:$ROOT${PYTHONPATH:+:$PYTHONPATH}"

check_gpu_cleanup() {
  command -v nvidia-smi >/dev/null 2>&1 || {
    echo 'REFUSING: nvidia-smi unavailable for residual-process check' >&2
    return 6
  }
  local active
  active="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" || return 6
  [[ -z "${active//[[:space:]]/}" ]] || {
    echo 'STOP: residual GPU compute process after GPU-A child exit' >&2
    return 6
  }
}

# Pre-launch idle check before any backend import.
command -v nvidia-smi >/dev/null 2>&1 || {
  echo 'REFUSING: nvidia-smi unavailable for pre-launch idle check' >&2
  exit 6
}
PRE_ACTIVE="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null || true)"
[[ -z "${PRE_ACTIVE//[[:space:]]/}" ]] || {
  echo "REFUSING: GPU not idle before launch: ${PRE_ACTIVE}" >&2
  exit 6
}

trap 'status=$?; check_gpu_cleanup || status=$?; exit "$status"' EXIT

# F-T7-01 + CPU preflight only (no model/CUDA import inside these gates).
DATA_DIR="${DATA_DIR:-$ROOT/phase6/data/plan030_p3_t6_packet_v1}"
EVIDENCE_HASHES="${EVIDENCE_HASHES:-$ROOT/phase6/artifacts/plan030_p3_t6_evidence/hashes.json}"
test -f "$EVIDENCE_HASHES" || {
  echo "REFUSING: evidence hashes.json missing: $EVIDENCE_HASHES" >&2
  exit 3
}
test -d "$DATA_DIR" || {
  echo "REFUSING: packet data dir missing: $DATA_DIR" >&2
  exit 3
}
"$PYTHON_BIN" -m phase6.plan030_p3_t6_executor verify-packet-digests \
  --data-dir "$DATA_DIR" \
  --evidence-hashes "$EVIDENCE_HASHES"
"$PYTHON_BIN" -m phase6.plan030_p3_t6_executor cpu-preflight \
  --owner-receipt "$OWNER_RECEIPT" \
  --owner-receipt-sha256 "$OWNER_RECEIPT_SHA256" \
  --run-root "$RUN_ROOT" \
  --data-dir "$DATA_DIR" \
  --evidence-hashes "$EVIDENCE_HASHES"

echo "CPU preflight PASS. Starting T8 train + K8 eval pipeline under exact receipt." >&2

# Fail closed without separate launch approval for the train/eval pipeline.
[[ "${PLAN030_P3_GPUA_LAUNCH_APPROVAL:-0}" == 1 ]] || {
  echo 'STOP: PLAN030_P3_GPUA_LAUNCH_APPROVAL unset (exit 4 fail-closed pre-launch)' >&2
  exit 4
}

# receipt + 14 digests (done) → GPU idle (done) → train → train-output identity →
# eval both arms → zero-residual (trap) → evidence pack written under RUN_ROOT.
"$PYTHON_BIN" -m phase6.plan030_p3_t8_pipeline \
  --owner-receipt "$OWNER_RECEIPT" \
  --owner-receipt-sha256 "$OWNER_RECEIPT_SHA256" \
  --run-root "$RUN_ROOT" \
  --data-dir "$DATA_DIR" \
  --packet-dir "$ROOT/phase6/cuda-packets/PLAN030-P3-GPUA-FWRP" \
  --evidence-hashes "$EVIDENCE_HASHES" \
  --i-have-owner-approval \
  --i-have-owner-launch-approval
