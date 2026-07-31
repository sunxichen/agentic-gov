#!/usr/bin/env bash
# PLAN030 P3 GPU-A launcher: split ART-train / vLLM-eval runtimes.
# Preflight (receipt + 14 digests + dual runtime pins) → GPU idle →
# ART train (≤1.5h) → handoff tree hash → vLLM eval (≤4h) → finalizer → residual.
# Fails closed without owner environment gates. No single-process live pipeline.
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
# RUN_ROOT is optional when the receipt pins run_root_prefix (Rule 3). The launcher
# derives a deterministic leaf once and passes the same path to train and eval.

ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
# Dual interpreters — binary SHA alone is insufficient (shared uv CPython).
TRAIN_PYTHON_BIN="${TRAIN_PYTHON_BIN:-/root/autodl-tmp/src/OpenPipe-ART-main/.venv/bin/python}"
EVAL_PYTHON_BIN="${EVAL_PYTHON_BIN:-/root/autodl-tmp/src/OpenPipe-ART-main/vllm_runtime/.venv/bin/python}"
# Preflight may use train python (CPU-only modules).
PREFLIGHT_PYTHON_BIN="${PREFLIGHT_PYTHON_BIN:-$TRAIN_PYTHON_BIN}"
# Wall-clock caps (seconds). Overall 5.5h enforced across train+eval+finalizer.
TRAIN_TIMEOUT_SEC="${TRAIN_TIMEOUT_SEC:-5400}"   # 1.5h
EVAL_TIMEOUT_SEC="${EVAL_TIMEOUT_SEC:-14400}"    # 4.0h
TOTAL_TIMEOUT_SEC="${TOTAL_TIMEOUT_SEC:-19800}"  # 5.5h
cd "$ROOT"
export PYTHONPATH="$ROOT/src:$ROOT${PYTHONPATH:+:$PYTHONPATH}"

# Rule 3: resolve or validate RUN_ROOT from receipt (exact leaf or prefix + timestamp).
NOW_UTC="$(date -u +%Y%m%dT%H%M%SZ)"
if [[ -n "${RUN_ROOT:-}" ]]; then
  [[ "$RUN_ROOT" == /* ]] || {
    echo 'REFUSING: run root must be absolute' >&2
    exit 3
  }
  "$PREFLIGHT_PYTHON_BIN" -m phase6.plan030_receipt_binding validate-run-root \
    --owner-receipt "$OWNER_RECEIPT" \
    --owner-receipt-sha256 "$OWNER_RECEIPT_SHA256" \
    --run-root "$RUN_ROOT" >/dev/null
else
  RUN_ROOT="$("$PREFLIGHT_PYTHON_BIN" -m phase6.plan030_receipt_binding resolve-run-root \
    --owner-receipt "$OWNER_RECEIPT" \
    --owner-receipt-sha256 "$OWNER_RECEIPT_SHA256" \
    --now-utc "$NOW_UTC")"
fi
export RUN_ROOT
echo "resolved_run_root=$RUN_ROOT" >&2
[[ "$RUN_ROOT" == /* ]] || {
  echo 'REFUSING: resolved run root must be absolute' >&2
  exit 3
}

# --- Runtime environment hardening (each item fixes an observed fail-closed stop
# during the first authorized GPU-A execution on 2026-07-31; see
# phase6/artifacts/plan030_p3_gpua_runtime_environment_findings/). ---

# 1. vLLM V1 opens many fds per engine/worker; the default soft limit of 1024
#    aborts engine init with OSError 24.
if [[ "$(ulimit -Sn)" -lt 65535 ]]; then
  ulimit -n 65535 2>/dev/null || ulimit -n "$(ulimit -Hn)" 2>/dev/null || {
    echo 'REFUSING: cannot raise open-file soft limit for vLLM engine init' >&2
    exit 3
  }
fi

# 2. torch inductor invokes `ninja` when vLLM compiles; the binary ships only in
#    the vLLM runtime venv, which is not on PATH. Appended (never prepended) so
#    the absolute dual-interpreter paths above stay authoritative.
VLLM_RUNTIME_BIN="${VLLM_RUNTIME_BIN:-$(dirname "$EVAL_PYTHON_BIN")}"
[[ -x "$VLLM_RUNTIME_BIN/ninja" ]] || {
  echo "REFUSING: ninja not found under $VLLM_RUNTIME_BIN (vLLM inductor compile needs it)" >&2
  exit 3
}
export PATH="$PATH:$VLLM_RUNTIME_BIN"

# 3. Every asset (C15 merged tree, tokenizer, simulator) is local and pinned.
#    Without offline mode Unsloth/transformers reach for the HF hub and stall or
#    fail on a throttled link.
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1

# 4. vLLM workers must not fork after CUDA init (the eval driver imports torch
#    first): "Cannot re-initialize CUDA in forked subprocess".
export VLLM_WORKER_MULTIPROC_METHOD=spawn

run_with_timeout() {
  # Prefer GNU timeout; fail closed if unavailable for live caps.
  local sec="$1"
  shift
  if command -v timeout >/dev/null 2>&1; then
    timeout --signal=TERM --kill-after=30 "$sec" "$@"
  elif command -v gtimeout >/dev/null 2>&1; then
    gtimeout --signal=TERM --kill-after=30 "$sec" "$@"
  else
    echo 'REFUSING: GNU timeout/gtimeout required for wall-clock fail-closed' >&2
    return 3
  fi
}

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

DATA_DIR="${DATA_DIR:-$ROOT/phase6/data/plan030_p3_t6_packet_v1}"
EVIDENCE_HASHES="${EVIDENCE_HASHES:-$ROOT/phase6/artifacts/plan030_p3_t6_evidence/hashes.json}"
PACKET_DIR="${PACKET_DIR:-$ROOT/phase6/cuda-packets/PLAN030-P3-GPUA-FWRP}"
test -f "$EVIDENCE_HASHES" || {
  echo "REFUSING: evidence hashes.json missing: $EVIDENCE_HASHES" >&2
  exit 3
}
test -d "$DATA_DIR" || {
  echo "REFUSING: packet data dir missing: $DATA_DIR" >&2
  exit 3
}
test -x "$TRAIN_PYTHON_BIN" || {
  echo "REFUSING: TRAIN_PYTHON_BIN not executable: $TRAIN_PYTHON_BIN" >&2
  exit 3
}
test -x "$EVAL_PYTHON_BIN" || {
  echo "REFUSING: EVAL_PYTHON_BIN not executable: $EVAL_PYTHON_BIN" >&2
  exit 3
}
# Dual runtimes must differ (path and/or pyvenv.cfg).
[[ "$TRAIN_PYTHON_BIN" != "$EVAL_PYTHON_BIN" ]] || {
  echo 'REFUSING: train and eval interpreters must be distinct paths' >&2
  exit 3
}

# F-T7-01 + CPU preflight only (no model/CUDA import inside these gates).
"$PREFLIGHT_PYTHON_BIN" -m phase6.plan030_p3_t6_executor verify-packet-digests \
  --data-dir "$DATA_DIR" \
  --evidence-hashes "$EVIDENCE_HASHES"
"$PREFLIGHT_PYTHON_BIN" -m phase6.plan030_p3_t6_executor cpu-preflight \
  --owner-receipt "$OWNER_RECEIPT" \
  --owner-receipt-sha256 "$OWNER_RECEIPT_SHA256" \
  --run-root "$RUN_ROOT" \
  --data-dir "$DATA_DIR" \
  --packet-dir "$PACKET_DIR" \
  --evidence-hashes "$EVIDENCE_HASHES"

echo "CPU preflight PASS. Starting split ART-train / vLLM-eval under exact receipt." >&2

# Fail closed without separate launch approval for the train/eval pipeline.
[[ "${PLAN030_P3_GPUA_LAUNCH_APPROVAL:-0}" == 1 ]] || {
  echo 'STOP: PLAN030_P3_GPUA_LAUNCH_APPROVAL unset (exit 4 fail-closed pre-launch)' >&2
  exit 4
}

mkdir -p -- "$RUN_ROOT"
chmod 700 "$RUN_ROOT" || true
OVERALL_START="$(date +%s)"

# --- Train under ART venv (≤1.5h) ---
echo "T8 ART-native train_sft starting under $TRAIN_PYTHON_BIN" >&2
run_with_timeout "$TRAIN_TIMEOUT_SEC" \
  env PLAN030_P3_GPUA_OWNER_APPROVAL=1 \
  "$TRAIN_PYTHON_BIN" -m phase6.plan030_p3_t8_train_driver \
    --owner-receipt "$OWNER_RECEIPT" \
    --owner-receipt-sha256 "$OWNER_RECEIPT_SHA256" \
    --run-root "$RUN_ROOT" \
    --data-dir "$DATA_DIR" \
    --packet-dir "$PACKET_DIR" \
    --evidence-hashes "$EVIDENCE_HASHES" \
    --i-have-owner-approval

TRAIN_REPORT="$RUN_ROOT/train/train_driver_report.json"
test -f "$TRAIN_REPORT" || {
  echo "REFUSING: train report missing: $TRAIN_REPORT" >&2
  exit 5
}
# Mechanical handoff: read checkpoint tree from train report (no re-derivation).
TRAIN_TREE="$("$PREFLIGHT_PYTHON_BIN" -c '
import json, sys
r = json.load(open(sys.argv[1]))
t = r["train_result"]["checkpoint_tree_sha256"]
assert isinstance(t, str) and len(t) == 64 and all(c in "0123456789abcdef" for c in t)
print(t)
' "$TRAIN_REPORT")"
echo "Train complete. checkpoint_tree_sha256=$TRAIN_TREE" >&2
printf '%s\n' "$TRAIN_TREE" >"$RUN_ROOT/train/handoff_checkpoint_tree_sha256.txt"

NOW="$(date +%s)"
ELAPSED=$((NOW - OVERALL_START))
[[ "$ELAPSED" -lt "$TOTAL_TIMEOUT_SEC" ]] || {
  echo "REFUSING: overall wall-clock already exceeded after train ($ELAPSED s)" >&2
  exit 7
}
REMAINING_TOTAL=$((TOTAL_TIMEOUT_SEC - ELAPSED))
# Cap eval by both eval budget and remaining total budget.
EVAL_BUDGET="$EVAL_TIMEOUT_SEC"
if [[ "$REMAINING_TOTAL" -lt "$EVAL_BUDGET" ]]; then
  EVAL_BUDGET="$REMAINING_TOTAL"
fi
[[ "$EVAL_BUDGET" -gt 0 ]] || {
  echo 'REFUSING: no remaining wall-clock budget for eval' >&2
  exit 7
}

# --- Eval under vLLM venv (≤4h, overall residual) ---
echo "T8 K8 eval starting under $EVAL_PYTHON_BIN (timeout ${EVAL_BUDGET}s)" >&2
run_with_timeout "$EVAL_BUDGET" \
  env PLAN030_P3_GPUA_OWNER_APPROVAL=1 \
  "$EVAL_PYTHON_BIN" -m phase6.plan030_p3_t8_eval_driver \
    --owner-receipt "$OWNER_RECEIPT" \
    --owner-receipt-sha256 "$OWNER_RECEIPT_SHA256" \
    --run-root "$RUN_ROOT" \
    --data-dir "$DATA_DIR" \
    --packet-dir "$PACKET_DIR" \
    --evidence-hashes "$EVIDENCE_HASHES" \
    --train-checkpoint-tree-sha256 "$TRAIN_TREE" \
    --i-have-owner-approval

# --- CPU-safe finalizer (any interpreter with phase6; use preflight python) ---
echo "Finalizing split pipeline reports under $PREFLIGHT_PYTHON_BIN" >&2
"$PREFLIGHT_PYTHON_BIN" -m phase6.plan030_p3_t8_pipeline \
  --finalize-split \
  --run-root "$RUN_ROOT" \
  --owner-receipt-sha256 "$OWNER_RECEIPT_SHA256"

echo "PIPELINE_COMPLETE (split ART train + vLLM eval). Zero residual GPU check via trap." >&2
