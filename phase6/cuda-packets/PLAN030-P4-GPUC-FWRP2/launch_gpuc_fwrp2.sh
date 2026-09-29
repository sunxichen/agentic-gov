#!/usr/bin/env bash
# PLAN030 P4 GPU-C launcher: ART train → PEFT merge → vLLM eval (C15 → C15-FWRP2).
# Calls only P4 modules. Do not execute without owner receipt + dual env gates.
set -euo pipefail

[[ "${PLAN030_P4_GPUC_OWNER_APPROVAL:-0}" == 1 ]] || {
  echo 'REFUSING: PLAN030_P4_GPUC_OWNER_APPROVAL unset' >&2
  exit 3
}
[[ "${1:-}" == "--i-have-owner-approval" && "$#" == 1 ]] || {
  echo 'usage: launch_gpuc_fwrp2.sh --i-have-owner-approval' >&2
  exit 3
}
: "${OWNER_RECEIPT:?REFUSING: canonical owner receipt path required}"
: "${OWNER_RECEIPT_SHA256:?REFUSING: exact out-of-band receipt SHA required}"

ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
TRAIN_PYTHON_BIN="${TRAIN_PYTHON_BIN:-/root/autodl-tmp/src/OpenPipe-ART-main/.venv/bin/python}"
EVAL_PYTHON_BIN="${EVAL_PYTHON_BIN:-/root/autodl-tmp/src/OpenPipe-ART-main/vllm_runtime/.venv/bin/python}"
PREFLIGHT_PYTHON_BIN="${PREFLIGHT_PYTHON_BIN:-$TRAIN_PYTHON_BIN}"
# Wall-clock: train 1.5h + merge 0.5h + eval 4h must fit total 5.5h.
TRAIN_TIMEOUT_SEC="${TRAIN_TIMEOUT_SEC:-5400}"
MERGE_TIMEOUT_SEC="${MERGE_TIMEOUT_SEC:-1800}"
EVAL_TIMEOUT_SEC="${EVAL_TIMEOUT_SEC:-14400}"
TOTAL_TIMEOUT_SEC="${TOTAL_TIMEOUT_SEC:-19800}"
cd "$ROOT"
export PYTHONPATH="$ROOT/src:$ROOT${PYTHONPATH:+:$PYTHONPATH}"

# Rule 3: resolve or validate RUN_ROOT from receipt (exact leaf or prefix + timestamp).
# Never invent an unbound leaf; shell alone is not authority.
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

if [[ "$(ulimit -Sn)" -lt 65535 ]]; then
  ulimit -n 65535 2>/dev/null || ulimit -n "$(ulimit -Hn)" 2>/dev/null || {
    echo 'REFUSING: cannot raise open-file soft limit' >&2
    exit 3
  }
fi
VLLM_RUNTIME_BIN="${VLLM_RUNTIME_BIN:-$(dirname "$EVAL_PYTHON_BIN")}"
[[ -x "$VLLM_RUNTIME_BIN/ninja" ]] || {
  echo "REFUSING: ninja not found under $VLLM_RUNTIME_BIN" >&2
  exit 3
}
export PATH="$PATH:$VLLM_RUNTIME_BIN"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn

run_with_timeout() {
  local sec="$1"; shift
  if command -v timeout >/dev/null 2>&1; then
    timeout --signal=TERM --kill-after=30 "$sec" "$@"
  elif command -v gtimeout >/dev/null 2>&1; then
    gtimeout --signal=TERM --kill-after=30 "$sec" "$@"
  else
    echo 'REFUSING: GNU timeout/gtimeout required' >&2
    return 3
  fi
}

check_gpu_cleanup() {
  command -v nvidia-smi >/dev/null 2>&1 || {
    echo 'REFUSING: nvidia-smi unavailable for residual check' >&2
    return 6
  }
  local active
  active="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" || return 6
  [[ -z "${active//[[:space:]]/}" ]] || {
    echo 'STOP: residual GPU compute process after GPU-C child exit' >&2
    return 6
  }
}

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

DATA_DIR="${DATA_DIR:-$ROOT/phase6/data/plan030_p4_t3_packet_v1}"
EVIDENCE_DIR="${EVIDENCE_DIR:-$ROOT/phase6/artifacts/plan030_p4_t3_packet_evidence}"
EVIDENCE_HASHES="${EVIDENCE_HASHES:-$EVIDENCE_DIR/hashes.json}"
test -f "$EVIDENCE_HASHES" || { echo "REFUSING: hashes missing: $EVIDENCE_HASHES" >&2; exit 3; }
test -d "$DATA_DIR" || { echo "REFUSING: data dir missing: $DATA_DIR" >&2; exit 3; }
test -x "$TRAIN_PYTHON_BIN" || { echo "REFUSING: TRAIN_PYTHON_BIN" >&2; exit 3; }
test -x "$EVAL_PYTHON_BIN" || { echo "REFUSING: EVAL_PYTHON_BIN" >&2; exit 3; }
[[ "$TRAIN_PYTHON_BIN" != "$EVAL_PYTHON_BIN" ]] || {
  echo 'REFUSING: train and eval interpreters must be distinct' >&2
  exit 3
}

"$PREFLIGHT_PYTHON_BIN" -m phase6.plan030_p4_t3_packet --verify \
  --data-dir "$DATA_DIR" --evidence-dir "$EVIDENCE_DIR" >/dev/null
"$PREFLIGHT_PYTHON_BIN" -m phase6.plan030_p4_t3_train_driver --preflight --data-dir "$DATA_DIR" >/dev/null
"$PREFLIGHT_PYTHON_BIN" -m phase6.plan030_p4_t3_eval_driver --preflight --data-dir "$DATA_DIR" >/dev/null
"$PREFLIGHT_PYTHON_BIN" - <<PY
import hashlib
from pathlib import Path
p = Path("$OWNER_RECEIPT")
assert p.is_file() and not p.is_symlink(), "receipt missing"
actual = hashlib.sha256(p.read_bytes()).hexdigest()
assert actual == "$OWNER_RECEIPT_SHA256", f"receipt sha mismatch"
print("receipt_sha_ok", actual)
PY

echo "CPU preflight PASS." >&2
[[ "${PLAN030_P4_GPUC_LAUNCH_APPROVAL:-0}" == 1 ]] || {
  echo 'STOP: PLAN030_P4_GPUC_LAUNCH_APPROVAL unset' >&2
  exit 4
}

mkdir -p -- "$RUN_ROOT"
chmod 700 "$RUN_ROOT" || true
OVERALL_START="$(date +%s)"

remaining_total() {
  local now elapsed
  now="$(date +%s)"
  elapsed=$((now - OVERALL_START))
  echo $((TOTAL_TIMEOUT_SEC - elapsed))
}

# --- 1) ART train ---
echo "P4-T3 ART-native train_sft under $TRAIN_PYTHON_BIN" >&2
run_with_timeout "$TRAIN_TIMEOUT_SEC" \
  env PLAN030_P4_GPUC_OWNER_APPROVAL=1 PLAN030_P4_GPUC_LAUNCH_APPROVAL=1 \
  "$TRAIN_PYTHON_BIN" -m phase6.plan030_p4_t3_live_train \
    --live-execute \
    --owner-receipt "$OWNER_RECEIPT" \
    --owner-receipt-sha256 "$OWNER_RECEIPT_SHA256" \
    --run-root "$RUN_ROOT" \
    --data-dir "$DATA_DIR" \
    --i-have-owner-approval

TRAIN_REPORT="$RUN_ROOT/train/train_driver_report.json"
test -f "$TRAIN_REPORT" || { echo "REFUSING: train report missing" >&2; exit 5; }
read -r ADAPTER_PATH ADAPTER_TREE LABEL ROWS STEPS < <("$PREFLIGHT_PYTHON_BIN" -c '
import json, sys
r = json.load(open(sys.argv[1]))
t = r["train_result"]
assert t["checkpoint_label"] == "C15-FWRP2"
assert t["row_count"] == 480
assert t["optimizer_steps"] == 240
assert t.get("p3_run_art_native_train_sft_used") is not True
path = t.get("adapter_path") or t["checkpoint_dir"]
assert path.endswith("C15-FWRP2") or "/C15-FWRP2" in path
print(path, t["checkpoint_tree_sha256"], t["checkpoint_label"], t["row_count"], t["optimizer_steps"])
' "$TRAIN_REPORT")
echo "Train complete. adapter=$ADAPTER_PATH tree=$ADAPTER_TREE label=$LABEL rows=$ROWS steps=$STEPS" >&2
printf '%s\n' "$ADAPTER_TREE" >"$RUN_ROOT/train/handoff_adapter_tree_sha256.txt"
printf '%s\n' "$ADAPTER_PATH" >"$RUN_ROOT/train/handoff_adapter_path.txt"
test -d "$ADAPTER_PATH" || { echo "REFUSING: adapter dir missing: $ADAPTER_PATH" >&2; exit 5; }

# --- 2) PEFT merge ---
REM="$(remaining_total)"
[[ "$REM" -gt 0 ]] || { echo 'REFUSING: no remaining wall-clock for merge' >&2; exit 7; }
MERGE_BUDGET="$MERGE_TIMEOUT_SEC"
[[ "$REM" -lt "$MERGE_BUDGET" ]] && MERGE_BUDGET="$REM"
MERGED_OUT="$RUN_ROOT/merged/C15-FWRP2"
echo "P4-T3 PEFT merge under $TRAIN_PYTHON_BIN (timeout ${MERGE_BUDGET}s)" >&2
run_with_timeout "$MERGE_BUDGET" \
  env PLAN030_P4_GPUC_OWNER_APPROVAL=1 PLAN030_P4_GPUC_LAUNCH_APPROVAL=1 \
  "$TRAIN_PYTHON_BIN" -m phase6.plan030_p4_t3_merge \
    --live-execute \
    --owner-receipt "$OWNER_RECEIPT" \
    --owner-receipt-sha256 "$OWNER_RECEIPT_SHA256" \
    --adapter-path "$ADAPTER_PATH" \
    --adapter-tree-sha256 "$ADAPTER_TREE" \
    --output-path "$MERGED_OUT" \
    --run-root "$RUN_ROOT" \
    --data-dir "$DATA_DIR" \
    --i-have-owner-approval

MERGE_REPORT="$RUN_ROOT/merged/merge_report.json"
test -f "$MERGE_REPORT" || { echo "REFUSING: merge report missing" >&2; exit 5; }
MERGED_TREE="$("$PREFLIGHT_PYTHON_BIN" -c '
import json, sys
r = json.load(open(sys.argv[1]))
assert r["merge_executed"] is True
m = r["merged"]
assert "C15-FWRP2" in m["path"]
assert len(m["tree_sha256"]) == 64
print(m["tree_sha256"])
' "$MERGE_REPORT")"
echo "Merge complete. merged=$MERGED_OUT tree=$MERGED_TREE" >&2
printf '%s\n' "$MERGED_TREE" >"$RUN_ROOT/merged/handoff_merged_tree_sha256.txt"
test -d "$MERGED_OUT" || { echo "REFUSING: merged dir missing" >&2; exit 5; }

# --- 3) vLLM eval ---
REM="$(remaining_total)"
[[ "$REM" -gt 0 ]] || { echo 'REFUSING: no remaining wall-clock for eval' >&2; exit 7; }
EVAL_BUDGET="$EVAL_TIMEOUT_SEC"
[[ "$REM" -lt "$EVAL_BUDGET" ]] && EVAL_BUDGET="$REM"
echo "P4-T3 K8 eval under $EVAL_PYTHON_BIN (timeout ${EVAL_BUDGET}s)" >&2
run_with_timeout "$EVAL_BUDGET" \
  env PLAN030_P4_GPUC_OWNER_APPROVAL=1 PLAN030_P4_GPUC_LAUNCH_APPROVAL=1 \
  "$EVAL_PYTHON_BIN" -m phase6.plan030_p4_t3_live_eval \
    --live-execute \
    --owner-receipt "$OWNER_RECEIPT" \
    --owner-receipt-sha256 "$OWNER_RECEIPT_SHA256" \
    --run-root "$RUN_ROOT" \
    --data-dir "$DATA_DIR" \
    --train-checkpoint-dir "$ADAPTER_PATH" \
    --train-checkpoint-tree-sha256 "$ADAPTER_TREE" \
    --merged-path "$MERGED_OUT" \
    --merged-tree-sha256 "$MERGED_TREE" \
    --i-have-owner-approval

# --- 4) Finalizer ---
echo "Finalizing pipeline under $PREFLIGHT_PYTHON_BIN" >&2
"$PREFLIGHT_PYTHON_BIN" -m phase6.plan030_p4_t3_pipeline \
  --finalize-split \
  --run-root "$RUN_ROOT" \
  --owner-receipt-sha256 "$OWNER_RECEIPT_SHA256"

echo "PIPELINE_COMPLETE (train + merge + eval). Residual GPU check via trap." >&2
