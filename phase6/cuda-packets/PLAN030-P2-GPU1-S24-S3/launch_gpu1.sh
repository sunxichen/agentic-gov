#!/usr/bin/env bash
# Owner-gated one-session S2.4 then S3 launcher. No adapter is bundled.
set -euo pipefail

if [[ "$#" -eq 0 ]]; then
  echo "STOP: CPU packet only; no GPU-1 authorization or deployment adapter supplied." >&2
  exit 0
fi
[[ "$#" == 1 && "$1" == "--i-have-owner-approval" ]] || { echo "REFUSING: acknowledgement required" >&2; exit 3; }
[[ "${PLAN030_P2_GPU1_OWNER_APPROVAL:-0}" == 1 ]] || { echo "REFUSING: owner environment gate unset" >&2; exit 3; }
: "${OWNER_RECEIPT:?REFUSING: owner receipt path required}"
: "${OWNER_RECEIPT_SHA256:?REFUSING: owner receipt SHA-256 required}"
: "${RUN_ROOT:?REFUSING: receipt-bound run root required}"
: "${S24_EXECUTOR_COMMAND:?REFUSING: owner-approved S2.4 deployment command required}"
: "${S3_EXECUTOR_COMMAND:?REFUSING: owner-approved S3 deployment command required}"

REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "$0")/../../.." && pwd)}"
PACKET="$REPO_ROOT/phase6/cuda-packets/PLAN030-P2-GPU1-S24-S3/task_packet.md"
PYTHON_BIN="${PYTHON_BIN:-$REPO_ROOT/.venv/bin/python}"
cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT/src:$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
COMMIT="$(git rev-parse HEAD)"

require_no_gpu_compute_processes() {
  local phase="$1"
  local active
  command -v nvidia-smi >/dev/null 2>&1 || {
    echo "REFUSING: nvidia-smi unavailable while checking $phase resource release" >&2
    exit 6
  }
  active="$(nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name --format=csv,noheader 2>/dev/null)" || {
    echo "REFUSING: unable to inspect GPU compute processes after $phase" >&2
    exit 6
  }
  [[ -z "${active//[[:space:]]/}" ]] || {
    echo "STOP: GPU compute processes remain after $phase; S3/downstream execution is blocked." >&2
    exit 6
  }
}

# CPU-only check before either command can load a backend; refuses busy GPUs.
"$PYTHON_BIN" -m phase6.plan030_p2_s3_probe_executor --cpu-dry-run \
  --receipt "$OWNER_RECEIPT" --receipt-sha256 "$OWNER_RECEIPT_SHA256" \
  --packet "$PACKET" --implementation-commit "$COMMIT" --i-have-owner-approval

mkdir -p "$RUN_ROOT/s24" "$RUN_ROOT/s3"
# These commands are owner-supplied deployment adapters; no shell expansion of
# receipt data occurs here. They must retain separate evidence roots.
"$S24_EXECUTOR_COMMAND" "$RUN_ROOT/s24"
"$PYTHON_BIN" -m phase6.plan030_s24_simulator_smoke_report \
  --freeze phase6/data/plan030_s24_simulator_smoke/smoke_freeze.json \
  --episodes "$RUN_ROOT/s24/episodes.jsonl" --artifact-root "$RUN_ROOT/s24" \
  --output "$RUN_ROOT/s24/strict_report.json"
S24_STATUS="$("$PYTHON_BIN" -c 'import json,sys; print(json.load(open(sys.argv[1]))["status"])' "$RUN_ROOT/s24/strict_report.json")"
[[ "$S24_STATUS" == "PASS_STRICT_S2_4_SIMULATOR_SMOKE" ]] || { echo "STOP: S2.4 strict report failed; S3 not started." >&2; exit 5; }
require_no_gpu_compute_processes "S2.4"

"$S3_EXECUTOR_COMMAND" "$RUN_ROOT/s3"
"$PYTHON_BIN" -m phase6.plan030_p2_s3_probe_report \
  --data-dir phase6/data/plan030_p2_s3_probe_v1 \
  --episodes "$RUN_ROOT/s3/episodes.jsonl" --output "$RUN_ROOT/s3/strict_report.json"
require_no_gpu_compute_processes "S3"
echo "STOP: S3 CPU strict report complete and GPU resources are released. No downstream action is authorized."
