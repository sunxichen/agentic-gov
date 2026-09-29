#!/usr/bin/env bash
# Owner-gated one-session S2.4 then S3 launcher with a bundled deployment adapter.
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  launch_gpu1.sh --i-have-owner-approval
      Run exact S2.4 then S3 in a new receipt-bound run root.
  launch_gpu1.sh --resume-s3 --i-have-owner-approval
      Revalidate retained complete S2.4 evidence, then resume only exact S3.

The resume mode is separately owner-gated. It never retries a partial S2.4;
partial/failed S2.4 requires a new run root and new owner approval.
EOF
}

if [[ "$#" -eq 0 ]]; then
  echo "STOP: owner approval, two canonical receipts, and a run root are required." >&2
  exit 0
fi
RESUME_S3=0
if [[ "$#" == 1 && "$1" == "--i-have-owner-approval" ]]; then
  :
elif [[ "$#" == 2 && "$1" == "--resume-s3" && "$2" == "--i-have-owner-approval" ]]; then
  RESUME_S3=1
else
  usage >&2
  exit 3
fi
[[ "${PLAN030_P2_GPU1_OWNER_APPROVAL:-0}" == 1 ]] || { echo "REFUSING: owner environment gate unset" >&2; exit 3; }
[[ "${PLAN030_S24_SIMULATOR_SMOKE_OWNER_APPROVAL:-0}" == 1 ]] || { echo "REFUSING: S2.4 owner environment gate unset" >&2; exit 3; }
if [[ "$RESUME_S3" == 1 ]]; then
  [[ "${PLAN030_P2_GPU1_S3_RESUME_APPROVAL:-0}" == 1 ]] || {
    echo "REFUSING: explicit S3-resume owner environment gate unset" >&2
    exit 3
  }
fi
: "${OWNER_RECEIPT:?REFUSING: combined owner receipt path required}"
: "${OWNER_RECEIPT_SHA256:?REFUSING: combined owner receipt SHA-256 required}"
: "${S24_RECEIPT:?REFUSING: exact S2.4 child receipt path required}"
: "${S24_RECEIPT_SHA256:?REFUSING: exact S2.4 child receipt SHA-256 required}"
: "${RUN_ROOT:?REFUSING: combined-receipt-bound run root required}"

REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "$0")/../../.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$REPO_ROOT/.venv/bin/python}"
EPISODE_CONCURRENCY="${EPISODE_CONCURRENCY:-1}"
[[ "$EPISODE_CONCURRENCY" =~ ^[1-9][0-9]*$ ]] || { echo "REFUSING: episode concurrency must be a positive integer" >&2; exit 3; }
cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT/src:$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
COMMIT="$(git rev-parse HEAD)"

prepare_runtime_environment() {
  local art_root python_version
  art_root="${ART_ROOT:-$(cd "$(dirname "$PYTHON_BIN")/../.." && pwd)}"
  VLLM_RUNTIME_VENV="${VLLM_RUNTIME_VENV:-$art_root/vllm_runtime/.venv}"
  python_version="$("$PYTHON_BIN" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
  VLLM_SITE_PACKAGES="${VLLM_SITE_PACKAGES:-$VLLM_RUNTIME_VENV/lib/python$python_version/site-packages}"
  [[ -d "$VLLM_SITE_PACKAGES" && -x "$VLLM_RUNTIME_VENV/bin/ninja" ]] || {
    echo "REFUSING: pinned vLLM site-packages or ninja runtime is unavailable" >&2
    exit 3
  }
  export PATH="$VLLM_RUNTIME_VENV/bin:$PATH"
  export PYTHONPATH="$REPO_ROOT/src:$REPO_ROOT:$VLLM_SITE_PACKAGES${PYTHONPATH:+:$PYTHONPATH}"
  "$PYTHON_BIN" -c 'import importlib.util; assert importlib.util.find_spec("vllm") is not None; assert importlib.util.find_spec("ninja") is not None'
}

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

adapter() {
  "$PYTHON_BIN" -m phase6.plan030_p2_gpu1_adapter \
    --owner-receipt "$OWNER_RECEIPT" --owner-receipt-sha256 "$OWNER_RECEIPT_SHA256" \
    --s24-receipt "$S24_RECEIPT" --s24-receipt-sha256 "$S24_RECEIPT_SHA256" \
    --run-root "$RUN_ROOT" --implementation-commit "$COMMIT" \
    --episode-concurrency "$EPISODE_CONCURRENCY" --i-have-owner-approval "$@"
}

revalidate_retained_s24() {
  local checked
  [[ -f "$RUN_ROOT/s24/episodes.jsonl" && -f "$RUN_ROOT/s24/strict_report.json" ]] || {
    echo "REFUSING: S3 resume requires retained complete S2.4 episodes and strict report" >&2
    exit 5
  }
  checked="$(mktemp "$RUN_ROOT/s24/.strict-revalidate.XXXXXX.json")"
  "$PYTHON_BIN" -m phase6.plan030_s24_simulator_smoke_report \
    --freeze phase6/data/plan030_s24_simulator_smoke/smoke_freeze.json \
    --episodes "$RUN_ROOT/s24/episodes.jsonl" --artifact-root "$RUN_ROOT/s24" \
    --output "$checked"
  if ! cmp -s "$checked" "$RUN_ROOT/s24/strict_report.json"; then
    rm -f "$checked"
    echo "REFUSING: retained S2.4 strict report is not the exact evidence derivation" >&2
    exit 5
  fi
  rm -f "$checked"
  S24_STATUS="$("$PYTHON_BIN" -c 'import json,sys; print(json.load(open(sys.argv[1]))["status"])' "$RUN_ROOT/s24/strict_report.json")"
  [[ "$S24_STATUS" == "PASS_STRICT_S2_4_SIMULATOR_SMOKE" ]] || {
    echo "STOP: retained S2.4 strict report failed; S3 not started." >&2
    exit 5
  }
  require_no_gpu_compute_processes "retained S2.4"
}

if [[ "$RESUME_S3" == 1 ]]; then
  revalidate_retained_s24
  prepare_runtime_environment
  mkdir -p "$RUN_ROOT/s3"
else
  mkdir -p "$RUN_ROOT/s24" "$RUN_ROOT/s3"
  prepare_runtime_environment
  # The adapter validates every CPU/receipt/GPU gate before its one lazy backend seam.
  adapter --phase s24
  "$PYTHON_BIN" -m phase6.plan030_s24_simulator_smoke_report \
    --freeze phase6/data/plan030_s24_simulator_smoke/smoke_freeze.json \
    --episodes "$RUN_ROOT/s24/episodes.jsonl" --artifact-root "$RUN_ROOT/s24" \
    --output "$RUN_ROOT/s24/strict_report.json"
  S24_STATUS="$("$PYTHON_BIN" -c 'import json,sys; print(json.load(open(sys.argv[1]))["status"])' "$RUN_ROOT/s24/strict_report.json")"
  [[ "$S24_STATUS" == "PASS_STRICT_S2_4_SIMULATOR_SMOKE" ]] || { echo "STOP: S2.4 strict report failed; S3 not started." >&2; exit 5; }
  require_no_gpu_compute_processes "S2.4"
fi

adapter --phase s3
"$PYTHON_BIN" -m phase6.plan030_p2_s3_probe_report \
  --data-dir phase6/data/plan030_p2_s3_probe_v1 \
  --episodes "$RUN_ROOT/s3/episodes.jsonl" --output "$RUN_ROOT/s3/strict_report.json"
require_no_gpu_compute_processes "S3"
echo "STOP: S3 CPU strict report complete and GPU resources are released. No downstream action is authorized."
