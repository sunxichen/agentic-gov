#!/usr/bin/env bash
# Exact single-process corrected probe. Receipt declares two idle GPUs because C15
# and frozen simulator coexist in the one P1 runtime; this launcher makes no
# unimplemented multi-GPU/shard claim.
set -euo pipefail
[[ "${PLAN030_P2_CORRECTED_OWNER_APPROVAL:-0}" == 1 ]] || { echo 'REFUSING: owner approval environment gate unset' >&2; exit 3; }
[[ "${1:-}" == "--i-have-owner-approval" && "$#" == 1 ]] || { echo 'usage: launch_corrected_probe.sh --i-have-owner-approval' >&2; exit 3; }
: "${OWNER_RECEIPT:?REFUSING: canonical owner receipt path required}"
: "${OWNER_RECEIPT_SHA256:?REFUSING: exact out-of-band receipt SHA required}"
: "${RUN_ROOT:?REFUSING: receipt-bound new run root required}"
ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT/.venv/bin/python}"
cd "$ROOT"
export PYTHONPATH="$ROOT/src:$ROOT${PYTHONPATH:+:$PYTHONPATH}"
check_gpu_cleanup() {
  command -v nvidia-smi >/dev/null 2>&1 || { echo 'REFUSING: nvidia-smi unavailable for post-process cleanup check' >&2; return 6; }
  local active
  active="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" || return 6
  [[ -z "${active//[[:space:]]/}" ]] || { echo 'STOP: residual GPU compute process after corrected probe child exit' >&2; return 6; }
}
trap 'status=$?; check_gpu_cleanup || status=$?; exit "$status"' EXIT
"$PYTHON_BIN" - "$OWNER_RECEIPT" "$OWNER_RECEIPT_SHA256" "$RUN_ROOT" <<'PY'
import json
import sys
from pathlib import Path
from phase6.plan030_p2_corrected_diagnostic_report import (
    build_d_p2_4_report,
    persist_d_p2_4_report,
)
from phase6.plan030_p2_corrected_runtime import execute_owner_gated

receipt, receipt_sha, run_root = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
records = execute_owner_gated(receipt_path=receipt, receipt_sha256=receipt_sha, run_root=run_root)
# Execution creates this root only after preflight. The report is separately
# canonical/no-overwrite and carries downstream_authorization=false.
identity = records[0]["run_identity"]
report = build_d_p2_4_report(records=records, run_identity=identity)
path = run_root / "d_p2_4_report.json"
persist_d_p2_4_report(path, report)
print(json.dumps({"episode_count": len(records), "report": str(path), "branch_eligibility": report["branch_eligibility"], "downstream_authorization": False}, sort_keys=True))
PY
