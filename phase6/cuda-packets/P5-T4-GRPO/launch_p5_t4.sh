#!/usr/bin/env bash
# P5-T4 GPU-E launcher shell (CPU wave): refuse everything without the owner
# receipt; refuse with it unless the dual environment gates and the
# --i-have-owner-approval flag are present.
#
# This wave does NOT execute CUDA/training (no train driver exists yet). On a
# fully authorized invocation it runs the CPU preflight + receipt binding,
# prints the resolved run-root identity, and exits 0 with
# LAUNCH_AUTHORIZED_PREFLIGHT_ONLY.
set -euo pipefail

ROOT="${REPO_ROOT:-$(cd "$(dirname "$0")/../../.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
export PYTHONPATH="$ROOT/src:$ROOT${PYTHONPATH:+:$PYTHONPATH}"

sha_file() { sha256sum "$1" 2>/dev/null | awk '{print $1}' || shasum -a 256 "$1" | awk '{print $1}'; }

usage() {
  cat <<'EOF'
Usage: launch_p5_t4.sh --i-have-owner-approval
       launch_p5_t4.sh --i-have-owner-approval --dry-run

Required environment:
  PLAN030_P5_T4_OWNER_APPROVAL=1
  PLAN030_P5_T4_LAUNCH_APPROVAL=1
  OWNER_RECEIPT=/path/to/owner_receipt.json
  OWNER_RECEIPT_SHA256=<64-hex>

Without all of the above the launcher prints NOT_AUTHORIZED and exits 2.
EOF
}

refuse() {
  echo "NOT_AUTHORIZED: $1" >&2
  exit 2
}

# Default path: always refuse unless explicitly authorized below.
MODE=refuse

[[ "$#" -le 2 ]] || { usage >&2; exit 2; }
for arg in "$@"; do
  case "$arg" in
    --i-have-owner-approval) MODE=launch ;;
    --dry-run) MODE=dry-run ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
  esac
done

if [[ "$MODE" == refuse ]]; then
  refuse "--i-have-owner-approval not given; no launch path exists without it"
fi

# Dual environment gates (fail closed).
[[ "${PLAN030_P5_T4_OWNER_APPROVAL:-0}" == 1 ]] || \
  refuse "PLAN030_P5_T4_OWNER_APPROVAL must be exactly 1"
[[ "${PLAN030_P5_T4_LAUNCH_APPROVAL:-0}" == 1 ]] || \
  refuse "PLAN030_P5_T4_LAUNCH_APPROVAL must be exactly 1"

# Owner receipt path + SHA are mandatory for any launch path.
[[ -n "${OWNER_RECEIPT:-}" ]] || refuse "OWNER_RECEIPT path required"
[[ -n "${OWNER_RECEIPT_SHA256:-}" ]] || refuse "OWNER_RECEIPT_SHA256 required"
[[ "$OWNER_RECEIPT_SHA256" =~ ^[0-9a-f]{64}$ ]] || refuse "malformed OWNER_RECEIPT_SHA256"
[[ -f "$OWNER_RECEIPT" && ! -L "$OWNER_RECEIPT" ]] || \
  refuse "owner receipt missing or not a regular file: $OWNER_RECEIPT"
[[ "$(sha_file "$OWNER_RECEIPT")" == "$OWNER_RECEIPT_SHA256" ]] || \
  refuse "owner receipt SHA mismatch vs OWNER_RECEIPT_SHA256"

# Receipt content binding + full CPU preflight (single source of truth).
if ! "$PYTHON_BIN" -m phase6.plan030_p5_t4_preflight verify \
    --owner-receipt "$OWNER_RECEIPT" \
    --owner-receipt-sha256 "$OWNER_RECEIPT_SHA256" \
    --now-utc "$(date -u +%Y%m%dT%H%M%SZ)"; then
  refuse "receipt binding or CPU preflight failed"
fi

# Rule 3: derive the run-root leaf deterministically from the receipt.
RESOLVED_RUN_ROOT="$("$PYTHON_BIN" -m phase6.plan030_receipt_binding resolve-run-root \
  --owner-receipt "$OWNER_RECEIPT" \
  --owner-receipt-sha256 "$OWNER_RECEIPT_SHA256" \
  --now-utc "$(date -u +%Y%m%dT%H%M%SZ)")"

echo "LAUNCH_AUTHORIZED_PREFLIGHT_ONLY"
echo "packet=plan030_p5_t4_gpu_e_request_packet_v1"
echo "resolved_run_root=$RESOLVED_RUN_ROOT"
echo "owner_receipt_sha256=$OWNER_RECEIPT_SHA256"
echo "note=GPU train driver not yet implemented; this CPU wave stops after preflight"
if [[ "$MODE" == dry-run ]]; then
  echo "dry_run=1"
fi
exit 0
