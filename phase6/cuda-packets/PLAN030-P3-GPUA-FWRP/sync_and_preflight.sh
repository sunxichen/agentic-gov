#!/usr/bin/env bash
# Non-destructive exact-commit bundle deploy + CPU preflight for PLAN030 P3 GPU-A.
# Sync, CPU preflight, and launch are intentionally separate.
set -euo pipefail
ROOT="${REPO_ROOT:-$(cd "$(dirname "$0")/../../.." && pwd)}"
REMOTE_HOST="${REMOTE_HOST:-autodl_digitalcnzz}"
REMOTE_BASE="${REMOTE_BASE:-/root/autodl-tmp}"
REMOTE_PYTHON_BIN="${REMOTE_PYTHON_BIN:-/root/autodl-tmp/src/OpenPipe-ART-main/.venv/bin/python}"
REMOTE_TRAIN_PYTHON_BIN="${REMOTE_TRAIN_PYTHON_BIN:-/root/autodl-tmp/src/OpenPipe-ART-main/.venv/bin/python}"
REMOTE_EVAL_PYTHON_BIN="${REMOTE_EVAL_PYTHON_BIN:-/root/autodl-tmp/src/OpenPipe-ART-main/vllm_runtime/.venv/bin/python}"
quote() { printf '%q' "$1"; }
sha_file() { sha256sum "$1" 2>/dev/null | awk '{print $1}' || shasum -a 256 "$1" | awk '{print $1}'; }
usage() { cat <<'EOF'
Usage: sync_and_preflight.sh [--sync-only]
       sync_and_preflight.sh --remote-preflight --i-have-owner-approval
       sync_and_preflight.sh --remote-launch --i-have-owner-approval --i-have-owner-launch-approval
EOF
}
COMMIT="$(git -C "$ROOT" rev-parse HEAD)"
SHORT="${COMMIT:0:12}"
REMOTE_BUNDLE="$REMOTE_BASE/agentic-gov-p3-gpua-$SHORT.bundle"
REMOTE_REPO="$REMOTE_BASE/agentic-gov-p3-gpua-source-$SHORT"
REMOTE_INPUT="$REMOTE_BASE/agentic-gov-p3-gpua-inputs"
BUNDLE="$(mktemp "${TMPDIR:-/tmp}/agentic-gov-p3-gpua-$SHORT.XXXXXX.bundle")"
trap 'rm -f "$BUNDLE"' EXIT

transfer_commit() {
  git -C "$ROOT" bundle create "$BUNDLE" HEAD
  git bundle verify "$BUNDLE" >/dev/null
  test "$(git bundle list-heads "$BUNDLE" HEAD | awk 'NR==1{print $1}')" = "$COMMIT"
  ssh "$REMOTE_HOST" "mkdir -p -- $(quote "$REMOTE_BASE")"
  rsync -a "$BUNDLE" "$REMOTE_HOST:$REMOTE_BUNDLE"
  ssh "$REMOTE_HOST" "if test -e $(quote "$REMOTE_REPO"); then cd -- $(quote "$REMOTE_REPO") && test \$(git rev-parse HEAD) = $(quote "$COMMIT") && test -z \"\$(git status --porcelain --untracked-files=all)\"; else git clone --no-checkout $(quote "$REMOTE_BUNDLE") $(quote "$REMOTE_REPO") && cd -- $(quote "$REMOTE_REPO") && git checkout --detach $(quote "$COMMIT") && test -z \"\$(git status --porcelain --untracked-files=all)\"; fi"
}

transfer_receipt() {
  : "${OWNER_RECEIPT:?REFUSING: owner receipt path required}"
  : "${OWNER_RECEIPT_SHA256:?REFUSING: owner receipt SHA required}"
  [[ "$OWNER_RECEIPT_SHA256" =~ ^[0-9a-f]{64}$ ]] || { echo 'REFUSING: malformed receipt SHA' >&2; exit 3; }
  [[ -f "$OWNER_RECEIPT" && ! -L "$OWNER_RECEIPT" && "$(sha_file "$OWNER_RECEIPT")" == "$OWNER_RECEIPT_SHA256" ]] || {
    echo 'REFUSING: receipt regular-file/SHA gate failed' >&2
    exit 3
  }
  REMOTE_RECEIPT="$REMOTE_INPUT/owner-$OWNER_RECEIPT_SHA256.json"
  cat "$OWNER_RECEIPT" | ssh "$REMOTE_HOST" "set -eu; umask 077; mkdir -p -- $(quote "$REMOTE_INPUT"); chmod 700 $(quote "$REMOTE_INPUT"); target=$(quote "$REMOTE_RECEIPT"); expected=$(quote "$OWNER_RECEIPT_SHA256"); if test -e \"\$target\"; then test -f \"\$target\" && test ! -L \"\$target\" && test \"\$(sha256sum \"\$target\"|awk '{print \$1}')\" = \"\$expected\" && test \"\$(stat -c %a \"\$target\")\" = 600; else tmp=\$(mktemp $(quote "$REMOTE_INPUT")/.receipt.XXXXXX); trap 'rm -f \"\$tmp\"' EXIT; cat > \"\$tmp\"; chmod 600 \"\$tmp\"; test \"\$(sha256sum \"\$tmp\"|awk '{print \$1}')\" = \"\$expected\"; ln \"\$tmp\" \"\$target\" 2>/dev/null || { test -f \"\$target\" && test \"\$(sha256sum \"\$target\"|awk '{print \$1}')\" = \"\$expected\"; }; rm -f \"\$tmp\"; test \"\$(stat -c %a \"\$target\")\" = 600; fi"
}

remote_preflight() {
  transfer_commit
  transfer_receipt
  # F-T7-01: bind packet-data digests against frozen evidence hashes.json before any GPU step.
  local data_rel="phase6/data/plan030_p3_t6_packet_v1"
  local evidence_hashes_rel="phase6/artifacts/plan030_p3_t6_evidence/hashes.json"
  # Bound ART interpreter only for run_root extraction — remote PATH often has no bare python3.
  [[ -n "${REMOTE_PYTHON_BIN}" ]] || { echo 'REFUSING: REMOTE_PYTHON_BIN empty' >&2; exit 3; }
  ssh "$REMOTE_HOST" "set -eu; cd -- $(quote "$REMOTE_REPO"); test \$(git rev-parse HEAD) = $(quote "$COMMIT"); test -z \"\$(git status --porcelain --untracked-files=all)\"; test -x $(quote "$REMOTE_PYTHON_BIN"); test -f $(quote "$evidence_hashes_rel"); test -d $(quote "$data_rel"); PYTHONPATH=$(quote "$REMOTE_REPO/src:$REMOTE_REPO") $(quote "$REMOTE_PYTHON_BIN") -m phase6.plan030_p3_t6_executor verify-packet-digests --data-dir $(quote "$data_rel") --evidence-hashes $(quote "$evidence_hashes_rel"); PYTHONPATH=$(quote "$REMOTE_REPO/src:$REMOTE_REPO") $(quote "$REMOTE_PYTHON_BIN") -m phase6.plan030_p3_t6_executor cpu-preflight --owner-receipt $(quote "$REMOTE_RECEIPT") --owner-receipt-sha256 $(quote "$OWNER_RECEIPT_SHA256") --run-root \$($(quote "$REMOTE_PYTHON_BIN") -c 'import json,sys; print(json.load(open(sys.argv[1]))[\"run_root\"])' $(quote "$REMOTE_RECEIPT")) --data-dir $(quote "$data_rel") --evidence-hashes $(quote "$evidence_hashes_rel")"
}

start_launch() {
  : "${RUN_ROOT:?REFUSING: run root required}"
  [[ "$RUN_ROOT" == /* ]] || { echo 'REFUSING: run root must be absolute' >&2; exit 3; }
  # Launch approval must already be set locally; remote child inherits both gates.
  [[ "${PLAN030_P3_GPUA_LAUNCH_APPROVAL:-0}" == 1 ]] || {
    echo 'REFUSING: PLAN030_P3_GPUA_LAUNCH_APPROVAL unset (exit 4 fail-closed)' >&2
    exit 4
  }
  local log="$REMOTE_INPUT/launch-$OWNER_RECEIPT_SHA256.log" pid="$REMOTE_INPUT/launch-$OWNER_RECEIPT_SHA256.pid"
  # Remote sequence (inside launch_gpua_fwrp.sh): receipt+14 digests → GPU idle →
  # ART-venv train_sft → mechanical checkpoint tree handoff → vLLM-venv eval →
  # CPU finalizer → residual GPU check. Not a single-process pipeline.
  ssh "$REMOTE_HOST" "set -eu; cd -- $(quote "$REMOTE_REPO"); test \$(git rev-parse HEAD) = $(quote "$COMMIT"); test -z \"\$(git status --porcelain --untracked-files=all)\"; test ! -e $(quote "$RUN_ROOT"); test ! -e $(quote "$log") && test ! -e $(quote "$pid"); nohup env PLAN030_P3_GPUA_OWNER_APPROVAL=1 PLAN030_P3_GPUA_LAUNCH_APPROVAL=1 REPO_ROOT=$(quote "$REMOTE_REPO") TRAIN_PYTHON_BIN=$(quote "$REMOTE_TRAIN_PYTHON_BIN") EVAL_PYTHON_BIN=$(quote "$REMOTE_EVAL_PYTHON_BIN") PREFLIGHT_PYTHON_BIN=$(quote "$REMOTE_PYTHON_BIN") OWNER_RECEIPT=$(quote "$REMOTE_RECEIPT") OWNER_RECEIPT_SHA256=$(quote "$OWNER_RECEIPT_SHA256") RUN_ROOT=$(quote "$RUN_ROOT") bash phase6/cuda-packets/PLAN030-P3-GPUA-FWRP/launch_gpua_fwrp.sh --i-have-owner-approval > $(quote "$log") 2>&1 < /dev/null & p=\$!; printf '%s\\n' \"\$p\" > $(quote "$pid"); chmod 600 $(quote "$log") $(quote "$pid"); kill -0 \"\$p\""
}

case "${1:---sync-only}" in
  --sync-only) [[ "$#" == 1 || "$#" == 0 ]] || exit 2; transfer_commit ;;
  --remote-preflight)
    [[ "${2:-}" == --i-have-owner-approval && "$#" == 2 ]] || exit 3
    [[ "${PLAN030_P3_GPUA_OWNER_APPROVAL:-0}" == 1 ]] || exit 3
    remote_preflight
    ;;
  --remote-launch)
    [[ "$#" == 3 && " $* " == *' --i-have-owner-approval '* && " $* " == *' --i-have-owner-launch-approval '* ]] || exit 3
    [[ "${PLAN030_P3_GPUA_OWNER_APPROVAL:-0}" == 1 ]] || exit 3
    [[ "${PLAN030_P3_GPUA_LAUNCH_APPROVAL:-0}" == 1 ]] || exit 3
    remote_preflight
    start_launch
    ;;
  -h|--help) usage ;;
  *) usage >&2; exit 2 ;;
esac
