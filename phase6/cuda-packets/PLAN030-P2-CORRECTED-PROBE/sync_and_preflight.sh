#!/usr/bin/env bash
# Non-destructive exact-commit bundle deployment. Sync, CPU preflight, and
# launch are intentionally separate; no user checkout is modified.
set -euo pipefail
ROOT="${REPO_ROOT:-$(cd "$(dirname "$0")/../../.." && pwd)}"
REMOTE_HOST="${REMOTE_HOST:-autodl_digitalcnzz}"
REMOTE_BASE="${REMOTE_BASE:-/root/autodl-tmp}"
REMOTE_PYTHON_BIN="${REMOTE_PYTHON_BIN:-/root/autodl-tmp/src/OpenPipe-ART-main/.venv/bin/python}"
quote() { printf '%q' "$1"; }
sha_file() { sha256sum "$1" 2>/dev/null | awk '{print $1}' || shasum -a 256 "$1" | awk '{print $1}'; }
usage() { cat <<'EOF'
Usage: sync_and_preflight.sh [--sync-only]
       sync_and_preflight.sh --remote-preflight --i-have-owner-approval
       sync_and_preflight.sh --remote-launch --i-have-owner-approval --i-have-owner-launch-approval

Sync creates/validates only a dedicated detached exact-commit checkout. Remote
preflight transfers a mode-0600 content-addressed owner receipt and executes
CPU gates only. Remote launch is separately acknowledged and retains PID/log.
EOF
}
COMMIT="$(git -C "$ROOT" rev-parse HEAD)"
SHORT="${COMMIT:0:12}"
REMOTE_BUNDLE="$REMOTE_BASE/agentic-gov-p2-corrected-$SHORT.bundle"
REMOTE_REPO="$REMOTE_BASE/agentic-gov-p2-corrected-source-$SHORT"
REMOTE_INPUT="$REMOTE_BASE/agentic-gov-p2-corrected-inputs"
BUNDLE="$(mktemp "${TMPDIR:-/tmp}/agentic-gov-p2-corrected-$SHORT.XXXXXX.bundle")"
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
  [[ -f "$OWNER_RECEIPT" && ! -L "$OWNER_RECEIPT" && "$(sha_file "$OWNER_RECEIPT")" == "$OWNER_RECEIPT_SHA256" ]] || { echo 'REFUSING: receipt regular-file/SHA gate failed' >&2; exit 3; }
  REMOTE_RECEIPT="$REMOTE_INPUT/owner-$OWNER_RECEIPT_SHA256.json"
  # Atomic link install prevents overwrite and enforces privacy outside checkout.
  cat "$OWNER_RECEIPT" | ssh "$REMOTE_HOST" "set -eu; umask 077; mkdir -p -- $(quote "$REMOTE_INPUT"); chmod 700 $(quote "$REMOTE_INPUT"); target=$(quote "$REMOTE_RECEIPT"); expected=$(quote "$OWNER_RECEIPT_SHA256"); if test -e \"\$target\"; then test -f \"\$target\" && test ! -L \"\$target\" && test \"\$(sha256sum \"\$target\"|awk '{print \$1}')\" = \"\$expected\" && test \"\$(stat -c %a \"\$target\")\" = 600; else tmp=\$(mktemp $(quote "$REMOTE_INPUT")/.receipt.XXXXXX); trap 'rm -f \"\$tmp\"' EXIT; cat > \"\$tmp\"; chmod 600 \"\$tmp\"; test \"\$(sha256sum \"\$tmp\"|awk '{print \$1}')\" = \"\$expected\"; ln \"\$tmp\" \"\$target\" 2>/dev/null || { test -f \"\$target\" && test \"\$(sha256sum \"\$target\"|awk '{print \$1}')\" = \"\$expected\"; }; rm -f \"\$tmp\"; test \"\$(stat -c %a \"\$target\")\" = 600; fi"
}

remote_preflight() {
  transfer_commit; transfer_receipt
  ssh "$REMOTE_HOST" "cd -- $(quote "$REMOTE_REPO"); test \$(git rev-parse HEAD) = $(quote "$COMMIT"); test -z \"\$(git status --porcelain --untracked-files=all)\"; PYTHONPATH=$(quote "$REMOTE_REPO/src:$REMOTE_REPO") $(quote "$REMOTE_PYTHON_BIN") -c $(quote "from pathlib import Path; from phase6.plan030_p2_corrected_receipt import cpu_preflight; import json,os; r=Path('$REMOTE_RECEIPT'); data=json.loads(r.read_bytes()); cpu_preflight(receipt_path=r, receipt_sha256='$OWNER_RECEIPT_SHA256', expected_run_root=Path(data['run_root']))")"
}

start_launch() {
  : "${RUN_ROOT:?REFUSING: run root required}"
  [[ "$RUN_ROOT" == /* ]] || { echo 'REFUSING: run root must be absolute' >&2; exit 3; }
  local log="$REMOTE_INPUT/launch-$OWNER_RECEIPT_SHA256.log" pid="$REMOTE_INPUT/launch-$OWNER_RECEIPT_SHA256.pid"
  ssh "$REMOTE_HOST" "set -eu; cd -- $(quote "$REMOTE_REPO"); test \$(git rev-parse HEAD) = $(quote "$COMMIT"); test -z \"\$(git status --porcelain --untracked-files=all)\"; test ! -e $(quote "$RUN_ROOT"); test ! -e $(quote "$log") && test ! -e $(quote "$pid"); nohup env PLAN030_P2_CORRECTED_OWNER_APPROVAL=1 REPO_ROOT=$(quote "$REMOTE_REPO") PYTHON_BIN=$(quote "$REMOTE_PYTHON_BIN") OWNER_RECEIPT=$(quote "$REMOTE_RECEIPT") OWNER_RECEIPT_SHA256=$(quote "$OWNER_RECEIPT_SHA256") RUN_ROOT=$(quote "$RUN_ROOT") bash phase6/cuda-packets/PLAN030-P2-CORRECTED-PROBE/launch_corrected_probe.sh --i-have-owner-approval > $(quote "$log") 2>&1 < /dev/null & p=\$!; printf '%s\\n' \"\$p\" > $(quote "$pid"); chmod 600 $(quote "$log") $(quote "$pid"); kill -0 \"\$p\""
}

case "${1:---sync-only}" in
  --sync-only) [[ "$#" == 1 || "$#" == 0 ]] || exit 2; transfer_commit ;;
  --remote-preflight) [[ "${2:-}" == --i-have-owner-approval && "$#" == 2 ]] || exit 3; [[ "${PLAN030_P2_CORRECTED_OWNER_APPROVAL:-0}" == 1 ]] || exit 3; remote_preflight ;;
  --remote-launch) [[ "$#" == 3 && " $* " == *' --i-have-owner-approval '* && " $* " == *' --i-have-owner-launch-approval '* ]] || exit 3; [[ "${PLAN030_P2_CORRECTED_REMOTE_LAUNCH_APPROVAL:-0}" == 1 ]] || exit 3; remote_preflight; start_launch ;;
  -h|--help) usage ;;
  *) usage >&2; exit 2 ;;
esac
