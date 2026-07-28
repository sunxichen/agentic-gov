#!/usr/bin/env bash
# Non-destructive exact-commit transfer and owner-gated remote launch for Plan030 P2.
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "$0")/../../.." && pwd)}"
REMOTE_HOST="${REMOTE_HOST:-autodl_digitalcnzz}"
REMOTE_BASE="${REMOTE_BASE:-/root/autodl-tmp}"
REMOTE_PYTHON_BIN="${REMOTE_PYTHON_BIN:-/root/autodl-tmp/src/OpenPipe-ART-main/.venv/bin/python}"
FIXED_REMOTE_PYTHON="/root/autodl-tmp/src/OpenPipe-ART-main/.venv/bin/python"
FIXED_REMOTE_PYTHON_RESOLVED="/root/.local/share/uv/python/cpython-3.12.13-linux-x86_64-gnu/bin/python3.12"
FIXED_REMOTE_PYTHON_SHA256="9544d2a29138833e6177d45dbc57468d37710b5080c901fbb579d53f251cdd6f"

usage() {
  cat <<'EOF'
Usage:
  sync_and_preflight.sh [--sync-only]
  sync_and_preflight.sh --remote-preflight --i-have-owner-approval
  sync_and_preflight.sh --remote-launch --i-have-owner-approval --i-have-owner-launch-approval

Default sync-only transfers a verified exact-commit Git bundle into a dedicated
source checkout and starts no remote command. Remote preflight transfers two
content-addressed canonical receipts outside the checkout and remains CPU-only.
Remote launch is a separate dual-gated operation: it repeats CPU preflight,
then starts launch_gpu1.sh from the clean dedicated checkout with a retained
log and PID. No mode pushes, resets, cleans, uses a deletion rsync option, or
modifies /root/autodl-tmp/agentic-gov or a prior source checkout.
EOF
}

quote() { printf '%q' "$1"; }
sha_file() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{print $1}'
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$1" | awk '{print $1}'
  else
    echo "REFUSING: no SHA-256 utility is available" >&2
    return 127
  fi
}

LOCAL_COMMIT="$(git -C "$REPO_ROOT" rev-parse HEAD)"
LOCAL_SHORT="${LOCAL_COMMIT:0:7}"
BUNDLE_REF="${BUNDLE_REF:-HEAD}"
BUNDLE_COMMIT="$(git -C "$REPO_ROOT" rev-parse --verify "${BUNDLE_REF}^{commit}")"
[[ "$BUNDLE_COMMIT" == "$LOCAL_COMMIT" ]] || {
  echo "REFUSING: BUNDLE_REF does not resolve to exact LOCAL_COMMIT" >&2
  exit 3
}
REMOTE_BUNDLE="${REMOTE_BUNDLE:-$REMOTE_BASE/agentic-gov-plan030-$LOCAL_SHORT.bundle}"
REMOTE_REPO="${REMOTE_REPO:-$REMOTE_BASE/agentic-gov-plan030-source-$LOCAL_SHORT}"
REMOTE_INPUT_DIR="${REMOTE_INPUT_DIR:-$REMOTE_BASE/agentic-gov-plan030-inputs}"
LOCAL_BUNDLE="$(mktemp "${TMPDIR:-/tmp}/agentic-gov-plan030-$LOCAL_SHORT.XXXXXX.bundle")"
trap 'rm -f "$LOCAL_BUNDLE"' EXIT

make_bundle() {
  local bundle_commit
  (
    cd "$REPO_ROOT"
    git bundle create "$LOCAL_BUNDLE" "$BUNDLE_REF"
    git bundle verify "$LOCAL_BUNDLE" >/dev/null
    bundle_commit="$(git bundle list-heads "$LOCAL_BUNDLE" "$BUNDLE_REF" | awk 'NR == 1 {print $1}')"
    test "$bundle_commit" = "$LOCAL_COMMIT"
  ) || { echo "REFUSING: bundle does not contain exact LOCAL_COMMIT via BUNDLE_REF" >&2; exit 4; }
}

transfer_exact_commit() {
  make_bundle
  ssh "$REMOTE_HOST" "mkdir -p -- $(quote "$REMOTE_BASE")"
  # The orchestrator generates these exact remote paths without whitespace.
  # Keep the local path quoted and use only portable rsync options: macOS
  # openrsync 2.6.9 does not implement GNU rsync's --protect-args.
  rsync -a "$LOCAL_BUNDLE" "$REMOTE_HOST:$REMOTE_BUNDLE"
  # This command can only create a dedicated checkout or inspect that dedicated
  # checkout. It has no reset, clean, rm, or mutation of a user checkout.
  ssh "$REMOTE_HOST" "if test -e $(quote "$REMOTE_REPO"); then cd -- $(quote "$REMOTE_REPO") && test \$(git rev-parse HEAD) = $(quote "$LOCAL_COMMIT") && test -z \"\$(git status --porcelain --untracked-files=all)\"; else git clone --no-checkout $(quote "$REMOTE_BUNDLE") $(quote "$REMOTE_REPO") && cd -- $(quote "$REMOTE_REPO") && git rev-parse --verify $(quote "${LOCAL_COMMIT}^{commit}") >/dev/null && git checkout --detach $(quote "$LOCAL_COMMIT") && test -z \"\$(git status --porcelain --untracked-files=all)\"; fi"
  echo "EXACT COMMIT TRANSFER COMPLETE: $LOCAL_COMMIT at $REMOTE_REPO; prior checkouts untouched."
}

transfer_receipt() {
  local local_path="$1" expected_sha="$2" remote_path="$3"
  [[ -f "$local_path" && ! -L "$local_path" ]] || { echo "REFUSING: receipt is not a regular local file" >&2; exit 3; }
  [[ "$(sha_file "$local_path")" == "$expected_sha" ]] || { echo "REFUSING: local receipt SHA drift" >&2; exit 3; }
  local remote_script
  remote_script="set -eu; umask 077; root=$(quote "$REMOTE_INPUT_DIR"); target=$(quote "$remote_path"); expected=$(quote "$expected_sha"); mkdir -p -- \"\$root\"; chmod 700 \"\$root\"; if test -e \"\$target\"; then test -f \"\$target\" && test ! -L \"\$target\" && test \"\$(sha256sum \"\$target\" | awk '{print \$1}')\" = \"\$expected\" && test \"\$(stat -c %a \"\$target\")\" = 600; else temporary=\$(mktemp \"\$root/.receipt.XXXXXX\"); trap 'rm -f \"\$temporary\"' EXIT; cat > \"\$temporary\"; chmod 600 \"\$temporary\"; test \"\$(sha256sum \"\$temporary\" | awk '{print \$1}')\" = \"\$expected\"; if ln \"\$temporary\" \"\$target\" 2>/dev/null; then :; else test -f \"\$target\" && test \"\$(sha256sum \"\$target\" | awk '{print \$1}')\" = \"\$expected\"; fi; rm -f \"\$temporary\"; test \"\$(stat -c %a \"\$target\")\" = 600; fi"
  cat "$local_path" | ssh "$REMOTE_HOST" "$remote_script"
}

require_remote_inputs() {
  : "${OWNER_RECEIPT:?REFUSING: combined owner receipt path required}"
  : "${OWNER_RECEIPT_SHA256:?REFUSING: combined owner receipt SHA-256 required}"
  : "${S24_RECEIPT:?REFUSING: S2.4 child receipt path required}"
  : "${S24_RECEIPT_SHA256:?REFUSING: S2.4 child receipt SHA-256 required}"
  [[ "${PLAN030_P2_GPU1_OWNER_APPROVAL:-0}" == 1 ]] || { echo "REFUSING: owner environment gate unset" >&2; exit 3; }
  [[ "${PLAN030_S24_SIMULATOR_SMOKE_OWNER_APPROVAL:-0}" == 1 ]] || { echo "REFUSING: S2.4 owner environment gate unset" >&2; exit 3; }
  [[ "$REMOTE_PYTHON_BIN" == "$FIXED_REMOTE_PYTHON" ]] || { echo "REFUSING: remote interpreter path drift" >&2; exit 3; }
  REMOTE_OWNER_RECEIPT="$REMOTE_INPUT_DIR/owner-$OWNER_RECEIPT_SHA256.json"
  REMOTE_S24_RECEIPT="$REMOTE_INPUT_DIR/s24-$S24_RECEIPT_SHA256.json"
}

prepare_remote_preflight() {
  require_remote_inputs
  transfer_exact_commit
  transfer_receipt "$OWNER_RECEIPT" "$OWNER_RECEIPT_SHA256" "$REMOTE_OWNER_RECEIPT"
  transfer_receipt "$S24_RECEIPT" "$S24_RECEIPT_SHA256" "$REMOTE_S24_RECEIPT"
  ssh "$REMOTE_HOST" "test -L $(quote "$REMOTE_PYTHON_BIN") && test -x $(quote "$REMOTE_PYTHON_BIN") && test \$(readlink -f $(quote "$REMOTE_PYTHON_BIN")) = $(quote "$FIXED_REMOTE_PYTHON_RESOLVED") && test -f $(quote "$FIXED_REMOTE_PYTHON_RESOLVED") && test ! -L $(quote "$FIXED_REMOTE_PYTHON_RESOLVED") && test \$(sha256sum $(quote "$FIXED_REMOTE_PYTHON_RESOLVED") | awk '{print \$1}') = $(quote "$FIXED_REMOTE_PYTHON_SHA256")"
}

remote_cpu_preflight() {
  local remote_packet remote_command
  remote_packet="$REMOTE_REPO/phase6/cuda-packets/PLAN030-P2-GPU1-S24-S3/task_packet.md"
  remote_command="cd -- $(quote "$REMOTE_REPO") && test \$(git rev-parse HEAD) = $(quote "$LOCAL_COMMIT") && test -z \"\$(git status --porcelain --untracked-files=all)\" && env PLAN030_P2_GPU1_OWNER_APPROVAL=1 PLAN030_S24_SIMULATOR_SMOKE_OWNER_APPROVAL=1 PYTHONPATH=$(quote "$REMOTE_REPO/src:$REMOTE_REPO") $(quote "$REMOTE_PYTHON_BIN") -m phase6.plan030_p2_s3_probe_executor --cpu-dry-run --receipt $(quote "$REMOTE_OWNER_RECEIPT") --receipt-sha256 $(quote "$OWNER_RECEIPT_SHA256") --packet $(quote "$remote_packet") --data-dir $(quote "$REMOTE_REPO/phase6/data/plan030_p2_s3_probe_v1") --admission-dir $(quote "$REMOTE_REPO/phase6/data/plan030_p2_admission_v1") --implementation-commit $(quote "$LOCAL_COMMIT") --i-have-owner-approval && PYTHONPATH=$(quote "$REMOTE_REPO/src:$REMOTE_REPO") $(quote "$REMOTE_PYTHON_BIN") -c $(quote "from pathlib import Path; from phase6.plan030_p2_gpu1_adapter import validate_child_receipt_binding; import phase6.plan030_p2_s3_probe_executor as e; r=e._read_canonical_json(Path('$REMOTE_OWNER_RECEIPT'), 'owner receipt'); validate_child_receipt_binding(r, child_receipt=Path('$REMOTE_S24_RECEIPT'), child_receipt_sha256='$S24_RECEIPT_SHA256')")"
  ssh "$REMOTE_HOST" "$remote_command"
}

start_remote_launcher() {
  : "${RUN_ROOT:?REFUSING: receipt-bound remote run root required}"
  REMOTE_RUN_ROOT="${REMOTE_RUN_ROOT:-$RUN_ROOT}"
  EPISODE_CONCURRENCY="${EPISODE_CONCURRENCY:-1}"
  [[ "$EPISODE_CONCURRENCY" =~ ^[1-9][0-9]*$ ]] || { echo "REFUSING: episode concurrency must be a positive integer" >&2; exit 3; }
  local remote_log remote_pid remote_launch
  remote_log="$REMOTE_RUN_ROOT/launch_gpu1.log"
  remote_pid="$REMOTE_RUN_ROOT/launch_gpu1.pid"
  remote_launch="set -eu; cd -- $(quote "$REMOTE_REPO"); test \$(git rev-parse HEAD) = $(quote "$LOCAL_COMMIT"); test -z \"\$(git status --porcelain --untracked-files=all)\"; umask 077; mkdir -p -- $(quote "$REMOTE_RUN_ROOT"); test ! -e $(quote "$remote_pid"); test ! -e $(quote "$remote_log"); nohup env PLAN030_P2_GPU1_OWNER_APPROVAL=1 PLAN030_S24_SIMULATOR_SMOKE_OWNER_APPROVAL=1 PYTHON_BIN=$(quote "$REMOTE_PYTHON_BIN") REPO_ROOT=$(quote "$REMOTE_REPO") OWNER_RECEIPT=$(quote "$REMOTE_OWNER_RECEIPT") OWNER_RECEIPT_SHA256=$(quote "$OWNER_RECEIPT_SHA256") S24_RECEIPT=$(quote "$REMOTE_S24_RECEIPT") S24_RECEIPT_SHA256=$(quote "$S24_RECEIPT_SHA256") RUN_ROOT=$(quote "$REMOTE_RUN_ROOT") EPISODE_CONCURRENCY=$(quote "$EPISODE_CONCURRENCY") bash phase6/cuda-packets/PLAN030-P2-GPU1-S24-S3/launch_gpu1.sh --i-have-owner-approval > $(quote "$remote_log") 2>&1 < /dev/null & pid=\$!; printf '%s\\n' \"\$pid\" > $(quote "$remote_pid"); chmod 600 $(quote "$remote_log") $(quote "$remote_pid"); kill -0 \"\$pid\"; printf 'REMOTE LAUNCH STARTED pid=%s log=%s\\n' \"\$pid\" $(quote "$remote_log")"
  ssh "$REMOTE_HOST" "$remote_launch"
}

mode="sync"
case "${1:-}" in
  ""|--sync-only) ;;
  --remote-preflight) mode="preflight"; shift ;;
  --remote-launch) mode="launch"; shift ;;
  -h|--help) usage; exit 0 ;;
  *) echo "REFUSING: unknown argument" >&2; exit 2 ;;
esac
if [[ "$mode" == "sync" ]]; then
  [[ "$#" == 0 ]] || { echo "REFUSING: sync-only takes no acknowledgement" >&2; exit 2; }
  transfer_exact_commit
  exit 0
fi
if [[ "$mode" == "preflight" ]]; then
  [[ "${1:-}" == "--i-have-owner-approval" && "$#" == 1 ]] || { echo "REFUSING: acknowledgement required" >&2; exit 3; }
  prepare_remote_preflight
  remote_cpu_preflight
  echo "REMOTE CPU preflight passed with content-addressed receipts in dedicated exact-commit checkout. STOP: no model, S2.4, or S3 execution ran."
  exit 0
fi
[[ "$#" == 2 ]] || { echo "REFUSING: dual acknowledgement required for remote launch" >&2; exit 3; }
[[ " $* " == *" --i-have-owner-approval "* && " $* " == *" --i-have-owner-launch-approval "* ]] || {
  echo "REFUSING: dual acknowledgement required for remote launch" >&2
  exit 3
}
[[ "${PLAN030_P2_GPU1_REMOTE_LAUNCH_APPROVAL:-0}" == 1 ]] || {
  echo "REFUSING: explicit remote-launch owner environment gate unset" >&2
  exit 3
}
prepare_remote_preflight
remote_cpu_preflight
start_remote_launcher
