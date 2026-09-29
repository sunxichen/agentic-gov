#!/usr/bin/env bash
# Laptop-side PLAN030-S1 transfer. Default is transfer-only; it never launches.
# No rsynced source is trusted as an implementation: remote execution always uses
# one clean, detached git worktree at the owner-supplied commit.
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  # transfer the already-approved receipt only; never starts a remote process
  bash sync_and_launch_local.sh \
    --implementation-commit <40-lowercase-hex> \
    --owner-receipt PATH --owner-receipt-sha256 <sha256> --packet-sha256 <sha256> \
    --run-root <absolute-remote-run-root>

  # only with the dual human gate, additionally create/use a clean detached
  # remote worktree and submit the same fully-bound launcher command:
  PLAN030_S1_HARDVAL_OWNER_APPROVAL=1 bash sync_and_launch_local.sh ... \
    --i-have-owner-approval

Optional: --host HOST --local-repo PATH --remote-repo PATH --packet-path PATH
          --interpreter-sha256 SHA --sft-content-digest-sha256 SHA

The fixed remote interpreter is /root/autodl-tmp/src/OpenPipe-ART-main/.venv/bin/python;
interpreter overrides are rejected.

The receipt is transferred without printing its contents. Sync never transfers
source code for authorization; a remote git checkout supplies all code and data.
EOF
}

sha256_file() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum -- "$1" | awk '{print $1}';
  else shasum -a 256 -- "$1" | awk '{print $1}'; fi
}
require_sha() { [[ "$1" =~ ^[0-9a-f]{64}$ ]] || { echo "REFUSING: $2 must be lowercase SHA-256" >&2; exit 3; }; }
readonly FIXED_INTERPRETER_PATH="/root/autodl-tmp/src/OpenPipe-ART-main/.venv/bin/python"

OWNER_FLAG=0
IMPLEMENTATION_COMMIT=""
OWNER_RECEIPT=""
OWNER_RECEIPT_SHA256=""
PACKET_SHA256=""
INTERPRETER_SHA256=""
RUN_ROOT=""
SFT_CONTENT_DIGEST_SHA256=""
HOST="${HOST:-autodl_digitalcnzz}"
LOCAL_REPO="${LOCAL_REPO:-$(cd "$(dirname "$0")/../../.." && pwd)}"
REMOTE_REPO="${REMOTE_REPO:-/root/autodl-tmp/agentic-gov}"
PACKET_PATH=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --i-have-owner-approval) OWNER_FLAG=1 ;;
    --implementation-commit) IMPLEMENTATION_COMMIT="${2:?missing commit}"; shift ;;
    --owner-receipt) OWNER_RECEIPT="${2:?missing receipt}"; shift ;;
    --owner-receipt-sha256) OWNER_RECEIPT_SHA256="${2:?missing receipt SHA}"; shift ;;
    --packet-sha256) PACKET_SHA256="${2:?missing packet SHA}"; shift ;;
    --interpreter-sha256) INTERPRETER_SHA256="${2:?missing fixed interpreter SHA}"; shift ;;
    --run-root) RUN_ROOT="${2:?missing run root}"; shift ;;
    --sft-content-digest-sha256) SFT_CONTENT_DIGEST_SHA256="${2:?missing SFT digest}"; shift ;;
    --host) HOST="${2:?missing host}"; shift ;;
    --local-repo) LOCAL_REPO="${2:?missing local repo}"; shift ;;
    --remote-repo) REMOTE_REPO="${2:?missing remote repo}"; shift ;;
    --packet-path) PACKET_PATH="${2:?missing packet path}"; shift ;;
    --remote-venv-python|--venv-python|--executor-module)
      echo "REFUSING: interpreter and executor overrides are forbidden" >&2; exit 3 ;;
    --help|-h) usage; exit 0 ;;
    *) echo "REFUSING: unknown argument $1" >&2; usage >&2; exit 3 ;;
  esac
  shift
done

[[ "$IMPLEMENTATION_COMMIT" =~ ^[0-9a-f]{40}$ ]] || { echo "REFUSING: exact implementation commit required" >&2; exit 3; }
require_sha "$OWNER_RECEIPT_SHA256" "owner receipt SHA"
require_sha "$PACKET_SHA256" "packet SHA"
require_sha "$INTERPRETER_SHA256" "fixed interpreter SHA"
[[ "$RUN_ROOT" = /* ]] || { echo "REFUSING: --run-root must be an absolute remote path" >&2; exit 3; }
[[ -f "$OWNER_RECEIPT" ]] || { echo "REFUSING: owner receipt missing" >&2; exit 3; }
PACKET_PATH="${PACKET_PATH:-$LOCAL_REPO/phase6/cuda-packets/PLAN030-S1-HARDVAL-SFT-VS-C15/task_packet.md}"
[[ -f "$PACKET_PATH" ]] || { echo "REFUSING: packet missing" >&2; exit 3; }
[[ "$(sha256_file "$OWNER_RECEIPT")" == "$OWNER_RECEIPT_SHA256" ]] || { echo "REFUSING: local receipt SHA drift" >&2; exit 3; }
[[ "$(sha256_file "$PACKET_PATH")" == "$PACKET_SHA256" ]] || { echo "REFUSING: local packet SHA drift" >&2; exit 3; }
if [[ -n "$SFT_CONTENT_DIGEST_SHA256" ]]; then require_sha "$SFT_CONTENT_DIGEST_SHA256" "SFT content digest"; fi
grep -Fq "\"fixed_interpreter_path\":\"$FIXED_INTERPRETER_PATH\",\"fixed_interpreter_sha256\":\"$INTERPRETER_SHA256\"" "$OWNER_RECEIPT" || {
  echo "REFUSING: fixed interpreter SHA does not bind canonical owner receipt" >&2; exit 3;
}

# Receipt paths are content-addressed and outside the code checkout. Do not echo
# its bytes or put it in the shell command line.
REMOTE_INPUT_DIR="${REMOTE_REPO}-plan030-s1-inputs"
REMOTE_RECEIPT="$REMOTE_INPUT_DIR/${OWNER_RECEIPT_SHA256}.json"
ssh "$HOST" "umask 077 && mkdir -p '$REMOTE_INPUT_DIR'"
rsync -az --chmod=F600 -- "$OWNER_RECEIPT" "$HOST:$REMOTE_RECEIPT"
echo "[local] receipt transferred and packet/receipt bytes verified locally; SYNC ONLY by default."

if [[ "$OWNER_FLAG" -ne 1 || "${PLAN030_S1_HARDVAL_OWNER_APPROVAL:-0}" != "1" ]]; then
  echo "[local] no remote launch: both owner gates are required (需 owner 批准后方可执行)."
  exit 0
fi
[[ -n "$SFT_CONTENT_DIGEST_SHA256" ]] || { echo "REFUSING: authorized launch requires --sft-content-digest-sha256" >&2; exit 3; }

# A single dedicated worktree path is deterministic per exact implementation.
# The remote side repeats receipt and packet hash checks before the launcher.
REMOTE_CHECKOUT="${REMOTE_REPO}-plan030-s1-${IMPLEMENTATION_COMMIT}"
ssh "$HOST" env \
  "IMPLEMENTATION_COMMIT=$IMPLEMENTATION_COMMIT" \
  "REMOTE_REPO=$REMOTE_REPO" \
  "REMOTE_CHECKOUT=$REMOTE_CHECKOUT" \
  "REMOTE_RECEIPT=$REMOTE_RECEIPT" \
  "OWNER_RECEIPT_SHA256=$OWNER_RECEIPT_SHA256" \
  "PACKET_SHA256=$PACKET_SHA256" \
  "INTERPRETER_SHA256=$INTERPRETER_SHA256" \
  "FIXED_INTERPRETER_PATH=$FIXED_INTERPRETER_PATH" \
  "RUN_ROOT=$RUN_ROOT" \
  "SFT_CONTENT_DIGEST_SHA256=$SFT_CONTENT_DIGEST_SHA256" \
  bash -s <<'REMOTE'
set -euo pipefail
sha256_file() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum -- "$1" | awk '{print $1}';
  else shasum -a 256 -- "$1" | awk '{print $1}'; fi
}
[[ -f "$REMOTE_RECEIPT" && "$(sha256_file "$REMOTE_RECEIPT")" == "$OWNER_RECEIPT_SHA256" ]] || {
  echo "REFUSING: remote owner receipt SHA drift" >&2; exit 3;
}
git -C "$REMOTE_REPO" cat-file -e "${IMPLEMENTATION_COMMIT}^{commit}" || {
  echo "REFUSING: exact implementation commit is unavailable in remote repository" >&2; exit 3;
}
if [[ -e "$REMOTE_CHECKOUT" ]]; then
  [[ -d "$REMOTE_CHECKOUT" ]] || { echo "REFUSING: checkout path is not a directory" >&2; exit 3; }
  [[ "$(git -C "$REMOTE_CHECKOUT" rev-parse HEAD)" == "$IMPLEMENTATION_COMMIT" ]] || { echo "REFUSING: existing checkout commit drift" >&2; exit 3; }
  [[ -z "$(git -C "$REMOTE_CHECKOUT" status --porcelain --untracked-files=all)" ]] || { echo "REFUSING: existing checkout is dirty" >&2; exit 3; }
else
  git -C "$REMOTE_REPO" worktree add --detach "$REMOTE_CHECKOUT" "$IMPLEMENTATION_COMMIT"
fi
PACKET_PATH="$REMOTE_CHECKOUT/phase6/cuda-packets/PLAN030-S1-HARDVAL-SFT-VS-C15/task_packet.md"
[[ -f "$PACKET_PATH" && "$(sha256_file "$PACKET_PATH")" == "$PACKET_SHA256" ]] || {
  echo "REFUSING: remote task packet SHA drift" >&2; exit 3;
}
[[ -x "$FIXED_INTERPRETER_PATH" ]] || { echo "REFUSING: fixed remote Python is unavailable" >&2; exit 3; }
[[ "$(sha256_file "$FIXED_INTERPRETER_PATH")" == "$INTERPRETER_SHA256" ]] || {
  echo "REFUSING: fixed remote interpreter SHA drift" >&2; exit 3;
}
mkdir -p "$RUN_ROOT"
# Receipt content remains unprinted. The launcher independently verifies clean
# checkout, hashes, identity, simulator, Reward-v3 and GPU inventory.
nohup env PLAN030_S1_HARDVAL_OWNER_APPROVAL=1 \
  bash "$REMOTE_CHECKOUT/phase6/cuda-packets/PLAN030-S1-HARDVAL-SFT-VS-C15/launch_hardval_eval.sh" \
  --i-have-owner-approval \
  --repo-root "$REMOTE_CHECKOUT" \
  --implementation-commit "$IMPLEMENTATION_COMMIT" \
  --owner-receipt "$REMOTE_RECEIPT" --owner-receipt-sha256 "$OWNER_RECEIPT_SHA256" \
  --packet-path "$PACKET_PATH" --packet-sha256 "$PACKET_SHA256" \
  --interpreter-sha256 "$INTERPRETER_SHA256" \
  --sft-content-digest-algorithm sha256_content_bag_v1_sorted_file_sha256_lf \
  --sft-content-digest-sha256 "$SFT_CONTENT_DIGEST_SHA256" \
  --run-root "$RUN_ROOT" \
  >"$RUN_ROOT/launch.log" 2>&1 &
echo "LAUNCH_PID=$!"
REMOTE

echo "[local] authorized remote launch submitted from clean detached checkout only."
