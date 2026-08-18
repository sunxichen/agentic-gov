#!/usr/bin/env bash
# Non-destructive exact-commit bundle deploy + CPU preflight for P5-T4 GPU-E.
# Sync, CPU preflight, and launch are intentionally separate.
#
# CPU-only: no CUDA, no model load, no provider calls. The launch shell itself
# is the CPU-wave gate — it refuses without the owner receipt and dual envs.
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
       sync_and_preflight.sh --remote-phase-d-preflight --i-have-owner-approval
       sync_and_preflight.sh --remote-phase-d-launch --i-have-owner-approval --i-have-owner-launch-approval
       sync_and_preflight.sh --remote-phase-e1-preflight --i-have-owner-approval
       sync_and_preflight.sh --remote-phase-e1-launch --i-have-owner-approval --i-have-owner-launch-approval
       sync_and_preflight.sh --remote-phase-e2-preflight --i-have-owner-approval
       sync_and_preflight.sh --remote-phase-e2-launch --i-have-owner-approval --i-have-owner-launch-approval
       sync_and_preflight.sh --remote-phase-e3-preflight --i-have-owner-approval
       sync_and_preflight.sh --remote-phase-e3-launch --i-have-owner-approval --i-have-owner-launch-approval
       sync_and_preflight.sh --remote-phase-e4-preflight --i-have-owner-approval
       sync_and_preflight.sh --remote-phase-e4-launch --i-have-owner-approval --i-have-owner-launch-approval
       sync_and_preflight.sh --remote-phase-e5-preflight --i-have-owner-approval
       sync_and_preflight.sh --remote-phase-e5-launch --i-have-owner-approval --i-have-owner-launch-approval
       sync_and_preflight.sh --remote-t5-preflight --i-have-owner-approval
       sync_and_preflight.sh --remote-t5-launch --i-have-owner-approval --i-have-owner-launch-approval
       # remote-phase-d-launch also requires PLAN030_P5_T4_PHASE_D_EXECUTE=1
       # remote-phase-e1-launch also requires PLAN030_P5_T4_PHASE_E1_EXECUTE=1
       # remote-phase-e2-launch also requires PLAN030_P5_T4_PHASE_E2_EXECUTE=1
       # remote-phase-e3-launch also requires PLAN030_P5_T4_PHASE_E3_EXECUTE=1
       # remote-phase-e4-launch also requires PLAN030_P5_T4_PHASE_E4_EXECUTE=1
       # remote-phase-e5-launch also requires PLAN030_P5_T4_PHASE_E5_EXECUTE=1
       # remote-t5-launch also requires PLAN030_P5_T4_T5_EXECUTE=1 (signed T5 receipt)
EOF
}
COMMIT="$(git -C "$ROOT" rev-parse HEAD)"
SHORT="${COMMIT:0:12}"
REMOTE_BUNDLE="$REMOTE_BASE/agentic-gov-p5t4-$SHORT.bundle"
REMOTE_REPO="$REMOTE_BASE/agentic-gov-p5t4-source-$SHORT"
REMOTE_INPUT="$REMOTE_BASE/agentic-gov-p5t4-inputs"
BUNDLE="$(mktemp "${TMPDIR:-/tmp}/agentic-gov-p5t4-$SHORT.XXXXXX.bundle")"
trap 'rm -f "$BUNDLE"' EXIT

transfer_commit() {
  # Regenerate the executed-module digest manifest locally (CPU, Rule 2) so the
  # exact-commit bundle carries it to the remote preflight.
  PYTHONPATH="$ROOT/src:$ROOT" python3 -m phase6.plan030_p5_t4_preflight write-manifest >/dev/null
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
  [[ -n "${REMOTE_PYTHON_BIN}" ]] || { echo 'REFUSING: REMOTE_PYTHON_BIN empty' >&2; exit 3; }
  local now_utc
  now_utc="$(date -u +%Y%m%dT%H%M%SZ)"
  ssh "$REMOTE_HOST" "set -eu; cd -- $(quote "$REMOTE_REPO"); test \$(git rev-parse HEAD) = $(quote "$COMMIT"); test -z \"\$(git status --porcelain --untracked-files=all)\"; test -x $(quote "$REMOTE_PYTHON_BIN"); PYTHONPATH=$(quote "$REMOTE_REPO/src:$REMOTE_REPO") $(quote "$REMOTE_PYTHON_BIN") -m phase6.plan030_p5_t4_preflight verify --owner-receipt $(quote "$REMOTE_RECEIPT") --owner-receipt-sha256 $(quote "$OWNER_RECEIPT_SHA256") --now-utc $(quote "$now_utc")"
}

start_launch() {
  # Launch approval must already be set locally; remote child inherits both gates.
  [[ "${PLAN030_P5_T4_LAUNCH_APPROVAL:-0}" == 1 ]] || {
    echo 'REFUSING: PLAN030_P5_T4_LAUNCH_APPROVAL unset (exit 4 fail-closed)' >&2
    exit 4
  }
  local log="$REMOTE_INPUT/launch-$OWNER_RECEIPT_SHA256.log" pid="$REMOTE_INPUT/launch-$OWNER_RECEIPT_SHA256.pid"
  ssh "$REMOTE_HOST" "set -eu; cd -- $(quote "$REMOTE_REPO"); test \$(git rev-parse HEAD) = $(quote "$COMMIT"); test -z \"\$(git status --porcelain --untracked-files=all)\"; test ! -e $(quote "$log") && test ! -e $(quote "$pid"); nohup env PLAN030_P5_T4_OWNER_APPROVAL=1 PLAN030_P5_T4_LAUNCH_APPROVAL=1 REPO_ROOT=$(quote "$REMOTE_REPO") PYTHON_BIN=$(quote "$REMOTE_PYTHON_BIN") OWNER_RECEIPT=$(quote "$REMOTE_RECEIPT") OWNER_RECEIPT_SHA256=$(quote "$OWNER_RECEIPT_SHA256") bash phase6/cuda-packets/P5-T4-GRPO/launch_p5_t4.sh --i-have-owner-approval > $(quote "$log") 2>&1 < /dev/null & p=\$!; printf '%s\\n' \"\$p\" > $(quote "$pid"); chmod 600 $(quote "$log") $(quote "$pid"); kill -0 \"\$p\""
}

remote_phase_d() {
  # Phase D launcher (dry-run or execute) on the remote exact commit.
  transfer_commit
  transfer_receipt
  local mode="$1"  # dry-run | execute
  local extra_flags="--dry-run"
  if [[ "$mode" == execute ]]; then
    [[ "${PLAN030_P5_T4_PHASE_D_EXECUTE:-0}" == 1 ]] || {
      echo 'REFUSING: PLAN030_P5_T4_PHASE_D_EXECUTE=1 required for execute (AUTHORIZE_PHASE_D_TRAIN)' >&2
      exit 4
    }
    extra_flags="--execute-train"
  fi
  local log="$REMOTE_INPUT/phase-d-$mode-$OWNER_RECEIPT_SHA256.log" pid="$REMOTE_INPUT/phase-d-$mode-$OWNER_RECEIPT_SHA256.pid"
  ssh "$REMOTE_HOST" "set -eu; cd -- $(quote "$REMOTE_REPO"); test \$(git rev-parse HEAD) = $(quote "$COMMIT"); test -z \"\$(git status --porcelain --untracked-files=all)\"; test ! -e $(quote "$log") && test ! -e $(quote "$pid"); nohup env PLAN030_P5_T4_OWNER_APPROVAL=1 PLAN030_P5_T4_LAUNCH_APPROVAL=1 PLAN030_P5_T4_PHASE_D_EXECUTE=${PLAN030_P5_T4_PHASE_D_EXECUTE:-0} REPO_ROOT=$(quote "$REMOTE_REPO") PYTHON_BIN=$(quote "$REMOTE_PYTHON_BIN") OWNER_RECEIPT=$(quote "$REMOTE_RECEIPT") OWNER_RECEIPT_SHA256=$(quote "$OWNER_RECEIPT_SHA256") bash phase6/cuda-packets/P5-T4-GRPO/launch_p5_t4_phase_d.sh --i-have-owner-approval $extra_flags > $(quote "$log") 2>&1 < /dev/null & p=\$!; printf '%s\\n' \"\$p\" > $(quote "$pid"); chmod 600 $(quote "$log") $(quote "$pid"); kill -0 \"\$p\""
  echo "phase-d-$mode log: $log pid: $pid"
}

remote_phase_e1() {
  # Phase E1 launcher (dry-run or execute) on the remote exact commit.
  # Use vllm_runtime python for train path (torch/CUDA).
  transfer_commit
  transfer_receipt
  local mode="$1"  # dry-run | execute
  local extra_flags="--dry-run"
  if [[ "$mode" == execute ]]; then
    [[ "${PLAN030_P5_T4_PHASE_E1_EXECUTE:-0}" == 1 ]] || {
      echo 'REFUSING: PLAN030_P5_T4_PHASE_E1_EXECUTE=1 required for execute' >&2
      exit 4
    }
    extra_flags="--execute-train"
  fi
  # Use ART .venv (same as Phase D / REMOTE_PYTHON_BIN), not vllm_runtime alone.
  local art_py="${REMOTE_PYTHON_BIN:-/root/autodl-tmp/src/OpenPipe-ART-main/.venv/bin/python}"
  local log="$REMOTE_INPUT/phase-e1-$mode-$OWNER_RECEIPT_SHA256.log" pid="$REMOTE_INPUT/phase-e1-$mode-$OWNER_RECEIPT_SHA256.pid"
  ssh "$REMOTE_HOST" "set -eu; cd -- $(quote "$REMOTE_REPO"); test \$(git rev-parse HEAD) = $(quote "$COMMIT"); test -z \"\$(git status --porcelain --untracked-files=all)\"; test ! -e $(quote "$log") && test ! -e $(quote "$pid"); nohup env PLAN030_P5_T4_OWNER_APPROVAL=1 PLAN030_P5_T4_LAUNCH_APPROVAL=1 PLAN030_P5_T4_PHASE_E1_EXECUTE=${PLAN030_P5_T4_PHASE_E1_EXECUTE:-0} REPO_ROOT=$(quote "$REMOTE_REPO") PYTHON_BIN=$(quote "$art_py") OWNER_RECEIPT=$(quote "$REMOTE_RECEIPT") OWNER_RECEIPT_SHA256=$(quote "$OWNER_RECEIPT_SHA256") bash phase6/cuda-packets/P5-T4-GRPO/launch_p5_t4_phase_e1.sh --i-have-owner-approval $extra_flags > $(quote "$log") 2>&1 < /dev/null & p=\$!; printf '%s\\n' \"\$p\" > $(quote "$pid"); chmod 600 $(quote "$log") $(quote "$pid"); kill -0 \"\$p\""
  echo "phase-e1-$mode log: $log pid: $pid"
}

remote_phase_e2() {
  transfer_commit
  transfer_receipt
  local mode="$1"
  local extra_flags="--dry-run"
  if [[ "$mode" == execute ]]; then
    [[ "${PLAN030_P5_T4_PHASE_E2_EXECUTE:-0}" == 1 ]] || {
      echo 'REFUSING: PLAN030_P5_T4_PHASE_E2_EXECUTE=1 required for execute' >&2
      exit 4
    }
    extra_flags="--execute-train"
  fi
  local art_py="${REMOTE_PYTHON_BIN:-/root/autodl-tmp/src/OpenPipe-ART-main/.venv/bin/python}"
  local log="$REMOTE_INPUT/phase-e2-$mode-$OWNER_RECEIPT_SHA256.log" pid="$REMOTE_INPUT/phase-e2-$mode-$OWNER_RECEIPT_SHA256.pid"
  ssh "$REMOTE_HOST" "set -eu; cd -- $(quote "$REMOTE_REPO"); test \$(git rev-parse HEAD) = $(quote "$COMMIT"); test -z \"\$(git status --porcelain --untracked-files=all)\"; test ! -e $(quote "$log") && test ! -e $(quote "$pid"); nohup env PLAN030_P5_T4_OWNER_APPROVAL=1 PLAN030_P5_T4_LAUNCH_APPROVAL=1 PLAN030_P5_T4_PHASE_E2_EXECUTE=${PLAN030_P5_T4_PHASE_E2_EXECUTE:-0} REPO_ROOT=$(quote "$REMOTE_REPO") PYTHON_BIN=$(quote "$art_py") OWNER_RECEIPT=$(quote "$REMOTE_RECEIPT") OWNER_RECEIPT_SHA256=$(quote "$OWNER_RECEIPT_SHA256") bash phase6/cuda-packets/P5-T4-GRPO/launch_p5_t4_phase_e2.sh --i-have-owner-approval $extra_flags > $(quote "$log") 2>&1 < /dev/null & p=\$!; printf '%s\\n' \"\$p\" > $(quote "$pid"); chmod 600 $(quote "$log") $(quote "$pid"); kill -0 \"\$p\""
  echo "phase-e2-$mode log: $log pid: $pid"
}

remote_phase_e3() {
  transfer_commit
  transfer_receipt
  local mode="$1"
  local extra_flags="--dry-run"
  if [[ "$mode" == execute ]]; then
    [[ "${PLAN030_P5_T4_PHASE_E3_EXECUTE:-0}" == 1 ]] || {
      echo 'REFUSING: PLAN030_P5_T4_PHASE_E3_EXECUTE=1 required for execute' >&2
      exit 4
    }
    extra_flags="--execute-train"
  fi
  local art_py="${REMOTE_PYTHON_BIN:-/root/autodl-tmp/src/OpenPipe-ART-main/.venv/bin/python}"
  local log="$REMOTE_INPUT/phase-e3-$mode-$OWNER_RECEIPT_SHA256.log" pid="$REMOTE_INPUT/phase-e3-$mode-$OWNER_RECEIPT_SHA256.pid"
  ssh "$REMOTE_HOST" "set -eu; cd -- $(quote "$REMOTE_REPO"); test \$(git rev-parse HEAD) = $(quote "$COMMIT"); test -z \"\$(git status --porcelain --untracked-files=all)\"; test ! -e $(quote "$log") && test ! -e $(quote "$pid"); nohup env PLAN030_P5_T4_OWNER_APPROVAL=1 PLAN030_P5_T4_LAUNCH_APPROVAL=1 PLAN030_P5_T4_PHASE_E3_EXECUTE=${PLAN030_P5_T4_PHASE_E3_EXECUTE:-0} REPO_ROOT=$(quote "$REMOTE_REPO") PYTHON_BIN=$(quote "$art_py") OWNER_RECEIPT=$(quote "$REMOTE_RECEIPT") OWNER_RECEIPT_SHA256=$(quote "$OWNER_RECEIPT_SHA256") bash phase6/cuda-packets/P5-T4-GRPO/launch_p5_t4_phase_e3.sh --i-have-owner-approval $extra_flags > $(quote "$log") 2>&1 < /dev/null & p=\$!; printf '%s\\n' \"\$p\" > $(quote "$pid"); chmod 600 $(quote "$log") $(quote "$pid"); kill -0 \"\$p\""
  echo "phase-e3-$mode log: $log pid: $pid"
}

remote_phase_e4() {
  transfer_commit
  transfer_receipt
  local mode="$1"
  local extra_flags="--dry-run"
  if [[ "$mode" == execute ]]; then
    [[ "${PLAN030_P5_T4_PHASE_E4_EXECUTE:-0}" == 1 ]] || {
      echo 'REFUSING: PLAN030_P5_T4_PHASE_E4_EXECUTE=1 required for execute' >&2
      exit 4
    }
    extra_flags="--execute-train"
  fi
  local art_py="${REMOTE_PYTHON_BIN:-/root/autodl-tmp/src/OpenPipe-ART-main/.venv/bin/python}"
  local log="$REMOTE_INPUT/phase-e4-$mode-$OWNER_RECEIPT_SHA256.log" pid="$REMOTE_INPUT/phase-e4-$mode-$OWNER_RECEIPT_SHA256.pid"
  ssh "$REMOTE_HOST" "set -eu; cd -- $(quote "$REMOTE_REPO"); test \$(git rev-parse HEAD) = $(quote "$COMMIT"); test -z \"\$(git status --porcelain --untracked-files=all)\"; test ! -e $(quote "$log") && test ! -e $(quote "$pid"); nohup env PLAN030_P5_T4_OWNER_APPROVAL=1 PLAN030_P5_T4_LAUNCH_APPROVAL=1 PLAN030_P5_T4_PHASE_E4_EXECUTE=${PLAN030_P5_T4_PHASE_E4_EXECUTE:-0} REPO_ROOT=$(quote "$REMOTE_REPO") PYTHON_BIN=$(quote "$art_py") OWNER_RECEIPT=$(quote "$REMOTE_RECEIPT") OWNER_RECEIPT_SHA256=$(quote "$OWNER_RECEIPT_SHA256") bash phase6/cuda-packets/P5-T4-GRPO/launch_p5_t4_phase_e4.sh --i-have-owner-approval $extra_flags > $(quote "$log") 2>&1 < /dev/null & p=\$!; printf '%s\\n' \"\$p\" > $(quote "$pid"); chmod 600 $(quote "$log") $(quote "$pid"); kill -0 \"\$p\""
  echo "phase-e4-$mode log: $log pid: $pid"
}

remote_phase_e5() {
  transfer_commit
  transfer_receipt
  local mode="$1"
  local extra_flags="--dry-run"
  if [[ "$mode" == execute ]]; then
    [[ "${PLAN030_P5_T4_PHASE_E5_EXECUTE:-0}" == 1 ]] || {
      echo 'REFUSING: PLAN030_P5_T4_PHASE_E5_EXECUTE=1 required for execute' >&2
      exit 4
    }
    extra_flags="--execute-train"
  fi
  local art_py="${REMOTE_PYTHON_BIN:-/root/autodl-tmp/src/OpenPipe-ART-main/.venv/bin/python}"
  local log="$REMOTE_INPUT/phase-e5-$mode-$OWNER_RECEIPT_SHA256.log" pid="$REMOTE_INPUT/phase-e5-$mode-$OWNER_RECEIPT_SHA256.pid"
  ssh "$REMOTE_HOST" "set -eu; cd -- $(quote "$REMOTE_REPO"); test \$(git rev-parse HEAD) = $(quote "$COMMIT"); test -z \"\$(git status --porcelain --untracked-files=all)\"; test ! -e $(quote "$log") && test ! -e $(quote "$pid"); nohup env PLAN030_P5_T4_OWNER_APPROVAL=1 PLAN030_P5_T4_LAUNCH_APPROVAL=1 PLAN030_P5_T4_PHASE_E5_EXECUTE=${PLAN030_P5_T4_PHASE_E5_EXECUTE:-0} REPO_ROOT=$(quote "$REMOTE_REPO") PYTHON_BIN=$(quote "$art_py") OWNER_RECEIPT=$(quote "$REMOTE_RECEIPT") OWNER_RECEIPT_SHA256=$(quote "$OWNER_RECEIPT_SHA256") bash phase6/cuda-packets/P5-T4-GRPO/launch_p5_t4_phase_e5.sh --i-have-owner-approval $extra_flags > $(quote "$log") 2>&1 < /dev/null & p=\$!; printf '%s\\n' \"\$p\" > $(quote "$pid"); chmod 600 $(quote "$log") $(quote "$pid"); kill -0 \"\$p\""
  echo "phase-e5-$mode log: $log pid: $pid"
}

remote_t5() {
  # T5 final-holdout launcher (dry-run or execute) on the remote exact commit.
  # T5 = 1,000 holdout x K8 x 2 arms = 16,000 eps; needs a SIGNED T5 receipt
  # (execution_authorized=true) to execute — the unsigned DRAFT only passes
  # the CPU dry preflight.
  transfer_commit
  transfer_receipt
  local mode="$1"  # dry-run | execute
  local extra_flags="--dry-run"
  if [[ "$mode" == execute ]]; then
    [[ "${PLAN030_P5_T4_T5_EXECUTE:-0}" == 1 ]] || {
      echo 'REFUSING: PLAN030_P5_T4_T5_EXECUTE=1 required for execute (signed T5 receipt)' >&2
      exit 4
    }
    extra_flags="--execute"
  fi
  local art_py="${REMOTE_PYTHON_BIN:-/root/autodl-tmp/src/OpenPipe-ART-main/.venv/bin/python}"
  local log="$REMOTE_INPUT/t5-$mode-$OWNER_RECEIPT_SHA256.log" pid="$REMOTE_INPUT/t5-$mode-$OWNER_RECEIPT_SHA256.pid"
  ssh "$REMOTE_HOST" "set -eu; cd -- $(quote "$REMOTE_REPO"); test \$(git rev-parse HEAD) = $(quote "$COMMIT"); test -z \"\$(git status --porcelain --untracked-files=all)\"; test ! -e $(quote "$log") && test ! -e $(quote "$pid"); nohup env PLAN030_P5_T4_OWNER_APPROVAL=1 PLAN030_P5_T4_LAUNCH_APPROVAL=1 PLAN030_P5_T4_T5_EXECUTE=${PLAN030_P5_T4_T5_EXECUTE:-0} REPO_ROOT=$(quote "$REMOTE_REPO") PYTHON_BIN=$(quote "$art_py") OWNER_RECEIPT=$(quote "$REMOTE_RECEIPT") OWNER_RECEIPT_SHA256=$(quote "$OWNER_RECEIPT_SHA256") bash phase6/cuda-packets/P5-T4-GRPO/launch_p5_t4_t5.sh --i-have-owner-approval $extra_flags > $(quote "$log") 2>&1 < /dev/null & p=\$!; printf '%s\\n' \"\$p\" > $(quote "$pid"); chmod 600 $(quote "$log") $(quote "$pid"); kill -0 \"\$p\""
  echo "t5-$mode log: $log pid: $pid"
}

case "${1:---sync-only}" in
  --sync-only) [[ "$#" == 1 || "$#" == 0 ]] || exit 2; transfer_commit ;;
  --remote-preflight)
    [[ "${2:-}" == --i-have-owner-approval && "$#" == 2 ]] || exit 3
    [[ "${PLAN030_P5_T4_OWNER_APPROVAL:-0}" == 1 ]] || exit 3
    remote_preflight
    ;;
  --remote-phase-d-preflight)
    [[ "$#" == 2 && " $* " == *' --i-have-owner-approval '* ]] || exit 3
    [[ "${PLAN030_P5_T4_OWNER_APPROVAL:-0}" == 1 ]] || exit 3
    remote_phase_d dry-run
    ;;
  --remote-phase-d-launch)
    [[ "$#" == 3 && " $* " == *' --i-have-owner-approval '* && " $* " == *' --i-have-owner-launch-approval '* ]] || exit 3
    [[ "${PLAN030_P5_T4_OWNER_APPROVAL:-0}" == 1 ]] || exit 3
    [[ "${PLAN030_P5_T4_LAUNCH_APPROVAL:-0}" == 1 ]] || exit 3
    remote_phase_d execute
    ;;
  --remote-phase-e1-preflight)
    [[ "$#" == 2 && " $* " == *' --i-have-owner-approval '* ]] || exit 3
    [[ "${PLAN030_P5_T4_OWNER_APPROVAL:-0}" == 1 ]] || exit 3
    remote_phase_e1 dry-run
    ;;
  --remote-phase-e1-launch)
    [[ "$#" == 3 && " $* " == *' --i-have-owner-approval '* && " $* " == *' --i-have-owner-launch-approval '* ]] || exit 3
    [[ "${PLAN030_P5_T4_OWNER_APPROVAL:-0}" == 1 ]] || exit 3
    [[ "${PLAN030_P5_T4_LAUNCH_APPROVAL:-0}" == 1 ]] || exit 3
    remote_phase_e1 execute
    ;;
  --remote-phase-e2-preflight)
    [[ "$#" == 2 && " $* " == *' --i-have-owner-approval '* ]] || exit 3
    [[ "${PLAN030_P5_T4_OWNER_APPROVAL:-0}" == 1 ]] || exit 3
    remote_phase_e2 dry-run
    ;;
  --remote-phase-e2-launch)
    [[ "$#" == 3 && " $* " == *' --i-have-owner-approval '* && " $* " == *' --i-have-owner-launch-approval '* ]] || exit 3
    [[ "${PLAN030_P5_T4_OWNER_APPROVAL:-0}" == 1 ]] || exit 3
    [[ "${PLAN030_P5_T4_LAUNCH_APPROVAL:-0}" == 1 ]] || exit 3
    remote_phase_e2 execute
    ;;
  --remote-phase-e3-preflight)
    [[ "$#" == 2 && " $* " == *' --i-have-owner-approval '* ]] || exit 3
    [[ "${PLAN030_P5_T4_OWNER_APPROVAL:-0}" == 1 ]] || exit 3
    remote_phase_e3 dry-run
    ;;
  --remote-phase-e3-launch)
    [[ "$#" == 3 && " $* " == *' --i-have-owner-approval '* && " $* " == *' --i-have-owner-launch-approval '* ]] || exit 3
    [[ "${PLAN030_P5_T4_OWNER_APPROVAL:-0}" == 1 ]] || exit 3
    [[ "${PLAN030_P5_T4_LAUNCH_APPROVAL:-0}" == 1 ]] || exit 3
    remote_phase_e3 execute
    ;;
  --remote-phase-e4-preflight)
    [[ "$#" == 2 && " $* " == *' --i-have-owner-approval '* ]] || exit 3
    [[ "${PLAN030_P5_T4_OWNER_APPROVAL:-0}" == 1 ]] || exit 3
    remote_phase_e4 dry-run
    ;;
  --remote-phase-e4-launch)
    [[ "$#" == 3 && " $* " == *' --i-have-owner-approval '* && " $* " == *' --i-have-owner-launch-approval '* ]] || exit 3
    [[ "${PLAN030_P5_T4_OWNER_APPROVAL:-0}" == 1 ]] || exit 3
    [[ "${PLAN030_P5_T4_LAUNCH_APPROVAL:-0}" == 1 ]] || exit 3
    remote_phase_e4 execute
    ;;
  --remote-phase-e5-preflight)
    [[ "$#" == 2 && " $* " == *' --i-have-owner-approval '* ]] || exit 3
    [[ "${PLAN030_P5_T4_OWNER_APPROVAL:-0}" == 1 ]] || exit 3
    remote_phase_e5 dry-run
    ;;
  --remote-phase-e5-launch)
    [[ "$#" == 3 && " $* " == *' --i-have-owner-approval '* && " $* " == *' --i-have-owner-launch-approval '* ]] || exit 3
    [[ "${PLAN030_P5_T4_OWNER_APPROVAL:-0}" == 1 ]] || exit 3
    [[ "${PLAN030_P5_T4_LAUNCH_APPROVAL:-0}" == 1 ]] || exit 3
    remote_phase_e5 execute
    ;;
  --remote-t5-preflight)
    [[ "$#" == 2 && " $* " == *' --i-have-owner-approval '* ]] || exit 3
    [[ "${PLAN030_P5_T4_OWNER_APPROVAL:-0}" == 1 ]] || exit 3
    remote_t5 dry-run
    ;;
  --remote-t5-launch)
    [[ "$#" == 3 && " $* " == *' --i-have-owner-approval '* && " $* " == *' --i-have-owner-launch-approval '* ]] || exit 3
    [[ "${PLAN030_P5_T4_OWNER_APPROVAL:-0}" == 1 ]] || exit 3
    [[ "${PLAN030_P5_T4_LAUNCH_APPROVAL:-0}" == 1 ]] || exit 3
    remote_t5 execute
    ;;
  --remote-launch)
    [[ "$#" == 3 && " $* " == *' --i-have-owner-approval '* && " $* " == *' --i-have-owner-launch-approval '* ]] || exit 3
    [[ "${PLAN030_P5_T4_OWNER_APPROVAL:-0}" == 1 ]] || exit 3
    [[ "${PLAN030_P5_T4_LAUNCH_APPROVAL:-0}" == 1 ]] || exit 3
    remote_preflight
    start_launch
    ;;
  -h|--help) usage ;;
  *) usage >&2; exit 2 ;;
esac
