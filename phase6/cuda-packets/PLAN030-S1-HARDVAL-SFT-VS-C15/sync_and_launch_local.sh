#!/usr/bin/env bash
# Run on the laptop. Syncs freeze+code for PLAN030-S1 hardval eval.
#
# ############################################################################
# #  需 owner 批准后方可执行 GPU 启动部分                                     #
# ############################################################################
# Default: SYNC ONLY. Remote GPU launch requires BOTH:
#   --i-have-owner-approval
#   PLAN030_S1_HARDVAL_OWNER_APPROVAL=1
set -euo pipefail

OWNER_FLAG=0
for arg in "$@"; do
  case "${arg}" in
    --i-have-owner-approval)
      OWNER_FLAG=1
      ;;
    --help|-h)
      cat <<'EOF'
Usage:
  # sync only (default, safe):
  bash sync_and_launch_local.sh

  # sync + remote launch (requires owner approval):
  PLAN030_S1_HARDVAL_OWNER_APPROVAL=1 \
    bash sync_and_launch_local.sh --i-have-owner-approval
EOF
      exit 0
      ;;
  esac
done

HOST="${HOST:-autodl_digitalcnzz}"
LOCAL_REPO="${LOCAL_REPO:-$(cd "$(dirname "$0")/../../.." && pwd)}"
REMOTE_REPO="${REMOTE_REPO:-/root/autodl-tmp/agentic-gov}"

echo "[local] rsync PLAN030-S1 code + freeze data to ${HOST}:${REMOTE_REPO}"
rsync -az --relative \
  "${LOCAL_REPO}/./phase6/plan030_s1_hardval_eval_freeze.py" \
  "${LOCAL_REPO}/./phase6/plan030_s1_hardval_eval_report.py" \
  "${LOCAL_REPO}/./phase6/paired_checkpoint_eval.py" \
  "${LOCAL_REPO}/./phase6/sr5_final_reward_v3_k8_runtime.py" \
  "${LOCAL_REPO}/./phase6/data/hard_val_v1/" \
  "${LOCAL_REPO}/./phase6/data/plan030_hard_val_v1_prime/" \
  "${LOCAL_REPO}/./phase6/data/plan030_s1_hardval_eval/" \
  "${LOCAL_REPO}/./phase6/cuda-packets/PLAN030-S1-HARDVAL-SFT-VS-C15/" \
  "${HOST}:${REMOTE_REPO}/" || {
    # Prime/eval freeze dirs may not exist yet; sync core code + source panel.
    echo "[local] full rsync partial-fail fallback: core paths only"
    rsync -az --relative \
      "${LOCAL_REPO}/./phase6/plan030_s1_hardval_eval_freeze.py" \
      "${LOCAL_REPO}/./phase6/plan030_s1_hardval_eval_report.py" \
      "${LOCAL_REPO}/./phase6/paired_checkpoint_eval.py" \
      "${LOCAL_REPO}/./phase6/sr5_final_reward_v3_k8_runtime.py" \
      "${LOCAL_REPO}/./phase6/data/hard_val_v1/" \
      "${LOCAL_REPO}/./phase6/cuda-packets/PLAN030-S1-HARDVAL-SFT-VS-C15/" \
      "${HOST}:${REMOTE_REPO}/"
  }

if [[ "${OWNER_FLAG}" -ne 1 ]]; then
  echo "[local] SYNC ONLY — missing --i-have-owner-approval (需 owner 批准后方可执行)."
  exit 0
fi

if [[ "${PLAN030_S1_HARDVAL_OWNER_APPROVAL:-0}" != "1" ]]; then
  echo "[local] SYNC ONLY — set PLAN030_S1_HARDVAL_OWNER_APPROVAL=1 only after written owner approval." >&2
  exit 3
fi

echo "[local] owner gates satisfied; submitting remote launch"
ssh "${HOST}" bash -s <<'REMOTE'
set -euo pipefail
REPO="${REPO:-/root/agentic-gov}"
cd "$REPO"
if [[ -x "$REPO/.venv/bin/python" ]]; then
  export VENV_PY="$REPO/.venv/bin/python"
elif [[ -x /root/autodl-tmp/src/OpenPipe-ART-main/.venv/bin/python ]]; then
  export VENV_PY=/root/autodl-tmp/src/OpenPipe-ART-main/.venv/bin/python
else
  echo "no python venv" >&2
  exit 2
fi
export REPO_ROOT="$REPO"
export PYTHONPATH="$REPO/src:$REPO"
export PLAN030_S1_HARDVAL_OWNER_APPROVAL=1
chmod +x phase6/cuda-packets/PLAN030-S1-HARDVAL-SFT-VS-C15/launch_hardval_eval.sh
nohup bash phase6/cuda-packets/PLAN030-S1-HARDVAL-SFT-VS-C15/launch_hardval_eval.sh \
  --i-have-owner-approval \
  >"/root/autodl-tmp/agentic-gov-runs/plan030_s1_hardval_launch_$(date -u +%m%d_%H%M%S).log" 2>&1 &
echo "LAUNCH_PID=$!"
REMOTE

echo "[local] remote launch submitted (still requires executor module on host)"
