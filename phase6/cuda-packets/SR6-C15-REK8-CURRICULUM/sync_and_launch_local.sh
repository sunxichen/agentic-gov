#!/usr/bin/env bash
# Run on the laptop (owner-authorized). Syncs freeze+code to autodl_digitalcnzz and launches C15 re-K8.
set -euo pipefail
HOST="${HOST:-autodl_digitalcnzz}"
LOCAL_REPO="${LOCAL_REPO:-$(cd "$(dirname "$0")/../../.." && pwd)}"
REMOTE_REPO="${REMOTE_REPO:-/root/autodl-tmp/agentic-gov}"
# Prefer project venv; fall back to ART venv used by formal C0→C15.
REMOTE_PY_CANDIDATES=(
  "${REMOTE_REPO}/.venv/bin/python"
  "/root/autodl-tmp/src/OpenPipe-ART-main/.venv/bin/python"
)

echo "[local] rsync code + freeze data to ${HOST}:${REMOTE_REPO}"
rsync -az --relative \
  "${LOCAL_REPO}/./phase6/sr6_c15_rek8_freeze.py" \
  "${LOCAL_REPO}/./phase6/sr6_c15_rek8_executor.py" \
  "${LOCAL_REPO}/./phase6/sr6_c15_rek8_analyze.py" \
  "${LOCAL_REPO}/./phase6/sr5_final_reward_v3_k8_runtime.py" \
  "${LOCAL_REPO}/./phase6/sr5_final_reward_v3_k8_analyzer.py" \
  "${LOCAL_REPO}/./phase6/sr5_final_reward_v3_k8_executor.py" \
  "${LOCAL_REPO}/./phase6/free_rollout_eval.py" \
  "${LOCAL_REPO}/./phase6/data/sr6_c15_rek8_curriculum/" \
  "${LOCAL_REPO}/./phase6/data/sr5_final_prepared_pool_k8_preflight/" \
  "${LOCAL_REPO}/./phase6/data/hard_train_v2/" \
  "${LOCAL_REPO}/./phase6/data/hard_instances_v1/" \
  "${LOCAL_REPO}/./phase6/data/sr5_purchase_fwr_l1l2_redesign_wave1/" \
  "${LOCAL_REPO}/./phase6/data/sr5_mixed_rare_action_pilot_live/" \
  "${LOCAL_REPO}/./phase6/cuda-packets/SR6-C15-REK8-CURRICULUM/" \
  "${LOCAL_REPO}/./src/agentic_gov/reward/" \
  "${HOST}:${REMOTE_REPO}/"

# Default: sync only. GPU rollout is PAUSED pending ADR (merge vs unmerged LoRA).
if [[ "${C15_REK8_ALLOW_GPU_ROLLOUT:-0}" != "1" ]]; then
  echo "[local] SYNC ONLY — GPU rollout paused (set C15_REK8_ALLOW_GPU_ROLLOUT=1 only after ADR)."
  exit 0
fi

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
export C15_REK8_ALLOW_GPU_ROLLOUT=1
chmod +x phase6/cuda-packets/SR6-C15-REK8-CURRICULUM/launch_c15_rek8.sh
nohup bash phase6/cuda-packets/SR6-C15-REK8-CURRICULUM/launch_c15_rek8.sh \
  >"/root/autodl-tmp/agentic-gov-runs/c15rek8_launch_$(date -u +%m%d_%H%M%S).log" 2>&1 &
echo "LAUNCH_PID=$!"
REMOTE

echo "[local] remote launch submitted"
