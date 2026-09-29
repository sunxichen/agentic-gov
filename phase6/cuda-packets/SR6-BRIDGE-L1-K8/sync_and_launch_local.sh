#!/usr/bin/env bash
# Run on the laptop (owner-authorized). Syncs freeze+code+tasks to autodl_digitalcnzz.
# GPU rollout stays gated by BRIDGE_L1_K8_ALLOW_GPU_ROLLOUT + owner receipt env.
set -euo pipefail
HOST="${HOST:-autodl_digitalcnzz}"
LOCAL_REPO="${LOCAL_REPO:-$(cd "$(dirname "$0")/../../.." && pwd)}"
REMOTE_REPO="${REMOTE_REPO:-/root/agentic-gov}"

echo "[local] rsync code + bridge freeze + live tasks to ${HOST}:${REMOTE_REPO}"
(
  cd "${LOCAL_REPO}"
  rsync -az --relative \
    ./phase6/sr6_bridge_k8_freeze.py \
    ./phase6/sr6_bridge_k8_executor.py \
    ./phase6/sr6_bridge_k8_analyze.py \
    ./phase6/sr6_c15_rek8_executor.py \
    ./phase6/sr5_final_reward_v3_k8_runtime.py \
    ./phase6/sr5_final_reward_v3_k8_analyzer.py \
    ./phase6/free_rollout_eval.py \
    ./phase6/data/sr6_bridge_k8/ \
    ./phase6/data/sr6_bridge_l1_candidates/ \
    ./phase6/artifacts/sr6_bridge_k8_freeze_evidence/runtime_identity_amendment_20260726.json \
    ./phase6/artifacts/sr6_c15_rek8_merge_gates_evidence/C15_MERGE_RECEIPT.json \
    ./phase6/cuda-packets/SR6-BRIDGE-L1-K8/ \
    ./src/agentic_gov/reward/ \
    ./src/agentic_gov/runtime/tokenizer_config.py \
    "${HOST}:${REMOTE_REPO}/"
)

if [[ "${BRIDGE_L1_K8_ALLOW_GPU_ROLLOUT:-0}" != "1" ]]; then
  echo "[local] SYNC ONLY — GPU rollout gated (set BRIDGE_L1_K8_ALLOW_GPU_ROLLOUT=1 + owner receipt env)."
  exit 0
fi

if [[ -z "${BRIDGE_L1_K8_OWNER_RECEIPT_PATH:-}" || -z "${BRIDGE_L1_K8_OWNER_RECEIPT_SHA256:-}" ]]; then
  echo "[local] REFUSING launch: missing BRIDGE_L1_K8_OWNER_RECEIPT_PATH / SHA256" >&2
  exit 3
fi

# Sync owner receipt if it is under the local repo; otherwise require remote path.
if [[ -f "${BRIDGE_L1_K8_OWNER_RECEIPT_PATH}" ]]; then
  rsync -az "${BRIDGE_L1_K8_OWNER_RECEIPT_PATH}" \
    "${HOST}:${REMOTE_REPO}/phase6/artifacts/sr6_bridge_k8_owner_cuda_receipt.json"
  REMOTE_RECEIPT="${REMOTE_REPO}/phase6/artifacts/sr6_bridge_k8_owner_cuda_receipt.json"
else
  REMOTE_RECEIPT="${BRIDGE_L1_K8_OWNER_RECEIPT_PATH}"
fi

ssh "${HOST}" bash -s <<REMOTE
set -euo pipefail
REPO="${REMOTE_REPO}"
cd "\$REPO"
if [[ -x /root/autodl-tmp/src/OpenPipe-ART-main/vllm_runtime/.venv/bin/python ]]; then
  export VENV_PY=/root/autodl-tmp/src/OpenPipe-ART-main/vllm_runtime/.venv/bin/python
elif [[ -x /root/autodl-tmp/src/OpenPipe-ART-main/.venv/bin/python ]]; then
  export VENV_PY=/root/autodl-tmp/src/OpenPipe-ART-main/.venv/bin/python
elif [[ -x "\$REPO/.venv/bin/python" ]]; then
  export VENV_PY="\$REPO/.venv/bin/python"
else
  echo "no python venv" >&2
  exit 2
fi
export REPO_ROOT="\$REPO"
export PYTHONPATH="\$REPO/src:\$REPO"
export BRIDGE_L1_K8_ALLOW_GPU_ROLLOUT=1
export BRIDGE_L1_K8_OWNER_RECEIPT_PATH="${REMOTE_RECEIPT}"
export BRIDGE_L1_K8_OWNER_RECEIPT_SHA256="${BRIDGE_L1_K8_OWNER_RECEIPT_SHA256}"
chmod +x phase6/cuda-packets/SR6-BRIDGE-L1-K8/launch_bridge_k8.sh
nohup bash phase6/cuda-packets/SR6-BRIDGE-L1-K8/launch_bridge_k8.sh \
  >"/root/autodl-tmp/agentic-gov-runs/bridgek8_launch_\$(date -u +%m%d_%H%M%S).log" 2>&1 &
echo "LAUNCH_PID=\$!"
REMOTE

echo "[local] remote launch submitted"
