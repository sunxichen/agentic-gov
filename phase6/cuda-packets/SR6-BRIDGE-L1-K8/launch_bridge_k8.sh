#!/usr/bin/env bash
# Bridge L1 K8: exact 24×8 = 192 episodes, dual GPU 96+96.
# Hard stop after post-analysis; never start Bridge-32 / C15→C20 / C30.
set -euo pipefail

if [[ "${BRIDGE_L1_K8_ALLOW_GPU_ROLLOUT:-0}" != "1" ]]; then
  echo "REFUSING: Bridge L1 K8 GPU rollout requires BRIDGE_L1_K8_ALLOW_GPU_ROLLOUT=1" >&2
  echo "Plus owner receipt env (see task_packet.md)." >&2
  exit 3
fi

RECEIPT_PATH="${BRIDGE_L1_K8_OWNER_RECEIPT_PATH:-}"
RECEIPT_SHA="${BRIDGE_L1_K8_OWNER_RECEIPT_SHA256:-}"
if [[ -z "${RECEIPT_PATH}" || -z "${RECEIPT_SHA}" ]]; then
  echo "REFUSING: set BRIDGE_L1_K8_OWNER_RECEIPT_PATH and BRIDGE_L1_K8_OWNER_RECEIPT_SHA256" >&2
  exit 3
fi
if [[ ! -f "${RECEIPT_PATH}" ]]; then
  echo "REFUSING: owner receipt missing: ${RECEIPT_PATH}" >&2
  exit 3
fi
ACTUAL_SHA="$(sha256sum "${RECEIPT_PATH}" | awk '{print $1}')"
if [[ "${ACTUAL_SHA}" != "${RECEIPT_SHA}" ]]; then
  echo "REFUSING: owner receipt sha mismatch actual=${ACTUAL_SHA} expected=${RECEIPT_SHA}" >&2
  exit 3
fi

REPO_ROOT="${REPO_ROOT:-/root/agentic-gov}"
cd "$REPO_ROOT"
export PYTHONPATH="${REPO_ROOT}/src:${REPO_ROOT}${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

RUN_NAME="${RUN_NAME:-bridgek8_$(date -u +%m%d_%H%M%S)}"
RUN_ROOT="${RUN_ROOT:-/root/autodl-tmp/agentic-gov-runs/${RUN_NAME}}"
DATA_DIR="${DATA_DIR:-${REPO_ROOT}/phase6/data/sr6_bridge_k8}"
RUNTIME_AMENDMENT="${RUNTIME_AMENDMENT:-${REPO_ROOT}/phase6/artifacts/sr6_bridge_k8_freeze_evidence/runtime_identity_amendment_20260726.json}"
VENV_PY="${VENV_PY:-${REPO_ROOT}/.venv/bin/python}"
export PATH="$(dirname "${VENV_PY}"):${PATH}"

mkdir -p "${RUN_ROOT}"/{logs,shard0,shard1,merged,evidence}
echo "[bridge-k8] RUN_ROOT=${RUN_ROOT}"
echo "[bridge-k8] owner_receipt_sha=${RECEIPT_SHA}"

if [[ ! -f "${DATA_DIR}/bridge_k8_execution_freeze.json" ]]; then
  echo "[bridge-k8] freeze missing at ${DATA_DIR}; writing CPU freeze first"
  "${VENV_PY}" -m phase6.sr6_bridge_k8_freeze --write \
    --data-dir "${DATA_DIR}" \
    --evidence-dir "${RUN_ROOT}/evidence/cpu_freeze"
fi

echo "[bridge-k8] host preflight (merged full agent; no enable_lora)"
PRE_ARGS=(
  --output-dir "${RUN_ROOT}"
  --data-dir "${DATA_DIR}"
  --runtime-amendment "${RUNTIME_AMENDMENT}"
  --owner-receipt "${RECEIPT_PATH}"
  --owner-receipt-sha256 "${RECEIPT_SHA}"
)
"${VENV_PY}" -m phase6.sr6_bridge_k8_executor host-preflight "${PRE_ARGS[@]}"

IDENTITY="${RUN_ROOT}/execution_identity.json"
WORKER_ARGS=(
  --identity "${IDENTITY}"
  --data-dir "${DATA_DIR}"
  --runtime-amendment "${RUNTIME_AMENDMENT}"
  --episode-concurrency "${EPISODE_CONCURRENCY:-8}"
)

echo "[bridge-k8] launching dual workers 96+96 (no total wallclock cap)"
CUDA_VISIBLE_DEVICES=0 "${VENV_PY}" -m phase6.sr6_bridge_k8_executor worker \
  --output-dir "${RUN_ROOT}/shard0" --shard 0 "${WORKER_ARGS[@]}" \
  >"${RUN_ROOT}/logs/shard0.log" 2>&1 &
PID0=$!
echo "${PID0}" >"${RUN_ROOT}/logs/shard0.pid"

CUDA_VISIBLE_DEVICES=1 "${VENV_PY}" -m phase6.sr6_bridge_k8_executor worker \
  --output-dir "${RUN_ROOT}/shard1" --shard 1 "${WORKER_ARGS[@]}" \
  >"${RUN_ROOT}/logs/shard1.log" 2>&1 &
PID1=$!
echo "${PID1}" >"${RUN_ROOT}/logs/shard1.pid"

echo "[bridge-k8] pids shard0=${PID0} shard1=${PID1}"
set +e
wait "${PID0}"
RC0=$?
wait "${PID1}"
RC1=$?
set -e
echo "[bridge-k8] worker exit codes rc0=${RC0} rc1=${RC1}"
if [[ "${RC0}" -ne 0 || "${RC1}" -ne 0 ]]; then
  echo "[bridge-k8] FAIL workers" >&2
  exit 1
fi

echo "[bridge-k8] merge pairs"
"${VENV_PY}" -m phase6.sr6_bridge_k8_executor merge-pairs \
  --shard0 "${RUN_ROOT}/shard0" \
  --shard1 "${RUN_ROOT}/shard1" \
  --merged-dir "${RUN_ROOT}/merged" \
  --identity "${IDENTITY}" \
  --data-dir "${DATA_DIR}"

echo "[bridge-k8] post analysis (6+6 fail-closed)"
"${VENV_PY}" -m phase6.sr6_bridge_k8_analyze \
  --data-dir "${DATA_DIR}" \
  --merged-dir "${RUN_ROOT}/merged" \
  --identity "${IDENTITY}" \
  --evidence-dir "${RUN_ROOT}/evidence"

nvidia-smi --query-gpu=index,name,uuid,memory.total,memory.used,memory.free --format=csv \
  >"${RUN_ROOT}/gpu_inventory_after.csv" || true

echo "[bridge-k8] COMPLETE HARD_STOP bridge32_not_frozen c15_c20_not_started run=${RUN_NAME}"
if [[ -f "${RUN_ROOT}/evidence/post_analysis_summary.json" ]]; then
  cat "${RUN_ROOT}/evidence/post_analysis_summary.json"
fi
