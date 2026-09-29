#!/usr/bin/env bash
# P5-T2 difficulty-calibration K8 probe: exact 144x8 = 1152 episodes, dual GPU.
# Single arm: pre-RL SFT ckpt720. Owner receipt bound; host-bound to autodl_digitalcnzz.
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-/root/autodl-tmp/agentic-gov-p5-source}"
cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}/src:${REPO_ROOT}${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

VENV_PY="${VENV_PY:-/root/autodl-tmp/src/OpenPipe-ART-main/vllm_runtime/.venv/bin/python}"
# vLLM's torch.compile path shells out to ninja; it lives in the venv bin.
export PATH="$(dirname "${VENV_PY}"):${PATH}"
FREEZE_DIR="${FREEZE_DIR:-${REPO_ROOT}/phase6/artifacts/plan030_p5_t2_probe_freeze_evidence}"
RECEIPT="${RECEIPT:-${REPO_ROOT}/phase6/artifacts/plan030_p5_t2_probe_evidence/owner_probe_gpu_authorization_receipt.json}"
RUN_NAME="${RUN_NAME:-p5t2probe_$(date -u +%m%d_%H%M%S)}"
RUN_ROOT="${RUN_ROOT:-/root/autodl-tmp/agentic-gov-runs/${RUN_NAME}}"

mkdir -p "${RUN_ROOT}"/{logs,shard0,shard1,merged,evidence}
echo "[p5-t2] RUN_ROOT=${RUN_ROOT}"
echo "[p5-t2] freeze: ${FREEZE_DIR}/p5_t2_execution_freeze.json"
echo "[p5-t2] receipt: ${RECEIPT}"

echo "[p5-t2] host preflight (T2 gates: schedule=1152, ckpt720 identity, packet sha, receipt binding, host)"
"${VENV_PY}" -m phase6.plan030_p5_t2_executor host-preflight \
  --output-dir "${RUN_ROOT}" \
  --data-dir "${FREEZE_DIR}" \
  --receipt "${RECEIPT}"

IDENTITY="${RUN_ROOT}/execution_identity.json"
WORKER_ARGS=(--identity "${IDENTITY}" --data-dir "${FREEZE_DIR}" --manifest "${REPO_ROOT}/phase6/data/plan030_p5_t3a_pilot_live_v1/tasks.jsonl" \
  --episode-concurrency "${EPISODE_CONCURRENCY:-8}")

echo "[p5-t2] launching dual workers (no total wallclock cap; owner-monitored)"
CUDA_VISIBLE_DEVICES=0 "${VENV_PY}" -m phase6.plan030_p5_t2_executor worker \
  --output-dir "${RUN_ROOT}/shard0" --shard 0 "${WORKER_ARGS[@]}" \
  >"${RUN_ROOT}/logs/shard0.log" 2>&1 &
PID0=$!
echo "${PID0}" >"${RUN_ROOT}/logs/shard0.pid"

CUDA_VISIBLE_DEVICES=1 "${VENV_PY}" -m phase6.plan030_p5_t2_executor worker \
  --output-dir "${RUN_ROOT}/shard1" --shard 1 "${WORKER_ARGS[@]}" \
  >"${RUN_ROOT}/logs/shard1.log" 2>&1 &
PID1=$!
echo "${PID1}" >"${RUN_ROOT}/logs/shard1.pid"

echo "[p5-t2] pids shard0=${PID0} shard1=${PID1}"
set +e
wait "${PID0}"
RC0=$?
wait "${PID1}"
RC1=$?
set -e
echo "[p5-t2] worker exit codes rc0=${RC0} rc1=${RC1}"
if [[ "${RC0}" -ne 0 || "${RC1}" -ne 0 ]]; then
  echo "[p5-t2] FAIL workers (see logs)" >&2
  exit 1
fi

echo "[p5-t2] merge pairs"
"${VENV_PY}" -m phase6.plan030_p5_t2_executor merge-pairs \
  --shard0 "${RUN_ROOT}/shard0" \
  --shard1 "${RUN_ROOT}/shard1" \
  --merged-dir "${RUN_ROOT}/merged" \
  --identity "${IDENTITY}" \
  --data-dir "${FREEZE_DIR}"

echo "[p5-t2] analyze (classification report -> headroom/precision inputs)"
"${VENV_PY}" -m phase6.plan030_p5_t2_analyze \
  --episodes "${RUN_ROOT}/merged/episode_results.jsonl" \
  --data-dir "${FREEZE_DIR}" \
  --out-dir "${RUN_ROOT}/evidence"

nvidia-smi --query-gpu=index,name,uuid,memory.total,memory.used,memory.free --format=csv \
  >"${RUN_ROOT}/gpu_inventory_after.csv" || true

echo "[p5-t2] COMPLETE run=${RUN_NAME}"
cat "${RUN_ROOT}/evidence/summary.json"
