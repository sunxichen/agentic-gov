#!/usr/bin/env bash
# C15 re-K8 curriculum routing: exact 158×8 = 1264 episodes, dual GPU.
# Stop after post-analysis; never start C30.
set -euo pipefail

# Owner hard stop 2026-07-24: do not start 1264 until ADR decides merge-vs-LoRA serving.
if [[ "${C15_REK8_ALLOW_GPU_ROLLOUT:-0}" != "1" ]]; then
  echo "REFUSING: C15 re-K8 GPU rollout is PAUSED pending ADR on adapter merge-into-base vs unmerged LoRA." >&2
  echo "Evidence: phase6/artifacts/sr6_c15_rek8_curriculum_freeze_evidence/PAUSE_BEFORE_GPU_ROLLOUT.md" >&2
  echo "To resume only after Owner ADR: export C15_REK8_ALLOW_GPU_ROLLOUT=1" >&2
  exit 3
fi

REPO_ROOT="${REPO_ROOT:-/root/agentic-gov}"
cd "$REPO_ROOT"
export PYTHONPATH="${REPO_ROOT}/src:${REPO_ROOT}${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

RUN_NAME="${RUN_NAME:-c15rek8_$(date -u +%m%d_%H%M%S)}"
RUN_ROOT="${RUN_ROOT:-/root/autodl-tmp/agentic-gov-runs/${RUN_NAME}}"
DATA_DIR="${DATA_DIR:-${REPO_ROOT}/phase6/data/sr6_c15_rek8_curriculum}"
ADAPTER_PATH="${ADAPTER_PATH:-}"
VENV_PY="${VENV_PY:-${REPO_ROOT}/.venv/bin/python}"

mkdir -p "${RUN_ROOT}"/{logs,shard0,shard1,merged,evidence}
echo "[c15-rek8] RUN_ROOT=${RUN_ROOT}"

if [[ ! -f "${DATA_DIR}/c15_rek8_execution_freeze.json" ]]; then
  echo "[c15-rek8] freeze missing at ${DATA_DIR}; writing CPU freeze first"
  "${VENV_PY}" -m phase6.sr6_c15_rek8_freeze --write \
    --data-dir "${DATA_DIR}" \
    --evidence-dir "${RUN_ROOT}/evidence/cpu_freeze"
fi

echo "[c15-rek8] host preflight (merged full agent; no enable_lora)"
PRE_ARGS=(--output-dir "${RUN_ROOT}" --data-dir "${DATA_DIR}")
"${VENV_PY}" -m phase6.sr6_c15_rek8_executor host-preflight "${PRE_ARGS[@]}"

IDENTITY="${RUN_ROOT}/execution_identity.json"
WORKER_ARGS=(--identity "${IDENTITY}" --data-dir "${DATA_DIR}" --episode-concurrency "${EPISODE_CONCURRENCY:-8}")

echo "[c15-rek8] launching dual workers (no total wallclock cap)"
CUDA_VISIBLE_DEVICES=0 "${VENV_PY}" -m phase6.sr6_c15_rek8_executor worker \
  --output-dir "${RUN_ROOT}/shard0" --shard 0 "${WORKER_ARGS[@]}" \
  >"${RUN_ROOT}/logs/shard0.log" 2>&1 &
PID0=$!
echo "${PID0}" >"${RUN_ROOT}/logs/shard0.pid"

CUDA_VISIBLE_DEVICES=1 "${VENV_PY}" -m phase6.sr6_c15_rek8_executor worker \
  --output-dir "${RUN_ROOT}/shard1" --shard 1 "${WORKER_ARGS[@]}" \
  >"${RUN_ROOT}/logs/shard1.log" 2>&1 &
PID1=$!
echo "${PID1}" >"${RUN_ROOT}/logs/shard1.pid"

echo "[c15-rek8] pids shard0=${PID0} shard1=${PID1}"
set +e
wait "${PID0}"
RC0=$?
wait "${PID1}"
RC1=$?
set -e
echo "[c15-rek8] worker exit codes rc0=${RC0} rc1=${RC1}"
if [[ "${RC0}" -ne 0 || "${RC1}" -ne 0 ]]; then
  echo "[c15-rek8] FAIL workers" >&2
  exit 1
fi

echo "[c15-rek8] merge pairs"
"${VENV_PY}" -m phase6.sr6_c15_rek8_executor merge-pairs \
  --shard0 "${RUN_ROOT}/shard0" \
  --shard1 "${RUN_ROOT}/shard1" \
  --merged-dir "${RUN_ROOT}/merged" \
  --identity "${IDENTITY}" \
  --data-dir "${DATA_DIR}"

# Copy rejects into merged parent layout for analyzer
cp -f "${RUN_ROOT}/shard0/rejected_episodes.jsonl" "${RUN_ROOT}/shard0_rejected_episodes.jsonl" 2>/dev/null || true
cp -f "${RUN_ROOT}/shard1/rejected_episodes.jsonl" "${RUN_ROOT}/shard1_rejected_episodes.jsonl" 2>/dev/null || true

echo "[c15-rek8] post analysis"
"${VENV_PY}" -m phase6.sr6_c15_rek8_analyze \
  --data-dir "${DATA_DIR}" \
  --merged-dir "${RUN_ROOT}/merged" \
  --identity "${IDENTITY}" \
  --evidence-dir "${RUN_ROOT}/evidence"

# GPU inventory after
nvidia-smi --query-gpu=index,name,uuid,memory.total,memory.used,memory.free --format=csv \
  >"${RUN_ROOT}/gpu_inventory_after.csv" || true

# Best-effort GPU cleanup (kill leftover children only if idle expected)
nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | while read -r pid; do
  [[ -z "${pid}" ]] && continue
  # Do not kill unrelated jobs; only note.
  echo "[c15-rek8] post compute app pid=${pid}"
done

echo "[c15-rek8] COMPLETE C30_NOT_STARTED run=${RUN_NAME}"
cat "${RUN_ROOT}/evidence/post_analysis_summary.json"
