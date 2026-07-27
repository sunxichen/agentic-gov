#!/usr/bin/env bash
# PLAN030-S1 hard_val dual-checkpoint K8 eval: 176 × 8 × 2 = 2816 episodes.
#
# ############################################################################
# #  需 owner 批准后方可执行 / REQUIRES OWNER APPROVAL BEFORE ANY GPU WORK  #
# ############################################################################
#
# Dual human gates (both required):
#   1) CLI:  --i-have-owner-approval
#   2) env:  PLAN030_S1_HARDVAL_OWNER_APPROVAL=1
# Without both → print instructions and exit 3 (no CUDA).
#
# Scope: SFT vs C15 hard_val_v1_prime held-out eval only.
# Not authorized: training, admission, C20/C30, mutation of hard_val_v1.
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
  PLAN030_S1_HARDVAL_OWNER_APPROVAL=1 \
    bash launch_hardval_eval.sh --i-have-owner-approval

Gates (both required):
  --i-have-owner-approval
  PLAN030_S1_HARDVAL_OWNER_APPROVAL=1

Optional env:
  REPO_ROOT, RUN_NAME, RUN_ROOT, DATA_DIR, PRIME_DIR, VENV_PY,
  SFT_AGENT_PATH, C15_AGENT_PATH, EPISODE_CONCURRENCY,
  PLAN030_S1_EXECUTOR_MODULE  (default: phase6.plan030_s1_hardval_eval_executor)
EOF
      exit 0
      ;;
  esac
done

if [[ "${OWNER_FLAG}" -ne 1 ]]; then
  echo "REFUSING: missing --i-have-owner-approval" >&2
  echo "需 owner 批准后方可执行。Packet is prepare-only until owner approves." >&2
  echo "See phase6/cuda-packets/PLAN030-S1-HARDVAL-SFT-VS-C15/task_packet.md" >&2
  exit 3
fi

if [[ "${PLAN030_S1_HARDVAL_OWNER_APPROVAL:-0}" != "1" ]]; then
  echo "REFUSING: set PLAN030_S1_HARDVAL_OWNER_APPROVAL=1 only after written owner approval." >&2
  echo "需 owner 批准后方可执行。" >&2
  exit 3
fi

REPO_ROOT="${REPO_ROOT:-/root/agentic-gov}"
cd "$REPO_ROOT"
export PYTHONPATH="${REPO_ROOT}/src:${REPO_ROOT}${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

RUN_NAME="${RUN_NAME:-plan030_s1_hardval_$(date -u +%m%d_%H%M%S)}"
RUN_ROOT="${RUN_ROOT:-/root/autodl-tmp/agentic-gov-runs/${RUN_NAME}}"
DATA_DIR="${DATA_DIR:-${REPO_ROOT}/phase6/data/plan030_s1_hardval_eval}"
PRIME_DIR="${PRIME_DIR:-${REPO_ROOT}/phase6/data/plan030_hard_val_v1_prime}"
VENV_PY="${VENV_PY:-${REPO_ROOT}/.venv/bin/python}"
SFT_AGENT_PATH="${SFT_AGENT_PATH:-/root/autodl-tmp/checkpoints/agent_sft/qwen3_4b_lora_r128/merged_4b_ckpt720}"
C15_AGENT_PATH="${C15_AGENT_PATH:-/root/autodl-tmp/checkpoints/agent_c15_merged/c0c15_0724_084538_ckpt0015_merged_bf16}"
EXECUTOR_MODULE="${PLAN030_S1_EXECUTOR_MODULE:-phase6.plan030_s1_hardval_eval_executor}"

mkdir -p "${RUN_ROOT}"/{logs,sft/{shard0,shard1,merged},c15/{shard0,shard1,merged},evidence}
echo "[plan030-s1] RUN_ROOT=${RUN_ROOT}"
echo "[plan030-s1] owner gates satisfied; proceeding to freeze/identity preflight"

if [[ ! -f "${DATA_DIR}/hardval_eval_execution_freeze.json" ]]; then
  echo "[plan030-s1] freeze missing at ${DATA_DIR}; writing CPU freeze first (no GPU)"
  "${VENV_PY}" -m phase6.plan030_s1_hardval_eval_freeze --write \
    --data-dir "${DATA_DIR}" \
    --prime-dir "${PRIME_DIR}" \
    --evidence-dir "${RUN_ROOT}/evidence/cpu_freeze"
fi

echo "[plan030-s1] CPU validate exclusion+schedule (no GPU)"
"${VENV_PY}" -m phase6.plan030_s1_hardval_eval_freeze --validate-rules

# Executor is intentionally out of T7 file boundary. Owner must provide a module
# that mirrors phase6.sr6_c15_rek8_executor (host-preflight / worker / merge-pairs)
# bound to the hardval freeze + dual checkpoint arms.
if ! "${VENV_PY}" -c "import importlib; importlib.import_module('${EXECUTOR_MODULE}')" 2>/dev/null; then
  echo "[plan030-s1] REFUSING GPU: executor module missing: ${EXECUTOR_MODULE}" >&2
  echo "[plan030-s1] Owner must wire an executor (reuse sr6_c15_rek8_executor patterns)" >&2
  echo "[plan030-s1] before this launcher may spawn workers. Freeze/preflight are ready." >&2
  echo "[plan030-s1] Intended shape after executor exists:" >&2
  echo "  arm=sft  dual GPU 704+704 on ${SFT_AGENT_PATH}" >&2
  echo "  arm=c15  dual GPU 704+704 on ${C15_AGENT_PATH}" >&2
  echo "  then: python -m phase6.plan030_s1_hardval_eval_report ..." >&2
  exit 5
fi

echo "[plan030-s1] host preflight via ${EXECUTOR_MODULE}"
"${VENV_PY}" -m "${EXECUTOR_MODULE}" host-preflight \
  --output-dir "${RUN_ROOT}" \
  --data-dir "${DATA_DIR}" \
  --sft-agent-path "${SFT_AGENT_PATH}" \
  --c15-agent-path "${C15_AGENT_PATH}"

IDENTITY="${RUN_ROOT}/execution_identity.json"
WORKER_ARGS=(
  --identity "${IDENTITY}"
  --data-dir "${DATA_DIR}"
  --episode-concurrency "${EPISODE_CONCURRENCY:-8}"
)

run_arm() {
  local arm="$1"
  local agent_path="$2"
  local arm_root="${RUN_ROOT}/${arm}"
  echo "[plan030-s1] launching arm=${arm} agent=${agent_path} dual workers 704+704"
  CUDA_VISIBLE_DEVICES=0 "${VENV_PY}" -m "${EXECUTOR_MODULE}" worker \
    --arm "${arm}" --agent-path "${agent_path}" \
    --output-dir "${arm_root}/shard0" --shard 0 "${WORKER_ARGS[@]}" \
    >"${RUN_ROOT}/logs/${arm}_shard0.log" 2>&1 &
  local pid0=$!
  echo "${pid0}" >"${RUN_ROOT}/logs/${arm}_shard0.pid"

  CUDA_VISIBLE_DEVICES=1 "${VENV_PY}" -m "${EXECUTOR_MODULE}" worker \
    --arm "${arm}" --agent-path "${agent_path}" \
    --output-dir "${arm_root}/shard1" --shard 1 "${WORKER_ARGS[@]}" \
    >"${RUN_ROOT}/logs/${arm}_shard1.log" 2>&1 &
  local pid1=$!
  echo "${pid1}" >"${RUN_ROOT}/logs/${arm}_shard1.pid"

  set +e
  wait "${pid0}"
  local rc0=$?
  wait "${pid1}"
  local rc1=$?
  set -e
  echo "[plan030-s1] arm=${arm} worker exit codes rc0=${rc0} rc1=${rc1}"
  if [[ "${rc0}" -ne 0 || "${rc1}" -ne 0 ]]; then
    echo "[plan030-s1] FAIL arm=${arm} workers" >&2
    exit 1
  fi

  "${VENV_PY}" -m "${EXECUTOR_MODULE}" merge-pairs \
    --arm "${arm}" \
    --shard0 "${arm_root}/shard0" \
    --shard1 "${arm_root}/shard1" \
    --merged-dir "${arm_root}/merged" \
    --identity "${IDENTITY}" \
    --data-dir "${DATA_DIR}"
}

# Sequential arms: never load both agent weights concurrently on the same GPUs
# unless owner has verified VRAM headroom for concurrent hosts.
run_arm "sft" "${SFT_AGENT_PATH}"
run_arm "c15" "${C15_AGENT_PATH}"

echo "[plan030-s1] CPU stratified report"
"${VENV_PY}" -m phase6.plan030_s1_hardval_eval_report \
  --sft-detail "${RUN_ROOT}/sft/merged/detail.jsonl" \
  --c15-detail "${RUN_ROOT}/c15/merged/detail.jsonl" \
  --output "${RUN_ROOT}/evidence/hardval_sft_vs_c15_report.json" \
  --k 8

nvidia-smi --query-gpu=index,name,uuid,memory.total,memory.used,memory.free --format=csv \
  >"${RUN_ROOT}/gpu_inventory_after.csv" || true

echo "[plan030-s1] COMPLETE training_not_started run=${RUN_NAME}"
cat "${RUN_ROOT}/evidence/hardval_sft_vs_c15_report.json"
