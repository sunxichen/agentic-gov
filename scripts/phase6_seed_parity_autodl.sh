#!/usr/bin/env bash
# One-command AutoDL/CUDA launcher for Phase 6 A4 seed-parity diagnostics.
#
# Default usage on CUDA server:
#   bash scripts/phase6_seed_parity_autodl.sh
#
# It backgrounds itself with nohup, writes logs under $VERIFY_RUN_DIR/logs, and
# is resumable: re-running the same command skips completed step outputs.
#
# Optional foreground/debug usage:
#   bash scripts/phase6_seed_parity_autodl.sh --foreground
#
# Optional overrides if server paths differ:
#   VERIFY_RUN_DIR=/root/agentic-gov/phase6/runs/seed_parity_debug CUDA_DEVICE=1 \
#     bash scripts/phase6_seed_parity_autodl.sh

set -euo pipefail

FOREGROUND=0
if [[ "${1:-}" == "--foreground" ]]; then
  FOREGROUND=1
  shift
fi

REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$REPO"

# Stable default run dir so interrupt -> rerun resumes without remembering a tag.
export VERIFY_RUN_DIR="${VERIFY_RUN_DIR:-$REPO/phase6/runs/seed_parity_debug}"
mkdir -p "$VERIFY_RUN_DIR/logs"

if [[ "${PHASE6_SEED_PARITY_INNER:-0}" != "1" && "$FOREGROUND" != "1" ]]; then
  LOG="$VERIFY_RUN_DIR/logs/driver.nohup.log"
  export PHASE6_SEED_PARITY_INNER=1
  nohup bash "$0" --foreground "$@" >"$LOG" 2>&1 &
  PID=$!
  echo "Started Phase 6 seed-parity diagnostics in background."
  echo "PID: $PID"
  echo "RUN_DIR: $VERIFY_RUN_DIR"
  echo "LOG: $LOG"
  echo "Tail: tail -f '$LOG'"
  exit 0
fi

CONDA_ENV="${CONDA_ENV:-/root/autodl-tmp/conda_envs/agentic-gov-art}"
if [[ -d "$CONDA_ENV" ]]; then
  if [[ -f /root/miniconda3/etc/profile.d/conda.sh ]]; then
    # shellcheck disable=SC1091
    source /root/miniconda3/etc/profile.d/conda.sh
    conda activate "$CONDA_ENV"
  elif [[ -f /root/anaconda3/etc/profile.d/conda.sh ]]; then
    # shellcheck disable=SC1091
    source /root/anaconda3/etc/profile.d/conda.sh
    conda activate "$CONDA_ENV"
  else
    export PATH="$CONDA_ENV/bin:$PATH"
  fi
fi

export PYTHON_BIN="${PYTHON_BIN:-$CONDA_ENV/bin/python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
  export PYTHON_BIN="$(command -v python)"
fi

export PYTHONPATH="$REPO/src:$REPO:${PYTHONPATH:-}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"
export HF_HUB_DISABLE_TELEMETRY="${HF_HUB_DISABLE_TELEMETRY:-1}"
# ART/vLLM workers inherit PYTHONPATH and import repo-local sitecustomize.py.
# Disable PEFT's optional torchao dispatcher in this env: torchao 0.15.0 is
# installed, but PEFT requires >0.16.0 and raises before falling back.
export AGENTIC_GOV_DISABLE_PEFT_TORCHAO="${AGENTIC_GOV_DISABLE_PEFT_TORCHAO:-1}"

export AGENT_BASE="${AGENT_BASE:-/root/autodl-tmp/models/modelscope/Qwen__Qwen3-8B}"
export AGENT_SFT_LORA="${AGENT_SFT_LORA:-/root/autodl-tmp/checkpoints/agent_sft/qwen3_8b_lora_r128/checkpoint-720}"
# A4 route-0 accepted seed (docs/experiment-notes/014): produced by PEFT
# merge inside the target agentic-gov-art env, then patched with the LF-equivalent
# qwen jinja.  Do not default back to the historical merged_lf artifact.
export MERGED_AGENT="${MERGED_AGENT:-/root/autodl-tmp/checkpoints/agent_sft/qwen3_8b_lora_r128/merged_artenv_peft_20260614_180212}"
export AGENT_TOKENIZER="${AGENT_TOKENIZER:-$MERGED_AGENT}"
export BASE_TOKENIZER="${BASE_TOKENIZER:-$AGENT_BASE}"
export MERGED_TOKENIZER="${MERGED_TOKENIZER:-$MERGED_AGENT}"

export STREAM1_DIR="${STREAM1_DIR:-$REPO/phase2/releases/phase2_v1.0-rc4/stream1}"
export EVAL_MANIFEST="${EVAL_MANIFEST:-$REPO/phase3/datasets/stream1_v1.0/splits/eval_holdout/agent_sft_eval_holdout.manifest.jsonl}"
export VERIFY_MANIFEST="${VERIFY_MANIFEST:-$VERIFY_RUN_DIR/manifest_n32_balanced.jsonl}"

export CUDA_DEVICE="${CUDA_DEVICE:-0}"
export PER_TASK_TYPE="${PER_TASK_TYPE:-8}"
export MAX_TURNS="${MAX_TURNS:-15}"
export MAX_TOKENS="${MAX_TOKENS:-1024}"
export MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
export MAX_SEQ_LENGTH="${MAX_SEQ_LENGTH:-8192}"
export VLLM_GPU_MEMORY_UTILIZATION="${VLLM_GPU_MEMORY_UTILIZATION:-0.90}"

# For this diagnostic run we intentionally include the normal-vLLM merged leg.
export RUN_VLLM_MERGED_PRECHECK=1
export ART_BACKEND_DIR="${ART_BACKEND_DIR:-/tmp/art_seed_parity_debug}"
export ART_MODEL_NAME="${ART_MODEL_NAME:-agent-grpo-seed-parity-debug}"
export ART_PROJECT="${ART_PROJECT:-agentic-gov-phase6-seed-parity-debug}"
export ART_ALLOW_OPTIONAL_IMPORT_SHIMS="${ART_ALLOW_OPTIONAL_IMPORT_SHIMS:-1}"
export ART_SERVER_TIMEOUT="${ART_SERVER_TIMEOUT:-300}"
export RUN_HF_LOGIT_PARITY="${RUN_HF_LOGIT_PARITY:-1}"

BASELINE_DIR="$VERIFY_RUN_DIR/original_lora_l3_n${PER_TASK_TYPE}x4"
NORMAL_MERGED_DIR="$VERIFY_RUN_DIR/normal_vllm_merged_l3_n${PER_TASK_TYPE}x4"
ART_DIR="$VERIFY_RUN_DIR/art_merged_l3_n${PER_TASK_TYPE}x4"
PROMPT_DIFF_PATH="$VERIFY_RUN_DIR/prompt_token_diff.json"
HF_LOGITS_PATH="$VERIFY_RUN_DIR/hf_logits_parity.json"
COMPARE_ORIG_NORMAL="$VERIFY_RUN_DIR/compare_original_lora_vs_normal_merged.json"
COMPARE_NORMAL_ART="$VERIFY_RUN_DIR/compare_normal_merged_vs_art_merged.json"
COMPARE_ORIG_ART="$VERIFY_RUN_DIR/compare_original_lora_vs_art_merged.json"

# Representative tasks: one usually stable/simple, two from the observed ART regressions.
PROMPT_TASK_ARGS=(
  --task-id stage_b_main_DC-01_00118
  --task-id stage_d_p3_main_main_DC-05_000424
  --task-id stage_d_p3_main_main_DC-21_000560
)
HF_TASK_ARGS=(
  --task-id stage_b_main_DC-01_00118
  --task-id stage_d_p3_main_main_DC-05_000424
)

log_step() {
  echo
  echo "================================================================================"
  echo "[$(date '+%F %T')] $*"
  echo "================================================================================"
}

run_if_missing() {
  local sentinel="$1"
  shift
  if [[ -f "$sentinel" ]]; then
    log_step "SKIP existing: $sentinel"
    return 0
  fi
  log_step "RUN -> $sentinel"
  "$@"
  if [[ ! -f "$sentinel" ]]; then
    echo "ERROR: command completed but sentinel missing: $sentinel" >&2
    exit 1
  fi
}

cleanup_gpu_leftovers() {
  # vLLM/ART spawn worker processes that can survive a hard-exited eval CLI on
  # some server images.  The next ART shared-mode startup must load an Unsloth
  # trainer before it can offload it; stale vLLM workers can leave too little
  # free VRAM and trigger bitsandbytes "modules dispatched on CPU/disk" errors.
  log_step "GPU/process cleanup before next GPU stage"
  nvidia-smi || true
  pkill -9 -f 'vllm' || true
  pkill -9 -f 'model-service' || true
  pkill -9 -f 'tinker-service' || true
  pkill -9 -f 'multiproc_worker_utils' || true
  # Kill interrupted child evals from previous runs, but not this bash driver.
  pkill -9 -f 'python.*phase6\.art\.seed_verify_l3' || true
  pkill -9 -f 'python.*phase6\.art\.seed_parity_debug' || true
  sleep 5
  nvidia-smi || true
}

cat >"$VERIFY_RUN_DIR/config.env" <<EOF
REPO=$REPO
PYTHON_BIN=$PYTHON_BIN
VERIFY_RUN_DIR=$VERIFY_RUN_DIR
AGENT_BASE=$AGENT_BASE
AGENT_SFT_LORA=$AGENT_SFT_LORA
MERGED_AGENT=$MERGED_AGENT
AGENT_TOKENIZER=$AGENT_TOKENIZER
BASE_TOKENIZER=$BASE_TOKENIZER
MERGED_TOKENIZER=$MERGED_TOKENIZER
STREAM1_DIR=$STREAM1_DIR
EVAL_MANIFEST=$EVAL_MANIFEST
VERIFY_MANIFEST=$VERIFY_MANIFEST
CUDA_DEVICE=$CUDA_DEVICE
PER_TASK_TYPE=$PER_TASK_TYPE
ART_BACKEND_DIR=$ART_BACKEND_DIR
ART_MODEL_NAME=$ART_MODEL_NAME
ART_PROJECT=$ART_PROJECT
RUN_HF_LOGIT_PARITY=$RUN_HF_LOGIT_PARITY
AGENTIC_GOV_DISABLE_PEFT_TORCHAO=$AGENTIC_GOV_DISABLE_PEFT_TORCHAO
EOF

log_step "Environment sanity"
cat "$VERIFY_RUN_DIR/config.env"
"$PYTHON_BIN" -c "import sys; print('python_executable=' + sys.executable); import transformers; print('transformers ok'); import agentic_gov; import phase6.art.seed_verify_l3; import phase6.art.seed_parity_debug; print('project imports ok')"

log_step "Normalize local tokenizer metadata"
"$PYTHON_BIN" -m agentic_gov.runtime.tokenizer_config \
  "$AGENT_TOKENIZER" \
  "$MERGED_TOKENIZER" \
  "$MERGED_AGENT" \
  "$BASE_TOKENIZER"

run_if_missing "$VERIFY_MANIFEST" \
  "$PYTHON_BIN" -m phase6.art.seed_verify_l3 make-balanced-manifest \
    --source-manifest "$EVAL_MANIFEST" \
    --output-manifest "$VERIFY_MANIFEST" \
    --per-task-type "$PER_TASK_TYPE"

run_if_missing "$PROMPT_DIFF_PATH" \
  "$PYTHON_BIN" -m phase6.art.seed_parity_debug prompt-diff \
    --stream1-dir "$STREAM1_DIR" \
    --manifest "$VERIFY_MANIFEST" \
    --output-path "$PROMPT_DIFF_PATH" \
    --base-tokenizer "$BASE_TOKENIZER" \
    --agent-tokenizer "$AGENT_TOKENIZER" \
    --merged-tokenizer "$MERGED_TOKENIZER" \
    "${PROMPT_TASK_ARGS[@]}" \
    --max-prefixes-per-task 4

if [[ "$RUN_HF_LOGIT_PARITY" == "1" ]]; then
  run_if_missing "$HF_LOGITS_PATH" \
    env CUDA_VISIBLE_DEVICES="$CUDA_DEVICE" "$PYTHON_BIN" -m phase6.art.seed_parity_debug hf-logits \
      --stream1-dir "$STREAM1_DIR" \
      --output-path "$HF_LOGITS_PATH" \
      --base-model "$AGENT_BASE" \
      --lora-path "$AGENT_SFT_LORA" \
      --merged-model "$MERGED_AGENT" \
      --tokenizer "$AGENT_TOKENIZER" \
      "${HF_TASK_ARGS[@]}" \
      --dtype bfloat16 \
      --top-k 10
else
  log_step "SKIP HF logits parity because RUN_HF_LOGIT_PARITY=$RUN_HF_LOGIT_PARITY"
fi

run_if_missing "$BASELINE_DIR/l3_report.json" \
  env CUDA_VISIBLE_DEVICES="$CUDA_DEVICE" "$PYTHON_BIN" -m phase6.art.seed_verify_l3 vllm-l3 \
    --stream1-dir "$STREAM1_DIR" \
    --manifest "$VERIFY_MANIFEST" \
    --out-dir "$BASELINE_DIR" \
    --model "$AGENT_BASE" \
    --lora-path "$AGENT_SFT_LORA" \
    --tokenizer "$AGENT_TOKENIZER" \
    --max-turns "$MAX_TURNS" \
    --temperature 0.0 \
    --top-p 1.0 \
    --max-tokens "$MAX_TOKENS" \
    --max-model-len "$MAX_MODEL_LEN" \
    --gpu-memory-utilization "$VLLM_GPU_MEMORY_UTILIZATION" \
    --resume

run_if_missing "$NORMAL_MERGED_DIR/l3_report.json" \
  env CUDA_VISIBLE_DEVICES="$CUDA_DEVICE" "$PYTHON_BIN" -m phase6.art.seed_verify_l3 vllm-l3 \
    --stream1-dir "$STREAM1_DIR" \
    --manifest "$VERIFY_MANIFEST" \
    --out-dir "$NORMAL_MERGED_DIR" \
    --model "$MERGED_AGENT" \
    --tokenizer "$MERGED_AGENT" \
    --max-turns "$MAX_TURNS" \
    --temperature 0.0 \
    --top-p 1.0 \
    --max-tokens "$MAX_TOKENS" \
    --max-model-len "$MAX_MODEL_LEN" \
    --gpu-memory-utilization "$VLLM_GPU_MEMORY_UTILIZATION" \
    --resume

run_if_missing "$COMPARE_ORIG_NORMAL" \
  "$PYTHON_BIN" -m phase6.art.seed_verify_l3 compare \
    --baseline-dir "$BASELINE_DIR" \
    --candidate-dir "$NORMAL_MERGED_DIR" \
    --output-path "$COMPARE_ORIG_NORMAL"

cleanup_gpu_leftovers

run_if_missing "$ART_DIR/l3_report.json" \
  env ART_ALLOW_OPTIONAL_IMPORT_SHIMS="$ART_ALLOW_OPTIONAL_IMPORT_SHIMS" CUDA_VISIBLE_DEVICES="$CUDA_DEVICE" "$PYTHON_BIN" -m phase6.art.seed_verify_l3 art-l3 \
    --stream1-dir "$STREAM1_DIR" \
    --manifest "$VERIFY_MANIFEST" \
    --out-dir "$ART_DIR" \
    --merged-model "$MERGED_AGENT" \
    --art-backend-dir "$ART_BACKEND_DIR" \
    --art-model-name "$ART_MODEL_NAME" \
    --art-project "$ART_PROJECT" \
    --max-turns "$MAX_TURNS" \
    --temperature 0.0 \
    --top-p 1.0 \
    --max-tokens "$MAX_TOKENS" \
    --max-seq-length "$MAX_SEQ_LENGTH" \
    --resume

run_if_missing "$COMPARE_NORMAL_ART" \
  "$PYTHON_BIN" -m phase6.art.seed_verify_l3 compare \
    --baseline-dir "$NORMAL_MERGED_DIR" \
    --candidate-dir "$ART_DIR" \
    --output-path "$COMPARE_NORMAL_ART"

run_if_missing "$COMPARE_ORIG_ART" \
  "$PYTHON_BIN" -m phase6.art.seed_verify_l3 compare \
    --baseline-dir "$BASELINE_DIR" \
    --candidate-dir "$ART_DIR" \
    --output-path "$COMPARE_ORIG_ART"

log_step "DONE"
cat <<EOF
RUN_DIR: $VERIFY_RUN_DIR
Prompt token diff: $PROMPT_DIFF_PATH
HF logits parity:  $HF_LOGITS_PATH
Baseline report:   $BASELINE_DIR/l3_report.json
Normal merged:     $NORMAL_MERGED_DIR/l3_report.json
ART merged:        $ART_DIR/l3_report.json
Compare A vs B:    $COMPARE_ORIG_NORMAL
Compare B vs C:    $COMPARE_NORMAL_ART
Compare A vs C:    $COMPARE_ORIG_ART
EOF
