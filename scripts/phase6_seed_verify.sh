#!/usr/bin/env bash
# Phase 6 A4 route-0 verification launcher.
#
# Required env:
#   AGENT_BASE       Qwen3-8B base model path/name used by Phase 3 SFT
#   AGENT_SFT_LORA   real LoRA checkpoint-720 dir (adapter_config.json + adapter_model.safetensors)
#   MERGED_AGENT     merged full model dir produced by phase6.art.seed_checkpoint
#
# Optional env:
#   REPO             repo root; defaults to current working directory
#   STREAM1_DIR      defaults to $REPO/phase2/releases/phase2_v1.0-rc4/stream1
#   EVAL_MANIFEST    defaults to phase3 eval_holdout manifest
#   VERIFY_RUN_DIR   defaults to $REPO/phase6/runs/seed_verify
#   PER_TASK_TYPE    balanced sample count per task_type; defaults to 8 (~32 total)
#   CUDA_DEVICE      defaults to 0
#   RUN_VLLM_MERGED_PRECHECK=1 to also run normal-vLLM merged precheck
#   ART_ALLOW_OPTIONAL_IMPORT_SHIMS defaults to 1 for this seed verify only;
#     set 0 to require a fully installed ART/Megatron stack.
#   ART_SERVER_TIMEOUT defaults to 300 seconds for first-time vLLM startup.

set -euo pipefail

REPO="${REPO:-$(pwd)}"
STREAM1_DIR="${STREAM1_DIR:-$REPO/phase2/releases/phase2_v1.0-rc4/stream1}"
EVAL_MANIFEST="${EVAL_MANIFEST:-$REPO/phase3/datasets/stream1_v1.0/splits/eval_holdout/agent_sft_eval_holdout.manifest.jsonl}"
VERIFY_RUN_DIR="${VERIFY_RUN_DIR:-$REPO/phase6/runs/seed_verify}"
VERIFY_MANIFEST="${VERIFY_MANIFEST:-$VERIFY_RUN_DIR/manifest_n32_balanced.jsonl}"
PER_TASK_TYPE="${PER_TASK_TYPE:-8}"
CUDA_DEVICE="${CUDA_DEVICE:-0}"
MAX_TURNS="${MAX_TURNS:-15}"
MAX_TOKENS="${MAX_TOKENS:-1024}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
MAX_SEQ_LENGTH="${MAX_SEQ_LENGTH:-8192}"
VLLM_GPU_MEMORY_UTILIZATION="${VLLM_GPU_MEMORY_UTILIZATION:-0.90}"
ART_BACKEND_DIR="${ART_BACKEND_DIR:-/root/autodl-tmp/art_seed_verify}"
ART_MODEL_NAME="${ART_MODEL_NAME:-agent-grpo-seed-verify}"
ART_PROJECT="${ART_PROJECT:-agentic-gov-phase6-seed-verify}"
AGENT_TOKENIZER="${AGENT_TOKENIZER:-}"
RUN_VLLM_MERGED_PRECHECK="${RUN_VLLM_MERGED_PRECHECK:-0}"
ART_ALLOW_OPTIONAL_IMPORT_SHIMS="${ART_ALLOW_OPTIONAL_IMPORT_SHIMS:-1}"
ART_SERVER_TIMEOUT="${ART_SERVER_TIMEOUT:-300}"
PYTHON_BIN="${PYTHON_BIN:-python}"
export ART_SERVER_TIMEOUT

require_env() {
  local name="$1"
  if [[ -z "${!name:-}" ]]; then
    echo "ERROR: required env $name is empty" >&2
    exit 2
  fi
}

require_file() {
  local path="$1"
  if [[ ! -f "$path" ]]; then
    echo "ERROR: missing file: $path" >&2
    exit 2
  fi
}

require_dir() {
  local path="$1"
  if [[ ! -d "$path" ]]; then
    echo "ERROR: missing dir: $path" >&2
    exit 2
  fi
}

require_env AGENT_BASE
require_env AGENT_SFT_LORA
require_env MERGED_AGENT
require_dir "$REPO"
require_dir "$STREAM1_DIR"
require_file "$EVAL_MANIFEST"
require_file "$AGENT_SFT_LORA/adapter_config.json"
require_file "$AGENT_SFT_LORA/adapter_model.safetensors"
require_file "$MERGED_AGENT/config.json"

mkdir -p "$VERIFY_RUN_DIR"
cd "$REPO"

# The project uses a src/ layout.  The ART CUDA venv may not have the repo
# installed editable, so make both top-level phase*/ packages and src/agentic_gov
# importable for `python -m phase6...`.
export PYTHONPATH="$REPO/src:$REPO:${PYTHONPATH:-}"

cat <<EOF
=== Phase 6 A4 seed verification ===
REPO=$REPO
CUDA_DEVICE=$CUDA_DEVICE
AGENT_BASE=$AGENT_BASE
AGENT_SFT_LORA=$AGENT_SFT_LORA
MERGED_AGENT=$MERGED_AGENT
STREAM1_DIR=$STREAM1_DIR
EVAL_MANIFEST=$EVAL_MANIFEST
VERIFY_MANIFEST=$VERIFY_MANIFEST
VERIFY_RUN_DIR=$VERIFY_RUN_DIR
ART_BACKEND_DIR=$ART_BACKEND_DIR
ART_ALLOW_OPTIONAL_IMPORT_SHIMS=$ART_ALLOW_OPTIONAL_IMPORT_SHIMS
ART_SERVER_TIMEOUT=$ART_SERVER_TIMEOUT
PYTHON_BIN=$PYTHON_BIN
PYTHONPATH=$PYTHONPATH
EOF

"$PYTHON_BIN" -c "import sys; print('python_executable=' + sys.executable)"
echo "=== Normalize local tokenizer metadata ==="
"$PYTHON_BIN" -m agentic_gov.runtime.tokenizer_config \
  "$MERGED_AGENT" \
  ${AGENT_TOKENIZER:+"$AGENT_TOKENIZER"} \
  "$AGENT_BASE"
"$PYTHON_BIN" -m phase6.art.seed_verify_l3 make-balanced-manifest \
  --source-manifest "$EVAL_MANIFEST" \
  --output-manifest "$VERIFY_MANIFEST" \
  --per-task-type "$PER_TASK_TYPE"

BASELINE_DIR="$VERIFY_RUN_DIR/original_lora_l3_n${PER_TASK_TYPE}x4"
ART_DIR="$VERIFY_RUN_DIR/art_merged_l3_n${PER_TASK_TYPE}x4"
COMPARE_PATH="$VERIFY_RUN_DIR/compare_original_lora_vs_art_merged.json"

if [[ ! -f "$BASELINE_DIR/l3_report.json" ]]; then
  echo "=== [1/3] Running baseline: normal vLLM base+LoRA ==="
  CUDA_VISIBLE_DEVICES="$CUDA_DEVICE" "$PYTHON_BIN" -m phase6.art.seed_verify_l3 vllm-l3 \
    --stream1-dir "$STREAM1_DIR" \
    --manifest "$VERIFY_MANIFEST" \
    --out-dir "$BASELINE_DIR" \
    --model "$AGENT_BASE" \
    --lora-path "$AGENT_SFT_LORA" \
    ${AGENT_TOKENIZER:+--tokenizer "$AGENT_TOKENIZER"} \
    --max-turns "$MAX_TURNS" \
    --temperature 0.0 \
    --top-p 1.0 \
    --max-tokens "$MAX_TOKENS" \
    --max-model-len "$MAX_MODEL_LEN" \
    --gpu-memory-utilization "$VLLM_GPU_MEMORY_UTILIZATION" \
    --resume
else
  echo "=== [1/3] Baseline exists, skipping: $BASELINE_DIR/l3_report.json ==="
fi

if [[ "$RUN_VLLM_MERGED_PRECHECK" == "1" ]]; then
  PRECHECK_DIR="$VERIFY_RUN_DIR/normal_vllm_merged_l3_n${PER_TASK_TYPE}x4"
  if [[ ! -f "$PRECHECK_DIR/l3_report.json" ]]; then
    echo "=== Optional precheck: normal vLLM merged full model ==="
    CUDA_VISIBLE_DEVICES="$CUDA_DEVICE" "$PYTHON_BIN" -m phase6.art.seed_verify_l3 vllm-l3 \
      --stream1-dir "$STREAM1_DIR" \
      --manifest "$VERIFY_MANIFEST" \
      --out-dir "$PRECHECK_DIR" \
      --model "$MERGED_AGENT" \
      --max-turns "$MAX_TURNS" \
      --temperature 0.0 \
      --top-p 1.0 \
      --max-tokens "$MAX_TOKENS" \
      --max-model-len "$MAX_MODEL_LEN" \
      --gpu-memory-utilization "$VLLM_GPU_MEMORY_UTILIZATION" \
      --resume
  fi
fi

# ART state can cache previous experiments under the same model name/project.
# Keep the backend dir but use stable names; delete manually if you want a fresh ART registry.
echo "=== [2/3] Running candidate: ART vLLM merged base_model ==="
ART_ALLOW_OPTIONAL_IMPORT_SHIMS="$ART_ALLOW_OPTIONAL_IMPORT_SHIMS" \
CUDA_VISIBLE_DEVICES="$CUDA_DEVICE" "$PYTHON_BIN" -m phase6.art.seed_verify_l3 art-l3 \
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

echo "=== [3/3] Comparing baseline vs ART merged ==="
"$PYTHON_BIN" -m phase6.art.seed_verify_l3 compare \
  --baseline-dir "$BASELINE_DIR" \
  --candidate-dir "$ART_DIR" \
  --output-path "$COMPARE_PATH"

echo "=== Done ==="
echo "baseline:  $BASELINE_DIR/l3_report.json"
echo "candidate: $ART_DIR/l3_report.json"
echo "compare:   $COMPARE_PATH"
