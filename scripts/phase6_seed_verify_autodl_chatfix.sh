#!/usr/bin/env bash
# One-command AutoDL launcher for Phase 6 A4 seed verification after chat-template fix.
#
# Usage on CUDA server:
#   bash scripts/phase6_seed_verify_autodl_chatfix.sh
#
# Optional overrides, if paths differ:
#   CONDA_ENV=/path/to/env CUDA_DEVICE=1 PER_TASK_TYPE=16 bash scripts/phase6_seed_verify_autodl_chatfix.sh

set -euo pipefail

REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$REPO"

CONDA_ENV="${CONDA_ENV:-/root/autodl-tmp/conda_envs/agentic-gov-art}"
if [[ -d "$CONDA_ENV" ]]; then
  # Make nohup/non-interactive shells use the intended CUDA env.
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

# Seed verification should use local model paths only.  If ART/Unsloth attempts
# to hit HuggingFace, fail fast instead of downloading into a small data disk.
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"
export HF_HUB_DISABLE_TELEMETRY="${HF_HUB_DISABLE_TELEMETRY:-1}"
# See docs/experiment-notes/014: current ART env has torchao 0.15.0 but PEFT
# requires >0.16.0 for its optional torchao LoRA dispatcher.  Disable that
# optional path via repo-local sitecustomize.py without mutating the venv.
export AGENTIC_GOV_DISABLE_PEFT_TORCHAO="${AGENTIC_GOV_DISABLE_PEFT_TORCHAO:-1}"

RUN_TAG="${RUN_TAG:-seed_verify_chatfix_$(date +%Y%m%d_%H%M%S)}"
export VERIFY_RUN_DIR="${VERIFY_RUN_DIR:-$REPO/phase6/runs/$RUN_TAG}"

export AGENT_BASE="${AGENT_BASE:-/root/autodl-tmp/models/modelscope/Qwen__Qwen3-8B}"
export AGENT_SFT_LORA="${AGENT_SFT_LORA:-/root/autodl-tmp/checkpoints/agent_sft/qwen3_8b_lora_r128/checkpoint-720}"
# A4 route-0 accepted seed (docs/experiment-notes/014): produced by PEFT
# merge inside the target agentic-gov-art env, then patched with the LF-equivalent
# qwen jinja.  The historical merged_lf directory fixed jinja but failed seed
# parity in this runtime, so do not use it as the default seed.
export MERGED_AGENT="${MERGED_AGENT:-/root/autodl-tmp/checkpoints/agent_sft/qwen3_8b_lora_r128/merged_artenv_peft_20260614_180212}"
# Baseline (vLLM base+LoRA) must render with the SAME fixed jinja as the merged
# candidate, otherwise the two paths diverge on rendering again.
export AGENT_TOKENIZER="${AGENT_TOKENIZER:-$MERGED_AGENT}"

export STREAM1_DIR="${STREAM1_DIR:-$REPO/phase2/releases/phase2_v1.0-rc4/stream1}"
export EVAL_MANIFEST="${EVAL_MANIFEST:-$REPO/phase3/datasets/stream1_v1.0/splits/eval_holdout/agent_sft_eval_holdout.manifest.jsonl}"

export CUDA_DEVICE="${CUDA_DEVICE:-0}"
export PER_TASK_TYPE="${PER_TASK_TYPE:-8}"
export MAX_TURNS="${MAX_TURNS:-15}"
export MAX_TOKENS="${MAX_TOKENS:-1024}"
export MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
export MAX_SEQ_LENGTH="${MAX_SEQ_LENGTH:-8192}"
export VLLM_GPU_MEMORY_UTILIZATION="${VLLM_GPU_MEMORY_UTILIZATION:-0.90}"

# Keep disk usage low by default.
export RUN_VLLM_MERGED_PRECHECK="${RUN_VLLM_MERGED_PRECHECK:-0}"
export ART_BACKEND_DIR="${ART_BACKEND_DIR:-/tmp/art_seed_verify_chatfix}"
export ART_MODEL_NAME="${ART_MODEL_NAME:-agent-grpo-seed-verify-chatfix}"
export ART_PROJECT="${ART_PROJECT:-agentic-gov-phase6-seed-verify-chatfix}"
export ART_ALLOW_OPTIONAL_IMPORT_SHIMS="${ART_ALLOW_OPTIONAL_IMPORT_SHIMS:-1}"
export ART_SERVER_TIMEOUT="${ART_SERVER_TIMEOUT:-300}"

cat <<EOF
=== AutoDL Phase 6 seed verify chatfix launcher ===
REPO=$REPO
PYTHON_BIN=$PYTHON_BIN
VERIFY_RUN_DIR=$VERIFY_RUN_DIR
MERGED_AGENT=$MERGED_AGENT
AGENT_TOKENIZER=$AGENT_TOKENIZER
ART_BACKEND_DIR=$ART_BACKEND_DIR
CUDA_DEVICE=$CUDA_DEVICE
HF_HUB_OFFLINE=$HF_HUB_OFFLINE
TRANSFORMERS_OFFLINE=$TRANSFORMERS_OFFLINE
EOF

"$PYTHON_BIN" -c "import sys; print('python_executable=' + sys.executable); import vllm, transformers; print('vllm/transformers ok'); import agentic_gov; import phase6.art.seed_verify_l3; print('project imports ok')"

bash "$REPO/scripts/phase6_seed_verify.sh"

cat <<EOF
=== AutoDL launcher done ===
RUN_TAG=$RUN_TAG
VERIFY_RUN_DIR=$VERIFY_RUN_DIR
ART_BACKEND_DIR=$ART_BACKEND_DIR
EOF
