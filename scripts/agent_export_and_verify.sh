#!/usr/bin/env bash
# Phase 3/6 — LLaMA-Factory export + token-diff verification (closed loop).
#
# Produces a merged full model whose chat_template.jinja reproduces the SFT
# `template: qwen` rendering, then PROVES train/inference token-consistency with
# phase3/llamafactory/token_diff_train_vs_infer.py before you trust it.
#
# Usage on the CUDA/training server (llamafactory + transformers installed):
#   bash scripts/agent_export_and_verify.sh
#
# Optional overrides:
#   BASE_MODEL=...  ADAPTER=...  EXPORT_DIR=...  DATASET_DIR=...  NUM_ROWS=16 \
#     bash scripts/agent_export_and_verify.sh
#
# Exit codes:
#   0  export done AND token-diff IDENTICAL (safe to point inference at EXPORT_DIR)
#   3  export produced a model but token-diff is DIVERGENT (jinja not equivalent;
#      do NOT switch inference; see plan B printed at the end)
#   other  setup/export failure

set -euo pipefail

REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$REPO"

# Make project + src importable for the token-diff script.
export PYTHONPATH="$REPO/src:$REPO:${PYTHONPATH:-}"

PYTHON_BIN="${PYTHON_BIN:-python}"
EXPORT_YAML="${EXPORT_YAML:-$REPO/phase3/llamafactory/agent_export.qwen3_8b_lora.yaml}"
FIXED_JINJA="${FIXED_JINJA:-$REPO/phase3/llamafactory/chat_template.qwen_lf_equivalent.jinja}"

# Defaults match the AutoDL layout; override via env if your paths differ.
BASE_MODEL="${BASE_MODEL:-/root/autodl-tmp/models/modelscope/Qwen__Qwen3-8B}"
ADAPTER="${ADAPTER:-/root/autodl-tmp/checkpoints/agent_sft/qwen3_8b_lora_r128/checkpoint-720}"
EXPORT_DIR="${EXPORT_DIR:-/root/autodl-tmp/checkpoints/agent_sft/qwen3_8b_lora_r128/merged_lf}"
LF_TEMPLATE="${LF_TEMPLATE:-qwen}"

DATASET_DIR="${DATASET_DIR:-$REPO/phase3/datasets/stream1_v1.0/llamafactory}"
DATASET="${DATASET:-agent_sft_main}"
NUM_ROWS="${NUM_ROWS:-8}"

echo "=== [1/3] export config ==="
cat <<EOF
EXPORT_YAML=$EXPORT_YAML
FIXED_JINJA=$FIXED_JINJA
BASE_MODEL=$BASE_MODEL
ADAPTER=$ADAPTER
EXPORT_DIR=$EXPORT_DIR
LF_TEMPLATE=$LF_TEMPLATE
DATASET_DIR=$DATASET_DIR / $DATASET
EOF

if ! command -v llamafactory-cli >/dev/null 2>&1; then
  echo "ERROR: llamafactory-cli not found. Run this on the training server." >&2
  exit 2
fi

echo "=== [2/3] llamafactory-cli export ==="
llamafactory-cli export "$EXPORT_YAML" \
  "model_name_or_path=$BASE_MODEL" \
  "adapter_name_or_path=$ADAPTER" \
  "export_dir=$EXPORT_DIR" \
  "template=$LF_TEMPLATE"

if [[ ! -f "$EXPORT_DIR/config.json" ]]; then
  echo "ERROR: export did not produce $EXPORT_DIR/config.json" >&2
  exit 2
fi

echo "=== [2.5/3] normalize tokenizer config + qwen LF-equivalent jinja ==="
"$PYTHON_BIN" -m agentic_gov.runtime.tokenizer_config \
  "$EXPORT_DIR" \
  --fixed-chat-template "$FIXED_JINJA" \
  --backup

echo "=== [3/3] token-diff verification (train LF:$LF_TEMPLATE vs export jinja) ==="
set +e
"$PYTHON_BIN" phase3/llamafactory/token_diff_train_vs_infer.py \
  --mode lf-vs-jinja \
  --dataset-dir "$DATASET_DIR" \
  --dataset "$DATASET" \
  --lf-template "$LF_TEMPLATE" \
  --tokenizer "$EXPORT_DIR" \
  --jinja-enable-thinking unset \
  --num-rows "$NUM_ROWS"
DIFF_RC=$?
set -e

echo
if [[ "$DIFF_RC" == "0" ]]; then
  cat <<EOF
=== RESULT: IDENTICAL ✅ ===
Export jinja reproduces training token sequence.
Point inference at this merged dir:
  candidate (ART/vLLM merged): --merged-model $EXPORT_DIR
  baseline  (vLLM base+LoRA) : keep --model <base> --lora-path <ckpt>, set --tokenizer $EXPORT_DIR
EOF
  exit 0
fi

cat <<EOF
=== RESULT: DIVERGENT ❌ (rc=$DIFF_RC) ===
The export jinja does NOT reproduce the LF '$LF_TEMPLATE' training tokens.
This means the builtin '$LF_TEMPLATE' template has replace_jinja_template=False,
so export kept the base original jinja (issue #7785 pattern).

Plan B (manual jinja override): generate an equivalent jinja from the LF template
and write it into $EXPORT_DIR/chat_template.jinja (and tokenizer_config.json if it
inlines chat_template), then re-run this script's step [3/3] until IDENTICAL.
Do NOT switch inference to this dir while it is DIVERGENT.
EOF
exit 3
