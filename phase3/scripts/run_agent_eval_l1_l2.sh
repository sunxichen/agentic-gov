#!/usr/bin/env bash
set -Eeuo pipefail

# Server-side L1/L2 eval wrapper. Generates next actions with vLLM, then runs
# local CPU evaluators to produce l1_report.json and l2_report.json.

DATASET=""
MANIFEST=""
MODEL=""
LORA_PATH=""
OUT_DIR="phase3/eval_runs/agent_sft_$(date +%Y%m%d_%H%M%S)"
TOKENIZER=""
MAX_CASES=""
BATCH_SIZE=32

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dataset) DATASET="$2"; shift 2 ;;
    --manifest) MANIFEST="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --lora-path) LORA_PATH="$2"; shift 2 ;;
    --tokenizer) TOKENIZER="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --max-cases) MAX_CASES="$2"; shift 2 ;;
    --batch-size) BATCH_SIZE="$2"; shift 2 ;;
    -h|--help) sed -n '1,40p' "$0"; exit 0 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

[[ -n "$DATASET" ]] || { echo "--dataset required" >&2; exit 2; }
[[ -n "$MANIFEST" ]] || { echo "--manifest required" >&2; exit 2; }
[[ -n "$MODEL" ]] || { echo "--model required" >&2; exit 2; }
mkdir -p "$OUT_DIR"

PYTHON="${PYTHON:-python}"
GEN_ARGS=(--dataset "$DATASET" --manifest "$MANIFEST" --out-dir "$OUT_DIR" --model "$MODEL" --batch-size "$BATCH_SIZE")
[[ -z "$LORA_PATH" ]] || GEN_ARGS+=(--lora-path "$LORA_PATH")
[[ -z "$TOKENIZER" ]] || GEN_ARGS+=(--tokenizer "$TOKENIZER")
[[ -z "$MAX_CASES" ]] || GEN_ARGS+=(--max-cases "$MAX_CASES")

"$PYTHON" -m phase3.eval.generate_next_actions_vllm "${GEN_ARGS[@]}"
"$PYTHON" -m phase3.eval.l1_format_eval \
  --outputs "$OUT_DIR/generated.jsonl" \
  --manifest "$OUT_DIR/manifest.jsonl" \
  --out "$OUT_DIR/l1_report.json"
"$PYTHON" -m phase3.eval.l2_static_eval \
  --gold "$OUT_DIR/gold.jsonl" \
  --generated "$OUT_DIR/generated.jsonl" \
  --manifest "$OUT_DIR/manifest.jsonl" \
  --out "$OUT_DIR/l2_report.json"

echo "[ok] L1/L2 reports: $OUT_DIR"
