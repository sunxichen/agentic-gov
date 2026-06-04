#!/usr/bin/env bash
set -Eeuo pipefail

# Server-side Phase 3 L3 scripted replay wrapper.

STREAM1_DIR="phase2/releases/phase2_v1.0-rc4/stream1"
declare -a TRAJECTORY_DIRS=()
MANIFEST=""
MODEL=""
LORA_PATH=""
TOKENIZER=""
OUT_DIR="phase3/eval_runs/l3_$(date +%Y%m%d_%H%M%S)"
MAX_SAMPLES=""
MAX_TURNS=15

while [[ $# -gt 0 ]]; do
  case "$1" in
    --stream1-dir) STREAM1_DIR="$2"; shift 2 ;;
    --trajectory-dir) TRAJECTORY_DIRS+=("$2"); shift 2 ;;
    --manifest) MANIFEST="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --lora-path) LORA_PATH="$2"; shift 2 ;;
    --tokenizer) TOKENIZER="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --max-samples) MAX_SAMPLES="$2"; shift 2 ;;
    --max-turns) MAX_TURNS="$2"; shift 2 ;;
    -h|--help) sed -n '1,35p' "$0"; exit 0 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

[[ -n "$MANIFEST" ]] || { echo "--manifest required" >&2; exit 2; }
[[ -n "$MODEL" ]] || { echo "--model required" >&2; exit 2; }
mkdir -p "$OUT_DIR"

PYTHON="${PYTHON:-python}"
ARGS=(
  --stream1-dir "$STREAM1_DIR"
  --manifest "$MANIFEST"
  --out-dir "$OUT_DIR"
  --model "$MODEL"
  --max-turns "$MAX_TURNS"
)
if (( ${#TRAJECTORY_DIRS[@]} > 0 )); then
  for td in "${TRAJECTORY_DIRS[@]}"; do
    ARGS+=(--trajectory-dir "$td")
  done
fi
[[ -z "$LORA_PATH" ]] || ARGS+=(--lora-path "$LORA_PATH")
[[ -z "$TOKENIZER" ]] || ARGS+=(--tokenizer "$TOKENIZER")
[[ -z "$MAX_SAMPLES" ]] || ARGS+=(--max-samples "$MAX_SAMPLES")

"$PYTHON" -m phase3.eval.l3_scripted_rollout_eval "${ARGS[@]}"
echo "[ok] L3 report: $OUT_DIR/l3_report.json"
