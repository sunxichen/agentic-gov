#!/usr/bin/env bash
set -Eeuo pipefail

# Server-side Agent SFT launcher.  Do not pull weights on the dev laptop;
# run this on the CUDA training box after preparing/copying the dataset.
#
# Required/typical overrides:
#   MODEL_NAME_OR_PATH=/data/models/Qwen__Qwen3-8B
#   DATASET_DIR=/data/agentic-gov/phase3/datasets/stream1_v1.0/llamafactory
#   OUTPUT_DIR=/data/checkpoints/agent_sft/qwen3_8b_lora_r128
#
# Usage:
#   bash phase3/scripts/run_agent_sft.sh \
#     --model /data/models/Qwen__Qwen3-8B \
#     --dataset-dir /data/datasets/stream1_v1.0/llamafactory \
#     --output-dir /data/ckpts/agent_sft/qwen3_8b_lora_r128

CONFIG="phase3/llamafactory/agent_sft.qwen3_8b_lora.yaml"
MODEL_NAME_OR_PATH="${MODEL_NAME_OR_PATH:-}"
DATASET_DIR="${DATASET_DIR:-}"
OUTPUT_DIR="${OUTPUT_DIR:-}"
RUN_NAME="${RUN_NAME:-agent_sft_$(date +%Y%m%d_%H%M%S)}"
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config) CONFIG="$2"; shift 2 ;;
    --model|--model-name-or-path) MODEL_NAME_OR_PATH="$2"; shift 2 ;;
    --dataset-dir) DATASET_DIR="$2"; shift 2 ;;
    --output-dir) OUTPUT_DIR="$2"; shift 2 ;;
    --run-name) RUN_NAME="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) sed -n '1,45p' "$0"; exit 0 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

[[ -n "$MODEL_NAME_OR_PATH" ]] || { echo "--model is required" >&2; exit 2; }
[[ -n "$DATASET_DIR" ]] || { echo "--dataset-dir is required" >&2; exit 2; }
[[ -n "$OUTPUT_DIR" ]] || { echo "--output-dir is required" >&2; exit 2; }
[[ -f "$DATASET_DIR/dataset_info.json" ]] || { echo "dataset_info.json missing under $DATASET_DIR" >&2; exit 2; }
mkdir -p "$OUTPUT_DIR"

PYTHON="${PYTHON:-python}"
TMP_CONFIG="${OUTPUT_DIR}/agent_sft.${RUN_NAME}.yaml"
"$PYTHON" - <<'PY' "$CONFIG" "$TMP_CONFIG" "$MODEL_NAME_OR_PATH" "$DATASET_DIR" "$OUTPUT_DIR" "$RUN_NAME"
import sys, yaml
src, dst, model, dataset_dir, output_dir, run_name = sys.argv[1:]
with open(src, encoding='utf-8') as f:
    cfg = yaml.safe_load(f)
cfg['model_name_or_path'] = model
cfg['dataset_dir'] = dataset_dir
cfg['output_dir'] = output_dir
cfg['run_name'] = run_name
with open(dst, 'w', encoding='utf-8') as f:
    yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
print(dst)
PY

if [[ "$DRY_RUN" == "1" ]]; then
  echo "[dry-run] generated config: $TMP_CONFIG"
  sed -n '1,160p' "$TMP_CONFIG"
  exit 0
fi

if ! command -v llamafactory-cli >/dev/null 2>&1; then
  echo "llamafactory-cli not found. Activate your server training env first." >&2
  exit 127
fi

llamafactory-cli train "$TMP_CONFIG"
