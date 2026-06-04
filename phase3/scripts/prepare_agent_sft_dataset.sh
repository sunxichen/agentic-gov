#!/usr/bin/env bash
set -Eeuo pipefail

# Prepare Phase 3 Agent SFT dataset from Phase 2 rc4 release.
# Runs:
#   1. Stream① -> LlamaFactory + manifest conversion
#   2. rc4 frozen_v2 rescan drop filtering (114 rows in phase2_v1.0-rc4)
#   3. family-level train/val/eval_holdout split
#
# Usage:
#   bash phase3/scripts/prepare_agent_sft_dataset.sh \
#     --stream1-dir phase2/releases/phase2_v1.0-rc4/stream1 \
#     --rescan-diff phase2/releases/phase2_v1.0-rc4/diagnostics/rescan_diff.jsonl \
#     --out-dir phase3/datasets/stream1_v1.0

STREAM1_DIR="phase2/releases/phase2_v1.0-rc4/stream1"
declare -a TRAJECTORY_DIRS=()
RESCAN_DIFF="phase2/releases/phase2_v1.0-rc4/diagnostics/rescan_diff.jsonl"
OUT_DIR="phase3/datasets/stream1_v1.0"
UPSTREAM_VERSION="phase2_v1.0-rc4"
SEED="phase3-v1"
STRICT_COVERAGE=1

while [[ $# -gt 0 ]]; do
  case "$1" in
    --stream1-dir) STREAM1_DIR="$2"; shift 2 ;;
    --trajectory-dir) TRAJECTORY_DIRS+=("$2"); shift 2 ;;
    --rescan-diff) RESCAN_DIFF="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --upstream-version) UPSTREAM_VERSION="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --no-strict-coverage) STRICT_COVERAGE=0; shift ;;
    -h|--help) sed -n '1,40p' "$0"; exit 0 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

PYTHON="${PYTHON:-.venv/bin/python}"
if [[ ! -x "$PYTHON" ]]; then
  PYTHON="python"
fi

mkdir -p "$OUT_DIR"

echo "[1/2] converting Stream① -> $OUT_DIR"
CONVERT_ARGS=(
  --stream1-dir "$STREAM1_DIR"
  --out-dir "$OUT_DIR"
  --upstream-version "$UPSTREAM_VERSION"
  --rescan-diff "$RESCAN_DIFF"
)
if (( ${#TRAJECTORY_DIRS[@]} > 0 )); then
  for td in "${TRAJECTORY_DIRS[@]}"; do
    CONVERT_ARGS+=(--trajectory-dir "$td")
  done
fi
"$PYTHON" -m phase3.data.convert_stream1_to_llamafactory "${CONVERT_ARGS[@]}"

echo "[2/2] family-level split"
SPLIT_ARGS=(--dataset-root "$OUT_DIR" --seed "$SEED")
if [[ "$STRICT_COVERAGE" != "1" ]]; then
  SPLIT_ARGS+=(--no-strict-coverage)
fi
"$PYTHON" -m phase3.data.split_family "${SPLIT_ARGS[@]}"

echo "[verify] row counts"
"$PYTHON" - <<'PY' "$OUT_DIR"
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
report = json.loads((root / '_meta' / 'conversion_report.json').read_text())
split = json.loads((root / '_meta' / 'split_report.json').read_text())
print(json.dumps({
  'conversion_totals': report['totals'],
  'split_sample_total': split.get('sample_total'),
  'split_family_counts': split.get('split_family_counts'),
  'dataset_dir': str(root / 'llamafactory'),
}, ensure_ascii=False, indent=2))
if report['totals'].get('rows_out') != 3996 and 'phase2_v1.0-rc4' in str(report.get('stream1_dir')):
    raise SystemExit('expected 3996 post-rescan rows for rc4')
PY

echo "[ok] Agent SFT dataset ready: $OUT_DIR"
