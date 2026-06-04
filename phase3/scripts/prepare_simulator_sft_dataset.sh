#!/usr/bin/env bash
set -Eeuo pipefail

# Prepare Phase 3/4 Simulator SFT dataset from Phase 2 Stream② release.
# Usage:
#   bash phase3/scripts/prepare_simulator_sft_dataset.sh \
#     --stream2-dir phase2/releases/phase2_v1.0-rc4/stream2 \
#     --out-dir phase3/datasets/stream2_v1.0

STREAM2_DIR="phase2/releases/phase2_v1.0-rc4/stream2"
OUT_DIR="phase3/datasets/stream2_v1.0"
UPSTREAM_VERSION="phase2_v1.0-rc4"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --stream2-dir) STREAM2_DIR="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --upstream-version) UPSTREAM_VERSION="$2"; shift 2 ;;
    -h|--help) sed -n '1,35p' "$0"; exit 0 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

PYTHON="${PYTHON:-.venv/bin/python}"
if [[ ! -x "$PYTHON" ]]; then
  PYTHON="python"
fi

mkdir -p "$OUT_DIR"
"$PYTHON" -m phase3.data.convert_stream2_to_llamafactory \
  --stream2-dir "$STREAM2_DIR" \
  --out-dir "$OUT_DIR" \
  --upstream-version "$UPSTREAM_VERSION"

"$PYTHON" -m phase3.data.split_simulator_sft \
  --dataset-root "$OUT_DIR" \
  --val-ratio 0.05

"$PYTHON" - <<'PY' "$OUT_DIR"
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
report = json.loads((root / '_meta' / 'conversion_report.json').read_text())
split_report = json.loads((root / '_meta' / 'simulator_split_report.json').read_text())
print(json.dumps({
  'conversion_totals': report['totals'],
  'split_rows': split_report['rows'],
  'dataset_dir': str(root / 'llamafactory'),
}, ensure_ascii=False, indent=2))
PY

echo "[ok] Simulator SFT dataset ready: $OUT_DIR"
