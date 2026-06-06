#!/usr/bin/env bash
set -euo pipefail

# Freeze a Phase 4 simulator checkpoint by exporting/merging LoRA into a
# standalone model directory and writing a small manifest.

BASE_MODEL=${BASE_MODEL:-Qwen/Qwen3-4B}
ADAPTER_PATH=${ADAPTER_PATH:?Set ADAPTER_PATH to simulator SFT LoRA checkpoint path}
EXPORT_DIR=${EXPORT_DIR:-phase4/frozen/simulator_qwen3_4b_merged}
GATE_REPORT=${GATE_REPORT:-phase4/eval_result/phase4_exit_gate_report.json}

if [[ ! -f "$GATE_REPORT" ]]; then
  echo "Gate report not found: $GATE_REPORT" >&2
  exit 2
fi

python - "$GATE_REPORT" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
report = json.loads(path.read_text(encoding="utf-8"))
if not isinstance(report, dict) or report.get("passed") is not True:
    print(f"Refusing to freeze simulator: gate has not passed ({path})", file=sys.stderr)
    sys.exit(2)
PY

mkdir -p "$(dirname "$EXPORT_DIR")"

if ! command -v llamafactory-cli >/dev/null 2>&1; then
  echo "llamafactory-cli not found. Activate your server training env first." >&2
  exit 127
fi

llamafactory-cli export \
  --model_name_or_path "$BASE_MODEL" \
  --adapter_name_or_path "$ADAPTER_PATH" \
  --export_dir "$EXPORT_DIR" \
  --export_size 2 \
  --template qwen

SHA="unknown"
if command -v shasum >/dev/null 2>&1; then
  SHA=$(find "$EXPORT_DIR" -type f \( -name '*.safetensors' -o -name 'pytorch_model*.bin' \) -print0 | sort -z | xargs -0 shasum -a 256 | shasum -a 256 | awk '{print $1}')
elif command -v sha256sum >/dev/null 2>&1; then
  SHA=$(find "$EXPORT_DIR" -type f \( -name '*.safetensors' -o -name 'pytorch_model*.bin' \) -print0 | sort -z | xargs -0 sha256sum | sha256sum | awk '{print $1}')
fi

cat > "$(dirname "$EXPORT_DIR")/version.yaml" <<EOF
model: Qwen3-4B
method: LoRA SFT
base_checkpoint: $BASE_MODEL
adapter_checkpoint: $ADAPTER_PATH
export_dir: $EXPORT_DIR
training_data: stream2_v1.0
exit_gate_report: $GATE_REPORT
frozen_at: $(date -u +%Y-%m-%dT%H:%M:%SZ)
sha256_tree: $SHA
EOF

chmod -R a-w "$EXPORT_DIR" || true

echo "Frozen simulator exported to $EXPORT_DIR"
