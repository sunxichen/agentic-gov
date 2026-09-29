#!/usr/bin/env bash
# One-command LLaMA-Factory Agent LoRA export + project-specific tokenizer fix.
#
# Produces a NEW merged full-model directory by default, then applies the
# Phase 3/6 qwen LF-equivalent chat_template fix and tokenizer_config
# normalization required by docs/experiment-notes/012.
#
# Usage on CUDA/training server:
#   bash scripts/agent_lf_export_fixed.sh
#
# Optional overrides:
#   EXPORT_DIR=/path/to/output BASE_MODEL=/path/to/base ADAPTER=/path/to/ckpt \
#     bash scripts/agent_lf_export_fixed.sh
#
# Optional validation:
#   RUN_TOKEN_DIFF=1   # default: run LF train-vs-jinja token diff gate
#   RUN_HF_LOGITS=1    # optional: run HF base+LoRA vs merged logits parity

set -euo pipefail

REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$REPO"

# Optional env activation. Not enabled by default because some servers keep
# LLaMA-Factory in the current/base env rather than the ART env.
if [[ -n "${CONDA_ENV:-}" && -d "${CONDA_ENV:-}" ]]; then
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

PYTHON_BIN="${PYTHON_BIN:-$(command -v python3 || command -v python)}"
export PYTHONPATH="$REPO/src:$REPO:${PYTHONPATH:-}"

BASE_MODEL="${BASE_MODEL:-/root/autodl-tmp/models/modelscope/Qwen__Qwen3-8B}"
ADAPTER="${ADAPTER:-/root/autodl-tmp/checkpoints/agent_sft/qwen3_8b_lora_r128/checkpoint-720}"
EXPORT_PARENT="${EXPORT_PARENT:-/root/autodl-tmp/checkpoints/agent_sft/qwen3_8b_lora_r128}"
EXPORT_DIR="${EXPORT_DIR:-$EXPORT_PARENT/merged_lf_export_$(date +%Y%m%d_%H%M%S)}"
EXPORT_YAML="${EXPORT_YAML:-$REPO/phase3/llamafactory/agent_export.qwen3_8b_lora.yaml}"
FIXED_JINJA="${FIXED_JINJA:-$REPO/phase3/llamafactory/chat_template.qwen_lf_equivalent.jinja}"
LF_TEMPLATE="${LF_TEMPLATE:-qwen}"
EXPORT_SIZE="${EXPORT_SIZE:-5}"
EXPORT_DEVICE="${EXPORT_DEVICE:-cpu}"
EXPORT_LEGACY_FORMAT="${EXPORT_LEGACY_FORMAT:-false}"
RUN_TOKEN_DIFF="${RUN_TOKEN_DIFF:-1}"
RUN_HF_LOGITS="${RUN_HF_LOGITS:-0}"
TOKEN_DIFF_ROWS="${TOKEN_DIFF_ROWS:-8}"
DATASET_DIR="${DATASET_DIR:-$REPO/phase3/datasets/stream1_v1.0/llamafactory}"
DATASET="${DATASET:-agent_sft_main}"
STREAM1_DIR="${STREAM1_DIR:-$REPO/phase2/releases/phase2_v1.0-rc4/stream1}"
HF_LOGITS_DTYPE="${HF_LOGITS_DTYPE:-bfloat16}"
CUDA_DEVICE="${CUDA_DEVICE:-0}"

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

if ! command -v llamafactory-cli >/dev/null 2>&1; then
  echo "ERROR: llamafactory-cli not found in PATH." >&2
  echo "Hint: activate the LLaMA-Factory env, or run with CONDA_ENV=/path/to/env." >&2
  exit 2
fi

require_dir "$BASE_MODEL"
require_file "$ADAPTER/adapter_config.json"
require_file "$ADAPTER/adapter_model.safetensors"
require_file "$EXPORT_YAML"
require_file "$FIXED_JINJA"

if [[ -e "$EXPORT_DIR" && "${OVERWRITE:-0}" != "1" ]]; then
  echo "ERROR: EXPORT_DIR already exists: $EXPORT_DIR" >&2
  echo "Set OVERWRITE=1 to delete and recreate it, or choose a new EXPORT_DIR." >&2
  exit 2
fi
if [[ -e "$EXPORT_DIR" && "${OVERWRITE:-0}" == "1" ]]; then
  echo "WARNING: removing existing EXPORT_DIR=$EXPORT_DIR" >&2
  rm -rf "$EXPORT_DIR"
fi
mkdir -p "$(dirname "$EXPORT_DIR")"

cat <<EOF
=== Agent LLaMA-Factory export + fixed tokenizer ===
REPO=$REPO
PYTHON_BIN=$PYTHON_BIN
BASE_MODEL=$BASE_MODEL
ADAPTER=$ADAPTER
EXPORT_DIR=$EXPORT_DIR
EXPORT_YAML=$EXPORT_YAML
FIXED_JINJA=$FIXED_JINJA
LF_TEMPLATE=$LF_TEMPLATE
EXPORT_SIZE=$EXPORT_SIZE
EXPORT_DEVICE=$EXPORT_DEVICE
RUN_TOKEN_DIFF=$RUN_TOKEN_DIFF
RUN_HF_LOGITS=$RUN_HF_LOGITS
EOF

echo "=== [1/4] llamafactory-cli export ==="
llamafactory-cli export "$EXPORT_YAML" \
  model_name_or_path="$BASE_MODEL" \
  adapter_name_or_path="$ADAPTER" \
  export_dir="$EXPORT_DIR" \
  template="$LF_TEMPLATE" \
  trust_remote_code=true \
  export_size="$EXPORT_SIZE" \
  export_device="$EXPORT_DEVICE" \
  export_legacy_format="$EXPORT_LEGACY_FORMAT"

require_file "$EXPORT_DIR/config.json"
require_file "$EXPORT_DIR/tokenizer_config.json"
require_file "$EXPORT_DIR/tokenizer.json"

echo "=== [2/4] apply fixed qwen LF-equivalent jinja + tokenizer_config normalization ==="
EXPORT_DIR="$EXPORT_DIR" BASE_MODEL="$BASE_MODEL" ADAPTER="$ADAPTER" FIXED_JINJA="$FIXED_JINJA" LF_TEMPLATE="$LF_TEMPLATE" \
"$PYTHON_BIN" - <<'PY'
import json
import os
import shutil
from datetime import datetime
from pathlib import Path

export_dir = Path(os.environ["EXPORT_DIR"])
fixed_jinja = Path(os.environ["FIXED_JINJA"])
stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

jinja_text = fixed_jinja.read_text(encoding="utf-8")
chat_template_path = export_dir / "chat_template.jinja"
if chat_template_path.exists():
    shutil.copy2(chat_template_path, export_dir / f"chat_template.jinja.bak.{stamp}")
chat_template_path.write_text(jinja_text, encoding="utf-8")

cfg_path = export_dir / "tokenizer_config.json"
cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
shutil.copy2(cfg_path, export_dir / f"tokenizer_config.json.bak.{stamp}")

# Transformers 5.x compatibility: some Qwen exports write this as a list, but
# current tokenization_utils_base expects a mapping and calls .keys().  The vocab
# and ids live in tokenizer.json; removing this metadata field is safe.
if isinstance(cfg.get("extra_special_tokens"), list):
    cfg.pop("extra_special_tokens", None)

# Keep file-based and inline chat_template in sync.  Some loaders prefer the
# tokenizer_config field over chat_template.jinja.
cfg["chat_template"] = jinja_text
cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

manifest = {
    "route": "llamafactory-cli export + manual qwen LF-equivalent jinja override + tokenizer_config normalization",
    "base_model": os.environ["BASE_MODEL"],
    "adapter": os.environ["ADAPTER"],
    "export_dir": str(export_dir),
    "template": os.environ["LF_TEMPLATE"],
    "fixed_jinja": str(fixed_jinja),
    "notes": [
        "chat_template.jinja overwritten with project LF-equivalent qwen template",
        "tokenizer_config.chat_template synchronized",
        "list-valued extra_special_tokens removed when present for Transformers compatibility",
    ],
}
(export_dir / "agentic_gov_export_manifest.json").write_text(
    json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
)
print("patched export dir:", export_dir)
PY

echo "=== [3/4] tokenizer load smoke ==="
EXPORT_DIR="$EXPORT_DIR" "$PYTHON_BIN" - <<'PY'
import os
from transformers import AutoTokenizer
p = os.environ["EXPORT_DIR"]
tok = AutoTokenizer.from_pretrained(p, trust_remote_code=True)
print("loaded tokenizer:", type(tok))
print("eos:", tok.eos_token, tok.eos_token_id)
print("pad:", tok.pad_token, tok.pad_token_id)
print("chat_template_len:", len(tok.chat_template or ""))
PY

if [[ "$RUN_TOKEN_DIFF" == "1" ]]; then
  echo "=== [4/4] token-diff gate: LF train tokens vs fixed jinja ==="
  "$PYTHON_BIN" phase3/llamafactory/token_diff_train_vs_infer.py \
    --mode lf-vs-jinja \
    --dataset-dir "$DATASET_DIR" \
    --dataset "$DATASET" \
    --lf-template "$LF_TEMPLATE" \
    --tokenizer "$EXPORT_DIR" \
    --jinja-enable-thinking unset \
    --num-rows "$TOKEN_DIFF_ROWS"
else
  echo "=== [4/4] token-diff skipped (RUN_TOKEN_DIFF=$RUN_TOKEN_DIFF) ==="
fi

if [[ "$RUN_HF_LOGITS" == "1" ]]; then
  echo "=== Optional: HF logits parity base+LoRA vs exported merged ==="
  CUDA_VISIBLE_DEVICES="$CUDA_DEVICE" "$PYTHON_BIN" -m phase6.art.seed_parity_debug hf-logits \
    --stream1-dir "$STREAM1_DIR" \
    --output-path "$EXPORT_DIR/hf_logits_parity.json" \
    --base-model "$BASE_MODEL" \
    --lora-path "$ADAPTER" \
    --merged-model "$EXPORT_DIR" \
    --tokenizer "$EXPORT_DIR" \
    --task-id stage_b_main_DC-01_00118 \
    --task-id stage_d_p3_main_main_DC-05_000424 \
    --dtype "$HF_LOGITS_DTYPE" \
    --top-k 10
  EXPORT_DIR="$EXPORT_DIR" "$PYTHON_BIN" - <<'PY'
import json
import os
p = os.environ["EXPORT_DIR"] + "/hf_logits_parity.json"
data = json.load(open(p, encoding="utf-8"))
print("HF logits parity:", p)
for c in data["cases"]:
    print(c["task_id"])
    print("  max_abs:", c["max_abs_logit_diff"])
    print("  mean_abs:", c["mean_abs_logit_diff"])
    print("  rmse:", c["rmse_logit_diff"])
    print("  argmax_equal:", c["argmax_equal"])
PY
fi

cat <<EOF
=== DONE ===
EXPORT_DIR=$EXPORT_DIR
Manifest: $EXPORT_DIR/agentic_gov_export_manifest.json
Use for baseline tokenizer: --tokenizer $EXPORT_DIR
Use for merged model:      --model/--merged-model $EXPORT_DIR
EOF
