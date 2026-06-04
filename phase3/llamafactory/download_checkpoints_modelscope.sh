#!/usr/bin/env bash
set -Eeuo pipefail

# Download Phase 3/4 base model checkpoints for LlamaFactory.
# Priority: ModelScope. Optional fallback: HuggingFace.
#
# Usage:
#   bash phase3/llamafactory/download_checkpoints_modelscope.sh
#   MODELS="agent" bash phase3/llamafactory/download_checkpoints_modelscope.sh
#   MODELS="agent simulator" MODEL_DIR=/data/models bash phase3/llamafactory/download_checkpoints_modelscope.sh
#   PATCH_YAML=1 bash phase3/llamafactory/download_checkpoints_modelscope.sh
#
# Env vars:
#   MODEL_DIR       local checkpoint root, default: $PWD/models/modelscope
#   MODELS          one or more of: agent simulator, default: agent
#   REVISION        ModelScope/HF revision, default: master for ModelScope, main for HF fallback
#   PATCH_YAML      if 1, rewrite phase3/llamafactory/*.yaml model_name_or_path to local path
#   USE_HF_FALLBACK if 1, try huggingface_hub when ModelScope download fails, default: 0

MODEL_DIR="${MODEL_DIR:-$PWD/models/modelscope}"
MODELS="${MODELS:-agent}"
PATCH_YAML="${PATCH_YAML:-0}"
USE_HF_FALLBACK="${USE_HF_FALLBACK:-0}"
MS_REVISION="${REVISION:-master}"
HF_REVISION="${REVISION:-main}"

# Keep all caches under MODEL_DIR unless caller already set them.
export MODELSCOPE_CACHE="${MODELSCOPE_CACHE:-$MODEL_DIR/.cache/modelscope}"
export HF_HOME="${HF_HOME:-$MODEL_DIR/.cache/huggingface}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME/transformers}"
export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-1}"

mkdir -p "$MODEL_DIR" "$MODELSCOPE_CACHE" "$HF_HOME"

need_py_pkg() {
  python - "$1" <<'PY'
import importlib.util, sys
sys.exit(0 if importlib.util.find_spec(sys.argv[1]) else 1)
PY
}

ensure_download_deps() {
  if ! need_py_pkg modelscope; then
    echo "[setup] installing/upgrading modelscope..."
    python -m pip install -U modelscope
  fi
  if [[ "$USE_HF_FALLBACK" == "1" ]] && ! need_py_pkg huggingface_hub; then
    echo "[setup] installing/upgrading huggingface_hub hf_transfer..."
    python -m pip install -U huggingface_hub hf_transfer
  fi
}

model_id_for_key() {
  case "$1" in
    agent)     echo "Qwen/Qwen3-8B" ;;
    simulator) echo "Qwen/Qwen3-4B" ;;
    *)
      echo "Unknown model key: $1 (expected: agent or simulator)" >&2
      return 2
      ;;
  esac
}

local_dir_for_id() {
  # Qwen/Qwen3-8B -> $MODEL_DIR/Qwen__Qwen3-8B
  echo "$MODEL_DIR/${1//\//__}"
}

download_modelscope() {
  local model_id="$1"
  local local_dir="$2"
  echo "[modelscope] downloading $model_id -> $local_dir"
  python - "$model_id" "$local_dir" "$MS_REVISION" <<'PY'
import sys
from pathlib import Path
from modelscope.hub.snapshot_download import snapshot_download

model_id, local_dir, revision = sys.argv[1:4]
Path(local_dir).mkdir(parents=True, exist_ok=True)

# Prefer local_dir on newer ModelScope; fall back to cache_dir on older versions.
try:
    path = snapshot_download(
        model_id,
        revision=revision,
        local_dir=local_dir,
        ignore_file_pattern=["*.bin", "*.msgpack", "*.h5", "*.ot"],
    )
except TypeError:
    path = snapshot_download(
        model_id,
        revision=revision,
        cache_dir=str(Path(local_dir).parent),
        ignore_file_pattern=["*.bin", "*.msgpack", "*.h5", "*.ot"],
    )
print(path)
PY
}

download_hf_fallback() {
  local model_id="$1"
  local local_dir="$2"
  echo "[huggingface fallback] downloading $model_id -> $local_dir"
  python - "$model_id" "$local_dir" "$HF_REVISION" <<'PY'
import sys
from huggingface_hub import snapshot_download
model_id, local_dir, revision = sys.argv[1:4]
snapshot_download(
    repo_id=model_id,
    revision=revision,
    local_dir=local_dir,
    local_dir_use_symlinks=False,
    ignore_patterns=["*.bin", "*.msgpack", "*.h5", "*.ot"],
)
print(local_dir)
PY
}

patch_yaml() {
  local key="$1"
  local local_dir="$2"
  local yaml=""
  case "$key" in
    agent) yaml="phase3/llamafactory/agent_sft.qwen3_8b_lora.yaml" ;;
    simulator) yaml="phase3/llamafactory/simulator_sft.qwen3_4b_lora.yaml" ;;
  esac
  [[ -f "$yaml" ]] || return 0
  echo "[patch] $yaml -> model_name_or_path: $local_dir"
  python - "$yaml" "$local_dir" <<'PY'
import sys
from pathlib import Path
p = Path(sys.argv[1])
local_dir = sys.argv[2]
lines = p.read_text().splitlines()
out = []
patched = False
for line in lines:
    if line.startswith("model_name_or_path:"):
        out.append(f"model_name_or_path: {local_dir}")
        patched = True
    else:
        out.append(line)
if not patched:
    raise SystemExit(f"model_name_or_path not found in {p}")
p.write_text("\n".join(out) + "\n")
PY
}

verify_model_dir() {
  local local_dir="$1"
  echo "[verify] $local_dir"
  test -f "$local_dir/config.json" || { echo "missing config.json in $local_dir" >&2; return 1; }
  test -f "$local_dir/tokenizer_config.json" || { echo "missing tokenizer_config.json in $local_dir" >&2; return 1; }
  shopt -s nullglob
  local safetensors=("$local_dir"/*.safetensors "$local_dir"/model*.safetensors)
  shopt -u nullglob
  if (( ${#safetensors[@]} == 0 )); then
    echo "missing *.safetensors in $local_dir" >&2
    return 1
  fi
  du -sh "$local_dir" || true
}

ensure_download_deps

for key in $MODELS; do
  model_id="$(model_id_for_key "$key")"
  local_dir="$(local_dir_for_id "$model_id")"
  mkdir -p "$local_dir"

  if ! download_modelscope "$model_id" "$local_dir"; then
    if [[ "$USE_HF_FALLBACK" == "1" ]]; then
      download_hf_fallback "$model_id" "$local_dir"
    else
      echo "ModelScope download failed. To allow HuggingFace fallback, rerun with USE_HF_FALLBACK=1" >&2
      exit 1
    fi
  fi

  verify_model_dir "$local_dir"

  if [[ "$PATCH_YAML" == "1" ]]; then
    patch_yaml "$key" "$local_dir"
  fi

  echo "[ok] $key: $local_dir"
done

cat <<EOF

Done.
Use the local checkpoint path in LlamaFactory, e.g.:
  model_name_or_path: $(local_dir_for_id "Qwen/Qwen3-8B")

If you patched YAML, start training with:
  llamafactory-cli train phase3/llamafactory/agent_sft.qwen3_8b_lora.yaml
EOF
