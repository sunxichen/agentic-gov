#!/usr/bin/env bash
# Verify server-side ART/vLLM runtime support for rollout_weights_mode="merged".
# This script is read-only: it imports modules and greps source files; it does
# not modify the server environment or start training.

set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
SEARCH_ROOT="${ART_SRC:-/root/autodl-tmp/src/OpenPipe-ART-main}"

echo "[phase6] python: $PYTHON_BIN"
"$PYTHON_BIN" - <<'PY'
import inspect
import sys

print('sys.executable:', sys.executable)
try:
    import art
    print('art:', getattr(art, '__file__', '<namespace>'))
except Exception as exc:
    print('art import failed:', repr(exc))
    raise

try:
    import art.unsloth.service as service
    print('art.unsloth.service:', inspect.getsourcefile(service))
except Exception as exc:
    print('art.unsloth.service import failed:', repr(exc))
    raise

try:
    import art_vllm_runtime.dedicated_server as dedicated_server
    print('art_vllm_runtime.dedicated_server:', inspect.getsourcefile(dedicated_server))
except Exception as exc:
    print('art_vllm_runtime.dedicated_server import failed:', repr(exc))
    raise
PY

ART_FILE=$("$PYTHON_BIN" - <<'PY'
import inspect
import art.unsloth.service as service
print(inspect.getsourcefile(service))
PY
)

RUNTIME_FILE=$("$PYTHON_BIN" - <<'PY'
import inspect
import art_vllm_runtime.dedicated_server as dedicated_server
print(inspect.getsourcefile(dedicated_server))
PY
)

echo
echo "[phase6] ART merged/LoRA support grep: $ART_FILE"
grep -n "rollout_weights_mode\|weight_transfer_config\|set_served_model_name\|load_lora_adapter\|unload_lora_adapter\|enable_lora\|max_loras" "$ART_FILE" || true

echo
echo "[phase6] dedicated runtime source grep: $RUNTIME_FILE"
grep -n "set_served_model_name\|base_model_paths\[0\]\.name\|start_weight_update\|finish_weight_update\|update_weights" "$RUNTIME_FILE" || true

if [ -d "$SEARCH_ROOT" ]; then
  echo
  echo "[phase6] repository-wide runtime endpoint grep under: $SEARCH_ROOT"
  grep -R -n "set_served_model_name\|base_model_paths\[0\]\.name\|start_weight_update\|finish_weight_update" \
    "$SEARCH_ROOT" 2>/dev/null | head -80 || true
else
  echo
  echo "[phase6] SEARCH_ROOT not found, skipping repository-wide grep: $SEARCH_ROOT"
fi
