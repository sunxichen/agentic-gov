#!/usr/bin/env bash
set -euo pipefail

# Run full Phase 4 frozen-simulator rollout eval and produce the four component
# reports consumed by phase4/scripts/run_simulator_eval.sh.
#
# Required:
#   AGENT_MODEL       Base Agent model path, e.g. Qwen3-8B
#   SIMULATOR_MODEL   Base Simulator model path, e.g. Qwen3-4B
# Optional:
#   AGENT_LORA_PATH, SIMULATOR_LORA_PATH, OUT_DIR, TASKS, MAX_SAMPLES, ...

AGENT_MODEL=${AGENT_MODEL:?Set AGENT_MODEL to the Agent base model path}
SIMULATOR_MODEL=${SIMULATOR_MODEL:?Set SIMULATOR_MODEL to the Simulator base model path}

TASKS=${TASKS:-phase2/releases/phase2_v1.0-rc4/stream4_rpcr_eval/tasks.jsonl}
OUT_DIR=${OUT_DIR:-phase4/eval_result/simulator_sft/checkpoint-unknown}
MAX_TURNS=${MAX_TURNS:-15}
AGENT_TEMPERATURE=${AGENT_TEMPERATURE:-0.0}
AGENT_TOP_P=${AGENT_TOP_P:-1.0}
AGENT_MAX_TOKENS=${AGENT_MAX_TOKENS:-1024}
SIMULATOR_TEMPERATURE=${SIMULATOR_TEMPERATURE:-0.6}
SIMULATOR_TOP_P=${SIMULATOR_TOP_P:-0.9}
SIMULATOR_MAX_TOKENS=${SIMULATOR_MAX_TOKENS:-512}
TENSOR_PARALLEL_SIZE=${TENSOR_PARALLEL_SIZE:-1}
DTYPE=${DTYPE:-bfloat16}
PERSONA_JUDGE=${PERSONA_JUDGE:-heuristic}
PERSONA_JUDGE_MODEL=${PERSONA_JUDGE_MODEL:-deepseek-v4-flash}
# Two vLLM engines (Agent + Simulator) must share one GPU. Defaults are
# conservative for a 48GB card; override if you have more/less memory.
AGENT_GPU_MEMORY_UTILIZATION=${AGENT_GPU_MEMORY_UTILIZATION:-0.50}
SIMULATOR_GPU_MEMORY_UTILIZATION=${SIMULATOR_GPU_MEMORY_UTILIZATION:-0.35}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-8192}

args=(
  --tasks "$TASKS"
  --out-dir "$OUT_DIR"
  --agent-model "$AGENT_MODEL"
  --simulator-model "$SIMULATOR_MODEL"
  --max-turns "$MAX_TURNS"
  --agent-temperature "$AGENT_TEMPERATURE"
  --agent-top-p "$AGENT_TOP_P"
  --agent-max-tokens "$AGENT_MAX_TOKENS"
  --simulator-temperature "$SIMULATOR_TEMPERATURE"
  --simulator-top-p "$SIMULATOR_TOP_P"
  --simulator-max-tokens "$SIMULATOR_MAX_TOKENS"
  --tensor-parallel-size "$TENSOR_PARALLEL_SIZE"
  --dtype "$DTYPE"
  --persona-judge "$PERSONA_JUDGE"
  --persona-judge-model "$PERSONA_JUDGE_MODEL"
  --agent-gpu-memory-utilization "$AGENT_GPU_MEMORY_UTILIZATION"
  --simulator-gpu-memory-utilization "$SIMULATOR_GPU_MEMORY_UTILIZATION"
  --max-model-len "$MAX_MODEL_LEN"
)

if [[ -n "${AGENT_LORA_PATH:-}" ]]; then
  args+=(--agent-lora-path "$AGENT_LORA_PATH")
fi
if [[ -n "${AGENT_TOKENIZER:-}" ]]; then
  args+=(--agent-tokenizer "$AGENT_TOKENIZER")
fi
if [[ -n "${SIMULATOR_LORA_PATH:-}" ]]; then
  args+=(--simulator-lora-path "$SIMULATOR_LORA_PATH")
fi
if [[ -n "${SIMULATOR_TOKENIZER:-}" ]]; then
  args+=(--simulator-tokenizer "$SIMULATOR_TOKENIZER")
fi
if [[ -n "${MAX_SAMPLES:-}" ]]; then
  args+=(--max-samples "$MAX_SAMPLES")
fi
if [[ -n "${PERSONA_JUDGE_API_KEY:-}" ]]; then
  args+=(--persona-judge-api-key "$PERSONA_JUDGE_API_KEY")
fi
if [[ -n "${PERSONA_JUDGE_BASE_URL:-}" ]]; then
  args+=(--persona-judge-base-url "$PERSONA_JUDGE_BASE_URL")
fi
if [[ "${ENFORCE_EAGER:-0}" == "1" ]]; then
  args+=(--enforce-eager)
fi

python -m phase4.eval.run_simulator_rollout_eval "${args[@]}"
