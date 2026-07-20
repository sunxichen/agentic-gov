#!/usr/bin/env bash
set -euo pipefail
# DRAFT_NOT_CUDA_READY — do not execute until packet promoted + Orchestrator power-on + lease
RUN_DIR=${RUN_DIR:-/root/autodl-tmp/agentic-gov-runs/s4r2_sr3_k16_s1_recheck_TBD}
export CUDA_VISIBLE_DEVICES=0
export PATH="/root/autodl-tmp/src/OpenPipe-ART-main/vllm_runtime/.venv/bin:${PATH:-}"
export PYTHONPATH="/root/autodl-tmp/src/OpenPipe-ART-main/vllm_runtime/.venv/lib/python3.12/site-packages:/root/agentic-gov/src:/root/agentic-gov"
export TMPDIR=/root/autodl-tmp/vt/sr3k16s0
export VLLM_CACHE_ROOT=/root/autodl-tmp/vt/sr3k16s0/vllm_cache
export TRITON_CACHE_DIR=/root/autodl-tmp/vt/sr3k16s0/triton
export HF_HOME=/root/autodl-tmp/hf-home
export TRANSFORMERS_CACHE=/root/autodl-tmp/hf-home/transformers
mkdir -p "$TMPDIR" "$VLLM_CACHE_ROOT" "$TRITON_CACHE_DIR" "$RUN_DIR/shard0"
exec /root/autodl-tmp/src/OpenPipe-ART-main/.venv/bin/python /root/agentic-gov/phase6/free_rollout_eval.py \
  --stream1-dir "$RUN_DIR/stream1_staging" \
  --manifest "$RUN_DIR/shard0_manifest.jsonl" \
  --out-dir "$RUN_DIR/shard0" \
  --agent-model /root/autodl-tmp/checkpoints/agent_sft/qwen3_4b_lora_r128/merged_4b_ckpt720 \
  --agent-tokenizer /root/autodl-tmp/checkpoints/agent_sft/qwen3_4b_lora_r128/merged_4b_ckpt720 \
  --simulator-model /root/autodl-tmp/models/modelscope/Qwen__Qwen3-4B \
  --simulator-lora-path /root/autodl-tmp/checkpoints/simulator_sft/qwen3_4b_lora_r64/checkpoint-2070 \
  --simulator-tokenizer /root/autodl-tmp/checkpoints/simulator_sft/qwen3_4b_lora_r64/checkpoint-2070 \
  --rollouts-per-task 16 \
  --max-turns 15 \
  --agent-temperature 1.0 \
  --agent-top-p 0.95 \
  --agent-max-tokens 1024 \
  --simulator-temperature 0.6 \
  --simulator-top-p 0.9 \
  --simulator-max-tokens 512 \
  --agent-gpu-memory-utilization 0.45 \
  --simulator-gpu-memory-utilization 0.30 \
  --max-model-len 8192 \
  --probe-checkpoint pre-rl-sft:qwen3-4b:checkpoint-720:merged_4b_ckpt720 \
  --probe-date "${PROBE_DATE:-TBD_ON_CUDA_POWER_ON}" \
  --pass-criterion strict_success \
  --episode-concurrency 8 \
  --batch-max-wait-ms 8 \
  --resume
