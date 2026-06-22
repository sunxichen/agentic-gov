# Phase 6 server-side requirements pin (2026-06-22)

CUDA server `/root/autodl-tmp/src/OpenPipe-ART-main` split-venv.
Formal GRPO training must use these exact versions.

## Training stack: `OpenPipe-ART-main/.venv`

| package | version |
|---|---|
| openpipe-art | 0.5.18 |
| trl | 0.20.0 |
| transformers | 5.2.0 |
| unsloth | 2026.3.3 |
| torch | 2.11.0+cu128 |
| peft | 0.19.1 |
| accelerate | 1.7.0 |
| wandb | 0.25.0 |
| openai | 2.38.0 |

## vLLM runtime: `OpenPipe-ART-main/vllm_runtime/.venv`

| package | version |
|---|---|
| vllm | 0.20.2rc1.dev168+gecd0b60aa.cu129 |
| torch | 2.11.0+cu128 |
| transformers | 5.6.2 |
| flashinfer-python | 0.6.8.post1 |

## System

- CUDA driver: 580.105.08
- GPUs: 3× NVIDIA RTX 4090 (48G each)
- Python: 3.12.13

## Constraints

- Do NOT set `ART_ALLOW_OPTIONAL_IMPORT_SHIMS=1` for formal training (seed-verify only; installs fake Megatron symbols).
- Before upgrading any version, re-verify `model_config.py` shims still apply:
  - `_install_vllm_trl_compat_shim` (GuidedDecodingParams alias for TRL 0.20 on newer vLLM)
  - `register_model_with_backend` `engine_args.max_lora_rank` propagation to the dedicated vLLM runtime
- This ART/TRL version does NOT expose `kl/approx_kl/policy_loss/clip_ratio`; monitor drift via `loss/entropy`, `loss/grad_norm`, and val metrics.
