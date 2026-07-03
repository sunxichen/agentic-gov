# Verdict: Phase 6 4B LoRA-serving cheap-fix triage

> Date: 2026-07-02
> Role: Role B (CUDA-server agent)
> Handoff: handoff/handoff-phase6-lora-serving-cheap-fix-triage-20260702.md
> Role A code: `AGENT_VLLM_EXTRA_ENGINE_ARGS_JSON` pass-through in `phase6/art/model_config.py` + `scripts/phase6_full_grpo.sh` (verified: 8/8 unit tests pass, config.env records the env, launch banner prints it)
> vLLM version: v0.20.2rc1.dev168+gecd0b60aa

---

## 1. Run provenance

| Field | Value |
|-------|-------|
| MERGED_AGENT | `/root/autodl-tmp/checkpoints/agent_sft/qwen3_4b_lora_r128/merged_4b_ckpt720` |
| Steps run | 2 (step 0 warm/zero-delta, step 1 decision signal) |
| GPU topology | 2x A6000 (48GB). Trainer=GPU0, agent vLLM=GPU1, simulator=GPU0 (SIM_GPU_UTIL=0.4), NLI=CPU |
| PHASE6_LEGACY_ROLLOUT | 1 |
| GROUPS_PER_STEP | 8 |
| GROUP_SIZE_K | 8 |
| AGENT_MAX_CONCURRENT_REQUESTS | 64 |
| MAX_TURNS | 8 |
| AGENT_MAX_TOKENS | 1024 |
| MAX_LORA_RANK | 128 |
| MAX_TRAIN_TASKS | 16 |
| Adjudicator | on (DeepSeek) |
| chat_template | no-thinking |

---

## 2. Results table

| Variant | step1 gen tok/s @ Running~64 | step1 p50 | step1 time/comp_tok | step1 rollout wall | verdict |
|---|---:|---:|---:|---:|---|
| baseline | 247.2 | 43.23s | 0.2989s | 7.5min (450s) | reference |
| enforce_eager | 254.2 (+3%) | 39.67s (-8%) | 0.2959s (-1%) | 6.3min (380s) | FAIL: no 2x |
| no_chunked_prefill | 262.4 (+6%) | 41.57s (-4%) | 0.2929s (-2%) | 6.2min (370s) | FAIL: no 2x |
| no_cudagraph_specialize_lora | 275.2 (+11%) | 38.31s (-11%) | 0.2773s (-7%) | 6.0min (360s) | FAIL: no 2x |

All variants use `AGENT_VLLM_EXTRA_ENGINE_ARGS_JSON` pass-through. No chunked prefill variant also required `max_num_batched_tokens: 65536` to satisfy vLLM's `max_num_batched_tokens >= max_model_len` constraint when chunked prefill is disabled.

Prefix cache hit rate remained stable at ~94% across all variants and all step boundaries. No semantic/training errors in any variant.

---

## 3. Step 0 reference (zero-delta LoRA, all variants)

| Variant | step0 p50 | step0 time/comp_tok | step0 peak gen tok/s |
|---|---:|---:|---:|
| baseline | 5.41s | 0.0367s | ~1263 |
| enforce_eager | 11.37s | 0.0820s | ~712 |
| no_chunked_prefill | 5.53s | 0.0374s | ~1255 |
| no_cudagraph_specialize_lora | 5.42s | 0.0366s | ~1068 |

Step 0 confirms: enforce_eager hurts step-0 (zero-delta) throughput by ~2x as expected (disables cudagraph/torch.compile), while no_chunked_prefill and no_cudagraph_specialize_lora preserve step-0 performance. The step0-to-step1 regression (6x) is present in all variants.

---

## 4. vLLM warnings / notes

All variants:
- `WARNING [argparse_utils.py] Found duplicate keys --enable-lora` (ART sets enable_lora internally; our pass-through also includes it via max_lora_rank context; harmless)
- `WARNING [utils.py:267] Using default LoRA kernel configs` (vLLM uses default Triton LoRA kernels)

Variant-specific:
- **enforce_eager**: `WARNING [vllm.py:942] Enforce eager set, disabling torch.compile and CUDAGraphs. This is equivalent to setting -cc.mode=none -cc.cudagraph_mode=none`
- **no_chunked_prefill**: `WARNING [arg_utils.py:2306] This model does not officially support disabling chunked prefill. Disabling this manually may cause the engine to crash or produce incorrect outputs.` (ran successfully despite warning)
- **no_cudagraph_specialize_lora**: accepted silently; compilation_config with `cudagraph_specialize_lora: false` was honored by vLLM without error

No Triton JIT compilation warnings for `_lora_shrink_kernel` were observed in this run (unlike the prior instrumentation run). The prior verdict's mention of a Triton JIT warning may have been from an earlier vLLM startup phase not captured in the log tail.

---

## 5. Analysis

The 6x step0-to-step1 LoRA serving regression is **not caused by**:
1. **CUDA graph specialization** (`cudagraph_specialize_lora`): disabling it gave only +11% (275 vs 247 tok/s). The regression persists.
2. **Chunked prefill**: disabling it gave only +6% (262 vs 247 tok/s). The regression persists.
3. **Eager mode / torch.compile overhead**: forcing eager gave only +3% (254 vs 247 tok/s) on step 1, while hurting step 0 by 2x. The regression persists.

The regression is consistent at ~240-275 tok/s across all config variants for non-zero LoRA adapters at rank 128, versus ~1263 tok/s for the zero-delta initial adapter. The bottleneck is in the LoRA kernel computation path itself (Triton JIT LoRA kernels with non-zero delta at r=128), not in graph compilation, prefill scheduling, or eager/graph mode selection.

The marginal improvements (3-11%) across variants are within noise / minor scheduling differences and do not meet the >=2x threshold.

---

## 6. Decision

```
NO CHEAP FIX — discard branch; run strict 4B GRPO baseline as-is.
```

No env/config-level vLLM serving variant improves step1+ non-zero LoRA gen tok/s by >=2x. The regression is in the LoRA kernel path (Triton JIT LoRA kernels at r=128 with non-zero delta), which is beyond the scope of cheap serving-config fixes. Per handoff hard-stop rules, this branch is terminated.

Per handoff §5.3, proceed with:
- Run strict 4B GRPO baseline as-is (~8 min/step), or
- Evaluate separately whether wall budget requires async PipelineTrainer research.

---

## 7. Artifacts

| Variant | RUN_DIR | config.env | agent_vllm_server.log |
|---|---|---|---|
| baseline | `/root/autodl-tmp/runs/lora_triage_base` | yes | yes |
| enforce_eager | `/root/autodl-tmp/runs/lora_triage_eager` | yes | yes |
| no_chunked_prefill | `/root/autodl-tmp/runs/lora_triage_nochunk2` | yes | yes |
| no_cudagraph_specialize_lora | `/root/autodl-tmp/runs/lora_triage_nocgspec` | yes | yes |

All runs completed with `status: train_completed` in summary.json. No rollout/reward/trainer/sampler code was touched. The only code change is Role A's `AGENT_VLLM_EXTRA_ENGINE_ARGS_JSON` pass-through.
