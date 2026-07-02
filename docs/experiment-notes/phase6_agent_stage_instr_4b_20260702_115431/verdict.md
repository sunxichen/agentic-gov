# Verdict: Phase 6 agent-stage instrumentation (4B, World A vs World B)

> Date: 2026-07-02
> Role: Role B (CUDA-server agent)
> Handoff: handoff/handoff-phase6-agent-stage-instrumentation-20260701.md
> Decision rule: handoff/handoff-phase6-grpo-rollout-throughput-optimization-20260625.md §11.3

---

## 1. Run provenance

| Field | Value |
|-------|-------|
| RUN_DIR | `/root/autodl-tmp/runs/phase6_agent_stage_instr_4b_20260702_115431` |
| Role A code | Instrumentation already in tree (no git repo on box; code verified by grep: `AgentCallStats`, `agent_vllm_server.log` symlink, per-call wrapper in `rollout.py`) |
| MERGED_AGENT | `/root/autodl-tmp/checkpoints/agent_sft/qwen3_4b_lora_r128/merged_4b_ckpt720` |
| Steps run | 5 (step 0 through step 4) |
| GPU topology | 2x A6000 (48GB). Trainer=GPU0, agent vLLM=GPU1, simulator=GPU0 (SIM_GPU_UTIL=0.4), NLI=CPU |
| PHASE6_LEGACY_ROLLOUT | 1 |
| PHASE6_STAGE_BREAKDOWN | on (default) |
| GROUPS_PER_STEP | 8 |
| GROUP_SIZE_K | 8 |
| AGENT_MAX_CONCURRENT_REQUESTS | 64 |
| MAX_TURNS | 8 |
| AGENT_MAX_TOKENS | 1024 |
| Adjudicator | on (DeepSeek, 323 live calls, 0 failures) |
| chat_template | no-thinking (LLaMA-Factory `template: qwen`, verified) |
| wandb run | https://wandb.ai/sunxichen-personal/agentic-gov-phase6-grpo/runs/agent-grpo-fullrun-phase6_agent_stage_instr_4b_20260702_115431 |

---

## 2. Agent vLLM log excerpts

### Step 0 (initial merged checkpoint, LoRA delta = 0)

Adapter loaded at 11:57:44 (`@0` from `checkpoints/0000`). Rollout 11:57:55 to 11:58:55 (~60s vLLM active).

Peak (11:58:05):
```
Avg prompt throughput: 675.5 tokens/s, Avg generation throughput: 1511.1 tokens/s,
Running: 62 reqs, Waiting: 0 reqs, GPU KV cache usage: 12.2%, Prefix cache hit rate: 92.1%
```

Tail (11:58:35):
```
Avg prompt throughput: 133.5 tokens/s, Avg generation throughput: 729.1 tokens/s,
Running: 7 reqs, Waiting: 0 reqs, GPU KV cache usage: 4.3%, Prefix cache hit rate: 94.3%
```

Idle (11:58:55):
```
Running: 0 reqs, Waiting: 0 reqs, GPU KV cache usage: 0.0%, Prefix cache hit rate: 94.3%
```

### Step 1 (first trained LoRA adapter, non-zero delta)

Adapter loaded at 12:00:03 (`@1` from `checkpoints/0001`). Rollout 12:00:15 to 12:08:25 (~8 min vLLM active).

Peak (12:00:25):
```
Avg prompt throughput: 0.0 tokens/s, Avg generation throughput: 249.6 tokens/s,
Running: 64 reqs, Waiting: 0 reqs, GPU KV cache usage: 2.9%, Prefix cache hit rate: 94.2%
```

Steady-state (12:01:15):
```
Avg prompt throughput: 144.6 tokens/s, Avg generation throughput: 238.5 tokens/s,
Running: 64 reqs, Waiting: 0 reqs, GPU KV cache usage: 9.7%, Prefix cache hit rate: 93.7%
```

Long-tail decay (12:03:15):
```
Avg prompt throughput: 36.4 tokens/s, Avg generation throughput: 125.5 tokens/s,
Running: 39 reqs, Waiting: 0 reqs, GPU KV cache usage: 13.9%, Prefix cache hit rate: 94.0%
```

Final tail (12:07:45):
```
Running: 3 reqs, Waiting: 0 reqs, GPU KV cache usage: 2.6%, Prefix cache hit rate: 94.4%
```

### Step 2 (second trained LoRA adapter)

Adapter loaded at 12:09:23 (`@2`). Same pattern: Running peaks at 64, gen throughput 250-280 tok/s, decays to 0 over ~8 min. Prefix cache stable at 94%.

### Step 3 + Step 4

Adapters `@3` (12:18:56) and `@4` (12:28:39). Same pattern as step 1-2. Prefix cache 94.4-94.8% throughout.

### LoRA adapter load events (all step boundaries)

```
11:57:44  Loaded @0  checkpoints/0000  (step 0)
12:00:03  Loaded @1  checkpoints/0001  (step 1)
12:09:23  Loaded @2  checkpoints/0002  (step 2)
12:18:56  Loaded @3  checkpoints/0003  (step 3)
12:28:39  Loaded @4  checkpoints/0004  (step 4)
```

Adapter loads complete in <12s each. No blocking of submits observed. Prefix cache hit rate does NOT drop to ~0 after any reload (stays 94%).

---

## 3. Per-call metrics table

| Step | agent_busy_s (%) | total_busy_s | calls | p50 (s) | p90 (s) | p99 (s) | prompt_tok_sum | comp_tok_sum | time/comp_tok (s) | time/prompt_tok (s) | inflight_submit | inflight_return |
|------|------------------|-------------|-------|---------|---------|---------|----------------|-------------|---------------------|---------------------|-----------------|-----------------|
| 0    | 2050.9 (76%)     | 2694.5      | 349   | 5.54    | 8.31    | 10.14   | 293157         | 51322       | 0.0400              | 0.0070              | 44.3            | 43.3            |
| 1    | 16580.7 (98%)    | 16861.8     | 337   | 45.49   | 72.22   | 111.09  | 300957         | 55237       | 0.3002              | 0.0551              | 49.2            | 48.2            |
| 2    | 17826.9 (98%)    | 18141.3     | 393   | 41.85   | 64.12   | 108.06  | 329811         | 58959       | 0.3024              | 0.0541              | 53.1            | 52.1            |
| 3    | 12140.9 (98%)    | 12385.5     | 287   | 38.31   | 60.66   | 92.42   | 243348         | 43943       | 0.2763              | 0.0499              | 44.8            | 43.8            |
| 4    | 11852.8 (98%)    | 12118.7     | 263   | 41.94   | 68.89   | 86.70   | 205035         | 41394       | 0.2863              | 0.0578              | 46.5            | 45.5            |

Notes:
- `agent_busy_s` is the summed per-coroutine `await create()` wall (not GPU wall). With 64 concurrent rollouts, the ratio between stages is the useful signal, not absolute total vs wall.
- `inflight_at_submit/return` is the mean live agent coroutine count at call submit/return. Values 44-53 indicate the client semaphore (64) is not the bottleneck; the gap to vLLM's Running (39-64) is HTTP/network round-trip and vLLM scheduling.
- Step 0 is a distinct outlier: 7.5x faster per completion token (0.04s vs 0.30s). Step 0 uses the initial merged checkpoint loaded as a LoRA adapter with zero delta; steps 1-4 use trained LoRA adapters with non-zero delta. See §5.

---

## 4. Verdict: World B

**World B - fundamental serial + tail (NOT worth deep infra at 2-GPU scale).**

### Deciding signal (quoted)

> Step 1+: `Running: 64 reqs, Waiting: 0 reqs, Prefix cache hit rate: 94.2%, Avg generation throughput: 249.6 tokens/s`
> Step 0:  `Running: 62 reqs, Waiting: 0 reqs, Prefix cache hit rate: 92.1%, Avg generation throughput: 1511.1 tokens/s`

**World A signals (all FAIL):**
- Running stays 0-2 in step 1+ → NO. Running is 39-64 throughout steps 1-4.
- Waiting high but GPU util low → NO. Waiting is 0 in every 10s sample across all 5 steps.
- Prefix cache hit rate ~0 in step 1+ → NO. Prefix cache hit rate is 94% stable across all 4 LoRA reload boundaries. **The primary World A hypothesis (adapter reload wipes prefix cache) is explicitly rejected.**
- Adapter load events blocking submits → NO. Each adapter load completes in <12s; rollout starts immediately after.

**World B signals (all PASS):**
- Running high but tok/s low → YES. Running 64 but gen throughput only 200-280 tok/s (3-4 tok/s/req) in steps 1-4, vs 1511 tok/s (24.4 tok/s/req) in step 0. This matches "model/LoRA serving perf (borderline)".
- Running=0 + long tail → YES. Running decays from 64 to 0 over ~8 minutes per step. The completion long tail (structural multi-turn serial rollout) matches note 022 §2.3.

### Root structure confirmed

The 4B agent stage is 98% of rollout busy-time in steps 1-4. The agent GPU (GPU1) is fed (Running 39-64) but per-request decode throughput is 6x lower than step 0's initial-load burst. The completion long tail (64 trajectories start together, finish over ~8 min) is the structural cost of serial 8-turn rollout with completion skew. Prefix caching works correctly (94% hit rate), LoRA hot-switch does not wipe cache, and vLLM admission is not the bottleneck.

---

## 5. Additional finding: step 0 to step 1+ throughput regression (6-8x)

Step 0 uses the initial merged 4B checkpoint loaded as a LoRA adapter with zero delta (the merged checkpoint already contains the SFT LoRA weights baked in). Steps 1-4 use trained LoRA adapters with non-zero delta produced by GRPO training steps.

| Metric | Step 0 | Steps 1-4 (avg) | Ratio |
|--------|--------|-----------------|-------|
| p50 latency | 5.54s | 41.9s | 7.6x slower |
| time/comp_token | 0.040s | 0.291s | 7.3x slower |
| time/prompt_token | 0.007s | 0.054s | 7.7x slower |
| peak gen tok/s (Running~64) | 1511 | ~250 | 6.0x lower |
| gen tok/s/req (Running~64) | 24.4 | 3.9 | 6.3x lower |

This regression is consistent across steps 1-4 and does not worsen with training (no compounding degradation). The vLLM log shows a Triton JIT compilation warning for `_lora_shrink_kernel` at step 0 adapter load (11:57:51), suggesting the LoRA kernel path uses Triton JIT which may be less optimized than CUDA kernels for non-zero deltas.

Per the handoff's binary framework, "Running high but tok/s low → model/LoRA serving perf (borderline)" is classified as World B. However, this 6x regression is large enough that a future handoff could investigate whether:
1. The vLLM LoRA Triton kernel has a performance bug for non-zero adapters at r=128.
2. A fused CUDA LoRA kernel or a different `max_lora_rank` / LoRA serving config could recover step-0-level throughput.
3. Merging the LoRA delta into the base model before serving (instead of hot-switching adapters) would eliminate the kernel overhead.

This is recorded per handoff §5 ("record only, do not do here"). It does not change the World B verdict because the handoff explicitly classifies "model/LoRA serving perf" as World B.

---

## 6. Consequences (per handoff §5 / §12 ADR-interim)

World B means: stop infra optimization. The decision is whether wall/step fits the experiment budget.

**Observed wall time per step (steps 1-4):**
- Step 1: ~8 min rollout + ~1.5 min training = ~9.5 min
- Step 2: ~8.5 min rollout + ~1.5 min training = ~10 min
- Step 3: ~6 min rollout + ~1.5 min training = ~7.5 min
- Step 4: ~6 min rollout + ~1.5 min training = ~7.5 min

(Average ~8-9 min/step for steps 1-4, consistent with the original 8B note-022 observation of 8-11 min/step, despite the 4B model being 2x smaller. The LoRA serving regression absorbs the model-size advantage.)

Decision per handoff §5:
```
If wall/step fits the experiment budget → run strict 4B GRPO as-is (the §9.8 follow-on from the 4B SFT handoff).
If not → stand up PipelineTrainer(max_steps_off_policy=1) + CISPO/GSPO as a research branch (survey §5, note 022 §6.3). Start at k=1, never k>=2.
```

The §5 LoRA-kernel finding (6x regression) is a potential follow-on investigation that could recover ~6x agent throughput if the LoRA serving path is fixable, which would bring wall/step from ~8 min to ~2-3 min without any semantic change. This should be evaluated before committing to the PipelineTrainer research branch.

---

## 7. Artifacts

- `logs/agent_vllm_server.log` — full vLLM scheduler log (symlink to `.art/.../vllm-runtime.log`)
- `logs/sim_vllm_server.log` — simulator vLLM log (not created; sim server uses http backend with separate log)
- `config.env` — full run config
- `summary.json` — run summary (status: train_completed)
- `wandb/` — local wandb run dump (synced to https://wandb.ai/sunxichen-personal/agentic-gov-phase6-grpo/runs/agent-grpo-fullrun-phase6_agent_stage_instr_4b_20260702_115431)
- `adjudicator_cache.json` — 323 cached adjudicator results
- Per-step stage summary lines in launch log (grep `\[step [0-9]+\] rollout stage`)
