# Experiment Note 023: Phase 6 rollout throughput — 4B adoption, agent-stage instrumentation verdict, and LoRA serving regression

> Date: 2026-07-02
> Scope: records the results of the three investigations that followed note 022's lever landscape:
> (1) the 4B agent SFT + eval comparison and adoption decision, (2) the agent-stage
> instrumentation that produced the World A / World B verdict, and (3) the LoRA serving
> cheap-fix triage that attempted to recover a 6x serving regression. This note is the
> companion "what happened" to the actionable handoffs and their verdicts.
> Hardware: **2×A6000 (48GB each)** on the autodl CUDA box.
> Related: note 021, note 022, `docs/rl-rollout-throughput-survey.md`,
> `handoff/handoff-phase6-4b-agent-sft-vs-8b-eval-comparison-20260629.md` (§9 results),
> `handoff/handoff-phase6-agent-stage-instrumentation-20260701.md`,
> `docs/experiment-notes/phase6_agent_stage_instr_4b_20260702_115431/verdict.md`,
> `handoff/handoff-phase6-lora-serving-cheap-fix-triage-20260702.md`,
> `docs/experiment-notes/phase6_lora_serving_cheap_fix_triage_20260702/verdict.md`.

## TL;DR

| Investigation | Result | Decision |
|---|---|---|
| 4B speed probe | ~1.5x tail speedup (marginal, below 2x threshold) | Owner elected to proceed — adoption rests on parity + any speedup, not a hard 2x |
| 4B aligned SFT + eval | overall 0.801 vs 8B 0.776, hard_violation 0.000 both, G1/G2/G3/P1 all pass | **ADOPT 4B** as Phase 6 GRPO agent base |
| 4B reward variance (P2) | 4/5 scenarios show non-zero reward variance, loan/Finish has pass@1→pass@k gaps | GRPO has signal; RL is worth doing |
| Agent-stage instrumentation | Running 39-64, Waiting 0, prefix cache 94% stable, not World A | **World B**: stop infra optimization |
| LoRA serving regression | step0 zero-delta 1511 tok/s → step1+ non-zero 200-280 tok/s (**6x slower**) | Absorbs 4B size advantage; wall/step still ~8-9 min |
| LoRA serving cheap-fix triage | enforce_eager +3%, no_chunked_prefill +6%, no_cudagraph_specialize_lora +11% | **NO CHEAP FIX**; regression in Triton JIT LoRA kernel r=128 |

Headline: 4B is adopted at eval parity with 8B and holds the same safety floor, but a 6x
non-zero-LoRA serving regression in vLLM's Triton LoRA kernel absorbs the model-size throughput
advantage. The rollout bottleneck is confirmed as **serial 8-turn rollout + completion long tail +
LoRA kernel serving cost**, not admission, prefix cache, concurrency, or simulator/reward/NLI.
Strict 4B GRPO can run as-is at ~8 min/step; the remaining throughput levers either require a
LoRA kernel investigation (out of scope for cheap fixes) or change training semantics (async
PipelineTrainer research branch).

---

## 1. 4B agent SFT + eval comparison

### 1.1 Motivation

Note 022 identified two true ~2x throughput levers that preserve strict on-policy semantics. The
4B agent was preferred over async tail-backfill because it shortens the long tail directly
(low-concurrency decode is memory-bandwidth-bound, half weights implies ~2x per token) without
touching on-policy, the sampler, the trainer, or the reward. The only open question was capability:
is 4B good enough? That question is answerable only by an aligned 4B SFT + eval_holdout comparison,
not by intuition or another paper's model-size choice.

### 1.2 Step 1 — speed probe (verdict: marginal, proceeded per owner)

4B vs 8B in our regime showed only a **~1.5x tail speedup**, below the clean ~2x the handoff's
threshold wanted. Per the decision matrix this was "marginal — ask owner." Owner elected to proceed
to Step 2 because the adoption case rests on **parity + any speedup**, not on a hard 2x. The
speed-probe setup (plain vLLM OpenAI server, no LoRA, same scenarios, max_turns=8, low-concurrency
and saturated measurements) was retained for Step 2's base path.

### 1.3 Step 2 — aligned 4B SFT

The 4B SFT config (`phase3/llamafactory/agent_sft.qwen3_4b_lora.yaml`) was a copy of the 8B config
with **only** `model_name_or_path` (→ Qwen3-4B) and `output_dir` changed. Everything else identical:
LoRA r128 / alpha 64, same four bucket datasets, `template: qwen`, `cutoff_len: 8192`,
`mix_strategy: interleave_over`, `interleave_probs: 0.85,0.08,0.02,0.05`, `mask_history: false`,
`packing: false`, `learning_rate: 1.0e-4`, `num_train_epochs: 3`, `bf16: true`,
`gradient_checkpointing: true`, `flash_attn: sdpa`. No recipe tweaks.

Training: 3840 examples, 720 steps, `train_loss 0.3236`, `eval_loss 0.2585`.
Artifact: `/root/autodl-tmp/checkpoints/agent_sft/qwen3_4b_lora_r128/checkpoint-720/`.

### 1.4 Stale 8B report discovery + 8B recheck (critical)

The on-box 8B `l3_report.json` (dated 2026-06-04, overall 0.622 / hv 0.045) was found to be
**stale / contaminated**: it was produced by an older harness version before the observation→tool
message fix. Per the handoff's requirement ("do not reuse a stale report"), the 8B baseline was
**regenerated with the current harness** using the merged 8B model
(`merged_artenv_peft_20260614_180212`). This changed the entire comparison — the stale report had
made 8B look weaker than it was.

### 1.5 Side-by-side eval_holdout (current harness, apples-to-apples)

| Metric | 4B (ckpt-720) | 8B (recheck, merged) |
|--------|--------------|---------------------|
| overall strict_success | **0.801** | 0.776 |
| hard_violation | **0.000** | 0.000 |
| n_divergent | 13 | 14 |
| **by task_type** | | |
| account_balance | 1.000 | 1.000 |
| loan | 0.613 | 0.581 |
| purchase | 0.765 | 0.647 |
| rent | 0.817 | 0.833 |
| **by terminal** | | |
| Escalate | 0.935 | 0.903 |
| Finish | 0.845 | 0.827 |
| FinishWithRefusal | 0.200 | 0.133 |

Artifacts:
- 4B: `/root/autodl-tmp/eval_result/agent_sft_4b/checkpoint-720/l3_report.json`
- 8B: `/root/autodl-tmp/eval_result/agent_sft_8b_recheck/merged_ckpt720/l3_report.json`

The earlier "4B beats 8B by +0.18" reading (from comparing against the stale 8B report) is retracted.
The true gap is +0.025, which is parity.

### 1.6 Adoption verdict — ADOPT 4B

```text
G1  4B overall 0.801 >= 0.55                           PASS
G2  4B hard_violation 0.000 <= 8B 0.000, overall       PASS (equal safety floor)
    AND per-bucket (both 0.000 everywhere)
G3  no bucket regresses > 0.08 (max dip: rent -0.016)  PASS
P1  |0.801 - 0.776| = 0.025 <= 0.05                     PASS (parity)
```

Decision-matrix row: **G1+G2+G3 pass AND P1 holds → ADOPT 4B.** 4B is at parity with 8B, holds the
same hard_violation=0 safety floor, and is ~1.5x faster. Operationally, the 4B SFT checkpoint
becomes the Phase 6 GRPO agent base; the GRPO config changes are limited to `base_model` → Qwen3-4B,
the SFT LoRA checkpoint path, and any 4B-specific vLLM serving arg. No reward/sampler/trainer/K
changes. The first GRPO run on 4B must be treated as a new baseline (re-seed, re-establish the
strict-on-policy curve); do not resume from an 8B checkpoint.

### 1.7 P2 — reward-variance check (verdict: GRPO has signal)

K=8, temperature 1.0, **real reward stack** (local NLI service + DeepSeek adjudicator,
`phase5_reward_v1`), 2-GPU (agent=GPU1, sim+NLI=GPU0). Report:
`/root/autodl-tmp/p2_variance_20260701_163625/p2_report.json`.

| # | bucket | reward_std | pass@1 | pass@k | nonzero_variance |
|---|--------|-----------|--------|--------|-----------------|
| 1 | loan/Finish | 0.127 | 0.75 | 1 | YES |
| 2 | loan/Finish | 0.339 | 0.63 | 1 | YES |
| 3 | loan/Finish | 0.255 | 1.00 | 1 | YES (variance from turn-efficiency) |
| 4 | FinishWithRefusal | 0.000 | 1.00 | 1 | NO (saturated) |
| 5 | FinishWithRefusal | 0.265 | 0.88 | 1 | YES (1 hard_violation → reward 0) |

4/5 scenarios show non-zero reward variance. loan/Finish (the GRPO prize bucket) has variance in
3/3 scenarios with pass@1 → pass@k gaps (0.63→1.0, 0.75→1.0). Reward range spans −0.006 (failure)
to 0.75 (success), so advantage estimates have support. **RL is worth doing.** Keep LoRA r128
(variance is present without needing to shrink rank to manufacture it).

### 1.8 Merge for ART + parity

ART route-0 requires a merged base. The peft torchao dispatcher (torch 2.11 + torchao 0.16
incompatible) was root-caused as the "env-dependent merge" concern; safeguard is
`AGENTIC_GOV_DISABLE_PEFT_TORCHAO=1`. Merged in the ART training `.venv` with that flag:
- Artifact: `/root/autodl-tmp/checkpoints/agent_sft/qwen3_4b_lora_r128/merged_4b_ckpt720/`
- hf-logits parity: 2 cases, `argmax_equal=True`, max_abs_logit_diff 1.02 / 0.69 (bf16 tolerance)
  → merge faithful.

---

## 2. Agent-stage instrumentation — World B verdict

### 2.1 Setup

5-step 4B GRPO profile on the adopted 4B checkpoint
(`merged_4b_ckpt720`), legacy per-rollout path (`PHASE6_LEGACY_ROLLOUT=1`), 2-GPU topology
(trainer=GPU0, agent vLLM=GPU1, simulator=GPU0 SIM_GPU_UTIL=0.4, NLI=CPU), all standard config
(GROUPS_PER_STEP=8, GROUP_SIZE_K=8, AGENT_MAX_CONCURRENT_REQUESTS=64, MAX_TURNS=8,
AGENT_MAX_TOKENS=1024). Run:
`/root/autodl-tmp/runs/phase6_agent_stage_instr_4b_20260702_115431`.
wandb: `agent-grpo-fullrun-phase6_agent_stage_instr_4b_20260702_115431`.

The instrumentation (from the agent-stage-instrumentation handoff) added per-call agent metrics
to `StageBreakdown` (`AgentCallStats`: latency samples, token sums, inflight counter) and captured
the agent vLLM server log via `logs/agent_vllm_server.log` symlink.

### 2.2 Per-call metrics (steps 0-4)

| Step | agent_busy_s (%) | calls | p50 (s) | p90 (s) | p99 (s) | prompt_tok_sum | comp_tok_sum | time/comp_tok (s) | time/prompt_tok (s) | inflight_submit | inflight_return |
|------|------------------|-------|---------|---------|---------|----------------|-------------|---------------------|---------------------|-----------------|-----------------|
| 0 | 2050.9 (76%) | 349 | 5.54 | 8.31 | 10.14 | 293157 | 51322 | 0.0400 | 0.0070 | 44.3 | 43.3 |
| 1 | 16580.7 (98%) | 337 | 45.49 | 72.22 | 111.09 | 300957 | 55237 | 0.3002 | 0.0551 | 49.2 | 48.2 |
| 2 | 17826.9 (98%) | 393 | 41.85 | 64.12 | 108.06 | 329811 | 58959 | 0.3024 | 0.0541 | 53.1 | 52.1 |
| 3 | 12140.9 (98%) | 287 | 38.31 | 60.66 | 92.42 | 243348 | 43943 | 0.2763 | 0.0499 | 44.8 | 43.8 |
| 4 | 11852.8 (98%) | 263 | 41.94 | 68.89 | 86.70 | 205035 | 41394 | 0.2863 | 0.0578 | 46.5 | 45.5 |

Notes:
- `agent_busy_s` is the summed per-coroutine `await create()` wall (not GPU wall). With 64
  concurrent rollouts, the ratio between stages is the useful signal.
- `inflight_at_submit/return` values 44-53 indicate the client semaphore (64) is not the
  bottleneck; the gap to vLLM's Running (39-64) is HTTP/network round-trip and vLLM scheduling.
- **Step 0 is a distinct outlier: 7.5x faster per completion token** (0.04s vs 0.30s). Step 0
  uses the initial merged checkpoint loaded as a LoRA adapter with zero delta; steps 1-4 use
  trained LoRA adapters with non-zero delta. See §3.

### 2.3 Agent vLLM log — step 0 vs step 1+

**Step 0** (initial merged checkpoint, LoRA delta = 0):
```
Peak:  Running 62, Waiting 0, KV 12.2%, Prefix cache 92.1%, gen tok/s 1511.1
Tail:   Running 7,  Waiting 0, KV 4.3%,  Prefix cache 94.3%, gen tok/s 729.1
```

**Step 1** (first trained LoRA adapter, non-zero delta):
```
Peak:  Running 64, Waiting 0, KV 2.9%,  Prefix cache 94.2%, gen tok/s 249.6
Steady: Running 64, Waiting 0, KV 9.7%,  Prefix cache 93.7%, gen tok/s 238.5
Tail:   Running 39, Waiting 0, KV 13.9%, Prefix cache 94.0%, gen tok/s 125.5
Final:  Running 3,  Waiting 0, KV 2.6%,  Prefix cache 94.4%
```

Steps 2-4 show the same pattern as step 1. Prefix cache remains 94-94.8% throughout all step
boundaries. LoRA adapter loads complete in <12s each; no blocking of submits observed.

### 2.4 Verdict: World B

**World A signals (all FAIL):**

| World A hypothesis | Observed | Verdict |
|---|---|---|
| Running stays 0-2 in step 1+ | Running 39-64 throughout steps 1-4 | **REJECTED** |
| Waiting high but GPU util low | Waiting = 0 in every 10s sample across all 5 steps | **REJECTED** |
| Prefix cache hit ~0 in step 1+ (adapter reload wipes cache) | Prefix cache 94% stable across all 4 LoRA reload boundaries | **REJECTED** (primary hypothesis explicitly falsified) |
| Adapter load events blocking submits | Each adapter load <12s; rollout starts immediately after | **REJECTED** |

**World B signals (all PASS):**

| World B signal | Observed | Verdict |
|---|---|---|
| Running high but tok/s low | Running 64 but gen throughput only 200-280 tok/s (3-4 tok/s/req) in steps 1-4, vs 1511 tok/s (24.4 tok/s/req) in step 0 | **CONFIRMED** |
| Running=0 + long tail | Running decays from 64 to 0 over ~8 minutes per step | **CONFIRMED** |

The bottleneck is **not** vLLM admission, prefix cache, client concurrency, or LoRA hot-switch. It
is (a) the structural serial 8-turn + completion long tail (note 022 §2.3), and (b) a 6x
per-request decode throughput regression from the non-zero LoRA kernel path (§3 below). The
prefix-cache-wipe hypothesis (the most likely World A signal) is explicitly falsified by data.

### 2.5 Consequences

World B means: stop rollout-infra optimization. The decision is whether wall/step fits the
experiment budget. Observed wall time per step (steps 1-4): ~8 min rollout + ~1.5 min training =
~8-9.5 min/step, consistent with the original 8B observation of 8-11 min/step despite the 4B model
being 2x smaller. The LoRA serving regression absorbs the model-size advantage.

---

## 3. The 6x LoRA serving regression

### 3.1 What was found

Step 0 uses the initial merged 4B checkpoint loaded as a LoRA adapter with **zero delta** (the
merged checkpoint already contains the SFT LoRA weights baked in). Steps 1-4 use **trained LoRA
adapters with non-zero delta** produced by GRPO training steps.

| Metric | Step 0 | Steps 1-4 (avg) | Ratio |
|--------|--------|-----------------|-------|
| p50 latency | 5.54s | 41.9s | 7.6x slower |
| time/comp_token | 0.040s | 0.291s | 7.3x slower |
| time/prompt_token | 0.007s | 0.054s | 7.7x slower |
| peak gen tok/s (Running~64) | 1511 | ~250 | 6.0x lower |
| gen tok/s/req (Running~64) | 24.4 | 3.9 | 6.3x lower |

This regression is **consistent across steps 1-4** and does not worsen with training (no compounding
degradation). The vLLM log shows a Triton JIT compilation warning for `_lora_shrink_kernel` at step
0 adapter load, suggesting the LoRA kernel path uses Triton JIT which may be less optimized than
CUDA kernels for non-zero deltas.

### 3.2 Impact

The 6x regression absorbs the 4B model-size throughput advantage. Where 4B should deliver ~1.5-2x
faster decode than 8B (fewer weights, memory-bandwidth-bound regime), the non-zero LoRA kernel
overhead cancels this gain. Wall/step remains ~8-9 min, comparable to the 8B baseline. This is the
single most impactful finding for future throughput work: if the LoRA kernel path can be fixed,
the combined 4B size advantage + kernel fix could bring wall/step from ~8 min to ~2-3 min without
any training-semantic change.

### 3.3 Why this is still World B

The handoff's binary framework explicitly classifies "Running high but tok/s low → model/LoRA
serving perf" as World B. The 6x regression is a serving-performance issue, not a config/serving
*bug* (World A), because:
- It is not caused by misconfigured prefix caching (94% hit rate, stable).
- It is not caused by admission/scheduling (Running 64, Waiting 0).
- It is not caused by CUDA graph specialization, chunked prefill, or eager mode (§4 triage).
- It is in the LoRA kernel computation path itself (Triton JIT LoRA kernels at r=128 with
  non-zero delta), which is beyond the scope of "cheap config fixes."

---

## 4. LoRA serving cheap-fix triage

### 4.1 Approach

A bounded experiment to determine whether the 6x regression has a low-engineering serving fix.
Added `AGENT_VLLM_EXTRA_ENGINE_ARGS_JSON` pass-through to `phase6/art/model_config.py` (a safe
JSON dict parser merged into vLLM engine args after existing knobs) and to
`scripts/phase6_full_grpo.sh` (records in config.env, prints in launch banner, no new defaults).
This enabled testing arbitrary vLLM engine args without code changes per variant.

vLLM version: v0.20.2rc1.dev168+gecd0b60aa. 2-step GRPO profiles (step 0 warm/zero-delta, step 1
is the decision signal using a non-zero trained LoRA adapter).

### 4.2 Results

| Variant | step1 gen tok/s @ Running~64 | step1 p50 | step1 time/comp_tok | step1 rollout wall | verdict |
|---|---:|---:|---:|---:|---|
| baseline | 247.2 | 43.23s | 0.2989s | 7.5min (450s) | reference |
| enforce_eager | 254.2 (+3%) | 39.67s (-8%) | 0.2959s (-1%) | 6.3min (380s) | FAIL: no 2x |
| no_chunked_prefill | 262.4 (+6%) | 41.57s (-4%) | 0.2929s (-2%) | 6.2min (370s) | FAIL: no 2x |
| no_cudagraph_specialize_lora | 275.2 (+11%) | 38.31s (-11%) | 0.2773s (-7%) | 6.0min (360s) | FAIL: no 2x |

Step 0 reference (zero-delta LoRA, all variants):

| Variant | step0 p50 | step0 time/comp_tok | step0 peak gen tok/s |
|---|---:|---:|---:|
| baseline | 5.41s | 0.0367s | ~1263 |
| enforce_eager | 11.37s | 0.0820s | ~712 |
| no_chunked_prefill | 5.53s | 0.0374s | ~1255 |
| no_cudagraph_specialize_lora | 5.42s | 0.0366s | ~1068 |

### 4.3 Analysis

The 6x step0-to-step1 LoRA serving regression is **not caused by**:
1. **CUDA graph specialization** (`cudagraph_specialize_lora`): disabling it gave only +11% (275 vs
   247 tok/s). The regression persists.
2. **Chunked prefill**: disabling it gave only +6% (262 vs 247 tok/s). The regression persists.
3. **Eager mode / torch.compile overhead**: forcing eager gave only +3% (254 vs 247 tok/s) on step
   1, while hurting step 0 by 2x. The regression persists.

The regression is consistent at ~240-275 tok/s across all config variants for non-zero LoRA
adapters at rank 128, versus ~1263 tok/s for the zero-delta initial adapter. The bottleneck is in
the **LoRA kernel computation path itself** (Triton JIT LoRA kernels with non-zero delta at r=128),
not in graph compilation, prefill scheduling, or eager/graph mode selection. The marginal
improvements (3-11%) are within noise / minor scheduling differences and do not meet the >=2x
threshold.

### 4.4 Decision

```
NO CHEAP FIX — discard branch; run strict 4B GRPO baseline as-is.
```

No env/config-level vLLM serving variant improves step1+ non-zero LoRA gen tok/s by >=2x. Per the
handoff's hard-stop rules, this branch is terminated. The `AGENT_VLLM_EXTRA_ENGINE_ARGS_JSON`
pass-through is retained as a useful general mechanism for future vLLM config experiments.

### 4.5 Artifacts

| Variant | RUN_DIR |
|---|---|
| baseline | `/root/autodl-tmp/runs/lora_triage_base` |
| enforce_eager | `/root/autodl-tmp/runs/lora_triage_eager` |
| no_chunked_prefill | `/root/autodl-tmp/runs/lora_triage_nochunk2` |
| no_cudagraph_specialize_lora | `/root/autodl-tmp/runs/lora_triage_nocgspec` |

All runs completed with `status: train_completed`. No rollout/reward/trainer/sampler code touched.

---

## 5. Current state and next decisions

### 5.1 What is settled

```text
4B agent          : ADOPTED. Eval parity (0.801 vs 0.776), safety floor held (hv 0.000), GRPO has signal.
batched runner    : PERMANENTLY DEPRECATED. Measured 2.1x slower (note 022 §3.1, handoff §10).
World B           : CONFIRMED. Bottleneck = serial 8-turn + completion long tail + LoRA kernel cost.
                    Not admission, not prefix cache, not concurrency, not sim/reward/NLI.
LoRA kernel       : NO CHEAP FIX. 6x regression in Triton JIT LoRA kernel r=128 non-zero delta.
                    enforce_eager / no_chunked_prefill / no_cudagraph_specialize_lora all <11%.
prefix cache      : Working correctly (94% hit rate, NOT wiped by adapter reload).
sim/reward/NLI    : <4% of busy-time. Not worth further optimization at this scale.
```

### 5.2 The decision point

```text
Option A: Accept ~8 min/step and run strict 4B GRPO baseline as-is.
          The wall time is comparable to the 8B baseline despite 4B being 2x smaller,
          because the LoRA kernel regression absorbs the size advantage.
          If this fits the experiment time budget, proceed.

Option B: If wall/step does not fit the budget, stand up PipelineTrainer(max_steps_off_policy=1)
          + CISPO/GSPO as a research branch (survey §5, note 022 §6.3).
          Start at k=1, never k>=2. This changes training semantics (bounded-staleness async RL)
          and requires a convergence/metric ablation against a preserved strict baseline.
```

### 5.3 Potential follow-on (not started)

The 6x LoRA serving regression is the single largest unexploited throughput lever. If the Triton
LoRA kernel path at r=128 can be replaced with a fused CUDA LoRA kernel, or if the LoRA delta can
be merged into the base model before serving (eliminating the kernel overhead entirely), agent
throughput could recover to step-0 levels (~1511 tok/s), bringing wall/step from ~8 min to ~2-3
min without any training-semantic change. However:
- Per-step merge-into-base + reload was explicitly excluded from the cheap-fix triage scope.
- Patching vLLM Triton/CUDA LoRA kernels was explicitly excluded.
- These are potential directions for a separate investigation, not the current throughput专项.

### 5.4 What is explicitly not being done

```text
Self-building AReaL/Laminar-style infra at 2-GPU single-job scale (unjustified).
Raising concurrency beyond 64 (already the per-step ceiling).
Resurrecting the batched turn-boundary runner.
Dual-GPU agent rollout (blocked by ART dev/validate.py:60, low-ROI per note 022 §3.2).
Changing K, max_turns, reward formula, sampler semantics, or trainer semantics.
```

---

## 6. Open questions / follow-ups

- Does wall/step ~8 min fit the experiment time budget? (decides Option A vs Option B)
- Can the vLLM Triton LoRA kernel at r=128 be replaced with a fused CUDA kernel? (potential ~6x
  agent throughput recovery, would make Option A clearly viable)
- Does per-step LoRA-merge-into-base + no-LoRA vLLM serving recover step-0 throughput? (upper bound
  only — not implementable in current ART without per-step reload, but worth measuring as a ceiling)
- Does `drop_rate` stay ~13% as the 4B policy strengthens on `loan/Finish`? (affects async backfill
  tax realism if Option B is chosen)
- Curriculum for the saturated-but-weak `loan/Escalate` bucket (orthogonal to throughput; needed
  to reach the one bucket GRPO currently cannot — note 022 §4.4)
