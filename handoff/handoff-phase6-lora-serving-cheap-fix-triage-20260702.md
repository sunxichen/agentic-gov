# Handoff: Phase 6 4B LoRA-serving cheap-fix triage

> Date: 2026-07-02  
> Owner: Role A dev-machine agent + Role B CUDA-server agent  
> Status: proposed / bounded experiment  
> Scope: determine whether the observed step0 → step1+ 4B agent serving regression has a **low-engineering serving fix**. This is not a new rollout-infra optimization campaign and not a per-step merge/reload implementation.

Related inputs:
- `handoff/handoff-phase6-agent-stage-instrumentation-20260701.md`
- `docs/experiment-notes/phase6_agent_stage_instr_4b_20260702_115431/verdict.md`
- `handoff/handoff-phase6-4b-agent-sft-vs-8b-eval-comparison-20260629.md` §9.8

---

## 0. Decision summary

The 4B agent-stage instrumentation verdict is **World B**: vLLM admission/prefix-cache/client concurrency are not the main bottleneck. Stop rollout-infra optimization.

However, the verdict also found a large serving anomaly:

```text
step 0 zero-delta LoRA / initial adapter: ~1511 gen tok/s
step 1+ non-zero trained LoRA adapters:  ~200-280 gen tok/s
regression: ~6x slower
```

This handoff is a bounded triage for **cheap** fixes only.

Allowed outcome:
```text
Find an env/config/version-level vLLM/ART serving fix that improves non-zero LoRA throughput >=2x.
```

Disallowed outcome:
```text
Implement per-step merge-LoRA-into-base + restart/reload no-LoRA vLLM serving.
```

If the only fast path is no-LoRA merged-base serving, record it as an upper bound and stop. Do not implement it in Phase 6 mainline.

---

## 1. Hard stop rules

Stop this branch immediately if any are true:

```text
No cheap variant improves step1+ non-zero LoRA gen tok/s by >=2x.
The only fast variant requires per-step full-model merge/reload.
The fix requires patching vLLM Triton/CUDA LoRA kernels.
The fix requires changing LoRA rank, SFT recipe, GRPO trainer, reward, sampler, K, max_turns, or rollout semantics.
The fix breaks ART Choice/logprob preservation.
```

Time budget:

```text
Role A code: <= half day
Role B CUDA experiments: <= half day to one day
```

This branch should be disposable. Merge only if a cheap serving fix is proven.

---

## 2. Why this needs code changes

Existing code exposes only:

```text
AGENT_VLLM_ENABLE_PREFIX_CACHING
AGENT_VLLM_MAX_NUM_SEQS
AGENT_VLLM_MAX_NUM_BATCHED_TOKENS
MAX_LORA_RANK
```

Potential cheap LoRA-serving variants need arbitrary vLLM engine args, e.g. `enforce_eager`, `compilation_config`, or other runtime flags. Therefore Role A should add a generic pass-through:

```text
AGENT_VLLM_EXTRA_ENGINE_ARGS_JSON='{"enforce_eager": true}'
```

or equivalent explicit envs. This is instrumentation/serving-config only; no training or rollout semantic change.

---

## 3. Branch policy

Create a new experimental branch, e.g.:

```bash
git checkout -b exp/phase6-lora-serving-cheap-fix-triage
```

Merge policy:

```text
If no cheap fix: do not merge; keep only verdict docs if useful.
If cheap fix exists: merge only the minimal env pass-through + selected default/env docs/tests.
If the only fix is per-step merge/reload: do not merge; proceed to strict 4B GRPO baseline or async research decision.
```

---

## 4. Role A — dev-machine agent

### 4.1 Code changes

Modify `phase6/art/model_config.py`:

1. Add a safe JSON dict parser, e.g. `_env_json_dict(name) -> dict[str, Any]`.
2. In `_agent_vllm_engine_args(config)`, build the existing args first:

```python
args = {
    "max_lora_rank": config.max_lora_rank,
    "enable_prefix_caching": _env_bool("AGENT_VLLM_ENABLE_PREFIX_CACHING", True),
    "max_num_seqs": _env_int("AGENT_VLLM_MAX_NUM_SEQS", 64),
    "max_num_batched_tokens": _env_int("AGENT_VLLM_MAX_NUM_BATCHED_TOKENS", 32768),
}
```

3. Merge `AGENT_VLLM_EXTRA_ENGINE_ARGS_JSON` last:

```python
args.update(_env_json_dict("AGENT_VLLM_EXTRA_ENGINE_ARGS_JSON"))
```

4. Invalid JSON or non-object JSON must fail fast with a clear error.
5. Do not silently swallow malformed engine args.

Modify `scripts/phase6_full_grpo.sh`:

1. Record `AGENT_VLLM_EXTRA_ENGINE_ARGS_JSON` in `config.env` if set.
2. Print it in the launch banner if set.
3. Do not set any new default. Default behavior must remain identical.

Optional helper:

- Add a tiny script or documented command for parsing `logs/agent_vllm_server.log` gen tok/s / Running reqs. Not required if Role B can grep manually.

### 4.2 Tests

Add/extend local tests for:

```text
empty AGENT_VLLM_EXTRA_ENGINE_ARGS_JSON -> current default args unchanged
valid JSON object -> merged into engine args
extra args override existing keys only when explicitly set
invalid JSON -> ValueError/RuntimeError with env name
JSON array/string/null -> failure, not ignored
```

No CUDA required.

### 4.3 Acceptance for Role A

```text
Code committed on exp branch.
Unit tests pass locally.
Default engine args byte-for-byte/semantically unchanged when env is absent.
No rollout/reward/trainer/sampler code touched.
Commit SHA handed to Role B.
```

---

## 5. Role B — CUDA-server agent

### 5.1 Preconditions

Use Role A's branch/SHA.

Use the adopted 4B checkpoint:

```bash
MERGED_AGENT=/root/autodl-tmp/checkpoints/agent_sft/qwen3_4b_lora_r128/merged_4b_ckpt720
PHASE6_LEGACY_ROLLOUT=1
GROUPS_PER_STEP=8
GROUP_SIZE_K=8
AGENT_MAX_CONCURRENT_REQUESTS=64
MAX_TURNS=8
AGENT_MAX_TOKENS=1024
```

Do not change reward/sampler/trainer/K/max_turns.

### 5.2 Minimal experiment design

Run short 2-step GRPO profiles. Step 0 is warm/zero-delta; **step 1 is the decision signal** because it uses a non-zero trained LoRA adapter.

For each variant, record:

```text
step1 agent_latency p50/p90/p99
time/comp_token
agent vLLM gen tok/s at Running~64
rollout wall for step1
prefix cache hit rate
Running/Waiting reqs
any vLLM warnings/errors
```

Baseline:

```bash
RUN_NAME=phase6_lora_triage_baseline_$(date +%Y%m%d_%H%M%S) \
TRAIN_STEPS=2 \
MERGED_AGENT=/root/autodl-tmp/checkpoints/agent_sft/qwen3_4b_lora_r128/merged_4b_ckpt720 \
bash scripts/phase6_full_grpo.sh
```

Cheap variants to try, one at a time:

```bash
# Variant A: eager mode, disables cudagraph path; may reveal graph/LoRA specialization issue.
AGENT_VLLM_EXTRA_ENGINE_ARGS_JSON='{"enforce_eager": true}'

# Variant B: no chunked prefill, if accepted by installed vLLM.
AGENT_VLLM_EXTRA_ENGINE_ARGS_JSON='{"enable_chunked_prefill": false}'

# Variant C: compilation config override, only if accepted by installed vLLM/ART.
# If this fails at startup, record and skip; do not debug deeply.
AGENT_VLLM_EXTRA_ENGINE_ARGS_JSON='{"compilation_config": {"cudagraph_specialize_lora": false}}'
```

Existing exposed knobs may also be tried, but do not spend time if they do not affect the cliff:

```bash
AGENT_VLLM_MAX_NUM_SEQS=32 or 128
AGENT_VLLM_MAX_NUM_BATCHED_TOKENS=16384 or 65536
```

Optional upper-bound only:

```text
Serve an equivalent merged no-LoRA checkpoint if easy, only to estimate ceiling.
Do not implement per-step merge/reload even if this is fast.
```

### 5.3 Decision threshold

Compare step1+ non-zero LoRA throughput to baseline.

Continue only if:

```text
step1 gen tok/s improves >=2x
AND rollout wall materially decreases
AND no semantic/training errors
```

Otherwise verdict is:

```text
No cheap LoRA-serving fix found. Stop this branch.
Proceed with strict 4B GRPO baseline as-is, or decide separately whether wall budget requires async PipelineTrainer research.
```

### 5.4 Deliverable

Write verdict to:

```text
docs/experiment-notes/phase6_lora_serving_cheap_fix_triage_<RUN_DATE>/verdict.md
```

Include table:

| Variant | step1 gen tok/s @ Running~64 | step1 p50 | step1 time/comp_tok | step1 rollout wall | verdict |
|---|---:|---:|---:|---:|---|
| baseline | | | | | |
| enforce_eager | | | | | |
| no_chunked_prefill | | | | | |
| no_cudagraph_specialize_lora | | | | | |

Final decision must be one of:

```text
CHEAP FIX FOUND — merge minimal config/env patch and run strict 4B GRPO baseline with selected flag.
NO CHEAP FIX — discard branch; run strict 4B GRPO baseline as-is.
ONLY MERGED-NO-LORA FAST — do not implement; record upper bound; run strict 4B GRPO baseline as-is or evaluate async branch.
```

---

## 6. Non-goals

Do not:

```text
build per-step LoRA merge/reload serving
patch vLLM kernels
change LoRA rank
retrain SFT
change GRPO trainer/loss/K/reward/sampler/max_turns
resume from 8B
revive batched turn-boundary runner
start PipelineTrainer in this handoff
```
