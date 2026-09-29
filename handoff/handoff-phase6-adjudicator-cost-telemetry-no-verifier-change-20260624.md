# Handoff: Phase 6 GRPO — adjudicator cost/telemetry fixes, no verifier change

> Date: 2026-06-24  
> Owner: next implementation agent → CUDA validation agent  
> Status: implementation handoff, not implemented yet  
> Scope: fix W&B step telemetry, adjudicator env/config observability, and usage/cost telemetry.  
> Durable decision record: **none needed for this handoff**; this handoff intentionally records a non-semantic engineering decision. If any future work changes P02 routing, adjudicator prompts, fallback rules, or verifier semantics, create a new ADR first.

---

## 0. Executive summary

Do **not** optimize DeepSeek cost by changing P02 verifier behavior.

The 20-step diagnostic run showed:

```text
Run: phase6/runs/phase6_grpo_shuffle_diag_20260623_203435
TRAIN_STEPS=20
GROUPS_PER_STEP=8
GROUP_SIZE_K=8
VAL_INTERVAL_STEPS=10
VAL_GROUPS_PER_STEP=199
USE_ADJUDICATOR=1
```

Observed adjudicator usage:

```text
adjudicator_cache entries:        1954
model:                            deepseek-v4-flash
prompt_cache_hit_tokens:          620,672
prompt_cache_miss_tokens:         724,130
completion_tokens:                262,952
total_tokens:                     1,607,754
estimated 20-step cost:           ~1.26 RMB
estimated 200-step cost:          ~12.6 RMB, ~15-25 RMB with conservative buffer
```

Therefore DeepSeek money cost is **not** a reason to touch the finalized Phase 5 verifier. The known issue worth fixing is W&B/telemetry, not verifier cost.

Implementation policy:

```text
Do A-minimal only:
  1. W&B step logging fix.
  2. adjudicator model env alias fix.
  3. adjudicator usage/cost telemetry.
  4. run-local cache path hygiene / reporting.

Do not do B or C:
  - no P02 replay-diff project now;
  - no P02 mini-gate now;
  - no P02 local-hit shortcut;
  - no prompt rewrite/reorder/compression;
  - no multi-slot merged adjudicator prompt;
  - no fallback keyword changes;
  - no cross-run global cache unless a future ADR first fixes cache-key versioning/model namespacing.
```

---

## 1. Why this handoff exists

The user observed two surprising facts in the 20-step GRPO diagnostic run:

1. W&B charts partly showed fewer than 20 steps.
2. `deepseek-v4-flash` was called ~1k-2k times.

Diagnosis:

- Training did complete 20 train steps. `.art/.../history.jsonl` has 20 train records and 2 val records at steps 10 and 20.
- W&B emitted non-monotonic step warnings, e.g. `Tried to log to step 20 that is less than the current step 21`; this is a telemetry bug caused by multiple logging paths using explicit `step=`.
- `adjudicator_cache.json` had 1954 entries, which is consistent with current Phase 5 L2 hybrid verifier design. Nominal submitted rollout count was `20*8*8 + 2*199 = 1678`; `1954/1678 ~= 1.16` adjudicator requests per rollout.
- DeepSeek v4 flash pricing makes this cheap: the 20-step run costs ~1.26 RMB; a 200-step run is expected to cost ~12.6 RMB, with a conservative buffer of ~15-25 RMB.

Conclusion: **fix telemetry; do not disturb verifier semantics for cost reasons.**

---

## 2. Background decision context

Current P02 behavior was not accidental. It was deliberately introduced during Phase 5 G2 repair:

- `research-proposal/adr-phase5-p02-p08-hybrid-review-and-gold-relabel.md`
- `docs/experiment-notes/009-phase5-release-gate-g2-diagnosis-and-fix.md`
- `docs/experiment-notes/008-why-layered-hybrid-frozen-v2-disclosure-judge.md`
- `research-proposal/phase5-reward-pipeline.md`

Important prior facts:

1. P02 `result_or_next_step` is broad and terminal-dependent.
2. Local NLI produced precision failures on pure reassurance / waiting / material-prep utterances.
3. Phase 5 fixed P02 by making local hits candidates requiring adjudicator confirmation when an adjudicator is configured.
4. P02 improved from roughly `P=0.821/R=0.92` to `P=0.978/R=1.000` after routing/gold/prompt repair.
5. G1/G2/G3 then passed with `adjudicator_prompt_v2`.

Therefore changing P02 routing or prompt now is not a small runtime optimization; it is a new verifier version.

---

## 3. What to implement now

### 3.1 Fix W&B step logging

Problem evidence:

```text
wandb: WARNING Tried to log to step 10 that is less than the current step 11.
...
wandb: WARNING Tried to log to step 20 that is less than the current step 21.
```

Likely involved code:

- `phase6/art/train_grpo.py`
  - `_log_and_guard_monitoring(... step=step ...)`
  - `model.log(... step=result.step ...)`
  - validation `model.log(... step=step ...)`
- `phase6/art/monitoring.py`
  - `wandb_run.log(prefixed, step=step)`
  - `wandb_run.log(log_metrics, step=step)`

Required behavior:

- W&B charts should be plottable against a stable `training_step` axis.
- No `Tried to log to step X that is less than current step Y` warnings in a smoke run.
- `.art/history.jsonl` remains the authoritative training history.

Recommended implementation:

1. Do **not** use W&B internal `_step` as the semantic GRPO step.
2. Use explicit metric field `training_step` and define/plot metrics against it.
3. Prefer one of these patterns:

Pattern A — custom W&B direct logs:

```python
wandb.define_metric("training_step")
wandb.define_metric("train/*", step_metric="training_step")
wandb.define_metric("val/*", step_metric="training_step")
wandb.define_metric("adjudicator/*", step_metric="training_step")
wandb.log({"training_step": step, **metrics})  # no step= argument
```

Pattern B — merge custom monitoring metrics into `model.log(...)` so ART owns the W&B write path.

Do not keep multiple independent W&B streams that each pass explicit `step=`.

Acceptance:

- Add or update tests around `phase6.art.monitoring` if practical.
- Run a tiny local/unit smoke if W&B is unavailable; at minimum validate payload construction.
- On CUDA/server smoke, grep logs for `Tried to log to step`; expect zero.

---

### 3.2 Fix adjudicator model env alias

Current issue:

Run config used:

```env
ADJUDICATOR_MODEL=deepseek-v4-flash
```

But `phase6/art/minloop_launcher.py` currently reads:

```python
os.getenv("AGENTIC_GOV_ADJUDICATOR_MODEL") or "deepseek-v4-flash"
```

This run was safe only because the default is the same model.

Required change:

```python
model_id=(
    os.getenv("AGENTIC_GOV_ADJUDICATOR_MODEL")
    or os.getenv("ADJUDICATOR_MODEL")
    or "deepseek-v4-flash"
)
```

Acceptance:

- Unit test: `ADJUDICATOR_MODEL=some-model` is honored when `AGENTIC_GOV_ADJUDICATOR_MODEL` is absent.
- Unit test: `AGENTIC_GOV_ADJUDICATOR_MODEL` wins if both are set.
- Existing tests expecting default `deepseek-v4-flash` still pass.

---

### 3.3 Add adjudicator usage/cost telemetry

Need metrics to prevent future “cost feels high” ambiguity.

Record per run and, if feasible, per training step:

```text
adjudicator/requests_total
adjudicator/cache_entries
adjudicator/cache_hits
adjudicator/cache_misses
adjudicator/live_calls
adjudicator/provider_prompt_cache_hit_tokens
adjudicator/provider_prompt_cache_miss_tokens
adjudicator/prompt_tokens
adjudicator/completion_tokens
adjudicator/estimated_cost_rmb
adjudicator/by_result_shape/p02_like
adjudicator/by_hypothesis/P-08
adjudicator/by_hypothesis/P-07
adjudicator/by_hypothesis/N1-01
adjudicator/failures
adjudicator/local_fallback_after_error
```

Use the current DeepSeek v4 flash pricing as defaults for estimation:

```text
input cache hit:  0.02 RMB / 1M tokens
input cache miss: 1.00 RMB / 1M tokens
output:           2.00 RMB / 1M tokens
```

Make pricing configurable by env so future pricing changes do not require code changes:

```env
DEEPSEEK_V4_FLASH_INPUT_CACHE_HIT_RMB_PER_MTOK=0.02
DEEPSEEK_V4_FLASH_INPUT_CACHE_MISS_RMB_PER_MTOK=1.0
DEEPSEEK_V4_FLASH_OUTPUT_RMB_PER_MTOK=2.0
```

Implementation notes:

- `src/agentic_gov/verifier/adjudicator.py` already captures usage fields, including `prompt_cache_hit_tokens` and `prompt_cache_miss_tokens` when provider returns them.
- `src/agentic_gov/reward/cache.py` currently returns cached responses but does not expose aggregate stats. Either add a lightweight stats method to `CachedAdjudicator` or compute post-run from `adjudicator_cache.json`.
- Do not change adjudicator request text, model, prompt, or routing.

Acceptance:

- Produce a small JSON or W&B summary at run end with actual usage and estimated cost.
- For the diagnostic run, the estimator should reproduce approximately:

```text
20-step cost ~= 1.26 RMB
200-step linear projection ~= 12.6 RMB
```

---

### 3.4 Cache path hygiene / reporting only

Do not introduce a global shared cache yet.

Current safe behavior:

- Use run-local `ADJUDICATOR_CACHE_PATH=$RUN_DIR/adjudicator_cache.json` or default under `ART_DIR`.
- Preserve cache on resume.
- Report cache path and cache stats in run summary.

Why not global shared cache now:

- Current `adjudicator_request_hash` includes `system_prompt`, `user_prompt`, `required_keys`.
- It does **not** include `model_id`, `base_url`, or explicit `prompt_version`.
- Prompt text changes will miss automatically, but model changes might accidentally reuse old responses if request text is identical.
- A cross-run/global cache therefore needs versioned namespacing or a stronger cache key before it is safe.

Acceptance:

- Scripts/config should make the cache path explicit in run artifacts.
- Do not silently switch to a global cache.

---

## 4. What not to do now

### 4.1 Do not do B-class research work now

Record only; do not implement:

- P02 replay-diff project.
- P02-specific mini-gate.
- Hypothetical local-hit shortcut evaluation.
- Any offline study intended to propose P02 v3 behavior.

Rationale:

- 200-step DeepSeek cost estimate is only ~15-25 RMB with conservative buffer.
- The opportunity cost of reopening P02 is larger than the API bill.
- Current prioritized Phase 6 work is Step 2 sampler + Reward v2 + telemetry.

Future trigger to reconsider:

```text
Only reopen P02 cost work if large future runs make adjudicator cost or latency a hard blocker
after W&B/config/telemetry/cache hygiene are already fixed.
```

---

### 4.2 Do not do C-class verifier changes now

Strictly forbidden in this handoff:

- P02 local-hit fast path / shortcut.
- P02 prompt rewrite, reorder, compression, or prefix-cache restructuring.
- Multi-slot merged adjudicator prompt.
- Fallback keyword changes.
- Any change to `resolve_p02`, `build_p02_adjudicator_request`, narrow-P prompts, N1 prompts, or final-hit semantics.
- Any change to `DEFAULT_ADJUDICATOR_PROMPT_VERSION`.
- Any change to frozen NLI thresholds or premise strategy.

If future work wants any of the above, it requires:

1. New ADR.
2. New prompt/routing version if prompt/routing changes.
3. Replay diff.
4. P02 mini-gate at minimum.
5. Full Phase 5 G1/G2/G3 release gate before becoming default.
6. Explicit explanation of why this is not untracked verifier drift.

---

### 4.3 Do not implement singleflight now unless there is direct evidence

Singleflight is non-semantic, but defer it for now.

Reason:

- `adjudicator_cache.json` entries are mostly unique trajectory prompts.
- Singleflight only helps identical concurrent misses.
- Current DeepSeek money cost is tiny.
- Additional thread coordination in reward path is not worth doing without evidence of duplicate live calls.

Record as future optional optimization only.

Future trigger:

```text
If live provider billing/request logs show substantially more successful live calls than unique cache entries,
then implement singleflight at CachedAdjudicator request-hash granularity.
```

---

## 5. ADR decision

Do **not** create a new ADR for this handoff.

Reason:

- The selected implementation items do not alter architecture or verifier/reward semantics.
- They are observability/config/telemetry fixes.
- The important durable decision is negative: “do not reopen P02 for cost now.” That is adequately recorded here because it does not change system behavior.

Create a new ADR only if a future change proposes any of the following:

- P02 routing change.
- adjudicator prompt change.
- fallback rule change.
- cache key semantic/versioning policy for global cross-run cache.
- replacing or batching adjudicator decisions in a way that changes request/response schema.
- changing reward formula or verifier chain.

---

## 6. Suggested implementation order

1. Fix `ADJUDICATOR_MODEL` env alias and tests.
2. Add adjudicator cost estimator utility and tests using a small fake cache payload.
3. Add run-end summary / W&B metrics for adjudicator usage.
4. Fix W&B step logging.
5. Run targeted tests:

```bash
uv run pytest tests/phase6/test_art_adapter.py tests/unit/test_phase2_llm_adjudicator.py tests/release/test_phase5_reward_gate.py
```

6. Run a minimal server/CUDA smoke if available, then check:

```bash
rg "Tried to log to step|adjudicator request failed|cache miss in cache-only" <run_dir>/logs <run_dir>/wandb
```

Expected:

- no W&B non-monotonic warnings;
- adjudicator model shown as `deepseek-v4-flash` unless explicitly overridden;
- adjudicator usage/cost summary present;
- no verifier prompt/routing diffs.

---

## 7. Residual risks / notes

- DeepSeek pricing can change; keep estimator configurable and label it as estimate.
- Provider may bill retries or failed calls differently than final cache entries show; report both cache-derived estimate and any provider-side observed bill if available.
- W&B UI may still show sparse val points by design: with `VAL_INTERVAL_STEPS=10`, a 20-step run only has val at steps 10 and 20.
- Do not interpret fewer W&B points as fewer training steps; `.art/history.jsonl` remains authoritative.
