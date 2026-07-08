# Handoff: Phase 6 async RL via ART PipelineTrainer, max_steps_off_policy=1

> Date: 2026-07-03
> Primary agent: **dev-machine agent** for implementation; **CUDA-server agent** for dedicated-mode smoke and GPU runs
> Status: **superseded / gated as of 2026-07-07**. Implementation ran through async k=1 step 14, but current slow multi-LoRA serving made k=1 slower than strict and caused stale starvation. Do not continue this as mainline until `adr-phase6-rl-effectiveness-and-async-serving-gates-20260707.md` gates pass.
> Goal: implement an experimental ART `PipelineTrainer` entrypoint for bounded-staleness async RL with `max_steps_off_policy=1`, preserving Phase 6 reward/sampler/leak-guard semantics as much as possible and comparing against strict 4B baseline.

---

## 0. One-line objective

Add a new experimental entrypoint, not a replacement for the strict loop:

```text
phase6/art/train_grpo_pipeline.py
scripts/launch_phase6_async_pipeline_k1.sh
```

It should run ART `PipelineTrainer` in dedicated LocalBackend mode:

```text
trainer_gpu_ids=[0]
inference_gpu_ids=[1]
loss_fn="cispo"
max_steps_off_policy=1
kl_penalty_coef > 0
kl_penalty_source="sample"   # PipelineTrainer sets this when KL > 0
```

Start at k=1 only. Do not run naked off-policy.

---

## 1. Preconditions

Do not start this handoff until these are true:

1. Batched runner production path removed.
2. Common strict 4B base commit exists.
3. `scripts/phase6_full_grpo.sh` defaults to:

   ```text
   /root/autodl-tmp/checkpoints/agent_sft/qwen3_4b_lora_r128/merged_4b_ckpt720
   ```

4. ART drift telemetry is available and verified:

   ```text
   loss/prob_ratio_mean
   loss/prob_ratio_p95
   loss/prob_ratio_p99
   loss/prob_ratio_max
   loss/clip_frac_low
   loss/clip_frac_high
   loss/approx_kl_old_new
   loss/probs_corr
   loss/logprob_abs_diff_mean
   loss/logprob_abs_diff_p95
   loss/logprob_abs_diff_p99
   ```

5. A strict 4B baseline run is either running or completed. GPU priority remains strict first.

---

## 2. Why PipelineTrainer

Strict 4B on-policy still costs ~8-9 min/step because rollout collection is dominated by:

```text
serial 8-turn rollout + completion long tail + non-zero r=128 LoRA serving cost
```

Cheap rollout infra levers are exhausted:

- batched runner was slower
- prefix cache works
- vLLM admission not bottlenecked
- sim/reward/NLI <4% busy time
- LoRA serving cheap fixes did not reach 2x

Remaining material lever: bounded-staleness async backfill. ART already provides the relevant subset via `PipelineTrainer(max_steps_off_policy=1)`.

---

## 3. Important semantic constraints

Keep:

```text
K = GROUP_SIZE_K = 8
nominal GROUPS_PER_STEP = 8
MAX_TURNS = 8
AGENT_MAX_TOKENS = 1024
reward formula unchanged
sampler semantics unchanged
leak guard unchanged
CISPO token-level default
KL penalty enabled
```

Do not add:

```text
sequence-level IS / GSPO
k >= 2
dual-GPU agent rollout
custom vLLM scheduler
new reward formula
new curriculum
LoRA rank change
```

---

## 4. ART facts to rely on

Inspected ART source:

```text
/Users/sunxichen/Projects/ART/src/art/pipeline_trainer/trainer.py
```

CUDA server likely uses:

```text
/root/autodl-tmp/src/OpenPipe-ART-main
```

Verify actual source before running:

```bash
$PYTHON_BIN - <<'PY'
import inspect
from art.pipeline_trainer import PipelineTrainer
import art.pipeline_trainer.trainer as t
print(inspect.getsourcefile(t))
print(inspect.signature(PipelineTrainer))
PY
```

Key facts:

1. `PipelineTrainer` requires LocalBackend dedicated mode. Shared mode raises:

   ```text
   PipelineTrainer only supports LocalBackend in dedicated mode.
   ```

2. It accepts:

   ```python
   num_rollout_workers
   min_batch_size
   max_batch_size
   max_steps_off_policy
   learning_rate
   loss_fn="cispo"
   kl_penalty_coef
   kl_penalty_step_lag
   max_steps
   eval_fn
   eval_every_n_steps
   checkpoint_retention_strategy
   ```

3. When `kl_penalty_coef > 0`, training stage passes:

   ```python
   kl_penalty_source="sample"
   kl_penalty_reference_step=...
   ```

4. Rollout workers pin adapter version through `_adapter_lease(initial_version)`.

5. Training logs:

   ```text
   discarded_stale_groups
   steps_off_policy
   time/step_wall_s
   throughput/step_trainer_idle_s
   time/step_actor_s
   throughput/step_actor_idle_s
   plus backend.train metrics
   ```

6. Built-in zero-variance behavior differs from the current strict loop:

   - current strict loop collects 8 submitted groups, filters zero-variance, trains on the remaining kept groups, and may train with fewer than 8 groups;
   - PipelineTrainer discards zero-variance groups before batch admission and keeps collecting until `min_batch_size` kept groups, unless collapse guard triggers.

This is a real semantic difference. Record it in experiment notes and metrics. Do not claim bitwise strict parity.

---

## 5. Implementation plan

### 5.1 Add a new module

Create:

```text
phase6/art/train_grpo_pipeline.py
```

Do not replace `phase6/art/train_grpo.py` yet.

The new module should reuse existing Phase 6 helpers where possible:

```python
from phase6.art.train_grpo import (
    GRPOTrainConfig,
    collect_train_groups,
    filter_zero_variance_groups,          # maybe metrics only; PipelineTrainer has built-in filtering
    _log_and_guard_monitoring,
    _model_wandb_run,
    _scenario_sampler_config,
    _train_step_metrics,                  # if useful for custom metrics
)
from phase6.art.rl_task_pool import load_rl_task_pool, assert_val_covers_phase6_buckets
from phase6.art.scenario_sampler import select_train_step_scenarios
from phase6.art.model_config import register_model_with_backend, close_backend
```

Private imports are acceptable for this experimental branch; if it stabilizes, refactor shared helpers later.

### 5.2 Scenario iterator

PipelineTrainer takes `scenarios` as `AsyncIterator[ScenarioT] | Iterable[ScenarioT]`.

Need preserve Phase 6 sampler ordering as much as possible.

Suggested async iterator:

```python
async def phase6_scenario_stream(
    scenarios: Sequence[RLTaskScenario],
    *,
    train_config: GRPOTrainConfig,
) -> AsyncIterator[RLTaskScenario]:
    sampler_config = _scenario_sampler_config(train_config)
    step = 0
    while True:
        batch = select_train_step_scenarios(
            scenarios,
            step=step,
            groups_per_step=train_config.groups_per_step,
            config=sampler_config,
        )
        for scenario in batch:
            yield scenario
        step += 1
```

Caveat: Pipeline zero-variance replacement means consumed scenarios can exceed strict `steps * groups_per_step`. This is acceptable for async research, but log it.

### 5.3 Rollout function

PipelineTrainer rollout function should produce one `art.TrajectoryGroup` per scenario:

```python
async def group_rollout_fn(model, scenario, rollout_cfg):
    groups = await collect_train_groups(
        model=model,
        scenarios=[scenario],
        simulator=simulator,
        reward_clients=reward_clients,
        rollout_config=rollout_cfg,
        group_size_k=train_config.group_size_k,
        stage_breakdown=None,
    )
    if len(groups) != 1:
        raise RuntimeError(f"expected one group, got {len(groups)}")
    group = groups[0]
    await _log_and_guard_monitoring(
        groups=[group],
        step=0,          # Pipeline logs train step later; use 0 or omit step-specific wandb only
        split="train",
        leak_warn_threshold=train_config.leak_warn_threshold,
        wandb_run=_model_wandb_run(model),
    )
    return group
```

Better: factor leak checking into a step-independent helper so rollout workers do not log misleading `step=0`. Minimum acceptable: preserve the hard leak guard even if per-rollout monitoring step labels are imperfect during smoke.

### 5.4 Eval function

PipelineTrainer eval is async and may overlap with rollout/train. For first smoke, use one of two modes:

#### Mode A: no eval for throughput smoke

```python
eval_fn = None
eval_every_n_steps = 0
save_checkpoint = False
```

Use this only for plumbing / wall-clock smoke.

#### Mode B: Phase 6 val function

Implement:

```python
async def eval_fn(model, step, rollout_cfg):
    batch = select_step_scenarios(
        val_scenarios,
        step=step,
        groups_per_step=train_config.val_groups_per_step,
    )
    groups = await collect_train_groups(
        model=model,
        scenarios=batch,
        simulator=simulator,
        reward_clients=reward_clients,
        rollout_config=rollout_cfg,
        group_size_k=1,
    )
    await _log_and_guard_monitoring(... split="val" ...)
    return {"val": groups}
```

Caveat: if simulator runs on GPU0, async eval can contend with trainer. For initial async k=1 training run, prefer:

```text
eval_every_n_steps large, or eval disabled for smoke, then enabled for effect run.
```

### 5.5 Trainer config

Strict parity smoke first:

```python
PipelineTrainer(
    model=model,
    backend=backend,
    rollout_fn=group_rollout_fn,
    scenarios=scenario_stream,
    config=rollout_cfg,
    learning_rate=train_config.learning_rate,
    kl_penalty_coef=train_config.kl_penalty_coef,
    loss_fn="cispo",
    max_steps_off_policy=0,
    num_rollout_workers=train_config.groups_per_step,  # 8
    min_batch_size=train_config.groups_per_step,       # 8 kept groups because Pipeline filters zeros
    max_batch_size=train_config.groups_per_step,       # 8
    max_steps=smoke_steps,
    eval_fn=eval_fn_or_none,
    eval_every_n_steps=train_config.val_interval_steps,
)
```

Async k=1 first real smoke:

```python
PipelineTrainer(
    ...,
    max_steps_off_policy=1,
    num_rollout_workers=16,
    min_batch_size=train_config.groups_per_step,  # 8 kept groups
    max_batch_size=train_config.groups_per_step,  # 8; preserve nominal batch size first
    max_steps=smoke_steps,
)
```

Do **not** start with `max_batch_size=16` unless explicitly decided after smoke, because it changes train batch size / gradient budget relative to strict. If later testing needs dynamic oversampling with larger batch, document it as a separate ablation.

### 5.6 Dedicated GPU config

`Phase6ModelConfig` already defaults to:

```python
trainer_gpu_ids=(0,)
inference_gpu_ids=(1,)
```

Keep dedicated mode:

```text
GPU0: trainer + simulator vLLM low memory cap
GPU1: policy vLLM
NLI: CPU or separate GPU if available; avoid GPU0 during trainer overlap
```

For async, unlike strict, rollout and train can overlap. That means simulator on GPU0 may contend with trainer. This is acceptable for smoke but must be measured:

```text
time/step_trainer_s
throughput/step_trainer_idle_s
time/step_actor_s
throughput/step_actor_idle_s
GPU util samples
```

If contention is severe, options are:

1. put simulator on a third GPU if available;
2. use CPU/NLI and low simulator `gpu_memory_utilization`;
3. disable eval during throughput measurement.

Do not solve this by moving policy to dual-GPU rollout.

---

## 6. Launcher

Add:

```text
scripts/launch_phase6_async_pipeline_k1.sh
```

Suggested env:

```bash
#!/usr/bin/env bash
set -euo pipefail

export RUN_NAME="${RUN_NAME:-phase6_async_pipeline_k1_$(date +%Y%m%d_%H%M%S)}"
export MERGED_AGENT="${MERGED_AGENT:-/root/autodl-tmp/checkpoints/agent_sft/qwen3_4b_lora_r128/merged_4b_ckpt720}"

export PHASE6_TRAINER="pipeline"
export MAX_STEPS_OFF_POLICY="${MAX_STEPS_OFF_POLICY:-1}"
export PIPELINE_NUM_ROLLOUT_WORKERS="${PIPELINE_NUM_ROLLOUT_WORKERS:-16}"
export PIPELINE_MIN_BATCH_SIZE="${PIPELINE_MIN_BATCH_SIZE:-8}"
export PIPELINE_MAX_BATCH_SIZE="${PIPELINE_MAX_BATCH_SIZE:-8}"

export KL_PENALTY_COEF="${KL_PENALTY_COEF:-0.04}"
export TRAIN_STEPS="${TRAIN_STEPS:-200}"
export GROUPS_PER_STEP="${GROUPS_PER_STEP:-8}"
export GROUP_SIZE_K="${GROUP_SIZE_K:-8}"

export DEDICATED="${DEDICATED:-1}"
export SIM_GPU_ID="${SIM_GPU_ID:-0}"
export NLI_DEVICE="${NLI_DEVICE:-cpu}"
export START_NLI_SERVICE="${START_NLI_SERVICE:-0}"

exec "${PYTHON_BIN:-/root/autodl-tmp/src/OpenPipe-ART-main/.venv/bin/python}" -m phase6.art.minloop_launcher
```

Then update `phase6/art/minloop_launcher.py` to dispatch:

```python
if os.getenv("PHASE6_TRAINER") == "pipeline":
    from phase6.art.train_grpo_pipeline import train_grpo_pipeline
    await train_grpo_pipeline(...)
else:
    from phase6.art.train_grpo import train_grpo
    await train_grpo(...)
```

Keep default as existing strict loop.

---

## 7. Required metrics

Log / verify:

### Pipeline metrics

```text
discarded_stale_groups
steps_off_policy
time/step_wall_s
time/step_actor_s
time/step_trainer_s
throughput/step_actor_idle_s
throughput/step_trainer_idle_s
```

### Existing Phase 6 metrics

```text
dynamic_filter/drop_rate or Pipeline zero-variance discard equivalent
rollout/strict_success_rate
rollout/hard_violation_rate
rollout/format_failure_rate
reward_shadow/* if still applicable
sampler/* if still applicable
selected_bucket/* if still applicable
simulator leak metrics
```

### Drift metrics from base commit

Objective-aware CISPO guardrails:

```text
loss/prob_ratio_mean
loss/prob_ratio_p95
loss/prob_ratio_p99
loss/prob_ratio_max
loss/clip_frac_low
loss/clip_frac_high
loss/approx_kl_old_new
loss/probs_corr
loss/kl_policy_ref
```

Dressage-style readable train-vs-rollout logprob gap:

```text
loss/logprob_abs_diff_mean
loss/logprob_abs_diff_p95
loss/logprob_abs_diff_p99
```

`logprob_abs_diff_*` is an auxiliary drift magnitude dashboard metric. It should be compared strict-vs-async alongside ratio / clip / approx KL, but it does not replace the objective-aware CISPO guardrails.

Acceptance guardrail for k=1 is comparative, not absolute:

```text
async k=1 drift distribution should be a mild expansion of strict drift, not orders-of-magnitude worse.
logprob_abs_diff_mean/p95/p99 should be a mild expansion of strict drift, not a new tail regime.
clip_frac_low/high should remain near strict baseline.
reward/drop/hard_violation should not collapse.
```

---

## 8. Test plan

### 8.1 Dev-machine tests

```bash
python -m compileall phase6/art
python -m pytest tests/phase6/test_scenario_sampler.py tests/phase6/test_stage_timing.py tests/phase6/test_art_adapter.py
```

If adding pure-Python tests for scenario stream config, include them under `tests/phase6/`.

### 8.2 CUDA smoke 1: import / dedicated validation

```bash
RUN_NAME=phase6_pipeline_import_smoke \
TRAIN_STEPS=0 \
MAX_STEPS_OFF_POLICY=1 \
./scripts/launch_phase6_async_pipeline_k1.sh
```

If `TRAIN_STEPS=0` is not supported, run 1 step with tiny config:

```bash
RUN_NAME=phase6_pipeline_k1_smoke \
TRAIN_STEPS=1 GROUPS_PER_STEP=1 GROUP_SIZE_K=2 \
PIPELINE_NUM_ROLLOUT_WORKERS=2 PIPELINE_MIN_BATCH_SIZE=1 PIPELINE_MAX_BATCH_SIZE=1 \
MAX_STEPS_OFF_POLICY=1 \
./scripts/launch_phase6_async_pipeline_k1.sh
```

Expected:

```text
no dedicated-mode error
no missing ART PipelineTrainer import
one train step completes
loss drift telemetry appears, including `loss/logprob_abs_diff_mean/p95/p99`
steps_off_policy logged
```

### 8.3 CUDA smoke 2: aligned small k=0

```bash
RUN_NAME=phase6_pipeline_k0_aligned_smoke \
TRAIN_STEPS=2 GROUPS_PER_STEP=2 GROUP_SIZE_K=4 \
PIPELINE_NUM_ROLLOUT_WORKERS=2 PIPELINE_MIN_BATCH_SIZE=2 PIPELINE_MAX_BATCH_SIZE=2 \
MAX_STEPS_OFF_POLICY=0 \
./scripts/launch_phase6_async_pipeline_k1.sh
```

Purpose: prove PipelineTrainer can run Phase 6 rollouts in strict accepted-batch mode.

### 8.4 CUDA smoke 3: small k=1

```bash
RUN_NAME=phase6_pipeline_k1_small_smoke \
TRAIN_STEPS=2 GROUPS_PER_STEP=2 GROUP_SIZE_K=4 \
PIPELINE_NUM_ROLLOUT_WORKERS=4 PIPELINE_MIN_BATCH_SIZE=2 PIPELINE_MAX_BATCH_SIZE=2 \
MAX_STEPS_OFF_POLICY=1 \
./scripts/launch_phase6_async_pipeline_k1.sh
```

Expected:

```text
steps_off_policy > 0 sometimes, <= 1
no stale explosion
drift metrics finite, including `loss/logprob_abs_diff_mean/p95/p99`
no leak guard failure
```

### 8.5 Full async k=1 comparison

Only after strict 4B baseline curve exists and small smokes pass:

```bash
RUN_NAME=phase6_async_pipeline_k1_full_$(date +%Y%m%d_%H%M%S) \
TRAIN_STEPS=200 GROUPS_PER_STEP=8 GROUP_SIZE_K=8 \
PIPELINE_NUM_ROLLOUT_WORKERS=16 PIPELINE_MIN_BATCH_SIZE=8 PIPELINE_MAX_BATCH_SIZE=8 \
MAX_STEPS_OFF_POLICY=1 \
./scripts/launch_phase6_async_pipeline_k1.sh
```

Compare against strict baseline:

```text
wall/step
reward curve
val strict_success
hard_violation
format_failure
drop / zero-variance discard behavior
ratio / clip / approx_kl / logprob_abs_diff drift
final eval
```

---

## 9. Known risks / open decisions

### 9.1 Pipeline zero-variance behavior is not strict-equivalent

PipelineTrainer replaces zero-variance groups until `min_batch_size` kept groups. Strict loop trains on whatever remains from 8 submitted groups. This can change gradient budget and scenario consumption.

Initial mitigation:

```text
use min=max=GROUPS_PER_STEP=8
log zero-variance discard count
compare drop/discard rate to strict
record scenario consumption
```

If this semantic difference is too large, options:

1. patch PipelineTrainer to expose a Phase6-compatible zero-variance policy;
2. accept as async algorithm change and evaluate by final metrics;
3. implement a thin Phase6 pipeline loop instead of ART PipelineTrainer.

Do not silently ignore it.

### 9.2 Simulator/trainer contention on GPU0

Strict avoids overlap; async intentionally overlaps. If simulator is on GPU0, train may contend with simulator. Measure before optimizing.

### 9.3 Eval overlap

Pipeline eval can overlap with training/rollout. Disable eval for throughput smoke; enable only for effect run or move eval resources.

### 9.4 Checkpoint retention semantics differ

PipelineTrainer has its own checkpoint retention strategy. For first smoke, keep default or disable saves. For full run, align with Phase 6 `CHECKPOINT_CLEANUP_METRIC=val/strict_success` if possible, otherwise document difference.

---

## 10. Acceptance criteria

Implementation acceptance:

- New PipelineTrainer entrypoint exists and strict loop remains default.
- Dedicated LocalBackend mode is used and validated.
- k=0 smoke completes.
- k=1 smoke completes.
- Drift telemetry is present in PipelineTrainer metrics.
- `steps_off_policy` is logged and bounded by configured k.
- Reward, sampler, leak guard, and validation behavior are either preserved or documented where PipelineTrainer semantics differ.

Research acceptance for making async mainline:

- Full k=1 run shows material wall-clock improvement vs strict 4B.
- Effect metrics do not regress beyond agreed tolerance:

  ```text
  val strict_success / reward ceiling
  hard_violation
  format_failure
  drop / zero-variance behavior
  final eval
  ```

- Drift metrics remain close enough to strict baseline:

  ```text
  ratio distribution mild expansion
  logprob_abs_diff mean/p95/p99 mild expansion
  clip_frac near strict
  approx_kl controlled
  ```

If not, keep strict loop as fallback.

---

## 11. Do not do

```text
Do not replace the strict loop in this branch until async has passed comparison.
Do not start at max_steps_off_policy >= 2.
Do not enable sequence-level IS / GSPO.
Do not run with kl_penalty_coef=0.
Do not use batched runner.
Do not change reward, K, max_turns, AGENT_MAX_TOKENS, sampler policy, or LoRA rank.
Do not claim k=0 PipelineTrainer is bitwise-equivalent to strict loop unless zero-variance/eval/checkpoint semantics have been aligned.
```
