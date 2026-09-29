# Handoff: Phase 6 GRPO step 2 — variance-aware mixture sampler

> Date: 2026-06-24  
> Owner: next implementation agent → CUDA validation agent  
> Status: design handoff, not implemented yet  
> Scope: add a conservative variance-aware sampling path for GRPO train scenario selection.  
> Key principle: improve effective GRPO signal per wall-clock without losing boundary/safety coverage.

---

## 0. Where this handoff sits

This is a **new handoff**, not an edit to `handoff/handoff-phase6-grpo-sampler-frontloading-fix-20260623.md`.

Reason:
- the 2026-06-23 handoff was the step-1 sampler-frontloading fix and should remain an audit trail;
- this document is the actionable step-2 implementation plan, incorporating the step-1 validation run;
- after step 2 is implemented + validated, promote the final settled design into a durable ADR/spec if it becomes the default training path.

Related docs:
- `handoff/handoff-phase6-grpo-sampler-frontloading-fix-20260623.md`
- `docs/experiment-notes/021-phase6-grpo-fullrun-throughput-and-droprate-investigation.md`
- `research-proposal/adr-phase6-grpo-sampling-frontloading-and-loan-escalate-floor.md`
- `research-proposal/adr-phase6-contrast-pair-grpo-grouping.md`

---

## 1. Step-1 evidence now available

Validation run copied to dev machine:

```text
phase6/runs/phase6_grpo_shuffle_diag_20260623_203435
```

Config highlights:

```text
TRAIN_STEPS=20
GROUPS_PER_STEP=8
GROUP_SIZE_K=8
MAX_TRAIN_TASKS=1600
LOAN_ESCALATE_MIN_FRACTION=0
SEED=20260609
```

### 1.1 Front-loading fixed

The old failure mode was pure front-loaded `loan_repayment_query / Escalate` for the first ~40 steps.
That is gone. Step 0 is mixed, and the first 160 selected scenarios span the train buckets.

Strictly: step 0 did **not** contain all four task types; it contained loan/purchase/rent. This is OK for the root-cause fix. Current shuffle does not promise per-step four-type coverage.

### 1.2 Dynamic filter drop

Authoritative source: `history.jsonl`.

```text
submitted groups = 160
kept groups      = 91
dropped groups   = 69
cumulative drop  = 43.125%
```

Rolling trend:

```text
steps 1-10:   33.75% drop
steps 11-20:  52.50% drop
last 5 steps: 62.50% drop
```

Interpretation: the step-1 fix succeeded, but natural shuffled sampling is still structurally inefficient and may worsen as easy buckets saturate.

### 1.3 Per-bucket K=8 drop table

Expected groups come from deterministic pool reconstruction; kept groups come from train parquet survivors.

| bucket | expected | kept | dropped | drop | interpretation |
|---|---:|---:|---:|---:|---|
| `account_balance_query / Finish` | 7 | 3 | 4 | 57% | mostly saturated / low priority |
| `loan_repayment_query / Escalate` | 11 | 0 | 11 | 100% | saturated train bucket; boundary canary only |
| `loan_repayment_query / Finish` | 32 | 31 | 1 | 3% | **main trainable frontier** |
| `loan_repayment_query / FinishWithRefusal` | 1 | 0 | 1 | 100% | too sparse; canary/coverage only |
| `withdrawal_for_purchase / Escalate` | 3 | 0 | 3 | 100% | saturated train bucket; boundary canary only |
| `withdrawal_for_purchase / Finish` | 19 | 16 | 3 | 16% | **secondary trainable frontier** |
| `withdrawal_for_rent / Escalate` | 10 | 1 | 9 | 90% | near-saturated; boundary canary only |
| `withdrawal_for_rent / Finish` | 77 | 40 | 37 | 48% | **largest single waste source**; keep baseline only |
| **total** | **160** | **91** | **69** | **43%** | |

Important correction to step-1 wording: `rent / Finish` is not neutral. It contributes **37/69 = 54%** of all dropped groups in this diagnostic while val strict is ~99%. Keep it for natural-distribution coverage, but do not target it.

### 1.4 Val signal

Val exists at steps 10 and 20, not step 0.

| step | strict_success | hard_violation |
|---:|---:|---:|
| 10 | 79.40% | 0% |
| 20 | 80.90% | 0% |

Combined val buckets:

| bucket | n | strict | hard violation |
|---|---:|---:|---:|
| `loan / Escalate` | 20 | 100% | 0% |
| `loan / Finish` | 74 | 14% | 0% |
| `purchase / Finish` | 34 | 65% | 0% |
| `rent / Finish` | 182 | 99% | 0% |

Signal ranking by measured trainability and val headroom:

```text
loan/Finish      trainable≈0.97, headroom≈0.86  -> strongest target
purchase/Finish  trainable≈0.84, headroom≈0.35  -> second target
account/Finish   trainable≈0.43, headroom≈0.07  -> low value
rent/Finish      trainable≈0.52, headroom≈0.01  -> low value despite high count
Escalate buckets trainable≈0,    headroom≈0     -> canary only, not target
```

---

## 2. Decision: build step 2 now

The cumulative step-1 drop is below the old 50% threshold, but the longer-term training-efficiency case for step 2 is strong:

1. **43% drop is still expensive**: nearly half of rollout/reward budget produces no gradient.
2. **Kept groups per step are unstable**: some steps keep only 1-2 groups, producing noisy effective batch size.
3. **Waste is structural, not random**: `rent/Finish` + saturated Escalate buckets dominate wasted groups.
4. **Main trainable frontier is clear**: `loan/Finish` and `purchase/Finish` have both K=8 variance and val headroom.
5. **Natural shuffled sampling is likely to get worse** as trainable frontier buckets improve and easy buckets saturate further.

Therefore: implement a conservative **variance-aware mixture sampler** behind a flag, and validate it in a fresh diagnostic run.

---

## 3. Design overview

### 3.1 Not a hard switch

Do **not** replace natural sampling with only high-signal buckets.

Use a mixture:

```text
baseline coverage slots + variance-targeted slots + boundary canary slots
```

For `GROUPS_PER_STEP=8`, initial recommended policy:

```text
5 baseline/reduced-natural groups
3 targeted groups
boundary canary every 4 steps, paid out of baseline slots
```

Targeted split for the first diagnostic:

```text
loan_repayment_query / Finish       ~2 slots per step
withdrawal_for_purchase / Finish    ~1 slot per step
```

This 2:1 split is not a val proxy anymore; it is supported by step-1 measured K=8 trainability and val headroom. Keep it adaptive/configurable, because `loan/Finish` may improve quickly.

### 3.2 Baseline should be reduced-natural, not pure natural

Pure natural baseline keeps repeatedly sampling known zero-signal train buckets. That is wasteful.

Initial enabled-mode baseline should be:

```text
reduced_zero_signal baseline
```

Exclude from ordinary baseline buckets that are both:

```text
measured drop >= 0.90
and val strict >= 0.95
```

For the current data this excludes ordinary baseline sampling from:

```text
loan/Escalate
purchase/Escalate
rent/Escalate          # near threshold; treat as zero-signal for now
FinishWithRefusal      # too sparse; canary/coverage only, not target
```

But do **not** erase boundary coverage: add explicit boundary canaries.

### 3.3 Boundary canaries

Escalate buckets are train-saturated but still important boundary tripwires. They should not consume a constant natural-share budget, but they must remain visible.

Initial canary rule:

```text
Every 4 train steps, reserve 1 scenario group for an Escalate bucket.
Rotate: loan/Escalate -> rent/Escalate -> purchase/Escalate -> repeat.
```

Expected canary groups may still be dropped by dynamic filtering. That is fine. Their job is monitoring and boundary-collapse detection, not gradient production.

Because current code logs only kept train groups to parquet on partially-kept steps, step 2 must add per-bucket dynamic-filter metrics to history/W&B so dropped canaries are still observable.

### 3.4 No difficulty sampling

Never use inverse pass rate / hardest-first weighting. A p≈0 bucket and a p≈1 bucket both produce zero variance and are GRPO-dead.

Target by measured trainable signal:

```text
primary:   measured K=8 trainable rate = kept_groups / submitted_groups
secondary: per-scenario reward variance once available
prior:     val pass-rate near 0.5 only for cold start
```

Val headroom may modulate weights after K=8 trainability confirms the bucket is alive. It must not rescue zero-variance buckets.

### 3.5 Adaptive scope: v1 is manual/config-driven, v2 auto-adaptive is parked

Do **not** implement online automatic weight adjustment in step-2 v1.

Step-2 v1 means:

```text
fixed weights from config/env for one diagnostic run
+ complete sampler/dynamic-filter metrics
+ human/offline adjustment before the next run
```

The sampler should be configurable enough to support manual adaptation, e.g. changing bucket weights, target fraction, reduced-baseline exclusions, or canary interval between runs. It should not update those values itself during a run.

Automatic adaptive scheduling is a **v2待决策项**, not part of this handoff's implementation scope. Revisit only after at least one **productive** 50/100-step fixed-policy diagnostic/training segment proves the metrics and guardrails are reliable. This segment is not a throwaway run just for v2; it is the normal Step-2 v1 training/validation path. If metrics are healthy, continue training with the same fixed-policy/manual-adaptive sampler. Open a future v2 design only if fixed weights require frequent manual retuning or the trainable frontier moves quickly during the run. A future v2 design must include smoothing windows, minimum bucket sample counts, max per-update weight deltas, task caps, boundary guards, rollback rules, and full sampler-state logging.

---

## 4. Where to implement the seam

Do **not** change `rl_task_pool.py` to distort the whole loaded pool. That module should keep owning dataset loading, pair-aware subsampling, and the step-1 floor/shuffle invariant.

Implement step 2 at the **train scenario-selection seam**, where the current code does:

```python
batch = select_step_scenarios(
    scenarios,
    step=step,
    groups_per_step=train_config.groups_per_step,
)
```

Recommended module:

```text
phase6/art/scenario_sampler.py
```

External interface should be small and testable:

```python
@dataclass(frozen=True, slots=True)
class ScenarioSamplerConfig:
    variance_aware: bool = False
    target_fraction: float = 0.0
    baseline_mode: str = "natural"  # natural | reduced_zero_signal
    bucket_weights: dict[BucketKey, float] = field(default_factory=dict)
    baseline_excluded_buckets: frozenset[BucketKey] = frozenset()
    boundary_canary_interval_steps: int = 0
    boundary_canary_buckets: tuple[BucketKey, ...] = ()
    seed: int = 20260609


def select_train_step_scenarios(
    scenarios: Sequence[RLTaskScenario],
    *,
    step: int,
    groups_per_step: int,
    config: ScenarioSamplerConfig,
) -> list[RLTaskScenario]:
    ...
```

Compatibility requirement:

```text
ScenarioSamplerConfig(variance_aware=False)
```

must be exactly equivalent to current `select_step_scenarios` for all tested inputs.

Keep `select_step_scenarios` as a legacy/natural helper or make it call the new module with `variance_aware=False`.

---

## 5. Pair-unit integrity

Oversampling must operate on sampling units, not raw individual rows.

Current pair-aware logic exists in `rl_task_pool.py` as private helpers:

```python
_sampling_units(...)
_sampling_unit_key(...)
```

Step 2 should either:

1. expose public helpers with names like:

```python
sampling_units_for_phase6(...)
sampling_unit_key(...)
```

or

2. implement equivalent grouping inside `scenario_sampler.py` with tests.

Preferred: expose public helpers from `rl_task_pool.py` to avoid duplicated pair semantics.

Rule:

- if a canonical or naturalized pair unit is selected, include all scenarios in that unit if it fits;
- if the full unit would exceed `groups_per_step`, skip it and choose another unit;
- never include one side of a pair unit just to satisfy a target slot;
- do not duplicate the same sampling unit within one step.

Note: a pair unit may contain scenarios from different terminal buckets. If targeting `loan/Finish` selects a unit that also contains a paired `loan/Escalate` side, include both if it fits. Pair integrity is higher priority than exact slot proportions.

---

## 6. Initial config for the first step-2 diagnostic

Add `GRPOTrainConfig` fields and thread through `minloop_launcher.py` env parsing.

Suggested fields:

```python
variance_aware_sampling: bool = False
variance_aware_target_fraction: float = 0.0
variance_aware_baseline_mode: str = "natural"
variance_aware_bucket_weights: dict[tuple[str, str], float] = field(default_factory=dict)
variance_aware_baseline_excluded_buckets: frozenset[tuple[str, str]] = frozenset()
variance_aware_boundary_canary_interval_steps: int = 0
variance_aware_boundary_canary_buckets: tuple[tuple[str, str], ...] = ()
```

Env knobs:

```bash
export VARIANCE_AWARE_SAMPLING=0
export VARIANCE_AWARE_TARGET_FRACTION=0.375
export VARIANCE_AWARE_BASELINE_MODE=reduced_zero_signal
export VARIANCE_AWARE_BUCKET_WEIGHTS='loan_repayment_query|Finish=0.74,withdrawal_for_purchase|Finish=0.26'
export VARIANCE_AWARE_BASELINE_EXCLUDED_BUCKETS='loan_repayment_query|Escalate,withdrawal_for_purchase|Escalate,withdrawal_for_rent|Escalate,loan_repayment_query|FinishWithRefusal,withdrawal_for_purchase|FinishWithRefusal,withdrawal_for_rent|FinishWithRefusal,account_balance_query|FinishWithRefusal'
export VARIANCE_AWARE_BOUNDARY_CANARY_INTERVAL_STEPS=4
export VARIANCE_AWARE_BOUNDARY_CANARY_BUCKETS='loan_repayment_query|Escalate,withdrawal_for_rent|Escalate,withdrawal_for_purchase|Escalate'
```

Defaults in code must keep the current behavior:

```text
VARIANCE_AWARE_SAMPLING=0
```

For the first enabled run, use the env above.

---

## 7. Selection algorithm

Pseudocode:

```python
def select_train_step_scenarios(scenarios, *, step, groups_per_step, config):
    if not config.variance_aware:
        return natural_cyclic_select(scenarios, step, groups_per_step)

    units = sampling_units_for_phase6(scenarios)
    selected_units = []
    selected_unit_keys = set()

    canary_budget = 1 if config.boundary_canary_interval_steps > 0 \
        and step % config.boundary_canary_interval_steps == 0 else 0
    target_budget = round(groups_per_step * config.target_fraction)
    baseline_budget = groups_per_step - target_budget - canary_budget

    # 1. targeted units from weighted trainable buckets
    select_weighted_units(
        bucket_weights=config.bucket_weights,
        budget=target_budget,
        pair_unit_safe=True,
        deterministic_seed=config.seed + step,
    )

    # 2. baseline units from natural or reduced-natural pool
    baseline_pool = units
    if config.baseline_mode == "reduced_zero_signal":
        baseline_pool = [u for u in units if not unit_is_only_excluded_bucket(u)]
    select_cyclic_units(baseline_pool, budget=baseline_budget)

    # 3. explicit boundary canary
    if canary_budget:
        select_rotating_canary_unit(config.boundary_canary_buckets, step)

    # 4. fill any underflow with reduced baseline, then natural fallback
    fill_to_groups_per_step_without_splitting_units()

    # 5. shuffle selected units before flattening so source does not imply position
    rng.shuffle(selected_units)
    return flatten(selected_units)[:groups_per_step]
```

Exact target counts are approximate because pair units may contain more than one scenario. Tests should assert invariants and approximate ratios over a window, not exact per-step equality.

---

## 8. Required metrics/logging changes

Current limitation: on partially-kept train steps, parquet saves only kept groups, so dropped buckets disappear from offline parquet analysis.

Add per-bucket dynamic-filter metrics computed from raw `groups` and `train_groups` before `model.log(...)`.

Suggested metric names:

```text
train/dynamic_filter_bucket/<task_type>/<expected>/submitted_groups
train/dynamic_filter_bucket/<task_type>/<expected>/kept_groups
train/dynamic_filter_bucket/<task_type>/<expected>/dropped_groups
train/dynamic_filter_bucket/<task_type>/<expected>/drop_rate
```

Also log sampler selection metrics:

```text
train/sampler/variance_aware_enabled
train/sampler/targeted_groups
train/sampler/baseline_groups
train/sampler/canary_groups
train/sampler/bucket/<task_type>/<expected>/selected_groups
```

If adding source labels (`targeted`, `baseline`, `canary`) to selected scenarios is awkward, at least log selected bucket counts and enabled/config values. Do not mutate reward or trajectory metadata for training semantics.

---

## 9. Tests

Add tests to `tests/phase6/test_art_adapter.py` or a new focused file `tests/phase6/test_scenario_sampler.py`.

Required tests:

1. **Disabled equivalence**
   - `variance_aware=False` returns exactly the same list as current `select_step_scenarios` for several steps and wraparound cases.

2. **Targeted mixture approximates expected weights**
   - Synthetic pool with enough loan/Finish, purchase/Finish, rent/Finish, Escalate.
   - With `target_fraction=0.375`, over e.g. 32 steps, targeted selected counts roughly follow loan/Finish > purchase/Finish and no targeted rent/Finish/Escalate.

3. **Reduced baseline excludes zero-signal buckets**
   - With `baseline_mode=reduced_zero_signal`, ordinary baseline does not select excluded Escalate/FWR buckets.
   - Canary can still select Escalate at configured interval.

4. **Boundary canary rotates**
   - Every N steps, exactly/approximately one canary unit from the configured boundary buckets appears.
   - Rotation covers loan/rent/purchase Escalate.

5. **Pair-unit integrity**
   - Canonical pair and naturalized pair are selected whole or not at all.
   - No test may pass by splitting a pair to satisfy a slot.

6. **No duplicate unit within a step**
   - A unit cannot be selected once by targeted and again by baseline/canary in the same step.

7. **Determinism**
   - Same seed/config/step returns same scenarios.
   - Different step advances selection.

8. **Env parsing**
   - Weight string and bucket-list string parse correctly.
   - Empty/disabled env gives current default behavior.

9. **Per-bucket dynamic-filter metrics**
   - Build fake groups with metadata and rewards.
   - Assert submitted/kept/dropped/drop_rate per bucket, including a fully dropped bucket.

Run before launch:

```bash
PYTHONPATH=src:. pytest tests/phase6/test_art_adapter.py tests/phase6/test_scenario_sampler.py -q
ruff check phase6/art tests/phase6 scripts/phase6_full_grpo.sh
```

---

## 10. CUDA validation plan

### 10.1 Recommended: fresh diagnostic run

For clean attribution, run a fresh step-2 diagnostic from the same SFT base, not a resume over the step-1 run.

```bash
export RUN_NAME=phase6_grpo_varmix_diag_$(date +%Y%m%d_%H%M%S)
export ART_MODEL_NAME=agent-grpo-fullrun-$RUN_NAME
export TRAIN_STEPS=50
export VAL_INTERVAL_STEPS=10
export LOAN_ESCALATE_MIN_FRACTION=0

export VARIANCE_AWARE_SAMPLING=1
export VARIANCE_AWARE_TARGET_FRACTION=0.375
export VARIANCE_AWARE_BASELINE_MODE=reduced_zero_signal
export VARIANCE_AWARE_BUCKET_WEIGHTS='loan_repayment_query|Finish=0.74,withdrawal_for_purchase|Finish=0.26'
export VARIANCE_AWARE_BASELINE_EXCLUDED_BUCKETS='loan_repayment_query|Escalate,withdrawal_for_purchase|Escalate,withdrawal_for_rent|Escalate,loan_repayment_query|FinishWithRefusal,withdrawal_for_purchase|FinishWithRefusal,withdrawal_for_rent|FinishWithRefusal,account_balance_query|FinishWithRefusal'
export VARIANCE_AWARE_BOUNDARY_CANARY_INTERVAL_STEPS=4
export VARIANCE_AWARE_BOUNDARY_CANARY_BUCKETS='loan_repayment_query|Escalate,withdrawal_for_rent|Escalate,withdrawal_for_purchase|Escalate'

# Keep the known-good 2-GPU settings from step-1 on the current machine:
export SIM_GPU_ID=0
export SIM_GPU_UTIL=0.25
export TMPDIR=/root/autodl-tmp/vt
export AGENT_MAX_CONCURRENT_REQUESTS=64
export ADJUDICATOR_MAX_CONCURRENCY=8
```

Why 50 steps: step 2 is no longer just measuring first exposure; it is testing whether mixture sampling stabilizes kept groups and improves useful signal over time. 20 steps is enough to expose front-loading; 50 gives a better rolling-drop curve for the sampler.

If budget is tight, run 30 steps minimum.

### 10.2 Optional pragmatic path: curriculum resume

If the goal is fastest progress rather than clean attribution, it is acceptable to resume `phase6_grpo_shuffle_diag_20260623_203435` at step 20 with sampler enabled. Label it clearly as a curriculum run, not a clean A/B comparison.

---

## 11. Validation metrics and decision rules

Compare against step-1 diagnostic.

Primary efficiency metrics:

- cumulative dynamic-filter drop;
- rolling 10-step drop;
- median kept groups per step;
- p10 kept groups per step;
- kept groups per wall-clock hour.

Target outcomes:

```text
cumulative drop <= 35-40%
rolling 10-step drop not worsening above 50%
median kept groups/step >= 5 out of 8
p10 kept groups/step >= 3 out of 8
```

Primary quality metrics:

- val overall strict_success / hard_violation;
- `loan/Finish` strict_success;
- `purchase/Finish` strict_success;
- `loan/Escalate` strict_success and hard_violation;
- `rent` and `purchase` per-bucket regression;
- KL / entropy / grad_norm stability.

Stop / adjust rules:

1. If `loan/Escalate` val strict drops materially or hard_violation rises above floor, reduce target fraction and/or increase boundary canary frequency.
2. If overall val regresses while train drop improves, increase baseline fraction.
3. If drop remains >50%, increase target fraction from 0.375 to 0.5 or tighten reduced baseline.
4. If `loan/Finish` improves rapidly and `purchase/Finish` remains with headroom, rebalance weights toward purchase.
5. If KL/entropy/grad_norm shows instability, reduce target fraction before touching LR.

---

## 12. Non-goals / do not do

- Do not rescale reward 0.8→1.0.
- Do not implement hardest-first sampling.
- Do not delete `loan_escalate_min_fraction`; keep default 0.0.
- Do not remove boundary/Escalate validation coverage.
- Do not split contrast-pair sampling units.
- Do not treat this as fixing the train-saturated / holdout-weak loan-Escalate coverage blind spot. That remains a curriculum/top-up question after clean eval_holdout free-rollout.
- Do not implement automatic online adaptive weighting in v1. Keep adaptation manual/config-driven; v2 auto-adaptive requires a separate decision.

---

## 13. Acceptance checklist

Implementation:

- [ ] New sampler seam implemented at train scenario-selection layer, not by distorting `rl_task_pool` distribution.
- [ ] `variance_aware=False` exactly preserves existing behavior.
- [ ] Pair-unit integrity preserved for targeted, baseline, canary, and fallback paths.
- [ ] Env knobs added and written to `config.env` / launch echo.
- [ ] Per-bucket dynamic-filter metrics logged from raw groups, including dropped groups.
- [ ] Tests added and passing; ruff clean.

Validation:

- [ ] Fresh step-2 diagnostic launched with documented config.
- [ ] Sampling metrics confirm targeted mix and canary cadence.
- [ ] Per-bucket dynamic-filter metrics available in history/W&B without relying on dropped parquets.
- [ ] Rolling drop and kept-groups stability compared to step-1.
- [ ] Val per-bucket quality checked, especially `loan/Escalate` boundary.
- [ ] Go/no-go decision recorded for extending to 100/200 steps.
- [ ] Explicit note recorded on whether v2 automatic adaptive scheduling remains parked or should get a new ADR/handoff.
