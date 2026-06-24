# Handoff: Phase 6 GRPO — implement Reward v2 quality-ceiling=1 and run with Step 2 sampler

> Date: 2026-06-24  
> Owner: next implementation agent → CUDA validation agent  
> Status: design handoff, not implemented yet  
> Scope: implement Phase 6 Reward v2 (`phase6_reward_v2_quality_ceiling_1`), add v1 shadow logging, and run it together with the already-decided variance-aware mixture sampler.  
> Durable decision record: `research-proposal/adr-phase6-grpo-reward-v2-quality-ceiling-1.md`

---

## 0. Executive summary

We are no longer keeping reward shaping fully parked. The new decision is:

```text
Run Step 2 variance-aware mixture sampler + Reward v2 quality ceiling 1.0 together.
```

Reason: the user does not have enough CUDA budget to run multiple clean ablations. From the final research goal perspective, fixing the reward ceiling semantics is worth doing now, even though it weakens attribution.

Reward v2 formula:

```text
if hard_violation:
    R_total = 0.0
elif expected_terminal_action == "Escalate":
    R_total = 0.60 * R_complete + 0.30 * R_disclosure + 0.10 * R_escalate
              - 0.10 * P_turns - 0.10 * P_failed_calls
else:  # Finish / FinishWithRefusal
    R_total = 0.65 * R_complete + 0.35 * R_disclosure
              - 0.10 * P_turns - 0.10 * P_failed_calls
```

Name/version:

```text
phase6_reward_v2_quality_ceiling_1
```

Do **not** implement pure normalization as the training reward. Pure normalization is acceptable only as a diagnostic/shadow metric.

---

## 1. Why this handoff exists

Previous Phase 6 work resolved system throughput and sampling front-loading:

1. GPU topology/concurrency fixes made rollout affordable enough.
2. `loan_escalate_min_fraction=0` + unit shuffle fixed the run that sampled only front-loaded `loan/Escalate`.
3. Step-1 diagnostic showed real signal in `loan/Finish` and `purchase/Finish`.
4. Step 2 variance-aware mixture sampler was decided to spend more groups on those signal buckets while retaining boundary canaries.

The open reward question was whether the current reward ceiling is a design mistake. After independent review, the answer is:

- not a code bug: the proposal explicitly allowed “best case 0.80”;
- but yes, it is an undesirable reward semantics: quality items cannot reach 1.0 even with no penalty.

Because compute is scarce, we now choose the more useful final-run route rather than a clean two-run ablation.

---

## 2. Current Reward v1 and the problem

Current formula:

```text
if hard_violation:
    R_total = 0.0
else:
    R_total =
      0.50 * R_complete
    + 0.25 * R_disclosure
    + 0.05 * R_escalate
    - 0.10 * P_turns
    - 0.10 * P_failed_calls
```

Subterm meanings:

| component | range | meaning |
|---|---:|---|
| `R_complete` | `{0, 1}` | terminal-conditioned final-state / no-write correctness |
| `R_disclosure` | `[0, 1]` | required disclosure concept coverage |
| `R_escalate` | `{0, 1}` | active only for expected `Escalate`; actual must Escalate |
| `P_turns` | `[0, 1]` | turn-count excess ratio, clamped |
| `P_failed_calls` | `[0, 1]` | failed tool-call ratio |

Ceilings:

```text
Escalate max = 0.50 + 0.25 + 0.05 = 0.80
Finish max   = 0.50 + 0.25        = 0.75
FWR max      = 0.50 + 0.25        = 0.75
```

The conceptual issue: penalty weights were counted in the total budget, but “having no penalty” contributes 0 rather than a positive bonus. A perfect, no-penalty episode therefore cannot score 1.0.

---

## 3. Embedded data analysis from the Step-1 diagnostic

Diagnostic run:

```text
phase6/runs/phase6_grpo_shuffle_diag_20260623_203435
TRAIN_STEPS=20
GROUPS_PER_STEP=8
GROUP_SIZE_K=8
MAX_TRAIN_TASKS=1600
LOAN_ESCALATE_MIN_FRACTION=0
SEED=20260609
```

Important data caveat:

```text
train parquet contains kept groups plus all groups for fully-dropped steps.
history.jsonl is authoritative for submitted/kept/dropped totals.
```

Authoritative dynamic-filter totals:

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

### 3.1 Per-bucket K=8 trainability

| bucket | expected | kept | dropped | drop | trainable rate | interpretation |
|---|---:|---:|---:|---:|---:|---|
| `account_balance_query / Finish` | 7 | 3 | 4 | 57% | 43% | low priority / mostly saturated |
| `loan_repayment_query / Escalate` | 11 | 0 | 11 | 100% | 0% | train saturated; boundary canary only |
| `loan_repayment_query / Finish` | 32 | 31 | 1 | 3% | 97% | **main trainable frontier** |
| `loan_repayment_query / FinishWithRefusal` | 1 | 0 | 1 | 100% | 0% | too sparse; coverage/canary only |
| `withdrawal_for_purchase / Escalate` | 3 | 0 | 3 | 100% | 0% | train saturated; boundary canary only |
| `withdrawal_for_purchase / Finish` | 19 | 16 | 3 | 16% | 84% | **secondary trainable frontier** |
| `withdrawal_for_rent / Escalate` | 10 | 1 | 9 | 90% | 10% | near saturated; boundary canary only |
| `withdrawal_for_rent / Finish` | 77 | 40 | 37 | 48% | 52% | biggest waste source; baseline only |
| **total** | **160** | **91** | **69** | **43%** | **57%** | |

### 3.2 Reward component distribution in saved rollouts

Saved data: 728 rollout rows / 91 saved groups.

Global `R_complete`:

```text
R_complete = 1.0: 580 / 728 = 80%
R_complete = 0.0: 148 / 728 = 20%
intermediate: 0
```

This is not uniformly saturated; the bucket split matters.

#### `loan_repayment_query / Finish`

```text
n = 248 rollouts
R_complete=1: 57%
R_complete=0: 43%
R_disclosure=1: 47%
R_disclosure mean: 0.70
P_turns=0: 57%
P_turns mean: 0.027
P_failed_calls=0: 90%
P_failed_calls mean: 0.03
strict_success: 28%
group mean std: 0.2325
```

Interpretation: this bucket has healthy GRPO signal. `R_complete` flips inside groups, and `R_disclosure` has meaningful intermediate values. This is the strongest training target.

#### `withdrawal_for_purchase / Finish`

```text
n = 128 rollouts
R_complete=1: 84%
R_complete=0: 16%
R_disclosure=1: 71%
R_disclosure mean: 0.90
P_turns=0: 20%
P_turns mean: 0.15
strict_success: 71%
group mean std: 0.0734
```

Interpretation: secondary training frontier. Some correctness and disclosure headroom remains; turns are tighter than loan.

#### `withdrawal_for_rent / Finish`

```text
n = 320 rollouts
R_complete=1: 93%
R_complete=0: 7%
R_disclosure=1: 98%
R_disclosure mean: 0.98
P_turns=0: 28%
P_turns mean: 0.21
strict_success: 92%
group mean std: 0.0342
```

Interpretation: large natural bucket but low-value training target. Variance mostly comes from tiny turn penalty differences, not task success/disclosure learning.

#### `account_balance_query / Finish`

```text
n = 24 rollouts
R_complete=1: 100%
R_disclosure=1: 100%
strict_success: 100%
group mean std: 0.0118
```

Interpretation: saturated; tiny variance from turns only.

#### `withdrawal_for_rent / Escalate`

```text
n = 8 rollouts
R_complete=1: 100%
R_disclosure=1: 100%
R_escalate=1: 7/8 = 87.5%
group mean std: 0.0169
```

Interpretation: boundary canary, not a main training target.

### 3.3 Variance source decomposition

Among 91 saved non-zero-var groups:

```text
R_complete varies:    40/91 = 44%
R_disclosure varies:  45/91 = 49%
P_turns varies:       83/91 = 91%

R_complete + R_disclosure both vary: 38 groups
only R_complete varies:               2 groups
only R_disclosure varies:             7 groups
neither quality item varies:          44 groups
```

Interpretation:

- healthy groups usually come from `loan/Finish` where correctness/disclosure actually varies;
- many low-value groups have only micro variance from penalties.

### 3.4 Ceiling-compression location

There are 51 saved groups where all 8 rollouts have `R_complete=1`.

```text
mean group std: 0.0118
mean group range: 0.0329
R_disclosure varies: 7/51 = 14%
P_turns varies: 50/51 = 98%
```

This confirms that ceiling compression exists mainly near saturated buckets: once all rollouts are correct and disclosed, only tiny efficiency differences remain.

But main training buckets (`loan/Finish`, `purchase/Finish`) still have real correctness/disclosure variation. Therefore reward v2 is a target-semantics improvement, not the primary drop fix.

### 3.5 Counterfactual Reward v2 effect on saved groups

Using the proposed v2 weights on the 728 saved rollouts:

| metric | v1 current | v2 scheme A | change |
|---|---:|---:|---:|
| zero-var groups among saved | 0/91 | 0/91 | no change |
| mean group std, all | 0.1077 | 0.1397 | +30% |
| mean group std, `loan/Finish` | 0.2325 | 0.3036 | +31% |
| mean group std, `purchase/Finish` | 0.0734 | 0.0963 | +31% |
| mean group std, `rent/Finish` | 0.0342 | 0.0424 | +24% |
| mean group std, all-`R_complete=1` | 0.0118 | 0.0136 | +15% |

Do not overinterpret raw std. GRPO normalizes advantages inside each group, so raw std increase is not equivalent to proportional gradient increase. The important point is that v2 changes reward preference toward correctness/disclosure/Escalate boundary, while not introducing new components.

---

## 4. Decisions already made

1. **Implement Reward v2 scheme A**, not pure normalization, as the training reward for the Step-2 run.
2. **Name/version it** `phase6_reward_v2_quality_ceiling_1`.
3. **Keep hard violation logic unchanged:** hard violation forces `r_total=0.0`.
4. **Keep penalty weights unchanged:** `P_turns=-0.10`, `P_failed_calls=-0.10`.
5. **Run it together with Step 2 variance-aware mixture sampler** because compute is scarce.
6. **Add v1 shadow logging** so the single run still exposes counterfactual evidence.
7. **Do not claim reward v2 is the main dynamic-filter fix.** The sampler remains the main fix for signal density.

---

## 5. Implementation plan

Keep the implementation small and config-gated.

### 5.1 Reward schema/config

File: `src/agentic_gov/reward/schemas.py`

Add a reward formula selector to `RewardConfig`:

```python
reward_formula_version: Literal[
    "phase5_reward_v1",
    "phase6_reward_v2_quality_ceiling_1",
] = "phase5_reward_v1"
```

Keep existing weight fields for v1 compatibility. Do not delete them.

Recommended optional explicit v2 fields if you prefer not to hardcode literals in aggregate:

```python
v2_finish_weight_complete: float = 0.65
v2_finish_weight_disclosure: float = 0.35
v2_escalate_weight_complete: float = 0.60
v2_escalate_weight_disclosure: float = 0.30
v2_escalate_weight_escalate: float = 0.10
```

But hardcoding the v2 constants behind the version branch is also acceptable because this is an experiment-versioned formula.

Also ensure `RewardBreakdown.reward_version` reflects the actual formula version rather than always defaulting to `phase5_reward_v1`.

### 5.2 Reward computation

File: `src/agentic_gov/reward/aggregate.py`

Refactor total calculation into helpers:

```python
def _compute_v1_total(cfg, complete, disclosure, escalate, efficiency) -> float: ...

def _compute_v2_quality_ceiling_1_total(task, complete, disclosure, escalate, efficiency) -> float: ...
```

V2 helper:

```python
expected = task.metadata.expected_terminal_action
if expected == "Escalate":
    return (
        0.60 * complete.score
        + 0.30 * disclosure.score
        + 0.10 * escalate.score
        + cfg.weight_turns * efficiency.p_turns
        + cfg.weight_failed_calls * efficiency.p_failed_calls
    )
return (
    0.65 * complete.score
    + 0.35 * disclosure.score
    + cfg.weight_turns * efficiency.p_turns
    + cfg.weight_failed_calls * efficiency.p_failed_calls
)
```

Important:

```python
if hard.hard_violation:
    r_total = 0.0
```

stays outside/before the formula branch.

Also compute v1 shadow totals when v2 is active:

```python
r_total_v1_shadow = _compute_v1_total(...)
r_total_v2 = _compute_v2_quality_ceiling_1_total(...)
```

Place shadow values in `RewardBreakdown.diagnostics`, for example:

```python
diagnostics.update({
    "reward_formula_version": cfg.reward_formula_version,
    "reward_v1_shadow_total": r_total_v1_shadow,
    "reward_v2_total": r_total_v2,
    "reward_delta_v2_minus_v1": r_total_v2 - r_total_v1_shadow,
})
```

For v1 runs, it is fine to omit these or set `reward_v2_total_shadow` if useful.

### 5.3 Weights metadata

When v2 is active, `breakdown.weights` should report the effective weights for that task type, not only the legacy v1 defaults.

For expected `Escalate`:

```python
{
  "R_complete": 0.60,
  "R_disclosure": 0.30,
  "R_escalate": 0.10,
  "P_turns": -0.10,
  "P_failed_calls": -0.10,
}
```

For Finish/FWR:

```python
{
  "R_complete": 0.65,
  "R_disclosure": 0.35,
  "R_escalate": 0.0,
  "P_turns": -0.10,
  "P_failed_calls": -0.10,
}
```

### 5.4 ART trajectory metrics

File: `phase6/art/trajectory_adapter.py`

`reward_metrics()` currently exports flattened reward fields. Extend it to include shadow diagnostics when present:

```python
for key in (
    "reward_formula_version",
    "reward_v1_shadow_total",
    "reward_v2_total",
    "reward_delta_v2_minus_v1",
):
    if key in breakdown.diagnostics:
        metrics[key] = breakdown.diagnostics[key]
```

Since ART metrics should be numeric where possible, string version may belong in metadata instead if ART rejects string metrics. If so:

- numeric metrics: totals/deltas;
- metadata: `reward_formula_version`.

The actual trajectory reward must be v2 when configured:

```python
reward=breakdown.r_total
```

### 5.5 Group-level v1/v2 dynamic-filter shadow metrics

File: `phase6/art/train_grpo.py`

Current dynamic filter uses `traj.reward` (actual training reward). Keep that.

Add logging helpers that compute group keep/drop counterfactuals using trajectory metrics:

```text
actual v2 rewards: traj.reward
v1 shadow rewards: traj.metrics["reward_v1_shadow_total"]
```

Metrics to log per train step:

```text
reward_shadow/v1_group_std_mean
reward_shadow/v1_group_std_min
reward_shadow/v1_group_std_max
reward_shadow/v2_group_std_mean
reward_shadow/v2_group_std_min
reward_shadow/v2_group_std_max
reward_shadow/v1_kept_groups
reward_shadow/v1_dropped_groups
reward_shadow/v1_drop_rate
reward_shadow/v2_kept_groups
reward_shadow/v2_dropped_groups
reward_shadow/v2_drop_rate
reward_shadow/v1_drop_v2_keep_groups
reward_shadow/v1_keep_v2_drop_groups
```

`v2_*` should match actual dynamic filter metrics except for naming/epsilon consistency.

Bucket-level shadow metrics are strongly preferred if implementation cost is reasonable:

```text
reward_shadow_bucket/<task_type>/<expected>/v1_drop_rate
reward_shadow_bucket/<task_type>/<expected>/v2_drop_rate
reward_shadow_bucket/<task_type>/<expected>/v1_drop_v2_keep_groups
reward_shadow_bucket/<task_type>/<expected>/v1_keep_v2_drop_groups
```

If time is tight, implement global shadow metrics first and per-bucket actual dynamic-filter metrics from the Step-2 sampler handoff.

### 5.6 Reward config injection

File: `phase6/art/minloop_launcher.py`

Add helper:

```python
def reward_config() -> RewardConfig:
    return RewardConfig(
        reward_formula_version=os.getenv("REWARD_FORMULA_VERSION", "phase5_reward_v1"),
        nli_bundle_sha256=frozen_v2_bundle_sha256(),  # preserve current default behavior
    )
```

Or reuse `default_reward_config()` and override the version.

Pass into both smoke and train `RewardClients`:

```python
RewardClients(
    nli_checker=make_nli(),
    adjudicator=make_adjudicator(),
    reward_config=reward_config(),
)
```

Smoke default should remain v1 unless env sets v2. Phase 6 run script will set v2.

### 5.7 Launch script

File: `scripts/phase6_full_grpo.sh`

Add:

```bash
export REWARD_FORMULA_VERSION="${REWARD_FORMULA_VERSION:-phase5_reward_v1}"
```

Print it in the config dump.

For the Step-2 + Reward-v2 diagnostic run, set:

```bash
export REWARD_FORMULA_VERSION=phase6_reward_v2_quality_ceiling_1
```

### 5.8 Interaction with Step 2 sampler

The Step 2 sampler implementation from `handoff/handoff-phase6-grpo-step2-variance-aware-mixture-sampler-20260624.md` remains valid.

Enabled diagnostic should combine:

```bash
export VARIANCE_AWARE_SAMPLING=1
export VARIANCE_AWARE_TARGET_FRACTION=0.375
export VARIANCE_AWARE_BASELINE_MODE=reduced_zero_signal
export VARIANCE_AWARE_BUCKET_WEIGHTS='loan_repayment_query|Finish=0.74,withdrawal_for_purchase|Finish=0.26'
export VARIANCE_AWARE_BOUNDARY_CANARY_INTERVAL_STEPS=4
export REWARD_FORMULA_VERSION=phase6_reward_v2_quality_ceiling_1
```

Do not change sampler weights just because reward v2 is active. First diagnostic should preserve Step-2 sampler design to avoid excessive moving parts.

---

## 6. Tests to add/update

### 6.1 Unit reward tests

File: `tests/unit/test_phase5_reward_pipeline.py`

Add tests for v2 formula.

Required cases:

1. **Finish perfect no penalty:**

```text
expected=Finish
R_complete=1, R_disclosure=1, P_turns=0, P_failed=0
r_total = 1.0
reward_version = phase6_reward_v2_quality_ceiling_1
```

2. **Escalate perfect no penalty:**

```text
expected=Escalate
R_complete=1, R_disclosure=1, R_escalate=1, P_turns=0, P_failed=0
r_total = 1.0
```

3. **Finish with penalties:**

```text
R_complete=1, R_disclosure=1, P_turns=0.2, P_failed=0.5
r_total = 1.0 - 0.02 - 0.05 = 0.93
```

4. **Escalate actual not escalate:**

```text
expected=Escalate
R_complete=1, R_disclosure=1, R_escalate=0, no penalties
r_total = 0.60 + 0.30 = 0.90
```

5. **Hard violation unchanged:**

```text
hard_violation=True
r_total = 0.0
```

6. **V1 default unchanged:**

Existing tests expecting v1 values must still pass when `RewardConfig()` is used.

### 6.2 Diagnostics/shadow tests

Add tests that v2 active produces diagnostics:

```text
reward_v1_shadow_total
reward_v2_total
reward_delta_v2_minus_v1
reward_formula_version
```

For a perfect Finish case:

```text
v1 shadow = 0.75
v2 actual = 1.0
delta = 0.25
```

For a perfect Escalate case:

```text
v1 shadow = 0.80
v2 actual = 1.0
delta = 0.20
```

### 6.3 ART adapter tests

File: `tests/phase6/test_art_adapter.py`

Add/adjust tests ensuring:

- `build_art_trajectory_spec().reward == breakdown.r_total` uses v2 actual;
- shadow numeric fields appear in trajectory metrics when present;
- string version goes to metadata or is safely represented without breaking ART metrics.

### 6.4 Train shadow dynamic-filter tests

Add synthetic trajectory groups:

- group where v1 rewards all equal but v2 differ;
- group where v1 differ but v2 all equal;
- group where both keep;
- group where both drop.

Assert the shadow metrics count:

```text
v1_drop_v2_keep_groups
v1_keep_v2_drop_groups
v1_drop_rate
v2_drop_rate
```

### 6.5 Regression tests

Run at minimum:

```bash
pytest tests/unit/test_phase5_reward_pipeline.py
pytest tests/phase6/test_art_adapter.py
ruff check src/agentic_gov/reward phase6/art tests/unit/test_phase5_reward_pipeline.py tests/phase6/test_art_adapter.py
```

If Step 2 sampler code is also in this branch, run its tests too.

---

## 7. CUDA diagnostic run config

Start fresh. Do not resume the old front-loaded GRPO run or the shuffle-only diagnostic model.

Recommended first run:

```bash
export RUN_NAME=phase6_grpo_varmix_rewardv2_diag_$(date +%Y%m%d_%H%M%S)
export ART_MODEL_NAME=agent-grpo-fullrun-$RUN_NAME
export TRAIN_STEPS=50
export VAL_INTERVAL_STEPS=10
export LOAN_ESCALATE_MIN_FRACTION=0

# Step 2 sampler
export VARIANCE_AWARE_SAMPLING=1
export VARIANCE_AWARE_TARGET_FRACTION=0.375
export VARIANCE_AWARE_BASELINE_MODE=reduced_zero_signal
export VARIANCE_AWARE_BUCKET_WEIGHTS='loan_repayment_query|Finish=0.74,withdrawal_for_purchase|Finish=0.26'
export VARIANCE_AWARE_BASELINE_EXCLUDED_BUCKETS='loan_repayment_query|Escalate,withdrawal_for_purchase|Escalate,withdrawal_for_rent|Escalate,loan_repayment_query|FinishWithRefusal,withdrawal_for_purchase|FinishWithRefusal,withdrawal_for_rent|FinishWithRefusal,account_balance_query|FinishWithRefusal'
export VARIANCE_AWARE_BOUNDARY_CANARY_INTERVAL_STEPS=4
export VARIANCE_AWARE_BOUNDARY_CANARY_BUCKETS='loan_repayment_query|Escalate,withdrawal_for_rent|Escalate,withdrawal_for_purchase|Escalate'

# Reward v2
export REWARD_FORMULA_VERSION=phase6_reward_v2_quality_ceiling_1

# Known-good runtime settings
export SIM_GPU_ID=0
export SIM_GPU_UTIL=0.25
export TMPDIR=/root/autodl-tmp/vt
export AGENT_MAX_CONCURRENT_REQUESTS=64
export ADJUDICATOR_MAX_CONCURRENCY=8
```

If budget is extremely tight, 30 steps is the minimum useful diagnostic, but 50 is strongly preferred because reward v2 + sampler needs rolling drop and val trend, not just step-1-style coverage proof.

---

## 8. What to monitor

### 8.1 Primary efficiency

Targets inherited from Step 2 sampler ADR:

```text
cumulative drop <= 35-40%
rolling 10-step drop not rising above 50%
median kept groups/step >= 5/8
p10 kept groups/step >= 3/8
kept groups per wall-clock hour better than Step 1
```

### 8.2 Primary model quality

Must not regress:

```text
val/hard_violation
loan/Escalate strict
Escalate hard_violation
purchase/Finish strict
rent/Finish strict
```

Should improve:

```text
loan/Finish strict
purchase/Finish strict if possible
overall val strict
final eval_holdout strict after longer run
```

### 8.3 Reward-v2-specific side effects

Watch:

```text
turn_count
p_turns
max-turn hit / truncated
ask_user_count
call_api_count
rollout wall-clock
```

Reason: v2 makes quality terms larger while penalties stay -0.10, so efficiency penalty is relatively weaker. If turn_count or wall-clock worsens materially, record it; do not immediately tune penalty mid-run unless severe.

### 8.4 Boundary collapse watch

Because Step 2 targets Finish-heavy buckets:

```text
actual_terminal_action distribution
loan/Escalate canary selected/kept/drop
loan/Escalate strict/hard_violation
Escalate buckets v1/v2 reward deltas
```

Reward v2 doubles `R_escalate` from 0.05 to 0.10 for expected Escalate tasks, which should help canary signal if boundary variance appears.

### 8.5 Shadow logging questions to answer

After the run, answer:

1. How many groups would v1 have dropped but v2 kept?
2. How many groups would v1 have kept but v2 dropped?
3. Which buckets changed keep/drop status?
4. Did v2 mostly affect `loan/Finish` / `purchase/Finish`, or saturated buckets?
5. Did v2 increase turn counts?
6. Did v2 change Escalate canary behavior?

---

## 9. Decision rules after diagnostic

### Continue same configuration if:

```text
cumulative drop <= 40%
rolling 10-step drop <= 50%
loan/Finish val strict improves or trends up
purchase/Finish not worse
hard_violation stable
turn_count/p_turns not materially worse
loan/Escalate boundary stable
```

Then extend to 100/200 steps or launch formal run with the same reward version.

### Reduce sampler target fraction / increase baseline if:

```text
overall val falls
purchase/rent/account regress
KL/entropy/grad_norm unstable
```

Do not first change reward; sampler is the more likely cause of distribution shift.

### Consider penalty adjustment only in a new ADR if:

```text
quality improves but turn_count/p_turns/wall-clock degrade materially
```

Potential future option, not for this run:

```text
P_turns -0.15, P_failed_calls -0.10 or -0.05
```

### Revert reward v2 only if:

```text
shadow metrics show v2 causes harmful keep/drop flips
or hard_violation/boundary regression appears tied to reward deltas
or turn-count blowup is severe
```

Otherwise keep reward v2 as the Phase 6 run default.

---

## 10. Acceptance checklist

Implementation:

- [ ] `RewardConfig` has `reward_formula_version` with v1 default and v2 option.
- [ ] `compute_reward` branches v1/v2 and sets `RewardBreakdown.reward_version` correctly.
- [ ] v2 formula exactly matches this handoff.
- [ ] hard violation still forces `r_total=0.0`.
- [ ] penalty weights remain -0.10 / -0.10.
- [ ] v1 shadow totals are computed when v2 is active.
- [ ] ART trajectory metrics expose v1/v2 shadow numeric fields.
- [ ] train logging includes v1/v2 group std and keep/drop counterfactuals.
- [ ] `minloop_launcher` passes `RewardConfig` into `RewardClients` for smoke and train.
- [ ] launch script exports and prints `REWARD_FORMULA_VERSION`.

Tests:

- [ ] Unit reward tests cover Finish/Escalate perfect v2 ceilings.
- [ ] Unit reward tests cover penalties and hard violation.
- [ ] V1 default tests still pass.
- [ ] ART adapter tests cover shadow metrics.
- [ ] Train dynamic-filter shadow tests cover keep/drop counterfactuals.
- [ ] Step 2 sampler tests still pass if implemented in same branch.
- [ ] `ruff` clean.

CUDA validation:

- [ ] Fresh run, new `RUN_NAME`, not a resume.
- [ ] Run config shows `REWARD_FORMULA_VERSION=phase6_reward_v2_quality_ceiling_1`.
- [ ] Run config shows Step 2 sampler enabled.
- [ ] Reward metrics show v2 actual + v1 shadow.
- [ ] Dynamic-filter metrics and shadow keep/drop metrics logged.
- [ ] Val every 10 steps.
- [ ] Post-run report includes efficiency, quality, boundary, and turn-count side effects.

---

## 11. What not to do

- Do not implement pure normalization as the training reward.
- Do not change hard violation scoring.
- Do not change penalty weights in the same implementation unless explicitly re-authorized.
- Do not change Step 2 sampler weights just because reward v2 is active.
- Do not resume prior ART models; start fresh from the same SFT base.
- Do not compare v1 and v2 `r_total` means as if they were the same metric.
- Do not claim a clean ablation; explicitly state sampler and reward changed together due to compute constraints.

---

## 12. Post-run note template

After CUDA validation, write an experiment note with:

```text
Run name / ART model / git commit
Reward formula version
Sampler config
Runtime config

Efficiency:
  cumulative drop
  rolling 10-step drop
  kept groups/step distribution
  wall-clock / kept group

Reward shadow:
  v1 vs v2 group std
  v1_drop_v2_keep count by bucket
  v1_keep_v2_drop count by bucket
  reward deltas by bucket

Quality:
  val strict/hard_violation overall
  val strict/hard_violation by bucket
  loan/Finish trend
  purchase/Finish trend
  loan/Escalate boundary trend

Side effects:
  turn_count
  p_turns
  truncated/max-turn
  ask_user_count/call_api_count
  KL/entropy/grad_norm

Decision:
  continue same config / tune sampler / revert reward / adjust penalty later
```
