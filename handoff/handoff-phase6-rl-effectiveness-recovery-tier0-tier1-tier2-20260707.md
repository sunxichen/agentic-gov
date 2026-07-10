# Handoff: Phase 6 RL effectiveness recovery — Tier 0 stability, Tier 1 learnability, Tier 2 Escalate curriculum

> Date: 2026-07-07
> Status: ready to plan / implement after strict serving smoke, but Tier 0 can be prepared immediately
> ADR: `research-proposal/adr-phase6-rl-effectiveness-and-async-serving-gates-20260707.md`
> Experiment note: `docs/experiment-notes/025-phase6-strict-4b-async-k1-and-merged-serving-semantics-20260707.md`
> Implementation spec (2026-07-09, Tier 1/2): `phase6/spec/spec-phase6-tier1-tier2-rl-effectiveness-20260709.md`
> Tickets (2026-07-09): `phase6/tickets/tickets-phase6-tier1-tier2-20260709.md` (T1–T13; Tier 1 = T1–T8/T12, Tier 2 = T9–T11/T13)

---

## 0. One-line objective

Recover Phase 6 RL effectiveness by first preventing format collapse, then replacing the saturated training pool with learnable tasks, then building an Escalate curriculum. Do this under hand-written strict or explicitly barriered k=0 semantics before re-opening async k=1. Do not assume stock PipelineTrainer k=0 + merged serving is safe.

---

## 1. Why this handoff exists

Strict 4B baseline did not produce net RL gain:

```text
val/strict_success: 0.844 → 0.839 → 0.809 → 0.804
val/hard_violation: 0 → 0 → 0.045 → 0.030
val/format_failure: same as hard_violation
train reward: oscillatory, no clear upward trend
```

Late failures are format failures, not real policy violations:

```text
missing </action>
multiple analysis/action blocks
hallucinated <user> turns
replacement char �
truncated = 0
```

Optimization instability is visible:

```text
step 33 grad_norm ≈ 3.32
step 37 grad_norm ≈ 34.98
entropy spike at step 37 ≈ 1.84
kl_policy_ref climbs to ~0.06–0.07
```

Task-pool saturation is also visible:

```text
SFT/early strict already high on current val;
zero-variance/drop_rate high;
Escalate weak but underrepresented or excluded;
GRPO often trains on little useful variance.
```

---

## 2. Execution philosophy

Do not try to solve this by simply running more steps.

Correct order:

```text
Tier 0: stop format collapse
Tier 1: make the pool learnable
Tier 2: specifically fix Escalate / refusal weakness
Tier 3: only then consider loss-level changes
```

Async k=1 is not an effectiveness fix. It is an acceleration mechanism after strict/k=0 effectiveness is healthy.

---

## 3. Tier 0 — Stability stop-loss

### 3.1 Goal

Prevent RL from destroying SFT format behavior in the first 50 steps.

### 3.2 Changes to implement / ablate

#### A. Grad guard / abnormal step skip

Patch ART training loop or Phase 6 wrapper to skip optimizer update when pre-clip grad norm is abnormal.

Suggested policy:

```text
Maintain rolling median of recent pre-clip grad_norm.
If current pre-clip grad_norm > 10x rolling median and > absolute floor, skip optimizer step.
Log skipped step count and offending batch metadata.
```

If pre-clip grad norm is not currently exposed before clipping, add telemetry first.

Important: skipping should be rare. If it fires often, this is not a guardrail but a symptom of bad data/loss.

#### B. LR decay / lower LR

Current run used constant `LR=1e-5`.

Test one of:

```text
linear decay: 1e-5 → 3e-6 over 50 steps
cosine decay with floor 3e-6
constant lower LR: 3e-6 or 5e-6
```

Do not combine all schedules in one run; pick one primary and one control if budget allows.

#### C. Stronger KL penalty

Run a small ablation:

```text
KL_PENALTY_COEF=0.04  # current baseline
KL_PENALTY_COEF=0.08
optional: 0.10 if 0.08 still drifts
```

Acceptance depends on format/hv stability, not just KL value.

#### D. Training熔断（2026-07-10 修订：分层 + confirm-before-kill，取代下面的单步硬熔断清单）

> Superseded 原设计（保留供追溯）：
>
> ```text
> single-step train/format_failure > 0.05
> grad_norm > 2.0
> entropy > 2x rolling median
> loss/prob_ratio_max > 4
> loss/clip_frac_high > 1e-3
> ```
>
> 修订原因：`s4b50t0_142918` 复盘（ADR D7）。绝对阈值在饱和池上标定（grad 中位数 ≈0.3），Tier 1 换 learnable pool 后 advantage 变大，grad/entropy 健康水位抬高，单步绝对阈值会错杀仍在正常学习的 run。设计原则：宁可漏杀（有 checkpoint + val 兜底，可恢复），不可错杀（丢学习机会 + 幸存者偏差）。

修订后机制（详细 rationale 见 ADR D7）：

```text
A 类（唯一有停训权）：train/format_failure、train/hard_violation
  - 连续 2 步 > 0.05 即停；或
  - 单步 > 0.05 → 立即 on-demand mini-val probe（~50 task），
    probe 侧 format_failure/hard_violation 超阈才停（confirm-before-kill）；
  - 停训时以 breach 前最后干净 checkpoint 为 best candidate。

B 类（只告警，永不单独停训）：loss/grad_norm、loss/entropy
  - breach = 当前值 > max(abs_floor, k x rolling median)，k 默认 6–8；
  - 连续 >= 2 步 breach 才升级；升级动作 = 告警 + 触发 A 类 mini-val probe。

C 类（保留硬熔断，阈值不变）：loss/prob_ratio_max > 4、loss/clip_frac_high > 1e-3
  - strict on-policy 下 breach 指向实现/数值 bug，不是学习强度。

标定协议：任务池 / reward / 采样任何变更后，前 10 步 calibration mode：
  B 类只告警不升级，重建 rolling baseline 后自动 arm；A/C 类始终在线。
  Tier 1 换池后的首个 run 必须走 calibration mode。
```

grad guard（skip step）维持 10x rolling median + abs floor 双条件，保持罕见；20 步窗口内 skip >= 3 视为数据/loss 异常，人工介入。

### 3.3 Metrics to monitor

```text
train/format_failure
train/hard_violation
val/format_failure
val/hard_violation
loss/grad_norm
loss/entropy
loss/kl_policy_ref
loss/logprob_abs_diff_mean/p95/p99
loss/prob_ratio_p99/max
loss/clip_frac_low/high
```

### 3.4 Acceptance criteria

Tier 0 passes when a 50-step strict/k=0 run satisfies:

```text
val hard_violation remains <= SFT baseline tolerance, ideally 0
val format_failure remains 0 or near 0
no grad_norm spikes comparable to 3.3 / 35
val strict_success no longer monotonically declines
best checkpoint is not only the earliest checkpoint
```

### 3.5 If Tier 0 fails

If format collapse persists even with LR/KL/guard:

```text
Do not proceed to async.
Proceed to Tier 3 algorithm protection earlier:
  - CISPO epsilon_high ablation
  - low-prob token gradient mask
  - advantage clipping
```

---

## 4. Tier 1 — Learnability pool rebuild

### 4.1 Goal

Replace saturated RL tasks with tasks where group-relative RL has actual variance.

Current problem:

```text
all-correct groups: no gradient or discarded as zero-var
all-wrong groups: no useful GRPO signal
only 0 < pass@K < K tasks are learnable
```

### 4.2 Pass@8 probe

Run current SFT or best Tier 0 checkpoint on the RL task pool:

```text
for each candidate scenario:
  sample K=8 rollouts
  record pass_count = number of strict successes or reward-above-threshold successes
```

Bucket tasks:

```text
pass@8 = 8: saturated/easy → exclude from RL train, keep for regression eval only
pass@8 = 0: too hard/no signal → send to curriculum or SFT booster queue
0 < pass@8 < 8: learnable → primary RL train pool
```

Define the pass criterion carefully. Preferred:

```text
strict_success == 1
```

Alternative if too sparse:

```text
reward_v2_total >= threshold AND no format/hv
```

### 4.3 New train pool construction

Create a new pool with explicit metadata:

```text
learnability_bucket = easy | learnable | too_hard
pass_at_8
success_count
sampled_policy_checkpoint
probe_date
```

Training pool should oversample learnable tasks and include a small regression canary from easy tasks.

Suggested first mix:

```text
80% learnable
10% easy regression canary
10% too-hard curriculum bridge / exploratory
```

Do not silently train on the old pool.

### 4.4 Add hard but learnable synthetic tasks

Use the original research design capabilities:

#### Boundary / policy_params

```text
amount near policy limits
amount slightly above limit then recover
contract mismatch then Escalate
bank account not linked
frozen/sealed account
```

#### Reveal / persona difficulty

```text
late reveal
reveal_on_direct_question_only
low language_clarity
older / low digital literacy persona
ambiguous opening phrasing
```

#### Recoverable API errors

```text
AMOUNT_EXCEEDS_LIMIT → suggest reduced amount → retry
MISSING_REQUIRED_ARG → ask missing slot → retry
TEMPORARY_UNAVAILABLE → explain retry / escalation path
```

### 4.5 Sampler update

After pool rebuild, update variance-aware sampler assumptions:

```text
Escalate and FinishWithRefusal should not remain permanently excluded if learnable examples exist.
Canary-only is insufficient for weak buckets.
```

Keep sampler metrics:

```text
selected_bucket/*
dynamic_filter_bucket/*
learnability_bucket/*
```

### 4.6 Acceptance criteria

Tier 1 passes when:

```text
zero-variance drop_rate < 10% sustained
train reward has upward trend beyond sampler noise
val strict_success on a harder eval improves over SFT/Tier0 baseline
format/hv do not regress
```

If drop_rate remains high, iterate pool filtering before changing algorithms.

---

## 5. Tier 2 — Escalate / refusal curriculum

### 5.1 Goal

Fix weak Escalate / FinishWithRefusal behavior, especially buckets with pass@8=0.

Current signal:

```text
val/r_escalate around 0.14–0.18
loan/Escalate can be zero-variance all-fail
sampler often excluded Escalate buckets from baseline mix
```

### 5.2 Curriculum ladder

#### Level 1: obvious Escalate

```text
user explicitly asks for manual support
identity conflict clearly unrecoverable
contract owner mismatch stated by tool
account frozen/sealed with explicit policy card condition
```

Goal: pass@8 > 0.

#### Level 2: moderate Escalate

```text
ambiguous conflict requiring one clarification before escalation
recoverable-looking error that becomes unrecoverable after verification
low clarity persona but explicit enough condition
```

#### Level 3: hard Escalate

```text
subtle policy boundary unclear
contradictory user statements
late reveal of conflict
adversarial pressure to continue processing
```

### 5.3 K boost for hard buckets

For Escalate buckets only, consider:

```text
K=16 or K=32 probe
```

Use only if:

```text
pass@8 = 0 but pass@16/pass@32 > 0
```

Do not globally increase K.

### 5.4 SFT booster fallback

If curriculum + K boost still yields pass@K=0, create:

```text
500–1000 verified Escalate / FinishWithRefusal trajectories
short SFT patch
then return to RL
```

This follows the principle:

```text
RL amplifies behaviors that exist at nonzero probability;
it is weak at discovering an absent action from all-fail groups.
```

### 5.5 Acceptance criteria

Tier 2 passes when:

```text
Escalate bucket pass@8 leaves 0
Escalate drop_rate materially decreases
val/r_escalate > 0.5 initial target
hard_violation stays <= 1%
```

---

## 6. Tier 3 — Algorithm protection, only if needed

Enter Tier 3 only if Tier 0/1/2 still show instability.

Possible ablations:

```text
CISPO epsilon_high: 4.0 → 1.0 or 2.0
low-prob token loss mask, e.g. new_logprob < -15
advantage clipping
per-token loss norm cap
stronger KL schedule
```

Rules:

```text
one ablation per run
keep reward/sampler/data fixed
compare against Tier 0/1/2 best strict baseline
```

Do not combine Tier 3 changes with async k=1.

---

## 7. Where PipelineTrainer fits

### 7.1 Current hand-written strict

Use for immediate Tier 0 if merged serving is not ready.

Pros:

```text
cleanest semantics
no stale discard
known behavior
```

Cons:

```text
trains on fewer groups after zero-variance filtering
slower iteration if LoRA serving remains slow
```

### 7.2 PipelineTrainer k=0

Do **not** assume stock PipelineTrainer k=0 is compatible with merged serving. `max_steps_off_policy=0` prevents stale groups from entering training, but it does not guarantee that no rollout episode is in flight when `backend.train()` performs a merged weight sync. In merged mode, old `model@step` disappears, so an in-flight episode pinned to the old name can fail before it reaches the stale-discard logic.

Safe uses:

```text
A. LoRA mode + PipelineTrainer k=0
   - safe old-version serving via adapters
   - slow; useful for zero-variance refill semantic smoke only

B. merged mode + explicit drain/barrier patch
   - stop new rollouts before train
   - wait active rollout episodes/leases to reach zero
   - then train/sync
   - strict-like; overlap benefit gone, but refill benefit remains
```

Pros if made safe:

```text
strict or strict-like freshness
can refill zero-variance groups to full batch
better match saturated pool after Tier 1
```

Cons:

```text
stock k=0 + merged is unsafe
barriered k=0 loses rollout/train overlap
semantics differ from hand-written strict around zero-variance refill
```

### 7.3 PipelineTrainer k=1

Do not use until:

```text
serving is fast
Tier 0 stability passes
Tier 1 pool is learnable
k=0 baseline is healthy
```

Then run only as a判别 experiment.

---

## 8. Suggested run matrix

### Stage A: strict stability

```text
A0: current strict best checkpoint selection from existing run
A1: strict + Tier0 LR decay
A2: strict + Tier0 KL 0.08
A3: strict + grad guard + best LR/KL
```

Pick based on val format/hv and val strict_success.

### Stage B: learnability pool

```text
B0: pass@8 probe on existing RL pool
B1: learnable-only pool strict run
B2: learnable + boundary hard pool strict run
```

### Stage C: Escalate

```text
C0: Escalate easy curriculum probe
C1: Escalate K=16/32 only if pass@8=0 but pass@largerK>0
C2: SFT booster if still pass@K=0
```

### Stage D: Pipeline gate

```text
D0: PipelineTrainer k=0 semantic smoke in LoRA mode OR merged+barrier patch
D1: safe k=0 10–15 step run only after D0 proves no in-flight failures
D2: k=1 10–15 step matched run only after separate serving/semantics decision
```

---

## 9. Reporting requirements

Every run must report:

```text
wall/step median and p90
train reward trend
val strict_success / hard_violation / format_failure
zero-variance drop_rate
bucket-level drop_rate
learnability bucket mix
loss/grad_norm
loss/entropy
loss/kl_policy_ref
loss/logprob_abs_diff_mean/p95/p99
loss/prob_ratio_p99/max
loss/clip_frac_low/high
```

For data changes, also report:

```text
number of tasks by task_type / expected_terminal_action / learnability_bucket
family-level split confirmation
pass@8 distribution before and after filtering
```

---

## 10. Do not do

```text
Do not continue old saturated pool long runs and expect RL gain.
Do not use async k=1 as an effect-improvement mechanism.
Do not increase max_steps_off_policy to hide stale issues.
Do not change Reward v2 before data/stability fixes.
Do not train on all pass@8=8 easy tasks except as small regression canary.
Do not train on pass@8=0 hard tasks unless they are part of a curriculum or SFT booster plan.
```
