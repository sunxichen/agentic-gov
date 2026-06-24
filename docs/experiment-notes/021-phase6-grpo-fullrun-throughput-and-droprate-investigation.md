# Experiment Note 021: Phase 6 full GRPO bring-up — throughput and drop-rate investigation

> Date: 2026-06-23
> Scope: three efficiency problems hit while bringing the *formal* Phase 6 GRPO run online
> (after the readiness work in notes 016/017). Two are diagnosed + fixed + verified; one
> (high dynamic-filter drop rate) is freshly surfaced with a root-cause hypothesis and a
> preliminary plan, pending a per-bucket offline analysis.
>
> Run under study: `phase6_full_grpo_20260622_202357` (resumed; ART model
> `agent-grpo-fullrun-phase6_full_grpo_20260622_202357`, SEED 20260609).
> Related handoffs: `handoff/handoff-phase6-full-grpo-launch-monitor-autodl-20260622.md`,
> `handoff/handoff-phase6-grpo-2gpu-concurrency64-resume-20260623.md`.

## TL;DR

| # | Problem | Root cause | Status | Net effect |
|---|---------|-----------|--------|-----------|
| 1 | GPU utilization low / cards under-packed | 3-GPU topology wasted a card; trainer & simulator are phase-exclusive | **Fixed + verified** | consolidated to 2 GPUs (trainer+sim co-located on GPU0), zero correctness change, frees 1×48G |
| 2 | ~20 min/step, GPUs idle during rollout | `AGENT_MAX_CONCURRENT_REQUESTS=4` serialized 64 rollouts/step | **Fixed + verified** | 4 → 24 → 64; ~20 min/step → ~2–3 min/step (≈4–7×). Discovered concurrency is no longer the bottleneck (turn ping-pong is) |
| 3 | ~94% of rollout groups dropped (no gradient) | **Sampling order, not blanket reward saturation:** the loan+Escalate `floor` front-loads the pool and `select_step_scenarios` consumes it sequentially, so 36 steps only ever sampled the one *saturated* corner (loan+Escalate, val strict=1.0). | **Root cause confirmed; fix decided (`floor`→0 + unit shuffle), not yet run** | trained on 100% loan / 92% Escalate; real signal is in loan/Finish (val strict 0.25). See Problem 3 (rewritten), §Per-bucket analysis, ADR `adr-phase6-grpo-sampling-frontloading-and-loan-escalate-floor.md` |

---

## Background: what one train step costs

A single GRPO train step issues exactly `GROUPS_PER_STEP=8 × GROUP_SIZE_K=8 = 64` agent rollouts.
Each rollout is a **multi-turn** episode: the agent (Qwen3-8B LoRA) and the user-simulator
(Qwen3-4B + Phase4 LoRA) alternate turns until termination (`MAX_TURNS=8`), then a hybrid reward
(local NLI + DeepSeek adjudicator) is attached. GRPO then keeps only groups with non-zero reward
variance (the "dynamic filter") and runs the gradient update on those.

This structure is what every problem below traces back to: rollout is a turn-serialized,
two-model ping-pong, and learning signal depends on **within-group reward variance**.

---

## Problem 1 — Low GPU utilization → GPU reallocation (FIXED, verified)

### Symptom
Initial formal-run topology was 3 dedicated GPUs: trainer=GPU0, agent-inference=GPU1,
simulator=GPU2. Observed that no single step ever used all three cards at once.

### Diagnosis
The trainer and the simulator are **phase-exclusive**:
- During *rollout* the simulator is busy and the trainer is idle (no gradient work).
- During the *gradient step* the trainer is busy and the simulator is idle (no rollouts).

So dedicating a whole 48G card to each wastes one card's worth of wall-clock at all times.
The agent-inference server is the real concurrent consumer during rollout and must stay isolated.

### Fix
Consolidate to **2 GPUs**: trainer + simulator share GPU0; agent inference keeps GPU1 alone.
The only real risk is memory at co-location, because vLLM reserves KV as a fraction of *free*
memory at its own launch time, and the simulator server starts *before* the trainer
(`minloop_launcher.train()` → `build_simulator()` first). So `SIM_GPU_UTIL` must be lowered or
the simulator grabs almost the whole card before the trainer loads.

Env deltas (vs the 3-GPU run):
```
SIM_GPU_ID:   2   -> 0     # co-locate simulator with trainer
SIM_GPU_UTIL: 0.6 -> 0.35  # cap simulator KV reservation so the trainer fits
# trainer_gpu_ids=(0,), inference_gpu_ids=(1,) in phase6/art/model_config.py unchanged
```

### Verification (this run, 2026-06-23)
- GPU0 combined steady at **~36.0G / 49G** (simulator ~17.6G + trainer ~17.5G), ~13G headroom.
- GPU1: **~45.2G** agent inference, isolated.
- No OOM, no fatal traceback through the gradient step.
- **Important correctness argument:** changing card *placement* and rollout *throughput* does not
  change training math (same K=8 groups, same reward pipeline, same gradients). This is why the
  consolidation could be applied to a *resumed* run without restarting.

### Caveat / environment gotcha
The 2-GPU consolidation handoff was written assuming 3 physical GPUs (with a "fall back to 3-GPU"
rollback). The actual CUDA server exposed **only 2 GPUs**, so consolidation was *mandatory*, not
optional, and the documented rollback was unavailable. Always re-verify `nvidia-smi` device count
against the handoff before launch.

---

## Problem 2 — `AGENT_MAX_CONCURRENT_REQUESTS` throttled training (FIXED, verified) + a discovered ceiling

### Symptom
Early formal run: ~**20 min per train step**, with the agent-inference GPU mostly idle during the
rollout gather.

### Diagnosis
`AGENT_MAX_CONCURRENT_REQUESTS=4` capped how many of the 64 per-step rollouts could be in flight
against the agent-inference vLLM server simultaneously. With only 4 concurrent multi-turn episodes,
the server spent most of its time waiting on the simulator's turn (and vice versa), so the
expensive inference GPU sat idle. The gather, not the gradient step, dominated wall time.

### Fix (staged)
- 4 → **24**: produced the first big win, ~**4× speedup** (~20 min/step → ~5.3 min/step) in the
  15-step diagnostic.
- 24 → **64**: a train step issues exactly 64 rollouts, so 64 is the smallest concurrency that can
  saturate one step. This run measured **~2–3 min/step**.

Sizing rule (do not over-shoot): concurrency above the per-step rollout count (`GROUPS_PER_STEP ×
GROUP_SIZE_K = 64`) cannot help the train gather, it only adds queueing. Validation rollouts issue
`VAL_GROUPS_PER_STEP × group_size_k(=1) = 199`; only that path could benefit from >64, and only if
the server actually shows a waiting queue.

### Discovered ceiling: concurrency is no longer the bottleneck
At concurrency 64 the agent-inference vLLM server logs:
```
Running: 0–2 reqs, Waiting: 0 reqs, GPU KV cache usage: 0.0–2.4%
```
i.e. it is **not** saturated and there is **no** queue. GPU-util sampling shows GPU0 and GPU1 each
oscillating ~0% ↔ ~93%, never both pegged. This is the **agent↔simulator turn ping-pong**: each
model waits for the other's turn, so each card is ~50% idle during rollout regardless of concurrency.

**Conclusion:** stop raising concurrency (handoff predicted this). Further rollout speedup would
require attacking turn latency / pipeline overlap (e.g. decoupling the two servers' scheduling,
batching across episodes at the turn boundary), which is higher-effort and was *not* pursued here.
Memory is comfortable, so co-location is not the limiter.

### Verification
Per-step wall time dropped from ~20 min → ~2–3 min across the 4→24→64 progression; GPU0 gradient
phase hits ~93% / ~300W in bursts. Speedup confirmed; remaining idle time attributed to ping-pong,
not throttling.

---

## Problem 3 — High dynamic-filter drop rate (ROOT CAUSE CONFIRMED; fix decided, not yet run)

> **2026-06-23 update.** The first pass (same day) diagnosed this as "reward/data saturation on the
> train split." Offline analysis of the saved trajectories + a local pool reconstruction **refined
> that into the actual root cause: a sampling-order artifact.** The policy is *not* saturated on the
> train split as a whole — the run only ever *sampled one saturated corner of it*. This section is
> the corrected, evidence-backed version.

### Symptom
On the resumed 100-step run, `train/dynamic_filter/drop_rate` is persistently high:
```
authoritative (history.jsonl): mean drop_rate ≈ 0.941 over 51 logged steps
cumulative: 1681 groups submitted → only 24 trainable → ~10 effective gradient updates
val/strict_success: 0.814 → 0.839 → 0.809 → 0.829  (flat; NOT improving)
```
`val/hard_violation = 0`, KL ≈ 0, `grad_norm` 0.3–0.5 (stable). Not divergence — signal starvation.

### Evidence (three independent sources, cross-checked)

**(A) What was actually sampled** — across all 32 saved train-step parquets, every one of the 1192
saved rollouts is `loan_repayment_query`; by terminal action **Escalate 1096 / Finish 96**. Reward
is spiked: **1087/1192 ≈ 91% land exactly on 0.8**. The run never touched rent / balance / purchase.
> Caveat on per-step drop from parquets: trained steps log only the *survivors*
> (`train_grpo.py:245` logs `train_groups`), while fully-dropped steps log all 8 raw groups
> (`:220`). So per-step drop reconstructed from parquets understates the truth on kept steps; the
> authoritative drop sequence is `history.jsonl` (mean 0.941). The task-type/reward distribution
> above is unbiased (every saved rollout counts).

**(B) Why only that corner** — local pool reconstruction (`seed=20260609`, `max_tasks=1600`):
```
pool = 1600 (subsampled from 3641) = loan 598 / rent 677 / balance 141 / purchase 184
first 320 scenarios are ALL loan+Escalate  (floor = ceil(1600 × 0.20) = 320 priority units)
first non-loan scenario appears at pool index 334 = step 41
run reached step ~36 (288 scenarios) → never escaped the front loan+Escalate block
```

**(C) Root cause — two compounding mechanisms, both at named code lines:**
1. `rl_task_pool.py:190–217` `stratified_sample_for_phase6` places the `priority_units`
   (loan+Escalate) **at the head of the pool** (`loan_escalate_min_fraction=0.20`). Its internal
   `rng.shuffle` only shuffles *within* priority and *within* remaining — it does **not** interleave
   them, so the floor doubles as a sort key.
2. `train_grpo.py:102` `select_step_scenarios` consumes the pool **sequentially** via
   `(step*8) % len`, so it marches straight through the 320-unit loan+Escalate block (~40 steps) and
   the run died at step ~36.

The dynamic filter is behaving correctly: a perfect loan+Escalate episode scores exactly the ceiling
(see below), so all 8 rollouts tie → zero variance → dropped. The defect is upstream, in *what got
sampled*.

### Correction 1 — the reward ceiling is 0.75 for Finish, 0.80 only for Escalate
`escalate.py` gives `r_escalate=1.0` **only** when `expected_terminal_action=="Escalate"`. So
(`aggregate.py`, no hard violation, no penalties):

| terminal action | ceiling |
|---|---|
| Escalate | 0.5 + 0.25 + **0.05** = **0.80** |
| Finish / FinishWithRefusal | 0.5 + 0.25 + 0 = **0.75** |

The 0.80 this run saw is *because* it only trained on Escalate. The majority of the pool (Finish)
caps at 0.75. (Reward-design implications are parked — see the dedicated section below.)

### Correction 2 — the other buckets are NOT an unknown; val already shows the cards
The original plan said a hard-example sampler was premature "because we never sampled the other task
types, so we can't judge whether they saturate." That is too cautious: `val` runs `K=1` and this run
made only ~10 updates, so the **val per-bucket profile is essentially the SFT policy's saturation
map** — exactly the prior we need. See the next section.

### Why it matters (efficiency framing)
Every dropped step still pays the full ~2–3 min, 64-rollout gather (plus adjudicator calls) for
**zero** learning. P1/P2 made each wasted gather cheaper; P3 is about not wasting it at all — and it
dominates the efficiency loss.

### Decision taken
Per the standing rule (cumulative drop > 0.5 → stop and tune the sampler), the run was **stopped** at
step ~36. The fix is decided (next sections + ADR
`adr-phase6-grpo-sampling-frontloading-and-loan-escalate-floor.md`) but not yet run. (Stop-procedure
note: the launch wrapper auto-runs `shutdown -h now` on exit, so `SIGKILL` the wrapper PID *first* to
keep the box alive for analysis, then the training tree + both vLLM servers.)

---

## Per-bucket saturation analysis (the prior for the fix)

`val` parquets (K=1; reflects the ~SFT policy, since only ~10 updates landed and all on loan+Escalate):

| bucket | % of full pool | val strict | RL headroom (GRPO gradient) |
|---|---|---|---|
| rent / Finish | 41.4% | 0.975 | ~0 (saturated) |
| **loan / Finish** | **18.0%** | **0.250** | **largest — the prize** |
| balance / Finish | 9.9% | 1.000 | 0 (saturated) |
| loan / Escalate | 9.6% | 1.000 | 0 (saturated) ← what the floor protects |
| **purchase / Finish** | 9.1% | 0.735 | moderate |
| rent / Escalate | 6.9% | ~1.0 | 0 (saturated) |
| purchase / Escalate | 4.1% | 1.000 | 0 (saturated) |
| all FinishWithRefusal | ~1% | 1.000 | 0 (saturated) |

Two consequences:

1. **The floor protects a saturated bucket.** Post-SFT, `loan/Escalate` is at strict=1.0 → zero
   GRPO signal. Reserving 20% of the pool for it (natural frequency is only 9.6%) over-represents a
   zero-signal bucket and crowds out the 18% `loan/Finish` signal bucket. The floor's original
   purpose (loan-bucket representation hedge, ADR-C) is now obsolete *and* its other purposes
   (regression monitoring, boundary-collapse tripwire) are covered elsewhere — see the ADR.
2. **Shuffling alone is necessary but not sufficient.** ~73% of the pool is saturated, so even a
   perfectly shuffled, `floor=0` pool will keep ~73% of groups zero-variance. Expect drop to fall
   from 0.94 to roughly **0.70–0.85** — still above the 0.5 target. Reaching <0.5 needs a
   variance-aware sampler that oversamples `loan/Finish` (+`purchase/Finish`).

### val (in-distribution) vs eval_holdout — which number means what

The table above is **Phase 6 val (K=1)**, same synthesis pipeline as train, family-mutex but
**same distribution** → optimistic. It is the correct lens for the *sampling* decision (training
rollouts happen on the train distribution, so val predicts which train scenarios produce
within-group variance). It is the **wrong** lens for the headline result. The honest final metric is
**Phase 3 `eval_holdout` (deliberately balanced; l3_report)**:

| bucket | eval_holdout strict | hard_violation |
|---|---|---|
| account_balance | 0.87 | 0 |
| rent | 0.85 | 0 |
| purchase | 0.41 | 0 |
| **loan_repayment** | **0.16** | **0.226** |
| Escalate terminal | 0.29 | 0.129 |
| FinishWithRefusal | 0.20 | 0 |
| contrast / naturalized pairs | 0.45 | 0 |
| **overall** | **0.62** (gate 0.55) | — |

(Aggregate 0.62 ≪ val 0.81 because val is rent-heavy@0.98 and L3 scripted_replay is stricter — 33/156
divergent, see note 007. Use `eval_holdout` for any conclusion; val only for in-loop monitoring.)

**A GRPO reachability nuance this exposes (record as a limitation):** `loan/Escalate` is
train-*saturated* (val 1.0; the run's rollouts were 91% pinned at the 0.8 ceiling) yet
holdout-*weak* (0.29, hv 0.129). Because the dynamic filter drops zero-variance train groups, GRPO on
the current train pool **cannot reach** loan/Escalate's OOD weakness — the train signal is gone before
the gradient. Closing that specific gap needs harder / more-diverse *train* Escalate scenarios
(curriculum), not more steps. By contrast `loan/Finish` (holdout 0.16) is **high-variance**
("occasionally right", pass@k ≫ pass@1 per note 007), i.e. p≈0.5 — squarely in GRPO's learnable zone
and the real prize. The two are complementary: oversample the learnable bucket, flag the
saturated-but-weak bucket as a data-coverage question.

## The fix (decided; full rationale in the ADR)

The floor and the ordering are currently the **same knob**: the front block exists *only* because
`floor>0` places priority units first. Two changes, decoupling presence from position:

1. **`loan_escalate_min_fraction` default → 0.0**, made configurable
   (`GRPOTrainConfig` field + `LOAN_ESCALATE_MIN_FRACTION` env). With `floor=0`, the existing
   `rng.shuffle(remaining_units)` already fully shuffles the pool — verified locally: step 0 becomes
   `{rent 3, purchase 3, loan 1, balance 1}` instead of `{loan 8}`.
2. **`rng.shuffle(selected_units)` before flattening** (`rl_task_pool.py:~221`), so the floor controls
   *presence* not *position* — any future nonzero floor interleaves instead of front-loading.

Contrast-pair integrity is unaffected (a GRPO group is K rollouts of one scenario, so A/B are always
separate groups; the shuffle is at the sampling-unit level, keeping A/B together). Staged execution
(step-1-only diagnostic run, then variance-aware oversampling gated on the measured per-bucket K=8
drop) is in the handoff `handoff/handoff-phase6-grpo-sampler-frontloading-fix-20260623.md`.

## Parked for later discussion: reward shaping & the 0.75/0.80 ceiling

> The user has flagged reward shaping for a **separate, future discussion**. Recorded here so it is
> not lost; **no change is being made now.**

- **Should `max reward` be rescaled 0.8 → 1.0?** Considered and **rejected for this problem**: GRPO's
  advantage is group-relative (`(r − mean)/std`), so multiplying all rewards by a constant is a
  **no-op** — an all-0.8 group becomes an all-1.0 group, still zero-variance, still dropped. Rescaling
  changes nothing about drop_rate and would break comparability with the SFT baseline and prior runs;
  it also deviates from proposal §6.2 ("最好情况 0.80"), which would itself need an ADR. (Decision
  recorded in the ADR.)
- **The genuinely interesting question is the 0.75 (Finish) vs 0.80 (Escalate) asymmetry**, and
  whether to *spread the top* of the reward distribution so that near-perfect episodes separate (e.g.
  "perfect & fast" > "perfect & slow") — which would create *within-group variance even among
  successes* and could reduce drop independent of sampling. This is a real lever but a reward-design
  change with calibration/comparability cost; **parked for the user to reopen.** Note: spreading the
  ceiling ≠ rescaling the ceiling number.

---

## Cross-cutting lesson

Each fix shifted the bottleneck to the next layer:
**card packing (P1) → rollout concurrency (P2) → learning-signal density (P3).**
P1/P2 were pure systems-throughput wins with no effect on the optimization; P3 is an
RL-data/reward problem where throughput is irrelevant if the gradient is empty. The right order of
attack was systems-first (cheap, safe, resumable) then data/algorithm (needs analysis + validation).

## Open questions
- **(answered)** Which buckets are saturated vs. signal-bearing? → see Per-bucket table.
  `loan/Finish` (0.25) and `purchase/Finish` (0.735) carry the signal; everything else is saturated.
- **(partly answered)** Can a sampler recover enough signal without reward redesign? → `floor`→0 +
  shuffle won't reach <0.5 alone (~73% saturated); a variance-aware oversampler likely will. Confirm
  with the step-1-only run, then activate step 2.
- Does the K=8 within-group drop per bucket match the val K=1 saturation map? (the step-1 run measures
  this directly; it also calibrates the oversampler weights better than the val proxy)
- After RL concentrates on `loan/Finish`, does `loan/Escalate` regress (boundary collapse)? Watched
  via val coverage + KL; the natural ~9.6% loan/Escalate presence acts as a self-correcting tripwire.
- Is the agent↔sim ping-pong worth engineering away, or is P3 the only thing that matters until the
  policy stops saturating?
- (parked, user to reopen) Reward shaping to spread the 0.75/0.80 ceiling — see the parked section.
