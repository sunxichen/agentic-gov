# Experiment Note 022: Phase 6 rollout throughput — bottleneck diagnosis and the lever landscape

> Date: 2026-06-29
> Scope: a study/recap of the Phase 6 GRPO **rollout throughput** investigation that
> followed the batched-runner revert (note 021 / handoff §10). This note records what was
> proposed, what the data showed, how each proposed lever was evaluated, and what was
> decided. It is the companion "why" to the actionable handoffs (`handoff-phase6-grpo-
> rollout-throughput-optimization-20260625.md` §11/§12 and the 4B SFT comparison handoff).
> Hardware: **2×A6000 (48GB each)**.
> Run under study: `phase6/runs/phase6_stage_breakdown_legacy_cpunli_20260629_171304`
> (legacy per-rollout ART gather path, CPU NLI, variance-aware sampler active).
> Related: note 021, `docs/rl-rollout-throughput-survey.md`,
> `handoff/handoff-phase6-grpo-rollout-throughput-optimization-20260625.md` (§10 ADR-interim,
> §11, §12).

## TL;DR

| Lever | Ceiling for our profile | Verdict |
|---|---|---|
| Batched turn-boundary runner | <1× (slower) | **Reverted** (handoff §10). vLLM already continuous-batches; client wave adds a slowest-completion barrier and destroys phase desync. |
| Dual-GPU agent rollout | low / blocked | **Not pursued.** ART dedicated mode forbids `inference_gpu_ids>1` (`dev/validate.py:60`); shared mode = TP=2 but pays sleep/wake + sim placement; and the agent card is idle 63% of rollout, so a sibling gains little. |
| Tail-prefetch of next step | breaks strict on-policy | **Rejected for strict main line.** Equals bounded-staleness async RL (`PipelineTrainer max_steps_off_policy>=1`). Research branch only. |
| Sim / sandbox / reward / NLI tuning | ~0 wall gain | **Deprioritized.** Combined <4% of busy-time. NLI micro-batching kept (correct, low priority); CPU NLI is sufficient here. |
| Async train-overlap (k=1) | ~1.15× | **Low ROI.** train is only ~15% of a cycle; overlap hides that 15%, not the rollout long board. |
| Async tail-backfill (k=1, Laminar-style) | ~1.5–2× | **Real but costly.** Fills the 63% rollout idle; the only true ~2× lever. Needs off-policy + PipelineTrainer + dynamic oversampling; zero-variance tax now small (~13%). Research branch. |
| **4B agent (SFT + GRPO)** | ~1.5–2× | **Cleanest ~2× lever, zero RL-semantic risk.** Capability bet, not a throughput hack. Decided: validate via two-step (speed probe → aligned SFT → eval). Handoff issued. |
| §11 agent-stage instrumentation | diagnostic | **DO NOW (one-shot).** Separates a free config/serving fix (World A) from the structural serial+tail limit (World B). Last cheap action. |

Headline finding: **the agent stage is ~98% of rollout busy-time, yet the agent GPU is idle 63% of the rollout phase.** The bottleneck is *serial 8-turn rollout + completion long tail*, not raw compute, not simulator/reward/NLI, and not concurrency (already 64). This reframes every lever below.

---

## 1. The question and the starting frame

Phase 6 GRPO wall/step is dominated by rollout gather+reward, not the trainer. The handoff
(§0–§9) framed the bottleneck as "per-rollout agent⇄simulator ping-pong + reward-tail serialization"
and prescribed a batched turn-boundary runner, reward-limiter split, NLI micro-batching, and
explicit vLLM args. The batched runner was reverted (§10 ADR-interim): it measured **strictly
slower** (2.1× / 1.57× slower) because vLLM already continuous-batches and the runner introduced a
slowest-completion barrier + phase-synchronized waves that starved the pipeline worse than the
legacy independent coroutines.

So the open question after the revert: **with the legacy path back, where does rollout time really
go, and which levers are left?** This note is the answer.

---

## 2. The decisive data: stage breakdown + phase-conditioned GPU sampling

### 2.1 Stage busy-time (per-step, summed across 64 concurrent rollouts)

```text
[step 0] agent=3560.0s(88%)  simulator=113.5s(3%)  sandbox=0.1s(0%)  reward=381.9s(9%)  total=4055.6s
[step 1] agent=27659.7s(99%) simulator=87.8s(0%)   sandbox=0.1s(0%)  reward=318.7s(1%)  total=28066.3s
[step 2] agent=26698.0s(98%) simulator=120.1s(0%)  sandbox=0.1s(0%)  reward=324.2s(1%)  total=27142.3s
[step 3] agent=30213.1s(98%) simulator=124.1s(0%)  sandbox=0.1s(0%)  reward=407.6s(1%)  total=30744.8s
[step 4] agent=23787.0s(98%) simulator=75.1s(0%)   sandbox=0.1s(0%)  reward=326.9s(1%)  total=24189.1s
[step 5] agent=27164.4s(99%) simulator=94.1s(0%)   sandbox=0.1s(0%)  reward=308.9s(1%)  total=27567.5s
[step 6] agent=35938.2s(98%) simulator=121.8s(0%)  sandbox=0.1s(0%)  reward=532.7s(1%)  total=36592.8s
```

**Agent ≈ 98%, simulator+sandbox+reward combined <4%.** This overturned the §10 "simulator /
adjudicator reward tail" expectation. Reward and simulator are not where the time is.

### 2.2 But busy-time ≠ GPU saturation — the critical reframe

`agent` busy-time is the **sum of per-trajectory `await client.chat.completions.create(...)` wall
across 64 coroutines**, not GPU utilization. Phase-conditioning the GPU sampler (GPU0 util <80% ⇒
rollout phase, since the trainer only spikes GPU0 during the gradient step) gives the real picture
of the agent card (GPU1) **during rollout only**:

| Signal | Value |
|---|---|
| GPU1 = 0% util samples (rollout phase) | **63%** |
| GPU1 mean util (rollout phase) | 17.9% |
| GPU1 ≥60% util (rollout phase) | 15% of samples |
| GPU1 peak memory | 45.5 / 48 GB |
| GPU0 (trainer+sim) peak memory | 9.8 / 48 GB |
| Gather wall (step 1+) | ~14:13 (≈854s), tail 26 s/it |
| Effective concurrency | ~27000s busy / 854s wall ≈ **31** (cap 64) |

**The agent GPU is idle 63% of the rollout phase while agent busy-time is 98%.** The time is hidden
*inside* the single `agent` bucket (client queue, HTTP, vLLM server queue, prefill, decode, LoRA
hot-switch, retry). This is the single most important fact in the whole investigation and it
inverts the obvious reading of "agent is 98% of busy-time ⇒ agent compute is the bottleneck."

### 2.3 Root structure: serial 8-turn rollout + completion skew

Each rollout is not one request but a **serial loop of up to `max_turns=8` agent turns** (`rollout.py:151`),
each turn dependent on the previous turn's output + a simulator/sandbox step in between. So at any
instant, the number of requests *actually in flight at vLLM* = trajectories currently mid-decode, not
64. And the 64 trajectories finish at very different times (completion skew / long tail):

```text
9/64  done by 00:38    (short episodes: Finish in a few turns)
53/64 done by 11:45
64/64 done by 14:13    (long episodes: hit max_turns=8, tail 26 s/it)
```

Concurrency starts at 64 (the 15% of samples where GPU1 hits 60–100%) and collapses as short
episodes exit, leaving a few long episodes decoding alone at ~0% util. **Step wall = the slowest
episode's full 8-turn serial chain**, not the 64-way parallel throughput. `turn_count` grows from 8
at step 0 to ~15.3 at step 1+ (8 assistant + 7 user turns, i.e. episodes now routinely exhaust
`max_turns=8`), which is why agent busy-time jumps 7× from step 0 to step 1.

This is the mechanism behind the long-standing "Running 0–2" observation: it is **starvation by
serial-dependency + long tail**, not by concurrency cap (already 64) and not by compute saturation.

---

## 3. Levers evaluated

### 3.1 Batched turn-boundary runner — reverted (already in §10)

Restated for completeness: co-submitting turns at phase boundaries adds nothing on top of vLLM
continuous batching, introduces a slowest-completion barrier the legacy path never had, and
synchronizes trajectories into same-phase waves that destroy the phase-desynchronized pipeline that
kept the multi-stage flow fed. Measured slower. **Do not revisit.**

### 3.2 Dual-GPU agent rollout — blocked / low-ROI

Investigated against the local ART clone (`~/Projects/ART`, main, `e363d432`):

- **Dedicated mode (what Phase 6 uses):** `src/art/dev/validate.py:60` raises
  `"Multi-GPU inference not yet supported; inference_gpu_ids must have exactly one GPU"`.
  `inference_gpu_ids=(1,)` cannot become `(0,1)`. Hard block.
- **Shared mode:** dropping `trainer_gpu_ids/inference_gpu_ids` exposes all GPUs to vLLM
  (`unsloth/service.py:206`), and `tensor_parallel_size` can be passed via `engine_args`
  (`vllm_runtime.py:585`). So TP=2 is *technically* possible. But shared mode forces
  `enable_sleep_mode=True` (`service.py:600-602`) — every train step pays sleep/wake (KV+weight
  offload, prefix-cache wipe), and is incompatible with `PipelineTrainer`.

**And the decisive economic point:** a card that is idle 63% of the rollout gains little from a
sibling. TP=2 mainly helps *compute-bound* large-batch decode; our regime is *latency/long-tail
bound* with batch often 1–5. TP could lower per-token latency on the tail few sequences, but paying
a whole A6000 + sleep/wake to shave a long tail that is cheaper to cut by other means is not worth
it. (Note: an earlier draft of this analysis over-claimed "~2× from dual-GPU" by equating busy-time
with GPU saturation; corrected by §2.2.)

A data-parallel second agent replica is **not natively supported** by ART LocalBackend (no DP knob;
adapter-lease / weight-sync assume a single inference replica). Standing one up outside ART breaks
weight sync. Not pursued.

### 3.3 Tail-prefetch of the next train step — breaks strict on-policy

Proposed: when the rollout enters its tail and concurrency drops, use the freed workers to start
generating the **next** train step's rollouts. **This is off-policy by construction** — the next
step's rollouts must be sampled from the post-update weights, but at the tail the current step has
not trained yet, so the prefetched trajectories come from `π_{t-1}` and are trained as `π_t` ⇒
staleness k=1. This is exactly `PipelineTrainer(max_steps_off_policy=1)` semantics, i.e.
bounded-staleness async RL, **not** strict on-policy. And there is no *within-step* work to prefetch
(all 64 of the current step's rollouts are already launched at gather start; the tail is just the
slow ones finishing). **Rejected for the strict main line; belongs to the async research branch.**

### 3.4 Simulator / sandbox / reward / NLI tuning — <4%, deprioritized

Stage breakdown shows sim+sandbox+reward = <4% of busy-time. The handoff's §5.2 (split reward
limiter), §5.3/5.4 (NLI micro-batching service), §5.5 (explicit vLLM args) are *architecturally
correct* and kept, but they are **not** where this run's wall time goes. CPU NLI is sufficient at
this scale (the NLI service is retained for correctness/placement flexibility, not for wall gain).
This confirms the §10 ADR-interim's "keep NLI batching, but it was a placement issue not a batching
issue" verdict.

### 3.5 Async RL — two distinct mechanisms with two distinct ceilings

This is where the analysis got nuanced and where an earlier draft was internally inconsistent
(corrected below).

**Mechanism A — train-overlap (hide the trainer under rollout):**
Our profile is rollout ≈ 85% / trainer ≈ 15% of a cycle. Async can at best hide that 15% ⇒ ceiling
**~1.15×**. Low ROI, and it still needs off-policy machinery. Not worth it on its own.

**Mechanism B — tail-backfill (fill the 63% rollout idle with useful future work):**
Ceiling is much higher: if sustained GPU util rises from ~18% toward ~36%, rollout wall halves ⇒
~2×; toward ~48% ⇒ ~2.7×. The card demonstrably can hit 72–100% in the opening wave, so the
headroom is real. This is the same idle-recovery source behind Laminar's 5.48× and AReaL's 2.57×
throughput. **Realistic target with k=1 + real engineering: 1.5–2×**, not a free switch.

**What it costs (this is the crux):**
- Must run `PipelineTrainer(max_steps_off_policy=1)` with `num_rollout_workers > max_batch_size`
  so extra workers can backfill; sampler must become a streamable scenario iterator.
- Must pair with off-policy correction: ART backend has `loss_fn=cispo/gspo`,
  `truncated_importance_sampling`, `kl_penalty_source` (survey §4.4) — use them, do not run naked
  off-policy.
- **Zero-variance tax:** backfill generates *full K=8 groups* (group integrity preserved), but
  `filter_zero_variance_groups` (`train_grpo.py:98`) drops whole groups after the fact. Backfilled
  util that lands in zero-variance groups is "GPU spinning, no gradient." The tax = the drop rate.
  See §4 for why this tax is now small.

**Crucial correction of an earlier statement:** the variance-aware sampler / boundary canary were
initially flagged as a pipeline-stall risk. Inspecting `scenario_sampler.py` showed
`select_train_step_scenarios` is a **pure deterministic function of `step`** (canary via
`step % interval` / `step // interval`; bucket weights are static env-parsed constants, no online
reward feedback). It can compute future scenarios without waiting for any result ⇒ **it does not
stall an async pipeline.** The only real erosion is the zero-variance drop tax, not the sampler.

### 3.6 4B agent — the cleanest ~2× lever

Halving parameters directly cuts per-token prefill+decode. For a *latency/long-tail-bound* regime
(low-concurrency decode is memory-bandwidth-bound ⇒ 4B ≈ half weights ⇒ ~2× per token), this
shortens the long tail itself rather than trying to fill idle time. It is **orthogonal to and
cleaner than async**: zero RL-semantic risk, no off-policy, no PipelineTrainer. See §5–§6 and the
dedicated handoff.

---

## 4. The drop-rate correction (and what it does to the backfill tax + the "SFT too strong" hypothesis)

A reading of note 021 could suggest "we drop lots of zero-variance groups ⇒ SFT is too strong ⇒ 8B
is overkill." The current run's data **refutes both halves**.

### 4.1 The 94% drop was a sampling-order bug, already fixed

Note 021's 0.941 drop rate was caused by `loan_escalate_min_fraction` front-loading the saturated
loan+Escalate corner, so ~36 steps only ever sampled that one bucket (val strict 1.0, all 8 rollouts
tie at the 0.8 ceiling ⇒ zero variance ⇒ dropped). The current run carries the fix
(`LOAN_ESCALATE_MIN_FRACTION=0`, `VARIANCE_AWARE_SAMPLING=1`, oversampling
`loan/Finish=0.74, purchase/Finish=0.26`). Measured survivors per step ("Packed N trajectories"):

```text
step0-6: 48, 50, 48, 64, 52, 64, 64  /64
mean = 55.7/64  ⇒  mean drop ≈ 12.9%
```

**The headline efficiency loss from note 021 is already solved.** The low GPU util we see now is
pure throughput/empty-idle, not mixed with dropped-group waste.

### 4.2 Implication for the backfill tax

With drop ≈ 13%, ~87% of backfilled util produces gradient. The zero-variance tax on the backfill
route is **small in the current configuration**, so the ~2× ceiling can be realized relatively
cleanly (caveat: as the policy strengthens on the p≈0.5 `loan/Finish` prize bucket, variance will
rise then fall and drop may creep back up; the `reduced_zero_signal` baseline is meant to keep
feeding signal buckets — monitor `drop_rate` over more steps).

### 4.3 The "SFT too strong ⇒ 4B" hypothesis is not supported; holdout says the model is still weak

The honest capability metric is the balanced **`eval_holdout`** (`l3_report.json`), not the
rent-heavy in-distribution val:

| bucket | eval_holdout strict | hard_violation |
|---|---|---|
| account_balance | 0.87 | 0 |
| rent | 0.85 | 0 |
| purchase | 0.41 | 0 |
| **loan_repayment** | **0.16** | **0.226** |
| Escalate terminal | 0.29 | 0.129 |
| FinishWithRefusal | 0.20 | 0 |
| **overall** | **0.62** (gate 0.55) | — |

The model is **not** too strong — it barely clears the gate and is weak on the hard/safety buckets
(loan 0.16, loan/Escalate hv 0.226). So "8B is overkill" is not supported by capability data. This
*does not* kill the 4B route (see §5) but it reframes it from "downsize an overstrong model" to "a
capability bet whose risk concentrates on the safety floor."

### 4.4 A reachability limitation worth recording

Per note 021: `loan/Escalate` is **train-saturated** (val 1.0; the old run pinned 91% of rollouts at
the 0.8 ceiling) yet **holdout-weak** (0.29, hv 0.129). Because the dynamic filter drops
zero-variance train groups, **GRPO on the current train pool cannot reach loan/Escalate's OOD
weakness** — the train signal is gone before the gradient. Closing that gap needs harder/more
diverse *train* Escalate scenarios (curriculum), not more steps and not a different model size. This
bounds what either 4B or async can deliver on the worst bucket.

---

## 5. Could 4B ≈ 8B, and could 4B gain a lot from GRPO?

### 5.1 4B could plausibly approach 8B here

- The task is narrow and structured: fixed action space (Finish/Escalate/FinishWithRefusal/
  Call_API/Ask_User) + fixed analysis+action format, not open-ended deep reasoning. Narrow domains
  often do not need 8B.
- Most buckets are already saturated post-SFT (rent/balance/escalate val strict ≈ 0.97–1.0) ⇒ the
  "easy" part is genuinely easy; 4B likely eats it too.
- The simulator is already 4B and works (its capability bar is lower, but it is evidence 4B is
  viable in this stack).

### 5.2 4B could gain as much or more (relatively) from GRPO

GRPO gains come from **within-group variance** (pass@k ≫ pass@1, "occasionally right"), not from
model size. The `loan/Finish` prize bucket is p≈0.5 — squarely in GRPO's learnable zone for *any*
model that occasionally succeeds. Smaller models have lower SFT saturation and more headroom, so
**relative RL gains are often larger for smaller models** (AReaL's 1.5B gaining massively is a
routine example, not an anomaly).

### 5.3 The safety-floor caveat (the real risk)

`strict_success` can be lifted by GRPO, but `hard_violation` is a safety property GRPO does not
guarantee to remove. 8B already posts hv=0.226 on loan/Escalate; a 4B SFT starting point may violate
more. Combined with §4.4 (GRPO cannot reach the saturated-but-weak loan/Escalate bucket on current
train data), the risk concentrates exactly on the worst, least-trainable safety bucket. **The 4B
eval must specifically gate on `hard_violation` (loan/Escalate especially), not just average
strict_success.**

### 5.4 AReaL did not use 4B — do not cargo-cult model size

Verified: AReaL (arXiv:2505.24298) uses **DeepSeek-R1-Distilled-Qwen, 1.5B–32B**; released
checkpoints are 1.5B and 7B (`AReaL-boba-RL-7B`). There is no 4B. AReaL's size choices serve
*math-reasoning* benchmarks on fixed compute and say nothing about our compliance-agent gate. The
only admissible evidence for 4B-vs-8B here is **our own `eval_holdout`** on an aligned 4B SFT. (The
same anti-cargo-cult principle applies to "GLM/Qwen must train async" — they do, but always paired
with loss-level off-policy corrections (GSPO/CISPO/decoupled PPO/IS-clipping), not naked async.)

---

## 6. Decisions

### 6.1 DO NOW (one-shot diagnostic, zero semantic risk): §11 agent-stage instrumentation

The single `agent` bucket conflates client queue / HTTP / vLLM queue / prefill / decode / LoRA
hot-switch / retry. Before any further throughput change, split it (per-call latency p50/p90/p99,
prompt/completion token sums, time-per-token, inflight-at-submit/return) **and capture the agent
vLLM server log** (`logs/agent_vllm_server.log` — currently missing; only `sim_vllm_server.log` is
captured). Decision rule (handoff §11.3):

- **World A (config/serving bug):** Running stays 0–2 in step1+, or Waiting high with low util, or
  prefix-cache hit ≈0 in step1+, or adapter-load events blocking submits ⇒ a *free* ~2× fix
  (prefix-cache / LoRA-reload / scheduler / chunked-prefill config). Fix it, then stop.
- **World B (structural serial+tail):** Running=0 most of rollout + long tail ⇒ the §2.3 structure.
  Stop infra optimization; escalate to a research-scope decision.

This is recorded as **ADR-interim (handoff §12): instrument the agent stage once, then stop unless
World A.** Rationale: the semantics-preserving cheap levers are exhausted; the remaining ~2× levers
either change semantics (async) or change the model (4B), both of which deserve to be gated on
whether a free config fix exists.

### 6.2 The cleanest ~2× lever: 4B agent, gated by a two-step validation

If §11 lands in World B, the cheapest ~2× that preserves strict on-policy is a 4B agent — provided
it clears the capability/safety gate. Decided as a **two-step** validation (delegated via handoff):

1. **Speed probe (≈1h, no SFT):** stand up Qwen3-4B and 8B, time a few multi-turn rollouts in our
   low-concurrency long-tail regime. Confirm 4B delivers ~2× per-token (expected: memory-bandwidth-
   bound decode, half weights). If the measured speedup is only ~1.3×, do **not** pay for a 4B SFT +
   baseline redo.
2. **Aligned 4B SFT + eval (only if step 1 is worth it):** train 4B with the *identical* SFT
   data/recipe as the 8B (`phase3/llamafactory/agent_sft.qwen3_8b_lora.yaml` → 4B variant; same
   LoRA r128, interleave probs, lr, epochs), then run the balanced `eval_holdout` (`l3_report.json`)
   and compare. **Adoption gate is the safety floor first**, mean strict_success second.

### 6.3 The async backfill route: research branch, not a patch

The ~1.5–2× tail-backfill ceiling is real and the zero-variance tax is now small (~13%), but it
requires off-policy + PipelineTrainer + dynamic oversampling + a convergence/metric ablation against
a preserved strict baseline. This is a **research-scope decision** (survey §5), not an engineering
patch in the throughput专项. Stand it up only if (a) §11 lands in World B, (b) the wall/step does
not fit the experiment time budget, and (c) 4B is ruled out on capability grounds. Start at
`max_steps_off_policy=1` with CISPO/GSPO + IS correction; never start at k≥2.

### 6.4 Explicitly not doing

- Self-building AReaL/Laminar-style infra (partial rollout, parallel reward service, dynamic repack)
  at 2-GPU single-job scale — unjustified investment.
- Raising concurrency beyond 64 (note 021 already showed 64 is the per-step ceiling; the gather is
  not throttle-limited).
- Resurrecting the batched turn-boundary runner.
- Dual-GPU agent rollout (blocked / low-ROI, §3.2).

---

## 7. Mental model (one screen)

```text
busy-time  ≠  GPU util.   agent=98% busy BUT GPU1 idle 63% of rollout.
bottleneck  =  serial 8-turn rollout + completion long tail (concurrency 64 → ~31 → few).
sim/reward/NLI  <4%:  not the fight.
cheap levers  =  exhausted (batched runner reverted; dual-GPU blocked; tail-prefetch breaks on-policy).
last cheap action  =  §11 agent-stage instrumentation (separate World A config bug from World B structure).
true ~2× levers:
   - 4B agent            : zero semantic risk, capability bet  ← PREFERRED, two-step validate
   - async tail-backfill : off-policy + infra + convergence risk ← research branch only
drop rate  =  ~13% now (94% was a sampling bug, fixed). backfill tax is small.
capability =  NOT overstrong (holdout 0.62, loan 0.16, hv 0.226). 4B is a bet, not a downsizing.
adoption   =  gate 4B on hard_violation (loan/Escalate) first, mean strict_success second.
```

---

## 8. Open questions / follow-ups

- §11 verdict: World A or World B? (decides whether a free ~2× exists before touching model size or
  semantics)
- 4B speed-probe number in our actual regime (confirms/kill the 4B SFT investment)
- 4B aligned-SFT eval_holdout vs 8B — does it clear the safety floor (loan/Escalate hv) and the gate?
- Does `drop_rate` stay ~13% as the policy strengthens on `loan/Finish`, or does it creep back up?
  (affects backfill-tax realism)
- Prefix-cache hit rate across a train step: does LoRA adapter reload wipe it every step? (the
  specific World-A hypothesis most likely to yield a free fix)
- Curriculum for the saturated-but-weak `loan/Escalate` bucket (orthogonal to throughput; needed to
  reach the one bucket GRPO currently cannot).
