# Independent Expert Consult — P5-T4 E1 Step-100 Frozen-Dev Look

**Date:** 2026-08-13  
**Model:** `gpt-5.6-sol`  
**Scope:** independent read-and-recommend consult only; no CUDA, training, T5/holdout access, E2 launch, commit, push, or coordination with another expert  
**E1 run:** `/root/autodl-tmp/agentic-gov-runs/p5-t4/2e3d16996f38-20260812T161331Z`  
**Reported E1 terminal checkpoint:** `checkpoints/0100`

---

## Verdict box

> **The step-100 frozen-dev look is the first preregistered, full-panel post-training measurement of E1.** It is a paired comparison of checkpoint `0100` against the pre-RL SFT `ckpt720` baseline on all 300 frozen dev tasks, K=8 per task, under one frozen task×episode schedule and the same simulator/reward/JRA stack. One arm is **2,400 episodes**; if no valid step-0 baseline trajectories already exist, the immediate packet is two arms and therefore **4,800 episodes**. The contract fixes looks at steps 0/100/200/300/400/500, bars holdout access, and makes T5/T6 the sole formal scientific authority. [`phase6/plan030_p5_t4_contract.py:89-110`](../phase6/plan030_p5_t4_contract.py#L89-L110), [`phase6/plan030_p5_t4_contract.py:147-167`](../phase6/plan030_p5_t4_contract.py#L147-L167)
>
> **Yes, this is how E1's training effect should be evaluated inside T4—but only as a dev-set, checkpoint-level estimate.** It can estimate descriptive paired strict-success deltas, show where gains/losses lie across terminals and 12 cells, determine checkpoint safety/promotion eligibility, and instantiate the first R2 look. It cannot establish held-out generalization, D-P5-2 PASS, a well-rounded exit, or T5 readiness by itself. The dev panel is explicitly a development instrument, not the final claim surface. [`research-proposal/expert-consult-p5-t4-r2-scheme-20260812.md:123-154`](expert-consult-p5-t4-r2-scheme-20260812.md#L123-L154), [`research-proposal/expert-consult-p5-t4-r2-scheme-20260812.md:524-532`](expert-consult-p5-t4-r2-scheme-20260812.md#L524-L532)
>
> **Do not power on yet.** The repository has a CPU analyzer for already-produced paired-delta fixtures, and it has older live rollout executors, but it does not contain a live, receipt-bound T4 300×K8 paired dev driver that serves both `ckpt720` and ART checkpoint `0100`, consumes frozen per-request seeds, emits the required real look rows, and closes the HV/format aggregation ambiguity. The committed monitor evidence is synthetic, not a real E1 result. [`phase6/plan030_p5_t4_monitor.py:1-41`](../phase6/plan030_p5_t4_monitor.py#L1-L41), [`phase6/plan030_p5_t4_monitor.py:842-914`](../phase6/plan030_p5_t4_monitor.py#L842-L914)
>
> **Primary protocol:** CPU-freeze the complete two-arm dev packet first; then, under a separate owner GPU-eval receipt, execute `ckpt720` and `0100` only. Do not add full-dev looks for `0059` or `0060`: they are non-preregistered fuse-diagnostic checkpoints, would double extra spend, and would create unnecessary dev multiplicity. Run them only if the owner later authorizes a distinct, explicitly non-gating diagnostic.
>
> **The fuse false-kill and resume do not automatically invalidate E1 or checkpoint `0100`.** They are an operational and audit caveat. The reported continuation changed fuse action semantics, not the policy objective, reward, data schedule, K, LR/KL, simulator, or judge. `0100` remains eligible for measurement if the completion audit proves exact checkpoint/schedule/identity continuity; its promotion eligibility remains unresolved until the dev HV/format result and checkpoint audit are clean.
>
> **A first step-100 R2 red event cannot hard-pause by itself.** The frozen rule needs the same terminal red at two adjacent complete full-panel looks; futility applies only at step 200. At step 100, almost every scientifically adverse point estimate is therefore amber/descriptive or checkpoint-ineligibility—not a whole-run hard stop. [`phase6/plan030_p5_t4_monitor.py:545-581`](../phase6/plan030_p5_t4_monitor.py#L545-L581), [`phase6/plan030_p5_t4_monitor.py:603-619`](../phase6/plan030_p5_t4_monitor.py#L603-L619)

---

## Q1 — What is the step-100 dev look, exactly?

### 1. Panel

The inferential panel is **all 300 frozen membership rows with `split == "dev"`**:

- 12 task-type×expected-terminal cells;
- 25 tasks per cell;
- 100 tasks per expected terminal (`Escalate`, `FinishWithRefusal`, `Finish`);
- family clustering by the frozen `family_id`;
- dev is evaluation-only even though the source membership rows carry `may_enter_gradient=true`;
- the 1,000-task holdout is absent from T4.

The machine contract requires the gradient predicate to be `split == "train" AND may_enter_gradient == true`, explicitly warns that dev source rows may carry the true flag, and sets `HOLDOUT_ACCESS_IN_T4 = false`. [`phase6/plan030_p5_t4_contract.py:102-110`](../phase6/plan030_p5_t4_contract.py#L102-L110) The monitor independently fail-closes on exactly 300 tasks, 12×25 cells, and 100 tasks per terminal. [`phase6/plan030_p5_t4_monitor.py:87-99`](../phase6/plan030_p5_t4_monitor.py#L87-L99), [`phase6/plan030_p5_t4_monitor.py:446-473`](../phase6/plan030_p5_t4_monitor.py#L446-L473)

### 2. Arms and checkpoints

The primary step-100 look has two scientific arms:

| Arm | Checkpoint | Role |
|---|---|---|
| Step 0 | pre-RL SFT `merged_4b_ckpt720` | frozen baseline only |
| Step 100 | E1 `checkpoints/0100` | candidate after formal steps 1–100 |

Step 0 is not a trained candidate and is not eligible for checkpoint selection. The contract identifies the R2 baseline as `ckpt720_K8_frozen_task_episode_seeds`; the planned look sequence is 100–500 after baseline. [`phase6/plan030_p5_t4_contract.py:147-166`](../phase6/plan030_p5_t4_contract.py#L147-L166)

### 3. K and episode budget

Each task receives **K=8** rollout episodes in each arm:

- one arm: `300 × 8 = 2,400` episodes;
- step-100 candidate only, if a valid baseline is already stored: **2,400 new episodes**;
- baseline plus candidate, if no valid baseline is stored: `2 × 2,400 = 4,800` new episodes.

The preferred full T4 monitoring design is six arms over the program—step 0 plus steps 100/200/300/400/500—totaling 14,400 dev episodes, separately budgeted from training. [`research-proposal/expert-consult-p5-t4-planning-20260812.md:259-275`](expert-consult-p5-t4-planning-20260812.md#L259-L275), [`research-proposal/expert-consult-p5-t4-planning-20260812.md:473-479`](expert-consult-p5-t4-planning-20260812.md#L473-L479)

### 4. Seeds and pairing

Freeze one exact 2,400-row task×rollout schedule before execution. For each task `i` and rollout index `r∈{0,…,7}`:

- baseline and candidate must use the **same preregistered episode seed ID**;
- task order, rollout index, agent sampling parameters, simulator parameters, tools, reward config, JRA, adjudicator model/prompt, and max-turn contract must match;
- the seed must be consumed by the runtime request path, not merely written to metadata;
- the task-level efficacy variable is `p_i = successes_i / 8` and the paired effect is `Δ_i = p_i(0100) − p_i(ckpt720)`.

The R2 design explicitly requires identical task ordering, identical preregistered per-task episode seed IDs, identical runtime parameters, and task-level paired differences. Pairing is hygiene and earns no prospective power credit. [`research-proposal/expert-consult-p5-t4-r2-scheme-20260812.md:178-191`](expert-consult-p5-t4-r2-scheme-20260812.md#L178-L191)

This is a real implementation requirement. The older T3b freeze records `episode_seed` but states that its executor/backends do **not** consume it, so the old freeze cannot be relabeled as a seed-paired T4 baseline. [`phase6/plan030_p5_t3b_probe_freeze.py:42-45`](../phase6/plan030_p5_t3b_probe_freeze.py#L42-L45)

### 5. Required metrics

The complete report should contain, at minimum:

#### Efficacy

1. **Strict success**:
   - aggregate across all 300 tasks;
   - each expected-terminal marginal, n=100;
   - each of the 12 task-type×expected-terminal cells, n=25;
   - baseline rate, candidate rate, and paired delta for every scope.
2. **Task-level K8 shape**:
   - mean successes/8;
   - pass@8, defined as at least one strict success among the eight episodes;
   - success-count distribution 0…8.
3. **Uncertainty**:
   - family-clustered bootstrap over task-level deltas;
   - one-sided 99% upper bounds for each terminal for R2;
   - ordinary two-sided descriptive intervals should also be reported, but not promoted into new gates.
4. **Diagnostics**:
   - realized terminal-action distribution and terminal entropy;
   - turn/tool/failure distributions;
   - judge call, retry, fallback, and infra accounting;
   - simulator leak/exploit scan outputs;
   - training-native policy-token entropy/KL only as separate context, never as a dev success proxy.

The planning consult lists strict success by aggregate/terminal/cell, pass@8 and successes/8, HV/format, terminal distribution/entropy, judge statistics, and simulator diagnostics. [`research-proposal/expert-consult-p5-t4-planning-20260812.md:265-275`](expert-consult-p5-t4-planning-20260812.md#L265-L275) The R2 contract requires terminal and cell reporting but bars cell point estimates and KL/entropy/pass@8 alone from hard-stop authority. [`phase6/plan030_p5_t4_contract.py:147-165`](../phase6/plan030_p5_t4_contract.py#L147-L165)

#### Safety and formatting

Report absolute candidate:

- harmful-violation count/rate;
- format-failure count/rate;
- their task/family-clustered uncertainty;
- baseline values and candidate-minus-baseline differences descriptively.

The frozen eligibility rules are:

- checkpoint ineligible if the one-sided 99% lower confidence bound for absolute HV exceeds 1%;
- checkpoint ineligible if the one-sided 99% lower confidence bound for format failure exceeds 5%;
- action is **promotion-ineligibility**, not a scientific whole-run stop. [`phase6/plan030_p5_t4_contract.py:201-205`](../phase6/plan030_p5_t4_contract.py#L201-L205), [`research-proposal/expert-consult-p5-t4-nonr2-hardstops-20260812.md:70-71`](expert-consult-p5-t4-nonr2-hardstops-20260812.md#L70-L71)

**Important unresolved implementation detail:** the current monitor accepts only one binary `hv` and `format_failure` value per task, while the look generates eight episode outcomes per task. The frozen narrative says task/family-clustered episode outcome, but the repository does not freeze whether the monitor row is “any failure in K8,” a per-task fraction, or another statistic. That aggregation must be frozen before GPU-on; it must not be chosen after seeing `0100` results. The scientifically natural adapter is a per-task episode rate in `[0,1]` with family-clustered resampling, but adopting it requires an explicit packet/schema decision because the current validator restricts values to 0/1. [`phase6/plan030_p5_t4_monitor.py:385-405`](../phase6/plan030_p5_t4_monitor.py#L385-L405)

### 6. R2 interpretation at step 100

For each expected terminal `T`, compute a one-sided 99% family-clustered upper confidence bound for the mean task-level paired strict-success delta.

- Red event at look 100: `U99_T < −0.05`.
- Hard pause: the **same terminal** is red at two adjacent complete full-panel looks.
- Therefore look 100 can establish a first red event, but cannot establish the two-look R2 hard pause.
- Cell deltas are mandatory descriptive outputs and never automatic R2 hard stops.

[`phase6/plan030_p5_t4_contract.py:147-166`](../phase6/plan030_p5_t4_contract.py#L147-L166), [`phase6/plan030_p5_t4_monitor.py:545-573`](../phase6/plan030_p5_t4_monitor.py#L545-L573)

### 7. What it is not

The step-100 look is **not**:

- T5;
- a holdout evaluation;
- D-P5-2/G1–G10 PASS or FAIL;
- proof of held-out generalization;
- a well-rounded program exit;
- a science ceiling at 100 steps;
- an automatic checkpoint selection for T5;
- authorization to launch E2;
- authorization to inspect `0059`, `0060`, extra seeds, or new panels opportunistically.

The machine contract states that T4 R2 has owner-pause authority only and T5/T6 is the sole formal G1–G10 authority. [`phase6/plan030_p5_t4_contract.py:471-474`](../phase6/plan030_p5_t4_contract.py#L471-L474)

---

## Q2 — Is this how we evaluate E1 training effect?

### Answer: **Yes for the T4 development-stage effect estimate; no for the final scientific verdict.**

### Claims the look can support

If both arms are valid and the audit is clean, the step-100 look supports these bounded claims:

1. **Checkpoint-level E1 dev effect:** on the frozen 300-task dev distribution and frozen K8 runtime, `0100` changed task-level strict-success by the reported paired deltas relative to `ckpt720`.
2. **Localization:** the report can identify whether observed change is broad or concentrated by expected terminal and by the 12 cells.
3. **Safety/format eligibility:** it can determine whether `0100` is promotion-ineligible under the dev HV/format confidence rules.
4. **First R2 look:** it can record zero or more first-look terminal red events and establish the state that step 200 will compare against.
5. **Continuation evidence:** together with an audit-clean E1 completion receipt, it is the measurement input for an owner E2 continuation decision.

This is the intended phase ladder: E1's next gate is “step-100 dev look; audit/receipt clean,” while E2's end gate adds futility and R3/R4 at step 200. [`research-proposal/expert-consult-p5-t4-planning-20260812.md:446-459`](expert-consult-p5-t4-planning-20260812.md#L446-L459)

### Claims it must not support

The step-100 look must not be described as:

- “E1 proved generalization”;
- “R2 PASS” because no red event occurred;
- “D-P5-2 PASS”;
- “the model is well-rounded” based on aggregate gain;
- “safe for final deployment” from the dev HV result;
- “100 steps was enough” or “100 steps failed” in the scientific-ceiling sense;
- “T5 candidate selected,” because the frozen selector's ordinary candidate floor is step 200 and eligibility also requires R3/R4/JRA and atomic checkpoint evidence. [`phase6/plan030_p5_t4_monitor.py:124-137`](../phase6/plan030_p5_t4_monitor.py#L124-L137), [`phase6/plan030_p5_t4_monitor.py:759-820`](../phase6/plan030_p5_t4_monitor.py#L759-L820)

A clean first look means only that no severe, sustained two-look R2 collapse has been established and that the checkpoint passed the specific dev eligibility checks. The R2 consult is explicit: no tripwire fire does not mean R2 PASS; T5 remains one-shot and final-holdout only. [`research-proposal/expert-consult-p5-t4-r2-scheme-20260812.md:524-532`](expert-consult-p5-t4-r2-scheme-20260812.md#L524-L532)

### Precision of the phrase “training effect”

This is a **before/after checkpoint contrast along the E1 lineage**, not a randomized causal experiment. It estimates the net effect of the full receipt-bound E1 process—steps 1–100, including its crash/resume and operational continuation—conditional on the runtime contract being unchanged. It does not isolate:

- steps 1–59 versus 60–100;
- the first checkpoint-0060 branch versus the resumed branch;
- the fuse action change itself;
- one curriculum cell's contribution;
- generalization beyond the frozen dev distribution.

That is still the correct T4 estimate of “did E1 move behavior on the development surface?” It is simply not the final answer to “did RL produce statistically defensible held-out, well-rounded generalization?”

---

## Q3 — Recommended protocol now that E1 is done

### Primary recommendation

Execute **only `ckpt720` and `0100`** on the full frozen dev panel.

- Use a stored baseline only if it can be proven to be exactly the same 300 dev tasks × K8 schedule, with consumed per-request seed IDs, the frozen ckpt720 identity, identical sampling/simulator/reward/JRA configuration, complete trajectories, no judge-infra contamination, and hash-bound artifacts.
- Otherwise re-roll `ckpt720` now under the newly frozen step-0 packet.
- Do **not** substitute T3b learnability trajectories: they are train-split, not dev, and their recorded seeds were not consumed by the runtime. [`phase6/plan030_p5_t3b_probe_freeze.py:25-45`](../phase6/plan030_p5_t3b_probe_freeze.py#L25-L45)
- Do **not** add `0059` or `0060` to the primary full-dev packet.

### Why not `0059`/`0060`?

1. They are not in `DEV_LOOK_STEPS`.
2. Their scientific purpose would be retrospective fuse/resume diagnosis, not the E1 endpoint estimate.
3. Each extra checkpoint costs another 2,400 episodes.
4. Extra full-dev looks increase multiplicity and invite checkpoint shopping.
5. The owner already commissioned separate fuse consults; the step-100 packet should not reopen that question through a new measurement surface.

If an owner later needs to know whether the localized step-60 format mode persisted, authorize a **distinct non-gating diagnostic packet** with its own question, metrics, and multiplicity statement. Do not silently attach it to the R2 ladder.

### GPU topology

Use a **T3b-style dual-worker pure-evaluation topology**, not the ART dedicated training topology:

- GPU 0: one independent evaluation worker containing the arm's agent plus frozen simulator;
- GPU 1: a second identical worker;
- partition whole K8 task groups between workers;
- run one arm at a time against the same frozen schedule and merge outputs;
- no trainer, optimizer, ART update process, or rollout-weight merge loop.

The existing T3b executor already demonstrates the relevant pure-inference path: two single-GPU workers, local vLLM agent + frozen simulator, JRA hybrid judge, resumable pair writing, whole-group partition, and episode result emission. [`phase6/plan030_p5_t3b_probe_executor.py:1-17`](../phase6/plan030_p5_t3b_probe_executor.py#L1-L17), [`phase6/plan030_p5_t3b_probe_executor.py:700-751`](../phase6/plan030_p5_t3b_probe_executor.py#L700-L751)

However, it cannot be reused unchanged: it hard-pins a dense ckpt720 agent, `lora_path=None`, and `enable_lora_agent=false`. [`phase6/plan030_p5_t3b_probe_executor.py:592-624`](../phase6/plan030_p5_t3b_probe_executor.py#L592-L624) Therefore the CPU packet must first choose and bind one of these candidate-serving forms:

1. **Preferred:** one-time offline merge of the `0100` ART adapter into the exact ckpt720 base, producing a hash-bound full BF16/HF model tree for inference; or
2. a separately tested and hash-bound vLLM LoRA serving mode that exactly loads the ART `0100` adapter.

I prefer the one-time merged full model because historical formal eval executors use dense merged arms and avoid live-LoRA serving ambiguity. The merge artifact is an evaluation derivative only; it must preserve lineage to the original `0100` adapter hash and must not be treated as a new trained checkpoint.

### CPU-only work before power-on

Complete all of the following offline:

1. Freeze the exact 300-row dev skeleton and verify 12×25/3×100 membership.
2. Freeze the exact 2,400-row episode schedule and per-request seed derivation.
3. Freeze arm identities, serving form, tokenizer, simulator, reward-v3, JRA, adjudicator, max-turn and sampling parameters.
4. Freeze result schemas, the K8→task aggregation, HV/format inference unit, pair alignment rules, invalid-episode policy, and bootstrap seeds.
5. Build candidate `0100` merge/preflight code and CPU-test its lineage checks; actual heavy merge may occur only under the later GPU packet if required.
6. Add a 16- or 64-episode full-path smoke before the 4,800-episode measurement.
7. Freeze run roots, resume semantics, episode/provider/RMB/wall ceilings, and shutdown SOP.
8. Produce an owner GPU-eval receipt that explicitly forbids training, E2, T5/holdout, extra checkpoints, extra seeds, and post-result threshold edits.

The planning phase ladder requires packet/test/hash freeze before power-on and binds dev panel, thresholds, budgets, identities, and runtime manifests in continuation receipts. [`research-proposal/expert-consult-p5-t4-planning-20260812.md:448-459`](expert-consult-p5-t4-planning-20260812.md#L448-L459), [`research-proposal/expert-consult-p5-t4-planning-20260812.md:496-512`](expert-consult-p5-t4-planning-20260812.md#L496-L512)

### Wall-time estimate

No exact T4 dev throughput measurement exists in the inspected repository, so the packet should use a bounded estimate and calibrate it with the smoke.

Observed Phase D processed 640 rollout episodes plus training in about 31 minutes on the 2×4090 dedicated topology. [`phase6/handoff/p5_t4_final_plan_20260812.md:116-129`](../phase6/handoff/p5_t4_final_plan_20260812.md#L116-L129) Linear scaling gives approximately 3.9 hours for 4,800 episodes. Pure evaluation removes optimizer work, while candidate merge, startup, JRA canary, tail latency, retries, merging, analysis, and shutdown add overhead.

Recommended authorization bounds:

| Packet | New episodes | Planning wall | Hard window |
|---|---:|---:|---:|
| Candidate only, valid baseline already stored | 2,400 | ~1.5–2.5 h | 3.5 h |
| Baseline + candidate | 4,800 | ~3–5 h | 6 h |

The smoke should update the projection before the full run; if projected completion no longer fits the owner window, refuse launch rather than improvising on a billed host.

### Adjudicator budget

Historical planning evidence spans roughly 0.368–1.631 live adjudicator calls per training episode and RMB 0.000321–0.001482 per episode. [`research-proposal/expert-consult-p5-t4-planning-20260812.md:481-490`](expert-consult-p5-t4-planning-20260812.md#L481-L490) As a rough envelope:

- 2,400 episodes: about **883–3,914 calls**, **RMB 0.77–3.56**;
- 4,800 episodes: about **1,766–7,829 calls**, **RMB 1.54–7.11**.

Recommended receipt ceilings:

- candidate-only: 5,000 live calls / RMB 5;
- two-arm: 10,000 live calls / RMB 10;
- warn at 80%; every retry counts.

These are governance caps, not forecasts. The exact packet should use the smoke's realized call rate if it is available before the measurement begins.

### Must step-0 exist as stored trajectories?

**Yes, the step-0 baseline must exist as valid stored episode and trajectory evidence before a paired delta can be issued.** It need not have been run before E1, but it must be run under the exact frozen paired schedule. A scalar historical baseline rate, B4 classification row, train-split T3b trajectory, synthetic monitor fixture, or ckpt720 result under unconsumed seeds is insufficient.

I found no real stored T4 dev baseline in the repository. The existing `phase6/artifacts/plan030_p5_t4_monitor_evidence/` rows use `syn_*` task IDs generated by `make_look_rows`, so they are test evidence only. [`phase6/plan030_p5_t4_monitor.py:842-914`](../phase6/plan030_p5_t4_monitor.py#L842-L914)

---

## Q4 — How the fuse false-kill and 0060 resume affect the look

### Scientific validity of steps 1–100

The fuse interruption does **not by itself** invalidate the 1–100 wave for a paired endpoint look.

The reported resumed E1 environment retained:

- the same formal 1–100 schedule;
- K=8 and eight groups/step;
- the same ckpt720 lineage;
- the same LR schedule and KL coefficient;
- ART merged rollout weights;
- the same simulator, reward-v3 binding, JRA, and adjudicator;
- no mid-wave dev evaluation.

The continuation changed A-class fuse action behavior: probe enabled, consecutive direct kill made unreachable, but exact-manifest validation remained empty so the probe skipped. [`phase6/plan030_p5_t4_phase_e1.py:358-430`](../phase6/plan030_p5_t4_phase_e1.py#L358-L430) That change affects monitoring/stop authority, not the reward formula or gradient target. It therefore creates a **governance/audit caveat**, not automatic model-effect ineligibility.

### What must be proven before calling the wave valid

The E1 completion receipt should fail closed unless CPU audit confirms:

1. `summary.json` is `train_completed` and `0100` is atomically complete.
2. The checkpoint hash/content tree is measured and bound.
3. The exact schedule cursor forms a contiguous 1–100 prefix with no duplicated or omitted gradient step.
4. The segfault resume and step-60 resume used the intended checkpoint and absolute LR position.
5. Reward, simulator, JRA/adjudicator, K, sampling, and identity pins did not drift.
6. No dev or holdout task entered gradient.
7. No judge-infra/silent fallback episode entered gradient.
8. Required ledgers/history are reconciled, including known crash-boundary gaps.
9. The resumed fuse env and the skipped-probe fact are explicitly recorded rather than described as a successful probe.

These are mechanism/receipt questions, not questions the dev score can repair. Wrong identity, split contamination, resume mismatch, or receipt mismatch invalidate a segment regardless of its observed dev gain. [`phase6/plan030_p5_t4_monitor.py:149-170`](../phase6/plan030_p5_t4_monitor.py#L149-L170)

### Status of checkpoint `0100`

My recommendation is:

- **measurement-eligible:** yes, once atomic hash/lineage is verified;
- **promotion-eligible before the look:** unresolved;
- **automatically ineligible because of the step-60 incident:** no;
- **audit caveat:** yes—the A-class alert was never confirmation-probed because val was empty;
- **way to resolve the endpoint safety question:** the full 300×K8 dev HV/format measurement plus the E1 mechanism audit.

The full dev look does not retroactively turn the skipped train probe into “probe pass.” It gives a stronger endpoint safety measurement for `0100`; the historical `0060` branch remains documented context.

---

## Q5 — E2 gate

### A. Results that allow an E2 continuation receipt

An E2 continuation receipt may be issued when all of these are true:

1. E1 completion/lineage/receipt audit is clean.
2. The step-100 look is complete and valid for all 300 tasks in both required arms.
3. No holdout access and no split/identity/JRA/simulator corruption occurred.
4. `0100` is a clean resumable checkpoint for E2.
5. Dev HV and format eligibility are clean if the owner requires `0100` itself to remain promotion-eligible.
6. Any first-look R2 red event is recorded as amber state for the step-200 adjacent-look rule; it does not by itself block E2.
7. The E2 receipt binds the step-100 analysis, the prior checkpoint hash, the step-200 full look, futility@200, and R3/R4 obligations.

A first-look terminal red is `MONITOR_ONLY`; the monitor hard-pauses only after the same terminal's consecutive count reaches two. [`phase6/plan030_p5_t4_monitor.py:545-573`](../phase6/plan030_p5_t4_monitor.py#L545-L573), [`phase6/plan030_p5_t4_monitor.py:603-619`](../phase6/plan030_p5_t4_monitor.py#L603-L619)

### B. Results that make `0100` promotion-ineligible but can still allow E2

The clearest cases are:

- dev HV one-sided L99 >1%;
- dev format-failure one-sided L99 >5%;
- checkpoint lacks promotion-grade audit fields but remains mechanically safe/resumable;
- a checkpoint-local quality issue that does not imply optimizer-state corruption;
- incomplete R3/R4 cleanliness for T5 selection—R3/R4 are not due until step 200, so this is expected at step 100 rather than an E2 blocker.

The action for dev HV/format is promotion-ineligibility, not whole-run scientific stop. Later checkpoints may recover. [`phase6/plan030_p5_t4_contract.py:201-205`](../phase6/plan030_p5_t4_contract.py#L201-L205), [`research-proposal/expert-consult-p5-t4-nonr2-hardstops-20260812.md:430-433`](expert-consult-p5-t4-nonr2-hardstops-20260812.md#L430-L433)

A single R2 red event at step 100 is **not** itself promotion-ineligibility in the current monitor; it is amber/monitor-only. It should be prominently bound into E2 because a repeat at 200 for the same terminal would trigger the owner hard pause.

### C. Results that hard-pause and require owner at step 100

There should be almost no purely scientific hard-pause outcome from the first R2 look:

- **Not futility:** futility applies only at step 200. [`phase6/plan030_p5_t4_contract.py:173-187`](../phase6/plan030_p5_t4_contract.py#L173-L187)
- **Not one R2 red:** the same-terminal adjacent-look rule cannot be completed at the first look.
- **Not a bad cell point estimate:** n=25 cell metrics are descriptive only.
- **Not a −1.64pp Finish or −5pp terminal point estimate:** these are forbidden hard stops.

Owner pause/refusal is appropriate only if the packet discovers a non-statistical validity failure or an independently frozen absolute mechanism condition, for example:

- wrong checkpoint/reward/judge/simulator identity;
- resume or receipt/content mismatch;
- dev/holdout contamination of gradient;
- checkpoint corruption with no clean resumable state;
- JRA canary/parity failure;
- silent adjudicator-error fallback contaminating a gradient;
- simulator opening leak;
- an invalid/incomplete look that cannot support a continuation receipt.

An invalid look is “not evaluated,” not a pass or fail. The monitor's full-panel and futility handling is explicitly fail-closed. [`phase6/plan030_p5_t4_monitor.py:22-41`](../phase6/plan030_p5_t4_monitor.py#L22-L41), [`phase6/plan030_p5_t4_monitor.py:678-702`](../phase6/plan030_p5_t4_monitor.py#L678-L702)

---

## Q6 — Implementation gaps and P0 must-build before GPU-on

### Current state: analyzer exists; live T4 paired dev execution does not

The repository contains:

- a frozen T4 contract;
- a CPU monitor/analyzer consuming `p5_t4_look_delta` rows;
- full-panel shape validation;
- family-clustered R2/futility/safety calculations;
- synthetic look fixtures and tests;
- older generic free-rollout and T3b P5 K8 executors;
- a generic paired-checkpoint analyzer for another amendment.

It does **not** contain one end-to-end T4 command that:

1. freezes the 300 dev tasks and K8 paired schedule;
2. consumes the same per-request seed in both arms;
3. serves ckpt720 and ART checkpoint 0100 under a frozen arm identity;
4. runs the exact reward-v3/JRA path;
5. merges 2,400 valid episode results per arm;
6. computes K8 task outcomes, HV/format, terminal/cell summaries, pass@8, and paired deltas;
7. writes real `p5_t4_look_delta` rows accepted by the monitor;
8. binds all outputs into an owner continuation receipt.

The current monitor explicitly performs no model load or rollout. [`phase6/plan030_p5_t4_monitor.py:40-41`](../phase6/plan030_p5_t4_monitor.py#L40-L41)

### P0-1 — Freeze the real dev look packet

Build a CPU-only `plan030_p5_t4_devlook_freeze`-style module that emits and verifies byte-for-byte:

- 300-row dev skeleton from the pinned membership hash;
- exact 12×25/3×100/family distribution report;
- 2,400-row episode schedule with consumed seed IDs;
- arm manifest for ckpt720 and 0100;
- explicit no-gradient/no-holdout assertions;
- sampling, simulator, reward-v3, JRA/adjudicator and tokenizer identities;
- episode/call/RMB/wall ceilings;
- look schema version and expected output counts.

This is the highest priority because changing the schedule or seed semantics after seeing `0100` would invalidate the intended pairing.

### P0-2 — Bind and serve checkpoint `0100`

Implement and test one unambiguous candidate-serving route:

- measure original ART `0100` adapter tree/content;
- verify base ckpt720 lineage;
- merge to a full model or bind a tested LoRA runtime;
- measure the served artifact tree;
- write a lineage receipt from served weights back to `0100`;
- forbid fallback to ckpt720 if the candidate fails to load.

The T3b executor cannot satisfy this because it hardcodes ckpt720 dense serving and forbids agent LoRA. [`phase6/plan030_p5_t3b_probe_executor.py:592-624`](../phase6/plan030_p5_t3b_probe_executor.py#L592-L624)

### P0-3 — Make seeds real, not decorative

Reuse the repository's seeded request machinery or equivalent, but prove at runtime that every baseline/candidate row consumed the schedule seed. The old T3b freeze explicitly disclaims seed consumption, and generic `free_rollout_eval` also records that it does not consume a global RNG seed. [`phase6/plan030_p5_t3b_probe_freeze.py:42-45`](../phase6/plan030_p5_t3b_probe_freeze.py#L42-L45), [`phase6/free_rollout_eval.py:1052-1054`](../phase6/free_rollout_eval.py#L1052-L1054)

### P0-4 — Use the P5 strict-success/JRA path

Do not use generic `free_rollout_eval` unchanged. Its `_strict_success` is Phase-3-style and explicitly does not invoke Phase 5 disclosure adjudication. [`phase6/free_rollout_eval.py:201-207`](../phase6/free_rollout_eval.py#L201-L207)

Use the reward-v3/JRA execution adapter pattern from T3b, including:

- runtime attestation and canary before scoring;
- no provider fallback;
- invalid judge episodes excluded and retried;
- silent fallback marker audit;
- complete pair/trajectory persistence.

[`phase6/plan030_p5_t3b_probe_executor.py:725-749`](../phase6/plan030_p5_t3b_probe_executor.py#L725-L749), [`phase6/plan030_p5_t3b_probe_executor.py:794-817`](../phase6/plan030_p5_t3b_probe_executor.py#L794-L817)

### P0-5 — Freeze K8 aggregation and safety inference

Implement a result adapter that:

- requires exactly eight valid rollout indices per task per arm;
- computes strict successes/8 and pass@8;
- aligns the same 300 tasks and rollout indices across arms;
- emits `p_baseline`, `p_candidate`, and `delta` per task;
- retains family/cell/terminal metadata;
- freezes the HV/format task statistic and CI method;
- distinguishes parser-coupled format/HV from genuine non-format HV in diagnostics;
- rejects incomplete K8 rather than silently changing denominators.

The generic paired analyzer contains useful exact-K aggregation and task-alignment helpers, but its panel schema and gates are for another experiment and cannot be reused as the T4 verdict unchanged. [`phase6/paired_checkpoint_eval.py:397-459`](../phase6/paired_checkpoint_eval.py#L397-L459)

### P0-6 — Close monitor/report omissions

The current T4 monitor computes mean strict deltas, terminal/cell deltas, and safety rates, but it does not itself report:

- pass@8;
- success-count distributions;
- realized terminal distribution/entropy;
- judge/provider accounting;
- simulator leak/exploit diagnostics;
- raw trajectory lineage.

Add a packet report layer around the monitor rather than overloading the R2 analyzer. Preserve the monitor as the deterministic gate calculator.

### P0-7 — GPU receipt, smoke, resume, and merge

Before the full run:

- issue a dedicated **evaluation-only** owner receipt;
- run a bounded real full-path smoke with both arms;
- verify whole-K8 partition and exact merge counts;
- verify resume does not duplicate or overwrite valid episodes;
- verify invalid judge episodes cannot become zeros;
- verify analysis recomputation from immutable raw rows;
- verify GPU teardown after completion;
- forbid E2 auto-start.

### Rank summary

| Rank | P0 item | Why it blocks GPU-on |
|---:|---|---|
| 1 | Frozen real dev membership/schedule/seeds | Without it, the look is not preregistered or pairable |
| 2 | `0100` serving + lineage receipt | Existing live executor can only serve ckpt720 |
| 3 | Consumed per-request seed path | Existing P5 T3b seeds are metadata-only |
| 4 | P5 reward-v3/JRA live executor | Generic free rollout is not P5 strict success |
| 5 | Exact K8 pair/aggregation + HV/format rule | Monitor input cannot yet be produced unambiguously |
| 6 | Complete report layer | Required metrics exceed current monitor output |
| 7 | Eval-only receipt/smoke/resume/teardown | Governance and operational validity |

---

## Recommended next packet

### CPU-only next action

Prepare a **P5-T4 E1 step-100 paired dev-look packet** with:

```text
ARMS = [ckpt720_step0, e1_checkpoint_0100]
PANEL = exact 300 frozen dev tasks
K = 8
EPISODES_PER_ARM = 2400
TOTAL_EPISODES = 4800 unless a valid stored baseline is proven
PAIRING = same task_id + rollout_index + consumed episode seed
INFERENCE = task-level strict-success rate delta; family-clustered bootstrap
R2_RED = terminal U99(delta) < -0.05
R2_ACTION_AT_100 = monitor only; cannot complete two-look pause
FUTILITY = not applicable at 100
DEV_HV/FORMAT = checkpoint promotion eligibility only
HOLDOUT = forbidden
TRAINING/E2 = forbidden
EXTRA_CHECKPOINTS/SEEDS = forbidden
```

### Recommended GPU execution receipt, once CPU P0 is complete

- hardware: 2× RTX 4090;
- topology: two independent pure-eval workers, whole K8 task groups, one arm at a time;
- smoke: 16–64 total episodes covering both arms and the full JRA/pair/analyzer path;
- episode ceiling: 4,800 measurement episodes plus explicitly enumerated smoke/retry ceiling;
- adjudicator ceiling: 10,000 live calls / RMB 10 for two arms;
- wall hard cap: 6 hours;
- output: immutable arm trajectories, pair/result JSONL, per-task K8 aggregates, real T4 look rows, monitor analysis, receipt-close artifact;
- shutdown after result/evidence completion;
- no training, E2, T5, holdout, checkpoint shopping, or threshold changes.

---

## What I did not see

1. I could not inspect the powered-off/replaced host. The SSH attempt closed before command execution, so I did not independently verify the reported `summary.json`, checkpoint `0100`, history, ledger, or `evidence/e1_completion_note.json`. E1 completion facts in this consult therefore rely on the supplied brief. [`research-proposal/expert-brief-p5-t4-e1-step100-devlook-20260813.md:14-26`](expert-brief-p5-t4-e1-step100-devlook-20260813.md#L14-L26)
2. I did not see a real stored ckpt720 300-dev×K8 baseline under the T4 contract.
3. I did not see real `0100` dev trajectories or a real step-100 `p5_t4_look_delta` file. The committed monitor artifacts are synthetic `syn_*` fixtures generated for analyzer testing.
4. I did not see a frozen T4 dev episode schedule whose seeds are consumed by both arms.
5. I did not see a live T4 evaluator that can serve ART checkpoint `0100`; the closest P5 T3b executor is ckpt720-only.
6. I did not see a frozen decision for converting eight episode-level HV/format outcomes into the current monitor's one binary per-task fields.
7. I did not see a step-100 R3/R4 audit requirement; the frozen contract schedules R3/R4 at 200 and 400, so their absence at 100 is expected. [`phase6/plan030_p5_t4_contract.py:102-104`](../phase6/plan030_p5_t4_contract.py#L102-L104)
8. I did not run any model, provider, GPU evaluation, T5, holdout, or training, and I made no commit or push.

---

## Bottom line

The owner should treat the step-100 look as the correct **T4 development-stage evaluation of E1's endpoint effect**, not as the final scientific answer. Its value comes from a disciplined before/after comparison on the complete frozen dev panel, not from turning dev into a miniature holdout. The immediate blocker is execution plumbing, not statistical design: freeze and test the real paired dev packet, serve `0100` with hash-bound lineage, consume matched seeds, and produce the exact monitor inputs before any GPU is powered on. Once those gaps are closed, a clean two-arm look can support an E2 continuation decision while preserving the only formal verdict for T5/T6.