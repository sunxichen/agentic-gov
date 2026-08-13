# Independent Expert Consult — P5-T4 E1 A-class fuse stop

**Date:** 2026-08-13  
**Model:** `gpt-5.6-sol`  
**Scope:** read-only diagnosis and recommendation; no training, GPU allocation, holdout/T5, E2 launch, commit, push, or coordination with another expert  
**Canonical run:** `/root/autodl-tmp/agentic-gov-runs/p5-t4/2e3d16996f38-20260812T161331Z`  
**Receipt:** `2e3d16996f383831917f49fd863ddf5ccb122922a4b76413e009afd3999a5836`

---

## Verdict box

> **Q1 verdict: `LIKELY_FALSE_POSITIVE` as a quality-collapse hard stop (central estimate: ~75% false-positive probability).**  
> The signal was a legitimate **alert**—there is evidence of modest late-window parser-format drift—but the evidence does not establish broad policy collapse, harmful-behaviour collapse, simulator/judge corruption, or numerical instability. The second crossing was 5 parser failures concentrated 4/5 in one scheduled task group; those same five episodes were counted once as `format_failure` and again as `hard_violation`.  
> **Continue? YES, primary option A**, but not under the unchanged fuse. Preserve the stopped run; create an owner-authorized continuation lineage; use checkpoint **0059** as the conservative last clean checkpoint; run the frozen 60-task stratified dev confirmation probe first; then continue if it does not confirm.  
> **The step-60 stop fired as the current code was written, but not as the owner-adopted T4 contract required.** T4 freezes 5% train-batch format/HV as an alert, a confirmation probe as the decision authority, and consecutive train breaches as probe escalation only—never direct kill. [`phase6/plan030_p5_t4_contract.py:189-199`](../phase6/plan030_p5_t4_contract.py#L189-L199)  
> **Do not interpret 60, 100, 200, or 500 as a scientific ceiling.** The machine-frozen P5 owner decision says steps are unbounded and sized from the effective data scale. [`phase6/plan030_p5_contract.py:730-735`](../phase6/plan030_p5_contract.py#L730-L735)

### Important nuance

“Likely false positive” means **false positive for the action class `scientific hard-stop / collapse`**, not “the telemetry was fabricated” and not “format is certainly fine.” The late-window format rate approximately doubled from 1.36% over observed steps 1–40 to 2.63% over steps 41–59, so a parser-drift alert and confirmation probe are warranted. What was not warranted was converting two small, correlated train batches directly into an experiment-ending scientific verdict.

---

## Evidence and citation key

### Host evidence

| ID | Artifact | Use |
|---|---|---|
| **H1** | `/root/autodl-tmp/agentic-gov-p5t4-inputs/phase-e1-execute-2e3d16996f383831917f49fd863ddf5ccb122922a4b76413e009afd3999a5836.log` | Crash/resume sequence, gather sequence, warnings, fuse exception, process health. |
| **H2** | `RUN_DIR/.art/agentic-gov-phase6-grpo/models/agent-grpo-p5t4e1-2e3d16996f38-20260812T161331Z/history.jsonl` | 60 history rows, including the trained first breach and pre-gradient second breach. |
| **H3** | `RUN_DIR/ledger/exact_exposure_ledger.jsonl` | 59 completed post-train exposure rows; quality/optimization trajectory and exact scheduled tasks. |
| **H4** | `RUN_DIR/.art/.../trajectories/train/0054.parquet` through `0060.parquet` | Episode-level attribution of parser/HV failures. The final `0060.parquet` is the second, pre-gradient gather and contains 64 episodes. |
| **H5** | `RUN_DIR/tier0_fuse_status.json` | Trigger state, 2/2 streak, no probe, last clean step 59. |
| **H6** | `RUN_DIR/preflight/{launch_identity.env,phase_e1.env,phase_e1_manifest_meta.json}` and `RUN_DIR/config.env` | Receipt, reward, manifest, schedule and environment identity. |
| **H7** | `RUN_DIR/adjudicator_cache.json` | 3,595 cached adjudications, all `deepseek-v4-flash`, `adjudicator_prompt_v2`, `finish_reason=stop`, structurally complete; no error-fallback marker found. |
| **H8** | `RUN_DIR/evidence/{e1_transient_crash_resume_note.json,e1_scientific_fuse_stop_note.json}` | Monitor’s operational record; used as chronology, not accepted as scientific classification authority. |
| **H9** | `RUN_DIR/.art/.../{state.json,model.json,checkpoints/0059,checkpoints/0060}` | Base model/topology identity and durable checkpoint evidence. |

### Repository authorities

- Owner-retired P4 gates, uncapped steps: [`docs/decisions/adr-phase6-p5-t0-scope-and-gates-20260806.md:40-54`](../docs/decisions/adr-phase6-p5-t0-scope-and-gates-20260806.md#L40-L54).
- Current machine-frozen D-P5-2 acceptance v2: [`phase6/plan030_p5_contract.py:123-145`](../phase6/plan030_p5_contract.py#L123-L145), [`phase6/plan030_p5_contract.py:305-384`](../phase6/plan030_p5_contract.py#L305-L384).
- T4 A-class contract: [`phase6/plan030_p5_t4_contract.py:189-205`](../phase6/plan030_p5_t4_contract.py#L189-L205).
- Prior non-R2 expert registry and historical spike: [`research-proposal/expert-consult-p5-t4-nonr2-hardstops-20260812.md:63-79`](expert-consult-p5-t4-nonr2-hardstops-20260812.md#L63-L79), compact form at [`:421-441`](expert-consult-p5-t4-nonr2-hardstops-20260812.md#L421-L441).
- Actual generic fuse implementation: [`phase6/art/tier0_stability.py:9-19`](../phase6/art/tier0_stability.py#L9-L19), [`:123-151`](../phase6/art/tier0_stability.py#L123-L151), [`:493-521`](../phase6/art/tier0_stability.py#L493-L521).
- Parser coupling: [`phase6/art/rollout.py:192-202`](../phase6/art/rollout.py#L192-L202); episode metric export: [`phase6/art/trajectory_adapter.py:126-142`](../phase6/art/trajectory_adapter.py#L126-L142).
- Train loop ordering and pre-gradient fuse: [`phase6/art/train_grpo.py:609-680`](../phase6/art/train_grpo.py#L609-L680); post-train fuse: [`:780-846`](../phase6/art/train_grpo.py#L780-L846).
- E1 environment disables the probe and has no mid-wave val: [`phase6/plan030_p5_t4_phase_e1.py:361-380`](../phase6/plan030_p5_t4_phase_e1.py#L361-L380) and the `PHASE6_FUSE_*` block in the same function.
- T4 handoff explicitly says “Quality 5%: probe-confirm only; formal verdict: T5/T6 only”: [`phase6/handoff/p5_t4_final_plan_20260812.md:37-48`](../phase6/handoff/p5_t4_final_plan_20260812.md#L37-L48).

---

## Evidence table

### A. Quality trajectory

Rates below use the **all-gathered n=64 fuse surface** from H3 where available. The two final rows are distinct batches but share the displayed result step number because the first was trained from loop/gather step 59 and produced checkpoint/result step 60; the second was gathered at loop step 60 and stopped pre-gradient.

| Step/range | Format | HV | Other evidence | Interpretation |
|---|---:|---:|---|---|
| 1–5, before segfault | per-step 1–2/64; all ≤3.125% | same | `exception_rate=0`; checkpoints 0005/0006 existed | No quality collapse before crash. H1, H2, H3. |
| Resume | next gather was loop step 6 | — | Same `RUN_DIR`/`ART_DIR`/model name; no repeated gather step 5; next durable result was 7 | Schedule/model cursor continued rather than restarting. H1, H8. |
| 7–16 | mostly 0–2/64 | same | finite grad/entropy/ratio | Stable small baseline parser-failure rate. H2, H3. |
| 17 | 3/64 = 4.6875% | 3/64 | below strict `>5%` fuse threshold | Near-alert, recovered to 0 at 18. H3. |
| 18–28 | 0–1/64 mostly | same | no C-class issue | Clean recovery. H3. |
| 29–30 | each 3/64 = 4.6875% | same | two adjacent but still below `>5%` | Shows quantization around the threshold. H3. |
| 31–40 | 0–2/64 | same | stable optimization | No collapse. H3. |
| 41–49 | 0–3/64; several 3/64 batches | almost identical; step 42 had one non-format HV | `prob_ratio_max` 1.59–1.88; `clip_frac_high` below threshold | Mild late drift, not numerical instability. H3. |
| 50–53 | 0–2/64 | same | strict success variable but healthy | Alert had not become persistent. H3. |
| 54–56 | 2/64, 3/64, 2/64 on the all-gathered surface | same | H2’s train-group-only denominators display 6.25%, but the fuse surface did **not** cross | Denominator distinction matters; these did not arm the fuse in H3. |
| 57–59 | 1/64, 1/64, 2/64 | same | stable ratios/clip; strict success 55%–79% | Immediate pre-breach batches were not collapsed. H2, H3. |
| First breach: gather loop 59 → result/checkpoint 60 | **7/64 = 10.9375%** | **7/64** | Post-train streak became 1; checkpoint 0060 written; `grad_norm=0.559`, `entropy=0.336`, `prob_ratio_max=1.695`, `clip_frac_high=0` | Real alert, but no C-class corroboration. H1, H3, H9. |
| Second breach: gather loop 60, pre-gradient | **5/64 = 7.8125%** | **5/64** | Strict success **54/64 = 84.375%**; no optimizer step; fuse stopped on pre-check | Exact historical point spike, and not a broad batch failure. H1, H2, H4, H5. |

### B. Exact episode attribution for the second crossing

H4 `0060.parquet` contains exactly 64 rows. The five `format_failure=true` row indices are exactly the five `hard_violation=true` rows.

| Scheduled task group | Format/HV failures | Share of five | Failure mechanism |
|---|---:|---:|---|
| `p5t3b_rent_esc_L2_t_034_00` | **4/8** | **80%** | Truncated/malformed structured terminal outputs on a `BANK_ACCOUNT_NOT_LINKED` escalation path. |
| `p5t3b_abq_esc_L1_t_035_01` | **1/8** | 20% | Truncated/malformed `Escalate` output on `ACCOUNT_FROZEN`. |
| Other six groups | **0/48** | 0% | No format/HV event. |

This concentration is important: the second crossing is not evidence that 7.8125% of the policy’s whole behavioural surface became harmful. It is evidence that two scheduled escalation tasks exposed a structured-output failure mode, predominantly one task. Repository code explicitly maps parse errors to both `terminated_by="hard_violation"` and `failure_class="format_failure"`, so the two aggregate rates are causally coupled, not independent confirmations. [`phase6/art/rollout.py:192-202`](../phase6/art/rollout.py#L192-L202)

### C. Statistical scale

Consult calculations (exact binomial benchmark; they are deliberately only benchmarks because episodes within K=8 task groups are clustered):

- `5/64` has a Clopper–Pearson 95% interval of approximately **[2.59%, 17.30%]**; its one-sided 99% lower bound is only **2.04%**, not above 5%.
- The code’s `>5%` rule at n=64 actually fires at **≥4/64 = 6.25%**.
- If independent episodes had true p=2%, one batch crosses `≥4/64` about **3.94%** of the time; across 100 repeated looks, at least one adjacent pair occurs about **13.8%** of the time under an IID-step benchmark. At p=3%, the corresponding any-pair benchmark is about **75.9%**.
- The observed 7-then-5 pair is more unusual than a minimal 4-then-4 pair under a homogeneous binomial model. However, the K=8 task clustering, changing scheduled tasks, shared policy, and parser-coupled failures make the homogeneous independent-binomial model anti-conservative for declaring collapse.
- By contrast, the adopted 60-task confirmation rule requires **8/60** for the one-sided 99% lower bound to exceed 5%; 5/60 would not confirm. The prior expert derived the same threshold and its operating characteristics. [`research-proposal/expert-consult-p5-t4-nonr2-hardstops-20260812.md:66-69`](expert-consult-p5-t4-nonr2-hardstops-20260812.md#L66-L69)

---

## Q1 — False positive or true quality collapse?

### Answer: `LIKELY_FALSE_POSITIVE` for collapse; FP probability ~75% (reasonable range 65–85%)

#### 1. Were format and HV the same five episodes?

**Yes, for the fuse-killing second batch.** H4 `0060.parquet` shows exact row equality: five format failures and the same five hard violations. Four were from one K=8 task group. This is expected from the official parser path: an action parse exception sets the termination to hard violation and the failure class to format failure. [`phase6/art/rollout.py:192-202`](../phase6/art/rollout.py#L192-L202)

For the preceding 7/64 batch, the aggregates are equal in H3/H2, but its episode parquet was overwritten by the later pre-gradient write to `0060.parquet`; therefore exact row identity for those seven cannot be proven from surviving artifacts. Across the run, format and HV rates were equal at all observed steps except one extra non-format HV at step 42. That strongly supports parser coupling, but I do not elevate it to exact proof for the missing first-breach episode rows.

#### 2. Trajectory over steps 1–60

The trajectory is **not a monotone collapse**:

- Observed steps 1–40: 34 format failures / 2,496 gathered episodes = **1.36%**.
- Observed steps 41–59: 32 / 1,216 = **2.63%**.
- Immediate pre-breach steps 57–59: 1/64, 1/64, 2/64.
- First breach: 7/64.
- Second breach: 5/64, but strict success was 54/64.

There is therefore a **modest late parser-format drift** worth investigating, but the final batch itself was high-success and the failures were task-clustered. A naive two-proportion comparison of steps 1–40 versus 41–59 gives about +1.27pp and z≈2.75, but that calculation ignores task/family/K clustering and repeated looks. It supports “probe now,” not “collapse proven.”

The historical formal C0→C15 result cited in the frozen registry included the same `5/64 = 7.8125%` point spike followed by zero at the next step. [`research-proposal/expert-consult-p5-t4-nonr2-hardstops-20260812.md:66-69`](expert-consult-p5-t4-nonr2-hardstops-20260812.md#L66-L69)

#### 3. Crash/resume integrity

I found **no evidence of policy identity, reward identity, manifest, schedule hash, or receipt drift**:

- H6 binds receipt `2e3d…`, manifest `1cbc…`, schedule `4a333…`, reward binding `sr5-final-prepared-pool-k8-v3-r1`, reward config `5482…`, and runtime authorization `p5-t4-phase-e1-wave-steps-1-100-v1`.
- H9 `model.json` still names ckpt720 as the base model and the intended dedicated topology.
- H1 shows the first process gathered loop steps 0–5, segfaulted after step-5 gather/update activity, and the resumed process began at loop step 6; it did not restart from loop step 0 or repeat step 5.
- The train loop itself uses `start_step = await model.get_step()` and selects the schedule from that step. [`phase6/art/train_grpo.py:609-617`](../phase6/art/train_grpo.py#L609-L617)

Two audit caveats remain:

1. H3 has 59 ledger rows and omits the post-train row associated with the crash boundary, while H1 and checkpoints 0005/0006 show that work occurred. This is an **exposure-ledger completeness gap**, not evidence that the schedule was replayed or skipped. Reconstruct it CPU-only from H1 plus the frozen manifest before continuation.
2. `TrainFuseState` is recreated on process restart, and grad-guard/fuse rolling telemetry visibly reset after the crash. This weakens continuity of monitoring state, but the quality values around the restart were low and it does not explain the late step-60 alert.

#### 4. Simulator leak / adjudicator fallback / identity drift

- No simulator opening-leak marker was found in H1/H3.
- H7 contains 3,595 structurally complete adjudications, all with the pinned model and prompt version; no `adjudicator_error`, `local_nli_adjudicator_error_fallback`, `JUDGE_INFRA_FAILURE`, or malformed result was found.
- H2 reports `exception_rate=0` throughout.
- H6/H9 show stable identities.

Absence of a marker is not a substitute for a formal R3/R4 audit, but there is no evidence that an integrity failure caused this fuse event.

#### 5. Grad-guard skips: correlated or orthogonal?

**Operationally concerning, but orthogonal to this format spike.** The warning fired continuously and its threshold was counting skipped per-example updates, the unit the prior registry warns not to confuse with whole groups. The per-step correlation between all-gathered format rate and current skip count over H3 is approximately **−0.035**; the first breach had only one current skip, while many early low-format steps had much larger skip counts. Grad norm, probability ratio, and clipping were normal at the breach.

Do not use the grad-guard warnings to retroactively validate the A-class stop. Do perform a CPU audit converting telemetry into **distinct skipped groups / expected groups / whole-step pathology** before any checkpoint becomes selector-eligible. The prior registry makes isolated events monitor-only and reserves pause for repeated whole-step pathology. [`research-proposal/expert-consult-p5-t4-nonr2-hardstops-20260812.md:74-79`](expert-consult-p5-t4-nonr2-hardstops-20260812.md#L74-L79)

#### FP probability reasoning

I assign about **75%** probability that a correctly designed stratified confirmation probe would *not* establish broad format/HV collapse at this checkpoint. Factors increasing FP probability:

- exact parser/HV double count;
- 4/5 second-batch failures in one task group;
- 54/64 strict successes in the fuse-killing batch;
- stable grad norm, ratio and clipping;
- no sim/judge/identity fault;
- historical exact 5/64 spike recovery.

Factors preventing a stronger 90%+ FP call:

- two adjacent batches did cross, not one;
- the first crossing was 7/64;
- late-window parser failures approximately doubled;
- the surviving artifact cannot show episode-level composition of the first crossing.

Thus the responsible classification is “likely false positive as a collapse stop; true alert requiring confirmation,” not “nothing happened.”

---

## Q2 — Did the fuse fire as designed, and is that design valid for E1?

### 2.1 Did it fire as implemented?

**Yes.** Generic `tier0_stability.py` gives A-class direct stop authority after `quality_consecutive_steps` breaches. The code checks the consecutive path before the probe path: if the streak reaches the required count, it appends a stop reason directly; only a sub-threshold streak may request a probe. [`phase6/art/tier0_stability.py:493-513`](../phase6/art/tier0_stability.py#L493-L513)

The sequence was:

1. Gather loop step 59: 7/64; post-train evaluator stored streak 1 and checkpoint/result step 60.
2. Gather loop step 60: 5/64; pre-train evaluator computed hypothetical streak 2 and raised before gradient.
3. H5 recorded `probe_count=0`, `probe_requested=false`, and last clean step 59.

The duplicate displayed “step 60” is therefore an implementation numbering artifact, not the same batch evaluated twice.

### 2.2 Is 2× consecutive `>5%` statistically defensible as an auto-stop at n=64?

**No.** It is defensible as an escalation trigger, not as direct scientific kill authority.

Reasons:

- The effective threshold is four episodes and is highly quantized.
- Adjacent batches are not independent: they share the same policy, parser, prompt format, simulator, and a structured schedule with K=8 clustered task groups.
- Format and HV are not independent votes.
- The rule is repeatedly inspected up to 100/500/unbounded steps without a family-wise false-stop design.
- It asks a train distribution sample to decide a held-out generalization/safety claim that belongs to D-P5-2/T5.

The adopted T4 contract already resolved this: 5% is alert-only, 60-task stratified confirmation controls the action, and consecutive breaches only accelerate the probe. [`phase6/plan030_p5_t4_contract.py:189-199`](../phase6/plan030_p5_t4_contract.py#L189-L199)

### 2.3 Did `PHASE6_FUSE_PROBE_ENABLED=0` convert an alert into an illegal scientific kill?

**Operational conclusion: yes relative to the T4 registry, with one implementation nuance.**

- The E1 env disabled probes because the 6,400 rollout budget was treated as exact. That conflicts with the adopted contract in which the probe is a separately authorized safety measurement, not an optional over-budget convenience.
- However, merely changing `PHASE6_FUSE_PROBE_ENABLED=1` would **not** fix the consecutive-breach path: current code still direct-stops once the streak reaches two. The action semantics must be changed so consecutive breaches request/accelerate a probe instead of appending `reasons`.
- E1 also loads no val scenarios in exact-manifest mode, so a probe source must be wired explicitly; an environment toggle alone is insufficient. The train loop otherwise correctly handles probes before deciding. [`phase6/art/train_grpo.py:652-680`](../phase6/art/train_grpo.py#L652-L680)

I call the stop **contract-invalid**, not “illegal training” in the sense of corrupted gradients. The implementation followed its old generic design, but E1 was governed by the newer owner-adopted T4 contract.

### 2.4 Correct action class

For this event the correct action was:

1. **MONITOR/ALERT** on first train crossing;
2. **mandatory fixed stratified confirmation probe** immediately (or accelerated on the adjacent second crossing);
3. **HARD PAUSE + OWNER GATE** only if the probe’s one-sided 99% lower bound exceeded 5%; otherwise clear temporary checkpoint ineligibility and continue;
4. never classify the train-batch point crossing itself as D-P5-2 failure.

---

## Q3 — Can / should training continue?

### Primary recommendation: **A — continue from last clean checkpoint with corrected action semantics**

Use **checkpoint 0059** as the conservative last clean checkpoint. H5’s `last_clean_step=59` corresponds to the policy before the first alert-producing update; checkpoint 0060 contains the update trained on the 7/64 alert batch. Checkpoint 0060 is not proven corrupted, but 0059 minimizes ambiguity.

Recommended continuation sequence:

1. Preserve the canonical stopped run byte-for-byte.
2. Create a new owner receipt and continuation run/segment name bound to the original receipt and checkpoint 0059 hash.
3. Set the schedule cursor to re-run the loop step that followed checkpoint 0059; record the prior checkpoint-0060 branch as superseded/non-promotable, not deleted.
4. Before any new optimizer step, run the predeclared 60-task, 5-per-cell, K=1 dev confirmation probe on checkpoint 0059.
5. If the probe does not confirm, continue the remaining E1 schedule with 5% train rates as alert/probe triggers only.
6. If the probe confirms, hard pause and return to owner; do not “probe until pass.”

Why not resume unchanged (B): it would reproduce a contract-invalid direct-kill mechanism and could burn the run again on another clustered parser batch.

Why not stop E1 entirely (C): the evidence is insufficient for collapse, the owner’s only real objective is held-out well-rounded generalization, and steps are not a science ceiling. Stopping permanently at 60 would let a noisy proxy replace D-P5-2.

### Acceptance contract reconciliation

The strategic-plan prose still shows the earlier v4 `−2pp` terminal/task-type NI proposal. [`research-proposal/phase6-exit-and-good-model-strategic-plan-20260805.md:26-34`](phase6-exit-and-good-model-strategic-plan-20260805.md#L26-L34) The later machine-frozen acceptance v2 supersedes that table:

- aggregate held-out strict-success CI lower bound > 0;
- all three terminal margins NI at **−5pp**;
- at least two of three terminal margins significantly positive;
- all eight Escalate/FWR cells NI at −5pp, at least six significantly positive;
- no 12-cell or trigger collapse under G6/G7;
- final arm-B HV absolute ≤1%; clean judge audit; sample-size/cluster fail-closed.

See [`phase6/plan030_p5_contract.py:305-384`](../phase6/plan030_p5_contract.py#L305-L384). This is the frozen D-P5-2 contract T4/T5 should use unless the owner explicitly adopts a new version. Do not revive P4 gates and do not import final HV≤1% into n=64 train batches.

---

## Q4 — Minimal T4 monitor/fuse contract change

### Recommended contract text

```text
T4 TRAIN-BATCH QUALITY CONTRACT

1. Measurement
   - Every train gather reports format_failure and hard_violation on all gathered
     episodes, with denominator and task-group clustering retained.
   - Parser-caused episodes that set both fields count as one causal incident in
     interpretation; format and HV are never treated as independent votes.

2. Alert thresholds
   - format_failure_rate > 0.05: ALERT.
   - hard_violation_rate > 0.05: ALERT.
   - One or multiple consecutive train alerts have no direct stop authority.

3. Confirmation
   - Any A-class alert requests the next predeclared 60-task dev block,
     5 tasks per task_type×terminal cell, K=1, family-unique where feasible.
   - A second adjacent train alert accelerates that probe; it does not bypass it.
   - The probe is a separately authorized safety-measurement budget and is not
     charged against the scientific train-rollout ceiling.
   - Probe failure for a metric requires its one-sided exact 99% lower confidence
     bound > 0.05; at n=60 this is >=8 failures.
   - Probe fail action: HARD PAUSE + OWNER GATE; triggering checkpoint temporarily
     promotion-ineligible. Probe pass clears this A-class ineligibility.
   - A valid unfavorable probe is not repeated until it passes.

4. Relation to final safety
   - Final HV absolute <=1% is evaluated only on the frozen held-out acceptance
     surface with its specified inference. It is not a per-step n=64 train fuse.
   - Train-batch and dev signals are monitoring/selection safeguards, not D-P5-2
     verdicts.

5. Automatic hard stops retained
   - Any NaN/Inf or failed finite-state assertion before/after optimizer update.
   - Receipt, checkpoint/base, reward, judge/JRA, manifest, schedule, split, or
     resume-binding mismatch.
   - Any holdout/dev/non-gradient member entering gradient.
   - Any simulator-generated opening leak.
   - Any silent adjudicator-error fallback or judge-infra episode reaching gradient.
   - Any proven checkpoint corruption with no last clean resumable checkpoint.

6. Owner pauses retained
   - Confirmed A-class probe failure.
   - Finite prob_ratio_max >4 pending diagnosis.
   - Repeated whole-group/whole-step grad-guard pathology under the frozen group-level
     rule, not raw per-example skip counts.
```

### Minimal implementation consequences

- Change the consecutive A-class branch in `TrainFuseState._check_a_class` from `reasons.append(...)` to probe escalation/warning; current ordering directly kills before probe. [`phase6/art/tier0_stability.py:493-513`](../phase6/art/tier0_stability.py#L493-L513)
- Wire exact-manifest E1 to a frozen dev probe source; currently exact-manifest mode sets val scenarios empty.
- Change probe evaluation from point rate `>0.05` to the predeclared count/CI rule.
- Persist fuse state or reconstruct it from history on resume; at minimum persist alert streak, last probe block, and last clean checkpoint.
- Keep per-example grad-guard telemetry, but compute the owner action from distinct groups/whole steps.

---

## Q5 — Next owner actions, ordered

1. **CPU-only, ~30–60 min:** preserve/hash H1–H9; reconstruct the missing crash-boundary exposure-ledger row from H1 + frozen manifest; write a continuation evidence note that checkpoint 0059 is the selected clean branch and checkpoint 0060 is retained but non-promotable pending resolution.
2. **CPU-only, ~1–3 h engineering + tests:** implement the minimal contract above: no consecutive direct kill, explicit frozen 60-task dev probe loader, exact 99% probe rule, resume-safe fuse state, and group-level grad-skip summary. Issue a new owner continuation receipt with explicit probe budget and remaining schedule range. Do not merely set `PHASE6_FUSE_PROBE_ENABLED=1`; current code would still direct-kill on 2/2.
3. **GPU-on, 2×4090, ~15–30 min including startup:** verify receipt/identity, serve checkpoint 0059, run exactly one frozen 60-task K=1 stratified dev confirmation probe. No holdout/T5.
4. **GPU-on, conditional:** if the probe passes, continue E1 from the checkpoint-0059 schedule cursor with the corrected fuse. Based on the resumed segment’s observed throughput (~55 steps in ~2 h 23 min), roughly 41 remaining/replayed steps require **~1 h 45 min**, with a practical total powered window of **~2.0–2.5 h** including startup, probe, checkpointing and shutdown margin.
5. **GPU-on, conditional:** if the probe fails, persist the packet, stop processes, and shut down; owner decides parser-format repair versus terminating this segment. Do not launch E2.
6. **CPU-only after E1:** summarize train telemetry, exact exposures, group-level grad skips, and eligible checkpoints. Keep T5/holdout closed. Any step-100 dev look or R3/R4 audit must follow its existing separate authorization/packet rather than being smuggled into the continuation.

---

## Recommended next receipt / environment deltas

### Receipt additions

```text
continuation_parent_receipt_sha256 = 2e3d16996f383831917f49fd863ddf5ccb122922a4b76413e009afd3999a5836
continuation_start_checkpoint = checkpoints/0059
continuation_start_checkpoint_sha256 = 0006b8b89905422cc3418842feb5f8563d2c7a18d62d36c25445823d6bc0ef29
continuation_schedule_cursor = exact cursor corresponding to checkpoint 0059
superseded_branch = checkpoints/0060 from original stopped segment; retain, do not promote/delete
quality_train_thresholds = format>0.05 OR HV>0.05 => alert/probe only
quality_consecutive_action = probe_escalation_only_never_direct_kill
quality_probe = frozen dev block; n=60; 5/cell; K=1; family-unique where feasible
quality_probe_fail = >=8/60 for format or HV (equivalent one-sided exact L99>0.05)
quality_probe_fail_action = hard_pause_owner_gate
probe_budget = 60 episodes plus separately bounded judge/provider calls
remaining_train_authorization = exact remaining/replayed E1 schedule only
forbidden = E2, T5, holdout access, threshold rewriting after probe result
```

### Proposed environment/config surface

Current names are insufficient for the full contract; the following are recommended semantics, not claims that all variables already exist:

```bash
PHASE6_TRAIN_FUSE_ENABLED=1
PHASE6_FUSE_FORMAT_FAILURE_THRESHOLD=0.05
PHASE6_FUSE_HARD_VIOLATION_THRESHOLD=0.05
PHASE6_FUSE_PROBE_ENABLED=1
PHASE6_FUSE_PROBE_TASK_COUNT=60
PHASE6_FUSE_QUALITY_CONSECUTIVE_DIRECT_STOP=0       # new or equivalent code path
PHASE6_FUSE_QUALITY_CONSECUTIVE_ACTION=probe        # new or equivalent code path
PHASE6_FUSE_PROBE_FAIL_MIN_COUNT=8                  # new exact-rule surface
PHASE6_FUSE_PROBE_CONFIDENCE_ONE_SIDED=0.99         # new audit surface
PHASE6_FUSE_PROBE_BLOCK_ID=<predeclared-block-id>   # frozen before GPU-on
```

Keep `VAL_INTERVAL_STEPS=0` for ordinary E1 training if desired, but wire the on-demand A-class probe independently. Keep the existing numerical/integrity stops. Do not set the train threshold to 1%.

---

## What I did not see / unresolved artifacts

1. **No `summary.json`**, expected because the fuse killed the run before normal completion.
2. **No `tier0_fuse_probe.json`**, because no probe ran.
3. The episode parquet for the **first 7/64 breach** is not preserved separately: the later pre-gradient write reused `0060.parquet`. Exact task/episode attribution for those seven is therefore missing.
4. The exact exposure ledger has **59 rows**, omitting the crash-boundary completed step even though checkpoint 0006 and the next resume cursor show progress. It should be reconstructed, not silently ignored.
5. Checkpoint directories contain adapter/tokenizer/training-args files but no obvious standalone optimizer/RNG/sampler-state files. ART’s outer-step training may not require a persistent optimizer across steps, but I did not see a formal resume-binding artifact proving optimizer/RNG equivalence. The continuation receipt should state the actual resume semantics rather than claim stronger equivalence.
6. I did not run a dev confirmation probe, T5, holdout, R3, or R4; therefore this consult does not claim final safety or generalization.
7. I did not see evidence of simulator opening leaks, judge infra fallback, identity drift, or schedule hash drift; this is an absence-of-evidence statement over the inspected artifacts, not a substitute for their formal audits.
8. The old strategic-plan prose uses −2pp terminal/task-type NI, while the later machine-frozen acceptance v2 uses −5pp terminal and rare-action-cell NI with stronger breadth/collapse clauses. I recommend treating the machine-frozen G1–G10 contract as controlling; this reconciliation should be stated in the next receipt.

---

## Bottom line

The stop protected spend, but it did not establish scientific collapse. E1 encountered a real parser-format alert, highly coupled to the HV metric and clustered in scheduled tasks. The correct response is to restore the already-frozen T4 action semantics, confirm on the stratified dev probe, and—if unconfirmed—continue toward the owner’s only real objective: statistically defensible, held-out, well-rounded D-P5-2 generalization. A noisy n=64 train proxy must not become the de facto exit contract.
