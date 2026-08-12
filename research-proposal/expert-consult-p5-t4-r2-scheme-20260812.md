# Independent Expert Consult — Full R2 Mid-Training Tripwire Scheme for Plan 030 P5-T4

**Date:** 2026-08-12  
**Scope:** P5-T4 long-horizon GRPO, R2 (long-run gain skew) only  
**Status:** independent recommendation; repo read-only; no CUDA, training, commit, or final-holdout access  

## Executive verdict

Use a **hybrid ladder**, not a mid-training scientific kill gate:

1. **Monitor** the complete frozen 300-task dev panel at the preregistered full looks.
2. **Automatically pause new training spend** only for a very strong, terminal-level degradation signal: for any terminal, its **one-sided 99% upper confidence bound is below −5pp at two consecutive full-panel looks**.
3. A trip is an **owner continuation gate**, not an automatic declaration that R2 has scientifically failed. T5/T6 remains the formal R2 detection and acceptance point.
4. Do **not** hard-stop on a dev point estimate below −1.64pp, −5pp, a noisy 25-task cell, KL, entropy, or pass@8 alone.

This design is deliberately asymmetric. It catches sustained, large skew while making an erroneous multi-week abort rare. Under the repo planning SDs and conservative family-clustering bounds, the proposed terminal tripwire’s approximate union false-positive probability is **0.0204% at one look** and at most **0.102% across the five planned looks by Bonferroni** under true terminal deltas of zero. The two-consecutive-look rule lowers the practical rate further; under independent look noise the five-look probability is approximately **8.3×10⁻⁸**, while perfect cross-look correlation leaves it near the one-look value rather than the independent value.

The board’s recycled **−1.64pp point-estimate** rule is not suitable as a dev hard stop. On the actual 100-task Finish dev marginal, with the dev panel’s maximum clustering inflation, a healthy true delta of zero has about a **32.1% single-look** probability of appearing below −1.64pp. With five looks, the independent-noise probability of at least one such crossing is about **85.6%**, and the probability of a consecutive pair is about **30.6%**. That would reproduce the old unreachable/noisy-gate failure mode rather than prevent it.

---

## 1. Evidence re-derived from the repository

### 1.1 Binding scientific and governance facts

The P5 board establishes the following relevant constraints:

- Exit/gate contracts are resettable because old P4/tier-1 proxy gates were arithmetically unreachable; intermediate proxies are not the real goal.
- GRPO steps have no scientific hard ceiling; the current approximately 500-step / 32,000-rollout figure is a data-scale price, not a scientific maximum.
- The real target is a held-out, statistically significant, well-rounded generalized agentic RL model.
- Governance red line 8 requires reachability, precision, false-positive, and power analysis for thresholds.
- R2 needs a mid-training tripwire frozen in the T4 packet, but the board explicitly places formal scientific detection at T5/T6.
- T4 must not access the final holdout.

Source: `phase6/tickets/tickets-phase6-plan030-stage-p5-20260805.md`, especially Owner decisions, Governance red line 8, D-P5-3, D-P5-4, D-P5-7, and the P5-T4 specification.

### 1.2 Dev membership and clustering

The frozen membership file is:

- `phase6/data/plan030_p5_t3b_members_v1/tasks.jsonl`

Recounting the file gives:

- train = 1,800;
- dev = 300;
- final holdout = 1,000;
- dev = exactly 25 tasks in each of the 12 task-type × terminal cells;
- dev = exactly 100 tasks per terminal;
- no family overlap among train, dev, and holdout.

The dev panel is **not family-unique internally**:

| Scope | Tasks | Families | Maximum cluster size | Maximum DEFF if within-family ICC = 1 |
|---|---:|---:|---:|---:|
| Full dev | 300 | 199 | 2 | 1.673 |
| Escalate dev marginal | 100 | 63 | 2 | 1.740 |
| FinishWithRefusal dev marginal | 100 | 84 | 2 | 1.320 |
| Finish dev marginal | 100 | 52 | 2 | 1.960 |

The DEFF figures above are exact upper bounds from the observed cluster-size distribution under the extreme assumption of within-family correlation 1: `DEFF_max = Σ m_f² / n`. They are used below only for conservative planning approximations. Actual inference must use family-clustered bootstrap, not a plug-in normal DEFF.

### 1.3 Precision evidence

The repo’s paired historical evidence reports:

- observed overall `SD_Δ ≈ 0.192`;
- planning mid-band `SD_Δ = 0.258`;
- Escalate layer planning SD = 0.158;
- pessimistic FWR mid-band planning SD = 0.319;
- Finish mid-band planning SD = 0.252.

The repo also correctly records that:

- `SD_Δ ≤ √2·SD_A` is not a valid bound here;
- seed pairing is evaluation hygiene but earns **zero prospective variance credit**;
- the planning SDs are not guaranteed unbiased estimates for the new dev surface;
- formal CIs must be family-clustered.

Sources:

- `phase6/artifacts/plan030_p5_t2_precision_evidence/precision_summary.md`
- `phase6/artifacts/plan030_p5_t2_precision_evidence/sizing_summary_v2.md`
- `phase6/artifacts/plan030_p5_t2_precision_evidence/sizing_decision_v2.json`
- `phase6/artifacts/plan030_p5_t2_precision_evidence/precision_estimates.json`

### 1.4 Historical Finish drift

The board records the short formal C0→C15 train-surface changes as approximately:

- aggregate +7.8pp;
- Escalate +20.6pp;
- FWR +12.5pp;
- Finish −1.6pp (elsewhere used as −1.64pp sensitivity).

This is useful as an effect-size sensitivity point, but it is **not a calibrated dev tripwire threshold**. It came from a different, short-run train surface and is smaller than the dev panel’s single-look uncertainty.

Sources:

- `phase6/tickets/tickets-phase6-plan030-stage-p5-20260805.md`
- `phase6/tickets/tickets-phase6-plan030-stage-p4-20260802.md`
- historical run evidence under `phase6/artifacts/sr6_c0_c15_formal_execution_evidence/`.

### 1.5 Learnability map

The merged B4 evidence has all eight non-Finish cells with at least some 2–6/8 learnable-band supply, but the amount is uneven:

- abq Esc 23;
- abq FWR 67;
- lrq Esc 2;
- lrq FWR 92;
- purchase Esc 9;
- purchase FWR 19;
- rent Esc 34;
- rent FWR 30.

This justifies stratified training and monitoring. It does **not** justify hard cell-level dev stopping: the dev cells have only 25 tasks and substantial family clustering.

Source: `phase6/artifacts/plan030_p5_t3b_learnability_probe_evidence/merged_b4/per_cell_merged.json`.

---

## 2. Decision summary: role of mid-training R2

### 2.1 Recommended role: hybrid ladder

| Ladder level | Action | Scientific meaning |
|---|---|---|
| Green | Continue; record all aggregate, terminal, cell, and relative metrics | Monitoring only; not evidence that R2 is absent |
| Amber | Diagnostic alert from cell/relative/proxy telemetry or the step-200 futility rule | Requires review, but cannot terminate T4 by itself |
| Red | Proposed terminal tripwire fires at two consecutive complete full-panel looks | Automatically pause new optimizer steps and preserve evidence/checkpoints |
| Owner gate | Owner decides terminate, resume from last safe checkpoint, or authorize a separately recorded repair segment | Governance decision; not a T5/T6 scientific verdict |
| Formal verdict | T5 one-shot final-holdout evaluation and T6 mechanical verdict | Formal R2/acceptance determination |

### 2.2 Why not an automatic scientific kill

1. **The dev panel is a development instrument, not the final claim surface.** It has 25 tasks/cell and repeated use across looks.
2. **The board itself places formal R2 detection at T5/T6.** A mid-run proxy must not silently replace that contract.
3. **Old owner-gate lessons are directly relevant.** A precise-looking proxy threshold can become an arithmetic trap if its noise and multiplicity are ignored.
4. **The owner preference is asymmetric.** A false abort destroys a multi-week run; delayed detection is tolerable because T5 still detects real failure.
5. **Long-run learning may be non-monotonic.** No scientific step ceiling exists, so a modest or temporary dev decline is not by itself proof of final failure.

### 2.3 What “hard” means in this scheme

The only R2 hard action is a **hard pause of further spend**, not an automatic final kill. When it fires:

- finish the currently atomic optimizer/checkpoint write only;
- write and hash the complete look artifact;
- preserve the triggering checkpoint and the immediately preceding safe checkpoint;
- stop launching new optimizer steps;
- open an owner continuation gate;
- do not alter thresholds, membership, seeds, judge configuration, or the triggering report.

This preserves the owner’s ability to stop a clearly bad run without pretending that a dev proxy has issued the final scientific verdict.

---

## 3. Measurement surface

## 3.1 Panels

### A. Full R2 dev panel — the only inferential mid-training panel

- Membership: all 300 rows with `split == "dev"` in `phase6/data/plan030_p5_t3b_members_v1/tasks.jsonl`.
- Composition: 25 tasks/cell, 100 tasks/terminal, 12 cells total.
- Family handling: cluster by `family_id`; no task-level IID CI.
- Gradient status: dev tasks remain `may_enter_gradient=false` in execution, regardless of source-row metadata.
- Final holdout: never read, enumerate, sample, hash-inspect for content, or evaluate in T4.

### B. Sentinel panel — **none for inferential R2 decisions**

Do not create a second small dev sentinel that can pause or stop training. A 5-task/cell or similar subset would be substantially noisier, would add repeated-look multiplicity, and would invite a cheap proxy to become an accidental gate.

At the 50-step checkpoint cadence, use only training-native operational telemetry—reward distribution, entropy, KL, gradient/exposure statistics, anchor incidence, judge/simulator health—for observability. These are not an R2 statistical panel and cannot trigger an R2 stop alone.

This is intentionally fewer mechanisms: one frozen full panel, one inferential method, one red tripwire.

## 3.2 Evaluation arms and seeds

At step 0, evaluate the frozen ckpt720 baseline on all 300 dev tasks with K=8 under the exact T5-compatible judge/simulator/reward contract. At every scheduled full look, evaluate the candidate checkpoint on the same tasks with K=8.

Use:

- identical task ordering;
- identical preregistered per-task episode seed IDs in baseline and candidate arms;
- identical sampling, simulator, judge, adjudicator, tool, and runtime parameters;
- task-level paired differences: `Δ_i(c) = p_i(candidate c) − p_i(ckpt720)`.

Pairing is hygiene, not a power credit. The threshold calculations below use the repo’s independent-sample planning SDs and conservative clustering bounds. If trajectories diverge immediately, the scheme remains valid.

The same frozen seed block may be reused across checkpoint looks to improve longitudinal comparability. Because this induces cross-look correlation, multi-look calculations must report both independent-look approximations and conservative dependence bounds; they must not claim independent looks as fact.

## 3.3 Metrics at every full look

For each checkpoint `c`, report:

1. **Balanced aggregate absolute delta**
   - `Δ_agg(c) = mean_i Δ_i(c)` across the 300 equally cell-balanced dev tasks.
2. **Terminal absolute deltas**
   - `Δ_Esc(c)`, `Δ_FWR(c)`, `Δ_Finish(c)`, each over n=100.
3. **Cell absolute deltas**
   - all 12 task-type × terminal `Δ_cell(c)`, each over n=25.
4. **Baseline and candidate rates**
   - `p_A`, `p_B` for every aggregate, terminal, and cell scope.
5. **Relative decline, descriptive only**
   - `RD = (p_A − p_B) / p_A` when `p_A > 0`;
   - undefined, not zero, when `p_A = 0`.
6. **Uncertainty**
   - family-clustered percentile bootstrap CIs from the same task-level delta vector;
   - one-sided upper bounds for the R2 tripwire;
   - two-sided descriptive 95% intervals for ordinary reporting.
7. **Operational context**
   - cumulative optimizer steps and rollouts;
   - LR and KL coefficient in force;
   - observed KL telemetry;
   - entropy and dev pass@8 distributions;
   - per-terminal/cell exposure counts;
   - anchor exposure;
   - R3/R4 audit status;
   - judge/simulator infra failures.

Do not partial-pool cells for a hard decision. Do not substitute marginal or aggregate movement for cell reporting.

## 3.4 Cadence and look plan

Initial packet look plan:

- step 0: baseline ckpt720 dev evaluation;
- checkpoints: every 50 steps;
- complete dev looks: steps 100, 200, 300, 400, and 500;
- if the planned run ends between scheduled looks, evaluate the terminal checkpoint once;
- if training is authorized beyond step 500, continue every 100 steps, but the extension packet must state the exact additional look count and update cumulative false-positive accounting without changing the threshold formula.

This does not impose a scientific step ceiling. It prevents an unbounded number of silently added statistical looks.

## 3.5 Consecutive-look semantics

A “consecutive” pair means two adjacent, preregistered, successfully completed full-panel looks in the schedule.

- Missing, partial, judge-degraded, configuration-mismatched, or membership-mismatched looks do not count as passes or failures.
- A rerun of a failed/incomplete look replaces that look only if the original was scientifically invalid and remains preserved.
- A valid unfavorable look cannot be discarded and rerun to erase it.
- A look after an LR/KL/data/sampler semantic change begins a new explicitly named segment; it does not silently break or reset the history. Whether the owner permits a new segment is a governance decision.

---

## 4. Complete hard-pause threshold table

## 4.1 Frozen tripwire rule

For terminal `T` at full look `j`, compute the one-sided 99% family-clustered bootstrap upper confidence bound `U^99_{T,j}` for the mean task-level delta versus ckpt720.

**Tripwire event at a look:**

`U^99_{T,j} < −0.05`.

**Hard pause:**

The same terminal satisfies the event at **two consecutive complete full-panel looks**.

A cross-terminal alternation does not count; for example, FWR at step 100 and Finish at step 200 is not a consecutive pair for one terminal.

### Normal-approximation derivation used for reachability analysis

For planning only:

- `SE_T = SD_Δ,T × sqrt(DEFF_T / 100)`;
- approximate point-estimate crossing needed for `U^99 < −5pp`:
  `Δ_hat_T < −0.05 − 2.326 × SE_T`;
- under true delta `δ`, single-look trip probability:
  `P_trip(δ) ≈ Φ((−0.05 − 2.326×SE_T − δ) / SE_T)`.

The actual implementation must compare the family-bootstrap upper bound, not reconstruct a normal cutoff.

## 4.2 Threshold and reachability table

Conservative planning uses the exact maximum family-cluster DEFF from the frozen dev membership and the repo layer planning SDs.

| Terminal hard-pause component | Scientific intent | SD_Δ | Conservative DEFF | Approx SE | Approx point estimate required for one-look event | Single-look FP if true Δ=0 | Power at true −10pp | Power at true −15pp | Power at true −20pp | Reachability judgment |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Escalate: `U99 < −5pp` | Detect severe loss of escalation capability, not mild noise | 0.158 | 1.740 | 2.08pp | < −9.85pp | 0.000115% | 52.9% | 99.3% | ~100% | Reachable for meaningful severe collapse; extremely unlikely to false-kill a healthy run |
| FWR: `U99 < −5pp` | Detect severe refusal-action skew/collapse | 0.319 | 1.320 | 3.67pp | < −13.52pp | 0.0112% | 16.8% | 65.6% | 96.1% | Intentionally insensitive to mild drift; reachable for ≥15–20pp sustained collapse |
| Finish: `U99 < −5pp` | Protect ordinary Finish behavior and the T5 Finish NI premise | 0.252 | 1.960 | 3.53pp | < −13.21pp | 0.00908% | 18.2% | 69.4% | 97.3% | Does not react to historical −1.64pp noise; reachable for substantial sustained collapse |

### Single-look familywise false-positive approximation

Using a union bound across the three terminals:

- `0.00000115 + 0.00011202 + 0.00009083 ≈ 0.000204`;
- approximately **0.0204% per look** under true delta zero for all three terminals.

Across five planned looks, a dependence-agnostic Bonferroni upper bound is:

- `5 × 0.0204% ≈ 0.102%`.

The two-consecutive-look rule can only reduce this bound. Its exact reduction depends on cross-look correlation:

- if look errors were independent, approximate union probability of at least one consecutive pair across five looks is **8.3×10⁻⁸**;
- if errors were perfectly correlated, repeating the same bad noise realization gives a probability near the one-look union, approximately **0.0204%**;
- actual repeated-panel behavior lies between neither simple model as a guaranteed theorem, so the packet must report the conservative ≤0.102% bound and label the independent calculation as an approximation.

### Multi-look power of the consecutive rule

For five independent-look approximations, probability of at least one adjacent pair of events is:

| True sustained terminal degradation | Escalate | FWR | Finish |
|---|---:|---:|---:|
| −10pp | 63.9% | 9.8% | 11.3% |
| −15pp | ~100.0% | 81.1% | 85.3% |
| −20pp | ~100.0% | 99.8% | 99.9% |

Under perfect look correlation, power is approximately the corresponding single-look power in the main table. These two cases expose the honest range: the rule is designed to catch **large, sustained** skew, not a 1–5pp fluctuation.

## 4.3 Meaningful degradation definition

For the mid-training hard pause, “meaningful” means a **sustained terminal-level absolute degradation of at least 15pp**, with 20pp treated as catastrophic.

This is not a new final acceptance margin. It is the effect scale at which the 300-task dev panel can reliably justify interrupting a multi-week run while maintaining a very low false-pause rate. Smaller degradation remains scientifically important but is handled by:

- amber monitoring;
- checkpoint selection;
- the step-200 futility owner gate;
- final T5/T6 acceptance.

The −5pp inside the upper-bound rule is the already established terminal non-inferiority boundary. Requiring the **99% upper bound** to be below it converts that boundary into a severe-evidence tripwire; it does not treat a noisy point estimate below −5pp as proof.

---

## 5. What must not be a hard stop

## 5.1 Finish point estimate below −1.64pp

Do not hard-stop on `Δ_hat_Finish < −1.64pp`, even for two consecutive looks.

Using Finish SD 0.252, n=100, and the dev Finish maximum DEFF 1.96:

- SE ≈ 3.53pp;
- under true `Δ=0`, single-look probability of a point estimate below −1.64pp ≈ **32.1%**;
- with five independent looks, probability of at least one crossing ≈ **85.6%**;
- probability of at least one consecutive pair ≈ **30.6%**;
- under perfect cross-look correlation, the consecutive probability remains approximately **32.1%**.

The board’s −1.64pp sensitivity is valuable for final-holdout sizing and for describing historical drift. It is underpowered and unsafe as a dev kill threshold.

At the 25-task cell level it is worse: under plausible cell SD/DEFF, a healthy cell has roughly a 39–41% single-look chance of appearing below −1.64pp.

## 5.2 Terminal point estimate below −5pp

Do not hard-stop on a terminal point estimate below −5pp.

Under true delta zero and the conservative dev clustering bounds, single-look probabilities are approximately:

- Escalate: 0.82%;
- FWR: 8.62%;
- Finish: 7.82%.

Repeated looks and three terminals make this unsuitable for a costly automatic abort. The proposed rule instead requires a one-sided 99% upper bound below −5pp and two consecutive looks.

## 5.3 Cell point estimate below −5pp or −10pp

Do not hard-stop on any one of 12 cells at n=25.

Using mid-band SD 0.258 and even DEFF=1.25:

- cell SE ≈ 5.77pp;
- healthy-cell probability of `Δ_hat < −5pp` ≈ 19.3%;
- healthy-cell probability of `Δ_hat < −10pp` ≈ 4.15%.

Using pessimistic FWR SD 0.319 gives still larger error. Taking the minimum across 12 cells and five looks would manufacture false alarms. Cell metrics are essential diagnostics and checkpoint context, not automatic mid-train kills.

## 5.4 Relative decline >20% on dev

Do not copy final G6/G7 into a repeated dev hard stop.

Reasons:

- relative decline depends strongly on the baseline denominator;
- low-rate cells have discrete and unstable relative changes;
- n=25/cell is not the final n=50–100/cell surface;
- 12 cells × repeated looks creates multiplicity;
- G6’s final meaning includes a formal CI on a one-shot held-out panel.

Report the exact G6-style descriptive condition—relative decline >20% and a two-sided CI excluding zero—but treat it as amber diagnostic evidence only.

## 5.5 Aggregate decline or “no aggregate gain” as R2

Aggregate gain can hide skew. Aggregate non-gain is a futility question, not R2. Neither should be the R2 hard stop.

## 5.6 KL above 0.0022

The historical `|KL_ref| ≤ 0.0022` observation came from a 15-step short run. It is evidence that the short policy moved little; it is not a calibrated long-horizon safety ceiling. A KL hard threshold would require its own reachability, false-positive, and power study against actual P5 runs.

Use KL as preventive control and change-point telemetry, not proof of generalized quality or failure.

## 5.7 Entropy, pass@8, reward, anchor incidence, or training loss alone

These are intermediate proxies. They can detect execution pathologies and guide diagnosis, but none is the real held-out well-rounded goal. They must not recreate P4-style proxy contracts.

---

## 6. Amber diagnostics

Amber conditions do not pause training automatically. They must be written to the look report and reviewed at the next scheduled owner/checkpoint gate.

Recommended amber reports:

1. any cell has G6-style descriptive collapse evidence on dev;
2. any terminal point estimate is below −5pp without satisfying the red U99 rule;
3. any cell point estimate is below −10pp for two consecutive looks;
4. the identity of the worst cell changes while aggregate rises, indicating possible moving skew;
5. KL, entropy, exposure, or anchor telemetry shows a change point coincident with terminal movement;
6. R3/R4 audit degradation that is not already an absolute stop;
7. judge/simulator infra makes a full look invalid.

These conditions deliberately have no automatic cumulative logic beyond reporting. If the owner wants any one promoted to a pause rule, it needs a separate false-positive and power table before launch.

---

## 7. Interaction with futility@200

Futility and R2 answer different questions:

- **R2 tripwire:** “Has a terminal become severely worse?”
- **Futility@200:** “Is there credible evidence that the run is not producing generalized gain yet?”

Do not let one count as the other.

### Recommended step-200 futility rule

At step 200 only, issue `FUTILITY_OWNER_GATE` when both hold:

1. the one-sided 95% upper confidence bound for balanced aggregate dev delta is `≤ 0`; and
2. both rare-action terminal point estimates, Escalate and FWR, are `≤ 0`.

This is an owner continuation gate, not an automatic stop.

Planning check using overall SD 0.192, n=300, and full-dev maximum DEFF 1.673:

- aggregate SE ≈ 1.43pp;
- `U95 ≤ 0` requires an approximate aggregate point estimate below −2.36pp;
- under true aggregate delta 0, the first condition has 5% probability; the joint rule is no larger and normally smaller;
- under a healthy true +3pp aggregate gain, the first-condition false-futility probability is approximately 0.009%;
- under a true −5pp aggregate degradation, its detection probability is approximately 96.7%.

Why owner-gated rather than automatic: a truly null run has only 5% probability of being declared futile by this low-false-positive rule at one look. Detecting “exactly no gain” with high power would require a much noisier stop rule and would conflict with the preference against false aborts. Sunk-cost tolerance, not statistics alone, determines whether to continue a late-learning hypothesis.

Futility@200 must not:

- reset the R2 consecutive-look history;
- substitute for the terminal tripwire;
- use final holdout;
- become a hard 200-step scientific ceiling;
- authorize a threshold change after seeing step-200 data.

---

## 8. Interaction with checkpoint selection

The tripwire defines catastrophic inadmissibility, not the winner.

### Recommended deterministic selector

Candidate checkpoints are complete full-look checkpoints at step ≥200 plus the terminal checkpoint, provided:

- no unresolved R2 hard pause;
- R3/R4 and judge/simulator integrity are clean;
- no governance absolute stop applies.

For each candidate `c`, define acceptance-aligned terminal slack from point estimates:

- `s_Esc(c) = Δ_Esc(c)`;
- `s_FWR(c) = Δ_FWR(c)`;
- `s_Finish(c) = Δ_Finish(c) + 5pp`.

Then define:

- `balanced_slack(c) = min(s_Esc, s_FWR, s_Finish)`.

Select lexicographically by:

1. maximum `balanced_slack`;
2. then maximum balanced aggregate dev delta;
3. then the earlier checkpoint;
4. then lower cumulative absolute KL as the final deterministic tie-break.

Rationale:

- Escalate and FWR are expected to contribute positive breadth;
- Finish is expected near zero and has a −5pp final NI boundary;
- maximin slack directly penalizes specialization collapse;
- point estimates are used for ranking, not as pass/fail gates, avoiding an unreachable dev-CI acceptance contract;
- earlier-checkpoint tie-breaking reduces unnecessary policy drift and repeated dev overfitting.

The selector score is not a scientific claim. It must not be reported as “provisional P5 PASS.” Cell metrics remain mandatory context but are too noisy at n=25 to enter a hard selector constraint.

If the hard tripwire fires at checkpoint `c`, `c` is ineligible unless an owner-approved, separately recorded repair segment later produces a clean candidate. The last pre-trigger checkpoint is preserved but does not automatically win; it remains subject to the frozen selector.

---

## 9. Interaction with KL, Finish anchors, stratified batches, and resampling

These are **preventive controls**, not acceptance evidence.

1. **Finish anchors and stratified batches**
   - They protect the `δ_Finish ≈ 0` premise used in final holdout sizing.
   - Their presence does not prove Finish preservation.
   - Missing required exposure is an execution-contract failure, not an R2 statistical result.
2. **KL coefficient and LR schedule**
   - Freeze them in the packet.
   - Record every scheduled change and the exact step where it applies.
   - Do not create a universal KL kill threshold from the historical 0.0022 observation.
3. **DAPO-style resampling / concentration controls**
   - Use the frozen B4 band map to prevent learnable rare-action cells from disappearing from gradient supply.
   - Exposure compliance is mechanical; it cannot stand in for dev gain.
4. **When R2 trips**
   - no silent LR/KL/anchor adjustment inside the active segment;
   - any repair is an additive, owner-authorized segment with preserved pre-change evidence;
   - resume from a hash-bound checkpoint and optimizer state according to the packet’s resume contract.

This prevents double-counting: controls reduce R2 risk, the dev tripwire detects severe realized skew, and T5/T6 determines final scientific success.

---

## 10. Interaction with T5/T6 acceptance

1. **No tripwire fire does not mean R2 PASS.** It means only that the dev panel did not show severe sustained terminal degradation at the frozen sensitivity.
2. **A tripwire fire is not automatically P5_NOT_PROVEN_FINAL.** It pauses T4 and creates an owner decision point.
3. **T5 remains one-shot and final-holdout only.** T4 must not inspect it.
4. **T6 G1–G10 remain unchanged.** The mid-training scheme does not add G11 or amend the frozen verdict contract.
5. **Do not transfer dev CIs into T5.** Dev has 25/cell and repeated looks; holdout has different quotas and family uniqueness.
6. **Do not combine probabilities as independent evidence.** G6/G7 overlap, repeated dev looks overlap, and the same model/checkpoint creates correlated terminal outcomes.
7. **Near miss remains NOT_PROVEN_FINAL under the board contract.** No holdout recut or post-hoc tripwire reinterpretation.

---

## 11. Owner decision checklist — only where science underdetermines policy

The following decisions are governance/economic choices rather than inferential facts:

- [ ] If the red tripwire pauses T4, may the owner authorize an in-board repair segment, or must any repair move to a new board?
- [ ] Maximum number of owner-authorized repair/resume segments before T4 closes. Recommendation: at most one, to prevent iterative dev overfitting.
- [ ] If `FUTILITY_OWNER_GATE` fires at step 200 without an R2 red trip, is the sunk-cost preference to stop, continue to step 300, or require an explicit written late-learning hypothesis? Recommendation: require explicit continuation rationale and do not auto-stop.
- [ ] If training extends beyond the initial five full looks, approve the exact added look count and cumulative false-positive update. Do not alter the threshold formula.
- [ ] Confirm that a hard pause means “no new optimizer steps” while preserving permission for bounded diagnosis on already produced artifacts; it does not automatically authorize new CUDA evaluation, new seeds, or final holdout.

No owner choice is needed for the statistical thresholds in this report; they are the independent recommendation.

---

## 12. Red lines

1. **No final-holdout access during T4.**
2. **No threshold, look, seed, membership, metric, or consecutive-rule change after step-100 results are visible.**
3. **No point-estimate hard stop at −1.64pp, −5pp, or a 20% relative decline.**
4. **No hard cell-level R2 stop on n=25 dev cells.**
5. **No sentinel subset with stopping or checkpoint-selection authority.**
6. **No IID task bootstrap; cluster by frozen `family_id`.**
7. **No prospective variance credit for seed pairing.**
8. **No silent judge/adjudicator fallback. Invalid looks are invalid, not zero or pass.**
9. **No use of KL, entropy, pass@8, reward, or anchor incidence as a positive scientific gate.**
10. **No treatment of “tripwire did not fire” as R2 clearance or P5 acceptance.**
11. **No silent reset of consecutive-look history after an unfavorable valid look.**
12. **No silent LR/KL/sampler/anchor retuning inside the same segment after a red trip.**
13. **No deletion or overwrite of triggering checkpoints, reports, or failed looks.**
14. **No unplanned extra statistical looks.** Extensions update cumulative error accounting before execution.
15. **No automatic Phase 7/P6 continuation from a mid-training dev result.**

---

## 13. Minimal packet-ready contract

The enforceable R2 mechanism can be frozen in the T4 packet in the following compact form:

```text
R2_PANEL = all 300 frozen dev tasks, 25 per task_type×terminal cell
R2_BASELINE = ckpt720, K=8, frozen task×episode seed list
R2_LOOKS_INITIAL = [100, 200, 300, 400, 500]
R2_INFERENCE = task-level paired delta; family_id-clustered bootstrap
R2_RED_EVENT(T,j) = one-sided 99% upper CI for terminal T delta < -0.05
R2_HARD_PAUSE = same terminal has R2_RED_EVENT at two adjacent complete looks
R2_RED_ACTION = persist evidence; preserve current+previous checkpoint; no new optimizer steps; owner continuation gate
R2_SENTINEL = none with inferential or stopping authority
R2_CELL_METRICS = mandatory descriptive; never automatic hard stop
FUTILITY_200 = aggregate one-sided 95% upper CI <= 0 AND Esc/FWR point deltas <= 0; owner gate only
T5_AUTHORITY = unchanged; only T5/T6 can issue formal P5 verdict
```

This is intentionally a small mechanism set: one panel, one red rule, one step-200 owner gate, and one deterministic selector. It is strong enough to stop a clearly collapsing run, weak enough not to manufacture a failure from dev noise, and faithful to the board’s lesson that proxy gates must remain reachable and subordinate to the real held-out goal.
