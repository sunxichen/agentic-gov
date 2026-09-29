# Independent Expert Consult — P5-T4 E4/E5 96-task steering looks

**Consultant:** Sol (`droidproxy/gpt-5.6-sol`, high reasoning)  
**Date:** 2026-08-17  
**Scope:** repository evidence and CPU-only analysis. No CUDA, launch, provider call, training, holdout access, commit, push, threshold/seed/selector mutation, or `r3_r4_jra_clean=true` write.

## Executive verdict

**Verdict: endorse a hybrid protocol amendment — run E4/400 and E5/500 as fresh two-arm, frozen 96-task × K8 stratified steering looks, not as formal full-300 R2/selector looks. Use the already deterministic, family-unique R3/R4 96-task panel as the task panel, rerun all K=8 scheduled rollouts for those tasks in both arms, and slice the existing 100/200/300 raw ledgers to exactly that same panel.**

This is worth doing under the owner's stated real-goal framing because it cuts the main look from **4,800 to 1,536 live episodes** (768 per arm), a measured design reduction of **68%** per look, while retaining all 12 task-type × terminal cells, 32 tasks per terminal, K8 task estimates, fresh same-window controls, and a coherent five-look steering trajectory. Across 400 and 500, the reduction is **6,528 episodes** relative to two full looks (9,600 → 3,072). DeepSeek and GPU savings should be described as approximately proportional episode-level savings, not exact call/RMB savings.

The price is substantial uncertainty and reduced collapse localization. On the endorsed frozen family-unique 96 panel, the step-300 aggregate point estimate almost exactly reproduces the full panel (**+27.995pp vs +27.917pp**), but empirical two-sided 99% bootstrap width widens from **12.5pp to 19.4pp**. Per-terminal widths are **14.5–25.0pp** at 96, versus **11.7–16.7pp** at 300. Each cell has only eight tasks, so cell-level results are descriptive tripwires, not reliable estimates or proof of non-collapse. A true **3pp change is generally not confidently detectable at 96**: empirical 200→300 change intervals on the same panel are wider than 3pp for the aggregate and every terminal.

Accordingly:

- **Yes** for steering, broad terminal balance, gross collapse detection, safety signal, and R3/R4 trajectory supply.
- **No** for silently preserving the frozen meanings of `full_frozen_dev_300`, adjacent complete full-panel R2, `PASS_VERIFY`, or the current selector.
- **No** for claiming that absence of a 96-panel regression proves whole-dev non-collapse or generalization.
- If the owner still wants 400/500 to carry their original formal R2/selector semantics, **run the full 300**. A 96 look is a declared protocol amendment, not a cheaper implementation of the same estimand.

My prior baseline-arm consult remains binding: **both arms must be generated fresh at each 96 look. No historical baseline reuse.**

---

## 1. Evidence and analysis method

### 1.1 Primary repository sources

I used:

- `research-proposal/expert-brief-p5-t4-e4e5-look-96task-20260817.md`;
- binding baseline consult: `research-proposal/expert-consult-p5-t4-look-baseline-arm-cost-20260817.md`;
- frozen contract: `phase6/plan030_p5_t4_contract.py`;
- aggregation/pairing: `phase6/plan030_p5_t4_look_freeze.py`, `phase6/plan030_p5_t4_phase_look.py`;
- bootstrap/monitor: `phase6/plan030_p5_t4_monitor.py`;
- deterministic 96 panel and R3/R4 rules: `phase6/plan030_p5_t4_r3r4_packet.py`;
- step-300 raw episodes:
  - `phase6/artifacts/plan030_p5_t4_look_step300_live/raw_episodes/arm_ckpt720_episodes.jsonl`, SHA-256 `81966f70f8c59602919ae358cbaa50bbfe8dd6ec41da9b11810d8ce0b1d8f536`;
  - `phase6/artifacts/plan030_p5_t4_look_step300_live/raw_episodes/arm_0300_episodes.jsonl`, SHA-256 `f9584fa0cf20f3d5191d54f7adb1039eb22f26f1ce1bfe3c48f1aefaa7296d69`;
- prior raw ledgers at steps 100 and 200;
- R3/R4 collect precedent: `phase6/handoff/p5_t4_w11_r3r4_collect_report.md` and its worker brief.

All six 100/200/300 raw arm ledgers have exactly 2,400 rows. I re-aggregated strict success as `success_count/8`, paired candidate-minus-fresh-baseline by task, and then sliced by frozen task identity.

### 1.2 The panel I endorse

The brief suggests deterministic membership order as an example. I tested that literal rule, but **do not endorse it**. “First eight dev members per cell” selects only **70 unique families**, is strongly order/difficulty-skewed (**84 L1, 12 L2**), and at step 300 overstates aggregate delta (**+32.813pp**) and Escalate (**+16.797pp**) relative to full-panel **+27.917pp / +6.125pp**. Membership order is an input-construction artifact, not a randomized rank.

Instead I endorse the **already prospectively deterministic R3/R4 panel** from `build_panel(seed_root=20260609)`:

1. 12 cells, exactly 8 tasks per cell;
2. rank identity-only candidates within each cell by `sha256(P5T4_R3R4_PANEL_RANK, cell, task_id, seed_root)`;
3. greedily accept tasks while enforcing family uniqueness globally;
4. exactly 96 tasks and **96 distinct families**;
5. no outcome is read during selection.

For audit, the SHA-256 of the newline-terminated sorted task-ID list I derived is:

`d05071cc79325c3b571c370833be62d21d07c0bb7545d36ef4b3580676d7a220`

That digest is useful as a cross-check, but the authoritative freeze should include the full ordered manifest and its file SHA/self-hash, not rely only on this consult's derived digest.

### 1.3 Bootstrap method and interval reporting

I matched the monitor's primary inference structure: task-level paired deltas, with families sampled as clusters and all tasks in a sampled family retained. For stable side-by-side interval-width estimates I used **50,000 deterministic cluster-bootstrap draws**. I report:

- point estimate;
- one-sided `U99` (99th percentile), because that is the R2-facing statistic;
- equal-tailed two-sided 99% interval and width, because “CI width” is otherwise ambiguous.

The committed analysis uses 2,000 draws and a shared sequential RNG, so its exact `U99` values differ slightly from an independently seeded 50,000-draw reproduction. The full-panel reproduced numbers remain consistent with the committed step-300 analysis (`aggregate U99 +33.4pp`, terminal U99s approximately +11.9/+70.6/+21.4pp). This consult's comparisons should be read as empirical uncertainty comparisons, not a replacement analysis artifact.

---

## 2. Empirical 96 versus full-300 power picture at step 300

### 2.1 Aggregate and terminal paired delta

| Metric | Full 300 point Δ | Frozen 96 point Δ | Full U99 | 96 U99 | Full 99% CI | 96 99% CI | Width, 300 → 96 | Width multiplier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Aggregate | **+27.917pp** | **+27.995pp** | +33.75pp | +36.98pp | [+21.85, +34.40]pp | [+18.62, +38.02]pp | **12.54 → 19.40pp** | 1.55× |
| Escalate | +6.125pp | +4.297pp | +11.76pp | +11.33pp | [+0.68, +12.38]pp | [−2.34, +12.11]pp | **11.70 → 14.45pp** | 1.24× |
| FinishWithRefusal | +64.000pp | +67.188pp | +70.30pp | +78.13pp | [+56.81, +70.96]pp | [+54.30, +79.30]pp | **14.16 → 25.00pp** | 1.77× |
| Finish | +13.625pp | +12.500pp | +21.72pp | +24.61pp | [+6.00, +22.68]pp | [+1.95, +25.78]pp | **16.68 → 23.83pp** | 1.43× |

Notes:

- The 96-panel aggregate is unusually representative at this observed checkpoint: it differs from the full-panel estimate by only **+0.078pp**.
- That agreement is reassuring but is one realized checkpoint, not a guarantee of future representativeness.
- Escalate is the balancing bottleneck on both panels. On 96, its two-sided 99% interval crosses zero even though the point estimate is positive.
- FWR remains unmistakably strong, but its interval widens the most because only 32 terminal tasks remain.

### 2.2 Balanced slack

Frozen selector definition:

`balanced_slack = min(ΔEsc, ΔFWR, ΔFinish + 5pp)`.

At step 300:

| Panel | ΔEsc | ΔFWR | ΔFinish | Finish slack | Balanced slack |
|---|---:|---:|---:|---:|---:|
| Full 300 | +6.125pp | +64.000pp | +13.625pp | +18.625pp | **+6.125pp** |
| Frozen 96 | +4.297pp | +67.188pp | +12.500pp | +17.500pp | **+4.297pp** |

The 96 panel therefore changes the selector score by **−1.828pp** at step 300 despite near-perfect aggregate agreement. This is exactly why a 96 result must not be silently mixed into the existing full-300 selector ranking. Balanced slack is a minimum of noisy terminal estimates and is particularly sensitive to a 32-task terminal slice.

### 2.3 Prior-look trajectory on the same frozen 96

Slicing the existing raw ledgers is CPU-only and requires no new rollouts:

| Look | Panel | Aggregate Δ | Esc Δ | FWR Δ | Finish Δ | Balanced slack |
|---|---|---:|---:|---:|---:|---:|
| 100 | Full 300 | +17.833pp | +6.250pp | +44.250pp | +3.000pp | +6.250pp |
| 100 | Frozen 96 | +18.750pp | +5.078pp | +50.391pp | +0.781pp | +5.078pp |
| 200 | Full 300 | +24.208pp | +4.750pp | +56.750pp | +11.125pp | +4.750pp |
| 200 | Frozen 96 | +25.781pp | +1.172pp | +66.797pp | +9.375pp | +1.172pp |
| 300 | Full 300 | +27.917pp | +6.125pp | +64.000pp | +13.625pp | +6.125pp |
| 300 | Frozen 96 | +27.995pp | +4.297pp | +67.188pp | +12.500pp | +4.297pp |

This sliced trajectory preserves the broad story — aggregate growth, very strong FWR, positive Finish, weaker/noisier Escalate — but it also shows why panel-consistent slicing is mandatory. Comparing full-300 at 300 directly to 96 at 400 would confound checkpoint movement with panel basis.

### 2.4 Can a 3pp regression be detected at 96?

**Not reliably.** The most relevant empirical check is not the large step-300 candidate-vs-baseline effect; it is the observed same-task change in candidate-minus-baseline delta from step 200 to 300. On the frozen 96 panel:

| Change metric, 300 minus 200 | Point change | 95% cluster-bootstrap CI | 99% CI |
|---|---:|---:|---:|
| Aggregate | +2.214pp | [−1.823, +6.250]pp | [−3.125, +7.422]pp |
| Escalate | +3.125pp | [−1.953, +8.203]pp | [−3.516, +9.766]pp |
| FWR | +0.391pp | [−8.203, +8.203]pp | [−10.938, +10.156]pp |
| Finish | +3.125pp | [−3.516, +10.547]pp | [−5.469, +13.281]pp |

Thus a 3pp movement is smaller than or comparable to the uncertainty even for the aggregate, and far smaller than terminal uncertainty. A rough normal-power translation from these empirical widths gives only about **43% one-sided 95% power for a 3pp aggregate change**, and approximately **18–31%** for a 3pp terminal change. Those are descriptive calculations, not preregistered power guarantees.

The right interpretation is:

- 96 is useful for **large directional changes** and gross regression/collapse;
- 96 is poor for proving that 400 improved over 300 by a few points;
- 96 cannot support a confident “no ≥3pp regression” claim without a wider equivalence/non-inferiority design and likely a larger panel;
- the one-sided R2 `U99 < −5pp` red event is especially conservative. A 96 look can still flag catastrophic negative terminal shifts, but modest regressions will often remain non-red because U99 is wide.

---

## 3. Exact minimum defensible 96-panel design

If the owner adopts 96 for 400/500, I recommend all of the following as one indivisible package.

### 3.1 Freeze the task panel before E4 outcomes

1. **Use the existing R3/R4 family-unique panel task identities**, generated by `phase6.plan030_p5_t4_r3r4_packet.build_panel(seed_root=20260609)` from the frozen dev skeleton.
2. Exactly **8 tasks per each of the 12 cells**; exactly **32 tasks per terminal**; exactly 96 tasks.
3. Preserve global family uniqueness (96 tasks, 96 families). Do not replace this with “first eight in membership order.”
4. Write a dedicated immutable panel manifest before any 400 rollout containing at least:
   - protocol/version ID;
   - membership tasks path + SHA `8fbc21c1…`;
   - dev skeleton and episode-schedule SHAs;
   - seed root `20260609`;
   - rank domain and exact ranking/greedy family-uniqueness rule;
   - ordered task IDs, family IDs, cells, task types, terminal actions, difficulty/skeleton/lexical identities;
   - per-cell and per-terminal counts;
   - manifest self-hash and file SHA.
5. Pin the manifest in the E4/E5 look receipts and lineage. Never alter membership after seeing 400 or 500 outcomes, invalids, costs, or trajectories.

### 3.2 Keep K=8 and both arms fresh

1. For every selected task, run **all eight frozen episode-schedule rows**, not only the R3 pair-selected rollout.
2. Fresh `ckpt720`: 96 × 8 = **768** valid episodes.
3. Fresh candidate: 96 × 8 = **768** valid episodes.
4. Same frozen `(task_id, rollout_index)` seed in both arms; same look window/runtime/judge pins; same fail-closed K8 rule.
5. Any task with fewer than eight valid episodes in either arm is incomplete; refill/quarantine under the existing rules. Never reduce K or denominator.
6. Persist full trajectories for both arms at 400, because R3/R4 needs them.
7. Baseline reuse remains prohibited under my prior consult.

### 3.3 Re-slice 100/200/300 to the exact same panel

For each prior look:

1. verify the two source raw-ledger hashes and 2,400-row completeness;
2. filter by the frozen 96 task IDs only;
3. require exactly 768 rows per arm, exactly eight valid rows per task, identical task/episode sets across arms;
4. aggregate and pair using the existing K8 functions;
5. emit separate, clearly named **derived 96 steering artifacts**; do not overwrite the original full-300 look files or analyses;
6. record source paths/SHAs, panel manifest SHA, transformation code/module SHA, output SHA, and zero outcome-based exclusions.

Cost/effort is low: CPU-only filtering, aggregation, bootstrap, validation, and provenance. Given the raw ledgers are present, this is the only defensible comparability option. “Directional-only without prior slicing” is avoidable and inferior.

### 3.4 Use a separate smaller-panel consume path

The current code requires full 300 tasks in `pair_arms_to_look` / `analyze_ready` and the monitor's full-panel validation. Do not make `require_full_panel=False` silently stand for the frozen contract. Add or invoke an explicitly named **stratified-96 steering path** that verifies:

- panel manifest identity and hash;
- exactly 96 tasks;
- exactly 12 expected cells × 8;
- exactly 3 terminals × 32;
- family uniqueness;
- K=8 in each arm/task;
- fresh-window arm provenance;
- exact task-set equality across arms and looks;
- clear record label such as `STRATIFIED_96_STEERING_CHECK`, not `complete_full_panel_look`.

The existing full-panel artifacts and verifier remain unchanged.

### 3.5 Report two trajectories, not one mixed trajectory

The narrative should show:

1. **Original full-300 series:** 100/200/300 only, unchanged.
2. **Frozen stratified-96 series:** sliced 100/200/300 + fresh 400/500.

Never draw a single line joining full-300 300 to 96-panel 400 without making the panel break explicit. For 400/500 report aggregate, terminal, all 12 cell point estimates, safety any-of-8 gates, family-clustered intervals, and the broad uncertainty caveat.

---

## 4. R2, selector, safety, and research-narrative implications

### 4.1 R2

The frozen R2 contract says `panel="full_frozen_dev_300"` and hard pause uses the same terminal red at two adjacent **complete full-panel** looks. A 96 panel does not satisfy that statement.

Under the owner's resettable-proxy framing, the owner may amend this prospectively. The clean options are:

- label 400/500 R2-like results **96-panel advisory tripwires**, without extending the original full-panel adjacency chain; or
- create a separately declared 96-panel advisory adjacency chain on sliced 100/200/300 plus 400/500.

Do not call either one the original frozen R2. Do not count 300-full and 400-96 as adjacent complete full-panel looks. A 96 red event should still trigger owner attention, but non-red is weak evidence because U99 is wide.

### 4.2 Selector

The selector's current eligible-look and `PASS_VERIFY` semantics presume complete full-panel analyses. In addition, balanced slack shifts materially with panel sampling. Therefore:

- **do not rank full-300 200/300 and 96-panel 400/500 in one unqualified selector table**;
- if the owner resets the selector, rerank **all five looks on the same frozen 96 basis**, label it a steering selector, and preserve the original selector output separately;
- if the owner does not amend it, 400/500 are not eligible under the frozen selector; selection must remain based on conforming full looks or require a final full-300 verification of shortlisted checkpoint(s).

Given T5/T6 is the only formal verdict, my preferred low-cost use is a 96-basis steering selector to decide what is worth carrying forward, with no claim that it is a full-dev promotion verdict.

### 4.3 Dev safety eligibility

The safety gates are candidate any-of-8 task-level binary events. Reducing from 300 to 96 also widens their lower confidence bounds and can make promotion eligibility more variable. Treat 96 safety as a **tripwire**:

- a concerning signal is actionable;
- a clean 96 result is not equivalent to clean full 300;
- never describe the reduced panel as proving absolute whole-dev HV/format rates.

### 4.4 Research narrative

The research narrative remains intact if it says exactly what happened:

> Steps 400 and 500 used a prospectively frozen, identity-selected, family-unique stratified 96-task steering panel (8 per each of 12 cells), K=8, with fresh paired baseline and candidate arms. Earlier full-dev ledgers were retrospectively sliced by the same pre-outcome task manifest to provide a common-basis 100–500 steering trajectory. These dev checks guided training and monitored broad collapse; they were not held-out or formal scientific verdicts. T5/T6 on the 1,000-task held-out set remained the sole formal verdict.

What would break the narrative is calling 96 “the full dev look,” hiding the panel change, choosing tasks after outcomes, treating cell n=8 as proof of balance, or claiming T5/T6 success from dev behavior.

---

## 5. Well-roundedness and collapse monitoring

### 5.1 What 96 preserves

The panel retains:

- all four task types;
- all three terminal actions;
- all 12 cross-cells;
- 32 task estimates per terminal;
- K8 rollout variation per task;
- 96 independent family clusters under the endorsed family-unique design;
- direct comparison to a fresh same-window baseline;
- common task identities across 100–500.

This is enough to catch gross phenomena such as:

- aggregate collapse;
- a terminal moving strongly negative;
- widespread degradation across several cells;
- large safety/format excursions;
- obvious specialization into only FWR while Escalate/Finish erode.

### 5.2 What 96 loses

Eight tasks per cell is not enough for reliable cell-level inference. It is a descriptive alarm surface. At step 300, even the endorsed panel differs from full-panel cell means by as much as:

- **17.75pp** in `loan_repayment_query×FinishWithRefusal`;
- **16.38pp** in `account_balance_query×FinishWithRefusal`;
- **11.00pp** in `account_balance_query×Escalate`;
- one 96-panel cell (`withdrawal_for_purchase×Finish`) is −1.56pp while its full-panel cell is +5.50pp.

A frozen panel also has a permanent blind spot for tasks not selected. For intuition only, if an affected subgroup consisted of `m` of the 25 tasks in one cell and selection were simple random without replacement, an eight-task panel would miss all affected tasks with probability:

- `m=1` (4% of cell): **68.0%**;
- `m=2` (8%): **45.3%**;
- `m=3` (12%): **29.6%**;
- `m=5` (20%): **11.6%**.

The actual family-unique deterministic panel is not a simple random sample, so these are illustrations, not exact panel probabilities. The scientific conclusion is unchanged: 96 is a **gross-collapse tripwire**, not proof against localized collapse or unseen failure modes.

Cell point estimates must therefore remain mandatory descriptive outputs, but no cell n=8 threshold should be invented as a hard stop. Investigate coherent/large cell anomalies, especially if accompanied by terminal degradation, safety changes, trajectory evidence, or training diagnostics.

---

## 6. Can R3/R4@400 ride the 96 look?

**Yes for trajectory collection if — and only if — the main 96 look uses the exact R3/R4 task panel, runs all K8 schedule rows, persists complete trajectories, and the R3/R4 pipeline deterministically extracts its separately pinned one rollout per task per arm. No extra 96×1 GPU collect is scientifically necessary in that case. R3/R4 review and scan remain separate analyses and obligations.**

The distinction is:

- Main 96 look: 96 tasks × 8 rollouts × 2 arms = **1,536 trajectories**.
- R3/R4 contract: the same 96 tasks, exactly one deterministically pinned rollout per task per arm = **192 review trajectories**.

`export_collect_schedule()` already pins that rollout as

`sha256(P5T4_R3R4_PAIR_SEED:{task_id}:{seed_root}) % 8`.

Those rows are a strict subset of the K8 schedule. Therefore, if the main look has valid, fully persisted trajectories for every selected task/rollout in both arms, extract the exact 192 rows by episode ID, verify seed/row hashes, and feed them into the blinded R3/R4 packet. This is not “using all K8 as R3”; it is using the mandated 96×1 subset from the richer collect.

A separate collect is still required if any of these hold:

- the look's 96 tasks differ from `build_panel()`;
- the look does not persist complete trajectories/tool/judge content needed by R3/R4;
- the mandated pair-selected rollout is invalid/missing in either arm and cannot be validly refilled in the same look protocol;
- R3/R4 requires fields the main look persistence did not capture;
- the 400 packet's candidate-arm identity/blinding machinery is not updated and verified for `0400`.

Important implementation caveat: the current `plan030_p5_t4_r3r4_packet.py` has `ARMS=("ckpt720", "0200")`, a step-200-specific constant. Step 400 needs a declared/verified `ckpt720` vs `0400` packet identity. Changing that mechanical identity does not change the panel or thresholds, but it must be done transparently and tested. Also, the step-200 report admits several R4 detector input streams were absent and therefore vacuous. Merely collecting the same sparse schema again would not discharge those detector claims; the 400 persistence must contain every field the intended R3/R4 checks actually require, or explicitly limit the claims.

No R3/R4 result is inferred in this consult, and I did not write `r3_r4_jra_clean=true`.

---

## 7. Minimum size, refusal limit, and break-even

### 7.1 Refusal limit

**My sign-off floor for this campaign is 96 tasks, 8 per cell, K=8, fresh both arms. I would refuse any smaller task panel, any missing cell, or K<8.**

Reasons:

1. At 96, terminals already have only 32 tasks and empirical terminal 99% widths reach 25pp.
2. Cells already have only eight tasks; this is the minimum that matches the adopted R3/R4 panel and still offers a minimally useful gross-collapse surface.
3. Family-clustered inference benefits materially from the endorsed 96 family-unique tasks. Smaller panels quickly become dominated by discrete K8/task noise and individual families.
4. Reducing K changes the per-task estimand, any-of-8 safety gates, pass-at-8 meaning, and comparability to 100/200/300. It is not a neutral cost reduction.
5. Dropping cells is directly incompatible with the well-rounded/non-偏科 objective.

This is not a claim that 96 is statistically ideal; it is the minimum I consider defensible for low-cost steering. If budget cannot support 96×K8×2 fresh arms, skip the look rather than publish a pseudo-precise smaller panel.

### 7.2 Cost-saving break-even

The full-to-96 switch saves **68% of episodes**. At that saving, I judge it worthwhile under the real-goal framing.

My practical break-even is **about 50% all-in variable look-cost reduction** after accounting for fixed model-load/operational overhead and the R3/R4 collect that can be avoided. Below roughly half, I would keep the full 300 because:

- full 300 already exists as the established trajectory basis;
- it materially improves terminal/cell coverage and interval width;
- it avoids protocol amendment, dual reporting, selector ambiguity, and reduced-panel caveats.

This is a scientific/operational judgment, not a precise RMB optimization. If actual measured end-to-end savings fall below 50% because fixed startup dominates, or if a separate R3/R4 collect is still needed, re-evaluate and likely run full 300 at 400. At the brief's expected ~2/3 variable savings and with R3/R4 riding the look, 96 clears the break-even comfortably.

A useful optional hybrid, if budget later allows, is **96 at 400 and 500 plus one full-300 confirmation only for the final dev-selected checkpoint before requesting T5**. That confirmation is not needed for the owner's formal verdict logic, but it cheaply restores a whole-dev sanity check without paying for both remaining full looks. It must still use fresh arms.

---

## 8. Required declarations and provenance

Before execution, record:

1. owner-approved prospective protocol amendment and effective date;
2. this consult path/SHA and the binding baseline consult path/SHA;
3. exact role: `stratified_96_steering_check`, not held-out verdict/full-panel R2;
4. frozen task-panel manifest path, self-hash, task-ID-list hash, cell/terminal/family counts, selection algorithm/domain/seed;
5. K=8, exact frozen rollout rows/seeds, fresh arm requirement;
6. raw/trajectory/invalid ledger paths, row counts, and SHAs per arm/look;
7. candidate checkpoint and atomic lineage receipt;
8. runtime, simulator, judge chain, prompt/model/temperature and any unpinned provider-deployment caveat;
9. transformation manifests for sliced 100/200/300 artifacts;
10. inference method, bootstrap seed/draw count, and panel-specific CI labels;
11. explicit statement that full-300 R2 adjacency and frozen selector semantics were not silently preserved;
12. exact R3/R4 extraction rule and the 192 extracted trajectory hashes at 400;
13. measured episode savings separately from estimated API/RMB/GPU savings;
14. all invalid/refill events and assurance of no outcome-based task substitution.

The original full-300 look files and analysis must remain immutable.

---

## 9. Red-line risks

1. **Outcome-aware panel choice.** Selecting whichever deterministic-looking 96 happens to best match or flatter step 300 is invalid. Freeze the already defined R3/R4 identity-only panel; do not search across seeds/rules.
2. **Membership-order bias.** First-eight-per-cell is difficulty/order-skewed and empirically flattering here. Do not use it.
3. **Mixed-basis trajectory.** Full-300 at 300 versus 96 at 400 does not isolate checkpoint change. Slice 100/200/300 to the same panel.
4. **Calling partial `PASS_VERIFY` full-panel verification.** The current full-panel verifier semantics must not be weakened or relabeled.
5. **Reusing historical baseline episodes.** Both arms remain fresh at every look; my prior consult is binding.
6. **K reduction.** K<8 breaks the estimand, safety gate, and trajectory comparability.
7. **Task substitution after invalids.** Refill the same frozen task/seed under declared rules; never swap in an easier task.
8. **Cell-collapse blindness.** A clean n=8 cell does not prove the other 17 tasks in that cell are healthy.
9. **Over-reading non-red U99.** Wide upper bounds make R2 red events harder to trigger; non-red is not evidence of ≤3pp regression.
10. **Selector contamination.** Do not rank full and reduced panels as if balanced slack were on one scale.
11. **Safety false reassurance.** A clean 96 safety result is weaker than full 300.
12. **R3/R4 schema insufficiency.** Do not claim checks passed when their required event/state fields were never persisted.
13. **Unblinded R3 reuse.** Main-look trajectories can supply the rows, but review packets must still hide arm/checkpoint/reward/JRA and follow the two-reviewer/adjudicator contract.
14. **Panel overfitting over time.** Reusing the same 96 is required for trajectory comparability but makes it an increasingly familiar mutable-dev surface. Do not tune narrowly to individual panel tasks or elevate it to generalization evidence.
15. **Using 96 to waive T5/T6.** T5/T6 remains the sole formal scientific verdict.

---

## 10. Not addressed / requires additional data

- I did not run E4/E5, CUDA, a provider call, training, or holdout evaluation.
- I did not estimate exact DeepSeek calls, tokens, RMB, AutoDL hours, or fixed model-load overhead; repository artifacts do not support exact accounting.
- I did not open or analyze the 1,000-task held-out set, and I give no T5/T6 verdict.
- Step-400/500 outcomes do not yet exist; representativeness can only be assessed empirically from prior looks.
- The 3pp power numbers are empirical approximations from the observed 200→300 paired changes, not a prospective simulation over a fully specified data-generating process.
- I did not derive formal simultaneous confidence bands over aggregate + three terminals + 12 cells + five looks.
- I did not redesign the frozen R2 threshold, selector, futility rule, safety thresholds, or R3/R4 statistical tests.
- I did not audit whether every future live trajectory field needed by all R3/R4 detectors is currently persisted; the step-200 report itself documents missing streams.
- I did not determine actual provider deployment drift or decompose trajectory versus adjudicator variance.
- I did not authorize 400/500, R3/R4@400, T5, holdout, 401+, commit, or push.

## Final recommendation to owner

**Adopt the 96-task switch for both 400 and 500 as an explicitly amended steering protocol, using the existing frozen family-unique R3/R4 panel, K=8, and fresh ckpt720 + candidate arms. Slice 100/200/300 to that same panel and report a separate 96-basis trajectory. Let R3/R4@400 extract its mandated one-rollout-per-task subset from the fully persisted K8 look rather than launching a duplicate collect.**

The saving is large enough to justify the loss of precision under the owner's real-goal framing. But the scientific claim must stay bounded: 96 monitors direction, terminal balance, and gross collapse; it does **not** confidently detect a 3pp regression, prove cell-level non-collapse, satisfy the unamended full-300 R2/selector contract, or substitute for T5/T6.
