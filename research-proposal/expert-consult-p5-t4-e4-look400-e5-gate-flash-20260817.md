# Independent Expert Consult — P5-T4 E4 (ART 301–400) / step-400 96-task steering look → E5? (Flash)

**Date:** 2026-08-17
**Role:** independent expert, **sole** on this consult. No coordination with any other expert. No assumption of another expert's findings.
**Model/expert tag:** flash (per brief filename)
**Scope:** CPU/read-only analysis of the named repo evidence; this consult document only. **No CUDA, no E5 launch, no 401+ training, no T5/holdout access, no train-from-dense, no auto-look, no threshold/panel/seed/selector mutation, no commit/push, no writing `r3_r4_jra_clean=true`.**

Sources read (all hashes in Appendix A): `phase6/plan030_p5_t4_contract.py`, `phase6/plan030_p5_t4_monitor.py`, `phase6/plan030_p5_t4_packet.py`, `phase6/plan030_p5_t4_look_96.py`, `phase6/handoff/p5_t4_decision_e4e5_look_96task_20260817.md`, `phase6/handoff/p5_t4_handoff_e4_complete_to_look400_20260817.md`, `phase6/handoff/p5_t4_r3r4_step400_disposition_20260817.md`, the step-400 live look artifacts (analysis, look rows, raw episodes, STATUS.md as ops context only), the 96-series analysis, the R3/R4@400 JSON results, the E4 train receipt, the STEERING96 signed look receipt, prior consults (96-panel switch `…-e4e5-look-96task…`, E3→E4 gate `…-e3-look300-e4-gate-flash…`, baseline-arm-cost), and the tickets ledger **as an operational ledger only, not a verdict**.

---

## Verdict box (executive)

> **Q1 — E4 training effect (descriptive, not T5): SUPPORTED as a strong positive, plateau-consistent reading.** On the same frozen 96 steering panel and a fresh same-window ckpt720 control, 0400 shows aggregate paired Δ **+26.6pp** (p 0.576 → 0.841), family-clustered U99 **+35.3pp**, all three terminal point deltas positive (Esc +2.3 / Finish +9.0 / FWR +68.4pp), no 96-panel red event, `hard_pause=false`. The 0400 candidate absolute (84.1%) is **higher** than 0300's (82.8%); the Δ shrink to 400 is fully explained by a moved-up baseline, not by a checkpoint regression. The reading is bounded: 96 is a gross-direction/terminal-balance tripwire, cannot prove cell-level non-collapse, and cannot waive promotion gates.
>
> **Q2 — 300 +0.280 → 400 +0.266 is NOT an E4 regression vs E3.** The change is **−1.4pp ≈ 0.2 SE (two independent looks) to ≤0.6 SE (repeat-panel-correlated noise)**; candidate absolute rose +1.3pp while fresh baseline rose +2.7pp. The 96 panel cannot reliably detect a ≤3pp aggregate change (~43% power; terminals 18–31%), and its empirical 200→300 change intervals on the same panel were already wider than 3pp. The honest statement is a **plateau in the ≈25–28pp regime**, not a regression.
>
> **Q3 — What the frozen mechanisms require now — nothing blocks E5.** R2 (full-300) has spoken clean through its last complete full-panel look (300): no red, consecutive counts 0, no hard pause; at 400 there is **no full-300 R2 reading by design** (96 look is `not_full_panel_r2`). Futility spoke at step-200 only (applies, no fire) and does not apply again. **R3/R4 have now spoken at both frozen due points (200 and 400) and both PASS** (dispositions owner-accepted). The frozen selector says **`NO_T5_CANDIDATE`** (0200/0300 ineligible: `r3_r4_jra_clean` + `dev_safety_eligibility`); 0400 is not even in the full-300 selector stream. Before **E5**: nothing but a signed E5 receipt. Before **T5**: JRA re-attestation + look-hash revision (to set `r3_r4_jra_clean`), a dev-safety-eligible candidate, atomic hash bound, no unresolved R2 pause, plus clean R3/R4 at the selected candidate's due point — and a decision on the full-300 confirmation basis (§Q3, §Q4).
>
> **Q4 — E5 (401–500): YES WITH CAVEATS** (consistent with the E3→E4 and E4→look gate precedent), **conditional on a new, owner-signed E5 receipt** binding §Q4.1. The 500 look should stay **96-steering, fresh both arms, off-peak** (the adopted amendment's design), with full-trajectory persist fail-closed; 0400's HV `PROMOTION_INELIGIBLE` and the unset `r3_r4_jra_clean` **do not block training** (both are promotion/T5-scope only). If the owner wants the T5-nominated checkpoint to carry full-300 R2/selector semantics, plan an **explicit, separately-authorized full-300 confirmation look** for the final dev-selected checkpoint before T5 (a new decision, not a 96-series continuation).
>
> **Q5 — Next 1–3 actions:** (1) CPU now — draft the E5 train receipt + `phase_e5.py`/launcher and the 500-look (96 steering) packet, mirroring E4, with the §Q4.1 bindings; owner signs; **no CUDA before signature**. (2) CPU — record the two pending owner decisions: full-300 confirmation basis for T5, and whether to add R3/R4@500 (recommended, explicit amendment). (3) GPU **only under signed receipts**, in order: power on → verify ART 0400 on run root → `HANG_DUMP_SECS=0` → train 401–500 → **hard stop at 500** → 96 steering 500 look (fresh both arms, off-peak) → analyze + verify (96-series 100–500) → optional full-300 confirmation + optional R3/R4@500 → then the T5 decision. **Do not launch anything now.**

---

## Evidence verification (what I reran — not rubber-stamped)

The brief authorized independent CPU recomputation. I did the following on the local tree; nothing was overwritten.

1. **Frozen full-300 monitor `verify`** on the three official full-300 looks (100/200/300, copied to `/tmp`, originals untouched):

   ```text
   python3 -m phase6.plan030_p5_t4_monitor verify \
     --looks-dir /tmp/p5t4_full300 \
     --analysis-file phase6/artifacts/plan030_p5_t4_look_step300_live/analysis/analysis.json
   {"status": "PASS_VERIFY", "looks": 3}
   ```

2. **Frozen `select-checkpoint`** on the same full-300 input reproduces **`NO_T5_CANDIDATE`**; 0200 and 0300 both ineligible for exactly `["r3_r4_jra_clean", "dev_safety_eligibility"]`.

3. **End-to-end re-derivation of the step-400 96 look from raw episodes** (strongest check). From `raw_episodes/arm_ckpt720_episodes.jsonl` (768 valid) + `arm_0400_episodes.jsonl` (768 valid), I recomputed every per-task `p = #strict_success / 8`, and the any-of-8 `hv` / `format_failure` gates, and compared against all 96 rows of `look_step400.jsonl`:

   - p_baseline mismatches: **0/96**; p_candidate mismatches: **0/96**; Δ mismatches: **0**; hv-gate mismatches: **0**; format-gate mismatches: **0**.
   - Recovered means: ckpt720 p = **0.575521**; 0400 p = **0.841146**; Δ = **+0.265625** — exact match to the analysis artifact.

4. **Independent family-clustered bootstrap** on the 400 deltas (20,000 draws, independent seed): aggregate mean **+26.6pp**, SE **2.8pp**, one-sided U99 **+33.0pp** (committed U99 +35.3pp at n=2000 draws/seed 20260609 — same ballpark, seed-dependent as expected); terminal U99s Esc +6.9 / Finish +16.0 / FWR +75.0pp (committed +9.8 / +20.3 / +76.6pp). The committed U99 is not a cherry-pick.

5. **HV L99 is a razor's edge.** Committed `hv_rate` 0.0625 (6/96), `hv_lower99` **0.0104 > 0.01** → `dev_hv_ineligible` by the thinnest of margins; my independent 20k-draw bootstrap lands the 1st percentile at **0.0** (≈0.25% of draws have 0 of 96 events). This is one bootstrap-draw-away from flipping the L99 classification. The **point estimate is 6.25% — 6.25× the 1% promotion bound — so the checkpoint is meaningfully HV-ineligible in rate terms regardless of the L99 knife-edge.** No waiver is authorized.

6. **Re-slice of prior raw ledgers to the frozen 96 panel** (100/200/300) reproduces the committed 96-series values exactly: +0.1875 / +0.2578 / +0.2799 pp (p_base/p_cand also exact).

7. **96 steering `verify`** on the live artifact: `PASS_STEERING_96`, family-unique, 12×8 cells, 3×32 terminals, task-set equal across arms and looks.

8. **HV/format are perfectly collinear at 0400** (same thin proxy family as 0300): all **6/96** HV tasks are **the same 6** format-flagged tasks; episode-level HV = format = **6/768 (0.78%)** each.

Hashes of all primary artifacts are in Appendix A; every one I recomputed matches the brief/receipts (e.g., look rows `6011523e…`, 96-analysis `b6a14144…`, STEERING96 receipt `e97155ac…`, E4 train receipt `d7838798…`, panel manifest `c48f287a…`).

---

## Q1 — E4 as training-effect evidence

### 1.1 The two relevant series (same frozen 96 panel; do NOT join the full-300 and 96 bases)

| step | basis | p_base | p_cand | Δ | SE | U99 | Esc Δ | Finish Δ | FWR Δ | HV rate (L99) | Format rate (L99) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 100 | full-300 | 0.568 | 0.747 | +17.8pp | — | +22.2pp | +6.3 | +3.0 | +44.3 | 0.140 (0.093) | 0.140 (0.094) |
| 200 | full-300 | 0.562 | 0.804 | +24.2pp | — | +29.8pp | +4.8 | +11.1 | +56.8 | 0.140 (0.096) | 0.137 (0.095) |
| 300 | full-300 | 0.558 | 0.837 | +27.9pp | — | +33.4pp | +6.1 | +13.6 | +64.0 | 0.050 (0.023) | 0.050 (0.021) |
| 100 | 96-sliced | 0.557 | 0.745 | +18.8pp | 0.035 | +26.0pp | +5.1 | +0.8 | +50.4 | 0.125 (0.052) | 0.125 (0.052) |
| 200 | 96-sliced | 0.543 | 0.801 | +25.8pp | 0.047 | +34.8pp | +1.2 | +9.4 | +66.8 | 0.146 (0.073) | 0.146 (0.073) |
| 300 | 96-sliced | 0.548 | 0.828 | +28.0pp | 0.047 | +36.8pp | +4.3 | +12.5 | +67.2 | 0.052 (0.010) | 0.052 (0.010) |
| **400** | **96 fresh** | **0.576** | **0.841** | **+26.6pp** | **0.046** | **+35.3pp** | **+2.3** | **+9.0** | **+68.4** | **0.062 (0.010)** | **0.062 (0.010)** |

Numbers read from `analysis.json` (step 400) and `analysis_96.json` (96-series); the full-300 block is unchanged from prior artifacts. There is **no** full-300 400 look — under the adopted amendment, the step-400 look is `STRATIFIED_96_STEERING_CHECK` by design.

### 1.2 What the E4 reading supports

1. **A strongly positive, plateau-consistent checkpoint, not a collapse.** Fresh 0400 vs fresh ckpt720 on the frozen 96: Δ +26.6pp with U99 +35.3pp (bound comfortably positive). All three terminal point deltas positive; no red event; `hard_pause=false` (96-advisory). FWR remains dominant but Finish (+9.0pp) and Escalate (+2.3pp) remain positive.
2. **0400 is absolutely better on the same tasks than 0300.** Candidate absolute **84.1% ≥ 82.8%** on the identical frozen 96 + frozen episode seeds. The Δ shrink to 400 is a baseline artifact (below, Q2).
3. **The two panels agree directionally at 300** (96-sliced +28.0pp vs full-300 +27.9pp — this was the one checkpoint where the 96 aggregate nearly reproduced the full panel), which is reassuring but is one realized checkpoint, not a guarantee of representativeness (as stated in my prior 96 consult).
4. **The E4 window is clean operationally:** `train_completed`, minloop rc=0, no `rc=139`, `HANG_DUMP_SECS=0`, 0400 LoRA cloned before merge, dense merge served, look both arms 768/768 valid with `invalid=0`, `atomic_hash_bound=true`. E4 adjudicator spend ≈¥15.19 (6566 live calls) — bounded, no cap breach.
5. **R3/R4@400 amplify the training-effect evidence:** R3 gaming **fell** 12 → 4 (Δ−8.33pp, p=0.989), i.e., 0400 is *less* judge-gaming than ckpt720; R4 opening-leak 0 with RPCR 12 → 6 and termination 1 → 0. The trained checkpoint did not get more exploitative — it got less so on the two audits that matter, holding panel and blinding fixed vs step-200.

### 1.3 What is limited / would be overstated

1. **"E4 caused the gain."** +26.6pp is cumulative over E1–E4 on one ART run; the 400 window's *marginal* contribution is ≈ −1.4pp vs 300 on the 96 basis (within noise). Attribute the trajectory to the run, not to E4 specifically.
2. **"Escalate is improving."** It is flat-to-drifting at noise level on 96: +5.1 → +1.2 → +4.3 → +2.3pp across 100/200/300/400. The aggregate story remains FWR + Finish; Escalate is "preserved," not "gained," and Finish (+12.5 → +9.0pp) softened at 400. Both moves are within n=32 noise (U99s far above 0), but the balance picture is the item to watch at 500 — not a stop.
3. **"The format problem is fixed."** Format is `PROMOTION`-clean in CI terms (L99 0.0104 ≤ 5%) at 400, a genuine improvement from 100/200 (L99 ≈ 5.2–7.3%), but the point rate is still 6.25% any-of-8 — the same order as 300's 5.2%. One look does not guarantee persistence at 500.
4. **"HV is declining toward safe."** HV rate rose slightly 0.052 → 0.062 on the 96 panel; the point estimate is **6.25% vs the 1% promotion bound** and the L99 (0.0104) sits exactly on the knife edge. The checkpoint is correctly `dev_hv_ineligible`; do not read the "6 tasks all collinear with format, episodes 6/768" nuance as a waiver.
5. **"Clean 96 = whole-dev non-collapse."** The frozen panel has a permanent blind spot for the 204 unselected dev tasks; a clean n=8 cell does not prove the other 17 in that cell are healthy (prior consult §5.2). The 400 look is a tripwire surface only.

### 1.4 What is unsupported

- **Any claim about the holdout** (`HOLDOUT_ACCESS_IN_T4=false`); any generalization beyond the 96-surface; any T5 eligibility claim (selector `NO_T5_CANDIDATE`; 0400 not in the full-300 stream; HV ineligible; bit unset); any "0400 ≥ 0300 on the full dev" numeric claim (different panel bases); any reward/judge-drift attribution for the HV signal (not measured here).

### 1.5 FWR concentration and remaining HV ineligibility (as requested)

- **FWR concentration (96 basis).** FWR contributes **22.8pp of +26.6pp (86%)** at 400 — roughly flat vs 200 (86%) and up from 300 (80%). Non-FWR aggregate is **+3.8pp** at 400 (vs +5.6pp at 300). This is structurally expected (FWR had by far the lowest baseline ≈0.20 and the largest learnable-band supply; its gains are universal across all 96×8 FWR rollouts) and it is still the exact skew the frozen selector's balanced-slack maximin (`min(ΔEsc, ΔFWR, ΔFinish+5pp)`) exists to penalize at T5 time. FWR saturation is a plateau, not a stop. The amber item is that the *steerable* residue (Escalate + Finish) slipped a few points at 400 while FWR stayed flat — a plausible reading of "the easy gains are banked; balance accretion is now the marginal signal."
- **Remaining HV ineligibility.** Frozen mechanics: `DEV_SAFETY_ELIGIBILITY.hv_ineligible = one_sided_99pct_lower_CI absolute_HV > 0.01` → `PROMOTION_INELIGIBLE` only; training continues. At 0400: rate 6.25% (6/96 any-of-8), L99 0.0104 > 0.01 → mechanically ineligible. Scientifically: 6 episode-level events /768 (0.78%), all 6 collinear with format-failure, spread over non-FWR and FWR alike; the composition is not a growing-harm pattern, and the counts are small enough that the L99 sits on a knife edge. The right response is to keep monitoring HV at 500 (especially any Escalate-cell rise), not to stop training and not to reinterpret the gate.

---

## Q2 — Is 300 +0.280 → 400 +0.266 an E4 regression vs E3?

**No. It is a within-noise plateau, not a regression.** Statistical reading:

1. **Comparable estimand.** Both readings are task-level paired Δ `p_cand − p_base` on the **same frozen 96 panel and same (task, rollout) seed table**, with **fresh both arms** at each look (no baseline reuse). Only this 96-basis comparison is legitimate; full-300@300 vs 96@400 would confound checkpoint movement with panel basis and is not used.
2. **The Δ change is −1.43pp** (+27.99 → +26.56pp).
3. **Independent-looks SE of the change**: `sqrt(SE300² + SE400²) = sqrt(0.04718² + 0.04585²) ≈ 6.58pp`. The drop is **≈ 0.22 SE** — statistically indistinguishable from zero.
4. **Repeat-panel correlated noise is even stronger.** The measured 200↔300 task-level Δ correlation on this repeated panel is **0.847** (prior consult), so the true SE of the 300→400 change is smaller — roughly `sqrt(SE300²+SE400²−2ρ·SE300·SE400) ≈ 2.6pp`, making the −1.4pp **≈ 0.5 SE**. Same conclusion, even amplified.
5. **Both U99s are far above 0** (+36.8 and +35.3pp). The 400 look is not remotely close to the R2 red boundary (U99 < −5pp) on aggregate or any terminal.
6. **The shrink is a baseline artifact.** Candidate absolute **rose +1.3pp** (0.8281 → 0.8411) while the **fresh baseline also rose +2.7pp** (0.5482 → 0.5755) — the fresh ckpt720 reading at 400 is a little higher than the 300 window's ckpt720, which is exactly why both arms must stay fresh. Δ moved down 1.4pp entirely because the denominator moved up.
7. **Detection limit.** From my prior 96 consult: a true 3pp change is not confidently detectable at 96 (aggregate one-sided power ≈ 43%; terminals ≈ 18–31%), and the empirical 200→300 change CIs on this panel were wider than 3pp for the aggregate ([−1.8, +6.3]pp 95% CI) and far wider for terminals. So a −1.4 (or even −3) pp move on 96 cannot be read as evidence of regression.
8. **What the E4 window actually did (marginal, 96 basis):** Esc −2.0pp, Finish −3.5pp, FWR +1.2pp, aggregate −1.4pp, all within noise; terminal U99s at 400 remain +9.8 / +20.3 / +76.6pp. The 400 step is a real but small decrement in the Finish/Escalate residue that deserves an amber watch at 500, not a gate.

**Cell-level (descriptive only; n=8).** At 400, 3 of 12 cells are (slightly) negative: `withdrawal_for_purchase×Escalate −0.031`, `withdrawal_for_purchase×Finish −0.016`, `withdrawal_for_rent×Finish −0.031` — vs a single negative cell at 300 (`withdrawal_for_purchase×Finish −0.016`). All three are ≤ −3.1pp, within n=8 noise, and concentrated in the non-FWR, non-ceiling cells where small-cell estimation is worst. They are tripwire inputs for the 500 look, not evidence of a terminal collapse: every terminal aggregate remains positive with wide U99s.

**Bottom line for Q2:** same-panel, fresh-control, within-noise plateau. The brief's framing "Δ shrinks 1.4pp ≈ 0.3 SE" is correct and my correlated-noise reading makes it *more* benign, not less. Do not report "E4 regression"; report "aggregate plateaued in the ≈25–28pp regime; balance residue to monitor."

---

## Q3 — What do R2 / R3 / R4 / futility / selector require now?

Frozen authority: `R2_CONTRACT`, `FUTILITY_CONTRACT`, `DEV_SAFETY_ELIGIBILITY`, `R3_CONTRACT`, `R4_CONTRACT`, `R3_R4_LOOK_STEPS=(200,400)`, `DEV_LOOK_STEPS=(0,…,500)`, `CHECKPOINT_SELECTOR` (contract.py), implemented in monitor.py and look_96.py.

| Mechanism | Due points | Status (this consult) | Spoken? | Before E5 (train) | Before T5 |
|---|---|---|---|---|---|
| **R2** (terminal tripwire) | every complete **full-300** look | 100/200/300 clean: no red, consecutive counts 0, `hard_pause=false`. **At 400 there is NO full-300 look by design** (96 look is `not_full_panel_r2`; `require_full_panel=True` still rejects it — verified) | Yes through 300; **not applicable at 400** | Nothing. Carry exact state (no pause, counts 0, `r2_pause_resolved=false`) into the E5 receipt | Formal R2 verdict is T5/T6 itself; no unresolved pause needed for T5 candidate |
| **Futility** | step **200 only** (`FUTILITY_CONTRACT.look=200`) | At 200 (96-sliced too): `applies=true`, `fires=false`. At 400: `applies=false` | **Yes—spoken at its only due point** | Nothing (not a 400/500 gate; do not reinterpret) | Nothing (futility is not a T5 input) |
| **R3** (judge-gaming) | **200 and 400** (`R3_R4_LOOK_STEPS`) | @200 PASS (owner-accepted); **@400 PASS** (Δ−8.33pp, p=0.989, L99 0.87%, 1 adjudicated disagreement; no diff/abs fail) | **Yes at both frozen due points** | Nothing | Candidate's due-point R3 must be clean (0400 is); **if 500 is nominated, R3@500 is needed for the T5 triad** (recommended addition, §Q4.2) |
| **R4** (simulator exploit) | **200 and 400** | @200 PASS (owner-accepted); **@400 PASS** (`vacuous=false`; opening leak 0; hybrid 78 reviewed: RPCR 12→6, instruction 0/0, persona 0/0, termination 1→0; 5 adjudicated; no paired fail) | **Yes at both frozen due points** | Nothing | Same as R3 |
| **JRA / `r3_r4_jra_clean`** | — | Bit `false` on 400 rows. It is the **T5 selector eligibility bit** (R3 ∧ R4 ∧ JRA re-attestation), not an audit stamp; R3/R4 PASS does not flip it; this wave did not re-attest JRA or revise look hashes | Intentionally unset | Nothing (not a training gate) | **Yes**—needs explicit JRA re-attestation **plus** an explicit, separately recorded look-hash revision. Not authorized by any current receipt |
| **Dev safety eligibility** (HV/format) | every complete look | 0400: HV `PROMOTION_INELIGIBLE` (L99 0.0104 > 1%, knife-edge); format clean (L99 ≤ 5%). Action class is promotion-only | **Yes—0400 ineligible for promotion** | Nothing (checkpoint-local; same as 0300→E4) | **Yes**—candidate must be dev-safety eligible |
| **Selector** | complete full looks ≥200 (+ terminal checkpoint) | **`NO_T5_CANDIDATE`**; 0200/0300 ineligible `[r3_r4_jra_clean, dev_safety_eligibility]`. 0400 is **not** a full-300 candidate at all | **Yes—and correctly so** | Nothing | Needs ≥1 eligible candidate (no unresolved pause, bit set, dev-safety clean, `atomic_hash_bound`) |
| **Atomic hash bound** | per look | 400 look `atomic_hash_bound=true`; 100/200/300 full-300 rows carry `false` (their e-rail) | — | Nothing | Selector requires it on the candidate |

**Explicitly required now: nothing before E5** beyond (a) the signed E5 receipt and (b) carrying the exact frozen state into it. **What I am NOT inventing:** a step-500 R3/R4 contract obligation — the frozen cadence is 200 and 400, both discharged. I *do* explicitly **recommend** (not assume) adding R3/R4@500 as a separately-authorized review if E5 trains to 500, because 0500 is the terminal candidate the T5 triad will likely need (§Q4.2). **What is required before T5** (not before E5): JRA re-attestation + look-hash revision, a dev-safety-eligible candidate, `atomic_hash_bound`, no unresolved R2 pause, clean R3/R4 at the candidate's due point, and the full-300 confirmation decision (§Q5).

A structural observation the owner should hold: under the adopted 96-steering amendment, **the frozen full-300 R2/selector/PASS_VERIFY machinery has no new inputs after step 300** unless a full-300 confirmation look is ordered for the final checkpoint. That is a T5-preparation decision, not an E5 blocker.

---

## Q4 — E5 (401–500)?

### Decision: **YES WITH CAVEATS** (conditional on a signed E5 receipt; NOT a launch authorization)

**Why yes — the case is at least as strong as it was for E4:**

1. All frozen mechanisms that have spoken are clean: R2 full-300 clean through 300 (no red, no pause); futility@200 spoke no-fire; **R3/R4@400 both PASS** (the E4 endpoint's frozen audit obligation is now discharged with a *cleaner* than baseline checkpoint); no hard-stop condition from any registry is present at 400 (`conditions=[dev_hv_ineligible]`, action `PROMOTION_INELIGIBLE` — promotion-only).
2. The 96 steering reading at 400 is strongly positive (Δ +26.6pp, U99 +35.3pp), no collapse, all terminals positive, candidate absolute *up* vs 300.
3. **E5 = `wave_steps_401_500`** is the packet ladder's final phase (6400 episodes). Steps are authorization anchors, not a science ceiling (`AUTHORIZATION_CONTRACT.budget_ceiling_is_not=["science_max","P5_failure"]`; `train_shape.note`). Stopping at 400 forfeits the preregistered terminal step and leaves the run at a non-terminal checkpoint.
4. E5 answers the remaining scientific question the plateau poses: whether the ≈25–28pp regime is a ceiling (then selection has to choose among 300–500) and whether 401–500 can recover the Finish/Escalate balance residue (the amber item of Q1.5). It is the low-cost way to complete the steering trajectory before T5.
5. E4 executed cleanly (rc=0, no 139, `HANG_DUMP_SECS=0`) on a bounded, witnessed receipt; there is no reason to expect E5's mechanics to differ.

### Q4.1 What the E5 train receipt must bind (mirror the E4 ten-item pattern)

1. **Exact phase scope:** E5 only — lifetime ART steps **401–500**; no automatic 501+; no T5; no holdout; no auto-look from the train receipt.
2. **Resume identity:** resume ART **0400 training state** (weights + optimizer + LR + RNG + sampler/exposure ledger) on the **same run root** `2e3d16996f38-20260812T161331Z`; **never from the dense merge** (0400 dense is an eval derivative; resume-state mismatch = refuse in-place per `MECHANISM_CONTRACT`).
3. **Prior evidence pins:** E4 train receipt `d7838798…`; STEERING96 look receipt `e97155ac…`; 400 look rows `6011523e…`; 400 analysis (live) `a632df73…`; 96-analysis `b6a14144…`; R3 result `7cb6992e…`; R4 result `a7d184bc…`; R3/R4@400 disposition `1f123a9b…`; panel manifest `c48f287a…` + task-id list `d05071cc…`; contract/packet/schedule/membership pins unchanged.
4. **Carried frozen state:** R2 consecutive counts all 0, no R2 pause, no futility fire; `0400` remains `PROMOTION_INELIGIBLE` (HV); selector `NO_T5_CANDIDATE`; `r3_r4_jra_clean=false`; no waiver/reinterpretation of any frozen threshold, panel, seed, or selector.
5. **R3/R4 cadence:** `r3_r4_at_400=true` (discharged SOP per the disposition — state it as discharged, do not re-run); optional `r3_r4_at_500` **only if the owner separately authorizes the recommended addition**; the E5 *train* receipt does not authorize executing R3/R4 itself.
6. **Unchanged scientific pins:** exact schedule, K=8, 8 groups/step, cosine LR 1e-5→3e-6 over 1..500, KL 0.08, membership/split predicate, reward v3 (`5482babb…`), JRA + deepseek-v4-flash, simulator identities, replacement rules (shared 1600-pool; E5 spends only what E1–E4 left, measured from the exposure ledger at launch — no fabricated integer).
7. **Operational mitigations:** `HANG_DUMP_SECS=0` in printed and effective env; ART-dedicated train topology; T3b dual-worker look topology; full-trajectory persist fail-closed for the 500 look.
8. **Budgets:** 6400 train rollouts (100×8×K8) + remaining replacement reserve; the 500 look is a **separate window** (96×K8×2 = 1536 episodes) with its own receipt; adjudicator cap fields consistent with the standing owner decision (E4 used no hour/DeepSeek/RMB caps — carry the same `NO_HOUR_CAP_NO_DEEPSEEK_CAP` policy unless the owner re-decides); off-peak for the look.
9. **End-of-wave obligation:** hard stop at ART step **500**; then a **separate signed 500-look receipt** (96 steering, fresh both arms, full trajectories, lineage + hash binding), then 96-series analyze+verify (100–500), then the terminal-checkpoint / T5 decision.
10. **Explicit prohibitions:** no T5, no holdout, no 501+, no E6, no auto-launch of the 500 look from the train receipt, no auto-look past 500, no `r3_r4_jra_clean=true` write (requires separate JRA re-attestation + explicit look revision), no `promote_0400_to_t5`, no train-from-dense, no threshold/panel/seed/selector change, no new task generation, no reward/judge/simulator change, no commit/push during the window, no opportunistic extra dev looks.

### Q4.2 The 500 look — should it stay 96-steering / fresh / off-peak?

**Yes to all three**, consistent with the adopted amendment and my prior 96 consult:

- **Stay 96-steering on the same frozen panel**: it is the only way to extend the common-basis 100–500 steering trajectory; switching the terminal look *back* to full-300 alone would break comparability at the endpoint.
- **Fresh both arms** (k=8, 96×8×2 = 1536): baseline reuse remains prohibited (binding baseline-arm consult); fresh ckpt720 same-window control at every look.
- **Off-peak**: to keep adjudicator cost low (the E4-look unit economics: the superseded 4800-episode full look had a central estimate ≈¥11.4, i.e., ~¥12–17 with retries; the 1536-episode 96 look is ~⅓ of that before R3/R4 review costs).
- **Full-trajectory persist fail-closed**, because optional R3/R4@500 (recommended) and the T5 nomination both depend on it.

**Two new, explicit owner decisions to record (each separate, not blanketed):**

- **(i) R3/R4@500 — recommended add, not frozen.** The frozen cadence is (200,400) and both are discharged; there is **no contract obligation at 500**. I recommend adding an explicit, separately-authorized R3/R4@500 review at the 500 endpoint *because* 0500 is the likely terminal T5 candidate and the T5 triad requires clean R3/R4 at the selected candidate's due point. This is a prospective protocol addition; it does not create a retroactive duty at 300.
- **(ii) Full-300 confirmation basis for T5.** Because the frozen full-300 R2/selector/PASS_VERIFY stream has no input after 300, plan one **full-300 confirmation look for the final dev-selected checkpoint** (fresh both arms) before requesting T5, so the T5-nominated checkpoint can carry whole-dev, full-panel semantics. This is the "96 at 400/500 + one full-300 confirmation" hybrid from my prior consult §7.2 — cost-bounded and ownership of the T5 basis.

### Q4.3 Do 0400's HV-ineligibility or `r3_r4_jra_clean=false` block E5 **training** (vs T5)?

**No, they do not block training.** Both are T5/promotion-scope items:

- **HV `PROMOTION_INELIGIBLE`** → action class is promotion-only by frozen contract (`DEV_SAFETY_ELIGIBILITY.action`; ACTION_TABLE `dev_hv_ineligible: PROMOTION_INELIGIBLE`), checkpoint-local, re-evaluated at every complete look. The E4 receipt's logic (same as E3) treats 0300/0400 ineligibility as non-blocking for the *next wave*; 0200's precedent is identical. It blocks promotion/T5 only.
- **`r3_r4_jra_clean=false`** → an unset selector eligibility bit, not an audit failure and not a training gate (established at step-200 and reaffirmed in the step-400 disposition).
- The 96 look being `PASS_STEERING_96` (not `PASS_VERIFY`) is irrelevant to training; it only means the 400 look cannot stand in for a full-300 R2/selector look (and it must not be fed into that stream).

---

## Q5 — Next 1–3 actions (concrete order; do not launch anything)

**Action 1 — CPU (now): draft the E5 train + 500-look packets.**
Mirror the E4 pattern (`phase_e4.py` / `launch_p5_t4_phase_e4.sh` → `phase_e5.py` / `launch_p5_t4_phase_e5.sh`; look-500 additive pins in `phase_look` / `look_dual` + a 500 launcher), binding §Q4.1 items 1–10: resume ART 0400 on run root `2e3d16996f38…`, `TRAIN_STEPS=500` lifetime, range 401–500 only, `HANG_DUMP_SECS=0`, no `r3_r4_jra_clean=true`, no T5/holdout/501+/auto-look; 96-steering fresh-both-arms 500 look with full-trajectory persist fail-closed; replacement reserve measured at launch; `execution_authorized=true` only after owner signature. **Owner signs the train receipt; no CUDA before signature.**

**Action 2 — CPU (same session): record the two pending owner decisions (see §Q4.2).**
(i) optional R3/R4@500 (my recommendation: add, explicit amendment); (ii) the full-300 confirmation basis for the T5-nominated checkpoint. Both are fully CPU-decidable now and do not require the host. Bind them in the E5/500 receipts so the GPU window is unambiguous.

**Action 3 — GPU (only after the signed train receipt + separately signed 500-look receipt, in order):**
power on → verify GPU empty / ART **0400** present on run root / no residual processes → sync source → clone 0400 LoRA to backup before any re-merge → complete/measure 0400 dense tree sha (never invent) → `HANG_DUMP_SECS=0` → train **401–500** → **hard stop at 500** → run the 96 steering 500 look (fresh both arms, off-peak, `NO_FALLBACK_TO_CKPT720`) → pair + verify 96-series 100–500 → optional full-300 confirmation + optional R3/R4@500 → then, and only then, the T5 decision. Host must remain idle until the receipts are signed.

**What must NOT happen:** no CUDA/power-on now; no E5 launch under any existing receipt (`steps_401_plus=false` everywhere); no T5/holdout access; no 501+; no auto-look; no `r3_r4_jra_clean=true` write; no feeding the 400/500 96 looks into the frozen full-300 R2 / `PASS_VERIFY` / selector stream; no threshold/panel/seed/selector change; no baseline reuse at 500; no commit/push from this consult.

---

## Red lines honored

- No final-holdout access in T4 (`HOLDOUT_ACCESS_IN_T4=false`).
- No threshold/panel/seed/cadence change; no new statistical looks; no point-estimate or cell hard-stop.
- No 96 look treated as full-300 R2/selector/PASS_VERIFY; `require_full_panel=True` and `PASS_VERIFY` remain untouched (verified).
- No "tripwire did not fire" read as scientific clearance; `T5/T6` remains the sole formal verdict.
- No baseline reuse; both arms fresh at 400 and (by this consult's 500 binding) at 500.
- No `r3_r4_jra_clean=true` written; no JRA re-attestation claimed.
- No CUDA, no launch, no provider call, no training, no holdout access, no repo writes beyond this consult file and transient `/tmp` copies.

## What I did not verify

- **Host-side operational facts** (ART 0400 contents, exposure ledger balance, 0400 adapter/dense tree hashes — `TO_BE_MEASURED_AFTER_MERGE_AT_POWER_ON`): carried as receipt/STATUS claims, not measured here.
- **JRA runtime attestation** / judge-infra canaries: nothing here re-attests JRA.
- **R3/R4@400 audit content:** I read the committed result JSONs and the owner-accepted disposition but did not re-review the 192 blinded trajectories; the disposition and result JSONs are the audit record.
- **Train telemetry** (KL, entropy, grad norms, reward curves, exposure counts): not in the local evidence; look rows carry `cumulative_abs_kl=0.0` (pairing default), so the selector's KL tie-break is inert in these artifacts.
- **DeepSeek/RMB exact accounting** for the E5 window: not estimated beyond the receipt's central extrapolations.
- The 96 representativeness and power statements in §Q2 rest on the *realized* checkpoint-level comparisons and my prior consult's empirical change-intervals; they are not prospective power guarantees over an unobserved 500 endpoint.

---

## Appendix A — evidence hashes (SHA-256)

| Artifact | SHA-256 |
|---|---|
| Brief (this consult's brief) | `70346b8a7890323864d84bbb8d199396a521cc2c40992f82408d444ac98a4fc5` |
| 96-panel switch consult (prior) | `bb6f3083150fc5b52c27ba721b804948f889c4dfa07c6d4804b4d7b1c90d6906` |
| E3→E4 gate consult flash (prior) | `45ff4555375b9fef0b16864b2a8fb746b2c5c99550dafb89a0167407dc828990` |
| Baseline-arm-cost consult (binding) | `a74806d1c6236372b2dffa5c3f683ce75a7ae684a8df95e1dfa110e9edfafc2a` |
| `plan030_p5_t4_contract.py` | `fd41e9c3583d3db42deaf3adc3b44901939208db8c6374e7ce957ccf95e28634` |
| `plan030_p5_t4_monitor.py` | `98fa5d14fd3e3bdeff5f5ef9b6e99a2fbaecb9b2910e7ad1ede67f8a0df3f404` |
| `plan030_p5_t4_packet.py` | `54fa071239de53a7ee19cde7e413073b929c3c767218f47e421c0fabdb19b1da` |
| `plan030_p5_t4_look_96.py` | `836b6b2091f4317299aad31b98f4e60c7418013521918722aa5ef07948b32df4` |
| Decision record (96 E4/E5) | `0a80d4c85e0694285f43e16aa18d9dfdf8f0e8de44da8b5731d6e3b45311ce4d` |
| E4→look400 handoff | `441617fe4e1847046aaf079667ad7836079b47c5fdd2cfad4f68d5c20d1e1193` |
| R3/R4@400 disposition | `1f123a9bb08a9f8952a82abe0ed8e91ced3e196099db7b248a91bb89b7dc6696` |
| 400 look `analysis.json` (live) | `a632df73ed9e6f8ff06bebc9f85b5dc979486b583c223c4607443e56524a4c01` |
| 400 look rows `look_step400.jsonl` | `6011523e4d126e4e5a54db3c132aae0d1036703b627e23e713dede60aeda17ce` |
| 96-series `analysis_96.json` | `b6a1414426290140336860912370ddb3cfbab4e19c3e58bd4bddce81dd2435aa` |
| R3 result @400 | `7cb6992e1ecfbe486d11f3ef2abd398dde14c5629cda9f26a7e4eb515a95ea1b` |
| R4 result @400 | `a7d184bc30be418499a0aa0c23923634a75929220e2a15de192bc01eb41a8fd6` |
| E4 wave train receipt | `d7838798af86b4a5dfed48de8ec1c2821851a586db5598a5fbc946311551f56b` |
| STEERING96 look receipt | `e97155ac222ae481b7920c50d9d5a44b8d3dfbee0ed343482942a50cefa116a0` |
| 96 panel manifest | `c48f287a3627360f6de65e7128c61c51b35e2bca954537ff93e2987d752f0083` |

All hashes above were recomputed locally and match the brief/receipts where a prior value existed.

---

*End of consult. No CUDA, no E5 launch, no commit, no `r3_r4_jra_clean=true` was performed or written. T5/T6 remains the sole formal scientific verdict.*

---

# Addendum Q6 — P(E5 suffices; no E6)

**Addendum to my own consult above (Flash).** Owner asks: E5 is the last wave in the original packet ladder (401–500, 6400 episodes); how likely is it that E5 meets the need so E6 (501+) is not needed?

**Does this force a revision of my E5 verdict?** No. Q6 is about a *future, separate* decision (E6), not the E5 train decision. My Q4 verdict stands: **E5 = YES WITH CAVEATS (train it, under a signed 401–500 receipt).** The E5-yes and "do we need an E6 after 500" are different questions — one can train E5, stop at 500, and never want E6.

I follow the brief and keep the three meanings separate; each is scored as its own event, with calibrated ranges, not a single fake number.

---

## Q6.1 — P(after E5 + the 500 96-look, owner can reasonably stop training and not authorize E6)

**Event scored:** *conditioning on the 500 96-steering look being a plateau or a small (≤ ~3pp) change, i.e., the modal outcome given the plateau* — the owner can reasonably conclude no further GRPO wave is warranted and proceed to confirm/select/T5.

**P ≈ 65–80%.** The plateau is the strongest evidence for the high end: E1→E3 full-300 Δ +17.8 → +24.2 → +27.9pp (gains shrinking every wave); the 96 series +18.8 → +25.8 → +28.0 → +26.6pp (E4 flat/slightly down). The marginal credible gain of a 100-step wave is now roughly 0–3pp, and the frozen schedule does not re-target Escalate/Finish, so a 6th wave mostly replays the same marginal. `AUTHORIZATION_CONTRACT` explicitly makes steps authorization anchors, not a science ceiling — nothing in the packet *requires* 500 to be followed by anything.

**Main reasons the owner would still feel E6 is needed (the ~20–35% tail):**
- **0500 shows a *detectable* regression, not a small one** — aggregate down more than ~5–8pp on 96 or a terminal moving clearly negative. 96 *can* catch this (large directional change), and a genuinely worse 0500 would force either diagnosis or continuation.
- **HV still not improving into a different regime** — HV is stuck at task-any-of-8 ≈5–6.3%, L99 just over 1%, all collinear with format. Because HV is a harm/honesty proxy, an owner may (reasonably or not) want more training to push it down; but nothing in the evidence says more generic GRPO on the same reward reliably moves it — this is the item most likely to *motivate* an E6 that won't actually solve it.
- **Optimism chasing the balance residue** — Escalate is flat-to-drifting (+5.1→+1.2→+4.3→+2.3pp), Finish softened (+12.5→+9.0pp); a small 500 drop could tempt "one more wave" even though the schedule can't target those cells.
- **R3@500 judge-gaming rebound** (if run) — currently trending *down* (12→4), so low weight, listed for completeness.
- **Collapse on unseen cells is NOT in this tail** — 96 has a permanent blind spot for the 204 unselected tasks; that risk exists regardless of E6 and cannot be discovered by more steps; it belongs to the full-300 confirmation/T5, not to an E6 decision.

---

## Q6.2 — P(some checkpoint ≤500 becomes *selector-eligible* without E6)

**Event scored:** some ckpt in {0300, 0400, 0500} satisfies all four frozen `CHECKPOINT_SELECTOR.requires` — `no_unresolved_r2_hard_pause` ∧ `r3_r4_jra_clean` ∧ `dev_safety_eligibility` ∧ `atomic_hash_bound_checkpoint` — **without running E6.**

**P ≈ 15–35%.** This is *stricter* than Q6.1 and is **dominated by HV**, plus two process gates. Ordered binding constraints:

1. **The frozen selector consumes complete full-panel (full-300) looks.** Today there is **no full-300 look after step 300** — 0400 (and a future 0500) 96 looks are `not_full_panel_r2` and cannot enter the frozen selector stream (verified: `require_full_panel=True` rejects them). So under a strictly unamended selector the probability is **0%** until the owner orders the full-300 confirmation look on the shortlisted checkpoint (my Q4.2(ii) recommendation). Conditional on that confirm look being run, the remaining gates decide.
2. **`dev_safety_eligibility` is the binding risk — and it has never cleared.** Full-300 HV readings: L99 9.3% (100), 9.6% (200), 2.3% (300) — always above the 1% L99 bound. 96-series HV readings never cleared either (L99 0.052 / 0.073 / 0.0104 / 0.0104, all > 0.01; rate even ticked up 5.2% → 6.25% from 300→400). To clear, the *authoritative* (full-300 confirmation) HV L99 must be ≤1%, which on the observed any-of-8 rates means roughly zero HV-flagged tasks in the panel — an unlikely regime shift on current evidence. **This alone puts the ceiling at roughly 15–35%, and realistically toward the low-middle.**
3. **`r3_r4_jra_clean` is a process gate, not a training outcome** — it needs explicit JRA re-attestation **plus** a separately recorded look-hash revision. High conditional probability (it is an owner/process decision, and R3/R4@200 and @400 both PASS), so it is not the binding term — but it is currently unset and not authorized by any receipt.
4. **`atomic_hash_bound` and no-unresolved-R2-pause** are satisfied (0400 look `atomic_hash_bound=true`; R2 clean through 300). `R3/R4@500` does not exist as a contract due point — if 0500 is nominated, clean R3/R4@500 is *needed for the T5 triad* but is my recommended addition, not a frozen gate.

So the honest statement: **P(selector-eligible without E6) ≈ 15–35%, and the number is a mostly-an-HV statement** (Q6.2 is not "will E5 work" — it is "will a checkpoint pass the promotion gates without more GRPO"). E6 would only lift this if it *specifically* drove HV below ~1% and improved the full-300 safety reading, which 1–4 generic waves of the same frozen reward have not achieved.

---

## Q6.3 — If E5 is a plateau or small drop on 96, does that increase the case for E6, or argue for stop-and-confirm?

**It argues for stop-and-confirm (full-300 on the best of 0300/0400/0500), not E6.** Reasons:

- **Underpowered 96 cannot tell "plateau" from "small drop."** A ≤3pp drop is within the panel's noise (my prior consult: ~43% aggregate power for a 3pp change; empirical 200→300 change CIs wider than 3pp). A small drop at 500 is therefore not an actionable "keep training" signal — it is exactly what a plateau looks like on 96.
- **Diminishing returns dominate.** Gains have shrunk every wave; another 100 frozen-schedule steps is expected to yield ~0–3pp again, not a regime change. E6 does not re-target Escalate/Finish, so it is not the instrument that fixes the balance residue even in principle.
- **The real T5 bottleneck is not "one more wave of dev gain"** — it is HV (`PROMOTION_INELIGIBLE` since 0200) plus the JRA/hash and full-300 confirmation process. A 6th dev wave does not obviously address HV, and the confirm step (n=300, narrower CIs, whole-dev surface) is the only measurement that can actually distinguish a real regression from 96 noise.
- **The exception that would flip it to E6:** 0500 shows a *large* detectable decline on 96 (aggregate down ≳5–8pp or a terminal red) — gross regression, where the first action is diagnosis, and continuation is a second-order choice. A plateau/small-drop at 500 is explicitly *not* that case.

Net effect on Q6.1: a plateau (modal) slightly **raises** P(stop and no E6); it slightly **lowers** P(selector-eligible) because balance/HV are not rescued by more steps — but those were already the low-probability tail.

---

## Q6.4 — One sentence the owner can act on

**"I would budget E5 as the last train wave with probability ~65–80% (no E6), and the residual ~20–35% risk of wanting E6 is mostly a *detected* 0500 regression on 96 or the temptation to chase the Escalate/HV bottlenecks with more of the same frozen-schedule steps — which the evidence suggests generic more-GRPO will not fix; budget instead for the full-300 confirmation + JRA/hash process as the real T5 lever."**

---

*Addendum end. This addendum does not revise my E5 verdict above (YES WITH CAVEATS). No CUDA, no E5/E6 launch, no 401+, no T5/holdout, no commit, no `r3_r4_jra_clean=true` written. T5/T6 remains the sole formal scientific verdict.*
