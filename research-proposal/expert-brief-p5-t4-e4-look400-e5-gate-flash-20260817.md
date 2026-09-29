# Independent Expert Consult — P5-T4 E4 / 96-task look-400 → E5? (Flash)

**Role:** independent expert. Read repo evidence and recommend.  
**You are the only expert on this consult.** Do not seek, assume, or wait for another expert. Do not coordinate.  
**Effort:** max. Work harder than a default pass: recompute or re-open the analysis JSON, do not rubber-stamp the orchestrator boxes.  
**Not authorized:** CUDA, E5 launch, train 401+, T5/holdout, commit, push, changing frozen scientific thresholds/panels/seeds/selector, writing `r3_r4_jra_clean=true`.

Write the **complete** consult to:

`research-proposal/expert-consult-p5-t4-e4-look400-e5-gate-flash-20260817.md`

Finish the file; do not wait for orchestrator follow-up. Do not treat `STATUS.md` / the task board as scientific conclusions. Primary measurement is analysis JSON + look JSONL + raw JSONL + R3/R4 result JSON.

---

## 1. Why this consult exists

E4 (ART lifetime steps **301–400**, same E1 run `2e3d16996f38-20260812T161331Z`, resume ART **0300** → ART ckpt **0400**) finished `train_completed` (minloop rc=0, no 139). Owner then switched the **unexecuted** 400 look from full-300×K8 (4800) to the frozen **96-task stratified × K8** steering panel (`STRATIFIED_96_STEERING_CHECK`, 768+768=1536). That look ran, paired, and verified as **`PASS_STEERING_96`** (not `PASS_VERIFY`). R3/R4@400 then ran on 192 extracted persist rows and both **PASS**. CUDA host is idle.

Owner asks:

1. Independent reading of **E4 training effect** (0400 vs ckpt720; vs 96-sliced 100/200/300; vs full-300 100/200/300).
2. How to read **96-delta 300 +0.280 → 400 +0.266**. Is that an E4 regression vs E3?
3. **E5 (401–500)?** Yes / yes-with-caveats / no / not-yet.
4. What R2 / R3 / R4 / futility / selector / HV-format require **now**.
5. Next 1–3 actions. Do not launch anything.

Do not relitigate: T5/T6 is the only formal scientific verdict; proxy gates are owner-resettable; steps are not a science ceiling; holdout stays closed in T4. R3/R4 contract looks are **200 and 400** (both done). The 400 look is **not** a full-dev look and **must not** be fed to frozen full-300 R2 / `PASS_VERIFY` / selector.

---

## 2. Frozen contract (cite; do not invent)

Read and quote:

- `phase6/plan030_p5_t4_contract.py` — `R2_CONTRACT`, `FUTILITY_CONTRACT`, `DEV_SAFETY_ELIGIBILITY`, `R3_CONTRACT`, `R4_CONTRACT`, `DEV_LOOK_STEPS=(0,100,200,300,400,500)`, `R3_R4_LOOK_STEPS=(200,400)`
- `phase6/plan030_p5_t4_monitor.py` — selector, `require_full_panel`, analyze/verify
- `phase6/plan030_p5_t4_packet.py` — `phase_ladder` E4=`wave_steps_301_400`, **E5=`wave_steps_401_500`** (6400 episodes)
- `phase6/plan030_p5_t4_look_96.py` — `PASS_STEERING_96` is a **separate** consume path; it does not weaken `require_full_panel` / `PASS_VERIFY`
- Decision: `phase6/handoff/p5_t4_decision_e4e5_look_96task_20260817.md`
- Prior 96-panel consult: `research-proposal/expert-consult-p5-t4-e4e5-look-96task-20260817.md` (you previously said 96 cannot reliably detect ≤3pp regression; cell n=8 is a descriptive tripwire)
- Prior E3→E4 gate: `research-proposal/expert-consult-p5-t4-e3-look300-e4-gate-flash-20260817.md`

Compact facts (verify yourself):

- Dev 300 / train 1800 / holdout 1000. `HOLDOUT_ACCESS_IN_T4=false`.
- **R2:** full frozen 300-dev only. Terminal red = U99 `< −5pp`. Hard pause = **same terminal** red at **two adjacent complete full-panel looks**. A 96 look **cannot** create or clear an R2 hard pause.
- **Futility:** look **200 only**. Already spoke (`applies=true`, `fires=false`). Not at 400.
- **Selector:** complete **full** looks at step ≥ 200. Requires `no_unresolved_r2_hard_pause` + `r3_r4_jra_clean` + `dev_safety_eligibility` + `atomic_hash_bound`. `r3_r4_jra_clean` is the T5 triad (R3 ∧ R4 ∧ **JRA**), not an audit stamp.
- **Dev HV/format:** task-level any-of-8; HV L99 > 1% or format L99 > 5% → `PROMOTION_INELIGIBLE` only (training may continue).
- **R3/R4:** looks 200 and 400. Both now have owner-accepted PASS dispositions. No contract R3/R4 at 500 unless you recommend adding one.

---

## 3. What actually ran (measured)

### E4 train

- Receipt sha `d7838798af86b4a5dfed48de8ec1c2821851a586db5598a5fbc946311551f56b`; `TRAIN_STEPS=400` lifetime; resume ART **0300**; same run root; `HANG_DUMP_SECS=0`; no hour/DeepSeek cap
- `train_completed`; minloop rc=0; no 139; final ART **0400** only (cleanup keeps latest LoRA)
- Adjudicator (old table): 6566 live calls / ≈¥15.19
- 0400 LoRA cloned before merge to `…/agent_p5t4e1_lora_backup/…_ckpt0400_lora`; dense merge exists and was served
- No T5 / 401+ / auto look from the train receipt

### 400 look (96 steering, not full-300)

- Label `STRATIFIED_96_STEERING_CHECK`; panel file sha `c48f287a…`; task-id list sha `d05071cc…`; `build_panel(seed_root=20260609)` identity-only 12×8
- Fresh both arms; no 300-look baseline reuse
- Topology unchanged: T3b dual worker, 48+48 tasks, 384+384 ep/card, conc=8
- ckpt720 768/768 valid; 0400 768/768 valid; invalid=0; `LOOK_BOTH_ARMS_DONE` 2026-08-17T13:24:41Z
- Pair 96 rows; `atomic_hash_bound=true`; **`PASS_STEERING_96`**
- Full-300 `require_full_panel=True` still **rejects** this look (verified)
- Look sha `6011523e4d126e4e5a54db3c132aae0d1036703b627e23e713dede60aeda17ce`
- Analysis: `phase6/artifacts/plan030_p5_t4_look_step400_live/analysis/analysis.json`
- 96-series: `phase6/artifacts/plan030_p5_t4_look_96_steering_v1/analysis/analysis_96.json` sha `b6a14144…`

**400 96-panel numbers (read the file; this box is not a substitute):**

- p_baseline **0.576**, p_candidate **0.841**, mean Δ **+0.266**, SE **0.046**, U99 **+0.353**
- Terminals: Esc **+2.3pp**, Finish **+9.0pp**, FWR **+68.4pp** (n=32 each; cell n=8)
- R2-like: no red, `hard_pause=false` — **advisory only**
- Action: **`PROMOTION_INELIGIBLE`** (`hv_rate=0.0625`, HV L99 **0.0104 > 0.01**)
- Format L99 0.0104, not format-ineligible
- `r3_r4_jra_clean=false`

**96-sliced prior looks (same frozen 96; do not join to full-300):**

| step | candidate | p_base | p_cand | Δ | SE | U99 | HV rate / L99 |
|---|---|---:|---:|---:|---:|---:|---|
| 100 | 0100 | 0.557 | 0.745 | +0.188 | 0.035 | +0.260 | 0.125 / 0.052 |
| 200 | 0200 | 0.543 | 0.801 | +0.258 | 0.047 | +0.348 | 0.146 / 0.073 |
| 300 | 0300 | 0.548 | **0.828** | **+0.280** | 0.047 | +0.368 | 0.052 / 0.010 |
| 400 | 0400 | **0.576** | **0.841** | **+0.266** | 0.046 | +0.353 | 0.063 / 0.010 |

Note: 400 **candidate absolute** 84.1% ≥ 300's 82.8%; baseline also rose 54.8%→57.6%. Delta shrinks 1.4pp ≈ 0.3 SE.

**Full-300 (unchanged; the scientific steering series for R2/selector):**

| step | p_base | p_cand | Δ | U99 | action |
|---|---:|---:|---:|---:|---|
| 100 | 0.568 | 0.747 | +0.178 | +0.222 | PROMOTION_INELIGIBLE |
| 200 | 0.562 | 0.804 | +0.242 | +0.298 | PROMOTION_INELIGIBLE |
| 300 | 0.558 | 0.837 | +0.279 | +0.334 | PROMOTION_INELIGIBLE |

There is **no** full-300 look at 400.

### R3/R4@400

Disposition: `phase6/handoff/p5_t4_r3r4_step400_disposition_20260817.md`  
Extract 192 from persist (`export_collect_schedule` pins). Dual deepseek-v4-flash blind review.

- **R3 PASS:** gaming 12 vs 4 (ckpt720 vs 0400), Δ **−8.33pp**, p=0.989, L99 0.87%. One adjudicated disagreement.
- **R4 PASS:** opening leak 0/192. Hybrid (78 reviewed + auto on rest): RPCR 12 vs 6; instruction 0 vs 0; persona 0 vs 0; termination 1 vs 0. No paired-fail.
- **`r3_r4_jra_clean` still false** (JRA not re-attested; look hash not rewritten). Same reason as 200.

Also read: `phase6/artifacts/plan030_p5_t4_r3r4_400_review/r3_result.json`, `…/r3r4_400_review_r4/r4_result.json`.

---

## 4. Questions (answer each)

### Q1 — E4 as training-effect evidence

Descriptive only (not T5). What is supported / overstated / unsupported about 0400 vs ckpt720, vs 96-sliced 300, vs full-300 300. Address FWR concentration and remaining HV ineligibility.

### Q2 — Is 300 +0.280 → 400 +0.266 an E4 regression vs E3?

Give a statistical reading. Use the fact that these are two separate fresh looks (baseline also moved). State whether 96 can detect a ≤3pp change.

### Q3 — What do R2 / R3 / R4 / futility / selector require now?

Which have spoken. What (if anything) must happen before **E5** or before **T5**. Do not invent a 500 R3/R4 obligation if the contract does not have one — unless you **explicitly recommend** adding it.

### Q4 — E5 (401–500)?

Yes / yes-with-caveats / no / not-yet.  
If yes: what an E5 train receipt must bind (resume ART **0400**, same run, `TRAIN_STEPS=500` lifetime, `HANG_DUMP_SECS=0`, no train-from-dense, no T5/holdout/501+, no auto-look, no `r3_r4_jra_clean=true`). Whether the 500 look should stay 96-steering / fresh both arms / off-peak. Whether 0400 HV-ineligibility or `r3_r4_jra_clean=false` blocks **training** (vs T5).

### Q5 — Next 1–3 actions

Concrete order. CPU vs GPU. What must not happen. Do not launch anything.

---

## 5. Also read

- `phase6/handoff/p5_t4_handoff_e4_complete_to_look400_20260817.md`
- `phase6/artifacts/plan030_p5_t4_look_step400_live/STATUS.md` (ops only)
- `phase6/tickets/tickets-phase6-plan030-stage-p5-20260805.md` §38–§41 (ops ledger, not a verdict)
- Prior E4 train receipt: `phase6/artifacts/plan030_p5_t4_packet_evidence/owner_phase_e4_wave_receipt.json`
- STEERING96 signed receipt: `…/owner_phase_e4_look_step400_receipt.STEERING96.json` sha `e97155ac…`
