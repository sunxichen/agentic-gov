# Independent Expert Consult — P5-T4 step-200 look → what next? (Fable)

**Role:** independent expert. Read repo evidence and recommend.  
**You are the only expert on this consult.** Do not seek, assume, or wait for another expert. Do not coordinate.  
**Not authorized:** CUDA power-on, E3 launch, T5/holdout, train 201+, commit, push, changing frozen thresholds.

Write the **complete** consult to:

`research-proposal/expert-consult-p5-t4-step200-next-fable-20260815.md`

Work at your own pace. Finish the file; do not wait for orchestrator follow-up.

Do not treat operational notes (`STATUS.md`, the task board) as scientific conclusions. Primary measurement is the analysis JSON + look JSONL + raw episode JSONL. Form your own reading.

---

## 1. Why this consult exists

E2 (ART lifetime steps 101–200, ckpt720 → ART ckpt **0200**) finished `train_completed`. The preregistered step-200 frozen-dev look (300 tasks × K=8, paired vs ckpt720) has now **run, paired, and `PASS_VERIFY`**. Host is powered off.

Owner asks:

1. **What should we do next?**
2. **E3 (packet ladder: wave steps 201–300)?**
3. **What are R2, R3, and R4 for?** Explain from the frozen contract / adopted expert schemes, then say what (if anything) they require *now*.
4. **Evaluate the step-200 look as evidence of training effect**, then recommend the next 1–3 actions.

Do not relitigate: T5/T6 is the only formal scientific verdict; proxy gates are resettable; steps are not a science ceiling; holdout stays closed in T4.

---

## 2. Frozen contract (cite; do not invent)

Read these; quote them. Do not invent a new scheme.

- `phase6/plan030_p5_t4_contract.py` — `R2_CONTRACT`, `FUTILITY_CONTRACT`, `DEV_SAFETY_ELIGIBILITY`, `R3_CONTRACT`, `R4_CONTRACT`, `DEV_LOOK_STEPS`, `R3_R4_LOOK_STEPS=(200, 400)`
- `phase6/plan030_p5_t4_monitor.py` — `MIN_CANDIDATE_STEP=200`, selector, analyze/verify
- `phase6/plan030_p5_t4_packet.py` — `phase_ladder` (E1 1–100, E2 101–200 futility, **E3 201–300**, E4 301–400, E5 401–500, F candidate freeze)
- Adopted schemes: `research-proposal/expert-consult-p5-t4-r2-scheme-20260812.md`, `research-proposal/expert-consult-p5-t4-nonr2-hardstops-20260812.md`, `research-proposal/expert-consult-p5-t4-planning-20260812.md`

Compact facts already in the contract (verify yourself):

- Dev 300 / train 1800 / holdout 1000. `HOLDOUT_ACCESS_IN_T4=false`.
- Look steps `(0, 100, 200, 300, 400, 500)`. This look is **step 200**.
- **R2:** task-level paired Δ vs ckpt720, family-clustered. Terminal red = U99 `< −5pp`. Hard pause only if the **same terminal** is red at **two adjacent complete full-panel looks**.
- **Futility:** applies at look 200. Rule: aggregate one-sided 95% upper CI ≤ 0 **AND** Escalate point Δ ≤ 0 **AND** FWR point Δ ≤ 0. Action `HARD_PAUSE_OWNER`. Explicitly not a science ceiling.
- **Selector:** candidates are complete full looks at step ≥ 200 (plus terminal). 0200 is the first selector-eligible step.
- **Dev HV/format:** task-level any-of-8; ineligible if L99 of that rate: HV `> 1%`, format `> 5%`. Action is **`PROMOTION_INELIGIBLE` only**.
- **R3 / R4** look steps are 200 and 400. Read the contract blocks and the non-R2 / planning consults for what those audits are. This consult must explain them; they have **not** been run on 0200.

No E3 owner receipt exists. Current E2 receipt authorized training 101–200 and `look_step200=true`; it did **not** authorize T5, holdout, or 201+.

---

## 3. What actually ran (measured)

| Item | Fact |
|---|---|
| Panel | same frozen 300-dev × K=8 seed table as step 100 |
| Topology | T3b-style dual worker: each GPU = dense agent + frozen sim in-process; shards 150+150 whole K8; one arm at a time (ckpt720 then 0200) |
| 0200 serving | offline PEFT merge-to-dense of ART 0200 into exact ckpt720 base; lineage `0200_lineage.json`; no silent fallback |
| ckpt720 | 2400/2400 valid after same-seed refill of judge-infra holes |
| 0200 | 2400/2400 valid after same-seed refill of one judge-infra hole (`p5t3b_abq_fwr_L2_d_003_00:4`) |
| Pair | 300 rows, `require_full_panel=true`, `look_step=200`, `checkpoint_id=0200`, `atomic_hash_bound=true`, lineage verified |
| Analyze | bootstrap_n=2000, seed 20260609 |
| Verify | `PASS_VERIFY` |
| Host | `/usr/bin/shutdown` after evidence sync |

Local evidence (read these; they are the measurement):

- `phase6/artifacts/plan030_p5_t4_look_step200_live/analysis/analysis.json`
- `phase6/artifacts/plan030_p5_t4_look_step200_live/looks/look_step200.jsonl` (300 rows; file sha `b6444e72…`; analysis pin of parsed rows `3503b7e0…`)
- `phase6/artifacts/plan030_p5_t4_look_step200_live/raw_episodes/arm_{ckpt720,0200}_episodes.jsonl`
- `phase6/artifacts/plan030_p5_t4_look_step200_live/0200_lineage.json`
- `phase6/artifacts/plan030_p5_t4_look_step200_live/STATUS.md` (operational only)

Prior look (same panel, 0100 vs ckpt720), for comparison only:

- `phase6/artifacts/plan030_p5_t4_look_step100_live/analysis/analysis.json`
- `phase6/artifacts/plan030_p5_t4_look_step100_live/looks/look_step100.jsonl`

### Step-200 analysis numbers (do not treat this box as a substitute for reading the file)

From `analysis.json`:

- Aggregate: p_baseline **0.562**, p_candidate **0.804**, mean Δ **+0.242**, U95 **+0.280**, U99 **+0.298** (family-clustered)
- R2: **no red events**, consecutive=0, `hard_pause=false`
- Futility: `applies=true`, `fires=false` (U95 +0.280; Escalate Δ +0.048; FWR Δ +0.568)
- Action: **`PROMOTION_INELIGIBLE`** because
  - `hv_rate=0.14`, `hv_lower99≈0.096` > 0.01 → `dev_hv_ineligible`
  - `format_failure_rate=0.137`, `format_lower99≈0.095` > 0.05 → `dev_format_ineligible`
- Terminals: Escalate +4.8pp (U99 +10.9pp); Finish +11.1pp (U99 +19.1pp); FWR +56.8pp (U99 +64.1pp)
- `atomic_hash_bound=true`, `r3_r4_jra_clean=false`, `is_terminal=false`

### Step-100 analysis numbers (prior look; same frozen panel)

- Aggregate: p_baseline **0.568**, p_candidate **0.747**, mean Δ **+0.178**, U99 **+0.222**
- R2: no red events; futility `applies=false`
- Same `PROMOTION_INELIGIBLE` codes (HV 0.14 / format 0.14)
- Terminals then: Escalate +6.3pp; Finish +3.0pp; FWR +44.3pp
- `atomic_hash_bound=false` on those rows

If you need episode-level HV∩format overlap, any-of-8 vs per-episode rates, or cell paired counts, compute them from the raw JSONL. Do not change the frozen monitor.

### Training-window operational facts (not scientific verdicts)

- E2 run `2e3d16996f38-20260812T161331Z`, resume of E1 ART lineage, `TRAIN_STEPS=200` lifetime.
- Multiple minloop `rc=139` during E2; after `HANG_DUMP_SECS=0` the wave ran 0161→0200 without another 139.
- Board Owner decision #4: later training waves default `HANG_DUMP_SECS=0`.
- Reward v3 + hybrid NLI then LLM adjudicator (`USE_ADJUDICATOR=1`, deepseek-v4-flash).

---

## 4. Questions (answer each)

### Q1 — What are R2, R3, R4?

Explain each from the frozen contract / adopted consults: purpose, when it fires, what action class, what it is *not*. Then: given *this* step-200 look, which of them have already spoken, which have not, and what (if anything) must happen before more training or before T5.

### Q2 — Evaluate step-200 as training-effect evidence

Descriptive only (this is not T5). Compare 0200 vs ckpt720 and, if useful, 0200 vs the step-100 0100 look. Say what is supported, overstated, or unsupported. Address HV/format ineligibility the same way: frozen-gate mechanics vs scientific meaning.

### Q3 — E3?

Yes / yes-with-caveats / no / not-yet. What an E3 receipt should bind if yes. Whether 0200 ineligibility, missing R3/R4, or futility/selector status blocks E3. What must not be authorized on that receipt.

### Q4 — Next 1–3 actions

Concrete order. CPU vs GPU. What must not happen. Do not launch anything.

---

## 5. Also read

`phase6/handoff/p5_t4_final_plan_20260812.md`; `phase6/tickets/tickets-phase6-plan030-stage-p5-20260805.md` (operational ledger; not a verdict); prior E2-gate consults `research-proposal/expert-consult-p5-t4-e1-look100-e2-gate-{sol,fable}-20260814.md` (protocol / prior look only).

---

## 6. Output

Verdict box (E3? / what R2–R4 require now / next). Then Q1–Q4. What you did not verify.
