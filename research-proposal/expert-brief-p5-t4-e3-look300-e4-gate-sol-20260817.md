# Independent Expert Consult — P5-T4 E3 / step-300 look → E4? (Sol)

**Role:** independent expert. Read repo evidence and recommend.  
**You are the only expert on this consult.** Do not seek, assume, or wait for another expert. Do not coordinate.  
**Not authorized:** CUDA power-on, E4 launch, T5/holdout, train 301+, commit, push, changing frozen thresholds, writing `r3_r4_jra_clean=true`.

Write the **complete** consult to:

`research-proposal/expert-consult-p5-t4-e3-look300-e4-gate-sol-20260817.md`

Work at your own pace. Finish the file; do not wait for orchestrator follow-up.

Do not treat operational notes (`STATUS.md`, the task board) as scientific conclusions. Primary measurement is the analysis JSON + look JSONL + raw episode JSONL (+ trajectories if you need dialogue). Form your own reading.

---

## 1. Why this consult exists

E3 (ART lifetime steps 201–300, same E1 run, resume ART **0200** → ART ckpt **0300**) finished `train_completed` (minloop rc=0). The preregistered step-300 frozen-dev look (300 tasks × K=8, paired vs ckpt720) has now **run, paired, and `PASS_VERIFY`**. CUDA host was shut down after evidence sync (2026-08-17T03:00Z). Next owner question is **whether to enter E4 (packet ladder: wave steps 301–400)**.

Owner asks:

1. **Independent analysis of E3 training effect** (0300 vs ckpt720, and vs E1/E2 looks).
2. **E4 (301–400)?** Yes / yes-with-caveats / no / not-yet.
3. What R2 / R3 / R4 / futility / selector / HV-format eligibility require **now**.
4. Next 1–3 actions. Do not launch anything.

Do not relitigate: T5/T6 is the only formal scientific verdict; proxy gates are resettable; steps are not a science ceiling; holdout stays closed in T4. R3/R4 next **preregistered** look is **400**, not 300.

---

## 2. Frozen contract (cite; do not invent)

Read these; quote them. Do not invent a new scheme.

- `phase6/plan030_p5_t4_contract.py` — `R2_CONTRACT`, `FUTILITY_CONTRACT`, `DEV_SAFETY_ELIGIBILITY`, `R3_CONTRACT`, `R4_CONTRACT`, `DEV_LOOK_STEPS`, `R3_R4_LOOK_STEPS=(200, 400)`
- `phase6/plan030_p5_t4_monitor.py` — `MIN_CANDIDATE_STEP=200`, selector, analyze/verify
- `phase6/plan030_p5_t4_packet.py` — `phase_ladder` (E3 201–300, **E4 301–400**, E5 401–500, F candidate freeze)
- Adopted schemes: `research-proposal/expert-consult-p5-t4-r2-scheme-20260812.md`, `research-proposal/expert-consult-p5-t4-nonr2-hardstops-20260812.md`, `research-proposal/expert-consult-p5-t4-planning-20260812.md`

Compact facts already in the contract (verify yourself):

- Dev 300 / train 1800 / holdout 1000. `HOLDOUT_ACCESS_IN_T4=false`.
- Look steps `(0, 100, 200, 300, 400, 500)`. This look is **step 300**.
- **R2:** task-level paired Δ vs ckpt720, family-clustered. Terminal red = U99 `< −5pp`. Hard pause only if the **same terminal** is red at **two adjacent complete full-panel looks**.
- **Futility:** applies at look **200 only**. Not a science ceiling. It already spoke at 200 (`applies=true`, `fires=false`).
- **Selector:** candidates are complete full looks at step ≥ 200 (plus terminal).
- **Dev HV/format:** task-level any-of-8; ineligible if L99 of that rate: HV `> 1%`, format `> 5%`. Action is **`PROMOTION_INELIGIBLE` only** (training may continue).
- **R3 / R4** look steps are **200 and 400**. Step-200 R3 and R4 **did run** and owner accepted PASS (see disposition). They are **not** due at 300.

No E4 owner receipt exists. The E3 receipt authorized training 201–300 and `look_step300=true`; it did **not** authorize T5, holdout, or 301+.

---

## 3. What actually ran (measured)

| Item | Fact |
|---|---|
| Panel | same frozen 300-dev × K=8 seed table as steps 100 and 200 |
| Topology | T3b-style dual worker: each GPU = dense agent + frozen sim in-process; shards 150+150 whole K8; one arm at a time (ckpt720 then 0300) |
| 0300 serving | offline PEFT merge-to-dense of ART 0300 into exact ckpt720 base; lineage `0300_lineage.json`; no silent fallback |
| Train | ART dedicated, same E1 run root `2e3d16996f38-20260812T161331Z`, resume 0200, `TRAIN_STEPS=300` lifetime, `HANG_DUMP_SECS=0` |
| ckpt720 | 2400/2400 valid after same-seed refill of 2 judge-infra holes |
| 0300 | 2400/2400 valid after same-seed GPU refill of 149 first-pass judge-infra holes (DeepSeek arrears, then recharge) |
| Pair | 300 rows, `look_step=300`, `checkpoint_id=0300`, `atomic_hash_bound=true`, lineage verified |
| Analyze | bootstrap_n=2000, seed 20260609; looks dir contained 100+200+300 so futility@200 is present |
| Verify | `PASS_VERIFY` (`looks: 3`) |
| Host | `/usr/bin/shutdown` after evidence sync; **do not power on** |

Local evidence (read these; they are the measurement):

- `phase6/artifacts/plan030_p5_t4_look_step300_live/analysis/analysis.json` (sha `3ba5d996…`)
- `phase6/artifacts/plan030_p5_t4_look_step300_live/looks/look_step300.jsonl` (300 rows; file sha `9aa4d5cb…`)
- `phase6/artifacts/plan030_p5_t4_look_step300_live/raw_episodes/arm_{ckpt720,0300}_episodes.jsonl`
- `phase6/artifacts/plan030_p5_t4_look_step300_live/trajectories/` (full sidecars; extra lines are pre-refill invalid rows)
- `phase6/artifacts/plan030_p5_t4_look_step300_live/0300_lineage.json` (sha `f770870c…`)
- `phase6/artifacts/plan030_p5_t4_look_step300_live/STATUS.md` (operational only)
- E3 receipt: `phase6/artifacts/plan030_p5_t4_packet_evidence/owner_phase_e3_wave_receipt.json` (sha `2243feb4…`)
- Look receipt: `phase6/artifacts/plan030_p5_t4_packet_evidence/owner_phase_e3_look_step300_receipt.json` (sha `d0906be5…`)

Prior looks (same frozen panel; comparison only):

- `phase6/artifacts/plan030_p5_t4_look_step100_live/analysis/analysis.json` + `looks/look_step100.jsonl`
- `phase6/artifacts/plan030_p5_t4_look_step200_live/analysis/analysis.json` + `looks/look_step200.jsonl`
- Step-200 R3/R4 disposition: `phase6/handoff/p5_t4_r3r4_step200_disposition_20260815.md`

You may independently rerun:

```text
python -m phase6.plan030_p5_t4_monitor verify \
  --looks-dir phase6/artifacts/plan030_p5_t4_look_step300_live/analysis_looks \
```

If that combined dir is missing locally, verify can use a temp dir with look_step{100,200,300}.jsonl hard-linked, or verify the step-300 file plus the 300 analysis after you understand the futility-look requirement in `analyze_looks`.

### Step-300 analysis numbers (do not treat this box as a substitute for reading the file)

From the 300-look analysis object (`look_step=300`) inside `analysis.json`:

- Aggregate: p_baseline **0.558**, p_candidate **0.837**, mean Δ **+0.279**, U95 **+0.320**, U99 **+0.334** (family-clustered)
- R2: **no red events**, consecutive=0, `hard_pause=false`
- Futility: `applies=false` at step 300 (gate is step 200 only)
- Action: **`PROMOTION_INELIGIBLE`** because `hv_rate=0.05`, `hv_lower99≈0.023` > 0.01 → `dev_hv_ineligible` only
- Format: `format_failure_rate=0.05`, `format_lower99≈0.021` → **no longer** `dev_format_ineligible`
- Terminals: Escalate +6.1pp (U99 +11.9pp); Finish +13.6pp (U99 +21.4pp); FWR +64.0pp (U99 +70.6pp)
- `atomic_hash_bound=true`, `r3_r4_jra_clean=false`, `is_terminal=false`

### Step-200 (prior; same panel)

- p_baseline **0.562**, p_candidate **0.804**, Δ **+0.242**, U99 **+0.298**
- R2 clean; futility applies and **does not fire**
- HV+format ineligible (HV 0.14 / format 0.137)
- Terminals: Escalate +4.8pp; Finish +11.1pp; FWR +56.8pp
- R3 PASS / R4 PASS (owner-accepted LLM dual review + after-the-fact panel). Look bit `r3_r4_jra_clean` **still false** (T5 selector triad; JRA was not reattested; hash not rewritten)

### Step-100 (prior; same panel)

- p_baseline **0.568**, p_candidate **0.747**, Δ **+0.178**, U99 **+0.222**
- R2 clean; HV+format ineligible
- Terminals: Escalate +6.3pp; Finish +3.0pp; FWR +44.3pp
- `atomic_hash_bound=false` on those rows

If you need episode-level HV∩format overlap, any-of-8 vs per-episode rates, or cell paired counts, compute them from the raw JSONL. Do not change the frozen monitor.

### Training-window operational facts (not scientific verdicts)

- Same ART run `2e3d16996f38-20260812T161331Z` from E1 through E3.
- E3: 0200→0300, minloop rc=0, no `rc=139`.
- `HANG_DUMP_SECS=0` (Owner decision #4).
- Reward v3 + hybrid NLI then LLM adjudicator (`deepseek-v4-flash`). First 0300 look pass had 149 judge-infra invalids during provider arrears; same-seed GPU refill after recharge produced 2400 valid / 0 invalid.

---

## 4. Questions (answer each)

### Q1 — E3 as training-effect evidence

Descriptive only (this is not T5). Compare 0300 vs ckpt720 and vs the step-100 / step-200 looks. What is supported, overstated, or unsupported. Address the remaining HV ineligibility and the format improvement the same way: frozen-gate mechanics vs scientific meaning. Note FWR concentration if you see it.

### Q2 — What do R2 / R3 / R4 / futility / selector require now?

Which have already spoken, which have not, what (if anything) must happen before **E4** or before **T5**. Do not invent a step-300 R3/R4 obligation if the contract says 200 and 400.

### Q3 — E4?

Yes / yes-with-caveats / no / not-yet. What an E4 receipt should bind if yes. Whether 0300 ineligibility, `r3_r4_jra_clean=false`, or missing T5 blocks E4. What must **not** be authorized on that receipt (T5, holdout, 401+, auto-look past 400, etc.).

### Q4 — Next 1–3 actions

Concrete order. CPU vs GPU. What must not happen. Do not launch anything.

---

## 5. Also read

`phase6/handoff/p5_t4_handoff_e2_r3r4_complete_to_e3_20260815.md` (prior ladder); `phase6/tickets/tickets-phase6-plan030-stage-p5-20260805.md` (operational ledger; not a verdict); prior gate consults `research-proposal/expert-consult-p5-t4-e1-look100-e2-gate-sol-20260814.md` and `research-proposal/expert-consult-p5-t4-step200-next-sol-20260815.md` if present (protocol / prior looks only).

---

## 6. Output

Verdict box (E4? / E3 effect / what R2–R4 require now / next). Then Q1–Q4. What you did not verify.
