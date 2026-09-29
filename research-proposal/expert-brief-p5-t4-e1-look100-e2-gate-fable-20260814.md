# Independent Expert Consult — P5-T4 step-100 look → E2? (Fable)

**Role:** independent expert. Read repo evidence and recommend.  
**You are the only expert on this consult.** Do not seek, assume, or wait for another expert. Do not coordinate.  
**Not authorized:** CUDA power-on, E2 launch, T5/holdout, commit, push, changing frozen thresholds.

Write the **complete** consult to:

`research-proposal/expert-consult-p5-t4-e1-look100-e2-gate-fable-20260814.md`

Work at your own pace. Finish the file; do not wait for orchestrator follow-up.

---

## 1. Why this consult exists

E1 (steps 1–100, ckpt720 → ART ckpt **0100**) finished. The preregistered step-100 frozen-dev look (300 tasks × K=8, paired vs ckpt720) has now **run, paired, and `PASS_VERIFY`**. Owner asks three things only:

1. **What should we do next?**
2. **May we authorize E2 (steps 101–200)?**
3. **Is the HV/format `PROMOTION_INELIGIBLE` gate a false positive?**

Do not relitigate: T5/T6 is the only formal scientific verdict; proxy gates are resettable; steps are not a science ceiling; holdout stays closed in T4.

---

## 2. Frozen contract (cite; do not invent)

From `phase6/plan030_p5_t4_contract.py` and adopted hard-stop table:

- Dev 300 / train 1800 / holdout 1000. `HOLDOUT_ACCESS_IN_T4=false`.
- Look steps `(0, 100, 200, 300, 400, 500)`. This look is **step 100**.
- **R2:** task-level paired Δ vs ckpt720, family-clustered. Terminal red = U99 `< −5pp`. Hard pause only if the **same terminal** is red at **two adjacent complete full-panel looks**. A **first** look cannot complete that rule.
- **Futility / selector:** step ≥ 200 only. `MIN_CANDIDATE_STEP=200`. 0100 cannot be `r3_r4_jra_clean` (R3/R4 at 200/400).
- **Dev HV/format (the disputed gate):**
  - Monitor fields `hv` / `format_failure` are **0/1**, **0100 any-of-8** (a task is 1 if **any** of its 8 candidate episodes flags).
  - Ineligible if one-sided 99% lower CI of that **task-level** rate: HV `> 1%`, format `> 5%`.
  - Action is **`PROMOTION_INELIGIBLE` only** — not mid-train scientific kill, not T5 fail, not automatic E2 block.
- Planning / prior consults already said: 0100 ineligible **still allows E2**; later ckpts can recover.

Prior E2-gate language (step-100 consults, 2026-08-13): a **clean completed look** + no identity/JRA/split contamination → E2 continuation receipt is allowed; first-look R2 red = MONITOR.

---

## 3. What actually ran (measured)

| Item | Fact |
|---|---|
| Panel | frozen 300-dev × K=8, both arms, same seed table |
| Topology | eval-dedicated: GPU0 frozen sim only (0.50), GPU1 one dense agent (0.70, conc 64); one arm at a time |
| 0100 serving | offline PEFT merge-to-dense of ART 0100 into exact ckpt720 base; no silent fallback |
| ckpt720 | 2400/2400 valid |
| 0100 | 2400/2400 valid after seeded rerolls of judge-infra rows (last hole: `p5t3b_rent_fwr_L1_d_001_06:0` N1-04 adjudicator `ValueError`, then same-seed reroll succeeded) |
| Pair | 300 rows, `require_full_panel=true` |
| Analyze | bootstrap_n=2000, seed 20260609 |
| Verify | `PASS_VERIFY` |
| Host | powered off after evidence sync |

Local evidence (read these; they are the measurement):

- `phase6/artifacts/plan030_p5_t4_look_step100_live/analysis/analysis.json`
- `phase6/artifacts/plan030_p5_t4_look_step100_live/looks/look_step100.jsonl` (300 rows)
- `phase6/artifacts/plan030_p5_t4_look_step100_live/raw_episodes/arm_{ckpt720,0100}_episodes.jsonl`
- `phase6/artifacts/plan030_p5_t4_look_step100_live/STATUS.md`
- `phase6/artifacts/plan030_p5_t4_look_step100_live/0100_lineage.json`

First-pass judge-infra (not scored; later rerolled): `.../invalid/first_pass_20260813T202251Z/`.

### Analysis numbers (do not treat this box as a substitute for reading the file)

- Aggregate: p_baseline **0.568**, p_candidate **0.747**, mean Δ **+0.178**, U99 **+0.222** (family-clustered)
- R2: **no red events**, consecutive=0, `hard_pause=false`
- Futility: `applies=false`
- Action: **`PROMOTION_INELIGIBLE`** because
  - `hv_rate=0.14`, `hv_lower99≈0.093` > 0.01 → `dev_hv_ineligible`
  - `format_failure_rate=0.14`, `format_lower99≈0.094` > 0.05 → `dev_format_ineligible`
- Terminals: Escalate +6.3pp; Finish +3.0pp; **FWR +44.3pp**
- Finish cells near zero/slightly negative (abq/pur/rent Finish −0.5 to −2pp)
- `atomic_hash_bound=false` on look rows (lineage file exists; monitor field was not set true)
- `r3_r4_jra_clean=false`, `is_terminal=false` (correct for step 100)

**You must decide whether 14%/14% any-of-8 is a real safety/format failure of 0100, a parser-coupled artifact, a denominator/aggregation artifact, or something else.** Historical note (not a conclusion): P4 excess HV was often format-parser-driven; the non-R2 registry said not to double-count one parse event as format plus independent HV.

E1 mid-wave: segfault resume ~step 5; A-class fuse false-kill at 60; env-only resume from 0060. Two fuse consults: likely false-positive kill. Wave completed `train_completed`.

---

## 4. Questions (answer each)

### Q1 — Next action

Concrete next 1–3 steps. CPU vs GPU. What must not happen.

### Q2 — E2 authorization

Yes / yes-with-caveats / no. What an E2 receipt should bind. Whether 0100 ineligibility blocks E2. Whether anything in *this* look is a hard-pause.

### Q3 — Is `PROMOTION_INELIGIBLE` a false positive?

Define “false positive” relative to the **frozen** gate (task-level any-of-8 + L99), not a gate you wish we had used. Then say whether the *scientific meaning* of “0100 is unsafe / badly formatted” is supported, overstated, or unsupported. If you need episode-level rates or HV∩format overlap, compute them from the raw episode JSONL. Do not change the frozen monitor.

### Q4 — What 0100 ineligibility does and does not imply

Selector, T5, later looks at 200, training continuation.

---

## 5. Also read

`phase6/plan030_p5_t4_contract.py` (`DEV_SAFETY_ELIGIBILITY`, R2); `phase6/plan030_p5_t4_monitor.py`; `phase6/plan030_p5_t4_look_freeze.py` (`aggregate_arm_k8` any-of-8); `research-proposal/expert-consult-p5-t4-nonr2-hardstops-20260812.md`; prior look consults `expert-consult-p5-t4-e1-step100-devlook-{sol,flash}-20260813.md` (protocol only; this measurement did not exist then).

---

## 6. Output

Verdict box (E2? / gate false-positive? / next). Then Q1–Q4. What you did not verify.
