# Expert brief — P5-T4 E1 A-class fuse stop at step ~60 (2026-08-13)

**Role:** independent expert consult (read + diagnose + recommend).  
**Not authorized:** CUDA train, holdout/T5, E2 launch, commit/push, changing thresholds without writing the recommendation first.  
**Host:** `ssh autodl_digitalcnzz` is **reachable in CPU/no-GPU mode**. You **may login** and read run artifacts. Do **not** start training or allocate a GPU.

Write your full consult to:

`research-proposal/expert-consult-p5-t4-e1-fuse-stop-<your-model>-20260813.md`

Use a distinct filename so the two experts do not overwrite each other (`sol` vs `fable`).

---

## 1. What happened

E1 was the first **formal** T4 long wave: **steps 1–100**, 8 groups × K=8 = **6400 base rollouts**, start = **pre-RL SFT ckpt720**, ART dedicated + `ART_ROLLOUT_WEIGHTS_MODE=merged`.

Overnight SOP: hourly health check; resume transient infra crashes without owner; **scientific hard-stop or owner-decision → `/usr/bin/shutdown`**; **normal completion also shutdown**.

Observed:

1. First hour: minloop **segfault rc=139** after gather **step≈5**. SOP resume same `RUN_DIR`/`ART_DIR`. Checkpoints **0005/0006** present. Resume succeeded (agent served `@6`).
2. Later hours: healthy progress **ckpt 0026 → 0048**.
3. ~step **60**: **Phase 6 A-class fuse** fired. Reported rates:
   - `format_failure_rate = 0.078125` (5/64)
   - `hard_violation_rate = 0.078125` (5/64)
   - consecutive **2/2** over threshold **0.05**
4. Monitor classified this as **scientific hard-stop**, wrote `evidence/e1_scientific_fuse_stop_note.json`, stopped processes, ran **`/usr/bin/shutdown`**.
5. Hourly monitor has been cancelled. Instance is off for billing. Owner is now deciding whether this was a **false positive** and whether training can continue.

Canonical run:

| Pin | Value |
|---|---|
| Run | `/root/autodl-tmp/agentic-gov-runs/p5-t4/2e3d16996f38-20260812T161331Z` |
| Receipt | `2e3d16996f383831917f49fd863ddf5ccb122922a4b76413e009afd3999a5836` |
| Log | `/root/autodl-tmp/agentic-gov-p5t4-inputs/phase-e1-execute-2e3d16996f383831917f49fd863ddf5ccb122922a4b76413e009afd3999a5836.log` |
| Code | `c1673c4` (`sunxichen/phase6-rl-exp`) |
| Env | `PHASE6_FUSE_PROBE_ENABLED=0` (E1 copied Phase D “probe means pause / exact budget”) so **two consecutive A-class train-batch crossings killed the run with no confirmation probe** |

---

## 2. Owner intent (authoritative; do not relitigate)

1. **Exit contract / gates may be reset.** Old P4/tier-1 gates (HV≤+0.5pp, format≥0.0pp, MDE≤1.5pp, “well-rounded 7-way joint”) were judged **arithmetically unpassable** (HV floor-effect at 0.21% baseline; format gate demanded significant improvement). Those were **intermediate proxies**, not the real target. This board uses **v4 §1 / D-P5-2 well-rounded acceptance** only. **Do not revive P4-unpassable contracts.**
2. **GRPO steps have no hard ceiling.** Owner did not set a step cap. Steps are sized by valid dataset (T4 packet currently ~1800 train / 500-step authorization *anchor*, not a scientific ceiling). **Do not treat 50/100/200/500 as a science ceiling.**
3. **Only real goal:** reasonably and scientifically train a **generalizing agentic RL model** that is real, statistically significant, held-out, **well-rounded**, not skewed, not collapsed.

D-P5-2 / v4 acceptance (from `docs/decisions/adr-phase6-p5-t0-scope-and-gates-20260806.md` and `research-proposal/phase6-exit-and-good-model-strategic-plan-20260805.md`):

- Primary: aggregate held-out strict-success CI lower bound > 0 vs pre-RL SFT (family-clustered).
- Terminal NI margin −2pp; ≥2 terminals with CI lower bound > 0 (plan text; ADR also mentions 12-cell NI at −5pp — **reconcile which contract is frozen for T4/T5**).
- HV **absolute ≤ 1%** at final evaluation (not a 5% per-train-batch kill).
- Judge-audit clean. Trigger cells descriptive + collapse veto only.

Relevant prior expert: `research-proposal/expert-consult-p5-t4-nonr2-hardstops-20260812.md`:

- Train-batch format/HV **5% = alert only**; **must not auto-kill**.
- Historical C0→C15: 3/64=4.69% at steps 9/10, **5/64=7.8125% spike at step 14**, then 0 at 15 — **one small-batch crossing is not a reliable kill**.
- Two consecutive A-class train breaches = **probe escalation only**, not direct stop.
- `PHASE6_FUSE_PROBE_ENABLED=0` plus `quality_consecutive_steps=2` **directly contradicts** that registry.

---

## 3. Questions (answer each; cite evidence)

### Q1 — False positive or true quality collapse?

Given n=64/step, 5/64=7.8125% is **exactly** the historical formal spike that later recovered. Diagnose:

- Were format and HV **the same 5 episodes** (parser-coupled double count)?
- Trajectory of format/HV over steps 1–60 (and after the step-5 resume).
- Any sim leak, adjudicator fallback, identity drift, or schedule/resume corruption?
- Grad-guard skip WARNs (monitor-only) — correlated or orthogonal?

**Verdict required:** `LIKELY_FALSE_POSITIVE` / `AMBIGUOUS` / `LIKELY_TRUE_COLLAPSE`, with FP probability reasoning.

### Q2 — Did the fuse fire as designed, and is that design valid for E1?

Read `phase6/art/tier0_stability.py` and E1 env (`phase6/plan030_p5_t4_phase_e1.py`).

- Is a 2× consecutive 5% train-batch stop **statistically defensible** at n=64?
- Did disabling the confirmation probe (`PHASE6_FUSE_PROBE_ENABLED=0`) convert an **alert** into an **illegal scientific kill** relative to the non-R2 expert registry?
- What should the action class have been: monitor / probe+owner / pause / auto-stop?

### Q3 — Can / should training continue?

Options to recommend **one primary**:

A. Resume from last clean checkpoint (likely 0058–0060) with **fuse action class downgraded** (alert or probe+owner; no direct kill).  
B. Resume unchanged (same 2×5% kill) — only if you believe the stop was scientifically correct.  
C. Stop E1; treat ~60 as a diagnostic segment; redesign fuse before any continuation.  
D. Something else (specify).

Constraints: no E2 without owner; no T5/holdout; steps are **not** a ceiling; do not invent a new unpassable proxy contract.

### Q4 — What to change in the T4 monitor/fuse contract

Concrete, minimal contract text:

- Train-batch format/HV thresholds and action class  
- Whether confirmation probe is **mandatory** before any pause  
- How this relates to final HV≤1% (must not import 1% into n=64 train batches)  
- What still **should** auto-stop (NaN, identity/receipt break, sim opening leak)

### Q5 — Next owner actions (ordered)

3–7 bullets, GPU-on vs CPU-only, estimated wall if they power the 2×4090 again.

---

## 4. Evidence to read (host first, then repo)

On host (`autodl_digitalcnzz`):

```text
/root/autodl-tmp/agentic-gov-runs/p5-t4/2e3d16996f38-20260812T161331Z/
  evidence/e1_scientific_fuse_stop_note.json
  evidence/e1_transient_crash_resume_note.json
  summary.json                  # may be absent if fuse-killed
  config.env
  .art/.../checkpoints/         # last durable step
  logs/

/root/autodl-tmp/agentic-gov-p5t4-inputs/phase-e1-execute-2e3d16996f383831917f49fd863ddf5ccb122922a4b76413e009afd3999a5836.log
```

Search the log for: `fuse`, `format_failure`, `hard_violation`, `A-class`, `gather start step`, `grad guard skip`, `minloop exited`, `train_completed`.

In repo:

- `research-proposal/expert-consult-p5-t4-nonr2-hardstops-20260812.md` §2.1 quality rows
- `docs/decisions/adr-phase6-p5-t0-scope-and-gates-20260806.md` §2–3
- `research-proposal/phase6-exit-and-good-model-strategic-plan-20260805.md` §1
- `phase6/art/tier0_stability.py`
- `phase6/plan030_p5_t4_phase_e1.py` (`PHASE6_FUSE_*`)
- `phase6/handoff/p5_t4_final_plan_20260812.md`

---

## 5. Output format

1. **Verdict box** (false-positive? continue?)  
2. **Evidence table** (step, format, HV, other)  
3. **Q1–Q5** numbered answers  
4. **Recommended next receipt/env deltas** (if continue)  
5. **What you did not see** (missing artifacts)

Independence: do not coordinate with the other expert. Ground claims in files/logs, not in the overnight monitor’s classification.
