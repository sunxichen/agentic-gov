# Expert brief — P5-T4 E1 step-100 frozen-dev look (2026-08-13)

**Role:** independent expert consult (read + recommend).  
**Not authorized:** CUDA train, T5/holdout, E2 launch, commit/push, coordinating with the other expert.  
**Host:** `ssh autodl_digitalcnzz` (clone `autodl-container-5l8crzl3la-2a89d049`). Instance may be **powered off** after E1 SOP shutdown. You may SSH if up (CPU ok). Do **not** start training. GPU eval only if the owner later authorizes a separate packet.

Write your complete consult to a **distinct** file:

- Sol: `research-proposal/expert-consult-p5-t4-e1-step100-devlook-sol-20260813.md`
- Flash: `research-proposal/expert-consult-p5-t4-e1-step100-devlook-flash-20260813.md`

---

## 1. Why this consult exists

E1 (formal steps 1–100, 6400 base rollouts, ckpt720 start, ART dedicated + merged) **completed**:

| Pin | Value |
|---|---|
| Run | `/root/autodl-tmp/agentic-gov-runs/p5-t4/2e3d16996f38-20260812T161331Z` |
| `summary.json` | `train_completed` |
| Terminal ckpt | `checkpoints/0100` |
| Host | shutdown after completion (SOP) |
| Mid-wave | segfault resume @~5; A-class fuse false-kill @60; env-only resume from 0060 (`CONSECUTIVE=1e6`, `PROBE=1`, val empty so probe skipped) |

The packet ladder says **E1 → next phase gate is “step-100 dev look; audit/receipt clean”** (`research-proposal/expert-consult-p5-t4-planning-20260812.md` §4.1). Owner now asks: **what is that look, and is it how we evaluate E1 training effect?**

Owner intent (do not relitigate):

- Proxy gates are resettable; D-P5-2 / T5 is the only formal scientific verdict.
- Steps are not a science ceiling.
- Real goal: statistically defensible, held-out, well-rounded generalization.

---

## 2. Frozen contract (cite, do not invent)

From `phase6/plan030_p5_t4_contract.py` + `phase6/data/plan030_p5_t4_contract_v1/contract.json`:

- Dev panel: frozen **300** membership `split==dev` (never gradient).
- Holdout **1000**: `HOLDOUT_ACCESS_IN_T4 = false`.
- `DEV_LOOK_STEPS = (0, 100, 200, 300, 400, 500)`. Step 0 = **ckpt720 baseline**.
- K=8 on looks that need pairing with train K (R2 baseline is ckpt720 K8).
- **R2:** full-300, task-level paired Δ vs ckpt720, family-clustered. Red event: one-sided 99% upper CI of a **terminal** Δ `< −5pp`. Hard pause only if the **same terminal** is red at **two adjacent complete full-panel looks**. First look at 100 **cannot** by itself complete that two-look rule.
- **Futility@200** only (not at 100).
- **Dev HV/format:** promotion-ineligibility (HV L99>1%; format L99>5%), not mid-train scientific kill.
- Formal scientific authority: **T5/T6 only**.

E1 trained with `VAL_INTERVAL_STEPS=0` — **no mid-wave 300-dev eval was run**. Step-100 look is therefore the first full-dev measurement after training.

---

## 3. Questions (answer each)

### Q1 — What is the step-100 dev look, exactly?

Specify: panel, K, seeds, vs-ckpt720 pairing, metrics (strict success, terminals, 12 cells, HV, format), episode budget (300×K=?), what it is **not** (T5, holdout, E2 auto-start).

### Q2 — Is this how we evaluate E1 training effect?

Yes/no with precision: what **claims** a 100-step full-dev look can support (descriptive Δ, eligibility, first R2 look), and what it **must not** claim (held-out generalization, D-P5-2 PASS, well-rounded exit).

### Q3 — Recommended protocol now that E1 is done

Primary recommendation:

- Which checkpoints: **ckpt720** (if baseline not already frozen) + **0100**? Also 0059/0060?
- GPU topology (same ART dedicated 2×4090 vs T3b dual-worker)?
- Wall-time / adjudicator / episode budget.
- Power-on vs CPU-only first (what can be designed offline)?
- Must baseline (step 0) exist as stored trajectories, or re-roll ckpt720 K8 now?

### Q4 — How the fuse false-kill + 0060 resume affects the look

Does the 1–100 segment remain a valid scientific wave for a paired look? Any ineligibility or caveat on 0100?

### Q5 — E2 gate

What results would: (a) allow an E2 continuation receipt, (b) make 0100 promotion-ineligible but still allow E2, (c) hard-pause and require owner (should be almost nothing at a *first* R2 look)?

### Q6 — Implementation gaps

Is there a live 300×K8 T4 eval driver wired, or only train? Rank P0 must-build before GPU-on.

---

## 4. Evidence to read

Repo: this brief; `phase6/plan030_p5_t4_contract.py`; `phase6/plan030_p5_t4_monitor.py`; `phase6/handoff/p5_t4_final_plan_20260812.md`; R2/non-R2/planning expert consults; `phase6/plan030_p5_t4_phase_e1.py`; fuse consults `expert-consult-p5-t4-e1-fuse-stop-{sol,fable}-20260813.md` (context only; do not re-try the fuse case).

Host if up: the E1 run root (summary, ckpt 0100, history.jsonl, ledger, `evidence/e1_completion_note.json`).

---

## 5. Output format

Verdict box; Q1–Q6; recommended GPU packet (or CPU-only next); what you did not see.
