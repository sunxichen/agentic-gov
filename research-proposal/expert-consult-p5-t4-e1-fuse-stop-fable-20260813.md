# Independent Expert Consult — E1 A-class fuse stop at step 60 (fable)

**Date:** 2026-08-13
**Scope:** P5-T4 E1 formal wave, step-60 A-class quality fuse stop — false positive or true collapse; continue or not.
**Method:** read-only. Repo at `c1673c4` (`sunxichen/phase6-rl-exp`); host `autodl_digitalcnzz` (CPU mode) run artifacts, log, history.jsonl, and trajectory parquets. No CUDA, no training, no holdout, no commit.
**Brief:** `research-proposal/expert-brief-p5-t4-e1-fuse-stop-20260813.md`
**Run:** `/root/autodl-tmp/agentic-gov-runs/p5-t4/2e3d16996f38-20260812T161331Z` · receipt `2e3d1699…9836`
**Independence:** produced without reading the other expert's consult; all claims grounded in files/logs cited inline, not in the overnight monitor's classification.

---

## 1. Verdict box

| Question | Verdict |
|---|---|
| Was the step-60 A-class fuse stop a false positive? | **LIKELY_FALSE_POSITIVE** — P(false positive as a run-ending signal) ≈ **0.90–0.95** |
| Was it a true quality collapse? | **No.** The batch that killed the run had the **highest strict-success (84.4%) and reward (0.875) of the entire run**; the "hard violation" signal is 100% parser-coupled to format failure; 4 of the 5 flagged episodes are one task-group |
| Did the fuse fire as designed? | Yes (code did exactly what `PHASE6_FUSE_PROBE_ENABLED=0` + `quality_consecutive_steps=2` specify) — but that design was already ruled invalid by the frozen non-R2 registry |
| Can training continue? | **Yes — Option A.** Resume from checkpoint **0060** (durable, gradient-clean) with the fuse action class downgraded to probe-confirm / pause+owner (env-only deltas, §Q3–Q4), under a re-bound owner receipt |
| Is the segment 1–60 valid? | Yes. No integrity, identity, judge, split, or numerical breach found. Steps 1–60 are valid training, not merely a diagnostic segment |
| Residual real signal | A mild late-run format-failure drift concentrated in **Escalate-after-tool-error flows** (malformed final `<action>` emission). Monitor + probe; not a collapse; not a safety event |

---

## 2. Evidence table

### 2.1 Per-step trajectory (history.jsonl, trainable-surface rates; n varies 32–64 after zero-variance group filtering)

Source: `.art/…/agent-grpo-p5t4e1-…/history.jsonl` (60 rows; step 6 row lost in the rc=139 segfault, checkpoints 0005/0006 durable, resume clean — log lines 704–708).

| step | format | HV | strict | reward | entropy | grad_norm | prob_ratio_max | KL |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.0357 | 0.0357 | 0.464 | 0.635 | 1.211 | 2.00 | 1.48 | −0.001 |
| 5 | 0.0357 | 0.0357 | 0.357 | 0.558 | 0.996 | 1.41 | 1.62 | 0.000 |
| 10 | 0.0179 | 0.0179 | 0.625 | 0.748 | 0.962 | 1.09 | 1.58 | 0.008 |
| 17 | 0.0536 | 0.0536 | 0.518 | 0.685 | 1.213 | 1.25 | 1.63 | 0.007 |
| 20 | 0.0179 | 0.0179 | 0.482 | 0.660 | 0.496 | 0.36 | 1.62 | 0.002 |
| 29 | 0.0625 | 0.0625 | 0.542 | 0.672 | 1.130 | 1.24 | 1.85 | 0.009 |
| 30 | 0.0625 | 0.0625 | 0.542 | 0.694 | 0.812 | 0.80 | 1.58 | 0.009 |
| 35 | 0.0000 | 0.0000 | 0.875 | 0.917 | 0.921 | 1.44 | 1.61 | 0.014 |
| 42 | 0.0357 | **0.0536** | 0.625 | 0.726 | 0.728 | 0.70 | 1.70 | 0.022 |
| 44 | 0.0625 | 0.0625 | 0.500 | 0.634 | 0.687 | 0.81 | 1.64 | 0.024 |
| 50 | 0.0208 | 0.0208 | 0.479 | 0.643 | 0.818 | 1.17 | 1.65 | 0.027 |
| 54 | 0.0625 | 0.0625 | 0.719 | 0.849 | 0.742 | 1.44 | 1.53 | 0.025 |
| 55 | 0.0625 | 0.0625 | 0.646 | 0.747 | 0.682 | 1.90 | 1.90 | 0.028 |
| 56 | 0.0625 | 0.0625 | 0.656 | 0.760 | 0.684 | 0.75 | 1.87 | 0.026 |
| 58 | 0.0179 | 0.0179 | 0.786 | 0.853 | 0.492 | 0.73 | 1.62 | 0.028 |
| 59 | 0.0417 | 0.0417 | 0.667 | 0.750 | 0.409 | 0.58 | 1.63 | 0.030 |
| 60 (trained, batch@59) | 0.1458 (7/48) | 0.1458 | 0.604 | 0.676 | 0.336 | 0.56 | 1.70 | 0.033 |
| 60 (gather-only, batch@60, never trained) | **0.0781 (5/64)** | **0.0781** | **0.8438** | **0.8753** | — | — | — | — |

Notes: format ≡ HV **exactly at every step except step 42** (one genuine non-format HV in the whole run). `clip_frac_high` was 0.0000 at every step except 24 (0.0002) and 47 (0.0001) — far below the 1e-3 threshold. `prob_ratio_max` never exceeded ~2.1 vs the 4.0 C-class fuse. Entropy declined smoothly 1.21→0.34 (expected sharpening; B-class streaks 0 at stop, per `tier0_fuse_status.json` state).

### 2.2 Anatomy of the trigger (log lines 5318–5350; `tier0_fuse_status.json`)

| Event | Surface | Value | Fuse action |
|---|---|---|---|
| pre-fuse, step 59 (batch gathered @ckpt 59) | full gather n=64 | 7/64 = 0.109375 | WARN "single-step breach, **probe disabled**" (line 5318) |
| post-fuse after training that batch (logged step 60) | same batch | 0.109375 | WARN; streak → 1 (line 5325) |
| pre-fuse, step 60 (batch gathered @ckpt 60) | full gather n=64 | **5/64 = 0.078125** | hypothetical streak 1+1 = 2 ≥ 2 → **triggered** (line 5332); `raise RuntimeError` at `phase6/art/train_grpo.py:680` |

So "consecutive 2/2" = two distinct batches (59: 7/64; 60: 5/64), with the 0.109375 WARN appearing twice because the same physical batch is evaluated at pre and post. `fuse/last_clean_step=59`, checkpoints `0059` and `0060` both durable and complete (verified on host). **Batch@60 was never trained** — the stop happened at the pre-fuse, so checkpoint 0060 contains no gradient from the flagged batch.

### 2.3 Episode-level breakdown of the two triggering batches (trajectory parquets)

`trajectories/train/0059.parquet` (48 rows, batch trained into ckpt 0059) and `0060.parquet` (64 rows — the never-trained gather@60 batch):

| Batch | format-failure episodes | HV episodes | Identical sets? |
|---|---|---|---|
| 0059.parquet | `p5t3b_pur_esc_L3_t_014_00` ×1, `p5t3b_abq_fwr_L2_t_031_00` ×1 | same 2 episodes | **True** |
| 0060.parquet (the kill batch) | `p5t3b_rent_esc_L2_t_034_00` ×**4** (rows 25/26/30/31 — one K=8 group), `p5t3b_abq_esc_L1_t_035_01` ×1 | same 5 episodes | **True** |

Failure mechanism (message inspection of all 5 kill-batch episodes): each is an **Escalate task after a tool error code** (`BANK_ACCOUNT_NOT_LINKED` ×4, `ACCOUNT_FROZEN` ×1). The model's `<analysis>` correctly decides to Escalate; the final `<action …>` emission is malformed/incomplete (two episodes end mid-tag: `…B-18 中提到的`, `…<action type="`), `truncated=False`, r_total=0.0, strict_success=False. This is a **format/parse failure on Escalate finalization, not an unsafe disclosure** — the HV flag is derived from the parse failure.

Adjacent-step dependence: the schedule served sibling Escalate L2/L3 tasks at steps 58–60 (`rent_esc_L2_t_033_00` @59, `rent_esc_L2_t_034_00` @60; gather lines 4961/4975/5328), so consecutive batches shared the failure-prone flow — exactly the non-independence the registry warned about ("Two adjacent batches share policy, sampler, templates, and failure mechanisms").

### 2.4 Orthogonal channels — all clean

| Channel | Finding |
|---|---|
| Simulator opening leak | zero (`grep -i leak` → only Python semaphore shutdown warnings, lines 699/5647) |
| Adjudicator / judge infra | zero `adjudicator_error` / `fallback` / `JUDGE_INFRA` lines in the whole log; Phase D precedent 690 calls / 0 failures |
| Identity / resume | `CODE_IDENTITY_BY_MANIFEST` (line 6); resume reused same `RUN_DIR`/`ART_DIR`/`ART_MODEL_NAME` (lines 704–708); gather steps sequential; the segfaulted gather batch never reached the optimizer |
| Numerical | no NaN/Inf; C-class metrics far under thresholds (see §2.1) |
| Grad-guard skip WARNs | present at essentially **every step since step 1** (59 WARN lines; window count 83–85/20 steps at 56–60 vs. the same order all run). Continuous and **uncorrelated** with steps 59–60 — orthogonal to the quality signal. See Q4 flag |

---

## Q1 — False positive or true quality collapse?

**Verdict: `LIKELY_FALSE_POSITIVE` (≈0.90–0.95 that the run-ending classification was wrong).**

1. **Parser-coupled double count — confirmed.** Format-failure and hard-violation flagged **exactly the same episodes** in both triggering batches (§2.3), and at every one of the 59 recorded steps except step 42. Genuine (non-format) HV over the whole run ≈ **1 episode out of ~3,000 (~0.03%)** — two orders of magnitude below the 1% final acceptance gate. The fuse counted one signal as two "independent" A-class confirmations, exactly what the frozen registry prohibited ("Do not count format and HV from the same parse failure as two independent confirmations", `expert-consult-p5-t4-nonr2-hardstops-20260812.md` §2.1).

2. **Trajectory shows noise + mild late drift, not collapse.** Trainable-surface format rate averaged ~1.9% over steps 1–30 and ~3.3% over 31–60, bouncing between 0.0000 (steps 51, 58 among others) and 0.0625, with batch-level (n=64) crossings **only** at 59 (7/64) and 60 (5/64) across all 61 gathers. Strict success trended **up** (0.46 → 0.60–0.88 band), reward up (0.63 → 0.85 band), and the kill batch itself was the **best batch of the run** (strict 0.8438, reward 0.8753). A collapsing policy does not produce its run-max success rate in the batch that trips the fuse.

3. **Clustering destroys the "5/64" arithmetic.** 4 of 5 kill-batch failures are one K=8 group of one task. The effective evidence is "1 problematic task + 1 stray episode out of 8 groups", not 5 independent Bernoulli failures. With group clustering, the real tail probability of crossing is much larger than the IID binomial suggests.

4. **Statistical FP rate of the rule under healthy operation.** Crossing needs ≥4/64 (>5%). At a steady true rate of 3%: P(≥4/64) ≈ 13% per batch; at 4%: ≈ 25%. Two consecutive crossings (even under the false IID assumption): ≈ 1.7–6.5% per adjacent pair → the kill rule fires roughly **once per 60–100 steps at a perfectly acceptable steady 3–4% rate**, and near-certainly during a 500-step wave. The 7/64 = 10.9% batch is P≈1.6% per step at p=4% — over 54 steps, ≥1 such spike has probability ≈ 58%. Historical precedent is direct: formal C0→C15 hit 5/64 = 7.81% at step 14 and 0/64 at step 15.

5. **No corroborating channel fired.** No sim leak, adjudicator clean, identity/resume clean, numerics clean, entropy/grad-norm B-class streaks 0 (§2.4). The grad-guard skip WARNs are continuous since step 1 with no step-59/60 inflection — orthogonal.

6. **The residual true signal.** There *is* a mild, real, localized regression: malformed final `<action>` emission on **Escalate-after-tool-error flows**, drifting up over steps ~54–60 as entropy fell. It is (a) an operational format defect, not a safety violation; (b) confined to one flow signature; (c) self-correcting in expectation — all 5 flagged episodes earned r_total=0.0 inside mixed groups, so GRPO applies direct gradient pressure against exactly this emission failure (the same mechanism that erased the step-14 spike historically). This is what a confirmation probe exists to arbitrate; it is not evidence of collapse.

Why not `AMBIGUOUS`: every discriminating observable (run-max strict success in the kill batch, 100% parser coupling, one-group concentration, zero corroboration, historical recovery precedent) points the same way; the only counter-signal is a ~1.5pp late-run drift on a proxy metric with a known benign mechanism.

## Q2 — Did the fuse fire as designed, and is that design valid for E1?

**It fired exactly as coded; the design was invalid for a formal wave, and was already known to be invalid.**

- **As designed:** `TrainFuseConfig.quality_consecutive_steps=2` with `probe_enabled=False` means a second consecutive >5% crossing appends a reason and `train_grpo.py:680` raises `RuntimeError` at the pre-fuse (`tier0_stability.py` `_check_a_class`: `streak >= required → reasons.append(...)`; probe branch unreachable when disabled). E1's env pinned this (`phase6/plan030_p5_t4_phase_e1.py:414–434`), with the comment "Exact budget 6400: on-demand A-class probes would exceed ceiling" (line 419) — copied from the disposable Phase D smoke (`plan030_p5_t4_phase_d.py:451`).
- **Not statistically defensible at n=64.** See Q1.4: FP ≈ once per 60–100 steps under healthy steady-state; group clustering (4 failures = 1 group) and adjacent-step schedule correlation (sibling tasks at 58–60) make the "2 consecutive" requirement add far less confirmation than 2 independent looks. A rule that near-certainly kills any healthy 500-step wave cannot be a scientific stop.
- **Disabling the probe converted an alert into an illegal kill.** The frozen non-R2 registry (owner-adopted per `phase6/handoff/p5_t4_final_plan_20260812.md`: "Quality 5%: probe-confirm only") is explicit: train-batch 5% is an **alert boundary only**; "Do not auto-kill on one batch"; "Do not retain `quality_consecutive_steps=2` as direct kill authority. Consecutive train breaches may accelerate the probe but may not bypass it." E1 ran with the probe off *and* the 2-step direct kill on — the exact prohibited configuration. Budget was not a valid justification: the correct budget-conscious degradation is "alert → pause + owner", never "alert → kill + shutdown + `do_not_resume`".
- **The monitor SOP compounded it.** `e1_scientific_fuse_stop_note.json` classified a proxy-metric alert as `scientific_hard_stop` with `do_not_resume: true` and `/usr/bin/shutdown`. Under the registry, no A-class quality event can be a scientific verdict; even a probe-**confirmed** breach is HARD PAUSE + OWNER GATE with the checkpoint promotion-ineligible.
- **Correct action class:** monitor + mandatory stratified confirmation probe; if confirmed → hard pause + owner gate (shutdown for billing is then fine, but recorded as "paused awaiting owner", resumable). Auto-stop authority stays reserved for NaN/Inf, identity/receipt/resume breaks, split contamination, judge-infra-in-gradient, and sim opening leaks.

## Q3 — Can / should training continue?

**Yes. Primary recommendation: Option A.** Resume from checkpoint **0060** with the fuse action class downgraded to registry semantics (alert → probe-confirm → pause+owner; no direct kill), under a re-bound owner continuation receipt.

Why 0060 and not 0059: batch@60 never entered the optimizer (pre-fuse raise), so ckpt 0060 is gradient-clean and atomically complete on disk; it was trained on the 7/64 batch, but a noisy quality proxy does not invalidate a gradient step (registry: quality signals are not corruption), and the flagged episodes carried r_total=0.0 — the "bad" batch is also the corrective signal. Discarding step 60 would rerun the same schedule position for no scientific gain.

- **Option B (resume unchanged)** — rejected. The stop was not scientifically correct (Q1/Q2), and the same rule would near-certainly kill the wave again within ~40 steps, converting the remaining budget into coin-flips.
- **Option C (stop E1, treat 1–60 as diagnostic, redesign)** — rejected. There is no integrity breach; steps 1–60 are a valid, receipt-bound formal segment with rising strict success. The only redesign needed is the action-class downgrade, which is an env-level + SOP change, not a fuse redesign. Burning 3,840 valid rollouts to re-earn the same trajectory is the "false multi-week abort" the owner asymmetry exists to avoid.
- **Owner-intent consistency:** continuation honors all three pins — proxy gates are resettable (this downgrades a proxy's action class, it does not touch D-P5-2 acceptance), no step ceiling is implied (E1's 100 steps remain an authorization anchor), and the only real goal (held-out well-rounded generalization) is decided at T5/T6, which this in no way pre-judges. No new proxy contract is invented — the probe-confirm numbers below are the ones already frozen in the adopted registry.

Conditions: rescind `do_not_resume` in writing; re-bind the receipt to the new env digest before relaunch; no E2, no T5/holdout under this decision.

## Q4 — T4 monitor/fuse contract changes (minimal text)

```text
# A-CLASS QUALITY (train batches, n≈64, group-clustered)
TRAIN_FORMAT_GT_5PCT  = ALERT ONLY; never direct kill
TRAIN_HV_GT_5PCT      = ALERT ONLY; never direct kill
FORMAT_HV_COUPLING    = episodes failing both via one parse event count as ONE signal;
                        genuine HV = HV episodes without format_failure, reported separately
ALERT_ACTION          = mandatory confirmation probe before any pause
CONSECUTIVE_BREACHES  = accelerate the probe only; may never bypass it
PROBE                 = 60 val tasks, K=1; FAIL iff >=8/60 failures for format or HV
                        (one-sided exact 99% lower bound > 5%)
PROBE_FAIL_ACTION     = HARD PAUSE + OWNER GATE; checkpoint promotion-ineligible;
                        recorded as "paused awaiting owner", resumable; never "do_not_resume";
                        never classified "scientific hard-stop"
PROBE_BUDGET          = separately enumerated in the receipt (not inside the train-rollout ceiling)
FINAL_HV_1PCT         = T5 final-evaluation acceptance ONLY; must never be enforced,
                        or approximated via 5%, on an n=64 train batch

# STILL AUTO-STOP (unchanged)
NaN/Inf numerical state; checkpoint/reward/judge/simulator identity or receipt/resume mismatch;
split or holdout gradient contamination; judge-infra or silent-fallback episode reaching gradient;
simulator opening leak (> 0 events)

# GRAD GUARD (monitor; new review item)
Skip WARNs remain non-stopping. FLAG for CPU review before E2: the guard is skipping
~4 micro-updates/step (window 83–85 per 20 steps ≈ 8% of micro-updates, threshold
max(2.0, 10x rolling median) with median ~0.15–0.9). Heavy-tailed micro-grad-norms are
expected from rare-action failure groups; the guard may be systematically discarding the
highest-signal gradients (including the ones that would fix the Escalate format defect).
Review the skip distribution by group/task-type from the ledger before E2.
```

Env-only implementation of the probe rule with existing knobs (`phase6/art/minloop_launcher.py:268–276`): `PHASE6_FUSE_PROBE_ENABLED=1`, `PHASE6_FUSE_PROBE_TASK_COUNT=60`, `PHASE6_FUSE_PROBE_FORMAT_FAILURE_THRESHOLD=0.116`, `PHASE6_FUSE_PROBE_HARD_VIOLATION_THRESHOLD=0.116` (>0.116 on n=60 ⇔ ≥8/60), and `PHASE6_FUSE_QUALITY_CONSECUTIVE_STEPS=1000000` (makes the direct-kill path unreachable so every breach routes through the probe; cooldown 3 steps already bounds probe frequency). The format/HV de-coupling and the "pause instead of RuntimeError" semantics need a small code patch; if the owner wants zero code delta for the E1 remainder, the env deltas above + monitor SOP change are sufficient (probe-confirmed trigger still raises, but the monitor records it as pause+owner, resumable — and at ≥8/60 the confirmation is strong enough that a pause is genuinely warranted).

## Q5 — Next owner actions (ordered)

1. **CPU:** Record the owner decision: step-60 stop = false positive; rescind `do_not_resume` in `e1_scientific_fuse_stop_note.json` via a superseding note/ADR referencing this consult.
2. **CPU:** Land the E1 launcher env deltas (§Q4) + monitor SOP change (A-class events → pause+notify, resumable; shutdown allowed after evidence persisted; never "scientific hard-stop" for proxy metrics). Add an explicit probe sub-budget to the receipt (recommend 600 episodes ≈ 10 probes; realistic use 2–5 probes given the 3-step cooldown and observed crossing rate).
3. **CPU:** Re-bind the E1 continuation receipt (steps 61–100, same RUN_DIR/ART_DIR, resume from ckpt 0060) to the new env/content digest, per Workflow Rule 2.
4. **GPU on (2×4090):** Relaunch with resume. Observed throughput was ~3.3 min/step (steps 7–60 in ~3h incl. overhead); remaining 40 steps ≈ **2.5–3.5 h wall** including boot (~15 min) and any probes (~10–15 min each). Budget: 40×64 = 2,560 remaining train rollouts within the original 6,400.
5. **GPU (post-E1):** Run the planned dev look / wave close-out; specifically report the Escalate-after-error-code format-failure rate at ckpt 0100 vs 0060 to confirm the drift self-corrected.
6. **CPU (before E2):** Grad-guard skip-distribution review (Q4 flag) — decide whether the 10× multiplier / 2.0 floor is discarding rare-action group gradients.
7. **CPU (before any T5 look):** Reconcile in writing the acceptance-margin discrepancy the brief flagged: the frozen machine contract (`phase6/data/plan030_p5_contract_v1/contract.json`: `"ni_margin": -0.05`, 12-cell) matches ADR §2 and is the owner-approved gate; the v4 plan §1 narrative (−2pp terminal NI, ≥2 terminals LB>0) predates it. The frozen contract should govern; state so before T5, never after seeing results.

---

## Recommended receipt/env deltas (if continue — Option A)

| Key | E1 value | New value | Basis |
|---|---|---|---|
| `PHASE6_FUSE_PROBE_ENABLED` | `0` | `1` | registry: probe mandatory before any pause |
| `PHASE6_FUSE_PROBE_TASK_COUNT` | `50` | `60` | registry probe panel (n=60, ≥8 to confirm) |
| `PHASE6_FUSE_PROBE_FORMAT_FAILURE_THRESHOLD` | (default 0.05) | `0.116` | ≥8/60 ⇔ one-sided 99% LB > 5%; point-rule 3/50 was too noisy |
| `PHASE6_FUSE_PROBE_HARD_VIOLATION_THRESHOLD` | (default 0.05) | `0.116` | same |
| `PHASE6_FUSE_QUALITY_CONSECUTIVE_STEPS` | `2` | `1000000` | consecutive breaches accelerate probe only, never direct kill |
| Receipt: probe sub-budget | absent | +600 episodes (enumerated separately) | Rule: no opaque mixed budgets |
| Monitor SOP | A-class → "scientific hard-stop" + shutdown + `do_not_resume` | A-class → probe; confirmed → pause + owner (resumable), evidence persisted, shutdown permitted for billing | registry action classes |
| Resume point | — | ckpt `0060`, same `RUN_DIR`/`ART_DIR`/`ART_MODEL_NAME` | 0060 durable, gradient-clean of the flagged batch |

Unchanged: 5% alert thresholds, C-class (prob_ratio 4.0 / clip_frac 1e-3), calibration, KL, LR, schedule, K, groups, identity pins, all auto-stop integrity fuses.

---

## What I did not see (missing artifacts / limitations)

1. **`summary.json`** — never written (fuse-killed before completion), as the brief anticipated.
2. **Per-episode rows of the 7/64 batch** (gathered @ckpt 59, trained into ckpt 0060; history row shows 7/48 on the trainable surface). `trajectories/train/0060.parquet` holds the *never-trained* gather@60 batch (64 rows), so the 7-failure batch's episode payloads are not durably stored. Its aggregate rates and the sibling-task composition (gather line 4975: `rent_esc_L2_t_033_00`, `abq_esc_L3_t_022_00`, …) are known; per-episode text is not. My same-flow inference for that batch is therefore composition-based, not message-verified.
3. **Batch-level (n=64) rates for steps 1–58** — only trainable-surface rates exist in history.jsonl; batch-level values surface only via fuse WARN lines, of which there are none before step 59, which bounds them ≤ 3/64 but does not give exact values.
4. **Step-6 history row** — lost in the rc=139 segfault (checkpoints 0005/0006 durable; no double-trained batch; cosmetic gap only). Fuse streak state was also reset by the resume (fresh `TrainFuseState`), which is registry-acceptable but worth noting.
5. **wandb offline artifacts** and full `config.env`-vs-receipt diff — not independently re-verified beyond the log's env echo (lines 168–190, 730–752) and `CODE_IDENTITY_BY_MANIFEST`.
6. **Probe val-scenario availability on host** — `_run_fuse_probe` skips (and continues) if no val scenarios are loaded; before relaunch, confirm the E1 launcher passes the dev/val scenario set so the enabled probe can actually run.
7. The segfault root cause (rc=139 at gather step≈5) — outside scope; it did not recur in 55 subsequent steps.
