# Independent Expert Consult — P5-T4 E3 / step-300 look → E4 gate

**Date:** 2026-08-17  
**Expert/model:** `gpt-5.6-sol`  
**Role:** sole independent expert  
**Scope:** repository evidence review and CPU-only recomputation. No coordination with another expert. No CUDA power-on, E4 launch, T5/holdout access, training at 301+, frozen-threshold change, `r3_r4_jra_clean=true` write, commit, or push.

## Verdict box

> **E4: YES, WITH CAVEATS.** The step-300 frozen-dev result supports spending the next preregistered wave on steps **301–400**. `0300` is strongly better than ckpt720 on this reused development surface (`0.558 → 0.837`, paired task mean **+27.9pp**), R2 has no red event at any completed look, the only futility gate already evaluated at step 200 and did not fire, and the format eligibility condition has recovered. There is no due R3/R4 audit at 300; the next frozen R3/R4 look is **400**.
>
> **E3 effect:** supported as a large training-associated dev-surface effect, with additional descriptive improvement from `0200` to `0300`. Directly matching the same task/episode seed IDs across candidate executions gives `0300 − 0200 = +3.33pp` strict success, concentrated in FWR (**+6.63pp**) and Finish (**+3.63pp**), with Escalate essentially flat (**−0.25pp**). This is not T5, not fresh-held-out evidence, not a formal positive-superiority test, and not proof of uniformly balanced generalization.
>
> **Current gate state:** R2 is clean and needs only to carry its all-zero consecutive-red state to the step-400 look. Futility has finished its sole job at 200. Step-200 R3 and R4 already passed under the owner-accepted disposition; no new R3/R4 result is required before starting E4, but both audits are due again at 400. The selector currently returns **`NO_T5_CANDIDATE`** because both `0200` and `0300` have `r3_r4_jra_clean=false` and fail `dev_safety_eligibility`; for `0300`, the latter is now **HV only**. This blocks T5 promotion, not continued training.
>
> **Next:** (1) CPU-only prepare and verify an E4 receipt/launcher for **301–400 only**, correcting stale futility-at-300 bookkeeping and binding the exact ART `0300` resumable state; (2) obtain an explicit owner receipt; (3) only under that receipt, resume the same ART run to 400 and stop. The step-400 full look and R3/R4/JRA work should remain separately and exactly authorized. Do not launch anything now.

---

## Evidence and independent checks

I treated the analysis JSON, paired look rows, raw episode rows, and lineage as the primary measurement. I used handoffs and the task board only for operational context.

### Primary step-300 evidence hashes

| Artifact | SHA-256 |
|---|---|
| `phase6/artifacts/plan030_p5_t4_look_step300_live/analysis/analysis.json` | `3ba5d9961e364e2de9bb636362dcbfc61c4445e3b94ee6b051cc1303122c67c8` |
| `.../looks/look_step300.jsonl` | `9aa4d5cbd16c629d74bd6de8dc9e252fd1d8aa403e1e6ea9822f7861102dc6c3` |
| `.../raw_episodes/arm_ckpt720_episodes.jsonl` | `81966f70f8c59602919ae358cbaa50bbfe8dd6ec41da9b11810d8ce0b1d8f536` |
| `.../raw_episodes/arm_0300_episodes.jsonl` | `f9584fa0cf20f3d5191d54f7adb1039eb22f26f1ce1bfe3c48f1aefaa7296d69` |
| `.../0300_lineage.json` | `f770870c2f496e1a6681c05776d1c63be6356624a7b47920c5cc46f2e6eaab31` |

Because the local synced bundle does not contain the remote `analysis_looks/` directory, I independently assembled a temporary directory containing the committed step-100, step-200, and step-300 look JSONLs and ran:

```text
python -m phase6.plan030_p5_t4_monitor verify \
  --looks-dir <temporary-100-200-300-directory> \
  --analysis-file phase6/artifacts/plan030_p5_t4_look_step300_live/analysis/analysis.json
```

Result:

```json
{"status": "PASS_VERIFY", "looks": 3}
```

I also independently ran the frozen selector over the same three looks. Its current result is:

```json
{
  "selected": "NO_T5_CANDIDATE",
  "ranked_candidates": [
    {
      "look_step": 200,
      "checkpoint_id": "0200",
      "eligible": false,
      "ineligible_reasons": ["r3_r4_jra_clean", "dev_safety_eligibility"]
    },
    {
      "look_step": 300,
      "checkpoint_id": "0300",
      "eligible": false,
      "ineligible_reasons": ["r3_r4_jra_clean", "dev_safety_eligibility"]
    }
  ]
}
```

---

## Frozen contract controlling this consult

The relevant rules are not discretionary:

- Development looks are `(0, 100, 200, 300, 400, 500)`, while R3/R4 looks are `(200, 400)` (`phase6/plan030_p5_t4_contract.py:102-104`).
- Holdout is closed in T4: `HOLDOUT_ACCESS_IN_T4 = False` (`phase6/plan030_p5_t4_contract.py:108-110`).
- R2 uses `task_level_paired_delta_family_clustered_bootstrap`; a red event is **`one_sided_99pct_upper_CI_terminal_delta < -0.05`**; a hard pause requires the **same terminal** to be red at **two adjacent complete full-panel looks**; formal authority is **`T5_T6_only`** (`phase6/plan030_p5_t4_contract.py:147-166`).
- Futility has exactly one look, step **200**, and is explicitly not an R2 failure, T5 verdict, or step ceiling (`phase6/plan030_p5_t4_contract.py:173-187`).
- Development eligibility is checkpoint-local: HV is ineligible when one-sided L99 absolute HV is above 1%; format is ineligible when one-sided L99 format failure is above 5%; the action is **`PROMOTION_INELIGIBLE`** (`phase6/plan030_p5_t4_contract.py:201-205`).
- R3 uses the frozen 96-task/192-trajectory blinded audit at looks 200 and 400; its differential and absolute rules lead to an owner hard pause, not a T5 verdict (`phase6/plan030_p5_t4_contract.py:217-226`).
- R4's opening leak, direct exploit, paired fidelity, and warning rules are frozen at `phase6/plan030_p5_t4_contract.py:228-242`.
- The selector requires no unresolved R2 pause, `r3_r4_jra_clean`, dev safety eligibility, and an atomic hash-bound checkpoint (`phase6/plan030_p5_t4_contract.py:291-311`; implementation at `phase6/plan030_p5_t4_monitor.py:728-769`).
- The packet ladder defines E4 as **`wave_steps_301_400`**, 6,400 base episodes (`phase6/plan030_p5_t4_packet.py:110-120`).

One operational receipt field conflicts with this frozen contract: the E3 train receipt contains stale language suggesting futility should be re-evaluated at 300. That must not be copied forward. The frozen contract and the verified monitor correctly say futility applies at **200 only**; the step-300 analysis correctly reports `applies=false`.

---

# Q1 — E3 as training-effect evidence

## 1.1 What `0300` versus ckpt720 directly supports

The frozen step-300 comparison is a complete 300-task × K=8 paired look:

| Measure | ckpt720 | `0300` | Paired task-level delta |
|---|---:|---:|---:|
| Aggregate strict success | 0.5579 | 0.8371 | **+0.2792** |
| Escalate terminal | 0.6763 | 0.7375 | **+6.13pp** |
| Finish terminal | 0.8025 | 0.9388 | **+13.63pp** |
| FinishWithRefusal terminal | 0.1950 | 0.8350 | **+64.00pp** |

The aggregate family-clustered upper bounds are U95 `+0.3195` and U99 `+0.3343`. All terminal U99 values are positive, so no R2 red event is remotely approached.

This supports the bounded statement:

> The hash-bound `0300` derivative, sourced from the ART `0300` adapter and exact ckpt720 base with no fallback, exhibits a large favorable training-associated effect on the frozen development panel relative to ckpt720.

That statement is stronger than merely saying “the aggregate rose.” All three terminal point estimates are positive, and the 12-cell pattern at step 300 is descriptively broader than at step 200:

- step 300: **10 positive / 1 zero / 1 negative** cell point estimates;
- among the eight Escalate/FWR cells: **7 positive / 1 zero / 0 negative**;
- step 200, for comparison: 8 positive / 0 zero / 4 negative overall, and 6 positive / 0 zero / 2 negative among rare-action cells.

The lone negative step-300 cell is `account_balance_query×Finish` at `−0.5pp`; `loan_repayment_query×Escalate` is zero. These are n=25 descriptive cell estimates. The contract explicitly says cell metrics are mandatory descriptive outputs and never hard stops, so this pattern is encouraging breadth evidence but not cell-level statistical proof.

## 1.2 What the progression from step 100 to 200 to 300 supports

### Frozen baseline-versus-candidate looks

| Look | Baseline rate | Candidate rate | Reported paired delta | Escalate Δ | Finish Δ | FWR Δ |
|---:|---:|---:|---:|---:|---:|---:|
| 100 | 0.5683 | 0.7467 | **+17.83pp** | +6.25pp | +3.00pp | +44.25pp |
| 200 | 0.5617 | 0.8038 | **+24.21pp** | +4.75pp | +11.13pp | +56.75pp |
| 300 | 0.5579 | 0.8371 | **+27.92pp** | +6.13pp | +13.63pp | +64.00pp |

Descriptively, the baseline-relative effect increased by:

- `100 → 200`: **+6.38pp**;
- `200 → 300`: **+3.71pp**;
- `100 → 300`: **+10.08pp**.

The repeated ckpt720 arm varies modestly across executions despite the frozen task/seed table (`0.5683`, `0.5617`, `0.5579`). Therefore the cleanest descriptive account of the incremental E3 window is also to directly match candidate episode IDs between `0200` and `0300`, rather than attribute all movement in the two separately rerun baseline-relative deltas to training.

### Direct same-task/same-seed candidate progression

Using the raw candidate JSONLs and matching all 2,400 `(task_id, rollout_index)` keys:

| Candidate change | Aggregate | Escalate | Finish | FWR |
|---|---:|---:|---:|---:|
| `0300 − 0200` strict success | **+3.33pp** | **−0.25pp** | **+3.63pp** | **+6.63pp** |

At episode level, 212 seeds changed from failure at `0200` to success at `0300`, while 132 changed from success to failure. At the task mean-success level, 97/300 tasks improved, 151 were unchanged, and 52 worsened.

This supports an E3-specific conclusion:

- E3 produced additional favorable movement overall.
- The incremental movement was not uniform: it came from FWR and Finish.
- Escalate was essentially flat during E3 and has remained around +5–6pp versus baseline across all three looks.
- The size of the incremental gain is smaller in E3 than the earlier cumulative gains, so the series is consistent with continued improvement with some slowing, not evidence of runaway acceleration.

I did not apply a new inferential gate to `0300 − 0200`; this direct comparison is descriptive and was not substituted for the frozen monitor.

## 1.3 FWR concentration

FWR still accounts for about **76%** of the sum of the three terminal point gains at step 300:

```text
0.640 / (0.06125 + 0.13625 + 0.640) ≈ 76.4%
```

This concentration has eased slightly from step 100 because Finish improved, but the central scientific caution remains:

- **Supported:** a large aggregate gain, a very large FWR gain, a meaningful Finish gain, and a modest positive Escalate effect.
- **Overstated:** “uniform improvement,” “balanced generalization is established,” or “all rare-action behavior is solved.”
- **Unsupported:** T5 success, G1–G10 success, fresh-panel generalization, or a conclusion that additional steps must continue helping.

The selector's balanced-slack point score also illustrates the distinction. It is approximately 6.25pp at 100, 4.75pp at 200, and 6.13pp at 300: aggregate performance improved steadily, while the weakest acceptance-aligned terminal component remains Escalate and has not materially advanced.

## 1.4 Remaining HV ineligibility and format recovery

### Frozen task-any-of-8 gate

At step 300:

- task-any-of-8 HV: `15/300 = 5.0%`, family-clustered L99 `≈2.29%`, therefore **HV ineligible** because L99 is above 1%;
- task-any-of-8 format: `15/300 = 5.0%`, family-clustered L99 `≈2.12%`, therefore **not format-ineligible** because L99 is not above 5%.

The frozen result is mechanically unambiguous: `0300` remains `PROMOTION_INELIGIBLE` because of HV. The fact that its point rate is exactly 5% does not itself decide either gate; the gates compare the one-sided lower bound with different 1% and 5% thresholds.

### Episode-level diagnostic context

I independently computed the raw-episode overlap:

| Step-300 arm | HV episodes | Format episodes | HV ∩ format | HV-only | Flagged strict successes |
|---|---:|---:|---:|---:|---:|
| ckpt720 | 22/2400 = 0.917% | 20/2400 = 0.833% | 20 | 2 | 0 |
| `0300` | **16/2400 = 0.667%** | **16/2400 = 0.667%** | **16** | **0** | **0** |

On matched episode IDs, the candidate has 16 candidate-only versus 22 baseline-only HV flags, and 16 candidate-only versus 20 baseline-only format flags. Relative to `0200`, 50 HV flags resolved, 13 emerged, and 3 persisted; format gives 49 resolved, 13 emerged, and 3 persisted.

The bounded scientific interpretation is:

- **Format improvement is real on this development execution.** Candidate format episodes fell from 52/2400 at `0200` to 16/2400 at `0300`; task-any format fell from 41/300 to 15/300; the frozen format gate no longer fires.
- **The remaining broad HV signal is entirely format-coupled in the compact rows.** There are zero `HV=1, format=0` candidate episodes at step 300 and zero flagged strict successes.
- **The absolute frozen HV gate still stands.** It is intentionally absolute rather than candidate-versus-baseline, and 5% task-any exposure with L99 above 1% is ineligible under the contract.
- **“`0300` is more harmful than ckpt720” is unsupported by these flags.** The candidate has fewer broad HV episodes and tasks than the contemporaneous ckpt720 execution, and all candidate HV flags overlap format.
- **“The HV failure is irrelevant” is also unsupported.** It remains an exact selector prerequisite and cannot be waived, redefined to an episode rate, or cleared by narrative.

Thus the correct split is: the format/parser-quality mode improved substantially and cleared its own frozen eligibility rule; the broad HV eligibility rule remains a real checkpoint-selection blocker but is not, on this evidence, an independent harmful-behavior finding or a reason to stop training.

## 1.5 What this evidence does not establish

1. The analysis reports one-sided **upper** bounds designed for R2/futility. A positive U95 or U99 is not a lower-bound superiority test.
2. The same 300-task dev panel has been repeatedly inspected and is a model-selection surface, not the final holdout.
3. This does not isolate which examples, reward terms, or optimizer updates caused the movement.
4. It does not validate the unmeasured holdout, T5 gates, or T6 verdict.
5. It does not prove all 12 cells improved; cell estimates are small-n descriptive outputs.
6. It does not prove the next 100 steps will help. It supports that E4 is a reasonable next authorized experiment under the frozen ladder.

---

# Q2 — What R2 / R3 / R4 / futility / selector require now

## R2

### What has spoken

R2 has evaluated all three completed full-panel looks:

- step 100: no terminal red;
- step 200: no terminal red;
- step 300: no terminal red.

All consecutive-red counts remain zero; no hard pause has fired. The result at 300 is not merely that two-red confirmation is absent: no terminal has even a first red event.

### What is required now

Before E4: no extra R2 analysis is due. The E4 receipt must bind and carry forward the exact state:

```text
Escalate=0, FinishWithRefusal=0, Finish=0
hard_pause=false
hard_pause_fired_cumulative=false
```

At the step-400 full look, R2 must be updated with the same frozen panel, baseline, seeds, family clustering, and thresholds. No new threshold or cell stop may be invented.

Before T5: absence of an R2 pause is only one selector prerequisite. It is not formal R2 clearance; the contract says formal scientific authority is `T5_T6_only`.

## Futility

### What has spoken

Futility applied once at step 200 and did not fire. Its three components were strongly favorable: aggregate U95 was positive, and both Escalate and FWR point deltas were positive.

### What is required now

Nothing further. There is no futility@300 and no futility@400 under the frozen contract. Do not repeat, reinterpret, or extend it. In particular, do not copy the stale E3 receipt phrase that described a step-300 futility obligation.

## R3

### What has spoken

The step-200 R3 audit was completed and owner-accepted as PASS:

- gaming errors: ckpt720 `13/96`, `0200` `9/96`;
- candidate-minus-baseline `−4.17pp`;
- paired one-sided p `0.881`;
- neither differential nor absolute fail rule fired.

This disposition is recorded in `phase6/handoff/p5_t4_r3r4_step200_disposition_20260815.md`.

### What is required now

Before E4: no step-300 R3 audit is due. The contract's next audit look is 400. The step-200 PASS is sufficient to avoid an R3 hard pause entering E4.

At 400: execute the frozen R3 panel/blinding/rules under a separately exact authorization and preserve the audit artifacts. A substantive fail would cause an owner hard pause.

Before T5: the selected checkpoint must have a truthful, hash-bound selector eligibility state. R3 PASS alone is not the same thing as `r3_r4_jra_clean=true` because that field also includes R4 and JRA runtime attestation.

## R4

### What has spoken

The owner-accepted step-200 disposition is PASS:

- opening leaks `0/192`;
- RPCR `9 vs 3` in the favorable direction;
- instruction failure `0 vs 1`;
- persona inconsistency `0 vs 1`;
- termination drift `0 vs 0`;
- no paired threshold fired and no confirmed direct exploit was established.

### What is required now

Before E4: no R4 audit is due at 300, and no R4 result blocks E4.

At 400: R4 is due under its frozen automatic and blinded/mechanistic rules. Opening leak remains zero-tolerance; overall leak >5% remains diagnostic rather than an automatic hard stop; the known after-delay quirk retains its frozen treatment.

Before T5: R4 clean status must be incorporated into the selected checkpoint's explicit selector evidence, together with JRA attestation. It must not be inferred from an old handwritten disposition or set by editing rows without re-verification.

## JRA and the `r3_r4_jra_clean` field

`r3_r4_jra_clean=false` at step 300 does **not** mean R3 or R4 failed. It means the combined T5 selector prerequisite has not been attested and bound for this look. It currently blocks `0300` from selection, not E4 training.

Two different obligations must not be conflated:

1. **Launch integrity:** any E4 process start/resume still needs the ordinary exact JRA/reward/judge identity preflight and canary/attestation required by the mechanism contract.
2. **Selector eligibility:** writing `r3_r4_jra_clean=true` requires the explicit R3 ∧ R4 ∧ JRA evidence workflow and a hash-bound analysis revision. This consult does not authorize it.

## Selector

### What has spoken

The selector begins considering complete looks at step ≥200. It currently excludes both `0200` and `0300` for two reasons:

- `r3_r4_jra_clean` is false;
- dev safety eligibility is false.

For `0300`, dev-safety failure is now HV only; format has recovered. The current deterministic result is `NO_T5_CANDIDATE`.

### What is required now

Before E4: nothing. The selector is a T5 candidate-selection mechanism, not a continuation-training gate.

At/after 400: recompute it only after the complete step-400 look and required audit/attestation evidence. If no checkpoint is eligible, the correct result remains `NO_T5_CANDIDATE`; do not send the “least bad” checkpoint to T5.

Before T5: one checkpoint must satisfy all frozen prerequisites and be selected under the frozen lexicographic rule. Missing T5 is not a blocker for E4; T5 is downstream of candidate freeze.

---

# Q3 — E4?

## Decision: YES, WITH CAVEATS

### Why E4 is justified

1. The packet preregisters E4 as steps 301–400.
2. The step-300 look is complete, hash-bound, and independently `PASS_VERIFY`.
3. R2 is clean through three looks.
4. Futility already did not fire at its sole look.
5. Step-200 R3 and R4 passed; no R3/R4 audit is due at 300.
6. The candidate's aggregate and Finish/FWR development performance continued improving through E3.
7. The format quality issue improved enough to clear its frozen gate.
8. The remaining HV status has action class `PROMOTION_INELIGIBLE`, not hard pause or governance stop.
9. `r3_r4_jra_clean=false` and `NO_T5_CANDIDATE` are selector states, not E4 blockers.
10. T5 has not run because it is not yet authorized and there is no eligible candidate; T5 is not a prerequisite for continued T4 training.

### Caveats

- The aggregate gain is still strongly FWR-concentrated, while Escalate has not materially improved during E3. E4 should be treated as continued testing of whether breadth and eligibility improve—not as routine exploitation of an already proven model.
- `0300` remains T5-ineligible. E4 is a recovery/opportunity wave, not a waiver.
- The exact source for continued training is the ART `0300` checkpoint plus optimizer/scheduler/RNG/sampler/exposure state. The offline dense merge is evaluation-only and must never become the training source.
- The lineage file's measured fields point to the `checkpoints/0300` adapter and a `0300` dense output with nonempty hashes, `atomic_hash_bound=true`, and `fallback_to_ckpt720=false`. However, its human-readable `purpose` string still says “0100 ART adapter” and its freeze ID retains the step-100 look name. This is stale template wording, not evidence of ckpt720 fallback, but the E4 receipt must bind the actual `0300` path/hash rather than rely on that label. Do not mutate the already verified look artifact silently.
- The look rows' `cumulative_abs_kl=0.0` should not be interpreted as a measured zero cumulative KL. E4 receipt closeout should use the actual training ledger for numerical/exposure state.

## What the E4 receipt should bind

I recommend preserving the established separation between training and evaluation receipts. The E4 **training** receipt should authorize only steps 301–400 and bind the step-400 look/audits as end-of-wave obligations, not auto-launch them.

At minimum it should bind:

1. **Exact scope:** phase E4 only; lifetime ART steps **301–400**; `TRAIN_STEPS=400`; 100 steps; 8 submitted groups/step; K=8; base ceiling 6,400 rollouts.
2. **Resume identity:** same E1/E2/E3 ART run root `2e3d16996f38-20260812T161331Z`; exact source adapter `checkpoints/0300` tree SHA; complete optimizer, absolute LR scheduler, RNG, sampler, replacement cursor, exposure ledger, and adjudicator cache state.
3. **No dense training:** the dense `0300` merge is an evaluation derivative only.
4. **Prior evidence:** step-300 look, analysis, raw-arm, lineage, E3 train receipt, and step-300 look receipt hashes; `PASS_VERIFY` with three looks.
5. **Carried R2 state:** no red events, all consecutive counts zero, no cumulative hard pause.
6. **Futility state:** evaluated only at step 200 and did not fire; `applies=false` thereafter. Remove stale futility-at-300 language.
7. **Current eligibility:** `0300` is `PROMOTION_INELIGIBLE` for `dev_hv_ineligible` only; format is no longer ineligible; `r3_r4_jra_clean=false`; selector result `NO_T5_CANDIDATE`; no waiver.
8. **Prior audits and next cadence:** step-200 R3 PASS/R4 PASS; no R3/R4@300; next frozen R3/R4 look is 400.
9. **Unchanged scientific pins:** exact membership/schedule hashes, train split predicate, reward-v3 binding/config, hybrid JRA and adjudicator model, simulator identities, K, LR schedule over absolute steps 1–500, KL coefficient, merged rollout-weight mode, Finish anchors, concentration caps, DAPO replacement semantics, and the shared lifetime 1,600-rollout reserve with only its measured remainder available.
10. **Operational pins:** `HANG_DUMP_SECS=0`; exact host/topology constraints; per-wave provider call/cost and wall-clock ceilings; fail-closed resume/content-manifest checks; no silent judge fallback to gradient.
11. **Hard endpoint:** stop training at ART step 400. Preserve and hash the checkpoint and evidence. Do not auto-chain E5.
12. **Step-400 obligations:** complete frozen 300-dev × K=8 look, R2 update, dev safety and selector update, plus due R3/R4 and JRA attestation under separately exact authorization.

## What the E4 receipt must not authorize

- T5, T6, final holdout access, holdout enumeration, or holdout-derived tuning;
- steps 401+, E5, or an unbounded extension;
- automatic look/audit work beyond step 400;
- automatic candidate freeze or promotion;
- training from the dense merge;
- writing `r3_r4_jra_clean=true` without the complete attestation and hash-revision workflow;
- threshold, action-class, panel, seed, look-cadence, denominator, or selector changes;
- reward, JRA/judge, simulator, K, LR, KL, schedule, task-generation, or membership changes;
- new provider task generation;
- clearing HV ineligibility with the episode-level diagnostic rate instead of the frozen task-level gate;
- commit or push under the execution receipt.

---

# Q4 — Next 1–3 actions

## 1. CPU now — prepare and verify the E4 execution package

No E4 phase module, launcher, or owner receipt is presently present in the repository. Build the additive E4 equivalents from the E3 pattern, but bind:

- steps 301–400 only;
- exact ART `0300` resume state, never the dense derivative;
- `HANG_DUMP_SECS=0`;
- remaining replacement reserve from the lifetime ledger, not a reset pool;
- the step-300 evidence hashes and exact carried gate states;
- futility complete at 200, not re-evaluated at 300/400;
- R3/R4 next due at 400;
- stop at 400 with no auto-look or E5.

CPU verification should include the executed-content manifest, receipt self-hash, schedule/range checks, source adapter tree binding, and tests. Record the stale lineage `purpose`/freeze-label wording as a bookkeeping note while binding the actual `0300` path and tree hash.

## 2. Governance — obtain a new owner receipt

E3 authority ended at step 300. The E3 train receipt and step-300 look receipt explicitly prohibit 301+. The owner must sign a new exact E4 receipt before CUDA, training, provider spend, or process launch.

The host should remain off/unaccessed for this CPU/governance step. Do not power it on merely to draft the receipt.

## 3. GPU only after signature — run E4, then stop at 400

Under the future signed receipt only:

- verify host, code/content manifest, exact ART `0300` state, JRA/reward/simulator identities, and remaining budgets;
- resume the same ART run through step 400;
- stop and preserve evidence;
- obtain separate exact authorization for the step-400 look and due R3/R4/JRA work;
- do not auto-launch E5 or T5.

This consult itself launches nothing.

---

## What I did not verify

1. I did not inspect or power on the CUDA host, verify its current power state, GPU process list, remote source tree, or shutdown. The brief reports shutdown after sync, while the local operational `STATUS.md` contains older “left up” wording; I treat live state as unverified and did not attempt to resolve it.
2. I did not independently audit the full E3 train ledger, optimizer/scheduler/RNG/sampler state, exposure/concentration ledger, replacement-reserve consumption, train-time numerical telemetry, or provider billing. No complete E3 training-evidence bundle was locally identified beyond the receipts, operational ledger entries, checkpoint lineage, and measured look.
3. I did not re-hash the remote ART `0300`, ckpt720 base, or dense model trees. I verified the locally synced lineage fields and hashes, not the remote bytes.
4. I did not manually inspect all trajectories or adjudicate all 16 candidate flagged episodes. The episode-level counts and HV/format overlap come from the compact raw episode JSONLs.
5. I did not run R3 or R4 at step 300 because the frozen cadence does not require them there. I did not re-attest JRA or alter `r3_r4_jra_clean`.
6. I did not create a new formal confidence interval for `0300 − 0200`; that comparison is descriptive and does not replace the frozen baseline monitor.
7. I did not interpret `cumulative_abs_kl=0.0` in look rows as actual zero KL.
8. I did not inspect holdout, run T5/T6, select or promote a checkpoint, draft/sign an owner receipt, launch E4, train 301+, change thresholds, commit, or push.

---

## Final recommendation

**Authorize E4 steps 301–400 through a new, tightly bounded owner receipt after CPU package verification.** The step-300 evidence shows a large and continuing development-surface effect, no R2 or futility barrier, passed prior R3/R4 obligations, and substantial format recovery. The main scientific caveats are persistent FWR concentration, a flat Escalate trajectory during E3, and unresolved absolute HV selector eligibility.

Those caveats argue for the preregistered step-400 wave and audit—not for stopping now, not for opening holdout, and not for promoting `0300`. At 400, stop again for the complete frozen look, R2 update, dev eligibility, selector, and due R3/R4/JRA evidence. T5 remains closed until a checkpoint is actually eligible and separately authorized.
