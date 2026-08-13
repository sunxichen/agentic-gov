# Independent Expert Consult — P5-T4 E1 step-100 frozen-dev look (flash)

**Date:** 2026-08-13
**Role:** independent expert consult, read + recommend only. No CUDA train, no T5/holdout, no E2 launch, no commit/push, no coordination with the other expert.
**Repo observed:** `/Users/sunxichen/Projects/agentic-gov`, branch `sunxichen/phase6-rl-exp`, HEAD `f269351` ("phase6: E1 fuse env-only: disable consecutive A-class kill").
**Host:** `ssh autodl_digitalcnzz` — **connection refused at consult time (instance powered off after E1 SOP shutdown)**, so all E1 run-root claims below are cited from the brief + repo-synced evidence + the two fuse consults, not from a fresh host read.
**Brief:** `research-proposal/expert-brief-p5-t4-e1-step100-devlook-20260813.md`

---

## Verdict box

> **Q1 — What is it:** the first full-dev measurement of E1: frozen 300-task dev panel, K=8, arm A = ckpt720 (step 0), arm B = checkpoint 0100 (step 100), task-level paired deltas with family-clustered inference, 2,400 episodes per arm (4,800 total), producing the first R2-ladder look, dev HV/format eligibility, and descriptive aggregate/terminal/12-cell deltas. It is **not** T5, not holdout, not a D-P5-2 verdict, not an E2 auto-start, not a checkpoint-selection look (selector requires ≥ step 200 + R3/R4 clean), and a single look cannot by itself fire the R2 two-consecutive hard pause.
> **Q2 — Is this how we evaluate E1 training effect:** **Yes, with precision.** It is the *only* preregistered full-dev measurement of the 1–100 wave (`VAL_INTERVAL_STEPS=0`, no mid-wave dev eval) and the first rung of the R2 ladder. It can support descriptive Δ claims, dev-safety eligibility (promotion-ineligibility only), and the first red-event observation. It **must not** claim held-out generalization (holdout is never in T4), D-P5-2 PASS, well-rounded exit, or E2 science (futility@200).
> **Q3 — Protocol:** CPU-first; freeze the dev-look manifest (300 dev tasks × K=8 × frozen per-task episode seeds) and budgets offline; re-roll the ckpt720 baseline now (no step-0 stored trajectories exist — nothing has ever evaluated dev); one GPU-on window (~2.5–3 h, 2×4090 ART dedicated, merged serving) rolls baseline + 0100 arms back-to-back; do **not** add 0059/0060 as look checkpoints (unplanned statistical looks are forbidden; use train telemetry instead).
> **Q4 — Fuse + resume validity:** steps 1–100 remain a valid scientific wave for a paired look. The step-60 A-class stop was a **contract-invalid proxy false-kill** (both fuse consults: `LIKELY_FALSE_POSITIVE`), no gradient corruption, and the 0060 env-only resume continued the same frozen schedule with absolute-step LR. Caveats: the `e1_scientific_fuse_stop_note.json` "do_not_resume" must be rescinded by a superseding note; the exposure ledger is missing the crash-boundary row (reconstruct CPU-only); fuse/grad-guard telemetry reset at resume. 0100 is not T5-selectable regardless (R3/R4 not yet audited; min candidate step 200).
> **Q5 — E2 gate:** (a) clean 100-look receipt → E2 continuation; (b) 0100 promotion-ineligible (dev HV/format, or already R3/R4-unclean) still allows E2; (c) at a *first* R2 look the only hard-pause triggers are mechanism/infra/budget (identity/receipt/split/judge contamination, NaN/Inf, judge infra burst/sustained, budget ceiling) — near-nothing scientific.
> **Q6 — Implementation gaps:** **the 300×K8 T4 dev-look eval driver does not exist.** Only train (`launch_p5_t4_phase_e1.sh --execute-train`) and the CPU monitor *consumer* (`plan030_p5_t4_monitor.py`, reads `p5_t4_look_delta` fixtures) are wired. P0 before GPU-on: dev-look manifest + seed freeze, a GPU look driver emitting `p5_t4_look_delta` rows for steps 0 and 100, dev-look budget/receipt lines (the E1 receipt has none), and the fuse-stop governance rescission.

---

## 0. Ground truth re-verified in-repo (independent of host)

| Fact | Verified value | Source |
|---|---|---|
| Dev panel | 300 tasks; 12 cells × 25; 100/terminal (Escalate 100, Finish 100, FinishWithRefusal 100); 199 families, max cluster 2 (101 cluster-2 pairs); 0 family overlap with train or holdout | recount of `phase6/data/plan030_p5_t3b_members_v1/tasks.jsonl` |
| Dev source metadata | all 300 have `may_enter_gradient=true` — executor must override by `split` (gradient predicate is `split=="train" AND may_enter_gradient==true`) | `phase6/plan030_p5_t4_contract.py:108` |
| Holdout | 1,000 tasks; `HOLDOUT_ACCESS_IN_T4 = False`; absent from any T4 path | `phase6/plan030_p5_t4_contract.py:110` |
| Look ladder | `DEV_LOOK_STEPS = (0, 100, 200, 300, 400, 500)`; step 0 = ckpt720 baseline; R2 looks = `DEV_LOOK_STEPS[1:]` | `phase6/plan030_p5_t4_contract.py:103,150` |
| R2 red event | `one_sided_99pct_upper_CI_terminal_delta < -0.05`; hard pause only on same terminal red at **two adjacent complete full-panel looks**; single-look red = MONITOR | `phase6/plan030_p5_t4_contract.py:147-160`; `phase6/plan030_p5_t4_monitor.py:144-145,547-572` |
| Futility | step **200** only; aggregate one-sided 95% upper CI ≤ 0 AND Esc & FWR point Δ ≤ 0 → owner gate; not at 100 | `phase6/plan030_p5_t4_contract.py:173-187`; `phase6/plan030_p5_t4_monitor.py:122,579-582` |
| Dev safety | HV L99>1% / format L99>5% ⇒ **PROMOTION_INELIGIBLE only** (never whole-run stop) | `phase6/plan030_p5_t4_contract.py:201-213` |
| Selector | candidates = complete full looks at step ≥ **200** + terminal checkpoint; requires r3_r4_jra_clean, atomic hash-bound, dev-safety, no unresolved R2 pause | `phase6/plan030_p5_t4_monitor.py:127`; `phase6/plan030_p5_t4_contract.py:291-310` |
| A-class quality | train 5% = alert; 60-task stratified probe (≥8/60) is decision authority; consecutive breaches accelerate probe only — never direct kill | `phase6/plan030_p5_t4_contract.py:189-205` |
| E1 receipt | `phase_E1_episodes=6400`, `phase_E2_and_beyond=false`, `probe_episodes_beyond_6400=false`, `t5_holdout=false`; **no dev-look phase or dev-episode line** | `phase6/artifacts/plan030_p5_t4_packet_evidence/owner_phase_e1_wave_receipt.json` |
| Packet ladder | E1 "wave_steps_1_100" episodes 6400; **no dev-look phase row anywhere in the ladder** | `phase6/data/plan030_p5_t4_packet_v1/request_packet.json` |
| Phase D calibration | 640 eps in ~31 min (incl. boot); adjudicator 690 live calls / 0 failures, RMB 0.488 → ≈1.078 calls/ep, ≈RMB 7.6e-4/ep | `phase6/artifacts/plan030_p5_t4_packet_evidence/phase_d_grpo_smoke10_result.json` |
| GPU topology authority | ART dedicated `trainer_gpu_ids=[0], inference_gpu_ids=[1]`, `ART_ROLLOUT_WEIGHTS_MODE=merged`, `SIM_GPU_UTIL=0.30`, agent vLLM 0.70, CPU NLI | `research-proposal/expert-consult-p5-t4-phase-d-gpu-topology-merged-serving-20260812.md` §1, §2.1 |

---

## Q1 — What is the step-100 dev look, exactly?

### 1.1 Precise specification

- **Panel:** the full frozen 300-task `split=="dev"` membership (`tasks.jsonl` sha `8fbc21c1…`): 12 task-type×terminal cells × 25, 100 tasks per terminal, 199 families (max cluster 2). Gradient-ineligible in execution regardless of the source-row `may_enter_gradient=true` flag (`contract.py:108`). No holdout anywhere (`contract.py:110`).
- **K and seeds:** K=8 on every task, with **frozen per-task episode seeds** — the R2 baseline pin is literally `ckpt720_K8_frozen_task_episode_seeds` (`contract.py:149`). This seed artifact does **not yet exist** and must be built and bound before GPU-on (see Q6 P0-1). Seed pairing is evaluation hygiene only — it earns zero prospective variance credit (r2-scheme consult §3.2, §7).
- **Arms and pairing:** step 0 arm = **ckpt720** (the pre-RL SFT start, `AGENT_PATH …/merged_4b_ckpt720`); step 100 arm = **checkpoint 0100** (E1 terminal ckpt per the brief). Task-level paired deltas `Δ_i(c) = p_i(0100) − p_i(ckpt720)` on the identical tasks, seeds, simulator, judge (JRA hybrid + `deepseek-v4-flash` adjudicator), and runtime. One arm without the other is meaningless for the R2 ladder.
- **Inference:** family-clustered percentile bootstrap (2,000 resamples, seed 20260609), one-sided 99% upper bound for R2; clustered L99 for dev safety; descriptive two-sided context for ordinary reporting. No IID bootstrap when family ids are present (`monitor.py:106-107`, `one_sided_bound`).
- **Metrics:** aggregate / per-terminal (n=100) / 12-cell (n=25) strict-success deltas + baseline and candidate rates; HV and format-failure rates (dev eligibility); pass@8 and mean successes/8; terminal-action entropy and policy-token entropy (context); judge infra and adjudicator statistics; KL/exposure context from the train ledger. Full-panel validation is fail-closed: exactly 300 tasks, 12×25, 100/terminal, no duplicate ids (`monitor.py:97-99,445-470`).
- **Episode budget:** 300 × 8 = **2,400 per arm**, 4,800 for the baseline+0100 look. This is a **separate line** from the 6,400-train-rollout E1 authorization and from the adjudicator ceiling.
- **R2 decision semantics at this look:** with no prior complete look (step 0 is baseline, no delta), a red event at 100 produces `consecutive_counts=1` → condition `r2_red_event_single` → **MONITOR** (`monitor.py:547-572,605-607`). The two-consecutive hard pause **cannot** fire at the first look. Futility does not apply (200 only). Dev HV/format can mark **0100 promotion-ineligible** but nothing more.

### 1.2 What it is explicitly NOT

| It is not | Because |
|---|---|
| T5 / held-out evaluation | `HOLDOUT_ACCESS_IN_T4=False`; T5 is a separate owner gate with its own one-shot contract |
| D-P5-2 PASS / NOT_PROVEN | formal scientific authority is T5/T6 only (`contract.py:472`; r2-scheme §10) |
| A checkpoint-selection look | `MIN_CANDIDATE_STEP=200` and 0100 cannot be `r3_r4_jra_clean` (R3/R4 audits at 200/400) |
| A futility decision | futility applies only at step 200 (`monitor.py:122`) |
| An E2 auto-start | E1 receipt `phase_E2_and_beyond=false`; E2 needs a new owner receipt bound to the 100-look result |
| A scientific stop mechanism | a single look can at most start an R2 consecutive count or mark 0100 promotion-ineligible |

---

## Q2 — Is this how we evaluate E1 training effect?

**Yes — this is the only preregistered full-dev evaluation of the E1 wave, and it is the correct first rung of the R2 ladder. With precision about what it can and cannot claim.**

### 2.1 Why yes

1. **It is the first full-dev measurement.** E1 ran with `VAL_INTERVAL_STEPS=0` and `MAX_VAL_TASKS=0` (`phase6/plan030_p5_t4_phase_e1.py` env), so no 300-dev eval happened mid-wave. The step-100 look is the first time the trained policy is measured on the frozen dev panel at all. The phase ladder's E1 gate is literally "step-100 dev look; audit/receipt clean" (planning consult §4.1).
2. **It is the first R2-ladder observation.** R2 looks are `(100, 200, 300, 400, 500)`; the ladder semantics (U99 terminal tripwire, consecutive rule, forbidden stops) are frozen in the contract and implemented in the CPU monitor. Nothing else in the repo measures E1 training effect on dev.
3. **It pairs with the correct baseline.** Step 0 = ckpt720 K=8 with the same panel/runtime/seeds — the only valid reference for a task-level paired Δ (r2-scheme §3.2).
4. **It feeds the E2 gate and the T5 selector chain.** Clean look → E2 continuation receipt; look rows feed `monitor analyze-looks` and eventually the checkpoint selector (from step 200).

### 2.2 Claims the 100-look CAN support

- **Descriptive Δ on the frozen dev panel:** aggregate, per-terminal, per-cell point estimates and clustered intervals for 0100 vs ckpt720, plus baseline/candidate rates, pass@8, entropy, HV, format.
- **Dev safety eligibility of 0100:** one-sided 99% lower CI bounds for HV (>1%) and format (>5%) → promotion-ineligibility only (`contract.py:201-213`).
- **First R2 observation:** which terminals (if any) show U99 < −5pp at this look, establishing the consecutive-count seed for step 200; single red = MONITOR.
- **First dev measurement of the Escalate-format drift** flagged by the fuse consults — i.e., whether the late-window parser-format signal self-corrected by 100 (fable consult Q5 item 5) can be answered from this look's format rate on the 12 cells.
- **Longitudinal context** for E2 (step 200 futility + R3/R4) and the selector.

### 2.3 Claims it MUST NOT support

- **Held-out generalization** — no holdout access in T4, period (r2-scheme red line 1).
- **D-P5-2 PASS / well-rounded exit** — only T5/T6 issues the G1–G10 verdict; a clean or positive dev look is not even "provisional PASS" (r2-scheme §10; non-R2 consult §6.1).
- **"No R2" clearance** — a non-red first look is not evidence R2 is absent; it only means no severe sustained terminal skew was observed at this sensitivity (r2-scheme §10.1).
- **E2 science** — futility@200 is a separate owner gate; the 100-look cannot substitute.
- **A checkpoint win** — the selector never runs below step 200 and 0100 lacks R3/R4/JRA-clean.

---

## Q3 — Recommended protocol now that E1 is done

### 3.1 Which checkpoints to evaluate

- **ckpt720 (baseline, step 0): must be rolled now.** There are no stored step-0 dev trajectories: `VAL_INTERVAL_STEPS=0`, and no dev look has ever run (the R2 baseline pin is a *seed* contract, not a stored-trajectory contract). The baseline arm must be produced in the same GPU window, under the identical runtime/seeds as the 0100 arm.
- **0100 (candidate, step 100): yes** — this is the terminal E1 checkpoint per `summary.json=train_completed`. Its checkpoint-tree hash must be verified on-host (`atomic_hash_bound` field) before the look rows are written.
- **0059 / 0060: do NOT add as look checkpoints.** They are not on the frozen look ladder; adding them would be unplanned extra statistical looks (planning/r2-scheme red lines: "No unplanned extra statistical looks", r2-scheme §12.14). They are forensic checkpoints for the fuse incident. Their relevance at the look is contextual only: report train-side format/HV rates for steps 54–60 vs 61–100 from `history.jsonl`/ledger (CPU-only, no new rollouts) to answer whether the Escalate-format drift self-corrected (fable consult Q5.5). If, *after* the 100-look, the owner wants a 0059/0060 measurement for a specific fuse-repair question, that is a new, separately justified packet decision — not part of this look.

### 3.2 GPU topology

**Same ART dedicated 2×4090 stack, `ART_ROLLOUT_WEIGHTS_MODE=merged`:** trainer+simulator on GPU0, agent rollout vLLM on GPU1 (`SIM_GPU_UTIL=0.30`, agent `gpu_memory_utilization=0.70`, CPU NLI, `VLLM_WORKER_MULTIPROC_METHOD=spawn`), per the phase-D topology consult §1-2. Rationale: the R2 contract requires the look to use the identical judge/simulator/sampling parameters as the train surface, and merged serving is both a T4 pin and the repo-proven path for serving non-zero-delta checkpoints (the LoRA serving path is ~6× slower). Do **not** use the T3b dual-worker layout; do **not** use stock PipelineTrainer without an explicit drain/barrier. A look is a single-checkpoint-per-arm serving job — the strict "serve checkpoint → gather 300×K8 → write pairs" loop, which the proven `free_rollout_eval`/paired-eval stack demonstrates can be done on this host shape (S3-R3/A4 precedent), but the T4 look driver itself does not exist yet (Q6).

### 3.3 Wall-time / adjudicator / episode budget

Using Phase D and E1 observed throughput (~1.5 s/episode; ~3.3 min/step ≈ 1.5 s/ep):

| Item | Value |
|---|---|
| Episodes | 300 × 8 × 2 arms = **4,800** (separate line, not inside 6,400 train) |
| Adjudicator live calls | Phase D rate 1.078 calls/ep → ~5,200; planning-consult range 0.368–1.631/ep → 1,800–7,800; **recommend ceiling 8,000 calls / RMB 8 for the two-arm look**, warning at 80% |
| Wall time | ~2 h rollout + ~15–20 min boot/lease + checkpoint/analysis → **~2.5–3 h powered window** for both arms, back-to-back (baseline first, then 0100) |
| Analysis | CPU `monitor analyze-looks` (bootstrap_n=2000, seed 20260609) + `verify` after the window — no GPU needed |

### 3.4 Power-on vs CPU-only first

**CPU-only first — everything except the 4,800-episode rollout is design work:**

1. Build + freeze the dev-look manifest and the per-task episode-seed manifest (300 dev tasks × 8 seeds, derivation per planning §3.2: `(packet_sha, step, slot, rollout_index, attempt)`); verify the 300/12×25/100 shape with the monitor's own validator.
2. Write the GPU look driver + launcher and unit tests (CPU-testable seams mirroring `plan030_p5_t4_monitor` / `free_rollout_eval` conventions).
3. Add the dev-look phase row + budget to the packet and draft the owner receipt (dev episodes 4,800; adjudicator ceiling; wall ceiling; `phase_E1_look_step100=true`).
4. Write the fuse-stop governance rescission note (Q4) and reconstruct the missing crash-boundary ledger row from the fuse consults' host evidence.
5. **One power-on** is then needed for: ckpt720 tree-identity sha (contract pin `AGENT_PATH`), 0100 checkpoint-tree sha (`atomic_hash_bound`), NLI snapshot seed, `.env` seed, adjudicator cache integrity, E1 evidence sync (`summary.json`, `history.jsonl`, `ledger/exact_exposure_ledger.jsonl`, `evidence/e1_completion_note.json`) into the repo — then the look rollout runs in the same window.

### 3.5 Baseline: stored trajectories or re-roll?

**Re-roll ckpt720 K=8 now, in the same window as 0100.** No step-0 stored dev trajectories exist anywhere (nothing has evaluated dev; VAL_INTERVAL_STEPS=0). Re-rolling is scientifically clean: ckpt720 is a frozen, never-gradient artifact, and the R2 baseline pin specifies *seeds*, not trajectories. Both arms must be produced on the same host/runtime to keep pairing hygiene intact. Do not attempt to reuse any historical ckpt720 rollouts from other phases (different panel, different K, different runtime contract).

---

## Q4 — How the fuse false-kill + 0060 resume affects the look

### 4.1 Is the 1–100 segment a valid scientific wave for a paired look?

**Yes.** The two fuse consults (sol: `LIKELY_FALSE_POSITIVE`, ~75%; fable: ~0.90–0.95) independently conclude:

- **No gradient corruption:** the step-60 stop fired at the pre-gradient fuse on batch@60 (`tier0_fuse_status.json` last clean step 59; checkpoint 0060 contains no gradient from the flagged batch per fable §2.2). The stop was *contract-invalid* (generic `tier0_stability.py` direct-kill path firing before the frozen probe-confirm authority, with `PHASE6_FUSE_PROBE_ENABLED=0`) — a proxy false-kill, not a scientific verdict and not an integrity breach.
- **No identity/reward/judge/split/numerical breach** across 1–60: adjudicator cache 3,595 structurally complete entries, zero error fallback (sol H7); no sim opening leak; `exception_rate=0`; C-class metrics far below thresholds; the only real signal was a mild late-window parser-format drift concentrated in Escalate-after-tool-error flows (fable §2.3, Q1.6).
- **The 0060 env-only resume (CONSECUTIVE=1e6, PROBE=1) is a legitimate continuation:** same `RUN_DIR`/`ART_DIR`/model identity, same frozen manifest (`1cbc61…`), same absolute-step LR; the schedule cursor continued (no repeated gathers). The segfault resume @~5 likewise did not replay steps (checkpoints 0005/0006, next durable result 7).
- The wave completed to `summary.json = train_completed` with terminal ckpt 0100 (brief), and current HEAD `f269351` lands the env-only fuse fix that governed 61–100.

### 4.2 Caveats / ineligibility to record in the look

1. **Rescind the governance residue.** `evidence/e1_scientific_fuse_stop_note.json` classified the event as a scientific hard stop with `do_not_resume=true` and shut the host down. That note must be superseded in writing (referencing both fuse consults) before the look receipt, or the audit trail records a false "scientific stop" against steps 1–60. This is a governance/record fix, not a scientific re-run.
2. **Exposure-ledger gap:** 59 rows, missing the crash-boundary completed step (sol §"What I did not see" #4). Reconstruct CPU-only from the log + frozen manifest; the look receipt should bind the reconstructed ledger.
3. **Monitoring continuity:** `TrainFuseState` and grad-guard/fuse rolling telemetry reset at the segfault resume; the grad-guard skip WARNs ran throughout (fable §2.4, ~4 micro-updates/step, window 83–85/20) — flagged for CPU review **before E2**, and worth one line in the look report, but it does not invalidate the wave or the paired look.
4. **0100 is not T5-selectable regardless** — `MIN_CANDIDATE_STEP=200` and `r3_r4_jra_clean` cannot be true at look 100 (R3/R4 audits at 200/400; `monitor.py:127,735-736`). The look's safety verdicts can mark it promotion-ineligible but cannot select it.
5. **The look rows' `is_terminal` should be `false`** for 0100: E1 is wave-terminal, not run-terminal (T4 continues to 500); the selector's terminal-checkpoint exception must not be accidentally triggered early.

So: no ineligibility on 0100 from the fuse incident itself; the wave stands as a valid first-100-step segment, with the record-rescission and ledger-reconstruction items above as required hygiene.

---

## Q5 — E2 gate

### (a) Results that allow an E2 continuation receipt

- The step-100 look **completes validly**: full-panel baseline (step 0) + 0100 arms, 300×K8 each, all rows finite, judge/adjudicator clean, `monitor analyze-looks` produces a PASS-verified artifact.
- **No AUTO_HARD_STOP condition** anywhere in the wave: identity/receipt/schedule/split/judge-contamination clean; no NaN/Inf; no simulator opening leak; no judge infra burst/sustained.
- Fuse-stop governance residue rescinded; exposure ledger reconstructed; 0100 checkpoint tree hash-bound (`atomic_hash_bound=true`).
- R2 state: single-look red (if any) is MONITOR and **does not block E2** — only the *second* adjacent red at step 200 pauses.
- **A new owner receipt** binding: prior receipt sha (`2e3d1699…`), 0100 checkpoint sha, cumulative episode/call/RMB budgets, `phase_E2_wave_steps_101_200=true`, futility look at 200 due, R3/R4 audits at 200 due, dev-look 200 due, and explicit forbidden lines (T5/holdout/auto-continuation). The E1 receipt already says `phase_E2_and_beyond=false` — E2 requires this new grant by design.

### (b) 0100 promotion-ineligible but E2 still allowed

- Dev HV L99 > 1% or format L99 > 5% at the 100-look → **0100 PROMOTION_INELIGIBLE** (`contract.py:201-213`). This is deliberately **not** a whole-run scientific stop: later checkpoints can recover (non-R2 consult §2.1, §6.3).
- Same for `r3_r4_jra_clean=false` (already true at 100) and any single R2 red event (MONITOR).
- E2 proceeds; the 0100 ineligibility is recorded in the selector's ranked list at step 200+ as context. The only nuance: if the owner wants, the E2 receipt can note "0100 excluded from T5 selection" so it cannot be resurrected later.

### (c) Hard-pause + owner at a *first* R2 look (should be almost nothing)

At look 100 the R2 ladder is structurally incapable of a pause (two-look rule; `monitor.py:570`), and futility does not apply. The only pause-class triggers at this stage are **mechanism/infra/budget**, not science:

- `AUTO_HARD_STOP`: NaN/Inf, wrong identity, split/holdout contamination, resume-state mismatch, receipt/manifest mismatch, JRA canary/parity mismatch, silent fallback or judge-infra episode reaching gradient, simulator opening leak (`monitor.py:146-155` action table).
- `HARD_PAUSE_OWNER`: judge infra burst (≥5/60) or sustained (>5%/200), finite `prob_ratio_max>4`, missing required A/C metric, repeated whole-step grad-guard pathology (non-R2 consult §2).
- `GOVERNANCE_STOP`: dev-look budget ceiling hit (episodes/calls/RMB/wall) — authorization ended, not science failed.

Everything else at 100 is MONITOR or PROMOTION_INELIGIBLE. So the answer to the brief's parenthetical is confirmed by the frozen registry: **almost nothing scientific can hard-pause at the first R2 look.**

---

## Q6 — Implementation gaps

### 6.1 Status: train-only; no live 300×K8 dev-look driver

- **GPU side: train only.** `launch_p5_t4_phase_e1.sh` ends in `exec scripts/phase6_full_grpo.sh` (train). There is no `--execute-look`, no look phase module, no look launcher in `phase6/cuda-packets/P5-T4-GRPO/` (contents: `launch_p5_t4{,_phase_d,_phase_e1}.sh`, `sync_and_preflight.sh`, `task_packet.md`).
- **CPU side: consumer only.** `plan030_p5_t4_monitor.py` ingests `p5_t4_look_delta` fixture JSONL (`load_looks_from_dir`, full-panel validation, R2/futility/safety/selector analysis; tested — `tests/unit/test_plan030_p5_t4_monitor.py`). It computes nothing from a model; it needs a producer that never shipped.
- **The only GPU eval precedents do not fit the frozen contract as-is:** (1) `train_grpo._maybe_log_val_rollouts` runs `group_size_k=1` on a `select_step_scenarios` subset — not K=8, not the 300 panel, and disabled in E1 (`VAL_INTERVAL_STEPS=0`); (2) the proven S3-R3/A4 paired stack (`free_rollout_eval.py` + `paired_checkpoint_eval.py`) is historical K=16 on a 114-task recovery panel with a different schema — reusable as a *pattern* (dual-GPU sharded paired rollout, task-level Δ, family clustering), not directly.
- **No budget/authorization line exists for dev episodes:** packet phase ladder has no dev-look row; E1 receipt has no dev-look boundary (`probe_episodes_beyond_6400=false` only). The planning consult's 14,400-dev-episode estimate (6 looks × 2,400) was never made an authorization line.
- **No frozen per-task episode-seed artifact:** R2 baseline pin `ckpt720_K8_frozen_task_episode_seeds` (`contract.py:149`) has no file backing it.

### 6.2 P0 must-build before GPU-on (ranked)

1. **P0-1 (CPU) — dev-look manifest + seed freeze.** Build `dev_look_manifest` (300 dev tasks from frozen membership) and `dev_look_episode_seeds` (per task × 8, deterministic from `(packet_sha, step, slot, rollout_index, attempt)` per planning §3.2); sha-pin both; validate 300/12×25/100/terminal with the monitor's validator. This is the single most important missing artifact — without it, the R2 baseline pin is unenforceable.
2. **P0-2 (CPU) — GPU look driver + launcher.** New phase module (e.g., `plan030_p5_t4_phase_look.py`) that: serves a given checkpoint (ckpt720 or 0100) on the ART dedicated merged stack; runs the frozen 300×K8 dev manifest; emits `p5_t4_look_delta` rows for `look_step=0` (baseline) and `look_step=100` (candidate) with `p_baseline/p_candidate/delta/hv/format_failure/task_id/family_id/cell/expected_terminal_action/is_terminal/atomic_hash_bound/r3_r4_jra_clean/cumulative_abs_kl` per the monitor schema (`monitor.py:362-402`); writes look JSONL + evidence. Launcher `launch_p5_t4_phase_look.sh` with `--execute-look` gated by its own owner receipt + dual env vars (mirror the E1 launcher's gate structure).
3. **P0-3 (CPU) — budget + receipt lines.** Add the dev-look phase row to the packet (episodes 4,800 for step 0+100; adjudicator ceiling ~8,000 calls / RMB 8; wall ceiling) and draft the owner receipt (`phase_E1_look_step100=true`, dev episodes separate from the 6,400 train line, `t5_holdout=false`, `E2=false`).
4. **P0-4 (CPU) — governance rescission + ledger reconstruction.** Supersede `e1_scientific_fuse_stop_note.json`'s `do_not_resume` per both fuse consults; reconstruct the crash-boundary exposure-ledger row; record the grad-guard skip-distribution flag for pre-E2 review.
5. **P0-5 (host, first power-on) — identity hashes + evidence sync.** Measure ckpt720 tree identity sha (contract `AGENT_PATH`) and 0100 checkpoint-tree sha (`atomic_hash_bound=true` only if verified); re-seed NLI snapshot + `.env`; verify adjudicator cache; sync E1 `summary.json`/`history.jsonl`/ledger/`e1_completion_note.json` into the repo as evidence.
6. **P0-6 (CPU) — predeclared analysis run.** After the GPU window: `python -m phase6.plan030_p5_t4_monitor analyze-looks --looks-dir … --bootstrap-n 2000 --seed 20260609` then `verify`; bind the analysis artifact sha into the look receipt.

Not P0 (but needed before E2): the 60-task stratified A-class probe loader wired to the exact-manifest val path (currently empty), and the consecutive-breach direct-kill code path change (both from the fuse consults' Q4 recommendations — env-only workarounds already landed at `f269351`).

---

## Recommended GPU packet (or CPU-only next)

**CPU-only now** (host is off; nothing here requires GPU):

1. Land P0-1 → P0-4 (manifest+seeds, driver+tests, budget+receipt draft, governance rescission).
2. Have the owner sign one look receipt: `phase_E1_look_step100=true`, episodes 4,800 (dev), adjudicator ≤8,000 calls / ≤RMB 8, wall ≤4 h, `E2=false`, `T5/holdout=false`, binding the dev-look manifest sha and the E1 prior receipt sha `2e3d1699…`.

**Then one GPU-on window (2×4090, ART dedicated, merged):**

3. P0-5 identity/hash preflight + E1 evidence sync (this power-on doubles as the look window).
4. Roll arm A (ckpt720, 300×K8, 2,400 eps) then arm B (0100, 2,400 eps) with the frozen seeds; write both look fixture files.
5. CPU `monitor analyze-looks` + `verify`; write the look report (descriptive deltas, dev safety, first R2 observation, format-drift answer).
6. Owner decides E2 from the report; no E2 launch without a new receipt.

Estimated window: ~2.5–3 h (boot + 2×2,400 eps at ~1.5 s/ep + analysis).

---

## What I did not see / limitations

1. **No live host read** — connection refused at consult time; E1 run-root claims (`summary.json=train_completed`, ckpt 0100, `history.jsonl`, ledger, `e1_completion_note.json`, adjudicator cache) are cited from the brief + the two fuse consults' host evidence, not re-verified by me. The 0100 checkpoint-tree hash is **unverified** (must be measured at P0-5 before `atomic_hash_bound=true`).
2. **No dev-look driver, seed manifest, or budget exists** — confirmed by exhaustive search (only `contract.py` and `monitor.py` reference look steps; launchers are train-only).
3. **No stored step-0 dev trajectories** — the ckpt720 baseline arm must be rolled fresh; the R2 "frozen seeds" pin has no file artifact yet.
4. **Fuse forensics not re-derived** — I relied on the two fuse consults' parquet/log analysis for the 0059/0060 and adjudicator-cache claims rather than re-running their host reads.
5. **R3/R4 audits and their 96-pair panels** — not part of this look (200/400); their blinding and panels must be prepared before step 200, per the non-R2 consult §3-4.
6. **Wall-time estimate** is extrapolated from Phase D (640 eps/31 min incl. boot) and E1 step cadence (~3.3 min/step); the look driver's own throughput must be calibrated at P0-2/GPU-on and the budget re-checked (workflow Rule 5).
7. **Adjudicator cost** for the look is estimated from Phase D's 1.078 calls/ep; the planning consult's empirical range (0.368–1.631) is used for the ceiling, not the estimate.

---

## Bottom line

The step-100 dev look is the first full-dev measurement of E1 and the first rung of the frozen R2 ladder — the correct, only preregistered way to describe what 100 steps of GRPO did to the policy, and the prerequisite clean artifact for the E2 continuation receipt. It can establish descriptive Δ, dev-safety eligibility, and the first red-event observation; it cannot and must not claim held-out generalization, D-P5-2, or a T5 candidate. The wave is scientifically valid despite the step-60 proxy false-kill and the 0060 resume, once the governance rescission and ledger reconstruction land. The gating bottleneck is not the GPU: it is the missing **dev-look eval driver, the frozen episode-seed manifest, and the dev-episode budget lines** — P0 engineering that can all be done CPU-only right now, so that a single ~3 h GPU window rolls a properly paired baseline+0100 look.
