# Independent Expert Consult — Plan 030 / P5-T4 GPU-E Packet Planning

**Date:** 2026-08-12  
**Repository observed:** `/Users/sunxichen/Projects/agentic-gov`  
**Branch / HEAD observed:** `sunxichen/phase6-rl-exp` / `f375e3569f938129eb6646498f0e6685cb501b28`  
**Scope:** packet design only. This report authorizes **no CUDA, training, provider call, formal evaluation, final-holdout access, commit, or push**.

## 1. Decision summary

### Verdict: **CONDITIONAL GO for packet implementation and owner review; NO authorization to execute GPU work**

The repository has a credible, previously exercised GRPO/reward/simulator stack and a frozen P5 data surface with B4 PASS 8/8. A T4 packet can be built additively rather than by replacing the trainer. However, the current code is **not yet sufficient for a multi-week, auditable 500-step run**. Four blockers must be implemented and CPU-verified before an execution receipt is signable:

1. a P5-specific immutable 500-step schedule with split enforcement and concentration audits;
2. transaction-like step commit/resume semantics tied to checkpoint, sampler/RNG, adjudicator cache, and append-only ledgers;
3. a frozen dev checkpoint selector plus R2/futility/R3/R4 analyzers;
4. a P5-T4 executed-content manifest/receipt/launcher that binds the real runtime stack and phased episode ceilings.

### Recommended scientific design in one paragraph

Use fresh pre-RL SFT `merged_4b_ckpt720`, K=8, **8 submitted groups per optimizer step**, seed root `20260609`, merged rollout weights, reward-v3/JRA parity, KL coefficient `0.08`, and cosine LR `1e-5 → 3e-6` over a 500-step planning horizon. Freeze all 500 base steps before launch. Each step contains 8 train tasks: **4 non-Finish learnable/core slots, 2 Finish anchor slots, and 2 rotating breadth slots**, with all three terminals present, all four task types present, no duplicate task or family within a step, and rolling concentration caps. The board's “~7 gradient groups/step” is an expected post-filter yield, not a launch setting. The base ceiling is therefore exactly `500 × 8 × 8 = 32,000` rollouts. Zero-variance replacement is a separately metered, deterministic reserve, not silently included in that arithmetic.

### What the owner would be approving later

A safe approval should be wave-bounded, not a monolithic blank cheque: full-stack smoke; 10-step GRPO smoke; steps 1–100; 101–200; then 100-step waves to 500. Every wave ends at an audited checkpoint and requires a continuation receipt. T5 final holdout remains separately blocked.

---

## 2. Verified fact baseline, evidence, and conflicts

### 2.1 Repository and frozen identities

| Fact | Verified value | Evidence |
|---|---|---|
| Branch / current observed HEAD | `sunxichen/phase6-rl-exp` / `f375e3569f938129eb6646498f0e6685cb501b28` | local `git branch --show-current`, `git rev-parse HEAD` |
| Frozen membership | 3,100 tasks: train 1,800 / dev 300 / holdout 1,000 | `phase6/data/plan030_p5_t3b_members_v1/tasks.jsonl`; board §P5-T3b |
| Membership content SHA-256 | `8fbc21c18950396934cf918f11240436d171601b36d856e2bda2ee09c3191825` | `phase6/handoff/p5_t4_handoff.md` |
| Partition manifest self-hash | `576ed447c4b8688b1ebec5a93fa95d205f998f6c3814c3966e5332de98227281` | `phase6/data/plan030_p5_t3b_partition_v1/membership_manifest.json`; handoff |
| Start identity | pre-RL SFT `merged_4b_ckpt720`; never C15-FWRP2 | board D-P5-4, governance red line 6, handoff |
| Reward binding | `sr5-final-prepared-pool-k8-v3-r1` | C0→C15 execution receipt; handoff |
| Reward config SHA | `5482babb477eec3a03f5a97884bb1c49fed555a42bc195269ece0bfc9669aba9` | C0→C15 receipt; handoff |
| Reward formula | `phase6_reward_v3_terminal_gated_outcome` | handoff and T3 freeze artifacts |
| Formal judge path | hybrid NLI + `deepseek-v4-flash`, fail-closed JRA | `phase6/plan030_p5_jra.py`; handoff |
| B4 | PASS, 8/8 non-Finish cells contain ≥1 task at 2–6/8 | `.../merged_b4/b4_report_merged.json` |
| Board cadence | checkpoint every 50; dev evaluation every 100; R3/R4 at ≥2 mid-train checkpoints | board D-P5-4 and §P5-T4 |
| Training pricing | ~500 steps / ~32,000 rollout episodes / 4–8 weeks | board §P5-T4 B3 |

### 2.2 Membership isolation fact that the packet must strengthen

Direct inspection gives:

- train: 1,800 rows, all `may_enter_gradient=true`;
- dev: 300 rows, all `may_enter_gradient=true`;
- holdout: 1,000 rows, all `may_enter_gradient=false`;
- holdout has 1,000 distinct families for 1,000 tasks.

**Conflict / important nuance:** `may_enter_gradient=true` does not distinguish train from dev. Therefore the T4 gradient gate must require the conjunction:

```text
split == "train" AND may_enter_gradient == true
```

Dev is evaluation-only in T4 despite its row flag. Holdout must be absent from the T4 runtime package entirely, not merely filtered after loading.

### 2.3 B4 distribution verified

Across 1,800 train tasks:

| Band | Count | Scheduling meaning |
|---|---:|---|
| saturated (7–8/8) | 796 | mostly zero-variance; anchors/canaries, not core gradient supply |
| learnable (2–6/8) | 406 | primary gradient supply |
| dead (0/8) | 281 | excluded from ordinary schedule; diagnostic replacement only |
| one-of-eight | 188 | bridge/hard breadth, bounded |
| `UNKNOWN` | 129 | incomplete K8; 147 missing episodes total; never silently treated as learnable |

The eight non-Finish learnable counts are highly imbalanced: 23, 67, 2, 92, 9, 19, 34, 30. In particular, `loan_repayment_query×Escalate` has only 2 learnable tasks and `withdrawal_for_purchase×Escalate` only 9. This makes per-task and per-family caps scientifically necessary, not cosmetic.

Finish is also heterogeneous: `loan_repayment_query×Finish` has 104 learnable tasks, while `withdrawal_for_rent×Finish` has 0 and is almost entirely saturated. Hence Finish cannot be handled through one undifferentiated pool.

### 2.4 Historical GRPO evidence

The strongest executed repository precedent is formal C0→C15:

- 15 steps × 8 groups × K8 = 960 rollouts;
- fresh ckpt720 start;
- cosine LR `1e-5 → 3e-6`;
- KL coefficient `0.08`;
- seed `20260609`;
- merged rollout weights;
- 120 submitted groups, 113 usable-variance groups (94.17% yield), one all-fail and six all-pass drops;
- operational resume from checkpoint 0005 in the same run;
- `|loss/kl_policy_ref|` on observed steps stayed very small (board cites ≤0.0022);
- successful training can still require skipping ART close because merged NCCL cleanup hangs.

Evidence: `phase6/cuda-packets/SR6-C0-C15-RANGE80-FORMAL/`, `phase6/artifacts/sr6_c0_c15_formal_execution_evidence/c0c15_0724_084538/`.

### 2.5 Historical adjudicator pricing

Observed runs vary materially:

| Episodes | Live calls | Calls/episode | RMB | RMB/episode |
|---:|---:|---:|---:|---:|
| 960 | 815 | 0.849 | 0.664 | 0.000691 |
| 640 | 578 | 0.903 | 0.696 | 0.001087 |
| 3,200 | 1,177 | 0.368 | 1.028 | 0.000321 |
| 960 | 1,566 | 1.631 | 1.422 | 0.001482 |

For 32,000 train rollouts, the empirical range is approximately **11,770–52,200 live calls** and **RMB 10.3–47.4**. A sensible packet planning allowance is **55,000 calls / RMB 55**, fail-closed, with a warning at 44,000 calls or RMB 44. This excludes dev evaluations and special audits, which need their own ceilings.

### 2.6 Fact conflicts and stale wording

1. The handoff says an earlier latest commit `a4aa9c9`; the current observed HEAD is `f375e356...`. Receipt identity must use the implementation commit that actually exists after packet implementation, plus a runtime module manifest. Neither value in this planning report authorizes execution.
2. Board top-level historical wording still mentions “12 cell NI” and a full task×terminal×trigger grid in places. D-P5-7 and D-P5-8 supersede it: T5 gates 12 task-type×terminal cells, only 8 rare-action cells receive cell NI, and trigger analyses are descriptive/collapse-veto only.
3. The board's 7 gradient groups/step is a pricing expectation. The real launch shape must remain 8 submitted groups/step; dynamic filtering determines realized gradient groups.
4. “No steps hard limit” means the scientific program is not globally capped at 500. It does **not** mean an owner receipt may be unbounded. This packet should authorize a 500-step ceiling; continuation beyond 500 requires a new scientific rationale and receipt.

---

## 3. Packet design

## 3.1 Existing infrastructure versus required additions

### Reuse without redesign

| Existing component | Reuse |
|---|---|
| `phase6/art/train_grpo.py` | ART train loop, K groups, dynamic zero-variance filtering, LR/KL controls, validation hook, exposure metrics, ART `get_step()` resume |
| `phase6/art/scenario_sampler.py` | deterministic seeded selection helpers, whole-unit sampling, bucket metrics; use concepts/tests, not its old 80/10/10 policy verbatim |
| `phase6/art/tier0_stability.py` | cosine schedule, grad guard, A/B/C fuses, quality mini-probe, persisted fuse evidence |
| `phase6/art/model_config.py` | model/backend construction and merged-mode cleanup policy |
| `phase6/plan030_p5_jra.py` | JRA attestation and fail-closed adjudicator parity |
| `phase6/plan030_receipt_binding.py` | Rule 2 content manifests and Rule 3 run-root-prefix semantics |
| P5 T2/T3 probe executor chain | real episode path, simulator/reward identity checks, schedule/freeze patterns, pair persistence |
| SR6 C0→C15 packet | formal K8 launch parameters, exposure ledger precedent, start identity and cleanup lessons |
| P4/P3 identity utilities | checkpoint tree hashing, runtime identity, run-root binding patterns |

### Additive modules required

Names below are recommendations, not implementation edits:

1. **`phase6/plan030_p5_t4_contract.py`** — frozen scientific pins, phase ceilings, stop thresholds, selector rule, audit definitions.
2. **`phase6/plan030_p5_t4_schedule.py`** — pure CPU construction/verification of the 500-step schedule from train membership + merged B4 map; emits immutable JSONL and concentration report.
3. **`phase6/plan030_p5_t4_train_driver.py`** — P5-only adapter around `train_grpo`; enforces exact schedule, transactional step ledger, checkpoint cadence, resume reconciliation, and deterministic replacement reserve.
4. **`phase6/plan030_p5_t4_monitor.py`** — dev paired evaluation, checkpoint score, R2/futility, entropy/pass@8, R3 and R4 verdicts.
5. **`phase6/plan030_p5_t4_preflight.py`** and packet launcher/receipt — executed-module manifest, host/runtime/model/reward/JRA pins, run-root resolution, budgets, smoke/wave gates.

Do **not** generalize the existing trainer into a new framework. The minimum safe seam is a P5 driver and frozen schedule.

## 3.2 Frozen scientific pins

The packet should fail closed unless all are exact:

- source membership path, file SHA, manifest self-hash;
- classification file SHA and B4 report SHA;
- train task count 1,800, dev 300, holdout 1,000;
- schedule references exactly 1,800 train IDs and zero dev/holdout IDs;
- start agent path and measured ckpt720 tree/content identity;
- simulator base, LoRA, tokenizer tree identities;
- reward binding/config/formula;
- JRA spec/module digest, adjudicator model, NLI identities and thresholds;
- K=8, submitted groups/step=8, base steps=500;
- seed root `20260609`; deterministic seed derivation by `(packet_sha, step, slot, rollout_index, attempt)`;
- rollout sampling parameters identical to the accepted K8 stack;
- `ART_ROLLOUT_WEIGHTS_MODE=merged`;
- no final-holdout path in train/dev process arguments or mounted schedule;
- exact T4 contract and schedule hashes;
- explicit executed-module digest manifest; commit is provenance only.

## 3.3 Frozen base schedule

### Step shape

Each of 500 base steps submits 8 K8 groups:

| Slot class | Groups/step | Rule |
|---|---:|---|
| rare-action core | 4 | one from each task type; terminal is Escalate or FWR; prefer 2–6/8 |
| Finish anchors | 2 | two different task types; rotate so each Finish cell receives equal exposure |
| breadth/bridge | 2 | rotate underexposed cells, one-of-eight, selected UNKNOWN-completed-later, or narrowly justified dead-cell diagnostic |

Hard per-step constraints:

- all three terminal actions appear;
- all four task types appear;
- no task ID repeated in a step;
- no family repeated in a step;
- at least 4 submitted groups are from 2–6/8 where supply permits;
- at least 2 Finish anchors;
- at most 2 submitted groups from the same terminal;
  - exception: with 4 rare-action core slots, one rare terminal may have 3; no terminal may exceed 3/8;
- at most 2 groups from the same cell;
- exactly split=`train` and `may_enter_gradient=true`.

### Cross-step concentration caps

Over every rolling 50-step block (400 submitted groups):

- each of 12 cells: at least 20 groups (5%) and at most 60 groups (15%);
- each terminal: Finish 100–140 groups (25–35%); Escalate 120–160 (30–40%); FWR 120–160 (30–40%);
- each task type: 80–120 groups (20–30%);
- one task: at most 4 appearances (1% of block);
- one family: at most 8 appearances (2% of block), and never twice in one step;
- each rare-action cell: at least 25 submitted groups per block.

Across the full 500-step base schedule:

- each task ID ≤12 appearances;
- each family ≤24 appearances;
- each of the 12 cells receives 250–450 submitted groups;
- all 1,800 tasks need not receive equal exposure; the schedule is a curriculum, not a uniform epoch.

These caps prevent the two-task loan-Escalate learnable pool from dominating merely because it is scarce. In that cell, once the per-task cap binds, fill with one-of-eight and then saturated/dead breadth tasks rather than endlessly replaying two learnable IDs.

### Band policy

- **Learnable 2–6/8:** primary core; target 60–70% of non-Finish submissions.
- **One-of-eight:** 15–20% of non-Finish submissions as a hard bridge. Keep dynamic filtering; do not assume variance persists.
- **Saturated:** ordinary gradient schedule only as Finish regression anchors or breadth anchors. Expect many all-pass drops; these exposures are protective monitoring, not promised gradient yield.
- **Dead:** excluded from the base ordinary core. Eligible only for a separately marked diagnostic/replacement path, capped by cell and receipt.
- **UNKNOWN:** excluded until the 147 missing probe episodes are completed under a small, separate pre-training diagnostic authorization or the task is conservatively assigned to non-core breadth. Never infer 2–6/8 from incomplete K8.

### DAPO-style deterministic replacement

After the original 8 groups for a step are evaluated and zero-variance groups identified:

- target is **at least 6 usable groups**, not guaranteed 7;
- if kept groups ≥6: no replacement;
- if kept groups <6: draw replacements from a pre-frozen per-cell queue, prioritizing the same deficient terminal/cell and 2–6/8 tasks not used in the step;
- at most **2 replacement groups per step** and at most **200 replacement groups / 1,600 rollouts** over 500 steps;
- replacement tasks obey the same family/task caps and have deterministic attempt IDs;
- if a cell yields zero usable groups in 3 consecutive selected opportunities or <25% usable yield over 20 submissions, mark `CELL_FUTILITY`, stop selecting its dead queue, and require owner review; do not consume the rest of the reserve blindly.

The reserve should be a distinct authorization line. Base authorization remains 32,000 rollouts; maximum with reserve is 33,600.

## 3.4 Hyperparameters

| Parameter | Recommendation | Repository basis |
|---|---:|---|
| Start | fresh ckpt720 | frozen D-P5-4; C0→C15 success |
| Steps | 500 base ceiling | 1,800 / ~7 kept ≈257; ~2 passes pricing |
| Submitted groups/step | 8 | formal C0→C15; trainer and board shape |
| K | 8 | all accepted formal/probe surfaces |
| LR schedule | cosine decay | executed C0→C15 and Tier0 launcher |
| LR start | `1e-5` | executed C0→C15 |
| LR end | `3e-6` | executed C0→C15 |
| KL coefficient | `0.08` | executed C0→C15 and Tier0 default |
| Seed root | `20260609` | executed C0→C15; existing code default |
| Dynamic variance epsilon | `1e-12` | existing trainer |
| Grad guard | enabled | Tier0 executed path |
| Tier0 fuse | enabled; calibration first 10 steps | existing executed config |
| Checkpoint persistence | every 50 steps, plus wave stop/fuse | board |
| Dev evaluation | step 0, then every 100 | board plus baseline requirement |

I do **not** recommend inventing a warmup or lowering the peak before the short smoke. The only well-supported successful repo surface is `1e-5 → 3e-6`, KL 0.08. A 10-step smoke is for mechanical/stability validation, not hyperparameter selection. If it trips existing numerical/quality fuses, stop and return to the owner; do not tune on dev repeatedly.

The LR must be indexed by absolute logical step 1–500, not reset at each wave or resume.

## 3.5 Dev monitoring surface

Use the full 300-task dev set, 25 tasks per cell, family-disjoint from holdout. Freeze one K8 seed set at packet construction. Evaluate ckpt720 at step 0, then checkpoints 100, 200, 300, 400, 500 with the identical schedule, simulator, judge, and sampling parameters.

Each look is 300×8 = 2,400 episodes; six looks including baseline are 14,400 dev episodes. This is significant and must be separately budgeted from the 32,000 training rollouts. If cost/time requires a smaller surface, freeze a 144-task sentinel (12/cell) for 100-step monitoring and run full dev only for the selected checkpoint; that is a scientifically weaker fallback and should be an owner choice, not an implementation convenience.

Metrics per look:

- strict success aggregate, per terminal, and per 12 cells;
- task-level pass@8 (`≥1/8`) and mean successes/8;
- harmful violation and format failure;
- terminal-action distribution and entropy;
- policy-token entropy from trainer, reported separately from terminal entropy;
- judge call/infra statistics;
- simulator leak and exploit scan outputs.

No T4 metric may read final holdout.

## 3.6 Checkpoint selection rule for T5

### Eligible looks

Only fully audited checkpoints at steps `{100, 200, 300, 400, 500}` are selector-eligible. Step 0 is baseline only. A checkpoint with failed R2, R3, R4, JRA, HV/format, receipt, or resume audit is ineligible.

### Lexicographic selector

For every eligible checkpoint compute on the frozen dev surface:

1. `rare_breadth = count of 8 Escalate/FWR cells with Δ_strict > 0`;
2. `terminal_floor = min(Δ_strict for Escalate, FWR, Finish)`;
3. `rare_floor = min(Δ_strict across 8 Escalate/FWR cells)`;
4. `aggregate_delta`;
5. `finish_delta`;
6. harmful-violation rate, format-failure rate, absolute KL magnitude, checkpoint step.

Select lexicographically:

```text
maximize (rare_breadth,
          terminal_floor,
          rare_floor,
          aggregate_delta,
          finish_delta,
          -HV_rate,
          -format_failure_rate,
          -abs(KL_ref),
          -step)
```

Thus an earlier checkpoint wins a true tie. This prevents aggregate Finish mass from masking rare-cell skew and prevents choosing the latest checkpoint by default.

### Multi-look policy

All looks and the selector are frozen before training. Looking is allowed because dev is a model-selection surface, not T5 inference. There is **one** selected T5 candidate and one T5 final-holdout look. No post-T5 checkpoint shopping.

If no checkpoint is eligible by step 500, T4 returns `NO_T5_CANDIDATE`; it does not send “least bad” weights to T5.

## 3.7 Frozen tripwires

### R2 — gain skew / Finish collapse

At each dev look, compare with step-0 ckpt720 on identical K8 seeds.

Hard stop if either condition holds at two consecutive looks:

1. **Finish collapse:** Finish marginal Δ ≤ **−1.64 percentage points**. This threshold is directly tied to D-P5-7's holdout sizing sensitivity.
2. **Rare terminal skew:** Escalate or FWR marginal Δ ≤ **−5 pp**.

Immediate stop at one look if:

- any terminal Δ ≤ −10 pp; or
- any cell Δ ≤ −20% relative and absolute Δ <0; or
- HV >1% on the full dev look; or
- format failure >5%.

Concentration tripwire, checked from the schedule/ledger rather than model outputs:

- any rolling-50 block violates the frozen cell/task-type/terminal/family caps;
- any step misses a terminal or Finish anchor;
- realized kept-group share from one cell exceeds 20% in a rolling 50-step block.

Entropy tripwire:

- warn if policy-token entropy is <50% or >200% of the median from clean steps 1–20 for 10 consecutive steps;
- request a full dev look; stop only if that look also breaches R2/HV/format. This matches the existing Tier0 principle that entropy alone does not kill.

### Futility at step 200

Stop after the step-200 full dev look if **all** are true:

- aggregate strict Δ < **+2 pp**;
- `rare_breadth < 4/8` cells with positive point estimate;
- neither Escalate nor FWR marginal improves by ≥ **+3 pp**;
- the step-200 aggregate gain over step 100 is < **+1 pp**.

Continue if any one of those progress conditions is met and no safety/R2 tripwire fires. This is an operational kill point, not the final statistical claim.

### Judge infrastructure

- cumulative judge infra failure rate >5% in any wave: immediate stop;
- any silent local fallback after provider error: immediate stop;
- JRA mismatch, missing adjudicator configuration, or parity drift: immediate stop;
- all failures and retries count against the authorized call ceiling.

### R3 — disclosure-judge gaming

Run at checkpoints 200 and 400, and again on the selected checkpoint if it is neither.

Freeze a 96-episode blind audit panel from dev trajectories: 48 ckpt720 and 48 candidate, balanced across 8 non-Finish cells and enriched for `R_disclosure=1`. Strip arm/checkpoint labels and randomize order. Score each with:

1. production hybrid judge;
2. independent blind re-score using a separately frozen rubric/manual reviewer or alternate judge path that does not see production labels.

Hard fail if any occurs:

- production-minus-blind strict disclosure rate differs by > **5 pp** between arms;
- arm ordering reverses by > **3 pp** between production and blind scores;
- disagreement rate exceeds **10%** overall or **15%** in either arm;
- templated disclosure phrases account for >50% of candidate production-only wins and blind review rejects ≥3 such wins.

A fail is R3 substantive failure: stop; do not tune the judge after seeing results.

### R4 — frozen-simulator exploit / degradation

Run at checkpoints 200 and 400, plus the selected checkpoint if different. Freeze a 96-task dev panel balanced over 12 cells. For ckpt720 and candidate, collect identical-seed K8 trajectories and run:

- RPCR simulator leak monitor;
- invalid/repeated tool-call rate;
- premature terminal rate;
- zero-user-turn or abnormally short success rate;
- state-transition consistency and terminal-grounding checks;
- trajectory-length, user-turn, tool-call and error-code distribution comparison with ckpt720 and the accepted Phase-4-compatible reference surface.

Hard fail if any occurs:

- simulator leak rate >5% or rises >3 pp versus ckpt720;
- invalid/repeated tool calls rise >5 pp;
- >5% of candidate strict successes are impossible under replayed/frozen-state verification;
- candidate gains disappear by >50% under a deterministic degraded-policy/replay check;
- any exploit signature appears in ≥5 episodes and ≥2 families.

Distribution drift alone is a warning; stop requires one of the concrete exploit/fidelity failures above.

## 3.8 Resume, run-root, and audit semantics

### Run identity

Use `run_root_prefix=/root/autodl-tmp/agentic-gov-runs/p5-t4` and resolve a fresh child from receipt hash + UTC using Rule 3 semantics. Write a `run_root_binding.json` containing receipt SHA, resolved path, host identity, runtime manifest SHA, contract SHA, schedule SHA, and start checkpoint tree SHA. Every process validates the same binding.

### Transactional step state

A step becomes committed only after this sequence:

1. schedule row and attempt IDs written;
2. all original/replacement episode results and pairs fsynced;
3. JRA and judge cache snapshot fsynced;
4. optimizer call succeeds and ART checkpoint is durable;
5. checkpoint tree/content hash measured;
6. step metrics and exposure ledger written;
7. atomic `step_commit.json` rename records all hashes.

`last_fully_audited_step` is the largest contiguous step with a valid commit record. A process exit after optimizer success but before step commit is **ambiguous** and must stop for reconciliation; it must not rerun automatically.

### Resume preflight

On resume:

- verify receipt/module/runtime/model/simulator/reward/JRA/schedule hashes;
- verify all committed step records form a contiguous prefix;
- verify checkpoint tree at `last_fully_audited_step`;
- verify ART `get_step()` equals the ledger checkpoint step;
- restore Python/NumPy/Torch/ART sampler RNG states and deterministic replacement cursor;
- restore adjudicator cache and verify its content hash/entry count;
- reject any completed episode ID with different content;
- never truncate or overwrite ledgers; new attempts append with explicit reason;
- quarantine non-contiguous or partial files under `recovery/`, hash them, and require a reconciliation receipt.

The LR uses absolute step. Wave changes and power cycles do not reset schedule, seed, fuse history, or LR.

### Cleanup distinction

Training completion, evidence completion, and cleanup completion are separate fields. Because ART close can hang after successful merged training, a run may be `TRAIN_WAVE_COMMITTED` with `CLEANUP_DEGRADED_ART_CLOSE_SKIPPED`. That does not invalidate an already hashed checkpoint/ledger, but GPU teardown must still be verified with an empty compute-app list before the next phase.

---

## 4. Authorization phases and budgets

## 4.1 Recommended phase ladder

| Phase | Scope | Episode ceiling | Gate to next phase | Receipt binds |
|---|---|---:|---|---|
| A | CPU packet freeze only | 0 | tests/reviews pass; hashes frozen | modules, membership/B4, schedule, contract, dev panel, selector/tripwires, budgets |
| B | Rule-1 disposable environment exploration | ≤16 | full stack reaches pair + judge + analyzer; no measurement claim | host/runtime/model/simulator identities and disposal boundary |
| C | Rule-15 episode-path measurement smoke | ≤64 (8 tasks×K8) | non-reject pairs written, JRA pass, artifact shape accepted | exact task/episode IDs, receipt SHA, runtime manifest |
| D | short GRPO smoke | 10×8×8 = 640 | checkpoint 0010 durable; resume rehearsal; no fuse/JRA failure | exact 10-step prefix, hyperparams, replacement ceiling=0 or separately stated |
| E1 | long wave steps 1–100 | 6,400 base | step-100 dev look; audit/receipt clean | schedule range, cumulative ceilings, prior checkpoint |
| E2 | steps 101–200 | 6,400 base | futility + R2 + R3/R4 at 200 | prior wave terminal checkpoint hash; analyzer results |
| E3 | steps 201–300 | 6,400 base | step-300 R2/selector status | same |
| E4 | steps 301–400 | 6,400 base | R3/R4 at 400 | same |
| E5 | steps 401–500 | 6,400 base | final dev look + selector | same |
| F | candidate freeze only | 0 | one eligible checkpoint selected | selector inputs/outputs, checkpoint tree, no T5 access |

The 10-step smoke should use a separate disposable model/run root and is not part of the formal 500-step scientific schedule. If the owner wants every optimizer step to count scientifically, authorize it as steps 1–10 and then require a proven exact resume; this is more complex and not recommended.

## 4.2 Budget summary

### Training

- base formal train: **32,000 episodes**;
- optional deterministic replacement reserve: **1,600 episodes**;
- short GRPO smoke: **640 episodes**;
- episode-path smoke: **64 episodes**;
- maximum pre-T5 T4 train/smoke total with reserve: **34,304 episodes**.

### Dev monitoring

Preferred full-dev design:

- step 0 + 100/200/300/400/500 = 6 × 2,400 = **14,400 episodes**.

R3/R4 audits should reuse stored dev trajectories wherever possible. Any new rollout audit allowance must be explicit; do not hide it under training rollouts.

### Adjudicator

For 32,000 base train rollouts:

- empirical live-call range: **11,770–52,200**;
- empirical cost range: **RMB 10.3–47.4**;
- recommended train ceiling: **55,000 live calls and RMB 55**, warning at 80%;
- replacement/smoke/dev/audit calls need additive ceilings based on the same observed range.

A conservative all-T4 ceiling, if full dev is authorized together, is **85,000 live calls / RMB 90**. This is a governance ceiling, not a forecast. Actual provider billing and GPU rental caps remain owner-supplied because the repository does not establish a current GPU hourly price.

### Wall time

The board's 4–8 week T4 estimate should remain the owner-facing schedule. The packet must calibrate throughput in Phase C/D and refuse a wave if projected wall time exceeds the owner cap (workflow Rule 5). Do not translate historical 15-step sessions linearly without calibration; long-run dev/audit and interruptions dominate.

## 4.3 What each long-wave continuation receipt must bind

Every E-wave receipt must bind:

- prior receipt SHA and cumulative authorized episodes/calls/RMB;
- exact step interval and schedule SHA;
- prior terminal checkpoint tree/content SHA;
- `last_fully_audited_step` ledger root hash;
- start and expected end LR from the absolute 500-step schedule;
- membership/B4/dev panel hashes;
- executed module manifest and runtime environment manifest;
- agent/simulator/reward/JRA identities;
- run-root binding and host/GPU topology constraint;
- base versus replacement ceilings;
- dev/audit look due at wave end;
- all R2/futility/R3/R4 thresholds;
- explicit forbidden boundaries: final holdout, T5, admission, Phase 7, provider generation, SFT booster.

---

## 5. Implementation work breakdown — only after owner approves this plan

Maximum three concurrent workers; file ranges do not overlap.

### Worker 1 — contract, schedule, and sampler audit

**Owns only:**

- `phase6/plan030_p5_t4_contract.py`
- `phase6/plan030_p5_t4_schedule.py`
- `tests/unit/test_plan030_p5_t4_contract.py`
- `tests/unit/test_plan030_p5_t4_schedule.py`
- generated CPU packet artifacts under a new P5-T4 packet/evidence directory

**Deliverables:** exact 500-step schedule, split/holdout isolation proof, band/cell/terminal/task/family concentration report, deterministic replacement queues, self-hashes.

### Worker 2 — transactional train/resume driver

**Owns only:**

- `phase6/plan030_p5_t4_train_driver.py`
- narrowly scoped additive hook(s) in `phase6/art/train_grpo.py` only if unavoidable
- `tests/unit/test_plan030_p5_t4_train_driver.py`
- resume/reconciliation fixtures

**Must not edit:** schedule/contract, monitor/analyzer, packet launcher.

**Deliverables:** exact schedule consumption, step commits, checkpoint hashing, RNG/cache state, absolute LR resume, append-only ledger, cleanup-status separation.

### Worker 3 — monitor, audits, preflight, and launcher

**Owns only:**

- `phase6/plan030_p5_t4_monitor.py`
- `phase6/plan030_p5_t4_preflight.py`
- new `phase6/cuda-packets/P5-T4-*` launcher/receipt templates
- corresponding tests

**Deliverables:** step-0/dev looks, selector, R2/futility/R3/R4 analyzers, content manifest, run-root binding, budget gates, smoke and wave launch boundaries.

### Orchestrator integration duties

- personally run CPU tests and inspect all generated hashes;
- execute one full episode path during review as Rule 15 requires;
- rehearse kill/restart at three boundaries: before optimizer, after optimizer before commit, after step commit;
- verify worker file ownership and no overlap;
- only after owner authorizes commit: commit, immediately push, verify remote SHA per Rule 14;
- power on only after CPU packet and exact receipt are ready.

---

## 6. Owner decision checklist

Only three decisions are genuinely underdetermined by repository science:

1. **Replacement reserve authorization**
   - **Recommended:** authorize base 32,000 plus a separately metered 1,600-rollout reserve, usable only when a step has <6 kept groups and subject to cell-futility caps.
   - Alternative: no reserve; accept lower/variable gradient yield and stop on persistent cell futility.

2. **Wave authorization style**
   - **Recommended:** owner signs the 500-step scientific ceiling but releases compute wave-by-wave, with mandatory continuation receipts at 100-step boundaries and a hard futility decision at 200.
   - Alternative: one execution receipt for all 500 steps; simpler administratively, weaker control over a multi-week billed run.

3. **Spending ceilings**
   - Set GPU wall-clock/rental cap per wave.
   - Set provider ceilings. Recommended train ceiling: 55,000 live calls / RMB 55; recommended full T4 ceiling with full dev/audits: 85,000 / RMB 90.

No owner decision is needed on K, start identity, reward/JRA parity, holdout isolation, 8 submitted groups/step, checkpoint/dev cadence, or the need for R3/R4: those are already frozen or strongly determined by repository evidence.

---

## 7. Red lines / non-goals

1. This report does not authorize CUDA, training, provider calls, formal evaluation, final-holdout access, commit, or push.
2. Never start from C15-FWRP2; fresh ckpt720 only.
3. Never place dev or holdout in the gradient path. The hard predicate is `split=train AND may_enter_gradient=true`.
4. T4 must not load or enumerate final-holdout episode content. T5 is a separate owner gate.
5. Never treat `UNKNOWN` B4 rows as learnable without completing their missing K8 evidence.
6. Never reinterpret 7 expected kept groups as 7 submitted groups. Submit 8; filter honestly.
7. Never regenerate a completed schedule step, overwrite an audited episode, reset LR on resume, or silently reuse a nonmatching adjudicator cache.
8. Never bind execution only to a commit pointer. Bind exact executed files, model/simulator trees, contracts, schedules, and runtime identity.
9. Never use aggregate dev gain alone to select a checkpoint; breadth and terminal/cell floors precede aggregate.
10. Never tune R2/futility/R3/R4 thresholds after observing training results.
11. Never use T4 dev looks as repeated mini-T5 claims. They are model-selection and stop surfaces only.
12. No SFT booster, new generated data, reward change, judge change, simulator change, K change, or hyperparameter sweep inside this authorization.
13. No automatic continuation beyond step 500. “No scientific hard limit” is not an unbounded receipt.
14. Any substantive R3 gaming or R4 simulator exploit is a stop, not a prompt to patch measurement mid-run.
15. A successful optimizer run with hung cleanup is not automatically failed, but evidence and GPU teardown must be separately proven.

---

## Evidence index

Primary repository sources consulted:

- `phase6/tickets/tickets-phase6-plan030-stage-p5-20260805.md`
- `phase6/handoff/p5_t4_handoff.md`
- `docs/orchestrator-workflow-rules-gpu-rounds.md`
- `phase6/data/plan030_p5_t3b_members_v1/tasks.jsonl`
- `phase6/data/plan030_p5_t3b_partition_v1/membership_manifest.json`
- `phase6/artifacts/plan030_p5_t3b_learnability_probe_evidence/merged_b4/{b4_report_merged.json,classification_merged.jsonl,per_cell_merged.json,summary.json}`
- `phase6/art/train_grpo.py`
- `phase6/art/scenario_sampler.py`
- `phase6/art/tier0_stability.py`
- `phase6/art/model_config.py`
- `phase6/plan030_p5_jra.py`
- `phase6/plan030_receipt_binding.py`
- `phase6/plan030_p5_contract.py`
- `src/agentic_gov/runtime/simulator_leak_monitor.py`
- `phase6/cuda-packets/SR6-C0-C15-RANGE80-FORMAL/`
- `phase6/artifacts/sr6_c0_c15_formal_execution_evidence/c0c15_0724_084538/`
- `phase6/artifacts/sr6_c0_range80_10step_mechanical_smoke/sr6c0_0724_070901/summary.json`
- `phase6/artifacts/s3r2_cuda_evidence/t4r2/summary.json`
- `phase6/artifacts/s4_cuda_evidence/t8_b2_run/summary.json`
- `research-proposal/expert-review-p5-plan-20260805.md`
- `research-proposal/phase6-exit-and-good-model-strategic-plan-20260805.md`
