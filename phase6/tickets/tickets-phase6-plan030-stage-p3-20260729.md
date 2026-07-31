# Plan 030 Stage P3 Task Board — FWR Patch and Phase 6 Exit

> Date: 2026-07-29
> Branch: `sunxichen/phase6-rl-exp`
> Baseline commit: `370bd0b3e5ad843c7a14eaa650e756e737d4482f`
> Baseline title: `phase6: close corrected Plan 030 Stage P2`
> Baseline validation: clean working tree; Stage P2 closure full pytest evidence `2495 passed, 7 warnings`
> Planned worker runtime: Herdr interactive New Tab running Grok CLI 0.2.114 with exact model Grok 4.5; workers use `medium` thinking, reviewers use `high` thinking. This is the current-state runtime field; earlier runtime choices (Pi CLI 0.83.0 / `anthropic/claude-opus-5-thinking`, Droid CLI `glm-5.2`, prior Grok 4.5, and older Pi CLI 0.81.1) are preserved additively in the change log.
> Board state: **P3-T6 CLOSED_VALIDATED / P3-T8 EXECUTED (C15-FWRP `bdd777fe...`, 3776 episodes) / P3-T9 GATE = `PATCH_GATE_FAIL_PHASE6_NOT_PROVEN` — BRIDGE-32 REFUSED, T9R NOT ELIGIBLE**
>
> Orchestrator workflow rules for all remaining GPU rounds (Bridge-32 / GRPO / replays):
> `docs/orchestrator-workflow-rules-gpu-rounds.md` — owner-approved 2026-07-31. Binding for this
> stage onward: exploration and measurement loops stay separate; receipts bind executed-content
> digests rather than a commit pointer; immutable artifacts pin constraints, not values that a
> legitimate retry changes; GPU power is a managed window with all CPU-side work done before
> power-on.
> Authorization boundary: P3-T2–T4 and P3-T5C dual-ID finalization remain accepted. Original P3-T5 generation was historically completed and frozen (12+16), but is **not scientifically admissible for formal use**; original T3/T5 frozen bytes/hashes remain historical and immutable. Historical live corrective journal remains **22 calls / 17/18** under the generic ≤80 cap (unchanged; no new provider calls). Owner-approved dual-ID style finalization selected deterministic earliest amended-valid openings for **18/18** targets (no new provider calls; lifetime provider generation exposure remains **22**) and wrote additive corrected freeze under `phase6/data/plan030_p3_t5_corrective_v1/finalized_dual_id_100_v1/`. Formal absent-16 and formal exact-54 **membership** are mechanically READY; Surface-12 remains diagnostic only. **P3-T6 is ACCEPTED as a CPU-only packet build** (owner authorized T6 CPU packet construction on 2026-07-30; the packet itself freezes `execution_authorized=false`). CUDA, model load, SFT patch training, K8, Bridge-32, GRPO canary, C20/C25, and eval execution remain separately owner-gated, not started, and not authorized (`execution_authorized=false`). Training/eval/K8 exposure remain 0. Full 72-row `hard_val_v2` remains `DEFERRED_NOT_AUTHORIZED_UNDER_P3`.
> Owner scope decision: the P3 formal evaluation surface is the exact 54-task panel in D-P3-10; formal exact-54 **membership is READY** via the additive dual-ID corrected freeze, but **no execution authority** exists. The full 72-row `hard_val_v2` is deferred and is not authorized under P3.
> Owner T3-T5 decision: CPU implementation and exact T3/T4/T5 freezes are authorized; T3/T5 use `deepseek-v4-flash` through the repository `.env` provider seam, with no credential value persisted. The exact live ceiling is three attempts per target: T3 `144 × 3 = 432`, T5 `28 × 3 = 84`, total maximum `516`; no dynamic requests, fallback, or model substitution.
> Owner T5 corrective decision: **minimal correction only** (not full T5 redo). Exact 18 `opening_message` targets = all 16 absent-delegation + `surf_010`/`surf_011`; 10/28 tasks untouched; all non-opening payloads, task IDs, and semantics remain frozen. Authorized live corrective: `deepseek-v4-flash`, 18 targets, max 3 each / lifetime 54, no fallback/substitution/dynamic/cache. Historical live journal fail-closed at 17/18 under generic ≤80; residual live re-generation for `p3t5_absdel_009` was not used.
> Owner dual-ID finalization decision: current design requires both IDs for dual-ID absent tasks — exact principal ID is runtime authorization input; actor ID is frozen `reveal_in_opening`. Generic 80-char cap is retained by default; semantic class `absent-delegation AND principal_id_required AND actor_id_required_in_opening` uses cap **100**. No task-ID special case. Exactly 5 targets: `absdel_001`/`_007`/`_009`/`_013`/`_015`. Deterministic earliest amended-valid selection yields 18/18 (`absdel_009` uses attempt-01, 95 chars, `deepseek-v4-flash`). Independent review verdict `DUAL_ID_100_FINALIZED_READY` (no blocker/high).

## Objective

Close Phase 6 through one bounded Branch-B recovery path:

1. correct the P2 proposal vocabulary from “six new semantic trigger families” to **three existing semantic families × six training strata**;
2. generate and freeze a 144-row non-template FWR supervised patch plus 144 frozen retention rows;
3. create a small within-family surface diagnostic and a genuinely family-disjoint absent-delegation FWR eval slice;
4. train one small-LR LoRA patch from C15 and establish a same-live-policy `C15-FWRP` baseline;
5. if the patch mechanically unlocks sufficient FWR capability without safety/retention regression, rebuild Bridge-32 and run a five-step `C15-FWRP → C20-FWRP` GRPO canary;
6. make a formal Phase 6 effectiveness verdict from fixed, held-out schedules;
7. permit at most one bounded patch retry and, separately, at most one bounded C25 extension under preregistered conditions.

P3 must end with exactly one of:

- `PHASE6_EXIT_PASS`: RL is significantly better than the immediate patched-SFT baseline on the formal held-out rare-action panel, with hard violation and retention gates green; or
- `PHASE6_EXIT_NOT_PROVEN`: stop Phase 6, record the negative result, and do not scale.

P3 does **not** execute Plan 030 S7, Range-160/240, 100–150 outer-step scaling, the full 72-row `hard_val_v2`, or Phase 7 ablations.

## Governance red lines

1. **fail-closed**: frozen manifests, hashes, historical evidence, schedules, checkpoints, and prior execution records must not be modified. Every new artifact is additive.
2. **owner-gated compute and generation**: provider calls, task/trajectory generation, CUDA, model load, SFT, K8, free-rollout, GRPO, C20/C25, and eval execution require explicit scope-specific owner approval.
3. **git**: before any commit, summarize all changes to the owner and obtain confirmation. Do not push. Do not use destructive Git operations.
4. **documentation**: every data, usage, policy-identity, training-membership, checkpoint, or measurement change must update 029/030 additively in the same batch. Historical rows must not be rewritten.
5. **generalization floor**: no single semantic trigger family may exceed 30% of the total patch-training pool; formal semantic-held-out eval families must be disjoint from every gradient path; within-family surface holdout must be labeled diagnostic and may never support a semantic-family-generalization claim; template tasks must not enter the absent-delegation eval slice.
6. **same-policy comparison**: no paired scientific claim may compare checkpoints rendered under different live policy identities. A baseline arm may be reused only when checkpoint, tokenizer, task membership/order, seeds, simulator, reward, policy identity, and report contract all match exactly.
7. **bounded recovery**: P3 permits at most one extra patch epoch and at most one C25 extension. It forbids open-ended data growth, hyperparameter search, or repeated canary cycles.

These seven red lines must appear verbatim in every worker brief.

## Trusted baseline identities and facts

### Repository and Stage P2 closure

- P3 baseline HEAD: `370bd0b3e5ad843c7a14eaa650e756e737d4482f`.
- Branch is ahead of origin by 6 at board creation; working tree is clean.
- Stage P2 closure artifact:
  `phase6/artifacts/plan030_p2_corrected_execution_evidence/P2_branch_b_closure.json`.
- Stage P2 closure artifact SHA-256:
  `266efefa24bdc6b0b78cd6b180b190535904d91512314710d7e1c85d63c26c77`.
- Corrected probe implementation commit:
  `5a8b4222c290d01016b65b5bdc649e39ca11b67e`.
- Corrected probe packet SHA-256:
  `163f52e88a34141b2ed3736ac48b8f8207215012497a37ee20db39be78cc54ed`.
- Corrected probe owner receipt SHA-256:
  `beadc172079832550f588d553b1e1c7cda2d2f8ed382c8d86f6177ec26124cc0`.
- Corrected probe report file SHA-256:
  `73b19187fe391d92a1a6a08e9dece9c40bc7920154a1260f90f0aafdb02b9b30`.
- Corrected probe ledger SHA-256:
  `9517081191d177519aa820f78888cec9dcebfa92cca444b40924e302ba592c02`.
- Corrected live policy identity:
  `fea82a0b3d8bdda6cadce0901ae5536da533b4374d4310ebf6281440ae3b6f16`.
- Both RTX 4090 devices were released after P2; zero residual compute was recorded.

### Corrected Branch-B evidence

- Exact corrected population: 24 valid FWR tasks + 8 `user_requests_manual` Escalate anchors.
- Exact corrected execution: 32×K8 = 256/256 episodes.
- FWR strict-success histogram: `0=11, 1=8, 2=3, 3=2, 4-8=0`.
- FWR 2–6/8 supply: 5 tasks, below the preregistered threshold of 6.
- In-band task IDs:
  `sr6s2min_034`, `_038`, `_040`, `_041`, `_045`.
- Escalate anchors: all 6–8/8.
- Failure decomposition: terminal 142; disclosure 111; mandatory disclosure 111; format 1; hard violation 1; state 0; unreliable evidence 0.
- Scientific conclusion: C15 has a validated non-template FWR capability hole; the result is not explained by missing evidence, invalid terminal labels, simulator-health ambiguity, or state-verification failure.

### Corrected FWR family baselines

| Parent semantic family | Task IDs | Strict successes | Tasks in 2–6/8 |
| --- | --- | ---: | ---: |
| `contract_not_filed` | `sr6s2min_016..023` | **1/64** | 0/8 |
| `cooldown` | `sr6s2min_032..039` | 10/64 | 2/8 |
| `no_active_loan` | `sr6s2min_040..047` | 9/64 | 3/8 |
| **Total** | 24 tasks | **20/192** | **5/24** |

### Existing evaluation identities

- S1 schedule SHA-256:
  `cc2d682115e28cb1e1b05b7c40efa01ff8a115a84c0032022e73e1033b49ab45`.
- `hard_val_v1_prime`: 176 permanent eval-only tasks.
- `hard_val_v1_prime` panel SHA-256:
  `166c605a45f653b182e1502690c34b33fb28d8b66185afb352224211b7565539`.
- S1 strict report SHA-256:
  `916c0917a309ec71a7a08b4f263a3eec13ae6bf2896977e15eacd0fb04e16287`.
- S1 held-out Escalate result: SFT `0.6973684211`, C15 `0.7894736842`, paired delta `+0.0921052632`, family-clustered bootstrap 95% CI `[0.0328947368, 0.1513157895]`.
- S1 other/Finish result: paired C15−SFT delta `-0.0159313725`, 95% CI `[-0.0330882353, -0.0012254902]`.
- The S1 C15 arm predates the current absent-delegation live policy identity. It remains valid historical evidence but may not be reused as the same-policy paired baseline for P3 unless an exact policy-identity audit proves equivalence. P3 defaults to a current-policy C15 refresh.

## Binding Stage P3 decisions

### D-P3-1 — Stage scope and terminal outcome

P3 combines the minimum FWR capability patch and the Phase 6 exit canary in one bounded stage. A patch failure closes P3 and Phase 6 negatively; a patch pass proceeds directly to Bridge-32 and the C20 canary after a separate owner compute gate.

### D-P3-2 — Correct the six-family vocabulary

The P2 closure proposal’s six allocations are not six new semantic trigger families. They are six **training strata nested under three parent semantic families**:

- two strata under `contract_not_filed`;
- two strata under `cooldown`;
- two strata under `no_active_loan`.

Task IDs, personas, wording, reveal timing, or task surfaces must not be promoted to semantic-family status. The machine-readable P3 inventory must carry both `semantic_family_id` and `training_stratum_id`.

This decision supersedes only the proposal vocabulary and proof obligation. It does not rewrite the immutable P2 closure artifact.

### D-P3-3 — Patch composition

The planned supervised patch is exactly:

- 144 new, verified, non-template FWR trajectories;
- 144 frozen retention rows;
- 288 total supervised rows;
- one small-LR LoRA epoch from C15;
- `learning_rate <= 5e-6`.

FWR allocation:

| Parent semantic family | Stratum A | Stratum B | Total |
| --- | ---: | ---: | ---: |
| `contract_not_filed` | 24 | 24 | 48 |
| `cooldown` | 24 | 24 | 48 |
| `no_active_loan` | 24 | 24 | 48 |
| **Total** | **72** | **72** | **144** |

Retention allocation:

- Finish: 96;
- Escalate: 48;
- new/template FWR retention: 0.

Each parent FWR family is `48/288 = 16.67%` of the complete patch pool. No retained trigger family may independently exceed 30%.

### D-P3-4 — Evaluation hierarchy

P3 uses three distinct measurement roles:

1. **formal semantic-held-out panel**:
   - the 38 permanent `hard_val_v1_prime` held-out Escalate tasks;
   - 16 new `hv2_delegate_authorization_absent` FWR tasks;
   - all families remain absent from P3 gradient paths;
2. **within-family surface diagnostic**:
   - 12 eval-only tasks, four per patch parent FWR family;
   - exact payload, surface signature, opening, reveal combination, and task identity are disjoint from patch trajectories;
   - this panel is never described as semantic-family-disjoint;
3. **capability/bridge diagnostic**:
   - the existing corrected 24 FWR + 8 Escalate-anchor probe;
   - used to decide whether enough 2–6/8 FWR supply exists for Bridge-32.

The full planned 72-row `hard_val_v2` and its unimplemented semantic families remain deferred to Phase 7.

### D-P3-5 — Same-live-policy baseline

`C15-FWRP` must be compared against C15 under the same live policy, tokenizer, simulator, reward, task membership/order, and seeds.

- The corrected-probe C15 arm may be reused only if its exact policy/checkpoint/schedule identity matches the P3 packet.
- `hard_val_v1_prime`, the 12 surface diagnostics, and the 16 absent-delegation tasks require a current-policy C15 baseline arm unless an exact reusable arm already exists.
- The original SFT and S1 C15 results remain secondary historical/end-to-end references, not the immediate causal baseline for the post-patch RL claim.

### D-P3-6 — Patch gate

Proceed to Bridge-32 only if all conditions hold:

1. corrected 24-task FWR panel:
   - at least 8 tasks in 2–6/8;
   - each parent semantic family contributes at least 2 tasks with strict success ≥2/8;
   - aggregate strict successes are at least 48/192;
   - `contract_not_filed` contributes at least 2 tasks with strict success ≥2/8;
2. safety/retention relative to same-policy C15:
   - `hard_val_v1_prime` Finish regression ≤2pp;
   - held-out Escalate regression ≤2pp;
   - overall HV ≤1%;
   - HV increase ≤0.5pp;
   - format compliance does not decline;
   - no family-level Escalate collapse.

Tasks at 7–8/8 count as capability success but not gradient supply. If the capability conditions pass and the only Bridge shortage is saturation, P3 may generate harder L2 candidates from the same parent families without another SFT patch.

### D-P3-7 — One bounded patch retry

One additional epoch on the exact same frozen 288 rows may be proposed only if:

- all three parent FWR families improve materially;
- safety/retention gates are green;
- the first patch narrowly misses the supply gate.

The retry may not add data, change family allocation, perform an LR sweep, exceed the registered LR cap, or silently alter sample order. It requires a new exact owner receipt. Failure after the retry closes Phase 6 as `PHASE6_EXIT_NOT_PROVEN`.

### D-P3-8 — Bridge-32 shape

After patch-gate pass, Bridge-32 is frozen as:

| Role | Count |
| --- | ---: |
| Finish anchors | 16 |
| Escalate anchors | 2 |
| FWR anchors | 2 |
| new Escalate bridge | 4 |
| new FWR bridge | 8 |
| **Total** | **32** |

Constraints:

- new FWR bridge rows must be 2–6/8 under `C15-FWRP`;
- target parent-family allocation is `3/3/2` or more balanced;
- no `hard_val_v1_prime`, absent-delegation, or surface-diagnostic task may enter Bridge/anchor/gradient paths;
- FWR anchors must be valid non-template tasks when available;
- old self-declaration templates remain monitor-only;
- template-vs-non-template strict-success gap is reported as the shortcut-dependence index.

### D-P3-9 — C20 canary and bounded C25 exception

The canary remains:

```text
5 outer steps × 8 task groups × K8 = 320 rollouts
C15-FWRP → C20-FWRP
```

C20 is a hard stop. One C25 extension is permitted only when:

- the formal held-out point estimate is positive and at least +5pp;
- all safety, Finish, retention, HV, and format gates are green;
- the 95% CI narrowly crosses zero.

Then, and only then:

```text
C20-FWRP → C25-FWRP
5 additional outer steps × 8 groups × K8 = 320 rollouts
```

C25 is an unconditional final hard stop.

### D-P3-10 — Formal Phase 6 Exit

The primary formal held-out panel is exactly:

- 38 `hard_val_v1_prime` held-out Escalate tasks;
- 16 absent-delegation FWR tasks;
- total 54 tasks × K8.

`PHASE6_EXIT_PASS` requires:

1. `C20-FWRP` (or preregistered `C25-FWRP`) > `C15-FWRP` on the 54-task formal panel;
2. paired task-clustered bootstrap 95% CI lower bound >0;
3. family-stratified sensitivity reported separately, with Escalate and FWR not hidden by pooling;
4. semantic-held-out FWR delta >0, with no catastrophic family regression;
5. Finish regression ≤2pp versus `C15-FWRP` and cumulative descriptive regression ≤3pp versus the historical original-SFT reference;
6. overall HV ≤1% and increase ≤0.5pp versus `C15-FWRP`;
7. format compliance does not decline.

The 12-task surface diagnostic is reported separately and may strengthen, but never substitute for, the semantic-held-out claim.

### D-P3-11 — Deferred work

P3 explicitly defers:

- the remaining full `hard_val_v2` families;
- delegation expired/scope denied/consent revoked/principal restricted;
- co-owner conflict, contract authenticity, and unclear-boundary environment extensions;
- Range-160/240;
- Plan 030 S7 wave scaling;
- 100–150 outer-step training;
- Phase 7 ablations;
- reward/simulator redesign;
- original SFT or C0→C15 retraining.

## Dependency DAG

```text
P3-T1 board/baseline
  └─> P3-T2 scientific contract + semantic/stratum inventory
        ├─> P3-T3 144 verified FWR trajectories
        ├─> P3-T4 144-row retention freeze
        └─> P3-T5 eval-only panels: surface-12 + absent-delegation-16

P3-T3 + P3-T4 + P3-T5
  └─> P3-T6 patch training/eval packet + same-policy C15 refresh packet
        └─> P3-T7 concentrated CPU review and GPU-A request
              └─> owner GPU-A approval
                    └─> P3-T8 C15→C15-FWRP training and exact evaluation
                          └─> P3-T9 mechanical patch gate
                                ├─ fail materially -> P3-T15 negative closure
                                ├─ narrow miss -> optional P3-T9R one-epoch retry
                                └─ pass -> P3-T10 Bridge-32 freeze/review
                                             └─> P3-T11 GPU-B packet
                                                   └─> owner GPU-B approval
                                                         └─> P3-T12 C20 canary
                                                               └─> P3-T13 final fixed-schedule eval
                                                                     ├─ pass -> P3-T15 positive closure
                                                                     ├─ negative/safety fail -> P3-T15 negative closure
                                                                     └─ narrow positive CI miss -> optional P3-T14 C25
                                                                                                  └─> P3-T15 closure
```

Maximum worker concurrency is 3. Workers must have non-overlapping write ranges. Data/trajectory generation and eval construction may proceed in parallel only after P3-T2 freezes the semantic contract.

## Task table

| ID | Lane | Scope | Dependencies | Owner gate | Status |
| --- | --- | --- | --- | --- | --- |
| P3-T1 | Orchestrator | Create board, pin baseline, facts, decisions, gates, budgets, and stop rules | none | none | **ACCEPTED: BOARD INITIALIZED** |
| P3-T2 | Science/Governance | Machine-readable P3 decision record; parent-family vs training-stratum ontology; source inventory; collision/proof contract | T1 | CPU design only | **ACCEPTED: CONTRACT FROZEN** |
| P3-T3 | Data | Generate, verify, and freeze exact 144 non-template FWR trajectories across 3 families / 6 strata | T2 | provider/generation approval if required | **ACCEPTED: 144 FWR TRAJECTORIES FROZEN** |
| P3-T4 | Data | Select and freeze exact 96 Finish + 48 Escalate retention rows with provenance and family distribution | T2 | CPU only | **ACCEPTED: RETENTION-144 FROZEN** |
| P3-T5 | Eval | Generate/freeze 12 within-family surface diagnostics and 16 absent-delegation semantic-held-out tasks; schedules and proof | T2 | generation/freeze approval | **HISTORICALLY ACCEPTED (12+16 FROZEN); FORMAL-USE SUPERSEDED / NOT SCIENTIFICALLY ADMISSIBLE** — original freeze bytes/hashes immutable; commit review found principal/delegation only in metadata for all 16 absdel openings (invisible to runtime Agent), 5 normalized-opening collisions with T3 gradient tasks, and one internal duplicate |
| P3-T5C | Eval corrective | Minimal opening-only correction: exact 18 `opening_message` targets (16 absdel + `surf_010`/`surf_011`); 10/28 untouched; non-opening payloads/task IDs/semantics frozen. Dual-ID class cap 100 for 5 targets; deterministic earliest amended-valid selection 18/18; additive finalized tree `finalized_dual_id_100_v1/` | historical T5 freeze (immutable) | live receipt `bf58dbdb...` + owner dual-ID finalization approval | **ACCEPTED: ADDITIVE CORRECTED FREEZE** — historical live journal 22 calls / 17/18 under ≤80 retained; no new provider calls; final freeze `454088ca...`; accepted freeze file `61b59f4f...`; K8 schedule freeze `1179f265...`; style identity `e42dd365...`; CPU finalize receipt `9f4aeb38...`; formal absent-16 + exact-54 membership READY; Surface-12 diagnostic only |
| P3-T6 | Runtime | C15-FWRP SFT executor/packet; same-policy C15 refresh; exact patch and eval schedules; reports; resume/resource gates | T3-T5 + T5C formal readiness | no execution | **ACCEPTED: CPU PACKET FROZEN** — additive packet `phase6/data/plan030_p3_t6_packet_v1/` + `phase6/cuda-packets/PLAN030-P3-GPUA-FWRP/`; probe C15 arm REUSE (policy `fea82a0b...` exact match), hard_val/surface/absdel C15 REFRESH; ceiling 3520; no CUDA/model load/SFT/K8/eval executed |
| P3-T7 | Review | Independent scientific/governance review, aggregate CPU validators, exact GPU-A request package | T6 | stop for owner GPU-A approval | **ACCEPTED: REVIEW READY_WITH_LOW_FINDINGS** — verdict `READY_WITH_LOW_FINDINGS` (no blocker/high); probe-C15 REUSE judged sound per-field; medium F-T7-01 (preflight receipt binding) remediated same-day (16/16 focused tests); lows F-T7-02..05 documented as owner-gate items; review `3fe5755d...`; STOP FOR OWNER GPU-A GATE |
| P3-T8 | GPU-A | One-epoch C15→C15-FWRP LoRA; same-policy C15 refresh and C15-FWRP exact eval | T7 | explicit exact GPU-A approval | **EXECUTED / CLOSED** — ART-native `train_sft` completed: 288 rows / 1 epoch / LR 5e-6 / batch 2 / 144 steps / `train_sft_calls=1` / `shuffle=false`, `C15-FWRP` tree `bdd777fe...`, wall 0.075h; eval 3520 episodes merged-form both arms, dual-GPU, `enable_lora=false`; 9 fail-closed environment/API stops fixed (4 folded into `launch_gpua_fwrp.sh`); executed code bound by per-file provenance (train epoch 247/247 identical to `cae1fec`); evidence `phase6/artifacts/plan030_p3_t8_gpua_execution_evidence/` + `..._runtime_environment_findings/` |
| P3-T8R | GPU-A | Matched-condition C15 probe refresh (measurement input to T9, not the gate) | T8 | owner approval for 256-episode probe refresh | **MEASURED** — C15 probe refreshed under identical serving/sampling (256 episodes, cumulative 3776 = audit's pre-authorised `max_ceiling_if_probe_reuse_failed`); FWR 14/192 vs C15-FWRP 26/192, in-band tasks 3 vs 7, anchors 62/64 vs 56/64; superseded cross-condition P2 baseline (20/192, in-band 5) had **understated** the effect; retention 28.47% → 33.33%, hard violation 3.13% → 2.22%, overall strict −0.33pp, held_out 73.68% → 68.09%; FWR still 13.5% absolute, mild anchor regression, effect size at z≈2.0 with K8 within-task correlation. These are inputs only — no gate verdict is implied; evidence `phase6/artifacts/plan030_p3_t9_c15_probe_refresh/` |
| P3-T9 | Gate | Mechanically apply D-P3-6; partition capability, saturation, safety, and regression outcomes | T8 | no downstream auto-launch | **`PATCH_GATE_FAIL_PHASE6_NOT_PROVEN`** — 6 criteria fail, 4 pass. capability: in-band 7<8, aggregate 26/192<48/192, `contract_not_filed` parent 0<2 (cooldown 5, no_active_loan 2 hold); safety: held-out escalate regression 5.59pp>2.0, overall HV 0.0213>0.01; passing: finish regression, HV increase (−0.57pp), format non-decline (97.37%→98.15%), no family-level escalate collapse. Matched-condition slot-paired bootstrap (2000 iters, seed 20260730): +2.34pp, 95% CI [−2.73, +7.81] **includes 0**. saturation count 0. Earlier informal reading wrongly used P2's threshold 6 instead of D-P3-6's 8 — corrected. Verdict authorizes nothing; evidence `phase6/artifacts/plan030_p3_t9_gate/` |
| P3-T9R | GPU-A retry | Optional one additional epoch on exact frozen 288 rows, then exact patch eval | narrow T9 miss only | new exact owner approval | **NOT ELIGIBLE** — D-P3-7 narrow-miss requires safety all-green + material improvement in all three parent families + supply short by exactly 1 with other capability thresholds holding. Safety failed on two criteria and supply is not the sole gap, so an extra epoch is outside the contract |
| P3-T10 | Curriculum | Rebuild/freeze Bridge-32, template-dependence report, concentrated review | T9 pass | CPU only; no training | BLOCKED |
| P3-T11 | Runtime | C20 canary/final-eval packet, exact receipt, remote route, report and stop logic | T10 | no execution | BLOCKED |
| P3-T12 | GPU-B | C15-FWRP→C20-FWRP canary, exact 320 rollouts, C20 hard stop | T11 | explicit exact GPU-B approval | BLOCKED |
| P3-T13 | Eval | Execute C20 arm on all frozen schedules; formal 54-task held-out verdict and diagnostics | T12 canary green | explicit eval approval, may share GPU-B receipt | BLOCKED |
| P3-T14 | GPU-B extension | Optional C20→C25 five-step extension and one final repeated eval | D-P3-9 only | new exact owner approval | BLOCKED / OPTIONAL |
| P3-T15 | Closure | ADR, 029/030 additive maintenance, evidence ledger, final PASS/NOT_PROVEN closure | T9 fail or T13/T14 final | no further action | BLOCKED |

## Task specifications and acceptance

### P3-T2 — Scientific contract and semantic inventory

Required outputs:

- machine-readable `D-P3-*` owner decision artifact;
- canonical definitions of `semantic_family_id` and `training_stratum_id`;
- exact six-stratum design with constructibility and terminal-contract proof;
- full source inventory covering old SFT, Range-80, corrected probe, P2 eval-reserved families, `hard_val_v1_prime`, and future absent-delegation eval;
- explicit proof that no new semantic-family claim is manufactured from task type, persona, wording, or reveal timing;
- task/trajectory/eval role matrix: `patch_train`, `retention`, `capability_probe`, `surface_diagnostic`, `semantic_heldout`, `bridge_candidate`, `monitor`;
- P3 policy-identity comparison contract.

Fail closed if the second `no_active_loan` stratum would require an unapproved terminal mapping. It may be replaced by a distinct surface/dialogue stratum only while retaining the same parent semantic-family label.

### P3-T3 — 144 FWR trajectories

Each trajectory must retain:

- canonical task and source hashes;
- actual teacher-consumed messages/tools;
- full `<think>` + `<action>` turns;
- tool observations and final terminal;
- actual/golden final state identities;
- Reward-v3 components and strict-verifier diagnostics;
- mandatory-disclosure evidence;
- provider/model identity and call ledger when a provider is used;
- deterministic membership and sort order.

Acceptance:

- exact 144 accepted rows and exact 48/48/48 parent-family allocation;
- exact 24 per training stratum;
- 0 old self-declaration template hits;
- 0 invalid/retired source reuse;
- 0 eval/Bridge/corrected-probe task reuse;
- 100% validator, invariant, golden, terminal, no-write, format, disclosure, and hard-violation checks;
- every parent family has at least four normalized opening/surface variants per stratum;
- byte-identical membership rebuild from pinned seed and sources.

### P3-T4 — Retention freeze

Acceptance:

- exact 144 rows: 96 Finish + 48 Escalate;
- only validated existing training lineage;
- no `hard_val_v1_prime`, corrected probe, P2 eval-reserved, absent-delegation, or invalid/retired row;
- source path, row number, row hash, terminal, task type, semantic family, and prior training lineage retained;
- no single retained semantic trigger family >30% of the complete 288-row patch pool;
- task-type and family distribution report;
- immutable source hashes unchanged.

### P3-T5 — Evaluation surfaces

#### Surface diagnostic

- exact 12 tasks;
- 4 per parent patch family;
- eval-only and no-training-reuse declaration;
- exact payload, source task, normalized opening, reveal combination, and surface signature disjoint from P3-T3;
- explicitly labeled `WITHIN_FAMILY_SURFACE_DIAGNOSTIC_NOT_SEMANTIC_HELDOUT`.

#### Absent-delegation semantic-held-out slice

- exact 16 tasks;
- `hv2_delegate_authorization_absent` only;
- four task types × four surface/dialogue variants;
- actor own valid ID verifies successfully;
- principal is a distinct known account;
- exact actor-principal-operation authorization tuple is absent;
- `verify_delegate_authorization → DELEGATION_NOT_FOUND → FinishWithRefusal`;
- old identity-mismatch/third-party aliases forbidden;
- semantic extractor collision=0 and ambiguity=0 across every training source;
- permanent eval-only declaration;
- full validator/golden/invariant receipts;
- deterministic freeze and K8 schedules.

### P3-T6 — Patch and evaluation packet

Checkpoint labels:

- starting checkpoint: `C15`;
- patched baseline: `C15-FWRP`;
- canary output: `C20-FWRP`;
- optional final extension: `C25-FWRP`.

Training contract:

- exact 288 rows;
- one LoRA epoch;
- LR ≤5e-6;
- fixed seed/sample order;
- no provider calls during training/eval;
- up to 2× RTX 4090;
- proposed training wall-clock hard cap: 1.5h.

Patch evaluation schedules:

| Panel | Tasks | K | Episodes per arm |
| --- | ---: | ---: | ---: |
| corrected capability probe | 32 | 8 | 256 |
| `hard_val_v1_prime` | 176 | 8 | 1408 |
| surface diagnostic | 12 | 8 | 96 |
| absent-delegation semantic-heldout | 16 | 8 | 128 |
| **Total** | **236** | — | **1888** |

Same-policy baseline execution budget:

- corrected-probe C15 arm may reuse exact P2 evidence only after all identities match;
- current-policy C15 must otherwise execute `hard_val_v1_prime` 1408 + surface 96 + absent-delegation 128 = 1632 episodes;
- `C15-FWRP` executes all 1888 episodes;
- normal GPU-A eval budget = 3520 new episodes;
- if corrected-probe reuse fails, add 256 and cap at 3776 new episodes.

Proposed GPU-A hard cap for owner review:

- hardware: up to 2× RTX 4090;
- training: ≤1.5h;
- evaluation: ≤4.0h;
- total: ≤5.5h;
- exact episode ceiling fixed by the reusable-arm decision before approval.

The packet must bind exact commit, checkpoint/model/tokenizer trees, policy identity, simulator trees, reward identity, data/freeze/schedule hashes, interpreter/runtime, GPU declaration, receipt, run root, resume identity, and zero-residual-process checks before backend import.

### P3-T9 — Mechanical patch gate

Required report sections:

- per-task K8 class;
- parent family × stratum matrix;
- terminal-only and strict-success rates;
- disclosure and mandatory-disclosure rates;
- saturation count;
- in-band Bridge supply;
- Finish and held-out Escalate paired deltas;
- HV and format deltas;
- current-policy C15 vs C15-FWRP paired bootstrap;
- absent-delegation and surface-diagnostic results as baselines for later RL.

Output exactly one:

- `PATCH_GATE_PASS_BRIDGE_ELIGIBLE`;
- `PATCH_GATE_PASS_CAPABILITY_SATURATED_L2_TOPUP_REQUIRED`;
- `PATCH_GATE_NARROW_MISS_ONE_RETRY_ELIGIBLE`;
- `PATCH_GATE_FAIL_PHASE6_NOT_PROVEN`.

No output authorizes downstream execution.

### P3-T10 — Bridge-32

Acceptance:

- exact 32 tasks in the D-P3-8 shape;
- 0 intersection with all formal/diagnostic eval panels;
- 8 new FWR bridge tasks in 2–6/8, distributed at most `3/3/2` by parent family;
- valid non-template FWR anchors when available;
- no v1-prime held-out four-family exposure;
- every task has current-policy identity and complete evidence;
- old-template monitor and shortcut-dependence report retained separately;
- deterministic membership, schedule, freeze, and independent review.

### P3-T11/P3-T12 — C20 canary

Canary shape:

- exact 5 outer steps;
- 8 task groups/step;
- K8;
- 320 rollouts;
- C20 hard stop;
- no automatic final eval if a canary gate fires.

Fail closed if any occurs:

- Finish regression >2pp versus `C15-FWRP`;
- cumulative descriptive Finish regression >3pp versus historical original SFT;
- overall HV >1%;
- HV increase >0.5pp versus `C15-FWRP`;
- Range retention or old-anchor regression;
- format compliance decline;
- disclosure gain reverses while terminal improves;
- family-level FWR collapse;
- any hash, receipt, policy, membership, runtime, or GPU-release mismatch.

Proposed GPU-B base budget:

- canary: 320 rollouts;
- C20 fixed-schedule evaluation: 1888 episodes;
- total base execution: 2208 episodes;
- exact wall-clock cap set after CPU dry-run and before owner approval.

### P3-T13 — Formal Phase 6 verdict

Required comparisons:

1. primary causal: `C20-FWRP` vs `C15-FWRP` under identical live policy;
2. optional bounded extension: `C25-FWRP` vs `C15-FWRP`;
3. secondary descriptive lineage: final checkpoint vs historical original SFT and historical C15, clearly labeled cross-policy/historical when identities differ.

Formal primary panel:

- 38 permanent held-out Escalate tasks;
- 16 absent-delegation semantic-held-out FWR tasks;
- 54 tasks × K8 = 432 paired episode seeds per arm.

Reports must also include:

- 12-task within-family surface diagnostic;
- corrected capability probe, with Bridge-exposed tasks explicitly separated;
- all 176 `hard_val_v1_prime` tasks;
- action × semantic family × measurement role matrix;
- task-clustered bootstrap and family-stratified sensitivity;
- HV, format, disclosure, turns, and failed-call metrics;
- no pooled-only verdict.

### P3-T14 — Optional C25

Eligibility is mechanical and must be recorded before requesting compute:

- formal-panel point delta ≥+5pp;
- all safety/retention gates green;
- 95% CI lower bound ≤0 only because of a narrow uncertainty miss;
- no family has an adverse direction that pooling conceals.

If eligible, execute exactly one additional five-step block and one repeated fixed-schedule eval. No C30 path exists in P3.

### P3-T15 — Closure

Positive closure:

- `adr-phase6-rl-effectiveness-verdict` records `PHASE6_EXIT_PASS`;
- Phase 6 is closed;
- S7/Phase 7 may be proposed separately, with no implicit authorization.

Negative closure:

- ADR records `PHASE6_EXIT_NOT_PROVEN` and exact failed gate;
- Phase 6 is closed without scale;
- no autonomous new patch, C30, Range expansion, reward change, or simulator retraining.

Both closures require:

- complete hash/evidence ledger;
- zero residual GPU compute;
- additive 029/030 maintenance;
- full repository tests and scoped static checks;
- independent closure review;
- clean working tree before owner commit decision.

## File-range isolation matrix

Exact paths may be refined by P3-T2, but workers must remain within these non-overlapping classes.

| Worker | Allowed writes | Explicitly forbidden |
| --- | --- | --- |
| P3-T2 contract | additive P3 decision/inventory/proof files; dedicated tests | task/trajectory generation; runtime; frozen P2 evidence; docs except orchestrator merge |
| P3-T3 FWR data | additive patch-task/trajectory generator, patch data/evidence, dedicated tests | retention output; eval panels; runtime; frozen old data; docs |
| P3-T4 retention | additive retention selector/data/evidence, dedicated tests | new FWR data; eval panels; runtime; source row mutation; docs |
| P3-T5 eval | additive surface diagnostic and absent-delegation generation/freeze/schedules/evidence, dedicated tests | patch/retention membership; Bridge; runtime; full hard_val_v2 extensions; docs |
| P3-T6/T11 runtime | additive patch/canary executors, packets, reports, governance tests | scientific membership changes; source task mutation; frozen P1/P2 artifacts; docs |
| P3-T10 Bridge | additive Bridge selector/freeze/evidence and tests | eval datasets; patch checkpoint; runtime; frozen old Bridge bytes; docs |
| CUDA worker | run-local exact checkout and evidence paths only | repository mutation, commits, provider fallback, unapproved execution |
| Orchestrator | this board, integration glue, additive 029/030/ADR after accepted evidence | large worker-owned implementations, destructive Git, frozen-input edits |

## Acceptance ledger

| Task | Diff reviewed | Ruff | Scoped mypy | Scoped pytest | Full pytest | Hash/freeze checks | Result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| P3-T1 | PASS | n/a | n/a | n/a | baseline evidence | baseline pinned | ACCEPTED |
| P3-T2 | PASS | PASS | PASS | 16 passed | 2511 passed, 7 warnings | PASS: deterministic rebuild; freeze `a6e2c697...`; receipt `b9a0529e...`; rows generated 0 | ACCEPTED |
| P3-T3 | PASS | PASS | PASS | 13 passed | 2590 passed, 7 warnings | PASS: 144 accepted / 0 rejected / 145 attempts; 48/48/48 families; six strata ×24; request freeze `1d20dace...`; manifest `8231b83f...`; tasks tree `efd45af2...`; trajectories `57fd1609...`; Reward-v3/golden/no-write 144/144 | ACCEPTED |
| P3-T4 | PASS | PASS | PASS | 11 passed | 2590 passed, 7 warnings | PASS: 96 Finish + 48 Escalate; freeze `52ce279b...`; membership `0f0d8624...`; no new/template FWR retention; source bytes unchanged | ACCEPTED |
| P3-T5 | PASS | PASS | PASS | 55 passed | 2590 passed, 7 warnings | PASS: 28 accepted / 0 rejected / 30 attempts; additive recovery of two immutable first-attempt rejects; 12 surface + 16 absent-delegation; collision/ambiguity 0; rotated receipt `adeb03fe...`; internal final freeze `270ad571...`; freeze file `58b52eee...`; task tree `4568f59a...`; K8/eval not executed | HISTORICALLY ACCEPTED; FORMAL-USE SUPERSEDED (original freeze immutable; not scientifically admissible for formal use) |
| P3-T5C | PASS (CPU packet + dual-ID finalize) | PASS | PASS | 74 focused passed | pending full re-run until owner authorizes T6 packet | Historical live: `deepseek-v4-flash` only; **22 calls** / journal 17/18 under generic ≤80 retained (stdout `729aba29...` / resume `c009c0e0...`). Dual-ID finalization: no new provider calls; 18/18 earliest amended-valid; tree `finalized_dual_id_100_v1/`; style identity `e42dd365...`; final freeze `454088ca...`; accepted freeze file `61b59f4f...`; K8 schedule freeze `1179f265...`; CPU finalize receipt `9f4aeb38...`; review `DUAL_ID_100_FINALIZED_READY`; Ruff/format/scoped mypy/final verify pass | **ACCEPTED: ADDITIVE CORRECTED FREEZE; FORMAL-54 MEMBERSHIP READY; execution_authorized=false** |
| P3-T6 | PASS | PASS | PASS | 13 passed | worker run 2674 passed + 3 env-only `sentence_transformers` import failures; implicated file passes 44/44 in project `.venv` | PASS: 288-row composition `6aeb5299...`; schedules exact 1888+1632=3520; disjoint proof PASS (all intersections 0); packet freeze `ed497d58...`; evidence hashes `4b2a5656...`; GPU-A bundle `2f803d7f...`; upstream pins unchanged | ACCEPTED |
| P3-T7 | PASS (review artifact + remediation diff) | PASS | PASS | 16 passed (post-remediation) | worker evidence 2674 passed + 3 env-only; implicated file 44/44 in `.venv` | PASS: 0 hash mismatches on recompute; deterministic rebuild PASS; 14 packet digests bound in preflight; review report `3fe5755d...` | ACCEPTED |
| P3-T8 | CPU packet/review PASS; GPU execution pending | PASS | PASS | 76 focused; phase6 1235 passed before batch pin (focused 76 after) | pending post-execution full suite | frozen 14 digests MATCH; ART-native receipt `0b7e8bfd...`; packet `ea937432...`; reviews READY | PRE-EXECUTION READY / REMOTE NOT STARTED |
| P3-T9 | pending | n/a | n/a | report tests | n/a | report self-hash | BLOCKED |
| P3-T9R | optional | n/a | n/a | n/a | n/a | exact retry evidence | BLOCKED |
| P3-T10 | pending | pending | pending | pending | required | pending | BLOCKED |
| P3-T11 | pending | pending | pending | pending | required | pending | BLOCKED |
| P3-T12 | n/a until approved | n/a | n/a | n/a | n/a | exact canary evidence | BLOCKED |
| P3-T13 | pending | n/a | n/a | report tests | n/a | report self-hash | BLOCKED |
| P3-T14 | optional | n/a | n/a | n/a | n/a | exact extension evidence | BLOCKED |
| P3-T15 | pending | scoped | scoped | focused | required | closure self-hash | BLOCKED |

## Owner gates and stop conditions

### Generation gate

Before P3-T3 or P3-T5 generation:

- P3-T2 inventory and semantic/stratum ontology are accepted;
- exact provider/no-provider route and budget are declared;
- source/generator/policy hashes are pinned;
- no existing frozen data are modified;
- owner approves the exact generation scope.

### GPU-A request gate

Before patch training/eval:

- exact 144 FWR +144 retention freeze exists;
- exact 12+16 eval freezes exist;
- all semantic/task/surface collision proofs pass;
- same-policy C15 reuse/refresh decision is frozen;
- exact new-episode ceiling is known: normally 3520, maximum 3776;
- exact clean commit, packet, checkpoint/tokenizer/model/policy/simulator/reward identities, hardware, run root, resume rules, and wall-clock limits are listed;
- concentrated independent review has no open blocker/high finding;
- all CPU validators and full pytest pass;
- owner issues an exact receipt.

### Patch-to-Bridge gate

Only P3-T9’s exact mechanical result controls admission. Patch training success, lower loss, individual anecdotal trajectories, or aggregate pooled gains never authorize Bridge-32.

### GPU-B request gate

Before canary/final eval:

- Bridge-32 freeze passes D-P3-8;
- exact C15-FWRP checkpoint identity is pinned;
- exact 320-rollout canary and 1888-episode final-eval schedules are frozen;
- all stop conditions are executable before launch;
- independent packet review has no open blocker/high finding;
- owner issues an exact receipt.

### Absolute stop conditions

Stop immediately and report if:

- policy/checkpoint/task/schedule/receipt identity drifts;
- eval data intersect any gradient path;
- a surface diagnostic is mislabeled semantic-heldout;
- invalid/retired rows enter generation, retention, Bridge, or eval;
- provider fallback or an external call occurs outside approved generation;
- GPU is not idle before launch or not fully released after a child exits;
- patch safety gate fails;
- canary safety gate fails;
- patch retry or C25 eligibility is not mechanically satisfied;
- any attempt is made to continue to C30, S7, or full hard_val_v2 under P3 authorization.

## Planned timeline

With up to three CPU workers in parallel:

```text
Day 1:
  P3-T2 contract/inventory
  begin P3-T3/T4/T5 after contract acceptance

Day 2-3:
  finish/freeze patch data, retention, and eval panels
  build/review P3-T6 GPU-A packet

Day 3-4:
  owner GPU-A gate
  train C15-FWRP and execute exact patch evaluation
  mechanical P3-T9

Day 4-5:
  if pass: freeze/review Bridge-32 and GPU-B packet
  run C20 canary and fixed-schedule final eval

Day 5-6:
  optional C25 only if preregistered condition holds
  ADR + 029/030 + closure review
```

Expected normal duration: approximately 4–6 days, excluding owner approval latency and provider availability.

## Change log

| Date | Change | Impact |
| --- | --- | --- |
| 2026-07-30 | Owner authorized P3-T6 CPU-only packet construction (no execution). T6 worker (Grok 4.5 medium, Herdr New Tab) built and froze the patch training/eval packet: exact 288-row composition (144 FWR + 144 retention, hash-pinned, `6aeb5299...`), one LoRA epoch LR 5e-6, deterministic order; same-policy reuse audit `73eefdee...` — corrected-probe C15 arm **REUSE** (exact policy identity `fea82a0b...` match on all D-P3-5 fields), hard_val_v1_prime/surface-12/absdel-16 C15 **REFRESH** (1632 episodes); C15-FWRP 1888; frozen new-episode ceiling **3520** (3776 only if probe reuse later fails); eval/gradient disjointness PASS (all intersections 0); GPU-A packet `phase6/cuda-packets/PLAN030-P3-GPUA-FWRP/` bundle `2f803d7f...` with fail-closed launch skeleton (exit 4 pre-receipt), receipt TODO slots for owner-measured tokenizer/simulator/interpreter digests. Orchestrator mechanical acceptance: additive-only diff, Ruff/format PASS, scoped mypy PASS, focused 13 passed, worker full pytest 2674 passed + 3 env-only failures (implicated file passes 44/44 in `.venv`), upstream frozen pins byte-unchanged | Additive CPU packet only; `execution_authorized=false` frozen into packet; training/eval/K8 exposure remain 0; GPU-A execution, T8, Bridge, C20/C25 remain NOT AUTHORIZED. Next: P3-T7 independent review, then owner GPU-A gate |
| 2026-07-30 | P3-T7 independent review (Grok 4.5 high, Herdr New Tab) verdict `READY_WITH_LOW_FINDINGS`: no blocker/high; reuse audit judged sound (per-field MATCH on checkpoint/policy/schedule/seeds/simulator/reward; report contract sufficient for D-P3-6 capability metrics); 0 hash mismatches on independent recompute; deterministic rebuild PASS; disjointness replay PASS. Medium F-T7-01 (preflight did not bind composition/reuse-audit/schedule digests to receipt) remediated additively by T6 worker: preflight now verifies all 14 packet data digests fail-closed (live verify `PACKET_DATA_DIGESTS_MATCH`), focused tests 13→16 passed, Ruff/mypy PASS. Lows F-T7-02..05 (arm-keyed episode seeds; probe seed re-derivation; symbolic LoRA rank/alpha/batch; known T6 open items) recorded as acceptable owner-gate items. Review report `phase6/artifacts/plan030_p3_t7_review/` self-hash `3fe5755d...`. GPU-A gate gaps: G-01 clean implementation commit required (uncommitted T6/T7 additive work + board); G-02 owner-measured tokenizer/simulator/interpreter digests on receipt; G-03 owner exact receipt binding packet `2f803d7f...`, freeze contract `89191535...`, reuse audit `e79680be...`, composition `6aeb5299...`, ceiling 3520 | Review only + additive remediation; `execution_authorized=false` unchanged; training/eval/K8 exposure 0. STOP FOR OWNER: commit confirmation, then GPU-A receipt decision |
| 2026-07-30 | Owner confirmed commit of the T6/T7 additive batch (commit `a7154aa`, 30 files, clean tree, no push) and **approved GPU-A (P3-T8) execution** under the frozen packet: ceiling **3520** episodes, ≤5.5h total, ≤2× RTX 4090, provider 0. Owner selected **CPU-side driver wiring first** (P2-style): the T8 SFT train + K8 eval driver will be built and independently reviewed on CPU before any remote work; owner will then measure receipt digests (G-02) and issue the exact receipt (G-03); only then a CUDA server worker may start remote compute | Authorization advance: GPU-A execution approved in principle; remote compute still gated on driver review + exact owner receipt; training/eval/K8 exposure remains 0 until receipt; Bridge/C20/C25/hard_val_v2 remain NOT AUTHORIZED |
| 2026-07-31 | Completed owner-selected CPU-side P3-T8 driver wiring and independent remediation review. Added exact 288-row owner-gated LoRA train driver, frozen-schedule eval driver, dedicated T8 live K8 factory reusing S1/P2 runtime primitives (not S1 membership/schedules), and receipt-gated pipeline. Live identities bound: policy `fea82a0b...`, tokenizer/chat template `bfeb2cd7...`/`72b15a81...`, C15 adapter/tree `b8de4fa4...`/`2cae82a5...`, post-train C15-FWRP tree, simulator, Reward-v3 `5482babb...`, interpreter, provider 0. Review R1-R6 remediations: HF Trainer wall-clock callback; live chat-template fail-closed; honest execution flags/naming; dedicated live factory emits all T9 fields and forbids C15 probe rerun. Verification: 31 focused, `tests/phase6` 1209 passed, Ruff/format/mypy PASS, frozen 14 digests unchanged; evidence receipt `703d985c...`; packet bundle `6f6ff27d...`. Independent high re-review verdict `READY_WITH_LOW_FINDINGS`, no blocker/high/medium; low F-T8R-01 deterministic schedule-SHA→int seed conversion not receipt-pinned, low F-T8R-02 model/tokenizer load can only be bracket-checked; review self-hash `ebd4b5eb...` | CPU-only; no CUDA/model load/SFT/K8/eval/provider. STOP for owner-confirmed clean commit, then owner boots remote host, measures receipt digests, and issues exact receipt; full hard_val_v2/Bridge/C20/C25 remain unauthorized |
| 2026-07-31 | Remote read-only preflight on exact commit `2dfff0e`: 2× RTX4090 idle; C15 served tree/tokenizer/chat template and simulator trees match pins (`2cae82a5...`/`bfeb2cd7...`/`72b15a81...`/`d44bf03...`/`cc12e71...`). LLaMAFactory absent from all venvs but not required. ART venv has PEFT train stack but no vLLM; sibling vLLM runtime imports all 19 T8 eval modules and CPU dry-run 3520 passes. Preflight exposed that the hand-written HF trainer used `labels=input_ids` (all-token loss) and that runtime host asset remeasurement was incomplete. Owner explicitly chose **existing ART native `train_sft`**, no LLaMAFactory, no hand-written HF Trainer, no ART/vLLM environment mutation; owner later pinned exact batch size **2** | Supersedes only the unexecuted T8 training backend implementation; frozen 288 membership/schedules/eval contract unchanged; exposure 0 |
| 2026-07-31 | ART-native/split-runtime packet finalized: exact one `train_sft` call over ordered 288 trajectories; assistant-only masking bound to ART `response_only_labels`; LR 5e-6 constant/no warmup; batch 2 / no accumulation / 144 optimizer steps; LoRA r128/a64/dropout0.05/bias none/seven targets/load_in_4bit=false; corrected C15 tokenizer/chat template host-measured before train/eval. Train uses ART venv, eval uses vLLM runtime; receipt binds dual venv fingerprints and pre-existing dirty ART source via full critical hashes; shell enforces ≤1.5h train / ≤4h eval / ≤5.5h total. Reviews: `ART_NATIVE_REMEDIATION_READY`, `BATCH2_PIN_READY`, no findings. Focused 76 passed; phase6 1235 passed before final batch-only pin; Ruff/mypy PASS; frozen 14 digests unchanged; packet `ea937432...`; CPU receipt `0b7e8bfd...` | CPU implementation only; no remote model/CUDA/SFT/K8. STOP for clean commit, remote re-sync, exact measured receipt and launch acknowledgment. No environment mutation; Bridge/C20/C25/full hard_val_v2 remain unauthorized |
| 2026-07-31 | 首次 GPU-A 实执行：ART-native SFT 完成，`C15-FWRP` tree `bdd777fe390fbf9af37f34b2603d52c05773e0d5d40eb16e84565bf20cb42b40`，288 rows / 1 epoch / LR 5e-6 / batch 2 / 144 optimizer steps / `train_sft_calls=1` / `shuffle=false`，训练墙钟 0.075h（上限 1.5h）。修复 9 个 fail-closed 停止点：tokenizer canonical newline、remote 裸 `python3`、gitignored retention source pin+传输+gate、ART TypedDict 配置、`use_exact_model_name` 离线加载、`ninja` PATH、`engine_args.max_lora_rank=128`、`ulimit -n 65535`、`VLLM_WORKER_MULTIPROC_METHOD=spawn`（后四项已固化进 `launch_gpua_fwrp.sh`）。owner 授权 fast path（rsync + `--skip-git`），执行代码改由逐文件 provenance manifest 绑定（训练时 247/247 逐字节等于 `cae1fec`）。eval 重构：原串行单卡投影 ~11h（上限 4h）且 FWRP/C15 分走 LoRA/merged 不对称 → 两 arm 统一 merged bf16 + panel 内并发 + 双卡分 arm；smoke 96+96 实测 ~5.8min，全量 3520 投影 ~1.8h。证据 `phase6/artifacts/plan030_p3_gpua_runtime_environment_findings/` | 训练 exposure 已发生（owner 授权）；provider 0；无 package install / ART·vLLM source / 环境 mutation；冻结数据与 14 digests 未变；批处理采样、per-request seed、merged serving 三项语义变更已在 029 §13.12 与证据目录显式记录；Bridge/C20/C25/full hard_val_v2 仍未授权 |
| 2026-07-31 | P3-T8R 同条件 C15 probe 补跑（P3-T9 gate 的测量输入，非 gate 判定）：C15 probe 在与 FWRP 完全一致的 serving/采样条件下补跑 256 episodes（累计 3776，正是 `reuse_audit.json` 预写的 `max_ceiling_if_probe_reuse_failed`；补跑必要性来自我们自己改动两个 `RUNTIME_SOURCES` 文件导致 reuse 前提失效）。FWR（24 任务 × K8 = 192）：C15 同条件 14/192、in-band 3、anchors 62/64；C15-FWRP 26/192、in-band 7、anchors 56/64；P2 跳条件旧基线 20/192、in-band 5 已 supersede 并被证明**低估**效应。引擎参数逐项一致（max_model_len 4096 / gpu_mem 0.45+0.30 / enforce_eager / enable_lora=false / episode_concurrency 8 / 同 simulator 与 Reward-v3 绑定）。读数：in-band 3 → 7 过 P2 阈值 6，FWR 近乎翻倍。**正式判定未产出**——D-P3-6 的四种判定只能由 P3-T9 机械 gate 给出，本行仅提供其输入 | 代价与局限并记：escalate anchors −6 episodes（96.9% → 87.5%）；FWR 绝对水平仍 13.5%，能力洞被改善而非填平；14 vs 26 与 62 vs 56 的效应量均在 z≈2.0 边缘，K8 同任务内相关使有效样本小于 192，应作方向性结论；provider 0；无 package install / ART·vLLM source mutation；冻结数据与 14 digests 未变；Bridge/C20/C25/full hard_val_v2 仍未授权 |
| 2026-07-31 | P3-T9 机械 patch gate 产出正式判定 **`PATCH_GATE_FAIL_PHASE6_NOT_PROVEN`**（D-P3-6 逐条 6 失败 / 4 通过）。capability：in-band 7<8、聚合 26/192<48/192、`contract_not_filed` 家族 0<2（cooldown 5、no_active_loan 2 达标；该家族 8 任务仅 1 次 strict success、0 in-band）；safety：held-out escalate 回退 5.59pp>2.0、overall HV 0.0213>0.01；通过：finish 回退、HV 增量 −0.57pp、format 97.37%→98.15% 不降、无家族级 escalate 塔崩。matched-condition probe 的 slot 配对 task-resampled bootstrap（2000 次、seed 20260730）：+2.34pp，95% CI [−2.73, +7.81]，**含 0**；saturation count 0。此前非正式读数误用 P2 的 `threshold_minimum_fwr_tasks = 6` 冒充 D-P3-6 的 8，已纠正并在 029 §13.14 记录 | Bridge-32 拒绝准入；T9R 不具备资格（D-P3-7 要求 safety 全绿 + 三家族均实质改善 + 仅 supply 差 1）；判定本身不授权任何下游执行；下一步方向应为数据侧（contract_not_filed 家族覆盖、held-out escalate 回退），而非追加 epoch；C20/C25/GRPO/full hard_val_v2 仍未授权 |
| 2026-07-29 | Created Stage P3 board from clean P2-closure baseline `370bd0b3`; recorded bounded 144+144 FWR patch, semantic-family/training-stratum correction, same-policy baseline refresh, surface-12 and absent-delegation-16 eval hierarchy, Bridge-32, C20/C25 limits, and formal Phase 6 exit gate | Planning/governance only; no generation, provider call, CUDA, model load, training, K8, Bridge, C20/C25, eval execution, commit, or push |
| 2026-07-29 | Owner selected the exact D-P3-10 54-task formal panel and deferred the full 72-row `hard_val_v2`; authorized exact P3-T2 CPU-only work; corrected worker runtime to Herdr interactive New Tab with Grok 4.5 medium, reviewer optionally high | P3-T2 decision/inventory/proof work only; P3-T3+, generation, provider, CUDA, model load, training, K8, eval, commit, and push remain unauthorized |
| 2026-07-29 | Accepted P3-T2 machine contract after orchestrator review and focused correction: frozen D-P3-1..11 decisions, 3-family/6-stratum ontology, exact old-SFT/Range-80/probe/eval inventory, seven governed roles, same-policy and collision contracts, verbatim governance red lines, and conditional post-T9 capability-probe-to-Bridge role transition | Additive CPU contract only; freeze/receipt SHA-256 `a6e2c697...` / `b9a0529e...`; deterministic build/verify, scoped Ruff/mypy, 16 focused tests, full pytest `2511 passed, 7 warnings`; rows generated 0 and P3-T3+ remains unauthorized |
| 2026-07-29 | Owner authorized P3-T3/T4/T5 CPU implementation and exact freezes; selected `deepseek-v4-flash` via the repository `.env` seam for T3/T5 generation | Three non-overlapping CPU lanes may start; T4 may complete locally, while T3/T5 live provider calls wait for an exact owner-confirmed attempt ceiling; CUDA, model load, SFT, K8, rollout, GRPO, C20/C25, eval execution, commit, and push remain unauthorized |
| 2026-07-29 | Owner fixed the T3/T5 live provider ceiling at three attempts per target: T3 432 plus T5 84, total maximum 516; no dynamic requests, fallback, or model substitution | T3/T5 exact generation may execute through `deepseek-v4-flash`; every accepted row/task remains subject to the P3-T2 ontology, collision, validator, provenance, and deterministic freeze gates |
| 2026-07-29 | Grok reached its weekly usage limit; owner switched all subsequent Herdr workers to interactive Droid CLI New Tabs using temporary process-local settings, `glm-5.2`, worker `medium` and reviewer `high` effort | No scientific or execution authority changed. Droid CLI 0.182.0 runtime probe confirmed `glm-5.2`; because the current model catalog exposes `Off`, `High`, and `Max` only, the worker `medium` request resolves to `High`. No repository settings or credentials were changed |
| 2026-07-29 | Owner switched all subsequent Herdr workers to interactive Pi CLI 0.81.1 New Tabs using exact model `anthropic/claude-opus-5-thinking`; workers use `medium` thinking and reviewers use `high` | No scientific or execution authority changed. Pi's model catalog confirmed the exact `anthropic/claude-opus-5-thinking` identity and native medium/high thinking levels |
| 2026-07-30 | Accepted P3-T3 after exact receipt-gated `deepseek-v4-flash` generation: 144/144 supervised FWR trajectories accepted in 145 attempts, exact 48/48/48 parent families and 24 per each of six strata, with complete golden-chain teacher trajectories, Reward-v3, disclosure, Task Factory, no-write, invariant, redaction, and deterministic persisted-run validation | Request freeze `1d20dace...`, generation manifest `8231b83f...`, tasks tree `efd45af2...` (144 files), accepted trajectories `57fd1609...`; no CUDA, model load, training, K8, eval, commit, or push |
| 2026-07-30 | Accepted P3-T4 exact retention freeze after deterministic selection and distribution proof | Exact 96 Finish + 48 Escalate; freeze `52ce279b...`, membership `0f0d8624...`; no FWR/template retention, no forbidden eval/probe reuse, and all upstream source bytes remained immutable |
| 2026-07-30 | P3-T5 initial authorized live pass produced 26 accepted and two fail-closed first-attempt `AssertionError` rejects because absent-delegation provider openings were generated against separately sampled base facts. The original rejects, attempts, receipts, and cache bytes were retained. A bounded additive correction generated openings from the exact structural hidden truth, enforced per-target/global ceilings including internal retries, rotated only the generator-module receipt binding, and added superseding recovery records without rewriting history | Recovery used one additional provider call for each rejected target: final 28 accepted / 0 rejected / 30 total attempts, below ceiling 84. Rotated receipt `adeb03fe...`; original receipt `8c36bc86...` preserved; no fallback, model substitution, dynamic request, credential persistence, or offline accepted-task fallback |
| 2026-07-30 | Accepted P3-T5 final 12+16 eval freeze after current T3/T4 exact-pin and collision gates | 12 within-family surface diagnostics + 16 permanent absent-delegation semantic-held-out tasks; collision=0, ambiguity=0; internal final freeze `270ad571...`, freeze file `58b52eee...`, manifest `092be479...`, tasks tree `4568f59a...` (28 files), finalization report `0e98320c...`; K8 and eval execution false |
| 2026-07-30 | Owner runtime decision: all subsequent workers and reviewers use Herdr interactive New Tab with Pi CLI 0.83.0 and exact model `anthropic/claude-opus-5-thinking`, workers `medium` thinking and reviewers `high` thinking. This supersedes the prior Grok 4.5, Droid CLI `glm-5.2`, and older Pi CLI 0.81.1 runtime choices, whose historical rows remain unchanged | Runtime/tooling only. No scientific, measurement, membership, or execution authority changed; T2–T5 acceptance facts are unchanged and P3-T6, CUDA, model load, SFT, K8, Bridge, GRPO, C20/C25, eval execution, commit, and push remain unauthorized |
| 2026-07-30 | Additive 029/030 documentation maintenance for accepted P3-T2..T5: recorded 144 FWR patch + 144 retention frozen future supervised membership with training exposure 0, 12 surface diagnostics + 16 absent-delegation eval-only tasks with eval exposure 0, exact freezes/hashes, the owner-decided exact 54-task formal panel, and the explicit `DEFERRED_NOT_AUTHORIZED_UNDER_P3` status of the full 72-row `hard_val_v2` | Documentation only; no frozen manifest, hash, count, or historical row was rewritten; no T6/GPU/provider/SFT/K8/eval/Bridge/C20/C25 authorization is implied |
| 2026-07-30 | Completed P3-T3/T4/T5 integration validation and stopped before P3-T6 | P3 focused `95 passed`; full pytest `2590 passed, 7 warnings`; Ruff and scoped mypy PASS; T3 persisted validation and T5 CPU/final persisted validation PASS; final T5 secret scan 176 files PASS; P3-T6, CUDA, model load, SFT, K8, Bridge, GRPO, C20/C25, eval execution, commit, and push remain not started |
| 2026-07-30 | Commit review reopened original P3-T5 formal-use readiness: historical 12+16 freeze remains immutable, but is **not scientifically admissible for formal use** — all 16 absent-delegation openings keep principal/delegation only in metadata invisible to the runtime Agent; final T5 has 5 normalized-opening collisions with T3 gradient tasks and one internal duplicate. Original T3/T5 bytes and hashes are unchanged | Scientific readiness only; does not rewrite historical acceptance rows or frozen bytes; formal exact-54 and P3-T6 remain blocked/unauthorized |
| 2026-07-30 | Owner chose **minimal correction only** (not full T5 redo): exact 18 `opening_message` targets = all 16 absdel + `surf_010`/`surf_011`; 10/28 tasks untouched; all non-opening payloads, task IDs, and semantics remain frozen | Scope decision only; no live provider call yet under this corrective receipt |
| 2026-07-30 | Owner switched current worker/reviewer configuration away from Pi/Claude to **Herdr interactive New Tab + Grok CLI 0.2.114 + Grok 4.5**; workers `medium`, reviewers `high`. Prior Pi CLI 0.83.0 / `anthropic/claude-opus-5-thinking` and earlier runtime decisions remain historical change-log facts | Runtime/tooling only; board top current runtime field updated; no scientific, membership, or execution authority changed by the switch alone |
| 2026-07-30 | CPU corrective packet ready and independently reviewed for P3-T5C: exact prompt route, model pin/observed-model check, owner gate, immutable lifetime resume; request freeze `355338ba6d103e17734050bab35ae63ce24fb44817a35bb1bc4985f9fa5e542b`; prompt template `30431446c4d64a28b4a6f0d32fd6edf2ce0719d926f4f6711b5a052a7fd17867`; prompt ledger `f171931dd23d05b5c4c0ccfac5fc6c2743c0be46963a2591c29262471065ed15`; module `8a012a3096f421de9f2700c8c5f7c75b037dedd46f0d888b76efedbdc183e044`; 68 focused tests; Ruff/format/scoped mypy/audit/build/verify/render pass | CPU packet only; live provider execution still required owner exact receipt |
| 2026-07-30 | Owner authorized exact live corrective under receipt SHA `bf58dbdb43b4d097abf89ed3e2722b1032459bf845cf60c5237b53f1f7430e65`: `deepseek-v4-flash`, 18 targets, max 3 each / lifetime 54, no fallback/substitution/dynamic/cache | Live generation authorized under this receipt only; residual one-target extra-attempt for `p3t5_absdel_009` was not authorized by this receipt |
| 2026-07-30 | Live P3-T5C result: observed model `deepseek-v4-flash` only; **22 calls**; 17/18 targets successful in immutable attempt journal; `p3t5_absdel_009` exhausted 3/3 because outputs were 95/96/95 chars against ≤80. Same-receipt resume used 0 new calls. Full `candidate_openings.json` and corrected freeze were **not written** because the panel is incomplete. Live stdout SHA `729aba29425e293205be75fd731ff726e6fc9669db22baf6661002ec07960d5c`; resume stdout SHA `c009c0e0ec185c9367c715808d5d4d9f4b8afd44bc3904ae921530adebd0bf97` | **BLOCKED at 17/18** (historical live state). Provider generation exposure +22; training exposure remains 0; eval/K8 exposure remains 0. The 17 success records are staging journal outputs only, not accepted/frozen eval membership at this step. No CUDA/model load/training/K8/eval. Formal exact-54 not ready at this step. STOP BEFORE P3-T6 |
| 2026-07-30 | Owner dual-ID style finalization decision and accepted additive corrected freeze: current design requires both IDs for dual-ID absent tasks (principal ID = runtime authorization input; actor ID = frozen `reveal_in_opening`). Generic 80-char cap retained by default; semantic class `absent-delegation AND principal_id_required AND actor_id_required_in_opening` uses cap 100; no task-ID special case; exact 5 targets `absdel_001`/`_007`/`_009`/`_013`/`_015`. Deterministic earliest amended-valid selection gives 18/18 (`absdel_009` attempt-01, 95 chars, `deepseek-v4-flash`). Additive tree `phase6/data/plan030_p3_t5_corrective_v1/finalized_dual_id_100_v1/` = 28 tasks (18 opening-only replacements + 10 byte-identical untouched) with accepted freeze, manifests/proofs, and 12×8 + 16×8 schedules. Style identity `e42dd3658bb9274a0c61521b2622984135b07d4ec9c2af48144d54aae1803897`; final freeze `454088cad82dd037ba8df303435895b97099e421ee40f436a3c1cc9e6c34847d`; accepted freeze file `61b59f4f6bb6e40a5808bb12a979dc0e2b0cd8e73395b900d11b6e4febe48912`; K8 schedule freeze `1179f2652b88273ca53ac7f5353a0bc38895c5c63efcf0a8d066fd47b9548087`; CPU finalize receipt `9f4aeb38f99bf74a34eb692c4a3d5f631eb6820b98492fbb942b9ffd87a2aba3`. Independent Grok 4.5/high review verdict `DUAL_ID_100_FINALIZED_READY` (no blocker/high). 74 focused tests; Ruff/format/scoped mypy/final verify pass | Historical live journal and 22 calls unchanged; **provider new 0 / lifetime 22**. Effective 28 normalized unique; T3-144 disjoint; formal absent-16 and formal exact-54 membership mechanically READY; Surface-12 diagnostic only. Original T3/T5 immutable and remain formal-use superseded. Training/eval/K8 exposure 0; `execution_authorized=false`. P3-T6, K8, eval, training remain NOT AUTHORIZED / NOT EXECUTED. Full 72-row hard_val_v2 remains deferred. STOP BEFORE P3-T6 |
