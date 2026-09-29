# Tickets: Phase 6 S4-R target-aligned recovery

> Date: 2026-07-19
> Authority: spec Amendment A5
> Prior: S4/T8 `executed, rejected`; immutable ledger
> `phase6/artifacts/s4_cuda_evidence/s4_t8_adjudication_ledger.md`
> Scope: prospective recovery only; do not rejudge T1–T8 or alter frozen evidence

> SR1/SR2 remediation status (2026-07-19, Dev agent `dev-s4r-sr1-sr2`):
> **S4-R1 done, accepted-with-actions.** SR1 remains accepted-with-actions;
> SR2 is **ACCEPTED_WITH_ACTION** after the owner prospectively approved the
> final capacity contract, target/source ranges, and minimal concentration
> gates. Compact evidence: `phase6/artifacts/s4r1_dev_evidence/`.
>
> SR3 Dev generation status (2026-07-20, post-generation review):
> **SR3 Dev generation ACCEPTED** (structural-first hard-train-v2, n=300,
> seed 20260719; Flash=300/Pro=0 within ceilings; reserved exclusion 892;
> concentration single/top7 pass). Pool + candidates live under
> `phase6/data/hard_train_v2/` (immutable under Commit A
> `8f020b4dfff40cbd279faeff95a345cd40c76fce`).
>
> SR3 closure status (2026-07-20):
> **SR3 complete, `ACCEPT_WITH_DEVIATION`, not a clean PASS.** K16 recheck
> GPU shards each wrote exactly 144 raw details, then exited 1 during sidecar
> aggregation because frozen shard manifests lacked
> `expected_terminal_action`. Offline repair was proven to change only that
> field, sourced exactly from frozen candidate/staging data. The effective K16
> overlay is frozen at direct_rl=102, curriculum=92, canary=106, rejected=0,
> s1_recheck=0. CUDA power is OFF, no lease is active, and K8 plus
> `hard_train_v2` remain immutable. SR4 Dev-only sampler-v3 implementation and
> deterministic replay evidence are complete but **blocked, not accepted**:
> all 18 `account_balance_query × Finish` rows are canary, leaving no non-canary
> route. F2 pair-unit exclusions, source/marginal/concentration gates, and
> AP/AF now pass. This is an SR3 data/routing inconsistency outside the current
> SR5 FinishWithRefusal/Escalate scope, requiring SR3 remediation or an
> owner-approved scope amendment before SR4 acceptance/SR6. No final holdout
> exists. Closure evidence:
> `phase6/artifacts/s4r2_sr3_dev_evidence/sr3_k16_closure_adjudication.{json,md}`.
>
> Prospective SR2 amendment status (2026-07-21, baseline `64321d4`):
> **Owner-approved prospective SR2 amendment (canary-only ABF) applied.** It
> makes `account_balance_query × Finish` exactly 0% among gradient-eligible
> non-canary training groups and retains the cell as canary-monitor-only; the
> 18 ABF canary rows (18 families, K=8, 144 rollouts) stay non-gradient and
> excluded from backend.train, drop-gate, AP/AF, source-share and
> concentration denominators. SR8/final-eval ABF × Finish representation
> remains 2%–10% unchanged in `TARGET_CELLS`. The ABF non-canary training
> blocker is removed; SR4 still requires separately accepted SR5 curriculum
> activation before SR6. The rejected `S4-R2-SR3-ABF-DELTA1` narrow-reopen
> draft (60 candidates / Flash provider budget) is superseded and not
> followed. At owner authorization on HEAD `721c9e4`, its four untracked draft
> roots and four ignored compiled remnants were deleted as `OWNER_AUTHORIZED_DELETED`.
> The record at
> `phase6/artifacts/s4r2_sr4_amendment_evidence/rejected_abf_delta1_cleanup_record.json`
> contains deletion-time operator observations of paths/SHA-256/bytes and
> non-execution facts; because the draft was untracked and the caches ignored,
> those observations were not independently verified or anchored by a
> pre-delete Git commit or immutable snapshot. The draft was review-rejected,
> never accepted or executed, and remains governance-auditable only through
> that limited attestation plus committed rejection/supersession text.
> The immutable `hard_train_v2`, SR3 K8/K16 evidence, SR3 closure, and
> committed historical SR4 evidence are inputs, not rewrite targets.
> CUDA power OFF, no lease; no provider calls, CUDA, probe, training, SR5,
> sampler-mechanics change, or final holdout. Prospective amendment evidence:
> `phase6/artifacts/s4r2_sr4_amendment_evidence/`; retention gate:
> `canary_retention_gate_report.json`.
>
> **A7 homogeneous-K8 status (owner approved; documentation only):** Owner
> approved the prospective SR5/SR7 route in spec Amendment A7. It supersedes
> only future SR5/SR7 K16/Target-K32 routing as stated there; SR3/SR4 history
> remains immutable. This approval authorizes authoritative documentation
> updates only—not provider calls, CUDA, probes, generation, training, SFT,
> final-holdout access, commit or push.

## Objective

Preserve Tier 1's verified learnability improvement while correcting the S4
exposure mismatch:

- gradient-eligible selection was 84.2% loan and 92.3% Finish;
- T7 hard contributed 60/349 gradient groups;
- seven `stage_d_p3_main_main_DC-*` concept/template prefixes contributed
  206/349 groups;
- curriculum contributed 0/400 selected groups;
- hard-val primary efficacy failed while safety and old-val passed.

The recovery changes the pool and sampler before funding another long run. It
does not rerun the unchanged B2 sampler, add rolling rescreen, or use a short
run as an efficacy gate.

## Frozen simplifications

1. No historical Arm A GPU rerun. S4 B2 is observational reference only.
2. No rolling-rescreen implementation in this recovery. Reopen only after
   candidate telemetry observes sustained saturation or target-quota erosion.
3. Reward audit is limited to FinishWithRefusal/Escalate terminal-action
   ordering and blocks only SR5.
4. Sampler hard constraints use only:
   `task_type × expected_terminal_action`, source, and
   formal-family/concept concentration. Other dimensions are reported only.
5. The short run has mechanical and safety gates only. Efficacy begins at the
   50-step candidate checkpoint plus paired evaluation.

## DAG

```text
S4 immutable evidence
        │
        ▼
SR1 exposure audit ───────► SR2 capability + final-eval contract
        │                              │
        ▼                              │
SR3 hard-train-v2 data + probe         │
        │                              │
        ▼                              │
SR4 sampler-v3 + exposure preflight    │
        │                              │
        ├────► SR5 terminal recovery ──┤  conditional
        │                              │
        ▼                              │
SR6 single-arm 10-step mechanical run  │
        │                              │
        ▼                              │
SR7 50-step candidate + dev eval       │
        │                              │
        ▼                              ▼
SR8 one-shot untouched final eval
```

SR5 may complete before SR6 when its target bucket is required by the frozen
SR4 sampler. If no bucket triggers curriculum/K/booster, SR5 closes as
`NOT_TRIGGERED`.

---

## SR1. Post-S4 exposure and concentration audit

**Environment:** Dev only.
**Blocked by:** None.
**Purpose:** Convert the accepted S4 evidence into a joined, reproducible
training-exposure table without inferring formal family from task-id prefixes.

**Build:**

- join the analytical 400-row selection audit to task manifests, sidecars and
  route metadata;
- emit task type, expected terminal action, source, formal `family_id`,
  concept/template prefix, learnability bucket and probe evidence;
- report top-1/top-k shares, concentration index, effective family/concept
  count, repeated exposure and per-slice training residual;
- distinguish verified facts from causal hypotheses.

**Acceptance:**

- [ ] exactly 400 selected rows and 349 gradient-eligible non-canary groups
- [ ] reproduce loan `294/349`, T7 hard `60/349`, Finish/Escalate/FWR margins,
      and seven-prefix `206/349`
- [ ] route core count `858`, seven-prefix core `437/858`, hard_v1 core
      `207/858`
- [ ] formal family statistics use manifest `family_id`; unmatched rows are
      explicit, never silently grouped by prefix
- [ ] report and generation command are deterministic and secret-free

---

## SR2. Target capability and final-evaluation contract

**Environment:** Dev only; timeboxed design unit.
**Blocked by:** SR1.
**Purpose:** Freeze the minimum target structure and statistical instrument
before generating the new pool.

**Build:**

- define acceptable ranges for `task_type × expected_terminal_action`;
- freeze source-share and concentration principles, without adding quotas on
  every reported dimension;
- freeze the T6-compatible generator protocol for a future untouched final
  holdout and the train/dev/final family-disjoint assertions;
- perform task/family-level power analysis using SFT variance and conservative
  within-family correlation assumptions;
- specify how task count and K will achieve the final MDE requirement;
- freeze candidate-selection rules on the current hard development panel.

**Acceptance:**

- [ ] loan may remain the largest task-type bucket but has an explicit maximum
- [ ] Finish, Escalate and FinishWithRefusal each have explicit target ranges
- [ ] final design has `alpha=0.05`, power `>=80%`, absolute lift
      `MDE <= 1.5pp`, with reproducible calculation or simulation
- [ ] protocol states whether additional independent families, K=16, or both
      are required; increasing K alone is not assumed to create independent
      family samples
- [ ] current 180-task hard-val is labeled development-only
- [ ] final task contents are not evaluated before the SR7 candidate hash and
      selection rule are frozen
- [ ] if an SFT booster is triggered, three comparisons are preregistered:
      final-vs-post-booster, final-vs-original-SFT, and
      post-booster-vs-original-SFT

---

## SR3. Hard-train-v2 generation and stratified probe

**Environment:** Dev generation; CUDA only for frozen probe execution.
**Authorized by:** the owner-approved SR2 contract; not started by S4-R1.
**Purpose:** Produce family-diverse hard-but-learnable tasks for underexposed
target cells without replacing difficult loan tasks with easy tasks.

**Build:**

- generate new instances across the four existing task types and target
  terminal actions;
- prefer more independent families/concepts with fewer repeated instances;
- run golden-chain, policy-version and family-disjoint invariants;
- probe each target cell independently at K=8;
- route `2–6/8` to direct RL, apply the A1-3 K=16 recheck to `1/8`,
  route `0/8` to SR5, and route `7–8/8` to canary;
- retain difficult learnable loan tasks under the SR2 maximum rather than
  deleting the loan bucket.

**Acceptance:**

- [x] every target cell has explicit pool membership (12/12 cells filled);
      completed effective routes are direct_rl=102, curriculum=92, canary=106,
      rejected=0, s1_recheck=0 in the frozen K16 overlay
- [x] no target cell is silently filled with easy tasks; learnability routing
      is complete in the frozen effective overlay, with K16 resolving 12 tasks
      to direct RL and 6 to curriculum
- [x] no training family overlaps current hard-dev or Stream1 val/eval_holdout
      (reserved_family_count=892, overlap=0; final holdout never generated)
- [x] every direct-RL task has non-zero probe variance under the frozen
      criterion (effective K16 overlay frozen; SR3 accepted with the recorded
      post-rollout sidecar-aggregation deviation)
- [x] source/formal-family/concept-template cardinalities meet SR2 hard gates
      on the generation pool (single≤0.12, top7≤0.40; 112 prefixes)
- [x] output includes candidate + empty pre-probe rejected/canary/direct-RL/
      curriculum interfaces (`phase6/data/hard_train_v2/`)

---

## SR4. Sampler-v3 and pre-run exposure gate

**Environment:** Dev only.
**Blocked by:** SR1, SR2, SR3 direct-RL and route manifests.
**Purpose:** Ensure gradient direction and diversity are correct before CUDA
training starts.

**Build:**

- implement stratified selection by
  `task_type × expected_terminal_action`;
- enforce frozen source shares and formal-family/concept concentration caps;
- preserve contrast-pair atomicity and non-gradient canary semantics;
- fail closed when a required target/curriculum cell is empty;
- add audit fields for source, task type, terminal action, formal family and
  concept/template;
- run deterministic 10-step and 50-step offline selection replays.

**Acceptance:**

- [ ] offline replays meet all SR2 target-cell ranges
- [ ] hard-train-v2 and other source shares meet the frozen contract
- [ ] formal-family and concept/template concentration are below frozen caps
- [ ] claimed curriculum share is non-zero; core cannot replace it silently
- [ ] expected non-canary AP/AF and total group budget remain within frozen
      operational limits
- [ ] no hard quota is added for synthesis/persona/reveal dimensions
- [ ] pre-run exposure report and manifest hashes are packet-ready

**SR4 Dev progress (2026-07-20 / amended 2026-07-21):** Implemented and
replayed against the authoritative K=16 effective overlay. The 10/50-step
reports preserve source shares, canary exclusion, F2 pair atomicity,
concentration caps, and AP/AF limits. The owner-approved prospective SR2
amendment (2026-07-21, canary-only ABF) removes the ABF non-canary training
blocker: `account_balance_query × Finish` is exactly 0% among
gradient-eligible non-canary training groups and retained as
canary-monitor-only; the 18 ABF canary rows stay non-gradient and excluded
from backend.train, drop-gate, AP/AF, source-share and concentration
denominators. SR8/final-eval ABF × Finish representation remains 2%–10%
unchanged. All SR4 design gates now pass under the amendment; SR4 still
requires separately accepted SR5 curriculum activation before SR6, and SR6
remains blocked until then. Existing curriculum rows are selected/audited but
remain non-gradient until separately accepted SR5.
Historical evidence: `phase6/artifacts/s4r2_sr4_dev_evidence/` (immutable,
unchanged). Prospective amendment evidence:
`phase6/artifacts/s4r2_sr4_amendment_evidence/`.

---

## SR5. Conditional terminal-action recovery

**Environment:** Dev generation plus conditional CUDA probe/SFT.
**Blocked by:** SR3 target-cell routes.
**Purpose:** Move FinishWithRefusal or a specifically diagnosed Escalate cell
out of an all-fail dead zone.

### SR5A. Narrow reward-ordering check

SR5A evidence is immutable and bound to the exact target cell **and** to an
explicit reward version/config/hash contract; historical v1 and future v3
artifacts are separate, never interchangeable. Current narrow status is:

- four `FinishWithRefusal` cells failed historical v1 SR5A and also tie under a
  read-only recomputation using the existing v2 inputs; the latter is diagnostic
  only and is **not** a newly persisted v2 evidence artifact;
- the immutable generation-time `sr5a_report` for
  `loan_repayment_query × Escalate` remains
  `EXECUTED_PASS_PENDING_INDEPENDENT_ACCEPTANCE` with `owner_accepted: false` and
  must not be mutated or described as accepted. After generation, independent
  Wave-1 Standards and Scientific-Governance reviews returned `ACCEPT`; the
  owner then separately accepted only this cell's historical v1 exact-cell
  ordering result. This ticket and the authoritative amendment record that later
  scoped decision. It satisfies only the narrow reward-ordering prerequisite for
  **consideration** of a separately authorized frozen K8 probe—not automatic
  probe qualification, v3 evidence, packet acceptance, admission or training
  authorization;
- `withdrawal_for_purchase × FinishWithRefusal` independently remains
  `NOT_ELIGIBLE_AS_MONOTONIC_LADDER`; a reward version change cannot remove that
  blocker.

The four `FinishWithRefusal` branches require separately authorized,
implemented and independently reviewed
`phase6_reward_v3_terminal_gated_outcome`, followed by a new, separately
persisted, v3 version/config/hash-bound exact-cell SR5A PASS before any K8,
admission, P0/P1/P2, packet execution or training. The prospective v3 contract
is `R_state`, `R_terminal`, and `R_complete = R_state * R_terminal`; it uses the
ADR's unified formula, removes `R_escalate` from the v3 training sum, and makes
strict success terminal-aware. Missing, not-run and FAIL remain fail closed.

For every forward SR5B/SR6/SR7 reference, “existing reward” means only the
packet/evaluation's explicitly accepted, version/config/hash-bound reward
contract. A compatibility-default v1 reward cannot silently authorize an
affected `FinishWithRefusal` branch; v3 requires the ADR's explicit reproducible
config binding. This does not broaden the audit or reclassify any historical
v1/v2 evidence.

- [ ] matched examples isolate terminal-action choice
- [ ] PASS artifact records the exact target cell and reward version/config/hash
- [ ] missing/not-run/FAIL prevents affected packet acceptance/execution
- [ ] affected FinishWithRefusal branch has separately persisted v3 SR5A PASS
      after separate authorization, implementation and independent review

### SR5B. Homogeneous-K8 curriculum generation and routing

The frozen 92 remediation rows are **raw candidates only**, not accepted
L1/L2/L3: 80 rows across the five current FinishWithRefusal / diagnosed-Escalate
cells are SR5 generation scope; 12 Finish rows remain recorded but outside this
scope and cannot be silently admitted. From the 80 rows, generate effective
L1→L2→L3 plus a finite harder reserve using only current supported task
types/tools/schema. Every candidate must pass golden-chain, policy,
formal-family-disjoint and existing invariant checks and receive a frozen K8
probe result. The reserve is candidate-only: it is not an effective
L1/L2/L3/Target, gradient-eligible, packet-admissible or curriculum-10%-source
coverage merely because it observed `2–6/8`. Only a later explicit hash-bound
packet decision may promote an identified reserve candidate, subject to
exact-cell accepted SR5A, frozen K8 routing, source/route-share, concentration,
lineage, preflight and fail-closed controls. No arbitrary reserve count,
pre-generated scale reserve bank or automatic promotion exists; count, IDs and
hashes belong to the generation/packet artifact.

For accepted effective tasks under the frozen K8 probe: observed `2–6/8` is
gradient-eligible; `7–8/8` is monitoring-only; `0–1/8` is non-gradient.
All gradient groups are K=8. Target K32 and target-bucket K16 are not used:
K16 is deferred, not disproven, pending a new owner decision plus accepted
production group-loss weighting/retention contract. K32 is permitted only when
the easiest L1 is `0/8`; it never trains or enters loss/source/concentration/
AP-AF/gradient accounting, and `0/32` alone may separately propose SR5C.

- [ ] each effective level/reserve task passes the stated checks and has a
      frozen K8 result; raw rows have no implicit admission
- [ ] exact-cell SR5A PASS is bound before affected packet acceptance/execution
- [ ] each target cell has one auditable K8 route; 12 Finish rows remain out

### SR5C. Conditional SFT booster

Only an **easiest effective L1** with frozen K8 `0/8` and frozen K32 `0/32`
may separately propose a replay-mixed verified SFT patch. It remains separately
owner-authorized; post-booster safety/format/old-val and dual-baseline rules
apply before any re-probe or RL start.

- [ ] trigger evidence is exact easiest-L1 frozen K32 `0/32`
- [ ] all booster trajectories pass the verifier funnel
- [ ] patch safety, format and old-val gates pass
- [ ] post-booster easiest L1 frozen K8 result is `2–6/8` before any RL start
- [ ] original-SFT and post-booster hashes are frozen for SR7/SR8 dual-baseline
      reporting

---

## SR6. Single-arm 10-step mechanical validation

**Environment:** CUDA, one fresh execution unit (separately authorized).
**Blocked by:** SR4 and any required SR5 branch.
**Purpose:** Independently verify sampler-v3 and routing under the real trainer.
It is a separate C0-based mechanical run, not an efficacy experiment and not
the first 10 steps of C0→C50.

**Run contract:**

- one sampler-v3 arm only; every training group is K=8;
- SFT start unless separately authorized SR5C was triggered and accepted;
- the packet/evaluation's explicitly accepted, version/config/hash-bound reward
  contract, LR/KL, trainer and safety configuration; compatibility-default v1
  cannot silently authorize an affected FinishWithRefusal branch;
- current hard-dev metrics may be reported as diagnostic only.

**Acceptance:**

- [ ] actual target/source/concentration and route-role exposure matches SR4/A7 tolerances
- [ ] curriculum selection is non-zero when claimed
- [ ] non-canary groups retain usable within-group variance
- [ ] reward is finite and does not operationally collapse
- [ ] AP/AF, grad guard, format, hard violation and lease gates pass
- [ ] no residual sign, hard-dev lift sign or historical-B2 comparison is an
      acceptance gate
- [ ] acceptance does not create C10/P1 or count toward the efficacy prefix

---

## SR7. Target-aligned candidate run and development evaluation

**Environment:** CUDA train, then CUDA development evaluation (each separately
authorized).
**Blocked by:** SR6 accepted.
**Purpose:** Run the first adequately dosed efficacy experiment to C50 and
freeze one candidate before final evaluation or any justified extension.

**Run:**

- immutable P0 C0→C15, P1 C15→C30 and P2 C30→C50; packet membership changes
  only after the frozen C15/C30 routing probe, never within a segment;
- C0/C15/C30 routing probes use frozen training tasks or a separately frozen
  routing panel with IDs/hashes and formal-family disjointness from hard-dev
  and the ungenerated final holdout; hard-dev is reserved for C50 candidate
  evaluation, and final holdout remains untouched;
- every training group is K=8; per packet/replay horizon, source shares remain
  `hard_train_v2` 50%, historical T2 25%, historical T7 hard 15%, accepted
  curriculum 10% under frozen tolerances; packet preflight separately reports
  and enforces immutable source and current route-role shares; either mismatch
  fails closed, and promotion never relabels source;
- old-val and safety remain hard non-regression gates; if SR5C was used,
  evaluate original SFT, post-booster and final candidate under the
  preregistered dual-baseline contract.

**Acceptance:**

- [ ] all three segments complete with operational gates passing and immutable packets
- [ ] source/route-role exposure and concentration remain within the frozen contract
- [ ] candidate-selection rule was frozen in SR2 and is applied without modification
- [ ] paired hard-dev evaluation is complete and candidate hash is frozen
- [ ] safety and old-val pass
- [ ] current hard-dev result selects a candidate but makes no untouched-final
      superiority claim

C50 is the first efficacy checkpoint and freezes evidence only: it cannot
create P3, C100 or CUDA automatically. Any C50→C100 proposal defers completely
to the scale contract: all H=50 gates, frozen SR2 candidate selection, accepted
hard-dev checkpoint, checkpoint-bound retention/eligibility artifact and
owner-recorded continuation justification are required. Rolling rescreen
remains out of scope; do not patch an active segment.

### Prospective doubling-scale protocol

The concise machine-readable contract is
`phase6/artifacts/s4r_scale_protocol_evidence/prospective_doubling_scale_contract.json`.
It remains **owner-confirmed governance only**. The prior SR2 canary-only ABF
amendment and owner-approved A7 documentation update do not authorize task
generation, provider calls, CUDA, probes, training, SFT, sampler-mechanics
changes or final-panel access. SR3 delta generation is **not started** and the
rejected `S4-R2-SR3-ABF-DELTA1` narrow-reopen draft is superseded and not
followed. It makes 50 total steps the first efficacy checkpoint, not a maximum,
and governs only optional 50→100→200→400→800→... extensions after the full
H=50 acceptance conditions and recorded continuation justification. The
contract is the sole detailed source for archived-prefix-plus-suffix
capacity replay, append-only delta handling, SR6 reuse, amendment boundaries
and final-panel exclusion.

---

## SR8. One-shot untouched final evaluation

**Environment:** Dev generation/freeze, then CUDA evaluation only.
**Blocked by:** SR7 candidate hash and selection rule frozen; SR2 power
contract satisfied.
**Purpose:** Make the final target-aligned superiority claim on a new,
family-disjoint panel.

**Build and run:**

- instantiate the frozen T6-compatible generator protocol with new IDs and
  formal families;
- assert zero family overlap with training, old-val and current hard-dev;
- verify the realized panel still satisfies the frozen MDE/power calculation;
- evaluate paired arms with the same tasks, K and runtime contract;
- run family-clustered bootstrap under the preregistered seed/count/alpha.

**Acceptance:**

- [ ] candidate was not selected using this panel
- [ ] panel meets `MDE <= 1.5pp`, `alpha=0.05`, power `>=80%`
- [ ] primary family-clustered 95% CI lower bound exceeds the frozen threshold
- [ ] safety and old-val canary pass
- [ ] FinishWithRefusal, Escalate and Finish are reported separately
- [ ] if booster was used, RL-only, booster-only and end-to-end effects are
      reported without attribution mixing
- [ ] compact evidence, hashes, lineage and resource release are complete

---

## Deprecated or deferred paths

- Unchanged uninterrupted B2 efficacy rerun: not part of this recovery.
- Historical old-sampler 10-step Arm A: replaced by S4 observational evidence.
- Original T9–T11 Escalate-only framing: superseded by SR5.
- Original T12 rolling rescreen: deferred until saturation or quota erosion is
  observed.
- Original T13 evaluation on the current hard-val: superseded by SR7 dev
  selection plus SR8 untouched final evaluation.
- Broad reward-v2 work: remains out of scope. SR5A did fail for four
  FinishWithRefusal cells; the narrow separate prospective v3 ADR now freezes
  the design repair, while broad reward work and every implementation remain
  separately gated.

## Stage exit

S4-R closes only after SR8 adjudication or an explicit fail-closed decision at
an earlier gate. No failed gate may be bypassed by changing the packet after
results are observed.
