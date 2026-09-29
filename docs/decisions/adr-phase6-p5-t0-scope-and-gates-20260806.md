# ADR: Phase 6 P5-T0 — scope exclusions, gate reset, and the Step 1 overlap finding

- **Date:** 2026-08-06
- **Status:** owner-approved (CPU-only execution); every GPU stage remains separately owner-gated
- **Decision ID:** `plan030_p5_t0_scope_and_gates`
- **Board:** `phase6/tickets/tickets-phase6-plan030-stage-p5-20260805.md`
- **Upstream plan:** `research-proposal/phase6-exit-and-good-model-strategic-plan-20260805.md` (v4)
- **Machine record:** `phase6/data/plan030_p5_contract_v1/` + `phase6/artifacts/plan030_p5_t0_contract_evidence/`

## Context

P4 closed as `PHASE6_EXIT_NOT_PROVEN_FINAL` at `f777e83`, with the corrected framing that Phase 6 showed
no net benefit because (1) the measurement surface was dominated by structurally invalid tasks and
(2) the SFT-booster path produced a safety/format see-saw — not because GRPO failed and not because a
4B policy lacks capacity.

P5 opens the full-surface well-rounded generalization line. Its board requires P5-T0 to place several
owner decisions on record before any later stage runs, because leaving them implicit is how earlier
stages acquired unfalsifiable or unreachable gates.

## Decisions

### 1. `hv2_delegate_authorization_absent` is out of the P5 exit surface

Owner decision, 2026-08-06: option (b) — declare it out of scope, recorded as future work.

Rationale: the trigger has zero training rows and zero valid evaluation history. It is a genuinely new
behaviour that can only be taught through an SFT booster, and the SFT booster is the mechanism behind
both observed safety regressions (P3 Escalate→FWR shift; P4 hard-violation `+1.70pp` with format
`−1.56pp`). Including it would materially lower overall confidence while adding no evidence about
generalization.

Consequences, binding on later tasks:

- The verdict function excludes tasks carrying this trigger from every statistic and must report the
  excluded count explicitly. Silent exclusion is forbidden.
- What is excluded is one **trigger**, not the FWR terminal. P5-T3 must still fill all four
  `FinishWithRefusal × task_type` cells to the per-cell floor using the remaining triggers.

### 2. The P4 tier-1 gate contract is retired; P5 uses the D-P5-2 acceptance

Owner has stated that the old gates were intermediate proxies, not the real objective, and may be
reset. The P4 thresholds were judged arithmetically unreachable (the hard-violation gate suffers a
floor effect against a 0.21% baseline; the format gate demanded a significant improvement to
demonstrate non-inferiority). P5 is gated only by the acceptance recorded in the P5 contract module:
aggregate superiority, twelve cell-level non-inferiority tests at a −5pp margin, the breadth clause,
the trigger-collapse veto, hard violations ≤1% absolute, and a clean judge audit.

### 3. GRPO step count is uncapped and sized by the dataset

No hard step ceiling. Steps follow the final valid dataset size. Current pricing estimate: about
1,800 train tasks ÷ 7 gradient groups per step ≈ 257 steps for a single pass, roughly 500 steps and
~32,000 rollouts for two passes. No downstream document may treat any specific step count as a
ceiling.

### 4. The GRPO starting point is the pre-RL SFT checkpoint-720

Not C15-FWRP2. C15-FWRP2 carries the measured `+1.70pp` hard-violation and `−1.56pp` format damage
and is blocked from promotion.

### 5. The P4-T6 repair-canary path is terminated

The P4 owner amendment v1 replaced the frozen direct-stop branch with a conditional
`C15-FWRP2 → C20` repair canary in order to admit training. Closing P4 terminates that path. P5 does
not inherit it. This is stated explicitly so that two live boards cannot coexist.

### 6. The trigger dimension is descriptive only

The claim granularity is the twelve `task_type × terminal` cells. Trigger cells are reported
descriptively and can only *veto* through the pre-specified collapse rule (n ≥ 8 and relative drop
> 20% and CI excluding 0). No positive claim may be made at trigger granularity, including in the
closing write-up.

### 7. The optional arm C is descriptive only

The rejection-sampling SFT control may not change PASS/FAIL. Otherwise it becomes post-hoc narrative
leverage.

### 8. Near misses close as `P5_NOT_PROVEN_FINAL`

Re-cutting the holdout after seeing a near-miss lower bound is forbidden. Any continuation is a new
board with a fresh holdout.

## Step 1 overlap finding (recorded so the board stops over-scoping T1)

The P5 board specifies P5-T1 as "wire the invariants registry into every pool/panel, retire 24 bridge
+ 72 hard_train_v2 + 42 pool_390, add ghost CI tests". Investigation on 2026-08-06 found that the
substantive part of this was already delivered by the 2026-07-27 data-remediation board
(`phase6/tickets/tickets-phase6-plan030-data-remediation-w1-20260727.md`, Gate S0 CLOSED):

- `validate_task_instance()` already calls `_assert_full_invariants_registry()`, which runs the full
  registry with HARD/CONSISTENCY fail-closed and rejects `REPAIRED`/`PROMOTED` so validation cannot
  silently rewrite labels. All three build entrypoints reach it.
- The action-evidence entailment invariant `terminal_action_vs_observable_evidence` exists and is
  registered.
- The golden chains for the frozen and impersonation families were repaired, and the adversarial
  pipeline's unmaterialised intermediate state was eliminated.
- 247 task rows and 28 freeze requests were retired under exact-hash binding, with source bytes
  unchanged.

The board also demanded a cheap re-verification of the retirement audit, since the retirement rested
on an audit nobody had re-run. The orchestrator re-ran `phase6/sr6_entailment_audit.py` across all
five pools on 2026-08-06 and reproduced every number exactly:

| Pool | n | invalid | valid |
|---|---:|---:|---:|
| bridge-L1 | 24 | 24 | 0 |
| hard_train_v2 | 300 | 72 | 228 |
| hard_val_v1 | 180 | 4 | 176 |
| pool_390 | 390 | 42 | 348 |
| Range-80 | 80 | 0 | 80 |

`ruleset_version = v1`. Note 031's diagnosis holds and the retirement is sound.

P5-T1 therefore reduces to residual deliverables: a pool-level fail-closed gate module that P5-T3
calls per emitted task, a negative-example set for regression use, a no-bypass test, and the
re-verification evidence re-derived through the new gate's own code path.

## Governance boundary

This ADR authorizes CPU-only work: the P5 contract module, the verdict function, the validity gate
residual, the precision/power calculation, documentation, and tests. It authorizes no provider call,
no CUDA work, no training, no formal evaluation, and no deployment. The CUDA host
(`autodl_digitalcnzz`) was confirmed unreachable on 2026-08-06, so every GPU stage from P5-T2 onward
additionally waits on the owner powering the host on.
