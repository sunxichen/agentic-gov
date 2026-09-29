# Phase 6 C0→C15 Terminal-Exposure Amendment

**Status:** owner accepted; prospective recovery-training amendment only.

## Decision

For prospective selection validation of the next C0→C15 terminal-action
recovery segment, action shares among **gradient-eligible selected groups** are:

| Action | Range | Design center |
| --- | ---: | ---: |
| Finish | 45%–55% | 50% |
| Escalate | 20%–30% | 25% |
| FinishWithRefusal | 20%–30% | 25% |

A 70-gradient-group reference allocation is approximately 35 / 18 / 17
(Finish / Escalate / FinishWithRefusal).

## Scope and preserved controls

- The recovery ranges apply only to two named prospective selection preflights:
  `SR6_10_STEP_MECHANICAL_PREFLIGHT` (exactly 10 steps) and
  `C0_C15_RECOVERY_PREFLIGHT` (exactly 15 steps). The 10-step preflight is
  selection validation only, not training authorization.
- This changes recovery-training exposure only. The frozen final-evaluation
  action representation remains unchanged.
- The denominator excludes canary, monitoring-only 7–8/8, non-gradient 0–1/8,
  and inactive-curriculum groups.
- `account_balance_query × Finish` remains exactly 0.00 gradient exposure.
- Membership is immutable within C0→C15. Reassessment is permitted only at C15.
- Any eventual compliance claim must be recomputed from hash-bound actual
  admission/training evidence; these preflight selections are not training evidence.
- Existing Stage-1 curriculum remains **NO-GO** and must not be relabeled or
  admitted.

## Authorization boundary

This decision does **not** authorize CUDA, provider calls, probes, training,
commit/push, or final-holdout access. It is implemented as a CPU-only
SR4/SR6 preflight contract.
