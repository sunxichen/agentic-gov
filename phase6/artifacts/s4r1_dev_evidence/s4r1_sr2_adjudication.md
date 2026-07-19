# S4-R1 Adjudication

> Scope: SR1/SR2 Dev-only remediation under Amendment A5. No CUDA, SR3 task
> generation, task execution, commit, or push occurred.

## Final verdict

- **S4-R1: DONE, ACCEPTED_WITH_ACTIONS.**
- **SR1: ACCEPT_WITH_ACTION, unchanged.** The deterministic audit reproduces
  frozen evidence and retains observational residual/concentration reporting.
- **SR2: ACCEPTED_WITH_ACTION.** The owner has prospectively frozen the
  capacity, target, source, and minimal concentration contracts below.
- **S4-R2: PENDING.** SR3 is authorized only as its future feasibility and
  data-generation stage. This record does not begin SR3 or assert any tasks
  exist.

## SR1 retained acceptance

| Ticket item | Verdict | Evidence |
|---|---|---|
| 400 selected, 349 gradient-eligible non-canary | PASS | `sr1_exposure_audit_summary.json` |
| loan 294/349, T7 hard 60/349, seven prefixes 206/349 | PASS | `facts` |
| route core 858, seven-prefix core 437/858, hard_v1 core 207/858 | PASS | `facts` |
| manifest family ID separated from task-ID prefixes | PASS | join/provenance fields |
| r3 effective probe uses matched K=16 overlay | PASS | `r3_effective_probe_check` |

Concept-prefix shares retain both all-349 and conditional-prefix denominators.
The residual remains observational under A4-1 with alternatives reported.

## Owner-approved SR2 future contract

- Final power: alpha=0.05, power>=0.80, absolute MDE<=0.015, K=8, one task
  per formal family, and at least 808 family-disjoint final tasks.
- Estimated paired two-arm final-evaluation volume: 12,928 rollouts. This is
  an approved future capacity contract, not evidence that final tasks exist.
- The existing 12 target-cell ranges, task-type margins, and terminal-action
  margins are approved exactly as serialized in `sr2_final_eval_contract.json`.
  SR3 must meet them through learnable direct-RL or curriculum routing, never
  easy-task filling.
- Source ranges: historical_t2 0.20-0.40; historical_t7_hard_v1 0.10-0.20;
  hard_train_v2 0.40-0.60; curriculum 0.05-0.15 only when claimed, otherwise
  exactly 0. A selected source mix must sum to 1.0, with no silent
  normalization or core replacement.
- Hard concentration gates: family repeat exposure<=3; single concept-prefix
  share<=0.12; top-7 concept-prefix share<=0.40. Both prefix shares use all
  gradient-eligible non-canary groups as denominator. Single formal-family
  share and effective formal-family count are observational metrics only.

## Planning diagnostic retained

The 180-task development panel's normal-approximation diagnostic MDE is
3.1765pp. The calculation derives a planning proxy from percentile CI width,
not an exact bootstrap SE; frozen evidence has no within-family correlation
estimate. Current hard-val remains development-only, and final-holdout contents
remain ungenerated.
