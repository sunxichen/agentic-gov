# S4-R2 SR3 Closure Adjudication

> Scope: SR3 closure only. No commit, push, CUDA execution, training, SR4/SR5
> implementation, or final-holdout generation occurred in this Dev adjudication.

## Verdict

**SR3 is complete: `ACCEPT_WITH_DEVIATION`.** This is not a clean `PASS`.

The frozen K=16 recheck contract, effective route overlay, and all immutable
hashes validate. Both shards nevertheless exited `1` after the 144 raw detail
rows per shard were written, so the accepted conclusion retains the operational
deviation.

## Deviation and bounded repair

- Root cause: frozen launch manifests omitted `expected_terminal_action`;
  detail rows therefore carried `null`, and required sidecar aggregation failed
  after rollout completion. The run-directory `shard0_manifest.jsonl` and
  `shard1_manifest.jsonl` copies that contain this field were reconstructed
  post-run for repair/audit, not used as frozen launch inputs.
- Raw detail evidence: 144 rows from each GPU shard, 288 total.
- Offline repair: every raw detail row changed **only**
  `expected_terminal_action`, from `null` to the identical frozen value from
  `sr3_candidate_manifest.jsonl` and staged task metadata.
- Repair proof: all 18 candidate/staging action values agree; all 288
  before/after records preserve every other field, including `strict_success`.
- No rerun: strict success was computed from task metadata during rollout, and
  the repair did not alter rollout outcomes, indices, task identity,
  checkpoint, date, or sampling. A rerun would make fresh, non-identical
  trajectories without correcting a scientific defect.

## Validated contract and routes

| Check | Result |
|---|---|
| Tasks, details, sidecars | 18, 288, 18 |
| Per-task indices | unique `0..15` |
| Checkpoint / K / date | frozen checkpoint, K=16, 2026-07-20 |
| Criterion | `strict_success==1`, accepted scalar types and matching sums |
| K16 resolution | direct RL 12, curriculum 6 |
| Histogram | `0:6, 1:2, 2:1, 3:3, 4:2, 5:1, 6:2, 8:1` |
| Effective routes | direct_rl=102, curriculum=92, canary=106, rejected=0, s1_recheck=0 |

K16 direct-RL cells are `loan_repayment_query|Finish=11` and
`withdrawal_for_purchase|FinishWithRefusal=1`. Curriculum cells are
`loan_repayment_query|Escalate=1`, `loan_repayment_query|Finish=2`,
`withdrawal_for_purchase|Finish=1`, and
`withdrawal_for_purchase|FinishWithRefusal=2`.

## Immutability and release

- `phase6/data/hard_train_v2/` and K8 evidence remain unchanged.
- The five frozen K8 classification hashes, four frozen inputs, and eleven
  K16 output hashes were independently verified. Full machine-readable hash
  evidence is in `sr3_k16_closure_adjudication.json`.
- The effective manifests are frozen only in the K16 evidence overlay, never
  written into the immutable K8 classification.
- Lease released at `2026-07-20T10:33:12Z`; release snapshot records both GPUs
  at 0 MiB / 0% and no running processes. CUDA power is OFF and no lease is
  active.

## Downstream state

- SR4 Dev-only sampler-v3 is unblocked, not started.
- SR5 is evidence-triggered and required for the effective curriculum target
  buckets represented in the frozen 92-task curriculum route, including the
  six K16-resolved additions. Branch selection remains bucket-specific, and
  SR5 is not started.
- No final holdout has been generated.
