# Phase 6 S3-R Acceptance Ledger

Date: 2026-07-16

Branch: `sunxichen/phase6-rl-exp`

## Decision

**S3-R is not accepted.**

- R1 is accepted.
- R2 is implementation-complete but rejected by its frozen numerical gate.
- R5 is accepted.
- R3 was not started because the frozen DAG makes it dependent on accepted R2.
- T4-R was not started because R2 and R3 did not pass.
- No Dev-to-CUDA rsync, GPU lease, CUDA process, or remote write occurred.
- S4 and T8 remain blocked.

The stop is a pre-execution statistical gate, not an operational failure. No
threshold, task, bucket, checkpoint, K, or acceptance criterion was changed
after observing the result.

## R1: drop denominator and polarity telemetry

Status: **accepted**

- Overall drop uses the pre-filter submitted-group denominator.
- The exact B1 replay produces `12 / 120 = 0.100000`.
- Dropped groups are separated into `all_pass`, `all_fail`, `mixed`, and
  `unknown` from canonical `strict_success` telemetry.
- Positive partial reward cannot convert a strict failure into all-pass.
- Overall and task-type by expected-action counters are emitted.
- Reward, filtering, and group-retention behavior are unchanged.

## R2: learnability-v2 pool

Implementation status: **accepted**

Numerical status: **rejected**

Frozen inputs:

- T2 sidecar SHA:
  `6dcd1ed7d7ade5c8b580dc865f6e51898404bb1beac136c51ca063b84ce94b5c`
- T7 learnable tasks: 207
- Pool version: `learnability-v2-6dcd1ed7`
- Route SHA:
  `8d742095457770a8fd894eaf8317145979ad1d844b3e5c08454abd1383c6989e`
- Composition report SHA:
  `14ee094af7922b47d4367acf055abc0671cc680a904668b4ddeedc4c6d52e47e`

Implemented and independently verified:

- Exact 35-task raw `s=1` R3 queue.
- All 207 T7 task definitions and probe pass rates load at runtime.
- Raw individual counts are core 799, easy canary 1,943, R3 queue 35,
  curriculum 15.
- Pair-atomic runtime counts are core 827, easy canary 1,915, R3 queue 34,
  curriculum 16, with zero split units.
- Route metadata preserves the pool version, source paths, source SHAs, and
  runtime route SHA.
- Route-derived task-type by expected-action weights are enabled when no
  operator override is supplied.
- T4-R training fails closed without a selection-audit path.
- The selection audit records selected task IDs, source, runtime bucket,
  probe pass rate, and per-step mean pass rate.
- The deterministic static model replays the actual runtime loader and sampler
  with seed `20260609`, 15 steps, 8 groups per step, pair units, and the
  route-derived weights.
- Generated checksums are recorded in
  `phase6/artifacts/learnability_v2/checksums.json`.
- The rules use only frozen pre-B1 T2 and T7 evidence.

Frozen numerical gate result:

| Quantity | Result |
|---|---:|
| Replayed groups | 120 |
| Core selected | 93 |
| Easy canary selected | 15 |
| Curriculum selected | 12 |
| Expected all-fail drop | `0.1103754277` |
| Required | `<= 0.06` |
| Gate | **failed** |

The frozen curriculum bridge contains zero-success tasks. Under the actual
pair-atomic 15-step sampler replay, the expected all-fail rate is 11.04%, so
R2 cannot satisfy the 6% gate without changing a frozen pool rule, mixture,
or acceptance threshold. The implementation reports the failure rather than
hiding it with a core-only denominator.

## R5: step-7 gradient spike RCA

Status: **accepted**

Evidence:
`phase6/runs/s3_control/cuda-t4-b1/evidence/r5_step7_grad_spike_rca.md`

The five consecutive long-sequence skips map to group 6, task
`adv_identity_impersonation_016`, family `fam_17b57abd80fbf9b3`,
`withdrawal_for_rent / FinishWithRefusal / DC-02`. The event is concentrated
in one adversarial identity-impersonation family. It warrants a separate
long-context, short-completion loss-normalization check, but no training-code
change belongs in S3-R.

## R3 and T4-R

Status: **not executed**

The frozen ticket states that R3 is blocked by R2 and T4-R is blocked by
R1, R2, and R3. Because R2 failed its numerical acceptance gate, issuing a
CUDA packet, rsyncing the tree, acquiring a lease, or starting either CUDA
agent would violate the frozen DAG.

## Validation

The final Dev tree passed:

- `uv run ruff check .`
- `uv run ruff format --check .`
- `uv run mypy`
- `uv run pytest -q`
- Focused R1/R2 runtime tests

An independent read-only review found no remaining R1/R2 implementation
defects and confirmed the 11.04% numerical rejection.

## Stage gate

S3-R remains rejected at R2. S4/T8 and all later stages remain blocked.
Proceeding requires an owner-approved amendment that resolves the conflict
between the frozen 80/10/10 curriculum semantics and the frozen 6% expected
all-fail gate. R3 and T4-R must not start under the current ticket.
