# Phase 6 S3-R Acceptance Ledger

Date: 2026-07-16

Branch: `sunxichen/phase6-rl-exp`

## Decision

**S3-R is executed and rejected.**

- R1 is accepted.
- R2 is accepted after the Dev routing correction; the historical rejected
  R2 artifact set remains preserved below.
- R3 is accepted.
- R5 is accepted.
- T4-R completed 15/15 steps but failed three frozen acceptance gates.
- S4 and T8 remain blocked.

No threshold, task, checkpoint, K, sampler rule, or acceptance criterion was
changed after observing R3 or T4-R.

## R2 Dev correction and post-R3 pool

The original R2 rejection remains preserved. The approved correction restored
the historical D6 pair-unit branch order and separated unresolved `s=0`/`s=1`
evidence from normal-K runtime training:

- Complete raw T2 `s=0` evidence is retained in `raw_s0_evidence.jsonl`,
  independently from the runtime diagnostic queue. This includes
  `BD-N2-007_A`, which is individually diagnostic but D6-promoted to core.
  The runtime curriculum lane has zero separately qualified members.
- Any core member routes its complete pair unit to runtime core; an all-easy
  unit routes to easy; every other non-core unit is diagnostic-only.
- The raw R3 K=16 queue remains exactly 35 T2 `s=1` task IDs, even when a
  sibling-containing unit is runtime core.
- The checked-in pre-R3 artifacts include a frozen 35-row CUDA manifest and
  K=16/560-rollout contract. An R3 overlay is applied only through the
  fail-closed `--r3-sidecar` contract seam.
- The configured 80/10/10 allocation remains unchanged. With no runtime
  curriculum member, the existing deterministic sampler underflow fill uses
  eligible core/easy units.

The corrected pre-R3 replay selected core/easy/curriculum `105/15/0` with
expected all-fail drop `0.009846633176`, passing the unchanged `<= 0.06`
R2 gate. Accepted R3 evidence was then ingested through the fail-closed
overlay:

- Pool version: `learnability-v2-6dcd1ed7-r3-2af03118`
- R3 overlay SHA:
  `2af03118596105829826c466bfd4f08352cc1ba7692039e1a9798a516874dfab`
- Route SHA:
  `38163fad76b23f41877b2a092583017e948b66c5de0dce6db61ece68ab9d0af3`
- Composition report SHA:
  `04bdbb933a5c967ef9680e70aa74c70671758c0d2ce6f613422079a619a72b05`
- Runtime core/easy/curriculum/diagnostic: `858/1915/0/19`
- Deterministic selection: `105/15/0`
- Expected all-fail drop: `0.013315`, passing `<= 0.06`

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

Corrected numerical status: **accepted**

Historical numerical status: **rejected and preserved**

Frozen inputs:

- T2 sidecar SHA:
  `6dcd1ed7d7ade5c8b580dc865f6e51898404bb1beac136c51ca063b84ce94b5c`
- T7 learnable tasks: 207
- Pool version: `learnability-v2-6dcd1ed7`
- Route SHA:
  `0ab6a87f7abee1ccb540cb902453dde5d4942c3a0e5652009a80c6cab4d8317b`
- Composition report SHA:
  `fdcfd4f7b73325da376cbfe7f6d6fd058421eab3fce0dfe163082149b7825559`

Implemented and independently verified:

- Exact 35-task raw `s=1` R3 queue.
- All 207 T7 task definitions and probe pass rates load at runtime.
- Raw individual counts are core 799, easy canary 1,943, R3 queue 35,
  diagnostic 15, curriculum 0.
- Pair-atomic runtime counts are core 827, easy canary 1,915, diagnostic 50,
  R3 queue 0, curriculum 0, with zero split units.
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

Historical frozen numerical gate result:

| Quantity | Result |
|---|---:|
| Replayed groups | 120 |
| Core selected | 93 |
| Easy canary selected | 15 |
| Curriculum selected | 12 |
| Expected all-fail drop | `0.1103754277` |
| Required | `<= 0.06` |
| Gate | **failed** |

The original runtime curriculum bridge contained zero-success tasks. Under
the original pair-atomic 15-step sampler replay, the expected all-fail rate
was 11.04%.

The correction above replaces that invalid runtime assignment with
diagnostic-only unresolved evidence while retaining the frozen threshold and
80/10/10 request. The corrected pre-R3 replay passed at `0.984663%`; after
accepted R3 ingestion the replay remained green at `1.3315%`.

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

## R3: K=16 edge reprobe

Status: **accepted**

Run:
`/root/autodl-tmp/agentic-gov-runs/s3r_r3_edge_reprobe_20260716_20260716_095020`

- Exact coverage: 35 tasks, K=16, 560 unique `(task_id, rollout_index)` rows.
- Sidecar: exactly 35 rows.
- Outcomes: 33 tasks with `success_count >= 1`; 2 with
  `success_count == 0`.
- Sidecar SHA:
  `2af03118596105829826c466bfd4f08352cc1ba7692039e1a9798a516874dfab`.
- Lease released; both GPUs idle; no residual process.
- Compact Dev evidence:
  `phase6/runs/s3_control/cuda-r3-edge-reprobe/evidence/`.

## T4-R: B1-R 15-step run

Status: **executed, rejected**

Run:
`/root/autodl-tmp/agentic-gov-runs/s3r_t4r_b1r_20260716_184720`

The valid third attempt completed 15/15 steps on the accepted post-R3 pool.
The first attempt failed before optimizer steps because shell quoting
corrupted nested JSON. The second attempt lost the learnability environment
and was archived as operational/scientifically invalid. The final acceptance
inputs are attempt-3-only, as proven in `attempt_isolation.json`.

Frozen acceptance results:

| Check | Result | Detail |
|---|:---:|---|
| 15/15 outer steps | pass | 15 |
| Overall drop `< 0.10` | **fail** | `14/120 = 0.116667` |
| All-fail drop `< 0.05` | pass | `0/120 = 0` |
| All-pass reported separately | pass | `14/120`; included in overall |
| Late residual `> 0` | pass | `0.010417` |
| Late residual `>= early - 0.02` | **fail** | `0.010417 < 0.022054` |
| Reward/quality/fuse gates | pass | min reward `0.485365`; max format/hard `0.020833` |
| Actual grad-guard skip rate `<= 0.02` | pass | `8/842 = 0.009501` |
| Max actual skips per outer step `<= 4` | **fail** | 8 |
| Skip metadata and selection audit | pass | 8/8 complete; 120 rows |

The preflight file originally showed 41/42 because its
`reject_corrupt_r3_metadata` harness mutated the top-level record rather than
the nested `_meta` object. Correct nested mutations raise `SidecarError`;
this is a documented harness caveat, not a route-validation gap. The
acceptance summary was also corrected from an invalid skip denominator to
`8/842`; the three scientific failures are unchanged.

Compact Dev evidence:
`phase6/runs/s3_control/cuda-t4r-b1r/evidence/`.

## Validation

The post-R3 Dev tree passed:

- `uv run ruff check .`
- `uv run ruff format --check .`
- `uv run mypy`
- `uv run pytest -q`
- Focused learnability-v2 tests

Independent read-only audits recomputed R3 coverage and all T4-R acceptance
metrics. They confirmed attempt isolation, the corrected preflight caveat,
and the three frozen T4-R failures.

## Stage gate

R1, corrected R2, R3, and R5 are accepted. T4-R is executed and rejected on
overall drop, late-residual retention, and per-step grad-guard skip
concentration. Therefore S3-R remains rejected, and S4/T8 plus all later
stages remain blocked. The completed run must not be rerun or reinterpreted
by changing frozen thresholds.
