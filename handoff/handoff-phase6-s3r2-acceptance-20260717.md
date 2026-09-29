# Phase 6 S3-R2 Acceptance Ledger

Date: 2026-07-17

Branch: `sunxichen/phase6-rl-exp`

## Decision

**S3-R2 is executed and rejected.**

- F1, F1-V, F2, and F3/A3 are accepted.
- T4-R2 completed 15/15 outer steps.
- T4-R2 failed the frozen hard gate
  `mean residual(11-15) > 0`.
- S4/T8 remain blocked and were not started.

This is a scientific rejection, not an incomplete run. No acceptance
threshold, pool row, checkpoint, K, sampler rule, or canary contract was
changed after observing T4-R2.

## Frozen execution lineage

Remote run:
`/root/autodl-fs/agentic-gov-runs/s3r2_t4r2_b1r2_20260717_143808`

Compact evidence:
`phase6/artifacts/s3r2_cuda_evidence/t4r2/`

- Dev packet commit: `4241a7d`
- ART HEAD: `e7606bf92e109981d9793c6e592d2c261253f11e`
- `openpipe-art==0.5.18`
- Patched `loss.py`:
  `935b2787be23af6e213a459b3ae509a0157bf9ca`
- Patched `train.py`:
  `6b06d93ee340c2bd29fd89928f06ea4997ff3cf5`
- Stock `pack.py`:
  `dec48cbee5274851ba63cdd71ea7253c47b42c04`
- Policy-loss normalization: enabled, `N=2560`
- Pool: `learnability-v2-6dcd1ed7-r3-2af03118`
- Route SHA:
  `38163fad76b23f41877b2a092583017e948b66c5de0dce6db61ece68ab9d0af3`
- Seed `20260609`, K=8, 8 groups per step, 15 steps
- Start checkpoint: `merged_4b_ckpt720`

The final checkpoint remains on CUDA storage. Its recorded SHA-256 is
`ef3389856fbf5e8657e4cb68eae8a7ff0132f6149d5271bc080a282742f1bc98`.

## T4-R2 frozen gate result

| Gate | Result | Value |
|---|:---:|---:|
| 15/15 outer steps; no OOM/fatal hang | pass | 15 |
| Non-canary all-fail `<5%` | pass | `0/105 = 0` |
| Non-canary all-pass `<15%` soft | pass | `2/105 = 1.9048%` |
| Overall drop, observational | reported | `17/120 = 14.1667%` |
| Overall all-pass, observational | reported | `12/120 = 10%` |
| Late residual `>0` | **fail** | `-0.108705` |
| Late residual `>= early - 0.02` | pass | early `-0.110268` |
| Every-step reward finite and `>=0.35` | pass | minimum `0.463542` |
| Format/hard each `<=5%`; no quality fuse | pass | maxima `2.0833%` |
| Grad-guard skip rate `<=2%` | pass | `0/823` |
| Batch `grad_norm <=10` | pass | maximum `0.658` |
| Selection audit | pass | 120 rows, core 105 + canary 15 |
| Lease/process/GPU cleanup | pass | released, no process, both GPUs idle |

The residual retention gate passes only because the early and late windows
are both negative. It does not compensate for the required strictly positive
late residual.

## F1, F2, and A3 outcome

The recovery mechanisms met their direct operational gates in this run:

- The T4-R long-context gradient spike did not recur in T4-R2. The F1 gate
  passed with no grad-guard skip and a maximum raw batch grad norm of
  `0.658`, versus `16.4` in T4-R.
- F2/A3 reduced gradient-surface saturation to `2/105` all-pass and
  `0/105` all-fail.
- All 15 canaries were audited, excluded from gradients, and excluded from
  the A2 drop-gate denominators as frozen.

One fixed-seed short run does not establish that either failure mode is
eliminated generally. These local successes also did not produce positive
residual learning relative to the frozen probe baseline. T4-R2 therefore
does not satisfy the S3-R2 exit gate.

## Residual collapse attribution

Residuals below `-0.15` occurred at ART history steps 4, 9, and 14:

| History step | Selection-audit outer step | Residual |
|---:|---:|---:|
| 4 | 3 | `-0.209821` |
| 9 | 8 | `-0.182292` |
| 14 | 13 | `-0.250000` |

The first generated attribution joined one-based history step `N` to
zero-based audit `outer_step=N`. The evidence-only correction uses
`outer_step=N-1`; it did not run CUDA or change the verdict.

ART records 824 trainable trajectories but 823 gradient steps. The raw
progress summary also contains 823 deduplicated gradient batches. The
one-count difference is retained as an unresolved observation without a
speculative cause.

## D8 and F5

- D8 is not triggered because the non-canary all-pass gate is `1.9048%`,
  below its 15% soft ceiling.
- The literal F5 numerical clauses are true on observational overall metrics:
  drop `14.1667% >=10%` and all-pass `10% >=8%`.
- The third F5 clause is not established. Gradient-eligible all-pass is
  already `1.9048%`; the remaining overall all-pass is dominated by the
  intentionally monitoring-only canary lane. Removing that lane would change
  A3 rather than further compress the F2 gradient surface.
- The three-part F5 trigger is therefore not satisfied. F5 is closed without
  implementation.

## Evidence correction and retention

The corrected evidence records:

- the one-based/zero-based collapse join;
- raw batch max grad norm `0.658`;
- Dev packet commit `4241a7d`;
- the unresolved 824-versus-823 count;
- final checkpoint hash without copying the weight;
- expanded compact checksums and a zero-finding secret scan.

Raw launcher logs, W&B data, adjudicator cache, and checkpoint weights remain
remote-only. Compact evidence contains secret-free derived summaries instead.

## Closure validation

- `uv run ruff check .`
- `uv run ruff format --check .` (317 files)
- `MYPYPATH=src uv run mypy` (238 source files)
- `uv run pytest -q` (1,872 passed, 7 warnings)
- Compact evidence manifest: 49/49 files verified
- Independent gate and closure audits: passed after evidence corrections

## Stage gate

S3-R2 remains rejected because T4-R2 failed one frozen hard gate. S4/T8 and
all later stages remain blocked. Any further recovery requires an explicitly
approved new stage and newly frozen packet; T4-R2 must not be rerun or
reinterpreted by changing its completed-run criteria.
