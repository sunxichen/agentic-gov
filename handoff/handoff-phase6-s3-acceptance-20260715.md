# Phase 6 S3 Acceptance Ledger

Date: 2026-07-15

Branch: `sunxichen/phase6-rl-exp`

Frozen execution order:

1. T3 real one-step smoke
2. T7 400-candidate pass@8 admission probe
3. T6 SFT hard-val and old-val baseline
4. T4 15-step learnable-only B1

## Decision

**S3 is not accepted.**

- T3 is accepted.
- T7 is accepted.
- T6 is accepted.
- T4 completed all 15 optimizer steps but failed three frozen acceptance checks.
- S4 and T8 remain blocked and were not started.

The T4 result is a scientific and stability rejection, not an incomplete run.
No threshold, checkpoint, K, pool, or acceptance criterion was changed after
seeing the result.

## Integrated readiness boundary

The CUDA executions used reviewed source through `ba737d0`:

- `6c79f87`: pair-safe covered filtering and evaluated T6 report contracts
- `c98e66c`: curriculum sampler restored to the `too_hard` source bucket
- `ba737d0`: nested launchers preserve valid vLLM engine-argument JSON

Pre-S3 repository validation passed with Ruff, format, mypy, and 1,716 tests.
Every CUDA unit used a fresh Herdr-managed Grok 4.5 high-reasoning agent with
`--no-subagents`, process-local proxy settings, one exclusive GPU lease, and
reviewed SSH plus rsync synchronization without `--delete`.

## T3: Real one-step training smoke

Status: **accepted**

Remote run:
`/root/autodl-tmp/agentic-gov-runs/s3_t3_smoke_20260715_115154/`

Checksum-verified compact evidence:
`phase6/runs/s3_control/cuda-t3-smoke/evidence/`

| Check | Result |
|---|---|
| Exact SFT/probe checkpoint | Accepted: `merged_4b_ckpt720`, identity `pre-rl-sft:qwen3-4b:checkpoint-720:merged_4b_ckpt720` |
| Runtime pool | Accepted: 827 learnable, 761 easy, 12 curriculum, total 1,600 |
| Runtime sampler | Accepted: 6 learnable, 1 easy, 1 curriculum; Escalate selected |
| Optimizer completion | Accepted: one outer step, 56 gradient steps, ART checkpoint `0001` |
| Training signal | Reward `0.52375`; strict success `0.553571` |
| Tier 0 | No fuse, format failure, hard violation, grad skip, OOM, or successful-attempt traceback |
| Wall time | Approximately 300.9 seconds |
| Cleanup | Lease released, no residual processes, both RTX 4090 GPUs idle |

Operational diagnostics retained:

- The first startup exposed invalid nested-launcher JSON. It failed before
  training and led to the integrated `ba737d0` fix.
- `socksio==1.0.0` was installed only in the ART environment for process-local
  SOCKS proxy support.
- Successful-attempt metrics exclude failed startup attempts.

## T7: 400-candidate hard-instance admission probe

Status: **accepted**

Remote run:
`/root/autodl-tmp/agentic-gov-runs/s3_t7_hard_probe_20260715_143403/`

Checksum-verified compact evidence:
`phase6/runs/s3_control/cuda-t7-hard-probe/evidence/`

| Check | Result |
|---|---|
| Candidate identity | 400 unique task IDs and families; candidate SHA `429225...27f0` |
| Family disjointness | 312 reserved families, overlap 0 |
| Rollout completeness | 3,200 unique rows, 400 tasks × K=8, no gaps or duplicates |
| Classification | 143 easy, 207 learnable, 50 too-hard |
| Strict admission | `ok=true`, 400 admitted, 0 rejected |
| Routing | Training 207, curriculum 50, canary 143 |
| Count table | 21 task-type/action/learnability entries |
| Cleanup | Lease released, no residual evaluators, both GPUs idle |

The first shard startup exceeded the Unix-domain socket path limit because of
a long run-local `TMPDIR`. The same frozen unit was retried with short
temporary roots. No rollout setting, candidate, checkpoint, or K changed.

## T6: SFT hard-val and old-val baseline

Status: **accepted**

Remote run:
`/root/autodl-tmp/agentic-gov-runs/s3_t6_baseline_eval_20260715_171921/`

Checksum-verified compact evidence:
`phase6/runs/s3_control/cuda-t6-baseline-eval/evidence/`

Inputs:

- Hard val: 180 tasks, 180 unique families, SHA `edd915...f929`
- Reserved-family proof: 712 reserved families, overlap 0
- Old-val canary: 199 tasks, SHA `73aeee...5621`
- K=8 for both datasets

| Metric | Hard val | Old-val canary |
|---|---:|---:|
| Task pass@8 | 0.8666667 | 1.0 |
| Rollout strict success | 0.6666667 | 0.9013819 |
| Rollout rows | 1,440 | 1,592 |

`sft_baseline.status` is `evaluated`, and its values exactly match the metric
blocks. The RL-versus-SFT bootstrap comparison remains explicitly pending
because this unit evaluated no RL candidate. Both evaluators exited, the lease
was released, and both GPUs returned idle.

## T4: 15-step learnable-only B1

Status: **rejected**

Remote run:
`/root/autodl-tmp/agentic-gov-runs/s3_t4_b1_20260715_203639/`

Checksum-verified compact evidence:
`phase6/runs/s3_control/cuda-t4-b1/evidence/`

Frozen scientific inputs:

- Start checkpoint:
  `/root/autodl-tmp/checkpoints/agent_sft/qwen3_4b_lora_r128/merged_4b_ckpt720`
- T2 sidecar SHA:
  `6dcd1ed7d7ade5c8b580dc865f6e51898404bb1beac136c51ca063b84ce94b5c`
- Pool version: `learnability-v1-6dcd1ed7d7ad`
- Runtime pool: 827 learnable, 0 easy, 0 too-hard/curriculum
- 15 outer steps, K=8, cosine LR `1e-5` to `3e-6`, KL `0.08`
- Tier 0 fuse and grad guard enabled; merged rollout weights

Attempt 1 failed before an optimizer step because the simulator's operational
context capacity was 4,096 tokens, while one request required at least
3,585 input plus 512 output tokens. Diagnostics and cleanup evidence were
preserved. The same unit was retried with only
`SIM_MAX_MODEL_LEN=8192`; all scientific parameters remained unchanged.

Attempt 2 completed:

- 15/15 outer optimizer steps
- 855 gradient steps
- 108 submitted groups and 864 trajectories
- 1,450,591 trainer tokens
- ART checkpoints `0010` through `0015` retained
- summed step wall time: 3,147.57 seconds
- mean step wall time: 209.84 seconds
- no fuse trigger or OOM
- aggregate format-failure rate: `0.0058036`
- aggregate hard-violation rate: `0.0058036`
- maximum per-step format-failure and hard-violation rates: `0.0357143`,
  both below the frozen `0.05` thresholds

### Failed frozen acceptance checks

1. **Zero-variance drop rate was not strictly below 10%.**
   - Dropped groups: 12
   - Submitted groups: 108
   - Overall drop rate: `0.1111111`
   - Required: `< 0.10`

2. **Reward did not show the required initial upward trend.**
   - First-five mean reward: `0.5695565`
   - Last-five mean reward: `0.5419232`
   - OLS reward slope: `-0.0031510`
   - First-five mean strict success: `0.6303571`
   - Last-five mean strict success: `0.5526786`
   - OLS strict-success slope: `-0.0087904`

3. **Grad-guard telemetry required manual intervention.**
   - Seven actual `phase6_grad_guard_skip` events occurred.
   - Five gradient-batch skips were consecutive before the outer step-7
     warning.
   - Explicit `data/loss anomaly suspected, manual intervention recommended`
     warnings appeared on outer steps 7 through 15.
   - The successful run was allowed to finish for evidence, but the frozen
     clean-stability acceptance condition is not met.

The run report and handoff consistently record `passed=false` with these three
failed checks. Attempt-1 metrics are excluded. The lease is released, no
run-owned processes remain, and both GPUs are idle.

## Post-run telemetry defect

T4 also exposed that the grad-guard warning window summed the cumulative
`grad_guard/skipped_steps` metric once per outer step. This inflated warning
window counts to `4/10/16/.../54`, even though the event log contains seven
actual skips.

The local closure change makes the window consume the current outer-step skip
count derived from `grad_guard/skipped_step × data/step_num_gradient_steps`,
while retaining the legacy fallback for callers that only provide a per-step
`skipped_steps` value. A regression test reproduces the T4 sequence and
requires counts `1`, `1`, then `6`, rather than cumulative inflation.

This telemetry correction was made after T4 and was not used to reinterpret,
rerun, or accept the failed B1 result.

## Stage gate

S3 remains rejected until a newly approved plan addresses the T4 failure.
S4/T8 must not begin from this ledger. Any rerun requires explicit approval
and a newly frozen packet; the completed B1 result must remain preserved.

## Closure validation

All final repository validators passed:

- `uv run ruff check .`
- `uv run ruff format --check .` (307 files)
- `MYPYPATH=src uv run mypy` (234 source files)
- `uv run pytest --cov=agentic_gov --cov-report=term-missing`
  (1,717 passed, 7 warnings)
- Focused Tier 0 suite: 41 passed
