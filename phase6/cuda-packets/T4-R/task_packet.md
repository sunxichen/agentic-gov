# Phase 6 S3-R T4-R CUDA Task Packet

## Scope

Execute only `T4-R`, the frozen 15-step B1-R GRPO run on the accepted
post-R3 learnability-v2 pool. Do not change source, thresholds, routing,
checkpoint identity, K, reward logic, sampler semantics, or Tier 0 controls.
Do not start T8, S4, or any later execution unit.

Agent contract:

- Agent name: `cuda-t4r-b1r`
- Brand-new interactive Grok session
- Model: `grok-4.5`
- Reasoning effort: `high`
- Subagents: disabled
- One Phase 6 lease covering GPUs `[0, 1]`

## Dev lineage

- Branch: `sunxichen/phase6-rl-exp`
- Dev HEAD: `523a3050ad7b050604b8abe1b9e25acb2216da1d`
- Reviewed dirty-tree status SHA256:
  `8515aaf736ff408dae3a2fbfdbfbf9041e484327d9b3ff821c141d65420fafc4`
- Reviewed dirty-tree content SHA256:
  `154d562e1362982586df7d82f5105f2dbcf0579190b7b43a23cf60cfc275d37f`
- CUDA checkout: `/root/agentic-gov`
- Sync method: reviewed SSH + rsync, frozen excludes, no `--delete`

## Accepted prerequisites

- R1 accepted: corrected submitted-group drop denominator and polarity
  telemetry.
- R2 corrected Dev gate accepted.
- R3 accepted:
  `/root/autodl-tmp/agentic-gov-runs/s3r_r3_edge_reprobe_20260716_20260716_095020/handoff.json`
  - 35 tasks, K=16, 560 unique rollouts
  - 33 tasks with `success_count >= 1`
  - 2 tasks with `success_count == 0`
  - sidecar SHA256:
    `2af03118596105829826c466bfd4f08352cc1ba7692039e1a9798a516874dfab`
  - lease released; both GPUs idle
- R5 accepted: the historical step-7 concentration was isolated evidence and
  did not authorize a training-code change.

Historical S3/T4-B1 rejection remains immutable. T4-R is a new execution unit.

## Frozen post-R3 pool

Artifact root:
`/root/agentic-gov/phase6/artifacts/learnability_v2`

- Pool version: `learnability-v2-6dcd1ed7-r3-2af03118`
- Route:
  `learnability_v2_route.jsonl`
  - SHA256:
    `38163fad76b23f41877b2a092583017e948b66c5de0dce6db61ece68ab9d0af3`
- Composition report:
  `learnability_v2_composition_report.json`
  - SHA256:
    `04bdbb933a5c967ef9680e70aa74c70671758c0d2ce6f613422079a619a72b05`
- Packaged R3 overlay:
  `r3_overlay_sidecar.jsonl`
  - SHA256:
    `2af03118596105829826c466bfd4f08352cc1ba7692039e1a9798a516874dfab`
- Stratified weights:
  `stratified_weights.json`
  - SHA256:
    `46e0a3b809c0c181464c49bb14ae6956e48eff8e08b6197e4f53d8ccd3d58da1`
- Checksums manifest:
  `checksums.json`
  - SHA256:
    `1556d91fc6d7109bd19393327b74e533822da98316cf2c7f0c83b758446c3941`

Required post-R3 values:

- Runtime core/easy/curriculum/diagnostic = `858/1915/0/19`
- R3 runtime outcomes = core `33`, diagnostic `2`
- Deterministic 15-step selections = core/easy/curriculum `105/15/0`
- Runtime group K = `8`
- Expected all-fail drop = `0.013315` and passes unchanged `<= 0.06`
- Target fractions remain `0.8/0.1/0.1`; empty curriculum underflow uses the
  existing deterministic fill behavior

T7 task definitions:

- Task file:
  `/root/agentic-gov/phase6/data/hard_instances_v1/hard_tasks_v1.jsonl`
- Exact 207-row manifest:
  `/root/autodl-tmp/agentic-gov-runs/s3_t7_hard_probe_20260715_143403/classification/training_manifest.jsonl`
- Manifest SHA256:
  `b4795a5b1f8daec0b275fc94a8c474874d661473dc1e16518cd711516086ebb6`

## CUDA environment

T4-R is a training run. Use the split environment as recorded by the project:

```bash
export REPO=/root/agentic-gov
export ART_SRC=/root/autodl-tmp/src/OpenPipe-ART-main
export PYTHON_BIN=/root/autodl-tmp/src/OpenPipe-ART-main/.venv/bin/python
export PYTHONPATH="$REPO/src:$REPO:${PYTHONPATH:-}"
export PATH=/root/autodl-tmp/src/OpenPipe-ART-main/vllm_runtime/.venv/bin:$PATH
```

The ART launcher/training process uses the main `.venv`. The ART-managed vLLM
runtime remains isolated under `vllm_runtime/.venv`; do not replace the
training interpreter with the vLLM runtime Python.

## Run and lease

Create a unique run name beginning with `s3r_t4r_b1r_20260716_` under
`/root/autodl-tmp/agentic-gov-runs/`.

Before claiming the lease:

1. Verify every frozen pool and prerequisite hash above.
2. Load the route fail-closed and verify its post-R3 lineage.
3. Verify the 207-row T7 manifest and task definitions.
4. Recompute the runtime counts, expected-drop gate, stratified weights, and
   deterministic 15-step `105/15/0` selection proof.
5. Run the relevant v2 runtime, sampler, Tier 0, launcher, and model-config CPU
   tests. Tests requiring ignored Dev-only run paths may be replaced by direct
   fail-closed checks against the exact absolute CUDA prerequisite paths.
6. Verify the merged start checkpoint, simulator, ART Python, ART grad-guard
   patch, nested-launcher JSON fix, Stream1 data, proxy, and run root.
7. Verify both GPUs are idle and there is no residual `free_rollout_eval`,
   `train_grpo`, `minloop_launcher`, `vllm`, `ray`, or `torchrun` process.

Write `task_packet.md`, `config.env`, `startup_status.md`, and
`gpu_lease.json` before launch. Lease owner is `cuda-t4r-b1r`, ticket `S3-R`,
execution unit `T4-R`, GPUs `[0, 1]`, GPU model
`NVIDIA GeForce RTX 4090`.

## Exact training configuration

Use `/root/agentic-gov/scripts/launch_phase6_strict_4b_tier0.sh` with explicit
overrides equivalent to:

```text
RUN_NAME=<unique s3r_t4r_b1r_20260716_* name>
RUN_DIR=/root/autodl-tmp/agentic-gov-runs/<RUN_NAME>
ART_MODEL_NAME=agent-grpo-<RUN_NAME>
ART_SRC=/root/autodl-tmp/src/OpenPipe-ART-main
PYTHON_BIN=/root/autodl-tmp/src/OpenPipe-ART-main/.venv/bin/python
MERGED_AGENT=/root/autodl-tmp/checkpoints/agent_sft/qwen3_4b_lora_r128/merged_4b_ckpt720
STREAM1=/root/autodl-tmp/data/stream1_v1.0
TRAIN_STEPS=15
GROUPS_PER_STEP=8
GROUP_SIZE_K=8
MAX_TRAIN_TASKS=858
VAL_INTERVAL_STEPS=0
MAX_TURNS=15
AGENT_TEMP=1.0
AGENT_TOP_P=0.95
AGENT_MAX_TOKENS=1024
SIM_MAX_MODEL_LEN=8192
LEARNABILITY_POOL_ENABLED=1
LEARNABILITY_V2_ROUTE_PATH=/root/agentic-gov/phase6/artifacts/learnability_v2/learnability_v2_route.jsonl
LEARNABILITY_SELECTION_AUDIT_PATH=<RUN_DIR>/selection_audit.jsonl
LEARNABILITY_V2_T7_TASK_PATH=/root/agentic-gov/phase6/data/hard_instances_v1/hard_tasks_v1.jsonl
LEARNABILITY_V2_T7_MANIFEST_PATH=/root/autodl-tmp/agentic-gov-runs/s3_t7_hard_probe_20260715_143403/classification/training_manifest.jsonl
LEARNABILITY_REQUIRE_FULL_COVERAGE=1
LEARNABILITY_ALLOW_LEGACY_FALLBACK=0
LEARNABILITY_LEARNABLE_FRACTION=0.8
LEARNABILITY_EASY_CANARY_FRACTION=0.1
LEARNABILITY_CURRICULUM_BRIDGE_FRACTION=0.1
VARIANCE_AWARE_SAMPLING=1
LR=1e-5
LR_SCHEDULE=cosine_decay
LR_START=1e-5
LR_END=3e-6
KL_PENALTY_COEF=0.08
PHASE6_GRAD_GUARD_ENABLED=1
PHASE6_TRAIN_FUSE_ENABLED=1
PHASE6_FUSE_CALIBRATION_ENABLED=1
PHASE6_FUSE_CALIBRATION_STEPS=10
PHASE6_FUSE_FORMAT_FAILURE_THRESHOLD=0.05
PHASE6_FUSE_HARD_VIOLATION_THRESHOLD=0.05
PHASE6_FUSE_QUALITY_CONSECUTIVE_STEPS=2
ART_ROLLOUT_WEIGHTS_MODE=merged
SEED=20260609
```

All other operational defaults come from the synced launch scripts.

## Runtime evidence

Preserve for every outer step:

- selected task IDs, source, v2 bucket, effective probe K/success count/pass
  rate, and mean selected pass rate
- reward and strict-success metrics
- submitted, kept, all-fail dropped, all-pass dropped, mixed, and unknown group
  counts using the pre-filter submitted-group denominator
- selected and runtime pool composition
- format-failure and hard-violation rates
- fuse and grad-guard telemetry
- loss, grad norm, entropy, KL, LR, probability-ratio, and step wall time

The selection audit must contain exactly 120 rows for 15 steps x 8 groups and
must cover only runtime-eligible route tasks.

## Frozen acceptance

T4-R passes only if every condition is true:

1. Exactly 15/15 outer optimizer steps complete without OOM or fatal hang.
2. Corrected-denominator overall drop is strictly `< 0.10`.
3. All-fail drop is strictly `< 0.05`.
4. All-pass drop is reported separately and is not an acceptance failure.
5. For each step:
   `residual = strict_success - mean_selected_effective_probe_pass_rate`.
   - `mean residual(steps 11-15) > 0`
   - `mean residual(steps 11-15) >= mean residual(steps 1-5) - 0.02`
6. Every step reward is finite and `>= 0.35`.
7. Every-step format failure and hard violation are each `<= 0.05`; no quality
   fuse triggers.
8. Actual grad-guard skip event rate is `<= 0.02` over attempted gradient
   batches, each outer step has at most 4 actual skip events, and no fuse
   triggers.
9. Every actual skip event records `seq_len` and `assistant_tokens`.
10. Tier 0 grad guard, fuse, cosine LR `1e-5 -> 3e-6`, KL `0.08`, merged
    rollout weights, learnability-v2 route, stratified weights, and
    deterministic sampling remain active.
11. The run evidence, checkpoint lineage, history, compact checksums, released
    lease, idle GPUs, and no residual processes are complete.

Do not substitute the historical B1 reward-trend criteria for the frozen
T4-R residual criteria above. Do not count cumulative
`grad_guard/skipped_steps` telemetry as distinct skip events; count actual
`phase6_grad_guard_skip` events.

## Required outputs

Under the run directory:

- `task_packet.md`
- `config.env` without secrets
- `gpu_lease.json`
- `startup_status.md`
- `final_status.md`
- `b1r_report.json`
- `b1r_report.md`
- `run_report.json`
- `run_report.md`
- `handoff.json`
- `selection_audit.jsonl`
- exact launch command/environment
- durable ART history/checkpoint lineage paths

The report and handoff must include all frozen acceptance calculations,
per-step values, exact denominators, actual skip-event evidence, input/output
hashes, exact commands, wall time, and final process/GPU state.

Release the lease only after all run-owned process trees exit, durable history
and reports are written, and both GPUs have no run-owned process. Stop without
source changes on any prerequisite, hash, route, pool, checkpoint, K,
configuration, selection-audit, metric, fuse, or environment mismatch.
