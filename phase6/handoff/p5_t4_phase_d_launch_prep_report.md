# P5-T4 Phase D Launch Prep Report — historical ART dedicated stack

> Date: 2026-08-12/13
> Worker branch: `sunxichen/p5t4-phase-d-launch`
> Expert consult landed: `research-proposal/expert-consult-p5-t4-phase-d-gpu-topology-merged-serving-20260812.md`
> (also `expert-brief-p5-t4-phase-d-gpu-topology-and-merged-serving-20260812.md`)

Status: **launch PREP done; train NOT executed.** All gates, the exact 640-rollout
surface, and the historical ART train invocation are wired and CPU-verified
locally + host-tested (SSH, imports, preflight, dry-run). The 10-step GRPO smoke
has **not** run and must not run until orchestrator `AUTHORIZE_PHASE_D_TRAIN`.

## 1. Topology (owner + expert confirmed)

```text
P5-T4 Phase D — 2x RTX 4090 (49,140 MiB each)

GPU0: ART LoRA trainer (trainer_gpu_ids=[0]) + frozen Qwen3-4B simulator vLLM
      (SIM_GPU_ID=0, SIM_GPU_UTIL=0.30, SIM_MAX_MODEL_LEN=8192)
GPU1: ART agent rollout vLLM only (inference_gpu_ids=[1],
      AGENT_VLLM_EXTRA_ENGINE_ARGS_JSON='{"gpu_memory_utilization":0.70}',
      max_num_seqs=64)
CPU:  batched NLI service (NLI_DEVICE=cpu, START_NLI_SERVICE=1) — never GPU0
API:  adjudicator deepseek-v4-flash (JRA hybrid, fail-closed)
```

- `ART_ROLLOUT_WEIGHTS_MODE=merged` **mandatory** (runtime env is singular
  `ROLLOUT`; T4 contract constant is plural `ART_ROLLOUTS_WEIGHTS_MODE` —
  mapping is explicit in `phase6/plan030_p5_t4_phase_d.phase_d_env()`).
- Strict hand-written loop in `train_grpo.py` (collect all groups → train →
  ART merged weight-transfer → next). No stock PipelineTrainer, no T3b
  dual-worker probe layout (Phase C topology is NOT the Phase D train layout).
- Merged-mode NCCL cleanup policy preserved: `PHASE6_SKIP_ART_CLOSE_ON_SUCCESS=1`
  + summary-first hard exit in `minloop_launcher`.

## 2. What was built (this branch)

| Piece | Path | Notes |
|---|---|---|
| Phase D adapter (CPU) | `phase6/plan030_p5_t4_phase_d.py` | builds exact manifest from frozen schedule steps 1..10 + membership; loader; runtime-gate mirror; env single source; CLI |
| Exact manifest pin | `freeze_id=p5-t4-phase-d-manifest-v1` · sha `3b912564…` | deterministic; rebuild drift fails closed |
| minloop v3 gate extension | `phase6/art/minloop_launcher.py` | additive `t4_phase_d` mode; SR6 smoke/formal unchanged; T4-only token |
| train_grpo wiring | `phase6/art/train_grpo.py` | `t4_phase_d` manifest branch + **absolute-step LR** via `lr_for_step(step+1)` |
| Phase D launcher | `phase6/cuda-packets/P5-T4-GRPO/launch_p5_t4_phase_d.sh` | L1 receipt+dual-env → L2 receipt content `phase_D_grpo_10step_smoke=true` → L3 `--execute-train` + `PLAN030_P5_T4_PHASE_D_EXECUTE=1` |
| Sync modes | `phase6/cuda-packets/P5-T4-GRPO/sync_and_preflight.sh` | `--remote-phase-d-preflight` / `--remote-phase-d-launch` |
| Executed module manifest | 53 files (was 29) | now binds the ART train path + adapter + launcher shells |
| Packet docs | `task_packet.md` | topology diagram + Phase D env skeleton + gates |
| Tests | `tests/unit/test_plan030_p5_t4_phase_d.py` | 25 CPU tests; T4 suite 120 green |

## 3. P0 expert gaps — done vs remaining

| # | Expert P0 gap | Status |
|---|---|---|
| 1 | GPU train entrypoint (launcher no longer preflight-only for authorized Phase D) | **DONE** (`launch_p5_t4_phase_d.sh`, gated dry-run/execute) |
| 2 | T4 schedule/driver connected to `train_grpo.py` | **DONE** (thin adapter; exact manifest path `t4_phase_d`) |
| 3 | Frozen 10-step prefix drives groups (not generic sampler) | **DONE** (manifest = schedule steps 1..10 × 8 slots; cyclic mapping step N → schedule N+1 verified in tests) |
| 4 | Absolute LR 1..500 (`lr_for_step`), not cosine over TRAIN_STEPS=10 | **DONE** (`_absolute_step_lr`; step 10 ≈ 9.9944e-6, test-pinned) |
| 5 | Receipt + dual env gates + executed digests incl. ART modules | **DONE** (manifest 53 modules; receipt binding verified; note: old B/C receipts are superseded — see §5) |
| 6 | `VLLM_WORKER_MULTIPROC_METHOD=spawn` | **DONE** (env skeleton) |
| 7 | Exact 640 budget; probe ceiling explicit | **DONE** (`PHASE6_FUSE_PROBE_ENABLED=0` → "probe means pause"; 10×8×8=640 exact) |
| 8 | Checkpoint/resume transactional story documented | **PARTIAL** — CPU driver has begin/commit/resume; live ART-step↔ledger reconciliation is E-wave work (TODO) |
| 9 | Merged NCCL cleanup policy preserved | **DONE** (summary-first hard exit + process-group cleanup) |

## 4. Shape + pins (single source `phase6.plan030_p5_t4_phase_d.phase_d_env()`)

`TRAIN_STEPS=10 GROUPS_PER_STEP=8 GROUP_SIZE_K=8 → 640 base rollouts`.
`MERGED_AGENT=/root/autodl-tmp/checkpoints/agent_sft/qwen3_4b_lora_r128/merged_4b_ckpt720`
(pre-RL SFT only; never C15-FWRP2). `KL_PENALTY_COEF=0.08`, `LR_SCHEDULE=cosine_decay`
`LR_START=1e-5 LR_END=3e-6` absolute, `SEED=20260609`, `ART_ROLLOUT_WEIGHTS_MODE=merged`,
`DEDICATED=1`, `SIM_GPU_ID=0`, `SIM_GPU_UTIL=0.30`, `SIM_MAX_MODEL_LEN=8192`,
`MAX_TURNS=15`, `AGENT_MAX_CONCURRENT_REQUESTS=64`, `REWARD_FORMULA_VERSION=phase6_reward_v3_terminal_gated_outcome`
(+ binding `sr5-final-prepared-pool-k8-v3-r1`, config sha `5482babb…`,
`PHASE6_REWARD_V3_RUNTIME_AUTHORIZATION=p5-t4-phase-d-disposable-10step-v1`),
adjudicator `deepseek-v4-flash` on, NLI CPU, fuse calibration 10 + grad guard on.

Run root (Rule 3): `/root/autodl-tmp/agentic-gov-runs/p5-t4/<receipt12>-<UTC>`.
Run identity: `RUN_NAME=<leaf>`, `ART_MODEL_NAME=agent-grpo-p5t4d-<leaf>`,
`ART_PROJECT=agentic-gov-plan030-p5-t4`.

## 5. Gates + how to invoke

```bash
export OWNER_RECEIPT=/path/to/owner_phase_D_receipt.json
export OWNER_RECEIPT_SHA256=<64hex>          # binds NEW manifest (53 modules)
export PLAN030_P5_T4_OWNER_APPROVAL=1
export PLAN030_P5_T4_LAUNCH_APPROVAL=1

# 1) sync exact commit to host
bash phase6/cuda-packets/P5-T4-GRPO/sync_and_preflight.sh --sync-only

# 2) host dry run (no CUDA): builds manifest, verifies gate, GPU idle proof
bash phase6/cuda-packets/P5-T4-GRPO/sync_and_preflight.sh \
  --remote-phase-d-preflight --i-have-owner-approval

# 3) execute — ONLY after orchestrator AUTHORIZE_PHASE_D_TRAIN
export PLAN030_P5_T4_PHASE_D_EXECUTE=1
bash phase6/cuda-packets/P5-T4-GRPO/sync_and_preflight.sh \
  --remote-phase-d-launch --i-have-owner-approval --i-have-owner-launch-approval
```

The Phase D receipt must carry `authorization_boundaries.phase_D_grpo_10step_smoke=true`
(launcher Layer-2 check) and be signed against the **new** executed-module
manifest (`manifest_sha256=a91355020008…`, 53 modules). The old Phase B/C
receipts (`owner_smoke_authorization_receipt.json`,
`owner_t4_episode_path_smoke_receipt.json`) bind the old 29-module manifest and
will **fail re-verification** after this change — Phase C evidence artifacts are
unaffected; do not reuse those receipts for Phase D.

## 6. What was host-tested (no training)

- SSH `autodl_digitalcnzz` → hostname `autodl-container-97da5x9ggp-052a8ea1`;
  2× RTX 4090 49,140 MiB idle (0% / 0 MiB).
- ART + T4 stack imports with `vllm_runtime/.venv/bin/python`
  (`art`, `phase6.art.minloop_launcher`, `train_grpo`, `model_config`,
  `plan030_p5_t4_preflight`, `plan030_p5_t4_train_driver`) — PASS; torch sees 2 devices.
- T4 CPU preflight `check` → PASS at remote `07bcf39`.
- Model paths present: `merged_4b_ckpt720`, `Qwen__Qwen3-4B`,
  `simulator_sft/.../checkpoint-2070`, MoritzLaurer mDeBERTa NLI snapshot.
- Launcher refusal paths (missing env / missing flag) → `NOT_AUTHORIZED` exit 2.
- (Host dry-run executed after commit + sync — see §7.)

## 7. Host dry-run result (this branch) — PASS

Executed on the host via `sync_and_preflight.sh --remote-phase-d-preflight` with a
test-only receipt (`/tmp/p5t4-phase-d-test-receipt.json`, marked
`TEST_ONLY_..._NOT_FOR_EXECUTE`). Ran at `3d5dc22` and re-verified at the final
commit `71bd313` (receipt regenerated against the new manifest each time):

```text
phase_D_grpo_10step_smoke=1 (receipt-bound) phase=D
preflight: PASS (53 modules; receipt bound to c1f5296f.. at 71bd313)
manifest:  built on host, sha 3b912564.. == pinned (cross-machine deterministic)
GPU idle:  0/0 MiB, 0/0% (lease written)
PHASE_D_READY
run_root=/root/autodl-tmp/agentic-gov-runs/p5-t4/<receipt12>-<UTC>  (e.g.
          87370bbabca0-20260812T134427Z at 3d5dc22;
          bbc28b5f5f71-20260812T134637Z at 71bd313)
shape=TRAIN_STEPS=10 GROUPS_PER_STEP=8 GROUP_SIZE_K=8 -> 640 base rollouts
```

Execute gate proof: `--execute-train` without `PLAN030_P5_T4_PHASE_D_EXECUTE=1`
→ `NOT_AUTHORIZED` exit 2, fail-fast before any run-root/GPU work (verified
locally and on host). No training was executed.

## 8. Remaining gates / TODOs (expert deltas)

- **AUTHORIZE_PHASE_D_TRAIN** (orchestrator) → then `--remote-phase-d-launch`.
- Real Phase D owner receipt (phase D content + new manifest sha) — test-only
  receipt used for dry-run is `/tmp/p5t4-phase-d-test-receipt.json`, clearly
  marked `TEST_ONLY_..._NOT_FOR_EXECUTE`; it must never reach `--execute-train`.
- **TODO (E-wave):** wire the T4 train driver's begin/commit ledger to the live
  ART step (optimizer-success-without-commit must fail closed); durable
  checkpoint-0010 export decision (LoRA+optimizer vs merged full weights).
- **TODO (E-wave):** resume rehearsal on the Phase D checkpoint; R2/futility
  monitors are CPU-ready (`plan030_p5_t4_monitor.py`).
- **TODO (expert):** P2 items — merged sync duration telemetry, GPU0 peak-memory
  gate (>40 GiB warn / OOM fail), per-step rollout throughput/KV capture,
  3-GPU fallback profile, topology field in contract/receipt.
- Old B/C receipts superseded (manifest grew 29→53) — orchestrator/owner aware.
