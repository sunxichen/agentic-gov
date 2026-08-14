# PLAN030 P5-T4 — Long-Horizon GRPO GPU-E Request Packet

**Status (2026-08-14):** Phase A–D + E1 + step-100 look **done**. This packet is the T4
train/eval contract; it does **not** authorize E2. Current gate:
`phase6/handoff/p5_t4_handoff_look100_complete_to_e2_20260814.md`.

**Status (as frozen 2026-08-12):** CPU packet frozen + Phase A–C done. `execution_authorized=false` until an
exact owner GPU-E receipt binds this packet self-hash and a phase ceiling.
**Phase D (disposable 10-step GRPO smoke) launch prep is wired** in
`launch_p5_t4_phase_d.sh` (gated; dry-run/execute split). The CPU-wave launcher
`launch_p5_t4.sh` remains preflight-only.

**Does not authorize:** CUDA, model load, GRPO training, provider calls, T5
holdout, commit, or push — unless the Phase D receipt + dual env gates + phase-D
execute gate are all present.

## Phase D GPU topology (historical ART dedicated — NOT dual-worker probe)

```text
                 P5-T4 Phase D — 2x RTX 4090 (49,140 MiB each)

   GPU 0                                  GPU 1
   +----------------------------------+   +----------------------------------+
   | ART LoRA trainer (unsloth/HF)    |   | ART agent rollout vLLM only       |
   |   trainer_gpu_ids=[0]            |   |   inference_gpu_ids=[1]           |
   |                                  |   |   gpu_memory_utilization=0.70     |
   | Frozen Qwen3-4B simulator vLLM   |   |   max_num_seqs=64                |
   |   SIM_GPU_ID=0, SIM_GPU_UTIL=0.30|   |   (merged full weights, no LoRA)  |
   +----------------------------------+   +----------------------------------+

   CPU: batched NLI service (NLI_DEVICE=cpu, never GPU0; GPU1 only as a
        measured fallback with documented contention risk)
   Remote API: adjudicator deepseek-v4-flash (JRA hybrid, fail-closed)
```

Phase-exclusive timeline (rollout: GPU0 sim + GPU1 agent; train: all groups

drained → ART merges LoRA → weight-transfer to GPU1 → next rollout).
`ART_ROLLOUT_WEIGHTS_MODE=merged` is **mandatory** (T4 contract + ~6x LoRA
serving collapse evidence). Strict hand-written loop in `phase6/art/train_grpo.py`
— no stock PipelineTrainer, no second independent agent+sim worker.

Phase C (Rule-15 episode path smoke) used the T3b **dual-shard probe** topology;
that is **not** the Phase D train layout. See
`research-proposal/expert-consult-p5-t4-phase-d-gpu-topology-merged-serving-20260812.md`.

## Frozen identities

| Pin | Value |
|---|---|
| Contract | `plan030_p5_t4_contract_v1` (`phase6/data/plan030_p5_t4_contract_v1/contract.json`) |
| Request packet | `phase6/data/plan030_p5_t4_packet_v1/request_packet.json` |
| Schedule | `phase6/data/plan030_p5_t4_schedule_v1/` (500 steps × 8 groups) |
| Membership | tasks sha `8fbc21c1…` · manifest self `576ed447…` |
| Start | pre-RL SFT **ckpt720** only (never C15-FWRP2) |
| Reward | `5482babb…` / v3 terminal-gated |
| Judge | JRA hybrid, adjudicator **on** (deepseek-v4-flash) |
| Shape | K=8, 8 groups/step, 500-step anchor, **32,000** base rollouts (+1,600 optional reserve) |
| Hypers | LR cosine 1e-5→3e-6 absolute step; KL 0.08; seed root 20260609 |

Recompute digests with:

```bash
uv run python -m phase6.plan030_p5_t4_packet verify
```

## Expert audit trail (full text in-repo)

1. `research-proposal/expert-consult-p5-t4-planning-20260812.md`
2. `research-proposal/expert-consult-p5-t4-r2-scheme-20260812.md`
3. `research-proposal/expert-consult-p5-t4-nonr2-hardstops-20260812.md`

## Hard-stop short list (owner-adopted)

See contract `hard_stop_registry`. Summary:

- **AUTO HARD-STOP:** identity/JRA/receipt break; silent judge fallback into gradient; NaN/Inf; split contamination; simulator opening leak; schedule/anchor mismatch; budget ceiling.
- **HARD PAUSE + OWNER:** R2 `U99 < −5pp` same terminal ×2 consecutive full-300 looks; futility@200; quality probe L99>5%; judge infra burst/sustained; R3/R4 confirmed fails; rare-cell replacement exhaustion; `prob_ratio_max>4`.
- **Not hard:** Finish −1.64 point estimate; train-batch 5% format one-shot; cell n=25 R2; entropy alone.
- **Formal science:** T5/T6 only.

## Phase ladder (receipt-gated)
| Phase | Scope | Episodes |
|---|---|---:|
| A | CPU packet (this freeze) | 0 |
| B | Env exploration | ≤16 |
| C | Rule-15 episode-path smoke | ≤64 |
| D | Disposable 10-step GRPO smoke | 640 |
| E1–E5 | 100-step waves to 500 | 6,400 each |
| F | Candidate freeze | 0 |

## Modules

| Role | Module |
|---|---|
| Contract | `phase6.plan030_p5_t4_contract` |
| Schedule | `phase6.plan030_p5_t4_schedule` |
| Packet | `phase6.plan030_p5_t4_packet` |
| Train driver (CPU) | `phase6.plan030_p5_t4_train_driver` |
| Monitor (CPU) | `phase6.plan030_p5_t4_monitor` |
| Preflight | `phase6.plan030_p5_t4_preflight` |
| Phase D adapter (CPU) | `phase6.plan030_p5_t4_phase_d` |
| Evidence | `phase6/artifacts/plan030_p5_t4_*_evidence/` |
| Sync | `phase6/cuda-packets/P5-T4-GRPO/sync_and_preflight.sh` |
| CPU-wave launcher | `phase6/cuda-packets/P5-T4-GRPO/launch_p5_t4.sh` (preflight-only) |
| Phase D launcher | `phase6/cuda-packets/P5-T4-GRPO/launch_p5_t4_phase_d.sh` (gated; dry-run / execute) |
| Historical ART train path | `phase6.art.minloop_launcher` (`MODE=train`) → `phase6.art.train_grpo` |

## Phase D launch (disposable 10-step GRPO smoke)

### Shape and pins (single source: `phase6.plan030_p5_t4_phase_d.phase_d_env`)

| Pin | Value |
|---|---|
| Shape | `TRAIN_STEPS=10` · `GROUPS_PER_STEP=8` · `GROUP_SIZE_K=8` → **640 base rollouts** |
| Surface | frozen T4 schedule prefix steps 1..10 (80 groups) via `phase_d_exact_manifest.jsonl` |
| Manifest sha | `3b912564…` (`freeze_id=p5-t4-phase-d-manifest-v1`; rebuild drift fails closed) |
| Start | pre-RL SFT `merged_4b_ckpt720` (never C15-FWRP2) |
| Serving | `ART_ROLLOUT_WEIGHTS_MODE=merged` (mandatory) |
| Topology | `DEDICATED=1` → trainer GPU0 / inference GPU1; `SIM_GPU_ID=0`, `SIM_GPU_UTIL=0.30`, agent vLLM `0.70` |
| NLI | CPU (`NLI_DEVICE=cpu`, `START_NLI_SERVICE=1`); never GPU0 |
| Judge | JRA hybrid, adjudicator `deepseek-v4-flash` on |
| Hypers | `LR_SCHEDULE=cosine_decay` `1e-5→3e-6` **absolute 1..500** (step 10 ≈ 9.9944e-6), `KL_PENALTY_COEF=0.08`, seed 20260609 |
| Ops | `VLLM_WORKER_MULTIPROC_METHOD=spawn`; `AGENT_MAX_CONCURRENT_REQUESTS=64`; `MAX_TURNS=15`; fuse calibration 10; grad guard on |
| Budget | exact 640; `PHASE6_FUSE_PROBE_ENABLED=0` (probe means pause — no hidden episodes) |
| Cleanup | merged NCCL summary-first hard exit (`PHASE6_SKIP_ART_CLOSE_ON_SUCCESS=1`) |

### Gates (fail closed)

1. L1: `--i-have-owner-approval` + `PLAN030_P5_T4_OWNER_APPROVAL=1` +
   `PLAN030_P5_T4_LAUNCH_APPROVAL=1` + `OWNER_RECEIPT`/`OWNER_RECEIPT_SHA256`.
2. L2: receipt content `authorization_boundaries.phase_D_grpo_10step_smoke == true`
   and the receipt binds the packet self-hash + executed-module manifest
   (CPU preflight verify).
3. L3: `--execute-train` additionally requires `PLAN030_P5_T4_PHASE_D_EXECUTE=1`
   (orchestrator `AUTHORIZE_PHASE_D_TRAIN`).

Default (`--dry-run`): full CPU dry preflight → `PHASE_D_READY` + resolved env,
no CUDA. `--execute-train`: `exec scripts/phase6_full_grpo.sh` (historical path).

### Invocation

```bash
# sync exact commit + CPU preflight (reuses sync_and_preflight.sh --sync-only)
export OWNER_RECEIPT=... OWNER_RECEIPT_SHA256=...
bash phase6/cuda-packets/P5-T4-GRPO/sync_and_preflight.sh --sync-only

# dry run on host (no CUDA, no train)
ssh autodl_digitalcnzz 'cd <repo> && PLAN030_P5_T4_OWNER_APPROVAL=1 PLAN030_P5_T4_LAUNCH_APPROVAL=1 \
  OWNER_RECEIPT=... OWNER_RECEIPT_SHA256=... \
  bash phase6/cuda-packets/P5-T4-GRPO/launch_p5_t4_phase_d.sh --i-have-owner-approval --dry-run'

# execute (ONLY after AUTHORIZE_PHASE_D_TRAIN; 640 disposable rollouts)
# ... same env + PLAN030_P5_T4_PHASE_D_EXECUTE=1 ... --execute-train
```

Live GPU GRPO still requires owner dual-env gates + receipt + phase-D execute
gate. The CPU-wave launcher remains preflight-only.

## Preflight / executed modules (Rule 2)

### Executed module set (explicit, no globs)

**53** files in `P5_T4_EXECUTED_MODULE_RELS` (regenerate with `write-manifest`):

- T4 CPU stack (contract / schedule / packet / train_driver / monitor / preflight,
  receipt binding, p3t6 common);
- runtime enforcement (p2 corrected identity/membership/receipt/runtime);
- Phase D adapter + historical ART train path (`phase6/art/*`: minloop_launcher,
  train_grpo, model_config, sim_server, rollout, rl_task_pool, scenario_sampler,
  tier0_stability, adjudicator_telemetry, monitoring, stage_timing,
  learnability_pool(_v2)); SR6 exact-manifest loader + task corpus; live
  adjudicator/cache modules; the two launcher shells.

- T4 CPU stack: `plan030_p5_t4_contract` / `_schedule` / `_packet` /
  `_train_driver` / `_monitor` / `_preflight`, `plan030_receipt_binding`,
  `plan030_p3_t6_common`;
- runtime enforcement: `plan030_p2_corrected_identity|membership|receipt|runtime`;
- shared runtime train path: `src/agentic_gov/runtime/*` (10),
  `src/agentic_gov/reward/*` (3), `sandbox/__init__.py`, `schemas/task.py`,
  `task_types/registry.py`, `verifier/nli.py`.

Any code change requires regenerating the manifest before owner receipt binding.

### CLI

```bash
uv run python -m phase6.plan030_p5_t4_preflight check        # all CPU checks, exit 0
uv run python -m phase6.plan030_p5_t4_preflight write-manifest
uv run python -m phase6.plan030_p5_t4_preflight verify       # + manifest vs working tree
uv run python -m phase6.plan030_p5_t4_preflight verify \
  --owner-receipt R.json --owner-receipt-sha256 <64hex>      # launch-path gate
```

Exit codes: 0 pass; 1 failed preflight; 2 `NOT_AUTHORIZED` (launch refused).

### Preflight checks (all CPU)

1. request packet `self_sha256` recompute + frozen contract/schedule pins;
2. contract + schedule verify via `plan030_p5_t4_contract`/`_schedule`;
3. membership sha pins: tasks.jsonl, membership manifest `self_sha256`
   (recomputed canonical body), classification_merged.jsonl, b4 report;
4. `execution_authorized` must stay `false` in the packet; every launch path
   requires an owner receipt file + SHA-256 match that binds the packet
   self hash, the executed module manifest, and the run-root prefix;
5. Rule 3: packet `run_root_prefix` must equal
   `/root/autodl-tmp/agentic-gov-runs/p5-t4` (absolute, no `..`, under
   autodl-tmp, no symlink component when present);
6. smoke ceilings: `smoke_episodes_per_shard_max <= 8`; phase C
   (rule15_episode_path_smoke) `episodes_max <= 64`.

### Owner receipt schema (expected by preflight, fail-closed)

Fields a P5-T4 owner receipt must bind before any launch path proceeds:
`schema_version`, `task_id` (`P5-T4`), `packet_id`, `packet_self_sha256`,
`phase`, `implementation_commit` (40-hex), `execution_authorized=true`,
`run_root_prefix` (exactly the contract prefix),
`executed_module_manifest_sha256` + `executed_module_digests` (must match the
working tree). No real receipt exists yet — the launcher refuses without one.

### Launcher gates (`launch_p5_t4.sh`)

- Default: prints `NOT_AUTHORIZED` and exits 2.
- Requires `PLAN030_P5_T4_OWNER_APPROVAL=1` **and**
  `PLAN030_P5_T4_LAUNCH_APPROVAL=1` **and** `--i-have-owner-approval` **and**
  `OWNER_RECEIPT`/`OWNER_RECEIPT_SHA256`.
- Still refuses (exit 2) when the receipt is missing, not a regular file, or
  its SHA-256 does not match, or receipt binding / CPU preflight fails.
- Fully authorized path exits 0 with `LAUNCH_AUTHORIZED_PREFLIGHT_ONLY` and
a Rule-3 resolved run root; no CUDA/training is executed in this CPU wave.

### Recompute digests

```bash
uv run python -m phase6.plan030_p5_t4_packet verify
uv run python -m phase6.plan030_p5_t4_preflight write-manifest
```
