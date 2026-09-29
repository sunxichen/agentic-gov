# Independent Expert Consult — P5-T4 Phase D GPU Topology and Merged Serving

**Date:** 2026-08-12  
**Scope:** read-only repository research and recommendation; no CUDA launch, training, provider call, implementation, commit, or push  
**Host evidence:** the relevant AutoDL host exposes **2 × NVIDIA GeForce RTX 4090, 49,140 MiB each**—that is the 48 GB class, not retail 24 GB cards (`phase6/artifacts/sr6_c0_range80_10step_mechanical_smoke/sr6c0_0724_070901/preflight/gpu_lease.json`).

## 1. Verdict

1. Use historical ART **dedicated mode**, not the T3b/Phase C dual-worker executor: `trainer_gpu_ids=[0]`, `inference_gpu_ids=[1]`.
2. Place the frozen simulator on **GPU0** with the trainer; reserve **GPU1** for agent rollout vLLM.
3. Default to `SIM_GPU_UTIL=0.30` and agent vLLM `gpu_memory_utilization=0.70` on this measured 2 × 49,140 MiB host.
4. Prefer CPU NLI for Phase D headroom; never place NLI on GPU0. GPU1 NLI is only a measured fallback.
5. Phase D **must set** `ART_ROLLOUT_WEIGHTS_MODE=merged`; this is both a T4 contract pin and the repo-supported cure for the observed ~6× non-zero-LoRA serving collapse.
6. Use the existing **hand-written strict rollout → drain → train → merged sync → next rollout** semantics.
7. Do not use stock `PipelineTrainer(k=0)` with merged serving unless an explicit no-in-flight-rollout drain/barrier is implemented and verified.
8. No manual merge-to-disk is required between steps; ART-native merged weight transfer is the intended serving path.
9. The current P5-T4 packet is **not CUDA-ready**: its launcher is preflight-only and its CPU train driver is not connected to `phase6/art/train_grpo.py`.

## 2. GPU map

### 2.1 Recommended 2-GPU Phase D map

| Process / resource | Placement | Memory/utilization recommendation | Basis and notes |
|---|---|---:|---|
| ART LoRA trainer (Unsloth/HF) | **GPU0** | Framework-managed; no separate vLLM utilization fraction | `phase6/art/model_config.py` defaults dedicated trainer to `(0,)`. It remains memory-resident but is compute-idle during rollout. |
| Frozen Qwen3-4B simulator vLLM | **GPU0** | `SIM_GPU_UTIL=0.30`; `SIM_MAX_MODEL_LEN=8192` for the prior long-turn 10-step surface | Historical 2-GPU consolidation explicitly colocates trainer + simulator. The promoted 2-GPU default is 0.30. The prior same-host 10-step smoke inherited this placement/default and completed. |
| ART policy/agent rollout vLLM | **GPU1** | `AGENT_VLLM_EXTRA_ENGINE_ARGS_JSON='{"gpu_memory_utilization":0.70}'`; `max_num_seqs=64` | Promoted 2-GPU default; isolates the throughput-critical rollout server. In merged mode vLLM serves full merged weights, not LoRA adapters. |
| NLI | **CPU preferred** | Batched HTTP service or in-process CPU; exact model snapshot/tree must remain JRA-bound | `docs/rl-rollout-throughput-survey.md` recommends CPU or a non-contending GPU and explicitly says not GPU0. CPU avoids taking GPU1 KV headroom. |
| LLM adjudicator | Remote API | No local GPU | `deepseek-v4-flash`, adjudicator on, fail-closed JRA. |
| GPU2 | Not present | — | The actual host has two cards. |

The host is not a 24 GB uncertainty case: repository preflight evidence reports **49,140 MiB per card**. Therefore the A6000/48 GB-era `SIM_GPU_UTIL=0.30` recommendation is materially more relevant than retail-4090 24 GB speculation. If the host is later replaced by true 24 GB cards, trainer+simulator colocation is **not repo-proven** and must be requalified rather than silently lowering the utilization fraction.

### 2.2 Why trainer + simulator on GPU0 is safe under strict GRPO

The historical strict timeline is phase-exclusive:

```text
rollout phase:
  GPU1 agent vLLM active
  GPU0 simulator active
  GPU0 trainer compute idle

train phase:
  all rollout groups drained
  simulator receives no requests / compute idle
  GPU0 trainer active
  GPU1 policy vLLM waits for the next merged weight version
```

This is the explicit rationale in `handoff/handoff-phase6-grpo-2gpu-concurrency64-resume-20260623.md` and is reproduced in `docs/rl-rollout-throughput-survey.md` §6. The simulator and trainer still coexist in memory, so the arrangement is phase-exclusive in **compute**, not in memory. The 48 GB historical budget used a low simulator reservation so trainer load could coexist.

Failure modes that invalidate this safety argument:

- **Async/concurrent eval:** an eval stage that uses the simulator while training is active makes simulator and trainer contend on GPU0.
- **Overprovisioned PipelineTrainer workers:** training can begin after one batch is ready while other old-policy episodes are still using the simulator.
- **No explicit drain/barrier:** merged synchronization can replace the sole served policy while an episode is still in flight.
- **NLI on GPU0:** NLI compute and memory contend with both simulator and trainer; repo guidance explicitly rejects this placement.
- **Background episode workers or probes:** any separately launched rollout/eval process breaks the assumed phase boundary.
- **Memory overcommit:** simulator startup reserves KV before trainer load. Even if compute phases do not overlap, an oversized `SIM_GPU_UTIL` can OOM the trainer.

### 2.3 Comparison with alternatives

| Layout | Verdict for Phase D | Reason |
|---|---|---|
| **2-GPU ART dedicated: trainer+sim GPU0, agent GPU1** | **Recommended** | Historical full-GRPO layout; same 48 GB-class host has already completed a merged 10-step GRPO smoke. |
| Legacy 3-GPU: trainer GPU0, agent GPU1, simulator GPU2 | Valid fallback when a third card exists | Better isolation and permits higher simulator utilization (historically about 0.6), but the current host has only two cards and Phase D does not require inventing GPU2. |
| T3b dual independent workers: each GPU runs a static agent+sim stack | **Do not use for training** | This is an episode-generation/probe topology. It has no ART trainer/inference separation and no single synchronized train-step policy lifecycle. |

## 3. Merged serving: mechanism, mandatory status, and safety

### 3.1 What `rollout_weights_mode="merged"` does

The repository's historical ART analysis states:

1. Training still uses a **LoRA trainable policy** on the trainer GPU.
2. After `backend.train(...)`, ART merges the updated LoRA delta into full rollout weights.
3. The merged full weights are transferred to the dedicated vLLM runtime through ART's weight-transfer path (historically verified as NCCL-backed).
4. The served model name/current full-weight image is advanced to the new step.
5. vLLM is launched without the ordinary `--enable-lora` serving path, bypassing the slow LoRA inference kernels.
6. The next strict rollout therefore uses the newly trained, merged policy.

The live configuration plumbing exists: `phase6/art/model_config.py` reads the singular env variable `ART_ROLLOUT_WEIGHTS_MODE`, validates `lora|merged`, and forwards it into ART's `InternalModelConfig`. The T4 Python contract constant is named `ART_ROLLOUTS_WEIGHTS_MODE` (plural `ROLLOUTS` in the constant name), but the actual runtime env is **singular**: `ART_ROLLOUT_WEIGHTS_MODE=merged`.

### 3.2 Why merged mode is mandatory for Phase D

There are two independent authorities:

- **Scientific/config authority:** `phase6/plan030_p5_t4_contract.py` freezes `art_rollout_weights_mode="merged"` together with K=8, 8 groups/step, cosine LR, and KL 0.08.
- **Performance evidence:** `handoff/handoff-phase6-lora-serving-cheap-fix-triage-20260702.md` measured about **1,511 gen tok/s** at zero-delta/startup versus **200–280 gen tok/s** after the LoRA became non-zero—approximately **6× slower**. The async triage saw an even worse 76–100 gen tok/s region. Prefix cache and request admission remained healthy, isolating non-zero LoRA serving as the dominant anomaly.

The prior repository-owned 10-step mechanical smoke completed with `rollout_weights_mode="merged"` on the same 2 × 49,140 MiB 4090 host (`phase6/artifacts/sr6_c0_range80_10step_mechanical_smoke/sr6c0_0724_070901/summary.json`). Therefore Phase D should fail closed if merged mode or ART weight update support is unavailable; it should not silently fall back to slow LoRA serving under the same receipt.

### 3.3 Strict loop versus PipelineTrainer

**Recommended:** retain the hand-written strict loop in `phase6/art/train_grpo.py`:

```text
collect all groups and rewards
→ filter/audit
→ backend.train
→ ART merged weight sync
→ next rollout step
```

`collect_train_groups(...)` fully awaits `art.gather_trajectory_groups(...)` before `backend.train(...)` is called. That provides the required drain boundary for single-version merged serving, provided no separate eval/worker is concurrently generating.

**Not safe by default:** stock `PipelineTrainer(max_steps_off_policy=0)` is not itself a global rollout drain. It can have completed enough groups to start training while other episodes remain in flight. Merged mode serves one full-weight version; after sync, an old model name/version can disappear before an unfinished multi-turn episode requests its next turn. Stale-discard logic cannot repair a half-finished trajectory.

PipelineTrainer k=0 is acceptable only if it gains an explicit barrier with all of the following:

1. stop admitting new rollout work;
2. wait for active episodes and adapter/model leases to reach zero;
3. verify simulator request activity is drained;
4. perform train + merged sync;
5. reopen rollout admission on the new policy.

That barrier removes meaningful rollout/train overlap, so it offers no topology advantage over the existing strict loop for this disposable smoke.

### 3.4 Is manual merge-to-disk required?

**No, not between train steps.** The accepted mechanism is ART-native in-memory/full-weight transfer. A shell loop that saves an adapter, runs a separate PEFT merge, writes a full checkpoint, restarts/reloads vLLM, and then begins the next rollout would duplicate framework functionality, add minutes and new failure surfaces, and is not the historical recommended path.

Manual/export merge may still be needed **after** a completed wave to create a portable standalone full-weight artifact, but that is checkpoint/export policy—not rollout serving between steps. The initial SFT seed is already the merged `merged_4b_ckpt720` checkpoint.

One known cleanup caveat remains: merged-mode NCCL communicator destruction can hang after successful training. The existing scripts distinguish training success from cleanup and use summary-first hard exit plus process-group cleanup. That behavior must be preserved and audited; it is not a reason to return to LoRA serving.

## 4. Code gap audit versus historical GRPO

### 4.1 P0 — must fix before any Phase D CUDA train

| P0 gap | Why it blocks Phase D |
|---|---|
| **No GPU train entrypoint** | `phase6/cuda-packets/P5-T4-GRPO/launch_p5_t4.sh` explicitly ends with `LAUNCH_AUTHORIZED_PREFLIGHT_ONLY` and “GPU train driver not yet implemented.” |
| **CPU T4 driver is not connected to ART training** | `phase6/plan030_p5_t4_train_driver.py` consumes the frozen schedule and models transactional begin/commit/resume, but explicitly does not edit or invoke `phase6/art/train_grpo.py`. |
| **Frozen T4 schedule is not the live GRPO sampler** | Historical `train_grpo.py` selects scenarios through its own sampler or the older Range-80 exact loader. Phase D must consume exactly the receipt-bound 10-step P5 prefix, preserve slot roles, and forbid the generic sampler from replacing it. |
| **Transactional step commit is not wrapped around the optimizer** | The T4 driver requires begin marker, optimizer result, exposure ledger, checkpoint tree hash, and atomic commit. The historical loop currently has no P5 transaction hook proving optimizer success and commit are reconciled. |
| **Absolute 500-step LR is not wired into the live loop** | `plan030_p5_t4_train_driver.lr_for_step()` correctly indexes 1–500. In contrast, historical `train_grpo.py` computes cosine progress using `train_config.train_steps`; with `TRAIN_STEPS=10`, it reaches `3e-6` by smoke end. The T4 contract intends step 10 to remain about `9.9944e-6` (only ~0.056% below start). Merely setting env vars is insufficient. |
| **P5 Reward-v3/JRA train gate is not connected** | Existing `minloop_launcher.py` has Range-80-specific Reward-v3 authorization tokens and loaders. P5 requires its own receipt/hash binding, JRA train attestation, exact NLI snapshot identity, adjudicator-on enforcement, and no silent fallback into gradients. |
| **Merged strict/drain semantics must be made explicit in the P5 entrypoint** | The launch must use the hand-written strict loop or an equivalent barrier. It must refuse stock PipelineTrainer merged mode and refuse concurrent eval/extra rollout workers. |
| **Real executed modules are not yet receipt-bound** | The current packet's executed-module list is CPU/runtime oriented and does not yet bind the actual ART train entrypoint, `phase6/art/train_grpo.py`, `phase6/art/model_config.py`, `phase6/art/minloop_launcher.py`, shell launcher, ART version, and vLLM weight-update capability that Phase D would execute. |
| **Durable checkpoint/resume rehearsal is incomplete** | Phase D acceptance calls for durable checkpoint 0010 and resume rehearsal. The live path must bind ART step, LoRA/optimizer state, schedule position, RNG, adjudicator cache, checkpoint tree, and T4 ledger; weights-only or optimizer-success-without-commit resume must fail closed. |
| **Exact 640-episode budget versus fuse probes is unresolved** | Base smoke is 10×8×8=640. An on-demand quality probe adds episodes. The receipt/driver must either authorize a separate probe ceiling or pause without exceeding 640; it cannot silently spend beyond the Phase D ceiling. |

### 4.2 P1 — configuration and receipt pins

- Pin `DEDICATED=1`, trainer GPU0, inference GPU1, `SIM_GPU_ID=0`, `SIM_GPU_UTIL=0.30`, and agent vLLM utilization 0.70.
- Pin `ART_ROLLOUT_WEIGHTS_MODE=merged`; reject unset, typoed, or `lora` values.
- Pin K=8, groups=8, concurrency=64, KL=0.08, seed 20260609, Reward-v3, JRA/adjudicator on, and fresh ckpt720.
- Pin the **absolute** LR step numbers used by the smoke, not merely `LR_START/LR_END` strings.
- Bind the measured host requirement as 2 × 48 GB-class GPUs and record pre/post GPU inventories.
- Set `VLLM_WORKER_MULTIPROC_METHOD=spawn` before any vLLM child creation; Phase C proved this avoids fork-after-CUDA failures.
- Bind NLI checker class, local snapshot/tree hash, threshold bundle, device/endpoint, and JRA canary results. CPU placement is preferred; if GPU1 is used, record the decision and memory telemetry.
- Bind the separate disposable run root/model identity and forbid formal-run resume from the smoke.
- Preserve merged cleanup policy: summary/checkpoint durability first, then process-group teardown and postflight “no compute apps” proof.

### 4.3 P2 — nice to have

- Record per-step merged sync duration and fail if it unexpectedly becomes minutes rather than seconds/low tens of seconds.
- Capture GPU0 peak memory after simulator and trainer are both resident; warn above roughly 40 GiB and fail before OOM.
- Capture agent vLLM generation throughput, KV usage, Running/Waiting requests, and prefix-cache hit rate after the first non-zero update.
- Add a documented 3-GPU fallback profile (`SIM_GPU_ID=2`, higher simulator utilization) without making it the 2-GPU default.
- Add a topology field to the T4 contract/receipt so later packet readers cannot confuse “implementation workers,” Phase C shards, and ART runtime GPUs.
- Add this consult to the packet's expert audit trail when the packet is next regenerated.

### 4.4 Does a current Phase D document wrongly require dual-shard training?

No current frozen T4 contract or task packet explicitly sets dual-shard training topology. `phase6/cuda-packets/P5-T4-GRPO/task_packet.md` limits “per shard” language to the Rule-15 Phase C smoke, and the launcher remains preflight-only. However, `phase6/handoff/p5_t4_handoff.md` says “任何新 launch 先 8-episode/shard,” which is ambiguous if copied forward. It should be scoped to **Phase B/C episode-path smoke only**. It is not evidence for the Phase D train layout.

### 4.5 Phase C: transfer versus do-not-copy

| Phase C evidence | Transfer to Phase D? | Recommendation |
|---|---:|---|
| Fresh pre-RL SFT `merged_4b_ckpt720` identity | **Yes** | Keep exactly; never start from C15-FWRP2. |
| Reward-v3 terminal-gated outcome binding | **Yes** | Keep exact config/binding hashes and fail closed. |
| JRA hybrid chain and adjudicator `deepseek-v4-flash` on | **Yes** | Use train-mode attestation and per-episode judge-infra guard. |
| Local NLI snapshot identity/path and frozen threshold bundle | **Yes** | Transfer identity and canary; placement may change to CPU. |
| `VLLM_WORKER_MULTIPROC_METHOD=spawn` | **Yes** | Set before vLLM child creation. |
| Canonical episode path, simulator identity, pair/reward artifact shape | **Yes** | Reuse the proven runtime semantics and audits. |
| Two independent `worker --shard 0|1` processes | **No** | Phase D has one ART policy lifecycle, one trainer, and one rollout server. |
| `CUDA_VISIBLE_DEVICES=<0|1>` making each worker see one complete local stack | **No** | ART dedicated mode needs trainer GPU0 and inference GPU1 visible under one coordinated backend. |
| Dual episode-ID partitions as the train scheduler | **No** | Training groups come from the frozen P5 step schedule: 8 groups × K8 per optimizer step. |
| Static no-LoRA ckpt720 serving throughout the run | **No** | It is valid only before training. After each optimizer update Phase D must serve ART-merged updated weights. |
| Probe `resume=True` pair persistence | **No, not as optimizer resume** | Keep persistence ideas, but T4 resume must reconcile optimizer/checkpoint/schedule/RNG/cache/ledger state transactionally. |

## 5. Phase D env skeleton

> **Not executable today.** This is the intended environment contract for the future P5 GPU train entrypoint. P0 integration above must land first. In particular, the live driver must override the legacy run-length-based LR calculation with `plan030_p5_t4_train_driver.lr_for_step()` on absolute steps 1–500.

```bash
# --- receipt-derived disposable identity ---
export MODE=train
export RUN_NAME="p5t4_d10_<receipt-short>_<utc>"
export RUN_DIR="/root/autodl-tmp/agentic-gov-runs/p5-t4/$RUN_NAME"
export ART_DIR="$RUN_DIR/.art"
export ART_MODEL_NAME="agent-grpo-$RUN_NAME"
export ART_PROJECT="agentic-gov-plan030-p5-t4"
export OUTPUT_PATH="$RUN_DIR/summary.json"

# --- exact Phase D shape: 10 × 8 × K8 = 640 base episodes ---
export TRAIN_STEPS=10
export GROUPS_PER_STEP=8
export GROUP_SIZE_K=8
export AGENT_MAX_CONCURRENT_REQUESTS=64
export MAX_TRAIN_TASKS=80              # exact T4 schedule prefix remains authority
export VAL_INTERVAL_STEPS=0
export MAX_VAL_TASKS=0
export SEED=20260609

# --- fresh policy + LoRA train, ART merged rollout serving ---
export MERGED_AGENT=/root/autodl-tmp/checkpoints/agent_sft/qwen3_4b_lora_r128/merged_4b_ckpt720
export INCLUDE_LORA_CONFIG=1
export LORA_RANK=128
export LORA_ALPHA=64
export MAX_LORA_RANK=128
export MAX_SEQ_LENGTH=8192
export ART_ROLLOUT_WEIGHTS_MODE=merged

# --- T4 optimizer pins ---
export LR=1e-5
export LR_SCHEDULE=cosine_decay
export LR_START=1e-5
export LR_END=3e-6
export KL_PENALTY_COEF=0.08
# REQUIRED DRIVER SEMANTIC:
#   use absolute T4 step 1..500; do NOT decay across local TRAIN_STEPS=10

# --- ART dedicated topology ---
export DEDICATED=1                    # model_config => trainer [0], inference [1]
export SIM_BACKEND=http
export SIM_GPU_ID=0
export SIM_GPU_UTIL=0.30
export SIM_MAX_MODEL_LEN=8192
export SIM_BASE=/root/autodl-tmp/models/modelscope/Qwen__Qwen3-4B
export SIM_TOKENIZER=/root/autodl-tmp/checkpoints/simulator_sft/qwen3_4b_lora_r64/checkpoint-2070
export SIM_LORA=/root/autodl-tmp/checkpoints/simulator_sft/qwen3_4b_lora_r64/checkpoint-2070
export AGENT_VLLM_EXTRA_ENGINE_ARGS_JSON='{"gpu_memory_utilization":0.70}'

# --- long-turn rollout surface used by prior successful 10-step smoke ---
export MAX_TURNS=15
export AGENT_TEMP=1.0
export AGENT_TOP_P=0.95
export AGENT_MAX_TOKENS=1024

# --- NLI: CPU preferred; keep exact snapshot/tree JRA-bound ---
export NLI_DEVICE=cpu
export START_NLI_SERVICE=1
export NLI_ENDPOINT=http://127.0.0.1:8097
export NLI_MICRO_BATCH_WINDOW_MS=5
export NLI_MAX_BATCH_PAIRS=128
export REWARD_MAX_CONCURRENCY=16

# --- Reward-v3 + remote adjudicator; P5-specific auth token must be implemented ---
export REWARD_FORMULA_VERSION=phase6_reward_v3_terminal_gated_outcome
export REWARD_V3_BINDING_ID=sr5-final-prepared-pool-k8-v3-r1
export REWARD_V3_CONFIG_SHA256=5482babb477eec3a03f5a97884bb1c49fed555a42bc195269ece0bfc9669aba9
export USE_ADJUDICATOR=1
export AGENTIC_GOV_ADJUDICATOR_MODEL=deepseek-v4-flash
export ADJUDICATOR_MAX_CONCURRENCY=8
export ADJUDICATOR_CACHE_PATH="$RUN_DIR/adjudicator_cache.json"
export PHASE6_REWARD_V3_RUNTIME_AUTHORIZATION="<receipt-bound-p5-t4-phase-d-token>"

# --- strict safety / process lifecycle ---
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export PHASE6_TRAIN_FUSE_ENABLED=1
export PHASE6_FUSE_CALIBRATION_ENABLED=1
export PHASE6_FUSE_CALIBRATION_STEPS=10
export PHASE6_GRAD_GUARD_ENABLED=1
export PHASE6_SKIP_ART_CLOSE_ON_SUCCESS=1
export PHASE6_MERGED_CLEANUP_GRACE_SECS=5

# --- explicitly forbidden for this topology ---
# no PipelineTrainer async/k=1
# no stock PipelineTrainer k=0 without drain/barrier
# no second independent agent+sim worker
# no NLI on GPU0
# no manual per-step disk merge/restart loop
```

`AGENT_MAX_CONCURRENT_REQUESTS=64` is correct because one submitted train gather is exactly `8 groups × K8 = 64` rollouts. Raising it above 64 cannot fill additional train work in the strict loop; it only increases queueing or, with asynchronous workers, risks violating trainer/simulator phase exclusivity.

The T4 authority for KL is **0.08**, not the older `scripts/phase6_full_grpo.sh` default 0.04. Likewise, the T4 authority for LR is absolute-step cosine `1e-5 → 3e-6` over 500 steps. For a disposable 10-step mechanical smoke this is intentionally almost flat: step 10 is approximately `9.9944e-6`. That is acceptable because Phase D validates execution, merged sync, checkpointing, barriers, JRA, and resume—not hyperparameter efficacy.

## 6. Open risks / owner decisions

1. **Owner launch gate remains closed.** This consult recommends a topology; it does not authorize CUDA or provider calls.
2. **P0 implementation choice:** use the existing hand-written strict GRPO loop as the Phase D runtime. A PipelineTrainer route adds a barrier requirement and no useful smoke benefit.
3. **NLI placement:** CPU is the recommended default. If throughput calibration shows CPU NLI is dominant, the owner may approve a measured GPU1 micro-batch fallback, but GPU0 remains forbidden and agent KV/throughput must be compared.
4. **Episode ceiling:** decide whether the Phase D receipt is exactly 640 with “probe means pause,” or 640 plus a separately bounded confirmation-probe reserve. Do not hide probe episodes inside the base count.
5. **Checkpoint form:** specify whether checkpoint 0010 durability means ART/LoRA+optimizer state only or also a separately exported merged full-weight artifact. The latter is not needed for next-step serving but may be desired for inspection.
6. **Cleanup semantics:** accept `TRAIN_COMPLETED` with `CLEANUP_DEGRADED_ART_CLOSE_SKIPPED` only when summary, ledger, and checkpoint hashes are durable and postflight proves all GPU processes were reaped.
7. **Memory gate:** although the same 48 GB host has prior successful evidence, the Phase D preflight should still record combined GPU0 residency and refuse if simulator+trainer approaches OOM. Do not promote 0.35 over the validated 0.30 without a reason.
8. **Documentation ambiguity:** amend the T4 handoff's “8-episode/shard” sentence to say Phase B/C only, preventing accidental use as the Phase D train topology.

## 7. Sources

Primary in-repository sources consulted:

- `research-proposal/expert-brief-p5-t4-phase-d-gpu-topology-and-merged-serving-20260812.md`
- `handoff/handoff-phase6-grpo-art-integration-20260609.md`
- `handoff/handoff-phase6-grpo-2gpu-concurrency64-resume-20260623.md`
- `docs/rl-rollout-throughput-survey.md`, especially §§4–6
- `handoff/handoff-phase6-cuda-2gpu-validated-launch-defaults-20260710.md`
- `handoff/handoff-phase6-lora-serving-cheap-fix-triage-20260702.md`
- `handoff/handoff-phase6-strict-merged-serving-smoke-20260707.md`
- `handoff/handoff-phase6-rl-effectiveness-recovery-tier0-tier1-tier2-20260707.md`, especially §7
- `docs/experiment-notes/025-phase6-strict-4b-async-k1-and-merged-serving-semantics-20260707.md`
- `phase6/art/model_config.py`
- `phase6/art/minloop_launcher.py`
- `phase6/art/train_grpo.py`
- `phase6/art/tier0_stability.py`
- `scripts/phase6_full_grpo.sh`
- `scripts/launch_phase6_strict_4b_baseline.sh`
- `phase6/cuda-packets/SR6-C0-RANGE80-10STEP-SMOKE/launch_sr6_c0_range80_10step.sh`
- `phase6/cuda-packets/SR6-C0-C15-RANGE80-FORMAL/launch_formal_c0_c15.sh`
- `phase6/artifacts/sr6_c0_range80_10step_mechanical_smoke/sr6c0_0724_070901/summary.json`
- `phase6/artifacts/sr6_c0_range80_10step_mechanical_smoke/sr6c0_0724_070901/preflight/gpu_lease.json`
- `phase6/plan030_p5_t4_contract.py`
- `phase6/plan030_p5_t4_train_driver.py`
- `phase6/cuda-packets/P5-T4-GRPO/launch_p5_t4.sh`
- `phase6/cuda-packets/P5-T4-GRPO/task_packet.md`
- `research-proposal/expert-consult-p5-t4-planning-20260812.md`
- `phase6/handoff/p5_t4_handoff.md`
- `phase6/handoff/p5_t3b_w9_probe_report.md`
- `phase6/handoff/p5_t3b_w10_wave1_report.md`
- `phase6/handoff/p5_t3b_jra_spec.md`
- `src/agentic_gov/verifier/nli.py`
