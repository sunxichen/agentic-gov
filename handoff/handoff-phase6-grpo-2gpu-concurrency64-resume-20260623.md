# Handoff: Phase 6 GRPO — 2-GPU consolidation + concurrency 64, resume to 100→200

> Date: 2026-06-23
> Owner: CUDA-server agent (AutoDL, 3×48G available; we will use 2)
> Goal: relaunch Phase 6 full GRPO at higher throughput and lower cost — consolidate trainer+simulator onto one GPU, raise agent rollout concurrency to 64, **resume** the existing 15-step diagnostic run, advance to `TRAIN_STEPS=100` as an observation milestone, then extend to 200.

This doc only states what changes from the prior launch handoff. Do **not** re-derive the launch/monitor/auto-shutdown machinery — reuse it as-is from:

- `handoff/handoff-phase6-full-grpo-launch-monitor-autodl-20260622.md` (launch script, autoshutdown wrapper, data-disk layout, resume semantics, startup babysit, all unchanged)
- `phase6/runs/phase6_full_grpo_20260622_202357/morning_report.md` (last night's 15-step diagnostic results)
- `phase6/runs/phase6_full_grpo_20260622_202357/config.env` (exact config of the run we are resuming)
- `docs/experiment-notes/016-phase6-a7-monitoring-minloop-cuda-validation-and-grpo-readiness.md` §7 (adjudicator concurrency derivation via Little's Law)

---

## 0. Decisions already made (do not re-litigate)

1. **Resume, do not start fresh.** Changing rollout concurrency (throughput) and moving the simulator to another GPU (placement) do not alter training math: same `K=8` groups, same reward pipeline, same gradients. Resuming preserves the 10 effective updates and the warmed adjudicator cache (1327 entries). Same `RUN_DIR` / `ART_DIR` / `ART_MODEL_NAME` / `SEED` as the diagnostic run.
2. **Staged steps: 100 first, then 200.** Morning-report decision rule was green for 100, not unattended 200. `TRAIN_STEPS` is a ceiling on the global ART step, so 100→200 later is just a resume with a higher number, no restart cost.
3. **2-GPU topology: trainer+simulator share GPU0; agent inference keeps GPU1 to itself.** Trainer and simulator are phase-exclusive (trainer is idle ~during rollout; simulator is idle during the gradient step), so co-locating them costs almost nothing. Agent inference stays isolated because it is the throughput bottleneck and runs concurrently with the simulator during rollout.
4. **Agent rollout concurrency = 64**, not 128. A train step issues exactly `GROUPS_PER_STEP=8 × GROUP_SIZE_K=8 = 64` rollouts; 64 saturates the train step and anything above is wasted there. (Val issues `199 × group_size_k=1 = 199`; if you later want to squeeze val, try 96 and watch for vLLM waiting-queue logs — do not jump to 128.)
5. **Adjudicator concurrency stays 8.** Note 016 §7 derives C≈7 even under pessimistic p95 tail latency and a narrow window; last night ran C=8 with 0 failures / 0 timeouts / 0 JSON errors. Not the bottleneck.

---

## 1. Why this is safe on memory (GPU0 budget, 48G)

The simulator vLLM server starts **before** the trainer (`minloop_launcher.train()` → `build_simulator()` first), and vLLM reserves KV as a fraction of free memory at its launch time. So `SIM_GPU_UTIL` must be lowered or it will reserve almost the whole card before the trainer loads.

- Simulator: Qwen3-4B, `SIM_MAX_MODEL_LEN=4096` (finalized in note 015). At `SIM_GPU_UTIL=0.35` it reserves ~16–17G (≈8G weights + KV at 4096).
- Trainer: Qwen3-8B LoRA, observed ~19G last night.
- Total ≈ 36G of 48G, leaving headroom.

Agent inference on GPU1 is unchanged and keeps the full 48G. Note its sequences are bounded by `MAX_SEQ_LENGTH=8192` (finalized, note 017; note 010 recorded 4096 context overflow on multi-turn nonloan), **not** by `AGENT_MAX_TOKENS=1024` (that is the per-completion cap only). 64 concurrent 8192-token sequences is the relevant KV load to watch — if GPU1 approaches OOM, drop concurrency before touching `GROUP_SIZE_K`.

---

## 2. Exact resume command (the only changes vs. prior launch)

Reuse `scripts/phase6_full_grpo.sh` + `scripts/phase6_full_grpo_autoshutdown.sh` exactly as already on the server. Override only the env vars below at launch:

```bash
cd /root/agentic-gov

# --- resume the existing diagnostic run (same identity) ---
export RUN_NAME=phase6_full_grpo_20260622_202357
export DATA_ROOT=/root/autodl-tmp/agentic-gov-runs
export RUN_DIR=$DATA_ROOT/$RUN_NAME
export ART_DIR=$RUN_DIR/.art
# ART_MODEL_NAME / SEED must match config.env of the run being resumed:
export ART_MODEL_NAME=agent-grpo-fullrun-phase6_full_grpo_20260622_202357
export ART_PROJECT=agentic-gov-phase6-grpo
export SEED=20260609

# --- staged target: 100 first ---
export TRAIN_STEPS=100

# --- 2-GPU topology: trainer=GPU0, agent inference=GPU1, simulator co-located on GPU0 ---
export SIM_GPU_ID=0
export SIM_GPU_UTIL=0.35          # was 0.6 on 3-GPU; lowered so trainer fits on GPU0
# trainer_gpu_ids=(0,) / inference_gpu_ids=(1,) stay as-is in phase6/art/model_config.py — DO NOT change

# --- throughput knobs ---
export AGENT_MAX_CONCURRENT_REQUESTS=64   # was 24; covers all 64 train-step rollouts
export ADJUDICATOR_MAX_CONCURRENCY=8      # keep

# --- everything else inherits from config.env / script defaults ---
# GROUPS_PER_STEP=8 GROUP_SIZE_K=8 LR=1e-5
# VAL_INTERVAL_STEPS=10 VAL_GROUPS_PER_STEP=199 MAX_TRAIN_TASKS=1600
# MAX_TURNS=8 AGENT_MAX_TOKENS=1024 MAX_SEQ_LENGTH=8192 MAX_LORA_RANK=128
# SIM_MAX_MODEL_LEN=4096 NLI_DEVICE=cpu KL_PENALTY_COEF=0.04
# USE_ADJUDICATOR=1 ADJUDICATOR_MODEL=deepseek-v4-flash

mkdir -p "$RUN_DIR/logs"
nohup bash scripts/phase6_full_grpo_autoshutdown.sh \
  > "$RUN_DIR/logs/driver.resume.$(date +%Y%m%d_%H%M%S).log" 2>&1 &
echo $! | tee "$RUN_DIR/train.pid"
echo "$RUN_DIR"
```

> Resume sanity: `phase6.art.train_grpo` uses `await model.get_step()` as source of truth. With the same `ART_DIR` + `ART_MODEL_NAME`, it continues from the last global step (the diagnostic reached step 14, so it should pick up at 15). If `get_step()` returns 0 against a populated `ART_DIR`, **stop and investigate** — do not let it silently retrain from scratch over the existing run.

---

## 3. Startup babysit (delta from prior handoff)

Same procedure as §6 of the prior launch handoff, with one changed expectation:

- **GPU shape now (2 cards):**
  - GPU0: simulator (~16–17G) **+** trainer (~19G) ≈ ~36G peak, must stay < 48G.
  - GPU1: agent inference vLLM, ~45G.
  - GPU2: idle/unused.
- **First thing to confirm after both vLLM servers are up:** `nvidia-smi` shows GPU0 combined < ~40G with comfortable headroom. If GPU0 approaches OOM at trainer load, lower `SIM_GPU_UTIL` to 0.30 and relaunch (simulator reserves at its own startup, so this is the right knob).
- **Throughput check (the whole point of this run):** at concurrency 64, a 64-rollout train gather should beat last night's ~5.3 min/step. Watch GPU1 utilization during rollout — last night it sat ~40% at concurrency 24; we want it meaningfully higher. If GPU1 is still bubbly, the bottleneck is the rollout pipeline (agent↔sim turn latency), not concurrency — note it, do not keep raising concurrency past 64.
- **vLLM waiting-queue:** grep agent inference log for request queueing/`waiting` at concurrency 64; expected fine for 64, relevant only if val (199) is later pushed.

Reuse all fatal-string greps, metrics checks (`train/dynamic_filter/drop_rate`, `val/strict_success`, `val/hard_violation`, `loss/kl_policy_ref`, etc.), `startup_status.md`, and the auto-shutdown lifecycle from the prior handoff unchanged.

---

## 4. Watch items carried over from the 15-step diagnostic

From `morning_report.md` "Concerns to watch" — these are why we stage at 100 before 200:

1. Train `strict_success` declined 0.982→0.875 and `hard_violation` rose 0.018→0.031 over the last two train steps (val improved, so likely batch-difficulty variance, not policy degradation). Confirm it does not become a sustained downward trend by step ~30–50.
2. Step-14 loss spike (one sub-step loss=-3.74, grad_norm=2.22, entropy=1.37). Watch `loss/grad_norm` and `loss/entropy` for repeated spikes on harder batches; if grad_norm repeatedly blows up, consider gradient clipping / LR review before extending to 200.
3. `drop_rate` was 23% cumulative (< 0.5 threshold) — dynamic-filter / data-sampling concern from the original investigation is currently **not** triggering a sampler change. Keep tracking per-step `drop_rate`; only revisit the sampler if it trends toward >0.5.

KL stayed ~0 (max 0.004), so no drift concern at current `KL_PENALTY_COEF=0.04`.

---

## 5. Extend 100 → 200

When step 100 completes and §4 watch items are benign, resume the **same** run with `TRAIN_STEPS=200` (identical command, only that var changes). No new run, no cache reset.

---

## 6. Rollback / fallback

- GPU0 OOM that `SIM_GPU_UTIL=0.30` does not fix → fall back to the original 3-GPU topology (`SIM_GPU_ID=2`, `SIM_GPU_UTIL=0.6`) and keep only the concurrency bump (64). The 2-GPU consolidation is a cost optimization, not a correctness requirement; never trade a working run for it.
- GPU1 OOM at concurrency 64 → step concurrency down (48, then 32) before touching `GROUP_SIZE_K`.
- Adjudicator failure rate > 1% → `ADJUDICATOR_MAX_CONCURRENCY=3` per prior handoff §7.1 (not expected; last night was clean at 8).

---

## 7. Suggested skills for the next session

- **diagnosing-bugs / diagnose** — if GPU0 OOM, resume picks up at step 0, or throughput does not improve, run the reproduce→minimise→hypothesise loop rather than blindly tweaking env vars.
- **handoff** — write a fresh handoff after the 100-step milestone (or after extending to 200) capturing throughput numbers, GPU0 combined memory, final `drop_rate`/metric trends, and the new resume command.
- **ask-user** — before extending to 200 or before any sampler change, confirm with the user if the §4 watch items are ambiguous.

---

## 8. Acceptance checklist

- [ ] Resumed existing run (`get_step()` ≥ 15), not a fresh retrain over `ART_DIR`.
- [ ] GPU0 hosts trainer + simulator, combined < ~40G; GPU1 hosts agent inference; GPU2 idle.
- [ ] `AGENT_MAX_CONCURRENT_REQUESTS=64`, `ADJUDICATOR_MAX_CONCURRENCY=8`, `SIM_GPU_ID=0`, `SIM_GPU_UTIL=0.35`.
- [ ] `TRAIN_STEPS=100` for this launch.
- [ ] Train gather wall time < last night's 5.3 min/step; GPU1 rollout utilization recorded.
- [ ] No OOM / fatal traceback / opening leak / persistent adjudicator failure through step 0/1.
- [ ] `startup_status.md` updated; background train owns lifecycle; auto-shutdown enabled.
- [ ] User given concise status + the exact resume-to-200 command.
