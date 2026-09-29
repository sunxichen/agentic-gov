# Expert brief — P5-T4 Phase D GPU topology + merged serving (2026-08-12)

**Role:** independent expert consult (read-only research + recommendation).  
**Owner decision context:** Phase C Rule15 episode-path smoke is PASS (T3b dual-worker probe path). Phase D is **disposable 10-step GRPO**, and must **not** inherit Phase C / T3b dual-shard probe topology as the train layout.

**Ask:** research and recommend the correct Phase D launch topology and weight-serving mode, grounded in **historical Phase 6 GRPO / OpenPipe ART configs**, not in the T3b probe executor.

---

## 1. Owner corrections (authoritative intent)

1. Phase D should be determined primarily from **prior GRPO configuration**, not from T3b / Phase C dual-GPU episode workers.
2. OpenPipe/ART constraint: **dedicated mode** for agent train vs agent rollout GPUs.
3. Historical 2-GPU layout the owner remembers:
   - **GPU0:** simulator + agent **train** (trainer)
   - **GPU1:** agent **for rollout** (inference vLLM)
4. Prior GRPO finding: after each train step, **merge LoRA into agent weights for the next rollout**, otherwise GRPO rollout efficiency is very low (LoRA serving path is slow). Prefer ART-native merged weight transfer over manual disk merge if equivalent.

---

## 2. Questions for the expert (answer each)

### Q1 — Topology (2× RTX 4090, 24/48GB class)

Confirm or correct this candidate Phase D map:

```text
ART dedicated:
  trainer_gpu_ids  = [0]
  inference_gpu_ids = [1]

GPU0: ART trainer (Unsloth/HF LoRA train) + frozen Simulator vLLM (SIM_GPU_ID=0, low util)
GPU1: ART policy / agent rollout vLLM (full card for concurrent rollouts)
NLI:  CPU preferred for 2-GPU headroom; or HTTP micro-batch on GPU1 only if proven not to steal agent KV
Adjudicator: remote API (deepseek-v4-flash), no GPU
```

Compare against:

- 3-GPU legacy (`SIM_GPU_ID=2`, higher `SIM_GPU_UTIL`)
- any “dual independent worker = two full agent+sim stacks” layout (T3b probe)

**Deliverable:** recommended default env block for 2×4090 Phase D smoke.

### Q2 — Why trainer+sim share GPU0 is safe

Reproduce the phase-exclusivity argument (trainer idle during rollout; sim idle during gradient) with references to in-repo notes/handoffs. Flag failure modes (eval concurrent with train, overprovisioned rollout workers, NLI on GPU0).

### Q3 — Merged vs LoRA rollout serving

Repo already freezes `art_rollout_weights_mode = "merged"` in T4 contract (`ART_ROLLOUTS_WEIGHTS_MODE = "merged"`).

Explain:

1. What ART `rollout_weights_mode="merged"` does at each train step (train still LoRA? how weights reach vLLM?).
2. Why LoRA-serving rollout was ~6× slower in historical triage (cite handoff/note if present).
3. Whether Phase D **must** set `ART_ROLLOUT_WEIGHTS_MODE=merged` (owner believes yes).
4. Safety: strict/hand-written loop vs PipelineTrainer k=0 under merged mode (drain/barrier requirements).
5. Whether any **manual** merge-to-disk between steps is still required, or ART weight-transfer is sufficient.

### Q4 — Phase D code gap audit (implementation risk)

Current T4 stack (as of 2026-08-12):

| Piece | State |
|---|---|
| `plan030_p5_t4_contract` | pins K=8, groups=8, LR cosine, KL=0.08, **`art_rollout_weights_mode=merged`** |
| `plan030_p5_t4_train_driver` | CPU schedule/step/resume only; **does not edit** `phase6/art/train_grpo.py` |
| `phase6/cuda-packets/P5-T4-GRPO/launch_p5_t4.sh` | **preflight-only**; explicitly “GPU train driver not yet implemented” |
| Phase C smoke | T3b **dual worker** probe path (shard0/1 each = agent+sim on one GPU) — **path smoke only** |
| Historical GRPO | `scripts/phase6_full_grpo.sh` + `phase6/art/*` with `DEDICATED=1`, `SIM_GPU_ID=0`, `trainer=0/inference=1` |

**Deliverable:** list concrete gaps between “T4 Phase D ready” and “historical full GRPO launcher”, ranked:

- P0 must-fix before any Phase D CUDA train
- P1 config-only (env/receipt pins)
- P2 nice-to-have

Especially: does any current Phase D design doc wrongly imply dual-shard T3b topology for training?

### Q5 — Phase D smoke numbers (sanity)

Owner ladder: Phase D = **10 steps × 8 groups × K=8 = 640** episodes disposable.

Confirm:

- concurrency: `AGENT_MAX_CONCURRENT_REQUESTS=64` still correct (fills one train gather)
- `SIM_GPU_UTIL` for 4B on 4090 24G vs historical A6000 48G (may need lower than 0.30–0.35)
- KL=0.08 (T4 contract) vs older script default 0.04 — which is Phase D authority?
- LR cosine 1e-5→3e-6 absolute step for 10-step smoke (almost flat near start) — OK for disposable smoke?

### Q6 — Do-not-copy list from Phase C

Explicitly list what Phase C proved that **does** transfer (JRA on, ckpt720, reward-v3, adjudicator, spawn multiproc for vLLM children, NLI snapshot path) vs what **must not** transfer (dual independent agent+sim workers as the train topology; episode-ids dual partition as train scheduler).

---

## 3. Primary sources to read (in-repo)

| Source | Why |
|---|---|
| `handoff/handoff-phase6-grpo-art-integration-20260609.md` | ART dedicated `trainer_gpu_ids=[0], inference_gpu_ids=[1]` |
| `handoff/handoff-phase6-grpo-2gpu-concurrency64-resume-20260623.md` | **GPU0 trainer+sim, GPU1 agent inference**, concurrency 64 |
| `docs/rl-rollout-throughput-survey.md` §6 | sim on GPU0 under dedicated mode; caveats |
| `handoff/handoff-phase6-cuda-2gpu-validated-launch-defaults-20260710.md` | promoted 2-GPU defaults (`SIM_GPU_UTIL=0.3`, agent util 0.70) |
| `handoff/handoff-phase6-strict-merged-serving-smoke-20260707.md` | why `rollout_weights_mode=merged` (LoRA serving slow) |
| `handoff/handoff-phase6-rl-effectiveness-recovery-tier0-tier1-tier2-20260707.md` §7 | merged + PipelineTrainer safety |
| `phase6/art/model_config.py` | defaults trainer=0, inference=1; `ART_ROLLOUT_WEIGHTS_MODE` |
| `phase6/art/minloop_launcher.py` | `DEDICATED`, `SIM_GPU_ID`, sim server |
| `scripts/phase6_full_grpo.sh` | live env defaults (`DEDICATED=1`, …) |
| `scripts/launch_phase6_strict_4b_*.sh` | 4B merged agent + 2-GPU defaults |
| `phase6/plan030_p5_t4_contract.py` | Phase D science pins including `ART_ROLLOUTS_WEIGHTS_MODE=merged` |
| `phase6/cuda-packets/P5-T4-GRPO/launch_p5_t4.sh` | preflight-only gap |

Optional host evidence (if reachable): prior run `config.env` under `/root/autodl-tmp/agentic-gov-runs/phase6_full_grpo_*` or strict 4B runs.

---

## 4. Output format (required)

Write: `research-proposal/expert-consult-p5-t4-phase-d-gpu-topology-merged-serving-20260812.md`

Structure:

1. **Verdict** (≤10 lines): recommended Phase D topology + weights mode  
2. **GPU map** table (process → GPU → mem util)  
3. **Merged serving**: mechanism, mandatory?, safety  
4. **Code gap audit** vs historical GRPO (P0/P1/P2)  
5. **Phase D env skeleton** (copy-paste)  
6. **Open risks / owner decisions**  
7. **Sources** with file paths  

Do **not** launch CUDA. Do **not** invent topology not supported by repo evidence. If 4090-24G needs different util than A6000-48G docs, say so as a risk, not a silent change.

---

## 5. Non-goals

- Redesigning R2 / hard-stops (already frozen)
- Replacing Phase C probe path (it stays valid for non-train episode smoke)
- Authorizing Phase D launch (owner gate after this consult)
