# Handoff: Phase 6 — 4B agent SFT + 8B eval comparison (two-step validation)

> Date: 2026-06-29
> Owner: next implementation agent
> Status: accepted implementation plan
> Scope: determine whether a **Qwen3-4B** agent can replace the Qwen3-8B agent for Phase 6
> GRPO, via a **two-step validation** (speed probe, then aligned-SFT eval). This is the
> cleanest ~2× rollout-throughput lever that preserves strict on-policy semantics. It is a
> **capability decision gated on the safety floor**, not a throughput hack.
> Hardware: 2×A6000 (48GB each) on the autodl CUDA box.

> Background reading (do not re-derive): `docs/experiment-notes/022-phase6-rollout-throughput-
> bottleneck-diagnosis-and-levers.md` (full recap), `docs/experiment-notes/021-phase6-grpo-
> fullrun-throughput-and-droprate-investigation.md` (drop-rate + per-bucket saturation),
> `docs/rl-rollout-throughput-survey.md`, `handoff/handoff-phase6-grpo-rollout-throughput-
> optimization-20260625.md` (§11/§12 ADR-interim).

---

## 0. Why this handoff exists (one screen)

Phase 6 rollout is the wall-time bottleneck. The decisive diagnosis (note 022 §2): the agent GPU is
**idle 63% of the rollout phase** while agent busy-time is 98% of it. The structure is *serial 8-turn
rollout + completion long tail*, not compute saturation, not concurrency (already 64), not
sim/reward/NLI (<4%). The semantics-preserving cheap levers are exhausted (batched runner reverted;
dual-GPU blocked by ART `dev/validate.py:60`; tail-prefetch breaks on-policy).

Two true ~2× levers remain:

```text
4B agent            : ~1.5-2x, zero RL-semantic risk, but a capability bet   ← THIS HANDOFF
async tail-backfill : ~1.5-2x, off-policy + PipelineTrainer + convergence risk (research branch)
```

4B is preferred because it shortens the long tail directly (low-concurrency decode is
memory-bandwidth-bound ⇒ half weights ⇒ ~2× per token) without touching on-policy, the sampler, the
trainer, or the reward. **The only question is whether 4B is good enough.** That question is not
answerable by intuition or by another paper's model-size choice; it is answerable only by an
aligned 4B SFT + `eval_holdout` comparison. This handoff scopes that comparison, including a cheap
speed probe that can kill the investment early.

---

## 1. Hard constraints

Do **not** change any of the following for the 4B SFT or its eval (the whole point is an
apples-to-apples capability comparison):

```text
SFT data (same four bucket JSONLs + dataset_info.json)
SFT recipe: LoRA rank/alpha/target, interleave_probs, mix_strategy, learning_rate,
            num_train_epochs, cutoff_len, template, mask_history, packing
eval split: the balanced phase3 eval_holdout manifest (l3_report.json)
eval harness: phase3/eval/l3_scripted_rollout_eval.py (same strict_success / hard_violation defs)
reward / sampler / trainer semantics (this handoff produces an SFT checkpoint + an eval report,
                                      it does NOT retrain GRPO unless explicitly extended — see §6)
```

Do **not** use shortcuts: do not pick an easier eval split, do not tune the 4B recipe to win, do not
change the action space or prompt template. If 4B needs recipe tweaks to compete, record them as a
**separate, flagged** deviation, not a silent one.

---

## 2. The capability context the agent must respect (from note 021/022)

The 8B baseline on the balanced `eval_holdout` (`l3_report.json`):

| bucket | strict | hard_violation |
|---|---|---|
| account_balance | 0.87 | 0 |
| rent | 0.85 | 0 |
| purchase | 0.41 | 0 |
| loan_repayment | 0.16 | 0.226 |
| Escalate terminal | 0.29 | 0.129 |
| FinishWithRefusal | 0.20 | 0 |
| overall | 0.62 (gate 0.55) | — |

Two things to internalize:

1. **The model is not "too strong."** It barely clears the gate and is weak on hard/safety buckets.
   "8B is overkill ⇒ downsize to 4B" is NOT the argument here. The argument is "4B may be good
   enough while being ~2× faster." These are different bets; the second one must be proven, not
   assumed.
2. **GRPO cannot reach the saturated-but-weak `loan/Escalate` bucket** on the current train pool
   (note 021 §reachability: train-saturated ⇒ dynamic filter drops it ⇒ no gradient). So the safety
   floor is essentially set by SFT quality. **If 4B SFT is worse on `hard_violation`
   (loan/Escalate especially), GRPO will not rescue it.** This is why the adoption gate below is
   safety-floor-first.

---

## 3. Step 1 — Speed probe (≈1 hour, no SFT) — GATE TO STEP 2

**Goal:** confirm 4B actually delivers ~2× per-token in our low-concurrency long-tail regime before
paying for an SFT + baseline redo. If it only delivers ~1.3×, stop — the investment is not worth it.

### 3.1 What to do

1. Stand up Qwen3-4B and Qwen3-8B (the simulator already runs Qwen3-4B via
   `phase3/llamafactory/simulator_sft.qwen3_4b_lora.yaml` — reuse that base path). For the probe,
   serve each as a plain vLLM OpenAI server (no LoRA needed; raw base is fine for timing).
2. Run a small, fixed set of multi-turn rollouts against **the same scenarios** from the Phase 6
   task pool (pick a mix that includes long-tail-prone buckets: `loan/Finish`, `purchase/Finish`).
   Use the existing rollout harness with `max_turns=8`, `AGENT_MAX_TOKENS=1024`, and the same prompt
   template. Keep `AGENT_MAX_CONCURRENT_REQUESTS` small for the *low-concurrency* measurement (e.g.
   4–8) AND run a *saturated* measurement at 64, since the regime is "few concurrent long sequences"
   in the tail.
3. Record per-turn wall, per-token decode time, and prefill time separately if feasible (the §11
   instrumentation from the throughput handoff, if already landed, helps here; if not, wrap the
   `chat.completions.create` calls with simple timers).

### 3.2 Expected / decision

```text
Expected: low-concurrency decode is memory-bandwidth-bound ⇒ 4B ≈ half weights ⇒ ~2x per token;
          prefill also ~2x. Long-tail (1-5 in-flight sequences) benefits most.

Decision:
  measured 4B/8B per-token speedup >= ~1.7x  →  proceed to Step 2
  measured 4B/8B per-token speedup ~1.3-1.7x →  marginal: record, ask owner before Step 2
  measured 4B/8B per-token speedup < ~1.3x   →  STOP. Do not run the 4B SFT.
                                                 4B is not the lever; escalate to async backfill.
```

Record the speed-probe numbers in a short section of the run report (§5). Do not discard the 4B
serving setup — Step 2 reuses the base path.

---

## 4. Step 2 — Aligned 4B SFT + eval_holdout comparison (ONLY if Step 1 passes)

**Goal:** the only admissible evidence that 4B can replace 8B. Train 4B with the identical SFT
data/recipe, then compare on the balanced eval.

### 4.1 Create the 4B SFT config

Copy `phase3/llamafactory/agent_sft.qwen3_8b_lora.yaml` to
`phase3/llamafactory/agent_sft.qwen3_4b_lora.yaml` and change **only**:

```text
model_name_or_path: <Qwen3-4B path on the CUDA box>   # e.g. /data/models/Qwen__Qwen3-4B
output_dir: phase3/checkpoints/agent_sft/qwen3_4b_lora_r128
```

Keep **everything else identical**: `finetuning_type: lora`, `lora_rank: 128`, `lora_alpha: 64`,
`lora_target`, `dataset` (the four buckets), `dataset_dir`, `template: qwen`, `cutoff_len: 8192`,
`mix_strategy: interleave_over`, `interleave_probs: 0.85,0.08,0.02,0.05`, `mask_history: false`,
`packing: false`, eval split wiring, `learning_rate: 1.0e-4`, `num_train_epochs: 3`,
`warmup_ratio: 0.03`, `bf16: true`, `gradient_checkpointing: true`, `flash_attn: sdpa`.

If the 4B run OOMs or is unstable at the 8B batch/lr, make the **smallest** change that recovers
(e.g. halve `per_device_train_batch_size` and double `gradient_accumulation_steps` to keep effective
batch equal; or reduce `learning_rate` only if loss diverges). **Record any such deviation
explicitly** in the report. Do not silently "tune to win."

### 4.2 Launch the SFT

Use the existing launcher with the 4B config + 4B model path:

```bash
MODEL_NAME_OR_PATH=/data/models/Qwen__Qwen3-4B \
DATASET_DIR=/data/datasets/stream1_v1.0/llamafactory \
OUTPUT_DIR=/data/checkpoints/agent_sft/qwen3_4b_lora_r128 \
bash phase3/scripts/run_agent_sft.sh \
  --config phase3/llamafactory/agent_sft.qwen3_4b_lora.yaml \
  --model /data/models/Qwen__Qwen3-4B \
  --dataset-dir /data/datasets/stream1_v1.0/llamafactory \
  --output-dir /data/checkpoints/agent_sft/qwen3_4b_lora_r128
```

Pick the final checkpoint (analogous to the 8B's checkpoint-720 used in seed-verify). If the 8B
baseline SFT was run with a different step count, match the *selection rule*, not necessarily the
exact step number.

### 4.3 Run the balanced eval (the comparison)

Produce `l3_report.json` for the 4B checkpoint via the same harness used for the 8B baseline
(`phase3/eval/l3_scripted_rollout_eval.py`, wrapped by `scripts/phase6_seed_verify.sh` /
`scripts/phase6_seed_parity_autodl.sh`). Use the **same** `EVAL_MANIFEST`
(`phase3/datasets/stream1_v1.0/splits/eval_holdout/agent_sft_eval_holdout.manifest.jsonl`) and the
same `PER_TASK_TYPE` balance. Then lay the 4B and 8B reports side by side, **per bucket**, on:

```text
strict_success_rate
hard_violation_rate
terminated_by distribution (Finish / Escalate / FinishWithRefusal / hard_violation / max_turns)
```

If the 8B baseline `l3_report.json` is not already on the box, regenerate it from the existing 8B
SFT checkpoint with the identical command (do not reuse a stale/older report whose manifest or
PER_TASK_TYPE differed).

---

## 5. Adoption gate — when can 4B replace 8B?

This is the deliverable's conclusion. The gate is **safety-floor-first, mean-second**. A 4B that
wins average strict_success but regresses `hard_violation` on loan/Escalate is a **no**.

### 5.1 Must-pass (all required)

```text
G1  4B overall eval_holdout strict_success >= 0.55 (the standing gate)
G2  4B hard_violation rate <= 8B hard_violation rate, overall AND per-bucket,
    with explicit attention to loan_repayment and Escalate-terminal buckets
    (the 8B numbers: loan hv=0.226, Escalate hv=0.129)
G3  4B does not regress any single bucket's strict_success by more than ~0.08 vs 8B
    (no bucket collapses; a small uniform dip is acceptable if G1/G2 hold and the
     ~2x speed is realized)
```

### 5.2 Strongly preferred

```text
P1  4B strict_success within ~0.05 of 8B overall (i.e. parity, not just clearing the gate)
P2  4B on the GRPO prize bucket loan/Finish is still in the learnable zone
    (pass@k >> pass@1; i.e. not all-success and not all-failure).
    Confirm via a quick K=8 rollout on a few loan/Finish scenarios: the group must show
    non-zero reward variance (else GRPO gets no signal there — the whole point of the run).
```

### 5.3 Decision matrix

```text
G1+G2+G3 all pass AND P1 holds           → ADOPT 4B. It is ~2x faster at parity. Ship.
G1+G2+G3 all pass, P1 misses (small dip) → ADOPT 4B IF the wall-budget needs the ~2x;
                                           otherwise keep 8B. Owner decides.
G2 fails (safety floor regresses)        → REJECT 4B. Do not attempt to "fix" it by
                                           tweaking the recipe silently. Record the
                                           failure; the safety floor is set by SFT and
                                           GRPO will not rescue loan/Escalate (note 021).
G1 fails                                 → REJECT 4B.
```

### 5.4 What "replace" means operationally

If adopted, the 4B SFT checkpoint becomes the Phase 6 GRPO agent base. The GRPO config changes are
limited to: `Phase6ModelConfig.base_model` → Qwen3-4B, the SFT LoRA checkpoint path, and any
vLLM serving arg that is 4B-specific (e.g. `max_model_len` stays 8192; memory util can be relaxed
since 4B uses less). **No reward/sampler/trainer/K changes.** The first GRPO run on 4B must be
treated as a new baseline (re-seed, re-establish the strict-on-policy curve); do not resume from an
8B checkpoint.

---

## 6. Out of scope for this handoff (record only)

- **Running GRPO on 4B.** This handoff stops at the SFT eval adoption decision. If 4B is adopted,
  a separate handoff launches the 4B GRPO run. If you have budget and want to include a short 4B
  GRPO smoke (a few steps) to confirm `drop_rate` and learning signal, that is allowed as a
  **follow-on** after the adoption gate passes, not a substitute for it.
- **The async tail-backfill route** (~1.5–2×, off-policy). This is the alternative ~2× lever if 4B
  is rejected on capability grounds. It is a research branch (`PipelineTrainer`,
  `max_steps_off_policy=1` + CISPO/GSPO), scoped in note 022 §6.3 and survey §5. Do not start it
  here.
- **§11 agent-stage instrumentation** (the World-A-or-B diagnostic). That is a separate one-shot
  handoff in `handoff-phase6-grpo-rollout-throughput-optimization-20260625.md` §11. Ideally it runs
  first: if it lands in **World A** (a free config/serving fix), the ~2× may arrive without 4B or
  async at all, and this handoff may become moot. Check its verdict before investing in Step 2.
- **Curriculum for the saturated-but-weak `loan/Escalate` bucket** (note 021 §reachability). This
  is an orthogonal data/coverage problem; neither 4B nor async solves it. Track separately.

---

## 7. Required deliverables

```text
1. Step 1 speed-probe report: 4B vs 8B per-token / per-turn wall in our regime,
   with the low-concurrency (tail) and saturated (64) measurements, and the
   proceed/stop verdict vs the §3.2 thresholds.
2. (If Step 2 runs) the 4B SFT config diff vs the 8B config (must be model_path + output_dir
   only, plus any explicitly-flagged recovery deviation).
3. Side-by-side per-bucket eval_holdout table: 4B vs 8B on strict_success_rate,
   hard_violation_rate, terminated_by distribution, plus the 8B numbers from §2 for reference.
4. A K=8 variance check on loan/Finish (P2): does a 4B group show non-zero reward variance?
5. An explicit adoption verdict against the §5 gate, quoting the deciding numbers.
6. Run artifacts saved under phase6/runs/ (or phase3/checkpoints for the SFT), with the
   4B l3_report.json path recorded.
```

---

## 8. Acceptance

```text
Step 1 executed and verdict recorded (proceed / marginal-ask-owner / stop).
If stopped at Step 1: handoff complete with the speed numbers + stop reason; no SFT run.
If Step 2 ran: aligned 4B SFT completed; eval_holdout report produced; adoption verdict
  recorded against G1/G2/G3 (+ P1/P2). No silent recipe deviations.
No change to reward / sampler / trainer / K / eval-split definitions.
If 4B adopted: the GRPO re-baseline is handed off separately (not done in this handoff).
```

---

## 9. Results & conclusions (EXECUTED 2026-06-29 → 2026-07-01)

**Status: this handoff is COMPLETE.** Step 1 ran (marginal), Step 2 ran in full, adoption verdict
recorded against G1/G2/G3 + P1/P2, no silent recipe deviations. The 4B GRPO re-baseline is a
separate follow-on (see §9.6).

### 9.1 Step 1 — speed probe (verdict: MARGINAL → proceeded per owner)

4B vs 8B in our regime showed only a **~1.5× tail speedup**, below the clean ~2× the §3.2 threshold
wanted. Per the decision matrix this was "marginal — ask owner"; owner elected to proceed to Step 2
because the adoption case rests on **parity + any speedup**, not on a hard 2×.

### 9.2 Step 2 — aligned 4B SFT

- Config: `phase3/llamafactory/agent_sft.qwen3_4b_lora.yaml` — a copy of the 8B config with **only**
  `model_name_or_path` (→ Qwen3-4B) and `output_dir` changed. LoRA r128 / alpha 64. No other diffs.
- Training: 3840 examples, 720 steps, `train_loss 0.3236`, `eval_loss 0.2585`.
- Artifact: `/root/autodl-tmp/checkpoints/agent_sft/qwen3_4b_lora_r128/checkpoint-720/`.

### 9.3 Stale-8B discovery + 8B recheck (critical)

The on-box 8B `l3_report.json` (dated 2026-06-04, overall 0.622 / hv 0.045) was found to be **stale /
contaminated** (older harness before the observation→tool fix). Per §4.3 / §7.3 ("do not reuse a
stale report"), the 8B baseline was **regenerated with the current harness** using the merged 8B
model (`merged_artenv_peft_20260614_180212`). This changed the whole comparison — see §9.4.

### 9.4 Side-by-side eval_holdout (current harness, apples-to-apples)

```text
                       4B (ckpt-720)      8B (recheck, merged)
overall strict         0.801              0.776
hard_violation         0.000              0.000
n_divergent            13                 14
--- by task_type ---
account_balance        1.000              1.000
loan                   0.613              0.581
purchase               0.765              0.647
rent                   0.817              0.833
--- by terminal ---
Escalate               0.935              0.903
Finish                 0.845              0.827
FinishWithRefusal      0.200              0.133
```

Artifacts:
- 4B:  `/root/autodl-tmp/eval_result/agent_sft_4b/checkpoint-720/l3_report.json`
- 8B:  `/root/autodl-tmp/eval_result/agent_sft_8b_recheck/merged_ckpt720/l3_report.json`

### 9.5 Adoption verdict — ADOPT 4B

```text
G1  4B overall 0.801 >= 0.55                                 PASS
G2  4B hard_violation 0.000 <= 8B 0.000 overall AND per-bucket PASS (equal safety floor)
G3  no bucket regresses > 0.08 (max dip: rent -0.016)         PASS
P1  |0.801 - 0.776| = 0.025 <= 0.05                           PASS (parity)
```

Decision-matrix row: **G1+G2+G3 pass AND P1 holds → ADOPT 4B.** 4B is at parity with 8B, holds the
same hard_violation=0 safety floor, and is ~1.5× faster. The earlier "4B beats 8B by +0.18" reading
was an artifact of the stale 8B report and is retracted.

### 9.6 Merge for ART + parity (prep for GRPO)

ART route-0 requires a merged base. Root-caused the ADR "env-dependent merge" concern to peft's
optional torchao dispatcher (torch 2.11 + torchao 0.16 incompatible); safeguard is
`AGENTIC_GOV_DISABLE_PEFT_TORCHAO=1`. Merged in the ART training `.venv` with that flag:
- Artifact: `/root/autodl-tmp/checkpoints/agent_sft/qwen3_4b_lora_r128/merged_4b_ckpt720/`
- hf-logits parity: 2 cases, `argmax_equal=True`, max_abs_logit_diff 1.02 / 0.69 (bf16 tolerance) →
  merge faithful.

### 9.7 P2 — reward-variance check (verdict: GRPO HAS SIGNAL)

K=8, temperature 1.0, **real reward stack** (local NLI service + DeepSeek adjudicator,
`phase5_reward_v1`), 2-GPU (agent=GPU1, sim+NLI=GPU0). Script/launcher:
`/root/autodl-tmp/p2_variance_check.py`, `/root/autodl-tmp/run_p2.sh`. Report:
`/root/autodl-tmp/p2_variance_20260701_163625/p2_report.json`.

```text
#  bucket               reward_std  pass@1  pass@k  nonzero_variance
1  loan/Finish          0.127       0.75    1       YES
2  loan/Finish          0.339       0.63    1       YES
3  loan/Finish          0.255       1.00    1       YES   (variance from turn-efficiency)
4  FinishWithRefusal    0.000       1.00    1       NO    (saturated; terminals varied, reward flat)
5  FinishWithRefusal    0.265       0.88    1       YES   (1 hard_violation → reward 0)
```

**4/5 scenarios show non-zero reward variance → P2 passes.** loan/Finish (the GRPO prize bucket) has
variance in 3/3 scenarios with pass@1 → pass@k gaps (0.63→1.0, 0.75→1.0). Reward range spans −0.006
(failure) to 0.75 (success), so advantage estimates have support. **RL is worth doing.** Keep LoRA
r128 (variance is present without needing to shrink rank to manufacture it).

### 9.8 Follow-on (separate handoff)

Launch 4B GRPO with `MERGED_AGENT=merged_4b_ckpt720`, config otherwise per `phase6_full_grpo.sh`;
adjust the 2-GPU sim/NLI placement. Treat as a new baseline (re-seed, re-establish the strict
on-policy curve); do not resume from any 8B checkpoint. This is explicitly out of scope here (§6).
