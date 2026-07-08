# Handoff: Phase 6 strict 4B `rollout_weights_mode="merged"` serving smoke

> Date: 2026-07-07
> Status: ready to execute
> Primary agent: CUDA-server agent for smoke; dev-machine agent for doc/config cleanup if needed
> ADR: `research-proposal/adr-phase6-rl-effectiveness-and-async-serving-gates-20260707.md`
> Experiment note: `docs/experiment-notes/025-phase6-strict-4b-async-k1-and-merged-serving-semantics-20260707.md`

---

## 0. One-line objective

Verify whether ART `rollout_weights_mode="merged"` can replace LoRA serving for the **strict 4B baseline** and recover rollout throughput without changing training semantics.

Strict first. Do **not** use merged mode with async k=1 until a separate semantic decision is made.

---

## 1. Why this handoff exists

Current evidence:

```text
strict non-zero LoRA serving: ~200–280 gen tok/s in prior triage, ~6x below zero-delta
async non-zero / multi-version LoRA serving: ~76–100 gen tok/s after first update
startup / zero-delta: ~1267–2211 gen tok/s
prefix cache: stable ~95%
Running: saturated ~62–63
```

This points to vLLM LoRA serving, not prefix cache or admission.

ART already has a possible framework-native fix:

```text
rollout_weights_mode="merged"
```

In this mode, training still uses LoRA, but rollout weights are merged into full base weights and pushed to vLLM via weight update. vLLM does not use `--enable-lora`, so the LoRA kernel path is bypassed.

---

## 2. Scope

### In scope

```text
strict 4B smoke only
server-side ART capability verification
configuring model internal config to rollout_weights_mode="merged"
1–2 train-step smoke
throughput and numeric telemetry comparison
```

### Out of scope

```text
async PipelineTrainer k=1 with merged mode
turn-level mixed-policy patch
max_steps_off_policy >= 2
reward formula changes
data/curriculum changes
vLLM/SGLang migration
```

---

## 3. Preconditions

1. Use the actual CUDA-server imported ART source, not a stale checkout.
2. The run must use 4B merged agent:

```text
/root/autodl-tmp/checkpoints/agent_sft/qwen3_4b_lora_r128/merged_4b_ckpt720
```

3. Drift telemetry must be present:

```text
loss/prob_ratio_mean
loss/prob_ratio_p95
loss/prob_ratio_p99
loss/prob_ratio_max
loss/clip_frac_low
loss/clip_frac_high
loss/approx_kl_old_new
loss/probs_corr
loss/logprob_abs_diff_mean
loss/logprob_abs_diff_p95
loss/logprob_abs_diff_p99
```

---

## 4. Server verification commands

Run on CUDA server.

### 4.1 Verify actual ART source

```bash
$PYTHON_BIN - <<'PY'
import inspect
import art
import art.unsloth.service as s
print('art:', art.__file__)
print('unsloth.service:', inspect.getsourcefile(s))
PY
```

### 4.2 Verify merged support

```bash
ART_FILE=$($PYTHON_BIN - <<'PY'
import inspect, art.unsloth.service as s
print(inspect.getsourcefile(s))
PY
)
grep -n "rollout_weights_mode\|weight_transfer_config\|set_served_model_name\|load_lora_adapter\|unload_lora_adapter" "$ART_FILE"
```

Expected signs:

```text
rollout_weights_mode supports "lora" and "merged"
merged branch sets weight_transfer_config={"backend":"nccl"}
merged branch removes enable_lora / max_loras
lora branch sets enable_lora=True and max_loras=2
```

### 4.3 Verify vLLM runtime endpoint

```bash
python - <<'PY'
import inspect
import art_vllm_runtime.dedicated_server as d
print(inspect.getsourcefile(d))
PY
```

Then grep:

```bash
grep -R -n "set_served_model_name\|base_model_paths\[0\]\.name\|start_weight_update\|finish_weight_update" \
  /root/autodl-tmp/src/OpenPipe-ART-main \
  2>/dev/null | head -80
```

Expected:

```python
models.base_model_paths[0].name = name
```

This confirms merged mode is single-version serving. That is fine for strict; do not infer async compatibility.

---

## 5. Add / enable config

Find the Phase 6 model registration path, likely:

```text
phase6/art/model_config.py
```

Set internal model config to include:

```python
rollout_weights_mode="merged"
```

Prefer an env flag so this can be toggled without changing strict defaults globally, e.g.:

```bash
export ART_ROLLOUT_WEIGHTS_MODE=merged
```

and have `register_model_with_backend` pass it into the ART model config.

If the current wrapper already exposes this field, do not add new plumbing; use the existing path.

---

## 6. Smoke recipe

### 6.1 Minimal import / zero-step check

If supported:

```bash
RUN_NAME=phase6_strict_4b_merged_import_smoke \
TRAIN_STEPS=0 \
ART_ROLLOUT_WEIGHTS_MODE=merged \
./scripts/launch_phase6_strict_4b_baseline.sh
```

If `TRAIN_STEPS=0` is unsupported, skip to 1-step.

### 6.2 1-step tiny smoke

```bash
RUN_NAME=phase6_strict_4b_merged_1step_smoke \
TRAIN_STEPS=1 GROUPS_PER_STEP=1 GROUP_SIZE_K=2 \
ART_ROLLOUT_WEIGHTS_MODE=merged \
MERGED_AGENT=/root/autodl-tmp/checkpoints/agent_sft/qwen3_4b_lora_r128/merged_4b_ckpt720 \
./scripts/launch_phase6_strict_4b_baseline.sh
```

Expected:

```text
vLLM starts without --enable-lora
no /v1/load_lora_adapter in runtime logs
weight update endpoints are called after training
one step completes
loss drift telemetry is emitted
```

### 6.3 2-step representative smoke

```bash
RUN_NAME=phase6_strict_4b_merged_2step_smoke \
TRAIN_STEPS=2 GROUPS_PER_STEP=8 GROUP_SIZE_K=8 \
ART_ROLLOUT_WEIGHTS_MODE=merged \
MERGED_AGENT=/root/autodl-tmp/checkpoints/agent_sft/qwen3_4b_lora_r128/merged_4b_ckpt720 \
./scripts/launch_phase6_strict_4b_baseline.sh
```

Need at least 2 steps because step 1 after training produces non-zero LoRA delta and triggers merged weight sync.

---

## 7. Metrics to collect

### 7.1 vLLM serving metrics

From agent vLLM log:

```text
Avg generation throughput
Running reqs
Waiting reqs
Prefix cache hit rate
KV cache usage
```

Compare against known LoRA baseline:

```text
strict non-zero LoRA: ~200–280 gen tok/s prior, or current run equivalent
async non-zero LoRA: ~76–100 gen tok/s
startup / zero-delta: ~1267–2211 gen tok/s
```

Acceptance target:

```text
minimum: >2x non-zero LoRA baseline
preferred: >=1000 gen tok/s or close to startup zero-delta region
```

### 7.2 ART / train metrics

```text
time/step_wall_s
loss/logprob_abs_diff_mean/p95/p99
loss/prob_ratio_p99/max
loss/clip_frac_low/high
loss/approx_kl_old_new
loss/kl_policy_ref
loss/grad_norm
train/format_failure
train/hard_violation
```

Acceptance target:

```text
logprob_abs_diff not systematically higher than LoRA strict baseline
clip_frac remains near zero
format/hv does not appear in smoke
```

### 7.3 merged sync overhead

Look for logs around:

```text
_sync_merged_weights
start_weight_update
update_weights
finish_weight_update
```

Record elapsed time. Acceptance target:

```text
sync overhead is seconds to low tens of seconds, not minutes.
```

---

## 8. Failure modes and actions

### 8.1 ART lacks merged mode

Action:

```text
upgrade CUDA-server ART to a commit containing fb261243 / merged vLLM rollout weights;
repeat verification.
```

### 8.2 vLLM runtime lacks weight update endpoints

Action:

```text
ensure ART-owned vLLM runtime package is used;
verify launched server is art_vllm_runtime, not plain vLLM server.
```

### 8.3 Throughput does not improve

Action:

```text
inspect whether vLLM still launched with enable_lora;
inspect whether requests hit merged served model;
record as merged-serving failure and revert to LoRA strict.
```

### 8.4 Numeric drift jumps

Action:

```text
compare old/new logprob telemetry and sample completions;
if systematic, do not adopt merged for training until parity issue is understood.
```

### 8.5 Async temptation

Do not run async k=1 with merged mode in this handoff.

Reason:

```text
merged is single-version; PipelineTrainer k=1 lease expects old model@step to remain alive.
```

---

## 9. Completion criteria

This handoff is complete when one of the following is true:

### Success

```text
strict merged 2-step smoke passes;
throughput improves materially;
numeric telemetry is sane;
a follow-up strict 50-step Tier 0 run can use merged serving.
```

### Failure with verdict

```text
merged mode unavailable or unstable;
exact failure recorded;
strict remains on LoRA serving;
serving fix moves to separate infrastructure investigation.
```

---

## 10. Do not do

```text
Do not use merged + PipelineTrainer k=1 in this task.
Do not increase max_steps_off_policy.
Do not change reward / sampler / K / max_turns.
Do not interpret merged success for strict as async compatibility.
Do not patch vLLM kernels.
```
