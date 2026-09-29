# Handoff: Phase 6 strict 4B base commit + CISPO drift telemetry

> Date: 2026-07-03  
> Primary agent: **CUDA-server agent** for ART telemetry patch + smoke; **dev-machine agent** for repo cleanup/docs/base commit  
> Status: ready to implement after batched-runner removal  
> Goal: create the shared base commit for both worktrees: strict 4B baseline can run safely, and async PipelineTrainer has the same drift guardrail metrics.

---

## 0. One-line objective

Prepare a common Phase 6 base commit that freezes the strict 4B baseline path and adds CISPO drift telemetry:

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

These metrics are required to compare strict on-policy CISPO drift against async `max_steps_off_policy=1` drift. The `logprob_abs_diff_*` metrics are an auxiliary, more interpretable Dressage-style train-vs-rollout logprob gap; ratio / clip / approx KL remain the objective-aware guardrails.

---

## 1. Relationship to other handoffs

This handoff assumes the batched-runner cleanup is done first:

```text
handoff-phase6-batched-runner-removal-20260703.md
```

After this base commit, create two worktrees:

```text
phase6/strict-4b-baseline       # frozen strict baseline run
phase6/async-pipeline-trainer   # async k=1 development
```

---

## 2. Current repo state / known gaps

### 2.1 Script still defaults to 8B

Current `scripts/phase6_full_grpo.sh` still has the old 8B default:

```bash
export MERGED_AGENT="${MERGED_AGENT:-/root/autodl-tmp/checkpoints/agent_sft/qwen3_8b_lora_r128/merged_artenv_peft_20260614_180212}"
```

Base commit must change default to:

```bash
export MERGED_AGENT="${MERGED_AGENT:-/root/autodl-tmp/checkpoints/agent_sft/qwen3_4b_lora_r128/merged_4b_ckpt720}"
```

### 2.2 Drift telemetry is missing

Current ART / Phase 6 history exposes:

```text
loss/train
loss/grad_norm
loss/entropy
loss/learning_rate
loss/kl_policy_ref
data/step_num_gradient_steps
```

But it does not expose the CISPO old/new policy drift metrics needed for async guardrails, nor the intuitive train-vs-rollout `logprob_abs_diff` dashboard metric.

### 2.3 ART source is external to this repo

On dev machine, source was inspected at:

```text
/Users/sunxichen/Projects/ART
```

On CUDA server, the launcher defaults imply ART source / venv at:

```text
ART_SRC=/root/autodl-tmp/src/OpenPipe-ART-main
PYTHON_BIN=/root/autodl-tmp/src/OpenPipe-ART-main/.venv/bin/python
```

Do not assume this blindly. On CUDA server, first verify:

```bash
$PYTHON_BIN - <<'PY'
import art, inspect
import art.loss
import art.unsloth.train
print('art:', art.__file__)
print('loss:', inspect.getsourcefile(art.loss))
print('unsloth.train:', inspect.getsourcefile(art.unsloth.train))
PY
```

Patch the actual imported files, not a stale checkout.

---

## 3. Base commit repo changes

### 3.1 Commit ADR and experiment notes

Current untracked docs should be added:

```text
docs/experiment-notes/023-phase6-4b-adoption-agent-instrumentation-and-lora-serving-regression.md
docs/experiment-notes/024-phase6-strict-onpolicy-cispo-vs-grpo-and-async-drift.md
docs/experiment-notes/phase6_lora_serving_cheap_fix_triage_20260702/
research-proposal/adr-phase6-rollout-throughput-4b-adoption-and-stop-infra-optimization.md
```

### 3.2 Update 4B default

Edit `scripts/phase6_full_grpo.sh`:

```diff
-export MERGED_AGENT="${MERGED_AGENT:-/root/autodl-tmp/checkpoints/agent_sft/qwen3_8b_lora_r128/merged_artenv_peft_20260614_180212}"
+export MERGED_AGENT="${MERGED_AGENT:-/root/autodl-tmp/checkpoints/agent_sft/qwen3_4b_lora_r128/merged_4b_ckpt720}"
```

Also ensure `AGENT_TOKENIZER` / `MERGED_TOKENIZER` behavior, if present in launchers, follows `MERGED_AGENT`.

### 3.3 Add a strict 4B launcher or explicit run recipe

Preferred: create `scripts/launch_phase6_strict_4b_baseline.sh` as a thin wrapper around `scripts/phase6_full_grpo.sh`.

Minimum content:

```bash
#!/usr/bin/env bash
set -euo pipefail

export RUN_NAME="${RUN_NAME:-phase6_strict_4b_$(date +%Y%m%d_%H%M%S)}"
export MERGED_AGENT="${MERGED_AGENT:-/root/autodl-tmp/checkpoints/agent_sft/qwen3_4b_lora_r128/merged_4b_ckpt720}"

# 2-GPU topology used by the Phase 6 strict baseline unless explicitly overridden.
export DEDICATED="${DEDICATED:-1}"
export SIM_GPU_ID="${SIM_GPU_ID:-0}"
export NLI_DEVICE="${NLI_DEVICE:-cpu}"
export START_NLI_SERVICE="${START_NLI_SERVICE:-0}"

export TRAIN_STEPS="${TRAIN_STEPS:-200}"
export GROUPS_PER_STEP="${GROUPS_PER_STEP:-8}"
export GROUP_SIZE_K="${GROUP_SIZE_K:-8}"
export AGENT_MAX_CONCURRENT_REQUESTS="${AGENT_MAX_CONCURRENT_REQUESTS:-64}"
export KL_PENALTY_COEF="${KL_PENALTY_COEF:-0.04}"

exec "$(dirname "$0")/phase6_full_grpo.sh"
```

If NLI CPU fallback is not allowed by current launcher, adapt to the server’s known-good config. The important point is that `config.env` must unambiguously record the topology.

### 3.4 Persist telemetry patch information

Because ART is external, commit either:

1. a patch file, e.g.

```text
patches/art/phase6-cispo-drift-telemetry.patch
```

or

2. a doc with exact ART file diffs / source hash.

Preferred: commit the patch file and record the upstream ART commit:

```bash
cd /root/autodl-tmp/src/OpenPipe-ART-main
git rev-parse HEAD
```

Expected from ADR:

```text
e363d432 / openpipe-art==0.5.18
```

> [CUDA-server 实测修正 2026-07-03] CUDA server 实际 ART commit 为 `e7606bf92e109981d9793c6e592d2c261253f11e`，以 CUDA server 为准。

But verify on the actual CUDA server.

---

## 4. ART telemetry implementation

Patch ART, not Phase 6 training loop, because the needed tensors live inside ART loss computation:

```text
src/art/loss.py
src/art/unsloth/train.py
```

### 4.1 Extend `Loss` model

Current `/src/art/loss.py`:

```python
class Loss(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    reduction: Literal["mean", "sum"]
    policy_loss: torch.Tensor
    entropy: torch.Tensor | None
    policy_loss_sum: torch.Tensor
    probs_corr: torch.Tensor
    kl_policy_ref: torch.Tensor | None = None
```

Add optional tensors:

```python
    prob_ratio_mean: torch.Tensor | None = None
    prob_ratio_p95: torch.Tensor | None = None
    prob_ratio_p99: torch.Tensor | None = None
    prob_ratio_max: torch.Tensor | None = None
    clip_frac_low: torch.Tensor | None = None
    clip_frac_high: torch.Tensor | None = None
    approx_kl_old_new: torch.Tensor | None = None
    logprob_abs_diff_mean: torch.Tensor | None = None
    logprob_abs_diff_p95: torch.Tensor | None = None
    logprob_abs_diff_p99: torch.Tensor | None = None
```

### 4.2 Compute metrics in `loss_fn`

In `loss_fn`, after old NaNs are replaced and after `epsilon` / `epsilon_high` are known, compute telemetry over assistant tokens.

Use raw old/new token ratios and raw logprob diffs for telemetry. Do not use a masked/clamped ratio after `max_negative_advantage_importance_sampling_weight`, `mask_prob_ratio`, or `truncated_importance_sampling`, because the goal is to measure natural policy drift. Compute all metrics over assistant tokens only; do not include user/tool/padding tokens.

Suggested helper in `loss.py`:

```python
def _masked_drift_metrics(
    *,
    logprob_diff: torch.Tensor,
    assistant_mask: torch.Tensor,
    epsilon: float,
    epsilon_high: float,
) -> dict[str, torch.Tensor]:
    valid = assistant_mask.bool() & torch.isfinite(logprob_diff)
    if not valid.any():
        z = logprob_diff.new_zeros(())
        return {
            "prob_ratio_mean": z,
            "prob_ratio_p95": z,
            "prob_ratio_p99": z,
            "prob_ratio_max": z,
            "clip_frac_low": z,
            "clip_frac_high": z,
            "approx_kl_old_new": z,
            "logprob_abs_diff_mean": z,
            "logprob_abs_diff_p95": z,
            "logprob_abs_diff_p99": z,
        }
    diffs = logprob_diff[valid]
    ratios = torch.exp(diffs)
    abs_diffs = diffs.abs()
    return {
        "prob_ratio_mean": ratios.mean(),
        "prob_ratio_p95": torch.quantile(ratios.float(), 0.95).to(ratios.dtype),
        "prob_ratio_p99": torch.quantile(ratios.float(), 0.99).to(ratios.dtype),
        "prob_ratio_max": ratios.max(),
        "clip_frac_low": (ratios < (1 - epsilon)).to(ratios.dtype).mean(),
        "clip_frac_high": (ratios > (1 + epsilon_high)).to(ratios.dtype).mean(),
        "approx_kl_old_new": (-diffs).mean(),  # mean(old_logprob - new_logprob)
        "logprob_abs_diff_mean": abs_diffs.mean(),
        "logprob_abs_diff_p95": torch.quantile(abs_diffs.float(), 0.95).to(abs_diffs.dtype),
        "logprob_abs_diff_p99": torch.quantile(abs_diffs.float(), 0.99).to(abs_diffs.dtype),
    }
```

Then in `loss_fn` after:

```python
logprob_diff = new_logprobs - old_logprobs
prob_ratio = torch.exp(logprob_diff)
...
epsilon = ...
epsilon_high = ...
```

compute:

```python
drift_metrics = _masked_drift_metrics(
    logprob_diff=logprob_diff.detach(),
    assistant_mask=assistant_mask,
    epsilon=epsilon,
    epsilon_high=epsilon_high,
)
```

Return:

```python
return Loss(
    reduction=reduction,
    policy_loss=reduced_policy_loss,
    entropy=entropy,
    policy_loss_sum=policy_loss.sum(),
    probs_corr=probs_corr,
    kl_policy_ref=kl_policy_ref,
    **drift_metrics,
)
```

### 4.3 Log metrics in `unsloth/train.py`

Current `src/art/unsloth/train.py` appends:

```python
trainer._metrics["train"]["loss/learning_rate"].append(config.learning_rate)
trainer._metrics["train"]["loss/train"].append(loss.policy_loss.item())
if loss.entropy is not None:
    trainer._metrics["train"]["loss/entropy"].append(loss.entropy.item())
if loss.kl_policy_ref is not None:
    trainer._metrics["train"]["loss/kl_policy_ref"].append(loss.kl_policy_ref.item())
```

Add:

```python
for attr in (
    "probs_corr",
    "prob_ratio_mean",
    "prob_ratio_p95",
    "prob_ratio_p99",
    "prob_ratio_max",
    "clip_frac_low",
    "clip_frac_high",
    "approx_kl_old_new",
    "logprob_abs_diff_mean",
    "logprob_abs_diff_p95",
    "logprob_abs_diff_p99",
):
    value = getattr(loss, attr, None)
    if value is not None:
        trainer._metrics["train"][f"loss/{attr}"].append(value.item())
```

Note: `probs_corr` already exists on `Loss`; this just makes it visible.

---

## 5. ART patch tests

On CUDA server or dev ART checkout:

### 5.1 CPU unit smoke for loss metrics

Run from ART checkout:

```bash
python - <<'PY'
import torch
from art.loss import LossInputs, loss_fn

inputs = {
    "assistant_mask": torch.tensor([[0,1,1,0]], dtype=torch.bool),
    "logprobs": torch.tensor([[0.0,-1.0,-2.0,0.0]]),
    "advantages": torch.tensor([[0.0,1.0,1.0,0.0]]),
    "weights": torch.ones(1,4),
    "group_ids": torch.zeros(1,4, dtype=torch.long),
}
new = torch.tensor([[0.0,-0.9,-2.2,0.0]])
loss = loss_fn(LossInputs(inputs=inputs), new, None, None, {"importance_sampling_level":"token"})
for name in [
    "probs_corr", "prob_ratio_mean", "prob_ratio_p95", "prob_ratio_p99",
    "prob_ratio_max", "clip_frac_low", "clip_frac_high", "approx_kl_old_new",
    "logprob_abs_diff_mean", "logprob_abs_diff_p95", "logprob_abs_diff_p99",
]:
    v = getattr(loss, name)
    print(name, v.item() if v is not None else None)
PY
```

Expected: all fields print finite floats.

### 5.2 Phase 6 1-step smoke

On CUDA server after applying patch:

```bash
RUN_NAME=phase6_strict_4b_telemetry_smoke \
TRAIN_STEPS=1 GROUPS_PER_STEP=1 GROUP_SIZE_K=2 \
MERGED_AGENT=/root/autodl-tmp/checkpoints/agent_sft/qwen3_4b_lora_r128/merged_4b_ckpt720 \
./scripts/launch_phase6_strict_4b_baseline.sh
```

Then inspect W&B / logs / `summary.json` / ART metrics and confirm these keys exist:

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

For a strict early step, expected rough behavior:

```text
prob_ratio_mean near 1
clip_frac_low ~0
clip_frac_high ~0
approx_kl_old_new small
logprob_abs_diff_mean/p95/p99 small relative to async k=1 comparison target
```

Do not hard-code thresholds in code yet; record observed distribution.

---

## 6. Base commit acceptance criteria

Repo-side:

- ADR and experiment notes committed.
- `scripts/phase6_full_grpo.sh` defaults to `merged_4b_ckpt720`.
- Strict 4B launcher or explicit run recipe exists and records 2-GPU topology.
- Batched runner production path has already been removed.
- ART telemetry patch is committed as a patch/doc artifact if ART itself is external.

CUDA-side:

- Actual imported ART source is patched.
- 1-step smoke emits all drift telemetry keys.
- Strict run can be launched from a clean worktree with no uncommitted code required.

---

## 7. Create branches/worktrees after acceptance

After base commit is created:

```bash
git status --short   # must be clean except ignored runtime outputs

git branch phase6/strict-4b-baseline
git worktree add ../agentic-gov-strict-4b phase6/strict-4b-baseline

git switch -c phase6/async-pipeline-trainer
```

Operational rule:

```text
../agentic-gov-strict-4b = frozen strict baseline worktree
../agentic-gov         = async PipelineTrainer development worktree
```

---

## 8. Do not do

```text
Do not start strict baseline with 8B default.
Do not start strict baseline while batched runner can still be default-selected.
Do not rely on docs saying telemetry exists; verify actual emitted keys.
Do not patch a non-imported ART checkout.
Do not change CISPO loss semantics while adding telemetry.
Do not enable sequence-level IS / GSPO.
Do not change K, GROUPS_PER_STEP, max_turns, reward formula, sampler semantics, or LoRA rank in the strict base commit.
```
