# Handoff: Phase 6 batched runner removal / legacy rollout restoration

> Date: 2026-07-03  
> Primary agent: **dev-machine agent** (Mac/local repo; no GPU required)  
> CUDA-server agent: optional smoke only after sync  
> Status: ready to implement  
> Goal: remove the deprecated batched turn-boundary runner from production code without reverting unrelated throughput/stage-instrumentation work.

---

## 0. One-line objective

Surgically restore Phase 6 train/val rollout collection to the legacy ART `gather_trajectory_groups` path as the **only production path**, deleting the failed batched runner path and tests, while preserving unrelated changes from commit `b3ca807` such as stage timing, scenario sampler, vLLM args, NLI service, monitoring, and docs.

---

## 1. Context

The batched turn-boundary runner was introduced in:

```text
b3ca807 phase6: rollout throughput optimization, stage timing, batched rollout, and infra updates
```

Relevant files in that commit:

```text
phase6/art/batched_rollout.py                  # newly added; now deprecated
phase6/art/train_grpo.py                       # added switch between batched and legacy paths
phase6/art/stage_timing.py                     # keep
phase6/art/model_config.py                     # keep vLLM args pass-through
scripts/phase6_full_grpo.sh                    # keep unrelated infra improvements
tests/phase6/test_batched_rollout.py           # newly added; now remove/quarantine
```

Important: **do not `git revert b3ca807`**. That commit contains many still-needed changes:

- `phase6/art/stage_timing.py`
- `phase6/art/scenario_sampler.py`
- NLI HTTP service
- adjudicator limiter/telemetry
- vLLM engine args pass-through
- launch scripts and sync tooling
- monitoring improvements
- docs / experiment notes

Use the commit only as a reference for precise diff inspection.

---

## 2. Why this is needed

Measured results showed the batched runner is strictly worse:

```text
legacy baseline: ~538s / step
batched runner: ~1127s / step on Node A  => 2.1x slower
batched runner: ~846s / step on Node B   => 1.57x slower
```

Root cause:

1. vLLM already does continuous batching.
2. Client-side turn waves add a slowest-completion barrier.
3. Batched scheduling synchronizes trajectories into the same phase and destroys the natural overlap of legacy per-rollout execution.

ADR decision: batched runner is permanently deprecated; do not resurrect it for throughput.

---

## 3. Current bad state

Current `phase6/art/train_grpo.py` still imports and can default to the deprecated path:

```python
from phase6.art.batched_rollout import collect_batched_rollout_groups


def _use_batched_rollout_runner() -> bool:
    return not _env_bool("PHASE6_LEGACY_ROLLOUT", False)
```

This means:

```text
PHASE6_LEGACY_ROLLOUT unset => batched runner ON
PHASE6_LEGACY_ROLLOUT=1     => legacy path ON
```

That default is now dangerous and opposite of the ADR.

---

## 4. Recommended implementation

### 4.1 Use the old commit as a diff reference, not as a revert

Run:

```bash
git show --stat --name-only b3ca807 -- \
  phase6/art/batched_rollout.py \
  phase6/art/train_grpo.py \
  tests/phase6/test_batched_rollout.py

# Inspect exact train_grpo delta from pre-batched to batched.
git diff b3ca807^ b3ca807 -- phase6/art/train_grpo.py

# Optional: inspect pre-batched version for legacy collection shape.
git show b3ca807^:phase6/art/train_grpo.py > /tmp/train_grpo.pre_batched.py
```

Use this to identify the batched-specific hunks only.

Do **not** reset the file wholesale to `b3ca807^`, because current `train_grpo.py` also contains newer useful code such as sampler integration, stage breakdown, monitoring, reward shadow metrics, cleanup, and KL config.

### 4.2 Remove the production batched path

In `phase6/art/train_grpo.py`:

Remove:

```python
from phase6.art.batched_rollout import collect_batched_rollout_groups
```

Remove the helper entirely:

```python
def _use_batched_rollout_runner() -> bool:
    ...
```

Replace `collect_train_groups()` with a single legacy ART gather path:

```python
groups = await art.gather_trajectory_groups(
    art.TrajectoryGroup(
        rollout(
            model,
            scenario,
            simulator=simulator,
            reward_clients=reward_clients,
            config=rollout_config,
        )
        for _ in range(group_size_k)
    )
    for scenario in scenarios
)
return cast(list[Any], groups)
```

Keep these behaviors:

- `configure_agent_request_limiter()`
- `stage_breakdown` injection via `replace(rollout_config, stage_breakdown=stage_breakdown)`
- `art` lazy import
- one `TrajectoryGroup` per scenario, with `K=group_size_k` rollouts
- `cast(list[Any], groups)` return shape

Update the docstring to remove references to deprecated batched instrumentation, e.g.:

```python
"""Collect ART trajectory groups for selected scenarios using the legacy per-rollout gather path."""
```

### 4.3 Delete deprecated files

Delete:

```text
phase6/art/batched_rollout.py
tests/phase6/test_batched_rollout.py
```

Rationale: git history is enough. Keeping a dead scheduler in production namespace invites accidental resurrection.

### 4.4 Clean env-switch references in code/scripts

Search:

```bash
rg -n "PHASE6_LEGACY_ROLLOUT|collect_batched_rollout_groups|batched_rollout|_use_batched_rollout_runner" phase6 scripts tests
```

Expected after cleanup:

- no runtime code references to `PHASE6_LEGACY_ROLLOUT`
- no import of `phase6.art.batched_rollout`
- no tests requiring the deleted module

Docs and historical handoffs may still mention batched runner as deprecated evidence; do not rewrite history unless needed.

For `scripts/launch_phase6_stage_breakdown_legacy_cpu_nli.sh`, remove:

```bash
export PHASE6_LEGACY_ROLLOUT=1
```

or leave only as a harmless historical comment. Prefer removal to avoid implying the env var still does something.

---

## 5. Tests / validation on dev machine

Run:

```bash
python -m compileall phase6/art
python -m pytest tests/phase6/test_stage_timing.py tests/phase6/test_scenario_sampler.py tests/phase6/test_art_adapter.py
rg -n "PHASE6_LEGACY_ROLLOUT|collect_batched_rollout_groups|phase6\.art\.batched_rollout|_use_batched_rollout_runner" phase6 scripts tests
```

Expected:

```text
compileall passes
pytest passes
rg finds no runtime references
```

If pyproject uses ruff:

```bash
ruff check phase6/art tests/phase6
```

---

## 6. Optional CUDA-server smoke

After syncing to CUDA server:

```bash
MODE=train TRAIN_STEPS=1 GROUPS_PER_STEP=1 GROUP_SIZE_K=2 \
MERGED_AGENT=/root/autodl-tmp/checkpoints/agent_sft/qwen3_4b_lora_r128/merged_4b_ckpt720 \
SIM_GPU_ID=0 NLI_DEVICE=cpu START_NLI_SERVICE=0 \
./scripts/phase6_full_grpo.sh
```

Adjust env to the server’s known-good smoke configuration. The main check is that logs show normal ART per-rollout collection and no reference to batched runner.

---

## 7. Acceptance criteria

- `phase6/art/train_grpo.py` has exactly one train/val rollout collection path: ART `gather_trajectory_groups`.
- `phase6/art/batched_rollout.py` is deleted.
- `tests/phase6/test_batched_rollout.py` is deleted or quarantined outside normal test collection.
- `PHASE6_LEGACY_ROLLOUT` is no longer needed and no longer controls production behavior.
- Stage timing still works in the legacy path.
- Scenario sampler, dynamic filtering, leak guard, reward shadow metrics, KL config, and checkpoint cleanup are preserved.

---

## 8. Do not do

```text
Do not git revert b3ca807.
Do not remove stage_timing / scenario_sampler / vLLM args / NLI service.
Do not leave batched as default behind a negated env var.
Do not introduce a new scheduler.
Do not change rollout semantics, reward semantics, K, groups_per_step, max_turns, or sampler policy.
```
