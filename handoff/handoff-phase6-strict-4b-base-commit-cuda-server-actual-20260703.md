# CUDA server actual state + base commit implementation report

> Date: 2026-07-03
> Agent: CUDA-server agent
> Handoff: handoff-phase6-strict-4b-base-commit-drift-telemetry-20260703.md
> Status: base commit changes applied, ART patched, smoke test passed

---

## 1. CUDA server actual environment

### 1.1 Hardware

```text
GPU 0: NVIDIA RTX A6000, 49140 MiB (48 GiB)
GPU 1: NVIDIA RTX A6000, 49140 MiB (48 GiB)
```

**2-GPU topology**, not 3-GPU. The main `phase6_full_grpo.sh` still defaults to
`SIM_GPU_ID=2` / `NLI_GPU_ID=2` (3-GPU), but the strict launcher overrides these.

**Known issue**: GPU 1 has ~11 GiB orphaned memory from defunct processes
(PIDs not visible in process table). vLLM default `gpu_memory_utilization=0.92`
fails on GPU 1. Workaround: `AGENT_VLLM_EXTRA_ENGINE_ARGS_JSON='{"gpu_memory_utilization":0.70}'`.
This orphaned memory may require a reboot to clear.

### 1.2 ART

```text
ART source:    /root/autodl-tmp/src/OpenPipe-ART-main
ART venv:      /root/autodl-tmp/src/OpenPipe-ART-main/.venv/bin/python
ART commit:    e7606bf92e109981d9793c6e592d2c261253f11e
ART version:   openpipe-art==0.5.18
ART git status: clean before patch (now has uncommitted telemetry patch)
```

**Deviation from handoff**: handoff expected ART commit `e363d432`, actual is
`e7606bf9`. Version `0.5.18` matches. The patch file records the actual commit.

### 1.3 Repo

```text
Repo path:     /root/agentic-gov
Git:           NOT a git repository (no .git)
```

**Deviation from handoff**: handoff assumes git repo with commits, branches,
and worktrees. On this CUDA server, the repo is a plain directory. Git init
and commit must be done on the dev machine after syncing these changes.

### 1.4 Batched runner removal

**Already done** (prerequisite satisfied):
- `phase6/art/batched_rollout.py` does not exist
- `tests/phase6/test_batched_rollout.py` does not exist
- No references to `PHASE6_LEGACY_ROLLOUT`, `batched_rollout`, or
  `_use_batched_rollout_runner` in `phase6/` code
- `train_grpo.py` uses only the legacy ART `gather_trajectory_groups` path

### 1.5 Docs status

| File | Status |
|------|--------|
| `research-proposal/adr-phase6-rollout-throughput-4b-adoption-and-stop-infra-optimization.md` | Exists |
| `docs/experiment-notes/phase6_lora_serving_cheap_fix_triage_20260702/` | Exists |
| `docs/experiment-notes/phase6_agent_stage_instr_4b_20260702_115431/` | Exists |
| `docs/experiment-notes/023-phase6-4b-adoption-agent-instrumentation-and-lora-serving-regression.md` | **NOT FOUND** |
| `docs/experiment-notes/024-phase6-strict-onpolicy-cispo-vs-grpo-and-async-drift.md` | **NOT FOUND** |

Docs 023 and 024 need to be created on the dev machine or synced from elsewhere.

---

## 2. Changes applied on CUDA server

### 2.1 `scripts/phase6_full_grpo.sh` — 4B default

```diff
-export MERGED_AGENT="${MERGED_AGENT:-/root/autodl-tmp/checkpoints/agent_sft/qwen3_8b_lora_r128/merged_artenv_peft_20260614_180212}"
+export MERGED_AGENT="${MERGED_AGENT:-/root/autodl-tmp/checkpoints/agent_sft/qwen3_4b_lora_r128/merged_4b_ckpt720}"
```

### 2.2 `scripts/launch_phase6_strict_4b_baseline.sh` — new file

Created as a thin wrapper around `phase6_full_grpo.sh`.

**Adaptation from handoff template**: handoff specified `START_NLI_SERVICE=0`,
but on this 2-GPU server with no external NLI endpoint, that would fail. Changed
to `START_NLI_SERVICE=1` with `NLI_DEVICE=cpu`, matching the known-good config
from `launch_phase6_stage_breakdown_legacy_cpu_nli.sh`.

Also added `SIM_GPU_UTIL=0.6` default (handoff template omitted this).

### 2.3 ART telemetry patch

Applied to actual imported ART source:

- `src/art/loss.py`: Added 10 optional tensor fields to `Loss` model, added
  `_masked_ratio_metrics` helper, computed raw ratio/logprob-diff metrics before CISPO
  corrections, included metrics in `Loss` return.
- `src/art/unsloth/train.py`: Added logging loop for `probs_corr` and 10 new
  drift metrics via `getattr` with None fallback.

Patch file committed to repo: `patches/art/phase6-cispo-drift-telemetry.patch`
(records actual ART commit `e7606bf9`).

> [2026-07-06 logprob_abs_diff telemetry addendum] The ART patch was extended after this original CUDA-server smoke to also log:
> `loss/logprob_abs_diff_mean`, `loss/logprob_abs_diff_p95`, `loss/logprob_abs_diff_p99`.
> The smoke results below predate that extension and verify the original 8 keys only. Next strict/async smoke should verify all 11 drift telemetry keys.

---

## 3. Smoke test results

### 3.1 CPU unit smoke (loss metrics)

```text
probs_corr       -0.5592
prob_ratio_mean   2.8612
prob_ratio_p95    2.9899
prob_ratio_p99    3.0013
prob_ratio_max    3.0042
clip_frac_low     0.0
clip_frac_high    0.0
approx_kl_old_new -1.05
```

Original smoke: all 8 pre-2026-07-06 fields print finite floats. Values match hand-computed expectations. Rerun should verify the 3 added logprob_abs_diff fields too.

### 3.2 Phase 6 1-step smoke (W&B)

Run: `p6s4b_ts4` (4 groups x K=8, 2 trainable groups after dynamic filter)

Original smoke: all 8 pre-2026-07-06 telemetry keys emitted in W&B summary:

```text
loss/prob_ratio_mean:    1.0045    (near 1.0, as expected)
loss/prob_ratio_p95:     1.0783
loss/prob_ratio_p99:     1.1671
loss/prob_ratio_max:     1.3613
loss/clip_frac_low:      0         (CISPO [0,5] range not triggered)
loss/clip_frac_high:     0
loss/approx_kl_old_new: -0.00328   (small, within-step drift)
loss/probs_corr:         0.9937    (high correlation, near on-policy)
```

Also logged: `loss/train`, `loss/entropy`, `loss/grad_norm`, `loss/kl_policy_ref`,
`loss/learning_rate`.

Behavior matches handoff expectations for strict early step.

### 3.3 Smoke test issues encountered

1. **GPU 1 orphaned memory**: ~11 GiB held by defunct processes. Required
   `gpu_memory_utilization=0.70` workaround.
2. **ZMQ IPC path too long**: RUN_NAME > 30 chars caused vLLM ZMQ socket path
   > 107 chars. Use short RUN_NAME + `TMPDIR=/root/autodl-tmp/vt`.
3. **Zero-variance groups with small K**: K=2 or K=8 with a single group can
   produce all-same-reward rollouts, which the dynamic filter drops. Need
   GROUPS_PER_STEP >= 4 to get diverse scenarios with variance.
4. **OOM with full 8x8 config**: 8 groups x K=8 training batch OOM'd on GPU 0
   (simulator 27 GiB + trainer 20 GiB > 47 GiB). Workaround: GROUPS_PER_STEP=4
   + SIM_GPU_UTIL=0.3.

**Note for strict baseline production run**: The full 8x8 config may OOM on
this 2-GPU server with the current SIM_GPU_UTIL. Options:
- Reduce SIM_GPU_UTIL to 0.3 (simulator ~14 GiB, trainer ~33 GiB)
- Reduce GROUPS_PER_STEP for the 2-GPU topology
- Or clean GPU 1 orphaned memory and run simulator on GPU 1 with agent on GPU 0

---

## 4. Remaining steps for dev machine

1. **Git init + commit**: `/root/agentic-gov` is not a git repo on this server.
   On dev machine, commit:
   - `scripts/phase6_full_grpo.sh` (4B default)
   - `scripts/launch_phase6_strict_4b_baseline.sh` (new)
   - `patches/art/phase6-cispo-drift-telemetry.patch` (new)
   - ADR and experiment notes (023, 024 still missing)

2. **Apply ART patch on dev machine**:
   ```bash
   cd <ART source root>
   git apply patches/art/phase6-cispo-drift-telemetry.patch
   ```

3. **Create worktrees** (after base commit):
   ```bash
   git branch phase6/strict-4b-baseline
   git worktree add ../agentic-gov-strict-4b phase6/strict-4b-baseline
   git switch -c phase6/async-pipeline-trainer
   ```

4. **Investigate GPU 1 orphaned memory** before production strict baseline run.

5. **OOM resolution**: decide whether to reduce SIM_GPU_UTIL or
   GROUPS_PER_STEP for the 2-GPU production topology, or restructure
   GPU assignment.

---

## 5. Files changed on CUDA server

```text
scripts/phase6_full_grpo.sh                                    (modified: 4B default)
scripts/launch_phase6_strict_4b_baseline.sh                    (new: strict launcher)
patches/art/phase6-cispo-drift-telemetry.patch                 (new: ART patch file)
/root/autodl-tmp/src/OpenPipe-ART-main/src/art/loss.py         (patched: telemetry)
/root/autodl-tmp/src/OpenPipe-ART-main/src/art/unsloth/train.py (patched: logging)
```
