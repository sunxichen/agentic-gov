# Phase 6 S3-R2 T4-R2 CUDA Task Packet

## Scope

Execute only `T4-R2` (`cuda-t4r2-b1r2`): frozen 15-step B1-R2 GRPO run with
**(a)** F1 policy-only loss-norm floor enabled and **(b)** F2 gradient
sampling surface + **Amendment A3** canary semantics.

Do not start T8/S4. Do not modify historical T4-R evidence. Do not commit
from the CUDA agent unless owner packet says otherwise.

Agent contract:

- Agent name: `cuda-t4r2-b1r2`
- Brand-new interactive Grok session
- Model: `grok-4.5`
- Reasoning effort: `high`
- Subagents: disabled
- One Phase 6 lease covering GPUs `[0, 1]`

## Blocked by

- [x] F1-V accepted (`cuda-f1v-gradnorm-ab` report)
- [x] F2 Dev accepted under A3 (offline replay)
- [x] F3 A2 + A3 in spec
- [x] Explicit A3 declaration frozen below

## Frozen Dev and F1-V lineage

- Branch: `sunxichen/phase6-rl-exp`
- F1-V evidence / experiment-note commit:
  `0cb0946e2973d3106b7e3339f9a1db84cf87ea04`
- CUDA checkout: `/root/agentic-gov`
- CUDA checkout has no `.git`; `startup_status.md` must record the packet-freeze
  Dev commit, actual rsync timestamp, and reviewed rsync summary.
- Dev → CUDA sync uses the environment-contract rsync without `--delete`.
- ART: verify the existing fully patched worktree hashes. Do not reapply patches
  to an already patched tree.

Accepted F1-V evidence:

- CUDA run:
  `/root/autodl-tmp/agentic-gov-runs/s3r2_f1v_gradnorm_ab_20260717_030920`
- Compact report:
  `phase6/artifacts/s3r2_cuda_evidence/f1v/f1v_ab_report_corrected.json`
- Report SHA256:
  `38e9310483b81a29c32b6ef11d4fb4f3c56d4c6799c157c3359088562551518d`
- OFF target max grad norm: `18.4`
- Accepted `N_norm`: **`2560`**
- ON target max grad norm: `1.59`
- Control ON/OFF median ratios: `0.681 / 0.526 / 0.630`
- `N_norm=4096` is a retained **rejected attempt** because its control median
  ratios were `0.423 / 0.324 / 0.397`.

## Frozen ART baseline and patch stack

- Exact CUDA ART commit:
  `e7606bf92e109981d9793c6e592d2c261253f11e`
- Package version: `openpipe-art==0.5.18`
- Base `src/art/loss.py` blob:
  `99719be19909ec49f6d8f916e68f24443fa15bd8`
- Source of truth:
  `docs/server-requirements-pin-20260622.md`
- Required stack order:
  `phase6-cispo-drift-telemetry.patch` →
  `phase6-tier0-grad-guard.patch` →
  `phase6-s3r2-loss-norm-floor.patch`
- Expected fully patched blobs:
  - `src/art/loss.py`:
    `935b2787be23af6e213a459b3ae509a0157bf9ca`
  - `src/art/unsloth/train.py`:
    `6b06d93ee340c2bd29fd89928f06ea4997ff3cf5`
  - `src/art/preprocessing/pack.py` remains stock:
    `dec48cbee5274851ba63cdd71ea7253c47b42c04`

Before T4-R2, record and enforce:

```bash
cd /root/autodl-tmp/src/OpenPipe-ART-main
test "$(git rev-parse HEAD)" = \
  e7606bf92e109981d9793c6e592d2c261253f11e
test "$(git rev-parse HEAD:src/art/loss.py)" = \
  99719be19909ec49f6d8f916e68f24443fa15bd8
.venv/bin/python -c \
  'from importlib.metadata import version; assert version("openpipe-art") == "0.5.18"'
test "$(git hash-object src/art/loss.py)" = \
  935b2787be23af6e213a459b3ae509a0157bf9ca
test "$(git hash-object src/art/unsloth/train.py)" = \
  6b06d93ee340c2bd29fd89928f06ea4997ff3cf5
test "$(git hash-object src/art/preprocessing/pack.py)" = \
  dec48cbee5274851ba63cdd71ea7253c47b42c04
git status --short
```

Abort T4-R2 on any mismatch. Do not regenerate or fuzz-apply the patch against
another ART revision. The only expected ART worktree modifications are
`src/art/loss.py` and `src/art/unsloth/train.py`. If a stock rebuild is needed,
export the exact pinned commit and apply, in order:

1. `phase6-cispo-drift-telemetry.patch`
2. `phase6-tier0-grad-guard.patch`
3. `phase6-s3r2-loss-norm-floor.patch`

## Frozen post-R3 pool (immutable)

Artifact root: `/root/agentic-gov/phase6/artifacts/learnability_v2`

| Artifact | SHA256 |
|---|---|
| `learnability_v2_route.jsonl` | `38163fad76b23f41877b2a092583017e948b66c5de0dce6db61ece68ab9d0af3` |
| `r3_overlay_sidecar.jsonl` | `2af03118596105829826c466bfd4f08352cc1ba7692039e1a9798a516874dfab` |

- Pool version: `learnability-v2-6dcd1ed7-r3-2af03118`
- Runtime core/easy/curriculum/diagnostic = `858/1915/0/19`
- Checkpoint: `merged_4b_ckpt720`
- K=8, groups_per_step=8, train_steps=15, seed=20260609
- Fractions 0.8/0.1/0.1 (curriculum underflow uses existing fill)

### D6 erratum (descriptive, not a pool rewrite)

- D6-promoted **total** = **26** (`v2_bucket=core` ∧ `individual≠core`)
- Rule-hit p≥7/8 **excluded** = **25**
- Sole exception (promoted but still gradient-eligible):
  **`BD-N2-007_A`** — `individual_bucket=diagnostic_queue`, effective
  `k=8 s=0 p=0.0`, pair `pair_BD-N2-007`

Dev lock file:
`phase6/artifacts/s3r2_dev_evidence/a3_d6_verification_lock.json`

## Explicit Amendment A3 declaration (required)

This packet **explicitly** declares:

1. **F2 offline gates** (already satisfied on Dev): expected all-pass < 8%
   and all-fail < 2% are over **gradient-eligible non-canary** selections.
   Overall AP/AF are observational only.
2. **Runtime canary**: easy canary is selected every step and audited with
   `canary=true`, **does not enter gradient**, and is **excluded from
   drop-gate numerator and denominator**. Canary pass/drop polarity is
   reported separately (`dynamic_filter/canary_*`).
3. **T4-R2 drop acceptance** uses **non-canary** submitted groups as the
   A2 denominators for all-fail hard / all-pass soft gates. Overall
   (including canary) is still logged for observation.

## Run root and storage

`/root/autodl-tmp` has insufficient free space for another 15-step checkpoint
run. Store the new run under persistent file storage:

```bash
export RUN_ROOT=/root/autodl-fs/agentic-gov-runs
export RUN_NAME=s3r2_t4r2_b1r2_20260717_<HHMMSS>
export RUN_DIR="$RUN_ROOT/$RUN_NAME"
mkdir -p "$RUN_DIR"
ln -s "$RUN_DIR" "/root/autodl-tmp/agentic-gov-runs/$RUN_NAME"
```

Abort rather than deleting or overwriting historical run directories. Record
`df -h` and the resolved run path in `startup_status.md`.

## Exact training environment

The process must export these values. Do not rely on tee-only dumps:

```bash
export REPO=/root/agentic-gov
export ART_SRC=/root/autodl-tmp/src/OpenPipe-ART-main
export PYTHON_BIN="$ART_SRC/.venv/bin/python"
export PYTHONPATH="$REPO/src:$REPO:${PYTHONPATH:-}"
export PATH="$ART_SRC/vllm_runtime/.venv/bin:$PATH"

export RUN_NAME=s3r2_t4r2_b1r2_20260717_<HHMMSS>
export RUN_DIR=/root/autodl-fs/agentic-gov-runs/$RUN_NAME
export ART_DIR="$RUN_DIR/.art"
export ART_MODEL_NAME="agent-grpo-$RUN_NAME"
export ART_PROJECT=agentic-gov-phase6-grpo

export MERGED_AGENT=/root/autodl-tmp/checkpoints/agent_sft/qwen3_4b_lora_r128/merged_4b_ckpt720
export STREAM1=/root/autodl-tmp/data/stream1_v1.0
export TRAIN_STEPS=15
export GROUPS_PER_STEP=8
export GROUP_SIZE_K=8
export MAX_TRAIN_TASKS=858
export VAL_INTERVAL_STEPS=0
export MAX_TURNS=15
export AGENT_TEMP=1.0
export AGENT_TOP_P=0.95
export AGENT_MAX_TOKENS=1024
export AGENT_MAX_CONCURRENT_REQUESTS=64
export SIM_MAX_MODEL_LEN=8192
export AGENT_VLLM_EXTRA_ENGINE_ARGS_JSON='{"gpu_memory_utilization":0.70}'

export PHASE6_LOSS_NORM_FLOOR=1
export PHASE6_LOSS_NORM_N=2560
export PHASE6_F2_DESAT_SURFACE=1
export LEARNABILITY_POOL_ENABLED=1
export LEARNABILITY_V2_ROUTE_PATH=/root/agentic-gov/phase6/artifacts/learnability_v2/learnability_v2_route.jsonl
export LEARNABILITY_SELECTION_AUDIT_PATH=$RUN_DIR/selection_audit.jsonl
export LEARNABILITY_V2_T7_TASK_PATH=/root/agentic-gov/phase6/data/hard_instances_v1/hard_tasks_v1.jsonl
export LEARNABILITY_V2_T7_MANIFEST_PATH=/root/autodl-tmp/agentic-gov-runs/s3_t7_hard_probe_20260715_143403/classification/training_manifest.jsonl
export LEARNABILITY_REQUIRE_FULL_COVERAGE=1
export LEARNABILITY_ALLOW_LEGACY_FALLBACK=0
export LEARNABILITY_LEARNABLE_FRACTION=0.8
export LEARNABILITY_EASY_CANARY_FRACTION=0.1
export LEARNABILITY_CURRICULUM_BRIDGE_FRACTION=0.1

export VARIANCE_AWARE_SAMPLING=1
export LR=1e-5
export LR_SCHEDULE=cosine_decay
export LR_START=1e-5
export LR_END=3e-6
export KL_PENALTY_COEF=0.08
export ART_ROLLOUT_WEIGHTS_MODE=merged
export SEED=20260609

export PHASE6_GRAD_GUARD_ENABLED=1
export PHASE6_GRAD_GUARD_ROLLING_WINDOW=20
export PHASE6_GRAD_GUARD_MIN_HISTORY=3
export PHASE6_GRAD_GUARD_MULTIPLIER=10.0
export PHASE6_GRAD_GUARD_ABS_FLOOR=2.0
export PHASE6_GRAD_GUARD_SKIP_WARN_WINDOW=20
export PHASE6_GRAD_GUARD_SKIP_WARN_THRESHOLD=3

export PHASE6_TRAIN_FUSE_ENABLED=1
export PHASE6_FUSE_CALIBRATION_ENABLED=1
export PHASE6_FUSE_CALIBRATION_STEPS=10
export PHASE6_FUSE_FORMAT_FAILURE_THRESHOLD=0.05
export PHASE6_FUSE_HARD_VIOLATION_THRESHOLD=0.05
export PHASE6_FUSE_QUALITY_CONSECUTIVE_STEPS=2
export PHASE6_FUSE_PROBE_ENABLED=1
export PHASE6_FUSE_PROBE_TASK_COUNT=50
export PHASE6_FUSE_GRAD_NORM_MULTIPLIER=7.0
export PHASE6_FUSE_GRAD_NORM_ABS_FLOOR=2.0
export PHASE6_FUSE_GRAD_NORM_CONSECUTIVE_STEPS=2
export PHASE6_FUSE_GRAD_NORM_MIN_HISTORY=5
export PHASE6_FUSE_ENTROPY_MULTIPLIER=2.5
export PHASE6_FUSE_ENTROPY_ABS_FLOOR=0.8
export PHASE6_FUSE_ENTROPY_CONSECUTIVE_STEPS=2
export PHASE6_FUSE_ENTROPY_MIN_HISTORY=5
export PHASE6_FUSE_PROB_RATIO_MAX_THRESHOLD=4.0
export PHASE6_FUSE_CLIP_FRAC_HIGH_THRESHOLD=0.001
```

Launch only after writing secret-free `task_packet.md`, `config.env`,
`startup_status.md`, and `gpu_lease.json`:

```bash
bash /root/agentic-gov/scripts/launch_phase6_strict_4b_tier0.sh
```

## Dev offline reference (must match composition)

From frozen replay seed 20260609 (A3):

| Metric | Value |
|---|---|
| gradient expected all-pass | 5.730% |
| gradient expected all-fail | 1.504% |
| overall expected all-pass (obs.) | 15.873% |
| overall expected all-fail (obs.) | 1.316% |
| selection 15×8 | core 105 + easy_canary 15 |

Artifact: `phase6/artifacts/s3r2_dev_evidence/f2_15step_replay.json`

## Frozen acceptance (A2 + A3)

- [ ] 15/15 outer steps; no OOM / fatal hang
- [ ] **all-fail drop < 5%** on **non-canary** submitted groups
- [ ] **all-pass drop < 15% soft** on **non-canary** (over → accepted-with-action + D8)
- [ ] overall (incl. canary) reported, not a hard gate
- [ ] residual: `mean(11-15) > 0` and
      `mean(11-15) >= mean(1-5) - 0.02`
- [ ] any single-step residual `< -0.15` has a dedicated selection/gradient
      attribution section
- [ ] every-step reward finite and `>= 0.35`
- [ ] every-step format-failure and hard-violation rates each `<= 0.05`;
      no quality fuse
- [ ] actual grad-guard skip rate `<= 0.02`
- [ ] per outer step, skipped distinct groups `<= 1`; one group has at most
      `K=8` skips; consecutive full-group skip steps are operational failure
- [ ] every skip includes `seq_len` and `assistant_tokens`
- [ ] F1: no batch `grad_norm > 10` without dedicated attribution section
- [ ] selection_audit exactly 120 rows with `gradient_eligible` / `canary` /
      `sampling_weight`; composition is core 105 + easy_canary 15
- [ ] run dir complete; lease released; GPU idle

Required run evidence includes `task_packet.md`, secret-free `config.env`,
`gpu_lease.json`, `startup_status.md`, `final_status.md`,
`b1r2_report.{json,md}`, `run_report.{json,md}`, `handoff.json`,
`selection_audit.jsonl`, exact launch environment, attempt isolation, durable
ART history/checkpoint lineage, compact checksums, and post-run process/GPU
idle proof.

## CUDA environment

Same split env as T4-R (train `.venv` + vLLM runtime on PATH). See
`phase6/tickets/cuda-server-environment-phase6-tier1-tier2-20260713.md`.

## Explicit non-goals

- No pool row edits / bucket rewrites
- No silent reintroduction of canary into drop gates
- No T4-R re-judgment
- F5 DAPO-lite only if post-run gate triggers
