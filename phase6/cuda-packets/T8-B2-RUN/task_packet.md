# Phase 6 S4 T8 CUDA Task Packet — B2 Train Only (`cuda-t8-b2-run`)

> **Lineage status (fail-closed):** scientific freeze parent **unchanged**.
> `implementation_base = e5fa874aa88dfdfce217835e6ff166bd62708b40`.
> `packet_freeze_commit = 52d2667eb0f8693a3363ab215392c72ab7f3b184` (scientific freeze parent).
> `sync_lineage` = orchestrator-supplied `EXPECTED_SYNC_LINEAGE` at rsync → remote `.dev-lineage`.
> Content: `s4_t8_packet_manifest.sha256`.
> **Operational recovery (2026-07-18):** prior attempt
> `s4_t8_b2_20260718_063357` is immutable **FAIL_CLOSED**; eval remains blocked;
> fresh local-disk 50-step SFT cold start only (see below).
> **Do not** require `.dev-lineage == packet_freeze_commit` (commit self-hash impossible).

## Immutable prior attempt (FAIL_CLOSED)

| Field | Value |
|---|---|
| Run name | `s4_t8_b2_20260718_063357` |
| Remote dir | `/root/autodl-fs/agentic-gov-runs/s4_t8_b2_20260718_063357` |
| Compact import | `phase6/artifacts/s4_cuda_evidence/t8_b2_failed_20260718_063357/` |
| Result | **FAIL_CLOSED** — `minloop_launcher` **rc=139** SIGSEGV after step 11 gather+pack |
| History | 11/50 rows; selection_audit 96/400 |
| Main frame | `datasets/arrow_dataset.py:2848` `_getitem` (query_table path); no OOM/kernel error |
| Checkpoints 0010/0011 | **forensic only** — never resume; 0011 completeness uncertain |
| Lease | released; GPUs idle; eval **not** started |

Do **not** delete the remote failed run from this agent. Orchestrator may delete
only after reviewing the imported compact evidence.

## Scope

Execute **only** `cuda-t8-b2-run`: frozen **50 total outer-step** Tier 1 B2 GRPO
from the pre-RL **SFT** checkpoint on the post-R3 learnability-v2 pool with the
T4-R2-accepted **F1 + F2/A3 + Tier 0** surface.

**Do not eval.** Do not start `cuda-t8-b2-eval` until this unit archives a
complete handoff and releases the lease.
**Do not** resume T4-R2 weights. **Do not** resume failed-run checkpoints
0010/0011. **Do not** implement/start F5. **Do not** enable T12/D8 rolling
rescreen. **Do not** start S5+ / T9–T13.
**Do not** modify historical T4-R2 / S3-R3 evidence or rejudge residual gate-v1.
**Do not** rewrite the historical FAIL_CLOSED verdict of `s4_t8_b2_20260718_063357`.

Agent contract:

- Agent name: `cuda-t8-b2-run`
- Brand-new interactive Grok session
- Model: `grok-4.5`
- Reasoning effort: `high`
- Subagents: disabled
- One Phase 6 lease covering GPUs **`[0, 1]`** only while this unit runs
- Secret scan clean before launch and before evidence return

## Blocked by

- [x] S3-R3 accepted under A4
      (`handoff/handoff-phase6-s3r3-a4-acceptance-20260718.md`)
- [x] S4 scientific freeze parent `packet_freeze_commit=52d2667…`
- [x] Lineage-pin edits: three-field contract + packet content manifest
- [x] Owner-approved S4 opening (this packet)
- [x] Prior attempt `s4_t8_b2_20260718_063357` archived as FAIL_CLOSED compact evidence
- [ ] Orchestrator sets `EXPECTED_SYNC_LINEAGE` and rsyncs without `--delete`
      (recovery packet tree + updated `s4_t8_packet_manifest.sha256`)
- [ ] Remote `.dev-lineage` equals `EXPECTED_SYNC_LINEAGE` (40-hex; ≠ implementation_base)
- [ ] Packet manifest preflight green
- [ ] CUDA server powered on; env contract re-verified
- [ ] Both GPUs idle; no residual Phase 6 processes
- [ ] Local disk free space sufficient under `/root/autodl-tmp` for full 50-step run

## Frozen scientific framing (required)

1. **Start = SFT cold start.** Path
   `/root/autodl-tmp/checkpoints/agent_sft/qwen3_4b_lora_r128/merged_4b_ckpt720`.
   Identity `pre-rl-sft:qwen3-4b:checkpoint-720:merged_4b_ckpt720`.
   Spec **D17**. Prior S3-R3 A4 measured T4-R2 final vs SFT separately; that does
   **not** authorize weight inheritance into B2.
2. **`TRAIN_STEPS=50` means TOTAL outer steps from that SFT start** on a
   **fresh** `ART_MODEL_NAME`.
   Forbidden interpretations:
   - 50 **additional** steps after T4-R2’s 15
   - 35 “remaining” steps to complete a 50-step lineage from T4-R2
   - resume / continue ART state under
     `s3r2_t4r2_b1r2_20260717_143808`
3. **Primary efficacy is not decided in this unit.** Absolute late residual is
   diagnostic only (A4-1). Hard-val bootstrap superiority is `cuda-t8-b2-eval`.
4. **A3 canary contract** must be explicit: easy canary selected + audited every
   step with `canary=true`, **excluded from gradient**, **excluded from drop-gate
   num/den**. Overall incl. canary is observational.
5. **Historical T4-R2 residual gate-v1 remains REJECT.** Do not recompute accept.

## Frozen Dev lineage (three-field contract; no self-hash)

| Field | Value | Role |
|---|---|---|
| `implementation_base` | `e5fa874aa88dfdfce217835e6ff166bd62708b40` (`e5fa874`) | Reviewed **code** base only |
| `packet_freeze_commit` | `52d2667eb0f8693a3363ab215392c72ab7f3b184` (`52d2667`) | Scientific freeze **parent** that introduced S4 ticket/packets/evidence |
| `sync_lineage` | orchestrator `EXPECTED_SYNC_LINEAGE` | Clean Dev HEAD of the **lineage-pin** commit; written to remote `.dev-lineage` |

- Branch: `sunxichen/phase6-rl-exp`
- Ticket: `phase6/tickets/tickets-phase6-s4-t8-b2-20260718.md`
- Freeze lock: `phase6/artifacts/s4_t8_dev_evidence/s4_t8_dev_freeze_lock.json`
- Packet manifest: `phase6/artifacts/s4_t8_dev_evidence/s4_t8_packet_manifest.sha256`
- Stage plan: S4 current / Dev freeze **COMPLETE** / CUDA pending power-on
- CUDA checkout: `/root/agentic-gov` (no `.git` expected)

### Fail-closed lineage + content preflight (abort before lease / launch)

Orchestrator **must** export before any CUDA agent launch:

```bash
# Full 40-hex clean Dev HEAD of the lineage-pin commit (contains these pin edits).
# Written identically to remote /root/agentic-gov/.dev-lineage at rsync time.
export EXPECTED_SYNC_LINEAGE=<40_hex_lineage_pin_commit>
```

```bash
REPO=/root/agentic-gov
IMPLEMENTATION_BASE=e5fa874aa88dfdfce217835e6ff166bd62708b40
PACKET_FREEZE_COMMIT=52d2667eb0f8693a3363ab215392c72ab7f3b184
LOCK=$REPO/phase6/artifacts/s4_t8_dev_evidence/s4_t8_dev_freeze_lock.json
MANIFEST=$REPO/phase6/artifacts/s4_t8_dev_evidence/s4_t8_packet_manifest.sha256
test -f "$LOCK"
test -f "$MANIFEST"

# 0) Orchestrator-supplied sync lineage required
if [ -z "${EXPECTED_SYNC_LINEAGE:-}" ]; then
  echo "FATAL: EXPECTED_SYNC_LINEAGE unset (orchestrator must supply sync_lineage)" >&2
  exit 1
fi
if ! printf '%s' "$EXPECTED_SYNC_LINEAGE" | grep -Eq '^[0-9a-f]{40}$'; then
  echo "FATAL: EXPECTED_SYNC_LINEAGE must be 40 lowercase hex chars: $EXPECTED_SYNC_LINEAGE" >&2
  exit 1
fi
if [ "$EXPECTED_SYNC_LINEAGE" = "$IMPLEMENTATION_BASE" ]; then
  echo "FATAL: EXPECTED_SYNC_LINEAGE must differ from implementation_base" >&2
  exit 1
fi

# 1) Freeze lock packet_freeze_commit must be scientific freeze parent 52d2667…
GOT_PFC="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["lineage_contract"]["packet_freeze_commit"])' "$LOCK")"
if [ "$GOT_PFC" != "$PACKET_FREEZE_COMMIT" ]; then
  echo "FATAL: freeze lock packet_freeze_commit=$GOT_PFC != $PACKET_FREEZE_COMMIT" >&2
  exit 1
fi
# 2) Packet content manifest (independent of commit self-hash)
cd "$REPO"
while read -r exp path; do
  [ -z "$exp" ] && continue
  case "$exp" in \#*) continue ;; esac
  test -f "$path" || { echo "FATAL: missing $path" >&2; exit 1; }
  got="$(sha256sum "$path" | awk '{print $1}')"
  if [ "$got" != "$exp" ]; then
    echo "FATAL: manifest mismatch $path" >&2
    echo "  expected $exp" >&2
    echo "  got      $got" >&2
    exit 1
  fi
  echo "manifest_ok $path $got"
done < "$MANIFEST"

# 3) .dev-lineage must equal orchestrator EXPECTED_SYNC_LINEAGE (NOT packet_freeze_commit)
test -f "$REPO/.dev-lineage"
DEV_LINEAGE="$(tr -d '[:space:]' <"$REPO/.dev-lineage")"
if [ "$DEV_LINEAGE" != "$EXPECTED_SYNC_LINEAGE" ]; then
  echo "FATAL: .dev-lineage=$DEV_LINEAGE != EXPECTED_SYNC_LINEAGE=$EXPECTED_SYNC_LINEAGE" >&2
  exit 1
fi
if [ "$DEV_LINEAGE" = "$IMPLEMENTATION_BASE" ]; then
  echo "FATAL: .dev-lineage must not be bare implementation_base" >&2
  exit 1
fi
# Explicitly do NOT require DEV_LINEAGE == PACKET_FREEZE_COMMIT (self-hash impossible)
```

After rsync: orchestrator writes `.dev-lineage` = **`EXPECTED_SYNC_LINEAGE`**
(= clean lineage-pin commit HEAD), plus `startup_status.md` with rsync
timestamp/file count, `implementation_base`, `packet_freeze_commit=52d2667…`,
and `sync_lineage=EXPECTED_SYNC_LINEAGE`. Abort if `.dev-lineage` ≠
`EXPECTED_SYNC_LINEAGE`.

Dev → CUDA sync (from Dev machine only; CUDA agent does not invent sync;
**only after** lineage-pin commit exists and orchestrator sets `EXPECTED_SYNC_LINEAGE`):

```bash
# dry-run first, then real; NEVER --delete
rsync -rlptz --itemize-changes \
  --exclude-from=.syncignore.common \
  --exclude-from=.syncignore.cuda \
  --exclude='**/.l3_cache/' \
  --exclude='phase3/eval_result/' \
  --exclude='phase4/eval_result/' \
  --exclude='phase6/runs/' \
  --exclude='wandb/' \
  ./ autodl_digitalcnzz:/root/agentic-gov/
```

## Frozen ART baseline and patch stack

Identical to accepted T4-R2:

| Item | Value |
|---|---|
| ART commit | `e7606bf92e109981d9793c6e592d2c261253f11e` |
| Package | `openpipe-art==0.5.18` |
| Base `loss.py` blob | `99719be19909ec49f6d8f916e68f24443fa15bd8` |
| Patched `loss.py` | `935b2787be23af6e213a459b3ae509a0157bf9ca` |
| Patched `unsloth/train.py` | `6b06d93ee340c2bd29fd89928f06ea4997ff3cf5` |
| Stock `pack.py` | `dec48cbee5274851ba63cdd71ea7253c47b42c04` |
| Patch order | cispo-drift → tier0-grad-guard → s3r2-loss-norm-floor |

```bash
cd /root/autodl-tmp/src/OpenPipe-ART-main
test "$(git rev-parse HEAD)" = e7606bf92e109981d9793c6e592d2c261253f11e
test "$(git rev-parse HEAD:src/art/loss.py)" = 99719be19909ec49f6d8f916e68f24443fa15bd8
.venv/bin/python -c 'from importlib.metadata import version; assert version("openpipe-art") == "0.5.18"'
test "$(git hash-object src/art/loss.py)" = 935b2787be23af6e213a459b3ae509a0157bf9ca
test "$(git hash-object src/art/unsloth/train.py)" = 6b06d93ee340c2bd29fd89928f06ea4997ff3cf5
test "$(git hash-object src/art/preprocessing/pack.py)" = dec48cbee5274851ba63cdd71ea7253c47b42c04
git status --short
```

Abort on mismatch. Do not fuzz-reapply patches against another revision.

## Frozen pool (immutable)

Artifact root: `/root/agentic-gov/phase6/artifacts/learnability_v2`

| Artifact | SHA-256 |
|---|---|
| `learnability_v2_route.jsonl` | `38163fad76b23f41877b2a092583017e948b66c5de0dce6db61ece68ab9d0af3` |
| `r3_overlay_sidecar.jsonl` | `2af03118596105829826c466bfd4f08352cc1ba7692039e1a9798a516874dfab` |
| T7 hard tasks (repo) | `88ab66f5c30519a1114febf31ad353321ded29406aeae1b035369374155daaac` |

- Pool version: `learnability-v2-6dcd1ed7-r3-2af03118`
- Runtime core/easy/curriculum/diagnostic = `858/1915/0/19`
- T7 training manifest (CUDA, from accepted T7):
  `/root/autodl-tmp/agentic-gov-runs/s3_t7_hard_probe_20260715_143403/classification/training_manifest.jsonl`
- D6 erratum unchanged (descriptive): promoted total 26; p≥7/8 exclude 25;
  exception `BD-N2-007_A` remains gradient-eligible

### Offline selection reference

| Horizon | Artifact | Role |
|---|---|---|
| 15-step A3 accepted | `phase6/artifacts/s3r2_dev_evidence/f2_15step_replay.json` | surface acceptance |
| 50-step observational | `phase6/artifacts/s4_t8_dev_evidence/f2_50step_replay.json` | preflight composition |

50-step offline (seed 20260609): core **349**, easy_canary **51**, curriculum **0**;
gradient expected AP/AF ≈ **0.04416 / 0.02222**.
Do **not** reject the surface for 50-step offline AF>2% — A3 gate horizon is 15-step.

## Explicit Amendment A3 declaration (required)

1. F2 offline gates already accepted on 15-step gradient non-canary surface.
2. Runtime canary: selected + `canary=true` audit; **no gradient**; **excluded
   from drop-gate numerator and denominator**; polarity reported separately.
3. T8-B2 drop acceptance uses **non-canary** submitted groups for AF hard /
   AP soft. Overall incl. canary is observational only.

## Run root and storage (operational recovery — local active I/O)

**Active training I/O must be on local disk.** Network FS is archive-only after stop.

```bash
# ACTIVE run root = local disk (required)
export RUN_ROOT=/root/autodl-tmp/agentic-gov-runs
export RUN_NAME=s4_t8_b2_$(date -u +%Y%m%d_%H%M%S)
export RUN_DIR=$RUN_ROOT/$RUN_NAME
mkdir -p "$RUN_DIR"

# ART / tensors / checkpoints / W&B / Triton / tmp all live under $RUN_DIR on local disk.
# FORBIDDEN: symlink $RUN_DIR (or any of ART/tensors/checkpoints/W&B/Triton/tmp)
#            onto /root/autodl-fs for the active training run.
```

### Archive-only use of `/root/autodl-fs` (after stop)

Persistent file storage is **archive-only after the run stops** (success or
fail-closed). Allowed post-stop copies:

1. Compact evidence tree (same class as Dev import: status/config/logs excerpts,
   selection_audit, history.jsonl, hashes — not per-step training I/O dumps).
2. Final **successful** adapter/checkpoint **hash** always; adapter payload only
   if required for disaster recovery of an operationally passed run.

**Forbidden on network FS during training:** per-step ART tensors, trajectory
parquet, live checkpoints, W&B, Triton cache, TMP, or any active training I/O
path via symlink.

Abort rather than deleting/overwriting historical run dirs (including the
failed `s4_t8_b2_20260718_063357`, T4-R2, and S3-R3). Record `df -h` for both
`/root/autodl-tmp` and `/root/autodl-fs` in `startup_status.md`.

## Exact training environment

Export these values (process environment, not tee-only dumps):

```bash
export REPO=/root/agentic-gov
export ART_SRC=/root/autodl-tmp/src/OpenPipe-ART-main
export PYTHON_BIN="$ART_SRC/.venv/bin/python"
export PYTHONPATH="$REPO/src:$REPO:${PYTHONPATH:-}"
export PATH="$ART_SRC/vllm_runtime/.venv/bin:$PATH"
export HF_HOME=/root/autodl-tmp/hf-home
export TRANSFORMERS_CACHE=/root/autodl-tmp/hf-home/transformers

export RUN_ROOT=/root/autodl-tmp/agentic-gov-runs
export RUN_NAME=s4_t8_b2_<YYYYMMDD_HHMMSS>
export RUN_DIR=$RUN_ROOT/$RUN_NAME
export ART_DIR="$RUN_DIR/.art"
export ART_MODEL_NAME="agent-grpo-$RUN_NAME"
export ART_PROJECT=agentic-gov-phase6-grpo
# WANDB_DIR / TMPDIR / TRITON_CACHE_DIR must resolve under $RUN_DIR on local disk
# (launch script defaults OK if RUN_DIR is local; do not point them at autodl-fs).

export MERGED_AGENT=/root/autodl-tmp/checkpoints/agent_sft/qwen3_4b_lora_r128/merged_4b_ckpt720
export STREAM1=/root/autodl-tmp/data/stream1_v1.0

# TOTAL outer steps from SFT cold start — not additional
export TRAIN_STEPS=50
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

# Keep A4 residual accounting OFF (default). Residual is not primary for B2 train.
unset PHASE6_A4_RESIDUAL_ACCOUNTING || true
# Do NOT set any T12 / D8 online rescreen enable flags.
```

### Proxy (agent process only; never write secrets into repo)

```bash
export HTTP_PROXY=http://127.0.0.1:7890
export HTTPS_PROXY=http://127.0.0.1:7890
export ALL_PROXY=socks5h://127.0.0.1:7890
export http_proxy="$HTTP_PROXY"
export https_proxy="$HTTPS_PROXY"
export all_proxy="$ALL_PROXY"
export NO_PROXY=localhost,127.0.0.1
export no_proxy="$NO_PROXY"
```

Verify proxy port is listening before Grok/tooling that needs egress. Training
model weights are local; proxy is for agent tooling, not weight download.

## Preflight (fail-closed)

1. Secret scan of packet/env/scripts; abort if secrets found.
2. **Lineage + manifest preflight above:** `packet_freeze_commit=52d2667…`;
   packet manifest matches; `.dev-lineage` equals **`EXPECTED_SYNC_LINEAGE`**
   (not bare `implementation_base`; **not** required equal to `packet_freeze_commit`).
3. ART hashes as above.
4. Pool route/overlay/T7 task SHAs as above.
5. `test -d "$MERGED_AGENT"`; record path.
6. T7 training manifest exists.
7. Stream1 dataset root exists for train loader:
   `/root/autodl-tmp/data/stream1_v1.0` (train uses dataset root; free_rollout
   flat corpus is eval-only).
8. Both GPUs idle; no residual `train_grpo` / `minloop` / `vllm` / `ray` /
   `torchrun` / free_rollout from other Phase 6 units.
9. Write `gpu_lease.json` claiming `[0,1]` for `cuda-t8-b2-run` only.
10. Write secret-free `config.env` + copy this packet into `$RUN_DIR`.

## Launch

```bash
bash /root/agentic-gov/scripts/launch_phase6_strict_4b_tier0.sh
```

Monitor until 50/50 or fuse/stop. Do not start eval from this agent.

## Bounded automatic retry (operational/runtime only)

Owner permits **at most one** automatic retry if the **first fresh local-disk**
recovery attempt fails from the **same operational/runtime class** as the known
failure (process crash / SIGSEGV / launcher rc outside scientific fuse path;
not a quality-fuse REJECT).

### Retry requirements (all mandatory)

1. **New** `RUN_NAME` timestamp and **new** `ART_MODEL_NAME` derived from it.
2. **Fresh from SFT** cold start only — never resume any partial checkpoint
   (including failed-run 0010/0011, any recovery-attempt checkpoint, or T4-R2).
3. **Exactly 50 total** outer steps again. **Never count partial steps** from a
   failed attempt toward the 50.
4. Preserve compact failure evidence for the failed attempt (local compact dir
   + import path class under `phase6/artifacts/s4_cuda_evidence/…`) before retry.
5. **Release lease cleanly**, confirm GPUs idle / no residual procs, then
   **reclaim** a new lease for the retry.
6. Unchanged scientific surface: seed / K / LR / KL / pool / F1 / F2 / A3 / fuses.
7. Retry still uses **local** `RUN_ROOT=/root/autodl-tmp/agentic-gov-runs`.

### Retry is **forbidden** (fail-closed immediately; owner review) when

- Second failure after the one permitted automatic retry
- Scientific / quality fuse trip (format/hard/reward/grad gates as frozen)
- Hash / lineage / secret-scan failure
- OOM (distinct from SIGSEGV/runtime segfault class)
- Ambiguous failure class (cannot confidently classify as operational/runtime)
- Any temptation to resume checkpoints or “continue” partial steps

Maximum automatic retries for this recovery packet: **1**. After that, stop
fail-closed with evidence; do not invent further retries.

## Frozen acceptance (this unit only)

- [ ] 50/50 outer steps; no OOM / fatal hang
- [ ] non-canary **all-fail drop < 5%**
- [ ] non-canary **all-pass drop < 15% soft** (over → accepted-with-action note only)
- [ ] overall AP/AF/drop reported observationally
- [ ] every-step reward finite and `>= 0.35`
- [ ] every-step format-failure & hard-violation each `<= 0.05`; no quality fuse
- [ ] grad-guard actual skip rate `<= 0.02`
- [ ] per outer step: distinct groups with skip `<= 1`; skips/group `<= 8`;
      no consecutive full-group skip steps
- [ ] every skip includes `seq_len` and `assistant_tokens`
- [ ] F1: no batch `grad_norm > 10` without attribution section
- [ ] `selection_audit.jsonl` exactly **400** rows with required canary fields
- [ ] checkpoint lineage: start SFT + final adapter relative path + SHA-256
- [ ] F5 triad recorded; **F5 not implemented / not started**
- [ ] residual metrics if present labeled **diagnostic only**
- [ ] lease released; GPUs idle; residual processes none
- [ ] compact evidence returned **without** multi-GB weights

## Required evidence (compact return)

Under `$RUN_DIR` and a compact import tree (e.g.
`phase6/artifacts/s4_cuda_evidence/t8_b2_run/` when imported to Dev):

- `task_packet.md`, secret-free `config.env`, `gpu_lease.json`
- `startup_status.md`, `final_status.md`
- `b2_report.{json,md}` / `run_report.{json,md}`
- `handoff.json` with `next_execution_unit=T8-eval` only if operational gates allow
- `selection_audit.jsonl` + SHA
- ART `history.jsonl` path + final adapter SHA (hash only in compact)
- `input_hashes.txt`, `artifact_manifest.sha256`
- preflight secret scans; post-run process/GPU idle proof
- F5 triad evaluation JSON (triggered=false expected path; still record)

### `handoff.json` minimum fields

```json
{
  "ticket": "T8",
  "execution_unit": "T8-run",
  "agent": "cuda-t8-b2-run",
  "implementation_base": "e5fa874aa88dfdfce217835e6ff166bd62708b40",
  "packet_freeze_commit": "52d2667eb0f8693a3363ab215392c72ab7f3b184",
  "sync_lineage": "<EXPECTED_SYNC_LINEAGE / .dev-lineage>",
  "dev_lineage": "<must equal EXPECTED_SYNC_LINEAGE>",
  "run_name": "<RUN_NAME>",
  "run_dir": "<RUN_DIR>",
  "train_steps_total": 50,
  "step_semantics": "total_from_sft_cold_start",
  "start_checkpoint": "/root/autodl-tmp/checkpoints/agent_sft/qwen3_4b_lora_r128/merged_4b_ckpt720",
  "final_adapter_sha256": "<sha>",
  "final_adapter_path": "<remote path>",
  "pool_version": "learnability-v2-6dcd1ed7-r3-2af03118",
  "passed_operational": true,
  "next_execution_unit": "T8-eval",
  "f5_triggered": false,
  "f5_implemented": false
}
```

## Cleanup

1. Stop all train/vLLM/NLI children.
2. Release lease with timestamp; confirm both GPUs idle.
3. Do not delete `$RUN_DIR`.
4. Compact return excludes weights/caches; include SHAs only.
5. Do **not** claim eval lease from this agent.

## Explicit non-goals

- No `cuda-t8-b2-eval` execution until a **successful** 50/50 operational handoff
- No F5 / T12 / S5+ / T9–T13
- No pool row edits / no scientific parameter changes
- No historical rejudgment (T4-R2 residual REJECT; failed T8 attempt FAIL_CLOSED)
- No resume of `s4_t8_b2_20260718_063357` checkpoints 0010/0011
- No network-FS active training I/O / no autodl-fs symlink for ART/tensors/ckpts/W&B/Triton/tmp
- No source-code change and no Arrow dummy-dataset patch in this recovery
- No commit/push unless owner explicitly orders (default: no)

## CUDA environment

`phase6/tickets/cuda-server-environment-phase6-tier1-tier2-20260713.md`
(2× RTX 4090 actual topology; record real GPU names).
