# Phase 6 S3-R3 / Amendment A4 CUDA Task Packet — Paired Checkpoint Eval Only

## Scope

Execute only `cuda-s3r3-a4-paired-eval`: **paired free-rollout evaluation** of

1. **Arm A (SFT start):** merged SFT base only (`merged_4b_ckpt720`), no agent LoRA
2. **Arm B (T4-R2 final):** **same** merged SFT base **plus**
   `--agent-lora-path` → frozen T4-R2 step-0015 adapter
   SHA-256 `ef3389856fbf5e8657e4cb68eae8a7ff0132f6149d5271bc080a282742f1bc98`

on the **frozen recovery task panel** with **identical** rollout contract and
**K=16**, dual-GPU sharded free_rollout (proven R3 stack).

**Do not train.** Do not start T8/S4/F5. Do not modify historical T4-R2 residual
evidence or rejudge its frozen gate-v1 REJECT. Do not invent a merge/serve path
for Arm B. Do not commit from the CUDA agent unless owner packet says otherwise.

Agent contract:

- Agent name: `cuda-s3r3-a4-paired-eval`
- Brand-new interactive Grok session
- Model: `grok-4.5`
- Reasoning effort: `high`
- Subagents: disabled
- One Phase 6 lease covering GPUs **`[0, 1]`**
- Secret scan must be clean before launch and before evidence return

## Blocked by

- [x] S3-R2 closed with T4-R2 REJECT frozen
  (`handoff/handoff-phase6-s3r2-acceptance-20260717.md`)
- [x] Amendment A4 written into main spec (prospective only)
- [x] Dev recovery manifest + T7 supplemental + GPU shards frozen
  (`phase6/artifacts/s3r3_a4_dev_evidence/`)
- [x] Paired-eval analyzer + free_rollout supplemental path unit tests green
- [ ] CUDA server powered on and environment contract re-verified

## Explicit scientific framing (required)

1. Historical T4-R2 under residual gate v1 remains **REJECT**. Operational
   gates passed; efficacy is **INCONCLUSIVE** until this paired eval completes.
2. Absolute `late residual > 0` is **not** the primary efficacy gate
   (Amendment A4-1). Do not recompute residual accept/reject for T4-R2.
3. Primary efficacy: prospective paired superiority on the non-canary panel —
   family-clustered 95% CI lower bound of mean task-level Δ(rollout success
   rate) **> 0**, plus hard safety/quality gate.
4. Canary panel is **observational only**.
5. Do **not** claim step-1 residual estimates a null; do **not** quantify
   winner's-curse; do **not** treat T4-R vs T4-R2 as a clean natural experiment.
6. **Pairing is not free_rollout RNG-seed identity.** `free_rollout_eval` does
   **not** consume a global `SEED`. Arms are paired by **identical task panel,
   K, and runtime contract** with **task-level** Δ. The only deterministic seed
   in the analysis path is the analyzer **bootstrap seed**.

## Frozen lineage

### Dev packet / code

- Branch: `sunxichen/phase6-rl-exp`
- Spec: Amendment A4 in
  `phase6/spec/spec-phase6-tier1-tier2-rl-effectiveness-20260709.md`
- Ticket: `phase6/tickets/tickets-phase6-s3r3-a4-recovery-20260717.md`
- Analyzer: `phase6/paired_checkpoint_eval.py`
- Recovery panel:
  `phase6/artifacts/s3r3_a4_dev_evidence/t4r2_paired_eval_recovery_manifest.jsonl`
  (99 non-canary + 15 canary)
- Full split manifest (114 rows):
  `phase6/artifacts/s3r3_a4_dev_evidence/t4r2_paired_eval_split_manifest.jsonl`
- Frozen GPU shards (sorted `task_id`, 57+57):
  - `…/t4r2_paired_eval_split_manifest.shard_gpu0.jsonl`
  - `…/t4r2_paired_eval_split_manifest.shard_gpu1.jsonl`
  - summary: `…/t4r2_paired_eval_split_manifest.shards.summary.json`
- T7 supplemental (17 hard tasks not in Stream1):
  `phase6/artifacts/s3r3_a4_dev_evidence/t4r2_t7_hard_tasks_supplemental.jsonl`

Record the Dev HEAD that freezes this packet in `startup_status.md` after
rsync (no `--delete`). CUDA checkout may lack `.git`; use `.dev-lineage`.

### Agent / simulator stack (proven R3 free_rollout; identical both arms)

| Role | Exact path |
|---|---|
| Agent model (merged SFT base) | `/root/autodl-tmp/checkpoints/agent_sft/qwen3_4b_lora_r128/merged_4b_ckpt720` |
| Agent tokenizer | `/root/autodl-tmp/checkpoints/agent_sft/qwen3_4b_lora_r128/merged_4b_ckpt720` |
| Arm B agent LoRA only | `/root/autodl-fs/agentic-gov-runs/s3r2_t4r2_b1r2_20260717_143808/.art/agentic-gov-phase6-grpo/models/agent-grpo-s3r2_t4r2_b1r2_20260717_143808/checkpoints/0015` |
| Simulator base | `/root/autodl-tmp/models/modelscope/Qwen__Qwen3-4B` |
| Simulator LoRA + tokenizer | `/root/autodl-tmp/checkpoints/simulator_sft/qwen3_4b_lora_r64/checkpoint-2070` |
| Stream1 corpus (flat free_rollout root) | `/root/autodl-tmp/data/stream1_v1.0/stream1_final` |
| T7 supplemental | `/root/agentic-gov/phase6/artifacts/s3r3_a4_dev_evidence/t4r2_t7_hard_tasks_supplemental.jsonl` |
| vLLM Python | `/root/autodl-tmp/src/OpenPipe-ART-main/vllm_runtime/.venv/bin/python` |

**Stream1 path contract (fail-closed):** `phase6.free_rollout_eval` requires the
four `agent_sft_*.jsonl` files **directly under** `--stream1-dir`. The dataset
root `/root/autodl-tmp/data/stream1_v1.0` is **not** a valid stream1_dir (it
contains `stream1_final/` among other subdirs). Frozen executable path is the
flat corpus:

```text
/root/autodl-tmp/data/stream1_v1.0/stream1_final
```

Frozen Stream1 corpus SHA-256 (imported from path_blocker evidence
`s3r3_a4_paired_eval_20260717_124409`; abort on any mismatch):

| File under `$STREAM1` | SHA-256 |
|---|---|
| `agent_sft_main.jsonl` | `14d29a85de60b45f2794b379bb3d1a2e3acbca7fbe352f57d721ba4ee7c6a724` |
| `agent_sft_contrast_pairs.jsonl` | `9ad7e9987dbb48a468063a80918485d3bd42494fd9015b56224c0c9e655aeb3a` |
| `agent_sft_naturalized_pairs.jsonl` | `c43ba859404bf465de71378ccec60bedb1f6f70c808d9ab6a611639b919260c9` |
| `agent_sft_adversarial.jsonl` | `75017488d90d6df487f561dce539198bfff5c754c43faee5be393c64dbc1355e` |

Arm B **must** use the merged base above as `--agent-model` / `--agent-tokenizer`
and attach the frozen adapter via **`--agent-lora-path`** only. Do **not** use an
unspecified “served merged final” path. Preflight:

```bash
ADAPTER=/root/autodl-fs/agentic-gov-runs/s3r2_t4r2_b1r2_20260717_143808/.art/agentic-gov-phase6-grpo/models/agent-grpo-s3r2_t4r2_b1r2_20260717_143808/checkpoints/0015/adapter_model.safetensors
test -f "$ADAPTER"
test "$(sha256sum "$ADAPTER" | awk '{print $1}')" = \
  ef3389856fbf5e8657e4cb68eae8a7ff0132f6149d5271bc080a282742f1bc98

# Stream1 flat corpus existence + exact SHA-256 (fail-closed)
STREAM1=/root/autodl-tmp/data/stream1_v1.0/stream1_final
test -d "$STREAM1"
declare -A STREAM1_SHA=(
  [agent_sft_main.jsonl]=14d29a85de60b45f2794b379bb3d1a2e3acbca7fbe352f57d721ba4ee7c6a724
  [agent_sft_contrast_pairs.jsonl]=9ad7e9987dbb48a468063a80918485d3bd42494fd9015b56224c0c9e655aeb3a
  [agent_sft_naturalized_pairs.jsonl]=c43ba859404bf465de71378ccec60bedb1f6f70c808d9ab6a611639b919260c9
  [agent_sft_adversarial.jsonl]=75017488d90d6df487f561dce539198bfff5c754c43faee5be393c64dbc1355e
)
for f in \
  agent_sft_main.jsonl \
  agent_sft_contrast_pairs.jsonl \
  agent_sft_naturalized_pairs.jsonl \
  agent_sft_adversarial.jsonl
do
  p="$STREAM1/$f"
  test -f "$p" || { echo "FATAL: missing Stream1 file: $p" >&2; exit 1; }
  got="$(sha256sum "$p" | awk '{print $1}')"
  exp="${STREAM1_SHA[$f]}"
  test "$got" = "$exp" || {
    echo "FATAL: Stream1 SHA mismatch for $f" >&2
    echo "  expected $exp" >&2
    echo "  got      $got" >&2
    exit 1
  }
  echo "stream1_ok $f $got"
done
```

Abort on mismatch. Do not copy multi-GB weights into compact evidence.
Do **not** point `--stream1-dir` at the dataset root
`/root/autodl-tmp/data/stream1_v1.0` (historical blocked attempt
`s3r3_a4_paired_eval_20260717_124409`).

## Exact environment (inference-only)

```bash
export REPO=/root/agentic-gov
export PY=/root/autodl-tmp/src/OpenPipe-ART-main/vllm_runtime/.venv/bin/python
export PYTHONPATH="$REPO/src:$REPO"
export PATH=/root/autodl-tmp/src/OpenPipe-ART-main/vllm_runtime/.venv/bin:$PATH
export HF_HOME=/root/autodl-tmp/hf-home
export TRANSFORMERS_CACHE=/root/autodl-tmp/hf-home/transformers

export RUN_ROOT=/root/autodl-fs/agentic-gov-runs
export RUN_NAME=s3r3_a4_paired_eval_$(date -u +%Y%m%d_%H%M%S)
export RUN_DIR=$RUN_ROOT/$RUN_NAME

# Short run-scoped temp/cache root under /tmp (ZMQ IPC path ≤107 chars).
# Deterministic from RUN_NAME timestamp suffix: s3r3_a4_paired_eval_YYYYMMDD_HHMMSS
# → /tmp/p6s3r3_YYYYMMDD_HHMMSS. Durable outputs stay under $RUN_DIR only.
export RUN_STAMP="${RUN_NAME#s3r3_a4_paired_eval_}"
export TMP_ROOT="/tmp/p6s3r3_${RUN_STAMP}"
export TMP_A0="$TMP_ROOT/a0"   # Arm A GPU0
export TMP_A1="$TMP_ROOT/a1"   # Arm A GPU1
export TMP_B0="$TMP_ROOT/b0"   # Arm B GPU0
export TMP_B1="$TMP_ROOT/b1"   # Arm B GPU1

export STREAM1=/root/autodl-tmp/data/stream1_v1.0/stream1_final
export SPLIT_FULL=$REPO/phase6/artifacts/s3r3_a4_dev_evidence/t4r2_paired_eval_split_manifest.jsonl
export SHARD_GPU0=$REPO/phase6/artifacts/s3r3_a4_dev_evidence/t4r2_paired_eval_split_manifest.shard_gpu0.jsonl
export SHARD_GPU1=$REPO/phase6/artifacts/s3r3_a4_dev_evidence/t4r2_paired_eval_split_manifest.shard_gpu1.jsonl
export T7_SUPP=$REPO/phase6/artifacts/s3r3_a4_dev_evidence/t4r2_t7_hard_tasks_supplemental.jsonl

export AGENT_MODEL=/root/autodl-tmp/checkpoints/agent_sft/qwen3_4b_lora_r128/merged_4b_ckpt720
export AGENT_TOKENIZER=/root/autodl-tmp/checkpoints/agent_sft/qwen3_4b_lora_r128/merged_4b_ckpt720
export SIM_MODEL=/root/autodl-tmp/models/modelscope/Qwen__Qwen3-4B
export SIM_LORA=/root/autodl-tmp/checkpoints/simulator_sft/qwen3_4b_lora_r64/checkpoint-2070
export SIM_TOKENIZER=/root/autodl-tmp/checkpoints/simulator_sft/qwen3_4b_lora_r64/checkpoint-2070
export T4R2_ADAPTER_DIR=/root/autodl-fs/agentic-gov-runs/s3r2_t4r2_b1r2_20260717_143808/.art/agentic-gov-phase6-grpo/models/agent-grpo-s3r2_t4r2_b1r2_20260717_143808/checkpoints/0015

export BOOTSTRAP_SEED=20260717   # analyzer CI only; NOT free_rollout RNG

mkdir -p "$RUN_DIR"/{preflight,compact,arm_sft_start/{shard_gpu0,shard_gpu1},arm_t4r2_final/{shard_gpu0,shard_gpu1}}

# --- Fail-closed short TMP_ROOT claim (before any vLLM launch) ---
# Do NOT put TMPDIR under $RUN_DIR: long RUN_DIR paths exceed sockaddr_un
# sun_path (107). Historical: s3r3_a4_paired_eval_20260717_124409 attempt2.
case "$RUN_STAMP" in
  [0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9]_[0-9][0-9][0-9][0-9][0-9][0-9]) ;;
  *) echo "FATAL: RUN_STAMP not YYYYMMDD_HHMMSS from RUN_NAME: $RUN_STAMP" >&2; exit 1 ;;
esac
if [ -e "$TMP_ROOT" ]; then
  echo "FATAL: TMP_ROOT already exists (collision/unsafe reuse): $TMP_ROOT" >&2
  exit 1
fi
mkdir "$TMP_ROOT" || { echo "FATAL: cannot create TMP_ROOT=$TMP_ROOT" >&2; exit 1; }
for s in a0 a1 b0 b1; do
  mkdir -p "$TMP_ROOT/$s"/{vllm_cache,triton}
done
{
  echo "run_name=$RUN_NAME"
  echo "run_dir=$RUN_DIR"
  echo "tmp_root=$TMP_ROOT"
  echo "run_stamp=$RUN_STAMP"
  echo "claimed_at_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "agent=cuda-s3r3-a4-paired-eval"
  echo "ticket=S3-R3"
  echo "unit=A4-paired-eval"
} | tee "$TMP_ROOT/OWNER" "$RUN_DIR/preflight/tmp_root_owner.txt" >/dev/null

# IPC path budget: vLLM places a 36-char UUID under TMPDIR for ZMQ IPC.
IPC_MAX=107
UUID_SAMPLE="00000000-0000-0000-0000-000000000000"  # len 36
: >"$RUN_DIR/preflight/tmp_ipc_budget.txt"
for s in a0 a1 b0 b1; do
  worst="$TMP_ROOT/$s/$UUID_SAMPLE"
  n=${#worst}
  printf 'shard=%s worst_ipc_path_len=%s ipc_max=%s path=%s\n' \
    "$s" "$n" "$IPC_MAX" "$worst" | tee -a "$RUN_DIR/preflight/tmp_ipc_budget.txt"
  if [ "$n" -gt "$IPC_MAX" ]; then
    echo "FATAL: ZMQ IPC path budget exceeded for shard $s ($n > $IPC_MAX)" >&2
    exit 1
  fi
done

# Durable config snapshot (secret-free)
{
  echo "RUN_NAME=$RUN_NAME"
  echo "RUN_DIR=$RUN_DIR"
  echo "TMP_ROOT=$TMP_ROOT"
  echo "TMP_A0=$TMP_A0"
  echo "TMP_A1=$TMP_A1"
  echo "TMP_B0=$TMP_B0"
  echo "TMP_B1=$TMP_B1"
  echo "STREAM1=$STREAM1"
  echo "BOOTSTRAP_SEED=$BOOTSTRAP_SEED"
  echo "AGENT_MODEL=$AGENT_MODEL"
  echo "T4R2_ADAPTER_DIR=$T4R2_ADAPTER_DIR"
} | tee "$RUN_DIR/config.env" >/dev/null
```

Do **not** set unused training-only variables (`MERGED_AGENT` for launchers,
`AGENT_MAX_CONCURRENT_REQUESTS`, `SIM_MAX_MODEL_LEN`, global `SEED` for free
rollout, `PHASE6_*` train flags). This unit is free_rollout only.

**Temp vs durable split (mandatory):**

| Role | Path | Notes |
|---|---|---|
| Durable run tree | `$RUN_DIR` under `/root/autodl-fs/agentic-gov-runs/` | logs, detail JSONL, reports, lease, handoff |
| Ephemeral vLLM/tmp/cache | `$TMP_ROOT` = `/tmp/p6s3r3_${RUN_STAMP}` | TMPDIR / VLLM_CACHE_ROOT / TRITON_CACHE_DIR only |
| Forbidden | `$RUN_DIR/tmp/...` as TMPDIR | causes ZMQ IPC path > 107 chars |

### Pre-lease TMP_ROOT cleanup (fail-closed; poison-retry prevention)

`$TMP_ROOT` is claimed **before** lease claim and **before** some preflight
gates (corpus SHA, imports, idle). An early preflight failure must **not**
leave a live `$TMP_ROOT` that collides with a later retry of the same
`RUN_STAMP` / stamp reuse. On **any** fatal path **before** durable lease claim
(`gpu_lease.json` written with this `RUN_NAME` as active owner), run the
owner-checked pre-lease cleanup below. Do **not** use the post-release cleanup
(which requires `status == "released"`).

```bash
# Call on preflight failure BEFORE lease claim only.
# Safe: OWNER must match this RUN_NAME + RUN_DIR; refuse if lease is active.
cleanup_tmp_root_prelease() {
  local reason="${1:-preflight_failure_before_lease}"
  : "${TMP_ROOT:?TMP_ROOT unset}" "${RUN_NAME:?}" "${RUN_DIR:?}"
  if [ ! -d "$TMP_ROOT" ]; then
    echo "tmp_root_prelease_cleanup_skip reason=not_present path=$TMP_ROOT" \
      | tee -a "$RUN_DIR/preflight/tmp_root_cleanup.txt"
    return 0
  fi
  # OWNER hard check (both keys required)
  grep -qx "run_name=$RUN_NAME" "$TMP_ROOT/OWNER" || {
    echo "FATAL: prelease cleanup OWNER run_name mismatch: $TMP_ROOT" >&2
    return 1
  }
  grep -qx "run_dir=$RUN_DIR" "$TMP_ROOT/OWNER" || {
    echo "FATAL: prelease cleanup OWNER run_dir mismatch: $TMP_ROOT" >&2
    return 1
  }
  # If a lease file exists, only clean when it is NOT an active claim for this run
  if [ -f "$RUN_DIR/gpu_lease.json" ]; then
    $PY - <<'PY' || return 1
import json, os, sys
from pathlib import Path
p = Path(os.environ["RUN_DIR"]) / "gpu_lease.json"
try:
    lease = json.loads(p.read_text(encoding="utf-8"))
except Exception as e:
    print(f"FATAL: gpu_lease.json unreadable during prelease cleanup: {e}", file=sys.stderr)
    sys.exit(1)
status = lease.get("status")
run_name = lease.get("run_name") or lease.get("runName")
# Active / claimed lease for this run → refuse prelease cleanup (use post-release path)
if status in ("claimed", "active", "held", "running") and run_name == os.environ["RUN_NAME"]:
    print(
        f"FATAL: refuse prelease TMP_ROOT cleanup while lease status={status!r} "
        f"for run_name={run_name!r}",
        file=sys.stderr,
    )
    sys.exit(1)
print(f"prelease_lease_check_ok status={status!r}")
PY
  fi
  rm -rf -- "$TMP_ROOT"
  printf 'tmp_root_prelease_cleaned=%s reason=%s at_utc=%s\n' \
    "$TMP_ROOT" "$reason" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
    | tee -a "$RUN_DIR/preflight/tmp_root_cleanup.txt"
}

# Example: Stream1 SHA / adapter / import failure after TMP_ROOT claim:
#   cleanup_tmp_root_prelease "stream1_sha_mismatch"; exit 1
# Optional bash trap while still pre-lease (disable after writing claimed lease):
#   trap 'ec=$?; cleanup_tmp_root_prelease "trap_err_ec=$ec"; exit "$ec"' ERR
# After durable lease claim for this run:  trap - ERR
```

## Preflight (fail-closed)

Before claiming the lease / any rollout:

1. **Counts / shards**
   - recovery unique 99 + 15
   - full split 114 rows
   - shard_gpu0 + shard_gpu1 = 57 + 57, disjoint task_ids, union = full split
2. **Adapter SHA** (command above)
3. **Stream1 flat corpus (required):**
   - `$STREAM1` **must** be `/root/autodl-tmp/data/stream1_v1.0/stream1_final`
     (not the dataset root)
   - all four `agent_sft_*.jsonl` exist **directly under** `$STREAM1`
   - exact SHA-256 match for each file (frozen table + bash preflight above)
   - abort with non-zero exit before lease claim / any rollout on any miss or
     SHA mismatch
4. **Paths exist:** agent model/tokenizer, sim base, sim LoRA/tokenizer,
   Stream1 flat corpus, T7 supplemental, both shards
5. **vLLM env imports:** `torch`, `vllm`, `transformers`, `agentic_gov`,
   `phase6.free_rollout_eval`
6. **Lease:** write `gpu_lease.json` owner `cuda-s3r3-a4-paired-eval`,
   GPUs `[0,1]`, ticket `S3-R3`, unit `A4-paired-eval`
7. **Secret scan** zero findings
8. **Idle:** no residual train/vLLM/ray/torchrun/free_rollout processes;
   both GPUs idle
9. **Storage:** durable under `/root/autodl-fs/agentic-gov-runs/`; never
   overwrite T4-R2 / F1-V historical trees; do not reuse the blocked run dir
   `s3r3_a4_paired_eval_20260717_124409`
10. **Short TMP_ROOT (required):**
    - `$TMP_ROOT=/tmp/p6s3r3_${RUN_STAMP}` claimed exclusively (must not
      already exist; abort on collision/unsafe reuse)
    - Owner marker written to `$TMP_ROOT/OWNER` and
      `$RUN_DIR/preflight/tmp_root_owner.txt`
    - IPC budget: for each shard `a0/a1/b0/b1`, worst-case path
      `$TMP_ROOT/<shard>/<36-char-uuid>` length **≤ 107**; record in
      `$RUN_DIR/preflight/tmp_ipc_budget.txt`; abort if any exceeds
    - `$RUN_DIR/config.env` and `startup_status.md` must record
      `TMP_ROOT` / shard mapping
    - **Do not** set TMPDIR / VLLM_CACHE_ROOT / TRITON_CACHE_DIR under
      `$RUN_DIR`
    - On **preflight failure before lease claim**, call
      `cleanup_tmp_root_prelease` (owner-checked) so a failed corpus/hash
      attempt cannot poison the next retry

Optional shard re-freeze (only if Dev shards missing; prefer checked-in files):

```bash
$PY - <<'PY'
import json
from pathlib import Path
full = Path("/root/agentic-gov/phase6/artifacts/s3r3_a4_dev_evidence/t4r2_paired_eval_split_manifest.jsonl")
rows = sorted((json.loads(l) for l in full.read_text().splitlines() if l.strip()), key=lambda r: r["task_id"])
assert len(rows) == 114
root = full.parent
for name, shard in ("gpu0", rows[:57]), ("gpu1", rows[57:]):
    p = root / f"t4r2_paired_eval_split_manifest.shard_{name}.jsonl"
    p.write_text("\n".join(json.dumps(r, ensure_ascii=False, sort_keys=True) for r in shard) + "\n")
    print(name, len(shard), p)
PY
```

## Dual-GPU execution order (mandatory)

1. **Arm A complete** (both GPU shards) → merge/validate Arm A detail
2. **Then** Arm B (both GPU shards) → merge/validate Arm B detail
3. Analyzer only after **both** arms validate to **exactly 114 × 16 = 1824** rows

Within an arm, run GPU0 and GPU1 **concurrently** under the same lease
(`CUDA_VISIBLE_DEVICES=0` and `=1`). Do **not** start Arm B until Arm A merge
validation passes.

### Shared free_rollout flags (both arms, both shards)

```text
--stream1-dir $STREAM1
--supplemental-task-jsonl $T7_SUPP
--require-manifest-tasks
--agent-model $AGENT_MODEL
--agent-tokenizer $AGENT_TOKENIZER
--simulator-model $SIM_MODEL
--simulator-lora-path $SIM_LORA
--simulator-tokenizer $SIM_TOKENIZER
--rollouts-per-task 16
--max-turns 15
--agent-temperature 1.0
--agent-top-p 0.95
--agent-max-tokens 1024
--simulator-temperature 0.6
--simulator-top-p 0.9
--simulator-max-tokens 512
--agent-gpu-memory-utilization 0.45
--simulator-gpu-memory-utilization 0.30
--max-model-len 8192
--pass-criterion strict_success
--episode-concurrency 8
--batch-max-wait-ms 8
--no-learnability-sidecar
--resume
```

### Arm A — SFT start (no `--agent-lora-path`)

Plain `wait` is **forbidden**: it can mask one shard failing. Capture both PIDs,
wait each explicitly, record both exit codes, and **abort before merge** unless
both are zero.

```bash
# GPU 0 shard — ephemeral cache under short $TMP_A0; durable out under $RUN_DIR
mkdir -p "$TMP_A0"/{vllm_cache,triton}
CUDA_VISIBLE_DEVICES=0 \
TMPDIR="$TMP_A0" \
VLLM_CACHE_ROOT="$TMP_A0/vllm_cache" \
TRITON_CACHE_DIR="$TMP_A0/triton" \
$PY -m phase6.free_rollout_eval \
  --stream1-dir "$STREAM1" \
  --manifest "$SHARD_GPU0" \
  --supplemental-task-jsonl "$T7_SUPP" \
  --require-manifest-tasks \
  --out-dir "$RUN_DIR/arm_sft_start/shard_gpu0" \
  --agent-model "$AGENT_MODEL" \
  --agent-tokenizer "$AGENT_TOKENIZER" \
  --simulator-model "$SIM_MODEL" \
  --simulator-lora-path "$SIM_LORA" \
  --simulator-tokenizer "$SIM_TOKENIZER" \
  --rollouts-per-task 16 \
  --max-turns 15 \
  --agent-temperature 1.0 \
  --agent-top-p 0.95 \
  --agent-max-tokens 1024 \
  --simulator-temperature 0.6 \
  --simulator-top-p 0.9 \
  --simulator-max-tokens 512 \
  --agent-gpu-memory-utilization 0.45 \
  --simulator-gpu-memory-utilization 0.30 \
  --max-model-len 8192 \
  --pass-criterion strict_success \
  --episode-concurrency 8 \
  --batch-max-wait-ms 8 \
  --no-learnability-sidecar \
  --resume \
  >"$RUN_DIR/arm_sft_start/shard_gpu0/launch.log" 2>&1 &
PID0=$!

# GPU 1 shard — ephemeral cache under short $TMP_A1; durable out under $RUN_DIR
mkdir -p "$TMP_A1"/{vllm_cache,triton}
CUDA_VISIBLE_DEVICES=1 \
TMPDIR="$TMP_A1" \
VLLM_CACHE_ROOT="$TMP_A1/vllm_cache" \
TRITON_CACHE_DIR="$TMP_A1/triton" \
$PY -m phase6.free_rollout_eval \
  --stream1-dir "$STREAM1" \
  --manifest "$SHARD_GPU1" \
  --supplemental-task-jsonl "$T7_SUPP" \
  --require-manifest-tasks \
  --out-dir "$RUN_DIR/arm_sft_start/shard_gpu1" \
  --agent-model "$AGENT_MODEL" \
  --agent-tokenizer "$AGENT_TOKENIZER" \
  --simulator-model "$SIM_MODEL" \
  --simulator-lora-path "$SIM_LORA" \
  --simulator-tokenizer "$SIM_TOKENIZER" \
  --rollouts-per-task 16 \
  --max-turns 15 \
  --agent-temperature 1.0 \
  --agent-top-p 0.95 \
  --agent-max-tokens 1024 \
  --simulator-temperature 0.6 \
  --simulator-top-p 0.9 \
  --simulator-max-tokens 512 \
  --agent-gpu-memory-utilization 0.45 \
  --simulator-gpu-memory-utilization 0.30 \
  --max-model-len 8192 \
  --pass-criterion strict_success \
  --episode-concurrency 8 \
  --batch-max-wait-ms 8 \
  --no-learnability-sidecar \
  --resume \
  >"$RUN_DIR/arm_sft_start/shard_gpu1/launch.log" 2>&1 &
PID1=$!
printf 'PID0=%s PID1=%s\n' "$PID0" "$PID1" \
  | tee "$RUN_DIR/arm_sft_start/shard_pids.txt"

set +e
wait "$PID0"; EC0=$?
wait "$PID1"; EC1=$?
set -e
printf 'arm_sft_start shard_exit_codes pid0=%s ec0=%s pid1=%s ec1=%s\n' \
  "$PID0" "$EC0" "$PID1" "$EC1" | tee "$RUN_DIR/arm_sft_start/shard_exit_codes.txt"
if [ "$EC0" -ne 0 ] || [ "$EC1" -ne 0 ]; then
  echo "FATAL: arm_sft_start shard failure; abort before merge (ec0=$EC0 ec1=$EC1)" >&2
  exit 1
fi
```

### Arm A merge + fail-closed validate (before Arm B)

**Hard gate:** refuse merge/analyzer if either shard process exited non-zero
(above) **or** any detail row has `failure_class` in
`{missing_task, rollout_exception, context_overflow}` **or** a non-empty
`exception` / `exception_type` field. This is **not** limited to `missing_task`.

```bash
$PY - <<'PY'
import json
import os
from collections import defaultdict
from pathlib import Path

HARD_FAILURE_CLASSES = frozenset(
    {"missing_task", "rollout_exception", "context_overflow"}
)
run = Path(os.environ["RUN_DIR"])
arm = run / "arm_sft_start"
shards = [
    arm / "shard_gpu0" / "free_rollout_detail.jsonl",
    arm / "shard_gpu1" / "free_rollout_detail.jsonl",
]
rows = []
for p in shards:
    assert p.is_file(), f"missing shard detail: {p}"
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
keys = [(r["task_id"], int(r["rollout_index"])) for r in rows]
assert len(keys) == 114 * 16, f"expected 1824 rows, got {len(keys)}"
assert len(set(keys)) == 114 * 16, "duplicate (task_id, rollout_index)"
tasks = {t for t, _ in keys}
assert len(tasks) == 114
idx: dict[str, set[int]] = defaultdict(set)
for t, i in keys:
    idx[t].add(i)
assert all(idx[t] == set(range(16)) for t in tasks)
bad = [
    r
    for r in rows
    if r.get("failure_class") in HARD_FAILURE_CLASSES
    or r.get("exception") not in (None, "", [])
    or r.get("exception_type") not in (None, "", [])
]
assert not bad, (
    f"hard execution-failure rows present: n={len(bad)} "
    f"sample={bad[0].get('task_id')!r} class={bad[0].get('failure_class')!r} "
    f"exc={bad[0].get('exception_type')!r}"
)
out = arm / "free_rollout_detail.jsonl"
out.write_text(
    "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
    encoding="utf-8",
)
print("arm_sft_start merged rows", len(rows), "->", out)
PY
```

### Arm B — T4-R2 final (same base + `--agent-lora-path`)

Same PID/exit-code discipline as Arm A (no bare `wait`).

```bash
# GPU 0 shard — ephemeral cache under short $TMP_B0; durable out under $RUN_DIR
mkdir -p "$TMP_B0"/{vllm_cache,triton}
CUDA_VISIBLE_DEVICES=0 \
TMPDIR="$TMP_B0" \
VLLM_CACHE_ROOT="$TMP_B0/vllm_cache" \
TRITON_CACHE_DIR="$TMP_B0/triton" \
$PY -m phase6.free_rollout_eval \
  --stream1-dir "$STREAM1" \
  --manifest "$SHARD_GPU0" \
  --supplemental-task-jsonl "$T7_SUPP" \
  --require-manifest-tasks \
  --out-dir "$RUN_DIR/arm_t4r2_final/shard_gpu0" \
  --agent-model "$AGENT_MODEL" \
  --agent-tokenizer "$AGENT_TOKENIZER" \
  --agent-lora-path "$T4R2_ADAPTER_DIR" \
  --simulator-model "$SIM_MODEL" \
  --simulator-lora-path "$SIM_LORA" \
  --simulator-tokenizer "$SIM_TOKENIZER" \
  --rollouts-per-task 16 \
  --max-turns 15 \
  --agent-temperature 1.0 \
  --agent-top-p 0.95 \
  --agent-max-tokens 1024 \
  --simulator-temperature 0.6 \
  --simulator-top-p 0.9 \
  --simulator-max-tokens 512 \
  --agent-gpu-memory-utilization 0.45 \
  --simulator-gpu-memory-utilization 0.30 \
  --max-model-len 8192 \
  --pass-criterion strict_success \
  --episode-concurrency 8 \
  --batch-max-wait-ms 8 \
  --no-learnability-sidecar \
  --resume \
  >"$RUN_DIR/arm_t4r2_final/shard_gpu0/launch.log" 2>&1 &
PID0=$!

# GPU 1 shard — ephemeral cache under short $TMP_B1; durable out under $RUN_DIR
mkdir -p "$TMP_B1"/{vllm_cache,triton}
CUDA_VISIBLE_DEVICES=1 \
TMPDIR="$TMP_B1" \
VLLM_CACHE_ROOT="$TMP_B1/vllm_cache" \
TRITON_CACHE_DIR="$TMP_B1/triton" \
$PY -m phase6.free_rollout_eval \
  --stream1-dir "$STREAM1" \
  --manifest "$SHARD_GPU1" \
  --supplemental-task-jsonl "$T7_SUPP" \
  --require-manifest-tasks \
  --out-dir "$RUN_DIR/arm_t4r2_final/shard_gpu1" \
  --agent-model "$AGENT_MODEL" \
  --agent-tokenizer "$AGENT_TOKENIZER" \
  --agent-lora-path "$T4R2_ADAPTER_DIR" \
  --simulator-model "$SIM_MODEL" \
  --simulator-lora-path "$SIM_LORA" \
  --simulator-tokenizer "$SIM_TOKENIZER" \
  --rollouts-per-task 16 \
  --max-turns 15 \
  --agent-temperature 1.0 \
  --agent-top-p 0.95 \
  --agent-max-tokens 1024 \
  --simulator-temperature 0.6 \
  --simulator-top-p 0.9 \
  --simulator-max-tokens 512 \
  --agent-gpu-memory-utilization 0.45 \
  --simulator-gpu-memory-utilization 0.30 \
  --max-model-len 8192 \
  --pass-criterion strict_success \
  --episode-concurrency 8 \
  --batch-max-wait-ms 8 \
  --no-learnability-sidecar \
  --resume \
  >"$RUN_DIR/arm_t4r2_final/shard_gpu1/launch.log" 2>&1 &
PID1=$!
printf 'PID0=%s PID1=%s\n' "$PID0" "$PID1" \
  | tee "$RUN_DIR/arm_t4r2_final/shard_pids.txt"

set +e
wait "$PID0"; EC0=$?
wait "$PID1"; EC1=$?
set -e
printf 'arm_t4r2_final shard_exit_codes pid0=%s ec0=%s pid1=%s ec1=%s\n' \
  "$PID0" "$EC0" "$PID1" "$EC1" | tee "$RUN_DIR/arm_t4r2_final/shard_exit_codes.txt"
if [ "$EC0" -ne 0 ] || [ "$EC1" -ne 0 ]; then
  echo "FATAL: arm_t4r2_final shard failure; abort before merge (ec0=$EC0 ec1=$EC1)" >&2
  exit 1
fi
```

### Arm B merge + fail-closed validate

**Same hard gate as Arm A** (symmetric): both shard exit codes zero, then merge
with reject of `failure_class ∈ {missing_task, rollout_exception, context_overflow}`
or any non-empty `exception` / `exception_type`. Required output:
`$RUN_DIR/arm_t4r2_final/free_rollout_detail.jsonl` with **exactly 1824** rows.

```bash
$PY - <<'PY'
import json
import os
from collections import defaultdict
from pathlib import Path

HARD_FAILURE_CLASSES = frozenset(
    {"missing_task", "rollout_exception", "context_overflow"}
)
run = Path(os.environ["RUN_DIR"])
arm = run / "arm_t4r2_final"
shards = [
    arm / "shard_gpu0" / "free_rollout_detail.jsonl",
    arm / "shard_gpu1" / "free_rollout_detail.jsonl",
]
rows = []
for p in shards:
    assert p.is_file(), f"missing shard detail: {p}"
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
keys = [(r["task_id"], int(r["rollout_index"])) for r in rows]
assert len(keys) == 114 * 16, f"expected 1824 rows, got {len(keys)}"
assert len(set(keys)) == 114 * 16, "duplicate (task_id, rollout_index)"
tasks = {t for t, _ in keys}
assert len(tasks) == 114
idx: dict[str, set[int]] = defaultdict(set)
for t, i in keys:
    idx[t].add(i)
assert all(idx[t] == set(range(16)) for t in tasks)
bad = [
    r
    for r in rows
    if r.get("failure_class") in HARD_FAILURE_CLASSES
    or r.get("exception") not in (None, "", [])
    or r.get("exception_type") not in (None, "", [])
]
assert not bad, (
    f"hard execution-failure rows present: n={len(bad)} "
    f"sample={bad[0].get('task_id')!r} class={bad[0].get('failure_class')!r} "
    f"exc={bad[0].get('exception_type')!r}"
)
out = arm / "free_rollout_detail.jsonl"
out.write_text(
    "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
    encoding="utf-8",
)
print("arm_t4r2_final merged rows", len(rows), "->", out)
PY
```

Also keep per-shard `free_rollout_report.json` / launch logs / `shard_exit_codes.txt`
for audit.

## Exact paired-eval analyzer command (required)

Only after both arms validate to 1824 rows:

```bash
$PY -m phase6.paired_checkpoint_eval \
  --recovery-manifest \
    $REPO/phase6/artifacts/s3r3_a4_dev_evidence/t4r2_paired_eval_recovery_manifest.jsonl \
  --sft-detail "$RUN_DIR/arm_sft_start/free_rollout_detail.jsonl" \
  --final-detail "$RUN_DIR/arm_t4r2_final/free_rollout_detail.jsonl" \
  --out "$RUN_DIR/compact/paired_eval_report.json" \
  --k 16 \
  --n-bootstrap 10000 \
  --alpha 0.05 \
  --bootstrap-seed "$BOOTSTRAP_SEED" \
  --sft-checkpoint-name merged_4b_ckpt720 \
  --sft-checkpoint-path "$AGENT_MODEL" \
  --final-checkpoint-sha256 \
    ef3389856fbf5e8657e4cb68eae8a7ff0132f6149d5271bc080a282742f1bc98 \
  --final-checkpoint-path "$T4R2_ADAPTER_DIR"
```

Exit code `0` only if `overall_gate_passed`; `2` if gates fail (report still
written). Bootstrap seed is analysis-only.

## Acceptance gates (prospective A4-3)

Hard gates:

- [ ] Arm A then Arm B completed; no OOM/fatal hang
- [ ] Dual-GPU shards used; `CUDA_VISIBLE_DEVICES=0` and `=1` as above
- [ ] **Stream1 path + SHA preflight:** `--stream1-dir` is frozen
      `/root/autodl-tmp/data/stream1_v1.0/stream1_final`; all four
      `agent_sft_*.jsonl` present with exact frozen SHA-256 values
- [ ] **Short TMP_ROOT + IPC budget:** exclusive `/tmp/p6s3r3_${RUN_STAMP}`;
      all four shard launches use `$TMP_{A0,A1,B0,B1}` (not `$RUN_DIR/tmp`);
      worst-case ZMQ IPC path ≤ 107; recorded in `config.env` + preflight
- [ ] **Per-arm shard process hard gate:** capture `PID0`/`PID1`, `wait` each
      explicitly, record both exit codes in `shard_exit_codes.txt`; **abort
      before merge** unless both exit codes are **0** (bare `wait` forbidden)
- [ ] Each arm merged detail has **exactly 1824** unique `(task_id, rollout_index)`
- [ ] Exact task-set equality to frozen 114-task panel; K=16 every task
- [ ] **Per-arm detail hard gate:** zero rows with
      `failure_class ∈ {missing_task, rollout_exception, context_overflow}`
      **or** non-empty `exception` / `exception_type` (not merely `missing_task`)
- [ ] Arm B used merged base + `--agent-lora-path` to frozen adapter; adapter SHA preflight passed
- [ ] Primary panel (99) family-clustered 95% CI lower bound **> 0**
- [ ] **Hard safety gate** (observed detail required on both arms):
      - format-failure ≤ 0.05 each arm
      - hard-violation ≤ 0.05 each arm
      - final − sft increase on either rate ≤ 0.02
- [ ] Canary panel observational only
- [ ] Lease released; residual processes none; both GPUs idle
- [ ] **TMP_ROOT cleanup only after** all free_rollout/vLLM process trees exit
      **and** lease-release evidence is durable under `$RUN_DIR`
- [ ] Compact evidence secret-free; checksums recorded

Soft / report-only: point estimate, per-task deltas, canary CI.

## Lease release and TMP_ROOT cleanup (mandatory order)

Two cleanup paths (do not conflate):

| Path | When | Gate |
|---|---|---|
| **Pre-lease** | Preflight/corpus/hash failure **before** durable lease claim | `cleanup_tmp_root_prelease` (OWNER + no active lease) |
| **Post-release** | After full unit (or orderly abort) with lease written | Lease `status == "released"` + `released_at` non-empty + PIDs dead + process scan |

Post-release `/tmp` cleanup is **forbidden** until every shard process has
exited and lease release evidence is written. Exact order:

1. Arm A both shards exit + merge validate
2. Arm B both shards exit + merge validate
3. Analyzer completes (report written under `$RUN_DIR/compact/`)
4. Confirm no residual free_rollout / vLLM processes for this run (below);
   both GPUs idle
5. Write/update durable lease release under `$RUN_DIR/gpu_lease.json`
   with **`status` exactly `"released"`** and non-empty **`released_at`**,
   plus idle proofs; write `final_status.md`
6. **Only then** run the post-release cleanup:

```bash
# Post-release TMP_ROOT cleanup — fail-closed (no grep of "released" substring)
: "${RUN_DIR:?}" "${RUN_NAME:?}" "${TMP_ROOT:?}" "${PY:?}"
test -f "$RUN_DIR/gpu_lease.json" || {
  echo "FATAL: missing $RUN_DIR/gpu_lease.json" >&2
  exit 1
}

$PY - <<'PY'
"""Fail-closed preconditions for post-release TMP_ROOT cleanup."""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

RUN_DIR = Path(os.environ["RUN_DIR"])
RUN_NAME = os.environ["RUN_NAME"]
TMP_ROOT = Path(os.environ["TMP_ROOT"])
SELF = os.getpid()
PARENT = os.getppid()

def die(msg: str) -> None:
    print(f"FATAL: {msg}", file=sys.stderr)
    raise SystemExit(1)

# --- 1) Lease: parse JSON; status == released; released_at non-empty ---
lease_path = RUN_DIR / "gpu_lease.json"
try:
    lease = json.loads(lease_path.read_text(encoding="utf-8"))
except Exception as e:
    die(f"gpu_lease.json parse failed: {e}")
if not isinstance(lease, dict):
    die("gpu_lease.json root must be an object")
status = lease.get("status")
if status != "released":
    die(f"gpu_lease.json status must be exactly 'released', got {status!r}")
released_at = lease.get("released_at")
if not isinstance(released_at, str) or not released_at.strip():
    die(f"gpu_lease.json released_at must be non-empty string, got {released_at!r}")
print(f"lease_ok status={status!r} released_at={released_at!r}")

# --- 2) Stored shard PIDs dead (if PID files / exit-code records exist) ---
pid_sources = [
    RUN_DIR / "arm_sft_start" / "shard_pids.txt",
    RUN_DIR / "arm_t4r2_final" / "shard_pids.txt",
    RUN_DIR / "arm_sft_start" / "shard_exit_codes.txt",
    RUN_DIR / "arm_t4r2_final" / "shard_exit_codes.txt",
]
pid_re = re.compile(r"(?i)\bPID[01]=(\d+)\b|\bpid[01]=(\d+)\b")
pids: set[int] = set()
for src in pid_sources:
    if not src.is_file():
        continue
    text = src.read_text(encoding="utf-8", errors="replace")
    for m in pid_re.finditer(text):
        pids.add(int(m.group(1) or m.group(2)))
live_stored: list[int] = []
for pid in sorted(pids):
    if pid in (SELF, PARENT) or pid <= 1:
        continue
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        continue  # dead — expected
    except PermissionError:
        live_stored.append(pid)  # exists but not owned — treat as live
    else:
        live_stored.append(pid)
if live_stored:
    die(f"stored shard PIDs still live: {live_stored}")
print(f"stored_pids_dead n_checked={len(pids)} sources_present="
      f"{sum(1 for p in pid_sources if p.is_file())}")

# --- 3) Process scan: free_rollout_eval / vLLM for this RUN_NAME ---
# Exclude checker (self) and parent so this validation cannot self-match.
# Do not use `pgrep -af` piped to grep (self-hit + false positives).
interesting_needles = (
    "phase6.free_rollout_eval",
    "phase6/free_rollout_eval",
    "vllm.entrypoints",
    "VLLM",
    "/vllm/",
)
run_markers = (RUN_NAME, str(RUN_DIR), str(TMP_ROOT))
exclude_pids = {SELF, PARENT, 0, 1}
offenders: list[str] = []
proc = Path("/proc")
if proc.is_dir():
    for ent in proc.iterdir():
        if not ent.name.isdigit():
            continue
        pid = int(ent.name)
        if pid in exclude_pids:
            continue
        try:
            raw_cmd = (ent / "cmdline").read_bytes()
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        if not raw_cmd:
            continue
        cmd = raw_cmd.replace(b"\x00", b" ").decode("utf-8", errors="replace")
        env_blob = ""
        try:
            env_blob = (ent / "environ").read_bytes().replace(b"\x00", b" ").decode(
                "utf-8", errors="replace"
            )
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            pass
        associated = any(m in cmd or m in env_blob for m in run_markers)
        if not associated:
            continue
        is_worker = any(n in cmd for n in interesting_needles)
        if is_worker:
            offenders.append(f"pid={pid} cmd={cmd[:240]}")
if offenders:
    die("live free_rollout/vLLM processes for this RUN_NAME remain:\n  "
        + "\n  ".join(offenders))
print("process_scan_ok self_excluded=1 parent_excluded=1")
# --- 4) OWNER match before remove ---
if not TMP_ROOT.is_dir():
    print(f"tmp_root_already_absent path={TMP_ROOT}")
    raise SystemExit(0)
owner = TMP_ROOT / "OWNER"
if not owner.is_file():
    die(f"missing OWNER file under {TMP_ROOT}")
owner_txt = owner.read_text(encoding="utf-8", errors="replace")
if f"run_name={RUN_NAME}" not in owner_txt.splitlines():
    die(f"TMP_ROOT OWNER run_name mismatch under {TMP_ROOT}")
if f"run_dir={RUN_DIR}" not in owner_txt.splitlines():
    die(f"TMP_ROOT OWNER run_dir mismatch under {TMP_ROOT}")
print(f"owner_ok tmp_root={TMP_ROOT}")
PY

# Remove only after Python preconditions exit 0
rm -rf -- "$TMP_ROOT"
printf 'tmp_root_post_release_cleaned=%s at_utc=%s\n' \
  "$TMP_ROOT" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
  | tee -a "$RUN_DIR/preflight/tmp_root_cleanup.txt"
```

Do **not** delete `$RUN_DIR` or any historical run tree (including
`s3r3_a4_paired_eval_20260717_124409`).

## Compact evidence return (required)

Return under `phase6/artifacts/s3r3_cuda_evidence/a4_paired_eval/`:

- `task_packet.md` (this file, as executed)
- `startup_status.md`, `final_status.md`, `config.env`
- `gpu_lease.json` (acquire + release)
- `input_hashes.txt` / `output_hashes.json` / `artifact_manifest.sha256`
- `preflight/` (adapter SHA, shard proof, secret scan, idle proofs, lineage,
  `tmp_root_owner.txt`, `tmp_ipc_budget.txt`, `tmp_root_cleanup.txt`)
- Per arm: merged `free_rollout_detail.jsonl`, per-shard reports/logs,
  secret-free env/commands with exact `CUDA_VISIBLE_DEVICES` and TMPDIR roots
- `paired_eval_report.json` (+ short `.md`)
- `handoff.json` with gate booleans
- **No** raw secrets, **no** multi-GB weight copies

## Historical operational evidence (not acceptance)

Prior CUDA attempt (immutable; **no** accepted rollout). **Two** pre-acceptance
executable blockers on the same run; historical tree **retained**:

| # | Blocker | When | Detail |
|---|---|---|---|
| 1 | `BLOCKED_PACKET_PATH_MISMATCH` | Attempt 1 (packet STREAM1) | Frozen dataset root `/root/autodl-tmp/data/stream1_v1.0`; missing flat `agent_sft_*.jsonl` |
| 2 | `ZMQ_IPC_PATH_TOO_LONG` | Attempt 2 (unapproved `stream1_final`; operator-stopped) | TMPDIR under long `$RUN_DIR/tmp/armA_gpu*` → vLLM ZMQ IPC path len **119 > 107** (`sockaddr_un.sun_path`); both shards failed at engine bind |

| Field | Value |
|---|---|
| Run name | `s3r3_a4_paired_eval_20260717_124409` |
| Recorded status | `BLOCKED_PACKET_PATH_MISMATCH` (primary; lease release reason) |
| Secondary pre-acceptance | ZMQ IPC path over 107 under `$RUN_DIR/tmp/...` (see `preflight/launch_failure_diagnostics.txt`) |
| Accepted rollout | **none** |
| Lease | **released** 2026-07-17T12:47:59Z; GPUs idle |
| Compact evidence | `phase6/artifacts/s3r3_cuda_evidence/path_blocker/` |
| This packet | Prospective: `…/stream1_final` + corpus SHAs **and** short `/tmp/p6s3r3_${RUN_STAMP}` for all four shard launches |

Do not treat the blocked run as partial acceptance. Fresh retry uses a **new**
`RUN_NAME` under this amended packet. Do **not** delete the historical run.

## Explicit non-goals

- No GRPO / ART train loop
- No unspecified Arm B merge/serve path
- No F5 / T8 / S4
- No edits to `phase6/artifacts/s3r2_cuda_evidence/t4r2/` residual REJECT fields
- No undeclared pip dependencies for bootstrap
- No claim of free_rollout RNG seed identity across arms
- No relaunch against unfrozen / unapproved Stream1 paths
- No TMPDIR under `$RUN_DIR` (ZMQ IPC path trap)
- No deletion of historical blocked run trees

## CUDA environment

See `phase6/tickets/cuda-server-environment-phase6-tier1-tier2-20260713.md`.
Use **vLLM runtime** Python for this inference-only unit (same as R3). Re-verify
when the server is powered on; do not assume previous session state.
