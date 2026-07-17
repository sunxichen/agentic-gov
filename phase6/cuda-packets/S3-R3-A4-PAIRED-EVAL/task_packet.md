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
| Stream1 corpus | `/root/autodl-tmp/data/stream1_v1.0` |
| T7 supplemental | `/root/agentic-gov/phase6/artifacts/s3r3_a4_dev_evidence/t4r2_t7_hard_tasks_supplemental.jsonl` |
| vLLM Python | `/root/autodl-tmp/src/OpenPipe-ART-main/vllm_runtime/.venv/bin/python` |

Arm B **must** use the merged base above as `--agent-model` / `--agent-tokenizer`
and attach the frozen adapter via **`--agent-lora-path`** only. Do **not** use an
unspecified “served merged final” path. Preflight:

```bash
ADAPTER=/root/autodl-fs/agentic-gov-runs/s3r2_t4r2_b1r2_20260717_143808/.art/agentic-gov-phase6-grpo/models/agent-grpo-s3r2_t4r2_b1r2_20260717_143808/checkpoints/0015/adapter_model.safetensors
test -f "$ADAPTER"
test "$(sha256sum "$ADAPTER" | awk '{print $1}')" = \
  ef3389856fbf5e8657e4cb68eae8a7ff0132f6149d5271bc080a282742f1bc98
```

Abort on mismatch. Do not copy multi-GB weights into compact evidence.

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

export STREAM1=/root/autodl-tmp/data/stream1_v1.0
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
```

Do **not** set unused training-only variables (`MERGED_AGENT` for launchers,
`AGENT_MAX_CONCURRENT_REQUESTS`, `SIM_MAX_MODEL_LEN`, global `SEED` for free
rollout, `PHASE6_*` train flags). This unit is free_rollout only.

## Preflight (fail-closed)

Before claiming the lease / any rollout:

1. **Counts / shards**
   - recovery unique 99 + 15
   - full split 114 rows
   - shard_gpu0 + shard_gpu1 = 57 + 57, disjoint task_ids, union = full split
2. **Adapter SHA** (command above)
3. **Paths exist:** agent model/tokenizer, sim base, sim LoRA/tokenizer,
   Stream1, T7 supplemental, both shards
4. **vLLM env imports:** `torch`, `vllm`, `transformers`, `agentic_gov`,
   `phase6.free_rollout_eval`
5. **Lease:** write `gpu_lease.json` owner `cuda-s3r3-a4-paired-eval`,
   GPUs `[0,1]`, ticket `S3-R3`, unit `A4-paired-eval`
6. **Secret scan** zero findings
7. **Idle:** no residual train/vLLM/ray/torchrun/free_rollout processes;
   both GPUs idle
8. **Storage:** durable under `/root/autodl-fs/agentic-gov-runs/`; never
   overwrite T4-R2 / F1-V historical trees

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
# GPU 0 shard
mkdir -p "$RUN_DIR/tmp/armA_gpu0"/{vllm_cache,triton}
CUDA_VISIBLE_DEVICES=0 \
TMPDIR=$RUN_DIR/tmp/armA_gpu0 \
VLLM_CACHE_ROOT=$RUN_DIR/tmp/armA_gpu0/vllm_cache \
TRITON_CACHE_DIR=$RUN_DIR/tmp/armA_gpu0/triton \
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

# GPU 1 shard
mkdir -p "$RUN_DIR/tmp/armA_gpu1"/{vllm_cache,triton}
CUDA_VISIBLE_DEVICES=1 \
TMPDIR=$RUN_DIR/tmp/armA_gpu1 \
VLLM_CACHE_ROOT=$RUN_DIR/tmp/armA_gpu1/vllm_cache \
TRITON_CACHE_DIR=$RUN_DIR/tmp/armA_gpu1/triton \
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
# GPU 0 shard
mkdir -p "$RUN_DIR/tmp/armB_gpu0"/{vllm_cache,triton}
CUDA_VISIBLE_DEVICES=0 \
TMPDIR=$RUN_DIR/tmp/armB_gpu0 \
VLLM_CACHE_ROOT=$RUN_DIR/tmp/armB_gpu0/vllm_cache \
TRITON_CACHE_DIR=$RUN_DIR/tmp/armB_gpu0/triton \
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

# GPU 1 shard
mkdir -p "$RUN_DIR/tmp/armB_gpu1"/{vllm_cache,triton}
CUDA_VISIBLE_DEVICES=1 \
TMPDIR=$RUN_DIR/tmp/armB_gpu1 \
VLLM_CACHE_ROOT=$RUN_DIR/tmp/armB_gpu1/vllm_cache \
TRITON_CACHE_DIR=$RUN_DIR/tmp/armB_gpu1/triton \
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
- [ ] Compact evidence secret-free; checksums recorded

Soft / report-only: point estimate, per-task deltas, canary CI.

## Compact evidence return (required)

Return under `phase6/artifacts/s3r3_cuda_evidence/a4_paired_eval/`:

- `task_packet.md` (this file, as executed)
- `startup_status.md`, `final_status.md`
- `gpu_lease.json` (acquire + release)
- `input_hashes.txt` / `output_hashes.json` / `artifact_manifest.sha256`
- `preflight/` (adapter SHA, shard proof, secret scan, idle proofs, lineage)
- Per arm: merged `free_rollout_detail.jsonl`, per-shard reports/logs,
  secret-free env/commands with exact `CUDA_VISIBLE_DEVICES`
- `paired_eval_report.json` (+ short `.md`)
- `handoff.json` with gate booleans
- **No** raw secrets, **no** multi-GB weight copies

## Explicit non-goals

- No GRPO / ART train loop
- No unspecified Arm B merge/serve path
- No F5 / T8 / S4
- No edits to `phase6/artifacts/s3r2_cuda_evidence/t4r2/` residual REJECT fields
- No undeclared pip dependencies for bootstrap
- No claim of free_rollout RNG seed identity across arms

## CUDA environment

See `phase6/tickets/cuda-server-environment-phase6-tier1-tier2-20260713.md`.
Use **vLLM runtime** Python for this inference-only unit (same as R3). Re-verify
when the server is powered on; do not assume previous session state.
