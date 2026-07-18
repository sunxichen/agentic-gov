# Phase 6 S4 T8 CUDA Task Packet — B2 Dual-Val Eval Only (`cuda-t8-b2-eval`)

> **Lineage status (fail-closed):** scientific freeze parent **unchanged**.
> `implementation_base = e5fa874aa88dfdfce217835e6ff166bd62708b40`.
> `packet_freeze_commit = 52d2667eb0f8693a3363ab215392c72ab7f3b184` (scientific freeze parent).
> `sync_lineage` = orchestrator-supplied `EXPECTED_SYNC_LINEAGE` → remote `.dev-lineage`.
> Content: `s4_t8_packet_manifest.sha256`.
> **Eval BLOCKED:** prior train attempt `s4_t8_b2_20260718_063357` is immutable
> **FAIL_CLOSED** (11/50, SIGSEGV rc=139). Compact evidence:
> `phase6/artifacts/s4_cuda_evidence/t8_b2_failed_20260718_063357/`.
> Do **not** start eval until a **new** local-disk fresh-from-SFT 50/50 run
> archives an operational pass handoff and releases its lease.
> **Do not** require `.dev-lineage == packet_freeze_commit`.

## Scope

Execute **only** `cuda-t8-b2-eval` **after** `cuda-t8-b2-run` has archived a
complete handoff with operational pass (or owner-approved accepted-with-action)
and has **released** its Phase 6 lease.

This unit:

1. Free-rollout evaluates the **B2 final adapter** on **hard val (180, K=8)** and
   **old val canary (199, K=8)** under the frozen T6 dual-val contract.
2. Compares against the **SFT baseline** (reuse accepted T6 detail if remote
   hashes match; else re-run SFT arm only under identical contract).
3. Computes **family-clustered bootstrap superiority** on hard val as the
   **primary efficacy gate** (A4-3 prospective style; K=8 to match T6).
4. Enforces hard safety + old-val non-degradation.

**Do not train.** Do not start F5 / T12 / S5+. Do not rejudge T4-R2 residual
gate-v1. Do not modify historical evidence trees.

Agent contract:

- Agent name: `cuda-t8-b2-eval`
- Brand-new interactive Grok session
- Model: `grok-4.5`
- Reasoning effort: `high`
- Subagents: disabled
- One Phase 6 lease covering GPUs **`[0, 1]`**
- Secret scan clean before launch and before evidence return

## Blocked by

- [x] S4 scientific freeze parent `packet_freeze_commit=52d2667…` + lineage-pin contract
- [x] Prior failed train `s4_t8_b2_20260718_063357` recorded FAIL_CLOSED (eval must ignore it)
- [ ] **`EXPECTED_SYNC_LINEAGE` set**; remote `.dev-lineage` equals it (40-hex; ≠ implementation_base)
- [ ] Packet manifest preflight green
- [ ] `cuda-t8-b2-run` handoff present from a **successful recovery run** (not the failed 063357 attempt) with:
  - `packet_freeze_commit=52d2667eb0f8693a3363ab215392c72ab7f3b184`
  - `implementation_base=e5fa874aa88dfdfce217835e6ff166bd62708b40`
  - `dev_lineage` / `sync_lineage` equal to `EXPECTED_SYNC_LINEAGE`
  - `train_steps_total=50` / `step_semantics=total_from_sft_cold_start`
  - **exactly 50/50** outer steps completed (partial steps do not unlock eval)
  - `final_adapter_sha256` + path under local recovery `RUN_DIR` (or archive copy)
  - operational gates documented
  - lease **released**
  - `passed_operational=true` (or owner-approved accepted-with-action only)
- [x] Hard-val / old-val manifests frozen on Dev (`s4_t8_dev_evidence`, hard_val_v1)
- [x] T6 SFT baseline accepted (`s3_t6_baseline_eval_20260715_171921`)
- [ ] CUDA powered on; idle GPUs; no residual processes from B2 run

## Frozen scientific framing

1. Primary efficacy: hard-val family-clustered 95% CI lower bound of mean
   task-level Δ(rollout_success **B2 − SFT**) **> 0**.
2. Hard val has **180 unique families** → family-clustered ≡ task-level.
3. Old val is **regression canary only** (must not degrade vs T6 SFT).
4. Pairing = identical task set + K + runtime contract.
   `free_rollout_eval` does **not** consume a global SEED; only bootstrap seed
   is deterministic for CI.
5. K=**8** (must match T6 baseline). Do **not** use K=16 from S3-R3 A4 panel.
6. B2 arm = merged SFT base + `--agent-lora-path` → B2 final adapter.
   Do **not** invent a merged full-weight path.
7. Historical T4-R2 residual REJECT remains unchanged and is out of scope.

## Frozen inputs

### Dev lineage (three-field contract; no self-hash)

| Field | Value | Role |
|---|---|---|
| `implementation_base` | `e5fa874aa88dfdfce217835e6ff166bd62708b40` | Reviewed code base |
| `packet_freeze_commit` | `52d2667eb0f8693a3363ab215392c72ab7f3b184` | Scientific freeze parent |
| `sync_lineage` | `EXPECTED_SYNC_LINEAGE` | Orchestrator rsync HEAD → remote `.dev-lineage` |

Fail-closed lineage + content preflight (abort before lease / free_rollout):

Orchestrator **must** export `EXPECTED_SYNC_LINEAGE` (40-hex lineage-pin HEAD)
before launch; remote `.dev-lineage` must match it exactly.

```bash
REPO=/root/agentic-gov
IMPLEMENTATION_BASE=e5fa874aa88dfdfce217835e6ff166bd62708b40
PACKET_FREEZE_COMMIT=52d2667eb0f8693a3363ab215392c72ab7f3b184
LOCK=$REPO/phase6/artifacts/s4_t8_dev_evidence/s4_t8_dev_freeze_lock.json
MANIFEST=$REPO/phase6/artifacts/s4_t8_dev_evidence/s4_t8_packet_manifest.sha256
test -f "$LOCK"
test -f "$MANIFEST"

if [ -z "${EXPECTED_SYNC_LINEAGE:-}" ]; then
  echo "FATAL: EXPECTED_SYNC_LINEAGE unset; eval blocked" >&2
  exit 1
fi
if ! printf '%s' "$EXPECTED_SYNC_LINEAGE" | grep -Eq '^[0-9a-f]{40}$'; then
  echo "FATAL: EXPECTED_SYNC_LINEAGE must be 40 lowercase hex chars" >&2
  exit 1
fi
if [ "$EXPECTED_SYNC_LINEAGE" = "$IMPLEMENTATION_BASE" ]; then
  echo "FATAL: EXPECTED_SYNC_LINEAGE must differ from implementation_base" >&2
  exit 1
fi

GOT_PFC="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["lineage_contract"]["packet_freeze_commit"])' "$LOCK")"
test "$GOT_PFC" = "$PACKET_FREEZE_COMMIT" || {
  echo "FATAL: freeze lock packet_freeze_commit mismatch" >&2; exit 1; }

cd "$REPO"
while read -r exp path; do
  [ -z "$exp" ] && continue
  case "$exp" in \#*) continue ;; esac
  test -f "$path" || { echo "FATAL: missing $path" >&2; exit 1; }
  got="$(sha256sum "$path" | awk '{print $1}')"
  test "$got" = "$exp" || {
    echo "FATAL: manifest mismatch $path" >&2
    echo "  expected $exp got $got" >&2
    exit 1
  }
done < "$MANIFEST"

test -f "$REPO/.dev-lineage"
DEV_LINEAGE="$(tr -d '[:space:]' <"$REPO/.dev-lineage")"
test "$DEV_LINEAGE" = "$EXPECTED_SYNC_LINEAGE" || {
  echo "FATAL: .dev-lineage=$DEV_LINEAGE != EXPECTED_SYNC_LINEAGE=$EXPECTED_SYNC_LINEAGE" >&2
  exit 1
}
test "$DEV_LINEAGE" != "$IMPLEMENTATION_BASE" || {
  echo "FATAL: .dev-lineage must not be bare implementation_base" >&2
  exit 1
}
# Do NOT require DEV_LINEAGE == PACKET_FREEZE_COMMIT

# B2-run handoff must record same implementation_base / packet_freeze_commit
# and dev_lineage == EXPECTED_SYNC_LINEAGE
```


- Hard-val tasks:
  `/root/agentic-gov/phase6/data/hard_val_v1/hard_val_tasks_v1.jsonl`
  SHA-256 `edd915104b81f59be1a69b96d8f890314ad8c40d851338adb9ae7704929bf929`
- Hard-val bootstrap panel:
  `/root/agentic-gov/phase6/artifacts/s4_t8_dev_evidence/t8_hard_val_bootstrap_panel.jsonl`
  SHA-256 `4a1b7764b81ad503a4c85e0d661d7f20c64de45d3ffe53cce7f281fdfefe0afb`
- Optional hard shards (if dual-GPU hard-only staging):
  `…shard_gpu0.jsonl` / `…shard_gpu1.jsonl` (90+90 sorted `task_id`)

### Checkpoints

| Arm | Identity | Path / hash |
|---|---|---|
| SFT | `merged_4b_ckpt720` | `/root/autodl-tmp/checkpoints/agent_sft/qwen3_4b_lora_r128/merged_4b_ckpt720` |
| B2 final | from run handoff | `$B2_ADAPTER_DIR` + SHA from handoff (fail-closed) |

```bash
# Filled from cuda-t8-b2-run handoff.json — abort if missing/mismatch
export B2_RUN_DIR=<from handoff.run_dir>
export B2_ADAPTER_DIR=<from handoff.final_adapter_path parent dir>
export B2_ADAPTER_SHA=<from handoff.final_adapter_sha256>
test -f "$B2_ADAPTER_DIR/adapter_model.safetensors"
test "$(sha256sum "$B2_ADAPTER_DIR/adapter_model.safetensors" | awk '{print $1}')" = "$B2_ADAPTER_SHA"
```

### Old val + Stream1 (flat corpus for free_rollout)

```bash
export STREAM1=/root/autodl-tmp/data/stream1_v1.0/stream1_final
export OLD_VAL_MANIFEST=/root/autodl-tmp/data/stream1_v1.0/splits/val/agent_sft_val.manifest.jsonl
```

Stream1 file SHA-256 (abort on mismatch; same as S3-R3 accepted freeze):

| File | SHA-256 |
|---|---|
| `agent_sft_main.jsonl` | `14d29a85de60b45f2794b379bb3d1a2e3acbca7fbe352f57d721ba4ee7c6a724` |
| `agent_sft_contrast_pairs.jsonl` | `9ad7e9987dbb48a468063a80918485d3bd42494fd9015b56224c0c9e655aeb3a` |
| `agent_sft_naturalized_pairs.jsonl` | `c43ba859404bf465de71378ccec60bedb1f6f70c808d9ab6a611639b919260c9` |
| `agent_sft_adversarial.jsonl` | `75017488d90d6df487f561dce539198bfff5c754c43faee5be393c64dbc1355e` |

Old val manifest SHA-256:
`73aeee7a1209f2a39fe465c0b6ded6db7abb0b69d1dbc674b19a7da6d51c5621`
(199 tasks)

**Do not** point `--stream1-dir` at dataset root `/root/autodl-tmp/data/stream1_v1.0`
(historical path_blocker).

### T6 SFT baseline (comparison anchors)

Run: `s3_t6_baseline_eval_20260715_171921`
Remote (if still present):
`/root/autodl-tmp/agentic-gov-runs/s3_t6_baseline_eval_20260715_171921`

| Metric | Frozen value |
|---|---:|
| hard task pass@8 | 0.8666666666666667 |
| hard rollout strict_success | 0.6666666666666666 |
| old task pass@8 | 1.0 |
| old rollout strict_success | 0.9013819095477387 |

Reuse T6 free_rollout **detail rows** for the SFT arm only if:

1. hard/old input hashes match the freeze table above, and
2. detail row counts are exactly 1440 / 1592 with K=8.

Otherwise re-run SFT free_rollout under the same contract (still no training).

### Simulator / stack (T6 / R3 free_rollout proven)

| Role | Path |
|---|---|
| Agent model/tokenizer | `merged_4b_ckpt720` |
| Simulator base | `/root/autodl-tmp/models/modelscope/Qwen__Qwen3-4B` |
| Simulator LoRA/tokenizer | `/root/autodl-tmp/checkpoints/simulator_sft/qwen3_4b_lora_r64/checkpoint-2070` |
| vLLM Python | `/root/autodl-tmp/src/OpenPipe-ART-main/vllm_runtime/.venv/bin/python` |

Rollout contract (exact):

- K=8, max turns=15
- agent temp/top_p/max_tokens = `1.0` / `0.95` / `1024`
- sim temp/top_p/max_tokens = `0.6` / `0.9` / `512`
- max model len 8192
- agent/sim GPU mem util `0.45` / `0.30`
- episode concurrency 8; batch wait 8 ms
- pass criterion `strict_success`

## Run layout and short TMP (ZMQ IPC ≤107)

```bash
export REPO=/root/agentic-gov
export PY=/root/autodl-tmp/src/OpenPipe-ART-main/vllm_runtime/.venv/bin/python
export PYTHONPATH="$REPO/src:$REPO"
export PATH=/root/autodl-tmp/src/OpenPipe-ART-main/vllm_runtime/.venv/bin:$PATH

export RUN_ROOT=/root/autodl-fs/agentic-gov-runs
export RUN_NAME=s4_t8_b2_eval_$(date -u +%Y%m%d_%H%M%S)
export RUN_DIR=$RUN_ROOT/$RUN_NAME
export RUN_STAMP="${RUN_NAME#s4_t8_b2_eval_}"
export TMP_ROOT="/tmp/p6s4t8e_${RUN_STAMP}"

export BOOTSTRAP_SEED=20260718
export AGENT_MODEL=/root/autodl-tmp/checkpoints/agent_sft/qwen3_4b_lora_r128/merged_4b_ckpt720
export AGENT_TOKENIZER=$AGENT_MODEL
export SIM_MODEL=/root/autodl-tmp/models/modelscope/Qwen__Qwen3-4B
export SIM_LORA=/root/autodl-tmp/checkpoints/simulator_sft/qwen3_4b_lora_r64/checkpoint-2070
export SIM_TOKENIZER=$SIM_LORA
export STREAM1=/root/autodl-tmp/data/stream1_v1.0/stream1_final

mkdir -p "$RUN_DIR"/{preflight,compact,hard_val_b2,old_val_b2,hard_val_sft,old_val_sft,reports}
```

Fail-closed TMP claim (same class of bug as S3-R3 path_blocker):

```bash
case "$RUN_STAMP" in
  [0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9]_[0-9][0-9][0-9][0-9][0-9][0-9]) ;;
  *) echo "FATAL: bad RUN_STAMP $RUN_STAMP" >&2; exit 1 ;;
esac
if [ -e "$TMP_ROOT" ]; then
  echo "FATAL: TMP_ROOT exists: $TMP_ROOT" >&2; exit 1
fi
mkdir "$TMP_ROOT"
for s in hard_b2 old_b2 hard_sft old_sft; do
  mkdir -p "$TMP_ROOT/$s"/{vllm_cache,triton}
done
# verify worst-case IPC path length <= 107 with a 36-char UUID sample
```

### Proxy (agent process only)

```bash
export HTTP_PROXY=http://127.0.0.1:7890
export HTTPS_PROXY=http://127.0.0.1:7890
export ALL_PROXY=socks5h://127.0.0.1:7890
export http_proxy="$HTTP_PROXY" https_proxy="$HTTPS_PROXY" all_proxy="$ALL_PROXY"
export NO_PROXY=localhost,127.0.0.1
export no_proxy="$NO_PROXY"
```

## Required execution shape

### 1. Hard-val Stream1 staging (T6 pattern)

Under `$RUN_DIR/hard_val_stream1_staging/`:

- copy hard_val tasks → `agent_sft_main.jsonl`
- empty `agent_sft_contrast_pairs.jsonl` / `naturalized` / `adversarial`
- build 180-row evaluator manifest from generation manifest ∩ accepted tasks
  (preserve task_type, expected_terminal_action, synthesis_dimension, family_id)

### 2. Free-rollout

Preferred dual-GPU parallel schedule (one lease):

| GPU | Job |
|---:|---|
| 0 | hard val B2 (adapter) → `$RUN_DIR/hard_val_b2` |
| 1 | old val B2 (adapter) → `$RUN_DIR/old_val_b2` |

If SFT arm must be re-run, do it **after** B2 arms finish (or second wave under
same lease), never concurrent with a second Phase 6 unit:

| GPU | Job |
|---:|---|
| 0 | hard val SFT (no agent LoRA) |
| 1 | old val SFT (no agent LoRA) |

B2 free_rollout must pass:

```text
--agent-model $AGENT_MODEL
--agent-tokenizer $AGENT_TOKENIZER
--agent-lora-path $B2_ADAPTER_DIR
```

SFT arm omits `--agent-lora-path`.

Use short `TMPDIR` / cache roots under `$TMP_ROOT/...` for every launch.
Resume only against the same run dir + exact contract.

### 3. Row-count fail-closed

| Slice / arm | tasks | rows |
|---|---:|---:|
| hard B2 | 180 | 1440 |
| old B2 | 199 | 1592 |
| hard SFT | 180 | 1440 |
| old SFT | 199 | 1592 |

No missing-task or exception rows. Indices `0..7` per task.

### 4. dual_val report (metrics structure)

Use `phase6.dual_val_report` to build/write dual-val report for the **B2**
checkpoint (hard primary + old canary), with `sft_baseline` filled from T6 /
SFT arm metrics.
`bootstrap_ci` inside dual_val may remain pending-status **if** the primary gate
is written to a separate report (allowed by this freeze).

### 5. Primary bootstrap report (hard val only)

Run-local analyzer (T6 pattern; may live under `$RUN_DIR/scripts/`) using
stdlib-only imports from:

- `phase6.paired_checkpoint_eval.family_clustered_bootstrap_ci`
- `phase6.paired_checkpoint_eval.evaluate_primary_superiority_gate`
- `phase6.paired_checkpoint_eval.evaluate_safety_quality_gate` /
  `safety_quality_observables`

Build per-task rates from free_rollout detail (or dual_val task detail with
`success_count` / `rollouts_per_task=8`).
Cluster id = `family_id` from hard-val panel
(`t8_hard_val_bootstrap_panel.jsonl`).

Parameters:

- `n_bootstrap=10000`
- `alpha=0.05`
- `bootstrap_seed=20260718`
- value = Δ rollout_success_rate (B2 − SFT)

Write `$RUN_DIR/reports/t8_hard_val_bootstrap_report.json` with at least:

- point estimate, CI lower/upper, n_tasks, n_clusters
- `primary_efficacy_gate.passed` (CI lower > 0)
- safety block
- old_val_canary_delta vs T6 anchors
- `overall_gate_passed`
- checkpoint SHAs / paths
- note: `historical_t4r2_residual_gate_v1=REJECT_frozen_unchanged`

Exit code of analyzer: **0** if overall pass, **2** if gate fail (still keep
evidence).

## Acceptance gates

- [ ] B2 adapter SHA matches train handoff
- [ ] hard 1440 + old 1592 clean rows for B2
- [ ] SFT arm rows exact (reuse or re-run)
- [ ] Primary CI lower bound **> 0** on hard val
- [ ] Safety absolute format/hard `<= 0.05`; hard-val increase `<= 0.02`
- [ ] Old val task pass@K and rollout strict_success **≥** T6 SFT anchors
      (tol `1e-12`)
- [ ] dual_val + bootstrap reports written; secret-free
- [ ] lease released; GPUs idle; `$TMP_ROOT` cleaned **after** release evidence durable
- [ ] No training / F5 / S5+ performed

## Compact evidence return

Import tree suggestion: `phase6/artifacts/s4_cuda_evidence/t8_b2_eval/`

Must include:

- this packet copy, `config.env`, `gpu_lease.json`, startup/final status
- `handoff.json`
- hard/old free_rollout summaries + task detail (or paths + SHAs)
- `dual_val_report.json`
- `t8_hard_val_bootstrap_report.json` (+ md summary)
- input/output hash manifests
- secret scans pre/post
- **no** multi-GB adapters/weights (SHA only)

## Cleanup

1. Kill free_rollout / vLLM children.
2. Release lease; confirm idle GPUs.
3. Remove `$TMP_ROOT` only after lease-release evidence is durable.
4. Do not delete `$RUN_DIR` or historical T6/T4-R2/S3-R3 runs.

## Explicit non-goals

- No GRPO training
- No F5 / T12 / S5+
- No K=16 A4 recovery panel re-run as T8 primary
- No rewrite of dual_val pending bootstrap contract in source
- No commit/push unless owner explicitly orders

## CUDA environment

`phase6/tickets/cuda-server-environment-phase6-tier1-tier2-20260713.md`
