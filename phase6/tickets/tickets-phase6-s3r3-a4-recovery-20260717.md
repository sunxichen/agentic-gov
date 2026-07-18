# Tickets: Phase 6 S3-R3 — Amendment A4 paired-eval recovery

> 日期：2026-07-17（accepted 2026-07-18）
> 状态：**S3-R3 accepted under A4**（CUDA paired eval PASS；historical T4-R2 residual gate-v1 REJECT unchanged）
> （历史 CUDA attempt `s3r3_a4_paired_eval_20260717_124409`：
> (1) `BLOCKED_PACKET_PATH_MISMATCH`；(2) ZMQ IPC path >107 under long
> `$RUN_DIR/tmp`；无 accepted rollout；lease 已释放；历史 run 保留）
> 来源 spec：`phase6/spec/spec-phase6-tier1-tier2-rl-effectiveness-20260709.md`
> （含 Amendment A1–A4）
> 上游 ledger：`handoff/handoff-phase6-s3r2-acceptance-20260717.md`
> 本阶段 acceptance ledger：`handoff/handoff-phase6-s3r3-a4-acceptance-20260718.md`
> 阶段定位：S3-R3，插在 S3-R2（executed, rejected）与 S4 之间；
> **不** 改写历史 T4-R2 REJECT；**不** 自动启动 S4/T8/F5
> 环境契约：`phase6/tickets/cuda-server-environment-phase6-tier1-tier2-20260713.md`

## 背景一句话

T4-R2 在冻结 gate v1 下因绝对 `late residual > 0` 失败（实测
`-0.108705`），但 F1/F2/A3 的 operational 目标均达成。独立科学判断：
选择条件化 probe residual **不能** 再作为主功效门；需要 **prospective**
成对 checkpoint 评估（SFT start vs T4-R2 final）给出可辩护的功效证据。
历史 T4-R2 保持 REJECT / operational PASS / efficacy INCONCLUSIVE under residual gate v1；
S3-R3 A4 paired-eval 现已 PASS 并关闭 S3-R3。

## 冻结原则

1. **不追溯改判**：T4-R2 compact residual 证据与 REJECT 结论只读。
2. **不训练**：本阶段 CUDA 单元只做 paired free-rollout eval，不跑 GRPO、
   不启用 F5、不进入 T8/S4。
3. **不声称过度**：不把 step-1 residual 当作 null；不量化 winner's-curse；
   不把 T4-R vs T4-R2 当作干净自然实验。
4. **feature-gated / fail-closed**：A4 训练遥测默认关闭；缺 path / 缺 F2 /
   缺 route 时硬失败。

## DAG 与 Agent

```text
Dev: A4 telemetry + analyzer + recovery manifest + packet freeze
        │
        ▼
CUDA: cuda-s3r3-a4-paired-eval  (eval only; completed PASS)
        │
        ▼
Dev: consume compact evidence → paired report → S3-R3 ACCEPTED under A4
        │
        └──► S4 eligible for owner-approved opening only (not started)
```

- CUDA Agent：`cuda-s3r3-a4-paired-eval`
- Model：`grok-4.5`，reasoning `high`，`--no-subagents`
- One Phase 6 lease covering required GPUs; secret scan + fail-closed preflight

## Dev work packages

### D1 — Matched residual telemetry（feature-gated）

**What:** `PHASE6_A4_RESIDUAL_ACCOUNTING` + `LEARNABILITY_OUTCOME_AUDIT_PATH`
in `train_grpo` / `minloop_launcher`.

- Population = pre-filter gradient-eligible non-canary
- Canary excluded from num/den
- Dropped all-pass/all-fail retained
- Legacy probe residual metrics marked diagnostic-only
- Default off; fail-closed when enabled without prerequisites

**Status:** implemented + unit tested on Dev.

### D2 — Paired-eval analyzer（CPU）

**What:** `phase6/paired_checkpoint_eval.py`

- Recovery manifest freeze from T4-R2 selection audit
- Exact task/K/arm alignment validation
- Per-task rollout-rate deltas
- Family-clustered deterministic bootstrap (stdlib only)
- Primary panel vs canary observational panel
- Prospective superiority gate: CI lower bound > 0 on non-canary

**Status:** implemented + unit tested on Dev; CUDA analyzer exit 0 on accepted run.

### D3 — Recovery manifest freeze

**Artifact:** `phase6/artifacts/s3r3_a4_dev_evidence/`

| Check | Expected |
|---|---:|
| Unique gradient-eligible non-canary | 99 |
| Unique canary | 15 |
| Core exposures | 105 |
| Canary exposures | 15 |

**Status:** frozen on Dev.

### D4 — Spec / packet / stage plan

- Amendment A4 in main spec
- CUDA packet `phase6/cuda-packets/S3-R3-A4-PAIRED-EVAL/task_packet.md`
- Stage plan inserts S3-R3 as blocked on Dev freeze / pending CUDA eval
- Historical S3-R2 row unchanged

**Status:** this ticket + packet; stage plan closed to S3-R3 accepted under A4.

### D5 — Packet Stream1 path amendment（post path_blocker）

**What:** Prospective operational fix after CUDA fail-closed blocker. Packet
now freezes flat corpus path required by `phase6.free_rollout_eval`:

- `STREAM1=/root/autodl-tmp/data/stream1_v1.0/stream1_final` (not dataset root)
- Fail-closed preflight for all four `agent_sft_*.jsonl` with exact SHA-256
  from imported path_blocker evidence
- Frozen T7 17-task supplemental and all other runtime/checkpoint contracts
  **unchanged**
- Analyzer / scientific gates **unchanged**

**Status:** packet amended; exercised successfully on accepted CUDA run.

### D6 — Packet short TMP_ROOT / ZMQ IPC amendment

**What:** Second pre-acceptance executable blocker from the same imported
diagnostics (`preflight/launch_failure_diagnostics.txt`). Attempt 2 reached
vLLM but both shards failed because TMPDIR under the long `$RUN_DIR` produced
ZMQ IPC paths longer than **107** characters.

Packet now requires:

- Short run-scoped `$TMP_ROOT=/tmp/p6s3r3_${RUN_STAMP}` (deterministic from
  `RUN_NAME` timestamp suffix)
- All four shard launches (Arm A GPU0/1, Arm B GPU0/1) use
  `$TMP_{A0,A1,B0,B1}` for TMPDIR / VLLM_CACHE_ROOT / TRITON_CACHE_DIR
- Durable outputs remain under `$RUN_DIR`
- Fail-closed exclusive claim (abort on collision/unsafe reuse)
- IPC budget verify (worst-case path with 36-char UUID ≤ 107) recorded in
  preflight + `config.env` / startup evidence
- Cleanup of `$TMP_ROOT` **only after** all processes exit **and** lease
  release evidence is durable
- Runtime / scientific contracts **unchanged**; historical run **not** deleted

**Status:** packet amended; exercised successfully on accepted CUDA run
(`TMP_ROOT=/tmp/p6s3r3_20260717_130916`; cleaned after lease release).

## Historical CUDA operational evidence（immutable; not acceptance）

| Field | Value |
|---|---|
| Run name | `s3r3_a4_paired_eval_20260717_124409` |
| Agent | `cuda-s3r3-a4-paired-eval` |
| Primary status | `BLOCKED_PACKET_PATH_MISMATCH` |
| Blocker 1 | Packet froze `STREAM1=/root/autodl-tmp/data/stream1_v1.0` (dataset root); free_rollout needs flat `agent_sft_*.jsonl` under stream1_dir |
| Blocker 2 (pre-acceptance) | After unapproved `stream1_final` relaunch reached vLLM: TMPDIR under `$RUN_DIR/tmp/armA_gpu*` → ZMQ IPC path **119 > 107** (`sockaddr_un.sun_path`); both shards failed at bind |
| Arm A / Arm B / analyzer | no accepted rollout |
| Lease | **released** 2026-07-17T12:47:59Z; residual processes none; GPUs idle |
| Compact evidence | `phase6/artifacts/s3r3_cuda_evidence/path_blocker/` (historical tree retained) |
| Next | Superseded by accepted run `s3r3_a4_paired_eval_20260717_130916` under amended packet |

Do **not** treat the blocked attempt as partial acceptance or re-use its
run directory for a successful claim. Do **not** delete the historical run.

## CUDA execution unit（eval only）— accepted run

See packet for full contract. Summary:

| Item | Frozen value |
|---|---|
| Agent | `cuda-s3r3-a4-paired-eval` |
| Accepted run | `s3r3_a4_paired_eval_20260717_130916` |
| Dev lineage | `1ee4c60` |
| K | **16** |
| Tasks | 99 core + 15 canary; dual-GPU shards **57+57** by sorted `task_id` |
| Stream1 | **`/root/autodl-tmp/data/stream1_v1.0/stream1_final`** (flat corpus; SHA preflight on four `agent_sft_*.jsonl`) |
| Temp/cache | **`$TMP_ROOT=/tmp/p6s3r3_20260717_130916`** short path; shards `a0/a1/b0/b1`; durable out under `$RUN_DIR` only; IPC ≤107; cleanup after lease release |
| T7 supplemental | frozen 17 hard tasks (unchanged) |
| Stack | R3 free_rollout: merged SFT agent model+tokenizer; Qwen3-4B sim base; sim LoRA/tokenizer `checkpoint-2070`; sim max tokens 512; agent/sim GPU mem **0.45/0.30**; episode concurrency **8**; batch wait **8** ms |
| Arm A | merged base only (no agent LoRA); **exactly 1824** clean rows |
| Arm B | **same** merged base + frozen adapter LoRA SHA `ef3389856fbf5e8657e4cb68eae8a7ff0132f6149d5271bc080a282742f1bc98`; **exactly 1824** clean rows |
| GPU | lease `[0,1]`; released **2026-07-17T16:46:58Z**; residual none; GPUs idle; short TMP cleaned |
| Merge | fail-closed concat → **exactly 114×16=1824** rows per arm before analyzer |
| Analyzer | exit code **0**; `overall_gate_passed=true` |
| Training | **forbidden** (none performed) |
| F5 / T8 / S4 | **forbidden** (none started) |
| Local evidence | `phase6/artifacts/s3r3_cuda_evidence/a4_paired_eval/` |

### Prospective acceptance（A4-3）— all gates met

- [x] Stream1 = frozen `…/stream1_final`; four `agent_sft_*.jsonl` SHA preflight pass
- [x] Short TMP_ROOT exclusive claim + IPC ≤107; all four shards use `/tmp` caches
- [x] Exact task set alignment to frozen manifest on both arms
- [x] Exact K=16 on every task / arm; 1824 rows per arm after merge
- [x] Dual-GPU shards used with exact `CUDA_VISIBLE_DEVICES` commands
- [x] Arm B = merged base + frozen adapter LoRA path + SHA preflight
- [x] Primary panel family-clustered 95% CI lower bound **> 0**
  (`0.004419191919191919` to `0.06378865979381443`; point `0.03409090909090909`)
- [x] Hard safety gate (observed detail; format/hard ≤0.05; increase ≤0.02)
  (SFT format/hard `0.003289473684210526`; final `0.003837719298245614`;
  delta `0.0005482456140350877`)
- [x] Canary panel reported observationally only
- [x] Compact evidence secret-free; lease released; GPUs idle; TMP_ROOT cleaned after release evidence

This gate is **prospective**. It does **not** re-accept T4-R2 under residual
gate v1. Report field `historical_t4r2_residual_gate_v1 = REJECT_frozen_unchanged`.

## Explicit non-goals

- No re-run of T4-R2 training
- No change to historical residual tables / REJECT
- No S4 / T8 / F5 / long B2 train (S4 only eligible after owner-approved opening)
- No undeclared third-party stats dependencies

## Exit

**S3-R3 accepted under Amendment A4** on imported CUDA evidence
`phase6/artifacts/s3r3_cuda_evidence/a4_paired_eval/` (run
`s3r3_a4_paired_eval_20260717_130916`, lineage `1ee4c60`).

- Historical T4-R2 residual gate-v1 **REJECT remains unchanged**.
- S4 is **eligible for owner-approved opening only**.
- **Do not** start S4 / T8 / F5 from this ticket without explicit owner approval
  and a new frozen packet.
