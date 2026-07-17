# Tickets: Phase 6 S3-R3 — Amendment A4 paired-eval recovery

> 日期：2026-07-17
> 状态：Dev complete / CUDA paired eval **pending**（CUDA server powered off）
> 来源 spec：`phase6/spec/spec-phase6-tier1-tier2-rl-effectiveness-20260709.md`
> （含 Amendment A1–A4）
> 上游 ledger：`handoff/handoff-phase6-s3r2-acceptance-20260717.md`
> 阶段定位：S3-R3，插在 S3-R2（executed, rejected）与 S4 之间；
> **不** 改写历史 T4-R2 REJECT；**不** 启动 S4/T8/F5
> 环境契约：`phase6/tickets/cuda-server-environment-phase6-tier1-tier2-20260713.md`

## 背景一句话

T4-R2 在冻结 gate v1 下因绝对 `late residual > 0` 失败（实测
`-0.108705`），但 F1/F2/A3 的 operational 目标均达成。独立科学判断：
选择条件化 probe residual **不能** 再作为主功效门；需要 **prospective**
成对 checkpoint 评估（SFT start vs T4-R2 final）给出可辩护的功效证据。
历史 T4-R2 保持 REJECT / operational PASS / efficacy INCONCLUSIVE。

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
CUDA: cuda-s3r3-a4-paired-eval  (eval only; needs server powered on)
        │
        ▼
Dev: consume compact evidence → paired report → S3-R3 exit decision
        │
        └──► S4 remains blocked unless owner explicitly opens a new stage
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

**Status:** implemented + unit tested on Dev.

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

**Status:** this ticket + packet.

## CUDA execution unit（eval only）

See packet for full contract. Summary:

| Item | Frozen value |
|---|---|
| Agent | `cuda-s3r3-a4-paired-eval` |
| K | **16** |
| Tasks | 99 core + 15 canary; dual-GPU shards **57+57** by sorted `task_id` |
| Stack | R3 free_rollout: merged SFT agent model+tokenizer; Qwen3-4B sim base; sim LoRA/tokenizer `checkpoint-2070`; sim max tokens 512; agent/sim GPU mem **0.45/0.30**; episode concurrency **8**; batch wait **8** ms |
| Arm A | merged base only (no agent LoRA) |
| Arm B | **same** merged base + `--agent-lora-path` → T4-R2 step-0015 adapter SHA `ef338985…1bc98` (no unspecified serve/merge path) |
| GPU | lease `[0,1]`; `CUDA_VISIBLE_DEVICES=0` / `=1` concurrent shards; **Arm A fully done before Arm B** |
| Merge | fail-closed concat → **exactly 114×16=1824** rows per arm before analyzer |
| Training | **forbidden** |
| F5 / T8 / S4 | **forbidden** |
| Return | compact evidence + checksums + lease release + secret scan clean |

### Prospective acceptance（A4-3）

- [ ] Exact task set alignment to frozen manifest on both arms
- [ ] Exact K=16 on every task / arm; 1824 rows per arm after merge
- [ ] Dual-GPU shards used with exact `CUDA_VISIBLE_DEVICES` commands
- [ ] Arm B = merged base + frozen adapter LoRA path + SHA preflight
- [ ] Primary panel family-clustered 95% CI lower bound **> 0**
- [ ] Hard safety gate (observed detail; format/hard ≤0.05; increase ≤0.02)
- [ ] Canary panel reported observationally only
- [ ] Compact evidence secret-free; lease released; GPUs idle

This gate is **prospective**. It does not re-accept T4-R2 under residual
gate v1.

## Explicit non-goals

- No re-run of T4-R2 training
- No change to historical residual tables / REJECT
- No S4 / T8 / F5 / long B2 train
- No undeclared third-party stats dependencies

## Exit

S3-R3 **accepted** only if CUDA paired-eval packet gates all pass and Dev
validators remain green after evidence import. Otherwise S3-R3 rejected with
evidence retained; S4 stays blocked pending a new owner-approved stage.
