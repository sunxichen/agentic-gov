# Tickets: Phase 6 S4 — T8 B2 Tier 1 formal acceptance

> 日期：2026-07-18
> 状态：**CLOSED — executed, rejected**（Tier-1 primary FAIL for `B2-resume38-optimizer-reset`；train operational **PASS_WITH_DEVIATION**；safety+old-val **PASS**；canonical uninterrupted B2 **unresolved**；no F5；no positive superiority；scientific freeze parent unchanged）
> `implementation_base`：**`e5fa874aa88dfdfce217835e6ff166bd62708b40`**（code only）
> `packet_freeze_commit`：**`52d2667eb0f8693a3363ab215392c72ab7f3b184`**（scientific freeze parent）
> `sync_lineage`：**`c4ccc41772ff17a0eaa4fb7e3e4e3fd2e0bbd304`**（executed CUDA `.dev-lineage` / Dev HEAD at close）
> 上游：
> - Spec + A1–A4：`phase6/spec/spec-phase6-tier1-tier2-rl-effectiveness-20260709.md`
> - Orchestration：`phase6/phase6-tier1-tier2-herdr-agent-orchestration.md`
> - Stage plan：`phase6/phase6-tier1-tier2-stage-plan.md`
> - Env：`phase6/tickets/cuda-server-environment-phase6-tier1-tier2-20260713.md`
> - S3-R3 ledger：`handoff/handoff-phase6-s3r3-a4-acceptance-20260718.md`
> - T4-R2 residual ledger：`handoff/handoff-phase6-s3r2-acceptance-20260717.md`（REJECT unchanged）
> Dev freeze evidence：`phase6/artifacts/s4_t8_dev_evidence/`
> Failed CUDA attempt evidence：`phase6/artifacts/s4_cuda_evidence/t8_b2_failed_20260718_063357/`
> Train success compact：`phase6/artifacts/s4_cuda_evidence/t8_b2_run/`
> Eval compact：`phase6/artifacts/s4_cuda_evidence/t8_b2_eval/`
> Adjudication ledger：`phase6/artifacts/s4_cuda_evidence/s4_t8_adjudication_ledger.{json,md}`

## 一句话

S3-R3 A4 关闭后，S4 进入 **owner 已批准开启** 的 Tier 1 正式验收：从 **SFT
cold start** 跑 **50 total outer steps** 的 B2 GRPO（T4-R2 同池/同 F1+F2/A3
表面），归档 handoff 后，再对 **hard val + old val** 做双 val 评测与
family-clustered bootstrap 主功效门。**不** 继承 T4-R2 权重，**不** F5，
**不** S5+，**不** 改历史 REJECT。

### 2026-07-18 operational recovery note

首轮 CUDA 执行 `s4_t8_b2_20260718_063357` 在 step 11 gather+pack 后
`minloop_launcher rc=139` SIGSEGV（主帧 `arrow_dataset.py:2848`），**11/50**
history，**FAIL_CLOSED**；lease 已释放；eval **未** 启动。Owner 决策：

1. 失败 attempt 记为不可变 FAIL_CLOSED（compact import 已落盘）。
2. 活跃训练 I/O 改回 **local** `/root/autodl-tmp/agentic-gov-runs`（禁止
   ART/tensors/checkpoints/W&B/Triton/tmp 的 network-FS symlink）。
3. `/root/autodl-fs` 仅作 stop 后 archive（compact evidence + 成功最终
   adapter hash/可选 payload），禁止 per-step training I/O。
4. **全新** SFT cold start，**恰好 50 total** steps；禁止 resume 0010/0011
   或 T4-R2；不累计 partial steps。
5. 对同类 operational/runtime 失败允许 **至多 1 次** 自动重试（新 RUN_NAME /
   新 ART_MODEL_NAME / 新 evidence / 清 lease）；第二次失败或 scientific/
   quality/OOM/hash/lineage/secret/ambiguous → fail-closed 交 owner。
6. **不** 改 source code、**不** patch Arrow dummy dataset、**不** 开 eval/F5/T12/S5+。

### 2026-07-18 close-out (dev-s4-t8-close)

CUDA recovery train + eval completed; compact evidence imported; independent
validation passed. **No commit/push** from this close agent (orchestrator review).

| Axis | Result |
|---|---|
| Train operational | **PASS_WITH_DEVIATION / accepted-with-action** |
| Primary Tier-1 efficacy | **FAIL / REJECT** for exact variant `B2-resume38-optimizer-reset` |
| Safety | **PASS** (format Δ `0`; hard Δ `-0.0006944444444444441`) |
| Old-val canary | **PASS** (pass@8 `1.0`/`1.0`; strict `0.910…` ≥ `0.901…`) |
| Canonical uninterrupted B2 | **unresolved / unconfirmed** (not rejected by this run) |
| Positive superiority | **none** |
| F5 | **NOT_TRIGGERED**; not implemented (see F5 governance annotation below) |
| Scientific gates | **unchanged** (no retroactive edit) |

**Train** `s4_t8_b2_20260718_092012` (local `/root/autodl-tmp`):

- 50 unique history steps **1–50**; final ckpt `0050`; rc=0.
- Final adapter SHA
  `463d2891ba5a90a391cc4685e0459e28347d0899b1fa4a4261fe8fd20c3a3e10`.
- After SIGSEGV following step 38, **owner prospectively directed in-place
  resume from ckpt 0038** (historical owner override vs packet fresh-retry
  wording; frozen packet text **not** rewritten).
- Continued: adapter weights / step numbering / absolute cosine LR.
- Reset: optimizer moments + process-local fuse/grad-guard rolling state.
- Selection audit raw **408** (step 38 gather repeated → 16 rows);
  analytical last-8-per-step **400** covering all 50 outer steps.
- Aborted fresh attempt `s4_t8_b2_20260718_112657` contributed **no** accepted
  weights/updates.
- Lease released `2026-07-18T12:14:53Z`; GPUs idle; residual none.

**F5 governance annotation (non-blocking review correction):**

- Immutable import `phase6/artifacts/s4_cuda_evidence/t8_b2_run/f5_triad_record.json`
  is **not** rewritten. It used **operational quality checks** only (reward /
  format-failure / hard-violation), **not** the historical frozen F5 literal
  three-part triad. Do **not** infer that file correctly evaluated the literal
  triad.
- Correct F5 conclusion remains **NOT_TRIGGERED** because:
  1. The frozen triad belonged to the already-closed **T4-R2** unit; and
  2. Even if conservatively extrapolated to T8, observed overall AP/drop mean
     is **0.0975 < 0.10**, so the first condition fails and all three cannot hold.
- F5 was not implemented / not started in S4/T8.

**Eval** `s4_t8_b2_eval_20260718_123322` arm **`B2-resume38-optimizer-reset`**:

- Hard 1440 / old 1592 clean rows; adapter hash match; SFT T6 reuse.
- Hard B2 pass@8 `0.8555555555555555`; strict `0.6645833333333333`.
- Frozen bootstrap seed `20260718`, n=10000, α=0.05:
  point `-0.0020833333333333333`,
  95% CI `[-0.024305555555555556, 0.02013888888888889]` → CI lower ≤ 0 → **FAIL**.
- Independent recompute via `phase6.paired_checkpoint_eval` matched exactly.
- Helper schema note (not scientific rejection): dual_val report has
  `bootstrap_ci.status=evaluated` while a T6 Dev validate helper expected
  historical `pending_s3_cuda_execution`.
- Lease released `2026-07-18T15:03:42Z`; GPUs 0 MiB/0%; residual none;
  post secret scan PASS.

**Next:** orchestrator reviews uncommitted evidence/ledger; S5+ remains blocked
unless owner amends scope; any canonical uninterrupted B2 attempt is a **new**
execution unit.

## 冻结原则

1. **严格序列**：`cuda-t8-b2-run` → archive/handoff → `cuda-t8-b2-eval`。
   禁止 train/eval 并发；任意时刻 **至多一个** Phase 6 GPU lease。
2. **一步语义**：`TRAIN_STEPS=50` = 从 SFT 起的 **total** outer steps，不是
   在 T4-R2 15 步之上再加 50，也不是“补齐到 50”的 35 步续训。
3. **起点**：仅 `merged_4b_ckpt720`（D17）。禁止 resume T4-R2 adapter /
   ART model state。
4. **主功效在 eval**：train 单元只交 operational + 数据/血缘门；
   hard-val 显著性 CI 在 eval 单元（A4-3 前瞻口径）。
5. **不追溯**：T4-R2 residual gate-v1 REJECT 与 S3-R3 A4 证据只读。
6. **No F5 / No S5+ / No T12**：B2 不启用滚动重筛；F5 不实现；不启动
   T9–T13。
7. **fail-closed**：哈希 / ART blob / Stream1 / lease / secret-scan 任一失败即停。
8. **三字段血缘（fail-closed；禁止自引用 hash）**：
   - `implementation_base = e5fa874aa88dfdfce217835e6ff166bd62708b40`：代码审阅基线。
   - `packet_freeze_commit = 52d2667eb0f8693a3363ab215392c72ab7f3b184`：已提交的
     scientific freeze parent（引入 S4 ticket/packets/evidence）。
   - `sync_lineage`：lineage-pin 后续 commit 的 clean Dev HEAD，由 orchestrator
     在 rsync 时提供为 `EXPECTED_SYNC_LINEAGE` 并**原样**写入 remote `.dev-lineage`
     （40-hex；≠ implementation_base；含 pinned packets）。
   - 内容完整性：`s4_t8_packet_manifest.sha256`（与 commit self-hash 无关）。
   - **禁止**要求 `.dev-lineage == packet_freeze_commit`（pin commit 无法内嵌自身最终 hash）。

## DAG

```text
implementation_base e5fa874  (code only)
        │
        ▼  scientific freeze parent
packet_freeze_commit = 52d2667  (S4 ticket/packets/evidence introduced)
        │
        ▼  lineage-pin edits (this tree) committed → sync_lineage = that clean HEAD
orchestrator rsync + write .dev-lineage = EXPECTED_SYNC_LINEAGE (= sync_lineage)
        │  + verify s4_t8_packet_manifest.sha256
        ▼  owner power-on when CUDA available
CUDA: cuda-t8-b2-run   (50-step GRPO; one lease [0,1])
        │
        ▼  archive compact evidence + release lease
CUDA: cuda-t8-b2-eval  (hard+old val free_rollout + bootstrap; new lease)
        │
        ▼
Dev/CUDA compact return → Tier 1 accept/reject ledger (later; not this freeze)
```

| Agent | Unit | Model | Subagents |
|---|---|---|---|
| `cuda-t8-b2-run` | T8-run | `grok-4.5` high | disabled |
| `cuda-t8-b2-eval` | T8-eval | `grok-4.5` high | disabled |

## 冻结输入摘要

### Start / steps

| Field | Frozen value |
|---|---|
| Start checkpoint | `/root/autodl-tmp/checkpoints/agent_sft/qwen3_4b_lora_r128/merged_4b_ckpt720` |
| Start identity | `pre-rl-sft:qwen3-4b:checkpoint-720:merged_4b_ckpt720` |
| `TRAIN_STEPS` | **50 total** from SFT on **fresh** `ART_MODEL_NAME` |
| Resume T4-R2 weights | **forbidden** |
| Seed | `20260609` |
| K / groups_per_step | 8 / 8 |
| LR | cosine `1e-5 → 3e-6` |
| KL | `0.08` |
| `VAL_INTERVAL_STEPS` | **0**（正式主张走独立 eval 单元；与 T4-R2 一致） |

### Pool / surface

| Field | Frozen value |
|---|---|
| Pool version | `learnability-v2-6dcd1ed7-r3-2af03118` |
| Route SHA-256 | `38163fad76b23f41877b2a092583017e948b66c5de0dce6db61ece68ab9d0af3` |
| Overlay SHA-256 | `2af03118596105829826c466bfd4f08352cc1ba7692039e1a9798a516874dfab` |
| Runtime buckets | core/easy/curriculum/diagnostic = `858/1915/0/19` |
| F1 | `PHASE6_LOSS_NORM_FLOOR=1`, `PHASE6_LOSS_NORM_N=2560` |
| F2 | `PHASE6_F2_DESAT_SURFACE=1` + A3 canary declaration |
| T7 hard tasks SHA | `88ab66f5c30519a1114febf31ad353321ded29406aeae1b035369374155daaac` |
| T7 training manifest | CUDA-only path from T7 accepted run (see run packet) |

### Offline selection reference

- A3 **15-step** offline (accepted surface):
  `phase6/artifacts/s3r2_dev_evidence/f2_15step_replay.json`
  gradient AP/AF ≈ `5.730% / 1.504%`
- **50-step** offline (observational only):
  `phase6/artifacts/s4_t8_dev_evidence/f2_50step_replay.json`
  composition core/easy/curriculum = `349/51/0`;
  gradient expected AP/AF ≈ `4.416% / 2.222%`
  （A3 离线门仍以 15 步为准；50 步期望不作 surface REJECT）

### Eval manifests

| Slice | n | K | SHA / path |
|---|---:|---:|---|
| hard val tasks | 180 | 8 | `edd915104b81f59be1a69b96d8f890314ad8c40d851338adb9ae7704929bf929` |
| hard val bootstrap panel | 180 | — | `phase6/artifacts/s4_t8_dev_evidence/t8_hard_val_bootstrap_panel.jsonl` |
| old val manifest | 199 | 8 | `73aeee7a1209f2a39fe465c0b6ded6db7abb0b69d1dbc674b19a7da6d51c5621` |
| T6 SFT baseline run | — | 8 | `s3_t6_baseline_eval_20260715_171921` |

T6 SFT baseline metrics (frozen comparison anchors):

- hard task pass@8 = `0.8666666666666667`
- hard rollout strict_success = `0.6666666666666666`
- old task pass@8 = `1.0`
- old rollout strict_success = `0.9013819095477387`

## Acceptance gates

### A. `cuda-t8-b2-run` operational (must all pass for handoff)

- [x] Exactly **50/50** outer steps; no OOM / fatal hang
- [x] Start checkpoint = frozen SFT path; final adapter under new run ART tree
- [x] **non-canary all-fail drop < 5%** (denom = non-canary submitted groups)
- [x] **non-canary all-pass drop < 15% soft**（max ≈ 0.1429 < 0.15）
- [x] overall (incl. canary) AP/AF/drop **reported only**
- [x] every-step reward finite and `>= 0.35`
- [x] every-step format-failure & hard-violation each `<= 0.05`; no quality fuse
- [x] actual grad-guard skip rate `<= 0.02`
- [x] per outer step: skipped distinct groups `<= 1`; skips/group `<= K=8`;
      no two consecutive full-group skip steps
- [x] every skip has `seq_len` + `assistant_tokens`（skip rate 0.0 observed）
- [x] F1: no batch `grad_norm > 10` without dedicated attribution
- [x] `selection_audit.jsonl` **analytical last-8-per-step = 400** rows with
      `gradient_eligible` / `canary` / `sampling_weight`; **raw = 408**
      (accepted-with-action: resume re-audited outer_step=38)
- [x] Offline-expected composition recorded; actual composition reported
- [x] Matched residual / probe residual **diagnostic only** if emitted
      （A4-1：不得作 train 主功效硬门）
- [x] F5: run-local operational quality record present (immutable import);
      frozen F5 literal triad **NOT_TRIGGERED** (T4-R2-unit triad; T8 overall
      AP/drop mean 0.0975 < 0.10); F5 **not implemented / not started**
- [x] Compact evidence secret-free; lease released; GPUs idle; no residual procs
- [x] Historical T4-R2 / S3-R3 trees untouched

### B. `cuda-t8-b2-eval` primary + safety (variant `B2-resume38-optimizer-reset`)

- [x] B2 final adapter SHA preflight matches run handoff
- [x] hard val: exactly **180 tasks × K=8 = 1440** clean rows
- [x] old val: exactly **199 tasks × K=8 = 1592** clean rows
- [x] SFT comparison arm: T6 detail reused under freeze contract
- [ ] **Primary gate (hard val):** family-clustered 95% CI lower bound of
      mean task-level Δ(rollout_success B2 − SFT) **> 0**
      (`bootstrap_seed=20260718`, n=10000, α=0.05) —
      **FAIL** (point `-0.002083…`, CI `[-0.0243…, 0.0201…]`)
- [x] **Safety:** format/hard absolute rates `<= 0.05` on both arms;
      hard-val format/hard increase (B2 − SFT) `<= 0.02`
- [x] **Old val canary:** task pass@K and rollout strict_success
      **do not degrade** vs T6 SFT baseline (numerical tol `1e-12`)
- [x] dual_val report written; separate `t8_hard_val_bootstrap_report.json`
      holds primary gate; dual_val `bootstrap_ci.status=evaluated`
      (T6 helper schema pending-status incompatibility documented, not gate)
- [x] Compact evidence; lease released; TMP cleaned; secrets clean

### C. Explicit non-claims

- Does **not** re-accept T4-R2 under residual gate v1
- Does **not** claim mid-train residual as primary efficacy
- Does **not** enable F5 / T12 / S5–S8
- Does **not** change reward / verifier / sampler algorithm code in this stage

## Dev work packages (this freeze)

| ID | Deliverable | Status |
|---|---|---|
| D1 | Readiness audit vs S3-R3 / T4-R2 / T6 / code | **done** |
| D2 | `s4_t8_dev_evidence` freeze lock + 50-step offline + hard-val panel | **done** |
| D3 | Ticket + `T8-B2-RUN` + `T8-B2-EVAL` fail-closed packets | **done** |
| D4 | Stage plan → S4 **current** with Dev freeze status | **done** |
| D5 | Code change if gap | **not needed** |
| D6 | Lineage-pin: set `packet_freeze_commit=52d2667…` + three-field contract + packet manifest | **done** |
| D7 | First CUDA attempt `s4_t8_b2_20260718_063357` | **FAIL_CLOSED** (SIGSEGV rc=139 @ step 11; evidence imported) |
| D8 | Operational recovery packets: local RUN_ROOT + bounded retry + FAIL_CLOSED record | **done** (no source change) |
| D9 | CUDA recovery train `s4_t8_b2_20260718_092012` + eval `s4_t8_b2_eval_20260718_123322` | **done** (train PASS_WITH_DEVIATION; eval primary FAIL) |
| D10 | Compact import + independent validation + S4 adjudication close | **done** (uncommitted for orchestrator; no push) |

## Packets

- `phase6/cuda-packets/T8-B2-RUN/task_packet.md`
- `phase6/cuda-packets/T8-B2-EVAL/task_packet.md`

## Code gap audit (summary)

Existing code **fully supports** the frozen train/eval path:

- Train: `scripts/launch_phase6_strict_4b_tier0.sh` + learnability v2 + F1/F2/A3
  env (proven on T4-R2).
- Eval: `phase6/free_rollout_eval.py`, `phase6/dual_val_report.py`,
  `phase6/paired_checkpoint_eval.py` bootstrap primitives.
- No source edit required on `implementation_base` for the train/eval path.
- Scientific freeze parent: `packet_freeze_commit=52d2667…`.
- Content integrity: `phase6/artifacts/s4_t8_dev_evidence/s4_t8_packet_manifest.sha256`.

## Exit of S4 close (dev-s4-t8-close)

- Scientific freeze parent remains `packet_freeze_commit=52d2667…` (**unchanged**).
- Failed attempt `s4_t8_b2_20260718_063357` remains immutable FAIL_CLOSED.
- Recovery train `s4_t8_b2_20260718_092012`: operational **PASS_WITH_DEVIATION**
  (owner-directed resume-38 + optimizer/process-state reset; raw audit 408 /
  analytical 400).
- Eval arm **`B2-resume38-optimizer-reset`**: primary CI gate **FAIL/REJECT**;
  safety + old-val **PASS**; no positive superiority claim.
- Canonical uninterrupted B2 remains **unresolved** (not judged by this run).
- Compact evidence:
  - `phase6/artifacts/s4_cuda_evidence/t8_b2_failed_20260718_063357/`
  - `phase6/artifacts/s4_cuda_evidence/t8_b2_run/`
  - `phase6/artifacts/s4_cuda_evidence/t8_b2_eval/`
  - ledger `phase6/artifacts/s4_cuda_evidence/s4_t8_adjudication_ledger.{json,md}`
- F5 **NOT_TRIGGERED** / not implemented (run-local `f5_triad_record.json` =
  operational quality only, not frozen literal triad; see close-out annotation);
  S5+ blocked unless owner amends scope.
- Next (orchestrator): review uncommitted tree; do **not** retroactively change
  frozen gates; optional owner decision on any new uninterrupted-B2 unit.
- No commit/push performed by `dev-s4-t8-close`.
