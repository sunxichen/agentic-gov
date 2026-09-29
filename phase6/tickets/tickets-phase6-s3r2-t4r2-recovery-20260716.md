# Tickets: Phase 6 S3-R2 — T4-R rejection recovery（saturation + grad-norm）

> 日期：2026-07-16
> 状态：executed, rejected（T4-R2 于 2026-07-17 完成 15/15；
> late residual 正值硬门失败；F5 未触发关闭）
> 来源 spec：`phase6/spec/spec-phase6-tier1-tier2-rl-effectiveness-20260709.md`
> （含 Amendment A1、A2）
> RCA 依据：`handoff/handoff-phase6-t4r-rejection-rca-20260716.md`
> 阶段定位：S3-R2，插在 S3-R（executed, rejected）与 S4 之间；
> 退出门 = T4-R2 accepted（按 A2 修订后的冻结口径）
> 环境契约：`phase6/tickets/cuda-server-environment-phase6-tier1-tier2-20260713.md`
> 原样适用；CUDA Python 环境按 S3-R 已验证的双环境（训练用
> `OpenPipe-ART-main/.venv`，推理 vLLM 用
> `OpenPipe-ART-main/vllm_runtime/.venv`，训练时后者 `bin` 进 `PATH`）

## 背景一句话

T4-R 三项失败经独立 RCA 归因为：(1) 冻结采样面（canary 12.5% 份额 +
D6 提升的 p≥7/8 个体可采样 + core 内均匀抽样）使 all-pass 饱和 drop
存在 ≥10% 的结构地板（静态期望 23.8%，实测 11.67%，全部 all-pass，
all-fail 为 0）；(2) R5 已定位、按 S3-R 范围未修的 long-context
short-completion 损失归一化缺陷在 step 14 精确复现
（`adv_identity_impersonation_027` 整组 8 批次 seq_len=4096、
assistant 139–241 tokens、grad_norm 2.2–16.4），直接打爆单步 skip≤4
门并大概率诱发 step 15 崩塌打爆 residual 门。本恢复先修训练侧根因
与采样面，再以 A2 修订口径重跑一次可比短程 T4-R2。

## DAG 与 Agent

```text
F1 (Dev, ART patch) ──→ F1-V (CUDA 小, A/B 验证) ─┐
F2 (Dev, sampler/pool)                            ├─→ T4-R2 (CUDA) ─→ S4 gate
F3 (Amendment A2, owner 批准)                     ─┘
F5 (可选, gated by T4-R2 结果)
```

- F1、F2、F3 可并行；F1-V 依赖 F1；T4-R2 依赖 F1-V + F2 + F3。
- CUDA Agent：`cuda-f1v-gradnorm-ab`、`cuda-t4r2-b1r2`。一单元一
  Agent、单 GPU lease 串行、每个 Agent 都是全新交互式会话，
  packet/handoff 模板与编排文档一致。
- F5（DAPO-lite refill）默认不执行，见其触发条件。

## 冻结原则

- T4-R 的 REJECT 及全部证据不动；T4-R2 是新执行单元，不是重跑。
- 池数据不动：继续使用 post-R3 冻结池
  `learnability-v2-6dcd1ed7-r3-2af03118`（route SHA `38163fad...`，
  overlay SHA `2af03118...`）。F2 只改"采样面/权重"，不改任何任务的
  bucket 归属、不新增/删除任务、不引用 T4-R 的 drop/reward 结果
  挑任务（采样面规则只允许引用 probe 元数据 p 值，这是 B1 之前
  冻结的 T2/T7/R3 证据）。
- A2 只向前生效；T4-R2 的验收口径在 packet 冻结后不得因结果修改。
- reward、verifier、KL、LR、熔断配置不动（Tier 0 原样）。

---

## F1. Long-context short-completion 损失归一化修复（ART patch）

**What to build:** 修复 R5/RCA 定位的病灶：packing 窗口打满
（seq_len = 4096）而 assistant_tokens 极少（~140–240）的批次在
ART `src/art/loss.py` 的 `masked_mean`（分母 = `assistant_mask.sum()`）
下产生数量级放大的梯度。交付一个 `patches/art/` 下的新 patch
（先例：`patches/art/phase6-tier0-grad-guard.patch`），应用到 CUDA
`OpenPipe-ART-main` checkout。

**修法二选一（实现者先做诊断再定，写入 patch 头部说明）：**

- 方案 A（归一化）：对 policy loss 的分母改为
  `max(assistant_mask.sum(), N_norm)`（Dr.GRPO 式常数归一化，
  `N_norm` 取本 run 批次 assistant token 数的稳健统计，如 P50），
  仅 phase6 env flag 开启（`PHASE6_LOSS_NORM_FLOOR=1`），默认关闭，
  不影响 ART 其他用户语义。
- 方案 B（packing/隔离）：短补全序列不再被单独打成
  batch_size=1 的满窗批次（packing 策略调整或对该类批次按
  assistant/seq 比例降权）。

**Blocked by:** None — can start immediately.

- [x] 先做离线诊断：从 T4-R run dir（只读）重放 step 14 的 8 个被
      skip 批次，量化 per-token 梯度贡献与分母的关系，证明修法
      针对病灶而非泛化调参
- [x] patch 有开关（env flag），默认关闭；开启/关闭行为均有
      针对性单测或最小可复现脚本
- [x] patch 不改变 grad guard 语义；guard 保持开启作为兜底
- [x] Dev 侧 Ruff / mypy / pytest 全绿（对我们 repo 的适配部分）；
      patch 应用于 CUDA checkout 后 `git apply --check` 干净

## F1-V. adv family 受控 A/B 验证（CUDA 小单元）

**What to build:** 用同 checkpoint `merged_4b_ckpt720`、同采样契约，
对 `adv_identity_impersonation` family（至少含 `_027`）与 2–3 个
正常 family 对照任务，各跑 K=8 rollout + 单次梯度计算，patch 关 /
patch 开各一遍，记录每批次 pre-clip grad_norm、seq_len、
assistant_tokens。

**Blocked by:** F1。Agent：`cuda-f1v-gradnorm-ab`。

验收（全部满足才 accepted）：

- [x] patch 关：复现尖峰（adv family 批次 grad_norm 显著高于
      rolling median，量级与 T4-R step 14 证据一致）
- [x] patch 开：adv family 批次 grad_norm 回落到与对照 family 同
      数量级（< guard 阈值 2.0），且对照 family 的 grad_norm 变化
      在噪声范围内（不伤害正常批次）
- [x] 单 GPU lease、run dir 证据齐全、lease 释放、GPU 空闲
- [x] 结论与数据表写入 run report，供 T4-R2 packet 引用

**执行记录（2026-07-17，accepted）：**

- CUDA run：
  `/root/autodl-tmp/agentic-gov-runs/s3r2_f1v_gradnorm_ab_20260717_030920`
- ART 基线：`e7606bf92e109981d9793c6e592d2c261253f11e`；
  patch 后 `loss.py` hash
  `935b2787be23af6e213a459b3ae509a0157bf9ca`
- 受控重放：冻结 T4-R step-14 同一组 K=8×4 trajectories；
  32-row `pack_map` 与 32-row trainer metrics fail-closed join
- OFF：目标 task max grad_norm `18.4`，8/8 批次 `>=2.0`
- `N_norm=4096`：目标通过但三组 control median ratio
  `0.423/0.324/0.397`，按 control-noise gate 记为 rejected attempt
- 最终 `N_norm=2560`：目标 max `1.59 < 2.0`；三组 control median
  ratio `0.681/0.526/0.630`，且 control max 均 `<2.0`；
  entropy ratio 与 KL stock-denominator 稳定
- 冻结 control-noise 解释：每组 control 的 ON/OFF median ratio
  必须在 `[0.5, 2.0]`，禁止仅凭两侧 max `<2.0` 的 low-band
  shortcut 判定为噪声
- compact evidence：
  `phase6/artifacts/s3r2_cuda_evidence/f1v/`（raw stderr 中 W&B
  credential-status / account-identity 行已显式脱敏；原始 remote SHA
  保留在 `source_remote_hashes.sha256`）

## F2. 梯度采样面去饱和（本 repo sampler/pool 层）

**What to build:** 在不改池数据、不改 bucket 归属的前提下，改
`phase6/art/learnability_pool_v2.py` 的运行时采样面构造与
`select_step_scenarios` 的选择权重：

1. **D6 提升个体退出梯度采样面**：individual_bucket ≠ core 且
   probe p ≥ 7/8 的 D6 提升成员（描述性总数 26；规则命中 /
   排除数见下方 **Erratum 2026-07-17**）保留在 core 单元语义与
   route/report 中（pair 原子性与审计不变），但标记
   `gradient_eligible = false`，不再被 step 采样选中。
2. **core 内难度感知加权**：以 probe 元数据 p 为输入，按
   `w ∝ p·(1−p) + w_floor`（p 取 effective probe 证据，R3 覆盖后
   为 k=16 口径）加权抽样，替代均匀抽样；`w_floor` 保证任何
   gradient-eligible 任务不被饿死（建议 `w_floor = 0.1 · max(w)`，
   由实现者在单测里冻结）。
3. **canary 语义改造（A2-3 + Amendment A3）**：easy canary 保留每步
   1 个 selection（回归监控职责不变），group 打 `canary = true`；
   **不进梯度**；drop 极性单独报告；**不计入** F2 离线 / T4-R2
   drop 门分子与分母（overall 仅观测）。packet 必须显式声明。

**Blocked by:** None — can start immediately（与 F1 并行）。

- [x] D6 提升：描述性 total=26；规则命中 p≥7/8 排除 **25** 个；
      唯一例外 `BD-N2-007_A` 见 Erratum；route/report/审计仍完整；
      名单由 individual_bucket + p 派生，不硬编码 task_id
- [x] 加权抽样确定性可复现（种子固定）；单测验证权重公式、
      w_floor 生效、pair 单元原子性不被破坏
- [x] 用冻结池离线重放 15 步选择：按 **A3** 在
      gradient-eligible non-canary 组上期望 all-pass < 8%、
      all-fail < 2%；overall AP/AF 照常报告为观测项
- [x] selection audit 新增 `gradient_eligible` / `canary` /
      `sampling_weight` 字段；构成表可由脚本从冻结输入复算
- [x] 文档显式声明：规则只引用 T2/T7/R3 冻结 probe 证据，未引用
      任何 T4-R 运行结果
- [x] Ruff / format / mypy / pytest 全绿

## F3. Amendment A2 定稿与合入 — **done（2026-07-16）**

**What to do:** owner 审阅本文末的 A2 草案，批准或修改后把定稿
文本追加进 spec（与 A1 同格式），并在本 ticket 状态行记录批准
日期。**A2 未批准前 T4-R2 不得发 packet。**

**Blocked by:** owner。

- [x] A2 定稿并入 spec（owner 2026-07-16 批准，原文无修改）
- [x] 本 ticket 状态从 draft-for-owner-review 改为 ready-for-agent

## Erratum 2026-07-17（owner 批准；独立核验）

> 独立会话仅用冻结 route/overlay 复算。Route SHA
> `38163fad76b23f41877b2a092583017e948b66c5de0dce6db61ece68ab9d0af3`，
> R3 overlay SHA
> `2af03118596105829826c466bfd4f08352cc1ba7692039e1a9798a516874dfab`，
> pool_version `learnability-v2-6dcd1ed7-r3-2af03118`。
> **不修改 spec 科学阈值以外的历史 T4-R 证据；本 erratum 只校正 F2
> 描述性计数与 A3 门径澄清。**

### E1 — D6 提升计数（26 vs 25）

| 量 | 值 | 定义 |
|---|---|---|
| D6-promoted **total**（描述性） | **26** | `v2_bucket==core` 且 `individual_bucket≠core` |
| 其中 easy_canary / diagnostic_queue | 25 / 1 | individual_bucket 分解 |
| 规则命中 p≥7/8 → **排除** | **25** | `individual≠core` 且 effective `p≥7/8` |
| 规则未命中（仍 gradient-eligible） | **1** | 见下 |

**唯一例外（计入 26 但不计入 25 排除）：**

- `task_id`：`BD-N2-007_A`
- `individual_bucket`：`diagnostic_queue`（pair-unit 提升进 core）
- effective probe：`k=8`，`success_count=0`，`p=0.0`（非 p≥7/8）
- pair：`pair_BD-N2-007`

实现与单测必须：描述性 total=26 锁定；排除名单长度=25；
例外 task_id 与证据字段可复算；**禁止**把 26 硬编码为排除数。

### E2 — F2 离线 all-pass/all-fail 门径 → Amendment A3

Owner 批准：F2 离线重放的 **all-pass < 8%** 与 **all-fail < 2%**
在 **gradient-eligible non-canary** 组上计算；**overall** 含 canary
仅作观测。独立复算冻结 15 步 replay（seed 20260609，K=8）：

| 口径 | all-pass | all-fail |
|---|---|---|
| overall（含 canary，观测） | 15.873% | 1.316% |
| gradient-only non-canary（门） | 5.730% | 1.504% |

Canary 仍每步选 1 组、审计、分极性报告；不进梯度；不进 drop 门
分子/分母。T4-R2 packet 必须显式声明上述口径。

## T4-R2. B1-R2 短程训练（15 步，A2 + A3 口径）

**What to build:** 与 T4-R 同 checkpoint `merged_4b_ckpt720`、K=8、
15 outer 步、Tier 0 配置原样、同 post-R3 冻结池；差异：
(a) CUDA ART checkout 应用 F1 patch 并开启 flag；(b) 启用 F2
采样面与权重；(c) packet 显式声明 **A3 canary 不进梯度 / drop 门
排除 canary**。packet 逐步落盘 selected task_id、probe p、
`gradient_eligible`、`canary`、sampling_weight。

**Blocked by:** F1-V + F2 + F3 + A3。Agent：`cuda-t4r2-b1r2`。

冻结验收（按 A2 + A3；全部满足才 accepted）：

- [x] 15/15 outer 步完成，无 OOM / 致命挂起
- [x] **all-fail drop < 5%**（A3：分母 = 过滤前 **非 canary**
      提交组数；canary 单独报告）
- [x] **all-pass drop < 15% 软上限**（A3：同样仅非 canary）：
      超过则 accepted-with-action，必须开 D8 滚动重筛 ticket；
      不作为 REJECT 依据（A2-1）
- [x] 不再设含 all-pass 的 overall drop 硬门（A2-1）；**overall
      （含 canary）数值照常报告，仅观测**（A3）
- [ ] `mean residual(11–15) > 0`（实测 `-0.108705`，**FAIL**）
- [x] `mean residual(11–15) ≥ mean residual(1–5) − 0.02`
      （late `-0.108705`，early `-0.110268`）；另增
      **单步崩塌熔断报告项**：任何一步 residual < −0.15 时必须在
      report 中给出该步 selection 构成与 grad 事件的专节分析
      （报告义务，不是新增验收门）
- [x] 每步 reward 有限且 ≥ 0.35；format/hard 每步 ≤ 5%；无质量熔断
- [x] grad-guard（A2-2 口径）：actual skip 事件率 ≤ 2%；
      **单步内出现 skip 的 distinct group 数 ≤ 1，且单组内 skip ≤ K=8**；
      连续两个 outer step 都出现整组 skip 则该 run operational-fail；
      每个 skip 事件含 seq_len / assistant_tokens
- [x] F1 patch 生效证据：run 内不出现 grad_norm > 10 的批次
      （T4-R 曾出现 16.4）；若出现，report 必须含专节归因
- [x] selection audit 精确 120 行、含新增字段、构成与 F2 离线重放
      一致；pool 版本与 route SHA 记入 lineage
- [x] run dir 证据齐全（task_packet / config.env / startup / final /
      run_report / handoff / history / attempt isolation / lineage）；
      compact 证据 checksum 回传；lease 释放、GPU 空闲

**执行记录（2026-07-17，executed/rejected）：**

- CUDA run：
  `/root/autodl-fs/agentic-gov-runs/s3r2_t4r2_b1r2_20260717_143808`
- compact evidence：`phase6/artifacts/s3r2_cuda_evidence/t4r2/`
- non-canary AF/AP：`0/105 = 0%` / `2/105 = 1.9048%`
- overall（观测）drop/AP/AF：`14.1667% / 10% / 0%`
- early/late residual：`-0.110268 / -0.108705`；late 正值门失败
- residual `<-0.15`：history steps `4/9/14`，对应 audit
  outer steps `3/8/13`
- reward 最低 `0.463542`；format/hard 最大各 `2.0833%`
- grad guard `0/823`；raw batch grad_norm 最大 `0.658`
- selection audit 120 行，core 105 + canary 15
- lease released；无残留进程；两卡空闲

## F5.（可选，gated）DAPO-lite zero-variance 补采

**触发条件（三者同时成立才开工，否则本 ticket 直接关闭）：**
T4-R2 完成后实测 overall drop 仍 ≥ 10%，且 all-pass drop ≥ 8%，
且 F2 复盘确认采样面已无可继续压缩的饱和来源。

**执行记录（2026-07-17，未触发关闭）：**

- overall drop `14.1667% >= 10%`：成立
- overall all-pass `10% >= 8%`：成立
- “F2 采样面已无可继续压缩的饱和来源”：未建立。non-canary
  gradient AP 已为 `1.9048%`；remaining overall AP 主要来自 A3
  固定的 monitoring-only canary，压缩该通道会改变 A3，而不是继续
  压缩 F2 gradient surface。
- 三项未同时成立；F5 未实现、未启动 CUDA。

**What to build（若触发）：** 在本 repo
`phase6/art/train_grpo.py` 的 strict gather 循环内实现
"collect-until-K-trainable"：过滤后不足 8 个 trainable group 时，
按 F2 权重补采替换任务并补 gather，直到凑满 8 组或达到
`1.5×` gather 预算上限。**不改 ART、不用 PipelineTrainer、不碰
merged in-flight 语义**（ADR H4 §5.5 的禁止项与前置条件仍然有效；
本变体因不涉及 off-policy 语义而不受 H4 的 LoRA/barrier 前置约束，
但需在 ADR H4 下追加一段 variant 记录）。

- [ ] 补采只影响 gather 组数会计（submitted 相应增加），drop 口径
      与 selection audit 扩展兼容
- [ ] wall/step 预算上限有硬保护；补采行为逐步落盘可审计
- [ ] 与 strict 语义等价性说明（同 step 内同 policy 版本）

---

## S3-R2 退出门

- [x] F1 / F1-V / F2 / F3 各自验收通过
- [ ] T4-R2 accepted（A2 冻结口径全勾；all-pass 软上限超限时
      accepted-with-action 也算通过，但 D8 ticket 必须同时建立）
- [x] S3-R2 验收 ledger 落盘：
      `handoff/handoff-phase6-s3r2-acceptance-20260717.md`
- [x] S4 进入条件明确：S3-R2 rejected，S4/T8 继续 blocked
- [x] F5 状态明确：未触发关闭

---

## Amendment A2（已批准；正文以 spec 为准，此处为提案存档）

> 依据：`handoff/handoff-phase6-t4r-rejection-rca-20260716.md`。
> owner 于 2026-07-16 批准，定稿已并入
> `phase6/spec/spec-phase6-tier1-tier2-rl-effectiveness-20260709.md`。
> 本 Amendment 只修正验收口径，向前生效；T4-R 按旧口径 rejected 的
> 结论保持不变，不得追溯改判。

- **A2-1（drop 门与 A1-2 对齐）**：取消把 all-pass 计入分子的
  overall drop 硬门。验收硬门只保留 `all-fail drop < 5%`
  （分母 = 过滤前提交组数）。all-pass drop 设 **15% 软上限**：
  超过时 run 仍可 accepted，但必须同步建立 D8 滚动重筛执行
  ticket（accepted-with-action）。overall drop 继续按修正分母
  报告，仅作观测。理由：A1-2 已确立 "验收上限只约束 all-fail"，
  T4-R ticket 中残留的 overall<10% 硬门与其自相矛盾，且在
  含 canary 通道的冻结采样设计下存在 ≥10% 的结构地板；all-pass
  drop 的正确处理路径是 D8 重筛与采样面控制，不是判死训练 run。
- **A2-2（skip 集中度按组计）**：A1-5 的 "单个 outer step 内
  skip ≤ 4" 改为 "单个 outer step 内出现 actual skip 的
  **distinct group 数 ≤ 1**，且单组内 skip ≤ K；连续两个 outer
  step 出现整组 skip 视为 operational failure"。全 run skip
  事件率 ≤ 2% 与元数据要求不变。理由：batch_size=1、K=8 下一个
  整组尖峰必然产生最多 8 次批次级 skip，按批次计数的 ≤4 门对
  任何整组事件恒失败，度量的是批次结构而非训练健康度；按组计
  才与 guard 的设计意图（隔离孤立尖峰事件、保护其余更新）一致。
- **A2-3（canary 遥测标记）**：easy canary 的 selection 与 group
  必须带 `canary = true` 标签进入 selection audit 与 dynamic
  filter 遥测，使 canary 与 core 的 drop 极性可分开报告。canary
  是否计入梯度由 run packet 显式声明，不允许隐式行为。

## Amendment A3（已批准；正文以 spec 为准，此处为提案存档）

> owner 于 2026-07-17 批准；定稿并入
> `phase6/spec/spec-phase6-tier1-tier2-rl-effectiveness-20260709.md`。
> 与 Erratum 2026-07-17 配套；只向前生效。

- **A3-1**：F2 离线 expected all-pass < 8% / all-fail < 2% 在
  gradient-eligible non-canary 组上计算；overall 仅观测。
- **A3-2**：canary 选+审、不进梯度、不计 drop 门分子/分母；极性单列。
- **A3-3**：T4-R2 packet 必须显式声明 A3。
- **A3-4**：D6 total=26 描述；规则排除 25；例外 `BD-N2-007_A`。
