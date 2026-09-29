# RCA: Phase 6 S3-R T4-R rejection（独立调查）

> 日期：2026-07-16
> 性质：独立事后调查。不改判 T4-R 的 REJECT 结论，不修改任何冻结证据。
> 证据来源：`phase6/runs/s3_control/cuda-t4r-b1r/evidence/`（run_report.json、
> selection_audit.jsonl、history.jsonl、attempt_isolation.json）、
> `phase6/runs/s3_control/cuda-t4-b1/evidence/b1_metrics_compact.json`（历史对照）、
> `phase6/artifacts/learnability_v2/`（post-R3 池，route SHA `38163fad`）。
> 下游：`phase6/tickets/tickets-phase6-s3r2-t4r2-recovery-20260716.md`
> S3-R ledger：`handoff/handoff-phase6-s3r-acceptance-20260716.md`（commit `c8aa20d`）

## 一句话结论

T4-R 与 T4-B1 的失败机制不同：S3-R 的池修复完全达成了它的目标
（all-fail drop 从 B1 时代的主导地位降到 **0/120**），本次三项失败
是两个新的、此前被池问题掩盖的结构性缺陷——
**(1) 冻结采样面与冻结 overall-drop 门之间的数学冲突（all-pass 饱和地板）**，
**(2) R5 已定位但按 S3-R 范围规定未修复的 long-context short-completion
损失归一化缺陷（step 14 精确复现）**。训练本身健康。

## 三项失败的归因

### 失败 1：overall drop 14/120 = 11.67% ≥ 10% —— 结构性饱和地板

事实（全部可从 checked-in 证据复算）：

- 14 个 dropped group **全部为 all_pass**（K=8 全成功 → GRPO 零优势
  → 无梯度被丢）；all-fail、mixed、unknown 均为 0。
- post-R3 runtime core（858 任务）中 **96 个 (11.2%) probe p ≥ 7/8**，
  其中 15 个 p = 8/8；core 内含 **26 个 D6 pair-unit 提升进来的非 core
  个体**（25 easy_canary、1 diagnostic），它们以 p≈1.0 出现在 core
  采样面（如 `BD-C5-001_B`、`BD-C4-002_B`）。
- easy_canary 池 1915 个任务中 **1740 (91%) p = 1.0**；冻结 80/10/10
  在 curriculum 空缺回填后实际为每步 7 core + 1 easy，canary 占
  **12.5% 的选择份额**。
- 实际 120 个梯度组：**39 组 (32.5%) probe p ≥ 7/8，18 组 p = 1.0**。
- 用被选组 probe 通过率做静态二项估计（P[all-pass] = p^8），期望
  all-pass ≈ **28.6/120 = 23.8%**。实测 11.67% 已好于静态期望一倍，
  但 <10% 门在该采样分布下数学上几乎不可达。canary 一条通道
  单独就有 12.5% 的饱和 drop 上限风险。
- 逐步相关性：drop 最多的 step 5（3 个）恰选中 5 个 p≥7/8 组；
  step 6 / 15（各 2 个）各选中 4 个。

**合同级不一致（本 RCA 的核心发现之一）**：Amendment A1-2 明确
"验收上限只约束 all-fail drop；all-pass drop 单列报告，归 D8 滚动
重筛路径"，而冻结的 T4-R ticket 同时保留了 "overall drop < 10%"
（分子含 all-pass）与 "all-pass 单列报告、不计失败" 两条。本次 run
恰好落进这条缝：all-fail 门（<5%）以 0% 通过，all-pass "不计失败"
的检查项也通过，但 all-pass 计入 overall 分子导致 overall 门失败。
按冻结原则 REJECT 成立且不追溯；但该门的语义错位需要 Amendment
向前修正——**当前 overall 门把"策略在被选任务上变好"计为失败**。

历史对照：B1 的 12 个 drop 中 11 个同样是 s=7 任务的全对饱和
（A1-2 的依据）。即两代 run 的 drop 都由饱和主导；S3-R 消灭了
all-fail 病灶，但 all-pass 地板被冻结采样面（canary 份额 + D6 提升
个体可采样 + core 内不看难度的均匀抽样）原样保留了下来。

### 失败 2：late residual 0.010417 < 0.022054 —— 单点崩塌，非趋势恶化

- residual = strict_success − mean(selected probe pass_rate)。
  mean(1–5) = 0.042054，门为 mean(11–15) ≥ 0.022054。
- steps 11–14 的 residual 为 +0.0521 / +0.0781 / +0.0313 / +0.0625，
  **四步均值 0.0560，单独看可通过**。唯一负项是 step 15 的
  **−0.171875**（strict 0.5 vs probe 基线 0.672；全 run 最低
  reward 0.4854）。
- step 15 紧跟 step 14 的不稳定事件（见失败 3）：step 14 平均
  grad_norm 0.766（其余步约 0.20–0.29）、entropy 从 0.302 跳到
  0.729，step 15 entropy 仍偏高（0.372）。时序与失败 3 的病灶高度
  吻合；因果为强相关推断，非严格证明。

### 失败 3：单步 8 次 actual grad-guard skip > 4 —— R5 根因精确复现

- 8 次 skip 全部发生在 gather step 13（0 起，即 outer step 14），
  该步选中了 **`adv_identity_impersonation_027`**（core，p=0.75）——
  正是 R5 对 B1 step-7 尖峰 RCA 指认的对抗性身份冒充 family。
- 8 个被 skip 批次 **全部 seq_len=4096（打满 packing 窗口）+
  assistant_tokens 仅 139–241**，grad_norm 2.18–16.41 vs 滚动中位
  ~0.14–0.19（阈值 2.0）。这是 R5 指认的 "长上下文 + 短补全" 梯度
  集中病灶：ART 的 loss 以 `assistant_mask.sum()`（~150–240 token）
  为分母做 masked mean，而前向激活来自整个 4096-token 窗口。
- 结构性必然：batch_size=1、每组 K=8 → **一个整组尖峰必然产生
  最多 8 次同步 skip**，A1-5 的"单步 ≤ 4"门在此批次结构下对任何
  整组尖峰事件必失败（8 > 4 恒成立）。B1 也出现过同族 5 连 skip。
- 全 run skip 率 8/842 = 0.95%，通过 ≤2% 门；guard 本身按设计工作
  （威胁被拦截，权重未被污染——但 step 14 未被 skip 的批次平均
  grad_norm 仍翻倍，说明拦截不完全，见失败 2）。
- R5 当时的结论是"需要 long-context short-completion loss
  normalization 检查，若需改训练代码另开 ticket"。S3-R 按范围规定
  没有改训练代码，该技术债在 T4-R 到期。

## 健康信号（正面证据，重跑时应保持）

- 15/15 步完成、无 OOM、无 quality fuse。
- reward 全程有限且 ≥ 0.4854；format/hard 峰值 2.08%（门 5%）。
- KL 平稳（|KL| ≤ 0.0044）、prob_ratio_p99 ≤ 1.22。
- all-fail drop 0/120；selection audit 精确 120 行、105/15/0 合规；
  attempt 3 隔离已被独立审计证实。

## 修复方向（详见 S3-R2 tickets）

1. **P0 — 修 R5 根因**（ART patch，`patches/art/` 先例）：长上下文
   短补全批次的损失归一化 / packing 处理修正 + adv family 受控 A/B
   验证。直接解决失败 3，大概率消除失败 2 的 step-15 型崩塌。
2. **P0 — 采样面去饱和**（本 repo sampler/pool 层）：D6 提升的
   p≥7/8 个体保留 core 语义但退出梯度采样面；core 内难度感知加权；
   canary 语义改造。把期望 all-pass 压回 <10%。
3. **P1 — Amendment A2**（owner 批准后向前生效）：overall drop 门
   与 A1-2 对齐（验收只约束 all-fail，all-pass 设独立软上限）；
   skip 集中度门按"组"计而非按"批次"计，与 batch_size=1 × K=8
   的物理结构对齐。
4. **明确不做**：在未修 1 之前重跑 T4-R——几乎必然再次死在
   失败 2/3 同两个门上。

## DAPO / zero-variance refill 的重新评估

先前决策链：ADR
`adr-phase6-rl-effectiveness-and-async-serving-gates-20260707.md`
§5.5 H4 把 PipelineTrainer k=0 refill 放在 H0–H3 之后并要求 LoRA
mode 或 drain/barrier patch（禁止 stock k=0 + merged）；spec D16
进一步规定 "若筛池后 drop_rate 稳定 <10%，refill 边际价值小，允许
直接跳过 H4"；note 022 将其列为 research branch（当时 zero-variance
tax 已缩到 ~13%）；讨论记录（learnability 筛池决策）认为"筛池换米"
比"运行期 sampler 补救"更根本。

新事实：post-R3 实测 drop 11.67%，**D16 的跳过条件当前不成立**。
但构成分析表明地板由采样面结构（canary 份额 + D6 提升个体 +
core 内均匀抽样）造成，用本 repo 采样层修复（上文方向 2）即可
压回 <10%，成本远低于 refill。结论：**维持 H4/D16 的 gate 语义，
不现在做 DAPO**；在方向 1+2 落地后的 T4-R2 上重测 D16 条件，仍
≥10% 才启动 refill——且如启动，采用 strict loop 内的
"collect-until-K-trainable"补采变体（只改本 repo
`phase6/art/train_grpo.py` 的 gather 循环，不动 ART，不碰
PipelineTrainer/merged 语义雷区）。DAPO 论文的其余组件
（clip-higher、token-level loss、overlong shaping）属 ART patch
范畴，仍在 Tier 3 之外，不进入本恢复。
