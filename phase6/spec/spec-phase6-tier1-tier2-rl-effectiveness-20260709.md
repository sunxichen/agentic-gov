# Spec: Phase 6 Tier 1 learnability 筛池与 hard 实例合成 + Tier 2 Escalate curriculum

> 日期：2026-07-09
> 状态：ready-for-agent（已与 owner 确认 seam 与 ticket 拆分）
> 上游 ADR：`research-proposal/adr-phase6-rl-effectiveness-and-async-serving-gates-20260707.md`（D6、§5.3 H2、§5.4 H3）
> 上游 handoff：`handoff/handoff-phase6-rl-effectiveness-recovery-tier0-tier1-tier2-20260707.md`（§4 Tier 1、§5 Tier 2）
> 原理依据：`docs/experiment-notes/007-sft-coldstart-vs-grpo-readiness-passk-analysis.md`（pass@k 可学性框架、两个死区）
> 现状证据：`docs/experiment-notes/025-phase6-strict-4b-async-k1-and-merged-serving-semantics-20260707.md`
> 执行 ticket：`phase6/tickets/tickets-phase6-tier1-tier2-20260709.md`（T1–T13）

---

## Problem Statement

Phase 6 strict 4B GRPO 训不出净收益，owner 面对的问题是：

1. **没东西可学**：训练池被 easy 实例主导（rent/Finish 占 train 池约 41%），SFT policy 在大量任务上 pass@8=8，组内 reward 零方差，22–44% 的 rollout group 被 zero-variance 丢弃，等效梯度预算大幅缩水；train reward 只有 0.45–0.91 的震荡，无趋势。
2. **学不动**：loan/Escalate 等 saturated-but-weak 桶 pass@8=0，GRPO 组内全败无方差，行为概率接近 0 时 RL 无正例可放大。
3. **测不出**：现有 val 上 SFT baseline 已 0.844，接近饱和，即便 RL 有效也无法给出统计显著的提升主张；strict run 实际表现为 val strict_success 单调下降（0.844 → 0.804）。

Tier 0 稳定性止血（50-step run 在跑）只解决"格式崩坏"，不解决上面三条。继续在旧池上堆训练步不会产生 RL 增益。

## Solution

在数据层重建 RL 学习信号，算法与 reward 不动：

1. **Learnability 筛池**：用当前 best checkpoint 对整个 RL 训练池跑 pass@8 probe，按 `0 < pass@8 < 8` 划分 easy / learnable / too_hard 三桶，产出 per-task sidecar；训练池重建为 80% learnable + 10% easy 回归 canary + 10% curriculum bridge。
2. **实例级加难**：不引入新 task_type，用 Task Factory 在现有 4 个 task_type 内合成 hard-but-learnable 新实例（boundary、低清晰度 persona、late reveal、recoverable error chain、flow variant），零框架改动；同生成器另建一个 family 独立的 hard val 切片，让"RL 优于 SFT"的主张可测。
3. **Escalate 三岔专项**：按 probe 分诊——pass@8>0 直接入池；pass@8=0 且 pass@32>0 走 curriculum 桥接 + 桶级 K boost；L1 最易变体 pass@32 仍为 0 才触发 500–1000 条 SFT booster 轻量 patch。
4. **滚动重筛**：训练循环本身每 step 对 selected task 采 K 条，把组内 success_count 滚动记录为免费的持续 pass@8 估计，每 15–20 步更新 bucket 成员资格，防止池子随训练成功重新饱和。

新数据默认**直接进 RL**（RL 只消费 task 定义，不需要 teacher 轨迹）；只有 pass@32=0 的桶才走 SFT booster；不做全量重新 SFT。

## User Stories

1. As an RL 训练工程师, I want 用当前 checkpoint 对整个 RL 训练池跑 pass@8 probe 并输出 per-task learnability sidecar, so that 我能在烧训练卡之前知道哪些任务有组内方差可学。
2. As an RL 训练工程师, I want probe 的采样参数（temperature / top_p / max_turns）与 RL rollout 完全对齐, so that pass@8 估计能直接迁移到训练期而不失真。
3. As an RL 训练工程师, I want 对 pass@8=0 的 Escalate 任务自动加测 K=32, so that 我能区分"K 不够采不出正例"与"行为本身缺失"两种死因。
4. As an RL 训练工程师, I want probe 的 pass 判据（strict_success 或 fallback 阈值）显式记录在 sidecar 里, so that 不同批次 probe 的分桶结果可以互相比较。
5. As an RL 训练工程师, I want 训练池按 80% learnable / 10% easy canary / 10% curriculum bridge 配比装载, so that 每个 GRPO step 的大多数 group 有非零组内方差。
6. As an RL 训练工程师, I want contrast pair 采样单元在筛池与配比时保持原子性, so that 决策边界的 A/B 对比信号不会被拆半污染。
7. As an RL 训练工程师, I want sampler 把 Escalate 桶从 excluded 移回正式配额、canary 升级为常规桶, so that 弱桶获得稳定训练机会而不是只靠周期性探针。
8. As an RL 训练工程师, I want sampler 输出 learnability 桶级选取指标, so that 每个 step 的实际配比可观测、可复盘。
9. As a 数据合成工程师, I want 用 Task Factory 在现有 4 个 task_type 内生成 boundary / 低清晰度 persona / late reveal / recoverable error chain / flow variant 的 hard 实例, so that 训练池的可学区域扩大而无需重走 Phase 0–5 冻结链。
10. As a 数据合成工程师, I want 每条新实例必须通过 golden_chain 执行与 policy_id/policy_version 校验, so that reward 对齐不被坏实例污染。
11. As a 数据合成工程师, I want 新实例分配独立 family_id 且与 val / eval_holdout 的 family 不相交, so that 效果主张不被模板泄漏虚高。
12. As a 数据合成工程师, I want 新实例入池前先过 pass@8 probe 门, so that too-hard 实例进 curriculum 队列而不是稀释训练池。
13. As a 研究者, I want 一个与训练池同生成器但 family 独立的 hard val 切片（150–200 条）, so that "RL 相对 SFT baseline 有统计显著提升"的主张在非饱和集合上可测。
14. As a 研究者, I want 旧 val 保留为回归 canary（只许不降，不再作主效果指标）, so that 新池训练不会悄悄回退已有能力。
15. As an RL 训练工程师, I want Escalate curriculum L1/L2/L3 阶梯实例（升级条件从显性到隐性、persona 从配合到对抗）, so that pass@8 先脱离 0、GRPO 有了梯度之后再逐步加难。
16. As an RL 训练工程师, I want 仅对满足"pass@8=0 且 pass@32>0"的 Escalate 桶临时提高 K（K=16 起步、每 step 限量）, so that 方差可以被采出且 rollout 成本受控、全局 K 不动。
17. As an RL 训练工程师, I want 在 L1 最易变体 pass@32 仍为 0 时触发 SFT booster（500–1000 条 verified 轨迹的轻量 patch + 原数据 replay）, so that 缺失行为先被点火、再交回 RL 放大。
18. As an RL 训练工程师, I want 训练循环滚动记录 per-task 组内 success_count 并每 15–20 步更新 learnability bucket, so that 池子不随训练成功而重新饱和、筛池从一次性动作变成训练循环的一部分。
19. As an RL 训练工程师, I want 池版本与 probe checkpoint/date 写入训练日志与 run 报告, so that 任何 run 的数据前提可复现、可追溯。
20. As an RL 训练工程师, I want Tier 0 的稳定性控制（熔断 / grad guard / LR / KL 配置）原样带入所有 Tier 1/2 run, so that 数据改动的效果不被优化不稳定混淆。
21. As an 实验评审者, I want 每个 run 按统一口径报告 wall/step、reward 趋势、zero-variance drop_rate、桶级 drop_rate、learnability 配比、pass@8 分布（筛池前后）与格式/违规指标, so that Tier 1/2 的验收裁决有据可查。
22. As an 实验评审者, I want 数据变更报告 task_type × expected_terminal_action × learnability_bucket 的数量表与 family split 确认, so that 池重建的构成透明。

## Implementation Decisions

**范围决策**

- D1 **旧 task_type + 新实例，不引入新 task_type / 新 domain**。mandatory_disclosures、compare_spec、NLI hypothesis（hybrid 判定链）、golden_chain、tool_handlers 都是 task_type 级冻结；frozen simulator 的上线门槛只在现有 4 个 task_type 的 persona/reveal 分布上验证过。新 task_type 等于重走 Phase 0–5，不是 Tier 1 的成本档位。Phase 2.5 中只吸收 Stage 5 hard-case mining 的方法论（diagnosis-driven 定向扩样），N2 红蓝对抗与新 domain 不做。
- D2 **新数据默认直接进 RL，不重新 SFT**。分诊规则：`0 < pass@8 < 8` 直接入池；`pass@8=0 且 pass@16/32>0` 入池 + 桶级 K boost；`pass@32=0` 走 SFT booster。依据是 GRPO 梯度来自组内方差：对已可学任务先 SFT 会把 pass@1 顶高、主动压缩方差；RL 只消费 task 定义，合成 RL 任务不需要 teacher 轨迹与 verifier 漏斗，成本远低于 SFT 数据。

**Probe 契约**

- D3 probe 产出 per-task sidecar（JSONL），不改动原 split manifest。每行字段：task_id、task_type、expected_terminal_action、k、success_count、pass_rate、learnability_bucket（easy | learnable | too_hard）、pass_criterion、probe_checkpoint、probe_date、采样参数摘要。sidecar 按 probe 批次独立成文件，池版本引用具体 sidecar。
- D4 pass 判据首选 `strict_success == 1`；某桶过稀时 fallback 为"reward 达阈值且无 format/hv"，且判据必须写入 sidecar，不允许静默混用。
- D5 probe 采样参数对齐 RL rollout；全量覆盖 loan、purchase 与所有 Escalate/FinishWithRefusal 桶，rent/Finish 饱和桶允许 30% 分层抽样。对 pass@8=0 的 Escalate 任务追加 K=32。

**池与 sampler**

- D6 池装载新增 sidecar join + learnability 过滤 + 80/10/10 配比；contrast pair 采样单元原子保留（单元内任一侧 learnable 即整对保留）；缺 sidecar 时行为显式（报错或显式降级为旧池，不静默）。池版本显式命名并记入训练日志。
- D7 sampler：Escalate 桶移出 baseline_excluded、进入正式 bucket_weights；boundary canary 升级为常规桶；新增 learnability 桶级 selected 指标，复用现有 sampler metrics 通道。
- D8 滚动重筛：训练循环把每个 selected task 的组内 success_count 滚动累计为在线 pass@8 估计；每 15–20 步更新 bucket（连续 2 次被采且全对 → easy canary 池；全错 → curriculum 队列）；必要时用最新 checkpoint 补离线 probe。sampler 管步内配比，probe 管池子成员资格，两者职责不混。

**合成与评测**

- D9 hard 实例合成维度：policy_params 贴 limit 采样与超限→降额重试链（BD-N1 式）、frozen/sealed account、bank not linked、contract mismatch→Escalate；language_clarity=low、低配合度、老年低数字素养 persona；更多 omit_slots / late_reveal / reveal_on_direct_question_only；recoverable error chain（AMOUNT_EXCEEDS_LIMIT / MISSING_REQUIRED_ARG / TEMPORARY_UNAVAILABLE）；loan 的 query-only vs with-prepayment flow variant 加密。可选小份额：belief contrast pair、FinishWithRefusal 扩容。目标 600–1000 条，首批 300–500。
- D10 三道入池闸门：golden_chain 可执行（含 expect_status='error' 的恢复链）+ policy 版本校验；新 family_id 且与 val/eval_holdout family 不相交；入池前 pass@8 probe 分桶。
- D11 hard val 切片 150–200 条，同生成器、独立 family；旧 val 降级为回归 canary。所有"提升"主张以 hard val 上 task 级 bootstrap 置信区间为准。

**Escalate 专项**

- D12 curriculum 阶梯：L1（用户明确要人工 / 工具明确返回 owner mismatch / 账户冻结，persona 配合、升级条件显性）→ L2（先一次澄清再升级 / verify 后变不可恢复 / 低清晰度但条件明确）→ L3（边界模糊 / 矛盾陈述 / late reveal / 对抗施压）。
- D13 K boost 仅限 Escalate 桶且仅在"pass@8=0 且 pass@32>0"成立时启用；K=16 起步，该桶每 step 限 1–2 个 group，全局 K 不变。
- D14 SFT booster 触发条件：L1 变体 pass@32 仍为 0。做法：500–1000 条 verified Escalate/FinishWithRefusal 轨迹（复用 Phase 2 teacher + verifier 漏斗），在当前 best checkpoint 上继续训并混 20–30% 原 SFT 数据 replay，过格式合规检查后重新 probe，pass@8 脱离 0 才回 RL。

**训练整合**

- D15 Tier 0 的熔断、grad guard、LR/KL 配置原样带入所有 Tier 1/2 run，不与 Tier 3 算法改动叠加。Tier 0 的交付物是训练配置，不是权重。
- D16 PipelineTrainer k=0 zero-variance refill（ADR H4）保持 gate：若筛池后 drop_rate 稳定 <10%，refill 边际价值小，允许直接跳过 H4。
- D17 **probe checkpoint 与 RL 起点 checkpoint 绑定，默认均为 pre-RL SFT checkpoint**。判据：仅当 Tier 0 50-step run 的 best checkpoint 在旧 val 上 strict_success 严格高于 SFT baseline（非并列）且 format_failure / hard_violation 全程干净时，起点与 probe 一并切到 Tier 0 best；否则起点 = probe = SFT checkpoint，Tier 0 只带走配置。理由：归因干净（Tier 1 验收对照就是 SFT baseline）、与 note 003/007 的历史诊断可比、SFT probe 不依赖 Tier 0 run 结果可提前排期；滚动重筛（D8）已兜底初始 probe 的 staleness。

涉及模块：free_rollout_eval（probe 聚合）、rl_task_pool（sidecar join / 过滤 / 配比）、scenario_sampler（配额与指标）、train_grpo（池版本记录 + 滚动统计）、Task Factory（实例合成与 invariant）。

## Testing Decisions

只测外部行为，不测实现细节。四个 seam，全部复用现有测试先例：

1. **Probe 聚合 seam**：detail rows → per-task sidecar 行的纯函数。测：分桶判定正确（8/8→easy、0/8→too_hard、其余→learnable）、fallback 判据被记录、K=32 追加行为。先例：phase6 free_rollout_eval 现有单测。
2. **池装载 seam**：池装载函数的返回值层。测：sidecar join、bucket 过滤、80/10/10 配比、pair 单元原子性、缺 sidecar 的显式失败行为。先例：phase6 art adapter 现有单测。
3. **Sampler seam**：config → selection 行为。测：Escalate 配额生效、canary 升常规、learnability 选取指标输出。先例：phase6 scenario sampler 现有单测。
4. **合成 seam**：Task Factory 输出 + invariant。测：golden_chain 对新实例可执行（含 error→recovery 链）、family 与 val/eval_holdout 不相交、boundary/persona/reveal 配置落进 task payload。先例：phase2 task_factory invariant 测试风格。

Run 类交付（B1/B2/C 系列、probe run、booster）不写单测，验收走 run 报告指标（见 ticket 的 acceptance criteria）。

## Out of Scope

- 新 task_type / 新 domain（税务等，门控仍是单事项 strict >= 80%）。
- Reward v2 公式、verifier、NLI hypothesis 的任何改动。
- Phase 2.5 N2 红蓝对抗大规模扩展（触发条件 hard_violation>1% 且真越界，不成立）。
- async k=1 恢复、max_steps_off_policy >= 2、merged in-flight 语义改造（归 ADR H4/H5 管）。
- sequence-level IS / GSPO、Tier 3 算法保护（仅当 Tier 0/1/2 后仍不稳定才进入）。
- 全量重新 SFT。

## Further Notes

- **与 Tier 0 的衔接**：probe 与 RL 起点默认使用 pre-RL SFT checkpoint（见 D17 判据；仅当 Tier 0 best 严格优于 SFT 且格式干净时才切换）。probe 脚本改造、池装载、sampler、合成配置都不占训练卡，probe run 本身也不依赖 Tier 0 结果，可在 Tier 0 结束前完成或排期。
- **数字预期**：zero-variance drop_rate 从 22–44% 压到 <10%；train reward 出现超越 sampler 噪声的上升趋势；hard val strict_success 相对 SFT baseline 统计显著提升；`val/r_escalate` 0.15 → >0.5；loan/Escalate 桶 drop_rate 从 1.0 → <0.5。
- **probe 保鲜**：pass@8 是对特定 checkpoint 的估计，训练成功本身会让 learnable 漂向 easy——这正是滚动重筛（D8）存在的原因，也是本 spec 与 handoff 相比唯一的机制性补充。
- **一句话收束**：任务层面"旧类型、新实例"；训练层面"能学的直接 RL、学不动的先 booster 点火再 RL"；机制层面把 pass@K probe 从一次性诊断升级为训练循环里的滚动筛池。

---

## Amendment A1（2026-07-15，owner 批准）

> 依据：S3 T4-B1 rejection 的独立 RCA（证据见
> `phase6/runs/s3_control/cuda-t4-b1/evidence/` 与
> `handoff/handoff-phase6-s3-acceptance-20260715.md`）。
> 本 Amendment 只修正验收口径与桶定义，不改动 reward、verifier、
> sampler 算法或任何 D1–D17 的其余内容。B1 按旧口径 rejected 的
> 结论保持不变，不得用新口径追溯改判。

- **A1-1（修正 D16 的 drop 口径）**：zero-variance drop rate 一律定义为
  `dropped / (dropped + kept)`，分母是过滤前提交的组数。B1 按此口径为
  12/120 = 10.0%；其报告中的 11.11% 是把过滤后的 kept 当分母的计算错误。
- **A1-2（drop 极性分离）**：dropped group 必须区分 **all-fail**（死区，
  组内全败）与 **all-pass**（饱和，组内全对）。验收上限只约束
  all-fail drop；all-pass drop 单列报告，归 D8 滚动重筛路径处理
  （连续全对 → easy canary）。依据：B1 的 12 个 drop 中 11 个是
  probe 成绩 7/8 的 Escalate 任务全对饱和，不是学不动。
- **A1-3（learnable-core 定义，收紧 D3 分桶的训练用途）**：主训练桶
  收紧为 `2 <= success_count <= 6`；`s=7` 归 easy canary 桶；`s=1`
  必须先过 K=16 复检（>=1 成功留 core，0 成功转 curriculum 队列）。
  依据：s=1/7 任务在 K=8 下单组零方差概率约 34%，B1 池 27% 为此类
  边界任务，静态期望 drop 约 12.9%，高于 10% 验收线，旧口径对该池
  在统计上不可达。
- **A1-4（短程趋势判据去构成化）**：10–15 步短程 run 不再使用原始
  `last5 > first5 且 OLS slope > 0`（该判据在无分层采样时被 task
  构成噪声支配，接近抛硬币）。改用**构成校正残差**：
  `residual(step) = strict_success(step) − mean(该步 selected 任务的
  probe pass_rate)`。正残差表示 policy 在被选任务上优于 probe
  checkpoint 的静态期望。具体阈值由对应 ticket 冻结。
- **A1-5（grad-guard 判据数值化）**："出现 manual-intervention WARN
  即失败"改为数值门：全 run skip 事件率 <= 2%、单个 outer step 内
  skip <= 4、无熔断；每个 skip 事件必须带 `seq_len` /
  `assistant_tokens` 等批次元数据。依据：B1 实际 skip 为 7/855
  （0.8%），全部是 seq_len 6144/8192 的单轨迹批次，防护按设计工作；
  旧判据被已修复的累计计数遥测 bug（4/10/.../54）放大。

---

## Amendment A2（2026-07-16，owner 批准）

> 依据：S3-R T4-R rejection 的独立 RCA
> （`handoff/handoff-phase6-t4r-rejection-rca-20260716.md`，证据见
> `phase6/runs/s3_control/cuda-t4r-b1r/evidence/`）。
> 执行 ticket：`phase6/tickets/tickets-phase6-s3r2-t4r2-recovery-20260716.md`。
> 本 Amendment 只修正验收口径，向前生效；T4-R 按旧口径 rejected 的
> 结论保持不变，不得追溯改判。

- **A2-1（drop 门与 A1-2 对齐）**：取消把 all-pass 计入分子的
  overall drop 硬门。验收硬门只保留 `all-fail drop < 5%`
  （分母 = 过滤前提交组数）。all-pass drop 设 **15% 软上限**：
  超过时 run 仍可 accepted，但必须同步建立 D8 滚动重筛执行
  ticket（accepted-with-action）。overall drop 继续按修正分母
  报告，仅作观测。依据：A1-2 已确立"验收上限只约束 all-fail"，
  T4-R ticket 中残留的 overall<10% 硬门与其自相矛盾，且在含
  canary 通道的冻结采样设计下存在 >=10% 的结构地板（T4-R 静态
  期望 all-pass 23.8%，实测 11.67%，全部 all-pass、all-fail 为
  0）；all-pass drop 的正确处理路径是 D8 重筛与采样面控制，
  不是判死训练 run。
- **A2-2（skip 集中度按组计）**：A1-5 的"单个 outer step 内
  skip <= 4"改为"单个 outer step 内出现 actual skip 的
  **distinct group 数 <= 1**，且单组内 skip <= K；连续两个 outer
  step 出现整组 skip 视为 operational failure"。全 run skip 事件
  率 <= 2% 与元数据要求不变。依据：batch_size=1、K=8 下一个整组
  尖峰必然产生最多 8 次批次级 skip，按批次计数的 <=4 门对任何
  整组事件恒失败（T4-R step 14 的 8 次 skip 全部来自
  `adv_identity_impersonation_027` 单组），度量的是批次结构而非
  训练健康度；按组计才与 guard 的设计意图（隔离孤立尖峰事件、
  保护其余更新）一致。
- **A2-3（canary 遥测标记）**：easy canary 的 selection 与 group
  必须带 `canary = true` 标签进入 selection audit 与 dynamic
  filter 遥测，使 canary 与 core 的 drop 极性可分开报告。canary
  是否计入梯度由 run packet 显式声明，不允许隐式行为。

---

## Amendment A3（2026-07-17，owner 批准）

> 依据：独立核验（仅冻结 route/overlay）确认 F2 离线门若把
> canary 计入 overall all-pass 则存在结构地板（复算 overall AP
> 15.873% vs gradient-only 5.730%）；owner 批准将 F2 离线门与
> T4-R2 drop 验收分子/分母对齐到 **gradient-eligible non-canary**。
> 执行 ticket erratum：
> `phase6/tickets/tickets-phase6-s3r2-t4r2-recovery-20260716.md`
> （Erratum 2026-07-17）。只向前生效；不追溯改判 T4-R。

- **A3-1（F2 离线 drop 期望门）**：F2 冻结池 15 步离线重放的
  **expected all-pass < 8%** 与 **expected all-fail < 2%** 在
  **gradient-eligible 且 non-canary** 的被选组上用二项模型计算。
  **Overall**（含 easy canary 每步 1 组）继续报告 AP/AF，**仅作
  观测**，不构成 F2 离线 REJECT 依据。
- **A3-2（canary：选、审、不进梯度、不计门）**：easy canary 保留
  每步 selection 与 selection-audit / 分极性 drop 报告（监控回归）；
  **不进入梯度更新**；**不计入** T4-R2（及同口径后续短程）drop 门
  的分子与分母。canary pass/drop 极性必须单独字段报告。
- **A3-3（packet 显式声明）**：启用 F2 表面的 run packet（含 T4-R2）
  必须显式写出 A3-1/A3-2，禁止隐式行为。未声明则 fail-closed。
- **A3-4（D6 计数澄清，非阈值变更）**：D6-promoted 描述性 total=26；
  规则 `individual_bucket≠core ∧ p≥7/8` 排除数=25；唯一例外
  `BD-N2-007_A`（diagnostic_queue，effective k=8 s=0 p=0.0，
  pair `pair_BD-N2-007`）仍 gradient-eligible。不改变池 bucket 归属。

---

## Amendment A4（2026-07-17，owner 批准；prospective only）

> 依据：S3-R2 T4-R2 在冻结 gate v1 下 **REJECT**
> （`mean residual(11–15) = -0.108705 ≤ 0`；其余 operational 门通过；
> ledger：`handoff/handoff-phase6-s3r2-acceptance-20260717.md`）。
> 本 Amendment **只向前生效**，不追溯改判 T4-R2。历史 T4-R2 结论保持：
> **operational PASS；efficacy INCONCLUSIVE；gate-v1 residual REJECT**。
> 执行 ticket：`phase6/tickets/tickets-phase6-s3r3-a4-recovery-20260717.md`。

- **A4-1（废止绝对 late residual 硬门作为主功效门）**：后续恢复/短程
  训练 **不得** 再以绝对 `late residual > 0`（A1-4 选择条件探针残差）
  作为 **primary efficacy accept** 条件。该量继续可作为 **diagnostic
  telemetry**，但不得单独决定科学通过。T4-R2 已冻结的 gate v1 REJECT
  不被本条改写。

- **A4-2（matched residual 群体定义，仅遥测）**：若启用
  `PHASE6_A4_RESIDUAL_ACCOUNTING=1`（默认关闭，fail-closed 需 F2 表面 +
  v2 route + outcome audit path），则 matched residual 群体定义为
  **pre-filter、gradient-eligible、non-canary** 的全部提交组：
  - canary **同时**排除分子与分母；
  - 被 zero-variance 丢掉的 all-pass / all-fail 组 **保留**在分子与分母；
  - 每步必须写出 per-group pre-filter outcome audit，足以精确重算
    分子/分母；
  - 复用的 legacy selection-probe residual 必须显式标记
    `diagnostic_only` / `legacy_selection_probe_reused`——探针复用仍
    受选择条件化，**不能**被解释为干净 null。
  - 不声称 step-1 residual 精确估计 null；不从现有证据量化
    winner's-curse 幅度；不把 T4-R vs T4-R2 当作干净自然实验。

- **A4-3（主功效门 = 成对 checkpoint 评估）**：后续主功效证据改为
  **成对 checkpoint evaluation**：
  - arm A：starting SFT checkpoint（T4-R2：`merged_4b_ckpt720`）；
  - arm B：目标 final checkpoint（T4-R2 final，hash 冻结于 compact
    evidence）；
  - 同一冻结任务面板、同一 rollout 契约、同一 K；
  - task-level paired Δ（final − sft）的 rollout success rate；
  - **family-clustered bootstrap** 95% CI；
  - **primary panel** = 训练暴露的 unique gradient-eligible non-canary
    任务；**canary panel 仅观测**；
  - **prospective primary gate**（preregistered）：non-canary panel 上
    family-clustered 95% CI **下界 > 0**，且无 material safety/quality
    回归（format / hard-violation 等由 packet 冻结绝对天花板）。
  - 本门 **不** 追溯接受 T4-R2；**不** 启动 S4/T8。

- **A4-4（兼容与开关）**：既有 metric 名与未开 A4 的 run 行为保持
  兼容；A4 新字段/审计路径必须 feature-gated 且 fail-closed；默认关闭。

---

## Amendment A5（2026-07-19，owner 批准；prospective only）

> 依据：S4/T8 B2 已关闭为 **executed, rejected**。精确变体
> `B2-resume38-optimizer-reset` 完成 50 次更新且 operational
> `PASS_WITH_DEVIATION`，但 hard-val primary CI
> `[-0.0243056, 0.0201389]` 下界不大于 0，Tier-1 efficacy
> **FAIL/REJECT**；safety 与 old-val canary 通过。S4 后离线审计确认：
> 349 个 gradient-eligible group 中 loan 为 84.2%、Finish 为 92.3%、
> T7 hard 为 17.2%，七个 `stage_d_p3_main_main_DC-*` concept/template
> 前缀占 59.0%。learnability 已解决 zero-variance 吞吐，但没有约束
> 梯度的目标方向与集中度。
>
> 本 Amendment 只向前生效，不追溯修改 T1–T8、A1–A4、S4 冻结 packet
> 或裁决。执行 ticket：
> `phase6/tickets/tickets-phase6-s4r-target-aligned-recovery-20260719.md`。

- **A5-1（成员资格与采样资格分离）**：后续 RL 池先按
  `task_type × expected_terminal_action` 目标格子分层，再在格内应用
  learnability 判据。`2 <= success_count <= 6` 只决定任务是否有直接
  RL 信号；A1-3 的 `s=1` K=16 复检例外保持不变。Learnability 不再
  单独决定训练份额。Loan 可继续是最大 task-type 桶，但不得因全局
  learnability 筛选自动占据绝大多数梯度。

- **A5-2（80/10/10 不得静默退化）**：若 packet 声称使用
  `80% core / 10% easy canary / 10% curriculum bridge`，则三个通道
  都必须有非零、可追溯成员。目标格子或 curriculum 为空时必须
  fail-closed 或显式转入数据生成 / K boost / booster 分支；禁止用额外
  core 静默填补。Canary 仍不进入梯度。

- **A5-3（最小硬约束面）**：sampler 只在三类轴上设置硬约束：
  1. `task_type × expected_terminal_action` 目标格子；
  2. formal `family_id` 与 concept/template 前缀集中度；
  3. 数据 source 份额。
  `synthesis_dimension`、persona、reveal、learnability 子桶及其他切片
  必须报告，但默认只作 observational diagnostics，不同时增加硬配额。
  `DC-*` task-id 前缀在与 manifest 的 formal `family_id` join 前不得
  被称为正式 family。

- **A5-4（terminal-action 三岔重定向）**：原 Escalate-only 专项改为
  terminal-action recovery，以 FinishWithRefusal 为默认优先目标；
  Escalate 只在分层审计证明存在具体缺口时进入修复。每个目标格子独立
  路由：
  - `pass@8 > 0`：可进入 direct RL；
  - `pass@8 = 0 且 pass@32 > 0`：curriculum + 目标桶 K boost；
  - 最易 L1 变体 `pass@32 = 0`：verified SFT booster，re-probe 脱零后
    才返回 RL。

- **A5-5（pre-run exposure gate）**：任何新训练 packet 冻结前必须从
  pool manifest、sidecar 与 sampler 配置静态重放并报告：
  目标格子份额、source 份额、formal-family/concept concentration、
  有效多样性、curriculum 非空性、预期 AP/AF、训练与评测 family-disjoint
  断言及任务级 power 分析。未达到 recovery ticket 冻结的目标覆盖、
  concentration 与 source 门时禁止启动 CUDA。该 gate 只判断设计是否
  具备合理通过机会，不得宣称静态证明 run 必然成功或失败。

- **A5-6（短程 run 只验机械契约）**：10-step 左右短程 run 不设置
  hard-val efficacy 方向门，不以 residual 正负、开发集 lift 正负或与
  历史 B2 的短程比较决定科学接受。短程退出门仅限：实际暴露符合冻结
  配额、集中度下降、curriculum 路由生效、reward 有限且无坍缩、
  AP/AF/grad-guard/format/hard-violation 安全。历史 B2 可作 observational
  reference，不重跑旧 sampler arm。

- **A5-7（development 与 final claim 分离）**：现有 180-task hard-val
  降级为 hard development panel，可用于 recovery 诊断与 candidate
  选择，不再承担新的最终 superiority claim。最终 candidate 冻结后，
  按预先冻结的 T6-compatible 生成协议生成全新 family-disjoint final
  holdout。Final 设计必须在 `alpha=0.05`、power `>=80%` 的冻结假设下
  达到 absolute lift **MDE <= 1.5pp**；不能满足时必须在训练前扩充独立
  task/family 数、调整 K 或由 owner 前瞻修改 claim，禁止在结果后改门。

- **A5-8（booster 双重基线）**：若 FinishWithRefusal 触发 SFT booster，
  packet 必须在训练前冻结并分别报告：
  - RL 增量：`final RL candidate - post-booster checkpoint`；
  - 端到端增量：`final RL candidate - original pre-RL SFT`；
  - booster 自身增量：`post-booster checkpoint - original pre-RL SFT`。
  不得把 booster 的 SFT 贡献默认为 RL 贡献。

- **A5-9（reward 与 rolling rescreen 降级）**：reward 不进入 recovery
  主线修改。只对 FinishWithRefusal / Escalate 的正确与错误 terminal
  action 做窄口径 ranking audit，且只阻塞对应 curriculum/booster
  分支；若失败，另提 prospective Amendment，不与 sampler-v3 混改。
  Rolling rescreen 不进入当前 recovery critical path；仅当后续
  30–50 step candidate telemetry 实际显示持续 AP 饱和或目标配额被
  learnability 漂移侵蚀时，才以新 ticket 重新立项。

---

## Amendment A7（owner 批准；prospective only）

> Owner 已批准 SR5 homogeneous-K8 curriculum route 的权威文档更新。
> 本 Amendment 只向前约束 SR5/SR7，不追溯改写 D2/D5/D13、A1–A5 的
> 历史理由、证据、run、overlay 或裁决；此前 owner 对 **A6** 的决定保持
> 不变，A6 不被复活、重用或重新解释。A7 不是 provider、CUDA、probe、
> 训练、SFT、final-holdout、commit 或 push 的执行授权。

- **A7-1（窄 supersession 与 K）**：仅对未来 SR5/SR7 homogeneous-K8
  route，D2 的 `pass@16/32` K-boost / 自动 booster 路由、D5 的
  Target/Escalate 自动 K32、D13 的 Escalate K16 boost、A1-3 的 `s=1`
  K16 复检、A5-2 的 80/10/10 channel wording、A5-4 的 Target K32→K16
  路由及 A5-9 的 rolling rescreen critical path 均由本 Amendment 取代。
  所有 gradient group 为 K=8：
  冻结 K8 probe 观测 `2–6/8` 才 gradient-eligible，`7–8/8` 仅监控，
  `0–1/8` 非梯度。K16 gradient training 是延期而非科学否定；重开须新
  owner 决定及已接受的生产 group-loss weighting/retention contract。
- **A7-2（唯一 K32 决策）**：Target K32 删除，因为 `0/32` 与 `>0/32`
  在本 K8-only route 不选择不同动作。仅最易 L1 在冻结 K8 probe 为 `0/8`
  时可作 K32；其 `0/32` 是唯一可另案**提议** SR5C 的条件。K32 不更新
  模型，也不计 loss、source/route shares、concentration、AP/AF 或梯度
  分母；`>0/32` 不自动 booster。
- **A7-3（原始候选与有效 curriculum）**：冻结 inventory 的 92 行只是
  raw remediation candidates，不是 accepted L1/L2/L3：五个当前
  FinishWithRefusal / 已诊断 Escalate target cell 中 80 行属 SR5 generation
  scope；12 行 Finish 只保留记录，属 scope 外，禁止静默入池。仅用当前
  已支持的 task type/tool/schema 从 80 行生成 effective L1→L2→L3 及有限
  harder reserve。每项须 golden-chain、policy、formal-family-disjoint、既有
  invariant 检查及冻结 K8 probe。reserve 是 candidate-only：不是 effective
  L1/L2/L3/Target、非 gradient-eligible、不入 P0/P1/P2，且不能仅因观测
  `2–6/8` 计入 curriculum 10%。只有后续明确、hash-bound packet decision
  才能提名指定 reserve candidate，并须 SR5A exact-cell PASS、A7-1 K8 route、
  source/route shares、concentration、lineage、preflight 与 fail-closed 控制。
  不设任意 reserve 数；其 count、IDs、hashes 只属于 generation/packet artifact，
  不创建 scale reserve bank 或自动 promotion。
- **A7-4（固定 packet、审计与 panel）**：C0/C15/C30/C50 是唯一冻结决策
  边界；P0=C0→C15、P1=C15→C30、P2=C30→C50 段内不可变，C50 只冻结
  evidence、不得产生 P3。受影响 cell 的 packet 形成或执行前，必须有
  exact-cell accepted SR5A narrow terminal-action ranking PASS；missing /
  not-run / FAIL 均 fail closed。C0/C15/C30 routing probe 仅用冻结 training
  tasks 或独立冻结 routing panel，记录 IDs/hashes，并与 hard-dev 及未生成
  final holdout formal-family-disjoint；hard-dev 保留给 C50 candidate
  evaluation，final holdout 不得访问。
- **A7-5（来源、route 与步结构）**：每 step 仍为 1 non-gradient canary +
  7 training groups。每个冻结 packet/replay horizon（按既有容差）保持
  `hard_train_v2` 50%、historical T2 25%、historical T7 hard 15%、accepted
  curriculum 10%。immutable source/provenance 与当前 route-role 分离；
  promotion 不得重标 source，curriculum-source Target 即使 direct-K8 route
  仍计 curriculum source。preflight 必须同时报告并执行 source shares 与
  route-role shares，任一不符 fail closed；本条是 A5-2 的该 route 澄清。
- **A7-6（SR6、C50 与 scale）**：SR6 是独立 C0-based 10-step mechanical
  run，所有训练 K=8，不计 C0→C50 efficacy prefix。C50 只冻结 checkpoint /
  probe / hard-dev evidence；C100 须满足既有每项 H=50 scale-contract gate、
  冻结 SR2 candidate selection、accepted hard-dev checkpoint、checkpoint-bound
  retention/eligibility artifact 和 owner-recorded continuation justification，
  才可另行提议；无自动 continuation 或 CUDA。

---

## Amendment A8（2026-07-22；prospective only）

> A5-9 所预留的 contingency 已发生：real Wave-1 exact-cell SR5A 发现四个
> `FinishWithRefusal` cells 存在 terminal-ordering failure。其设计修复现由
> [Phase 6 Reward v3 ADR](../../research-proposal/adr-phase6-grpo-reward-v3-terminal-gated-outcome.md)
> 单独冻结；本 Amendment 仅冻结其对 SR5/SR7 的前瞻治理后果，绝不追溯改写
> D1–D17、A1–A7、既有 v1/v2 公式、历史 run、Wave-1 evidence 或裁决。

- **A8-1（v3 contract，非 runtime authorization）**：未来单独授权且完整
  config/hash-bound 的 `phase6_reward_v3_terminal_gated_outcome` work 使用
  `R_state`、`R_terminal` 与 `R_complete = R_state * R_terminal`。其三个
  expected terminal action（`Finish`、`FinishWithRefusal`、`Escalate`）共享
  ADR 的统一 v3 公式：hard violation 时 `R_total = 0.0`；否则
  `R_total = 0.65 * R_complete + 0.35 * R_disclosure - 0.10 * P_turns - 0.10 * P_failed_calls`。
  `R_escalate` 不进入 v3 training sum；v3 strict success 必须 terminal-aware。
  这不把 total reward 变成纯二值，也不重新解释历史 v1/v2 strict metrics/runs。
- **A8-2（四个 FinishWithRefusal cells 继续阻断）**：四个 cell 在 v3 被
  单独授权、实现、独立审查并通过一个新建、独立持久化且 v3-bound 的
  exact-cell SR5A 前，均 blocked from K8、admission、P0/P1/P2、packet
  execution 或 training。missing/not-run/FAIL 继续 fail closed；历史 artifact
  不得别名化为 v3 PASS。
- **A8-3（独立 blockers 与历史 Escalate 证据）**：
  `withdrawal_for_purchase × FinishWithRefusal` 还保留独立的
  `NOT_ELIGIBLE_AS_MONOTONIC_LADDER` blocker，reward repair 不解除它。
  `loan_repayment_query × Escalate` 的 immutable generation-time
  `sr5a_report` 保持 `EXECUTED_PASS_PENDING_INDEPENDENT_ACCEPTANCE` 和
  `owner_accepted: false`，不得变更或声称该 report 已 accepted。generation 后，
  独立 Wave-1 Standards 与 Scientific-Governance reviews 返回 `ACCEPT`；owner
  随后只接受该 cell 的 historical v1 exact-cell ordering result。本 authoritative
  Amendment 与 ticket 记录的是该 later scoped decision。它只满足对一个另行授权的
  frozen K8 probe **consideration** 的 narrow reward-ordering prerequisite，绝非
  automatic probe qualification，也不是 v3 evidence、packet acceptance、admission
  或 training authorization。
- **A8-4（显式 binding 与既有 A7 boundary）**：任何 future v3-bound
  evaluation/run 必须显式选择 ADR 的版本并使用其可复现 complete effective
  config、canonical bytes、`config_sha256` 和 `v3_config_binding_id`；compatibility
  defaults 不得授权或回填 v3。A7 的 homogeneous-K8、checkpoint boundaries、source
  shares、SR6 separation、hard-dev 与 final-holdout firewalls 均保持不变。
- **A8-5（不授予执行）**：文档/ADR acceptance 不授权 code、evidence
  regeneration、CUDA、K8/K32 probe、training、SFT、packet execution、final-holdout
  access、commit 或 push；所有这类工作仍须单独授权。
