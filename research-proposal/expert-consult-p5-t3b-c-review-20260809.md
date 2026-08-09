# T3b 阶段 C 收尾独立专家意见

## 1. 执行摘要

1. **结论：不建议按现状直接进入 3,100 条 bulk，也不建议做全池重构或再跑一轮 240 全表面。**
2. 问题 A 应做一次**窄范围、面向触发格的修复**：只处理 `abq×Finish L1/L2`、`rent×Finish L2`、`lrq×Esc L1/L2`，不改 near-dup 阈值。
3. 这里的核心不是“skeleton 数量太少”：上述 Finish 格已有 49–55 个已分配 skeleton；问题是 train/dev 高度集中在 formal + `ask_procedure`，且 provider 将不同背景压成同一句通用办理话术。
4. 修复应让 skeleton 的差异在 ≤80/88 字 realization 中**真正存活**，而不是只再添一批会被模型抹平的轴。
5. 建议用约 50 条 A 专项 + 12 条 B 专项复测，预期约 75–100 calls、硬上限 186；没有必要花约 300 calls 重跑全表面。
6. “由 reserve 吸收、bulk 缺口约 2%”目前证据不足；热点格的 reserve 是按 `(cell, level)` 局部配置，数量明显小于小批失败率的压力外推。
7. 问题 B 建议采用**语义类一次性 88 字上限**：仅 `withdrawal_for_purchase + L1 + 实际 reveal 三事实`，覆盖 Finish/FWR、所有 split 与 reserve。
8. 不建议删除事实、改 reveal timing 或重构金额分布；现有 prompt/fact checker 已支持整万元写成 `X万`，继续保留即可。
9. 80 字不是经科学功效校准的阈值；源码将其描述为 LLM 输出 sanity cap，原设计目标甚至是 ≤60，且仓库已有事实密集语义类放宽到 100 字的先例。
10. bulk 前还必须修正一个独立风险：cross-split 0.85 检查目前是单向的，而默认 plans 顺序是 holdout 在 train/dev 之前，可能使该门在 bulk 中失效。

## 2. 背景事实核查

### 2.1 与背景摘要一致的事实

- 冻结主配额确为 **3,100 = train 1,800 + dev 300 + holdout 1,000**；另有 100 reserve plan。证据：`phase6/data/plan030_p5_t3b_quota_v1.json`、`plans.jsonl`。
- Stage 3 主 plan 口径：
  - 首次实现率 `216/240 = 90.00%`；
  - rewrite 后接受率 `226/240 = 94.17%`；
  - 主调用 near-dup 拒绝率 `46/281 = 16.37%`。
- 含 reserve 的 runner 默认口径是 254 plans、239 accepted、299 calls，三指标为 89.37% / 94.09% / 16.72%。报告把 owner 主口径与 runner 默认口径分开是必要的。
- Stage 3 主 plan 最终失败 14 个：near-dup 类 9、denylist 复现 2、too-long 2、cross-split 1。逐条 ledger 与 `plan_outcomes.jsonl` 可复算。
- 全部 12 个 L3 格在主 plan 口径均最终接受；`abq×FWR` L1/L2/L3 全部通过。这支持“B4 缺口格的构造可行性不是当前阻塞”。
- 总消费 540 calls / 456,856 tokens，确为 1,800 call cap 的 30% 以下。
- near-dup 阈值实现与背景一致：cell×level 内 `>0.90` reject、`(0.82,0.90]` rule review、holdout 对 train/dev `>0.85` reject；denylist 在 gate 前单独检查。

### 2.2 不一致或需要收窄的表述

1. **“9 个 near-dup 失败 = 三个热点格”不准确。**
   - 9 个 near-dup 最终失败中，`abq×Finish L1/L2` 占 4 个、`rent×Finish L2` 占 1 个；其余 4 个来自 `pur×Finish L2`、`rent×Esc L2`、`rent×FWR L1/L2`。
   - 三个热点格确实贡献了最多拒绝调用，但不能把全部 9 个最终失败都归给它们。
2. **报告 §5 对唯一失败 reserve 的身份写错。**
   - 实际失败 reserve 是 `plan_abq_fin_L2_r_001`（3 次 near-dup）。
   - `plan_pur_fin_L1_r_000` 首次 84 字被拒后，第二次以恰好 80 字接受；它不是最终失败 reserve。
3. 因此“pur reserve 同族也超长 84、reserve 不能吸收该族”只能表述为**首次调用仍受压**，不能表述为该 reserve 最终失败。
4. **“最小合规长度约 84 字”未被证据支持。**
   - 三事实 accepted 实例至少有 74、79、80 字；Stage 3 的 `pur×FWR holdout` 三事实开场为 74 字。
   - 更准确的说法是：三事实 `ask_procedure` realization 的 80 字 headroom 很窄，部分 seeds 输出 81–87 字。
5. “bulk 最终缺口约 2%”不是当前小批可直接推出的稳定估计。Stage 3 主 plan 总失败是 5.83%，near-dup 最终失败本身是 3.75%；更重要的是 reserve 不能跨 `(cell, level)` 自由调剂。
6. `near_dup_calibration.json` 的 false-positive scan 注释说 11 对都应是 same-skeleton template dup，但其中若干 pair 的任务 ID/校准分组显示为不同来源；该 artifact 更像人工审计清单，不应被解释成已经统计证明“0 误杀”。本轮不建议因此改阈值，但后续科学文案应避免过强声称。

## 3. 问题 A 建议

### 3.1 决策

**选择：窄范围修复后进入 bulk；不接受现状直接放行，不做全池扩容，不改 near-dup 阈值。**

修复范围仅包括：

- `account_balance_query×Finish / L1`
- `account_balance_query×Finish / L2`
- `withdrawal_for_rent×Finish / L2`
- `loan_repayment_query×Escalate / L1`
- `loan_repayment_query×Escalate / L2`

前三格解决 cell 内 realization 收敛；后两格解决 T3a denylist 复现与相邻模板收敛。

### 3.2 为什么不是“简单扩 skeleton 数量”

现有设计并不缺枚举容量：

| stratum | 已分配 skeleton 数 | main 数 | 本地 reserve |
|---|---:|---:|---:|
| abq×Finish L1 | 51 | 104 | 3 |
| abq×Finish L2 | 49 | 97 | 3 |
| rent×Finish L2 | 55 | 121 | 4 |
| lrq×Esc L1 | 24 | 46 | 1 |
| lrq×Esc L2 | 39 | 105 | 4 |

真正的问题是**分配与 realization 的有效维度**：

- `abq×Finish L1/L2` 的 train 全部是 formal + `ask_procedure`；
- `rent×Finish L2` 的 train 75/75 也是 formal + `ask_procedure`；
- 每个 train skeleton 最多复用 7 次；
- live prompt 只把背景放在“参考句式/内容骨架”中，事实硬门不要求保留某个具体背景；模型因此很容易把“到账、贷款、账单、房租压力”等差异压成通用的“想咨询需要哪些手续”。

所以，若只在 `_CONTENT_POOL` 末尾再加同类句子，而不保证该差异在最终一句话中存活，复杂度增加但失败机制不变。

### 3.3 建议的最小修复形态

1. **复用现有生成架构，不新建采样器或第二模型。**
2. 对上述五个 stratum，给每个 skeleton 绑定一个**语义背景锚点**，例如到账异常、贷款材料、还款卡变更、房租到期等；要求 realization 至少保留一个与该锚点等价的具体背景，而不能退化成只有业务名 + “需要哪些手续”。
3. 锚点应来自现有 content/detail 语义，不使用“同志您好”等纯词法钩子；这样是在保留 family 差异，不是在制造新的表面模板。
4. train/dev/holdout 继续使用 split-specific pack 与不同 skeleton；不得把 holdout skeleton 借给 train。
5. `lrq×Esc` 额外要求锚点避开 T3a denylist 的通用开场结构；denylist 本身保持不变。
6. 若实现者认为精确语义锚点后检过重，可用更简单的方案：为每个受影响 skeleton 预注册 2–4 个可接受关键词/短语集合，命中任一即可。五个 stratum 的规模不值得引入 embedding judge 或第二次 LLM 审核。

### 3.4 不应采取的动作

- **不调高 0.90 或 0.85 阈值。** 被拒文本正是校准想拦的模板化输出；调阈值会直接削弱 holdout unseen-phrasing claim。
- **不在 bulk 中无限重采样。** 同一 plan 三次输出常出现相同 SHA；增加 seed 次数只会提高费用，不能保证跳出模板簇。
- **不只依赖 global 100 reserve。** runner 按同 `(cell, level)` 取 reserve，热点五格合计只有 15 个 reserve。
- **不重跑完整 240。** 其余格、全部 L3、abq×FWR 已给出足够正面证据；全表面复测的边际信息低。

### 3.5 不修的定量风险

按 Stage 3 中与 bulk 最接近的 train 样本做压力外推，而不是当作精确预测：

- abq Finish L1：样本 train 2/5 最终失败；train+dev 有 70 条，本地 reserve 3；
- abq Finish L2：2/7；train+dev 64 条，reserve 3；
- rent Finish L2：1/7；train+dev 88 条，reserve 4；
- lrq Esc L1/L2：各 1 个最终失败；对应 reserve 仅 1/4。

把小样本率机械外推会得到约 60–80 个失败，显然不应当作点估计；但即使真实率只有该外推的四分之一，前三个 Finish 热点也可能用尽其 10 个局部 reserve。故“reserve 已证明足够”不能成立。

科学影响分层看：

- abq/rent Finish 不进入 B4/G5，但会影响 Finish anchor 训练、T4 anti-drift 与最终 G6 cell-collapse 检查；不能因“不是稀有动作 gate”就忽略。
- lrq×Esc 直接属于 B4/G4/G5 的八个非-Finish cell。A2 下它原本接近饱和，损失少量任务未必使其 dead，但 denylist 复现会降低语言独立性并使 GRPO 信号更集中，仍应修。
- holdout family ID 唯一并不足以保护语言独立性；若 realization 收敛，family-unique 只是在元数据上唯一。

### 3.6 专项复测建议

- A：五个 stratum 各 10 条，共 50 main；每格建议 8 条 train/dev + 2 条 holdout，**先注册 train/dev，再注册 holdout**。
- B：再加 12 条购房三事实 L1，见下一节。
- 合计 62 main，最多 3 calls/plan，硬上限 186；按 Stage 3 平均调用数，预期约 75–100 calls。
- 通过条件沿用原口径：aggregate 首次 ≥90%、rewrite 后 ≥98%、near-dup call reject ≤10%；另加简单 stop：任一专项 stratum 最终失败超过 1/10 即不放 bulk。
- 该复测只回答“修复是否解决已知根因”，不重新声明全表面验收。

## 4. 问题 B 建议

### 4.1 决策

**采用语义类 88 字上限，且只适用于：**

```text
plan.task_type == withdrawal_for_purchase
and plan.level == L1
and len(actual facts_to_reveal) == 3
and facts == {身份证号, 购房合同号, 提取金额}
```

该规则同时适用于 Finish、FinishWithRefusal、train/dev/holdout/reserve；不得按 task_id、split 或某次失败结果特判。其他任务继续保持 80 字。

### 4.2 为什么 88 字是合理复杂度

- 源码 `src/agentic_gov/task_factory/expression.py` 明确称 80/140/180 为 **upper-bound sanity caps, not the design target**；自然开场的设计目标曾是 ≤60，而不是由 T3a 的科学功效或难度定义推导出 80。
- L1 科学语义是证据在 opening/tool route 可见，不是“必须在 80 个 Python 字符内可见”。把 80 当不可触碰的科学变量会混淆风格约束与难度构造。
- 仓库 P3 已有同类治理先例：一般 cap 80，但双 ID 事实密集语义类 cap 100，且不是 task-ID 特判。
- 本次观测的 too-long 为 81–87；88 是覆盖已观测尾部的最小整数余量，没有理由放到 100 或 180。
- 规则只是一条语义 predicate + 一条显式记录，不需要新 plan schema、模型或复杂验证器。

### 4.3 对一致性与配额的影响

实际重建 `facts_to_reveal` 后，购房 L1 三事实主计划数量为：

| cell | train | dev | holdout | main 合计 | reserve |
|---|---:|---:|---:|---:|---:|
| pur×Finish L1 | 24 | 7 | 19 | 50 | 1 |
| pur×FWR L1 | 25 | 2 | 18 | 45 | 2 |
| 合计 | 49 | 9 | 37 | 95 | 3 |

因此它不是只有 4 条的偶发角落，而是约 95 条主任务的共同合同。若只给失败 task 放宽，会造成选择偏差；按语义类跨 split 统一放宽则不会。

### 4.4 为什么不建议改 OpeningPlan facts

- 删除合同号或金额会改变实际 reveal 事实，进而改变 L1 难度、family signature 与 validity/difficulty 证明；为解决 5–8 个字符的风格余量而动语义，成本不相称。
- 把所有金额改成整万元会改变数值分布，并可能弱化金额边界/泛化；没有证据表明这是必要的。
- 当前 prompt 已允许 `50000 → 5万`，fact checker 也能按数值等价接受；可把“整万元优先写 X万”作为提示优化，但不应依赖它替代语义类 cap。

### 4.5 B 专项复测

从 95 条三事实主计划中抽 12 条：Finish/FWR 各 6，覆盖 train/dev/holdout，且至少一半金额不是整万元。要求 12/12 最终接受、无 fact missing/added、无因放宽产生多句。该测试可并入 A 的 62 条专项复测，不再开独立阶段。

## 5. 对 bulk（D 阶段）的前置条件建议

1. **完成上述窄修复与 62 条专项复测。** 不要求再跑 240 全表面。
2. **修正 cross-split 门的方向性：**当前 `NearDupGate.check()` 只在“候选 row 是 holdout”时执行 0.85 检查；但 `plans.jsonl` 每个 stratum 默认顺序是 holdout→train→dev→reserve。D 阶段必须二选一：
   - 生成/注册 train+dev 后再生成 holdout；或
   - 将 cross-split 检查改为对 train/dev 候选也反查既有 holdout。
   推荐后者，接口语义更稳健；实现仍只是对称比较，不需要新模块。
3. **最终 membership 前做一次全 3,100 的全局 recheck。** C 阶段各 run 的 gate 状态彼此独立，且同一 plan 在多个 run 中被重复执行；不能直接拼接各 run 的 accepted 行。
4. **reserve 按 `(cell, level)` 做容量核算。** 专项复测后，以每格最终失败上界决定是否需要把 100 reserve 重新定向；不得只看全局 100/3,100。
5. **D 先跑约 300 main 的单个 checkpoint。** 只检查累计 near-dup、局部 reserve 消耗与 too-long；通过后连续完成余量。一个 checkpoint 足够，不建议构建动态在线重采样系统。
6. 继续冻结 0.90/0.82/0.85 阈值、T3a denylist、每 plan 最多三调用、family/skeleton/split 隔离；本次建议不授权任何训练或 CUDA。

## 6. 其他风险与事实冲突

- `plans.jsonl` 的 `required_facts` 字段在购房 L1 上统一列出三个候选路径，但实际 `facts_to_reveal` 会因 reveal policy 只有 1/2/3 个。长度例外必须依据**实际重建 facts**，不能只看 `OpeningPlan.required_facts` 的长度。
- Stage 3 的 6 个 holdout probe 中 1 个 cross-split 失败是有价值的正面证据：0.85 门确实能工作；但默认 bulk 排序会绕开这个方向，不能把 probe PASS 当作 bulk 已受保护。
- Stage 3 的 near-dup 指标是调用级，而 reserve 需求是 plan 级；二者不能互换。50 次 near-dup call rejection 不等于 50 个任务缺口，实际是 9 个 near-dup 主 plan 最终失败加 1 个 reserve 最终失败。
- T3b 的首要学习目标仍是 abq×FWR 的 refusal action；该格 C 阶段全层 100% 是强正面，不应因 Finish 热点而回滚或重做其 skeleton 池。
- 建议 owner 在最终决策记录中把本次动作写成“**targeted realization-survival repair + semantic length exception**”，不要写成笼统的“扩 skeleton 池”；后者会掩盖真正修复点并鼓励无效扩容。

## 最终建议

**CONDITIONAL GO：**完成五个 stratum 的 realization-survival 窄修复、购房三事实 L1 的统一 88 字语义类 cap、cross-split 对称检查，以及 62 条专项复测后，可进入分批 bulk。无需全池重构、无需放宽 near-dup 阈值、无需再跑 240 全表面，也不应以现有 reserve 结果直接放行。
