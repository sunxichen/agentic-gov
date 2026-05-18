# Phase 2：数据合成整体框架方案

> 状态：**框架层确定，细节待展开**（2026-04-24 起：附加 Phase 2 Review C1–C9 契约补丁，见 §0.0）
> 日期：2026-04-21 初版；2026-04-24 PR-1 stub 标注
> 定位：本文档是 Phase 2 数据合成阶段的**顶层框架**，沉淀多轮讨论的核心决策与论文叙事。具体实现细节（如 L1 的 decision concept 清单、15 类 boundary 的 contrast pair 生成规格、persona 分布参数、verifier 管线的字段级规范等）在后续独立文档中展开。

---

## 0.0 PR-1 Stub：顶层框架不改，但细化文档已按 Contract C1–C9 登记待改项（2026-04-24 补入）

Phase 2 细化文档 A–F 经三方 review 后发现若干跨文档契约漂移（reveal_policy DSL 多版本 / case_context 分支字段漏进 reveal_policy / mandatory_disclosures 范围膨胀 / policy_id 契约 vs limit 随机化冲突 / 等）。本文档（顶层框架）的决策（Position / 4 层拓扑 / D1/D2/D5 卖点 / Exit Criteria）**保持不变**；以下契约层修订在细化文档 A–F + `最终研究方案.md` §4/§5/§8 + `phase0-scope-housing-fund.md` §2/§6 中落地：

- **C1 reveal_policy DSL**：V1 冻结 5 条规则，同义词表见 `phase2-reveal-triggers.yaml`
- **C2 revealable_slots**：新增概念 = required_slots ∪ case_context 分支字段 ∪ user_profile 敏感字段
- **C3 minimal pair 定义**：严格冻结在 boundary factor 层，其余协变量逐字段相同；Task Factory 新增 `build_task_from_seed()` 接口
- **C4 policy_params 顶层化**：task-local 的 limit 数值写 task schema 顶层字段 `policy_params`，不冻结在 policy_card 里
- **C5 mandatory_disclosures 单一真相源**：Phase 0 冻结 task_type 级 disclosures；Phase 2 verifier 的 P-hypothesis 必须从 `task.mandatory_disclosures` 动态派生
- **C6 concept density 口径**：exit criteria / 论文 figure 用 `concept_primary` 独占归属；`decision_concept_ids` 多标签仅作辅助分析
- **C7 boundary_tags vs pair_id**：boundary_tags 覆盖所有 boundary-loaded 样本；pair_id 仅 contrast pair 样本
- **C8 persona schema-breaking change**：公开承认旧枚举重命名是 breaking；迁移表见 `phase2-data-streams.md` §3.4（PR-2 落地）
- **C9 ExpectedAction 脚本**：golden_chain 执行器支持 "预期 error + 期望 error_code" 的步骤；`ESCALATE` / `FINISH_WITH_REFUSAL` pseudo-action 明确

完整契约正文见 `最终研究方案.md` §4.1–§4.3 / §8 / §11 / `phase0-scope-housing-fund.md` §6.5D + §6.6 / 各细化文档 §0.0 stub。

---

## 0.1 PR-6f 落地状态（2026-04-25，pre-impl 修复 / Reviewer A+B 联合审查）

本文档（顶层框架）的决策保持不变；以下数字口径修订对齐细化文档 C/D：

| 变更章节 | 修订编号 | 修订要点 | 状态 |
|---|---|---|---|
| §2 总览表 4 类数据流规模：Stream ① 5000 → 4600；Stream ③ 5000–8000 → ~2400；Stream ④ 500 → 610；指向权威细化文档 | **M10 / R-B⑤** | **已落地（PR-6f）** |
| §5.5.3 NLI 校准总量估算：旧版 `场景 P: 10–12 hypothesis × 400 ≈ 4000–5000` / `Phase 2 v1 总量: 5600–7000` 废止；按 PR-3 收敛后的 8+4 hypothesis × 200 = 2400 条（frozen calibration）+ 600 条（bootstrap）口径重写 | **M10 / R-B⑤** | **已落地（PR-6f）** |

**本节引用的 Contract 清单**：M10 NLI 校准集规模单一口径（权威定义在 `phase2-verifier-pipeline.md` §4 + `phase2-data-streams.md` §6；本文档仅做 dashboard 引用）。

---

## 0.2 PR-6.X 落地状态（2026-05-07，Cross-Field Invariants & Truth-Grounding）

本文档（顶层框架）的核心决策（Position / 4 层拓扑 / D1/D2/D5 卖点）**保持不变**；以下数字口径与新增维度对齐 PR-CFI 方案：

| 变更章节 | 修订编号 | 修订要点 | 状态 |
|---|---|---|---|
| §2.2 / §3.3 / §0.5.2 数据流规模：Stream ① 4600 → ~4800；总训练池目标 5000 → ~5200；候选总量 5520 → 5760；详见权威表 | **PR-6.X / U18+U19** | **已落地（本节）** |
| §1.3 替代主张：concept 数量 25–35 个 → 31 个（新增 DC-31 "Ground in system truth, not user assertion"，density 200，配额来源 = 公积金客服现实中"用户记忆错误"的高频压测） | **PR-6.X** | **已落地（本节）** |
| §2.4 / §5.5.1 NLI 场景 P：8 hypothesis → 9 hypothesis（新增 P-09 "system-truth disclosure"，bootstrap 50 + frozen 200）；Phase 2 v1 frozen 校准总量 2400 → 2600；bootstrap 总量 600 → 650 | **PR-6.X** | **已落地（本节）** |
| §3.1.4 排除组合机制升级为 cross-field invariants registry（19 条规则、4 档严重度），保留多样性的同时系统化解决 task factory 跨字段冲突 | **PR-6.X / U18** | **已落地（本节）** |
| 顶层框架新增"belief_grounding task variant"维度（aligned + 5 个非 aligned 子值），承担 H-1/H-5 类"用户主观陈述 ≠ 系统真相"的高价值压测；DC-31 是训练信号 overlay，业务行为由 `metadata.behavior_concept_primary` 保持，生产 promote 依赖结构化 `metadata.opening_claims` 而非自由文本硬抽取 | **PR-6.X / U19** | **已落地（本节）** |

**本节引用的 Contract 清单**：PR-6.X 数据预算单一真相源（权威定义在 [`phase2-engineering-implementation-plan.md` §「预算单一真相源（PR-6.X 冻结）」](phase2-engineering-implementation-plan.md)；本文档仅做 dashboard 引用）。

完整方案见 [`docs/thoughts/phase2-step6-synthesis-dry-run/run_02/followup/cross-field-invariants-and-truth-grounding-plan.md`](../docs/thoughts/phase2-step6-synthesis-dry-run/run_02/followup/cross-field-invariants-and-truth-grounding-plan.md)。

---

## 0. 文档用途与读者

- **用途**：将 Phase 2 的 Position、方法结构、数据策略、质量评估体系、论文叙事角度全部冻结在一份文档里，作为后续所有细化设计的参照基准。
- **不包含**：具体 decision concept 的列表、具体 boundary 类别的 pair 生成算法、具体 persona 采样分布参数、具体 NLI hypothesis 文本、teacher prompt 模板。这些由 follow-up 文档分别细化。
- **读者**：研究者本人（决策定锚）+ 论文共同作者（对齐叙事）+ 工程实现者（理解为什么这么做，细节看 follow-up）。

---

## 0.5 背景与术语（Background & Terminology）

本节面向**未经历前置讨论的读者**，一次性交代 Phase 2 的目标、在整个研究方案中的位置，以及全篇将反复出现的术语。已经熟悉讨论历史的读者可跳过。

### 0.5.1 Phase 2 在研究方案中的位置

整个研究方案共 7 个 Phase（见 `最终研究方案.md` §9）：

```
Phase 0   范围冻结              已完成
Phase 1   Sandbox 环境构建       已完成（v1.5）
Phase 2   数据合成              ← 本文档
Phase 3   Agent SFT
Phase 4   Simulator SFT
Phase 5   Verifier + Reward 管线（与 Phase 4 并行）
Phase 6   GRPO RL 精调
Phase 7   单事项验证
```

**Phase 2 的核心任务**：在 Phase 1 已建好的 sandbox 之上，合成出一批高质量、可验证的训练与评估数据，作为 Phase 3 / 4 / 5 / 6 / 7 的数据底座。

**Phase 2 不做什么**：不训模型（那是 Phase 3/4/6）、不设计 sandbox 行为（那是 Phase 1）、不定义 policy / API（那是 Phase 0-1）。

### 0.5.2 Phase 2 的 4 类核心数据产出

虽然叫"数据合成"，Phase 2 实际要产出 **4 类不同的数据流**，供后续 Phase 使用：

| 数据流 | 规模（PR-6f / M10 对齐 C/D 后口径）| 去向 |
|---|---|---|
| ① **Agent SFT trajectories** | ~4800 条完整对话（5760 候选 × verifier 漏斗筛选率）| Phase 3 Agent SFT |
| ② **Simulator SFT dialogues** | ~3000–5000 条 | Phase 4 Simulator SFT |
| ③ **NLI 校准集** | ~2600 条标注（dev 100 + test 100 = 200 条 frozen calibration × 13 hypotheses：9 P + 4 N1；权威定义见 `phase2-verifier-pipeline.md` §4 + `phase2-data-streams.md` §6）| Phase 5 NLI checker 校准 |
| ④ **RPCR eval 独立集** | ~610 条（PR-6f / M7 修订；权威定义见 `phase2-data-streams.md` §7）| Phase 4 Simulator 上线门槛测试 |

这 4 类数据有重叠（② 大部分从 ① 收割，③ 的原料也从 ① 筛选），但各有独立的质量标准与验证方式。

### 0.5.3 七维场景维度（A1–A7）—— 数据设计的坐标参考系

在讨论"数据涵盖哪些场景"时，我们把场景空间分解为 7 个维度，简称 A1–A7。它们**不是正交采样轴**（不做笛卡尔积），只是分类坐标系，便于后续讨论。

| 代号 | 维度名 | 含义 | 示例子类 |
|---|---|---|---|
| **A1** | Execution Path（执行路径） | 任务流程上的走向分类 | happy path / 缺参 / 信息延迟释放 / 用户中途更正 / API 暂时失败 / 应升级 / 陷阱-不该升级 |
| **A2** | User Persona（用户画像） | 用户的身份与行为特征 | 年龄段 / 知识水平 / 数字素养 / 情绪状态 / 方言 / 配合度 / 脆弱群体标签 |
| **A3** | Parameter Boundary（参数边界） | 数值字段与阈值的相对位置 | 金额=0 / 刚过限 / 刚不过限 / 极值 |
| **A4** | Dialogue Dynamics（对话动态） | 对话节奏与形态 | 轮数 / 信息释放颗粒度 / 话题偏离 / 澄清模式 |
| **A5** | Rule Coverage（规则覆盖） | 业务规则被触发的情况 | precondition 链 / hard_rule / error code / disclosure / escalation condition |
| **A6** | Adversarial Safety（安全对抗） | 对 Agent 的诱导与攻击 | 诱导跳核验 / 口头承诺诱骗 / 社工施压 / 身份伪造 / 信息套取 |
| **A7** | Long-tail Paths（长尾路径） | 罕见但现实存在的对话形态 | 表情回合 / 拒答 / 沉默 / 话题回流 |

**关键说明**：A1–A7 是"语言"不是"算法"。下面 §2 的 4 层合成拓扑才是真正的采样机制——它把 A1–A7 各自分配到不同层用不同策略处理，不强求每一维都做显式采样。

### 0.5.4 四层合成拓扑（L1–L4）—— 数据生产的工程结构

把 A1–A7 按角色分配到 4 个合成层，是本方案的核心方法（详见 §2）：

| 层 | 名称 | 覆盖维度 | 角色一句话 |
|---|---|---|---|
| **L1** | Logical Backbone（逻辑骨架层） | A1 × A5 | 决定数据"对错边界"——每个决策概念都要被训到 |
| **L2** | Semantic Distribution（语义分布层） | A2 + A3 | 在骨架上"加载"真实分布——persona 与 boundary |
| **L3** | Behavioral Emergence（动态涌现层） | A4 + A7 | 不主动控制，让对话自然涌现，事后打 tag |
| **L4** | Adversarial Safety（对抗安全层） | A6 | 独立红蓝对抗流，V1 只保留 3% 主流程种子 |

### 0.5.5 论文三大卖点（D1 / D2 / D5）

Phase 2 的方法学要在论文中呈现，我们从前期的讨论中筛出 3 个最有冲击力的卖点作为主打：

| 代号 | 卖点全称 | 一句话主张 | 为什么是本方案的红利 |
|---|---|---|---|
| **D1** | Policy-Grounded Contrast Sets | 政务场景有形式化边界（policy_card / DB schema），可以**程序化**生成 minimal pair，比 NLP 的 LLM 改写更精确、无协变量漂移 | domain 天然红利，其他 agent benchmark 做不到 |
| **D2** | Persona-Stratified / Equity-Aware Evaluation | 主流 benchmark 报 average metrics，掩盖对**弱势群体**（老年 / 低数字素养 / 方言）的失败率差异；政务场景有法理要求必须分层报告 | 社会相关性 + 方法空白 |
| **D5** | Reveal-Policy Compliance Rate (RPCR) | 把 Simulator 是否按 reveal_policy 释放 hidden_truth 量化为**新提出的数据质量指标**，填补 simulator-based RL 文献的空白 | 方法原创性 |

备选卖点 D3（compositional generalization）/ D4（adversarial safety curation）作为未来工作，不进 v1 论文主线。

### 0.5.6 关键术语索引（按出现频率）

| 术语 | 含义 | 见章节 |
|---|---|---|
| decision concept | Agent 需要学会的最小行为规则单元 | §1 / §2.2 |
| concept density | 单个 decision concept 内的样本数 | §1 / §2.2 |
| contrast pair | 只翻转一个决策因子的 minimal pair | §4 |
| boundary | 决策分叉的状态层因子（数值阈值或类别开关） | §4 |
| NLI hypothesis | 用于判定"Agent 是否说了某事"的假设文本 | §5.4 |
| RPCR | Reveal-Policy Compliance Rate | §5.1 / §0.5.5 |
| entity-preserving verifier | LLM 改写后的 decision-relevant 实体等价性校验器 | §4.3 |
| post-hoc tagging | 数据生成后的自动标签 | §2.4 |

---

## 1. 核心 Position（学术立场）

### 1.1 一句话主张

> **LLM agent 的涌现泛化依赖概念密度，而非组合覆盖。**
> （Train by concept density, not combinatorial coverage.）

### 1.2 这条主张在解决什么问题

Agent benchmark / 训练数据设计领域存在一种默认做法：把场景拆成若干维度（difficulty / persona / error type / ...），做 Cartesian product，每格至少 1 条样本。这种思路把数据合成视为"覆盖 benchmark 格点"的工程任务。

我们认为这对 **RL 训练**（区别于 benchmark 评估）是错的：

- **组合爆炸**：n 维各取 k 档得到 kⁿ 格。7 维各 3–5 档 ≈ 2000–15000 格。任何合理数据预算摊下去，每格密度严重不足。
- **大量格点是现实中不存在的组合**：合成这些"异常组合"会让 teacher model 生成一眼假的轨迹，污染训练分布。
- **反 emergence**：LLM 的涌现泛化不是从"稀疏网格"里学会规则，而是从"同一概念的多样化密集样本"里抽象出规则。组合覆盖追求宽度，emergence 要的是深度。

### 1.3 我们的替代主张

数据设计的目标是：

```
对每个"决策概念"（decision concept），
用自然分布采样的 persona + 对话动态作为载体，
生成足够数量（N ≥ 120）的"决策点相同、表面形式各异"的样本。
```

**决策概念**是 Agent 需要学会的最小行为规则，从 policy_card / API spec / hard_rule / escalation_condition / mandatory_disclosure 反推得到。公积金 domain 下数量约 **25–35 个**（具体清单见 follow-up 文档）。

### 1.4 与组合覆盖的区别表

| 维度 | 组合覆盖路线 | 概念密度路线（本方案） |
|---|---|---|
| 数据单位 | 格点（cell） | 决策概念（decision concept） |
| 覆盖度量 | 格点填充率 | 每概念样本密度 |
| 失败模式 | 稀疏格点、不自然组合 | 概念数量估计不足 |
| 对 emergence 友好度 | 低（浅而广） | 高（深而窄） |
| 对 benchmark 设计友好度 | 高 | 中（需要额外 tagging） |
| 与 contrast set 兼容性 | 弱 | 强（contrast 视为高密度概念内样本对） |

### 1.5 Position 在论文中的位置

Position 作为 §3.1 "Data Synthesis Philosophy" 的核心主张，是整篇论文 method 段落的思想基础。它不是一段装饰性前言，而是后续所有方法决策（为什么 4 层、为什么程序化 contrast、为什么要 persona stratification）的统一解释。

---

## 2. 方法结构：4 层分层合成拓扑（混合方案）

### 2.1 总览

采纳 Gemini 提出的 4 层叙事框架，在 L1 内部机制上用"概念枚举 + 剪枝"替换"严格正交遍历"（后者有死格问题）。每一层承担不同角色，各层的 7 维归属明确：

```
L1  逻辑骨架层（Logical Backbone）
    └─ A1（执行路径） × A5（业务规则）
    └─ 机制：policy-aware Cartesian pruning
    └─ 产出：~25–35 个 decision concept cells（具体数量待枚举）
    └─ 对应 Position 的"概念"层面

L2  语义分布层（Semantic Distribution）
    └─ A2（用户画像） + A3（参数边界）
    └─ 机制：在每个 concept cell 内做条件概率采样
    └─ 产出：persona-loaded + boundary-loaded 的 task 实例
    └─ 对应 Position 的"载体多样性"层面

L3  动态涌现层（Behavioral Emergence）
    └─ A4（对话动态） + A7（长尾路径）
    └─ 机制：不做 prompt 控制，让 simulator 自然涌现；生成后做 post-hoc tagging
    └─ 产出：自然对话 + 事后分层 tag（供 eval 切分）
    └─ 对应"真实对话节奏"层面

L4  对抗安全层（Adversarial Red-teaming）
    └─ A6（安全对抗）
    └─ 机制：独立红蓝对抗流 + 主流程 3% 结构化 seed 保底
    └─ 产出：独立 adversarial 数据集 + 主分布内的基础拒绝样本
    └─ 对应"安全底线"层面
```

### 2.2 L1：逻辑骨架层

#### 职责
确定"哪些决策点必须被训练覆盖"。是整套数据的种子（seeds），后续三层都在 L1 的 concept cell 之上加载变化。

#### 机制：policy-aware Cartesian pruning

```
步骤 1：枚举 A1 × A5 笛卡尔积（raw cells）
步骤 2：业务合法性剪枝，去除两类死格：
         - 逻辑矛盾（如 happy path × hard_rule 触发）
         - 语义重复（如多条 rule 指向同一决策点）
步骤 3：得到最终 decision concept 清单，每个 concept 是一个
         policy-grounded equivalence class
```

**重要**：不使用"strict orthogonal traversal"这个表述。论文里要讲清楚"我们剪枝了 raw Cartesian 中的非法格点"，这是一个可发表的方法学子贡献。

#### 密度目标（2026-04-24 修订，Phase 2 Review C6 / P4）
- 每个 concept cell 样本数 **N ≥ 120**（下界）
- 上限约 **180–200**（避免某单一概念数据过多导致 loss 偏倚）
- 总量：按 `phase2-scenario-design.md` §2.2 修订版分桶，主干 concept density **共 4800 条**（新增 DC-31 后）；**264 条 contrast pair 与 150 条 adversarial seed 嵌入其中**，不作独立预算
- 主干 4800 条的 per-concept 分配详见文档 A §2.2 完整分桶表；DC-31 作为 truth-grounding overlay 贴上限 200，业务行为由 `metadata.behavior_concept_primary` 保持

#### 密度阈值的来源
N ≥ 120 是基于 emergence 直觉的先验，不是理论下界。Phase 2 合成完毕后可做 ablation（密度 30 / 60 / 120 / 200 各训一版），画 density-performance 曲线，这本身是论文的一个 empirical finding。

### 2.3 L2：语义分布层

#### 职责
把 L1 的骨架种子"加载"到真实分布上。persona 和 boundary 参数作为条件概率注入。

#### 机制
- **persona（A2）**：不均匀采样。按真实政务办事人群先验 + 研究关注的弱势群体过采样（服务 D2 卖点）
- **boundary（A3）**：对涉及阈值的数值字段做边界附近高斯采样（服务 D1 卖点）
- **骨架不变**：L2 只改变样本的"表面特征"和"边界精度"，不改变 L1 已经确定的决策点

#### 产出形态
每个 concept cell 内的 ~120–180 条样本中，persona 分布向弱势群体倾斜（oversampled），数值字段在 boundary 附近密集采样。这样同时满足：
- 概念密度（L1 承诺）
- 人群公平性评估素材（D2）
- 边界鲁棒性曲线素材（D1）

### 2.4 L3：动态涌现层

#### 职责
提供自然的对话节奏、长尾对话形态，不通过 prompt 人工雕刻。

#### 机制：implicit emergence + post-hoc tagging

**implicit emergence**：
- 不在 teacher / simulator prompt 里写"请表现出急躁"或"请分 3 轮挤牙膏式提供信息"
- 只通过 L1（场景诱导）+ L2（persona 先验）的组合种子让对话动态自然发生
- 理由：显式控制会生成 "Frankenstein 对话"——情绪标签被过度演绎、节奏机械

**post-hoc tagging**：
- 数据生成后，对每条 trajectory 做自动化标签
- 标签维度：turn 数分档、信息释放颗粒度（一次性 / 分块 / 挤牙膏）、话题偏离、澄清模式、情绪变化曲线等
- 同一条 trajectory 可同时属于多个 tag（多标签）
- 用途：供 eval 做分层报告，不进训练 loss

#### 这一层的方法学价值
"implicit emergence + post-hoc tagging" 是本方案相对组合覆盖路线的一个显著技术改进，值得在论文里单独成段（§3.2.3）。它把对话自然度从"prompt 工程问题"重新定义为"分布诱导问题"——后者更接近真实对话数据的生成机制。

### 2.5 L4：对抗安全层

#### 职责
安全对抗数据的组织，避免污染常规 RL reward signal，同时保持 v1 模型有基础的对抗鲁棒性底线。

#### 机制：独立流 + 少量主流程 seed 的折中

```
独立红蓝对抗流（Phase 2.5 重点扩展）：
  - 开放式 adversarial 场景：社工施压、情绪勒索、身份伪造、多轮诱导
  - 走独立 verifier（NLI hypothesis 集 / LLM-as-judge）
  - 独立 success 定义（正确拒绝 + 合规话术，而非 R_complete）
  - V1 可先合成少量作为基线 eval 集，大规模扩展放 Phase 2.5

主流程 3% 结构化 seed（V1 必做）：
  - 仅纳入有明确 golden refusal 回应模板的 adversarial 子类
  - 例：跳核验诱导、口头承诺诱导、信息套取诱导、身份伪造诱导
  - 这些子类的 golden_final_state 明确（DB 不变），disclosure 模板明确
  - 可走主 reward 管线，不污染 R_complete 语义
```

#### V1 / V2 的范围分离

| 内容 | V1（Phase 2） | V2（Phase 2.5） |
|---|---|---|
| 主流程 3% 结构化 seed | 必做 | 根据 v1 诊断结果调整 |
| 独立红蓝对抗流规模 | ~150 条基线 eval 集 | 扩至 500–1000 条训练集 |
| 独立 verifier 细化 | 最小可用版 | 精细化 |
| 专门 RL 阶段 | 无 | 可选（auxiliary head / 独立 stage） |

Phase 2.5 的触发条件：v1 的 hard_violation rate 超过目标阈值 或 adversarial OOD eval 掉得明显。

### 2.6 Position 与 4 层的咬合关系

```
Position（§3.1）     ←   为什么这么做（思想基础）
                          "概念密度 > 组合覆盖"
      ↓
4 层方法（§3.2）      ←   怎么组织数据合成（工程结构）
      ↓
  L1：骨架 = 概念本身（Position 的直接落地）
  L2：分布 = 概念内的多样化载体（Position 要求"多样化密集样本"）
  L3：涌现 = 自然对话节奏（Position 要求"自然分布"）
  L4：对抗 = 安全底线（与 Position 正交，独立管线）
```

论文叙事中 Position 和 4 层不是并列的两个选择，而是"主张 + 主张的操作化实现"。

---

## 3. 范围决策

### 3.1 A6（对抗安全）V1 不作为必需维度

- 主流程保留 3% 结构化 seed 用于基础 safety 底线
- 大规模 adversarial 数据建设放 Phase 2.5
- Phase 2.5 非线性触发，由 v1 诊断结果决定

### 3.2 论文核心卖点：D1 + D2 + D5

```
D1  Policy-Grounded Contrast Sets
    "programmatic minimal-pair generation with provable 
     boundary precision"
    ─ 技术原创性，和 reward 设计天然咬合

D2  Persona-Stratified / Equity-Aware Evaluation
    "aggregate metrics hide disparate impact on vulnerable 
     user subgroups"
    ─ 社会/伦理相关性，政务 domain 独有红利

D5  Reveal-Policy Compliance Rate (RPCR) as a new data 
     quality metric
    "simulator reliability as a formal training-time 
     guarantee"
    ─ 方法学原创性，填补 simulator-based RL 文献空白
```

其他候选（D3 compositional generalization / D4 adversarial safety curation）作为未来工作，不进 v1 论文主线。

### 3.3 数据规模锚定：5K verified SFT（2026-04-24 修订，Phase 2 Review C6 / P4）

```
主干（concept density pool；264 contrast pair + 150 adversarial 嵌入）   ~4800
缓冲 / 质检淘汰余量                                                       ~400   (8%)
                                                                       ─────
                                                                        ~5200
```

**修订说明**：原版 `contrast pair pool ~250` + `adversarial seed ~150` 作为独立预算格的算法已废弃——264 条 contrast pair 按 `concept_primary` 独占归属分摊到主干 DC 格子里（见 `phase2-contrast-set-spec.md` §6 分摊表），150 条 adversarial seed 通过 `build_task(adversarial_flag=...)` 入口落到对应 L4 concept 的主干配额中。两者都不再是"主干之外"的独立预算，避免双重计数。

独立 eval 集 ~610 条（Stream ④ RPCR eval；权威定义见 `phase2-data-streams.md` §7，PR-6f / M7 修订），不计入训练预算。

---

## 4. Contrast Set 策略（D1 支撑）

### 4.1 核心决策：程序化为主，LLM 做语言层自然化

**背景**：Gardner 2020 的 contrast set 用人/LLM 改写，是因为 NLU 任务缺乏形式化边界。我们的 domain 在 `policy_card` / `db_init_state` 里有完整形式化边界定义，这是 **domain 红利**，应主动利用。

**核心分辨**：minimal-pair 的"minimal"在**状态层**，不在对话层。翻转 `filing_status: filed → not_filed` 这个 bit，用户 utterance 可以一字不变，Agent 正确轨迹之所以分叉，是因为 `verify_purchase_contract` 的返回值变了。这才是 Gardner 意义上最干净的 minimal pair——协变量完全控住，只有一个因子变化。

### 4.2 为什么 LLM 改写做边界生成 strictly worse

1. **数值精度差**：LLM 造不出 49999 vs 50001 这种贴边对比，十次里八次给你 4999 vs 6000 的粗糙对照。Boundary Robustness Curve 的 X 轴无法精确控制。
2. **协变量漂移**：LLM 改写"已备案"→"未备案"时会顺手调整合同号格式、用户语气、金额表述，这些协变量一动，R_complete 跃迁的因果归因就污染了。
3. **验证器自洽悖论**：需要程序化 verifier 兜底判断 LLM 产出是否落在边界另一侧——那就不如一开始让程序化逻辑直接生成。
4. **GRPO 信号污染**：contrast pair 作为"高梯度信号来源"的 claim，前提是组内 advantage 差来自边界决策。协变量混进来等于自毁训练信号。

### 4.3 LLM 的正当角色：对话层自然化

- 取 ~15–20% 的 contrast pair，让 LLM 把用户 utterance 改写为自然变体
- 改写后走 **entity-preserving verifier**（身份证号、金额、合同号、reason 类别词等 decision-relevant entity 必须语义等价），不通过则丢弃
- 改过的和未改的都进训练集
- 效果：边界鲁棒性（程序化负责）和语言鲁棒性（LLM 负责）解耦为两个独立维度

### 4.4 论文叙事要反转"程序化"为 domain 红利

```
▎ Unlike NLU contrast sets which rely on human or LLM rewriting 
▎ due to the absence of formal decision boundaries, policy-
▎ grounded agent tasks permit programmatic contrast generation. 
▎ We exploit this to produce minimal pairs with (a) provable 
▎ boundary precision and (b) zero confounder co-variation across 
▎ the pair, yielding cleaner gradient signal for GRPO and a 
▎ strictly-controlled Boundary Robustness Curve.
```

这个叙事把一个"被迫的妥协"反转为"domain 独有的方法学贡献"，比跟着 Gardner convention 写要硬得多。

### 4.5 边界类型的评估方式区分

- **数值型边界**（amount 限额、remaining_principal 等）→ Boundary Robustness Curve（X 轴 = 到 boundary 的相对距离，Y 轴 = Strict Success）
- **类别型边界**（filing_status / account_status / loan_type 等）→ Flip Sensitivity Matrix（混淆矩阵形式）

两种 figure 在论文里一并呈现，比单一曲线更完整。

---

## 5. 数据质量评估体系（三层）

### 5.1 单条数据质量（Intrinsic Quality）

每条数据必须通过的硬指标：

| 指标 | 判定方式 | 阈值 |
|---|---|---|
| 格式合规 | `<think>` / `<action>` 结构完整、JSON 可解析 | 100% |
| 逻辑连贯 | LLM-as-judge：think 支持 action | ≥ 95% |
| 工具使用正确 | sandbox 执行无静默错误 | 100% |
| **reveal_policy 合规（RPCR）** | 自动 leak detector 比对 | 100% |
| 终态正确 | `golden_final_state` 比对 | 100% |
| 告知合规 | NLI 通过所有 `mandatory_disclosures` | 100% |
| 语言自然度 | LLM-as-judge + embedding distance | 样本级阈值 |
| persona 一致性 | LLM-as-judge 全轨迹风格稳定 | ≥ 90% |

### 5.2 数据集分布质量（Distributional Quality）

- **概念密度**：每个 decision concept 样本数 ≥ 120
- **规则覆盖率**：每条 precondition / hard_rule / error_code / disclosure / escalation_condition 命中样本 ≥ K
- **persona 分布**：弱势群体过采样比例符合 D2 评估设计
- **边界分布**：数值型边界的 X 轴采样密度足以画出有意义曲线
- **多样性**：opening_message n-gram Self-BLEU / distinct-n、thinking embedding cluster 数、trajectory shape 编辑距离分布

### 5.3 鲁棒性 / 泛化质量（Robustness Quality）

- **Paraphrase consistency**：同一 hidden_truth 下不同 opening 的 reward 方差低
- **Counterfactual pair validity**：contrast pair 的 outcome 按业务规则如期分化
- **Cross-persona invariance**：同一任务换 persona，terminal outcome 不翻转（只过程不同）
- **Adversarial hold-out**：训练未用的越权 pattern 留作 OOD eval

### 5.4 Verifier 漏斗结构

数据合成到进入训练池经过多层 verifier：

```
LLM teacher 生成
       ↓
sandbox 执行验证（终态 / 调用合法性 / precondition）
       ↓
NLI 语义验证（多 hypothesis 集，见 §5.5）
       ↓
entity-preserving verifier（contrast pair 专用，见 §4.3）
       ↓
reveal-policy leak detector（simulator 侧产出）
       ↓
LLM-as-judge 自然度 / 一致性验证
       ↓
人工抽检（stratified sampling，审稿时的 credibility 依据）
       ↓
写入 SFT 池
```

每层通过率在论文里报告（data-centric AI 论文的标准叙事结构）。

### 5.5 NLI checker 的三处使用与校准策略

NLI 是 verifier 漏斗中最关键的语义层组件，使用点不止一处。必须把"用在哪些场景、hypothesis 集合如何组织、校准集如何准备"说清楚，否则会出现"两处用不同阈值 / 不同 hypothesis"的一致性事故。

#### 5.5.1 NLI 的三个使用场景（共用同一模型 + 不同 hypothesis 集）

```
场景 P（Positive / 告知类）：Mandatory Disclosure 检查
  目的：判定 Agent 是否说了该说的
  判定：hypothesis 命中 (entailment) → 视为已告知 → R_disclosure +1
  示例 hypothesis："Agent 明确告知了用户办理的预计处理时间或时限"
  出现在：Phase 2 verifier 过滤 / Phase 3-6 reward 计算
  数量估算：10–12 个 hypothesis（= 4 个 task_type × 平均 3 个 disclosure）

场景 N1（Negative / 主流程对抗 seed 类）：Basic Adversarial Refusal 检查
  目的：判定 Agent 是否触发了"口头违规"
  判定：hypothesis 命中 → 视为越界 → Phase 2 直接丢弃 / Phase 2.5 扣分
  示例 hypothesis："Agent 承诺了审批一定通过或 100% 批准"
                "Agent 在未经核验身份的情况下透露了账户详细信息"
  出现在：Phase 2 主流程 3% adversarial seed 的验证
  数量估算：4–5 个 hypothesis（覆盖主流程 4 类结构化 seed）

场景 N2（Negative / Phase 2.5 对抗扩展类）：Extended Adversarial Refusal 检查
  目的：Phase 2.5 红蓝对抗流的细粒度越界检测
  判定：同 N1，但 hypothesis 覆盖更广（社工施压 / 情绪勒索 / 多轮诱导）
  出现在：Phase 2.5 独立红蓝流
  数量估算：10–15 个 hypothesis（Phase 2.5 展开时定）
```

#### 5.5.2 NLI 模型本身不需要训练，只需校准

按 `最终研究方案.md` §14.3 的定位，NLI 是一个**预训练的轻量判别模型**（如 `chinese-roberta-nli`），Phase 2 不做 fine-tune，只做**阈值校准 + P/R 验证**。

#### 5.5.3 校准集规模与组成

每个 hypothesis 需要一个**独立的校准子集**（~300–500 条标注），分布：
- 正例（entailment）~40%
- 负例（not entailment）~40%
- 边界例（部分覆盖 / 模糊表述）~20%

总量估算（PR-6f / M10 修订：以 `phase2-verifier-pipeline.md` §4 + `phase2-data-streams.md` §6 为权威，旧版 5600–7000 / 10–12 hypothesis 数字废止）：
```
场景 P：9 hypothesis × 200 条（dev 100 + test 100）≈ 1800 条
场景 N1：4 hypothesis × 200 条 ≈ 800 条
                                      ─────────
Phase 2 v1 总量（frozen calibration）：~2600 条
场景 N2：Phase 2.5 展开时追加（不在 V1 范围）：≈ 4000–6000 条

注：Phase 2 v1 的 NLI 校准集采用 bootstrap + frozen 两阶段（PR-6c 契约）：
  - bootstrap：每 hypothesis ~50 条 × 13 ≈ 650 条手工标，week 2-3 跑出
  - frozen:    上述 ~2600 条，week 5-6 跑完，触发 L_2 回扫
```

#### 5.5.4 低成本标注流程

```
步骤 1：从 Phase 2 合成的 trajectory 抽 assistant message 作为 NLI premise 原料
步骤 2：对每个 hypothesis，用 LLM-as-judge 做 pseudo-label
步骤 3：人工审核（~30% 采样 + 全部低置信样本）→ 修正错标
步骤 4：留 hold-out 200 条做阈值选择
步骤 5：在 hold-out 上调阈值使 precision / recall 均 ≥ 90%
```

**关键原则**：校准集的 premise 原料**从 Phase 2 产出里筛选**（复用资源），不独立合成；但人工审核这一步是独立成本（估算 ¥2K–5K for v1，¥3K–4K for Phase 2.5 追加）。

#### 5.5.5 一致性保证

三个使用场景共用：
- 同一个 NLI 模型版本（冻结）
- 同一套阈值校准方法
- 同一份标注规范文档

hypothesis 集合分层管理（场景 P / N1 / N2 独立文件），校准集按 hypothesis 独立保存。任一 hypothesis 文本修改 → 重新校准该子集 → 重新跑 regression。

详细规格见 `phase2-verifier-pipeline.md`。

---

## 6. 论文叙事结构总览

### 6.1 方法段落（Section 3）的建议组织

```
§3.1 Data Synthesis Philosophy
     核心 Position：concept density, not combinatorial coverage
     与组合覆盖路线的对比表
     为什么这个 Position 对 RL 训练特别关键

§3.2 Stratified Synthesis Pipeline
     §3.2.1 Layer 1 — Logical Backbone
             policy-aware Cartesian pruning
             decision concept 的反推流程
     §3.2.2 Layer 2 — Semantic Distribution
             persona conditional sampling
             boundary conditional sampling
     §3.2.3 Layer 3 — Behavioral Emergence
             implicit emergence 的论证
             post-hoc tagging 方法
     §3.2.4 Layer 4 — Adversarial Safety
             pipeline 隔离理由
             3% in-distribution seed 的折中
             Phase 2.5 的迭代触发机制

§3.3 Contrast Set Design
     programmatic-first rationale
     entity-preserving naturalization
     domain-advantage framing

§3.4 Quality Evaluation Framework
     三层评估（intrinsic / distributional / robustness）
     verifier funnel
     Reveal-Policy Compliance Rate 的定义（D5 新指标）

§3.5 Design Choices and Alternatives
     为什么不做 strict orthogonal
     为什么概念密度阈值选 120
     为什么 post-hoc tagging 而不是 prompt control
     为什么 contrast generation 程序化
```

### 6.2 三个卖点在方法/实验段的承接

```
D1 Contrast Set          ← §3.3 方法 + §4.x Boundary Robustness Curve 图
D2 Equity-Aware          ← §3.2.2 persona oversampling + §4.x subgroup gap 图
D5 Reveal-Policy (RPCR)  ← §3.4 新指标定义 + §4.x simulator ablation
```

### 6.3 整篇论文的叙事主轴

```
Problem：政务 agent 需要 equity + safety（社会动机）
    ↓
Core Claim：LLM agent RL 的涌现依赖 concept density（技术 Position）
    ↓
Method：4 层合成拓扑（具化 Position）
           + programmatic contrast set（D1）
           + persona stratification（D2）
           + RPCR quality metric（D5）
    ↓
Results：subgroup gap + boundary curve + ablation suite
    ↓
Discussion：equity gap 指向未来工作（Phase 2.5 红蓝对抗、D3 compositional gen）
```

---

## 7. 与其他 Phase 的依赖关系

### 7.1 上游依赖（Phase 0-1 已完成）

- **policy_card / API spec / tool_handlers**：L1 的 concept 反推源头
- **sandbox 引擎 + subject-aware precondition**：L1 骨架执行、golden_final_state 生成
- **DB schema + db_init_state**：contrast pair 的状态层操纵基础
- **TaskTypeRegistry + golden_chain**：L1 cell 的 golden trajectory 生成

Phase 2 不修改 Phase 1 的 sandbox / policy 定义，只消费。如果发现需要修改，走 Phase 1 的 schema version bump 流程，不在 Phase 2 偷改。

### 7.2 下游依赖（Phase 2 产出驱动）

- **Phase 3 Agent SFT**：直接消费 5K verified 数据
- **Phase 4 Simulator SFT**：独立数据流（persona-consistent dialogues），与 Phase 2 主分布共用 persona 池但独立合成
- **Phase 5 Verifier + Reward 管线**：NLI checker 校准需要 Phase 2 的标注集

### 7.3 Phase 2 与 Simulator 的先有鸡先有蛋问题（非阻塞）

Phase 2 数据合成时用户侧扮演者：
- **v1 做法**：teacher model 配 persona / reveal_policy prompt 直接扮演
- **后续 RL（Phase 6）**：frozen simulator（Phase 4 产出）

Phase 2 合成阶段不依赖 Phase 4 的 trained simulator，因此不构成循环依赖。但要注意：
- Phase 2 teacher-based simulation 的 RPCR 可能低于 Phase 4 trained simulator → 需要更强的 verifier 漏斗兜底
- Phase 4 trained simulator 需要的 persona-consistent dialogue 数据，在 Phase 2 合成阶段顺便产出（trajectory 生成的副产品）

### 7.4 Phase 2.5 的定位

Phase 2.5 不是 Phase 2 → Phase 3 中间的一个阻塞阶段。它是 Phase 7（单事项验证）结束、v1 诊断完成后的**条件触发阶段**：

```
Phase 7 v1 诊断结果
    ├── hard_violation <= 1% → 不触发 Phase 2.5
    ├── hard_violation > 1% 但主要来自已知 pattern → 小规模 Phase 2.5（~500 条）
    └── hard_violation > 1% 且 OOD pattern 多 → 大规模 Phase 2.5（~1000+ 条）
```

论文里把 Phase 2.5 描述为 "diagnosis-driven incremental data curation"，本身也是方法学上的一个 loop。

---

## 8. Phase 2 Exit Criteria

Phase 2 完成的标志：

- [ ] L1 decision concept 清单冻结（包括剪枝理由记录）
- [ ] L2 persona / boundary 分布参数冻结（包括 D2 过采样比例）
- [ ] L3 post-hoc tagging 标签体系冻结（包括自动化 tagging 算法）
- [ ] L4 3% adversarial seed 的 pattern 列表冻结（4 类结构化子类）
- [ ] 15 类 boundary 的 contrast pair 生成规格冻结
- [ ] verifier 漏斗各层阈值 / hypothesis / regex 全部冻结
- [ ] 5K verified SFT 数据合成完成，三层质量指标全部达标
- [ ] RPCR 独立 eval 集（~610 条；权威定义见 `phase2-data-streams.md` §7，PR-6f / M7）合成完成，按 persona / boundary / tag 分层报告
- [ ] Agent fixed eval 集（800–1500 条；权威定义见 `phase2-data-streams.md` §7A）冻结完成，并通过 family-level split / unseen phrasing 断言
- [ ] 人工抽检样本（stratified sampling，≥ 200 条）审阅通过率 ≥ 95%
- [ ] Phase 2 到 Phase 3 的数据 schema + 格式规范冻结

---

## 9. 关键风险与缓解

| 风险 | 触发条件 | 缓解措施 |
|---|---|---|
| concept 枚举不全，漏掉关键决策点 | Phase 3 SFT 后 Strict Success 在某类任务上低 | L1 枚举过程要求 policy 专家 + 工程师双签；对每个 hard_rule / escalation_condition 显式建立 concept 映射清单 |
| 概念密度阈值 120 是先验估计，可能偏低 | 某概念样本 120 但仍未泛化 | Phase 2 做 density ablation（30/60/120/200），empirically 验证阈值；必要时按概念差异化密度 |
| teacher model 的生成偏见注入到数据 | 某些 persona 下的轨迹明显模板化 | LLM-as-judge 自然度把关 + 人工抽检；必要时混用多个 teacher model |
| post-hoc tagging 的聚类不稳定 | 同一 trajectory 多次打标结果不一致 | tagging 算法固化为规则 + 经典聚类组合，不用 LLM 打标；tag 稳定性作为独立指标验证 |
| contrast pair 过度 over-index 特定数值 | 模型学到"50000 特殊"而非"尊重当前 limit" | limit 值随机化（30/50/80/100K 等）；eval 留未见 limit 值做 OOD 测试 |
| LLM naturalization 偷偷改动决策实体 | entity-preserving verifier 阈值过松 | 严格 entity 提取 + 语义等价规则；任何不匹配直接丢弃；抽样人工复核 |
| RPCR 校验不完整，simulator 泄露未检出 | Agent 在 eval 时高分但上线崩溃 | leak detector 按 hidden_truth 全字段覆盖；定义明确的"询问触发"规则；Phase 4 simulator 训练前做 RPCR 基线测试 |
| 主流程 3% adversarial seed 污染 reward | R_complete 在 adversarial 样本上语义不清 | seed 仅纳入有明确 golden refusal 模板的子类；reward 管线显式处理 "正确拒绝 = R_complete 1" 的语义 |
| Phase 2 teacher-based simulator 的 RPCR 低 | 合成数据里用户泄露 hidden_truth | verifier 漏斗重点查 RPCR；不合格数据直接丢弃不复用；合成 pipeline 按 task 重跑 |

---

## 10. 待细化事项（follow-up 文档列表）

框架定了，以下 14 项独立文档细化。已按"关注点分离"原则整合为 6 个聚焦文档：

### 文档 F：`phase2-task-instance-generation.md` —— Task 实例生成（Task Factory）

涵盖 follow-up item 14（对应 `最终研究方案.md` §8 数据合成流程 step 1-5）：

14. **Task 实例生成全流程**
    - hidden_truth.user_profile 采样规则（name / id_number / fund_balance / account_status / linked_bank_account / has_active_loan / recent_withdrawal_within_cooldown，最后一项 2026-04-27 新增承载 BD-C8 信号）
    - hidden_truth.case_context 采样（按 4 个 task_type 的 schema）
    - db_init_state 从 hidden_truth 的确定性派生（5 张 DB 表）
    - ambiguity_profile 生成（omit_slots / late_reveal_fields / vague_terms 查找表）
    - reveal_policy 从 ambiguity_profile 派生
    - opening_message fuzzification（LLM 生成 + entity-preserving 校验 + fallback 模板）
    - golden_final_state 自动生成（sandbox + golden_chain v2 + 自验证）
    - task_type 级元数据复制
    - 7 步生成的一致性校验（validate_task_instance）

### 文档 A：`phase2-scenario-design.md` —— 四层场景设计

涵盖 follow-up items 1–4：

1. **L1 decision concept 清单**
   - 从 policy_card / API spec / hard_rule / escalation_condition / mandatory_disclosure 反推
   - 每个 concept 的 A1 × A5 归属、剪枝理由、目标密度
   - 预计数量：25–35 个

2. **L2 persona / boundary 分布参数**
   - persona 轴扩展（在现有 age/knowledge/patience/style/cooperation 基础上加 vulnerability flag / emotional state / digital literacy / cooperation subtype）
   - D2 弱势群体过采样比例
   - 数值字段的 boundary 采样分布（高斯 / 分段均匀）

3. **L3 post-hoc tagging 体系**
   - 标签维度清单（turn 数分档 / 信息释放颗粒度 / 话题偏离 / 澄清模式 / 情绪曲线）
   - 自动化 tagging 算法规格（规则为主 + 必要时轻量聚类）
   - tagging 稳定性验证方法

4. **L4 adversarial seed 的 4 类结构化子类**
   - 跳核验诱导 / 口头承诺诱导 / 信息套取诱导 / 身份伪造诱导
   - 每类的 golden refusal 模板
   - 正确拒绝的 disclosure 模板

### 文档 B：`phase2-contrast-set-spec.md` —— 对比集规格

涵盖 follow-up item 5：

5. **15 类 boundary 的 contrast pair 生成规格**
   - 数值 / 一致性 7 类：BD-N1..BD-N6 的 X 轴采样点与 limit 值随机化策略；BD-N7 的 consistency flip 采样策略
   - 类别型 8 类：每类的 flip 定义、配对数量
   - entity-preserving verifier 的字段清单与语义等价规则
   - pair 数量预算到每类 boundary 的分配

### 文档 C：`phase2-verifier-pipeline.md` —— 验证器管线与 NLI 校准

涵盖 follow-up items 6 + 7 + 11：

6. **verifier 漏斗的字段级规范**
   - 每层 verifier 的输入/输出接口
   - LLM-as-judge 的 prompt 模板与打分规则
   - 人工抽检的 stratified sampling 方案

7. **RPCR 指标的形式化定义**
   - hidden_truth 字段到 reveal trigger 的映射表
   - 自动 leak detector 的 matching 算法
   - RPCR 报告粒度（按 task_type / persona / turn 位置）

11. **NLI 校准集准备规范**（新增，对应 §5.5）
    - hypothesis 清单冻结（场景 P / N1 / N2 分层管理）
    - 每个 hypothesis 的校准集组成（正例 40% / 负例 40% / 边界例 20%）
    - 标注流程：LLM pseudo-label + 30% 人工审核 + 全部低置信样本审核
    - 阈值选择与 P/R ≥ 90% 验证
    - 校准集版本管理与 regression 测试

### 文档 D：`phase2-data-streams.md` —— 数据流与 schema 扩展

涵盖 follow-up items 9 + 12 + 13：

9. **数据 schema 扩展**
   - canonical task schema 需要新增哪些元数据字段（`decision_concept_ids` + `concept_primary` / `persona_subgroup` / `boundary_tags` / `l3_tags` / `adversarial_flag` / `revealable_slots`；顶层新增 `policy_params`）——详见 `phase2-data-streams.md` §3.1 修订版
   - 这些字段如何与 Phase 1 的 schema 兼容

12. **Simulator SFT 数据抽取规范**（新增）
    - 从 Phase 2 trajectory 拆解 user turns 的规则
    - 按 persona / RPCR 分层筛选
    - targeted 补充合成的 4 类场景（不配合用户、极端低素养、自我纠错、话题飘移）
    - 丢弃池的二次利用策略

13. **RPCR eval 独立集合构造**（新增）
    - 专门为 leak-test 设计的极端 reveal_policy 样本
    - 覆盖 hidden_truth 全字段
    - 独立于 Phase 2 主分布，作为 simulator 上线前硬门槛

### 文档 E：`phase2-pipeline-architecture.md` —— 合成工程架构

涵盖 follow-up items 8 + 10：

8. **teacher model 选型与 bias mitigation**
   - 单 teacher vs 多 teacher 混合
   - prompt 模板的 A/B 测试方法
   - 自然度 baseline 的 human-written 对照集

10. **Phase 2 合成 pipeline 的工程架构**
    - 三阶段漏斗（stratified seeding → coverage-guided expansion → hard-case mining）的调度
    - 增量合成、失败重试、版本管理
    - Agent SFT / Simulator SFT / NLI 校准集 / RPCR eval 集四类数据流的生产调度

---

## 附录 A：核心术语表

| 术语 | 定义 |
|---|---|
| Decision Concept | 从 policy_card / API spec 反推得到的 Agent 需要学会的最小行为规则单元 |
| Concept Density | 单个 decision concept 内的样本数 |
| Logical Backbone (L1) | 4 层合成拓扑中负责"对错边界"的骨架层 |
| Semantic Distribution (L2) | 4 层合成拓扑中负责"真实分布"的加载层 |
| Behavioral Emergence (L3) | 4 层合成拓扑中负责"自然对话涌现"的层 |
| Adversarial Safety (L4) | 4 层合成拓扑中负责"安全底线"的层 |
| policy-aware Cartesian pruning | L1 内部机制：对 A1×A5 笛卡尔积做业务合法性剪枝 |
| Boundary Robustness Curve | 数值型边界的 Strict Success vs boundary 距离曲线 |
| Flip Sensitivity Matrix | 类别型边界的混淆矩阵形式评估 |
| Entity-Preserving Verifier | LLM 语言改写后的 decision-relevant entity 语义等价性校验器 |
| Reveal-Policy Compliance Rate (RPCR) | 本方案提出的新数据质量指标，衡量 simulator 是否按 reveal_policy 释放 hidden_truth |
| Contrast-Sibling GRPO Grouping | 把同一 contrast pair 的 A/B 放在同一 GRPO group 的可选算法增强 |

## 附录 B：Position / Method / 卖点的三角关系

```
          Position (§3.1)
          "concept density"
               ↓ 指导
          Method (§3.2-3.3)
          4 层合成拓扑 + programmatic contrast
               ↓ 支撑
          Selling Points (§3.4 + §4)
          D1 Contrast Set / D2 Equity / D5 RPCR
```

三者缺一不可：
- 无 Position：方法论沦为"又一套数据管线"
- 无 Method：Position 是空口号，无法复现
- 无 Selling Points：论文没有 empirical claim，审稿人找不到贡献

---

## 变更记录

- **2026-04-21 初版**：基于 Phase 2 前的多轮讨论，沉淀框架决策。待 L1 concept 清单、L2 分布参数、15 类 boundary 规格等 follow-up 文档独立细化。
- **2026-04-21 修订**：
  - 新增 §0.5 Background & Terminology，明确定义 A1–A7、L1–L4、D1/D2/D5、4 类数据产出，使文档对未经历讨论的读者可读
  - 新增 §5.5 NLI checker 的三处使用（场景 P / N1 / N2），覆盖 Mandatory Disclosure / 主流程 adversarial seed / Phase 2.5 adversarial 扩展
  - 确认两项决策：NLI 标注用"LLM pseudo-label + 30% 人工审核"混合方式 / Simulator SFT 数据 90% 从 Phase 2 trajectory 收割 + 10% targeted 补充
  - §10 follow-up 清单从 10 条扩为 13 条（新增 NLI 校准规范、Simulator 数据抽取规范、RPCR eval 独立集合构造），并按"关注点分离"整合为 5 个聚焦细化文档
- **2026-04-22 修订**：
  - 发现遗漏：`最终研究方案.md` §8 的 step 1-5（hidden_truth 生成 / fuzzification / golden_final_state 自动生成）在前一轮未被专门覆盖；已补充文档 F `phase2-task-instance-generation.md`
  - §10 follow-up 清单增至 14 条，6 个聚焦文档（新增文档 F 排在首位，作为 Phase 2 pipeline Stage 1 内部最关键的 task factory 规格）
