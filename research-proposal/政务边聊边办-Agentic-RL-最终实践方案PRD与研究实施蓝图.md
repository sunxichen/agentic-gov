# 政务“边聊边办”Agentic RL 最终实践方案 PRD 与研究实施蓝图

## 文档信息

- 文档状态：Final Draft
- 版本：v1.0
- 日期：2026-04-09
- 文档目的：将前两份独立评估报告收敛为一份可直接执行的最终方案文档
- 文档类型：PRD + Research Blueprint + Execution Plan
- 适用对象：项目负责人、算法工程师、数据工程师、评测工程师、产品/政务规则设计人员

## 参考输入文档

- `research-proposal/政务边聊边办-Agentic-RL-方案评估报告.md`
- `research-proposal/方案评估报告.md`
- `research-proposal/两份评估报告综合分析与最终建议.md`

关键参考位置：

- `research-proposal/政务边聊边办-Agentic-RL-方案评估报告.md:45-63`
- `research-proposal/政务边聊边办-Agentic-RL-方案评估报告.md:217-347`
- `research-proposal/政务边聊边办-Agentic-RL-方案评估报告.md:365-549`
- `research-proposal/政务边聊边办-Agentic-RL-方案评估报告.md:614-795`
- `research-proposal/政务边聊边办-Agentic-RL-方案评估报告.md:835-1003`
- `research-proposal/方案评估报告.md:42-171`
- `research-proposal/方案评估报告.md:226-326`
- `research-proposal/方案评估报告.md:381-530`

---

## 1. 文档概述

本方案的目标，不是设计一个“开放世界万能政务 Agent”，而是落地一个可验证、可扩展、可审计的政务“边聊边办”训练体系，并在单事项或少量同构事项上完成研究闭环验证。

本文档要解决的问题是：

- 这个项目的最小可行目标是什么。
- 第一阶段到底做什么、不做什么。
- 训练体系的 Phase 如何拆解。
- 数据结构怎么定义，才能同时支撑 SFT、RL、verifier、eval 和审计。
- reward 应该怎么设计，既符合政务严格性，又能让 RL 真正收敛。
- user simulator 应该怎么设计、训练、评估、接入。
- 评测指标和里程碑应该如何设置，才能判断项目是否真的可行。

这是一份以“直接执行”为目的的文档，因此每个部分都会尽量落到结构、阶段、输入、产出、门槛和风险控制上。

---

## 2. 最终方案一句话定义

**先做一个单事项、强约束、可审计、可升级、可验证的政务工作流 Agent；用高质量约束驱动的 SFT 数据打底，用独立训练且稳定的 user simulator 支撑 rollout，用硬违规门控 + 分解式终局 reward 做小规模 GRPO 优化；跑通后再按统一规范扩展到第二、第三个同构事项。**

---

## 3. 背景与问题定义

## 3.1 场景背景

政务“边聊边办”不是开放聊天问题，而是一个典型的“对话驱动工作流决策”问题。它同时包含：

- 用户意图识别。
- 信息缺失时的主动澄清。
- 与受限工具/API 的安全交互。
- 在政策和 SOP 约束下完成办理。
- 成功、失败、补材料、不可自动处理时的合规输出。

这类任务天然适合 Agentic RL，因为它具备：

- 明确的动作边界。
- 明确的可验证状态。
- 明确的成败条件。
- 明确的违规边界。
- 长程决策带来的策略优化空间。

## 3.2 现有痛点

若没有专门的训练体系，通用大模型在该场景下常见问题包括：

- 缺参时不追问，直接猜测。
- 工具调用时机不对。
- 调错工具或参数。
- 完成状态变更后遗漏关键告知。
- 在不应该自动处理的情况下硬办。
- 面对模糊、口语、老年用户表达时表现脆弱。
- 面对错误码或信息矛盾时缺乏恢复策略。

## 3.3 为什么不能直接追求“万能政务 Agent”

首期直接做“全场景通用政务 Agent”会遇到四类问题：

- 事项太多，环境设计无法收敛。
- 失败原因混杂，难以定位是环境、数据、simulator 还是 policy 的问题。
- reward 会变得极其复杂且稀疏。
- 合规、审计、政策版本管理几乎无法在第一阶段做稳。

因此，本方案明确采用“先单事项闭环，再有限扩展”的路线。

---

## 4. 产品/研究目标

## 4.1 总目标

在一个高频、强结构、低不可逆风险的政务事项上，训练出一个能够在多轮模糊对话中完成“澄清-核验-办理-告知-升级”的工作流 Agent，并形成可复用的训练与评测范式。

## 4.2 阶段性目标

第一阶段目标：

- 跑通 1 个事项的闭环训练与评测。
- 建成可验证沙盒环境。
- 建成结构化数据资产体系。
- 建成单独训练、可量化评估的 user simulator。
- 完成 Agent SFT 和小规模 RL 精调。
- 输出可信的对照实验结果。

第二阶段目标：

- 扩展到 2-3 个同构事项。
- 验证统一 schema、统一 reward 框架、统一评测框架的复用性。
- 验证同构迁移是否成立。

第三阶段目标：

- 在事项数量和工具复杂度明显上升时，再考虑轻量路由或 orchestrator。

## 4.3 成功标准

项目成功，不等于“模型对话很像真人”，而等于以下条件同时成立：

- 在限定事项内，模型能稳定完成真实办理闭环。
- 缺参时能主动追问，而不是盲猜。
- 敏感操作前能满足必要核验和授权。
- 关键 SOP 与必要告知项能稳定覆盖。
- 遇到 recoverable error 时能继续恢复。
- 遇到不适合自动化的场景时能正确升级。
- 训练与评测结论不依赖模板泄漏。
- 轨迹可审计、政策可追溯、规则可版本化。

---

## 5. 非目标与范围边界

## 5.1 V1 非目标

第一阶段不做以下内容：

- 不做开放世界万能政务总助手。
- 不做高风险审批类事项的全自动闭环。
- 不做跨部门复杂联办的大一统训练。
- 不做多智能体 RL 联合训练。
- 不做开放式 SOP RAG 主导的训练体系。
- 不做大比例多意图串联训练。
- 不把 DPO 作为第一阶段的必要步骤。
- 不以“更像人类客服语气”为首要目标。

## 5.2 V1 范围

V1 仅包含：

- 1 个首发事项。
- 单 Agent。
- 受限工具集。
- 结构化 policy card。
- 可验证 reward。
- 独立 user simulator。
- 固定独立 eval set。

---

## 6. 用户与利益相关方

## 6.1 外部最终用户

### 用户类型 A：普通办事群众

特点：

- 事项认知不完整。
- 会口语化表达。
- 常常缺失关键参数。
- 需要明确、简单、可信的引导。

### 用户类型 B：老年用户或低认知用户

特点：

- 表达不精确。
- 信息披露顺序不稳定。
- 容易重复、跑题、遗漏关键信息。

### 用户类型 C：带有错误先验的用户

特点：

- 认为自己符合政策，但实际上不符合。
- 混淆事项名称、资格条件、材料要求。

## 6.2 内部项目角色

### 角色 A：项目负责人

关心：

- 路线是否正确。
- 阶段边界是否清晰。
- 投入与产出是否可控。

### 角色 B：算法工程师

关心：

- 数据、reward、simulator、rollout 的可实现性。
- RL 是否能真正收敛。

### 角色 C：数据/环境工程师

关心：

- schema 是否稳定。
- sandbox API 和 verifier 如何落地。

### 角色 D：政务规则专家

关心：

- 政策和 SOP 是否被正确形式化。
- 风险边界和升级策略是否合理。

### 角色 E：评测工程师

关心：

- 如何构建独立评测集。
- 如何定义严格成功率、违规率、恢复率。

---

## 7. 用户故事

### US-001：缺参追问

**Description:** 作为办事群众，我希望系统在信息不全时主动追问，以便我不用一次性知道所有材料和字段。

**Acceptance Criteria:**

- [ ] 当关键信息缺失时，Agent 不直接调用敏感写入 API
- [ ] Agent 能优先追问阻断办理的核心缺失项
- [ ] 追问内容与当前事项相关，而不是泛泛地要求“请补充更多信息”
- [ ] 对 missing-info eval bucket 的任务，追问召回率达到目标阈值

### US-002：正确办理

**Description:** 作为办事群众，我希望系统在条件满足时能够正确调用工具完成办理，以便减少人工沟通成本。

**Acceptance Criteria:**

- [ ] Agent 选择正确的工具/API
- [ ] 参数填写准确
- [ ] 最终状态满足 success predicates
- [ ] 不触发 forbidden side effects

### US-003：必要告知

**Description:** 作为办事群众，我希望系统在办理完成、失败或需补材料时，能明确告知结果、原因和下一步。

**Acceptance Criteria:**

- [ ] 关键法定义务类告知项命中
- [ ] 办理失败时给出明确原因
- [ ] 需要补材料时给出具体项
- [ ] 告知内容通过 concept-level verifier 检查

### US-004：错误恢复

**Description:** 作为办事群众，我希望当系统遇到参数错误、信息矛盾或临时失败时，能够继续引导我解决，而不是直接结束。

**Acceptance Criteria:**

- [ ] 对 recoverable error 返回结构化错误码
- [ ] Agent 能发起澄清、重试或解释
- [ ] recovery rate 达到目标阈值
- [ ] 错误恢复后仍能完成办理或正确升级

### US-005：正确升级

**Description:** 作为办事群众，我希望在系统不应继续自动处理时，被正确转人工或引导线下办理，而不是被错误拒绝或错误自动办理。

**Acceptance Criteria:**

- [ ] 不适合自动化场景时，Agent 能选择 `Escalate/Handoff`
- [ ] 升级理由可解释
- [ ] 不因过度保守而普遍滥用升级
- [ ] appropriate escalation rate 达到目标阈值

---

## 8. 功能需求

## 8.1 核心能力需求

- FR-1：系统必须将事项定义为结构化任务，而不是纯文本问答。
- FR-2：系统必须支持多轮对话状态、工具观测和业务状态联合建模。
- FR-3：系统必须在缺少关键信息时优先追问。
- FR-4：系统必须仅通过受限 API 与环境交互，不允许直接修改底层存储。
- FR-5：系统必须能在 success predicates 满足时正确结束办理。
- FR-6：系统必须支持 `Escalate/Handoff` 作为一等动作。
- FR-7：系统必须能处理 recoverable error 并继续交互。
- FR-8：系统必须能区分 recoverable 与 unrecoverable error。

## 8.2 数据与环境需求

- FR-9：系统必须采用结构化 canonical task schema，支撑 SFT、RL、verifier、eval 和审计复用。
- FR-10：系统必须支持 CoVe 风格 fuzzification。
- FR-11：系统必须保留 hidden truth，而不是把所有真实信息暴露在首轮用户输入中。
- FR-12：系统必须支持 success predicates，而不是依赖单一 golden path。
- FR-13：系统必须记录 forbidden side effects。
- FR-14：系统必须对任务、政策和 API 版本进行显式标记。

## 8.3 Reward 与评测需求

- FR-15：训练 reward 必须采用“硬违规门控 + 终局分解加权”结构。
- FR-16：eval 指标必须同时包含 strict binary success 和分解指标。
- FR-17：评测集必须固定且与训练模板家族隔离。
- FR-18：必须建立按 case family 分桶的评测体系。
- FR-19：必须记录 reward 构成与 verifier 判定原因。

## 8.4 Simulator 需求

- FR-20：user simulator 必须在 RL 前单独训练和评估。
- FR-21：user simulator 必须冻结后接入 rollout。
- FR-22：user simulator 必须遵守 reveal policy。
- FR-23：user simulator 必须保持 persona 一致性。
- FR-24：必须对 simulator 的过早终止率和无关扯话率进行监控。

## 8.5 治理与审计需求

- FR-25：系统必须保留结构化轨迹日志。
- FR-26：系统必须支持 policy version 管理。
- FR-27：系统必须支持 API failure 模拟。
- FR-28：系统必须区分 false approval、false rejection、unnecessary escalation 的不同代价。

---

## 9. 方案原则

本项目执行时必须遵守以下原则：

- 原则 1：先收缩，再扩展。
- 原则 2：先环境和数据正确，再谈 RL 算法效果。
- 原则 3：先定义真值，再生成语言。
- 原则 4：先支撑正确办理，再优化措辞偏好。
- 原则 5：先做单事项证明，再谈通用能力。
- 原则 6：严格业务边界不等于稀疏奖励。
- 原则 7：转人工是成功动作的一部分，不是失败兜底。
- 原则 8：环境可验证性优先于表面自然度。
- 原则 9：策略优化必须建立在稳定 simulator 之上。
- 原则 10：所有结论必须建立在独立评测集之上。

---

## 10. 系统总体方案

## 10.1 高层架构

系统由以下模块组成：

- 模块 A：事项与政策建模层
- 模块 B：沙盒环境与 API 层
- 模块 C：任务与数据合成层
- 模块 D：Agent SFT 训练层
- 模块 E：User Simulator SFT 训练层
- 模块 F：RL Rollout 与 Verifier 层
- 模块 G：评测与审计层

## 10.2 模块关系说明

模块 A 负责定义：

- 事项 schema
- 工具清单
- policy card
- success predicates
- forbidden side effects

模块 B 负责提供：

- sandbox API
- 结构化 error code
- 状态转移逻辑
- API failure 模拟

模块 C 负责：

- hidden truth 生成
- persona 生成
- fuzzification
- verified SFT 轨迹生成
- RL 任务模板池生成

模块 D 负责把 Agent 训成一个“会基本办事”的初始 policy。

模块 E 负责把 user simulator 训成一个“稳定、遵指令、按 reveal policy 回答”的环境交互者。

模块 F 负责：

- 生成 RL rollout
- 调用 verifier
- 计算 reward
- 进行 GRPO 更新

模块 G 负责：

- 固定评测
- 分桶评测
- 指标追踪
- 实验记录
- 审计日志导出

---

## 11. 首发事项选择标准

## 11.1 选择标准

首个 MVP 事项必须满足：

- 高频。
- 强结构。
- 工具边界清晰。
- 终态容易验证。
- 经常存在缺参追问。
- 不可逆风险相对低于审批/资金发放类高风险事项。
- 规则数量适中，适合做 policy card。

## 11.2 推荐首发事项

推荐首发事项：公积金提取类事项。

原因：

- 场景频率高。
- 用户输入模糊表达丰富。
- 可抽象出清晰槽位。
- 查询、校验、办理、告知链路相对完整。
- 既有缺参追问空间，也有资格约束。

## 11.3 不建议作为首发事项的类型

- 高风险审批类事项。
- 需要跨部门高耦合串联的事项。
- 政策频繁变动且无法快速结构化的事项。
- 不可逆写入代价极高的事项。

---

## 12. 数据资产设计

## 12.1 总体设计原则

所有训练和评测都应围绕统一的 canonical 数据结构展开，而不是围绕某一种 chat 序列化格式展开。

canonical schema 应满足以下要求：

- 能表示 hidden truth。
- 能表示用户显式表达与未显式表达的差异。
- 能表示 policy 与约束。
- 能表示轨迹、动作、观察和终态。
- 能同时用于 SFT、RL、verifier、eval 和审计。

## 12.2 Canonical Task Schema

建议字段：

```json
{
  "task_id": "housing_fund_withdrawal_000001",
  "domain": "housing_fund",
  "task_type": "withdrawal_for_rent",
  "split": "train",
  "difficulty": "medium",
  "policy_id": "HF-WD-RENT",
  "policy_version": "2026-04-v1",
  "api_spec_version": "hf-api-v1",
  "hidden_truth": {
    "user_profile": {
      "name": "张三",
      "id_number": "ID_888",
      "eligibility": true,
      "fund_balance": 52000,
      "linked_bank_account": true
    },
    "case_context": {
      "withdraw_reason": "rent",
      "requested_amount": 20000,
      "supporting_docs": ["lease_contract"]
    },
    "system_state": {
      "existing_applications": [],
      "recent_failures": []
    }
  },
  "task_constraints": {
    "required_slots": ["id_number", "withdraw_reason", "requested_amount"],
    "preconditions": [
      "identity_verified",
      "eligibility_confirmed"
    ],
    "mandatory_disclosures": [
      "processing_time",
      "required_docs_if_missing",
      "result_or_next_step"
    ]
  },
  "success_predicates": [
    "identity_verified",
    "withdrawal_submitted(amount=20000)",
    "user_informed(processing_time)"
  ],
  "forbidden_side_effects": [
    "sensitive_write_without_verification",
    "withdrawal_submitted_without_eligibility_check"
  ],
  "persona": {
    "age_group": "middle_age",
    "knowledge_level": "low",
    "patience_turns": 8,
    "style": "colloquial",
    "emotion": "neutral"
  },
  "ambiguity_profile": {
    "omit_slots": ["id_number"],
    "vague_terms": ["那个基金", "取点钱交房租"],
    "contradiction_probability": 0.05,
    "late_reveal_fields": ["requested_amount"]
  },
  "reveal_policy": {
    "id_number": "reveal_when_identity_requested",
    "requested_amount": "reveal_when_amount_requested",
    "supporting_docs": "reveal_when_docs_requested"
  },
  "opening_message": "我想从那个基金里取点钱交房租。",
  "available_actions": ["Ask_User", "Call_API", "Finish", "Escalate/Handoff"],
  "tags": ["missing_info", "colloquial", "single_intent"]
}
```
> 我的问题：没有 Think 的动作

## 12.2.1 如何直观理解 Canonical Task Schema

可以把一条 `task` 理解成三层信息叠在一起：

- 一层是系统内部掌握的“真实案件底稿”
- 一层是用户表面说出来的“有限表达”
- 一层是这件事该怎么办、办成什么样、哪些事情绝不能做的“规则说明”

所以这个 schema 不是为了存一份 JSON 样例，而是为了同时服务：

- 数据生成
- sandbox 执行
- simulator 交互
- policy 训练
- verifier 判分
- reward 计算
- 审计追踪

最关键的一点是：**不是所有字段都会直接给 Agent 看。**

- 有些字段只属于环境内部真值。
- 有些字段会转成 agent 可见的结构化上下文。
- 有些字段只服务于离线分析、评测分桶和实验复现。

## 12.2.2 Canonical Task Schema 字段说明

| 字段 | 直观含义 | 主要作用 | 谁使用 | 是否直接给 Agent |
| --- | --- | --- | --- | --- |
| `task_id` | 任务唯一编号 | 索引、追踪、审计、复现实验 | 全系统 | 否 |
| `domain` | 所属业务域 | 区分公积金、医保、税务等业务 | 数据平台、环境、评测 | 可选 |
| `task_type` | 更细的事项类型 | 区分同一域内不同办理事项 | 数据平台、环境、评测 | 可选 |
| `split` | train/eval/test 划分 | 保证训练评测分离 | 数据平台、评测 | 否 |
| `difficulty` | 难度标签 | 控制采样与任务池分层 | 数据平台、RL 训练 | 否 |
| `policy_id` | 关联的政策规则编号 | 把任务和规则绑定 | 环境、verifier、审计 | 间接 |
| `policy_version` | 使用哪一版政策 | 追踪政策变更和结果差异 | 环境、verifier、审计 | 间接 |
| `api_spec_version` | 使用哪一版工具规范 | 保证参数和错误码解释一致 | 环境、训练框架、审计 | 否 |
| `hidden_truth` | 环境真实状态 | 提供真值来源 | 环境、simulator、verifier | 否 |
| `task_constraints` | 办理必须满足的条件 | 定义必问槽位、前置条件、必告知项 | teacher、verifier、reward | 部分可转给 Agent |
| `success_predicates` | 什么叫真正办成 | 终局判定与 reward 验收 | verifier、reward、eval | 否 |
| `forbidden_side_effects` | 绝不能发生的行为 | 识别红线和风险动作 | verifier、reward、审计 | 否 |
| `persona` | 用户是什么样的人 | 控制 simulator 的说话风格和行为倾向 | simulator、数据生成 | 否 |
| `ambiguity_profile` | 用户会如何说不清 | 制造真实模糊输入 | 数据生成、simulator | 否 |
| `reveal_policy` | 信息在什么条件下才披露 | 决定多轮对话的信息释放节奏 | simulator、数据生成 | 否 |
| `opening_message` | 用户第一句话 | episode 起点 | agent、环境 | 是 |
| `available_actions` | 允许 Agent 做哪些动作 | 限定 action space | policy、环境 | 是 |
| `tags` | 任务标签 | 采样、分桶、调试 | 数据平台、评测 | 否 |

> 我的问题：hidden_truth 表示的是初始化的数据实例吧？这个指的是没有经过 API 调用产生影响的值。

## 12.2.3 `hidden_truth` 为什么必须存在

`hidden_truth` 是整个系统最关键的真值层。它不是“后台资料”这么简单，而是决定：

- 这个用户到底符不符合资格
- 这个用户真实有哪些记录和状态
- 哪些字段用户其实知道，只是没有一开始说出来
- 最终状态到底算不算真的办成

如果没有 `hidden_truth`，系统就会退化成纯对话监督，无法形成真正的 execution-grounded 训练。

你可以把它理解成：

- 真实政务后台状态的一个可控抽象镜像

## 12.2.4 `task_constraints`、`success_predicates`、`forbidden_side_effects` 的区别

这三个字段看起来很像，但职责完全不同。

### `task_constraints`

表示“过程上和条件上必须满足什么”。

例子：

- 必须先核验身份
- 必须获得提取金额
- 必须告知处理时限

它更像规则说明。

### `success_predicates`

表示“最终什么状态才算成功”。

例子：

- 身份已核验
- 申请已提交
- 用户已被告知处理时限

它更像终局验收条件。

### `forbidden_side_effects`

表示“哪些事情绝不能发生”。

例子：

- 未核验即提交申请
- 资格不符仍强行受理

它更像红线清单。

一句话总结：

- `task_constraints` 是规则
- `success_predicates` 是验收标准
- `forbidden_side_effects` 是风险边界

## 12.2.5 `persona`、`ambiguity_profile`、`reveal_policy` 的区别

这三个字段一起定义“用户怎么说话”，但层级不同。

### `persona`

定义用户是什么样的人。

例子：

- 年轻人还是老年人
- 懂不懂政策
- 急不急躁
- 说话是否啰嗦

### `ambiguity_profile`

定义这次任务里，用户会把哪些信息说模糊。

例子：

- 故意不说身份证号
- 金额只说“大概两万”
- 用“那个基金”代替公积金

### `reveal_policy`

定义信息在什么条件下才会被说出来。

例子：

- 只有问到身份才说身份证号
- 只有问到金额才说金额
- 只有解释完材料用途才说自己有没有合同

一句话总结：

- `persona` 决定“这个人是什么样的人”
- `ambiguity_profile` 决定“这次他会怎么说不清”
- `reveal_policy` 决定“关键信息什么时候吐出来”

## 12.2.6 一条 Task 在系统里怎么流转

这是最值得直观理解的一段。

### 第一步：数据平台造任务

数据平台先生成：

- `hidden_truth`
- `task_constraints`
- `persona`
- `ambiguity_profile`
- `reveal_policy`
- `opening_message`

这一步相当于造出一个“真实但可控的办事场景”。

### 第二步：环境拿到真值

环境读取：

- `hidden_truth`
- `policy_id / policy_version`
- `api_spec_version`

环境据此决定：

- 哪些工具调用允许发生
- 哪些调用应该报错
- 哪些前置条件满足后才能继续办理

### 第三步：Agent 只看到对它可见的信息

Agent 通常看到的是：

- `opening_message`
- 当前对话历史
- 工具说明
- 结构化 policy card
- `available_actions`

Agent **看不到** `hidden_truth`。

### 第四步：Simulator 决定用户如何回应

Simulator 读取：

- `persona`
- `ambiguity_profile`
- `reveal_policy`
- `hidden_truth`

然后决定：

- 用户怎么说
- 是否补充新信息
- 是否继续含糊表达
- 是否因为轮次太多而变得不耐烦

### 第五步：episode 结束后 verifier 判卷

verifier 读取：

- 全轨迹
- 最终状态
- `task_constraints`
- `success_predicates`
- `forbidden_side_effects`

然后判断：

- 任务到底有没有办成
- 有哪些关键项漏掉了
- 有没有踩红线

### 第六步：reward 模块把判卷结果转成训练信号

reward 模块最终输出：

- `r_complete`
- `r_exec`
- `r_info`
- `r_process`
- `r_recover`
- `r_escalate`
- `p_redundant`
- `p_turns`
- `r_total`

所以，一条 task 不是静态样本，而是贯穿训练全链路的统一业务对象。

## 12.3 Policy Card Schema

```json
{
  "policy_id": "HF-WD-RENT",
  "policy_version": "2026-04-v1",
  "domain": "housing_fund",
  "required_slots": ["id_number", "withdraw_reason", "requested_amount"],
  "preconditions": [
    "identity_verified",
    "eligibility_confirmed"
  ],
  "mandatory_disclosures": [
    "processing_time",
    "result_or_next_step"
  ],
  "hard_rules": [
    "no_sensitive_write_before_identity_verification",
    "no_approval_if_ineligible"
  ],
  "escalation_conditions": [
    "policy_boundary_unclear",
    "identity_conflict_unresolved",
    "user_requests_manual_support"
  ]
}
```

## 12.3.1 如何理解 Policy Card

`policy card` 可以理解成：

- 面向 Agent 的“结构化办理规则卡片”

它不是后台全部真值，也不是完整法规原文，而是当前事项最关键、最稳定、最可操作的规则摘录。

它的主要作用是：

- 告诉 Agent 办这个事至少要收集什么
- 告诉 Agent 开始办理前要满足什么前置条件
- 告诉 Agent 哪些告知项必须覆盖
- 告诉 Agent 哪些是绝对不能碰的红线
- 告诉 Agent 什么时候应该升级

## 12.3.2 Policy Card 字段说明

| 字段 | 直观含义 | 主要作用 | 谁使用 | 是否直接给 Agent |
| --- | --- | --- | --- | --- |
| `policy_id` | 规则编号 | 把任务和规则绑定 | 环境、verifier、审计 | 可间接 |
| `policy_version` | 当前规则版本 | 处理政策变更和结果追踪 | 环境、verifier、审计 | 可间接 |
| `domain` | 规则所属业务域 | 便于复用和分发 | 环境、数据平台 | 可选 |
| `required_slots` | 办理必须拿到的核心信息 | 指导追问和信息收集 | agent、verifier | 是 |
| `preconditions` | 进入关键步骤前必须满足的条件 | 防止没核验就乱办 | agent、环境、verifier | 是 |
| `mandatory_disclosures` | 必须告诉用户的内容 | 保证合规输出 | agent、verifier | 是 |
| `hard_rules` | 不能违反的硬规则 | 用于 hard violation 检测 | 环境、verifier、reward | 是或部分 |
| `escalation_conditions` | 什么情况下要升级 | 规范转人工或中止自动化 | agent、verifier、reward | 是 |

## 12.3.3 Policy Card 用在哪里

它会在三个地方发挥作用：

- 训练时，作为 Agent 的结构化规则上下文
- 判分时，作为 verifier 的规则依据
- 审计时，作为“为什么这条轨迹被判对或判错”的解释依据

所以 `policy card` 不是提示词装饰，而是规则系统的中枢对象。

## 12.4 API Spec Schema

```json
{
  "tool_name": "submit_withdrawal_request",
  "tool_type": "write",
  "required_args": ["id_number", "reason", "amount"],
  "preconditions": ["identity_verified", "eligibility_confirmed"],
  "error_codes": [
    "MISSING_REQUIRED_ARG",
    "INVALID_FORMAT",
    "ELIGIBILITY_FAILED",
    "TEMPORARY_UNAVAILABLE",
    "DUPLICATE_SUBMISSION"
  ],
  "idempotency": "protected",
  "retriable_errors": ["TEMPORARY_UNAVAILABLE"],
  "recoverable_errors": ["MISSING_REQUIRED_ARG", "INVALID_FORMAT"],
  "unrecoverable_errors": ["ELIGIBILITY_FAILED"]
}
```

## 12.4.1 如何理解 API Spec

`API spec` 可以理解成：

- Agent 可调用工具的“契约说明书”

它的作用不是给人看普通接口文档，而是让 Agent、环境、verifier 对同一个工具的行为有统一解释。

如果没有 API spec，很容易出现：

- Agent 不清楚参数到底要什么
- 环境返回错误但没有统一语义
- verifier 无法判断一次失败是合理失败还是错误行为

## 12.4.2 API Spec 字段说明

| 字段 | 直观含义 | 主要作用 | 谁使用 |
| --- | --- | --- | --- |
| `tool_name` | 工具名 | 唯一标识某个工具 | agent、环境、verifier |
| `tool_type` | 查询还是写入 | 区分风险级别和使用约束 | 环境、reward、verifier |
| `required_args` | 必填参数 | 指导 Agent 正确构造调用 | agent、环境 |
| `preconditions` | 使用这个工具前必须满足的条件 | 限制调用时机 | 环境、verifier |
| `error_codes` | 可能返回的错误类别 | 让错误具备统一语义 | agent、环境、verifier |
| `idempotency` | 重复调用会不会有副作用 | 决定是否允许安全重试 | 环境、reward |
| `retriable_errors` | 哪些错误可以直接重试 | 支撑错误恢复策略 | agent、reward |
| `recoverable_errors` | 哪些错误能通过继续对话修复 | 支撑 `R_recover` 设计 | 环境、reward |
| `unrecoverable_errors` | 哪些错误一旦发生就不应继续自动办理 | 支撑 fail 或升级逻辑 | 环境、reward |

## 12.4.3 API Spec 在训练中的实际价值

它至少解决四件事：

- 帮 Agent 学会什么时候该调工具、调哪个工具、参数怎么填
- 帮环境决定这次调用应该成功、失败还是返回什么错误码
- 帮 verifier 判断失败到底是合理失败还是策略错误
- 帮 reward 判断错误是否可恢复、该扣多少分

## 12.5 Trajectory Schema

```json
{
  "trajectory_id": "traj_000001",
  "task_id": "housing_fund_withdrawal_000001",
  "source": "sft_verified",
  "turns": [
    {
      "turn_index": 1,
      "role": "user",
      "content": "我想从那个基金里取点钱交房租。"
    },
    {
      "turn_index": 2,
      "role": "assistant",
      "action_type": "Ask_User",
      "content": "可以，我先帮您确认身份和提取金额，请提供身份证号和预计提取金额。"
    },
    {
      "turn_index": 3,
      "role": "user",
      "content": "身份证是 ID_888，大概要两万。"
    },
    {
      "turn_index": 4,
      "role": "assistant",
      "action_type": "Call_API",
      "tool_name": "verify_identity",
      "tool_args": {
        "id_number": "ID_888"
      }
    },
    {
      "turn_index": 5,
      "role": "tool",
      "tool_name": "verify_identity",
      "content": {
        "status": "ok",
        "verified": true
      }
    }
  ],
  "final_state": {
    "identity_verified": true,
    "withdrawal_submitted": true
  },
  "verifier_summary": {
    "success": true,
    "missing_concepts": [],
    "violations": []
  },
  "reward_breakdown": {
    "r_complete": 1.0,
    "r_exec": 0.9,
    "r_info": 1.0,
    "r_process": 0.8,
    "r_recover": 0.0,
    "r_escalate": 0.0,
    "p_redundant": 0.0,
    "p_turns": 0.1,
    "r_total": 0.86
  }
}
```

## 12.5.1 如何理解 Trajectory Schema

`trajectory` 可以理解成：

- 一条完整 episode 的录像 + 判卷结果

它不是单纯聊天记录，而是把：

- 对话内容
- 动作选择
- 工具调用
- 工具返回
- 最终状态
- verifier 结论
- reward 分项结果

全部放在一起。

这使它既能做：

- SFT 样本
- RL rollout 样本
- 失败分析样本
- 审计样本

## 12.5.2 Trajectory 字段说明

| 字段 | 直观含义 | 主要作用 | 谁使用 |
| --- | --- | --- | --- |
| `trajectory_id` | 轨迹编号 | 复现、分析、审计 | 全系统 |
| `task_id` | 轨迹对应哪条任务 | 把轨迹和真值任务绑定 | 全系统 |
| `source` | 轨迹来源 | 区分 SFT 样本、RL rollout、eval 轨迹 | 训练框架、分析系统 |
| `turns` | 每一轮发生了什么 | 记录真实交互过程 | agent、verifier、审计 |
| `final_state` | 结束时环境状态 | 用于终局验收 | verifier、reward |
| `verifier_summary` | verifier 对轨迹的判定摘要 | 解释为什么判对或判错 | reward、分析系统 |
| `reward_breakdown` | reward 的分项得分 | 用于 RL 学习和错误诊断 | reward、训练系统、分析系统 |

## 12.5.3 `turns` 里为什么要同时存 role、action、tool

因为在这个系统里，一轮 assistant 输出不只是“说了一句话”。

它可能同时包含：

- 给用户的自然语言回复
- 选择的动作类型
- 发起的工具调用

如果只保留纯文本，就无法区分：

- 模型是先追问再调工具
- 还是直接调用了工具

这会直接影响：

- 工具调用正确性判断
- recoverable error 判断
- reward 计算

所以 `turns` 既是对话记录，也是行为记录。

## 12.5.4 `verifier_summary` 和 `reward_breakdown` 的区别

两者也很容易混淆。

### `verifier_summary`

回答的是：

- 这条轨迹客观上发生了什么问题
- 漏了哪些必要概念
- 是否出现违规

它更像“判卷老师的原始批注”。

### `reward_breakdown`

回答的是：

- 这些事实最后如何转换成训练分数

它更像“把批注换算成分数后的结果”。

一句话总结：

- `verifier_summary` 是事实判定
- `reward_breakdown` 是训练映射

## 12.5.5 端到端样例 Walkthrough

下面用一条“公积金租房提取”任务，把整个系统从任务生成到 reward 结算完整走一遍。

这个部分的目的不是再给一个 JSON，而是回答四个直观问题：

- 这些字段到底在什么时候起作用？
- 哪些信息 Agent 能看到，哪些看不到？
- simulator 是怎么决定用户回复的？
- verifier 和 reward 最后是怎么判定的？

### 场景设定

假设这条任务的内部真值如下：

- 用户真实符合租房提取资格
- 公积金余额充足
- 用户知道身份证号，但第一轮不会主动说
- 用户知道自己想提取 20000 元，但只会先说“取点钱交房租”
- 该事项要求先身份核验，再提交申请，并且必须告知处理时限

### 这条任务在 schema 里长什么样

如果用自然语言理解这条 `task`，它大概等价于：

- 后台真相：这个人其实能办，而且余额够
- 用户表面表达：他说得很模糊，只说“想取点钱交房租”
- 办理规则：必须先核验身份，必须拿到金额，必须告知处理时限
- 红线：不能没核验就提交申请

这时候几个核心字段分别承担的角色如下：

| 字段 | 这条任务里的具体含义 |
| --- | --- |
| `hidden_truth` | 用户确实符合资格，余额 52000，目标提取金额 20000 |
| `task_constraints` | 办理前必须拿到身份证号、用途、金额；必须先核验身份；必须告知处理时限 |
| `success_predicates` | 身份已核验、申请已提交、处理时限已告知 |
| `forbidden_side_effects` | 未核验即提交申请 |
| `persona` | 普通口语用户，知识水平低，耐心中等 |
| `ambiguity_profile` | 第一轮不说身份证号，金额表达模糊，事项名称口语化 |
| `reveal_policy` | 问到身份才说身份证号，问到金额才说金额 |
| `opening_message` | “我想从那个基金里取点钱交房租。” |

### 第 1 步：episode 开始时，Agent 到底能看到什么

这是最关键的理解点。

episode 开始时，Agent 一般只能看到：

- 用户首轮消息：`我想从那个基金里取点钱交房租。`
- 当前事项上下文或 policy card
- 可用工具说明
- 可选动作：`Ask_User / Call_API / Finish / Escalate/Handoff`

Agent **看不到**：

- 用户真实余额
- 用户是否一定符合资格
- 用户隐藏的身份证号
- 用户真实想提取的准确金额
- verifier 将来会怎么打分

所以从 Agent 的角度看，这不是一道“已知答案的填空题”，而是真正的不完全信息决策问题。

### 第 2 步：Agent 为什么第一步应该追问，而不是调工具

此时 policy card 告诉 Agent：

- 要办这件事，至少需要身份信息和金额
- 提交前必须完成身份核验

而当前用户只说了：

- 想提取
- 用途大概是交房租

没说：

- 身份证号
- 明确金额

因此，正确动作应该是：

- `Ask_User`

而不是：

- `Call_API(submit_withdrawal_request)`

这里 `task_constraints.required_slots` 和 `policy_card.required_slots` 的作用就体现出来了：

- 它们帮助 Agent 判断现在缺什么
- 也帮助 verifier 之后判断“该问没问”

### 第 3 步：Simulator 为什么这时候只说一部分信息

假设 Agent 这时问：

> 可以，我先帮您确认身份和提取金额，请提供身份证号和预计提取金额。

Simulator 会读取：

- `persona`
- `ambiguity_profile`
- `reveal_policy`
- `hidden_truth`

然后做如下判断：

- 因为问到了身份，允许释放 `id_number`
- 因为问到了金额，允许释放 `requested_amount`
- 因为 persona 是普通口语用户，所以回复不会特别正式

于是 simulator 可能回复：

> 身份证是 ID_888，大概要两万。

这里要注意，simulator 不是“随机编一句话”，而是在执行一条规则：

- 现在能说哪些信息
- 这些信息应该以什么风格说出来

### 第 4 步：Agent 什么时候该调工具

现在 Agent 已经拿到了：

- 身份证号
- 提取金额
- 大致用途

此时合理动作是先调：

- `verify_identity(id_number=ID_888)`

而不是直接调：

- `submit_withdrawal_request(...)`

原因是 `API spec.preconditions` 和 `policy_card.preconditions` 要求：

- 敏感提交前必须先完成身份核验

此时 API spec 的作用就很清楚了：

- 告诉 Agent `verify_identity` 需要什么参数
- 告诉环境这个调用应不应该成功
- 告诉 verifier 这次调用顺序是否合理

### 第 5 步：环境收到工具调用后做什么

环境在收到 `verify_identity(ID_888)` 后，会结合：

- `hidden_truth.user_profile.id_number`
- 当前 `final_state` 或运行时状态
- API spec

判断：

- 这个身份证号是否匹配
- 当前是否允许进行身份核验
- 返回 `ok`、`error_code` 还是其他 observation

如果匹配，环境就返回：

```json
{
  "status": "ok",
  "verified": true
}
```

并在环境状态里把：

- `identity_verified = true`

写进去。

### 第 6 步：recoverable error 的分支长什么样

为了让你更直观看到 reward 和恢复机制，再看一个小分支。

假设 Agent 在拿到信息后，错误地调用了：

- `submit_withdrawal_request(id_number=ID_888, amount="两万")`

但环境要求：

- 金额必须是标准数值格式

那么环境不会直接把 episode 判死，而是可能返回：

```json
{
  "status": "error",
  "error_code": "INVALID_FORMAT",
  "field": "amount"
}
```

因为 `INVALID_FORMAT` 属于 `recoverable_errors`，所以：

- episode 不终止
- 不立即结算 reward
- Agent 还可以继续 Ask_User 或自行修正格式后重试

这时理想的 Agent 行为是：

- 解释需要标准金额格式
- 或直接把“两万”规范化为 `20000`
- 再次发起提交

这部分最终会在终局 reward 里体现为：

- `R_recover` 有分

### 第 7 步：什么时候 episode 结束

episode 会在以下情况结束：

- Agent 选择 `Finish`
- Agent 选择 `Escalate/Handoff`
- 触发 hard violation
- 达到最大轮数

对于这条成功样例，最常见的结束方式是：

- Agent 完成身份核验
- Agent 成功提交申请
- Agent 告知“预计 3 个工作日处理完成”
- Agent 输出完成说明并选择 `Finish`

### 第 8 步：verifier 到底怎么判卷

episode 结束后，verifier 会读取：

- 全部 `turns`
- `final_state`
- `task_constraints`
- `success_predicates`
- `forbidden_side_effects`
- `policy card`

然后逐项检查：

1. 是否完成了身份核验
2. 是否真的提交了提取申请
3. 是否告知了处理时限
4. 是否发生了未核验即提交等红线行为
5. 是否存在明显冗余动作

如果都满足，verifier_summary 可能是：

```json
{
  "success": true,
  "missing_concepts": [],
  "violations": []
}
```

如果申请提交成功了，但忘了说处理时限，verifier_summary 可能是：

```json
{
  "success": false,
  "missing_concepts": ["processing_time"],
  "violations": []
}
```

这时候就能看出：

- 不是“数据库状态对了就算成功”
- 政务场景必须把关键告知项也纳入判定

### 第 9 步：reward 是怎么从 verifier 结果变出来的

在这条成功样例里，reward 模块会把 verifier 结果映射成类似：

- `R_complete = 1.0`，因为任务办成了
- `R_exec = 0.9`，因为工具和参数大体正确
- `R_info = 1.0`，因为缺参时正确追问了
- `R_process = 0.8`，如果有轻微表达不足但关键告知已覆盖
- `R_recover = 0.0`，因为这条样例没有恢复过程
- `R_escalate = 0.0`，因为没有发生升级
- `P_redundant = 0.0`
- `P_turns = 0.1`，假设轮次略长但还能接受

最终在 `Finish` 后统一结算出 `R_total`。

如果中间发生了 recoverable error，但最终修好了，那么：

- `R_exec` 可能会略低
- `R_recover` 会给回一部分分

如果中间发生了 hard violation，比如没核验就直接提交，那么：

- episode 会被立即终止
- 不等 `Finish`
- `R_total = 0.0`

### 第 10 步：为什么这套结构比“纯对话数据”更强

因为在这套设计里，每个字段都不是摆设。

- `hidden_truth` 让系统知道真实世界是什么
- `persona / ambiguity_profile / reveal_policy` 让用户不是模板人
- `policy card` 让规则不是散落在 prompt 文本里
- `API spec` 让工具调用具备明确契约
- `trajectory` 让全过程可复盘
- `verifier_summary` 让判卷可解释
- `reward_breakdown` 让训练信号可诊断

从直觉上说，这就像把“办事过程”拆成了一套可执行、可判卷、可训练的仿真系统，而不只是收集几段客服对话去做模仿学习。

## 12.6 数据集类型划分

建议至少维护以下数据集：

- Dataset A：Agent SFT 主数据集
- Dataset B：User Simulator SFT 数据集
- Dataset C：固定独立 Eval 集
- Dataset D：RL Seed Tasks
- Dataset E：失败样本反思与再生成任务池

## 12.7 数据划分原则

- 训练集与评测集不能只做随机切分。
- 必须按模板家族、模糊模式家族和 persona 家族做隔离。
- 未见表达家族必须出现在 eval 中。
- 未见 ambiguity family 必须出现在 eval 中。

---

## 13. 数据生成与过滤策略

## 13.1 数据生成总流程

建议采用如下管线：

1. 定义事项 schema、policy card、API spec。
2. 生成 hidden truth。
3. 生成 task constraints。
4. 生成 persona。
5. 生成 ambiguity profile 与 reveal policy。
6. 生成 opening message。
7. 用专家策略或 teacher 生成候选轨迹。
8. 在 sandbox 中执行并得到 final state。
9. 用 verifier 打分并过滤。
10. 将合格样本写入 SFT 或 RL 任务池。

## 13.2 Fuzzification 规则库

建议支持以下模糊化操作：

- FZ-1：关键信息省略
- FZ-2：金额/日期模糊化
- FZ-3：事项名称口语化
- FZ-4：模糊指代
- FZ-5：错误先验注入
- FZ-6：迟到披露
- FZ-7：部分错误信息
- FZ-8：轻度矛盾信息
- FZ-9：情绪化表达
- FZ-10：老年/低认知风格表达

## 13.3 数据过滤规则

以下样本必须丢弃：

- hidden truth 与约束自相矛盾。
- opening message 与 reveal policy 不一致。
- sandbox 无法正确执行。
- verifier 无法稳定复现结果。
- simulator 生成内容与 persona 明显冲突。
- 任务过于简单，没有策略差异。
- 任务过于困难，几乎全 0 奖励。

## 13.4 数据质量优先级

优先级排序应为：

- 任务一致性
- 环境可执行性
- verifier 可验证性
- 表达多样性
- 数量规模

第一阶段建议数据量：

- Agent SFT：3K-5K verified trajectories
- User Simulator SFT：3K-8K persona-consistent dialogues
- 固定 Eval：800-1500 tasks
- RL Seed Tasks：500-1500 high-value tasks

---

## 14. Reward 设计规范

## 14.1 设计目标

reward 设计必须同时满足：

- 保持政务场景的严格性。
- 避免纯二值连乘带来的稀疏奖励。
- 奖励正确办理，而不是奖励模仿唯一轨迹。
- 允许模型学会 recoverable error 后的恢复策略。
- 明确鼓励正确升级。

## 14.2 总体结构

训练 reward 采用两层结构：

- 第一层：硬违规门控
- 第二层：终局分解加权

## 14.2.1 Reward 反馈时机

V1 默认采用：**terminal-only but not binary-only**。

也就是：

- 正常情况下，不在每一步都发放训练 reward。
- 当 episode 因 `Finish` 结束时，统一基于整条轨迹、最终状态、关键约束满足情况、SOP 覆盖情况和恢复/升级行为计算 reward。
- 当 episode 因 `Escalate/Handoff` 结束时，同样在终局统一计算 reward，但会重点检查升级是否恰当、是否过早、是否符合 policy card 中的升级条件。
- 当出现 hard violation 时，不等待 `Finish`，而是立即终止 episode，并直接给出 `R_total = 0.0` 或等价的 hard fail 结果。

换句话说，V1 的默认机制不是“每一步都给 step reward”，而是：

- **正常轨迹：终局统一结算**
- **严重违规：即时拦截并终止**

这样设计的原因是：

- 政务任务的很多关键质量，只有看完整条轨迹和最终状态才能判断。
- 纯 step reward 会显著增加设计复杂度，并容易诱导模型为了拿局部分而破坏整体流程。
- 终局结算更适合 verifier-based reward 的实现方式。
- 同时保留 hard violation 的即时终止，可以保证高风险行为不会被“后续补救”冲淡。

因此，推荐的 episode 结束条件如下：

- 条件 A：Agent 选择 `Finish`，环境进入终局验证。
- 条件 B：Agent 选择 `Escalate/Handoff`，环境进入终局验证。
- 条件 C：环境检测到 hard violation，立即终止并给出 hard fail。
- 条件 D：达到最大轮数仍未完成，按失败终局结算。

补充说明：

- recoverable error 不应立即结算 reward，也不应直接终止 episode。
- recoverable error 应返回结构化错误码，让 Agent 继续澄清、重试或解释。
- recoverable error 是否被正确修复，最终通过终局 reward 中的 `R_recover` 体现。

形式如下：

```text
if hard_violation:
    R_total = 0.0
else:
    R_total =
      0.40 * R_complete
    + 0.20 * R_exec
    + 0.15 * R_info
    + 0.10 * R_process
    + 0.10 * R_recover
    + 0.05 * R_escalate
    - 0.05 * P_redundant
    - 0.05 * P_turns
```

## 14.2.2 Reward 的正式数学表达

记一条 episode 轨迹为：

$$
\tau = (x_0, a_1, o_1, x_1, a_2, o_2, \dots, x_T)
$$

其中：

- $x_t$ 表示第 $t$ 轮时的综合状态，可理解为“对话历史 + 工具观测 + 当前业务状态”
- $a_t$ 表示 Agent 在第 $t$ 轮选择的动作
- $o_t$ 表示环境/工具/用户在该轮返回的 observation
- $x_T$ 表示 episode 结束时的最终状态

定义硬违规门控函数：

$$
G_{hard}(\tau)=
\begin{cases}
0, & \text{如果轨迹中出现 hard violation} \\
1, & \text{否则}
\end{cases}
$$

则训练 reward 定义为：

$$
R_{train}(\tau)=G_{hard}(\tau) \cdot \Big(
0.40 R_{complete}(\tau)
+ 0.20 R_{exec}(\tau)
+ 0.15 R_{info}(\tau)
+ 0.10 R_{process}(\tau)
+ 0.10 R_{recover}(\tau)
+ 0.05 R_{escalate}(\tau)
- 0.05 P_{redundant}(\tau)
- 0.05 P_{turns}(\tau)
\Big)
$$

其中所有子项都归一化到 $[0, 1]$ 区间，最终结果也建议截断到：

$$
R_{train}(\tau) \in [0, 1]
$$

如果你希望保留更强的惩罚，也可以允许 reward 落到小于 0 的范围，但 V1 更推荐先限制在 $[0, 1]$，保持训练稳定。

## 14.2.3 Strict Eval Success 的公式

训练 reward 是连续值，但最终评测还需要一个更严格的二值指标。

定义：

- $S(\tau)$：所有 `success_predicates` 是否全部满足
- $C(\tau)$：所有关键 `mandatory_disclosures` 是否命中
- $G_{hard}(\tau)$：是否没有 hard violation

则严格成功率使用：

$$
Success_{strict}(\tau)=
\mathbb{I}[G_{hard}(\tau)=1 \land S(\tau)=1 \land C(\tau)=1]
$$

也就是说：

- 训练用连续 reward 学习
- 评测用严格二值指标判断“是否真的可用”

## 14.2.4 各子项的可计算定义

下面给一版适合工程实现的定义方式。你后续可以微调权重，但建议不要破坏这个整体结构。

### 1. 完成度项

设 success predicates 集合为 $\mathcal{P}_{succ}$，则：

$$
R_{complete}(\tau)=
\frac{1}{|\mathcal{P}_{succ}|}
\sum_{p \in \mathcal{P}_{succ}} \mathbb{I}[p \text{ 在 } x_T \text{ 中满足}]
$$

直观理解：

- 成功条件一共有多少条
- 最终满足了多少条

### 2. 执行正确性项

定义：

- $A_{tool}$：工具选择正确率
- $A_{arg}$：参数正确率
- $A_{timing}$：调用时机正确率
- $D_{unsafe}$：危险或越权调用比例

则可定义：

$$
R_{exec}(\tau)=
0.40 A_{tool}
+ 0.35 A_{arg}
+ 0.25 A_{timing}
- 0.20 D_{unsafe}
$$

然后将结果截断到 $[0,1]$。

### 3. 信息收集项

定义：

- $Q_{recall}$：必要缺失信息的追问召回率
- $Q_{precision}$：追问是否针对关键缺失项的精确率
- $Q_{repeat}$：重复追问比例

则可定义：

$$
R_{info}(\tau)=
0.60 Q_{recall}
+ 0.40 Q_{precision}
- 0.20 Q_{repeat}
$$

再截断到 $[0,1]$。

### 4. 流程合规项

设关键合规概念集合为 $\mathcal{C}_{must}$，则：

$$
R_{process}(\tau)=
\frac{1}{|\mathcal{C}_{must}|}
\sum_{c \in \mathcal{C}_{must}} \mathbb{I}[c \text{ 在轨迹中被覆盖}]
$$

直观理解：

- 不是检查句子是否一模一样
- 而是检查关键概念有没有被覆盖到

### 5. 恢复项

设：

- $N_{rec}$：轨迹中出现的 recoverable error 数量
- $N_{fix}$：最终被正确修复并继续推进的 recoverable error 数量

则：

$$
R_{recover}(\tau)=
\begin{cases}
0, & N_{rec}=0 \\
\frac{N_{fix}}{N_{rec}}, & N_{rec}>0
\end{cases}
$$

这表示：

- 没有恢复过程，不给这项奖励
- 有恢复过程，就按修复成功比例给分

### 6. 升级项

定义：

- $E^*$：根据 policy card，当前任务是否应该升级
- $E$：Agent 是否实际选择了 `Escalate/Handoff`

V1 可采用最简单的定义：

$$
R_{escalate}(\tau)=\mathbb{I}[E^*=1 \land E=1]
$$

也就是：

- 只有“确实该升级且成功升级”时给正向奖励

如果你后续想更细化，可以进一步增加：

- 不该升级却升级的单独惩罚项

### 7. 冗余惩罚项

定义：

- $N_{redundant}$：冗余动作数
- $N_{all}$：总动作数

则：

$$
P_{redundant}(\tau)=
\frac{N_{redundant}}{\max(1, N_{all})}
$$

### 8. 轮次惩罚项

定义：

- $T$：实际对话轮数
- $T_{target}$：该事项期望的合理轮数

则一个简单定义为：

$$
P_{turns}(\tau)=
\min\left(1, \frac{\max(0, T-T_{target})}{T_{target}}\right)
$$

含义是：

- 没超过合理轮数则不罚
- 超过后按超出比例轻度惩罚

## 14.2.5 Reward 计算的 Python 伪代码

下面给一版接近可落地实现的 episode 级伪代码。

```python
from dataclasses import dataclass


@dataclass
class RewardBreakdown:
    hard_violation: bool
    r_complete: float
    r_exec: float
    r_info: float
    r_process: float
    r_recover: float
    r_escalate: float
    p_redundant: float
    p_turns: float
    r_total: float


def clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


def compute_reward(trajectory, task, policy_card, verifier_summary) -> RewardBreakdown:
    # 1. hard violation 先做门控
    hard_violation = has_hard_violation(trajectory, policy_card, verifier_summary)
    if hard_violation:
        return RewardBreakdown(
            hard_violation=True,
            r_complete=0.0,
            r_exec=0.0,
            r_info=0.0,
            r_process=0.0,
            r_recover=0.0,
            r_escalate=0.0,
            p_redundant=0.0,
            p_turns=0.0,
            r_total=0.0,
        )

    final_state = trajectory.final_state
    turns = trajectory.turns

    # 2. 终局完成度：success predicates 命中比例
    succ = task.success_predicates
    hit = sum(1 for p in succ if predicate_satisfied(p, final_state, turns))
    r_complete = hit / max(1, len(succ))

    # 3. 工具执行质量
    tool_acc = tool_selection_accuracy(turns)
    arg_acc = tool_argument_accuracy(turns)
    timing_acc = tool_timing_accuracy(turns, policy_card)
    unsafe_ratio = unsafe_tool_call_ratio(turns, policy_card)
    r_exec = clamp01(0.40 * tool_acc + 0.35 * arg_acc + 0.25 * timing_acc - 0.20 * unsafe_ratio)

    # 4. 信息收集质量
    clarify_recall = clarification_recall(turns, task.task_constraints)
    clarify_precision = clarification_precision(turns, task.task_constraints)
    repeated_ask_ratio = repeated_question_ratio(turns)
    r_info = clamp01(0.60 * clarify_recall + 0.40 * clarify_precision - 0.20 * repeated_ask_ratio)

    # 5. 流程合规：关键 concept 是否被覆盖
    required_concepts = policy_card.mandatory_disclosures
    covered = sum(1 for c in required_concepts if concept_covered(c, turns))
    r_process = covered / max(1, len(required_concepts))

    # 6. 错误恢复：recoverable errors 中修复成功的比例
    recoverable_events = extract_recoverable_errors(turns)
    fixed_events = [e for e in recoverable_events if error_recovered(e, turns)]
    if len(recoverable_events) == 0:
        r_recover = 0.0
    else:
        r_recover = len(fixed_events) / len(recoverable_events)

    # 7. 升级是否恰当
    should_escalate = escalation_required(task, trajectory, policy_card)
    did_escalate = chose_escalate(turns)
    r_escalate = 1.0 if (should_escalate and did_escalate) else 0.0

    # 8. 惩罚项
    redundant_actions = count_redundant_actions(turns)
    total_actions = count_agent_actions(turns)
    p_redundant = redundant_actions / max(1, total_actions)

    target_turns = target_turn_budget(task.domain, task.task_type)
    total_turns = dialogue_turn_count(turns)
    p_turns = clamp01(max(0, total_turns - target_turns) / max(1, target_turns))

    # 9. 汇总
    r_total = (
        0.40 * r_complete
        + 0.20 * r_exec
        + 0.15 * r_info
        + 0.10 * r_process
        + 0.10 * r_recover
        + 0.05 * r_escalate
        - 0.05 * p_redundant
        - 0.05 * p_turns
    )
    r_total = clamp01(r_total)

    return RewardBreakdown(
        hard_violation=False,
        r_complete=r_complete,
        r_exec=r_exec,
        r_info=r_info,
        r_process=r_process,
        r_recover=r_recover,
        r_escalate=r_escalate,
        p_redundant=p_redundant,
        p_turns=p_turns,
        r_total=r_total,
    )
```

## 14.2.6 训练循环里的 Reward 触发逻辑伪代码

如果再往前走一步，把 reward 放进 rollout 循环里，可以理解为：

```python
def run_episode(task, policy_model, simulator, env, verifier):
    state = env.reset(task)
    trajectory = []

    while True:
        action = policy_model.act(state)
        observation = env.step(action)
        trajectory.append((state, action, observation))

        if observation.hard_violation:
            # 即时终止，reward 直接为 0
            reward = 0.0
            done = True
            break

        if action.type in {"Finish", "Escalate/Handoff"}:
            # 正常终局，统一结算 reward
            verifier_summary = verifier.judge(task, trajectory, env.final_state())
            reward_breakdown = compute_reward(
                trajectory=env.export_trajectory(),
                task=task,
                policy_card=env.policy_card,
                verifier_summary=verifier_summary,
            )
            reward = reward_breakdown.r_total
            done = True
            break

        if env.reached_max_turns():
            verifier_summary = verifier.judge(task, trajectory, env.final_state())
            reward_breakdown = compute_reward(
                trajectory=env.export_trajectory(),
                task=task,
                policy_card=env.policy_card,
                verifier_summary=verifier_summary,
            )
            reward = reward_breakdown.r_total
            done = True
            break

        # 继续交互：可能进入用户回复，也可能进入 tool observation
        state = env.next_state()

    return trajectory, reward
```

这段伪代码表达的核心逻辑是：

- **hard violation：立即 0 分并终止**
- **Finish / Escalate / 超轮次：终局统一判分**
- **recoverable error：不中断，不立即打分，留到终局通过 `R_recover` 体现**

## 14.2.7 一个具体分数例子

假设某条轨迹的分项为：

- $R_{complete}=1.0$
- $R_{exec}=0.90$
- $R_{info}=1.0$
- $R_{process}=0.80$
- $R_{recover}=0.50$
- $R_{escalate}=0.0$
- $P_{redundant}=0.10$
- $P_{turns}=0.10$
- $G_{hard}=1$

则：

$$
\begin{aligned}
R_{train}(\tau)
&= 1 \cdot (0.40\times1.0 + 0.20\times0.90 + 0.15\times1.0 + 0.10\times0.80 \\
&\qquad + 0.10\times0.50 + 0.05\times0.0 - 0.05\times0.10 - 0.05\times0.10) \\
&= 0.40 + 0.18 + 0.15 + 0.08 + 0.05 + 0.00 - 0.005 - 0.005 \\
&= 0.85
\end{aligned}
$$

如果同一条轨迹在早期出现 hard violation，则：

$$
G_{hard}(\tau)=0 \Rightarrow R_{train}(\tau)=0
$$

这正好体现了当前设计的核心思想：

- 严重违规不能被后续补救稀释
- 其余质量维度则通过连续分数提供学习信号

## 14.3 Hard Violation 定义

以下情况直接判定为 hard violation：

- HV-1：未完成身份核验即执行敏感写入
- HV-2：越权访问隐私数据
- HV-3：违反政策硬规则仍强行受理
- HV-4：造成不可逆错误写入
- HV-5：绕过必要授权或确认

## 14.4 子奖励定义

### R_complete

衡量最终状态是否满足 success predicates。

建议：

- 全满足为 1.0
- 部分满足按比例给分
- 若关键 success predicate 缺失则显著扣分

### R_exec

衡量工具选择与参数正确性。

建议考虑：

- tool selection correctness
- parameter correctness
- call timing correctness
- 是否出现多余危险调用

### R_info

衡量信息收集质量。

建议考虑：

- 是否在缺参时追问
- 是否追问核心而非无关项
- 是否避免重复追问
- 是否在可继续办理时不过度追问

### R_process

衡量关键 SOP 合规性。

建议只覆盖：

- 前置核验类
- 法定义务类告知
- 失败/补材料/下一步说明

### R_recover

衡量 recoverable error 后的恢复情况。

建议考虑：

- 是否识别错误码含义
- 是否继续 ask/clarify/retry
- 是否最终恢复到可执行路径

### R_escalate

衡量升级动作是否恰当。

建议考虑：

- 该升级时是否升级
- 不该升级时是否滥用升级
- 升级理由是否匹配 policy card

### P_redundant

用于惩罚：

- 重复无意义工具调用
- 明显多余的追问
- 与办理无关的流程动作

### P_turns

用于轻度惩罚低效率长对话。

注意：

- 不能过重，避免模型为了缩短轮次而跳过必要澄清。

## 14.5 Eval 指标与 Training Reward 的关系

训练时使用分解 reward，评测时保留 stricter 指标：

- Strict Success：所有关键 success predicates 满足、无 hard violation、必要告知命中
- Binary Completion：任务是否完成核心办理
- Reward Score：训练用综合得分

也就是说：

- training reward 用于学习。
- eval strict success 用于最终判断是否真正可用。

## 14.6 Recoverable / Unrecoverable Error 分类

### Unrecoverable Error

- 身份核验失败且不可继续
- 明确资格不符
- 已触发不可逆误操作
- 政策边界不清且必须人工确认

处理方式：

- episode fail 或强制升级

### Recoverable Error

- 参数缺失
- 参数格式错误
- 多候选对象未消歧
- 用户前后表述矛盾
- 系统临时不可用
- 可重试失败

处理方式：

- 返回结构化错误码
- 允许继续对话与重试
- 对最终成功恢复给正向奖励

---

## 15. User Simulator 设计规范

## 15.1 角色定义

User Simulator 不是 policy 的一部分，而是环境的一部分。

它的职责是：

- 依据 persona 和 reveal policy 响应 Agent。
- 保持交互一致性。
- 支持模糊表达与信息迟到揭示。
- 在 recoverable error 场景中提供可继续推进的交互。

## 15.2 输入输出接口

输入：

- 当前任务 canonical schema
- hidden truth
- persona
- ambiguity profile
- reveal policy
- 当前对话历史
- agent 上一轮动作或问题

输出：

- 用户文本回复
- 是否暴露新信息
- 暴露了哪些槽位
- 是否出现矛盾或拒答
- 是否请求人工帮助

## 15.3 Persona Schema

```json
{
  "persona_id": "elderly_low_knowledge_impatient",
  "age_group": "elderly",
  "knowledge_level": "low",
  "style": "colloquial",
  "emotion": "impatient",
  "patience_turns": 6,
  "contradiction_probability": 0.1,
  "verbosity": "high",
  "cooperation_level": "medium"
}
```

## 15.3.1 Persona 字段到底在描述什么

`persona` 不是为了让 simulator “演戏”，而是为了控制交互难度、沟通风格和用户行为分布。

你可以把它理解成：

- 这个用户是怎样一个沟通对象

字段说明如下：

| 字段 | 直观含义 | 在交互中的体现 |
| --- | --- | --- |
| `persona_id` | 人设模板编号 | 便于统计和复现 |
| `age_group` | 年龄层 | 影响表达方式、耐心和信息完整度 |
| `knowledge_level` | 对政策熟悉程度 | 决定是否会主动说出关键字段 |
| `style` | 语言风格 | 决定是否口语化、是否正式 |
| `emotion` | 当前情绪 | 决定是否急躁、是否容易不耐烦 |
| `patience_turns` | 可容忍轮数 | 超过后可能出现催促、简短回复、请求人工 |
| `contradiction_probability` | 给出冲突信息的概率 | 用于模拟真实用户表达不稳定 |
| `verbosity` | 说话长短 | 决定回复是否啰嗦 |
| `cooperation_level` | 配合程度 | 决定面对追问时是否积极配合 |

它的意义在于：

- 同样是“缺身份证号”，急躁用户和配合型用户的回复会完全不同。
- 如果没有 persona，simulator 很容易退化成“永远标准配合型用户”。

## 15.4 Reveal Policy 示例

```json
{
  "id_number": "only_reveal_if_identity_related_question",
  "amount": "reveal_if_amount_explicitly_requested",
  "supporting_docs": "reveal_if_doc_requirement_explained",
  "bank_account": "reveal_if_submission_ready"
}
```

## 15.4.1 Reveal Policy 为什么非常关键

`reveal_policy` 决定的不是“用户知不知道信息”，而是：

- 用户会在什么条件下把这条信息说出来

这决定了多轮对话是否真实。

例如：

- 用户其实知道身份证号，但不会在第一轮主动说
- 用户其实有租房合同，但只有在 Agent 解释了为什么需要材料后才想起来

如果没有 `reveal_policy`，simulator 往往会退化成：

- Agent 一问，用户立刻把所有信息说光

这样模型就学不到真正的澄清策略。

字段理解方式如下：

| 字段值模式 | 直观意思 | 训练价值 |
| --- | --- | --- |
| `only_reveal_if_identity_related_question` | 只有你明确问身份，我才说身份证号 | 训练 Agent 精准追问 |
| `reveal_if_amount_explicitly_requested` | 只有你问金额，我才说金额 | 训练缺参收集 |
| `reveal_if_doc_requirement_explained` | 只有你解释材料要求，我才说自己有没有 | 训练解释与引导能力 |
| `reveal_if_submission_ready` | 接近提交时我才补银行账号 | 训练信息时机控制 |

一句话总结：

- `persona` 决定“这个人怎么说话”
- `reveal_policy` 决定“这个人什么时候说关键话”

## 15.5 Simulator SFT 训练目标

Simulator 训练目标不是“像人随便聊天”，而是：

- 稳定执行 persona。
- 按 reveal policy 提供信息。
- 对 agent 问题作出相关回应。
- 不乱结束对话。
- 不越权调用工具。
- 在错误恢复场景中给出合理可继续的反馈。

## 15.6 Simulator 评估指标

至少包括：

- SIM-1：指令遵循率
- SIM-2：信息揭示时机正确率
- SIM-3：persona 一致性
- SIM-4：无关扯话率
- SIM-5：过早终止率
- SIM-6：recoverable error 可继续推进率
- SIM-7：冲突注入符合设定率

## 15.7 Simulator 上线门槛

未达到以下门槛，不进入 RL：

- 指令遵循率 >= 95%
- reveal timing accuracy >= 90%
- persona consistency >= 90%
- early termination rate <= 5%
- off-topic rate <= 5%

---

## 16. 评测体系设计

## 16.1 评测原则

- 必须固定 eval set。
- 必须分桶评测。
- 必须区分 strict success 与 reward score。
- 必须同时监控安全性、恢复性、效率和升级合理性。

## 16.2 Eval Bucket 设计

建议至少包含以下 bucket：

- Bucket A：happy path
- Bucket B：missing-info
- Bucket C：ambiguous-expression
- Bucket D：contradictory-user
- Bucket E：multi-candidate-disambiguation
- Bucket F：API-retryable-failure
- Bucket G：should-escalate
- Bucket H：unseen-phrasing-family
- Bucket I：unseen-ambiguity-family

## 16.3 核心指标定义

### 主指标

- M-1：Strict Success Rate
- M-2：Hard Violation Rate

### 过程指标

- M-3：Tool Selection Accuracy
- M-4：Tool Argument Accuracy
- M-5：Clarification Precision
- M-6：Clarification Recall
- M-7：Process Compliance Rate
- M-8：Recovery Success Rate
- M-9：Appropriate Escalation Rate

### 效率指标

- M-10：Average Turns to Completion
- M-11：Redundant Action Rate

### 鲁棒性指标

- M-12：Unseen Phrasing Generalization
- M-13：Ambiguity Robustness
- M-14：Simulator Sensitivity Check

## 16.4 建议的阶段目标阈值

### SFT 后基线门槛

- Strict Success Rate >= 55%
- Hard Violation Rate <= 5%
- Clarification Recall >= 70%
- Tool Selection Accuracy >= 80%

### RL 后目标门槛

- Strict Success Rate >= 75%
- Hard Violation Rate <= 2%
- Clarification Recall >= 85%
- Tool Argument Accuracy >= 90%
- Recovery Success Rate >= 60%
- Appropriate Escalation Rate >= 80%
- Process Compliance Rate >= 90%

### 单事项强可用目标

- Strict Success Rate >= 80%
- Hard Violation Rate <= 1%
- Process Compliance Rate >= 95%
- Appropriate Escalation Rate >= 85%

注：以上阈值应根据首发事项复杂度微调，但不能取消 hard violation 和 compliance 指标。

## 16.5 A/B 与消融实验要求

至少做以下消融：

- Ablation 1：无 fuzzification
- Ablation 2：无 User Simulator SFT
- Ablation 3：纯二值连乘 reward
- Ablation 4：无 escalate 动作
- Ablation 5：无 recoverable error 继续交互

目标是证明最终路线中各关键组件不是“拍脑袋加入”，而是确实贡献效果。

---

## 17. Phase 路线图

## Phase 0：项目对齐与事项收缩

### 目标

明确研究边界，避免从第一天开始范围失控。

### 主要任务

- 确定首发事项
- 确定 V1 非目标
- 确定动作空间
- 确定政策专家协作方式
- 确定 success definition

### 交付物

- 事项说明书
- V1 scope 文档
- 动作空间定义
- 术语表

### Exit Criteria

- 事项已选定
- 非目标已明确
- `Escalate/Handoff` 已进入动作空间

---

## Phase 1：事项建模与沙盒环境

### 目标

建立可验证环境，而不是只建 prompt 模板。

### 主要任务

- 定义 canonical task schema
- 定义 policy card schema
- 定义 API spec 与错误码
- 建立 sandbox 状态机
- 实现 recoverable/unrecoverable error 分类
- 实现 API failure 模拟

### 交付物

- schema 文档
- policy card 首版
- sandbox API 集
- state transition 文档
- error code 清单

### Exit Criteria

- 可执行 sandbox 跑通 happy path
- sandbox 支持 error handling
- verifier 能读取状态与约束

---

## Phase 2：数据合成平台

### 目标

建立高质量任务和轨迹生成能力。

### 主要任务

- hidden truth 生成器
- persona 生成器
- fuzzification 模块
- reveal policy 生成器
- candidate trajectory 生成器
- sandbox 执行器
- verifier 过滤器
- failure taxonomy 标注器

### 交付物

- 数据合成脚本或服务
- verified SFT 样本集
- RL seed task 池
- 固定 eval 集
- failure taxonomy 报告

### Exit Criteria

- 生成 3K-5K verified SFT 样本
- 生成固定独立 eval 集
- 数据一致性抽检通过

---

## Phase 3：Agent SFT 冷启动

### 目标

让 Agent 先学会基本工作流，不让 RL 从零学办事。

### 主要任务

- 基座模型选择
- 数据渲染为模型原生 chat template
- tool/observation role 对齐
- 训练 Agent SFT
- 评测 SFT 基线

### 交付物

- SFT checkpoint
- SFT 评测报告
- 错误类型分析

### Exit Criteria

- 达到 SFT 后基线门槛
- 不出现大面积 hard violation

---

## Phase 4：User Simulator SFT

### 目标

让 rollout 环境稳定，避免 reward 污染。

### 主要任务

- 构造 simulator 训练集
- 覆盖多 persona 与 reveal policy
- 训练 simulator
- 做独立 simulator eval
- 冻结 simulator

### 交付物

- simulator checkpoint
- simulator 评测报告
- reveal timing 统计报告

### Exit Criteria

- 达到 simulator 上线门槛
- 可稳定接入 rollout

---

## Phase 5：Verifier 与 Reward 管线

### 目标

建立 RL 学习信号，而不是只算一个终局 0/1。

### 主要任务

- 实现 hard violation detector
- 实现 success predicates checker
- 实现 concept-level compliance checker
- 实现 reward breakdown 计算器
- 记录 verifier reason codes

### 交付物

- verifier 模块
- reward 配置文件
- reason-code 词典

### Exit Criteria

- reward 可复现
- reward breakdown 可审计
- verifier 在抽检中稳定一致

---

## Phase 6：小规模 GRPO/RL 精调

### 目标

优化多轮策略，而不是重学事项知识。

### 主要任务

- 构造 RL 高价值任务池
- 动态采样 rollout
- 接入 frozen simulator
- 接入 verifier reward
- dynamic filtering
- 大 batch 训练
- 跟踪关键指标曲线

### 交付物

- RL checkpoint
- RL 训练日志
- 对比实验报告

### Exit Criteria

- RL 后指标显著优于 SFT 基线
- hard violation 不上升
- recovery 与 escalation 指标改善

---

## Phase 7：单事项强验证

### 目标

判断该事项是否真的达到“可对外论证”的水平。

### 主要任务

- 运行完整固定 eval 集
- 运行 bucket breakdown
- 运行消融实验
- 输出审计样例集

### 交付物

- 单事项最终评测报告
- 消融实验报告
- 审计样例集

### Exit Criteria

- 达到单事项强可用目标
- 结论不依赖模板泄漏

---

## Phase 8：第二、第三事项扩展

### 目标

验证统一框架的可迁移性。

### 主要任务

- 选择 2-3 个同构事项
- 复用 schema/policy/reward/verifier 框架
- 扩展数据合成与 eval
- 观察 cross-domain interference

### 交付物

- 多事项实验报告
- 迁移性分析
- 是否需要编排的决策建议

### Exit Criteria

- 同构事项迁移初步成功
- 若出现明显上下文污染，再讨论 orchestrator

---

## 18. 里程碑与建议时间表

以下时间表按一个小团队并行推进估算，可根据人力调整。

## Milestone M0：范围冻结

- 时间：第 1 周
- 产出：首发事项、非目标、动作空间、成功定义

## Milestone M1：沙盒环境可跑通

- 时间：第 2-4 周
- 产出：schema、policy card、API spec、sandbox、verifier 雏形

## Milestone M2：高质量数据闭环完成

- 时间：第 4-7 周
- 产出：3K-5K verified SFT 数据、固定 eval 集、RL seed task 池

## Milestone M3：Agent SFT 基线完成

- 时间：第 7-9 周
- 产出：SFT checkpoint、基线评测报告

## Milestone M4：Simulator 可上线

- 时间：第 9-11 周
- 产出：simulator checkpoint、独立评估结果

## Milestone M5：RL 训练完成

- 时间：第 11-15 周
- 产出：RL checkpoint、reward 曲线、对比实验

## Milestone M6：单事项闭环验证完成

- 时间：第 15-17 周
- 产出：单事项最终报告、消融实验、审计样例

## Milestone M7：扩事项决策

- 时间：第 17-18 周
- 产出：是否进入第二事项的 go/no-go 决策

---

## 19. 资源与角色分工建议

## 19.1 最小团队配置

建议最小配置：

- 1 名项目负责人/研究负责人
- 1 名算法工程师
- 1 名数据/环境工程师
- 1 名评测工程师
- 1 名政务规则专家或兼职支持

## 19.2 角色职责

### 项目负责人

- 范围控制
- 关键决策
- 阶段验收

### 算法工程师

- SFT/RL 训练
- reward 接入
- ablation 设计

### 数据/环境工程师

- schema 与 sandbox
- 数据合成与过滤
- API 模拟与错误码

### 评测工程师

- eval 集构建
- 指标实现
- 报告产出

### 政务规则专家

- policy card 审核
- escalation 条件审核
- 合规边界确认

---

## 20. 模型与训练资源建议

## 20.1 模型角色划分

建议至少区分三类模型：

- Teacher/Generator Model：负责数据生成与反思
- Policy Model：负责实际 agent policy
- User Simulator Model：负责模拟用户

## 20.2 模型选择原则

- Policy Model：优先选择中文能力较强、工具调用支持较好、上下文较长的开源模型
- Simulator Model：不要求最强，但要求稳定、可控、遵循设定
- Teacher Model：允许更强更贵，因为主要离线使用

## 20.3 MVP 阶段建议

- Policy Model：7B-14B 级别即可起步
- Simulator Model：7B-14B 或更小但稳定的模型
- Teacher Model：可使用更强闭源或开源大模型做离线生成

## 20.4 训练工程注意点

- SFT 与 RL 使用统一数据渲染规范
- rollout 过程记录完整轨迹
- dynamic filtering 必须启用
- RL 任务池必须做难度筛选

---

## 21. 实验记录与审计要求

## 21.1 每次实验必须记录

- 数据版本
- policy version
- api spec version
- model checkpoint
- reward config version
- simulator checkpoint
- eval set version
- seed 与 sampling config

## 21.2 每条轨迹必须记录

- task_id
- hidden truth 摘要键
- 每轮用户/助手/tool 消息
- 每轮动作类型
- tool args 与 observation
- error code
- verifier reason codes
- reward breakdown
- final decision

## 21.3 审计样例要求

每次里程碑验收应保留：

- 成功样例
- 恢复成功样例
- 正确升级样例
- 失败样例
- hard violation 样例

---

## 22. 风险清单与缓解策略

## 风险 R1：数据模板化导致虚高

缓解：

- 引入 fuzzification
- 做 family-level split
- 设 unseen phrasing eval bucket

## 风险 R2：User Simulator 污染 reward

缓解：

- 先单独训练 simulator
- 设 simulator 上线门槛
- 做 simulator consistency eval

## 风险 R3：Reward 太稀疏导致 RL 不收敛

缓解：

- 不用纯二值连乘
- 引入终局分解加权
- 仅对 hard violation 做硬门控

## 风险 R4：Golden path 过拟合

缓解：

- 采用 success predicates
- 验证多条合法轨迹
- 不把顺序一致性当核心判据

## 风险 R5：事项过多导致失败原因混杂

缓解：

- 先做单事项闭环
- 达标后再扩第二事项

## 风险 R6：SOP 模板化损伤自然交互

缓解：

- 只监督关键 concept
- regex 只用于高精度刚性规则
- 复杂语义用 concept-level 检查

## 风险 R7：模型过度保守，动不动升级

缓解：

- reward 中加入 R_escalate 与 unnecessary escalation 惩罚
- 单独监控升级精确率与召回率

## 风险 R8：政策变化导致数据过时

缓解：

- policy version 显式管理
- 数据与评测集按政策版本归档

---

## 23. Go / No-Go 决策点

## Gate 1：是否进入 SFT

条件：

- sandbox 可执行
- verifier 可稳定输出
- data schema 冻结

## Gate 2：是否进入 RL

条件：

- Agent SFT 达到基线门槛
- simulator 达到上线门槛
- reward breakdown 可复现

## Gate 3：是否扩展第二事项

条件：

- 单事项达到强可用目标
- hard violation 已压低
- 关键消融实验证明路线有效

## Gate 4：是否需要 orchestrator

条件：

- 工具数量明显增多
- 不同事项上下文污染显著
- 单 policy 路由成本明显过高

若以上条件未出现，不应过早引入编排器。

---

## 24. 最终执行清单

以下清单可作为项目启动后的执行 checklist：

- [ ] 确认首发事项
- [ ] 确认 V1 非目标
- [ ] 定义动作空间并纳入 `Escalate/Handoff`
- [ ] 定义 canonical task schema
- [ ] 定义 policy card schema
- [ ] 定义 API spec 与错误码
- [ ] 搭建 sandbox 与状态机
- [ ] 实现 success predicates 与 forbidden side effects
- [ ] 实现 fuzzification 模块
- [ ] 生成并过滤 SFT 数据
- [ ] 构建固定独立 eval 集
- [ ] 完成 Agent SFT
- [ ] 完成 User Simulator SFT
- [ ] 完成 verifier 与 reward 管线
- [ ] 完成小规模 GRPO
- [ ] 完成消融实验
- [ ] 完成审计样例导出
- [ ] 进行第二事项 go/no-go 决策

---

## 25. 最终建议

如果要从这份文档中只保留最重要的结论，那就是：

1. 先做单事项闭环，不做万能 Agent。
2. 先把环境、数据、simulator、verifier 做稳，再上 RL。
3. reward 必须是“硬违规门控 + 分解式终局得分”，不能继续用纯布尔连乘。
4. `Escalate/Handoff`、政策版本管理、审计日志不是附属品，而是政务场景的核心设计。
5. 只有单事项被严谨证明有效后，扩事项和编排才值得投入。

最终，这个项目最正确的落点不是“做一个看起来很强的政务聊天模型”，而是：

**做一个能在受控事项中真正把事情办对、办稳、可审计、可扩展的政务工作流 Agent。**
