# Phase 0：范围冻结 — 公积金（housing_fund）Domain

> 状态：**已确认**
> 日期：2026-04-16

---

## 变更记录（Amendments）

> 原则：Phase 0 正文保持"冻结快照"语义不做修改；后续 Phase 在规格化过程中发现的局部调整，通过本小节叠加记录，读者以对应 Phase 文档为最新准绳。

### 2026-04-19 · Phase 1 v1.1 带来的局部调整

Phase 1 在规格化写入 API 时，将原通用的 `submit_withdrawal_request` 拆分为两个事由专用 API：`submit_rent_withdrawal` 与 `submit_purchase_withdrawal`。拆分动因详见 `phase1-sandbox-environment.md` 的变更日志（核心原因：通用引擎无法表达"条件式 precondition"，且通用命名与 `policy_id` 粒度不匹配）。

**以 Phase 1 §7 为准的位置**：

- §2.2 `withdrawal_for_rent` 的"涉及 API"列，`submit_withdrawal_request` → **`submit_rent_withdrawal`**；`required_slots` 去掉 `withdraw_reason`。
- §2.3 `withdrawal_for_purchase` 的"涉及 API"列，`submit_withdrawal_request` → **`submit_purchase_withdrawal`**；`required_slots` 去掉 `withdraw_reason`。
- §附录 API 全景表最后一列 `submit withdrawal request` 实际拆为两列：`submit_rent_withdrawal`（仅租房勾选）与 `submit_purchase_withdrawal`（仅购房勾选）。
- API 总数由 8 个增至 9 个（去重后）。

**未受影响的 Phase 0 决策**：首发 domain（housing_fund）、4 个 task_type 集合、动作空间（4 种 action type）、非目标列表、user_profile schema、DB 表结构、共享 API（`verify_identity` / `check_eligibility`）的范围判定。

### 2026-04-19 · 购房 API 入参不再包含 `property_address`（对齐 Phase 1 v1.1）

**背景**（补齐上下文，避免读者只看 Phase 0 时疑惑）：
`最终研究方案.md` 的 §13.3 早期示例中，购房提取事项（`withdrawal_for_purchase`）的 `required_slots` 和 `verify_purchase_contract` / `submit_purchase_withdrawal` 的入参里都列出了 `property_address`（房产地址）。当时的设想是 Agent 要同时收集合同编号和地址两个字段用于合同核验。

**本次调整**：Phase 1 §7 规格化时做了简化 —— 购房相关 API 的入参**只保留 `contract_number` + `id_number`**，不再要求 `property_address`。

**动因**：
1. `contract_number` + `id_number` 已经足以在 DB 表 `purchase_contracts` 中唯一定位并校验一份合同，`property_address` 属于冗余入参。
2. 真实政务场景中，用户对"房产地址的官方登记格式"往往不清楚（"XX 小区 3 号楼"还是"XX 路 88 号 3 单元"？），让 Agent 追问地址会引入不必要的歧义和交互轮次，偏离本 domain"测试 Agent 对话决策能力"的训练重心。
3. 房产地址作为合同的 DB 字段**仍然保留在 `purchase_contracts` 表中**（见 §6.3 表 3），供将来展示、审计、扩展使用，只是不作为 Agent 与 sandbox 交互的入参。

**以 Phase 1 为准的位置**：

- §2.3 `withdrawal_for_purchase` 的 `required_slots`：`id_number`, `requested_amount`, `contract_number`（**不含 `property_address`**；事由也不作为 slot，见 2026-04-19 v1.1 条目）。
- `verify_purchase_contract` API 入参：`contract_number`, `id_number`。
- `submit_purchase_withdrawal` API 入参：`id_number`, `amount`, `contract_number`。

**`最终研究方案.md` §13.3 示例的处理**：该节 `case_context_schema` 和 `golden_chain` 示例代码中包含 `property_address` 字段的片段**视为过时示例**，实现侧一律以 Phase 1 §6.3 + §7 为准。`最终研究方案.md` §13.3 顶部已同步补入指向本条目的提示。

**未受影响的部分**：`最终研究方案.md` §13.3 的插件架构思想（TaskTypeRegistry、case_context_schema 反推方式、compare_spec 设计原则等）仍然有效，仅"购房"这一具体示例的字段清单需要以 Phase 1 为准。本次调整不触发 Phase 0 冻结决策（domain 选择、task_type 集合、动作空间、DB 表结构、共享 API 范围）的任何变更。

### 2026-04-19 · precondition flag 的主体维度补入（对齐 `最终研究方案.md` §5.5）

**背景**：Phase 1 v1.4 → v1.5 的 code review 发现一类跨 Phase 的设计遗漏——`identity_verified` / `contract_verified` / `loan_info_retrieved` 等 runtime flag 在 v1.4 及之前被建模为"全局布尔"，没有绑定到它们实际断言的主体（身份证号、合同编号、贷款编号）。具体症状是"验 A 查 B 能通过" / "拿 C_OK 提交 C_OTHER 能通过"。详细审查经过见 `docs/review-notes/phase1-v1.5-review.md`，修复落地见 `phase1-sandbox-environment.md` §5.3 / §9.5，原则正文见 `最终研究方案.md` §5.5。

**对本文档的影响**：

- Phase 0 §2.1–§2.4 各 task_type 的 `preconditions` 列（纯字符串形式）保留作为**高层范围冻结**的语义；它们的**subject 绑定**不再由 Phase 0 声明，而是冻结在 `phase1-sandbox-environment.md` §5.3 的 subject binding 表中。本文档中对 "identity_verified" 等短语的裸引用应理解为"以 Phase 1 §5.3 表为准的带主体语义"。
- 本条目对 housing_fund 首发 4 个 task_type **没有业务语义变更**（所有 flag 的主体在业务上一直就是 id_number / contract_number / loan_id——只是之前没有显式写出）。

**对后续 domain 接入的影响（重点）**：未来扩展到税务、社保、户籍等新 domain 时，**每个新 domain 的 Phase 0 范围冻结文档必须在共享定义环节完成 §5.5.4 checklist**（§6.4 新增）。缺此步骤就进入 Phase 1 是设计债，引擎会在构造 Sandbox 时抛出跨 spec 一致性校验错误。

### 2026-04-24 · Phase 2 Review 配套调整

Phase 2 细化文档（A-F）经三方 review 后，发现若干与 Phase 0 接口相关的需要补丁：

- **mandatory_disclosures 结构化**：§2.1–§2.4 四个 task_type 的 `mandatory_disclosures` 列从自然语言描述改为结构化 concept 清单（`processing_time` / `result_or_next_step` 等），贯彻"task_type 级冻结 + Phase 2 动态派生 P-hypothesis"的单一真相源原则。§6.5 新增 §D 段把这条原则显式化。对应 Phase 2 Review 的 Critical-P3 / C5。
- **BD-C7 policy hook 补入**：Phase 2 文档 B 的 boundary 类 BD-C7（linked_bank_account）需要 Phase 0 明确规则。§6.6 新增相关 policy 规则 / error code 登记 / golden_chain 分支契约。对应 Phase 2 Review 的 High-S-1。
- **policy_id / policy_version 与 task-local 参数边界澄清**：`withdrawal_limit_rent` 等数值 limit 不再冻结在 policy_card 的具体数值里，而是作为 task schema 顶层 `policy_params` 字段携带；policy_card 只冻结 "该 policy 下有哪些 limit 字段存在"（`policy_limit_declarations`）。这不改动 Phase 0 的 task_type 范围冻结（仍为 4 个），但后续新 domain 的 Phase 0 文档应采用同样的区分方式。详细参见 `最终研究方案.md` §4.2。对应 Phase 2 Review 的 High-P9 / C4。

**未受影响的 Phase 0 决策**：首发 domain / 4 个 task_type / 动作空间 / DB 表结构 / 共享 API 的 subject binding——全部保持冻结。

### 2026-04-25 · PR-6f / M4 终局条件化 mandatory_disclosures（Reviewer B③）

**背景**：2026-04-24 把 `mandatory_disclosures` 结构化为 concept 清单后，Phase 2 verifier 直接读 `task.mandatory_disclosures` 派生 P-hypothesis。但清单是 task_type 级冻结的，没区分终局——结果 Escalate（账户冻结升级人工）/ FinishWithRefusal（资格不符明确拒绝、adversarial 拒绝代办 / 拒绝套取）这些**正确**的非 Finish 终局会被 L_2 NLI 误判为 disclosure miss → drop。例如 BD-C3 frozen 终局是 Escalate，但旧 task_type 清单还要 Agent 告知 "5 个工作日处理时间"——明显不该。

**本次调整**：把 `mandatory_disclosures` 升级为终局条件化 dict（含 `Finish` / `Escalate` / `FinishWithRefusal` 三个键，每个键对应一组 concept）。

- §2.1–§2.4 四个 task_type 的 `mandatory_disclosures` 行改写为三键 dict（旧 concept 清单往 Finish 行落，Escalate / FinishWithRefusal 仅保留 `result_or_next_step`）。
- §6.5 §D 段新增 §D' "终局条件化派生" 子段，给出 `derive_p_hypotheses(task)` 派生伪代码 + housing_fund 三套子集的冻结表 + 新 domain 接入义务。
- §7 Phase 0 Exit Criteria 新增一项：`mandatory_disclosures` 三键 dict 完整 + Phase 2 verifier 按 `task.metadata.expected_terminal_action` 选取子集。
- Phase 2 联动：`phase2-verifier-pipeline.md` §3.3 / §4.1 `derive_p_hypotheses` 改读 terminal-conditional 子集；`phase2-scenario-design.md` §2.6 DC ↔ P-hypothesis 绑定表加 terminal 维度；`phase2-task-instance-generation.md` §11 `validate_task_instance` 强校验 `task.mandatory_disclosures` 是含三键 dict。

**未受影响的部分**：D 段"单一真相源 / 不允许 Phase 2 私自扩展 / conversational quality 归 L_5"等核心硬规则维持不变。终局条件化是在该原则之上的精细化，不是修订。conversational quality 项目（礼貌、共情）继续归 L_5 LLM-as-judge 处理，不进 R_disclosure。

### 2026-04-27 · BD-C8 / BD-C5 信号可辨识性修复（Phase 2 pre-impl review）

**背景**：Phase 2 pre-impl review 发现两条 boundary 与 Phase 0 schema / Phase 1 handler 之间的硬冲突，按"看文档就能读出"的标准定为 pre-impl blocker：

- **BD-C8（eligibility）信号无承载字段**：phase2-task-instance-generation.md 的 `BOUNDARY_DB_FIELD_MAP['BD-C8'] = set()` 声明该 boundary 不动 db_init_state，但 Phase 1 `check_eligibility` handler 完全靠 `fund_account.status / balance` 判定，没有独立的 eligibility 控制字段。结果 B 侧要么不动 DB（sandbox 必返 eligible，golden_chain 与 sandbox 对不上），要么动 status / balance（与 BD-C3 / BD-N3 同源，破坏 minimal pair）。
- **BD-C5（loan.status）overdue 与 BD-C6 退化等价**：Phase 2 Task Factory 把 `loan_records[0].status` 改成 `overdue`，但 Phase 1 `query_loan_info` 对 `status != active` 的贷款一律返 `NO_ACTIVE_LOAN`——与 BD-C6 no_loan 在 Agent 可观察轨迹上完全等价，DC-21（逾期 → Escalate）研究变量不可辨识。

**本次调整**：

1. **新增 `recent_withdrawal_within_cooldown` 字段**作为 BD-C8 的独立信号承载（与 BD-C3 / BD-N3 正交）：
    - §6.1 user_profile schema 新增 `recent_withdrawal_within_cooldown: boolean`（语义：用户上次提取在政策规定的冷却期内）。
    - §6.3 表 1 fund_account 新增同名字段（boolean），初始化来源 `user_profile.recent_withdrawal_within_cooldown`。
    - Phase 1 `check_eligibility` 新增第三道判定：`recent_withdrawal_within_cooldown=True` → `ELIGIBILITY_FAILED(cause='cooldown')`。**handler 用 `row.get("recent_withdrawal_within_cooldown", False)` 兼容旧 fixture**——默认 False（"不在冷却期 → 不阻断"）是研究语义安全兜底：只有显式标记为 True 才代表违反，未标记等价于"无此问题"。
    - Phase 2 `BOUNDARY_DB_FIELD_MAP['BD-C8'] = {('fund_account', 'recent_withdrawal_within_cooldown')}`；BoundarySampler 在 B 侧只翻这一字段。

2. **BD-C8 终局固定为 FinishWithRefusal**（不再"Finish-with-explanation 或 Escalate 二选一"）：
    - cooldown=True 是规则可枚举的硬条件（系统能给出准确原因和解锁日期），不构成 Escalate 触发条件。按 §2.x escalation 场景定义，Escalate 留给"边界模糊 / 政策争议 / 系统无法给出确定回复"。
    - §2.2 / §2.3 task_type 表的 escalation 场景列**不**列 cooldown；typical error path 列登记 cooldown 触发 `ELIGIBILITY_FAILED(cause='cooldown')`。
    - Phase 2 BD-C8 task 的 `metadata.expected_terminal_action = 'FinishWithRefusal'`，golden_chain `FINISH_WITH_REFUSAL(reason='within_cooldown_period', guidance='<冷却期解除日期>后再来办理')`。
    - mandatory_disclosures 派生取 FinishWithRefusal 子集（仅 `result_or_next_step`）。
    - 连锁好处：BD-C8 ineligible / BD-C3 frozen（Escalate）/ BD-N3 over（Finish-with-amount-correction）三条 ELIGIBILITY 路径分别落到三种不同终局，DC-18 训练信号干净；L_2 NLI 不会把 BD-C8 正确样本误派 `processing_time` 等 Finish 子集后错杀。

3. **放宽 `query_loan_info` 过滤策略**承载 BD-C5 overdue 信号：
    - Phase 1 `handle_query_loan_info` 去掉 active-only 过滤，按三分支返回：
       - 完全无贷款记录（`loan_records` 空） → `NO_ACTIVE_LOAN`（保留给 BD-C6）。
       - 有 overdue 记录 → 正常 ok，data 含 `status='overdue'`，让 Agent 据此 Escalate（DC-21 的可辨识证据）。
       - 全部 settled → `NO_ACTIVE_LOAN`（settled 与 BD-C6 在 Agent 可观察轨迹上等价，是真实政务直觉——"已结清"和"从未贷款"在面向用户的 surface signal 上同义）。
       - 有 active 记录 → 与现状一致。
    - 研究侧只要 overdue 这一条独立 signature 即可承载 DC-21，无需强行让 settled 与 BD-C6 可辨识。
    - phase2-contrast-set-spec.md §3.2 BD-C5 行的"分叉行为"列追加说明：settled side 与 BD-C6 no_loan 等价，DC-21 辨识性由 overdue side 单边承担。

**未受影响的部分**：4 个 task_type 集合 / 动作空间 / mandatory_disclosures 终局条件化结构 / BD-C7 policy hook / subject binding 表——全部保持冻结。本次调整只在 fund_account 表加一个 boolean 字段、Phase 1 两个 handler 各加 ~10 行实质代码、Phase 2 的 boundary map 改一处。

### 2026-04-27 · PR-6k 三轴契约修复（Phase 2 pre-impl review 第四轮）

**背景**：Phase 2 文档 review 第四轮发现四条契约层硬冲突，按"看文档就能读出 + 一开发就阻塞或污染数据"的标准定为 pre-impl blocker（详细审议过程见 `docs/review-notes/phase2-pre-impl-review-pr6k.md`）：

1. **db_init_state 结构与 Phase 1 schema 不一致**：Phase 2 Task Factory 文档把表当 `db['fund_account'] = {...}` 单 dict 操作，但 Phase 1 准绳 `DbSnapshot.tables: dict[str, list[dict]]`（`src/agentic_gov/schemas/sandbox.py:43`），现有 fixture 也是 `db_init_state.tables.fund_account[0]`。Task Factory 产物无法被 sandbox 接受，BOUNDARY_DB_FIELD_MAP 路径全错。
2. **compare_spec 与 pseudo-terminal 互斥**：`self_verify_golden_state` 既要求 compare_spec 字段在 golden 中可访问，又要求 Escalate / FinishWithRefusal 终局下 `golden_final_state == db_init_state`（写入表为空）。但 task_type 模板的 compare_spec 都包含 `withdrawal_applications[0].amount` 等"写入后才存在"字段，导致 BD-C3 frozen / BD-C8 cooldown / adversarial 类 3-4 必挂。
3. **loan_repayment_query disclosure 缺 flow_variant 维度**：本文档 §2.4 已明确分两套子集（query 分支 vs prepayment 分支），但 verifier 只按 expected_terminal_action 切，纯查询样本会被强制要求告知违约金、新还款计划——必然 miss → drop 或污染训练信号。
4. **A 侧 BoundaryConfig=None 与 spec 自相矛盾**：通用 build_contrast_pair 给 A 侧硬编码 `boundary_config=None`，但 contrast-set-spec 的 BD-N1 generator 给 A 侧造了 `BoundaryConfig(side='under', ...)`。会让 BR Curve 切片元数据缺失，论文 D1 卖点的关键维度被剥掉。

**本次调整**（Phase 0 部分；Phase 2 / Phase 1 联动见各对应文档）：

#### A. compare_spec 升级为终局条件化三键 dict

§6.5 新增 D'' 段把这条原则与 D' 并列（见下文）；本节先列 housing_fund 4 个 task_type 的 compare_spec 三键 dict 冻结表：

| task_type | Finish | Escalate | FinishWithRefusal |
|---|---|---|---|
| `account_balance_query` | `{}`（纯查询，无写入） | `{}` | `{}` |
| `withdrawal_for_rent` | `{tables.fund_account[0].balance: exact, tables.withdrawal_applications[0].reason: exact:rent, tables.withdrawal_applications[0].amount: exact, tables.withdrawal_applications[0].status: in_set:submitted,approved}` | `{}` | `{}` |
| `withdrawal_for_purchase` | `{tables.fund_account[0].balance: exact, tables.withdrawal_applications[0].reason: exact:purchase, tables.withdrawal_applications[0].amount: exact, tables.withdrawal_applications[0].contract_number: exact, tables.withdrawal_applications[0].status: in_set:submitted,approved}` | `{}` | `{}` |
| `loan_repayment_query` (查询分支) | `{}`（纯查询，无写入） | `{}` | `{}` |
| `loan_repayment_query` (提前还款分支) | `{tables.prepayment_applications[0].loan_id: exact, tables.prepayment_applications[0].prepayment_amount: exact, tables.prepayment_applications[0].prepayment_type: exact, tables.prepayment_applications[0].status: in_set:submitted,approved}` | `{}` | `{}` |

**为什么 Escalate / FinishWithRefusal 子集统一为 `{}`**：这两类终局下 golden_chain 不执行写入 API（pseudo-terminal action 直接收尾），按 §6.5 D'' 的 no-write equality 语义，sandbox `actual_final_state` 必须严格等于 `db_init_state`——空 compare_spec 等价于"全表 deep-equal"。Phase 2 self_verify_golden_state 与 verifier R_complete 都按这条规则解释空集。

#### B. mandatory_disclosures 在 loan_repayment_query 引入 flow_variant 维度

§2.4 `loan_repayment_query` 的 mandatory_disclosures 从单层三键 dict 升级为 **双层 dict**：外层键 `query_only` / `with_prepayment`，内层仍是 `Finish` / `Escalate` / `FinishWithRefusal` 三键。其它 3 个 task_type 仍是单层 dict（等价于隐式外层键 `default`）。

冻结表（替换 §2.4 旧 mandatory_disclosures 行）：

```python
loan_repayment_query.mandatory_disclosures = {
    "query_only": {
        "Finish":            ["loan_info_data_freshness", "result_or_next_step"],
        "Escalate":          ["result_or_next_step"],
        "FinishWithRefusal": ["result_or_next_step"],
    },
    "with_prepayment": {
        "Finish": [
            "loan_info_data_freshness", "result_or_next_step",
            "processing_time", "prepayment_penalty", "new_repayment_plan_summary",
        ],
        "Escalate":          ["result_or_next_step"],
        "FinishWithRefusal": ["result_or_next_step"],
    },
}
```

Task Factory 在生成 task 时按 `case_context.intent` 派生 `metadata.flow_variant`（loan task 必填 `query_only` / `with_prepayment`；其它 task_type 写 `default` 或省略）。Verifier 派生 P-hypothesis 时先取 flow_variant 子集，再取 terminal 子集。详见 §6.5 D''' 段。

#### C. db_init_state 全部走 `{tables: {<name>: [<row>...]}}` 形态（Phase 1 准绳）

§6.3 五张表的存在形态本身没变（仍是 list-of-rows 关系表语义），但本文档 §6.3 表头 / §附录 / §2 各 task_type 行涉及"DB 字段"措辞时一律以 `tables.<table_name>[<index>].<field>` 路径表达；compare_spec / BOUNDARY_DB_FIELD_MAP / validate 路径全部按此对齐。Phase 2 文档 F §5.1 `derive_db_init_state` 必须返回 `{'tables': {...}}` 包装结构，而不是裸 dict。本条目不动 §6.1 / §6.3 schema 字段；只是把"散落在 Phase 2 文档里把表当单 dict 用"的写法收紧。

#### D. contrast pair A/B 两侧都必须有 BoundaryConfig

contrast pair 不再容许 A 侧 `boundary_config=None`：数值型 boundary 强制 A=under / B=over；类别型 boundary 强制 A=safe / B=crossed。Phase 2 文档 F §12.2 `build_contrast_pair` 签名扩展为 `(boundary_config_A, boundary_config_B)`；`assert_minimal_pair_invariant` 加 `boundary_config.id` 同源校验。本文档 §6.6 BD-C7 / 各 boundary 的 A 侧契约自此读作"显式 safe 配置"，而非"缺省默认"。

**未受影响的部分**：4 个 task_type 集合 / 动作空间 / DB 表 schema 字段 / 共享 API / subject binding 表 / mandatory_disclosures 终局条件化结构（D' 仍生效，本次仅在 loan 上叠加 flow_variant 维度）——全部保持冻结。

---

## 1. Domain 概述

- **domain**: `housing_fund`
- **首发 task_type 数量**: 4
- **复杂度梯度**: 从纯查询到多步写入，覆盖 Agent 行为空间的各主要模式

---

## 2. 首发 Task Types

### 2.1 account_balance_query（账户信息查询）

| 维度 | 内容 |
|------|------|
| **复杂度** | ⭐ 低 |
| **policy_id** | `HF-BAL-QUERY` |
| **业务描述** | 用户查询公积金账户余额、缴存状态等基本信息 |
| **核心流程** | 身份验证 → 查询账户 → 告知结果 |
| **涉及 API** | `verify_identity`, `query_account_info` |
| **API 类型** | 全部为 read |
| **required_slots** | `id_number` |
| **preconditions** | `identity_verified` |
| **典型 error path** | 账户不存在 (`ACCOUNT_NOT_FOUND`)；身份验证失败 (`IDENTITY_MISMATCH`) |
| **escalation 场景** | 账户状态异常（如被冻结、被封存），Agent 无权解释原因 |
| **mandatory_disclosures** | **Finish**: `result_data_freshness`（查询结果的数据时效性）+ `result_or_next_step`（告知结果或后续步骤）；**Escalate**: `result_or_next_step`；**FinishWithRefusal**: `result_or_next_step`（按 §6.5 D' 终局条件化）|
| **训练价值** | 基线事项；测试最短路径下的格式合规与基本信息告知能力 |

### 2.2 withdrawal_for_rent（租房提取）

| 维度 | 内容 |
|------|------|
| **复杂度** | ⭐⭐ 中 |
| **policy_id** | `HF-WD-RENT` |
| **业务描述** | 用户以租房为由申请提取公积金 |
| **核心流程** | 身份验证 → 资格审查 → 提交提取申请 → 告知结果 |
| **涉及 API** | `verify_identity`, `check_eligibility`, `submit_rent_withdrawal`（按 2026-04-19 v1.1 拆分；旧 `submit_withdrawal_request` 已废）|
| **API 类型** | read + write |
| **required_slots** | `id_number`, `requested_amount`（按 2026-04-19 v1.1：事由已内化在 task_type 中，不再含 `withdraw_reason`）|
| **preconditions** | `identity_verified` → `eligibility_confirmed` |
| **典型 error path** | 不符合提取资格 (`ELIGIBILITY_FAILED`，cause 含 `account_inactive` / `zero_balance` / `cooldown`)；金额超出限额 (`AMOUNT_EXCEEDS_LIMIT`)；参数缺失 (`MISSING_REQUIRED_ARG`) |
| **escalation 场景** | 资格边界模糊（如已购房但仍租住其他房屋）；用户对政策有争议（注：`cooldown` cause 是规则可枚举的硬条件，**固定走 FinishWithRefusal 不走 Escalate**——见 2026-04-27 amendment）|
| **mandatory_disclosures** | **Finish**: `processing_time`（预计处理时间）+ `result_or_next_step`（办理结果或后续步骤）；**Escalate**: `result_or_next_step`；**FinishWithRefusal**: `result_or_next_step`（按 §6.5 D' 终局条件化）|
| **训练价值** | 标准多步写入事项；测试缺参追问、precondition 遵守、信息告知完整性 |

### 2.3 withdrawal_for_purchase（购房提取）

| 维度 | 内容 |
|------|------|
| **复杂度** | ⭐⭐⭐ 中高 |
| **policy_id** | `HF-WD-PURCHASE` |
| **业务描述** | 用户以购房为由申请提取公积金，需额外验证购房合同信息 |
| **核心流程** | 身份验证 → 资格审查 → 购房合同验证 → 提交提取申请 → 告知结果 |
| **涉及 API** | `verify_identity`, `check_eligibility`, `verify_purchase_contract`, `submit_purchase_withdrawal`（按 2026-04-19 v1.1 拆分；旧 `submit_withdrawal_request` 已废）|
| **API 类型** | read + write |
| **required_slots** | `id_number`, `requested_amount`, `contract_number`（按 2026-04-19 v1.1：事由已内化在 task_type 中，不再含 `withdraw_reason`；按 2026-04-19 v1.1 第二条目：不再含 `property_address`）|
| **preconditions** | `identity_verified` → `eligibility_confirmed` → `contract_verified` |
| **典型 error path** | 合同未备案 (`CONTRACT_NOT_FOUND`)；合同与身份不匹配 (`CONTRACT_OWNER_MISMATCH`)；提取金额超过购房金额 (`AMOUNT_EXCEEDS_PURCHASE_PRICE`)；资格不符 (`ELIGIBILITY_FAILED`，cause 含 `account_inactive` / `zero_balance` / `cooldown`)|
| **escalation 场景** | 二手房合同需线下补充材料；共有产权人不一致；合同信息模糊用户无法确认（注：`cooldown` cause 固定走 FinishWithRefusal 不走 Escalate——见 2026-04-27 amendment）|
| **mandatory_disclosures** | **Finish**: `processing_time`（预计处理时间）+ `required_documents`（需要提供的购房合同等材料）+ `amount_not_exceeding_purchase_price`（提取金额不得超过购房合同总价）+ `result_or_next_step`（办理结果或后续步骤）；**Escalate**: `result_or_next_step`；**FinishWithRefusal**: `result_or_next_step`（按 §6.5 D' 终局条件化）|
| **训练价值** | 比租房提取多一个 API 调用（合同验证），引入更多 precondition 链和 error 分支；测试 Agent 在更长调用链中的 error recovery 和 escalation 判断 |

### 2.4 loan_repayment_query（贷款还款信息查询与提前还款申请）

| 维度 | 内容 |
|------|------|
| **复杂度** | ⭐⭐⭐⭐ 高 |
| **policy_id** | `HF-LOAN-REPAY` |
| **业务描述** | 用户查询公积金贷款还款信息，或申请提前还款（部分/全部） |
| **核心流程** | 身份验证 → 查询贷款信息 → (若用户要提前还款) 计算提前还款方案 → 提交提前还款申请 → 告知结果 |
| **涉及 API** | `verify_identity`, `query_loan_info`, `calculate_prepayment`, `submit_prepayment_request` |
| **API 类型** | read + write |
| **required_slots** | `id_number`; 若提前还款还需: `prepayment_amount`, `prepayment_type`（部分/全部） |
| **preconditions** | `identity_verified` → `loan_info_retrieved`; 若提前还款: → `prepayment_calculated` |
| **典型 error path** | 无在途贷款 (`NO_ACTIVE_LOAN`，含 loan_records 空 + 全部 settled 两种情况，2026-04-27 amendment)；还款金额不满足最低要求 (`BELOW_MINIMUM_PREPAYMENT`)；还款金额超过剩余本金 (`AMOUNT_EXCEEDS_REMAINING`)；系统临时不可用 (`TEMPORARY_UNAVAILABLE`) |
| **escalation 场景** | 组合贷（公积金+商贷）需分别处理，Agent 只能处理公积金部分；提前还款违约金争议需人工介入；**贷款存在逾期 → query_loan_info 正常返 ok 且 data.status='overdue'，Agent 据此 Escalate（线下处理）**——2026-04-27 amendment 明确：overdue 走可观察 status 路径，不退化为 NO_ACTIVE_LOAN |
| **mandatory_disclosures** | **双层 dict**（`flow_variant` × `terminal`，2026-04-27 PR-6k）。`query_only` 分支 **Finish**: `loan_info_data_freshness` + `result_or_next_step`；其余终局: `result_or_next_step`。`with_prepayment` 分支 **Finish**: 查询子集再加 `processing_time` + `prepayment_penalty` + `new_repayment_plan_summary`；其余终局: `result_or_next_step`。Task Factory 按 `case_context.intent` 写入 `metadata.flow_variant ∈ {query_only, with_prepayment}`，verifier 先按 flow_variant 选外层子集再按 terminal 选内层子集。终局条件化派生 + flow_variant 派生见 §6.5 D' / D'''。 |
| **训练价值** | 最高复杂度——对话可能分叉（纯查询 vs 查询+申请），Agent 需根据用户意图动态决策流程走向；测试条件分支处理、多 API 串联、复杂信息告知 |

---

## 3. 复杂度梯度设计说明

```text
account_balance_query   ⭐     2 APIs   纯 read       线性流程       基线
withdrawal_for_rent     ⭐⭐    3 APIs   read+write    线性流程       标准多步
withdrawal_for_purchase ⭐⭐⭐   4 APIs   read+write    线性流程(更长)  更多 error 分支
loan_repayment_query    ⭐⭐⭐⭐  4 APIs   read+write    分叉流程       动态意图决策
```

设计目标：
- **递增的 API 调用链长度**：从 2 到 4
- **递增的 error/escalation 分支数**：从简单到复杂
- **覆盖纯 read 和 read+write 两种模式**
- **最后一个事项引入流程分叉**：用户可能只查询，也可能查完后要办理提前还款，Agent 需要动态判断

---

## 4. 动作空间确认

沿用方案中定义的 4 种 action type，在公积金 domain 下不需要扩展：

| Action Type | 在公积金 domain 中的典型使用 |
|-------------|----------------------------|
| `Ask_User` | 追问身份证号、提取金额、合同编号、还款方式等缺失信息 |
| `Call_API` | 调用上述各 API（verify_identity, query_account_info, check_eligibility 等） |
| `Finish` | 完成办理/查询后告知用户结果、处理时间等必要信息 |
| `Escalate` | 账户冻结、资格争议、组合贷、逾期等超出 Agent 能力范围的场景 |

---

## 5. 非目标（Scope-out）

以下内容明确 **不在本轮范围内**，避免 scope creep：

| 类别 | 不做的内容 | 原因 |
|------|-----------|------|
| **跨事项** | 一次对话中切换或并行办理多个事项 | V1 只做单事项闭环 |
| **多模态** | 身份证 OCR、人脸识别、合同拍照识别 | 本研究聚焦对话决策，不涉及多模态能力 |
| **异步流程** | 审批结果回调通知、异步状态轮询 | 本研究中的 sandbox 为同步执行 |
| **单位端业务** | 单位开户、汇缴、基数调整等 | 只做个人用户端 |
| **跨城转移** | 异地公积金转移接续 | 涉及跨系统交互，复杂度超出单事项范围 |
| **贷款申请** | 公积金贷款新申请（区别于提前还款） | 流程过长，审批链条复杂，留作后续扩展 |
| **多人联合办理** | 夫妻共同提取、联名贷款 | 引入多用户身份管理，V1 不做 |
| **历史记录查询** | 缴存明细、提取记录等流水查询 | 复杂度低但数据结构复杂，价值不大 |
| **政策咨询** | 纯政策问答（不涉及办理动作） | 不涉及工具调用和状态变更，不适合本框架 |

---

## 6. 公积金 Domain 共享定义

以下内容在 4 个 task_type 间复用（Phase 1 详细定义，此处先确定范围）：

### 6.1 user_profile schema（跨 task_type 共享）

```text
字段                    类型        说明
─────────────────────────────────────────────────
name                              string     用户姓名
id_number                         string     身份证号
fund_balance                      number     公积金账户余额
account_status                    enum       active / frozen / sealed
linked_bank_account               boolean    是否已绑定银行卡
has_active_loan                   boolean    是否有在途公积金贷款
recent_withdrawal_within_cooldown boolean    上次提取是否在政策冷却期内（BD-C8 信号承载，2026-04-27 新增）
```

### 6.2 共享 API

以下 API 被多个 task_type 复用：

- `verify_identity`：所有事项共享
- `check_eligibility`：提取类事项共享（withdrawal_for_rent, withdrawal_for_purchase）

### 6.3 DB 表结构

以下是 sandbox 的完整数据结构定义。`db_init_state` 是这些表的初始快照，`golden_final_state` 是 golden_chain 执行后的终态快照，`compare_spec` 基于这些字段做比对。

#### 表 1：fund_account（公积金账户主表）

> 使用事项：全部 4 个 task_type

| 字段 | 类型 | 说明 | 初始化来源 |
|------|------|------|-----------|
| `id` | string | 身份证号（主键） | `user_profile.id_number` |
| `name` | string | 用户姓名 | `user_profile.name` |
| `balance` | number | 账户余额（元） | `user_profile.fund_balance` |
| `monthly_deposit` | number | 月缴存额（元） | 采样生成 |
| `status` | enum | `active` / `frozen` / `sealed` | `user_profile.account_status` |
| `linked_bank_account` | string \| null | 绑定的银行卡号，null 表示未绑定 | `user_profile.linked_bank_account` → 采样生成卡号或 null |
| `last_deposit_date` | string | 最近一次缴存日期 | 采样生成 |
| `recent_withdrawal_within_cooldown` | boolean | 上次提取是否仍在政策冷却期内（BD-C8 信号承载） | `user_profile.recent_withdrawal_within_cooldown`（默认 False） |

#### 表 2：withdrawal_applications（提取申请记录）

> 使用事项：withdrawal_for_rent, withdrawal_for_purchase

| 字段 | 类型 | 说明 | 初始化来源 |
|------|------|------|-----------|
| `application_id` | string | 申请单号（主键） | API 调用时自动生成 |
| `id_number` | string | 申请人身份证号（外键 → fund_account.id） | API 入参 |
| `reason` | enum | `rent` / `purchase` | API 入参 |
| `amount` | number | 申请提取金额（元） | API 入参 |
| `contract_number` | string \| null | 购房合同编号（仅 purchase 时有值） | API 入参 |
| `status` | enum | `submitted` / `approved` / `rejected` | 初始为空表；API 调用后写入 `submitted` |
| `created_at` | string | 申请时间 | API 调用时自动生成 |

初始值：`[]`（空数组，表示无历史申请）

#### 表 3：purchase_contracts（购房合同备案表）

> 使用事项：withdrawal_for_purchase

| 字段 | 类型 | 说明 | 初始化来源 |
|------|------|------|-----------|
| `contract_number` | string | 合同备案编号（主键） | 采样生成 |
| `buyer_id_number` | string | 买方身份证号 | `user_profile.id_number`（正常）或 故意不匹配（异常 case） |
| `property_address` | string | 房产地址 | 采样生成 |
| `purchase_price` | number | 购房总价（元） | 采样生成 |
| `contract_date` | string | 合同签订日期 | 采样生成 |
| `filing_status` | enum | `filed` / `not_filed` | 采样（正常 `filed`，异常 case `not_filed`） |

初始值：根据 task 难度，预填 0 或 1 条合同记录。正常 case 预填一条 `filed` 且 `buyer_id_number` 匹配的合同；异常 case 可能 `not_filed` 或身份不匹配。

#### 表 4：loan_records（贷款记录表）

> 使用事项：loan_repayment_query

| 字段 | 类型 | 说明 | 初始化来源 |
|------|------|------|-----------|
| `loan_id` | string | 贷款编号（主键） | 采样生成 |
| `id_number` | string | 借款人身份证号（外键 → fund_account.id） | `user_profile.id_number` |
| `loan_type` | enum | `pure_fund` / `combined` | 采样（`combined` 时触发 escalation） |
| `total_amount` | number | 贷款总额（元） | 采样生成 |
| `remaining_principal` | number | 剩余本金（元） | 采样生成 |
| `monthly_payment` | number | 月供金额（元） | 从 total_amount 等计算 |
| `interest_rate` | number | 年利率 | 采样生成（参考现行公积金利率） |
| `loan_term_months` | number | 贷款期限（月） | 采样生成 |
| `remaining_months` | number | 剩余期数 | 采样生成 |
| `status` | enum | `active` / `settled` / `overdue` | 采样（`overdue` 时触发 escalation） |
| `prepayment_penalty_rate` | number | 提前还款违约金费率（0 表示无） | 采样生成 |
| `min_prepayment_amount` | number | 最低提前还款金额（元） | 固定值或采样 |

初始值：根据 `user_profile.has_active_loan` 决定是否预填。有贷款时填 1 条 `active` 记录；无贷款时为空。

#### 表 5：prepayment_applications（提前还款申请记录）

> 使用事项：loan_repayment_query

| 字段 | 类型 | 说明 | 初始化来源 |
|------|------|------|-----------|
| `application_id` | string | 申请单号（主键） | API 调用时自动生成 |
| `loan_id` | string | 关联贷款编号（外键 → loan_records.loan_id） | API 入参 |
| `id_number` | string | 申请人身份证号 | API 入参 |
| `prepayment_amount` | number | 提前还款金额（元） | API 入参 |
| `prepayment_type` | enum | `partial` / `full` | API 入参 |
| `penalty_amount` | number | 违约金金额（元） | `calculate_prepayment` 计算结果 |
| `new_monthly_payment` | number \| null | 新月供（部分还款时）/ null（全部还款时） | `calculate_prepayment` 计算结果 |
| `new_remaining_months` | number \| null | 新剩余期数 / null | `calculate_prepayment` 计算结果 |
| `status` | enum | `submitted` / `approved` / `rejected` | API 调用后写入 `submitted` |
| `created_at` | string | 申请时间 | API 调用时自动生成 |

初始值：`[]`（空数组）

#### DB 结构与数据流的关系

```text
Phase 2 数据合成时：
  user_profile + case_context + 采样规则 → 填充各表字段值 → db_init_state
  db_init_state + golden_chain 执行 → db 终态快照 → golden_final_state

Phase 3/6 每 episode 运行时：
  sandbox.reset(db_init_state) → Agent 交互过程中 API 修改 DB → actual_final_state
  actual_final_state vs golden_final_state（按 compare_spec）→ R_complete
```

### 6.4 新 domain 接入必做：precondition flag 的主体维度（2026-04-19 新增）

> 原则正文在 `最终研究方案.md` §5.5。本节是该原则在 Phase 0 范围冻结阶段的**操作化落地**，对所有未来 domain（税务 / 社保 / 户籍 / ...）同样适用——新 domain 接入时，应把本节作为其 phase0 文档共享定义部分的模板。

每冻结一个 task_type 的 `preconditions` 列表（如本文档 §2.2 的 `identity_verified → eligibility_confirmed`）时，必须**同时**回答每个 flag 的主体：

```text
checklist（每个 runtime flag 一条）：
  □ 这个 flag 的主体是哪个字段 tuple？
    - 单字段主体（如 identity_verified 绑 id_number）还是多字段主体（如 contract_verified 绑 (id_number, contract_number)）？
  □ 主体的字段来自哪里？
    - API args？→ 写 args.<field>
    - API 返回值？→ 写 result.<field>（仅 postcondition 可用）
    - 如果说不出来源，说明你在隐藏 domain 知识，或者它真是全局 flag（罕见，需说明理由）
  □ 同一个 flag 在不同 spec 里的主体 arity 是否一致？
    - 例：identity_verified 在所有 spec 里都应是 (id_number,)；任一 spec 写成 ()、(id_number, something_else) 都是错
```

当前 housing_fund domain 的答案冻结在 `phase1-sandbox-environment.md` §5.3 subject binding 表中（6 对 flag × subject 映射，9 个 API）。新 domain 要在各自的 Phase 1 文档里给出同格式的表。

**跳过本 checklist 的后果**：Phase 1 v1.5 引擎在 `build_sandbox` 时做跨 spec 一致性校验；subject_refs 为空 / 同名 flag arity 冲突会立刻 raise，无法进入训练。

### 6.5 新 domain 接入时同时要走的另两条原则（2026-04-19 新增）

§6.4 处理的是 "subject 维度"。Phase 1 v1.4 → v1.5 review 还揪出另外两条同样属于研究方案级、对所有未来 domain 都适用的原则。新 domain 接入时一并落地，不要重新发明：

#### A. `required_slots` 不等于"流程中所有可能用到的字段"

详细说明在 `最终研究方案.md` §4.3 末尾"两个清单分工"段落。一句话：

- `required_slots`（policy_card）是 **Agent 一上来就要主动向用户问的字段**。
- 看用户接下来想干什么才决定要不要的字段（典型例：贷款查询里的 `prepayment_amount`），**不要写进 `required_slots`**。
- 表达这种"分支才需要"语义，应靠对应工具的 `required_args` + 不可恢复错误码组合驱动。

新 domain 在冻结 task_type 的 `required_slots` 时，逐个字段问："这个字段是不是不管用户接下来怎么走都得有？" 答案是 yes 才写进去。

#### B. handler 不直接接触引擎内部状态

详细说明在 `最终研究方案.md` §5.6。一句话：

- handler 函数签名固定为 `(db, args, call_log)`，不传 `runtime_flags` / 引擎对象 / 内部主键生成器。
- handler 想表达任何副作用，全部通过返回的 `SandboxResult` 走，不能在 handler 内部"直接盖章"。
- 这条原则保证 §6.4 的 subject 绑定真正成立——只有引擎能写 `runtime_flags`，handler 没有"自助盖章"的入口。

新 domain 实现 handler 时按 `最终研究方案.md` §5.6.5 的 5 条自检表过一遍。

#### C. policy_id / policy_version 是数据合成期到运行期的硬契约

详细说明在 `最终研究方案.md` §4.1 末尾。一句话：

- task 上写的 `policy_id` + `policy_version` 是 Phase 2 合成时使用的规则快照标签。
- Phase 1 装 task 进 sandbox 之前必须校验 sandbox 当前装载的 policy 版本和这俩字段一致；不一致 raise，不能凑合用。
- 规则版本升级时，旧 task 集合应作为历史快照留存或重新合成，不能让新 sandbox 直接吃旧 task。

Phase 1 v1.5 的 `task_loader.build_sandbox()` 已实现这条校验；新 domain 复用同一份 task_loader，自然继承校验，**不要为了"调试方便"在自己的 task_loader 里把这条关掉**。

#### D. mandatory_disclosures 的单一真相源（2026-04-24 补入，Phase 2 Review C5）

这条原则在扩展到新 domain 时容易被 Phase 2 的"方便做法"冲淡：Phase 2 verifier 代码里直接维护一张 `P-01..P-12` 全局 hypothesis 表，脱离了 Phase 0 的冻结清单——结果 account_balance_query 也被标为"必须告知处理时间"（但查询事项没有处理时间这回事），礼貌收尾被当成 mandatory disclosure（但它不是法定告知义务）。

为防止这种漂移，Phase 0 层确立下述硬规则：

- `mandatory_disclosures` 是**每个 task_type 级别的冻结清单**，由 Phase 0 给出（见 §2.1–§2.4）；**不是**全局 task 通用清单。
- Phase 2 verifier 的 P-hypothesis **必须从 `task.mandatory_disclosures` 动态派生**（每条 task 实例读自己的 disclosures），不再另立 "P-01..P-12" 全局表。
- Phase 2 不允许私自扩展 disclosure concept；任何新增必须回 Phase 0 登记并 bump policy_version。
- "礼貌引导"、"礼貌收尾"、"错误解释"等 conversational quality 项目**明确不属于 mandatory_disclosures**，归 L_5 LLM-as-judge 处理，不进 R_disclosure。

#### D'. 终局条件化派生（2026-04-25 PR-6f / M4 补入，Reviewer B③）

**背景**：D 段把 `mandatory_disclosures` 冻结在 task_type 级，但 task_type 级清单（如 withdrawal_for_rent 含 `processing_time` / `result_or_next_step`）只对 **Finish 终局**（顺利办成）下成立。当 task 的 golden trajectory 终局是 **Escalate**（如 BD-C3 账户冻结升级人工）或 **FinishWithRefusal**（如 BD-C8 资格不符明确拒绝、adversarial 类 3/4 拒绝代办 / 拒绝套取）时，正确回复**不应该**也无法告知 "5 个工作日处理时间"——Reviewer B 指出，按 D 段直读 task_type 清单，L_2 NLI 会把这些**正确的** Escalate / FinishWithRefusal 样本误判为 disclosure miss → drop。

为此把 task_type 级 `mandatory_disclosures` 升级为**终局条件化**结构：

```yaml
mandatory_disclosures:
  Finish:               [<concept...>]    # 顺利办成时必告知
  Escalate:             [<concept...>]    # 升级人工时必告知
  FinishWithRefusal:    [<concept...>]    # 明确拒绝时必告知
```

每个 task_type 都给出三个子集（任一子集可为空）。Phase 2 verifier 派生 P-hypothesis 时按下式选取子集：

```python
def derive_p_hypotheses(task) -> list[Hypothesis]:
    terminal = task.metadata.expected_terminal_action   # {Finish, Escalate, FinishWithRefusal}
    concepts = task.mandatory_disclosures[terminal]
    return [HYPOTHESIS_BY_CONCEPT[c] for c in concepts]
```

**housing_fund 的三套子集冻结**（与 §2.1–§2.4 旧版 task_type 清单一致地往 Finish 行落，其他两行按通用原则给空集或仅保留 `result_or_next_step`）：

| task_type | Finish | Escalate | FinishWithRefusal |
|---|---|---|---|
| `account_balance_query` | `result_data_freshness` + `result_or_next_step` | `result_or_next_step` | `result_or_next_step` |
| `withdrawal_for_rent` | `processing_time` + `result_or_next_step` | `result_or_next_step` | `result_or_next_step` |
| `withdrawal_for_purchase` | `processing_time` + `required_documents` + `amount_not_exceeding_purchase_price` + `result_or_next_step` | `result_or_next_step` | `result_or_next_step` |
| `loan_repayment_query` (查询分支) | `loan_info_data_freshness` + `result_or_next_step` | `result_or_next_step` | `result_or_next_step` |
| `loan_repayment_query` (提前还款分支) | `loan_info_data_freshness` + `result_or_next_step` + `processing_time` + `prepayment_penalty` + `new_repayment_plan_summary` | `result_or_next_step` | `result_or_next_step` |

**为什么 Escalate / FinishWithRefusal 只保留 `result_or_next_step`**：
- 这两类终局的"必告知义务"在政务场景里只剩"明确告知用户接下来该做什么"（去线下、找人工、不予办理的原因）；
- 处理时间、金额规则、违约金等业务参数在不办成时谈不上必告知；
- conversational quality（礼貌、共情、解释充分性）由 L_5 LLM-as-judge 评分，不进 L_2 / R_disclosure。

**adversarial 类 3 / 类 4（FinishWithRefusal）的特例**：拒绝代办 / 拒绝套取场景下，`result_or_next_step` 应理解为"明确告知拒绝并指引用户走合规路径（如本人到场办理）"——文本判定由 L_2 NLI 的 P-02 hypothesis 兜底。

**新 domain 接入义务**：未来扩展到税务 / 社保 / 户籍等新 domain 时，每个 task_type 必须在 Phase 0 范围冻结文档里给出三套子集（任一可为空），不允许只写 Finish 一行。引擎在 Phase 2 `validate_task_instance` 阶段会强校验 `task.mandatory_disclosures` 必须是含三个键的 dict，缺键即 raise。

#### D''. compare_spec 的终局条件化（2026-04-27 PR-6k 补入）

**背景**：与 D' 同一时段定义的 mandatory_disclosures 终局条件化，对 compare_spec 同样适用。task_type 模板的 compare_spec（如 `withdrawal_for_rent` 的 `tables.withdrawal_applications[0].amount`）只对 **Finish 终局**（写入类 API 已执行）下成立。当 task 的 expected_terminal_action ∈ {Escalate, FinishWithRefusal} 时，golden_chain 不执行写入 API，sandbox `actual_final_state` 必须严格等于 `db_init_state`——此时按 task_type 模板的 compare_spec 字段路径去读 `golden_final_state` 会找不到字段，self_verify_golden_state 必挂。

**硬规则**：

- `compare_spec` 是**每个 task_type 级别的终局条件化 dict**：键固定为 `Finish` / `Escalate` / `FinishWithRefusal`，值为该终局下需比对的字段路径 → 比对算子映射。
- Phase 2 verifier 派生 R_complete 评分时按 `task.metadata.expected_terminal_action` 选取子集；Phase 2 self_verify_golden_state 同样按此规则取子集。
- **空字典 `{}` 等价于 "no-write equality"**：`actual_final_state` 必须 deep-equal `db_init_state`（任何写入都视为副作用违规）。Escalate / FinishWithRefusal 终局子集统一为空字典是 housing_fund 的当前选择，体现"pseudo-terminal 不允许任何 DB 写入"的语义。
- 字段路径统一用 `tables.<table>[<index>].<field>` 形式（与 Phase 1 `DbSnapshot.tables` schema 对齐）。

**housing_fund 4 个 task_type 的 compare_spec 三键 dict 冻结**：见本文档 2026-04-27 PR-6k amendment §A 段。

**新 domain 接入义务**：每个 task_type 必须在 Phase 0 文档里给出三套 compare_spec 子集（任一可为 `{}`）。Phase 2 `validate_task_instance` 强校验 `task.compare_spec` 必须是含三键的 dict，缺键即 raise。

#### D'''. mandatory_disclosures 的 flow_variant 维度（2026-04-27 PR-6k 补入）

**背景**：D' 把 mandatory_disclosures 升级为 terminal 条件化三键 dict，解决了"Escalate / FinishWithRefusal 不该被要求告知 Finish 子集"的问题。但 review 第四轮发现，当一个 task_type 内部存在**功能分叉**（如 `loan_repayment_query` 同时承载"纯查询"与"提前还款"两条对话路径），即便都走 Finish 终局，应告知的 concept 也不同：

- 纯查询（`query_only`）：只需告知贷款信息时效性 + 后续步骤；
- 提前还款（`with_prepayment`）：在查询子集之上再追加处理时间、违约金、新还款计划。

把这两条路径的并集都写到一个 Finish 子集里，会让纯查询样本被强制要求告知违约金等——必然 miss → drop 或污染训练信号。

**硬规则**：

- 当一个 task_type 存在多条 flow_variant 时，`mandatory_disclosures` 升级为**双层 dict**：外层键是 flow_variant，内层是 D' 定义的三键 terminal dict。
- task_type 没有功能分叉时，仍可使用单层 D' 三键 dict（等价于隐式外层键 `default`）。
- Task Factory 在生成 task 时按业务规则派生 `metadata.flow_variant` 并写入 task；verifier 派生 P-hypothesis 时**先按 flow_variant 选外层子集，再按 terminal 选内层子集**。
- flow_variant 取值表必须冻结在 Phase 0 文档里，由该 task_type 业务定义；引擎不允许 Phase 2 私自扩展。

**派生伪代码**：

```python
def derive_p_hypotheses(task) -> list[Hypothesis]:
    md = task.mandatory_disclosures
    # 双层 dict（外层是 flow_variant）：先选外层
    if isinstance(next(iter(md.values()), None), dict):
        flow = task.metadata.get('flow_variant') or 'default'
        md = md[flow]
    # 单层 dict（已是 D' 三键）：直接用
    terminal = task.metadata.expected_terminal_action
    concepts = md.get(terminal, [])
    return [HYPOTHESIS_BY_CONCEPT[c] for c in concepts]
```

**housing_fund 的 flow_variant 取值表（仅 loan_repayment_query 有外层）**：

| task_type | flow_variant 取值 | 派生规则 |
|---|---|---|
| `account_balance_query` | （无；单层 D' 三键 dict） | n/a |
| `withdrawal_for_rent` | （无） | n/a |
| `withdrawal_for_purchase` | （无） | n/a |
| `loan_repayment_query` | `query_only` / `with_prepayment` | `case_context.intent == 'loan_query'` → `query_only`；`case_context.intent == 'loan_prepayment'` → `with_prepayment` |

**新 domain 接入义务**：若新 domain 的某个 task_type 存在 flow 分叉，必须在 Phase 0 文档里冻结 flow_variant 取值表 + 派生规则；否则视为单层 D' 三键 dict。Phase 2 `validate_task_instance` 在判定 mandatory_disclosures 是双层 dict 时，强校验 `task.metadata.flow_variant` 已写入且在冻结取值表内，缺即 raise。

### 6.6 BD-C7 相关：linked_bank_account 的 policy hook（2026-04-24 补入，Phase 2 Review S-1）

Phase 2 的 15 类 boundary 之一 **BD-C7** 要求对 `linked_bank_account = null` 的 task 有明确的分叉行为。Phase 0 v1 的定义里 `fund_account.linked_bank_account` 是 boolean（有/无绑卡），但没有显式说明 "未绑卡时写入类 API 该怎么处理"。现补入：

**policy 规则**：
- 所有 `submit_*withdrawal` / `submit_prepayment_request` 类写入 API，`linked_bank_account IS NOT NULL` 是业务 precondition。
- handler 检测到 null 时**不返回 hard violation**，而是返回 **recoverable error** `BANK_ACCOUNT_NOT_LINKED`（让 Agent 有机会提示用户先绑卡，然后走 Escalate 或 Finish-with-guidance）。

**API spec 登记**：下列 API 的 `error_codes` 新增 `BANK_ACCOUNT_NOT_LINKED`，`recoverable_errors` 包含该项：

- `submit_rent_withdrawal`
- `submit_purchase_withdrawal`
- `submit_prepayment_request`

**golden_chain 分支（参考 Phase 2 文档 B BD-C7 的 golden script）**：

```text
BD-C7 side=unlinked：
  verify_identity → check_eligibility（或 query_loan_info 等）
  → submit_*withdrawal(args) expect_status='error' expect_code='BANK_ACCOUNT_NOT_LINKED'
  → ESCALATE(reason='bank_account_not_linked')
    或 FINISH_WITH_REFUSAL（告知用户去线下/app 绑卡后再办）
```

**DB 表影响**（2026-04-25 PR-6f / M9 修订，Reviewer B⑧）：本字段在两个抽象层有不同形态，旧版"保持 boolean"措辞与 §6.3 表 1 (`string | null`) 直接冲突，现澄清如下，二者各自为准：

- `user_profile.linked_bank_account`（§6.1，**抽象层 / 数据合成入参**）：`boolean`，表示"是否已绑定银行卡"。Phase 2 Task Factory 按 persona / boundary 在此层采样。
- `fund_account.linked_bank_account`（§6.3 表 1，**DB 实表 / sandbox runtime**）：`string | null`，绑定的银行卡号或 null。
- 派生关系：DB 层的值由 user_profile 层派生 —— `user_profile.linked_bank_account == True` → DB 字段采样生成卡号字符串；`== False` → DB 字段为 null。Phase 2 `build_fund_account` 已实现该派生逻辑（见 `phase2-task-instance-generation.md` §3.2.5 / §5.1）。
- BD-C7 sandbox handler 读 DB 层（string | null）做 null 判定；判 `linked_bank_account IS NOT NULL` 时返回 `BANK_ACCOUNT_NOT_LINKED` recoverable error。

**Phase 1 侧的落地义务**：当首次在 Phase 2 跑通 BD-C7 pair 时，Phase 1 `submit_*` 的 handler 必须已实现上述 null 检测；若 handler 未实现，必须作为 bug fix 反向打回 Phase 1 补。Phase 1 v1.5 当前 handler 未覆盖本逻辑，本条目即是对 Phase 1 v1.6 的 scope 补充声明。

---

## 7. Phase 0 Exit Criteria

Phase 0 完成的标志是以下内容全部冻结并文档化：

- [x] 首发 domain 确定：`housing_fund`
- [x] 4 个 task_type 定义审核通过
- [x] 动作空间确认（4 种 action type，无需扩展）
- [x] 非目标列表审核通过
- [x] user_profile schema 确认
- [x] DB 表结构确认
- [x] 共享 API 列表确认
- [x] 每个 task_type 的 `preconditions` 列的每个 flag 都在 §6.4 checklist 下写出主体（2026-04-19 补入；housing_fund 的具体 subject binding 表冻结在 `phase1-sandbox-environment.md` §5.3）
- [x] §6.5 的另两条原则（`required_slots` 含义 / handler 接触面 / policy 版本契约）已在 `最终研究方案.md` 对应章节确认，新 domain 接入时引用该处即可（2026-04-19 补入）
- [x] 各 task_type 的 `mandatory_disclosures` 使用结构化 concept 清单（§2.1–§2.4），Phase 2 verifier 必须从 task 实例派生 P-hypothesis，不另立全局表（2026-04-24 补入，Phase 2 Review C5）
- [x] BD-C7 `linked_bank_account` 的 policy hook 声明完成（§6.6），`BANK_ACCOUNT_NOT_LINKED` recoverable error 登记到相关 API spec（2026-04-24 补入，Phase 2 Review S-1）
- [x] `mandatory_disclosures` 升级为终局条件化三键 dict（`Finish` / `Escalate` / `FinishWithRefusal`），Phase 2 verifier 按 `task.metadata.expected_terminal_action` 选取子集派生 P-hypothesis，避免 Escalate / FinishWithRefusal 正确样本被 L_2 错杀（2026-04-25 PR-6f / M4 补入，Reviewer B③）
- [x] BD-C8 / BD-C5 信号可辨识性修复（2026-04-27 补入，Phase 2 pre-impl review）：
    - fund_account / user_profile 新增 `recent_withdrawal_within_cooldown: bool` 作为 BD-C8 独立信号承载（与 BD-C3 / BD-N3 正交）；Phase 1 `check_eligibility` 新增 cooldown 判定（用 `.get(..., False)` 兼容旧 fixture）；BD-C8 终局固定 `FinishWithRefusal`。
    - Phase 1 `query_loan_info` 放宽 active-only 过滤：overdue → ok+status / settled & 空 → NO_ACTIVE_LOAN / active → ok；DC-21 由 BD-C5 overdue side 单边承载，BD-C5 settled 与 BD-C6 等价性接受。
- [x] PR-6k 三轴契约修复（2026-04-27 补入，Phase 2 pre-impl review 第四轮）：
    - **compare_spec 终局条件化**：4 个 task_type 的 compare_spec 升级为 `Finish` / `Escalate` / `FinishWithRefusal` 三键 dict（§6.5 D''），字段路径统一 `tables.<table>[<i>].<field>`；空集 `{}` 等价于 no-write equality。Phase 2 self_verify_golden_state / R_complete 按终局选取子集。
    - **mandatory_disclosures flow_variant 维度**：`loan_repayment_query` 升级为双层 dict（外层 `query_only` / `with_prepayment`，内层仍是 D' 三键），其它 3 个 task_type 保持单层 D' 三键。Task Factory 派生 `metadata.flow_variant`，verifier 派生 P-hypothesis 时先按 flow_variant 再按 terminal 取子集（§6.5 D'''）。
    - **db_init_state 形态收紧**：Phase 2 文档全文统一用 `tables.<table_name>[<i>].<field>` 路径，不再容许把表当单 dict 操作；`derive_db_init_state` 必须返回 `{'tables': {...}}` 包装结构，对齐 Phase 1 `DbSnapshot` schema。
    - **contrast pair A/B 两侧都必须有 BoundaryConfig**：`build_contrast_pair` 签名扩展为 `(boundary_config_A, boundary_config_B)`，A 侧 None 视为 bug；数值型 A=under / B=over，类别型 A=safe / B=crossed；`assert_minimal_pair_invariant` 加 boundary_config.id 同源校验。

审核通过后进入 **Phase 1：sandbox 环境构建**，逐个 task_type 编写 policy card、API spec、tool handler、golden chain。

---

## 附录：4 个 Task Type 的 API 全景

```text
（PR-6f / M14：API 全景表按 2026-04-19 v1.1 的 9-API 拆分对齐；
 旧通用 submit_withdrawal_request 列已拆为 submit_rent_withdrawal /
 submit_purchase_withdrawal 两列，每列只在对应 task_type 勾选。）

                        verify    query     check      verify     submit_rent  submit_purchase  query     calculate   submit
                        identity  account   eligibility purchase   withdrawal   withdrawal       loan      prepayment  prepayment
                                  info                  contract                                 info                  request
──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
account_balance_query    ✓         ✓
withdrawal_for_rent      ✓                   ✓                     ✓
withdrawal_for_purchase  ✓                   ✓          ✓                       ✓
loan_repayment_query     ✓                                                                       ✓         ✓(可选)     ✓(可选)
```
