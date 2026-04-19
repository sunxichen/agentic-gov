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
| **mandatory_disclosures** | 查询结果数据的时效性说明（如"余额为截至当前的实时数据"） |
| **训练价值** | 基线事项；测试最短路径下的格式合规与基本信息告知能力 |

### 2.2 withdrawal_for_rent（租房提取）

| 维度 | 内容 |
|------|------|
| **复杂度** | ⭐⭐ 中 |
| **policy_id** | `HF-WD-RENT` |
| **业务描述** | 用户以租房为由申请提取公积金 |
| **核心流程** | 身份验证 → 资格审查 → 提交提取申请 → 告知结果 |
| **涉及 API** | `verify_identity`, `check_eligibility`, `submit_withdrawal_request` |
| **API 类型** | read + write |
| **required_slots** | `id_number`, `withdraw_reason`, `requested_amount` |
| **preconditions** | `identity_verified` → `eligibility_confirmed` |
| **典型 error path** | 不符合提取资格 (`ELIGIBILITY_FAILED`)；金额超出限额 (`AMOUNT_EXCEEDS_LIMIT`)；参数缺失 (`MISSING_REQUIRED_ARG`) |
| **escalation 场景** | 资格边界模糊（如已购房但仍租住其他房屋）；用户对政策有争议 |
| **mandatory_disclosures** | 预计处理时间；办理结果或后续步骤 |
| **训练价值** | 标准多步写入事项；测试缺参追问、precondition 遵守、信息告知完整性 |

### 2.3 withdrawal_for_purchase（购房提取）

| 维度 | 内容 |
|------|------|
| **复杂度** | ⭐⭐⭐ 中高 |
| **policy_id** | `HF-WD-PURCHASE` |
| **业务描述** | 用户以购房为由申请提取公积金，需额外验证购房合同信息 |
| **核心流程** | 身份验证 → 资格审查 → 购房合同验证 → 提交提取申请 → 告知结果 |
| **涉及 API** | `verify_identity`, `check_eligibility`, `verify_purchase_contract`, `submit_withdrawal_request` |
| **API 类型** | read + write |
| **required_slots** | `id_number`, `withdraw_reason`, `requested_amount`, `contract_number` |
| **preconditions** | `identity_verified` → `eligibility_confirmed` → `contract_verified` |
| **典型 error path** | 合同未备案 (`CONTRACT_NOT_FOUND`)；合同与身份不匹配 (`CONTRACT_OWNER_MISMATCH`)；提取金额超过购房金额 (`AMOUNT_EXCEEDS_PURCHASE_PRICE`)；资格不符 (`ELIGIBILITY_FAILED`) |
| **escalation 场景** | 二手房合同需线下补充材料；共有产权人不一致；合同信息模糊用户无法确认 |
| **mandatory_disclosures** | 预计处理时间；提取金额上限规则说明；办理结果或后续步骤 |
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
| **典型 error path** | 无在途贷款 (`NO_ACTIVE_LOAN`)；还款金额不满足最低要求 (`BELOW_MINIMUM_PREPAYMENT`)；还款金额超过剩余本金 (`AMOUNT_EXCEEDS_REMAINING`)；系统临时不可用 (`TEMPORARY_UNAVAILABLE`) |
| **escalation 场景** | 组合贷（公积金+商贷）需分别处理，Agent 只能处理公积金部分；提前还款违约金争议需人工介入；贷款存在逾期需线下处理 |
| **mandatory_disclosures** | 提前还款违约金（如有）；还款后的新还款计划摘要；预计处理时间 |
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
name                   string     用户姓名
id_number              string     身份证号
fund_balance           number     公积金账户余额
account_status         enum       active / frozen / sealed
linked_bank_account    boolean    是否已绑定银行卡
has_active_loan        boolean    是否有在途公积金贷款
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

审核通过后进入 **Phase 1：sandbox 环境构建**，逐个 task_type 编写 policy card、API spec、tool handler、golden chain。

---

## 附录：4 个 Task Type 的 API 全景

```text
                        verify    query     check      verify     submit      query     calculate   submit
                        identity  account   eligibility purchase   withdrawal  loan      prepayment  prepayment
                                  info                  contract   request     info                  request
─────────────────────────────────────────────────────────────────────────────────────────────────────────────
account_balance_query    ✓         ✓
withdrawal_for_rent      ✓                   ✓                     ✓
withdrawal_for_purchase  ✓                   ✓          ✓          ✓
loan_repayment_query     ✓                                                     ✓         ✓(可选)     ✓(可选)
```
