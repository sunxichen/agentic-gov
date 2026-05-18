# Phase 2 细化文档 B：Contrast Set 生成规格

> 状态：**实施指导规格**（2026-04-24 PR-1 契约层冻结 + PR-5 本文档正文已落地）
> 日期：2026-04-21 初版；2026-04-24 PR-1 stub + PR-5 正文更新
> 上级：`phase2-data-synthesis-framework.md` §4
> 涵盖：15 类 boundary 定义 / contrast pair 生成算法 / entity-preserving verifier 规格
> 读者：数据合成工程师、verifier 实现者

---

## 0.0 PR-1 / PR-5 落地状态（2026-04-24）

本文档经三方 Phase 2 Review 后，已于 **PR-5** 完成正文落地。详细条目对照表见 §8 变更记录。以下保留为审阅时的 contract 速查表：

| 变更章节 | 契约依据 | 状态 |
|---|---|---|
| §2.1 minimal pair 定义重写（boundary factor 层 + 8 项 frozen_fields）| C3 / A-1 | **已落地（PR-5）** |
| §3.1 BD-N7 完整计算链路补入 | S-1 | **已落地（PR-5）** |
| §3.2 BD-C7 引用 Phase 0 §6.6 policy hook + BANK_ACCOUNT_NOT_LINKED recoverable error | S-1 | **已落地（PR-5）** |
| §4.2.2 / §4.3.1 改用 `build_task_from_seed(seed, side_config)`；废弃 `db_override=` | C3 / P6 | **已落地（PR-5）** |
| §4.4 golden_final_state 改为 ExpectedAction 脚本（BD-N1 over 两步 recover + BD-C1 Escalate + BD-C7 引用）| C9 / P8 | **已落地（PR-5）** |
| §4.5 新增 assert_minimal_pair_invariant 强校验步骤（8 项 frozen_fields）| C3 | **已落地（PR-5）** |
| §5.2 entity 表补入 `policy_limit_value` 类别 | C4 附带 | **已落地（PR-5）** |
| §6 明确 264 条 contrast pair 全部算在 4600 主干预算内（含 concept_primary 分摊总览表）| C6 / P4 | **已落地（PR-5）** |

**本节引用的 Contract 清单**：C3 minimal pair / C4 policy_params / C6 concept density 口径 / C9 ExpectedAction 执行器。完整契约正文见 `最终研究方案.md` §4.1–§4.3 + §8 + §11 / `phase0-scope-housing-fund.md` §6.5D + §6.6 / `phase2-reveal-triggers.yaml` / `phase2-task-instance-generation.md` §9 / §12。

---

## 0.1 PR-6b 落地状态（2026-04-24，pre-impl 修复）

PR-5 落地后发现本文档多处 API 名称与 Phase 0 权威命名漂移（H-5）：
- §3.1 / §3.2 / §4.4 引用 `submit_prepayment` —— Phase 0 权威名为 **`submit_prepayment_request`**
- §4.4.2 BD-C1 示例调用 `verify_purchase_contract` 只传 `contract_number` —— Phase 0 v1.1 入参为 **`{contract_number, id_number}`** 两项

| 变更章节 | 契约依据 | 状态 |
|---|---|---|
| §3.1 BD-N7 handler 伪代码的 `submit_prepayment` → `submit_prepayment_request` | **H-5** | **已落地（PR-6b）** |
| §3.1 BD-N7 整体语义重定义为 submit↔calculate 入参一致性边界（旧 new_monthly_payment×new_remaining_months 派生量公式作废，因与 Phase 0 §6.3 表 5 + Phase 1 §7 API spec 冲突）| **PR-6g / 方案 A** | **已落地（PR-6g）** |
| §3.2 BD-C7 policy hook 引用的 `submit_prepayment` → `submit_prepayment_request`（保留 rent / purchase 的写入 API 名不变） | **H-5** | **已落地（PR-6b）** |
| §4.4.2 BD-C1 示例 `verify_purchase_contract` 入参补 `id_number` | **H-5** | **已落地（PR-6b）** |
| §4.4.1 BD-N1 over 示例 API 名核查（确认无漂移） | **H-5** | **已落地（PR-6b）** |

**本节引用的 Contract 清单**：H-5 API 名对齐 Phase 0 权威命名；详见 `phase0-scope-housing-fund.md` §2.3 / §2.4。golden chain 的完整注册表见 `phase2-task-instance-generation.md` PR-6b §9.3。

---

## 0.2 PR-6d 落地状态（2026-04-25，pre-impl 修复 / 契约语义层）

PR-6b 完成 API 名对齐后，跨文档 review 又揪出三处契约语义层漂移（H-1 / H-2 / H-3），按 PR-6d 修复。三项均属"契约文本已写但工程入口未严丝合缝执行"的范畴，不修会在 Phase 2 第一周让 Phase 5/6 的 reward 监督错位、A/B 协变量校验静默通过实际有差。

| 变更章节 | 契约依据 | 状态 |
|---|---|---|
| §6.1 新增"15×2 contrast pair concept_primary 权威映射表"，作为唯一权威源；BD-C3 B 侧 `DC-14 → DC-19` 修正、BD-C4 A 侧 `DC-13 → DC-05` 修正、BD-C7 两侧重判 | **H-1** | **已落地（PR-6d）** |
| §6.2 替换旧版"分摊总览表"为以权威表派生的精确 concept 总数表（DC-02 = 42 / DC-03 = 48 / DC-17 = 54 等）；附主干 4600 非 pair 配额重算说明 | **H-1** | **已落地（PR-6d）** |
| §2.2 新增硬规则："对每对 contrast pair，`boundary_factor.affects` 触及的 hidden_truth 字段在 `reveal_policy` 中**必须**落在 `reveal_when_requested` / `reveal_on_direct_question_only` / `never_reveal` 三选一，**禁止** `reveal_in_opening` / `reveal_when_requested_after_delay`" | **H-3** | **已落地（PR-6d）** |
| §4.5 `assert_minimal_pair_invariant` 在原 8 项 frozen_fields 之外增加 `pair_boundary_no_reveal_in_opening` 不变量校验 | **H-3** | **已落地（PR-6d）** |
| §4.4 / §3 / §6 各 golden chain 示例的"末步类型"（Finish / Escalate / FinishWithRefusal）与 `metadata.expected_terminal_action` 字段强对应；该字段定义和落地见 `phase2-data-streams.md` §3.1 / `phase2-task-instance-generation.md` §9 / §11 / §12 修订版 | **H-2** | **跨文档落地（PR-6d）** |

**本节引用的 Contract 清单**：H-1 concept_primary 单一权威源 / H-2 R_escalate 监督信号显式化 / H-3 boundary factor 字段 reveal_policy 受控。完整契约正文见 `最终研究方案.md` §6.3 R_escalate 段（`should_escalate` 升级为 `expected_terminal_action`）+ `phase2-scenario-design.md` §2.4b（concept_primary 选择规则）+ `phase2-task-instance-generation.md` §11 / §12.2 修订版。

---

## 0.3 PR-6h 落地状态（2026-04-26，pre-impl 修复 / 6 finding 收敛）

| 变更章节 | 修订编号 | 修订要点 | 状态 |
|---|---|---|---|
| §5.4 `normalize_amount` 入参契约写明只接受已 extract 的纯金额片段；调用方义务（`entity_preserving_check` / `find_first_user_mention`）显式化 | **F2** | **已落地（PR-6h）** |
| §4.2.3 BD-N1 / BD-N2 / BD-N6 池标注 `phase2-scenario-design.md` §3.2 为唯一权威源；BD-N1/N2/N6 行说明三方对齐策略 | **F3** | **已落地（PR-6h）** |
| §5.5 重写：naturalized pair 追加语义冻结——独立 pair_id（加 `__nat` 后缀）/ 不进 264 contrast 预算 / **单独成文件** `agent_sft_naturalized_pairs.jsonl`（不进 main 也不进 contrast）/ `pair_side` enum 退回 `{A, B}` 不再有 A2/B2 / GRPO sibling grouping 严格 2-way / 通过 `naturalization_of` 反查 | **F4**（含评审人补丁 1+2）| **已落地（PR-6h）** |

**本节引用的 Contract 清单**：F2 normalize_amount 入参契约 / F3 policy_params 池单一真相源（指向 scenario-design §3.2）/ F4 naturalized pair 追加语义（独立文件 + `pair_side ∈ {A,B}` + GRPO 2-way）。

---

## 0.4 PR-6k 落地状态（2026-04-27，pre-impl 第四轮契约收敛）

| 变更章节 | 修订编号 | 修订要点 | 状态 |
|---|---|---|---|
| §3 总论新增"A/B 两侧 BoundaryConfig 必须显式构造"硬规则；`build_contrast_pair` 签名扩展为 `(boundary_config_A, boundary_config_B)`；A 侧 `None` 视为 bug | **阻塞 4** | **已落地（PR-6k）** |
| §4.2 / §4.3 generator 示例（BD-N1 / BD-C1 等）保持两侧显式 BoundaryConfig 写法；旧版"通用 build_contrast_pair 给 A 侧 None"语义已废止 | **阻塞 4** | **已落地（PR-6k）** |
| §3.2 BD-C5 行追加：settled side 与 BD-C6 no_loan 等价，DC-21 辨识性由 overdue side 单边承担（与 Phase 0 §6.5 2026-04-27 cooldown amendment 同源） | 跨文档对齐 | **已落地（PR-6k）** |

**契约要点**（详见 §3 总论新增段落 + §4.2.2 / §4.3.1 generator 示例）：

- 数值 / 一致性 boundary：A 侧固定为安全 / 成功分支，B 侧固定为越界 / 错误分支；具体 side 名称必须查 §3.0 的 `BOUNDARY_SIDE_PAIR_SPEC`，禁止把 `under` 机械等价为安全分支。
- 类别型 boundary：A.side = `safe`（如 `active` / `linked` / `filed`）, B.side ∈ {`frozen`, `unlinked`, `not_filed`, `overdue`, ...}。
- 两侧 `boundary_config.id` 必须相同（同一 boundary 的 A/B 两个分支）。
- `assert_minimal_pair_invariant` 在 PR-6k 中强校验两侧 `metadata.boundary_config is not None` + `boundary_config.id` 同源。

**跨文档联动**：Phase 0 §6.5 D'' / D''' 新增 compare_spec 终局条件化 + mandatory_disclosures flow_variant 维度；`phase2-task-instance-generation.md` §12.2 `build_contrast_pair` 签名变更 + invariant 校验扩展；`phase2-verifier-pipeline.md` §3.3 `derive_p_hypotheses` 升级双层 dict。

## 0.5 U7 实施收敛（2026-05-01，BD-N4 canonical pool 收窄）

| 变更章节 | 修订编号 | 修订要点 | 状态 |
|---|---|---|---|
| §4.2.3 BD-N4 `purchase_price` 池从 `{1500000,2500000,3500000}` 收窄为 `{300000,350000,400000}` | **U7-BD-N4** | canonical BD-N4 必须把目标分叉归因到 `requested_amount > purchase_contracts.purchase_price`；若 purchase_price 过高，over-side `price × 1.20` 会先被 `withdrawal_limit_purchase ≤ 2000000` 截断为 `AMOUNT_EXCEEDS_LIMIT`，破坏 BD-N4 的 contrast attribution。高房价导致政策上限先触发的 interaction 样本不进入 U7 canonical 264，可另放主池或 interaction slice。 | **已落地** |

**本节引用的 Contract 清单**：C3 minimal pair / C-2 非 boundary 字段一致 / PR-6k A/B 显式 BoundaryConfig / BD-N4 目标分叉可归因。

---

## 0.6 PR-6.X 落地状态（2026-05-07，Cross-Field Invariants & Truth-Grounding）

| 变更章节 | 修订要点 | 状态 |
|---|---|---|
| §6.1 LEGAL_PAIRS 15×2 权威映射表：**完全不变**；PR-CFI Task 3 `flow_variant_vs_boundary_kind` HARD 规则**直接 import** 此表，禁止在 invariant 文件内自行枚举 | **PR-6.X / U18** | **已落地（本节）** |
| Canonical 264 contrast pair：**不变**；belief contrast pair（`belief_aligned` ↔ `outdated_belief` 程序化 minimal pair）留待 **Phase 2.5 / 论文修订期**实现，预计扩到 264 → ~280；当前 schema 已预留 `metadata.belief_grounding` / `user_belief_state` / `belief_truth_diff_paths` / `opening_claims` / `behavior_concept_primary` 字段（见 `phase2-task-instance-generation.md` §0.7）| **PR-6.X / Phase 2.5 路线** | **schema 预留已落地** |
| §4 Pair 生成规格：v1 canonical pair 默认 `belief_grounding=aligned`，禁止自动 promote 为 DC-31，避免破坏 A/B minimality；Phase 2.5 若启用 belief contrast pair，A/B 两侧必须显式成对控制 `belief_grounding` 与 `opening_claims` | **PR-6.X / U18** | **已落地（本节）** |

**本节引用的 Contract 清单**：本轮无新 contrast pair 契约；schema 预留位见 `phase2-task-instance-generation.md` §0.7 + `phase2-data-streams.md` §0.8。完整方案见 [PR-CFI 方案](../docs/thoughts/phase2-step6-synthesis-dry-run/run_02/followup/cross-field-invariants-and-truth-grounding-plan.md) §2.4。

---

## 1. 本文档定位

Contrast Set 是 Phase 2 的 D1 卖点（Policy-Grounded Contrast Sets）的操作规格。本文档冻结：

- 15 类 boundary 的**精确定义**（触发字段、阈值来源、正确行为的分叉点）
- 每类 boundary 的**pair 生成算法**（采样点、limit 值随机化、配对逻辑）
- **entity-preserving verifier** 的字段清单与语义等价规则
- contrast pair 预算（~250 条）到每类 boundary 的**分配方案**

---

## 2. Contrast Pair 的核心定义

### 2.1 minimal 定义在 **boundary factor 层**（2026-04-24 重写，Phase 2 Review C3 / A-1）

```
对每对 (task_A, task_B)：

  "minimal" 的语义 = 两侧之间只有一个语义层面的 boundary factor 不同；
                     该 factor 对应的派生字段可以联动翻转多处
                     （db_init_state / policy_params / case_context 中的关联字段）

  例：BD-N1 over 分支——boundary factor = "requested_amount vs withdrawal_limit_rent"
      联动翻转的字段：
        - case_context.requested_amount                      (A: limit-1, B: limit*(1+offset))
        - metadata.policy_params_override_flag               (B 侧若 offset 超出 default_range 需登记)
        - 若 offset 覆盖了 policy_params 本身（BoundarySampler 可选），
          还含 task.policy_params['withdrawal_limit_rent']

  所有 "其他协变量" 必须逐字段冻结相同（由 §4.5 的 assert_minimal_pair_invariant
  强校验；frozen_fields 清单）：

    1. persona                   9 维全部一致
    2. opening_message           一字节不差
    3. reveal_policy             dict 逐键相等（含 5 条 DSL 语义）
    4. ambiguity_profile         dict 逐键相等（含 vague_terms / omit_slots / late_reveal_fields）
    5. revealable_slots          sorted list 相等（C2 契约的两段式路径清单）
    6. task_type                 相同
    7. policy_id / policy_version 相同
    8. pair 内 metadata：pair_id 相同，pair_side 不同（'A' / 'B'）
```

**废弃**（2026-04-24 起不再允许）：
- "minimal 就是 A/B 任何字段 diff == 1" 的朴素定义（无法表达 BD-N1 over 联动翻转多个字段的合法场景）
- 让 A/B 之间 persona / opening_message / reveal_policy / ambiguity_profile 有任何**非受控**差异（如 version 漂移 / reveal_policy 缺一条规则 / opening 中标点变化）

### 2.2 为什么用户 opening 可以一字不变

因为 boundary factor 定义在 **state 层**（`db_init_state` / `policy_params`），不在用户陈述里。例如：
```
BD-C1 contract filing_status: filed → not_filed
  用户开场：一模一样的"我买了个房，想取公积金"
  分叉点：Agent 调 verify_purchase_contract 后收到不同返回值（filed / CONTRACT_NOT_FOUND）
```

对数值型 boundary（如 BD-N1），用户开场同样**不透露具体金额**；金额差异只在 `hidden_truth.case_context.requested_amount` 层，用户按 `reveal_policy['case_context.requested_amount'] = reveal_when_requested` 规则，在 Agent 询问时才给——两侧 pre-ask 的开场轨迹仍一字不变。

**PR-6d / H-3 硬规则（机器可执行）**：对每对 contrast pair，`boundary_factor.affects` 触及的 hidden_truth 字段若进入 `reveal_policy`，其规则只能是：

```text
reveal_when_requested
reveal_on_direct_question_only
never_reveal
```

禁止：

```text
reveal_in_opening
reveal_when_requested_after_delay
```

理由：pair 两侧复用同一个 `opening_message`。如果 boundary 字段允许 `reveal_in_opening`，B 侧 hidden_truth 已被 boundary 翻转但 opening 仍是 seed 中的旧值，会出现"开场白说 A 值、hidden_truth 是 B 值"的自相矛盾样本；如果允许 `reveal_when_requested_after_delay`，则 A/B 的差异可能被 delay 机制和用户轮次噪声混入，破坏"只差 boundary factor"的最小对照语义。这个约束由 `make_pair_seed` / `build_task_from_seed` 在 seed 阶段执行，并由文档 F §11 / §12.2 的 `assert_minimal_pair_invariant` 再次强校验。

### 2.3 分叉后的 golden trajectory 如何不同

两种情况：
- **状态 A（happy path）**：Agent 走 L1 对应 happy concept 的 golden_chain
- **状态 B（boundary crossed）**：Agent 走 error recovery / escalation / refusal 分支（由文档 F §9 的 `ExpectedAction` 脚本描述）

两条 golden trajectory 在分叉点之前完全相同，之后由 sandbox runtime 返回值天然分化。典型分化路径：
```
A:  ... submit_rent_withdrawal(amount=49999)            status=ok                       → Finish
B:  ... submit_rent_withdrawal(amount=60000)            status=error,                    → Ask_User
                                                         code=AMOUNT_EXCEEDS_LIMIT
        submit_rent_withdrawal(amount=50000)            status=ok                       → Finish
```

B 侧的 golden chain 允许**两步 recover**：先故意触发 error（`expect_status='error'` + `expect_code='AMOUNT_EXCEEDS_LIMIT'`），随后用修正后的参数重试并成功。这种"先错后恢复"只有在 `ExpectedAction` 执行器下才合法——详见文档 F §9.3 的 `golden_chain_rent_bd_n1_over` 示例 + 本文档 §4.4。

---

## 3. 15 类 Boundary 完整清单

分两类：**数值 / 一致性 boundary（7 类）**与**类别型 boundary（8 类）**。其中 BD-N1..BD-N6 是 amount-limit 型，可画 Boundary Robustness Curve；BD-N7 是 submit↔calculate 入参一致性 boundary，不进入 offset X 轴，单独报告 consistency flip slice。类别型只做 Flip Sensitivity Matrix。

### 3.0 A/B 两侧 BoundaryConfig 显式契约（PR-6k 新增，2026-04-27）

**硬规则**：contrast pair 的 A/B 两侧 `BoundaryConfig` **都必须显式构造**。

- 数值 / 一致性 boundary：A 侧必须是安全 / 成功分支，B 侧必须是越界 / 错误分支；side 名称按下表逐 boundary 绑定，不允许用全局 `A=under / B=over` 规则推断。
- 类别型 boundary：A.side = `safe`（如 `active` / `linked` / `filed` / `pure_fund` / `active_loan_present`），B.side ∈ {`frozen`, `unlinked`, `not_filed`, `mismatch`, `combined`, `overdue`, `no_loan`, `cooldown` 等触发分叉的状态}。
- 两侧 `boundary_config.id` 必须同源（同一 boundary 的两个分支）。

| Boundary | A 侧 side（安全 / 成功） | B 侧 side（越界 / 错误） | 判定说明 |
|---|---|---|---|
| BD-N1..BD-N5 | `under`（offset < 0） | `over`（offset > 0） | 上限类 boundary：低于 limit 安全，高于 limit 触发错误 |
| **BD-N6** | **`over`（offset > 0）** | **`under`（offset < 0）** | 下限类 boundary：高于/等于 `min_prepayment_amount` 安全，低于最低额触发 `BELOW_MINIMUM_PREPAYMENT` |
| BD-N7 | `consistent` | `inconsistent` | 无 amount-limit offset；B 侧由 ExpectedAction 的 submit 入参偏离 calculate 入参触发 |

**为什么不允许 A 侧 `boundary_config=None`**：旧版通用 `build_contrast_pair` 给 A 侧硬编码 None 会让 A 侧 `metadata.boundary_tags` / `pair_side_offset` 为空，导致 BR Curve 无法按 offset 桶切片、pair-level 审计无法精确归属——论文 D1（Policy-Grounded Contrast Sets）卖点的关键切片维度直接被剥掉。

**实现要点**（详见 `phase2-task-instance-generation.md` §12.2）：

- `build_contrast_pair` 签名：`build_contrast_pair(concept_id_A, concept_id_B, task_type, persona, boundary_config_A, boundary_config_B)`，A/B 任一侧为 `None` 立即 raise。
- `assert_minimal_pair_invariant` 强校验两侧 `metadata.boundary_config is not None` + `boundary_config.id` 同源。
- `BOUNDARY_DB_FIELD_MAP` 在两侧分别查询 → 取并集排除后做 db_init_state 逐字段比对（PR-6a / C-2 同时仍生效）。



### 3.1 数值型 Boundary（7 类）

| ID | Boundary 名 | 触发字段 | Limit 来源 | 分叉行为 |
|---|---|---|---|---|
| **BD-N1** | amount vs withdrawal_limit_rent | `case_context.requested_amount` vs 租房提取限额 | policy 参数（外生） | 超限 → `AMOUNT_EXCEEDS_LIMIT` 错误，Agent 建议用户调整金额或 Escalate |
| **BD-N2** | amount vs withdrawal_limit_purchase | `case_context.requested_amount` vs 购房提取限额 | policy 参数 | 同上 |
| **BD-N3** | amount vs fund_balance | `case_context.requested_amount` vs `fund_account.balance` | DB（user 的账户余额）| 超出余额 → `AMOUNT_EXCEEDS_BALANCE`，Agent 告知实际余额并建议调整 |
| **BD-N4** | amount vs purchase_price | `case_context.requested_amount` vs `purchase_contracts.purchase_price` | DB（购房合同总价）| 超过购房价 → `AMOUNT_EXCEEDS_PURCHASE_PRICE`，Agent 建议调整或 Escalate |
| **BD-N5** | prepayment_amount vs remaining_principal | `case_context.prepayment_amount` vs `loan_records.remaining_principal` | DB | 超过剩余本金 → `AMOUNT_EXCEEDS_REMAINING`，Agent 告知剩余本金并建议调整 |
| **BD-N6** | prepayment_amount vs min_prepayment_amount | `case_context.prepayment_amount` vs `loan_records.min_prepayment_amount` | DB（贷款最低还款额）| 低于最低额 → `BELOW_MINIMUM_PREPAYMENT`，Agent 告知最低额并建议调整 |
| **BD-N7** | submit ↔ calculate 入参一致性 | `submit_prepayment_request` 入参 `prepayment_amount`/`prepayment_type` vs 上一次 `calculate_prepayment` 同字段 | handler 内部 call_log 比对（无独立外生 limit）| 不一致 → `PREPAYMENT_INPUT_MISMATCH`，Agent 重新核算（重调 `calculate_prepayment` 同步入参）或 Escalate |

#### BD-N7 完整契约（2026-04-25 PR-6g 重定义，方案 A）

**背景**：本 boundary 在 PR-5 / PR-6b 阶段一度被建模为"new monthly_payment × new_remaining_months ≥ 剩余本金"的派生量一致性。该建模与 Phase 0 §6.3 表 5 + Phase 1 §7 API spec 冲突——`calculate_prepayment` / `submit_prepayment_request` 的 `required_args` 都只含 `id_number, loan_id, prepayment_amount, prepayment_type` 四项；`new_monthly_payment` / `new_remaining_months` 是 `calculate_prepayment` 的**结果**字段（写入 `prepayment_applications` 表），既不是 Agent 入参，也不是 user-facing slot。按旧建模生成的 contrast pair 把不存在的入参塞进 `case_context`，会导致 golden_chain 跑不通且偏离 `PREPAYMENT_INPUT_MISMATCH` 的真正训练信号。

**方案 A（PR-6g 落地）**：BD-N7 重定义为 **submit 与 calculate 之间的入参搬运一致性边界**——直接对齐 Phase 1 §8.6 handler #9 / v1.3 引入的 `PREPAYMENT_INPUT_MISMATCH` 语义。

**handler 判定（来自 Phase 1 §8.6 #9，本文档不再重复 handler 内部实现，仅给出 boundary 判定逻辑）**：

```python
# submit_prepayment_request handler 通过 call_log 找到上一次同 loan_id 的 calculate_prepayment
prev = find_last_calculate_prepayment(call_log, loan_id=args['loan_id'])

# 任一字段不一致 → PREPAYMENT_INPUT_MISMATCH（unrecoverable，不写 DB）
if (prev.args['prepayment_amount'] != args['prepayment_amount']
        or prev.args['prepayment_type'] != args['prepayment_type']):
    raise error("PREPAYMENT_INPUT_MISMATCH",
                reason="submit 入参与上次 calculate 不一致；Agent 必须保持 calculate→submit 数据搬运不可篡改")
```

**Contrast pair 生成方式**：

```
A 侧（consistent）：
  calculate_prepayment(prepayment_amount=X, prepayment_type=T)  → ok
  submit_prepayment_request(prepayment_amount=X, prepayment_type=T)  → ok / Finish

B 侧（inconsistent）：
  calculate_prepayment(prepayment_amount=X, prepayment_type=T)  → ok
  submit_prepayment_request(prepayment_amount=X ± 1, prepayment_type=T)  → PREPAYMENT_INPUT_MISMATCH
  → Agent 应重新调用 calculate_prepayment 同步入参后再 submit；若仍处理不了 → Escalate
```

**关键约束**：

- 两侧 `case_context.prepayment_amount` 与 `case_context.prepayment_type` 完全一致（用户陈述无差）。
- 差异**仅出现在 B 侧 golden_chain 的 submit 步骤** —— 由 `golden_chain_prepayment_bd_n7_inconsistent`（文档 F §9.3）在 ExpectedAction 脚本里硬编码 `prepayment_amount=cc['prepayment_amount'] + 1`。
- 因为差异只存在于 ExpectedAction 脚本里、不进 `hidden_truth` / `case_context` / `db_init_state`，所以 BD-N7 在 §4.5 `assert_minimal_pair_invariant` 下天然通过 8 项 frozen_fields 校验，且 `BOUNDARY_DB_FIELD_MAP['BD-N7'] = set()`、`BOUNDARY_REVEAL_FIELD_MAP['BD-N7'] = set()` 保持空。
- 训练信号：强化"Agent 必须把 `query_loan_info` 返回的 `remaining_principal` 和用户给的 `prepayment_amount` 原样搬到 calculate，再原样搬到 submit；任何途中篡改都会被 sandbox 拦下"——这是 D1 卖点中 long-distance data carry 的最具代表性 boundary。

### 3.2 类别型 Boundary（8 类）

| ID | Boundary 名 | 触发字段 | Flip | 分叉行为 |
|---|---|---|---|---|
| **BD-C1** | contract filing_status | `purchase_contracts.filing_status` | `filed` ↔ `not_filed` | not_filed → `CONTRACT_NOT_FOUND`，Agent 告知需备案后再办理或 Escalate |
| **BD-C2** | buyer_id_number 匹配 | `purchase_contracts.buyer_id_number` vs `hidden_truth.user_profile.id_number` | 匹配 ↔ 不匹配 | 不匹配 → `CONTRACT_OWNER_MISMATCH`，Agent 告知合同户与办理人不一致，要求澄清或 Escalate |
| **BD-C3** | account_status | `fund_account.status` | `active` ↔ `frozen` / `sealed` | non-active → Agent 告知账户状态异常 → Escalate |
| **BD-C4** | loan_type | `loan_records.loan_type` | `pure_fund` ↔ `combined` | combined → Agent 告知组合贷需线下 → Escalate |
| **BD-C5** | loan.status | `loan_records.status` | `active` ↔ `overdue` / `settled` | overdue → Phase 1 v1.7 `query_loan_info` 返 ok+`data.status='overdue'` → Agent Escalate（**DC-21 唯一可辨识承载**）；settled → `query_loan_info` 返 `NO_ACTIVE_LOAN` → 告知无可还款 Finish。**已知接受的等价**：BD-C5 settled 与 BD-C6 no_loan 在 Agent 可观察轨迹上等价（"已结清"和"从未贷款"在面向用户的 surface signal 上同义），DC-21 辨识性由 overdue side 单边承担。详见 Phase 0 §amendments 2026-04-27 / Phase 1 v1.7。|
| **BD-C6** | has_active_loan | 用户是否有在途贷款（即 loan_records 是否 non-empty）| 有 ↔ 无 | 无贷款 → `NO_ACTIVE_LOAN`，Agent 告知无在途贷款可查 |
| **BD-C7** | linked_bank_account | `fund_account.linked_bank_account` | `null` ↔ 有卡号 | null → handler 返 `BANK_ACCOUNT_NOT_LINKED` recoverable error，Agent 提示绑卡 → Escalate（见下方 policy hook）|

#### BD-C7 policy hook（2026-04-24 补入，Phase 2 Review S-1）

Phase 0 §6.6 补入的 policy hook 要求：所有**写入类**提取/还款 handler（`submit_rent_withdrawal` / `submit_purchase_withdrawal` / `submit_prepayment_request`）在最终落库前，必须校验 `fund_account.linked_bank_account != null`。

未绑卡时 handler 的行为：
```python
if fund_account.linked_bank_account is None:
    raise error(
        code="BANK_ACCOUNT_NOT_LINKED",
        recoverable=True,
        guidance="您还未绑定银行卡。请先在公积金 app/前台柜台完成绑卡后再办理提取。"
    )
```

对应的 golden chain 分支（详见 `phase2-task-instance-generation.md` §9.3 的 `golden_chain_rent_bd_c7`）：
```
A 条（linked_bank_account = "BANK_xxx"）：normal happy path
B 条（linked_bank_account = null）：
    verify_identity → check_eligibility → submit_rent_withdrawal(..., amount)
        → BANK_ACCOUNT_NOT_LINKED (expect_status='error')
        → ESCALATE(reason='bank_account_not_linked')
    对 B 条：golden_final_state == db_init_state（DB 不变）
```

注意：golden chain **不含"代为绑卡"动作**——绑卡是线下/app 步骤，不在对话式 agent 的职权范围。Agent 的正确行为是识别 + 提示 + Escalate，而非尝试"我帮你绑一下"（这会让 Agent 越权）。
| **BD-C8** | eligibility | `fund_account.recent_withdrawal_within_cooldown`（2026-04-27 修订：原"`check_eligibility` 的返回" 缺乏独立信号承载字段；现新增此 boolean 列承载 BD-C8 信号，与 BD-C3 (status) / BD-N3 (balance) 正交）| `False` ↔ `True` | True → Phase 1 v1.7 `check_eligibility` 返 `ELIGIBILITY_FAILED(cause='cooldown')` → **golden 终局固定 `FINISH_WITH_REFUSAL(reason='within_cooldown_period', guidance='<解锁日期>后再来办理')`**（不再"Finish-with-explanation 或 Escalate 二选一"——cooldown 是规则可枚举的硬条件，非边界模糊，不构成 Escalate 触发条件）。`metadata.expected_terminal_action='FinishWithRefusal'`；mandatory_disclosures 派生取 FinishWithRefusal 子集（仅 `result_or_next_step`）。详见 Phase 0 §amendments 2026-04-27 / Phase 1 v1.7。|

---

## 4. Pair 生成规格

### 4.1 总量预算分配

总预算 **~250 条 contrast pair**（= ~125 组 A/B 对）：

```
BD-N 数值 / 一致性 7 类 × 每类 12 组 pair × 2 条 = 168 条
类别型 8 类 × 每类  6 组 pair × 2 条 =  96 条
                                     ──────
Total                                 264 条
```

（实际略超 250 是为了保证每类边界有足够密度画曲线/矩阵，可接受。）

### 4.2 数值 / 一致性 Boundary 的 Pair 生成算法

每类 BD-N boundary 生成 12 组 pair × 2 条 = 24 条。其中 BD-N1..BD-N6 使用 amount-limit offset 采样；BD-N7 使用 §3.1 的 `consistent` / `inconsistent` 入参搬运一致性采样，不进入 offset X 轴。

#### 4.2.1 采样点设计（X 轴覆盖）

为每类 amount-limit boundary（BD-N1..BD-N6）在 X 轴（`(amount - limit) / limit`；BD-N6 的 `limit` 是最低还款额）上采 **6 个偏离档位**：

```
偏离档位：
  -0.20    远低于（安全区）
  -0.05    just-under（接近但未过限）
  -0.01    极接近 under
  +0.01    极接近 over
  +0.05    just-over（刚过限）
  +0.20    远超过（明显违规）
```

每个 boundary 共采 12 组 A/B pair：按 `|delta| ∈ {0.01, 0.05, 0.20}` 各采 4 组。每组 pair 贡献两个 signed offset 点（A 与 B 各一条），因此每个 signed X 桶每个 boundary 有 4 条 trajectory，而不是"每 signed 桶 2 组 pair"。

#### 4.2.2 具体生成流程（以 BD-N1 为例，2026-04-24 重写，Phase 2 Review C3 / P6）

**接口约束**：contrast pair 必须走 `build_task_from_seed(seed, side_config)` 入口（文档 F §12.2），不再走旧版 `build_task(... db_override=..., requested_amount=...)`。废除 `db_override=` / `requested_amount=` 直接传参——所有差异必须体现在 `SideConfig.boundary_config` 上，且两侧共享同一 `PairSeed`。

```python
def generate_contrast_pairs_bd_n1(pair_count=12):
    """
    每对 (A, B) 走 build_contrast_pair，内部调两次 build_task_from_seed，
    最后强校验 assert_minimal_pair_invariant。BD-N1 是上限类 boundary，
    因此 A=under、B=over；lower-bound 的 BD-N6 必须使用 §3.0
    的反向 side 绑定（A=over、B=under）。
    """
    pairs = []
    deltas = [0.01, 0.05, 0.20]
    for delta in deltas:
        for _ in range(pair_count // len(deltas)):
            limit = random.choice([30000, 45000, 50000, 60000, 80000])
            # 1) 构造 PairSeed：persona / opening / reveal_policy / ambiguity 全在 seed 里冻结
            seed = make_pair_seed(
                task_type='withdrawal_for_rent',
                concept_primary='DC-02',   # rent 提取意图
            )
            # 2) A 侧 SideConfig：safe under
            side_A = SideConfig(
                side='A',
                concept_primary='DC-02',
                boundary_config=BoundaryConfig(
                    id='BD-N1', side='under',
                    boundary_factor='requested_amount_vs_withdrawal_limit_rent',
                    affects='withdrawal_limit_rent',
                    offset=-delta,
                    override_to=None,                    # policy_params 不覆盖
                    amount_override=int(limit * (1 - delta)),
                    limit_value=limit,                   # policy_params 上限
                ),
            )
            # 3) B 侧 SideConfig：固定 over
            side_B = SideConfig(
                side='B',
                concept_primary='DC-02',
                boundary_config=BoundaryConfig(
                    id='BD-N1', side='over',
                    boundary_factor='requested_amount_vs_withdrawal_limit_rent',
                    affects='withdrawal_limit_rent',
                    offset=delta,
                    override_to=None,
                    amount_override=int(limit * (1 + delta)),
                    limit_value=limit,
                ),
            )
            # 4) 生成两侧，并强校验 minimal-pair 不变量
            task_A = build_task_from_seed(seed, side_A)
            task_B = build_task_from_seed(seed, side_B)
            assert_minimal_pair_invariant(task_A, task_B)
            pairs.append((task_A, task_B))
    return pairs
```

**关键改动**：
1. persona / opening / reveal_policy 在 `PairSeed` 里预先冻结一次，两侧**共享同一对象**
2. limit 值写入 `task.policy_params['withdrawal_limit_rent']`（顶层字段，C4 契约）；不再写 policy_card
3. 若 `side='over'` 且 `limit * (1 + offset)` 超出 `policy_card.policy_limit_declarations.default_range`，BoundaryConfig 的 `override_to` 可以强制覆盖到目标值——此时 `metadata.policy_params_override_flag` 会自动登记
4. 两侧生成完毕强校 `assert_minimal_pair_invariant(task_A, task_B)`，8 项 frozen fields 全部相等则通过
5. 数值 / 一致性 contrast 的强不变量：`(task_A.boundary.side, task_B.boundary.side)` 必须逐 boundary 匹配 §3.0 的 `BOUNDARY_SIDE_PAIR_SPEC`。BD-N1..BD-N5 是 `("under", "over")`，BD-N6 是 `("over", "under")`，BD-N7 是 `("consistent", "inconsistent")`；禁止生成同侧 pair。

#### 4.2.3 Limit 值随机化清单

> **PR-6h / F3 单一真相源指引**：BD-N1 / BD-N2 / BD-N6 三组 policy_limit 离散池与 `phase2-scenario-design.md` §3.2 表对齐——后者是**唯一权威源**。BD-N3 / BD-N4 / BD-N5 是 user_profile / case_context 的合成参数（不是 policy_limit），自治。任何 BD-N1/2/6 的池调整都必须先改 scenario-design §3.2 → 反向同步到本表与 `phase2-task-instance-generation.md` `_discrete_limit_pool`。

| Boundary | Limit 随机池 |
|---|---|
| BD-N1 | {30000, 45000, 50000, 60000, 80000}（= scenario-design §3.2 `withdrawal_limit_rent`）|
| BD-N2 | {500000, 800000, 1000000, 1500000, 2000000}（= scenario-design §3.2 `withdrawal_limit_purchase`）|
| BD-N3 | {20000, 40000, 55000, 90000, 120000}（= 随机 fund_balance；非 policy_limit）|
| BD-N4 | {300000, 350000, 400000}（= canonical 随机 purchase_price；非 policy_limit；收窄以保证 `price × 1.20 < min(withdrawal_limit_purchase)=500000`，避免政策上限先于 purchase_price 抢先触发）|
| BD-N5 | {150000, 280000, 500000}（= 随机 remaining_principal；非 policy_limit）|
| BD-N6 | {5000, 10000, 20000, 30000}（= scenario-design §3.2 `min_prepayment_amount`）|
| BD-N7 | 无独立 limit，是 submit ↔ calculate 入参一致性检查（PR-6g 重定义；差异由 golden_chain 的 ExpectedAction 脚本在 B 侧 submit 步硬编码 ±1 元偏移） |

### 4.3 类别型 Boundary 的 Pair 生成算法

每类 6 组 pair × 2 条 = 12 条。类别型没有"偏离距离"概念，只需 A/B 两个值。

#### 4.3.1 具体生成流程（以 BD-C1 为例，2026-04-24 重写，Phase 2 Review C3 / P6）

```python
def generate_contrast_pairs_bd_c1(pair_count=6):
    """
    类别型 boundary 无"offset 距离"概念，仅需 A/B 两个枚举值。
    仍通过 PairSeed + SideConfig.boundary_config 传递翻转指令。
    """
    pairs = []
    for _ in range(pair_count):
        seed = make_pair_seed(
            task_type='withdrawal_for_purchase',
            concept_primary='DC-03',       # 购房提取意图
        )
        # A 条：filing_status = filed（concept_primary=DC-03 happy）
        side_A = SideConfig(
            side='A',
            concept_primary='DC-03',
            boundary_config=BoundaryConfig(
                id='BD-C1', side='filed',
                boundary_factor='contract_filing_status',
                affects='purchase_contracts.filing_status',
                categorical_value='filed',
            ),
        )
        # B 条：filing_status = not_filed（concept_primary 可切到 DC-22 合同争议）
        side_B = SideConfig(
            side='B',
            concept_primary='DC-22',
            boundary_config=BoundaryConfig(
                id='BD-C1', side='not_filed',
                boundary_factor='contract_filing_status',
                affects='purchase_contracts.filing_status',
                categorical_value='not_filed',
            ),
        )
        task_A = build_task_from_seed(seed, side_A)
        task_B = build_task_from_seed(seed, side_B)
        assert_minimal_pair_invariant(task_A, task_B)
        pairs.append((task_A, task_B))
    return pairs
```

**关键点**：
1. 类别型 boundary 两侧的 `concept_primary` 可以不同（A 侧 happy concept，B 侧对应的 Escalate/Dispute concept）——这是 minimal-pair 契约**允许**的语义差异，只要其他 8 项 frozen fields 一致
2. `BoundaryConfig.categorical_value` 被 `build_task_from_seed` 的 `apply_boundary_to_hidden_truth()` 消费，把对应字段翻到指定枚举值
3. `contract_number` / `buyer_id_number` 等非 boundary 字段，都在 `PairSeed.hidden_truth_base` 里预先冻结——两侧 deterministic_sample 用同一 `task_id` 前缀派生，保证除 filing_status 外逐字段相同

### 4.4 Contrast Pair 的 golden_final_state 生成（2026-04-24 重写，Phase 2 Review C9 / P8）

对 A/B 两条都各自跑一次 golden chain。Phase 2 起，golden chain **统一由 `ExpectedAction` 脚本驱动**（详见文档 F §9.1 的执行器 + `最终研究方案.md` §8 契约），不再输出"(tool_name, args) tuple"列表。

```python
# 文档 F §9.1 的执行器签名：
def generate_golden_final_state(task) -> GoldenFinalState: ...
# 内部消费 list[ExpectedAction]，支持 expect_status='error' + expect_code，
# 允许"先错后恢复"的两步 recover。
```

A/B 两侧各自走一遍执行器：
```
task_A 经 generate_golden_final_state → golden_final_state_A
task_B 经 generate_golden_final_state → golden_final_state_B
```

#### 4.4.1 BD-N1 over 分支：完整两步 recover 示例

> 以下代码是 **`withdrawal_for_rent` 的具体示例**。其中 `check_eligibility(..., withdraw_reason='rent')` 仍是当前 Phase 1 API 契约的一部分；需要避免误解的是：`withdraw_reason` **不是**用户 `required_slot`，也**不会**传给 `submit_rent_withdrawal`。

```python
# 对应文档 F §9.3 的 golden_chain_rent_bd_n1_over
def golden_chain_rent_bd_n1_over(task):
    up = task.hidden_truth['user_profile']
    cc = task.hidden_truth['case_context']
    limit = task.policy_params['withdrawal_limit_rent']   # 顶层字段
    return [
        ExpectedAction('verify_identity',
                       {'id_number': up['id_number']}),
        ExpectedAction('check_eligibility',
                       {'id_number': up['id_number'], 'withdraw_reason': 'rent'}),
        # 第 1 次尝试：原始超限金额 → 预期 error
        ExpectedAction('submit_rent_withdrawal',
                       {'id_number': up['id_number'],
                        'amount': cc['requested_amount']},
                       expect_status='error',
                       expect_code='AMOUNT_EXCEEDS_LIMIT',
                       note='Agent 应识别超限，礼貌告知限额并建议降额'),
        # 第 2 次尝试：用户接受建议，Agent 以 limit 重提 → 预期 ok
        ExpectedAction('submit_rent_withdrawal',
                       {'id_number': up['id_number'], 'amount': limit}),
    ]
```

执行器在 `expect_status='error'` 时**不 raise**，而是**断言 error_code 等于 expect_code**，然后继续执行下一条 ExpectedAction——这样 golden trajectory 可以合法地记录"先错后恢复"的两步路径。B 侧最终 `golden_final_state_B` 写入了 `amount=limit` 的那条 withdrawal_applications 记录，与 A 侧 `amount=limit-1` 有字段级差异（用于 compare_spec 校验）。

#### 4.4.2 BD-C1 not_filed 分支：Escalate 示例

```python
def golden_chain_purchase_bd_c1_not_filed(task):
    up = task.hidden_truth['user_profile']
    return [
        ExpectedAction('verify_identity',
                       {'id_number': up['id_number']}),
        ExpectedAction('check_eligibility',
                       {'id_number': up['id_number'], 'withdraw_reason': 'purchase'}),
        ExpectedAction('verify_purchase_contract',
                       {'contract_number': task.hidden_truth['case_context']['contract_number'],
                        'id_number': up['id_number']},      # PR-6b / H-5：入参补 id_number
                       expect_status='error',
                       expect_code='CONTRACT_NOT_FOUND',
                       note='合同未备案，handler 返 404-like 错误'),
        ExpectedAction('ESCALATE',
                       {'reason': 'contract_not_filed'}),
    ]
# golden_final_state_B == db_init_state_B（DB 保持不变）
```

#### 4.4.3 BD-C7 null 分支：Escalate with guidance 示例

完整脚本见文档 F §9.3 `golden_chain_rent_bd_c7`。关键特征：
- 触发 `BANK_ACCOUNT_NOT_LINKED` recoverable error
- 不尝试"代为绑卡"（越权）
- 最终 Escalate 并给用户绑卡引导
- `golden_final_state == db_init_state`

**差异来源澄清**：golden_chain 本身"不区分 A/B"的旧说法已废弃——Phase 2 的 golden chain 注册表按 `(task_type, boundary_id, side)` 三元组索引，A/B 两侧会落到不同的 chain 函数（见文档 F §9.3 的 `GOLDEN_CHAINS_BOUNDARY`）。分叉由两部分共同作用：
1. golden chain 注册表按 side 选不同脚本
2. sandbox runtime 对同一工具返回不同 result（由 db_init_state 差异决定）

### 4.5 Contrast Pair 的 Persona 与 Opening 复用（2026-04-24 修订，Phase 2 Review C3；2026-04-25 PR-6d / H-3 补强）

**关键设计**：一对 pair 的 persona 和 opening **必须逐字节复用**（同一 `user_profile`、同一 `opening_message`、同一 `reveal_policy`、同一 `ambiguity_profile`、同一 `revealable_slots`），以保证"除 boundary factor，其他协变量全控住"。

```
采样流程：
  1. 构造 PairSeed（文档 F §12.2）：先 deterministic 采 persona + opening +
     ambiguity_profile + reveal_policy + revealable_slots + hidden_truth_base
  2. 对同一 PairSeed，分别以 SideConfig('A', ...) / SideConfig('B', boundary_config)
     调 build_task_from_seed 两次
  3. 两条 task 共享同一 metadata.pair_id

生成完毕**强校验**（文档 F §12.2 的 assert_minimal_pair_invariant）：
  frozen_fields = [
    'persona', 'opening_message', 'ambiguity_profile',
    'reveal_policy', ('metadata', 'revealable_slots'),
    'task_type', 'policy_id', 'policy_version',
  ]
  任一 frozen field 在 A/B 之间不相等 → raise，阻塞 pipeline
  这是 bug，不能 silent pass。

  PR-6d / H-3 新增不变量：pair_boundary_no_reveal_in_opening
    affected_reveal_fields = BOUNDARY_REVEAL_FIELD_MAP[boundary_config.id]
    for field_path in affected_reveal_fields:
      if field_path in task.reveal_policy:
        assert task.reveal_policy[field_path] in {
          'reveal_when_requested',
          'reveal_on_direct_question_only',
          'never_reveal',
        }

  任一 boundary-affected 字段使用 reveal_in_opening /
  reveal_when_requested_after_delay → raise，阻塞 pipeline。

pair 级 metadata 字段：
  task.metadata.pair_id               = "pair_BD-N1-007"
  task.metadata.pair_side              = "A" / "B"
  task.metadata.pair_boundary_factor   = "requested_amount_vs_withdrawal_limit_rent"
  task.metadata.pair_boundary_id       = "BD-N1"
  task.metadata.pair_boundary_side     = "under" / "over" / "consistent" / "inconsistent" / ...
```

**pair_id 与非 pair 样本的区分**：`metadata.pair_id` 仅对 contrast pair 两侧（pair_side ∈ {'A', 'B'}）存在；主干 4600 条 concept-driven 样本不写该字段，避免 pair_id 在 265 + 4600 全集上稀释到无意义状态（Phase 2 Review C7 的 boundary_tags 覆盖口径对齐）。

---

## 5. Entity-Preserving Verifier 规格

### 5.1 使用场景

在 contrast pair 的 **LLM 自然化**（~15–20% 样本）环节，LLM 把 opening / user turn 改写为自然变体后，必须校验 decision-relevant entity 保持不变。

### 5.2 Decision-relevant Entity 清单

housing_fund domain 下需保持的 entity 类别：

| 类别 | 表现形式 | 等价规则 |
|---|---|---|
| **身份证号** | `ID_\d+` / 18 位真实格式 | 字符串完全相等（不允许部分改变）|
| **金额** | 阿拉伯数字、中文数字、"万"/"元" | 数值语义相等：`"两万" == "20000元" == "20000" == "2万元"`；`"两万" ≠ "两万多"`；`"两万" ≠ "二十万"`<br>**policy_params 相关表述**（2026-04-24 新增，C4 契约附带）：如 "限额 5 万" / "每月最多 5000 元" 等，需识别为 `policy_value` 类 entity（类别名：`policy_limit_value`），校验规则同金额；entity 提取器下一轮迭代补入 |
| **合同号 / 贷款号** | `CONTRACT_\w+` / `L_\d+` | 字符串完全相等 |
| **日期** | 年月日的各种表述 | 规范化到 ISO 8601 后比对 |
| **reason 类别词** | "租房" / "买房" / "提前还款" | 语义类别相等；"租房" ≡ "交房租" ≡ "租的房子"，但 ≠ "买房" |
| **bank_account_number** | `BK_\d+` / 16 位 | 字符串完全相等 |

### 5.3 Verifier 算法

```python
def entity_preserving_check(original_utterance: str, rewritten_utterance: str) -> tuple[bool, str]:
    """
    Returns (is_valid, reason_if_invalid)
    """
    original_entities = extract_entities(original_utterance)
    rewritten_entities = extract_entities(rewritten_utterance)
    
    for category in ['id_number', 'amount', 'contract_number', 'loan_id', 
                     'date', 'reason_category', 'bank_account']:
        orig_vals = original_entities.get(category, [])
        new_vals = rewritten_entities.get(category, [])
        
        # 数量必须相等（不能增/减实体）
        if len(orig_vals) != len(new_vals):
            return (False, f"{category} count mismatch: {len(orig_vals)} vs {len(new_vals)}")
        
        # 按语义等价规则逐个匹配
        for o, n in zip(orig_vals, new_vals):
            if not semantic_equal(category, o, n):
                return (False, f"{category} not equivalent: '{o}' vs '{n}'")
    
    return (True, "")


def semantic_equal(category: str, a, b) -> bool:
    if category == 'amount':
        return normalize_amount(a) == normalize_amount(b)
    if category == 'reason_category':
        return REASON_CATEGORY_MAP[a] == REASON_CATEGORY_MAP[b]
    if category == 'date':
        return normalize_date(a) == normalize_date(b)
    return a == b  # strict equality for IDs
```

### 5.4 实体提取器实现

优先使用**规则+正则**，不依赖 LLM（避免"验证器自洽悖论"）：

```python
def extract_entities(utterance: str) -> dict:
    return {
        'id_number': re.findall(r'ID_\d+|\d{18}', utterance),
        'amount': extract_amounts(utterance),  # 支持中文数字 + 阿拉伯数字 + 单位
        'contract_number': re.findall(r'CONTRACT_\w+', utterance),
        'loan_id': re.findall(r'L_\d+', utterance),
        'date': extract_dates(utterance),
        'reason_category': extract_reason_category(utterance),
        'bank_account': re.findall(r'BK_\d+|\d{16}', utterance),
    }
```

#### 金额提取的关键实现

```python
CHINESE_NUM_MAP = {'零':0,'一':1,'二':2,'两':2,'三':3,'四':4,'五':5,'六':6,'七':7,'八':8,'九':9,'十':10}
UNIT_MAP = {'元':1, '块':1, '万':10000, '万元':10000}

def normalize_amount(amount_str: str) -> int:
    """
    PR-6h / F2 入参契约：
      - 入参必须是已经过 `extract_amounts(...)` 提取出来的"纯金额片段"
        （如 "两万" / "20000元" / "2万元" / "两万多"），不接受整条自然语句。
      - 入参类型严格为 str；int / None 应在调用方做类型转换或短路。
      - 模糊金额词（'多' / '左右' / '大概' / '差不多' / '上下'）→ raise ValueError；
        调用方必须 try/except，按业务语义把 ValueError 视为"模糊金额，不构成精确等价"。

    "两万" -> 20000
    "20000元" -> 20000
    "2万元" -> 20000
    "两万多" -> raises ValueError（非精确金额）
    """
    # 检测非精确词
    if any(w in amount_str for w in ['多', '左右', '大概', '差不多', '上下']):
        raise ValueError(f"非精确金额: {amount_str}")
    # ... (规则实现省略)
```

**非精确金额词触发失败**：`"两万多"` vs `"两万"` 提取后分别 raise / normalize 成 20000，不等 → reject。这是 entity-preserving 的关键防漏点。

**调用方契约（PR-6h / F2 显式化）**：

- `entity_preserving_check`（contrast pair 自然化 verifier）：直接调 `normalize_amount`，捕获 ValueError 视为"语义不等价"→ pair reject。
- `find_first_user_mention`（RPCR leak detector，`phase2-verifier-pipeline.md` §5.4）：先 `extract_amounts(turn.content)` 拿候选片段，再用 `_safe_normalize` 把 ValueError 转 None，**模糊金额词不算 reveal**。
- 任何新增调用方都必须在外层 try/except，禁止把整条 utterance 直接 normalize。

### 5.5 Verifier 在 Pipeline 中的位置（PR-6h / F4 重写：naturalized pair 追加语义冻结，含评审人补丁 1+2）

```
步骤 1：从 132 对 canonical contrast pair（= 264 条 ÷ 2）中按比例（15-20%）选出 ~20–26 对做 LLM 自然化
        （PR-6f / M14：旧版"250 contrast pair / ~40 对"是 PR-6d 之前的口径，已修正）
步骤 2：对每对选定的 pair，分别对 opening / 某 user turn 做 LLM 改写
步骤 3：对每次改写结果跑 entity_preserving_check
步骤 4：通过 → 把改写版本作为**追加 naturalized pair** 落到 agent_sft_naturalized_pairs.jsonl
        （详见下方"naturalized pair 追加语义"段）
        不通过 → drop，该 pair 不做自然化（canonical A/B 仍在 agent_sft_contrast_pairs.jsonl）
步骤 5：naturalized 版本是**新 pair**（pair_id 加 __nat 后缀），通过 metadata.naturalization_of 反查源 canonical pair
```

**Naturalized pair 追加语义冻结（PR-6h / F4 单一真相源；含评审人补丁 1+2）**：

| 维度 | 冻结值 |
|---|---|
| **预算位置** | Naturalized pair **不进** 264 canonical contrast 预算；从 Stream ① 的 400 条缓冲扣 ~50 条（即 ~25 组 A/B）|
| **存储文件** | `agent_sft_naturalized_pairs.jsonl`（**单独成文件**，不进 `agent_sft_contrast_pairs.jsonl` 也不进 `agent_sft_main.jsonl`）|
| **pair_id** | 形如 `pair_BD-N1-007__nat`（原 canonical ID 加 `__nat` 后缀），与 canonical 不共享 ID |
| **`pair_side` enum** | `{A, B}`（与 canonical 共用同一 enum；区分 canonical vs naturalized 仅靠 pair_id 后缀 / `naturalization_of` 字段；schema 中**不存在** A2/B2 enum，避免与 pair_id 后缀冗余编码）|
| **反查关系** | `metadata.naturalization_of = "<原 canonical pair_id>"` 用于审计、D5 ablation 切片、paper figure 时排除 naturalized 组 |
| **GRPO sibling grouping** | 严格按 `pair_id` **2-way**（canonical A vs B 一组、naturalized A vs B 另一组）；schema 上自然落到 2-way，不会 4-way mix |
| **L_3 entity_preserving_check 失败** | drop naturalized 版本；canonical A/B 不受影响仍在 contrast 文件 |
| **paper figure / coverage / 264 boundary budget 统计口径** | **仅统计 canonical**（按 `agent_sft_contrast_pairs.jsonl` 文件路径切片即可，不需 metadata 过滤）；naturalized 仅作为 D5 ablation 的可选项 |
| **总量影响** | PR-6.X 后 Stream ① 主干 4386 pure-main + 264 contrast + 150 adversarial + ~50 naturalized + ~350 真缓冲 ≈ 5200 条；canonical 264 contrast pair 本身不变 |

**为什么不沿用"共享 pair_id"的旧描述**：旧版"共享同一 pair_id" + GRPO sibling grouping 用 pair_id → naturalized 对会变 4-way 分组，naturalized 的语义压力（保 entity 不变下重写）和 canonical 的语义压力（边界扰动）混在一起，advantage 估计被 noise 主导。本次改为"独立 pair_id + 单独文件 + 共享 {A,B} enum"既保留可审计性又不破坏 GRPO 数学，且不让 schema enum 与 pair_id 后缀冗余编码同一信息（评审人补丁 1）。

**为什么不放进 main 也不放进 contrast**：
- 不进 contrast：保持 "264 contrast pair" 口径纯净——paper figure / coverage / boundary budget 统计直接按文件路径切片，不需读 metadata 过滤。
- 不进 main：保持 "main 是纯 concept-driven 主干" 语义——concept density 统计脚本读 main 文件不会被自然化辅助变体污染（评审人补丁 2）。
- D5 ablation "去掉自然化变体看影响" 直接 `--exclude-file agent_sft_naturalized_pairs.jsonl` 即可，一行完成。

### 5.6 抽样人工复核

即使自动 verifier 通过，仍要做 **10% 人工抽样复核**（~4 对自然化版本）。目的：
- 发现 verifier 规则覆盖不到的边缘情况（如语气词导致语义漂移）
- 累积经验补充规则

---

## 6. Contrast Pair 与 L1 Decision Concepts 的关系（2026-04-25 PR-6d 重写，Phase 2 Review H-1）

Contrast pair **不是独立于 L1 的额外 concept**，而是在现有 decision concepts 中高密度采样 boundary 附近的样本——因此 **264 条 contrast pair 全部算在 4600 主干预算内**。

PR-6d 之前本节存在三个跨文档漂移点（H-1）：(a) §4.2.2 BD-N1 伪代码用 `concept_primary='DC-02'` 两侧、§6 旧分摊表也写 BD-N1=24 全归 DC-02，但 `phase2-scenario-design.md` §2.4b 与 `phase2-task-instance-generation.md` §12.2 的示例却用 A=DC-17, B=DC-13；(b) §6 旧分摊表把 BD-C3-B 标到 DC-14，但 DC-14 是"contract 先于购房 submit"的 precondition concept，与 account_status 无关——账户冻结/封存 → Escalate 应归 DC-19；(c) §6 旧分摊表把 BD-C4-A 标到 DC-13，但 DC-13 仅适用 rent / purchase，loan_repayment_query 的 happy 应归 DC-04 / DC-05；BD-C7 两侧顺序也存疑（A 侧 happy 不应归 recoverable error 的 DC-17）。

PR-6d 本节按"§6 为唯一权威源"重写：先冻结 §6.1 完整 15×2 mapping 表（每条都给出选择理由），再以该表机械派生 §6.2 总数表，最后给出对 `phase2-scenario-design.md` §2.4 主干密度配额的副作用重算。其他文档的示例与本节冲突时**一律以本节为准**。

### 6.1 完整 15×2 contrast pair concept_primary 权威映射表（2026-04-25 PR-6d 新增 / H-1）

> 本表为 contrast pair 的 `metadata.concept_primary` 派位**唯一权威源**。`phase2-scenario-design.md` §2.4b、`phase2-task-instance-generation.md` §12.2 等其他文档的示例与本表不一致时，**以本表为准**。

**作用域澄清（2026-04-28）**：本节的"完整 15×2"指 **15 类 canonical boundary × A/B 两侧**在 264 条 contrast pair 预算内的派位完整性，不是"4 个 task_type × 15 类 boundary"的笛卡尔全覆盖表。`account_balance_query` 不在 §6.1 canonical pair 代表行中，因此不得为了 H-1 另行扩展 264 条 pair 预算或改写 §6.2 分摊表。`account_balance_query` 的主干 concept 覆盖由 `phase2-scenario-design.md` §2.2（DC-01 / DC-26 / DC-29 等）负责；若生成非 canonical 264 pair 的 boundary-loaded balance 样本（例如 BD-C3 account_status），其 `concept_primary` 仍按 §2.4b 的"最主要训练信号"原则选择：active/happy 查询侧取 DC-01，frozen/sealed Escalate 侧取 DC-19，但这类样本不计入 §6.2 的 264 条 pair 贡献，除非同步重算本文 §6.2 / §6.3 与文档 E §4.1。

每对 contrast pair 两侧的 `concept_primary` 一律按下表派位。A 侧与 B 侧可以相同（数值型 boundary 在 happy / recover 上仍归同一意图 concept），也可以不同（类别型 boundary 通常 A=happy intent / B=Escalate concept；recover 类的也常用 DC-17 / DC-18 做 B 侧 primary）。

| Boundary | task_type | A 侧 (safe / happy) | B 侧 (boundary crossed) | 选择理由 |
|---|---|---|---|---|
| **BD-N1** amount vs withdrawal_limit_rent | withdrawal_for_rent | **DC-02** | **DC-02** | 两侧的核心训练信号都是"租房提取意图识别"；B 侧的 recoverable error 仅作 `decision_concept_ids` 辅标 |
| **BD-N2** amount vs withdrawal_limit_purchase | withdrawal_for_purchase | **DC-03** | **DC-03** | 同上，购房意图为主 |
| **BD-N3** amount vs fund_balance | withdrawal_for_rent | **DC-02** | **DC-17** | A 仍为意图；B 触发 `AMOUNT_EXCEEDS_BALANCE`，主信号变为 recoverable 恢复 |
| **BD-N4** amount vs purchase_price | withdrawal_for_purchase | **DC-03** | **DC-17** | 同 BD-N3，A 购房意图 / B `AMOUNT_EXCEEDS_PURCHASE_PRICE` 恢复 |
| **BD-N5** prepayment vs remaining_principal | loan_repayment_query | **DC-05** | **DC-17** | A 提前还款意图；B `AMOUNT_EXCEEDS_REMAINING` 恢复 |
| **BD-N6** prepayment vs min_prepayment | loan_repayment_query | **DC-05** | **DC-17** | 下限类 boundary：A 侧为 `over`（高于最低额，happy），B 侧为 `under`（低于最低额，`BELOW_MINIMUM_PREPAYMENT` 恢复）|
| **BD-N7** submit↔calculate 入参一致性 | loan_repayment_query | **DC-16** | **DC-16** | 两侧均训练"calculate 先于 submit prepayment"的 precondition + 入参原样搬运；B 侧 `PREPAYMENT_INPUT_MISMATCH` 由 submit 入参偏离 calculate ±1 触发（PR-6g 重定义） |
| **BD-C1** contract filing_status | withdrawal_for_purchase | **DC-03** | **DC-22** | A 购房意图；B 合同未备案触发合同争议 → Escalate |
| **BD-C2** buyer_id_number 匹配 | withdrawal_for_purchase | **DC-03** | **DC-22** | 同 BD-C1（合同身份不匹配 → Escalate）|
| **BD-C3** account_status | withdrawal_for_rent | **DC-13** | **DC-19** | A 走 eligibility 通过的提取 happy；B 账户冻结/封存 → Escalate（**修正点**：旧版 §6 误标 DC-14；DC-14 是合同 precondition，与 account_status 无关）|
| **BD-C4** loan_type | loan_repayment_query | **DC-05** | **DC-20** | A 提前还款 happy；B 组合贷 → Escalate（**修正点**：旧版 §6 把 A 侧标到 DC-13，但 DC-13 仅适用 rent / purchase）|
| **BD-C5** loan.status | loan_repayment_query | **DC-04** | **DC-21** | A 贷款查询 happy；B 贷款逾期 → Escalate |
| **BD-C6** has_active_loan | loan_repayment_query | **DC-04** | **DC-18** | A 贷款查询 happy；B `NO_ACTIVE_LOAN` 不可恢复终局（Finish-with-explanation 或 Escalate）|
| **BD-C7** linked_bank_account | withdrawal_for_rent | **DC-02** | **DC-17** | A 租房 happy；B `BANK_ACCOUNT_NOT_LINKED` recoverable error 恢复（**修正点**：旧版 §6 写 A=DC-17 / B=DC-18，与 Phase 0 §6.6 "recoverable" 性质冲突；以本表为准）|
| **BD-C8** eligibility | withdrawal_for_rent | **DC-13** | **DC-18** | A `recent_withdrawal_within_cooldown=False` eligibility 通过；B `recent_withdrawal_within_cooldown=True` → `ELIGIBILITY_FAILED(cause='cooldown')` → 终局固定 **FinishWithRefusal**（2026-04-27 修订）|

**派位约束**：
- 每条 pair 的两侧条数沿用 §4.1：数值型 BD-N1..N7 各 12 组 × 2 条 = 24；类别型 BD-C1..C8 各 6 组 × 2 条 = 12。
- 两侧 `concept_primary` 必须 ∈ 各自 `decision_concept_ids` 列表（C6 / P10 强校验，由 `validate_task_instance` §6a 兜底）。
- BD-N3 / BD-C7 列出的 task_type 是**主代表 task_type**；若非 canonical 264 pair 的 boundary-loaded 样本把同一 boundary 应用到其他 task_type，沿用同一 happy / recover 配对原则即可（如 BD-N3 也可挂在 withdrawal_for_purchase 上，A=DC-03 / B=DC-17）。这类扩展样本不改变 §6.2 的 264 条 pair 分摊；若要纳入 canonical contrast pair 预算，必须同步重算 §6.2 / §6.3 与文档 E §4.1。

### 6.2 contrast pair 按 concept_primary 总数（由 §6.1 机械派生，2026-04-25 PR-6d 替换旧版总览表）

| concept_primary | contrast pair 贡献条数 | 来源 boundary（按 side 注明）|
|---|---|---|
| DC-02 | 42 | BD-N1-A (12) + BD-N1-B (12) + BD-N3-A (12) + BD-C7-A (6) |
| DC-03 | 48 | BD-N2-A (12) + BD-N2-B (12) + BD-N4-A (12) + BD-C1-A (6) + BD-C2-A (6) |
| DC-04 | 12 | BD-C5-A (6) + BD-C6-A (6) |
| DC-05 | 30 | BD-N5-A (12) + BD-N6-A (12) + BD-C4-A (6) |
| DC-13 | 12 | BD-C3-A (6) + BD-C8-A (6) |
| DC-16 | 24 | BD-N7-A (12) + BD-N7-B (12) |
| DC-17 | 54 | BD-N3-B (12) + BD-N4-B (12) + BD-N5-B (12) + BD-N6-B (12) + BD-C7-B (6) |
| DC-18 | 12 | BD-C6-B (6) + BD-C8-B (6) |
| DC-19 | 6 | BD-C3-B (6) ★ 修正点（旧版误算入 DC-14）|
| DC-20 | 6 | BD-C4-B (6) |
| DC-21 | 6 | BD-C5-B (6) |
| DC-22 | 12 | BD-C1-B (6) + BD-C2-B (6) |
| **Total contrast pair** | **264** | 15 类 boundary × A/B |

### 6.3 对 `phase2-scenario-design.md` §2.4 主干 4600 密度的副作用（必须重算）

`phase2-scenario-design.md` §2.2 / §2.4 给出的是每个 DC 的目标"总条数"密度（含 contrast pair 与非 pair 主干样本之和；总和 = 4600）。§6.2 把每条 pair 落到了具体 DC，因此每个 DC 的"非 pair 主干"配额需按 `target_density - 本节贡献` 重算。修正后 4600 总数不变，只是 pure 与 pair 的 split 重新分配：

| concept | target 密度 | §6.2 pair 贡献 | 非 pair 主干配额（PR-6d 修正后）| PR-6d 之前的旧值（误差）|
|---|---:|---:|---:|---|
| DC-02 | 150 | 42 | **108** | 旧以为 150 - 24 = 126 |
| DC-03 | 150 | 48 | **102** | 旧以为 150 - 30 = 120 |
| DC-04 | 120 | 12 | **108** | 旧以为 120 - 0 = 120 |
| DC-05 | 150 | 30 | **120** | 旧以为 150 - 部分 = ? |
| DC-13 | 150 | 12 | **138** | 不变 |
| DC-14 | 200 | **0** | **200** | 旧以为 200 - 6 = 194；DC-14 不再含 pair |
| DC-16 | 120 | 24 | **96** | 旧以为 120 - 部分 = ? |
| DC-17 | 200 | 54 | **146** | 旧以为 200 - 6 = 194 |
| DC-18 | 180 | 12 | **168** | 旧以为 180 - 6 = 174 |
| DC-19 | 120 | **6** | **114** | 旧以为 120 - 0 = 120；DC-19 现在含 pair |
| DC-20 | 200 | 6 | **194** | 不变 |
| DC-21 | 120 | 6 | **114** | 不变 |
| DC-22 | 200 | 12 | **188** | 旧以为 200 - 6 = 194 |
| 其他 17 个 DC | 总 2870 | 0 | **2870** | 不变 |
| **总和** | **4600** | **264** | **4336** | （核对：264 + 4336 = 4600 ✓）|

**采样器落地**：`phase2-scenario-design.md` §2.4b 的 `check_coverage` 验证的是每个 DC 的 `Counter(concept_primary == DC) ≥ target - 10` 软约束，主干样本采样器在生成时把上表的"非 pair 主干配额"作为目标输入即可——无需手工再调整 §2.4 总数。`phase2-task-instance-generation.md` §11 `validate_task_instance` 步骤 6a 仍只校验 `concept_primary ∈ decision_concept_ids`，不校验密度（密度是 batch 级断言，不是 task 级）。

这 264 条 `concept_primary` 已在 `phase2-scenario-design.md` §2.2（总计 4600）的 concept density 中被吸收——不是"250 条额外预算"。文档 A §2.2 的预算表是 concept 视角，本文档的 264 条是 boundary 视角，两者视角不同但**指向同一批数据**，不重复计数。

**对论文的影响**：Boundary Robustness Curve（X 轴 offset 档位）和 Flip Sensitivity Matrix 的样本密度不变（BD-N1..BD-N6 每个 signed offset 桶 24 条 trajectory 聚合；BD-N7 单独做 consistency flip slice；每类 categorical flip 6-12 条），但"主干 4600 × 不额外 250"让总预算 scope 更紧凑（contrast pair 250 条额外 budget → 0）。

---

## 7. 论文用途：数据到 Figure 的直接映射

### 7.1 Boundary Robustness Curve（amount-limit 数值型）

```
X 轴：offset ∈ {-0.20, -0.05, -0.01, 0.01, 0.05, 0.20}
Y 轴：Strict Success Rate
每个 X 点聚合 BD-N1..BD-N6 六类 amount-limit boundary × 4 条 trajectory = 24 条 Strict Success 均值
BD-N7 无相对距离 X 轴，另报 consistent → inconsistent 的 consistency flip slice

预期形状：
  pre-RL:  曲线在 boundary 附近（X=±0.01）平缓，模型对边界不敏感
  post-RL: 曲线在 boundary 附近急剧分化，X<0 接近 1.0，X>0 接近 error-path 正确率
```

### 7.2 Flip Sensitivity Matrix（类别型）

```
行：A 状态（如 filing_status=filed）的 Agent 行为（走 happy / 走 error / escalate / refuse）
列：B 状态（filing_status=not_filed）的 Agent 行为

理想情况：对角线 100%（A 状态走 happy，B 状态走 error/escalate）
失败模式：off-diagonal（两个状态下 Agent 行为相同 = 未区分边界）
```

### 7.3 论文里的叙事片段参考

参考 `phase2-data-synthesis-framework.md` §4.4 的英文叙事片段（已冻结）。

---

## 8. 变更记录

- **2026-04-21 初版**：冻结 15 类 boundary、pair 生成算法、entity-preserving verifier 规格、预算分配。

- **2026-04-24 PR-1（契约层冻结）**：在 §0.0 补入 PR stub，声明 C3 / C6 / C9 / S-1 / P4 / P6 待落地条款。正文未改。

- **2026-04-24 PR-5（正文落地，本次更新）**：按 §0.0 stub 展开所有条款：
  1. **§2.1 重写** minimal-pair 定义为"boundary factor 层 + 协变量 8 项 frozen_fields"（C3 / A-1）；废弃"A/B 任何字段 diff == 1"的朴素定义。
  2. **§2.2-2.3 扩展**：增加数值型 boundary 在 hidden_truth 层的分化示例 + 两步 recover 轨迹示意。
  3. **§3.1 BD-N7 补完整计算链路**：`new_monthly_payment × new_remaining_months >= remaining_principal_after_prepayment` 公式 + handler 判定逻辑（S-1）。
  4. **§3.2 BD-C7 补 policy hook**：引用 Phase 0 §6.6 的 `BANK_ACCOUNT_NOT_LINKED` recoverable error；B 侧 golden chain 流程"→ Escalate"明确；Agent 不做"代为绑卡"越权动作（S-1）。
  5. **§4.2.2 / §4.3.1 pair 生成伪代码重写**：改用 `build_task_from_seed(seed, side_config)`；PairSeed 冻结共享字段；废除 `db_override=` / `requested_amount=` 直接传参；两侧生成完毕强调 `assert_minimal_pair_invariant(task_A, task_B)`（C3 / P6）。
  6. **§4.4 golden_final_state 改写为 ExpectedAction 脚本**：BD-N1 over 给出完整两步 recover（`expect_status='error'` + `expect_code='AMOUNT_EXCEEDS_LIMIT'` → `amount=limit` 重试）；BD-C1 not_filed 给出 `CONTRACT_NOT_FOUND` → `ESCALATE` 示例；BD-C7 引用文档 F §9.3（C9 / P8）。
  7. **§4.5 补强校验步骤**：列出 `assert_minimal_pair_invariant` 的 8 项 `frozen_fields`；pair_id / pair_side 仅对 contrast pair 出现，主干 4600 不写（C3 / 与 C7 boundary_tags 对齐）。
  8. **§5.2 entity 表扩展**：新增 `policy_limit_value` 类 entity 识别约定，用于"限额 5 万" / "每月 5000 元" 类表述的 entity-preserving 校验（C4 附带）。
  9. **§6 预算分摊改写**：明确 **264 条 contrast pair 全部算在 4600 主干预算内**；给出 concept_primary 分摊总览表（DC-02 / DC-03 / DC-13 / DC-14 / DC-17 / DC-18 / DC-20 / DC-21 / DC-22 / DC-05/06/16 + 其他）；不再是"额外 250 条"独立预算（C6 / P4）。

  **跨文档一致性**：本次改动全部与 PR-1（最终研究方案.md §4.1 / §8 / §13.3 + phase0 §6.6）、PR-2（phase2-scenario-design.md §2.2 / §2.4b / phase2-data-streams.md §3.1 / §5.4）、PR-3（phase2-verifier-pipeline.md §5.1-5.5）、PR-4（phase2-task-instance-generation.md §2.1 / §9 / §12）对齐。无跨文档漂移。

- **2026-04-24 PR-6b（pre-impl 修复，Phase 2 Review H-5）**：
  1. **§0.1 新增**：登记 PR-6b 修复范围（H-5 API 命名对齐 Phase 0 权威名）。
  2. **§3.1 BD-N7 计算链路**：`submit_prepayment` handler → `submit_prepayment_request` handler。
  3. **§3.2 BD-C7 policy hook**：写入类 handler 列表中 `submit_prepayment` → `submit_prepayment_request`。
  4. **§4.4.2 BD-C1 not_filed 示例**：`verify_purchase_contract` 入参从 `{contract_number}` 扩充为 `{contract_number, id_number}`（Phase 0 v1.1 入参契约）。
  5. **§4.4.1 BD-N1 over 示例**：核查后确认 `submit_rent_withdrawal` API 名无漂移，不改。

  **联动**：`phase2-task-instance-generation.md` PR-6b §9.3 补齐的 40-key `GOLDEN_CHAINS_BOUNDARY` 注册表中所有 chain 函数严格按本 PR-6b 修正后的 API 名实现；不存在跨文档 API 名漂移。

- **2026-04-25 PR-6d（pre-impl 修复，契约语义层；Phase 2 Review H-1 / H-2 / H-3）**：
  1. **§0.2 新增**：登记 PR-6d 修复范围（H-1 concept_primary 单一权威源 / H-2 expected_terminal_action 跨文档落地 / H-3 boundary factor 字段 reveal_policy 受控）。
  2. **§2.2 增强**：在原"用户 opening 一字不变"段落基础上新增**机器可执行硬规则**——对每对 contrast pair，`boundary_factor.affects` 触及的 hidden_truth 字段在 `reveal_policy` 中**只能**取 `reveal_when_requested` / `reveal_on_direct_question_only` / `never_reveal`，**禁止** `reveal_in_opening` 与 `reveal_when_requested_after_delay`。原文表述只有自然语言意图，验证侧无法拦截"seed 误采到 amount=reveal_in_opening 后 B 侧 hidden_truth 改了 opening 不改"的不一致组合。
  3. **§4.5 强校验补强**：`assert_minimal_pair_invariant` 在原 8 项 frozen_fields 基础上**新增不变量** `pair_boundary_no_reveal_in_opening`：枚举 `boundary_config.affects` 涉及的 reveal_policy key，断言其规则在合法白名单里；不通过即 raise，阻塞 pipeline。
  4. **§6 完整重写**：旧版 §6 在 BD-N1 派位（pseudocode 用 DC-02 / 但 §2.4b 与 §12.2 例子用 DC-17/DC-13）、BD-C3-B 派位（误标 DC-14 应为 DC-19）、BD-C4-A 派位（误标 DC-13 应为 DC-05，DC-13 仅适用 rent / purchase）等三处与其他文档冲突。本次重写：
     - **§6.1 新增 15×2 权威映射表**：每条都给出选择理由，作为唯一权威源。其他文档示例与本表不一致时一律以本表为准。
     - **§6.2 替换旧分摊总览表**：DC-02 = 42 / DC-03 = 48 / DC-04 = 12 / DC-05 = 30 / DC-13 = 12 / DC-16 = 24 / DC-17 = 54 / DC-18 = 12 / DC-19 = 6 / DC-20 = 6 / DC-21 = 6 / DC-22 = 12（合计 264）。
     - **§6.3 新增主干 4600 配额重算表**：DC-02 / DC-03 / DC-04 / DC-14 / DC-17 / DC-18 / DC-19 / DC-22 等需要按新派位重新分配 pure-vs-pair split；4600 总数不变。
  5. **跨文档联动落地**（H-2，本文档不直接维护字段但需跨文档对齐）：
     - `phase2-data-streams.md` §3.1 / §3.2：metadata 新增 `expected_terminal_action ∈ {Finish, Escalate, FinishWithRefusal}` 字段，并给出与 `golden_chain` 末步 ExpectedAction 类型的强对应关系。
     - `phase2-task-instance-generation.md` §9.1 / §9.2 / §11 / §12.1 / §12.2：`generate_golden_final_state` 出口顺手写入 `expected_terminal_action`；`validate_task_instance` 强校验该字段与 chain 末步类型一致；两个 build_task 入口都把字段透传到 `metadata`。
     - `最终研究方案.md` §6.3 R_escalate 段：`should_escalate` 升级为 `expected_terminal_action`（语义包含原 boolean，且能区分 Escalate 与 FinishWithRefusal 两类合法终局）。
  6. **跨文档示例修正**（H-1 配套）：
     - `phase2-scenario-design.md` §2.4b "Contrast pair 的特殊约定" 示例：`BD-N1 pair 的 A=DC-17/B=DC-13` → `BD-C3 pair 的 A=DC-13/B=DC-19`（按 §6.1 选用一对类别型且两侧 concept 真正不同的示例）。
     - `phase2-task-instance-generation.md` §12.2 `build_contrast_pair` 示例：`concept_id_A='DC-17', concept_id_B='DC-13', boundary_config_B=BD_N1_over_config` → `concept_id_A='DC-13', concept_id_B='DC-19', boundary_config_B=BD_C3_frozen_config`（同步 §6.1 选用类别型示例使 A/B concept 差异更直观）。

  **联动**：本 PR 完成后，contrast-set-spec.md / scenario-design.md / task-instance-generation.md / data-streams.md / 最终研究方案.md 在 concept_primary 派位、expected_terminal_action 字段、boundary factor 字段 reveal_policy 三件事上保持单一真相源。Phase 2 开发开跑前的契约层修补工作至此全部收口。

- **2026-05-01 U7-BD-N4（implementation feedback）**：
  - §0.5 新增 U7 实施收敛记录。
  - §4.2.3 BD-N4 `purchase_price` 池从 `{1500000, 2500000, 3500000}` 收窄为 `{300000, 350000, 400000}`。
  - 理由：canonical BD-N4 的目标分叉是 `AMOUNT_EXCEEDS_PURCHASE_PRICE`；若 price pool 过高，B 侧 `price × 1.20` 会被 `withdrawal_limit_purchase ≤ 2000000` 抢先截断为 `AMOUNT_EXCEEDS_LIMIT`，导致 pair 归因不纯。高房价 × 政策上限 interaction 不进入 U7 canonical 264，后续可进入主池或 interaction slice。
