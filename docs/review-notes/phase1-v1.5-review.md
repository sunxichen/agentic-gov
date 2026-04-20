# Phase 1 v1.5 Code Review 记录

> 日期：2026-04-19
> 输入：v1.4 PRD + v1.4 代码（对应 `src/agentic_gov/` 全量）
> Reviewer：GPT-5.4（主）、Gemini-3.1-pro（交叉）
> 裁决者：项目负责人（对每项 issue 给出接受/拒绝判断）
> 输出：本次一次性整改 v1.5，代码 + PRD 同步更新。

这份文档留作研发史料，记录"v1.4 规格为什么在冻结面上仍有 5 处遗漏"的来龙去脉、三方不同意见的 tension 点与最终取舍，避免将来忘掉这套设计是如何收敛到现状的。

---

## Issue 概览

| # | 等级 | 是否采纳 | 一句话概括 |
|---|---|---|---|
| 1 | Blocker | ✅ 采纳 | `identity_verified` 等 flag 没有绑定到具体身份 → 验 A 查 B 能过 |
| 2 | Blocker | ✅ 采纳 | `contract_verified` 没绑合同 / 买方 → 能拿 C_OK 提交 C_OTHER |
| 3 | High | ✅ 采纳 | `call_log` 只是 tuple，内部 `ToolCallRecord` 仍可变，handler 可反向污染 |
| 4 | Medium | ✅ 采纳（改回 `["id_number"]`） | HF-LOAN-REPAY `required_slots` 与 §6.4 条件式语义不一致 |
| 5 | Medium | ✅ 采纳（但修 PRD 措辞+加校验） | `TaskTypeRegistry` 缺字段 + `build_sandbox` 忽略 policy_id/version |

---

## Issue 1 / 2：subject 绑定

### 暴露的漏洞

Reviewer 本地复现：

```python
sb.execute("verify_identity", {"id_number": "A"})            # ok -> identity_verified=True
sb.execute("query_account_info", {"id_number": "B"})         # 成功返回 B 的数据   ← 漏洞 1

sb.execute("verify_purchase_contract", {"contract_number":"C_OK", "id_number":"A"})  # ok
sb.execute("submit_purchase_withdrawal",
           {"id_number":"A", "contract_number":"C_OTHER", "amount":...})             # 成功  ← 漏洞 2
```

根因：v1.4 的 `RuntimeFlags` 存 `dict[str, bool]`，flag 与具体 subject 脱钩；handler 的数据一致性（query/submit 真的操作同一个人 / 同一份合同）全靠"自觉"，引擎不拦。

### 方案演化

#### 方案 A（我最初的方案，后放弃）：`bool | str | set[str]` union

- 想把 flag value 类型扩成 union，根据具体 flag 语义切分。
- **放弃理由**：
  1. 单 episode 内可能多次 verify，`str` 只能存一个会丢失；切到 `set[str]` 又和 `bool` 混合，union 类型在 mypy / 序列化上都很难受。
  2. 迟早遇到**复合 subject**（`contract_verified` 的自然 subject 是 `(id_number, contract_number)`），`str` 根本不够用。
  3. GPT 直接指出问题，数据模型从一开始就该显式区分 global / scoped。

#### 方案 B（GPT 初稿）：`scoped_flags: dict[str, set[tuple]]` + `ApiSpec` 加 `subject_refs`

- 引入 `RuntimeFlags` 的 scoped / global 二分 + `ApiSpec.(pre|post)condition_subject_refs`。
- ref 语法 `args.<field>` / `result.<field>`（含 `db.*` 作为扩展口）。
- **我的初次反应**：想"瘦身"，提议去掉 `args.` 前缀（直接用 arg 名 tuple）、暂时不开 `result.*` / `db.*`。理由是当前 9 API 都是 args-only，预留的扩展点没实际命中。
- **用户挑出错**：那句"永远不会出现 `subject 来自非 args 源`"站不住脚——我自己列的绑定表里，`loan_info_retrieved` 绑 `(id_number, loan_id)` 其实就是这种情况：`loan_id` 是 `query_loan_info` 的**返回值**，不在 args。

#### 方案 C（最终采纳）：保留 `args.*` + `result.*` 双前缀，`db.* / call_log.*` 不开

收敛到这里是因为：

1. `result.*` **现在就有硬命中**（query_loan_info 的 loan_id）；去掉就退回"handler 兜底"，白白放弃把"Agent 必须原样搬运 `loan_id`"做成引擎契约的机会。
2. `db.*` / `call_log.*` 目前零命中；`call_log` 的跨调用读已经在 handler 里做（`PREPAYMENT_INPUT_MISMATCH`），引擎不需要代劳。保留扩展口 = 净负债。
3. 两种 ref 来源刚好对应"handler 执行前有什么"：precondition 阶段只有 args；postcondition 阶段 args + result 都有。天然可静态校验。

### 最终 subject 绑定表（冻结）

| flag | 写入（postcondition） | 读取（precondition） | 命中问题 |
|---|---|---|---|
| `identity_verified` | `verify_identity: (args.id_number,)` | `所有下游: (args.id_number,)` | Issue 1 |
| `eligibility_confirmed` | `check_eligibility: (args.id_number,)` | `submit_*: (args.id_number,)` | 防跨身份 |
| `contract_verified` | `verify_purchase_contract: (args.id_number, args.contract_number)` | `submit_purchase_withdrawal: (args.id_number, args.contract_number)` | Issue 2 |
| `loan_info_retrieved` | `query_loan_info: (args.id_number, result.loan_id)` | `calculate_prepayment / submit_prepayment_request: (args.id_number, args.loan_id)` | 长程搬运 |
| `prepayment_calculated` | `calculate_prepayment: (args.id_number, args.loan_id)` | `submit_prepayment_request: (args.id_number, args.loan_id)` | 长程搬运 |

几个值得记住的决策：

- **`eligibility_confirmed` 只绑 `(id_number,)`** 而不是 `(id_number, withdraw_reason)`。跨 reason 漏用由上一层 `policy_card.allowed_tools` 管控（HF-WD-RENT 不把 `submit_purchase_withdrawal` 写进 allowed_tools，反之亦然），不需要在 flag 层重复。
- **`submit_purchase_withdrawal` handler 仍保留 `buyer_id_number == id_number` 的二次校验**，新增错误码 `CONTRACT_OWNER_MISMATCH`（unrecoverable）。纯粹防御性：scoped flag 已经保证这件事，但如果未来有人弱化 binding，handler 层不该塌。
- **引擎 scope 校验**：Sandbox 构造时对全部 ApiSpec 扫一遍，同一 flag 名的 arity 不一致立刻 raise。避免"新增 spec 时忘加 subject_ref"造成的静默漂移。

---

## Issue 3：call_log 真正只读

v1.3 PRD §8.6 承诺 "handler 收到的是只读 call_log 视图"。实现只是 `tuple(self._tool_call_log)`：外层不可变，内层 `ToolCallRecord` 是普通 Pydantic v2 模型，`request_args` 是普通 dict。handler 一句 `call_log[0].request_args["x"] = "y"` 就污染了权威历史。

**修复**：

- `ToolCallRecord.model_config = ConfigDict(extra="forbid", frozen=True)` — 字段直赋值被 Pydantic 拒。
- 引擎每次派发到 handler 前把 `call_log` 做一次 `model_copy(deep=True)`，handler 即便就地修改 `request_args` 字典，也只影响自己本地的副本。
- `sandbox.tool_call_log` public property 同理每次返回深拷贝，外部调用者改了 snapshot 也不会反向污染。
- 新增 2 条回归：(a) handler `call_log[0].tool_name = "X"` 应抛 `ValidationError`；(b) handler mutate `call_log[0].request_args` 后 `sandbox.tool_call_log` 不受影响。

**代价**：每次派发多一次深拷贝；call_log 通常十条量级，成本可忽略。

---

## Issue 4：HF-LOAN-REPAY required_slots

这是本轮最有意思的一条，两位 reviewer 给出**相反**建议：

- **Gemini**：PRD §6.4 要求 prepayment 场景含 `prepayment_amount, prepayment_type`，v1.4 实现缺失 → 让我加上。
- **GPT-5.4**：PRD §6.4 原文是"id_number 必填；prepayment_amount / prepayment_type **仅在 prepayment 分支需要**"，v1.4 实现把这三个都塞成无条件必填，反而偏离条件式语义 → 让我去掉后两个。

### 我的裁决过程

把两个方案对"训练信号"的影响拆开看：

**若保留三个 slot**（Gemini 建议）：
- Agent 更容易学成 "slot 填满再动手"；prepayment 分支里不会忘问金额和类型。
- **代价**：纯查询场景 Agent 也会冒出"您打算还多少钱"这种不必要的追问，偏离"先查系统，再决定"的训练目标。

**若只留 id_number**（GPT 建议）：
- Agent 会走成 "先 query_loan_info 拿 loan_id / remaining_principal，再根据用户意图分叉"。
- 约束不消失：`calculate_prepayment` / `submit_prepayment_request` 的 `required_args` + `PREPAYMENT_INPUT_MISMATCH` + v1.5 scoped `prepayment_calculated` 三道联合把 prepayment 分支的参数要求写死。
- **代价**：如果 SFT 示例不够强，Agent 可能在 prepayment 分支直接调 calculate 被错误码打回 → 但这正是 RL 要教的"错误恢复"能力，不是 bug。

我在意的是"长程数据搬运"能力，不是"一股脑收集信息"。GPT 的方案更贴合这个目标，因此采纳。

**落地措施**：

1. `HF-LOAN-REPAY.required_slots = ["id_number"]`。
2. PRD §6.4 补充一段"conditional slot 为什么不列入 required_slots"的解释，把这个决定钉死。
3. §9.5 新增一条"required_slots vs required_args 分工原则"：前者是"Agent 要向**用户**收集的"，后者是"调用工具前必须凑齐的参数"——二者重叠但不相等。

### 一个副作用

policy_card 现在暴露给下游 Agent 的 prompt 不再要求 prepayment_amount/type，这意味着：

- Phase 3 SFT 的样本合成需要显式教会 Agent "prepayment 分支要补问金额和类型"，不能假设 policy_card 帮忙说了。
- Phase 5 的 verifier / teacher 不需要针对这三个 slot 做特殊处理。

---

## Issue 5：TaskTypeRegistry / build_sandbox

### 问题

- §14 原文：`TaskTypeRegistry.get()` 返回"包含 golden_chain / compare_spec / mandatory_disclosures / policy_card / api_specs / tool_handlers 的对象"。
- 实现：`TaskTypeBundle` 只有 `task_type / policy_card / api_specs / tool_handlers`。
- `build_sandbox` 完全忽略 `task.policy_id / task.policy_version`，意味着 Phase 2 合成一个 policy 元数据写错的 task，sandbox 也会默默按旧 policy 跑。

### 我的裁决

GPT 说的是对的但有概念混淆：`golden_chain` / `compare_spec` / `mandatory_disclosures` 其实是 **per-task**（`CanonicalTask`）字段，不是 per-task_type 级 registry 应该返回的东西。原 §14 措辞本身就把两类数据搅在一起。

因此修复分两步：

1. **修 PRD §14 措辞**：明确"per-task 字段住 `CanonicalTask`，registry 只管 per-task_type 的 policy_card / api_specs / tool_handlers"。Phase 2/5 读 per-task 数据时直接从 `CanonicalTask` 拿。
2. **加 policy 一致性校验**：`build_sandbox` 拿到 bundle 后，对 `task.policy_id == bundle.policy_card.policy_id` 与 `task.policy_version == bundle.policy_card.policy_version` 做断言，不一致抛新异常 `PolicyMismatchError`。
3. 新增 2 条回归：policy_id 不一致 → raise；policy_version 不一致 → raise。

---

## 交付清单

### 代码改动

```
src/agentic_gov/
├── schemas/
│   ├── api_spec.py          # +precondition_subject_refs / +postcondition_subject_refs + ref grammar validator
│   └── sandbox.py           # ToolCallRecord frozen=True
├── sandbox/
│   ├── runtime_flags.py     # 重写：global_flags + scoped_flags (set[tuple])
│   └── engine.py            # subject-aware precondition / postcondition + deepcopy call_log view + _validate_flag_scopes
├── task_loader.py           # +PolicyMismatchError + 构造前校验
└── task_types/housing_fund/
    ├── common.py            # verify_identity / check_eligibility subject_refs
    ├── account_balance_query.py
    ├── withdrawal_for_rent.py
    ├── withdrawal_for_purchase.py  # +buyer_id 二次校验 + CONTRACT_OWNER_MISMATCH 入 spec
    └── loan_repayment_query.py     # required_slots 回归 + subject_refs
```

### 测试改动

- 删除 `test_query_account_info_record_not_found_after_verify`（它实际上在测试 Issue 1 的漏洞行为）。
- 4 份 integration 测试里跟 `PRECONDITION_NOT_MET.error_detail` 强等于的断言改为字段级断言 + 新增 `required_subject` 检查。
- 新增 `tests/unit/test_subject_bindings.py`：16 条，覆盖 Issue 1/2/3/5 + subject_ref grammar + scope 跨 spec 一致性。
- 新增 `tests/unit/test_policy_cards.py`：5 条，Issue 4 的 `required_slots` 形状回归。
- 重写 `tests/unit/test_runtime_flags.py` 适配新 scoped API。

### 质量门

- `pytest`：86 passed / 0 failed。
- `mypy strict`：40 source files，0 issues。
- `ruff check / format`：全绿。
- 覆盖率：`sandbox/` 91%+，`task_types/housing_fund/` 88%+，总体 87%。

### 文档改动

- `research-proposal/phase1-sandbox-environment.md`：版本 v1.4 → v1.5；变更日志首段为本次修订；§5.3 / §5.5 / §6.4 / §8.3 / §8.6 / §9.5 / §10 / §12 / §14 分别同步。
- `docs/review-notes/phase1-v1.5-review.md`：本文件。

---

## 未解决 / 推迟

- **为什么 scoped flag 的 delta key 用 `"<flag>:<subject-repr>"` 而不是嵌套结构**：`runtime_flags_delta` 是 `dict[str, bool]`，改嵌套会 breaking；用 `|` 分隔 subject 字符串化够调试用了。若 Phase 2 debug 工具需要结构化 delta 再扩展。
- **`db.*` / `call_log.*` 作为 subject 源**：显式不做，走 schema version bump 才允许。
- **policy_version 的语义版本号比较**：当前只做字符串 exact 相等。未来若需要支持"兼容版本范围"（如 minor 向后兼容），再加正式的 semver 比较。
