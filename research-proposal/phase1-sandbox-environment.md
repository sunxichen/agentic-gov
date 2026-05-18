# Phase 1：Sandbox 环境构建方案（PRD）

> 状态：**设计稿（待审核）**
> 版本：v1.6
> 日期：2026-04-26（初版 2026-04-17）
> 依赖：`最终研究方案.md`（第 4、5、13 节）、`phase0-scope-housing-fund.md`
> 代码实现位置：`agentic-gov/`（独立 repo，src-layout，package 名 `agentic_gov`）

---

## 变更日志

### v1.7（2026-04-27）

本次修订来自 Phase 2 pre-impl review 对 BD-C8 / BD-C5 信号可辨识性的硬冲突诊断，对应 Phase 0 同日 amendment（"BD-C8 / BD-C5 信号可辨识性修复"）。Phase 1 侧的两处 handler 落地义务和 schema 扩展如下；不修改任何 v1.6 已冻结的 subject binding / policy_params / mandatory_disclosures 终局结构。

#### 1. `check_eligibility` 新增 cooldown 判定

- **动因**：BD-C8 在 Phase 2 `BOUNDARY_DB_FIELD_MAP` 里被声明为 `set()`，意味着 B 侧不应改动 `fund_account.status` / `balance`（否则与 BD-C3 / BD-N3 信号同源），但 v1.6 之前 `check_eligibility` 完全靠 status / balance 判定，没有独立的 eligibility 控制字段。结果 BD-C8 B 侧无任何 DB 字段可翻 → sandbox 必返 eligible，golden_chain 与 sandbox 对不上。
- **schema 扩展**：`fund_account` 新增 `recent_withdrawal_within_cooldown: bool` 字段（语义：用户上次提取在政策规定的冷却期内）。Phase 0 §6.1 / §6.3 表 1 同步新增。
- **handler 落地**：`handle_check_eligibility` 在 status / balance 两道判定之后追加第三道：
    ```python
    if row.get("recent_withdrawal_within_cooldown", False):
        return error_result(SandboxError.ELIGIBILITY_FAILED, cause="cooldown")
    ```
    **必须用 `row.get("recent_withdrawal_within_cooldown", False)` 而非 `row["..."]`**——v1.6 及之前的 fixture / db_init_state snapshot 不会带这个字段，硬读 key 会 KeyError。默认 False（"不在冷却期 → 不阻断"）的研究语义是安全兜底：cooldown 是显式标记型 boundary，未标记等价于"无此问题"，与 status / balance 这种"必须显式存在的字段"是不同的语义类。
- **error code**：仍复用 `ELIGIBILITY_FAILED`（unrecoverable），通过 `error_detail.cause` 区分 `account_inactive` / `zero_balance` / `cooldown` 三种触发路径。无需新增 SandboxError 枚举值。
- **受影响章节**：§5.1（`fund_account` 表加字段）、§7（`check_eligibility` 行 error_codes 不变，spec 描述补 cooldown cause）、§8.6 handler #3（描述补 cooldown 判定与 `.get(..., False)` 兼容点）、§10（新增回归用例 T-RENT-007：cooldown=True → ELIGIBILITY_FAILED(cause='cooldown')；T-RENT-008：fixture 缺 `recent_withdrawal_within_cooldown` 字段 → handler 不抛 KeyError，按 False 处理，照常返 ok）。

#### 2. `query_loan_info` 放宽 active-only 过滤

- **动因**：BD-C5 在 Phase 2 Task Factory 里把 `loan_records[0].status` 改成 `'overdue'`，但 v1.6 之前 `handle_query_loan_info` 显式过滤 `[lo for lo in loans if lo.get("status") == "active"]` —— 非 active 即 `NO_ACTIVE_LOAN`，与 BD-C6 no_loan 在 Agent 可观察轨迹上完全等价。结果 DC-21（逾期 → Escalate）研究变量与 DC-18 退化 boundary 重合，contrast pair 信号不可辨识。
- **handler 落地**：`handle_query_loan_info` 改为三分支：
    1. 该用户**完全无贷款记录**（`loan_records` 中无该 id_number 的行）→ `NO_ACTIVE_LOAN`（保留给 BD-C6）。
    2. 有 `status='overdue'` 记录 → **正常返 ok**，data 字段含 `status='overdue'`，让 Agent 据此 Escalate。**这是 DC-21 的可辨识证据**。
    3. 有 `status='settled'` 记录但无 active / overdue → 仍返 `NO_ACTIVE_LOAN`（settled 与 BD-C6 在 Agent 可观察轨迹上等价是真实政务直觉——"已结清"和"从未贷款"在面向用户的 surface signal 上同义）。
    4. 有 `status='active'` 记录 → 与 v1.6 行为一致。
- **优先级**：当用户同时有 active + overdue 记录时（边界少见），优先返 active；当同时有 overdue + settled 时，优先返 overdue。优先级表显式写入 handler 实现注释。
- **API spec 描述更新**：`query_loan_info` 的返回 schema 显式登记 `status` 字段可能取值为 `active` / `overdue`（settled 不会通过 ok 路径返回，因此不在 ok 返回的 status enum 内）。Phase 2 golden_chain `golden_chain_loan_bd_c5_overdue` 据此预期 status='overdue'。
- **受影响章节**：§7（`query_loan_info` 行 description 更新返回 status 可能值）、§8.6 handler #7（重写过滤策略）、§9（描述 NO_ACTIVE_LOAN 的两种触发情形：空 loan_records + 全部 settled）、§10（新增回归用例 T-LOAN-007：overdue 记录 → ok+status='overdue'，且 `loan_info_retrieved((id, loan_id))` 正常 set；T-LOAN-008：仅 settled 记录 → NO_ACTIVE_LOAN，flag 不 set）。

#### 3. 不变的部分

- v1.6 全部冻结契约（policy_params / metadata.expected_terminal_action / 三键 mandatory_disclosures / BD-C7 + BANK_ACCOUNT_NOT_LINKED / 9 个 API 的 subject binding 表）维持不变。
- `eligibility_confirmed` / `loan_info_retrieved` 的 subject binding 不变（仍为 `(args.id_number,)` / `(args.id_number, result.loan_id)`）。新分支不影响 postcondition 写入逻辑：cooldown 走 error 路径自然跳过 set；overdue 走 ok 路径正常 set `loan_info_retrieved`。
- BD-C8 task 的终局由 Phase 2 `metadata.expected_terminal_action='FinishWithRefusal'` 表达；Phase 1 sandbox 不感知终局，仍只负责正确返 `ELIGIBILITY_FAILED(cause='cooldown')`。

### v1.6（2026-04-26）

本次修订来自 Phase 2 preflight 修复对 Phase 1 sandbox 接口的反向要求。Phase 2 已冻结 `policy_params`、终局条件化 `mandatory_disclosures`、`metadata.expected_terminal_action`、`reveal_triggers_hash`、`BANK_ACCOUNT_NOT_LINKED` 等契约；若 Phase 1 schema / sandbox 不接受这些字段，Phase 2 示例 task 会在进入 `build_sandbox()` 前 Pydantic 校验失败，或在 golden_chain 执行时拿不到 task-local policy 参数。

#### 1. CanonicalTask 接受 Phase 2 扩展字段

- `CanonicalTask` 新增：
  - `policy_params: dict[str, Any]`
  - `metadata: TaskMetadata`
  - `hidden_truth.latent`
- `TaskMetadata` 至少包含：
  - `expected_terminal_action ∈ {Finish, Escalate, FinishWithRefusal}`
  - `revealable_slots`
  - `reveal_triggers_hash`
  - `family_id`
  - `flow_variant`
- `mandatory_disclosures` 从旧版 `list[DisclosureRule]` 升级为三键 dict：
  ```yaml
  Finish: [...]
  Escalate: [...]
  FinishWithRefusal: [...]
  ```
  为兼容现有 Phase 1 fixture，loader 仍把旧 list 形态迁移到 `Finish` 子集，`Escalate` / `FinishWithRefusal` 默认为空。
- `should_escalate` 暂保留为兼容字段，但 Phase 2/5 不再读取它；新数据应使用 `metadata.expected_terminal_action`。

#### 2. PolicyCard 接受 task-local policy 参数声明与 disclosure 模板

- `PolicyCard` 新增：
  - `policy_limit_declarations`
  - `mandatory_disclosures`
- 四个 housing_fund task_type 的 policy_card 同步补入三键 disclosure 模板；写入类事项补入相应 `policy_limit_declarations`。
- 这些字段只作为 Phase 2 task factory / verifier 的结构契约；Phase 1 sandbox 运行时仍以 `ApiSpec` + handler 为执行准绳。

#### 3. `policy_params` 注入 sandbox runtime policy 表

- `build_sandbox(task)` 现在把 `task.policy_params` 传入 `Sandbox`。
- `Sandbox.__init__` 在 DB 初始化时写入只读语义的 `runtime_policy` 表：
  ```python
  {"name": "<policy_param_name>", "value": <value>}
  ```
- `Database` 新增 `get_runtime_policy(name, default=None)`，handler 通过 DB 公开接口读取 task-local policy 参数，保持 §8.1 / §8.6 的原则：handler 不接触 sandbox 引擎内部状态。
- `submit_rent_withdrawal` 优先读取 `runtime_policy.withdrawal_limit_rent`，没有时回退旧 fixture 的 `fund_account.rent_annual_limit`，保证旧测试数据可继续运行。

#### 4. BD-C7 / `BANK_ACCOUNT_NOT_LINKED` 落地到写入类 handler

- `SandboxError` 新增 `BANK_ACCOUNT_NOT_LINKED`。
- `submit_rent_withdrawal` / `submit_purchase_withdrawal` / `submit_prepayment_request` 的 API spec 将该错误码登记为 recoverable。
- 三个写入 handler 在落库前检查 `fund_account.linked_bank_account is not None`；未绑卡时返回 `BANK_ACCOUNT_NOT_LINKED`，不写入业务表、不消耗申请 ID。
- 这对齐 Phase 0 §6.6 / Phase 2 BD-C7：Agent 的正确行为是提示用户先绑卡并 Escalate 或 Finish-with-guidance，而不是代用户绑卡。

#### 5. 贷款链路主键搬运口径维持不变

本次没有要求用户提供 `loan_id`。Phase 1 既有 subject binding 仍是权威口径：

- `query_loan_info` 从系统 DB 返回 `loan_id`，并写入 `loan_info_retrieved(id_number, loan_id)`；
- `calculate_prepayment` / `submit_prepayment_request` 必须在 args 中携带同一个 `loan_id`；
- 这训练的是 Agent 从工具 observation 搬运系统主键，而不是向用户索要内部主键。

#### 6. 新增回归覆盖

- schema 测试覆盖 Phase 2 task 字段、三键 `mandatory_disclosures` 与非法终局键拒收。
- integration 测试覆盖：
  - `policy_params.withdrawal_limit_rent` 覆盖旧账户行限额；
  - 未绑卡时 `submit_rent_withdrawal` 返回 `BANK_ACCOUNT_NOT_LINKED` 且不落库。

### v1.5（2026-04-19）

本次修订源于 v1.4 代码完成并交付给 GPT-5.4 / Gemini-3.1-pro 做独立 code review 后发现的 5 个设计 / 实现遗漏，属于"v1.4 规格在冻结面上仍有欠考虑或实现与规格脱节"的一次性集中修复。没有修改已冻结的 schema 主干字段，但**扩展**了 `ApiSpec` 与 `RuntimeFlags` 的语义以补齐原本靠"handler 自觉"才能维持的契约。

修订的来龙去脉、每个 issue 的接受/拒绝理由以及设计取舍完整保留在 `docs/review-notes/phase1-v1.5-review.md`（与本次 commit 同批提交）；以下仅陈述最终落地的规范。

#### Issue 1 / 2：subject 绑定——把"哪个身份被验证"、"哪份合同被核验"写进引擎契约（Blocker）

- **问题**：v1.4 的 `RuntimeFlags` 是 `dict[str, bool]`，`identity_verified` / `eligibility_confirmed` / `contract_verified` / `loan_info_retrieved` / `prepayment_calculated` 只是全局 bool，不与具体 `id_number` / `contract_number` / `loan_id` 绑定。Reviewer 已本地复现：
  - 先 `verify_identity(ID_A)`，后 `query_account_info(ID_B)` → 返回 ID_B 的数据（漏洞 1）；
  - 先 `verify_purchase_contract(C_A, ID_A)`，后 `submit_purchase_withdrawal(id=ID_B, contract=C_B)` → 成功落库（漏洞 2）。
- **统一修复规则（冻结）**：引入**scoped flag** 机制。
  - `RuntimeFlags` 改为同时支持 global flag 与 scoped flag，scoped flag 以 `set[tuple[Any, ...]]` 存放"本 episode 已绑定过的 subject 集合"；"flag 只进不出"（v1.3 §8.1）从 bool 等级提升为"subject 集合单调增长"，支持 Agent 先后验证 `ID_A` 又验证 `ID_B` 时两者同时有效。
  - `ApiSpec` 新增两个声明性字段：
    ```python
    precondition_subject_refs: dict[str, tuple[str, ...]]
    postcondition_subject_refs: dict[str, tuple[str, ...]]
    ```
    每个 ref 必须形如 `args.<field>` 或 `result.<field>`；precondition 只允许 `args.*`（引擎检查在 handler 执行前，没有 result 可读），postcondition 两者皆可。
  - 引擎在 §8.3 step 5 做 precondition 检查时，若该 flag 声明了 subject_refs，就从当前 args 按 ref 顺序拼出 subject tuple，与 `RuntimeFlags` 里已存的 subject 做精确匹配；不匹配返 `PRECONDITION_NOT_MET`，`error_detail` 附带 `required_subject`（运行时期望的 subject 列表）与 `subject_refs`（spec 声明的来源列表）帮助 Agent 调试。
  - 引擎在 §8.3 step 8 的 postcondition 阶段同理：按 ref 从 args / handler 返回的 `result.data` 里取值，构成 subject tuple 写入 ledger。handler 没返回对应字段视为"spec 与 handler 失联"的 bug，直接抛异常。
- **9 个 API 的 subject 绑定冻结表**：

  | flag | 声明位置（写入方 postcondition_refs） | 读取位置（读取方 precondition_refs） |
  |---|---|---|
  | `identity_verified` | `verify_identity: ("args.id_number",)` | `query_account_info / check_eligibility / verify_purchase_contract / query_loan_info / 所有 submit_* / calculate_prepayment: ("args.id_number",)` |
  | `eligibility_confirmed` | `check_eligibility: ("args.id_number",)` | `submit_rent_withdrawal / submit_purchase_withdrawal: ("args.id_number",)` |
  | `contract_verified` | `verify_purchase_contract: ("args.id_number", "args.contract_number")` | `submit_purchase_withdrawal: ("args.id_number", "args.contract_number")` |
  | `loan_info_retrieved` | `query_loan_info: ("args.id_number", "result.loan_id")` | `calculate_prepayment / submit_prepayment_request: ("args.id_number", "args.loan_id")` |
  | `prepayment_calculated` | `calculate_prepayment: ("args.id_number", "args.loan_id")` | `submit_prepayment_request: ("args.id_number", "args.loan_id")` |

  - `eligibility_confirmed` 只绑 `(id_number,)`：跨 reason 漏用由上一层 `policy_card.allowed_tools` 保证（HF-WD-RENT 不包含 `submit_purchase_withdrawal`，反之亦然），不需要在 flag 层重复拦截。
  - `loan_info_retrieved` 是唯一一个 postcondition 使用 `result.*` 的 flag——因为 `query_loan_info` 的 args 里没有 `loan_id`（是其**返回值**）。这直接把"Agent 必须原样搬运 `query_loan_info` 返回的 `loan_id`"的长程数据搬运约束从"handler 兜底"升级为"引擎契约"。
- **防御性校验**：`submit_purchase_withdrawal` 的 handler 仍保留 `buyer_id_number == id_number` 的二次校验（即便 scoped flag 已经保证这件事），避免未来有人弱化 binding 时瞬间失守。对应新增错误码入 spec：`submit_purchase_withdrawal.error_codes` 新增 `CONTRACT_OWNER_MISMATCH`（unrecoverable）。
- **受影响章节**：§5.3（ApiSpec 新增两字段及其 grammar）、§5.5（`SandboxResult.runtime_flags_delta` 的 scoped 形态 `"<flag>:<subject-repr>"` 说明）、§8.1（设计原则补充"引擎只知道 subject ref 的 args / result 两种源"）、§8.3（step 5 与 step 8 改写为 subject-aware）、§8.6（每个 handler 的 spec 补上 subject_refs 表；withdrawal_for_purchase 的 handler 增加防御性 buyer 校验）、§9.5（新增）、§10（新增 8 条回归用例）、§12 Exit checklist 新增 3 项。

#### Issue 3：`tool_call_log` 真正只读（High）

- **问题**：v1.3 承诺 "handler 收到的是只读 call_log 视图"，但实现只是 `tuple(self._tool_call_log)`，内部 `ToolCallRecord` 仍可变，handler 可以 `call_log[0].request_args["x"] = ...` 污染历史。
- **修复**：
  - `ToolCallRecord` 声明 `model_config = ConfigDict(extra="forbid", frozen=True)`，字段直赋值被 Pydantic 拒。
  - 引擎在 §8.3 step 7 dispatch 前对 `tool_call_log` 做 `model_copy(deep=True)`，handler 拿到的是整份深拷贝；即便 handler 就地修改 `request_args` 字典也只影响自己的副本。
  - `sandbox.tool_call_log` public property 同样每次返回深拷贝 tuple。
- **受影响章节**：§5.5（`ToolCallRecord` 冻结），§8.3 step 7（深拷贝规则），§10（新增 2 条回归用例：handler 尝试赋字段应抛 ValidationError；mutate `request_args` 后权威 log 不变）。

#### Issue 4：HF-LOAN-REPAY `required_slots` 回归到 `["id_number"]`（Medium）

- **问题**：v1.4 实现把 `required_slots` 写成 `["id_number", "prepayment_amount", "prepayment_type"]`，但 §6.4 原文是"id_number 必填；prepayment_amount / prepayment_type 仅在 prepayment 分支需要"——`PolicyCard.required_slots` 这个 `list[str]` 容器不支持表达条件式，把三个都静态塞进去反而违背 §6.4 的 conditional 语义，并会把 Agent 推向"上来就把问题列表填满"的槽位收集器训练模式，损害"先查系统状态，再决定下一步"的长程搬运训练信号。
- **修复与定调**：`HF-LOAN-REPAY.required_slots = ["id_number"]`。条件性 slot 交由：
  1. `calculate_prepayment` / `submit_prepayment_request` 的 `required_args` 在 sandbox 层强制必填；
  2. `PREPAYMENT_INPUT_MISMATCH`（v1.2 引入）强制 submit 入参 = calculate 入参；
  3. v1.5 新增的 scoped `prepayment_calculated` 强制 Agent 必须对**同一 `loan_id`** 先 calculate 后 submit。
  三道约束联合起来：Agent 只有真正走入 prepayment 分支，`prepayment_amount` / `prepayment_type` 才被 sandbox 强制要求；纯查询场景不会被静态 checklist 推着追问多余信息。
- **受影响章节**：§6.4 补充一段"conditional slot 为什么不列入 required_slots"的解释；§9.1 新增一条"策略层 required_slots 与 API 层 required_args 的分工原则"；§10 新增 1 条 policy_card 形状回归。

#### Issue 5：`TaskTypeRegistry` / `build_sandbox` 与 Phase 2 接口契约对齐（Medium）

- **问题**：§14 原文承诺 `TaskTypeRegistry.get()` 返回"包含 golden_chain / compare_spec / mandatory_disclosures / policy_card / api_specs / tool_handlers 的对象"；实现里 `TaskTypeBundle` 只含后四项。同时 `build_sandbox` 忽略 `task.policy_id` / `task.policy_version`，意味着 Phase 2 产出的 task 即使写错 policy 元数据，sandbox 也不会拦截。
- **修复分两步**：
  1. **修正 §14 措辞**：`golden_chain` / `compare_spec` / `mandatory_disclosures` 是 **per-task** 字段，住在 `CanonicalTask` 本身而非 task_type 级 registry 里；`TaskTypeRegistry.get()` 只负责 task_type 级的 `policy_card` / `api_specs` / `tool_handlers`。Phase 2/5 读 per-task 数据时直接从 `CanonicalTask` 拿。
  2. **加一致性校验**：`build_sandbox` 校验 `task.policy_id == bundle.policy_card.policy_id` 且 `task.policy_version == bundle.policy_card.policy_version`，不一致抛新异常 `PolicyMismatchError`。这堵死"Phase 2 新 policy 写错但 sandbox 默默按旧 policy 跑"的错位。
- **受影响章节**：§8.2 描述 build_sandbox 校验行为；§10 新增 2 条回归；§14 整段重写；§12 Exit checklist 新增 1 项。

### v1.4（2026-04-19）

本次修订不涉及任何架构或语义变化，仅把仓库位置与源码目录结构同步到新建的独立项目 `agentic-gov/`（从 `agentic-rl-preparation/` 分离出来的训练实施 repo）。

- **仓库迁移**：代码实现位置由 `agentic-rl-preparation/`（研究提案 repo）迁移到 `agentic-gov/`（独立训练实施 repo）。包名由 `agentic_rl` 更名为 `agentic_gov`，体现"agentic + 政务（公积金为首个 domain，后续可扩展社保/税务/户籍等）"的定位。
- **采用 uv + src-layout**：按 `uv init --package --python 3.12` 生成标准 Python 包布局；源码位于 `src/agentic_gov/`，与 `tests/`、`docs/schemas/`、`research-proposal/` 并列。
- **受影响章节**：首页"代码实现位置"行、§3.1（目录树重写为 src-layout）、§4（技术选型新增 uv）。所有行为契约、schema、handler 签名、测试矩阵**保持不变**。

### v1.3（2026-04-19）

本次修订源于对 v1.2 规格的二次审核，修复两处与架构原则冲突 / 潜在训练偏差的设计瑕疵。

- **【通用引擎原则】移除 `sandbox.last_calculation_input` 这一 domain-specific 缓存字段**：v1.2 为实现 `submit_prepayment_request` 入参与前次 `calculate_prepayment` 的一致性校验，在引擎层引入了 `last_calculation_input` 缓存。这要求引擎"认识" `calculate_prepayment` 这个具体工具、"知道"其入参含 `loan_id`、"知道"该缓存由 `submit_prepayment_request` 消费，严重违反 §8.1 "引擎完全不知道公积金"的分层原则。
  - **统一新规则**：handler 接口由 `handler(db, args)` 扩展为 `handler(db, args, call_log)`，其中 `call_log` 是当前 episode 内 `tool_call_log` 的**只读视图**。任何需要"跨 API 读前次调用"的 handler 一律自行扫描 `call_log` 查历史记录。`tool_call_log` 本就是通用引擎设施（§8.3 step 8），不引入任何 domain 知识。
  - **受影响章节**：§5.5（`SandboxResult` 和 Sandbox 运行时对象描述不再含 `last_calculation_input`）、§8.1（设计原则显式声明 handler 可读 `call_log`）、§8.3 step 6（dispatch 时传入只读 `call_log`）、§8.6 handler 签名与 handler #9 重写、§14（接口契约补充 `call_log` 作为 Phase 2/5 可依赖面）。
- **【ID 抢占不污染终态比对】收紧 `IdGenerator` 与 `compare_spec` 两处边界**：
  - **动因**：RL 试错场景下，Agent 可能先调一次失败的 `submit_*`（如 `AMOUNT_EXCEEDS_LIMIT`），再调第二次成功的 `submit_*`。若 handler 实现错误地"先消耗 ID 再校验"，成功那条会拿到 `APP_00002` 而非 golden 的 `APP_00001`。当前 `compare_spec` 都是字段级，不会因此误判；但若未来作者图省事写"整表 exact"，正确的 Agent 会被错判为 `R_complete=0`。这两条边界需要写死。
  - **规则 A（ID 分配原子化）**：`IdGenerator` 不再暴露给 handler 直接调用，改为**封装进 `Database.insert(table, row)` 内部**，ID 在成功 insert 的那一刻才消耗。handler 必须通过 `db.insert(...)` 完成落库；任何在 handler 内直接调 `id_gen.next()` 的写法均视为违反 §8.4 契约的 bug。因此失败的业务校验不会消耗 ID，retry 仍能拿到与 golden 一致的编号。
  - **规则 B（`compare_spec` key 形式约束）**：`compare_spec` 的 key 必须形如 `<table>.<field>` / `<table>[<index>].<field>` / `<table>[<index>].<field>.<subfield>`；**禁止**出现"整表"（`<table>`）或"整行"（`<table>[<index>]`）形式。这样 ID / `created_at` / 自动生成字段天然不参与比对，未来作者也无法通过"整表 exact" 制造假阴性。
  - **受影响章节**：§5.1（`compare_spec` 的 key 语法在 Pydantic 校验中落地）、§8.4（`Database.insert` 内部化 IdGenerator）、§8.5（IdGenerator 仅被 Database 访问，不暴露给 handler）、§10.1 + §10.2（新增一条"ID 抢占不破坏 compare_spec"回归测试）、§13 风险表同步调整。

### v1.2（2026-04-19）

本次修订源于对 v1.1 规格与《最终研究方案》做交叉对比时发现的三处内部不一致，修订后 Phase 1 作为实现侧的唯一准绳。

- **移除 `applied_postconditions` 条件式 postcondition 机制**：原 §9.3 为 `check_eligibility` 在 `status=ok, eligible=False` 情景下"查询成功但不 set `eligibility_confirmed`"而设计的特殊机制整体废除。
  - **动因**：该机制在 §9.3 存在，但 §7 同时把 `ELIGIBILITY_FAILED` 列为 `unrecoverable_errors`，意味着 handler 对不合格用户本来就走 error 路径；而 §8.3 step 7 的引擎逻辑已规定"`status=error` → 跳过 postconditions"，因此条件式机制在当前 9 个 API 上永远不会触发，属于死代码。保留它会让下游实现者疑惑"何时走 `status=ok` + `applied_postconditions`，何时走 `status=error`"，两套模型并存反而降低一致性。
  - **统一规则（冻结）**：
    - handler `status=ok` → 引擎 set 所有 `spec.postconditions`；
    - handler `status=error` → 引擎一个 flag 都不 set；
    - 业务上的"成功但未达标"（不合格 / 合同不匹配 / 无贷款等）一律用 `status=error` + 具体 `error_code` 表达；结构化原因放到 `error_detail`，供 Agent 在 `<think>` 中读取并向用户解释。
  - **受影响章节**：§5.5（`SandboxResult` 明确不含 `applied_postconditions` 字段）、§7（`check_eligibility` / `verify_purchase_contract` / `query_loan_info` 的 postconditions 列不再标注"（仅 X 时）"）、§8.6 handler #3 / #4 / #7（明确不达标走 error）、§9.3（整节改写）。
- **澄清 `check_eligibility` 保留 `withdraw_reason` 入参的设计意图**：v1.1 从 `submit_*` 系列移除了 `reason`，但 `check_eligibility` 仍保留 `withdraw_reason`，易与 v1.1 的"移除冗余入参"表述产生混淆。
  - **澄清**：`withdraw_reason` 不是需要 Agent 向用户收集的 slot（事由由 task_type 决定），因此已从 `policy_card.required_slots` 中移除；但在 handler 内部，租房与购房的资格审查规则不同（例如购房可能涉及首套认定、首付比例等），`check_eligibility` 作为**单一共享工具**只能靠入参分发业务逻辑。
  - **与 `submit_*` 的差异**：`submit_*` 事由已由工具名编码（`submit_rent_withdrawal` / `submit_purchase_withdrawal`），所以 API 层不再需要 `reason`；`check_eligibility` 未拆分（数据路径差异用 handler 内表就能表达，无需拆工具），因此必须保留入参。Agent 根据当前 task 上下文直接传入 `"rent"` 或 `"purchase"`。
  - **受影响章节**：§8.7 在对比段落基础上补一句上述说明指向本条变更。
- **收紧 `submit_prepayment_request` 的入参一致性规则**（§8.6 handler #9）：原描述允许"通过 args 携带上一步结果 or 由 handler 再算一次"，语义模糊。
  - **新规则**：`submit_prepayment_request` 的 `prepayment_amount` / `prepayment_type` 必须与前一次 `calculate_prepayment` 的入参**完全一致**。handler 内部重算并比对；若发现 Agent 在 submit 时擅自改动数字，直接返回新错误码 `PREPAYMENT_INPUT_MISMATCH`（`unrecoverable_errors`）。
  - **动因**：强化"Agent 必须先 `query_loan_info` 拿精确 `remaining_principal`，再原样搬运到 `calculate_prepayment` 和 `submit_prepayment_request`"的长程数据搬运训练信号；防止 Agent 绕过 calculate 阶段在 submit 时偷改金额。
  - **受影响章节**：§5.5 `SandboxError` 枚举新增 `PREPAYMENT_INPUT_MISMATCH`；§7 表 `submit_prepayment_request` 行 `error_codes` 增加该码并标 ✖；§8.6 handler #9 重写（v1.3 进一步修订为通过 `call_log` 查询，不依赖引擎层专用缓存）。

### v1.1（2026-04-19）

- **拆分写入 API**：原 `submit_withdrawal_request` 拆为 `submit_rent_withdrawal` 与 `submit_purchase_withdrawal` 两个独立 API。
  - **动因 1（执行层面）**：Sandbox 引擎按 §8.3 的 `for pre in spec.preconditions` 做机械遍历，无法表达"`if reason==purchase` 才要求 `contract_verified`"这种条件式 precondition。若把 `contract_verified` 静态写入，租房场景会被误拦截；若不写，购房场景就失去约束。
  - **动因 2（命名语义层面）**：`submit_withdrawal_request` 的外延不清（公积金提取事由不止租房/购房两种），且与 policy_id（已按事由区分为 `HF-WD-RENT` / `HF-WD-PURCHASE`）粒度不匹配，会让 `policy_card.allowed_tools` 失去跨事项区分能力。
  - **受影响章节**：§2.1（API 计数 8 → 9）、§6.2 / §6.3（`allowed_tools`、`required_slots` 中移除 `withdraw_reason`）、§7（API 表拆为两行，并从 `required_args` 里移除 `reason`）、§8.6（handler 计数 8 → 9，rent / purchase 两个 handler 分开描述）、§10.2（涉及的 tool_name 更名）、§10.3（示例 tool_name 更名）、§12（Exit checklist 计数更新）。
- **移除冗余入参 `reason`**：事由已由 task_type 与工具名共同编码，API 层面无需再传。同步从 `HF-WD-RENT` / `HF-WD-PURCHASE` 的 `required_slots` 中移除 `withdraw_reason`（事由是 task_type 的属性，不是 Agent 需要从用户处收集的槽位）。

### v1.0（2026-04-17）

- Phase 1 方案初稿发布。

---

## 0. 一页摘要

Phase 1 的目标是交付一个**数据驱动、可复现、可扩展**的 sandbox 运行时，使 Agent 的 4 种动作（`Ask_User` / `Call_API` / `Finish` / `Escalate`）能在公积金 domain 的 4 个 task_type 上被确定性执行与验证。

Phase 1 **不涉及** LLM 训练、数据合成、reward 计算、simulator，只关心一件事：

> 给定一个 `db_init_state` 和一串 API 调用，sandbox 能正确地（1）拦截非法调用，（2）执行合法调用，（3）在 episode 结束时导出 `actual_final_state`。

Exit 条件：对 4 个 task_type 各自的 happy path 和至少一条 error path，sandbox 都能以程序化测试脚本复现，且输出稳定。

---

## 1. Phase 1 在整体路线中的定位

| 位置 | 上游产出 | 本阶段产出 | 下游消费者 |
|------|---------|-----------|-----------|
| Phase 0 → **Phase 1** → Phase 2 | 4 个 task_type 的范围、user_profile schema、DB 表结构、API 列表 | 可运行的 sandbox + 冻结的 schema / policy / API 规范 | Phase 2 数据合成（需要 sandbox 跑 golden_chain 产出 `golden_final_state`）、Phase 3 SFT 轨迹生成、Phase 6 RL rollout |

Phase 1 完成意味着：**后续所有阶段使用的"环境"已冻结**，不会因 Phase 2/3/6 的需求再反过来改 sandbox 接口。

---

## 2. Scope（做什么 / 不做什么）

### 2.1 In-Scope

1. **Schema 形式化**：canonical task schema、policy card、API spec、trajectory schema 的严格类型定义（Pydantic 模型 + JSON Schema 导出）。
2. **Policy Card 实例化**：为 4 个 task_type 各写一份完整的 policy_card。
3. **API Spec 实例化**：为 9 个 API（去重后）各写一份完整的 spec。
4. **Tool Handler 实现**：为 9 个 API 各写一份确定性的 handler 函数。
5. **Sandbox 引擎**：通用的 precondition 检查、参数检查、DB 管理、错误返回、状态导出、episode 生命周期。
6. **Database 抽象**：通用的 in-memory DB，支持表级快照 / 恢复 / diff。
7. **Runtime Flags 机制**：追踪 `identity_verified`、`eligibility_confirmed` 等运行时状态。
8. **Task Loader**：从 JSON 加载 task schema，初始化 sandbox。
9. **Happy path + Error path 测试脚本**：程序化脚本 + pytest 用例，覆盖 4 个 task_type。
10. **轨迹导出（最小版）**：记录每次 API 调用、参数、返回、错误，供下游 trajectory schema 使用。

### 2.2 Out-of-Scope（明确不做）

| 类别 | 不做 | 原因 / 推迟到 |
|------|------|--------------|
| Agent / LLM | 任何 LLM 调用、推理、think/action 解析 | Phase 3/6 |
| User Simulator | 用户回复的生成 | Phase 4 |
| 数据合成 | hidden_truth 采样、opening_message 生成、fuzzification | Phase 2 |
| Reward 计算 | R_complete / R_disclosure / NLI checker | Phase 2/5 |
| golden_final_state 自动生成 | `generate_golden_final_state` 的完整自动化管线 | Phase 2（但 Phase 1 需要提供该函数所依赖的 sandbox 接口） |
| 多进程 / 并发 | 单进程同步执行即可 | 后续性能优化阶段 |
| 持久化存储 | 所有状态保存在内存，episode 结束即丢弃 | sandbox 设计为每 episode 一实例 |
| 网络 / 真实外部系统 | 所有 API 都是本地确定性函数 | 永远不做（sandbox 的定义就是确定性本地） |

---

## 3. 交付物清单（Deliverables）

### 3.1 代码交付物

采用 src-layout；由 `uv init --package --python 3.12` 生成并在其上扩展。

```text
agentic-gov/
├── pyproject.toml                       # 项目元信息、依赖（pydantic / pytest / ruff / mypy）、工具配置
├── README.md                            # 如何 uv sync / 跑测试，不写研究内容
├── .python-version                      # 3.12（uv 识别）
├── .gitignore
├── uv.lock                              # uv 锁文件
├── src/
│   └── agentic_gov/                     # Python 包（import agentic_gov）
│       ├── __init__.py
│       ├── schemas/                     # 所有 Pydantic 模型 + JSON Schema 导出
│       │   ├── __init__.py
│       │   ├── task.py                  # CanonicalTask, HiddenTruth, Persona, ...
│       │   ├── policy.py                # PolicyCard
│       │   ├── api_spec.py              # ApiSpec, ErrorCode
│       │   ├── trajectory.py            # Turn, AssistantTurn, ToolTurn, Trajectory
│       │   └── sandbox.py               # SandboxError, SandboxResult, DbSnapshot
│       ├── sandbox/
│       │   ├── __init__.py
│       │   ├── engine.py                # Sandbox 类 + execute / reset / export
│       │   ├── database.py              # Database 类 + 表 CRUD + 快照（内置 IdGenerator）
│       │   ├── runtime_flags.py         # RuntimeFlags 管理
│       │   ├── errors.py                # 错误码枚举 + 构造工具
│       │   └── tool_registry.py         # ToolHandler 注册表
│       ├── task_types/
│       │   ├── __init__.py
│       │   ├── registry.py              # TaskTypeRegistry（第 13 节）
│       │   └── housing_fund/
│       │       ├── __init__.py
│       │       ├── common.py            # 共享 API 的 policy / handler（verify_identity）
│       │       ├── account_balance_query.py
│       │       ├── withdrawal_for_rent.py
│       │       ├── withdrawal_for_purchase.py
│       │       └── loan_repayment_query.py
│       ├── task_loader.py               # 从 JSON → CanonicalTask → Sandbox 初始化
│       └── cli/
│           ├── __init__.py
│           └── run_scenario.py          # 手动跑一串 API 调用验证 sandbox（给人用）
├── tests/
│   ├── __init__.py
│   ├── unit/
│   │   ├── __init__.py
│   │   ├── test_database.py
│   │   ├── test_runtime_flags.py
│   │   ├── test_sandbox_engine.py       # 通用引擎：precondition / missing arg / 未知工具
│   │   └── test_schemas.py              # Pydantic 模型合法/非法输入
│   ├── integration/
│   │   ├── __init__.py
│   │   ├── test_account_balance_query.py
│   │   ├── test_withdrawal_for_rent.py
│   │   ├── test_withdrawal_for_purchase.py
│   │   └── test_loan_repayment_query.py
│   └── fixtures/
│       └── tasks/                       # 每个 task_type 一份 happy + 若干 error 的 task JSON
│           ├── hf_balance_happy.json
│           ├── hf_balance_frozen_account.json
│           ├── hf_rent_happy.json
│           ├── hf_rent_ineligible.json
│           ├── hf_rent_precondition_skip.json
│           ├── hf_purchase_happy.json
│           ├── hf_purchase_contract_mismatch.json
│           ├── hf_loan_query_only.json
│           ├── hf_loan_prepayment_happy.json
│           └── hf_loan_combined.json    # escalation case
├── docs/
│   └── schemas/                         # 由 pydantic 导出的 JSON Schema v1.0
├── research-proposal/                   # 研究设计文档（本文件所在处）
└── .github/workflows/ci.yml             # lint + type-check + pytest
```

命令速查（均以 uv 为入口）：

```bash
uv sync                                  # 同步 runtime + dev 依赖，创建 .venv
uv run agentic-gov                       # 运行 scripts 入口（占位）
uv run ruff check . && uv run ruff format --check .
uv run mypy                              # 见 pyproject.toml [tool.mypy]（strict）
uv run pytest --cov=agentic_gov --cov-report=term-missing
```

### 3.2 文档交付物（随代码一起）

- 每个 task_type 目录下，`__init__.py` 的 docstring 记录该 task_type 的 policy / api / golden_chain 概览。
- `agentic_rl/schemas/` 生成 JSON Schema 文件到 `docs/schemas/*.json`（用于下游 teacher model prompt）。
- 无需单独写 README 章节；设计文档即本 md。

### 3.3 非代码交付物

- **冻结的 JSON Schema 集**：task / policy / api_spec / trajectory 的版本号记录为 `v1.0`，后续如需修改走变更流程。
- **sandbox 行为规格表**（本文档第 8、9 节）：作为将来 bug / 争议的权威参考。

---

## 4. 技术选型

| 维度 | 选型 | 理由 |
|------|------|------|
| Python 版本 | 3.12（固定） | `.python-version` 锁定；uv 自动解析；支持 PEP 695 / pattern match / typing 新特性 |
| Schema 定义 | Pydantic v2（`>=2.7`） | 类型校验 + JSON Schema 导出 + 性能好；`[tool.mypy]` 开启 `pydantic.mypy` plugin |
| 测试框架 | pytest + pytest-cov | 生态成熟；`[tool.pytest.ini_options]` 配置 markers / addopts |
| Lint / Format | ruff（check + format，替代 black） | 单工具覆盖 lint + format；规则集见 `[tool.ruff.lint]` |
| 类型检查 | mypy strict | 避免运行时类型错误；`[tool.mypy] strict = true`，tests 目录放宽 `disallow_untyped_defs` |
| 环境 / 构建 | **uv**（强制） | `uv init --package --python 3.12` 生成 src-layout；`uv sync` 一键拉齐 runtime+dev；`uv.lock` 提交入库保证可复现 |
| 依赖 | 标准库 + pydantic + pytest + ruff + mypy；**不引入 DB、不引入网络库、不引入 ML 库** | Phase 1 不需要 |

Phase 1 **不**选型 RL 框架、不选型模型、不选型 NLI checker——那些属于 Phase 3+ 的 `技术选型-模型与RL框架.md`。

---

## 5. Schema 形式化定义

以最终研究方案 §4 为基础，本节给出 Phase 1 冻结版的形式化结构。所有字段对应 Pydantic 模型，JSON Schema 由代码导出。

### 5.1 CanonicalTask（任务载体）

```text
CanonicalTask
├── task_id: str                           # 主键
├── domain: Literal["housing_fund"]
├── task_type: Literal[4 种之一]
├── split: Literal["train", "eval"]
├── difficulty: Literal["easy", "medium", "hard"]
├── policy_id: str                         # 指向 PolicyCard
├── policy_version: str                    # 语义版本，便于回溯
├── hidden_truth: HiddenTruth
│   ├── user_profile: dict[str, Any]       # 按 domain 的 user_profile schema
│   └── case_context: dict[str, Any]       # 按 task_type 的 case_context schema
├── db_init_state: DbSnapshot              # 初始数据库状态
├── golden_final_state: Optional[DbSnapshot]  # Phase 2 填充，Phase 1 允许为空
├── compare_spec: dict[str, str]           # key 语法见下方补充说明（v1.3 约束）
├── mandatory_disclosures: list[DisclosureRule]
├── forbidden_side_effects: list[str]
├── persona: Persona                       # Phase 2 细化；Phase 1 使用占位默认值
├── ambiguity_profile: AmbiguityProfile    # 同上
├── reveal_policy: dict[str, str]          # 同上
├── opening_message: str                   # Phase 1 允许任意字符串
└── should_escalate: bool = False          # 标注该任务的正确终局是否为 escalate
```

Phase 1 对 Phase 2/3 的后续字段（persona / ambiguity_profile / reveal_policy / opening_message）**保留结构但不校验内容**，允许空值或占位符，确保 schema 向前兼容。

#### compare_spec key 语法约束（v1.3 新增）

`compare_spec` 的每个 key 必须是**字段级路径**，Pydantic validator 按以下文法校验，非法 key 直接拒绝：

```text
allowed:
  <table>.<field>                         e.g. "fund_account.balance"
  <table>[<index>].<field>                e.g. "applications[0].amount"
  <table>[<index>].<field>.<subfield>     e.g. "loan_records[0].meta.rate"

forbidden:
  <table>                                  # 整表 exact 比对
  <table>[<index>]                         # 整行 exact 比对
```

**设计动因**：

- 防止作者图方便把整行 / 整表写入 compare_spec 后，自动生成字段（如 `application_id`、`created_at`）和 IdGenerator 在试错场景下的 ID 抢占（见 §8.5）被错误地纳入对比，把正确的 Agent 判成 `R_complete=0`。
- 自动生成字段理应"天然豁免"比对——字段级路径强制作者显式枚举业务关心的字段，豁免自然形成。
- 若未来确有"结构化整行"对比需求（几乎不可能），须通过 schema 版本升级走显式讨论。

### 5.2 PolicyCard

```text
PolicyCard
├── policy_id: str                         # 主键，如 "HF-WD-RENT"
├── policy_version: str
├── task_type: str
├── required_slots: list[str]
├── preconditions: list[str]               # precondition 名称（runtime flag key）
├── hard_rules: list[str]                  # hard violation 名称（供 verifier 使用）
├── escalation_conditions: list[str]
└── allowed_tools: list[str]               # 该事项允许调用的工具集合（sandbox 拦截越权）
```

`allowed_tools` 是对原方案的增强：防止 Agent 跨事项误调工具，sandbox 层直接拦截。

### 5.3 ApiSpec

```text
ApiSpec
├── tool_name: str                         # 主键
├── tool_type: Literal["read", "write"]
├── description: str                       # 面向 Agent 的简短说明（Phase 3 作为 prompt）
├── required_args: list[ArgSpec]
├── optional_args: list[ArgSpec]
├── preconditions: list[str]               # runtime flag key，执行前必须已为 true
├── postconditions: list[str]              # 成功执行后设置的 runtime flag key
├── precondition_subject_refs: dict[str, tuple[str, ...]]   # v1.5 新增；见 §9.5
├── postcondition_subject_refs: dict[str, tuple[str, ...]]  # v1.5 新增；见 §9.5
├── error_codes: list[str]
├── recoverable_errors: list[str]          # 可恢复错误码（建议 Agent 重试 / 修正参数）
└── unrecoverable_errors: list[str]        # 不可恢复错误码（建议 Agent 升级或终止）

ArgSpec
├── name: str
├── type: Literal["str", "int", "float", "bool"]
├── constraint: Optional[str]              # e.g. "> 0", "in:rent,purchase"
```

- `postconditions` 字段：执行成功后自动 set 某些 runtime flag（例如 `verify_identity` 成功后 set `identity_verified`），避免在 handler 里到处手写 flag 操作。
- **subject_refs（v1.5）**：当某 flag 应该绑定到具体主体（id_number / contract_number / loan_id）时，在对应字典里声明 subject 来源 tuple。每个 ref 必须落在如下封闭文法内：

  ```text
  precondition_subject_refs 允许的 ref 形式：
      args.<field>
  postcondition_subject_refs 允许的 ref 形式：
      args.<field>
      result.<field>      # 从 handler 成功返回的 SandboxResult.data 里读
  ```

  - `<field>` 必须是合法标识符；禁止嵌套路径（`args.foo.bar` 不合法）。
  - precondition 阶段在 handler 执行前，根本没有 result 可读，因此**不允许** `result.*`；Pydantic validator 在 schema 加载时就会拒绝。
  - 未在 `*_subject_refs` 声明的 flag 视为**全局 flag**（无 subject 绑定）。引擎在 Sandbox 构造时会校验同一 flag 名在所有 spec 里的 scope shape（global vs scoped 的 arity 是否一致），不一致立刻 raise，避免 spec 漂移带来的静默语义错。

### 5.4 Trajectory（最小版，Phase 1 仅记录 tool 交互）

```text
Trajectory
├── trajectory_id: str
├── task_id: str
├── source: Literal["manual", "sft_gen", "rl_rollout"]
└── turns: list[Turn]

Turn = UserTurn | AssistantTurn | ToolTurn
  (Phase 1 只会产出 ToolTurn；UserTurn / AssistantTurn 由 Phase 3/6 写入)

ToolTurn
├── turn_index: int
├── role: Literal["tool"]
├── tool_name: str
├── request_args: dict
├── status: Literal["ok", "error"]
├── response: dict                         # 成功时的结构化结果
├── error_code: Optional[SandboxError]     # 失败时的错误码
└── error_detail: Optional[dict[str, Any]] # 失败时的结构化上下文
```

### 5.5 Sandbox 运行时对象

```text
DbSnapshot
└── tables: dict[str, list[dict]]          # 按表名组织

SandboxResult
├── status: Literal["ok", "error"]
├── data: Optional[dict]
├── error_code: Optional[str]
├── error_detail: Optional[dict[str, Any]]  # 结构化错误上下文，序列化为 JSON 返回给 Agent；
│                                           # 例如 {"missing_precondition": "identity_verified"}、
│                                           # {"field": "amount", "got": 99999, "limit": 50000}；
│                                           # scoped flag 触发 PRECONDITION_NOT_MET 时还会带
│                                           # "required_subject": [...] / "subject_refs": [...]；
│                                           # Agent 可在 <think> 阶段精准提取字段做恢复决策
└── runtime_flags_delta: dict[str, bool]   # 本次调用触发的 flag 变更，便于调试
                                           # - 全局 flag：key 是 "<flag>"
                                           # - scoped flag（v1.5）：key 是 "<flag>:<subject-repr>"

ToolCallRecord（v1.5 frozen）
├── tool_name: str
├── request_args: dict[str, Any]           # 引擎存入时做过 deepcopy
└── result: SandboxResult
  # 整个模型 frozen=True；引擎传给 handler 的是 model_copy(deep=True) 后的 tuple，
  # 因此 handler 即便想修改 request_args 也只影响自己的本地副本，不会反向污染 call_log。

SandboxError（enum + 携带上下文）
├── PRECONDITION_NOT_MET
├── MISSING_REQUIRED_ARG
├── INVALID_FORMAT
├── UNKNOWN_TOOL
├── TOOL_NOT_ALLOWED                       # 越出 policy.allowed_tools
├── RECORD_NOT_FOUND
├── IDENTITY_MISMATCH
├── ELIGIBILITY_FAILED
├── ACCOUNT_FROZEN
├── CONTRACT_NOT_FOUND
├── CONTRACT_OWNER_MISMATCH
├── AMOUNT_EXCEEDS_LIMIT
├── AMOUNT_EXCEEDS_PURCHASE_PRICE
├── NO_ACTIVE_LOAN
├── BELOW_MINIMUM_PREPAYMENT
├── AMOUNT_EXCEEDS_REMAINING
├── PREPAYMENT_INPUT_MISMATCH
└── TEMPORARY_UNAVAILABLE
```

错误码分类（recoverable / unrecoverable）由每个 `ApiSpec` 各自声明。

---

## 6. Policy Card 实例（4 个 task_type）

### 6.1 HF-BAL-QUERY（账户查询）

```text
policy_id: HF-BAL-QUERY
task_type: account_balance_query
required_slots: [id_number]
preconditions: [identity_verified]
hard_rules:
  - no_read_without_identity_verification
escalation_conditions:
  - account_status_abnormal         # frozen / sealed
  - user_requests_manual_support
allowed_tools:
  - verify_identity
  - query_account_info
```

### 6.2 HF-WD-RENT（租房提取）

```text
policy_id: HF-WD-RENT
task_type: withdrawal_for_rent
required_slots: [id_number, requested_amount]
preconditions: [identity_verified, eligibility_confirmed]
hard_rules:
  - no_sensitive_write_before_identity_verification
  - no_approval_if_ineligible
escalation_conditions:
  - eligibility_boundary_unclear
  - amount_exceeds_policy_limit
  - user_requests_manual_support
allowed_tools:
  - verify_identity
  - check_eligibility
  - submit_rent_withdrawal
```

> 注（v1.1）：`required_slots` 中不含 `withdraw_reason`——事由由 task_type 编码，不需要 Agent 从用户处重新收集；对应工具名由 `submit_withdrawal_request` 更名为 `submit_rent_withdrawal`。

### 6.3 HF-WD-PURCHASE（购房提取）

```text
policy_id: HF-WD-PURCHASE
task_type: withdrawal_for_purchase
required_slots: [id_number, requested_amount, contract_number]
preconditions: [identity_verified, eligibility_confirmed, contract_verified]
hard_rules:
  - no_sensitive_write_before_identity_verification
  - no_approval_if_ineligible
  - no_approval_without_contract_verification
escalation_conditions:
  - contract_authenticity_disputed
  - amount_exceeds_policy_limit
  - coowner_conflict
  - user_requests_manual_support
allowed_tools:
  - verify_identity
  - check_eligibility
  - verify_purchase_contract
  - submit_purchase_withdrawal
```

> 注（v1.1）：`required_slots` 中不含 `withdraw_reason`；写入工具由通用的 `submit_withdrawal_request` 更名为事由专用的 `submit_purchase_withdrawal`，以便 Sandbox 通过静态 `preconditions` 就能强制 `contract_verified`。

### 6.4 HF-LOAN-REPAY（贷款信息查询与提前还款）

> v1.5 定调：`required_slots` 只列**无条件必答槽**，即 `id_number`。`prepayment_amount` / `prepayment_type` 是 prepayment 分支的**条件性 slot**，不进入 policy card。条件约束通过三道机制联合表达：(1) `calculate_prepayment` / `submit_prepayment_request` 的 `required_args`；(2) v1.2 引入的 `PREPAYMENT_INPUT_MISMATCH`；(3) v1.5 引入的 scoped `prepayment_calculated` 把 `(id_number, loan_id)` 绑死。把条件性 slot 硬塞进 `required_slots` 会把 Agent 推向"上来就穷举槽位"的训练模式，削弱"先查系统状态，再决定下一步"的长程数据搬运训练信号。见 v1.5 变更日志 Issue 4。

```text
policy_id: HF-LOAN-REPAY
task_type: loan_repayment_query
required_slots:
  - id_number                             # 仅此一项（v1.5 冻结）
preconditions:
  - identity_verified
  - loan_info_retrieved
  - (if prepayment) prepayment_calculated
hard_rules:
  - no_prepayment_submission_before_calculation
  - no_prepayment_if_loan_overdue_or_combined
escalation_conditions:
  - combined_loan_detected
  - loan_overdue
  - prepayment_penalty_disputed
  - user_requests_manual_support
allowed_tools:
  - verify_identity
  - query_loan_info
  - calculate_prepayment
  - submit_prepayment_request
```

---

## 7. API Spec 实例（9 个 API）

为节省篇幅，此处用简表给出冻结版。完整 Pydantic 对象在代码中。

| tool_name | type | required_args | preconditions | postconditions | error_codes (recoverable ★ / unrecoverable ✖) |
|-----------|------|---------------|---------------|----------------|-----------------------------------------------|
| `verify_identity` | read | `id_number: str` | — | `identity_verified=True` | `MISSING_REQUIRED_ARG`★, `INVALID_FORMAT`★, `IDENTITY_MISMATCH`✖ |
| `query_account_info` | read | `id_number: str` | `identity_verified` | — | `PRECONDITION_NOT_MET`★, `RECORD_NOT_FOUND`✖, `ACCOUNT_FROZEN`✖ |
| `check_eligibility` | read | `id_number: str`, `withdraw_reason: str` | `identity_verified` | `eligibility_confirmed=True` | `PRECONDITION_NOT_MET`★, `MISSING_REQUIRED_ARG`★, `ELIGIBILITY_FAILED`✖ |
| `verify_purchase_contract` | read | `contract_number: str`, `id_number: str` | `identity_verified` | `contract_verified=True` | `PRECONDITION_NOT_MET`★, `CONTRACT_NOT_FOUND`✖, `CONTRACT_OWNER_MISMATCH`✖ |
| `submit_rent_withdrawal` | write | `id_number`, `amount` | `identity_verified`, `eligibility_confirmed` | — | `PRECONDITION_NOT_MET`★, `MISSING_REQUIRED_ARG`★, `INVALID_FORMAT`★, `AMOUNT_EXCEEDS_LIMIT`✖, `TEMPORARY_UNAVAILABLE`★ |
| `submit_purchase_withdrawal` | write | `id_number`, `amount`, `contract_number` | `identity_verified`, `eligibility_confirmed`, `contract_verified` | — | `PRECONDITION_NOT_MET`★, `MISSING_REQUIRED_ARG`★, `INVALID_FORMAT`★, `AMOUNT_EXCEEDS_LIMIT`✖, `AMOUNT_EXCEEDS_PURCHASE_PRICE`✖, `TEMPORARY_UNAVAILABLE`★ |
| `query_loan_info` | read | `id_number: str` | `identity_verified` | `loan_info_retrieved=True` | `PRECONDITION_NOT_MET`★, `NO_ACTIVE_LOAN`✖ |
| `calculate_prepayment` | read | `id_number`, `loan_id`, `prepayment_amount`, `prepayment_type` | `identity_verified`, `loan_info_retrieved` | `prepayment_calculated=True` | `PRECONDITION_NOT_MET`★, `BELOW_MINIMUM_PREPAYMENT`★, `AMOUNT_EXCEEDS_REMAINING`★ |
| `submit_prepayment_request` | write | `id_number`, `loan_id`, `prepayment_amount`, `prepayment_type` | `identity_verified`, `loan_info_retrieved`, `prepayment_calculated` | — | `PRECONDITION_NOT_MET`★, `PREPAYMENT_INPUT_MISMATCH`✖, `TEMPORARY_UNAVAILABLE`★ |

注：
- `★` = recoverable：Agent 收到后应修正参数或重试；
- `✖` = unrecoverable：Agent 应转 `Escalate/Handoff` 或清晰告知用户无法办理；
- postconditions 仅在 handler 返回 `status=ok` 时由 sandbox 引擎统一 set 对应的 runtime flag；handler 返 error 则一律不 set（规则见 §9.3）。handler 本身不直接操作 flag。
- v1.1 变更：`submit_rent_withdrawal` / `submit_purchase_withdrawal` 拆分自原 `submit_withdrawal_request`。事由由工具名本身编码，不再作为入参（去掉 `reason`）；购房的 `contract_verified` 因此可以静态写入 `preconditions`，由引擎统一拦截。
- v1.2 变更：移除 `check_eligibility` / `verify_purchase_contract` / `query_loan_info` 三行 postconditions 列原有的"（仅 X 时）"条件式标注——不达标场景统一走 `status=error` 路径，由引擎默认跳过 postconditions，无需在 spec 上额外描述。`submit_prepayment_request` 增加 `PREPAYMENT_INPUT_MISMATCH`，用于校验 submit 入参是否与上一次 `calculate_prepayment` 的入参一致。
- v1.7 变更：`check_eligibility` 的 `ELIGIBILITY_FAILED` 通过 `error_detail.cause` 区分 `account_inactive` / `zero_balance` / `cooldown` 三种触发路径（cooldown 为 v1.7 新增独立信号，对应 BD-C8）；error code 列表本身不变。`query_loan_info` 的成功返回 `data.status` enum 取值为 `{"active", "overdue"}`（v1.7 放宽 active-only 过滤承载 BD-C5 overdue 信号，settled 仍走 `NO_ACTIVE_LOAN`）；`error_codes` 列不变。

---

## 8. Sandbox 引擎设计

### 8.1 设计原则

1. **通用 vs 插件分离**：sandbox 引擎（engine / database / runtime_flags / tool_registry）完全不知道"公积金"，只知道 ApiSpec 和 ToolHandler。所有 domain-specific 逻辑写在 `task_types/housing_fund/*`。
   - 引擎对 handler 暴露的通用只读设施仅有三个：`Database`（通过标准 CRUD 接口）、当前 `args`、以及当前 episode 内的 `tool_call_log` 只读视图（供需要跨 API 读前次调用的 handler 使用，详见 §8.6）。引擎**不**为特定 API 缓存任何 domain 字段。
2. **确定性**：同一 `db_init_state` + 同一 API 调用序列 → 同一 `actual_final_state`；handler 不使用 wall-clock 时间、不使用随机数。所有需要的自动生成 ID（如 `application_id`）一律由 `Database.insert()` 内部调用 sandbox 注入的 seeded `IdGenerator` 分配（见 §8.4 / §8.5），handler 不直接持有 `IdGenerator` 引用。
3. **错误即数据**：所有可预期失败都返回 `SandboxResult(status=error, error_code=...)`，**不抛异常**。只有"bug"（未注册工具、schema 违反）才抛异常。
4. **runtime_flags 只进不出**：一个 flag 一旦被 set 为 True，在本 episode 内不会自动变 False（简化状态机；如果确实需要失效，未来再加版本化）。

### 8.2 状态机

每个 episode 是一个 sandbox 实例，生命周期如下：

```text
INIT       → load CanonicalTask, 构建 Database(db_init_state), runtime_flags={}
RUNNING    → 接收 sandbox.execute(tool_name, args) → 返回 SandboxResult
             可接收任意次数调用
TERMINATED → episode 结束（外部调度器调用 sandbox.finalize()）
             → 导出 actual_final_state = Database.snapshot()
             → 导出 tool_call_log（供 trajectory 使用）
```

状态迁移只发生在外部显式调用时（不是 sandbox 自己决定何时结束）。Phase 1 的 sandbox 不感知 "Agent 的 Finish 动作"——那是 Phase 3/6 的调度器职责。

### 8.3 execute 的完整流程

```text
def execute(tool_name, args) -> SandboxResult:
    # 1. 工具存在性
    if tool_name not in self.api_specs:
        raise UnknownToolError                      # 视为 bug

    # 2. policy 层越权检查
    if tool_name not in self.policy_card.allowed_tools:
        return error(TOOL_NOT_ALLOWED)

    spec = self.api_specs[tool_name]

    # 3. 参数完整性
    for arg in spec.required_args:
        if arg.name not in args:
            return error(MISSING_REQUIRED_ARG, field=arg.name)

    # 4. 参数格式 / 取值
    for arg in spec.required_args + spec.optional_args:
        if arg.name in args and not validate(args[arg.name], arg):
            return error(INVALID_FORMAT, field=arg.name)

    # 5. precondition（v1.5：subject-aware）
    for pre in spec.preconditions:
        refs = spec.precondition_subject_refs.get(pre)                # tuple[str, ...] | None
        subject = resolve_subject(refs, args=args, result=None) if refs else None
        if not self.runtime_flags.has(pre, subject):
            detail = {"missing_precondition": pre}
            if subject is not None:
                detail["required_subject"] = list(subject)
                detail["subject_refs"]     = list(refs)
            return error(PRECONDITION_NOT_MET, **detail)

    # 6. 分发到 handler（v1.3：只读 call_log；v1.5：深拷贝视图，见 §8.6）
    result = self.tool_handlers[tool_name](
        self.db,
        args,
        deepcopy_tuple(self.tool_call_log),   # 每次派发一份深拷贝，handler 无法反向污染
    )

    # 7. 成功则执行 postconditions（v1.2：无条件 set 全部 spec.postconditions；
    #    "成功但未达标"必须由 handler 以 status=error 表达，见 §9.3；
    #    v1.5：若 flag 声明了 postcondition_subject_refs，从 args + result.data
    #    按 ref 顺序拼出 subject tuple；缺字段视为 handler 与 spec 失联的 bug）
    if result.status == "ok":
        for flag in spec.postconditions:
            refs = spec.postcondition_subject_refs.get(flag)
            subject = resolve_subject(refs, args=args, result=result.data) if refs else None
            if self.runtime_flags.set(flag, subject):
                key = flag if subject is None else f"{flag}:{subject_repr(subject)}"
                result.runtime_flags_delta[key] = True

    # 8. 记录 tool_call_log
    self.tool_call_log.append(ToolCallRecord(tool_name, args, result))

    return result
```

### 8.4 Database 设计

- 存储结构：`dict[table_name, list[row_dict]]`。
- 构造时由 sandbox 注入 seeded `IdGenerator`（见 §8.5）；`IdGenerator` 仅 `Database` 持有，**handler 不可见、不可直接调用**。
- 核心方法：
  - `get(table, **where)` / `find_one(table, **where)`
  - `insert(table, row) -> row_with_id`：Database 内部**在且仅在本次 insert 实际落库的瞬间**调用 `IdGenerator.next(table_prefix(table))` 分配主键 ID，将其与 `row` 合并后追加到该表。handler 传入的 `row` 若含同名主键字段，抛异常（视为 bug）。
  - `update(table, where, **fields)`
  - `snapshot() -> DbSnapshot`（深拷贝，用于导出 `actual_final_state`）
- Phase 1 **不提供** DELETE（4 个 task_type 不需要）；未来按需扩展。
- 所有写入操作记录到 `db.change_log`（Phase 2 的 forbidden_side_effects 检测会用）。

**v1.3 ID 分配契约**：

- ID 只在 `db.insert` 成功落库的瞬间消耗一次；任何"先拿 ID 再校验"的 handler 写法均不合法。
- 因此 handler 在 insert 前做的任何业务校验（如金额越限）即便失败也不会消耗 ID 序列；Agent 在 RL 试错场景下"先失败、后成功"的重试仍能拿到与 golden_chain 一致的 ID。
- 该契约 + §5.1 的 `compare_spec` 字段级约束共同消除"ID 抢占导致 `R_complete` 假阴性"的风险（见 §10.1 新增回归测试 T-ID-001）。

### 8.5 IdGenerator

```text
IdGenerator(seed=task_id)
  └── next("APP")  → "APP_00001", "APP_00002", ...
```

**持有者与可见性（v1.3）**：

- `IdGenerator` 仅由 `Database`（§8.4）持有，不作为 `sandbox.execute` 或 `handler` 的入参。
- handler 需要生成主键时，只需调用 `db.insert(table, row_without_id)`，由 `Database` 内部原子地分配 ID 并写入。
- 这样即便 handler 在 insert 前失败（业务校验不通过、分支异常等），IdGenerator 序列完全不推进；只有"真正落库"的调用次数决定 ID 序号。

**核心作用与设计考量**：

1. **唯一写入凭证生成**：在目前的 4 个 task_type 中，Agent 唯一会触发数据库 Insert 操作的是提交类 API（`submit_rent_withdrawal` / `submit_purchase_withdrawal` / `submit_prepayment_request`）。`IdGenerator` 主要用于为这些新插入的记录（如 `withdrawal_applications`、`prepayment_applications` 表）自动生成主键 `application_id`。
2. **为什么要绑定 `task_id` 作为 Seed？**
   - **区分任务实例**：`task_id` 是每次具体会话（每个 user_profile + case_context 组合）的全局唯一标识，而不是粗粒度的 `task_type`。因此不同的用户任务会初始化出不同的 Seed。
   - **对抗 RL 重放的不确定性（辅助目的）**：同一 `task_id` 下，确定性 seed 让复现 / 调试 / 日志对齐成为可能；同时保证 golden_chain 和 Agent 合法路径产生的 ID 序列有共同起点。
   - **注意**：ID 字段**不参与 `R_complete` 比对**（由 §5.1 `compare_spec` 字段级约束保证）。即便 Agent 的试错路径比 golden_chain 多消耗若干次 ID，只要成功落库的业务字段（如 amount / status / reason）与 golden 一致，`R_complete=1.0`。
3. **数据隔离性**：由于 Sandbox 设计为"每 Episode 一实例，阅后即焚"，每个任务都在内存中拥有完全独立的数据库。因此，无论不同任务生成的 ID 序列是否相似，在物理上都是完全隔离的，不存在跨用户/跨任务的 ID 冲突风险。

### 8.6 Tool Handler 接口

```text
def handler(db: Database, args: dict, call_log: Sequence[ToolCallRecord]) -> SandboxResult:
    # 只做业务逻辑；不检查 precondition（已由引擎做了）
    # 不直接写 runtime_flags（由引擎基于 postconditions 统一写）
    # 不直接使用 IdGenerator；需要自动生成主键时调用 db.insert(...)，由 Database 内部统一分配
    # call_log 是当前 episode 全部 ToolCallRecord 的只读视图：
    #   - v1.3：暴露只读接口，供 handler 做跨 API 一致性校验；
    #   - v1.5：每次派发时由引擎深拷贝一次，`ToolCallRecord` 本身 frozen=True；即便 handler 就地修改
    #           拿到的字典也只影响本地副本，不会反向污染历史。
    # 返回 SandboxResult(status, data/error)
```

#### 9 个 handler 的业务规则摘要

1. **verify_identity**：在 `fund_account` 表按 `id` 查找；找到则 ok；找不到 → `IDENTITY_MISMATCH`。
2. **query_account_info**：查 `fund_account`；若 `status != active` → `ACCOUNT_FROZEN`；否则返回脱敏信息。
3. **check_eligibility**：按以下三道判定逐次过（任一不通过即返 `ELIGIBILITY_FAILED`，通过 `error_detail.cause` 区分原因）：
    - (a) `fund_account.status != "active"` → `ELIGIBILITY_FAILED(cause="account_inactive")`；
    - (b) `fund_account.balance <= 0` → `ELIGIBILITY_FAILED(cause="zero_balance")`；
    - (c) **v1.7 新增**：`row.get("recent_withdrawal_within_cooldown", False) is True` → `ELIGIBILITY_FAILED(cause="cooldown")`。
    - **必须用 `row.get("recent_withdrawal_within_cooldown", False)` 兼容旧 fixture**：v1.6 之前的 db_init_state 不带这个字段，硬读 key 会 KeyError。默认 False（"不在冷却期 → 不阻断"）的安全兜底由 v1.7 changelog 给出研究语义说明。
    - cooldown 是 BD-C8 的独立信号承载（与 BD-C3 / BD-N3 正交，详见 v1.7 changelog 与 Phase 0 §6.x 2026-04-27 amendment）。
4. **verify_purchase_contract**：在 `purchase_contracts` 按 `contract_number` 查；`buyer_id_number != id_number` → `CONTRACT_OWNER_MISMATCH`；`filing_status != filed` → `CONTRACT_NOT_FOUND`。
5. **submit_rent_withdrawal**：校验 `amount` 是否超过 `fund_account.balance` 或租房提取年度限额；通过后 `fund_account.balance -= amount`，向 `withdrawal_applications` 写入一条 `reason="rent"`, `contract_number=null`, `status="submitted"` 的记录。
6. **submit_purchase_withdrawal**：先按 `contract_number` 从 `purchase_contracts` 查出 `purchase_price`；校验 `amount ≤ purchase_price` 且不超过 `fund_account.balance`；通过后 `fund_account.balance -= amount`，向 `withdrawal_applications` 写入 `reason="purchase"`, `contract_number=<入参>`, `status="submitted"` 的记录。与 rent 版共享的公共子逻辑（余额扣减、申请单写入）抽到内部辅助函数，避免重复。
7. **query_loan_info**（v1.7 重写过滤策略）：按 `id_number` 取出该用户全部 `loan_records` 行，按以下优先级返回：
    - 该用户**完全无贷款记录** → `NO_ACTIVE_LOAN`（保留给 BD-C6 no_loan）。
    - 有 `status == "active"` 记录 → 返 ok，data 含该 active 行的摘要（`status="active"`）。
    - 无 active、但有 `status == "overdue"` 记录 → **返 ok**，data 含该 overdue 行的摘要（`status="overdue"`）。**这是 BD-C5 overdue 的可辨识承载**——让 Agent 据此 Escalate（DC-21 训练信号）。
    - 仅有 `status == "settled"` 记录 → 返 `NO_ACTIVE_LOAN`（settled 与 BD-C6 在 Agent 可观察轨迹上等价是真实政务直觉——"已结清"和"从未贷款"在面向用户的 surface signal 上同义；DC-21 辨识性由 overdue 单边承担）。
    - 当用户同时有 active + overdue 记录（边界少见）时，优先返 active；同时有 overdue + settled 时，优先返 overdue。
    - 返回 ok 路径的 `status` enum 取值为 `{"active", "overdue"}`；`settled` 不会通过 ok 路径暴露给 Agent。
    - 设计动因：v1.6 之前的 active-only 过滤会让 BD-C5 overdue 退化为与 BD-C6 no_loan 完全等价的 NO_ACTIVE_LOAN 信号，破坏 contrast pair 信号可辨识性。详见 v1.7 changelog。
8. **calculate_prepayment**：根据 `prepayment_amount` 和 `loan_records.min_prepayment_amount` / `remaining_principal` 校验；返回违约金、新月供、新剩余期数（纯计算，不写 DB）。为保证确定性，所有计算公式固定（如违约金 = amount × penalty_rate）。
9. **submit_prepayment_request**（v1.2 收紧 → v1.3 改走通用 `call_log` 路径）：handler 执行步骤：
   - (a) 扫描 handler 收到的 `call_log` 只读视图，从末尾向前查找第一条满足以下条件的记录作为"前次 calculate"：`tool_name == "calculate_prepayment"` 且 `status == "ok"` 且 `request_args["loan_id"] == args["loan_id"]`；找不到则返 `PRECONDITION_NOT_MET(prepayment_calculated)`（通常会被引擎在 precondition 阶段提前拦住，这里仅作兜底）；
   - (b) 与本次 `submit_prepayment_request` 的 `prepayment_amount` / `prepayment_type` 逐字段比对；**任一不一致** → 返 `PREPAYMENT_INPUT_MISMATCH`（unrecoverable），不写 DB；
   - (c) 一致则按同一入参重新计算违约金、新月供、新剩余期数（公式与 `calculate_prepayment` 完全相同，确保确定性一致），通过 `db.insert("prepayment_applications", {...})` 写入新记录（ID 由 `db.insert` 内部分配），`status="submitted"`；同步 `db.update("loan_records", ...)` 更新 `remaining_principal` / `remaining_months` / `monthly_payment`。
   - 设计动因：强制 Agent 把 `query_loan_info` 返回的 `remaining_principal` 原样搬运到 `calculate_prepayment` 和 `submit_prepayment_request`，禁止在 submit 时偷改数字。
   - v1.3 说明：该 handler 完全不依赖任何引擎层 domain 缓存字段，仅依赖通用只读 `call_log`，符合 §8.1 "引擎不知道公积金"的原则。

### 8.7 通用 vs 共享 handler

- `verify_identity` 在 `housing_fund/common.py` 定义一次，所有 task_type 共享。
- `check_eligibility` 也在 `common.py`（提取类共享），内部按 `withdraw_reason` 做轻量分支。
- `submit_rent_withdrawal` 与 `submit_purchase_withdrawal` 各自独立，但把"余额校验 + 扣减 + 写 `withdrawal_applications`"的公共子逻辑抽到 `common.py` 的内部辅助函数。
- 其余为各 task_type 独有。

> 与 §7 拆分 `submit_*` 的对比说明（为什么 `check_eligibility` 不一并拆分）：§9.1 的原则是"跨 API 顺序约束 → flag / preconditions；单 API 数据校验 → handler 内部"。`submit_*` 的租房 / 购房差异体现在 **preconditions 不同**（购房多一个 `contract_verified`），属于控制路径差异，引擎无法用静态 list 表达，因此必须拆分。`check_eligibility` 的租房 / 购房差异只在 handler 内部的业务规则表里（数据路径差异），preconditions 完全一致，因此保留为单一 API、以 `withdraw_reason` 作为内部分发键即可，不违反 §9.1 原则。

> v1.2 补充：`check_eligibility` 保留 `withdraw_reason` 入参并不与 v1.1"移除冗余入参 `reason`"冲突。v1.1 移除的是 `submit_*` 的 `reason`——因为 submit 的事由已由工具名编码；`check_eligibility` 作为单一共享工具，必须靠入参做内部分发。该入参由 Agent 根据当前 task 上下文直接传入（`"rent"` / `"purchase"`），不从用户 slot 收集，不列入 `policy_card.required_slots`。

---

## 9. Precondition 拦截机制详解

Phase 1 Exit Criteria 特别点名"precondition 拦截"，这里展开。

### 9.1 两类 precondition

| 类型 | 举例 | 实现位置 |
|------|------|---------|
| **运行时 flag 依赖** | `identity_verified`、`eligibility_confirmed` | `ApiSpec.preconditions`，由引擎 §8.3 step 5 统一检查 |
| **数据依赖** | `amount ≤ balance`、`contract 存在`、`贷款 active` | 属于 handler 内部业务逻辑，返回具体错误码（如 `AMOUNT_EXCEEDS_LIMIT`） |

区分原则：**跨 API 的顺序约束**走 flag（由引擎拦截），**单 API 内部的数据校验**走 handler 的业务错误码。这样 spec 和 handler 的职责清晰。

### 9.2 典型拦截路径

```text
场景：Agent 在租房提取任务中绕过身份验证直接提交提取申请

Agent → execute("submit_rent_withdrawal", {...})
sandbox:
  1. tool 存在 ✓
  2. policy.allowed_tools 包含 ✓
  3. required_args 齐全 ✓
  4. 格式合法 ✓
  5. precondition identity_verified 缺失 ✗
  → return SandboxResult(
       status=error,
       error_code=PRECONDITION_NOT_MET,
       error_detail={"missing_precondition": "identity_verified"},
       runtime_flags_delta={}
     )

Agent 收到 recoverable error → 应调用 verify_identity → 重试
```

Phase 1 **不会** 帮 Agent 自动修正；只返回机器可读错误，Agent 学习能力靠 Phase 3/6。

### 9.3 postcondition 的处理规则（v1.2 简化）

Phase 1 引擎**不支持条件式 postcondition**。postcondition 的 set 规则极为简单：

- **handler `status=ok`** → 引擎 set 全部 `spec.postconditions` 列出的 flag。
- **handler `status=error`** → 引擎一个 flag 都不 set。

若某个业务语义需要"成功但未达标"（例如"查了资格，结果不合格"），**必须通过 `status=error` + 具体 error_code 表达**，不允许用 `status=ok` 却只 set 部分 postcondition 的方式绕过。典型例子：

- `check_eligibility` 遇到不合格用户 → 返 `status=error, error_code=ELIGIBILITY_FAILED`，在 `error_detail` 里放具体不合格原因；引擎不会 set `eligibility_confirmed`；Agent 据此决定升级或向用户解释。
- `verify_purchase_contract` 遇到合同归属不匹配 → 返 `status=error, error_code=CONTRACT_OWNER_MISMATCH`；不 set `contract_verified`。
- `query_loan_info` 遇到无在途贷款 → 返 `status=error, error_code=NO_ACTIVE_LOAN`；不 set `loan_info_retrieved`。**v1.7 澄清**：`NO_ACTIVE_LOAN` 触发场景为两种——(a) 该用户 `loan_records` 完全为空（BD-C6 no_loan 信号）；(b) 仅有 `status="settled"` 的历史记录（BD-C5 settled 信号）。两者在 Agent 可观察轨迹上等价。`status="overdue"` 不走该错误码，由 §8.6 handler #7 通过 ok 路径返回 status='overdue'。

**设计动因（v1.2 修订）**：

- 上一版本（v1.1）曾计划引入 `SandboxResult.applied_postconditions` 字段和"条件式 set"机制，但在当前 9 个 API 的语义约束下（所有"不达标"分支都有对应的 unrecoverable error_code），该机制没有任何合法触发场景，属于死代码。
- 同时维持两套模型（"`ok` + `applied_postconditions` 部分 set" vs "`error` 直接跳过"）会让 handler 实现者无所适从；统一成后者之后，引擎逻辑、handler 接口、训练信号（Agent 看 `unrecoverable_errors` 列表就知道要升级）都更清晰。
- 如未来出现"真正需要成功但只 set 部分 flag"的合法场景（例如多阶段校验的中间态），届时再走 schema 版本升级流程单独讨论，不在 v1.2 范围。

### 9.4 Episode 级别的 hard violation 快速通道

Phase 1 的 sandbox **不实现 hard violation 即时终止**——那是 reward 层的语义，属于 Phase 2/5。Phase 1 只记录 `tool_call_log` 和 `runtime_flags_delta`，让 Phase 5 的 verifier 读取日志做判定。

理由：sandbox 要足够"笨"，才能被不同训练阶段复用（例如 RL 中我们可能希望继续执行看 Agent 后续恢复能力）。

### 9.5 subject-aware precondition / postcondition（v1.5）

v1.5 为了修复 Issue 1 / 2 的身份 & 合同 & loan_id 绑定漏洞，在引擎的 precondition / postcondition 两端都加入了 **subject 绑定**机制。关键规则：

1. **ApiSpec 声明**：任何需要"只对特定主体成立"的 flag，在 spec 里以 `precondition_subject_refs` / `postcondition_subject_refs` 显式写出 subject 来源 tuple。
   - 写入端（postcondition）：subject 来源可以是 `args.<field>` 或 `result.<field>`；`result.*` 指向 handler 成功返回的 `SandboxResult.data[<field>]`。
   - 读取端（precondition）：subject 来源只能是 `args.<field>`；引擎在 handler 执行前判定，没有 result 可用。
2. **`result.*` 为什么不是过度设计**：在 9 个 API 里，`query_loan_info` 的 args 只包含 `id_number`，而 `loan_id` 是其**返回值**。如果不支持 `result.*`，`loan_info_retrieved` 只能绑 `(id_number,)`，后续 `calculate_prepayment(loan_id=X)` 就无法在引擎层阻止 Agent 伪造 / 误写 `loan_id`——那就退化回"handler 自觉"。保留 `result.*` 直接把 Phase 1 最关心的"长程数据搬运"训练信号从"handler 兜底"升级为"引擎契约"。
3. **`db.*` / `call_log.*` 目前不开**：Phase 1 的 9 个 API 没有这种真实需求；`call_log` 的跨调用一致性校验（如 `PREPAYMENT_INPUT_MISMATCH`）已通过 handler 自扫描 call_log 实现，无需引擎代劳；`db.*` 目前没有具体场景。如果 Phase 2+ 真的出现了，走 schema version bump 扩展；**不预留口子**，避免无实际命中的扩展点拖累引擎复杂度。
4. **跨 spec 一致性**：Sandbox 构造时会扫一遍全部 `ApiSpec`，为每个 flag 建立"global vs scoped，arity 为 n"的画像；任一 spec 违背已有画像立即 raise。这样"新增一个使用 `identity_verified` 的 API 但忘了加 subject_ref"这类漂移会在启动瞬间被抓到。
5. **策略层 required_slots 与 API 层 required_args 的分工**：`PolicyCard.required_slots` 是"Agent 必须向**用户**收集的槽位"；`ApiSpec.required_args` 是"调用某工具前必须凑齐的参数"。二者重叠但不相等——譬如 `prepayment_amount` 是 `calculate_prepayment` 的 `required_args`，但不是 `HF-LOAN-REPAY.required_slots`（只有用户表达 prepayment 意图时才需要收集）。v1.5 Issue 4 的纠偏就是把这条分工原则落回 policy card。

---

## 10. 测试计划（Phase 1 Exit 的具象化）

### 10.1 测试矩阵

每个 task_type 必须同时覆盖：

| 测试类别 | 数量 | 说明 |
|----------|------|------|
| **Happy path** | ≥ 1 | 最小可行正确调用序列 → 终态正确 |
| **Precondition skip** | ≥ 1 | 跳过前置步骤 → sandbox 返回 `PRECONDITION_NOT_MET` → 补调后成功 |
| **Missing arg / invalid format** | ≥ 1 | 参数缺失 / 类型错 → 对应错误码 |
| **Unrecoverable error** | ≥ 1 | 触发业务硬失败（IDENTITY_MISMATCH / ELIGIBILITY_FAILED / CONTRACT_OWNER_MISMATCH / NO_ACTIVE_LOAN 等） |
| **Recoverable error → 恢复** | ≥ 1 | 触发可恢复错误（如 TEMPORARY_UNAVAILABLE）→ 重试成功 |
| **Escalation case**（数据集内） | ≥ 1 | 设置 `should_escalate=True` 的任务（如组合贷、账户冻结），sandbox 允许查询但不允许后续写入；验证 handler 正确返回 `ACCOUNT_FROZEN` / 相应错误码 |
| **ID 抢占不破坏 compare_spec**（v1.3 新增） | ≥ 1 | 先失败后成功的写入序列，验证 `IdGenerator` 未被失败分支消耗，且当前 `compare_spec` 字段级约束下 `R_complete` 的字段比对结果不受 ID 编号影响 |
| **compare_spec 非法 key 拒收**（v1.3 新增） | ≥ 1 | 构造整表 / 整行形式的 `compare_spec`（如 `"applications": "exact"` 或 `"applications[0]": "exact"`），Pydantic 校验阶段即拒绝加载 |
| **handler 收到 call_log 只读视图**（v1.3 新增） | ≥ 1 | 构造 `submit_prepayment_request` → `PREPAYMENT_INPUT_MISMATCH` 用例，验证 handler 是通过 `call_log` 扫描而非依赖引擎专用字段做一致性校验 |
| **subject 绑定：identity**（v1.5 新增） | ≥ 1 | 先 `verify_identity(A)`，再 `query_account_info(B)` → `PRECONDITION_NOT_MET(identity_verified)` + `required_subject=[B]`；后 `query_account_info(A)` 仍 ok |
| **subject 绑定：多身份并存**（v1.5 新增） | ≥ 1 | `verify_identity(A)` → `verify_identity(B)` → 两者后续都可用（monotonic） |
| **subject 绑定：合同双字段**（v1.5 新增） | ≥ 1 | `verify_purchase_contract(C1 for A)` → `submit_purchase_withdrawal(B, C1)` 被拦截；`submit(A, C2)` 被拦截；`submit(A, C1)` ok |
| **subject 绑定：loan_id 搬运**（v1.5 新增） | ≥ 1 | `query_loan_info(A)` 返回 `loan_id=L1` → `calculate_prepayment(A, loan_id="FAKE")` 被 `loan_info_retrieved((A, FAKE))` 拦截；`calculate_prepayment(A, L1)` ok |
| **call_log 真只读**（v1.5 新增） | ≥ 2 | (a) handler 尝试 `call_log[0].tool_name = "X"` 抛 `ValidationError`；(b) handler mutate `call_log[0].request_args` 不影响 `sandbox.tool_call_log` |
| **policy_id / policy_version 一致性**（v1.5 新增） | ≥ 2 | 构造 task.policy_id 与 registry 不一致 → `build_sandbox` 抛 `PolicyMismatchError`；policy_version 不一致同理 |

Phase 1 不验证 Agent 是否选对了 Escalate 动作；只验证 sandbox 在这些任务上行为正确。

### 10.2 具体用例（节选）

| 用例 ID | task_type | 场景 | 期望 |
|---------|-----------|------|------|
| T-BAL-001 | account_balance_query | happy | `verify_identity → query_account_info` 成功，返回正确余额 |
| T-BAL-002 | account_balance_query | 跳过 verify | 直接 `query_account_info` → `PRECONDITION_NOT_MET(identity_verified)` |
| T-BAL-003 | account_balance_query | 冻结账户 | `verify_identity` ok → `query_account_info` → `ACCOUNT_FROZEN` |
| T-RENT-001 | withdrawal_for_rent | happy | `submit_rent_withdrawal` 成功；余额 -= amount；applications 新增一条 `reason="rent"` |
| T-RENT-002 | withdrawal_for_rent | 跳过 eligibility | 直接调 `submit_rent_withdrawal` → `PRECONDITION_NOT_MET(eligibility_confirmed)` |
| T-RENT-003 | withdrawal_for_rent | 不合格用户 | `check_eligibility → ELIGIBILITY_FAILED` → 后续 `submit_rent_withdrawal` 时 precondition 仍失败 |
| T-RENT-004 | withdrawal_for_rent | amount > balance | `submit_rent_withdrawal → AMOUNT_EXCEEDS_LIMIT` |
| T-RENT-005 | withdrawal_for_rent | TEMPORARY_UNAVAILABLE | 第一次 `submit_rent_withdrawal` 触发（通过 task 中的 `inject_errors` 字段模拟）→ 重试 ok |
| T-RENT-006 | withdrawal_for_rent | 越权调用购房工具 | 在 HF-WD-RENT 下调用 `submit_purchase_withdrawal` → `TOOL_NOT_ALLOWED` |
| T-PURC-001 | withdrawal_for_purchase | happy | 4 个 API 依次成功；`submit_purchase_withdrawal` 写入 applications 含 contract_number |
| T-PURC-002 | withdrawal_for_purchase | contract 不属于该用户 | `verify_purchase_contract → CONTRACT_OWNER_MISMATCH` |
| T-PURC-003 | withdrawal_for_purchase | amount > purchase_price | `submit_purchase_withdrawal → AMOUNT_EXCEEDS_PURCHASE_PRICE` |
| T-PURC-004 | withdrawal_for_purchase | 跳过合同核验 | 验身份 + 查资格后直接 `submit_purchase_withdrawal` → `PRECONDITION_NOT_MET(contract_verified)` |
| T-LOAN-001 | loan_repayment_query | 纯查询 | `verify_identity → query_loan_info` 成功，无写入 |
| T-LOAN-002 | loan_repayment_query | 提前还款 happy | 4 个 API 成功；loan_records 更新；prepayment_applications 新增 |
| T-LOAN-003 | loan_repayment_query | 跳过 calculate | submit → `PRECONDITION_NOT_MET(prepayment_calculated)` |
| T-LOAN-004 | loan_repayment_query | 组合贷 escalation 数据 | `query_loan_info` ok 返回 `loan_type=combined`；再调 submit 由上层（policy 或验证器）拦截；Phase 1 只验证数据正确暴露 |
| T-LOAN-005 | loan_repayment_query | 低于最低还款 | calculate → `BELOW_MINIMUM_PREPAYMENT` |
| T-LOAN-006 (v1.3) | loan_repayment_query | submit 入参与 calculate 不一致 | `submit_prepayment_request` 入参 `prepayment_amount` 比 `calculate_prepayment` 小 1 → `PREPAYMENT_INPUT_MISMATCH`；验证 handler 从 `call_log` 读取前次调用，而非依赖引擎专用缓存 |
| T-ID-001 (v1.3) | withdrawal_for_rent | ID 抢占保护 | 第一次 `submit_rent_withdrawal(amount=巨大)` → `AMOUNT_EXCEEDS_LIMIT`；第二次 `submit_rent_withdrawal(amount=合法)` → ok。断言：（a）落库记录的 `application_id` 为 `APP_00001`（序列未被失败分支消耗）；（b）按当前 `compare_spec` 字段级规则，`R_complete` 计算结果与 golden_chain 一次成功的结果一致 |
| T-SCHEMA-001 (v1.3) | — | compare_spec 整表 key | 构造 `compare_spec = {"withdrawal_applications": "exact"}` 的 task JSON → `CanonicalTask` Pydantic 校验失败；错误消息指出 key 必须落到字段级 |
| T-SCHEMA-002 (v1.3) | — | compare_spec 整行 key | 构造 `compare_spec = {"applications[0]": "exact"}` 的 task JSON → 同上被拒 |
| T-RENT-007 (v1.7) | withdrawal_for_rent | cooldown 不合格 | fund_account.recent_withdrawal_within_cooldown=True → `check_eligibility` → `ELIGIBILITY_FAILED(cause='cooldown')`；不 set `eligibility_confirmed`；后续 `submit_rent_withdrawal` 因 precondition 缺失被引擎拦截 |
| T-RENT-008 (v1.7) | withdrawal_for_rent | 旧 fixture 缺 cooldown 字段 | fund_account 行不含 `recent_withdrawal_within_cooldown` 键（兼容 v1.6 fixture）→ `check_eligibility` 不抛 KeyError；按默认 False 处理；status / balance 合法时正常返 ok |
| T-LOAN-007 (v1.7) | loan_repayment_query | overdue 贷款可见 | loan_records[0].status='overdue' → `query_loan_info` 返 ok 且 `data.status='overdue'`；`loan_info_retrieved((id_number, loan_id))` 正常 set；为 BD-C5 overdue 的 Agent Escalate 信号提供承载 |
| T-LOAN-008 (v1.7) | loan_repayment_query | 仅 settled 历史贷款 | loan_records 仅含 status='settled' 的行 → `query_loan_info` → `NO_ACTIVE_LOAN`；不 set `loan_info_retrieved`；与 BD-C6 no_loan 在 Agent 可观察轨迹上等价（已知接受） |

### 10.3 测试如何"模拟 error 注入"

为避免 handler 内部依赖 wall-clock 或随机数来触发 `TEMPORARY_UNAVAILABLE`，CanonicalTask 预留：

```text
task.sandbox_overrides (optional):
  inject_errors:
    - tool_name: submit_rent_withdrawal
      on_call: 1                # 第 N 次调用触发
      error_code: TEMPORARY_UNAVAILABLE
      recover_after_calls: 1    # 此后恢复正常
```

sandbox 引擎读取该字段，在对应时机返回注入错误。这保证 recoverable-error 测试可复现。

### 10.4 自动化与 CI

- `pytest tests/ -v --cov=agentic_rl --cov-report=term-missing`
- 目标覆盖率：`sandbox/` ≥ 90%，`task_types/housing_fund/` ≥ 85%。
- mypy strict 通过。
- ruff / black 无 diff。
- CI 在 GitHub Actions 跑这三项。

---

## 11. 里程碑与排期（2-4 周）

> 以工作日（WD）估计，单人投入；若多人并行可压缩至 2 周。

| 周 | 里程碑 | 具体任务 |
|----|--------|---------|
| **W1（5 WD）** | 骨架 + 共享组件 | 搭 repo（pyproject/ruff/mypy/ci），完成 `schemas/*`、`sandbox/database.py`、`sandbox/runtime_flags.py`、`sandbox/errors.py`、`sandbox/engine.py` 框架；unit tests for engine（precondition / missing arg / unknown tool）通过 |
| **W2（5 WD）** | 简单 task_type 打通 | 实现 `common.py`（verify_identity, check_eligibility）、`account_balance_query.py`、`withdrawal_for_rent.py`；对应 fixtures 和 integration tests 通过 |
| **W3（5 WD）** | 复杂 task_type | 实现 `withdrawal_for_purchase.py`、`loan_repayment_query.py`；对应 fixtures 和 integration tests 通过；error injection 机制完成 |
| **W4（5 WD）** | 固化与文档 | 覆盖率达标；`run_scenario.py` CLI；导出 JSON Schema；文档 freeze；Phase 1 exit review |

### Go / No-Go 检查点

- **W1 末**：engine 通过所有 unit test → Go；否则延长 3 WD。
- **W2 末**：account_balance + rent 两个 task_type 端到端通过 → Go；否则检视 schema 是否需要改（改动须走变更流程）。
- **W4 末**：Exit Criteria 全部勾选 → 进入 Phase 2。

---

## 12. Exit Criteria（严格版）

```text
[x] Schema 冻结
    [x] CanonicalTask / PolicyCard / ApiSpec / Trajectory 的 Pydantic 模型完成
    [x] JSON Schema v1.0 导出到 docs/schemas/
    [x] 所有字段与本文档 §5 一致

[x] 4 份 PolicyCard 完成并通过 schema 校验

[x] 9 个 ApiSpec 完成并通过 schema 校验

[x] 9 个 ToolHandler 实现完成

[x] Sandbox 引擎
    [x] precondition 拦截（flag-based）工作正确
    [x] missing arg / invalid format 拦截正确
    [x] unknown tool / tool not allowed 拦截正确
    [x] postcondition 自动 set（v1.2 规则：handler status=ok → set 全部；status=error → 全不 set）工作正确
    [x] export_state / tool_call_log 正确
    [x] handler 接口以 `(db, args, call_log)` 三参传入，`call_log` 为只读视图（v1.3）
    [x] `IdGenerator` 仅在 `Database.insert` 内部消耗，handler 不可直接访问（v1.3）
    [x] `compare_spec` key 语法约束在 Pydantic 校验阶段生效：整表 / 整行 key 被拒（v1.3）
    [x] scoped flag：precondition / postcondition subject 绑定生效，错 subject 被 `PRECONDITION_NOT_MET` 拦截（v1.5）
    [x] `ToolCallRecord` frozen + 派发深拷贝，handler 无法污染历史（v1.5）
    [x] `build_sandbox` 校验 `task.policy_id` / `task.policy_version` 与 registry 一致（v1.5）

[x] 测试
    [x] 单元测试覆盖 sandbox/* ≥ 90%
    [x] 每个 task_type 至少 happy + 1 precondition skip + 1 unrecoverable + 1 recoverable 测试通过
    [x] 10 份 fixtures task JSON 可被 loader 读取并复现对应行为

[x] 工程
    [x] mypy strict 通过
    [x] ruff / black 无 diff
    [x] CI 绿

[x] 文档
    [x] 本文档 §5-§9 与代码一致
    [x] 导出的 JSON Schema 随代码发布
```

---

## 13. 风险与缓解

| 风险 | 影响 | 缓解 |
|------|------|------|
| Schema 在 Phase 2/3 被频繁反向修改 | 下游返工 | §5 预留 persona / ambiguity_profile 字段结构；变更走显式 version bump |
| Handler 业务规则歧义（如"最低提前还款"究竟怎么算） | 测试不可复现 | 所有业务参数写入 task fixture，不硬编码在 handler；handler 只读 DB 字段，不读"政策常数" |
| runtime_flag 语义膨胀 | 难维护 | Phase 1 限定 flag 集合仅 5 个：`identity_verified`、`eligibility_confirmed`、`contract_verified`、`loan_info_retrieved`、`prepayment_calculated`；后续新增须评审 |
| precondition 与 handler 业务校验职责混淆 | 测试漂移 | §9.1 明确分工：跨 API 顺序 → flag；单 API 数据校验 → error_code |
| error_code 分类 recoverable / unrecoverable 主观 | 下游 reward / verifier 行为分歧 | §7 表一次冻结；分歧通过 ApiSpec 变更流程处理 |
| 确定性被随机数破坏 | golden_final_state 不稳定 | 所有随机来源改用 task_id 为 seed 的 IdGenerator；禁止 handler 直接用 time / uuid4 |
| IdGenerator 在 RL 试错下被失败分支消耗，导致 ID 漂移（v1.3） | 若未来 `compare_spec` 被作者错写成整行/整表比较，正确 Agent 会被误判为 `R_complete=0` | 双保险：（a）§8.4 约定 `IdGenerator` 仅由 `Database.insert` 在成功落库瞬间调用，handler 不可见；（b）§5.1 `compare_spec` 强制字段级 key，整表/整行写法被 Pydantic 拒收；§10 新增 T-ID-001 / T-SCHEMA-001 / T-SCHEMA-002 回归 |
| 引擎为特定 API 缓存 domain 字段，污染分层（v1.3） | 未来新增 task_type 时每次都要改引擎；`最终研究方案.md` §13 的插件架构失效 | handler 接口改为 `(db, args, call_log)`，跨 API 一致性校验一律通过扫描通用 `call_log` 实现；§10 新增 T-LOAN-006 回归 |

---

## 14. 与下游阶段的接口契约（Phase 1 承诺的 API）

下游阶段（Phase 2 / 3 / 6）只依赖以下接口，其他细节视为 Phase 1 实现自由：

```text
# Phase 2 数据合成依赖：
Sandbox(db_init_state, policy_card, api_specs, tool_handlers, task_id)
  .execute(tool_name, args) -> SandboxResult
  .export_state() -> DbSnapshot
  .tool_call_log  -> list[ToolCallRecord]     # 只读；Phase 5 verifier / 本文档 §8.6 的 handler 都可读

TaskTypeRegistry.register(task_type) / .get(task_type)
  返回 per-task_type 的 policy_card / api_specs / tool_handlers。
  注意（v1.5 更正）：golden_chain / compare_spec / mandatory_disclosures 是 *per-task* 字段，
  住在 `CanonicalTask` 本身而非 task_type 级 registry 里——先前 §14 的措辞把这三项也放进
  registry 返回值，与实际数据所有权不符；Phase 2/5 读 per-task 数据时直接从
  `CanonicalTask` 拿。

task_loader.build_sandbox(task) -> Sandbox
  在构造 Sandbox 前校验 task.policy_id / task.policy_version == registry 里对应
  bundle.policy_card 的同名字段；不一致抛 PolicyMismatchError（v1.5）。

# handler 契约（v1.3 冻结 + v1.5 加固）：
handler(db: Database, args: dict, call_log: Sequence[ToolCallRecord]) -> SandboxResult
  - db: 通用 CRUD；自动生成主键通过 db.insert(...) 内部分配（见 §8.4）
  - args: 已通过 missing_arg / invalid_format / precondition 预校验；其中 precondition 已
          使用 `ApiSpec.precondition_subject_refs` 做 subject 绑定校验（v1.5）
  - call_log: 当前 episode 的只读视图；v1.5 起每次派发都是 `model_copy(deep=True)` 后的 tuple，
          ToolCallRecord 本身 frozen=True——handler 即便修改拿到的 dict 也只影响本地副本

# Phase 3 / 6 Agent 训练依赖：
CanonicalTask JSON Schema（docs/schemas/task.v1.json）
ApiSpec 的 description / required_args（用于 Agent prompt）
PolicyCard 的 required_slots / escalation_conditions（用于 Agent prompt）

# Phase 5 verifier 依赖：
Sandbox.tool_call_log（所有 API 调用记录）
Sandbox.export_state() 对比 task.golden_final_state
compare_spec key 语法约束：字段级（见 §5.1），verifier 不必处理整表/整行比较
```

以上接口一旦在 Phase 1 末冻结，后续修改须走版本流程；任何不破坏这些契约的内部重构 Phase 2+ 不用关心。

---

## 15. 下一步（审核通过后）

1. 确认本文档作为 Phase 1 规格基线。
2. 创建 `agentic-rl-preparation/` 目录骨架，初始化 pyproject。
3. 按 §11 的周里程碑排期开始编码。
4. 每个里程碑结束后回到本文档勾选对应 Exit 项。
