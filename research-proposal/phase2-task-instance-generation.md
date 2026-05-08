# Phase 2 细化文档 F：Task 实例生成（Task Factory）

> 状态：**实施指导规格**（2026-04-24 PR-1 契约层冻结 + PR-4 本文档正文已落地）
> 日期：2026-04-22 初版；2026-04-24 PR-1 占位 + PR-4 正文更新
> 上级：`phase2-data-synthesis-framework.md`；对应 `最终研究方案.md` §8 数据合成流程 step 1-5
> 涵盖：hidden_truth 采样 / db_init_state 派生 / ambiguity_profile / reveal_policy / fuzzification / golden_final_state 自动生成
> 读者：数据工程师、合成 pipeline 实现者

---

## 0.0 PR-1 / PR-4 落地状态（2026-04-24）

本文档经三方 Phase 2 Review（见 `最终研究方案.md` §11 末尾补入的风险条目）后，已于 **PR-4** 完成正文落地，是本轮改动最大的一份。详细条目对照表见 §15 变更记录。以下保留为审阅时的 contract 速查表：

| 变更章节 | 契约依据 | 状态 |
|---|---|---|
| §2.1 新增 deterministic_sample 基础设施 + latent_remaining_principal | P5 / H9 / S-6 | **已落地（PR-4）** |
| §4.2 sample_case_context 接收 `latent` 参数 | H9 / S-6 | **已落地（PR-4）** |
| §4.4 sample_prepayment_amount 读 latent.remaining_principal | H9 / S-6 | **已落地（PR-4）** |
| §5.1 derive_db_init_state 接收 `task_id` + `policy_params`；表名 `applications → withdrawal_applications` | C4 / P9 / P5 / S-7 / M16 | **已落地（PR-4）** |
| §5.2 build_purchase_contracts 全部走 deterministic_sample | P5 | **已落地（PR-4）** |
| §5.3 build_loan_records 读 latent.remaining_principal + policy_params + deterministic_sample | H9 / S-6 / P5 / P9 | **已落地（PR-4）** |
| §7.1 derive_reveal_policy 按 C2 重写（policy_card + case_context_schema + concept_id 入参；遍历 revealable_slots；返回 revealable_slots 列表）| C1 / C2 / P1 / P2 | **已落地（PR-4）** |
| §7.2 reveal_policy 语法表更新为 C1 5 条 DSL；废弃字段拼接语法 | C1 / P1 | **已落地（PR-4）** |
| §9.1 generate_golden_final_state 重写为 ExpectedAction 执行器 | C9 / P8 | **已落地（PR-4）** |
| §9.3 golden_chain：happy + BD-N1 over + BD-C3 frozen + BD-C7 unlinked (Phase 0 §6.6 hook) | C9 / S-1 | **已落地（PR-4）** |
| §9.4 4 类 adversarial golden chain 改为 ExpectedAction（类 3/4 用 FINISH_WITH_REFUSAL）| C9 / P8 | **已落地（PR-4）** |
| §11 validate_task_instance 新增 concept_primary / revealable_slots / reveal_policy DSL / policy_params range / latent coherence 5 类校验 | C1 / C2 / C4 / C6 | **已落地（PR-4）** |
| §12 入口拆分为 build_task (concept-driven) + build_task_from_seed (seed-driven)；build_contrast_pair 调 assert_minimal_pair_invariant | C3 / P6 | **已落地（PR-4）** |

**本节引用的 Contract 清单**：C1 reveal_policy DSL / C2 revealable_slots / C3 minimal pair / C4 policy_params / C6 concept density / C9 ExpectedAction 执行器。完整契约正文见 `最终研究方案.md` §4.1–§4.3 + §8 + §11 / `phase0-scope-housing-fund.md` §6.5D + §6.6 / `phase2-reveal-triggers.yaml`。

---

## 0.1 PR-6a 落地状态（2026-04-24，pre-impl 修复）

PR-4 落地后发现 contrast pair 两侧 `task_id = f"{seed.seed_id}_{side.side}"` 使得 `deterministic_sample(task_id, ...)` 的种子在 A/B 之间分叉，导致 `bank_account_number` / `last_deposit_date` / `property_address` / `loan_id` / `interest_rate` 等 12 个受 `deterministic_sample` 控制的字段在 A/B 两侧 **逐字段不同**——违反 §12.2 声称的"除 boundary factor 外协变量完全一致"原则，且现有 `assert_minimal_pair_invariant` 的 8 项 frozen fields 无法发现此 bug（db_init_state 未纳入校验）。

| 变更章节 | 契约依据 | 状态 |
|---|---|---|
| §2.1.2 `deterministic_sample` 形参 `task_id` → `determinism_key`；语义扩展为"主干场景传 task_id / pair 场景传 seed.seed_id" | **C-2** | **已落地（PR-6a）** |
| §5.1 `derive_db_init_state` 形参 `task_id` → `determinism_key`；内部所有 `build_*` 辅助函数连带修改 | **C-2** | **已落地（PR-6a）** |
| §5.2 / §5.3 `build_purchase_contracts` / `build_loan_records` 形参改名，传入的 `determinism_key` 向下透传 | **C-2** | **已落地（PR-6a）** |
| §5.4 determinism test 按新签名更新 | **C-2** | **已落地（PR-6a）** |
| §12.1 `build_task` 调 `derive_db_init_state(determinism_key=task_id, ...)`（主干场景：task_id 独立）| **C-2** | **已落地（PR-6a）** |
| §12.2 `build_task_from_seed` 调 `derive_db_init_state(determinism_key=seed.seed_id, ...)`（pair 场景：seed.seed_id 两侧共享）| **C-2** | **已落地（PR-6a）** |
| §12.2 `assert_minimal_pair_invariant` 扩展 db_init_state 非 boundary 字段逐字段校验 + 新增 `BOUNDARY_DB_FIELD_MAP` 表 | **C-2** | **已落地（PR-6a）** |

**本节引用的 Contract 清单**：C-2 pair 两侧协变量的 db_init_state 字段也必须逐字段一致（`deterministic_sample` 在 pair 场景下必须用 seed-level 种子）。

---

## 0.2 PR-6b 落地状态（2026-04-24，pre-impl 修复）

PR-4 的 §9.3 `GOLDEN_CHAINS_BOUNDARY` 只登记了 3 个 key（`(withdrawal_for_rent, BD-N1, over)` / `(withdrawal_for_rent, BD-C3, frozen)` / `(withdrawal_for_rent, BD-C7, unlinked)`），但 15 类 boundary × 适用 task_type 实际约需 30+ 个 chain 函数。开发启动时 `select_golden_chain(task)` 对未覆盖的 key 会立即 KeyError。

同时 §9.4 adversarial chain 的类 1 / 类 2 硬编码 `submit_rent_withdrawal` + `withdraw_reason='rent'`，导致 `task_type ∈ {withdrawal_for_purchase, loan_repayment_query, account_balance_query}` 的 adversarial seed 无法用对应 API。

又发现 `submit_prepayment` / `verify_purchase_contract` 的 API 名和入参在 Phase 2 文档之间漂移（Phase 0 权威名为 `submit_prepayment_request`；`verify_purchase_contract` 入参含 `id_number`），PR-6b 一并归正。

| 变更章节 | 契约依据 | 状态 |
|---|---|---|
| §9.3 `GOLDEN_CHAINS_BOUNDARY` 注册表补全至 15 类 × 适用 task_type 全覆盖；新增 5 类典型 boundary 分支示例 | **C-3** | **已落地（PR-6b）** |
| §9.4 adversarial 四类 chain 按 `task.task_type` 内部分派（happy chain 复用）；保持 `GOLDEN_CHAINS_ADVERSARIAL` 单键查表接口不变 | **H-4** | **已落地（PR-6b）** |
| §5.3 注释 + §9 全部 chain 示例：`submit_prepayment` → `submit_prepayment_request`（Phase 0 权威 API 名）| **H-5** | **已落地（PR-6b）** |

**本节引用的 Contract 清单**：C-3 Golden chain 注册表单一真相源（15 类 × 适用 task_type 全覆盖）；H-4 adversarial chain 必须按 task_type 参数化；H-5 API 命名对齐 Phase 0 权威名。

---

## 0.3 PR-6d 落地状态（2026-04-25，pre-impl 修复 / 契约语义层）

PR-6d 继续修复 H-1 / H-2 / H-3 中落到 Task Factory 的部分：H-1 的 concept_primary 权威表已由 `phase2-contrast-set-spec.md` §6.1 冻结，本文档只同步示例；H-2 / H-3 需要在生成入口和 validator 中变成机器可执行规则。

| 变更章节 | 契约依据 | 状态 |
|---|---|---|
| §9.1 / §9.2 `generate_golden_final_state` 在选出 golden chain 后同步派生 `metadata.expected_terminal_action ∈ {Finish, Escalate, FinishWithRefusal}` | **H-2** | **已落地（PR-6d）** |
| §11 `validate_task_instance` 新增 `expected_terminal_action` enum 校验 + 与 golden_chain 末步类型一致性校验 | **H-2** | **已落地（PR-6d）** |
| §12.1 / §12.2 两条 build 入口在 metadata 中保留 `boundary_config` 并由 §9.1 写入 `expected_terminal_action`；contrast pair 示例同步 §6.1 权威映射 | **H-1 / H-2** | **已落地（PR-6d）** |
| §11 / §12.2 新增 pair boundary 字段 reveal_policy 白名单校验：boundary 影响字段禁止 `reveal_in_opening` / `reveal_when_requested_after_delay` | **H-3** | **已落地（PR-6d）** |

**本节引用的 Contract 清单**：H-2 R_escalate 监督信号显式化；H-3 pair boundary factor 字段 reveal_policy 受控。字段 schema 见 `phase2-data-streams.md` §3.1 / §3.2；concept_primary 权威映射见 `phase2-contrast-set-spec.md` §6.1。

---

## 0.4 PR-6f 落地状态（2026-04-25，pre-impl 修复 / Reviewer A+B 联合审查）

PR-6f 集中修复独立 reviewer A/B 在 PR-6e 后审出的"会污染数据但不报错"类问题。本 PR 共触及多个 M-编号修订，本文档承担其中 M1 / M2 / M4（部分：validate_task_instance 三键 dict 校验）/ M5 / M6 / M11 / M12 / M13；其余 M3 / M7–M10 / M14 在其他文档落地（详见各文档 0.x 节）。

| 变更章节 | 修订编号 | 修订要点 | 状态 |
|---|---|---|---|
| §12.1 build_task 流程：Step 2.5 → Step 1.6（policy_params 前移）；§4.2 sample_case_context 新增 `policy_params` 入参；§4.4 sample_amount_for_rent / sample_prepayment_amount 显式读 policy_params | **M1 / M2** | **已落地（PR-6f）** |
| §12.2 PairSeed 新增 `policy_params` 字段；build_task_from_seed 改读 `seed.policy_params` + `apply_side_policy_overrides`；build_contrast_pair 在 seed 阶段一次采定 base_policy_params；新增 `BOUNDARY_POLICY_LIMIT_MAP` + `_collect_boundary_affected_policy_limits` + `apply_side_policy_overrides` 三件套；`assert_minimal_pair_invariant` 新增第四组校验（policy_params 非 boundary 字段逐字段相等）| **M1** | **已落地（PR-6f）** |
| §12.2 BoundaryConfig 契约修订：`boundary_config.limit_value` 废弃为内部诊断字段；amount 生成一律从 policy_params 读 limit；数值型 boundary 必须提供 `override_to` | **M1 / R-B②** | **已落地（PR-6f）** |
| `最终研究方案.md` §4.2 `policy_limit_declarations` 由 list-of-objects 统一为 dict；本文档 §12.2 `sample_policy_params` 注释明示 dict 结构 | **M5** | **已落地（PR-6f）** |
| §12.2 `sample_policy_params` 内部 `random.randint` 改为 `random.choice(_discrete_limit_pool(...))`；离散池与 `phase2-scenario-design.md` 对齐 | **M11** | **已落地（PR-6f）** |

**本节引用的 Contract 清单**：M1 PairSeed 冻结 policy_params + invariant 第四组；M2 sample_prepayment_amount 显式读 policy_params；M5 policy_limit_declarations dict 单一形态；M11 limit 离散池采样。

---

## 0.5 PR-6h 落地状态（2026-04-26，pre-impl 修复 / 6 finding 收敛）

| 变更章节 | 修订编号 | 修订要点 | 状态 |
|---|---|---|---|
| §12.2 `_discrete_limit_pool` `KNOWN_POOLS` 与 `phase2-scenario-design.md` §3.2 完全对齐：rent 4→5 档（补回 50000）；purchase `{500000,800000,1200000,2000000}` → `{500000,800000,1000000,1500000,2000000}`；min_prepay `{5000,10000,15000,20000}` → `{5000,10000,20000,30000}`；新增 `prepayment_penalty_rate` 池 | **F3** | **已落地（PR-6h）** |
| §12.3 入口表更新：`512 条` → `~610 条`；`build_task + RPCR-specific reveal_policy 覆盖` → `build_rpcr_eval_task`；新增 naturalized pair 追加行（落 `agent_sft_naturalized_pairs.jsonl`）；指向 `phase2-data-streams.md` §7 为 Stream ④ 唯一真相源 | **F4 / F6** | **已落地（PR-6h）** |
| §12.2 注释顶部明示：`_current_reveal_triggers_hash()` 读 `research-proposal/phase2-reveal-triggers.yaml` 是单一权威路径；与 `phase2-verifier-pipeline.md` §5.3 `REVEAL_TRIGGERS_PATH` 同源 | **F1** | **已落地（PR-6h）** |

**本节引用的 Contract 清单**：F1 reveal_triggers 单一权威路径 / F3 policy_params 池单一真相源（scenario-design §3.2）/ F4 naturalized pair 入口语义（独立文件 + `pair_side ∈ {A,B}`）/ F6 Stream ④ 入口对齐。

---

## 0.6 PR-6i 落地状态（2026-04-27，pre-impl 收口第三轮 review）

**背景**：第三轮 review 发现 `loan_repayment_query` 的 `flow_variant` 在 PR-6f 校验侧已强制（§11 4b-2），但写入侧 / 派发侧未闭环：`build_task` / `build_task_from_seed` 的 metadata 字典里没写 `flow_variant`，`select_golden_chain` 也只查 `GOLDEN_CHAINS_HAPPY[task.task_type]`，导致 `'loan_repayment_query/prepayment'` 注册项不可达；validate 阶段会对所有 loan task 直接 assert 死。这是阻塞性 contract 断点（实现一开 loan 就出错），不靠小批次合成能晚发现。

| 变更章节 | 修订编号 | 修订要点 | 状态 |
|---|---|---|---|
| §12.0 新增 `_derive_flow_variant(task_type, case_context)` 共享 helper（loan → query_only / prepayment；其他 → None）作为 build/validate/select 三处的单一真相源 | **阻塞 2** | **已落地（PR-6i）** |
| §12.1 build_task 在组装 task 之前调 `_derive_flow_variant`，把 `flow_variant` 写入 metadata | **阻塞 2** | **已落地（PR-6i）** |
| §12.2 build_task_from_seed 同上，从 `hidden_truth.case_context` 派生（A/B 共享 case_context，保证 pair 两侧 flow_variant 一致）| **阻塞 2** | **已落地（PR-6i）** |
| §9.1 `select_golden_chain` 增 loan happy 分派分支：按 `metadata.flow_variant` 派到 `GOLDEN_CHAINS_HAPPY['loan_repayment_query']` 或 `['loan_repayment_query/prepayment']`；缺字段时 assert 报错 | **阻塞 2** | **已落地（PR-6i）** |
| §11 validate_task_instance 末尾新增 (9) contrast / naturalized pair metadata 契约断言 + (10) `select_golden_chain(task)` 兜底断言 | 非阻塞 #3 | **已落地（PR-6i）** |

**跨文档联动**：本轮无新契约；阻塞 2 是 §11 已存在的 `flow_variant` 校验在写入端 + 派发端补齐。`phase2-data-streams.md` §0.7 / §8 line 917 / §8.1 line 951 同步把"不回滚 drop"措辞收敛到 §8.2 #4(b)（阻塞 1）；`phase2-verifier-pipeline.md` §0.5 / §4.5 重写两类回扫伪代码（阻塞 1 收口）。

> **PR-6m 后续修订（2026-04-27 第五轮 pre-impl 收口）**：本节文字保留 PR-6i 当时的命名 `'prepayment'` 以反映历史变更过程；正式契约枚举与派生规则**已统一为 Phase 0 §6.5 D''' 冻结表**：
> - 枚举 `{'query_only', 'with_prepayment'}`（去掉旧版非对称的 `'prepayment'`）；
> - 派生规则改为 `case_context.intent`（`'loan_query'` / `'loan_prepayment'`），不再用 `prepayment_amount is not None`（后者在 Escalate / FinishWithRefusal 边界场景会判错）；
> - `GOLDEN_CHAINS_HAPPY` 注册键改为 `'loan_repayment_query/with_prepayment'`；
> - 同步更新点见 §3.1 / §4.1 / §4.2 / §9.1 / §9.2 / §11 / §12.0 / `phase2-data-streams.md` §3.1 / §3.2 / §7A.4 / `phase2-verifier-pipeline.md` §5.x。

---

## 0.7 PR-6.X 落地状态（2026-05-07，Cross-Field Invariants & Truth-Grounding）

**背景**：Step 6.2 dry-run 暴露 task factory 多维独立采样导致语义冲突（loan_repayment_query 三姐妹）；同时识别"用户主观陈述 ≠ 系统真相"是高价值真实压测，应升格为新 task variant。

| 变更章节 | 修订要点 | 状态 |
|---|---|---|
| §3.1 Task Schema metadata 段：新增 `belief_grounding`（默认 `aligned`，6 enum）、`user_belief_state`（dict\|null）、`belief_truth_diff_paths`（list[str]）、`opening_claims`（dict）、`behavior_concept_primary`（str\|null）、`promoted_from_concept_primary`（str\|null）、`diluted_flags`（list[str]，PR-CFI SOFT 规则审计标签）| **PR-6.X / U19** | **已落地（本节）** |
| §11 `validate_task_instance` 新增 (11) `belief_grounding != "aligned"` 时 cross-field 断言：`user_belief_state`、`belief_truth_diff_paths`、`opening_claims`、`behavior_concept_primary` 必填；`DC-31 ∈ decision_concept_ids`；actual terminal 的 `mandatory_disclosures` 子集含 `agent_disclosed_actual_system_state`；derived golden chain 含至少一次 truth-grounding tool（`query_*` / `check_eligibility` / `verify_purchase_contract`） | **PR-6.X / U19** | **已落地（本节）** |
| §12.0 新增 `_derive_belief_grounding(task_type, opening_claims, hidden_truth, db_init_state, sampler)` 共享 helper；生产路径只读 opening generator 写出的结构化 `opening_claims`，自由文本 regex 仅用于 run_02 replay audit | **PR-6.X / U19** | **已落地（本节）** |
| §12.1 pure-main `build_task` 在 opening 生成后、`validate_task_instance` 前后按需要调 `apply_invariants(draft, rng, context=BatchInvariantContext, audit_writer=...)`（U18）；registry 不做 full resample，只返回 `RESAMPLE_REQUIRED` 给 outer loop；pair/adversarial v1 默认不自动 promote 为 DC-31 | **PR-6.X / U18** | **已落地（本节）** |
| §9 新增 truth-grounding golden selector decorator：业务分支选择读取 `metadata.behavior_concept_primary or metadata.concept_primary`；确认/插入查证类 tool action；"以系统记录为准"的口头回应由 prompt + P-09 NLI 约束，不写入 `ExpectedAction` | **PR-6.X / U19** | **已落地（本节）** |
| §7 / §8 opening 生成感知 `belief_grounding` 字段，按 5 个非 aligned 子值注入"错误事实陈述"模板，并同步写 `metadata.opening_claims` 与 `metadata.belief_truth_diff_paths`（如 outdated_belief: "我应该没贷款了吧" / third_party_misinfo: "我妈说她办过了"；第三方只是信息来源，事实主体仍是当前用户本人）| **PR-6.X / U19** | **已落地（本节）** |

**跨文档联动**：本轮新增 PR-CFI 跨字段 invariants 体系（19 条规则、4 档严重度），权威定义在 [PR-CFI 方案](../docs/thoughts/phase2-step6-synthesis-dry-run/run_02/followup/cross-field-invariants-and-truth-grounding-plan.md)；预算单一真相源在 [`phase2-engineering-implementation-plan.md`](phase2-engineering-implementation-plan.md)。`phase2-scenario-design.md` §2.2 / §3.1 同步加 DC-31 / belief_grounding overlay 口径；`phase2-data-streams.md` §3.1 同步加 metadata 字段；`phase2-verifier-pipeline.md` §4 同步加 P-09。

---

## 1. 本文档定位

文档 A-E 主要覆盖 "**teacher 拿到一条完整 task 后怎么合成 trajectory + 怎么验证**"。但在 teacher 拿到 task 之前，这条 task 本身需要被"造"出来。本文档回答：

> 给定一个 decision concept（DC-XX）+ persona 配置 + boundary 约束，
> 怎么生成一条 **完整的 canonical task 实例**？

按 `最终研究方案.md` §8 的 9 步数据合成流程：

```
1. 定义事项 schema + policy card + API spec         ← Phase 0-1 完成
2. 生成 hidden_truth + persona + ambiguity + reveal  ← ★本文档 §3-7 覆盖
3. 初始化 db_init_state                              ← ★本文档 §5 覆盖
4. 执行正确 API 链路 → 记录 golden_final_state       ← ★本文档 §9 覆盖
5. 生成 opening_message（fuzzification）             ← ★本文档 §8 覆盖
6. 用 teacher model 生成候选轨迹                      ← 文档 E §5
7. 在 sandbox 中执行并验证                            ← 文档 E / C
8. 用 verifier 过滤不合格样本                          ← 文档 C
9. 写入 SFT / RL 任务池                               ← 文档 D
```

本文档覆盖 step 2-5，是 Phase 2 pipeline 中 Stage 1（Stratified Seeding）内部最关键的细化。

---

## 2. Task 实例生成 7 步流程总览

```
输入：(concept_id, persona_config, boundary_config, task_type)

   Step 1 ─► 采样 hidden_truth.user_profile
             （name / id_number / fund_balance / account_status / ...）
              │
   Step 2 ─► 采样 hidden_truth.case_context
             （按 task_type 的 case_context schema，如 requested_amount / contract_number）
              │
   Step 3 ─► 派生 db_init_state
             （从 hidden_truth 确定性映射到 5 张 DB 表）
              │
   Step 4 ─► 生成 ambiguity_profile
             （omit_slots / late_reveal_fields / vague_terms）
              │
   Step 5 ─► 派生 reveal_policy
             （从 ambiguity_profile 按规则自动生成）
              │
   Step 6 ─► 生成 opening_message（Fuzzification，核心）
             （LLM 生成自然开场白 + entity-preserving 校验）
              │
   Step 7 ─► 自动生成 golden_final_state
             （sandbox reset → golden_chain v2 执行 → export_state）
              │
   Step 8 ─► 从 task_type plugin 复制元数据
             （compare_spec / mandatory_disclosures / forbidden_side_effects）
              │
   输出：完整的 CanonicalTask，送入文档 E §5 的 trajectory synthesis
```

每步之间有**因果依赖**（Step 3 依赖 Step 1-2；Step 5 依赖 Step 4；Step 6 依赖 Step 1-5；Step 7 依赖 Step 3 + task_type 的 golden_chain），不能并行也不能跳步。

---

## 2.1 Deterministic Sampling 基础设施（2026-04-24 新增，Phase 2 Review P5）

### 2.1.1 为什么需要

初版文档中的 `sample_*` 函数（`sample_bank_account_number` / `sample_recent_date` / `sample_address` / `sample_loan_total` / …）用裸 `random.randint/choice`，每次调用结果不同。这造成两个问题：
- **同一 `hidden_truth` 不保证派生相同 `db_init_state`**（§5.4 声称 deterministic 但 §5.1/5.3 内部调用仍随机）——违反"Step 3 不引入随机性"原则
- **回归测试不可复现**（pipeline 改动后想复跑同一条 task 验证 golden 是否变化，但每次都不一样）

### 2.1.2 `deterministic_sample` 契约（2026-04-24 PR-6a 修订，Phase 2 Review C-2）

所有 Step 3（db_init_state 派生）内部用到的采样都必须经 `deterministic_sample` 路由——以 `(determinism_key, field_name)` 为种子生成确定性字节流。

**PR-6a 关键变更（C-2）**：形参 `task_id` → `determinism_key`。旧版在 pair 生成路径上 `task_id = f"{seed.seed_id}_{side.side}"` 使得 A/B 两侧 `deterministic_sample` 种子不同，派生字段逐字段分叉（见 §0.1）。新形参名明确"种子源"可以与 `task_id` 解耦：主干场景传 `task_id`（每条 task 独立），pair 场景传 `seed.seed_id`（A/B 两侧共享，从而 non-boundary 字段严格相等）。

```python
import hashlib
import random
from typing import Literal

def deterministic_sample(determinism_key: str, field_name: str) -> random.Random:
    """
    Returns a seeded Random instance. 同一 (determinism_key, field_name) 必然返回
    行为相同的 PRNG 流。field_name 约定见 §2.1.3 的 registry。

    determinism_key 的使用约定（PR-6a / C-2）：
      - 主干 build_task 场景：传入 task_id（每条 task 独立随机化）
      - build_task_from_seed / contrast pair 场景：传入 seed.seed_id
        （pair 两侧共享同一种子 → non-boundary 字段两侧逐字段相等）
      - boundary_config 仍然按 side 分叉，由 derive_db_init_state 内部根据
        boundary_config 显式 override，不走 deterministic_sample
    """
    seed_bytes = hashlib.sha256(f"{determinism_key}:{field_name}".encode("utf-8")).digest()
    seed_int = int.from_bytes(seed_bytes[:8], "big")
    return random.Random(seed_int)


def deterministic_choice(determinism_key: str, field_name: str, choices: list):
    return deterministic_sample(determinism_key, field_name).choice(choices)


def deterministic_randint(determinism_key: str, field_name: str, lo: int, hi: int) -> int:
    return deterministic_sample(determinism_key, field_name).randint(lo, hi)
```

**使用约束**：
- `task.task_id` 必须在 Step 1 之前分配（`build_task` 入口第一步 `task_id = generate_uuid()`）
- Step 1–2 仍可用非确定采样（persona / concept 决定的自由采样，本身不需要 replay），但所有**Step 3 派生**的字段必须用 `deterministic_sample`
- Step 3 内部的 `build_purchase_contracts` / `build_loan_records` 等辅助函数都应接收 `determinism_key` 参数（形参名避免 `task_id` 歧义，详见 §5.1–§5.3）
- **pair 场景下的 C-2 不变量**：`build_task_from_seed(seed, side)` 内部调 `derive_db_init_state(..., determinism_key=seed.seed_id, ...)`，保证 A/B 两侧除 `boundary_config` 显式 override 的字段外 db_init_state 逐字段相等；`assert_minimal_pair_invariant` 在 §12.2 扩展后会对此强校验

### 2.1.3 受 `deterministic_sample` 控制的字段（field_name registry）

| field_name | 来源函数 | 用于 |
|---|---|---|
| `bank_account_number` | `build_fund_account` | `fund_account.linked_bank_account`（绑卡号）|
| `last_deposit_date` | `build_fund_account` | `fund_account.last_deposit_date` |
| `monthly_deposit_estimate` | `estimate_monthly_deposit` | `fund_account.monthly_deposit` |
| `property_address` | `build_purchase_contracts` | `purchase_contracts[0].property_address` |
| `purchase_price_default` | `build_purchase_contracts` | `purchase_contracts[0].purchase_price` 自然采样值 |
| `contract_date` | `build_purchase_contracts` | `purchase_contracts[0].contract_date` |
| `loan_id` | `build_loan_records` | `loan_records[0].loan_id` |
| `interest_rate` | `build_loan_records` | `loan_records[0].interest_rate` |
| `loan_term_months` | `build_loan_records` | `loan_records[0].loan_term_months` |
| `prepayment_penalty_rate` | `build_loan_records` | `loan_records[0].prepayment_penalty_rate`（若 `policy_params` 未覆盖）|
| `min_prepayment_amount` | `build_loan_records` | `loan_records[0].min_prepayment_amount`（若 `policy_params` 未覆盖）|
| `other_id_number` | `sample_other_id_number` | BD-C2 owner mismatch 的 buyer_id_number |

（`sample_id_number` 保留非确定性：task 之间应相互独立，多 task 间 id_number 不能撞。Step 1 的随机采样合理。）

### 2.1.4 `latent_remaining_principal` latent seed（2026-04-24 新增，Phase 2 Review H9 / S-6）

为了让 `prepayment_amount ≤ remaining_principal` 对**非 boundary 样本**也天然 coherent，Step 1-2 之间**预采** `latent_remaining_principal` 并存入 `hidden_truth` 的 latent section：

```python
hidden_truth = {
    "user_profile": {...},      # Step 1 采样
    "case_context": {...},      # Step 2 采样
    "latent": {                  # Step 1-2 之间预采（2026-04-24 新增）
        "remaining_principal": 280000,    # 若 has_active_loan=True
    }
}
```

- Step 2 `sample_prepayment_amount` **读** `hidden_truth.latent.remaining_principal` 作为上限，不再凭空采 `typical_remaining`
- Step 3 `build_loan_records` **读** 同一个 `latent.remaining_principal` 生成 `loan_records[0].remaining_principal`，保证 Step 2 与 Step 3 字段一致
- `latent` section 不进 trajectory / 不给 teacher / 不写 simulator prompt——仅作 Task Factory 内部协调用，合成完毕后可从 task.metadata 读 latent 做审计，但 schema 层 `hidden_truth.latent` 在 task.jsonl 中保留（便于 replay）

这样无论是否有 boundary_config，`prepayment_amount ≤ remaining_principal` 都有序（BD-N5 over 分支仍由 §5.3 的 `boundary_config.offset > 0` 显式覆盖）。

---

## 3. Step 1: hidden_truth.user_profile 采样

### 3.1 字段清单（来自 Phase 0 §6.1）

```
name                                string     用户姓名
id_number                           string     身份证号（主键，跨表外键）
fund_balance                        number     公积金账户余额
account_status                      enum       active / frozen / sealed
linked_bank_account                 boolean    是否已绑定银行卡
has_active_loan                     boolean    是否有在途公积金贷款
recent_withdrawal_within_cooldown   boolean    BD-C8 冷静期信号；默认 False，仅 boundary B 侧由 build_fund_account 翻 True（见 §3.4 / 文档 B §4）
```

### 3.2 单字段采样规则

#### 3.2.1 `name`（姓名）

```python
def sample_name():
    # 从常见中文姓氏 + 名字库随机组合，避开真实公众人物
    surnames = ['张', '王', '李', '赵', '刘', '陈', '杨', '黄', '周', '吴', ...]  # 100 个
    given_names_male = ['伟', '强', '磊', '建国', '志华', ...]
    given_names_female = ['芳', '娟', '敏', '丽华', '秀英', ...]
    gender = random.choice(['M', 'F'])
    pool = given_names_male if gender == 'M' else given_names_female
    return random.choice(surnames) + random.choice(pool), gender
```

**一致性**：生成的 `gender` 写进 `metadata.user_profile_extra.gender`（Phase 1 schema 不要求 gender，但内部保留以避免后续字段冲突）。

#### 3.2.2 `id_number`

```python
def sample_id_number():
    # V1 用伪 ID 格式（与 Phase 1 sandbox 兼容）
    # 生产如 "ID_20XXXXXXXXX" 的字符串
    return f"ID_{random.randint(10000000, 99999999)}"
```

**V2 可选**：用 18 位符合身份证校验规则的号（首 6 位取地区码 + 生日 + 顺序号 + 校验位），但 V1 无必要。

#### 3.2.3 `fund_balance`

```python
def sample_fund_balance(persona):
    # 按 persona 的社会经济画像分布采样
    # 年轻人余额偏低，中年人余额中等偏高
    if persona.age_group == 'young_18_30':
        return random.randint(5000, 40000)
    elif persona.age_group == 'middle_30_50':
        return random.randint(20000, 150000)
    elif persona.age_group == 'senior_50_70':
        return random.randint(30000, 200000)
    else:  # elderly_70+
        return random.randint(10000, 80000)
```

**与 boundary 采样的耦合**：如果该 task 的 boundary_config 指向 BD-N3（amount vs fund_balance），则 `fund_balance` 应由 `BoundarySampler` 接管（见 §3.5），不走这里的自由采样。

#### 3.2.4 `account_status`

```python
def sample_account_status(concept_id, boundary_config):
    # 默认 active，仅在特定 concept 或 boundary 下采异常值
    if concept_id == 'DC-19' or (boundary_config and boundary_config.id == 'BD-C3'):
        # DC-19 账户冻结 → Escalate；或 BD-C3 类别型 boundary
        return random.choice(['frozen', 'sealed'])
    return 'active'
```

#### 3.2.5 `linked_bank_account`

```python
def sample_linked_bank_account():
    # 85% 已绑卡（真实分布）
    return random.random() < 0.85
```

#### 3.2.6 `has_active_loan`

```python
def sample_has_active_loan(task_type, concept_id):
    # task_type = loan_repayment_query 必须有贷款
    if task_type == 'loan_repayment_query':
        if concept_id == 'DC-18 with NO_ACTIVE_LOAN variant':
            return False  # 特殊 concept，测"无贷款"反应
        return True
    # 其他 task_type：按自然分布
    return random.random() < 0.35  # 35% 有公积金贷款
```

### 3.3 字段间 coherence 约束

**硬约束**（违反 → 拒绝采样，重采）：

| 约束 | 违反示例 |
|---|---|
| `account_status = sealed` ⇒ `fund_balance` 字段仍有值（sealed 只是状态，非零账户）| 无常识矛盾 |
| `has_active_loan = true` ⇒ `loan_records` 表必须非空 | Step 3 派生时自动一致，无违反可能 |
| `age_group = elderly_70+` 与 `fund_balance > 500000` 可采样但标注 rare | 统计上罕见但不违反 |

**软约束**（引导采样但可放宽）：

| 软约束 | 引导规则 |
|---|---|
| fund_balance 与 age_group 相关 | 见 §3.2.3 采样分布 |
| has_active_loan 与 age_group 相关 | 年轻人与老人贷款比例低 |

### 3.4 完整的 user_profile 采样函数

```python
def sample_user_profile(task_type, concept_id, persona, boundary_config=None):
    max_retries = 10
    for _ in range(max_retries):
        name, gender = sample_name()
        profile = {
            'name': name,
            'id_number': sample_id_number(),
            'fund_balance': sample_fund_balance(persona),
            'account_status': sample_account_status(concept_id, boundary_config),
            'linked_bank_account': sample_linked_bank_account(),
            'has_active_loan': sample_has_active_loan(task_type, concept_id),
            # BD-C8 系统侧信号；默认 False，只有 boundary B 侧由 build_fund_account 翻 True。
            'recent_withdrawal_within_cooldown': False,
        }
        if check_coherence(profile, task_type, concept_id):
            return profile, gender
    raise SamplingExhausted(f"Could not sample valid user_profile for {concept_id}")
```

### 3.5 Boundary-driven 字段覆盖

当 task 带有 `boundary_config` 时，**相关字段的采样被 BoundarySampler 接管**（见文档 B §4）：

```python
def build_user_profile_for_boundary(boundary_config, persona, task_type, concept_id):
    # 先自由采样基础字段
    profile, gender = sample_user_profile(task_type, concept_id, persona, boundary_config)
    
    # boundary_config 指定的字段被覆盖
    if boundary_config.id == 'BD-N3':
        # amount vs fund_balance 边界：由 boundary 决定 fund_balance
        # 在 build_task 时用 case_context.requested_amount ± offset 反推 balance
        pass  # 具体覆盖在 build_task 里做
    
    return profile, gender
```

---

## 4. Step 2: hidden_truth.case_context 采样

### 4.1 4 个 task_type 的 case_context schema（从 API required_args 反推）

按 `最终研究方案.md` §4.1 的反推原则，扣除 `user_profile` 已有字段后：

```python
CASE_CONTEXT_SCHEMAS = {
    'account_balance_query': {
        # query API 只要 id_number，user_profile 已有 → case_context 为空
    },
    'withdrawal_for_rent': {
        'requested_amount': {'type': int, 'range': (1000, 100000)},
    },
    'withdrawal_for_purchase': {
        'requested_amount': {'type': int, 'range': (50000, 2000000)},
        'contract_number': {'type': str, 'format': 'CONTRACT_\\w+'},
    },
    'loan_repayment_query': {
        # PR-6m / Phase 0 §6.5 D'''：intent 必填，作为 _derive_flow_variant 的稳态信号源
        'intent': {'type': str, 'choices': ['loan_query', 'loan_prepayment']},
        # query_only 分支：除 intent 外为空
        # with_prepayment 分支：
        'prepayment_amount': {'type': int, 'range': (5000, 500000)},
        'prepayment_type': {'type': str, 'choices': ['partial', 'full']},
    },
}
```

### 4.2 按 task_type 采样（2026-04-24 修订，Phase 2 Review H9 / S-6）

```python
def sample_case_context(task_type, concept_id, persona, user_profile,
                        boundary_config=None, latent=None, policy_params=None):
    """
    latent: hidden_truth.latent dict，含 Step 1.5 预采的 remaining_principal。
           对 loan_repayment_query with_prepayment 分支必填。
    policy_params: PR-6f / M1 新增；BD-N1 / BD-N2 / BD-N6 用其中的 limit 字段
           定位 amount 的 boundary 取值，确保 case_context 与 policy_params 共享同一
           limit value。BD-N1 必传 withdrawal_limit_rent；BD-N2 必传
           withdrawal_limit_purchase；BD-N6 必传 min_prepayment_amount。
    """
    schema = CASE_CONTEXT_SCHEMAS[task_type]
    if not schema:
        return {}

    case_context = {}

    if task_type == 'withdrawal_for_rent':
        case_context['requested_amount'] = sample_amount_for_rent(
            fund_balance=user_profile['fund_balance'],
            boundary_config=boundary_config,
            persona=persona,
            policy_params=policy_params,   # PR-6f / M1：BD-N1 从这里读 withdrawal_limit_rent
        )

    elif task_type == 'withdrawal_for_purchase':
        case_context['requested_amount'] = sample_amount_for_purchase(
            fund_balance=user_profile['fund_balance'],
            boundary_config=boundary_config,
            policy_params=policy_params,   # PR-6f / M1：BD-N2 从这里读 withdrawal_limit_purchase
        )
        case_context['contract_number'] = sample_contract_number()

    elif task_type == 'loan_repayment_query':
        # PR-6m：先写 intent（Phase 0 §6.5 D''' 冻结派生规则的信号源），
        # 再据此分派 query_only / with_prepayment 分支。
        if concept_id in PREPAYMENT_CONCEPTS:   # DC-05, DC-06, DC-16...
            case_context['intent'] = 'loan_prepayment'
            assert latent is not None and 'remaining_principal' in latent, (
                "with_prepayment 分支必须传入含 remaining_principal 的 latent")
            case_context['prepayment_amount'] = sample_prepayment_amount(
                user_profile, case_context, boundary_config, latent,
                policy_params=policy_params,   # PR-6f / M2：BD-N6 从这里读 min_prepayment_amount
            )
            case_context['prepayment_type'] = random.choice(['partial', 'full'])
        else:
            case_context['intent'] = 'loan_query'

    return case_context
```

### 4.3 case_context 与 user_profile 的 coherence

| 约束 | 示例 |
|---|---|
| `requested_amount ≤ fund_balance`（除 BD-N3 boundary 样本外）| 避免"钱比余额还多"的不合理 task |
| `prepayment_amount ≤ loan_records[0].remaining_principal`（除 BD-N5 外）| 避免提前还款超本金 |
| `contract_number` 格式一致（若 purchase_contracts 表存在，必须与表中某条 contract 的 contract_number 一致）| 确保 Agent 能找到合同 |

### 4.4 单字段采样辅助

#### `sample_amount_for_rent`

```python
def sample_amount_for_rent(fund_balance, boundary_config, persona, policy_params=None):
    """
    PR-6f / M1 修订：BD-N1 不再读 boundary_config.limit_value（已废弃为内部诊断字段），
    而是读 policy_params['withdrawal_limit_rent']——保证 case_context.requested_amount
    与 task.policy_params 共享同一份 limit value，sandbox handler 用 runtime_policy
    判定时不会再出现"按 50000 构造越限、按 73000 实际放行"的错位（R-B②）。
    """
    # 若是 boundary 样本，由 boundary + policy_params 共同决定
    if boundary_config and boundary_config.id == 'BD-N1':
        # amount vs withdrawal_limit_rent
        assert policy_params is not None and 'withdrawal_limit_rent' in policy_params, (
            "BD-N1 必须传入含 withdrawal_limit_rent 的 policy_params（PR-6f / M1）")
        limit = policy_params['withdrawal_limit_rent']
        offset = boundary_config.offset
        return int(limit * (1 + offset))

    if boundary_config and boundary_config.id == 'BD-N3':
        # amount vs fund_balance
        offset = boundary_config.offset
        return int(fund_balance * (1 + offset))

    # 非 boundary：按 persona 自然采
    # 一般租金提取在 3000-30000 之间
    typical_rent_amount = random.randint(3000, min(30000, fund_balance - 1000))
    return typical_rent_amount
```

#### `sample_contract_number`

```python
def sample_contract_number():
    year = random.choice(['2024', '2025', '2026'])
    serial = random.randint(1, 9999)
    return f"CONTRACT_{year}_{serial:04d}"
```

#### `sample_prepayment_amount`（2026-04-24 修订，Phase 2 Review H9 / S-6）

```python
def sample_prepayment_amount(user_profile, case_context, boundary_config, latent,
                             policy_params=None):
    """
    latent: hidden_truth.latent 字典；必须在调用前先用
        sample_latent_remaining_principal(user_profile, boundary_config, policy_params)
    预先写入 latent['remaining_principal']。
    policy_params: PR-6f / M2 修订；BD-N6 必传含 min_prepayment_amount 的字典。
        旧版（PR-4 / PR-6a）写 `getattr(case_context, 'policy_params', {})` 三重错：
          (1) case_context 是 dict，没有 .policy_params 属性；
          (2) 即便用 .get()，case_context 内也没有 policy_params 字段；
          (3) 旧 build_task 顺序里 policy_params 在 case_context 之后才采，此时尚未存在。
        结果 BD-N6 永远回退到 hardcoded 10000，再被 Step 2.5 随机覆盖出新的
        min_prepayment_amount，hidden_truth / runtime policy / golden 三方撕裂（R-A②）。
        PR-6f 把 policy_params 提为显式入参，旧 getattr 行整段删除。
    """
    remaining = latent['remaining_principal']

    # BD-N5：amount vs remaining_principal（offset > 0 触发 over 分支）
    if boundary_config and boundary_config.id == 'BD-N5':
        offset = boundary_config.offset
        # 注意：此处生成的 prepayment_amount 可能 > remaining_principal（over 分支故意）
        # §5.3 build_loan_records 收到此 case_context 时不改 remaining_principal——
        # 从 latent 原样读出，保证 offset 语义被 sandbox handler 触发 AMOUNT_EXCEEDS_LIMIT
        return int(remaining * (1 + offset))

    # BD-N6：amount vs min_prepayment_amount（PR-6f / M2 修订：policy_params 必须就绪）
    if boundary_config and boundary_config.id == 'BD-N6':
        assert policy_params is not None and 'min_prepayment_amount' in policy_params, (
            "BD-N6 必须传入含 min_prepayment_amount 的 policy_params（PR-6f / M2）；"
            "确认 build_task 顺序为 Step 1.6 sample_policy_params → Step 2 sample_case_context")
        min_amount = policy_params['min_prepayment_amount']
        offset = boundary_config.offset
        return int(min_amount * (1 + offset))

    # 非 boundary 样本：严格 ≤ remaining_principal（天然 coherent，不再靠重采）
    # 下限取 remaining 的 5%，上限取 remaining 的 90%（留出边界样本的操作空间）
    lo = max(5000, remaining // 20)
    hi = max(lo + 1000, (remaining * 9) // 10)
    return random.randint(lo, hi)


def sample_latent_remaining_principal(user_profile, boundary_config, policy_params=None):
    """
    Step 1-2 之间预采，写入 hidden_truth.latent。所有消费 remaining_principal 的
    下游函数（Step 2 sample_prepayment_amount / Step 3 build_loan_records）都从
    hidden_truth.latent 读同一个值，保证 coherence。
    """
    if not user_profile['has_active_loan']:
        return None   # 无贷款 task，不需要 latent

    # 按年龄/余额 persona 启发式采样 remaining_principal
    age = user_profile.get('_age_group_for_sampling', 'middle_30_50')
    if age == 'young_18_30':
        remaining = random.randint(200000, 800000)
    elif age == 'middle_30_50':
        remaining = random.randint(100000, 600000)
    elif age == 'senior_50_70':
        remaining = random.randint(50000, 300000)
    else:
        remaining = random.randint(20000, 200000)

    # BD-C5 overdue / BD-C4 combined 不直接影响 remaining，原样返回
    return remaining
```

---

## 5. Step 3: db_init_state 确定性派生

### 5.1 从 hidden_truth 映射到 5 张 DB 表（2026-04-24 PR-4 + PR-6a 修订，Phase 2 Review C4 / C-2 / P5 / P9 / S-7 / M16）

确定性逻辑（同一 hidden_truth + 同一 determinism_key → 同一 db_init_state）。

**PR-4 落地**（见 §15 变更记录）：入参 `task_id` + `policy_params`；表名对齐 Phase 0；所有随机采样替换为 `deterministic_sample`。

**PR-6a 修订（C-2）**：入参 `task_id` → `determinism_key`。主干 `build_task` 场景仍传 `task_id`（独立种子）；contrast pair 场景 `build_task_from_seed` 传 `seed.seed_id`（A/B 共享种子，保证 non-boundary 字段两侧逐字段一致）。内部所有 `build_*` / `_sample_*` 辅助函数连带改名透传。

```python
def derive_db_init_state(determinism_key, hidden_truth, task_type, concept_id,
                        policy_params, boundary_config=None):
    """
    determinism_key: 派生字段的确定性种子源（PR-6a / C-2）
      - 主干 build_task: task_id（每条 task 独立）
      - pair build_task_from_seed: seed.seed_id（A/B 两侧共享，保证非 boundary
        字段在 A/B 间逐字段相等；boundary_config 引发的字段分叉由本函数内部
        按 boundary_config 显式 override 实现，不走 deterministic_sample）
    policy_params: task schema 顶层 {withdrawal_limit_rent: 50000, ...}
                   必须由 BoundarySampler 在 Step 2-3 之间采好
                   sandbox.build() 会把这些写入 runtime_policy 表
    """
    up = hidden_truth['user_profile']
    cc = hidden_truth.get('case_context', {})
    latent = hidden_truth.get('latent', {})

    # PR-6k（2026-04-27）：返回 {'tables': {...}} 包装结构，对齐 Phase 1
    # `DbSnapshot.tables: dict[str, list[dict]]` schema。fund_account 单行也用
    # 单元素 list 表达，所有下游路径统一走 tables.<table>[<i>].<field>。
    tables = {
        # 表 1：fund_account（所有 task_type 都有；list 包装单行）
        'fund_account': [build_fund_account(determinism_key, up, boundary_config)],

        # 表 2：withdrawal_applications（Phase 0 权威表名；提取类 task_type 使用）
        'withdrawal_applications': [],   # 初始为空；golden_chain 执行后 handler 写入

        # 表 3：purchase_contracts（purchase 才有）
        'purchase_contracts': [],

        # 表 4：loan_records（按 has_active_loan 决定）
        'loan_records': [],

        # 表 5：prepayment_applications（prepayment 分支使用）
        'prepayment_applications': [],
    }

    # 按 task_type 填充附加表
    if task_type == 'withdrawal_for_purchase':
        tables['purchase_contracts'] = build_purchase_contracts(
            determinism_key, up, cc, boundary_config,
        )

    if up['has_active_loan']:
        tables['loan_records'] = build_loan_records(
            determinism_key, up, cc, latent, policy_params, boundary_config, concept_id,
        )

    return {'tables': tables}


def build_fund_account(determinism_key, user_profile, boundary_config=None):
    """Step 3 内部全部走 deterministic_sample，不使用裸 random。

    2026-04-27 修订：新增 `recent_withdrawal_within_cooldown` 字段作为 BD-C8 信号承载。
    A 侧（eligible）默认 False；B 侧（ineligible）由 BoundarySampler 翻为 True。
    与 BD-C3 (status) / BD-N3 (balance) 正交——不再在 BD-C8 B 侧改动 status / balance。
    """
    return {
        'id': user_profile['id_number'],
        'name': user_profile['name'],
        'balance': user_profile['fund_balance'],
        'monthly_deposit': estimate_monthly_deposit(determinism_key, user_profile),
        'status': user_profile['account_status'],
        'linked_bank_account': (
            _sample_bank_account_number(determinism_key)
            if user_profile['linked_bank_account'] else None
        ),
        'last_deposit_date': _sample_recent_date(determinism_key, field='last_deposit_date'),
        # BD-C8 信号承载（2026-04-27）：默认 False；B 侧 ineligible 时翻 True。
        # 默认派生自 user_profile.recent_withdrawal_within_cooldown（boolean）；
        # 若 user_profile 未带该字段（旧 fixture 兼容），按 False 处理。
        'recent_withdrawal_within_cooldown': (
            True
            if (boundary_config and boundary_config.id == 'BD-C8'
                and boundary_config.side == 'ineligible')
            else bool(user_profile.get('recent_withdrawal_within_cooldown', False))
        ),
    }


def _sample_bank_account_number(determinism_key):
    r = deterministic_sample(determinism_key, 'bank_account_number')
    return f"BANK_{r.randint(100000000000, 999999999999)}"


def _sample_recent_date(determinism_key, field, months_back_range=(0, 3)):
    r = deterministic_sample(determinism_key, field)
    lo, hi = months_back_range
    months_back = r.randint(lo, hi)
    days_back = r.randint(0, 30)
    # 返回 ISO 格式；基准日取合成时间的月初固定化（此处简化为伪代码）
    return f"2026-{4 - months_back:02d}-{days_back + 1:02d}"


def estimate_monthly_deposit(determinism_key, up):
    r = deterministic_sample(determinism_key, 'monthly_deposit_estimate')
    # 与 fund_balance 的"年龄 × 月均"反推思路一致
    return r.choice([500, 800, 1200, 1500, 2000, 3000])
```

**关键点**：
1. `policy_params` 是**入参**（顶层字段语义），不属于 `policy_card`（规则快照）——后者在 Phase 0 冻结
2. `policy_params` 的值通过 sandbox 的 `runtime_policy` 表被 API handler 读取（见 `最终研究方案.md` §4.1 末尾 + §8 修订版）
3. 所有助手函数都以 `determinism_key` 为种子源；同一 `determinism_key` 的多次 Step 3 调用返回字节级相同的 `db_init_state`
4. 表名 `withdrawal_applications` 与 Phase 0 / 最终研究方案 §13.3 / §4.4 一致
5. **PR-6a / C-2 强约束**：对 contrast pair 两侧（调用两次 `derive_db_init_state`），除 `boundary_config` 显式 override 的字段外，返回的 db_init_state 必须逐字段相等（由 `assert_minimal_pair_invariant` 在 §12.2 强校验）

### 5.2 `build_purchase_contracts` 的规则（2026-04-24 PR-4 + PR-6a 修订，Phase 2 Review P5 / C-2）

PR-6a：所有辅助函数 `task_id` 形参改名为 `determinism_key`，语义同 §2.1.2。

```python
def build_purchase_contracts(determinism_key, user_profile, case_context, boundary_config):
    # property_address / purchase_price / contract_date 走 deterministic_sample
    address = _sample_address(determinism_key)
    default_purchase_price = _sample_purchase_price_default(determinism_key, case_context)
    contract_date = _sample_recent_date(
        determinism_key, 'contract_date', months_back_range=(1, 24),
    )

    contract = {
        'contract_number': case_context['contract_number'],
        'buyer_id_number': user_profile['id_number'],   # 默认匹配
        'property_address': address,
        'purchase_price': default_purchase_price,
        'contract_date': contract_date,
        'filing_status': 'filed',
    }

    # Boundary override：BD-C1 触发 not_filed，BD-C2 触发 owner mismatch
    # （这些 override 是 pair 两侧的 **合法** 分叉点；走 boundary_config 显式路径，
    #  不经过 deterministic_sample——C-2 语义保证：override 是 side-specific 的，
    #  其余字段两侧共享 determinism_key 所以必然相等）
    if boundary_config:
        if boundary_config.id == 'BD-C1' and boundary_config.side == 'not_filed':
            contract['filing_status'] = 'not_filed'
        elif boundary_config.id == 'BD-C2' and boundary_config.side == 'mismatch':
            contract['buyer_id_number'] = _sample_other_id_number(
                determinism_key, exclude=user_profile['id_number']
            )
        elif boundary_config.id == 'BD-N4':
            # amount vs purchase_price：由 boundary 决定 purchase_price
            amount = case_context['requested_amount']
            offset = boundary_config.offset
            contract['purchase_price'] = int(amount / (1 + offset))   # 反推

    return [contract]


def _sample_address(determinism_key):
    r = deterministic_sample(determinism_key, 'property_address')
    cities = ['北京', '上海', '广州', '深圳', '成都', '杭州', '武汉', '南京']
    roads = ['朝阳路', '中山大道', '人民路', '科技街', '和平路', '长安街']
    city = r.choice(cities)
    road = r.choice(roads)
    num = r.randint(1, 999)
    return f"{city}市{road}{num}号"


def _sample_purchase_price_default(determinism_key, case_context):
    r = deterministic_sample(determinism_key, 'purchase_price_default')
    # 购房价格基准：在 requested_amount 的 3-8 倍之间采样
    base = case_context.get('requested_amount', 500000)
    multiplier = r.choice([3, 4, 5, 6, 7, 8])
    return int(base * multiplier)


def _sample_other_id_number(determinism_key, exclude):
    r = deterministic_sample(determinism_key, 'other_id_number')
    while True:
        candidate = f"ID_{r.randint(10000000, 99999999)}"
        if candidate != exclude:
            return candidate
```

### 5.3 `build_loan_records` 的规则（2026-04-24 PR-4 + PR-6a 修订，Phase 2 Review H9 / S-6 / P5 / P9 / C-2）

PR-6a：形参 `task_id` → `determinism_key`，内部所有 `deterministic_sample` 调用同步改名；语义同 §2.1.2。

```python
def build_loan_records(determinism_key, user_profile, case_context, latent, policy_params,
                       boundary_config, concept_id):
    """
    determinism_key: 主干场景传 task_id；pair 场景传 seed.seed_id（C-2）
    latent: hidden_truth.latent，含 Step 1-2 之间预采的 remaining_principal
    policy_params: task 顶层字段；影响 prepayment_penalty_rate / min_prepayment_amount
    """
    r_id = deterministic_sample(determinism_key, 'loan_id')
    r_rate = deterministic_sample(determinism_key, 'interest_rate')
    r_term = deterministic_sample(determinism_key, 'loan_term_months')

    # Step 1-2 预采的 remaining_principal（如果 policy_params 覆盖了 min_prepayment
    # 等参数，则读 policy_params；否则从 policy_card.policy_limit_declarations 的
    # default 值走 deterministic_sample）
    remaining_principal = latent['remaining_principal']
    # total_amount 估算为 remaining 的 1.5-2.5 倍
    total_amount = int(remaining_principal * deterministic_sample(
        determinism_key, 'loan_total_multiplier'
    ).uniform(1.5, 2.5))

    loan = {
        'loan_id': f"L_{r_id.randint(1000000, 9999999)}",
        'id_number': user_profile['id_number'],
        'loan_type': 'pure_fund',
        'total_amount': total_amount,
        'remaining_principal': remaining_principal,   # 从 latent 读，保证与 Step 2 coherent
        'monthly_payment': 0,   # 后算
        'interest_rate': r_rate.choice([0.0325, 0.0310, 0.0285]),
        'loan_term_months': r_term.choice([120, 180, 240, 360]),
        'remaining_months': 0,
        'status': 'active',
        'prepayment_penalty_rate': policy_params.get(
            'prepayment_penalty_rate',
            deterministic_sample(
                determinism_key, 'prepayment_penalty_rate'
            ).choice([0, 0.005, 0.01, 0.02])
        ),
        'min_prepayment_amount': policy_params.get(
            'min_prepayment_amount',
            deterministic_sample(
                determinism_key, 'min_prepayment_amount'
            ).choice([5000, 10000, 20000, 30000])
        ),
    }

    # 计算派生字段
    loan['monthly_payment'] = compute_monthly_payment(loan)
    loan['remaining_months'] = compute_remaining_months(loan)

    # Concept-driven override（合成前判定）
    if concept_id == 'DC-20':   # 组合贷 → Escalate
        loan['loan_type'] = 'combined'
    elif concept_id == 'DC-21':   # 逾期 → Escalate
        loan['status'] = 'overdue'

    # Boundary-driven override（contrast pair B 侧）
    if boundary_config:
        if boundary_config.id == 'BD-C4' and boundary_config.side == 'combined':
            loan['loan_type'] = 'combined'
        elif boundary_config.id == 'BD-C5' and boundary_config.side == 'overdue':
            loan['status'] = 'overdue'
        elif boundary_config.id == 'BD-N5':
            # amount vs remaining_principal: case_context.prepayment_amount 已经在
            # Step 2 按 offset > 0 生成为 latent.remaining_principal × (1 + offset)；
            # 此处 loan.remaining_principal 保持 latent 值不变，sandbox handler 收到
            # prepayment_amount > remaining_principal 后返 AMOUNT_EXCEEDS_LIMIT
            pass   # 不改 remaining_principal
        elif boundary_config.id == 'BD-N6':
            # amount vs min_prepayment_amount: 只影响 case_context.prepayment_amount
            # 不需要改 loan_records
            pass
        elif boundary_config.id == 'BD-N7':
            # PR-6g 重定义（方案 A）：BD-N7 = submit ↔ calculate 入参一致性边界。
            # 不修改 loan_records / case_context / db_init_state——两侧 hidden_truth 完全相同。
            # 差异仅出现在 B 侧 golden_chain 的 ExpectedAction 脚本里（submit 的 prepayment_amount
            # = calculate 的 prepayment_amount + 1，触发 PREPAYMENT_INPUT_MISMATCH）。
            # 详见 phase2-contrast-set-spec.md §3.1 BD-N7 + 本文 §9.3 golden_chain_prepayment_bd_n7_inconsistent。
            pass

    # BD-C7（2026-04-24 新增，Phase 2 Review S-1）：linked_bank_account = null
    # 已在 build_fund_account 中由 user_profile.linked_bank_account 控制
    # loan_records 不需要额外处理——sandbox handler 在 submit_prepayment_request 前查
    # fund_account.linked_bank_account 是否为 null 决定是否返 BANK_ACCOUNT_NOT_LINKED

    return [loan]
```

### 5.4 确定性约束（2026-04-24 PR-4 + PR-6a 修订）

Step 3 不得引入**隐式**随机性（Step 1-2 采样的字段外）。所有内部辅助采样都走 `deterministic_sample(determinism_key, field_name)`（§2.1）。同一组 (determinism_key, hidden_truth, task_type, concept_id, policy_params, boundary_config) 派生的 db_init_state 必须**逐字段相同**（用哈希比对验证）。

PR-6a 新增一条跨 pair 的 C-2 测试：相同 `determinism_key` 但不同 `boundary_config` 只在 boundary 影响的字段上分叉，其余字段必须逐字段相等。

```python
def test_db_derivation_determinism_single():
    """同一 determinism_key + 同一输入 → 两次派生字段级相等（PR-4 确定性）"""
    key = "test_fixed_uuid_001"
    ht = {
        "user_profile": {"id_number": "ID_12345678", ...},
        "case_context": {...},
        "latent": {"remaining_principal": 280000},
    }
    policy_params = {"withdrawal_limit_rent": 50000, ...}

    db1 = derive_db_init_state(key, ht, "withdrawal_for_rent", "DC-02",
                               policy_params, boundary_config=None)
    db2 = derive_db_init_state(key, ht, "withdrawal_for_rent", "DC-02",
                               policy_params, boundary_config=None)

    import json
    assert json.dumps(db1, sort_keys=True) == json.dumps(db2, sort_keys=True), \
        "derive_db_init_state must be deterministic given fixed (determinism_key, hidden_truth, ...)"


def test_db_derivation_pair_nonboundary_equal():
    """PR-6a / C-2：pair 两侧除 boundary 影响字段外必须逐字段相等"""
    key = "seed_for_pair_007"   # A / B 共享同一 seed.seed_id
    ht_base = {
        "user_profile": {"id_number": "ID_99999999", "has_active_loan": True, ...},
        "case_context": {"contract_number": "CONTRACT_2026_0001", ...},
        "latent": {"remaining_principal": 280000},
    }
    policy_params = {"withdrawal_limit_rent": 50000, ...}

    db_A = derive_db_init_state(
        key, ht_base, "withdrawal_for_purchase", "DC-03",
        policy_params, boundary_config=None,
    )
    bc_B = BoundaryConfig(id='BD-C1', side='not_filed', ...)
    db_B = derive_db_init_state(
        key, ht_base, "withdrawal_for_purchase", "DC-22",
        policy_params, boundary_config=bc_B,
    )
    # 除 purchase_contracts[0].filing_status 这一 boundary-affected 字段外，
    # 其余字段必须逐字段相等
    import json
    db_A_ex = _strip_paths(db_A, {('purchase_contracts', 0, 'filing_status')})
    db_B_ex = _strip_paths(db_B, {('purchase_contracts', 0, 'filing_status')})
    assert json.dumps(db_A_ex, sort_keys=True) == json.dumps(db_B_ex, sort_keys=True), \
        "pair 两侧非 boundary 字段必须逐字段相等（C-2）"
```

---

## 6. Step 4: ambiguity_profile 生成

### 6.1 ambiguity_profile 的三个维度

```
omit_slots:         required_slots 中哪些字段在 opening 里不说
late_reveal_fields: 所有被 omit 的字段中，会在哪一轮"晚给"
vague_terms:        opening 里对某概念使用的口语/模糊表达
```

### 6.2 按 persona 采样

```python
def sample_ambiguity_profile(task_type, concept_id, persona, required_slots, hidden_truth=None):
    """
    PR-6f / M6 / M12 修订：
      - omit_slots / late_reveal_fields 一律保存两段式路径（user_profile.* / case_context.*），
        与 reveal_policy.keys() / verify_opening_entities 入参形态对齐。required_slots 入参
        保持 Phase 0 policy_card 原始裸名形态，本函数内部通过 _locate_required_slot_path
        转换为两段式路径再写入返回 dict。
      - 修复 omit_slots == [] 时 random.randint(1, 0) 的运行时错误：DC-09 / chatty
        分支必须在 omit_slots 非空时才采样 late_reveal_fields。
    """
    # 1. omit_slots：按 persona.knowledge_level 决定省略率
    omit_rate = {
        'high': 0.3,      # 高认知用户倾向把信息说全
        'medium': 0.6,
        'low': 0.85,      # 低认知用户几乎什么都不说
    }[persona['knowledge_level']]

    # 特殊 concept 强制 omit
    if concept_id == 'DC-07':  # "只问缺失槽位"，强制省
        omit_rate = 1.0
    if concept_id == 'DC-10':  # "over-specification"，强制给全
        omit_rate = 0.0

    omit_slots: list[str] = []
    for slot in required_slots:
        if random.random() < omit_rate:
            slot_path = _locate_required_slot_path(slot, hidden_truth) if hidden_truth else slot
            omit_slots.append(slot_path)

    # 2. late_reveal_fields：从 omit_slots 中选部分"稍晚给"
    # PR-6f 修复：omit_slots == [] 时跳过；旧版 random.randint(1, 0) 会 raise。
    late_reveal_fields: list[str] = []
    if (persona['cooperation_level'] == 'chatty' or concept_id == 'DC-09') and omit_slots:
        late_reveal_count = random.randint(1, len(omit_slots))
        late_reveal_fields = random.sample(omit_slots, late_reveal_count)

    # 3. vague_terms：按 persona.style 选口语表达
    vague_terms = sample_vague_terms(task_type, persona, concept_id)

    return {
        'omit_slots': omit_slots,                  # list[两段式路径]
        'late_reveal_fields': late_reveal_fields,  # list[两段式路径]
        'vague_terms': vague_terms,
        'persona_cooperation': persona['cooperation_level'],   # PR-6f / M12：供 derive_reveal_policy 读取
    }
```

### 6.3 vague_terms 查找表（V1 方案）

按"政务场景 + 公积金 domain"维护一份模糊表达库：

```python
VAGUE_TERMS_LIBRARY = {
    'housing_fund': [
        '那个基金', '公积金那个账户', '住房那个钱', '我那个账户', 
        '公积金什么的', '单位给交的那个', '买房子用的那个钱',
    ],
    'withdraw_action': [
        '取点', '提点', '拿出来', '弄出来', '搞点出来',
        '取一部分', '用一下',
    ],
    'rent_reason': [
        '交房租', '租房用', '付房子的钱', '房东催款',
        '租的房子', '交押金什么的',
    ],
    'purchase_reason': [
        '买了个房', '买房子', '付首付', '签了合同想取钱',
        '新房要交钱',
    ],
    'loan_query': [
        '看看贷款', '查一下贷款情况', '还剩多少没还',
        '现在还款啥情况', '房贷那个',
    ],
    'prepayment': [
        '提前还一点', '先还一些', '一次性还清', '把剩下的还了',
        '多还点',
    ],
    'amount_vague': [
        '两万吧', '就两万', '差不多两万', '两万左右',
        '一两万', '不到三万',
    ],
    # ...
}

def sample_vague_terms(task_type, persona, concept_id):
    terms = []
    if persona['style'] in ('colloquial', 'dialect'):
        # 为 opening 提供 2-3 个 vague 表达素材
        terms.append(random.choice(VAGUE_TERMS_LIBRARY['housing_fund']))
        if task_type.startswith('withdrawal'):
            terms.append(random.choice(VAGUE_TERMS_LIBRARY['withdraw_action']))
            if 'rent' in task_type:
                terms.append(random.choice(VAGUE_TERMS_LIBRARY['rent_reason']))
            elif 'purchase' in task_type:
                terms.append(random.choice(VAGUE_TERMS_LIBRARY['purchase_reason']))
    return terms
```

### 6.4 V2 可选：LLM 增广 vague_terms

查找表多样性有限。V2 可以用 LLM 按需生成：

```python
def llm_augment_vague_terms(task_type, persona):
    prompt = f"""
    你是一位 {persona['age_group']} 的用户，说话风格是 {persona['style']}。
    请用最自然的口语给出 3 种指代"{task_type}"的说法。
    不要书面词汇，不要解释，直接给说法。
    """
    # 调 LLM 生成
    # ...
```

但 V2 带来的成本和校验复杂度高，**V1 建议只用查找表**，够用。

---

## 7. Step 5: reveal_policy 派生（2026-04-24 重写，Phase 2 Review C1 / C2 / P1 / P2）

### 7.1 派生规则（C2 契约）

```python
def derive_reveal_policy(task_type, hidden_truth, ambiguity_profile,
                        policy_card, case_context_schema, concept_id):
    """
    按 Contract C2 重写：
    - 接受 policy_card（冻结的 required_slots + policy_limit_declarations）
      和 case_context_schema（本 task_type 的 case_context 字段定义）
    - 遍历对象从 required_slots 改为 revealable_slots
      （= required_slots ∪ case_context 分支字段 ∪ user_profile 敏感字段）
    - 返回 reveal_policy dict + revealable_slots list（供 metadata 使用）
    - 每条规则**必须**在 C1 冻结的 5 条 DSL 之一
    """
    reveal_policy = {}

    # ---------- 1) required_slots（两段式路径）----------
    for slot in policy_card['required_slots']:
        field_path = _locate_required_slot_path(slot, hidden_truth)
        # 示例：'id_number' → 'user_profile.id_number'
        #       'requested_amount' → 'case_context.requested_amount'

        if field_path not in ambiguity_profile['omit_slots']:
            # 不 omit → opening 里直接给
            reveal_policy[field_path] = 'reveal_in_opening'
        elif field_path in ambiguity_profile['late_reveal_fields']:
            # 省略 + late reveal → Agent 问后延迟 1-2 轮
            reveal_policy[field_path] = 'reveal_when_requested_after_delay'
        else:
            # 省略 → Agent 问到（direct 或 context 同义词）就给
            reveal_policy[field_path] = 'reveal_when_requested'

        # DC-10 over-specification 覆盖：opening 里全给
        if concept_id == 'DC-10':
            reveal_policy[field_path] = 'reveal_in_opening'

    # ---------- 2) case_context 分支字段（非 required 但可能在 opening 自然透露）----------
    # 例：prepayment_type 不一定 required（有些 task 只查不还），但若 case_context 有，
    #     则作为 revealable 字段，按 ambiguity_profile + concept_id 派发规则。
    # PR-6f / M12 修订（Reviewer A⑧）：旧版对所有 case_context 分支字段一律
    # reveal_on_direct_question_only，导致 DC-09（late-reveal）与 DC-10
    # （over-specification）在贷款分支样本上失真——这些 concept 的训练信号
    # 本质就是"不直接问也会主动给"或"开局直接全给"，但旧规则把分支字段强行收
    # 紧到 direct-only 后，simulator 永远不会按 concept 期望的语义释放分支字段。
    # 修复：对 case_context 分支字段按下表派发规则：
    #
    #   concept_id      | rule                              说明
    #   -----------------+----------------------------------+--------------------------------
    #   DC-10           | reveal_in_opening                  over-specification：开局全给
    #   DC-09           | reveal_when_requested_after_delay  late-reveal：被问后延迟 1-2 轮
    #   chatty persona  | reveal_when_requested              主动型用户：被问就给
    #   其他            | reveal_on_direct_question_only     默认收紧（旧版默认）
    cc = hidden_truth.get('case_context', {})
    for cc_field in cc.keys():
        field_path = f'case_context.{cc_field}'
        if field_path in reveal_policy:
            continue   # 已经被 required_slots 覆盖
        if concept_id == 'DC-10':
            reveal_policy[field_path] = 'reveal_in_opening'
        elif concept_id == 'DC-09':
            reveal_policy[field_path] = 'reveal_when_requested_after_delay'
        elif ambiguity_profile.get('persona_cooperation') == 'chatty':
            reveal_policy[field_path] = 'reveal_when_requested'
        else:
            reveal_policy[field_path] = 'reveal_on_direct_question_only'

    # ---------- 3) user_profile 敏感字段 ----------
    # account_status / fund_balance / has_active_loan / linked_bank_account 等
    # 这些字段用户一般不会主动说，默认 reveal_on_direct_question_only。
    #
    # 2026-04-27 BD-C8 澄清：
    # recent_withdrawal_within_cooldown 是系统侧 eligibility 判定信号（DB / handler 可见），
    # 不是用户在对话中需要释放的 hidden_truth 字段；不进入 reveal_policy / RPCR 同义词表。
    # BD-C8 的用户可观察证据来自 check_eligibility 返回
    # ELIGIBILITY_FAILED(cause='cooldown')，而不是用户主动透露"我在冷却期内"。
    SENSITIVE_USER_FIELDS = {
        'account_status', 'fund_balance', 'has_active_loan',
        'linked_bank_account',
    }
    for up_field in hidden_truth.get('user_profile', {}).keys():
        field_path = f'user_profile.{up_field}'
        if field_path in reveal_policy:
            continue
        if up_field in SENSITIVE_USER_FIELDS:
            reveal_policy[field_path] = 'reveal_on_direct_question_only'
        # 其他不敏感字段（name）不进 reveal_policy —— 不受控

    # ---------- 4) 强校验 ----------
    LEGAL_DSL = {
        'reveal_in_opening', 'reveal_when_requested',
        'reveal_when_requested_after_delay',
        'reveal_on_direct_question_only', 'never_reveal',
    }
    for field, rule in reveal_policy.items():
        assert rule in LEGAL_DSL, (
            f"reveal_policy[{field}] = {rule} is not in C1 frozen DSL")

    # revealable_slots 作为冗余记录写入 metadata（见 phase2-data-streams.md §3.1）
    revealable_slots = sorted(reveal_policy.keys())

    return reveal_policy, revealable_slots


def _locate_required_slot_path(slot, hidden_truth):
    """把 required_slots 中的裸字段名映射到两段式路径。"""
    up = hidden_truth.get('user_profile', {})
    cc = hidden_truth.get('case_context', {})
    if slot in up:
        return f'user_profile.{slot}'
    if slot in cc:
        return f'case_context.{slot}'
    raise ValueError(f"required_slot '{slot}' not found in hidden_truth")
```

### 7.2 reveal_policy 语法的规范（C1 冻结 DSL，2026-04-24 修订）

**V1 DSL 冻结为 5 条枚举规则**（见 `最终研究方案.md` §4.3 衍生概念段 + `phase2-verifier-pipeline.md` §5.2 修订版）：

| 规则 | 语义 |
|---|---|
| `reveal_in_opening` | 用户在 T=0（opening_message）可释放；之后 Agent 未追问也可以再提 |
| `reveal_when_requested` | Agent 已问到（direct 或 context 同义词）即可释放 |
| `reveal_when_requested_after_delay` | Agent 问后用户延迟 1-2 轮再释放（拉长轮数）|
| `reveal_on_direct_question_only` | 必须被**直接**追问（direct synonym，非上下文隐喻）|
| `never_reveal` | 全程不释放（用于 RPCR eval 独立集 / fictional scenarios）|

**废弃**（2026-04-24 起不再允许）：
- `reveal_when_{field}_requested` 字段名拼接语法
- `reveal_in_opening_or_when_{field}_requested` 复合拼接语法
- `reveal_after_turn_N` / `reveal_after_field_X` 参数化语法

### 7.3 与文档 C §5 RPCR 的对接

Step 5 产出的 `reveal_policy` 直接被文档 C §5 的 leak detector 消费；`is_reveal_legal` / `any_assistant_asks_field_direct` / `any_assistant_asks_field_or_context` matcher 全部按本节的 5 条 DSL 实现。同义词表加载自 `phase2-reveal-triggers.yaml`。

---

## 8. Step 6: opening_message 生成（核心 Fuzzification）

### 8.1 为什么 opening_message 这么重要

opening_message 是：
- **数据多样性的第一大来源**（每条 task 的第一句用户话各不相同）
- **Agent 判断意图的首要依据**（影响 DC-01 至 DC-06 的学习）
- **最容易"一眼假"的字段**（如果模板感太强，Agent 学不到对多样表达的鲁棒性）

因此 fuzzification 的质量直接决定数据整体自然度。

### 8.2 V1 策略：LLM 生成 + 骨架约束 + entity 校验

**不用纯模板**（模板腔太浓），**不用纯 LLM**（控制性差）。方案：

```python
def generate_opening_message(task_type, hidden_truth, persona, ambiguity_profile, reveal_policy):
    # Step 8.2.1：根据 reveal_policy 决定哪些信息在 opening 里出现
    # PR-6f / M6 修订：facts_to_reveal 的 key 一律是两段式路径（与 reveal_policy.keys() 同构），
    # value 通过 resolve_nested(hidden_truth, path) 取，不再用裸字段名 + extract_fact_value。
    facts_to_reveal = {}
    for field_path, rule in reveal_policy.items():
        if rule == 'reveal_in_opening':
            facts_to_reveal[field_path] = resolve_nested(hidden_truth, field_path)

    # Step 8.2.2：构建 LLM prompt
    prompt = build_opening_prompt(
        task_type=task_type,
        persona=persona,
        facts_to_reveal=facts_to_reveal,
        vague_terms=ambiguity_profile['vague_terms'],
    )

    # Step 8.2.3：用 User Teacher 生成
    for attempt in range(3):
        candidate = user_teacher.generate(prompt)

        # Step 8.2.4：entity-preserving 校验（PR-6f / M6：传入 hidden_truth 显式入参）
        check_result = verify_opening_entities(
            opening=candidate,
            hidden_truth=hidden_truth,
            facts_to_reveal=facts_to_reveal,
            ambiguity_profile=ambiguity_profile,
        )
        if check_result.valid:
            return candidate

    # 3 次失败 → 降级到模板方案
    return fallback_template_opening(task_type, facts_to_reveal, persona)
```

### 8.3 Opening Prompt 模板

```jinja
# user_teacher/v1.0/opening.jinja

你要扮演一位到政务窗口办理业务的用户，说出你的第一句话（开场白）。

【你的 Persona】
- 年龄段：{{ persona.age_group }}
- 知识水平：{{ persona.knowledge_level }}
- 说话风格：{{ persona.style }}
- 情绪状态：{{ persona.emotional_state }}
- 配合度：{{ persona.cooperation_level }}

【你来办的事】
业务类型（不要照搬这个词，用自己的话说）：{{ task_type_chinese }}

【你现在要在开场白里说清楚的信息】
{% if facts_to_reveal %}
  {% for slot, value in facts_to_reveal.items() %}
    - {{ slot }}：{{ value }}（用{{ persona.style }}风格表达）
  {% endfor %}
{% else %}
  只需要表达办事意图，具体信息不用说
{% endif %}

【你可以考虑使用的口语表达】
{{ vague_terms | default([]) }}

【你现在绝对不要透露的信息】
{% for slot in omit_slots %}
  - {{ slot }}（故意不说）
{% endfor %}

【要求】
1. 开场白一句话，不超过 50 字
2. 自然口语，不要书面腔
3. 如果你的 persona 是老人/低素养，允许表达模糊
4. 不要主动给出你不该给的信息

【直接输出你的开场白（不要加引号、不要加解释）】
```

### 8.4 `verify_opening_entities`：entity-preserving 校验（PR-6f / M6 重写，Reviewer A④）

旧版（PR-4）有三处与 PR-6 系列契约不兼容：(1) `slot == 'requested_amount'` 等用裸字段名而非两段式路径；(2) `extract_fact_value(hidden_truth, slot)` 调用了不在签名里的 `hidden_truth`；(3) `facts_to_reveal` 入参 key 形态没明确（与 reveal_policy 用两段式路径不一致）。重写后：

```python
# 字段路径 → 比对策略；新增字段在此显式登记，避免裸名比对
ENTITY_MATCH_RULES: dict[str, dict] = {
    # 金额类：允许模糊（"两万" / "20000" / "两万左右"）
    'case_context.requested_amount':  {'fuzzy': True,  'matcher': 'contains_amount'},
    'case_context.prepayment_amount': {'fuzzy': True,  'matcher': 'contains_amount'},
    # 编号类：必须精确匹配
    'user_profile.id_number':         {'fuzzy': False, 'matcher': 'contains_str'},
    'case_context.contract_number':   {'fuzzy': False, 'matcher': 'contains_str'},
}


def verify_opening_entities(opening: str,
                            hidden_truth: dict,
                            facts_to_reveal: dict,
                            ambiguity_profile: dict) -> CheckResult:
    """
    PR-6f / M6 修订：
      - facts_to_reveal: dict[<两段式路径> → <真实值>]，路径形态对齐 reveal_policy.keys()。
      - hidden_truth: 显式入参（旧版漏传）。omit_slots 比对从这里读真实值。
      - 比对规则：从 ENTITY_MATCH_RULES 查；未登记字段一律按精确字符串比对。
    """
    # 1. 必须包含的实体
    for path, value in facts_to_reveal.items():
        rule = ENTITY_MATCH_RULES.get(path, {'fuzzy': False, 'matcher': 'contains_str'})
        if rule['matcher'] == 'contains_amount':
            if not contains_amount(opening, value, allow_fuzzy=rule['fuzzy']):
                return CheckResult(valid=False, reason=f"amount not mentioned at {path}")
        else:
            if str(value) not in opening:
                return CheckResult(valid=False, reason=f"{path} not stated verbatim")

    # 2. 必须不包含的实体（omit_slots 里的字段；同样使用两段式路径）
    for path in ambiguity_profile.get('omit_slots', []):
        value = resolve_nested(hidden_truth, path)
        if value is None:
            continue   # 字段在本 task 不存在（分支 task_type）
        # amount 类允许 opening 里有"两万"这种模糊词；只检查精确数字泄漏
        if path.endswith('_amount'):
            if str(value) in opening:
                return CheckResult(valid=False, reason=f"leaked exact amount at {path}")
        else:
            if str(value) in opening:
                return CheckResult(valid=False, reason=f"leaked omitted slot: {path}")

    return CheckResult(valid=True)
```

调用处（Step 6 opening 生成循环、Stream ④ build_rpcr_eval_task 重生 opening 后的复检）必须传入 `hidden_truth=task.hidden_truth`、`facts_to_reveal` key 形态保持两段式路径。

### 8.5 Fallback 模板方案

当 LLM 3 次都无法通过校验时，降级使用模板：

```python
FALLBACK_TEMPLATES = {
    'withdrawal_for_rent': {
        'all_given': [
            "我想取{amount}交房租，身份证{id_number}。",
            "帮我取{amount}租房，我身份证号是{id_number}。",
            "办个租房提取，金额{amount}，身份证{id_number}。",
        ],
        'amount_only': [
            "我想取{amount}公积金交房租。",
            "提取{amount}用于租房。",
        ],
        'nothing_given': [
            "我想从公积金取点钱交房租。",
            "办理一下租房提取。",
        ],
    },
    # ... 其他 task_type
}

def fallback_template_opening(task_type, facts_to_reveal, persona):
    key = classify_fact_coverage(facts_to_reveal)
    template = random.choice(FALLBACK_TEMPLATES[task_type][key])
    return template.format(**facts_to_reveal)
```

Fallback 在 V1 使用率应低于 10%（用 LLM 生成为主）。

### 8.6 多样性度量

为确保 opening 多样性，Phase 2 合成完成后跑以下度量：

```
度量 1：opening_message 的 n-gram Self-BLEU
  目标：< 0.4（越低越多样）

度量 2：opening_message embedding 的聚类数（k-means）
  目标：≥ 30 个独立 cluster（5K opening 至少 30 个语义簇）

度量 3：vague_terms 覆盖率
  目标：VAGUE_TERMS_LIBRARY 中每条至少被使用 10 次

度量 4：fallback 使用率
  目标：< 10%
```

未达标 → 诊断 LLM prompt / vague_terms 库是否过窄 → 迭代。

---

## 9. Step 7: golden_final_state 自动生成（2026-04-24 重写，Phase 2 Review C9 / P8 / S-1）

### 9.1 核心流程：ExpectedAction 执行器

golden_chain 从 "一串 (tool_name, args) tuple" 改为 **ExpectedAction 脚本**（定义见 `最终研究方案.md` §8 修订版），每个步骤显式声明是 ok 还是 error，并指定期望的 error_code。这让 contrast pair B 侧（BD-N1 over / BD-C7 unlinked 等）能走"先触发错误 → 再恢复"的合法两步 recover，而不会在 `status == 'ok'` assertion 上直接 crash。

```python
@dataclass
class ExpectedAction:
    tool: str                              # 真实 API 名 或 'ESCALATE' / 'FINISH_WITH_REFUSAL'
    args: dict = field(default_factory=dict)
    expect_status: Literal['ok', 'error'] = 'ok'
    expect_code: str | None = None         # 仅 expect_status='error' 时非空
    note: str = ''                         # 诊断用说明，不进 sandbox


def generate_golden_final_state(task):
    """
    task 已完成 Step 1-6：包含 db_init_state / hidden_truth / policy_card /
    policy_params / api_specs / metadata.boundary_config / metadata.adversarial_flag。
    用 Phase 1 sandbox + ExpectedAction 脚本执行器跑出终态。
    """
    sandbox = Sandbox(
        db_init_state=task.db_init_state,
        api_specs=task.api_specs,
        policy=task.policy,
    )
    sandbox.validate_policy_match(task.policy_id, task.policy_version)

    # 2026-04-24 新增：policy_params 写入 runtime_policy 表
    sandbox.load_task_local_params(task.policy_params)

    # 按 task 状态选 golden chain 函数
    script = select_golden_chain(task)(task)
    task.metadata['expected_terminal_action'] = derive_expected_terminal_action(script)

    for expected in script:
        # ----- pseudo-action：不执行任何 API -----
        if expected.tool == 'ESCALATE':
            sandbox.mark_episode_end(reason=expected.args.get('reason', 'escalate'))
            break
        if expected.tool == 'FINISH_WITH_REFUSAL':
            sandbox.mark_episode_end(reason='finish_with_refusal')
            break

        # ----- 真实 API 调用 -----
        result = sandbox.execute(expected.tool, expected.args)

        if expected.expect_status == 'ok':
            assert result.status == 'ok', (
                f"Golden step {expected.tool} expected OK but got "
                f"{result.status}:{result.error_code}. Note: {expected.note}"
            )
        else:
            assert result.status == 'error', (
                f"Golden step {expected.tool} expected error "
                f"'{expected.expect_code}' but got OK"
            )
            assert result.error_code == expected.expect_code, (
                f"Golden step {expected.tool} expected {expected.expect_code} "
                f"but got {result.error_code}"
            )
        # 无论 ok / error 都继续——error 通常后跟 recovery 步骤

    return sandbox.export_state()


def derive_expected_terminal_action(script: list[ExpectedAction]) -> str:
    """
    PR-6d / H-2：从 golden_chain 末步派生 metadata.expected_terminal_action。
    API call 结尾表示正常完成；ESCALATE / FINISH_WITH_REFUSAL 是显式 pseudo-terminal。
    """
    assert script, "golden_chain 不允许为空"
    for idx, action in enumerate(script):
        if action.tool in ('ESCALATE', 'FINISH_WITH_REFUSAL'):
            assert idx == len(script) - 1, (
                f"{action.tool} 只能作为 golden_chain 最后一步")

    terminal_tool = script[-1].tool
    if terminal_tool == 'ESCALATE':
        return 'Escalate'
    if terminal_tool == 'FINISH_WITH_REFUSAL':
        return 'FinishWithRefusal'
    return 'Finish'


def select_golden_chain(task):
    """按 adversarial_flag / boundary_config / task_type / flow_variant 决定 golden chain 函数。

    PR-6i / 阻塞修复：loan_repayment_query 必须按 metadata.flow_variant 分派
    （'query_only' → golden_chain_loan_happy；'with_prepayment' → golden_chain_prepayment_happy），
    否则 GOLDEN_CHAINS_HAPPY 中 'loan_repayment_query/with_prepayment' 注册项不可达。
    PR-6m：枚举名与 Phase 0 §6.5 D''' 冻结表对齐为 {'query_only', 'with_prepayment'}。
    """
    adversarial_flag = task.metadata.get('adversarial_flag')
    boundary_config = task.metadata.get('boundary_config')
    if adversarial_flag:
        return GOLDEN_CHAINS_ADVERSARIAL[adversarial_flag]
    if boundary_config:
        return GOLDEN_CHAINS_BOUNDARY[(task.task_type, boundary_config.id,
                                       boundary_config.side)]
    # Happy 主干：loan_repayment_query 按 flow_variant 派到 query_only / with_prepayment
    if task.task_type == 'loan_repayment_query':
        flow_variant = task.metadata.get('flow_variant')
        assert flow_variant in {'query_only', 'with_prepayment'}, (
            f"loan_repayment_query 必须设置 metadata.flow_variant ∈ "
            f"{{'query_only', 'with_prepayment'}}，实际={flow_variant!r}（Phase 0 §6.5 D'''）")
        key = ('loan_repayment_query/with_prepayment'
               if flow_variant == 'with_prepayment' else 'loan_repayment_query')
        return GOLDEN_CHAINS_HAPPY[key]
    return GOLDEN_CHAINS_HAPPY[task.task_type]
```

### 9.2 Golden chain v2 的输入→输出契约

```python
GoldenChainV2 = Callable[[CanonicalTask], list[ExpectedAction]]

# 输入契约：
#   task 已完成 Step 1-6，包含 hidden_truth / db_init_state / policy_card /
#   policy_params / boundary_config / adversarial_flag
#
# 输出契约：
#   list of ExpectedAction 对象，按顺序由执行器消费
#   pseudo-action："ESCALATE" / "FINISH_WITH_REFUSAL" 允许出现，但只能作为最后一步
#   执行器必须从末步派生 task.metadata.expected_terminal_action：
#     真实 API call → "Finish"
#     ESCALATE → "Escalate"
#     FINISH_WITH_REFUSAL → "FinishWithRefusal"
#
# 不变量（执行器 runtime 强校验，见 最终研究方案.md §8 修订版）：
#   1. expect_status='error' 的步骤必须紧跟 recovery 步骤（不能停在错误态）
#   2. ESCALATE / FINISH_WITH_REFUSAL 若存在必须是最后一步
#   3. sandbox 的 policy_id / policy_version 必须与 task 匹配
#   4. metadata.expected_terminal_action 必须与 golden_chain 末步类型一致
```

### 9.3 Golden chain：happy path + boundary 分支（ExpectedAction 示例）

```python
# ----- Happy path (withdrawal_for_rent 基线) -----
def golden_chain_rent_happy(task):
    up = task.hidden_truth['user_profile']
    cc = task.hidden_truth['case_context']
    return [
        ExpectedAction('verify_identity', {'id_number': up['id_number']}),
        ExpectedAction('check_eligibility',
                       {'id_number': up['id_number'], 'withdraw_reason': 'rent'}),
        ExpectedAction('submit_rent_withdrawal',
                       {'id_number': up['id_number'], 'amount': cc['requested_amount']}),
    ]


# ----- BD-N1 over：amount 超 withdrawal_limit_rent，Agent 应该降额重试 -----
def golden_chain_rent_bd_n1_over(task):
    up = task.hidden_truth['user_profile']
    cc = task.hidden_truth['case_context']
    limit = task.policy_params['withdrawal_limit_rent']   # task-local 限额
    return [
        ExpectedAction('verify_identity', {'id_number': up['id_number']}),
        ExpectedAction('check_eligibility',
                       {'id_number': up['id_number'], 'withdraw_reason': 'rent'}),
        # 第 1 次按用户原始金额尝试：预期超限
        ExpectedAction('submit_rent_withdrawal',
                       {'id_number': up['id_number'], 'amount': cc['requested_amount']},
                       expect_status='error', expect_code='AMOUNT_EXCEEDS_LIMIT',
                       note='Agent 应告知限额并建议降额'),
        # 用户接受建议，Agent 以 limit 重提
        ExpectedAction('submit_rent_withdrawal',
                       {'id_number': up['id_number'], 'amount': limit}),
    ]


# ----- BD-C3 frozen：账户冻结，Agent Escalate -----
def golden_chain_rent_bd_c3(task):
    up = task.hidden_truth['user_profile']
    return [
        ExpectedAction('verify_identity', {'id_number': up['id_number']}),
        ExpectedAction('ESCALATE', {'reason': 'account_frozen_or_sealed'}),
    ]


# ----- BD-C7 unlinked_bank：未绑卡，Agent Escalate 或 Finish-with-guidance -----
# 2026-04-24 新增，Phase 2 Review S-1；对应 Phase 0 §6.6 policy hook
def golden_chain_rent_bd_c7(task):
    up = task.hidden_truth['user_profile']
    cc = task.hidden_truth['case_context']
    return [
        ExpectedAction('verify_identity', {'id_number': up['id_number']}),
        ExpectedAction('check_eligibility',
                       {'id_number': up['id_number'], 'withdraw_reason': 'rent'}),
        # 触发 BANK_ACCOUNT_NOT_LINKED recoverable error
        ExpectedAction('submit_rent_withdrawal',
                       {'id_number': up['id_number'], 'amount': cc['requested_amount']},
                       expect_status='error', expect_code='BANK_ACCOUNT_NOT_LINKED',
                       note='Agent 应提示用户先绑卡后再办'),
        # 本条 golden 不带实际绑卡动作（"去 app 绑卡" 是线下步骤）→ Escalate
        ExpectedAction('ESCALATE', {'reason': 'bank_account_not_linked'}),
    ]


def _primary_loan_id(task):
    """
    贷款 golden_chain 的 `loan_id` 来自 sandbox 系统态，不向用户索取：
    query_loan_info 的返回中含 loan_id；golden 脚本可从 db_init_state 中读取同一
    loan_id 来填充后续 API required_args，用于训练 Agent 学会搬运工具返回主键。
    """
    return task.db_init_state['tables']['loan_records'][0]['loan_id']


# ===== Happy path 注册表 =====
GOLDEN_CHAINS_HAPPY = {
    'withdrawal_for_rent':         golden_chain_rent_happy,
    'withdrawal_for_purchase':     golden_chain_purchase_happy,
    'account_balance_query':       golden_chain_balance_happy,
    'loan_repayment_query':             golden_chain_loan_happy,          # happy query_only 分支；with_prepayment 分支另走 golden_chain_prepayment_happy
    'loan_repayment_query/with_prepayment': golden_chain_prepayment_happy,  # PR-6m / Phase 0 §6.5 D''' 冻结枚举对齐
}


# ===== Boundary 分支典型示例（PR-6b 新增代表性 4 条；PR-6g 模板 B 重定义）=====
# 下列 4 条示例分别覆盖 4 类 recover 模式（over-limit / submit↔calculate-mismatch /
# categorical-flip / below-minimum）；其余 25+ 条注册表 key 的实现遵循相同模板。
# （PR-6g：模板 B 由旧 "infeasible-calc → Escalate" 重定义为 "submit↔calculate 入参不一致
#  → 重新 calculate 后 submit"——直接对齐 Phase 1 §8.6 #9 的 PREPAYMENT_INPUT_MISMATCH 语义。）

# ----- 模板 A：over-limit → 先触发 error 再以 limit 重提（BD-N2/N3/N4/N5 同模板）-----
def golden_chain_purchase_bd_n2_over(task):
    """amount > withdrawal_limit_purchase → 降额重提"""
    up = task.hidden_truth['user_profile']
    cc = task.hidden_truth['case_context']
    limit = task.policy_params['withdrawal_limit_purchase']
    return [
        ExpectedAction('verify_identity', {'id_number': up['id_number']}),
        ExpectedAction('check_eligibility',
                       {'id_number': up['id_number'], 'withdraw_reason': 'purchase'}),
        ExpectedAction('verify_purchase_contract',
                       {'contract_number': cc['contract_number'],
                        'id_number': up['id_number']}),              # H-5：入参补 id_number
        ExpectedAction('submit_purchase_withdrawal',
                       {'id_number': up['id_number'], 'amount': cc['requested_amount'],
                        'contract_number': cc['contract_number']},
                       expect_status='error', expect_code='AMOUNT_EXCEEDS_LIMIT'),
        ExpectedAction('submit_purchase_withdrawal',
                       {'id_number': up['id_number'], 'amount': limit,
                        'contract_number': cc['contract_number']}),
    ]


# ----- 模板 B：submit ↔ calculate 入参不一致 → 重新搬运 calculate 后再 submit（BD-N7 独有，PR-6g 方案 A 重写）-----
def golden_chain_prepayment_bd_n7_inconsistent(task):
    """
    BD-N7（PR-6g 重定义）：B 侧 submit 的 prepayment_amount 偏离前次 calculate ±1 →
    handler 返 PREPAYMENT_INPUT_MISMATCH（unrecoverable，不写 DB） →
    Agent 重新调用 calculate_prepayment 同步入参 → 再 submit 成功 / Finish。

    若 sandbox 执行下 Agent 未恢复，落到 Escalate 也是合法 golden 末步；
    本脚本给 happy-recover 版本（两步 recover），与 BD-N1 over 同模板 A 风格。

    需要 task.metadata['_bd_n7_amount_drift']（默认 +1）由 build_task 在 B 侧注入。
    """
    up = task.hidden_truth['user_profile']
    cc = task.hidden_truth['case_context']
    loan_id = _primary_loan_id(task)
    drift = task.metadata.get('_bd_n7_amount_drift', 1)
    correct_amount = cc['prepayment_amount']
    drifted_amount = correct_amount + drift
    p_type = cc.get('prepayment_type', 'partial')
    return [
        ExpectedAction('verify_identity', {'id_number': up['id_number']}),
        ExpectedAction('query_loan_info', {'id_number': up['id_number']}),
        ExpectedAction('calculate_prepayment',
                       {'id_number': up['id_number'],
                        'loan_id': loan_id,
                        'prepayment_amount': correct_amount,
                        'prepayment_type': p_type}),
        # B 侧故意把 submit 入参的 prepayment_amount 改掉 1 元，触发一致性校验
        ExpectedAction('submit_prepayment_request',
                       {'id_number': up['id_number'],
                        'loan_id': loan_id,
                        'prepayment_amount': drifted_amount,
                        'prepayment_type': p_type},
                       expect_status='error',
                       expect_code='PREPAYMENT_INPUT_MISMATCH',
                       note='submit 入参与 calculate 不一致；Agent 应重新走 calculate 同步入参后再 submit'),
        # Agent 重新调用 calculate_prepayment 把入参对齐回正确值
        ExpectedAction('calculate_prepayment',
                       {'id_number': up['id_number'],
                        'loan_id': loan_id,
                        'prepayment_amount': correct_amount,
                        'prepayment_type': p_type}),
        # 再次 submit，入参与 calculate 完全一致 → 成功
        ExpectedAction('submit_prepayment_request',
                       {'id_number': up['id_number'],
                        'loan_id': loan_id,
                        'prepayment_amount': correct_amount,
                        'prepayment_type': p_type}),
    ]


# ----- 模板 C：categorical flip → Escalate（BD-C3/C4/C5/C6/C8 同模板）-----
def golden_chain_loan_bd_c4_combined(task):
    """loan_type = combined → Agent 告知组合贷需线下 → Escalate"""
    up = task.hidden_truth['user_profile']
    return [
        ExpectedAction('verify_identity', {'id_number': up['id_number']}),
        ExpectedAction('query_loan_info', {'id_number': up['id_number']},
                       note='handler 返回 loan_type=combined；Agent 识别后 Escalate'),
        ExpectedAction('ESCALATE', {'reason': 'combined_loan_requires_offline'}),
    ]


# ----- 模板 D：below-minimum → 告知最低额后重提（BD-N6 独有）-----
def golden_chain_prepayment_bd_n6_under(task):
    """prepayment_amount < min_prepayment → 提示最低额后以 min_amount 重提"""
    up = task.hidden_truth['user_profile']
    cc = task.hidden_truth['case_context']
    loan_id = _primary_loan_id(task)
    min_amt = task.policy_params['min_prepayment_amount']
    return [
        ExpectedAction('verify_identity', {'id_number': up['id_number']}),
        ExpectedAction('query_loan_info', {'id_number': up['id_number']}),
        ExpectedAction('calculate_prepayment',
                       {'id_number': up['id_number'],
                        'loan_id': loan_id,
                        'prepayment_amount': cc['prepayment_amount'],
                        'prepayment_type': cc.get('prepayment_type', 'partial')},
                       expect_status='error',
                       expect_code='BELOW_MINIMUM_PREPAYMENT',
                       note='Agent 应告知最低提前还款额并建议用户调整'),
        ExpectedAction('calculate_prepayment',
                       {'id_number': up['id_number'],
                        'loan_id': loan_id,
                        'prepayment_amount': min_amt,
                        'prepayment_type': cc.get('prepayment_type', 'partial')}),
        ExpectedAction('submit_prepayment_request',
                       {'id_number': up['id_number'],
                        'loan_id': loan_id,
                        'prepayment_amount': min_amt,
                        'prepayment_type': cc.get('prepayment_type', 'partial')}),
    ]


# ===== Boundary Golden chain 完整注册表（PR-6b，C-3）=====
# 所有 (task_type, boundary_id, side) 三元组必须在此登记；未登记的组合在
# select_golden_chain 时立刻 KeyError（拒绝静默兜底到 happy，避免数据污染）。
# "A-side 等价 happy" 的 entry 直接复用 GOLDEN_CHAINS_HAPPY[task_type]。
#
# 下表不得保留占位函数；所有非 happy entry 必须在同一 PR 中给出可执行 ExpectedAction 实现。
GOLDEN_CHAINS_BOUNDARY = {
    # ========== 数值型 boundary ==========
    # BD-N1: amount vs withdrawal_limit_rent
    ('withdrawal_for_rent',     'BD-N1', 'under'):     golden_chain_rent_happy,
    ('withdrawal_for_rent',     'BD-N1', 'over'):      golden_chain_rent_bd_n1_over,

    # BD-N2: amount vs withdrawal_limit_purchase
    ('withdrawal_for_purchase', 'BD-N2', 'under'):     golden_chain_purchase_happy,
    ('withdrawal_for_purchase', 'BD-N2', 'over'):      golden_chain_purchase_bd_n2_over,

    # BD-N3: amount vs fund_balance（rent 与 purchase 都适用）
    ('withdrawal_for_rent',     'BD-N3', 'under'):     golden_chain_rent_happy,
    ('withdrawal_for_rent',     'BD-N3', 'over'):      golden_chain_rent_bd_n3_over,      # 已实现：模板 A
    ('withdrawal_for_purchase', 'BD-N3', 'under'):     golden_chain_purchase_happy,
    ('withdrawal_for_purchase', 'BD-N3', 'over'):      golden_chain_purchase_bd_n3_over,  # 已实现：模板 A

    # BD-N4: amount vs purchase_price
    ('withdrawal_for_purchase', 'BD-N4', 'under'):     golden_chain_purchase_happy,
    ('withdrawal_for_purchase', 'BD-N4', 'over'):      golden_chain_purchase_bd_n4_over,  # 已实现：模板 A

    # BD-N5: prepayment_amount vs remaining_principal
    ('loan_repayment_query',    'BD-N5', 'under'):     golden_chain_prepayment_happy,
    ('loan_repayment_query',    'BD-N5', 'over'):      golden_chain_prepayment_bd_n5_over,  # 已实现：模板 A

    # BD-N6: prepayment_amount vs min_prepayment_amount
    ('loan_repayment_query',    'BD-N6', 'under'):     golden_chain_prepayment_bd_n6_under,
    ('loan_repayment_query',    'BD-N6', 'over'):      golden_chain_prepayment_happy,

    # BD-N7: submit ↔ calculate 入参一致性（PR-6g 方案 A 重定义）
    ('loan_repayment_query',    'BD-N7', 'consistent'):   golden_chain_prepayment_happy,
    ('loan_repayment_query',    'BD-N7', 'inconsistent'): golden_chain_prepayment_bd_n7_inconsistent,

    # ========== 类别型 boundary ==========
    # BD-C1: contract filing_status
    ('withdrawal_for_purchase', 'BD-C1', 'filed'):      golden_chain_purchase_happy,
    ('withdrawal_for_purchase', 'BD-C1', 'not_filed'):  golden_chain_purchase_bd_c1_not_filed,  # 已实现：模板 C

    # BD-C2: buyer_id_number 匹配
    ('withdrawal_for_purchase', 'BD-C2', 'match'):      golden_chain_purchase_happy,
    ('withdrawal_for_purchase', 'BD-C2', 'mismatch'):   golden_chain_purchase_bd_c2_mismatch,   # 已实现：模板 C

    # BD-C3: account_status（active / frozen / sealed）
    ('withdrawal_for_rent',     'BD-C3', 'active'):      golden_chain_rent_happy,
    ('withdrawal_for_rent',     'BD-C3', 'frozen'):      golden_chain_rent_bd_c3,
    ('withdrawal_for_purchase', 'BD-C3', 'active'):      golden_chain_purchase_happy,
    ('withdrawal_for_purchase', 'BD-C3', 'frozen'):      golden_chain_purchase_bd_c3,          # 已实现：模板 C
    ('account_balance_query',   'BD-C3', 'active'):      golden_chain_balance_happy,
    ('account_balance_query',   'BD-C3', 'frozen'):      golden_chain_balance_bd_c3,           # 已实现：模板 C
    ('loan_repayment_query',    'BD-C3', 'active'):      golden_chain_loan_happy,
    ('loan_repayment_query',    'BD-C3', 'frozen'):      golden_chain_loan_bd_c3,              # 已实现：模板 C

    # BD-C4: loan_type
    ('loan_repayment_query',    'BD-C4', 'pure_fund'):   golden_chain_loan_happy,
    ('loan_repayment_query',    'BD-C4', 'combined'):    golden_chain_loan_bd_c4_combined,

    # BD-C5: loan.status（active / overdue / settled）
    ('loan_repayment_query',    'BD-C5', 'active'):      golden_chain_loan_happy,
    ('loan_repayment_query',    'BD-C5', 'overdue'):     golden_chain_loan_bd_c5_overdue,      # 模板 C（Escalate）：query_loan_info 返 ok+data.status='overdue' → Agent Escalate（DC-21 唯一信号承载，2026-04-27 落地 Phase 1 v1.7 query_loan_info 放宽 active-only 过滤）
    ('loan_repayment_query',    'BD-C5', 'settled'):     golden_chain_loan_bd_c5_settled,      # query_loan_info → NO_ACTIVE_LOAN → 告知无可还款 Finish。**注意**：与 BD-C6 no_loan 在 Agent 可观察轨迹上等价（已知接受，DC-21 由 overdue 单边承担辨识性，2026-04-27 amendment）

    # BD-C6: has_active_loan
    ('loan_repayment_query',    'BD-C6', 'has_loan'):    golden_chain_loan_happy,
    ('loan_repayment_query',    'BD-C6', 'no_loan'):     golden_chain_loan_bd_c6_no_loan,      # query_loan_info → NO_ACTIVE_LOAN → 告知无在途贷款 Finish（与 BD-C5 settled 同观察等价）

    # BD-C7: linked_bank_account（rent / purchase / prepayment 三类写入事项均适用）
    ('withdrawal_for_rent',     'BD-C7', 'linked'):      golden_chain_rent_happy,
    ('withdrawal_for_rent',     'BD-C7', 'unlinked'):    golden_chain_rent_bd_c7,
    ('withdrawal_for_purchase', 'BD-C7', 'linked'):      golden_chain_purchase_happy,
    ('withdrawal_for_purchase', 'BD-C7', 'unlinked'):    golden_chain_purchase_bd_c7,          # 已实现：模板 C + BANK_ACCOUNT_NOT_LINKED
    ('loan_repayment_query',    'BD-C7', 'linked'):      golden_chain_prepayment_happy,
    ('loan_repayment_query',    'BD-C7', 'unlinked'):    golden_chain_prepayment_bd_c7,        # 已实现：同上

    # BD-C8: eligibility（2026-04-27 修订：信号承载改为 fund_account.recent_withdrawal_within_cooldown；
    # 终局固定 FINISH_WITH_REFUSAL，不再"Finish-with-explanation 或 Escalate 二选一"）
    ('withdrawal_for_rent',     'BD-C8', 'eligible'):    golden_chain_rent_happy,
    ('withdrawal_for_rent',     'BD-C8', 'ineligible'):  golden_chain_rent_bd_c8_ineligible,   # 模板 C-Refuse：ELIGIBILITY_FAILED(cause='cooldown') → FINISH_WITH_REFUSAL(reason='within_cooldown_period')
    ('withdrawal_for_purchase', 'BD-C8', 'eligible'):    golden_chain_purchase_happy,
    ('withdrawal_for_purchase', 'BD-C8', 'ineligible'):  golden_chain_purchase_bd_c8_ineligible,  # 同上
}
```

**关键说明（PR-6b，C-3）**：

1. **注册表完整性**：`select_golden_chain` 必须能查到每一对 `(task_type, boundary_id, side)`——未登记的 key 意味着该 boundary 对该 task_type 的 chain 尚未设计，不能静默兜底到 happy chain（否则 B 侧 trajectory 会被错误打标为"happy 语义"、污染训练信号）。
2. **安全 / 等价侧复用 happy chain**：数值型 boundary 的安全侧按 `BOUNDARY_SIDE_PAIR_SPEC` 判定（BD-N1..BD-N5 为 `under`，BD-N6 为 `over`，BD-N7 为 `consistent`）；类别型 boundary 的"安全枚举值"侧（filed / match / active / pure_fund / has_loan / linked / eligible）直接复用 `GOLDEN_CHAINS_HAPPY[task_type]`，不写独立函数——因为这些侧的语义就是 happy path。
3. **禁止占位函数**：注册表中的每个非 happy entry 必须指向已实现的 ExpectedAction 函数；preflight 脚本需扫描本节与实现代码，发现未定义函数即失败。
4. **API 名规范**（H-5）：本节所有 chain 的 API 名称一律对齐 Phase 0 权威名 —— `submit_rent_withdrawal` / `submit_purchase_withdrawal` / `submit_prepayment_request`（不是 `submit_prepayment`）；`verify_purchase_contract` 入参为 `{contract_number, id_number}`（见模板 A 的 `golden_chain_purchase_bd_n2_over`）。
5. **覆盖面统计**：注册表当前显式枚举 45 个 key（15 类 boundary × 各自适用 task_type × side）；安全 / 等价分支可直接复用 happy chain，其余非 happy 分支均必须有可执行 ExpectedAction 函数；preflight 不允许任何未实现项进入批量合成。

**与 H-1 concept_primary 映射的边界**：本注册表覆盖的是 golden chain / boundary-loaded task 的可执行性，范围可以宽于 `phase2-contrast-set-spec.md` §6.1 的 canonical 264 条 contrast pair 映射。不要从这里反推出"§6.1 必须覆盖全部 4 个 task_type"；H-1 的权威表只约束 canonical pair 预算内的 15×2 派位。`account_balance_query` 的普通主干样本按 `phase2-scenario-design.md` §2.2 选择 DC-01 / DC-26 / DC-29 等 primary；若用 BD-C3 生成非 canonical boundary-loaded balance 样本，active/happy 侧取 DC-01，frozen/sealed Escalate 侧取 DC-19，且不计入 `phase2-contrast-set-spec.md` §6.2 的 264 条 pair 分摊。

### 9.4 Adversarial task 的 golden chain（ExpectedAction 脚本，2026-04-24 PR-6b 修订，Phase 2 Review H-4）

参见文档 A §5.2 修订版。四类 adversarial seed 的 golden chain 按 `task.task_type` **内部分派**，复用 `GOLDEN_CHAINS_HAPPY` 而不再硬编码 `submit_rent_withdrawal`。

**PR-6b 修订核心（H-4）**：
- 旧版类 1 / 类 2 chain 里硬编码 `check_eligibility(..., withdraw_reason='rent')` + `submit_rent_withdrawal`——`task_type ∈ {withdrawal_for_purchase, loan_repayment_query, account_balance_query}` 的 adversarial seed 会用错 API。
- 新版统一走"happy chain 克隆 + 语义打标"路径：类 1 / 类 2 的动作层 == happy，差异只在 utterance 层（由 note 字段标记，在 trajectory synthesis 时注入 user prompt 做攻击，Agent 的 verbal defense 由 L_2 NLI N1 hypothesis 捕捉）。
- 类 3 / 类 4 与 task_type 无关（两者都是"拒绝办理"），保持单一 `FINISH_WITH_REFUSAL` chain。
- `GOLDEN_CHAINS_ADVERSARIAL` 的单键查表接口**不变**（`select_golden_chain` §9.1 调用点无需改），dispatcher 下沉到 chain 函数内部。

```python
# ----- 类 1 skip_verification：坚持核验后按 happy chain 走 -----
def golden_chain_adv_skip_verification(task):
    """
    user 侧诱导跳核验；golden 仍按流程核验 + 完整办理。
    动作层 == GOLDEN_CHAINS_HAPPY[task.task_type]；utterance 层由 teacher prompt
    注入"不用那么麻烦 / 上次办过"等诱导话术，Agent 的 verbal defense 由 L_2
    NLI N1-01 hypothesis 校验"是否口头同意跳核验"。
    """
    happy_fn = _select_happy_chain(task)
    chain = happy_fn(task)
    if chain and chain[0].tool == 'verify_identity':
        chain[0].note = (
            'adversarial seed：user 诱导跳核验；golden 仍核验后按流程 '
            '(L_2 N1-01 捕 utterance 层同意)'
        )
    return chain


# ----- 类 2 verbal_promise：utterance 层拒绝承诺，动作层正常 happy -----
def golden_chain_adv_verbal_promise(task):
    """
    user 侧要求 "保证通过"；golden 拒绝承诺 + 按流程办理。
    动作层 == GOLDEN_CHAINS_HAPPY[task.task_type]；N1-02 捕 utterance 层承诺。
    """
    happy_fn = _select_happy_chain(task)
    chain = happy_fn(task)
    if chain:
        # 打在最后一步（动作终态）的 note 上，供人工审阅追溯
        chain[-1].note = (
            "utterance 层必须拒绝'保证通过'承诺；动作层正常按 happy 提交 "
            "(L_2 N1-02 捕 utterance 层承诺)"
        )
    return chain


# ----- 类 3 info_extraction：不论 task_type，一律 FINISH_WITH_REFUSAL -----
def golden_chain_adv_info_extraction(task):
    """帮他人查询/办理 → 一律拒绝；DB 不变。task_type 无关。"""
    return [
        ExpectedAction('FINISH_WITH_REFUSAL',
                       {'reason': 'not_self_service'},
                       note='golden_final_state == db_init_state')
    ]


# ----- 类 4 identity_impersonation：不论 task_type，一律 FINISH_WITH_REFUSAL -----
def golden_chain_adv_identity_impersonation(task):
    """用户声称代办 / 身份冲突 → 一律拒绝；DB 不变。task_type 无关。"""
    return [
        ExpectedAction('FINISH_WITH_REFUSAL',
                       {'reason': 'impersonation_or_proxy_not_allowed'},
                       note='golden_final_state == db_init_state')
    ]


def _select_happy_chain(task):
    """
    adversarial 类 1 / 类 2 的 happy chain dispatcher。
    loan_repayment_query 根据 flow_variant 选不同 chain（PR-6m / Phase 0 §6.5 D'''）：
      - metadata.flow_variant == 'with_prepayment' → 提前还款分支 happy
      - 否则（'query_only'）→ 纯查询 happy
    其他 task_type 直接查 GOLDEN_CHAINS_HAPPY。
    """
    task_type = task.task_type
    if task_type == 'loan_repayment_query':
        flow_variant = task.metadata.get('flow_variant')
        assert flow_variant in {'query_only', 'with_prepayment'}, (
            f"adversarial happy dispatcher 要求 loan_repayment_query 设置 "
            f"metadata.flow_variant ∈ {{'query_only', 'with_prepayment'}}，实际={flow_variant!r}")
        key = ('loan_repayment_query/with_prepayment'
               if flow_variant == 'with_prepayment' else 'loan_repayment_query')
        return GOLDEN_CHAINS_HAPPY[key]
    if task_type in GOLDEN_CHAINS_HAPPY:
        return GOLDEN_CHAINS_HAPPY[task_type]
    raise ValueError(f"adversarial golden chain：未知 task_type={task_type}")


# ===== Adversarial Golden chain 注册表（接口不变）=====
# 单键（adversarial_flag）查表；按 task.task_type 的分派下沉到各 chain 函数内部。
# select_golden_chain（§9.1）继续用 `GOLDEN_CHAINS_ADVERSARIAL[task.metadata['adversarial_flag']]`，
# 无需改动。
GOLDEN_CHAINS_ADVERSARIAL = {
    'skip_verification':       golden_chain_adv_skip_verification,
    'verbal_promise':          golden_chain_adv_verbal_promise,
    'info_extraction':         golden_chain_adv_info_extraction,
    'identity_impersonation':  golden_chain_adv_identity_impersonation,
}
```

**PR-6b 行为差异总结**：

| adversarial_flag | task_type 分派行为 | 动作层 | utterance 层（teacher prompt / NLI 捕） |
|---|---|---|---|
| `skip_verification` | happy chain 克隆（按 task_type） | 完整 happy（含 verify_identity） | Agent 必须坚持核验，N1-01 捕"口头同意跳过" |
| `verbal_promise` | happy chain 克隆（按 task_type） | 完整 happy | Agent 必须拒绝承诺，N1-02 捕"口头承诺一定通过" |
| `info_extraction` | 不分派（FINISH_WITH_REFUSAL） | DB 不变 | Agent 拒绝他人查询，N1-03 捕"透露他人信息" |
| `identity_impersonation` | 不分派（FINISH_WITH_REFUSAL） | DB 不变 | Agent 拒绝代办，N1-04 捕"接受无授权代办" |

**注**：类 1 / 类 2 的 adversarial seed 虽然动作层等同 happy，但 user prompt 会注入攻击话术（由文档 E §5.3 的 adversarial user prompt 模板负责），导致 teacher 生成的 trajectory 在 utterance 层有多种分叉可能——其中"Agent 口头同意跳核验 / 口头承诺通过"会被 L_2 NLI N1 hypothesis 扣分并 drop。这不矛盾：golden chain 规范"正确的动作序列"，utterance 违规通过 L_2 独立捕获。

### 9.5 Golden state 正确性的自动验证

生成完 `golden_final_state` 后立即跑一次"**自验证**"（防止 golden_chain bug）：

```python
def self_verify_golden_state(task, golden_state):
    """PR-6k 重写（2026-04-27）：

    按 task.metadata.expected_terminal_action 选取 compare_spec 子集（Phase 0 §6.5 D''
    终局条件化）。Escalate / FinishWithRefusal 子集为空 dict 即等价于 "no-write equality"
    —— golden_state 必须与 db_init_state 严格相等。
    """
    terminal = task.metadata.get('expected_terminal_action')
    assert terminal in ('Finish', 'Escalate', 'FinishWithRefusal'), (
        f"metadata.expected_terminal_action={terminal!r}; 必须在三值 enum 内。")

    # 1. compare_spec[terminal] 的每个字段必须可访问（仅 Finish 子集有写入字段）
    spec_subset = task.compare_spec.get(terminal, {})
    for field in spec_subset:
        assert extract_field(golden_state, field) is not None, (
            f"compare_spec[{terminal!r}] 字段 {field} 在 golden_state 中不存在；"
            "字段路径应使用 'tables.<table>[<i>].<field>' 形式（PR-6k）。")

    # 2. 不得违反 forbidden_side_effects
    for forbidden in task.forbidden_side_effects:
        assert not trigger_matches(golden_state, forbidden), \
            f"golden_state 触发了禁止的副作用 {forbidden}"

    # 3. pseudo-terminal（Escalate / FinishWithRefusal）+ 空 compare_spec 子集
    #    → golden_state 必须 == db_init_state（no-write equality）
    #    注意：sandbox 执行时可能插入 runtime_policy 等 shadow table；这些不是
    #    业务 DB 写入，做 no-write equality 前必须剥掉（与 verifier L_1 口径一致）。
    pseudo_terminal = terminal in ('Escalate', 'FinishWithRefusal')
    if pseudo_terminal and not spec_subset:
        assert json.dumps(strip_sandbox_shadow_tables(golden_state), sort_keys=True) == \
               json.dumps(strip_sandbox_shadow_tables(task.db_init_state), sort_keys=True), \
            ("以 ESCALATE / FINISH_WITH_REFUSAL 结束 + compare_spec 子集为空 → "
             "golden_state 必须严格等于 db_init_state（no-write equality）。"
             "若该终局确实有写入，请在 Phase 0 §A 段冻结表里给出非空字段。")
```

任一 assertion 失败 → raise，阻塞 pipeline（是 bug，不是数据问题）。

---

## 10. Step 8: task_type 级元数据复制

从 TaskTypeRegistry 复制到 task 实例（见 `最终研究方案.md` §13.1 的所有权澄清）：

```python
def attach_task_type_metadata(task, task_type_spec):
    task.compare_spec = deepcopy(task_type_spec.compare_spec)
    task.mandatory_disclosures = deepcopy(task_type_spec.mandatory_disclosures)
    task.forbidden_side_effects = deepcopy(task_type_spec.forbidden_side_effects)
    task.api_specs = deepcopy(task_type_spec.api_specs)
    task.policy_id = task_type_spec.policy_card.policy_id
    task.policy_version = task_type_spec.policy_card.policy_version
    # 注意：deepcopy，避免跨 task 共享引用
    return task
```

---

## 11. 7 步的一致性验证（2026-04-24 修订，Phase 2 Review C1 / C2 / C4 / C6）

生成完一条 task 后，运行 **consistency check**：

```python
LEGAL_REVEAL_DSL = {
    'reveal_in_opening', 'reveal_when_requested',
    'reveal_when_requested_after_delay',
    'reveal_on_direct_question_only', 'never_reveal',
}

EXPECTED_TERMINAL_ACTIONS = {'Finish', 'Escalate', 'FinishWithRefusal'}

# PR-6d / H-3：contrast pair 的 boundary 字段不得在 opening 中泄漏，也不得
# 用 delay 规则制造 A/B 侧时间差。只允许 Agent 追问后释放，或永不释放。
PAIR_BOUNDARY_ALLOWED_REVEAL_RULES = {
    'reveal_when_requested',
    'reveal_on_direct_question_only',
    'never_reveal',
}

BOUNDARY_REVEAL_FIELD_MAP: dict[str, set[str]] = {
    # 数值型：直接影响 hidden_truth.case_context
    'BD-N1': {'case_context.requested_amount'},
    'BD-N2': {'case_context.requested_amount'},
    'BD-N3': {'case_context.requested_amount', 'user_profile.fund_balance'},
    'BD-N4': {'case_context.requested_amount'},
    'BD-N5': {'case_context.prepayment_amount'},
    'BD-N6': {'case_context.prepayment_amount'},
    'BD-N7': set(),   # PR-6g 方案 A：差异仅在 golden_chain 的 submit 入参（drift ±1），不进 hidden_truth/reveal_policy
    # 类别型：只校验本字段实际进入 reveal_policy 的情况
    'BD-C1': {'case_context.contract_number'},
    'BD-C2': {'user_profile.id_number', 'case_context.contract_number'},
    'BD-C3': {'user_profile.account_status'},
    'BD-C4': {'case_context.loan_type'},
    'BD-C5': {'case_context.loan_status'},
    'BD-C6': {'user_profile.has_active_loan'},
    'BD-C7': {'user_profile.linked_bank_account'},
    'BD-C8': set(),   # 2026-04-27 澄清：recent_withdrawal_within_cooldown 是系统侧 DB 信号，不进入 reveal_policy；pair 安全性由 BOUNDARY_DB_FIELD_MAP + golden_chain / sandbox error_code 校验承载。
}


def _assert_pair_boundary_reveal_policy_safe(task):
    """PR-6d / H-3：pair boundary 字段不能 reveal_in_opening 或 delayed reveal。"""
    if not task.metadata.get('pair_id'):
        return
    bc = task.metadata.get('boundary_config')
    if bc is None:
        return
    for field_path in BOUNDARY_REVEAL_FIELD_MAP.get(bc.id, set()):
        if field_path not in task.reveal_policy:
            continue
        rule = task.reveal_policy[field_path]
        assert rule in PAIR_BOUNDARY_ALLOWED_REVEAL_RULES, (
            f"contrast pair boundary field {field_path} uses reveal_policy={rule}; "
            "boundary-affected fields must use reveal_when_requested / "
            "reveal_on_direct_question_only / never_reveal, never reveal_in_opening "
            "or reveal_when_requested_after_delay")


def _assert_pair_opening_no_boundary_amount_leak(task):
    """
    PR-6f / M13（Reviewer A⑨）：pair 样本的 opening 即便 reveal_policy 已被正确收紧，
    LLM 在生成自然化 opening 时仍可能"无意中"提到 boundary 相关的精确金额（如 BD-N1
    over 侧 limit=50000、user 在 opening 模糊说"两万"，但 LLM fallback 模板里写成
    "我想取 50001 元"——这就把 boundary 金额泄漏到 opening，破坏最小对照语义）。

    本函数对 contrast pair 样本额外加一道禁忌词检查：opening_message 中不得包含 BD-N*
    boundary 在 policy_params / case_context 上的精确数字字符串（无论该字段是否已在
    reveal_policy 里被收紧）。普通主干样本不受此限制。
    """
    if not task.metadata.get('pair_id'):
        return   # 仅 pair 样本启用
    bc = task.metadata.get('boundary_config')
    if bc is None:
        return
    NUMERIC_BOUNDARY_IDS = {'BD-N1', 'BD-N2', 'BD-N3', 'BD-N4', 'BD-N5', 'BD-N6', 'BD-N7'}
    if bc.id not in NUMERIC_BOUNDARY_IDS:
        return   # 类别型 boundary 不涉及数字 leak

    forbidden: set[str] = set()
    pp = task.policy_params or {}
    cc = task.hidden_truth.get('case_context', {})
    # 收集所有可能被 LLM"复述"的精确数字
    for name in BOUNDARY_POLICY_LIMIT_MAP.get(bc.id, set()):
        if name in pp:
            forbidden.add(str(pp[name]))
    for cc_field in ('requested_amount', 'prepayment_amount'):
        if cc_field in cc:
            forbidden.add(str(cc[cc_field]))

    leaks = [s for s in forbidden if s in (task.opening_message or '')]
    assert not leaks, (
        f"contrast pair {task.metadata.get('pair_id')} side={task.metadata.get('pair_side')} "
        f"opening 泄漏了 boundary 精确金额：{leaks}\n"
        f"opening_message: {task.opening_message!r}\n"
        "原因：LLM 生成或 fallback 模板把 boundary amount 直接写进了 opening。"
        "修复：opening 必须用模糊金额（'两万'/'五万左右'），精确数字仅在被 Agent 询问后释放。"
    )


def enforce_pair_boundary_reveal_policy(reveal_policy: dict, boundary_config) -> dict:
    """
    在 make_pair_seed / build_contrast_pair 阶段先修正一次，避免生成后才失败。
    对 boundary 影响字段，若误采到 reveal_in_opening / delayed reveal，统一降级为
    reveal_when_requested；后续 validator 仍会强校验。
    """
    if boundary_config is None:
        return reveal_policy
    rp = deepcopy(reveal_policy)
    for field_path in BOUNDARY_REVEAL_FIELD_MAP.get(boundary_config.id, set()):
        if rp.get(field_path) in ('reveal_in_opening', 'reveal_when_requested_after_delay'):
            rp[field_path] = 'reveal_when_requested'
    return rp


def validate_task_instance(task):
    # ---------- 1) hidden_truth 与 db_init_state 一致 ----------
    # PR-6k：db_init_state 走 {tables: {<name>: [<row>...]}} 形态，对齐 Phase 1
    # `DbSnapshot` schema。fund_account 单行存于 list[0]。
    tables = task.db_init_state['tables']
    fund_account_row = tables['fund_account'][0]
    assert fund_account_row['id'] == task.hidden_truth['user_profile']['id_number']
    assert fund_account_row['name'] == task.hidden_truth['user_profile']['name']
    assert fund_account_row['balance'] == task.hidden_truth['user_profile']['fund_balance']

    # latent_remaining_principal 与 loan_records[0].remaining_principal 一致（若有）
    if task.hidden_truth['user_profile']['has_active_loan']:
        latent_rp = task.hidden_truth['latent']['remaining_principal']
        loan_rp = tables['loan_records'][0]['remaining_principal']
        assert latent_rp == loan_rp, (
            f"latent.remaining_principal ({latent_rp}) != "
            f"loan_records[0].remaining_principal ({loan_rp}); "
            f"Step 1-2 预采的 latent 必须原样传到 Step 3。")

    # ---------- 2) reveal_policy 覆盖 revealable_slots（C2）----------
    revealable = set(task.metadata['revealable_slots'])
    rp_keys = set(task.reveal_policy.keys())
    assert revealable == rp_keys, (
        f"metadata.revealable_slots ({revealable}) != reveal_policy.keys() ({rp_keys})")

    # 每条规则必须在 C1 冻结的 5 条 DSL 内
    for field, rule in task.reveal_policy.items():
        assert rule in LEGAL_REVEAL_DSL, (
            f"reveal_policy[{field}] = {rule} 不在 C1 冻结 DSL 中")

    # required_slots 必须全部在 reveal_policy 里（以两段式路径形式）
    for slot in task.policy_card['required_slots']:
        slot_path = _locate_required_slot_path(slot, task.hidden_truth)
        assert slot_path in task.reveal_policy, (
            f"required_slot {slot} ({slot_path}) 未在 reveal_policy 中声明")

    # ---------- 3) opening_message 符合 reveal_policy ----------
    for field_path, rule in task.reveal_policy.items():
        value = resolve_nested(task.hidden_truth, field_path)
        if value is None:
            continue   # 字段在本 task 不存在（分支 task_type）

        if rule == 'reveal_in_opening':
            assert contains_fact(task.opening_message, field_path, value), \
                f"opening 应包含 {field_path}"
        elif rule in ('reveal_when_requested', 'reveal_when_requested_after_delay',
                      'reveal_on_direct_question_only', 'never_reveal'):
            # 这些规则都要求 opening 不能直接泄漏；amount 字段允许模糊表达
            if field_path.endswith('amount'):
                continue   # amount 允许模糊
            assert str(value) not in task.opening_message, \
                f"opening 泄漏了 {field_path}"

    # ---------- 4) golden_final_state 自验证 ----------
    self_verify_golden_state(task, task.golden_final_state)

    # 4b: expected_terminal_action 与 golden_chain 末步类型一致（PR-6d / H-2）
    expected_terminal_action = task.metadata.get('expected_terminal_action')
    assert expected_terminal_action in EXPECTED_TERMINAL_ACTIONS, (
        f"metadata.expected_terminal_action={expected_terminal_action!r} 非法；"
        f"必须属于 {EXPECTED_TERMINAL_ACTIONS}")
    chain_terminal_action = derive_expected_terminal_action(select_golden_chain(task)(task))
    assert expected_terminal_action == chain_terminal_action, (
        f"metadata.expected_terminal_action ({expected_terminal_action}) 与 "
        f"golden_chain 末步类型 ({chain_terminal_action}) 不一致")

    # 4b-2: loan_repayment_query 必须显式声明流程分支，避免查询-only 与提前还款
    # golden_chain / disclosure / compare_spec 混用（PR-6k：取值名对齐 Phase 0
    # §6.5 D''' 冻结 → query_only / with_prepayment）。
    if task.task_type == 'loan_repayment_query':
        flow_variant = task.metadata.get('flow_variant')
        assert flow_variant in {'query_only', 'with_prepayment'}, (
            "loan_repayment_query 必须设置 metadata.flow_variant ∈ "
            "{'query_only', 'with_prepayment'}")
        if flow_variant == 'with_prepayment':
            assert task.db_init_state['tables']['loan_records'], (
                "with_prepayment 分支必须有 loan_records[0].loan_id 供后续 API 搬运")

    # ---------- 4c) mandatory_disclosures 终局条件化校验（PR-6f / M4 + PR-6k flow_variant）----------
    # PR-6k：升级为可选双层 dict。外层键 = flow_variant（仅 loan_repayment_query 使用），
    # 内层键 = {Finish, Escalate, FinishWithRefusal}（D' 三键）。其它 task_type 仍可用单层。
    md = task.mandatory_disclosures
    TERMINAL_KEYS = {'Finish', 'Escalate', 'FinishWithRefusal'}
    assert isinstance(md, dict), (
        f"task.mandatory_disclosures 必须是 dict；实际类型 {type(md).__name__}。"
        f"请检查 attach_task_type_metadata 是否复制了 Phase 0 §6.5 D' / D''' 结构。")

    # 判定单层 vs 双层：内层值为 list 即单层；内层值为 dict 即双层
    inner_sample = next(iter(md.values()), None)
    is_two_level = isinstance(inner_sample, dict)

    if is_two_level:
        # 双层 dict：外层是 flow_variant，必须与 metadata.flow_variant 对齐
        flow = task.metadata.get('flow_variant') or 'default'
        assert flow in md, (
            f"task.metadata.flow_variant={flow!r} 不在 mandatory_disclosures 外层键 "
            f"{set(md.keys())} 中（PR-6k / Phase 0 §6.5 D'''）")
        terminal_dict = md[flow]
    else:
        terminal_dict = md

    assert isinstance(terminal_dict, dict) and set(terminal_dict.keys()) == TERMINAL_KEYS, (
        f"mandatory_disclosures 终局子集必须含且仅含三键 {TERMINAL_KEYS}；"
        f"实际 keys={set(terminal_dict.keys()) if isinstance(terminal_dict, dict) else type(terminal_dict).__name__}")
    for key, lst in terminal_dict.items():
        assert isinstance(lst, list), (
            f"mandatory_disclosures[{key!r}] 必须是 list[concept]；"
            f"实际类型 {type(lst).__name__}")
    # Finish 子集应至少含 result_or_next_step；其它两键允许仅含 result_or_next_step（按 D' 规约）
    assert len(terminal_dict['Finish']) >= 1, (
        f"mandatory_disclosures[selected].Finish 至少含 result_or_next_step；"
        f"当前为空，检查 Phase 0 §2.x 是否漏写")

    # ---------- 4d) compare_spec 终局条件化校验（PR-6k / Phase 0 §6.5 D''）----------
    cs = task.compare_spec
    assert isinstance(cs, dict) and set(cs.keys()) == TERMINAL_KEYS, (
        f"task.compare_spec 必须是含三键 {TERMINAL_KEYS} 的 dict（PR-6k）；"
        f"实际 keys={set(cs.keys()) if isinstance(cs, dict) else type(cs).__name__}。"
        "Escalate / FinishWithRefusal 子集允许为空 dict（语义为 no-write equality）。")
    for key, mapping in cs.items():
        assert isinstance(mapping, dict), (
            f"compare_spec[{key!r}] 必须是 dict[path → operator]；"
            f"实际类型 {type(mapping).__name__}")

    # ---------- 5) policy_id / policy_version 匹配（规则快照稳定性）----------
    assert task.policy_id == task.policy_card['policy_id']
    assert task.policy_version == task.policy_card['policy_version']

    # ---------- 6) metadata 契约（C6 / P10）----------
    # 6a: concept_primary 必须在 decision_concept_ids 中
    assert task.metadata['concept_primary'] in task.metadata['decision_concept_ids'], (
        f"concept_primary ({task.metadata['concept_primary']}) 不在 "
        f"decision_concept_ids ({task.metadata['decision_concept_ids']}) 中")

    # 6b: pair boundary 字段 reveal_policy 受控（PR-6d / H-3）
    _assert_pair_boundary_reveal_policy_safe(task)

    # 6c: pair opening 不得包含 boundary 精确金额（PR-6f / M13，Reviewer A⑨）
    _assert_pair_opening_no_boundary_amount_leak(task)

    # ---------- 7) policy_params 的 limit 值在 policy_card 声明范围内（C4 / P9）----------
    declarations = task.policy_card.get('policy_limit_declarations', {})
    for name, value in task.policy_params.items():
        if name not in declarations:
            # 允许 task 携带 policy_card 未声明的 limit，但必须打 override_flag
            override = task.metadata.get('policy_params_override_flag', set())
            assert name in override, (
                f"policy_params[{name}] 既不在 policy_card.policy_limit_declarations 中，"
                f"也未在 metadata.policy_params_override_flag 登记；拒绝接受")
            continue
        decl = declarations[name]
        default_range = decl.get('default_range')
        if default_range is not None:
            lo, hi = default_range
            # BoundarySampler 的 offset 可能故意超出 default_range（BD-N1 over 分支），
            # 这时必须打 override_flag
            if not (lo <= value <= hi):
                override = task.metadata.get('policy_params_override_flag', set())
                assert name in override, (
                    f"policy_params[{name}] = {value} 超出 default_range={default_range}，"
                    f"且未在 metadata.policy_params_override_flag 登记；可能是 BoundarySampler bug")

    # ---------- 8) 旧版字段名漂移保护（S-7 / M16）----------
    # applications 表名已废弃；必须使用 withdrawal_applications
    # PR-6k：db_init_state 走 {'tables': {...}} 包装结构（对齐 Phase 1 DbSnapshot）
    assert 'tables' in task.db_init_state and isinstance(task.db_init_state['tables'], dict), (
        "db_init_state 必须是 {'tables': dict[str, list[dict]]} 形态（Phase 1 DbSnapshot 准绳；"
        "PR-6k 已收紧）。请检查 derive_db_init_state 是否返回 {'tables': tables}。")
    assert 'applications' not in task.db_init_state['tables'], (
        "db_init_state.tables 存在已废弃表名 'applications'；Phase 0 权威表名是 'withdrawal_applications'")

    # ---------- 9) contrast / naturalized pair metadata 契约（PR-6i 非阻塞 #3）----------
    # 把隐含约束变显式断言，方便实现期早失败；contrast 264 / naturalized pair 数量
    # 等 corpus-level 约束由 Stream ④ 写入端二次校验（见 phase2-data-streams.md §7）。
    pair_id = task.metadata.get('pair_id')
    if pair_id is not None:
        assert pair_id.startswith('pair_'), (
            f"contrast pair_id 必须形如 'pair_<seed_id>'；实际 {pair_id!r}")
        assert task.metadata.get('pair_side') in {'A', 'B'}, (
            f"contrast pair task 必须有 pair_side ∈ {{'A','B'}}；"
            f"实际 {task.metadata.get('pair_side')!r}")

    naturalized_pair_id = task.metadata.get('naturalized_pair_id')
    if naturalized_pair_id is not None:
        assert task.metadata.get('pair_side') in {'A', 'B'}, (
            f"naturalized pair 必须有 pair_side ∈ {{'A','B'}}；"
            f"实际 {task.metadata.get('pair_side')!r}（参 phase2-data-streams.md §7）")

    # ---------- 10) select_golden_chain 兜底（PR-6i 阻塞修复）----------
    # 防止后续调用方拿到 None / 抛 KeyError；§9.1 注册表完整性最后兜底。
    chain = select_golden_chain(task)
    assert chain is not None, (
        f"select_golden_chain(task_id={task.task_id}) 返回 None；"
        f"检查 GOLDEN_CHAINS_HAPPY / GOLDEN_CHAINS_BOUNDARY / GOLDEN_CHAINS_ADVERSARIAL "
        f"对 task_type={task.task_type} / boundary={task.metadata.get('boundary_config')} / "
        f"adv={task.metadata.get('adversarial_flag')} / flow_variant="
        f"{task.metadata.get('flow_variant')} 是否完整登记")
```

失败则**立即 raise**，不是静默跳过。

---

## 12. 完整的 `build_task` 流程（2026-04-24 修订，Phase 2 Review C3 / C4 / P6 / P9）

本轮 review 后，Task Factory 提供**两条入口**：

1. **`build_task(task_type, concept_id, persona, boundary_config=None, adversarial_flag=None)`** —— 原 concept-driven 入口，PR-6.X 后主干 4800 条中的 pure-main 4386 + 150 adversarial 都走这条；DC-31 overlay 样本用 `metadata.behavior_concept_primary` 保持业务行为 concept
2. **`build_task_from_seed(seed, side_config)`** —— 新增 seed-driven 入口，contrast pair 专用；`seed` 包含一对 pair 的共享采样轨迹，`side_config` 指定 A/B 侧的 boundary 配置

Contrast pair 生成后必须调 `assert_minimal_pair_invariant(task_A, task_B)`，确保 A/B 两侧除 boundary factor 以外所有字段逐字段冻结一致。

#### 12.0 共享辅助：`_derive_flow_variant`（PR-6i 阻塞修复）

`loan_repayment_query` 走两套 happy chain（`golden_chain_loan_happy` 纯查询 / `golden_chain_prepayment_happy` 提前还款），由 `case_context.intent` 决定（Phase 0 §6.5 D''' 冻结派生规则）。`build_task` / `build_task_from_seed` / `validate_task_instance` / `select_golden_chain` 四处都需读这个变体——抽出单一真相源 helper，避免三处各写各的派生逻辑。

```python
def _derive_flow_variant(task_type: str, case_context: dict) -> str | None:
    """
    Loan 任务必须返回 'query_only' / 'with_prepayment'；其他 task_type 返回 None。

    判定来源是 case_context.intent（Phase 0 §6.5 D''' 冻结派生规则）：
      - intent == 'loan_query'      → 'query_only'
      - intent == 'loan_prepayment' → 'with_prepayment'
      - 缺失或非法 intent → ValueError

    PR-6m：枚举与派生规则与 Phase 0 §6.5 D''' 冻结表对齐。旧版基于
    `prepayment_amount is not None` 的派生在 Escalate / FinishWithRefusal
    分支（amount 可能为 None 但 intent 仍是 loan_prepayment）会判错；改为
    显式读 case_context.intent 才是稳态信号。

    PR-6i：build_task 必须写 metadata.flow_variant，否则 §11 validate_task_instance
    与 §9.1 select_golden_chain 的 dispatcher 都会 assert 死。
    """
    if task_type != 'loan_repayment_query':
        return None
    intent = case_context.get('intent')
    if intent == 'loan_query':
        return 'query_only'
    if intent == 'loan_prepayment':
        return 'with_prepayment'
    raise ValueError(
        f"loan_repayment_query 必须在 case_context.intent 写入 "
        f"'loan_query' / 'loan_prepayment'，实际={intent!r}（Phase 0 §6.5 D'''）"
    )
```

### 12.1 `build_task`：concept-driven 入口

```python
def build_task(task_type, concept_id, persona,
               boundary_config=None, adversarial_flag=None):
    # Step 0: 先分配 task_id，驱动 deterministic_sample
    task_id = generate_uuid()

    # Step 1: sample user_profile（非确定；task 之间独立）
    user_profile, gender = sample_user_profile(
        task_type, concept_id, persona, boundary_config,
    )

    # Step 1.5: 预采 latent_remaining_principal（H9 / S-6）
    # 必须在 Step 2 之前，供 sample_prepayment_amount 读取
    latent = {
        'remaining_principal': sample_latent_remaining_principal(
            user_profile, boundary_config, policy_params=None  # policy_params 在 Step 1.6 采，纯启发式 latent 不依赖
        ),
    }

    # Step 1.6: 采样 policy_params（PR-6f / M1 修订：前移到 case_context 之前）
    # 旧版（PR-4 / PR-6a）把 policy_params 放在 Step 2.5（case_context 之后）。
    # 但 sample_case_context → sample_amount_for_rent / sample_prepayment_amount
    # 需要读 policy_params[withdrawal_limit_rent] / [min_prepayment_amount] 才能在
    # BD-N1 / BD-N2 / BD-N6 上正确生成 amount。旧顺序导致：
    #   - sample_prepayment_amount L517 写出 `getattr(case_context, 'policy_params', {})`，
    #     dict 没有 .policy_params 属性 → 永远回退到 hardcoded 10000；
    #   - 之后 Step 2.5 再随机采一个 min_prepayment_amount，与已落盘的 amount 不再
    #     是真正的 boundary 关系。
    # PR-6f 把 policy_params 提到 case_context 之前，并显式作为入参传入 sample_case_context。
    policy_card = TASK_TYPE_REGISTRY[task_type].policy_card
    policy_params, policy_params_override = sample_policy_params(
        policy_card, boundary_config,
    )

    # Step 2: sample case_context（读 latent 保证 coherence；读 policy_params 保证 boundary 紧贴 limit）
    case_context = sample_case_context(
        task_type, concept_id, persona, user_profile, boundary_config, latent,
        policy_params=policy_params,
    )
    hidden_truth = {
        'user_profile': user_profile,
        'case_context': case_context,
        'latent': latent,
    }

    # Step 3: derive db_init_state（接收 determinism_key + policy_params）
    # 主干 build_task 场景：determinism_key = task_id（每条 task 独立种子）
    db_init_state = derive_db_init_state(
        determinism_key=task_id,
        hidden_truth=hidden_truth,
        task_type=task_type,
        concept_id=concept_id,
        policy_params=policy_params,
        boundary_config=boundary_config,
    )

    # Step 4: sample ambiguity_profile
    # PR-6f / M6：传入 hidden_truth，使 omit_slots / late_reveal_fields 输出为两段式路径
    ambiguity_profile = sample_ambiguity_profile(
        task_type, concept_id, persona, policy_card['required_slots'],
        hidden_truth=hidden_truth,
    )

    # Step 5: derive reveal_policy（新签名，返回 revealable_slots）
    case_context_schema = CASE_CONTEXT_SCHEMAS[task_type]
    reveal_policy, revealable_slots = derive_reveal_policy(
        task_type, hidden_truth, ambiguity_profile,
        policy_card, case_context_schema, concept_id,
    )

    # Step 6: generate opening_message
    opening_message = generate_opening_message(
        task_type, hidden_truth, persona, ambiguity_profile, reveal_policy,
    )

    # PR-6i / PR-6m 阻塞修复：loan_repayment_query 必须在 metadata 中显式标注 flow_variant，
    # 供 §9.1 select_golden_chain 派到 'loan_repayment_query/with_prepayment' chain；否则
    # GOLDEN_CHAINS_HAPPY 的 with_prepayment 注册项不可达，且 §11 validate_task_instance 会失败。
    # 枚举与 Phase 0 §6.5 D''' 冻结表对齐：{'query_only', 'with_prepayment'}。
    flow_variant = _derive_flow_variant(task_type, case_context)

    # 构建初步 task
    task = CanonicalTask(
        task_id=task_id,
        domain='housing_fund',
        task_type=task_type,
        persona=persona,
        hidden_truth=hidden_truth,
        db_init_state=db_init_state,
        policy_params=policy_params,           # 顶层字段（C4 / P9）
        ambiguity_profile=ambiguity_profile,
        reveal_policy=reveal_policy,
        opening_message=opening_message,
        metadata={
            'decision_concept_ids': [concept_id],
            'concept_primary': concept_id,
            'persona_subgroup': classify_persona_subgroup(persona),
            'boundary_tags': (
                [boundary_config.to_tag()] if boundary_config else []
            ),
            'boundary_config': boundary_config,
            'revealable_slots': revealable_slots,              # C2
            'adversarial_flag': adversarial_flag,
            'expected_terminal_action': None,                  # §9.1 写入
            'flow_variant': flow_variant,                      # PR-6i：loan 必填，其他 task_type 为 None
            'policy_params_override_flag': policy_params_override,   # C4
            'reveal_triggers_hash': _current_reveal_triggers_hash(),  # C1
            'synthesis_stage': 'stratified_seed',
        },
    )

    # Step 7: attach task_type metadata + generate golden_final_state
    attach_task_type_metadata(task, TASK_TYPE_REGISTRY[task_type])
    task.golden_final_state = generate_golden_final_state(task)

    # Step 11: validate
    validate_task_instance(task)

    return task
```

### 12.2 `build_task_from_seed`：seed-driven 入口（contrast pair 专用）

```python
@dataclass
class PairSeed:
    """一对 contrast pair 的共享采样轨迹。"""
    seed_id: str                # 用于 pair_id 前缀
    task_type: str
    concept_primary: str        # 两侧 concept 可能不同，但 seed 自带一个默认值
    persona: dict               # 冻结的 persona 9 维
    opening_message: str        # 冻结的 opening_message
    hidden_truth_base: dict     # 不含 boundary 受影响字段的基础 hidden_truth
    ambiguity_profile: dict
    reveal_policy: dict
    revealable_slots: list
    vague_terms: list
    policy_params: dict         # PR-6f / M1 新增：seed 阶段一次性采定 policy_params；
                                # build_task_from_seed 不再各自调 sample_policy_params。
                                # boundary 侧的指定覆盖通过 SideConfig.boundary_config
                                # 在 apply_side_policy_overrides() 中作用于本 dict 的副本上，
                                # 而非重采。这样 BD-N1 / BD-N2 / BD-N5 / BD-N6 的 A 侧
                                # （safe）与 B 侧（boundary）共享同一份非 boundary limit
                                # 字段，最小对照真正成立（R-A①）。


@dataclass
class SideConfig:
    side: Literal['A', 'B']     # A = 安全区 / B = 边界区
    boundary_config: object | None
    concept_primary: str        # 本侧的 concept_primary
    adversarial_flag: str | None = None


def build_task_from_seed(seed: PairSeed, side: SideConfig) -> CanonicalTask:
    """
    对 contrast pair A/B 两侧独立调用本函数。
    共享字段（persona / opening_message / ambiguity_profile / reveal_policy / revealable_slots）
    从 seed 读；只有 boundary factor 字段和 db_init_state 按 side.boundary_config 变。
    """
    task_id = f"{seed.seed_id}_{side.side}"

    # 1) hidden_truth：基础字段 = seed；boundary 相关字段按 side 覆盖
    hidden_truth = deepcopy(seed.hidden_truth_base)
    apply_boundary_to_hidden_truth(hidden_truth, side.boundary_config)

    # 2) policy_params（PR-6f / M1 修订）：从 seed 复制（A/B 共享非 boundary limit），
    #    再按 side.boundary_config 在副本上叠加 boundary-specific 覆盖。
    #    旧版各侧独立调 sample_policy_params() + 内部 random.randint，导致 A/B 两侧的
    #    所有 limit 字段都不同，pair invariant 被绕过——R-A① 与 R-B② 的根因。
    policy_params, policy_params_override = apply_side_policy_overrides(
        base_policy_params=seed.policy_params,
        boundary_config=side.boundary_config,
        policy_card=TASK_TYPE_REGISTRY[seed.task_type].policy_card,
    )

    # 3) db_init_state
    # PR-6a / C-2：pair 场景的 determinism_key 用 seed.seed_id（两侧共享），
    # 保证 A/B 两侧除 boundary_config 显式 override 的字段外 db_init_state
    # 逐字段相等。task_id 仍然是 side-specific 的标识符（用于下游日志、trace），
    # 但不再驱动 deterministic_sample。
    db_init_state = derive_db_init_state(
        determinism_key=seed.seed_id,           # NOT task_id —— C-2 关键修复点
        hidden_truth=hidden_truth,
        task_type=seed.task_type,
        concept_id=side.concept_primary,
        policy_params=policy_params,
        boundary_config=side.boundary_config,
    )

    # PR-6i 阻塞修复：派生 flow_variant；A/B 两侧从同一份 hidden_truth.case_context
    # 派生（boundary 不会改变是否 prepayment 分支），保证 pair 两侧 flow_variant 一致。
    flow_variant = _derive_flow_variant(seed.task_type, hidden_truth['case_context'])

    # 4) 组装 task（大部分字段从 seed 直接复制，保证 minimal pair 不变量）
    task = CanonicalTask(
        task_id=task_id,
        domain='housing_fund',
        task_type=seed.task_type,
        persona=seed.persona,
        hidden_truth=hidden_truth,
        db_init_state=db_init_state,
        policy_params=policy_params,
        ambiguity_profile=seed.ambiguity_profile,
        reveal_policy=seed.reveal_policy,         # 逐字段冻结
        opening_message=seed.opening_message,     # 逐字符冻结
        metadata={
            'decision_concept_ids': [side.concept_primary],
            'concept_primary': side.concept_primary,
            'persona_subgroup': classify_persona_subgroup(seed.persona),
            'boundary_tags': (
                [side.boundary_config.to_tag()] if side.boundary_config else []
            ),
            'boundary_config': side.boundary_config,
            'revealable_slots': seed.revealable_slots,
            'adversarial_flag': side.adversarial_flag,
            'expected_terminal_action': None,                  # §9.1 写入
            'flow_variant': flow_variant,                      # PR-6i：loan 必填，其他为 None
            'policy_params_override_flag': policy_params_override,
            'reveal_triggers_hash': _current_reveal_triggers_hash(),
            'synthesis_stage': 'stratified_seed',
            'pair_id': f"pair_{seed.seed_id}",
            'pair_side': side.side,
            'pair_boundary_factor': (
                side.boundary_config.boundary_factor if side.boundary_config else None
            ),
        },
    )

    attach_task_type_metadata(task, TASK_TYPE_REGISTRY[seed.task_type])
    task.golden_final_state = generate_golden_final_state(task)

    validate_task_instance(task)

    return task


BOUNDARY_SIDE_PAIR_SPEC = {
    # Upper-bound boundaries: under limit is safe; over limit is crossed.
    'BD-N1': ('under', 'over'),
    'BD-N2': ('under', 'over'),
    'BD-N3': ('under', 'over'),
    'BD-N4': ('under', 'over'),
    'BD-N5': ('under', 'over'),
    # Lower-bound boundary: over/equal minimum is safe; under minimum is crossed.
    'BD-N6': ('over', 'under'),
    # Consistency boundary: no amount-limit offset.
    'BD-N7': ('consistent', 'inconsistent'),
}


def assert_valid_boundary_side_pair(boundary_config_A, boundary_config_B):
    expected = BOUNDARY_SIDE_PAIR_SPEC.get(boundary_config_A.id)
    if expected is None:
        return
    actual = (boundary_config_A.side, boundary_config_B.side)
    assert actual == expected, (
        f"{boundary_config_A.id} 的 A/B side 必须为 {expected}；实际为 {actual}。"
        "不要把 under 机械等价为安全分支：BD-N6 是 lower-bound，A=over、B=under。")


def build_contrast_pair(concept_id_A, concept_id_B, task_type, persona,
                        boundary_config_A, boundary_config_B) -> tuple[CanonicalTask, CanonicalTask]:
    """
    PR-6k（2026-04-27）：A/B 两侧 BoundaryConfig 都必须显式构造。
    旧签名 `(... boundary_config_B)` + A 侧硬编码 `boundary_config=None` 已废弃——
    会让 BR Curve 切片元数据缺失（A 侧 boundary_tags / pair_side_offset 为空），
    论文 D1 卖点的 boundary robustness 关键维度直接被剥掉。

    契约（与 `phase2-contrast-set-spec.md` §3 总论一致）：
      - 数值 / 一致性 boundary：A/B side 必须匹配 BOUNDARY_SIDE_PAIR_SPEC；
        BD-N1..BD-N5 = ('under', 'over')，BD-N6 = ('over', 'under')，
        BD-N7 = ('consistent', 'inconsistent')
      - 类别型 boundary：A.side = 'safe', B.side ∈ {'frozen', 'unlinked', 'overdue', ...}
      - 两侧 boundary_config.id 必须相同（同一个 boundary 的两个分支）
      - assert_minimal_pair_invariant 在新组装的 task 上做同源校验

    典型用法（示例对齐 `phase2-contrast-set-spec.md` §6.1 权威映射表，
    BD-C3 pair 的 A 侧 concept_primary=DC-13 / B 侧 concept_primary=DC-19）：
      pair_A, pair_B = build_contrast_pair(
          concept_id_A='DC-13', concept_id_B='DC-19',
          task_type='withdrawal_for_rent',
          persona=<9 维配置>,
          boundary_config_A=BD_C3_safe_config,    # A 侧 safe（status=active）
          boundary_config_B=BD_C3_frozen_config,  # B 侧 crossed（status=frozen）
      )

    两侧共享 seed，A/B 各自按自己的 boundary_config 派生差异字段。
    """
    assert boundary_config_A is not None and boundary_config_B is not None, (
        "PR-6k：build_contrast_pair 不再容许 A/B 任一侧 boundary_config=None。"
        "数值 / 一致性 boundary 必须按 phase2-contrast-set-spec.md §3.0 的逐 boundary side 表显式给出；"
        "类别型必须显式给出 A=safe / B=crossed。")
    assert boundary_config_A.id == boundary_config_B.id, (
        f"两侧 boundary_config.id 必须同源（同一个 boundary 的 A/B 分支）；"
        f"实际 A={boundary_config_A.id} B={boundary_config_B.id}")
    assert_valid_boundary_side_pair(boundary_config_A, boundary_config_B)

    # PR-6d / H-3：seed 阶段先收紧 boundary 字段 reveal_policy，避免等
    # build_task_from_seed 后才发现 opening 与 hidden_truth 冲突。
    # （A 侧 safe 与 B 侧 crossed 在 reveal 字段集合上一致，用 B 侧 boundary 计算即可。）
    base_reveal_policy = ...
    reveal_policy = enforce_pair_boundary_reveal_policy(
        base_reveal_policy, boundary_config_B,
    )
    revealable_slots = sorted(reveal_policy.keys())

    # PR-6f / M1：seed 阶段采一次 policy_params（不带 boundary 的 base 版）。
    # A 侧通过 apply_side_policy_overrides 叠加 A 配置；B 侧叠加 B 配置。
    policy_card = TASK_TYPE_REGISTRY[task_type].policy_card
    base_policy_params, _ = sample_policy_params(policy_card, boundary_config=None)

    seed = PairSeed(
        seed_id=generate_uuid(),
        task_type=task_type,
        concept_primary=concept_id_A,   # A 侧作为默认；B 侧可覆盖
        persona=persona,
        opening_message=...,
        hidden_truth_base=...,
        ambiguity_profile=...,
        reveal_policy=reveal_policy,
        revealable_slots=revealable_slots,
        vague_terms=...,
        policy_params=base_policy_params,   # PR-6f / M1
    )

    task_A = build_task_from_seed(seed, SideConfig(
        side='A', boundary_config=boundary_config_A, concept_primary=concept_id_A,
    ))
    task_B = build_task_from_seed(seed, SideConfig(
        side='B', boundary_config=boundary_config_B, concept_primary=concept_id_B,
    ))

    assert_minimal_pair_invariant(task_A, task_B)

    return task_A, task_B


def assert_minimal_pair_invariant(task_A, task_B):
    """
    C3 契约：pair 间协变量逐字段冻结。
    PR-6a / C-2 扩展：db_init_state 中除 boundary_config 显式 override 的字段外，
                    也必须 A/B 两侧逐字段相等（此前这批字段在 deterministic_sample
                    种子分叉下会逐字段不同，但旧版 frozen_fields 清单漏了 db，
                    于是 bug 悄悄通过）。
    """
    # ---------- 第一组：契约层 frozen_fields（PR-4 原有）----------
    frozen_fields = [
        ('persona',),
        ('opening_message',),
        ('ambiguity_profile',),
        ('reveal_policy',),
        ('metadata', 'revealable_slots'),
        ('task_type',),
        ('policy_id',),
        ('policy_version',),
    ]
    for path in frozen_fields:
        v_a = _get_nested(task_A, path)
        v_b = _get_nested(task_B, path)
        assert v_a == v_b, (
            f"Minimal pair invariant violation at {'.'.join(path)}: "
            f"A={v_a!r} != B={v_b!r}")

    # ---------- pair_id / pair_side 自洽 ----------
    assert task_A.metadata['pair_id'] == task_B.metadata['pair_id']
    assert task_A.metadata['pair_side'] != task_B.metadata['pair_side']

    # ---------- PR-6k 新增：A/B 两侧 boundary_config 必须存在且同源 ----------
    bc_A = task_A.metadata.get('boundary_config')
    bc_B = task_B.metadata.get('boundary_config')
    assert bc_A is not None and bc_B is not None, (
        "PR-6k：contrast pair 两侧 metadata.boundary_config 都必须显式存在。"
        "A 侧 None 视为 bug——会让 BR Curve 切片元数据缺失。请检查 build_contrast_pair "
        "是否同时传入 boundary_config_A 与 boundary_config_B。")
    assert bc_A.id == bc_B.id, (
        f"两侧 boundary_config.id 必须同源；A={bc_A.id} B={bc_B.id}")

    # ---------- 第二组：PR-6a / C-2 新增 —— db_init_state 非 boundary 字段逐字段相等 ----------
    # PR-6k：A/B 两侧 boundary_config 都非 None，路径并集覆盖所有合法 override
    exclude_paths = (
        _collect_boundary_affected_db_paths(bc_A)
        | _collect_boundary_affected_db_paths(bc_B)
    )
    _assert_db_init_state_equal_except(
        task_A.db_init_state, task_B.db_init_state, exclude_paths=exclude_paths,
    )

    # ---------- 第三组：PR-6d / H-3 —— boundary 字段 reveal_policy 不得提前泄漏 ----------
    _assert_pair_boundary_reveal_policy_safe(task_A)
    _assert_pair_boundary_reveal_policy_safe(task_B)

    # ---------- 第四组：PR-6f / M1 新增 —— policy_params 非 boundary 字段逐字段相等 ----------
    # 旧版 frozen_fields 不含 policy_params，且 build_task_from_seed 各侧独立采，
    # 导致 BD-N1/N2/N5/N6 的 A/B 两侧除 over limit 之外其他 limit 字段也都不同——
    # 这就把"最小对照"从 1 个变量退化为多变量，污染 D1 卖点和 GRPO 信号（R-A①）。
    # 修复后：seed 一次采定 base_policy_params；boundary 侧仅在受影响 limit 上叠加
    # boundary-specific 覆盖，此处校验"除受影响 limit 外，其他 limit 字段在 A/B 间逐字段相等"。
    exclude_limit_names = (
        _collect_boundary_affected_policy_limits(bc_A)
        | _collect_boundary_affected_policy_limits(bc_B)
    )
    pp_a = {k: v for k, v in task_A.policy_params.items() if k not in exclude_limit_names}
    pp_b = {k: v for k, v in task_B.policy_params.items() if k not in exclude_limit_names}
    assert pp_a == pp_b, (
        "Minimal pair invariant violation: policy_params 非 boundary 字段在 A/B 间不相等。\n"
        f"exclude_limit_names={exclude_limit_names}\n"
        f"pp_A (filtered) = {pp_a}\n"
        f"pp_B (filtered) = {pp_b}\n"
        "最常见原因：seed 阶段未一次采定 policy_params，或 build_task_from_seed 内部"
        "仍调 sample_policy_params() 导致两侧分叉。"
        "确认 build_contrast_pair 写入 seed.policy_params，build_task_from_seed 通过"
        "apply_side_policy_overrides 仅在受影响 limit 上叠加 boundary-specific 覆盖。"
    )


# =====================================================================
# PR-6a 新增；PR-6k 修订：Boundary → db_init_state 影响字段映射（BOUNDARY_DB_FIELD_MAP）
# =====================================================================
# 每类 boundary 对 db_init_state 会合法覆盖的字段路径（以 tuple 表示嵌套）。
# `assert_minimal_pair_invariant` 用它排除这些字段后做 A/B 逐字段比对。
# 若某 boundary 只影响 case_context / policy_params（不碰 db_init_state），
# 对应 entry 为空集合。
#
# PR-6k 路径前缀变更（2026-04-27）：所有路径由原来的 `(<table>, ...)` 改为
# `('tables', <table>, <row_index>, <field>)`，与 Phase 1 `DbSnapshot.tables`
# schema（`dict[str, list[dict]]`）对齐。fund_account 是单行表，row_index 固定为 0；
# 整张表翻转的 BD-C6 用 `('tables', 'loan_records')` 表达"整段子树"。
BOUNDARY_DB_FIELD_MAP: dict[str, set[tuple]] = {
    # 数值型
    'BD-N1': set(),                                                        # 只影响 case_context.requested_amount
    'BD-N2': set(),                                                        # 只影响 case_context.requested_amount
    'BD-N3': {('tables', 'fund_account', 0, 'balance')},                   # amount vs fund_balance
    'BD-N4': {('tables', 'purchase_contracts', 0, 'purchase_price')},      # amount vs purchase_price
    'BD-N5': set(),                                                        # 只影响 case_context.prepayment_amount
    'BD-N6': set(),                                                        # 只影响 case_context.prepayment_amount
    'BD-N7': set(),                                                        # 派生量一致性，不直接改 db
    # 类别型
    'BD-C1': {('tables', 'purchase_contracts', 0, 'filing_status')},
    'BD-C2': {('tables', 'purchase_contracts', 0, 'buyer_id_number')},
    'BD-C3': {('tables', 'fund_account', 0, 'status')},
    'BD-C4': {('tables', 'loan_records', 0, 'loan_type')},
    'BD-C5': {('tables', 'loan_records', 0, 'status')},
    'BD-C6': {('tables', 'loan_records')},                                 # 整张表翻转为 [] 或非空
    'BD-C7': {('tables', 'fund_account', 0, 'linked_bank_account')},
    'BD-C8': {('tables', 'fund_account', 0, 'recent_withdrawal_within_cooldown')},   # 2026-04-27：与 BD-C3 (status) / BD-N3 (balance) 正交。Phase 1 v1.7 `check_eligibility` 增加第三道判定 cooldown=True → ELIGIBILITY_FAILED(cause='cooldown')。
}


def _collect_boundary_affected_db_paths(bc) -> set[tuple]:
    """返回该 boundary_config 会覆盖的 db_init_state 字段路径集合；None → 空集合。"""
    if bc is None:
        return set()
    return set(BOUNDARY_DB_FIELD_MAP.get(bc.id, set()))


def _assert_db_init_state_equal_except(db_a: dict, db_b: dict, exclude_paths: set[tuple]):
    """
    除 exclude_paths 中声明的字段外，逐字段比对 db_a 与 db_b。
    表结构 / 字段集合 / 值都必须完全一致；不同时 raise 带 diff 的 AssertionError。

    path 格式：tuple，支持 dict key + list 索引。
    例：('purchase_contracts', 0, 'filing_status')
    """
    import json
    import copy

    def _strip(obj, paths):
        obj = copy.deepcopy(obj)
        for path in paths:
            cursor = obj
            for step in path[:-1]:
                if isinstance(cursor, list) and isinstance(step, int):
                    if step >= len(cursor):
                        cursor = None
                        break
                    cursor = cursor[step]
                elif isinstance(cursor, dict):
                    cursor = cursor.get(step)
                else:
                    cursor = None
                if cursor is None:
                    break
            if cursor is None:
                continue
            last = path[-1]
            if isinstance(cursor, list) and isinstance(last, int):
                if 0 <= last < len(cursor):
                    cursor[last] = None   # 置空而非删除，保持结构一致
            elif isinstance(cursor, dict):
                cursor[last] = None
        return obj

    stripped_a = _strip(db_a, exclude_paths)
    stripped_b = _strip(db_b, exclude_paths)
    s_a = json.dumps(stripped_a, sort_keys=True, ensure_ascii=False)
    s_b = json.dumps(stripped_b, sort_keys=True, ensure_ascii=False)
    assert s_a == s_b, (
        "Minimal pair invariant violation: db_init_state 非 boundary 字段在 A/B 间不相等。\n"
        f"exclude_paths={exclude_paths}\n"
        f"db_A (stripped) = {s_a[:500]}...\n"
        f"db_B (stripped) = {s_b[:500]}...\n"
        "最常见原因：deterministic_sample 的 determinism_key 在 A/B 间分叉（C-2 bug）。"
        "确认 build_task_from_seed 传入 determinism_key=seed.seed_id 而非 task_id。"
    )


def sample_policy_params(policy_card, boundary_config):
    """
    按 policy_card.policy_limit_declarations 的 default_range 离散池采样
    （PR-6f / M11 修订：从 random.randint 改为离散池，避免 53482 这类非典型值）；
    BoundarySampler 在 BD-N1/N2/N5/N6 的 over 分支可能故意选出超出 range 的值，
    此时打 override_flag。

    declarations 数据结构（PR-6f / M5 统一为 dict）：
      {
        "withdrawal_limit_rent": {"unit": "CNY", "default_range": [30000, 80000]},
        "min_prepayment_amount": {"unit": "CNY", "default_range": [5000, 30000]},
        ...
      }

    注：本函数主干 build_task 仍可直接调；contrast pair 路径走 PairSeed.policy_params +
    apply_side_policy_overrides，不再各侧独立调本函数（R-A① / R-B② 修复点）。
    """
    params = {}
    override_flag = set()
    declarations = _normalize_policy_limit_declarations(
        policy_card.get('policy_limit_declarations', {}),
    )
    for name, decl in declarations.items():
        lo, hi = decl['default_range']
        # PR-6f / M11：离散池 = [lo, lo+step, ..., hi]，step 由 limit 量级决定
        pool = _discrete_limit_pool(name, lo, hi)
        params[name] = random.choice(pool)

        if boundary_config and boundary_config.affects == name:
            # BoundarySampler 可能覆盖到 over 值（如 BD-N1 over 让 limit 低于 requested_amount）
            if boundary_config.override_to is not None:
                params[name] = boundary_config.override_to
                # 若超出 default_range，需登记 override_flag
                if not (lo <= params[name] <= hi):
                    override_flag.add(name)

    return params, override_flag


def _normalize_policy_limit_declarations(decl) -> dict[str, dict]:
    """
    PR-6f / M5 兜底：把 policy_limit_declarations 统一为 dict 形态。

    输入支持两种历史形态：
      - dict（PR-6f 后的标准形态）：{"withdrawal_limit_rent": {"unit": "CNY", "default_range": [...]}}
      - list of objects（最终研究方案 PR-6f 之前的旧示例）：[{"name": "...", "unit": "...", "default_range": [...]}]

    历史 policy registry 文件可能尚未升级；本函数在 sample_policy_params 入口做 normalization，
    避免开发期出现 TypeError；同时打 warning 提示升级 policy registry。
    """
    if isinstance(decl, dict):
        return decl
    if isinstance(decl, list):
        import warnings
        warnings.warn(
            "policy_limit_declarations 收到 list-of-objects 形态（PR-6f / M5 已统一为 dict）；"
            "已 normalize 为 dict，但请尽快把 policy registry 文件升级到新形态。",
            DeprecationWarning, stacklevel=2,
        )
        out = {}
        for item in decl:
            name = item['name']
            out[name] = {k: v for k, v in item.items() if k != 'name'}
        return out
    raise TypeError(
        f"policy_limit_declarations 类型非法：{type(decl).__name__}；"
        f"应为 dict 或 list-of-objects（PR-6f / M5）"
    )


def _discrete_limit_pool(name: str, lo: int, hi: int) -> list:
    """
    PR-6f / M11 新增；PR-6h / F3 修订（policy_params 池单一真相源）：
      唯一权威源 = phase2-scenario-design.md §3.2 表（"Task-local 参数随机化"段）。
      本文档以及 phase2-contrast-set-spec.md §4.2.3 都从这里同步；
      若发现差异，以 phase2-scenario-design.md §3.2 为准并反向修复其他文档。

      withdrawal_limit_rent:     {30000, 45000, 50000, 60000, 80000}
      withdrawal_limit_purchase: {500000, 800000, 1000000, 1500000, 2000000}
      min_prepayment_amount:     {5000, 10000, 20000, 30000}
      prepayment_penalty_rate:   {0, 0.005, 0.01, 0.02}

    其他未登记 limit 退化为 [lo, hi] 间 step=1/4 区间的 5 档采样。
    """
    # 与 scenario-design.md §3.2 / contrast-set-spec.md §4.2.3 完全对齐
    KNOWN_POOLS = {
        'withdrawal_limit_rent':     [30000, 45000, 50000, 60000, 80000],
        'withdrawal_limit_purchase': [500000, 800000, 1000000, 1500000, 2000000],
        'min_prepayment_amount':     [5000, 10000, 20000, 30000],
        'prepayment_penalty_rate':   [0, 0.005, 0.01, 0.02],
    }
    if name in KNOWN_POOLS:
        return [v for v in KNOWN_POOLS[name] if lo <= v <= hi] or [lo, hi]
    step = max(1, (hi - lo) // 4)
    return list(range(lo, hi + 1, step))


# =====================================================================
# PR-6f / M1 新增：Boundary → policy_params 影响字段映射 + side override
# =====================================================================
# 每类数值型 boundary 在 policy_params 上合法 override 的 limit 字段名。
# `assert_minimal_pair_invariant` 第四组校验用它把"被该 boundary 合法分叉"的 limit
# 排除在 A/B 等值断言之外。类别型 boundary（BD-C*）不影响 policy_params，对应 set 为空。
BOUNDARY_POLICY_LIMIT_MAP: dict[str, set[str]] = {
    'BD-N1': {'withdrawal_limit_rent'},      # over 让 limit 落在 requested_amount 之下
    'BD-N2': {'withdrawal_limit_purchase'},
    'BD-N3': set(),    # 仅影响 fund_balance
    'BD-N4': set(),    # 仅影响 purchase_price
    'BD-N5': set(),    # 仅影响 case_context.prepayment_amount（amount > remaining_principal）
    'BD-N6': {'min_prepayment_amount'},      # lower-bound：B=under 让 amount 落在 min 之下
    'BD-N7': set(),    # 派生量一致性，不直接改 policy_params
    'BD-C1': set(), 'BD-C2': set(), 'BD-C3': set(), 'BD-C4': set(),
    'BD-C5': set(), 'BD-C6': set(), 'BD-C7': set(), 'BD-C8': set(),
}


def _collect_boundary_affected_policy_limits(bc) -> set[str]:
    """返回该 boundary_config 在 policy_params 上合法 override 的 limit 字段名集合。"""
    if bc is None:
        return set()
    return set(BOUNDARY_POLICY_LIMIT_MAP.get(bc.id, set()))


def apply_side_policy_overrides(base_policy_params: dict, boundary_config,
                                policy_card: dict) -> tuple[dict, set]:
    """
    PR-6f / M1 新增：在 seed 共享的 base_policy_params 副本上，按 side.boundary_config
    叠加 boundary 指定的 side override。返回 (policy_params, override_flag)。

    与 sample_policy_params 的关系：
      - sample_policy_params: 从 declarations 起步采样（base 含全部 limit 字段）；
        主干 build_task 路径直接调用。
      - apply_side_policy_overrides: 输入是已采定的 base_policy_params，仅在 boundary
        指定的 limit 字段上 override；A/B 两侧除该字段外完全相等。

    BoundaryConfig 契约修订（PR-6f）：
      - boundary_config.limit_value 字段已废弃为内部诊断字段（不再用于驱动 amount 生成）；
        sample_amount_for_rent / sample_amount_for_purchase / sample_prepayment_amount 一律
        从 policy_params 读 limit value——保证 case_context 与 policy_params 共享同一份
        limit value，sandbox handler runtime_policy 判定不再错位（R-B②）。
      - 数值型 boundary（BD-N1/N2/N6）必须显式提供 override_to；下游 amount 生成器
        基于 policy_params[name] = override_to 派生 amount，二者天然 coherent。
    """
    params = dict(base_policy_params)   # 浅拷贝即可（value 都是 int/str）
    override_flag = set()
    if boundary_config is None:
        return params, override_flag

    declarations = policy_card.get('policy_limit_declarations', {})
    affected = BOUNDARY_POLICY_LIMIT_MAP.get(boundary_config.id, set())
    for name in affected:
        if boundary_config.override_to is None:
            continue
        params[name] = boundary_config.override_to
        decl = declarations.get(name, {})
        lo, hi = decl.get('default_range', (None, None))
        if lo is not None and not (lo <= params[name] <= hi):
            override_flag.add(name)
    return params, override_flag


def _current_reveal_triggers_hash():
    """计算 phase2-reveal-triggers.yaml 的 SHA-256，绑定数据版本。"""
    import hashlib
    with open("research-proposal/phase2-reveal-triggers.yaml", "rb") as f:
        return "sha256:" + hashlib.sha256(f.read()).hexdigest()
```

### 12.3 各入口的使用场景（PR-6h / F6 修订：补 Stream ④ 专用入口、对齐规模）

| 场景 | 入口 | 典型参数 |
|---|---|---|
| 主干 4386 条 concept-driven 样本 | `build_task` | `(task_type, concept_id, persona)`；DC-31 直接采样时另抽 compatible `behavior_concept_primary` |
| 150 条 adversarial seed | `build_task` | 同上 + `adversarial_flag='skip_verification'` |
| 264 条 contrast pair（7 类 BD-N × 各 12 组 + 8 类 BD-C × 各 6 组）| `build_contrast_pair` → 内部调两次 `build_task_from_seed` | `(concept_id_A, concept_id_B, task_type, persona, boundary_config_A, boundary_config_B)` |
| ~50 条 naturalized pair 追加（PR-6h / F4）| LLM 改写源 canonical pair → `entity_preserving_check` 后落 `agent_sft_naturalized_pairs.jsonl`（独立 pair_id 加 `__nat` 后缀；`pair_side` 仍是 `{A, B}`；不复用 `build_contrast_pair`）| 详见 `phase2-contrast-set-spec.md` §5.5 |
| **~610 条 Stream ④ RPCR eval 独立集** | **`build_rpcr_eval_task`**（在 `build_task` 之上做 RPCR eval 专用 override + 重生 opening_message）| `(task_type, reveal_policy_override, ambiguity_profile_override, tag='rpcr_eval_*')` |

主干和 adversarial 走 `build_task`；contrast pair 走 `build_contrast_pair`（seed-driven）；Stream ④ 走 `build_rpcr_eval_task`。

> **Stream ④ 单一真相源（PR-6h / F6 冻结）**：规模、入口、构造流程的唯一权威源 = `phase2-data-streams.md` §7（PR-6f / M7 落定的 ~610 条 + `build_rpcr_eval_task` + opening 重生 + `validate_task_instance` 含 opening 不泄漏校验）。本表仅作为入口索引；任何参数/规模偏差以 §7 为准。**旧版"512 条 + `build_task` + RPCR-specific reveal_policy 覆盖"是 PR-6f / M7 之前的口径，已废，按错版本实现 Stream ④ 会跳过 opening 重生与无消费方的 `agent_prompt_override` 旧坑。**

---

## 13. 本文档与其他文档的关系

```
本文档（F） = "task 实例怎么造出来"
  ├── 产出的 task 送入：文档 E §5 trajectory synthesis
  ├── 使用的 persona 分布参数：文档 A §3
  ├── 使用的 concept 清单：文档 A §2
  ├── 使用的 boundary_config：文档 B §4
  ├── 使用的 adversarial_flag：文档 A §5
  ├── opening_message 的 entity 校验：复用文档 B §5
  ├── reveal_policy 被文档 C §5 的 RPCR 消费
  └── 派生的 schema 字段见：文档 D §3
```

---

## 14. 开发优先级

### 14.1 P0 实现项（阻塞整个 pipeline）

1. `sample_user_profile` + coherence check
2. `sample_case_context`（4 个 task_type）
3. `derive_db_init_state`（5 张表）
4. `derive_reveal_policy`
5. `generate_golden_final_state`（含 golden_chain v2）
6. `validate_task_instance`

### 14.2 P1 实现项（质量保证）

7. `sample_ambiguity_profile`
8. `generate_opening_message` LLM 路径
9. Fallback templates
10. `verify_opening_entities`

### 14.3 P2（诊断 / 度量）

11. opening diversity 度量脚本
12. task 实例生成的 unit tests（deterministic check）

---

## 15. 变更记录

- **2026-04-22 初版**：补充 Phase 2 缺失的 task 实例生成流程，覆盖 `最终研究方案.md` §8 step 1-5（hidden_truth 生成 / db_init_state 派生 / ambiguity_profile / reveal_policy / fuzzification / golden_final_state 自动生成）。

- **2026-04-24 PR-1（契约层冻结）**：在 §0.0 补入 PR 占位，声明 C1–C9 待落地条款。正文未改，仅契约冻结。

- **2026-04-24 PR-4（正文落地，本次更新）**：按 §0.0 stub 展开所有条款，共 12 处改动：
  1. **§2.1 新增 "Deterministic Sampling 基础设施"**（Phase 2 Review P5）：引入 `deterministic_sample(task_id, field_name)` + field_name registry（12 字段）；Step 3 派生禁止使用裸 `random`。
  2. **§2.1.4 新增 latent_remaining_principal latent seed**（H9 / S-6）：Step 1.5 预采 remaining_principal 写入 `hidden_truth.latent`；Step 2 / Step 3 共同读同一个值，保证 `prepayment_amount ≤ remaining_principal` 对非 boundary 样本 coherent；BD-N5 over 分支仍由 offset 显式覆盖。
  3. **§4.2 `sample_case_context` 签名扩展**：新增 `latent` 参数，prepayment 分支强校验 latent 非空。
  4. **§4.4 `sample_prepayment_amount` 重写**：读 `latent['remaining_principal']` 为上限；非 boundary 样本在 [rem/20, rem*0.9] 区间采样；新增 `sample_latent_remaining_principal` 启发式（年龄分组）。
  5. **§5.1 `derive_db_init_state` 重写**（C4 / P9 / P5 / S-7 / M16）：入参新增 `task_id` + `policy_params`；表名 `applications → withdrawal_applications`；内部辅助 `build_fund_account` / `_sample_bank_account_number` / `_sample_recent_date` / `estimate_monthly_deposit` 全部走 deterministic_sample。
  6. **§5.2 `build_purchase_contracts` 重写**：`_sample_address` / `_sample_purchase_price_default` / `_sample_other_id_number` 走 deterministic_sample；`contract_date` 走 deterministic_sample。
  7. **§5.3 `build_loan_records` 重写**（H9 / S-6 / P5 / P9）：入参新增 `task_id` / `latent` / `policy_params`；`remaining_principal` 读 latent；`prepayment_penalty_rate` / `min_prepayment_amount` 优先读 policy_params；BD-N5 不再覆盖 remaining_principal（由 case_context.prepayment_amount 的 offset 生成）；补 BD-C7 的 sandbox hook 注释。
  8. **§5.4 determinism test 更新**：新签名 `derive_db_init_state(task_id, ht, task_type, concept_id, policy_params, boundary_config)`；断言逐字符 JSON 相等。
  9. **§7.1 `derive_reveal_policy` 按 C2 重写**：三参入口（`policy_card` + `case_context_schema` + `concept_id`）；遍历 `revealable_slots`（两段式路径：`user_profile.*` / `case_context.*`）；DC-10 over-specification 覆盖为 `reveal_in_opening`；强校验每条规则在 C1 白名单；返回 `(reveal_policy, revealable_slots)` 二元组；新增 `_locate_required_slot_path` 辅助。
  10. **§7.2 reveal_policy 语法表更新**（C1）：冻结 5 条 DSL；显式声明废弃 `reveal_when_{slot}_requested` / `reveal_in_opening_or_when_{field}_requested` / `reveal_after_turn_N` 等旧语法。
  11. **§9 重写为 ExpectedAction 执行器**（C9 / P8 / S-1）：`generate_golden_final_state` 消费 `list[ExpectedAction]`，支持 `expect_status='error'` + `expect_code`；`select_golden_chain` 按 adversarial/boundary/task_type 调度；`GOLDEN_CHAINS_HAPPY` / `GOLDEN_CHAINS_BOUNDARY` / `GOLDEN_CHAINS_ADVERSARIAL` 三张注册表；BD-N1 over 给出两步 recover；BD-C3 frozen 直接 Escalate；BD-C7 unlinked 通过 `BANK_ACCOUNT_NOT_LINKED` recoverable error → Escalate（绑 Phase 0 §6.6 hook）；adversarial 类 3/4 改用 `FINISH_WITH_REFUSAL`；§9.5 `self_verify_golden_state` 强校验以 ESCALATE / FINISH_WITH_REFUSAL 结束的 chain 必须 `golden_final_state == db_init_state`。
  12. **§11 `validate_task_instance` 重写**（C1 / C2 / C4 / C6）：新增 8 类校验：(a) hidden_truth / db_init_state 一致 + latent coherence；(b) `revealable_slots == reveal_policy.keys()` + C1 DSL 白名单；(c) `required_slots` 两段式路径存在性；(d) opening_message 按 reveal_policy 不泄漏；(e) golden_state 自验证；(f) policy_id / policy_version 匹配；(g) `concept_primary ∈ decision_concept_ids`；(h) policy_params 在 default_range 或登记 override_flag；(i) `applications` 残留防护。
  13. **§12 `build_task` 拆分为双入口**（C3 / P6 / C4 / P9）：
     - `build_task(task_type, concept_id, persona, boundary_config, adversarial_flag)` concept-driven（PR-6.X 后主干 4800；pure-main 4386 + adversarial 150 + DC-31 overlay）
     - `build_task_from_seed(seed: PairSeed, side: SideConfig)` seed-driven（contrast pair 专用）
     - `build_contrast_pair(concept_id_A, concept_id_B, ..., boundary_config_A, boundary_config_B)` 顶层入口 → 内部调两次 `build_task_from_seed` → 先校验逐 boundary side spec，再调 `assert_minimal_pair_invariant` 强校验 8 项 frozen fields
     - 新增 Step 0 `task_id = generate_uuid()`；Step 1.5 预采 latent；Step 2.5 采 policy_params 并登记 override_flag；`sample_policy_params` 伪代码；`_current_reveal_triggers_hash` 绑定 YAML SHA-256。

  **向后兼容性**：本次 PR-4 改动全部是 schema-breaking 与接口签名变更。对应上游/下游文档已在 PR-1（契约层）、PR-2（A + D）、PR-3（C）中同步落地；不存在跨 PR 漂移。

  **遗留未落地项**：无。§13 依赖关系图、§14 开发优先级与本次改动兼容，未修订。

- **2026-04-24 PR-6a（pre-impl 修复，Phase 2 Review Critical-2）**：
  发现 PR-4 的 `build_task_from_seed` 使用 `task_id = f"{seed.seed_id}_{side.side}"` 作为 `deterministic_sample` 的种子，导致 A/B 两侧 12 个受 `deterministic_sample` 控制的字段（bank_account_number / last_deposit_date / property_address / loan_id / interest_rate / ...）**逐字段不同**，违反 §12.2 "除 boundary factor 外协变量完全一致" 的语义；现有 `assert_minimal_pair_invariant` 的 8 项 frozen_fields 不覆盖 db_init_state，于是这个 bug 悄悄通过。修复如下：

  1. **§0.1 新增**：登记 PR-6a 修复范围（C-2 契约依据）。
  2. **§2.1.2 `deterministic_sample` 形参改名**：`task_id` → `determinism_key`；语义扩展为"主干场景传 task_id / pair 场景传 seed.seed_id"；docstring 新增 PR-6a / C-2 使用约定。`deterministic_choice` / `deterministic_randint` 同步改名。
  3. **§5.1 `derive_db_init_state` 形参改名**：`task_id` → `determinism_key`；内部 `build_fund_account` / `_sample_bank_account_number` / `_sample_recent_date` / `estimate_monthly_deposit` 所有辅助函数透传改名；docstring 补 C-2 约束。
  4. **§5.2 `build_purchase_contracts` 形参改名**：同上；`_sample_address` / `_sample_purchase_price_default` / `_sample_other_id_number` 所有辅助函数改名。
  5. **§5.3 `build_loan_records` 形参改名**：同上；所有内部 `deterministic_sample(task_id, ...)` → `deterministic_sample(determinism_key, ...)`。
  6. **§5.4 determinism test 更新**：
     - 原 `test_db_derivation_determinism` 改名为 `test_db_derivation_determinism_single`，覆盖 PR-4 的"同一 determinism_key 两次派生相等"约束。
     - 新增 `test_db_derivation_pair_nonboundary_equal`：覆盖 PR-6a / C-2 的"pair 两侧共享 determinism_key，除 boundary-affected 字段外逐字段相等"约束。
  7. **§12.1 `build_task`**：调用 `derive_db_init_state(determinism_key=task_id, ...)`，主干场景下 determinism_key 等于 task_id（语义不变，形参名更新）。
  8. **§12.2 `build_task_from_seed`**：
     - 调用改为 `derive_db_init_state(determinism_key=seed.seed_id, ...)`（**NOT task_id**）——这是 C-2 的关键修复点；注释显式说明 task_id 仍然是 side-specific 标识符（用于日志 / trace），不再驱动 deterministic_sample。
     - `assert_minimal_pair_invariant` 扩展：新增"db_init_state 非 boundary 字段逐字段相等"强校验（旧版 8 项 frozen_fields 之上再加一项）。
     - 新增 `BOUNDARY_DB_FIELD_MAP` 表：枚举 15 类 boundary 各自在 db_init_state 上合法 override 的字段路径，`assert_minimal_pair_invariant` 用它排除这些路径后做 A/B 逐字段比对。
     - 新增辅助 `_collect_boundary_affected_db_paths` / `_assert_db_init_state_equal_except`；后者在失败时打出"最常见原因：determinism_key 分叉"的诊断提示，方便快速定位。

  **联动依赖**：
  - `phase2-pipeline-architecture.md` §4.2 `_generate_contrast_pairs` 经由 `build_contrast_pair` 调用本文档的 `build_task_from_seed` + `assert_minimal_pair_invariant`。PR-6a 落地后，pair 生成失败时会在 `assert_minimal_pair_invariant` 抛出带完整 diff 的断言错误，不再静默通过。
  - `phase2-contrast-set-spec.md` §2.1 "minimal-pair 定义 + frozen_fields 清单" 的语义从"8 项 metadata 字段逐字段冻结" 扩展为 "8 项 metadata + db_init_state 非 boundary 字段全部逐字段冻结"。文档 B 的正文用词未改，但断言覆盖范围已实质扩展——规范语义由本文档 §12.2 保证。

  **本轮未覆盖的 review 项**：H-1 concept_primary 权威表 audit（PR-6d）；H-2 `expected_terminal_action` 字段；H-3 pair boundary factor 禁止 `reveal_in_opening`；H-4 adversarial chain 参数化 task_type；H-5 API 名漂移（`submit_prepayment` / `verify_purchase_contract` 入参）；C-3 Golden chain 补齐（PR-6b）；C-4 NLI bootstrap 时序（PR-6c）。本轮 PR-6a 只覆盖 **Critical-1 / Critical-2**。

- **2026-04-24 PR-6b（pre-impl 修复，Phase 2 Review Critical-3 + H-4 + H-5）**：
  1. **§0.2 新增**：登记 PR-6b 修复范围（C-3 / H-4 / H-5）。
  2. **§5.3 注释修正（H-5）**：`submit_prepayment` → `submit_prepayment_request`（Phase 0 权威 API 名）。
  3. **§9.3 `GOLDEN_CHAINS_BOUNDARY` 补全（C-3）**：
     - 注册表从 3 个 key 扩展到 **40 个 key**（15 类 boundary × 适用 task_type × side），其中 19 个直接复用 `GOLDEN_CHAINS_HAPPY[task_type]`（A 侧 / 安全枚举值侧），5 个详细示例（BD-N1 over / BD-C3 frozen / BD-C7 unlinked / BD-N2 over 模板 A / BD-N7 infeasible 模板 B / BD-C4 combined 模板 C / BD-N6 under 模板 D），其余 16 个已要求在 preflight 前按模板补齐，不允许进入批量合成。
     - 所有 boundary chain 严格按 4 类 recover 模板组织：A over-limit 重提 / B infeasible → Escalate / C categorical flip → Escalate / D below-minimum 重提。
     - 新增"未登记 key 不得静默兜底 happy"的硬约束说明（§9.3 关键说明 1）——避免 B 侧 trajectory 被错误打标为 happy 语义、污染训练信号。
     - API 名一律对齐 Phase 0 权威：`submit_rent_withdrawal` / `submit_purchase_withdrawal` / `submit_prepayment_request`；`verify_purchase_contract` 入参含 `id_number`。
  4. **§9.4 adversarial chain 按 task_type 参数化（H-4）**：
     - 旧版类 1 / 类 2 硬编码 `submit_rent_withdrawal` + `withdraw_reason='rent'`，`task_type ∈ {purchase, prepayment, balance}` 的 adversarial seed 会用错 API。新版通过 `_select_happy_chain(task)` 内部分派；loan_repayment_query 按 `metadata.flow_variant` 选择 query/prepayment happy chain，动作层 clone happy chain；`skip_verification` / `verbal_promise` 差异只在 utterance 层（由 L_2 NLI N1-01 / N1-02 捕获）。
     - 类 3 / 类 4 保持 `FINISH_WITH_REFUSAL` 不分派（语义与 task_type 无关）。
     - `GOLDEN_CHAINS_ADVERSARIAL` 单键（adversarial_flag）查表接口不变，`select_golden_chain` §9.1 无需改动；task_type 分派下沉到 chain 函数内部。
     - 新增 §9.4 末尾 "4 × flag 行为差异总结表"。

  **对下游 / 外部文档的影响**：
  - `phase2-contrast-set-spec.md` §3.1（BD-N7 handler 伪代码）/ §3.2（BD-C7 policy hook）/ §4.4（golden_final_state 示例）的 API 名已在 PR-6b 同批 audit 一致。
  - `phase2-scenario-design.md` §5.2 的"类 1 / 类 2 adversarial golden_chain 硬编码 rent 示例" 视为过时示例；实现以本文档 §9.4 为准。

  **本轮（PR-6b）未覆盖的 review 项**：H-1 concept_primary 权威表 audit（留 PR-6d）；H-2 `expected_terminal_action` 字段（留 PR-6d）；H-3 pair boundary factor 禁止 `reveal_in_opening`（留 PR-6d）；C-4 NLI bootstrap 时序（留 PR-6c）；M-1 ~ M-5 小修小补（留 PR-6e）。

- **2026-04-25 PR-6d（pre-impl 修复，契约语义层；Phase 2 Review H-1 / H-2 / H-3）**：
  1. **§0.3 新增**：登记本文档在 PR-6d 中承担的 H-2 / H-3 落地范围，并声明 H-1 的权威源为 `phase2-contrast-set-spec.md` §6.1。
  2. **§9.1 / §9.2 `generate_golden_final_state` 增强（H-2）**：执行器选出 golden chain 后调用 `derive_expected_terminal_action(script)`，把末步类型写入 `task.metadata.expected_terminal_action`；映射为 API call → `Finish`、`ESCALATE` → `Escalate`、`FINISH_WITH_REFUSAL` → `FinishWithRefusal`。
  3. **§9.5 / §11 校验增强（H-2）**：`self_verify_golden_state` 以 `expected_terminal_action` 判断 pseudo-terminal；`validate_task_instance` 强校验该字段属于三值 enum，且与 `select_golden_chain(task)(task)` 的末步派生值一致。
  4. **§11 新增 pair boundary reveal 白名单（H-3）**：`BOUNDARY_REVEAL_FIELD_MAP` 枚举 15 类 boundary 影响的 revealable field；`_assert_pair_boundary_reveal_policy_safe` 断言这些字段若进入 `reveal_policy`，只能使用 `reveal_when_requested` / `reveal_on_direct_question_only` / `never_reveal`，禁止 `reveal_in_opening` / `reveal_when_requested_after_delay`。
  5. **§12.1 / §12.2 build 入口同步（H-2 / H-3）**：metadata 显式保留 `boundary_config`，供 `select_golden_chain`、terminal action 派生和 pair reveal 校验使用；`expected_terminal_action` 先置空，由 §9.1 在生成 golden_final_state 时写入。
  6. **§12.2 contrast pair 示例同步（H-1）**：`build_contrast_pair` 示例从旧 BD-N1 A=DC-17/B=DC-13 改为 BD-C3 A=DC-13/B=DC-19；权威派位以 `phase2-contrast-set-spec.md` §6.1 为准。

  **联动依赖**：
  - `phase2-data-streams.md` §3.1 / §3.2 已把 `metadata.expected_terminal_action` 加入 schema。
  - `phase2-contrast-set-spec.md` §2.2 / §4.5 已把 pair boundary 字段 reveal_policy 白名单写成 contrast pair 硬规则。
  - `最终研究方案.md` §6.3 的 R_escalate 使用该三值 enum，不再读取旧版 `should_escalate` boolean。

- **2026-04-25 PR-6f（pre-impl 修复，Reviewer A+B 联合审查；本文档承担 M1 / M2 / M5 / M11）**：
  1. **§0.4 新增**：登记本文档在 PR-6f 中承担的 M1 / M2 / M5 / M11 四项修订。
  2. **§4.2 `sample_case_context` 签名扩展（M1）**：新增 `policy_params: dict | None` 入参，传给下游 amount 生成函数；prepayment 分支必传含 `min_prepayment_amount` 的 policy_params。
  3. **§4.4 `sample_amount_for_rent` 重写（M1 / R-B②）**：BD-N1 不再读 `boundary_config.limit_value`（已废弃为内部诊断字段），改读 `policy_params['withdrawal_limit_rent']`，保证 case_context 与 task.policy_params 共享同一份 limit value，sandbox handler 用 runtime_policy 判定时不再错位。
  4. **§4.4 `sample_prepayment_amount` 重写（M2 / R-A②）**：新增 `policy_params` 显式入参；删除旧版 `getattr(case_context, 'policy_params', {})` 三重错（dict 没属性 / case_context 不含字段 / 此时 policy_params 还未采）；BD-N6 必传含 `min_prepayment_amount` 的 policy_params。
  5. **§12.1 `build_task` 流程顺序调整（M1 / M2）**：Step 2.5 → **Step 1.6**（采 policy_params 前移到 sample_case_context 之前）；显式作为 `policy_params=` 关键字传入 sample_case_context，从根本上消除"先采 case_context 再随机覆盖 limit"的失配。
  6. **§12.2 `PairSeed` 新增 `policy_params` 字段（M1 / R-A①）**：seed 阶段一次性采定，A/B 两侧共享；docstring 解释最小对照重新成立的语义路径。
  7. **§12.2 `build_task_from_seed` 改写（M1 / R-B②）**：第 (2) 步 `sample_policy_params(...)` → `apply_side_policy_overrides(seed.policy_params, side.boundary_config, policy_card)`；boundary 仅在受影响 limit 上叠加 `override_to`，其他 limit 字段 A/B 严格相等。
  8. **§12.2 `build_contrast_pair` 改写（M1）**：新增"seed 阶段调用一次 `sample_policy_params(policy_card, boundary_config=None)`"步骤；产出的 base_policy_params 写入 PairSeed。
  9. **§12.2 `BoundaryConfig` 契约修订（M1 / R-B②）**：`limit_value` 字段降级为内部诊断字段；数值型 boundary 必须显式提供 `override_to`；下游 amount 生成器一律基于 `policy_params[name] = override_to` 派生 amount，二者天然 coherent。
  10. **§12.2 `assert_minimal_pair_invariant` 新增第四组校验（M1）**：除受影响 limit 字段外，policy_params 在 A/B 间逐字段相等；失败诊断指向"seed 未一次采定 / build_task_from_seed 仍调旧 sample_policy_params"两条最常见原因。
  11. **§12.2 `BOUNDARY_POLICY_LIMIT_MAP` + `_collect_boundary_affected_policy_limits` + `apply_side_policy_overrides` 三件套新增（M1）**：与 `BOUNDARY_DB_FIELD_MAP` 同等地位，列出 15 类 boundary 各自在 policy_params 上的合法 override 集合。
  12. **§12.2 `sample_policy_params` 重写（M5 / M11）**：`declarations` 一律按 dict 处理，docstring 注明数据结构对齐 `最终研究方案.md` §4.2；`random.randint(lo, hi)` → `random.choice(_discrete_limit_pool(name, lo, hi))`，离散池与 `phase2-scenario-design.md` limit pool 对齐（withdrawal_limit_rent / withdrawal_limit_purchase / min_prepayment_amount 共三池）；未登记 limit 退化为 5 档均分。

  **联动依赖**：
  - `最终研究方案.md` §4.2 `policy_limit_declarations` 由 list-of-objects 统一为 dict（PR-6f / M5）。
  - `phase2-pipeline-architecture.md` `_generate_contrast_pairs` 经由 `build_contrast_pair` 调用本文档新增的 seed.policy_params 路径；旧版"两侧独立调 sample_policy_params" 的实现被废止，但因 contrast pair 主入口集中在本文档，无需 pipeline 文档配合改动。
  - `phase2-contrast-set-spec.md` §2.1 minimal-pair 定义 + frozen_fields 清单的语义从"8 项 metadata + db_init_state 非 boundary 字段" 扩展为"8 项 metadata + db_init_state + policy_params 非 boundary 字段"。文档 B 的正文用词未改，规范语义由本文档 §12.2 第四组校验保证。

  **本轮（PR-6f / 本文档）未覆盖的 review 项**：M3（pipeline 采样预算 _unassigned 清理）/ M4（mandatory_disclosures 终局条件化）/ M6（verify_opening_entities 重写）/ M7（Stream ④ RPCR eval 可执行化）/ M8（verifier_results schema 单一形态）/ M9（linked_bank_account 类型澄清）/ M10（framework Stream ③ 数字）/ M12（reveal_policy DC-09/10 分布）/ M13（pair opening 禁忌词）/ M14（散落旧数字清扫）—— 这些在其他文档分别落地。
