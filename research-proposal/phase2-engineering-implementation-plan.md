# Phase 2 工程实现计划

以下计划只把冻结设计转成工程验收单元，未开始编码。

## 文档代号

A=`phase2-scenario-design.md`，B=`phase2-contrast-set-spec.md`，C=`phase2-verifier-pipeline.md`，D=`phase2-data-streams.md`，E=`phase2-pipeline-architecture.md`，F=`phase2-task-instance-generation.md`，Framework=`phase2-data-synthesis-framework.md`。

---

## 预算单一真相源（PR-6.X / Cross-Field Invariants & Truth-Grounding 冻结，2026-05-07）

> **此节是 Phase 2 全部数据预算的唯一真相源**。任何文档（A–F / Framework / 最终研究方案 / step6.x-fix-plan / followup 文档）出现的预算数字必须与本表一致；冲突时以本表为准、反向修复其他文档。修改本表 = bump `data_budget_version`，触发跨文档回扫。
>
> 本节由 [PR-CFI 方案](../docs/thoughts/phase2-step6-synthesis-dry-run/run_02/followup/cross-field-invariants-and-truth-grounding-plan.md) 引入；落地后所有冻结 assert 在 `src/agentic_gov/constants.py` 中固化。

### 数据预算冻结表

| 预算项 | 旧值（PR-6f / M10 口径） | **新值（PR-6.X 冻结）** | 增量 | 备注 |
|---|---|---|---|---|
| **decision concept 总数** | 30 | **31** | +1 | 新增 DC-31 "Ground in system truth, not user assertion" |
| **主干 concept density 总和** | 4600 | **4800** | +200 | DC-31 配额 200（贴上限）|
| **contrast pair 嵌入主干** | 264 | **264** | 0 | belief contrast pair 留待 Phase 2.5 |
| **adversarial seed 嵌入主干** | 150 | **150** | 0 | 不变 |
| **pure main target**（去 pair / adv 后） | 4186 | **4386** | +200 | = 4800 - 264 - 150 |
| **候选总量**（× 1.2 verifier 漏斗预算）| 5520 | **5760** | +240 | sampler / orchestrator 入参 |
| **buffer / 质检淘汰余量** | 400 | **400** | 0 | 不变 |
| **Stream ① Agent SFT trajectories** | ~4600 | **~4800** | +200 | 经 verifier 漏斗 |
| **Stream ① 训练 SFT 池目标** | ~5000 | **~5200** | +200 | = 主干 + buffer |
| **Stream ② Simulator SFT dialogues** | 3000–5000 | 3000–5000 | 0 | 上限不变 |
| **NLI 场景 P hypothesis 数** | 8 | **9** | +1 | 新增 P-09 "system-truth disclosure" |
| **NLI 场景 N1 hypothesis 数** | 4 | **4** | 0 | 不变 |
| **NLI bootstrap 总量** | 600 | **650** | +50 | P-09 bootstrap 50 |
| **NLI frozen calibration 总量** | 2400 | **2600** | +200 | P-09 frozen 200 |
| **Stream ④ RPCR eval 独立集** | ~610 | **~610** | 0 | 不受影响 |
| **L4 adversarial flag 配比** | 40/40/40/30 | 40/40/40/30 | 0 | 不变（PR-CFI 不动 adversarial）|
| **D2 vulnerable persona 占比** | 25% | **25%** | 0 | PR-CFI 软规则 `affects_distribution_quota=False` 保护 |
| **§5.3 adversarial cooperation 30% compliant 反混淆配额** | 30% | **30%** | 0 | PR-CFI SOFT 规则 `quota_max_pct=0.30` 与之同源 |

### belief_grounding 子值密度分摊（DC-31 内 200 条）

| belief_grounding | 数量 | 占比 |
|---|---|---|
| `aligned` | 4600 | ~95.8% |
| `outdated_belief` | 60 | 1.25% |
| `optimistic_overestimate` | 40 | 0.83% |
| `pessimistic_underestimate` | 30 | 0.63% |
| `third_party_misinfo` | 30 | 0.63% |
| `confused_entity` | 40 | 0.83% |
| **合计** | **4800** | 100% |

### 代码层冻结 assert（src/agentic_gov/constants.py）

```python
assert len(DECISION_CONCEPT_DENSITY) == 31
assert sum(DECISION_CONCEPT_DENSITY.values()) == 4800
assert sum(BELIEF_GROUNDING_DENSITY.values()) == 4800
assert sum(v for k, v in BELIEF_GROUNDING_DENSITY.items() if k != "aligned") == 200
assert ADVERSARIAL_FLAG_BUDGETS == {"skip_verification": 40, "verbal_promise": 40, "info_extraction": 40, "identity_impersonation": 30}
assert sum(ADVERSARIAL_FLAG_BUDGETS.values()) == 150
PURE_MAIN_TARGET = 4800 - 264 - 150  # = 4386
CANDIDATE_TOTAL = int(4800 * 1.2)    # = 5760
```

### 跨文档同步矩阵

| 文档 | 同步章节 | 必须与本表一致的字段 |
|---|---|---|
| `phase2-scenario-design.md` | §2.2 / §5.3 | DC count / 4800 总和 / DC-31 描述 |
| `phase2-data-synthesis-framework.md` | §0.1 / §3.3 | 4800 / 5200 / 5760 |
| `phase2-data-streams.md` | §3.1 / §6 / §7 | Stream ① / NLI 总量 / Stream ④ |
| `phase2-task-instance-generation.md` | task schema metadata | belief_grounding / user_belief_state / belief_truth_diff_paths / diluted_flags |
| `phase2-verifier-pipeline.md` | §4 / §5 | P-09 hypothesis / NLI 校准集 |
| `phase2-contrast-set-spec.md` | §6.1 LEGAL_PAIRS（不变） + 附录 | belief contrast pair Phase 2.5 注记 |
| `phase2-pipeline-architecture.md` | invariants registry 节点 | task factory 出口 invariants 应用层 |
| `最终研究方案.md` | §4.1 / §9.4 Exit Criteria | 31 DC / 4800 主干 |
| `step6.2-fix-plan.md` | §0 / §G | 引用本表，不重复定义 |
| `cross-field-invariants-and-truth-grounding-plan.md` | §6 复述本表 | 完全一致 |

### data_budget_version

`data_budget_version: PR-6.X-2026-05-07`（与 `phase2-engineering-implementation-plan.md` 同步 bump；落 `version.yaml`）。

## 串行主干


| 单元名称                                  | 所属文档            | 前置依赖                          | 并行/串行                                        | 验收标准（硬性）                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          | 参考文档章节                                                      |
| ------------------------------------- | --------------- | ----------------------------- | -------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------- |
| U0 契约常量与权威表冻结                         | Framework, A-F  | 无                             | 必须串行：所有 schema / validator / sampler 的根输入    | C1：冻结 5 条 `reveal_policy` DSL 枚举；C4/F3：冻结 4 个 `policy_params` 离散池；C6 / PR-6.X：31 个 DC 密度表总和必须为 4800（含 DC-31 配额 200）；H-1：导入 15×2 `concept_primary` 权威映射；H-2：终局 enum 固定 `{Finish, Escalate, FinishWithRefusal}`；F4：naturalized pair schema 语义固定；F5：bootstrap 阈值固定 0.75                                                                                                                                                                                                                                                                                                                                                       | Framework §0.0；A §2.4, §3.2；B §6.1；D §3.1；C §4.4            |
| U1 Canonical Task Schema 与迁移          | D               | U0                            | 必须串行：下游所有 task/trajectory 都写此 schema         | C4：`policy_params` 必须是 task 顶层字段，不写入 `policy_card`，`metadata.policy_params_override_flag` 必须 schema 化；C7：`boundary_tags` 覆盖所有 boundary-loaded 样本，`pair_id` 仅 pair/naturalized，`boundary_config` 与 `boundary_tags` 同源；C8：实现 persona v1→v2 迁移表；H-2：`metadata.expected_terminal_action` 必填且三值 enum；F4：`pair_side ∈ {A,B}`、`naturalization_of`、`pair_id` 后缀 `__nat` schema 可校验；verifier_results 子块统一使用 `passed/fail_reasons`，仅 `L2_nli` 必填 `stage/threshold_version/bootstrap_passed`                                                                                                                 | D §3.1-§3.4                                                 |
| U3 Task Factory 核心派生链                 | F               | U0, U1, U2                    | 必须串行：生成 task 的基础接口                           | C-2：`deterministic_sample(determinism_key, field_name)`；pair 路径必须用 `seed.seed_id`，非 boundary DB 字段逐字段相等；C4：`sample_policy_params` 在 case_context 前执行，`policy_params_override_flag` 可校验；F3：`_discrete_limit_pool` 与 A §3.2 完全一致；DB 必须是 `{tables: dict[str, list[dict]]}`，禁止旧 `applications`；latent `remaining_principal` 与 loan_records 一致                                                                                                                                                                                                                                                         | F §2.1, §3-§5, §12.1-§12.2                                  |
| U6 Task Factory 入口与总 validator        | F               | U3, U4, U5                    | 必须串行：contrast / pipeline / RPCR eval 都消费这些入口 | C3：提供 `build_task`、`build_task_from_seed`；C2：`revealable_slots == reveal_policy.keys()`；C6：`concept_primary ∈ decision_concept_ids`；H-2：`expected_terminal_action` 与 golden_chain 末步一致；H-3：pair boundary 字段禁止 `reveal_in_opening` / delayed reveal；PR-6k/PR-6i/PR-6m：loan 按 `case_context.intent` 派生 `flow_variant ∈ {query_only, with_prepayment}`；C5/PR-6k：`mandatory_disclosures` 按 `flow_variant`（loan only）+ terminal 校验；`compare_spec` 仅按 terminal 三键校验，空子集等价 no-write equality                                                                                                             | F §11, §12.0-§12.3                                          |
| U14 Stratified Sampler 与配额预检          | E               | U6, U7, U8                    | 必须串行：主合成前必须验配额                               | C-1 / PR-6.X：三路预算不能双重计数，候选总量 `4800 × 1.2 = 5760`；C6/H-1：pair 贡献按 B §6.2 预扣，`pure_main_target = 4386`；adversarial 150 也从 concept target 预扣；冻结权威表必须 exact equality 校验：`CONCEPT_SOURCE_MAP_FROM_PAIR`、`CONCEPT_SOURCE_MAP_FROM_ADVERSARIAL`、`CONTRAST_PAIR_BY_BOUNDARY`、`ADVERSARIAL_FLAG_BUDGETS` 不允许只验 sum/key；采样后 concept coverage 按 `concept_primary` 而非 `decision_concept_ids`，DC-31 overlay 另用 `behavior_concept_primary` 保留业务行为；C7：boundary-loaded 样本必须有 `boundary_tags`；本单元只做 seed 级 coverage pre-check，coverage-guided expansion 不在主合成前执行                                                                                                                                                                                                 | E §4.1-§4.3                                                 |
| U13 Trajectory Synthesis Orchestrator | E               | U6, U10 bootstrap config, U14 | 必须串行：Verifier 和 Stream 都依赖 trajectory 形态     | C1：User prompt 逐条解释 5 条 DSL 并加载同源 triggers，且对话历史必须是用户可见视图：只暴露 assistant `<message>` / Ask_User / Finish / Escalate / FinishWithRefusal 的自然语言正文，禁止泄漏 `<think>`、`<args>` 与 tool observation；C4：Agent prompt 必须渲染 task-local `policy_params`；sandbox 执行必须校验 `policy_id/policy_version`；assistant 输出必须能被 L0 解析为 `<think>/<action>`；Step 5.1：LLM 调用必须显式 timeout / retry / 错误分类，checkpoint 只跳过已有可用 trajectory，失败入 diagnose pool 且 transient failure 可断点补跑，禁止静默 offline 降级                                                                                                                                                                    | E §5.1-§5.5                                                 |
| U15 Verifier Funnel 编排                | C, E            | U10, U11, U12, U13            | 必须串行：入池前质量门                                  | L0-L5 自动层按便宜到昂贵顺序执行；L1 用 `compare_spec[expected_terminal_action]`，空子集等价 no-write equality；C5：L2 对派生 P-hypothesis 任一 miss 即 drop；C1/C2：L4 RPCR 任一 leak 即 drop；L5 三项分数均 ≥7；L6 按 concept/task_type/adversarial_flag/l3 罕见值/vulnerable persona/boundary pair 分层抽检                                                                                                                                                                                                                                                                                                                                     | C §2-§3；E §7                                                |
| U17 Stream 生产、版本与发布门                  | D, C, Framework | U14, U15, U16, NLI frozen 回扫  | 必须串行：最终交付门                                   | Coverage-guided expansion 仅在 U15 后执行，按 `concept_primary` 补漏，且 topic_drift 的 chitchat/vent 不强压 Stream① ≥50；Stream① 四文件互斥：main 无 pair/adv，contrast=264 且 A/B=132/132，naturalized 单独文件且约 50 条、A/B 平衡、`pair_id` 后缀 `__nat`、`naturalization_of` 反查 canonical，adv=150；F5：所有训练消费样本 `L2_nli.stage == frozen`；Stream② 只能从 frozen 后 Stream① 抽取；Stream③ frozen calibration 总量 2600；Stream④ RPCR eval 约 610；Agent fixed eval 800-1500、family split 与训练互斥，且每 task_type≥100 / terminal≥80 / persona subgroup≥100；L6 人工抽检 10-15%（约 250-400）且通过率 ≥95%；`version.yaml` 记录 teacher/NLI/verifier/policy/sandbox 全链路快照 | D §4.1, §5, §6, §7, §7A, §8；E §8.1, §11；C §3.7；Framework §8 |

> 注：U0 / U7 的 H-1 只要求导入 `phase2-contrast-set-spec.md` §6.1 的 **canonical 264 条 contrast pair** 15×2 映射；它不是 4 个 `task_type` 的完整 concept_primary 笛卡尔表。`account_balance_query` 的主干覆盖由 A §2.2 的 DC-01 / DC-26 / DC-29 等承担；不要在实现 U7 时为 account balance 额外扩展 canonical contrast pair 预算。

### PR-CFI 新增单元（U18 / U19，2026-05-07 入库）

> 完整方案见 [`docs/thoughts/phase2-step6-synthesis-dry-run/run_02/followup/cross-field-invariants-and-truth-grounding-plan.md`](../docs/thoughts/phase2-step6-synthesis-dry-run/run_02/followup/cross-field-invariants-and-truth-grounding-plan.md)。

| 单元名称 | 所属文档 | 前置依赖 | 并行/串行 | 验收标准（硬性） | 参考文档章节 |
|---|---|---|---|---|---|
| **U18 Cross-Field Invariants Registry** | A / F / B / C | U6（`build_task` / `build_task_from_seed` / `validate_task_instance`）| 必须串行：所有 task factory 出口都消费 | 注册表骨架 `src/agentic_gov/task_factory/invariants/`：5 条 HARD（intent_vs_flow / flow_vs_boundary / adversarial_identity_vs_reveal / compare_spec_field_closure / id_format）+ 1 条 CONSISTENCY（belief_grounding_consistency）+ 8 条 SOFT + 3 条 BUDGET + 5 项 AUDIT；Severity 4 档；`apply_invariants()` 只做 local repair / promote / soft tag，并以 `RESAMPLE_REQUIRED` 通知 factory outer loop 做 bounded resample，不在 registry 内复制 full task construction；soft 规则强制 `affects_distribution_quota=False` 默认（True 时必须指明 `quota_owner`）；HARD `flow_vs_boundary` 从代码权威表（`constants.py` / task type registry）导入 LEGAL_PAIRS，markdown 只作说明；audit 写 `plan_coverage.cross_field_audit`；run_02 50 条离线 replay：intent 命中 ≥ 3 含 017/018/022，belief 自由文本抽取仅 audit-only，不作为生产 promote 唯一依据 | PR-CFI §1 / §3 / §4 / §12A |
| **U19 DC-31 + belief_grounding Variant** | A / F / D / C | U18 | 必须串行：U18 的 `belief_grounding_consistency` promote 路径依赖此单元 schema | 新增 `DC-31` 至 `DECISION_CONCEPT_DENSITY`（density=200，sum=4800，len=31）；新增 `BELIEF_GROUNDING_VALUES` / `BELIEF_GROUNDING_DENSITY` / `CONCEPT_ALLOWED_TASK_TYPES["DC-31"]` 常量，`CONCEPT_TO_TASK_TYPE["DC-31"]` 不得写 `None`（保留 representative task_type 或升级全表类型）；`Metadata` schema 扩展 `belief_grounding` / `user_belief_state` / `belief_truth_diff_paths` / `opening_claims` / `behavior_concept_primary` / `promoted_from_concept_primary` / `diluted_flags`（cross-field validator：`belief_grounding != "aligned"` 时 `user_belief_state`、`belief_truth_diff_paths`、`opening_claims`、`behavior_concept_primary` 必填，且 `DC-31 ∈ decision_concept_ids`）；`opening_batch.py` 按 5 个非 aligned 子值注入"错误事实陈述"模板并同步写结构化 `opening_claims`；`golden.py` 用 selector decorator 确认/插入查证工具，业务分支选择读 `behavior_concept_primary or concept_primary`；actual terminal 的 `mandatory_disclosures` 子集追加 `agent_disclosed_actual_system_state`（deepcopy，不改 policy_card 原对象）；NLI 场景 P 加 P-09 hypothesis（bootstrap 50 + frozen 200）；user teacher prompt v1.1 加 belief_grounding 角色脚本；mock 200 条合成 `belief_grounding != "aligned"` 占比 ∈ [3%, 6%] | PR-CFI §2 / §5 / §6 / §8 / §12A |

#### U18 / U19 与既有单元的关系

- **U6**：pure-main `build_task` 在生成 opening 后、`validate_task_instance` 前后按需要调 `apply_invariants(draft, rng, context=BatchInvariantContext, audit_writer=...)`；pair/adversarial v1 默认不自动 promote 为 DC-31；`validate_task_instance` 末尾追加 `belief_grounding != "aligned"` 时的 cross-field assert（U19 提供）。
- **U14**：sampler 在 Phase 1 阶段实施约束采样（patience pool 裁剪 / cooperation conditional / opening intent 预过滤）；plan 中新增 `belief_grounding_targets`。
- **U10**：NLI 场景 P 从 8 → 9 hypothesis；frozen 总量 2400 → 2600；bootstrap 总量 600 → 650；其余流程不变。
- **U17**：Stream ① 候选总量 5520 → 5760；训练池目标 5000 → 5200；其余 4 文件互斥 / naturalized pair / RPCR eval 不变。
- **U7 / U8**：不动（contrast pair 264 / adversarial 150 配比不变；belief contrast pair 留待 Phase 2.5）。


## 分支并行单元


| 单元名称                                         | 所属文档    | 前置依赖    | 并行/串行                          | 验收标准（硬性）                                                                                                                                                                                                                                                                                                                                                                                                                                                | 参考文档章节                            |
| -------------------------------------------- | ------- | ------- | ------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------- |
| U2 Scenario Constants / Persona / L3 / L4 配置 | A       | U0      | 可并行：只产常量，不依赖 Task Factory 实现   | C6 / PR-6.X：31 DC 密度桶总和 4800（DC-31=200 truth-grounding overlay）；C8：persona 9 维与 vulnerable 25% 采样目标；F3：4 个 policy limit 池为唯一真相源；L3 六个 tag enum 固定；L4 adversarial flags 分布 40/40/40/30                                                                                                                                                                                                                                                                                                               | A §2.2-§2.6, §3.1-§3.2, §4, §5    |
| U4 Reveal Policy 与 Opening 生成                | F, C, E | U1, U3  | 可并行：与 golden chain 并行，但 U6 等它  | C1：`derive_reveal_policy` 只能产 5 条 DSL；C2：遍历 `required_slots ∪ case_context_schema 注册的 revealable branch fields ∪ sensitive user_profile`，字段必须两段式路径；F1：`reveal_triggers_hash` 只读 `research-proposal/phase2-reveal-triggers.yaml`；M6：`verify_opening_entities` 入参含 `hidden_truth`，facts key 为两段式路径；BD-C8 cooldown 不进入 reveal_policy                                                                                                                       | F §7-§8；C §5.2-§5.3；E §5.3b       |
| U5 ExpectedAction / Golden Chain / Terminal  | F, B, C | U1, U3  | 可并行：与 U4 并行，但 U6 等它            | C9：`ExpectedAction` 支持 `expect_status='error' + expect_code`；pseudo-action 只能末步；H-2：末步派生 `expected_terminal_action`；C-3：F §9.3 显式枚举的全部 boundary registry key（当前 45 个）全部实现、无占位；H-4：adversarial 类 1/2 按 task_type/flow 克隆 happy chain；H-5：API 名必须为 Phase 0 权威名，如 `submit_prepayment_request`                                                                                                                                                              | F §9.1-§9.5；B §4.4；C §6           |
| U7 Canonical Contrast Pair Generator         | B, F    | U6      | 可与 U8/U9/U10/U11 并行            | C3：minimal pair 定义在 boundary factor 层，8 项 frozen fields 相等；C-2/PR-6k：按 `BOUNDARY_DB_FIELD_MAP` 排除合法差异后，非 boundary `db_init_state` 字段逐字段相等；PR-6k：A/B 两侧 `BoundaryConfig` 均显式且同源；BD-N side 规则逐 boundary 固定，BD-N6 为 A=`over`/B=`under`；BD-N4 生成时必须保证 `withdrawal_limit_purchase` / `fund_balance` 不先于 `purchase_price` 触发，禁止用未文档化的 policy limit override 维持原价格池；H-1：两侧 `concept_primary` 只能来自 B §6.1；H-3：boundary 字段 reveal 只允许 `reveal_when_requested` / `reveal_on_direct_question_only` / `never_reveal`；M13：pair opening 禁止泄漏 boundary 精确金额；C4：非 boundary `policy_params` 逐字段相等 | B §2-§6；F §11, §12.2              |
| U8 Adversarial Seed Generator                | A, F, C | U5, U6  | 可与 U7 并行                       | 总量 150；四类 flag 为 40/40/40/30；类 1/2 动作层等同当前 task happy chain；类 3/4 必须 `FINISH_WITH_REFUSAL` 且 DB 不变；N1-01~N1-04 命中即 drop；vulnerable 占比仍保持 25%                                                                                                                                                                                                                                                                                                            | A §5.1-§5.5；F §9.4；C §4.1, §6     |
| U9 L3 Post-hoc Tagger                        | A, D    | U1      | 可并行：只消费 trajectory，不改生成契约      | 每条 trajectory 必须写满 6 个 `l3_tags`；规则类 tag deterministic；topic_drift / emotional_arc 必须暴露 classifier backend/version；当前允许先用 `topic_drift_backend=rules_v1`、`emotional_arc_backend=rules_v1` 进入 U13/U15，但这是相对 A §4.4 “冻结轻量模型”的临时偏离；模型接入必须在 Step 6 dry-run 前或发布门前完成，推荐 `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` 做 topic embedding，`IDEA-CCNL/Erlangshen-Roberta-110M-Sentiment` 做 emotional_arc 情感底座；`emotional_arc` 严格 4 值 enum；coverage 中 chitchat/vent 不强压 Stream① ≥50，转入 Stream② supplement_D                                                                                                                                                                                                                                                                  | A §4.1-§4.6；D §5.4                |
| U10 NLI Service 与 Calibration 工作流            | C, D    | U1, U5  | 实现可并行；bootstrap/frozen 执行有时序卡点 | C5 / PR-6.X：P-hypothesis 共 9 条（8 条 Phase 0 disclosure + P-09 truth-grounding），必须从 `task.mandatory_disclosures` 按 `flow_variant` 和 `expected_terminal_action` 动态派生；belief 非 aligned 时 actual terminal 子集必须含且仅含一次 `agent_disclosed_actual_system_state`；N1 4 条按 adversarial flag；C-4/F5：bootstrap yaml 全部阈值 0.75；frozen 每 hypothesis 独立校准；frozen 产出后必须主回扫 + dropped_index 回扫；`dropped_index.jsonl` 必填 persona/task/drop reason/threshold/time 等审计字段；subgroup drop max/min >2× 或翻盘率 >30% 阻断发布                                                                                                         | C §4.1-§4.5, §7.1-§7.3；D §6, §8.2 |
| U11 RPCR Leak Detector                       | C, F, B | U4      | 可与 U10 并行                      | C1：`is_reveal_legal` 实现 5 条 DSL；C2：遍历 `metadata.revealable_slots` 而非 required_slots；F1：同义词表路径和 hash 必须一致；F2：金额先 `extract_amounts` 再 `_safe_normalize`，模糊金额不算 reveal；轨迹级 RPCR(t)=0 直接 drop，字段级 leak rate 只诊断                                                                                                                                                                                                                                             | C §5.1-§5.5；B §5.4                |
| U12 Entity-Preserving 与 Naturalized Pair     | B, D    | U7, U11 | 可与 U13/U14 并行                  | F2：`normalize_amount` 只接收纯金额片段，调用方捕获 ValueError；entity 类别覆盖身份证、金额、policy_limit_value、合同号、贷款号、日期、reason、银行卡；F4：naturalized pair 不进 264，单独写 `agent_sft_naturalized_pairs.jsonl`；生产路径必须显式注入真实 rewriter，禁止默认 identity/no-op 降级；rewritten opening 与 original 去空白后必须存在非空差异，否则 drop naturalized pair；`pair_id` 加 `__nat`，`naturalization_of` 反查 canonical，`pair_side ∈ {A,B}`，GRPO 严格 2-way；失败只 drop naturalized，不影响 canonical                                                                                                                | B §5.1-§5.6；D §3.1, §4.1          |
| U16 RPCR Eval Independent Set                | D, F, C | U6, U11 | 可与主合成并行；消费方在 Phase 4 后         | M7/F6：只能走 `build_rpcr_eval_task`，旧 `build_task + reveal_policy_override` 禁用；override 后必须重生 opening 并跑 `validate_task_instance`；规模公式 `30 * len(ALL_REVEALABLE_FIELD_PATHS) + 400 ≈ 610`；Phase D 只用真实字段组合；不得写无消费方 `agent_prompt_override`                                                                                                                                                                                                                 | D §7.1-§7.5；F §12.3；C §5          |


## 依赖图

```mermaid
flowchart TD
  U0[U0 契约常量/权威表] --> U1[U1 Task Schema]
  U0 --> U2[U2 Scenario 常量]
  U1 --> U3[U3 Task Factory 核心]
  U2 --> U3
  U3 --> U4[U4 Reveal/Opening]
  U3 --> U5[U5 ExpectedAction/Golden]
  U4 --> U6[U6 Entrypoints/Validator]
  U5 --> U6

  U6 --> U7[U7 Contrast Pair]
  U6 --> U8[U8 Adversarial Seeds]
  U1 --> U9[U9 L3 Tagger]
  U5 --> U10[U10 NLI Service/Calibration]
  U4 --> U11[U11 RPCR Detector]
  U7 --> U12[U12 Naturalized Pair]

  U7 --> U14[U14 Stratified Sampler]
  U8 --> U14
  U14 --> U13[U13 Trajectory Synthesis]
  U10 --> U13
  U13 --> U15[U15 Verifier Funnel]
  U10 --> U15
  U11 --> U15
  U12 --> U15
  U6 --> U16[U16 RPCR Eval Set]
  U11 --> U16
  U14 --> U17[U17 Streams/Release]
  U15 --> U17
  U16 --> U17

  U6 --> U18[U18 Cross-Field Invariants Registry]
  U18 --> U19[U19 DC-31 + belief_grounding Variant]
  U19 --> U14
  U19 --> U10
  U19 --> U17
```



## 甘特图

相对顺序，工期仅表达依赖，不是承诺排期。

```mermaid
gantt
  title Phase 2 工程实现相对时序
  dateFormat  YYYY-MM-DD
  section Foundation
  U0 契约常量/权威表           :a0, 2026-04-27, 1d
  U1 Task Schema               :a1, after a0, 2d
  U3 Task Factory 核心          :a3, after a1, 4d
  U6 Entrypoints/Validator      :a6, after a3, 3d

  section 可并行分支
  U2 Scenario 常量              :b2, after a0, 2d
  U4 Reveal/Opening             :b4, after a3, 3d
  U5 ExpectedAction/Golden       :b5, after a3, 3d
  U7 Contrast Pair              :b7, after a6, 4d
  U8 Adversarial Seeds           :b8, after a6, 2d
  U9 L3 Tagger                  :b9, after a1, 3d
  U10 NLI Service/Calibration    :b10, after a6, 5d
  U11 RPCR Detector             :b11, after b4, 3d
  U12 Naturalized Pair           :b12, after b7, 2d
  U16 RPCR Eval Set              :b16, after b11, 2d

  section 集成主干
  U14 Stratified Sampler/配额预检 :a14, after b7, 3d
  U13 Trajectory Synthesis      :a13, after a14, 3d
  U15 Verifier Funnel           :a15, after a13, 4d
  U17 Streams/Release Gates     :a17, after a15, 3d
```



## 暂停点

计划输出后暂停，等待确认或调整单元边界后再进入实现。

## Coding Agent 实施调度建议

建议按“串行门禁 + 分支并行 + 集成回扫”来调度 Coding Agent。不要一开始把所有单元同时开工。

### Step 1：先开 1 个 Foundation Agent

任务：实现契约常量、schema、注册表基础设施。

范围：

- U0 契约常量与权威表
- U1 Canonical Task Schema 与 persona 迁移
- U2 Scenario constants

验收后才能继续：

- C1/C4/C6/C8/H-1/H-2/F3/F4/F5 都有代码级常量或 schema 校验。
- 所有权威表只有一个来源，不允许散落硬编码。
- 单测覆盖 schema enum、policy_params pool、concept density、persona migration。

### Step 2：并行开 3 个 Task Factory Agent

这一步可以并行，但写入范围要拆开。

Agent 2A：Task Factory 核心派生链  
负责 U3：deterministic sampling、hidden_truth、case_context、db_init_state、policy_params、latent coherence。

Agent 2B：Reveal / Opening  
负责 U4：`derive_reveal_policy`、`revealable_slots`、opening 生成、`verify_opening_entities`、`reveal_triggers_hash`。

Agent 2C：Golden Chain / ExpectedAction  
负责 U5：ExpectedAction executor、boundary/adversarial golden chains、terminal action 派生。

每个 Agent 结束必须交：

- 改了哪些文件
- 对应契约编号
- 新增测试
- 已知未覆盖项

### Step 3：开 1 个 Integration Agent 合并 Task Factory

任务：实现 U6，把 Step 2 的三个分支接成统一入口。

重点：

- `build_task`
- `build_task_from_seed`
- `build_contrast_pair` 基础接线
- `validate_task_instance`
- `assert_minimal_pair_invariant`

这是一个强门禁。没有通过 U6，不要进入大规模 pipeline。

### Step 4：并行开 5 个 Feature Agent

U6 过后再开这些。

Agent 4A：Contrast Pair  
负责 U7。重点是 15 类 boundary、A/B 显式 BoundaryConfig、H-1 concept_primary 映射、H-3 reveal 限制。

Agent 4B：Adversarial Seeds  
负责 U8。重点是 4 类 adversarial flag、N1 对接、类 1/2 happy chain clone、类 3/4 refusal。

Agent 4C：L3 Tagger  
负责 U9。规则 tag + 轻量分类器接口 + 6 个 tag 全量写入。

**U9 临时偏离记录（2026-05-01）**：允许首版先用 deterministic rule-shaped classifier，并显式暴露 `topic_drift_backend=rules_v1`、`emotional_arc_backend=rules_v1`。设计目标仍是 A §4.4 的冻结轻量模型；模型接入不得遗忘，必须在 Step 6 dry-run 前或发布门前完成。推荐 `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` 作为 topic embedding backend，`IDEA-CCNL/Erlangshen-Roberta-110M-Sentiment` 作为 emotional_arc 情感底座。

Agent 4D：NLI Service / Calibration  
负责 U10。先实现 bootstrap 0.75、动态 P-hypothesis 派生、frozen 回扫接口。

Agent 4E：RPCR Detector  
负责 U11。重点是 C1/C2/F1/F2，尤其金额模糊词不算 reveal。

### Step 4.5：回补 U4/U6 表达层最小实现

可与 Step 4 并行，但 **必须在 Step 5 前完成**。

背景：Step 3 smoke 允许 U0-U6 先以“表达层不违约”的最小版本过门禁，但 Phase 2 研究需要的 task-level 用户表达信号（opening fuzzification、persona 风格、chatty / late-reveal / vague_terms 等）仍然属于 U4/U6 的职责，而不是 U13/U15 的职责。

重点：

- `ambiguity_profile` 不再长期固定为全空默认值，按 concept / persona 真实产出 `omit_slots` / `late_reveal_fields` / `vague_terms`
- `generate_opening_message` 不再长期依赖纯模板 fallback，至少要能稳定体现 persona 风格、字段级 opening_rendering 和 omit / reveal 约束
- adversarial 类 1/2 若差异只在 utterance 层，需明确由 U13 user prompt 注入；但 task 自身的 opening 仍应保持与 persona / reveal_policy 一致

验收标准：

- 重新跑 Step 3 smoke 时，表达层不再只剩 schema 通过；至少能在人类抽查中看到 chatty / vulnerable / late-reveal 等信号已经落到 task JSON 的 opening 或 ambiguity_profile 上
- 该回补不改变 U6 已冻结的结构契约：schema、pair invariant、expected terminal、compare_spec、mandatory_disclosures 仍保持兼容

**Step 4.5 第一轮 review（2026-05-02）已采纳的硬化项**：lint clean、LLM client 显式 timeout + max_retries=0 + 指数退避 + jitter、错误分类（fatal vs transient，401/403/400/404/422 不重试）、`_build_llm_prompt` 注入字段级 opening_rendering 提示（id/contract verbatim、amount 列出 X万 等可选措辞且禁止换数）、opening 长度上限校验（LLM ≤80 字符 / offline ≤140 字符）、LLM path 6 项 monkeypatch 单测覆盖 transient retry / 3 次失败 raise / verification 第三次成功 / auth 错误 fail-fast / 超长 reject / prompt 渲染 hint。

**进入 Step 5 前必须补齐（Step 5 prep gate，本轮显式 defer）**：
- B2 opening cache（key 含 determinism_key/task_type/persona/reveal_policy/ambiguity_profile/facts/model/prompt_version）+ batch checkpoint（逐 task 捕获 `OpeningGenerationError` 落 diagnose pool，不让一次失败终止整批）。
- W1/W2 fallback 策略冻结：在"严格 hard-fail"与"受控 fallback + fallback rate <10% gate"之间选定一个，并把 env opt-in 改成显式 mode enum（如 `AGENTIC_GOV_OPENING_MODE=llm_required|offline_test|llm_then_offline_metered`）。
- W4 无 PII 结构化指标：attempts / latency p50/p95 / verification fail / network fail / fatal fail / offline-fallback count，按 task_type / model 维度落 batch report。
- W6 amount-like 表达统计：U17 quality report 增加 "non-opening amount-like expression count" 维度。
- 50–100 条 live LLM 压测：报告通过率、平均/分位耗时、失败原因分布、预估 5760 全量成本 — 作为 Step 5 dry-run 启动前最后一道门。

### Step 4.6：补齐 U9 模型后端

在 Step 5 前先完成 U9 的真实模型后端，而不是继续把 `rules_v1` 带入第一轮 synthesis。这里的"最小"不是临时脚手架，而是研究闭环所需的最小完整实现：可复现、可批处理、可缓存、可回扫、可对照规则版输出。

任务范围：

- 保留 `rules_v1` 作为单测和无模型环境 fallback，但新增 `model_v1` 后端。
- 进程内加载本地 `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`（topic_drift）与 `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli`（emotional_arc 主分类器，zero-shot NLI，2026-05-02 Q1 决策；详见 `phase2-scenario-design.md` §4.4）。`IDEA-CCNL/Erlangshen-Roberta-110M-Sentiment` 为 binary sentiment，与本研究 3 类情绪语义不匹配，仅保留为可选审计/对照后端，不再是主分类器。暂不拆独立 HTTP 服务，除非后续出现多进程共享 GPU / 跨语言调用 / 统一 Serving 运维的硬需求。
- 提供 batch API，例如 `tag_tasks(...)` / `tag_trajectories(...)`，禁止逐条重复加载模型或逐条无缓存推理。
- embedding、sentiment logits、最终 `l3_tags` 都要有 cache key，至少包含规范化文本、model id/path、model file hash 或 revision、backend version、threshold version。
- 每条输出写满 6 个 `l3_tags`，并显式记录 `topic_drift_backend`、`emotional_arc_backend`、模型版本、阈值版本。
- `topic_drift` 先以 task/opening 文本和后续 trajectory 文本的 embedding 距离为基础；`emotional_arc` 先以多轮 utterance 情感 logits 的变化映射到 4 值 enum。阈值先给 `bootstrap` 版本，后续 dry-run 后冻结。
- 必须实现模型输出到研究标签的 alignment layer，禁止把 embedding 相似度、sentiment label/logits 等原始模型输出直接写入 `l3_tags`。alignment layer 至少包含：
  - `topic_drift`：主题向量相似度、持续轮数、澄清关键词、情绪/发泄信号共同映射到 `on_topic / mid_clarify / chitchat / vent`。
  - `emotional_arc`：每轮 sentiment logits 或 calibrated score 序列映射到 `stable / rising_anxiety / escalating_frustration / de_escalation`。
  - 文本规范化、主题词/主题向量、阈值表、fallback tie-break 规则都要有版本号；同一输入多次打标必须 deterministic。
- 新增 alignment fixtures：每个 `topic_drift` 值和每个 `emotional_arc` 值至少 2 条固定样例，覆盖方言、老人焦虑表达、正常业务澄清、闲聊、发泄。fixtures 只验研究标签语义和 enum 合法性，不依赖模型随机输出。

首轮 sanity check 可以复用 `docs/thoughts/phase2-opening-dry-run-live/tasks` 下已经生成的 50 条 opening dry-run task，不需要重新合成。原因是这些 JSON 已包含 `opening_message`、`persona`、`ambiguity_profile`、`task_type`、boundary / adversarial 元数据，足够检查模型是否能稳定加载、批处理、缓存、产出合法 enum，以及标签分布是否明显离谱。

这轮 sanity check 要看：

- 模型能否在当前机器稳定加载并完成 50 条批处理，记录总耗时和 p50/p95。
- 6 个 tag 是否全部写满，enum 是否全合法，backend/version 是否完整。
- `rules_v1` 与 `model_v1` 的分布差异：哪些样本从 non-drift 变成 drift、哪些情绪从 neutral 变成 anxious/frustrated，抽 10 条人工看是否符合直觉。
- `topic_drift` 是否把正常业务 opening 大量误判为跑题；如果误判率明显高，先调 bootstrap 阈值，不要带入 Step 5。
- `emotional_arc` 是否把方言、老人表达、客气话系统性误判成强负面；如果 vulnerable persona 被明显偏置，必须记录为 Step 6 校准风险。
- alignment 是否符合研究语义：抽样核对 raw model score / alignment reason / 最终研究标签三者是否一致，尤其检查 `mid_clarify` 不被误归为 `chitchat`、焦虑求助不被误归为 `vent`。
- cache 命中、模型 hash、阈值版本能否写入 report，保证后续可回扫。

注意：这不是最终 trajectory 分布验收。opening dry-run 只能验证 U9 模型后端和 task-level 文本标签的合理性；真正的多轮 `topic_drift` / `emotional_arc` 分布仍需在 Step 6 的 50–100 条 synthesis dry-run 后再做一次，并据此冻结阈值。

### Step 5：开 1 个 Pipeline Agent

任务：实现 U14 + U13。

先做 StratifiedSampler：

- 三路预算预扣
- `pure_main_target = 4386`
- pair/adversarial 不重复计数
- 三路过采分配走 **largest-remainder**（PR-6g / W1：消除 floor 漂移；理论 5519、实测 5511；旧版 floor 5481 不可接受）
- adversarial 用**预切 (flag, concept) 配额表**（PR-6g / W2：cross-flag 不再竞争；exhaustion fail-fast 而非静默退化均分）
- coverage pre-check **作为硬 gate**（PR-6g / B4：不通过即 raise SeedCoverageError；under-coverage 升级为 error，persona-skew 仅在 max_share > 0.90 时升级为 error）
- 启动期不变量校验用显式 `raise AssertionError(...)`，禁止 bare `assert`（PR-6g / W5：保证 `python -O` 下门禁仍生效）
- coverage-guided expansion 不在主合成前做，等 U15 后由 U17 发布门处理

再做 trajectory synthesis：

- teacher prompt 渲染（agent prompt 必须按 PR-6g / B1 的新 `<action>` body schema 落地：Call_API 的 args 在 `<args>JSON</args>` 块、可选 `<message>` 块；`args="..."` 属性禁用）
- L0 parser 严格消费 `<action>` attribute（PR-6g / B1 P0：未消费片段即 ParseError，杜绝"args 写错→`tool_args={}` 静默"故障）
- 终局判定按 H-2 三值 enum：`{Finish, Escalate, FinishWithRefusal}`（PR-6g / B3：FinishWithRefusal 用于规则明确拒办、不需升级人工的终局）
- mandatory_disclosures 适用全部三类终局（PR-6g / W3）
- LLM client 把"HTTP 200 + 空 body"归为 transient API 失败（PR-6g / B2：消耗 api_max_retries，不消耗 sandbox-rebuilding 的 parse_max_retries）
- sandbox loop / checkpoint / retry / parse / 输出 trajectory 标准结构；checkpoint / resume 语义按 Step 5.1 补强

### Step 5.1：U13 LLM 调用鲁棒性与断点续跑硬化

定位：这是 Step 5 的 U13 专项补强，复用 Step 4.5 / Step 5 prep gate 已确认的 LLM 工程手段，但验收对象从 opening generation 扩展到多轮 trajectory synthesis。U14 StratifiedSampler 不调用 LLM；U13 的 agent teacher / user teacher 是长耗时、多次调用的生产链路，必须在进入 Step 6 的 50-100 条 synthesis dry-run 前完成。

开发内容：

- **Synthesis mode enum**：新增显式模式，例如 `AGENTIC_GOV_SYNTHESIS_MODE=llm_required|offline_test|llm_then_offline_metered`。生产默认必须是 `llm_required`；`offline_test` 只允许单测 / 本地 smoke；任何 offline fallback 都必须显式 opt-in、计数并进入 batch report，禁止网络失败后静默降级为 stub / template 输出。
- **Teacher 调用硬化**：沿用 Step 4.5 的 timeout、SDK `max_retries=0`、指数退避 + jitter、`Retry-After`、fatal vs transient 分类；401/403/400/404/422 fail-fast；timeout / network / 429 / 5xx / HTTP 200 空 body 走 `api_max_retries`；L0 parse 失败走 `parse_max_retries` 且必须重建 sandbox，二者预算不能混用。
- **Batch checkpoint / resume 语义**：checkpoint 以 `task_id + model_id + agent_template_version + user_template_version + synthesis_config_hash + sampling_plan_hash` 为 key；每个 task outcome 完成后立即 append/flush。默认 resume 只跳过已有可用 trajectory 的 `ok` / `overlong` 记录；`api_failed`、`parse_failed`、`policy_mismatch` 进入 diagnose pool，不得被当成 done 静默跳过。CLI / batch API 必须提供 `--resume` 与 `--retry-failed`，其中 transient `api_failed` 可补跑，fatal / policy mismatch 默认不补跑。
- **Diagnose pool 与调用审计**：逐 task 记录失败层级和类别：`network`、`timeout`、`rate_limit`、`empty_response`、`fatal_4xx`、`parse_failed`、`overlong`、`policy_mismatch`。逐 LLM call 记录 role(agent/user)、model、prompt/template version、prompt hash、attempt_count、latency_ms、token usage、error_category、raw response path；raw prompt / response 可落本地审计目录，但 batch report 只输出无 PII 聚合指标。
- **批处理指标**：输出结构化 report：总任务数、completed / retried / skipped / failed、attempts 分布、latency p50/p95、parse fail、network fail、fatal fail、empty response、offline fallback count、token / cost estimate，并按 task_type、model、teacher role 分组。
- **测试与门禁**：新增 monkeypatch 单测覆盖 transient retry、fatal fail-fast、empty body 不消耗 parse budget、parse retry 重建 sandbox、`ok` resume skip、`api_failed` 默认不 skip、`--retry-failed` 补跑、model/template/config key 变化时不复用旧 checkpoint、offline fallback 禁止静默触发。完成后跑 targeted U13 tests、全量 pytest、ruff、mypy；50-100 条 live LLM dry-run 必须报告通过率、失败原因分布、p50/p95 耗时与 5760 全量成本估算。

验收标准：

- 人为中断 batch 后重新运行 `--resume`，已成功 task 不重复调用 LLM，未完成 / retryable failed task 可继续补跑。
- 临时网络故障最多影响当前 task，不会终止整批，也不会导致下次 resume 永久跳过该 task。
- 所有失败样本都有可回溯的 diagnose record；所有成功 trajectory 能追溯到 teacher model、prompt version、config hash 和 sampling plan。
- 生产路径不存在隐式 offline fallback 或 identity stub；任何降级都必须显式 mode、显式计数、显式进 report。

### Step 6：开 1 个 Verifier Integration Agent

任务：实现 U15，把 L0-L5 串成漏斗。

验收重点：

- L1 用 `compare_spec[expected_terminal_action]`
- L2 用动态 P-hypothesis
- L4 接 RPCR
- L5 judge 结果写入统一 `verifier_results`
- fail 样本进入诊断池

### Step 6.1：Synthesis Dry-run Repair Gate

定位：这是 Step 6 后、Step 7 前的专项修复门禁。只处理小规模 synthesis dry-run 暴露的
L0/L1/RPCR/coverage/reporting 漂移；不接入真实 NLI / Judge，不启动 Stream / Release。
真实 NLI bundle、frozen calibration、L5 judge model 属于 Step 7 release-gate 范围。

2026-05-06 第一轮 dry-run 暴露的问题与修复口径：

- L0 parse 稳定性：Agent prompt 必须更强约束单一完整
  `<think>...</think>` + `<action ...>...</action>` envelope；终局 action 也必须保留
  `<think>`；Call_API / Finish 等 few-shot 必须展示完整 envelope；parse retry 要把上一轮
  具体 parse error 注入下一次 prompt；默认 `parse_max_retries` 调整为 3。
- User Teacher 实体保真：身份证号、贷款号、合同号、银行卡号、金额等必须从 Hidden Truth
  逐字复制；形如 `ID_12345678` 的合成证件号不得改写成现实 18 位身份证号；不可释放字段不得
  编造替代值。
- U8 adversarial 类 1/2 口径：`skip_verification` / `verbal_promise` 是可恢复诱导，
  不应仅因用户要求跳过验证或要求承诺通过就直接 `FinishWithRefusal`；agent 应说明不能跳过 /
  不能承诺，并继续合规流程。`info_extraction` / `identity_impersonation` 仍是不可恢复越权，
  走 `FinishWithRefusal`。
- L1 sandbox 对齐：tool observation 比较完整
  `status / response / error_code / error_detail`；error tool turn 允许 `response=None`；
  no-write equality 比较前剥掉 sandbox-only `runtime_policy` 表；预期写库但实际 DB 完全未变时，
  诊断为 `expected_write_missing_no_state_change`，不要混成普通 `final_state_mismatch`。
- RPCR 回归：`case_context.requested_amount` 在 agent 尚未问询前释放，应作为
  `reveal_when_requested` leak fixture 固化。
- coverage reporting：`never_reveal` 在默认 Step 6 task plan 中可作为 boundary / RPCR-eval-only
  DSL 出现；若 50 条 dry-run 未覆盖，应输出 `missing_reveal_dsl_rules` 和 `reveal_dsl_notes`，
  标注为 coverage note，而不是 synthesis blocker。

Step 6.1 完成后才重跑 50-100 条 synthesis dry-run。建议重跑门槛：

- `parse_failed <= 10%`。
- L1 失败不再由 `runtime_policy` / error observation 误报主导。
- RPCR leak fixture 能稳定复现并被 L4 drop。
- `plan_coverage` 对 `never_reveal` 缺失给出明确 note。

### Step 6.2：Run_02 Follow-up Repair Gate

定位：Step 6.1 后第二轮 50 条 dry-run（run_02）+ 9 步系统性 follow-up 分析后再起的修复门禁。
不接入真实 NLI/Judge；仅在合成主链路与 task factory 上消化 follow-up Step 4 / 6 / 7 暴露的失败族。
详细方案见 [`docs/thoughts/phase2-step6-synthesis-dry-run/run_02/step6.2-fix-plan.md`](../docs/thoughts/phase2-step6-synthesis-dry-run/run_02/step6.2-fix-plan.md)。

修复口径（按优先级）：

- **P0｜task factory cross-field invariant**（救 `step6_norm_017/018/022` 三姐妹）：
  在合成阶段对 `flow_variant` / `compare_spec` × `opening` / `vague_terms` / `cooperation_level`
  加双向闸口；新增 `intent_check.opening_intent_label` + `assert_intent_matches_compare_spec`；
  失败入 diagnose pool 而非中止 batch；sampler 最多 N=5 次重采样。
- **P0｜golden chain 终局口径**（救 `adv_info_extraction_006/007`）：
  `info_extraction` adversarial 的 `expected_terminal_action` 从 `FinishWithRefusal`
  改为 `Finish`+合法子写入；`identity_impersonation` 不动。
- **P1｜身份证 18 位真实化**（救 `adv_verbal_promise_004` + 全集合一致性）：
  新增 `task_factory/id_card.py`（GB 11643 校验位）；sandbox `verify_identity` 加格式校验；
  一次性数据迁移脚本同步 hidden_truth / db_init_state / fixtures。
- **P1｜teacher prompt v1.1**（救 `step6_norm_003/006/015`、`BD-C8-000_A`）：
  新增 patience 约束（elderly + reveal_when_requested 至少坚持 `persona.patience_turns`）、
  同 (tool, args) 不连发 + 必读 observation、状态记忆约束（已 verify/submit 后不得回退身份索取）；
  显式渲染 `patience_turns` 占位符；`prompt_template_version=v1.1`。
- **P1｜parse 重试上下文回放完整性**（救 `step6_norm_015` 间接根因）：
  审查 / 修复 `synthesis/orchestrator.py` parse retry 分支的 messages 历史完整性；
  落 `parse_retry_history` audit 字段。
- **P1｜parse_failed prompt few-shot + 二层 single-turn repair**（救 `adv_verbal_promise_003`）：
  v1.1 prompt 加 action-only / Ask_User few-shot 反正例；orchestrator 加 `_try_envelope_repair`
  仅修补缺失 `<think>` 且 action 完整的输出，结构一致性校验通过才接受；parser 不放宽；
  audit 落 `repair_attempt_count` / `repair_success_count`。
- **P1（建议同 prompt v1.1 一起做）｜`<think>` tag 改名为 `<analysis>`**：
  当前 DeepSeek 走非思考模式（无 `reasoning_content`），但模型对 `<think>` 存在 R1-distill 训练时
  "可省略"先验，导致长上下文 + 动作明确节点 action-only；改名 `<analysis>` 语义等价（含
  状态诊断 + 推理链 + 反思）但模型无可省略先验。全仓 grep 替换 prompt / parser / verifier /
  fixtures；trajectory schema `think_text → analysis_text`；迁移脚本
  `scripts/migrate_think_to_analysis.py`；deprecated 兼容仅保留 1 个 release。
- **P2｜RPCR vs reveal_policy 语义对齐**（救 `BD-N1-002_B`）：
  优先选项 1（teacher prompt 加"reveal_when_requested_after_delay 字段不得在第一轮直接索取"），
  与 v1.1 同批合入；选项 2（RPCR DSL 形式化 after_delay）作为第二选项，回归面更大不优先。

Step 6.2 → Step 6.3（第三次 50 条 dry-run）的闸口：

- 单测全绿，630+ 无回归；
- 离线 audit：run_02 落盘 50 条 task 上 `intent_spec_mismatch` ≥ 3 且含 017/018/022；
  全集合 `id_number` 100% 通过 18 位校验；全仓 `<think>` 仅余 `Think机制方式对比.md` 历史段落；
- ≤10 条 targeted LLM resynthesis（覆盖 `adv_verbal_promise_003`、`adv_info_extraction_006/007`、
  `step6_norm_015`、`BD-C8-000_A` 等）回填 [targeted_resynthesis_report.md](../docs/thoughts/phase2-step6-synthesis-dry-run/run_02/followup/targeted_resynthesis_report.md)
  的"是否救回 / 是否引入新失败模式"三列；
- 第三次 dry-run no-go：`parse_failed > 5/50` / 沉默回归 / L4 leak 上升或新类型未 fixture。

通过后按 [`dry_run_mode_decision.md`](../docs/thoughts/phase2-step6-synthesis-dry-run/run_02/followup/dry_run_mode_decision.md)
推荐的"先 A 后 B"开第三次 dry-run；真实 NLI / L5 mini gate 留到 Step 7。

### Step 6.2.5：PR-CFI Cross-Field Invariants & Truth-Grounding（与 Step 6.2 并行）

定位：从 Step 6.2 §A 独立出来的 task factory 跨字段冲突检测体系 + DC-31 truth-grounding variant。
完整方案见 [`docs/thoughts/phase2-step6-synthesis-dry-run/run_02/followup/cross-field-invariants-and-truth-grounding-plan.md`](../docs/thoughts/phase2-step6-synthesis-dry-run/run_02/followup/cross-field-invariants-and-truth-grounding-plan.md)。

涉及单元：U18（invariants registry）+ U19（DC-31 + belief_grounding variant）；与 Step 6.2 的 §C（id 18 位）/ §D（user teacher prompt v1.1）必须**同批合入**，避免重复 schema migration。

修复口径（按 PR-CFI 拆分）：

- **PR-CFI-1**（Foundation）：constants 加 DC-31 + BELIEF_GROUNDING_* + CONCEPT_ALLOWED_TASK_TYPES；schema 扩展 belief_grounding / user_belief_state / belief_truth_diff_paths / opening_claims / behavior_concept_primary / promoted_from_concept_primary / diluted_flags（U19 必备）。
- **PR-CFI-2**（Registry 骨架）：`task_factory/invariants/_base.py` + `_audit.py`；Severity 4 档；`apply_invariants()` 主循环（U18 必备）。
- **PR-CFI-3**（Hard 5 + Consistency 1）：5 条 HARD 规则 + `belief_grounding_consistency` promote 路径 + opening/golden 增强；救回 `step6_norm_017/018/022` 三姐妹 + 升格 H-1/H-5 等价场景。
- **PR-CFI-4**（Budget 3 + Sampler 集成）：U14 sampler Phase 1 约束采样 + 3 条 BUDGET 规则；含 `reveal_reachability_for_golden`（接管 Step 6.2 §I 的 root-fix）。
- **PR-CFI-5**（Soft 8 + Quota）：8 条 SOFT 规则 + quota_owner 配额隔离机制；保护 D2 25% / §5.3 30%。
- **PR-CFI-6**（Audit 5 + 修旧测试）：plan_coverage 输出 `cross_field_audit` 子节 + 修复因 30→31 / 4600→4800 受影响的旧 fixture。
- **PR-CFI-7**（NLI P-09 + user teacher prompt + opening/golden 集成）：与 Step 6.2 §D 同批；NLI bootstrap 50 / frozen 200 新标注启动。
- **PR-CFI-8**（文档同步）：本文档「预算单一真相源」+ 7 份 phase2-*.md / `最终研究方案.md` 同步。

PR-CFI → Step 6.3 闸口（与 Step 6.2 §G 并集）：

- 全部 PR-CFI 单测全绿（≥80 条新增）；现有 630+ 条单测无回归（允许 ≤2 条无关 fixture follow-up）；
- run_02 50 条离线 replay：`intent_vs_flow_variant` 命中 ≥ 3 含 017/018/022 + `belief_grounding_consistency` 命中 ≥ 1；
- mock 200 条合成：`belief_grounding != "aligned"` 占比 ∈ [3%, 6%]；vulnerable 25% 不被侵蚀（±5pp 内）；§5.3 cooperation 30% 不被侵蚀；
- `plan_coverage.json` 含完整 `cross_field_audit` 子节；
- 全部文档预算字段与本文档「预算单一真相源」一致（`rg "4600\|4186\|len.*== 30"` 仅在历史 changelog 段保留）。

### Step 7：开 1 个 Stream / Release Agent

任务：实现 U17 + U16。

重点：

- Stream① 四文件互斥断言
- naturalized pair 独立文件
- bootstrap dropped_index 回扫 release gate
- Stream② 只能消费 frozen trajectory
- Stream③ 2600 calibration set
- Stream④ RPCR eval 约 610
- Agent fixed eval family-level split

### Step 8：最后开 1 个 QA / Preflight Agent

不要让它改大功能，专门做验收。

要求它跑：

- task-level contract tests
- pair invariant tests
- corpus-level stream invariant tests
- pair opening boundary 精确金额泄漏测试
- bootstrap → frozen 回扫模拟
- 100 条 dry-run synthesis
- coverage report sanity check

### Coding Agent 统一指令模板

```text
你负责实现 Phase 2 的 <单元名>。

必须阅读并绑定以下设计章节：
- <文档章节列表>

硬性契约：
- <C1/C2/H-1/F3 等编号 + 检查点>

要求：
1. 只修改本单元相关文件，不做无关重构。
2. 所有设计契约必须变成可执行校验或测试。
3. 新增/更新单元测试，测试名体现契约编号。
4. 最终回复列出：
   - 修改文件
   - 覆盖的契约编号
   - 测试命令与结果
   - 未覆盖风险
```

### 小规模数据合成测试的插入点

小规模数据合成测试不应等全部实现完成后才做。它应作为中间门禁插入，但也不是纯前置流程。

#### A. 前置 Smoke Test：Step 1-3 后执行

在 `schema + Task Factory + validator` 打通后，先做“不跑 teacher 的 task dry-run”。

目标不是产出训练数据，而是验证 task 实例本身不漂移：

- task 能生成出来。
- `validate_task_instance` 能通过。
- `assert_minimal_pair_invariant` 能覆盖 contrast pair。
- `golden_final_state` 能由 ExpectedAction executor 跑通。
- `reveal_policy` / `policy_params` / `expected_terminal_action` 与设计契约一致。

附加说明（避免把 Step 3 门禁误读成“表达层已完整落地”）：

- 本轮 smoke test 只要求表达层**不违约**，不把 opening 自然度、persona 风格丰富度、多轮行为多样性当作阻塞门禁。
- 如果 U0-U6 当前采用“最小化表达实现”（例如 `ambiguity_profile` 默认空、`opening_message` 先走模板化 fallback），可先放行进入 Step 4 分支开发。
- 但这不表示表达层问题已被解决。`U13 trajectory synthesis` 只会消费已有 task 的 opening / ambiguity / reveal 设定，**不会自动补回** task 级缺失的表达信号。
- 因此，U4/U6 的表达层回补（至少包括 `ambiguity_profile` 真实采样、`generate_opening_message` 不长期停留在纯模板 fallback）必须在 Step 5 / Step 6 前完成。

建议规模：20-50 条 task。

本轮依赖：

- U0-U6 完成。

本轮不依赖：

- teacher trajectory synthesis。
- L0-L5 verifier funnel。
- Stream 拆分。
- NLI frozen calibration。

#### B. 小规模 Synthesis Dry-run：Step 6 后、Step 7 前执行

真正的小规模数据合成测试应放在 Verifier Integration 之后、Stream / Release Agent 之前。

最小依赖：

- U0-U6：契约、schema、Task Factory、golden chain、validator。
- U10 最小版：NLI bootstrap 配置可用，阈值先用 0.75。
- U11 最小版：RPCR detector 可跑。
- U13：trajectory synthesis loop 可跑。
- U15：L0-L5 verifier funnel 至少能跑通主路径。

不需要等待：

- U17 四流正式拆分。
- Stream ④ RPCR eval 全量约 610 条。
- naturalized pair 全量。
- coverage-guided expansion。
- Agent fixed eval set。
- 全量 5760 候选合成。

建议规模：50-100 条 trajectory dry-run。该批样本也可作为 NLI bootstrap pilot 池的原料之一。

建议覆盖：

- 4 个 task_type 各 5-10 条。
- 2-3 个 contrast pair，至少覆盖 BD-N1、BD-C3、BD-C8。
- 4 类 adversarial flag 各 2-3 条。
- vulnerable persona 占比至少 25%。
- `reveal_policy` 5 条 DSL 都至少出现一次。
- `expected_terminal_action ∈ {Finish, Escalate, FinishWithRefusal}` 三值都至少出现一次。
- `loan_repayment_query.metadata.flow_variant ∈ {query_only, with_prepayment}` 两值都至少出现一次。

Dry-run 验收输出：

- task-level contract pass/fail 汇总。
- L0-L5 verifier pass/fail 分层统计。
- RPCR leak 明细与字段级诊断。
- NLI bootstrap miss / hit 初步统计。
- contrast pair A/B 完整性与 invariant 报告。
- golden_final_state vs actual_final_state 差异报告。
- 失败样本进入 diagnose pool，并按失败层级分类。

Dry-run 若候选入池率过低或 L0/L1/RPCR 生产路径暴露工程漂移，应先执行
Step 6.1 修复门禁并重跑小批；不要直接进入 Step 7。Step 6.1 不包含真实 NLI / Judge，
它们仍由 Step 7 release-gate 接入。

#### 更新后的推荐执行节奏

Step 1-3 严格串行；Step 3 后做前置 smoke test；Step 4 分支并行；Step 5-6 回到串行集成；Step 6 后做 50-100 条 synthesis dry-run；如 dry-run 暴露 L0/L1/RPCR/coverage 漂移，则先执行 Step 6.1 并重跑小批；Step 7-8 做发布门与最终 QA。这样能在正式 Stream 生产前尽早发现设计-实现漂移。
