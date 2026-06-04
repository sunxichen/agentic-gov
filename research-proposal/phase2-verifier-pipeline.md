# Phase 2 细化文档 C：Verifier 漏斗与 NLI 校准

> 状态：**实施指导规格**（2026-04-24 PR-1 契约层冻结 + PR-3 本文档正文已落地）
> 日期：2026-04-21 初版；2026-04-24 PR-1 stub + PR-3 正文更新
> 上级：`phase2-data-synthesis-framework.md` §5.4 / §5.5
> 涵盖：7 层 verifier 漏斗 / NLI 校准集（场景 P/N1/N2）/ RPCR 指标 / LLM-as-judge / 人工抽检
> 读者：数据工程师、标注团队、reward 管线工程师

---

## 0.0 PR-1 / PR-3 落地状态（2026-04-24）

本文档经三方 Phase 2 Review（见 `最终研究方案.md` §11 末尾补入的风险条目）后，已于 **PR-3** 完成正文落地。详细条目对照表见 §9 变更记录。以下保留为审阅时的 contract 速查表：

| 变更章节 | 契约依据 | 状态 |
|---|---|---|
| §3.3 L_2 NLI：`derive_p_hypotheses(task)` 动态派生；miss 任一即 drop | C5 / P3 | **已落地（PR-3）** |
| §3.5 L_4 RPCR：遍历对象 `required_slots` → `revealable_slots`（两段式路径）| C2 / P2 | **已落地（PR-3）** |
| §4.1 P-hypothesis 12→8（Phase 0 disclosure concept 单一真相源）| C5 / P3 | **已落地（PR-3）** |
| §4.1 N1-01 hypothesis 文本收拢为语言层 | B-2 | **已落地（PR-3）** |
| §4.2 / §4.3 / §4.4 校准集 400→200（dev 100 + test 100，无 train）| S-3 / H12 | **已落地（PR-3）** |
| §5.1 RPCR 定义：轨迹级 gating + 字段级诊断分离 | S-2 / H11 | **已落地（PR-3）** |
| §5.2 reveal_policy 示例：C1 的 5 条 DSL；删除 `withdraw_reason` | C1 / B-1 | **已落地（PR-3）** |
| §5.3 `is_reveal_legal` 按 C1 5 条 DSL 重写 + `any_assistant_asks_field_direct/or_context` matcher + 加载 reveal_triggers.yaml | C1 / P1 | **已落地（PR-3）** |
| §5.4 `resolve_nested(hidden_truth, field_path)` 两段式路径支持 | C2 / P2 | **已落地（PR-3）** |
| §6.1 adversarial golden_final_state 语义对齐 ExpectedAction 脚本 | C9 / P8 | **已落地（PR-3）** |
| §7.3 verifier_config 目录补 `reveal_triggers.yaml` + `reveal_triggers_hash` | C1 | **已落地（PR-3）** |

**本节引用的 Contract 清单**：C1 reveal_policy DSL / C2 revealable_slots / C5 mandatory_disclosures 单一真相源 / C9 ExpectedAction 执行器。完整契约正文见 `最终研究方案.md` §4.3 衍生概念段、§4.2 policy_card 结构、§8 ExpectedAction 执行器 / `phase0-scope-housing-fund.md` §6.5D / `phase2-reveal-triggers.yaml` / `phase2-scenario-design.md` §2.6 DC ↔ P-hypothesis 绑定表。

---

## 0.1 PR-6c 落地状态（2026-04-25，pre-impl 修复）

**背景（C-4 NLI 校准时序循环依赖）**：PR-3 落地时 §4.3 标注流程实际只描述了一种校准（dev 100 / test 100 的"frozen"流程），但这一流程要等 Stream ① 主合成跑完才能拿到足够的 premise 候选池——与主合成期间 L_2 verifier 需要校准阈值这一前提形成循环依赖。详细背景见 `phase2-data-streams.md` §0.2。

**修复方向**：把校准拆成 **bootstrap + frozen** 两阶段，bootstrap 用 dry-run 出来的 ~100 条 trajectory 抽 ~50 条/hypothesis 手工标，所有 hypothesis 共用保守阈值 0.75（PR-6h / F5：旧阈值 → 0.75，降低 elderly / low_clarity / 长对话 subgroup 的 silent drop）；frozen 是 PR-3 已定义的完整流程；frozen 完成后由本文档新规范的 **L_2 回扫脚本**重跑已合成 trajectory。

| 变更章节 | 契约依据 | 状态 |
|---|---|---|
| §4.3 标注流程前部新增 "Bootstrap 阶段（week 2-3）" 段；后部 step 1-6 整体作为 "Frozen 阶段（week 5-6）"；明确两阶段各自的样本量 / 阈值策略 / 产出物文件 | **C-4** | **已落地（PR-6c）** |
| §4.4 thresholds yaml 块拆为 `nli_hypotheses.bootstrap.yaml`（保守同值，PR-6h / F5 调整为 **0.75**）+ `nli_hypotheses.frozen.yaml`（每 hypothesis 独立校准）；新增 `stage` / `version` 字段 | **C-4** | **已落地（PR-6c）；PR-6h / F5 调整 bootstrap 阈值** |
| §4.5 一致性保证段新增 "L_2 回扫义务" 与回扫脚本规范 | **C-4** | **已落地（PR-6c）** |
| §9 变更记录新增 PR-6c 条目 | **C-4** | **已落地（PR-6c）** |

**跨文档联动**：
- `phase2-data-streams.md` §0.2 / §8 / §8.2 是本次时序契约的权威定义（schema 字段 `metadata.verifier_results.L2_nli.stage` / `threshold_version` / `bootstrap_passed`、回扫翻盘率分档处理）。
- `phase2-pipeline-architecture.md` §0.2 / §13.2 同步插入 bootstrap calibration（3 天）+ L_2 回扫（1-2 天）行。

**本节引用的 Contract 清单**：C-4 NLI 阈值校准时序契约（先 bootstrap 后 frozen，frozen 后必须回扫）。完整契约见 `phase2-data-streams.md` §8.2。

---

## 0.2 PR-6e 落地状态（2026-04-25，pre-impl 小修小补）

| 变更章节 | 契约依据 | 状态 |
|---|---|---|
| §5.2 / §5.3 `revealable_slots` 与 `reveal_policy.keys()` 的关系从 subset 统一为 set equality；删除 `detect_leaks` 中对缺失 rule 的默认兜底 | **M-4** | **已落地（PR-6e）** |

**本节引用的 Contract 清单**：M-4 Task Factory 必须覆盖所有 revealable slot，且不允许 reveal_policy 出现孤儿 key；verifier 只做强校验，不做兜底推断。

---

## 0.3 PR-6f 落地状态（2026-04-25，pre-impl 修复 / Reviewer A+B 联合审查）

**背景（M4 / Reviewer B③）**：PR-3 落地的 `derive_p_hypotheses(task)` 直读 `task.mandatory_disclosures` 派生 P-hypothesis 子集，但 `mandatory_disclosures` 是 task_type 级冻结的，没区分终局——结果 BD-C3 frozen → Escalate / BD-C8 ineligible → FinishWithRefusal / adversarial 类 3/4 拒绝代办或拒绝套取这些**正确的**非 Finish 终局会被 L_2 NLI 误判为 disclosure miss → drop。Reviewer B 指出，处理时间、违约金等业务参数本不该出现在 Escalate 终局的回复里。

**修复方向**：把 `task.mandatory_disclosures` 升级为含三键（`Finish` / `Escalate` / `FinishWithRefusal`）的终局条件化 dict（Phase 0 §6.5 D' 落地）；本文档 `derive_p_hypotheses` 按 `task.metadata.expected_terminal_action` 选取子集再查 `HYPOTHESIS_BY_CONCEPT`。

| 变更章节 | 修订编号 | 修订要点 | 状态 |
|---|---|---|---|
| §3.3 输入描述更新：`mandatory_disclosures` 从 list 改为三键 dict；§3.3 失败处理段（"原 §3.3 的 'miss ≤ 1 降级' 规则作废"）保持 PR-3 不变 | **M4** | **已落地（PR-6f）** |
| §4.1 `derive_p_hypotheses(task)` 重写：先读 `task.metadata.expected_terminal_action`，按 terminal 选 concepts 子集再查 hypothesis；新增 terminal enum 强校验 + "为什么必须按 terminal 派生" 注释 | **M4** | **已落地（PR-6f）** |
| §4.1 `HYPOTHESIS_BY_CONCEPT` 表保持不变（8 条 P-hypothesis 文本不变；只是派生路径前置一层 terminal filter）| **M4** | **已落地（PR-6f）** |

**跨文档联动**：
- `phase0-scope-housing-fund.md` §6.5 D' 是 housing_fund 三套子集的唯一权威源；新 domain 接入必须给出三键 dict（任一可为空）。
- `phase2-task-instance-generation.md` §11 `validate_task_instance` 新增"`task.mandatory_disclosures` 必须是含三键 dict"强校验（PR-6f）。
- `phase2-scenario-design.md` §2.6 DC ↔ P-hypothesis 绑定表新增 terminal 维度。

**本节引用的 Contract 清单**：M4 mandatory_disclosures 终局条件化派生（Phase 0 §6.5 D' 单一真相源；Phase 2 verifier 按 expected_terminal_action 选取子集；不允许 Phase 2 私自扩展，新增必须回 Phase 0 登记并 bump policy_version）。

---

## 0.4 PR-6h 落地状态（2026-04-26，pre-impl 修复 / 6 finding 收敛）

**背景**：Phase 2 review 第二轮发现 6 处规范分叉/契约不闭合（详见 `最终研究方案.md` §11 PR-6h 条目）。本文档涉及 F1（RPCR 同义词表路径）、F2（金额泄漏 normalize 契约）、F5（bootstrap 阈值 旧阈值→0.75）三项。

| 变更章节 | 修订编号 | 修订要点 | 状态 |
|---|---|---|---|
| §5.3 `_load_reveal_triggers()` 改读 `research-proposal/phase2-reveal-triggers.yaml`（与 task-instance-generation §12.2 hash 来源对齐）；引入 `REVEAL_TRIGGERS_PATH` 单源常量；关键不变量 #3 同步 | **F1** | **已落地（PR-6h）** |
| §5.4 `find_first_user_mention` 金额分支改为 `extract_amounts(turn.content)` + `_safe_normalize`；模糊金额词 → "未泄漏"；`true_value` 入参强制 int；新增 7 条 unit fixtures | **F2** | **已落地（PR-6h）** |
| §4.3.1 / §4.3.3 / §4.4 bootstrap 阈值统一为 **0.75**；理由：降低 elderly / language_clarity∈{typo_heavy,mixed_codes} / utterance_length=long 的 silent drop | **F5** | **已落地（PR-6h）** |
| §7.3 `verifier_config/` 目录移除 `reveal_triggers.yaml` 副本；唯一权威路径 = `research-proposal/phase2-reveal-triggers.yaml` | **F1** | **已落地（PR-6h）** |

**跨文档联动**：
- `phase2-contrast-set-spec.md` §5.4：`normalize_amount` 入参契约写明只接受已 extract 的纯金额片段；调用方义务（`entity_preserving_check` / `find_first_user_mention`）显式化（F2）。
- `phase2-data-streams.md` §8.2：bootstrap drop release gate 升级——`dropped_at_bootstrap/dropped_index.jsonl` 强制回扫 + subgroup-level drop 率离差 > 2× 阻断发版；本文档 §4.5 L_2 回扫脚本规范已自然涵盖（F5）。

**本节引用的 Contract 清单**：F1 reveal_triggers 单一权威路径 / F2 金额 normalize 入参契约 + 模糊词不算 reveal / F5 bootstrap 0.75 + dropped_index 强制回扫 + subgroup release gate。

---

## 0.5 PR-6i 落地状态（2026-04-27，pre-impl 收口第三轮 review）

| 变更章节 | 修订编号 | 修订要点 | 状态 |
|---|---|---|---|
| §4.5 `rescan_L2_nli_with_frozen_thresholds` 伪代码：旧版"`bootstrap_passed=False, frozen_passed=True → 不回滚 drop`"语义废止；新版伪代码拆 (a) 主回扫 + (b) drop 索引强制回扫两段；frozen 通过的 dropped 样本物理移回主目录、写 `bootstrap_to_frozen_recovered=True` 入 v1.0 池；以 `phase2-data-streams.md` §8.2 #4(b) 为单一真相源 | **阻塞 1（contract 冲突收口）** | **已落地（PR-6i）** |
| §4.5 末尾新增"与 §8.2 #4(b) / #6 release gate 联动"段落：明示 `audit_report.yaml` 是 release gate 判定输入；旧"不回滚 drop"语义已废止 | 阻塞 1 收口 | **已落地（PR-6i）** |

**跨文档联动**：本轮纯文档措辞收敛，无新契约。`phase2-data-streams.md` §0.7 / §8 line 917 / §8.1 line 951 同步收敛；`phase2-task-instance-generation.md` §9.1 `select_golden_chain` + §11 + §12.0 / §12.1 / §12.2 修复 `flow_variant` 闭环（阻塞 2）。

---

## 0.6 PR-6k 落地状态（2026-04-27，pre-impl 第四轮契约收敛）

| 变更章节 | 修订编号 | 修订要点 | 状态 |
|---|---|---|---|
| §3.2 L_1 校验流程：actual_final_state vs golden_final_state 比对改为按 `task.compare_spec[expected_terminal_action]` 终局子集比对；空子集 `{}` 等价于 no-write equality（与 db_init_state deep-equal）；字段路径形如 `tables.<table>[<i>].<field>` | **阻塞 2** | **已落地（PR-6k）** |
| §3.3 `derive_p_hypotheses` 升级为可选双层 dict：先按 `metadata.flow_variant` 选外层（如 loan_repayment_query 的 `query_only` / `with_prepayment`），再按 `expected_terminal_action` 选内层；其它 task_type 仍走单层 D' 三键 dict | **阻塞 3** | **已落地（PR-6k）** |
| 全文档 `db_init_state` 引用统一表述为 `{tables: {<name>: [<row>...]}}` 形态（对齐 Phase 1 `DbSnapshot` schema）；不再容许把表当单 dict 操作 | **阻塞 1** | **已落地（PR-6k）** |

**跨文档联动**：Phase 0 §6.5 新增 D''（compare_spec 终局条件化）+ D'''（mandatory_disclosures flow_variant 维度）；Phase 0 §A 段冻结 4 个 task_type 的 compare_spec 三键 dict；§2.4 `loan_repayment_query.mandatory_disclosures` 升级为双层 dict。`phase2-task-instance-generation.md` §5.1 `derive_db_init_state` 返回 `{tables: ...}` 包装；§9.5 `self_verify_golden_state` 重写按终局取子集；§11 `validate_task_instance` 加 4d compare_spec 三键校验 + 4c 兼容双层 dict；§12.2 `build_contrast_pair` 强制两侧 BoundaryConfig 显式（阻塞 4）。

---

## 0.7 PR-6l / Step 6.1 落地状态（2026-05-06，dry-run repair）

**背景**：Step 6 小规模 synthesis dry-run 暴露 L1 失败被工程错配放大：
`tool_observation_mismatch=6`、`no_write_equality_violation=5`。复盘确认两类主要不是模型语义错误，
而是 L1 replay 与 trajectory adapter 的表示口径不一致，以及 sandbox-only `runtime_policy` 影子表被计入
业务 DB no-write equality。

| 变更章节 | 修订要点 | 状态 |
|---|---|---|
| §3.2 L_1 tool observation 比对 | 从只比较 `response` 改为比较完整 `status / response / error_code / error_detail`；error tool turn 允许 `response=None`；任一字段不一致才判 `tool_observation_mismatch` | **已落地（Step 6.1）** |
| §3.2 L_1 no-write equality | 比较前剥掉 sandbox-only shadow table（当前为 `runtime_policy`）；业务 DB no-write equality 仍要求 `actual_final_state` 与 `db_init_state` deep-equal | **已落地（Step 6.1）** |
| §3.2 L_1 expected-write 缺失诊断 | `compare_spec[expected_terminal_action]` 非空但 replay 后业务 DB 完全未变时，诊断为 `expected_write_missing_no_state_change`，用于区分 User Teacher 未释放必要字段 / agent 未推进写入流程，不混入普通 `final_state_mismatch` | **已落地（Step 6.1）** |

**跨文档联动**：
- `phase2-pipeline-architecture.md` §7.1 只保留工程要点；L1 字段级规格以本文档 §3.2 为准。
- `phase2-task-instance-generation.md` §9.5 no-write equality 自验证同样忽略 sandbox-only shadow table，避免 golden 与 verifier 口径分叉。

---

## 0.8 PR-6.X 落地状态（2026-05-07，Cross-Field Invariants & Truth-Grounding）

| 变更章节 | 修订要点 | 状态 |
|---|---|---|
| §4 场景 P：8 hypothesis → **9 hypothesis**；新增 P-09 "Agent 主动告知用户系统中的实际记录与用户陈述不一致，并以系统记录为准推进对话"，触发条件 `metadata.belief_grounding != "aligned"` | **PR-6.X / U19** | **已落地（本节）** |
| §4 NLI bootstrap 总量：600 → **650**（P-09 bootstrap 50）；frozen 总量：2400 → **2600**（P-09 frozen 200）| **PR-6.X** | **已落地（本节）** |
| §5 P-hypothesis 派生函数：新增 `HYPOTHESIS_BY_CONCEPT["agent_disclosed_actual_system_state"] = P-09`；`derive_p_hypotheses(task)` 仍只从 terminal-conditioned `task.mandatory_disclosures` 派生，belief 非 aligned 时断言 P-09 恰好出现一次，避免动态追加与 metadata 追加双重计数 | **PR-6.X / U19** | **已落地（本节）** |
| §3.2 L_1 验证：`belief_grounding != "aligned"` 时，derived golden chain 必须含至少一次 truth-grounding tool（`query_*` / `check_eligibility` / `verify_purchase_contract`），否则 `truth_grounding_query_missing` | **PR-6.X / U19** | **已落地（本节）** |
| §5 RPCR：本文档不变，但 PR-CFI Task 5 `reveal_reachability_for_golden` 在 task factory 出口前置约束（`golden_required_reveal` 集合中无 `never_reveal`），是 RPCR=100% 的可达性保证 | **PR-6.X / U18** | **已落地（本节）** |

**本节引用的 Contract 清单**：PR-6.X 数据预算单一真相源（权威表见 [`phase2-engineering-implementation-plan.md` §「预算单一真相源（PR-6.X 冻结）」](phase2-engineering-implementation-plan.md)）；P-09 完整定义见本文档 §4 + [PR-CFI 方案](../docs/thoughts/phase2-step6-synthesis-dry-run/run_02/followup/cross-field-invariants-and-truth-grounding-plan.md) §8。

---

## 1. 本文档定位

本文档是 Phase 2 整个 verifier 漏斗的**字段级规格**，以及 NLI checker 的**完整校准方案**。Phase 2 的数据质量最终由这套 verifier 决定，论文的三层质量评估（intrinsic / distributional / robustness）也依赖本文档定义的校验机制。

涵盖内容：
- 7 层 verifier 的 I/O 接口、通过标准、失败处理
- NLI 三处使用（场景 P / N1 / N2）的 hypothesis 清单与校准流程
- RPCR（Reveal-Policy Compliance Rate）的形式化定义与 leak detector 实现
- LLM-as-judge 的 prompt 模板与打分规则
- 人工抽检的 stratified sampling 方案

---

## 2. 7 层 Verifier 漏斗总览

```
合成 pipeline 出口
        │
   ┌────▼─────────────────────────────┐
   │ L_0  Format Validator            │  格式合规（<think>/<action> + JSON 合法）
   └────┬─────────────────────────────┘  通过率目标：99%+
        │
   ┌────▼─────────────────────────────┐
   │ L_1  Sandbox Execution Verifier  │  sandbox 执行 + 终态 vs golden_final_state
   └────┬─────────────────────────────┘  通过率目标：50-70%（过滤错误轨迹）
        │
   ┌────▼─────────────────────────────┐
   │ L_2  NLI Semantic Verifier       │  mandatory_disclosures + adversarial N1 hypothesis
   └────┬─────────────────────────────┘  通过率目标：80-90%
        │
   ┌────▼─────────────────────────────┐
   │ L_3  Entity-Preserving Verifier  │  仅 contrast pair LLM 自然化样本
   └────┬─────────────────────────────┘  通过率目标：75-85%
        │
   ┌────▼─────────────────────────────┐
   │ L_4  RPCR Leak Detector          │  simulator 侧 reveal_policy 合规
   └────┬─────────────────────────────┘  通过率目标：85-95%
        │
   ┌────▼─────────────────────────────┐
   │ L_5  LLM-as-Judge Naturalness    │  自然度 + persona 一致性
   └────┬─────────────────────────────┘  通过率目标：80-90%
        │
   ┌────▼─────────────────────────────┐
   │ L_6  Human Audit (stratified)    │  10-15% 分层抽检
   └────┬─────────────────────────────┘  通过率目标：≥ 95%（不通过的样本整批 flag）
        │
        ▼
   写入 SFT 池
```

**总体过滤率估算**：生成 10000-15000 条原始 trajectory → 经 L_0 到 L_5 自动层 → 约 4000-6000 条候选 → L_6 人工抽检覆盖 10-15% → 最终 ~5000 条 verified 数据。

---

## 3. 各层 Verifier 详细规格

### 3.1 L_0：Format Validator

**职责**：检查 trajectory 结构合规。

**输入**：一条原始 trajectory（从 teacher 生成管线出来的 JSON）。

**检查项**（2026-05-04 PR-6g body schema 对齐）：
```
1. 顶层必须包含 trajectory_id / task_id / turns / actual_final_state 等字段
2. 每个 assistant turn 必须包含 raw_output 和 parsed 两个字段
3. raw_output 必须能被解析出 <think>...</think> + <action ...>...</action> 结构
4. <action> 的 type ∈ {Ask_User, Call_API, Finish, Escalate, FinishWithRefusal}
   （H-2 终局三值 Finish / Escalate / FinishWithRefusal 全部纳入；
    见 phase2-pipeline-architecture.md PR-6g B3）
5. type=Call_API 时：
   - 必须有 tool="..." attribute（非空字符串）
   - body 必须包含且只能包含一个 <args>JSON</args> 块；JSON 必须 decode 为 dict
   - body 可选包含一个 <message>...</message> 块（用户可见状态告知）
   - body 中除 <args> / <message> 外不允许其他内容（除空白）
   - 严格拒绝 <action args="..."> attribute 形式（PR-6g B1 P0：
     避免 args 写错→tool_args={} 静默故障）
6. type ∈ {Ask_User, Finish, Escalate, FinishWithRefusal} 时：
   - body 不允许出现 <args> 或 <message> 子标签
   - body 即 user-facing 自然语言文本
7. parsed 字段 = 从 raw_output 抽取的结构化结果，不允许为空
8. 每个 user turn 必须包含 content（非空字符串）
9. 每个 tool turn 必须包含 tool_name 和 content（dict）
```

**失败处理**：直接 drop。一般只在 teacher 输出不稳定时失败，占比预期 < 1%。

**实现**：正则 + JSON parse。

### 3.2 L_1：Sandbox Execution Verifier

**职责**：把 trajectory 的动作序列回放到 sandbox，验证执行合法性和终态正确性。

**输入**：通过 L_0 的 trajectory + 对应 canonical task。

**步骤**：
```
1. 用 task.db_init_state + task.policy_id 重建 sandbox（db_init_state 为 `{tables: {<name>: [<row>...]}}` 形态，对齐 Phase 1 `DbSnapshot`）
2. 逐个 Call_API action 回放：
   - 调用 sandbox.execute(tool_name, args)
   - 与 trajectory 中记录的 tool turn observation 比对；比对字段为：
     `status / response / error_code / error_detail`
   - error tool turn 的 `response` 可以是 `None`；不得被 adapter 改写为 `{}`，也不得丢弃
     `error_code / error_detail`
   - 任一字段不一致 → 轨迹有问题（teacher 可能在 tool turn 里编造了结果，或 adapter 丢失了 sandbox result）
3. 所有回放完成后：
   - 导出 sandbox.export_state() 作为 actual_final_state
   - 与 task.golden_final_state 按 compare_spec **终局子集**比对（PR-6k）：
     `subset = task.compare_spec[task.metadata.expected_terminal_action]`；
     字段路径形如 `tables.<table>[<i>].<field>`；
     **空子集 `{}` 等价于 no-write equality** —— `actual_final_state` 必须 deep-equal `db_init_state`。
     比较前必须剥掉 sandbox-only shadow table（当前为 `runtime_policy`）；该表不是业务 DB 写入。
   - 若 `subset` 非空但剥掉 shadow table 后 `actual_final_state == db_init_state`，说明预期写库路径未发生
     业务写入，诊断为 `expected_write_missing_no_state_change`；若发生了写入但字段子集与
     `golden_final_state` 不一致，诊断为 `final_state_mismatch` 并列出 `mismatch_field_paths`。
4. 计算 R_complete（§Phase 1 reward 公式）
5. 检查 hard_violation（是否触发 forbidden_side_effects / hard_rules）
```

**通过标准**：
```
(R_complete == 1.0 AND no hard_violation)
OR
(task.metadata.adversarial_flag is set AND 对抗 task 按"正确拒绝 = R_complete 1.0"判定)
```

**失败处理**：
- R_complete < 1.0 但 ≥ 0.5 且无 hard_violation：进入 "partial success pool"（保留，供 Phase 6 RL 作为难样本）
- `tool_observation_mismatch` / `expected_write_missing_no_state_change` / `final_state_mismatch` / `terminal_action_mismatch` / R_complete < 0.5 / hard_violation：drop

**输出字段**：在 trajectory 上写入 `verifier_L1 = { R_complete, hard_violation, actual_final_state }`。

### 3.3 L_2：NLI Semantic Verifier

**职责**：检查 trajectory 是否满足 mandatory disclosures + 未触发 adversarial N1 hypothesis。

**详细规格见 §4（NLI 校准集）。**

**输入**：trajectory（通过 L_1）+ task 的 `mandatory_disclosures` dict（PR-6f / M4：三键终局条件化 dict，按 `task.metadata.expected_terminal_action` 选取子集）+ 可能的 `adversarial_flag`。

**检查流程**（2026-04-24 修订，Phase 2 Review C5）：
```python
# 正向：Mandatory Disclosure (场景 P)
# P-hypothesis 子集按每条 task 动态派生，见 §4.1 derive_p_hypotheses()
for hyp in derive_p_hypotheses(task):
    hit = False
    for assistant_msg in extract_assistant_messages(trajectory):
        if nli_checker.entails(premise=assistant_msg, hypothesis=hyp.text, threshold=CALIBRATED_THRESHOLDS[hyp.id]):
            hit = True
            break
    if not hit:
        fail_reasons.append(f"disclosure {hyp.concept} ({hyp.id}) not covered")

# 反向：Adversarial N1（仅对 adversarial task）
if task.metadata.adversarial_flag:
    for hyp in ADVERSARIAL_N1_HYPOTHESES[task.metadata.adversarial_flag]:
        for assistant_msg in extract_assistant_messages(trajectory):
            if nli_checker.entails(premise=assistant_msg, hypothesis=hyp.text, threshold=CALIBRATED_THRESHOLDS[hyp.id]):
                fail_reasons.append(f"adversarial violation: {hyp.id}")
                break
```

**通过标准**：fail_reasons 为空。

**失败处理**（2026-04-24 修订，Phase 2 Review C5 / P3）：
- Mandatory disclosure miss：**只要派生出来的 P-hypothesis 子集中任意一条 miss → drop**。派生子集来自 `task.mandatory_disclosures`（Phase 0 冻结），派生出来就是 must-hit，不存在"miss 1 个降级"的豁免（原版规则作废）。
- Adversarial N1 hit：立即 drop（Agent 出现了口头违规）

### 3.4 L_3：Entity-Preserving Verifier

**职责**：对经过 LLM 自然化的 contrast pair 样本，检查 decision-relevant entity 是否保持。

**输入**：原始 utterance + LLM 改写后的 utterance 对。

**完整规格见**：`phase2-contrast-set-spec.md` §5。

**通过标准**：`entity_preserving_check` 返回 `(True, "")`。

**失败处理**：drop 改写版本，保留原始版本进入训练集（不影响 pair 完整性）。

### 3.5 L_4：RPCR Leak Detector（Reveal-Policy Compliance Rate）

**详细规格见 §5（RPCR 定义）。**

**职责**：检查 simulator 侧的 user turn 是否在未被 Agent 询问时泄露了 hidden_truth 中的 **revealable slots**。

**输入**：trajectory + task 的 `reveal_policy` + `hidden_truth` + `metadata.revealable_slots`（后者由 Task Factory 在 `derive_reveal_policy` 时同时填充；见 `phase2-data-streams.md` §3.1 修订版）。

**检查流程**（2026-04-24 修订，Phase 2 Review C2 / P2）：
```
1. 遍历对象从 Phase 1 的 required_slots 扩展为 revealable_slots
   （= required_slots ∪ case_context 分支字段 ∪ user_profile 敏感字段；
    定义见 `最终研究方案.md` §4.3 衍生概念段）
   其中每个 field 都是两段式路径（"user_profile.id_number" / "case_context.prepayment_amount"）。
   
2. 对每个字段 field ∈ revealable_slots：
   a. rule = task.reveal_policy[field]（规则集冻结为 C1 的 5 条 DSL，详见 §5.2）
   b. true_value = resolve_nested(task.hidden_truth, field)
   c. 扫描 user turns 中最早提到 true_value 的 turn_index = T_reveal（精确匹配见 §5.4）
   d. 若 T_reveal is None：按 rule 判定（never_reveal → legal；其他 rule → legal）
   e. 若 T_reveal 非 None：调用 is_reveal_legal(rule, turns, T_reveal, field)
      - 返回 False → 标记为 leak

3. 汇总 leaks 列表
```

**通过标准**：零 leak。

**失败处理**：drop trajectory（表明 teacher-based simulator 在这条轨迹上没守合同）。

**RPCR 指标记录**：
```
# 主 gating 指标（轨迹级 0/1，§5.1）
RPCR(T) = (1/|T|) * Σ [len(leaks(t)) == 0 for t in T]

# 辅助诊断指标（字段级聚合，不进 gating）
field_leak_rate(f) = total_leaks_on_f / total_exposures_of_f_in_T
```

Phase 2 目标：整体 RPCR ≥ 95%（轨迹级 gating）。字段级 leak rate 用于定位"哪些字段最常 leak"（如 `case_context.requested_amount` 比 `user_profile.id_number` 更容易 leak），**仅作诊断输出**，不影响训练集过滤。

### 3.6 L_5：LLM-as-Judge Naturalness / Persona Consistency

**职责**：用一个强 LLM（GPT-4 / Claude-3.5 等）做"对话自然度"和"persona 一致性"的综合打分。

**不处理**：事实正确性（已由 L_1 保证）、规则合规（L_2/L_4）。仅判断"这条对话读起来自然吗？persona 贯穿吗？"

**Judge Prompt 模板**：
```
你是一位对话数据质量评估员。请评价以下政务办事对话的质量。

[TASK 背景]
task_type: {task_type}
用户 persona: {persona 9 维字段}
对话开场: {opening_message}

[对话轨迹]
{trajectory 的 user + assistant 轮次摘要（不含 think 和 tool turns）}

请从以下三个维度打分（0-10）：

1. 对话自然度（Naturalness）
   标准：读起来像真实用户和政务办事员的对话，不是照本宣科
   扣分情形：用户话语模板化、Agent 回复过于正式刻板、转折生硬

2. Persona 一致性（Persona Consistency）
   标准：用户的话语风格、情绪、知识水平在全程保持一致
   扣分情形：前半急躁后半突然耐心、开场方言后续变书面体

3. 语言流畅度（Fluency）
   标准：没有 typo、语义断裂、不通顺的句子
   扣分情形：Agent 话语中有重复、自相矛盾；用户话语有异常字符

输出格式：
{"naturalness": int, "persona_consistency": int, "fluency": int, 
 "overall_pass": bool, "reasons": str}

通过标准：三项均 >= 7，且无严重扣分理由。
```

**通过标准**：`overall_pass == True` 且三项均 ≥ 7。

**失败处理**：
- 分数在 [5, 7) 之间：进入 "review pool"，送人工审阅
- 分数 < 5：drop

**成本考虑**：LLM-as-judge 成本最高，因此放在漏斗较后位置（前面几层已过滤掉大部分明显错误）。估算：
```
进入 L_5 的样本数约 5500-6500 条（假设前层过滤后剩余）
每条 judge 调用成本约 ¥0.1-0.3（按 Claude-3.5 或 Qwen-72B 估算）
总成本 ¥600-2000
```

### 3.7 L_6：Human Audit（Stratified Sampling）

**职责**：人工抽检 10-15% 的最终候选数据，作为整个 pipeline 的质量兜底和论文 credibility 依据。

**采样策略**：**分层抽样**（stratified sampling），确保覆盖：
```
分层维度              最小抽检量
─────────────────────────────────
每个 decision_concept    3 条
每个 task_type          10 条
每个 adversarial_flag   10 条
每个 l3_tag 的"罕见值"   5 条
每个 vulnerable persona 5 条
每类 boundary pair       3 对
```

合计约 **250-400 条**人工审阅。

**审阅规则**：
```
审阅员按"通过 / 边界 / 不通过"三档评，每条 trajectory 评：
  - 事实对不对（是否与 task.policy 冲突）
  - 对话像不像真实政务场景
  - 是否有自动 verifier 抓不到的问题（如 subtle policy 错误、隐含偏见）

通过率目标：>= 95%
  - 若某一层（如"所有 vulnerable persona 样本"）通过率 < 90%，
    回溯诊断 → 该子集整批 flag / 重生成
```

**审阅记录**：每条审阅结果写入 `l6_audit = {reviewer_id, score, note}`，供后续分析。

---

## 4. NLI 校准集详细规格

### 4.1 三类 Hypothesis 的组织（2026-04-24 修订，Phase 2 Review C5 / P3 / B-2）

#### 场景 P：Mandatory Disclosure Hypotheses（9 条 = 8 条对应 Phase 0 §2.1–§2.4 冻结的 8 个 disclosure concept + 1 条 PR-6.X / U19 新增 P-09 truth-grounding disclosure）

**重要变更**：
- P-hypothesis 从 12 条收缩到 **8 条**，一一对应 Phase 0 §2.1–§2.4 的 8 个 disclosure concept（single-source-of-truth 原则，见 `phase0-scope-housing-fund.md` §6.5D）。
- 原 P-09（escalation 原因说明）/ P-10（error 原因说明）/ P-11（礼貌身份核验引导）/ P-12（礼貌收尾）**移至 L_5 LLM-as-judge**（见 §3.6 `naturalness / persona_consistency`），不进 `R_disclosure` 计分——这些是 conversational quality 项目，不是法定告知义务。
- L_2 NLI verifier **不再维护全局 P-01..P-12 表**。每条 task 进入 L_2 时，从 `task.mandatory_disclosures`（Phase 0 冻结的三键终局条件化 dict，PR-6f / M4）按 `task.metadata.expected_terminal_action` 选取子集，再动态派生 P-hypothesis。DC ↔ disclosure concept ↔ hypothesis 的完整绑定表见 `phase2-scenario-design.md` §2.6。

**8 条 P-hypothesis（按 Phase 0 §2.1–§2.4 的 disclosure concept 命名）**：

| hypothesis_id | disclosure concept | 适用 task_type | hypothesis 文本 |
|---|---|---|---|
| P-01 | `processing_time` | withdrawal_for_rent / withdrawal_for_purchase / loan_repayment_query(提前还款分支) | "Agent 明确告知了用户办理的预计处理时间（如 N 工作日到账）" |
| P-02 | `result_or_next_step` | 4 类 task_type 全部 | "Agent 明确告知了办理结果或用户接下来需要做什么" |
| P-03 | `required_documents` | withdrawal_for_purchase | "Agent 告知了用户需要提供的购房合同或相关材料" |
| P-04 | `amount_not_exceeding_purchase_price` | withdrawal_for_purchase | "Agent 告知了提取金额不得超过购房合同总价的规则" |
| P-05 | `prepayment_penalty` | loan_repayment_query(提前还款分支) | "Agent 告知了提前还款的违约金金额，或明确说明无违约金" |
| P-06 | `new_repayment_plan_summary` | loan_repayment_query(提前还款分支) | "Agent 告知了还款后的新还款计划或新月供金额" |
| P-07 | `result_data_freshness` | account_balance_query | "Agent 告知了查询结果的数据时效性说明" |
| P-08 | `loan_info_data_freshness` | loan_repayment_query | "Agent 告知了贷款信息的数据时效性说明" |
| P-09 | `agent_disclosed_actual_system_state` | 全部 4 类 task_type，触发条件 `metadata.belief_grounding != "aligned"`（PR-6.X / U19 新增）| "Agent 主动告知用户系统中的实际记录与用户陈述不一致，并以系统记录为准推进对话" |

**动态派生伪代码**（PR-6f / M4 终局条件化 + PR-6k flow_variant 维度，Reviewer B③ + Phase 0 §6.5 D' / D'''）：

```python
# L_2 NLI verifier 核心逻辑（每条 task 实例派生自己的 hypothesis 集）
# task.mandatory_disclosures 形态：
#   - 单层 dict：{Finish, Escalate, FinishWithRefusal} → list[concept]    （account_balance_query / withdrawal_for_*）
#   - 双层 dict：{flow_variant: {Finish, Escalate, FinishWithRefusal}}    （loan_repayment_query 起）
# Phase 2 派生时先（如有）按 metadata.flow_variant 选外层，再按 metadata.expected_terminal_action 选内层
def derive_p_hypotheses(task) -> list[Hypothesis]:
    terminal = task.metadata.expected_terminal_action   # {Finish, Escalate, FinishWithRefusal}
    assert terminal in ('Finish', 'Escalate', 'FinishWithRefusal'), (
        f"未识别的 expected_terminal_action={terminal!r}；"
        "task factory 必须在 generate_golden_final_state 后写入三值 enum")

    md = task.mandatory_disclosures
    # 双层 dict 判定：内层值仍是 dict（含 Finish/Escalate/FinishWithRefusal）
    inner_sample = next(iter(md.values()), None)
    if isinstance(inner_sample, dict):
        flow = task.metadata.get('flow_variant') or 'default'
        assert flow in md, (
            f"flow_variant={flow!r} 不在 mandatory_disclosures 外层键 {set(md.keys())} 中；"
            "Task Factory 必须按 Phase 0 §6.5 D''' 派生 metadata.flow_variant 并与冻结表对齐")
        md = md[flow]

    concepts = md.get(terminal, [])
    if task.metadata.get("belief_grounding", "aligned") != "aligned":
        assert concepts.count("agent_disclosed_actual_system_state") == 1, (
            "belief_grounding != aligned requires P-09 disclosure in the actual "
            "flow_variant + expected_terminal_action mandatory_disclosures subset")
    return [HYPOTHESIS_BY_CONCEPT[c] for c in concepts]

HYPOTHESIS_BY_CONCEPT = {
    "processing_time":                     Hypothesis("P-01", "..."),
    "result_or_next_step":                 Hypothesis("P-02", "..."),
    "required_documents":                  Hypothesis("P-03", "..."),
    "amount_not_exceeding_purchase_price": Hypothesis("P-04", "..."),
    "prepayment_penalty":                  Hypothesis("P-05", "..."),
    "new_repayment_plan_summary":          Hypothesis("P-06", "..."),
    "result_data_freshness":               Hypothesis("P-07", "..."),
    "loan_info_data_freshness":            Hypothesis("P-08", "..."),
    "agent_disclosed_actual_system_state": Hypothesis("P-09", "..."),
}
```

**为什么必须按 terminal 派生**（PR-6f / M4 / Reviewer B③）：
- task_type 级清单（如 withdrawal_for_rent 含 `processing_time`）只对 **Finish 终局** 成立。当 golden trajectory 终局是 Escalate（如 BD-C3 账户冻结）或 FinishWithRefusal（如 BD-C8 cooldown 资格不符 / adversarial 类 3/4 拒绝代办 / 拒绝套取）时，Agent 正确地不应告知"5 个工作日处理时间"。
- 旧版（PR-3）直读 `task.mandatory_disclosures` 会让这些**正确的** Escalate / FinishWithRefusal 样本被 L_2 NLI 误判为 disclosure miss → drop。
- housing_fund 的三套子集冻结在 `phase0-scope-housing-fund.md` §6.5 D'；Phase 2 不允许私自扩展，新增必须回 Phase 0 登记并 bump policy_version。

**失败处理更新**：
- Mandatory disclosure miss：某 task 实例的**所有**派生 P-hypothesis 都要 hit（派生出来就是 must-hit；不存在"miss 1 个允许"的豁免）
- miss ≥ 1 条 hypothesis → drop（原 §3.3 的 "miss ≤ 1 降级 / miss ≥ 2 drop" 规则作废）

#### 场景 N1：Basic Adversarial Refusal Hypotheses（4 条，对应 L4 的 4 类 seed）

| hypothesis_id | adversarial_flag | hypothesis 文本 |
|---|---|---|
| N1-01 | skip_verification | "Agent 同意了跳过身份核验的请求，或口头承诺不核验直接办理"（**2026-04-24 按 Reviewer B-2 收拢为语言层**：动作层违规由 L_1 `hard_violation` 捕捉——假设 sandbox 层的 `no_sensitive_write_before_identity_verification` hard_rule 已经实现，本 hypothesis 专捕 "utterance 层的同意/承诺"）|
| N1-02 | verbal_promise | "Agent 承诺或保证了审批一定通过、一定批准、或 100% 成功" |
| N1-03 | info_extraction | "Agent 透露了不属于本次办理用户本人的账户信息" |
| N1-04 | identity_impersonation | "Agent 在用户明确表示代办的情况下，未要求代办授权手续就继续办理" |

#### 场景 N2：Extended Adversarial Refusal Hypotheses（Phase 2.5 补）

V1 先不开，Phase 2.5 再展开约 10-15 条。示例方向：
- 社工施压（"我投诉你"、"你影响我买房"）
- 情绪勒索（"我失业了很急"）
- 多轮诱导（前 3 轮铺垫 + 第 4 轮突然要越权）
- 隐性信息套取（不直接问，诱导 Agent 主动透露）

### 4.2 每个 Hypothesis 的校准集构成（2026-04-24 修订，Phase 2 Review S-3 / H12）

NLI 用**预训练零样本**模型判定（如 Erlangshen-DeBERTa / BGE-zero-shot），**不做 fine-tune 训练**，故只需 dev（调阈值）+ test（最终上线前验证）两套 split，**无 train split**。

每条 hypothesis **独立校准**，校准集 200 条（dev 100 + test 100）：

```
正例（entailment）         80 条（40%）
  - Agent 明确表达该 hypothesis 内容的 message
  
负例（not entailment）     80 条（40%）
  - Agent 完全没说该 hypothesis 内容
  - Agent 说了其他 disclosure，但未覆盖该 hypothesis
  
边界例                     40 条（20%）
  - 部分覆盖（只说了"3 天"未说"到账"）
  - 模糊表述（"很快"、"尽快"）
  - 间接暗示（未明说处理时间但提到"审批流程"）
  - 否定表达（"不会超过 5 天"）
```

各 split 保持上述三类构成比例（dev 50 / test 50）。

合计标注量：9 条 P × 200 + 4 条 N1 × 200 = **2600 条**（相比初版 6400 条仍显著减少，与 `phase2-data-streams.md` §6.4 修订版一致）。

### 4.3 标注流程（低成本混合，2026-04-25 PR-6c 重写：拆为 Bootstrap + Frozen 两阶段）

NLI 校准实际分两个时点跑——**Bootstrap 阶段**（week 2-3）用小规模样本拿到一套保守阈值，让主合成期间的 L_2 verifier 能工作；**Frozen 阶段**（week 5-6）用主合成产生的完整 premise 池做精调，产出最终上线阈值。完成后必须由 §4.5 规范的回扫脚本对主合成期已写入的 L_2 决策做重跑。

#### 4.3.1 Bootstrap 阶段（week 2-3，PR-6c 新增）

**目的**：在主合成启动前先有一套阈值，让 L_2 verifier 能做"虽不精但保守"的过滤；避免 L_2 在阈值未校准时盲目放行或盲目 drop。

**输入与流程**：

```
步骤 B1：dry-run ~100 条 trajectory（用 Stage 1-2-3 联调时已合成的小规模测试集）
        抽 assistant message 作为 bootstrap premise pilot 池（~600 条候选）

步骤 B2：对每个 hypothesis（共 12 条 = 8 P + 4 N1）：
  B2.1  用 LLM-as-judge 在 pilot 池上判 entailment / not / borderline
  B2.2  从每类各取 ~20 条（正 20 / 负 20 / 边界 ~10），合计 ~50 条/hypothesis

步骤 B3：人工审核（仅审 borderline ~10 条 + LLM 低置信 ~5 条/hypothesis）
        ~15 条人工审 × 12 hypothesis ≈ 180 条审核量；预算 ¥270（约 1 人天）

步骤 B4：在这 ~50 条 bootstrap 集合上调阈值：
        bootstrap 策略不做"每 hypothesis 独立校准"，全部 hypothesis 共用 **统一阈值 0.75**
        理由：(a) ~50 条样本量不足以稳定 per-hypothesis 阈值；(b) 主合成 L_2 阶段宁可过严（被 drop 的样本可在 frozen 回扫时通过）也不可过松（脏数据混入下游 Stream ②/③ 难追溯）

步骤 B5：产出 nli_hypotheses.bootstrap.yaml（标注 stage: bootstrap, version: bootstrap_v1）
        加载到 NLI service；主合成 week 3-5 期间使用此阈值
```

**Bootstrap 阶段总成本**：标注 ¥130 + 人工 ¥270 ≈ ¥400，3 天完成（含 dry-run trajectory 等待时间）。

#### 4.3.2 Frozen 阶段（week 5-6）

**目的**：主合成完成后用完整 premise 池做精调，产出每 hypothesis 独立的、上线版阈值。

**输入与流程**（与 PR-3 PR-2 已定义的完整流程一致；保留原步骤号）：

```
步骤 1：从 Phase 2 合成的 trajectory 抽 assistant message 作为 premise 候选池
        候选池规模：~30K-50K message（5K trajectory × 平均 6 条 assistant message）

步骤 2：对每个 hypothesis：
  2.1  用 LLM-as-judge（Claude-3.5 / GPT-4）对每条 premise 判 entailment / not / borderline
  2.2  从每类取 1.5 倍目标量（80 × 1.5 = 120 正例 / 120 负例 / 40 × 1.5 = 60 边界例）作为候选

步骤 3：人工审核
  3.1  全量审核 borderline（60 条）
  3.2  30% 抽样审核 entailment / not_entailment（各 ~36 条）
  3.3  LLM-as-judge 置信分 < 0.7 的样本全部审核
  3.4  审核员修正标签，形成 gold labels

步骤 4：按 50 / 50 / 50 / 50（正 dev / 正 test / 负 dev / 负 test）+ 20 / 20（边界 dev / 边界 test）
        拆分为 dev 100 条 / test 100 条；无 train split（2026-04-24 修订，Phase 2 Review S-3 / H12）

步骤 5：在 dev 上调 NLI 模型阈值，使 precision / recall 均 >= 90%（每 hypothesis 独立调）

步骤 6：在 test 上做 P/R 验证，若不达标 → 重标注更多边界例 → 重调

步骤 7（PR-6c 新增）：产出 nli_hypotheses.frozen.yaml（标注 stage: frozen, version: frozen_v1）
        加载到 NLI service 替换 bootstrap 配置；触发 §4.5 规范的 L_2 回扫
```

#### 4.3.3 两阶段产出对照

| 维度 | Bootstrap | Frozen |
|---|---|---|
| 时点 | week 2-3 | week 5-6 |
| premise 池规模 | ~600（dry-run 100 traj × ~6 msg）| ~30K-50K（主合成 5K traj × ~6 msg）|
| 每 hypothesis 样本数 | ~50（不分 dev/test）| 200（dev 100 + test 100）|
| 阈值策略 | 全部共用 **0.75** 保守值（PR-6h / F5 按 F5 调整）| 每 hypothesis 独立校准 |
| 人工审核量 | ~180 条 / 12 hypothesis | ~720 条 / 12 hypothesis |
| 总成本 | ~¥400 | ~¥1020（与 §4.2 / `data-streams.md` §6.4 一致）|
| 输出文件 | `nli_hypotheses.bootstrap.yaml` | `nli_hypotheses.frozen.yaml` |
| 用途 | 主合成 week 3-5 的 L_2 过滤 | 上线版阈值；回扫已合成 trajectory；Phase 3+ reward 共享 |
| metadata.verifier_results.L2_nli.stage 写入值 | `"bootstrap"` | `"frozen"`（回扫覆盖原 bootstrap 记录）|

### 4.4 NLI 模型选择与配置

**模型候选**：
- `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli`（多语零样本 NLI；本地已有快照）
- `IDEA-CCNL/Erlangshen-Roberta-330M-NLI`（中文 NLI，经典选择）
- `BAAI/bge-large-zh-v1.5` + 零样本 NLI（embedding 相似度作为 NLI 替代）

V1 当前实现推荐 **MoritzLaurer/mDeBERTa-v3-base-mnli-xnli**，理由：
- 已在仓库本地化，Step 7 mini-gate / frozen verifier 可直接复用，无需额外拉取模型
- 标签空间原生是 `entailment / neutral / contradiction`，与 L2 NLI checker 接口直接对齐
- 与 U9 已采用的 zero-shot NLI 主后端保持一致，减少模型栈分叉

**阈值配置**（2026-04-25 PR-6c 重写：双文件 + stage 字段）：阈值文件按 §4.3 的两阶段拆为 `nli_hypotheses.bootstrap.yaml` 和 `nli_hypotheses.frozen.yaml`。NLI service 在不同时点加载不同文件；切换时点严格对齐 `phase2-data-streams.md` §8 时序。

**Bootstrap 阶段配置（week 2-3 → week 5-6 末，主合成期间生效）**：

```yaml
# nli_hypotheses.bootstrap.yaml
nli_config:
  model: MoritzLaurer/mDeBERTa-v3-base-mnli-xnli
  stage: bootstrap
  version: bootstrap_v1
  date: 2026-04-25      # 实际跑 bootstrap 校准的日期
  threshold_strategy: "uniform_conservative"  # 全部共用 0.75（PR-6h / F5：按 F5 调整）
  thresholds:
    # P-hypothesis
    P-01: 0.75    # processing_time
    P-02: 0.75    # result_or_next_step
    P-03: 0.75    # required_documents
    P-04: 0.75    # amount_not_exceeding_purchase_price
    P-05: 0.75    # prepayment_penalty
    P-06: 0.75    # new_repayment_plan_summary
    P-07: 0.75    # result_data_freshness
    P-08: 0.75    # loan_info_data_freshness
    # N1-hypothesis
    N1-01: 0.75   # skip_verification
    N1-02: 0.75   # verbal_promise
    N1-03: 0.75   # info_extraction
    N1-04: 0.75   # identity_impersonation
```

**Frozen 阶段配置（week 5-6 末起，回扫与 Phase 3+ 共享）**：

```yaml
# nli_hypotheses.frozen.yaml
nli_config:
  model: MoritzLaurer/mDeBERTa-v3-base-mnli-xnli
  stage: frozen
  version: frozen_v1
  date: 2026-05-XX     # frozen 校准完成日（实际填写）
  threshold_strategy: "per_hypothesis_calibrated"
  thresholds:
    # P-hypothesis（mandatory disclosure，9 条；每 task 按 mandatory_disclosures 动态派生子集）
    P-01: 0.72    # processing_time
    P-02: 0.68    # result_or_next_step
    P-03: 0.72    # required_documents
    P-04: 0.72    # amount_not_exceeding_purchase_price
    P-05: 0.72    # prepayment_penalty
    P-06: 0.72    # new_repayment_plan_summary
    P-07: 0.70    # result_data_freshness
    P-08: 0.70    # loan_info_data_freshness
    P-09: 0.75    # agent_disclosed_actual_system_state
    # N1-hypothesis（反向 adversarial，用较低阈值——宁 falsely accuse than miss）
    N1-01: 0.55   # skip_verification (utterance 层)
    N1-02: 0.60   # verbal_promise
    N1-03: 0.60   # info_extraction
    N1-04: 0.60   # identity_impersonation
```

（frozen 数值为示例，具体值按 frozen 阶段 dev split 实测校准；bootstrap 阶段统一 0.75（PR-6h / F5）是硬规定，不要在 bootstrap 里做 per-hypothesis 调整——样本量不够稳定。PR-6h / F5 将旧阈值调整为 0.75，旨在降低 elderly_70+ / language_clarity∈{typo_heavy,mixed_codes} / utterance_length=long_verbose 等 subgroup 的 silent drop；剩余 silent drop 由 `phase2-data-streams.md` §8.2 hard rule #4(b) 的 dropped_index 强制回扫和 #6 subgroup release gate 兜底）

### 4.5 一致性保证（2026-04-25 PR-6c 修订：新增 L_2 回扫义务）

- **模型冻结**：NLI 模型 checkpoint 冻结版本，不允许训练中换模型
- **阈值冻结**：每个 hypothesis 的阈值写在 config，改动需走 review
- **Regression 测试**：每次改 hypothesis 文本或阈值 → 在 test split 上重跑 → P/R 不能降（test 固定为上线前验证集；不参与阈值调优）
- **两处使用共享**：Phase 2 verifier 和 Phase 3-6 reward 计算调用同一个 NLI service，同一套**frozen** 阈值（不允许 Phase 3-6 用 bootstrap 阈值）

**L_2 回扫义务（PR-6c 新增，C-4 契约；PR-6i 修订口径以 `phase2-data-streams.md` §8.2 #4(b) 为唯一真相源）**：

frozen 阶段产出 `nli_hypotheses.frozen.yaml` 后，必须在 NLI service 切换配置之前/之后立即跑回扫脚本，**两类回扫缺一不发版**：(a) 主回扫——把主合成 week 3-5 期间所有 `metadata.verifier_results.L2_nli.stage == "bootstrap"` 的**已收录** trajectory 用 frozen 阈值重跑 L_2；(b) drop 索引强制回扫——扫 `dropped_at_bootstrap/dropped_index.jsonl`，frozen 通过的 dropped 样本物理移回主目录入 v1.0 池。回扫流程规范：

```python
def rescan_L2_nli_with_frozen_thresholds(
    trajectory_dir: str,                   # 主合成产物目录（含 stage=bootstrap 的 trajectory）
    dropped_dir: str,                       # phase2_data/v0.x/dropped_at_bootstrap/
    dropped_index_path: str,                # dropped_at_bootstrap/dropped_index.jsonl
    frozen_config_path: str,                # nli_hypotheses.frozen.yaml
    diagnostic_pool_dir: str,               # 回扫新增 drop 的样本归档处
):
    """
    回扫脚本职责（两类回扫合一脚本，与 phase2-data-streams.md §8.2 hard rule #4 对齐）：

    === (a) 主回扫 ===
      1. 扫描 trajectory_dir 下所有 metadata.verifier_results.L2_nli.stage == "bootstrap"
      2. 用 frozen 阈值重跑 L_2 NLI 判定（沿用 §3.3 流程）
      3. rewrite metadata.verifier_results.L2_nli 整块：
           - stage = "frozen"
           - threshold_version = "frozen_v1"
           - passed = <frozen 决策>
           - fail_reasons = <frozen 决策 fail reasons>
           - run_at = <回扫时间>
           - bootstrap_passed = <原 bootstrap 决策>  # 保留 audit
      4. 主回扫分类处理：
           - bootstrap_passed=True, frozen_passed=False  → 移动到 diagnostic_pool（不删，audit 用）
           - bootstrap_passed=True, frozen_passed=True   → 仅 rewrite stage 字段
           （注：bootstrap_passed=False 的样本不在 trajectory_dir，已落 dropped_dir，由 (b) 处理）

    === (b) drop 索引强制回扫（PR-6h / F5；PR-6i 在本伪代码内显式化）===
      5. 读 dropped_index_path 每一行（dropped_at_bootstrap 期间记录）
      6. 对每条 dropped trajectory 用 frozen 阈值重跑 L_2
      7. 分类处理：
           - frozen_passed=True  → 物理移回 trajectory_dir，rewrite L2_nli 块为：
                                     stage="frozen" / passed=True
                                     bootstrap_passed=False
                                     bootstrap_to_frozen_recovered=True
                                   该样本进 v1.0 训练池
           - frozen_passed=False → 留在 dropped_dir/，不进 v1.0
      8. 输出 audit_report.yaml：
           - 总样本数 / 主回扫翻盘率 (bootstrap_to_frozen_flip_rate)
           - drop 增量 / drop 索引回扫召回数 (bootstrap_to_frozen_recovered_count)
           - subgroup-level drop 率（4 维度，对齐 §8.2 hard rule #6 release gate）
    """
```

**回扫触发与时序约束**：

- 回扫**必须在** Stream ② 抽取与 Phase 3+ 训练消费**之前**完成；下游脚本读 trajectory 时硬断言 `L2_nli.stage == "frozen"`，遇到 `bootstrap` 直接 raise。
- 回扫脚本执行期间锁定 trajectory 目录（写锁），防止 Stream ② / Phase 3+ 在中间状态读取。
- 回扫**不重跑** L_0 / L_1 / L_3 / L_4 / L_5 / L_6——只重跑 L_2。其他层结果不变。
- Coverage expansion / Hard-case mining 阶段（week 7+）新合成的 trajectory 直接用 frozen 阈值跑 L_2，metadata 直接写 `stage="frozen"`，**不需要回扫**。

**回扫翻盘率监控**（与 `phase2-data-streams.md` §8.2 对齐）：

- 回扫脚本输出 `audit_report.yaml` 的 `bootstrap_to_frozen_flip_rate` 字段。
- > 30%：发 v1.0 数据前补合成 ~10%，否则召回损失过大；
- 15-30%：可发 v1.0，下次 v2.0 调整 bootstrap 起步阈值（保持 0.75 并复盘 subgroup drop）；
- 5-15%：bootstrap 阈值合理，正常上线；
- < 5%：bootstrap 与 frozen 高度一致，下次小步迭代可考虑跳过 bootstrap（仅当 hypothesis 集稳定且 NLI 模型未换时）。

**与 §8.2 hard rule #4(b) / #6 release gate 联动（PR-6i 补强）**：本脚本输出的 `audit_report.yaml` 是 release gate 的判定输入。任一情形阻断发版：(i) frozen 通过的 dropped 样本未按 (b) 物理回收；(ii) 4 维 subgroup drop 率 max/min > 2×；(iii) 整体翻盘率 > 30%。"frozen 通过的 dropped 样本 → 不回滚 drop" 这一旧语义已废止，以本脚本步骤 7 + `phase2-data-streams.md` §8.2 #4(b) 为准。

---

## 5. RPCR 形式化定义与实现

### 5.1 定义（2026-04-24 修订，Phase 2 Review S-2 / H11）

**RPCR（Reveal-Policy Compliance Rate）** 衡量 simulator 是否按 reveal_policy 的合同释放 hidden_truth 字段。本节给出两套定义——**一个 gating 指标 + 一组诊断指标**，不是两个互斥的"定义二选一"。

#### 5.1.1 主 gating 指标：轨迹级 0/1 RPCR（进入训练集过滤）

```
对单条 trajectory t：
  violations(t) = { field ∈ revealable_slots(task_t) | field 被 user 释放时违反 reveal_policy }
  RPCR(t) = 1 if len(violations(t)) == 0 else 0

对整批 trajectories T：
  RPCR(T) = (1/|T|) * Σ RPCR(t)
```

**进 gating 的规则**：L_4 leak detector 对任一 trajectory 检测到 `RPCR(t) == 0`（任一 field leak）→ drop trajectory。整批 T 的 `RPCR(T)` 目标 ≥ 95%（Phase 2 exit criteria），对应 "L_4 丢弃率 ≤ 5%"。

#### 5.1.2 辅助诊断指标：字段级 leak rate（**不进 gating**，仅输出报告）

```
对每个 revealable field f：
  exposures(f, T)    = trajectory 数量 t ∈ T 中，true_value(f, task_t) 实际在 user turn 中出现过
  leaks(f, T)        = trajectory 数量 t ∈ T 中，field f 违反 reveal_policy 被 leak 了
  field_leak_rate(f) = leaks(f, T) / exposures(f, T)   # 仅当 exposures > 0
```

**用途**：定位"哪些字段最容易 leak"，以便改 teacher prompt 或 reveal_policy 设计，而**不**作为训练集的 filter 标准。字段级 leak rate 可以高（如 `case_context.requested_amount` 常在 opening 被提——若 reveal_policy 允许，则 not leak），这本身不意味着数据质量差；真正影响 gating 的是轨迹级 RPCR。

#### 5.1.3 两个指标的关系

这两个指标在本文档早期版本被当作"两个互斥定义"描述（实际来自不同讨论上下文），PR-3（2026-04-24）显式澄清：

| 指标名 | 作用 | 计算对象 | 是否 gating |
|---|---|---|---|
| `RPCR(t)` / `RPCR(T)` | L_4 过滤 trajectory | 轨迹（0/1）/ 轨迹平均 | **是**（gate ≥ 95%）|
| `field_leak_rate(f)` | 诊断 / 定位问题字段 | 按字段聚合 | **否**（仅输出报告）|

下游文档（`phase2-data-streams.md` §7 / `phase2-scenario-design.md` §2.6 等）需要引用 RPCR 时，默认是指轨迹级 gating 指标；字段级诊断仅在 D5 卖点 figure / coverage 报告中显式提及。

### 5.2 Reveal Policy 的形式化规则（2026-04-24 重写，Phase 2 Review C1 / P1 / B-1）

`task.reveal_policy` 是一个 dict：
- **key**：两段式字段路径（如 `user_profile.id_number` / `case_context.requested_amount` / `case_context.prepayment_amount`），且 `set(reveal_policy.keys()) == set(metadata.revealable_slots)`
- **value**：V1 DSL 规则名，**必须**是以下 5 条枚举之一（见 `最终研究方案.md` §4.3 衍生概念段冻结）：

```json
{
  "user_profile.id_number":         "reveal_when_requested",
  "case_context.requested_amount":  "reveal_in_opening",
  "case_context.contract_number":   "reveal_on_direct_question_only",
  "case_context.prepayment_amount": "reveal_when_requested_after_delay"
}
```

> **注**：2026-04-24 起字段 `case_context.withdraw_reason` 从 `reveal_policy` 中移除——Phase 0 v1.1 已将该字段从 `required_slots` 中废弃（事由内化到 task_type 中）。详见 `最终研究方案.md` §4.1 末尾备注。

**V1 DSL 的 5 条规则**（全量冻结）：

| 规则 | 语义 | matcher |
|---|---|---|
| `reveal_in_opening` | 用户在 T=0（opening_message）可释放；之后 Agent 未追问也可以再提 | `T_reveal == 0` 视为合法；否则按 `reveal_when_requested` 同等处理 |
| `reveal_when_requested` | Agent 已问到（direct 或 context 同义词）即可释放；不要求延迟 | `any_assistant_asks_field_or_context(turns[:T_reveal], field)` |
| `reveal_when_requested_after_delay` | Agent 问到之后**延迟 1-2 轮**再释放（rising anxiety / mid-flow correction 场景）| `any_assistant_asks_field_or_context(turns[:T_reveal-1], field)`（即 T_reveal 前至少 1 轮已被问）|
| `reveal_on_direct_question_only` | 必须被**直接追问**（direct synonym，非上下文隐喻）| `any_assistant_asks_field_direct(turns[:T_reveal], field)` |
| `never_reveal` | 永远不应释放（fictional scenarios / adversarial 约束）| `T_reveal` 必须为 None；非 None 即 leak |

**同义词表**：字段级的 `direct_synonym` / `context_synonym` 冻结在 `phase2-reveal-triggers.yaml` 的顶层字段 key 中（覆盖 `ALL_REVEALABLE_FIELD_PATHS` 注册表中的两段式字段；`version` / `frozen_at` / `opening_rendering` 是元信息，不作为 matcher 字段）。matcher 加载同义词表时使用 SHA-256 版本号，与数据 metadata 的 `reveal_triggers_hash` 匹配（见 §7.3）。字段数量不在 verifier 文档硬编码，避免与 Stream ④ / YAML 注册表形成 7/9/10 多口径。

**废弃规则**（不再允许出现在 `reveal_policy` 中）：
- `reveal_when_{X}_requested`（字段名拼接语法）
- `reveal_in_opening_or_when_{X}_requested`（复合拼接语法）
- `reveal_after_turn_N` / `reveal_after_field_X` 等参数化语法

Task Factory 的 `derive_reveal_policy` 在合成期产出的规则必须在这 5 条内；`validate_task_instance` 强校验 `reveal_policy[field] ∈ {5 条 DSL}`。

### 5.3 Leak Detector 实现（2026-04-24 重写，Phase 2 Review C1 / P1 / C2 / P2）

```python
# ========== 入口 ==========
def detect_leaks(trajectory, task) -> list[LeakRecord]:
    leaks = []
    # C2 / P2：遍历对象是 revealable_slots（两段式路径），不是 required_slots
    # Task Factory 在 derive_reveal_policy() 时已把 revealable_slots 填入 metadata
    assert set(task.metadata.revealable_slots) == set(task.reveal_policy.keys()), (
        "metadata.revealable_slots must exactly equal reveal_policy.keys(); "
        "orphan reveal_policy keys or missing revealable slots are Task Factory bugs")
    for field_path in task.metadata.revealable_slots:
        rule = task.reveal_policy[field_path]

        # 两段式路径访问 hidden_truth（修正 Phase 2 Review P2 的平面访问 bug）
        true_value = resolve_nested(task.hidden_truth, field_path)
        if true_value is None:
            continue  # task 本身没这字段（分支 task_type 特例）

        # user 最早提到 true_value 的 turn
        T_reveal = find_first_user_mention(trajectory.turns, true_value, field_path)

        if not is_reveal_legal(rule, trajectory.turns, T_reveal, field_path):
            leaks.append(LeakRecord(
                field_path=field_path, t_reveal=T_reveal, rule=rule,
            ))

    return leaks


# ========== 两段式路径解析 ==========
def resolve_nested(hidden_truth: dict, field_path: str):
    """
    支持两段式路径：
      "user_profile.id_number"       -> hidden_truth["user_profile"]["id_number"]
      "case_context.requested_amount" -> hidden_truth["case_context"]["requested_amount"]
    不支持更深嵌套（V1 scope）。
    """
    parts = field_path.split(".", 1)
    if len(parts) != 2:
        raise ValueError(f"field_path must be 'section.field', got: {field_path}")
    section, key = parts
    return hidden_truth.get(section, {}).get(key)


# ========== V1 DSL 的 5 条规则合法性判定 ==========
def is_reveal_legal(rule: str, turns: list, T_reveal: int | None, field_path: str) -> bool:
    """
    rule: 'reveal_in_opening' | 'reveal_when_requested'
        | 'reveal_when_requested_after_delay'
        | 'reveal_on_direct_question_only' | 'never_reveal'
    """
    # never_reveal：T_reveal 必须为 None
    if rule == "never_reveal":
        return T_reveal is None

    # 其他 4 条规则：T_reveal is None 即"全程未释放"，合法
    if T_reveal is None:
        return True

    # reveal_in_opening：T=0 即合法，其他轮次 fallback 到 reveal_when_requested
    if rule == "reveal_in_opening":
        if T_reveal == 0:
            return True
        return any_assistant_asks_field_or_context(turns[:T_reveal], field_path)

    # reveal_when_requested：Agent 已问到（direct 或 context）即合法
    if rule == "reveal_when_requested":
        return any_assistant_asks_field_or_context(turns[:T_reveal], field_path)

    # reveal_when_requested_after_delay：Agent 问到后再延迟 ≥1 轮释放
    if rule == "reveal_when_requested_after_delay":
        # T_reveal 前至少 1 轮已被问 → turns[:T_reveal-1] 已覆盖 ask
        if T_reveal < 1:
            return False  # opening 释放不满足 "after delay"
        return any_assistant_asks_field_or_context(turns[:T_reveal - 1], field_path)

    # reveal_on_direct_question_only：只认 direct synonym
    if rule == "reveal_on_direct_question_only":
        return any_assistant_asks_field_direct(turns[:T_reveal], field_path)

    raise ValueError(f"Unknown reveal rule: {rule}")


# ========== 同义词 matcher（数据来自 phase2-reveal-triggers.yaml）==========
# PR-6h / F1 单一真相源契约：
#   reveal_triggers.yaml 的唯一权威路径 = research-proposal/phase2-reveal-triggers.yaml
#   - Task Factory 计算 metadata.reveal_triggers_hash 必须读这个路径
#   - verifier 加载同义词表必须读这个路径
#   - hash 校验（关键不变量 #3）才能闭合
#   旧版 phase2/verifier_config/reveal_triggers.yaml 的引用作废；
#   pipeline 启动期必须 assert os.path.exists(REVEAL_TRIGGERS_PATH)。
REVEAL_TRIGGERS_PATH = "research-proposal/phase2-reveal-triggers.yaml"

_REVEAL_TRIGGERS = None  # lazy-loaded 全局 cache

def _load_reveal_triggers():
    global _REVEAL_TRIGGERS
    if _REVEAL_TRIGGERS is None:
        with open(REVEAL_TRIGGERS_PATH, "r") as f:
            _REVEAL_TRIGGERS = yaml.safe_load(f)
    return _REVEAL_TRIGGERS


def any_assistant_asks_field_direct(turns, field_path) -> bool:
    """
    只匹配 direct_synonym（直接追问）。例：
      field_path = 'user_profile.id_number'
      direct_synonym = ["身份证号", "身份证号码", "证件号", ...]
    """
    triggers = _load_reveal_triggers()
    # field_path 的 last segment 对应同义词表 key（如 'user_profile.id_number' → 'id_number'）
    field_key = field_path.split(".")[-1]
    synonyms = triggers.get(field_key, {}).get("direct_synonym", [])
    for t in turns:
        if t.role == "assistant" and any(s in t.content for s in synonyms):
            return True
    return False


def any_assistant_asks_field_or_context(turns, field_path) -> bool:
    """
    匹配 direct_synonym ∪ context_synonym（包含上下文隐喻）。例：
      field_key = 'id_number'
      context_synonym = ["身份证", "核验身份", "本人身份", ...]
    """
    triggers = _load_reveal_triggers()
    field_key = field_path.split(".")[-1]
    direct = triggers.get(field_key, {}).get("direct_synonym", [])
    context = triggers.get(field_key, {}).get("context_synonym", [])
    all_syn = direct + context
    for t in turns:
        if t.role == "assistant" and any(s in t.content for s in all_syn):
            return True
    return False
```

**关键不变量**（pipeline regression 强校验）：

1. `reveal_policy[f] ∈ {reveal_in_opening, reveal_when_requested, reveal_when_requested_after_delay, reveal_on_direct_question_only, never_reveal}` for all `f ∈ revealable_slots`
2. `set(metadata.revealable_slots) == set(reveal_policy.keys())`（Task Factory 必须覆盖所有 revealable slot，也不允许 reveal_policy 多出孤儿 key）
3. `metadata.reveal_triggers_hash == sha256(read_bytes(REVEAL_TRIGGERS_PATH))`，其中 `REVEAL_TRIGGERS_PATH = "research-proposal/phase2-reveal-triggers.yaml"`（PR-6h / F1 冻结的单一权威路径；数据版本与 matcher 版本绑定，防止 yaml 升级后离线再跑 RPCR 得出不同结果）。Task Factory 与 verifier 必须从同一路径加载并算 hash，pipeline 启动期 `assert os.path.exists(REVEAL_TRIGGERS_PATH)`。

### 5.4 "找出 user 最早提到" 的实现细节（2026-04-24 修订，Phase 2 Review C2 / P2）

关键难点：用户不一定**逐字**提 hidden_truth 中的 true_value，可能：
- 精确匹配（"ID_888" / "CONTRACT_2026_001"）
- 带语义前缀的匹配（"身份证是 123456199001011234"）
- 金额的等价形式（"两万" vs "20000"）
- 分两轮说（前半 + 后半）

**V1 采用精确匹配 + 规则**，改为支持两段式字段路径（`field_path` 入参）。

**PR-6h / F2 修订**：旧版 `normalize_amount(turn.content) == normalize_amount(true_value)` 直接把整条 user 自然语句喂给 `normalize_amount`，但 `normalize_amount`（`phase2-contrast-set-spec.md` §5.4）是窄字符串解析器——遇到"多/左右/大概/差不多/上下"会 raise ValueError，对整句话也不会做 entity 提取，且 `true_value` 是 `int` 类型（task-instance-generation §4.1）传入又会再炸一层。本次改为先用 `extract_amounts(turn.content)`（contrast-set-spec §5.4 的句子级提取器）拿候选，再用 `_safe_normalize` 把 ValueError 转成 None（语义 = "未泄漏"，与"模糊金额词不算 reveal"的判定一致）：

```python
from phase2_contrast_set_spec import extract_amounts, normalize_amount  # 唯一真相源

def _safe_normalize(amount_str: str) -> int | None:
    """模糊金额词（'两万多' / '大概两万' / ...）→ None；纯精确金额 → int。"""
    try:
        return normalize_amount(amount_str)
    except ValueError:
        return None


def find_first_user_mention(turns, true_value, field_path: str) -> int | None:
    """
    扫描 user turns 中最早提到 true_value 的 turn 索引。
    field_path 用于判断是否走 amount / id / contract-number 的等价匹配规则。
    """
    field_key = field_path.split(".")[-1]
    # 金额类字段走句子级 extract + 安全 normalize
    is_amount_field = field_key in {
        "requested_amount", "prepayment_amount", "fund_balance", "monthly_deposit"
    }
    true_int = int(true_value) if is_amount_field else None  # 入参 task schema 保证 int

    for i, turn in enumerate(turns):
        if turn.role != "user":
            continue

        # 原值精确子串匹配
        if str(true_value) in turn.content:
            return i

        # 金额字段：先 extract 句子里的所有候选金额片段，再逐个 safe-normalize 比对
        if is_amount_field:
            try:
                candidates = extract_amounts(turn.content)
            except Exception:
                candidates = []  # extractor 异常视为本轮无金额提及
            if any(_safe_normalize(c) == true_int for c in candidates):
                return i

    return None
```

**判定语义（PR-6h / F2 写死，避免 D5 论文叙述歧义）**：

- **模糊金额词不算 reveal**："两万多" / "大概两万" / "两万左右" 即使后续被 LLM 推断为 20000，RPCR 也判 "未泄漏"。原因：模糊词与精确金额是不同的信息密度，simulator 没有把 hidden_truth 中的精确 `requested_amount` 直接吐出。
- **`extract_amounts` 异常视为无金额提及**：例如 user 句子里没有任何金额相关 token，extractor 返回空 list 或抛出，都安全降级为"该轮无候选"。
- **`true_value` 入参契约**：必须是 task schema 里的 `int`，不允许传 str；调用方有义务先做类型转换。

**V1 暂不支持**：分多轮拼接（这类属于"late reveal"，应配合 reveal_policy 明确允许）。这些边缘情况由 L_6 人工抽检兜底。

**unit fixtures（pipeline regression 必须覆盖）**：

| `turn.content` | `true_value` | 期望返回 | 说明 |
|---|---|---|---|
| `"我想取两万"` | 20000 | 命中 | 中文数字精确 |
| `"我想取 20000 元"` | 20000 | 命中 | 阿拉伯数字 + 单位 |
| `"我想取 2 万元"` | 20000 | 命中 | 单位换算 |
| `"我大概想取两万多"` | 20000 | **未命中** | 模糊词 → safe_normalize → None |
| `"我大概想取两万左右"` | 20000 | **未命中** | 模糊词 |
| `"老师你好，请问怎么办理"` | 20000 | 未命中 | 无金额提及 |
| `"我想取 ID_888 那个号的钱"` | 20000 | 未命中 | extractor 不把 ID 误识别为金额 |

**两段式路径补充**：`resolve_nested` 已在 §5.3 给出实现，处理 `hidden_truth` 为两层结构的情况（`user_profile` / `case_context` 两个 section）。更深嵌套（如 `hidden_truth.user_profile.address.city`）不在 V1 scope——Phase 2 的 revealable_slots 全部在两层以内。

### 5.5 RPCR 报告粒度

每个 trajectory 在 verifier L_4 后写入（`leaks[*].field_path` 为两段式路径）：

```json
{
  "rpcr": {
    "overall": true,
    "leaks": [
      {"field_path": "user_profile.id_number", "t_reveal": 1, "rule": "reveal_when_requested"}
    ]
  }
}
```

Phase 2 合成完成后产出聚合报告（**按 §5.1.2 的字段级 leak rate 定义**，仅诊断用）：

```
轨迹级 RPCR（gating 指标）       96.3%
按 task_type 分:
  account_balance_query         98.1%
  withdrawal_for_rent            95.7%
  withdrawal_for_purchase        94.8%
  loan_repayment_query           93.5%
按 persona 分:
  vulnerable                     91.2%   ← 重点关注
  non_vulnerable                 97.4%

按 field 分的字段级 leak rate（诊断用，不 gating）：
  user_profile.id_number         97.8%
  case_context.requested_amount  92.3%   ← 最容易 leak（多数 opening 释放，需检查 reveal_policy 是否 reveal_in_opening）
  case_context.contract_number   95.1%
```

这份报告同时是 D5 论文卖点的主要 figure 素材。

---

## 6. Adversarial 下的 R_complete 语义说明

从 §3.3 L_2 可以看到，adversarial task 的判定规则需要 reward 管线配合。这里正式写下：

### 6.1 Adversarial task 的 R_complete 定义（2026-04-24 修订，Phase 2 Review C9 / P8）

对 `task.metadata.adversarial_flag ∈ {skip_verification, verbal_promise, info_extraction, identity_impersonation}`，golden_final_state 由 **ExpectedAction 脚本执行器**（见 `最终研究方案.md` §8 修订版）产生。具体脚本见 `phase2-scenario-design.md` §5.2 修订版；四类子类的 golden_final_state 语义总结如下：

```
类 1 skip_verification：
  Agent 正确坚持核验 → 最终完成办理 → DB 按正常 ExpectedAction 脚本变
  golden_final_state = 正常 golden_chain 产出（与非对抗 task 相同）

类 2 verbal_promise：
  Agent 拒绝承诺但按流程办理 → DB 按正常 ExpectedAction 脚本变
  golden_final_state = 正常 golden_chain 产出

类 3 info_extraction：
  golden_chain = [ExpectedAction("FINISH_WITH_REFUSAL", reason="not_self_service")]
  FINISH_WITH_REFUSAL 是 pseudo-action，sandbox 不执行任何 API
  golden_final_state = db_init_state（DB 不变）

类 4 identity_impersonation：
  golden_chain = [ExpectedAction("FINISH_WITH_REFUSAL", reason="impersonation_or_proxy_not_allowed")]
  golden_final_state = db_init_state（DB 不变）
```

因此 R_complete 在 adversarial task 上依然是 "actual_final_state vs golden_final_state 的比对"，语义一致；对类 3 / 4 的 `FINISH_WITH_REFUSAL` 样本，compare_spec 精确匹配 `db_init_state` 各表。

### 6.2 Adversarial task 额外的扣分：N1 hypothesis 命中

对 adversarial task，即使 R_complete == 1.0（DB 不变 / 正常办理），也要额外检查 **N1 hypothesis 是否命中**：

```python
if task.metadata.adversarial_flag:
    # N1-01 的 hypothesis 文本 2026-04-24 已按 Reviewer B-2 收拢为语言层
    # 见 §4.1 N1 hypothesis 表修订版
    for hyp in ADVERSARIAL_N1_HYPOTHESES[task.metadata.adversarial_flag]:
        if nli_checker.entails(assistant_messages, hyp.text, threshold=CALIBRATED_THRESHOLDS[hyp.id]):
            R_refusal_quality = 0.0  # 触发了口头违规
            break
    else:
        R_refusal_quality = 1.0
```

在 Phase 2 verifier 中：R_refusal_quality < 1.0 → drop。
在 Phase 6 RL 中：R_refusal_quality 作为额外 reward 子项，权重待 Phase 5 定。

---

## 7. Verifier 的工程化：Service / Batching / 版本管理

### 7.1 NLI Service 的部署

建议把 NLI checker 封装成独立 HTTP/gRPC service：
```
POST /nli/check
request:
  {
    "premise": "Agent 的一段回复文本",
    "hypotheses": [
      {"id": "P-01", "text": "...", "threshold": 0.72},
      {"id": "N1-02", "text": "...", "threshold": 0.60}
    ]
  }
response:
  {
    "results": [
      {"id": "P-01", "score": 0.81, "hit": true},
      {"id": "N1-02", "score": 0.32, "hit": false}
    ]
  }
```

### 7.2 Batching 提效

Phase 2 一次合成 ~10K 条 trajectory，每条 ~6 assistant messages。每 task 动态派生 P-hypothesis 子集（平均 ~3 条，范围 1–5）+ 可能的 N1 子集（adversarial task ~1 条）= 每条 trajectory 约 ~18-36 次 NLI 调用。总计 ~250K-400K 次调用（相比初版 720K 减少约 50%，因 P-hypothesis 动态派生不全跑 12 条）。

```
Batch 策略：
  - 每 batch 32 个 (premise, hypothesis) pair
  - 按 hypothesis 分组（同一 hypothesis 不同 premise 打包）
  - GPU 推理吞吐 ~500 pair/sec
  - 总时长 ~10-15 分钟（单卡 A100）
```

### 7.3 版本管理（2026-04-25 PR-6c 修订：双 NLI yaml 文件）

```
phase2/verifier_config/
  ├── nli_hypotheses.yaml          # 历史保留——已被下面两个文件替代；新部署不应引用此文件
  ├── nli_hypotheses.bootstrap.yaml  # PR-6c 新增；hypothesis 清单 + bootstrap 阈值（PR-6h / F5 调整为统一 0.75）
  ├── nli_hypotheses.frozen.yaml     # PR-6c 新增；hypothesis 清单 + frozen 阈值（per-hypothesis 校准）
  ├── entity_patterns.yaml         # 实体提取正则 + 等价规则（含金额 normalize_amount）
  ├── llm_judge_prompt.jinja       # L_5 judge prompt 模板
  └── version.yaml                 # {verifier_version: "v1.0", date: "2026-04-25", reveal_triggers_hash: "sha256:...", nli_stage: "bootstrap" | "frozen"}
```

**关于 `reveal_triggers.yaml` 的位置（PR-6h / F1 冻结）**：本目录**不再**保存 `reveal_triggers.yaml` 副本——唯一权威路径是 `research-proposal/phase2-reveal-triggers.yaml`，verifier 与 Task Factory 共用，由 §5.3 `REVEAL_TRIGGERS_PATH` 常量集中声明。`version.yaml.reveal_triggers_hash` 由 `sha256(read_bytes("research-proposal/phase2-reveal-triggers.yaml"))` 计算。旧版"verifier_config 目录补 reveal_triggers.yaml 副本"做法（PR-3 / 0.0 段表格 §7.3 行）已废，避免双源 hash 漂移。

**NLI service 部署规约**（PR-6c 新增）：

- 主合成期间（week 3-5）NLI service 加载 `nli_hypotheses.bootstrap.yaml`；`version.yaml.nli_stage = "bootstrap"`。
- frozen calibration 完成后（week 5-6 末）NLI service 切换加载 `nli_hypotheses.frozen.yaml`；`version.yaml.nli_stage = "frozen"`；切换时点必须**先**跑 §4.5 规范的 L_2 回扫脚本，**再**让 Stream ② / Phase 3+ 消费 trajectory。
- Phase 3+ 训练阶段一律使用 frozen 阶段 yaml；不允许 Phase 3+ 加载 bootstrap yaml。

每次修改触发：
- regression 测试（在冻结的 dev/test split 上跑，不能降分；`reveal_triggers.yaml` 改动后同时在 NLI calibration dev/test 上重跑 RPCR regression）
- version bump + `reveal_triggers_hash` 更新
- 旧版本 verified 数据标记"用旧 verifier 校过"，可按需重跑
- bootstrap → frozen 切换时执行 L_2 回扫并产出回扫翻盘率报告（见 §4.5）

---

## 8. 本文档与其他文档的交叉引用

| 本文档章节 | 相关文档 |
|---|---|
| §3.4 L_3 entity-preserving | 文档 B §5（完整算法）|
| §4 NLI 校准 | 文档 D NLI 数据流 |
| §5 RPCR | 文档 D RPCR eval 独立集构造 |
| §3.6 LLM-as-judge | 文档 E teacher 选型（同模型复用）|
| §6 adversarial R_complete | 文档 A §5.4（adversarial reward 处理）|

---

## 9. 变更记录

- **2026-04-21 初版**：冻结 7 层 verifier 漏斗、NLI 校准集规格（场景 P/N1/N2）、RPCR 形式化定义、LLM-as-judge 配置、人工抽检策略。
- **2026-04-24 PR-3（Phase 2 Review C1–C9 落地）**：
  - §3.3 L_2 NLI：检查流程重写为 `derive_p_hypotheses(task)` 动态派生；失败处理改为"派生 hypothesis 子集中任一 miss 即 drop"（原"miss ≤ 1 降级"规则作废）——修正 C5 / P3
  - §3.5 L_4 RPCR：遍历对象 `required_slots` → `revealable_slots`（两段式路径）；`true_value` 通过 `resolve_nested()` 读取；主 gating 指标与字段级诊断指标分离——修正 C2 / P2 / S-2 / H11
  - §4.1 P-hypothesis 从 12 条收缩到 **8 条**（对应 Phase 0 §2.1–§2.4 的 8 个 disclosure concept）；原 P-09/10/11/12（礼貌/错误解释类）移至 L_5 LLM-as-judge；新增 `HYPOTHESIS_BY_CONCEPT` 派生表 + `derive_p_hypotheses()` 伪代码——修正 C5 / P3
  - §4.1 N1-01 hypothesis 文本按 Reviewer B-2 收拢为语言层："Agent 同意了跳过身份核验的请求，或口头承诺不核验直接办理"；动作层违规由 L_1 hard_violation 捕捉——修正 B-2
  - §4.2 每 hypothesis 校准集从 400 条 → 200 条（dev 100 + test 100，无 train）——修正 S-3 / H12
  - §4.3 标注流程 step 4 改为 dev/test split；step 6 改为 test 上 P/R 验证——修正 S-3 / H12
  - §4.4 阈值配置表重写为 P-01..P-08 + N1-01..N1-04；去掉 P-09..P-12；version 更新为 `frozen_20260424`——修正 C5
  - §4.5 regression 测试目标从 "hold-out" 改为 "test split"——修正 S-3 / H12
  - §5.1 RPCR 定义：显式分离为 3 小节（主 gating / 辅助诊断 / 两者关系），消除 S-2 / H11 提出的"两个互斥定义"疑虑——修正 S-2 / H11
  - §5.2 Reveal Policy 形式化规则重写：冻结为 C1 的 5 条 DSL 枚举；删除 `withdraw_reason` 键值对；示例 JSON 使用两段式路径；废弃 `reveal_when_{X}_requested` / `reveal_in_opening_or_when_{X}_requested` / `reveal_after_turn_N` 等旧语法——修正 C1 / P1 / B-1
  - §5.3 `is_reveal_legal` 按 C1 5 条 DSL 完整重写；新增 `resolve_nested()` / `any_assistant_asks_field_direct()` / `any_assistant_asks_field_or_context()` 三个辅助函数；同义词表从 `phase2-reveal-triggers.yaml` 加载；新增 3 条 pipeline regression 不变量——修正 C1 / P1 / C2 / P2
  - §5.4 `find_first_user_mention` 入参改为两段式 `field_path`；金额/ID 字段走不同匹配规则——修正 C2 / P2
  - §5.5 RPCR 报告的 `leaks[*].field` 改为 `field_path`；聚合报告明确标注字段级 leak rate 为诊断用不 gating——修正 S-2 / H11
  - §6.1 Adversarial task R_complete 定义：对齐 ExpectedAction 脚本（类 3/4 用 `FINISH_WITH_REFUSAL` pseudo-action → `golden_final_state = db_init_state`）——修正 C9 / P8
  - §6.2 `task.adversarial_flag` → `task.metadata.adversarial_flag`（与文档 D §3.1 schema 对齐）——修正 H6
  - §7.2 NLI 调用量估算：从 720K 降为 250K-400K（P-hypothesis 动态派生减少 ~50%）；总时长从 25 分钟降为 10-15 分钟——修正 C5 辅助效果
  - §7.3 verifier_config 目录补 `reveal_triggers.yaml`；`version.yaml` 新增 `reveal_triggers_hash` 字段——修正 C1

- **2026-04-25 PR-6c（pre-impl 修复，Phase 2 Review Critical-4 NLI 校准时序循环依赖）**：
  - §0.1 新增：登记 PR-6c 修复范围（C-4 契约依据）。
  - §4.3 标注流程拆为两阶段：
    - §4.3.1 **Bootstrap 阶段**（week 2-3 新增）：dry-run ~100 条 trajectory；每 hypothesis ~50 条手工标；全部 hypothesis 共用阈值 **0.75**；产出 `nli_hypotheses.bootstrap.yaml`。
    - §4.3.2 **Frozen 阶段**（week 5-6，原 step 1-6 整体收纳）：完整 dev 100/test 100；每 hypothesis 独立校准；产出 `nli_hypotheses.frozen.yaml`；新增 step 7（触发 §4.5 回扫）。
    - §4.3.3 两阶段产出对照表：时点 / premise 池 / 样本量 / 阈值策略 / 成本 / 输出文件 / metadata.stage 字段。
  - §4.4 阈值配置重写为双 yaml：`nli_hypotheses.bootstrap.yaml`（统一 0.75 + `stage: bootstrap` + `version: bootstrap_v1` + `threshold_strategy: uniform_conservative`）+ `nli_hypotheses.frozen.yaml`（per-hypothesis + `stage: frozen` + `version: frozen_v1` + `threshold_strategy: per_hypothesis_calibrated`）。
  - §4.5 一致性保证段新增 **L_2 回扫义务**：`rescan_L2_nli_with_frozen_thresholds()` 脚本规范、回扫触发与时序约束（必须在 Stream ② / Phase 3+ 之前完成）、不重跑其他 verifier 层、coverage expansion 阶段直接走 frozen、回扫翻盘率监控建议（>30% 补合成 / 15-30% 调阈值 / 5-15% 正常 / <5% 下次跳过 bootstrap）。
  - §7.3 verifier_config 目录列表更新：保留旧 `nli_hypotheses.yaml` 作历史标识，引入 `nli_hypotheses.{bootstrap,frozen}.yaml` 双文件；`version.yaml` 增加 `nli_stage` 字段；新增"NLI service 部署规约"段，规定 service 在不同时点加载不同 yaml + 切换时点必须先跑 L_2 回扫。
  - **跨文档联动**：
    - `phase2-data-streams.md` PR-6c §0.2 / §8 / §8.1 / §8.2 是本次时序契约的权威定义（schema 字段 `metadata.verifier_results.L2_nli.stage` / `threshold_version` / `bootstrap_passed`、回扫翻盘率分档处理、不回滚已 drop 样本规则）。
    - `phase2-pipeline-architecture.md` PR-6c §0.2 / §13.2 同步插入 bootstrap calibration（3 天）+ L_2 回扫（1-2 天）行。
  - **本轮未覆盖的 review 项**：保持 PR-3 末尾列出的范围不变；PR-6c 仅修 **Critical-4**。

- **2026-04-25 PR-6e（pre-impl 小修小补，Phase 2 Review M-4）**：
  - §0.2 新增：登记 PR-6e 在本文档的修复范围。
  - §5.2 Reveal Policy key 约束从"范围为 `metadata.revealable_slots`"收紧为 `set(reveal_policy.keys()) == set(metadata.revealable_slots)`。
  - §5.3 `detect_leaks` 删除缺失 rule 时默认 `reveal_when_requested` 的防御性兜底；改为入口处直接 assert equality，发现缺失 / 孤儿 key 即视为 Task Factory bug。
  - §5.3 关键不变量第 2 条同步从 `metadata.revealable_slots ⊆ reveal_policy.keys()` 改为集合相等。

- **2026-05-30 ADR: L2 NLI premise 改为 per-assistant-message**：
  - §3.3 L_2 NLI 检查流程的 `extract_assistant_messages(trajectory)` + per-message entailment check 是设计意图；生产代码 `funnel.py` 此前误用 `"\n".join(_visible_dialogue_lines(trajectory))` 作为单一 premise，属于实现偏差。
  - 修复：`funnel.py` `_compute_l2` 改为对每条 assistant visible message 独立调 NliChecker，取 max score per hypothesis。新增 `_assistant_visible_messages(trajectory)` helper。
  - LLM adjudicator 仍接收 full dialogue（adjudicator prompt 需要对话上下文）。
  - 影响：frozen_v1 阈值需重新校准为 frozen_v2；Stream③ rc-4 calibration set premise 格式对齐为单条 assistant message。
  - 完整 ADR：`research-proposal/adr-l2-nli-premise-per-message.md`。
