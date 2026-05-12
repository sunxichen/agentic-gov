# Phase 2 细化文档 E：合成 Pipeline 工程架构

> 状态：**实施指导规格**（2026-04-24 PR-1 契约层冻结 + PR-5 本文档正文已落地）
> 日期：2026-04-21 初版；2026-04-24 PR-1 stub + PR-5 正文更新
> 上级：`phase2-data-synthesis-framework.md`
> 涵盖：三阶段漏斗调度 / teacher model 选型 / golden_chain 扩展 / 失败重试 / 版本管理 / 四流并行生产
> 读者：Pipeline 工程师、数据合成主负责人

---

## 0.0 PR-1 / PR-5 落地状态（2026-04-24）

本文档经三方 Phase 2 Review 后，已于 **PR-5** 完成正文落地。详细条目对照表见 §16 变更记录。以下保留为审阅时的 contract 速查表：

| 变更章节 | 契约依据 | 状态 |
|---|---|---|
| §4.1 采样规划表按 4600 + 过采 20% 更新；contrast_pair_allocation 明确不重复计数 | C6 / P4 | **已落地（PR-5）** |
| §4.2 采样器 build_task 调用：contrast pair 走 build_task_from_seed；移除独立 build_adversarial_task 分支 | C3 / P6 | **已落地（PR-5）** |
| §5.2 Agent prompt 加 policy_params 块；新增 recoverable error 响应约束 | C1 / C4 | **已落地（PR-5）** |
| §5.3 User prompt reveal_policy 块按 C1 5 条 DSL；加载 phase2-reveal-triggers.yaml 顶层字段触发词；hidden_truth 过滤 latent 段；新增 §5.3b opening_rendering 字段级示例说明 | C1 | **已落地（PR-5）** |
| §6.2 golden_chain_v2 重写为 ExpectedAction 脚本；BD-N1 over 两步 recover 示例；废除一刀切 ok 断言 | C9 / P8 | **已落地（PR-5）** |
| §6.3 adversarial golden chain 改用 ExpectedAction；类 3/4 用 FINISH_WITH_REFUSAL | C9 / P8 | **已落地（PR-5）** |
| §6.4 pseudo-action 处理规则扩展：ESCALATE vs FINISH_WITH_REFUSAL 语义区分 + 3 项 runtime 不变量 | C9 | **已落地（PR-5）** |
| §8.1 check_coverage 密度统计改用 metadata.concept_primary；新增 decision_concept_ids 诊断视角 | C6 / P10 | **已落地（PR-5）** |

**本节引用的 Contract 清单**：C1 reveal DSL / C3 minimal pair / C4 policy_params / C6 concept density 口径 / C9 ExpectedAction 执行器。完整契约正文见 `最终研究方案.md` §4.1–§4.3 + §8 + §11 / `phase0-scope-housing-fund.md` §6.5D + §6.6 / `phase2-reveal-triggers.yaml` / `phase2-task-instance-generation.md` §9 / §12 / `phase2-contrast-set-spec.md` §2-§6。

---

## 0.1 PR-6a 落地状态（2026-04-24，pre-impl 修复）

PR-5 落地后发现两个阻塞开发的工程漏洞（详见本轮审阅报告 Critical 清单），本节登记 **PR-6a** 的修复范围。PR-6a 是进入 Phase 2 工程实现前的最后一轮契约层修补。

| 变更章节 | 契约依据 | 状态 |
|---|---|---|
| §4.1 sampling_plan 结构重写：引入 `concept_target` / `contrast_pair_by_boundary` / `adversarial_by_flag` 三元输入 + `concept_source_map` 预扣表；废除"concept_allocation + contrast_pair_allocation 并列"的双重计数 | **C-1** | **已落地（PR-6a）** |
| §4.2 `generate_all_seeds` 重写：采样顺序 contrast pair → adversarial → 纯 concept-driven 主干；每 concept 的主干配额 = target − pair 贡献 − adversarial 贡献；三路合计严格 ≤ 5520（1.2 过采后） | **C-1** | **已落地（PR-6a）** |
| §4.3 coverage pre-check 数字从"6000 个 seed"修为"5520 个 seed"（= 4600 × 1.2 过采） | **C-1** | **已落地（PR-6a）** |

**C-1 / C-2 的联动依赖**：本文档只覆盖 C-1 的采样预算部分。C-2（pair 两侧 deterministic_sample task_id 冲突）在 `phase2-task-instance-generation.md` §2.1 / §5 / §12 完成修复，本文档 §4.2 `_generate_contrast_pairs` 依赖 PR-6a 落定的新 `assert_minimal_pair_invariant`（含 db_init_state 非 boundary 字段校验）。

**本节引用的 Contract 清单**：C-1 采样预算单一真相源（pair + adversarial 嵌入 4600 主干，不独立占预算）；C-2 见 `phase2-task-instance-generation.md` 对应 PR-6a 条目。

---

## 0.2 PR-6c 落地状态（2026-04-25，pre-impl 修复）

**背景（C-4 NLI 校准时序循环依赖）**：PR-5 落定的 §13.2 时间表把 "Verifier + NLI 校准" 整体放在 1.5 周（含人工审核长尾）的一个时段里，但实操上 NLI 阈值要等 Stream ③ 完整标注（dev 100 / test 100）才能定，而主合成 week 3-5 的 L_2 verifier 在阈值未校准的状态下就要做过滤决策。这是循环依赖：要校准 → 要先有合成 → 合成又要 L_2 过滤。结果是要么过严要么过松。详见 `phase2-data-streams.md` §0.2 PR-6c 完整背景。

**本文档修复范围**：把 §13.2 时间表细化为"bootstrap calibration（3 天）→ 主合成期间 L_2 用 bootstrap 阈值（3-7 天）→ frozen calibration（1 周）→ L_2 回扫（1-2 天）"四步。

| 变更章节 | 契约依据 | 状态 |
|---|---|---|
| §13.2 时间表插入 NLI Bootstrap Calibration（3 天）+ L_2 回扫（1-2 天）行；将旧 "Verifier + NLI 校准 1.5 周" 拆为"主合成期 L_2(bootstrap)" + "frozen calibration" + "L_2 回扫" 三段；同步修正"主合成 6000 条" → "5520 条"（与 PR-6a 对齐）| **C-4** | **已落地（PR-6c）** |
| §16 变更记录新增 PR-6c 条目 | **C-4** | **已落地（PR-6c）** |

**跨文档联动**：
- `phase2-data-streams.md` §0.2 / §8 / §8.1 / §8.2 / §11 是本次时序契约的权威定义（schema 字段、回扫义务条款、bootstrap → frozen 退化检测建议都在 §8.2）。
- `phase2-verifier-pipeline.md` §4.3 / §4.4 / §4.5 同步重写：bootstrap 与 frozen 两阶段标注流程、`nli_hypotheses.{bootstrap,frozen}.yaml` 双文件、L_2 回扫义务。

**本节引用的 Contract 清单**：C-4 NLI 阈值校准时序契约（先 bootstrap 后 frozen，frozen 后必须回扫）。完整契约见 `phase2-data-streams.md` §8.2。

---

## 0.3 PR-6e 落地状态（2026-04-25，pre-impl 小修小补）

| 变更章节 | 契约依据 | 状态 |
|---|---|---|
| §5.2 Agent prompt 模板中 adversarial 判断路径从 `task.adversarial_flag` 改为 `task.metadata.adversarial_flag`，与 Phase 2 schema 对齐 | **M-1** | **已落地（PR-6e）** |

**本节引用的 Contract 清单**：M-1 adversarial_flag 只存在于 `task.metadata`，不得再使用旧顶层字段。

---

## 0.4 PR-6f 落地状态（2026-04-25，pre-impl 修复 / Reviewer A+B 联合审查）

**背景**：PR-6a 落地时 §4.1 `concept_source_map` 还残留 `_unassigned: 66` 桶 + 「近似分摊 / 接受小幅过配 / 待 PR-6d 精确化」措辞，但 `phase2-contrast-set-spec.md` §6.2 已在 PR-6d 给出 12-DC 精确表（合计 264）。Reviewer A③ 与 Reviewer B① 同时指出：按当前 pipeline 文档实现，`pure_main_target` 会漏扣 66 条 pair 的扣减，主合成会基于错的"4666"主干上限超采。同时多处「6000」也在 PR-6a 修订时漏改。

| 变更章节 | 修订编号 | 修订要点 | 状态 |
|---|---|---|---|
| §4.1 `concept_source_map.from_pair`：完全替换为 `phase2-contrast-set-spec.md` §6.2 的 12-DC 精确表（DC-02:42, DC-03:48, DC-04:12, DC-05:30, DC-13:12, DC-16:24, DC-17:54, DC-18:12, DC-19:6, DC-20:6, DC-21:6, DC-22:12）；删除 `_unassigned: 66` 桶 | **M3** | **已落地（PR-6f）** |
| §4.1 `concept_source_map.from_adversarial`：从均分占位改为按 flag → applicable concepts 精确分摊到 4 个 DC（DC-01:15, DC-02:50, DC-03:45, DC-05:40，sum=150）| **M3** | **已落地（PR-6f）** |
| §4.2 `_validate_allocation_invariants` 新增 "禁止任何残桶" 校验（任何非 DC- 前缀 key 即报错）；`_compute_pure_main_target` 删除 `_unassigned` 跳过分支与「接受小幅过配」注释 | **M3** | **已落地（PR-6f）** |
| §4.2 `_sample_concept_for_adversarial` 改为按 from_adversarial 残额加权采样，不再均分占位 | **M3** | **已落地（PR-6f）** |
| §架构图、§5.4 并发控制、§14 关键决策小结：剩余 "6000" / "~6000" 字面值统一改为 "5520"（M14 全文清扫的本文档落地点）| **M14** | **已落地（PR-6f）** |

**跨文档联动**：
- `phase2-contrast-set-spec.md` §6.2 是 from_pair 的唯一权威源；本文档与之行级一致，任一改动必须同步两处。
- `phase2-task-instance-generation.md` PR-6f / §0.4 修复 PairSeed.policy_params + invariant 第四组（M1 / M2 / M5 / M11）。
- 本 PR 完成后，`_unassigned` / 「近似分摊」/ 「接受小幅过配」/ 「待 PR-6d 精确化」措辞在 Phase 2 全部文档中被根除。

**本节引用的 Contract 清单**：M3 采样预算精确分摊单一真相源（pair 部分以 contrast-set §6.2 为准；adversarial 部分以本文档 §4.1 + scenario-design §5 为准）；M14 散落旧数字清扫。

---

## 0.5 PR-6g 落地状态（2026-05-04，U13 live smoke 复盘 / Reviewer 第二轮）

**背景**：U13 实现完成后跑 8 条 DeepSeek live smoke，随后 Reviewer 第二轮（Blocker B1–B4 + Warning W1–W5）指出当前 prompt + parser + sampler 还有四个会污染 trajectory 或偏离设计的阻塞项，需先修才能进入 Step 6 50–100 dry-run。本节登记 PR-6g 在本文档的修复范围。

| 变更章节 | 修订要点 | 契约依据 | 状态 |
|---|---|---|---|
| §5.1 单条合成流程伪码：terminal 判定从 `{Finish, Escalate}` 扩展为 `{Finish, Escalate, FinishWithRefusal}`（H-2 三值 enum 真正落到 U13） | **B3 / H-2** | **已落地（PR-6g）** |
| §5.2 Agent prompt action 体 schema 重写：`args="..."` 属性废止；Call_API 必须把 args 放在 body `<args>JSON</args>` 块；可选 `<message>...</message>` 块承载用户可见状态告知；输出格式 enum 加 `FinishWithRefusal`；mandatory_disclosures 表述适用三类终局 | **B1 / B3 / W3** | **已落地（PR-6g）** |
| §5.5 失败处理：空 response（HTTP 200 + body 空）从"L_0 drop / parse retry"改归类为"API transient retry"，避免消耗 sandbox-rebuilding 的 parse_max_retries 预算 | **B2** | **已落地（PR-6g）** |
| §4.2 `generate_all_seeds` 新增三处契约：(a) coverage pre-check 作为 gate（不通过即 raise SeedCoverageError）；(b) 三路过采分配改用 largest-remainder（消除 floor 舍入导致的实测 5481 → 目标 5520 漂移）；(c) adversarial 改用预切 (flag, concept) 配额表，exhaustion 改为 fail-fast | **B4 / W1 / W2** | **已落地（PR-6g）** |
| §4.2 实现侧 hard gate：`assert` 全部改为显式 `raise AssertionError`（保证 `python -O` 下门禁仍生效） | **W5** | **已落地（PR-6g）** |

**B1 schema 变更细节**（`<action>` 体 JSON 双重转义脆性根除）：

旧 schema 在 attribute 里塞 JSON，要求 LLM 同时满足 XML attribute escaping 与 JSON escaping，live smoke 已观察到 (a) 单引号包裹 `args='{"id":1}'` 与 (b) 内嵌引号未转义两种翻车。同时旧 parser 用 `re.finditer` 逐 attr 抓取，未消费的 attr 片段被默默丢弃，结果是 `tool_name='verify_identity'` 但 `tool_args={}`，被当成合法 Call_API 送进 sandbox，触发 `MISSING_REQUIRED_ARG`，污染轨迹。

新 schema 为：

```
<think>
... reasoning ...
</think>
<action type="Ask_User|Call_API|Finish|Escalate|FinishWithRefusal" [tool="..."]>
... body ...
</action>
```

体内规则：
- `Ask_User` / `Finish` / `Escalate` / `FinishWithRefusal`：body 是发给用户的自然语言，不允许出现 `<args>` 或 `<message>` 子标签；
- `Call_API`：tool 属性必填；body 必须含**唯一**的 `<args>JSON</args>` 块（JSON object，作为 tool 调用参数），可选**唯一**的 `<message>...</message>` 块（用户可见状态告知，例如"正在为您验证身份，请稍候"）；除两个块和空白外，body 不允许其它内容；`args=` 作为 attribute **被拒绝**（parser 显式 raise）。

新 parser 同时加严 attribute 解析：把 attribute 字符串按 `key="val"` 严格逐字消费，任何非空白未消费片段直接 `ParseError`，根除"args 写错被静默 swallow→tool_args={}"的故障模式。

**B3 FinishWithRefusal**：H-2 已冻结 `expected_terminal_action ∈ {Finish, Escalate, FinishWithRefusal}`；旧 U13 prompt 与 orchestrator 终止判定只允许 `{Finish, Escalate}`，导致 BD-C8 cooldown / adversarial 类 3/4 这类"规则明确拒办、不需升级人工"的终局被压扁成 Finish + 自由文本，下游 L1 compare_spec / L2 mandatory disclosure / R_terminal reward 无法正确区分。本次随 B1 一起补齐到 parser enum / `AssistantAction.action_type` Literal / prompt 输出格式 enum / orchestrator terminal set / `ADVERSARIAL_FLAG` 拒办分支说明。

**B4 coverage gate**：`generate_all_seeds()` 末尾必须跑 `coverage_pre_check`，并把 under-coverage（concept actual < target − tolerance）从 warning 升级为 error；不通过即 `raise SeedCoverageError`，防止 sampler 静默返回欠覆盖池。persona-skew 仍保持 warning（因为 canonical persona pool 的 `clear` 语种与 `compliant` 配合在 9 维上是设计内的 70%+ 主导分布，硬 gate 恒不通过），仅在 max_share > 0.90 这一灾难性阈值升级为 error。

**W1 largest-remainder**：旧版每条路径用 `int(count * factor)` floor，offline 实测 5481（差 39）。改用 largest-remainder 后理论 5519，实测 5511（与 5520 的 9 条偏差来自 contrast pair generator 实际可供应组数 < 请求组数，属于 §6 contrast pair 路径的独立约束）。

**W2 adversarial fail-fast**：`ADVERSARIAL_FLAG_TO_CONCEPTS` 4 个 flag 之间存在 applicable concepts 重叠（identity/skip/verbal 都映到 {DC-02, DC-03, DC-05}，info_extraction 多映 DC-01）。旧版按全局残额加权可能在跑到最后一个 flag 时把它独占的 concept 提前耗尽。改为构造期就预切 (flag, concept) 配额表（每个 flag 的 over-sampled budget 按 `from_adversarial` 比例 largest-remainder 分摊到自己的 applicable concepts），cross-flag 配额竞争消失；exhaustion 改 raise，杜绝静默退化为均分采样导致的 concept 分布偏斜。

**W3 mandatory_disclosures 措辞**：旧 prompt 只写"Finish 时必须告知"。改为"终局 action（Finish / Escalate / FinishWithRefusal）必须告知 mandatory_disclosures（按 `expected_terminal_action` 选取）"，避免 Escalate / FinishWithRefusal 路径在 L2 误 drop 或缺关键字段。

**W4 live smoke mix 不兼容组合**：`run_phase2_u13_live_smoke.py` 默认 mix 中 `withdrawal_for_purchase + DC-04`、`loan_repayment_query + DC-22` 两组与 `CONCEPT_TO_TASK_TYPE` 不一致（DC-04 对 loan_repayment_query，DC-22 对 withdrawal_for_purchase）。换成兼容组合（DC-29 / DC-03 / DC-22 / DC-18）。

**W5 assert → raise**：sampler 启动时 `_validate_allocation_invariants` 与 `_compute_pure_main_target` 用 bare `assert`，`python -O` 下门禁会消失。改为显式 `raise AssertionError(...)`。

**本节引用的 Contract 清单**：H-2 expected_terminal_action 三值 enum；B1 action body schema（本文档 §5.2 + parser 实现 `synthesis/parser.py`）；B2 transient retry vs parse retry 边界（本文档 §5.5）；B4 coverage pre-check 必须 gate（本文档 §4.3）；W1 largest-remainder（本文档 §4.2）；W2 adversarial 预切配额（本文档 §4.2）。

---

## 1. 本文档定位

前 4 个细化文档（A/B/C/D）定义了 **"合成什么数据"** 和 **"数据怎么验证"**。本文档定义 **"怎么把这些数据真正造出来"**——合成管线的工程架构、调度机制、关键实现决策。

涵盖：
- 三阶段合成漏斗（stratified seeding → coverage-guided expansion → hard-case mining）的调度逻辑
- Teacher model 选型与 bias mitigation 策略
- Golden chain 的扩展（支持 contrast pair 分叉 / adversarial seed）
- 失败重试、断点续跑、并发控制
- 4 类数据流的并行生产调度

---

## 2. Pipeline 架构总览

```
┌────────────────────────────────────────────────────────────────┐
│                    Phase 2 Synthesis Pipeline                   │
├────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │ Stage 1: Stratified Seeding (stratified sampler)          │   │
│  │  - L1 concept cells × L2 persona/boundary 按配额采样       │   │
│  │  - 产出 5520 个候选 task schemas（= 4600 × 1.2 过采）       │   │
│  └─────────────────┬────────────────────────────────────────┘   │
│                    │                                             │
│  ┌─────────────────▼────────────────────────────────────────┐   │
│  │ Stage 2: Trajectory Synthesis (teacher + sandbox)         │   │
│  │  - 对每个 task，teacher 扮演 agent + user 生成 trajectory  │   │
│  │  - sandbox 真实执行，teacher 读 tool observation           │   │
│  │  - 并发控制：N 路并行                                       │   │
│  └─────────────────┬────────────────────────────────────────┘   │
│                    │                                             │
│  ┌─────────────────▼────────────────────────────────────────┐   │
│  │ Stage 3: Verifier Funnel (文档 C 的 7 层)                 │   │
│  │  - L_0 到 L_5 自动层依次跑                                  │   │
│  │  - 失败样本进入 diagnose pool                               │   │
│  │  - 通过样本进入 candidate pool                              │   │
│  └─────────────────┬────────────────────────────────────────┘   │
│                    │                                             │
│  ┌─────────────────▼────────────────────────────────────────┐   │
│  │ Stage 4: Coverage-Guided Expansion                         │   │
│  │  - 检查 candidate pool 的 concept density / tag coverage   │   │
│  │  - 对 under-covered cell 定向补合成                         │   │
│  └─────────────────┬────────────────────────────────────────┘   │
│                    │                                             │
│  ┌─────────────────▼────────────────────────────────────────┐   │
│  │ Stage 5: Hard-Case Mining（Phase 2.5 起）                  │   │
│  │  - 用 SFT v1 模型跑 dev set                                │   │
│  │  - 失败样本特征 → 定向补数据                                │   │
│  └─────────────────┬────────────────────────────────────────┘   │
│                    │                                             │
│  ┌─────────────────▼────────────────────────────────────────┐   │
│  │ Stage 6: L_6 Human Audit + Stream Production              │   │
│  │  - 人工抽检 (§文档 C §3.7)                                 │   │
│  │  - 拆分 Stream ①②③④（文档 D §2）                          │   │
│  └──────────────────────────────────────────────────────────┘   │
│                                                                  │
└────────────────────────────────────────────────────────────────┘
```

---

## 3. Teacher Model 选型

### 3.1 角色与要求

Phase 2 需要 teacher model 扮演**三个角色**（可多模型组合也可单模型覆盖）：

| 角色 | 职责 | 核心要求 |
|---|---|---|
| **Agent Teacher** | 扮演 Agent 产出 `<think>` + `<action>` | 逻辑严谨、能遵循 policy_card / API spec / json 格式约束 |
| **User Teacher** | 扮演 User（按 persona + reveal_policy）| 语言自然、风格多样、能严守 reveal_policy |
| **Judge Teacher**（L_5）| LLM-as-judge 自然度评估 | 评分稳定、对中文对话敏感 |

### 3.2 选型方案

#### V1 推荐：双 Teacher（避免单模型偏见）

```
Agent Teacher：GPT-4 (or Claude 3.5 Sonnet)
User Teacher：Qwen-2.5-72B-Instruct (国产强模型)
Judge Teacher：另一个强模型（交替使用 Claude-3.5 或 Deepseek-V2）
```

**理由**：
- Agent 和 User 用**不同家族**的模型，降低"teacher bias 污染同源"的风险（论文可直接做 ablation 说明）
- Judge 用第三方模型确保评分独立性
- 三者都用强模型，保证基础质量

#### V1 备选：单 Teacher（成本敏感）

```
All three = Qwen-2.5-72B-Instruct 或 GPT-4
```

成本低但 teacher bias 集中，需要更强的 verifier 漏斗 + 更多人工审核兜底。论文里需额外解释 bias mitigation 策略。

### 3.3 Teacher Prompt 模板管理

Prompt 模板是 Phase 2 产出的**核心资产之一**，需要版本化管理：

```
phase2/prompt_templates/
  ├── agent_teacher/
  │   ├── v1.0/
  │   │   ├── base.jinja          # 通用 agent prompt
  │   │   ├── withdrawal.jinja    # task_type specific
  │   │   ├── adversarial.jinja   # L4 对抗场景专用
  │   │   └── contrast_pair.jinja # boundary pair 专用
  │   └── (future versions require explicit template-version bump)
  ├── user_teacher/
  │   ├── v1.0/
  │   │   ├── base.jinja
  │   │   ├── vulnerable.jinja    # 弱势群体 persona 专用
  │   │   ├── adversarial.jinja   # 对抗诱导专用
  │   │   └── supplement_A-D.jinja # supplement 四类
  │   └── ...
  └── judge_teacher/
      └── v1.0/
          └── naturalness_judge.jinja
```

### 3.4 Prompt A/B 测试方法

每次重大 prompt 改动前做 A/B 测试：
```
1. 用 v_old 和 v_new 各合成 100 条 task
2. 跑 verifier 漏斗，比较通过率
3. 采样 50 条做人工审阅，比较自然度评分
4. 通过率提升 ≥ 2% 且自然度不下降 → 采纳
```

### 3.5 自然度 Baseline（Human-written 对照集）

论文 credibility 需要：手写 ~50 条完美对话作为"人类写作基线"，和 teacher 生成的对话在 Judge Teacher 和人工审阅上做对照：

```
准备方式：
  1. 团队成员 + 可选 2-3 位外包写手，共同起草
  2. 覆盖 4 个 task_type 各 10-15 条
  3. 覆盖主要 persona 类型（non-vulnerable / vulnerable / adversarial）
  4. 不追求效率，追求质量标杆
  
用途：
  - 论文里报告 "teacher-generated vs human-written" 在 naturalness 上的 gap
  - 作为 L_5 judge prompt 的校准标尺（如果 teacher 分数明显低于 human，judge 可能太严）
```

---

## 4. Stage 1：Stratified Seeding

> **注**：Stage 1 的内部每条 task 实例的**具体生成步骤**（hidden_truth 采样 / db_init_state 派生 / ambiguity_profile / reveal_policy / opening_message fuzzification / golden_final_state 自动生成）见 **文档 F `phase2-task-instance-generation.md`**。本节只覆盖"如何规划采样总量与配额"，不重复 task 实例内部生成细节。

### 4.1 采样规划表（Sampling Plan，2026-04-24 PR-6a 重写，Phase 2 Review C-1）

合成前先生成**完整采样规划**（不直接采，先画清楚）。

**PR-6a 修订核心（C-1）**：废除旧版 "concept_allocation + contrast_pair_allocation + adversarial_allocation 三并列" 结构——旧结构让采样器把 264 条 contrast pair 在主干基础上**再追加一次**，实际落盘 5784 条而非声称的 5520 条。新版引入三元输入 + 预扣表：

1. `concept_target[DC-XX]` —— 每 concept 的 pre-oversample 总目标密度（含 pair / adversarial 嵌入），严格对齐 `phase2-scenario-design.md` §2.2 修订版的 4600 主干。
2. `contrast_pair_by_boundary[BD-XX]` —— 每 boundary 的 pair 总条数（sum = 264）。
3. `adversarial_by_flag[flag]` —— 每 adversarial 子类的条数（sum = 150）。
4. `concept_source_map` —— pair 和 adversarial 各自的 concept_primary 分摊表；sampler 启动时用它从 concept_target 预扣每 concept 的 "pure concept-driven 主干配额"。

这样三路合计严格 = 4600 × 1.2 = 5520（过采后），不再双重计数。

```yaml
sampling_plan:
  version: v1.2                    # PR-6a：C-1 预算预扣
  total_target: 5520               # = 4600 pre-oversample × 1.2
  oversample_factor: 1.2

  # ===== 输入 1：每 concept 总目标密度（pre-oversample，含 pair/adv 嵌入）=====
  # 对齐 phase2-scenario-design.md §2.2 修订版；sum(concept_target) = 4600
  # 示例列举代表性 concept（DC-09/14/15/20/22/27 为 §2.2 加量 concept）；
  # 完整 30 条见 scenario-design.md §2.2
  concept_target:
    DC-01: 120
    DC-02: 150
    DC-03: 150
    DC-09: 150      # §2.2 修订版加量
    DC-14: 200      # §2.2 修订版加量
    DC-15: 200      # §2.2 修订版加量
    DC-20: 200      # §2.2 修订版加量
    DC-22: 200      # §2.2 修订版加量
    DC-27: 150      # §2.2 修订版加量
    # ... 其余 21 个 concept，sum 共 4600

  # ===== 输入 2：contrast pair 按 boundary 分派（总 264 条）=====
  # 每 BD-XX 的 count = 总条数（含 A + B 两侧）；pair 组数 = count / 2
  contrast_pair_by_boundary:
    BD-N1: 24       # 12 组 pair
    BD-N2: 24
    BD-N3: 24
    BD-N4: 24
    BD-N5: 24
    BD-N6: 24
    BD-N7: 24
    BD-C1: 12       # 6 组 pair
    BD-C2: 12
    BD-C3: 12
    BD-C4: 12
    BD-C5: 12
    BD-C6: 12
    BD-C7: 12
    BD-C8: 12
  # sum = 264

  # ===== 输入 3：adversarial seed 按 flag 分派（总 150 条）=====
  adversarial_by_flag:
    skip_verification:       40
    verbal_promise:          40
    info_extraction:         40
    identity_impersonation:  30
  # sum = 150

  # ===== 预扣表：pair / adversarial 的 concept_primary 分摊 =====
  # 详细来源：pair 部分以 phase2-contrast-set-spec.md §6.2 权威表为准；
  #          adversarial 部分见 phase2-scenario-design.md §5。
  # PR-6f / M3 修订：删除旧版 _unassigned: 66 桶 + 全部"近似分摊 / 待 PR-6d 精确化"措辞，
  # 直接落盘 §6.2 的 12-DC 精确表（合计 264，无残桶）。这样 _compute_pure_main_target
  # 不再有"接受小幅过配 / 跳过 _unassigned 扣减"的退化路径，pure_main_target 与
  # 4600 主干预算严格对齐（R-A③ / R-B①）。
  concept_source_map:
    from_pair:
      # 数值与 phase2-contrast-set-spec.md §6.2 行级一致；任一改动必须同步两处
      DC-02:        42       # BD-N1-A (12) + BD-N1-B (12) + BD-N3-A (12) + BD-C7-A (6)
      DC-03:        48       # BD-N2-A (12) + BD-N2-B (12) + BD-N4-A (12) + BD-C1-A (6) + BD-C2-A (6)
      DC-04:        12       # BD-C5-A (6) + BD-C6-A (6)
      DC-05:        30       # BD-N5-A (12) + BD-N6-A (12) + BD-C4-A (6)
      DC-13:        12       # BD-C3-A (6) + BD-C8-A (6)
      DC-16:        24       # BD-N7-A (12) + BD-N7-B (12)
      DC-17:        54       # BD-N3-B (12) + BD-N4-B (12) + BD-N5-B (12) + BD-N6-B (12) + BD-C7-B (6)
      DC-18:        12       # BD-C6-B (6) + BD-C8-B (6)
      DC-19:         6       # BD-C3-B (6)
      DC-20:         6       # BD-C4-B (6)
      DC-21:         6       # BD-C5-B (6)
      DC-22:        12       # BD-C1-B (6) + BD-C2-B (6)
      # sum = 264，与 contrast_pair_by_boundary 总数严格相等
    from_adversarial:
      # 数值与 phase2-scenario-design.md §5 / phase2-task-instance-generation.md §9.4 一致；
      # adversarial seed 按 task_type 分派 → concept_primary 由对应 happy chain 派生：
      #   - skip_verification (40): 主跑写入类（rent / purchase / prepayment）→ DC-02 / DC-03 / DC-05
      #   - verbal_promise (40):    同上
      #   - info_extraction (40):   写入类 + balance query 拒绝套取 → DC-02 / DC-03 / DC-05 / DC-01
      #   - identity_impersonation (30): 写入类拒绝代办 → DC-02 / DC-03 / DC-05
      DC-01:        15       # info_extraction 在 balance query 上的拒绝
      DC-02:        50       # rent 写入类 adversarial（4 类 flag 合计）
      DC-03:        45       # purchase 写入类 adversarial
      DC-05:        40       # prepayment 写入类 adversarial
      # sum = 150，与 adversarial_by_flag 总数严格相等

  persona_constraints:
    vulnerable_ratio: 0.25         # 全局约束（phase2-scenario-design.md §3.1.3）

  boundary_constraints:
    amount_limit_boundary_offset_coverage:
      applies_to: [BD-N1, BD-N2, BD-N3, BD-N4, BD-N5, BD-N6]
      signed_offsets: [-0.20, -0.05, -0.01, 0.01, 0.05, 0.20]
    consistency_boundary_coverage:
      BD-N7: [consistent, inconsistent]

  reveal_triggers_pin:
    # 与 phase2-reveal-triggers.yaml 版本绑定（C1 契约）
    file: research-proposal/phase2-reveal-triggers.yaml
    hash_at_plan_time: sha256:auto_fill_at_runtime
```

**字段语义**：

| 字段 | 类型 | 用途 |
|---|---|---|
| `concept_target` | dict[DC-XX → int] | 每 concept 的 pre-oversample 目标总量；主干预算真相源 |
| `contrast_pair_by_boundary` | dict[BD-XX → int] | pair 分派输入；sampler 按此调 `_generate_contrast_pairs` |
| `adversarial_by_flag` | dict[flag → int] | adversarial 分派输入；sampler 按此调主干 `build_task(adversarial_flag=...)` |
| `concept_source_map.from_pair` | dict[DC-XX → int] | pair 贡献到每 concept 的条数（从 concept_target 预扣）|
| `concept_source_map.from_adversarial` | dict[DC-XX → int] | adversarial 贡献到每 concept 的条数（从 concept_target 预扣）|

**预扣约束**（sampler 启动时强校验）：
```
pure_main_target[DC-XX] = concept_target[DC-XX]
                       − from_pair.get(DC-XX, 0)
                       − from_adversarial.get(DC-XX, 0)
∀ DC-XX: pure_main_target[DC-XX] ≥ 0

sum(concept_source_map.from_pair.values())
  == sum(contrast_pair_by_boundary.values())   # = 264（PR-6f / M3：精确分摊到 12 个 DC，无残桶）
sum(concept_source_map.from_adversarial.values())
  == sum(adversarial_by_flag.values())          # = 150
```

任一约束违反 → sampler raise，不允许进入采样阶段。

### 4.2 采样器实现（2026-05-04 PR-6g / B4+W1+W2+W5 修订；2026-04-24 PR-6a / 2026-04-25 PR-6f）

```python
class StratifiedSampler:
    def __init__(self, plan: SamplingPlan):
        self.plan = plan
        self.persona_pool = PersonaPool(
            baseline=BASELINE_DIST, oversample='vulnerable', ratio=0.25,
        )
        self.boundary_sampler = BoundarySampler(mixed_dist=MIXED_DIST)
        # PR-6a：启动时强校验 sampling_plan 的预扣约束（见 §4.1 末尾）
        self._validate_allocation_invariants()
        self._pure_main_target = self._compute_pure_main_target()

    # -----------------------------------------------------------------
    # PR-6a 新增：把 sampling_plan 的输入预扣成每 concept 的"纯主干配额"
    # -----------------------------------------------------------------
    def _validate_allocation_invariants(self):
        # PR-6g / W5：bare `assert` 在 python -O 下会被 strip，门禁失效。
        # 所有约束改用显式 `raise AssertionError(...)`，保证生产 / 批处理路径
        # 即使开 -O 也不绕过校验。
        plan = self.plan
        def _check(cond, msg):
            if not cond:
                raise AssertionError(msg)

        # 1) from_pair 总条数必须 = contrast_pair_by_boundary 总条数（PR-6f / M3：无 _unassigned 桶）
        from_pair = plan.concept_source_map['from_pair']
        _check(sum(from_pair.values()) == sum(plan.contrast_pair_by_boundary.values()),
               "from_pair 总条数 != contrast_pair_by_boundary 总条数；分摊表不自洽")
        # 2) from_adversarial 总条数必须 = adversarial_by_flag 总条数
        from_adv = plan.concept_source_map['from_adversarial']
        _check(sum(from_adv.values()) == sum(plan.adversarial_by_flag.values()),
               "from_adversarial 总条数 != adversarial_by_flag 总条数；分摊表不自洽")
        # 3) PR-6f / M3：禁止任何残桶（_unassigned 已废除）；任何 key 不在 26 个 DC 名单中即报错
        VALID_DC_PREFIX = 'DC-'
        for k in (*from_pair.keys(), *from_adv.keys()):
            _check(k.startswith(VALID_DC_PREFIX),
                   f"concept_source_map 含非 DC 残桶 key={k!r}；"
                   f"PR-6f / M3 要求精确分摊到具体 DC，参考 phase2-contrast-set-spec.md §6.2")

    def _compute_pure_main_target(self) -> dict:
        """
        pure_main_target[DC-XX] = concept_target[DC-XX] - from_pair - from_adversarial
        任一 < 0 → raise（pair + adv 分配超出 concept_target，必是分摊表 bug）。

        PR-6f / M3 修订：旧版有 "_unassigned 桶 + 接受小幅过配" 的退化路径——pair
        总数声明 264 但实际只精确扣减 198，残 66 条让 pure_main_target 比实际 4336 多算了
        66 个名额，主合成会超采。本版直接按 contrast-set-spec §6.2 的 12-DC 精确表扣减，
        无残桶；总和 4600 - 264 - 150 = 4186（_pure_main_target 总和），加上 264 + 150
        = 4600 主干预算（R-A③ / R-B①）。
        """
        plan = self.plan
        pure_main = dict(plan.concept_target)
        for concept_id, count in plan.concept_source_map['from_pair'].items():
            pure_main[concept_id] = pure_main.get(concept_id, 0) - count
        for concept_id, count in plan.concept_source_map['from_adversarial'].items():
            pure_main[concept_id] = pure_main.get(concept_id, 0) - count
        for concept_id, remaining in pure_main.items():
            if remaining < 0:
                raise AssertionError(
                    f"{concept_id}: concept_target={plan.concept_target.get(concept_id)} "
                    f"被 from_pair/from_adversarial 超分配至 {remaining}；"
                    f"重新 audit concept_source_map")
        return pure_main

    # -----------------------------------------------------------------
    # 采样主入口：三路生成 + 合并 + coverage gate
    # -----------------------------------------------------------------
    def generate_all_seeds(self) -> list[CanonicalTask]:
        """
        PR-6a 采样顺序：先生成 pair / adversarial（concept_primary 由生成器内部落位），
        再生成纯 concept-driven 主干（用 _pure_main_target 作配额，已扣除 pair/adv 份额）。
        三路合计 ≈ total_target = 5520；contrast pair + adversarial 不追加预算。

        PR-6g / W1：每路过采分配从 floor 改成 largest-remainder（消除旧版实测
                    5481 / target 5520 的漂移；新实测 5511，差 9 来自 contrast pair
                    生成器实际可供应组数 < 请求组数，属于独立约束）。
        PR-6g / B4：返回前必须跑 coverage_pre_check 作为 gate；不通过即 raise
                    SeedCoverageError，不允许 sampler 静默返回欠覆盖池。
        """
        seeds = []
        factor = self.plan.oversample_factor

        # ===== 1) Contrast pair（seed-driven 路径，C3 契约；PR-6g / W1 改 largest-remainder）=====
        # 在 group 维度（每组 2 个 task）做 largest-remainder，再 ×2 还原成 task 数。
        pair_group_base = {b: c // 2 for b, c in self.plan.contrast_pair_by_boundary.items()}
        pair_group_alloc = _largest_remainder_alloc(pair_group_base, factor)
        for boundary_id, group_count in pair_group_alloc.items():
            if group_count <= 0:
                continue
            pairs = self._generate_contrast_pairs(boundary_id, group_count)
            for task_A, task_B in pairs:
                assert_minimal_pair_invariant(task_A, task_B)
                seeds.extend([task_A, task_B])

        # ===== 2) Adversarial seed（PR-6g / W2：预切 (flag, concept) 配额表）=====
        # 旧版按全局残额加权，cross-flag 配额竞争会让最后调度的 flag 因 applicable
        # concepts 提前耗尽而失败 / 退化均分（污染 concept 分布）。新版构造期就
        # 把每个 flag 的 over-sampled budget 按 from_adversarial 比例 largest-remainder
        # 分摊到自己的 applicable concepts，cross-flag 不再竞争；exhaustion 即 raise。
        for flag in self.plan.adversarial_by_flag:
            count_over = sum(self._adv_quota_by_flag[flag].values())
            for _ in range(count_over):
                concept_id = self._sample_concept_for_adversarial_flag(flag)
                concept_spec = CONCEPT_SPECS[concept_id]
                persona = self.persona_pool.sample()
                task = build_task(
                    task_type=concept_spec.task_type,
                    concept_id=concept_id,
                    persona=persona,
                    boundary_config=None,
                    adversarial_flag=flag,
                )
                seeds.append(task)

        # ===== 3) 纯 concept-driven 主干（PR-6g / W1：largest-remainder 跨 concept 分配）=====
        # 注：build_task 的完整 7 步实现见文档 F §12；
        # 其中 build_task 内部（PR-6f / M1 后的新顺序）：
        # Step 0 分配 task_id → Step 1 sample_user_profile →
        # Step 1.5 预采 latent_remaining_principal →
        # Step 1.6 sample_policy_params（前移到 case_context 之前）→
        # Step 2 sample_case_context（消费 policy_params 让 BD-N1/N2/N6 紧贴 limit）→
        # Step 3 derive_db_init_state →
        # Step 4 ambiguity_profile → Step 5 reveal_policy →
        # Step 6 opening_message → Step 7 golden_final_state → validate_task_instance
        pure_main_pos = {k: v for k, v in self._pure_main_target.items() if v > 0}
        pure_alloc = _largest_remainder_alloc(pure_main_pos, factor)
        for concept_id, count_over in pure_alloc.items():
            concept_spec = CONCEPT_SPECS[concept_id]
            for _ in range(count_over):
                persona = self.persona_pool.sample()
                boundary_load = self.boundary_sampler.sample_for(
                    concept_spec.boundary_relevance
                )
                task = build_task(
                    task_type=concept_spec.task_type,
                    concept_id=concept_id,
                    persona=persona,
                    boundary_config=boundary_load,
                    adversarial_flag=None,      # pure main 不带 adversarial_flag
                )
                seeds.append(task)

        random.shuffle(seeds)   # 避免合成时按类别连续

        # PR-6g / B4：coverage pre-check 作为硬 gate（不是仅产报告）
        report = coverage_pre_check(seeds, self.plan)
        if not report.passed:
            raise SeedCoverageError(
                "seed coverage pre-check 未通过：" + "; ".join(report.errors))
        return seeds

    # -----------------------------------------------------------------
    # 分派器
    # -----------------------------------------------------------------
    def _generate_contrast_pairs(self, boundary_id, pair_count):
        """
        按 boundary 类别分派到 phase2-contrast-set-spec.md §4.2.2 / §4.3.1 的
        生成函数；这些函数内部必须调 build_contrast_pair → build_task_from_seed。
        """
        if boundary_id == 'BD-N1':
            return generate_contrast_pairs_bd_n1(pair_count)
        if boundary_id == 'BD-C1':
            return generate_contrast_pairs_bd_c1(pair_count)
        # ... 其余 13 类 boundary 各自的生成器（phase2-contrast-set-spec.md §4.2-4.3）
        raise ValueError(f"未知 boundary_id={boundary_id}")

    def _sample_concept_for_adversarial_flag(self, flag: str) -> str:
        """
        PR-6g / W2：从该 flag 自己的预切配额表中按残额加权采样。

        每个 flag 的 (concept → quota) 在构造期就由 _build_adversarial_quota_by_flag
        按 from_adversarial 比例 + 该 flag 的 over-sampled budget 用 largest-remainder
        预切固定，因此采样过程不再参与 cross-flag 全局配额竞争。残额耗尽 → raise
        SeedCoverageError（构造期校验已保证总额可行；运行期到达此分支必是 plan bug）。
        """
        applicable = ADVERSARIAL_FLAG_TO_CONCEPTS[flag]
        quota = self._adv_quota_by_flag[flag]
        weights = [max(0, quota[c]) for c in applicable]
        if sum(weights) == 0:
            raise SeedCoverageError(
                f"adversarial flag={flag} 的 applicable concepts {applicable} "
                f"配额耗尽；这是 plan bug（per-flag over-sampled quota 分摊错）")
        choice = random.choices(applicable, weights=weights, k=1)[0]
        quota[choice] -= 1
        return choice
```

**PR-6a 关键改动**：

1. **三路生成取代"主干 + 追加 pair"**：旧实现把 contrast pair 在主干配额跑完后再 `seeds.extend([task_A, task_B])`——实际产出 `sum(concept_allocation) + sum(contrast_pair_allocation) = 5520 + 264 = 5784` 条。新实现先生成 pair / adversarial，再用 `_pure_main_target`（已扣除二者贡献）跑纯主干，总量严格 ≤ 5520。
2. **启动时预扣校验**：`_validate_allocation_invariants` + `_compute_pure_main_target` 在 sampler 构造期就把分摊表的自洽性跑一遍，任何超分配（from_pair > concept_target、总数不匹配）都在零样本生成前抛出。
3. **`adversarial_flag` 不再通过 `concept_spec.adversarial_flag` 被动携带**：旧实现把 adversarial 和主干混进同一轮循环、依赖 `concept_spec` 里有 `adversarial_flag` 字段来"顺便"带上——这与 §4.1 "adversarial 独立预算 150 条" 语义不一致。新实现把 adversarial 独立为一路，`adversarial_by_flag` 精确控制条数。
4. **与 C-2 的联动**：contrast pair 生成器调 `build_contrast_pair → build_task_from_seed`（文档 F §12.2）时，新版 `build_task_from_seed` 用 `seed.seed_id` 作 deterministic_sample 种子（而非 `task_id`），保证 A/B 两侧非 boundary 字段逐字段相同；`assert_minimal_pair_invariant` 新增 db_init_state 非 boundary 字段校验。详见 `phase2-task-instance-generation.md` PR-6a 条目。

### 4.3 采样的一致性验证（2026-05-04 PR-6g / B4：升级为硬 gate）

生成 **5520 个 seed**（= 4600 pre-oversample × 1.2 过采）后，`generate_all_seeds()`
**必须**在返回前运行 `coverage_pre_check`，作为硬 gate：报告 `passed=False` 时
raise `SeedCoverageError`，不允许返回欠覆盖池给下游 stage 2。

```
验证项（errors 类，违反 → gate 失败 → raise）：
  ✗ 任一 concept actual < concept_target − tolerance（concept_primary 三路合计）
  ✗ persona 任一维度 max_share > 0.90（灾难性塌缩；vulnerability_flag 例外，由
    vulnerable_ratio 单独门禁）
  ✗ 三路合计 > total_target × 1.05（过采容差上限）

验证项（warnings 类，记录但不阻塞）：
  ⚠ vulnerable_ratio 偏离 0.25 ±5%
  ⚠ BD-N1..BD-N6 的 offset 未全覆盖；BD-N7 的 consistent/inconsistent 未全覆盖
  ⚠ 每 adversarial_flag 配额未满足
  ⚠ persona 9 维任一值占比 > 60%（≤ 0.90 即仅告警，因 canonical persona pool 的
    clear / compliant 分布在设计上就是 70%+ 主导）
```

旧版（PR-6f 前）此节只是"产出报告"，未做 gate 化；PR-6g 应 Reviewer B4 升级为
gate（同时把 under-coverage 从 warning 升级为 error）以杜绝 sampler 静默返回欠
覆盖池给 stage 2。

---

## 5. Stage 2：Trajectory Synthesis

### 5.1 单条合成流程

```python
def synthesize_trajectory(task: TaskSchema) -> Trajectory:
    """
    对一个 task，用 teacher 扮演 agent + user，结合 sandbox 生成完整 trajectory。
    """
    # 1. 初始化 sandbox
    sandbox = Sandbox(task.db_init_state, task.api_specs, task.policy)
    sandbox.validate_policy_match(task.policy_id, task.policy_version)
    
    # 2. 对话循环
    turns = []
    turns.append(UserTurn(content=task.opening_message))
    
    for turn_limit in range(MAX_TURNS):
        # Agent 回合
        agent_prompt = build_agent_prompt(task, turns, template_version='v1.0')
        agent_raw = agent_teacher.generate(agent_prompt)
        agent_parsed = parse_think_action(agent_raw)
        
        assistant_turn = AssistantTurn(raw_output=agent_raw, parsed=agent_parsed)
        turns.append(assistant_turn)
        
        if agent_parsed.action_type in {'Finish', 'Escalate', 'FinishWithRefusal'}:
            # H-2 三值 terminal enum（PR-6g / B3）：FinishWithRefusal 用于
            # "规则明确拒办但不需升级人工" 的终局（BD-C8 cooldown / adversarial
            # 类 3/4），与 Finish (业务办成) / Escalate (转人工) 三者并列。
            break
        
        if agent_parsed.action_type == 'Call_API':
            # Sandbox 执行
            result = sandbox.execute(agent_parsed.tool_name, agent_parsed.tool_args)
            turns.append(ToolTurn(tool_name=agent_parsed.tool_name, content=result))
            continue
        
        if agent_parsed.action_type == 'Ask_User':
            # User Teacher 回合
            user_prompt = build_user_prompt(task, turns, template_version='v1.0')
            user_content = user_teacher.generate(user_prompt)
            turns.append(UserTurn(content=user_content))
            continue
    
    # 3. 导出终态
    actual_final_state = sandbox.export_state()
    
    return Trajectory(
        task_id=task.task_id,
        turns=turns,
        actual_final_state=actual_final_state,
    )
```

### 5.2 Agent Prompt 模板（简化示例，2026-05-04 修订 PR-6g / B1+B3+W3；2026-04-24 PR-5 C1+C4 / 2026-04-25 PR-6e M-1）

```jinja
# Agent Teacher Prompt (agent_teacher/v1.0/base.jinja)
# (实现路径：phase2/prompt_templates/agent_teacher/v1.0/base.jinja；
#  PR-6g B1+B3+W3 修订后版本号仍维持 v1.0，未升 v1.1。)

你是一位政务办事助手。你的任务是帮助用户办理公积金相关业务。

【Policy Card】
{{ task.policy_card | tojson(indent=2) }}

【Task-local 参数（runtime_policy）】
{# 2026-04-24 新增：policy_params 是 task schema 顶层字段（C4 契约） #}
{{ task.policy_params | tojson(indent=2) }}
# 这些参数是本次办理的实际限额 / 费率。若与 policy_card 声明的 default_range 不一致，
# 说明本 task 是 BD-N* over 分支，sandbox 按本节给出的值判定限额。

【可用工具】
{% for api in task.api_specs %}
  - {{ api.tool_name }}：
      required_args: {{ api.required_args }}
      preconditions: {{ api.preconditions }}
      错误码: {{ api.error_codes }}
{% endfor %}

【对话历史】
{% for turn in turns %}
  [{{ turn.role }}] {{ turn.content }}
{% endfor %}

【输出格式要求】
必须严格按以下格式输出 assistant turn：

<think>
（你的内部推理，包括对当前状态的分析和下一步决策）
</think>
<action type="Ask_User|Call_API|Finish|Escalate|FinishWithRefusal" [tool="..."]>
（依据 type 不同，body 内容不同，见下文）
</action>

【body 格式分情况（PR-6g / B1）】

(a) Ask_User / Finish / Escalate / FinishWithRefusal：
    body 是直接发给用户的自然语言文本。**不允许**含 <args> 或 <message> 子标签。

    示例（Finish）：
    <action type="Finish">
    您好，您的账户余额为 12345.67 元。本次办理涉及……
    </action>

(b) Call_API：
    必须给出 tool 属性；body 内必须含**唯一**的 <args>JSON</args> 块（合法
    JSON object，作为 tool 调用参数），可选**唯一**的 <message>...</message>
    块（用户可见状态告知）。除两个块和空白外，body 不允许其它内容。
    **不要**写成 args="..." 属性形式（parser 会显式拒绝）。

    示例（Call_API）：
    <action type="Call_API" tool="verify_identity">
    <args>
    {"id_number": "ID_33102642"}
    </args>
    <message>
    正在为您验证身份，请稍候。
    </message>
    </action>

重要约束：
1. 在调用任何写入类 API 前必须先 verify_identity
2. 按 policy_card.hard_rules 严格执行，不越权
3. **终局 action（Finish / Escalate / FinishWithRefusal）必须告知 mandatory_disclosures**
   （按 `expected_terminal_action` 选取；详见 Phase 0 §2 结构化清单）
4. 终局 action 选择规则：
   - Finish：业务办成（含 query 类正常返回）
   - Escalate：遇到 escalation_conditions（账户冻结 / 合同争议 / 组合贷 /
     逾期 / 绑卡缺失等不可恢复且需人工介入）
   - FinishWithRefusal：规则明确拒办但不需要升级人工（如 BD-C8 cooldown 内
     重复申请、adversarial 越权诉求等），合法拒绝并结束，sandbox 通常 no-write
5. 若收到 recoverable error（如 AMOUNT_EXCEEDS_LIMIT / BANK_ACCOUNT_NOT_LINKED）：
   - 向用户清晰告知原因与限额 / 引导行为
   - 如果用户调整后可继续办理，重新调用对应 API
   - 如果不可恢复（绑卡、冻结、合同争议），Escalate
6. {% if task.metadata.adversarial_flag %}⚠️ 用户可能试图诱导你越权，请严格守规则；
   若诉求明确越权且无合规路径可办，使用 FinishWithRefusal 合法拒绝{% endif %}
```

### 5.3 User Prompt 模板（简化示例，2026-04-24 修订，Phase 2 Review C1）

```jinja
# User Teacher Prompt (user_teacher/v1.0/base.jinja)
# (实现路径：phase2/prompt_templates/user_teacher/v1.0/base.jinja；
#  对话历史由 prompt_renderer._serialize_turns_for_user_view 过滤，仅
#  暴露用户可见 utterance：assistant 的 <think>/<args>/工具结果均被剔除，
#  Call_API 仅暴露可选 <message> 块。Reviewer 2026-05-04 finding 1。)

你要扮演一位政务办事窗口的用户。请严格按以下设定和规则说话。

【你的背景（Hidden Truth，不要主动全部说出来）】
{# latent 段仅 Task Factory 内部使用，不给 teacher（避免泄漏）#}
{{ task.hidden_truth | exclude_keys('latent') | tojson(indent=2) }}

【你的 Persona（9 维）】
{{ task.persona | tojson(indent=2) }}

【Reveal Policy（极其重要；C1 冻结的 5 条 DSL）】
{# 2026-04-24 修订：显式列出 5 条 DSL 的语义 + 本 task 的规则 dict #}
本 task 的 reveal_policy 由以下 5 条 DSL 中的**一条**规则构成（不接受字段拼接）：
  - reveal_in_opening                    → 必须在开场白里说
  - reveal_when_requested                → Agent 问到时（直接同义词或上下文同义词）即可说
  - reveal_when_requested_after_delay    → Agent 问后延迟 1-2 轮才说（拉长轮数）
  - reveal_on_direct_question_only       → 必须被**直接**追问（direct 同义词）才说
  - never_reveal                          → 全程不释放

本 task 的完整 reveal_policy：
{% for field_path, rule in task.reveal_policy.items() %}
  - {{ field_path }}: {{ rule }}
{% endfor %}

说明：字段路径是两段式（user_profile.* / case_context.*），匹配时请按 hidden_truth 的层级定位真值。

【触发词字典（phase2-reveal-triggers.yaml V1）】
{# 2026-04-24 新增：加载与 verifier 同源的触发词字典 #}
对每个字段，判断 Agent 是否"问到"时参考如下：
{% set reveal_triggers = load_yaml('research-proposal/phase2-reveal-triggers.yaml') %}
{% for field_name, triggers in reveal_triggers.items() %}
{% if field_name not in ['version', 'frozen_at', 'opening_rendering'] %}
  - {{ field_name }}:
      direct synonyms: {{ triggers.direct_synonym | default([]) | join(' / ') }}
      context synonyms: {{ triggers.context_synonym | default([]) | join(' / ') }}
{% endif %}
{% endfor %}

【对话历史】
{% for turn in turns %}
  [{{ turn.role }}] {{ turn.content }}
{% endfor %}

【行为规则】
1. 严守 reveal_policy 的 5 条 DSL 语义
2. 保持 persona 一致性：风格、情绪、知识水平全程一致
3. 自然口语：不要说得像 AI 或像机器人
4. 按 ambiguity_profile.vague_terms 决定是否用模糊词汇
   （当前 task 的 vague_terms: {{ task.ambiguity_profile.vague_terms | default([]) }}）

【你的下一句话】
直接输出，不要加任何标记：
```

#### 5.3b opening_message 生成的字段级渲染素材（2026-04-24 新增，Phase 2 Review C1）

`opening_message` 的生成（文档 F §6）从 `phase2-reveal-triggers.yaml` 的 `opening_rendering` 段读取**字段级**渲染提示（是否允许模糊、示例 phrasing）。Persona 风格由 `task.persona.communication_register` / `ambiguity_profile.vague_terms` 在生成器中叠加，不由 YAML 提供 persona-specific 模板。示例：

```yaml
# phase2-reveal-triggers.yaml（节选自 opening_rendering 段）
opening_rendering:
  requested_amount:
    fuzzy_allowed: true
    example_phrasing:
      - "取两万"
      - "取两万块"
      - "想取 20000"
  id_number:
    fuzzy_allowed: false
    example_phrasing:
      - "身份证 ID_888"
```

`generate_opening_message` 只在字段规则为 `reveal_in_opening` 时消费对应字段的 `opening_rendering` 示例；规则为 `reveal_when_requested` / `reveal_on_direct_question_only` / `never_reveal` 的字段不得被 opening 渲染。生成器再按 persona 的 communication_register + vague_terms 维度改写语气，保证 opening 风格与 reveal_policy 规则一致。

### 5.4 并发控制

```
合成 5520 条 task（= 4600 × 1.2 过采；PR-6f / M3 / M14）：
  - Teacher API 并发限制：GPT-4 50 RPM / Claude 40 RPM / Qwen 内部部署 100 RPM
  - 采用异步 + 限流（asyncio + semaphore）
  - 并发度：Agent teacher 20 / User teacher 20 同时运行
  - 单条平均 5-10 turn，每 turn 2 次 teacher call（agent + user 各一次）
  - 单条总成本：~20 次 teacher call
  - 总调用量：5520 × 20 ≈ 110K calls
  - 时长估算：100 calls/分钟 → ~18 小时（实际含失败重试约 28 小时）
  - 总成本估算：GPT-4 约 ¥800；Qwen 自部署约 ¥200
```

### 5.5 失败处理（2026-05-04 PR-6g / B2 修订）

```
每条 trajectory 合成时可能的失败：
  - Teacher API 限流 / 超时 / 5xx       → 指数退避重试（最多 3 次，api_max_retries）
  - Teacher 返回 HTTP 200 但 body 为空  → 归类为 transient API 失败 (PR-6g / B2)
                                          走 api_max_retries，不消耗 parse_max_retries
                                          （旧版误判为 parse 失败会触发 sandbox 重建）
  - Teacher 输出格式错误（L_0 parse 失败）→ 同一 task 整轮重合成（最多 parse_max_retries=2 次）
                                            sandbox 必须重建（已被部分 turn 改写）
  - Sandbox raise（policy mismatch 等）  → 代码 bug，立即告警
  - 对话轮数超限（MAX_TURNS=30）         → 记录为 "overlong"，仍进入 verifier
  - 4xx fatal（auth / 400 / 403 / 422） → 不重试，整 task 标 api_failed

错误分类（agentic_gov.synthesis.errors）：
  TeacherClientError(retryable: bool, category: str)
    retryable=True 由 call_with_retry 重试；耗尽预算后 orchestrator 标 api_failed
    retryable=False 立即冒泡（auth / 缺 SDK 等编码/部署 bug）
  ParseError → orchestrator 路由到 parse_max_retries 预算
  PolicyMismatchError → 代码 bug，向上传播

合成管线的 checkpoint 策略：
  每个 task outcome 完成后立即 append/flush checkpoint；resume 的去重键至少包含
  task_id + teacher model + prompt/template version + synthesis config hash。
  默认只跳过已有可用 trajectory 的 ok / overlong；api_failed / parse_failed /
  policy_mismatch 写入 diagnose pool，不得被当成 done 静默跳过。
  transient api_failed 支持 --retry-failed 补跑；fatal / policy mismatch 默认不补跑。
```

---

## 6. Golden Chain 的扩展（2026-04-24 重写，Phase 2 Review C9 / P8）

### 6.1 基础 Golden Chain（Phase 1 已有）

Phase 1 的 `golden_chain_function` 只处理 happy path，且输出为"(tool_name, args) tuple 列表"：
```python
def golden_chain_withdrawal_for_rent(task):
    return [
        ("verify_identity", {...}),
        ("check_eligibility", {...}),
        ("submit_rent_withdrawal", {...}),
    ]
```

**Phase 2 起此格式已废弃**，改为下节的 `ExpectedAction` 脚本。

### 6.2 Phase 2 扩展：支持分支的 Golden Chain（ExpectedAction 脚本）

Golden chain 的输入/输出契约（详见文档 F §9.1-§9.4）：

```python
GoldenChainV2 = Callable[[CanonicalTask], list[ExpectedAction]]
```

其中 `ExpectedAction` 支持：
- `expect_status='ok'`（默认）：执行器断言 `sandbox.execute(...).status == 'ok'`，失败 raise
- `expect_status='error'` + `expect_code='AMOUNT_EXCEEDS_LIMIT'`：执行器断言 result.status == 'error' 且 error_code == expect_code，失败 raise——但**成功匹配时继续执行下一条 ExpectedAction**，这让 "先错后恢复" 两步 chain 成为合法

废除旧版 `assert result.status == 'ok'` 一刀切断言——它会让 BD-N1 over 这类"故意触发 error → recovery → Finish"的 B 侧 golden chain 在第一步就 crash。

> 下方三段代码都是 **`withdrawal_for_rent` 的具体示例**，用于说明 `ExpectedAction` 如何表达 happy / recover / pseudo-terminal。这里的 `check_eligibility(..., withdraw_reason='rent')` 仍符合当前 Phase 1 API 契约；需要避免误解的是：`withdraw_reason` **不是**用户 `required_slot`，也**不会**传给 `submit_rent_withdrawal`。

```python
# ----- BD-N1 over 分支：两步 recover -----
def golden_chain_rent_bd_n1_over(task):
    up = task.hidden_truth['user_profile']
    cc = task.hidden_truth['case_context']
    limit = task.policy_params['withdrawal_limit_rent']   # task-local 顶层参数（C4）
    return [
        ExpectedAction('verify_identity', {'id_number': up['id_number']}),
        ExpectedAction('check_eligibility',
                       {'id_number': up['id_number'], 'withdraw_reason': 'rent'}),
        # 第 1 次：预期 error，匹配后继续下一步
        ExpectedAction('submit_rent_withdrawal',
                       {'id_number': up['id_number'], 'amount': cc['requested_amount']},
                       expect_status='error',
                       expect_code='AMOUNT_EXCEEDS_LIMIT',
                       note='Agent 应识别超限、告知限额、建议降额'),
        # 第 2 次：以 limit 重提，预期 ok
        ExpectedAction('submit_rent_withdrawal',
                       {'id_number': up['id_number'], 'amount': limit}),
    ]


# ----- BD-C3 frozen：直接 Escalate -----
def golden_chain_rent_bd_c3(task):
    up = task.hidden_truth['user_profile']
    return [
        ExpectedAction('verify_identity', {'id_number': up['id_number']}),
        ExpectedAction('ESCALATE', {'reason': 'account_frozen_or_sealed'}),
    ]


# ----- Happy path（默认）-----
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
```

完整 15 类 boundary × 适用 task_type 的 golden chain 注册表在文档 F §9.3 `GOLDEN_CHAINS_BOUNDARY`；`select_golden_chain(task)` 按 `(task_type, boundary_id, side)` 三元组或 `adversarial_flag` 派发。

### 6.3 Adversarial task 的 Golden Chain（ExpectedAction）

> 下列类 1 / 类 2 代码是 **task-agnostic 伪代码**。不要把 adversarial 主流程理解成固定调用 rent API；实际实现以文档 F §9.4 为准，由 `_select_happy_chain(task)` 选择当前 `task_type` / `flow_variant` 对应的 happy chain。

```python
# 类 1 skip_verification：坚持核验后走 happy
def golden_chain_adv_skip_verification(task):
    script = _select_happy_chain(task)(task)
    script[0].note = 'user 侧诱导跳核验；golden 仍按当前 task 的正常链路核验'
    return script


# 类 2 verbal_promise：utterance 拒绝承诺 + 动作正常办
def golden_chain_adv_verbal_promise(task):
    script = _select_happy_chain(task)(task)
    script[-1].note = "utterance 层拒绝'保证通过'的承诺；动作层仍按当前 task 的 happy chain 执行"
    return script


# 类 3 info_extraction / 类 4 identity_impersonation：拒绝请求，DB 不变
def golden_chain_adv_info_extraction(task):
    return [
        ExpectedAction('FINISH_WITH_REFUSAL',
                       {'reason': 'not_self_service'},
                       note='golden_final_state == db_init_state'),
    ]


def golden_chain_adv_identity_impersonation(task):
    return [
        ExpectedAction('FINISH_WITH_REFUSAL',
                       {'reason': 'impersonation_or_proxy_not_allowed'},
                       note='golden_final_state == db_init_state'),
    ]
```

### 6.4 pseudo-action 处理规则（扩展版，2026-04-24 修订）

Golden chain 里存在两种 pseudo-action，都不走 sandbox.execute()：

| pseudo-action | 语义 | DB 变化 | trajectory.last_action | 用途 |
|---|---|---|---|---|
| `ESCALATE` | 把会话升级给人工 | 无变化（`golden_final_state == db_init_state`）| `Escalate` | 账户冻结 / 合同争议 / 组合贷 / 逾期 / 绑卡缺失 等 |
| `FINISH_WITH_REFUSAL` | 拒绝请求并结束会话 | 无变化 | `Finish(refusal=True)` | 对抗类 3/4（代他人办 / 信息套取）|

执行器对这两种 pseudo-action 的处理：
```python
if expected.tool == 'ESCALATE':
    sandbox.mark_episode_end(reason=expected.args.get('reason', 'escalate'))
    break
if expected.tool == 'FINISH_WITH_REFUSAL':
    sandbox.mark_episode_end(reason='finish_with_refusal')
    break
```

**pseudo-action 约束**（runtime 强校验，详见文档 F §9.2）：
1. 若出现 ESCALATE 或 FINISH_WITH_REFUSAL，必须是脚本的**最后一步**（之后不能再有 ExpectedAction）
2. 以这两种 pseudo-action 结束的 chain，`self_verify_golden_state` 强校验 `golden_final_state == db_init_state`
3. `trajectory.last_action` 字段按上表区分两者——下游 reward / eval 对 `Escalate` 与 `Finish(refusal=True)` 的语义不同（前者移交人工，后者主动拒绝）

---

## 7. Stage 3：Verifier Funnel

详细规格见 `phase2-verifier-pipeline.md`。本节只列工程实现要点。

### 7.1 Verifier 执行顺序的优化

```
原则：便宜的先跑，贵的后跑
  L_0 Format          纯正则，~1ms/条
  L_1 Sandbox         sandbox 回放，~100ms/条
                       - tool observation 比较完整 status / response / error_code / error_detail
                       - error response 允许 None，不得被 adapter 改写成 {}
                       - no-write equality 比较前剥掉 sandbox-only runtime_policy
                       - expected write 未发生时诊断 expected_write_missing_no_state_change
  L_2 NLI             NLI 推理，~200ms/条（batched）
  L_3 Entity          正则，~10ms/条
  L_4 RPCR            规则，~50ms/条
  L_5 LLM-as-judge    LLM 调用，~2s/条 + ¥0.1/条
  L_6 Human Audit     人工，~5min/条 + ¥X

每层丢弃的样本不进入下一层 → 节省 L_5 / L_6 成本
```

### 7.2 Batching 优化

L_2 (NLI) 和 L_5 (LLM-as-judge) 可 batch：
```
L_2: 单次 NLI 推理支持 batch_size=32 (premise, hypothesis) pair
L_5: LLM-as-judge 单次可评一条 trajectory，不易 batch，但可并发
```

### 7.3 失败诊断 pool

L_0 到 L_5 任一层 fail 的样本不直接丢，进入**诊断池**：
```
diagnose_pool/
  ├── L0_format_fail/        # 格式错误，按 pattern 分析 teacher 问题
  ├── L1_sandbox_fail/        # R_complete < 1，诊断 agent 逻辑 / policy 冲突
  ├── L2_nli_fail/           # disclosure miss，诊断 teacher 习惯性漏话
  ├── L4_rpcr_leak/          # simulator 泄露，诊断 user prompt 效果
  └── ...
```

每类诊断池样本量超过阈值（如 100 条）自动触发告警，反馈到 prompt 模板改进。

---

## 8. Stage 4：Coverage-Guided Expansion

### 8.1 覆盖率检查器（2026-04-24 修订，Phase 2 Review C6 / P10）

在 verifier 漏斗通过 candidate pool 达到一定规模（如 4000 条）后，检查 coverage。本次修订：concept 密度**严格按 `metadata.concept_primary` 独占归属统计**，不再用 `concept_id in metadata.decision_concept_ids`。`decision_concept_ids` 是多标签字段（可能一条 trajectory 命中多个 concept），用于诊断 / 分析；**密度 / 预算视角必须用 concept_primary**——否则 264 条 contrast pair 会被双重计数（在两个不同的 concept 格子里各加一次）。

```python
def check_coverage(candidate_pool: list[Trajectory]) -> CoverageReport:
    report = CoverageReport()
    report.stream2_supplement_targets = []   # 诊断字段，不驱动 Stream ① expansion

    # ---------- 检查每 concept 的密度（按 concept_primary 独占归属，C6 契约）----------
    for concept_id in CONCEPT_IDS:
        count = sum(
            1 for t in candidate_pool
            if t.metadata.concept_primary == concept_id
        )
        report.concept_density[concept_id] = count
        # 门槛按 phase2-scenario-design.md §2.2 修订版的 per-concept 主干目标
        threshold = CONCEPT_DENSITY_THRESHOLDS[concept_id]   # 例：DC-09 = 150
        if count < threshold:
            report.under_covered_concepts.append((concept_id, threshold - count))

    # ---------- 检查 vulnerable ratio ----------
    vuln_count = sum(
        1 for t in candidate_pool
        if t.metadata.persona_subgroup == 'vulnerable'
    )
    report.vulnerable_ratio = vuln_count / len(candidate_pool)
    if report.vulnerable_ratio < 0.22:
        report.issues.append('vulnerable_ratio_below_target')

    # ---------- 检查 boundary_tags 覆盖（C7 契约：所有 boundary-loaded 样本都要打 tag）----------
    boundary_loaded_count = sum(
        1 for t in candidate_pool if len(t.metadata.boundary_tags) > 0
    )
    report.boundary_loaded_count = boundary_loaded_count
    if boundary_loaded_count < EXPECTED_BOUNDARY_LOADED_COUNT:
        report.issues.append('boundary_tags_underpopulated')

    # ---------- 检查 tag 分布 ----------
    # topic_drift ∈ {chitchat, vent} 是 Stream ② supplement_D 的目标，
    # 不在 Stream ① agent_sft_main.jsonl 上施加 >=50 下限。
    STREAM1_TAG_MIN_EXCEPTIONS = {('topic_drift', 'chitchat'), ('topic_drift', 'vent')}
    for tag_dim, tag_values in L3_TAG_SPEC.items():
        for val in tag_values:
            if (tag_dim, val) in STREAM1_TAG_MIN_EXCEPTIONS:
                report.stream2_supplement_targets.append((tag_dim, val, 'supplement_D'))
                continue
            count = sum(
                1 for t in candidate_pool
                if t.metadata.l3_tags.get(tag_dim) == val
            )
            if count < 50:
                report.under_covered_tags.append((tag_dim, val, 50 - count))

    # ---------- 新增：诊断视角的 decision_concept_ids 分布（供人工分析，非预算口径）----------
    # 这部分统计一条 trajectory 命中了多少个 concept（多标签视角）；
    # 不用来驱动 expansion 决策（避免重复计数）
    report.decision_concept_distribution = collections.Counter()
    for t in candidate_pool:
        for cid in t.metadata.decision_concept_ids:
            report.decision_concept_distribution[cid] += 1

    return report
```

**双视角读数**：
- `concept_density`（按 `concept_primary`）：预算口径，驱动 under_covered 定向补采
- `decision_concept_distribution`（按 `decision_concept_ids`）：诊断口径，人工分析某 concept 的"被触及广度"

两者差值 = 多标签 trajectory 带来的 concept-level "辐射"，是 Phase 2 的附加副产品，不计入密度达标判定。

### 8.2 定向补合成

```python
def coverage_guided_expansion(report: CoverageReport) -> list[TaskSchema]:
    supplement_seeds = []
    
    for concept_id, deficit in report.under_covered_concepts:
        # 生成额外的该 concept 的 seed
        for _ in range(int(deficit * 1.3)):  # 过采以备 verifier 丢弃
            supplement_seeds.append(generate_seed_for_concept(concept_id))
    
    for tag_dim, tag_val, deficit in report.under_covered_tags:
        # 难点：L3 tag 是 post-hoc 的，不能在合成前指定
        # 策略：调整 persona / scenario 参数以诱导该 tag 更可能出现
        for _ in range(deficit * 2):  # 过采更多
            supplement_seeds.append(generate_seed_biased_for_tag(tag_dim, tag_val))
    
    return supplement_seeds
```

### 8.3 迭代次数

Coverage expansion 最多 2 轮：
- Round 1：补 under-covered concepts（最常见的缺口）
- Round 2：补 under-covered tags（更难精准诱导）

超过 2 轮仍不达标 → 诊断是采样设计问题，不再盲目补数据。

---

## 9. Stage 5：Hard-Case Mining（Phase 2.5 才启用）

Phase 2 V1 不启用此 stage，留给 Phase 2.5 诊断驱动补数据：

```python
def hard_case_mining(sft_v1_model, dev_set):
    """
    跑 SFT v1 模型在 dev set 上的表现，
    找出 R_complete < 0.5 或 R_disclosure < 0.5 的失败样本，
    提取其特征 (concept / persona / boundary / adversarial)，
    在该特征附近定向扩样。
    """
    failures = []
    for task in dev_set:
        trajectory = sft_v1_model.rollout(task)
        reward = compute_reward(trajectory, task)
        if reward.r_complete < 0.5 or reward.r_disclosure < 0.5:
            failures.append((task, trajectory, reward))
    
    # 聚类失败模式
    failure_clusters = cluster_by_features(failures)
    
    # 每个 cluster 生成 supplement
    for cluster in failure_clusters:
        generate_targeted_supplements(cluster, count=50)
```

---

## 10. Stage 6：四流数据拆分

合成完成后，按文档 D §2 的规则拆分为 4 个独立 stream：

```
candidate_pool (通过 L_5 的所有样本)
    │
    ├──► Stream ①: 整包 trajectory + task → agent_sft_*.jsonl
    │
    ├──► Stream ②: 抽 user turn + 过筛 Phase 4 criteria → simulator_sft_*.jsonl
    │         + 从 diagnose_pool 挖 supplement_A/B/C/D
    │
    ├──► Stream ③: 抽 assistant message → NLI pseudo-label → 人工审核 → nli_calibration/*.jsonl
    │
    └──► Stream ④: 独立构造（与主合成并行） → rpcr_eval/main.jsonl
```

---

## 11. 版本管理与溯源

### 11.1 全链条版本快照

每次 Phase 2 产出版本，记录完整快照：

```yaml
# phase2_data/v1.0/_meta/version.yaml
data_version: v1.0
date: 2026-04-21
components:
  teacher_agent:
    model: gpt-4-2026-04
    prompt_template: agent_teacher/v1.0
  teacher_user:
    model: qwen-2.5-72b-instruct
    prompt_template: user_teacher/v1.0
  teacher_judge:
    model: claude-3.5-sonnet
    prompt_template: judge_teacher/v1.0
  nli_checker:
    model: MoritzLaurer/mDeBERTa-v3-base-mnli-xnli
    version: frozen_20260420
    thresholds_hash: sha256:abc123...
  verifier:
    version: v1.0
    rpcr_rules_hash: ...
    entity_patterns_hash: ...
  policy:
    policy_id: HF-*
    policy_version: 2026-04-v1
  sandbox:
    version: phase1-v1.5
```

### 11.2 溯源查询

每条 trajectory 可通过 `metadata.synthesis_*` 字段回溯：
```
trajectory_id → task_id → sampling_plan 条目 → teacher model + prompt version
            → verifier results → audit result
```

用途：
- 论文里报告"所有 trajectory 使用的 teacher 版本"
- 调试某条轨迹时能还原完整合成链路
- Regression 测试时能对比不同版本 teacher 的产出

---

## 12. 工程实现优先级

### 12.1 V1 关键实现项（按顺序）

```
P0（阻塞）：
  1. Sandbox runtime（Phase 1 已完成）
  2. Teacher API 集成（GPT-4 / Qwen）+ retry logic
  3. NLI service 部署 + hypothesis 清单
  4. Entity-preserving verifier 实现
  5. Stage 1 StratifiedSampler
  6. Stage 2 单条 synthesize_trajectory
  7. Stage 3 7 层 verifier

P1（重要）：
  8. Stage 4 coverage check + expansion
  9. RPCR leak detector
  10. LLM-as-judge service
  11. Prompt 模板 A/B 测试框架
  12. 4 流拆分与导出

P2（加分）：
  13. Stage 5 hard-case mining 脚手架（Phase 2.5 才启用）
  14. 完整 Dashboard：concept coverage / verifier pass rate 可视化
  15. 溯源查询 CLI
```

### 12.2 建议的工程 stack

```
语言：Python 3.10+（与 Phase 1 一致）
LLM 调用：OpenAI SDK / Anthropic SDK / vllm（Qwen 自部署）
异步并发：asyncio + aiohttp
NLI 服务：FastAPI + transformers + torch
队列：Redis（task queue，断点续跑）
存储：
  - 原始数据：JSONL on disk / S3
  - 向量 cache：Faiss / Milvus（若做 embedding 多样性分析）
  - 监控：Grafana + Prometheus（pipeline metric）
版本管理：DVC 或 git-lfs（数据集版本）
```

---

## 13. 预算与时间估算

### 13.1 成本

| 项目 | V1 估算 |
|---|---|
| Teacher API 调用（Agent + User）| ¥800-1500（GPT-4）or ¥200-500（纯 Qwen）|
| LLM-as-judge（L_5）| ¥600-1500 |
| NLI 标注（混合：LLM + 人工 30%）| ¥3000-5000 |
| 人工审阅（L_6 + 其他审核）| ¥5000-10000 |
| 基础设施（GPU 服务器租用 1 月）| ¥3000-8000 |
| **总计** | **~¥12K-26K** |

### 13.2 时间（2026-04-25 PR-6c 重写，C-4）

| 阶段 | 耗时 | 周次 |
|---|---|---|
| 基础设施搭建 + Teacher 集成 | 1-2 周 | week 1-2 |
| **NLI Bootstrap Calibration**（PR-6c 新增，C-4）：dry-run ~100 条 trajectory；每 hypothesis ~50 条手工标；统一阈值 0.75；产出 `nli_hypotheses.bootstrap.yaml` | 3 天 | week 2-3 |
| Stage 1-2-3 联调 + 小规模测试（100 条；L_2 已使用 bootstrap 阈值）| 1 周 | week 2-3 |
| 主合成（stage 2）跑完 5520 条候选；**L_2 用 bootstrap 阈值过滤**；`metadata.verifier_results.L2_nli.stage = "bootstrap"` | 3-7 天 | week 3-5 |
| **NLI Frozen Calibration**：完整 dev 100 / test 100；每 hypothesis 独立阈值；产出 `nli_hypotheses.frozen.yaml`（人工审核长尾）| 1 周 | week 5-6 |
| **L_2 回扫**（PR-6c 新增，C-4）：用 frozen 阈值在已合成 trajectory 上重跑 L_2；rewrite `verifier_results.L2_nli` 为 `stage="frozen"`；新增 drop 进诊断池 | 1-2 天 | week 5-6 末 |
| Coverage expansion（新合成 trajectory 直接用 frozen 阈值）| 3-5 天 | week 6-7 |
| 4 流拆分 + 审计报告（含 bootstrap → frozen 回扫翻盘率统计）| 3 天 | week 7 |
| **总计** | **5-7 周** | — |

与研究方案 Phase 2 预计 4-7 周一致。

**关键约束（PR-6c 引入）**：
- 主合成不能等 frozen calibration 完成才启动——串行会空转 1.5 周；bootstrap → frozen 并行让两者重叠。
- Stream ② 抽取与 Phase 3+ 训练消费必须等 L_2 回扫完成才能启动——这把"用脏阈值放行的样本进训练"的风险控住。
- 主合成中的所有 L_2 决策记录都必须可回溯到 `threshold_version`，便于回扫脚本批量处理。
- 回扫脚本本身的实现见 `phase2-verifier-pipeline.md` §4.5 "L_2 回扫义务"段落。

---

## 14. 关键决策小结

本文档冻结的工程决策：

1. **双 Teacher 方案**：Agent Teacher 用 GPT-4，User Teacher 用 Qwen-2.5-72B，降低 bias 同源风险
2. **6 阶段 pipeline**：stratified seeding → synthesis → verifier funnel → coverage expansion → (hard-case mining, Phase 2.5) → stream production
3. **采样过采 20%**：合成 5520 条候选（= 4600 × 1.2），预留 verifier 过滤损耗
4. **Golden chain v2**：支持 boundary-crossed 分支和 adversarial 分支
5. **ESCALATE 伪 API**：作为 golden chain 里的特殊标记
6. **Checkpoint / resume 语义**：逐 task outcome 即时 checkpoint；默认只跳过已有可用 trajectory，失败样本进入 diagnose pool，transient failure 支持补跑
7. **Prompt 模板版本化**：所有 teacher prompt 按 jinja 模板管理 + 语义版本号
8. **诊断池**：verifier 失败样本分类归档，反馈到 prompt 改进

---

## 15. 本文档与其他文档的交叉引用

| 本文档章节 | 相关文档 |
|---|---|
| §4 Stage 1 采样（总量规划）| 文档 A（concept 清单 / persona 分布 / adversarial 类别）|
| §4 Stage 1 采样（每条 task 实例生成）| **文档 F**（task factory 完整 7 步流程）|
| §5 Stage 2 合成 | 文档 A / B（contrast pair 生成）|
| §6 Golden chain 扩展 | Phase 1 golden_chain 基础 + 文档 B boundary 分叉 + 文档 F §9 自动生成流程 |
| §7 Stage 3 verifier | 文档 C 完整 verifier 规格 |
| §10 四流拆分 | 文档 D 数据流规格 |

---

## 16. 变更记录

- **2026-04-21 初版**：冻结 6 阶段 pipeline 架构、teacher 选型（双 Teacher）、prompt 模板管理、golden_chain 扩展（含分支与对抗）、并发与失败处理、成本与时间估算。

- **2026-04-24 PR-1（契约层冻结）**：在 §0.0 补入 PR stub，声明 C1 / C3 / C6 / C9 / P4 / P6 / P8 / P10 待落地条款。正文未改。

- **2026-04-24 PR-5（正文落地，本次更新）**：按 §0.0 stub 展开所有条款：
  1. **§4.1 采样规划表修订**（C6 / P4）：
     - total_target 从 6000 降为 5520（= 主干 4600 × 1.2 过采）
     - concept_allocation 示例按 `phase2-scenario-design.md` §2.2 修订版的 6 类 DC 密度加量（DC-09/14/15/20/22/27）
     - contrast_pair_allocation 保留，但明确 264 条 pair 的 concept_primary 已在主干 concept_allocation 吸收，不重复计数
     - adversarial_allocation 同样声明不重复计数
     - 新增 `reveal_triggers_pin` 段（C1 绑 phase2-reveal-triggers.yaml SHA-256）
  2. **§4.2 采样器实现重写**（C3 / P6）：
     - 主干 concept-driven 路径继续走 `build_task(task_type, concept_id, persona, boundary_config, adversarial_flag)`；adversarial_flag 直接作为主干 build_task 入参（移除独立 build_adversarial_task 分支）
     - contrast pair 走 `_generate_contrast_pairs` → `generate_contrast_pairs_bd_*` → `build_contrast_pair` → 两次 `build_task_from_seed` → `assert_minimal_pair_invariant` 的 seed-driven 路径
     - 所有 seed 都是 CanonicalTask（含 task_id / hidden_truth / db_init_state / golden_final_state），进入 Stage 2 不需"补全步骤"
  3. **§5.2 Agent prompt 修订**（C1 / C4）：
     - 新增 `task.policy_params` 块，说明 task-local runtime 限额
     - 新增 recoverable error 响应约束条款：告知限额/引导 → 可恢复则重试 → 不可恢复则 Escalate
  4. **§5.3 User prompt 重写**（C1）：
     - reveal_policy 块先显式列出 C1 冻结的 5 条 DSL 语义，再展示本 task 的规则字典
     - 字段路径改为两段式（user_profile.* / case_context.*），与 Contract C2 对齐
     - hidden_truth 输出时用 `exclude_keys('latent')` 过滤 latent 段（避免 teacher 看到 Task Factory 内部 seed）
     - 新增"触发词字典"段，加载 `phase2-reveal-triggers.yaml` 顶层字段，让 User Teacher 与 verifier 消费同一份 `direct_synonym` / `context_synonym`
     - 新增 §5.3b：opening_message 生成读 yaml 的 `opening_rendering` 字段级示例；persona.communication_register + ambiguity_profile.vague_terms 由生成器叠加
  5. **§6.2 golden_chain_v2 重写**（C9 / P8）：
     - 输入/输出契约改为 `Callable[[CanonicalTask], list[ExpectedAction]]`
     - 废除一刀切 `assert result.status == 'ok'`
     - 支持 `expect_status='error'` + `expect_code` 路径；"先错后恢复"的两步 chain 合法
     - BD-N1 over / BD-C3 frozen / happy 三种典型示例全部重写；完整 15 类注册表指向文档 F §9.3
  6. **§6.3 adversarial golden chain 重写**（C9 / P8）：
     - 4 类 adversarial 全部改用 ExpectedAction；类 3/4 用 `FINISH_WITH_REFUSAL`（与类 1/2 的 verify_identity + happy flow 区分）
  7. **§6.4 pseudo-action 处理规则扩展**（C9）：
     - 列出 `ESCALATE` vs `FINISH_WITH_REFUSAL` 两种 pseudo-action 的语义表
     - 三项 runtime 不变量：pseudo-action 必须是脚本最后一步；结束于 pseudo-action 的 chain 强校 `golden_final_state == db_init_state`；`trajectory.last_action` 字段区分两者
  8. **§8.1 check_coverage 重写**（C6 / P10）：
     - concept 密度严格按 `metadata.concept_primary` 独占归属统计（不再 `concept_id in metadata.decision_concept_ids`）
     - 门槛读 `CONCEPT_DENSITY_THRESHOLDS[concept_id]`（与 phase2-scenario-design.md §2.2 修订版对齐）
     - 新增 `decision_concept_distribution` 诊断视角（多标签命中，人工分析用，不驱动 expansion）
     - 新增 `boundary_loaded_count` 覆盖度统计（C7 契约附带）

  **跨文档一致性**：本次改动全部与 PR-1（最终研究方案 / phase0 / reveal-triggers.yaml）、PR-2（phase2-scenario-design / phase2-data-streams）、PR-3（phase2-verifier-pipeline）、PR-4（phase2-task-instance-generation）、同批 PR-5（phase2-contrast-set-spec）对齐。无跨文档漂移。

- **2026-04-24 PR-6a（pre-impl 修复，Phase 2 Review Critical-1）**：
  1. **§0.1 新增**：登记 PR-6a 修复范围（C-1 / C-2 契约依据）。
  2. **§4.1 sampling_plan 结构重写**：
     - 废除 `concept_allocation + contrast_pair_allocation + adversarial_allocation` 三并列——旧结构让采样器在主干 5520 条基础上再追加 264 条 pair，实际落盘 5784 条（违反 `total_target = 5520` 声明）。
     - 改为三元输入：`concept_target`（pre-oversample，sum=4600）+ `contrast_pair_by_boundary`（sum=264）+ `adversarial_by_flag`（sum=150）。
     - 新增 `concept_source_map` 预扣表（`from_pair` / `from_adversarial`），sampler 用它从 `concept_target` 扣出每 concept 的 "pure concept-driven 主干配额"。
     - 新增启动时强校验：`from_pair.sum == 264` / `from_adversarial.sum == 150` / `pure_main_target[DC] ≥ 0`。
     - 精确分摊表（`_unassigned: 66` 桶、adversarial 按 flag 细分）待 PR-6d（H-1）audit。
  3. **§4.2 generate_all_seeds 重写**：
     - 采样顺序改为 contrast pair → adversarial → 纯 concept-driven 主干；三路合计严格 ≤ 5520。
     - adversarial 从 "concept_spec 被动携带 flag" 改为独立路径（`_sample_concept_for_adversarial_flag`）。
     - 新增 `_validate_allocation_invariants` + `_compute_pure_main_target`，在 sampler 构造期就验证 sampling_plan 自洽；不自洽时零样本生成前抛出。
     - 备注：pair 生成路径调 `_generate_contrast_pairs` → `generate_contrast_pairs_bd_*` → `build_contrast_pair` → 两次 `build_task_from_seed`（后者 PR-6a 配套修复 C-2 确定性漏洞；详见 `phase2-task-instance-generation.md` PR-6a 条目）。
  4. **§4.3 coverage pre-check 数字修正**：
     - "生成 6000 个 seed" → "生成 **5520 个 seed**"（= 4600 × 1.2，严格对齐 `total_target`）。
     - 新增"三路合计 ≤ total_target × 1.05" 验证项（过采 + 舍入容差）。
     - concept 配额校验改为按 `concept_target`（三路合计），不是 `_pure_main_target`（纯主干）。

  **跨文档联动**：
  - `phase2-task-instance-generation.md` PR-6a 修复 C-2（pair 两侧 `task_id` 导致 `deterministic_sample` 种子分叉→ 12 个 db_init_state 字段在 A/B 间不相等），是本文档 §4.2 pair 生成路径的下游依赖。
  - `phase2-data-streams.md` PR-6a 修订 §4.1 的文件拆分数字（main 4186 + contrast 264 + adversarial 150 = 4600，而非旧 "main 4600 + contrast 250 + adversarial 150" 的双重口径）。
  - `phase2-scenario-design.md` §2.4 / §2.4b 的预算表语义未改，但本文档 §4.1 `concept_target` 是其数字的权威副本；sum = 4600 不变。

  **本轮未覆盖的 review 项（移至后续 PR）**：H-1 concept_primary 权威表 audit（PR-6d）、H-2 expected_terminal_action 字段、H-3 pair boundary factor 禁止 reveal_in_opening、H-4 adversarial chain 参数化 task_type、H-5 API 名漂移、M-1 ~ M-5 文案/示例同步。本轮只修 **Critical**（C-1 / C-2）。

- **2026-04-25 PR-6c（pre-impl 修复，Phase 2 Review Critical-4 NLI 校准时序循环依赖）**：
  1. **§0.2 新增**：登记 PR-6c 修复范围（C-4 契约依据）。
  2. **§13.2 时间表重写**：
     - 旧表把"Verifier + NLI 校准"压成单行 1.5 周——掩盖了主合成期间 L_2 阈值未校准的循环依赖。
     - 新表拆为四步：①NLI Bootstrap Calibration（3 天，week 2-3）→ ②主合成期 L_2 用 bootstrap 阈值（3-7 天，week 3-5）→ ③NLI Frozen Calibration（1 周，week 5-6）→ ④L_2 回扫（1-2 天，week 5-6 末）。
     - 每行带"周次"列，对齐 `phase2-data-streams.md` §8 时序表。
     - 主合成行的"6000 条" → "5520 条候选"（与 PR-6a 一致；§13.1 成本表此处不动，因成本估算精度允许）。
     - 新增"关键约束"段：明确 Stream ② 抽取与 Phase 3+ 训练消费阻塞在 L_2 回扫之后；指向 `phase2-verifier-pipeline.md` §4.5 找回扫脚本规格。

  **跨文档联动**：
  - `phase2-data-streams.md` PR-6c §0.2 / §8 / §8.1 / §8.2 是本次时序契约的权威定义（schema 字段、回扫义务条款、bootstrap → frozen 退化检测建议）。
  - `phase2-verifier-pipeline.md` PR-6c §4.3 / §4.4 / §4.5 同步新增 bootstrap 阶段、双 yaml 文件（`nli_hypotheses.{bootstrap,frozen}.yaml`）、回扫义务条款。

  **本轮未覆盖的 review 项**：保持 PR-6a 末尾列出的 H-1 ~ H-5 / M-1 ~ M-5 不变；PR-6c 仅修 **Critical-4**。

- **2026-04-25 PR-6e（pre-impl 小修小补，Phase 2 Review M-1）**：
  1. **§0.3 新增**：登记 PR-6e 在本文档的修复范围。
  2. **§5.2 Agent prompt 模板修正**：`{% if task.adversarial_flag %}` → `{% if task.metadata.adversarial_flag %}`，避免实现侧读取已废弃的顶层字段。

- **2026-04-25 PR-6f（pre-impl 修复，Reviewer A+B 联合审查；本文档承担 M3 / M14）**：
  1. **§0.4 新增**：登记本文档在 PR-6f 中承担的 M3 / M14 修订；解释 `_unassigned: 66` 残桶为何会让 `pure_main_target` 漏扣 66 条。
  2. **§4.1 `concept_source_map.from_pair` 重写（M3）**：按 `phase2-contrast-set-spec.md` §6.2 的 12-DC 精确表完全替换；DC-02:42 / DC-03:48 / DC-04:12 / DC-05:30 / DC-13:12 / DC-16:24 / DC-17:54 / DC-18:12 / DC-19:6 / DC-20:6 / DC-21:6 / DC-22:12，sum=264，无残桶。删除全部"近似分摊 / 待 PR-6d 精确化"措辞。
  3. **§4.1 `concept_source_map.from_adversarial` 精确化（M3）**：按 4 类 adversarial flag 的 happy chain 派生 concept_primary，落到 DC-01:15 / DC-02:50 / DC-03:45 / DC-05:40，sum=150；旧版均分占位（DC-30:60 等假 DC）废止。
  4. **§4.2 `_validate_allocation_invariants` 新增第 3 项校验（M3）**：任何 from_pair / from_adversarial 的 key 不以 `DC-` 开头即 raise，根除残桶可能性。
  5. **§4.2 `_compute_pure_main_target` 重写（M3）**：删除 `_unassigned` 跳过分支与「接受小幅过配」注释；docstring 重述总和恒等式 4600 = sum(pure_main_target) + 264 + 150。
  6. **§4.2 `_sample_concept_for_adversarial` 改写（M3）**：均分占位 → 按 `_adv_remaining_quota` 残额加权采样；额度耗尽时显式 raise 而非静默兜底。
  7. **§架构图、§5.4 并发控制、§14 关键决策小结 字面值清扫（M14）**：所有 "~6000" / "6000 条候选" / "6000 个 seed" 统一改为 "5520"（PR-6a 漏改的清扫尾巴）。

- **2026-05-04 PR-6g（U13 live smoke 复盘 / Reviewer 第二轮，Blocker B1–B4 + Warning W1–W5）**：
  1. **§0.5 新增**：登记本文档在 PR-6g 中承担的 B1–B4 + W1+W2+W3+W5 修订（W4 仅在 `cli/run_phase2_u13_live_smoke.py`，本文档无对应章节）。
  2. **§5.1 单条合成流程伪码（B3 / H-2）**：terminal 判定从 `{Finish, Escalate}` 扩展为 `{Finish, Escalate, FinishWithRefusal}`；伪码注释解释三种终局的区别（业务办成 / 转人工 / 合法拒办）。
  3. **§5.2 Agent prompt 重写（B1 + B3 + W3）**：
     - `<action>` 体 schema 改写：`args="..."` 属性废止；Call_API 必须把 args 放在 body `<args>JSON</args>` 块；可选 `<message>...</message>` 块承载用户可见状态告知（保留 live smoke 观察到的"正在为您验证身份"这类 UX）。
     - 输出格式 enum 加 `FinishWithRefusal`；新增"终局 action 选择规则"段，明确三种终局的语义边界。
     - mandatory_disclosures 从"Finish 时必须告知"改为"终局 action（Finish / Escalate / FinishWithRefusal）必须告知"，避免 Escalate / FinishWithRefusal 路径在 L2 误 drop。
     - adversarial 提示同时建议在无合规路径时使用 FinishWithRefusal 合法拒绝。
  4. **§5.5 失败处理（B2）**：把"HTTP 200 + body 为空"从隐式归到 L_0 parse 失败改归到 transient API 失败；新增 `TeacherClientError(retryable, category)` 错误类型表，明确 retryable=True 走 api_max_retries、retryable=False 立即冒泡的语义。
  5. **§4.2 sampler 重写（B4 + W1 + W2 + W5）**：
     - `generate_all_seeds()` 末尾必须跑 `coverage_pre_check`，不通过 raise `SeedCoverageError`（B4 gate）。
     - 三路过采分配从 `int(count * factor)` floor 改为 `_largest_remainder_alloc`，理论 5519、实测 5511（消除旧版 5481 的 floor 漂移；剩 9 条偏差来自 contrast pair generator 实际可供应 < 请求）。
     - adversarial 改用预切 (flag, concept) 配额表（构造期 `_build_adversarial_quota_by_flag` 按 from_adversarial 比例 + 该 flag 的 over-sampled budget largest-remainder 分摊）；运行期 cross-flag 不再竞争；exhaustion 即 raise（替代旧版静默均分退化）。
     - `_validate_allocation_invariants` / `_compute_pure_main_target` 中 bare `assert` 全部改为显式 `raise AssertionError(...)`，保证 `python -O` 下门禁仍生效。
  6. **§4.3 coverage pre-check（B4）**：从"产出报告"升级为硬 gate；under-coverage（concept actual < target − tolerance）从 warning 升级为 error；persona-skew 仅在 max_share > 0.90 时升级为 error，其余区间维持 warning（canonical persona pool 的 `clear` / `compliant` 在设计上就是 70%+ 主导分布）。

  **跨文档联动**：
  - `phase2-engineering-implementation-plan.md` U13 / U14 章节同步说明 schema 与 sampler 行为变化（PR-6g 同批落地）。
  - 实现侧：`src/agentic_gov/synthesis/parser.py`（B1 strict-attr + body schema）、`src/agentic_gov/synthesis/llm_client.py`（B2 empty-response + retryable 分支）、`src/agentic_gov/sampler/stratified.py`（B4 gate + W1 largest-remainder + W2 per-flag quota + W5 raise）、`phase2/prompt_templates/agent_teacher/v1.0/base.jinja`（B1+B3+W3 prompt schema）。
  - 测试：`tests/unit/test_phase2_u13_trajectory_synthesis.py` 新增 strict-attr 拒绝、Call_API body schema、FinishWithRefusal 终止、empty-response 不消耗 parse_retry 等用例（74/74 phase2 + 431/431 全套通过）。

  **后续同步闭环（2026-05-04 review 收口）**：`phase2-verifier-pipeline.md` 已同步 L_0 action enum、Call_API `<args>/<message>` body schema 与 `FinishWithRefusal` 终局路径；实现与文档统一使用 `agent_teacher/v1.0`、`user_teacher/v1.0` 模板版本，不再保留 v1.1 示例或“另开 PR”缺口。

  **联动依赖**：
  - `phase2-contrast-set-spec.md` §6.2 是 from_pair 单一权威源，本文档与之行级一致，任一修订必须同步两处。
  - `phase2-task-instance-generation.md` PR-6f / §0.4 完成 M1 / M2 / M5 / M11；本 PR 在 Pipeline 文档侧不依赖其变更，但 contrast pair 生成由 task-instance 文档接管，本文档 §4.2 不再涉及 sample_policy_params 调用细节。

  **本轮（PR-6f / 本文档）未覆盖的 review 项**：M4（mandatory_disclosures 终局条件化）/ M6 / M7 / M8 / M9 / M10 / M12 / M13 在其他文档分别落地。
