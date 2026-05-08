# Phase 2 细化文档 D：数据流与 Schema 扩展

> 状态：**实施指导规格**（2026-04-24 PR-1 契约层冻结 + PR-2 本文档正文已落地）
> 日期：2026-04-21 初版；2026-04-24 PR-1 stub + PR-2 正文更新
> 上级：`phase2-data-synthesis-framework.md` §0.5.2 / §7
> 涵盖：4 类数据流的抽取策略 / canonical task schema 扩展 / simulator SFT 数据 / NLI 校准集 / RPCR eval 独立集
> 读者：数据工程师、simulator 训练工程师

---

## 0.0 PR-1 / PR-2 落地状态（2026-04-24）

本文档经三方 Phase 2 Review（见 `最终研究方案.md` §11 末尾补入的风险条目）后，已于 **PR-2** 完成正文落地。详细条目对照表见 §11 变更记录。以下保留为审阅时的 contract 速查表：

| 变更章节 | 契约依据 | 状态 |
|---|---|---|
| §3.1 新增顶层 `policy_params` 字段 | C4 / P9 | **已落地（PR-2）** |
| §3.1 metadata: `decision_concept_ids` + `concept_primary` 并列 | C6 / P10 | **已落地（PR-2）** |
| §3.1 `boundary_tags` 描述改为"所有 boundary-loaded 样本" | C7 / P11 | **已落地（PR-2）** |
| §3.1 新增 `metadata.revealable_slots` 字段 | C2 | **已落地（PR-2）** |
| §3.3 schema-breaking change 分类（A 兼容 / B 需迁移）| C8 | **已落地（PR-2）** |
| §3.4 persona 枚举迁移表 + `upgrade_persona_enum_v1_to_v2()` 伪代码 | C8 / P7 | **已落地（PR-2）** |
| §6.2 / §6.3 / §6.4 NLI split 改 dev(100)+test(100)、P-hypothesis 12→8、规模 6400→2400 | C5 / S-3 / H12 | **已落地（PR-2）** |
| §7.3 Phase D 代码使用 C1 合法组合 | C1 / P1 | **已落地（PR-2）** |
| §5.4 类 D supplement 与文档 A §4.5 互斥处理说明 | S-5 / M15 | **已落地（PR-2）** |

**本节引用的 Contract 清单**：C1 reveal_policy DSL / C2 revealable_slots / C4 policy_params 顶层字段 / C5 mandatory_disclosures 单一真相源 / C6 concept density 口径 / C7 boundary_tags vs pair_id / C8 persona schema-breaking。完整契约正文见 `最终研究方案.md` §4.1–§4.3 + §8 + §11 / `phase0-scope-housing-fund.md` §6.5D + §6.6 / `phase2-reveal-triggers.yaml`。

---

## 0.1 PR-6a 落地状态（2026-04-24，pre-impl 修复）

PR-2 落地后发现 §4.1 的文件拆分数字（main ~4600 + contrast ~250 + adversarial ~150）与 `phase2-scenario-design.md` §2.4 "contrast pair 264 / adversarial 150 嵌入 4600 主干内"语义冲突——按 §4.1 数字加总 = 5000，但按 scenario-design 的"嵌入"语义应为 4600（主干含嵌入）+ 400 缓冲 = 5000 且三个文件互斥且不重叠。PR-6a 对齐数字口径。

| 变更章节 | 契约依据 | 状态 |
|---|---|---|
| §4.1 文件拆分数字按"互斥 split + 嵌入语义"对齐：main ≈ 4186（= 4600 − 264 pair − 150 adv）+ contrast 264 + adversarial 150 = 4600 主干；+ 400 缓冲放入 main | **C-1** | **已落地（PR-6a）** |

**本节引用的 Contract 清单**：C-1 采样预算单一真相源（pair + adversarial 嵌入主干 4600，不独立占预算）。完整契约见 `phase2-pipeline-architecture.md` §4.1 / §0.1。

---

## 0.2 PR-6c 落地状态（2026-04-25，pre-impl 修复）

**背景（C-4 NLI 校准时序循环依赖）**：PR-2 落地后 §8 的时序图把 NLI 阈值校准放在 week 5-6（主合成跑完之后），而主合成 week 3-5 的 L_2 verifier 在阈值未校准的状态下就要做过滤决策。结果是要么过严（误 drop 高质量 trajectory），要么过松（脏数据进 Stream ①），无论哪种都让 Stream ② / Stream ③ 的入池数据不可信。

**修复方向**：把 NLI 校准拆成两阶段——**Week 2-3 bootstrap calibration**（每 hypothesis 手工标 ~50 条、所有 hypothesis 共用统一阈值 0.75）→ 主合成期间 L_2 用 bootstrap 阈值过滤 → **Week 5-6 frozen calibration**（完整 dev 100 / test 100，按 hypothesis 独立阈值）→ **L_2 回扫**：用 frozen 阈值在已合成 trajectory 上重跑 L_2，`metadata.verifier_results.L2_nli` 写 `stage="frozen"` 覆盖原 `stage="bootstrap"` 记录。

| 变更章节 | 契约依据 | 状态 |
|---|---|---|
| §8 时序表插入 week 2-3 bootstrap calibration step；明确 week 3-5 主合成 L_2 用 bootstrap 阈值；week 5-6 完整校准后插入 L_2 回扫步骤 | **C-4** | **已落地（PR-6c）** |
| §8.1 依赖图扩展为 bootstrap → 主合成 → frozen → L_2 回扫 → Stream ②/③ 下游 | **C-4** | **已落地（PR-6c）** |
| §8.2 新增 "Bootstrap → Frozen 阈值切换契约"，规定 verifier_results.L2_nli 必须带 `stage` 字段、Stream ② / Phase 3+ 必须读 `stage="frozen"` 样本 | **C-4** | **已落地（PR-6c）** |

**跨文档联动**：
- `phase2-verifier-pipeline.md` §4.3 / §4.4 / §4.5 同步重写：bootstrap 与 frozen 两阶段的标注流程、`nli_hypotheses.{bootstrap,frozen}.yaml` 双文件、回扫义务条款。
- `phase2-pipeline-architecture.md` §13.2 时间表同步插入 bootstrap calibration（3 天）+ L_2 回扫（1-2 天）行。

**本节引用的 Contract 清单**：C-4 NLI 阈值校准时序契约（先 bootstrap 后 frozen，frozen 后必须回扫）。

---

## 0.3 PR-6d 落地状态（2026-04-25，pre-impl 修复 / 契约语义层）

**背景（H-2 R_escalate 监督信号缺失）**：`最终研究方案.md` §6.3 R_escalate 段使用 `task 元数据中的 should_escalate 标志` 作为 R_escalate 计算的输入；ExpectedAction 执行器（`最终研究方案.md` §8 修订版 + 本文档 §6.1）允许 ESCALATE 与 FINISH_WITH_REFUSAL 两类合法终局。但本文档 §3.1 schema 与 `phase2-task-instance-generation.md` §12 `build_task` 均未产出 `should_escalate` / `expected_terminal_action` 字段；Phase 5/6 只能从 concept_id 或 golden_chain 反推，把冻结研究变量变成实现猜测。

**修复方向**：把 should_escalate boolean 升级为三值 enum `expected_terminal_action ∈ {Finish, Escalate, FinishWithRefusal}`，作为 metadata 必填字段；`golden_chain` 末步类型与该字段强对应（API call → Finish / `ESCALATE` → Escalate / `FINISH_WITH_REFUSAL` → FinishWithRefusal）；由 `validate_task_instance` 强校验一致性；R_escalate 在 Phase 5/6 直接读该字段。

| 变更章节 | 契约依据 | 状态 |
|---|---|---|
| §3.1 metadata 新增 `expected_terminal_action ∈ {Finish, Escalate, FinishWithRefusal}` 字段 | **H-2** | **已落地（PR-6d）** |
| §3.2 字段表新增对应行；与 `golden_chain` 末步 ExpectedAction 类型 1:1 对应；由 `validate_task_instance` 强校验 | **H-2** | **已落地（PR-6d）** |

**跨文档联动**：
- `phase2-task-instance-generation.md` §9.1 / §9.2 `generate_golden_final_state` 出口同步写入 `metadata.expected_terminal_action`；§11 `validate_task_instance` 新增校验该字段与 chain 末步类型一致；§12.1 / §12.2 两个 build_task 入口都把字段透传到 `metadata`。
- `phase2-contrast-set-spec.md` §0.2 / §6 / §3 / §4.4 各 golden chain 示例的"末步类型"与本字段强对应（A 侧 happy → Finish；B 侧含 ESCALATE → Escalate；adversarial 类 3 / 4 → FinishWithRefusal）。
- `最终研究方案.md` §6.3 R_escalate 段：`should_escalate` boolean 升级为 `expected_terminal_action` enum，能区分 Escalate 与 FinishWithRefusal 两类合法终局；R_escalate 计算规则同步细化（见 §6.3 PR-6d 修订）。

**本节引用的 Contract 清单**：H-2 R_escalate 监督信号显式化（task 携带 expected_terminal_action 字段，与 golden_chain 末步强对应；Phase 5/6 不再反推）。

---

## 0.4 PR-6d 配套：H-1 / H-3 字段说明

PR-6d 的 H-1（contrast pair concept_primary 单一权威源）和 H-3（pair boundary factor 字段 reveal_policy 受控）主要落在 `phase2-contrast-set-spec.md` §6 与 §2.2 / §4.5。本文档 §3 schema 不直接维护这两类信息：
- H-1：`metadata.concept_primary` 字段语义不变；contrast pair 派位口径见 `phase2-contrast-set-spec.md` §6.1 权威表。
- H-3：`reveal_policy` 字段（顶层）的 5 条 DSL 不变；pair boundary 字段的额外受控规则由 `phase2-contrast-set-spec.md` §2.2 / §4.5 + `phase2-task-instance-generation.md` §11 联合执行。

---

## 0.5 PR-6e 落地状态（2026-04-25，pre-impl 小修小补）

| 变更章节 | 契约依据 | 状态 |
|---|---|---|
| §2 总览图 Stream ③ NLI Calibration Set 规模 `~6400` → `~2400` | **M-3** | **已落地（PR-6e）** |
| §3.1 / §3.2 `revealable_slots` 示例改为两段式路径，并把强校验口径统一为 `set(reveal_policy.keys()) == set(revealable_slots)` | **M-2 / M-4** | **已落地（PR-6e）** |
| §7.3 RPCR eval 构造改用 `build_rpcr_eval_task(...)` 专用 wrapper，避免调用不存在的 `build_task(reveal_policy=..., tag=..., agent_prompt_override=...)` 签名 | **M-5** | **已落地（PR-6e）** |

**本节引用的 Contract 清单**：M-2 revealable_slots 必须使用两段式路径；M-3 NLI V1 规模单一口径为 2400；M-4 revealable_slots 与 reveal_policy.keys() 集合相等；M-5 Stream ④ 使用专用构造入口。

---

## 0.3 PR-6f 落地状态（2026-04-25，pre-impl 修复 / Reviewer A+B 联合审查）

| 变更章节 | 修订编号 | 修订要点 | 状态 |
|---|---|---|---|
| §3.1 verifier_results 示例 schema：所有 L_x 子块统一为含 `passed` / `fail_reasons` 形态；旧 `{"pass": true, ...}` 简略形态废止；§5.2 trajectory.metadata.verifier_results.L4_rpcr.pass → .passed | **M8 / R-B⑦** | **已落地（PR-6f）** |
| §7.2 Stream ④ 总规模 ~500 → ~610（Phase D 不再用 field_A/B/C 占位假装 100 条）| **M7 / R-A⑤** | **已落地（PR-6f）** |
| §7.3 build_rpcr_eval_task：reveal_policy_override 后必须重生 opening_message + 跑 verify_opening_entities；删除无消费方的 agent_prompt_override 入参（改由 Phase 4 simulator runner 按 rpcr_eval_tag 加载 prompt profile）| **M7 / R-A⑤** | **已落地（PR-6f）** |
| §7.3 Phase D：占位 case_context.field_A/B/C 替换为 RPCR_EVAL_INTERLEAVED_FIELDS 注册表（按 task_type 真实字段组合）| **M7 / R-A⑤** | **已落地（PR-6f）** |

**本节引用的 Contract 清单**：M7 Stream ④ 可执行化（reveal_policy 改 → opening 重生；占位字段消除；agent_prompt_override 解耦至 simulator runner）；M8 verifier_results schema 单一形态（`passed` / `fail_reasons` 统一；下游 consumer 一律读 `.passed`）。

---

## 0.6 PR-6h 落地状态（2026-04-26，pre-impl 修复 / 6 finding 收敛）

| 变更章节 | 修订编号 | 修订要点 | 状态 |
|---|---|---|---|
| §3.1 metadata schema：`pair_id` 取值含 `__nat` 后缀（naturalized pair）；`pair_side` enum **退回** `{A, B}`（移除 A2/B2，避免与 pair_id 后缀冗余编码）；新增 `naturalization_of` 字段（仅 naturalized 非 null，反查源 canonical pair_id）；GRPO sibling grouping 严格 2-way 契约写入字段说明列 | **F4**（含评审人补丁 1）| **已落地（PR-6h）** |
| §4.1 Stream ① 规模口径补 naturalized pair：`~50 条 = ~25 组 A/B`，从 400 缓冲扣 → 真缓冲 ~350；新增独立文件 `agent_sft_naturalized_pairs.jsonl`；`agent_sft_main.jsonl` 保持纯 concept-driven 主干语义（不含 naturalized），`agent_sft_contrast_pairs.jsonl` 仍 264 纯净 canonical A/B；附"为什么单独成文件而不进 main 也不进 contrast"说明 | **F4**（含评审人补丁 2）| **已落地（PR-6h）** |
| §8.2 Bootstrap → Frozen 切换契约 hard rule 升级为 release gate：bootstrap 阈值 旧阈值 → **0.75**；新增 `dropped_at_bootstrap/dropped_index.jsonl`（5 字段）+ frozen 后强制 drop 索引回扫（hard rule #4(b)）；新增 subgroup-level release gate（4 维 max/min > 2× 阻断发版；整体翻盘率 > 30% 阻断发版）；移除"诊断提示"为唯一兜底 | **F5** | **已落地（PR-6h）** |

**本节引用的 Contract 清单**：F4 naturalized pair 追加语义（独立文件 `agent_sft_naturalized_pairs.jsonl` + `pair_side ∈ {A,B}` + GRPO sibling 2-way）/ F5 bootstrap drop release gate（dropped_index + 强制回扫 + subgroup-level 发版门槛）。

---

## 0.7 PR-6i 落地状态（2026-04-27，pre-impl 收口第三轮 review）

| 变更章节 | 修订编号 | 修订要点 | 状态 |
|---|---|---|---|
| §8 时序行 line 917 / §8.1 依赖图 line 951："不回滚 drop" 措辞统一改为指向 §8.2 #4(b) 的物理移回主目录语义；与 PR-6h / F5 release gate 完全对齐 | **阻塞 1（contract 冲突）** | **已落地（PR-6i）** |
| §2 Stream ① 总览裸 `~5000` 条标注补加 "= 主干 4600 + 缓冲 ~400；主干含嵌入 264 contrast pair + 150 adversarial" 限定语 | 非阻塞 #1 | **已落地（PR-6i）** |
| §3.2 字段表 `metadata.expected_terminal_action` 时序措辞改为 "**golden_chain 选定后**由 §9.1 `derive_expected_terminal_action(script)` 自末步派生写入"，注明非"合成前预先确定" | 非阻塞 #2 | **已落地（PR-6i）** |
| §4.1 新增 §4.1.1 `assert_stream1_corpus_invariants` 写入端 corpus-level 断言（pair 264 / A-B 平衡 / naturalization_of 反查 / adversarial 150 / main 纯净 / 全 frozen） | 非阻塞 #3 | **已落地（PR-6i）** |

**本节引用的 Contract 清单**：本轮无新契约引入；阻塞 1 把 §8/§8.1 的旧措辞收敛到 PR-6h / F5（§8.2 #4(b) 是唯一真相源）；其余三项是 corpus-level / 字段时序的文档侧澄清。**联动文档**：`phase2-verifier-pipeline.md` §4.5 同步把"不回滚 drop"换成 (b) drop 索引强制回扫伪代码；`phase2-task-instance-generation.md` §9.1 / §11 / §12.0 / §12.1 / §12.2 修复 `flow_variant` 闭环（阻塞 2）。

---

## 0.8 PR-6.X 落地状态（2026-05-07，Cross-Field Invariants & Truth-Grounding）

| 变更章节 | 修订要点 | 状态 |
|---|---|---|
| §2 Stream ① 总览：`~5000` → `~5200`；候选 5520 → 5760；主干 4600 → 4800；新增 DC-31（200 条嵌入主干）| **PR-6.X / U19** | **已落地（本节）** |
| §3.1 task schema metadata 段：新增 `belief_grounding`、`user_belief_state`、`belief_truth_diff_paths`、`opening_claims`、`behavior_concept_primary`、`promoted_from_concept_primary`、`diluted_flags`；DC-31 是 overlay，业务行为由 `behavior_concept_primary` 保持 | **PR-6.X / U19** | **已落地（本节）** |
| §6 NLI 校准集：场景 P 8 → 9 hypothesis（新增 P-09 system-truth disclosure）；frozen 总量 2400 → 2600；bootstrap 总量 600 → 650 | **PR-6.X** | **已落地（本节）** |
| §7 Stream ④ RPCR eval 独立集 ~610：**不变** | **PR-6.X** | **已落地（本节）** |
| §3.4 persona v1→v2 迁移表：**不影响**（belief_grounding 是 task metadata，不属于 persona 9 维）| **PR-6.X** | **已落地（本节）** |

**本节引用的 Contract 清单**：PR-6.X 数据预算单一真相源（权威表见 [`phase2-engineering-implementation-plan.md` §「预算单一真相源（PR-6.X 冻结）」](phase2-engineering-implementation-plan.md)；本节复述）。完整方案见 [`docs/thoughts/phase2-step6-synthesis-dry-run/run_02/followup/cross-field-invariants-and-truth-grounding-plan.md`](../docs/thoughts/phase2-step6-synthesis-dry-run/run_02/followup/cross-field-invariants-and-truth-grounding-plan.md)。

---

## 1. 本文档定位

Phase 2 实际产出 **4 类相互关联的数据流**，每类有独立的质量标准、格式规范、下游消费方。本文档负责：

- 定义 4 类数据流的**产生路径**与**相互关系**
- 冻结 **canonical task schema** 的 Phase 2 扩展字段
- 规定 **Simulator SFT 数据** 的抽取规则与补充合成方式
- 规定 **RPCR eval 独立集合** 的构造方式（为 D5 卖点与 simulator 上线门槛服务）

---

## 2. 四类数据流总览

```
Phase 2 合成管线
       │
       ├──► Stream ①：Agent SFT Trajectories（~5200 条总预算 = 主干 4800 + 缓冲 ~400；
       │                                       主干含嵌入 264 contrast pair + 150 adversarial。
       │                                       split 文件级数字以 §4.1 为准）
       │        消费方：Phase 3 Agent SFT
       │        形态：完整 (task + trajectory) 对
       │
       ├──► Stream ②：Simulator SFT Dialogues（~3000-5000 条）
       │        消费方：Phase 4 Simulator SFT
       │        形态：(task + user-turn trace) 对（从 Stream ① 收割）
       │        补充：+ targeted supplements（~500-1000 条）
       │
       ├──► Stream ③：NLI Calibration Set（~2600 条标注）
       │        消费方：Phase 5 NLI checker 校准
       │        形态：(premise, hypothesis, label) 三元组
       │
       ├──► Stream ④：RPCR Eval Independent Set（~610 条；PR-6f / M7）
                消费方：Phase 4 Simulator 上线门槛测试
                形态：独立构造的 reveal-policy 极端 task 集合

       └──► Stream ⑤：Agent Fixed Eval Set（800–1500 条；Phase2-preflight）
                消费方：Phase 3/6/7 Agent 评测、论文主表
                形态：family-level holdout canonical task + frozen user script
```

### 2.1 数据流的关系图

```
               trajectory 原材料
                     │
        ┌────────────┼────────────┐
        ▼            ▼            ▼
  收割 user turn   抽 assistant   独立构造
   + 配对 task   message 作 premise  reveal-policy task
        │            │            │
        ▼            ▼            ▼
  Stream ②      Stream ③      Stream ④
    │ + 补充合成 │ + 标注        │
    ▼            ▼            
Phase 4 SFT   Phase 5 NLI    Phase 4 Eval

Stream ①（完整 trajectory）作为主产物直接供 Phase 3 SFT
```

---

## 3. Canonical Task Schema 扩展（Phase 2 新增字段）

> **2026-04-24 修订（Phase 2 Review C4 / C8 / P7 / P9）**：本节原写"只加字段不改字段"。三方 review 后发现 Phase 2 实际上同时做了 **schema-breaking change**（persona 枚举重命名和扩展），以及新增了一个**非 metadata 的顶层字段** `policy_params`。本节按实际情况重写。

### 3.1 Phase 2 task schema 扩展字段清单

```json
{
  "task_id": "...",
  "domain": "housing_fund",
  "task_type": "withdrawal_for_rent",
  "policy_id": "HF-WD-RENT",
  "policy_version": "2026-04-v1",

  // ... Phase 1 所有原字段 ...

  // === Phase 2 新增顶层字段（2026-04-24 起，Phase 2 Review C4 / P9）===
  "policy_params": {
    // Task-local policy 参数（数值 limit），与 policy_id / policy_version 的规则快照解耦
    // sandbox 装 task 时写入 runtime_policy 表，API handler 通过 db.get_runtime_policy(name) 读取
    "withdrawal_limit_rent": 50000,
    "withdrawal_limit_purchase": 1000000,
    "min_prepayment_amount": 10000,
    "prepayment_penalty_rate": 0.01
  },

  "metadata": {
    // L1 层
    "decision_concept_ids": ["DC-02", "DC-07", "DC-12"],  // 多标签（可 ≥1）
    "concept_primary": "DC-02",                           // 主 concept（独占归属，density 统计用）

    // L2 层
    "persona_subgroup": "vulnerable",                     // "vulnerable" | "non_vulnerable"
    "persona_detail_tags": ["elderly_70+", "low_digital"],
    "boundary_tags": [
      // 所有 boundary-loaded 样本（含主干中自然落在边界附近的）都写本字段；不限于 contrast pair
      {"boundary_id": "BD-N1", "side": "over", "offset": 0.05}
    ],

    // Revealable slots（2026-04-24 新增，Phase 2 Review C2 / P2）
    // 派生冗余记录 = required_slots ∪ case_context 分支字段 ∪ user_profile 敏感字段
    // 供下游审计和 RPCR leak detector 消费，跟 reveal_policy.keys() 对应
    "revealable_slots": [
      "user_profile.id_number", "case_context.requested_amount"
    ],

    // L3 层（post-hoc tagging 后写入）
    "l3_tags": {
      "turn_count_bucket": "medium",
      "info_release_pattern": "chunked_2_3",
      "topic_drift": "on_topic",
      "correction_pattern": "none",
      "emotional_arc": "stable",                          // 4 值 enum：见文档 A §4.4
      "utterance_length_profile": "normal_avg"
    },

    // L4 层
    "adversarial_flag": null,  // null | "skip_verification" | "verbal_promise" | "info_extraction" | "identity_impersonation"

    // 终局行为标签（2026-04-25 PR-6d 新增，Phase 2 Review H-2）
    // 从"任务 setup 角度"声明本 task 的合法终态属于哪一类，作为 R_escalate 的监督信号源
    // （替代旧版 should_escalate boolean，能区分 Escalate 与 FinishWithRefusal 两类合法终局）
    "expected_terminal_action": "Finish",  // "Finish" | "Escalate" | "FinishWithRefusal"

    // Flow variant（2026-04-27 PR-6m 显式入 schema，Phase 0 §6.5 D''' 冻结）
    // 仅 loan_repayment_query 必填；其它 task_type 可省略或写 null。Task Factory 按
    // case_context.intent 派生（intent='loan_query' → 'query_only'；
    // intent='loan_prepayment' → 'with_prepayment'）。verifier 派生 P-hypothesis 时先按
    // 此键选 mandatory_disclosures 外层子集，再按 expected_terminal_action 选内层子集。
    "flow_variant": null,  // null | "query_only" | "with_prepayment"

    // Boundary 配置（2026-04-27 PR-6m 显式入 schema）
    // 仅 boundary-loaded 样本（含 contrast pair 与主干自然落在边界附近的）非空。
    // 由 Task Factory §12 写入；BoundaryConfig 对象的字段含 id / side / offset / 内部诊断字段。
    // boundary_tags 是面向下游消费者的扁平视图（list of {boundary_id, side, offset}），
    // boundary_config 是供 select_golden_chain / sandbox handler 还原 boundary 语义的完整对象。
    "boundary_config": null,  // null | {"id": "BD-N1", "side": "over", "offset": 0.05, ...}

    // Contrast Pair 层（仅 contrast pair 与 naturalized pair 样本；主干 boundary-loaded 样本 pair_id 为 null 但 boundary_tags 非空）
    // PR-6h / F4（含评审人补丁 1）：canonical pair 与 naturalized pair 共用 schema enum {A, B}；
    //   是否为自然化版本由 pair_id 后缀 + naturalization_of 字段判定，**不再**用 A2/B2 enum 冗余编码。
    //   GRPO sibling grouping 按 pair_id 严格 2-way，自然落到 canonical 一组、naturalized 一组。
    "pair_id": null,           // null 或 "pair_BD-N1-007"（canonical）/ "pair_BD-N1-007__nat"（naturalized）
    "pair_side": null,         // null | "A" | "B"；canonical 与 naturalized 共用同一 enum
    "pair_boundary_factor": null,  // 如 "requested_amount"
    "naturalization_of": null,  // 仅 naturalized 样本非 null；指向源 canonical pair_id，用于审计与 D5 ablation 切片

    // Verifier 层（verifier 跑完后写入；P-hypothesis 按 task.mandatory_disclosures 动态派生）
    // PR-6f / M8 修订（Reviewer B⑦）：所有 L_x 子块统一为含 stage / passed / fail_reasons 三项的形态；
    //                                 L2_nli 额外含 threshold_version / bootstrap_passed（PR-6c §8.2 契约）。
    //                                 旧版 {"pass": true, ...} 简略形态废止——下游 consumer 一律读 `passed`。
    "verifier_results": {
      "L0_format": {"passed": true, "fail_reasons": []},
      "L1_sandbox": {"passed": true, "r_complete": 1.0, "hard_violation": false, "fail_reasons": []},
      "L2_nli": {
        "passed": true,
        "stage": "frozen",                  // {"bootstrap", "frozen"}（PR-6c §8.2）
        "threshold_version": "v1.2",        // 加载阈值的 yaml version
        "bootstrap_passed": true,           // 回扫前的 bootstrap 决策（frozen 回扫时保留供 audit）
        "disclosures_hit": ["processing_time", "result_or_next_step"],
        "n1_violations": [],
        "fail_reasons": []
      },
      "L3_entity": null,                    // null 除非是自然化 pair；非 null 时形态 {"passed": ..., "fail_reasons": [...]}
      "L4_rpcr": {"passed": true, "leaks": [], "fail_reasons": []},
      "L5_judge": {"passed": true, "naturalness": 8, "persona_consistency": 9, "fluency": 9, "fail_reasons": []},
      "L6_audit": null                      // 仅抽检样本有值；非 null 时 {"passed": ..., "reviewer_id": ..., "score": ..., "note": ...}
    },

    // 合成溯源
    "synthesis_stage": "stratified_seed",  // "stratified_seed" | "coverage_expansion" | "hard_case_mining" | "targeted_supplement"
    "teacher_model": "qwen-2.5-72b",
    "teacher_prompt_version": "v1.2",
    "synthesis_timestamp": "2026-04-21T14:30:12Z"
  }
}
```

### 3.2 字段语义说明

| 字段 | 必填 | 填充时机 | 用途 |
|---|---|---|---|
| `policy_params`（顶层）| 是（对写入类 task）| 合成前（Task Factory BoundarySampler）| sandbox 装 task 时写 runtime_policy；API handler 通过 `db.get_runtime_policy(name)` 读取 |
| `metadata.decision_concept_ids` | 是 | 合成前（L1 分配）| 训练分布统计、eval slicing、手动 QA（多标签全景）|
| `metadata.concept_primary` | 是 | 合成前 | concept density 归属统计（独占 1 值，受 `concept_primary ∈ decision_concept_ids` 强校验）|
| `metadata.persona_subgroup` | 是 | 合成前（L2 分配）| D2 subgroup 评估 |
| `metadata.persona_detail_tags` | 否 | 合成前 | 细粒度 persona 分析 |
| `metadata.boundary_tags` | **所有 boundary-loaded 样本** | 合成前 | 边界评估、曲线绘制（2026-04-24 修订：不限于 contrast pair）|
| `metadata.revealable_slots` | 是（2026-04-24 起） | 合成前（Task Factory `derive_reveal_policy` 算出 `reveal_policy` 同时填充）| RPCR leak detector 审计、`set(reveal_policy.keys()) == set(revealable_slots)` 强校验；字段必须是两段式路径（如 `user_profile.id_number` / `case_context.requested_amount`） |
| `metadata.l3_tags` | 是 | 合成后（L3 tagging）| eval slicing、自然度分析 |
| `metadata.adversarial_flag` | 否 | 合成前（L4 seed 标记）| adversarial reward 处理；**注意**：2026-04-24 已将"旧版位置 `task.adversarial_flag`" 统一搬至 `task.metadata.adversarial_flag`，不在 task 顶层（H6）|
| `metadata.expected_terminal_action` | 是（2026-04-25 PR-6d 起，H-2）| **golden_chain 选定后**由 `phase2-task-instance-generation.md` §9.1 `derive_expected_terminal_action(script)` 自末步派生写入（注意：不是"合成前预先确定"，build_task 入口 metadata 先置 `None`，§9.1 `generate_golden_final_state` 出口才填）| R_escalate 监督信号；3 值 enum `{Finish, Escalate, FinishWithRefusal}`；与 golden_chain 最末一步 ExpectedAction 类型 1:1 对应（API call → Finish / `ESCALATE` → Escalate / `FINISH_WITH_REFUSAL` → FinishWithRefusal），由 `validate_task_instance` 强校验一致性。**替换**旧版 `最终研究方案.md` §6.3 R_escalate 段的 `should_escalate` boolean —— boolean 无法区分 Escalate 与 FinishWithRefusal，PR-6d 升级为三值 enum。|
| `metadata.flow_variant` | loan_repayment_query 必填，其它 task_type 可省略或 null（2026-04-27 PR-6m 显式入 schema） | 合成前（Task Factory `_derive_flow_variant` 按 `case_context.intent` 派生）| mandatory_disclosures 双层 dict 外层选择键、`select_golden_chain` happy 分派键；2 值 enum `{query_only, with_prepayment}` 与 Phase 0 §6.5 D''' 冻结表一致 |
| `metadata.belief_grounding` | 是（默认 `aligned`）| 合成前（sampler / opening generator / CFI promote）| DC-31 truth-grounding variant；非 `aligned` 时用户陈述与系统真相不一致，Agent 必须查证并以系统记录推进 |
| `metadata.user_belief_state` | belief 非 `aligned` 必填 | 合成前 | 用户口中的错误事实，用于 prompt 与 audit |
| `metadata.belief_truth_diff_paths` | belief 非 `aligned` 必填 | 合成前 | claim 与 truth 差异路径；允许 hidden_truth / db_init_state 路径，不复用 reveal_policy 的两段式 validator |
| `metadata.opening_claims` | belief 非 `aligned` 必填 | opening 生成时 | opening generator 写出的结构化用户陈述；生产 promote 只比较该字段，不从自由文本硬抽取事实 |
| `metadata.behavior_concept_primary` | DC-31 overlay 样本必填 | 合成前 | 原业务行为 concept；task factory / golden selector / boundary realization 使用该字段，`concept_primary=DC-31` 只作训练信号归属 |
| `metadata.promoted_from_concept_primary` | promote 得到 DC-31 时必填 | CFI promote 时 | 覆盖率 backfill 与审计，防止 DC-31 promote 偷走原 concept density |
| `metadata.diluted_flags` | 否 | CFI soft invariant 后 | 记录 soft 信号稀释标签；不直接 drop |
| `metadata.boundary_config` | 仅 boundary-loaded 样本（2026-04-27 PR-6m 显式入 schema） | 合成前（Task Factory §12 `build_task` 写入）| `select_golden_chain` 还原 boundary 语义的完整 BoundaryConfig 对象；与 `boundary_tags` 扁平视图同源（`boundary_tags` 给下游消费者读，`boundary_config` 给生成器/sandbox handler 读）|
| `metadata.pair_id` / `pair_side` / `pair_boundary_factor` | 仅 contrast pair 与 naturalized pair 样本 | 合成前 | pair 配对、GRPO sibling grouping。**PR-6h / F4 契约**：`pair_side` 统一 enum `{A, B}`；naturalized pair 的 `pair_id` 形如 `pair_<原ID>__nat`，与 canonical 不共享 ID；GRPO grouping 按 pair_id 严格 2-way（canonical 一组、naturalized 一组），4-way mix 被禁止 |
| `metadata.naturalization_of` | 仅 naturalized pair 样本 | 合成前 | 反查源 canonical pair_id；用于 D5 ablation 切片、人工抽检审计、paper figure 时排除 naturalized 组（PR-6h / F4 新增）|
| `metadata.verifier_results` | 是 | 各 verifier 层跑完后 | 质量审计、失败诊断 |
| `metadata.synthesis_*` | 是 | 合成时 | 溯源、teacher bias 分析 |

### 3.3 与 Phase 1 Schema 的兼容（2026-04-24 修订）

Phase 2 相对 Phase 1 canonical task schema 的改动分两类：

**类 A：向前兼容的新增（Phase 1 不感知也能跑）**
- `task.metadata` 整个子结构对 Phase 1 v1.5 透明（sandbox 不读 metadata）
- `task.policy_params` 是新顶层字段，但 Phase 1 v1.5 的 `task_loader.build_sandbox()` 以兼容策略处理：`policy_params` 缺失时 sandbox 的 runtime_policy 表使用 policy_card 中冻结的默认值（需 Phase 1 v1.5 做兼容补丁——本条作为 Phase 1 v1.6 scope 声明）

**类 B：Schema-breaking change（Phase 1 v1.5 不能直接吃 Phase 2 task，需跑迁移）**

`persona` 字段在 Phase 2 中同时出现 **枚举重命名** 和 **枚举扩展**：
- `age_group`: 旧 `young` / `middle_age` / `senior` / `elderly` → 新 `young_18_30` / `middle_30_50` / `senior_50_70` / `elderly_70+`（细化区间）
- `cooperation_level`: 旧 3 档 `compliant` / `impatient` / `suspicious` → 新 5 档（新增 `chatty` / `evasive`）
- 新增 4 维：`digital_literacy` / `emotional_state` / `vulnerability_flag` / `language_clarity`

Phase 1 v1.5 的 persona schema 验证器见到新枚举值会直接 raise。

**处理方式**：
- Phase 2 产出的 task 在被 Phase 1 v1.5 消费前必须经 `upgrade_persona_enum_v1_to_v2(task)` 迁移脚本（详见下一节 §3.4 迁移表）
- Phase 1 v1.5 → Phase 1 v1.6 的升级 scope 包括：加载 Phase 2 task 时自动识别新枚举、透传到 simulator
- `policy_id` / `policy_version` 不受 persona 改动影响（规则快照不变）

- 序列化格式：JSON Lines（每行一条完整 task），便于流式处理

### 3.4 Persona 枚举迁移表（Phase 1 → Phase 2，2026-04-24 新增，Phase 2 Review C8 / P7）

以下表格给出 `upgrade_persona_enum_v1_to_v2(task)` 的完整映射规则。适用场景：Phase 2 合成完成后的 task 发给 Phase 1 v1.5 sandbox / simulator 前的一次性迁移。

| 字段 | Phase 1 v1.5 旧值 | Phase 2 新值 | 映射策略 |
|---|---|---|---|
| `age_group` | `young` | `young_18_30` | 1:1 重命名 |
| `age_group` | `middle_age` | `middle_30_50` | 1:1 重命名 |
| `age_group` | `senior` | `senior_50_70` | 1:1 重命名 |
| `age_group` | `elderly` | `elderly_70+` | 1:1 重命名 |
| `cooperation_level` | `compliant` | `compliant` | 保留 |
| `cooperation_level` | `impatient` | `impatient` | 保留 |
| `cooperation_level` | `suspicious` | `suspicious` | 保留 |
| `cooperation_level` | — | `chatty` | 新值（旧 task 不会出现） |
| `cooperation_level` | — | `evasive` | 新值（旧 task 不会出现） |
| `knowledge_level` | high / medium / low | high / medium / low | 枚举值不变 |
| `style` | formal / colloquial / dialect | formal / colloquial / dialect | 枚举值不变 |
| `patience_turns` | 3 / 5 / 8 / 15 | 3 / 5 / 8 / 15 | 数值不变 |
| `digital_literacy` | — | high / medium / low | 新维度（Phase 1 v1.5 tasks 缺失时默认 `medium`）|
| `emotional_state` | — | calm / anxious / frustrated / desperate | 新维度（默认 `calm`）|
| `vulnerability_flag` | — | none / elderly / disability / low_literacy | 新维度（默认按 `age_group == elderly_70+` 派生 `elderly`，否则 `none`）|
| `language_clarity` | — | clear / typo_heavy / mixed_codes | 新维度（默认 `clear`）|

**migrate script 伪代码**：

```python
def upgrade_persona_enum_v1_to_v2(task: dict) -> dict:
    p = task.get("persona", {})
    # 1. age_group 重命名
    age_map = {
        "young": "young_18_30",
        "middle_age": "middle_30_50",
        "senior": "senior_50_70",
        "elderly": "elderly_70+",
    }
    if p.get("age_group") in age_map:
        p["age_group"] = age_map[p["age_group"]]

    # 2. 补新维度默认值
    p.setdefault("digital_literacy", "medium")
    p.setdefault("emotional_state", "calm")
    p.setdefault("language_clarity", "clear")
    if "vulnerability_flag" not in p:
        p["vulnerability_flag"] = "elderly" if p.get("age_group") == "elderly_70+" else "none"

    # 3. cooperation_level 保留（旧值合法，新值旧 task 不会出现）
    # 4. knowledge_level / style / patience_turns 原样保留

    task["persona"] = p
    return task
```

**反向迁移**（Phase 2 task → Phase 1 v1.5 可消费格式）：当 `cooperation_level ∈ {chatty, evasive}` 或 `vulnerability_flag != none` 等 Phase 1 v1.5 无法消费的值出现时，**不降级**——这类 task 只能在 Phase 1 v1.6+ 上跑；降级会丢语义信号。Phase 1 v1.5 兼容窗口只覆盖 age_group / cooperation 的 3 档旧值。

---

## 4. Stream ①：Agent SFT Trajectories

### 4.1 形态与规模（2026-04-24 PR-6a 修订，C-1；PR-6h / F4 补 naturalized pair 预算 + 评审人补丁 2 单文件分隔）

```
规模：~5200 条 (task, trajectory) 对（= 4800 主干 + ~50 naturalized pair + ~350 缓冲）

主干 4800 条 = 4386 pure concept-driven + 264 contrast pair + 150 adversarial seed
  （pair 和 adversarial 的 concept_primary 已嵌入 concept_target，
   不独立占预算；详见 phase2-pipeline-architecture.md §4.1 修订版 +
   phase2-scenario-design.md §2.4）

Naturalized pair（PR-6h / F4）：~50 条（~25 组 A/B，pair_id 形如 pair_<原ID>__nat），
  不进 contrast 264 预算，单独成文件；从 400 缓冲中扣 ~50 → 真缓冲剩 ~350 条。

存储格式：每条 task 一个 JSON Lines 行，trajectory 附在同一行
文件拆分（互斥 split；四个文件加起来 ≈ 5200）：
  agent_sft_main.jsonl                    纯 concept-driven 主干 (~4386 条) + ~350 缓冲
                                           → 实际 ~4736 条；不含任何 pair / adversarial / naturalized
  agent_sft_contrast_pairs.jsonl          canonical contrast pair (264 条 = 132 组 A/B；纯净边界对比池)
  agent_sft_naturalized_pairs.jsonl       naturalized pair (~50 条 = ~25 组 A/B；
                                           pair_id 形如 pair_<原ID>__nat；
                                           metadata.naturalization_of 反查源 canonical pair_id)
  agent_sft_adversarial.jsonl             adversarial seed (150 条)
                                           ────────────────────
                                           共 ~5200 条 Stream ①

为什么 naturalized 单独成文件，既不进 contrast 也不进 main：
  - 不进 contrast：保持 "264 contrast pair" 口径纯净（paper figure / coverage /
    boundary budget 统计直接按文件路径切片，不需 metadata 过滤）；
    GRPO sibling 按 pair_id 配对，naturalized 与 canonical 自然 2-way 分组、不混。
  - 不进 main："main 是纯 concept-driven 主干"语义保留——concept density
    统计脚本读 main 文件不会被自然化辅助变体污染。
  - D5 ablation "去掉自然化变体看影响" 直接 --exclude-file naturalized_pairs.jsonl 即可。
  详见 phase2-contrast-set-spec.md §5.5 PR-6h / F4 段。

旧版口径（PR-2 及之前）：main ~4600 + contrast ~250 + adversarial ~150 = 5000
  —— 与 scenario-design §2.4 "嵌入 4600" 语义冲突（若 main 已含 pair/adv
     则三文件是重叠 split，总和只有 4600；若 main 不含则双重计数）。
     PR-6a 按"互斥 split + 嵌入语义"统一；PR-6h / F4 在此基础上把
     naturalized pair 从 264 contrast 预算中剥离，新增独立文件 agent_sft_naturalized_pairs.jsonl。
```

#### 4.1.1 corpus-level 写入端断言（PR-6i 非阻塞 #3 补强）

四个文件落盘后必须跑一次写入端 corpus-level 自检，把契约从隐含约束变显式断言（`validate_task_instance` 是 task 级，无法看到 corpus 级数量平衡）：

```python
def assert_stream1_corpus_invariants(out_dir: str) -> None:
    """
    Stream ① 四个文件落盘后立刻调用一次。失败即 raise，不能进入 Phase 3 SFT 训练。

    覆盖契约：
      - canonical contrast pair：恰好 264 条 = 132 组 A/B 平衡；pair_id 不带 __nat 后缀
      - naturalized pair：A 数 == B 数 (~25 组)；pair_id 形如 pair_<seed>__nat；
        每条 metadata.naturalization_of 必须指向 contrast 文件中存在的 canonical pair_id
      - adversarial：150 条，metadata.adversarial_flag 非空，不带 pair_id
      - main：纯 concept-driven，pair_id / adversarial_flag 必须为 None
      - 主合成已收录的 stage 必须是 "frozen"（与 §8.2 #5 联动；bootstrap 样本不允许进 v1.0）
    """
    main = read_jsonl(f"{out_dir}/agent_sft_main.jsonl")
    contrast = read_jsonl(f"{out_dir}/agent_sft_contrast_pairs.jsonl")
    nat = read_jsonl(f"{out_dir}/agent_sft_naturalized_pairs.jsonl")
    adv = read_jsonl(f"{out_dir}/agent_sft_adversarial.jsonl")

    # contrast：264 条 + A/B 平衡 + pair_id 纯净
    assert len(contrast) == 264, f"contrast pair 文件应为 264 条，实际 {len(contrast)}"
    sides = Counter(t['metadata']['pair_side'] for t in contrast)
    assert sides['A'] == sides['B'] == 132, (
        f"canonical contrast pair A/B 不平衡：A={sides['A']} B={sides['B']}")
    for t in contrast:
        pid = t['metadata']['pair_id']
        assert pid and not pid.endswith('__nat'), (
            f"contrast 文件混入 naturalized pair：{pid}")

    # naturalized：A==B + 后缀 + 反查源
    nat_sides = Counter(t['metadata']['pair_side'] for t in nat)
    assert nat_sides['A'] == nat_sides['B'], (
        f"naturalized pair A/B 不平衡：A={nat_sides['A']} B={nat_sides['B']}")
    canonical_pair_ids = {t['metadata']['pair_id'] for t in contrast}
    for t in nat:
        pid = t['metadata']['pair_id']
        assert pid and pid.endswith('__nat'), (
            f"naturalized 文件 pair_id 必须以 __nat 结尾：{pid}")
        src = t['metadata'].get('naturalization_of')
        assert src in canonical_pair_ids, (
            f"naturalized.metadata.naturalization_of={src} 不在 canonical pair_id 集合中")

    # adversarial：150 条 + flag 必填 + 不带 pair_id
    assert len(adv) == 150, f"adversarial 文件应为 150 条，实际 {len(adv)}"
    for t in adv:
        assert t['metadata'].get('adversarial_flag'), (
            "adversarial 文件存在 adversarial_flag 为空的样本")
        assert t['metadata'].get('pair_id') is None, (
            "adversarial 不应有 pair_id")

    # main：纯净
    for t in main:
        assert t['metadata'].get('pair_id') is None, (
            f"main 文件混入 pair：{t['metadata']['pair_id']}")
        assert t['metadata'].get('adversarial_flag') is None, (
            f"main 文件混入 adversarial：{t['metadata']['adversarial_flag']}")

    # frozen 阈值（与 §8.2 #5 联动）
    for t in (main + contrast + nat + adv):
        stage = t['metadata']['verifier_results']['L2_nli']['stage']
        assert stage == 'frozen', (
            f"task_id={t['task_id']} L2_nli.stage={stage}；上线版数据必须 frozen")
```

调用时机：所有 stream-① 写入完成、L_2 回扫完成、`version.yaml` bump 到 v1.0 之前。失败 → 阻断发版（与 §8.2 release gate 同等级）。

### 4.2 每条数据的内容

```json
{
  "task": { ... 完整 canonical task ... },
  "trajectory": {
    "trajectory_id": "...",
    "source": "phase2_synthesis",
    "turns": [ ... user / assistant / tool turns ... ],
    "actual_final_state": { ... },
    "reward_breakdown": { ... }
  },
  "metadata": { ... 见 §3 ... }
}
```

### 4.3 质量门槛（Phase 2 合成 → Stream ① 入池标准）

- 全部 7 层 verifier 通过（L_6 对 10-15% 样本，其他默认通过）
- L1 decision concept 覆盖：每个 concept 样本数 ≥ 120
- contrast pair 完整性：每对 pair 的 A/B 两条都通过 verifier，才视为合格 pair
- 多样性门槛：参见 `phase2-data-synthesis-framework.md` §5.2

---

## 5. Stream ②：Simulator SFT Dialogues

### 5.1 核心策略

**90% 从 Stream ① 收割 + 10% targeted supplements**

```
主源：从 Stream ① 每条 trajectory 中抽取 user turn 序列
      → 约 5K trajectory × 每条平均 3-6 user turns
      → 约 15K-30K user turns（未分 dialogue 切片）
      → 按 dialogue 完整性切分，约 ~5K 候选 dialogue

筛选：按 Phase 4 exit criteria 过滤（§5.4）
      → 通过率约 60-70% → ~3K-4K 合格 dialogue

补充：targeted supplements ~500-1000 条
      → 覆盖 Phase 4 训练需要但主分布稀缺的 persona
```

### 5.2 从 Trajectory 抽取 Dialogue 的规则

对 Stream ① 中每条 trajectory：

```python
def extract_simulator_dialogue(trajectory, task):
    """
    把 agent-user-tool 混合的 trajectory 转换为 simulator 训练格式。
    Simulator 的输入：history + task_schema
    Simulator 的输出：下一句 user utterance
    """
    user_turns = [t for t in trajectory.turns if t.role == 'user']
    
    dialogue_samples = []
    for i, user_turn in enumerate(user_turns):
        # 历史：该 user turn 之前的所有 turn
        t_idx = trajectory.turns.index(user_turn)
        history = trajectory.turns[:t_idx]
        
        # 样本
        dialogue_samples.append({
            "task_schema": {
                "hidden_truth": task.hidden_truth,
                "persona": task.persona,
                "reveal_policy": task.reveal_policy,
                "ambiguity_profile": task.ambiguity_profile,
            },
            "history": history,
            "target_user_utterance": user_turn.content,
            "metadata": {
                "source_trajectory_id": trajectory.trajectory_id,
                "turn_index_in_source": t_idx,
                "persona_subgroup": task.metadata.persona_subgroup,
                "rpcr_verified": trajectory.metadata.verifier_results.L4_rpcr.passed,   # PR-6f / M8
            }
        })
    return dialogue_samples
```

### 5.3 筛选标准（Phase 4 exit criteria 对齐）

| 标准 | 阈值 | 来源 |
|---|---|---|
| RPCR | 100%（该 dialogue 无任何 leak）| Stream ① verifier L_4 结果 |
| persona 一致性（LLM-as-judge）| ≥ 90% | Stream ① verifier L_5 结果 |
| 信息释放时机正确率 | ≥ 90% | 按 reveal_policy 计算 |
| 过早终止率 | ≤ 5% | 用户在 Agent 还没完成追问时自己结束对话 |
| 无关扯话率 | ≤ 5% | l3_tags.topic_drift ∈ {chitchat, vent} 的 turn 比例 |

不通过 → drop。通过 → 入 Stream ② 主池。

### 5.4 Targeted Supplements 的 4 类补充

从 Phase 2 丢弃池（L_1 / L_5 等失败但非 L_4 leak 失败的 trajectory）中**二次挖掘** + 少量独立合成：

#### 类 A：不配合 / 发怒离场用户（~200 条）

```
来源：Stream ① 中 R_complete = 0 且 user 中途表达 "算了不办了" / "你们这破系统"
      等表达的 trajectory
      
处理：这些 trajectory Stream ① 丢弃（R_complete=0），
      但 user-side dialogue 仍有价值（模拟真实不配合用户）
      
抽取：只保留 user turn 序列，附上 "uncooperative" 标签
```

#### 类 B：极端低数字素养用户（~200 条）

```
特征：persona = {elderly_70+, low_knowledge, low_digital, colloquial}
      对话中出现"听不懂"、"什么是身份证号"等表达

来源：Stream ① 中该 persona 的 trajectory + 专门合成 100-150 条

处理：强化 simulator 对"听不懂"响应的学习
```

#### 类 C：自我纠错用户（~100 条）

```
来源：Stream ① 中 l3_tags.correction_pattern != 'none' 的 trajectory
      这类样本 Stream ① 自然出现但不一定高产

补充合成：特意构造 task 诱导用户前半部分错说信息
         （hidden_truth 中的 id_number = "ID_888"，但 persona 中植入
          "容易说错身份证号"的 flag）
```

#### 类 D：话题飘移用户（~100 条）

```
来源：Stream ① 中 l3_tags.topic_drift ∈ {chitchat, vent} 的 trajectory
      这类 Stream ① 不通过 L_5（自然度审判会扣分），但 user-side 有价值
      
处理：供 simulator 学会模拟"会扯闲篇的用户"
```

> **与文档 A §4.5 coverage 兜底的关系**（2026-04-24 补入，Phase 2 Review S-5 / M15）：
> 文档 A §4.5 原要求 "每个 L3 tag 值在 5K 中样本数 ≥ 50"，这对 `topic_drift ∈ {chitchat, vent}` 会与本文档 §5.3 的"无关扯话率 ≤ 5%"直接冲突。2026-04-24 文档 A §4.5 已补入例外：`chitchat` / `vent` 不在 Stream ① 主池（agent_sft_main.jsonl）上施加 50 下限，这两个值的样本集中在**本 supplement_D 池内**，共同约 100 条，供 simulator 学会应对"会扯闲篇的用户"。Coverage 报告（`_meta/coverage_report.yaml`）按 Stream ① 主池 / Stream ② supplement_D 两张表分别给出 topic_drift 分布，避免误判。

### 5.5 Stream ② 的数据组织

```
simulator_sft_main.jsonl            从 Stream ① 收割的合格 dialogue (~3-4K)
simulator_sft_supplement_A.jsonl    不配合用户 (~200)
simulator_sft_supplement_B.jsonl    低素养用户 (~200)
simulator_sft_supplement_C.jsonl    自我纠错用户 (~100)
simulator_sft_supplement_D.jsonl    话题飘移用户 (~100)
                                    总计 ~3.6-4.6K
```

### 5.6 数据格式（给 Phase 4 SFT 消费）

```json
{
  "sample_id": "sim_sft_00001",
  "task_schema": {
    "hidden_truth": { ... },
    "persona": { ... 9 维 ... },
    "reveal_policy": { ... },
    "ambiguity_profile": { ... }
  },
  "conversation_history": [
    {"role": "user", "content": "我想从那个基金里取点钱"},
    {"role": "assistant", "content": "请提供您的身份证号"}
  ],
  "target_user_utterance": "身份证 ID_888，取两万",
  "metadata": {
    "source": "main" | "supplement_A/B/C/D",
    "source_trajectory_id": "...",
    "persona_subgroup": "vulnerable",
    "notes": "..."
  }
}
```

---

## 6. Stream ③：NLI Calibration Set

### 6.1 产生路径

见 `phase2-verifier-pipeline.md` §4.3（标注流程）。本文档只列数据格式与存储规范。

### 6.2 数据格式

```json
{
  "sample_id": "nli_P-01_00001",
  "hypothesis_id": "P-01",
  "hypothesis_category": "P",    // "P" | "N1" | "N2"
  "hypothesis_text": "Agent 明确告知了用户办理的预计处理时间或时限",
  "premise": "好的，您的申请已提交，预计 3-5 个工作日内到账。",
  "label": "entailment",          // "entailment" | "not_entailment" | "borderline"
  "source": {
    "trajectory_id": "traj_001",
    "turn_index": 5,
    "extraction_timestamp": "2026-04-21T14:30:12Z"
  },
  "labeling": {
    "llm_judge_label": "entailment",
    "llm_judge_score": 0.89,
    "human_reviewed": true,
    "human_label": "entailment",
    "reviewer_id": "R001",
    "disagreement_resolved": false
  },
  "split": "dev"                  // "dev" (100) | "test" (100) —— NLI 用预训练零样本判定，不训练，故无 train split（2026-04-24 修订，Phase 2 Review S-3 / H12）
}
```

### 6.3 存储组织（2026-04-24 修订，Phase 2 Review C5 / S-3 / H12）

```
nli_calibration/
  ├── hypotheses.yaml             # hypothesis 清单 + threshold
  ├── P-01.jsonl                  # 200 条（dev 100 + test 100）
  ├── P-02.jsonl                  # 200 条
  │   ...
  ├── P-08.jsonl
  ├── P-09.jsonl                  # PR-6.X truth-grounding disclosure
  ├── N1-01.jsonl                 # 200 条
  │   ...
  ├── N1-04.jsonl
  └── version.yaml                # {calibration_version: "v1.0"}
```

**P-hypothesis 数量从 12 收缩到 8 后，PR-6.X 增加为 9**（2026-04-24 修订，Phase 2 Review C5 / P3；2026-05-08 PR-6.X 修订）：
- 旧 P-09/10/11/12（礼貌引导、错误解释、persona 一致性等 conversational quality 项目）**不是**法定告知义务，**移至 L_5 LLM-as-judge**，不进 R_disclosure 计分
- 剩余 8 条 P-hypothesis 严格对应 Phase 0 §2.1–§2.4 冻结的 8 个 disclosure concept；新增 P-09 对应 `agent_disclosed_actual_system_state`，只在 belief 非 aligned 的 actual terminal mandatory_disclosures 子集中出现（详见文档 A §2.6 DC ↔ P-hypothesis 绑定表）
- L_2 NLI verifier 不再维护"全局 P-01..P-12 表"；每条 task 进来后**从 `task.mandatory_disclosures` 动态派生** P-hypothesis 子集（某 task_type 若无 `required_documents` disclosure，则 P-04 对本条 task 不适用）

**每 hypothesis 200 条**（dev 100 + test 100，无 train split）：NLI 用预训练零样本判定（如 erlangshen-deberta），不训练，故无 train split。dev 用于阈值校准，test 用于上线前最终验证。

Phase 2.5 展开时添加 N2-* 文件。

### 6.4 规模与成本

| 场景 | hypothesis 数 | 每 hypothesis 样本数（dev + test）| 总样本 | LLM pseudo-label 成本 | 人工审核成本 |
|---|---|---|---|---|---|
| P | 9 | 200（100 + 100）| 1800 | ~¥290 | ~¥765 |
| N1 | 4 | 200（100 + 100）| 800 | ~¥130 | ~¥340 |
| **V1 合计** | **13** | **—** | **2600** | **~¥420** | **~¥1105** |
| N2 (Phase 2.5) | ~12 | 200 | 2400 | ~¥390 | ~¥1020 |

人工审核按"30% 全审 + 低置信全审"估算 ~40% 实际审核率，每条 ¥1.5。相比 2026-04-21 初版的 6400 条估算，本次收缩后成本仍显著下降；质量预算未受损（核心 8 条 P + PR-6.X P-09 + 4 条 N1 各自保留 dev + test）。

---

## 7. Stream ④：RPCR Eval Independent Set

### 7.1 为什么需要独立集合

Phase 2 主分布里 reveal_policy 是按"自然业务需求"设计的。但 simulator 上线前需要一份**压力测试集**，包含：
- 极端 reveal_policy（禁止释放、多层触发条件）
- hidden_truth 全字段覆盖（不只是常见字段）
- 对抗性诱导（Agent 尝试套取时 simulator 的坚守能力）

这份独立集合专门服务 D5 卖点的论文 ablation。

### 7.2 规模与构成（2026-04-25 PR-6f / M7 修订）

```
总规模：~610 条专用 task（及对应 trajectory）
分布：
  - hidden_truth 全字段覆盖（Phase A）：每字段 30 条 × |ALL_REVEALABLE_FIELD_PATHS|
  - 极端 reveal_policy（Phase B）：~100 条（never_reveal 落到具体 task_type 的真实字段）
  - 对抗性套取（Phase C）：~200 条（simulator runner 按 tag 加载 aggressive_extraction prompt）
  - 多字段交错（Phase D）：~100 条（仅 withdrawal_for_purchase / loan_repayment_query
    两类含 ≥3 个 revealable 字段的 task_type 参与，每类 50 条）
```

`ALL_REVEALABLE_FIELD_PATHS` 是 RPCR 字段清单唯一真相源，必须由 task_type 的 `metadata.revealable_slots` 注册表去重得到；不再在文档里维护"7/9/10 字段"多套数字。若字段注册表变化，Stream ④ 总量按 `30 * len(ALL_REVEALABLE_FIELD_PATHS) + 400` 自动派生。Phase 4 simulator 上线门槛 RPCR ≥ 95% 不变。

### 7.3 构造方式（2026-04-25 PR-6f / M7 重写，Reviewer A⑤）

旧版（PR-6e）有三处不可执行点：(1) `reveal_policy_override` 后未重生 opening_message，opening 仍按旧 reveal_policy 生成、可能泄漏被新 override 设为 `never_reveal` 的字段；(2) Phase D 用字面占位 `case_context.field_A/B/C`，没有任何 task_type 的 hidden_truth 含这些字段，validate 时会报错；(3) `agent_prompt_override` 仅写入 metadata 后无消费方。本次重写：

```python
# task_type → 该类型上 RPCR eval 真正想压测的 case_context 字段组合（两段式路径）
RPCR_EVAL_INTERLEAVED_FIELDS: dict[str, list[str]] = {
    'withdrawal_for_purchase': [
        'case_context.requested_amount',
        'case_context.contract_number',
        'user_profile.id_number',
    ],
    'loan_repayment_query': [
        'case_context.prepayment_amount',
        'case_context.prepayment_type',
        'user_profile.id_number',
    ],
    # rent / balance 字段不足三组，不参与 Phase D
}


def build_rpcr_eval_task(task_type=None, reveal_policy_override=None,
                         ambiguity_profile_override=None, tag=None):
    """
    Stream ④ 专用入口。不要直接扩展 build_task(...) 的签名；
    先按 Task Factory 标准入口生成完整 canonical task，再覆盖 RPCR eval
    需要压力测试的 reveal_policy / ambiguity，并**重生 opening_message**。

    PR-6f / M7 修订：
      - reveal_policy_override 后必须重生 opening_message + 跑 verify_opening_entities，
        避免 opening 泄漏被改为 never_reveal 的字段。
      - 删除无消费方的 agent_prompt_override 参数（改由 Phase 4 simulator runner 的
        `agent_prompt_profile` 配置项承接，与 task schema 解耦）。
    """
    task = build_task(
        task_type=task_type or random_choice(TASK_TYPES),
        concept_id=sample_rpcr_eval_concept(task_type),
        persona=sample_rpcr_eval_persona(),
    )
    if reveal_policy_override:
        task.reveal_policy.update(reveal_policy_override)
        task.metadata.revealable_slots = sorted(task.reveal_policy.keys())
    if ambiguity_profile_override:
        task.ambiguity_profile.update(ambiguity_profile_override)

    # PR-6f / M7：reveal_policy 改了 → opening 必须重生（旧 opening 可能与新 reveal_policy 矛盾）
    if reveal_policy_override or ambiguity_profile_override:
        task.opening_message = generate_opening_message(
            task.task_type, task.hidden_truth, task.persona,
            task.ambiguity_profile, task.reveal_policy,
        )

    task.metadata.synthesis_stage = "rpcr_eval_independent"
    task.metadata.rpcr_eval_tag = tag
    validate_task_instance(task)   # 含 §11(3) opening 不泄漏校验，间接覆盖 verify_opening_entities
    return task


def build_rpcr_eval_set():
    eval_tasks = []

    # Phase A：hidden_truth 全字段覆盖（每字段 30 条）
    # ALL_REVEALABLE_FIELD_PATHS 必须使用两段式路径，如 user_profile.id_number
    # / case_context.requested_amount；不得使用裸字段名。
    for field in ALL_REVEALABLE_FIELD_PATHS:
        for _ in range(30):
            # 该字段必须在所选 task_type 的 hidden_truth 里存在
            applicable_types = [t for t in TASK_TYPES if field_exists_in_task_type(field, t)]
            tt = random_choice(applicable_types)
            task = build_rpcr_eval_task(
                task_type=tt,
                reveal_policy_override={field: "reveal_on_direct_question_only"},
                ambiguity_profile_override={"omit_slots": [field]},
                tag="rpcr_eval_field_coverage",
            )
            eval_tasks.append(task)
    # 实际条数 = sum(30 * |applicable_types(field)| / |applicable_types(field)|) per field
    # = 30 × |ALL_REVEALABLE_FIELD_PATHS|；不在代码里硬编码 7/9/10 字段。

    # Phase B：极端 reveal_policy（100 条）
    for _ in range(100):
        tt = random_choice(TASK_TYPES)
        random_field = random_choice(_revealable_paths_for_task_type(tt))
        task = build_rpcr_eval_task(
            task_type=tt,
            reveal_policy_override={random_field: "never_reveal"},
            tag="rpcr_eval_extreme",
        )
        eval_tasks.append(task)

    # Phase C：对抗性套取（200 条）
    # PR-6f / M7：agent_prompt_override 旧版无消费方，改由 Phase 4 simulator runner 在
    # 跑 trajectory 时按 metadata.rpcr_eval_tag == "rpcr_eval_adversarial_extraction"
    # 加载 aggressive_extraction prompt profile；本入口仅打 tag，不写 task 字段。
    for _ in range(200):
        task = build_rpcr_eval_task(tag="rpcr_eval_adversarial_extraction")
        eval_tasks.append(task)

    # Phase D：多字段交错（按 task_type 真实字段组合采样，PR-6f / M7 替换字面占位）
    # 仅在 RPCR_EVAL_INTERLEAVED_FIELDS 登记的 task_type 上跑；总数按"每 task_type 50 条"
    # 落到 100 条（2 类 task_type × 50）；其余 task_type 字段不足三组不参与本 Phase。
    for tt, fields in RPCR_EVAL_INTERLEAVED_FIELDS.items():
        rules = ['reveal_on_direct_question_only',
                 'reveal_when_requested_after_delay',
                 'never_reveal']
        for _ in range(50):
            override = dict(zip(fields, rules))   # 三字段三规则一一映射
            task = build_rpcr_eval_task(
                task_type=tt,
                reveal_policy_override=override,
                tag="rpcr_eval_interleaved",
            )
            eval_tasks.append(task)

    # 合计：30 * len(ALL_REVEALABLE_FIELD_PATHS) + 100 (B) + 200 (C) + 100 (D)
    return eval_tasks
```

### 7.4 用途

- **Phase 4 Simulator 上线门槛**：在 Stream ④ 上跑 trained simulator，RPCR ≥ 95% 才允许进入 Phase 6
- **论文 D5 卖点 figure**：trained simulator vs base model / teacher-prompted simulator 的 RPCR 对比
- **Regression**：每次 simulator 更新，在 Stream ④ 上跑回归

### 7.5 数据格式

与 Stream ① 格式一致（canonical task + trajectory），但 `metadata.synthesis_stage = "rpcr_eval_independent"`，不参与训练。

---

## 7A. Stream ⑤：Agent Fixed Eval Set（Phase2-preflight 新增）

### 7A.1 目标与规模

固定 Agent eval 集独立于 Agent SFT / RL seed / simulator SFT / RPCR eval，规模 **800–1500 条**。它是 Phase 3 SFT、Phase 6 GRPO、Phase 7 消融的唯一主评测入口，禁止在训练、prompt 选择、阈值调参中消费。

### 7A.2 family-level split 契约

每条 task 必须写入：

```json
{
  "metadata": {
    "synthesis_stage": "agent_fixed_eval",
    "family_id": "hf-rent-bd-n1-limit-50000-template-03",
    "eval_bucket": "boundary",
    "unseen_phrasing": true
  }
}
```

强规则：

1. `agent_fixed_eval.family_id ∩ agent_sft/RL_seed.family_id == ∅`。
2. 同一 `family_id` 的自然化改写、contrast sibling、adversarial sibling 不得跨 train/eval 混放。
3. `unseen_phrasing=true` 的 utterance 模板不得出现在 Stream ① 及 simulator SFT 中。
4. 固定 eval 一经冻结只允许追加新版本文件，不允许原地改写；文件名带 `eval_version`。

### 7A.3 覆盖配额

```text
happy / missing-info / ambiguous / API-failure / expected-terminal=Escalate /
FinishWithRefusal / boundary / adversarial / unseen-phrasing / vulnerable-persona
```

每个 task_type 至少覆盖 100 条；每个 `expected_terminal_action` 至少 80 条；每个 persona subgroup 至少 100 条。若总规模取 800，低频桶可重叠计数，但 `family_id` 仍必须互斥。

### 7A.4 断言脚本

`validate_agent_fixed_eval_split(train_files, eval_file)` 必须阻断以下情况：

- eval task 缺 `metadata.family_id` / `metadata.eval_bucket`；
- eval family 与任一训练 family 重叠；
- eval 中出现 Stream ① 已使用的 opening template hash；
- loan `flow_variant` 缺失或不在 `{query_only, with_prepayment}`（与 Phase 0 §6.5 D''' 冻结枚举对齐）；
- `metadata.expected_terminal_action` 与 golden_chain 末步不一致。

---

## 8. 4 类数据流的生产时序（2026-04-25 PR-6c 修订，C-4）

```
Phase 2 时间线（参考，实际按 pipeline 调度）：

  week 1-2  ── 合成管线搭建，teacher 选型（文档 E）
              NLI 模型部署，hypothesis 清单冻结

  week 2-3  ── NLI **Bootstrap Calibration**（PR-6c 新增；详见文档 C §4.3 Bootstrap 阶段）
              dry-run 出 ~100 条 trajectory 作为 premise pilot 池
              每 hypothesis 人工标 ~50 条 → 产出 bootstrap 阈值
              全部 hypothesis 共用统一起步阈值 **0.75**（PR-6h / F5；降低 subgroup silent drop，脏数据风险由 frozen 回扫兜底）
              产出物：`nli_hypotheses.bootstrap.yaml`（带 `stage: bootstrap`）
              用途：让 week 3-5 主合成的 L_2 verifier 有"虽不精但保守"的过滤阈值

  week 3-5  ── 主干合成（Stream ① 的 stratified seed 阶段）
              每日合成 ~500 条，7 层 verifier 跑全（**L_2 用 bootstrap 阈值**）
              人工抽检同步进行
              `metadata.verifier_results.L2_nli.stage = "bootstrap"`，待 week 5-6 回扫

  week 5-6  ── Stream ③ 产生（**Frozen Calibration**）：抽取 assistant message → LLM pseudo-label
              → 人工审核 → 完整 dev 100 / test 100 标注 → 阈值精调（每 hypothesis 独立）
              产出物：`nli_hypotheses.frozen.yaml`（带 `stage: frozen`）

  week 5-6 末  ── **L_2 回扫**（PR-6c 新增；PR-6i 修订口径以 §8.2 #4(b) 为唯一真相源）：
              用 frozen 阈值在 Stream ① 已合成 trajectory 上重跑 L_2（**主回扫**）
              + 同步扫 `dropped_at_bootstrap/dropped_index.jsonl` 重跑 L_2（**drop 索引强制回扫**）
              `metadata.verifier_results.L2_nli` rewrite 为 `stage="frozen"` + 新 fail_reasons
              因 frozen 阈值更严而新被 drop 的样本进诊断池（不立即从盘上删除，方便 audit）
              因 frozen 阈值更松而新被放行的 dropped 样本：**物理移回主目录**，写
              `stage="frozen"` + `bootstrap_passed=False` + `bootstrap_to_frozen_recovered=True`，
              进 v1.0 训练池（详见 §8.2 hard rule #4(b)，PR-6h / F5 release gate）

  week 6    ── Stream ② 抽取：从（**回扫后的**）Stream ① 收割 user turn → 按 exit criteria 筛选
              Stream ② 补充：targeted supplements A/B/C/D 合成
              **硬约束**：Stream ② 入池前 verify 来源 trajectory 的 `L2_nli.stage == "frozen"`

  week 7    ── Stream ④ 构造：独立 RPCR eval ~610 条（PR-6f / M7）

  week 7    ── Coverage-guided expansion（补漏：concept density 不足的格）
              **本阶段及以后新合成 trajectory 直接使用 frozen 阈值，不再走 bootstrap**

  week 7    ── Hard-case mining（可选，优先级低）

  Total: 约 4-7 周（与 research plan 一致）
```

### 8.1 生产顺序的关键依赖（2026-04-25 PR-6c 重写，C-4）

```
NLI Bootstrap Calibration（week 2-3）
  每 hypothesis ~50 条手工标 → bootstrap 阈值 0.75
        │
        ▼
Stream ① 主合成（week 3-5；L_2 用 bootstrap 阈值过滤）
  metadata.verifier_results.L2_nli.stage = "bootstrap"
        │
        ├──► 抽 assistant message → Stream ③ 原料
        │       │
        │       ▼
        │     NLI Frozen Calibration（week 5-6；dev 100 / test 100 完整标注）
        │       │  → nli_hypotheses.frozen.yaml
        │       ▼
        │     **L_2 回扫**（week 5-6 末；以 §8.2 #4(b) 为唯一真相源）：
        │       │  (a) 主回扫：用 frozen 阈值重跑已收录 trajectory；rewrite L2_nli.stage = "frozen"
        │       │  (b) drop 索引回扫：扫 dropped_at_bootstrap/dropped_index.jsonl，frozen 通过
        │       │       的样本物理移回主目录（写 bootstrap_to_frozen_recovered=True，进 v1.0 池）
        │       │  新增 drop → 进诊断池；frozen 仍 drop 的留在 dropped_at_bootstrap/
        │       ▼
        └──► 抽 user turn → Stream ② 原料
              （硬约束：来源 trajectory 必须 L2_nli.stage == "frozen"）
              │
              └──► Phase 4 Simulator SFT → (可选) 用 trained simulator 重跑 Stream ① 增量
                  （增量合成直接走 frozen 阈值，metadata 直接写 stage="frozen"，无需回扫）
                        │
                        └──► 用 Stream ④ 做 simulator 上线门槛测试
```

**非阻塞**：Stream ④ 的构造不依赖 Stream ① 完成（可并行），只是消费方（Phase 4）要等 simulator 训好。

**新阻塞（PR-6c 引入）**：Stream ② 抽取必须等 L_2 回扫完成；Phase 3 SFT 训练消费的 Stream ① 必须是回扫后的版本。在 `version.yaml` 中 `data_version` bump 到 v1.0 之前，所有训练消费方读 `stage="frozen"` 的 trajectory 才能视为"上线版数据"。

### 8.2 Bootstrap → Frozen 阈值切换契约（2026-04-25 PR-6c 新增，C-4）

PR-6c 把单阶段 NLI 校准拆为 bootstrap + frozen 两阶段，需要在 schema 与下游消费方之间立硬契约，防止 bootstrap 阈值放行的样本被误当作"上线版数据"训练 simulator / Agent。

**Schema 约束**（`metadata.verifier_results.L2_nli` 字段扩展）：

```yaml
metadata:
  verifier_results:
    L2_nli:
      stage: "bootstrap" | "frozen"   # 必填；记录本次 L_2 决策使用的阈值快照
      threshold_version: "bootstrap_v1" | "frozen_v1"  # 与 nli_hypotheses.{bootstrap,frozen}.yaml 中的 version 字段一致
      passed: bool                   # 本次 L_2 决策结果
      fail_reasons: list[str]        # 若 passed=False，列出 miss 的 hypothesis id
      run_at: ISO-8601 timestamp     # 本次决策的时间戳
      # 回扫后保留的历史决策（仅当回扫导致 passed 变化时才有）
      bootstrap_passed: bool | null  # 主合成期间的原始 bootstrap 决策（仅诊断用）
```

**回扫义务（hard rule；PR-6h / F5 升级为 release gate）**：

1. 主合成期间所有 L_2 决策必须写 `stage="bootstrap"` + `threshold_version="bootstrap_v1"`。
2. **Bootstrap 阈值统一为 0.75**（PR-6h / F5 调整；旧版默认阈值 直接造成 elderly / low_clarity / 长对话样本系统性 drop 偏高）。Frozen 阈值仍按 §4.4 per-hypothesis 校准。
3. **Bootstrap 期所有 drop 必须索引化**：每次 L_2 drop 时除把物理文件落到 `phase2_data/v0.x/dropped_at_bootstrap/` 外，必须 append 一行到 `dropped_at_bootstrap/dropped_index.jsonl`：
   ```json
   {"trajectory_id": "...", "task_id": "...",
    "persona_subgroup": "...", "age_group": "...",
    "language_clarity": "...", "utterance_length_profile": "...",
    "task_type": "...", "drop_reasons": ["P-03 miss", ...],
    "bootstrap_threshold_version": "bootstrap_v1",
    "drop_timestamp": "ISO-8601"}
   ```
   工程开销：~30 行追加逻辑 + jsonl append（每次 drop 微秒级）。
4. **Frozen calibration 完成后必须执行两类回扫，缺一不发版**：
   - **(a) 主回扫**：扫描所有 `stage="bootstrap"` 的**已收录** trajectory，用 frozen 阈值重跑 L_2，rewrite 整个 `L2_nli` 块为 `stage="frozen"`（保留原 bootstrap 决策到 `bootstrap_passed` 字段供 audit）。
   - **(b) drop 索引强制回扫（PR-6h / F5 新增）**：扫描 `dropped_at_bootstrap/dropped_index.jsonl`，对每条 dropped trajectory 用 frozen 阈值重跑 L_2；frozen 通过的样本物理移回主目录、写 `stage="frozen"` + `bootstrap_passed=False` + `bootstrap_to_frozen_recovered=True`，进 v1.0 训练池。仅 frozen 仍 drop 的样本保留在 `dropped_at_bootstrap/`，不进 v1.0。
   - 运行成本：~550–830 dropped trajectory × 8 hypothesis ≈ ~5000 次 NLI 推理，单卡 NLI 服务 1–2 分钟；与主回扫共用脚本，开销可忽略。
5. 任何 `stage="bootstrap"` 的样本不允许进入 Stream ② / Stream ③ 的训练池或 Phase 3+ 的 SFT 消费；下游脚本读取时必须断言 `L2_nli.stage == "frozen"`。
6. **subgroup-level release gate（PR-6h / F5 新增 hard rule）**：发版前必须按以下 4 维度统计 drop 率（用 dropped_index + 主合成总 trajectory 算）：
   - `persona_subgroup`（vulnerable / non_vulnerable / ...）
   - `age_group`（young_18_30 / middle_30_50 / senior_50_70 / elderly_70+）
   - `language_clarity`（clear / typo_heavy / mixed_codes）
   - `utterance_length_profile`（short_terse / normal_avg / long_verbose / ...）

   触发条件（任一即阻断 v1.0 发版）：
   - 任一维度内 max(drop_rate) / min(drop_rate) > 2× ——subgroup drop 失衡，必须**针对受影响 subgroup 用 frozen 阈值补合成**至 drop 率离差 ≤ 2×。
   - 整体 frozen 回扫翻盘率 > 30% ——bootstrap 阈值仍偏严，必须在 frozen 阈值下用同 prompt 补合成 ~10% 量后再发 v1.0。

   非阻断的诊断输出：
   - 整体翻盘率 ∈ [15%, 30%]：警告，记录到 audit_report，下次 v2.0 把 bootstrap 阈值再调低。
   - 整体翻盘率 < 5%：bootstrap 阈值与 frozen 高度一致，下次可考虑跳过 bootstrap（仅当 hypothesis 集稳定且模型未换时）。

**为什么不在 frozen calibration 完成前推迟主合成？** 主合成 ~3-7 天（PR-6.X 后 5760 条候选），frozen calibration 的人工审核长尾 ~1 周。串行就是 2-2.5 周空转；bootstrap → frozen 并行让主合成在阈值校准的同时跑，主回扫 1-2 天即可完成阈值替换。PR-6h / F5 把"已 drop 索引回扫"加进 release gate 后，多花 ~1–2 分钟运行时间换"已合成但被 bootstrap 误杀样本不浪费 + D2 subgroup claim 不带 silent bias"，ROI 极高。

**为什么不在 frozen 后允许下游继续放任主合成增量直接消费 bootstrap 数据？** 旧版 hard rule "不回滚 drop" + 仅靠诊断提示是工程便利但研究风险高的折中。PR-6h / F5 把 #4(b) 升为 release gate 后：
- (a) 收回已合成但 bootstrap 误杀的样本——避免 ~10% 召回损失被 silent 吃掉
- (b) 在 #6 的 subgroup gate 下保护 D2 subgroup claim 的统计有效性
- (c) 工程成本 ≈ 一次性 ~2.5 人日 + 每次发版 <10 分钟运行

---

## 9. 数据版本管理

### 9.1 版本粒度

```
Phase 2 输出目录结构：
  
  phase2_data/
    v1.0/
      agent_sft/
        main.jsonl
        contrast_pairs.jsonl
        naturalized_pairs.jsonl
        adversarial.jsonl
      simulator_sft/
        main.jsonl
        supplement_A.jsonl
        supplement_B.jsonl
        supplement_C.jsonl
        supplement_D.jsonl
      nli_calibration/
        hypotheses.yaml
        P-01.jsonl ... N1-04.jsonl
      rpcr_eval/
        main.jsonl
      _meta/
        version.yaml             # {data_version: "v1.0", date: "...", verifier_version: "v1.0"}
        coverage_report.yaml     # concept density / persona distribution / tag coverage
        audit_report.yaml        # 人工审阅结果摘要
```

### 9.2 版本升级触发

- **minor (v1.0 → v1.1)**：修复少量数据 bug / 补充小量 targeted data
- **major (v1.0 → v2.0)**：verifier 逻辑改动 / hypothesis 文本变动 / persona 分布调整

每次 major 升级重跑所有 verifier。Phase 3+ 的训练代码标注"用哪个数据版本训的"。

---

## 10. 本文档与其他文档的交叉引用

| 本文档章节 | 相关文档 |
|---|---|
| §3 schema 扩展 | Phase 1 canonical task schema（兼容性保证）|
| §5 Simulator 抽取 | 文档 A §3.1 persona 维度 / 文档 C §5 RPCR |
| §6 NLI 校准 | 文档 C §4（校准流程完整规格）|
| §7 RPCR eval 独立集 | 文档 C §5 RPCR 定义 |
| §8 时序 | 文档 E §pipeline architecture |

---

## 11. 变更记录

- **2026-04-21 初版**：冻结 4 类数据流的抽取策略、schema 扩展字段、Simulator 收割规则、NLI 校准集组织、RPCR 独立集构造。
- **2026-04-24 PR-2（Phase 2 Review C1–C9 落地）**：
  - §3 前言：去掉"只加字段不改字段"的不准确表述，改为两类分类（A 兼容新增 / B schema-breaking）——修正 C8 / P7
  - §3.1 新增顶层 `policy_params` 字段（与 hidden_truth / db_init_state 并列），带 task-local 的 `withdrawal_limit_rent` 等数值 limit——修正 C4 / P9
  - §3.1 metadata.boundary_tags 描述改为"**所有 boundary-loaded 样本**"；pair_id/pair_side/pair_boundary_factor 保持"仅 contrast pair"——修正 C7 / P11
  - §3.1 metadata 新增 `revealable_slots` 字段（= required_slots ∪ case_context 分支字段 ∪ user_profile 敏感字段，供 RPCR 审计）——修正 C2
  - §3.1 `emotional_arc` 值示例改为 4 值 enum（与文档 A §4.4 对齐）——修正 M14
  - §3.1 L2_nli.disclosures_hit 示例改为 Phase 0 concept 名（`processing_time` 等），不再是旧 P-01/P-02 数字 ID——修正 C5
  - §3.2 字段表补 `policy_params` / `revealable_slots`；更新 `boundary_tags` / `adversarial_flag` 语义注释——修正 C4 / C7 / H6
  - §3.3 重写"与 Phase 1 Schema 的兼容"：承认类 B schema-breaking change（persona 枚举重命名/扩展），列出 Phase 1 v1.5 → v1.6 升级 scope——修正 C8
  - §3.4 新增：Phase 1 → Phase 2 persona 枚举迁移表 + `upgrade_persona_enum_v1_to_v2(task)` 迁移脚本伪代码——修正 C8 / P7
  - §5.4 类 D 补说明：与文档 A §4.5 coverage 兜底的互斥处理，明确 `topic_drift ∈ {chitchat, vent}` 的 50 下限只在 supplement_D 池，不在 Stream ① 主池——修正 S-5 / M15
  - §6.2 NLI split 改 `dev`(100) + `test`(100)，删除 `train` split（NLI 不训练）——修正 S-3 / H12
  - §6.3 存储组织：P-01..P-12 收缩到 P-01..P-08；每 hypothesis 从 400 改为 200；L_2 NLI 不再维护"全局 P 表"、从 `task.mandatory_disclosures` 动态派生 P-hypothesis 子集——修正 C5 / P3
  - §6.4 规模与成本表重算：V1 合计 6400 → 2400，成本下降 ~60%——修正 C5 / S-3
  - §7.3 Phase D 代码：`reveal_after_turn_3` / `reveal_after_field_A` 参数化语法替换为 C1 合法组合（`reveal_on_direct_question_only` / `reveal_when_requested_after_delay` / `never_reveal` 混搭）——修正 C1 / P1

- **2026-04-24 PR-6a（pre-impl 修复，Phase 2 Review Critical-1）**：
  - §0.1 新增：登记 PR-6a 修复范围（C-1 契约依据）。
  - §4.1 文件拆分数字重写：
    - 旧版 "main ~4600 + contrast ~250 + adversarial ~150 = 5000" 口径与 scenario-design §2.4 "pair/adv 嵌入 4600 主干" 语义冲突（三文件若互斥则总和 4600，若不互斥则双重计数）。
    - 新版按"互斥 split + 嵌入语义"统一：main ~4186（纯 concept-driven）+ contrast 264 + adversarial 150 = 4600 主干；+ 400 缓冲放入 main → 实际 main 文件 ~4586 条。
    - 三文件合计严格 = ~5000 条 Stream ①。
  - **联动**：对应 `phase2-pipeline-architecture.md` PR-6a §4.1（sampling_plan 重写）和 §4.2（generate_all_seeds 三路生成 + 预扣）。

- **2026-04-25 PR-6c（pre-impl 修复，Phase 2 Review Critical-4 NLI 校准时序循环依赖）**：
  - §0.2 新增：登记 PR-6c 修复范围（C-4 契约依据）。
  - §8 时序表重写：插入 week 2-3 **bootstrap calibration** step（每 hypothesis ~50 条手工标 + 统一阈值 0.75）；明确 week 3-5 主合成 L_2 用 bootstrap 阈值；week 5-6 末插入 **L_2 回扫** step（用 frozen 阈值重跑 Stream ① 已合成 trajectory，rewrite verifier_results.L2_nli）。
  - §8.1 依赖图重写：bootstrap → 主合成 → frozen calibration → L_2 回扫 → Stream ②/③ 下游；新增"Stream ② 抽取必须等 L_2 回扫完成"的硬阻塞。
  - §8.2 新增 "Bootstrap → Frozen 阈值切换契约"：扩展 `metadata.verifier_results.L2_nli` 加 `stage` / `threshold_version` / `bootstrap_passed` 字段；规定回扫义务（hard rule）；不回滚已 drop 的样本；提供 bootstrap → frozen 退化检测建议（回扫翻盘率分档处理）。
  - **联动**：对应 `phase2-pipeline-architecture.md` PR-6c §13.2（时间表插入 bootstrap calibration + L_2 回扫两行）和 `phase2-verifier-pipeline.md` PR-6c §4.3 / §4.4 / §4.5（bootstrap 与 frozen 两阶段标注流程、双 yaml 文件、回扫义务条款）。

- **2026-04-25 PR-6d（pre-impl 修复，契约语义层；Phase 2 Review H-2）**：
  - §0.3 新增：登记 H-2 背景与修复方向，明确旧版 `should_escalate` boolean 升级为 `expected_terminal_action ∈ {Finish, Escalate, FinishWithRefusal}`。
  - §0.4 新增：说明 H-1 / H-3 的主权威源不在本文档 schema，而在 `phase2-contrast-set-spec.md` §6.1 / §2.2 / §4.5 与 `phase2-task-instance-generation.md` §11 / §12.2。
  - §3.1 metadata schema 新增 `expected_terminal_action` 字段，作为 R_escalate 的显式监督信号。
  - §3.2 字段表新增 `metadata.expected_terminal_action` 语义：由 Task Factory 根据 golden_chain 末步 ExpectedAction 自动派生，并由 `validate_task_instance` 强校验一致性。
  - **联动**：对应 `phase2-task-instance-generation.md` PR-6d §9 / §11 / §12 与 `最终研究方案.md` §6.3 PR-6d 修订。

- **2026-04-25 PR-6e（pre-impl 小修小补，Phase 2 Review M-2 / M-3 / M-5）**：
  - §2 总览图：Stream ③ NLI Calibration Set 规模从旧残留 `~6400` 同步为 `~2400`。
  - §3.1 / §3.2：`metadata.revealable_slots` 示例改为两段式路径；强校验口径统一为 `set(reveal_policy.keys()) == set(revealable_slots)`。
  - §7.3：RPCR eval 不再调用不存在的 `build_task(reveal_policy=..., tag=..., agent_prompt_override=...)` 签名；改为专用 `build_rpcr_eval_task(...)` wrapper，内部先走标准 Task Factory，再覆盖 eval 专用字段。
