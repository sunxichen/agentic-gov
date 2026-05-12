# Step 7 / U16 + U17 Stream / Release Agent Implementation Brief

## 1. Goal

完成 Phase 2 Step 7 / U16 + U17：

- **U16 RPCR Eval Independent Set**：通过 `build_rpcr_eval_task` 专用入口构造 ~610 条独立 reveal-policy 极端 task 集合，作为 Phase 4 simulator 上线门槛与 D5 卖点的 ablation 集，仅写数据，不参与训练分布。
- **U17 Stream 生产、版本与发布门**：在 U15 verifier 漏斗、U10 frozen NLI 回扫与 U16 完成后，把 candidate pool 切分为 4 个互斥文件的 Stream①、Stream② Simulator SFT、Stream③ NLI Calibration Set、Stream④ RPCR Eval、Stream⑤ Agent Fixed Eval，写出 corpus-level invariant 断言、coverage-guided expansion（仅 U15 之后）、`version.yaml` 全链路快照、L6 stratified human audit 抽样框、release gate 阻断条件。

本轮交给 Coding Agent 的目标是把上述切分、断言、报告、release gate 写成可执行代码与测试；不得回头改 U0–U15 的契约层、生成器算法或 verifier 漏斗本身。

## 2. Scope

本轮包含：

- U16
  - `build_rpcr_eval_task(task_type, reveal_policy_override, ambiguity_profile_override, tag)` 专用入口；override 后必须重生 opening_message + 跑 `verify_opening_entities` + `validate_task_instance`。
  - `build_rpcr_eval_set()` 实现 Phase A/B/C/D 四阶段构造，规模 = `30 * len(ALL_REVEALABLE_FIELD_PATHS) + 100 + 200 + 50 * len(RPCR_EVAL_INTERLEAVED_FIELDS)`；当前 registry M=2 → Phase D=100、默认总数 ≈610；实现**不得**硬编码 `+100` 或 `+400`，必须由 registry 长度派生。
  - `RPCR_EVAL_INTERLEAVED_FIELDS` 注册表（仅 `withdrawal_for_purchase` / `loan_repayment_query`），Phase D 字段必须使用真实 task_type 字段，禁止占位。
  - 输出每条 task 写 `metadata.synthesis_stage = "rpcr_eval_independent"` + `metadata.rpcr_eval_tag`；不得写无消费方的 `agent_prompt_override`。
- U17
  - Stream① 四文件互斥 split：`agent_sft_main.jsonl`、`agent_sft_contrast_pairs.jsonl`、`agent_sft_naturalized_pairs.jsonl`、`agent_sft_adversarial.jsonl`，互斥写入 + `assert_stream1_corpus_invariants` 写入端断言。
  - Stream② Simulator SFT：`extract_simulator_dialogue` 从**回扫后**的 Stream① 收割 user turn；main 必须按 §5.3 exit criteria（RPCR=100%、persona 一致 ≥90%、信息释放时机 ≥90%、过早终止 ≤5%、无关扯话 ≤5%）逐维过滤，main fail 必须 drop 不得改路由 supplement；supplement A/B/C/D 必须有显式 `source_type ∈ {stream1, diagnose_pool, targeted_synthesis}` + `source_manifest_id` + `source_verifier_stage="frozen"`，分别匹配各自 inclusion criteria（A 不配合/愤怒离场、B 极端低数字素养、C 自我纠错、D 话题飘移）；topic_drift `chitchat`/`vent` 入 supplement_D，不在主池强压 ≥50；任何 bootstrap source / 未知 manifest hard fail。
  - Stream③ NLI Calibration Set：U17 仅 **validate / publish** U10 frozen calibration artifacts（`nli_hypotheses.frozen.yaml` + 13 jsonl + `thresholds_hash` + `nli_stage` 一致性）；总量 2600（dev 100 + test 100 × 9 P + 4 N1 = 13 hypothesis）；U17 不得执行 NLI labeling / threshold calibration / re-annotation。
  - Stream④ RPCR Eval：直接消费 U16 输出，约 610 条，写 `rpcr_eval/main.jsonl`；U16 必须 bounded retry 补足 phase quotas，retry exhausted 即 build fail-fast，不发布 underfilled 文件。
  - Stream⑤ Agent Fixed Eval：800–1500 条 family-level holdout；每条写 `metadata.synthesis_stage="agent_fixed_eval"` + `family_id` + `eval_bucket` + `unseen_phrasing`；`eval_bucket` 必须覆盖 §7A.3 冻结 enum 全集；`validate_agent_fixed_eval_split(train_files, eval_file)` 断言 family 互斥、opening template 互斥、loan `flow_variant` 合法、`expected_terminal_action` 与 golden_chain 末步一致、bucket 非零、不得被传入训练 / RL seed / prompt selection / NLI threshold tuning 输入。
  - Coverage-guided expansion 仅在 U15 verifier 完成后执行，按 `concept_primary` 补漏，最多 2 轮；2 轮后非 exempt deficit 必须为 0 才允许发布 v1.0；topic_drift `chitchat`/`vent` 不强压 Stream① ≥50，按 supplement_D 路由。
  - Coverage / L6 / release report 一律使用 explicit `raise`，不得使用 bare `assert`，行为在 `python -O` 下等价。
  - `version.yaml` 写 teacher_agent / teacher_user / teacher_judge / nli_checker (model + thresholds_hash + nli_stage) / verifier (rpcr_rules_hash + entity_patterns_hash) / policy / sandbox / `reveal_triggers_hash` / `data_version` 全链路快照。
  - L6 stratified human audit：分层抽样框（universe = Stream① 四文件 union 后 U15 accepted）+ immutable `sample_manifest`（含 `manifest_hash`）+ audit-rate / pass-rate 报告；**ratio-authoritative**：sample_count / |universe| ∈ [10%, 15%]，pass rate < 95% 阻断发版；pass rate 分母固定为 `sample_manifest.sample_count`，禁止 post-review 重抽 / 替换 / 改 manifest 来刷率。
  - Release gate 编排：`assert_stream1_corpus_invariants`、L2 frozen 回扫完成 + bootstrap-to-frozen flip rate ≤30% + subgroup drop max/min ≤2×（消费 U15/U10 的 `audit_report.yaml`）、L6 通过率、Stream②/⑤ split 互斥、`version.yaml` 完整 — 任一不通过即 raise / fail-fast，禁止静默放行。

## 3. Non-goals

本轮不做：

- 不改 U13 trajectory synthesis loop / teacher prompt / checkpoint。
- 不改 U14 Stratified Sampler 算法、largest-remainder 分配、coverage pre-check gate。
- 不改 U15 verifier funnel 任何层、L0 parser、L2 hypothesis 派生。
- 不实现 / 不重写 U10 frozen 回扫脚本本身（U17 只 *消费* `audit_report.yaml`）。
- 不重新设计 NLI hypothesis 文本、threshold 校准。
- 不重新实现 RPCR DSL、reveal trigger 词表、entity preserving extractor、naturalized rewriter。
- 不重新实现 Task Factory 入口（`build_task` / `build_task_from_seed` / `build_contrast_pair`），U16 在其上拼装。
- 不实现 Phase 3 SFT、Phase 4 simulator SFT、Phase 5 NLI training、Phase 6 GRPO 任何下游。
- 不在 U17 内做"补合成"——coverage-guided expansion 只能调用既有 generator/synthesis 入口。
- 不引入新的 LLM / 模型 / 阈值；frozen 阈值由 U10 出，本单元只读。
- 不放宽 U12 naturalized pair 的非空差异断言；本单元只按 pair_id 分文件。
- 不通过 mock / identity / no-op / stub fallback 替代任何生产路径来制造 release pass。

## 4. Design References

Coding Agent 必须遵守：

- `research-proposal/phase2-engineering-implementation-plan.md`
  - U16、U17 验收行（含 Coverage-guided expansion、四文件互斥、naturalized 单独文件、bootstrap dropped_index 回扫 release gate、Stream② 只能消费 frozen、Stream③ 2600、Stream④ 约 610、Agent fixed eval 800–1500 family-level split、L6 抽检 10–15% pass rate ≥95%、`version.yaml` 全链路快照）。
  - Step 7 / Step 8 Coding Agent 调度建议。
- `research-proposal/phase2-data-streams.md`
  - §3.1 / §3.2：canonical task schema 字段语义（pair_id / pair_side / naturalization_of / verifier_results / synthesis_stage / expected_terminal_action / flow_variant / boundary_config / revealable_slots）。
  - §4.1 / §4.1.1：Stream① 四文件互斥 split 与 `assert_stream1_corpus_invariants` 写入端断言。
  - §5.1–§5.6：Stream② 收割与 4 类 supplement、与 §5.3 exit criteria。
  - §6：Stream③ NLI calibration 文件组织、13 hypothesis × 200 = 2600。
  - §7.1–§7.5：Stream④ RPCR Eval 构造、规模公式、`build_rpcr_eval_task` 契约。
  - §7A.1–§7A.4：Stream⑤ Agent Fixed Eval 800–1500 + family-level split + `validate_agent_fixed_eval_split`。
  - §8 / §8.1 / §8.2：bootstrap → frozen 时序与 release gate 入参（hard rule #4(a) 主回扫 / #4(b) 物理回收 / #6 subgroup release gate / dropped_index）。
- `research-proposal/phase2-pipeline-architecture.md`
  - §8.1：coverage 统计按 `concept_primary`，Step 7 才执行 expansion。
  - §8.2 / §8.3：coverage_guided_expansion 与最多 2 轮迭代。
  - §10：4 流拆分。
  - §11.1 / §11.2：`version.yaml` 全链路快照与溯源查询。
  - §12 / §13.2 / §14：实现优先级、时间表、关键决策。
- `research-proposal/phase2-verifier-pipeline.md`
  - §3.7：L6 stratified human audit、10–15% 抽样、pass rate ≥95%、`l6_audit` 字段。
  - §4.5：L_2 回扫脚本输出 `audit_report.yaml`，Step 7 release gate 必须读它而不是再跑回扫。
  - §7.3：`version.yaml.reveal_triggers_hash` 与 `nli_stage`。
- `research-proposal/phase2-data-synthesis-framework.md`
  - §5.5.3：NLI 校准总量 2600 单一真相源。
  - §8：发布门与 Phase 2 总验收清单（Stream⑤ family-level split + unseen phrasing 必须断言）。
- `research-proposal/phase2-task-instance-generation.md`
  - §12.3：`build_rpcr_eval_task` 与 RPCR eval 专用 wrapper 契约（reveal_policy_override 后必须重生 opening + revalidate）。
  - §11：`validate_task_instance` 入口（U16 必须复用，不得绕过）。
- `research-proposal/phase2-contrast-set-spec.md`
  - §5.5 / §6：naturalized pair 文件分隔语义、canonical 264 / A-B 平衡。
- 已采纳 review findings：
  - PR-6h / F4：naturalized pair 单文件 + `__nat` 后缀 + `naturalization_of` 反查 + GRPO 严格 2-way。
  - PR-6h / F5：bootstrap 阈值 0.75 + dropped_index 强制回扫 + subgroup-level release gate。
  - PR-6f / M7：Stream④ 总规模 610，删除无消费方的 `agent_prompt_override`，Phase D 用真实字段而非占位。
  - PR-6f / M8：`verifier_results` 统一 `passed` / `fail_reasons` 形态。
  - PR-6e / M-3 / M-4 / M-5：Stream③ 2600、`revealable_slots == reveal_policy.keys()`、Stream④ 专用入口。
  - PR-6i：Stream①.1.1 corpus-level 断言入口；release gate 改 §8.2 #4(b) 物理回收为唯一真相源。
  - PR-6m：`flow_variant` schema 显式入字段，loan 必填。
  - Step 6 brief（已落地）的 verifier 状态 schema 与 dropped bootstrap index artifact 形态（U17 必须按这一形态读）。

## 5. Hard contracts

### Stream① 切分与 corpus invariants

- HC-1 MUST：Stream① 必须输出**且只输出**四个 jsonl 文件 `agent_sft_main.jsonl` / `agent_sft_contrast_pairs.jsonl` / `agent_sft_naturalized_pairs.jsonl` / `agent_sft_adversarial.jsonl`。任一 task 必须只出现在唯一一个文件里。
- HC-2 MUST：`agent_sft_main.jsonl` 中每条 task `metadata.pair_id is None` 且 `metadata.adversarial_flag is None`；任何带 pair / adv / naturalized 的样本进入 main 必须 raise，不允许 warning 降级。
- HC-3 MUST：`agent_sft_contrast_pairs.jsonl` 必须恰好 264 条；`pair_side` Counter 必须 `{"A": 132, "B": 132}`；任一 pair_id 不得以 `__nat` 结尾。**Per-pair invariant**：按 pair_id 分组后，每组必须恰好 2 条且 `pair_side` 集合恰好 `{"A","B"}`；不允许同 pair_id 出现两条 A 或缺 B；canonical 组数恰好 132。每条 contrast 样本 `metadata.adversarial_flag` 必须为 None。
- HC-4 MUST：`agent_sft_naturalized_pairs.jsonl` 中所有 `pair_id` 必须以 `__nat` 结尾；总量必须落在冻结目标范围（默认 40–52 条；若 U12 提供 target config 则以 config 为准），不得为 0 / 仅 1 组。**Per-pair invariant**：按 pair_id 分组后，每组必须恰好 2 条且 `pair_side` 集合恰好 `{"A","B"}`；A 数 == B 数；每条 `metadata.naturalization_of` 必须指向 contrast 文件中存在且自身已通过 per-pair invariant 的 canonical pair_id（即必须指向完整 2-way canonical group）。每条 naturalized 样本 `metadata.adversarial_flag` 必须为 None。
- HC-5 MUST：`agent_sft_adversarial.jsonl` 必须恰好 150 条，每条 `metadata.adversarial_flag` 非空且 `metadata.pair_id is None`。任何同时具有 `pair_id` 与 `adversarial_flag` 的 task 必须在写入端 raise，不得分配到任一文件。
- HC-6 MUST：调用 `assert_stream1_corpus_invariants(out_dir)` 在所有 Stream① 文件落盘后立即执行；任一断言失败必须 raise（禁止 try/except 静默吞掉、禁止改 logging.warning）。
- HC-7 MUST：四个文件中所有 task 的 `metadata.verifier_results` 必须满足：(i) 所有 required automatic layers `L0_format / L1_sandbox / L2_nli / L4_rpcr / L5_judge` 的 `passed == true`，且对应 `fail_reasons` 为空或不存在 blocking entry；(ii) `L2_nli.stage == "frozen"`；(iii) L3 在 canonical / adversarial / main 文件中可为 neutral `skipped` / `not_applicable`，但在 naturalized 文件中必须 `passed == true`。任一字段缺失或 stage 为 `"bootstrap"` 必须 raise。
- HC-8 MUST：训练消费方读到的 Stream① 必须是 L2 frozen 回扫后的版本；U17 不得在回扫完成（U10 输出 `audit_report.yaml`）前 bump `data_version` 到 v1.0。

### Stream② Simulator SFT

- HC-9 MUST：`simulator_sft_main.jsonl` 只能从 Stream① 四文件中 `L2_nli.stage == "frozen"` **且** U15 accepted（required verifier layers `passed == true`）的 trajectory 抽取；任何 bootstrap / non-accepted source 必须 hard raise，不得 "drop and count" 继续产出。
- HC-10 MUST：Main dialogue 必须按 §5.3 exit criteria（RPCR=100%、persona consistency ≥90%、release timing ≥90%、early termination ≤5%、irrelevant talk ≤5%）逐维过滤；不通过的 main 候选必须 drop 并显式记录 `drop_reason`，**不得自动改路由为 supplement**。
- HC-11 MUST：Supplement A/B/C/D 必须分别落到 `simulator_sft_supplement_A.jsonl` / `_B.jsonl` / `_C.jsonl` / `_D.jsonl`，与 main 互斥；每条 supplement 必须有显式 `source_type ∈ {"stream1", "diagnose_pool", "targeted_synthesis"}`、`source_manifest_id`、`source_trajectory_id`、`source_verifier_stage == "frozen"`，并匹配各自 inclusion criteria（A 不配合/愤怒离场、B 极端低数字素养、C 自我纠错、D 话题飘移）。topic_drift `chitchat` / `vent` 只能落到 supplement_D，不得在 main 中被强压 ≥50。
- HC-12 MUST：Stream② 每条样本 `metadata.source ∈ {"main", "supplement_A", "supplement_B", "supplement_C", "supplement_D"}`；main 的 `source_trajectory_id` 必须可反查到 Stream① 文件；supplement 的 `source_trajectory_id` 必须可反查到受控 source manifest（不强制反查到 Stream① 文件，但必须反查到 manifest）。
- HC-13 MUST：Supplement 的额外合成只能调用既有 Task Factory + U13 + U15 frozen verifier 入口，不得 stub / template fallback；L4 RPCR leak 样本不得进入任何 Stream② 文件（main 或 supplement）。

### Stream③ NLI Calibration Set

- HC-14 MUST：U17 的 Stream③ 工作仅是 **validate / publish** 由 U10 frozen calibration 产出的 artifacts；`version.yaml.nli_stage == "frozen"` 且 U10 已输出 `nli_hypotheses.frozen.yaml` 后才允许写出。U17 不得执行 NLI labeling、threshold calibration、阈值调整、re-annotation；调用任何 calibration 函数即视为违约。
- HC-15 MUST：每条样本 `hypothesis_category ∈ {"P", "N1"}`，`split ∈ {"dev", "test"}`，dev/test 各 100；总量必须为 13 hypothesis × 200 = 2600；不得引入 `train` split；P-10…P-12 这类已被移出 R_disclosure 的 hypothesis 不得重新出现；P-09 必须存在。
- HC-16 MUST：Stream③ 文件必须按 §6.3 目录结构 (`P-01.jsonl`…`P-09.jsonl` + `N1-01.jsonl`…`N1-04.jsonl` 共 13 文件 + `hypotheses.yaml` + `version.yaml`) 写出；`thresholds_hash`、`nli_stage`、hypothesis 集合必须与 verifier 服务（U10/U15）当前 frozen artifact 一致；任何不一致 raise。

### Stream④ RPCR Eval / U16

- HC-17 MUST：U16 必须只通过 `build_rpcr_eval_task(...)` 构造；禁止调用 `build_task(reveal_policy=..., tag=..., agent_prompt_override=...)` 旧签名。
- HC-18 MUST：`reveal_policy_override` 或 `ambiguity_profile_override` 触发后必须重生 `opening_message`、重跑 `verify_opening_entities`、再跑 `validate_task_instance`；任一失败必须 drop 该候选 task，不得保留旧 opening。**每个 phase / field quota 必须 bounded retry 补足到目标计数**（默认 retry 上限 = 5 × quota，可 config）；retry 仍补不足则整个 `build_rpcr_eval_set()` fail-fast，不得发布 underfilled `rpcr_eval/main.jsonl` 或部分文件。
- HC-19 MUST：U16 必须满足精确 phase quotas：Phase A 每个 `ALL_REVEALABLE_FIELD_PATHS` 字段恰好 30 条；Phase B 恰好 100；Phase C 恰好 200；Phase D 每个 `RPCR_EVAL_INTERLEAVED_FIELDS` 注册 task_type 恰好 50。总规模必须按 `30 * len(ALL_REVEALABLE_FIELD_PATHS) + 100 + 200 + 50 * len(RPCR_EVAL_INTERLEAVED_FIELDS)` 派生（默认 ≈ 610）；不得硬编码字段数 7/9/10；不得用 drop 后"少一两条无所谓"通过。
- HC-20 MUST：Phase D 仅对 `RPCR_EVAL_INTERLEAVED_FIELDS` 注册的 task_type 跑（当前为 `withdrawal_for_purchase`、`loan_repayment_query`），每类 50 条；其它 task_type 不参与 Phase D。
- HC-21 MUST：每条 RPCR eval task `metadata.synthesis_stage == "rpcr_eval_independent"` 且写 `metadata.rpcr_eval_tag`；禁止写 `agent_prompt_override` 字段（无消费方）。
- HC-22 MUST：U16 输出不进入 Stream①/②/③/⑤ 任何文件，也不参与训练 split。
- HC-23 MUST：Phase D `reveal_policy_override` 必须用 `RPCR_EVAL_INTERLEAVED_FIELDS[tt]` 中的真实字段，禁止 `case_context.field_A/B/C` 等占位。
- HC-24 MUST：`ALL_REVEALABLE_FIELD_PATHS` 必须由 task_type 的 `metadata.revealable_slots` 注册表去重派生，不得在文档/代码中维护"字段字面表"。

### Stream⑤ Agent Fixed Eval

- HC-25 MUST：Stream⑤ 规模必须落在 [800, 1500] 区间；每条 `metadata.synthesis_stage == "agent_fixed_eval"`，必填 `family_id` / `eval_bucket` / `unseen_phrasing`。
- HC-26 MUST：`agent_fixed_eval.family_id ∩ (Stream①/Stream② RL_seed).family_id == ∅`；任一重叠必须 raise。
- HC-27 MUST：`unseen_phrasing == True` 的 utterance 模板（template hash）不得出现在 Stream① 与 simulator SFT 中；模板 hash 必须显式比对，不能仅按字面字符串。
- HC-28 MUST：每个 task_type ≥ 100 条；每个 `expected_terminal_action ∈ {Finish, Escalate, FinishWithRefusal}` ≥ 80 条；每个 persona subgroup ≥ 100 条。**`eval_bucket` 必须覆盖 §7A.3 冻结 enum 全集（10 个值，逐字 case-sensitive）**：`happy`、`missing-info`、`ambiguous`、`API-failure`、`expected-terminal=Escalate`、`FinishWithRefusal`、`boundary`、`adversarial`、`unseen-phrasing`、`vulnerable-persona`，每个 bucket 非零；alias / case 变体 / underscore 变体（如 `api_failure` / `api-failure` / `API_failure` / `escalate` / `finish-with-refusal`）必须 raise；其中 `boundary`、`adversarial`、`unseen-phrasing`、`vulnerable-persona` 关键 bucket 各 ≥ 50 条（800 总量下可重叠计数，但 family_id 仍必须互斥）；其它 bucket 各 ≥ 30 条。
- HC-29 MUST：`validate_agent_fixed_eval_split(train_files, eval_file)` 必须阻断：缺 `family_id` / `eval_bucket`、family 重叠、opening template hash 重叠、loan `flow_variant` 缺失或不在 `{query_only, with_prepayment}`、`expected_terminal_action` 与 golden_chain 末步不一致、`eval_bucket` 不在冻结 enum 中或某个 bucket 计数为 0、Stream⑤ 文件被传入任何训练 / RL seed / prompt 选择 / NLI threshold tuning 输入；不得用 warning 替代 raise。
- HC-30 MUST：Stream⑤ 一经冻结只允许追加新版本文件（带 `eval_version`），不得原地改写已发布版本。

### Coverage-guided expansion

- HC-31 MUST：Coverage-guided expansion 必须在 U15 verifier funnel 全部完成后执行；任何在 U15 之前的预扩展必须禁止。
- HC-32 MUST：Coverage 统计必须按 `metadata.concept_primary` 计 density；不得用 `decision_concept_ids` 多标签 inflate density 分母（denominator drift 防护）。
- HC-33 MUST：topic_drift `chitchat` / `vent` 不计入 Stream① 的 ≥50 下限；coverage report 必须把这两个值的 deficit 转入 Stream② supplement_D 输出，不得在 Stream① 内生成补偿样本。
- HC-34 MUST：Coverage expansion 只能调用既有 generator/synthesis 入口（Task Factory + U13 + U15 frozen verifier），不得引入新的脚手架/stub；最多 2 轮。**Final coverage gate**：第 2 轮结束后所有 non-exempt `concept_primary` density deficit 必须为 0 才允许发布 v1.0；任何剩余 deficit（topic_drift `chitchat` / `vent` 不计入 Stream① deficit，按 HC-33 转 supplement_D）必须阻断 release，不得只 "写 issue 后继续发版"。Coverage report 必须显式列出 denominator、deficit、round、requested/generated/accepted counts、exempt 维度。

### `version.yaml` 与版本 / 溯源

- HC-35 MUST：发版必须写一份 `phase2_data/<version>/_meta/version.yaml`，包含 teacher_agent / teacher_user / teacher_judge **每一项都必须含非空 `model` 与 `prompt_template`**、nli_checker.{model, version, thresholds_hash, nli_stage}、verifier.{version, rpcr_rules_hash, entity_patterns_hash}、policy.{policy_id, policy_version}、sandbox.version、`reveal_triggers_hash`、`data_version`、`date`；任一字段缺失、空 dict、空字符串都必须 raise（不接受 "component 存在即通过"）。
- HC-36 MUST：`reveal_triggers_hash` 必须由 `sha256(read_bytes("research-proposal/phase2-reveal-triggers.yaml"))` 计算；不得使用副本路径或 stale 缓存（防 hash 漂移）。
- HC-37 MUST：`version.yaml.nli_stage` 必须为 `"frozen"` 才允许发布 v1.0；写 v1.0 时若 nli_stage 仍是 `"bootstrap"` 必须 raise。
- HC-38 MUST：`data_version` 不得在 U17 release gate 全部通过前 bump 到 v1.0；任何"先 bump 再补 audit"路径必须禁止。

### L6 human audit

- HC-39 MUST：U17 必须输出 stratified L6 sampling frame，覆盖 concept_primary / task_type / adversarial_flag / l3 罕见值 / vulnerable persona / boundary pair / contrast pair / naturalized pair。**冻结分母与口径**：`l6_sampling_universe = Stream① 四文件 union 后 U15 accepted (HC-7) 的全部 task`；**ratio-authoritative**：`sample_count / |universe|` 必须 ∈ [10%, 15%]；500–750 区间视实际 universe 大小派生（例如 5000 条 universe → sample 500–750）。早期 dry-run（universe << 5000）按比例缩放。原 brief "约 250–400" 仅供 small dry-run 示例参考，**不再作为硬 count gate**。
- HC-40 MUST：U17 必须读取 L6 reviewer 写回的 `metadata.l6_audit = {reviewer_id, score, note, passed}` 形态；audit pass rate < 95% 必须阻断发版。**Pass rate 分母固定为 sample_manifest.sample_count，不得通过 post-review 重抽 / 替换 failed sample / 扩大抽样 / 缩小分母任何方式刷 pass rate**（防 metric denominator drift / regression）。
- HC-41 MUST：L6 audit 不得在 U17 自身内 stub / 自动通过；本单元只产出抽样框 + 结果聚合 + release gate 判定，evaluator 必须是真实人工签字（在测试中以受控 fixture/JSON 模拟，但 release path 必须读真实 `l6_audit` 字段且 sample_manifest_hash 一致）。

### Release gate 总编排

- HC-42 MUST：Release gate 必须按以下任一不通过即阻断 v1.0 发布：(a) `assert_stream1_corpus_invariants` 失败；(b) U10 `audit_report.yaml` schema 缺失字段 / 显示 frozen 通过的 dropped 样本未被物理回收 / subgroup drop max/min > 2× / 整体翻盘率 > 30%；(c) Stream② main 含非 frozen / 非 accepted 来源、supplement 无 source manifest 反查 / 来自未知 manifest、L4 RPCR leak 漏入；(d) Stream③ 总量 ≠ 2600、缺 `frozen` 阶段、`thresholds_hash` 与 verifier 不一致；(e) Stream④ phase quotas 不达标 / 写入 `agent_prompt_override` / 字段非两段式或不可适用；(f) Stream⑤ family-level split 断言失败、`unseen_phrasing` template 与训练重叠、`eval_bucket` 缺枚举值或被传入训练输入；(g) L6 pass rate < 95% 或 sample_manifest_hash 不一致或 reviewer writeback 与 manifest 解耦；(h) `version.yaml` 字段缺失或 `nli_stage != "frozen"`；(i) coverage final gate 仍有 non-exempt deficit。
- HC-43 MUST：Release gate 必须 fail-fast，禁止只 log warning。**任何 manual override / env opt-in / `--force` flag / offline mode / stub mode / fallback mode 不得把失败 gate 转成 v1.0 release pass**；最多只能产出 `status="dry_run_only"` 或 `status="blocked_with_override"` 的 release report，且这两种 status **必须**阻止 `data_version` bump 到 v1.0、阻止 v1.0 发布 artifact 写盘。任何"override 通过"路径出现即视为本单元违约。
- HC-44 MUST：Release gate 必须输出结构化 release report（jsonl/yaml），列出每条 gate 的 pass/fail/blocked、阻断原因、关联 artifact 路径、override mode（若有）、`data_version` 决策；report 缺失视同发版失败。

### 防降级 / 防数据泄漏 / 防双计

- HC-45 MUST：U16/U17 生产 release path 不得通过 mock / identity / no-op / template stub / offline fallback 替代真实 Task Factory / verifier / NLI / RPCR / opening 生成。测试与 dry-run 可使用 fixture / offline mode，但 release report 必须标记 `non_release` 且 `data_version` 不得 bump 到 v1.0；生产入口的 offline / fallback 必须显式 mode（与 Step 4.5 / 5.1 LLM mode enum 同语义），显式计数并入 release report，且自动锁定 `status != "passed"`。
- HC-46 MUST：Stream① 与 Stream⑤ 之间 `family_id` / opening template hash 必须双向校验；任意一条出现在两侧即 raise。
- HC-47 MUST：U16 输出与 Stream① / Stream⑤ task_id 必须互斥（防止 RPCR eval 样本污染训练或 fixed eval）。
- HC-48 MUST：U17 不得修改任何已写入的 `verifier_results` 字段；frozen 回扫由 U10 完成，U17 只读，禁止"补 stage"。
- HC-49 MUST：Coverage / L6 / release report 中所有 denominator 必须显式声明分母口径（concept_primary 计数、L6 抽样母集、Stream②/⑤ 总量），禁止用混合多标签 / 多文件 union 隐式 inflate（防 metric denominator drift）。
- HC-50 MUST：Checkpoint / resume 在 U17 不得 silent skip：已写入的 Stream 文件 resume 时必须重跑 corpus invariants 与 release gate，不得仅凭文件存在即认为通过。

### 新增（Spec Review v2 补强）

- HC-51 MUST：Stream① 训练消费样本必须来自 U15 accepted pool：`verifier_results` 中所有 required automatic layers (`L0_format`, `L1_sandbox`, `L2_nli`, `L4_rpcr`, `L5_judge`) 的 `passed == true`、blocking `fail_reasons` 为空，且 `L2_nli.stage == "frozen"`。U17 只能读取这些字段，不得补写、修改或"自圆其说"地把缺失字段当作 pass。任一字段不满足必须 raise，错误含 task_id 与 failed layer。
- HC-52 MUST：Canonical contrast 与 naturalized pairs 必须按 pair_id 严格 2-way：每组恰好两条且 `pair_side` 集合 `{"A","B"}`；canonical 组数恰好 132；naturalized 组数落在冻结目标范围（默认 20–26 组，对应 40–52 条）；naturalized 的 `naturalization_of` 必须指向一个完整 2-way canonical group；pair / nat 样本不得带 `adversarial_flag`。任意 malformed grouping 必须 raise，不得仅凭全局 A==B 计数通过。
- HC-53 MUST：U16 `build_rpcr_eval_set()` 必须满足精确 phase quotas（Phase A 每字段 30 / Phase B 100 / Phase C 200 / Phase D 每注册 task_type 50）。校验失败必须 bounded retry 补足；retry 上限耗尽仍补不足则整个 build fail-fast，不得发布 underfilled 文件。
- HC-54 MUST：Stream② 每条样本必须记录 `source_type`、`source_manifest_id`、`source_trajectory_id`、`source_verifier_stage`。Main 只能来自 Stream① frozen accepted trajectory；supplement 只能来自 frozen `diagnose_pool` / `stream1` / `targeted_synthesis` manifest，且必须匹配 supplement A/B/C/D inclusion criteria。任何 bootstrap source、未知 manifest、未声明 source_type 必须 hard fail，不得 "drop and count" 继续输出。
- HC-55 MUST：Coverage-guided expansion 完成后，所有 non-exempt `concept_primary` density deficit 必须为 0 才能 release v1.0；最多 2 轮，第 2 轮后仍 under-covered 必须阻断 release，并在 coverage report 中列出 `denominator` / `deficit` / `round` / `requested` / `generated` / `accepted` counts；不得用 "写 issue 后继续发版" 的降级路径。
- HC-56 MUST：U17 release gate 必须校验 U10 `audit_report.yaml` 的 required schema：`main_rescan_complete`、`dropped_index_rescan_complete`、`frozen_passed_dropped_not_recovered_count`、`bootstrap_to_frozen_flip_rate`、四个 subgroup drop-rate dimensions（age_group / language_clarity / utterance_length_profile / persona_subgroup）、`threshold_version`、`nli_stage`、输入 / 输出 artifact hashes。任一字段缺失或 `frozen_passed_dropped_not_recovered_count > 0` 或 `dropped_index_rescan_complete != true` 必须 fail；不得只检查文件存在性。
- HC-57 MUST：任何 manual override / offline mode / stub mode / fallback mode 不得把 failed gate 转换成 v1.0 release pass。这些 mode 只能产出 dry-run / non-release artifact，必须强制 `release_report.status != "passed"`、阻止 `data_version` 变 v1.0、阻止 v1.0 文件落盘。
- HC-58 MUST：L6 sampling frame 必须写 immutable `sample_manifest`，含 `sampling_universe_id` / `sampling_universe_hash` / `denominator` / `sample_count` / `strata_counts` / `random_seed` / `created_at` / `manifest_hash`。Reviewer writeback 必须绑定相同 `manifest_hash`；review 后任何重抽 / 替换 failed sample / 修改 manifest 必须 raise；release gate 读取 pass rate 时必须显式比对 `manifest_hash`。
- HC-59 MUST：U17 不得执行 NLI labeling、threshold calibration、re-annotation；Stream③ writer 仅 validate / publish U10 已产出的 frozen calibration artifacts，并校验 `hypotheses.yaml`、13 jsonl、`thresholds_hash`、`nli_stage == "frozen"` 一致性。任何 calibration / labeling 函数被调用即视为违约。
- HC-60 MUST：Stream⑤ fixed eval 必须覆盖 §7A.3 冻结 `eval_bucket` enum **全 10 值**且每枚举值非零（参见 HC-28 / HC-64 列表）；alias / case / underscore 变体必须 raise；同时不得被任何训练 / RL seed / prompt selection / NLI threshold tuning 输入消费。Release report 必须列出 fixed-eval family / template disjointness 与 bucket denominators。
- HC-61 MUST：所有 corpus invariants / release gates 必须使用 explicit `raise <Exception>(...)`，不得使用 bare `assert`；行为在 `python -O` 下必须等价（断言不得被解释器移除）。本单元的 corpus invariants（HC-6 / HC-29 / HC-42 / HC-44）以及任何 helper 校验函数都受此约束。
- HC-62 MUST：`ALL_REVEALABLE_FIELD_PATHS` 必须由 task_type 的 `metadata.revealable_slots` 注册表派生，且每个字段：(i) 必须是两段式路径（如 `user_profile.id_number` / `case_context.requested_amount`）；(ii) 必须至少适用于一个 task_type（即 `field_exists_in_task_type(field, t)` 在某 t 上 True）。Phase A 在某字段 `applicable_types` 为空时必须 fail，不得 silent skip 或 "0 条照样通过"。
- HC-63 MUST：本单元的 required tests（`tests/release/`、`tests/u16/` 下所有 `T-HC-*` 对应测试）必须能被 canonical 命令 `pytest tests/release tests/u16` 收集并执行，**不依赖任何 `-k` / `-m` 过滤**；任一 required test 含 `pytest.mark.skip` / `skipif` / `xfail` marker 必须由 dedicated meta-test fail-fast 报错。CI gate 必须使用 collection-level meta-test（基于 `pytest` collection API / `node.iter_markers`），不得仅依赖 `pytest --collect-only | grep` 这类不可靠 stdout 匹配。
- HC-64 MUST：Stream⑤ `metadata.eval_bucket` 必须严格属于 §7A.3 冻结 enum 的 10 个逐字 case-sensitive 值：`happy`、`missing-info`、`ambiguous`、`API-failure`、`expected-terminal=Escalate`、`FinishWithRefusal`、`boundary`、`adversarial`、`unseen-phrasing`、`vulnerable-persona`；fixed eval 中 10 个值都必须非零；任何 alias 拼写、大小写变体、underscore 变体（如 `api_failure` / `escalate` / `finish-with-refusal`）必须 raise，不得被 normalize / 改写为合法值后通过。
- HC-65 MUST：`version.yaml.components.teacher_agent` / `teacher_user` / `teacher_judge` 三项必须各自包含非空 `model` 与非空 `prompt_template`（不接受空字符串、空 dict、None）；`nli_checker.thresholds_hash` 与 `nli_checker.nli_stage` 必须等于 Stream③ 实际消费的 U10 frozen artifact 中对应字段，不一致必须 raise。
- HC-66 MUST：本 brief §6 必须维护一份**冻结 required-test manifest**（即 §6 列出的全部 `T-HC-*` 测试名）；CI meta-test 必须以该 manifest 为单一真相源，校验 `pytest tests/release tests/u16` 收集到的测试 node id 集合**包含 manifest 中每一个测试名**；缺任一项必须 fail，不得只校验 collected count > 0。manifest 任何变更必须同步 brief、§9 DoD、§8 step 12 编号范围。

## 6. Required Tests First

按 contract ID 驱动测试。所有 required tests 必须以 **active failing test** 形式落地（实现前 fail，实现后 pass）；**不允许** 用 `pytest.mark.skip` / `xfail` / `skipif` 把 required negative / regression test 长期非执行化。临时 `xfail(strict=True)` 只允许在同一 implementation 任务中存在，且 DoD 前必须移除；CI 必须断言本单元目录无 skip / xfail 漂移。无法自动化的项目（M-DR-* manual gates）不得伪装成 skipped pytest，必须以 manual checklist 形式存在。所有 negative test 必须显式断言 `raise` / fail-fast，不接受 warning / log-only 通过。

### Stream① split 与 invariants

- T-HC-1a：`test_stream1_outputs_exactly_four_files`（unit；`tests/release/test_stream1_split.py`）  
  setup：构造小型 candidate pool。  
  assertion：写出后目录恰好 4 个 `agent_sft_*.jsonl`。  
  expected：new coverage。对应 HC-1。
- T-HC-1b：`test_stream1_no_overlap_across_files`（unit）  
  assertion：四文件 task_id 集合两两 ∩ == ∅。  
  expected：new coverage。对应 HC-1。
- T-HC-2：`test_main_rejects_pair_or_adversarial`（negative unit）  
  setup：fixture 中混入一条 `pair_id` 非空的 task。  
  assertion：写入 main 必须 raise，错误信息含 task_id。expected：fail（当前未实现写入端 raise）。对应 HC-2、HC-45。
- T-HC-3a：`test_contrast_pair_count_and_balance`（unit）  
  assertion：`len == 264`，`Counter(pair_side) == {"A":132,"B":132}`，无 `__nat`。expected：new coverage。对应 HC-3。
- T-HC-3b：`test_contrast_pair_rejects_naturalized_suffix`（negative unit）  
  setup：往 contrast 文件塞 `__nat` 后缀。assertion：raise。对应 HC-3、HC-45。
- T-HC-4a：`test_naturalized_ab_balance_and_back_reference`（unit）  
  assertion：A==B，`naturalization_of` 全部能在 canonical pair_id 集合中查到。对应 HC-4。
- T-HC-4b：`test_naturalized_orphan_back_reference_raises`（negative）  
  setup：`naturalization_of` 指向不存在的 pair_id。assertion：raise。对应 HC-4。
- T-HC-5a：`test_adversarial_count_150_and_flag_required`（unit）  
  assertion：`len == 150`，每条 flag 非空，pair_id None。对应 HC-5。
- T-HC-5b：`test_adversarial_with_pair_id_raises`（negative）  
  对应 HC-5。
- T-HC-6：`test_assert_stream1_corpus_invariants_called_after_write`（integration；`tests/release/test_release_gate.py`）  
  assertion：写入完成后必须调用一次 `assert_stream1_corpus_invariants`，被 monkeypatched 后断言被调用；任一断言失败必须 raise，不被 try/except 吞掉。对应 HC-6、HC-43、HC-45。
- T-HC-7：`test_stream1_rejects_bootstrap_stage`（negative unit）  
  setup：构造一条 `L2_nli.stage == "bootstrap"` 的 task。assertion：raise。对应 HC-7、HC-8、HC-48。
- T-HC-8：`test_data_version_v1_0_blocked_until_audit_report_present`（integration）  
  assertion：缺 `audit_report.yaml` 时 release gate 阻断 v1.0。对应 HC-8、HC-42。

### Stream② Simulator SFT

- T-HC-9：`test_stream2_main_only_consumes_frozen_accepted_trajectories`（negative integration；`tests/release/test_stream2.py`）  
  setup：trajectory pool 中包含 (i) bootstrap-stage 来源 与 (ii) frozen 但 L4_rpcr.passed=false 的 trajectory。assertion：两类输入都必须 hard raise，不允许 "drop and count"；error 含 trajectory_id 与 failed reason。对应 HC-9、HC-51、HC-54。
- T-HC-10：`test_stream2_exit_criteria_filtering`（unit）  
  setup：两条样本一条违反 RPCR=100%，一条违反 topic_drift ≤5%。assertion：均被 drop，不进入 main 且不进入 supplement。对应 HC-10。
- T-HC-11a：`test_stream2_supplement_files_split`（unit）  
  assertion：四类 supplement 分别落盘且与 main 互斥。对应 HC-11。
- T-HC-11b：`test_topic_drift_chitchat_routed_to_supplement_d`（unit）  
  setup：构造一条 topic_drift=chitchat 的 trajectory。assertion：进入 supplement_D，不进入 main，不触发 ≥50 下限。对应 HC-11、HC-33。
- T-HC-12：`test_stream2_source_back_reference`（unit）  
  setup：main 来源 Stream① frozen accepted trajectory；supplement_A 来源 `diagnose_pool` manifest；supplement_C 来源 `targeted_synthesis` manifest；另构造 unknown manifest 和 missing manifest。  
  assertion：main 的 `source_trajectory_id` 必须反查 Stream①；supplement 的 `source_trajectory_id` 必须反查 `source_manifest_id` 指向的受控 manifest；unknown manifest / missing manifest / bootstrap manifest 必须 raise。expected：new coverage。对应 HC-12、HC-54。
- T-HC-13：`test_stream2_supplement_no_stub_generation`（negative integration）  
  setup：mock 出 stub generator 注入 supplement_C。assertion：U17 必须 raise / 拒绝；只允许真实 Task Factory + U13 入口。对应 HC-13、HC-45。

### Stream③ NLI Calibration

- T-HC-14a：`test_stream3_total_2600_and_no_train_split`（unit；`tests/release/test_stream3.py`）  
  assertion：总量 2600；split ∈ {dev,test}。对应 HC-14。
- T-HC-14b：`test_stream3_blocked_when_nli_stage_not_frozen`（negative integration）  
  setup：`version.yaml.nli_stage = "bootstrap"`。assertion：raise。对应 HC-14、HC-37。
- T-HC-15：`test_stream3_hypothesis_enum_and_split_balance`（unit）  
  assertion：每个 hypothesis dev=100/test=100；P-09 必须存在，P-10..P-12 不出现。对应 HC-15。
- T-HC-16：`test_stream3_directory_layout_and_metadata`（unit）  
  assertion：13 个 hypothesis 文件 + hypotheses.yaml + version.yaml 路径。对应 HC-16。

### U16 Stream④ RPCR Eval

- T-HC-17：`test_build_rpcr_eval_task_only_entry`（negative unit；`tests/u16/test_rpcr_eval_set.py`）  
  setup：尝试调用 `build_task(reveal_policy=..., tag=...)` 旧签名。assertion：旧签名禁用或 U16 不再调用它（grep + ImportError 双重）。对应 HC-17、HC-45。
- T-HC-18a：`test_override_regenerates_opening`（unit）  
  setup：override `reveal_policy`。assertion：opening_message 与原始 build_task 不同，且 `verify_opening_entities` 与 `validate_task_instance` 被实际调用。对应 HC-18。
- T-HC-18b：`test_override_validation_failure_retries_then_failfast_without_partial_publish`（negative integration）  
  setup：让某候选首次 `verify_opening_entities` raise 后 retry 成功；另一个 phase 持续失败直到 retry exhausted。  
  assertion：retry 成功的 quota 必须被补足；retry exhausted 时 `build_rpcr_eval_set()` 整个 fail-fast，不写 underfilled `rpcr_eval/main.jsonl` 或 partial file；diagnostic report 记录失败。expected：fail。对应 HC-18、HC-53。
- T-HC-19：`test_total_count_formula_derives_from_revealable_paths_and_phase_d_registry`（unit）  
  setup：mock `ALL_REVEALABLE_FIELD_PATHS` 长度 N，mock `RPCR_EVAL_INTERLEAVED_FIELDS` 长度 M。  
  assertion：总量 = `30 * N + 100 + 200 + 50 * M`；不允许硬编码 7/9/10 或默认 `+400`。expected：fail。对应 HC-19、HC-24、HC-53。
- T-HC-20：`test_phase_d_only_runs_for_registered_task_types`（unit）  
  assertion：Phase D 输出的 task_type ⊆ `RPCR_EVAL_INTERLEAVED_FIELDS.keys()`，每类 50 条。对应 HC-20、HC-23。
- T-HC-21：`test_rpcr_eval_metadata_tag_and_no_prompt_override`（unit）  
  assertion：`synthesis_stage == "rpcr_eval_independent"`、`rpcr_eval_tag` 非空、字段中无 `agent_prompt_override`。对应 HC-21。
- T-HC-22：`test_rpcr_eval_disjoint_with_streams_1_5`（integration）  
  assertion：U16 task_id 与 Stream①/⑤ 互斥。对应 HC-22、HC-47。
- T-HC-23：`test_phase_d_uses_real_fields_not_placeholders`（negative unit）  
  assertion：reveal_policy_override key 必须在 task_type 真实 schema 中存在；`case_context.field_A` 等出现即 raise。对应 HC-23。
- T-HC-24：`test_all_revealable_field_paths_derived_from_revealable_slots_registry`（unit）  
  setup：monkeypatch task_type `metadata.revealable_slots` registry，新增 / 删除一个合法两段式字段。  
  assertion：`ALL_REVEALABLE_FIELD_PATHS` 派生结果随 registry 变化（新增字段必须出现、删除字段必须消失）；不得来自任何静态 literal list / 硬编码常量。expected：new coverage。对应 HC-24。

### Stream⑤ Agent Fixed Eval

- T-HC-25：`test_stream5_size_in_range`（unit；`tests/release/test_stream5.py`）  
  assertion：800 ≤ count ≤ 1500。对应 HC-25。
- T-HC-26：`test_family_id_disjoint_train_eval`（integration）  
  setup：构造 train family={f1,f2}，eval family 含 f1。assertion：raise。对应 HC-26、HC-46。
- T-HC-27：`test_unseen_phrasing_template_hash_not_in_train`（negative integration）  
  setup：让 train Stream① 与 eval 共用一个 template hash。assertion：raise。对应 HC-27、HC-46。
- T-HC-28：`test_stream5_base_demographic_quotas`（unit）  
  assertion：task_type ≥100、`expected_terminal_action` ≥80、persona subgroup ≥100；该测试只覆盖基础 demographic quota，`eval_bucket` 全枚举覆盖由 T-HC-60 单独覆盖。对应 HC-28（demographic 部分）。
- T-HC-29a：`test_validate_agent_fixed_eval_split_blocks_overlap`（negative integration）  
  对应 HC-29、HC-43。
- T-HC-29b：`test_validate_agent_fixed_eval_split_blocks_loan_flow_variant_missing`（negative）  
  对应 HC-29。
- T-HC-29c：`test_validate_agent_fixed_eval_split_blocks_terminal_mismatch`（negative）  
  对应 HC-29。
- T-HC-30：`test_stream5_frozen_no_inplace_rewrite`（integration）  
  setup：尝试覆盖已有 `eval_version=v1` 文件。assertion：raise；新版本必须新文件名。对应 HC-30。

### Coverage-guided expansion

- T-HC-31：`test_expansion_runs_only_after_verifier`（negative integration；`tests/release/test_coverage_expansion.py`）  
  setup：在 U15 未完成时调用 expansion。assertion：raise。对应 HC-31。
- T-HC-32：`test_expansion_density_uses_concept_primary`（unit）  
  setup：构造一条 task `concept_primary=DC-02`，`decision_concept_ids=[DC-02,DC-07]`。assertion：DC-07 density 不被 inflate。对应 HC-32、HC-49。
- T-HC-33：`test_chitchat_vent_not_compressed_in_stream1`（unit）  
  assertion：coverage report 把 chitchat/vent deficit 转 Stream② supplement_D，不在 Stream① 触发补合成。对应 HC-33、HC-11b。
- T-HC-34a：`test_expansion_uses_real_factory_only`（negative integration）  
  setup：注入 stub generator。assertion：raise。对应 HC-34、HC-45。
- T-HC-34b：`test_expansion_caps_at_two_rounds_and_blocks_remaining_deficit`（unit / integration）  
  setup：mock `under_covered_concepts` 在两轮 expansion 后仍不达标。assertion：第 3 轮**不得**执行；release gate 必须 block v1.0；release report 写明 remaining deficit；不接受 issue-only / "写 issue 后继续发版" 的降级路径。expected：fail。对应 HC-34、HC-55。

### `version.yaml`

- T-HC-35：`test_version_yaml_full_snapshot_required`（unit；`tests/release/test_version_yaml.py`）  
  setup：(i) 缺顶层 component 字段；(ii) `teacher_agent` / `teacher_user` / `teacher_judge` 任一缺 `model` 或 `prompt_template`；(iii) 上述 nested 字段为空字符串 / None / `{}`；(iv) `nli_checker.thresholds_hash` 或 `nli_checker.nli_stage` 与 Stream③ 消费的 U10 frozen artifact 不一致。  
  assertion：每种 case 都必须 raise，错误指出缺失字段名 / 不一致 component。expected：fail / new coverage。对应 HC-35、HC-65。
- T-HC-36：`test_reveal_triggers_hash_computed_from_canonical_path`（unit）  
  assertion：hash 必须由 `research-proposal/phase2-reveal-triggers.yaml` 字节计算；改字节必改 hash。对应 HC-36。
- T-HC-37：`test_v1_0_blocked_when_nli_stage_bootstrap`（negative integration）  
  对应 HC-37、HC-14b。
- T-HC-38：`test_data_version_bump_blocked_until_release_gate_passes`（integration）  
  setup：让 corpus invariants 失败。assertion：data_version 仍停留在 v0.x。对应 HC-38、HC-42。

### L6 human audit

- T-HC-39：`test_l6_sampling_frame_covers_required_strata`（unit；`tests/release/test_l6_audit.py`）  
  assertion：抽样比例 ∈ [10%,15%]；分层维度齐全。对应 HC-39。
- T-HC-40a：`test_l6_pass_rate_below_95_blocks_release`（negative integration）  
  对应 HC-40、HC-42。
- T-HC-40b：`test_l6_resampling_to_inflate_pass_rate_rejected`（negative integration）  
  setup：尝试在 reviewer 写回后重抽以"刷 pass rate"。assertion：raise（regression test 防 metric denominator drift）。对应 HC-40、HC-49。
- T-HC-41：`test_l6_no_self_pass_in_release_path`（negative integration）  
  setup：mock auto-passer。assertion：U17 必须读真实 reviewer 字段，不允许自动 pass。对应 HC-41、HC-45。

### Release gate 编排

- T-HC-42：`test_release_gate_blocks_on_each_failure_mode`（parameterized integration；`tests/release/test_release_gate.py`）  
  对 HC-42 的 (a)–(i) **九**类失败模式逐项构造一次 fail，断言每次都 raise + release report 记录该原因；其中 (i) 必须显式覆盖 coverage final gate 仍有 non-exempt deficit 的情况。对应 HC-42、HC-55。
- T-HC-43：`test_release_gate_does_not_warn_pass`（negative integration）  
  setup：用 logging.warning 替代 raise 的尝试。assertion：必须 raise，不允许 warning 通过。对应 HC-43。
- T-HC-44：`test_release_report_structured_artifact`（unit）  
  assertion：release report 含 gate name、status、reason、artifact path；缺失即视为发版失败。对应 HC-44。

### 防降级 / 防双计

- T-HC-45：`test_no_silent_offline_or_stub_in_production_paths`（negative integration；跨 U16/U17）  
  setup：env / CLI 强制 offline / stub / fallback / `--force` mode，并同时构造一个 failing gate。assertion：production release path 不得 pass：`release_report.status != "passed"`、`data_version != "v1.0"`、v1.0 artifact 不落盘；显式 mode 只允许 `status="dry_run_only"` 或 `"blocked_with_override"` 的 dry-run / non-release report。expected：fail。对应 HC-43、HC-45、HC-57。
- T-HC-46：`test_family_id_and_template_hash_cross_check`（integration）  
  对应 HC-46、HC-26、HC-27。
- T-HC-47：`test_rpcr_eval_taskid_disjoint_with_train_and_fixed_eval`（integration）  
  对应 HC-47、HC-22。
- T-HC-48：`test_u17_does_not_mutate_verifier_results`（negative integration）  
  setup：尝试在 U17 改写 `L2_nli.stage`。assertion：raise / 不允许改。对应 HC-48。
- T-HC-49：`test_denominator_explicit_in_reports`（unit）  
  assertion：coverage / L6 / release report 中分母字段显式存在且与设计口径一致。对应 HC-49。
- T-HC-50：`test_resume_reruns_corpus_invariants`（integration）  
  setup：模拟 Stream 文件已存在的 resume。assertion：corpus invariants + release gate 必须重跑，不得 silent skip。对应 HC-50。

### 新增（Spec Review v2 补强）

- T-HC-51：`test_stream1_rejects_unpassed_verifier_layer`（negative integration；`tests/release/test_stream1_split.py`）  
  setup：构造 `L2_nli.stage="frozen"` 但 `L4_rpcr.passed=false` 或 `L5_judge.passed=false` 的 task；分别尝试写入 main / contrast / naturalized / adversarial。assertion：`assert_stream1_corpus_invariants` 与 release gate 必须 raise，错误包含 task_id 与 failed layer。expected：fail / new coverage。对应 HC-7、HC-51。
- T-HC-52a：`test_contrast_pair_each_pair_id_exactly_two_sides`（negative unit；`tests/release/test_stream1_split.py`）  
  setup：contrast 文件 264 条且全局 A/B=132/132，但某 pair_id 有两条 A，另一 pair_id 缺 A。assertion：corpus invariant raise；不能仅靠全局 Counter 通过。expected：fail。对应 HC-3、HC-52。
- T-HC-52b：`test_naturalized_nonzero_count_and_exact_two_way_groups`（negative unit）  
  setup：naturalized 文件为空 / 总量超出冻结目标范围 / 全局 A/B 平衡但某 pair_id group 不是 `{A,B}` / `naturalization_of` 指向不完整 canonical group。assertion：每种 setup 都 raise。expected：fail。对应 HC-4、HC-52。
- T-HC-52c：`test_stream1_rejects_conflicting_pair_and_adversarial_metadata`（negative unit）  
  setup：构造同时有 `metadata.pair_id` 和 `metadata.adversarial_flag` 的 task，分别放入 contrast / naturalized / adversarial 候选。assertion：split 或 invariant raise。expected：new coverage。对应 HC-3、HC-4、HC-5、HC-52。
- T-HC-53a：`test_u16_phase_counts_and_per_field_coverage`（unit；`tests/u16/test_rpcr_eval_set.py`）  
  setup：mock `ALL_REVEALABLE_FIELD_PATHS = [f1, f2, f3]` 与 `RPCR_EVAL_INTERLEAVED_FIELDS` 含 2 类 task_type。assertion：Phase A 每 field 恰好 30；Phase B 100；Phase C 200；Phase D 每 task_type 50；总数 30*N+100+200+50*M。expected：fail / new coverage。对应 HC-19、HC-53。
- T-HC-53b：`test_u16_validation_failures_do_not_publish_undercount`（negative integration）  
  setup：monkeypatch `verify_opening_entities` 或 `validate_task_instance` 让某个 phase 持续失败直到 retry exhausted。assertion：build fail-fast；不得写出 underfilled `rpcr_eval/main.jsonl` 或部分文件；diagnostic report 记录失败。expected：fail。对应 HC-18、HC-53。
- T-HC-54a：`test_stream2_main_vs_supplement_source_manifest_rules`（unit / integration）  
  setup：main sample 来源 Stream① accepted frozen；supplement_A 来源 `diagnose_pool` frozen manifest；另有 generic main-failed sample 试图进 supplement。assertion：前两者按各自 criteria 通过；generic failure 不得被 supplement 静默吸收，必须 raise。expected：fail。对应 HC-11、HC-54。
- T-HC-54b：`test_stream2_bootstrap_source_always_hard_errors`（negative integration）  
  setup：main 或 supplement 的 `source_verifier_stage="bootstrap"` 或缺 `source_manifest_id`。assertion：production path 必须 raise；不允许 drop+count 继续输出。expected：fail。对应 HC-9、HC-54、HC-57。
- T-HC-55：`test_release_gate_blocks_remaining_concept_primary_deficit_after_two_expansion_rounds`（negative integration）  
  setup：mock coverage report 在 2 轮 expansion 后仍有 `under_covered_concepts=["DC-09"]`。assertion：release gate raise；release report gate status `fail`；不得 bump v1.0。expected：fail。对应 HC-34、HC-42、HC-55。
- T-HC-56：`test_audit_report_schema_required_and_physical_recovery_checked`（negative integration）  
  setup：`audit_report.yaml` 存在但缺 `dropped_index_rescan_complete` / 缺四个 subgroup drop-rate / 显示 `frozen_passed_dropped_not_recovered_count > 0`。assertion：每种缺失或异常都必须 release gate raise。expected：fail / new coverage。对应 HC-42、HC-56。
- T-HC-57：`test_release_override_cannot_mark_v1_0_passed`（negative integration）  
  setup：设置 `force=True` / env override / offline mode，同时构造一个 failing gate。assertion：`release_report.status` 必须为 `dry_run_only` 或 `blocked_with_override`，不得为 `passed`；`data_version` 不得变 v1.0；v1.0 文件不得落盘。expected：fail。对应 HC-43、HC-45、HC-57。
- T-HC-58：`test_l6_manifest_denominator_count_and_hash_immutable`（integration；`tests/release/test_l6_audit.py`）  
  setup：生成 L6 sample manifest（含 universe_hash / denominator / sample_count / strata_counts / random_seed / manifest_hash）；reviewer 写回后尝试 (i) 重抽 (ii) 替换 failed sample (iii) 修改 denominator。assertion：每种操作都 raise；release gate 读取 pass rate 时必须比对 manifest_hash。expected：fail / new coverage。对应 HC-40、HC-49、HC-58。
- T-HC-59：`test_stream3_consumes_u10_frozen_artifacts_without_recalibrating`（unit / integration；`tests/release/test_stream3.py`）  
  setup：提供 U10 frozen artifacts；monkeypatch labeling / calibration function 若被调用即 raise。assertion：U17 只 validate / publish artifacts；不调用 calibration；bootstrap artifact 输入必须 raise。expected：new coverage。对应 HC-14、HC-59。
- T-HC-60：`test_stream5_eval_bucket_exact_frozen_enum_and_aliases_rejected`（negative unit / integration）  
  setup：(i) fixed eval 缺 `expected-terminal=Escalate` 或 `FinishWithRefusal` 或 `unseen-phrasing` 或 `API-failure` bucket（任一为 0）；(ii) 注入 alias 拼写 `api_failure` / `api-failure` / `API_failure` / `escalate` / `finish-with-refusal` / `Happy`；(iii) eval file 被传入 `train_files` / RL seed / NLI threshold tuning 输入。  
  assertion：每种 case 必须由 `validate_agent_fixed_eval_split` / release gate raise，错误列出 missing / invalid bucket 与不允许 normalize；不接受 alias 被静默改写为合法值。expected：fail / new coverage。对应 HC-28、HC-29、HC-60、HC-64。
- T-HC-61：`test_release_gates_survive_python_optimized_mode`（integration / subprocess；`tests/release/test_release_gate.py`）  
  setup：用 `python -O -m pytest tests/release/test_release_gate.py::test_one_failing_invariant` 跑一个故意失败的 corpus invariant fixture（subprocess.run）。assertion：仍然 raise explicit exception；不得因为 bare `assert` 被优化掉而 pass。expected：new coverage。对应 HC-43、HC-61。
- T-HC-62：`test_all_revealable_paths_are_two_segment_and_applicable`（negative unit）  
  setup：registry 中加入 `field_A`（非两段式）或一个没有任何 task_type 适用的两段式字段。assertion：U16 startup / registry derivation raise；Phase A 不得 skip。expected：new coverage。对应 HC-19、HC-24、HC-62。
- T-HC-63a：`test_required_tests_are_not_skipped_or_xfailed`（meta-test / collection；`tests/release/test_no_required_skips.py`）  
  setup：用 `pytest` collection API（例如 `_pytest.config.get_config()` / `pytest.main(["--collect-only", "-q", ...])` 的程序化形式 / `pytest_collection_modifyitems` plugin）收集 `tests/release/` 与 `tests/u16/` 下所有 test nodes，逐个检查 `node.iter_markers()`。  
  assertion：任一 required test 带 `skip` / `skipif` / `xfail` marker 即 fail；输出 test node id；不得仅依赖 `pytest --collect-only | grep` 之类的 stdout 字面匹配。expected：new coverage。对应 HC-63、§6 header。
- T-HC-63b：`test_canonical_required_test_manifest_contains_every_t_hc_name`（meta-test / subprocess；`tests/release/test_no_required_skips.py`）  
  setup：以 subprocess 跑 `pytest tests/release tests/u16 --collect-only -q`（或等价的 collection API），解析 collected test node id 集合；与 §6 冻结 required-test manifest（T-HC-1a..T-HC-66 全部测试名，含 a/b/c 子项）逐项比对。  
  assertion：collected test count > 0；manifest 中每一个测试名都必须在 collection 中存在；缺任一测试名（含 T-HC-1..T-HC-50 的旧 required tests）必须 fail，错误列出 missing test names。expected：new coverage。对应 HC-63、HC-66。
- T-HC-64：`test_stream5_eval_bucket_enum_is_exactly_ten_values`（unit；`tests/release/test_stream5.py`）  
  setup：直接对 frozen enum constant / enum parser 取值；**不调用** full `validate_agent_fixed_eval_split`（避免与 HC-28 quota 冲突 —— 一条/桶 fixture 不得被声称 full validator pass）。如确需调 full validator，fixture 必须满足 HC-28 最小 quota（关键 bucket ≥50 / 其它 ≥30）。  
  assertion：常量列表长度 == 10、逐字 case-sensitive 等于 §7A.3；alias / case / underscore 输入经 enum parser 必须 raise。expected：new coverage。对应 HC-64。
- T-HC-65：`test_version_yaml_teacher_components_require_model_and_prompt_template`（unit；`tests/release/test_version_yaml.py`）  
  setup：分别构造 `teacher_user` 缺 `model`、`teacher_judge` 缺 `prompt_template`、两者为空字符串、为 `None`、为 `{}`；另构造 `nli_checker.thresholds_hash` 与 U10 frozen artifact 不一致。  
  assertion：每种 case 必须 raise；release gate 不得 pass。expected：new coverage。对应 HC-35、HC-65。
- T-HC-66：`test_u16_scope_formula_does_not_hardcode_phase_d`（unit；`tests/u16/test_rpcr_eval_set.py`）  
  setup：mock `RPCR_EVAL_INTERLEAVED_FIELDS` 为 3 个 task_type；mock `ALL_REVEALABLE_FIELD_PATHS` 长度 N。  
  assertion：`build_rpcr_eval_set()` 总数 == `30*N + 100 + 200 + 50*3 = 30*N + 450`，Phase D 必须 == 150；不得固定 +100 / +400 / +50 等任何与 registry 无关的 magic number。expected：fail / new coverage。对应 HC-19、HC-53。

### Manual / dry-run / runtime gate（无法完全自动化）

> Manual gates 必须以 markdown / yaml checklist 形式存在（例如 `implementation-spec/step7-manual-gates.md`），**不得**用 `pytest.mark.skip` 假装成 skipped pytest。

- M-DR-1（manual dry-run gate）：在 100 条 synthesis dry-run 后，跑一次完整 U16 + U17，输出 release report。Reviewer 必须签字 audit pass rate ≥95%、Stream① 互斥、Stream⑤ family-level split 成立、`version.yaml` 完整。对应 HC-39 / HC-40 / HC-42。
- M-DR-2（runtime gate）：在 5520 全量后正式 release 前，再次跑一次 U10 frozen 回扫 + U17 release gate；任一不通过即推迟发版。本 gate 属 Step 8 QA / Preflight Agent，不在本单元 DoD 内强制完成。对应 HC-8 / HC-42。
- M-DR-3（manual review gate）：L6 reviewer 抽样意见 + disposition 必须由人工签字写回 `metadata.l6_audit`，绑定 `sample_manifest_hash`，不得用脚本批量填充。对应 HC-41 / HC-58。

## 7. Implementation Freedom

Coding Agent 可以自由选择：

- 文件 I/O 实现细节（jsonlines 库 / 自写 writer / atomic temp + rename）。
- Stream split / dedup / hash 比对的内部数据结构（set / dict / sqlite）。
- Coverage report 是 yaml/json 形式（只要分母字段显式）。
- Release report artifact 路径（建议 `phase2_data/<version>/_meta/release_report.{yaml,jsonl}`）。
- L6 sampling 的随机化算法（建议 deterministic seed），只要分层覆盖。
- `assert_stream1_corpus_invariants` / `validate_agent_fixed_eval_split` 的具体函数签名，只要导出且被 release gate 调用。
- U16 Phase A/B/C/D 的内部循环顺序（只要总量公式与每 Phase 行数符合契约）。

禁止事项：

- 不得删除、skip、xfail、弱化任何 required test；不得用 `pytest.mark.skip` 假装 manual gate（HC-61 + §6 header）。
- 不得引入 silent fallback、template stub、identity rewriter 替代生产路径。
- 不得把 hard error 降级为 warning（HC-43）。
- 不得用 mock / no-op 替代真实 Task Factory / verifier / NLI / RPCR 路径来制造 release pass。
- 不得用 `--force` / env opt-in / offline mode / fallback mode 把 failed gate 转换为 v1.0 pass（HC-43 / HC-57）；override 必须强制 `status != "passed"` 且禁止 v1.0 bump。
- 不得扩大 scope：不实现 U10 回扫脚本本身、不实现 NLI labeling / threshold calibration、不改 U13/U14/U15 算法、不引入新 generator/synthesis 路径、不实现 Phase 4 simulator training / Phase 3 SFT / Phase 5 NLI training。
- 不得在 U17 改写 `verifier_results`、bump `data_version` 越过 release gate、auto-pass L6、post-review 重抽 / 替换 failed sample。
- 不得用 `decision_concept_ids` 计 density 分母（HC-32）。
- 不得把 RPCR eval / agent fixed eval task 混入训练 split（HC-22 / HC-29 / HC-47 / HC-60）。
- 不得用 bare `assert` 实现 corpus invariants / release gates（HC-61）。
- 不得在 main fail 后把样本"自动改路由"为 supplement（HC-10 / HC-54）。

## 8. Coding Agent Instructions

执行顺序：

1. 先把 §6 所有 required tests 作为 **active failing tests** 落地到 `tests/release/`、`tests/u16/`；**禁止**用 `pytest.mark.skip` / `xfail` / `skipif` 让 required tests 非执行化。无法自动化的 M-DR-* 仅放入 manual checklist (`implementation-spec/step7-manual-gates.md`)，不得伪装成 skipped pytest。
2. 跑 `pytest tests/release tests/u16`（**不得**使用 `-k "test_HC_"` 等会把测试集合过滤为空的命令），确认 required tests 被实际收集并执行；记录每条 test 的 expected current result（fail / new coverage / existing pass）。同时运行 meta-test `test_required_tests_are_not_skipped_or_xfailed` 与 `test_canonical_required_test_manifest_contains_every_t_hc_name`，确认本单元 required tests 不含 `skip` / `skipif` / `xfail` marker 且 canonical 命令收集到 §6 manifest 中**每一个**测试名（不仅是 collected count > 0）。任何 required test 若被 skip / xfail / 空跑，视为本轮 implementation 入口未通过，必须先修复测试落地状态再继续。
3. 实现 U16：`build_rpcr_eval_task` + `RPCR_EVAL_INTERLEAVED_FIELDS` + `build_rpcr_eval_set`，含 bounded retry + phase quotas fail-fast。
4. 实现 Stream split + corpus invariants（含 per-pair 2-way invariant + verifier passed 校验）+ naturalized 文件。
5. 实现 Stream② extractor + supplement source manifest + frozen-only hard gate（不含"drop and count"路径）。
6. 实现 Stream③ writer：仅 validate / publish U10 已产出的 frozen calibration artifacts；不实现 labeling / calibration / re-annotation。
7. 实现 Stream⑤ writer + `validate_agent_fixed_eval_split`（含 eval_bucket enum + 训练输入互斥）。
8. 实现 coverage-guided expansion（U15 后 gate + `concept_primary` denominator + 2 轮 cap + final gate 阻断剩余 deficit）。
9. 实现 `version.yaml` 写入 + `reveal_triggers_hash` 计算。
10. 实现 L6 stratified sampling frame + immutable `sample_manifest` + audit aggregator + pass rate gate（manifest_hash 绑定）。
11. 实现 release gate 总编排（fail-fast + 结构化 release report + override mode 强制 `status != "passed"` 与禁止 v1.0 bump）。
12. 逐条把 §6 测试改到 pass（含 T-HC-1..T-HC-66 全部 required tests，含 a/b/c 子项；新增 T-HC-51..T-HC-66 必须都被 collection meta-test T-HC-63b 校验存在）；任何依赖外部 fixture 的 test 必须真的执行；不得改弱 / 删除 / 跳过任何 negative test。
13. 跑 full `pytest`、`ruff check src tests`、`mypy src`；并运行 dedicated meta-test 检查 `tests/release/`、`tests/u16/` 中 required tests 无 `skip` / `skipif` / `xfail` marker（不得仅依赖 `pytest --collect-only | grep`，因为 collect-only 默认不打印 marker，会出现 false negative）；按项目惯例补 `pre-commit`。
14. 跑一次 100-条 synthesis dry-run 上的 U16+U17 端到端，输出 `release_report.yaml`，附在交付说明里。**Dry-run 必须 consume 既有 dry-run artifacts / 调用既有 U13 / U14 / U15 entrypoint，不得在本单元内重写或修改 U13/U14/U15 算法**；dry-run 不要求覆盖 5520 全量（M-DR-2 留给 Step 8）。
15. 如果某条测试与设计冲突，**暂停**并在交付说明中显式说明哪条 contract 与哪段设计冲突；**不得**自行改弱测试 / 删除测试 / 修改 contract。

## 9. Definition of Done

Go 条件（缺一不可）：

- §6 所有 unit / integration / negative / parameterized / subprocess 测试 pass，包括 T-HC-1..T-HC-66（含全部 a/b/c 子项）。
- `pytest`（全量）pass；`pytest tests/release tests/u16` 不带 `-k` 过滤的 canonical 命令必须 collected count > 0 并全部执行通过；dedicated meta-tests `test_required_tests_are_not_skipped_or_xfailed` 与 `test_canonical_required_test_manifest_contains_every_t_hc_name` 通过（CI gate；不得仅依赖 `pytest --collect-only | grep`）。
- `ruff check src tests` 0 error；`mypy src` 0 error（与项目当前基线一致）。
- T-HC-61 在 `python -O` subprocess 中运行通过（验证 release gate 在优化模式下不被移除）。
- 100 条 synthesis dry-run 跑出 `release_report.yaml`，每条 gate `status ∈ {passed, fail, blocked, dry_run_only, blocked_with_override}` + reason + artifact path 完整；override 路径不得出现 `status == "passed"`。
- `phase2_data/<dry-run version>/_meta/version.yaml` 含全部 components；`reveal_triggers_hash` 与文件字节一致；dry-run `data_version` 不得为 `v1.0`。
- Stream① 四文件互斥写入断言通过（含 per-pair 2-way、verifier passed、conflicting metadata 校验）；Stream② / ③ / ④ / ⑤ 文件命名、字段、规模与契约一致。
- Stream② 每条样本可反查到 `source_manifest_id` + `source_verifier_stage == "frozen"`；任何 bootstrap source 在 dry-run 中触发 hard fail 而非 drop+count。
- Stream③ writer 仅消费 U10 frozen artifacts，不调用 calibration/labeling 函数（用 monkeypatched failing stub 验证）。
- Stream⑤ `eval_bucket` 覆盖冻结 enum 全集、family / template hash 与 Stream① 双向互斥。
- Coverage report 列出 denominator / deficit / round / requested / generated / accepted；2 轮后非 exempt deficit = 0（dry-run 规模下用 fixture 验证 final gate 阻断逻辑）。
- L6 stratified sampling frame + audit aggregator 输出 immutable `sample_manifest`（含 `manifest_hash`）与 pass rate；reviewer writeback 必须绑定相同 hash；任何 post-review 重抽 / 替换 / 修改 manifest 触发 raise。dry-run 中可用 fixture reviewer，生产路径必须保留真人写回入口。
- U10 `audit_report.yaml` 校验函数完整覆盖 HC-56 所列字段；缺字段 / 未回收 / subgroup 离差越界都 fail。
- Release gate 在故意构造的失败上能 fail-fast；release report 显式列出原因；override 模式下 `data_version` 不变 v1.0、v1.0 文件不落盘。
- 交付说明列出：修改文件、覆盖的 HC 编号（HC-1..HC-66）、测试命令与结果、未覆盖风险（如 5520 全量 release 留给 Step 8 / M-DR-2、L6 真实 reviewer 留给 Step 8）。

## 10. Review Checklist

Review Agent 必须重点检查：

- 是否偏离设计：Stream① 四文件互斥语义 + per-pair 2-way invariant、naturalized 单独文件 + 反查 canonical 完整组、Stream② main frozen-only / supplement source manifest、Stream③ 仅 validate U10 frozen artifacts（不重做 calibration）、Stream④ phase quotas + bounded retry、Stream⑤ family-level split + eval_bucket 全枚举。
- 是否自行降级：是否把 raise 改成 logging.warning / try-except 静默吞错 / ignore corpus invariants / "drop and count" 替代 hard fail / main fail 自动改路由 supplement。
- Tests 是否被弱化：是否出现 `pytest.mark.skip` / `xfail` / `skipif` 在 required tests 上；CI 是否断言 `tests/release tests/u16` 0 行 skip/xfail；negative test 是否真的断言 raise；M-DR-* 是否被伪装成 skipped pytest。
- 是否只覆盖 happy path：每条 HC 必须有正反两类测试；release gate 必须 parameterize 全部 (a)–(i) 失败；T-HC-52a/b/c per-pair 测试是否真的能拦截 malformed grouping。
- Silent fallback：U16 opening 重生失败是否被静默保留旧 opening 或 "drop 后 underfilled"；U17 supplement 是否被 stub 注入；coverage expansion 是否在 U15 之前预跑；L6 是否 auto pass；override mode 是否能输出 `status="passed"`。
- 数据泄漏 / family 重叠：Stream① ↔ Stream⑤ family_id、template hash、task_id 是否双向校验；U16 task 是否泄漏到训练 split；fixed eval 是否被传入 train_files / RL seed / prompt selection。
- Release gate bypass：是否有任何 env opt-in / CLI flag / `force=True` / offline mode / fallback mode 路径绕过 release gate；override mode 是否强制 `data_version != v1.0` 与 `status != passed`；是否有任何"先 bump v1.0 再补 audit"的代码路径。
- Metric denominator drift：coverage 是否用 `concept_primary`（不用 `decision_concept_ids`）；L6 pass rate 分母是否固定为 `sample_manifest.sample_count`（不允许重抽 / 替换 / 修改 manifest 刷率）；release / coverage / L6 report 分母字段是否显式。
- Version drift：`reveal_triggers_hash` 是否真从 canonical 路径字节计算；`nli_stage` 是否与 U10 输出一致；`thresholds_hash` 是否与 verifier 服务一致；`data_version` 是否阻塞在 release gate 后。
- Verifier 完整性：Stream① 是否仅校验 `L2_nli.stage=frozen`，遗漏其它 layer 的 `passed=true`；是否漏过 L4 RPCR leak 进 Stream②。
- U10 audit_report.yaml 校验：是否仅检查文件存在；HC-56 列出的全部字段（含 `dropped_index_rescan_complete` / `frozen_passed_dropped_not_recovered_count` / 四 subgroup drop-rates / `bootstrap_to_frozen_flip_rate` / `threshold_version` / `nli_stage` / artifact hashes）是否都 hard 校验。
- bare assert：corpus invariants / release gates 是否使用 explicit `raise <Exception>`；`python -O` 下 T-HC-61 subprocess 是否真的覆盖。
- Checkpoint / resume：resume 是否触发 corpus invariants 与 release gate 重跑，禁止 silent skip。
- 是否扩大 scope：是否动了 U10 frozen 回扫脚本本身 / NLI labeling / threshold calibration / U13/U14/U15 算法 / Phase 3+ 下游 — 任何越界改动必须回滚或拆出本单元。
