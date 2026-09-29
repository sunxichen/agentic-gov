# P5-T3b 阶段 C 机制准备：live realization runner（w5_live_prep）交付报告

> 2026-08-09 · worker：w5_live_prep
> 状态：**DONE** · 0 provider 调用 / 0 CUDA / 0 训练 / 0 评测 · 不 commit、不 push
> 代码位置：`phase6/plan030_p5_t3b_live.py`（新模块）+
> `tests/phase6/test_plan030_p5_t3b_live.py`（15 个测试，全绿）

## 1. 交付物清单

| 交付物 | 位置 | 说明 |
|---|---|---|
| live realization runner | `phase6/plan030_p5_t3b_live.py` | 阶段 B 物化器：一次受约束 realization + ≤2 rewrite + 后检链 + 逐调用 ledger + 增量落盘 + resume + 统计；receipt gate fail-closed |
| 测试套件 | `tests/phase6/test_plan030_p5_t3b_live.py` | 15 个 stub 端到端测试（0 provider），覆盖 brief §测试 全部场景 |
| 本报告 | `phase6/handoff/p5_t3b_w5_live_prep_report.md` | 本文件 |

**输入（只读，未改动）**：`plans.jsonl`（3,200 plans）、`near_dup.py` 冻结门 +
`vector_snapshot.json`、T3a 144 denylist、`owner_provider_authorization_receipt.json`（T3a
receipt，仅作格式参考）。

## 2. 架构与关键设计

### 2.1 realize_plan：1 call + ≤2 rewrite，第 3 次失败换 plan

- 每 plan 从 `plans.jsonl` 的 `task_id` 后缀恢复 census 构造（`_construction_rng(plan_id:try:N)`
  同 rng/persona/第三方 ID 抽取），**字节级重建** base task → 事实集 = `facts_to_reveal(base)`
  （与 census 参考句渲染的集合完全一致）。
- 每次调用：provider.realize(prompt, temperature=persona 分温, seed=base_seed+rewrite_count)。
  - 分温沿用 T3a 经验：clear/clarify 0.7 + 每任务 seed；wrap 0.3（`t3a_gen.LIVE_OPENING_TEMPERATURES`）。
  - **每次 rewrite 是新 seed 变体**（seed+1、seed+2），非同一 prompt 无限抽样。
- 后检链顺序（成本递增，理由稳定，逐条可审计）：
  1. `contract`（T3a 同款 `verify_opening_style`：非空/单行/单句/≤80 字）；
  2. `fact_contract`（见 §2.2）；
  3. `difficulty`（`assert_difficulty_semantics`，权威）；
  4. `validity`（`gate.evaluate_task`，权威）；
  5. `golden_chain`（复用 opening 模块 `_chain_as_dicts`，与参考链逐字段比对，变更即拒）；
  6. `near_dup`（denylist + `NearDupGate` 四重门，含跨 split 与语义签名）。
- 3 次全败 → plan fail；runner 自动换同 (cell, level) 首个未用 reserve plan（`_pick_reserve`），
  角色记为 `reserve`。**不在同一 prompt 上无限抽样**（专家 §4.2 原话落地）。

### 2.2 事实合约（本 lane 最重要的设计决策：参考句锚定）

调研中发现的 frozen 产物事实（必须如实处理，否则会误杀合法 realization）：

1. **L2 的 `slot_omit` == `slot_reveal` == 全部候选槽**（`_reveal_slots` 的 `or base` 回退）；
2. **ABQ FWR identity L3 偶数 usage_index 的参考句含第三方身份证号**
   （composer `include_materials` 规则：L3 且 usage_index%2==0）；
3. 同 (cell, level, trigger) 不同 try_index 的构造，`facts_to_reveal` 集合不同
   （如 pur×esc L2 buyer_mismatch：t_000 空事实、h_008 有 id 事实）。

因此 **plan 的 slot 字段本身不可机械执行**；唯一自洽的锚点是 census 参考句（它过了
difficulty/validity/golden/near-dup 全套门）。事实合约据此定义：

- **必含**：参考句渲染的每个事实值（amount 支持 50000/5万/五万 形式）——不删除事实；
- **禁增**：扫描文本中的 18 位身份证号 / 金额（≥100 且非年份）/ CONTRACT_ 编号，凡不在
  「渲染事实 ∪（参考句渲染的第三方 ID）」集合内 → `fact:added:*`——不新增事实；
- **identity 专项**：本人身份证号永不出现；第三方 ID 出现 ⇔ 参考句渲染它
  （L1 全有；L3 奇数 usage_index 无）——不改变 reveal timing。

**自洽性实证**：对全部 3,200 条参考句跑 fact contract，**0 违反**（§5.2）。

### 2.3 ledger（与 T3a schema 对齐，逐调用）

`provider_call_ledger.jsonl` 每行 20 字段：T3a 同款（schema_version / run_id /
provider_call_ordinal / source / model / status / outcome / prompt·completion·total_tokens /
raw_response_sha256 / secret_redaction）+ T3b 逐 plan 字段（plan_id / task_id / call_index /
rewrite_count / result=accepted|rejected|error / reason / prompt_sha256）。**永不落盘原文或密钥**
（测试断言：无 "opening" 键、无 18 位身份证号、无响应原文、redaction 标记逐行齐全）。

### 2.4 增量落盘 + resume（Rule 8）

- 每 plan 完成后立即追加 `plan_outcomes.jsonl`；accepted 行在接受的同一瞬间追加
  `accepted.jsonl`（gate 已注册即已持久化，崩溃不丢）；
- `--resume`：读 `run_meta.json`（run_id/mode 校验）→ 跳过已完成 plan → 从
  `accepted.jsonl` 重建 gate 状态（含 usage cap/semantic signature）→ 续跑；
- 非空 run_dir 拒绝新 run（fresh-run 隔离，T3a 同款）；resume 缺 meta 拒绝。

### 2.5 统计（C 阶段验收三指标，形状对齐专家 §4.7）

`compute_statistics` 输出：`first_call_acceptance`（首次 ≥90%）、`post_rewrite_acceptance`
（rewrite 后 ≥98%）、`near_dup_rejection_rate`（≤10%）、`avg_calls_per_plan` + per-level
分解 + `acceptance_targets`（目标值随输出暴露，可直接对照）+ 拒绝原因计数。

### 2.6 receipt gate（fail-closed）

`guard_realization_mode`：offline_test/stub 免 receipt；`llm_required` 必须持有
`ORCHESTRATOR_RECORDED_OWNER_P5_T3B_PROVIDER_AUTHORIZATION_RECEIPT` 且
`OWNER_RECEIPT_SHA256` **未 pin（None）→ 今日任何 llm_required 一律拒绝**（T3a 先例），
并预置 document_type/status/decision_id/boundaries（bulk_t3b=true、cuda/training/eval/
holdout=false）校验，owner 授权后只需 pin 哈希。`LlmRealizationProvider` 为 C 阶段真实
单次网络调用封装（seed/temperature contextvar 注入 + 复位），当前不可达。

## 3. 测试（15 个，全绿，0 provider）

| 场景 | 测试 | 关键断言 |
|---|---|---|
| 一次成功 | `test_one_shot_accept` | calls=1、rewrite_count=0、ledger 1 行 accepted/PASS |
| rewrite 后成功 | `test_rewrite_after_contract_violation` | 双句违规 → 拒绝 → 重写接受；**seed 每次 +1** |
| 合约双违规 | `test_contract_too_long_and_multi_sentence` | >80 字 + 多句各自拒绝，第 3 次成功 |
| 3 次失败换 plan | `test_three_failures_fail_plan_and_swap_reserve` | 主 plan 3 calls 失败 → reserve 一次接受，role=reserve，4 行 ledger |
| 近重复拒绝 | `test_near_dup_raw_reject_then_rewrite` | B 复述 A 原文 → `near_dup:raw_dup` 拒 → 重写接受；拒绝率 1/3 |
| fact 违反（缺） | `test_fact_missing_triggers_rewrite` | 缺必含 ID → `fact:missing:user_profile.id_number` → 重写接受 |
| fact 违反（增） | `test_added_fact_rejection` | 编造身份证号 → `fact:added:id_number` → 重写接受 |
| denylist 分支 | `test_denylist_branch_rejects_all_calls` | 归一化命中 denylist → 3 次全拒、恰好 3 calls（无无限抽样） |
| ledger 完整 | `test_ledger_completeness_and_no_secrets` | 6 行×20 字段精确匹配、ordinal 连续、无原文/无 ID、sha 正确、5 产物自哈希 |
| resume 恢复 | `test_resume_skips_completed_plans` | 完成 plan 不再被调用、run_id 延续、gate 重建 2 行、拒绝空目录/非空目录两种误用 |
| receipt 门 | `test_receipt_gate_fail_closed` | llm_required 全拒（含伪造路径）、未知 mode 拒、offline/stub 放行、runner 在 provider 调用前拒绝 |
| dry-run 形状 | `test_dry_run_stats_shape` | 三指标可算且 ∈[0,1]、计数自洽（accepted==首 call 数、ledger==Σcalls、per-level 求和==总数）、provider_calls=0 |
| 自洽性回归 | `test_fact_contract_self_consistency_on_references` | 抽样参考句全过自身 fact contract |
| prompt 确定性 | `test_prompt_determinism_and_contract_lines` | 同输入同字节；合约条款齐全；identity L1 prompt 含第三方 ID 值 |
| 统计纯函数 | `test_statistics_metrics_calculation` | 合成数据精确核对三指标/均值/拒绝计数/per-level |

## 4. 仓库口径

- `ruff check`（两个新文件）：**0 error**；
- `mypy --strict`（新模块）：**0 自有 error**（仅存与既有 phase6 模块同类的
  `import-untyped`（agentic_gov 无 py.typed），全仓基线 144 errors 未增加）；
- pytest：本套件 **15 passed**；`tests/phase6` 全量 1712 passed / 1 skipped /
  **2 failed 均为预先存在**（`p3_t5_corrective` 的 `src/agentic_gov/task_factory/expression.py`
  摘要 drift——T3a live knobs 落地后 pin 未更新，与本 lane 无关，已用「移除本 lane 文件后
  复跑仍失败」证伪归因）；`tests/unit` 1399 passed / 7 skipped / 1 failed
  （`test_mypy_src_unit_tests` 质量门，同样预先存在，已证伪归因）；
- **写入范围**：`git status` 仅 `?? phase6/plan030_p5_t3b_live.py` 与
  `?? tests/phase6/test_plan030_p5_t3b_live.py`（另有他 lane 的
  `plan030_p5_t2_rejudge_evidence_a2/` 未跟踪目录，非本 lane 产物）；未 commit/push；
- Rule 7：模块无 time/datetime 导入，所有产物无时间戳/绝对路径/工作树摘要。

## 5. dry-run 统计（offline，T3a 144 denylist + 冻结向量快照环境）

### 5.1 参考句合约普查（3,200 plans，零调用）

census 参考句能直接通过「单句 ≤80 字」合约的比例：**1,114/3,200 = 34.8%**；按 level：
**L1 16/1,038 = 1.5%**、L2 708/1,315 = 53.8%、L3 390/847 = 46.0%；按 split：train 38.7% /
dev 32.3% / holdout 28.8% / reserve 33.0%。

> **C 阶段核心预判**：L1 参考句几乎全部超过 80 字（事实渲染 + 内容子句），provider 的
> 主要任务不是「措辞润色」而是「合规压缩」——首次实现率将主要取决于压缩质量；L2/L3
> 约半数参考句可直接作为 realization。

### 5.2 事实合约全量自洽（3,200 条，零调用）

对每条参考句重建构造并跑 `check_fact_contract`：**0 违反**（~4s，构造走 opening cache）。

### 5.3 分层 dry-run（120 plans：每 level 40，跨 cell 取样，OfflineRealizer）

`/tmp/t3b_dryrun_clean/`，run_id=`p5t3b-live-realization-v1-f08a4b06`：

| 指标 | 值 |
|---|---|
| plans_attempted / accepted / failed | 120 / 32 / 88 |
| first_call_acceptance | 0.2667 |
| post_rewrite_acceptance | 0.2667（offline realizer 确定性输出，rewrite 无法改变结果） |
| near_dup_rejection_rate | 0.0 |
| avg_calls_per_plan | 2.467（失败 plan 恰好 3 calls） |
| 拒绝原因 | contract ×264（88×3），其余门 0 拒绝 |
| provider_calls | **0** |

**交叉验证**：样本中 style-passing 参考句恰为 32（L1 2 + L2 15 + L3 15）== 接受数；
全部 264 次拒绝均为 contract —— 证明管线行为正确（接受 ⇔ 参考句合规），offline 数字
仅反映「零压缩 baseline」，**不是 C 阶段验收证据**（验收须用真实 provider 跑）。

产物自哈希：`accepted.jsonl 3ec312a4…`、`plan_outcomes.jsonl 8b4d6090…`、
`provider_call_ledger.jsonl 6dd9b6a2…`、`run_meta.json 4212d6a7…`、
`summary.json 78974713…`。

另用 CLI `--dry-run --sample 120`（默认开 reserve 回退）验证回退机制：190 attempted
（120 主 + 70 回退）、52 accepted、466 calls、`reserve_fallback_used` 70 条 —— 回退
plan 同样受 ≤80 合约约束（L1 reserve 参考句也超长），符合设计。

## 6. 验收对照（orchestrator 亲验项）

| 验收 | 结果 |
|---|---|
| 1a 一次成功 / 1b rewrite 后成功 / 1c 3 次失败换 plan / 1d 近重复拒绝 / 1e fact 违反 rewrite / 1f ledger 完整 / 1g resume | 全部覆盖且绿（§3 表） |
| 2 dry-run 统计输出形状正确（三指标可算） | 绿（§5.3；`test_dry_run_stats_shape`） |
| 3 ruff/mypy/pytest 绿；写入范围干净；不 commit | ruff 0 error、mypy 0 自有 error、本套件 15 passed（既有 3 个失败均为预先存在，已证伪归因）；git 仅 2 个新文件；无 commit |

## 7. 供 orchestrator 的备注

1. **C 阶段执行入口**：`run_realization(mode="llm_required", source="llm",
   provider=LlmRealizationProvider(), ...)` 已就绪；阻塞点仅剩 owner receipt——
   授权后 pin `OWNER_RECEIPT_SHA256` 并放 receipt 文件即可，其余校验（document_type/
   status/boundaries）已预置。
2. **receipt 文档类型**：`ORCHESTRATOR_RECORDED_OWNER_P5_T3B_PROVIDER_AUTHORIZATION_RECEIPT`
   （与 T3a 的 `..._P5_T3A_...` 区分）；建议 C 阶段先 120 高风险批（专家 §4.7）再扩量。
3. **L1 压缩是主要风险面**：98.5% 的 L1 参考句超合约，若真实 provider 首次实现率 <90%，
   优先检查的是「压缩」而非 grammar——可考虑给 L1 prompt 增加压缩示例（当前 prompt 已含
   「参考句式可压缩」指令与 80 字硬约束）。
4. **fact contract 以参考句为锚**是本 lane 的正式决策（§2.2），若 C 阶段发现 provider
   合理压缩被 `fact:added:*` 误杀（如金额被省略表达），应先核对参考句事实集再调阈值，
   不要按 `slot_omit` 字段改（L2 字段自相矛盾）。
5. 本 lane 全部临时产物在 `/tmp`（`/tmp/t3b_dryrun_clean/`、`/tmp/t3b_dryrun_v1/`、
   `/tmp/t3b_smoke*`），仓库内无残留。
