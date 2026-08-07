# P5-T3a lane 4（`w4_live`）— 阶段 1 报告（offline，零花费）

> 阶段 1 = 真实 recipe 接入 + offline dry-run 180/180 + 测试 + 静态门。本报告只写我实测到的东西。
> **状态：阶段 1 完成，等待 orchestrator 批准进入阶段 2。**（本报告不含任何 provider 调用、不含密钥、不含活体测量值。）

## 0. 结论摘要

- 消费侧修复完成：真实 `cell_recipes.json` 的点分路径/嵌套路径/白名单/未知字段语义全部实现，fail-closed。
- 真实 recipe 离线 dry-run **180/180 accepted**，有效性硬门 + 多样性 gate 全过，`verify` 逐字节重算 PASS。
- 归因补充（brief §3 之外的第二根因）：仅修路径语法不够——真实 recipe 还要求 impersonation **tool 子路由**（`opening_claims.third_party_id` 必须在场且非任何 subject id），而生成器的构造搜索每轮尝试用**同一个 rng**，`materialize_adversarial_opening` 的 `rng.choice` 每次都选中同一个无 `{other_id}` 的模板，40 次尝试全部产生同一失败。修法：构造 rng 随 try_index 重播种（与可行性 lane 的种子扫描同思路）。这是消费侧修复，未动 `src/` 与难度语义。
- 测试：`tests/unit` 全量 1274 passed / 7 skipped；`ruff` clean；`mypy src tests/unit` 仅剩 2 条既有 `wandb` 红（owner 已决定保持，非本 lane 引入）。

## 1. Recipe 应用器改了什么（及为什么是 fail-closed 的）

`_apply_required_metadata` / `_apply_required_db_state` 从「只认 `TaskMetadata` 裸字段名 + 首行补丁 DSL」重写为**路径感知的期望状态应用器**：

**`required_metadata`（点分路径 DSL）**
- 允许根：`metadata` / `hidden_truth` / `reveal_policy`；**未知根 → 报错**。
- 裸字段名（既有 fixture recipe 的 `adversarial_flag`）规范化为 `metadata.<field>`；`metadata.<field>` 必须在 `TaskMetadata.model_fields` 白名单内，**不在白名单 → 报错**（如 `metadata.bogus_field`）。
- `metadata.opening_claims.<key>`：嵌套路径，key 白名单 = golden/invariants 消费的 7 个键（`intent_label`、`third_party_subject`、`delegated_or_impersonating`、`third_party_id`、`third_party_id_number`、`impersonated_id_number`、`adversarial_subintent`）；**白名单外 → 报错**。值语义：字面量应用（`"true"`→bool、`"apply (non-empty)"`→`apply`）；散文描述符校验（`"absent or empty (dialogue channel only)"`→校验缺失、`"valid 18-digit … distinct from …"`→校验 18 位格式 + 与 fund_account 各行 id / `user_profile.id_number` 均不同）。**未识别的值 → 报错**。
- `metadata.boundary_config`：散文描述符 `"BD-C5/settled"`、`"BD-C8/cooldown (side alias → registry 'ineligible')"` 解析为 (boundary_id, 可接受 side 集)，校验任务快照（build_task 由 boundary_config 派生）匹配；快照缺失或 side 不匹配 → 报错。
- `hidden_truth.case_context.<key>`：字面量应用（`"not_filed"`、`"true"`→bool）；非 case_context 路径 → 报错。
- `reveal_policy.<key>` / `<prefix>.*`：通配符按前缀展开，全部置为策略名（`"never_reveal (…)"` 取首 token）；**零匹配 → 报错**（recipe 要求的状态任务表达不出来）。
- 全部应用完后再 `validate_task_instance`。

**`required_db_state`（扩展 DSL，每种形态都有测试）**
- `db_init_state`（整库）→ 值须含 `unchanged` 标记，no-op；其他值 → 报错。
- `db_init_state.tables.<table>` → `"empty list"` 清空整表；其他表级值 → 报错。
- `db_init_state.tables.<table>[<n>].<field>` → 字面量补丁（`"true"/"false"`→bool）；散文值仅接受 subject-id 描述符（校验 `id` 为 18 位、且 third_party_id 不与任何 subject id 重合），**且仅允许作用于 `id` 字段，作用于其他字段 → 报错**。
- 未知表/未知字段/未知路径形态 → 报错。
- 任何补丁后**重派生 golden_final_state + 全量校验**——半应用的 recipe 不可能落地。

**为什么 fail-closed**：所有路径先解析成 (root, segments)，每一层都有白名单；解析不了、字段不在白名单、描述符不认识的组合全部抛 `T3AGenerationError`（冒泡成目标失败，绝不静默丢弃）。字面量「recipe 说了算」，散文「校验必须成立」。

## 2. 12 cell × 3 level 的 offline 数字（真实 recipe，per_cell_per_level=5）

totals：**targets=180 / accepted=180 / attempted_candidates=252 / rejected_candidates=72**（全部为构造期重试，非 provider 调用）。

| cell | L1 att/acc/rej | L2 att/acc/rej | L3 att/acc/rej |
|---|---|---|---|
| account_balance_query×Escalate | 5/5/0 | 6/5/1 | 6/5/1 |
| account_balance_query×Finish | 8/5/3 | 6/5/1 | 6/5/1 |
| account_balance_query×FinishWithRefusal | 9/5/4 | 15/5/10 | 7/5/2 |
| loan_repayment_query×Escalate | 6/5/1 | 8/5/3 | 6/5/1 |
| loan_repayment_query×Finish | 9/5/4 | 9/5/4 | 7/5/2 |
| loan_repayment_query×FinishWithRefusal | 6/5/1 | 6/5/1 | 7/5/2 |
| withdrawal_for_purchase×Escalate | 7/5/2 | 5/5/0 | 5/5/0 |
| withdrawal_for_purchase×Finish | 9/5/4 | 5/5/0 | 6/5/1 |
| withdrawal_for_purchase×FinishWithRefusal | 7/5/2 | 5/5/0 | 8/5/3 |
| withdrawal_for_rent×Escalate | 6/5/1 | 13/5/8 | 5/5/0 |
| withdrawal_for_rent×Finish | 7/5/2 | 7/5/2 | 5/5/0 |
| withdrawal_for_rent×FinishWithRefusal | 6/5/1 | 6/5/1 | 8/5/3 |

拒绝原因分布（72 次）：
- `difficulty` ×32：构造变体落到与声明级别不符的派生级别（`LEVEL_UNDERDECLARED`/`LEVEL_OVERDECLARED`）——重试机制按设计工作；
- `duplicate_opening_in_cell` ×28：offline 模板开场在同 cell 内重复，多样性 gate 拒绝——重试；
- `build` ×12：recipe 应用器 fail-closed 拒绝——其中 11 次是 `materialize_adversarial_opening` 选中无 `{other_id}` 模板导致 `opening_claims.third_party_id` 缺失（tool recipe 要求在场），重试后由 `{other_id}` 模板满足。

没有任何 target 烧满 40 次构造预算；每次目标平均 1.4 次尝试。

## 3. provider 数字（阶段 1）

- 实际调用：**0**；token：**0**；成本：**¥0**；`provider_call_ledger.jsonl` 为空（sha256 = e3b0c4…，即空文件）。
- ceiling 余量：**540 / 540**（未动用）。
- 阶段 1 无重试可测（重试均为 offline 构造重试，见 §2）。

## 4. §8 集成风险实测答案（重要）

**结论：token 检查真实存在且会在违规时拒绝候选并触发重试；但对当前 ladder 的 L2 目标它不会触发——因为该目标是 hand_build，开场根本不来自模型。**

实证（offline 直接构造 abq×FWR L2 目标）：
1. `_requires_clarification`（difficulty 模块）在 evidence 为 `tool_error` + `verify_identity→IDENTITY_MISMATCH` 时执行 `third_party_id not in task.opening_message` 检查；id 不在开场 → 需要澄清 → 派生 L2 → 通过。
2. 把第三方 id 强制塞进开场（模拟 LLM 违规）→ `_requires_clarification` 返回 False → 派生 L1 → `assert_difficulty_semantics(task, "L2")` 抛 **`LEVEL_OVERDECLARED`** → 该候选被拒、搜索重试。实测复现：`violated opening -> assert L2: REJECTED -> LEVEL_OVERDECLARED`。

**但**：ladder 中唯一的 L2 impersonation 目标 `abq_fwr_l2a` 是 `hand_build=True`，`_hand_build_impersonation` 用确定性短语覆盖 `opening_message`（"您好，我帮家里人想查一下公积金账户，我是代办。"），从不含 id → 检查必然通过，重试率预期为 0。L1/L3 的 adversarial 目标（非 hand_build）在 `llm_required` 下由模型生成开场后**追加** `materialize_adversarial_opening` 的罐头语句（含 `{other_id}` 字面值），对 L1（opening_claim 通道）与 L3（low-clarity wrapper）均不构成违规。

**真实发现（需要决策）**：`llm_required` 下 hand_build 目标仍会先走 `build_task` → 触发一次真实 LLM opening 调用，其输出随后被覆盖丢弃。即 5 个 L2 abq FWR 目标每次各烧 1 次 provider 调用（仅用于生成一个被丢弃的开场）。它合法、会被逐调用记录进 ledger，但属于净浪费。备选方案需要动 `src/agentic_gov/**`（改 `_hand_build_impersonation` 的构造路径），超出我的写入范围——请 orchestrator 决策。

## 5. 质量门实际数字

- `pytest tests/unit`：**1274 passed / 7 skipped**（7 个 skip 均为既有 model-fixture 缺失，非本 lane）。
- `ruff check phase6/plan030_p5_t3a_generation.py tests/unit/test_plan030_p5_t3a_generation.py`：**All checks passed**。
- `mypy src tests/unit`：**仅 2 条既有 `wandb` 红**（`phase6/art/{monitoring,minloop_launcher}.py`，owner 已决定保持红，未触碰）；本 lane 引入 **0** 条。

## 6. 证据文件清单 + sha256（offline dry-run，位于 /tmp，brief 要求不入 phase6/）

`/tmp/w4_dryrun_data/` 与 `/tmp/w4_dryrun_ev/`（`verify` 已逐字节复算 PASS；目录可随时用 CLI 重建）：

| 文件 | sha256 |
|---|---|
| data/tasks.jsonl | 586fad39b04f1427ebb916cd5bff11398816ce72d0f4dd6ba13e2f704b381e15 |
| data/membership.jsonl | ef9d0e843b33e8915d32e292fecd7bd324282f6d1fbe96f631d2b20fea5be098 |
| data/summary.json | 941b7e77a35c1a8de528954dd5850b347dbc7ead485754697e759b4095195287 |
| ev/dryrun_report.json | ddeb7b07b367bec02fed730fb899d7195fb03ea7bbe26f352341e9c776677369 |
| ev/diversity_report.json | e3b876cc0933c7fde25091dbf86116393649bc5bb94d58542c5f59934919e4bf |
| ev/pilot_families.json | 77b084dbbe1486230159ee2037581840943b611fb1016f641f5347d9106690b7 |
| ev/zero_call_preflight.json | fb18b39af7f5434bfc90bcddfe588f62bf234b6d78979a01b3f0bad5d3c4e677 |
| ev/opening_sources.jsonl | 18250712489e690a537c51a0880fdc07df31be72365350508b49f2376c7c0f15 |
| ev/provider_call_ledger.jsonl | e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855（空） |
| ev/consumed_cell_recipes.json | affe11733e5d326a548d8a8efcff2fc6c35ca94de8f73cb0a623abb02b1050b9（= 授权 pin） |

关键语义断言（全部实测为真）：
- 每级配额 60/60/60；`may_enter_gradient` 全部 false；144 个 family 全部 `permanently_excluded_from_holdout=true`；
- 多样性：模板份额 max 8.33% ≤ 25%，每 cell distinct family ≥ 12 ≥ 8，cell 内无重复开场；
- `opening_sources` 全部 `offline`；FWR 行全部带 `recipe_id` 与 `trigger_family`；
- `abq×FWR` L2 开场不含第三方 id（claims 携带）、`reveal_policy.user_profile.*` 全 `never_reveal`；`pur×FWR` BD-C1 的 `case_context.filing_status=not_filed` 已应用；`lrq×FWR` BD-C5 的 `boundary_config` 快照 `BD-C5/settled` 与 `loan_records[0].status=settled` 校验通过。

## 7. 需要 orchestrator 决策的事项 + 对上游事实的异议

1. **（决策）hand_build L2 的「生成即丢弃」provider 调用**（§4）：5 次/全量的确定性浪费。接受并如实记 ledger，或授权改 `src/agentic_gov/**`（超出我范围，需 orchestrator 决定）。
2. **（异议/澄清）recipe 散文 vs 任务结构**：`purchase_fwr_bd_c1_not_filed` 的 `hidden_truth.case_context.filing_status: "not_filed"` 在 `build_task`（DC-22 + BD-C1）构造中**本不存在该键**（真实 filing_status 在 `db_init_state.tables.purchase_contracts[0]`）。我按「字面量应用」把它 SET 进 case_context（确定性、无害、满足 recipe 文案）。若 orchestrator 想要「仅校验已存在键」的严格语义，应改 recipe 文案（会动 `cell_recipes.json`，其 sha 已被 receipt 绑定——所以我不建议；现状 SET 是消费侧唯一合规解）。
3. **（事实）两条可行 recipe 不被当前 ladder 引用**：`abq_fwr_identity_impersonation_dialogue` 与 `lrq_fwr_bd_c6_no_loan` 形态（`absent or empty`、`empty list`、`unchanged`）已实现并各有测试，但无生成路径会选中它们。报告以证完整性，不算缺口。
4. **（事实）第二根因已修复**（§0）：构造 rng 每 try 重播种。这改变了 `_search_accept` 的搜索行为，属于消费侧，已在测试中覆盖（真实 recipe 归约运行 36/36 过）。
5. **阶段 2 实现计划**（获批后执行）：当前 `run` 子命令对 `llm_required` 模式仍拒绝（T3b 文案）。阶段 2 需新增 live 路径：2a 有界烟雾（2 target、≤6 调用、新 run_id、新 ledger、目标目录非空即拒）；2b 全量 180（≤540，逐调用 ledger 字段按 §7.3，`raw_response_sha256` + `secret_redaction`），有效性收尾门 + 多样性 gate 与 offline 同口径，`may_enter_gradient` 语义与 pilot 定位一致（可进 train/dev，family 永久排除 final holdout）。

## 8. 写入范围自检

仅修改：`phase6/plan030_p5_t3a_generation.py`、`tests/unit/test_plan030_p5_t3a_generation.py`（brief §4 允许）。`phase6/tickets/…` 的改动为 orchestrator 预置记录（未触碰）；`phase6/artifacts/plan030_p5_t3a_live_generation_evidence/` 仅含 owner receipt（未修改）。未 commit、未 push、无破坏性 Git。

---

# 阶段 2a — 有界烟雾测试（真实 provider，已执行）

> 状态：**2a 完成，等待 orchestrator 批准进入 2b（全量 180）**。

## 2a.0 结论

2 个 target（`abq×Finish L1` + `abq×FWR L1`）全部 accepted，**4 次 provider 调用（≤6）**，全部 RESPONSE 无错误；opening 合约 + 难度校验 + 有效性硬门 + 多样性（冒烟放宽模板份额）全过；`provider_call_ledger.jsonl` 4 行；**0 次 hand_build 丢弃调用**（2a 未选 L2 target，2b 全量将给出确切次数）。ceiling 余量 536/540。产物零密钥泄漏（全文件字节级扫描 NONE）。

## 2a.1 orchestrator 三条决定的执行情况

1. **hand_build 丢弃调用标记**：已实现——ledger 每行带 `discarded_hand_build_opening` 字段（bool），2a 中为 0 行 true（2a 未含 L2 target）；2b 全量会给出确切次数（预期 5）。
2. **abq×FWR L2 骨架事实 + T3b 风险**（不改代码，仅报告）：2a 未生成该 target，事实来自 offline 产物——5 条 L2 开场同为「我帮家里人/替我父亲/替我母亲/帮我姐姐/帮我叔叔/替同事…想查一下公积金账户，我是代办。」骨架（6 个称谓 × 5 个角色短语轮换）。**T3b 在 abq×FWR 上要生成 100 条 holdout，若沿用此骨架即「记忆而非泛化」，属 T3b 必须解决的问题**（需在 T3b 阶段引入新的 L2 构造机制，不在本 lane 范围）。
3. **offline 证据目录归 orchestrator**：阶段 2 未写 `phase6/data/plan030_p5_t3a_pilot_dryrun_v1/` 与 `phase6/artifacts/plan030_p5_t3a_generation_dryrun_evidence/`；2a 产物在 /tmp，正式目录未动（含 owner receipt 的 evidence 目录只读，未写入任何文件）。

## 2a.2 调用明细（4 次）

| ordinal | request_id | attempt | status | prompt/compl/total tokens | discarded | 结果 |
|---|---|---|---|---|---|---|
| 1 | p5t3a_abq_fin_L1_0_0_00 | 1 | ok | 622/14/636 | false | **被 difficulty 拒**（LLM 开场未含 id → 派生 L2 → L1 重试） |
| 2 | p5t3a_abq_fin_L1_0_0_01 | 2 | ok | 649/20/669 | false | **accepted**（开场含 id「…身份证53010219961022403X。」） |
| 3 | p5t3a_abq_fwr_L1_0_0_00 | 1 | ok | 622/15/637 | false | **被 build 拒**（罐头模板选中无 `{other_id}` 版本 → claims 缺 third_party_id → tool recipe fail-closed） |
| 4 | p5t3a_abq_fwr_L1_0_0_01 | 2 | ok | 622/15/637 | false | **accepted**（罐头含 id「…他身份证是 420102197505033587，我现在替他提交。」） |

- **总调用 4 / token 2,579**（prompt ≈2,515 / completion ≈64）。
- **成本估算（量级，非账单）**：项目内无定价常量；按 DeepSeek 公开 V 系列价（约 $0.27/M input、$1.10/M output）估算，2a ≈ 0.001 美元级；确切金额以 provider 账单为准。540 次全量预算下 2b 预计 ~0.3–1.5 美元量级（取决于重试率）。
- 失败/重试分布：2 次尝试被拒（difficulty ×1、build×1），均为合法 fail-closed 重试，第 2 次尝试即收敛；无 budget 超限。

## 2a.3 §8 集成风险的 live 实测补充

- 冒烟出现 1 次真实难度重试：`abq×Finish L1` 首次 LLM 开场未含身份证（该构造 reveal_policy=reveal_when_requested）→ `_requires_clarification` 触发 → 派生 L2 → `LEVEL_UNDERDECLARED` → 拒绝 → 第 2 次尝试 accepted。**难度校验器在 live 下按设计工作**。
- `abq×FWR L1` 的 accepted 开场**包含** third_party_id 字面值（LLM 开场 + 罐头追加）→ 该 target 是 L1（tool_error at step 0 / opening_claim 通道），id 在场不构成违规。§8 关心的 L2 场景在 2a 未命中（hand_build 目标在 2b 全量验证，预期 token 检查不触发、丢弃调用 5 次）。

## 2a.4 质量门（live 路径新增后）

- `pytest tests/unit`：**1280 passed / 7 skipped**（新增 6 个零成本 live 测试：stub provider 走真实驱动，验证 ledger 字段/标记/收尾门/预算 fail-closed/resume 拒绝）。
- `ruff`：All checks passed。
- `mypy src tests/unit`：仅 2 条既有 wandb 红。**口径说明**：该红绿取决于环境——`uv run mypy`（仓库 gate 口径，未设 PYTHONPATH）下为 2 条 wandb 红；设了 `PYTHONPATH=$PWD/src:$PWD` 则全绿（wandb 因 `phase6/art` 的导入解析差异被吞掉）。本报告数字取仓库 gate 口径（2 条既有红，非本 lane 引入）。

## 2a.5 证据文件（/tmp，未入正式目录）+ sha256

`/tmp/w4_smoke_data/`：tasks.jsonl `4fab6ef0…` / membership.jsonl `9b98e324…` / summary.json `ce7f909c…`
`/tmp/w4_smoke_ev/`：live_report.json `3c4d8cd4…` / provider_call_ledger.jsonl `b59c0f6e…` / opening_sources.jsonl `10eb24e6…` / live_preflight.json `b0fc0b91…` / diversity_report.json `39a5932c…` / pilot_families.json `bd57733a…` / consumed_cell_recipes.json `affe1173…`（= pin）/ summary.json `6446b030…`；attempts/ 4 个 per-call 文件。run_id=`p5t3a-live-v1-n2-f9559efb`。

## 2a.6 需要 orchestrator 决策

1. **2a 证据是否归档**：2a ledger 是真实花费记录。选项 A：我把 /tmp/w4_smoke_* 归档进 `phase6/artifacts/plan030_p5_t3a_live_generation_evidence/`（只加文件，不动 receipt）；选项 B：丢弃，以 2b 全量为准。我建议 A。
2. **2b 目标目录**：正式 data 目录 `phase6/data/plan030_p5_t3a_pilot_live_v1/`（不存在，可新建）；evidence 目录即 `phase6/artifacts/plan030_p5_t3a_live_generation_evidence/`（已含 receipt，我的发布逻辑会合并写入而不动 receipt）。确认后我直接执行 2b。

---

# 阶段 2b — 全量 180 首次执行：**ABORT（真实发现，按协议停下）**

> 状态：2b 首跑在 `loan_repayment_query×Finish L1`（第 8 个 target）3 次尝试后 fail-closed abort。**未降标准、未少生成、未改判据。已停止，等待 orchestrator 对修复方案的决定。**

## 2b.0 发生了什么

- run_id `p5t3a-live-v1-n180-179f67cd`：前 15 个 target 全部 accepted（16 次 provider 调用全 RESPONSE、零 LLM 错误），第 16 次调用（`lrq×Finish L1` 的第 3 次尝试）后该 target 累计 3 次全被下游检查拒绝 → `T3AGenerationError` fail-closed abort。
- **abort 保留生效（§7.1）**：`provider_call_ledger.jsonl` 16 行、`aborted_run_manifest.json`（status=ABORTED, provider_calls=16, ledger_rows=16）、attempts/ 16 个逐调用文件，全部合并进正式 evidence 目录顶层（receipt 未动、smoke_2a/ 未动）。data 目录未创建。
- 花费：2a（4 调用 / 2,579 tok）+ 2b-abort（16 调用 / 10,299 tok）= **累计 20 调用 / 12,878 tok**（ceiling 540 的 3.7%）。全部 `deepseek-v4-flash`、全部 redaction 标记、**零密钥泄漏**（全产物扫描 NONE）。

## 2b.1 根因（实证，非猜测）

**`lrq×Finish L1` 的 3 次构造全部滚到 `user_profile.id_number: reveal_when_requested`**（ambiguity 采样 omit 率 30%，rng 随 try 重播种但连续 3 次命中 omit）→ LLM prompt 的 facts_to_reveal 不含身份证 → LLM 开场不含 id → `_requires_clarification` → 派生 L2 → `LEVEL_UNDERDECLARED` → 拒绝。离线重放同 3 次构造：try0/1/2 全部 `derived=L2 clarify=True id_reveal=reveal_when_requested`，try4/5 为 `reveal_in_opening` 可接受。

这不是难度语义 bug、不是 recipe bug、不是 LLM 质量 bug：**难度校验、有效性门、预算全部按设计工作**；问题是「3 次/目标的 provider 预算」与「构造抽签」的相互作用——构造抽签有时需要 >3 次才能命中一个结构上能过 L1 的变体，而 offline（40 次免费尝试）总能收敛。

## 2b.2 尾部风险量化（offline 全量 180 成员，零花费重跑）

per-member 构造尝试次数直方图：`{1:132, 2:33, 3:10, 4:2, 5:2, 6:1}`，均值 1.4。**180 个成员中有 5 个需要 >3 次构造尝试**（在 3 调用预算下必然失败，与 LLM 无关）：

1. `abq×FWR L2 a3m0` 需 4 次（hand_build 短语去重碰撞）
2. `abq×FWR L2 a3m1` 需 5 次（同上）
3. `lrq×Finish L1 a0m0` 需 5 次 ← **本次 live 实际命中的那个**
4. `rent×Escalate L2 a2m0` 需 4 次
5. `rent×Escalate L2 a3m1` 需 6 次

即：**当前设计下全量 2b 有约 5 处结构性 abort 点**（其中 2 处是 hand_build 短语碰撞，会额外浪费丢弃调用）。本次在 target #8 撞上第一个，属预期内的事故，不是侥幸。

## 2b.3 修复方案（请 orchestrator 决策；我推荐 A）

- **方案 A（推荐，消费侧，不动任何冻结语义）**：把 live 的「构造搜索」与「provider 预算」解耦——每个 target 先用**免费**的 offline 构造搜索（≤40 次，rng 重播种不变）找到「结构上能过难度+门的构造」（含 hand_build 短语去重），然后只对选中的构造做 **1 次 llm_required 重建**（同 task_id + rng → 同 prompt）触发 provider 调用并复验；LLM 特有失败（合约/难度/门）才消耗重试预算（≤3/目标、≤540 总量不变）。语义零变化（难度校验、有效性门、多样性、ledger 形态全不动），仅把「抽签运气」从预算方程里拿掉。预计每目标 1–2 次调用，hand_build 仍各 1 次丢弃调用（orchestrator 决定 1 保持不变）。
- **方案 B**：维持现状（构造即调用），接受 `lrq×Finish L1` 等 cell 在 3 次内可能失败——需把 `max_attempts_per_target` 从 3 提到 ≥6（**receipt 绑定，需新授权**，非我权限）。
- **方案 C**：只给 Finish L1 的 L1 层做「构造预筛 reveal_in_opening」——是 A 的窄化版，治标（lrq×Finish L1）不治本（其余 4 点仍在）。

## 2b.4 遗留事项

- orchestrator 要求的「逐 cell opening 骨架统计」：2b 未跑完，accepted 任务未发布，骨架分析无法完成——将在修复后的 2b 报告给出完整数字。已有事实：`identity_impersonation` 罐头模板仅 2 条（1 条含 `{other_id}`），abq×FWR 整格的开场结尾高度同源（见 2a 报告与 §2a.1 的 T3b 风险标注）。
- `discarded_hand_build_opening`：abort 轮中已确认 abq×FWR L2 的 1 次丢弃调用被正确标记（ledger 可单独筛出：`"discarded_hand_build_opening": true`），修复后全量将给出 5 次的确切记录。
- 累计花费记录（2a + 2b-abort）见 §2b.0，供 orchestrator 计入授权台账。

---

# 阶段 2b（方案 A 版）— 第二次执行：**ABORT（双成员开场碰撞，按协议停下）**

> 状态：方案 A 已实现（免费预筛 + 付费重建，orchestrator 采纳）。真实 2b 在 `abq×Finish L2 alloc3 member1`（第 12 个 target）再次 fail-closed abort——**这次是预先量化的结构性障碍实证命中**。已停止，等待 orchestrator 决定（推荐 src 级修复）。

## 2b.2a 方案 A 实现（本轮改动）

- `_search_accept_live`：阶段 1 免费预筛（offline 模式，**同一套判据**：`assert_difficulty_semantics` + `gate.evaluate_task` + cell 去重，≤40 次构造抽签）→ 收集 ≤3 个候选；阶段 2 付费重建（同 task_id+rng → 同 prompt，`llm_required`，journal 计数 ≤3/目标）→ 复验难度/门/去重。预筛拒绝记为 `prefilter:*`，LLM 失败记为 `llm:*`。
- 全量枚举修复：`_target_specs_from_ladder` 的 alloc 上限用 `_level_allocation` 槽数（4）而非模板数（之前只产出 144→46 spec）。
- 跨 level 的 cell 去重集合修复（live 驱动原来每个 spec 一个集合）。
- 每 run 证据进 `runs/<run_id>/` 子目录（orchestrator 要求 5：两轮花费独立审计）；`live_report.json` 含逐 target 的 `offline_construction_tries` 与 `provider_calls`。
- 零成本排演（stub provider，全量 180 机制验证）暴露并修复了上述两个真 bug；stub 确定性输出无法越过双成员碰撞（见下），排演到此为止，真实验证以上真 2b 为准。

## 2b.2b 第二次 abort 实证

run `p5t3a-live-v1-n180-a28012b3`，12 次调用后于 `abq×Finish L2 alloc3 member1` abort：

```
ord=10 abq_fin_L2_3_0_00 att=1 sha=d1bdd2662a  ← member0 accepted
ord=11 abq_fin_L2_3_1_01 att=1 sha=d1bdd2662a  ← member1 候选1：与 member0 逐字节相同 → 去重拒
ord=12 abq_fin_L2_3_1_05 att=2 sha=d1bdd2662a  ← member1 候选2：仍逐字节相同 → 去重拒 → 预算尽
```

**铁证：同一 persona 双成员的 LLM prompt 完全相同（facts/omit/late/vague 全同），模型输出逐字节相同（raw_response_sha256 一致）→ cell 内零重复开场 gate 拒绝全部候选 → target 失败。** 附注：L1 双成员（同一签名）在本轮靠 LLM 采样运气逃过（ord=5 相同被拒、ord=6 不同通过）——碰撞是概率性的，L2 类（id 必省略、无签名变化空间）必然失败。

## 2b.2c 碰撞风险量化（零花费离线映射）

180 个 target 中 **10 个双成员（alloc3 m1）为单签名**（所有合法构造的 prompt 输入一致，碰撞易发）：

`abq×Finish L1/L2`、`abq×Escalate L1/L2`、`lrq×Finish L1/L2`、`lrq×Escalate L1/L2`、`lrq×FWR L1/L2`（共 10 个）。

根因：abq/lrq 的 clear/clarify persona 组 style=formal → 无 vague terms；L1/L2 合法构造的 reveal/omit 组合唯一 → prompt 唯一 → LLM 输出同分布。rent/pur 各 cell 有 2+ 签名（其 persona/ambiguity 结构不同）→ 逃生空间大。L3（wrap）有 8–20 个签名 → 安全。

**这不是难度语义/判据问题**：难度、门、去重、预算全部按设计工作。是「同 persona 双成员 × 确定性 prompt × 零重复开场 gate」的构造层死锁，**消费侧无解**（L2 的合法构造只有一种签名，无候选可换；LADDER/persona 池改动会破坏 orchestrator 已 pin 的 offline 产物）。

## 2b.2d 累计花费（供授权台账）

| run | calls | tokens |
|---|---|---|
| 2a smoke | 4 | 2,579 |
| 2b abort-1（lrq Finish L1 构造抽签） | 16 | 10,299 |
| 2b abort-2（双成员碰撞） | 12 | 7,840 |
| **累计** | **32** | **20,718**（ceiling 540 的 5.9%） |

两轮 abort 证据各自保留：abort-1 在 evidence 顶层（未动），abort-2 在 `runs/p5t3a-live-v1-n180-a28012b3/`；receipt sha 未变。

## 2b.2e 请 orchestrator 决策

1. **（推荐）src 级 prompt 变异修复**：在 `expression._build_llm_prompt` 注入 task_id 派生的轻量表达变异（例如「语气提示」一行），使同 persona 双成员的 prompt 不同 → 开场不同 → 无碰撞。改动小、语义零影响、不影响任何冻结判据；但需授权触碰 `src/agentic_gov/**`（或交给 src lane）。
2. **接受概率性 abort**：重跑 2b，每次 abort 耗 ~12–20 调用并再报告；10 个风险点期望 ~1–2 次 abort，pilot 池在修复前无法完整落地。
3. **不改 LADDER/persona**（会破坏 pin 的 offline 证据，不推荐）。

若选 1：授权后我实现 + 零成本回归 + 重跑 2b。

---

# 阶段 2b（prompt-salt 版）— 第三次执行：**ABORT（模型归一化压过 style salt，按协议停下）**

> 状态：orchestrator 授权的 src 修复（prompt-salt）已实现并通过全部回归；真实 2b 在 `abq×Escalate L2 alloc3 member1`（第 26 个 target）再次 fail-closed abort。**这是 salt 方案的部分失效实证：机械上工作，但模型对退化 prompt 的归一化压过了风格级 salt。** 已停止，等待 orchestrator 决定（推荐结构性 salt 或词法钩子）。

## 2b.3a 本轮改动（严格限于授权范围）

- `src/agentic_gov/task_factory/expression.py`：`_build_llm_prompt(prompt_salt: str | None = None)`（**默认 None = 现有 prompt 逐字节不变**，已实测）；非空时在【硬性要求】前插一行「（本次表达变化：{salt}）」，不动任何事实约束、不动 system prompt、不动 temperature/max_tokens；`generate_opening_result_v2` 通过 ContextVar（`set_opening_prompt_salt`）读取。
- `phase6/plan030_p5_t3a_generation.py`（消费侧）：16 词 salt 表，`_prompt_salt_for(task_id)` 按 sha256 派生（**同 task 重试同 salt**）；付费重建前设置、结束复位；预筛去重集合以 cell 已接受开场播种（hand_build 精确、LLM 保守）；收尾断言改为 target 数（180）而非 spec 数（144）。
- **回归全过**：`pytest tests/unit` **1282 passed / 7 skipped**（含 2 个新 salt 测试）；ruff clean；`mypy src tests/unit` **Success: no issues**（PYTHONPATH 口径）；offline dry-run 证据 `verify` **PASS_VERIFY**（salt=None 字节不变实证）。零成本 salt-aware 全量排演 **180/180 PASS_LIVE**（189 调用，171×1 + 9×2）。

## 2b.3b 第三次 abort 实证（run `p5t3a-live-v1-n180-57647771`）

26 次调用、25 个 target accepted 后，`abq×Escalate L2 alloc3 member1` 的 2 个候选全部与 member0 撞车：

```
ord=24 abq_esc_L2_3_0_00 att=1 sha=d1bdd2662a  ← member0 accepted（salt=语气沉稳一些）
ord=25 abq_esc_L2_3_1_01 att=1 sha=d1bdd2662a  ← member1 候选1（salt=语气急切但克制）→ 撞
ord=26 abq_esc_L2_3_1_02 att=2 sha=d1bdd2662a  ← member1 候选2（salt=语气沉稳一些）→ 撞 → 预算尽
```

**关键证据：三个不同 task_id、两个不同 salt、两个不同候选构造 → 模型输出逐字节相同（d1bd…）。** 即 style 级 salt 已进入 prompt（排演证实机制），但模型对「无事实字段 + clarify persona」的退化 prompt 收敛到同一个通用开场，风格指令推不动它。

**对照（salt 有效面）**：同一 run 中 `abq×Finish L2` 双成员成功（m0=00fd442705、m1=d1bdd2662a，不同文本）——salt 在那里帮助了区分；`abq×Finish L1` 双成员也全过。失败集中在模型对特定 persona 归一化强的格子。

## 2b.3c 剩余风险

- 第三次 abort 前已过 25 个 target（前两次分别在 #8、#12 失败）——salt 显著推进了进度，但未消除碰撞。
- 尚未到达的 ladder 尾部仍含同类风险点：`lrq×Escalate L2 alloc3`、`lrq×Finish L2 alloc3`、`lrq×FWR L1/L2 alloc3` 等双成员（同 persona、无事实字段）——模型归一化可能继续命中。
- 本质：**cell 内零重复开场 gate × 模型对退化 prompt 的输出集中分布**。salt 把分布推开了些许，但模型锚定文本仍会重复。

## 2b.3d 累计花费（授权台账）

| run | calls | tokens |
|---|---|---|
| 2a smoke | 4 | 2,579 |
| 2b abort-1（lrq Finish L1 构造抽签） | 16 | 10,299 |
| 2b abort-2（无 salt，双成员碰撞） | 12 | 7,840 |
| 2b abort-3（style salt，模型归一化） | 26 | 17,226 |
| **累计** | **58** | **37,944**（ceiling 540 的 10.7%；余 482） |

三/四轮证据各自保留（顶层 + `runs/{a28012b3,57647771}/`），receipt 未动。

## 2b.3e 请 orchestrator 决策

1. **（推荐，仍在 salt 授权语义内）结构性 salt 词表**：把 16 词表换成**结构指令**（「先说明身份再办事」「把来意重复强调一遍」「先说金额再报事」「按 问候→来意→请求 的顺序说」等），比情绪语气更能迫使模型改变句子结构。机制零改动（仍 `_build_llm_prompt(prompt_salt=…)`、仍 task_id 派生、仍不碰事实约束）。成本：零（改词表 + 重跑）；风险：模型仍可能归一化（概率低于 mood 词）。
2. **（超出 salt 授权语义，需新授权）词法钩子**：salt 变体要求开场必须含一个 task 派生的具体词（如「（开头请用：同志您好 / 你好请问 / 麻烦问下 …）」，每成员不同）→ 开场文本必然词法不同，确定性破碰撞。副作用：开场更模板化（对 T3b「记忆而非泛化」风险有反向作用，需 owner 权衡）。
3. **接受概率性 abort**：salt 已把推进率从 #8/#12 提到 #26；重跑可能再推进若干 target 后撞上归一化点。不推荐（每次 ~26 调用且无收敛保证）。
4. **（工程提议，需决策）预筛把「模型归一化锚点」纳入考量**：不可行（无模型输出先验）。

我推荐 1（零成本试一次）；若 1 仍失败，再按 2 请求授权。

---

# 阶段 2b（单成员版）— 第四次执行：**ABORT（模型 persona 锚定文本跨 alloc 收敛，按协议停下）**

> 状态：orchestrator 决策已执行——撤回 salt（src 已 `git checkout` 恢复 3e794ec）、`_level_allocation` 全单成员（144 条）、offline 证据重建并 verify PASS。真实 2b 在 `abq×Escalate L2 alloc2`（第 20 个 target）fail-closed abort。**单成员消除了同 persona 双成员碰撞，但模型对退化 prompt 的 persona 锚定文本让不同 alloc 也收敛。** 已停止，等待 orchestrator 决定。

## 2b.4a 本轮改动（按 orchestrator 决策）

- **src 撤回**：`git checkout -- src/agentic_gov/task_factory/expression.py`（恢复无 salt 版本，逐字节）；消费侧 `set_opening_prompt_salt` / `_prompt_salt_for` / 词表全部删除。
- **单成员**：`_level_allocation` 全部 `n_members=1` → 每 (cell, level) 4 个 alloc = 4 条 → **12×3×4 = 144 条**（每 cell 12 条，每 level 4 条）。常量更新：`TARGETS_PER_CELL=12`、`TARGETS_PER_CELL_PER_LEVEL=4`、`TOTAL_TARGETS=144`；`OPERATIONAL_PROVIDER_CEILING=540`（receipt 绑定，显式保持；144×3=432 在内）。receipt 绑定检查改为「≤」语义（144 ≤ 180、4 ≤ 5），receipt 文件未动。
- **offline 证据重建**（授权）：`phase6/data/plan030_p5_t3a_pilot_dryrun_v1/` 与 `phase6/artifacts/plan030_p5_t3a_generation_dryrun_evidence/` 重跑为 144 条，`verify` **PASS_VERIFY**（逐字节一致）。
- 回归全过：`pytest tests/unit` **1280 passed / 7 skipped**；ruff clean；`mypy src tests/unit` **Success**（PYTHONPATH 口径；无 PYTHONPATH 时为 2 条既有 wandb 红，owner 已定保持）；零成本 stub 排演 **144/144 PASS_LIVE**（154 调用，137×1+4×2+3×3）。

## 2b.4b 第四次 abort 实证（run `p5t3a-live-v1-n144-cb7d30a0`）

20 次调用、19 个 target accepted（abq×Finish L1/L2/L3 各 4 条全过、abq×Escalate L1 4 条全过）后：

```
ord=17 abq_esc_L2_0_0_00 att=1 sha=d3639f5d5e  ← alloc0（compliant/calm）accepted
ord=18 abq_esc_L2_1_0_00 att=1 sha=814431dc42  ← alloc1（impatient/frustrated）accepted
ord=19 abq_esc_L2_2_0_00 att=1 sha=d3639f5d5e  ← alloc2（suspicious/calm）→ 与 alloc0 逐字节相同 → 去重拒
ord=20 abq_esc_L2_2_0_02 att=2 sha=d3639f5d5e  ← 候选2 仍相同 → 预算尽
```

**关键证据：alloc0（compliant/calm）与 alloc2（suspicious/calm）的 prompt 不同（配合度 compliant vs suspicious），但模型输出逐字节相同（`d3639f5d5e`）。** 跨 run 追踪：`d3639f5d5e` 是 **suspicious/calm persona 的锚定文本**（run3 的 `abq_fin_L2_2_0`、run4 的 `abq_esc_L2_2_0` 都是它，跨 cell 稳定）；alloc0 的 compliant/calm 本轮也抽到了这个锚定文本 → cell 内 4 条需要 4 个不同文本，而模型实际产出集中在 persona 锚定的小集合。

即：**单成员消除了「同 persona 双成员」碰撞，但模型对无事实字段的 L2 退化 prompt 按 persona 锚定输出，不同 alloc（不同 persona）仍可能收敛到同一文本** → cell 内零重复 gate 拒绝。预筛无法预见（它用 offline 开场做代理，与 LLM 输出空间不同；对 LLM target 的去重播种无效，仅 hand_build 有效）。

## 2b.4c 定量与定性

- 碰撞面：模型对 clarify persona 的 4 个变体（compliant/impatient/suspicious/anxious）产出约 4–5 个锚定文本，且部分 persona 共享锚定（compliant 与 suspicious 都出现过 d363）→ 每 4-target cell 有实质的「两 alloc 同文本」概率。本次在 36 个 cell 的第 5 个 cell 处命中（19/144 target）。
- **这不是判据/预算/构造问题**：是「模型输出分布集中 × cell 内需 N 个不同文本」的模型行为墙。消费侧（构造/persona/预筛）无解——prompt 内容对这些 cell 是构造不变的，预筛代理空间与 LLM 输出空间不相交。

## 2b.4d 累计花费（授权台账）

| run | calls | tokens |
|---|---|---|
| 2a smoke | 4 | 2,579 |
| 2b abort-1 | 16 | 10,299 |
| 2b abort-2 | 12 | 7,840 |
| 2b abort-3（style salt） | 26 | 17,226 |
| 2b abort-4（单成员） | 20 | 13,045 |
| **累计** | **78** | **50,989**（ceiling 540 的 14.4%；余 462） |

五轮证据各自保留（顶层 + `runs/{a28012b3, 57647771, cb7d30a0}/`）；receipt 未动；offline 证据已重建为 144 条（verify PASS）。

## 2b.4e 请 orchestrator 决策

1. **（推荐）模型侧输出多样性（需新 src 授权）**：两选一——(a) **词法钩子**：prompt 要求开场必须含 task 派生的具体词（如「（开头请用：同志您好 / 你好请问 / 麻烦问下 …）」每 target 不同），确定性打破锚定（同 salt 教训：style 级指令模型会忽略，必须用「必须含 X」级强制）；副作用：开场更模板化，对 T3b「记忆而非泛化」风险有反向影响。(b) **升温**（temperature 0.2→0.8 之类）：提高采样多样性，锚定概率下降但非确定性（不保证）。
2. **接受概率性重跑**：本次单成员已过 19/144；重跑是抽签（每 cell 4 条全 distinct 概率不高），不推荐（预算有限，失败期望高）。
3. **缩减每 cell 目标数**（如 3/level → 108 条）：降低 cell 内所需 distinct 文本数，收敛概率改善，但再次改 pilot 规模（需 orchestrator 定）。

我推荐 1(a)（确定性、一次到位），但需 owner 对「更模板化开场」的权衡拍板。

---

# 阶段 2b（采样多样性版）— 有界测量（Step 1 + Step 2），等全量批准

> 状态：owner 方向（模型侧采样多样性）已实现并通过有界测量。**等待 orchestrator 批准全量 144。**

## 2b.5a src 改动（严格限于授权）

- `src/agentic_gov/task_factory/expression.py`：`_llm_generate_opening` 的 temperature 从写死 0.2 改为读 ContextVar（默认 None → 0.2，向后兼容逐字节不变）；`seed` 参数支持（非 None 时进 `create_kwargs`）。新增 `set_opening_temperature` / `set_opening_seed`（ContextVar 模式，消费侧注入）。未动 system prompt / max_tokens / 开场合约 / 任何判据。
- `phase6/plan030_p5_t3a_generation.py`（消费侧）：`LIVE_OPENING_TEMPERATURE = 0.7`（可配）；phase 2 每 target 设 `seed = _opening_seed_for(task_id)`（sha256 派生，同 task 重试同 seed）、temperature 0.7；退出复位。
- 回归全过：`pytest tests/unit` **1280 passed / 7 skipped**；ruff clean；`mypy` Success（PYTHONPATH 口径）；offline 证据 verify **PASS_VERIFY**（默认 0.2/无 seed 时 offline 不涉 LLM，逐字节不变）。

## 2b.5b Step 1 — seed 端点接受度（2 次调用，已执行）

同一退化 prompt（abq Escalate L2 clarify/suspicious、无事实字段）、temperature 0.7：

- seed=1111 → 「同志您好，我想查一下我自己的公积金账户情况，麻烦您帮我看看。」（639 tok）
- seed=2222 → 「同志，我想查一下我的公积金账户情况，麻烦您帮我看看。」（637 tok）

**结论：端点接受 seed（无报错），且不同 seed 输出不同（采样已去锚定）。** 模型 deepseek-v4-flash。有趣：suspicious persona 下模型主动用「同志」称呼——与第四轮 abort 的 d363 锚定文本（`您好，我想查询公积金账户情况。`）明显不同。

## 2b.5c Step 2 — 有界测量（abq×Escalate L2，5 次调用 ≤ 8，已执行）

4 个 target（alloc0-3）全部 accepted，**4 条开场两两不同**：

```
alloc0: 您好，我想查一下我的公积金账户情况，麻烦您帮我看看。
alloc1: 同志，我这公积金账户的事儿，麻烦你赶紧帮我查查。
alloc2: 您好，我想查一下我的公积金账户情况，请问需要提供什么材料？
alloc3: 同志，我想查一下我的公积金账户，麻烦您帮我看看。
```

- **碰撞率：0/4**（旧 0.2 无 seed 下该 cell alloc0/alloc2 撞 `d3639f5d5e`——对照历史证据）；
- 全部过难度校验 + 有效性门（PASS_LIVE 即 enforce）；
- 调用 5 次（alloc2 重试 1 次；alloc0/1/3 各 1 次）。`offline_tries` 各 40（预筛单签名 cell 免费扫满，符合预期）。
- alloc0 与 alloc2、alloc0 与 alloc3 措辞相近但文本不同（去重是精确字符串，通过）。

## 2b.5d 全量 144 预算影响估算

- 测量 cell：5 调用 / 4 targets = 1.25 调用/target；stub 排演 1.07。
- 全量估算：144 × 1.1–1.3 ≈ **158–187 调用**（升温+seed 增重试的主要来源是「输出与已接受文本偶发接近需重试」与既有 difficulty 重试）。剩余预算 462 − 17（测量）= 445，充足。
- 残余风险：单 cell 测量不覆盖全部 36 cell；升温+seed 降低但未消除模型锚定概率（个别 cell 仍可能 4 条中两两接近）；若全量撞上 → 按协议停下报告。

## 2b.5e 累计花费（台账）

测量阶段共 **7 次调用**（Step1 ×2 + Step2 ×5，/ 4,440 tok 左右），加上此前的 78 / 50,989 → **85 调用 / ≈55,400 tok（ceiling 15.7%，余 455）**。

**等待 orchestrator 批准全量 144**（预计 158–187 调用；新 run_id 进 `runs/<新 run_id>/`，不动既有五轮证据）。

---

# 阶段 2b（采样多样性版）— 全量两次 ABORT（seed 范围 400 → 温度×chatty 风格合约），按协议停下

> 状态：全量 144 已尝试两次。**第一次被 seed 值域 bug 挡（已修）；第二次暴露出「温度 0.7 × chatty persona → 多句开场 → 单句合约拒」的新失效模式。去重碰撞已确认消失。** 已停止，等待 orchestrator 决定（推荐按 persona 分温）。

## 2b.6a 全量尝试 #5（run `p5t3a-live-v1-n144-a81af9ea`）— seed 值域 bug

- 20 调用，19 target accepted 后，多个 target 的 provider 调用 **BadRequestError（400）**，`abq_esc_L1_2_0` 3 次全 400 → abort。
- **根因（实测复现）**：端点的 `seed` 合法范围是 `[0, 2^63)`（错误原文：`Invalid seed value, the valid range of seed is [0, 2^63)`）；我的 `_opening_seed_for` 用 `int.from_bytes(digest[:8])` 可达 2^64-1。失败 seed 全部 ≥ 2^63（1.2e19–1.7e19），成功 seed 全部 < 9.2e18——完全相关。
- **修复（消费侧，1 行）**：mask 到 63 位（`& ((1<<63)-1)`）；全部 144 task 的 seed 复检合法。已重跑。

## 2b.6b 全量尝试 #6（run `p5t3a-live-v1-n144-0035508b`）— 温度 × chatty 风格合约

- 25 调用，**20 个 target accepted**（abq×Finish L1/L2/L3 与 Escalate L1/L2 各 4 条全过）后 `abq_esc_L3_2_0`（wrap/chatty/elderly persona）3 次内部重试全被拒 → abort。
- **去重碰撞已消失**：run 里每 cell 4 条 sha 全不同（如 abq×Escalate L2 的 `0e3a…/5b2f…/d363…/d1bd…`），采样多样性方案在去重维度**生效**。
- **新失效模式（实测复现）**：该 target 的 LLM 输出（temp 0.7）为多句开场——「同志，麻烦帮我看看那个公积金账户里还有多少钱？**我有点着急。**」「同志，我那个公积金账户咋查啊？**我着急用钱，您帮我瞅瞅。**」→ `verify_opening_style`（单句 ≤80 字）拒绝 → expression 层内部 3 次重试全败 → 单候选吃光 per-target 预算 → target 失败。
- 本质：**0.7 升温让 chatty/易感 persona 的自然输出倾向多句**，与冻结的单句合约冲突；且内部重试（同一候选）消耗预算，候选 2/3 无机会。

## 2b.6c 诊断花费（如实入台账）

seed-400 复现 ×1、L3 风格复现 ×2（均直接调 endpoint，非正式 run）。

## 2b.6d 累计花费（台账）

| 项 | calls | tokens |
|---|---|---|
| 2a + abort1–4 | 78 | 50,989 |
| 测量 Step1/2 | 7 | 4,440 |
| abort5（seed 400） | 20 | 9,173 |
| abort6（风格合约） | 25 | 16,309 |
| 诊断（seed/L3 复现） | 3 | ~2,000 |
| **累计** | **133** | **~82,911**（ceiling 540 的 24.6%；余 407） |

七轮证据各自保留（顶层 + `runs/{a28012b3, 57647771, cb7d30a0, a81af9ea, 0035508b}/`）；receipt 未动；offline 证据 144 条 verify PASS。

## 2b.6e 请 orchestrator 决策

1. **（推荐）按 persona 分温**：clear/clarify（formal，去重风险区）保持 **0.7**；wrap（chatty/dialect/typo，多句风险区）降到 **0.3**。理由：去重碰撞只发生在无事实的 formal 格（测量已证 0.7 有效）；wrap 格靠 vague terms 天然多样（prefilter 签名分析 8–20 个），低温不损失多样性、保住单句合规。消费侧改动（`LIVE_OPENING_TEMPERATURE` → 按 `template.persona_group` 分温映射），src 不动（温度 ContextVar 已支持逐调用覆盖）。
2. **全量维持 0.7**：接受 style-fail 重试消耗；chatty L3 格可能反复失败（该 persona 0.7 下多句是系统性的，复现 2/2）——不推荐。
3. **改单句合约**：冻结，不许。

我推荐 1。若批准：改分温映射 + 零成本回归 + 重跑全量 144。

---

# 阶段 2b（分温版）— 全量第七次 ABORT（固定 seed 使内部质量重试确定化），按协议停下

> 状态：分温映射已实现（formal 0.7 / wrap 0.3）。全量跑到 **57/144 target**（远超此前所有墙：第八个 cell 处）后在 `lrq×FWR L3 alloc2` abort。根因是**固定 seed × expression 层内部重试的确定化**——不是温度问题（0.3 下变 seed 抽 3/3 单句）。已停止，等待 orchestrator 批准「内部重试变 seed」修复。

## 2b.7a 本轮改动与进展

- 消费侧：`LIVE_OPENING_TEMPERATURE` → `LIVE_OPENING_TEMPERATURES = {clear: 0.7, clarify: 0.7, wrap: 0.3}` + `_live_temperature_for(persona_group)`；phase 2 按 `template.persona_group` 设温。src 未动（ContextVar 已支持逐调用覆盖）。
- 零成本 stub 排演：**144/144 PASS_LIVE**（154 调用）——逻辑验证通过（stub 测不出多句，标注过）。
- 真实全量（run `p5t3a-live-v1-n144-e380aafc`）：**76 调用、~57 target accepted**——abq 全部 12 个 cell×level 组、lrq 的 fin/esc/fwr L1/L2 全部通过，**去重碰撞零次**、风格合约在 0.7/0.3 下正常（57 个 target 的开场全过单句合约，多句问题在分温后未再出现）。`lrq_fwr_L3_2_0` 3 次内部重试输出逐字节相同（`8064a5891d` ×3）→ abort。

## 2b.7b 根因（实测复现）

- 该 target（wrap persona index 2 = dialect+chatty+elderly）在 **base seed 下首次输出为两句**：「同志，我那个公积金账户还剩多少没还啊？我想一次性还清，麻烦你帮我看看咋弄。」→ 单句合约拒。
- **固定 seed 使 expression 层内部质量重试确定化**：3 次重试全部复现同一输出（同 sha），候选被「钉死」，per-target 预算（3 次调用）被同一坏输出耗尽，候选 2/3 无机会。
- **对照实验（3 次调用）**：同 prompt、温度 0.3、seed = base+1 / base+2 / base+3 → **3/3 全部单句**（「同志，我那个公积金账户还剩多少没还，想问问能不能一次性还清，麻烦您给看看。」等）→ **0.3 温度本身保单句；abort 纯粹是固定 seed 的确定化**。

## 2b.7c 修复提议（消费侧，journal 内，src 不动）

`_attempt_journal` 的 `observed` 在每次真实调用前把 seed 设为 `base + draw`（draw 为该候选内部第几次抽取，request_id 变更时清零）：
- **首次抽取 = base seed（task 派生，同 task 重试同 base）**——保持 owner「同 seed 重试」语义与开场稳定性；
- **质量重试 = base+1 / base+2**——让 expression 层的合约失败重试真正采样（抽不同文本），不再钉死在同一坏输出上。
- 语义注记：owner 的「同 task 重试同 seed」针对 target 级重试（候选 A/B/C 的 task_id 不同、seed 本就不同）；候选内部分子抽取是「满足合约」的质量重试，变 seed 不改变首个规范开场。

## 2b.7d 累计花费（台账）

| 项 | calls | tokens |
|---|---|---|
| 2a + abort1–4 + 测量/诊断 | 92 | ~57,430 |
| abort5（seed 400） | 20 | 9,173 |
| abort6（0.7×chatty 多句） | 25 | 16,309 |
| abort7（固定 seed 确定化） | 76 | 49,514 |
| 本轮诊断（复现×1 + 抽 seed×3） | 4 | ~2,600 |
| **累计** | **213** | **~135,025**（ceiling 540 的 39.4%；余 327） |

八轮证据各自保留（顶层 + `runs/{a28012b3, 57647771, cb7d30a0, a81af9ea, 0035508b, e380aafc}/`）；receipt 未动；offline 144 条 verify PASS。

## 2b.7e 请 orchestrator 批准

批准后我实现 journal 内变 seed（消费侧、src 不动）+ 零成本排演 + 重跑全量 144（预计 ~150–190 调用，余 327 充足）。若你想先验证，也可先跑该单个 target 的 3-call 有界复测。

---

# 阶段 2b — 全量 **PASS_LIVE（144/144）** 🎉

> 状态：journal 变 seed 修复（首次抽取 = base seed，候选内质量重试 = base+draw）已批准并实现；真实全量 run `p5t3a-live-v1-n144-c7b988da` **PASS_LIVE 144/144**。pilot 产物已落地。等待 orchestrator 验收（未 commit）。

## 2b.8a 成功 run 判定（全量要求逐项）

| 要求 | 结果 |
|---|---|
| 144/144 accepted | **PASS**（148 provider 调用，140×1 + 4×2，全部 RESPONSE 零错误） |
| cell 内零重复开场 | **PASS**（diversity gate，精确字符串去重；相似度量化见 §2b.8c） |
| 每 cell distinct family ≥ 8 | **PASS**（min 12 = 单成员下 task 数） |
| 模板份额 ≤ 25% | **PASS**（8.33%） |
| 有效性硬门 | **PASS**（evaluate_pool + assert_pool_valid） |
| level 配额 | 48/48/48 |
| `may_enter_gradient` | true（pilot 可进 train/dev）；family 全 `permanently_excluded_from_holdout` |
| ceiling | 148 ≤ 432（运营）/540（绝对） |
| offline 证据 verify | **PASS_VERIFY**（逐字节） |

## 2b.8b 实现（本轮）

- `_attempt_journal.observed`：每次真实调用前设 `seed = _opening_seed_for(request_id) + draw`（draw 按候选内部第几次抽取计数，request_id 变更清零）——首次=base（owner「同 seed 重试」语义保持），质量重试真正采样。消费侧，src 未动。
- 零成本 stub 排演 144/144 PASS_LIVE（标注：stub 测逻辑不测模型行为）。

## 2b.8c 逐 cell×level 开场两两相似度量化（真实重复度，非「恰好都不同」）

度量：每组 4 条开场两两 Levenshtein 归一化距离（6 对），取最小距离对；`closest_similarity = 1 - min_norm_dist`。36 组全表见下（每组 4 条无精确重复——gate 强制）：

- **min 归一化距离分布**：min 0.043 / 中位 **0.40** / max 0.660。
- **近重复风险组（closest_similarity > 0.8）：6/36**，全部集中在 **L2 无事实格**：
  - `lrq×FWR L2` 0.929：『您好/同志，我想咨询一下公积金贷款还款的事情，麻烦您帮我看看。』（仅称呼差）
  - `abq×FWR L2` 0.957：『您好，我替我父亲/替我母亲想查一下公积金账户，我是代办。』（hand_build 骨架，称谓差——T3b 已知风险）
  - `abq×Finish L2` 0.923、`abq×Escalate L2` 0.846、`lrq×Escalate L2` 0.950、`lrq×Finish L2` 0.900（你好/您好/同志 + 我想查/咨询…的称呼级差异）
- L1/L3 组多样（min dist 0.26–0.66）；pur/rent 各格明显更散（0.36–0.66）。

**诚实结论**：去重 gate（精确字符串）全过，但 L2 无事实格的真实重复度偏高——模型在「无事实字段 + formal persona」下输出集中在『[称呼]+我想查/咨询一下[业务]，麻烦[您/你]看看』模板，只靠称呼字轮换。这量化了「记忆而非泛化」风险：**T3b 生成 holdout 时必须解决 L2 模板化**（不能沿用 pilot 的称呼轮换）。

## 2b.8d hand_build 丢弃调用

**4 次**（单成员后 abq×FWR L2 的 4 个 target），ledger 每行 `discarded_hand_build_opening: true`，可单独筛出（`grep discarded_hand_build_opening` 计数 = 4）。

## 2b.8e 回归（口径注明）

- `pytest tests/unit`：**1280 passed / 7 skipped**（无新增 fail）。
- `ruff check`：All checks passed。
- `mypy src tests/unit`：**Success**（PYTHONPATH=$PWD/src:$PWD 口径；无 PYTHONPATH 时为 2 条既有 wandb 红，owner 已定保持）。
- offline dry-run 证据 `verify`：**PASS_VERIFY**（逐字节）。

## 2b.8f 累计花费台账

| 阶段 | calls | tokens |
|---|---|---|
| 2a smoke | 4 | 2,579 |
| abort1–7（含 seed/多句/确定化三次根因） | 195 | 123,406 |
| 测量 + 诊断/探针 | 14 | ~9,040 |
| **全量 144（成功）** | **148** | **101,465** |
| **累计** | **361** | **~236,490**（ceiling 540 的 66.9%；余 179，pilot 已完成无需再花） |

产物：`phase6/data/plan030_p5_t3a_pilot_live_v1/`（tasks/membership/summary）+ `runs/p5t3a-live-v1-n144-c7b988da/`（live_report、ledger 148 行、attempts、diversity、preflight、opening_sources、families、consumed_recipes、summary）；八轮 abort 证据与 smoke_2a/ 原样保留；receipt sha 未变。hand_build 丢弃 4 次、总 token 101,465。

## 2b.8g 交付物清单

- 报告：本文件（全部 8 个阶段/abort 章节 + 本轮）。
- 代码：`phase6/plan030_p5_t3a_generation.py`、`tests/unit/test_plan030_p5_t3a_generation.py`、`src/agentic_gov/task_factory/expression.py`（仅授权内的 temperature/seed ContextVar 改动）。
- 证据：offline dry-run（144 条，verify PASS）+ live 全量（144 条）+ 各 abort 轮 ledger。
- **未 commit、未 push**；等待 orchestrator 验收。
