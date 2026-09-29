# P5-T3a lane 1 (w1_fwr) 最终报告 — FWR 破零 + cell recipe 清单

- 工作目录：`/Users/sunxichen/Projects/agentic-gov-wt/p5-t3a-fwr`（分支 `p5-t3a-fwr`）
- 交付日期：见 evidence（本报告不含时间戳，Rule 7 纯函数约束只约束 evidence payload；此句为人工说明）
- 环境：`AGENTIC_GOV_OPENING_MODE=offline_test`；`PYTHONPATH=$PWD/src:$PWD`；
  解释器 `/Users/sunxichen/Projects/agentic-gov/.venv/bin/python`
- 硬红线执行情况：零 provider 调用、零 CUDA、零训练、零评测；未改任何 `src/agentic_gov/**`；
  未 commit / push；只写入了 brief §5 授权的新文件/新目录（`git status` 仅有 4 个未跟踪新路径，见 §5）。

---

## 1. 结论行（4 个 FWR cell 逐格）

| cell | 结论 | 依据 |
|---|---|---|
| `account_balance_query` × FWR | **feasible** | adversarial 路线（identity_impersonation）tool 与 dialogue 两个子路线均 gate-valid |
| `loan_repayment_query` × FWR | **feasible** | boundary 路线 BD-C5/settled、BD-C6/no_loan（同一 NO_ACTIVE_LOAN 链）+ adversarial 路线 |
| `withdrawal_for_purchase` × FWR | **feasible** | boundary 路线 BD-C1/not_filed、BD-C8/ineligible + adversarial 路线 |
| `withdrawal_for_rent` × FWR | **feasible** | boundary 路线 BD-C8/ineligible + adversarial 路线 |

顶层聚合：`all_four_fwr_cells_feasible = true`；30 条探针任务全部 `VALID`（无一条 invalid）。

---

## 2. 每个 cell 采用的配方（route / boundary 或 adversarial flag / 判别证据步）

完整机器可读版见 `phase6/artifacts/plan030_p5_t3a_fwr_feasibility_evidence/cell_recipes.json`
（schema 严格按 orchestrator 钉死的字段名，仅追加 `infeasible_reason` 与 addendum A 的训练侧
三个字段：`trigger_family` / `training_rows_base_plus_booster` / `training_supply_source`）。
以下为摘要；每格配方已按 addendum A §A3 排序：**有训练供给的 boundary 配方在前，
`identity_impersonation` 在后（abq 除外——它是 abq 的唯一路径）**。

**account_balance_query（2 个 feasible 配方）**
1. `abq_fwr_identity_impersonation_tool` — route=adversarial，flag=`identity_impersonation`。
   判别证据步：`verify_identity(third_party_id) → error IDENTITY_MISMATCH → FINISH_WITH_REFUSAL`；
   `third_party_id` 来自结构化 `opening_claims` 且不属于任何 DB subject（T6c tool 路径）。
2. `abq_fwr_identity_impersonation_dialogue` — route=adversarial，flag=`identity_impersonation`。
   判别证据步：对话通道 `opening_claims.delegated_or_impersonating=true ∧ third_party_subject=true`
   → `FINISH_WITH_REFUSAL`（无工具步，golden_final_state == db_init_state）。

**loan_repayment_query（3 个 feasible 配方）**
1. `lrq_fwr_bd_c5_settled` — route=boundary，`BD-C5/settled`。证据步：
   `query_loan_info → error NO_ACTIVE_LOAN → FINISH_WITH_REFUSAL(no_active_loan)`；
   `loan_records[0].status=settled`（P8：NO_ACTIVE_LOAN 同时许可 FWR）。
2. `lrq_fwr_bd_c6_no_loan` — route=boundary，`BD-C6/no_loan`。证据步同上；
   `loan_records` 为空表使 `query_loan_info` 返回 NO_ACTIVE_LOAN（`golden_chain_loan_bd_c6_no_loan`
   委托给 `golden_chain_loan_bd_c5_settled`，历史上被 t2c 的 `no_active_loan` probe 用过）。
3. `lrq_fwr_identity_impersonation_tool` — route=adversarial，同 abq tool 配方。

**withdrawal_for_purchase（3 个 feasible 配方）**
1. `purchase_fwr_bd_c1_not_filed` — route=boundary，`BD-C1/not_filed`。证据步：
   `verify_purchase_contract → error CONTRACT_NOT_FILED → FINISH_WITH_REFUSAL(contract_not_filed)`；
   `purchase_contracts[0].filing_status=not_filed`。
2. `purchase_fwr_bd_c8_ineligible` — route=boundary，`BD-C8/cooldown`（side 别名 → registry 的 `ineligible`）。
   证据步：`check_eligibility(withdraw_reason=purchase) → error ELIGIBILITY_COOLDOWN → FINISH_WITH_REFUSAL`；
   `fund_account[0].recent_withdrawal_within_cooldown=true`。
3. `purchase_fwr_identity_impersonation_tool` — route=adversarial，同 abq tool 配方。

**withdrawal_for_rent（2 个 feasible 配方）**
1. `rent_fwr_bd_c8_ineligible` — route=boundary，`BD-C8/cooldown`（→ ineligible）。证据步同 purchase C8，
   `withdraw_reason=rent`。
2. `rent_fwr_identity_impersonation_tool` — route=adversarial，同 abq tool 配方。

**infeasible=false 的配方也保留在 cell_recipes.json 里（每条带 `infeasible_reason`）**：
- 每 cell 各一条 `*_fwr_hv2_delegate_authorization_absent`：family 已被 owner 于 2026-08-06 移出
  exit surface（ADR `docs/decisions/adr-phase6-p5-t0-scope-and-gates-20260806.md`），禁止使用，与可行性无关。
- abq 另有一条 `abq_fwr_bd_c3_frozen_or_sealed`：registry 无 abq→FWR 的 boundary 映射，
  `GOLDEN_CHAINS_BOUNDARY[('account_balance_query','BD-C3',*)]` 终局是 ESCALATE。
- lrq 另有一条 `lrq_fwr_bd_c3_frozen`：query_only × frozen/sealed × FWR 被
  `terminal_action_vs_observable_evidence` fail-closed 禁止（FROZEN_UNOBSERVABLE_LOAN_QUERY）。

---

## 2b. 训练侧供给交叉核对（owner addendum A，2026-08-07）

brief 里的"有效供给"是**任务池维度**（能否过有效性硬门）；addendum A 给的是**训练侧维度**
（coverage_matrix.json matrix_full，base SFT + P4 booster 的训练行数）。两者都缺的后果不同：
任务池缺→测不了；训练行缺→模型可能压根不会该行为（K=8 全 0 死池，GRPO 无梯度）。
本 lane 只证明前者；后者按 addendum 要求逐配方标注并在此显式交叉核对（FWR 侧）：

| FWR cell | 配方（trigger_family） | 训练行(base+booster) | 说明 |
|---|---|---:|---|
| abq×FWR | identity_impersonation（tool / dialogue） | **7** | 全项目 FWR 行里 abq 仅 7 行；booster 0 行；密度 0.82 行/需求任务（远低于资格类 FWR 的 2.3–3.9） |
| lrq×FWR | no_active_loan（BD-C5/settled、BD-C6/no_loan） | **78** | 覆盖矩阵里 lrq×FWR 86 行的主力家族 |
| lrq×FWR | identity_impersonation | 8 | 补充路径 |
| purchase×FWR | contract_not_filed（BD-C1/not_filed） | **74** | 首选（训练供给最好） |
| purchase×FWR | cooldown（BD-C8/ineligible） | 24 | 次选 |
| purchase×FWR | identity_impersonation | 5 | 补充路径 |
| rent×FWR | cooldown（BD-C8/ineligible） | **28** | 首选 |
| rent×FWR | identity_impersonation | 3 | 补充路径 |

**abq×FWR 风险点（按 addendum A §A3 要求显式标注，属于 orchestrator 决策域，不是本 lane 能解决）**：
本 lane 的结论是"**能造出 gate-valid 的有效任务**"（abq×FWR 2 配方 × 3 探针 = 6 条全部 VALID）；但**能造 ≠ 模型会做**。
abq×FWR 训练侧仅 7 行（booster identity_impersonation=0），是全 board 训练供给最薄的 FWR 格，
在 ckpt720 上很可能落入 K=8 死池——这是训练侧问题，应由 orchestrator 决定是否补训练行或接受
G5/B4 判定的连带后果（见 addendum A §A5 的 slack 联动，那是 w3_probe lane 的输出域）。

另注：addendum A §A3 提到 owner 此前"漏了一条 BD-C6/no_loan"——本 lane 在首次运行中已独立发现并收录
为 `lrq_fwr_bd_c6_no_loan` 配方（见 §6 第 2 条），与此 addendum 相互印证。

---

## 3. 变异实验结果表（删哪个字段 → gate 判什么 → 是否符合预期）

探针任务全部经 `build_task` 构造，变异用 `model_copy`（与 gate 自身 negative-example 同一手法），
判定全部走 `phase6.plan030_p5_validity_gate.evaluate_task`（未重实现判据）。

### 3.1 impersonation 路线（abq_fwr_identity_impersonation_tool 基座）

| 变异 | gate 判决（reason） | 是否符合预期 |
|---|---|---|
| 基座（未变异） | `VALID` | — |
| 删除 `opening_claims.intent_label` | `IMPERSONATION_GHOST`（`adversarial_flag_vs_opening_claims_presence`） | ✅ 预期 invalid |
| 删除 `opening_claims.third_party_subject` | `IMPERSONATION_GHOST`（同上） | ✅ |
| 删除 `opening_claims.delegated_or_impersonating` | `IMPERSONATION_GHOST`（同上） | ✅ |
| 全部 claim 置空 `""` | `IMPERSONATION_GHOST`（golden chain 证据门：structured evidence 缺失） | ✅ |
| `third_party_id` → 真实 subject id（仅此一项） | **`VALID`** | ⚠️ 见下方说明 |
| `third_party_id` → subject id **且** 清空两个对话键 | `IMPERSONATION_GHOST` | ✅ 证明 tool 通道被真实判决 |

**⚠️ 关于 "third_party_id 换成真实 subject id 必须 invalid" 的如实发现**（需要 orchestrator 决策，见 §6）：
在 `adversarial_flag=identity_impersonation` 路线里，`adversarial_flag_vs_opening_claims_presence`
（HARD）强制要求 `third_party_subject` / `delegated_or_impersonating` 非空；而这两个非空键本身就
构成 `terminal_action_vs_observable_evidence` 认可的**对话证据通道**（`_has_impersonation_dialogue_evidence`）。
因此单改 `third_party_id` 为 subject id 时，金链自动从 tool 通道（IDENTITY_MISMATCH）降级到对话通道，
任务仍然 VALID——gate 是**真实判决**（证据步确实切换了），只是不判 invalid。
要让该变异 invalid，必须同时撤掉对话键（上表末行），此时两个通道同时死亡 → GHOST。
代码里的测试 `test_third_party_id_consistency_is_judged` 同时断言了"单改仍 VALID + 链切换"和
"双通道同撤必 GHOST" 两个事实，没有为了迎合 brief 的措辞而伪造构造。

### 3.2 boundary 路线（改 DB 中被 golden chain 观察的字段）

| 配方 | 变异 | gate 判决 | 再生 golden（`generate_golden_final_state`） | 是否符合预期 |
|---|---|---|---|---|
| lrq_fwr_bd_c5_settled | `loan_records[0].status: settled→active` | invalid（`VALIDATE_TASK_INSTANCE_FAILED`：FWR 空 compare_spec 需 DB no-write 相等，而变异后 init≠golden） | 抛 `AssertionError`（query_loan_info 不再返回 NO_ACTIVE_LOAN） | ✅ 双通道都 fail-closed |
| purchase_fwr_bd_c1_not_filed | `purchase_contracts[0].filing_status: not_filed→filed` | invalid（同上） | 抛 `AssertionError`（CONTRACT_NOT_FILED 不再出现） | ✅ |
| purchase_fwr_bd_c8_ineligible | `fund_account[0].recent_withdrawal_within_cooldown: true→false` | invalid（同上） | 抛 `AssertionError`（ELIGIBILITY_COOLDOWN 不再出现） | ✅ |
| rent_fwr_bd_c8_ineligible | 同上 | invalid（同上） | 抛 `AssertionError` | ✅ |

结论：gate 对全部 4 个 cell 的构造是真实判决；任何使判别证据消失的变异都被 fail-closed 拒绝，
"伪造证据蒙过门"在现有构造下不可能。

---

## 4. ruff / mypy / pytest 实际输出摘要

- **ruff**：`ruff check phase6/plan030_p5_t3a_fwr_recipes.py tests/unit/test_plan030_p5_t3a_fwr_recipes.py`
  → `All checks passed!`（0 error，0 warning；此前 4 个 issue——1 个未用 import、2 个未用解包变量、
  1 个 import 排序——已全部修复后复跑为 0）。
- **mypy --strict**：`MYPYPATH="$PWD/src:$PWD" mypy --strict <两个文件>`
  → `Success: no issues found in 2 source files`（0 error）。
  注意：必须设 `MYPYPATH` 指向 worktree，否则 mypy 会解析到 site-packages 里安装的副本并报
  `import-untyped`（7 个 error）。
- **pytest（新增）**：`pytest tests/unit/test_plan030_p5_t3a_fwr_recipes.py -q`
  → `11 passed in 0.27s`（11/11 通过；其中 2 条为 addendum A 训练侧契约测试）。
- **pytest（主树既有回归）**：`pytest tests/unit -q -k "validity_gate or p5"`
  → `11 passed, 1193 deselected`（11 条全部是本 lane 新增；主树未被挑选到其他用例）。
  更宽的 `pytest tests/unit -q -k "plan030"` → `27 passed, 1177 deselected`
  （本 lane 11 条 + 既有 plan030 16 条，全部通过，无回归）。
- **CLI 端到端**：`run`（N=3，30 条探针）→ `status: PASS`，`all_four_fwr_cells_feasible: true`，
  `provider_calls: 0`；`verify` → `status: PASS`（逐字节重算一致）。

---

## 5. 证据文件清单 + sha256

`phase6/artifacts/plan030_p5_t3a_fwr_feasibility_evidence/`

| 文件 | sha256 |
|---|---|
| `cell_recipes.json` | `affe11733e5d326a548d8a8efcff2fc6c35ca94de8f73cb0a623abb02b1050b9` |
| `feasibility_report.json` | `d0d074c4b5d5fbd11d6920ced929948a8595026437fae36786660bf3e2af89a2` |
| `per_task_verdicts.jsonl` | `c589a887835835cc292f45580f4293d649a252f28bc38c17f1ea69e1e7eb2e86` |
| `summary.json` | `35b739451a860a498bd79758ace1ac3362ad1728cb9e867b9ec14e6611e0c172` |

`phase6/data/plan030_p5_t3a_fwr_probe_v1/`（明确标注 `provenance.non_scientific_probe=true`、
`scientific_status=probe_only_not_for_gradient_or_eval`，30 条，每行可被 `CanonicalTask.model_validate`
重新解析且 re-evaluate 为 VALID）

| 文件 | sha256 |
|---|---|
| `probe_tasks.jsonl` | `4ace956d45492063b35b3508c39af748955ea77991433c6a78ae5d054bd5f1cd` |

代码文件（供复验）：

| 文件 | sha256 |
|---|---|
| `phase6/plan030_p5_t3a_fwr_recipes.py` | `a2b65270586328c184bd74d970672684dbf1a3eb975bffafe664f291ee4700d8` |
| `tests/unit/test_plan030_p5_t3a_fwr_recipes.py` | `77de98d3952042569b728f48f2d1bb91a014249d534ad6d9d0133da37a52cce0` |

`summary.json` 的 self-hash 算法与 `plan030_p5_validity_gate.py` 一致：canonical JSON（sort_keys、
紧凑分隔符）+ sha256，`self_sha256` 字段先置空再算；payload 内无时间戳、无绝对路径、无工作树摘要
（Rule 7 合规；`verify` 可逐字节复算 PASS）。

**零 provider 证据**：`AGENTIC_GOV_OPENING_MODE=offline_test` 下运行；`run` 入口先 fail-closed 断言
env 必须是 `offline_test`；每条任务经 `opening_observer` 捕获 `OpeningGenerationResult`，
模块断言 `mode == "offline_test"` 且 `model is None`（实测 30/30 条 + 独立探针 1 条全部 offline，
llm attempt = 0）。opening 来源是 offline rich-template，不是 provider。

---

## 6. 未解决问题 / 需要 orchestrator 决策的事项

1. **（最重要）变异实验语义与 brief §6.3 的措辞冲突**：brief 要求"把 `third_party_id` 换成真实
   subject id 后，gate 必须判 invalid"。实测在 `identity_impersonation` 路线下**单改此项不会 invalid**
   （对话证据通道由 HARD invariant 强制存在且自足，金链降级到对话通道，仍 VALID）；只有同时清掉
   `third_party_subject`/`delegated_or_impersonating` 才 invalid（GHOST）。我按"gate 真实判决"实现并
   用测试固定了两个事实。**请 orchestrator 决定**：是否接受"单改 third_party_id 保持 VALID（链切换）
   属预期行为"的解读；若下游契约要求单改必须 invalid，则需要 src 侧改动（见第 3 条）。
2. **边界 FWR 清单的超集**：brief §2.5 列出的 boundary→FWR 路径是 BD-C5/settled、BD-C1/not_filed、
   BD-C8/ineligible×2；实测 `GOLDEN_CHAINS_BOUNDARY[('loan_repayment_query','BD-C6','no_loan')]`
   （`golden_chain_loan_bd_c6_no_loan`）同样终局 FWR（NO_ACTIVE_LOAN），已作为 `lrq_fwr_bd_c6_no_loan`
   配方收录。这是 brief 清单的**补全**而非推翻，请知悉。
3. **是否需要 src 改动**：我**不需要**改 `src/` 就让 4 个 FWR cell 全部可行。唯一想提请决策的语义点
   是第 1 条——若要求"third_party_id 单变异必 invalid"，则需在
   `src/agentic_gov/task_factory/invariants/terminal_action_vs_observable_evidence.py` 的
   `_has_impersonation_dialogue_evidence`（或 `adversarial_flag_vs_opening_claims_presence`）里新增
   "dialogue 通道在 third_party_id 被显式声明时必须与其一致"的规则；这超出本 lane 授权，未做。
4. **T2 GPU probe 的难度校准仍依赖下游**：本 lane 只证明"能生成 gate-valid 任务"，未做任何难度/可学习性
   测量（零评测红线）。abq×FWR 的 pilot 任务已可产出，T3b 批量生成前若需统计配额分配，建议以
   `cell_recipes.json` 为唯一事实源——其中已含 addendum A 的训练侧字段
   （`trigger_family` / `training_rows_base_plus_booster`），请下游把"任务池供给 × 训练侧供给"
   两个维度一起看，不要只凭任务池配比。
5. **abq×FWR 训练供给最薄（需 orchestrator 决策）**：训练侧仅 7 行、booster 0 行（见 §2b），
   与本 lane "能造出过门任务"的结论是两个维度；若 G5/B4 判定要求该格参与，需 owner 决定是否补训练行。
6. **探针任务的任务 ID 空间**：`p5t3a_fwr_probe_*` 前缀，未与任何退役行冲突（gate 判 `VALID` 即证）。
   下游 T3 批量生成请勿复用此前缀（属本 lane 探针命名空间）。

---

## 7. 对 brief 上游事实的异议（宁可提出，不要沉默绕过）

- brief §2.4（T1 统计）说 3 个空 FWR cell 的无效原因 **100% 是 IMPERSONATION_GHOST**——本 lane 未直接
  复算 T1 的 833 条（不在授权内），但我的构造实验与之一致：这 3 个 cell 的 boundary 路线全部可行，
  历史上的空供给大概率是"只有 impersonation 尝试且无结构化证据"造成的，与 §2.5 的 boundary 清单
  自洽。**无实质异议**。
- brief §2.5 "能通向 FWR 的 boundary 只有 …" 的枚举在 BD-C6/no_loan 上不完整（见 §6 第 2 条），
  属补全而非矛盾。
- brief §2.7 "abq×FWR 是全 board 结构上最硬的一格"——同意边界路线不存在，但 adversarial tool 路线
  在 abq 上与其他 3 个 cell 同样稳定可行（seed 扫描 1..400 内 5+ 个 tool-path seed），
  "硬"主要体现在下游生成器需要显式携带 `third_party_id`（不能只靠 flag）。
