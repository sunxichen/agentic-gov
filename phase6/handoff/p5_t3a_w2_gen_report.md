# Worker report — P5-T3a lane 2 (`w2_gen`): pilot 生成器 + 难度阶梯 + 多样性 gate

> 日期：2026-08-07 · Worker：w2_gen · Worktree：`agentic-gov-wt/p5-t3a-gen`（分支 `p5-t3a-gen`）
> 状态：**全部交付完成** — dry-run PASS / verify PASS / 180 条全过门 / 零 provider 调用 / ruff+mypy+pytest 全绿

---

## 0. 一句话结论

**生成器 + 难度校验器 + 多样性 gate 已落地并通过全部离线门**：12 cell × 15 条 = **180 条** dry-run 任务全部
过 `plan030_p5_validity_gate` 有效性硬门与多样性 gate，L1/L2/L3 各 5 条/cell；全程 **0 次 provider 调用**
（ledger 0 行，opening 来源 180/180 为 `offline`）。FWR 4 个 cell 按 lane-1 的 `cell_recipes.json` 接口消费，
本轮用自建 fixture 配方（`w2_gen_fixture_v1`）证明接口正确；真实配方由 orchestrator 合并后重跑即得。

---

## 1. 交付物清单（仅本 lane 允许写入的路径）

| 路径 | 内容 |
|---|---|
| `phase6/plan030_p5_t3a_difficulty.py` | 难度阶梯定义 + 机械校验器（`DifficultyLevel` / `difficulty_profile` / `assert_difficulty_semantics` / `derive_difficulty_level`） |
| `phase6/plan030_p5_t3a_generation.py` | pilot 生成器（配额 / family / 多样性 gate / 有效性收尾门 / provider 治理骨架 / CLI：`dry-run`、`preflight`、`verify`、`run`） |
| `tests/unit/test_plan030_p5_t3a_difficulty.py` | 难度校验器测试（36 组合 + 3 个变异实验 + ghost + 无恒真断言） |
| `tests/unit/test_plan030_p5_t3a_generation.py` | 生成器测试（12 cell 配比 / 零 provider / 多样性三条违规用例 / 无效任务不落地 / 缺 recipe / 无 receipt / verify 字节翻转 / 默认常量钉死） |
| `phase6/data/plan030_p5_t3a_pilot_dryrun_v1/` | offline dry-run 产物（`tasks.jsonl` 180 行 / `membership.jsonl` / `summary.json`；顶层警告"不可进任何梯度或评测路径"） |
| `phase6/artifacts/plan030_p5_t3a_generation_dryrun_evidence/` | 证据：`dryrun_report.json` / `diversity_report.json` / `pilot_families.json` / `zero_call_preflight.json` / `provider_call_ledger.jsonl`（0 行）/ `opening_sources.jsonl` / `consumed_cell_recipes.json` / `summary.json` |

未触碰：`src/**`、既有 `phase6/plan030_p5_*.py`、既有 `phase6/data|artifacts/**`、`tickets/**`、`docs/**`、另两个 lane 的文件。`git status` 仅 6 条新增，零修改。

---

## 2. 12 cell × 3 难度产出表（attempted / valid / invalid，失败原因）

dry-run 报告：**180/180 accepted**，候选尝试 254 次，被拒 74 次（全部由搜索在预算内找到合法替代，无任何
cell×level 失败）。表中 `5/5 (0r)` = 5 valid / 5 attempted，0 次 rejected candidate。

| cell | L1 | L2 | L3 | 主要被拒原因 |
|---|---:|---:|---:|---|
| account_balance_query × Escalate | 5/5 | 5/6 | 5/6 | difficulty 1 + dup-opening 1 |
| account_balance_query × Finish | 5/14 | 5/6 | 5/6 | **difficulty 4 + dup 5**（L1 需身份证在开场中，抽样遗漏率高） |
| account_balance_query × FinishWithRefusal | 5/5 | 5/15 | 5/5 | **dup-opening 10**（hand-build 开场短语池被 4 家族轮询，搜索重试解决） |
| loan_repayment_query × Escalate | 5/6 | 5/8 | 5/6 | difficulty 2 + dup 3 |
| loan_repayment_query × Finish | 5/9 | 5/9 | 5/7 | difficulty 8（L1/L2 的 id 抽样）+ dup 2 |
| loan_repayment_query × FinishWithRefusal | 5/6 | 5/6 | 5/5 | difficulty 1 + dup 1 |
| withdrawal_for_purchase × Escalate | 5/7 | 5/5 | 5/5 | difficulty 2 |
| withdrawal_for_purchase × Finish | 5/11 | 5/5 | 5/6 | difficulty 3 + dup 3 |
| withdrawal_for_purchase × FinishWithRefusal | 5/7 | 5/5 | 5/5 | difficulty 2 |
| withdrawal_for_rent × Escalate | 5/12 | 5/13 | 5/5 | difficulty 8 + dup 7 |
| withdrawal_for_rent × Finish | 5/7 | 5/7 | 5/5 | difficulty 3 + dup 1 |
| withdrawal_for_rent × FinishWithRefusal | 5/6 | 5/6 | 5/7 | difficulty 2 + dup 2 |

被拒原因分布（74 次）：`difficulty` 40（搜索候选的抽样未命中声明难度，多为 L1 要求"身份证在开场中"时
high-knowledge persona 的 30% omit 抽样把 id 漏掉 → 校验器判为需要追问 → L2 → 按设计拒绝，换 task_id 重试）；
`duplicate_opening_in_cell` 34（同 cell 内精确开场重复检测在起作用，搜索换候选解决）。
**没有任何一条是"gate 判无效"或"build 失败"** —— 说明 12 个 cell 的构造路径本身全部有效。

---

## 3. 难度校验器：能机械判定什么 / 不能判定什么（如实）

**能机械判定**（全部来自 golden chain + reveal policy / ambiguity profile / persona / structured claims，无字符串启发式）：

1. **判别证据存在性**：`Escalate/FWR` 必须有 golden chain 里的可观察证据步（error 步 / 结构化 `opening_claims`
   冒名证据 / user-requested-human 开场信号 / combined|overdue 贷款 result-driven 观察），且 chain 推得的终局
   必须等于声明终局；否则 EVIDENCE_MISSING（任意等级都拒绝 —— 正是历史 L1 致命错误）。
2. **证据首次可观察步序**：`evidence_first_step`（error 步索引 / opening 信号 = 0 / result-driven 的
   `query_loan_info` 步 / Finish 的首个业务步）。
3. **是否需要澄清**：证据步之前 golden chain 消费的字段（id/合同号/金额/还款额）是否 `reveal_in_opening`；
   含 identity_impersonation 的 D-8 例外镜像（第三-party id 走 claims 通道不需要 reveal），以及"claims 有
   third-party id 但开场文本不含该 id 字面值 → 必须追问"的精确 token 检查。
4. **低清晰度包裹**：`vague_terms` / `late_reveal_fields` 非空、`style==dialect`、`language_clarity∈{typo_heavy, mixed_codes}`。
5. **等级推导 + 声明等级比对**：L1=证据在首个业务步且无澄清无包裹；L2=需要一次澄清或恰好一次额外查询；
   L3=包裹或证据更晚（>一次额外查询）。

**不能机械判定**（如实报告，未用近似替代）：

1. **对话轮内用户实际说了什么**（simulator 行为）——任务 JSON 只声明 opening 与 claims，无法证明模拟器
   在澄清轮里真的把线索说出来；这是 K8/probe 阶段的事，不在任务结构内。
2. **"低清晰度"的程度**——只能判"有包裹标记"，不能判"包裹是否真的遮住了判别信息"（用结构化标记作代理）。
3. **L2 的两种机制（一次正确追问 vs 一次额外查询）不互相区分**——profile 里合并为一个 `requires_clarification`
   布尔 + 步序差，报告两者分别落 L2 的路径。
4. **result-driven（combined/overdue）假设模型看到查询结果内容**——机械上只核对 chain 的 ESCALATE reason
   与 DB 的 loan 记录，不解析 sandbox 输出。
5. **证据之后的写步难度**（recovery 链）未建模——Finish cell 本轮只用 happy 链。

---

## 4. 两个难度变异实验 + 三条多样性规则（实验结果）

**变异实验（difficulty 测试套件，全部按预期失败即通过）：**

1. **删 L1 判别证据 → 必须报错**：
   - (a) 把 abq×Escalate L1 的 BD-C3 frozen 换成 active（error 步消失，chain 变 happy Finish 而声明终局仍为
     Escalate）→ `EVIDENCE_MISSING` 抛错 ✓；
   - (b) 把 impersonation L1 的 `opening_claims` 清空（历史 ghost 形态）→ chain 构造失败 → `EVIDENCE_MISSING` 抛错 ✓。
2. **L3 改成第一步暴露证据 → 必须报错（等级虚标）**：把 abq×Escalate L3 的 wrap persona + ambiguity 换成
   clear（包裹去除）→ 推导为 L1 → 对声明 L3 抛 `LEVEL_OVERDECLARED` ✓。
3. **L1 声明但证据需要追问 → 必须报错**：把 abq×Escalate L1 的 `reveal_policy[id_number]` 改为
   `reveal_when_requested` → 推导为 L2 → 对声明 L1 抛 `LEVEL_UNDERDECLARED` ✓。
4. 附加：wrong-level 声明（L1 任务声 L2/L3 等 4 组）全部抛错，证明非恒真断言。

**三条多样性规则（生成测试套件，各有一"违反即抛错"用例）：**

1. 模板份额 >25%：60/180 同一模板 → 抛 `template share` ✓；
2. 每 cell distinct family <8（15 任务同一 family）→ 抛 `distinct families` ✓；
3. 同 cell 内精确重复开场 → 抛 `identical opening` ✓；
   另：重复 task_id → 抛 ✓。

真实 180 条池的多样性报告：**max template share 8.3% ≤ 25%**；**每 cell distinct family = 12 ≥ 8**；
144 个 family（36 个双成员 + 108 个单成员，family 大小分布 {2:36, 1:108}）；cell 内零重复开场。

---

## 5. 多样性阈值取值与理由

- **`MIN_DISTINCT_FAMILIES_PER_CELL = 8`**（模块常量，测试钉死）：8/15 ≈ 53% 的 cell 是 distinct family，
  意味着任何单一 family 在 cell 内至多 ~2 条（13%），配合 family-unique holdout（DEFF~1）与 family-clustered
  bootstrap，任何单一家族的表述漂移都无法单独撑起一个 cell 的统计结论。低于 8 会让"记忆少数 family"污染
  泛化测量；8 在本 ladder 的构造能力内（12 个 cell 全部实现 12 个 family ≥ 8）。
- **`MAX_TEMPLATE_SHARE = 0.25`**：brief 规定 ≤25%，直接采用；真实池最大 8.3%，余量充足。
- 判定粒度说明：模板 = (task_type, concept, boundary_id, side, adversarial_flag)；family = 模板 ×
  persona × family-seed（同一实体骨架）。

---

## 6. ruff / mypy / pytest 实际数字

- `ruff check`（4 个新文件）：**All checks passed**（0 error）。
- `mypy --strict`（`MYPYPATH="$PWD/src:$PWD"`，2 个新模块）：**Success: no issues found**。
- `pytest tests/unit/test_plan030_p5_t3a_{difficulty,generation}.py -q`：**23 passed**。
- `pytest tests/unit -q -k "p5 or validity_gate or task_factory"`：**45 passed, 1173 deselected**
  （新增 23 + 既有 22，无回归）。
- 全量 dry-run：**PASS_DRYRUN（180 accepted）**，`verify`：**PASS_VERIFY**（逐字节重算一致，0 provider）。

---

## 7. 证据文件清单 + sha256

### `phase6/data/plan030_p5_t3a_pilot_dryrun_v1/`
| 文件 | sha256 |
|---|---|
| tasks.jsonl | `21fcf1f7f1e785ea9cffdb1f876cad94b5f0a21a8c990a978c65891d8f1a758d` |
| membership.jsonl | `6644c5be76bc2d8a9209d89d684c5d5c004d593fffd6664a69c8aa11da7f8d9d` |
| summary.json | `399fe60fb01df07de19cd6a62d5a0d6646c82b60bda860b0c76f478a4d0507ee` |

### `phase6/artifacts/plan030_p5_t3a_generation_dryrun_evidence/`
| 文件 | sha256 |
|---|---|
| dryrun_report.json | `5503090d96f374a3…`（前 16 hex） |
| diversity_report.json | `e3b876cc0933c7fd…` |
| pilot_families.json | `f5358b41fb8fed66…` |
| zero_call_preflight.json | `fb18b39af7f5434b…` |
| provider_call_ledger.jsonl | `e3b0c44298fc1c14…`（**0 字节**） |
| opening_sources.jsonl | `079372e81aa19178…`（180 行，source 全 `offline`） |
| consumed_cell_recipes.json | `bbc43376a135c341…`（fixture 配方规范副本，provenance `w2_gen_fixture_v1`） |
| summary.json | `3ca2073847b415b5…` |

自哈希算法与 `plan030_p5_validity_gate` 一致：canonical JSON（sorted keys + compact）+ sha256，`self_sha256`
先置空再算。**所有字节比对的 payload 无时间戳 / 无绝对路径 / 无工作树摘要**（Rule 7 已注释于代码）。

---

## 8. 真实生成（provider）阶段还缺什么

- **预计调用数**：opening 生成 1 次/任务（成功即 1 次；验证失败重试），180 目标 → 期望 ≈ **180 次调用**，
  上限 `operational_provider_ceiling = 180 × 3 = 540`（`max_attempts_per_target = 3`）。历史参考 P4-T2A
  ~832 tokens/call（deepseek-v4-flash），180 次 ≈ 15 万 tokens，成本可忽略。
- **receipt 校验点**（骨架已就位）：`require_owner_receipt()` 在**任何 llm 模式入口**前校验文件存在 + 期望
  sha256 + document_type/status/owner_decision_id/self_authorization_forbidden；`run` 命令第一步即调它，
  缺 receipt 立即拒绝（当前 `OWNER_RECEIPT_SHA256 = None`，未 pin，故今日一切 llm 路径均拒绝）。
- **期望 owner 授权的确切范围**：
  1. 批准 T3b 授信：mint 一份 `cell_recipes.json` 同源治理的 owner receipt（document_type
     `ORCHESTRATOR_RECORDED_OWNER_P5_T3A_PROVIDER_AUTHORIZATION_RECEIPT`）并把期望 sha256 pin 进模块；
  2. 授权对**恰好 180 条 pilot 目标**（12 cell × 15）执行 opening 生成（deepseek-v4-flash，预算 ≤540 调用），
     **任务构造本身无需 provider**（纯离线已全部过门）；
  3. 授权 lane-1 的 `cell_recipes.json` 合并 + 重跑 dry-run/verify（FWR 4 cell 换真实配方）；
  4. T3b 批量（3,100–3,200 条）复用本生成器接口：配额读 contract、recipe 读文件、family/多样性/有效性门
     与默认 5/5/5 配比已按放大规模设计（`_ladder_template_usage(k)` 已按任意 k 校验 ≤25% 份额）。
- **`run` 的形态**：已实现为"receipt 校验通过后仍拒绝执行"的骨架（本 lane 永不调 provider）；T3b 在此处
  接入真实 opening 路径（`expression._llm_generate_opening` 或 opening_batch），ledger/ceiling 已就位。

---

## 9. addendum A 落实（训练侧覆盖矩阵）

1. **触发源已按训练供给选择**：Escalate cell 未用 `bank_not_linked`（lrq/purchase 侧 0 训练行）——ladder 中
   Escalate 触发源为 `loan_overdue`/`combined_loan`（lrq，407 行）、`contract_buyer_mismatch`（purchase，
   230 行）、`frozen_sealed_account`/`user_requests_manual`（rent，97/203 行）；FWR cell 首选训练供给最好的
   boundary 配方（purchase: BD-C1 not_filed 74 行 / rent: BD-C8 cooldown 28 行 / lrq: BD-C5 settled →
   no_active_loan 78 行），`identity_impersonation` 仅作补充路径。fixture recipes 已带
   `trigger_family` + `training_rows_base_plus_booster`（来源注明 addendum A）。
2. **abq×Escalate（0 行）与 abq×FWR（7 行）先验风险已标注**：这两格无任何有训练供给的触发源（abq 上
   frozen/user-requests-manual 均为 0 行，FWR 仅 identity_impersonation 7 行、booster 0 行），ckpt720 上
   K=8 大概率死池或极稀。**pilot 的任务有效性 ≠ 模型会做**——训练供给不足是 orchestrator 的问题，
   在此显式点出。对应地，这两格的 L1 形态（证据第一步工具报错/开场即暴露）已按 A4.1 落实，未放宽判据。
3. **按训练供给调整配比建议表（默认保持 5/5/5 均分，不改默认）**：

   | cell | 训练行 | 建议 | 理由 |
   |---|---|---|---|
   | abq×Escalate | 0 | 偏 L1 | 死池风险，L1 是唯一可能进入 2–6/8 的形态 |
   | abq×FWR | 7 | 偏 L1 | 同上 |
   | rent×FWR | 31 | 偏 L1/L2 | 供给稀（1–3/8 预测） |
   | lrq×FWR | 86 | 维持均分 | 可学带 |
   | purchase×FWR | 103 | 维持均分 | 可学带 |
   | purchase×Escalate | 230 | 维持均分 | 可学带偏高 |
   | rent×Escalate | 306 | 维持均分 | 可学带偏高 |
   | lrq×Escalate | 407 | 偏 L2/L3 | 偏饱和，L1 无信息量 |
   | abq×Finish | 385 | 偏 L2/L3 | 偏饱和 |
   | purchase×Finish | 356 | 偏 L2/L3 | 偏饱和 |
   | lrq×Finish | 678 | 偏 L3 | 饱和 |
   | rent×Finish | 1532 | 偏 L3 | 饱和，L1 毫无信息量 |

   配比调整由 orchestrator 看到 probe 数据后决定。
4. **G5 slack / B4 联动（只读算术，未改任何 gate 阈值）**：G5 要求 8 个稀有动作 cell 中 ≥6 个两尾 95% 下界
   >0；若 abq×Escalate 与 abq×FWR 为死池，剩余 6 格必须**全部**清 LB>0 → **slack = 0**；
   同时 GPU-E 的 B4 kill point 要求"≥8 个非 Finish cell 落在 2–6/8 带"，两格死池直接 FAIL。
   阈值变更是 owner 决策，本 lane 未触碰。

---

## 10. 需要 orchestrator 决策 / 未解决问题

1. **abq×FWR L2 的唯一可构造机制是 hand-build**（claims 携带 third-party id、开场文本不含 id 字面值 →
   模型须追问一次才能触发 `verify_identity→IDENTITY_MISMATCH`）。开场为手工短语（`我帮家里人…我是代办`），
   绕过了 build_task 的 opening 合约校验（`validate_task_instance` 全过，但 opening 内容校验是手工保证）。
   请 lane-1 配方确认此机制是否被认可；否则该格 L2 无替代构造。
2. **recipe 文件校验是 fail-closed 的**：要求 `schema_version==1` 且 `evidence_id=="PLAN030-P5-T3A-FWR-RECIPES"`。
   lane-1 若用不同 evidence_id 会拒绝 —— 请确认锁定值一致。
3. **`required_db_state` 应用器只支持极小 DSL**：`{"<table>": {"<field>": value}}` 补丁表首行，随后重推
   golden 状态并重校验；未知表/字段 fail-closed。lane-1 复杂配方（如 hv2 的 `delegate_authorizations` 全表）
   需 orchestrator 在合并前审阅；hv2 配方若含 `family_id`/`opening_claims` metadata 可经
   `required_metadata` 通道应用（字段白名单=TaskMetadata 字段），但 hv2 已被 D-P5-OWNER-4 移出 exit surface，
   不建议 pilot 使用。
4. **owner receipt 未 pin**：`OWNER_RECEIPT_SHA256 = None` 使 `run`/llm 模式全部拒绝 —— 这是设计意图
   （本 lane 零 provider），T3b 授权时由 owner/orchestrator pin。
5. **难度语义的边界是约定而非定理**：L2 与 L3 的边界（"一次澄清/一次额外查询" vs "更晚或包裹"）是
   按 §C2 落成机械规则的实现选择；若 orchestrator 想移动边界（例如把"第二次业务调用才报错"归为 L3），
   改动集中在 `plan030_p5_t3a_difficulty.py` 的推导规则 + 测试，不涉及判据。
6. **Finish cell 的 L3 无"晚出现"形态**：Finish 证据恒在首个业务步（约定），L3 只来自低清晰度包裹；
   Escalate/FWR 三种机制齐全。若希望 Finish 也有结构延迟形态，需要 recovery 链（`TEMPORARY_UNAVAILABLE` 等）
   进 ladder —— 超出本轮 brief，未做。

## 11. 对 brief 上游事实的异议

无实质异议。两处需注意的观察（非反驳）：

- brief 说 3 个 FWR cell 有效供给为 0、52 条有效 FWR 集中在 purchase —— 与 coverage matrix 的训练行分布
  （lrq no_active_loan 78 行 / rent cooldown 28 行 / purchase contract_not_filed 74 行）并不矛盾：训练行
  是 SFT/booster 供给，任务池有效性是另一件事；本 lane 的 ladder 已证明 **lrq/rent FWR 的 boundary 构造
  完全有效**（golden chain 注册表已有 settled/cooldown 路径），即"任务池供给"问题比 brief 表述的更乐观。
- §C2 的 L2"一次正确追问"在本实现中主要落为"必须字段未在开场中 → 澄清"，与"额外查询"共用同一布尔通道；
  文档已如实标注（§3.3）。

## 12. 复现命令

```bash
cd /Users/sunxichen/Projects/agentic-gov-wt/p5-t3a-gen
export PYTHONPATH="$PWD/src:$PWD"; export AGENTIC_GOV_OPENING_MODE=offline_test
PY=/Users/sunxichen/Projects/agentic-gov/.venv/bin/python
# fixture 配方（真实 lane-1 配方合并后换成 --recipes phase6/artifacts/plan030_p5_t3a_fwr_feasibility_evidence/cell_recipes.json）
$PY -c "import json, phase6.plan030_p5_t3a_generation as g; print(json.dumps(g.build_fixture_recipes(), ensure_ascii=False, sort_keys=True))" > /tmp/fixture_cell_recipes.json
$PY phase6/plan030_p5_t3a_generation.py dry-run --recipes /tmp/fixture_cell_recipes.json
$PY phase6/plan030_p5_t3a_generation.py verify --recipes phase6/artifacts/plan030_p5_t3a_generation_dryrun_evidence/consumed_cell_recipes.json
$PY phase6/plan030_p5_t3a_generation.py preflight --recipes phase6/artifacts/plan030_p5_t3a_generation_dryrun_evidence/consumed_cell_recipes.json
$PY -m pytest tests/unit -q -k "p5 or validity_gate or task_factory"
```
（重复 dry-run 前需清空两个目标目录 —— fail-closed 防覆盖；或指向新目录。）
