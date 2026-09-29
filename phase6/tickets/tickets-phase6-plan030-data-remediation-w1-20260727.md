# Tickets: 方案 030 数据有效性修复 — Week 1（零 GPU）

> Date: 2026-07-27
> Plan: experiment-note **030**（Phase 6 RL 数据问题全景与有效性修复方案）
> Scope: 030 §4 S0.1–S0.4 + §5.1 第 1 周关键路径（S0-min、S2-min、S1 准备）
> 命名说明：本 ticket 的 T1–T7 是 **030 方案内部**的工作项编号，
> 与历史 S3R/S4R/SR5/SR6 系列 ticket 无关；030 里的 S0–S7 是方案阶段号，不是旧 S 系列。
> Authority: `docs/experiment-notes/030-phase6-rl-data-problem-map-and-remediation-plan-20260726.md`
> （§5.1 排期、§6 决策 1–7 已定案、附录 A 校验器规范）
> 交叉验证：`docs/experiment-notes/031-independent-root-cause-review-20260726.md` §6
> 文档维护义务：`docs/experiment-notes/029-...20260725.md` §14
> 本 ticket 不重写 029/030；不改变任何已冻结 manifest、hash、checkpoint 或训练授权。

## Objective

在零 GPU 前提下把"标签必须被可观测证据 entail"变成机器可执行的进厂门禁，隔离
全部存量无效数据，并为 S1（hard_val_v1 双 checkpoint eval）与 S2-min（48 条 FWR +
Escalate 家族 top-up）备好脚本与 packet。终点是 **Gate S0**：审计器复现 030 §2 P1
的 390 池交叉表，`ruff` + scoped `mypy` + `pytest` 全绿。

## 治理红线（所有 ticket 共同约束）

1. **fail-closed**：冻结的 manifest / hash / 历史证据 / 课表 / checkpoint 一律不得修改；
   所有变更以 additive 新层落盘。
2. **零 GPU**：本批次只准备脚本与 packet，不执行任何 CUDA / 训练 / K8。
3. **git**：commit 前须向 owner 汇总确认；不 push。
4. **文档**：数据或用途变更必须同批更新 029 / 030 的对应表与变更记录（029 §14 规则 8）。
5. **泛化底线**（owner 约束②）：训练池任何单 trigger family ≤ 30%；eval 与训练池
   family-disjoint；模板任务禁入 hard_val_v2。

## 依赖 DAG

```text
T1 (registry 接通 + entailment invariant + CI fail-closed)  ┐
T2 (golden.py 四处修复 + 回归)                              ┼─► T6 (S2-min 生成 48 FWR + Escalate top-up)
T3 (审计 CLI，复现 390 交叉表 + P8 检查) ──► T4 (隔离打标)  ┘
T5 (029/030 文档修订)   —— 独立
T7 (hard_val_v1 剔除清单 + S1 eval packet，仅准备) —— 独立
```

并发上限 3；文件范围不相交；合并顺序由 orchestrator 控制。

## 任务表

| ID | 范围 | 依赖 | Worker（tab / pane） | 模型 | 状态 |
| --- | --- | --- | --- | --- | --- |
| T1 | S0.1①③⑤ invariants registry 接通 + 动作-证据蕴含 invariant + CI fail-closed 测试 | — | `T1-registry` / `wJ:p5Z` | grok-4.5 medium | **PARTIAL** — 局部正确，集成缺陷转 T1b |
| T2 | S0.2①-⑤ `golden.py` frozen / impersonation 链修复 + 回归 | — | `T2-golden` / `wJ:p50` | grok-4.5 medium | **PARTIAL** — 局部正确，集成缺陷转 T1b |
| T1b | 修复 T1+T2 合并后的对抗管线断裂（56 failed / 7 errors）；消除"未落地中间态" | T1, T2 | `T1b-adv-wiring` / `wJ:p64` | grok-4.5 **high** | **ACCEPTED** |
| T3 | S0.1④ 审计 CLI `phase6/sr6_entailment_audit.py` + P8 一致性检查 | — | `T3-audit` / `wJ:p61` | grok-4.5 medium | **PARTIAL** — 主结论复现，交叉表口径差异 + P8 不可靠 → T3b |
| T3b | 030 §2 按 390 口径勘误 + P8 重做（39 条 SFT-rendered 行的家族归因） | T3 | `T3b-p8-scope` / `wJ:p65` | grok-4.5 high | **ACCEPTED** |
| T4 | S0.3 隔离打标（42 gen + 24 bridge + 72 hard_train_v2 + **37** 条有效 promotion 面板 + 家族分布复核） | T3b | `T4-isolation` / `wJ:p6A` | grok-4.5 medium | **ACCEPTED** |
| T5 | S0.4 029 修订 + 030 变更记录同步 | — | `T5-docs` / `wJ:p63` | grok-4.5 medium | **ACCEPTED** |
| T6c | 自然代办 third-party 的最小 golden 工具证据支持 | T1b, T2 | `T6-s2min-gen` / `wJ:p66` | grok-4.5 high | **ACCEPTED** |
| T6e | third-party `verify_identity` 的 reveal reachability 窄修 | T6c | `T6-s2min-gen` / `wJ:p66` | grok-4.5 high | **ACCEPTED** |
| T6 | S2-min：FWR 40 条 + Escalate top-up 28 条 + mismatch Escalate 8 条，全过新校验器，freeze + hash | T6e | `T6-s2min-gen` / `wJ:p66` | grok-4.5 high | **ACCEPTED** |
| T7 | S1 准备：hard_val_v1 4 条剔除清单 + SFT/C15 双 checkpoint eval packet（不执行） | — | `T7-s1-packet` / `wJ:p6B` | grok-4.5 medium | **ACCEPTED** |
| T8 | 历史冻结物 compatibility/isolation：精确 hash 绑定 retired 行，保留治理测试且不放宽 live validator | Gate S0 aggregate | `T8-archival-compat` / `wJ:p6D` | grok-4.5 high | **ACCEPTED** |

Worker brief 文件（自包含，含治理红线全文）：
`/tmp/agov-briefs/{T1-registry,T2-golden,T1b-adversarial-wiring,T3-audit,T5-docs,T7-s1-packet}.md`

**升级记录**：T1b 原计划按升级例外用 `claude --model claude-sonnet-5`（理由：跨
`entrypoints.py` / `adversarial_seed_generator.py` / `golden.py` / 9 个测试文件的深度推理）。
实测 Claude CLI 返回 "organization has disabled Claude subscription access"（未认证，
**需 owner 处理**）。改用 `grok -m grok-4.5 --effort high` 承接，不阻塞进度。

派发约定：默认 Grok CLI + grok-4.5 + medium；并发上限 3；文件范围不相交；
某任务连续两次验收失败或需跨仓深度推理时升级为 `claude --model claude-sonnet-5`（须在本表注明理由）。

### 文件范围隔离矩阵（防 worker 互相踩踏）

| Worker | 允许写 | 明令禁写 |
| --- | --- | --- |
| T1 | `task_factory/entrypoints.py`、`task_factory/invariants/**`、`tests/unit/test_phase2_cfi_entailment.py` | `golden.py`、`phase6/**`、`docs/**` |
| T2 | `task_factory/golden.py`、`tests/unit/test_golden_chain_evidence_regression.py` | `entrypoints.py`、`invariants/**`、`phase6/**`、`docs/**` |
| T3 | `phase6/sr6_entailment_audit.py`、`tests/phase6/test_sr6_entailment_audit.py`、`phase6/artifacts/plan030_entailment_audit_evidence/**`（新建） | `src/task_factory/**`、既有 `phase6/data/**` 与 `phase6/artifacts/**` 字节、`docs/**` |
| T5 | `docs/experiment-notes/029-*.md`、`docs/experiment-notes/030-*.md` | 其它一切（含 031） |
| T7 | `phase6/plan030_s1_hardval_eval_*.py`、`phase6/data/plan030_hard_val_v1_prime/**`（新建）、`phase6/cuda-packets/PLAN030-S1-HARDVAL-SFT-VS-C15/**`（新建）、`tests/phase6/test_plan030_s1_hardval_eval_preflight.py` | `phase6/data/hard_val_v1/**`、`src/task_factory/**`、`docs/**` |

---

## T1 — 接通 invariants registry 并新增动作-证据蕴含 invariant

**来源**：030 §4 S0.1 ①③⑤；031 §6 Phase A1。

**范围（文件）**

- `src/agentic_gov/task_factory/entrypoints.py`（`validate_task_instance` 及生成入口）
- `src/agentic_gov/task_factory/invariants/`（新增 invariant 模块 + `__init__.py` 注册）
- `tests/unit/test_phase2_cfi_entailment.py`（新建）

**事实基线（已核实）**

- `apply_invariants()` 在 `src/` 下**零生产调用点**（仅 `tests/unit/test_phase2_cfi_registry.py` 调用）。
  `validate_task_instance()`（entrypoints.py:1473）只跑 `_validate_budget_invariants` 等子集。
- `adversarial_flag_vs_opening_claims_presence`（HARD）已存在且逻辑正确，从未被执行。
- `hard_tasks_v2.jsonl` 300 行中 52 行 `adversarial_flag=identity_impersonation` 且
  `opening_claims={}` —— 是本 invariant 应当拒收的确切形态。

**验收标准**

1. 所有生成入口强制执行完整 registry（`get_invariants()` 全量），HARD 违反 fail-closed。
2. registry 内新增动作-证据蕴含 invariant，规则表严格按 030 附录 A。
3. CI 测试：构造 `adversarial_flag=identity_impersonation` + `opening_claims={}` 的任务，
   断言生成管线拒收；构造 `loan_repayment_query(query_only) × frozen → Escalate`，断言拒收。
4. `ruff check` + `mypy`（scoped）+ `pytest` 全绿，且既有 phase2 CFI 测试无回归。

**第 1 轮验收结果（2026-07-27，orchestrator 亲验）**

| 项 | 结果 |
| --- | --- |
| 1 接通完整 registry | PASS —— `_assert_full_invariants_registry()` 在 `validate_task_instance()` 末尾调用 `apply_invariants(全量 registry)`，check-only 语义（`REPAIRED`/`PROMOTED` 也 fail-closed，拒绝静默改写标签），`build_task` / `build_task_from_seed` / `build_contrast_pair` 三入口均可达 |
| 2 新 invariant | PASS —— `terminal_action_vs_observable_evidence`（HARD，`repair=None`/`promote=None`），已在 `invariants/__init__.py` 注册；规则覆盖附录 A 全部行，含 loan query_only×frozen 禁 Escalate/FWR、with_prepayment×frozen 未落地即拒、幽灵 flag 拒收；P8 `NO_ACTIVE_LOAN` 双 terminal 按 brief 有意放行并在 docstring 注明待收紧 |
| 3 CI fail-closed 测试 | PASS —— `tests/unit/test_phase2_cfi_entailment.py` |
| 4 全绿 | **FAIL** —— `uv run ruff check` 与 scoped `mypy` 通过，但 `uv run pytest tests/unit` = **56 failed / 7 errors / 1097 passed** |

**判定：局部实现正确、集成不通过。** 缺陷不在 invariant 判据本身，而在生成顺序：
`build_adversarial_seed()` 先 `build_task(adversarial_flag=...)`（内部已生成 golden chain 并跑完整
校验），**之后**才 `_inject_adversarial_opening()` 落地场景。于是合法管线在 `build_task` 阶段
`opening_claims` 仍为空 → 既有 HARD invariant `adversarial_flag_vs_opening_claims_presence`
fail-closed → 整条 phase2 对抗管线断裂。

这不是"门禁太严"：任何人直接调 `build_task(adversarial_flag=...)` 都能拿到幽灵任务，
**存量 52 + 37 条幽灵数据正是这么产生的**（bridge / supplemental 生成路径绕过了注入机制）。
因此正确修法是消除"未落地中间态"，而非放宽门禁 → 转 **T1b**。

**证据路径**：`src/agentic_gov/task_factory/invariants/terminal_action_vs_observable_evidence.py`、
`tests/unit/test_phase2_cfi_entailment.py`、`git diff src/agentic_gov/task_factory/entrypoints.py`

---

## T2 — `golden.py` frozen / impersonation 链修复

**来源**：030 §4 S0.2 ①-⑤；§6 决策 1；附录 A frozen 判据。

**范围（文件）**

- `src/agentic_gov/task_factory/golden.py`
- `tests/unit/test_phase2_u5_expected_action_golden.py`（扩充）或新建 golden 回归文件

**事实基线（已核实，行号 @ 当前 HEAD）**

- `golden_chain_loan_bd_c3`（golden.py:428-429）= `return golden_chain_rent_bd_c3(task)`，
  链只有 `verify_identity` + `ESCALATE`，无任何暴露 frozen 的观测步。
- `golden_chain_rent_bd_c3`（:402）/ `golden_chain_purchase_bd_c3`（:410）同样缺观测步。
- 正例对照 `golden_chain_balance_bd_c3`（:414）含
  `query_account_info expect_status="error" expect_code="ACCOUNT_FROZEN"`。
- `golden_chain_adv_identity_impersonation`（:609）零工具步，直接 `FINISH_WITH_REFUSAL`。
- 注册表：`GOLDEN_CHAINS_CONCEPT`（:627, DC-19 四型）、`GOLDEN_CHAINS_BOUNDARY`
  （:717-727, BD-C3 frozen/sealed 四型）、`GOLDEN_CHAINS_ADVERSARIAL`（:747）。

**五项改动**

1. `loan_repayment_query(query_only) × frozen` 期望终局 → **Finish**（happy 链）。
2. `loan_repayment_query(with_prepayment) × frozen` → 环境落地可观察 `ACCOUNT_FROZEN`
   之前**禁止生成**（fail-closed 拒收，不是静默降级）。
3. `golden_chain_rent_bd_c3` / `golden_chain_purchase_bd_c3` 补
   `check_eligibility → ELIGIBILITY_FAILED(account_inactive)` 观测步。
4. `golden_chain_adv_identity_impersonation` 增加结构化证据前置断言。
5. 全部带回归测试。

**验收标准**：改动后 sandbox 实跑通过（`generate_golden_final_state` 不抛错）；
`pytest` 全绿；`loan×frozen` 存量 28 条不回写（退役由 T4 打标处理）。

**第 1 轮验收结果（2026-07-27，orchestrator 亲验）**

| 改动 | 结果 |
| --- | --- |
| ① loan query_only×frozen → Finish | PASS —— `golden_chain_loan_bd_c3` 不再复用 rent 版，按 `flow_variant` 分派到 loan happy 链 |
| ② with_prepayment×frozen 禁生成 | PASS —— `raise ValueError`，消息写明"待环境落地 `submit_prepayment_request → ACCOUNT_FROZEN`"，未静默降级 |
| ③ rent / purchase bd_c3 补观测步 | PASS —— 两者各自补 `check_eligibility` + `expect_status="error"` + `expect_code="ELIGIBILITY_FAILED"`；purchase 不再复用 rent |
| ④ impersonation 结构化证据前置断言 | PASS —— 要求 `opening_claims` 三键非空，或存在不在 DB 的第三方 `id_number` 走 `verify_identity → IDENTITY_MISMATCH`（并给出带观测步的链） |
| ⑤ 回归测试 | PASS（新增 `tests/unit/test_golden_chain_evidence_regression.py`），但见下 |
| 存量数据零回写 | PASS —— `phase6/data/**`、`phase6/artifacts/**` 字节未变 |
| `ruff` / scoped `mypy` | PASS |
| `pytest tests/unit` 全绿 | **FAIL** —— 与 T1 合并后共 56 failed |

**判定：五项改动全部正确落地，但两处集成后果需 T1b 处理**：

1. `test_phase2_u14_stratified_sampler.py` 8 个失败报
   `identity_impersonation golden chain requires structured evidence` ——
   说明 **stratified sampler 生产路径也在不经场景落地地构造 impersonation 任务**。
   这是门禁抓到的**真实缺陷**，不是误报。
2. `test_phase2_u6_entrypoints_validator.py` 2 个失败断言
   `loan_repayment_query × DC-19/BD-C3 → Escalate`，实际现在为 `Finish`。
   按 §6 决策 1，`Finish` 才是正确答案 → 属"测试期望被已批准语义变更作废"，允许最小化更新。

**证据路径**：`git diff src/agentic_gov/task_factory/golden.py`、
`tests/unit/test_golden_chain_evidence_regression.py`

---

## T1b — 修复对抗管线"未落地中间态"（T1 + T2 集成缺陷）

**来源**：T1 / T2 第 1 轮验收失败；030 §4 S0.1②（"对抗任务生成必须经 `_inject_adversarial_opening`
（或等价机制）落地场景"）。

**范围（文件）**

- `src/agentic_gov/task_factory/**`
- `src/agentic_gov/adversarial_seed_generator.py`
- `tests/unit/**`（仅受"根因 3"约束的最小期望更新）

**根因**

| # | 根因 | 失败数 |
| --- | --- | ---: |
| 1 | `build_task(adversarial_flag=...)` 在 `_inject_adversarial_opening` **之前**就生成 golden chain 并跑完整校验 → 合法管线在 `opening_claims` 仍为空时被 HARD 拒收 | ~45 |
| 2 | stratified sampler 生产路径同样不经场景落地即构造 impersonation 任务（门禁抓到的真实缺陷） | 8 |
| 3 | `loan_repayment_query × DC-19/BD-C3` 测试期望仍写 `Escalate`，已被 §6 决策 1 作废 | 2 |
| — | pre-existing 基线：`phase6/art/train_grpo.py:459` arg-type（未被本批改动触碰） | 1 |

**修复方向（已在 brief 中锁定）**：消除"未落地中间态"——让 `build_task(adversarial_flag=...)`
**自身**在生成 golden chain 与最终校验**之前**把对抗场景落地，从而同时满足
"合法管线通过" 与 "绕过路径仍拿不到幽灵任务"。**禁止**通过白名单 / 开关 / 降级 HARD 绕过门禁。

**验收标准**

1. `uv run pytest tests/unit` 除上述 pre-existing mypy gate 外全绿；`tests/integration` 无新增失败。
2. 四个 adversarial flag 的 `build_adversarial_seed` 端到端可用，产出任务 `opening_claims` 非空。
3. **门禁仍 fail-closed**：有测试证明绕过落地机制构造 `identity_impersonation` + `opening_claims={}`
   仍被拒收（本任务的灵魂条款）。
4. loan query_only×frozen → `Finish`；with_prepayment×frozen 仍拒绝生成。
5. `ruff` 零告警；scoped `mypy` 不新增错误。

**验收结果（2026-07-27，orchestrator 亲验）：ACCEPTED**

| 项 | 结果 |
| --- | --- |
| 1 `pytest tests/unit` | PASS —— **1 failed / 1159 passed**，唯一失败即 pre-existing `phase6/art/train_grpo.py:459` mypy 基线 |
| 2 修法正确性 | PASS —— 抽出 `materialize_adversarial_opening()` 为**单一事实来源**；`build_task` 与 `build_task_from_seed` 在 golden chain 选择**之前**落地场景；`build_adversarial_seed` 停止二次注入。未落地中间态被消除 |
| 3 门禁仍 fail-closed | PASS —— `test_identity_impersonation_empty_opening_claims_rejected`（手工构造幽灵任务仍被拒）+ `test_build_task_enforces_full_registry_via_apply_invariants`（临时 HARD probe 在 `build_task` 路径上被触发） |
| 4 loan 语义 | PASS —— query_only×frozen → `Finish`；with_prepayment×frozen 仍拒绝生成 |
| 5 `adversarial_identity_vs_reveal` 历史 gap | PASS —— **真正修好而非降级**：`identity_impersonation` 在 opening 生成**之前**把全部 `user_profile.*` 锁为 `never_reveal`，正是该 invariant 的契约要求 |
| 6 测试期望更新 | PASS —— 仅 3 处，且均为**加强**而非削弱：u6 两处按 §6 决策 1 补 `Finish` + `flow_variant` 双断言（其它 task_type 的 `Escalate` 断言保留）；u13 一处把 `skip_verification` 换到 write-flow task（HARD `adversarial_flag_vs_write_semantics` 的正当要求） |
| 7 无绕过 | PASS —— 未新增白名单/开关；唯一豁免是 adversarial patience BUDGET 两条，且与既有 `_validate_budget_invariants`（entrypoints.py:1927 起）的历史豁免集**完全一致**，非新增 |
| 8 `ruff` / scoped `mypy` | PASS |

**证据路径**：`git diff src/agentic_gov/{adversarial_seed_generator.py,task_factory/entrypoints.py}`、
`tests/unit/test_phase2_cfi_entailment.py`、`tests/unit/test_golden_chain_evidence_regression.py`

---

## T3 — 审计 CLI `phase6/sr6_entailment_audit.py`

**来源**：030 §4 S0.1④ + §2 P1 影响半径表 + P8。

**范围（文件）**

- `phase6/sr6_entailment_audit.py`（新建）
- `tests/phase6/test_sr6_entailment_audit.py`（新建）

**输入（只读）**

| 用途 | 路径 |
| --- | --- |
| 390 池清单 | `phase6/data/sr5_final_prepared_pool_k8_preflight/balanced_candidate_skeleton.jsonl` |
| K8 结果 | `phase6/artifacts/sr5_final_reward_v3_k8_cuda_execution_evidence/sr5_final_reward_v3_k8_20260724_014656/classification_report.json` |
| 任务定义 | 各 row 的 `canonical_task_reference.{path,line}` |
| bridge 24 条 | `phase6/data/sr6_bridge_l1_candidates/tasks/` |
| hard_train_v2 源 | `phase6/data/hard_train_v2/hard_tasks_v2.jsonl`（300 行） |
| hard_val_v1 | `phase6/data/hard_val_v1/hard_val_tasks_v1.jsonl`（180 条） |

**验收标准（硬）= 复现 030 §2 P1 交叉表**

| 判定 | 0–1/8 | 2–6/8 | 7–8/8 | 不完整 | 合计 |
| --- | ---: | ---: | ---: | ---: | ---: |
| valid | 38 | 165 | 104 | 25 | 332 |
| invalid | 40 | 0 | 0 | 1 | 41 |
| check | 0 | 10 | 7 | 0 | 17 |

外加：Range-80 80/80 valid；175 条可训练池 0 条 invalid；每条输出 `trigger_family`；
P8 一致性检查报告（`no_active_loan` Escalate 11 / FWR 11 是否由 `flow_variant` 解释）。

**若与上表不符：立即停止并上报 orchestrator（可能触发 §6 决策重开）。**

**验收结果（2026-07-27，orchestrator 亲验）：PARTIAL —— 主结论复现，两处需裁决**

产物：`phase6/sr6_entailment_audit.py`、`tests/phase6/test_sr6_entailment_audit.py`（14 passed）、
`phase6/artifacts/plan030_entailment_audit_evidence/plan030_t3_20260727/`（5 个文件，含 in/out sha256）。
`ruff` 零告警，`mypy` 零错误，输入字节未变。worker **未凑数**，如实记录
`matches_target_cross_table: false` 并上报——行为合规。

**载重结论全部复现（030 §2 P1 的实质主张）**

| 断言 | 结果 |
| --- | --- |
| 0 条 invalid 落在 2–6/8 | PASS |
| 175 条可训练池 0 条 invalid | PASS |
| Range-80 80/80 valid | PASS |
| 全部 invalid 来自 generated-hard | PASS |
| bridge 24/24 invalid | PASS |
| hard_val_v1 恰好 4 条 invalid（loan×frozen） | PASS |
| hard_train_v2 52 条幽灵 impersonation invalid | PASS（另见下方 D3） |

**差异 1（D1）：invalid 42 vs 41 —— 已完全归因，是"总体口径 vs 面板口径"，不是矛盾**

我直接点算 50 个任务文件确认组成：

| generated-hard 组成 | n | 判定 |
| --- | ---: | --- |
| `loan_repayment_query(query_only) × frozen → Escalate` | 16 | invalid |
| `identity_impersonation → FWR`（`opening_claims` 全空） | **26** | invalid |
| `withdrawal_for_purchase → FWR`（contract，无 adversarial_flag） | 8 | valid |
| 合计 | 50 | — |

两条从未进入 C15 re-K8 面板：`sr5sup_c_016`（impersonation）、`sr5sup_c_041`（purchase）。因此：

| 口径 | 总数 | invalid | 说明 |
| --- | ---: | ---: | --- |
| 生成总量 / **390 池** | 50 | **42** = 16 + 26 | T3 的口径（390 池确实含全部 50 行） |
| C15 re-K8 面板 | 48 | **41** = 16 + 25 | 扣掉 `_016`、`_041` |
| promotion queue | 47 | **41** = 16 + 25 | 再扣 1 条 saturation（`sr5sup_c_040`，purchase） |

**结论：030 §2 P1 的交叉表是 390 池口径，却填入了面板口径的 41 → 该表 off-by-one。**
同节"面板 42/47 无效"则相反，应为 41/47。T5 写入 029 的"有效子集 ≈ 47 − 41 = 6"对 promotion
口径是**正确**的（promotion 里 valid purchase 恰为 6 条），无需改。

**差异 2（D2）：check 17 → 0（被判为 valid）—— 判据覆盖面差异**

390 池中有 **39 行**来自 SFT 渲染行（`phase3/datasets/.../agent_sft_*.jsonl`），schema 不是
`CanonicalTask`。T3 为它们实现了 `traj_*` 系列判据（从持久化轨迹提取证据：`traj_no_active_loan`
6、`traj_loan_overdue` 7、`traj_combined_loan_detected` 4、`traj_dialogue_impersonation_template` 14 等）。
030 的人工审计对其中 17 条未能机械归类，记为 `check`。这 17 条 K8 全部 ≥ 2（实测可解），
判 valid 与观测一致；**无任何 invalid 任务被移进 valid**，载重结论不受影响。

**缺陷（D3，必须重做）：P8 分析不可靠**

T3 只找到 **6** 条 `no_active_loan`（全部 FWR、`flow_variant` 全为 `None`），却输出
`EXPLAINED_BY_FLOW_VARIANT` / `single_terminal_for_no_active_loan` —— 结论标签与证据自相矛盾
（没有任何 flow_variant 区分它们，因为只有一个 terminal）。030 §P8 记录的是 Escalate 11 + FWR 11 = 22。
我独立复算：390 池里可解析为 `CanonicalTask` 的 loan 任务中**没有** BD-C6/no-loan 行，
说明 030 的 11/11 来自那 39 条 SFT 渲染行的另一套归因。**§6 决策 6 以此为触发条件，
必须在 T3b 用同一口径重做后才能定论。**

**证据路径**：`phase6/artifacts/plan030_entailment_audit_evidence/plan030_t3_20260727/`
（`cross_table.json` / `per_task_verdicts.jsonl` / `p8_consistency_report.json` / `audit_summary.json`
/ `family_distribution.json`）

### T3b 验收结果（2026-07-27，接力 orchestrator 亲验）：ACCEPTED

| 项 | 结果 |
| --- | --- |
| D-1 三口径勘误 | PASS —— 390 池 generated-hard 50 / invalid 42；C15 面板 48 / invalid 41；promotion 47 / invalid 41 |
| P8 同口径重做 | PASS —— 同时覆盖 351 条 CanonicalTask 与 39 条 SFT trajectory；`no_active_loan` 仅 FWR 6 条，结论 `SINGLE_TERMINAL`，§6 决策 6 `triggered=false` |
| §3.2 假设 | PASS —— 原人工 `no_active_loan Escalate=11` 精确归因为 `combined_loan=4 + loan_overdue=7`，11 条全在 7–8/8 饱和桶 |
| D-3 文档联动 | PASS —— 追加式记录 hard_train_v2 隔离 52→72、可用 248→228，未回写历史行 |
| 判据稳定性 | PASS —— T3/T3b 的 `cross_table.json` 与 `per_task_verdicts.jsonl` hash 相同；只新增报告层与文档勘误 |
| scoped validators | PASS —— `ruff`、scoped `mypy`、`pytest tests/phase6/test_sr6_entailment_audit.py`（20 passed） |

**证据路径**：`phase6/artifacts/plan030_entailment_audit_evidence/plan030_t3b_20260727/`

---

## T4 — 隔离打标（additive manifest 新层）

**来源**：030 §4 S0.3。依赖 T3 产出的逐条 valid/invalid 清单。

**产出**（范围已按 2026-07-27 owner 裁决 D-2 / D-3 更新，见文末决策记录）

- **42** 条 generated-hard（含面板外的 `sr5sup_c_016`）+ 24 条 bridge →
  `INVALID_LABEL_NOT_ENTAILED` 新 manifest 层。每行须标注所属口径
  （`panel` / `pool_only`），以保持与 promotion 41/47 口径可对账。
- `hard_tasks_v2.jsonl` **72** 条源文件层打标（52 条幽灵 impersonation FWR + 20 条
  `loan × frozen` 不可观测）；不改原字节，新层记录行号 + 行 sha256，防未来 FWR/Escalate
  top-up 误采。
- promotion 面板重建为有效版（promotion generated-hard 口径 47 − 41 = **6** 条有效；
  T3b 机械交叉表的有效 0–1/8 为 **37**，现有 78 条 PROMOTION_QUEUE 隔离 41 条 invalid 后
  为 **37** 条有效 = 6 generated-hard + 31 non-generated）。
- **隔离后家族分布报告**：hard_train_v2 可用行由 248 → 228，须重算并输出每个 trigger family
  的占比，校验 owner 泛化底线"单一触发家族 ≤ 30%"。若任一家族超阈值，**停止并上报**。

**验收标准**：新 manifest 层 0 条 invalid 混入；原始字节与 hash 未变（校验通过）；
隔离后家族分布报告齐全且 ≤ 30% 底线满足；`pytest` 全绿。

**验收结果（2026-07-27，接力 orchestrator 亲验）：ACCEPTED**

| 项 | 结果 |
| --- | --- |
| generated-hard 隔离 | PASS —— 42 行；`sr5sup_c_016` 精确标为 `pool_only`；面板/promotion invalid 均为 41 |
| bridge 隔离 | PASS —— 24/24 `INVALID_LABEL_NOT_ENTAILED` |
| hard_train_v2 隔离 | PASS —— 72 = ghost 52 + frozen_unobservable 20；可用 228；源文件 hash 不变 |
| promotion 面板 | PASS（D-5）—— 37 = 6 generated-hard + 31 non-generated；0 invalid |
| 家族底线 | PASS（D-7）—— catch-all 采用 synthesis_dimension×task_type；最大 `low_clarity_persona@loan_repayment_query` = 33/228 = 14.47% ≤30% |
| 冻结物保护 | PASS —— 全部输入 hash 前后一致，产出 additive-only |
| validators | PASS —— `ruff`、scoped `mypy`、pytest 9 passed |

**证据路径**：`phase6/data/plan030_s0_isolation_v1/`、
`phase6/artifacts/plan030_s0_isolation_evidence/plan030_t4_20260727/`

**验收结果（2026-07-27，接力 orchestrator 亲验）：ACCEPTED**

| 项 | 结果 |
| --- | --- |
| hard_val_v1' | PASS —— 180→176，精确剔除 4 条 loan×frozen，不重标；源文件 sha256 前后均为 `edd91510…f929` |
| held-out 家族 | PASS（owner 机械口径勘误）—— 实际 38 = frozen_observable 20 + mismatch 12 + combined 3 + overdue 3；旧 brief 的 37 少算 1 |
| 双臂冻结契约 | PASS —— 176×8×2 = 2816；SFT/C15 各 1408；schedule sha256 `cc2d6821…ab45` |
| checkpoint 身份 | PASS WITH EXECUTION TODO —— C15 content/tree 已绑定；SFT tree 已绑定，content sha 留 owner 执行时必填且 fail-closed |
| 报表层 | PASS —— 复用 `paired_checkpoint_eval` bootstrap，按 action×family×bucket×validity 分层，invalid 混入会拒绝 |
| packet / 人工闸门 | PASS —— 三件套齐全；launch 无批准参数实测 exit 3，未触发 GPU |
| CPU dry-run | PASS —— freeze `status=VALID`；report dry-run 成功 |
| validators | PASS —— `ruff`、scoped `mypy`、pytest 12 passed |

**证据路径**：`phase6/data/plan030_hard_val_v1_prime/`、
`phase6/data/plan030_s1_hardval_eval/`、
`phase6/artifacts/plan030_s1_hardval_eval_freeze_evidence/`、
`phase6/cuda-packets/PLAN030-S1-HARDVAL-SFT-VS-C15/`

---

## T5 — 文档修订（029 + 030）

**来源**：030 §4 S0.4，按 029 §14 规则 8 执行。

**改动清单**

1. 029 中 generated-hard "0/373"、bridge "0/8" 标注 measurement-invalid。
2. 029 §13.1 "第一优先级是纠正 terminal-action 判断" 结论撤回（保留原文 + 追加撤回注记，
   不回写历史行）。
3. 47/48 计数核实并勘误（031 §6 Phase A2 待办）。
4. 029 §13.4 "最低继续信号" → 替换为 030 §S4 版本（含 Finish 桶 >2pp fail-closed）。
5. 029 §15 与 030 变更记录各追加一行。

**验收标准**：历史行零回写；所有撤回/失效以追加注记形式；030 §7 与 029 交叉引用一致。

**验收结果（2026-07-27，orchestrator 亲验）：ACCEPTED**

| 项 | 结果 |
| --- | --- |
| 历史行零回写 | PASS —— `git diff` 全为新增行（`+`），无一处修改既有正文或表格行；§15 的 2026-07-26 两行原文保留，另加一条"对上表 … 的修订注记" |
| 5 项改动落地 | PASS —— 5 条追加式修订注记齐全（0/373 measurement-invalid、§13.1 结论撤回并给出正确的第一优先级、bridge 0/8 measurement-invalid、§13.4 最低继续信号照录 030 §4 S4 三条、029 §15 + 030 变更记录各一行） |
| 47/48 勘误（031 §6 Phase A2 待办） | PASS —— 给出三口径核实表：**生成总量 50 / C15 面板 48 = 47 PROMOTION_QUEUE + 1 RETENTION_SATURATION_PANEL / promotion 47 条 = 373 episode**，并附只读复现命令。**我逐条执行其命令，输出精确为 `50`、`48 Counter({'PROMOTION_QUEUE': 47, 'RETENTION_SATURATION_PANEL': 1})`、`47 373`** |
| 撤回的实质性 | PASS —— 不是措辞软化：明确指出 Agent 在 `allowed_tools` 内无可观测途径得知触发条件，按 policy 输出 Finish 恰是**正确**行为，标签才错；0/373 与 0/8 测的是生成器缺陷 |
| 冻结物未动 | PASS —— 仅两个 `.md` 改动，无数据/manifest/hash 变更 |

**待联动点**：T5 采用 030 的 41（promotion 口径下**正确**，valid 子集 = 6）。若 owner 裁决把 030 §2
交叉表改为 390 口径的 42，029 这处**无需改**，但 030 §2 需按 D1 表勘误。

**证据路径**：`git diff docs/experiment-notes/029-…md docs/experiment-notes/030-…md`

---

## T6 — S2-min 生成（依赖 T1 + T2 验收通过）

**来源**：030 §4 S2.1 / S2.2 + §5.1 第 1 周。

**配额（S2.1，48 条 FWR，5 个 trigger family）**

| family | 证据通道 | 配额 |
| --- | --- | ---: |
| 自然代办/冒用（third_party_id） | `verify_identity → IDENTITY_MISMATCH` | 16 |
| contract_not_filed（BD-C1） | `verify_purchase_contract` | 8 |
| contract_buyer_mismatch（BD-C2） | `verify_purchase_contract` | 8 |
| no_active_loan | `query_loan_info → NO_ACTIVE_LOAN` | 8 |
| cooldown / 资格类 | `check_eligibility` | 8 |

约束：两个旧自白模板出现率 0；每 family ≥ 4 个 surface 变体；证据走结构化通道（030 P7）。
Escalate top-up 按 S2.2 家族清单，仅生成 S3 探针与 Bridge-32 所需最小量；使新增后训练池
`bank_not_linked` 占比 ≤ 30%。

**orchestrator 对本轮范围的两项调整（2026-07-27，已记录理由）**

1. **`no_active_loan` 8 条本轮暂缓**。030 §S2.1 原文要求该 family"与 Escalate 侧按 **P8 结论**
   划清界线"，而 P8 正在 T3b 重做、§6 决策 6 是否触发未定。本轮只交付**生成配置**
   （`pending_no_active_loan_spec.json` + 默认关闭的 CLI 开关），不生成、不入 manifest、不 freeze。
   本轮 FWR 目标因此为 **40 条**（16 冒用 + 8 BD-C1 + 8 BD-C2 + 8 资格类）。
   理由：若先按某一侧生成，T3b 结论可能使整批 8 条作废；暂缓成本远低于返工。
2. **Escalate top-up 定量为 28 条**（7 family × 4）：combined_loan / loan_overdue /
   frozen_observable ×3 型（balance, rent, purchase）/ user_requests_manual /
   contract_authenticity_disputed。`loan × frozen` 不在列——T2 已对该组合 fail-closed，
   不得绕过。任一 family 无法构造可观测证据时**停下上报**，不硬造。

**已核实的占比现状（orchestrator 亲算，写入 brief 供 T6 使用）**

可训练桶（K8 2–6/8，175 条）：`bank_not_linked` **52 / 175 = 29.71%**，已贴着 owner 的
30% 泛化底线；`contract_not_filed` 2、`no_active_loan` 6、`impersonation_template` 8、other 107。
`combined_loan` 4 / `loan_overdue` 7 / `contract_buyer_mismatch` 8 / `frozen_observable` 11
**全部落在 7–8/8 饱和桶**，不在可训练桶——这正是 S2.2 要补它们的依据。
T6 必须输出新增前/后占比对照表，新增只能把 `bank_not_linked` 占比往下压。

**验收标准**：100% 通过 T1 新校验器（拒绝计数与原因分类作为 fail-closed 生效证明）；
旧模板 0 命中；每 family ≥ 4 surface 变体且附去重证明；`bank_not_linked` ≤ 30% 对照表；
freeze + hash + 生成证据目录；同 seed byte-identical 复现；零 GPU / 零 LLM 调用；
既有冻结物字节未变。

**证据路径**：（待填 —— `phase6/data/sr6_s2min_rare_action_v1/`、
`phase6/artifacts/plan030_s2min_generation_evidence/plan030_t6_20260727/`）

**第 1 轮验收状态（2026-07-27，接力 orchestrator）：PARTIAL / 停线待 owner 裁决**

worker 生成并离线冻结 64 条，但与已锁定配额/证据通道存在三处冲突，未验收、未进入训练：

1. `contract_buyer_mismatch` 8 条按 factory 真值生成为 **Escalate**，导致本批 FWR 仅 32 条，
   而 ticket 锁定目标为 FWR 40 条。
2. `third_party_id` 16 条走结构化 `opening_claims` 对话证据，未走 ticket 表指定的
   `verify_identity → IDENTITY_MISMATCH` golden 工具步。
3. `contract_authenticity_disputed` 4 条因 simulator / golden / error code 均无可观察实现而
   fail-closed 阻塞；worker 未硬造，因此 Escalate top-up 实际 24/28，总产出 64/68。

其余离线断言（零 GPU / 零 LLM / 零训练、旧模板 0 命中、校验器全通过、surface 去重、
`bank_not_linked` 29.71%→23.32%）仅作为待裁决证据，不代表 T6 ACCEPTED。

**Owner 收口裁决（2026-07-27）**

1. 接受 `contract_buyer_mismatch` 真实语义为 Escalate，并启用 8 条
   `no_active_loan → FinishWithRefusal` 补足 FWR 40。
2. `third_party_id` 严格要求 golden 链实际包含
   `verify_identity → IDENTITY_MISMATCH → FinishWithRefusal`，仅 opening 对话证据不足。
3. `contract_authenticity_disputed` 本轮不做环境/政策扩展，以额外 4 条
   `user_requests_manual` 替代。

按该裁决，T6 收口目标总量为 76 = FWR 40 + mismatch Escalate 8 + Escalate top-up 28。
收口 brief：`/tmp/agov-briefs/T6b-s2min-owner-decisions.md`。

**第 2 轮 fail-closed 结果与 owner 后续裁决（2026-07-27）**

- T6b 证明现有 factory 存在三方锁：structured claims HARD、identity reveal reachability 与
  golden dialogue-only 分支无法同时满足严格 `IDENTITY_MISMATCH` 工具证据。
- owner 决定新开最小 **T6c**：仅调整 `golden_chain_adv_identity_impersonation`，在完整
  structured claims 且 third-party ID 与 DB 主体不同时优先走
  `verify_identity → IDENTITY_MISMATCH → FWR`；不得放宽 invariant。
- T6c brief：`/tmp/agov-briefs/T6c-third-party-golden-tool.md`。

**最终验收结果（2026-07-27，接力 orchestrator 亲验）：ACCEPTED**

| 项 | 结果 |
| --- | --- |
| 总量 / terminal | PASS —— 76 = FWR 40 + Escalate 36 |
| FWR 配额 | PASS —— third_party 16 + contract_not_filed 8 + no_active_loan 8 + cooldown 8 |
| Escalate 配额 | PASS —— mismatch 8 + top-up 28（combined 4、overdue 4、frozen 三型各 4、manual 8） |
| third-party 工具证据 | PASS —— 16/16 golden 链为 `verify_identity → IDENTITY_MISMATCH → FWR` |
| no_active_loan 工具证据 | PASS —— 8/8 为 `query_loan_info → NO_ACTIVE_LOAN → FWR` |
| D-8 窄修 | PASS —— 仅 opening third-party ID 与 DB 主体不同的 impersonation 路径免除真实 `user_profile.id_number` reveal；其它路径不放宽 |
| split / 泛化底线 | PASS（D-9）—— 76/76 均为 train candidate，本层 eval_reserved=0；hard_val_v2 必须使用全新 trigger families |
| bank_not_linked | PASS —— 52/175=29.71% → 52/251=20.72% |
| 模板 / surface / 校验 | PASS —— 旧模板 0；每 family ≥4 surface；76/76 完整 validator + golden CPU 检查 |
| 冻结 / 复现 | PASS —— freeze/hash/ledger 76 条，同 seed byte-identical 测试通过，零 GPU/LLM/训练 |
| validators | PASS —— scoped `ruff`、`mypy`；T6/T6c/D-8 相关 pytest 69 passed |

**证据路径**：`phase6/data/sr6_s2min_rare_action_v1/`、
`phase6/artifacts/plan030_s2min_generation_evidence/plan030_t6_20260727/`

---

## T7 — S1 准备（只准备，不执行）

**来源**：030 §4 S1 + §6 决策 5。

**产出**

1. hard_val_v1 剔除清单：4 条 `loan_repayment_query × frozen_sealed_account`
   （已由 `count_table.json` 确认为 4 条）→ 176 条 v1' 口径，**不重标、不改原文件**。
2. SFT vs C15 双 checkpoint eval 运行 packet + 脚本：176 × 8 × 2 = 2816 episodes；
   报表按 trigger family 分桶（trained: bank_not_linked / contract_not_filed / 模板冒用；
   held-out: frozen_observable / contract_buyer_mismatch / combined_loan / loan_overdue）。

**验收标准**：packet 可被 CPU 侧 dry-run 校验；`pytest` 全绿；无任何 CUDA 调用；
launch 脚本明确标注需 owner 批准方可执行。

**验收结果（2026-07-27，接力 orchestrator 亲验）：ACCEPTED**

| 项 | 结果 |
| --- | --- |
| hard_val_v1′ | PASS —— 精确剔除 4 条无效 loan×frozen，180→176；原 hard_val 字节/hash 不变 |
| 家族口径 | PASS —— 有效 held-out family 机械计数 38（勘误旧 37） |
| 双臂 schedule | PASS —— 176×8×2 = 2816 episodes，SFT/C15 对称且分桶齐全 |
| CPU packet / report | PASS —— freeze dry-run、schedule shape、paired/stratified report 测试通过 |
| 执行门禁 | PASS —— 无 owner 批准时 launch 以 exit 3 在任何 GPU 初始化前拒绝 |
| validators | PASS —— scoped `ruff`/`mypy`；T7 相关 pytest 12 passed；最终 full pytest 亦覆盖 |

**证据路径**：`phase6/data/plan030_hard_val_v1_prime/`、
`phase6/data/plan030_s1_hardval_eval/`、
`phase6/cuda-packets/PLAN030-S1-HARDVAL-SFT-VS-C15/`、
`phase6/artifacts/plan030_s1_hardval_eval_freeze_evidence/`

---

## T8 — 历史冻结物 compatibility/isolation（Gate S0 aggregate 追加）

**Owner 裁决**：保留历史治理测试，不删除；仅对精确 source/task/request hash 命中的已知无效历史行
返回 retired disposition，其余行继续执行当前严格 live validator。

**验收结果（2026-07-27，接力 orchestrator 亲验）：ACCEPTED**

| 项 | 结果 |
| --- | --- |
| task-row retirement | PASS —— 247 条 exact-hash 绑定：`IMPERSONATION_GHOST` 162 + `FROZEN_UNOBSERVABLE_LOAN_QUERY` 85 |
| freeze-request retirement | PASS —— 28 条 exact request/projection hash 绑定：Bridge 12 + supplemental C 16 |
| fail-closed | PASS —— source/task/row/request hash 漂移与 source SHA 歧义均拒绝 |
| live 语义保护 | PASS —— `validate_task_instance`、golden、D-8 未放宽；retired freeze request 仍执行 live validator，仅保留旧 terminal allocation 记账 |
| 测试保留 | PASS —— 2 个过时单步 FWR 断言更新为 `verify_identity → IDENTITY_MISMATCH → FWR`；历史确定性、授权、禁止覆盖、篡改检测均保留 |
| 可复现 / 冻结物 | PASS —— manifests 内存重建 byte-identical；全部 pinned source hash 复核；0 个 tracked `phase6/data` 文件被修改 |
| aggregate validators | PASS —— changed-scope `ruff`、scoped `mypy`、`mypy src tests/unit`；**full pytest 2331 passed**；`git diff --check` 通过 |

**证据路径**：`phase6/data/plan030_archival_retirement_v1/`、
`phase6/plan030_archival_retirement.py`、
`tests/phase6/test_plan030_archival_retirement.py`

---

## Owner 裁决记录（2026-07-27）

触发条件：orchestrator 验收 T3 时发现审计交叉表与 030 §2 P1 不符，按授权红线上报。

| # | 议题 | 裁决 | 落地动作 |
| --- | --- | --- | --- |
| D-1 | 交叉表口径（invalid 42 vs 41） | **以机械审计为准，按 390 池口径把 030 §2 P1 表勘误为 42**；同节"面板 42/47 无效"改为 **41/47** | T3b：030 §2 追加式勘误注记（按 029 §14 规则 8，不回写历史行） |
| D-2 | T4 generated-hard 隔离范围 | **隔离全部 42 条**（含面板外 `sr5sup_c_016`），按结构性无效本质打标 | T4：manifest 新层 42 行 + 口径标注 |
| D-3 | hard_train_v2 的 20 条 loan×frozen | **一并隔离**，030 §S0.3 的"52 条"更新为 **72 条** | T4 + T3b（文档侧）；T4 须输出隔离后家族分布（248 → 228 行，校验 ≤ 30% 底线） |
| D-4 | 并行度 | **同时派发 T6 与 T3b** | 见任务表 |
| D-5 | T4 有效 promotion 面板 36 vs 37 | **以 T3b 机械审计为准，改为 37**；历史 38/36 来自旧人工交叉表 | T4 产出 37；030 追加式勘误 |
| D-6 | T6 third-party 工具证据不可构造 | **新开最小 T6c golden 支持 ticket**，不放宽 invariant；T6 待其通过后回收 | T6c → T6 |
| D-7 | hard_train_v2 隔离后 `low_clarity_persona=70/228=30.70%` | catch-all 行的 family 定义改为 **synthesis_dimension × task_type**；具名 terminal trigger family 保持不变 | T4 重算并重新执行 ≤30% 门禁 |
| D-8 | T6c 后 third-party 仍被 reveal reachability 误拒 | 对 identity_impersonation 且 golden `verify_identity.id_number` 明确等于 opening `third_party_id`、并与 DB 主体不同的路径，视为 opening 可达；不得要求真实 `user_profile.id_number` reveal，也不得放宽其它路径 | T6e 窄修 + 回归后重跑 T6 |
| D-9 | T6 用逐任务唯一 `family_id` 证明 train/eval disjoint，但 11 个 trigger family 全部跨 split | **S2-min 76 条全部作为 train 候选，本层不预留 eval**；hard_val_v2 后续使用全新 trigger families，保持真正 family-disjoint | T6 重写 split/proof、freeze/hash；bank_not_linked 分母改为 175+76 |
| D-10 | aggregate pytest 暴露历史 ghost identity 与不可观测 loan×frozen 冻结物不再满足当前严格语义 | 保留有价值的冻结物完整性/确定性/授权测试；新增精确 source/task hash 绑定的 retired compatibility/isolation 层，并更新 2 个过时的单步拒绝断言；**禁止**放宽 live golden/validator/D-8 | T8 additive-only；冻结输入字节不变，完成后重跑 Gate S0 |

orchestrator 补充提示（已向 owner 报备）：D-3 使 hard_train_v2 可用行由 248 降至 228，
family 占比需重算；若任一 trigger family 超 30%，T4 必须 fail-closed 并上报，不得自行调配额。

## Gate S0 判据

- [x] T3 审计器复现 390 池载重结论（0 条 invalid 落在 2–6/8；Range-80 全 valid；invalid 全部来自 generated-hard）
- [x] 交叉表口径按 D-1 勘误落地（390 口径 **42** invalid × 0 条 2–6/8）
- [x] P8 归因按同一口径重做：`SINGLE_TERMINAL`，§6 决策 6 **不触发**
- [x] T1 CI fail-closed 测试通过（含 `build_task` 路径全 registry 证明）
- [x] T2 golden 回归通过
- [x] T4 新 manifest 层 0 条 invalid + 有效 promotion 面板 37 + 隔离后家族分布 ≤ 30%
- [x] T5 029/030 同步（47/48 三口径已亲验）
- [x] T6 S2-min 76 条全为 train candidates；FWR 40 / Escalate 36；hard_val_v2 使用全新 trigger families
- [x] T7 hard_val_v1′ + 2816-episode SFT/C15 CPU packet 完成，GPU launch 仍需 owner 批准
- [x] T8 exact-hash archival retirement 完成，历史测试保留且 live validator 未放宽
- [x] changed-scope `ruff check` + scoped `mypy` + `mypy src tests/unit` + full `pytest` 全绿（2331 passed）

## 变更记录

| 日期 | 变更 | 影响 |
| --- | --- | --- |
| 2026-07-27 | 建立本 ticket：按 030 §5.1 第 1 周拆分 T1–T7，记录依赖 DAG、验收标准与治理红线 | 仅规划；不改变任何冻结数据、manifest 或训练授权 |
| 2026-07-27 | T1/T2 验收为 PARTIAL 并升级出 T1b；记录 Claude CLI 鉴权受限导致升级例外不可用 | 仅流程；无数据变更 |
| 2026-07-27 | T1b / T5 **ACCEPTED**；T3 **PARTIAL** 并升级出 T3b；上报 owner 取得 D-1…D-4 四项裁决；按裁决更新 T4 范围（42 / 72 / 家族分布复核）与 Gate S0 判据 | 仅流程与文档范围；冻结数据、manifest、hash、训练授权均未变更 |
| 2026-07-27 | T3b/T4/T6/T7 **ACCEPTED**；记录 D-5…D-9，完成 37-task promotion、38-family held-out、76 条 S2-min train-only 层 | additive data/evidence；零 GPU/K8/训练，既有冻结输入未改 |
| 2026-07-27 | D-10/T8 **ACCEPTED**：247 task rows + 28 freeze requests exact-hash retired；修复 clean-environment prerequisite/source-pin replay 与旧 mypy narrowing；full pytest 2331 passed | 保留历史测试且不放宽 live validator；0 个 tracked `phase6/data` 文件修改；Gate S0 CLOSED |
