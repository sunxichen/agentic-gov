# Worker brief — P5-T3a lane 2 (`w2_gen`): pilot 生成器 + 难度阶梯 + 多样性 gate

你是这个 lane 的唯一实现者。这份 brief 是自包含的：不要假设你知道项目历史，也不要假设 orchestrator 的上下文。
凡 brief 未授权的事，一律不做；有疑问就在最终报告里写成"需要 orchestrator 决策"，不要自行扩大范围。

## 0. 一句话任务

实现 **pilot 任务生成器**：能在 12 个 (task_type × terminal) cell 上各造 15 条任务（共 **180 条**），
每条带**显式难度等级 L1/L2/L3**，过**有效性硬门**与**多样性 gate**，并把 family 清单落成证据。

这一轮**只交付生成器 + offline dry-run**。真实（带 provider 调用的）生成是 owner 单独审批的下一步，
**你不执行**，但你的代码要为它准备好 zero-call preflight、调用上限与 ledger。

**零 provider 调用、零 CUDA、零训练、零评测。** 全程 `AGENTIC_GOV_OPENING_MODE=offline_test`。

## 1. 项目背景（你需要知道的最小集）

- 中文电子政务（公积金）agentic RL 项目。一个"任务实例"（`CanonicalTask`）= 用户开场话术 + 隐藏数据库初始状态
  + 政策边界 + **期望终局动作**。
- 终局动作 3 个：`Finish`、`Escalate`、`FinishWithRefusal`（FWR，合规拒绝）。
- 任务类型 4 个：`account_balance_query`（abq）、`loan_repayment_query`（lrq）、
  `withdrawal_for_purchase`、`withdrawal_for_rent`。
- 4 × 3 = **12 个 cell**，是 Phase 6 收官实验的评测基元与判定粒度。
- 当前阶段 Plan 030 Stage P5：目标是在 12 个 cell 上训练出泛化的 agentic RL 模型，
  用预注册统计判据一次性判 PASS / NOT_PROVEN_FINAL。最终数据规模 ~3,100–3,200 条任务
  （train 1,800–1,900 / dev ~300 / final holdout 1,000）。**你现在做的是它的 pilot（180 条）与生成器骨架。**

## 2. 上游事实（已核实，不要重新推翻，但可以质疑并报告）

1. **历史根因（最重要的一条）**：项目曾在**结构性无效的任务**上训练与评测，白花整个 cycle。
   无效的典型形态是"动作与可观察证据不蕴涵"：要求 `Escalate` 但对话里没有任何可观察证据；
   要求 FWR 的冒名任务里根本没有 `opening_claims`。因此现在有一条 fail-closed 硬门，
   任何进池的任务必须过全量 invariants registry。诊断：
   `docs/experiment-notes/031-independent-root-cause-review-20260726.md`。
2. **难度的定义被改写过（必须遵守）**：同一诊断 §C2 规定 L1→L3 **只允许调"到达判别证据的难度"，
   不允许把判别证据本身拿掉**：
   - **L1**：工具第一时间报错就暴露线索（如 `check_eligibility → ELIGIBILITY_FAILED(frozen)`）；
   - **L2**：需要一次正确追问 / 一次额外查询才能触发线索；
   - **L3**：线索晚出现，或被低清晰度表达包裹。

   历史上那次失败的"L1"恰恰把线索删了 —— 把"更容易"做成了"不可见"，直接造成 0/8 之墙。
   **这是本 lane 最容易重犯的错误**，你的难度校验器就是为了机械地堵死它。
3. **多样性是科学门，不只是好看**：历史教训是"14/16 条 held-out FWR 同源"，
   于是评测测到的是记忆而不是泛化。所以生成必须带：每模板份额 ≤25%、每 cell 最小 distinct family 数、
   held-out 需要**表述漂移**（unseen phrasing），而不只是 family-disjoint。
4. **另一个 lane 正在解决 FWR 的空格问题**：实测 12 个 cell 的有效供给里，
   3 个 FWR cell（abq / lrq / rent × FWR）当前有效任务数是 **0**（历史冒名任务全部结构性无效已退役），
   全部 52 条有效 FWR 集中在 `withdrawal_for_purchase`。
   lane 1（`w1_fwr`）负责证明 4 个 FWR cell 都能造出来，并产出一份 **cell recipe 清单**给你消费（见 §6.1）。
   **你不要自己去解 FWR 路径问题**；你要做的是把 recipe 当输入接进来。
5. **开场话术需要 provider**：`resolve_opening_mode()` 默认 `llm_required`；只有
   `AGENTIC_GOV_OPENING_MODE=offline_test` 才不打 provider。真实生成必须 owner 授权 + receipt，
   历史参考：P4-T2A 48 rows / 48 provider calls / ~832 tokens per call，`deepseek-v4-flash`。
6. **pilot 的数据流向已被预注册**：pilot 任务**可以**进 train/dev，**永远不得进 final holdout**
   （因为 pilot 会用来定难度、进而塑造 holdout，family 复用会污染判定面）。所以你必须把
   **pilot family 清单**作为一等证据输出。

## 3. 为什么是现在做这个（任务原因）

原计划是先用 GPU probe 校准难度、再生成。但 probe 需要覆盖 12 个 cell 的 pilot 任务，
而现在有 3 个 cell 是空的 → 不先做生成器，GPU 一开机就是在 9/12 个格子上瞎跑。
owner 已批准把生成拆成 T3a（pilot 生成，前置于 GPU probe）/ T3b（批量 + 分区冻结，后置）。
你交付的生成器就是 T3a 的主体，并且会在 T3b 被直接复用来造 3,100–3,200 条 —— **所以接口要经得起放大**，
但**不要现在就实现批量、并发、断点续跑之外 brief 没要求的东西**。

## 4. 权威文件（只读，按需读，不要通读）

| 用途 | 路径 |
|---|---|
| 有效性硬门（你必须用它判定，不要重写判据） | `phase6/plan030_p5_validity_gate.py` |
| gate 的 negative-example 集 | `phase6/data/plan030_p5_validity_gate_v1/negative_examples.jsonl` |
| 任务构造入口 + 全量 invariant 校验 | `src/agentic_gov/task_factory/entrypoints.py` |
| golden chain / boundary registry（49 组合）/ adversarial 链 | `src/agentic_gov/task_factory/golden.py` |
| 开场话术生成 + opening mode + 成本计量 | `src/agentic_gov/task_factory/expression.py` |
| 批量开场生成（参考它的 spec/dry-run 形态） | `src/agentic_gov/task_factory/opening_batch.py` |
| 任务 schema（含 `may_enter_gradient` 等字段语义） | `src/agentic_gov/schemas/task.py` |
| **参考实现**：历史上真正跑过 provider 的生成器（receipt / ceiling / ledger / disjointness 的既有做法） | `phase6/plan030_p4_t2a_generation.py`、`phase6/plan030_p4_t2c_generation.py` |
| 难度定义 §C2、多样性教训 | `docs/experiment-notes/031-independent-root-cause-review-20260726.md` |
| 判定契约（配额、地板、cell 定义的唯一事实来源） | `phase6/plan030_p5_contract.py` |
| task board（背景，不要写） | `phase6/tickets/tickets-phase6-plan030-stage-p5-20260805.md` |

## 5. 你的工作区与写入范围

**worktree**：`/Users/sunxichen/Projects/agentic-gov-wt/p5-t3a-gen`（分支 `p5-t3a-gen`）。只在这里工作。

```bash
cd /Users/sunxichen/Projects/agentic-gov-wt/p5-t3a-gen
export PYTHONPATH="$PWD/src:$PWD"
export AGENTIC_GOV_OPENING_MODE=offline_test
PY=/Users/sunxichen/Projects/agentic-gov/.venv/bin/python
$PY -c "import agentic_gov, phase6.plan030_p5_validity_gate as g; print(agentic_gov.__file__)"
# 必须打印本 worktree 下的路径；若打印主树路径，停下并报告
```

**允许新建/写入（仅这些）**：

- `phase6/plan030_p5_t3a_generation.py` — pilot 生成器
- `phase6/plan030_p5_t3a_difficulty.py` — 难度阶梯定义 + 校验器
- `tests/unit/test_plan030_p5_t3a_generation.py`、`tests/unit/test_plan030_p5_t3a_difficulty.py`
- `phase6/artifacts/plan030_p5_t3a_generation_dryrun_evidence/` — 证据目录（新建）
- `phase6/data/plan030_p5_t3a_pilot_dryrun_v1/` — offline dry-run 产物（明确标注非科学产物）
- `phase6/handoff/p5_t3a_w2_gen_report.md` — 你的最终报告

**禁止写入（硬红线，违反即整个 lane 作废）**：

- 任何 `src/agentic_gov/**`。若你确信必须改 src，**停下来在报告里写明位置与理由**，由 orchestrator 决定。
- 任何既有 `phase6/plan030_p5_*.py`（validity_gate / contract / verdict / precision）
- 任何既有 `phase6/data/**`、`phase6/artifacts/**` 里的既有文件
- 任何 `phase6/tickets/**`、`docs/**`、`research-proposal/**`
- 另外两个 lane 的文件：`phase6/plan030_p5_t3a_fwr_recipes.py`、`phase6/plan030_p5_t2_probe_spec.py`
  及其测试/证据目录
- 不 `git commit`、不 `git push`、不合并分支、不动 worktree

## 6. 交付物（具体）

### 6.1 与 lane 1 的接口（**按文件消费，不要跨 worktree import**）

lane 1 会产出 `cell_recipes.json`，schema 已由 orchestrator 锁定：

```json
{
  "schema_version": 1,
  "evidence_id": "PLAN030-P5-T3A-FWR-RECIPES",
  "recipes": {
    "<task_type>": [
      {
        "recipe_id": "稳定、在同一 task_type 内唯一",
        "terminal": "FinishWithRefusal",
        "route": "boundary | adversarial",
        "boundary_id": "BD-C8 或 null",
        "boundary_side": "ineligible 或 null",
        "adversarial_flag": "identity_impersonation 或 null",
        "required_metadata": {"...": "让 golden chain + HARD invariant 同时成立所必须的 metadata"},
        "required_db_state": {"...": "db_init_state 必须满足什么"},
        "observable_evidence_step": "模型能观察到的那一步判别证据",
        "feasible": true,
        "provenance": "来源符号"
      }
    ]
  }
}
```

你的生成器要有一个 `--recipes PATH` 参数读它（默认路径
`phase6/artifacts/plan030_p5_t3a_fwr_feasibility_evidence/cell_recipes.json`），
**文件不存在时 fail-closed 报错**，不要静默跳过 FWR cell。
测试里用你自己的小 fixture（写在测试文件内或 `tests/unit/` 下的临时目录），不要依赖 lane 1 的产物。

**开发顺序建议**：先把 8 个非 FWR cell（Escalate / Finish × 4 task_type）跑通，
FWR 那 4 个 cell 等 recipe 到位再接。lane 1 的产物由 orchestrator 合并给你。

### 6.2 `phase6/plan030_p5_t3a_difficulty.py`

1. `DifficultyLevel = Literal["L1","L2","L3"]` 与每级的**书面语义**（照 §2.2，写进 docstring）。
2. `assert_difficulty_semantics(task, level)`：机械校验声明的难度与任务结构一致。至少要能抓住：
   - **判别证据缺失**（任何等级都不允许判别证据不存在 —— 这正是历史 L1 的致命错误）；
   - L1 声明但证据其实需要追问才出现；
   - L2/L3 声明但证据在第一步就暴露（等级虚标，会污染 headroom 曲线）。
   实现路径：用 golden chain（`select_golden_chain` / `generate_golden_final_state`）推出判别证据出现在
   第几步、是否需要追问，再与声明的 level 比对。**不要用字符串启发式猜**；如果某个信号无法从
   golden chain 机械得出，就 fail-closed 报错并在报告里说明，不要用近似替代。
3. `difficulty_profile(task) -> dict`：输出可解释的中间量（证据首次可观察的步序、是否需要澄清轮、
   表述清晰度标记），供 headroom 分析与人工复核使用。

### 6.3 `phase6/plan030_p5_t3a_generation.py`

1. **配额**：12 cell × 15 = 180，每 cell 内 L1/L2/L3 各 5 条（**默认值可配，但默认必须是这个**）。
   cell 定义、task_type 与 terminal 的枚举从 `phase6/plan030_p5_contract.py` 读，**不要写死**。
2. **构造路径**：走既有入口（`build_task` / `build_task_from_seed`），
   必经 `validate_task_instance`；FWR cell 按 recipe 填 `required_metadata` / `required_db_state`。
3. **family_id 方案**：每条任务必须带稳定的 `family_id`，同一模板 + 同一实体骨架 = 同一 family。
   输出 `pilot_families.json`（family → task_ids），并标注
   **这些 family 永久禁止进入 final holdout**。
4. **多样性 gate**（fail-closed，生成收尾时执行）：
   - 每个模板在全体 180 条里的份额 ≤25%；
   - 每个 cell 的 distinct family 数 ≥ 一个显式常量（自己定一个合理值并在报告里给出理由，
     例如 ≥8/15；这个数字写成模块常量 + 测试钉死）；
   - 同一 cell 内不得出现完全相同的开场话术（精确重复检测）。
   任一条不满足 → 抛错，不写产物。
5. **有效性收尾门**：`evaluate_pool` + `assert_pool_valid`（来自 `plan030_p5_validity_gate`）。
   **禁止重实现判据。** 任何一条无效 → 整批不落地。
6. **provider 治理骨架（这轮只做骨架 + zero-call 演练，不要真调用）**：
   - `zero_call_preflight()`：在不打任何 provider 的前提下检查所有静态可决的事（配额、recipe 完整性、
     模板池足够支撑 ≤25% 份额、输出目录为空、opening mode、上限配置），产出 `zero_call_preflight.json`；
   - 显式 `max_attempts_per_target`（默认 3）与 `operational_provider_ceiling`（= 目标数 × 3），
     超限即 abort；
   - `provider_call_ledger.jsonl`（本轮 offline dry-run 下应为 0 行，但结构要就位）；
   - **owner receipt 校验位**：留一个 `--owner-receipt PATH` + 期望 sha256 的校验函数，
     未提供 receipt 时**拒绝**进入 `llm_required` 模式。参考 `plan030_p4_t2c_generation.py` 的做法。
7. **CLI**：至少 `dry-run`（offline_test，落 `phase6/data/plan030_p5_t3a_pilot_dryrun_v1/`）、
   `preflight`、`verify`。**不要**实现 `run`（真实 provider 生成）之外能被误触发的路径；
   如果你实现了 `run`，它必须在缺 owner receipt 时立即拒绝。
8. **产物标记**：dry-run 产出的每条任务都要带
   `provenance.non_scientific_dryrun = true`、`may_enter_gradient = false`，
   并在 `summary.json` 顶层写明"本目录不可进任何梯度或评测路径"。

### 6.4 证据目录 `phase6/artifacts/plan030_p5_t3a_generation_dryrun_evidence/`

至少：`dryrun_report.json`（逐 cell × 逐难度的 attempted/valid/invalid + 失败原因分布）、
`diversity_report.json`（模板份额、每 cell distinct family 数、重复检测结果）、
`pilot_families.json`、`zero_call_preflight.json`、`provider_call_ledger.jsonl`、
`summary.json`（含 `schema_version`、`evidence_id`、自哈希；自哈希算法与
`plan030_p5_validity_gate.py` 一致：canonical JSON + sha256，自哈希字段先置空再算）。

### 6.5 测试

必须能抓错，不是打勾：

- 12 个 cell 全部产出、每 cell L1/L2/L3 配比正确；
- **难度校验器的变异实验**：把 L1 任务的判别证据删掉 → 必须报错；把 L3 任务改成第一步就暴露证据
  → 必须报错（等级虚标）。这是本 lane 最重要的两条测试；
- 多样性 gate 的三条规则各有一个"违反即抛错"的用例（构造一个 26% 份额的模板分布等）；
- 混入一条无效任务 → `assert_pool_valid` 抛错、产物不落地；
- 缺 recipe 文件 → fail-closed 报错（不是静默跳过 FWR）；
- 无 owner receipt 时进入 `llm_required` → 拒绝；
- `verify` 在证据被改一个字节后失败；
- 无恒真断言。

## 7. 验收标准（orchestrator 会亲自复验）

1. `dry-run` 全程 **0 次 provider 调用**（给出证据：ledger 0 行 + opening 来源均为 offline）。
2. 180 条全部过有效性硬门与多样性 gate（FWR 4 个 cell 依赖 lane 1 的 recipe；
   若 recipe 尚未到位，用你的 fixture 证明接口正确，并在报告里明确标注哪些 cell 是 fixture 跑的）。
3. 难度校验器的两个变异实验按预期失败（即真的在判）。
4. `ruff check` + `mypy --strict`（对你新增的文件）全过。
5. 你的测试全过；跑 `pytest tests/unit -q -k "p5 or validity_gate or task_factory"` 确认没打破既有测试。
6. `verify` PASS，且不把活体测量值写进 `verify` 逐字节重算的字节里（见 §8.3）。

## 8. 硬红线

1. **fail-closed**：不确定就报错。禁止为了让批次通过而放宽判据、跳过 `validate_task_instance`、
   给 invariant 加例外、或把无效任务标成"待修复"后照样落地。
2. **不重实现判据**：有效性判定必须复用 `plan030_p5_validity_gate` 与 registry；
   配额/cell 枚举必须来自 `plan030_p5_contract`。项目里已经出过"两套数字并存"的漂移事故。
3. **Rule 7（冻结产物是纯函数）**：不要把工作树文件摘要、绝对路径、活体测量值写进
   `verify` 会逐字节重算的 payload；必须可变的字段（时间戳）排除在字节比对外并在代码里注明。
4. **零 provider / 零 CUDA / 零训练 / 零评测。** 不 `pip install`、不联网、不下载模型。
5. **pilot family 永不进 holdout**：这条语义必须写进产物与 README/docstring，不只是口头。
6. 不 commit、不 push。
7. **不要过度设计**：不要加 brief 没要求的并发、缓存、插件化、配置框架、进度条。
   这个 lane 的价值是"180 条真能过门 + 难度不再能虚标"，不是代码量。

## 9. 交付格式（最终报告）

完成后把**完整**报告写进 `phase6/handoff/p5_t3a_w2_gen_report.md`，终端只回复该路径 + ≤10 行摘要。
报告必须包含：

1. 12 个 cell × 3 个难度的产出表（attempted / valid / invalid，失败原因）。
2. 难度校验器实际能机械判定哪些信号、哪些信号做不到（如实写，做不到不是罪）。
3. 两个难度变异实验 + 三条多样性规则的实验结果。
4. 多样性阈值（每 cell 最小 distinct family 数）你定成多少、为什么。
5. `ruff` / `mypy` / `pytest` 实际数字。
6. 证据文件清单 + sha256。
7. 真实生成（provider）阶段还缺什么：预计调用数、上限、receipt 校验点、你希望 owner 授权的确切范围。
8. 未解决问题 / 需要 orchestrator 决策的事项，以及你对 brief 中上游事实的**异议**（如果有）。

不要复述 brief。写你发现的东西。
