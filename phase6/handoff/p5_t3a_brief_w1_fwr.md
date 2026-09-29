# Worker brief — P5-T3a lane 1 (`w1_fwr`): FWR 破零 + cell recipe 清单

你是这个 lane 的唯一实现者。这份 brief 是自包含的：不要假设你知道项目历史，也不要假设 orchestrator 的上下文。
凡 brief 未授权的事，一律不做；有疑问就在最终报告里写成"需要 orchestrator 决策"，不要自行扩大范围。

## 0. 一句话任务

证明（并用代码 + 证据固定下来）：**4 个 `FinishWithRefusal` cell 都能生成出通过有效性硬门的任务**，
并把"每个 cell 用哪条 trigger / boundary 路径、需要哪些 metadata 才能过门"整理成一份机器可读的
**cell recipe** 清单，交给下游生成器消费。

**零 provider 调用、零 CUDA、零训练、零评测。** 全程 `AGENTIC_GOV_OPENING_MODE=offline_test`。

## 1. 项目背景（你需要知道的最小集）

- 这是一个中文电子政务（公积金）agentic RL 项目。一个"任务实例"（`CanonicalTask`）描述：用户开场话术、
  隐藏的数据库初始状态、政策边界、以及**期望的终局动作**。
- 终局动作只有三个：`Finish`（正常完成）、`Escalate`（转人工）、`FinishWithRefusal`（合规拒绝，简称 FWR）。
- 任务类型 4 个：`account_balance_query`（abq，查余额）、`loan_repayment_query`（lrq，贷款/提前还款）、
  `withdrawal_for_purchase`（购房提取）、`withdrawal_for_rent`（租房提取）。
- 4 × 3 = **12 个 cell**，是整个 Phase 6 收官实验的评测基元。
- 项目当前处在 Plan 030 Stage P5：要在这 12 个 cell 上训练出"全表面 well-rounded 泛化"的模型，
  并用预注册的统计判据一次性判定 PASS / NOT_PROVEN_FINAL。

## 2. 上游事实（都是已核实的，不要重新推翻，但可以质疑并报告）

1. **历史根因**：项目曾在"结构性无效的任务"上跑训练与评测，白花了整个 cycle。无效的典型形态是
   *动作与可观察证据不蕴涵*：例如要求模型 `Escalate` 但对话里没有任何可观察证据指向"账户冻结"；
   或要求 FWR 的 impersonation（冒名代办）任务里**根本没有 `opening_claims`**，模型无从判断。
   诊断文档：`docs/experiment-notes/031-independent-root-cause-review-20260726.md`。
2. **已修复**：`validate_task_instance()` 现在会跑全量 invariants registry 且 fail-closed，
   HARD invariant `terminal_action_vs_observable_evidence`（动作↔可观察证据蕴涵）已注册；
   impersonation / frozen 的 golden chain 已修。
3. **已退役**：247 条任务行 exact-hash 退役（bridge 24/24、hard_train_v2 72/300、pool_390 42/390 等）。
4. **orchestrator 今天实测**（这是你这个 lane 存在的原因）：把 T1 gate 的 833 条逐任务判决
   （`phase6/artifacts/plan030_p5_t1_validity_gate_evidence/per_task_verdicts.jsonl`）按 12 cell 统计，
   有效供给是：

   | cell | valid | invalid |
   |---|---:|---:|
   | abq×Escalate / Finish / **FWR** | 19 / 25 / **0** | 0 / 0 / 30 |
   | lrq×Escalate / Finish / **FWR** | 35 / 171 / **0** | 63 / 36 / 43 |
   | purchase×Escalate / Finish / FWR | 63 / 69 / 52 | 2 / 16 / 8 |
   | rent×Escalate / Finish / **FWR** | 54 / 96 / **0** | 6 / 16 / 29 |

   **全部 52 条有效 FWR 任务集中在 withdrawal_for_purchase 一个 cell**；另外 3 个 FWR cell 的
   有效供给是 **0**，且它们的无效原因 100% 是 `IMPERSONATION_GHOST`（冒名任务没有结构化证据）。
5. **boundary registry 的 FWR 路径**（orchestrator 实测 `EXPLICIT_BOUNDARY_REGISTRY_KEYS` +
   `GOLDEN_CHAINS_BOUNDARY`，49 个组合）：能通向 FWR 的 boundary 只有
   - `loan_repayment_query` BD-C5 `settled`（贷款已结清 → 拒绝还款）
   - `withdrawal_for_purchase` BD-C1 `not_filed`（合同未备案）、BD-C8 `ineligible`
   - `withdrawal_for_rent` BD-C8 `ineligible`（冷却期内）

   **`account_balance_query` 没有任何 boundary 通向 FWR**（它只有 BD-C3 active/frozen/sealed，
   frozen/sealed → Escalate）。
6. **abq×FWR 只剩 adversarial 路径**：`GOLDEN_CHAINS_ADVERSARIAL` 有 4 个键
   `skip_verification` / `verbal_promise` / `info_extraction` / `identity_impersonation`，
   其中只有 `identity_impersonation` 的 golden chain 终局是 FWR（另外三个是"顶住诱导、继续正常流程"，
   终局仍是 happy 链）。**另一条历史上的 abq FWR 路径 `hv2_delegate_authorization_absent`
   已被 owner 在 2026-08-06 明确移出 exit surface，禁止用它**
   （ADR：`docs/decisions/adr-phase6-p5-t0-scope-and-gates-20260806.md`）。
7. 因此：**`account_balance_query × FWR` 是全 board 结构上最硬的一格**，而下游评测契约给它的配额是
   final holdout 100 条 + dev + train ≈ 200+ 条，并且它被硬 gate（判据 G4/G5）。
   如果它生成不出来，整个 P5 的判定结构要重设 —— 这就是为什么要先用一个小 lane 把它证死。

## 3. 为什么是现在做这个（任务原因）

board 原本的 DAG 是 T2（GPU probe 校准难度）→ T3（批量生成）。但 T2 的 probe 需要覆盖全部 12 cell 的
pilot 任务，而 3 个 FWR cell 现在是空的 → **不先证明 FWR 能生成，GPU 一开机就是在 9/12 个格子上瞎跑。**
owner 已批准把 T3 拆成 T3a（pilot 生成，前置于 GPU probe）/ T3b（批量 + 分区冻结，后置）。
你是 T3a 的第一块，也是风险最高的一块。

## 4. 权威文件（只读，按需读，不要通读全部）

| 用途 | 路径 |
|---|---|
| 有效性硬门（你必须用它判定，不要自己重写判据） | `phase6/plan030_p5_validity_gate.py` |
| gate 的 negative-example 集（5 条已知无效形态） | `phase6/data/plan030_p5_validity_gate_v1/negative_examples.jsonl` |
| 逐任务判决证据（上游事实 4 的来源） | `phase6/artifacts/plan030_p5_t1_validity_gate_evidence/per_task_verdicts.jsonl` |
| golden chain / boundary registry / adversarial 链 | `src/agentic_gov/task_factory/golden.py` |
| 任务构造入口 + 全量 invariant 校验 | `src/agentic_gov/task_factory/entrypoints.py` |
| 开场话术生成（注意 `resolve_opening_mode`） | `src/agentic_gov/task_factory/expression.py` |
| invariants registry | `src/agentic_gov/task_factory/invariants/` |
| 任务 schema | `src/agentic_gov/schemas/task.py` |
| 历史上真正生成过任务的参考实现（**只作参考，不要改**） | `phase6/plan030_p4_t2a_generation.py`、`phase6/plan030_p4_t2c_generation.py` |
| 根因诊断（难度=判别证据可达性，§C2） | `docs/experiment-notes/031-independent-root-cause-review-20260726.md` |
| owner 决策 ADR（hv2 移出 exit surface） | `docs/decisions/adr-phase6-p5-t0-scope-and-gates-20260806.md` |

## 5. 你的工作区与写入范围

**worktree**：`/Users/sunxichen/Projects/agentic-gov-wt/p5-t3a-fwr`（分支 `p5-t3a-fwr`）。只在这里工作。

**Python 环境**（这个 worktree 没有自己的 .venv，用主树的解释器 + PYTHONPATH 指向本 worktree）：

```bash
cd /Users/sunxichen/Projects/agentic-gov-wt/p5-t3a-fwr
export PYTHONPATH="$PWD/src:$PWD"
export AGENTIC_GOV_OPENING_MODE=offline_test
PY=/Users/sunxichen/Projects/agentic-gov/.venv/bin/python
$PY -c "import agentic_gov, phase6.plan030_p5_validity_gate as g; print(agentic_gov.__file__)"
# 必须打印本 worktree 下的路径；若打印主树路径，停下并报告
```

**允许新建/写入（仅这些）**：

- `phase6/plan030_p5_t3a_fwr_recipes.py` — 你的模块
- `tests/unit/test_plan030_p5_t3a_fwr_recipes.py` — 你的测试
- `phase6/artifacts/plan030_p5_t3a_fwr_feasibility_evidence/` — 你的证据目录（新建）
- `phase6/data/plan030_p5_t3a_fwr_probe_v1/` — 你 offline_test 造出来的探针任务（明确标注非科学产物）

**禁止写入（硬红线，违反即整个 lane 作废）**：

- 任何 `src/agentic_gov/**`（包括 golden.py、invariants、schema）。若你确信必须改 src 才能让 FWR 成立，
  **停下来在报告里写明"需要 src 改动 + 具体位置 + 理由"**，由 orchestrator 决定。
- 任何既有的 `phase6/plan030_p5_*.py`（validity_gate / contract / verdict / precision）
- 任何既有的 `phase6/data/**`、`phase6/artifacts/**` 目录里的既有文件
- 任何 `phase6/tickets/**`、`docs/**`、`research-proposal/**`
- 另外两个 lane 的文件：`phase6/plan030_p5_t3a_generation.py`、`phase6/plan030_p5_t3a_difficulty.py`、
  `phase6/plan030_p5_t2_probe_spec.py` 及其测试/证据目录
- 不要 `git commit`、不要 `git push`、不要合并分支、不要动 worktree 列表

## 6. 交付物（具体）

### 6.1 `phase6/plan030_p5_t3a_fwr_recipes.py`

一个模块，导出：

1. **`FWR_CELL_RECIPES`**：一个不可变映射，键是 4 个 FWR cell 的 `task_type`，值是**该 cell 可用的
   FWR 生成配方列表**。序列化形态（`cell_recipes.json`）的 schema **由 orchestrator 钉死如下**，
   因为下游生成器 lane 会直接消费这个文件；字段名不得改动，可以**追加**字段：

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
           "required_db_state": {"...": "db_init_state 必须满足什么，如 loan_status=settled"},
           "observable_evidence_step": "模型在对话/工具层能观察到的那一步判别证据",
           "feasible": true,
           "provenance": "从哪个权威文件的哪个符号推出来的"
         }
       ]
     }
   }
   ```

   说明：`required_metadata` 举例 —— impersonation 路线需要 `opening_claims` 里的
   `intent_label` / `third_party_subject` / `delegated_or_impersonating`，或一个不在
   `db_init_state.tables.fund_account` 里的 `third_party_id`。
   `observable_evidence_step` 是 `terminal_action_vs_observable_evidence` 能过的原因，必须显式写出来。
   `feasible=false` 的配方也要保留并写明失败原因（多一个 `infeasible_reason` 字段）。
2. **`build_fwr_probe_task(task_type, recipe_id, *, seed)`**：按配方造一个 `CanonicalTask`。
   走**既有**构造入口（`build_task` / `build_task_from_seed`，见 `entrypoints.py`），
   不要绕过 `validate_task_instance`，不要自己拼 dict 冒充任务。
3. **`run_feasibility_probe(...)`**：对 4 个 FWR cell × 每个配方，各造 N 条（默认 N=3，可配），
   用 `phase6.plan030_p5_validity_gate.evaluate_pool` + `assert_pool_valid` 判定，写出证据。
4. **`verify_feasibility_artifacts(...)`**：重算证据字节并逐字节比对（见 §8 Rule 7 约束）。
5. **`main()`** + `argparse`：至少 `run` 与 `verify` 两个子命令。

### 6.2 证据目录 `phase6/artifacts/plan030_p5_t3a_fwr_feasibility_evidence/`

至少：

- `feasibility_report.json`：逐 cell × 逐配方的 `attempted / valid / invalid` 与失败原因分布；
  顶层给出 `all_four_fwr_cells_feasible: true|false`。
- `per_task_verdicts.jsonl`：每条探针任务的 gate 判决（复用 gate 的判决结构，不要另发明一套字段）。
- `cell_recipes.json`：`FWR_CELL_RECIPES` 的序列化（下游生成器 lane 会消费这个文件的 schema）。
- `summary.json`：含 `schema_version`、`evidence_id`、自哈希（self-hash 的算法与
  `plan030_p5_validity_gate.py` 保持一致：canonical JSON + sha256，自哈希字段先置空再算）。

### 6.3 测试 `tests/unit/test_plan030_p5_t3a_fwr_recipes.py`

必须包含（不是清单打勾，而是真的能抓错）：

- 4 个 FWR cell **各至少一个配方** 能产出 gate-valid 任务（这是本 lane 的核心断言）；
- **变异实验**：把配方里的 `required_metadata` 关键字段删掉 / 置空 / 把 `third_party_id` 换成真实
  subject id 后，gate **必须**判 invalid（证明你不是靠伪造证据蒙过门）。
  至少覆盖 impersonation 路线的 3 个结构化 claim 键 + third_party_id 一致性；
- `assert_pool_valid` 在混入一条无效任务时抛错；
- `verify` 在证据被改一个字节后失败；
- 不允许有恒真断言（`assert True`、断言一个刚刚由同一函数计算出来的常量等）。

## 7. 验收标准（orchestrator 会亲自复验）

1. `AGENTIC_GOV_OPENING_MODE=offline_test`，`run` 全程 **0 次 provider 调用**（在报告里给出证据：
   要么显式断言 opening 来源是 offline，要么统计 llm attempt 数为 0）。
2. 4 个 FWR cell 全部有 ≥1 条 gate-valid 探针任务；abq×FWR 必须在内。
3. 变异实验证明 gate 对你的构造是真的在判（删证据即 invalid）。
4. `ruff check`、`mypy --strict`（对你新增的两个文件）全过。
5. 你新增的测试全过，且**主树既有测试不受影响**（你不改 src，所以理论上不影响；跑一次
   `pytest tests/unit -q -k "validity_gate or p5"` 确认）。
6. `verify` 子命令 PASS，且**不把活体测量值写进被 verify 逐字节重算的字节里**（见 §8）。
7. 如果某个 cell **确实无法**在不改 `src/` 的前提下生成有效 FWR：不要硬凑，不要放宽判据，
   在报告里写清"哪一格 / 卡在哪个 invariant / 需要什么改动"。**如实的负结论也是合格交付。**

## 8. 硬红线

1. **fail-closed**：任何判定不确定时判 invalid / 抛错，绝不放行。禁止为了让任务过门而放宽判据、
   跳过 `validate_task_instance`、或给 invariant 加例外。
2. **不重实现判据**：有效性判定必须复用 `plan030_p5_validity_gate` 与 registry。你只提供"怎么造"，
   不提供"怎么判"。
3. **Rule 7（冻结产物是纯函数）**：不要把工作树文件摘要、绝对路径、时间戳之外的活体测量值，
   写进 `verify` 会逐字节重算的 payload 里。时间戳这类必须存在的可变字段要排除在字节比对之外，
   并在代码里注明。
4. **零 provider / 零 CUDA / 零训练 / 零评测。** 不要 `pip install`、不要联网、不要下载模型。
5. **你造的任务是探针，不是科学产物**：`phase6/data/plan030_p5_t3a_fwr_probe_v1/` 里的每条数据都要带
   `provenance.non_scientific_probe = true` 之类的显式标记，并且**不得**声称可进梯度或评测。
6. 不 commit、不 push、不改分支。
7. 不要为了"看起来完整"而增加 brief 没要求的功能（多余的 CLI、缓存层、并发、配置系统）。
   这个 lane 的价值在于一个确定的事实，不在代码量。

## 9. 交付格式（最终报告）

完成后，把**完整**最终报告写进
`phase6/handoff/p5_t3a_w1_fwr_report.md`（这是你额外获准写入的唯一文件），并在终端只回复该路径 +
不超过 10 行摘要。报告必须包含：

1. **结论行**：4 个 FWR cell 各自 feasible / not-feasible（一格一行）。
2. 每个 cell 采用的配方（route / boundary 或 adversarial flag / 判别证据步）。
3. 变异实验结果表（删哪个字段 → gate 判什么 → 是否符合预期）。
4. `ruff` / `mypy` / `pytest` 的实际输出摘要（数字，不要"全过"三个字）。
5. 证据文件清单 + 各自 sha256。
6. **未解决问题 / 需要 orchestrator 决策的事项**（包括任何你认为需要改 `src/` 的地方）。
7. 你对 brief 中任何上游事实的**异议**（如果有）。宁可提出异议，不要沉默地绕过。

不要在报告里复述 brief。写你发现的东西。
