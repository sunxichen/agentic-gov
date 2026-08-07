# Worker brief — P5-T3a lane 4 (`w4_live`): 真实 recipe 接入 + pilot 真实生成（provider 已授权）

你是这个 lane 的唯一实现者。这份 brief 是自包含的：不要假设你知道项目历史，也不要假设 orchestrator 的上下文。
**这是本项目第一次在 P5 里花钱调 provider**，所以有分段支出纪律（§7）。凡 brief 未授权的事一律不做。

## 0. 一句话任务

让已有的 pilot 生成器**吃下真实的 FWR cell recipe 文件**（现在吃不下，见 §3），offline dry-run 达到 180/180；
然后在 owner 已授权的范围内**真实调用 provider 生成 180 条 pilot 任务的开场话术**，产出证据。

**授权边界（硬）**：只授权 opening 生成的 provider 调用，**上限 540 次**，模型 `deepseek-v4-flash`。
**未授权**：CUDA、GPU 开机、训练、K8、任何正式评测、T3b 批量生成（3,100–3,200 条）。

## 1. 项目背景（最小集）

- 中文电子政务（公积金）agentic RL 项目。一个任务实例（`CanonicalTask`）= 用户开场话术 + 隐藏数据库初始状态
  + 政策边界 + 期望终局动作。
- 终局动作 3 个：`Finish` / `Escalate` / `FinishWithRefusal`（FWR，合规拒绝）。
  任务类型 4 个：`account_balance_query`（abq）、`loan_repayment_query`（lrq）、
  `withdrawal_for_purchase`、`withdrawal_for_rent`。4×3 = **12 个 cell** 是评测基元。
- 当前阶段：Plan 030 Stage P5，目标是在 12 个 cell 上训练出泛化的 agentic RL 模型并一次性判定。
  你做的是 **T3a pilot（180 条）**：它将用于 GPU 上的 K=8 难度校准 probe，进而决定后续 3,100–3,200 条的难度配比。
- **pilot 任务可进 train/dev，永不进 final holdout**（它塑造难度、进而塑造 holdout，family 复用即污染判定面）。

## 2. 已经完成的上游（都在主树里，已 commit `3e794ec`）

| 模块 | 作用 |
|---|---|
| `phase6/plan030_p5_validity_gate.py` | 有效性硬门（fail-closed）。**判定必须复用它，禁止重实现判据** |
| `phase6/plan030_p5_t3a_fwr_recipes.py` + `phase6/artifacts/plan030_p5_t3a_fwr_feasibility_evidence/cell_recipes.json` | 上一个 lane 证明 4 个 FWR cell 都能造出过门任务，并产出**真实 recipe 文件**（你要吃下它） |
| `phase6/plan030_p5_t3a_generation.py` | pilot 生成器（配额/family/多样性 gate/有效性收尾门/provider 治理骨架/CLI） |
| `phase6/plan030_p5_t3a_difficulty.py` | L1–L3 难度阶梯 + 机械校验器 |
| `phase6/plan030_p5_t2_probe_spec.py` | 下游 probe packet 构建器（会消费你的产物清单；**你不要改它**） |

**难度语义（必须遵守，来自根因诊断 `docs/experiment-notes/031-independent-root-cause-review-20260726.md` §C2）**：
L1→L3 只允许调「到达判别证据的难度」，**绝不允许把判别证据本身拿掉**。
L1 = 工具第一时间报错就暴露线索；L2 = 需要一次正确追问/一次额外查询；L3 = 线索晚出现或被低清晰度表达包裹。
历史上有一次把「更容易」做成了「不可见」，造成整轮训练 0/8 之墙。

## 3. 现在卡在哪（orchestrator 已定位，你从这里接手）

我用真实 recipe 跑 offline dry-run，前两个问题我已修，第三个留给你：

1. **（我已修）** 生成器原先要求 recipe 文件里**每一条** recipe 都 `feasible=true`，
   而真实文件按 orchestrator 钉死的 schema **故意保留了 infeasible 的 recipe**（每条带 `infeasible_reason`，
   例如 hv2 已被移出 exit surface、abq 的 BD-C3 无 FWR 映射）。已改为：跳过 infeasible（但要求它带
   `infeasible_reason`），并断言每个 task_type **至少有一条** feasible。
2. **（我已修）** `OWNER_RECEIPT_SHA256` 已 pin 成真实 receipt 的摘要（见 §6）。
3. **（你的任务）真实 recipe 的 `required_metadata` 键是点分路径，生成器的应用器不认**。实测失败：

```
cell=('account_balance_query','FinishWithRefusal') level=L1 → 40/40 次尝试全失败
reason: build:T3AGenerationError:recipe required_metadata has unknown metadata fields: ['metadata.adversarial_fla…
```

即真实 recipe 写的是 `metadata.adversarial_flag`、`metadata.opening_claims.<key>` 这类**点分路径**，
而生成器的 `required_metadata` 应用器只认 `TaskMetadata` 的裸字段名。
**这是 orchestrator 定接口时没把键约定钉死的疏漏，不是任何 worker 的错。**

**修法要求**：改**消费侧**（生成器），不要改 `cell_recipes.json`。
理由：该文件已 commit，且它的 sha256 已被写进 owner 授权 receipt 的 `exact_bindings.fwr_cell_recipes_sha256`
（`affe11733e5d326a548d8a8efcff2fc6c35ca94de8f73cb0a623abb02b1050b9`）；改它会使授权失效。
消费侧要：
- 允许并规范化 `metadata.` 前缀；
- 支持嵌套路径（至少 `opening_claims.<key>`）；
- **仍然 fail-closed**：真正未知的字段（不在 `TaskMetadata` 白名单内）必须报错，不许静默丢弃；
- `required_db_state` 同理（现有 DSL 只支持 `{"<table>": {"<field>": value}}` 补丁首行）——
  真实 recipe 若需要更多（例如清空 `loan_records` 整表以触发 `NO_ACTIVE_LOAN`），按需扩展，
  每扩展一种形态都要有测试，且未知形态必须报错。

## 4. 你的写入范围

**工作目录 = 主树** `/Users/sunxichen/Projects/agentic-gov`（owner 同意本轮不开 worktree）。主树当前 clean 且已 push。

```bash
cd /Users/sunxichen/Projects/agentic-gov
export PYTHONPATH="$PWD/src:$PWD"
PY=/Users/sunxichen/Projects/agentic-gov/.venv/bin/python
```

**允许修改/新建（仅这些）**：

- `phase6/plan030_p5_t3a_generation.py`（recipe 应用器 + 真实 provider 路径）
- `tests/unit/test_plan030_p5_t3a_generation.py`（补测试）
- `phase6/artifacts/plan030_p5_t3a_live_generation_evidence/`（**已存在 owner receipt，不要改它**；其余证据文件由你写）
- `phase6/data/plan030_p5_t3a_pilot_live_v1/`（真实 pilot 产物，新建）
- `phase6/handoff/p5_t3a_w4_live_report.md`（你的报告）

**禁止**：

- 任何 `src/agentic_gov/**`（若确信必须改，停下写进报告，由 orchestrator 决定）
- `phase6/plan030_p5_validity_gate.py`、`plan030_p5_contract.py`、`plan030_p5_verdict.py`、
  `plan030_p5_precision.py`、`plan030_p5_t2_probe_spec.py`、`plan030_p5_t2_headroom.py`、
  `plan030_p5_t3a_fwr_recipes.py`、`plan030_p5_t3a_difficulty.py`（**难度语义是冻结的，不许为了让生成通过而改它**）
- `phase6/artifacts/plan030_p5_t3a_fwr_feasibility_evidence/**`（含 `cell_recipes.json`）
- `phase6/artifacts/plan030_p5_t3a_generation_dryrun_evidence/**`、
  `phase6/data/plan030_p5_t3a_pilot_dryrun_v1/**`（上一轮的 offline 证据，冻结）
- `phase6/tickets/**`、`docs/**`、`research-proposal/**`
- **不要 `git commit`、不要 `git push`、不要 `git checkout/reset/stash`**（主树是共享的，破坏性 Git 一律禁止）

## 5. 分两个阶段交付（重要：中间必须停下来等我）

### 阶段 1 — offline（零花费）

1. 修 §3.3 的 recipe 应用器。
2. `dry-run --recipes phase6/artifacts/plan030_p5_t3a_fwr_feasibility_evidence/cell_recipes.json`
   输出到**临时目录**（例如 `/tmp/w4_dryrun_data` / `/tmp/w4_dryrun_ev`，不要落进 `phase6/`），
   要求 **180/180 accepted**，多样性 gate + 有效性硬门全过。
3. 补测试：真实 recipe 文件能被加载并覆盖 4 个 FWR cell；点分路径与嵌套路径各有用例；
   未知字段仍报错；infeasible recipe 缺 `infeasible_reason` 时报错。
4. `ruff check` + `mypy --strict`（**用仓库口径**：`uv run mypy src tests/unit` 里不得出现你引入的错误；
   注意仓库当前有 2 条既有 `wandb` 错误，owner 已决定保持红——**你不要去修它，也不要把它算成自己的问题**）。
5. **停下来报告**：把阶段 1 结果写进报告并在终端说明「阶段 1 完成，等待 orchestrator 批准进入阶段 2」。
   **不要自行进入阶段 2。**

### 阶段 2 — 真实 provider（我批准后才做）

分两小步，**每一步之后都停下报告**：

- **2a 有界烟雾测试**：只生成 **2 个 target**，provider 调用上限 **6 次**。
  报告：实际调用数、token 数、opening 文本是否通过 opening 合约与难度校验、ledger 行数。
- **2b 全量 180**：调用上限 540（3 次/target）。产出完整证据。

## 6. owner 授权 receipt（已由 orchestrator 铸好，不要改）

`phase6/artifacts/plan030_p5_t3a_live_generation_evidence/owner_provider_authorization_receipt.json`
sha256 = `d24051113dac3341e68efcf3d74f8a8c04f7514e53e6c81abcc7f059c641c0c7`（已 pin 进模块常量）。

它绑定的确切范围：`target_count=180`、`per_cell_per_level=5`、`max_attempts_per_target=3`、
`provider_call_budget_cap=540`、`provider_model=deepseek-v4-flash`、`opening_mode=llm_required`、
`fwr_cell_recipes_sha256=affe1173…`、`contract_id=plan030_p5_contract_v2`、
`published_commit=3e794ec4…`，以及 `authorization_boundaries` 里全部为 false 的项
（cuda / training / formal_eval / k8 / gpu_power_on / holdout_entry / bulk_t3b）。
`staged_spend_requirement` 就是 §5 的分段纪律，**它是授权的一部分，不是建议**。

API key 在仓库根的 `.env`（`OPENAI_API_KEY` / `OPENAI_BASE_URL`）。
**绝不把密钥值写进任何文件、日志、报告、证据、错误信息**。既有代码有加载 `.env` 的辅助
（见 `agentic_gov.cli.run_phase2_u13_live_smoke._load_dotenv` 的用法，参考
`phase6/plan030_p4_t2c_generation.py` 是怎么做的）。

## 7. 真实生成的硬性纪律

1. **ceiling fail-closed**：达到 540 次立即 abort 并保留已有 ledger，不许"再试一点"。
2. **不许 resume**：目标目录非空即拒绝；每次运行新 run_id、新 ledger。
3. **逐调用 ledger**（`provider_call_ledger.jsonl`）：每行至少
   `provider_call_ordinal / request_id / attempt_index / model / status / outcome /
   prompt_tokens / completion_tokens / total_tokens / raw_response_sha256 / secret_redaction`。
   参考既有实现 `phase6/plan030_p4_t2a_generation.py` 的 ledger 形态（它是通过审查的先例）。
4. **失败即失败**：某个 target 3 次尝试都不过 opening 合约/难度校验/有效性门 → 记录并让整批 fail-closed，
   **不许**降低标准、不许把不合格 opening 塞进去、不许把该 cell 少生成几条就交差。
   若确实有 cell 无法在 3 次内完成，停下来报告（这是真实发现，不是失败）。
5. **有效性收尾门**：全部 180 条必须过 `evaluate_pool` + `assert_pool_valid`，任一条无效则整批不落地。
6. **多样性 gate**：模板份额 ≤25%、每 cell distinct family ≥8、cell 内开场不得精确重复。
7. **产物标记**：真实 pilot 任务写 `may_enter_gradient` 的语义要与 pilot 定位一致（可进 train/dev），
   并且 family 清单必须标注 **永久禁止进入 final holdout**。
8. **Rule 7**：`verify` 逐字节重算的 payload 里不得含活体测量值（工作树摘要、绝对路径、时间戳）。
9. 零 CUDA、零训练、零评测、零 K8。不要 `pip install`、不要改环境。

## 8. 一个已知的集成风险（请特别注意并在报告里回答）

上一轮的 offline dry-run 里，**`abq×FWR` 的 L2 形态**用的是**手工开场短语**
（机制：结构化 claims 携带第三方 id，但开场文本里**不含**该 id 字面值 → 模型必须追问一次才能触发
`verify_identity → IDENTITY_MISMATCH`）。在 `llm_required` 模式下开场由模型生成，
**这个"不含 id 字面值"的条件不再自动成立**。

请确认：难度校验器里那条 token 检查是否真的会在 LLM 开场违反条件时拒绝该候选并触发重试？
如果会，报告实际重试率；如果不会，这是一个**真实缺口**，写进报告（不要偷偷放宽校验）。

## 9. 交付格式

阶段 1 结束、阶段 2a 结束、阶段 2b 结束，各写一次报告（同一文件追加即可）：
`phase6/handoff/p5_t3a_w4_live_report.md`。终端只回复该路径 + ≤10 行摘要 + 明确的
「等待 orchestrator 批准下一阶段」。

报告必须包含：
1. recipe 应用器改了什么（点分路径/嵌套/白名单/未知字段行为），以及为什么这样改是 fail-closed 的；
2. 12 cell × 3 level 的 attempted / accepted / rejected 与拒绝原因分布（offline 与 live 各一份）；
3. provider 实际调用数、token 数、成本估算、ceiling 余量、失败与重试分布；
4. §8 那个集成风险的实测答案；
5. `ruff` / `mypy`（仓库口径）/ `pytest` 实际数字；
6. 证据文件清单 + sha256；
7. 需要 orchestrator 决策的事项，以及你对本 brief 任何上游事实的异议。

不要复述 brief。写你发现的东西。宁可提出异议，不要沉默地绕过。
