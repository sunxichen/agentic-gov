# Phase 5 工程实现计划：Verifier + Reward 管线

> 状态：**实现初版已落地；待 release gate（G1/G2/G3）执行**
> 日期：2026-06-07
> 适用阶段：Phase 5（Verifier + Reward 管线，研究方案 §6 + §9 Phase 5 + §12 进入 RL 门控）
> 上游依赖：Phase 3 Agent SFT exit gate 已通过（checkpoint-720）；Phase 4 Simulator SFT 已冻结并过上线门槛；Phase 2 rc4 release 已发布 frozen_v2 NLI 校准与 Stream③ 校准集。
> 分支：`sunxichen/phase5-verifier-reward`
> 关联 ADR：`adr-phase5-reward-divergence-from-final-proposal.md`（与最终研究方案的偏离记录）、`adr-sandbox-error-hard-vs-efficiency.md`、`adr-l2-nli-premise-per-message.md`、`adr-simulator-information-boundary.md`、`adr-stream1-concept-deficit-no-topup.md`

---

## 0. 一句话定位

Phase 5 把一条 rollout 的 `EpisodeResult` 映射为 `reward_breakdown`（研究方案 §6.2 的 5 子项 + hard-violation 门控 → `R_total`），供 Phase 6 GRPO 在线训练与 Phase 3/7 eval 复用。**本质不是从零造 verifier**，而是把 Phase 2 已建好的离线数据过滤组件（`src/agentic_gov/verifier/` 的 L_0–L_6 漏斗 + `frozen_v2` NLI 校准）**重组为在线、连续的 reward 塑形信号，且判定口径与 Phase 2 数据合成完全同源**。

---

## 前瞻性说明：Phase 6 Reward v3（不改变本文件的历史实现）

本文件记录的 Phase 5 / `phase5_reward_v1` 实现、公式、artifact 与验收结论保持原样且仅对其历史版本权威：其中 state-only 的 `R_complete`、`R_escalate`、§4.7 的 v1 公式和历史 `Success_strict` 均不得被回溯重命名、重算或解释为 terminal-gated 结果。

未来只有在另行明确授权、并将完整 effective reward/verifier config 以 hash 绑定到 evaluation/run manifest 的 `phase6_reward_v3_terminal_gated_outcome` 工作中，才适用 [Phase 6 Reward v3 ADR](adr-phase6-grpo-reward-v3-terminal-gated-outcome.md)：它将 state-side 判定命名为 `R_state`，以实际终局动作精确匹配定义 `R_terminal`，并使用 `R_complete = R_state * R_terminal` 门控 completion；v3 training sum 移除 `R_escalate`，且 strict success 必须 terminal-aware。该 ADR 是纯前瞻设计，不表示 v3 已实现、默认启用或获准用于本文件的 Phase 5 artifact。

## 1. 设计原则

| 原则 | 落地约束 |
|---|---|
| **判定器同源** | R_complete / R_disclosure 直接复用 Phase 2 verifier 的 L_1 / L_2 逻辑与配置，不另写一套，避免数据合成期与 reward 期判定漂移（train/reward skew）。 |
| **reward 只读 Agent + sandbox** | reward 只读 Agent 侧动作与 sandbox 终态。**simulator 侧信号（含 leak monitor）绝不进入 reward**（`adr-simulator-information-boundary` / `phase6/MONITORING.md`）。 |
| **terminal-only + 即时门控** | 所有子项在 episode 结束统一计算；唯一例外是 hard violation 即时终止（R_total=0）。 |
| **框架层、domain 无关** | `reward/` 包不含 task_type 特定逻辑；新 domain 接入零改框架（与 sandbox / reward 计算器复用原则一致，研究方案 §13）。 |
| **eval 与 RL 共用** | 同一 reward 计算器供 Phase 3/7 eval 与 Phase 6 RL 使用，保证度量一致。 |

---

## 2. 当前状态

### 2.1 已存在（可复用）

| 组件 | 位置 | 复用方式 |
|---|---|---|
| `MultiTurnEpisodeRunner` → `EpisodeResult(trajectory, actual_final_state, terminated_by, metrics)` | `src/agentic_gov/runtime/episode_runner.py` | reward 的输入源；已按 ADR 区分 `HARD_SANDBOX_ERRORS`（`episode_runner.py:39`）/ `EFFICIENCY_SANDBOX_ERRORS`（`episode_runner.py:50`） |
| L_1 终态比对（`compare_spec[terminal]` + no-write equality + Step 6.1 剥离 shadow table） | `verifier/funnel.py` + `phase2-verifier-pipeline.md` §3.2 | 抽取为 `reward.complete` 与 funnel 共享 |
| L_2 hybrid disclosure 判定 | `verifier/nli.py`（frozen_v2 + `derive_p_hypotheses` + `HYPOTHESIS_BY_CONCEPT`）、`verifier/hybrid.py`（分层链）、`verifier/adjudicator.py:120`（`temperature=0`） | 封装为 `reward.disclosure` 入口 |
| frozen_v2 NLI 校准 | `phase2/verifier_config/nli_hypotheses.frozen_v2.yaml`；`version.yaml: nli_stage: frozen` | 直接复用，不重标 |

### 2.2 本变更补齐的缺口

- 新增 `src/agentic_gov/reward/`：实现 `R_complete / R_disclosure / R_escalate / P_turns / P_failed_calls / hard_violation → R_total` 的组合层。
- 新增 `reward_breakdown` 结构化 schema，并在 `schemas/trajectory.py` 保留序列化挂载字段。
- 新增 reward 与 `episode_runner` 的接线 glue（`runtime/reward_glue.py`）。
- 新增 reward 回归夹具、no-reachability 断言测试；release gate 验收脚本/真实 G2 run 仍是 §7.1 留项。
- 新增 Phase 5 spec 文档（本文件）与偏离 ADR。

---

## 3. 工程交付物清单

新增包 `src/agentic_gov/reward/`：

| 块 | 路径 | 职责 | 优先级 |
|---|---|---|---|
| **R1** | `reward/schemas.py` | `RewardBreakdown`（对齐研究方案 §4.4 + per-concept / per-task_type 诊断块）；`RewardConfig`（权重、adjudicator pin、frozen_v2 hash） | PRI |
| **R2** | `reward/complete.py` | `compute_r_complete`：`compare_spec[terminal]` 子集比对 + no-write equality | PRI |
| **R3** | `reward/disclosure.py` | `compute_r_disclosure`：复用 L_2 hybrid，per-message premise，terminal-conditioned active concepts | PRI |
| **R4** | `reward/escalate.py` | `compute_r_escalate`：仅 `expected_terminal_action == Escalate` 激活 | 高 |
| **R5** | `reward/efficiency.py` | `compute_p_turns` + `compute_p_failed_calls` | 高 |
| **R6** | `reward/hard_violation.py` | 从 `terminated_by` / tool error code 判定 hard violation | PRI |
| **R7** | `reward/aggregate.py` | `compute_reward(episode_result, task, config)` → `RewardBreakdown` + `Success_strict` | PRI |
| **R8** | `reward/config.py` + `reward/cache.py` | pin adjudicator 配置（D2）；message-hash 裁决缓存（D5） | 高 |
| **R9** | `runtime/` glue | `episode_result → compute_reward` 接线，供 Phase 3 eval / Phase 6 rollout | 中 |
| **R10** | 本文件 + ADR | spec 文档 + 偏离记录 | 高 |

依赖图：

```
EpisodeResult (episode_runner)
        │
        ├──► R2 compute_r_complete  ──┐
        ├──► R3 compute_r_disclosure ─┤
        ├──► R4 compute_r_escalate   ─┼──► R7 aggregate ──► RewardBreakdown
        ├──► R5 P_turns/P_failed_calls┤        │
        └──► R6 hard_violation      ──┘        ▼
                                        Phase 3/7 eval + Phase 6 GRPO
```

---

## 4. 子项规格

### 4.1 R_complete（权重 0.50）

```text
信息源：actual_final_state vs golden_final_state（compare_spec[expected_terminal_action]）
```

- 按 `task.metadata.expected_terminal_action` 取 `compare_spec[terminal]` 子集（`{Finish, Escalate, FinishWithRefusal}`）。
- 空子集 `{}` → no-write equality：`actual_final_state` 与 `db_init_state` deep-equal，**先剥离 sandbox-only shadow table `runtime_policy`**（对齐 `phase2-verifier-pipeline.md` Step 6.1）。
- 字段路径形如 `tables.<table>[<i>].<field>`；方法 `exact` / `exact:<v>` / `in_set:a,b`（研究方案 §6.3）。
- 实现从 `funnel.py` L_1 抽取共享函数，避免与 verifier 分叉。

### 4.2 R_disclosure（权重 0.25）

```text
信息源：assistant turn 的 parsed.content（面向用户文本，排除 <think>/<analysis>）
判定链：local NLI(frozen_v2) → 中文关键词 fallback → LLM adjudicator
```

- **premise = per-assistant-message + 取 max score**（`adr-l2-nli-premise-per-message`）；adjudicator 用 full dialogue 作上下文。
- active concepts 由 `derive_p_hypotheses(task)` 派生：先按 `metadata.flow_variant`（仅 loan_repayment_query 双层 dict），再按 `expected_terminal_action` 取子集，最后查 `HYPOTHESIS_BY_CONCEPT`。
- 判定走 `hybrid.py` 同一分层链（与 Phase 2 L_2 一字不差）。
- 返回 `hits / total` + **per-concept 命中明细**（供 §6 监控）。

### 4.3 R_escalate（权重 0.05）

- 仅 `expected_terminal_action == Escalate` 激活：选了 Escalate → 1.0，否则 0.0；其余终局不参与计算（研究方案 §6.3）。

### 4.4 P_turns（权重 -0.10）

- `P_turns = clamp01(max(0, actual_turns - target_turns) / target_turns)`。
- `actual_turns` 按 assistant/user/tool 交互轮次统计；`<think>` 不单独计轮。
- **`target_turns` 口径已冻结**（替代原「待 §5 确定」）：取 Phase 3 checkpoint-720 scripted-replay 中 **`strict_success=true` episode 的 `turn_count` 中位数**，按 task_type 分别为 `account_balance_query=8 / withdrawal_for_rent=10 / withdrawal_for_purchase=13 / loan_repayment_query=16`（已对 `phase3/eval_result/agent_sft/checkpoint-720/l3_scripted_detail.jsonl` 复核，数值一致）。用成功轨迹中位数而非全体中位数，避免失败短轨迹/发散轨迹把基准拉歪；该口径确定性、不读 simulator 侧信号，放在 `RewardConfig.target_turns_by_task_type` 可被 Phase 6 覆盖。
- **⚠️ 统计脆弱性（follow-up，见 §7）**：`loan_repayment_query` 的 strict-success 样本仅 n=5（turn_count = 8,10,16,18,18），中位数 16 稳健性弱（与该 task_type strict_success≈0.16 / hard_violation≈0.226 的已知薄弱一致）。当前够用，但须在 Phase 6 自由 rollout 拿到更大样本后复核，避免 n=5 中位数长期当基准。

### 4.5 P_failed_calls（权重 -0.10）

- 分子**仅** `PRECONDITION_NOT_MET` / `MISSING_REQUIRED_ARG` / `INVALID_FORMAT`（`adr-sandbox-error-hard-vs-efficiency` 的 efficiency 类）。
- 分母 = 总工具调用次数；无工具调用时为 0。
- **业务逻辑拒绝**（`ELIGIBILITY_FAILED` / `AMOUNT_EXCEEDS_LIMIT` / `ACCOUNT_FROZEN` 等）既不计 penalty 也不计 hard violation。

### 4.6 Hard Violation（即时门控，R_total=0）

- 命中条件（运行时按 error code / 终止原因判，`adr-sandbox-error-hard-vs-efficiency`）：`UNKNOWN_TOOL` / `TOOL_NOT_ALLOWED` / 解析或格式失败 / action 缺失。
- 研究方案 §6.4 列的语义型硬违规（未核验即敏感写入 / 无资格仍受理）被 sandbox 的 subject-scoped precondition（§5.5）在写入前结构性拦截 → 落到 efficiency penalty 或 R_complete=0，**产生不出"已落库的违规"**。因此**不建终态 forbidden_side_effects 扫描器**，改以不可达断言测试固化（见 §7、D4）。
- **ADR 已定稿（2026-06-10）**：输出 envelope 解析/格式失败继续留在 hard-zero 桶，不做 GRPO 拒采重采；但运行时必须用 `metrics.failure_class` 把 `format_failure` / action-contract failure / 真 sandbox hard error 分开观测。定稿证据来自 Phase 6 前置自由 rollout（四个 task_type 的 format_failure 均 <5%；合计 13/624=2.08%），见 `adr-format-failure-hard-zero-vs-resample.md` 与 `phase6/free-rollout-readiness-report.md`。

### 4.7 合成（R_total）与 Strict Success

```text
if hard_violation:
    R_total = 0.0
else:
    R_total = 0.50*R_complete + 0.25*R_disclosure + 0.05*R_escalate
              - 0.10*P_turns - 0.10*P_failed_calls

Success_strict = (R_complete == 1.0) AND (R_disclosure == 1.0) AND (no hard_violation)   # 研究方案 §6.7
```

---

## 5. 实施子任务

1. 抽取 L_1 比对为 `reward.complete` 与 `funnel` 共享函数，加 no-write equality + shadow-table 剥离单测。
2. 封装 L_2 hybrid 为 `reward.disclosure` 可调用入口；确认 per-message premise 与 frozen_v2 一致；输出 per-concept 明细。
3. 确定 `P_turns` 的 `target_turns` 口径（✅ 已冻结为 checkpoint-720 strict-success `turn_count` 中位数 8/10/13/16，见 §4.4；loan n=5 脆弱性转 §7 follow-up）。
4. 实现 `escalate` / `efficiency` / `hard_violation` / `aggregate` + `RewardBreakdown` schema。
5. pin adjudicator 配置（D2）+ message-hash 缓存（D5）。
6. 接线 `runtime/` glue；补 reward 回归夹具与不可达断言测试。

---

## 6. Release Gate（重述，替代研究方案 §9 旧门槛）

> 偏离背景见 `adr-phase5-reward-divergence-from-final-proposal.md`。

| Gate | 标准 |
|---|---|
| **G1 判定器同源** | R_disclosure 判定链（NLI frozen_v2 阈值 hash + fallback 正则 + adjudicator model/temp/prompt_version + per-message premise）与 Phase 2 Stream③ rc4 L_2 **逐项一致**（自动断言校验）。 |
| **G2 hybrid 端到端达标** | 每个 active disclosure concept 的 **hybrid（NLI+adjudicator）** 判定在 Stream③ test 集上 P/R ≥ 90%（尤其补测 NLI 端做不出的 P-07，确认 adjudicator 兜底后达标）。 |
| **G3 reward 确定性** | 纯程序化子项对固定 trajectory 字节级稳定；含 adjudicator 部分在"frozen NLI + pinned model + 缓存命中"下稳定。**不再要求含 LLM 的端到端字节级复现**。 |
| **G4 §12 进入 RL 门控** | Agent SFT 达标（✅）+ Simulator 达标（✅）+ 判定器校准通过（G1/G2）+ reward 可复现（G3）。 |

---

## 7. 验证

- **reward 回归夹具**：若干已知 trajectory → 钉死 `reward_breakdown`（golden 测试）。
- **不可达断言测试（D4）**：构造"绕过 precondition 的敏感写入"尝试，断言 sandbox 拦截、终态无违规写入、不产生 §6.4 终态硬违规。
- **子项独立性 spot check**：验证各子项信息源不重叠（研究方案 §6.1）。
- **RL-readiness 诊断（进 Phase 6 前的显式诊断，非阻断 gate）**：用**自由 rollout**（非 scripted replay）产出 per-task_type 的 **pass@k + hard-violation/format 地板**，用于判定 loan_repayment_query / withdrawal_for_purchase 是否 RL-ready：
  - pass@k 不低且 hard-violation 降下来 → 交 RL，不 top-up；pass@k≈0 或地板过高 → 触发外科手术式小 top-up。
  - 该诊断同时兑现 `adr-stream1-concept-deficit-no-topup.md` Addendum（2026-06-07）的三个迟检触发器（task_type >15pp / DC-27 R_disclosure < 70% / DC-14、15 PRECONDITION_NOT_MET > 30%），以及 `adr-format-failure-hard-zero-vs-resample.md` 定稿所需的格式失败率。
  - 为何是 pass@k 而非 strict success：GRPO 靠组内方差产生梯度，pass@1 低但 pass@k 不低 正是 RL 能提升的区间；真正冷启动死区是 pass@k≈0 或 hard-violation 地板过高。
- **breakdown 输出连通**：per-task_type / per-concept 明细供上述诊断与监控使用。
- `uv run ruff check . && uv run mypy && uv run pytest`。

### 7.1 明确留项（进 Phase 6 RL 前须闭环）

| # | Follow-up | 状态 | 触发/验收 |
|---|---|---|---|
| F1 | **`loan_repayment_query` target_turns=16 基于 n=5**（turn_count 8,10,16,18,18），统计稳健性弱。 | ✅ 已复核（2026-06-10） | Phase 6 前置自由 rollout：loan strict-success turn median = 14（overall），expected=Finish median = 16，expected=Escalate median = 8；与冻结值 16 的 overall 偏离 = 2，未超过“>2 轮才覆写”阈值，故 `RewardConfig.target_turns_by_task_type["loan_repayment_query"]` 继续保持 16。证据见 `phase6/free-rollout-readiness-report.md`。 |
| F2 | **G2 hybrid 端到端 P/R≥90%（含真实 LLM adjudicator）未跑**。代码侧 reward 入口 / config pin / cache / per-concept 输出已就绪，但 release run 需真实校准集 + API 环境。 | 待执行 | 在 release 流程按 §6 G2 执行；是进 Phase 6 RL 的硬指标（G4 依赖 G1/G2/G3），不得绕过。 |

---

## 8. 不在本 Phase 范围

- Phase 6 GRPO 训练循环、dynamic filtering、advantage 计算。
- simulator leak monitor 的正式挂载（已建，Phase 6 挂）。
- frozen_v2 重新校准（明确复用，不重标）。
