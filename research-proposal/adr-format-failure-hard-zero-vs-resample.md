# ADR: 输出格式/解析失败的处理——hard-zero vs 拒采重采

> 日期: 2026-06-07
> 状态: **Accepted（2026-06-10：采 A，格式/解析失败继续 hard-zero；不做 GRPO 拒采重采）**
> 影响范围: `src/agentic_gov/reward/`（待建）、`src/agentic_gov/runtime/episode_runner.py`、Phase 6 GRPO reward
> 相关: `adr-sandbox-error-hard-vs-efficiency.md`、`adr-phase5-reward-divergence-from-final-proposal.md`、`research-proposal/phase5-reward-pipeline.md` §4.6

---

## 背景

当前 `episode_runner.py` 把 assistant 输出 envelope 解析失败（`<analysis>/<action>` 解析不出、action 缺失，`episode_runner.py:201-207` 抛 `ParseError` → `terminated_by="hard_violation"`）与真正的安全违规（`UNKNOWN_TOOL` / `TOOL_NOT_ALLOWED`）**归入同一个 hard-zero 桶**：`R_total=0`、无 shaping、即时终止。

讨论中（2026-06-07）质疑：把**输出格式失败**当安全红线硬零，是否合理？

## 问题

`adr-sandbox-error-hard-vs-efficiency` 已经把参数级错误（`PRECONDITION_NOT_MET` / `MISSING_REQUIRED_ARG` / `INVALID_FORMAT`）从 hard violation 降级为 efficiency penalty，理由是"可恢复试错，不是安全红线"。但 envelope 解析失败仍留在 hard-zero 桶。它的性质更接近**输出契约/能力问题**，不是安全问题：

- 一条 trajectory 前面都对、仅末轮格式抖动 → 整条归零；GRPO 区分不出"90% 对 + 1 次格式抖"与"全错"，两者皆 0。
- 早期训练格式不稳时，格式失败会主导 group → 组内全 0、**方差塌缩 → 无梯度**（与 loan 冷启动弱项叠加放大，见 `docs/experiment-notes/003`）。

反面约束：**真安全违规（`TOOL_NOT_ALLOWED` 越权调用）的 hard-zero 是 intentional，必须保留**，不在本 ADR 讨论范围。

缓和事实：Phase 3 exit gate 已要求输出格式合规率 ≥95%，SFT 后纯格式失败本应 <5%；因此本问题影响面主要在早期训练 / 复杂分支场景。

## 候选方案

- **A 维持现状（hard-zero）**：实现最简；依赖 SFT 的 ≥95% 格式地板把影响压到很低。风险：复杂分支早期仍可能塌组。
  - **外部先例（支持 A）**：DeepSeek-R1 的 reward 设计极简——纯 rule-based（accuracy + format），**没遵循格式 / parse 不出来的输出直接给 total reward = 0**，且刻意不用 neural reward model 避免 reward hacking。这说明“简单硬零”在大规模 RL 上是被验证可行的工程选择，不一定需要更复杂的处理。供参考。
- **B 小固定负分**：格式失败给一个小的固定负 reward（不归零整条其余信号）。保留部分 shaping，但引入一个需调的超参，且语义含糊（格式失败时其余子项还可信吗？）。
- **C GRPO 拒采重采**：malformed rollout 不计入 reward，直接从 group 丢弃并重采。把 hard_violation 的语义收拢为**只剩真安全/越权**，与 `adr-sandbox-error-hard-vs-efficiency` 的拆分精神一脉相承。代价：重采增加 rollout 开销；需定义重采上限与"连续 malformed 即判失败"的兜底。

## 决策（2026-06-10）

采 **A：维持 hard-zero**。输出 envelope 解析/格式失败继续留在 hard-violation hard-zero 桶：episode 即时终止，`R_total=0`。不引入 GRPO 拒采重采；`hard_violation` 语义仍包含真安全/越权错误与格式/action-contract 错误，但运行时必须用 `metrics.failure_class` 把二者分开观测。

**运行时要求**：`episode_runner.py` 对 parse/envelope 失败写入 `failure_class="format_failure"`，对 action 缺失 / unknown tool / hard sandbox error 写入各自分类。这样 reward 仍可 hard-zero，Phase 6 监控仍可单独看格式地板。

## 证据

Phase 6 前置自由 rollout 已完成（frozen Agent SFT checkpoint-720 + frozen simulator checkpoint-2070；`rollouts_per_task=4`）：

| task_type | n_episode | strict_success | hard_violation | format_failure | strict-success turn median |
|---|---:|---:|---:|---:|---:|
| `account_balance_query` | 124 | 83.87% | 2.42% | 2.42% | 8 |
| `withdrawal_for_rent` | 240 | 73.75% | 0.83% | 0.83% | 10 |
| `withdrawal_for_purchase` | 136 | 47.79% | 1.47% | 1.47% | 14 |
| `loan_repayment_query` | 124 | 33.87% | 4.84% | 4.84% | 14 |
| **合计** | **624** | — | — | **2.08%** | — |

判据结论：四个 task_type 的 format_failure 均低于 5%；复杂分支中 `loan_repayment_query=4.84%` 接近阈值但未超过，且未观察到“复杂分支格式失败率高导致组内全 0 / 方差塌缩”的证据。因此不值得为少量 malformed rollout 引入拒采重采的训练复杂度和偏差。

证据文件：

- `phase6/runs/free_rollout_loan_k4/free_rollout_report.json`
- `phase6/runs/free_rollout_nonloan_k4_ctx8192/free_rollout_report.json`
- 汇总记录见 `phase6/free-rollout-readiness-report.md`

## 后续监控

- Phase 6 正式 GRPO 仍需记录 per-task_type / persona_subgroup / source_file 的 `format_failure_rate`。
- 若在线 rollout 出现任一 task_type `format_failure_rate > 7%` 或连续多个 GRPO group 因 format failure 近似全 0，可重新打开本 ADR 并评估方案 C。
- 目前观察到的 format failure 多来自两类：
  1. 模型生成非法等待动作（`Wait_For_User` / `Wait_For_API_RESULT`）；
  2. `<analysis>` 内字面提到 `<action>` / `</action>`，触发严格 parser 拒绝。
  这属于输出契约问题，不需要放宽 parser，也不需要重采；hard-zero 可直接惩罚。
