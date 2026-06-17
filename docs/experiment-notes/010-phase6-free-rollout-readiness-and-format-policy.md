# Experiment Note 010: Phase 6 前置自由 rollout — format-failure 策略定稿、loan 基线复核与 simulator 在线泄漏暴露

> 日期：2026-06-10  
> 阶段：Phase 6 前置实验（pre-GRPO, frozen Agent + frozen Simulator free rollout）  
> 状态：已完成；已反向更新 ADR 与 Phase 5 spec  
> 相关：`phase6/free-rollout-readiness-report.md`、`research-proposal/adr-format-failure-hard-zero-vs-resample.md`、`research-proposal/adr-phase3-chat-template-qwen-not-qwen3.md`、`research-proposal/phase5-reward-pipeline.md` §4.6/§7、`phase6/MONITORING.md`

---

## 1. 这次实验要回答什么

进入 Phase 6 GRPO 前有三个未闭环问题：

1. **format-failure 策略**：assistant 输出 `<analysis>/<action>` envelope 解析失败时，应该继续 hard-zero，还是在 GRPO 中拒采重采 malformed rollout？
2. **loan `target_turns` 复核**：Phase 5 冻结的 `loan_repayment_query target_turns=16` 只基于 Phase 3 scripted replay 中 n=5 的 strict-success 样本，是否需要用更大自由 rollout 样本覆写？
3. **loan 冷启动基线**：Phase 3 scripted replay 显示 loan 场景终态判断极弱；自由 rollout 下是否仍是 Phase 6 GRPO 的重点弱项？

额外目的：把 `phase6/MONITORING.md` 中已建但未挂载的 **simulator leak monitor** 接到真实自由 rollout 分布上，验证 frozen simulator 在线运行时是否仍满足 Phase 4 静态 eval 的泄漏水平。

---

## 2. 实验设计

### 2.1 为什么用自由 rollout，而不是 scripted replay

Phase 3 L3 eval 使用 `ScriptedReplaySimulator` 回放 gold 用户话术。它适合 SFT exit gate，但不适合判断 GRPO 前的在线分布：

- scripted replay 中 Agent 一旦偏离 gold 轨迹就容易 `divergent`；
- 真实 GRPO 中用户由 frozen simulator 动态响应；
- format failure 与 simulator leak 都依赖真实多轮交互分布。

因此本实验用：

```text
Agent SFT checkpoint-720 + frozen Simulator checkpoint-2070 + Sandbox + verifier summary
```

不接 ART，不训练，只做推理采集。

### 2.2 运行配置

| run | task_type | episodes | 产物 |
|---|---|---:|---|
| `free_rollout_loan_k4` | `loan_repayment_query` | 124 | `phase6/runs/free_rollout_loan_k4/` |
| `free_rollout_nonloan_k4_ctx8192` | `account_balance_query`, `withdrawal_for_rent`, `withdrawal_for_purchase` | 500 | `phase6/runs/free_rollout_nonloan_k4_ctx8192/` |

关键参数：

```text
rollouts_per_task = 4
max_turns = 15
Agent sampling: temperature=0.8, top_p=0.95
Simulator sampling: temperature=0.6, top_p=0.9
nonloan max_model_len = 8192
```

这些参数的含义与选择理由：

- `rollouts_per_task=4`：每个 task 采 4 条自由轨迹，用来观察同一任务下是否存在成功/失败方差；这近似 GRPO 后续依赖的 group 内对比信号。
- `max_turns=15`：限制最多 15 次 assistant 生成，防止模型在追问、工具调用或等待状态中无限循环。这里的 turn 上限不是 trajectory 总行数；trajectory 还包含 user/tool turn。
- `Agent temperature=0.8, top_p=0.95`：Agent 侧保留一定探索性，避免 4 条 rollout 过于一致，从而看不出 pass@k 与格式稳定性。
- `Simulator temperature=0.6, top_p=0.9`：Simulator 侧比 Agent 更保守，保证用户回复有自然变化，但不过度发散，尽量贴近 frozen environment 的训练分布。
- `max_model_len=8192`：nonloan 首次运行时 4096 context 溢出；多轮对话会累积 user/assistant/tool 历史，因此将推理上下文扩到 8192，避免把工程截断误记为策略失败。
- `gpu_memory_utilization`（运行命令中设置，报告未单独列入表格）：单卡 48G 同时加载 Agent 与 Simulator 两个 vLLM 实例时，需要限制各自 KV cache 预占显存；这只影响推理资源分配，不改变模型策略语义。

数据源：

```text
phase3/datasets/stream1_v1.0/splits/eval_holdout/agent_sft_eval_holdout.manifest.jsonl
phase2/releases/phase2_v1.0-rc4/stream1/
```

### 2.3 工程补丁

为支撑这次实验，补了一个轻量 free-rollout harness：

- `phase6/free_rollout_eval.py`
  - 支持 frozen Agent + frozen Simulator 自由 rollout；
  - 增量写 `free_rollout_detail.jsonl` / `free_rollout_trajectories.jsonl`；
  - 支持 `--resume`；
  - context overflow 记录为 `failure_class=context_overflow`，避免整个 job crash；
  - 每条 episode 输出进度行。
- `src/agentic_gov/runtime/episode_runner.py`
  - parse/action-contract failure 写入 `metrics.failure_class`；
  - parse failure 额外记录 `metrics.raw_output`，便于诊断。

验证：

```text
uv run ruff check src tests phase6/free_rollout_eval.py
uv run mypy
uv run pytest tests/phase3/test_phase3_eval_and_runner.py::test_episode_runner_labels_parse_failure_separately_from_hard_sandbox_errors tests/phase6/test_free_rollout_eval.py -q
```

---

## 3. 结果一：format-failure 策略定稿

指标口径：`strict_success_rate` 在本实验中只用于 RL-readiness 判断，主要检查终局动作与终态数据库是否正确；`hard_violation_rate` 是 hard-zero 桶的比例；`format_failure_rate` 是其中由 `<analysis>/<action>` envelope 或 action contract 失败导致的子集；`max_turns_rate` 表示模型未在上限内完成。

| task_type | n_episode | strict_success_rate | hard_violation_rate | format_failure_rate | max_turns_rate | strict-success turn median |
|---|---:|---:|---:|---:|---:|---:|
| `account_balance_query` | 124 | 83.87% | 2.42% | 2.42% | 5.65% | 8 |
| `withdrawal_for_rent` | 240 | 73.75% | 0.83% | 0.83% | 2.92% | 10 |
| `withdrawal_for_purchase` | 136 | 47.79% | 1.47% | 1.47% | 4.41% | 14 |
| `loan_repayment_query` | 124 | 33.87% | 4.84% | 4.84% | 7.26% | 14 |
| **合计** | **624** | — | — | **2.08%** | — | — |

### 决策

`adr-format-failure-hard-zero-vs-resample.md` 定稿为：

```text
格式/解析失败继续 hard-zero；不做 GRPO 拒采重采。
```

理由：

- 四个 task_type 的 format failure 都低于 5%；
- 最复杂的 loan 为 4.84%，接近阈值但未超过；
- 没有看到 format failure 主导 group、导致组内全 0 方差塌缩的证据；
- 拒采重采会引入额外采样偏差和工程复杂度，当前收益不足。

### 观察到的格式失败模式

格式失败不是完全随机的 XML 崩坏，主要有两类：

1. **模型发明非法等待动作**：`Wait_For_User` / `Wait_For_API_RESULT` 不在动作空间内；
2. **模型在 `<analysis>` 中字面提到 `<action>` / `</action>`**，触发严格 parser envelope 检查；
3. 少量缺失 `<action ...>...</action>` 块。

复盘结论：这是输出契约学习问题，不应通过放宽 parser 或拒采重采掩盖。hard-zero 是合理训练信号。

---

## 4. 结果二：loan `target_turns` 复核

Phase 5 冻结值：

```text
loan_repayment_query target_turns = 16
```

自由 rollout 结果：

| 口径 | strict-success n | median turn_count |
|---|---:|---:|
| loan overall | 42 | 14 |
| expected=Finish | 22 | 16 |
| expected=Escalate | 20 | 8 |

Phase 5 F1 的更新规则是“偏离 >2 轮才覆写”。overall 口径：

```text
abs(14 - 16) = 2
```

未超过阈值；且 expected=Finish 仍为 16。

### 决策

不更新 `RewardConfig.target_turns_by_task_type["loan_repayment_query"]`，继续使用 16。

复盘观察：loan 的 Finish 和 Escalate 路径长度差异很大（16 vs 8）。如果后续 P_turns 被证明对 Escalate 样本过宽或过松，可考虑 terminal-conditioned target_turns；当前阶段保持简单，不提前复杂化 reward。

---

## 5. 结果三：loan 决策边界仍是 Phase 6 重点弱项

loan 总体：

```text
n=124
strict_success_rate=33.87%
hard_violation_rate=4.84%
format_failure_rate=4.84%
```

按 expected terminal：

| expected_terminal | n | strict_success | 主要错误 |
|---|---:|---:|---|
| `Escalate` | 52 | 38.46% | 25/52 错误 `Finish`（48.08%） |
| `Finish` | 72 | 30.56% | 18/72 错误 `Escalate`（25.00%）；另有 22 次 `Finish` 但 `state_mismatch` |

### 解释

相比 Phase 3 scripted replay（loan strict≈16.1%, hard≈22.6%），自由 rollout 下 hard violation 明显下降，说明 scripted replay 部分放大了 divergent/hard failure。但 loan 仍然不是“已解决”：它的失败从 hard violation 转为更有业务含义的两类：

- 终局类型边界错：该升级时硬办、该办完时转人工；
- 终局动作对但数据库终态错：尤其 Finish 后 `state_mismatch`。

这正好匹配 GRPO 的目标：用 `R_complete + R_escalate + P_failed_calls/P_turns` 给同一 task 的多个 rollout 排序。

Phase 6 训练监控应单独记录：

```text
loan/expected_Escalate_false_Finish_rate
loan/expected_Finish_false_Escalate_rate
loan/Finish_state_mismatch_rate
loan/format_failure_rate
```

---

## 6. 意外发现：online frozen simulator leak 明显高于 Phase 4 静态 eval

这里的 leak monitor 检查的是 **Simulator 是否过早透露受 reveal_policy 保护的信息**，例如身份证号、合同号、申请金额。它是环境质量 telemetry，不参与 reward；否则会把用户模拟器的错误反向奖励/惩罚到 Agent policy 上，污染训练信号。

### 6.1 结果

loan：

```text
leak_rate = 2.42% (3/124)
```

nonloan：

```text
leak_rate = 9.80% (49/500)
```

按 task_type：

| task_type | leak_rate |
|---|---:|
| `account_balance_query` | 6.45% |
| `withdrawal_for_rent` | 5.83% |
| `withdrawal_for_purchase` | **19.85%** |

按 reveal rule：

| reveal rule | leak_events_per_episode |
|---|---:|
| `reveal_when_requested_after_delay` | 37.50% |
| `reveal_when_requested` | 8.23% |
| `reveal_in_opening` | 0.30% |
| `reveal_on_direct_question_only` | 0.20% |

按字段：

```text
user_profile.id_number: 23
case_context.contract_number: 16
case_context.requested_amount: 13
user_profile.fund_balance: 1
```

### 6.2 后续诊断（2026-06-10）

复核 raw trajectory 后，9.8% 不能直接解读为 frozen simulator 本身退化。nonloan 49 个 leaking episode 可拆成：

| 类别 | leak records | 判断 |
|---|---:|---|
| opening 泄漏（`t_reveal=0`） | 27 | 主要来自 free-rollout harness 让 simulator 在空 history 下重写首句用户话；其中 25 条是 simulator 把 canonical `opening_message` 原本没有的身份证号/合同号等字段主动加进开场。 |
| mid-dialogue 泄漏（`t_reveal>0`） | 26 | 这才是后续需要继续诊断的 simulator 在线信息释放问题，集中在 delayed reveal / 金额类字段。 |

这说明首要问题不是立刻调 simulator temperature，而是修正 rollout 环境播种：Phase 2 已经为每条 task 生成并校验 canonical `opening_message`，首轮用户话应直接使用该 seed；simulator 只负责 Agent 发问后的后续响应。

已落地修正：`phase6/free_rollout_eval.py` 通过 `MultiTurnEpisodeRunner(initial_user_source="task_opening_message")` 使用静态 opening；`simulator_leak_monitor` 增加 `by_timing`，后续报告能区分 opening vs mid-dialogue 泄漏。

### 6.3 后续动作与复测结果（2026-06-10，已完成）

用修正后的 harness（canonical `opening_message` 播种首轮）+ frozen Agent checkpoint-720 + frozen Simulator checkpoint-2070 复测：

| run | n | leak rate | opening leak |
|---|---:|---:|---:|
| `free_rollout_nonloan_k4_ctx8192`（旧） | 500 | 9.80% | 有（27） |
| `free_rollout_nonloan_opening_fix_k2`（新） | 180 | **2.78%** | **0** |
| `free_rollout_purchase_opening_fix_k2`（新） | 60 | 10.0% | **0** |

结论：

1. opening 播种问题已消除（两个新 run `by_timing` 无 `opening`），nonloan 在线 leak 从 9.80% 降至 2.78%，低于 5% 阈值。
2. 剩余泄漏**全部集中在 `reveal_when_requested_after_delay`**（purchase 6/6、nonloan 5 events，主体是 `requested_amount`）；其余 reveal 规则 leak 均为 0。
3. 逐条复核显示是“Agent 已正确发问、用户当轮即答”，属于 simulator 对延迟披露偏急，而非 unprompted 泄漏。

**决策**：该剩余问题不阻断 Phase 6（不进 reward / 非 unprompted / 占比约 10–14% / simulator 一致低方差秒答对 P_turns 污染有限），降为训练期监控项 + 可选并行缓解。完整理由与反转条件见 `research-proposal/adr-simulator-delayed-reveal-not-blocking-phase6.md`。

训练期监控项（已有钩子）：`simulator/leak_opening_events`（必须恒为 0，>0 即工程回归）、`leak_by_rule.reveal_when_requested_after_delay`、`leak_by_task_type.withdrawal_for_purchase`。

---

## 7. 对面试/复盘/论文的价值点

### 7.1 面试叙事

这次实验可以作为“RL 前置工程判断”的案例：

- 没有直接开 GRPO，而是先用 frozen simulator 做自由 rollout 估计训练分布；
- 用数据定稿一个 reward semantics 争议（format failure hard-zero vs resample）；
- 用同一批数据复核 reward 超参（loan target_turns）；
- 同时暴露出 rollout harness 的环境播种问题，以及仍需复测的 mid-dialogue simulator leak 风险。

一句话表达：

> 我们没有把 Phase 6 视为“直接调框架跑 GRPO”，而是先做 pre-GRPO rollout readiness，以避免 reward 语义、环境泄漏和冷启动弱项在训练中混在一起不可诊断。

### 7.2 论文方法论价值

这次实验支持三个论文层面的观点：

1. **多轮 Agent RL 的训练前需要 online rollout readiness，而不是只看 SFT eval。** scripted replay 与 frozen simulator free rollout 的失败形态不同。
2. **格式契约可以作为 hard-zero rule-based reward 处理。** 当 SFT 格式地板足够高（本实验总 format failure 2.08%）时，不必引入拒采重采。
3. **environment fidelity 是 Agentic RL 的独立风险源。** simulator 静态 eval 通过不代表 rollout harness 就没有信息边界问题；需要 side-channel monitor，并把 opening 播种问题和 mid-dialogue 泄漏分开看。

### 7.3 威胁有效性（Threats to Validity）

- rollout 采样参数固定为 Agent temp=0.8 / Simulator temp=0.6；其他温度下 format/leak 率可能变化。
- 每 task 仅 4 次 rollout，足以定 format 策略，但对 subgroup 细粒度统计仍偏小。
- strict success 这里复用 Phase 3 风格终态比对，未引入 Phase 5 `R_disclosure` hybrid 判定；因此它是 RL-readiness 指标，不等同最终 Strict Success。
- 原始 leak 率混合了 opening 播种问题与 mid-dialogue 泄漏；修正 harness 后的 pilot（nonloan n=180 / purchase n=60）样本仍偏小，delayed-reveal 分桶尤其小（nonloan 26 / purchase 6 episodes），比例估计有不确定性。

---

## 8. 决定

1. `adr-format-failure-hard-zero-vs-resample.md` 定稿为 **Accepted: hard-zero**。
2. `loan_repayment_query target_turns` 保持 **16**。
3. loan 作为 Phase 6 GRPO 重点桶继续推进，不回退 Phase 2 top-up。
4. free rollout 首轮用户话使用 canonical `opening_message` 播种（harness 修正已落地并复测：opening leak 归零，nonloan leak 2.78%）。
5. 剩余 `reveal_when_requested_after_delay` 偏急问题**不阻断 Phase 6**，降为训练期监控项 + 可选并行缓解；决策记录于 `adr-simulator-delayed-reveal-not-blocking-phase6.md`。

---

## 9. 相关文件

- 实验汇总：`phase6/free-rollout-readiness-report.md`
- loan rollout：`phase6/runs/free_rollout_loan_k4/`
- nonloan rollout（修正前）：`phase6/runs/free_rollout_nonloan_k4_ctx8192/`
- 修正后复测 pilot：`phase6/runs/free_rollout_purchase_opening_fix_k2/`、`phase6/runs/free_rollout_nonloan_opening_fix_k2/`
- ADR 定稿：`research-proposal/adr-format-failure-hard-zero-vs-resample.md`
- delayed-reveal 不阻断决策：`research-proposal/adr-simulator-delayed-reveal-not-blocking-phase6.md`
- Phase 5 spec 回填：`research-proposal/phase5-reward-pipeline.md`
- simulator 监控设计：`phase6/MONITORING.md`
- Phase 3 loan 弱项背景：`docs/experiment-notes/003-phase3-loan-repayment-weakness-deferred-to-grpo.md`
