# ADR: Simulator `reveal_when_requested_after_delay` 偏急 — 不阻断 Phase 6

> 日期：2026-06-10
> 状态：Accepted
> 影响范围：`phase6/`（GRPO rollout / 监控）、`src/agentic_gov/runtime/simulator_leak_monitor.py`、frozen simulator（Phase 4 checkpoint-2070）
> 相关：`adr-simulator-information-boundary.md`、`docs/experiment-notes/010-phase6-free-rollout-readiness-and-format-policy.md`、`phase6/free-rollout-readiness-report.md`、`phase6/MONITORING.md`

---

## 背景

Phase 6 前的自由 rollout readiness 工作中，先发现 nonloan 在线 simulator leak rate 偏高（9.80%）。逐条复核后定位为 **free-rollout harness 让 frozen simulator 在空 history 下重新生成首轮用户话**导致的环境播种问题——simulator 把 canonical `opening_message` 本不含的受保护字段（身份证号 / 合同号）主动加进了开场。

修正方式：首轮用户话改为使用 task 的 canonical `opening_message` 播种（`MultiTurnEpisodeRunner(initial_user_source="task_opening_message")`），simulator 只负责后续 turn；leak monitor 增加 `by_timing={opening, mid_dialogue}` 分桶。

修正后用同一 frozen Agent（checkpoint-720）+ frozen Simulator（checkpoint-2070）复测，opening 泄漏归零，但暴露出一个**更窄、更具体的剩余问题**：本 ADR 即为是否因该剩余问题阻断 Phase 6 的决策记录。

## 复测证据（2026-06-10）

修正前后对比：

| run | n | leak rate | opening leak | 说明 |
|---|---:|---:|---:|---|
| `free_rollout_nonloan_k4_ctx8192`（旧，simulator 生成首轮） | 500 | 9.80% | 有（27 records） | 修正前 |
| `free_rollout_nonloan_opening_fix_k2`（新，canonical opening 播种） | 180 | **2.78%** | **0** | 低于 5% 阈值 |
| `free_rollout_purchase_opening_fix_k2`（新，purchase 单独） | 60 | 10.0% | **0** | 全部为 mid-dialogue |

修正后剩余泄漏**全部集中在单一 reveal 规则**：

- purchase pilot：`reveal_when_requested_after_delay` leak 6/6 episodes，字段全为 `case_context.requested_amount`。
- nonloan pilot：`reveal_when_requested_after_delay` leak 5 events（4× `requested_amount`、1× `id_number`）。
- 其余规则（`reveal_in_opening` / `reveal_when_requested` / `reveal_on_direct_question_only`）leak 均为 0。

逐条复核 trajectory 的模式高度一致：

```text
Agent: 您这次想提取多少金额？
User : 我想取5万块。
```

即 **Agent 已经正确发问**，RPCR 仍判 leak，原因是 `after_delay` 的语义不是"被问就答"，而是"被问后要再拖一轮 / 迟疑一轮再给"。simulator 把它塌缩成了"被问即答"。

## 决策

**不阻断 Phase 6。** 将该问题降级为"已知限制 + 训练期监控项 + 可选并行缓解"。

## 理由

判据不是"simulator 是否完美合规"，而是"它会不会污染 GRPO 信号或教坏 Agent，且事后难诊断"。

1. **不进 reward。** leak monitor 按设计是 telemetry，不进 advantage（见 `adr-simulator-information-boundary.md`），不可能直接污染梯度。
2. **不是 unprompted leak。** 经典环境泄漏危害是 Agent 学会"不用问，环境自己会说"从而跳过 elicitation；该危害只来自"没问就吐"。复测显示 unprompted 类（opening / `reveal_when_requested` / `direct_question_only`）leak 全为 0；剩余全是"Agent 问了、用户答得太快"，**不会教 Agent 跳过追问**。
3. **占比小且非核心被测能力。** `after_delay` 在任务池约占 10–14%（nonloan 26/180，purchase 6/60）；它考的是"应对磨蹭用户"，不是 V1 核心能力（正确工具链 + 强制告知 + 升级判断）。
4. **P_turns 污染有限。** simulator 是**一致地**秒答（低方差），而非时快时慢（高方差）。GRPO 组内 K 个 rollout 同 task 拿到的都是"秒答用户"，组内基线一起平移，相对 advantage 几乎不受影响；真正会伤 P_turns 的是高方差。
5. **缓解成本不成比例。** 重训 simulator 贵且可能把已合规的其余 4 条规则带崩；改 prompt guard 也需再跑 pilot 验证不回归。为一个不进 reward、不教坏 Agent、占 10% 分桶、且性质是"答太快"的问题付此代价不划算。

## 反转条件（什么情况下改判为阻断）

为使该决策有原则、可复查，记录反转条件——任一成立则应重新评估阻断：

- 剩余 leak 变为 **unprompted**（没问就吐）→ 阻断（会诱导 Agent 跳过追问）。
- `after_delay` 在任务池占比变大（如 >30%）→ 阻断（设计变量大面积失效）。
- reward / eval 口径改为**依赖 reveal 时机**（当前 reward 是 outcome-based，不依赖）→ 阻断。
- leak 信号以任何形式进入 reward → 阻断。

当前四条全不满足。

## 后续动作（均不阻断）

- **监控（已具备钩子）**：训练期记录
  - `simulator/leak_opening_events` —— 必须恒为 0，>0 即工程回归，立即停。
  - `leak_by_rule.reveal_when_requested_after_delay`
  - `leak_by_task_type.withdrawal_for_purchase`
- **可选、并行缓解**：试一个轻量 simulator inference prompt guard（"`after_delay` 字段第一次被问到时先表示要找一下，下一轮再给"），跑一个 ~30 样本 purchase pilot 验证在不影响其余规则的前提下能否压下；成则纳入，不成保持现状。
- **登记为已知限制**：写入 `phase6/free-rollout-readiness-report.md` 与 Experiment Note 010。
