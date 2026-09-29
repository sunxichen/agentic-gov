# Phase 6 GRPO Monitoring (Placeholder)

> 状态：Phase 6 尚未开工。本文件先登记 **已建好但尚未挂载** 的监控旁路，
> 确保开 Phase 6 时不会漏接。
> 核心原则：Simulator 是环境，不是 policy。以下监控均为只读 telemetry，
> **绝不进入 reward 计算**（见 `research-proposal/最终研究方案.md` §7.1 / §11）。

---

## 1. Simulator 泄漏率旁路（已建，待挂载）

### 1.1 它解决什么

Phase 4 上线门槛只在 Stream④ 580 条静态 eval 集上体检过一次（泄漏率 1.9%）。
门槛覆盖不到 Phase 6 在线 rollout 的真实分布（task 来自 Stream③，persona /
对话长度 / Agent 施压方式都不同）。这条旁路把"一次性体检"变成"训练全程监测"，
在 simulator 过早吐露受保护信息、污染 reward 时第一时间告警。

reward 管线 **不会** 对 simulator 跑 RPCR（hard_violation 检测的是 Agent 侧动作，
方向不同），所以这条监测必须独立存在，不能复用 reward 输出。

### 1.2 现成组件

| 文件 | 作用 |
|---|---|
| `src/agentic_gov/runtime/simulator_leak_monitor.py` | 旁路核心 `monitor_rollout_leaks()` |
| `scripts/check_simulator_leak_monitor.py` | 用 Phase 4 数据离线验证 |
| `tests/runtime/test_simulator_leak_monitor.py` | 行为固化单测（4 个） |

### 1.3 挂载方式（Phase 6 rollout 收集点）

```python
from agentic_gov.runtime.simulator_leak_monitor import monitor_rollout_leaks

report = monitor_rollout_leaks(
    [(ep.trajectory, task) for ep, task in batch],
    warn_threshold=0.05,
)
wandb.log({
    "simulator/leak_rate": report.leak_rate,
    "simulator/leak_opening_events": report.by_timing.get("opening", 0),
    "simulator/leak_mid_dialogue_events": report.by_timing.get("mid_dialogue", 0),
})
for w in report.warnings:
    logger.warning(w)
```

约束：

- 只读，不写 reward，不改 advantage。
- 内部 try/except 已把坏样本降级为 `n_skipped`，**不会中断训练主循环**。
- 纯 CPU 字符串/正则，相对 LLM rollout 吞吐影响可忽略，可每条 rollout 都跑。
- `by_timing.opening` 用来发现首轮环境播种问题；正式 Phase 6 rollout 应使用 canonical `task.opening_message` 作为第一句用户话，simulator 只负责后续 turn。`by_timing.mid_dialogue` 才是需要继续诊断的在线 simulator 信息释放风险。

### 1.4 阈值依据

初始 `warn_threshold = 0.05`。依据：

- Phase 4 全量基线泄漏率 = 1.9%（11/580）。
- 最弱规则 `reveal_when_requested_after_delay` 单独看 leak/episode = 5.0%。
- 含义：若在线整体泄漏率超过 Phase 4 最弱规则水平，即应警觉。

Phase 6 真实 rollout 出来后，用头几个 batch 的实测分布重新校准此阈值。

### 1.5 已知薄弱面（来自 Phase 4 分桶）

| 维度 | 最弱项 | 说明 |
|---|---|---|
| reveal 规则 | `reveal_when_requested_after_delay` (5%) | 延迟披露时机控制弱 |
| task_type | `withdrawal_for_purchase` (10%) | 提款类泄漏率最高 |
| 字段 | id_number / contract_number / fund_balance | 集中泄漏字段 |

监控时优先盯这三类是否在线放大。

---

## 2. 其他 Phase 6 监控 TODO

- loan_repayment 终态判断弱项的 hard_violation 下降曲线
  （见 `docs/experiment-notes/003-phase3-loan-repayment-weakness-deferred-to-grpo.md`）
- persona_subgroup 分层采样，防止策略偏向 vulnerable 友好
- **simulator `reveal_when_requested_after_delay` 偏急**（被问即答、未延迟一轮）：不阻断 Phase 6，但训练期监控
  `leak_by_rule.reveal_when_requested_after_delay` 与 `leak_by_task_type.withdrawal_for_purchase`；
  `leak_opening_events` 必须恒为 0，>0 即 harness 回归，立即停。
  决策与反转条件见 `research-proposal/adr-simulator-delayed-reveal-not-blocking-phase6.md`。
