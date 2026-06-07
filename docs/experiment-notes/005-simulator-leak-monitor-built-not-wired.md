# Experiment Note 005: Simulator 泄漏率监控旁路已建好但未挂载 — 待 Phase 6 接入

> 日期：2026-06-06
> 阶段：Phase 4 eval 复盘 → Phase 6 准备
> 状态：旁路已建 + 已验证；**尚未挂载**（Phase 6 未开工），等待接入

---

## 背景

Phase 4 Simulator SFT exit gate 通过（`checkpoint-2070`，`passed: true`），
但 RPCR 维度有 11/580 = 1.9% 的泄漏，gate 以 11 条 non-blocking warning 形式呈现。
泄漏的本质：frozen simulator 偶尔在 Agent 合规索取前就吐出受保护信息
（id_number / contract_number / fund_balance）。

门槛只在 Stream④ 580 条静态集上体检过一次，**覆盖不到 Phase 6 在线 rollout
的真实分布**。若在线泄漏率放大，会让 Agent 在那些 episode 里绕过 RPCR 约束、
白拿信息，污染 GRPO 的 reward 信号。

## 为什么不能靠 reward 管线顺便检测

确认过实验设计（`research-proposal/最终研究方案.md` §6.2 / §6.4 / §7.1）：

- reward 五项（R_complete / R_disclosure / R_escalate / P_turns / P_failed_calls）
  没有任何一项对 simulator 跑 RPCR。
- hard_violation 检测的是 **Agent 侧动作**（未核验就写入等），
  RPCR 检测的是 **simulator 侧发言**，方向不同，不可复用。
- §7.1 明确"simulator 是环境不是 policy"，环境行为不进 reward 是设计原则。

结论：simulator 泄漏监测必须是 **独立只读旁路**，不复用 reward 输出。

## 已交付（已建 + 已验证）

| 文件 | 作用 |
|---|---|
| `src/agentic_gov/runtime/simulator_leak_monitor.py` | `monitor_rollout_leaks()` 核心 |
| `scripts/check_simulator_leak_monitor.py` | 用 Phase 4 580 条离线验证 |
| `tests/runtime/test_simulator_leak_monitor.py` | 4 个单测，含坏样本降级测试 |
| `phase6/MONITORING.md` | 接线说明 + 阈值依据 |

离线验证结果：监测器复现 Phase 4 的 1.9% 泄漏率，分桶定位到
`reveal_when_requested_after_delay`(5%) / `withdrawal_for_purchase`(10%) 最弱。

## 当前状态：未挂载

Phase 6 GRPO 训练循环尚未实现，没有 rollout 收集点可接。
旁路做成自包含纯函数模块，**等 Phase 6 建好后 import 一行即可接上，逻辑不改**。

## Phase 6 前置动作（TODO）

进入 Phase 6 时**必须**：

1. 在 rollout 收集点调用 `monitor_rollout_leaks(...)`，按 `phase6/MONITORING.md` §1.3 接线。
2. 用头几个 batch 实测分布校准 `warn_threshold`（初始 0.05，依据见 §1.4）。
3. 重点盯 §1.5 列出的三个 Phase 4 已知薄弱面是否在线放大。

## 触发升级的条件

如果 Phase 6 在线 simulator 泄漏率持续 > 5%（尤其 `withdrawal_for_purchase`
或 `after_delay` 规则），说明 frozen simulator 在真实分布下不够稳，
需评估是否回 Phase 4 重训（补 supplement A/B 抗压数据，见 Note 001）。

## 相关文件

- Phase 4 gate 报告：`phase4/eval_result/simulator_sft/checkpoint-2070/phase4_exit_gate_report.json`
- reward 设计：`research-proposal/最终研究方案.md` §6
- supplement 决策：`docs/experiment-notes/001-simulator-sft-supplement-gap.md`
- Phase 4 eval 复盘（结果+归因+结论）：`docs/experiment-notes/006-phase4-simulator-eval-results-and-conclusions.md`
- Phase 6 监控占位：`phase6/MONITORING.md`
