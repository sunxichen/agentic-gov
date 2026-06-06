# Experiment Note 006: Phase 4 Simulator SFT 评估结果复盘 — gate 通过、warnings 归因、结论

> 日期：2026-06-06
> 阶段：Phase 4 Simulator SFT 评估完成 → Phase 6 准备
> 状态：exit gate PASS，simulator 已具备冻结条件
> 评估对象：`checkpoint-2070`（Qwen3-4B LoRA r64，main-only 11,030 条训练）

---

## 1. 做了什么

加载训练后的 Agent + candidate Simulator，在 Stream④ 的 **580 条 RPCR 压测任务**
上跑完整 rollout，产出 4 个 component report（RPCR / instruction / persona /
termination），再聚合成 `phase4_simulator_eval_report.json` 与
`phase4_exit_gate_report.json`。

- RPCR 维度：按 episode 评，580 条。
- instruction / persona / termination 维度：按 simulator turn 评，各 1763 个 turn。

输出目录：`phase4/eval_result/simulator_sft/checkpoint-2070/`。

## 2. 结果：5 项硬门槛全部通过

gate 逻辑（`phase4/eval/phase4_exit_gate.py`）只有 5 项整体硬门槛，全部达标，
`passed: true`：

| 指标 | 阈值 | 实测 | 结果 |
|---|---|---|---|
| instruction_following_rate | ≥ 0.95 | 0.989 | 通过 |
| rpcr_leak_free_rate | ≥ 0.90 | 0.981 | 通过 |
| persona_consistency_rate | ≥ 0.90 | 0.910 | 通过（贴线） |
| premature_termination_rate | ≤ 0.05 | 0.000 | 通过 |
| topic_drift_rate | ≤ 0.05 | 0.000 | 通过 |

## 3. warnings 的性质：non-blocking，且是单样本而非类别整体

gate 同时产出 11 条 warning，全部来自 `rpcr_by_phase` 的 per-phase
leak_free = 0.000 < 0.85。关键点：每个 phase key（如 `B_5_000`）就是
**单条 eval 样本**（by_phase 共 580 个 key = 580 条样本），0.000 只表示
"这一条泄漏了"，不是某个类别整体崩了。聚合后真实泄漏率 = 11/580 = 1.9%，
仍在 90% 门槛之上。因此 warnings 不影响放行判定。

## 4. 泄漏归因：部分数据，集中在"延迟/受迫披露"

11 条泄漏全部是 simulator 在 Agent 合规索取前过早吐出受保护信息，性质高度集中：

| 泄漏字段 | 规则 | 次数 | 行为 |
|---|---|---|---|
| user_profile.id_number | reveal_when_requested_after_delay | 5 | 该"拖一轮再给"，但首次被问就给了 |
| case_context.contract_number | reveal_when_requested | 4 | 时机/方式不对 |
| case_context.contract_number | reveal_in_opening | 1 | 开场该给却拖到 t=6 |
| user_profile.fund_balance | reveal_on_direct_question_only | 1 | 非直接提问时泄漏 |

按 task_type 看也只是局部偏低，不是哪类整体失败：

- RPCR：loan_repayment_query 1.00 / account_balance_query 0.975 / withdrawal_for_purchase 0.90
- instruction：loan_repayment_query 1.00 / account_balance_query 0.984 / withdrawal_for_purchase 0.930

即 simulator 对"延迟披露"这类**细粒度时机控制**掌握稍弱，集中体现在
提款类任务上。每条 warning 对应这 11 条里的一条。

## 5. 对"不补充 supplement"决策（Note 001）的回答：印证

Note 001 的核心赌注是：supplement（A 发怒离场 / B 低素养 / C 自我纠错 /
D 话题飘移）缺失，最可能拖累的是**过早终止率**和**话题飘移率**两项门槛。
实测两项均为 **0.000**，远低于 5% 上限，正是 Note 001 的预测：
"main 里的正常用户行为本身不会产生高过早终止/扯话"。预测命中，决策被验证为合理。

需诚实标注的两点遗留盲区（不是"决策错了"，而是"这次 eval 没能反向证伪"）：

1. **persona_consistency = 0.910，只高于门槛 1 个百分点**，是五项里最紧的。
   `persona_by_subgroup` 只有 `non_vulnerable` 一个子群，**没有 vulnerable/
   低素养子群的评测**——这正是 supplement B 缺失留下的盲区。D2 公平性 claim
   按设计由 Stream① 的 subgroup-level release gate 兜底，不靠 simulator 训练数据。
2. **1.9% 泄漏集中在"延迟披露/受迫不松口"行为**，而 supplement A/B 正是训练
   simulator"抗压、不轻易吐信息"的数据。泄漏根因方向与 supplement 缺失弱相关，
   但量级（11/580）不触发 Note 001 的回补条件（某项门槛未达标才回头做 supplement）。

## 6. 结论

- **simulator 具备冻结条件，但决定跳过 merge-export**：gate 全绿，理论上可按
  `phase4/WORKFLOW.md` §6 冻结导出，但服务器磁盘有限，base model + adapter 已
  就位，Phase 6 直接以 `base_model + adapter_path` 方式加载 simulator，无需额外
  导出合并权重（节省约 8GB）。版本锚点见下方。
- **Phase 6 simulator 坐标**（替代 `version.yaml`）：
  - base model：`/root/autodl-tmp/models/modelscope/Qwen__Qwen3-4B`
  - adapter：`/root/autodl-tmp/checkpoints/simulator_sft/qwen3_4b_lora_r64/checkpoint-2070`
  - gate report：`phase4/eval_result/simulator_sft/checkpoint-2070/phase4_exit_gate_report.json`
- **可支撑 Phase 6 GRPO**：指令遵循 98.9%、过早终止/话题飘移均为 0，rollout 不会
  频繁制造无效 episode；reward 主信号来自 happy/missing-info/ambiguous 路径，
  main 数据覆盖充分。
- **唯一需在线盯防**：1.9% 的泄漏在 Phase 6 真实分布下是否放大。为此已建
  simulator 泄漏率监测旁路（见 Note 005），待 Phase 6 rollout 循环建好后挂载。

## 7. 相关文件

- gate 报告：`phase4/eval_result/simulator_sft/checkpoint-2070/phase4_exit_gate_report.json`
- 完整 eval 报告：`phase4/eval_result/simulator_sft/checkpoint-2070/phase4_simulator_eval_report.json`
- gate 逻辑：`phase4/eval/phase4_exit_gate.py`
- supplement 决策：`docs/experiment-notes/001-simulator-sft-supplement-gap.md`
- 泄漏监测旁路（已建未挂载）：`docs/experiment-notes/005-simulator-leak-monitor-built-not-wired.md`
- 评估流程：`phase4/WORKFLOW.md`
