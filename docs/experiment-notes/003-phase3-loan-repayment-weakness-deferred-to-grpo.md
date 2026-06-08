# Experiment Note 003: Phase 3 Exit Gate 通过，但 loan_repayment 场景终态判断全面失效 — 延至 Phase 6 GRPO 修复

> 日期：2026-06-04
> 阶段：Phase 3 Agent SFT eval (checkpoint-720)
> 状态：已确认，不回退；记录 Phase 6 前置动作

---

## 发现

Phase 3 exit gate 通过（`passed: true`），但 L3 scripted replay 按 task_type 分桶后暴露一个显著弱项：

| task_type | strict_success_rate | hard_violation_rate | n_evaluated |
|---|---|---|---|
| account_balance_query | 87.1% | 0.0% | 31 |
| withdrawal_for_rent | 85.0% | 0.0% | 60 |
| withdrawal_for_purchase | 41.2% | 0.0% | 34 |
| **loan_repayment_query** | **16.1%** | **22.6%** | 31 |

同时 exit gate 产出 1 个 warning：`persona_subgroup non_vulnerable strict_success_rate drift >10pp`。

## 根因分析

loan_repayment 的 31 个 eval 样本按 expected_terminal_action 拆解：

**expected=Finish (18 条)**：成功 3/18 = 16.7%
- terminated_by: Escalate ×7, divergent ×3, hard_violation ×3, Finish ×5
- 主要失败模式：7 次错误 Escalate（该办完却转人工了）

**expected=Escalate (13 条)**：成功 2/13 = 15.4%
- terminated_by: divergent ×7, hard_violation ×4, Escalate ×2
- 主要失败模式：大量 divergent + hard_violation

**结论**：模型在贷款还款场景中两个方向都判断不了——该 Finish 时 Escalate，该 Escalate 时也不知道怎么办。不是单纯不会升级，是对整个业务流程的决策边界没学会。

## 排除数据不足

训练集中 loan_repayment 样本量充足：

| 来源 | 总量 | Finish | Escalate |
|---|---|---|---|
| agent_sft_main | 946 | 586 | 360 |
| agent_sft_contrast_pairs | 108 | — | — |
| agent_sft_adversarial | 37 | — | — |

946 条主训练数据 + 360 条 Escalate 示范，不存在样本太少学不会的问题。

## 为什么不回退诊断

1. **场景本身复杂度高**。贷款还款涉及条件槽 `prepayment_amount`（看意图再决定要不要问），是研究方案 §3 明确指出的最难决策类型。SFT 靠模仿学习天然不擅长条件分支。
2. **这正是 GRPO 的设计目标**。R_escalate + R_complete 的组合信号在 Phase 6 中用于精确奖励正确的终态选择。当前 ~15% 的成功率意味着模型偶尔能做对，GRPO group 内有对比信号。
3. **回退修数据的 ROI 低**。就算发现训练数据中 Escalate 边界表述不够清晰，解法是回 Phase 2 重新合成——代价远大于让 GRPO 修复。

## persona_subgroup drift warning

| subgroup | strict_success_rate | hard_violation_rate | n |
|---|---|---|---|
| vulnerable | 80.0% | 5.0% | 40 |
| non_vulnerable | 56.0% | 4.3% | 116 |
| **drift** | **24pp** | — | — |

vulnerable 用户对话模式更简单配合，模型容易成功；non_vulnerable 表达更复杂，更容易走出 scripted replay 的 divergent 路径。这不是歧视问题（vulnerable 不比别人差），但 non_vulnerable 的低成功率主要被 loan_repayment 拖下来——是同一个根因的不同切面。

## Phase 6 前置动作（TODO）

进入 Phase 6 GRPO 训练时，对 loan_repayment 场景需要：

1. **提高采样权重**（建议 2×），确保该 task_type 在 rollout batch 中有足够比例
2. **监控 hard_violation_rate 下降曲线**，如果 GRPO 500 step 后仍无改善，再考虑数据侧干预
3. **分层采样 persona_subgroup**，防止 GRPO 偏向"对 vulnerable 友好"的策略（因为 vulnerable 更容易拿高 reward）
4. **挂载 simulator 泄漏率监控旁路**（已建好待接入，见 Note 005 / `phase6/MONITORING.md` §1）

## 决定

不回退 Phase 3，不做专项诊断。继续推进 Phase 4 Simulator SFT。
loan_repayment 的终态判断问题留给 Phase 6 GRPO + R_escalate reward 解决。

## 触发回退的条件

如果 Phase 6 GRPO 训练 1000 step 后 loan_repayment 的 hard_violation_rate 仍 > 15%，
重新评估是否需要回 Phase 2 对该场景补充更清晰的 Escalate 边界示范数据。

## 补记（2026-06-07）：与 top-up 治理的回连

本 note 当时记了 loan 弱项并决定延至 GRPO，但**没有回连 `adr-stream1-concept-deficit-no-topup.md` 的三个 Phase 3 top-up 触发器**。补检发现：触发器 1（withdrawal_for_purchase 比其他低 >15pp）**已命中**，触发器 2/3 因 reward 管线未建无法在 Phase 3 评估。另：本 note 用的 scripted_replay 会压低分支场景分数（loan/purchase），top-up 决策应改用 Phase 5 自由 rollout 的 **pass@k + hard-violation/format 地板**作为 RL-readiness 判据，而非 pass@1。完整记录见 `adr-stream1-concept-deficit-no-topup.md` Addendum（2026-06-07）与 `research-proposal/phase5-reward-pipeline.md` §7。

## 相关文件

- eval 报告：`phase3/eval_result/agent_sft/checkpoint-720/`
- 研究方案 reward 设计：`research-proposal/最终研究方案.md` §reward（R_escalate 定义）
- Phase 3 实现计划 exit gate：`research-proposal/phase3-engineering-implementation-plan.md` §8.4
- top-up 治理回连：`research-proposal/adr-stream1-concept-deficit-no-topup.md` Addendum（2026-06-07）
