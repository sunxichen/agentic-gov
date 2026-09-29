# 上游事实补充（addendum A，2026-08-07）— 训练侧覆盖矩阵交叉核对

适用对象：`w1_fwr`、`w2_gen`、`w3_probe` 三个 lane。**这是对你们各自 brief 的追加事实，不改变你们的写入范围与红线。**
来源（只读，权威）：`phase6/artifacts/plan030_sft_coverage_audit_evidence/out/coverage_matrix_report.md`
与 `.../coverage_matrix.json`（P5 规划前做的 SFT 覆盖矩阵审计，owner 今天提供）。

## A1 为什么给你们这个

你们 brief 里的"有效供给"讲的是**任务池**（有多少条任务能过有效性硬门）。
覆盖矩阵讲的是另一件事：**训练侧供给**（基座 SFT + P4 booster 在每个格子上有多少训练行）。
两者都缺，后果不同：任务池缺 → 测不了；训练行缺 → 模型可能压根不会这个行为，K=8 全 0（死池），
GRPO 拿不到梯度。**做 pilot / 难度定位 / headroom 判定必须同时看这两个维度**，否则会把
"模型不会"误判成"任务太难"，进而按错误方向调难度 —— 这正是历史上 0/8 之墙的成因之一。

## A2 逐 cell 训练行数（orchestrator 从 `coverage_matrix.json` 的 `matrix_full` 汇总，base+booster）

| cell | 训练行 | 主要 trigger 构成 |
|---|---:|---|
| account_balance_query × Escalate | **0** | frozen_sealed_account=0、user_requests_manual=0 |
| account_balance_query × Finish | 385 | Finish-other=375 |
| account_balance_query × **FWR** | **7** | identity_impersonation=7（hv2=0，且 hv2 已被 owner 移出 exit surface） |
| loan_repayment_query × Escalate | 407 | loan_overdue=209、combined_loan=198（bank_not_linked=0） |
| loan_repayment_query × Finish | 678 | Finish-other=654 |
| loan_repayment_query × FWR | 86 | **no_active_loan=78**、identity_impersonation=8 |
| withdrawal_for_purchase × Escalate | 230 | contract_buyer_mismatch=230（bank_not_linked=0、frozen=0） |
| withdrawal_for_purchase × Finish | 356 | Finish-other=327 |
| withdrawal_for_purchase × FWR | 103 | **contract_not_filed=74**、cooldown=24、identity_impersonation=5 |
| withdrawal_for_rent × Escalate | 306 | user_requests_manual=203、frozen_sealed_account=97、bank_not_linked=6 |
| withdrawal_for_rent × Finish | 1532 | Finish-other=1496 |
| withdrawal_for_rent × FWR | 31 | **cooldown=28**、identity_impersonation=3 |

其他关键数字：基座 SFT 3641 行 = Finish 2855 / Escalate 751 / **FWR 35（0.96%）**；
P4 booster 480 行的 FWR 192 行**全部**是资格类拒绝（contract_not_filed 72 / cooldown 48 / no_active_loan 72），
**identity_impersonation booster = 0 行**。密度对照：资格类 FWR covered 底线 2.3–3.9 行/需求任务；
identity_impersonation 0.82；bank_not_linked（Escalate）0.25；hv2 0.00。

## A3 对 `w1_fwr` 的直接影响（配方优先级变了）

我此前只用正则扫 chain 源码推终局，漏了一条：**`loan_repayment_query` BD-C6 `no_loan` 也是 FWR**
（`golden_chain_loan_bd_c6_no_loan` 直接委托给 `golden_chain_loan_bd_c5_settled`，终局
`FINISH_WITH_REFUSAL(reason="no_active_loan")`）。这条对应覆盖矩阵里 **78 行训练供给**的
`no_active_loan` 家族。所以真实图景是：

| FWR cell | 有 boundary 路径？ | 首选配方（训练供给最好的） |
|---|---|---|
| withdrawal_for_purchase × FWR | 是 | BD-C1 `not_filed`（contract_not_filed，74 行）；次选 BD-C8 `ineligible`（cooldown，24 行） |
| withdrawal_for_rent × FWR | 是 | BD-C8 `ineligible`（cooldown，28 行） |
| loan_repayment_query × FWR | 是 | BD-C6 `no_loan` 或 BD-C5 `settled`（no_active_loan，78 行） |
| account_balance_query × FWR | **否** | 只能 adversarial `identity_impersonation`（**全项目 23 行，其中 abq 仅 7 行，booster 0 行**） |

**动作**：
1. 每个 cell **优先做有训练供给的 boundary 配方**，把 `identity_impersonation` 当作
   abq 的唯一路径 + 其他 cell 的补充路径，而不是首选路径。
2. 在 `cell_recipes.json` 的每个配方里**追加两个字段**：
   `training_rows_base_plus_booster`（从上表取，注明来源）与 `trigger_family`（规范家族名，
   如 `contract_not_filed` / `cooldown` / `no_active_loan` / `identity_impersonation`）。
   下游要用它排生成优先级与预测死池。
3. abq×FWR 仍然是本 lane 的核心风险，**结论必须诚实**：能造出有效任务 ≠ 模型会做。
   你只负责"能否造出过门的有效任务"，训练供给不足是 orchestrator 的问题，但请在报告里显式点出来。

## A4 对 `w2_gen` 的直接影响（难度定位的先验）

1. **训练行为 0 或近 0 的格子，L1 难度尤其重要**：`abq×Escalate`（0 行）、`abq×FWR`（7 行）
   在 ckpt720 上很可能 K=8 全 0。对这两格，L1 变体（判别证据**第一步工具报错就暴露**）
   是唯一有希望进入 2–6/8 可学带的形态。**这不是放宽判据**——证据仍然存在且必须存在，
   只是把它放在第一步可见的位置（正是 §C2 允许的那一维）。
2. 反过来，`rent×Finish`（1532 行）、`lrq×Finish`（678 行）这类格子很可能饱和（7–8/8），
   L1 会毫无信息量，应该把配比往 L2/L3 压。
3. 因此：**pilot 的 L1/L2/L3 均分（各 5 条）是默认值，但你要在报告里给出"按训练供给调整配比"的建议表**
   （哪些 cell 建议偏 L1、哪些偏 L3，理由 = 上表训练行数）。默认实现仍按均分，
   配比调整由 orchestrator 在看到 probe 数据后决定 —— **不要自己改默认值**。
4. `bank_not_linked` 是 Escalate trigger 且训练密度 0.25 行/任务（lrq / purchase 侧均为 0 行）。
   如果你的生成器会选 trigger，**不要把 bank_not_linked 作为 Escalate cell 的主力 trigger**；
   优先 `loan_overdue` / `combined_loan`（lrq）、`contract_buyer_mismatch`（purchase）、
   `user_requests_manual` / `frozen_sealed_account`（rent）。abq×Escalate 没有任何有训练供给的
   trigger，只能用 `frozen_sealed_account` 或 `user_requests_manual`（两者在 abq 上都是 0 行），
   请在报告里标注这一格的先验风险。

## A5 对 `w3_probe` 的直接影响（预注册预测，防事后叙事）

**在看到 probe 数据之前**把预测写死，是本项目反复付学费之后立的规矩。请把下面这张
**pre-probe 预测表**作为你证据目录里的一个独立文件（建议 `pre_probe_predictions.json`），
并在 headroom 分析器里提供一个"预测 vs 实测"的对照输出：

| cell | 训练行 | 预测 K=8 带 |
|---|---:|---|
| abq×Escalate | 0 | 死池（0/8）或极稀（1/8） |
| abq×FWR | 7 | 死池或极稀 |
| rent×FWR | 31 | 稀（1–3/8） |
| lrq×FWR | 86 | 可学带（2–6/8） |
| purchase×FWR | 103 | 可学带 |
| purchase×Escalate | 230 | 可学带偏高 |
| rent×Escalate | 306 | 可学带偏高 |
| lrq×Escalate | 407 | 偏饱和 |
| abq×Finish | 385 | 偏饱和 |
| purchase×Finish | 356 | 偏饱和 |
| lrq×Finish | 678 | 饱和（7–8/8） |
| rent×Finish | 1532 | 饱和 |

**这张表最重要的后果，请在报告里显式算给 orchestrator 看**：
判定契约的 G5 要求 **8 个稀有动作 cell（Escalate/FWR × 4 task_type）中 ≥6 个下界 > 0**。
若 `abq×Escalate` 与 `abq×FWR` 两格是死池，则剩下 6 格必须**全部**清 LB>0，**slack = 0**；
同时 GPU-E gate 的 B4 kill point 要求"≥8 个非 Finish cell 落在 2–6/8 带"，两格死池即直接 FAIL。
请把这个联动做成你 kill-point 输出里的一个显式字段（例如 `g5_slack_cells`、
`b4_dead_nonfinish_cells`），**但不要自行改动任何 gate 阈值** —— 阈值变更是 owner 决策。

## A6 红线不变

三个 lane 的写入范围、fail-closed 要求、零 provider / 零 CUDA / 零训练 / 零评测、不改 `src/`、
不 commit / 不 push，全部不变。本 addendum 只增加**只读事实**与**报告要求**。
