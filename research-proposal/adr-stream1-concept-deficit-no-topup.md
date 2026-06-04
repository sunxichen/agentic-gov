# ADR: Stream① Concept Deficit 分析 — 不执行 Top-up

> 日期：2026-05-30
> 状态：Accepted
> 上下文：T7 回扫完成后，评估 Stream① 的 decision concept 分布是否需要补齐

---

## 背景

Stream① 经 frozen_v2 回扫后从 4110 条缩减到 3996 条（drop 114, 2.8%）。回扫前已存在的 concept 欠配问题在回扫后更加明显。本 ADR 记录是否执行 targeted top-up 的决策。

## 当前 Concept 分布（回扫后）

### 严重欠配（❌ 级别）

| Concept | 含义 | 剩余/目标 | 缺口 | task_type |
|---|---|---|---|---|
| DC-15 | loan_info 先于 prepayment（precondition 链） | 74/200 | 126 | loan_repayment_query |
| DC-14 | contract 先于 purchase submit（precondition 链） | 110/200 | 90 | withdrawal_for_purchase |
| DC-27 | 告知所需材料（购房） | 74/150 | 76 | withdrawal_for_purchase |
| DC-06 | 查询转申请的分支决策 | 83/150 | 67 | loan_repayment_query |
| DC-09 | 接收 late-reveal | 83/150 | 67 | 跨 task_type |

### 中度欠配（⚠️ 级别，deficit < 40）

DC-04, DC-05, DC-07, DC-08, DC-10, DC-11, DC-13, DC-16, DC-17, DC-18, DC-19, DC-20, DC-22, DC-24, DC-25, DC-28 — 共 16 个 concept，单个缺口 1-33 条。

### 达标（✅）

DC-01, DC-02, DC-03, DC-12, DC-21, DC-23, DC-26, DC-29, DC-30 — 9 个 concept。

## Task Type 分布（回扫后）

| task_type | 数量 | 占比 |
|---|---|---|
| withdrawal_for_rent | 1935 | 48.4% |
| loan_repayment_query | 1099 | 27.5% |
| withdrawal_for_purchase | 548 | 13.7% |
| account_balance_query | 414 | 10.4% |

## 决策：不执行 Top-up

### 理由

1. **欠配是合成阶段遗留问题，非回扫造成**。回扫只让 DC-14 多掉 41 条、DC-27 多掉 31 条。DC-15（最大缺口 126）在回扫前就只有 74 条，回扫未影响它。

2. **Precondition 链的学习不完全依赖 SFT 样本量**。DC-14/DC-15 的核心训练信号是"调错顺序 → sandbox 返回 PRECONDITION_NOT_MET → 学会正确顺序"。这个信号在 RL rollout 中天然存在（Agent 每次调错都会收到 error feedback），不需要 SFT 阶段提供 200 条完美示范。SFT 的作用是"打底"——让 Agent 知道大致的正确路径，RL 负责精细化。

3. **Disclosure 类 concept（DC-27）由 R_disclosure reward 持续强化**。RL 阶段每个 Finish rollout 都会计算 R_disclosure，Agent 会因为漏说材料而被惩罚。SFT 不需要完美覆盖。

4. **分支决策（DC-06）有间接覆盖**。DC-06 的场景是"查询后决定还款"，这个决策模式在 DC-20/DC-21/DC-22（贷款相关 concept）中也有体现。83 条 + 间接覆盖足够 SFT 打底。

5. **Top-up 的时间成本不划算**。补 283 条需要：重新跑合成 pipeline → verifier 过滤 → LLM labeling → human review → 回扫验证。预计 1-2 天。而 RL 阶段的 rollout 会在数小时内产生数千条这些 concept 的训练信号。

6. **没有任何 concept 被"清零"**。最低的 DC-15 仍有 74 条，足够 SFT 学到"先查贷款信息再操作"的基本模式。

### 风险

- **DC-15 (74/200)**：如果 SFT 后 Agent 在 loan_repayment_query 上的 precondition 遵守率显著低于其他 task_type，说明 74 条不够。此时应在 Phase 3 SFT eval 中检测，并考虑在 RL 前补一轮 targeted synthesis。
- **withdrawal_for_purchase 整体偏少 (548/4110 = 13.7%)**：RL 均匀采样 task_type 时，purchase 的 rollout 量不会受 SFT 数据量影响。但如果 SFT 后 Agent 在 purchase 上的 baseline 明显差于其他 task_type，需要关注。

### 监控指标（Phase 3 SFT eval 时检查）

- 按 task_type 分组的 strict success rate：如果 withdrawal_for_purchase 比其他低 >15pp，触发 top-up
- 按 concept 分组的 R_disclosure：如果 DC-27 的 disclosure hit rate < 70%，触发 top-up
- Precondition violation rate：如果 DC-14/DC-15 对应的 PRECONDITION_NOT_MET 率 > 30%，触发 top-up

## 替代方案（已排除）

| 方案 | 排除理由 |
|---|---|
| 补全部 734 条 deficit | 时间成本过高（3-5 天），且大部分 concept 的 deficit 很小 |
| 只补 DC-15 (+126) | 可行但非必要；74 条 SFT + RL error feedback 应该够用 |
| 降低 concept 目标配额 | 不改研究计划文档，保留目标作为"理想值"，接受实际偏差 |

## 结论

接受 3996 条 Stream① 进入 Phase 3 SFT。在 Phase 3 eval 阶段按上述监控指标检查，如果发现特定 task_type/concept 的 baseline 显著偏低，再做 targeted top-up。
