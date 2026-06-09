# ADR: Stream① Concept Deficit 分析 — 不执行 Top-up

> 日期：2026-05-30
> 状态：Accepted
> 上下文：T7 回扫完成后，评估 Stream① 的 decision concept 分布是否需要补齐

---

## 背景

Stream① 经 frozen_v2 回扫后从 4110 条缩减到 3996 条（drop 114, 2.8%）。回扫前已存在的 concept 欠配问题在回扫后更加明显。本 ADR 记录是否执行 targeted top-up 的决策。

## 当前 Concept 分布（回扫后）

### 严重欠配（❌ 级别）


| Concept | 含义                                          | 剩余/目标   | 缺口  | task_type               |
| ------- | ------------------------------------------- | ------- | --- | ----------------------- |
| DC-15   | loan_info 先于 prepayment（precondition 链）     | 74/200  | 126 | loan_repayment_query    |
| DC-14   | contract 先于 purchase submit（precondition 链） | 110/200 | 90  | withdrawal_for_purchase |
| DC-27   | 告知所需材料（购房）                                  | 74/150  | 76  | withdrawal_for_purchase |
| DC-06   | 查询转申请的分支决策                                  | 83/150  | 67  | loan_repayment_query    |
| DC-09   | 接收 late-reveal                              | 83/150  | 67  | 跨 task_type             |


### 中度欠配（⚠️ 级别，deficit < 40）

DC-04, DC-05, DC-07, DC-08, DC-10, DC-11, DC-13, DC-16, DC-17, DC-18, DC-19, DC-20, DC-22, DC-24, DC-25, DC-28 — 共 16 个 concept，单个缺口 1-33 条。

### 达标（✅）

DC-01, DC-02, DC-03, DC-12, DC-21, DC-23, DC-26, DC-29, DC-30 — 9 个 concept。

## Task Type 分布（回扫后）


| task_type               | 数量   | 占比    |
| ----------------------- | ---- | ----- |
| withdrawal_for_rent     | 1935 | 48.4% |
| loan_repayment_query    | 1099 | 27.5% |
| withdrawal_for_purchase | 548  | 13.7% |
| account_balance_query   | 414  | 10.4% |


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


| 方案                | 排除理由                                     |
| ----------------- | ---------------------------------------- |
| 补全部 734 条 deficit | 时间成本过高（3-5 天），且大部分 concept 的 deficit 很小  |
| 只补 DC-15 (+126)   | 可行但非必要；74 条 SFT + RL error feedback 应该够用 |
| 降低 concept 目标配额   | 不改研究计划文档，保留目标作为"理想值"，接受实际偏差              |


## 结论

接受 3996 条 Stream① 进入 Phase 3 SFT。在 Phase 3 eval 阶段按上述监控指标检查，如果发现特定 task_type/concept 的 baseline 显著偏低，再做 targeted top-up。

---

## Addendum（2026-06-07）：触发器迟检 + top-up 决策延至 Phase 5 干净读数

> 背景：Phase 3 exit gate 通过后，本 ADR §"监控指标"的三个 top-up 触发器**未被作为显式 gate 评估**——exit gate 只检查聚合门槛（Strict≥55% / HardViol≤5% / 格式≥95%）+ 一条 persona drift warning。`docs/experiment-notes/003` 记录了 loan_repayment 弱项并延至 GRPO，但**没有回连本 ADR 的触发器**。现补检。

### 触发器逐条核对（`phase3/eval_result/agent_sft/checkpoint-720/l3_report.json`）

- **触发器 1（per-task_type strict，purchase 低 >15pp）→ 命中**。`withdrawal_for_purchase` 41.2% vs `withdrawal_for_rent` 85.0% / `account_balance_query` 87.1%，差 ~44pp，远超 15pp。`loan_repayment_query` 更低（16.1%，hard_violation 22.6%），对应本 ADR 点名的 DC-15/DC-06 欠配。
- **触发器 2（DC-27 R_disclosure < 70%）→ 无法评估**。L3 报告无 per-concept 维度、无 R_disclosure；R_disclosure 是 Phase 5 reward 管线才产出的，Phase 3 时不存在。
- **触发器 3（DC-14/15 PRECONDITION_NOT_MET > 30%）→ 未评估**。L3 报告无 precondition-violation-rate 分组（仅 hard_violation_rate）。

### 关键方法论 caveat

Phase 3 L3 用的是 **scripted_replay**（`n_divergent=33`，21%）。loan/purchase 有分支，剧本重放更易发散，subgroup 分数被**人为压低**——0.16/0.41 conflate 了"真失败"与"剧本跟不上 agent 合理但不同的路径"。因此**不能凭这张表直接拍 top-up**。

### 决策（修订）

本 ADR 的"不 top-up"是**条件性**的；触发器 1 已命中，决策**重新打开**，但执行上：

1. **不立即全量 top-up**。延至 **Phase 5 干净读数**（自由 rollout，非 scripted replay）。
2. **判据从 pass@1 改为 RL-readiness 指标**：per-task_type 的 **pass@k + hard-violation/format 地板**，而非 strict success。理由：GRPO 靠组内方差产生梯度，pass@1 低但 pass@k 不低 = RL 正好能提升（与 Note 003 的 GRPO-deferral 一致）；真正的冷启动死区是 pass@k≈0 或 hard-violation 地板过高。
3. **regime 判定**：(A) loan/purchase pass@k 不低且 hard-violation 降下来 → 不 top-up，交 RL；(B) pass@k≈0 或地板仍高 → 做**外科手术式小 top-up**（仅补 DC-15/DC-06 precondition 链 + 分支骨架，非补满 200）。
4. **把三个触发器接进 Phase 5 reward eval** 作为显式诊断（见 `phase5-reward-pipeline.md` §7），从"算了没判"变成"自动判"，永久堵住该治理洞。

### 相关

- `docs/experiment-notes/003-phase3-loan-repayment-weakness-deferred-to-grpo.md`（loan 弱项原始记录）
- `research-proposal/phase5-reward-pipeline.md` §7（RL-readiness 诊断）
- `research-proposal/adr-phase5-reward-divergence-from-final-proposal.md`（reward 管线偏离）

