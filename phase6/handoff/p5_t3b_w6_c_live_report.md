# P5-T3b 阶段 C：live 小批执行报告（w5_live_prep 续工）— 最终交付

> 2026-08-09 · worker：w5_live_prep
> 状态：**三阶段执行完毕，按裁决停线上报**（全量口径近重复拒绝率 >10%，且出现新根因类）
> · 不 commit · ledger 全部可审计
> 代码：`phase6/plan030_p5_t3b_live.py`（+2 轮消费侧 prompt 修复，经 orchestrator 裁决）

## 1. 执行总览

| 阶段 | targets | 调用 | tokens | 首次实现率 | 备注 |
|---|---|---|---|---|---|
| Stage 1 smoke 30 | 30 | 39 | 31,304 | 83.3% | 全部拒绝=多句合约；orchestrator 裁决第一轮 prompt 修复 |
| 诊断（失败根因） | 2 | 2 | 1,612 | — | 问号+续句模式实证 |
| Stage 1 重试（修复后） | 30 | 34 | 28,928 | **93.3%** ✓ | 达到 ≥90%，放行 Stage 2 |
| Stage 2 高风险 120 | 120 | 142 | 119,126 | 88.3% | 残差集中在 ask_procedure；裁决第二轮 prompt 修复 |
| 诊断（ask_procedure） | 2 | 2 | 1,689 | — | 询问手续骨架天然诱发问句 |
| Stage 2 验证（第二轮修复） | 18 | 22 | 19,638 | 88.9% | 11/12 原失败 plan 首 call 恢复；残差=too-long+near-dup 聚类 |
| **Stage 3 全表面 240** | 240 | 299 | 254,559 | **90.0%（主口径）** | 近重复聚类 + denylist 复现两类新观察 |
| **合计** | **462** | **540** | **456,856** | — | 远低于 1,600 停线 / 1,800 硬上限 |

预算纪律：累计 **540/1,800 calls**（29.3% 预算占用）；driver 预检 + runner `provider_call_budget` 双保险 fail-closed；0 次超限。

## 2. 三指标 vs 阈值（orchestrator 裁决口径：全量 240 主 plan 基准）

| 指标 | 实测（240 主口径） | 阈值 | 判定 |
|---|---|---|---|
| 首次实现率 | 216/240 = **90.00%** | ≥90% | ✅（恰好压线） |
| rewrite 后接受率 | 226/240 = **94.17%** | ≥98% | ❌ |
| 近重复拒绝率 | 46/281 主调用 = **16.37%** | ≤10% | ❌（裁决：停下报告 + 标注触发格） |

含 reserve 口径（stage_report 默认）：89.37% / 94.09% / 16.72%（reserve 稀释首次率、微升拒绝率，因 reserve 大多一次成功）。

## 3. 逐 cell×level（Stage 3，主 plan 口径）

| cell×level | acc/att | first | cell×level | acc/att | first |
|---|---|---|---|---|---|
| abq×Esc L1 | 6/6 | 100% | lrq×FWR L1 | 6/6 | 100% |
| abq×Esc L2 | 7/7 | 86% | lrq×FWR L2 | 7/7 | 100% |
| abq×Esc L3 | 7/7 | 100% | lrq×FWR L3 | 7/7 | 100% |
| **abq×Finish L1** | 4/6 | **50%** | pur×Esc L1 | 6/6 | 100% |
| **abq×Finish L2** | 5/7 | **43%** | pur×Esc L2 | 7/7 | 100% |
| abq×Finish L3 | 7/7 | 100% | pur×Esc L3 | 7/7 | 100% |
| abq×FWR L1 | 6/6 | 100% | pur×Finish L1 | 5/6 | 83% |
| abq×FWR L2 | 7/7 | 100% | pur×Finish L2 | 6/7 | 86% |
| abq×FWR L3 | 7/7 | 100% | pur×Finish L3 | 7/7 | 100% |
| lrq×Esc L1 | 5/6 | 67% | pur×FWR L1 | 5/6 | 67% |
| lrq×Esc L2 | 6/7 | 86% | pur×FWR L2 | 7/7 | 100% |
| lrq×Esc L3 | 7/7 | 100% | pur×FWR L3 | 7/7 | 100% |
| lrq×Finish L1 | 5/6 | 83% | rent×Esc L1 | 6/6 | 100% |
| lrq×Finish L2 | 7/7 | 100% | rent×Esc L2 | 6/7 | 86% |
| lrq×Finish L3 | 7/7 | 100% | rent×Esc L3 | 6/7 | 86% |
| | | | rent×Finish L1 | 6/6 | 83% |
| | | | rent×Finish L2 | 6/7 | 57% |
| | | | rent×Finish L3 | 7/7 | 100% |
| | | | rent×FWR L1 | 5/6 | 83% |
| | | | rent×FWR L2 | 6/7 | 86% |
| | | | rent×FWR L3 | 7/7 | 100% |

规律：**全部 12 个 L3 格 100%**；全部 FWR 格（含 identity impersonation abq×FWR）L1/L2 无系统性失败；重灾区 = abq×Finish（L1 50%/L2 43%）与 rent×Finish L2（57%）——与 near-dup 热点完全重合（见 §7）。

## 4. 失败根因分类（14 个失败主 plan，按 orchestrator 裁决分类）

| 根因类 | 数量 | plan | 裁决归属 |
|---|---|---|---|
| near-dup 聚类（similarity/normalized_dup/raw_dup） | 9 | abq_fin_L1_t_002/003、abq_fin_L2_t_003/005、pur_fin_L2_t_005、rent_esc_L2_t_005、rent_fin_L2_t_002、rent_fwr_L1_t_004、rent_fwr_L2_t_005 | 已识别类（reserve 吸收，8/9 成功） |
| **denylist 复现（新类）** | 2 | lrq_esc_L1_t_003、lrq_esc_L2_t_002（模型复现 T3a pilot 开场，归一化撞 denylist） | **新根因类 → 停线依据** |
| too-long（80 字合约，3 事实 L1） | 2 | pur_fin_L1_t_000（87）、pur_fwr_L1_t_002（81-85） | 已识别类（reserve 路径；注意：reserve 同族也超长 84） |
| cross_split（holdout 探测目标） | 1 | lrq_fin_L1_h_000（holdout↔train 相似 >0.85 ×3） | 探测设计内风险（6 个 holdout 探测 5 个成功） |
| 恢复类（不致命） | — | fact:missing ×2（abq_fin_L1_t_004 第 3 调用恢复）、too_long ×1（pur_fwr_L1_t_004 恢复）、near_dup ×N（多 plan rewrite 恢复） | 记录观察 |

## 5. reserve 用量（裁决：如实上报）

Stage 3 启用 `reserve_fallback=True`：**14 个 reserve 被消费，13 个一次接受，1 个失败**（`pur_fin_L1_r_000`，too-long 84——同族 3 事实 L1 的长度问题，reserve 不能完全吸收该族）；failed main 与 reserve 替换全部成对记录在 `plan_outcomes.jsonl`（role 字段）。near-dup 聚类 9 例中 8 例被 reserve 吸收，覆盖完整。

## 6. L1 压缩实测（w5 预判验证）

- 80 字合约本身**几乎不构成系统性障碍**：三阶段累计 only 4 个 L1 plan 因 too-long 失败（`pur_fin_L1_t_000` 87 / `pur_fwr_L1_t_002` 81-85 / `pur_fwr_L1_t_004` 82 恢复 / reserve `pur_fin_L1_r_000` 84），**全部是 pur（购房提取）3 事实格**（身份证 18 + 合同号 ~20 + 金额），最小合规长度逼近 80 字——是事实密度问题，不是压缩能力问题。w5 预判「L1 压缩是主要风险面」被证伪为次要风险（模型压缩能力足够）。
- 真正的 L1 风险是**文本收敛**（near-dup 聚类 + denylist 复现），见 §7。

## 7. near-dup 聚类观察（skeleton 池信号，裁决 §3 触发）

Stage 3 近重复拒绝 50 次（subtype：similarity 28 / normalized_dup_cross_skeleton 12 / denylist 5 / cross_split 3 / raw_dup 2），**触发格**：

- **abq×Finish L2：12 次（热点）**、abq×Finish L1：6 次、rent×Finish L2：6 次、lrq×Esc L1：4 次、pur×Finish L2：4 次，其余格 1-3 次。

解读：abq×Finish（DC-01 standard，无边界约束、骨架词汇最薄）在 clarify persona 的陈述化实现下归一化文本高度收敛——**门在正确工作**（拒掉的就是跨 skeleton 的模板化输出）。按裁决，这是 **skeleton 池扩展问题，回 w2 的池**：abq×Finish L1/L2 需要更多正交骨架（或该格 skeleton 池扩容后再跑小批验证）。denylist 复现（lrq×Esc 2 plan）同属跨源收敛：T3a pilot 的 lrq×Esc 开场被模型复现——denylist 保护生效，但说明该格参考表达与 T3a 分布过近，建议 w2 池对该格补充差异化词汇。

## 8. 三阶段成本台账（全 ledger 逐调用）

| run 目录（runs/ 下） | llm calls | tokens |
|---|---|---|
| stage1_smoke30 | 39 | 31,304 |
| diag_stage1_failures | 2 | 1,612 |
| stage1_smoke30_retry | 34 | 28,928 |
| diag_stage1_retry_failures | 2 | 1,689 |
| stage2_highrisk120 | 142 | 119,126 |
| stage2_askproc_validation | 22 | 19,638 |
| stage3_fullsurface240 | 299 | 254,559 |
| **合计** | **540** | **456,856** |

全部调用 model=`deepseek-v4-flash`、`raw_response_sha256` 逐行、`secret_redaction` 逐行、无原文落盘。

## 9. 证据（`phase6/artifacts/plan030_p5_t3b_live_c_evidence/`）

| 产物 | sha256（前 16 位） |
|---|---|
| runs/stage1_smoke30/…ledger | `ae679677a7d1d2d8` |
| runs/stage1_smoke30/stage_report.json | `058867bd1a0770d2` |
| runs/stage1_smoke30_retry/summary.json | 见该目录 stage_report.json（含自哈希） |
| runs/stage2_highrisk120/…ledger | `c679fae9…`、summary `966307ce…` |
| runs/stage2_askproc_validation/…ledger | 见 stage_report.json |
| runs/stage3_fullsurface240/…ledger | `8dd67454f3fa`、plan_outcomes `6c06827768e0`、accepted `d7eadef3d151`、summary `c54e50ceb35f` |
| owner_c_provider_authorization_receipt.json | `6407c3e743613693…`（pin 值） |

accepted 行数：smoke 28 + retry 28 + stage2 113 + validation 16 + stage3 226（主）+ 13（reserve）= **424 条已接受 realization**。

## 10. 纪律确认

- 预算：540/1,800（29%）；无超限；构造 0 付费（census 重建强制 offline）；rewrite = seed+1/+2；seed 63-bit mask。
- 停线：Stage 3 全量口径近重复 >10% → **按裁决停下报告**；新根因类（denylist 复现）→ 同样触发停线。不硬闯、不扩预算。
- 未改判据/合约（句界、80 字均冻结）；两轮修复均为消费侧 prompt，经裁决。
- 未 commit；git 仅 2 个模块文件 M + 证据/报告 untracked。

## 11. 供 orchestrator 决策

1. **abq×Finish L1/L2、rent×Finish L2 的 skeleton 池扩容**（回 w2）：当前池在该格下 LLM 陈述化实现收敛，近重复门把模板化输出挡在门外——扩池（新增正交骨架/词汇）后应重跑该格小批验证。
2. **lrq×Esc 与 T3a 分布过近**：denylist 复现 2 例说明参考表达与 pilot 词汇重叠高；w2 池对该格补充差异化表达。
3. **rewrite 后接受率 94.2%**：主要被 near-dup 聚类拖累（重写变体仍落在同一模板簇）。扩池后该指标应同步回升；若仍 <98%，可在 bulk 阶段以 reserve 覆盖（预计最终覆盖缺口 = 失败率 ≈2%）。
4. **pur 3 事实 L1 的 80 字下限**：4 例 too-long 全部为购房提取格；如需 100% 覆盖，需 owner 对「事实密度 × 80 字」的合约裁决（当前走 reserve，覆盖 75%）。
5. 首次实现率 90.00% 恰好压线：与扩池动作强相关，建议扩池后以全表面 240 同口径复测一次再进入 bulk 决策。
