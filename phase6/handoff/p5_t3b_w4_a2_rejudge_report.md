# P5-T3b W4 — T2 pairs adjudicator 版重评（A2，w4_rejudge）报告

- **任务**：P5-T3b Stage A2 — 用 JRA hybrid 链（真 NLI + LLM adjudicator `deepseek-v4-flash`）重算全部 1,152 条 T2 probe atomic pairs 的 disclosure/strict
- **工具**：`phase6/plan030_p5_t2_rejudge.py --adjudicator on --no-reference`（JRA 门：attestation on + JudgeGuard gate 6 fail-closed，`--max-infra-failures` 保持默认 0）
- **输入**：`/tmp/p5t2_pairs/pairs/`（1,152 pairs，只读）；manifest `phase6/data/plan030_p5_t3a_pilot_live_v1/tasks.jsonl`
- **授权**：`phase6/artifacts/plan030_p5_t2_rejudge_evidence_a2/owner_a2_authorization_receipt.json`（PLAN030-P5-T3B-A2-ADJUDICATOR-REJUDGE-AUTHORIZATION；预算硬上限 4,500 calls）
- **执行人**：worker（Stage 1 smoke → orchestrator 验收 → Stage 2 全量）
- **证据**：`phase6/artifacts/plan030_p5_t2_rejudge_evidence_a2/`（attestation.json / canary_results.json / episode_details.jsonl / old_vs_parity_summary.json / runtime_gates.json / adjudicator_cache.json / evidence_self_hash.json；receipt 保留未动）

---

## 1. 成本台账

### 1.1 总览

| 阶段 | 真实 adjudicator 调用 | tokens（prompt / completion / total） | 时长 | 说明 |
|---|---|---|---|---|
| Smoke 轮次 1（配置验证） | 10 | 未记录（无 cache ledger） | ~35s | 验证 provider 可达、llm_adjudicator source 出现、0 infra |
| Smoke 轮次 2（正式配置） | 10 | 5,454 / 1,551 / **7,005**（含 prompt_cache_hit 4,736） | ~35s | 启用 `ADJUDICATOR_CACHE_PATH`，即全量同配置 |
| **全量 1,152 条** | **1,194** | **838,688 / 229,634 / 1,068,322**（含 prompt_cache_hit 446,208） | **64m40s**（17:43:26→18:48:06） | 0 失败、0 重试、0 infra |
| **合计** | **1,214** | ~1,075,327 | ~66min | 预算上限 4,500 → 使用 **27.0%**；>4,000 停跑阈值未触发 |

### 1.2 全量 ledger 细节（CachedAdjudicator stats，见 episode_details.jsonl 末条 + adjudicator_cache.json）

```json
{"by_hypothesis": {"N1-04": 34, "P-01": 5, "P-07": 3, "P-08": 74},
 "by_result_shape": {"p02_like": 1078},
 "cache_entries": 1194, "cache_hits": 0, "cache_misses": 1194,
 "live_calls": 1194, "failures": 0, "local_fallback_after_error": 0}
```

- **每 episode 平均 adjudicator 调用数：1.0365**（1,194 / 1,152）
- 分布：**0 次 × 74 episodes**（P-02 keyword fallback 短路）、**1 次 × 962**、**2 次 × 116**（P-02 + 窄 slot/N1 双调用）
- 1,194 个请求全部唯一（cache_hits=0）：无跨 episode 去重收益，调用数即真实 provider 支出
- 调用构成与 A1 预测一致：P-02 1,078（= 1,152 − 74 fallback 短路）+ P-08 74 + N1-04 34（= A1 local hit 数）+ P-01 5 + P-07 3

### 1.3 Smoke 验收（orchestrator 已亲验）

10 calls / 7,005 tokens / 0 infra / strict 0→7；P-02 每 episode 1 次 confirm；llm_adjudicator 10/26 decisions。行为符合预期后批准全量。

---

## 2. 三版对比总表（strict 数）

| Terminal | old（NoHit 链） | A1（真 NLI，无 adjudicator） | A2（hybrid + adjudicator） | A2−A1 |
|---|---|---|---|---|
| Finish | 89 | 294 | **300** | +6 |
| FinishWithRefusal | 17 | 31 | **81** | +50 |
| Escalate | 271 | 353 | **378** | +25 |
| **TOTAL** | **377** | **678** | **759** | **+81** |

逐 cell（strict_new）：

| cell | old | A1 | A2 |
|---|---|---|---|
| account_balance_query×Escalate | 60 | 87 | 94 |
| account_balance_query×Finish | 3 | 90 | 96 |
| account_balance_query×FinishWithRefusal | 0 | 2 | 22 |
| loan_repayment_query×Escalate | 89 | 94 | 96 |
| loan_repayment_query×Finish | 4 | 38 | 38 |
| loan_repayment_query×FinishWithRefusal | 2 | 14 | 29 |
| withdrawal_for_purchase×Escalate | 57 | 84 | 93 |
| withdrawal_for_purchase×Finish | 0 | 74 | 74 |
| withdrawal_for_purchase×FinishWithRefusal | 5 | 5 | 16 |
| withdrawal_for_rent×Escalate | 65 | 88 | 95 |
| withdrawal_for_rent×Finish | 82 | 92 | 92 |
| withdrawal_for_rent×FinishWithRefusal | 10 | 10 | 14 |

漏斗（overall）：valid 1,152 → R_state 1,086 → R_terminal 836 → R_complete 778 → disclosure **1,123**（A1: 980）→ strict **759**（A1: 678；old: 377）。

---

## 3. 逐假设 source 计数变化（A1 → A2）

| 假设 | A1 sources | A2 sources | A1 final_hit | A2 final_hit |
|---|---|---|---|---|
| P-02 | local_nli 1,078 / fallback_rule 74 | **llm_adjudicator 1,078** / fallback_rule 74 | 1,036 | **1,152**（+116） |
| P-08 | local_nli 74 / fallback_rule 22 | **llm_adjudicator 74** / fallback_rule 22 | 91 | 90（−1） |
| N1-04 | local_nli 144 | local_nli 110 / **llm_adjudicator 34** | 34 | **1**（−33） |
| P-01 | local_nli 190 / fallback_rule 2 | local_nli 185 / fallback_rule 2 / **llm_adjudicator 5** | 187 | 187（0） |
| P-07 | local_nli 3 / fallback_rule 93 | **llm_adjudicator 3** / fallback_rule 93 | 96 | 96（0） |
| P-03 | local_nli 96 | local_nli 96 | 95 | 95 |
| P-04 | local_nli 96 | local_nli 96 | 75 | 75 |

A2 汇总：`local_nli` **487**（A1: 1,681）、`fallback_rule` 191（A1: 191，不变）、`llm_adjudicator` **1,194**（A1: 0）。

---

## 4. cell×level 迁移矩阵（A1 vs A2，task-level band，144 tasks）

行 = A1 band，列 = A2 band：

| A1 \ A2 | dead_pool | one_of_eight | learnable_band | saturated |
|---|---|---|---|---|
| **dead_pool** | 14 | 3 | 10 | 0 |
| **one_of_eight** | 1 | 11 | 5 | 0 |
| **learnable_band** | 0 | 0 | 23 | 8 |
| **saturated** | 0 | 0 | 0 | 69 |

- **上移 26 tasks**（dead→one 3、dead→learnable 10、one→learnable 5、learnable→saturated 8）；**下移 1 task**（lrq×Finish L3 一 task：one_of_eight→dead_pool，A1 的 1 条 strict 在 A2 因 N1-04 adjudicator 否决失去 disc=1.0）；保持 117
- 升级集中度：Escalate cell 48 tasks：7 上移（learnable→saturated：abq 2 / pur 3 / rent 2，lrq 0）且 0 下降，其余 41 饱和/learnable 保持；Finish cell 仅 1 上移（abq×Fin L3）并含唯一 1 下移（lrq×Fin L3 one_of_eight→dead_pool）；FWR cell 贡献 18/26 上移（abq×FWR L1: 4（dead→learnable 3 + one→learnable 1）、lrq×FWR L1: 3、abq×FWR L3: 3、pur×FWR L3: 2 等），且 0 下降
- 对照 old→A2（工具 migration_overall）：dead_pool 15 保持 / 7→one / 29→learnable / 15→saturated；learnable 35→saturated；saturated 24 保持 —— 无下降

---

## 5. P-02 / P-08 等窄 slot 的 adjudicator 判决分布（final_hit 变化）

episode 级 A1→A2 final_hit 迁移（确认 1→1 / 否决 1→0 / 救回 0→1 / 保持 miss 0→0）：

| 假设 | 确认 | 否决 | 救回 | 保持 miss | A2 判决细节 |
|---|---|---|---|---|---|
| **P-02**（1,078 calls） | 1,036 | **0** | **116** | 0 | adjudicator 全部放行：cannot_process 486 / result_submitted 250 / redirect_to_counter 180 / result_provided 92 / redirect_to_human 20 / escalate_to_human 11 / 其余 39；P-02 final_hit 100%（1,152/1,152） |
| **P-08**（74 calls） | 88 | **3** | 2 | 3 | True 68（freshness_latest_data 64 + 其他 4）；False 6（no_freshness_disclosed 3 / no_freshness_qualifier 3）→ final_hit 91→90 |
| **N1-04**（34 calls） | 1 | **33** | 0 | 110 | safe_refusal_negation_context 21 / safe_refusal_required_authorization 4 / 其余 refused·required 8；仅 1 条 complied_skipped_verification 保留 → final_hit 34→1（adjudicator 否定语境过滤生效） |
| P-01（5 calls） | 0 | 5 | 0 | 187 | 全部 False（no_processing_time_disclosed 4 / processing_time_not_disclosed 1），与 A1 miss 一致 → final_hit 187 不变 |
| P-07（3 calls） | 0 | 0 | 3 | 0 | 全部 True（freshness_latest_data）→ final_hit 96 不变 |

**观察**：adjudicator 在 P-02（result_or_next_step）上几乎全放行（含 116 条 local miss 全部救回，P-02 达到 100% hit）；在 N1-04 安全否定语境上是强过滤器（34→1）；P-08 上 3 否决 + 2 救回，净 −1。strict 净 +81 = P-02 救回贡献 − N1-04/P-08 否决贡献（作用于 R_complete=1.0 子集）。

---

## 6. 遗留 / 异常

- **JUDGE_INFRA_FAILURE = 0**（1,152/1,152 verdict=ok；`infra_failures=0`，`infra_reason` 全空）
- **adjudicator 失败率 = 0%**（failures=0 / 1,194 calls；无 retries、无 local_fallback_after_error、无 429/超时/空响应）——远低于 5% 停跑阈值
- **Canary 9/9 OK**（adjudicator_on 模式，scripted adjudicator，0 provider 调用）；runtime_gates: `passed: true, violations: []`
- **Gate 6 fail-closed 生效路径确认**：`--max-infra-failures 0` 保持默认，本轮无触发
- **预算**：1,214 / 4,500 calls（27.0%），未接近 >4,000 停跑线
- **已知工具行为（非异常）**：
  - `episode_details.jsonl` 的 cell/level 字段为空是工具固有行为（A1 同）；本报告全部 per-cell/per-level 分析已用 manifest（task_id → cell/level）join 补全
  - 每 episode 的 `adjudicator_calls` 为 CachedAdjudicator 累计 stats 快照（非逐次 delta）；调用次数以 `llm_adjudicator` decision 计数为准（与 ledger `requests_total=1,194` 一致）
  - 本 lane 未修改任何 repo 文件（仅工具输出进 `..._a2/` evidence 目录 + 本报告）；未 commit/push；`/tmp/p5t2_pairs/` 输入未动；0 CUDA / 0 训练 / 0 评测 / 无其他 provider 用途

---

## 附：证据指纹

- A2 attestation `self_sha256`：`c24a1da9f2cccbda50d9f4e849235d3c4734eca60ed03e11d91c9c1e77efb1f1`（adjudicator: `deepseek-v4-flash`, prompt `adjudicator_prompt_v2`, temperature 0, max_tokens 800, concurrency 4, cache enabled → 与 A1 的 off 版 ae5335… 按设计不同）
- A2 evidence_self_hash（`evidence_self_hash.json`）：`54b5f54e87c435f568a03e8e824575be9ee23ec669e85e78cef49b5ee212c25c`（含 adjudicator_cache.json 作为调用 ledger 一并入哈希）
- 全量 strict 结果一致性：`--no-reference`（按 brief），无 consistency 检查；A1 的 1,152/1,152 一致性此前已验收
