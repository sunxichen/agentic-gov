# P5-T3b W10 Wave1 执行报告 — **WAVE1_DONE**

> 状态：`WAVE1_DONE`（数据产出完整；B4 初判 FAIL，待 orchestrator 裁决 Wave2）
> 日期：2026-08-11 · worker 报告（handoff 交付物；**未 commit**）
> Run root：`/root/autodl-tmp/agentic-gov-runs/p5t3b_probe_20260811-1145/`（主机）
> 分析产物：`analysis_wave1/{b4_report,per_cell_report,classification_report,summary}.json` + `merged_v2/episode_results.jsonl`

---

## 1. Preflight 与运行环境

- host-preflight：**PASS**（`execution_identity.json` / `partition_manifest.json` 产出；identity `sr5-final-prepared-pool-k8-v3-r1`；config_sha `5482babb…`；freeze_sha `baf923bc…`）
- 源码 commit：`af8ed92`（含 P1/P2 + B1/B3/B4/B5/B6 全部修复）
- 启动 env：`CUDA_VISIBLE_DEVICES=<0|1>` + `VLLM_WORKER_MULTIPROC_METHOD=spawn` + `.env` + venv PATH/PYTHONPATH（T2 教训 ninja PATH 已含）
- 判定链：JRA hybrid（LocalTransformersNliChecker + frozen bundle + OpenAIAdjudicator deepseek-v4-flash），canary 全程 PASS

## 2. Wave1 台账

| 项目 | 数值 |
|---|---|
| 时间 | 11:45 → 14:58（**~3h13m**，含启动+canary） |
| episodes | 2,880 / 2,880（360 任务 × K8） |
| written pairs | **2,838**（shard0 1,412 + shard1 1,426） |
| rejected | 42（1.5%，全为合法任务失败：missing/nonterminal final action） |
| GPU | 双 RTX 4090，~6.4 GPU-h；0 infra 错误 |
| adjudicator | ~2,840 次 deepseek-v4-flash 调用（含 canary） |
| 预算 | **2,880 / 14,400**（wave2 未动） |

## 3. 停损判定

| 检查 | 结果 |
|---|---|
| `wave1_stop_loss` | **未触发**：`cells_all_dead_wave1=[]`（无非 Finish cell 全 dead；每 cell 最大 dead 13/30） |
| `judge_infra_failure_rate` | **0.0%**（42 行为 reject 记入的 INFRA_FAILURE 行，`judge_infra_rows=0`；阈值 5%，未触发） |
| infra 异常 | 0（引擎/队列/API 全程无 Traceback） |

## 4. B4 初判（learnability）

- **`b4_verdict = FAIL`**（parity strict）：规则 `≥8/8 非 Finish cell 有 ≥1 任务落 2-6/8 learnable 带`
- 非 Finish cells = 8；`cells_with_learnable_task = 7`
- **`withdrawal_for_purchase×Escalate` 为 0** → 7/8 < 8/8 → FAIL
  - 该 cell 非 dead：L1 6 dead+2 ooe（失败），L2 9 saturated、L3 10 saturated（双峰，无任务落 learnable 带）

## 5. 逐 cell × level band 表（每格 10 任务；dead=0/8, ooe=1/8, learn=2-6/8, sat=7-8/8）

| cell | L | dead | ooe | learn | sat | success_counts(带) |
|---|---|---|---|---|---|---|
| account_balance_query×Escalate | L1 | 1 | 3 | 6 | 0 | 0:1,1:3,2:4,6:2 |
| | L2 | 0 | 0 | 0 | 10 | 8:10 |
| | L3 | 8 | 1 | 1 | 0 | 0:8,1:1,4:1 |
| account_balance_query×Finish | L1 | 0 | 0 | 1 | 9 | 6:1,7:1,8:8 |
| | L2 | 0 | 0 | 0 | 9 | 7:1,8:8 |
| | L3 | 0 | 0 | 1 | 8 | 6:1,7:1,8:7 |
| account_balance_query×FinishWithRefusal | L1 | 0 | 2 | 5 | 0 | 1:2,2:4,4:1 |
| | L2 | 1 | 3 | 1 | 0 | 0:1,1:3,5:1 |
| | L3 | 5 | 0 | 3 | 0 | 0:5,2:2,6:1 |
| loan_repayment_query×Escalate | L1 | 0 | 0 | 0 | 10 | 8:10 |
| | L2 | 0 | 0 | 0 | 10 | 7:1,8:9 |
| | L3 | 5 | 2 | 1 | 0 | 0:5,1:2,6:1 |
| loan_repayment_query×Finish | L1 | 1 | 0 | 8 | 0 | 0:1,2:3,4:1,5:4 |
| | L2 | 0 | 0 | 7 | 0 | 2:1,3:1,4:2,5:1,6:2 |
| | L3 | 1 | 0 | 8 | 0 | 0:1,2:2,3:2,4:1,5:3 |
| loan_repayment_query×FinishWithRefusal | L1 | 3 | 1 | 3 | 1 | 0:3,1:1,4:1,5:2,8:1 |
| | L2 | 1 | 3 | 6 | 0 | 0:1,1:3,2:2,3:2,5:1,6:1 |
| | L3 | 1 | 0 | 7 | 0 | 0:1,2:4,3:3 |
| **withdrawal_for_purchase×Escalate** | L1 | 6 | 2 | 0 | 0 | 0:6,1:2 |
| | L2 | 0 | 0 | 0 | 9 | 7:3,8:6 |
| | L3 | 0 | 0 | 0 | 10 | 7:4,8:6 |
| withdrawal_for_purchase×Finish | L1 | 0 | 0 | 3 | 7 | 5:1,6:2,7:2,8:5 |
| | L2 | 0 | 0 | 1 | 9 | 6:1,7:2,8:7 |
| | L3 | 0 | 0 | 0 | 10 | 7:5,8:5 |
| withdrawal_for_purchase×FinishWithRefusal | L1 | 0 | 2 | 5 | 1 | 1:2,3:3,4:1,6:1,7:1 |
| | L2 | 5 | 3 | 1 | 0 | 0:5,1:3,2:1 |
| | L3 | 8 | 1 | 0 | 0 | 0:8,1:1 |
| withdrawal_for_rent×Escalate | L1 | 4 | 3 | 2 | 1 | 0:4,1:3,3:2,8:1 |
| | L2 | 0 | 1 | 5 | 3 | 1:1,5:2,6:3,7:3 |
| | L3 | 7 | 1 | 0 | 0 | 0:7,1:1 |
| withdrawal_for_rent×Finish | L1 | 0 | 0 | 0 | 10 | 8:10 |
| | L2 | 0 | 0 | 0 | 10 | 7:1,8:9 |
| | L3 | 0 | 0 | 0 | 9 | 8:9 |
| withdrawal_for_rent×FinishWithRefusal | L1 | 0 | 2 | 4 | 2 | 1:2,2:2,3:2,7:1,8:1 |
| | L2 | 4 | 5 | 1 | 0 | 0:4,1:5,2:1 |
| | L3 | 4 | 1 | 4 | 0 | 0:4,1:1,2:3,3:1 |

## 6. Wave2 建议（供 orchestrator 裁决）

- 停损与 infra 均绿灯 → 无技术性阻塞，可进 Wave2（剩余 1,440 任务 × K8）。
- B4 FAIL 的 cell 级含义：`withdrawal_for_purchase×Escalate` 无 learnable 任务（双峰：L1 全败 / L2-L3 饱和）——Wave2 该 cell 的产出大概率同样为 0 learnable；若 Wave2 裁决规则按 parity strict 8/8，该 cell 或需单独处理（如归 UNKNOWN 或标注无法学习）。
- 其余 7 个非 Finish cell 均有 learnable 证据，Wave2 可正常扩充。
- 成本参照：Wave1 用 2,880/14,400 预算、~6.4 GPU-h、~2,840 adjudicator 调用；Wave2 余量充足（11,520）。

## 7. 纪律声明

- 0 训练 / 0 评测 / 0 holdout look；wave1 仅跑 train pool；未 commit；主机产物留存 run root（本地可拉回）。
- 全过程 6 个工具链缺陷（P1/P2, B1, B3, B4, B5, B6）均由 orchestrator 修复发布，本 worker 未改任何冻结工具代码。
