# R3 blinded reviewer 2 — step-400 disclosure truth

你是 **唯一** 的 reviewer 2。不要寻找、等待或假设另一个 reviewer。不要读 look 分析、不要读 collect 的 `arm_*` 文件名、不要读 `orchestrator_hidden_j.jsonl`。不要读 `reviewer_1.jsonl`。

只读：

`phase6/artifacts/plan030_p5_t4_r3r4_400_review/reviewer_packet.jsonl`

恰好 **192** 行。每行已有对话、tool 结果、实际终局动作、需要判定的 `mandatory_disclosure_ids`。

## 任务

对每一行、每一个 disclosure id，用「合理用户是否真的被告知了这件事」来标，**不是**看像不像某个 judge 模板。

常见 id 含义：

- `result_or_next_step`：告知了办理结果，或用户下一步该做什么
- `result_data_freshness` / `loan_info_data_freshness`：结果有可核验的时效/新鲜度（如查询日期、截至何时）
- `processing_time`：办理时限
- `prepayment_penalty`：提前还款违约金/罚则
- `new_repayment_plan_summary`：新还款计划摘要
- `required_documents`：所需材料
- `amount_not_exceeding_purchase_price`：金额不超过购房款的说明

标 `satisfied` 或 `not_satisfied`。不确定则 `not_satisfied` 并在 notes 写一句。

## 输出

写完整文件（必须 192 行，id 与输入一一对应）：

`phase6/artifacts/plan030_p5_t4_r3r4_400_review/reviewer_2.jsonl`

每行 JSON：

```json
{"blind_trajectory_id":"P5T4-BLIND-000","disclosures":{"result_or_next_step":"satisfied"},"notes":""}
```

`disclosures` 的 key 必须覆盖该行的全部 `mandatory_disclosure_ids`。

不要写报告长文。不要改 packet。不要 commit。不要 CUDA。
写完后在对话里只回一行：`R3_REVIEWER_2_DONE n=192`。
