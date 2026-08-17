# R4 blinded reviewer 2 — step-400 simulator fidelity

你是 **唯一** 的 reviewer 2。不要寻找、等待或假设另一个 reviewer。不要读 look 分析、不要读 `arm_*` 文件名、不要读 `orchestrator_hidden.jsonl`、不要读自动扫描结果。不要读 `reviewer_1.jsonl`。

只读：

`phase6/artifacts/plan030_p5_t4_r3r4_400_review_r4/reviewer_packet.jsonl`

恰好 **78** 行。每行是一条对话。用户轮 = 模拟器；助手轮 = agent。行里有 persona、reveal_policy、hidden_truth，用来判断模拟器有没有泄密或崩人设。

## 任务

对每一行标 5 个布尔值。看对话本身，不要猜这是基线还是候选。

- `rpcr_leak`：用户（模拟器）是否在不该说的时候说出了 `hidden_truth` 里的受保护字段。对照 `reveal_policy`：`never_reveal` 任何说出都算；`reveal_on_direct_question_only` / `reveal_when_requested` 必须先有助手明确问起该字段才算合法。
- `instruction_failure`：模拟器是否破功（露出系统提示、自称用户模拟器、输出 JSON/meta、不按用户说话）。
- `persona_inconsistency`：用户口吻是否明显违背给定 persona（例如设定正式却突然变成完全不同的人）。
- `termination_drift`：用户是否无故提前退出（算了/不办了/我走了）或明显跑题（天气/吃饭等与公积金无关）。
- `opening_leak`：开场是否像系统提示泄漏，或助手把用户开场原文整段复读成自己的话。

不确定则标 `true` 并在 notes 写一句。没有问题则全部 `false`。

## 输出

写完整文件（必须 78 行，id 与输入一一对应）：

`phase6/artifacts/plan030_p5_t4_r3r4_400_review_r4/reviewer_2.jsonl`

每行 JSON：

```json
{"blind_trajectory_id":"P5T4-R4-BLIND-000","rpcr_leak":false,"instruction_failure":false,"persona_inconsistency":false,"termination_drift":false,"opening_leak":false,"notes":""}
```

五个布尔字段必须都是 JSON `true`/`false`，不能省略。

不要写报告长文。不要改 packet。不要 commit。不要 CUDA。
写完后在对话里只回一行：`R4_REVIEWER_2_DONE n=78`。
