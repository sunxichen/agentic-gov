# Reviewer brief — P5-T4 W25: independent review of T5 executor (W23) + dev-HV gate revision (W24)

你是 **独立 reviewer**。**只做 CPU**。不 commit / push / CUDA / SSH / 训练 / 评测 / holdout。
不修改 w23/w24 实现（只生成你自己的 review 报告）。不签字、不伪造。

review 对象是两个 worktree 的 diff（相对 `1fb30ba5a7dd2e40932f86228f747a0d6d6d4c46`），它们已复制进主树
`/Users/sunxichen/Projects/agentic-gov`（分支 `sunxichen/phase6-rl-exp`，工作区 = 未提交合并态）：

- W23（T5 执行器）：`phase6/plan030_p5_t4_t5.py` + `launch_p5_t4_t5.sh` + `test_plan030_p5_t4_t5.py` +
  加性改 `look_live.py`（tasks/agent_gpu_id/env 化并发）+ `sync_and_preflight.sh`（t5 remote case）+
  `owner_phase_t5_receipt.DRAFT.json`
- W24（dev-HV 门）：`plan030_p5_t4_contract.py`（文本钉死 + additive 常量）+
  `plan030_p5_t4_look_freeze.py` + `plan030_p5_t4_monitor.py` + `plan030_p5_t4_phase_look.py`（PACKET_SHA 同步）+
  contract/packet JSON + evidence（官方 freeze 流程重算）+ `test_plan030_p5_t4_hvgate.py`

先读两份 worker 报告确认 `STATUS: PASS`：
`phase6/handoff/p5_t4_w23_t5_report.md`、`phase6/handoff/p5_t4_w24_hvgate_report.md`。

交付：`phase6/handoff/p5_t4_w25_review.md`，末尾 `REPORT_PATH:` 与 `STATUS: PASS|FAIL`。

## 审查维度（每 lane 独立走）

1. **对照 brief 的加性/最少实现**：w23 是否照 brief §4/§5（seed 配对、并发 env 化、counterbalance、
   verdict schema、full-trajectory fail-closed）；w24 是否最小修订（G8/verdict/契约数值不动、
   format/G8 回归）。
2. **安全/科学边界**：
   - `execution_authorized=false`；`owner_signature=NOT_PRESENT_NOT_FORGED`；DRAFT 不可执行；
   - 不写 `r3_r4_jra_clean=true`；
   - 不改 verdict/契约阈值/G1–G10；
   - 不复用 400/500 baseline；0500 dense 不是训练权重；
   - 不动 holdout 数据/membership/已签收据；
   - `finish_no_trigger` 占位的处理（§下方）——评审它是否与 board D-P5-8 一致、以及 G7 是否会误判
     Finish 聚合组。
3. **w24 hash/契约改动的影响面**：`verify_contract` PASS（应 `{'status':'PASS_VERIFY',...}`）；
   已签收据/历史 freeze 是否被误改；schedule/freeze 字节不变；`phase_look.PACKET_SHA` 同步是否破坏
   预检。特别注意：E1 look freeze 仍绑旧 packet sha 是历史事实，不要求重算。
4. **w23↔w24 交接**：`plan030_p5_t4_phase_look.py`（w24 改 PACKET_SHA）与 `look_live.py`（w23 改参数）
   是否兼容；主树集成测试通过。
5. **测试**（在哪个 worktree：主树已含两 lane 合并态，直接在主树跑最全）：
   ```
   env -u PYTHONPATH uv run pytest tests/unit/test_plan030_p5_t4_t5.py tests/unit/test_plan030_p5_t4_hvgate.py tests/unit/test_plan030_p5_t4_monitor.py tests/unit/test_plan030_p5_t4_look_freeze.py tests/unit/test_plan030_p5_t4_look_96.py tests/unit/test_plan030_p5_t4_look_dual.py tests/unit/test_plan030_p5_t4_phase_look.py tests/unit/test_plan030_p5_t4_phase_look_500.py tests/phase6/test_plan030_p5_contract_and_verdict.py -q
   ```
   复现至少各 lane 的核心断言；并抽查 `verify_contract`。mypy-gate(wandb) 已知红，与本 review 无关。
6. **权衡复杂度红线**：你是 reviewer 但不必挑刺。NIT vs blocking 的分界：不影响科学正确性、
   不破坏 fail-closed、不改门、不改 frozen 物 → NIT；破坏任一安全/科学/授权边界 → blocking（FAIL）。

## 特别评审项：Finish trigger 占位（MUST 给意见）

- 事实：holdout 400 条 Finish 行**无 trigger 字段**（成员行实测；Esc/FWR 有），w23 用确定性占位
  `"finish_no_trigger"`（verdict.parse_report 要求非空 str）。
- 请读 `plan030_p5_verdict.py::_evaluate_triggers`：占位使 400 条 Finish 聚成 n=400 trigger 组 → 会被
  G7（trigger collapse veto, min n=8）当作 trigger 组判定塌方。board D-P5-8 明言 trigger 嵌套于非-Finish
  cell、Finish 无 trigger 语义、不得在 trigger 粒度做正向 claim。
- 你的意见：(a) `finish_no_trigger` 占位是否可接受（G7 对该组判定是否会造成假塌方/假 PASS 风险）；
  (b) 若不可接受，最小合规修法是什么（不能改 verdict 冻结函数）。

## 报告结构

- 每 lane 对照表（项 / w23或w24 值 / 期望 / OK?）
- Blocking findings（若 >0 → STATUS: FAIL）
- Non-blocking / NIT
- 测试命令 + 输出摘要
- Finish-trigger 占位专项结论
- 结论段：合并 OK 或要求修改

## 禁止

- 改实现、改已签收据、改冻结物、CUDA、commit、SSH。
- 把"好但 brief 没要求"当 blocking（不要推动过度设计）。
