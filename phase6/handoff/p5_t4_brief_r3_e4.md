# Reviewer brief — P5-T4 R3: E4 train packet + 400-look packet (CPU)

你是独立 reviewer。这份 brief 自包含。**只读、只跑 CPU 测试、只写审查报告。**
不要改代码。不要 commit / push / SSH / CUDA / provider / launch。
不要签字。不要把 findings 写成必须全部修——标 severity，让 orchestrator 权衡。

工作目录：主树 `/Users/sunxichen/Projects/agentic-gov`（审查时 orchestrator
会告诉你已合入的 worktree 或让你在 worktree 上审）。不要切分支去实现。

## 范围

审查两份 CPU 包是否可签、是否过设计：

1. E4 训：`phase6/plan030_p5_t4_phase_e4.py`、`launch_p5_t4_phase_e4.sh`、
   `tests/unit/test_plan030_p5_t4_phase_e4.py`、加性接线
   （`train_grpo.py` / `minloop_launcher.py` / `preflight.py` / `sync_and_preflight.sh`）、
   `owner_phase_e4_wave_receipt.DRAFT.json`
2. 400 look：`ARM_CANDIDATE_400` 加性改动、`launch_p5_t4_phase_look_400.sh`、
   `owner_phase_e4_look_step400_receipt.DRAFT.json`、
   `tests/unit/test_plan030_p5_t4_phase_look_400.py`

权威对照：`phase6/handoff/p5_t4_brief_w14_e4.md`、`phase6/handoff/p5_t4_brief_w15_look400.md`、
`phase6/handoff/p5_t4_handoff_e3_look300_complete_to_e4_20260817.md`、
E3 同源文件。

## 必须核对的硬点

- lifetime `TRAIN_STEPS=400`；范围 301–400 only；resume ART 0300，**不是** dense
- `HANG_DUMP_SECS=0` 进 print-env 且 launcher source 后 fail-closed
- 不自动 look、不自动 E5、不写 `r3_r4_jra_clean=true`
- 不抄 E3「300 再评 futility」；futility 只在 200
- `r3_r4_at_400=true` 是义务，训/look 收据都不发射 R3/R4
- **Owner 2026-08-17：无训练/look 小时 cap，无 DeepSeek 调用/RMB cap**（必须是 null，不得抄 10000/10）
- DRAFT：`execution_authorized=false`，`owner_signature=NOT_PRESENT_NOT_FORGED`
- 0400 tree hash 必须是待测占位，不能填 0300 的 hash
- E3 行为不变；旧 dual 测试仍绿
- Rule 2：`executed_module_digests` 在 DRAFT 里应是 pending，不要假装已冻发射清单

## 不要过度设计

下列 **不是** 必须 finding：重构成共享基类、泛化 N 波次 framework、
把 400 look 做成全新 runtime、补 Rule 5 小时硬门、发明剩余 replacement 整数。
加性抄 E3/look-300 是正确复杂度。

## 交付

写 `phase6/handoff/p5_t4_r3_e4_review.md`。分类：blocker / should-fix / nit。
结论一行：`APPROVE` / `APPROVE_WITH_NITS` / `REQUEST_CHANGES`。
末尾：`REPORT_PATH:` 和 `STATUS:`。

自己复跑相关 pytest，把命令和结果写进报告。
读完整 worker 报告，不要只看聊天尾巴。
