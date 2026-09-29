# Reviewer brief — P5-T4 W22: independent review of E5 train (w20) + 500-look (w21)

你是 **独立 reviewer**。**只做 CPU**。不 commit / push / CUDA / SSH / 训练 / 评测 / holdout。
不要修改 w20 / w21 的实现（除了生成你自己的 review 报告文件）。不要签字、不伪造。

review 对象是**两个 worktree 的 diff**（相对 `766a1baafe8d80c0bfb7cdc122f580eb001267d3`）：

- `/Users/sunxichen/Projects/agentic-gov-wt-p5-t4-w20-e5-train`（分支 `p5-t4-w20-e5-train`）：E5 训包
- `/Users/sunxichen/Projects/agentic-gov-wt-p5-t4-w21-e5-look`（分支 `p5-t4-w21-e5-look`）：500 steering-96 look 包

先确认两个 worktree 的报告文件存在且 `STATUS: PASS`：
`phase6/handoff/p5_t4_w20_e5_train_report.md`、`phase6/handoff/p5_t4_w21_e5_look_report.md`。
若任一 FAIL 或缺失，直接写 review 说明中断，不要继续假装 review。

交付：`phase6/handoff/p5_t4_w22_e5_review.md`
末尾 `REPORT_PATH:` 和 `STATUS: PASS|FAIL`（PASS = 你通过，FAIL = 你要求改后合并）。

## 审查维度（对每个 lane 独立走一遍）

1. **对照 E4 / 400 模板的加性**：w20 应基本平移 E4（`plan030_p5_t4_phase_e4.py`、
   `launch_p5_t4_phase_e4.sh`、`test_...phase_e4.py`）；w21 应基本平移 W17 的 400 look。
   检查有没有「重写而非加性」、有没有改动 E4/400 既有行为/测试/已签收据。
2. **数字/常量的正确性**：w20 steps 401–500、`TRAIN_STEPS=500`、resume ART 0400、
   循环映射 ART 400→schedule 401、ART 499→500；w21 `LOOK_STEP_500`、
   `resolve_dual_panel(500)=96`、200/300 仍 full、`ARM_CANDIDATE_500=0500`。
3. **红线合规**：
   - `HANG_DUMP_SECS=0`（print-env + launcher 源后 fail-closed）
   - 禁写 `r3_r4_jra_clean=true`
   - 不用 dense 当训练权重
   - 不把 futility 评到 300/400/500（只 200）
   - 不发明 R3/R4@500 自动发射；不把 500 look 塞进训收据自动发射
   - 不发射作废 4800 收据 `2ded3dbc…`
   - 收据无 hour/DeepSeek/RMB cap（null + owner_decision）
   - `execution_authorized=false`、`owner_signature=NOT_PRESENT_NOT_FORGED`、status=DRAFT
   - 0500 hash = `TO_BE_MEASURED_AFTER_E5_TRAIN`（w21）/
     w20 不得发明 0400 adapter tree sha
4. **fail-closed / 安全**：manifest sha pin 机制、resume-gate 区间 [400,500) 或 [400,500) 的
   正确语义、receipt L2 校验拒绝条件（E4 收据 / draft / steps_501_plus=true /
   train_from_dense_merge=true）。
5. **测试**：跑
   ```
   env -u PYTHONPATH uv run pytest \
     tests/unit/test_plan030_p5_t4_phase_e5.py \
     tests/unit/test_plan030_p5_t4_phase_e4.py \
     tests/unit/test_plan030_p5_t4_phase_look_500.py \
     tests/unit/test_plan030_p5_t4_phase_look_400.py \
     tests/unit/test_plan030_p5_t4_look_dual.py \
     tests/unit/test_plan030_p5_t4_look_96.py -q
   ```
   （在哪个 worktree 跑：两份 diff 是独立 worktree。你可以先在一个 worktree 里把另一个
   worktree 的文件 `git diff` 出来，但**不要**改动对方。更稳的做法：各自 worktree 里跑自己
   的测试 + 其上游测试；E5 训包测试在 w20 tree 跑，500-look 测试在 w21 tree 跑，
   各自还要保证相关既有测试仍绿。可以把两个 worktree 的测试都各自跑一遍。）
   mypy-gate(wandb) 已知红，与本 review 无关；新 `.py` 的 ruff + mypy --strict 自己核。
6. **权衡复杂度的红线**：你是 reviewer 但不是「必须找出问题」的挑刺者。若某点不影响科学正确
   性、不破坏 fail-closed、不改门，只是风格差异——记录为 NIT 而非 blocking。避免要求过度工程。
   只有 **blocking**（破坏安全/科学/授权边界或与 E4/400 同构性的实质偏离）才标 FAIL。

## 报告结构

- 每 lane：对照表（项 / w20或w21 值 / 期望值 / OK?）
- Blocking findings（若 >0，STATUS: FAIL，指明必须改的点）
- Non-blocking / NIT
- 测试命令 + 输出摘要（passed/skipped/red）
- 结论段：合并 OK 或要求修改

## 禁止

- 改 w20/w21 实现、改已签收据、改冻结物、CUDA、commit、SSH。
- 把「应该做但没有被 brief 要求」的功能当 blocking（不要推动过度设计）。
