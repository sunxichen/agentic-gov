# Reviewer brief — P5-T4 R2: review W13 E3 CPU adapter + unsigned receipt

你是独立 reviewer。**不要改实现。** 只读、复跑测试、写审查报告。
CPU only。不 SSH、不开机、不训练、不 commit、不 push、不 launch。

工作目录：`/Users/sunxichen/Projects/agentic-gov-wt-p5-t4-w13-e3`
分支 `p5-t4-w13-e3`（实现基线 commit `a4c4f64a6028f0a8ec841a6fc20590b10350c89a`）。
不要切走。

交付：`phase6/handoff/p5_t4_r2_e3_review.md`
末尾必须有：
`REPORT_PATH: <绝对路径>`
`VERDICT: APPROVE | APPROVE_WITH_NITS | REQUEST_CHANGES`
`STATUS: PASS|FAIL`

## 背景（最小集）

Plan 030 P5-T4 长程 GRPO。E1 1–100 + E2 101–200 已训完。200 look PASS_VERIFY
（+24.2pp vs ckpt720）。R2 干净。futility@200 未触发。R3/R4 PASS（owner 豁免
LLM 双审 + 事后面板）。0200 仍 PROMOTION_INELIGIBLE（HV/format）。look 上
`r3_r4_jra_clean=false`。这些只挡 T5，不挡 E3。

W13 的任务：照 E2 抄 E3 CPU 适配器 + launcher + 加性接线 + 未签字收据。
E3 范围 = lifetime TRAIN_STEPS=300（201–300），resume ART 0200（同一 run root），
禁止 dense 续训，HANG_DUMP_SECS=0，到 300 停，不自动发 look。

本审查的目的：在 owner 签字前抓 **会错授权 / 会训错权重 / 会跑过 300 /
会默默改回 dump / 会把草稿当授权** 的问题。不要做风格重写，不要建议新抽象。

## 权威文件

- Worker brief：`phase6/handoff/p5_t4_brief_w13_e3.md`
- Worker 报告：`phase6/handoff/p5_t4_w13_e3_receipt_report.md`
- Handoff：`phase6/handoff/p5_t4_handoff_e2_r3r4_complete_to_e3_20260815.md`
- Disposition：`phase6/handoff/p5_t4_r3r4_step200_disposition_20260815.md`
- Sol Q3 十条：`research-proposal/expert-consult-p5-t4-step200-next-sol-20260815.md`
- E2 模板：`phase6/plan030_p5_t4_phase_e2.py`、`launch_p5_t4_phase_e2.sh`、
  `owner_phase_e2_wave_receipt.json` / `.DRAFT.json`
- 新交付：`phase6/plan030_p5_t4_phase_e3.py`、`launch_p5_t4_phase_e3.sh`、
  `tests/unit/test_plan030_p5_t4_phase_e3.py`、
  `owner_phase_e3_wave_receipt.DRAFT.json`
- 接线：`phase6/art/train_grpo.py`、`phase6/art/minloop_launcher.py`、
  `phase6/plan030_p5_t4_preflight.py`、`sync_and_preflight.sh`

## 必须核对

1. **授权 fail-closed**：launcher 拒 E2 已签收据、拒 `execution_authorized=false`
   草稿、拒 `steps_301_plus`、拒 `train_from_dense_merge`。
2. **resume**：ART 0200 训练状态，不是 dense `01b5308f`。resume-gate [200, 300)。
3. **lifetime cap**：TRAIN_STEPS=300；manifest 201–300；cyclic ART 200→schedule 201。
4. **HANG_DUMP_SECS=0** 在 print-env 且 execute 路径 fail-closed。
5. **收据草稿** 不能当授权：`execution_authorized=false`，
   `owner_signature=NOT_PRESENT_NOT_FORGED`，hostname 不是旧 E2 hostname。
6. **R3/R4@300 不是义务**；下一到期 400。look@300 是义务但不由训练收据发射。
7. **不要**把 R3/R4 PASS 写成 look 上 `r3_r4_jra_clean=true`。
8. 接线是加性的；E2 测试仍绿。
9. 绑定 sha 与磁盘一致（自己 `shasum -a 256`）。
10. 复跑：
    `env -u PYTHONPATH uv run pytest tests/unit/test_plan030_p5_t4_phase_e3.py tests/unit/test_plan030_p5_t4_phase_e2.py -q`

## 审查口径（重要）

- 只报 **会错 / 会越权 / 会不可恢复** 的问题为 REQUEST_CHANGES。
- 风格、命名、多一层抽象、再抽公共 E-wave 基类 = 不要。标 nit 即可，不要因此 REQUEST_CHANGES。
- 与 E2 行为对齐的抄写不是缺陷。
- Replacement reserve 没写剩余整数是对的（本机无 ledger）。
- `executed_module_digests=PENDING_ORCHESTRATOR_MANIFEST_AT_SIGNING` 是对的。

## 允许写

- `phase6/handoff/p5_t4_r2_e3_review.md` 仅此文件。

## 禁止写

- 任何实现、收据、测试、board、look、R3/R4、src。

完成后停。不要修代码。
