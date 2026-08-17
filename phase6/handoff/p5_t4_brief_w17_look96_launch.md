# Worker brief — P5-T4 W17: amend E4 look launcher + unsigned 96-task receipt

你是这个 lane 的唯一实现者。**只做 CPU**。不 commit / push / CUDA / SSH / 训练 / holdout。
不要写 `r3_r4_jra_clean=true`。不要改已签的 4800 full-300 look 收据文件。

工作目录：`/Users/sunxichen/Projects/agentic-gov-wt-p5-t4-w17-launch`
分支 `p5-t4-w17-launch`。本树已放入 W16 的 `plan030_p5_t4_look_96.py` 和冻结
`phase6/data/plan030_p5_t4_look_96_v1/panel_manifest.json`，只读使用。
不要重写 look_96 模块、不要改 r3r4_packet、不要改 100/200/300 look 产物。

交付：`phase6/handoff/p5_t4_w17_look96_launch_report.md`
末尾 `REPORT_PATH:` 和 `STATUS:`。

## 任务

把 **未执行** 的 E4 look 从 300-dev×K8（4800 eps）改成 **96-task×K8 steering**
（每臂 768，合计 1536）。标签 `STRATIFIED_96_STEERING_CHECK`，不是 full-dev look。
两臂 fresh（ckpt720 + 0400）。禁止复用 300 look baseline。
`execution_authorized=false` 直到 owner 再签。

## 权威

- `phase6/handoff/p5_t4_decision_e4e5_look_96task_20260817.md`
- `research-proposal/expert-consult-p5-t4-e4e5-look-96task-20260817.md`
- `research-proposal/expert-consult-p5-t4-look-baseline-arm-cost-20260817.md`（禁止 baseline 复用）
- `phase6/plan030_p5_t4_look_96.py`（W16；读 `filter` / manifest）
- `phase6/data/plan030_p5_t4_look_96_v1/panel_manifest.json` sha 以文件 sidecar 为准
- `phase6/cuda-packets/P5-T4-GRPO/launch_p5_t4_phase_look_400.sh`
- `phase6/plan030_p5_t4_look_dual.py`（run_shard / preflight / partition）
- 已签（将作废发射权、不要改文件）：
  `phase6/artifacts/plan030_p5_t4_packet_evidence/owner_phase_e4_look_step400_receipt.json`
  sha `2ded3dbc5c5104ee58112822c15bf86cb83e480510139ba1ed264d366a59327d`

## 必须改

### 1. `look_dual.py` 加性

当 `look_step==400`（或显式 panel=96）时：

- 从完整 2400-row schedule **过滤到冻结 96 task_id**
- partition 变成 48+48 任务、384+384 episodes（whole K8）
- 200/300 默认路径 **不变**（150+150）

`run_shard` 在 `rows is None` 且 look_step==400 时用 96 过滤后的 schedule。
`preflight` look_step==400 时 partition identity 必须是 96/48/48。

可加 `--panel full|96`，默认：look_step 400 → 96，其余 → full。

### 2. `launch_p5_t4_phase_look_400.sh`

- READY 文案：`dev_tasks=96`、`768+768=1536`、`shards=48_tasks+384_episodes`
- `label=STRATIFIED_96_STEERING_CHECK`
- `fresh_both_arms=1` `baseline_reuse=0`
- `off_peak_note`（北京 高峰 09–12 / 14–18 以外）
- 收据 L2：仍要求 `look_step400=true`；建议同时接受
  `steering_96=true` / `look_episodes==1536`（若收据有这些键则校验）
- execute 仍走 `look_dual run-shard --look-step 400`（会吃 96 过滤）
- `full_trajectory` persist 已有 fail-closed，保留

### 3. 新未签收据（不要改已签 4800 文件）

路径：
`phase6/artifacts/plan030_p5_t4_packet_evidence/owner_phase_e4_look_step400_receipt.STEERING96.DRAFT.json`
+ `.sha256` sidecar

必须：

- `execution_authorized=false`；`owner_signature=NOT_PRESENT_NOT_FORGED`
- `status=DRAFT_NOT_SIGNED_EXECUTION_NOT_AUTHORIZED`
- `document_type` 带 `STEERING96` / `DRAFT`
- `supersedes_receipt_sha256=2ded3dbc5c5104ee58112822c15bf86cb83e480510139ba1ed264d366a59327d`
- `look_step400=true`；`training=false`；t5/holdout/401+ false
- `label=STRATIFIED_96_STEERING_CHECK`；`not_full_dev_look=true`
- `look_episodes=1536`；`episodes_per_arm=768`；`n_tasks=96`；`k=8`
- pin panel file sha / self_sha / task-id list sha `d05071cc…`
- `fresh_both_arms=true`；`baseline_reuse=false`
- `r3_r4_at_400=true` 义务注记；`r3_r4_executed_by_this_receipt=false`
- `r3_r4_extract=export_collect_schedule` 192 from persisted K8
- 0400 hashes 仍 `TO_BE_MEASURED_AFTER_MERGE_AT_POWER_ON`
- `off_peak_preferred=true`；无小时/DeepSeek cap（null）
- `not_authorized` 含：本草稿下 launch、复用 300 baseline、T5、holdout、
  写 `r3_r4_jra_clean=true`、把 96 当 full-300 R2/selector、commit/push

## 测试

`tests/unit/test_plan030_p5_t4_phase_look_400.py` 追加或新测：

1. look_step=400 preflight partition 96 tasks / 48+48
2. look_step=200 仍 300 / 150+150
3. DRAFT `execution_authorized` 不是 true
4. launcher dry-run 打印 96 / 1536 / STEERING_96（可 subprocess）

跑：
```
env -u PYTHONPATH uv run pytest tests/unit/test_plan030_p5_t4_phase_look_400.py tests/unit/test_plan030_p5_t4_look_dual.py tests/unit/test_plan030_p5_t4_look_96.py -q
```

## 禁止

已签 4800 收据、full-300 look 产物、r3r4_packet、look_96 逻辑重写、
membership、contract 阈值、CUDA、commit。

完成后停。
