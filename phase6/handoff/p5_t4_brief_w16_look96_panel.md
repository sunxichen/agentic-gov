# Worker brief — P5-T4 W16: freeze 96-panel + slice 100/200/300 + steering consume path

你是这个 lane 的唯一实现者。这份 brief 自包含。**只做 CPU**。
不碰 GPU、不开机、不 SSH、不调 provider、不训练、不碰 holdout/T5、
不 commit、不 push。**不要**写 `r3_r4_jra_clean=true`。

工作目录：`/Users/sunxichen/Projects/agentic-gov-wt-p5-t4-w16-look96`
分支 `p5-t4-w16-look96` @ `4ed407801c7b1bbb457659e5c8a92d349931707c`。
不要切回主树。

并行 W18 改 `r3r4_packet.py`。你 **不要** 改那个文件、不要改
`look_dual.py`、不要改 `launch_p5_t4_phase_look_400.sh`、不要改已签 4800 look 收据。

交付报告：`phase6/handoff/p5_t4_w16_look96_report.md`
末尾必须有 `REPORT_PATH:` 和 `STATUS: PASS|FAIL`。

## 0. 一句话

Owner 已把 E4/E5 look 从 full-300 改成 **96-task stratified × K8 steering**。
你负责：

1. 用现成 `build_panel(seed_root=20260609)` **冻结** 96 面板 manifest（identity-only，
   禁止 first-8-of-membership）。
2. 新模块提供 **`STRATIFIED_96_STEERING_CHECK`** 消费路径；**不要削弱**
   `require_full_panel` / `PASS_VERIFY` / full-300 R2/selector。
3. 把现有 100/200/300 raw ledger **CPU 切片**到同一 96 面板，产出另开的
   96-basis 产物 + 完整 provenance。报告两条轨迹，绝不混线。

## 1. 背景

Plan 030 P5-T4 长程 GRPO。正式科学结论只在 T5/T6。dev look 是 steering。
E4 训完 @ ART 0400。400 look 刚签的是 **4800 eps full-300**，本决策要改成 96，
**未签新收据前不发射**。

仍 binding：每次 look **两臂 fresh**，禁止复用历史 ckpt720。

## 2. 权威文件（先读再写）

1. `phase6/handoff/p5_t4_decision_e4e5_look_96task_20260817.md`
2. `research-proposal/expert-consult-p5-t4-e4e5-look-96task-20260817.md`（§1.2 面板、§3 最小包）
3. `research-proposal/expert-consult-p5-t4-look-baseline-arm-cost-20260817.md`
4. `phase6/plan030_p5_t4_r3r4_packet.py` — `build_panel` / `verify_panel` / `export_collect_schedule`
5. `phase6/plan030_p5_t4_look_freeze.py` — `aggregate_arm_k8` / `pair_arms_to_look_delta`
6. `phase6/plan030_p5_t4_monitor.py` — `analyze_look` / `analyze_looks` / `load_looks_from_dir`
   （默认 `require_full_panel=True`，**不要改这个默认**）
7. Raw ledgers（只读，禁止改）：
   - `phase6/artifacts/plan030_p5_t4_look_step100_live/raw_episodes/`
   - `phase6/artifacts/plan030_p5_t4_look_step200_live/raw_episodes/`
   - `phase6/artifacts/plan030_p5_t4_look_step300_live/raw_episodes/`

## 3. 必须实现

### 3.1 冻结面板

调用 `phase6.plan030_p5_t4_r3r4_packet.build_panel(seed_root=20260609)`。
**不要**自己发明另一种选题。

写出：
`phase6/data/plan030_p5_t4_look_96_v1/panel_manifest.json`
+ sidecar `panel_manifest.json.sha256`

manifest 至少含：

- `protocol_id`: `p5-t4-stratified-96-steering-check-v1`
- `label`: `STRATIFIED_96_STEERING_CHECK`
- `seed_root`: 20260609
- membership path + sha `8fbc21c18950396934cf918f11240436d171601b36d856e2bda2ee09c3191825`
- skeleton sha `c991aeaed07e0045c7d959016700cd2ce685d78bb8ea7723cbc4a780abb022c2`
- schedule sha `458310789ada2f2fb57cb0ab1e6d0b19fa4bbdab1af3460a4af9d3a8acd4b618`
- rank domain `P5T4_R3R4_PANEL_RANK` + greedy family-uniqueness 规则原文
- ordered tasks（task_id, family_id, cell, task_type, terminal, difficulty, skeleton_id, lexical_pack_id, pair pin）
- per-cell=8、12 cells、per-terminal=32、n_tasks=96、n_families=96
- sorted task-id list sha；expert 交叉核：`d05071cc79325c3b571c370833be62d21d07c0bb7545d36ef4b3580676d7a220`
  （newline-terminated sorted task IDs）
- `self_sha256` + file sha

### 3.2 新模块 `phase6/plan030_p5_t4_look_96.py`

CPU-only。提供：

- `build_or_load_manifest` / `verify_manifest`
- `slice_raw_ledger(path, task_ids)`：按 task_id 过滤；每臂必须 **768** 行、每 task **恰好 8 条 valid=true**
- `pair_steering_96(...)`：内部调用 `pair_arms_to_look_delta(..., require_full_panel=False)`，
  然后自己验证 96 形状。**禁止**改 `require_full_panel` 默认。
- `analyze_steering_96(rows_by_step)`：可调用 `analyze_looks(..., require_full_panel=False, require_futility_look=False)`，
  但输出必须带 `label=STRATIFIED_96_STEERING_CHECK`、`not_full_panel_r2=true`、
  `not_a_t5_verdict=true`。R2 结果标 **96-panel advisory tripwire**，不是 frozen full-panel R2。
- `verify_steering_96`：96/12×8/3×32/family-unique/K8/task-set 跨臂相等。
  **不要**叫 `PASS_VERIFY`（那个名字留给 full-300）。用 `PASS_STEERING_96`。
- `extract_r3r4_subset(persist_rows, panel)`：按 `export_collect_schedule` /
  `pair.episode_id` 抽每 task 1 rollout × 2 臂 = 192。缺行 fail-closed。
- CLI：`freeze-manifest` / `slice` / `analyze` / `extract-r3r4` / `verify`

拒绝：task<96、缺 cell、K<8。不要声称 96 能检出 ≤3pp 退化或证明 cell 非坍缩。

### 3.3 切片产物（另开目录，禁止改 full-300 原文件）

`phase6/artifacts/plan030_p5_t4_look_96_steering_v1/`

- `panel_manifest.json`（可复制 data 冻结件）
- `slice/look100/arm_ckpt720_episodes.jsonl` + `arm_0100_episodes.jsonl`
- `slice/look200/arm_ckpt720_episodes.jsonl` + `arm_0200_episodes.jsonl`
- `slice/look300/arm_ckpt720_episodes.jsonl` + `arm_0300_episodes.jsonl`
- `looks/look_step{100,200,300}.jsonl`
- `analysis/analysis_96.json`
- `provenance.json`：源路径+sha、面板 sha、模块 sha、输出 sha、零 outcome-based 剔除

核对：每臂 768、96 task × 8 valid、跨臂 task/episode 集合相等。

分析里写清两条轨迹：

1. full-300：100/200/300（只引用原分析，不改原文件）
2. 96-basis：本切片 100/200/300（400/500 尚未 live）

### 3.4 测试

`tests/unit/test_plan030_p5_t4_look_96.py`

至少：

1. build_panel 96/12/8/96 families；task-id list sha = `d05071cc…`
2. 对 300 ledger 切片 768/8 valid
3. pair 96 行；`pair_arms_to_look_delta(..., require_full_panel=True)` 吃 96 行必须 raise
4. `load_looks_from_dir(..., require_full_panel=True)` 吃 96 look 必须 raise
5. 缺 cell / K<8 / task<96 fail-closed
6. extract 192 条（可用合成 persist + 真实 panel pair pins）

跑：

```
env -u PYTHONPATH uv run pytest tests/unit/test_plan030_p5_t4_look_96.py tests/unit/test_plan030_p5_t4_look_dual.py -q
```

dual 旧测试必须仍绿。新文件 `ruff check` + `mypy --strict`（与既有基线比，不引入新类错误）。

## 4. 允许写 / 禁止写

**允许：** 上列新模块、新测试、`phase6/data/plan030_p5_t4_look_96_v1/**`、
`phase6/artifacts/plan030_p5_t4_look_96_steering_v1/**`、本报告。

**禁止：** 已有 100/200/300 look 产物、已签收据、`look_dual.py`、`r3r4_packet.py`、
`src/agentic_gov/**`、membership、contract 阈值、task board、commit/push。

不要改 `monitor.py` 的 `require_full_panel` 默认。若必须加 96 校验函数，放在 **新模块**。

## 5. 红线

- 不用 membership first-8
- 不混 full-300 与 96 成一条线
- 不写 `r3_r4_jra_clean=true`
- 不削弱 PASS_VERIFY
- 不发明 0400 hash
- 卡住写 `NEEDS_ORCHESTRATOR`

## 6. 完成后

报告含：manifest sha、task-id list sha、切片 sha 表、测试命令/结果。
末尾：

`REPORT_PATH: /Users/sunxichen/Projects/agentic-gov-wt-p5-t4-w16-look96/phase6/handoff/p5_t4_w16_look96_report.md`

`STATUS: PASS` 或 `FAIL`

停。等 orchestrator。
