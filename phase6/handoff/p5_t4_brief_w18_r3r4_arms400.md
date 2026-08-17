# Worker brief — P5-T4 W18: R3/R4@400 ride-look + ARMS 0400 + persist fields

你是这个 lane 的唯一实现者。这份 brief 自包含。**只做 CPU**。
不碰 GPU、不开机、不 SSH、不调 provider、不训练、不碰 holdout/T5、
不 commit、不 push。**不要**写 `r3_r4_jra_clean=true`。

工作目录：`/Users/sunxichen/Projects/agentic-gov-wt-p5-t4-w18-r3r4`
分支 `p5-t4-w18-r3r4` @ `4ed407801c7b1bbb457659e5c8a92d349931707c`。
不要切回主树。

并行 W16 写 look_96 模块。你 **不要** 写 `plan030_p5_t4_look_96.py`、
不要改 look_dual / look launcher / 已签 look 收据 / 100/200/300 look 产物。

交付：`phase6/handoff/p5_t4_w18_r3r4_report.md`
末尾 `REPORT_PATH:` 和 `STATUS: PASS|FAIL`。

## 0. 一句话

E4/E5 look 改 96-task。R3/R4@400 **骑 look**：从 K8 完整轨迹抽
`export_collect_schedule` 钉死的 192 条（每 task 每臂 1 rollout）。
当前 `ARMS=("ckpt720","0200")` 是 step-200 常数，400 必须能声明
`("ckpt720","0400")`。并保证 400 persist 含 R4 检测器所需字段
（step-200 有 vacuous/缺字段问题）。

## 1. 权威

- `phase6/handoff/p5_t4_decision_e4e5_look_96task_20260817.md`
- `research-proposal/expert-consult-p5-t4-e4e5-look-96task-20260817.md` §6
- `phase6/plan030_p5_t4_r3r4_packet.py` 全文（尤其 `ARMS`、`build_blind_key`、
  `export_collect_schedule`、`derive_r4_streams`、`enrich_persist_row`、
  `validate_trajectory_record`）
- `phase6/handoff/p5_t4_r3r4_step200_disposition_20260815.md`
- `tests/unit/test_plan030_p5_t4_r3r4_packet.py`（必须仍绿）

## 2. 必须做

### 2.1 ARMS 参数化（加性，不破坏 200）

保留 `ARMS = ("ckpt720", "0200")` 作为 **step-200 默认**（旧测试继续过）。

新增：

```
ARMS_STEP200 = ("ckpt720", "0200")
ARMS_STEP400 = ("ckpt720", "0400")

def arms_for_look_step(look_step: int) -> tuple[str, ...]:
    200 -> ARMS_STEP200
    400 -> ARMS_STEP400
    其他 fail-closed
```

`build_blind_key` / `build_reviewer_rows` / `export_collect_schedule` /
任何按臂展开 192 槽的函数：加可选 `arms=` 或 `look_step=`，**默认仍 200**。

`build_panel` 的 trajectories 计数仍是 96×2，与臂名字无关。

### 2.2 从 look persist 抽 192

新增 `extract_r3r4_collect_from_look_persist(persist_rows, *, look_step=400, seed_root=20260609)`：

- 用 `build_panel` + `export_collect_schedule` 拿 96 个钉死的 `episode_id`
- 每个 (task, arm in arms_for_look_step(400)) 必须命中恰好一条 persist
- persist 用 `episode_id` 对齐（不要猜 rollout 后缀）
- 缺 / 无效 / 缺 `full_trajectory` → fail-closed
- 返回 192 行 + 校验报告（task=96, arms=2, episode_id 集合 == collect schedule）

可以放在 `r3r4_packet.py`。

### 2.3 R4 字段不再 vacuous

新增 `assert_persist_has_r4_inputs(row)`：

valid persist 必须有非空 `full_trajectory.turns`（list），且能抽出
dialogue turns（`content`/`text`）和（若有）tool 轮。
`full_trajectory.judge` 必须是 object（可空字段但不能缺 key 到无法 enrich）。

文档注释写清：400 look 的 `pack_full_trajectory` + fail-closed sidecar
就是 R4 输入；`enrich_persist_row` 从 turns 派生 disclosure/instruction/persona
事件。step-200 缺流时 scan 是 vacuous；400 缺 turns 必须拒，不能当 0 事件 PASS。

不要改 step-200 已发布产物。

### 2.4 测试

在 `tests/unit/test_plan030_p5_t4_r3r4_packet.py` **追加**（不改旧断言）：

1. `arms_for_look_step(200)==("ckpt720","0200")`；`(400)==("ckpt720","0400")`
2. `build_blind_key(..., look_step=400)` 192 槽臂集合是 ckpt720+0400
3. extract：合成 96×8 persist 只抽 pair pin 的那 192
4. persist 缺 turns → assert_persist_has_r4_inputs raise
5. 全部旧测试仍绿

```
env -u PYTHONPATH uv run pytest tests/unit/test_plan030_p5_t4_r3r4_packet.py -q
```

## 3. 允许 / 禁止

**允许：** `phase6/plan030_p5_t4_r3r4_packet.py`、
`tests/unit/test_plan030_p5_t4_r3r4_packet.py`、本报告。

**禁止：** look 产物、收据、look_96、look_dual、launcher、membership、
contract 阈值、`r3_r4_jra_clean=true`、commit/push、CUDA。

## 4. 红线

- 不把 ARMS 全局改成只有 0400（会弄坏 200）
- 不声称 R3/R4 已过
- 不发射 look / 不审稿
- 卡住写 `NEEDS_ORCHESTRATOR`

## 5. 完成后

报告写清改了哪些函数、测试结果。末尾：

`REPORT_PATH: /Users/sunxichen/Projects/agentic-gov-wt-p5-t4-w18-r3r4/phase6/handoff/p5_t4_w18_r3r4_report.md`

`STATUS: PASS|FAIL`

停。
