# Worker brief — P5-T4 W8: step-200 look T3b-style dual-worker (CPU only)

你是这个 lane 的唯一实现者。brief 自包含。未授权的事不做。
**只做 CPU。** 不 SSH、不 CUDA、不开机、不训练、不评测、不 commit、不 push。
不改 E2 **训练** 拓扑。不改 step-100 look 的 eval-dedicated 行为。

报告：`phase6/handoff/p5_t4_w8_look200_dual_report.md`
末尾必须有 `REPORT_PATH: <绝对路径>` 和 `STATUS: PASS|FAIL`。

## 0. 一句话

为 **step-200 look** 做一套 **T3b 式双 worker** 评测栈（CPU 可测）：

- 每张卡 = 该臂 **dense agent + frozen sim**（同卡，不是拆卡）
- 300 个任务按 **整组 K8** 切成 150 + 150
- 仍一次一臂：ckpt720 → **0200** merge-to-dense
- step-100 的 `LiveLookRuntime`（GPU0 sim / GPU1 agent）**保持能跑、测仍绿**

不实现 0200 的真实 merge，不跑 GPU，不写 R3/R4，不实现 attribution sidecar。

## 1. 项目背景（最小集）

中文电子政务 agentic RL。P5-T4 长程 GRPO。
E1（1–100）已训完。step-100 look 已用 **eval dedicated** 测完（GPU0 只 sim，GPU1 只 agent，一次一臂，~11 ep/min）。
E2 训练（101–200）仍是 **ART dedicated**，本 lane **禁止动训练代码**。
Owner 2026-08-14 拍板：**只改 200 look** 为 T3b 式双 worker（T3b probe ~15 ep/min）。
200 的候选 ckpt 是 **ART 0200**（E2 训完才有），不是 0100。
dense 仍是 eval 导数；失败不得掉回 ckpt720。

正式科学结论只在 T5/T6。本 look 与 step-100 同一 freeze 骨架 / 同一 seed 表。

## 2. 上游事实（不要推翻）

1. 你的 worktree 应从主树 **当前工作副本** 起步（见 §8），不是干净 `39cdf45`。
   主树已合入 W5（`atomic_hash_bound` + `look_step`）和 W6（`merge_api` 按 hook）。
2. Membership / seeds：
   - `phase6/data/plan030_p5_t3b_members_v1/tasks.jsonl` sha `8fbc21c1…`
   - look freeze `phase6/data/plan030_p5_t4_look_v1/` ，`FREEZE_SHA` / `self_sha256` `59c08f96…`
   - seed 材料 **不含** look_step / checkpoint_id / arm → 200 复用同一 2400 行 schedule
3. 已发布 step-100 产物 **禁止改字节**：
   - `phase6/artifacts/plan030_p5_t4_look_step100_live/**`（含 `look_step100.jsonl` `e9d85702…`、
     `analysis.json` `fef7956d…`、`0100_lineage.json` `1f8d4649…`）
4. 现有 eval-dedicated 实现（**200 不要走这条**，也 **不要改坏它**）：
   - `phase6/plan030_p5_t4_look_live.py`：`LiveLookRuntime` 钉 GPU0 sim + `CUDA_VISIBLE_DEVICES=1` agent
   - `phase6/cuda-packets/P5-T4-GRPO/launch_p5_t4_phase_look.sh`：只认 `phase_E1_look_step100`、臂 `ckpt720|0100`
5. T3b 参考（可抄分片语义，**不要 import 当 look 执行器**）：
   - `phase6/plan030_p5_t3b_probe_freeze.py::deterministic_two_worker_partition`
     ：按 schedule 里 candidate 首次出现顺序切半，**整组 K 留在同一 shard**，两半 episode 数必须相等
   - `phase6/plan030_p5_t3b_probe_executor.py::P5T3BVllmEpisodeExecutor`
     ：同卡 `VllmAgentBackend`（dense，`lora_path=None`）+ `FrozenSimulatorBackend`，
     util 大约 agent 0.45 / sim 0.30，concurrency 默认 8
   - T3b executor **写死 ckpt720、禁 LoRA、seed 只记不吃** → 不能当 T4 look 用
6. T4 look **必须吃 seed**：`bind_look_episode_seed(row) -> int -> SamplingParams.seed`
   （`plan030_p3_seeded_runtime.set_request_seed` / `SeededVllmAgentBackend`）
7. Persist（已有，要复用）：`phase_look.run_arm` 逐条 JSONL + `episode_id` resume + `arm_<arm>.progress.json`
8. Pair：`pair_arms_to_look` 已支持 `look_step` 与 lineage；`checkpoint_id` **仍写死 0100**，你要参数化。
9. 臂文件名今天是 `arm_0100_episodes.jsonl`。200 候选臂名用 **`0200`**，文件
   `arm_0200_episodes.jsonl`。baseline 仍 `ckpt720`。
10. NLI = CPU；adjudicator = `deepseek-v4-flash`；reward v3 binding 不变。

## 3. 必须交付的行为

### 3.1 分片（整组 K8）

对 300 个 dev `task_id`（或 schedule 里首次出现顺序，与 T3b 相同精神）：

- shard 0 = 前 150 个任务的全部 8 条 = 1200 episode
- shard 1 = 后 150 个任务的全部 8 条 = 1200 episode
- 同一 `task_id` 的 8 条 **禁止**拆到两卡
- 两 shard 交集空、并集 = 该臂 2400
- 奇数任务数 → fail-closed（300 是偶数，测试里用 2/4 个任务即可）
- 函数纯、确定性、可单测。不要调用 T3b freeze 的 `FreezeContract` 类型（look schedule 字段不同）；**重写一个 look 版**。

### 3.2 单卡 worker（T3b 式，CPU 可假后端）

新模块（建议名，可微调）：

`phase6/plan030_p5_t4_look_dual.py`

- 一个进程占 **一张** GPU：`CUDA_VISIBLE_DEVICES` = shard（0 或 1）
- 同进程：dense agent + frozen sim（对标 T3b `FrozenSimulatorBackend` + agent，**不是** HTTP sim 占满另一张卡）
- `lora_path=None`（serve 的是 merge-to-dense）
- 默认 util：**agent 0.45 / sim 0.30**（T3b 同卡实证）；concurrency **每卡 8**（不要把拆卡的 64 抄过来）
- 必须走 `bind_look_episode_seed`；禁止 T3b「只记不吃」
- `--agent-path` 指向该臂 dense 树；臂 `0200` 的 path 若解析到 ckpt720 → `REFUSES_SILENT_FALLBACK_TO_CKPT720`
- 不在模块 import 时 load 模型。真 vLLM 只在显式 live/execute 门打开时建（照抄 `look_live.py` 的 `PLAN030_P5_T4_LOOK_LIVE_ENGINES=1` 或给 dual 一个平行门）
- CPU 测试用 **假 backend**（已有 `phase_look` 合成 backend / 回调）。不要在 CI 里 import vLLM

### 3.3 落盘与双进程

两张卡是 **两个进程**，不要在一个进程里占两张卡。

推荐（简单、可测）：

- shard 0 写 `raw_episodes/arm_<arm>_shard0_episodes.jsonl`（invalid 同理）
- shard 1 写 `..._shard1_...`
- `merge_arm_shards(out_dir, arm)`：拼成 `arm_<arm>_episodes.jsonl`
  - 重复 `episode_id` → fail-closed
  - 缺 episode（非 resume 中途）→ pair 时仍走现有「不足 8 条 fail-closed」
- 每个 shard 自己的 `arm_<arm>.shard{N}.progress.json`
- resume：按该 shard 自己的 jsonl skip

也可以让每个进程调用现有 `run_arm`，传入 **该 shard 的 rows**，`arm` 用
`0200` / `ckpt720`，但 **out 文件不要互相覆盖**。不要两个进程 append 同一文件。

`pair_arms_to_look` 只吃 merge 后的 `arm_ckpt720_episodes.jsonl` + `arm_0200_episodes.jsonl`。

### 3.4 200 配对身份

- `pair_arms_to_look_delta` / `pair_arms_to_look` 增加可选
  `checkpoint_id: str = CANDIDATE_CHECKPOINT_ID`（默认仍 `"0100"`，step-100 测试不改）
- 200 路径传 `look_step=200`、`checkpoint_id="0200"`、臂 `0200`
- 提供 lineage 时仍走 W5 的 `verify_lineage` 门（0200 lineage 文件现在还不存在；测试用假 receipt，字段按 `look_serve.verify_lineage` 要求造）
- **不要**改写 `phase6/data/plan030_p5_t4_look_v1/freeze.json` 的字节（step-100 freeze 身份）
- **不要**改 `RUNTIME_TOPOLOGY` 常量来冒充 step-100 已是 dual（那是历史声明）

### 3.5 200 launcher（新文件，别改坏 100 的脚本）

新建：

`phase6/cuda-packets/P5-T4-GRPO/launch_p5_t4_phase_look_200.sh`

- 门：owner receipt + 双 env + `--i-have-owner-approval`（照抄 100 脚本结构）
- L2 认 E2 **草稿或签字版** 里 `look_step200 is true` 且 `t5_holdout is false` 且 `holdout_access is false`
  - **不要**要求 `phase_E1_look_step100`
  - **不要**要求 `training is false`（E2 receipt 里 training=true 是训 101–200；look 脚本仍不得设训练 env）
  - 拒绝 `train_from_dense_merge is true` / `promote_0100_to_t5 is true`（若字段存在）
- dry-run：CPU preflight，打印拓扑 = dual worker，**0 CUDA**
- execute（仅结构，CPU 机上仍 fail-closed）：需要
  `PLAN030_P5_T4_PHASE_LOOK_EXECUTE=1` + `--arm ckpt720|0200` + `--agent-path` + `--shard 0|1`
- 默认 `LOOK_OUT_DIR` 与 step-100 **分开**，例如
  `/root/autodl-tmp/agentic-gov-runs/p5-t4/look-step200`
- **禁止** export ART dedicated / trainer GPU 变量
- 不在脚本里启动训练

`phase_look` CLI 增加（或平行子命令）能被该脚本调用的入口：
`--look-step 200 --arm ckpt720|0200 --shard 0|1 --agent-path PATH`

### 3.6 step-100 回归

这些必须仍绿、语义不变：

- `tests/unit/test_plan030_p5_t4_look_freeze.py`
- `tests/unit/test_plan030_p5_t4_phase_look.py`（含 W5 新测试）
- `launch_p5_t4_phase_look.sh` 仍只授权 step-100 / 臂 0100

## 4. 允许写 / 禁止写

**允许写：**

- `phase6/plan030_p5_t4_look_dual.py`（新）
- `phase6/cuda-packets/P5-T4-GRPO/launch_p5_t4_phase_look_200.sh`（新）
- `phase6/plan030_p5_t4_phase_look.py`（加 200/0200/shard 入口；不要拆掉 100 路径）
- `phase6/plan030_p5_t4_look_freeze.py`（只加 `checkpoint_id` 可选参数；默认 0100）
- `tests/unit/test_plan030_p5_t4_look_dual.py`（新）
- `tests/unit/test_plan030_p5_t4_look_freeze.py` / `test_plan030_p5_t4_phase_look.py`（只加测试）
- `phase6/handoff/p5_t4_w8_look200_dual_report.md`

**禁止写：**

- `phase6/plan030_p5_t4_look_live.py`（step-100 引擎）
- `launch_p5_t4_phase_look.sh`（100 脚本）
- `plan030_p5_t4_look_serve.py` / 真实 merge
- `plan030_p5_t4_train_driver.py` / `phase_e1.py` / `phase_d.py` / ART
- `plan030_p5_t4_monitor.py` 阈值、`contract.py`、membership、holdout
- E2 receipt JSON（orchestrator 改）
- `plan030_p5_t4_look_step100_live/**` 已有文件
- `src/agentic_gov/**`、task board

## 5. 测试（红→绿，CPU only）

`tests/unit/test_plan030_p5_t4_look_dual.py` 至少：

1. **分片**：6 个任务 × K8 → shard 各 3 任务 / 24 ep；无交叉；同 task 不拆。
2. **奇数任务 fail-closed**。
3. **双 shard 落盘 + merge**：两个假 backend 各跑一 shard；merge 后每 `episode_id` 一行；`pair` 在 `look_step=200`、`checkpoint_id=0200` 下能吃（可用 `require_full_panel=False` 的小面板）。
4. **0200 不得落成 0100 文件名 / checkpoint_id**。
5. **fallback**：臂 0200 + agent_path=ckpt720 → raise，不写成功行。
6. **resume**：shard0 已有 2 条；再跑只调剩余；不改已有行。
7. **step-100 默认**：不传新参数时 `checkpoint_id` 仍是 0100；旧测试全绿。

再跑：

```
pytest tests/unit/test_plan030_p5_t4_look_dual.py \
       tests/unit/test_plan030_p5_t4_look_freeze.py \
       tests/unit/test_plan030_p5_t4_phase_look.py -q
```

不要跑全库。不要 load 4B。

## 6. 红线

- 不改 E2 训练拓扑、不改 step-100 已测 look、不重跑 44 条、不改门。
- 不把 64 并发抄到同卡 dual（每卡 8）。
- 不两臂同时跑、不把同一任务的 K8 拆卡。
- 不 commit / push / SSH / CUDA。
- 发现 pin 冲突：停下来写报告。

## 7. 交付

1. 代码 + 测试 + 200 launcher。
2. 报告写清：分片规则、文件布局、与 T3b / step-100 的差异、测试命令、未做事项（0200 merge、R3/R4、sidecar、GPU smoke）。
3. 停在 idle，不关 pane。

## 8. 工作树起点

父树：`/Users/sunxichen/Projects/agentic-gov`（有未提交的 W5/W6）。
创建后若这些文件比 HEAD 新，**从父树拷过来再改**（不要从干净 HEAD 把 W5 接线丢掉）：

- `phase6/plan030_p5_t4_look_freeze.py`
- `phase6/plan030_p5_t4_phase_look.py`
- `phase6/plan030_p5_t4_look_serve.py`
- `tests/unit/test_plan030_p5_t4_look_freeze.py`
- `tests/unit/test_plan030_p5_t4_phase_look.py`
- `tests/unit/test_plan030_p5_t4_look_serve.py`

本 brief 已放在 worktree 的 `phase6/handoff/`。
