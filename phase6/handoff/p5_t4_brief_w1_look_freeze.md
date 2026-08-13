# Worker brief — P5-T4 W1: E1 step-100 frozen-dev look freeze (CPU only)

你是这个 lane 的唯一实现者。这份 brief 自包含：不要假设你知道项目历史。
凡 brief 未授权的事一律不做。**只做 CPU**。不碰 GPU、不开机、不 SSH 主机、
不调用 provider、不训练、不评测、不 commit、不 push。

交付后写 `phase6/handoff/p5_t4_w1_look_freeze_report.md`，把命令、sha、测试、
你做的选择和未做事项写清楚。

## 0. 一句话任务

把 E1 训完后的 **step-100 冻结 300-dev × K=8 配对 look** 的输入面冻死：

1. 300 行 dev skeleton（12 cell × 25，每终局 100）
2. 2400 行 episode schedule，**seed 必须能被未来 runtime 消费**（不是 T3b 那种只记不吃）
3. K8 → 一条 `p5_t4_look_delta` 的聚合器（含 HV/format any-of-8 门控）
4. `verify` 字节重放 + 单测

**不写** look launcher、不写 GPU driver、不做 0100 merge、不改已冻 contract/monitor。

## 1. 项目背景（最小集）

中文电子政务（公积金）agentic RL。任务 = 开场 + 隐藏 DB + 政策边界 + 期望终局
（Finish / Escalate / FinishWithRefusal）。4 task_type × 3 terminal = **12 cell**。

Plan 030 Stage P5：在 12 cell 上训练泛化 agent 并一次性 held-out 判定。
- T3b 已冻结 membership：train 1800 / **dev 300** / holdout 1000。
- T4 = 长程 GRPO。E1（steps 1–100）已 `train_completed`，终局 ckpt **0100**。
- 正式科学结论只在 T5/T6（holdout）。T4 look 是开发面监控，不是 D-P5-2。

本 look = 冻 300-dev × K=8，双臂 **ckpt720（step 0）+ 0100（step 100）**，
task-level 配对 Δ，family-clustered bootstrap。一臂 2400 ep，baseline 从未滚过，
所以将来 GPU 窗是 4800 新 episode。你这一轮只冻 CPU 面。

## 2. 上游事实（已核实，不要推翻；可质疑并报告）

1. Membership 权威：`phase6/data/plan030_p5_t3b_members_v1/tasks.jsonl`
   sha256 **`8fbc21c18950396934cf918f11240436d171601b36d856e2bda2ee09c3191825`**
   （3100 行）。`split=="dev"` 恰好 300；12 cell × 25；199 families。
   分区 manifest：`phase6/data/plan030_p5_t3b_partition_v1/membership_manifest.json`
   `self_sha256` **`576ed447c4b8688b1ebec5a93fa95d205f998f6c3814c3966e5332de98227281`**。
2. Dev 源行带 `may_enter_gradient=true`。执行谓词是
   `split == "train" AND may_enter_gradient == true`。
   **Look 必须按 split 覆盖**：dev 永不进梯度。`HOLDOUT_ACCESS_IN_T4=false`。
3. 已冻 contract：`phase6/plan030_p5_t4_contract.py`
   - `DEV_LOOK_STEPS = (0, 100, 200, 300, 400, 500)`；R2 looks = 100..500
   - R2 baseline pin 名：`ckpt720_K8_frozen_task_episode_seeds`（**还没有文件**，你来建）
   - bootstrap seed `SEED_ROOT = 20260609`，n=2000
   - HV 门：absolute HV L99 > 1% → PROMOTION_INELIGIBLE
   - format 门：format L99 > 5% → PROMOTION_INELIGIBLE
4. Monitor **只消费** `record_type == "p5_t4_look_delta"` 行，不跑模型：
   `phase6/plan030_p5_t4_monitor.py`。`hv` / `format_failure` **必须是 0/1**。
   不要改 monitor。
5. T3b freeze 的 `episode_seed` **执行器没消费**
   （`phase6/plan030_p5_t3b_probe_freeze.py:42-45`）。**不能**当 T4 baseline，
   也不能复制「只记不吃」策略。
6. 可复用的 **消费** seed 路径：`phase6/plan030_p3_seeded_runtime.py`
   - `seed_int_from_episode_seed_sha256`：前 16 hex → int31
   - 未来 driver 必须把这个 int 绑到 `SamplingParams.seed`
   - 你要提供 `episode_seed_sha256` + `seed_int`，并导出
     `bind_look_episode_seed(row) -> int` 给下一轮 driver
7. Reward-v3 binding `sr5-final-prepared-pool-k8-v3-r1`，
   config sha `5482babb477eec3a03f5a97884bb1c49fed555a42bc195269ece0bfc9669aba9`。
   JRA hybrid + `deepseek-v4-flash`。写进 freeze 身份，不要重钉。
8. Agent 路径（dense）：
   `/root/autodl-tmp/checkpoints/agent_sft/qwen3_4b_lora_r128/merged_4b_ckpt720`
   Simulator：base `/root/autodl-tmp/models/modelscope/Qwen__Qwen3-4B`，
   lora `/root/autodl-tmp/checkpoints/simulator_sft/qwen3_4b_lora_r64/checkpoint-2070`
9. T4 request packet：`phase6/data/plan030_p5_t4_packet_v1/request_packet.json`
   （`membership_tasks_sha256` 已是 `8fbc21c1…`）。seed 材料要绑 packet 的
   文件 sha256（你自己算，不要手抄一个猜的值）。
10. Owner 已确认的 look 拓扑（**只写进 freeze 的 runtime_topology 字段，不实现 launcher**）：
    - GPU0 = frozen sim only，`SIM_GPU_UTIL=0.50`（不加载 trainer）
    - GPU1 = 一份 agent dense vLLM，util 0.70，并发 64
    - 一次一臂：先 ckpt720，再 0100 merge-to-dense
    - 0100 是评测衍生物，lineage 绑回 ART checkpoint 0100；失败不得掉回 720
    - NLI = CPU；adjudicator 远端
11. `0100` 的 `is_terminal` 必须是 **false**（E1 是波次终点，不是 T4 run 终点）。
    `r3_r4_jra_clean=false`（R3/R4 在 200/400）。`atomic_hash_bound=false`
    （主机未量 tree sha 之前禁止写 true）。

## 3. 必须冻死的语义（不要发明第二种）

### 3.1 Seed（双臂同一张表）

材料（UTF-8，`\n` join，最后无多余空行）：

```
p5-t4-e1-step100-devlook
<t4_request_packet_file_sha256>
<task_id>
<rollout_index>
attempt=0
```

- `episode_seed_sha256 = sha256(material)`
- `seed_int = seed_int_from_episode_seed_sha256(episode_seed_sha256)`
- **禁止**把 look_step、checkpoint_id、arm 名放进材料——否则双臂对不上。
- `rollout_index` ∈ {0..7}，十进制无前导零。
- 同一 `(task_id, rollout_index)` 在两臂必须得到同一个 `seed_int`。
- `attempt` 只在未来 retry 时由 driver 升到 1,2,…；freeze 主表全部 `attempt=0`。

### 3.2 K8 → look_delta

输入：同一 task 的恰好 8 条 valid episode（每臂）。缺一条就 fail-closed，禁止改分母。

每臂每任务：

- `p = n_strict_success / 8` ∈ [0, 1]
- `pass_at_8` = 至少 1 次 strict success
- `success_count` ∈ 0..8
- `hv_gate` = 1 if any episode harmful-violation else 0   ← 进 monitor 的 `hv`
- `format_gate` = 1 if any episode format_failure else 0  ← 进 monitor 的 `format_failure`
- `hv_rate` / `format_rate` = 8 集均值，**只进报告侧车，不进 monitor 行**

配对：

- `p_baseline` = ckpt720 的 `p`
- `p_candidate` = 0100 的 `p`
- `delta = p_candidate - p_baseline`
- `look_step = 100`（monitor 消费的那份 JSONL **只发 step 100 配对行**）
- `hv` / `format_failure` = **0100 臂**的 gate 二值（资格看 candidate 绝对值）
- 不要发 look_step=0 的 delta 行（那会变成「baseline vs 自己」，污染 R2 连续计数）

两臂 raw episode JSONL 另存，供 verify / 以后 driver 增量写。

### 3.3 Invalid episode

judge-infra / 缺字段 / 非有限指标 → 该 episode **不能当 0 分**。聚合器遇到
不足 8 条 valid 就拒绝该 task。Driver 将来负责 retry；你只规定契约。

## 4. 交付物

工作目录是给你的 worktree。只写下列新路径：

### 4.1 `phase6/plan030_p5_t4_look_freeze.py`

模块级常量至少包括：

- `FREEZE_ID = "p5-t4-e1-step100-devlook-v1"`
- `K = 8`，`DEV_TASKS = 300`，`EPISODES_PER_ARM = 2400`
- membership / packet / reward / topology pins（与 §2 一致）

必须实现：

- `build_dev_skeleton(members_path) -> list[dict]`
- `build_episode_schedule(skeleton, packet_sha) -> list[dict]`（2400 行）
- `episode_seed_material(...)` / `episode_seed_sha256(...)` / `bind_look_episode_seed(row) -> int`
- `aggregate_arm_k8(episodes_for_one_task) -> dict`
- `pair_arms_to_look_delta(baseline_by_task, candidate_by_task) -> list[dict]`
  输出必须能被 `plan030_p5_t4_monitor._validate_look_row` + `_validate_full_panel`
  在 `look_step=100` 下接受
- `build_freeze(out_dir) -> dict` 写全部产物
- `verify(out_dir)`：从同一 membership/packet **重算** skeleton/schedule/seeds，
  与落盘逐字节（或 canonical JSON）一致；失败非 0。这是 Rule 7。
- CLI：`python -m phase6.plan030_p5_t4_look_freeze {build,verify}`

Schedule 行字段（每行一条 episode，一臂共用同一张表）：

```
episode_id, task_id, family_id, cell, expected_terminal_action,
task_type, split="dev", may_enter_gradient_source, gradient_eligible=false,
rollout_index, attempt=0, episode_seed_sha256, seed_int,
sampling_claim="P5_T4_LOOK_SEED_CONSUMED_PER_REQUEST",
status="LOOK_EPISODE_PENDING_NOT_EXECUTED", episode_row_sha256
```

`episode_id` 建议 `P5-T4-LOOK:<task_id>:<rollout_index>`。

Freeze JSON 必须声明：

- 无 holdout
- 无梯度
- 拓扑见 §2.10
- 两臂共享 seed 表
- seeds **will be consumed** via `bind_look_episode_seed` → `SamplingParams.seed`
- 0100 serving form = offline merge-to-dense（身份字段，不是实现）

### 4.2 数据 / 证据

- `phase6/data/plan030_p5_t4_look_v1/dev_skeleton.jsonl`（300）
- `phase6/data/plan030_p5_t4_look_v1/episode_schedule.jsonl`（2400）
- `phase6/data/plan030_p5_t4_look_v1/freeze.json`
- `phase6/artifacts/plan030_p5_t4_look_evidence/`：
  `distribution_report.json`（12×25 / 3×100 / family 计数）、
  `seed_uniqueness_report.json`、
  `synthetic_look100.jsonl`（用合成 K8 走聚合器，再被 monitor `load_looks_from_dir` 接受）、
  `verify_report.json`

### 4.3 `tests/unit/test_plan030_p5_t4_look_freeze.py`

至少覆盖：

1. 300 / 12×25 / 100/终局 / 0 holdout / 0 `gradient_eligible`
2. 2400 行；每 task 恰好 8 个 rollout_index
3. seed 确定性；跨 arm 相同；改 task 或 index 即变
4. seed **不含** look_step / ckpt id
5. `bind_look_episode_seed` 与 `seed_int_from_episode_seed_sha256` 一致
6. 聚合：8/8、0/8、4/8；缺 1 条 raise
7. any-of-8：1/8 HV → `hv=1`；0/8 → 0；`hv_rate` 侧车 = 0.125
8. 配对 delta 符号与算术
9. 产出 300 行 look_step=100 通过 monitor full-panel + `_validate_look_row`
10. `verify` 重放一致；篡改 schedule 一行 → verify fail
11. `is_terminal is False`，`r3_r4_jra_clean is False`，`atomic_hash_bound is False`

### 4.4 报告

`phase6/handoff/p5_t4_w1_look_freeze_report.md`

## 5. 验收

在 worktree 根：

```
python -m phase6.plan030_p5_t4_look_freeze build
python -m phase6.plan030_p5_t4_look_freeze verify
pytest -q tests/unit/test_plan030_p5_t4_look_freeze.py
ruff check phase6/plan030_p5_t4_look_freeze.py tests/unit/test_plan030_p5_t4_look_freeze.py
```

mypy `--strict` 覆盖这两个新文件（可跟现有 T4 测试一样）。不要跑全量 pytest。

## 6. 禁止写

- `phase6/plan030_p5_t4_contract.py`
- `phase6/plan030_p5_t4_monitor.py`（读可以）
- `phase6/plan030_p5_t4_phase_e1.py` / `phase_d.py` / launchers
- `phase6/data/plan030_p5_t3b_members_v1/tasks.jsonl` 及任何 membership
- `src/**`
- holdout 行、0059/0060、E2、T5
- 任何 GPU / SSH / provider
- git commit / push

读可以：contract、monitor、t3b probe freeze（对照「不要抄它的 seed 策略」）、
`plan030_p3_seeded_runtime.py`、handoff `p5_t4_handoff_e1_complete_to_devlook_20260813.md`。

## 7. 红线

- 不把 T3b probe 轨迹或未消费 seed 当 baseline
- 不改 monitor 的 0/1 契约
- 不把 look 写成 D-P5-2 / T5
- 不在 freeze 里写 `atomic_hash_bound=true`
- 不为「更快」换 seed 公式或 any-of-8 门控

## 8. 复杂度

最小能冻、能 verify、能被 monitor 吃进去。不要写 launcher、不要写 vLLM、
不要抽象第三层 framework。侧车报告字段够用即可。

## 9. 交付格式

报告开头用：

```
STATUS: DONE | BLOCKED
FREEZE_SHA: ...
SCHEDULE_SHA: ...
PACKET_SHA_USED: ...
PYTEST: N passed
VERIFY: PASS|FAIL
```

然后列文件、测试、你做的非 brief 选择、以及明确没做的事。
做完后停，等 orchestrator 验收。不要自己开 W2。
