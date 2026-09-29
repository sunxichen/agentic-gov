# Worker brief — P5-T4 W4: per-episode persist + resume (Rule 8)

你是这个 lane 的唯一实现者。brief 自包含。未授权的事不做。
**禁止 SSH、CUDA、杀主机进程、改拓扑/并发、改 freeze/monitor 科学口径、E2/T5/holdout、commit、push。**

报告写到：`phase6/handoff/p5_t4_w4_look_persist_report.md`

## 0. 一句话

把 look driver 改成：**每完成一条 episode 立刻落一条 JSONL**，并支持中断后续跑（按 `episode_id` skip）。进度必须能从磁盘读出来，不必等整臂结束。

## 1. 为什么现在看不见进度

主机上正在跑的 ckpt720 臂（pid 8944，**不要动它**）用的是 live `run_many`：一次 `asyncio.gather` 全部 2400 集，`run_arm` 要等 gather 返回才写盘。所以：

- `raw_episodes/` 空
- 没有 `arm_ckpt720.status`
- 杀进程 = 从头再跑 2400

committed HEAD 的 CPU 路径其实是顺序 `run_episode` + 每条 `flush`，但 **`raw_path.exists()` 就拒绝覆盖**，所以也没有 resume。

工作树里还有一版未提交的 chunk=64 `run_many`：比「整臂才写」好，但仍是 64 条齐步才落盘，不是「每产生一条落一条」。

## 2. 起点文件（从父工作树拷进本 worktree，不要从 HEAD 空白开始）

父树：`/Users/sunxichen/Projects/agentic-gov`

先复制这些（含未提交 live 路径），再改：

- `phase6/plan030_p5_t4_phase_look.py`
- `phase6/plan030_p5_t4_look_live.py`（未跟踪新文件）
- `tests/unit/test_plan030_p5_t4_phase_look.py`
- 若已有 `tests/unit/test_plan030_p5_t4_look_live.py` 也拷过来

不要改：freeze 数据、`plan030_p5_t4_look_freeze.py`、`plan030_p5_t4_monitor.py`、`plan030_p5_t4_look_serve.py`（除非 import 断了）、launcher 拓扑 env。

## 3. 必须交付的行为

### 3.1 完成一条写一条

- `run_arm` 不得等一个 chunk / 整臂结束后再写。
- live 并发下：16 路 in-flight 时，**谁先完成谁先落盘**，不要等另外 15 条。
- 实现方式：给 `LiveLookRuntime.run_many` / `TwoProcessLookBackend.run_many` 加 `on_episode(row, seed, outcome)` 回调；`_arun_many` 里每条 `await self._arun(...)` 返回后立刻调回调（仍在 semaphore 内或刚出 semaphore 均可，但必须在 `gather` 返回之前）。
- `run_arm` 的回调里：`build_episode_record` → 写 raw 或 invalid → `flush`（建议再 `os.fsync`）→ 更新进度文件。
- 无 `run_many` 的合成 backend 保持逐条 `run_episode` + 立刻写（已有行为）。
- 删掉 `chunk = 64` 这种「先跑完一批再写」的屏障。不要把并发改成 1 来假装逐条落盘。

### 3.2 中断续跑

- 删掉「`raw_path.exists()` → refuse overwrite」。
- 启动时扫描 `raw_episodes/arm_<arm>_episodes.jsonl` **和** `invalid/arm_<arm>_invalid.jsonl`，收集已有 `episode_id`。
- 已出现的 id 不再调用 backend。
- 只 append，禁止改写已有行。
- 二次 `run_arm` 同一 `out_dir` + 同一 schedule：backend 只收到剩余行；最终 jsonl 每个 `episode_id` 恰好一行。
- 全部已完成：不要 `start()` live engines，直接返回 summary（`resumed_from` / `skipped` 字段）。
- 损坏行：中间行 JSON 坏了 → fail-closed。仅最后一行不完整（崩溃写到一半）→ truncate 该行，不当作完成。
- 同一 `episode_id` 同时出现在 raw 和 invalid → fail-closed。

### 3.3 进度文件

每次成功落一条就原子更新：

`out_dir/arm_<arm>.progress.json`

字段至少：`arm`, `scheduled`, `done`, `valid`, `invalid`, `remaining`, `resumed_from`, `last_episode_id`, `updated_at`（UTC ISO8601）。`tmp` + `replace`。

`run_arm` 的返回 dict 加上 `resumed_from` / `skipped` / `progress_file`。

## 4. 测试（必须红→绿，CPU only）

在 `tests/unit/test_plan030_p5_t4_phase_look.py`（或同目录新文件）加：

1. **完成即可见**：backend 在第 N 条之后 raise；jsonl 里已经有前 N-1 条；progress `done == N-1`。
2. **resume**：先跑 4 条里的 2 条（预写 ledger 或用会在中途挂的 backend），再 `run_arm`；backend 只被叫剩余 2 次；4 个 id 各一行，无重复。
3. **invalid 也算完成**：invalid 行进 invalid 文件；resume 不再跑该 id。
4. **并发完成顺序**：带 `run_many` + `on_episode` 的 fake backend，后排队的先完成；jsonl 第一行是先完成的那条，不是 schedule 第一行。
5. **全完成再跑**：backend 0 次调用，不报 overwrite。
6. **截断最后一行**：文件末尾半截 JSON；resume 丢掉它并重跑该 id。
7. 原有 seed / pair / invalid-not-scored / launcher / no-trainer 测试必须仍绿。

`LiveLookRuntime` 的回调测试用 fake，不要 import vLLM。

## 5. 禁止

- 不要改 reward / JRA / seed 消费合同 / W1 `aggregate_arm_k8` / pair 口径。
- 不要把 `LOOK_EPISODE_CONCURRENCY` 改成 1。
- 不要杀、resume、或重新 launch 主机 720 臂。
- 不要 commit / push。
- 不要 SSH。

## 6. 报告

`phase6/handoff/p5_t4_w4_look_persist_report.md`：改了什么、测试命令与结果、resume 语义、进度文件路径、已知限制（正在跑的 720 进程吃不到这次改动，除非它自己结束或被新代码 relaunch）。
