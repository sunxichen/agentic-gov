# P5-T4 W26b — 独立 review：T5 live 后端 start 失败兜底（run_many/_new_runtime 清理守卫）

> Reviewer: w26-review（独立 agent，CPU 只读）· Orchestrator 复核。审查对象：worktree
> `p5-t4-w26b-t5`（基于 5e58526，HEAD 807cd08）。

## 0. 背景（GPU 主机实证）

两轮双布局冒烟确认：`LiveLookRuntime.start()` 中途抛错（第一轮 adjudicator env gate、
第二轮 agent 引擎 init OOM）时，`_new_runtime` 直接传播异常，`run_many` 的 try/finally
从未持有 runtime → 已启动的 sim server + EngineCore 子进程成为孤儿，占 GPU ~22.9 GiB，
毒化下一个 layout/下一个 arm（第二轮 layout-1 agent 死于残留：Free memory cuda:0
24.64/47.37 < needed 33.16）。孤儿已手动清理（APIServer + VLLM::EngineCore 分开 kill）。

## 1. 修复内容（+7/-2 与 +2 行守卫，仅 T5LiveBackend，plan030_p5_t4_t5.py）

1. `_new_runtime()`：`runtime.start()` 包 `except Exception: runtime.close(); raise`
   （bare raise 保留原异常；close 幂等 + 异常隔离，W26 保证；SIM_GPU_ID 恢复 finally 不受影响）。
2. `run_many()`：`runtime = None` → `try: runtime = self._new_runtime(...);
   runtime.run_many(...)  finally: if runtime is not None: runtime.close()`。

## 2. 结论（reviewer + orchestrator 独立复核一致）

- 语义：两处守卫覆盖实证泄漏路径（start 抛错、mid-run 抛错）；构造期抛错（runtime None）
  不 close 合理（构造无资源）；分组/顺序/seed 不变。
- 边界：diff 仅 3 文件（t5.py + 新测试 + 报告）；contract/verdict/阈值/look_live/phase_look/
  launcher/holdout 零触碰。
- 测试：4 用例（start 失败 close / mid-run 失败 close / 双 layout happy path / env 门控）5 断言
  有效；4 passed；t5+phase_look 成对 84 passed（组合批量时的 2 个 import 快照失败 = 已知基线 NIT）；
  ruff 0 告警。

## 3. 判定

**PASS（0 blocking）**。合入后重跑 GPU 双布局冒烟（run3）。
