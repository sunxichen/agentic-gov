# P5-T4 W26 — 独立 review：T5 布局切换 GPU 阻塞修复（LiveLookRuntime.close 引擎释放）

> Reviewer: w26-review（独立 agent，CPU 只读）· Orchestrator 复核。审查对象：worktree
> `p5-t4-w26-t5`（基于 29801bb）针对主机三次冒烟确定性失败的修复。

## 0. 背景（已实证，非假设）

主机三次冒烟（adj32 19:43 / fixed32 21:06 / fixed32b 21:15）全部死于 layout-0 → layout-1
切换：layout-1 的 sim server 启动即崩，`sim_vllm.log` 根因
`Free memory on device cuda:0 (11.98/47.37 GiB) on startup is less than desired GPU memory
utilization (0.5, 23.69 GiB)`。C128 的 "32/32 valid" 系 resume 假象（`resumed_from:16`，
c128 进程只跑了 layout-1 的 16 条；日志仅 1 个 EngineCore pid / 1 次 shutdown / sim 一次
init 与之自洽）。根因：`plan030_p5_t4_look_live.py::LiveLookRuntime.close()` 从不调用
`VllmAgentBackend.close()`（该方法是冻结文件内已内置的探针：遍历
`(llm, llm.llm_engine, engine)` 调 `shutdown()`，host vLLM 0.20.2rc1 中
`AsyncLLMEngine.shutdown()` 是 sync 且向 EngineCore 子进程发 shutdown）。

## 1. 修复内容（+24/-7，仅一个非冻结文件）

`LiveLookRuntime.close()` 改为：`aclose_batch_queue`（async，loop 存活期）→
`agent.close()`（sync 释放 vLLM 引擎）→ `loop.close()` → `sim.terminate()`；
各步骤 `contextlib.suppress(Exception)` 隔离（best-effort，与 VllmAgentBackend.close()
既有约定一致）；组件释放后置 None（幂等）；未 start 时 no-op 不抛。

## 2. 结论（reviewer + orchestrator 独立复核一致）

- 时序/幂等/未启动安全：PASS。vLLM 释放路径（llm → llm_engine → shutdown → EngineCore）
  与 host 源码实证一致。
- 边界：仅 3 文件（look_live.py + 新测试文件 + 报告）；contract/verdict/阈值/phase_look/
  launcher/holdout 零触碰。
- 测试：新增 5 用例（no-op 幂等 / agent.close 被调 / sim 清理 / 异常抑制 / 执行顺序）；
  5 passed；回归集（t5 38 + phase_look 46 + look_dual 37 + hvgate 11 + monitor 49 +
  look_freeze 19 + look_96 13 + phase_look_500 14 + contract_and_verdict 30 = 262）单独运行
  全绿；组合运行仅 2 个 `test_driver_import_does_not_pull_trainer_or_vllm` 失败 = 已知
  baseline 顺序污染 NIT（W25 §4 已记录）。
- lint：改动文件 ruff = 基线 4 条（I001×2/RUF100×2，行号位移），无新增；测试文件 0 告警。
  （dev 初版曾引入 3×SIM105，已改 `contextlib.suppress` 收敛，复核绿。）

## 3. NIT（非 blocking，记录不修）

`plan030_p5_t4_look_dual.py::close()`（look 家族双引擎同卡路径）存在相同的不释放模式，
但 T5 不用该路径（T5 仅用 LiveLookRuntime），且 look 96/300/400/500 已全部完成关闭；
本修复刻意不触碰（最小修复、避免进入 look 家族面）。

## 4. 判定

**PASS（0 blocking）**。合入后进入 GPU 双布局冒烟验证（16 eps 覆盖两 layout，128 并发），
再全量启动。
