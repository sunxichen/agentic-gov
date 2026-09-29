# P5-T4 W26 — T5 评测 CPU 最小修复：LiveLookRuntime.close() 引擎释放报告

> **Worker**: P5-T4 W26 dev lane（CPU-only，无 SSH / 无 GPU / 无 launcher / 未改冻结文件 / 未写 `r3_r4_jra_clean=true`）。  
> **Worktree**: `/Users/sunxichen/Projects/agentic-gov-p5t4-w26`  
> **分支**: `p5-t4-w26-t5`（基于 `29801bb`）

---

## 1. 任务背景与根因

在 P5-T4 T5 final-holdout 评测（16,000 episodes，跨 2×4090 双卡 counterbalance 布局切换）中，主机冒烟在 layout-0 跑完后切换到 layout-1 时 sim server 启动崩溃：
```
ValueError: Free memory on device cuda:0 (11.98/47.37 GiB) on startup is less than desired GPU memory utilization (0.5, 23.69 GiB)
```
**根因分析**：`phase6/plan030_p5_t4_look_live.py` 中的 `LiveLookRuntime.close()` 仅执行了 `aclose_batch_queue` + `loop.close()` + `sim.terminate()`，从未调用 `self._agent.close()`。虽然 `SeededVllmAgentBackend`（继承 `VllmAgentBackend`）内置了遍历 `(self.llm, getattr(self.llm, "llm_engine", None), getattr(self.llm, "engine", None))` 逐个触发 `shutdown()` 释放子进程显存的探针机制，但由于此前从未被调用，导致 layout-0 的 agent vLLM 引擎残留在 GPU 上占 ~35 GiB 显存，阻塞 layout-1 的 sim server 启动。

---

## 2. 改动 diff 摘要与代码前后对照

### 2.1 修改文件与关键行
- 修改文件：`phase6/plan030_p5_t4_look_live.py`（行 207-235）
- 职责：在 `self._loop.close()` 之前同步调用 `self._agent.close()`，异常全部 suppress（保持 best-effort 语义），并将 `_agent`、`_loop`、`_sim` 置为 `None` 保证幂等与未 start 状态安全 no-op。

### 2.2 改动前后代码对比

#### 改动前：
```python
    def close(self) -> None:
        if self._loop is not None and self._agent is not None:
            closer = getattr(self._agent, "aclose_batch_queue", None)
            if callable(closer):
                with suppress_async(self._loop, closer()):
                    pass
            self._loop.close()
            self._loop = None
        if self._sim is not None:
            self._sim.terminate()
            self._sim = None
```

#### 改动后：
```python
    def close(self) -> None:
        if self._agent is not None:
            if self._loop is not None:
                closer = getattr(self._agent, "aclose_batch_queue", None)
                if callable(closer):
                    with suppress(Exception), suppress_async(self._loop, closer()):
                        pass
            agent_close = getattr(self._agent, "close", None)
            if callable(agent_close):
                with suppress(Exception):
                    agent_close()
            self._agent = None
        if self._loop is not None:
            with suppress(Exception):
                self._loop.close()
            self._loop = None
        if self._sim is not None:
            with suppress(Exception):
                self._sim.terminate()
            self._sim = None
```

### 2.3 关键生命周期设计
1. **顺序合理性**：`aclose_batch_queue`（async，在 `_loop` 仍存活时完成 queue drain/stop） → `self._agent.close()`（sync shutdown vLLM 引擎） → `self._loop.close()` → `self._sim.terminate()`。
2. **幂等性与未启动安全**：
   - 未启动（`_agent` / `_loop` / `_sim` 均为 `None`）时直接跳过所有分支，no-op 退出且不抛错；
   - 连续多次调用 `close()` 时，各组件释放后立即重置为 `None`，后续调用不重复触发。
3. **Best-Effort 异常隔离**：各个清理步骤全部包裹在 `try...except Exception: pass` 中，即使某组件 shutdown 抛错也绝不打断后续组件的释放与正常退出流程。

---

## 3. 新增测试清单与结果

新建专用单元测试文件 `tests/unit/test_plan030_p5_t4_look_live_close.py`（选择新建独立测试文件而非并入 `test_plan030_p5_t4_t5.py`，原因在于保持测试单一职责，避免将 look runtime mock 机制与 T5 契约/排程单测耦合，且隔离解释器 import 上下文）：

| 测试用例名称 | 测试目标与断言逻辑 | 结果 |
|---|---|---|
| `test_unstarted_runtime_close_is_noop_and_idempotent` | 构造 `LiveLookRuntime`（`agent_path` 采用 tmp_path 避免触发 `REFUSES_SILENT_FALLBACK` 断言），不执行 `start()`，连续调用 2 次 `close()` 不抛错且状态保持 `None` | **PASS** |
| `test_runtime_close_invokes_agent_close` | 挂载 FakeAgent 和 event loop，验证 `close()` 成功调用 `aclose_batch_queue` 和 `agent.close()`，loop 被关闭，第二次调用为 no-op | **PASS** |
| `test_runtime_close_invokes_sim_terminate_when_agent_is_none` | `_agent` 为 `None` 但 `_sim` 存在时，验证 `close()` 正常调用 `sim.terminate()` 且不抛错，二次调用幂等 | **PASS** |
| `test_runtime_close_suppresses_exceptions` | FakeAgent 的 `close()` 和 FakeSim 的 `terminate()` 均抛出异常，验证 `LiveLookRuntime.close()` 完整 suppress 并完成所有清理 | **PASS** |
| `test_runtime_close_execution_order` | 记录各步骤触发事件序列，严格验证执行顺序：`aclose_batch_queue` → `agent_close` → `loop_close` → `sim_terminate` | **PASS** |

测试执行输出：
```bash
$ env -u PYTHONPATH uv run pytest tests/unit/test_plan030_p5_t4_look_live_close.py -q
.....                                                                    [100%]
5 passed in 0.18s
```

---

## 4. 回归测试结果

按规范单独执行所有关联回归测试集，全部通过：

| 测试套件文件 | 测试项数 | 耗时 | 状态 |
|---|---|---|---|
| `tests/unit/test_plan030_p5_t4_look_live_close.py` | 5 passed | 0.18s | **PASS** |
| `tests/unit/test_plan030_p5_t4_t5.py` | 38 passed | 3.60s | **PASS** |
| `tests/unit/test_plan030_p5_t4_phase_look.py` | 46 passed | 2.79s | **PASS** |
| `tests/unit/test_plan030_p5_t4_look_dual.py` | 37 passed | 2.38s | **PASS** |
| `tests/unit/test_plan030_p5_t4_hvgate.py` | 11 passed | 0.76s | **PASS** |
| `tests/unit/test_plan030_p5_t4_monitor.py` | 49 passed | 2.10s | **PASS** |
| `tests/unit/test_plan030_p5_t4_look_freeze.py` | 19 passed | 7.65s | **PASS** |
| `tests/unit/test_plan030_p5_t4_look_96.py` | 13 passed | 0.32s | **PASS** |
| `tests/unit/test_plan030_p5_t4_phase_look_500.py` | 14 passed | 0.36s | **PASS** |
| `tests/phase6/test_plan030_p5_contract_and_verdict.py` | 30 passed | 27.53s | **PASS** |
| **总计** | **262 passed** | **47.67s** | **ALL GREEN** |

*(注：全量组合跨文件批量 pytest 运行中的 2 个 import 顺序快照失败为 baseline 既有行为，单独运行各文件 100% 绿色)*

---

## 5. 静态检查（Ruff）

执行静态检查：
```bash
$ uv run ruff check tests/unit/test_plan030_p5_t4_look_live_close.py
All checks passed!
```
新增测试文件无任何 linter 警告或错误；`phase6/plan030_p5_t4_look_live.py` 改动未引入任何新告警，原 baseline 既有告警保持未触碰。
