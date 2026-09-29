# P5-T4 W26b — T5 Live 后端 start / mid-run 失败兜底（最小修复）报告

> **Worker**: P5-T4 W26b dev lane（CPU-only，无 SSH / 无 GPU / 无 launcher / 未改冻结文件 / 未写 `r3_r4_jra_clean=true`）。  
> **Worktree**: `/Users/sunxichen/Projects/agentic-gov-p5t4-w26b`  
> **分支**: `p5-t4-w26b-t5`（基于 `5e58526`）

---

## 1. 背景与根因

在 P5-T4 T5 final-holdout 评测（16,000 episodes，跨 2×4090 双卡 counterbalance 布局切换）中：
- 若 `runtime.start()` 或 `runtime.run_many()` 发生任何异常（如环境变量未武装、CUDA OOM、进程初始化失败等），如果异常抛出在 `try/finally` 保护之外，`LiveLookRuntime.close()` 将不会被调用；
- 导致未被清理的 `sim_vllm` 独立进程及其 EngineCore 子进程残留在 GPU 上（~22.9 GiB），进而毒化后续 layout 乃至后续 arm 的引擎启动。

---

## 2. 改动 diff 摘要与代码前后对照

修改唯一代码文件：`phase6/plan030_p5_t4_t5.py`（类 `T5LiveBackend`，非冻结文件）。

### 2.1 改动处 1：`_new_runtime()` 中的 start 异常兜底

#### 改动前：
```python
        previous_sim_gpu = os.environ.get("SIM_GPU_ID")
        os.environ["SIM_GPU_ID"] = str(sim_gpu)
        try:
            runtime.start()
        finally:
            if previous_sim_gpu is None:
                os.environ.pop("SIM_GPU_ID", None)
            else:
                os.environ["SIM_GPU_ID"] = previous_sim_gpu
        return runtime
```

#### 改动后：
```python
        previous_sim_gpu = os.environ.get("SIM_GPU_ID")
        os.environ["SIM_GPU_ID"] = str(sim_gpu)
        try:
            runtime.start()
        except Exception:
            runtime.close()
            raise
        finally:
            if previous_sim_gpu is None:
                os.environ.pop("SIM_GPU_ID", None)
            else:
                os.environ["SIM_GPU_ID"] = previous_sim_gpu
        return runtime
```

### 2.2 改动处 2：`run_many()` 循环中 `runtime` 初始化与 `finally` 保护

#### 改动前：
```python
        for layout in (0, 1):
            group_items = groups[layout]
            if not group_items:
                continue
            agent_gpu = LAYOUT_AGENT_GPU[layout]
            runtime = self._new_runtime(agent_gpu)
            try:
                runtime.run_many(group_items, on_episode=on_episode)
            finally:
                runtime.close()
```

#### 改动后：
```python
        for layout in (0, 1):
            group_items = groups[layout]
            if not group_items:
                continue
            agent_gpu = LAYOUT_AGENT_GPU[layout]
            runtime = None
            try:
                runtime = self._new_runtime(agent_gpu)
                runtime.run_many(group_items, on_episode=on_episode)
            finally:
                if runtime is not None:
                    runtime.close()
```

---

## 3. 新增测试清单与输出

新建单元测试文件 `tests/unit/test_plan030_p5_t4_t5_live_guard.py`（4 个测试用例）：

| 测试用例 | 验证目标 | 结果 |
|---|---|---|
| `test_new_runtime_closes_on_start_failure` | `LiveLookRuntime.start()` 失败时，`_new_runtime` 捕获异常触发 `runtime.close()` 并重新抛出，不泄漏 partial-start 资源 | **PASS** |
| `test_run_many_closes_on_mid_run_failure` | `runtime.run_many()` 中途抛出异常时，`finally` 块确保调用 `runtime.close()` | **PASS** |
| `test_run_many_happy_path_both_layouts` | layout 0 与 layout 1 分组正确执行，2 次 `_new_runtime` 与 2 次 `close()` 均成功调用 | **PASS** |
| `test_start_env_gates_and_no_leak_on_failure` | 未武装环境变量时 `start()` fail-closed，未启动的 `run_many()` 立即拒绝且不泄漏实例 | **PASS** |

执行输出：
```bash
$ env -u PYTHONPATH uv run pytest tests/unit/test_plan030_p5_t4_t5_live_guard.py -q
....                                                                     [100%]
4 passed in 1.44s
```

---

## 4. 回归测试与 Ruff 检查

### 4.1 回归测试（单独执行）
- `tests/unit/test_plan030_p5_t4_t5_live_guard.py`: **4 passed** (1.44s)
- `tests/unit/test_plan030_p5_t4_t5.py`: **38 passed** (4.61s)
- `tests/unit/test_plan030_p5_t4_phase_look.py`: **46 passed** (4.97s)
- `tests/unit/test_plan030_p5_t4_look_live_close.py`: **5 passed** (0.20s)
- **总计**：**93 passed in 11.22s, 0 failed**

### 4.2 Ruff 静态检查
```bash
$ uv run ruff check phase6/plan030_p5_t4_t5.py tests/unit/test_plan030_p5_t4_t5_live_guard.py
All checks passed!
```
0 新增告警，0 错误。
