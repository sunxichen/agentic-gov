# Experiment Note 015: Phase 6 A2 minloop 在新 ART split-venv 下的拉起 —— 独立 HTTP 模拟器与 backend 清理

> 日期：2026-06-17
> 阶段：Phase 6 A2 minloop smoke（`MODE=smoke`，单任务闭环 rollout）
> 状态：**A2 smoke + A5 小规模 GRPO 均通过（green）**
> 相关：`research-proposal/phase6-grpo-art-integration-spec.md`、
> `research-proposal/adr-phase6-http-simulator-split-vllm-runtime.md`、
> `docs/experiment-notes/014-phase6-a4-art-seed-parity-target-env-merge.md`、
> `phase6/art/minloop_launcher.py`、`phase6/art/sim_server.py`、
> `src/agentic_gov/runtime/http_simulator_backend.py`、
> `phase6/art/model_config.py`、`phase6/art/train_grpo.py`

---

## 1. 一句话结论

在迁移到新的 OpenPipe-ART（split-venv：训练栈与 vLLM 分离）之后，A2 minloop 不能再以"进程内 vLLM"方式跑模拟器。
最终方案：

> **模拟器（frozen Qwen3-4B + LoRA）改为独立的 vLLM OpenAI 服务，由 launcher 拉起/回收；当前 Phase 6 minloop 复用 ART 的 `vllm_runtime/.venv`（vLLM 0.20.2rc1）。** Agent 侧推理 + 训练继续由 ART 管理；A2 smoke 已绿。正式决策见 `research-proposal/adr-phase6-http-simulator-split-vllm-runtime.md`。

A2 smoke 结果（`account_balance_query` / `DC-01` 单任务）：

```json
{
  "terminated_by": "Finish",
  "reward": 0.75,
  "roles": ["user", "tool", "tool"],
  "metrics": {"strict_success": true, "hard_violation": false,
              "format_failure": false, "p_failed_calls": 0.0, "turn_count": 6}
}
```

紧凑 SFT observation 形状校验通过（无 `observation` role、tool content 无 `"data"`/`runtime_flags_delta`）。

---

## 2. 背景：环境从单 env 变成 split-venv

之前可跑的 A2 smoke（见 `phase6/runs/a2_smoke_20260615_201233`）跑在旧的单一 conda 环境
`agentic-gov-art`（vLLM 0.17 + torch 2.10 + transformers 4.57，全部同一 env），
`FrozenSimulatorBackend` 直接 `from vllm import LLM` 在 launcher 进程内起一个 4B vLLM 引擎。

迁移到新的 OpenPipe-ART-main 后，环境被拆分：

| 角色 | 解释器 | vLLM | torch |
|---|---|---|---|
| launcher / 训练栈 | `OpenPipe-ART-main/.venv`（基于 conda `agentic-gov-art-main`） | **无** | 2.11.0+cu128 + unsloth |
| ART 推理运行时 | `OpenPipe-ART-main/vllm_runtime/.venv` | 0.20.2rc1 | 独立 |
| 旧单 env（保留） | conda `agentic-gov-art` | 0.17.0 | 2.10.0 |

ART 故意把 vLLM 隔离到 `vllm_runtime/.venv`，避免与 unsloth/torch 2.11 训练栈的依赖冲突。
后果：launcher 进程里 `import vllm` 直接 `ModuleNotFoundError`，进程内模拟器不可用。

---

## 3. 串联修复（按出现顺序）

拉起 A2 minloop 过程中按顺序碰到并修掉 4 个问题：

### 3.1 Unsloth 遥测在离线环境硬失败
- 现象：模型加载阶段 `get_statistics()` 强制从 HuggingFace 下载 README，离线环境 `SSL: UNEXPECTED_EOF` → `ValueError: Force download failed`。
- 修复：`minloop_launcher.py` 顶部（unsloth 被 ART 间接 import 之前）设
  `UNSLOTH_DISABLE_STATISTICS=1`、`HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`（均 `setdefault`，可覆盖）。

### 3.2 FlashInfer JIT 找不到 `ninja`
- 现象：ART 的 vLLM 子进程在 sampler 处 JIT 编译 FlashInfer kernel 调用 `ninja`，`FileNotFoundError: 'ninja'`，EngineCore 退出码 1。
- 根因：`ninja` 二进制在 `vllm_runtime/.venv/bin` 里，但子进程 `PATH` 未包含该目录（ART 用 `env=os.environ.copy()` 启动子进程，继承父进程 PATH）。
- 修复：launcher 顶部把 `$ART_SRC/vllm_runtime/.venv/bin` 前插到 `PATH`，子进程随之继承。

### 3.3 模拟器进程内 vLLM 不可用（本 note 的核心）
- 现象：`async_main` 抛 `ModuleNotFoundError: No module named 'vllm'`（在 `FrozenSimulatorBackend.__init__`）。
- 修复：新增独立 HTTP 模拟器，见 §4。

### 3.4 asyncio teardown 死锁 + GPU 不释放
- 现象：即便 smoke 成功打印了 summary，进程仍卡死；`faulthandler` 栈显示
  `asyncio.run()` 的 loop close → `shutdown_default_executor(wait=True)` 在 join 一个
  阻塞在 `subprocess.wait()` 的 ThreadPoolExecutor worker，GPU1（ART 推理 vLLM）始终不释放。
- 根因：launcher 注册了 ART backend 却从不 `close()`；ART 的 vLLM 监控线程一直阻塞在
  `subprocess.wait()`，导致事件循环销毁阶段死锁。
- 修复：新增 `close_backend()`（`phase6/art/model_config.py`），`smoke()` 与
  `train_grpo()` 都在 `finally` 里 `await close_backend(backend)`，杀掉 vLLM 子进程、
  解除监控线程阻塞，循环可正常销毁、GPU 正常释放。

> 调试辅助：`minloop_launcher.main()` 里加了 `_enable_hang_diagnostics()`
> （行缓冲 stdout + `faulthandler.dump_traceback_later(HANG_DUMP_SECS)`），用于定位上述死锁；
> 默认开启、`HANG_DUMP_SECS=0` 可关闭，属安全网，可保留。

---

## 4. 决策摘要：模拟器以独立 HTTP 服务提供

正式 ADR 已抽取到：

```text
research-proposal/adr-phase6-http-simulator-split-vllm-runtime.md
```

本节保留实验过程中的决策摘要与验证依据。

### 4.1 决策
- 模拟器后端由进程内 `FrozenSimulatorBackend` 改为 `HttpSimulatorBackend`，通过 vLLM 的
  OpenAI 兼容 `/v1/completions` 调用。
- **服务进程在当前 Phase 6 minloop 复用 ART 的 `vllm_runtime/.venv`**（`vllm_runtime/.venv/bin/python -m
  vllm.entrypoints.openai.api_server`），由 launcher 的 `sim_server.start_sim_server()` 拉起、
  健康检查、并在 `finally` 中以进程组 `SIGTERM/SIGKILL` 回收。

### 4.2 关键不变量（行为对齐）
- prompt 渲染与进程内版本**完全一致**：仍在 launcher 侧用 tokenizer 的
  `apply_chat_template(..., add_generation_prompt=True)` 本地拼成 prompt 字符串，
  再走 **text completion**（不是 chat completion），等价于旧的 `llm.generate(prompt)`。
- LoRA 通过 `--enable-lora --lora-modules <name>=<path>` 加载，请求 `model=<name>`。
- 复用 `frozen_simulator_backend.render_simulator_prompt` 与 `_clean_user_reply`，逻辑零分叉。

### 4.3 为什么不影响 GRPO 训练效率
- 模拟器生成的 GPU 计算量与进程内一致；唯一新增成本是 localhost HTTP 帧（μs~低 ms，相对单次生成数百 ms 可忽略）。
- 常驻 server 走 continuous batching，并发 rollout 的 user 回合可被合批；旧的进程内
  `llm.generate()` 是同步阻塞 + `asyncio.to_thread`，并发下反而更差。
- 显存占用不变：模拟器仍按 `SIM_GPU_UTIL` 放在指定 GPU。

### 4.4 复用 ART `vllm_runtime/.venv` 的边界
- 当前接受复用 `vllm_runtime/.venv`：A2 smoke 与 A5 小规模 GRPO 已通过，且 simulator 走 text completion，不依赖 ART agent 的 tool parser 路径。
- 仍需 full GRPO 前复核：该 venv 是 ART 自管的运行时，版本可能随 ART 升级变动。
- 备选：用旧 `agentic-gov-art`（vLLM 0.17）或单独建一个 simulator-serving env，换取版本固定。
- 通过 `SIM_ENDPOINT` 可直接对接一个外部常驻 server（跳过 launcher 自拉起），便于以后解耦。

---

## 5. 改动文件清单

- 新增 `src/agentic_gov/runtime/http_simulator_backend.py`：`HttpSimulatorBackend`（OpenAI 客户端 + 本地 tokenizer 渲染）。
- 新增 `phase6/art/sim_server.py`：`start_sim_server()` / `SimServerHandle`（拉起、健康检查、进程组回收、free-port）。
- 改 `phase6/art/minloop_launcher.py`：离线/ninja PATH 守卫；`build_simulator()`（默认 http）；hang 诊断；`smoke()` 加 backend 清理。
- 改 `phase6/art/model_config.py`：新增 `close_backend()`。
- 改 `phase6/art/train_grpo.py`：训练循环 `try/finally` + `close_backend()`。
- 改 `phase6/art/trajectory_adapter.py`：`to_art_trajectory()` 拆分 numeric/non-numeric metrics，non-numeric 折叠进 `metadata`（修复 A5 pydantic 验证错误）。

---

## 6. 运行方式与环境变量

```bash
HANG_DUMP_SECS=180 CUDA_VISIBLE_DEVICES=0,1 \
  "$ART_SRC/.venv/bin/python" -m phase6.art.minloop_launcher 2>&1 | tee "$RUN_ROOT/a2_smoke.log"
```

模拟器相关旋钮（均有默认，可不设）：

| 变量 | 默认 | 含义 |
|---|---|---|
| `SIM_BACKEND` | `http` | `http` / `inprocess`（旧进程内，仅当 launcher venv 有 vllm 时） |
| `SIM_ENDPOINT` | 空 | 设了则直接对接外部 server，不自拉起 |
| `SIM_GPU_ID` | `0` | 模拟器 server 的 `CUDA_VISIBLE_DEVICES`（与旧进程内 cuda:0 一致） |
| `SIM_GPU_UTIL` | `0.25` | server `--gpu-memory-utilization` |
| `SIM_MAX_MODEL_LEN` | `4096` | server `--max-model-len` |
| `SIM_MAX_LORA_RANK` | `64` | server `--max-lora-rank`（须属 vLLM 允许集合：1/8/16/32/64/...） |
| `SIM_SERVED_MODEL_NAME` | `simulator_sft` | LoRA 模块名 / 请求 `model` |
| `SIM_SERVER_READY_TIMEOUT` | `600` | 健康检查超时 |
| `HANG_DUMP_SECS` | `300` | faulthandler 看门狗，`0` 关闭 |

模拟器 server 日志：`$(dirname OUTPUT_PATH)/sim_vllm_server.log`。

---

## 7. 验证

- 独立验证（不经 ART）：起 sim server → `HttpSimulatorBackend.respond()` 一次 → 干净回收，返回合理中文用户回合。
- 集成验证：A2 smoke 全程绿（§1），结束后 GPU1 正常释放、进程自行退出、无 `Timeout` 栈转储。

---

## 8. A5 验证结果（2026-06-17 补充）

A5 小规模 GRPO 训练（`MODE=train TRAIN_STEPS=2 GROUPS_PER_STEP=1 GROUP_SIZE_K=4`）已通过：

- **`art.Trajectory` metrics 修复**：A5 首跑触发了 `pydantic.ValidationError: 9 validation errors for Trajectory`——`metrics` 中的 `terminated_by='Finish'`（str）、`failure_class=None`、`sandbox_error_code=None` 不被 ART 的 `art.Trajectory.metrics` 接受（只允许 numeric）。修复：`to_art_trajectory()` 将 metrics 拆分为 numeric-only（保留在 `metrics`）和 non-numeric（折叠进 `metadata`），行为不变、数据不丢。
- **训练闭环**：2 step × 1 group × K=4 全部成功，`{"status": "train_completed"}`。
- **奖励一致**：全部 8 条 trajectory `reward=0.75, strict_success=1, turn_count=6`（与 A2 smoke 一致）。
- **无死锁/hang**：进程自行退出、GPU 释放，`close_backend` 在 `train_grpo` 的 `finally` 正常工作。
- **改动文件**：`phase6/art/trajectory_adapter.py`（`to_art_trajectory` metrics 拆分）。

---

## 9. 下一步

1. **A6 任务池 + A7 监控挂载**：加载完整 RL train/val 任务池（4 task_type + loan 采样权重），挂载 leak/loan/format-failure 监控。
2. **显存预算**：full train 时 8B trainer（GPU0）+ 4B 模拟器默认都在 GPU0；若吃紧设 `SIM_GPU_ID=1` 或调低 `SIM_GPU_UTIL`（注意 GPU1 上 ART 推理 vLLM 用 ~0.92，余量很小，优先考虑降 `SIM_GPU_UTIL` 或错峰）。
3. 视 ART 升级稳定性，决定是否把 simulator serving 从 ART `vllm_runtime` 固化为独立 env（ADR 已记录复核条件）。
4. **4 task_type 全量正式训练**：扩 sibling grouping + dynamic filtering，倾向 3 卡（Simulator 隔离到 GPU2 消除 rollout 争用）。
