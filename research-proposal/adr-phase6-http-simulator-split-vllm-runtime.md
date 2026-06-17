# ADR: Phase 6 split-venv 下模拟器改为独立 HTTP vLLM 服务

> 日期: 2026-06-17  
> 状态: **Accepted for Phase 6 A2/A5 minloop；full GRPO 前复核容量与版本锁定**  
> 影响范围: `phase6/art/minloop_launcher.py`、`phase6/art/sim_server.py`、`src/agentic_gov/runtime/http_simulator_backend.py`、`src/agentic_gov/runtime/frozen_simulator_backend.py`、`phase6/art/model_config.py`、`phase6/art/train_grpo.py`  
> 相关: `docs/experiment-notes/015-phase6-a2-minloop-split-venv-bringup-and-http-simulator.md`、`research-proposal/phase6-grpo-art-integration-spec.md`、`research-proposal/adr-phase6-art-seed-merge-target-env.md`

---

## 背景

Phase 6 A2/A5 minloop 迁移到 OpenPipe-ART main 后，运行环境从旧的单一 conda env 变为 split-venv：

| 角色 | 解释器 | 关键依赖 |
|---|---|---|
| launcher / ART 训练栈 | `OpenPipe-ART-main/.venv` | `openpipe-art`、Unsloth、torch 2.11 |
| ART 推理运行时 | `OpenPipe-ART-main/vllm_runtime/.venv` | vLLM 0.20.2rc1 |
| 旧单 env | `agentic-gov-art` | vLLM 0.17、torch 2.10 |

ART 主进程故意不再直接安装 vLLM，避免 vLLM 与 Unsloth/torch 训练栈发生依赖冲突。

旧方案中 simulator 由 `FrozenSimulatorBackend` 在 launcher 进程内 `import vllm` 并加载 Qwen3-4B + LoRA。新 split-venv 下，这条路径直接失败：

```text
ModuleNotFoundError: No module named 'vllm'
```

同时，ART agent 推理 vLLM 已由 ART 自己在独立 `vllm_runtime/.venv` 中启动和管理。

---

## 决策

**Phase 6 GRPO minloop 与后续训练默认采用独立 HTTP simulator 服务。**

具体：

1. simulator 后端默认从进程内 `FrozenSimulatorBackend` 切到 `HttpSimulatorBackend`。
2. launcher 通过 `phase6/art/sim_server.py` 拉起一个独立 vLLM OpenAI 兼容服务。
3. 当前实现复用 ART 的 `vllm_runtime/.venv` 启动 simulator serving：
   ```text
   OpenPipe-ART-main/vllm_runtime/.venv/bin/python -m vllm.entrypoints.openai.api_server
   ```
4. simulator 请求走 OpenAI `/v1/completions`，不是 chat completion。
5. prompt 仍由 launcher 侧 tokenizer 本地渲染，保持与旧进程内 `llm.generate(prompt)` 等价。
6. `SIM_ENDPOINT` 保留为逃生口，可接入外部常驻 simulator server，跳过 launcher 自拉起。

这不是对 simulator 行为的改动，而是 serving 拓扑改动。

---

## 不变量

### 训练/推理语义

- simulator 仍使用 frozen Qwen3-4B base + simulator SFT LoRA。
- simulator 仍只看 agent/user 自然语言 history，不看 tool result，遵守 `adr-simulator-information-boundary.md`。
- prompt 渲染复用 `frozen_simulator_backend.render_simulator_prompt`。
- 输出清洗复用 `_clean_user_reply`。
- agent 侧 ART rollout 仍保留原始 OpenAI `Choice` 对象，用于 ART logprob/training mask。

### tokenizer/template

- simulator tokenizer 仍指向 simulator LoRA/checkpoint 目录。
- tokenizer metadata 仍需经过 `normalize_tokenizer_dirs()` 规范化。
- HTTP serving 不允许引入新的 chat-template 渲染路径；服务端只接收已渲染 text prompt。

### 资源与生命周期

- simulator server 必须由 launcher 回收，避免 orphan vLLM 占 GPU。
- ART backend 必须在 smoke/train 完成后 `close_backend()`，避免 `asyncio` teardown 卡住监控线程。
- vLLM runtime `bin` 目录必须进入 `PATH`，否则 FlashInfer JIT 找不到 `ninja`。

---

## 为什么采用 HTTP simulator

### 1. 符合 ART split-venv 设计

ART main 已把 vLLM 隔离到 `vllm_runtime/.venv`。继续在 launcher env 中安装 vLLM，会重新制造训练栈与推理栈依赖冲突。

### 2. 保持模拟器行为等价

HTTP 服务只替换执行容器。prompt 仍在本地按旧逻辑渲染后发给 `/v1/completions`，不让服务端重新解释 chat messages 或 tools。

### 3. 便于 full GRPO 拓扑扩展

独立服务天然支持：

- simulator 放到指定 GPU（`SIM_GPU_ID`）；
- simulator 常驻服务；
- 外部 `SIM_ENDPOINT`；
- 后续多 replica 或独立 serving env。

### 4. 对吞吐影响可控

localhost HTTP 开销远小于单次 LLM 生成。vLLM server continuous batching 还可合并并发 user-turn 生成，优于旧的进程内同步 `llm.generate()` + `asyncio.to_thread` 模式。

---

## 关于复用 ART `vllm_runtime/.venv`

当前接受复用 ART `vllm_runtime/.venv`，原因：

- 已与 ART agent runtime 同步到 vLLM 0.20.2rc1；
- 避免再维护一个额外 vLLM env；
- A2 smoke 与 A5 小规模 GRPO 已通过；
- simulator prompt 走 text completion，本身不依赖 ART agent 的 tool parser 路径。

但这是可复核实现选择，不是永久锁死：

- 若 ART 升级导致 runtime 变更破坏 simulator serving，应改为独立 simulator-serving env。
- 若 full GRPO 需要 3 卡或长期常驻服务，应优先考虑独立 env + 独立进程管理。
- 若 simulator 版本必须冻结用于论文复现，应把当前 runtime wheel/env 固化为 artifact。

---

## 已验证结果

实验记录见：

```text
docs/experiment-notes/015-phase6-a2-minloop-split-venv-bringup-and-http-simulator.md
```

关键 gate：

- A2 smoke 通过，`account_balance_query` 单任务闭环：
  - `terminated_by=Finish`
  - `reward=0.75`
  - `strict_success=true`
  - roles 为 `user/tool/tool`，无 `observation`
  - tool observation 为 compact SFT shape，无 `data` / `runtime_flags_delta`
- A5 小规模 GRPO 通过：
  - `TRAIN_STEPS=2`
  - `GROUPS_PER_STEP=1`
  - `GROUP_SIZE_K=4`
  - 输出 `{"status": "train_completed"}`
  - 进程自行退出，GPU 释放

---

## 后果

### 正面

- Phase 6 minloop 与 ART split-venv 兼容。
- simulator serving 与 ART agent serving 解耦。
- A2/A5 能在新 ART runtime 下闭环。
- 后续 full GRPO 可通过 GPU placement 和 `SIM_ENDPOINT` 扩展。

### 代价

- launcher 需要管理额外 simulator server 生命周期。
- 新增 localhost HTTP 层与 healthcheck。
- 需要记录 runtime env 与 vLLM 版本，避免实验不可复现。
- full training 前仍需容量复核，尤其 8B trainer + 8B agent vLLM + 4B simulator vLLM 的 GPU 布局。

### 操作约束

默认运行：

```bash
export SIM_BACKEND=http
export SIM_GPU_ID=0
export SIM_GPU_UTIL=0.25
export SIM_MAX_MODEL_LEN=4096
export ART_VLLM_RUNTIME_PROJECT_ROOT=/root/autodl-tmp/src/OpenPipe-ART-main/vllm_runtime
export ART_VLLM_RUNTIME_BIN=/root/autodl-tmp/src/OpenPipe-ART-main/vllm_runtime/.venv/bin/art-vllm-runtime-server
export PATH=/root/autodl-tmp/src/OpenPipe-ART-main/vllm_runtime/.venv/bin:$PATH
```

如果使用外部 simulator server：

```bash
export SIM_ENDPOINT=http://127.0.0.1:<port>/v1
```

---

## 未采纳方案

### A. 在 launcher / training env 中重新安装 vLLM

拒绝。会破坏 ART main 的 split-venv 设计，并增加 Unsloth、torch、transformers、vLLM 的依赖冲突面。

### B. 继续使用旧 `agentic-gov-art` env 跑 simulator

暂不采纳。短期可作 fallback，但会同时维护两套 vLLM 版本，并让 A2/A5 验证结果跨 runtime，不利于解释。

### C. 把 simulator 改成 scripted/mock

拒绝作为 A2/A5 gate。mock 可用于单元测试，但不能验证真实 GRPO rollout 环境。

---

## 复核条件

进入 4 task_type full GRPO 前必须复核：

1. simulator server 是否需要独立 env 固化；
2. `SIM_GPU_ID` 与 ART inference/trainer GPU 分配；
3. A2/A5 是否仍通过 no-limiter K=4；
4. seed/L3 parity 是否仍指向 accepted `MERGED_AGENT`；
5. 运行日志是否记录 ART commit、vLLM version、simulator env。
