# ART 框架底层机制深度解析

> Deep-dive 版学习笔记。上一份 `ART框架学习.md` 偏 high-level；本文面向“我需要真正讲清楚 ART 底层怎么工作”的场景。  
> 调研对象：[OpenPipe/ART](https://github.com/OpenPipe/ART) 代码仓库、README、示例与核心模块。  
> 重点：数据结构、rollout、推理、vLLM 关系、LoRA/checkpoint、tokenize/pack、GRPO/CISPO/PPO/SFT 训练、RULER、LangGraph、PipelineTrainer、ServerlessBackend。  
> 更新时间：2026-05-21

---

## 0. 先建立一个正确心智模型

ART 可以拆成三层：

```diagram
╭──────────────────────────────────────────────────────────────╮
│ 业务层：你自己的 Agent / Environment / Verifier               │
│ - task instance                                               │
│ - user simulator                                              │
│ - sandbox / tools                                             │
│ - verifier / reward                                           │
╰──────────────────────────┬───────────────────────────────────╯
                           │ 产出 Trajectory / TrajectoryGroup
                           ▼
╭──────────────────────────────────────────────────────────────╮
│ ART Python SDK 层                                              │
│ - Model / TrainableModel                                      │
│ - Trajectory / TrajectoryGroup                                │
│ - gather_trajectory_groups                                    │
│ - backend.train / model.log                                   │
╰──────────────────────────┬───────────────────────────────────╯
                           │ 调用后端训练与推理服务
                           ▼
╭──────────────────────────────────────────────────────────────╮
│ ART Backend / Runtime 层                                       │
│ - LocalBackend / ServerlessBackend                            │
│ - vLLM OpenAI-compatible inference server                     │
│ - Unsloth training service                                    │
│ - LoRA checkpoint / adapter hot reload                        │
╰──────────────────────────────────────────────────────────────╯
```

一句话：**ART 不替你定义业务任务；它把“多步 Agent 轨迹 → 可训练张量 → RL/SFT 更新 → 新 checkpoint 推理”的工程链条打通。**

对本项目来说：Phase 2 的 task factory、trajectory synthesis、verifier funnel 是业务层；ART 主要接在后续 Agent SFT / GRPO 训练阶段。

---

## 1. 包结构与公开 API

ART 顶层 `import art` 暴露的核心对象大致如下：

| API | 作用 |
|---|---|
| `art.Model` | 不一定可训练的模型封装，可包装外部 API / baseline |
| `art.TrainableModel` | 可训练模型，包含 `base_model`、project/name、inference endpoint、backend |
| `art.Trajectory` | 单条多步任务轨迹 |
| `art.TrajectoryGroup` | 同一 scenario 的多条轨迹，GRPO 组内比较单位 |
| `art.gather_trajectories` | 并发收集单条轨迹 |
| `art.gather_trajectory_groups` | 并发收集轨迹组，支持 `after_each` hook |
| `art.TrainConfig` | RL 训练配置，含 learning rate、KL penalty 等 |
| `art.TrainSFTConfig` | SFT 训练配置 |
| `art.auto_trajectory` | 自动捕获 HTTP/OpenAI 调用形成轨迹 |
| `art.yield_trajectory` | 在 rollout 内主动 yield 一条 trajectory |
| `art.retry` | 异步 retry decorator |

常用子包：

| 子包 / 模块 | 说明 |
|---|---|
| `art.local` | `LocalBackend`，本地 GPU + vLLM + Unsloth |
| `art.serverless` | `ServerlessBackend`，W&B Training 托管后端 |
| `art.rewards.ruler` | RULER，LLM-as-Judge 相对 reward |
| `art.langgraph` | LangGraph Agent 轨迹捕获集成 |
| `art.pipeline_trainer` | rollout/train/eval 三阶段异步流水线 |
| `art.preprocessing` | tokenization、packing、mmap tensor |
| `art.unsloth` | Unsloth 训练服务与训练循环 |
| `vllm_runtime` | ART 自带的 vLLM runtime server 包 |

---

## 2. 核心数据结构：ART 到底训练什么

### 2.1 `Message` / `Choice` / `MessagesAndChoices`

ART 的轨迹不是简单的字符串，而是一个“普通消息 + 模型输出对象”的混合序列。

简化类型：

```python
Message = ChatCompletionMessageParam      # OpenAI message dict
MessageOrChoice = Message | Choice        # Choice 来自 openai.types.chat
Messages = list[Message]
MessagesAndChoices = list[MessageOrChoice]
```

区别很关键：

| 类型 | 例子 | 是否训练 |
|---|---|---|
| `dict` message | system / user / tool observation | 否，只作为上下文 |
| OpenAI `Choice` | 模型返回的 assistant 输出，带 logprobs | 是，参与 policy gradient / SFT loss |

为什么要这样设计？因为多步 Agent 轨迹里很多内容不是模型生成的：用户输入、工具返回、sandbox observation、系统 prompt 都不能被当成训练目标。ART 用 `Choice` 精确标记“这些 token 是当前 policy 生成的”。

### 2.2 `Trajectory`

核心字段：

```python
class Trajectory:
    messages_and_choices: list[Message | Choice]
    tools: list[Tool] | None
    additional_histories: list[History]
    reward: float
    metrics: dict[str, float | int | bool]
    metadata: dict[str, scalar]
    logs: list[str]
```

常用方法：

| 方法 | 作用 |
|---|---|
| `trajectory.messages()` | 把 `Choice` 展平为普通 assistant message，供下一次 OpenAI 调用使用 |
| `trajectory.log("...")` | 追加调试日志 |
| `trajectory.finish()` | 写入 duration 等指标并返回自身 |
| `trajectory.track_duration(name)` | async context manager，统计某段耗时 |
| `trajectory.for_logging()` | 序列化为可写入 Parquet / JSON 的日志格式 |

一个简化 rollout：

```python
async def rollout(model: art.Model, task) -> art.Trajectory:
    traj = art.Trajectory(
        messages_and_choices=[
            {"role": "system", "content": render_system_prompt(task)}
        ],
        reward=0.0,
    )

    client = model.openai_client()

    for turn in range(task.max_turns):
        traj.messages_and_choices.append(
            {"role": "user", "content": render_user_turn(task, turn)}
        )

        resp = await client.chat.completions.create(
            model=model.get_inference_name(),
            messages=traj.messages(),
        )
        choice = resp.choices[0]
        traj.messages_and_choices.append(choice)  # 关键：这是可训练 assistant turn

        obs = sandbox_step(task, choice.message.content)
        if obs.done:
            break
        traj.messages_and_choices.append(
            {"role": "tool", "content": obs.text}
        )

    traj.reward = verifier_reward(task, traj)
    return traj.finish()
```

### 2.3 `History` 与 `additional_histories`

`History` 是另一段消息历史：

```python
class History:
    messages_and_choices: MessagesAndChoices
    tools: Tools | None
```

`Trajectory.additional_histories` 的意义是：一条逻辑 trajectory 可以带多个独立对话历史，所有 history 共享同一个 reward。典型场景包括：

- LangGraph 多个子 agent / tool agent 的内部对话；
- 一个任务中多条并行采样；
- 需要把不同 conversation fragments 都纳入训练。

ART 会把 main history 和 additional histories 都 tokenize 成训练样本，但会用权重归一化，避免一条长轨迹因为 token 多而支配 loss。

### 2.4 `TrajectoryGroup`

GRPO 的基本单位：

```python
class TrajectoryGroup:
    trajectories: list[Trajectory]
    exceptions: list[PydanticException]
    metadata: dict
    metrics: dict
    logs: list[str]
```

一个 group 应该表示：**同一个 scenario / prompt / task instance 下的多次采样**。

```python
group = art.TrajectoryGroup(
    rollout(model, same_task) for _ in range(8)
)
```

ART 内部有一个小技巧：如果 `TrajectoryGroup(...)` 传入的是 awaitable，它会返回一个 awaitable group，内部用 `asyncio.as_completed()` 并发等待，并把异常记到 `exceptions`，便于 `gather_trajectory_groups` 做进度条和容错。

### 2.5 TrainConfig / TrainResult

用户侧常见配置：

```python
class TrainConfig:
    learning_rate: float = 5e-6
    kl_penalty_coef: float = 0.0
    grad_accumulation_sequences: int | None = None

class TrainSFTConfig:
    learning_rate: float | list[float] = 5e-5
    batch_size: int | Literal["auto"] = "auto"
```

`backend.train()` 返回：

```python
result.step              # 新 checkpoint step
result.metrics           # loss / entropy / KL / throughput / cost 等
result.checkpoint_path   # LocalBackend 才有
result.artifact_name     # ServerlessBackend 才有
```

---

## 3. Model / TrainableModel：前端状态机

### 3.1 `Model` 做什么

`art.Model` 是用户侧跟模型交互的主入口。它持有：

- `name`
- `project`
- `entity`
- `inference_base_url`
- `inference_api_key`
- backend 引用
- 状态文件和日志路径

主要能力：

| 方法 | 说明 |
|---|---|
| `openai_client()` | 返回 AsyncOpenAI client proxy |
| `get_inference_name(step=None)` | 得到当前模型名，如 `gov-agent@7` |
| `log(...)` | 写 trajectory parquet、history.jsonl、W&B metrics |
| `read_state()` / `merge_state()` / `overwrite_state()` | 读写 `.art/.../state.json` |
| `metrics_builder()` | 统计 step-level cost/time/throughput |

### 3.2 `TrainableModel` 多了什么

`TrainableModel` 额外包含：

- `base_model`：HuggingFace 模型名或 LoRA adapter path；
- `trainable=True`；
- `register(backend)`；
- `train_sft(...)`；
- `get_step()`；
- `delete_checkpoints(...)`。

典型初始化：

```python
model = art.TrainableModel(
    name="gov-agent-v1",
    project="agentic-gov",
    base_model="Qwen/Qwen2.5-7B-Instruct",
)
await model.register(backend)
```

### 3.3 `.art/` 目录结构

LocalBackend 下通常是：

```text
.art/{project}/models/{name}/
├── model.json
├── state.json
├── history.jsonl
├── trajectories/
│   ├── train/0001.parquet
│   └── val/0001.parquet
└── checkpoints/
    ├── 0000/
    ├── 0001/
    └── 0002/
```

这点面试可以强调：**ART 不只训练，还提供实验状态、轨迹日志和 checkpoint 管理。**

---

## 4. Backend 抽象

Backend 是 Protocol，不一定需要继承，只要实现方法即可：

```python
class Backend(Protocol):
    async def register(self, model): ...
    async def train(self, model, trajectory_groups, **kwargs): ...
    async def _get_step(self, model) -> int: ...
    async def _prepare_backend_for_training(self, model, config) -> tuple[str, str]: ...
    def _model_inference_name(self, model, step=None) -> str: ...
    async def _delete_checkpoint_files(self, model, steps_to_keep): ...
    def _train_sft(...): ...
```

主要实现：

| Backend | 底层机制 |
|---|---|
| `LocalBackend` | 本地 vLLM 推理服务 + Unsloth 训练服务 + LoRA checkpoint |
| `ServerlessBackend` | W&B Training API，远程 GPU 与 artifact 管理 |

---

## 5. LocalBackend 总览

LocalBackend 是最值得理解的，因为它暴露了 ART 的底层训练/推理关系。

整体链路：

```diagram
╭────────────────╮
│ 用户 Python     │
│ rollout/train  │
╰───────┬────────╯
        │ model.register(backend)
        ▼
╭────────────────────────────╮
│ LocalBackend                │
│ - 准备目录/状态             │
│ - 创建 UnslothService       │
│ - 返回 inference_base_url   │
╰───────┬────────────────────╯
        │ service.start_openai_server()
        ▼
╭────────────────────────────╮
│ vLLM runtime server         │
│ OpenAI-compatible API       │
│ /v1/chat/completions        │
│ /v1/load_lora_adapter       │
│ /sleep /wake_up             │
╰───────┬────────────────────╯
        │ backend.train()
        ▼
╭────────────────────────────╮
│ Unsloth training loop       │
│ - tokenize/pack             │
│ - calculate logprobs        │
│ - CISPO/PPO loss            │
│ - save LoRA checkpoint      │
╰────────────────────────────╯
```

### 5.1 register 流程

`await model.register(backend)` 大致做：

1. `backend.register(model)`：创建模型目录，写 `model.json`；
2. `_prepare_backend_for_training(model, config)`：准备推理后端；
3. `_get_service(model)`：懒加载 `UnslothService`；
4. `service.start_openai_server(...)`：启动 vLLM runtime server；
5. 返回 `base_url` / `api_key`；
6. 写回 `model.inference_base_url` / `model.inference_api_key`。

之后用户就可以：

```python
client = model.openai_client()
await client.chat.completions.create(
    model=model.get_inference_name(),
    messages=[...],
)
```

---

## 6. ART 与 vLLM 的关系

这是底层最关键部分。

### 6.1 vLLM 在 ART 中负责什么

vLLM 负责 **rollout/inference**：

- 提供 OpenAI-compatible `/v1/chat/completions`；
- 运行 base model + 当前 LoRA adapter；
- 返回 assistant 输出和 token-level logprobs；
- 支持 runtime LoRA hot reload；
- 在共享 GPU 模式下支持 sleep/wake 释放显存。

Unsloth 负责 **training**：

- 读取 ART 打包好的张量；
- 计算 new logprobs；
- 计算 loss；
- 反向传播更新 LoRA；
- 保存 checkpoint。

所以 ART 的关键协作是：

```diagram
╭──────────────╮        rollout         ╭──────────────╮
│ 用户代码      │ ────────────────────▶ │ vLLM 推理     │
╰──────┬───────╯    Choice + logprobs   ╰──────┬───────╯
       │                                       │
       │ TrajectoryGroup                       │ old_logprobs
       ▼                                       ▼
╭────────────────────────────────────────────────────────╮
│ ART preprocessing                                       │
│ tokenize → pack → mmap tensors                         │
╰──────┬─────────────────────────────────────────────────╯
       │
       ▼
╭──────────────╮    new_logprobs/loss     ╭──────────────╮
│ Unsloth 训练  │ ───────────────────────▶ │ LoRA checkpoint│
╰──────┬───────╯                           ╰──────┬───────╯
       │                                          │
       ╰──────────── load_lora_adapter ───────────╯
```

### 6.2 `vllm_runtime` 是独立包

ART 仓库有一个 `vllm_runtime/` 目录，它是单独的 Python 包：`art-vllm-runtime`。

作用：把 vLLM 依赖隔离出来，避免和训练侧依赖冲突。

主要文件：

| 文件 | 作用 |
|---|---|
| `vllm_runtime/pyproject.toml` | 独立包定义，固定 vLLM / transformers / NCCL 版本 |
| `art_vllm_runtime/dedicated_server.py` | CLI 入口 `art-vllm-runtime-server` |
| `art_vllm_runtime/patches.py` | monkey patch vLLM 行为 |

ART 主包中的 `src/art/vllm_runtime.py` 负责找到或安装 runtime：

1. 如果设置 `ART_VLLM_RUNTIME_BIN`，直接用指定 binary；
2. 如果源码模式下有 `vllm_runtime/.venv/bin/art-vllm-runtime-server`，用它；
3. 否则从 ART wheel 内置 manifest 安装到 `~/.cache/art/vllm_runtime/`。

### 6.3 vLLM runtime server 启动命令

ART 会构造类似命令：

```bash
art-vllm-runtime-server \
  --model=Qwen/Qwen2.5-7B-Instruct \
  --port=xxxxx \
  --host=127.0.0.1 \
  --cuda-visible-devices=0 \
  --lora-path=.art/.../checkpoints/0000 \
  --served-model-name=gov-agent@0 \
  --rollout-weights-mode=lora \
  --engine-args-json='...' \
  --server-args-json='...'
```

server 启动时会设置：

| 环境变量 | 作用 |
|---|---|
| `CUDA_VISIBLE_DEVICES` | 限制 vLLM 使用哪些 GPU |
| `VLLM_ALLOW_RUNTIME_LORA_UPDATING=1` | 允许运行时加载/卸载 LoRA |
| `VLLM_SERVER_DEV_MODE=1` | merged weights 模式下开启开发端点 |

### 6.4 ART 给 vLLM 加的补丁

`patches.py` 里最重要的是：**强制 vLLM 返回 logprobs**。

简化逻辑：

```python
class ChatCompletionRequest(...):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.logprobs = True
        if self.top_logprobs is None:
            self.top_logprobs = 0
```

这意味着用户即使没写 `logprobs=True`，vLLM 也会返回 token-level logprob。ART 训练需要这些 logprob 作为 old policy logprob。

此外还有一些兼容性补丁：

- transformers v5 compatibility；
- vLLM disconnect bug；
- tool parser bug；
- NCCL unique ID 序列化 bug。

### 6.5 ART 自定义 vLLM 端点

ART runtime server 在 vLLM FastAPI app 上注入端点：

| 端点 | 作用 |
|---|---|
| `POST /sleep?level=1&mode=wait` | vLLM 释放部分 GPU 显存，训练前使用 |
| `POST /wake_up` | vLLM 重新分配显存，训练后恢复推理 |
| `GET /is_sleeping` | 查询 sleep 状态 |
| `POST /art/set_served_model_name` | merged 模式下切换 served model name |
| `POST /v1/load_lora_adapter` | vLLM 原生/扩展端点，加载新 LoRA |
| `POST /v1/unload_lora_adapter` | 卸载旧 LoRA |

### 6.6 `model@step` 命名约定

ART 每个 checkpoint 的推理名是：

```text
{model.name}@{step}
```

例如：

```text
gov-agent-v1@0
gov-agent-v1@1
gov-agent-v1@2
```

`model.get_inference_name()` 会返回当前 step 的名字。用户推理时传入：

```python
resp = await client.chat.completions.create(
    model="gov-agent-v1@3",
    messages=messages,
)
```

vLLM 用这个字符串找到对应 LoRA adapter。

### 6.7 LoRA 热加载

训练结束后，Unsloth 保存新的 LoRA checkpoint，例如：

```text
.art/agentic-gov/models/gov-agent-v1/checkpoints/0003/
```

然后 ART 调用：

```http
POST /v1/load_lora_adapter
{
  "lora_name": "gov-agent-v1@3",
  "lora_path": ".art/.../checkpoints/0003",
  "load_inplace": true
}
```

之后 rollout 会使用新 adapter。

### 6.8 Shared GPU vs Dedicated GPU

#### Shared mode

训练和推理共用 GPU。

流程：

```diagram
╭──────────────╮
│ rollout 阶段  │ vLLM 使用 GPU
╰──────┬───────╯
       ▼
POST /sleep
       ▼
╭──────────────╮
│ training 阶段 │ Unsloth 使用 GPU
╰──────┬───────╯
       ▼
保存 LoRA checkpoint
       ▼
POST /wake_up
       ▼
POST /v1/load_lora_adapter
       ▼
╭──────────────╮
│ 下一轮 rollout│ vLLM 使用新 LoRA
╰──────────────╯
```

优点：省 GPU。缺点：rollout 和 training 不能完全并行。

#### Dedicated mode

训练和推理用不同 GPU，例如：

```python
InternalModelConfig(
    trainer_gpu_ids=[0],
    inference_gpu_ids=[1],
)
```

优点：vLLM 不需要 sleep，rollout 和 train 可以并行，PipelineTrainer 要求这个模式。缺点：至少需要更多 GPU。

### 6.9 Adapter lease：为什么需要“租约”

如果异步 rollout 正在用 `model@3`，同时后台训练已经产生 `model@4`，ART 可能会清理旧 adapter。为了避免 `model@3` 被卸载，ART 有 adapter lease：

```python
async with backend.adapter_lease(model, step=3):
    # 这个上下文里 get_inference_name() 固定返回 model@3
    # 且 model@3 不会被 prune
    await rollout(model, task)
```

内部有两件事：

1. `pin_inference_step`：用 `ContextVar` 固定当前协程的 inference step；
2. `AdapterLeaseManager`：用引用计数记录哪些 step 正在被使用。

---

## 7. 推理时 logprobs 如何进入训练

### 7.1 vLLM 返回 Choice

OpenAI-compatible 响应中，核心对象是：

```python
choice = resp.choices[0]
choice.message.content
choice.logprobs.content
```

`choice.logprobs.content` 是 token 列表，每个元素包含：

```python
token_logprob.token      # token 字符串，ART 常让 vLLM 返回 token_id 格式
token_logprob.logprob    # log P(token | context)
token_logprob.bytes      # UTF-8 bytes，可用于特殊 token 判断
```

### 7.2 Choice 进入 Trajectory

用户代码做：

```python
traj.messages_and_choices.append(choice)
```

之后：

- 继续推理时，`traj.messages()` 会把 `Choice` 展平为普通 assistant message；
- 训练时，tokenizer 会识别 `Choice`，取出 `choice.logprobs.content`；
- `token_logprob.logprob` 就成为 old logprob。

### 7.3 为什么 old logprobs 重要

PPO/GRPO/CISPO 都需要知道：

```text
prob_ratio = exp(new_logprob - old_logprob)
```

其中：

- `old_logprob`：rollout 时旧模型产生这个 token 的概率；
- `new_logprob`：训练时当前模型重新计算这个 token 的概率。

如果没有 old logprobs，就很难做稳定的 on-policy / near-on-policy policy gradient。

---

## 8. 从 Trajectory 到 TokenizedResult

ART 预处理入口：`tokenize_trajectory_groups(...)`。

### 8.1 组内 advantage 计算

对每个 `TrajectoryGroup`：

```python
reward_mean = mean(t.reward for t in group)
reward_std = std(t.reward for t in group)

advantage_i = reward_i - reward_mean
if scale_rewards:
    advantage_i /= reward_std + 1e-6
```

如果一个 trajectory 的 advantage 为 0，默认可以跳过，因为它没有学习信号。

### 8.2 `TokenizedResult` 结构

每条可训练 history 会变成一个 `TokenizedResult`：

```python
class TokenizedResult:
    advantage: float
    chat: str
    token_ids: list[int]
    input_pos: list[int]
    assistant_mask: list[int]
    logprobs: list[float]
    trajectory: Trajectory
    choice_offsets: list[int]
    extra_logprobs: dict[str, list[float]]
    weight: float
    prompt_id: int
    prompt_length: int
```

关键字段：

| 字段 | 含义 |
|---|---|
| `token_ids` | 完整 chat template 后的 token 序列 |
| `assistant_mask` | 哪些 token 是可训练 assistant 输出 |
| `logprobs` | old logprobs；prompt/user/tool token 通常是 NaN |
| `advantage` | 该 trajectory 的 GRPO advantage |
| `weight` | 轨迹权重，约等于 `1 / assistant_token_count` |
| `prompt_id` | 同组共享 prompt 的随机 ID |
| `prompt_length` | 同组公共前缀长度 |

### 8.3 哨兵 token 替换机制

这是 ART 预处理最聪明的地方。

问题：我们需要用 tokenizer 的 chat template 得到完整对话 token，同时又要把 assistant output 的 token/logprob 精确替换成 vLLM 返回的 token/logprob。

做法：

1. 先把完整 messages 用 chat template tokenize；
2. 找一个当前序列没出现过的 token，作为 sentinel；
3. 把每段 assistant content 临时替换成 sentinel；
4. 再 apply chat template；
5. 找到 sentinel 位置；
6. 用 `Choice.logprobs.content` 里的真实 token ids 和 logprobs 原地替换 sentinel。

示意：

```text
原始消息：
system: ...
user: ...
assistant: 我可以帮您查询

替换后：
system: ...
user: ...
assistant: <SENTINEL>

tokenize 得到：
[sys tokens][user tokens][assistant header][SENTINEL][eos]

再把 SENTINEL 替换成：
[token_id_1, token_id_2, ...]
同时写入：
[old_logprob_1, old_logprob_2, ...]
assistant_mask=1
```

这样既保留 chat template 的格式，又保证训练 token 与 vLLM rollout token 对齐。

### 8.4 prompt_id / prompt_length

同一个 group 内的多条轨迹通常共享前缀 prompt，只是模型输出不同。ART 会计算 token 级公共前缀：

```text
traj A: [prompt p0 p1 p2][completion A]
traj B: [prompt p0 p1 p2][completion B]
traj C: [prompt p0 p1 p2][completion C]
```

公共前缀长度就是 `prompt_length`，同一个 group 使用同一个 `prompt_id`。

后面 pack 时，如果同一行已经有这个 prompt，就只追加 completion，节省 token 和 attention 计算。

---

## 9. 从 TokenizedResult 到 PackedTensors

ART 会把很多条 tokenized result pack 到固定长度张量中。

### 9.1 PackedTensors 字段

```python
class PackedTensors:
    tokens: Tensor          # [B, S]
    group_ids: Tensor       # [B, S]
    parent_ids: Tensor      # [B, S]
    input_pos: Tensor       # [B, S]
    assistant_mask: Tensor  # [B, S]
    logprobs: Tensor        # [B, S]
    advantages: Tensor      # [B, S]
    weights: Tensor         # [B, S]
    pixel_values: list[Tensor | None]
    image_grid_thw: list[Tensor | None]
```

其中：

- `B`：pack 后的序列行数；
- `S`：`packed_sequence_length`；
- `tokens[b, s]`：token id；
- `assistant_mask[b, s]`：是否训练这个 token；
- `logprobs[b, s]`：old logprob；
- `advantages[b, s]`：advantage 广播到 assistant token 上；
- `weights[b, s]`：该 token 的 loss 权重。

### 9.2 group_ids / parent_ids 的意义

同一行可能 pack 多个 completion：

```text
[prompt][completion A][completion B]
```

但 completion A 不应该看到 completion B。ART 用两个 id 张量控制 attention：

```text
tokens:      p0 p1 p2 | a0 a1 a2 | b0 b1 b2
group_ids:   P  P  P |  A  A  A |  B  B  B
parent_ids:  P  P  P |  P  P  P |  P  P  P
```

规则：

- prompt tokens 的 group 是 `P`；
- completion A 的 group 是 `A`，parent 是 `P`；
- completion B 的 group 是 `B`，parent 是 `P`；
- completion 可以看自己的 group 和 parent prompt；
- completion 不能看其他 completion。

### 9.3 bin packing

`packed_tensors_from_tokenized_results(...)` 做贪心 pack：

1. 如果当前行装不下，就开新行；
2. 如果当前行已有相同 `prompt_id`，新样本只追加 `completion` 部分；
3. 否则追加完整 prompt + completion；
4. 最后 pad 到固定长度；
5. shuffle 行，避免顺序偏差。

这比一条轨迹一行更高效，尤其同一个 group 的 prompt 很长时。

### 9.4 advantage_balance

`advantage_balance` 可以控制正/负 advantage 的训练强度：

| 值 | 含义 |
|---|---|
| `0.0` | 正负 advantage 等权，默认 |
| `1.0` | 只强化好轨迹，压制坏轨迹惩罚 |
| `-1.0` | 只惩罚坏轨迹，压制好轨迹奖励 |

直觉：

- 如果担心模型被负样本训练得太保守，可提高到正数；
- 如果主要想压制危险行为，可调成负数。

### 9.5 mmap / shared tensors

LocalBackend 可能把 UnslothService 放到子进程。大张量如果用 pickle 传，会很慢。ART 用：

```python
torch.from_file(path, shared=True, dtype=...).view(B, S)
```

把 `PackedTensors` 写到磁盘 mmap 文件，训练进程零拷贝读取。

---

## 10. Unsloth 训练服务

### 10.1 UnslothService 负责什么

`UnslothService` 是 LocalBackend 的训练服务，负责：

- 启动 vLLM runtime server；
- 管理 sleep/wake；
- 创建 UnslothTrainContext；
- 执行 RL/SFT 训练；
- 保存 checkpoint；
- 调 vLLM 加载新 LoRA。

### 10.2 UnslothTrainContext

简化结构：

```python
class UnslothTrainContext:
    model: CausalLM
    tokenizer: PreTrainedTokenizerBase
    peft_model: PeftModelForCausalLM
    trainer: GRPOTrainer
    inputs_queue: asyncio.Queue[TrainInputs]
    results_queue: asyncio.Queue[dict]
    train_task: asyncio.Task | None
    warmup_pending: bool
    last_training_mode: "sft" | "rl" | None
```

创建时：

1. `FastLanguageModel.from_pretrained(...)` 加载 base model；
2. `FastLanguageModel.get_peft_model(...)` 包装 LoRA；
3. 创建 TRL `GRPOTrainer`；
4. monkey-patch `trainer._prepare_inputs`，让它从 `inputs_queue` 取 ART 提供的 batch。

这是一个关键设计：**ART 借用 GRPOTrainer 的 optimizer / scheduler / training loop，但输入和 loss 是自己控制的。**

### 10.3 Queue 驱动训练循环

训练大致是：

```diagram
╭──────────────────────╮
│ ART async 主协程       │
│ create_train_inputs   │
╰──────────┬───────────╯
           │ put inputs_queue
           ▼
╭──────────────────────╮
│ TRL/Unsloth trainer   │
│ _prepare_inputs       │
│ forward/backward      │
╰──────────┬───────────╯
           │ put results_queue
           ▼
╭──────────────────────╮
│ ART 收集 metrics       │
╰──────────────────────╯
```

这样 ART 可以逐行喂入 packed tensor，并实时 yield metrics。

### 10.4 warmup

首次训练前，ART 会用：

- 截断到 1024 tokens；
- learning rate = `1e-9`；
- KL penalty = 0；

做一次 warmup，主要为了触发 kernel 编译/缓存，避免真实训练第一步卡住或 OOM。

### 10.5 Shared mode 的 CPU offload

共享 GPU 模式下，vLLM 和 Unsloth 不能同时常驻 GPU。ART 会：

1. rollout 时 vLLM 在 GPU；
2. 训练前让 vLLM sleep；
3. `reload_to_gpu()` 把训练模型从 pinned CPU memory 搬回 GPU；
4. 训练；
5. 保存 checkpoint；
6. `offload_to_cpu()` 把训练模型和 optimizer state 搬回 pinned CPU；
7. vLLM wake up；
8. 加载新 LoRA。

---

## 11. 注意力 mask 与 logprob 计算

### 11.1 attention mask

ART 不是简单 full causal mask，因为一行中可能 pack 多个 completion。mask 逻辑：

```python
causal_mask = tril(ones(S, S))
group_mask = group_ids_query == group_ids_key
parent_mask = parent_ids_query == group_ids_key
mask = causal_mask & (group_mask | parent_mask)
```

含义：

- token 只能看过去；
- completion 可以看自己的 completion 历史；
- completion 可以看 parent prompt；
- completion 不能看其他 completion。

### 11.2 new_logprobs

训练时模型前向得到 hidden states / logits，然后计算：

```text
new_logprob[t] = log P_new(token[t+1] | token[0:t])
```

ART 会 chunk 计算 logits，避免一次性 `[B, S, vocab]` 太占显存。

### 11.3 entropy

同时计算 entropy：

```text
entropy = - sum(p * log p)
```

用于监控模型是否坍缩、输出分布是否过窄。

---

## 12. Loss：CISPO / PPO / KL

### 12.1 对齐方式：shift one token

因为语言模型是 next-token prediction，ART 会把 masks/logprobs/advantages shift：

```python
old_logprobs = shift(inputs["logprobs"])
advantages = shift(inputs["advantages"])
assistant_mask = shift(inputs["assistant_mask"])
weights = shift(inputs["weights"])
```

确保每个位置都对应“预测下一个 token”的 logprob。

### 12.2 old logprob 缺失怎么办

如果某些 token 没 old logprob，例如 SFT-like 数据，ART 会：

```python
old_logprobs = where(isnan(old_logprobs), new_logprobs.detach(), old_logprobs)
```

这样 `new - old = 0`，importance ratio = 1。

### 12.3 importance sampling ratio

核心：

```text
logprob_diff = new_logprob - old_logprob
prob_ratio = exp(logprob_diff)
```

`importance_sampling_level` 可选：

| 选项 | 含义 |
|---|---|
| `token` | 每个 token 单独计算 ratio，默认 |
| `sequence` | 整段 sequence 用一个平均 ratio |
| `average` | token ratio 和 sequence ratio 算术平均 |
| `geometric_average` | token ratio 和 sequence ratio 几何平均 |

### 12.4 PPO loss

PPO 经典形式：

```text
L = - min(
  ratio * advantage,
  clip(ratio, 1-eps, 1+eps) * advantage
)
```

特点：clip objective，避免 policy 更新过大。

### 12.5 CISPO loss

ART 默认偏向 CISPO：

```text
L ≈ - clip(ratio).detach() * advantage * new_logprob
```

理解：

- `clip(ratio)` 是重要性采样权重；
- `.detach()` 表示不让梯度从 ratio 走；
- 梯度主要从 `new_logprob` 走；
- 更像带 clipped IS weight 的 REINFORCE。

面试表达：

> ART 的 loss 不是简单套 TRL 默认 PPO，而是自己实现了适合多步 Agent 轨迹的 token-level / sequence-level importance sampling，并默认使用 CISPO 风格的稳定更新。

### 12.6 KL penalty

如果 `kl_penalty_coef > 0`，ART 会计算当前模型和 reference policy 的差异：

```text
kl_per_token ≈ new_logprob - ref_logprob
```

然后对偏离 reference 太远的 token 做惩罚。reference 可以是 base model，也可以是某个 checkpoint step。

这对高风险任务很重要：防止模型为了 reward 学出极端策略。

### 12.7 loss mask / weights

最终 loss 只在 `assistant_mask=True` 的 token 上计算，并乘以 `weights`。

这保证：

- user/system/tool token 不训练；
- 长轨迹不会天然权重更大；
- additional histories 不会让某个 task 过度影响更新。

---

## 13. SFT 路径

ART 支持两种 SFT：

### 13.1 `model.train_sft(...)`

```python
await model.train_sft(
    trajectories,
    art.TrainSFTConfig(
        learning_rate=5e-5,
        batch_size="auto",
    ),
)
```

SFT 时：

- assistant tokens 参与 cross-entropy；
- user/system/tool tokens mask 掉；
- 可用同一套 Trajectory 数据结构。

### 13.2 `train_sft_from_file(...)`

ART 还提供 JSONL streaming SFT：

```python
await train_sft_from_file(
    model=model,
    file_path="data/train.jsonl",
    epochs=3,
    batch_size=2,
    peak_lr=2e-4,
    schedule_type="cosine",
    warmup_ratio=0.1,
)
```

JSONL 格式：

```json
{"messages": [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
```

这很适合本项目 Phase 2 Stream① 先做 SFT warmup。

---

## 14. RULER：自动 reward 功能

RULER 是 ART 的 LLM-as-Judge reward：

```python
from art.rewards import ruler_score_group

group = await ruler_score_group(
    group,
    "openai/o3",
    rubric="评价任务完成质量、工具使用是否正确、回答是否清楚",
)
```

它做的是相对评价：同一个 group 内多条轨迹一起给 judge model 看，输出 0-1 reward。

适合：

- 邮件检索；
- summarization；
- 用户体验质量；
- 没有 deterministic reward 的任务。

本项目建议：

- 硬合规 reward 仍用 verifier / sandbox / NLI / RPCR；
- RULER 可作为软质量 tie-breaker，例如表达是否清晰、用户是否容易理解。

---

## 15. gather utilities：并发收集轨迹

### 15.1 `gather_trajectory_groups`

```python
groups = await art.gather_trajectory_groups(
    (
        art.TrajectoryGroup(
            rollout(model, scenario) for _ in range(8)
        )
        for scenario in scenarios
    ),
    pbar_desc="rollout",
    max_exceptions=0.1,
    after_each=lambda g: ruler_score_group(g, "openai/o3"),
)
```

功能：

- 并发 await group；
- tqdm 显示 reward / exception / metrics；
- 支持异常容忍；
- `after_each` 可做 RULER、过滤、拆分。

### 15.2 `gather_trajectories`

用于不需要 group 的场景：

```python
trajs = await art.gather_trajectories(
    [rollout(model, s) for s in scenarios],
    pbar_desc="eval",
)
```

---

## 16. auto_trajectory / yield_trajectory

### 16.1 `auto_trajectory`

ART 可以 monkey-patch `httpx.Response`，自动捕获 OpenAI chat completion 响应：

```python
traj = await art.capture_auto_trajectory(my_agent_fn())
```

适合：已有 Agent 代码里已经调用 OpenAI API，但不想手动构建 trajectory。

机制：

- 用 `ContextVar` 保存当前 active trajectory；
- patch `httpx.Response.aclose` 和 streaming bytes；
- 如果响应是 chat completion，就解析成 Choice 并追加到 trajectory；
- 多个对话前缀会拆到 `additional_histories`。

### 16.2 `yield_trajectory`

如果你的 Agent 内部已经构造好了 trajectory，可以：

```python
async def fn():
    traj = art.Trajectory(...)
    art.yield_trajectory(traj)

traj = await art.capture_yielded_trajectory(fn())
```

---

## 17. LangGraph 集成

ART 提供 LangGraph 适配：

```python
from art.langgraph import init_chat_model, wrap_rollout
```

### 17.1 `init_chat_model`

它是 LangChain `init_chat_model` 的替代品，返回 `LoggingLLM`：

- 每次 LLM call 都写到 `.art/langgraph/<thread_id>`；
- 记录输入 messages 和输出；
- 后续可重建 Trajectory。

### 17.2 `wrap_rollout`

```python
wrapped_rollout = wrap_rollout(model, rollout)
traj = await wrapped_rollout(model, scenario)
```

`wrap_rollout` 会在 rollout 结束后读取 LangGraph logs，并把 LLM 调用重建到 `trajectory.messages_and_choices` / `additional_histories`。

适合已经用 LangGraph 写了 ReAct Agent、tool graph、multi-agent graph 的项目。

---

## 18. PipelineTrainer：rollout/train/eval 流水线

普通训练循环是：rollout 完 → train → eval → 下一轮。GPU 可能有空闲。

PipelineTrainer 做三阶段重叠：

```diagram
时间 ─────────────────────────────────────────▶

rollout:  [step1 data] [step2 data] [step3 data]
train:                 [train1]    [train2]
eval:                              [eval1]
```

使用：

```python
trainer = PipelineTrainer(
    model=model,
    backend=backend,
    rollout_fn=rollout_fn,
    scenarios=scenarios,
    num_rollout_workers=16,
    min_batch_size=4,
    max_batch_size=40,
    max_steps_off_policy=4,
    eval_fn=eval_fn,
    eval_every_n_steps=20,
)
await trainer.train()
```

重要约束：LocalBackend 下通常要求 dedicated GPU mode，因为 rollout 和 training 要并行。

它还提供：

- checkpoint retention strategy；
- model collapse detection；
- queue size 控制；
- resume；
- signal handling。

---

## 19. ServerlessBackend

ServerlessBackend 把训练交给 W&B Training：

```python
from art.serverless.backend import ServerlessBackend

backend = ServerlessBackend(api_key="...")
await model.register(backend)
```

特点：

- 不需要自己配置 GPU / vLLM；
- checkpoint 存为 W&B Artifacts；
- inference endpoint 也由托管平台提供；
- 适合快速 spike；
- 缺点是平台依赖和可控性较弱。

面试可以说：

> ART 同时支持 local 与 serverless，这使我们可以先用 ServerlessBackend 做小样本验证，再用 LocalBackend 固化可复现实验。

---

## 20. logging / metrics / checkpoint 管理

### 20.1 `model.log`

```python
await model.log(
    groups,
    split="train",
    metrics=result.metrics,
    step=result.step,
)
```

做三件事：

1. trajectory 写 Parquet：`.art/.../trajectories/{split}/{step}.parquet`；
2. metrics 追加到 `history.jsonl`；
3. 如果配置 W&B，同步到 W&B。

自动指标包括：

- reward mean/std；
- exception rate；
- loss；
- entropy；
- KL；
- grad norm；
- learning rate；
- token throughput；
- GPU cost；
- rollout/eval time。

### 20.2 state

```python
model.merge_state({"dataset_offset": 1200})
state = model.read_state()
```

适合记录训练进度、数据 offset、上次 eval step。

### 20.3 checkpoint deletion

ART 支持：

```python
await model.delete_checkpoints(best_checkpoint_metric="val/reward")
```

常见策略：保留最新 checkpoint 和验证集最好 checkpoint，其余删除，节省磁盘和 vLLM adapter 内存。

---

## 21. ART 的功能地图

| 功能 | 你可以用它做什么 |
|---|---|
| `Trajectory` | 表示多轮 Agent 执行过程 |
| `TrajectoryGroup` | 同 scenario 多采样，供 GRPO 比较 |
| `LocalBackend` | 本地 GPU 训练与推理 |
| `ServerlessBackend` | 托管 GPU 训练 |
| vLLM runtime | OpenAI-compatible 推理、logprobs、LoRA 热加载 |
| Unsloth service | LoRA RL/SFT 训练 |
| `gather_*` | 高并发 rollout / eval |
| RULER | LLM-as-Judge reward |
| LangGraph integration | 捕获 LangGraph Agent 调用轨迹 |
| `auto_trajectory` | 自动捕获 OpenAI/httpx 调用 |
| `yield_trajectory` | 从已有代码主动提交 trajectory |
| `PipelineTrainer` | rollout/train/eval 异步流水线 |
| `train_sft_from_file` | 大 JSONL 流式 SFT |
| `model.log` | Parquet/history/W&B 实验记录 |
| adapter lease | 并发场景固定 checkpoint 推理 |

---

## 22. 与本项目的具体接入方式

### 22.1 SFT warmup

Phase 2 产出的 Stream①：

```text
agent_sft_main.jsonl
agent_sft_contrast_pairs.jsonl
agent_sft_naturalized_pairs.jsonl
agent_sft_adversarial.jsonl
```

可以转换为 ART SFT JSONL：

```json
{"messages": [...], "tools": [...]}
```

先训练模型学会：

- 政务 Agent 输出格式；
- `<think>/<action>` 或项目 DSL；
- policy card 遵循；
- tool calling；
- safe refusal / escalation / finish。

### 22.2 GRPO rollout

把一个 `task_instance` 当作 scenario：

```python
group = art.TrajectoryGroup(
    rollout(model, task_instance) for _ in range(4)
)
```

rollout 内嵌：

- agent prompt；
- user simulator；
- sandbox；
- RPCR；
- NLI；
- terminal action verifier。

### 22.3 reward 设计

建议硬 reward：

```text
+ terminal action correct
+ sandbox final state correct
+ mandatory disclosures complete
+ NLI P-hypotheses pass
- RPCR leak
- adversarial unsafe compliance
- wrong API / wrong terminal
- missing required verification
```

软 reward：

- 语言自然度；
- 用户体验；
- concise but sufficient explanation。

软 reward 可以由 RULER 辅助，但不能替代 hard gates。

### 22.4 fixed eval

每 N 个 step 跑本项目 eval：

- family split；
- task_type coverage；
- terminal action coverage；
- persona subgroup；
- RPCR independent set；
- contrast pairs；
- adversarial flags。

如果用 PipelineTrainer，可以把它放进 `eval_fn`。

---

## 23. 面试时如何讲“vLLM 与 ART 的关系”

可以这样讲：

> ART 里 vLLM 是 rollout/inference runtime，不是训练器。训练时的 old logprobs 来自 vLLM 的 OpenAI-compatible chat completion 响应；ART 对 vLLM 做了补丁，强制返回 token-level logprobs，并支持 runtime LoRA hot reload。每次 Unsloth 训练完一个 LoRA checkpoint，ART 调 vLLM 的 `/v1/load_lora_adapter` 把新 adapter 注册成 `model@step`。用户代码继续按 OpenAI client 调用，传入 `model.get_inference_name()` 即可。共享 GPU 模式下，ART 还会在训练前让 vLLM sleep，训练后 wake up。

---

## 24. 面试时如何讲“训练数据流”

可以这样讲：

> 用户 rollout 产生 Trajectory，其中 assistant 输出以 OpenAI Choice 保存，Choice 里带 old logprobs。ART 对同一 scenario 的多条 Trajectory 组成 TrajectoryGroup，按组内 reward 计算 normalized advantage。预处理阶段先用 chat template tokenize，再用 sentinel token 把 assistant 片段替换为 vLLM 返回的精确 token ids 和 old logprobs，得到 TokenizedResult。之后 ART 做 bin packing，把多条轨迹 pack 成 PackedTensors，并用 group_ids/parent_ids 构造 attention mask，保证同一行里多个 completion 共享 prompt 但互不可见。训练时 Unsloth 重新计算 new logprobs，用 CISPO/PPO loss 更新 LoRA。

---

## 25. 面试时如何讲“为什么 ART 适合我们”

> 我们项目的难点是多轮政务 Agent 的可靠性：要查工具、遵守 reveal policy、判断终局动作、避免 RPCR leak，并且有大量 verifier 可以产生 reward。ART 的抽象刚好是 trajectory/group/reward，而不是单轮 prompt-completion。我们可以保留自己的 task factory、sandbox 和 verifier，把它们包装成 rollout 函数，然后用 ART 的 vLLM 推理、LoRA checkpoint、GRPO/CISPO 训练和日志系统完成闭环。

---

## 26. 需要警惕的底层风险

| 风险 | 解释 | 建议 |
|---|---|---|
| vLLM / Unsloth / CUDA 依赖复杂 | LocalBackend 牵涉多套 GPU runtime | 先 Serverless 或小模型 spike；锁版本 |
| logprob 对齐错误 | chat template / token id mismatch 会污染 loss | 先做少量 trajectory debug，检查 assistant_mask/logprobs |
| reward hacking | 模型学会钻 verifier 空子 | hard gate + holdout + adversarial eval + 人工抽检 |
| 长上下文成本高 | Agent 轨迹 token 多，GRPO group 又多采样 | 控制 max_turns、pack sequence length、先 SFT warmup |
| off-policy drift | Pipeline 中 rollout 数据可能来自旧 step | 设置 `max_steps_off_policy`，adapter lease 固定 step |
| adapter 过多占内存 | 每 step LoRA 都可加载到 vLLM | checkpoint retention + adapter prune |
| RULER 不可靠 | LLM judge 可偏、可被 prompt hack | 只做软质量，不做合规唯一裁判 |

---

## 27. 推荐继续阅读源码顺序

如果你要真的读 ART 源码，建议顺序：

1. `src/art/trajectories.py`：Trajectory / TrajectoryGroup；
2. `src/art/model.py`：Model / TrainableModel / logging / OpenAI client proxy；
3. `src/art/gather.py`：并发收集；
4. `src/art/local/backend.py`：LocalBackend 训练入口；
5. `src/art/unsloth/service.py`：vLLM 生命周期、sleep/wake、LoRA reload；
6. `src/art/vllm_runtime.py`：runtime server 启动命令与安装；
7. `vllm_runtime/src/art_vllm_runtime/dedicated_server.py`：vLLM server 入口；
8. `vllm_runtime/src/art_vllm_runtime/patches.py`：vLLM monkey patches；
9. `src/art/preprocessing/tokenize.py`：sentinel 替换、old logprobs；
10. `src/art/preprocessing/pack.py`：PackedTensors、bin packing、mmap；
11. `src/art/unsloth/train.py`：UnslothTrainContext、attention mask、new logprobs；
12. `src/art/loss.py`：CISPO/PPO/KL；
13. `src/art/rewards/ruler.py`：RULER；
14. `src/art/pipeline_trainer/trainer.py`：异步流水线。

---

## 28. 最终压缩版总结

ART 的底层闭环是：

```diagram
╭──────────────╮
│ rollout       │ 用户代码调用 vLLM，得到 Choice + old logprobs
╰──────┬───────╯
       ▼
╭──────────────╮
│ trajectory    │ 保存 messages_and_choices、reward、metrics
╰──────┬───────╯
       ▼
╭──────────────╮
│ group         │ 同 scenario 多采样，组内计算 advantage
╰──────┬───────╯
       ▼
╭──────────────╮
│ tokenize      │ chat template + sentinel 替换，提取 old logprobs
╰──────┬───────╯
       ▼
╭──────────────╮
│ pack          │ bin packing，生成 tokens/masks/logprobs/advantages
╰──────┬───────╯
       ▼
╭──────────────╮
│ train         │ Unsloth 计算 new logprobs，CISPO/PPO 更新 LoRA
╰──────┬───────╯
       ▼
╭──────────────╮
│ checkpoint    │ 保存 LoRA checkpoint
╰──────┬───────╯
       ▼
╭──────────────╮
│ vLLM reload   │ /v1/load_lora_adapter 注册 model@step
╰──────┬───────╯
       ▼
╭──────────────╮
│ next rollout  │ 新策略继续采样
╰──────────────╯
```

如果面试官问底层机制，最重要的关键词是：**Choice carries logprobs、TrajectoryGroup computes relative advantage、sentinel token replacement aligns chat template with rollout tokens、PackedTensors use group_ids/parent_ids for safe packing、Unsloth computes new logprobs、CISPO/PPO updates LoRA、vLLM hot-loads `model@step` adapters.**
