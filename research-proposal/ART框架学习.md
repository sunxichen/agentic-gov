# ART 框架学习与面试准备笔记

> 调研对象：[OpenPipe/ART](https://github.com/OpenPipe/ART)（Agent Reinforcement Trainer）  
> 目的：帮助理解 ART 作为本研究项目后续 Agentic RL / GRPO 训练框架的技术选型，并准备面试中关于“为什么选它、怎么用、风险是什么”的回答。  
> 调研方式：使用 Librarian 深入阅读 OpenPipe/ART 仓库结构、核心模块、README 与示例；补充读取 GitHub README 的安装、示例与模型支持信息。  
> 更新时间：2026-05-21

---

## 1. 一句话理解 ART

**ART（Agent Reinforcement Trainer）是一个面向多步 LLM Agent 的强化学习训练框架，核心目标是把 GRPO / PPO / SFT 训练能力以“可嵌入现有 Python 应用”的方式接入真实 Agent 任务。**

如果用面试语言概括：

> ART 不是一个通用聊天机器人框架，而是一个 Agent RL harness。它让我们保留自己的任务环境、工具调用、轨迹生成与 verifier，只把“轨迹收集、奖励写入、GRPO 训练、LoRA checkpoint 管理、OpenAI-compatible inference endpoint”交给 ART。它适合多轮对话、工具使用、环境反馈明显、可以构造 reward 的研究项目。

---

## 2. ART 解决什么问题

传统 LLM Agent 项目常见瓶颈：

1. **SFT 只能模仿，不会从执行结果中学习**  
   如果 Agent 在多轮任务中因为过早承诺、泄露隐藏信息、漏查系统状态而失败，SFT 只能复现标注轨迹，很难利用“失败轨迹 vs 成功轨迹”的相对反馈。

2. **Agent RL 工程复杂**  
   多步 rollout、工具调用、logprob 保存、reward 标注、GRPO/PPO 更新、vLLM 推理服务、LoRA 热加载、W&B 记录，这些拼起来工程成本很高。

3. **真实业务环境很难改造成标准 Gym**  
   政务服务类任务不是简单的状态-动作表格，而是包含对话历史、工具 observation、policy card、sandbox API、verifier gate 的复杂流程。

ART 的定位就是：**让用户继续写自己的 Python rollout / environment 逻辑，ART 负责训练所需的轨迹结构、后端训练与推理服务。**

---

## 3. 核心概念

### 3.1 Trajectory：一次完整任务轨迹

`Trajectory` 是 ART 的最小训练数据单元，定义在 ART 仓库的 `src/art/trajectories.py`。

它大致包含：

```python
class Trajectory:
    messages_and_choices: list
    tools: list | None
    reward: float
    metrics: dict
    metadata: dict
    logs: list[str]
```

关键点：

- `messages_and_choices` 同时保存普通 OpenAI message 与模型返回的 `Choice`。
- 普通 message 通常是 system / user / tool observation。
- `Choice` 是模型实际生成的 assistant 输出，里面带有训练需要的 logprobs。
- ART 训练时只对模型生成部分计算梯度，不会把用户消息、工具 observation 当成模型输出训练。

面试可这样说：

> ART 的 Trajectory 很适合 Agent 任务，因为它不是只保存 prompt-completion，而是保存完整多轮交互历史、工具上下文、reward 和 metrics。这和我们的政务边聊边办任务天然匹配。

### 3.2 TrajectoryGroup：GRPO 的组内相对比较单位

GRPO 需要对同一个场景采样多条轨迹，然后比较它们的 reward 高低。ART 用 `TrajectoryGroup` 表示这个结构：

```python
class TrajectoryGroup:
    trajectories: list[Trajectory]
    exceptions: list
    metrics: dict
    logs: list[str]
```

典型训练方式：

```python
art.TrajectoryGroup(
    rollout(model, scenario) for _ in range(8)
)
```

含义是：**同一个 scenario 并发跑 8 次，让模型产生 8 条不同轨迹，再按 reward 做组内优势计算。**

### 3.3 Model / TrainableModel

ART 中模型分两类：

| 类 | 用途 |
|---|---|
| `art.Model` | 不一定可训练，可用于 baseline / judge / 外部模型推理 |
| `art.TrainableModel` | 可训练模型，包含 `base_model`、项目名、模型名、backend 注册信息 |

典型写法：

```python
model = art.TrainableModel(
    name="agent-001",
    project="agentic-gov",
    base_model="Qwen/Qwen2.5-7B-Instruct",
)
await model.register(backend)
```

推理端通过 OpenAI-compatible client 访问：

```python
client = model.openai_client()
resp = await client.chat.completions.create(
    model=model.get_inference_name(),
    messages=trajectory.messages(),
)
```

这点非常重要：**ART 不强迫你重写 Agent 调用方式；你可以继续按 OpenAI Chat Completions 风格调用模型。**

### 3.4 Backend：训练与推理服务

ART 把训练后端抽象为 Backend Protocol，主要能力包括：

- 注册模型；
- 启动 / 管理推理服务；
- 根据 trajectory groups 训练；
- 保存 checkpoint；
- 获取当前 step；
- 提供当前模型的 inference name。

主要后端：

| 后端 | 适合场景 | 特点 |
|---|---|---|
| `LocalBackend` | 自有 GPU / 本地实验 | 使用本地 vLLM + Unsloth，控制力强，但环境配置更复杂 |
| `ServerlessBackend` | 快速试验 / 不想管 GPU | 通过 W&B Training 托管 GPU，降低基础设施负担 |

---

## 4. ART 的整体架构

```diagram
╭──────────────────────────────────────────────────────────────╮
│ 用户项目代码                                                   │
│ - task / environment / sandbox                                │
│ - rollout(model, scenario)                                    │
│ - verifier / reward / metrics                                 │
╰───────────────┬──────────────────────────────────────────────╯
                │ 产生 Trajectory / TrajectoryGroup
                ▼
╭──────────────────────────────────────────────────────────────╮
│ ART Python API                                                 │
│ - TrainableModel                                               │
│ - gather_trajectory_groups                                     │
│ - model.log                                                    │
│ - backend.train                                                │
╰───────────────┬──────────────────────────────────────────────╯
                │
                ▼
╭──────────────────────────────────────────────────────────────╮
│ ART Backend                                                    │
│                                                              │
│  LocalBackend                         ServerlessBackend       │
│  - vLLM 推理服务                    - W&B 托管训练环境        │
│  - Unsloth 训练                     - 自动 GPU 资源管理       │
│  - LoRA checkpoint 管理             - 远程 inference endpoint │
╰───────────────┬──────────────────────────────────────────────╯
                │
                ▼
╭──────────────────────────────────────────────────────────────╮
│ 训练算法                                                       │
│ - GRPO / CISPO / PPO                                           │
│ - SFT                                                          │
│ - optional KL penalty                                          │
╰──────────────────────────────────────────────────────────────╯
```

仓库中比较重要的模块：

| 模块 | 作用 |
|---|---|
| `src/art/model.py` | `Model` / `TrainableModel` 核心类 |
| `src/art/trajectories.py` | `Trajectory` / `TrajectoryGroup` 数据结构 |
| `src/art/gather.py` | 并发收集 trajectories / trajectory groups |
| `src/art/backend.py` | Backend Protocol |
| `src/art/local/backend.py` | 本地训练后端，管理 vLLM / checkpoint / training |
| `src/art/unsloth/train.py` | 基于 Unsloth 的 RL / SFT 训练循环 |
| `src/art/loss.py` | CISPO / PPO loss 实现 |
| `src/art/preprocessing/tokenize.py` | 对话分词、chat template 应用 |
| `src/art/preprocessing/pack.py` | 将轨迹打包为训练张量 |
| `src/art/rewards/ruler.py` | RULER：LLM-as-Judge reward |
| `src/art/serverless/backend.py` | W&B Serverless 后端 |
| `src/art/langgraph/` | LangGraph 集成 |

---

## 5. 训练循环怎么跑

ART 的训练循环可以理解为四步：

1. **Rollout：让当前模型执行任务**
2. **Reward：给每条轨迹打分**
3. **Train：用 GRPO / PPO / SFT 更新模型**
4. **Reload：新 checkpoint 用于下一轮 rollout**

伪代码：

```python
for step in range(total_steps):
    train_groups = await art.gather_trajectory_groups(
        (
            art.TrajectoryGroup(
                rollout(model, scenario) for _ in range(group_size)
            )
            for scenario in scenarios
        )
    )

    result = await backend.train(
        model,
        train_groups,
        learning_rate=5e-6,
        loss_fn="cispo",
    )

    await model.log(
        train_groups,
        metrics=result.metrics,
        step=result.step,
        split="train",
    )
```

### 5.1 Rollout 阶段

Rollout 是用户自己写的。ART 不关心你的任务是 2048、邮件检索、MCP 工具调用，还是政务服务流程。

一个简化版 rollout：

```python
async def rollout(model: art.Model, task) -> art.Trajectory:
    trajectory = art.Trajectory(
        messages_and_choices=[
            {"role": "system", "content": render_agent_prompt(task)}
        ]
    )

    client = model.openai_client()

    for turn in range(task.max_turns):
        trajectory.messages_and_choices.append(
            {"role": "user", "content": render_user_message(task, turn)}
        )

        resp = await client.chat.completions.create(
            model=model.get_inference_name(),
            messages=trajectory.messages(),
        )
        choice = resp.choices[0]
        trajectory.messages_and_choices.append(choice)

        observation = sandbox_step(task, choice.message.content)
        if observation.done:
            break
        trajectory.messages_and_choices.append(
            {"role": "tool", "content": observation.text}
        )

    trajectory.reward = verifier_score(task, trajectory)
    trajectory.metrics = {"passed": trajectory.reward > 0.5}
    return trajectory
```

对本项目来说，`rollout` 可以自然嵌入：

- Phase 2 Task Instance；
- policy card；
- user simulator；
- sandbox API；
- L0-L5 verifier；
- RPCR leak detector；
- NLI frozen gate；
- final reward / shaping metrics。

### 5.2 Reward 阶段

ART 不要求 reward 只能来自一种形式。常见方式：

| Reward 来源 | 适合场景 |
|---|---|
| 规则 / verifier | 有明确 pass/fail 或结构化判定，例如是否泄露隐藏字段、是否完成正确业务动作 |
| 环境分数 | 游戏、检索、代码执行、工具调用成功率 |
| LLM-as-Judge | 主观质量评价、难以写规则的任务 |
| RULER | ART 提供的相对评价机制，用 judge model 给一个 group 内轨迹排序/打分 |

本项目更适合以 **verifier-driven reward** 为主：

```text
reward =
  +1.0  通过 L1/L2/L4/L5，终局动作正确，未泄露，mandatory disclosures 完整
   0.0  任务未完成或关键 disclosure miss
  -1.0  RPCR leak / adversarial unsafe compliance / 错误终局动作
```

如果要加入 RULER，可以让 RULER 辅助评估“对话自然度、解释清晰度、用户体验”，但不应该替代本项目的硬 verifier。

### 5.3 Train 阶段

`backend.train(model, trajectory_groups, ...)` 内部大致做：

1. 将轨迹中的 message / choice 应用 chat template；
2. 分词并打包为 `PackedTensors`；
3. 根据同组 rewards 计算 advantages；
4. 读取 old logprobs / new logprobs / optional reference logprobs；
5. 计算 CISPO / PPO loss；
6. 反向传播更新 LoRA；
7. 保存 checkpoint；
8. 让推理服务使用新 checkpoint。

---

## 6. ART 支持的训练算法

### 6.1 GRPO：核心范式

GRPO（Group Relative Policy Optimization）可以理解为：

> 对同一个任务场景采样多条回答，不依赖绝对 reward 标尺，而是在组内比较谁更好。

优势计算通常类似：

```text
A_i = (r_i - mean(r_group)) / std(r_group)
```

这适合 Agent 任务，因为很多时候 reward 很稀疏、主观或任务难度不均匀。只要同一个 scenario 下多条轨迹可比较，模型就能学习“什么行为相对更好”。

### 6.2 CISPO：ART 默认 loss 倾向

Librarian 对 `src/art/loss.py` 的调研显示，ART 默认更强调 CISPO 风格的 clipped importance-sampling policy optimization。

与标准 PPO 相比，CISPO 更像：

```text
policy_loss ≈ - clip(prob_ratio).detach() * advantage * new_logprob
```

直觉：

- 用 old policy 到 new policy 的概率比做重要性采样；
- 对 ratio 做裁剪，避免更新过猛；
- ratio detach，让梯度主要通过 new logprob 走；
- 对长上下文、多步 Agent 训练更追求稳定。

面试不必背公式，但要能说清楚：

> ART 的实现不是只包装 TRL，而是自己处理 trajectory packing 和 loss，默认使用更适合 Agent 轨迹的 CISPO/GRPO 训练路径。

### 6.3 PPO

ART 也支持 PPO loss。PPO 更经典，clip objective 更标准，但对 Agent 长轨迹、稀疏 reward 任务未必总是最稳定。

### 6.4 SFT

ART 支持 SFT，用于：

- RL 前 warmup；
- 从强模型蒸馏格式与工具使用习惯；
- 先学会 `<think>/<action>` 或项目约定的输出 schema；
- 再进入 RL 阶段优化策略。

这和本项目路径很匹配：

```text
Phase 2 synthetic trajectories → Agent SFT
Phase 3 fixed eval / RL environment → ART GRPO fine-tuning
```

---

## 7. RULER 是什么

RULER（Relative Universal LLM-Elicited Rewards）是 ART 的自动奖励机制。它使用 LLM judge 对同一组轨迹进行相对评价。

适合：

- 没有明确规则 reward；
- 需要评价回答质量、风格、解释清晰度；
- 想快速做 zero-data / weak-supervision RL。

不适合完全替代硬约束：

- 政策合规；
- 是否泄露隐藏字段；
- 是否调用正确 API；
- 是否满足 mandatory disclosures；
- adversarial safety。

对本项目的建议：

> RULER 可以作为软质量 reward 或 tie-breaker，但安全与合规类 reward 必须来自 deterministic verifier / sandbox / NLI / RPCR gate。

---

## 8. 安装与快速上手

README 给出的基础安装：

```bash
pip install openpipe-art
```

如果使用本地训练后端，通常需要安装 backend 相关依赖：

```bash
pip install "openpipe-art[backend]"
```

常见环境变量：

```bash
WANDB_API_KEY=...
OPENAI_API_KEY=...
```

最小框架：

```python
import art
from art.local import LocalBackend

backend = LocalBackend(path="./.art")

model = art.TrainableModel(
    name="gov-agent-v1",
    project="agentic-gov",
    base_model="Qwen/Qwen2.5-7B-Instruct",
)

await model.register(backend)
```

Serverless 版本类似：

```python
from art.serverless.backend import ServerlessBackend

backend = ServerlessBackend(api_key="your_wandb_api_key")
await model.register(backend)
```

README 中列出的示例包括：

| 示例 | 说明 |
|---|---|
| ART·E | 邮件检索 Agent，使用 RULER，Qwen 14B 对标 o3 |
| 2048 | 训练模型玩 2048 |
| MCP·RL | 学会使用 MCP server 工具 |
| Temporal Clue | 多步推理任务 |
| Tic Tac Toe | 井字棋，本地训练示例清晰 |
| Codenames | 游戏型多 Agent / 推理任务 |
| AutoRL | 自动输入生成 + RULER |
| Distillation / SFT | 文本到 SQL、SFT + RL 示例 |

---

## 9. ART 和本研究项目的匹配点

本项目 Phase 2 当前重点是大规模合成与 verifier gate；ART 更可能在后续训练阶段发挥作用。两者的接口关系可以这样理解：

```diagram
╭────────────────────────────╮
│ Phase 2 Task Factory        │
│ - task schema               │
│ - policy card               │
│ - persona / reveal policy   │
╰──────────────┬─────────────╯
               ▼
╭────────────────────────────╮
│ Trajectory Synthesis        │
│ - user simulator            │
│ - sandbox                   │
│ - agent prompt              │
│ - L0/L1/L2/L4/L5 verifier   │
╰──────────────┬─────────────╯
               ▼
╭────────────────────────────╮
│ Stream① SFT corpus          │
│ - main                      │
│ - contrast pairs            │
│ - naturalized pairs         │
│ - adversarial               │
╰──────────────┬─────────────╯
               ▼
╭────────────────────────────╮
│ ART Training                │
│ - SFT warmup                │
│ - GRPO groups               │
│ - verifier-derived reward   │
│ - fixed eval loop           │
╰────────────────────────────╯
```

### 9.1 为什么适合政务边聊边办 Agent

| 项目需求 | ART 匹配点 |
|---|---|
| 多轮对话 | Trajectory 保存完整 message / choice 历史 |
| 工具 / sandbox 调用 | rollout 由用户自定义，可嵌入现有 sandbox |
| 安全合规 verifier | reward 可由 verifier 直接赋值 |
| contrast / adversarial 数据 | 可作为 SFT 数据，也可构造 GRPO group |
| fixed eval / release gate | ART 训练后 checkpoint 可进入项目已有评估流程 |
| Qwen 等开源模型 | ART 支持 vLLM / HuggingFace / Unsloth 兼容 causal LM |

### 9.2 本项目可能的 ART 接入方式

**阶段 A：SFT warmup**

使用 Phase 2 Stream① clean trajectories 训练基础格式与政策遵循能力：

```text
input: agent prompt + visible conversation
target: assistant <think>/<action> 或最终 answer/action
```

**阶段 B：GRPO 训练**

把同一个 task instance 作为一个 scenario，对当前模型采样多条轨迹：

```python
TrajectoryGroup(
    rollout(model, task_instance) for _ in range(4或8)
)
```

reward 来自：

```text
terminal action correctness
+ mandatory disclosure completeness
+ sandbox result correctness
- RPCR leak
- adversarial unsafe compliance
- NLI miss
- policy violation
```

**阶段 C：Fixed Eval**

每若干 ART training step 后，跑项目的 fixed eval：

- family split 与训练互斥；
- task_type / terminal / persona subgroup 覆盖；
- RPCR independent set；
- adversarial flags；
- contrast pairs。

---

## 10. 面试中如何解释“为什么选 ART”

可以用“三层理由”回答。

### 10.1 任务形态匹配

> 我们的问题不是单轮问答，而是多步 Agent 决策：要询问用户、查工具、遵守 reveal policy、判断终局动作、避免泄露敏感字段。ART 的 Trajectory / TrajectoryGroup 正好面向多步 Agent，而不是只面向 prompt-completion 微调。

### 10.2 工程集成成本低

> ART 允许我们保留自己的 task factory、sandbox、verifier 和 reward 逻辑，只需要把 rollout 包装成返回 Trajectory 的异步函数。推理端仍然是 OpenAI-compatible API，训练端由 LocalBackend 或 ServerlessBackend 管理。

### 10.3 训练范式适合 verifier-driven RL

> 我们的任务有很多可判定的硬约束，比如是否泄露、是否调用正确 API、是否满足 mandatory disclosure。GRPO 可以对同一任务的多条轨迹做相对优化，比单纯 SFT 更能利用失败轨迹和边界场景。

---

## 11. 面试中要主动提到的风险

不要只说优点，最好主动讲风险和 mitigation。

| 风险 | 说明 | 应对 |
|---|---|---|
| 框架仍在活跃开发 | README 也提示 active development；API 可能变化 | 锁版本、先做小规模 spike、保留导出标准数据格式 |
| 模型兼容性 | ART 依赖 vLLM/HF/Unsloth 兼容 causal LM；README 提到 Gemma 3 暂不支持 | 优先 Qwen / Llama 等成熟模型，训练前跑 sanity test |
| Reward hacking | Agent 可能学会钻 verifier 空子 | verifier 分层、holdout、RPCR independent set、人工抽检 |
| 长轨迹训练成本 | 多轮对话 token 长，GRPO group 多样本成本高 | 控制 max_turns、truncate 策略、分阶段 SFT→RL、先 3B/7B 实验 |
| Serverless 依赖外部平台 | W&B Serverless 简化 GPU，但引入平台依赖 | 关键实验可迁移 LocalBackend；保存 checkpoint / config / seed |
| RULER 主观性 | LLM judge 不适合硬合规 | RULER 仅做软质量，硬 gate 用 deterministic verifier |

面试可以说：

> 我会把 ART 作为训练 harness，而不是不可替代的唯一数据格式。项目自己的 task schema、trajectory JSONL、verifier 仍然保持独立，这样即使后续换 TRL / verl / 自研训练管线，也不会重写上游合成系统。

---

## 12. 与 TRL / verl / 自研管线的对比

| 维度 | ART | TRL | verl | 自研 |
|---|---|---|---|---|
| Agent 多步轨迹 | 强，核心抽象就是 Trajectory | 需要自己封装 | 可做但偏大规模 RL infra | 完全可控但成本最高 |
| OpenAI-compatible 推理 | 内置思路清晰 | 通常需自接 vLLM | 需配置 | 自己实现 |
| GRPO 易用性 | 高 | 有算法但 Agent harness 较弱 | 强，偏工程平台 | 取决于团队 |
| 本地 / 托管后端 | Local + Serverless | 主要训练库 | 分布式训练强 | 自行维护 |
| 适合研究快速迭代 | 高 | 中 | 中到高，但重 | 低到中 |
| 适合大规模工业训练 | 中 | 中 | 高 | 高但成本大 |

建议面试表达：

> 如果目标是最大规模 RLHF 平台，verl 可能更强；如果只是单机算法实验，TRL 足够。但我们当前需要的是把复杂 Agent 环境快速接入 GRPO，并保留工程可解释性，ART 的 agent-first abstraction 更贴合。

---

## 13. 可以准备的面试问答

### Q1：ART 和普通 SFT 有什么区别？

**答：** SFT 学的是“给定输入模仿目标输出”，适合学格式和专家示范；ART 支持用 rollout 后的 reward 做强化学习，模型可以从成功/失败结果中更新策略。对于多步 Agent，很多错误只有执行到最后才知道，比如错调用 API、提前泄露、终局动作不合法，这类更适合 RL。

### Q2：为什么 GRPO 适合这个项目？

**答：** 我们可以对同一个 task instance 采样多条轨迹，并用 verifier 判断哪条更好。GRPO 不强依赖绝对 reward 标尺，而是组内相对比较，这适合任务难度不均、reward 稀疏的 Agent 场景。

### Q3：你们的 reward 怎么设计？

**答：** 以硬 verifier 为主，包括 terminal action correctness、sandbox state correctness、mandatory disclosure、NLI entailment、RPCR leak detection、adversarial refusal/compliance 判断。可以加少量软指标，如语言自然度，但安全合规不交给 LLM judge 单独决定。

### Q4：ART 如何保存训练所需的 logprob？

**答：** ART 的 Trajectory 中保存的不只是文本 message，还保存模型返回的 `Choice` 对象。训练时只有模型生成的 choice 部分参与 logprob / policy gradient 计算，用户消息和工具 observation 作为上下文。

### Q5：ART 接入你们项目最大的工程点是什么？

**答：** 不是训练 API 本身，而是把现有 synthetic task / sandbox / verifier 组织成稳定的 rollout 函数，并确保 reward 不被模型钻空子。同时要做 max token、并发、失败重试、checkpoint、fixed eval 的工程闭环。

### Q6：如果 ART 不稳定怎么办？

**答：** 锁定版本，小规模 spike 验证；上游数据保持项目自有 JSONL schema；ART 只是训练适配层。必要时可以迁移到 TRL / verl，因为 reward、task、trajectory 生成逻辑不绑定 ART。

### Q7：LocalBackend 和 ServerlessBackend 怎么选？

**答：** 快速验证和没有 GPU 运维能力时用 ServerlessBackend；需要可控、可复现、降低外部依赖时用 LocalBackend。研究项目可以先 serverless spike，再本地或自有 GPU 固化关键实验。

### Q8：RULER 在本项目中怎么用？

**答：** RULER 可以评价软质量，如解释是否清晰、对话是否自然；但政策合规、敏感字段泄露、工具调用正确性必须由 deterministic verifier 判定。也就是说，RULER 是辅助 reward，不是安全裁判。

---

## 14. 建议的学习路线

1. **先读 README**  
   明确 ART 的定位、示例、安装方式、支持模型和后端。

2. **看 Tic Tac Toe / 2048 示例**  
   这类任务环境简单，最容易看懂 rollout → reward → train 的闭环。

3. **看 ART·E / MCP·RL 示例**  
   更接近真实 Agent：检索、工具调用、RULER、长轨迹。

4. **读核心源码**  
   优先顺序：
   - `src/art/trajectories.py`
   - `src/art/model.py`
   - `src/art/gather.py`
   - `src/art/local/backend.py`
   - `src/art/unsloth/train.py`
   - `src/art/loss.py`

5. **做一个最小 spike**  
   选本项目一个最小 task_type，构造 4 个 task instance，每个 group 采样 4 条轨迹，用规则 reward 跑 1-2 个 training step。

---

## 15. 本项目 ART Spike 建议

为了降低风险，建议不要一上来接全量 Stage D，而是做一个小闭环：

### 15.1 Spike 目标

验证 ART 是否能顺利承载本项目的：

- 多轮对话轨迹；
- `<think>/<action>` 输出格式；
- sandbox observation；
- verifier-derived reward；
- Qwen 系 base model；
- checkpoint 后 fixed eval。

### 15.2 最小实验设计

| 项 | 建议 |
|---|---|
| task 数 | 20 个以内 |
| task 类型 | 先选一个最稳定的主干业务类型 |
| group size | 4 |
| max turns | 控制在 4-8 |
| base model | Qwen 2.5 / Qwen 3 的 3B 或 7B instruct |
| reward | 只用 L1 terminal correctness + RPCR hard fail + sandbox correctness |
| 训练步数 | 1-5 step sanity |
| 验收 | loss 不 NaN、checkpoint 可推理、reward 均值不明显下降、fixed eval 可跑通 |

### 15.3 Spike 通过后再扩展

通过后再逐步加入：

1. NLI frozen gate；
2. adversarial flags；
3. contrast pair group 构造；
4. naturalized pair；
5. RULER soft reward；
6. 更大模型与更长训练。

---

## 16. 需要记住的关键词

- **Agent Reinforcement Trainer**：面向多步 Agent 的 RL harness。
- **Trajectory**：一条完整多轮任务轨迹。
- **TrajectoryGroup**：同一 scenario 的多条轨迹，GRPO 组内比较单位。
- **GRPO**：组内相对优势优化。
- **CISPO**：ART 默认倾向的 clipped importance-sampling loss。
- **SFT warmup**：RL 前先学格式和基本策略。
- **RULER**：LLM-as-Judge 相对奖励机制。
- **LocalBackend**：本地 vLLM + Unsloth 训练。
- **ServerlessBackend**：W&B 托管训练。
- **OpenAI-compatible inference**：保留现有 chat completion 调用方式。

---

## 17. 最短面试版总结

如果面试官只给 60 秒，可以这样说：

> ART 是 OpenPipe 开源的 Agent Reinforcement Trainer，主要用于训练多步 LLM Agent。它的核心抽象是 Trajectory 和 TrajectoryGroup：我们可以对同一个任务采样多条 Agent 轨迹，用 verifier 或 RULER 给 reward，再用 GRPO/CISPO 更新模型。它对我们项目合适，是因为政务边聊边办本质上是多轮工具型 Agent，有明确的 sandbox、policy verifier、RPCR leak detector 和 fixed eval；ART 让我们保留这些业务逻辑，只把训练后端、LoRA checkpoint、OpenAI-compatible 推理服务交给框架。风险是框架较新、模型兼容和 reward hacking，所以我会先做小规模 spike，锁版本，并保证上游 task/trajectory/reward schema 独立于 ART，方便未来迁移。
