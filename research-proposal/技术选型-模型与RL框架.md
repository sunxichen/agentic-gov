# 技术选型：模型与 RL 训练框架

> 日期：2026-04-16
> 状态：**选型完成**

---

## 1. 选型背景

本文档记录政务"边聊边办"Agentic RL 研究项目的技术选型过程，覆盖：

- **基座模型**：参数量级、模型系列
- **微调方式**：LoRA / QLoRA / 全参
- **RL 训练框架**：五大候选框架深度对比
- **算力方案**：云端租用平台与配置

选型原则：**以最小基础设施成本、最快到达"做实验、出结论"阶段为目标**。

---

## 2. 基座模型选型

### 2.1 Agent 模型

| 维度 | 决策 |
|------|------|
| **模型** | **Qwen3-8B** |
| **理由** | 中文能力 7B 级最强；标准 Transformer 架构，RL 框架兼容性最好；社区 GRPO 实践多；tool calling 格式原生支持；Qwen3 系列不再区分 base/instruct 后缀，`Qwen3-8B` 本身即为 instruct 模型（内置 thinking 模式） |

**为什么不选 Qwen3.5？** Qwen3.5 采用 Gated DeltaNet 混合架构，虽然推理效率更高，但：
- 架构较新，RL 训练框架（TRL / OpenRLHF / VERL）的 GRPO 实现尚未充分验证
- Small 系列（0.8B-9B）默认关闭 thinking 模式，与我们的 `<think>` 内嵌思考方案有冲突风险
- 标准 Transformer 的 Qwen3-8B 在所有框架上都是"已验证配置"，踩坑概率最低

### 2.2 Simulator 模型

| 维度 | 决策 |
|------|------|
| **模型** | **Qwen3-4B** |
| **理由** | Qwen3-4B 能力相当于 Qwen2.5-7B（官方 benchmark），中文理解力足够模拟用户角色；FP16 仅 ~8GB 显存；SFT 后冻结只做推理，小模型够用 |

### 2.3 NLI Checker

| 维度 | 决策 |
|------|------|
| **模型** | `chinese-roberta-nli` 或同类轻量判别模型 |
| **理由** | ~300MB，CPU 可运行，不占 GPU 显存；Phase 5 校准后冻结 |

---

## 3. 微调方式选型

### 3.1 决策：分阶段策略

| 阶段 | 方式 | 理由 |
|------|------|------|
| Simulator SFT | LoRA rank 64 | 冻结后只做推理，LoRA 够用 |
| Agent SFT | LoRA rank 64-128 | SFT 阶段 LoRA 与全参差距 <2% |
| Agent GRPO（验证期） | **QLoRA 4-bit** | 单卡 ~15GB，快速验证 reward 曲线 |
| Agent GRPO（正式训练） | **LoRA 16-bit rank 128** | 效果更好，2×4090 dedicated 模式可承载 |

### 3.2 LoRA 效果评估

本任务动作空间小（4 种 action type）、输出格式固定（`<think>` + `<action>` XML），属于**受限决策任务**，恰好是 LoRA RL 表现最好的场景——不需要大范围重塑参数分布，只需学会在有限策略空间里选最优路径。

社区证据：DeepSeek-R1 社区复现表明 LoRA rank 128 在受限任务上能复现 ~90% 的全参效果。

推荐 LoRA 配置：
```text
rank: 128
alpha: 64
target_modules: q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj
```

### 3.3 消融实验价值

QLoRA vs LoRA 16-bit 的效果对比本身是一个有价值的实验点，可纳入论文消融实验。

---

## 4. 算力方案

### 4.1 平台选择：AutoDL

| GPU | 显存 | 时价（会员） |
|-----|------|-------------|
| RTX 4090 | 24GB | ~¥1.88/时 |
| RTX 3090 | 24GB | ~¥1.25/时 |

### 4.2 推荐配置

**正式训练：2×RTX 4090**

```text
GPU 0: Agent GRPO 训练（LoRA Qwen3-8B）   ~20GB 显存
GPU 1: vLLM 推理（rollout generation）     ~16GB 显存
       Simulator 推理可共用或 CPU 运行

成本：2 × ¥1.98 = ¥3.96/时
```

### 4.3 各阶段成本估算

| 阶段 | GPU | 预估时长 | 预估费用 |
|------|-----|---------|---------|
| 数据合成 + 预处理 | 无卡/CPU | 2-3天 | ~¥5 |
| Simulator SFT | 1×4090 | 3-5小时 | ~¥10 |
| Agent SFT | 1×4090 | 5-8小时 | ~¥16 |
| Agent GRPO 训练 | 2×4090 | 3-7天 | ¥285-665 |
| 评估 & 消融 | 1×4090 | 10-20小时 | ~¥40 |
| **总预估** | | | **¥350-750** |

### 4.4 省钱策略

- 先用 3090 调试（¥1.32/时），跑通后切 4090
- GRPO rollout 数 K 从 4 开始，验证后再扩到 8/16
- AutoDL 保存镜像（30GB 免费），避免重装环境
- 学生认证享 95 折 + 每月赠 3090 算力券

---

## 5. RL 训练框架选型

### 5.1 我们的研究对框架的需求维度

从最终研究方案和 Phase 0 任务定义中，提取出对 RL 框架的具体需求：

| 需求维度 | 来源 | 具体要求 |
|---------|------|---------|
| **D1: GRPO 算法** | 方案 §1/§6 | 必须原生支持 GRPO（Group Relative Policy Optimization），支持 K 个 rollout 的组内对比 |
| **D2: 多轮对话 rollout** | 方案 §4.4/§5 | Agent 与 frozen simulator 多轮交互（最多 ~10 轮），每 turn 包含 user → assistant → tool 三种角色 |
| **D3: 工具调用（sandbox 交互）** | 方案 §5/Phase0 §4 | Agent 输出 `Call_API` 后需调用外部 sandbox 执行，sandbox 返回结果作为下一轮 observation |
| **D4: per-token loss mask** | 方案 §3.2 | 只对 assistant 生成的 token（`<think>` + `<action>`）计算梯度；simulator 回复、tool observation 的 token 需 mask=0 |
| **D5: LoRA / QLoRA** | §3 选型 | 必须支持 LoRA 或 QLoRA 训练模式，不能要求全参微调 |
| **D6: 2×RTX 4090 可行** | §4 选型 | 48GB 总显存，无 NVLink，PCIe 连接；必须能在此配置上完成 8B 模型的 GRPO 训练 |
| **D7: 终局 reward（非 per-step）** | 方案 §6.1 | Reward 在 episode 结束时统一计算（`R_total`），非每步即时 reward |
| **D8: 自定义 reward 函数** | 方案 §6.2-6.3 | 需要接入自定义的分解式 reward（`R_complete` + `R_disclosure` + `R_escalate` - `P_turns` - `P_failed_calls`），包含 golden_final_state 比对、NLI 检查等外部逻辑 |
| **D9: Frozen simulator 集成** | 方案 §7 | Simulator 是独立的 SFT 模型，冻结参数，只做推理；框架需支持在 rollout 中调用外部模型 |
| **D10: Qwen3 模型支持** | §2 选型 | 必须兼容 Qwen3-8B 的 tokenizer 和 chat template |
| **D11: 上手成本** | 项目约束 | 求职 + 学习目的，总时间有限（~8 周），框架不应吃掉超过 1 周的搭建时间 |

### 5.2 候选框架概览

| 框架 | 开发方 | 核心定位 | GitHub Stars |
|------|--------|---------|-------------|
| **[ART](https://github.com/OpenPipe/ART)** | OpenPipe | 多轮 Agent RL 训练，LoRA-first，开发者友好 | ~2k |
| **[VERL](https://github.com/verl-project/verl)** | 字节跳动 Seed | HybridFlow 架构，大规模分布式 RL | ~8k |
| **[OpenRLHF](https://github.com/openrlhf/openrlhf)** | 社区 | Ray + vLLM + DeepSpeed，通用 RLHF/GRPO | ~9.4k |
| **[AReaL](https://github.com/inclusionAI/AReaL)** | 清华 IIIS + 蚂蚁 | 全异步 RL，proxy-based Agent 集成 | ~3k |
| **[Slime](https://github.com/THUDM/slime)** | 清华 THUDM (GLM) | Megatron + SGLang，RL at scale | ~2k |
| **[Unsloth](https://unsloth.ai)** | Unsloth AI | 极致显存优化，单卡 GRPO | ~30k+ |
| **[rLLM](https://github.com/rllm-org/rllm)** | Berkeley Sky Computing Lab | 框架无关 SDK，多后端 RL 编排 | ~5.4k |

### 5.3 各框架逐维度评估

#### 评分标准
- ✅ 原生支持，开箱即用
- ⚠️ 支持但有限制或需额外开发
- ❌ 不支持或不可行

| 需求维度 | ART | VERL | OpenRLHF | AReaL | Slime | Unsloth | rLLM |
|---------|-----|------|----------|-------|-------|---------|------|
| **D1: GRPO** | ✅ CISPO/PPO/GRPO | ✅ 原生 | ✅ `group_norm` | ✅ 原生 | ✅ 默认算法 | ✅ via TRL | ✅ 原生默认算法 |
| **D2: 多轮 rollout** | ✅ `Trajectory` 任意深度 | ✅ `BaseInteraction` | ✅ `MultiTurnAgentExecutor` | ✅ `arun_episode` proxy | ✅ custom generate | ❌ 仅单轮 | ✅ `MultiTurnWorkflow` |
| **D3: 工具调用** | ✅ OpenAI tool call 格式 | ✅ `BaseTool` | ✅ `AgentInstance.step()` | ✅ 任意 OpenAI 兼容 | ✅ 外部 HTTP | ❌ 不支持 | ✅ `ToolEnvironment` |
| **D4: per-token mask** | ✅ `assistant_mask` 自动 | ✅ `response_mask` 自动 | ✅ `action_ranges` 记录 | ✅ conversation tree | ✅ `loss_mask` | ❌ 无多轮 | ✅ `mask=[0,1]` 向量 |
| **D5: LoRA/QLoRA** | ✅ Unsloth 4-bit + 16-bit | ✅ HF PEFT | ✅ HF PEFT | ✅ FSDP2 + SGLang | ❌ 不支持 | ✅ 极致优化 | ⚠️ LoRA 原生；QLoRA 需额外配置 |
| **D6: 2×4090** | ✅ dedicated 模式原生 | ⚠️ 需 offload + tp=1 | ⚠️ colocate + sleep | ⚠️ 非官方配置 | ❌ 需 8×H100+ | ✅ 单卡即可 | ⚠️ Tinker 有隐性依赖 |
| **D7: 终局 reward** | ✅ `trajectory.reward` | ✅ 默认 trajectory-level | ✅ episode 结束赋值 | ✅ episode reward | ✅ custom reward | ✅ reward function | ✅ broadcast 模式 |
| **D8: 自定义 reward** | ✅ 纯 Python 函数 | ⚠️ 需自定义 RewardManager | ✅ `AgentInstance.step()` | ✅ `arun_episode` 返回 | ✅ custom rm | ✅ 纯 Python | ✅ `@rllm.evaluator` |
| **D9: Frozen simulator** | ✅ 外部模型随意调用 | ✅ `BaseInteraction` | ✅ 外部环境 | ✅ proxy 透明转发 | ✅ 外部 HTTP | ❌ 无环境接口 | ⚠️ Workflow 手动接线 |
| **D10: Qwen3** | ✅ Qwen 系列有专门处理 | ✅ 官方示例 | ✅ 支持 | ✅ FSDP2 支持 | ✅ 专用配置 | ✅ 官方 notebook | ✅ 默认模型即 Qwen3-8B |
| **D11: 上手成本** | ✅ pip install + 写 rollout | ⚠️ Ray + SGLang + Hydra | ⚠️ Ray + DeepSpeed | ⚠️ 较新，文档少 | ❌ Megatron 专业知识 | ✅ Colab 即跑 | ⚠️ Tinker=隐性云依赖；verl=需 Ray |

#### 汇总得分

| 框架 | ✅ 数 | ⚠️ 数 | ❌ 数 | 综合评价 |
|------|------|------|------|---------|
| **ART** | **11** | 0 | 0 | 全维度满足，最匹配 |
| **VERL** | 7 | 3 | 1 | 功能全但基础设施重 |
| **OpenRLHF** | 8 | 2 | 1 | 成熟但配置复杂 |
| **AReaL** | 7 | 3 | 1 | 设计先进但太新 |
| **Slime** | 5 | 1 | 5 | 硬件和 LoRA 不可行 |
| **Unsloth** | 7 | 0 | 4 | 单轮极致，多轮不行 |
| **rLLM** | 7 | 4 | 0 | Tinker 后端即 ART 底层，过度抽象 |

### 5.4 各框架详细分析

#### 5.4.1 ART（OpenPipe）— 🏆 推荐

**核心设计**：你写 rollout，框架只管训练。没有 BaseInteraction / BaseTool 等抽象层，你的 Python 代码就是环境。

**架构**：
```text
你的 rollout 代码 ─── OpenAI 兼容 API ──► vLLM（当前 LoRA 权重）
       │                                           │
       │  Trajectory（messages + choices + reward）  │
       ▼                                           │
  backend.train()  ◄── packed tensors ────────────┘
       │
       ▼
  Unsloth/TRL GRPOTrainer → 保存新 LoRA → 加载到 vLLM
```

**优势**：
- **多轮对话原生**：`Trajectory.messages_and_choices` 是任意深度的消息列表，Choice 对象自动携带 logprobs
- **per-token mask 自动**：`assistant_mask` 精确到 token，agent 输出 mask=1，simulator/tool 回复 mask=0
- **Tool calling 原生**：支持 OpenAI function calling 格式，Qwen3 的 tool call 有专门处理
- **2×4090 完美**：`trainer_gpu_ids=[0], inference_gpu_ids=[1]` dedicated 模式，训练推理并行
- **LoRA + QLoRA 都支持**：基于 Unsloth，`load_in_4bit=True/False` 切换
- **上手极简**：无 Ray、无 Hydra、无 SGLang 硬依赖；pip install + 写 rollout 函数即可
- **自定义 reward 零开销**：episode 结束赋值 `trajectory.reward = compute_reward(...)` 即可

**风险**：
- 项目相对较新（~2k stars），社区体量不如 VERL/OpenRLHF
- 大规模分布式训练支持不如 VERL（但我们不需要）

**与我们场景的适配**：
```python
async def rollout(model, scenario):
    trajectory = art.Trajectory(tools=TOOL_SCHEMAS)
    trajectory.messages_and_choices.append({"role": "user", "content": scenario["opening_message"]})
    
    for turn in range(MAX_TURNS):
        # Agent 生成（自动记录 logprobs）
        response = await model.openai_client().chat.completions.create(
            model=model.get_inference_name(), messages=trajectory.messages(), tools=TOOL_SCHEMAS
        )
        trajectory.messages_and_choices.append(response.choices[0])
        
        action = parse_action(response.choices[0].message)
        if action.type == "Call_API":
            result = sandbox.execute(action.tool_name, action.tool_args)
            trajectory.messages_and_choices.append({"role": "tool", "content": json.dumps(result)})
        elif action.type == "Ask_User":
            user_reply = frozen_simulator.respond(action.content, scenario)
            trajectory.messages_and_choices.append({"role": "user", "content": user_reply})
        elif action.type in ("Finish", "Escalate"):
            break
    
    # 终局 reward 计算
    actual_state = sandbox.export_state()
    trajectory.reward = compute_reward(actual_state, scenario["golden_final_state"], ...)
    return trajectory
```

#### 5.4.2 VERL（字节跳动）

**核心设计**：HybridFlow 混合控制器，单进程算法逻辑 + 多进程分布式计算。

**优势**：
- 生产级验证（字节跳动内部大规模使用）
- `BaseInteraction` 接口概念上匹配 frozen simulator
- per-token loss mask 内置
- 有 Qwen3-8B + GRPO LoRA 的 2 GPU 官方示例

**劣势（对我们的场景）**：
- **基础设施重**：必须 SGLang + Ray 集群，即使单机 2 卡也要启 Ray
- **多轮 Agent 代码在 `experimental/` 目录**：`ToolAgentLoop` 标记为实验性，API 可能变更
- **三套不兼容生态**：verl / verl-tool / verl-agent 各有自己的 BaseTool 定义
- **配置复杂**：Hydra + OmegaConf 深度嵌套，`rollout.yaml` 449 行
- **turn-level reward 不好接**：默认只支持 trajectory-level reward；自定义 `RewardManager` 需 ~60 行额外代码
- **`BaseInteraction` 无抽象方法强制**：忘记 override 不报错，默认返回固定文本 + 0.8 reward

**结论**：功能全面但"杀鸡用牛刀"，预计消耗 2-3 周在基础设施搭建上。

#### 5.4.3 OpenRLHF

**核心设计**：Ray + vLLM + DeepSpeed，业界最成熟的通用 RLHF 框架。

**优势**：
- 社区最大（9.4k stars），Google / ByteDance / Tencent / Alibaba 生产使用
- `MultiTurnAgentExecutor` + `AgentInstanceBase` 提供完整的多轮环境接口
- `--colocate_all_models` + sleep 模式支持小硬件
- GRPO（`--advantage_estimator group_norm`）和 REINFORCE++ 都支持

**劣势**：
- Ray 是硬依赖，即使单机也需启动 Ray 集群
- 2×4090 上需要精心调参（`--adam_offload`, `--zero_stage 3`, `--gradient_checkpointing`）
- 多轮 Agent 模式的文档不如 ART 直观

**结论**：如果 ART 遇到阻碍，OpenRLHF 是最可靠的 Plan B。

#### 5.4.4 AReaL（清华 IIIS + 蚂蚁）

**核心设计**：全异步训练——rollout 和 policy update 并发执行，2.77× 加速。

**优势**：
- 多轮 Agent 支持最原生（OpenAI proxy 模式，agent 代码零修改）
- 算法菜单最丰富（GRPO/GSPO/PPO/DAPO/Dr.GRPO/REINFORCE++/RLOO 等）
- 前缀共享树注意力，多轮训练效率高

**劣势**：
- 框架较新，2×4090 不是官方验证配置
- 官方示例假设 8×H800，适配消费级 GPU 需大量调参
- 文档和社区相对少

**结论**：设计理念先进，但踩坑风险过高。

#### 5.4.5 Slime（清华 THUDM）

**核心设计**：Megatron-LM 训练后端 + SGLang 推理，为 GLM 系列大模型打造。

**优势**：
- 多轮 agentic 支持成熟（Tau-bench 示例完整匹配我们场景）
- per-token `loss_mask` 实现优雅

**劣势**：
- **❌ 不支持 LoRA**（Megatron 后端限制）
- **❌ 最低需要 8×H100/A100**（即使最小示例 Qwen3-4B 也用 8 卡）
- 无消费级 GPU 支持

**结论**：硬件要求与我们完全不兼容，直接排除。

#### 5.4.6 Unsloth

**核心设计**：极致显存优化，让 GRPO 在消费级 GPU 上可行。

**优势**：
- 显存优化最强：QLoRA 8B 单卡 15GB，支持 110K context GRPO
- 上手最快：Colab notebook 即跑
- 社区最大（30k+ stars）

**劣势**：
- **❌ 不支持多轮环境交互**：没有 Agent executor / 环境接口
- **❌ 没有 tool calling 集成**：无法在 rollout 中调用 sandbox
- 只能做单轮 reward function 评估

**结论**：可作为快速验证工具（将多轮展平为单轮），但无法支撑正式的多轮 GRPO 训练。

#### 5.4.7 rLLM（Berkeley Sky Computing Lab）

**核心设计**：框架无关的 SDK 编排层，提供 `Workflow` + `Environment` 抽象，后端可切换 Tinker（OpenPipe）或 verl 进行实际训练。

**项目状态**：~5.4k stars，v0.3.0.pre（预发布），AWS / Fireworks AI / Modal / Together AI 赞助，有 DeepScaleR / DeepCoder / DeepSWE 等已发表成果。

**优势**：
- GRPO 原生默认算法，`MultiTurnWorkflow` 和 `ToolEnvironment` 内置
- per-token loss mask 实现精确（`mask=[0,1]` 向量）
- 自定义 reward 通过 `@rllm.evaluator` 装饰器，支持 episode 级 broadcast 模式
- 默认模型即 `Qwen/Qwen3-8B`，thinking 模式有专门处理
- 支持多 Agent 编排（LangGraph / SmolAgent 等 SDK 集成）

**关键发现——Tinker 后端本质上就是 ART**：
- rLLM 的 `tinker` 后端将 GPU 训练委托给 [Thinking Machines Lab 的 Tinker 服务](https://github.com/thinking-machines-lab/tinker-cookbook)，这正是 OpenPipe ART 的底层训练引擎
- 选择 rLLM + Tinker 后端 ≠ 选择一个新方案，而是在 ART 之上多加了一层编排抽象
- 唯一真正不同的路径是 rLLM + verl 后端（全开源自托管），但需要 Ray + vLLM + flash-attn

**劣势（对我们的场景）**：
- **Tinker 路径**：隐性依赖 OpenPipe 的闭源 Tinker 服务，不是真正独立的替代方案
- **verl 路径**：需要 Ray 集群，基础设施成本回到 VERL 同等级别
- Frozen simulator 无内置原语，需在 `Workflow.run()` 中手动接线（可行但无框架保障）
- QLoRA 不是框架级配置，需在底层引擎中额外设置
- 仍为 pre-release，API 可能变更

**结论**：rLLM 的核心价值在于多 Agent、多框架编排，对单 Agent GRPO 训练场景是过度抽象。Tinker 后端与 ART 同源，不构成差异化选择；verl 后端则回到基础设施重的老问题。不推荐替代 ART。

---

## 6. 最终选型结论

### 6.1 推荐方案

```text
🏆 首选：ART（OpenPipe）

理由：
1. 11/11 需求维度全部满足，是唯一一个无短板的框架
2. 2×4090 dedicated 模式是官方支持的一等配置
3. "你写 rollout，框架管训练"的设计哲学与我们的 sandbox + simulator 架构完美匹配
4. 上手成本最低（预计 2-3 天跑通），留出最多时间做算法实验
5. LoRA 和 QLoRA 都支持，可做消融对比
```

### 6.2 备选方案

```text
🥈 Plan B：OpenRLHF

适用场景：ART 在 Qwen3-8B 上遇到兼容性问题时
额外成本：预计多花 1-2 周搭建和调试

🥉 Plan C：Unsloth（快速验证）+ 切 ART（正式训练）

适用场景：想先用最小成本验证 reward 设计是否合理
做法：将多轮对话展平为单轮，用 Unsloth 跑单轮 GRPO 验证 reward 曲线上升
```

### 6.3 实施路径

| 阶段 | 框架 | 目标 | 硬件 | 预算 |
|------|------|------|------|------|
| **Phase 0-2**：数据 & sandbox | 无需 RL 框架 | 任务定义、数据合成、sandbox 构建 | CPU | ~¥5 |
| **Phase 3**：SFT | Unsloth 或 LLaMA-Factory | Agent SFT + Simulator SFT | 1×4090 | ~¥30 |
| **Phase 4-5**：集成验证 | ART | 跑通单个 task_type 的 GRPO 闭环 | 1×4090 | ~¥50 |
| **Phase 6**：正式 GRPO 训练 | ART dedicated | 4 个 task_type 全量 GRPO | 2×4090 | ¥300-600 |
| **Phase 7**：评估 & 消融 | ART | Eval + 消融实验 | 1-2×4090 | ~¥50 |
| **总计** | | | | **¥450-750** |

### 6.4 关于"选型对求职的价值"

本项目的核心产出是**算法方法层面的洞见**，而非框架使用经验：

| ✅ 高价值产出（面试 / 作品集） | 来自哪个阶段 |
|-------------------------------|------------|
| 多轮 Agent 的 reward function 设计与消融 | Phase 5-7 |
| GRPO 在受限决策任务上的 training dynamics 分析 | Phase 6-7 |
| Frozen simulator 保真度对策略质量的影响 | Phase 7 消融 |
| Reward hacking 的发现与缓解 | Phase 6 |
| golden_final_state outcome-based 验证 vs 过程验证的对比 | Phase 7 消融 |

**框架的选择服务于以上产出**——越快跑通训练闭环，越多时间投入高价值实验。ART 在这个维度上是最优选择。

---

## 7. 技术栈全景

```text
基座模型层：
  Agent:     Qwen3-8B + LoRA rank 128
  Simulator: Qwen3-4B + LoRA rank 64 → 冻结
  NLI:       chinese-roberta-nli → 冻结

训练框架层：
  SFT:       Unsloth / LLaMA-Factory
  RL (GRPO): ART (OpenPipe)
  推理引擎:   vLLM（ART 内置）

环境层（自建）：
  Sandbox:   Python，通用引擎 + task_type 插件
  Simulator: Qwen3-4B SFT 后冻结
  Verifier:  golden_final_state 比对 + NLI checker + hard violation 检测

算力层：
  平台:      AutoDL
  配置:      2×RTX 4090（dedicated 模式）
  预算:      ¥450-750
```
