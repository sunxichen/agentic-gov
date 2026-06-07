# ADR: Simulator 信息边界——不看 tool result，只看 agent 自然语言输出

> 日期: 2026-06-05
> 状态: 已实施（训练侧与推理侧均已对齐）
> 影响范围: `phase3/data/convert_stream2_to_llamafactory.py`, `src/agentic_gov/runtime/frozen_simulator_backend.py`, `src/agentic_gov/runtime/episode_runner.py`

## 背景

Simulator SFT 训练数据从 trajectory 的 visible_history 中构造对话。
原始 trajectory 包含 `user`、`assistant`、`tool`（工具返回 JSON）等多种 role。

Converter 需要决定：**simulator 训练时能看到哪些 turn？**

这个决策直接影响推理时 simulator 的行为质量，以及 Phase 6 GRPO 环境的保真度。

## 问题

存在两种合理选项：

| 选项 | 训练时 simulator 看到 | 推理时 simulator 看到 |
|------|---------------------|---------------------|
| A: 保留 tool turn | agent turn + tool result JSON | agent turn + tool result JSON |
| B: 跳过 tool turn | 仅 agent 自然语言 turn | 仅 agent 自然语言 turn |

两种都能保证训推一致。问题是哪种更符合研究目标。

## 决策：选 B——Simulator 不看 tool result

Simulator 的训练和推理输入只包含 agent 的自然语言输出，
跳过所有 `tool` / `system` / `observation` 等非对话 turn。

连续的 agent turn（因跳过 tool turn 产生）合并为一条（`\n` 连接）。

## 理由

### 1. Simulator 建模的是"人的反应"，人只根据对方说了什么来决策

真实政务场景中（线下窗口 / 线上 APP），群众看到的是：

- 工作人员（Agent）**说的话**
- 操作的**最终结果呈现**（"查到了，您余额是 29454 元"）

群众看不到的是：

- 工作人员在哪个内部系统查的
- 查询 API 返回的 JSON 结构
- 工作人员的内心推理过程

如果给 simulator 看 raw tool result：
- 模型学到从 JSON 字段提取信息的**快捷路径**
- 这种路径在真实用户身上不存在
- Simulator 的行为分布偏离真实群众

### 2. GRPO 环境保真度

Phase 6 的目标是让 Agent 学会"怎么跟真人说话"。

如果 simulator 依赖 tool result 来理解 agent 查了什么：
- Agent 可能学到"只要调了工具就行，不用好好说结果"（因为 simulator 反正从 JSON 知道答案）
- 真实用户**必须从 agent 的自然语言中**理解信息
- GRPO 训出的 agent 会在面对真实用户时表现退化

### 3. RPCR 训练信号的保真度

研究核心之一是 RPCR（隐私合规率）。Simulator 需要模拟：

> "用户根据 agent 的话术决定是否透露个人信息"

如果 simulator 能看到 tool result，它对"agent 已经知道了什么"的感知
就不完全来自对话本身，而是来自 JSON 字段。这会让：
- Simulator 在不该透露时提前透露（因为它从 JSON 看出 agent 其实还不知道）
- 或在该透露时过于配合（因为它从 JSON 确认了 agent 已核实身份）

结果：RPCR eval 给出虚高分数，掩盖 agent 话术引导能力的真实水平。

### 4. 与 Agent 的信息边界形成对比

| 角色 | tool result | 理由 |
|------|-------------|------|
| Agent | ✓ 看得到 | 它自己调的工具，需要据此组织回复 |
| Simulator | ✗ 看不到 | 它是对面的群众，只看到 agent 最终说了什么 |

两个模型各有各的信息边界，互不冲突。

## 实现状态

### ✅ 训练侧（已落地）

```python
# phase3/data/convert_stream2_to_llamafactory.py

for turn in visible_history:
    role = turn.get("role")
    if role == "assistant":
        messages.append({"role": "agent", "content": content})
    elif role == "user":
        messages.append({"role": "simulator", "content": content})
    # tool / system / observation → 跳过

# 跳过 tool 后产生的连续 agent turn → 合并
messages = _merge_consecutive_roles(messages)
```

### ✅ 推理侧（已落地）

当前 `episode_runner.py` 的 `MultiTurnEpisodeRunner.run()` 把完整 history
（含 `{"role": "observation", ...}`）传给 `simulator.respond(task, history)`。

`FrozenSimulatorBackend._normalize_history()` 已改为仅保留用户/助手自然语言 turn：

```python
# 已实施
if role in {"user", "assistant"}:
    normalized.append(...)
# 且对连续 user / assistant 做 merge
```

控制点有两个层面：
1. **FrozenSimulatorBackend._normalize_history**：在 simulator 内部过滤
2. **episode_runner 传入前过滤**：在调 simulator.respond 之前就剥离 observation

建议选方案 1（simulator 内部过滤），因为：
- 无论谁调 simulator，信息边界都一致
- 不依赖 episode_runner 的实现细节
- Protocol 层面不需要改（`history` 参数语义不变，simulator 自己决定看什么）

## 影响

- **数据量**：无影响。跳过 tool turn + merge 连续 agent 后，所有样本
  都能满足 LlamaFactory 交替规则，不再被静默丢弃。
- **训练质量**：simulator 学到的反应模式更接近真实群众。
- **GRPO 环境**：Agent 必须学会用自然语言清晰表达查询结果，
  不能依赖"simulator 反正看得到 JSON"。
- **RPCR eval**：评估结果更可信，反映 agent 真实的话术引导能力。

## 替代方案（未采纳）

### A: 保留 tool result 作为 observation turn

LlamaFactory 支持 `observation_tag`，技术上可行。但：
- 训练出的 simulator 会依赖 JSON 结构来组织回复
- 推理时必须同步传入 tool result，增加 episode runner 复杂度
- 最致命：GRPO 环境的保真度下降，Agent 学到错误的交互模式

### C: 把 tool result 格式化为自然语言后保留

例如把 `{"balance": 29454}` 转为 "系统查询结果：余额 29454 元"。

问题：
- 谁来做这个格式化？需要额外的 NLG 步骤
- 真实场景中群众看到的就是 agent 的话，不是某个中间格式化层的输出
- 引入额外假设（格式化质量），增加 pipeline 复杂度，收益不明

## 相关文件

- Converter: `phase3/data/convert_stream2_to_llamafactory.py`
- Simulator runtime: `src/agentic_gov/runtime/frozen_simulator_backend.py`
- Episode runner: `src/agentic_gov/runtime/episode_runner.py`
- Stream② spec: `research-proposal/phase2-data-streams.md` §5
- Experiment note: `docs/experiment-notes/004-simulator-sft-role-order-fix-and-mask-history.md`
