# Think 机制方式对比

本文总结两种常见的 Think 建模方式，并说明为什么主方案选择方式二。

## 1. 两种方式的定义

### 方式一：Think 作为独立 action type

把 Think 视为动作空间中的一种显式动作，和 `Ask_User`、`Call_API`、`Finish`、`Escalate/Handoff` 平级。Agent 每一步都需要先决定“现在是继续想，还是去做”。

典型轨迹：

```text
Turn 1: Agent -> Think
Turn 2: Agent -> Call_API
Turn 3: Tool  -> Observation
Turn 4: Agent -> Think
Turn 5: Agent -> Ask_User / Call_API / Finish ...
```

### 方式二：Think 内嵌在每个 assistant turn 中

不把 Think 当作独立动作，而是要求每个 assistant turn 都先输出 `<think>...</think>`，再输出 `<action>...</action>`。Think 是动作前的内部推理步骤，而不是额外的一轮交互。

典型轨迹：

```text
Turn 1: Agent -> <think>...</think> <action>Call_API</action>
Turn 2: Tool  -> Observation
Turn 3: Agent -> <think>...</think> <action>Ask_User / Call_API / Finish ...</action>
```

## 2. 两种方式的共同点

- 信息流完全一致，都是 `Think -> Act -> Observe -> Think -> ...`
- 都能做到“基于 tool / API 返回结果再思考”
- 都支持多轮推理、错误恢复和状态更新
- 都可以和 ReAct 风格的训练数据兼容

所以，两者的主要差异**不在推理能力本身**，而在训练目标、轨迹建模和 reward 设计。

## 3. 关键区别

### 3.1 RL 学习的对象不同

方式一中，模型需要学习两个问题：

- 现在要不要先 Think？
- Think 完之后该做什么？

方式二中，模型只需要学习一个问题：

- 在本轮动作前，Think 的内容应该是什么？

也就是：

- 方式一学习“要不要想”
- 方式二学习“想什么”

### 3.2 对 turn 数的影响不同

方式一里，Think 是独立 turn，会增加 trajectory 的交互轮数。

这意味着：

- 会显著拉长 episode
- 会直接影响 `Average Turns to Completion`
- 如果有 `P_turns` 惩罚，Think turn 也会被一起惩罚

方式二里，Think 内嵌在 assistant turn 中，不额外增加交互轮数。

### 3.3 轨迹 schema 不同

方式一的 schema 更像：

```json
{
  "turn_index": 2,
  "role": "assistant",
  "action_type": "Think",
  "content": "我需要先验证身份。"
}
```

方式二的 schema 更像：

```json
{
  "turn_index": 2,
  "role": "assistant",
  "raw_output": "<think>我需要先验证身份。</think><action type=\"Call_API\" tool=\"verify_identity\">{\"id_number\": \"ID_888\"}</action>",
  "parsed": {
    "thinking": "我需要先验证身份。",
    "action_type": "Call_API",
    "tool_name": "verify_identity",
    "tool_args": {"id_number": "ID_888"}
  }
}
```

### 3.4 reward 设计的复杂度不同

方式一更容易引出额外问题：

- Think turn 是否应该单独奖励？
- Think turn 是否属于冗余动作？
- Think turn 的次数是否应受控？

方式二相对简单：

- 不给 Think 单独 reward
- 把推理质量自然投影到 `R_complete`、`R_disclosure`、`P_failed_calls` 上
- 只统计真实交互动作带来的 turn 和 action 成本

## 4. 方式一的优点与缺点

优点：

- 概念上最直观，适合强调“是否需要额外思考”本身就是决策变量的任务
- 更容易显式研究“多想一步是否值得”
- 更接近把 Think 当作显式 planning action 的 agent 设定

缺点：

- 轨迹更长，训练和 rollout 成本更高
- 容易和 turn 惩罚、效率指标冲突
- reward 设计更复杂，容易出现“想很多但没有帮助”的行为
- 在流程固定场景下，增加了不必要的策略自由度

## 5. 方式二的优点与缺点

优点：

- 实现简单，和现有 assistant -> tool -> assistant 的多轮结构天然兼容
- 不额外增加 turn 数
- reward 设计更稳定，不需要为 Think 单独建模
- 更适合 outcome-based RL：推理好坏通过最终动作质量自然体现
- 与 `<think></think>` 风格的推理模型训练格式更一致

缺点：

- 无法单独研究“是否应该额外停下来想一轮”这个决策
- 如果 `<think>` 过长，可能带来 token 开销，需要靠长度约束或效率指标抑制
- 对解析器和格式一致性有要求，需要 verifier 检查 `<think>` / `<action>` 格式

## 6. 为什么主方案选择方式二

主方案选择方式二，原因是：

- 政务“边聊边办”场景流程较固定，核心难点是**每步是否想对**，不是**是否多插入一轮思考**
- 任务中已有明显的外部动作边界：`Ask_User`、`Call_API`、`Finish`、`Escalate/Handoff`
- 希望避免 Think 与 `P_turns`、效率指标发生冲突
- 希望 reward 保持简洁，避免为 thinking 单独设计和校准子项
- 更适合 V1 的工程落地：少一层动作建模，少一类 verifier 复杂度

一句话总结：

- 如果你的研究重点是“Agent 要不要在此刻停下来多想一步”，选方式一。
- 如果你的研究重点是“Agent 在每次动作前能不能想对”，选方式二。

对当前政务单事项 V1，方式二更合适。
