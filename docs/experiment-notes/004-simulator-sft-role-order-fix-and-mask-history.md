# Experiment Note 004: Simulator SFT 数据 role order 修复 + mask_history 启用

> 日期：2026-06-05
> 阶段：Phase 4 Simulator SFT 首次训练
> 状态：已修复，训练已重启

---

## 发现

首次启动 Simulator SFT 后，日志大量打印：

```
[WARNING] llamafactory.data.processor.supervised:149 >> Dropped invalid example: []
```

统计：**4028 条被 LlamaFactory 静默丢弃**。

```
train raw: 11030 → valid: 7200 → dropped: 3830
val raw:     563 → valid:  365 → dropped:  198
```

训练能跑（`Num examples = 7,200`），但实际只用了约 65% 的数据。

## 根因分析

### 问题一：role order 不合法

LlamaFactory ShareGPT 格式强制要求消息严格交替：

```
偶数位 (0, 2, 4...): user_tag (= agent)
奇数位 (1, 3, 5...): assistant_tag (= simulator)
```

我们的 `stream2_row_to_messages()` 在映射 visible_history 时只保留
`role == "assistant"` → agent 和 `role == "user"` → simulator，
**跳过 tool/system 等 turn**。这导致：

```
原始 trajectory: user, assistant, tool, assistant, user(target)
visible_history: [user, assistant, assistant]
converter 映射: [simulator, agent, agent]  ← 连续 agent，违反交替
```

### 问题二：mask_history: false 导致采样偏差

Stream② 的抽取逻辑是**每个 user turn 一条样本**：

```
trajectory: A1, U1, A2, U2, A3, U3

样本1: history=[], target=U1
样本2: history=[A1,U1], target=U2
样本3: history=[A1,U1,A2,U2], target=U3
```

当 `mask_history: false` 时，所有 simulator turn 都算 loss：
- U1 被学 3 次（出现在样本 1/2/3）
- U2 被学 2 次（出现在样本 2/3）
- U3 被学 1 次

早期 turn 过度学习，后期 turn 欠学习。

## 设计决策

### 决策 1：跳过 tool turn 是正确的

Simulator 扮演真实群众。真实群众只看到 agent 最终的自然语言回复，
看不到 agent 内部的工具调用和 JSON 返回。训练时不给 tool result，
推理时也不给——保证训推一致性。

如果训练时给 simulator 看 raw tool result：
- 模型会学到从 JSON 字段提取信息的快捷路径
- 推理时看不到 JSON，行为退化
- 破坏 RPCR 训练信号的保真度

### 决策 2：merge 连续 agent（修正，非过滤）

连续 assistant turn 的根因是 tool turn 被跳过后留下的空隙。
从 simulator 视角，agent 分几步完成操作不重要，只要看到最终结果。

```
修正前: [simulator, agent("正在查询..."), agent("余额是29454元")]
修正后: [simulator, agent("正在查询...\n余额是29454元")]
```

语义无损，且满足 LlamaFactory 交替要求。

**merge 只在 append target 之前执行**——即只合并 history 部分的连续 role。

### 决策 3：过滤 history 末尾为 user 的样本

如果 visible_history 末尾是 user，append target（也是 simulator）后出现：

```
[..., simulator(history中群众的话), simulator(target)]
```

这种情况不能 merge，否则会把 history 内容污染进 loss target。

本质是上游合成 trajectory 的 edge case（群众连续说两句中间无 agent 回应），
违反 Stream② 抽取不变式（history 应止于 target user turn 之前）。
直接过滤。

### 决策 4：mask_history: true

只对最后一条 simulator turn（= target_user_utterance）计算 loss。

理由：
- 与 Stream② 抽取逻辑匹配：每条样本只有一个 target
- 消除采样偏差：每个 user utterance 被学且只被学一次
- 与推理时一致：推理时每次只生成一句话

## 修复内容

| 文件 | 改动 |
|------|------|
| `phase3/data/convert_stream2_to_llamafactory.py` | 新增 `_merge_consecutive_roles()`；merge 放在 append target 前；append 后不合法的由 `has_valid_llamafactory_role_order` 过滤并计入 `skipped_invalid_role_order` |
| `phase3/llamafactory/simulator_sft.qwen3_4b_lora.yaml` | `mask_history: false` → `mask_history: true`；`interleave_probs: 1.0` → `interleave_probs: "1.0"`（修复 YAML float 解析 bug） |
| `tests/phase3/test_phase3_data_pipeline.py` | 新增 `test_stream2_converter_merges_consecutive_roles` |

## 修复后数据

重新 prepare 后：

```
conversion_report.json:
  rows_in: 11593
  rows_out: 11593
  skipped_invalid_role_order: 0
  skipped_no_target: 0

split_report.json:
  train: 11030
  val: 563
```

从 7200 恢复到 11030 有效训练样本（+53%）。

## 修复后训练验证

```
Num examples = 11,030
Total optimization steps = 2,070  (11030 × 3 / 16)
Dropped invalid example: 0 条
```

label_ids 验证：只有最后一条 simulator turn 有非 -100 的 token，
确认 `mask_history: true` 生效。

## interleave_probs YAML bug 附记

```yaml
# 修复前（PyYAML 解析为 float 1.0）
interleave_probs: 1.0

# 修复后（保持为字符串）
interleave_probs: "1.0"
```

LlamaFactory 的 `data_args.__post_init__` 对 `interleave_probs` 调用
`split_arg()` 再 `map(float, ...)`，期望输入是可迭代字符串。
PyYAML 把无引号的 `1.0` 解析为 float，导致 `TypeError: 'float' object is not iterable`。

## 经验教训

1. **LlamaFactory 的 ShareGPT 交替规则是硬约束**，不满足就静默丢弃，日志只打 `[]` 不打具体原因。数据 pipeline 必须在写入 JSONL 前自行保证合法性。

2. **Simulator 的信息边界 = 真实用户的信息边界**。跳过 tool turn 不是 hack，是正确的建模决策。Agent 能看到 tool result（它自己调的），simulator 不能（它是对面的群众）。

3. **`mask_history` 必须和数据抽取策略配套**。Stream② 按 turn 切样本时，`mask_history: true` 才能保证每个 utterance 只学一次。如果用 full-conversation 格式（整条对话一条样本），则 `mask_history: false` 是对的。

## 相关文件

- Converter: `phase3/data/convert_stream2_to_llamafactory.py`
- 训练配置: `phase3/llamafactory/simulator_sft.qwen3_4b_lora.yaml`
- Stream② spec: `research-proposal/phase2-data-streams.md` §5
- Simulator runtime: `src/agentic_gov/runtime/frozen_simulator_backend.py`
- 运行脚本: `phase3/scripts/run_simulator_sft.sh`

