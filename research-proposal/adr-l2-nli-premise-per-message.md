# ADR: L2 NLI Premise 改为 Per-Assistant-Message 策略

> 日期: 2026-05-30
> 状态: 已实施
> 影响范围: `src/agentic_gov/verifier/funnel.py`, Stream③ calibration set, frozen_v2 阈值

## 背景

Stream③ rc-3 发布后审计发现两个 fatal defect，其中 defect #2 是"calibration
set premise (单条 assistant utterance, median 29 chars) 与生产 verifier premise
(full multi-turn dialogue, median 491 chars) schema 不匹配"。

在修复 rc-4 时进一步发现：**生产 verifier 使用 full dialogue 作为 NLI premise
本身就是一个实现偏差**。

## 证据

1. **研究方案 §6.3 `compute_r_disclosure`** 的伪代码明确使用 per-message 策略：
   ```python
   covered = any(
       nli_model.entails(premise=msg, hypothesis=hypothesis)
       for msg in assistant_messages
   )
   ```

2. **`phase2-verifier-pipeline.md` §3.3 L_2 检查流程**明确写的是：
   ```python
   for assistant_msg in extract_assistant_messages(trajectory):
       if nli_checker.entails(premise=assistant_msg, ...):
   ```

3. **实测对比**（Stream① P-01 hit row, premise 1385 chars）：
   - Full dialogue score: **0.0032**（截断导致 false negative）
   - Max per-message score: **0.9971**（最后一条 message 正确识别）

4. **mDeBERTa 设计限制**：512 token 输入上限，生产 premise median 491 chars
   (P75=706, max=2931)，大量样本被截断。

## 决策

将生产 verifier 的 L2 NLI premise 构造从 full dialogue 改为
per-assistant-message + max-score：

```python
# 旧：一次性传入完整对话
premise = "\n".join(_visible_dialogue_lines(trajectory))
scores = checker.check(premise, hypotheses)

# 新：每条 assistant message 独立评分，取 max
for premise in _assistant_visible_messages(trajectory):
    scores = checker.check(premise, hypotheses)
    # 保留每个 hypothesis 的最高分
```

LLM adjudicator 仍使用 full dialogue（LLM 可处理长上下文）。

## 理由

1. **对齐设计文档**：研究方案和 verifier pipeline doc 都描述 per-message 语义
2. **消除截断**：单条 assistant message 通常 50-300 chars，远低于 512 token 限制
3. **语义正确**：hypothesis 主语是 "Agent"，premise 应只含 Agent 的表述，不含 user 话语
4. **消除 false negative**：长对话中 disclosure 通常在最后几轮，full dialogue 截断恰好丢失关键内容

## 排除的方案

- ❌ Last assistant turn only：如果 disclosure 在中间 turn 说的（如先告知材料要求，后续继续办理），会 miss
- ❌ All-assistant-concat：仍可能超 512 token
- ❌ Tail-biased truncation：复杂且不对齐设计文档

## 影响

1. **frozen_v1 阈值失效**：阈值是用 full dialogue premise 校准的（实际上从未真正校准过），需要基于新 premise schema 重新校准为 frozen_v2
2. **Stream① 回扫**：T7 回扫时用新 verifier 重算 hit/miss，部分判定会变化（预期：更多 true positive 被正确识别）
3. **Calibration set premise 格式**：rc-4 Stream③ 的 premise 应为单条 assistant message，与生产对齐
4. **LLM adjudicator 不受影响**：adjudicator 仍接收 full dialogue 作为 context
