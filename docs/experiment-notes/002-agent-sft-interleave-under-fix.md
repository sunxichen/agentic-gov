# Experiment Note 002: Agent SFT interleave_under 导致主集严重欠拟 — 修复为 interleave_over

> 日期：2026-06-04
> 阶段：Phase 3 Agent SFT 首次训练
> 状态：已修复，训练已重启

---

## 发现

首次启动 Agent SFT 训练后，log 显示：

```
Num examples = 1,439
Total optimization steps = 270
```

而原始训练样本总量为 3253 + 238 + 28 + 122 = 3641 条。
预期 steps ≈ 3641 × 3 / 16 ≈ 683，实际只有 270，缩水 60%。

## 根因

`agent_sft.qwen3_8b_lora.yaml` 配置了：

```yaml
mix_strategy: interleave_under
interleave_probs: 0.85,0.08,0.02,0.05
```

`interleave_under` = HuggingFace 的 `stopping_strategy="first_exhausted"`：
**任何一个子集被抽干，整个 merged stream 立刻停止。**

## 机制详解

interleave 的工作方式是"加权抽签"：每要一条样本，按权重
（0.85 / 0.08 / 0.02 / 0.05）投骰子决定从哪个子集取（不放回）。

每个子集的"寿命"= 子集大小 ÷ 抽到它的概率：

| 子集 | 大小 | prob | 寿命 = 大小/prob | 排名 |
|---|---|---|---|---|
| main | 3253 | 0.85 | 3827 | 最长寿 |
| contrast | 238 | 0.08 | 2975 | 第三 |
| adversarial | 122 | 0.05 | 2440 | 第二 |
| naturalized | 28 | 0.02 | **1400** | **最短寿 ← 瓶颈** |

naturalized 第一个被抽干（~1400 次抽样时），整个 stream 就停了。

## 实际损失

在 1400 次抽样里，各子集实际暴露量：

| 子集 | 单 epoch 实际暴露 | unique 池 | 覆盖率 |
|---|---|---|---|
| main | 1400 × 0.85 ≈ 1190 | 3253 | **37.6%** ❌ |
| contrast | 1400 × 0.08 ≈ 112 | 238 | 47.1% |
| naturalized | 28 | 28 | 100% |
| adversarial | 1400 × 0.05 ≈ 70 | 122 | 57.4% |

3 epoch 跑完，main 累计暴露 ≈ 3570 次 / 3253 unique ≈ 1.1 个真 epoch。
名义“3 epoch”实际只对主集训了 1.1 个 epoch，缩水到设计意图的 ~37%。

## 修复

改为 `interleave_over`（= `stopping_strategy="all_exhausted"`）：

```yaml
mix_strategy: interleave_over
```

行为变化：小口袋抽干后重新装满继续抽，直到所有口袋都至少被抽完一次。
最后停止的必然是最大集（main），单 epoch merged stream 长度 ≈ 3253/0.85 ≈ 3827。

修复后各子集单 epoch 暴露：

| 子集 | 实际被抽次数 | unique 池 | 等效重复次数 |
|---|---|---|---|
| main | 3253 | 3253 | 1.0× ✅ |
| contrast | 306 | 238 | 1.3× |
| naturalized | 77 | 28 | 2.7× |
| adversarial | 191 | 122 | 1.6× |

3 epoch 总 steps ≈ 3827 × 3 / 16 ≈ 717，预计 717 × 19s ≈ 3.8h。

## 关于 naturalized 过拟合风险

naturalized 28 条在 3 epoch 里会被看 ~8.2 次。可接受，因为：
- lora_dropout: 0.05 + LoRA r=128 参数容量有限，不易死记 28 条短样本
- naturalized 本身是 paraphrase 数据，目的就是学“同义换说法”，重复暴露符合训练目的

## 同步修复 simulator yaml

`simulator_sft.qwen3_4b_lora.yaml` 同样从 `interleave_under` 改为 `interleave_over`。
虽然当前 supplement 文件为空（见 note 001），数据修复后不再踩同一个坑。

## 行动

1. ✅ Ctrl-C 当前训练
2. ✅ 两个 yaml 都已改为 `interleave_over`
3. ✅ sync 到服务器重启 agent SFT
4. 重启后预期 log：`Num examples ≈ 3827`，`Total optimization steps ≈ 717`

## 经验教训

`interleave_under` 的隐含假设是“所有子集的 size 与 prob 大致成比例”。
一旦比例失衡（naturalized 28 条 / prob 0.02 = “寿命 1400”远小于
 main 3253 / 0.85 = “寿命 3827”），最小子集就会变成 stopping clock，
反客为主地截断主集的学习。

对于“少量辅助数据 + 大量主干数据”的场景，`interleave_over` 是默认安全选择。

## 相关文件

- 修改的配置：`phase3/llamafactory/agent_sft.qwen3_8b_lora.yaml`
- 同步修改：`phase3/llamafactory/simulator_sft.qwen3_4b_lora.yaml`
- LlamaFactory interleave 实现：底层调 HuggingFace `datasets.interleave_datasets(stopping_strategy=...)`
