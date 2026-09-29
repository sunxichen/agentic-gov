# Experiment Note 020: GRPO KL penalty 的作用与解读指南

> Date: 2026-06-22
> Scope: Phase 6 GRPO 训练中 KL penalty 的添加原因、机制说明、以及如何根据 wandb 中的 KL 曲线分析训练效果。
> Audience: 对 RL training 不太熟悉的团队成员。

## 1. 背景: 为什么 GRPO 需要 KL?

### 1.1 用直觉理解 GRPO 训练

GRPO 训练的核心循环:

```
每一步 (step):
  1. 用当前策略 (model) 生成 K 条回复 (rollout)
  2. 用 reward 函数给每条回复打分
  3. 在同一组 K 条回复内计算相对优势 (advantage):
     - 比组内平均分高的 → 正优势 → 鼓励
     - 比组内平均分低的 → 负优势 → 抑制
  4. 根据优势更新模型权重, 让好回复的概率变高, 差回复的概率变低
```

问题在于: 模型只关心"在这个组内比其他回复好", 不关心"回复本身是否合理"。这会导致两个典型失败模式:

**模式 A: Reward hacking (钻空子)**

假设 reward 函数里有一条 "agent 告知了处理时间就加分" (通过 NLI 检测)。模型可能学到: 每次回复都复读一句 "预计 3-5 个工作日到账", 无论用户问什么。这句话能骗过 NLI 检测拿到分, 但对话完全不 helpful。从 reward 数值上看, 分数可能还不错, 但模型已经废了。

**模式 B: Mode collapse (模式坍缩)**

模型发现某一种固定格式的回复能稳定拿到中等分数, 于是对所有输入都输出几乎一样的回复。组内方差 (reward_std_dev) 趋近于 0, GRPO 没有梯度信号了 (所有回复分数一样, 没有相对优劣), 训练停滞。

### 1.2 KL penalty 是什么

KL 散度 (Kullback-Leibler divergence) 衡量"当前策略"和"参考策略"之间的差异。在我们的 setup 中:

- **当前策略** = 正在训练的模型 (SFT base + GRPO LoRA adapter)
- **参考策略** = 训练起点 = SFT merged model (LoRA adapter 关闭时的 base model)

KL penalty 的作用: **惩罚当前策略偏离参考策略太远**。相当于给模型一条拴绳 — 可以探索, 但不能跑太远。

```
没有 KL:  模型可以随意偏离 SFT → 容易钻空子或坍缩
有 KL:    模型偏离 SFT 有成本 → 钻空子的"收益"要减去偏离的"代价"
```

### 1.3 为什么我们的场景特别需要 KL

| 因素 | 说明 |
|------|------|
| Reward 函数有已知 hacking 风险 | NLI disclosure reward 可被"复读话术"骗过; format reward 可被"固定格式"骗过 |
| 缺少其他 collapse 检测手段 | ART/TRL 0.20 不暴露 `kl/approx_kl` (标准 PPO 的 KL 指标); 此前只能靠 `loss/entropy` + `reward_std_dev` 间接判断 |
| 200 步训练 | 足够长, collapse 可能在中后期发生; 没有实时监控的话, 可能在 run 结束后才发现模型已废 |
| 首次 full run | 对训练动态的理解最少, 多一层安全网价值最高 |

## 2. 机制: ART 的 KL 与标准 GRPO 的区别

### 2.1 标准 GRPO (TRL 的 `beta` 参数)

```python
loss = policy_loss + beta * KL(current_policy || reference_policy)
```

直接在 loss 上加一项。beta 越大, 对偏离的惩罚越强。简单粗暴: 所有偏离都被同等惩罚。

### 2.2 ART 的 KL (我们使用的 `kl_penalty_coef`)

ART 不改 loss, 而是**调整 advantage**:

```python
# 伪代码 (art/loss.py 实际逻辑):
kl_per_token = (current_logprobs - ref_logprobs) * mask    # 每个token的散度
avg_kl = mean(kl_per_token)                                 # 全局平均散度
kl_penalty = coef * (avg_kl - kl_per_token) * mask          # 相对惩罚
advantages = advantages + kl_penalty                        # 修改优势函数
```

**区别**: ART 惩罚的不是"所有偏离", 而是"偏离程度超过平均的 token"。如果一个 token 的散度低于平均, 它反而会被奖励 (advantage 增加)。这保留了模型在"平均偏离预算"内的探索自由, 只压制过度偏离。

**为什么不用标准 `beta`**: ART 的 Unsloth 训练路径用自己的 loss 函数, 不走 TRL 的 `beta` 机制。ART 的 advantage adjustment 是为 async/off-policy 场景设计的, 更适合我们的异步 rollout 管线。

### 2.3 参考策略的实现 (LoRA adapter 禁用)

我们用 LoRA 微调, base model 是 SFT merged checkpoint。GRPO 训练一个新的 LoRA adapter。计算参考 logprobs 时:

```
当前策略:  base_model + lora_adapter → new_logprobs    [有梯度, 用于训练]
参考策略:  base_model (adapter 临时关闭) → ref_logprobs [无梯度, 只读]
KL:        mean(new_logprobs - ref_logprobs)
```

`model.disable_adapter()` 是 PEFT 库的标准上下文管理器, 临时将 LoRA 的 A/B 矩阵置零, forward 后自动恢复。不影响训练, 不需要加载第二个模型, **零额外显存**。

### 2.4 性能影响

每个 training micro-batch 多一次 no_grad forward (参考 logprobs):
- k8g8: 56 micro-batch × 1.42s → 额外约 15-20% train 时间
- train 只占单步的 79s / 243.5s = 32%
- 对总墙钟影响约 5%, 可忽略

## 3. 如何在 wandb 中读取 KL

### 3.1 指标名称

```
loss/kl_policy_ref
```

在 wandb dashboard 的 Charts 中搜索 `kl_policy_ref` 即可找到。这个指标在每个 training step 结束后自动写入。

### 3.2 正常的 KL 曲线长什么样

```
KL
0.30 ┤                              ╱──────  ← 稳定在一个值, 训练正常
0.20 ┤                         ╱───╱
0.10 ┤                    ╱───╱
0.05 ┤              ╱────╱
0.00 ┤─────────────╱
     └──────────────────────────────────→ step
```

- **起始**: KL ≈ 0 (adapter 刚开始训练, 还没偏离 SFT)
- **上升期**: KL 逐渐增大 (模型在学习, 偏离 SFT 是正常的)
- **稳定期**: KL 在某个值附近波动 (偏离速度被 KL penalty 控制, 训练达到平衡)

### 3.3 异常的 KL 曲线与诊断

| 曲线形态 | 含义 | 应对 |
|---------|------|------|
| **KL 快速增长到 >1** | 模型在剧烈偏离 SFT, 可能 reward hacking | 检查 wandb completions table 看模型在生成什么; 考虑增大 `KL_PENALTY_COEF` 到 0.08-0.1 |
| **KL 始终接近 0** | 模型没有学到东西, 或者 KL penalty 太大压住了探索 | 检查 reward 是否有方差 (reward_std_dev > 0); 尝试降低 `KL_PENALTY_COEF` 到 0.01-0.02 |
| **KL 突然跳跃** | 训练不稳定, 可能 gradient explosion | 检查 `loss/grad_norm` 是否同时跳跃; 检查 LR 是否太大 |
| **KL 持续下降到接近 0 (非起始)** | Mode collapse 后期: 模型已坍缩到固定输出, 不再探索 | 检查 `reward_std_dev` 是否也接近 0; 检查 completions table 是否所有回复都一样; 这个 run 大概率已废, 需要调整 reward 或重跑 |
| **KL 在 0.01-0.3 范围波动** | 健康范围, 模型在探索但被适当约束 | 不需要干预 |

### 3.4 KL 与其他指标的联合解读

不要只看 KL, 要和其他指标一起看:

| KL | reward_std_dev | strict_success | 诊断 |
|----|---------------|---------------|------|
| 上升中 | >0 | 上升中 | 正常训练 |
| 上升中 | >0 | 不升或下降 | 可能 reward hacking (reward 在涨但效果在退步) → 看 completions |
| 稳定 | >0 | 稳定 | 正常, 等更多步数 |
| 稳定 | →0 | 稳定 | 接近 collapse 边缘, 观察 |
| 任何 | →0 | →0 | **已 collapse**, 早停 |
| 快速上升 | →0 | 高 | **已 hack**, 模型找到空子, 早停 |

### 3.5 在 wandb 中的实际操作

1. 打开 wandb run 页面
2. 左侧面板 → Charts
3. 搜索 `kl_policy_ref` → 看到 KL 曲线
4. 同时搜索 `reward_std_dev` → 叠加对比
5. 同时搜索 `strict_success` → 叠加对比
6. 如果 KL 异常 → 左侧面板 → Tables → `completions` 表 → 查看实际生成文本

## 4. 配置参数

| 参数 | 默认值 | 环境变量 | 说明 |
|------|--------|---------|------|
| `kl_penalty_coef` | 0.04 | `KL_PENALTY_COEF` | KL 系数。0 = 关闭 KL。0.04 = DeepSeek GRPO 论文值 |
| `kl_penalty_source` | `current_learner` | (未暴露) | `current_learner`: 用当前策略 logprobs 算 KL; `sample`: 用采样时 logprobs 算 (更适合 async) |

调整建议:
- **首轮 run**: 保持默认 0.04, 不调整
- **如果 KL 过大 (>0.5) 且效果不好**: 增大到 0.08-0.1
- **如果 KL 过小 (<0.01) 且效果不好**: 减小到 0.01-0.02
- **如果效果很好且 KL 稳定**: 不需要调整

## 5. 代码位置

| 文件 | 修改 |
|------|------|
| `phase6/art/train_grpo.py` | `GRPOTrainConfig.kl_penalty_coef = 0.04`; 传给 `backend.train()` |
| `phase6/art/minloop_launcher.py` | `KL_PENALTY_COEF` 环境变量, 默认 0.04 |
| `phase6/art/model_config.py` | `extra_trainer_args` 默认 `{"report_to": "wandb", "log_completions": True}` |

ART 侧的 KL 实现:
- `art/unsloth/train.py:458-475`: 参考 logprobs 计算 (disable adapter)
- `art/loss.py:167-181`: KL advantage adjustment
- `art/loss.py:220`: 返回 `kl_policy_ref` metric
- `art/unsloth/train.py:493-495`: 写入 `trainer._metrics["train"]["loss/kl_policy_ref"]`
