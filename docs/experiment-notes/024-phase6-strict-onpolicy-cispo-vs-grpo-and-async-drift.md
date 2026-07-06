# Phase 6 strict on-policy：CISPO vs vanilla GRPO、minibatch drift 与 async k=1 风险判断

> 日期：2026-07-03  
> 类型：学习笔记 / 训练语义澄清  
> 关联：
> - `research-proposal/adr-phase6-rollout-throughput-4b-adoption-and-stop-infra-optimization.md`
> - `docs/experiment-notes/022-phase6-rollout-throughput-bottleneck-diagnosis-and-levers.md`
> - `docs/experiment-notes/023-phase6-4b-adoption-agent-instrumentation-and-lora-serving-regression.md`
> - ART 源码：`~/Projects/ART` @ `e363d4322e808914bec93eef5045fb7fbb53965b`

---

## 0. 一句话结论

当前 Phase 6 strict 路线应表述为：

```text
strict on-policy rollout orchestration
+ GRPO-style group-relative advantages
+ ART token-level CISPO loss
+ KL penalty
```

它**不是 vanilla GRPO**，但也不需要为此纠结。CISPO 是 ART 当前默认，并且对 multi-turn agentic / 长序列 / async staleness 场景更鲁棒。真正需要补的是 **drift 监控**：`prob_ratio_mean/p95/p99/max`、`clip_frac`、`approx_kl(old,new)`，以及更直观的 `logprob_abs_diff_mean/p95/p99`，用于判断 strict baseline 与 async `max_steps_off_policy=1` 是否仍在 CISPO 的舒适区内。

---

## 1. “minibatch 已经不是 on-policy 了吗？”

### 1.1 严格说：是的，但这是 PPO 系算法的标准形态

Phase 6 当前手写 loop 的外层语义是 strict on-policy：

```text
collect current-policy trajectory_groups
→ backend.train(...)
→ reload/update policy LoRA
→ next step
```

也就是说，每个 collect-train cycle 的 rollout 都由当前 policy 采样。这是通常报告中的 “on-policy”。

但在一个 `backend.train()` 内部，ART 会把同一批 rollout 数据拆成多个 packed minibatch / gradient step。第一次 optimizer step 之后，模型参数已经变了；后续 minibatch 仍然使用同一批 rollout 记录的 `old_logprobs`。因此，从 optimizer-step 粒度看，后续 minibatch 是在“略微过时的数据”上训练。

这不是实现缺陷，而是 PPO / GRPO 这类算法的标准使用方式。PPO 的 ratio + clip 机制，本来就是为了允许：

```text
在同一批 on-policy 采样数据上安全地多走几步梯度
```

所以这里的 “on-policy” 描述的是**数据采集循环粒度**，不是每一个 optimizer step 都满足 `π_new == π_sample`。

### 1.2 当前 Phase 6 的实际发生情况

历史 run 显示，一个 ART step 内的 gradient steps 并不少：

```text
phase6_grpo_varmix_rewardv2_diag_20260625_114108:
  train steps with gradients: 44
  data/step_num_gradient_steps:
    min=24, median=48, max=64, mean≈48.6

phase6_grpo_shuffle_diag_20260623_203435:
  train steps with gradients: 20
  data/step_num_gradient_steps:
    min=8, median=40, max=56, mean≈35.9
```

因此，当前 strict baseline 已经在每个 ART step 内容忍了中位数约 `40-48` 次 optimizer update 的 intra-step drift。

---

## 2. 这对 async k=1 的含义

这个观察会缩小 strict 与 async `max_steps_off_policy=1` 的语义差距。

直觉上，不应把 async k=1 理解为：

```text
从纯 on-policy 突然跳到 off-policy
```

更准确地说，当前 strict 已经是：

```text
step boundary freshness = 0
+ step 内约 40-48 次 optimizer update drift
+ CISPO ratio correction
```

async `max_steps_off_policy=1` 会变成：

```text
step boundary freshness 最多滞后 1 个 ART step
+ step 内 optimizer update drift
+ 同一套 CISPO ratio correction
```

数量级上更像是：

```text
drift 从已有的 intra-step drift 扩大到约 “多一个 step boundary”
```

而不是从“无 drift”变成“完全 off-policy”。这支持 async k=1 的效果风险可控判断，前提是把 drift 实际量化出来。

---

## 3. “CISPO 而不是 vanilla GRPO”需要纠结吗？

### 3.1 不需要；对当前场景甚至更合适

ART 当前 LocalBackend 默认：

```text
loss_fn = "cispo"
importance_sampling_level = "token"
```

Phase 6 当前代码没有显式传 `loss_fn` / `importance_sampling_level`，因此实际使用 ART 默认路径。

CISPO loss 的关键实现位于 ART：

```python
policy_loss = -(
    torch.clip(prob_ratio.detach(), 1 - epsilon, 1 + epsilon_high)
    * advantages
    * new_logprobs
)
```

核心差异：

1. `prob_ratio` 被 `.detach()`，只作为被 clip 的权重系数。
2. 梯度走 REINFORCE 路径：

   ```text
   advantages * ∇log π_new
   ```

3. ratio 再离谱，也只是权重被截断；梯度不会因为 PPO-style clipping 直接归零。

相比之下，vanilla PPO / GRPO surrogate 的 clip 可能让 token 出 trust region 后梯度变成 0。对于 multi-turn agentic / 长序列任务，低概率但关键的 token 往往正是需要学习的行为修正点；如果被 clip 掉，可能损失重要学习信号。CISPO 更适合这种场景。

### 3.2 对外表述要准确

报告或论文式表述中，不应写成 “vanilla GRPO”。建议写：

```text
GRPO-style group-relative advantages with token-level CISPO loss
```

或：

```text
strict on-policy rollout orchestration + ART CISPO objective
```

这不会改变 Phase 6 的决策，只是避免和标准 GRPO/PPO surrogate 混淆。

---

## 4. 当前已确认的训练语义

| 维度 | 当前 Phase 6 strict 实际情况 | 影响 |
|---|---|---|
| rollout freshness | strict on-policy collect-train cycle | 外层 on-policy 成立 |
| advantage | group-relative reward mean/std normalization | GRPO-style 成立 |
| loss | ART `loss_fn="cispo"` | 不是 vanilla GRPO surrogate |
| importance sampling | token-level | 默认路径；不是 GSPO sequence-level |
| ratio | `exp(logπ_new - logπ_old)` | 用 rollout logprobs 修正 drift |
| ratio gradient | `prob_ratio.detach()` | ratio 只作权重，不通过 ratio 反传 |
| clip range | CISPO 默认 `[0, 5]` (`epsilon=1.0`, `epsilon_high=4.0`) | 宽 clip，不是 PPO 常见 `[0.8,1.2]` |
| KL penalty | 默认 `KL_PENALTY_COEF=0.04` | strict 中实际开启 |
| KL source | strict loop 默认 `current_learner` | async PipelineTrainer 在 KL>0 时会传 `sample` |
| intra-step optimizer drift | 实际发生，中位数约 `40-48` gradient steps/ART step | strict 也不是 optimizer-step 级“纯 on-policy” |

---

## 5. 当前缺口：缺少 drift 监控

现有 ART / Phase 6 history 中能看到：

```text
loss/train
loss/grad_norm
loss/entropy
loss/learning_rate
loss/kl_policy_ref
data/step_num_gradient_steps
```

但缺少最关键的 drift 指标：

```text
prob_ratio_mean
prob_ratio_p95 / p99
prob_ratio_max
clip_frac_low
clip_frac_high
approx_kl_old_new
logprob_abs_diff_mean / p95 / p99
```

ART `Loss` 对象里已有 `probs_corr`：

```text
old/new probability correlation
```

如果后续能低成本上报，可先作为 drift proxy。但更直接的还是 ratio / clip / approx KL。

---

## 6. 建议补充的监控指标

建议在 ART loss 或 Phase 6 patched loss telemetry 中记录以下指标，至少区分 train step 聚合值：

```text
loss/prob_ratio_mean
loss/prob_ratio_p95
loss/prob_ratio_p99
loss/prob_ratio_max
loss/clip_frac_low       # ratio < 1 - epsilon
loss/clip_frac_high      # ratio > 1 + epsilon_high
loss/approx_kl_old_new        # mean(old_logprob - new_logprob) 或等价 proxy
loss/logprob_abs_diff_mean    # mean(abs(new_logprob - old_logprob)); Dressage-style 可解释 staleness 指标
loss/logprob_abs_diff_p95
loss/logprob_abs_diff_p99
loss/probs_corr               # ART 已计算，可上报
```

这些指标的用途：

1. **strict baseline**：量化当前 intra-step drift 的自然范围。
2. **async k=1**：检查 off-policy staleness 是否只是温和扩大，还是已经明显越界。
3. **安全阈值**：如果 async 的 ratio 分布 / clip_frac / logprob_abs_diff tail 明显高于 strict baseline，再考虑降低 LR、减小 `max_steps_off_policy`、增加 KL、或限制 batch staleness。

---

## 7. 决策含义

### 7.1 不需要切回 vanilla GRPO

当前没有证据表明 vanilla GRPO/PPO surrogate 会比 CISPO 更适合 Phase 6。相反，CISPO 对长序列 agentic credit assignment 更可能是净收益。

### 7.2 不需要把 strict 的 minibatch drift 当作问题

minibatch 级“非严格 on-policy”是 PPO 系训练的正常属性。当前 strict 路线的问题不是这个，而是 rollout wall-time 太高。

### 7.3 async k=1 仍然是合理主线

因为 strict 已经依赖 CISPO 处理 intra-step drift，async k=1 不是语义断崖；它是把 staleness 扩展到最多一个 step boundary。是否可接受，应由 ratio / clip / approx KL 监控判断。

---

## 8. 推荐后续动作

1. **文档表述统一**：

   ```text
   GRPO-style group-relative advantages + token-level CISPO loss
   ```

   不再把当前 strict 路径称为 vanilla GRPO。

2. **给 strict baseline 补 drift telemetry**：

   ```text
   prob_ratio_mean/max/p95/p99
   clip_frac_low/high
   approx_kl(old,new)
   logprob_abs_diff_mean/p95/p99
   probs_corr
   ```

3. **用 strict telemetry 做 async k=1 guardrail**：

   先建立 strict 的 ratio 分布，再比较 async k=1 是否仍在可接受范围。

4. **PipelineTrainer async 主线保持 CISPO**：

   ```text
   loss_fn="cispo"
   max_steps_off_policy=1
   kl_penalty_coef > 0
   kl_penalty_source="sample"
   ```

---

## 9. 最终记忆点

```text
“On-policy” 在这里指 collect-train cycle，不指每个 optimizer step。

当前 strict 已经有 intra-step drift；CISPO 正是在处理这类 drift。

CISPO 不是要纠结的问题；缺 drift 监控才是问题。

strict → async k=1 的关键验证不是哲学上是否 on-policy，
而是 ratio / clip / approx KL 是否仍落在 strict baseline 的舒适区。
```
