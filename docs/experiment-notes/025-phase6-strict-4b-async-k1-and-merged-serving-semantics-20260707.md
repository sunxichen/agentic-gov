# Phase 6 实验复盘：strict 4B、async k=1、LoRA serving、merged 模式到底发生了什么

> 日期：2026-07-07
> 用途：给自己快速 recap / 面对面讨论 / 后续决策依据
> 关联 ADR：`research-proposal/adr-phase6-rl-effectiveness-and-async-serving-gates-20260707.md`

---

## 0. 先给结论

这次实验不是一个问题，而是两个问题叠在一起：

```text
问题 A：strict 4B 自己训练效果不好。
问题 B：async k=1 在当前 LoRA serving 速度下跑不起来。
```

所以不要把所有锅都甩给 async，也不要以为继续跑更多 step 就会变好。

当前最合理的判断是：

```text
1. async k=1 暂停，不作为当前主线继续跑满 50 步。
2. async 不废弃；它是“等待前置条件”的状态。
3. 先用 merged serving 救 hand-written strict 的速度。
4. 再在 strict 语义下修 RL 效果：稳定性、数据池、Escalate curriculum。
5. 等 strict 效果健康后，再决定要不要重新开 async。
```

一句话：

> 现在不是“async 算法不行”，而是“慢 LoRA serving 把 async 卡死了；同时 strict 自己的 RL 效果也还没修好”。

---

## 1. 两个 run 分别是什么

### 1.1 strict 4B baseline

```text
目录：/Users/sunxichen/Projects/agentic-gov/phase6/runs/phase6_strict_4b_varmix_rewardv2_20260706_145731
训练步数：41 steps
验证：step 10 / 20 / 30 / 40
模式：严格串行
流程：rollout 当前 policy → train → 更新 policy → 下一步 rollout
```

这个 run 用来回答：

```text
4B agent 做 strict on-policy RL，效果到底怎么样？
```

### 1.2 async PipelineTrainer k=1

```text
目录：/Users/sunxichen/Projects/agentic-gov-async-pipeline/phase6/runs/phase6_async_pipeline_k1_varmix_rewardv2_50step_through_step14_20260707_125811
训练步数：14 steps
验证：关闭了 eval
模式：PipelineTrainer(max_steps_off_policy=1)
```

这个 run 用来回答：

```text
让 rollout 和 train 重叠，最多允许旧 1 个 step 的数据，能不能比 strict 更快且效果不坏？
```

---

## 2. strict 4B 的问题：不是越训越好，而是后期变坏

### 2.1 验证集曲线

| step | val strict_success | val hard_violation | val format_failure |
|---:|---:|---:|---:|
| 10 | 0.844 | 0.000 | 0.000 |
| 20 | 0.839 | 0.000 | 0.000 |
| 30 | 0.809 | 0.045 | 0.045 |
| 40 | 0.804 | 0.030 | 0.030 |

这说明：

```text
step 10 已经很好；
后面没有继续提升；
反而 strict_success 下降，format_failure 出现。
```

### 2.2 hard_violation 实际上主要是格式坏了

这里的 hard_violation 不是模型真的违反政策去乱办业务，而是输出格式 parse 失败。

典型失败包括：

```text
少了 </action> 结束标签；
输出了多个 <analysis> / <action> 块；
自己幻觉出 <user> 轮次；
输出乱码字符 �；
```

而且：

```text
truncated = 0
```

所以不是因为 max_tokens 不够导致被截断。

### 2.3 为什么 strict 效果不好？

主要有两个原因。

#### 原因 1：当前任务池太容易 / 太饱和，RL 没多少东西可学

SFT 起点已经很高。step 10 的 val strict_success 已经 0.844。

这意味着很多任务对当前模型来说已经是：

```text
8 个 rollout 全对 → 没有组内差异 → GRPO 没梯度
```

另一些弱桶，比如 Escalate，可能是：

```text
8 个 rollout 全错 → 也没有组内差异 → GRPO 也学不动
```

GRPO 真正喜欢的是：

```text
同一个任务里，有的 rollout 对，有的 rollout 错。
```

也就是：

```text
0 < pass@8 < 8
```

当前池子里这种“刚好可学”的任务不够。

#### 原因 2：优化不稳定，后期把 SFT 学好的格式能力弄坏了

训练日志里有明显尖峰：

```text
step 33: grad_norm ≈ 3.32
step 37: grad_norm ≈ 34.98
step 37: entropy ≈ 1.84
```

这之后，format failure 开始变多。

直观理解：

```text
模型本来已经会按格式输出。
但 RL 在一个信号很薄的任务池上继续推，偶尔出现很大的坏梯度。
坏梯度把格式 token 的分布扰乱。
于是模型开始漏 </action>、乱出多块、甚至幻觉用户轮次。
```

所以 strict 的问题不是“训练不够久”，而是：

```text
当前数据池 + 当前优化设置，不适合继续无保护地训下去。
```

---

## 3. async k=1 的问题：不是代码没跑通，而是被慢 serving 卡死

### 3.1 async 到 step 14 的总账

日志显示：

```text
trained groups = 112
stale discarded groups = 49
zero-variance discarded groups = 38
```

也就是说：

```text
实际训练 112 个 group；
丢掉 87 个 group；
丢弃占比接近 44%。
```

这很糟糕。

async 的目标本来是：

```text
rollout 和 train 重叠 → 更快拿到训练数据 → step 更快。
```

但实际变成了：

```text
rollout 很慢 → 数据过期 / 没方差 → 大量丢弃 → trainer 等数据 → 比 strict 还慢。
```

### 3.2 async 速度不但没赢，反而输了

大致对比：

```text
strict train step median wall ≈ 696s
async step median wall ≈ 1356s
```

async 比 strict 慢约 2 倍。

原因不是 trainer 训练慢，而是 trainer 经常在等 rollout：

```text
trainer idle 经常 1000s+
```

### 3.3 `steps_off_policy=2` 不是超过 k=1

这是一个容易误解的点。

ART 的日志口径是：

```text
训练完成后的新 step - rollout 采样时的 step
```

所以：

```text
日志 steps_off_policy = 1 约等于真实 staleness 0
日志 steps_off_policy = 2 约等于真实 staleness 1
```

因此 async run 没有违反 `max_steps_off_policy=1`。

真正的问题是：

```text
它几乎每一步都顶在真实 staleness=1 的最大合法值。
```

健康的 async 应该是：

```text
有些数据是新鲜的；
有些数据旧 1 个 step；
平均 staleness 不应该一直顶格。
```

现在顶格，是因为 rollout 太慢，trainer 永远等不到足够新鲜的数据。

### 3.4 drift 怎么看？

async 的 drift 大约是 strict 的 1.8–2 倍。

这件事本身不一定说明 k=1 错了。因为之前 ADR 就预测过：

```text
k=1 大概会把 drift 扩大到 strict 的约 2 倍。
```

真正不好的地方是：

```text
drift 持续上升，没有稳定下来；
format_failure 在 step 8–9 就出现；
grad_norm / entropy 的不稳定前兆比 strict 提前很多。
```

所以更准确的归因是：

```text
k=1 本身带来了约 2x drift 成本，这是预期内的；
但慢 serving 让每个 batch 都顶着最大 staleness，于是这个成本变成常态；
再叠加 strict 自己的优化不稳定，退化就提前出现。
```

---

## 4. 为什么确认是 LoRA serving 慢？

这次 async run 自己提供了一组非常干净的对照。

### 4.1 第一次训练前

agent vLLM 日志显示：

```text
gen tok/s = 1267–2211
Running = 58–63
Waiting = 0
prefix cache = 94–95%
```

### 4.2 第一次训练后，LoRA 有了非零 delta

之后持续 5 小时：

```text
gen tok/s = 76–100
Running = 62–63
Waiting 经常 > 0
prefix cache = 95%左右，稳定
```

这说明：

```text
不是 prefix cache 坏了；
不是请求没打满；
不是并发不够；
而是 vLLM 满载也只能吐 80–100 tok/s。
```

关键变化点就是：

```text
第一次训练 step 后，LoRA 从 zero-delta 变成 non-zero delta。
```

所以可以比较确定：

```text
non-zero LoRA serving 是当前 rollout 慢的核心原因。
```

async 更惨，是因为它还叠加了：

```text
16 workers × K8 = 128 个并发需求；
但 vLLM agent 最大并发 64；
所以 Waiting 开始出现。
```

并且 async 需要旧 / 新 adapter 共存，这让 LoRA serving 更复杂。

---

## 5. merged serving 到底能解决什么？

ART 有一个模式：

```text
rollout_weights_mode="merged"
```

它的意思是：

```text
训练时仍然用 LoRA；
但 rollout 时，把 LoRA merge 到 base weights；
然后把整份 merged 权重推给 vLLM；
vLLM 不再启用 LoRA serving。
```

这可以绕开慢的 LoRA kernel。

所以 merged 很可能能救：

```text
hand-written strict 的 serving 速度。
```

因为 strict 是串行的：

```text
rollout 全部结束；
再 train；
再 sync 新权重；
下一轮 rollout。
```

没有旧 policy 和新 policy 同时在线的需求。

---

## 6. 用户疑问 1：merged + PipelineTrainer，旧 rollout 超过 k 后丢掉不就行了吗？

这句话听起来合理，但它漏掉了一个前提：

```text
“丢弃 stale rollout”发生在一条 trajectory 完整采完之后。
```

也就是说，trainer 只能丢弃一个已经完成的 group。它需要先拿到：

```text
完整 messages
完整 actions
完整 rewards
完整 old_logprobs
完整 metadata，包括它是从哪个 policy version 采的
```

如果一个 episode 在第 5 轮就因为 model name 不存在而报错，它就不是“太 stale 的完整样本”，而是“半截 trajectory”。这种东西到不了 trainer 的 stale 判断逻辑。

### 6.1 LoRA mode 下为什么“先采完、后算账”成立？

LoRA mode 的核心不是“LoRA”这个名字，而是：

```text
旧 policy 还活着。
```

在当前 ART async 实现里，vLLM 里可以同时挂多个 LoRA adapter，例如：

```text
agent-grpo@12
agent-grpo@13
```

一个 rollout worker 开始 episode 时，会被 PipelineTrainer 的 lease 钉到某个版本。比如它从 `agent-grpo@12` 开始。

然后发生下面的时间线：

```text
t0: worker A 开始 episode，用 agent-grpo@12。
    第 1 轮 assistant 由 π12 生成。

t1: trainer 收够别的 group，完成一次 train，产出 agent-grpo@13。
    vLLM 现在同时有 @12 和 @13。

t2: worker A 继续第 2、3、4...轮。
    因为它的 lease 还在，所以它继续请求 agent-grpo@12。
    旧 adapter @12 还活着，因此请求能成功。

t3: worker A 完整跑完 episode，得到完整 reward 和 logprobs。

t4: group 到 trainer 门口。
    trainer 算：这条数据是 @12 采的，现在已经 @13 或 @14 了。
    如果 staleness <= k，就训练；如果 > k，就丢弃。
```

这就是“先采完、后算账”。

它能成立，是因为旧 policy `@12` 在 episode 结束前没有消失。

### 6.2 merged mode 下为什么“先采完、后算账”不成立？

merged mode 的核心是：

```text
vLLM 里只有一份全量权重。
```

它不是同时保存：

```text
full_weight@12
full_weight@13
```

而是训练后直接把新 merged 权重推给 vLLM，覆盖当前服务权重。

ART runtime 里改 served model name 的实现是：

```python
models.base_model_paths[0].name = name
```

这意味着服务端只有一个名字。它从 `agent-grpo@12` 改成 `agent-grpo@13` 后，`agent-grpo@12` 这个名字就不再是一个可请求的模型。

于是 merged mode 下，时间线变成：

```text
t0: worker A 开始 episode，用 agent-grpo@12。
    第 1 轮 assistant 由 π12 生成。

t1: trainer 收够别的 group，开始 train。
    train 完成后，ART 把 LoRA merge 进 base weights。
    然后把 merged full weights 推给 vLLM。
    vLLM 当前唯一服务名改成 agent-grpo@13。
    旧的 agent-grpo@12 不存在了。

t2: worker A 还没跑完，它要继续第 2 轮。
    因为 PipelineTrainer 的 lease 仍然认为这个 episode 应该请求 agent-grpo@12。
    于是它向 vLLM 请求 agent-grpo@12。

t3: vLLM 说：我现在只认识 agent-grpo@13。
    结果就是 model not found / 404 / rollout exception。
```

所以这里的问题不是：

```text
这条数据太 stale，要不要丢？
```

而是：

```text
这条数据采到一半，后续 turn 已经无法生成。
```

它没有完整 reward，没有完整 logprobs，没有完整 trajectory。trainer 根本没机会说“超过 k，丢掉”。

这就是为什么：

```text
merged + 原样 PipelineTrainer k=1 + stale discard
```

不是一个安全组合。

---

## 7. 用户疑问 2：当前 async 真的是 multi-LoRA 吗？还是只是单 LoRA？

答案：当前 async 确实是 multi-LoRA。它不是只挂一个 LoRA。

### 7.1 源码证据

ART 的 LoRA mode 会设置：

```text
max_loras = 2
```

每个 step 会加载一个新的 adapter：

```text
load_lora_adapter(model@step)
```

之后 prune 时再卸载旧 adapter。

这套机制正是为了让 async 里“旧 policy / 新 policy”能短时间共存。

### 7.2 run 日志证据

async run 的 agent vLLM 日志里有：

```text
15 次 load_lora_adapter
13 次 unload_lora_adapter
adapter 名包含 @0 ... @14
```

这正好对应：

```text
每个训练 step 加载一个新 adapter；
旧 adapter 在 lease 释放后卸载；
大致保持最新 + 上一版两个 adapter。
```

所以当前 async 之所以没有在 episode 中途 404，正是因为 multi-LoRA 在工作。

问题不是 multi-LoRA 没工作，而是：

```text
multi-LoRA 工作在很慢的 LoRA serving 路径上。
```

也就是说：

```text
LoRA mode：语义正确，但慢。
merged mode：快，但原样语义不支持旧 policy 存活。
```

---

## 8. 用户疑问 3：那 merged 后能不能跑 PipelineTrainer k=0？

这个点最容易混。

`max_steps_off_policy=0` 听起来像 strict，所以直觉上会觉得：

```text
既然 k=0 不允许旧数据训练，那 merged 应该没问题吧？
```

但这仍然漏掉了一个关键点：

```text
k=0 管的是“数据到达 trainer 后能不能训练”；
它不管“数据采到一半时，旧模型还在不在”。
```

### 8.1 stock PipelineTrainer k=0 不是 barrier

PipelineTrainer 不是这样跑的：

```text
启动 8 个 rollout
等这 8 个全部完成
停止所有 rollout
train
sync
再启动下一批 rollout
```

如果它是这样，那它就很像 hand-written strict 了。

实际 PipelineTrainer 更像是：

```text
16 个 worker 常驻运行；
worker 跑完一个 scenario，就立刻拿下一个 scenario 继续跑；
training stage 只要从 output queue 收够 min_batch_size=8，就开始 train；
它不会天然等待所有 16 个 worker 都停下来。
```

所以即使 `max_steps_off_policy=0`，也可能发生：

```text
8 个 group 已经完成，trainer 收够 batch，准备 train；
另外 8 个 worker 还在旧 policy 的 episode 中间，比如第 4/8 轮。
```

### 8.2 LoRA mode + k=0 为什么没事？

假设当前 policy 是 `@12`。

时间线：

```text
t0: 16 个 worker 都从 @12 开始 rollout。

t1: 其中 8 个 group 先跑完，进入 output queue。
    trainer 收够 8 个 group，开始 train。

t2: 另外 8 个 worker 还在跑 @12 的 episode。

t3: train 完成，产生 @13。
    LoRA mode 下，vLLM 同时保留 @12 和 @13。

t4: 那 8 个还在飞的 worker 继续请求 @12。
    因为 @12 adapter 还活着，所以它们能完整跑完。

t5: 它们跑完后到 trainer 门口。
    因为 k=0，现在 trainer 已经在 @13 或更后，所以这些 @12 group 会被判旧，丢掉。
```

这虽然有浪费，但至少不会中途炸掉。

### 8.3 merged mode + stock k=0 为什么可能炸？

同样的时间线换成 merged：

```text
t0: 16 个 worker 都从 @12 开始 rollout。

t1: 其中 8 个 group 先跑完，trainer 收够 batch，开始 train。

t2: 另外 8 个 worker 还在跑 @12 的 episode。

t3: train 完成，ART merge LoRA 到 base weights，并把新 full weights 推给 vLLM。
    vLLM 唯一服务名从 @12 改成 @13。
    @12 消失。

t4: 那 8 个还在飞的 worker 继续下一轮，请求 @12。

t5: vLLM 只认识 @13，不认识 @12。
    rollout 报错。
```

这就是“旧数据采到一半就死了”的具体含义：

```text
不是说一条完整旧数据被 trainer 丢掉；
而是这条 episode 还没采完，后续 turn 就没有可用模型了。
```

所以：

```text
k=0 解决不了 merged 的 in-flight episode 问题。
```

### 8.4 那 PipelineTrainer k=0 什么时候可以做？

只有几种安全做法。

#### 方案 A：LoRA mode + PipelineTrainer k=0

```text
安全，因为旧 adapter 存活；
但还是慢，因为没有绕开 LoRA serving；
适合小规模验证 PipelineTrainer 的 zero-variance refill 价值；
不适合作为提速主线。
```

#### 方案 B：merged mode + drain/barrier patch

也就是把 PipelineTrainer 改成类似 strict 的节奏。

训练前必须做：

```text
停止发新 rollout；
等待所有正在跑的 episode 完成；
确认没有 active rollout / active lease；
再 train；
再 merged sync。
```

这样 merged sync 的时候，没有任何 worker 还在请求旧 `model@12`，所以不会 404。

代价是：

```text
rollout/train overlap 基本没了。
```

但它可能还有一个价值：

```text
zero-variance refill。
```

也就是：

```text
如果某些 group 全对或全错，没有训练价值；
PipelineTrainer 可以继续采，直到凑满 8 个有方差的 group；
hand-written strict loop 则通常是采 8 个，丢完剩几个就训几个。
```

所以 barriered k=0 的意义不是 async 提速，而是：

```text
保持 strict 语义，同时让每步有效 batch 更满。
```

#### 方案 C：merged mode + turn-level mixed policy

这是另一条完全不同的路。

它的想法不是“保留旧 policy”，而是承认：

```text
in-flight episode 可以在后续 turn 使用新 policy。
```

举个例子：

```text
episode 第 1–3 轮由 π12 生成；
训练更新发生，vLLM 切到 π13；
episode 第 4–8 轮继续跑，但由 π13 生成。
```

所以一条 trajectory 不再来自单一 policy，而是：

```text
前半段来自旧 policy，后半段来自新 policy。
```

这就是 turn-level mixed policy。

为什么它不是完全离谱？因为 ART / CISPO 训练时并不只靠“整条 trajectory 来自哪个 policy”这个标签。每个 token 在采样时都会记录 old_logprob。只要每个 token 的 old_logprob 是采样当时真实 policy 下的 logprob，token-level importance sampling / CISPO 在数学上仍然有东西可修正。

这类思路和 AReaL / Laminar 一类系统里的 in-flight weight update 更接近：

```text
actor 不一定等整个 episode 结束才切权重；
权重可以在 episode 进行中更新；
训练时依赖采样时记录的 logprobs / version 信息来修正偏差。
```

但这不是当前 PipelineTrainer 的原语义。当前 PipelineTrainer 的记账更像：

```text
一个 group 有一个 initial_policy_version；
算 group-level steps_off_policy；
超过 k 就按 group 丢弃。
```

turn-level mixed policy 下，这些指标会失真：

```text
一条 episode 里不同 turn 可能来自不同 policy；
一个 group 不再能用单个 initial_version 概括；
steps_off_policy 应该按 turn 或 token 统计；
stale discard 也不能再简单按 group version 判断。
```

所以它可能是未来 fast async 的路线，但必须明确改语义：

```text
lease 改 no-op，或旧 model name 路由到最新权重；
记录每个 turn/token 的采样版本；
重写 drift / staleness 指标；
重新定义 acceptance criteria。
```

这就是为什么它需要单独 ADR。

---

## 9. 当前该怎么排顺序？

现在的顺序应该是：

```text
1. 停当前 async k=1 full run。

2. 做 hand-written strict + merged serving smoke。
   目标：确认 merged 能不能把 LoRA serving 从 80–250 tok/s 拉回 1000+ tok/s。

3. 如果 merged strict 通过：
   用 hand-written strict + merged 做效果修复。

4. 效果修复分三层：
   Tier 0：稳定性止血，防止格式崩坏。
   Tier 1：pass@8 筛池，构造可学任务。
   Tier 2：Escalate curriculum。

5. 如果以后想试 PipelineTrainer k=0：
   只能 LoRA mode 小实验，或 merged + drain/barrier patch。
   不要 stock k=0 + merged 直接跑。

6. 如果 strict / safe k=0 效果健康，再重新考虑 k=1。
```

---

## 10. 最后用一句话记住

```text
LoRA mode：慢，但能保留旧 policy，所以 PipelineTrainer 的 stale 逻辑能工作。
merged mode：快，但只有一份权重，所以旧 policy 会消失，PipelineTrainer 原样语义会坏。

strict 不需要旧 policy 共存，所以最先吃 merged 红利。
async 需要旧 policy 共存，所以不能直接吃 merged 红利。
```

这就是这轮讨论的核心。
