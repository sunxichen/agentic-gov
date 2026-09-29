# ADR: Phase 6 RL 效果恢复、merged serving、PipelineTrainer k=0/k=1 gate

> 日期：2026-07-07
> 状态：已决策；执行中
> 影响范围：Phase 6 strict 4B baseline、async PipelineTrainer、ART rollout serving mode、后续 Tier 0/1/2 效果提升实验顺序
> 实验记录：`docs/experiment-notes/025-phase6-strict-4b-async-k1-and-merged-serving-semantics-20260707.md`
> 下游 handoff：
> - `handoff/handoff-phase6-strict-merged-serving-smoke-20260707.md`
> - `handoff/handoff-phase6-rl-effectiveness-recovery-tier0-tier1-tier2-20260707.md`
>
> 实施 spec / tickets（2026-07-09 补，Tier 1/2）：
> - `phase6/spec/spec-phase6-tier1-tier2-rl-effectiveness-20260709.md`
> - `phase6/tickets/tickets-phase6-tier1-tier2-20260709.md`（T1–T13）
>
> 上游 ADR：
> - `research-proposal/adr-phase6-rollout-throughput-4b-adoption-and-stop-infra-optimization.md`
> - `research-proposal/adr-phase6-grpo-reward-v2-quality-ceiling-1.md`
> - `research-proposal/adr-phase6-grpo-step2-variance-aware-mixture-sampler.md`

---

## 0. 一句话决策

Phase 6 接下来不继续把 async k=1 当主线硬跑。先用 ART `rollout_weights_mode="merged"` 验证并切快 **hand-written strict** serving，再在 strict 语义下修复 RL 效果问题。`PipelineTrainer k=0` 只有在 **LoRA serving** 或 **显式 drain/barrier patch** 下才可作为中间态；stock PipelineTrainer k=0 + merged 并不自动安全。只有当 serving 快、训练稳定、数据池可学后，才通过 k=0 vs k=1 判别实验恢复 async k=1。

---

## 1. 背景

### 1.1 原决策

前一版 rollout throughput ADR 决定：

```text
strict 4B baseline 是 async 必做前置；
async PipelineTrainer(max_steps_off_policy=1) 是下一条吞吐主线；
CISPO token-level + KL penalty；
不考虑 GSPO / sequence-level IS。
```

这基于当时判断：

```text
strict wall/step 被 rollout 长尾主导；
async tail-backfill 是剩余 material lever；
LoRA serving cheap flag triage 无 2x 改善。
```

### 1.2 新证据

完成 strict 4B 41 步和 async k=1 14 步后，新证据显示：

1. **strict 效果退化**：val strict_success 0.844 → 0.804；hard_violation/format_failure 从 0 升到 3–4.5%；后期 grad_norm/entropy 尖峰。
2. **async 速度失败**：async 14-step median wall ≈ 1356s，strict train median ≈ 696s；async 慢约 2x。
3. **async 丢弃过高**：step 14 总账 `trained=112, stale=49, zero_var=38`，近 44% rollout 没进入训练。
4. **async drift 上行**：`logprob_abs_diff_mean` 从 0.023 到 0.048，`prob_ratio_max` 到 3.09，format failure 在 step 8–9 提前出现。
5. **LoRA serving 慢被本 run 复现**：非零 LoRA delta 后 gen tok/s 从 1267–2211 跌到 76–100，prefix cache 95% 稳定，Running 满。
6. **ART 已有 merged rollout serving**：`rollout_weights_mode="merged"` 可绕开 vLLM LoRA kernel，但它是单版本 serving，不天然支持 async 的旧/新 policy 并存语义。

---

## 2. 决策

### D1. 暂停当前 async k=1 full run；不再跑满 50 步作为主线证据

状态：已决策。

原因：step 14 已足够回答当前 run 的研究问题：

```text
速度验收失败；
stale 不是启动瞬态；
drift 趋势不满足 mild expansion；
eval disabled，继续训练不会给出更干净的效果结论。
```

允许为了收尾跑到 step 15/16，但必须带熔断：

```text
lad_mean > 0.06
ratio_max > 4
clip_frac_high > 1e-3
single-step format_failure > 5%
grad_norm > 2
```

任一触发即停。

### D2. async k=1 不废弃；状态改为“挂起待 serving + 效果前置”

被证伪的是：

```text
slow multi-LoRA serving 下的 PipelineTrainer(max_steps_off_policy=1)
```

没有被证伪的是：

```text
serving 足够快、训练稳定、任务池可学时的 bounded-staleness async k=1
```

理由：

- `logprob_abs_diff_mean` 约 strict 的 1.8–2x，与 ADR D6 “k=1 drift 翻倍”预测一致；这是 k=1 的预期成本。
- 真正不健康的是 drift 持续上行和 format failure 提前；这来自慢 serving 让 batch staleness 恒定顶格，以及 strict 本身优化脆弱。

### D3. 先验证并切 strict `rollout_weights_mode="merged"`

状态：作为最高优先级 serving handoff。

理由：

- ART 已实现 merged rollout weights；merged 模式下 vLLM 不启用 LoRA serving，理论上绕开 r=128 non-zero LoRA kernel。
- strict train 和 rollout 不重叠，不需要多个 policy 版本同时在线；merged 对 strict 是语义干净的 serving 路径替换。
- 如果 strict serving 从 80–250 tok/s 恢复到 step-0 级别 1k+ tok/s，Tier 0/1/2 效果实验迭代速度会直接提升。

验收：

```text
server ART grep 确认 rollout_weights_mode="merged"
strict merged 2-step smoke 完成
gen tok/s 回到 step-0 水平或至少 >2x 当前 non-zero LoRA
loss/logprob_abs_diff_* 无系统性偏移
merged sync 耗时相对 step 可接受
无 eval/rollout 格式异常
```

### D4. merged 原样不能支撑 PipelineTrainer k=1：因为旧 policy 会在 episode 中途消失

状态：已澄清，必须记录为架构边界。

PipelineTrainer 的 stale discard 是“先采完，再算账”：一条 group 必须先完整采完，有完整 reward / old_logprobs / metadata，trainer 才能判断它是否超过 `max_steps_off_policy`。

LoRA mode 能做到这一点，因为旧 policy 以 adapter 形式继续活着：

```text
t0: worker 开始 episode，用 model@12。
t1: train 产出 model@13。
t2: vLLM 同时保留 adapter@12 和 adapter@13。
t3: worker 继续请求 model@12，完整采完 episode。
t4: trainer 判断 staleness，决定训练或丢弃。
```

merged mode 做不到这一点，因为 vLLM 只有一份全量权重。训练后 ART 把新 merged weights 推给 vLLM，并把唯一 served name 改成新名字。证据：ART runtime `set_served_model_name`：

```python
models.base_model_paths[0].name = name
```

所以 merged 下的时间线是：

```text
t0: worker 开始 episode，用 model@12。
t1: train 产出 model@13，merged sync 覆写 vLLM 当前权重。
t2: vLLM 唯一服务名改成 model@13，model@12 不再存在。
t3: worker 还没采完，下一 turn 继续请求 model@12。
t4: vLLM 返回 model not found / 404 / rollout exception。
```

这不是“一条完整 stale 数据被丢弃”，而是“一条 episode 采到一半就无法继续”。因此不存在“merged + 原样 k=1 + stale discard”的安全组合。

可选项只有：

1. **继续 multi-LoRA**：旧 policy 存活，PipelineTrainer 原语义成立，但 serving 慢。
2. **merged + drain/barrier**：train/sync 前等待所有 in-flight episode 结束；语义安全，但退化为 strict-like 串行。
3. **merged + turn-level mixed policy**：不再要求整条 episode 来自同一 policy；in-flight episode 后续 turn 自动用最新权重。这类似 AReaL / Laminar 一类系统的 in-flight weight update 思路，但它是新训练语义，需要单独 ADR。

### D5. PipelineTrainer k=0 也不能自动解决 merged 的 in-flight 问题

状态：修订决策。

`max_steps_off_policy=0` 容易被误解为“等价 strict”。它只保证：

```text
一条 group 完整到达 trainer 后，如果不是当前 step 采的，就不训练。
```

它不保证：

```text
backend.train / merged sync 开始前，所有 rollout worker 都已经停下。
```

stock PipelineTrainer 是常驻 worker 设计。training stage 收够 `min_batch_size` 后即可开始 train，但其他 worker 可能仍在旧 policy episode 的第 3/8 轮、第 5/8 轮。

LoRA mode + k=0 时，这些 in-flight episode 可以继续请求旧 adapter，完整跑完后再被 k=0 丢弃。merged mode + stock k=0 时，训练后的 merged sync 会让旧 model name 消失，这些 in-flight episode 下一 turn 可能直接失败。

因此：

- **PipelineTrainer k=0 + LoRA mode**：语义安全，但仍走慢 LoRA serving；只适合小规模验证 zero-variance refill。
- **PipelineTrainer k=0 + merged mode + stock worker loop**：不自动安全；仍有 in-flight episode 中途失败风险。
- **PipelineTrainer k=0 + merged mode + explicit drain/barrier patch**：语义安全；train/sync 前停止新 rollout 并等待 active rollout 清零；价值是 zero-variance refill，不是 rollout/train overlap。
- **PipelineTrainer + merged + turn-level mixed policy**：可研究，但不再是 strict/k=0；需要按 turn/token 记录采样版本，重写 staleness/drift 指标。

在 H0 merged strict smoke 之后，默认主线仍是 **hand-written strict + merged serving**，不是 stock PipelineTrainer k=0 + merged。

### D6. 效果提升按 Tier 0 → Tier 1 → Tier 2 → Tier 3 执行，不再先堆训练步

状态：已决策。

核心判断：

```text
strict 的问题是“没东西可学 + 优化不稳定”；
async 的问题是“当前 serving 下喂不饱”。
两个问题需要分层解决。
```

Tier 顺序见 §5。

### D7. 训练熔断分层：质量信号才有停训权，优化统计信号只告警并触发确认（2026-07-10 增补）

状态：已决策；来自 Tier 0 run `s4b50t0_142918` 47 步熔断复盘。

#### 背景与证据

- `s4b50t0_142918` 在 step 47 被 `loss/grad_norm=2.024 > 2.0` 熔断。复盘判定该次是 true positive（step 39–47 存在 turn-1 format failure 与 entropy 抬升趋势），但触发路径不对：真正的崩坏证据是质量信号（train format_failure），grad_norm 只是相关代理，且触发值只超阈 1.2%。
- 现行绝对阈值（grad_norm > 2.0、entropy abs floor 0.8）是在饱和池上标定的（该池 grad 中位数 ≈ 0.3、entropy ≈ 0.2–0.3、advantage 普遍接近 0）。Tier 1 换 learnable pool 后 advantage 变大，grad/entropy 的健康水位会系统性抬高，绝对阈值将成为高误触来源。
- 每步只有 2–7 个可训 group（16–56 条轨迹）时，单步 train format_failure（如 3/32=9.4%）与单步 grad_norm 都有显著小样本噪声，单步即停不可靠。

#### 核心设计原则

```text
不允许“还在正常学习”的 run 被代理指标错杀。
false positive 的成本 = 丢失学习机会 + 幸存者偏差
  （只有保守配置能跑完 → 系统性低估 RL 效果）；
false negative 的成本有界且可恢复
  （per-step checkpoint + 每 10 步 val，最多损失崩坏后算力）。
因此宁可漏杀，不可错杀。
```

#### 分层机制

```text
A 类：质量信号（train/format_failure、train/hard_violation）
  - 唯一有权停 run 的信号；
  - 不再单步即停，触发条件二选一：
    a) 连续 2 步 breach（> 0.05）；
    b) 单步 breach → 立即触发 on-demand mini-val probe（~50 task），
       probe 侧 format_failure/hard_violation 超阈才停（confirm-before-kill）；
  - merged serving 下 probe 成本约 1–2 分钟，可接受；
  - 停训时保留 breach 前最后一个干净 checkpoint 为 best candidate。

B 类：优化统计信号（loss/grad_norm、loss/entropy）
  - 永远不单独停 run；
  - 阈值相对化：breach = 当前值 > max(abs_floor, k x rolling median)，k 默认 6–8；
  - 去抖：连续 >= 2 步 breach 才升级；
  - 升级动作 = 告警 + 触发 A 类 mini-val probe，由质量结果决定停不停。

C 类：drift/数值信号（loss/prob_ratio_max > 4、loss/clip_frac_high > 1e-3）
  - strict on-policy 下 breach 更像实现 bug 而非学习强度信号；
  - 保留硬熔断，阈值不变。

D 类：标定协议
  - 任务池 / reward / 采样策略任何变更后，前 10 步进入 calibration mode：
    B 类只告警不升级，重建 rolling baseline，之后自动 arm；
  - A/C 类始终在线。
```

grad guard（skip step）维持现状（10x rolling median + abs floor 双条件），必须保持罕见；若 20 步窗口内 skip >= 3，视为数据/loss 层异常，人工介入而不是依赖 guard 兜底。

#### 对 s4b50t0_142918 的反事实检验

新机制下该 run 的行为：step 47 grad_norm 2.024 < 6x median(0.3)，B 类不触发；但 step 47 train format_failure 9.4% > 5% 触发 A 类 mini-val probe，由 probe 结果决定停训。即同一次真崩坏仍会被正确路径捕获，而未来 learnable pool 上的健康 grad 尖峰不再能单独杀死 run。

---

## 3. 不做的事情

```text
不继续把当前 async k=1 run 跑满 50 步来赌结论。
不把 max_steps_off_policy 开到 >=2 试图救当前 async。
不把 merged + 原样 PipelineTrainer k=1 当作安全组合。
不在任务池未修复前继续堆更长 strict run。
不改 Reward v2 主体公式来掩盖格式崩坏。
不启用 sequence-level IS / GSPO。
不引入 SGLang 作为当前主线依赖。
```

---

## 4. 备选方案与拒绝理由

### A. 继续当前 async k=1 到 50 步

拒绝。

理由：速度、stale、drift 三条验收已失败或明显预警；eval disabled，继续跑不会产生严格效果曲线。

### B. 把 `max_steps_off_policy` 提到 2 或更高

拒绝。

理由：

```text
提高 k 只放宽保鲜期，不提高 LoRA serving token 产能。
当前产能约 80–100 gen tok/s，理论 step 下限仍不优于 strict。
k 增大还会显著增加 drift 与格式退化风险。
```

### C. 直接 merged + PipelineTrainer k=1 + stale discard

拒绝。

理由：旧权重不存在，in-flight episode 会在生成侧失败；stale discard 发生在训练准入侧，轮不到执行。

### D. merged + sync barrier

保留为 k=0/strict 语义选项。

它能保证正确性，但重叠收益归零；适合作为 PipelineTrainer k=0 或 strict-like path，而不是 async k=1。

### E. merged + turn-level mixed-policy

保留为研究选项。

它可能是未来 fast async 的现实路径，但不是 config 改动：需要新 ADR，重写 stale 指标与接受标准。

---

## 5. Handoff 执行顺序

### 5.1 H0：strict merged serving smoke（最高优先级）

文档：`handoff/handoff-phase6-strict-merged-serving-smoke-20260707.md`

目标：验证 ART `rollout_weights_mode="merged"` 在 strict 下绕开 LoRA kernel，恢复 rollout throughput。

执行：

```text
1. server grep 确认 ART 实际 import 源支持 rollout_weights_mode="merged"。
2. 确认 vLLM runtime 有 /art/set_served_model_name 与 weight update endpoints。
3. strict merged 1–2 step smoke。
4. 记录 gen tok/s、sync 耗时、lad_mean/p99、format/hv。
5. 通过后 strict 主线切 merged。
```

通过条件：

```text
gen tok/s 至少 >2x 当前 non-zero LoRA；理想回到 1000+ tok/s；
logprob_abs_diff 不显著高于 lora strict；
无 rollout 404 / model not found；
sync 耗时相对 step 可接受。
```

如果不通过：

```text
若 server ART 缺功能：升级/切换 ART 到含 fb261243 的 commit 后重试；
若 runtime endpoint 缺失：先修 runtime；
若数值偏移大：回退 lora strict，并单独记录 merged 数值风险。
```

### 5.2 H1：Tier 0 稳定性止血

文档：`handoff/handoff-phase6-rl-effectiveness-recovery-tier0-tier1-tier2-20260707.md`

目标：防止 strict 后期格式崩坏。

先做：

```text
grad guard / abnormal pre-clip grad skip
lr decay 或 lower LR
KL 0.04 → 0.08/0.1 对照
entropy/format/hv 熔断
```

进入下一步条件：

```text
50-step strict run 中 val hard_violation/format_failure 不上升；
grad_norm 无 step 33/37 级尖峰；
val strict_success 不再单调下降。
```

### 5.3 H2：Tier 1 learnability 筛池与加难合成

实施 spec：`phase6/spec/spec-phase6-tier1-tier2-rl-effectiveness-20260709.md`；执行 ticket：`phase6/tickets/tickets-phase6-tier1-tier2-20260709.md`（T1–T8、T12）。

目标：解决 RL “没东西可学”。

先做：

```text
SFT policy 对 RL task pool 跑 pass@8 probe；
保留 0 < pass@8 < 8 的任务；
剔除全对 / 全错任务；
加 boundary、recoverable error、late reveal、低清晰度 persona；
保持 family-level split。
```

进入下一步条件：

```text
zero-variance drop_rate < 10%；
train reward 有可解释上升趋势；
新 hard val 上 strict_success 相对 SFT baseline 有提升。
```

### 5.4 H3：Tier 2 Escalate curriculum

实施 spec：`phase6/spec/spec-phase6-tier1-tier2-rl-effectiveness-20260709.md`；执行 ticket：`phase6/tickets/tickets-phase6-tier1-tier2-20260709.md`（T9–T11、T13）。

目标：解决 loan/Escalate 等 saturated-but-weak 桶 pass@8=0、GRPO 无方差的问题。

顺序：

```text
1. 合成 easy Escalate 桥接任务，让 pass@8 脱离 0。
2. 逐步加难，形成 curriculum。
3. 必要时对 Escalate 桶临时提高 K 到 16/32。
4. 若仍无方差，做 500–1000 条 Escalate SFT booster 后再回 RL。
```

进入下一步条件：

```text
Escalate 桶 drop_rate 从 1.0 显著下降；
val/r_escalate 从 0.15 左右提升到 >0.5；
hard_violation 不上升。
```

### 5.5 H4：PipelineTrainer k=0 / zero-variance refill gate（需先解决 merged in-flight 问题）

前置：H0 serving 通过 + H1 稳定 + H2/H3 至少完成初版。

目标：验证 PipelineTrainer 的 zero-variance refill 是否能在 strict-like 语义下提高有效 batch，而不是直接追求 async overlap。

执行条件必须先二选一：

```text
方案 A：LoRA mode + PipelineTrainer(max_steps_off_policy=0)
  - 语义安全，因为旧 adapter 存活；
  - 但慢，只用于语义/效果小实验。

方案 B：merged mode + PipelineTrainer drain/barrier patch
  - train/sync 前停止新 rollout；
  - 等 active rollout leases / active worker episode 数为 0；
  - 再调用 backend.train / merged sync；
  - 语义 strict-like，重叠收益归零，但可保留 zero-variance refill。
```

禁止：

```text
stock PipelineTrainer k=0 + merged mode 直接跑 full experiment。
```

通过条件：

```text
无 rollout 404 / model not found；
drop/zero-var 行为可解释；
drift 与 strict 持平；
format/hv 不上升；
若使用 barrier patch，记录 barrier 等待时间与 refill 收益是否值得。
```

### 5.6 H5：k=0 vs k=1 判别实验

前置：H4 通过。

目标：隔离 `max_steps_off_policy=1` 语义本身的风险。

执行：

```text
同一数据池、同一稳定性配置、同一 serving 条件；
k=0 跑 10–15 步；
k=1 跑 10–15 步；
对比 wall/step、stale、lad/ratio/clip/kl、format/hv、reward。
```

决策：

```text
若 k=1 drift 是温和且平稳扩张，format/hv 不升，且 wall-clock material win → 恢复 async k=1 主线。
若 k=1 drift 继续上行或效果更差 → 永久停在 k=0 / strict-like pipeline。
```

### 5.7 H6：Tier 3 算法保护（可选，不抢先做）

只有当 H1/H2/H3 后仍出现优化不稳定，才进入：

```text
CISPO epsilon_high 收紧
low-prob token loss mask / gradient protection
更强 KL schedule
advantage clipping / reward normalization ablation
```

每项必须单独 ablation，不打包上线。

---

## 6. 更新后的主路线图

```text
现在：
  停当前 async k=1 full run
  ↓
H0 strict merged serving smoke
  ↓
H1 Tier 0 稳定性止血
  ↓
H2 Tier 1 learnability 筛池 / 加难合成
  ↓
H3 Tier 2 Escalate curriculum
  ↓
H4 PipelineTrainer k=0 gate
  ↓
H5 k=0 vs k=1 判别实验
  ↓
只有通过时恢复 async k=1；否则 strict/k=0 为主线
```

---

## 7. 对原研究方案的影响

原方案 `research-proposal/最终研究方案.md` 的核心不变：

```text
SFT 打底 + frozen simulator + sandbox/reward + GRPO-style RL。
```

但 Phase 6 的执行策略更新为：

1. **RL 效果优先于吞吐**：先确认训练能让 hard eval 变好，而不是只追求更多 step。
2. **任务池必须可学**：Phase 6 不能把 easy SFT-saturated pool 当主训练池；需要 pass@K 筛池与 curriculum。
3. **format stability 是 hard guardrail**：format failure 与 hard_violation 在当前实现中等价，必须作为训练熔断条件。
4. **async 是工程加速器，不是效果修复器**：async 只有在 serving 与数据/稳定性前置满足后才恢复。

---

## 8. 术语约定

```text
strict hand-written loop:
  collect current policy groups → train → reload/update → next step。

PipelineTrainer k=0:
  ART PipelineTrainer with max_steps_off_policy=0；strict freshness，但可动态补 zero-variance。

PipelineTrainer k=1:
  ART PipelineTrainer with max_steps_off_policy=1；允许最多一个 step boundary staleness。

LoRA mode:
  vLLM enable_lora + versioned adapters model@step；支持旧/新 policy 共存，但慢。

merged mode:
  trainer 用 LoRA，rollout 端推 merged full weights 到 vLLM；快，但单版本。

turn-level mixed-policy:
  in-flight episode 后续 turn 可使用更新后的 policy；token-level old_logprobs 仍记录采样时分布；不是当前 PipelineTrainer 原语义。
```
