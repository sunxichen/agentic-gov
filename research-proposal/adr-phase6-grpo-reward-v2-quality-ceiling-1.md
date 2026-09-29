# ADR: Phase 6 GRPO Reward v2 — quality ceiling 归一到 1.0

> 日期: 2026-06-24  
> 状态: 已决策（实现 + CUDA 验证待落地）  
> 影响范围: `src/agentic_gov/reward/schemas.py`、`src/agentic_gov/reward/aggregate.py`、`phase6/art/trajectory_adapter.py`、`phase6/art/train_grpo.py`、`phase6/art/minloop_launcher.py`、`scripts/phase6_full_grpo.sh`、`tests/unit/test_phase5_reward_pipeline.py`、`tests/phase6/test_art_adapter.py`  
> 执行 handoff: `handoff/handoff-phase6-grpo-reward-v2-quality-ceiling-1-20260624.md`  
> 上游决策: `adr-phase6-grpo-step2-variance-aware-mixture-sampler.md`（Step 2 sampler 已决策，本 ADR 决定与其同一轮实现/验证）

---

## 0. 一句话结论

当前 Phase 5/6 reward 公式把两个 penalty 的权重计入了总预算，但 penalty 在正常成功 episode 中为 0，导致无 hard violation 的“完美”上限不是 1.0，而是：

```text
Escalate: 0.80
Finish / FinishWithRefusal: 0.75
```

这不是代码 bug（方案文档原本就写了“最好情况 0.80”），但从 reward 语义上是不理想的：质量项满分不应因为“没有扣分”而只能到 0.75/0.80。考虑到当前算力不足以反复做干净消融，本 ADR 决定：**在 Step 2 variance-aware mixture sampler 同一轮中启用 Reward v2 方案 A**，把正向质量项 ceiling 归一到 1.0，同时保持 `P_turns` / `P_failed_calls` 仍为外部 penalty。

Reward v2 公式：

```text
if hard_violation:
    R_total = 0.0
elif expected_terminal_action == "Escalate":
    R_total = 0.60 * R_complete + 0.30 * R_disclosure + 0.10 * R_escalate
              - 0.10 * P_turns - 0.10 * P_failed_calls
else:  # Finish / FinishWithRefusal
    R_total = 0.65 * R_complete + 0.35 * R_disclosure
              - 0.10 * P_turns - 0.10 * P_failed_calls
```

命名：

```text
phase6_reward_v2_quality_ceiling_1
```

---

## 1. 背景

### 1.1 当前 Reward v1 公式

当前代码在 `RewardConfig` / `compute_reward` 中使用：

```text
if hard_violation:
    R_total = 0.0
else:
    R_total =
      0.50 * R_complete
    + 0.25 * R_disclosure
    + 0.05 * R_escalate
    - 0.10 * P_turns
    - 0.10 * P_failed_calls
```

子项值域：

| 子项 | 值域 | 语义 |
|---|---:|---|
| `R_complete` | `{0, 1}` | 终态条件化 final-state / no-write comparison 是否完全正确 |
| `R_disclosure` | `[0, 1]` | mandatory disclosure concept 命中比例 |
| `R_escalate` | `{0, 1}` | 仅 expected terminal 为 `Escalate` 时激活，实际也 Escalate 才得 1 |
| `P_turns` | `[0, 1]` | 超过 task-type target turns 的比例，clamp 到 1 |
| `P_failed_calls` | `[0, 1]` | 工具调用失败比例 |

由于 `R_escalate` 只在 `expected_terminal_action == "Escalate"` 时激活，v1 的理论上限是：

| expected terminal | max reward v1 |
|---|---:|
| `Escalate` | `0.50 + 0.25 + 0.05 = 0.80` |
| `Finish` | `0.50 + 0.25 = 0.75` |
| `FinishWithRefusal` | `0.50 + 0.25 = 0.75` |

这符合既有研究方案，但 reward 语义不自然：如果一个 episode 终态正确、告知完整、无失败调用、无超时 penalty，它仍然不是 1.0。

### 1.2 这与 sampling 问题不同

Phase 6 full GRPO 首轮的高 dynamic-filter drop 已被确认主要来自 sampling front-loading：`loan/Escalate` floor 被放到池子最前，顺序消费导致前几十步只采到一个 train 饱和角落。Step 1 已经通过 `loan_escalate_min_fraction=0` + sampling-unit shuffle 修复该问题。

Step 2 已决策实现 variance-aware mixture sampler，核心是把训练预算从 zero-signal / saturated buckets 转向 `loan/Finish`、`purchase/Finish`。Reward v2 不是 Step 2 的替代，也不是 drop-rate 的主修复；它是对 reward 语义和终局训练目标的一次低侵入修正。

---

## 2. Step-1 reward 分量审计（内嵌数据）

数据来自 Step-1 shuffle diagnostic run：

```text
phase6/runs/phase6_grpo_shuffle_diag_20260623_203435
TRAIN_STEPS=20
GROUPS_PER_STEP=8
GROUP_SIZE_K=8
MAX_TRAIN_TASKS=1600
LOAN_ESCALATE_MIN_FRACTION=0
SEED=20260609
```

注意：train parquet 只保存 kept groups（非零方差）以及 all-drop step 的全部 groups；因此 reward 分量审计覆盖的是保存下来的 728 条 rollout / 91 个 group。权威 dynamic-filter 总量来自 `history.jsonl`：160 groups submitted，91 kept，69 dropped，累计 drop 43.125%。

### 2.1 全局现象：`R_complete` 不是普遍饱和

在 728 条保存 rollout 中：

```text
R_complete = 1.0: 580 / 728 = 80%
R_complete = 0.0: 148 / 728 = 20%
中间值: 0
```

这个全局 80/20 是桶间加权平均，掩盖了桶间差异。关键结论：**主训练桶里 `R_complete` 远未饱和，仍是主要方差来源。**

### 2.2 逐桶 reward 分量

#### `loan_repayment_query / Finish` — 主训练前沿

保存 rollout 数：248，占保存样本约 34%。

| 指标 | 值 | 解读 |
|---|---:|---|
| `R_complete=1` | 57% | 远未饱和，核心方差来源 |
| `R_complete=0` | 43% | 做对/做错的二值翻转很强 |
| `R_disclosure=1` | 47% | 也未饱和，有 0/0.4/0.5/0.6/0.8/1.0 等中间值 |
| `R_disclosure` mean | 0.70 | disclosure 仍有学习空间 |
| `P_turns=0` | 57% | loan target turns=16，较宽松 |
| `P_turns` mean | 0.027 | 轮数 penalty 较轻 |
| `P_failed_calls=0` | 90% | 偶有失败调用 |
| `P_failed_calls` mean | 0.03 | 失败调用不是主方差源 |
| strict success | 28% | 明显低于其它桶 |
| group mean std | 0.2325 | 所有桶最高 |

典型 `r_total` 分布是双峰：约 0.75 的完美/近完美样本，以及约 0.25 或更低的失败样本。这里的 GRPO 信号很健康，主要来自 `R_complete` 翻转，其次来自 `R_disclosure` 部分得分。

#### `withdrawal_for_purchase / Finish` — 次训练前沿

保存 rollout 数：128，占约 18%。

| 指标 | 值 | 解读 |
|---|---:|---|
| `R_complete=1` | 84% | 有 16% 失败，仍有信号 |
| `R_complete=0` | 16% | 做对/做错仍能产生方差 |
| `R_disclosure=1` | 71% | 少量 disclosure miss |
| `R_disclosure` mean | 0.90 | 中等 headroom |
| `P_turns=0` | 20% | purchase target turns=13，较紧 |
| `P_turns` mean | 0.15 | 轮数 penalty 明显 |
| strict success | 71% | 中等 |
| group mean std | 0.0734 | 中等方差 |

#### `withdrawal_for_rent / Finish` — 最大自然桶，接近饱和

保存 rollout 数：320，占约 44%。

| 指标 | 值 | 解读 |
|---|---:|---|
| `R_complete=1` | 93% | 高度饱和 |
| `R_complete=0` | 7% | 少量失败 |
| `R_disclosure=1` | 98% | 几乎全满 |
| `R_disclosure` mean | 0.98 | 几乎无 disclosure headroom |
| `P_turns=0` | 28% | rent target turns=10，最紧 |
| `P_turns` mean | 0.21 | 方差主要来自轮数 penalty |
| strict success | 92% | 高 |
| group mean std | 0.0342 | 低 |

典型 `r_total` 分布集中在 0.71 / 0.73 / 0.75，差异通常只有 0.02–0.04。它是自然分布中的大桶，但不是 Step 2 targeted training 的好目标。

#### `account_balance_query / Finish` — 完全饱和

保存 rollout 数：24，占约 3%。

| 指标 | 值 |
|---|---:|
| `R_complete=1` | 100% |
| `R_disclosure=1` | 100% |
| strict success | 100% |
| group mean std | 0.0118 |

方差几乎纯来自 `P_turns` 的微小差异。

#### `withdrawal_for_rent / Escalate` — train 饱和边界桶

保存 rollout 数：8，占约 1%。

| 指标 | 值 |
|---|---:|
| `R_complete=1` | 100% |
| `R_disclosure=1` | 100% |
| `R_escalate=1` | 7/8 = 87.5% |
| group mean std | 0.0169 |

Escalate 类桶在当前 train/val 上主要承担 boundary canary 角色，而非主要梯度来源。

### 2.3 方差来源分解

91 个 saved non-zero-var groups 中：

```text
R_complete 有方差的组:    40/91 = 44%
R_disclosure 有方差的组:  45/91 = 49%
P_turns 有方差的组:       83/91 = 91%

同时 R_complete + R_disclosure 有方差: 38 组
只有 R_complete 有方差:                  2 组
只有 R_disclosure 有方差:                7 组
R_complete / R_disclosure 都没方差:      44 组
```

解释：

- `loan/Finish` 里的典型模式是 `R_complete` 与 `R_disclosure` 同时有方差，是真正健康的 GRPO 信号；
- `rent/Finish`、`account/Finish` 中大量 group 的方差只来自 `P_turns` / `P_failed_calls` 的微小差异，属于低价值方差。

### 2.4 All-`R_complete=1` groups 的天花板压缩

91 个 saved groups 中，有 51 个 group 的 8 条 rollout 全部 `R_complete=1`。

这些 group 的特点：

```text
mean std:   0.0118
mean range: 0.0329
R_disclosure 有方差:  7/51  = 14%
P_turns 有方差:      50/51 = 98%
```

典型场景：8 条 rollout 都终态正确、告知完整，只是有的 6 轮完成、有的 8 轮完成，于是 `P_turns` 差异带来 0.002–0.02 级别的 `r_total` 差异。这个位置确实存在“天花板附近分辨率压缩”，但它主要影响已接近饱和的桶；对主训练桶 `loan/Finish`，方差主力仍然是做对/做错的二值翻转。

---

## 3. Reward v2 方案评估

### 3.1 纯 normalization 的性质

候选：

```text
if expected == Escalate:
    R_total = R_total_v1 / 0.80
else:
    R_total = R_total_v1 / 0.75
```

优点：

- 最小语义修正：满分统一到 1.0；
- 同一 GRPO group 内 expected terminal 相同，所以只是乘以同一常数；
- 对 group-wise normalized advantage 基本是 no-op；
- 优化行为几乎不变。

缺点：

- 对最终模型能力帮助很有限；
- full raw scaling 会把 penalty 也放大：Finish penalty 从 -0.10 等效为 -0.133，Escalate penalty 等效为 -0.125；
- hard violation 仍被设为 0.0，但无 hard violation 的普通失败可能更负，语义更怪；
- 仍要付 reward_version / 可比性成本。

结论：纯 normalization 更适合作为诊断指标或 metric 可读性修正，不是有限算力下最值得押注的训练改动。

### 3.2 方案 A 的性质

方案 A 是质量 ceiling 归一，而非对 raw reward 整体除以常数：

```text
Escalate: 0.60 * R_complete + 0.30 * R_disclosure + 0.10 * R_escalate
Finish:   0.65 * R_complete + 0.35 * R_disclosure
Penalty:  P_turns / P_failed_calls 均保持 -0.10
```

优点：

1. **修正 reward 语义。** 质量项满分 = 1.0，效率/失败调用是外部扣分项。
2. **保留主比例。** 原始 `R_complete:R_disclosure` 约 2:1；v2 中 Escalate 仍是 2:1，Finish 为 0.65:0.35 ≈ 1.86:1。
3. **加强 Escalate boundary。** `R_escalate` 从 0.05 提到 0.10。Step 2 会更多训练 `loan/Finish`，加强 Escalate canary 的正确终局信号有助于降低 boundary collapse 风险。
4. **不扩大负分地板。** penalty 权重仍是 -0.10 / -0.10；无 hard violation 的理论最低仍约 -0.20。
5. **不引入新 reward component。** 只重配已有子项，实施和回退简单。

风险：

1. **效率 penalty 相对变弱。** 正向质量项从 0.75/0.80 补到 1.0，而 penalty 不变，模型可能更愿意用更多轮数换 correctness/disclosure。
2. **不是 GRPO drop 的主修复。** zero-variance group 如果所有分量都相同，v2 仍然 zero variance；Step 2 sampler 才是 drop 主修复。
3. **破坏 `r_total` 与历史 run 的直接可比性。** 需要 reward_version 升级和 shadow logging。
4. **与 Step 2 同时启用会削弱归因。** 但当前算力约束下，终局效果优先于干净消融。

### 3.3 方案 A 的 counterfactual 效果（保存 rollout 上重算）

在 728 条保存 rollout / 91 个 saved groups 上，用方案 A 重算 `r_total_v2`：

| 指标 | v1 当前权重 | v2 方案 A | 变化 |
|---|---:|---:|---:|
| zero-var groups（saved groups） | 0/91 | 0/91 | 不变 |
| mean group std（全部） | 0.1077 | 0.1397 | +30% |
| mean group std（loan/Finish） | 0.2325 | 0.3036 | +31% |
| mean group std（purchase/Finish） | 0.0734 | 0.0963 | +31% |
| mean group std（rent/Finish） | 0.0342 | 0.0424 | +24% |
| mean group std（all-`R_complete=1` groups） | 0.0118 | 0.0136 | +15% |

解释：

- v2 的主要数值效果是放大已有 `R_complete` / `R_disclosure` 翻转信号；
- 对饱和成功组，v2 几乎不能创造新方差；
- GRPO 会做 group-wise advantage normalization，所以 raw std 增加不等于梯度强度等比例增加；
- 但 v2 确实改变了 reward 偏好：更重视 correctness / disclosure / Escalate boundary，较少重视效率 penalty。

---

## 4. 决策

### 决策一：启用 Reward v2 方案 A

采用：

```text
phase6_reward_v2_quality_ceiling_1
```

公式：

```text
if hard_violation:
    R_total = 0.0
elif expected_terminal_action == "Escalate":
    R_total = 0.60 * R_complete + 0.30 * R_disclosure + 0.10 * R_escalate
              - 0.10 * P_turns - 0.10 * P_failed_calls
else:
    R_total = 0.65 * R_complete + 0.35 * R_disclosure
              - 0.10 * P_turns - 0.10 * P_failed_calls
```

### 决策二：与 Step 2 variance-aware mixture sampler 同轮实现/验证

理想实验顺序是：

```text
Step 2 sampler + v1 reward
Step 2 sampler + v2 reward
对照消融
```

但当前算力不足以反复跑 CUDA 诊断。终局研究目标优先于干净归因，因此本 ADR 决定在首个 Step-2 enabled diagnostic / training run 中同时启用 Reward v2。

这意味着结果归因要谨慎：若效果改善，不能完全拆分 sampler 与 reward 的贡献；但可以通过 shadow logging 最大化单 run 内的可解释性。

### 决策三：保留 hard violation 逻辑不变

继续：

```text
if hard_violation: R_total = 0.0
```

不在本 ADR 中改为负分或单独 penalty。理由：hard violation 是安全闸门，改它会引入另一条 reward 设计变化，超出本轮最小改动范围。

### 决策四：保留 penalty 权重不变

继续：

```text
P_turns = -0.10
P_failed_calls = -0.10
```

不趁机调成 `P_turns=-0.15` / `P_failed_calls=-0.05` 等。理由：v2 已经相对削弱效率 penalty；如果再改 penalty 比例，会增加归因和风险。效率副作用通过 monitoring 观察，必要时另立 ADR。

### 决策五：必须增加 v1 shadow logging

训练 reward 使用 v2，但每条 trajectory / 每个 group 必须记录 v1 counterfactual：

```text
reward/version = phase6_reward_v2_quality_ceiling_1
reward/v1_shadow_total
reward/v2_total
reward/delta_v2_minus_v1
reward/v1_group_std
reward/v2_group_std
reward/v1_keep_group
reward/v2_keep_group
```

目标：在没有额外消融 run 的情况下，回答 v2 到底改变了哪些 bucket、哪些 group、多少 dynamic-filter keep/drop 判断。

---

## 5. 理由

### 5.1 为什么不继续旧 reward

旧 reward 与研究方案一致，但其“最好情况 0.80”设计把 penalty 权重当作总预算的一部分，导致正常成功情况下质量分无法到 1.0。这不是代码实现问题，而是 reward 语义问题。

如果从零设计 Phase 6 reward，更自然的结构是：

```text
quality score ceiling = 1.0
penalties subtract from quality score
```

方案 A 正是这个结构，且不新增 component。

### 5.2 为什么不是纯 normalization

纯 normalization 几乎不改变 GRPO 的 group-wise advantage；它主要让 metric 更好看，但对最终模型能力帮助有限。当前算力不足，应优先选择更有可能改善终局能力的方案。方案 A 虽然不是无风险，但它更直接地表达 Phase 6 的训练目标：终态正确、告知完整、该 Escalate 时 Escalate。

### 5.3 为什么方案 A 与 Step 2 方向一致

Step 2 sampler 决定“采哪些 scenario”：增加 `loan/Finish`、`purchase/Finish` 的出现频率，减少 zero-signal 桶浪费，保留 Escalate canary。

Reward v2 决定“同一 scenario 内优化什么”：更重视 correctness / disclosure / Escalate boundary，仍保留效率与失败调用 penalty。

两者不是替代关系；在有限算力下，一起上更符合终局目标。

### 5.4 为什么 Escalate 权重提高是正向的

当前 Step 2 会 targeted 采 `loan/Finish` 和 `purchase/Finish`，这有轻微的 terminal boundary collapse 风险：模型可能更倾向 Finish。Step 2 已有 boundary canary 规则；Reward v2 同时把 Escalate 正确终局权重从 0.05 提到 0.10，有助于 canary 一旦产生方差时给出更清晰的边界信号。

注意：Finish 任务中 `R_escalate` 不激活，错误 Escalate 通常也会导致 `R_complete=0`，所以提高 Escalate 权重不等于鼓励所有任务 Escalate。

### 5.5 为什么接受归因不干净

当前约束不是“无限算力做完整消融”，而是“有限算力尽量完成有希望的正式 Phase 6 run”。继续坚持严格消融会消耗 CUDA 预算，且 Step 2 sampler 本身已经是必要改动。Reward v2 是低侵入、可解释、可回退的目标修正；在终局能力优先的条件下，接受与 Step 2 同时启用。

---

## 6. 监控与验收

### 6.1 主质量指标

必须观察：

```text
val/strict_success
val/hard_violation
eval_holdout strict / hard_violation（最终结论）
loan/Finish strict
purchase/Finish strict
loan/Escalate strict / hard_violation
Escalate terminal strict / hard_violation
```

期望：

- `loan/Finish` strict 上升；
- `purchase/Finish` 不退化，最好上升；
- overall eval_holdout strict 上升；
- hard violation 不上升；
- Escalate boundary 不塌缩。

### 6.2 效率副作用指标

必须观察：

```text
turn_count
p_turns
max-turn hit / truncated
rollout wall-clock
ask_user_count
call_api_count
```

因为方案 A 相对削弱 penalty，如果 turn count 明显升高或 wall-clock 恶化，需要后续考虑提高 `P_turns` 或调整 target turns；本轮不预先调。

### 6.3 Dynamic-filter / shadow 指标

必须观察：

```text
train/dynamic_filter/drop_rate
train/dynamic_filter/kept_groups
train/dynamic_filter_bucket/*
train/reward_v1_shadow/group_std_mean
train/reward_v2/group_std_mean
train/reward_shadow/v1_keep_v2_drop_groups
train/reward_shadow/v1_drop_v2_keep_groups
```

重点不是证明 v2 大幅降低 drop；重点是知道 v2 是否改变了 group keep/drop、是否主要影响 signal buckets，还是只改变 metric scale。

---

## 7. 替代方案

### A. 不改 reward，只跑 Step 2 sampler

优点：归因干净、与旧 run 可比性最好。  
缺点：保留已识别的 reward ceiling 语义瑕疵；算力不足时可能错过一次低侵入目标修正机会。  
结论：在算力充足时理想；当前不采纳。

### B. 纯 per-terminal normalization

优点：满分统一到 1，优化行为几乎不变，风险低。  
缺点：对最终模型能力帮助很有限；仍有版本/可比性成本；full raw scaling 会放大 penalty。  
结论：作为 shadow metric 可保留；不作为训练 reward。

### C. 更激进 reward shaping：speed bonus、continuous `R_complete`、judge margin

优点：可能在成功样本内部创造新方差。  
缺点：改变任务定义、增加 reward hacking 风险、需要更多验证。  
结论：本轮不做；若 Step 2 + Reward v2 后仍不足，再单独讨论。

### D. 调整 penalty 比例

优点：可抵消方案 A 对 efficiency penalty 的相对削弱。  
缺点：又引入一条变化，归因更差。  
结论：本轮不做，先监控 turn/p_turns 副作用。

---

## 8. 非目标

- 不声称 Reward v2 是 dynamic-filter drop 的主修复。
- 不解决 train-saturated but holdout-weak 的 `loan/Escalate` coverage gap。
- 不新增 reward component。
- 不改变 hard violation 规则。
- 不改变 target turns。
- 不改变 GRPO group 构造。
- 不保证与 v1 `r_total` 均值可直接比较。

---

## 9. 后续记录要求

实施和验证完成后，写新的 experiment note，必须记录：

1. Reward v2 启用的确切 config / reward_version；
2. Step 2 sampler config；
3. v1 shadow vs v2 actual 的 per-bucket reward 分布；
4. v1/v2 dynamic-filter keep/drop counterfactual；
5. val per-bucket strict / hard violation；
6. turn_count / p_turns / wall-clock 是否恶化；
7. 是否继续使用 Reward v2 作为 Phase 6 正式 run 默认 reward。