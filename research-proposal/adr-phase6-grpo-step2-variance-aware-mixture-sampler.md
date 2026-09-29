# ADR: Phase 6 GRPO Step 2 — 从 shuffle-only 验证转向 variance-aware mixture sampler

> 日期: 2026-06-24  
> 状态: 已决策（实现 + CUDA 验证待落地；执行跟踪见 `handoff/handoff-phase6-grpo-step2-variance-aware-mixture-sampler-20260624.md`）  
> 影响范围: `phase6/art/train_grpo.py`、拟新增 `phase6/art/scenario_sampler.py`、`phase6/art/minloop_launcher.py`、`scripts/phase6_full_grpo.sh`、`tests/phase6/`  
> 上游决策:  
> - `research-proposal/adr-phase6-grpo-sampling-frontloading-and-loan-escalate-floor.md`：Step 1 修复 floor front-loading，本 ADR 承接其 step-1 验证数据  
> - `research-proposal/adr-phase6-contrast-pair-grpo-grouping.md`：pair-unit integrity 继续保持，本 ADR 不改变 A/B 成组规则  
> 执行 handoff: `handoff/handoff-phase6-grpo-step2-variance-aware-mixture-sampler-20260624.md`

---

## 0. 一句话结论

Step 1（`loan_escalate_min_fraction=0` + sampling-unit shuffle）已经证明 front-loading 根因被修掉：dynamic-filter drop 从旧 run 的约 **94%** 降到 **43.125%**，并重新暴露出 `loan/Finish`、`purchase/Finish` 的真实 GRPO 信号。但 step-1 诊断也显示自然 shuffled sampling 仍有结构性浪费：后 10 步 drop 已升到 **52.5%**，最后 5 步 **62.5%**，最大浪费源是已接近饱和的 `rent/Finish` 和各类 Escalate 死区。

因此决策：**实现 Step 2 variance-aware mixture sampler**。它不是硬切换到高信号桶，而是在 train scenario-selection 层加入：

```text
reduced-natural baseline + variance-targeted slots + boundary canary slots
```

默认关闭；首个 enabled diagnostic 使用 step-1 实测 K=8 trainability 标定初始权重，优先采 `loan/Finish` 与 `purchase/Finish`，同时用 canary 保留 Escalate 边界监控。

---

## 1. 背景

前一个 ADR 解决的问题是：正式 GRPO run 的高 drop 主要来自采样顺序 bug，而不是全局 reward 饱和。`loan_escalate_min_fraction=0.20` 把 `loan/Escalate` priority units 放在池子头部，`select_step_scenarios` 顺序消费，导致前 ~36 步几乎只训到了已饱和的 `loan/Escalate`。

Step 1 的修复是：

1. `loan_escalate_min_fraction` 默认改为 `0.0`；
2. 在 flatten 前对 selected sampling units 洗牌；
3. fresh diagnostic run，确认其它 task_type / bucket 从一开始进入训练。

Step-1 validation run：

```text
phase6/runs/phase6_grpo_shuffle_diag_20260623_203435
TRAIN_STEPS=20
GROUPS_PER_STEP=8
GROUP_SIZE_K=8
MAX_TRAIN_TASKS=1600
LOAN_ESCALATE_MIN_FRACTION=0
SEED=20260609
```

---

## 2. Step-1 验证数据

### 2.1 Front-loading 已修复

旧 run 的前置块是纯 `loan/Escalate`。Step-1 run 的 step 0 已经混合了 loan / purchase / rent，前 160 个 scenario 覆盖所有主要 bucket。严格说，step 0 没有四个 task_type 全齐（缺 `account_balance_query`），但这不是当前 sampler 的承诺；当前承诺是消除前置块，而不是 per-step stratification。

### 2.2 权威 dynamic-filter drop

来源：`history.jsonl`。

```text
submitted groups = 160
kept groups      = 91
dropped groups   = 69
cumulative drop  = 43.125%
```

滚动趋势：

```text
steps 1-10:   33.75% drop
steps 11-20:  52.50% drop
last 5 steps: 62.50% drop
```

这说明 step 1 成功，但自然 shuffled sampling 的效率可能随训练继续而恶化。

### 2.3 Per-bucket K=8 trainability

| bucket | expected | kept | dropped | drop | trainable rate | 解释 |
|---|---:|---:|---:|---:|---:|---|
| `account_balance_query / Finish` | 7 | 3 | 4 | 57% | 43% | 低优先级 |
| `loan_repayment_query / Escalate` | 11 | 0 | 11 | 100% | 0% | train 饱和；boundary canary |
| `loan_repayment_query / Finish` | 32 | 31 | 1 | 3% | 97% | **主训练前沿** |
| `loan_repayment_query / FinishWithRefusal` | 1 | 0 | 1 | 100% | 0% | 太稀疏；coverage/canary |
| `withdrawal_for_purchase / Escalate` | 3 | 0 | 3 | 100% | 0% | train 饱和；boundary canary |
| `withdrawal_for_purchase / Finish` | 19 | 16 | 3 | 16% | 84% | **次训练前沿** |
| `withdrawal_for_rent / Escalate` | 10 | 1 | 9 | 90% | 10% | 近饱和；boundary canary |
| `withdrawal_for_rent / Finish` | 77 | 40 | 37 | 48% | 52% | **最大浪费源** |
| **total** | **160** | **91** | **69** | **43%** | **57%** | |

`rent/Finish` 是最大单一浪费源：它贡献了 **37/69 = 54%** 的 dropped groups，同时 val strict 约 99%。它应继续通过 baseline 保留以防分布漂移/遗忘，但不应进入 targeted sampling。

### 2.4 Val headroom

Step-1 run 有 val step 10 和 20，无 step 0。

| bucket | combined n | strict | hard violation | 解释 |
|---|---:|---:|---:|---|
| `loan / Escalate` | 20 | 100% | 0% | train/val 饱和，但仍是边界 tripwire |
| `loan / Finish` | 74 | 14% | 0% | 高 headroom，且 K=8 trainable |
| `purchase / Finish` | 34 | 65% | 0% | 中等 headroom，且 K=8 trainable |
| `rent / Finish` | 182 | 99% | 0% | 低 headroom，高自然占比，低 targeted 价值 |

按 `trainable_rate × val_headroom` 的定性排序：

```text
loan/Finish      最高
purchase/Finish  第二
account/Finish   很低
rent/Finish      很低
Escalate/FWR     近零或不可作为目标
```

注意：这个乘积只作为实测数据后的排序解释；冷启动时不得用 val proxy 替代 K=8 trainability。

---

## 3. 问题

Step 1 后还剩四个问题：

1. **有效 batch size 不稳定**：每步固定提交 8 groups，但 kept groups 可低至 1-2，导致每步梯度有效样本数波动大。
2. **自然分布不等于 GRPO 最优训练分布**：自然池里 `rent/Finish` 与 Escalate 占据大量预算，但 GRPO 信号集中在 `loan/Finish`、`purchase/Finish`。
3. **纯 natural baseline 会持续采零信号桶**：Escalate 桶在 train 上近乎 100% drop，常驻自然比例主要起监控作用，不产生梯度。
4. **不能牺牲边界安全**：如果过度采 `loan/Finish`，可能把策略推向过度 Finish，因此 `loan/Escalate` 等边界桶不能消失，必须作为 canary 监控。

---

## 4. 决策

### 决策一：实现 Step 2 variance-aware mixture sampler

在 GRPO train scenario selection 层加入可选 sampler：

```text
baseline coverage slots + variance-targeted slots + boundary canary slots
```

首个 enabled diagnostic 建议：

```text
GROUPS_PER_STEP=8
~5 reduced-natural baseline slots
~3 targeted slots
每 4 步 1 个 boundary canary，canary 从 baseline 预算中扣
```

Targeted 初始权重：

```text
loan_repayment_query / Finish       0.74
withdrawal_for_purchase / Finish    0.26
```

对应约 `loan/Finish : purchase/Finish = 2:1` 的 targeted slot 分布。这个配比来自 step-1 实测 K=8 trainability + val headroom，不是 step-1 前的 val proxy 猜测。

### 决策二：默认关闭，配置启用

新增配置默认必须保持当前行为：

```text
VARIANCE_AWARE_SAMPLING=0
```

关闭时，选择结果必须严格等价于当前 `select_step_scenarios`。

### 决策三：实现 seam 放在 train scenario-selection 层，不改全局 task pool 分布

不在 `rl_task_pool.py` 里重写整个池分布。`rl_task_pool.py` 继续负责：

- dataset loading；
- pair-aware subsampling；
- `loan_escalate_min_fraction=0` + unit shuffle invariant。

Step 2 应新增/封装在：

```text
phase6/art/scenario_sampler.py
```

由 `train_grpo.py` 在每步选择 batch 时调用。

### 决策四：baseline 使用 reduced-natural，而不是 pure-natural

启用 Step 2 时，baseline 不应继续按原始自然分布不断采已知零信号桶。采用：

```text
baseline_mode = reduced_zero_signal
```

普通 baseline 排除同时满足以下条件的桶：

```text
measured drop >= 0.90
and val strict >= 0.95
```

在当前数据下，普通 baseline 应排除：

```text
loan/Escalate
purchase/Escalate
rent/Escalate
FinishWithRefusal buckets（太稀疏，非 targeted）
```

`rent/Finish` 不排除 baseline，但绝不进入 targeted portion。

### 决策五：Escalate 桶不常驻 baseline，但通过 boundary canary 保留

Escalate train 桶近乎零方差信号，不应持续占用 baseline 自然比例。但它们是边界安全 tripwire，必须保留监控。

首个 canary 规则：

```text
每 4 train steps 插入 1 个 Escalate group
轮转: loan/Escalate -> rent/Escalate -> purchase/Escalate -> repeat
```

canary 可能被 dynamic filter drop；这是预期行为。它的职责是观察边界是否开始产生方差 / 是否出现 collapse，不是贡献主要梯度。

### 决策六：新增 per-bucket dynamic-filter logging

当前 parquet 在 partially-kept train step 只保存 kept groups，导致 dropped bucket 在离线分析里消失。因此 Step 2 必须从 raw `groups` 与 `train_groups` 直接记录 per-bucket dynamic-filter metrics：

```text
train/dynamic_filter_bucket/<task_type>/<expected>/submitted_groups
train/dynamic_filter_bucket/<task_type>/<expected>/kept_groups
train/dynamic_filter_bucket/<task_type>/<expected>/dropped_groups
train/dynamic_filter_bucket/<task_type>/<expected>/drop_rate
```

并记录 sampler selection metrics：

```text
train/sampler/variance_aware_enabled
train/sampler/targeted_groups
train/sampler/baseline_groups
train/sampler/canary_groups
train/sampler/bucket/<task_type>/<expected>/selected_groups
```

### 决策七：Step 2 v1 只做“人工/离线 adaptive”，自动在线调权作为 v2 待决策

本 ADR 决策的 Step 2 v1 是 **config/env 驱动的固定权重 sampler**：程序按给定权重稳定采样并完整记录 metrics；权重调整由人根据 diagnostic 结果改下一轮配置完成。

明确不在 v1 中实现程序自动在线调权。理由：

- 现有 step-1 数据量小，per-bucket 估计仍有噪声，在线自动调权容易被短窗口随机波动带偏；
- 自动调权会改变训练分布轨迹，增加实验解释和论文归因难度；
- 安全自动化需要额外机制：平滑窗口、最小样本数、置信门槛、单次最大权重变化、task cap、boundary guard、rollback rule、完整 sampler-state logging。

因此：

```text
Step 2 v1: manual adaptive via config/env, not online auto-adaptive.
Step 2 v2: optional future automatic adaptive scheduler, pending separate decision.
```

v2 的重启闸门：至少完成一个 **有生产训练价值的** 50/100-step Step-2 fixed-policy diagnostic/training segment，并确认 per-bucket metrics、canary 安全规则、val regression guard 都可靠。这个 segment 不是专门为 v2 决策烧预算；它本身就是 Step-2 v1 的正式训练/验证路径。跑完后如果指标健康，可以直接继续同一 fixed-policy/manual-adaptive 路线训练；只有当固定权重表现出需要频繁人工重调、或训练中 bucket frontier 快速迁移时，才另开 ADR/handoff 设计慢速窗口化自动调权。

---

## 5. 理由

### 5.1 为什么 cumulative drop < 50% 仍然要做 Step 2

Step-1 handoff 的简单 decision rule 是 cumulative drop `<0.5` 就可以先 extend。但现在有更细的数据：

- 总体 drop 43.125%，仍有近半预算无梯度；
- 后 10 步已经 52.5%，最后 5 步 62.5%；
- dropped groups 的来源高度结构化，不是随机波动；
- 主信号桶只占自然池的一部分，而最大自然桶 `rent/Finish` 已接近饱和。

因此长期训练看，继续纯 shuffle-only 大概率会持续烧预算，并造成 kept groups per step 不稳定。Step 2 是效率与稳定性的改进，不是为了修复 Step 1 失败。

### 5.2 为什么是 mixture，不是硬切换

硬切换到 `loan/Finish` / `purchase/Finish` 会造成训练分布漂移，并可能破坏 terminal boundary。Mixture 的好处：

- `target_fraction=0` 时严格退化为 Step 1；
- target fraction 可连续调节；
- baseline 保留自然覆盖，降低遗忘/偏移风险；
- canary 保留边界监控；
- 便于 ablation：shuffle-only vs conservative mixture。

### 5.3 为什么 targeted 只给 `loan/Finish` 和 `purchase/Finish`

GRPO 需要组内 reward variance。Step-1 K=8 数据显示：

- `loan/Finish`: 97% groups trainable，val strict 14%，高 headroom；
- `purchase/Finish`: 84% groups trainable，val strict 65%，仍有 headroom；
- `rent/Finish`: 虽 52% trainable，但 val strict 99%，且是最大 dropped 来源，targeted 价值低；
- Escalate / FWR: 近零 trainability 或太稀疏，不应作为训练目标。

所以 targeted priority 是数据驱动的，不是“贷款更重要”或“越难越采”。

### 5.4 为什么 reduced-natural baseline 可以排除 Escalate

Escalate 桶在 train 上几乎 100% drop，常驻自然比例主要产生无梯度 rollout。把它们移出 ordinary baseline 是效率优化。

但 Escalate 不能归零，因为它们是边界 collapse 的 tripwire。因此用 boundary canary 替代常驻 baseline：低频、显式、可监控。

### 5.5 为什么不按 difficulty sampling

严禁 inverse-pass-rate / hardest-first。GRPO 梯度来自组内方差：

- p≈1 饱和桶：零方差，drop；
- p≈0 全失败桶：同样零方差，drop；
- p≈0.5 附近：方差最大，最可学。

因此 Step 2 的权重依据是：

1. 首选：measured K=8 trainable fraction / drop；
2. 次选：per-scenario historical reward variance；
3. 冷启动才可用：val pass-rate 接近 0.5 的 prior。

Val headroom 只能调制已经 K=8 trainable 的桶，不能把零方差桶救成 target。

### 5.6 为什么不能把 Step 2 当成 loan/Escalate holdout gap 的修复

`loan/Escalate` 在当前 train/val 上饱和，但 holdout 曾显示弱点。这是 train coverage / curriculum 问题，不是 sampler 能直接解决的问题。Sampler 只能重分配现有 train pool；如果 train pool 中没有能暴露 OOD weakness 的 Escalate 场景，过采也无效。

Step 2 可能通过更好训练 `loan/Finish` 的边界侧产生迁移收益，但不能承诺修复 `loan/Escalate` holdout gap。该问题仍按既有 no-topup / eval_holdout free-rollout 闸门处理。

---

## 6. 实现要求摘要

详见 handoff，这里只记录决策层面的 interface 要求。

建议新模块：

```text
phase6/art/scenario_sampler.py
```

核心 interface：

```python
@dataclass(frozen=True, slots=True)
class ScenarioSamplerConfig:
    variance_aware: bool = False
    target_fraction: float = 0.0
    baseline_mode: str = "natural"  # natural | reduced_zero_signal
    bucket_weights: dict[tuple[str, str], float] = field(default_factory=dict)
    baseline_excluded_buckets: frozenset[tuple[str, str]] = frozenset()
    boundary_canary_interval_steps: int = 0
    boundary_canary_buckets: tuple[tuple[str, str], ...] = ()
    seed: int = 20260609


def select_train_step_scenarios(
    scenarios: Sequence[RLTaskScenario],
    *,
    step: int,
    groups_per_step: int,
    config: ScenarioSamplerConfig,
) -> list[RLTaskScenario]:
    ...
```

Compatibility invariant：

```text
ScenarioSamplerConfig(variance_aware=False)
```

必须与当前 `select_step_scenarios` 完全等价。

Pair-unit invariant：

- targeted / baseline / canary 都以 sampling unit 为最小选择单位；
- canonical/naturalized pair 要么整进，要么整出；
- 不为满足 slot 精确数而拆 pair；
- 单个 step 内不得重复同一个 sampling unit。

---

## 7. 首个 Step-2 diagnostic 配置

Fresh run，推荐 50 steps（30 steps 是最低可接受诊断长度）：

```bash
export RUN_NAME=phase6_grpo_varmix_diag_$(date +%Y%m%d_%H%M%S)
export ART_MODEL_NAME=agent-grpo-fullrun-$RUN_NAME
export TRAIN_STEPS=50
export VAL_INTERVAL_STEPS=10
export LOAN_ESCALATE_MIN_FRACTION=0

export VARIANCE_AWARE_SAMPLING=1
export VARIANCE_AWARE_TARGET_FRACTION=0.375
export VARIANCE_AWARE_BASELINE_MODE=reduced_zero_signal
export VARIANCE_AWARE_BUCKET_WEIGHTS='loan_repayment_query|Finish=0.74,withdrawal_for_purchase|Finish=0.26'
export VARIANCE_AWARE_BASELINE_EXCLUDED_BUCKETS='loan_repayment_query|Escalate,withdrawal_for_purchase|Escalate,withdrawal_for_rent|Escalate,loan_repayment_query|FinishWithRefusal,withdrawal_for_purchase|FinishWithRefusal,withdrawal_for_rent|FinishWithRefusal,account_balance_query|FinishWithRefusal'
export VARIANCE_AWARE_BOUNDARY_CANARY_INTERVAL_STEPS=4
export VARIANCE_AWARE_BOUNDARY_CANARY_BUCKETS='loan_repayment_query|Escalate,withdrawal_for_rent|Escalate,withdrawal_for_purchase|Escalate'
```

当前 CUDA 机器还需显式保留已验证 runtime 设置：

```bash
export SIM_GPU_ID=0
export SIM_GPU_UTIL=0.25
export TMPDIR=/root/autodl-tmp/vt
export AGENT_MAX_CONCURRENT_REQUESTS=64
export ADJUDICATOR_MAX_CONCURRENCY=8
```

---

## 8. 验收 / 调整规则

Primary efficiency targets：

```text
cumulative drop <= 35-40%
rolling 10-step drop 不回升到 >50%
median kept groups/step >= 5/8
p10 kept groups/step >= 3/8
kept groups per wall-clock hour 优于 step-1
```

Primary quality constraints：

```text
val hard_violation 不上升
loan/Escalate strict 不明显回落，hard_violation 维持 0/floor
loan/Finish strict 提升
purchase/Finish strict 不退化，最好提升
rent/purchase/account 不发生明显回归
KL / entropy / grad_norm 稳定
```

调整规则：

1. 如果 drop 仍 >50%，提高 target fraction 到 0.5 或进一步收紧 reduced baseline。
2. 如果 overall val 或非贷款任务回归，提高 baseline fraction。
3. 如果 loan/Escalate boundary 回落或 hard_violation 上升，提高 canary 频率并降低 `loan/Finish` target。
4. 如果 loan/Finish 快速提升、purchase/Finish 仍有 headroom，把 targeted 权重从 0.74/0.26 向 purchase 倾斜。
5. 如果 KL/entropy/grad_norm 不稳，先降低 target fraction，不先动 reward 或 LR。

---

## 9. 替代方案

### A. 继续 shuffle-only 到 100/200 steps

优点：归因最干净，实现零成本。  
缺点：step-1 后半段 drop 已过 50%，且浪费源结构明确；继续跑很可能烧预算并维持低有效 batch size。  
结论：不作为首选，但可作为 A/B 对照。

### B. 纯 targeted oversampling

优点：drop 可能最低。  
缺点：分布漂移、边界 collapse 风险高，论文归因差。  
结论：否决。

### C. 保持 pure-natural baseline，只在上面加 targeted slots

优点：最保守。  
缺点：Escalate 零信号桶仍常驻 baseline，效率损失明显。  
结论：不作为 enabled-mode 初始方案；保留 `baseline_mode=natural` 作为回退。

### D. 修改 reward / reward scale

优点：理论上可在成功样本内部制造方差。  
缺点：reward 改动是另一条研究线；0.8→1.0 线性缩放对 GRPO drop 无效；破坏可比性。  
结论：本 ADR 不动 reward。

### E. 在 `rl_task_pool.py` 重写全局 pool 分布

优点：实现可能简单。  
缺点：污染 task-pool 语义，难以区分 dataset/subsampling 与 train scheduler；不利测试和回退。  
结论：否决；Step 2 seam 放在 train scenario selection。

---

## 10. 非目标

- 不解决 reward shaping。
- 不解决 `loan/Escalate` holdout coverage gap。
- 不改变 GRPO group = same scenario × K rollouts。
- 不把 contrast A/B 混入同一个 GRPO group。
- 不保证每个 step 四个 task_type 全覆盖。
- 不把 Step 2 立刻设为永久默认；先 behind flag 验证。
- 不在 Step 2 v1 中实现程序自动在线调权；automatic adaptive scheduler 是 v2 待决策项。

---

## 11. 后续记录

- 实现和验证按 `handoff/handoff-phase6-grpo-step2-variance-aware-mixture-sampler-20260624.md` 执行。
- Step-2 diagnostic 完成后，写新的 experiment note，记录：
  - sampler 实际 selected bucket distribution；
  - per-bucket dynamic-filter drop；
  - rolling kept groups；
  - val per-bucket strict/hard_violation；
  - 是否将 Step 2 作为 100/200-step 正式训练默认策略；
  - 是否触发 Step 2 v2 自动 adaptive scheduler 的单独决策。
