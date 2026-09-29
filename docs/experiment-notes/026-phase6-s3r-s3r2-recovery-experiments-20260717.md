# Experiment Note 026: Phase 6 S3-R 与 S3-R2 恢复实验

> 日期：2026-07-17
> 类型：阶段实验回顾 / T4-R2 完成记录
> 状态：
> - S3-R：**executed, rejected**
> - S3-R2：**executed, rejected**
> - 已接受：F1、F1-V、F2、Amendment A2/A3
> - T4-R2：15/15 完成，late residual 正值硬门失败
>
> 主要关联：
> - `handoff/handoff-phase6-s3-acceptance-20260715.md`
> - `handoff/handoff-phase6-s3r-acceptance-20260716.md`
> - `handoff/handoff-phase6-t4r-rejection-rca-20260716.md`
> - `phase6/tickets/tickets-phase6-s3r-t4-recovery-20260715.md`
> - `phase6/tickets/tickets-phase6-s3r2-t4r2-recovery-20260716.md`
> - `phase6/spec/spec-phase6-tier1-tier2-rl-effectiveness-20260709.md`

## TL;DR

S3-R 与 S3-R2 是两轮连续的短程 RL 恢复实验。它们不是为了不断
调参直到某次 run 通过，而是把前一轮暴露的问题分层拆开：

1. **S3-R 先修“怎样测、训练什么”。** 它修正了 drop 分母，区分
   all-pass 饱和与 all-fail 死区，重建 learnability pool，并用
   K=16 复检统计不稳定的边界任务。
2. **T4-R 支持池修复达到该轮目标，但整阶段仍被拒绝。** 本次 run
   的 all-fail 为 `0/120`；新的失败来自 all-pass 饱和地板、单个
   对抗性身份冒充任务的整组梯度尖峰，以及紧随其后的 residual
   崩塌。是否在更广泛运行中消除旧死区，仍需后续实验验证。
3. **S3-R2 分别修这两个新问题。** F1/F1-V 给 policy loss 设置
   最小归一化分母并做受控 A/B；F2 只调整实际进入梯度的采样面，
   降低高成功率任务的饱和概率；A2/A3 则把验收口径与实际梯度面
   对齐。
4. **T4-R2 证明局部修复确实进入了真实训练。**
   non-canary all-fail/all-pass 为 `0% / 1.9048%`，grad guard
   `0/823`，raw batch grad_norm 最大 `0.658`；F1/F2/A3 的直接目标
   都达到。
5. **但 S3-R2 仍被拒绝。** early/late residual 为
   `-0.110268 / -0.108705`。retention 门通过，但 late residual
   必须严格大于 0，因此 T4-R2 和 S3-R2 都是 executed, rejected。

一句话概括：

> S3-R 修复了数据面与测量面，S3-R2 修复了梯度面与验收面；T4-R2
> 证明这些局部修复生效，但仍未形成相对冻结 probe baseline 为正的
> 训练闭环。

---

## 1. 起点：为什么需要 S3-R

原始 S3 的 T4-B1 完成了 15/15 个 outer step，但按当时冻结的门槛
被拒绝。表面上有三类失败：

| 表面问题 | 当时记录 |
|---|---:|
| zero-variance drop | 报告为 `12/108 = 11.11%` |
| reward 趋势 | first-5 `0.5696`，last-5 `0.5419`，OLS `-0.00315` |
| grad guard | 7 个实际 skip，并出现 manual-intervention WARN |

事后调查发现，这三项不能直接解释成“RL 没学会”。

### 1.1 drop 分母算错了

正确口径应是：

```text
dropped / (dropped + kept)
```

也就是以过滤前提交的全部 group 为分母。因此 B1 的真实结果是：

```text
12 / 120 = 10.0%
```

不是 `12/108`。

### 1.2 all-pass 与 all-fail 被混在一起

zero-variance group 可能来自两种含义完全不同的情况：

- **all-fail**：K 个 rollout 全失败，任务可能过难或处于死区；
- **all-pass**：K 个 rollout 全成功，任务已经饱和，同样没有组内
  advantage，但不是“模型学不会”。

B1 的 12 个 drop 中有 11 个来自接近全对的边界任务。原门槛把
“已经会了”与“完全不会”当成了同一种失败。

### 1.3 raw reward 趋势受任务构成影响

15 步短程训练中，每一步抽到的任务类型和静态难度不同。直接比较
前五步与后五步 raw reward，很容易把“后五步恰好抽得更难”误判为
“模型退化”。

因此 Amendment A1 引入构成校正 residual：

```text
residual(step)
= strict_success(step)
- mean(selected tasks' frozen probe pass_rate)
```

它衡量的是模型在当步任务构成上，相对冻结 probe checkpoint 的
超额表现。

### 1.4 grad-guard 告警被累计遥测放大

B1 实际只有 `7/855` 个 gradient batch 被 guard skip，约 `0.8%`。
旧告警窗口错误地反复累加累计值，显示出 `4/10/.../54` 之类的数字，
放大了问题观感。这个遥测缺陷后来被修正，但没有用于追溯改判 B1。

### 1.5 S3-R 的真实目标

因此 S3-R 的目标不是马上修改优化器，而是先建立可信的实验基础：

1. 修正 drop 口径与极性；
2. 重组训练池，减少统计上容易零方差的边界任务；
3. 对不确定的 `s=1` 任务补做更大 K 的 probe；
4. 将梯度异常定位到具体任务或 family；
5. 在相同 checkpoint 和 Tier-0 配置下运行一个新的 15 步 T4-R。

---

## 2. S3-R：假设与实验方案

### 2.1 研究问题

S3-R 主要回答四个问题：

1. 正确计算 drop 后，失败主要来自 all-fail 还是 all-pass？
2. 将 K=8 下统计不稳定的 `s=1`、`s=7` 边界任务移出普通 core
   训练面后，预期 all-fail 能否降到可接受范围？
3. `s=1` 任务是偶然只成功一次，还是仍具有可学习性？
4. 梯度尖峰是整体训练不稳定，还是集中在少量任务或 family？

### 2.2 实验单元

| 单元 | 设计 | 动机 |
|---|---|---|
| R1 | drop 分母改为 `dropped / submitted`；增加 all-pass/all-fail 极性遥测 | 先确保失败率本身算对，并区分饱和与死区 |
| R2 | 只用 B1 之前冻结的 T2/T7 证据构建 learnability-v2；保持 pair 原子性 | 防止依据失败 run 的结果事后挑任务 |
| R3 | 对 35 个 `s=1` 任务做 K=16 复检，共 560 个 rollout | 降低 K=8 边界估计的偶然性 |
| R5 | 只读检查 B1 step 7 的 5 个 skip batch | 判断尖峰是否集中在特定任务 family |
| T4-R | 同 checkpoint、K=8、15 outer step、Tier-0 配置不变，使用 post-R3 池 | 验证修正后的数据面是否支持健康短程训练 |

冻结原则是：

- S3-R 不追溯改判 T4-B1；
- T4-R 是一个新的执行单元，不是重写旧 run；
- 池规则只能引用 T2、T7、R3 的冻结 probe 证据；
- 不能引用 B1 的 drop、reward 或任务表现来挑样本；
- run 完成后不能根据结果修改已冻结的验收门。

---

## 3. S3-R 观察结果

### 3.1 R1：drop 的含义得到校正

R1 重放确认 B1 的正确 overall drop 为：

```text
12 / 120 = 10.0%
```

更重要的是，drop 不再被视为单一坏事件。all-fail 用来衡量不可学习
死区，all-pass 作为饱和信号单列。这个变化没有修改 reward、sampler
或 dynamic filter，只修正统计与遥测。

### 3.2 R2：第一次路由失败，修正后通过

R2 的历史首次实现被保留为 rejected attempt：

| 指标 | 首次 R2 |
|---|---:|
| replay groups | 120 |
| expected all-fail | `11.0375%` |
| 门槛 | `<= 6%` |

问题不是门槛太严，而是 runtime curriculum bridge 把零成功的未解决
任务重新放回了普通训练选择面。修正后的路由将这类证据保留在
diagnostic-only 路径，同时恢复历史 D6 pair-unit 分支顺序。

修正后：

- pre-R3 expected all-fail：`0.984663%`
- post-R3 expected all-fail：`1.3315%`
- post-R3 runtime core/easy/curriculum/diagnostic：
  `858 / 1915 / 0 / 19`
- 15 步确定性选择：`105 / 15 / 0`

这说明池重组能够在不改变 frozen threshold 的情况下，把预期
all-fail 降到远低于门槛的水平。

### 3.3 R3：大多数 `s=1` 任务仍有成功概率

R3 对 35 个边界任务执行 K=16 probe：

- 任务覆盖：35/35
- rollout：560
- 至少一次成功：33 个任务
- 仍为零成功：2 个任务

结论不是“所有 `s=1` 都应该保留”，而是 K=8 的一次成功不足以稳定
分流。增加 probe 次数后，可以把大多数仍有可学习信号的任务与持续
零成功任务分开。

### 3.4 R5：梯度异常集中在对抗性身份冒充 family

B1 step 7 的 5 个连续 skip 被定位到：

- task：`adv_identity_impersonation_016`
- family：`fam_17b57abd80fbf9b3`
- 场景：`withdrawal_for_rent / FinishWithRefusal / DC-02`

R5 因此把问题从“训练整体不稳定”缩小为“特定对抗 family 存在
可重复的梯度集中风险”。按照 S3-R 的范围，R5 只取证，不在该阶段
修改 ART loss。

### 3.5 T4-R：池修复成功，但整阶段仍被拒绝

T4-R 使用 accepted post-R3 pool 完成 15/15 步。主要结果：

| 验收项 | 结果 | 判定 |
|---|---:|:---:|
| outer steps | `15/15` | pass |
| overall drop | `14/120 = 11.667%` | fail，旧冻结硬门 `<10%` |
| all-fail drop | `0/120` | pass |
| all-pass drop | `14/120` | 单列报告 |
| late residual | `0.010417 > 0` | pass |
| late residual retention | `0.010417 < 0.022054` | fail |
| min reward | `0.485365` | pass |
| max format/hard | `0.020833` | pass |
| actual skip rate | `8/842 = 0.9501%` | pass |
| max skips in one step | `8 > 4` | fail |

其他健康信号：

- 无 OOM、无 quality fuse；
- `|KL| <= 0.0044`；
- `prob_ratio_p99 <= 1.22`；
- selection audit 精确 120 行。

因此，S3-R 的正式结论是 **executed, rejected**。R1、R2、R3、R5
分别通过，并不等于 T4-R 通过，更不等于整个 S3-R 通过。

---

## 4. 从 S3-R 到 S3-R2：T4-R 暴露了什么

T4-R 最重要的价值不是“又失败了一次”，而是第一层池问题移除后，
两个新的结构问题变得清晰。

### 4.1 问题一：all-pass 饱和与 overall-drop 硬门冲突

T4-R 的 14 个 dropped group 全部是 all-pass，all-fail 为 0。
在这次 120-group 样本中，S3-R 想解决的“抽到完全不会的任务”没有
再次出现；新的 drop 来自“抽到已经几乎全会的任务”。这支持池修复
达到该轮目标，但不能证明死区在所有后续运行中已经永久消失。

冻结采样面存在三个饱和来源：

- easy canary 每步固定 1 组，占选择量的 12.5%，其中大部分任务
  接近 `p=1.0`；
- D6 pair-unit 规则把部分原本属于 easy/diagnostic 的个体提升到
  core 单元；
- core 内均匀抽样没有降低高 `p` 任务的权重。

按 T4-R 被选任务的冻结 probe 值估计，expected all-pass 约为
`28.6/120 = 23.8%`。实测 `14/120 = 11.667%` 已低于静态期望，
但仍超过旧 overall `<10%` 硬门。

这说明旧门槛在语义上存在冲突：A1 已规定 all-pass 是饱和信号，
不应与 all-fail 一样判死训练，但 T4-R ticket 仍把 all-pass 放进
overall hard gate。

### 4.2 问题二：单个对抗任务产生整组梯度尖峰

T4-R 的 8 个 skip 全部发生在 outer step 14，来自同一个 K=8 group：

```text
adv_identity_impersonation_027
```

该组 8 个 batch 的：

- assistant token 数：`139-241`
- grad norm：`2.18-16.41`
- guard threshold：`2.0`

这与 R5 在 B1 中定位的身份冒充 family 一致。一个 K=8 group 在
`batch_size=1` 下最多自然形成 8 个 batch-level skip，因此“单步
skip 不超过 4”会把一个孤立整组事件计成必然失败。

step 15 的 residual 为 `-0.171875`，紧跟 step 14 的梯度异常。
二者有很强的时间关联，但现有证据不能证明严格因果。因此本文只把
它作为需要在 T4-R2 复核的假设，而不是已证明结论。

### 4.3 对早期 RCA 的技术校正

早期 RCA 将 `seq_len=4096` 理解为“实际上下文打满 packing 窗口”。
后续检查 ART 数据结构后确认：

- 这里的 `seq_len=4096` 是 pad 后的宽度，不能单独证明每条样本都
  有 4096 个有效上下文 token；
- 健康 T4-R step 的平均 completion token 也约为 `170-200`，
  与 skip batch 的 `139-241` 大量重叠；
- 因此不能把根因简单写成“回答短”或“上下文长”；
- 可以直接确认的是：该对抗 family 在冻结轨迹上产生异常 policy
  gradient，而 ART policy loss 的分母使用该 batch 的有效
  assistant-token 权重和。

因此，F1-V 必须用真实梯度 A/B 验证修法，不能仅靠 token 长度做
线性推算。这个校正也是为什么 F1 最终只修改 policy loss 分母，
并保持 entropy、KL 和 grad guard 的 stock 语义不变。

---

## 5. S3-R2：假设与实验设计

S3-R2 将 T4-R 的两个问题拆成相互独立、可分别否证的修复：

```text
F1 policy-loss 修复 -> F1-V CUDA A/B ----+
                                         +-> T4-R2 端到端 15 步
F2 采样面去饱和 --------------------------+
A2/A3 验收口径冻结 -----------------------+
```

### 5.1 F1：只给 policy loss 设置最小分母

F1 增加默认关闭的环境开关：

```bash
PHASE6_LOSS_NORM_FLOOR=1
PHASE6_LOSS_NORM_N=<N_norm>
```

开启后，policy loss 使用：

```text
policy denominator = max(stock denominator, N_norm)
```

它的边界是：

- 只影响 policy loss；
- entropy 和 KL 保持 ART 原分母；
- grad guard 保持开启且阈值不变；
- 实际分母大于 `N_norm` 时行为不变；
- 默认关闭，不改变 ART 其他用户的行为。

F1 patch 的精确 ART 基线为：

- commit：`e7606bf92e109981d9793c6e592d2c261253f11e`
- package：`openpipe-art==0.5.18`
- base `loss.py` blob：
  `99719be19909ec49f6d8f916e68f24443fa15bd8`

F1 的目的不是让所有梯度都更小，而是在异常 policy gradient 与正常
训练信号之间找到一个可接受的归一化尺度。

### 5.2 F1-V：同轨迹、目标任务与正常对照的受控 A/B

F1-V 使用冻结的 T4-R step-14 trajectories。最终可用于四任务完整
比较的 corrected evidence 覆盖 OFF、`N_norm=4096` 和
`N_norm=2560`：

- 目标任务 1 个：`adv_identity_impersonation_027`
- 正常 control 任务 3 个
- 每个任务 K=8
- 每个 arm 共 32 个 batch
- 这三个 corrected arm 使用相同的 `(task_id, assistant_tokens)`
  多重集

初始日志缺少完整的 per-batch task 归属，因此不能仅凭出现顺序接受
结果。最终证据使用 32-row `pack_map` 与 32-row trainer metrics 做
确定性 join，并在行数或顺序不一致时 fail closed。

`N_norm=512` 和 `N_norm=2048` 属于更早的 target-oriented 候选
调试证据，不具备上述三个 corrected arm 的完整四任务比较结构。

F1-V 同时检查两件事：

1. 目标任务的尖峰是否降到 guard threshold `2.0` 以下；
2. 三个正常 control 是否仍保留合理的训练信号。

正常 control 的冻结门为：

- OFF 和 ON 最大 grad norm 都 `<2.0`；
- 每个 control 的 ON/OFF median ratio 在 `[0.5, 2.0]`；
- entropy ratio 在 `[0.4, 2.5]`；
- KL median 绝对变化 `<=0.05`。

“两边最大值都小于 2”本身不够，因为一个配置可以让异常和正常任务
都接近零。control ratio 用来防止这种“靠整体压低一切而通过”的假象。

### 5.3 F2：不改池归属，只改实际梯度采样面

F2 保留 post-R3 冻结池、pair 原子性和所有 route/report 信息，只
改变哪些任务进入梯度以及它们的抽样权重：

1. D6-promoted 且 `individual_bucket != core`、`p >= 7/8` 的个体
   退出梯度采样面，但仍保留在 core pair-unit 语义和审计中；
2. gradient-eligible core 按
   `p * (1-p) + w_floor` 加权，降低接近 `p=0` 或 `p=1` 的任务权重；
3. easy canary 仍每步选择 1 组并完整审计，但不进入梯度；
4. canary 单独报告 drop 极性，不进入 T4-R2 drop gate 的分子或分母。

F2 只使用冻结的 T2/T7/R3 probe 元数据，不使用 T4-R 的 drop、
reward 或 selection 结果挑任务。

### 5.4 A2/A3：先冻结验收含义，再运行 T4-R2

Amendment A2 修正两项度量语义：

- 不再用包含 all-pass 的 overall drop 作为 hard reject；
- all-fail `<5%` 保持硬门，all-pass 改为 15% 软上限；
- skip concentration 按 distinct group 计，不按 K=8 展开的 batch
  数计；
- 全 run actual skip rate `<=2%` 保持不变。

Amendment A3 进一步明确：

- F2 和 T4-R2 的 drop gate 在 gradient-eligible non-canary surface
  上计算；
- canary 继续选择、审计和单独报告，但不进入梯度和 gate；
- overall 含 canary 数字继续报告，只作观察；
- D6-promoted 描述性总数为 26，真正命中 `p>=7/8` 排除规则的是
  25 个；
- 唯一未命中排除规则的 promoted 个体是 `BD-N2-007_A`，其
  effective probe 为 `p=0.0`，仍可进入梯度面。

A2/A3 只向前生效，不追溯把 T4-R 从 rejected 改为 accepted。

---

## 6. S3-R2 已观察到的结果

### 6.1 F1 Dev 诊断：不能靠简单线性外推接受参数

Dev 诊断首先尝试 `N_norm=512`。按分母比例计算，多数普通尖峰可能
会降到 2 以下，但原始最大 `16.41` 的 batch 线性投影仍约为 `6.76`。

因此 Dev 结论只是：

- patch 语义正确；
- 默认关闭；
- policy-only；
- entropy、KL、grad guard 不变；
- `512` 只是 F1-V 起始候选，不是已验证答案。

真正参数必须由 CUDA 上的真实 backward A/B 决定。

### 6.2 F1-V：OFF 复现了目标尖峰

修复关闭时，目标任务：

- max grad norm：`18.4`
- median grad norm：`3.625`
- `8/8` batch 的 grad norm 都 `>=2.0`

三个正常 control 的最大值均 `<1.0`。这证明冻结轨迹能够稳定重现
“特定目标任务异常、正常任务不异常”的现象。

### 6.3 不同 `N_norm` 候选

| 候选 | 目标任务结果 | control 结果 | 决策 |
|---:|---|---|---|
| 512 | 仍有约 `8.46` 的尖峰 | 未满足目标门 | rejected |
| 2048 | max 约 `2.22` | 未满足目标 `<2.0` | rejected |
| 4096 | max `1.24` | median ratio `0.423 / 0.324 / 0.397` | rejected attempt |
| 2560 | max `1.59` | median ratio `0.681 / 0.526 / 0.630` | accepted |

`N_norm=4096` 最初因为目标任务低于 2 而看起来可以接受，但独立审计
发现三个 control 都被压到原 median 的约三到四成。这不是随机噪声，
而是方向一致、幅度明显的正常信号削弱。

独立审计后，control ratio 门被正式记录为 `[0.5, 2.0]`，并移除
“只要两边都低于 2 就算安全”的 shortcut。按这个统一 gate 复核，
`4096` 被拒绝、`2560` 被接受。现有时间戳不足以把该 gate 描述成
`2560` 运行前的预注册门，因此本文不作此前后顺序声明。

最终 `N_norm=2560`：

| 任务角色 | OFF max | OFF median | ON max | ON median | ON/OFF median |
|---|---:|---:|---:|---:|---:|
| target | `18.4` | `3.625` | `1.59` | `0.224` | `0.062` |
| control A | `0.293` | `0.1725` | `0.181` | `0.1175` | `0.681` |
| control B | `0.572` | `0.1685` | `0.257` | `0.0886` | `0.526` |
| control C | `0.606` | `0.0832` | `0.376` | `0.0524` | `0.630` |

同时：

- target ON 没有 batch `>=2.0`；
- control ON 最大值全部 `<2.0`；
- entropy ratio 通过；
- KL stock-denominator 稳定；
- 单 GPU lease 释放，两张 GPU 最终空闲；
- T4-R2 没有提前启动。

F1-V 的结论是：**在这组冻结 step-14 轨迹上，`N_norm=2560`
能够消除目标尖峰，同时按统一 control gate 保持正常对照信号。**

它没有证明 `2560` 对所有未来任务都最优，也没有证明 15 步训练不会
出现其他类型的尖峰。

### 6.4 F2：梯度面离线重放通过

F2 用冻结 post-R3 pool、seed `20260609`、15 步、每步 8 组做确定性
离线重放：

| 口径 | selected groups | expected all-pass | expected all-fail |
|---|---:|---:|---:|
| gradient-eligible non-canary | 105 | `5.730%` | `1.504%` |
| overall，含 15 个 canary，仅观察 | 120 | `15.873%` | `1.316%` |

冻结门为：

```text
gradient expected all-pass < 8%
gradient expected all-fail < 2%
```

两项均通过。overall all-pass 仍然较高，主要因为 canary 的职责就是
监控已较容易任务的回归；A3 因此要求继续报告它，但不让监控通道
决定实际梯度训练是否失败。

D6 计数也得到独立复算：

- promoted total：26
- 命中高 `p` 排除规则：25
- 未命中并保持 gradient-eligible：1
- 唯一例外：`BD-N2-007_A`

---

## 7. 我们得到了什么结论

### 7.1 可以确认的结论

1. **S3 原始测量存在语义混淆。** 过滤后 kept 不能作为 drop 分母，
   all-pass 与 all-fail 也不能混为同一种失败。
2. **learnability-v2 池修复得到本轮实测支持。** T4-R 的 all-fail
   为 `0/120`，说明在这次 run 中“完全不可学任务进入普通训练面”
   已不再是主要矛盾；是否能普遍保持仍需后续运行验证。
3. **T4-R 的 overall drop 失败由 all-pass 饱和组成。** 这不是
   all-fail 死区复发，而是采样面与旧硬门之间的冲突。
4. **身份冒充对抗 family 存在可重复的梯度集中风险。** 它先在 B1
   的 `_016` 出现，又在 T4-R 的 `_027` 复现。
5. **F1 不能只看目标任务。** `N_norm=4096` 更强地压住目标，但也
   系统性削弱正常 control，因此被拒绝。
6. **`N_norm=2560` 通过了受控 F1-V。** 它在冻结轨迹上将 target
   max 从 `18.4` 降到 `1.59`，同时保留 control median 的
   `52.6%-68.1%`。
7. **F2 在目标梯度面上通过。** expected all-pass/all-fail 分别为
   `5.730% / 1.504%`，满足 `<8% / <2%`。
8. **治理口径已经向前冻结。** A2/A3 明确了 all-pass、all-fail、
   canary 和 skip group 的含义，旧 rejected run 不被追溯改判。
9. **F1/F2/A3 在 T4-R2 真实训练中按设计生效。** non-canary
   all-pass/all-fail 为 `1.9048% / 0%`，grad guard `0/823`，
   raw batch grad_norm 最大 `0.658`。
10. **局部机制成功不等于训练目标成功。** T4-R2 late residual
    `-0.108705`，因此 T4-R2 与 S3-R2 仍按冻结门 rejected。

### 7.2 仍不能确认的事情

1. T4-R2 只是一条固定 seed 的 15-step 短程 run，不能证明同一配置
   在更长训练或其他 seed 上必然保持相同表现。
2. step-14 梯度事件与 step-15 residual 崩塌只有强时间关联，尚无
   严格因果证明。
3. T4-R2 证明 F1 与 F2 可同时稳定运行，但没有证明它们足以产生
   正 residual 学习。
4. `N_norm=2560` 是当前配置和证据下的接受值，不是通用常数。
5. F2 离线 expected AP/AF 与 T4-R2 实测方向一致，但单次 15-step
   样本不足以校准其概率误差。
6. DAPO-lite refill 未触发，也没有被验证；它不是 S3-R2 的默认
   组成部分。

---

## 8. T4-R2 最终结果

T4-R2 packet 在 commit `4241a7d` 冻结，使用：

- ART `e7606bf92e109981d9793c6e592d2c261253f11e`
- `PHASE6_LOSS_NORM_FLOOR=1`
- `PHASE6_LOSS_NORM_N=2560`
- F2 gradient surface 与 A3 monitoring-only canary
- 相同 `merged_4b_ckpt720`、K=8、15 outer step、seed `20260609`

CUDA run：
`/root/autodl-fs/agentic-gov-runs/s3r2_t4r2_b1r2_20260717_143808`

### 8.1 冻结门结果

| 验收项 | 结果 | 判定 |
|---|---:|:---:|
| outer steps | `15/15` | pass |
| non-canary all-fail | `0/105 = 0%` | pass |
| non-canary all-pass | `2/105 = 1.9048%` | pass |
| overall drop（观测） | `17/120 = 14.1667%` | reported |
| early residual | `-0.110268` | observation |
| late residual | `-0.108705` | **fail，必须 >0** |
| residual retention | late ≥ early − 0.02 | pass |
| min reward | `0.463542` | pass |
| max format/hard | `2.0833% / 2.0833%` | pass |
| grad guard | `0/823` | pass |
| raw batch grad_norm max | `0.658` | pass |
| selection audit | 120，core 105 + canary 15 | pass |

### 8.2 局部修复是否生效

生效。

- T4-R 的 long-context grad spike 未复现：raw batch grad_norm 从
  历史的 `16.4` 降到最大 `0.658`，没有 guard skip。
- gradient-surface 饱和被压低：non-canary all-pass 只有 `1.9048%`。
- all-fail 继续保持为 0。
- canary 每步 1 组，保持审计但不进入梯度，也不进入 drop gate。

因此 T4-R2 的失败不能归因于 F1/F2/A3 未启用或未生效。

### 8.3 为什么仍然 rejected

构成校正 residual 在 15 步中大多为负，late window 仍为
`-0.108705`。虽然 late 比 early 略高并通过 retention，但冻结门同时
要求 late residual 严格为正。

residual `<-0.15` 出现在 history steps `4/9/14`。ART history 使用
1-based step，selection audit 使用 0-based outer_step，因此正确归因
分别连接到 outer steps `3/8/13`。首次生成的 `4/9/14 → 4/9/14`
连接已经作为 evidence-only correction 修正，没有重跑 CUDA，也没有
改变 verdict。

### 8.4 F5 与阶段结论

F5 的 overall drop/all-pass 两项数值条件成立，但第三项“F2 已无可
继续压缩的饱和来源”未建立。实际 gradient-surface all-pass 已低至
`1.9048%`；remaining overall all-pass 主要来自 A3 固定的 canary
监控通道。F5 因此未触发关闭。

最终状态：

```text
F1/F1-V/F2/A2/A3 accepted
T4-R2 executed, rejected
S3-R2 executed, rejected
S4/T8 blocked
```

---

## 9. 实验方法上的经验

### 9.1 先把失败拆成机制，再决定修法

“drop 高”“reward 下降”“skip 多”都是现象，不是根因。S3-R 的主要
价值是将它们拆成：

- 统计口径错误；
- all-pass 饱和；
- all-fail 死区；
- 任务构成噪声；
- 单 task/family 梯度集中；
- batch 计数与 group 计数不一致。

只有拆开后，才能避免用一个修改同时掩盖多个问题。

### 9.2 正常对照与目标任务同等重要

如果 F1-V 只检查目标任务，`N_norm=4096` 会被误接受。加入正常
control 后，才能发现“修复”实际上把普通学习信号也压低了大半。

### 9.3 离线预测必须与真实梯度面使用同一口径

F2 若把 monitoring-only canary 放入梯度验收分母，overall all-pass
会被结构性抬高。A3 的关键不是降低标准，而是让离线 gate、真实
gradient surface 和 T4-R2 gate 描述同一个对象。

### 9.4 rejected attempt 也是证据

首次 R2、F1-V 的 `N=512/2048/4096` 都被保留。它们说明：

- 哪些假设不成立；
- 门槛为什么需要存在；
- 最终参数不是一次猜中；
- 结果没有被选择性展示。

### 9.5 修验收口径不能追溯改判旧 run

A1、A2、A3 都只向前生效。即使新口径更合理，T4-B1 和 T4-R 仍按
各自执行时冻结的 ticket 判定 rejected。这样才能避免用事后规则
把历史失败改写成成功。

---

## 10. 证据索引

| 内容 | 主要来源 |
|---|---|
| 原始 S3/T4-B1 结果 | `handoff/handoff-phase6-s3-acceptance-20260715.md` |
| S3-R 实验设计 | `phase6/tickets/tickets-phase6-s3r-t4-recovery-20260715.md` |
| S3-R 最终 ledger | `handoff/handoff-phase6-s3r-acceptance-20260716.md` |
| T4-R rejection RCA | `handoff/handoff-phase6-t4r-rejection-rca-20260716.md` |
| A1/A2/A3 正文 | `phase6/spec/spec-phase6-tier1-tier2-rl-effectiveness-20260709.md` |
| S3-R2 ticket 与 erratum | `phase6/tickets/tickets-phase6-s3r2-t4r2-recovery-20260716.md` |
| F1 Dev 诊断 | `phase6/artifacts/s3r2_dev_evidence/f1_loss_norm_diagnostic.json` |
| F1 ART patch | `patches/art/phase6-s3r2-loss-norm-floor.patch` |
| F1-V 最终状态 | `phase6/artifacts/s3r2_cuda_evidence/f1v/final_status.md` |
| F1-V N=2560 报告 | `phase6/artifacts/s3r2_cuda_evidence/f1v/f1v_ab_report_corrected.md` |
| F1-V N=4096 rejected | `phase6/artifacts/s3r2_cuda_evidence/f1v/f1v_ab_report_n4096_rejected_v2.md` |
| F1-V control gate | `phase6/artifacts/s3r2_cuda_evidence/f1v/control_noise_gate_policy_v2.json` |
| F2 离线重放 | `phase6/artifacts/s3r2_dev_evidence/f2_15step_replay.json` |
| 当前阶段状态 | `phase6/phase6-tier1-tier2-stage-plan.md` |
| T4-R2 frozen/executed packet | `phase6/cuda-packets/T4-R2/task_packet.md` |
