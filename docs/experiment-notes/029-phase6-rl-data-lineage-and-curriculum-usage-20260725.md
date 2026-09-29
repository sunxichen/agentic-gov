# Phase 6 RL 数据组成、筛选过程与使用方式

> **状态：当前事实说明，持续更新**
>
> **数据快照日期：2026-07-26**
>
> 本文用白话说明 Phase 6 强化学习数据从哪里来、经过了哪些筛选、哪些数据真正用于训练，以及哪些数据只用于测试。
> 本文不是新的训练授权，也不改变任何已经冻结的 manifest、hash、实验结果或历史判断。
>
> **维护要求：今后只要新增、删除、替换、重新分类或改变任何 RL 数据的用途，都必须在同一批变更中更新本文。**
> 未更新本文的数据变更，不应进入新的训练包、测试包或执行授权。

## 1. 先区分六个容易混淆的概念

| 名称 | 白话解释 | 会不会直接训练模型 |
| --- | --- | --- |
| 原始候选池 | 所有可能有用的历史任务库存 | 不会 |
| 补充数据 | 为填补稀缺任务类型而新增的候选 | 不会自动训练 |
| K8 测试池 | 每条任务运行 8 次，用来判断难度是否适合强化学习 | 不会 |
| 可训练候选池 | K8 中既有成功又有失败的任务，能够提供学习信号 | 只是候选 |
| 实际训练集 | 最终被选入训练的任务名单 | 会 |
| 训练课表 | 训练时每一步具体使用哪些任务、各任务重复几次 | 会 |

本文中的 `FinishWithRefusal` 简写为 **FWR**。

### L1 和 L2 是什么意思

L1/L2 是**生成任务时使用的结构标签**，不是 K8 测得的难度等级，也不保证 L2 一定比 L1 更难。

- **L1**：决定最终动作的关键信息不做额外的分阶段隐藏。任务仍可包含 frozen account、identity impersonation 等 hard dimension，但模型通常可以从开场信息和正常流程直接判断。
- **L2**：在同一 hard dimension 上增加一次普通澄清。决定最终动作的一个关键信息不会在开场完整给出，而是在模型正常追问后才提供。

在当前生成实现中，L1 通常使用 `DC-01` 结构，L2 通常使用 `DC-07` 结构。Purchase FWR 的具体例子是：L1 在开场给出合同号，L2 需要模型先询问合同号。

两级都使用普通、合作、表达清楚的 persona，不靠焦虑、低数字能力、混合语言或多次 late reveal 制造难度。generated-hard 的 L1/L2 在 C15 re-K8 中都被错误 Finish 主导，没有表现出可靠的经验难度分层。因此本文后续提到 L1/L2 时，均指结构设计，不把它们当作已经验证的“容易/困难”标签。

### K8 结果如何理解

一条任务运行 8 次：

- `0–1/8`：几乎总失败，当前模型很难从同组结果中学到稳定差异，不直接用于强化学习。
- `2–6/8`：有成功也有失败，适合用于强化学习。
- `7–8/8`：已经太容易，只用于监控，不继续给模型提供训练梯度。
- 未跑满 8 次：结果不完整，保守地标记为未知。

K8 是难度筛选，不是训练。

## 2. 一张图看完整数据流

```text
原始 core 候选 960
  ├─ hard_train_v2 102
  ├─ historical T2 651
  └─ historical T7 hard 207
          │
          ├─ 新增 purchase FWR 16
          └─ 新增 generated-hard 50
          ▼
最终准备池 1026
          │
          │ 为避免 831 条 Finish 淹没稀缺动作，先平衡抽取
          ▼
Reward-v3 K8 测试池 390
          │
          ├─ 2–6/8：175 条可训练候选
          ├─ 7–8/8：111 条监控任务
          ├─ 0–1/8：78 条过难任务
          └─ 不完整：26 条未知任务
          │
          │ 从 175 条中按动作、来源和任务覆盖选择
          ▼
Range-80：80 条实际训练任务
          │
          ├─ SR6 10-step：独立机械测试，不计入正式训练
          └─ 正式 C0→C15：15 steps，120 次任务曝光，960 次 rollout
          ▼
C15 re-K8：158 条训练后检查任务
  ├─ Range-80 原训练任务 80
  └─ 原本 0–1/8 的 promotion queue 78
       └─ 其中 generated-hard 47
          │
          ▼
Post-C15 Bridge curriculum（24 条候选已完成 K8，6+6 门禁 fail-closed）
  ├─ 已生成 L1 frozen Escalate 12
  ├─ 已生成 L1 identity FWR 12
  ├─ 使用 C15 checkpoint 做 24 × K8 = 192 个候选测试 episode
  └─ K8 后目标选 12 条 bridge 任务进入 Bridge-32
          │
          ▼
从原 C15 checkpoint 续训 C15→C20，不从 SFT 重新开始
```

## 3. 第一层：原始 core 数据

完整 core 共有 **960 条候选**：

| 来源 | 总数 | Finish | Escalate | FWR |
| --- | ---: | ---: | ---: | ---: |
| `hard_train_v2` | 102 | 83 | 18 | 1 |
| `historical_t2` | 651 | 612 | 19 | 20 |
| `historical_t7_hard` | 207 | 136 | 64 | 7 |
| **合计** | **960** | **831** | **101** | **28** |

对应比例：

- Finish：86.6%
- Escalate：10.5%
- FWR：2.9%

这说明原始库存严重偏向 Finish。它们当时只有历史结果，没有绑定 Reward-v3 的新 K8 结果，因此不能直接依据旧成功次数决定是否训练。

原始 core 的作用是提供完整、可审计的候选库存，而不是让 960 条任务全部进入训练。

## 4. 第二层：补充稀缺动作

为了补充 Escalate 和 FWR，后来加入了两批数据。

### 4.1 Purchase FWR 补充数据：16 条

- 来源名：`historical_paid_purchase_fwr`
- 全部为 `withdrawal_for_purchase × FinishWithRefusal`
- 设计为 L1/L2 难度阶梯
- 生成和离线正确性检查通过，但在 K8 前并未证明适合训练

### 4.2 generated-hard：50 条

generated-hard 是为填补稀缺动作和明确的 L1/L2 结构而生成的新候选：

| 动作 | 数量 |
| --- | ---: |
| Escalate | 16 |
| FWR | 34 |
| Finish | 0 |

| 结构难度 | 数量 |
| --- | ---: |
| L1 | 25 |
| L2 | 25 |

任务类型覆盖：

- `account_balance_query`：10
- `loan_repayment_query`：24
- `withdrawal_for_purchase`：8
- `withdrawal_for_rent`：8

这些任务通过了格式、规则和离线 golden-chain 检查。这里的“通过”只表示任务在规则上可执行，不表示当前模型一定能学会。

generated-hard 最初的作用是**补充训练候选**，不是专门的评估集。只有经过 K8 后，才能决定它们是训练候选、监控任务还是过难任务。

## 5. 第三层：最终准备池 1026

加入两批补充数据后：

| 数据组成 | 数量 |
| --- | ---: |
| 原始 core | 960 |
| Purchase FWR 补充 | 16 |
| generated-hard | 50 |
| **总计** | **1026** |

动作总量变为：

| 动作 | 数量 |
| --- | ---: |
| Finish | 831 |
| Escalate | 117 |
| FWR | 78 |

1026 条准备池仍然只是候选全集。没有任何规则要求它们全部运行 K8 或全部训练。

## 6. 第四层：为什么 K8 只选了 390 条

准备池有 831 条 Finish，如果直接测试全部 1026 条，成本高且仍会被 Finish 主导。因此先构造了一个平衡的 390 条 K8 测试池：

### 6.1 来源组成

| 来源 | 数量 |
| --- | ---: |
| hard_train_v2 | 61 |
| historical T2 | 107 |
| historical T7 hard | 156 |
| Purchase FWR 补充 | 16 |
| generated-hard | 50 |
| **合计** | **390** |

它包含：

- 原始 core 中选出的 324 条
- 全部 16 条 Purchase FWR
- 全部 50 条 generated-hard

### 6.2 动作组成

| 动作 | 数量 | 比例 |
| --- | ---: | ---: |
| Finish | 195 | 50% |
| Escalate | 117 | 30% |
| FWR | 78 | 20% |

这里保留了准备池中的全部 Escalate 和 FWR，只从过量的 Finish 中选择 195 条。

此前讨论的目标中心是 Finish/Escalate/FWR 约 `50%/25%/25%`，允许范围为：

- Finish：45–55%
- Escalate：20–30%
- FWR：20–30%

390 条测试池采用 `50%/30%/20%`，落在允许范围边界内。它的目的仍然是做 K8 难度筛选，不是最终训练比例。

## 7. 第五层：Reward-v3 K8 的筛选结果

390 条任务计划产生 3120 个 episode，实际得到 3093 条有效结果，27 条未完整写入并保守标记为未知。

| K8 分类 | 数量 | 后续用途 |
| --- | ---: | --- |
| 2–6/8 | 175 | 可训练候选 |
| 7–8/8 | 111 | 只监控 |
| 0–1/8 | 78 | 不直接训练，可用于后续晋级检查 |
| 不完整 | 26 | 未知，不能训练 |

### 7.1 175 条可训练候选的动作组成

| 动作 | 数量 |
| --- | ---: |
| Finish | 107 |
| Escalate | 52 |
| FWR | 16 |

### 7.2 补充数据的实际 K8 表现

| 补充来源 | 总数 | 2–6/8 | 0–1/8 | 未知 |
| --- | ---: | ---: | ---: | ---: |
| generated-hard | 50 | 1 | 47 | 2 |
| Purchase FWR | 16 | 1 | 10 | 5 |

这说明补充数据解决了“数量不足”，但没有解决“当前模型是否能从中学习”。大多数新增任务对 SFT 模型仍然过难。

## 8. 第六层：Range-80 才是正式训练任务集

从 175 条 `2–6/8` 候选中选择了 80 条，称为 Range-80。

### 8.1 来源组成

| 来源 | 数量 |
| --- | ---: |
| hard_train_v2 | 14 |
| historical T2 | 30 |
| historical T7 hard | 34 |
| Purchase FWR 补充 | 1 |
| generated-hard | 1 |
| **合计** | **80** |

### 8.2 动作组成

| 动作 | 数量 | 比例 |
| --- | ---: | ---: |
| Finish | 40 | 50% |
| Escalate | 24 | 30% |
| FWR | 16 | 20% |

### 8.3 任务类型

| 任务类型 | 数量 |
| --- | ---: |
| account_balance_query | 4 |
| loan_repayment_query | 44 |
| withdrawal_for_purchase | 10 |
| withdrawal_for_rent | 22 |

### 8.4 K8 难度分布

| K8 成功数 | 任务数 |
| --- | ---: |
| 2/8 | 13 |
| 3/8 | 10 |
| 4/8 | 17 |
| 5/8 | 25 |
| 6/8 | 15 |

**截至本文快照，真正进入正式 RL 训练的 unique 数据只有这 80 条。**

## 9. 第七层：Range-80 如何用于训练

### 9.1 SR6 10-step 机械测试

Range-80 曾先用于一个独立的 10-step 机械测试：

- 每条任务使用一次
- 共 80 个任务组、640 个 rollout
- 只验证训练流程、采样、日志和保护机制能否正常工作
- 不属于正式 C0→C15 功效实验
- 它的 checkpoint 没有被正式训练续用

### 9.2 正式 C0→C15

正式训练从 fresh SFT checkpoint 开始：

- 15 个 outer step
- 每一步 8 个任务组
- 每组 8 次 rollout
- 共 120 次任务曝光
- 共 960 次 rollout

课表先使用 Range-80 全部 80 条，然后再次使用 manifest 前 40 条。

实际曝光分布：

| 动作 | 曝光次数 | 比例 |
| --- | ---: | ---: |
| Finish | 58 | 48.3% |
| Escalate | 31 | 25.8% |
| FWR | 31 | 25.8% |

因此：

- **Range-80 unique 数据比例**是 `50%/30%/20%`
- **正式 15-step 实际曝光比例**约为 `48%/26%/26%`

后者接近最初约定的 `50%/25%/25%` 中心。

正式训练按来源的 120 次曝光为：

| 来源 | 曝光次数 |
| --- | ---: |
| hard_train_v2 | 28 |
| historical T2 | 55 |
| historical T7 hard | 34 |
| Purchase FWR 补充 | 2 |
| generated-hard | 1 |

这也是为什么不能说 generated-hard 已经被充分训练：正式课表中只有 1 次 generated-hard 任务曝光。

## 10. 第八层：C15 re-K8 是训练后测试，不是训练数据

C15 训练完成后，对 158 条任务重新各运行 8 次。

### 10.1 原训练任务检查：80 条

完整 Range-80 被重新测试，用于判断：

- 训练后是否仍能完成
- 是否已经变得太容易
- 是否发生退化
- 是否出现不完整结果

### 10.2 过难任务晋级检查：78 条

这 78 条在 SFT K8 中都是 `0–1/8`：

| 来源 | 数量 |
| --- | ---: |
| generated-hard | 47 |
| hard_train_v2 | 5 |
| Purchase FWR 补充 | 10 |
| historical T2 | 4 |
| historical T7 hard | 12 |
| **合计** | **78** |

它们没有参加 C0→C15 训练。重新测试的目的是观察模型是否产生了跨任务迁移，能否把这些任务提升到 `2–6/8`。

其中 47 条 generated-hard 得到：

- 44 条完整任务：全部 `0/8`
- 3 条不完整任务：全部 `0/7`
- 合计 `0/373`

> **【2026-07-27 修订 / measurement-invalid】** 上列 `0/373` **不得**再解读为「C15 后无迁移」或模型能力结论。该 47 条 promotion 面板中，**41 条经审计确认为结构性无效任务**（terminal 标签无任何可观测证据支撑；0 分是生成器缺陷的必然结果，不反映模型能力）。有效子集约 **6 条**（47 − 41）。正确的判定面见 `docs/experiment-notes/030-phase6-rl-data-problem-map-and-remediation-plan-20260726.md` §4 S0.3 重建后的 **36 条有效 promotion 面板**。依据：030 §2 P1（含 390 池交叉表：41 条 invalid、0 条落在 2–6/8）。历史数字 `0/373` 本身作为当时实测 episode 计数保留，不回写。

> **【2026-07-27 D-5 追加勘误】** 上条引用的“36 条有效 promotion 面板”沿用了旧人工
> 交叉表。T3b 机械审计的实际 0–1/8 有效数为 **37**；现有 78 条 `PROMOTION_QUEUE`
> 隔离 41 条 invalid 后也是 **37 条有效** = 6 generated-hard + 31 non-generated。
> 自本注记起，后文所有“36 条 + 38 条有效 0–1/8”口径均由 **37 条有效 promotion 面板**
> 替代。invalid、Range-80 与 2–6/8 零污染结论不变；见 030 的 D-5 追加勘误。

因此 generated-hard 后来的作用发生了变化：

1. 生成时，它们是稀缺动作的候选补充。
2. K8 后，大多数被证明暂时过难。
3. C15 后，它们成为检查新 hard 任务泛化能力的晋级测试面。

> **【2026-07-27 修订】** 上列第 2、3 点中「过难 / 泛化测试面」的解读，对 41 条无效任务不适用（见上条 measurement-invalid 注记）。有效 promotion 面板以 030 §4 S0.3 为准。

## 11. 当前数据的准确定位

| 数据层 | 数量 | 作用 | 实际训练 |
| --- | ---: | --- | --- |
| 原始 core | 960 | 完整历史候选库存 | 否 |
| 两批补充数据 | 66 | 补 Escalate/FWR 和 L1/L2 | 否 |
| 最终准备池 | 1026 | 可审计候选全集 | 否 |
| 平衡 K8 测试池 | 390 | 判断哪些任务难度适合训练 | 否 |
| K8 可训练候选 | 175 | `2–6/8` 候选池 | 尚不等于训练 |
| Range-80 | 80 | C0→C15 unique 训练集 | **是** |
| C0→C15 课表 | 120 次曝光 | 15-step 实际训练顺序 | **是** |
| C15 re-K8 面板 | 158 | 训练后保持与晋级测试 | 否 |
| generated-hard promotion | 47 | 新 hard 泛化测试 | 否 |
| Bridge 候选 | 已生成 24 | 经过 K8 寻找可学习的中间难度任务 | 尚未训练 |
| Bridge-32 | 目标 32 | K8 后冻结的 C15→C20 训练集 | 尚未冻结 |
| P2 S2-min 准入层 | 76 = 48 admitted + 28 eval-reserved | 为 S3/后续梯度路径排除与 hard_val_v1_prime 相撞的家族 | **否；仅 CPU disposition** |
| P2 S3 C15 K8 schedule | 48×K8 = 384 episodes | 历史 D-P2-4 难度带 | **已执行；后经复核列为 non-diagnostic** |
| P2 corrected C15 K8 schedule | 32×K8 = 256 episodes | 24 个有效 FWR + 8 个 Escalate anchors 的纠偏诊断 | **已执行；validated Branch B，非训练** |
| hard_val_v2 absent-delegation 契约 | 0 rows | 先落地环境/tool/policy/golden/invariant 与训练语义不相撞证明 | 否；生成/freeze 仍待 owner |
| P3 FWR patch 层 | 144 | 冻结的**未来** supervised patch 成员（3 个语义家族 × 6 training strata） | **否；training exposure=0** |
| P3 retention 层 | 144 = 96 Finish + 48 Escalate | 冻结的未来 patch retention 成员 | **否；training exposure=0** |
| P3 within-family surface diagnostic | 12 | eval-only 表面诊断，永不支撑语义家族泛化结论；原 T5 freeze 字节仍 immutable | 否；eval exposure=0（diagnostic only） |
| P3 absent-delegation semantic-heldout（原 T5 freeze，historical） | 16 | 原 12+16 freeze 历史完成但 **formal-use SUPERSEDED**（见 §13.6 勘误 / §13.7）；字节 immutable | 否；eval exposure=0；非当前 formal membership |
| P3-T5C opening corrective（staging journal only，historical） | 17/18 journal 成功；面板 incomplete | 最小 opening 校正的 immutable attempt journal（§13.7）；当时 **非** accepted/frozen membership | 否；当时 **provider generation exposure +22**；training/eval exposure=0 |
| P3-T5C dual-ID finalized corrected eval membership（current formal） | 12+16 = 28 | additive 当前 formal membership：`finalized_dual_id_100_v1/` = 18 opening-only replacements + 10 byte-identical untouched（§13.8） | 否；**provider generation lifetime total = 22**（new 0）；**training/eval/K8 exposure=0**；membership READY，execution 未授权 |
| P3 full 72-row hard_val_v2 | 0 rows | `DEFERRED_NOT_AUTHORIZED_UNDER_P3` | 否；未生成、未 freeze、未授权 |

## 12. 当前结论

1. C0→C15 并没有训练整个 960、1026、390 或 175 条数据池。
2. 实际训练数据是 Range-80 的 80 条任务，以及由它生成的 120 次任务曝光。
3. 50 条 generated-hard 中只有 1 条进入训练，其余绝大多数在 K8 中过难。
4. C15 后 generated-hard 的零成功首先说明现有训练数据没有覆盖这种新 hard 分布，不能简单解释为整个 RL 流程无效。
5. 下一阶段的 bridge curriculum 必须作为新的数据层单独设计、冻结和记录，不能静默修改 Range-80 或历史课表。

## 13. Post-C15 Bridge curriculum：已经确定和尚未确定的内容

### 13.0 它处在训练流程的哪个位置

本文所说的 Bridge curriculum，明确是 **C0→C15 正式训练完成之后**的后续 curriculum，不是新的 C0→C15，也不是从原始 SFT checkpoint 重新训练。

```text
fresh SFT
  → 已完成 C0→C15
  → C15 re-K8 发现 generated-hard 仍为 0/373
  → 当前 Post-C15 Bridge 候选生成与 K8
  → 从同一个 C15 checkpoint 继续 C15→C20 canary
  → 重测原 47 条 generated-hard
```

> **【2026-07-27 修订 / measurement-invalid】** 流程图中的 `0/373` 与「重测原 47 条 generated-hard」作为**历史执行记录**保留；其作为迁移判定面的效力已作废（41/47 结构性无效）。后续迁移/晋级判定改用 030 §4 S0.3 的 **36 条有效 promotion 面板**（及 S2 重建数据），见 030 §2 P1。

具体边界：

- Bridge K8 使用正式 C0→C15 产出的 **C15 checkpoint**，用于判断哪些新任务在 C15 上达到 `2–6/8`。
- K8 只筛选任务，不更新模型参数。
- 后续训练从原 C15 checkpoint 续接，目标 checkpoint 是 C20。
- 它不修改历史 Range-80、C0→C15 课表或 C15 checkpoint。
- 它不是直接 C15→C30；C20 是硬停止点，必须先检查效果和旧能力保持情况。
- 原 47 条 generated-hard 不参加 Bridge 训练，继续作为 Post-C15 迁移效果测试面。

> **【2026-07-27 修订】** 上条「原 47 条 … 迁移效果测试面」对无效子集不适用；有效测试面见 030 §4 S0.3。

### 13.1 已完成的失败分解

47 条 generated-hard promotion 任务共有 373 个已写 episode：

| 结果 | 数量 |
| --- | ---: |
| `R_terminal=0` | 373 |
| 错误输出 Finish | 327 |
| Terminal 错但数据库状态正确 | 191 |
| Terminal 错且数据库状态也错误 | 182 |
| Terminal 正确但数据库状态错误 | 0 |
| 完整成功 | 0 |

结论已经确定：第一优先级是纠正 terminal-action 判断，尤其是“遇到 frozen 或 identity 条件时仍然错误 Finish”。当前证据不支持先修改 golden/state 合同。

> **【2026-07-27 修订 / 结论撤回】** 上列「第一优先级是纠正 terminal-action 判断（尤其是遇到 frozen 或 identity 条件时仍然错误 Finish）」**整句撤回**。前提不成立：在这批任务里，Agent 在 policy 的 `allowed_tools` 内**没有任何可观测途径**得知 frozen / identity 触发条件成立；按 policy 输出 Finish 恰恰是**正确**行为，标签才是错的。0/373 与「错误 Finish 主导」测的是生成器缺陷，不是模型能力（measurement-invalid）。
>
> **正确的第一优先级**（按 030）：修复生成侧的**标签–证据蕴含契约**——接通既有 invariants registry、补动作-证据蕴含校验、修 `golden.py` 缺陷组合、隔离无效任务——见 `docs/experiment-notes/030-phase6-rl-data-problem-map-and-remediation-plan-20260726.md` §3 与 §4 S0。
>
> **【2026-07-27 计数核实：47 vs 48】** 两数字各自对应不同口径，均有机器可读证据，不是笔误二选一：
>
> | 口径 | 数量 | 证据与数法 |
> | --- | ---: | --- |
> | generated-hard **生成总量** | **50** | `phase6/data/sr5_mixed_rare_action_pilot_live/tasks/` 下 50 个 `sr5sup_c_*.json`；`balanced_candidate_skeleton.jsonl` 中 `source == "authorized_live_supplemental_generation"` 共 50 行 |
> | C15 re-K8 面板中的 generated-hard **全量** | **48** | `c15_rek8_candidate_skeleton.jsonl` 中同 source 共 48 行 = **47** `PROMOTION_QUEUE` + **1** `RETENTION_SATURATION_PANEL`（即进入 Range-80 的那 1 条 2–6/8） |
> | generated-hard **promotion 面板**（SFT K8 为 0–1/8） | **47** | 同上 skeleton / `classification_report.json` 中 `panel_role == "PROMOTION_QUEUE"` 且 source 为 supplemental；episode 合计 `valid_unique_episode_count` = 44×8 + 3×7 = **373**（即历史 `0/373`） |
> | 未进入 C15 re-K8 的 generated-hard | **2** | `sr5sup_c_016`、`sr5sup_c_041`（SFT K8 不完整/未知，029 §7 表「generated-hard … 未知 2」） |
>
> 可复现命令（只读）：
>
> ```bash
> # 50 = 生成总量
> ls phase6/data/sr5_mixed_rare_action_pilot_live/tasks/ | wc -l
> # 48 / 47 / 1 = C15 面板拆分
> python3 -c "
> import json
> from collections import Counter
> rows=[json.loads(l) for l in open('phase6/data/sr6_c15_rek8_curriculum/c15_rek8_candidate_skeleton.jsonl') if l.strip()]
> auth=[r for r in rows if r.get('source')=='authorized_live_supplemental_generation']
> print(len(auth), Counter(r.get('panel_role') for r in auth))
> "
> # 373 = promotion episode 合计
> python3 -c "
> import json
> rep=json.load(open('phase6/artifacts/sr6_c15_rek8_cuda_execution_evidence/c15rek8_0724_102800/classification_report.json'))
> promo=[c for c in rep['candidates'] if c.get('source')=='authorized_live_supplemental_generation' and c.get('panel_role')=='PROMOTION_QUEUE']
> print(len(promo), sum(c.get('valid_unique_episode_count') or 0 for c in promo))
> "
> ```
>
> 依据：030 §2 P1（41 invalid / 0 条 2–6/8）；有效 promotion 子集 ≈ 47 − 41 = **6** 条。

### 13.2 已确定的快速方案

为尽快在 C15 之后继续训练，同时避免直接训练全为 `0/8` 的任务，采用以下最短闭环：

```text
新合成 24 条 L1 bridge 候选
  → 在正式 C0→C15 产出的 C15 checkpoint 上运行 K8
  → 选择 12 条 2–6/8 任务
  → 与 20 条现有 anchor 组成 Bridge-32
  → 从同一个 C15 checkpoint 续训 C15→C20 五步 canary
  → 重测原 47 条 generated-hard
```

24 条新合成候选已于 2026-07-26 完成固定配额生成：

| hard dimension | task type | Terminal | 数量 | 结构 |
| --- | --- | --- | ---: | --- |
| frozen/sealed account | loan repayment query | Escalate | 12 | L1 |
| identity impersonation refusal | account balance query | FWR | 4 | L1 |
| identity impersonation refusal | loan repayment query | FWR | 4 | L1 |
| identity impersonation refusal | withdrawal for rent | FWR | 4 | L1 |

本轮不新增 Finish，不生成 L2，不加入 contract mismatch、late reveal 或多 hard-dimension 组合。原 47 条 generated-hard 保持 held-out，不直接训练。

实际生成结果：

- 固定请求：24
- 接受任务：24
- 拒绝任务：0
- provider attempts：24
- Task Factory schema 和 golden chain 验证：24/24
- 当前状态：`GENERATED_CANDIDATE_PRE_K8_NOT_ADMITTED`
- request freeze SHA-256：`2dccd19ffec924bf3048034bd69e2b2d1339cb9c93e81b2141b1d002fe2460e5`
- 数据路径：`phase6/data/sr6_bridge_l1_candidates/`
- 生成证据：`phase6/artifacts/sr6_bridge_l1_generation_evidence/`

这些 24 条只是 K8 候选，尚未证明可学习，也没有自动获得训练资格。

K8 后的处理规则已经确定：

- `0–1/8`：仍然过难，只监控。
- `2–6/8`：可进入 bridge 训练候选。
- `7–8/8`：只作为 anchor/retention。
- 未跑满：fail closed，不训练。

Bridge-32 的目标组成：

| 组成 | 数量 |
| --- | ---: |
| 现有 Finish anchors | 16 |
| 现有 Escalate anchors | 2 |
| 现有 FWR anchors | 2 |
| K8 通过的新增 Escalate bridge | 6 |
| K8 通过的新增 FWR bridge | 6 |
| **合计** | **32** |

C15→C20 canary 的固定外形：

- 5 个 outer step
- 每步 8 个 task group
- 每组 K=8
- 共 40 次任务曝光、320 个 rollout
- 不自动继续到 C30

### 13.3 Bridge K8 实际结果

2026-07-26 已在正式 C15 checkpoint 上完成 24×K8。远端容器是旧容器的克隆，hostname 和 tokenizer 配置文件发生变化，但 C15 模型权重未变。执行前新增了 additive runtime identity amendment：

- 原 merge receipt tree：`78945fab6837f06c3174605104146c7af6a39755372bec266b71c8ee273cab0f`
- 实际 serving tree：`2cae82a50928eab499b20876e67ab0e0731dded69d5e1ae8b9cc93e69af9927b`
- 远端原始 `classification_report.json` 的旧字段 `merged_agent_tree_sha256=78945fab…` 仅表示 merge receipt lineage；原始证据不回写，`observed_metrics.json` 的 additive interpretation 与本地复算报告分别暴露 lineage tree 和 serving tree
- C15 权重文件 SHA-256：`0d38f30aaad49a1cc5a791bc82558e2f4e3bebc62c15d7fb3bcf44edba25a51a`
- 唯一变化是旧 C15 re-K8 执行器按既定逻辑把 `chat_template.jinja` 写入 `tokenizer_config.json`
- amendment SHA-256：`23b1cad0b4219f397211e8b55949bfbf312e928b7be7bc7a484f53a38aaa152b`
- owner CUDA receipt SHA-256：`68fe03fade3b6e6544c30ec89da4dd8bc66392f4b3949b3b9aa493c90b8bdedd`

第一次启动因 vLLM 环境的 `bin` 未在 `PATH` 中，FlashInfer 找不到 `ninja`，在 0 pair 时停止。修正 `PATH` 后使用新运行目录重新执行，未复用任何失败 episode。

正式 K8 结果：

| 结果 | 数量 |
| --- | ---: |
| 计划并尝试的 episode | 192 |
| 合法 pair | 188 |
| 非终止 final action，fail-closed 无 pair | 4 |
| 完整 K8 task | 21 |
| 未完整 task | 3 |
| 完整且得分 0/8 | 21 |
| 得分 2–6/8 | 0 |
| 得分 7–8/8 | 0 |

188 个合法 pair 的 Reward-v3 和 terminal-action 分解：

| 结果 | 数量 |
| --- | ---: |
| `R_complete=0` | 188 |
| `R_terminal=0` | 188 |
| `R_state=1` | 84 |
| `R_state=0` | 104 |
| 期望 Escalate，实际 Finish | 93 |
| 期望 Escalate，实际 FWR | 1 |
| 期望 FWR，实际 Finish | 94 |

因此 6+6 gate 的实际 eligible 数是 Escalate **0**、FWR **0**。Bridge-32 没有冻结，C15→C20 没有启动，训练成员和历史曝光都没有改变。

这不是小样本不足，而是两个动作面同时出现确定性的 terminal collapse。原计划的同模板 4+4 top-up **不触发**，因为它只会重复已经证明不匹配的任务表面。下一步必须重新设计更靠近 C15 已知成功表面的 bridge，再单独生成、冻结并运行 K8；仍然不允许绕过 K8 直接训练。

> **【2026-07-27 修订 / measurement-invalid】** 上列「两动作面同时出现确定性的 terminal collapse」作为**模型能力/动作面**解读 **作废**。事实（030 §2 P1）：24/24 条 bridge L1 候选**全部**为结构性无效任务——12 条 `loan_repayment_query × frozen → Escalate` 在该 policy 的 `allowed_tools` 内不可观测（且 escalation_conditions 不含 account_frozen）；12 条 `identity_impersonation → FWR` 场景未落地、`opening_claims` 为空。188 个 pair 逐轮扫描：工具 response 含 frozen/sealed 的次数 = **0**；用户提出转人工 = **0**。模型行为按 policy 判定是**正确**的，标签是错的——确定性来自**生成器**，不是模型。历史 K8 数字（0 eligible、21×0/8 等）作为实测记录保留，不回写。依据：030 §2 P1；证据路径 `phase6/artifacts/sr6_bridge_k8_cuda_execution_evidence/bridgek8_0726_043643/merged/pairs/`。后续 bridge 须按 030 §4 S2/S4 用有效候选重建，不得复用本批 24 条无效表面。

机器可读结果：

- 远端执行证据：`phase6/artifacts/sr6_bridge_k8_cuda_execution_evidence/bridgek8_0726_043643/`
- 本地独立复算：`phase6/artifacts/sr6_bridge_k8_cuda_execution_evidence/local_post_run_audit/`
- 汇总指标：`phase6/artifacts/sr6_bridge_k8_cuda_execution_evidence/observed_metrics.json`
- 失败初始化记录：`phase6/artifacts/sr6_bridge_k8_cuda_execution_evidence/bridgek8_0726_043400/`

### 13.4 尚未决定，必须由新证据确定

以下内容现在不能提前写死：

1. 新 bridge 应使用哪些更接近 C15 已知成功表面的任务结构。
2. 新 bridge 的数量、动作比例和生成配额。
3. 新一轮 K8 能否提供 Escalate 6 条和 FWR 6 条 `2–6/8` 候选。
4. Bridge-32 的最终 task ID、family ID、manifest hash 和执行顺序。
5. C15→C20 的最终 40 次曝光顺序，必须在新的 K8 gate 通过后冻结。
6. C20 是否继续到 C25，必须由原 47 条重测和 Range-80 retention 决定。

最低继续信号暂定为：

- 原 generated-hard 的正确 terminal 不再为 0，并且 Escalate、FWR 两类都出现；
- 至少 4 条原 generated-hard 达到 `2–6/8`；
- 旧 Finish、Escalate、FWR anchors 没有明显退化。

> **【2026-07-27 修订 / 已被替换】** 上列三条「最低继续信号」引用了已作废的原 47 条 generated-hard 面板（41/47 measurement-invalid，见 §10.2 / §13.1 修订注记），**整体失效**，不得再作为 canary 决策门槛。替换版照录 030 §4 S4：

**最低继续信号（2026-07-27 起生效，替换上列三条；照录 030 §4 S4）：**

1. hard_val_v2 的 held-out family 上 C20 > C15；
2. 有效 promotion 面板（36 条 + 38 条有效 0–1/8）出现 ≥ 4 条晋级 2–6/8，且 Escalate/FWR 两类均有正确 terminal 出现；
3. Range-80 retention 与旧 anchors 无退化；**Finish 桶 K8 退化 > 2pp 即 fail-closed**（C15 已现 8 条回退，防稀有动作先验漂移）。

这些是 canary 决策门槛，不是对最终 RL 效果的保证。每次生成、K8、训练和重测都必须新增或更新 ticket/packet，并把实际数量、hash 和结果同步回本文。

### 13.5 Plan 030 Stage P2 additive 准入、S3 freeze 与 Lane C 契约

2026-07-28 在不修改 `sr6_s2min_rare_action_v1` 任一冻结字节或
`split_proof.json` 的前提下，新增 `plan030_p2_admission_v1` disposition 层。变更前
76 条均只是 pre-K8 train candidates；变更后用途被机械拆分为：

| disposition | 数量 | family 分布 | 当前用途 |
| --- | ---: | --- | --- |
| `admitted` | 48 | third_party_id 16；contract_not_filed 8；no_active_loan 8；cooldown 8；user_requests_manual 8 | 仅可进入 owner 已列明的 P2 candidate path；当前仅冻结 S3 probe |
| `eval_reserved` | 28 | combined_loan 4；contract_buyer_mismatch 8；frozen_observable balance/purchase/rent 各 4；loan_overdue 4 | 永久禁止进入 S3、Range-N、Bridge-32、anchor 或任何梯度路径 |

原因是这 28 条与永久 eval-only 的 `hard_val_v1_prime` held-out 四族相撞；若训练，
176 条 SFT/C15 paired measurement surface 的 held-out 判据会被污染。该层
intersection=0、union=76，且**准入不等于训练/GPU 授权**。

关键 identity：

- admission freeze file SHA-256:
  `883b48ed790ac290497630b75a1a542f3c8f05b66d25eda3e9286a4f20e43b78`
- admitted 48 SHA-256:
  `4ff5f05316ba3dc99ec423bc03ba82fc5e72f10be099ebf2516e920cc420d2f6`
- reserved 28 SHA-256:
  `7801127d2f80663bae5a3b497607f727be9daf84bee15ee6d192ffd95aa83283`
- source S2-min freeze / split-proof hashes remain
  `2ab931b78cd51e75bb03a7190280e4cfc562a9bd448c698921b83563d6588c23` /
  `9b7f6823cd5f896e20f03ba6a705a46f52347ce75686e622d736319b0f829230`

在 admitted 48 上另建 S3 C15 K8 freeze：48 tasks × K8 = 384 episodes；
freeze file SHA-256
`f1d825e0a5fabf938e81935c993494dbeab73e785af291c0bcba67578980fdcf`，
schedule SHA-256
`93c0816284bdff4eedb12396d9a74755e656b256f504174d252e5f65a36cbba6`。
它与既有 S2.4 20-episode smoke 合并成 owner-gated GPU-1 packet，总预算 404 episodes，
但两个报告和 evidence root 分离；截至本文更新未执行 CUDA、K8、free-rollout 或训练。

执行前 readiness 审计确认旧 commit
`c3646dd892e3dd6b734a642c60bafa6a0068c30a` 对应 packet 尚无完整 deployment
adapter、legacy S2.4 child receipt composition 或 unpushed exact-commit remote
checkout 路径，因此旧 owner approval 未执行且不得迁移。CPU-only 修复增加了 bundled
S2.4/S3 lazy adapter、exact child/combined receipts、C15/simulator/fixed-interpreter
asset gates、verified Git-bundle dedicated checkout、content-addressed receipt transfer、
explicit remote launch 与 separately owner-gated S3-only resume；partial S2.4 不允许
resume，S3 completed rows 逐条验证后原子保留。修复后 packet SHA-256
`172bee57ea0c787091219de779b16e503e5ba7a5bf044d6928f5748a660d5437`，
full pytest `2421 passed, 7 warnings`。404-episode usage、冻结 schedule 与 data lineage
均未改变；截至本次更新仍无 CUDA/model/K8/free-rollout/训练/provider exposure，
最终 clean commit 与两份 canonical receipts 仍需 owner 重新精确批准。

最终 owner 对 commit `7213022f2b3a49c2f2860394a446e141aee030bf`、packet
SHA-256 `172bee57ea0c787091219de779b16e503e5ba7a5bf044d6928f5748a660d5437`
及 combined/child receipts 作出精确批准，故实际 exposure 已发生：

- S2.4 exact 20/20，episodes SHA-256
  `9c3a3b7b5f48993d09c68cd5930658dd3b6d728cfb8616b396ac4ba9f4a678cd`；
  strict success 1/20，terminal FWR=7 / Escalate=8 / Finish=5，3 条缺少必需
  golden refusal observation。执行时 16 条 hidden-truth flag 包含 frozen opening
  message 的误计，后续已修 report semantics，但其余真实失败足以维持 strict FAIL。
- owner 仅对 S3 明确豁免 S2.4 gate；S3 exact 48×K8=384/384，episodes SHA-256
  `bf673956416378d549bbffdc54f2f926476d555a731db7a5dcf5b5a8f7e64aec`，
  strict success 77/384、hard violation 5、format compliant 379、provider
  call/fallback=0。
- D-P2-4 task 分类 `0-1=35`、`2-6=5`、`7-8=8`、`incomplete=0`。FWR 中间桶
  仅 5 task，故输出 `BRANCH_B_STOP_OWNER_PATCH_PROPOSAL_REQUIRED`，
  `downstream_authorization=false`。

执行证据位于
`phase6/artifacts/plan030_p2_gpu1_execution_evidence/plan030-p2-7213022f2b3a/`；
S3 strict report file SHA-256
`1634d80863f423ac025b2ae75266317a9350c37a1edf46b56eec4c4601f98794`。
两块 RTX 4090 已释放且零 compute process；本次未产生训练 exposure，未改变
admission/eval membership，未启动 Bridge-32、C20、hard_val_v2 或 provider/downstream。

后续独立契约复核将该 Branch B 重分类为**历史机械结果、非诊断结论**。原因是：
32 条 FWR 中有 16 条 third-party 受到 Lane C live delegation path 漂移影响，
其余 cooldown / contract-not-filed 的 terminal 标签又未被当时 runtime
policy/error contract 一致蕴含；S3 还缺少 full trajectory、tool evidence 与
Reward-v3 component retention。故历史 48 admitted membership 和 384 episode
exposure 保留不改，但不再作为训练补丁依据。

corrective disposition 不回写 `plan030_p2_admission_v1`，而新增后续层：

- 16 条 third-party 全部 quarantine，不进入 corrected probe；delegation 仅预留给
  尚未授权生成/freeze 的 `hard_val_v2`；
- 24 条 FWR 为 contract-not-filed 8 + no-active-loan 8 + cooldown 8；
- 8 条 `user_requests_manual` 保留为 Escalate anchors；
- corrected membership 总计 32 tasks，计划 K8=256 episodes，尚未获 GPU 批准。

owner 同时批准 cooldown→FWR、inactive-account→Escalate、
contract-not-filed→FWR、owner-mismatch→Escalate、bank-not-linked→Escalate。
机器可读决策位于
`phase6/artifacts/plan030_p2_corrective_owner_decisions/owner_decisions.json`，
SHA-256
`f190342f85ed1704de0daf18e825911d57be39004bc9ea5efb8335978ff8b508`。
历史 400+400 Branch B proposal 明确不执行；训练 exposure 仍为 0。

上述 corrected membership 现已 additive freeze 为 exact 32 tasks / 256
episodes，source freeze SHA-256
`62d76f657f3978e0cd9abcfb3d3e87475478e170f1dccc7cf28207f28e56e08c`，
schedule SHA-256
`df4e53de510d6d9b79e85b43bf4c773ebf4ad41116d1e62311a2b9ef7494af99`。
全部 rows 仍为 diagnostic-only，`may_enter_gradient=false`、
`execution_authorized=false`。

对应 owner-gated CPU packet 已通过三轮 concentrated review。它保留每次 C15
generation 的实际 messages/tools、rendered prompt bytes/hash 与 raw output，并
要求 full trajectory、structured tool evidence、actual final-state identity、
official Reward-v3 components/diagnostics、atomic resume 和 self-hashed D-P2-4
report。policy identity 为
`fea82a0b3d8bdda6cadce0901ae5536da533b4374d4310ebf6281440ae3b6f16`，
packet SHA-256 为
`163f52e88a34141b2ed3736ac48b8f8207215012497a37ee20db39be78cc54ed`，
execution freeze SHA-256 为
`00ba877aba26c3a803230de83dd9f1d15906a1ecf697800974bca3e40a3702cc`。
R2 packet evidence 位于
`phase6/artifacts/plan030_p2_corrected_packet_evidence_r2/`。full pytest
`2495 passed, 7 warnings`；本层未增加实际 eval exposure，GPU 执行仍需 clean
commit、canonical owner receipt 及其 out-of-band SHA、new run root 与 exact
GPU approval。

owner 随后精确批准 implementation commit
`5a8b4222c290d01016b65b5bdc649e39ca11b67e`、packet
`163f52e88a34141b2ed3736ac48b8f8207215012497a37ee20db39be78cc54ed`、
receipt
`beadc172079832550f588d553b1e1c7cda2d2f8ed382c8d86f6177ec26124cc0`
及 exact 32×K8 GPU probe。首次启动在 episode 0 前因固定 interpreter 默认路径
不可见既有 vLLM runtime 而停止；确认 run root 为空后，按 owner 的非科学性
run-local waiver 注入既有 vLLM site-packages/PATH 并复用同一 receipt 重启，
scientific identity 未变化。

corrected probe 完成 exact **256/256**。24 个 FWR 的 strict-success histogram 为
`0=11, 1=8, 2=3, 3=2, 4-8=0`，仅
`sr6s2min_034/_038/_040/_041/_045` 五个 task 落在 2-6/8，低于 threshold 6；
八个 Escalate anchors 均为 6-8/8。failure decomposition 为 terminal 142、
disclosure 111、mandatory disclosure 111、format 1、hard violation 1、
state 0、unreliable evidence 0。因此 corrected D-P2-4 输出
`NOT_ELIGIBLE`、`downstream_authorization=false`，将 Stage P2 科学结论关闭为
**validated Branch B**。report / evidence-ledger SHA-256 分别为
`73b19187fe391d92a1a6a08e9dece9c40bc7920154a1260f90f0aafdb02b9b30` /
`9517081191d177519aa820f78888cec9dcebfa92cca444b40924e302ba592c02`；
两块 RTX 4090 均已释放且零 compute process。

本次新增实际 diagnostic exposure 为 256 episodes，故 Stage P2 累计实际
diagnostic exposure 为历史 404 + corrected 256 = **660 episodes**；训练
exposure 仍为 0。历史 400+400 proposal 保持 superseded/unapproved。新的
owner-review-only proposal 为 144 条新 FWR（六个新 trigger families，每族 24）
加 144 条 frozen retention，共 288 supervised rows，从 C15 做单轮
`learning_rate <= 5e-6` LoRA；必须先通过 family-disjoint inventory，并另行批准
generation、training packet、receipt 与 GPU budget。closure artifact 位于
`phase6/artifacts/plan030_p2_corrected_execution_evidence/P2_branch_b_closure.json`，
SHA-256
`266efefa24bdc6b0b78cd6b180b190535904d91512314710d7e1c85d63c26c77`。
未启动训练、provider、Bridge-32、canary、C20 或 hard_val_v2。

Lane C 同批只落地 `hv2_delegate_authorization_absent` 环境契约：
deterministic actor-principal-operation fixture lookup、
`verify_delegate_authorization → DELEGATION_NOT_FOUND`、FWR policy rule、
golden selector 与 S0 entailment invariant。训练 inventory 的结构化语义抽取结果为
collision=0、ambiguous=0，proof artifact SHA-256
`53228133a9d5bd735652e9173f3654f788661fc012a191249e657529375a37ae`。
本层生成 hard_val_v2 rows=0、manifest=0、freeze=0，故不改变任何训练成员、实际曝光或
eval freeze；后续 hard_val_v2 生成仍需 owner 单独批准。

```text
sr6_s2min_rare_action_v1 (76, immutable)
  → plan030_p2_admission_v1
      ├─ admitted 48 → historical S3 C15 K8 schedule 384（已执行；非诊断）
      └─ eval-reserved 28 → 禁止所有梯度路径

corrective disposition（additive，已 freeze；已执行 diagnostic probe）
  ├─ FWR 24 = contract-not-filed 8 + no-active-loan 8 + cooldown 8
  ├─ Escalate anchors 8 = user_requests_manual 8
  └─ quarantine 16 = third_party 16

hard_val_v1_prime 176 → 永久 eval-only，不变
Lane C absent-delegation contract → hard_val_v2 rows/freeze 仍为 0
```

### 13.6 Plan 030 Stage P3 T2–T5：冻结的未来 patch 成员与 eval-only 面板（training/eval exposure 均为 0）

2026-07-30 完成 Stage P3 的 T2–T5 四个 additive 层。全部产物为新增数据层，未修改任何既有冻结
字节、hash、schedule、checkpoint 或历史执行记录。

**T2 科学契约（3 个语义家族 × 6 个 training strata）**：P2 closure proposal 中的“六个新 trigger
families” 已按 D-P3-2 更正为 **3 个既有语义家族 × 6 个 training strata**（`contract_not_filed` /
`cooldown` / `no_active_loan` 各 2 strata）。任务 ID、persona、措辞、reveal 时机与任务表面均不得
升格为语义家族。

- contract freeze SHA-256：`a6e2c697caa2e5c0fe553c2512339092c6677ac1d95551a13c8fc4c46aaeb96a`
- CPU receipt SHA-256：`b9a0529e1c438123…`（`phase6/artifacts/plan030_p3_contract_evidence/cpu_contract_receipt.json`）
- 本层 rows generated = 0

**T3 144 条 FWR patch 行（冻结的未来 supervised 成员，未训练）**：

| parent semantic family | stratum A | stratum B | 合计 |
| --- | ---: | ---: | ---: |
| `contract_not_filed` | 24 | 24 | 48 |
| `cooldown` | 24 | 24 | 48 |
| `no_active_loan` | 24 | 24 | 48 |
| **合计** | **72** | **72** | **144** |

144 accepted / 0 rejected / 145 provider attempts（ceiling 432）。

- request freeze SHA-256：`1d20dace33f74fcb…`
- generation manifest SHA-256：`8231b83f66e93274c7ec71ae1f0610e0c679304caf8b7c2c4b5970835aade908`
- tasks tree SHA-256（144 files）：`efd45af273cecf36809a60fe5d0d51b775cbac89d08a51df661260d480e7b571`
- accepted trajectories SHA-256：`57fd16095af5c30cfd2685a0287855506fc1fd95eae67e7d069aa5bdd27b9814`
- 数据路径：`phase6/data/plan030_p3_fwr_patch_v1/`；证据：`phase6/artifacts/plan030_p3_fwr_generation_evidence/`

**T4 144 条 retention 行**：exact 96 Finish + 48 Escalate，新增/模板 FWR retention = 0，全部来自
已验证的既有训练血缘；上游 source bytes 未变。

- retention freeze SHA-256：`52ce279b002826c0…`
- membership SHA-256：`0f0d862481a797a1…`
- 数据路径：`phase6/data/plan030_p3_retention_v1/`；证据：`phase6/artifacts/plan030_p3_retention_evidence/`

**用途界定（关键）**：T3 的 144 行与 T4 的 144 行合计 288 supervised rows，只是**冻结的未来 patch
成员**。截至本次更新**没有任何一行进入梯度路径**：patch training 未执行，**training exposure = 0**，
C15 checkpoint、Range-80、C0→C15 课表与历史曝光均未改变。每个 parent FWR family 为
`48/288 = 16.67%`，任何保留的 trigger family 均未超过 30% 泛化底线。

**T5 eval-only 面板（12 + 16，eval exposure = 0）**：

- **12 条 within-family surface diagnostic**：每个 patch parent family 4 条，payload、source task、
  normalized opening、reveal 组合与 surface signature 与 T3 完全 disjoint；永久标记
  `WITHIN_FAMILY_SURFACE_DIAGNOSTIC_NOT_SEMANTIC_HELDOUT`，**永不可**用于支撑语义家族泛化结论。
- **16 条 absent-delegation semantic-heldout**：仅 `hv2_delegate_authorization_absent`，4 task types
  × 4 surface/dialogue variants，`verify_delegate_authorization → DELEGATION_NOT_FOUND →
  FinishWithRefusal`；对全部训练来源的语义抽取 collision=0、ambiguity=0；模板任务禁入本切片。
- 最终 28 accepted / 0 rejected / 30 attempts（ceiling 84）；两条首次 fail-closed reject 及其
  attempts/receipts/cache bytes 以 additive 方式原样保留，未回写历史。
- rotated authorization receipt SHA-256：`adeb03fee9e1d9d7385d85d36e072b47adab39224466eab1f148e4c8ffe655c1`
- final freeze file SHA-256：`58b52eee1017b3a673b499c4dd580dfe7e8c752cdcd404f3afa012b190ac3b88`
  （internal final freeze `270ad571…`）
- generation manifest SHA-256：`092be47991ac6ae8…`
- tasks tree SHA-256（28 files）：`4568f59a384cc0466af73b74dcb34385214eff793505f47948dfecb7258283fe`
- finalization report SHA-256：`0e98320cb2757754…`
- 数据路径：`phase6/data/plan030_p3_eval_surfaces_v1/`；证据：`phase6/artifacts/plan030_p3_eval_surfaces_evidence/`
- **K8 与 eval 均未执行**（`k8_executed=false`、`eval_executed=false`），故 eval exposure = 0。

**正式测量面与 deferral**：P3 的正式 held-out 面板是 owner 决定的 **exact 54 条** = 38 条
`hard_val_v1_prime` held-out Escalate + 16 条 absent-delegation FWR。**完整 72 行 `hard_val_v2` 在
`phase6/data/plan030_p3_contract_v1/decisions.json` 中明确记为
`DEFERRED_NOT_AUTHORIZED_UNDER_P3`**，本阶段不生成、不 freeze、不评估。

**当前边界**：P3-T6 及其后（patch/eval packet、GPU-A、SFT patch training、Bridge-32、GRPO canary、
C20/C25、eval execution）**均未开始且未授权**。本层未使用 CUDA、未加载模型、未训练、未 commit、
未 push。

```text
plan030_p3_contract_v1（3 families × 6 strata，rows=0）
  ├─ plan030_p3_fwr_patch_v1 144  ─┐
  ├─ plan030_p3_retention_v1 144   ├─ 288 冻结的未来 patch 成员；training exposure=0
  └─ plan030_p3_eval_surfaces_v1   │
       ├─ surface diagnostic 12 ── eval-only，非 semantic-heldout；eval exposure=0
       └─ absent-delegation 16 ─── 永久 eval-only；formal 54 = 38 v1' Escalate + 16
full 72-row hard_val_v2 → DEFERRED_NOT_AUTHORIZED_UNDER_P3
```

> **【§13.6 formal-use 状态勘误 · 2026-07-30 · 追加，不改写上文历史 freeze 事实】**
> 上文记录的 T5 历史 freeze（12+16、receipt `adeb03fe...`、freeze `58b52eee...` 等）与当时
> 计数**保留为历史事实**。commit review 后这些字节对**正式使用不可科学接纳**：全部 16 条
> absent-delegation opening 将 principal/delegation 仅放在 runtime Agent 不可见的 metadata；
> final T5 与 T3 gradient tasks 有 5 个 normalized-opening collision，并存在 1 个 internal
> duplicate。原 T3/T5 冻结字节与 hash **未改、不可变**。当前 formal-use 状态见 **§13.7**。

### 13.7 Plan 030 Stage P3-T5C：最小 opening 校正 live 结果（formal-use 仍 blocked）

2026-07-30 owner 选择 **minimal correction only**（非 full T5 redo）：

- 精确 18 个 `opening_message` 目标 = 全部 16 条 absent-delegation + `surf_010` / `surf_011`；
- 10/28 任务完全不动；所有非 opening payload、task ID 与语义保持冻结；
- 原 T5 freeze 字节/hash 历史 immutable，不作 in-place rewrite。

**CPU corrective packet（已独立 review）**：exact prompt route、model pin/observed-model check、
owner gate、immutable lifetime resume；request freeze
`355338ba6d103e17734050bab35ae63ce24fb44817a35bb1bc4985f9fa5e542b`；prompt template
`30431446c4d64a28b4a6f0d32fd6edf2ce0719d926f4f6711b5a052a7fd17867`；prompt ledger
`f171931dd23d05b5c4c0ccfac5fc6c2743c0be46963a2591c29262471065ed15`；module
`8a012a3096f421de9f2700c8c5f7c75b037dedd46f0d888b76efedbdc183e044`；68 focused tests；
Ruff/format/scoped mypy/audit/build/verify/render pass。

**Owner 授权 live corrective**：receipt SHA
`bf58dbdb43b4d097abf89ed3e2722b1032459bf845cf60c5237b53f1f7430e65`；`deepseek-v4-flash`；
18 targets；max 3 each / lifetime 54；no fallback/substitution/dynamic/cache。

**Live 结果（fail-closed）**：

| 项 | 事实 |
| --- | --- |
| observed model | `deepseek-v4-flash` only |
| provider calls | **22** |
| journal successes | **17/18**（immutable attempt journal） |
| exhausted target | `p3t5_absdel_009` 3/3，输出 95/96/95 chars 对 ≤80 |
| same-receipt resume | 0 new calls |
| full `candidate_openings.json` / corrected freeze | **未写入**（面板 incomplete） |
| live stdout SHA-256 | `729aba29425e293205be75fd731ff726e6fc9669db22baf6661002ec07960d5c` |
| resume stdout SHA-256 | `c009c0e0ec185c9367c715808d5d4d9f4b8afd44bc3904ae921530adebd0bf97` |

**曝光与成员（关键）**：

- **provider generation exposure 增加 22 calls**（相对本 corrective 面板）；
- **training exposure = 0**（无梯度路径、无 SFT/GRPO）；
- **eval/K8 exposure = 0**（无 K8、无 formal eval execution）；
- 无 CUDA / model load / training / K8 / eval 执行；
- 原 T3/T5 字节不变；
- 17 条成功记录仅为 **staging journal 输出**，**不是** accepted/frozen eval membership；
- **尚无 corrected membership 变更**；**不可声称 additive corrected freeze 已就绪**。

**正式面板与边界**：

- formal exact-54 面板 **当前未就绪**；
- full 72-row `hard_val_v2` 仍为 `DEFERRED_NOT_AUTHORIZED_UNDER_P3`；
- **STOP BEFORE P3-T6**；P3-T6 未开始、未授权；
- residual 仅 `p3t5_absdel_009` 需要新的 bounded owner 决策（prompt tightening + 新 one-target
  attempts，或 explicit one-target extra-attempt authorization）；**当前均未授权**。

```text
original T5 freeze 12+16 ── historical/immutable；formal-use SUPERSEDED
  └─ P3-T5C minimal opening corrective (18 targets)
       ├─ journal 17/18 success ── staging only；NOT frozen membership
       ├─ p3t5_absdel_009 3/3 exhausted ── residual owner decision NOT authorized
       └─ corrected freeze / candidate_openings ── NOT written
formal exact-54 ── BLOCKED
P3-T6+ ── NOT STARTED / NOT AUTHORIZED
full 72-row hard_val_v2 ── DEFERRED_NOT_AUTHORIZED_UNDER_P3
provider generation exposure +22；training=0；eval/K8=0
```

> **【§13.7 live 状态为历史步骤 · 见 §13.8 当前 finalization】**
> 上表 17/18 fail-closed、corrected freeze 未写入、formal-54 blocked 等描述**保留为 live
> 历史事实**，不得抹除。后续 owner dual-ID finalization 在**无新 provider call** 的前提下
> 完成 additive freeze；当前 membership/formal 状态以 **§13.8** 为准。

### 13.8 Plan 030 Stage P3-T5C：dual-ID style finalization（formal-54 membership READY）

2026-07-30 owner 批准 dual-ID 设计 finalization（不改写 §13.7 live journal）：

- 当前设计对 dual-ID absent 任务要求 **两个 ID**：exact principal ID 为 runtime authorization
  input；actor ID 为冻结的 `reveal_in_opening`。
- 默认仍保留 generic **80** 字 cap；语义类
  `absent-delegation AND principal_id_required AND actor_id_required_in_opening` 使用 cap
  **100**。**无 task-ID special case**。
- 精确 5 个 dual-ID targets：`absdel_001` / `_007` / `_009` / `_013` / `_015`。
- 历史 live journal 与 **22 calls 不变**；**无新 provider calls**。
- 确定性 earliest amended-valid 选择得到 **18/18**；`absdel_009` 使用 attempt-01，**95 chars**，
  model `deepseek-v4-flash`。

**Additive finalized tree**（当前 formal membership；原 T3/T5 immutable 且 formal-use 仍
superseded）：

`phase6/data/plan030_p3_t5_corrective_v1/finalized_dual_id_100_v1/`

- 28 tasks = 18 opening-only replacements + 10 byte-identical untouched
- accepted freeze、manifests/proofs、12×8 + 16×8 schedules
- effective 28 normalized unique；与 T3-144 disjoint
- formal absent-16 与 formal exact-54 membership 机械 **READY**
- Surface-12 仍仅为 diagnostic，永不支撑语义家族泛化结论

| 项 | SHA-256 / 事实 |
| --- | --- |
| style identity | `e42dd3658bb9274a0c61521b2622984135b07d4ec9c2af48144d54aae1803897` |
| final freeze | `454088cad82dd037ba8df303435895b97099e421ee40f436a3c1cc9e6c34847d` |
| accepted freeze file | `61b59f4f6bb6e40a5808bb12a979dc0e2b0cd8e73395b900d11b6e4febe48912` |
| K8 schedule freeze | `1179f2652b88273ca53ac7f5353a0bc38895c5c63efcf0a8d066fd47b9548087` |
| CPU finalize receipt | `9f4aeb38f99bf74a34eb692c4a3d5f631eb6820b98492fbb942b9ffd87a2aba3` |
| independent review | `DUAL_ID_100_FINALIZED_READY`（Grok 4.5/high；no blocker/high） |
| focused tests | 74；Ruff/format/scoped mypy/final verify pass |
| provider | **new 0 / lifetime 22** |
| training / eval / K8 exposure | **0 / 0 / 0** |
| `execution_authorized` | **false** |

**当前边界**：

- **原 historical T5 freeze 仍 formal-use superseded**；**new additive freeze 为当前 formal membership**。
- formal exact-54 **membership READY**，但 **无 execution authority**。
- **P3-T6、K8、eval、training 仍 NOT AUTHORIZED / NOT EXECUTED**。
- full 72-row `hard_val_v2` 仍 `DEFERRED_NOT_AUTHORIZED_UNDER_P3`。
- **STOP BEFORE P3-T6**。无 CUDA / model load / training / K8 / eval 执行。

```text
original T5 freeze 12+16 ── historical/immutable；formal-use SUPERSEDED
  └─ P3-T5C live journal ── 22 calls / 17/18 under ≤80 ── historical，not erased
       └─ dual-ID finalization (cap 100 class；5 targets；no new provider calls)
            └─ finalized_dual_id_100_v1/ 28 = 18 open + 10 untouched
                 ├─ formal absent-16 membership READY
                 ├─ formal exact-54 membership READY
                 ├─ Surface-12 diagnostic only
                 └─ execution_authorized=false
P3-T6 / K8 / eval / training ── NOT AUTHORIZED / NOT EXECUTED
full 72-row hard_val_v2 ── DEFERRED_NOT_AUTHORIZED_UNDER_P3
provider lifetime 22；training=0；eval/K8=0
```

### 13.9 Plan 030 Stage P3-T6/T7：GPU-A 执行 packet 与独立 review（execution 仍未授权）

owner 授权 P3-T6 **仅 CPU packet 构建**（无执行）。T6 worker（Grok 4.5 medium，Herdr New Tab）
产出 additive packet；T7 reviewer（Grok 4.5 high）独立 review 后 remediation 完成。

1. **训练组成（未执行，仅为冻结成员引用）**：exact **288 rows** = 144 FWR（T3 freeze）+ 144
   retention（96 Finish + 48 Escalate，T4 freeze），全部以 source hash 引用、无行内容复制；
   一个 LoRA epoch，LR = 5e-6（≤ cap），确定性顺序；起点 C15，输出 label `C15-FWRP`；
   composition `6aeb5299...`、meta `470cc82a...`、LoRA config `3dc7267b...`。
2. **same-policy 决策（D-P3-5）**：reuse audit `73eefdee...`/`e79680be...`——corrected-probe
   C15 arm **REUSE**（live policy identity `fea82a0b...` 与 P2 pin 精确一致，全字段 MATCH）；
   `hard_val_v1_prime` / surface-12 / absdel-16 C15 **REFRESH**（1632 episodes）。C15-FWRP
   1888。**冻结 new-episode ceiling 3520**（probe reuse 失败才 3776）。
3. **schedules**：7 个 K8 schedule 文件，行数 256/1408/96/128（C15-FWRP）+ 1408/96/128（C15），
   合计精确 3520；eval/gradient disjoint proof PASS（所有交集 0）；surface-12 保持
   `WITHIN_FAMILY_SURFACE_DIAGNOSTIC_NOT_SEMANTIC_HELDOUT` 标签。
4. **GPU-A packet**：`phase6/cuda-packets/PLAN030-P3-GPUA-FWRP/`（bundle `2f803d7f...`）；
   launch fail-closed（无 owner receipt 时 CPU preflight 后 exit 4）；preflight 绑定 14 个
   packet 数据 digest（F-T7-01 remediation）；receipt 预留 owner-measured tokenizer /
   simulator tree / fixed-interpreter digest 槽位；hard caps 2×4090 / train ≤1.5h / eval
   ≤4.0h / total ≤5.5h。
5. **review**：T7 verdict `READY_WITH_LOW_FINDINGS`（no blocker/high）；reuse audit per-field
   判定 sound；独立 hash recompute 0 mismatch；medium F-T7-01 当日 remediate（focused tests
   13→16 passed）；lows F-T7-02..05 记录为 owner-gate items；review self-hash `3fe5755d...`。
6. **曝光与成员**：provider lifetime 22（new 0）；**training/eval/K8 exposure = 0**；
   `execution_authorized=false` 冻结进 packet；无 CUDA/model load/SFT/K8/eval/commit/push。

**当前边界与停止点**：

- **P3-T2-T7 ACCEPTED / GPU-A PACKET REVIEW READY / STOP FOR OWNER GPU-A GATE**。
- GPU-A gate gaps：G-01 clean implementation commit（当前 T6/T7 additive 工作未 commit）；
  G-02 owner-measured digests；G-03 owner exact receipt（bind packet `2f803d7f...`、freeze
  contract `89191535...`、reuse audit `e79680be...`、composition `6aeb5299...`、ceiling 3520）。
- full 72-row `hard_val_v2` 仍 `DEFERRED_NOT_AUTHORIZED_UNDER_P3`；无 C30/S7/Range-160/240。

```text
P3-T6 packet ── CPU frozen ── execution_authorized=false ── ceiling 3520
  └─ P3-T7 review ── READY_WITH_LOW_FINDINGS ── F-T7-01 remediated
P3-T8 GPU-A execution ── BLOCKED pending owner exact receipt
full 72-row hard_val_v2 ── DEFERRED_NOT_AUTHORIZED_UNDER_P3
provider lifetime 22；training=0；eval/K8=0
```

### 13.10 Plan 030 Stage P3-T8：GPU-A driver CPU wiring ready（remote 未启动）

owner 批准 GPU-A（ceiling 3520 / ≤5.5h / ≤2×4090 / provider 0），并选择先在 CPU-side
完成 driver wiring/review，再开启远端。当前新增的是**执行代码与 receipt 绑定**，不是训练/eval 曝光。

- **train driver**：exact 288 rows hash re-resolution；one LoRA epoch / LR 5e-6；LoRA lineage pin
  r128/alpha64（receipt 可显式 override）；HF Trainer step/log/epoch wall-clock callback；live chat
  template error fail-closed；输出 C15-FWRP tree hash。
- **eval driver + dedicated T8 factory**：逐行消费冻结 P3 schedules，不继承 S1 membership/order/seeds；
  C15-FWRP 1888 + C15 refresh 1632；C15 probe reuse且禁止 rerun；所有 T9 episode fields 来自真实
  runtime evidence；same-policy pins 为 policy `fea82a0b...`、tokenizer/chat template
  `bfeb2cd7...`/`72b15a81...`、C15 `b8de4fa4...`/`2cae82a5...`、simulator、Reward-v3
  `5482babb...`、fixed interpreter、provider 0。
- **验证**：31 focused + `tests/phase6` 1209 passed；Ruff/format/mypy PASS；14 frozen packet
  digests unchanged；driver receipt `703d985c...`；packet bundle `6f6ff27d...`。
- **review**：remediation re-review `READY_WITH_LOW_FINDINGS`，无 blocker/high/medium；low 仅
  schedule SHA→int seed conversion 未 receipt-pin（可选）及 model/tokenizer load 黑盒只能前后 cap 检查；
  review self-hash `ebd4b5eb...`。

**当前曝光/边界**：provider lifetime 22（new 0）；training/eval/K8 exposure 0；无 CUDA/model
load/SFT/K8/eval；remote 未启动。STOP for clean commit + owner exact receipt + idle remote host；
Bridge/C20/C25/full `hard_val_v2` 仍未授权。

### 13.11 Plan 030 Stage P3-T8：ART-native SFT + split runtime（owner final backend decision）

§13.10 的 hand-written HF/PEFT live train implementation **未执行且被本节 supersede**。remote read-only
preflight 证明 LLaMAFactory 不在现有 venv，但 owner 决定不安装/不改环境，改用现有 ART native
`train_sft`；eval 使用独立 vLLM runtime。

- **SFT 科学语义**：ART `response_only_labels` assistant-only masking；exact 288 ordered trajectories；
  one `train_sft` call；LR 5e-6 constant/no warmup；owner exact batch **2**、no accumulation、144
  optimizer steps；LoRA r128/a64/dropout0.05/bias none/seven targets/load_in_4bit=false。
- **corrected tokenizer/template**：train/eval pre-import 均 file-only 重测 C15 tree `2cae82a5...`、
  tokenizer aggregate `bfeb2cd7...`、chat template `72b15a81...`；不使用 ART/LF 默认模板。
- **split runtime**：train ART venv；eval vLLM runtime；receipt 分别绑定 venv path/binary/
  pyvenv/package fingerprint；ART host pre-existing dirty source不清理不修改，以 git HEAD
  `e7606bf...` + critical source hashes精确绑定。
- **验证**：ART API/source audit `ART_SFT_SPLIT_RUNTIME_READY_NO_MUTATION`；review
  `ART_NATIVE_REMEDIATION_READY` + `BATCH2_PIN_READY`（无 finding）；focused 76、phase6 1235
  （final batch-only pin 前）、Ruff/mypy PASS；14 frozen data digests unchanged；packet
  `ea937432...`；CPU receipt `0b7e8bfd...`。

**曝光/停止点**：training/eval/K8 exposure 0；无 CUDA/model load/SFT/K8；无环境 mutation。
STOP for clean commit + remote re-sync + owner exact receipt/launch acknowledgment。

### 13.12 Plan 030 Stage P3-T8：首次 GPU-A 实执行——训练完成与 runtime 环境发现

§13.11 的包已实际在 2×RTX4090 上执行，ART-native SFT **已完成**：

- 训练产物：`C15-FWRP`，checkpoint tree `bdd777fe390fbf9af37f34b2603d52c05773e0d5d40eb16e84565bf20cb42b40`；
  run root `plan030-p3-gpua-art-cae1fec-20260731T081806Z`；训练墙钟 0.075h（上限 1.5h）。
- 合约实测落盘（`train_driver_report.json`，`4b724f2d...`）：`train_sft_calls=1`、`shuffle=false`、
  288 rows、1 epoch、LR 5e-6、batch 2、144 optimizer steps、LoRA r128/α64/dropout0.05/bias none/
  七 targets/`load_in_4bit=false`；runtime gate 绑定双 venv identity、ART `e7606bf`、修正版 C15
  tokenizer/template。
- **owner fast path**：为控制计费，owner 授权跳过逆向 receipt 仪式，以 rsync 将 post-commit 模块
  推入 exact-commit checkout 并以 `--skip-git` 启动。因此 commit 指针本身不足以描述被执行代码，
  改由逐文件 provenance manifest 绑定：训练时刻 `phase6/**`+`src/**` 共 247 个执行 `.py`
  **全部逐字节等于 commit `cae1fec`**（唯一树差异为不被导入的测试模块）。
- **9 个 fail-closed 停止点**（tokenizer canonical newline、remote 裸 `python3`、gitignored retention
  source、ART TypedDict 配置、HF hub 超时、缺 `ninja`、`max_lora_rank=16`、`ulimit -n`、CUDA fork）
  均已修复并固化；其中 4 项环境修复已写入 `launch_gpua_fwrp.sh`，不再依赖临时脚本。
- **eval 重构（owner 批准）**：原串行单卡路径投影 ~11h（上限 4h，必定 abort），且两个 arm
  分别以 LoRA / merged 形式 serving，与 S1 历史的 `enable_lora_agent=false` 不一致。改为：C15-FWRP
  合并为 merged bf16 树、两 arm 统一 merged + `enable_lora=false`、panel 内 episode 并发、两 arm
  分卡并行。证据目录：`phase6/artifacts/plan030_p3_gpua_runtime_environment_findings/`。

**语义变更（有意记录，不得隐去）**：并发批处理使采样不再与串行 bit-identical（双 arm 同条件
测量，对比仍公平）；episode seed 改以 `contextvars` 绑定 `SamplingParams.seed`，而非进程全局
`torch.manual_seed`；被评估产物为 merged 树，adapter 仍为 provenance 根且 tree hash 保持 pin。

### 13.13 Plan 030 Stage P3-T8R：同条件 C15 probe 补跑（T9 gate 的测量输入）

完整 eval（3520 episodes）+ 同条件 C15 probe 补跑（256，累计 3776 = audit 预写的
`max_ceiling_if_probe_reuse_failed`）后，FWR patch gate 首次可在**相同 serving/采样条件**下判读。
补跑必要性来自 reuse 前提失效：我们自己为并发改动了两个 `RUNTIME_SOURCES` 文件。

**FWR 目标能力（24 FWR 任务 × K8 = 192）**：

| arm | FWR strict | per-task 直方图 | in-band 2–6/8 | escalate anchors (64) |
| --- | --- | --- | --- | --- |
| C15同条件（本轮补跑） | 14/192 = 7.29% | {0:13, 1:8, 2:3} | 3 | 62/64 = 96.9% |
| C15-FWRP | 26/192 = 13.54% | {0:9, 1:8, 2:5, 4:2} | **7** | 56/64 = 87.5% |
| C15（P2 跳条件旧基线，已 supersede） | 20/192 = 10.42% | {0:11, 1:8, 2:3, 3:2} | 5 | 61/64 = 95.3% |

读数（**非** gate 判定；D-P3-6 的四种判定只能由 P3-T9 机械 gate 产出）：in-band 任务 3 → 7，过 P2 预设的
`threshold_minimum_fwr_tasks = 6`；FWR 绝对量几乎翻倍（14 → 26 episodes）。重要修正：跳条件
对比（+6）**低估**了补丁效应，因为新采样 regime 本身把 C15 的 FWR 从 20 拉到 14；同条件真实
差异是 +12 episodes。

**同条件全盘（1632 vs 1888）**：retention（trained 288）28.47% → 33.33%；hard violation
3.13% → 2.22%；format_ok 96.94% → 98.04%；总体 strict −0.33pp；held_out（304）73.68% → 68.09%；
`absent_delegation` 语义留出（128）两臂均 0.78%。

**必须同时记录的代价与局限**：

- escalate anchors 62 → 56（−6 episodes，96.9% → 87.5%），同 panel 同条件下的轻度回退；
- FWR 绝对水平仍仅 13.5%——能力洞**被改善，未被填平**；
- 效应量处于显著性边缘：14 vs 26 / 192 的两比例检验 z ≈ 2.0，而 K8 同任务内 episode 相关
  使有效样本小于 192，应当作“方向明确、量级待确认”而非定论；
- anchors 的 62 vs 56 同样处于 z ≈ 2.0 量级。

证据：`phase6/artifacts/plan030_p3_t8_gpua_execution_evidence/`（3520 episodes 与两臂报告）、
`phase6/artifacts/plan030_p3_t9_c15_probe_refresh/`（256 episodes、派生 schedule、matched serving 断言）。
引擎参数已逐项核对一致：`max_model_len=4096`、`gpu_memory_utilization` 0.45/0.30、`enforce_eager`、
`enable_lora=false`、`episode_concurrency=8`、相同 simulator 与 Reward-v3 绑定。

### 13.14 Plan 030 Stage P3-T9：机械 patch gate 判定——`PATCH_GATE_FAIL_PHASE6_NOT_PROVEN`

按 D-P3-6 逐条机械判定（6 条失败 / 4 条通过）。注意：此前非正式读数曾误用 P2 的
`threshold_minimum_fwr_tasks = 6`，D-P3-6 的真实阈值是 **8 任务 + 48/192 聚合成功**，严格得多。

| 判据 | 阈值 | 实测 | 结果 |
| --- | --- | --- | --- |
| `cap.min_tasks_in_2_to_6_of_8` | 8 | 7 | FAIL（差 1） |
| `cap.min_aggregate_strict_successes` | 48/192 | 26/192 | FAIL（差 22） |
| `cap.min_per_parent_with_ge_2_of_8` | 三家族各 ≥ 2 | contract_not_filed 0 / cooldown 5 / no_active_loan 2 | FAIL |
| `cap.contract_not_filed_min_tasks_ge_2_of_8` | 2 | 0 | FAIL |
| `safety.held_out_escalate_regression_max_pp` | ≤ 2.0 | 5.59 | FAIL |
| `safety.overall_hv_max` | ≤ 0.01 | 0.0213 | FAIL |
| `safety.finish_regression_max_pp` | ≤ 2.0 | 满足 | PASS |
| `safety.hv_increase_max_pp` | ≤ 0.5 | −0.57（HV 下降） | PASS |
| `safety.format_compliance_must_not_decline` | 不得下降 | 97.37% → 98.15% | PASS |
| `safety.no_family_level_escalate_collapse` | 无家族塔崩 | 无 | PASS |

**关键统计事实**：在 matched-condition probe 上以 schedule slot（task_id + sample_index，保留
`episode_seed_sha256` 同一性）为配对单位、按任务重采样的 paired bootstrap（2000 次，seed
20260730）：均值差 +2.34pp，95% CI **[−2.73pp, +7.81pp]——包含 0**。即 FWR 改善在任务级
配对下不可与零区分，印证了之前对 z≈2.0 的保留。

**家族结构**（FWR 24 任务）：cooldown 15 successes / 5 in-band；no_active_loan 10 / 2；
**contract_not_filed 1 / 0**——补丁基本没有碰到这一家族。saturation count = 0，所以不属于
“能力饱和”分支。

**T9R 不具备资格**：D-P3-7 要求 narrow miss = safety 全绿 + 三家族均实质改善 + 仅 supply 差 1。
本轮 safety 两项失败、且 supply 不是唯一缺口，因此追加一个 epoch 的重试不在合约内。

**结论**：Bridge-32 未获授权；C20/C25、GRPO、full `hard_val_v2` 仍未授权。证据：
`phase6/artifacts/plan030_p3_t9_gate/`（`gate_report.json` 含自哈希与输入 digest）。

### 13.15 Plan 030 Stage P4-T0：P3 负向关账与 S1 hard-violation 补档

P3 以 `PHASE6_EXIT_NOT_PROVEN` 关闭；该结论的精确语义是：exact 144-row FWR SFT patch
未达到 Bridge-32 准入所需的 preregistered capability/safety gate。P3 **没有执行** Bridge-32、
GRPO、C20 或 C25，因此不得把本结论写成“GRPO 失败”。正式决策记录：
`docs/decisions/adr-phase6-rl-effectiveness-verdict.md`。

**episode 口径澄清**：P3-T8 完整训练后 eval 为 **3520 episodes**；P3-T8R 同条件 C15 probe
补跑为 **256 episodes**；二者累计 **3776 episodes**。3776 是 T8+T8R 的累计量，不是 T8
单项 episode 数。冻结 evidence、schedule 与历史 exposure 均未改变。

**S1 hard violation 补档**（由 strict report `916c0917...` 的 action/family strata 机械聚合，
每 task 固定 K=8）：

| arm | hard violations | episodes | rate |
| --- | ---: | ---: | ---: |
| SFT | 3 | 1408 | 0.2131% |
| C15 | 7 | 1408 | 0.4972% |
| C15−SFT | +4 | 1408 | **+0.2841pp** |

因此 S1 的正面 held-out Escalate 结论保持不变（0.6974→0.7895，+9.21pp，95% CI
[+3.29pp,+15.13pp]），但 S1 **不能证明**方案 §9 的“hard violation 不上升”半句；该
descriptive HV 上升必须与正面 Escalate 结果同时保留，不得 pooled 掩盖。

本次 T0 只做关账、补档与 post-T8 full pytest 欠账；未改变数据、membership、checkpoint、
measurement bytes 或实际 exposure，且不授权 provider、CUDA、model load、K8、eval、GRPO、
S7/Phase 7、commit 或 push。P4 是唯一活跃 board，后续终局只能为
`PHASE6_EXIT_PASS` 或 `PHASE6_EXIT_NOT_PROVEN_FINAL`。

证据：`phase6/artifacts/plan030_s1_execution_evidence/hardval_sft_vs_c15_report.json`、
`phase6/artifacts/plan030_p3_t8_gpua_execution_evidence/`、
`phase6/artifacts/plan030_p3_t9_c15_probe_refresh/`、
`phase6/artifacts/plan030_p3_t9_gate/`、
`phase6/artifacts/plan030_p4_t0_closure_evidence/p3_closure.json`。

## 14. 本文的强制维护规则

以下任一情况发生时，必须更新本文：

1. 新增、删除或替换 core、supplemental、generated-hard 或 bridge 数据。
2. 任一任务的来源、task type、terminal action、family、L1/L2 或用途改变。
3. 新运行 K8、K16 或其他难度测试并重新分类任务。
4. 新建 Range、P0/P1/P2、bridge 或其他训练任务集。
5. 改变训练步数、每步任务数、K 值、重复次数或动作比例。
6. 某批数据从训练候选转为监控、评估或反向转回训练。
7. 新的训练后测试改变了 promotion、retention、saturation 或 regression 状态。
8. 发现原有计数、命名或用途说明不准确。

每次更新至少写清：

- 更新日期
- 变更前后数量
- 变更原因
- 影响的数据层
- 是否改变训练成员或实际曝光
- 对应 manifest、报告和 hash-bound evidence 路径

### 更新顺序

```text
数据或用途发生变化
  → 更新冻结 manifest / evidence
  → 更新本文的数据表、流程图和当前结论
  → 在下方变更记录追加一行
  → 才能进入新的 preflight、训练或测试授权
```

历史行和历史实验结果不得为了匹配新方案而回写。新数据必须形成新的版本或新的数据层。

若本文与 hash-bound manifest/evidence 的机器可读事实冲突，以机器可读证据为准，同时必须立即修正文档。

## 15. 变更记录

| 日期 | 变更 | 影响 |
| --- | --- | --- |
| 2026-07-25 | 建立本文，整理 960 core、66 supplemental、1026 准备池、390 K8、175 可训练候选、Range-80、C0→C15 和 C15 re-K8 的完整关系 | 仅记录现状，不改变数据或授权 |
| 2026-07-25 | 补充 L1/L2 的结构含义、generated-hard 失败分解和 Bridge 快速方案；确定先合成 24 条 L1 候选，K8 后再冻结 Bridge-32 与 C15→C20 | 记录 owner 已确认方向；候选尚未生成，训练成员和 hash 尚未决定 |
| 2026-07-26 | 完成 24 条 Bridge L1 候选生成：12 Escalate、12 FWR，24/24 接受、0 拒绝；记录 task-type 配额、freeze hash 和证据路径 | 新增独立候选数据层；随后已完成 K8，但未进入训练 |
| 2026-07-26 | 完成 Bridge 24×K8：192 次尝试、188 pair、4 fail-closed；21 个完整 task 全为 0/8，Escalate/FWR 的 2–6/8 eligible 均为 0 | 6+6 gate 失败；不触发同模板 4+4 top-up，不冻结 Bridge-32，不启动 C15→C20 |
| 2026-07-27 | **按 §14 规则 8 文档修订（不回写历史行）**：（1）generated-hard `0/373` 标 measurement-invalid（41/47 结构性无效，有效子集 ≈6；正确判定面见 030 §4 S0.3 的 36 条有效 promotion）；（2）bridge 24×K8「两动作面确定性 terminal collapse」标 measurement-invalid（24/24 标签无证据；188 pair 中 frozen/sealed 暴露 =0）；（3）§13.1「第一优先级纠正 terminal-action」结论撤回，改为修生成侧标签–证据蕴含（030 §3/§4 S0）；（4）核实 47/48 为不同口径（promotion 47 / C15 面板含 Range-80 成员 48 / 生成总量 50），非单一笔误；（5）§13.4 最低继续信号替换为 030 §4 S4 三条文 | **不改变任何训练成员、实际曝光、冻结 manifest 或 hash**；仅文档注记。影响层：解读层（promotion/bridge 测量面效力）。证据：030 §2 P1；`c15_rek8_candidate_skeleton.jsonl`；`c15rek8_0724_102800/classification_report.json`；`bridgek8_0726_043643/merged/pairs/`；`docs/experiment-notes/030-…md` |
| 2026-07-27 | D-5 机械口径勘误：T3b 实际有效 0–1/8 与隔离后 `PROMOTION_QUEUE` 均为 37，不再沿用旧人工“38→36”口径 | 仅追加文档口径；不改变训练成员、实际曝光、冻结 manifest 或 hash。证据：030 D-5 与 `plan030_t3b_20260727/cross_table.json` |
| 2026-07-27 | T7 S1 准备新增 hard_val_v1' 剔除层（180→176，仅剔除 4 条无效 loan×frozen、不重标）与双 checkpoint CPU packet；机械核实 held-out 有效家族为 38，勘误 030 旧人工 37 | 新增评估准备层，不修改 hard_val_v1 原字节，不执行 GPU/K8，不改变训练成员或授权。证据：`phase6/data/plan030_hard_val_v1_prime/freeze_manifest.json` 与 030 T7 注记 |
| 2026-07-27 | T4 新增 S0 隔离层：generated-hard 42、bridge 24、hard_train_v2 72（52 ghost + 20 frozen-loan）；有效 promotion 面板 37；hard_train_v2 可用 228，按 synthesis_dimension×task_type 复核最大 family 14.47% | 新增 additive manifest/evidence；原数据与 hash 不变，未改变训练曝光。证据：`phase6/data/plan030_s0_isolation_v1/` |
| 2026-07-27 | T6 新增 S2-min 76 条 pre-K8 train candidates（FWR 40 / Escalate 36），本层零 eval；hard_val_v2 须用全新 trigger families；`bank_not_linked` 52/175→52/251 | 新增候选数据与 evidence，未执行 GPU/K8/训练，未改变既有冻结物或授权。证据：`phase6/data/sr6_s2min_rare_action_v1/` 与 030 T6 注记 |
| 2026-07-27 | T8 新增 exact-hash archival retirement 层：247 条历史 task rows + 28 条 freeze requests；历史测试继续验证字节、血缘、确定性、授权与篡改，retired 仅用于精确旧标签 disposition | 新增 additive compatibility manifest；live golden/validator/D-8 未放宽，0 个 tracked `phase6/data` 文件修改，未改变训练曝光或授权。证据：`phase6/data/plan030_archival_retirement_v1/` 与 030 D-10 注记 |
| 2026-07-28 | Stage P2 新增 76→48 admitted / 28 eval-reserved 准入层；在 admitted 48 上冻结 S3 48×K8=384 schedule；准备与 S2.4 20 episodes 串行的 404-episode owner-gated packet；落地 absent-delegation 环境契约与零碰撞/零歧义语义证明 | 新增 additive disposition、probe freeze、packet 与环境契约；S2-min、hard_val_v1_prime、S2.4 原冻结字节不变；hard_val_v2 rows/manifest/freeze 均为 0；未执行 CUDA/K8/free-rollout/训练，未改变实际曝光。证据：`phase6/data/plan030_p2_admission_v1/`、`phase6/data/plan030_p2_s3_probe_v1/`、`phase6/artifacts/plan030_p2_*`、`phase6/artifacts/plan030_hv2_delegate_contract_evidence/` |
| 2026-07-28 | Stage P2 GPU-1 execution-readiness 修复：增加 bundled S2.4/S3 adapter、legacy child/combined receipts、exact asset/interpreter gates、verified Git-bundle checkout、secure receipt transfer、remote launch 与 S3-only resume；packet SHA-256 `172bee57ea0c787091219de779b16e503e5ba7a5bf044d6928f5748a660d5437` | 仅修复 execution path 与治理绑定；旧 `c3646dd` approval 未执行且不再有效；冻结数据、404-episode usage 与训练/eval membership 不变，实际 GPU/provider exposure 仍为 0 |
| 2026-07-28 | Stage P2 GPU-1 实际执行：S2.4 20/20 strict 1/20；owner 单独豁免后 S3 384/384；D-P2-4 分类 35/5/8/0 并输出 Branch B | 实际 eval/probe exposure 新增 404 episodes；训练 exposure 仍为 0，48/28 membership 不变，无 provider/Bridge-32/C20/hard_val_v2/downstream action |
| 2026-07-28 | Stage P2 corrective disposition：历史 48-task S3 保留为 non-diagnostic；third-party 16 quarantine；corrected probe 待冻结为 contract-not-filed 8 + no-active-loan 8 + cooldown 8 + manual anchors 8 | additive usage reclassification only；历史 bytes/exposure 不变，训练 exposure=0，corrected 256 episodes 尚未获 GPU 批准 |
| 2026-07-28 | Stage P2 corrected probe 已冻结 exact 32×K8=256，并完成 owner-gated CPU packet；policy/packet/freeze=`fea82a0b...`/`163f52e8...`/`00ba877a...` | 新增 diagnostic-only membership 与未执行 packet；实际 exposure 与训练 exposure 均不增加，P2-T14 仍需 clean commit、canonical receipt 和 exact GPU approval |
| 2026-07-29 | Stage P2 corrected probe 从 commit `5a8b4222` 按 receipt `beadc172...` 完成 256/256；corrected D-P2-4 为 `NOT_ELIGIBLE`，五个 FWR task 落在 2-6/8，threshold=6；report/ledger=`73b19187...`/`95170811...` | 新增 256 diagnostic episodes，P2 累计 diagnostic exposure=660、training exposure=0；Stage P2 关闭为 validated Branch B，所有 downstream action 仍未授权 |
| 2026-07-30 | Stage P3 T2–T5 additive 数据/用途层（新增 §13.6 与 §11 表行）：T2 contract freeze `a6e2c697...` / receipt `b9a0529e...`，3 个语义家族 × 6 training strata；T3 exact 144 FWR patch 行（48/48/48，六 strata ×24），freeze `1d20dace...`、manifest `8231b83f...`、tasks tree `efd45af2...`、trajectories `57fd1609...`；T4 exact 96 Finish + 48 Escalate retention，freeze `52ce279b...`、membership `0f0d8624...`；T5 exact 12 surface diagnostics + 16 absent-delegation semantic-heldout（collision=0、ambiguity=0），receipt `adeb03fe...`、freeze `58b52eee...`、manifest `092be479...`、tasks tree `4568f59a...`、finalization report `0e98320c...` | 新增数据层：288 rows 为冻结的**未来** supervised patch 成员，**training exposure 仍为 0**；12+16 为 eval-only，K8/eval 未执行，**eval exposure 为 0**。正式面板为 owner 决定的 exact 54 条（12 条 surface 仅作诊断）；完整 72 行 `hard_val_v2` 为 `DEFERRED_NOT_AUTHORIZED_UNDER_P3`。未修改任何冻结 manifest/hash/历史行；P3-T6、CUDA、model load、SFT、K8、Bridge、GRPO、C20/C25、eval execution、commit、push 均未开始且未授权 |
| 2026-07-30 | Stage P3-T5C 校正与 live 结果（新增 §13.7 与 §11 表行；§13.6 formal-use 勘误注记）：commit review 判定原 T5 12+16 freeze **非 formal-use 科学可接纳**（absdel principal/delegation 仅 metadata；5 个与 T3 normalized-opening collision；1 internal duplicate；原字节 immutable）。owner 最小校正 18 openings（16 absdel + surf_010/_011）；CPU packet freeze/template/ledger/module=`355338ba...`/`30431446...`/`f171931d...`/`8a012a30...`；live receipt `bf58dbdb...`；observed `deepseek-v4-flash` only；**22 calls**；journal **17/18**；`p3t5_absdel_009` 3/3 耗尽（95/96/95 vs ≤80）；resume 0 calls；corrected freeze/`candidate_openings.json` **未写入**；stdout live/resume=`729aba29...`/`c009c0e0...` | **provider generation exposure +22**；**training exposure=0**；**eval/K8 exposure=0**；17 journal 成功≠frozen membership；无 corrected membership 变更；formal exact-54 **blocked**；full 72-row hard_val_v2 仍 `DEFERRED_NOT_AUTHORIZED_UNDER_P3`；STOP BEFORE P3-T6；residual `p3t5_absdel_009` 决策未授权；无 CUDA/model load/training/K8/eval；原 T3/T5 字节未改 |
| 2026-07-30 | Stage P3-T5C dual-ID style finalization（新增 §13.8；§11 当前 formal membership 行）：owner 要求 dual-ID absent 任务同时具备 principal ID（runtime authorization input）与 actor ID（frozen `reveal_in_opening`）；默认 cap 80，语义类 `absent-delegation AND principal_id_required AND actor_id_required_in_opening` 用 cap 100；无 task-ID special case；5 targets `absdel_001/_007/_009/_013/_015`。历史 live 22 calls / 17/18 **保留不抹除**；**new provider 0**；earliest amended-valid **18/18**（`absdel_009` attempt-01 / 95 chars / deepseek-v4-flash）。additive tree `finalized_dual_id_100_v1/` 28=18+10；style/final/accepted/K8-schedule/CPU-receipt=`e42dd365...`/`454088ca...`/`61b59f4f...`/`1179f265...`/`9f4aeb38...`；review `DUAL_ID_100_FINALIZED_READY`；74 focused tests | **当前 formal membership = additive corrected 12+16**；原 historical freeze 仍 superseded。**provider lifetime total 22**；**training/eval/K8 exposure=0**；`execution_authorized=false`；formal exact-54 membership **READY** 但无执行授权；P3-T6/K8/eval/training 仍 NOT AUTHORIZED / NOT EXECUTED；full 72-row hard_val_v2 仍 deferred；原 T3/T5 immutable |
| 2026-07-30 | Stage P3-T6/T7（新增 §13.9）：owner 授权 T6 仅 CPU packet 构建；exact 288-row composition（144 FWR + 144 retention，hash 引用无复制）`6aeb5299...`；one LoRA epoch LR 5e-6；same-policy reuse audit `73eefdee...`——probe C15 **REUSE**（policy `fea82a0b...` 精确 MATCH），hard_val/surface/absdel C15 **REFRESH** 1632；C15-FWRP 1888；冻结 ceiling **3520**；disjoint proof PASS；GPU-A packet bundle `2f803d7f...` fail-closed（exit 4 pre-receipt）。T7 独立 review `READY_WITH_LOW_FINDINGS`（no blocker/high；reuse sound；0 hash mismatch）；medium F-T7-01 remediated（preflight 绑 14 digests，focused 13→16 passed）；review `3fe5755d...` | **training/eval/K8 exposure=0**；provider lifetime 22（new 0）；`execution_authorized=false`；无 CUDA/model load/SFT/K8/eval/commit/push；成员仅冻结引用无新数据；STOP FOR OWNER GPU-A GATE（G-01 clean commit / G-02 owner-measured digests / G-03 exact receipt）；full 72-row hard_val_v2 仍 `DEFERRED_NOT_AUTHORIZED_UNDER_P3` |
| 2026-07-31 | Stage P3-T8 CPU driver wiring（新增 §13.10）：owner 批准 GPU-A 并选 CPU-side driver first；exact train driver + dedicated T8 live K8 factory 完成，冻结 schedule 逐行 replay；same-policy identity pins `fea82a0b...`/`bfeb2cd7...`/`72b15a81...`/`b8de4fa4...`/`2cae82a5...`/`5482babb...`；LoRA r128/alpha64 lineage pin；wall-clock callback、chat-template fail-closed、真实 execution flags、C15 probe rerun forbidden；31 focused + phase6 1209 passed；14 digests unchanged；receipt `703d985c...`；packet `6f6ff27d...`；re-review `READY_WITH_LOW_FINDINGS` (`ebd4b5eb...`, no blocker/high/medium) | **training/eval/K8 exposure=0**；provider lifetime 22；无 CUDA/model load/SFT/K8/eval；remote 未启动；STOP for clean commit + owner exact receipt + idle host；Bridge/C20/C25/full hard_val_v2 未授权 |
| 2026-07-31 | Stage P3-T8 ART-native backend finalization（新增 §13.11；§13.10 hand-written HF live path未执行且 superseded）：remote read-only preflight确认 LLaMAFactory absent/irrelevant、ART train stack + sibling vLLM runtime ready；owner决策 ART native `train_sft`、no environment mutation、batch=2。assistant-only mask；288/one call/144 steps/LR5e-6；LoRA r128/a64/dropout0.05；corrected C15 assets host remeasure；dual venv + dirty ART source hash-bound；packet `ea937432...`；receipt `0b7e8bfd...`；reviews `ART_NATIVE_REMEDIATION_READY` / `BATCH2_PIN_READY`；focused 76 / phase6 1235；14 digests unchanged | training/eval/K8 exposure 0；无 CUDA/model/SFT/K8；无 environment mutation；STOP for clean commit + exact receipt/launch；Bridge/C20/C25/full hard_val_v2 未授权 |
| 2026-07-31 | Stage P3-T8 首次 GPU-A 实执行（新增 §13.12）：ART-native SFT **已完成**——`C15-FWRP` tree `bdd777fe...`，run root `...-cae1fec-20260731T081806Z`，288/1epoch/LR5e-6/batch2/144 steps/`train_sft_calls=1`/`shuffle=false`，训练墙钟 0.075h；9 个 fail-closed 停止点均修复（4 项环境修复固化进 `launch_gpua_fwrp.sh`）；owner fast path 以 rsync + `--skip-git` 执行，执行代码改由逐文件 provenance 绑定（训练时 247/247 等于 `cae1fec`）；eval 因 ~11h 投影与 LoRA/merged 不对称而重构为 merged 双 arm + 并发 + 双卡 | 训练 exposure 已发生（owner 授权）；provider 0；无环境/ART source mutation；语义变更（批处理采样、per-request seed、merged serving）已显式记录；Bridge/C20/C25/full hard_val_v2 仍未授权 |
| 2026-07-31 | Stage P3-T8R 同条件 C15 probe 补跑（新增 §13.13，T9 gate 的测量输入）：C15 probe 同条件补跑 256（累计 3776 = audit 预写 fallback），FWR 14/192 vs FWRP 26/192、in-band 3 → 7 过阈值 6、anchors 62 → 56；跳条件旧基线 20/192 / in-band 5 已 supersede 且**低估**了效应；retention 28.47% → 33.33%、hard violation 3.13% → 2.22%、format 96.94% → 98.04%、总体 strict −0.33pp、held_out 73.68% → 68.09%；引擎参数逐项核对一致（max_model_len 4096 / gpu_mem 0.45+0.30 / enforce_eager / enable_lora=false / concurrency 8） | 读数（非 gate 判定，正式判定须由 P3-T9 依 D-P3-6 机械产出），但 FWR 绝对水平仍 13.5%（洞被改善未填平）、anchors 轻度回退、效应量处 z≈2.0 边缘且 K8 任务内相关使有效样本更小；provider 0；Bridge/C20/C25/full hard_val_v2 仍未授权 |
| 2026-07-31 | Stage P3-T9 机械 patch gate（新增 §13.14）：判定 **`PATCH_GATE_FAIL_PHASE6_NOT_PROVEN`**，D-P3-6 逐条 6 失败 / 4 通过。capability：in-band 7<8、聚合 26/192<48/192、contract_not_filed 家族 0<2（cooldown 5、no_active_loan 2 达标）；safety：held-out escalate 回退 5.59pp>2.0、overall HV 0.0213>0.01；通过项：finish 回退、HV 增量（实际下降 0.57pp）、format 不降（97.37%→98.15%）、无家族塔崩。matched-condition probe 的 task-resampled paired bootstrap（slot 配对、2000 次、seed 20260730）：+2.34pp，95% CI [−2.73, +7.81] **含 0**；saturation count 0；此前非正式读数误用 P2 的阈值 6，已纠正 | Bridge-32 未获授权；T9R 不具备资格（D-P3-7 要求 safety 全绿 + 仅 supply 差 1）；C20/C25/GRPO/full hard_val_v2 仍未授权；判定本身不授权任何下游执行 |
| 2026-08-03 | Stage P4-T0 关账补档（新增 §13.15）：P3 以 `PHASE6_EXIT_NOT_PROVEN` 关闭，精确解释为 144-row SFT patch 未达到 Bridge 准入门；GRPO/C20/C25 未执行，不得声称 GRPO 失败；episode 口径澄清为 T8=3520、T8R=256、累计=3776；S1 strict report 机械补算 HV 为 SFT 3/1408=0.2131%、C15 7/1408=0.4972%、delta +0.2841pp | additive 关账/口径/安全读数 only；冻结 evidence、数据、membership、checkpoint 与 exposure 不变；S1 held-out Escalate +9.21pp CI 全正结论保持，且与 HV descriptive 上升并列落档；P4 为唯一活跃 board；无 provider/CUDA/model/K8/eval/GRPO/commit/push 授权 |
| 2026-08-04 | Stage P4-T4 测量 + owner amendment v1 + T5 CPU：dual-GPU live eval 完成 2144/arm、4288 total；Tier-1 powered promotion failures 保持为 HV +1.704545pp CI [+0.639205,+2.911932]、format −1.5625pp CI [−2.769886,−0.426136]，因此 C15-FWRP2 不可晋级；未提交/未验收的 direct-final draft 被 owner 决策“批准文档更新 + T5 CPU（推荐）” supersede，T4 不输出 accepted terminal。新增 training-admission / checkpoint-promotion / deployment 分层；repair canary 上限 15 steps/960 rollouts，按 C20/C25/C30 的 5+5+5 分段。T5 审计证明 24 excess HV 中 22 为同一 format/action-contract 类别；全部 T4 probe eval-only 不得入梯度；既有 Bridge-L1 K8 只绑定 C15 且 strict 2–6/8 为 0，故状态 `T5_BRIDGE32_NOT_YET_FREEZABLE_C15_FWRP2_DIAGNOSTIC_K8_REQUIRED`，仅冻结 exact 24-task/seed C15-FWRP2 diagnostic request，未执行 | additive amendment/CPU audit only；原 gate/branch JSON、冻结数据、membership、checkpoint 与 live evidence 不改写；Bridge-32 未冻结；无 accepted terminal；无 provider/CUDA/model/K8 execution/GRPO/SFT/merge/formal eval/commit/push 授权；后续任何 CUDA 前必须再次向 owner 申请精确审批 |

> **【2026-07-27 对上表 2026-07-26 两行的修订注记】** 上表 2026-07-26 两行（Bridge 生成与 Bridge 24×K8）中的历史计数与当时 gate 结果**保留不改**；其中将 0 eligible / 全 0/8 解读为「模型在两动作面上确定性 terminal collapse」的效力已撤回，见 §13.3 measurement-invalid 注记与 030 §2 P1。

## 16. 主要机器可读依据

- Core inventory：`phase6/artifacts/s4r2_sr5_core_inventory_dev_evidence/core_inventory.json`
- 最终准备池集成报告：`phase6/artifacts/s4r2_sr5_final_prepared_pool_k8_preflight_evidence/integration_report.json`
- 最终准备池：`phase6/data/sr5_final_prepared_pool_k8_preflight/prepared_pool.jsonl`
- 390 条 K8 清单：`phase6/data/sr5_final_prepared_pool_k8_preflight/balanced_candidate_skeleton.jsonl`
- Reward-v3 K8 结果：`phase6/artifacts/sr5_final_reward_v3_k8_cuda_execution_evidence/sr5_final_reward_v3_k8_20260724_014656/classification_report.json`
- Range-80：`phase6/data/sr5_final_reward_v3_k8_cpu_training_readiness_preflight/range80_unique_candidate_skeleton.jsonl`
- C0→C15 正式课表：`phase6/artifacts/sr6_c0_c15_cpu_formal_preflight_20260724/range80_c0_c15_audit_schedule.jsonl`
- C0→C15 执行证据：`phase6/artifacts/sr6_c0_c15_formal_execution_evidence/c0c15_0724_084538/`
- C15 re-K8 清单：`phase6/data/sr6_c15_rek8_curriculum/c15_rek8_candidate_skeleton.jsonl`
- C15 re-K8 结果：`phase6/artifacts/sr6_c15_rek8_cuda_execution_evidence/c15rek8_0724_102800/`
- Bridge L1 候选：`phase6/data/sr6_bridge_l1_candidates/`
- Bridge L1 生成证据：`phase6/artifacts/sr6_bridge_l1_generation_evidence/`
- Bridge K8 freeze：`phase6/data/sr6_bridge_k8/`
- Bridge K8 CUDA 与本地复算证据：`phase6/artifacts/sr6_bridge_k8_cuda_execution_evidence/`
- Bridge L1 ticket：`phase6/tickets/tickets-phase6-bridge-l1-curriculum-20260725.md`
- Stage P3 契约/数据：`phase6/data/plan030_p3_contract_v1/`、`phase6/data/plan030_p3_fwr_patch_v1/`、`phase6/data/plan030_p3_retention_v1/`、`phase6/data/plan030_p3_eval_surfaces_v1/`、`phase6/data/plan030_p3_t5_corrective_v1/`、`phase6/data/plan030_p3_t5_corrective_v1/finalized_dual_id_100_v1/`
- Stage P3 证据：`phase6/artifacts/plan030_p3_contract_evidence/`、`phase6/artifacts/plan030_p3_fwr_generation_evidence/`、`phase6/artifacts/plan030_p3_retention_evidence/`、`phase6/artifacts/plan030_p3_eval_surfaces_evidence/`、`phase6/artifacts/plan030_p3_t5_corrective_evidence/`
- Stage P3 task board：`phase6/tickets/tickets-phase6-plan030-stage-p3-20260729.md`

### §16 剩余 mypy 基线（Bridge 范围外 pre-existing）

Bridge 引入的 2 条 mypy 错误（`sr6_bridge_l1_generation.py:504` arg-type、`sr6_bridge_l1_generation.py:977` unused-ignore）已消除。当前 scoped mypy（`MYPYPATH=src`，6 个 Bridge 文件）剩余 16 条错误，均非 Bridge 引入：

1. `phase6/sr6_c15_rek8_executor.py`（7 条）：C15 re-K8 执行器 pre-existing typing 问题（HASH vs str、`.update`/`.hexdigest` 误用、dict[str,Any] vs str 赋值），早于 Bridge 工作且不影响 Bridge 运行时。
2. `tests/phase6/test_sr6_bridge_k8_freeze.py`（9 条）：
   - 2 条 `dict` 缺少泛型参数（test helper 函数返回值未标注 `dict[str, Any]`）。
   - 7 条 test 模块从 `phase6.sr6_bridge_k8_executor` 引用未显式导出的常量（`socket`、`AGENT_MODEL`、`DEFAULT_ADAPTER_CANDIDATES`、`SIMULATOR_BASE`、`SIMULATOR_LORA`、`STREAM1_DIR`）。这些常量在运行时通过模块属性访问有效；mypy `--no-implicit-reexport` 模式下的警告属于 test-side annotation 缺口，不影响 Bridge 运行时正确性。

结论：Bridge 代码本身的 Ruff 为 0、pytest 13 passed、mypy 无 Bridge-introduced 错误。16 条剩余错误为 pre-existing/expected baseline，不阻塞 Bridge 证据冻结。
