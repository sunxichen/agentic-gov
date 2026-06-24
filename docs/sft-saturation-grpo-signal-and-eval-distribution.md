# 学习笔记：强 SFT 基线下,RL 的价值在哪、怎么测、怎么讲

> 性质：学习/深挖型笔记(面试 / 论文叙事用),不是 experiment note 也不是 ADR。
> 缘起：2026-06-23 围绕"phase6_full_grpo run 的 ~0.94 drop"做完根因分析后,延伸出一串更本质的问题——
> SFT 看起来已经很强,那 RL 的价值怎么凸显?eval 数字哪个算数?训练分布合理吗?这份笔记把这些
> 问题、分析和结论沉淀下来。
> 权威记录在别处,本笔记只做**综合 + 教学**,不重复细节:
> - 根因与修法:`docs/experiment-notes/021-phase6-grpo-fullrun-throughput-and-droprate-investigation.md`
> - 采样修复决策:`research-proposal/adr-phase6-grpo-sampling-frontloading-and-loan-escalate-floor.md`
> - loan 弱项延至 GRPO:`docs/experiment-notes/003-phase3-loan-repayment-weakness-deferred-to-grpo.md`
> - pass@k vs pass@1 判 RL-readiness:`docs/experiment-notes/007-sft-coldstart-vs-grpo-readiness-passk-analysis.md`

---

## 0. 一句话主线

**"SFT 已经很高了"往往是被简单/高频桶平均出来的假象;RL 的价值不在抬高聚合均值,而在硬桶成功率、
安全红线、边界判断这几条刀刃上——而且要用对指标(分桶 + pass@k + hard-violation 地板)才看得见。**

---

## 1. 教训一:聚合 strict success 会骗人,要分桶看

我们一度以为 SFT 已经到 0.81、"很好了"。但 0.81 是 **Phase 6 in-distribution val(K=1)** 的聚合数,
按桶拆开是**双峰**:

| 桶 | val strict | 性质 |
|---|---|---|
| account_balance / rent / 各 Escalate / Refusal(占 ~70%+) | ≈0.85–1.0 | SFT 模仿即饱和 |
| **loan / Finish** | **0.25** | 真正难,头部空间最大 |
| purchase / Finish | 0.735 | 中等 |

rent 单桶就占池子 41%、且 strict 0.98,把均值硬生生拖高。**正确的读法不是"SFT 准确率高",而是
"SFT 在能靠模仿解决的场景上饱和,在需要消歧 / 错误恢复 / 边界判断的硬尾巴上塌掉"。** 这正是模仿学习
该有的形状。

> Lesson: 任何"平均成功率"在桶不均衡时都系统性高估能力。报告与决策都该落在**分桶 / 分难度**上。

---

## 2. 教训二:in-distribution val ≠ 最终标准,要看 frozen eval_holdout

`phase3/.../split_report.json`:train / val / eval_holdout = 0.92 / 0.05 / 0.03,是**同一个 Phase 2
合成池的 family-level 三向切分**(family 互斥,无实例泄漏)。三者的身份不同:

- **val**(5%):同分布、同合成管线的留出 dev 信号,训练时监控用。
- **eval_holdout**(3%):**冻结的最终测试集**(不参与 dev 决策),且被**刻意做均衡**(task_type 38/22/20/20,
  而 train 是 48/28/13/10)。

两个数字差很多,且都能用加权平均算回来:

| 口径 | 整体 strict | 为什么 |
|---|---|---|
| Phase 6 val(K=1) | **0.81** | rent 重(55%@0.98)抬高 + reward-pipeline 口径较宽松 |
| Phase 3 eval_holdout(L3 scripted replay) | **0.62** | 均衡(loan 占 20%@0.16)+ scripted replay 有 21% divergent 压低 |

eval_holdout 的 L3 分桶(checkpoint-720):

| task_type | strict | hard_violation |
|---|---|---|
| account_balance | 0.87 | 0 |
| rent | 0.85 | 0 |
| purchase | 0.41 | 0 |
| **loan_repayment** | **0.16** | **0.226** |

> Lesson 1: **训练时盯的 val 会高估泛化**(它同分布、且常常分布更偏易)。最终结论必须落在 frozen、
> 均衡的 eval_holdout 上。
> Lesson 2: 但 eval_holdout 仍是**同一合成管线的 in-distribution 测试**,不是外部 / 真实世界测试——
> 三者共担 Phase 2 的任何系统偏差。这点写论文要诚实声明。
> Lesson 3: 口径(K=1 reward-pipeline vs L3 scripted replay)本身会差出一截,scripted replay 的
> divergent 会人为压低多分支任务(如 loan)。比较任何两个 eval 数字前先对齐口径。

---

## 3. 教训三:判 RL 能不能学,看 pass@k 和地板,不看 pass@1

loan 的 SFT pass@1 = 0.16 看着吓人,直觉是"起点太烂,RL 学不动"。**这个直觉用错了指标。** GRPO 的全部
学习信号来自**组内方差**(同一 scenario 采 K 条,advantage = reward − 组均值):

- 方差在 pass-rate **≈ 0.5** 时最大 → 学得最快;
- pass-rate **≈ 1**(饱和):组内全对、零方差 → 零梯度 → 被 dynamic filter 丢;
- pass-rate **≈ 0**(死地板):组内全错、也零方差 → 同样无梯度方向。

所以会让 RL **真正学不动**的是两个信号:**pass@k ≈ 0**(没有正例可强化)和 **hard-violation 地板过高**
(给的是平的零)。loan 的 0.16 恰恰是**高方差("偶尔做对")**、不是死地板——它落在 GRPO 学得最好的区间。

> Lesson: pass@1 是单次点估计,对 RL 信息量低甚至误导。判 GRPO-readiness 用 **pass@k + hard-violation /
> format 地板**。烧 GPU 前几小时就能用这组指标把"能不能学"验掉(详见 note 007)。

---

## 4. 教训四:"drop 高"不等于"奖励饱和"——区分采样饱和与奖励饱和

正式 run 的 ~0.94 drop,第一直觉是"策略在训练集上饱和了"。但真相是**采样顺序 bug**:
`loan_escalate_min_fraction=0.20` 把 loan+Escalate 单元堆到池子**最前面**(floor 同时被误用成排序键),
`select_step_scenarios` 又**顺序消费**,于是 36 步只采到了**唯一饱和的那个角落**(loan+Escalate,
val strict=1.0)。策略并没有在整个训练集上饱和——它只是**只被喂了饱和的那一角**。

诊断的几个关键动作(方法论本身值得记):
1. **三路交叉验证**:实际落盘 rollout(100% loan / 91% reward=0.8)+ 权威 history.jsonl(drop 0.941)+
   本地池子重建(首个非 loan 在 step 41)。
2. **识破日志偏置**:trained step 只落盘"幸存组",fully-dropped step 落盘全部 8 组 → 从 parquet 重建
   的 per-step drop 会低估,权威序列在 history.jsonl。
3. **把 precision 做到代码行**:`rl_task_pool.py:190–217` + `train_grpo.py:102`。

> Lesson: drop_rate 高有两种完全不同的病因——**没采到信号**(采样)vs **采到的没有方差**(奖励/数据)。
> 先证明你**采了什么**,再谈饱和。

---

## 5. 教训五:reward 的"天花板数值"对 GRPO 是错的关注点

两个常见误判,都和 reward 数值有关:

- **天花板不是统一的 0.8。** `r_escalate` 只在 expected=Escalate 时得分,所以 Escalate 任务上限 0.80、
  Finish/Refusal 上限 0.75。run 看到的 0.8 只是因为它恰好只训了 Escalate。
- **把 max reward 缩放到 1.0"更符合常理"——对 GRPO 是空操作。** advantage 是组内相对量
  `(r − mean)/std`,对所有 reward 乘常数:全 0.8 的组变成全 1.0,**仍是零方差、仍被丢**。drop 一点不变,
  却破坏与 SFT 基线的可比性、且偏离 proposal。

> Lesson: GRPO 关心的是 reward 的**组内方差/区分度**,不是绝对量级。要帮 GRPO,该做的是**拉开顶部**
> (让"完美且快" > "完美但慢",在成功样本内部也造方差),不是把上限数字乘大。这两者天差地别。
> (reward shaping 这条已 park,留待专门讨论。)

---

## 6. 教训六:训练分布对 SFT 合理 ≠ 对 RL 合理

train = rent 48% / loan 28% / purchase 13% / balance 10%。问题:

1. **近一半是 rent**,而 rent 是最饱和的桶 → 对 RL,约一半 gather 预算砸在会被丢的近饱和数据上。
2. 最高价值的 **loan/Finish 只占 18%**。
3. train 比 eval_holdout **更偏斜**(eval_holdout 均衡)→ 轻度 train/eval 失配:在 rent 重的目标上优化,
   却在均衡集上验收。

数据本身没错(对 SFT 是合理的频率镜像);**直接喂给 GRPO 不合理**。**修法是采样层重加权(variance-aware
oversampling),不是重造数据。**

### 配套警惕:重加权别走另一个极端(只学超难)

担心"过采样把中等可提升的桶饿死、只学超难"是合理的,但**正确设计天然避免它**:按**实测组内方差 /
K=8 drop** 加权(而非"越难越采"),自动瞄准 p≈0.5 的**可提升前沿**,同时避开饱和(p≈1)**和**不可学(p≈0)
两个极端。护栏:过采样比例设上限、每个非饱和桶留比例基线、逐桶 val 监控防退化。

> Lesson: 分布"合理"要分对象问——对模仿(SFT)和对探索(RL)的"合理"不是一回事。RL 的数据问题
> 优先用**采样**解决,不是用**重造数据**解决。

---

## 7. 怎么把这个故事讲好(面试 / 论文)

**别把卖点定成"RL 在聚合 strict success 上超过 SFT"**——这个 delta 在强基线下可能只有几个点,容易被
质疑"提升不显著"。换成三条更硬、更诚实的线:

1. **方法论闭环**(始终成立,与最终 delta 无关):可验证沙盒 + 分解式终局 reward + golden_final_state
   自动终态校验 + contrast pair + dynamic filtering 的完整可复现训练/评测框架。
2. **一个 nuanced 的科学问题**:"在一个已经很强的 SFT 基线上,RL 在**哪里**、以**多大代价**提供价值?"
   用**分桶 / 分难度的 delta + contrast-set 区分度 + hard-violation 下降曲线**回答,而不是一个聚合数。
   主图就是成对柱状(SFT vs RL per-bucket),不是一个聚合条。
3. **诊断深度**(面试尤其吃):0.94 drop = 采样顺序 bug 的证据链——三路交叉验证、池子重建、precision
   到代码行、区分采样饱和 vs 奖励饱和、识破 0.8/0.75 天花板、论证 reward 缩放对 GRPO 是空操作。

**诚实加分项**:主动说"in-dist val 0.81 高估了泛化,我们以 eval_holdout 0.62 + 难度重加权为准",比拿
被简单桶稀释的聚合数当卖点更可信,也顺势解释了为什么聚合 strict success 不是合适的头条指标。

**叙事总线**:"单事项上 SFT 已在简单/高频场景饱和,所以本工作的价值不在刷高平均成功率,而在
(a) 一套让 RL 边际价值可被定位的可验证训练/评测框架,(b) 实证 RL 把硬桶成功率与安全红线同时拉到门槛,
(c) 沿途暴露并修复了 GRPO 训练信号被采样顺序掏空的工程陷阱。"

---

## 8. 一页速记(回顾用)

- 聚合成功率会骗人 → 永远分桶看。
- 训练时的 val 会高估 → 结论落在 frozen、均衡的 eval_holdout;但它仍是 in-distribution。
- 判 RL 能不能学 → pass@k + 地板,不是 pass@1;GRPO 信号在 p≈0.5 最强,p≈0/1 都无梯度。
- drop 高 → 先分清"没采到信号"还是"采到的没方差"。
- GRPO 看 reward 的**方差/区分度**,不看绝对量级;缩放是空操作,拉开顶部才有用。
- 分布对 SFT 合理 ≠ 对 RL 合理;RL 数据问题优先用采样重加权,且按方差而非难度,别走"只学超难"的极端。
- 故事讲"RL 价值在哪条刀刃上 + 诊断深度",不讲"平均涨了几个点"。
