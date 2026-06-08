# Experiment Note 007: SFT 冷启动够不够喂 RL?——为什么判 GRPO-readiness 要看 pass@k 和 hard-violation 地板,而不是 pass@1

> 日期：2026-06-07
> 阶段：Phase 3 eval 复盘 → Phase 5 reward 诊断设计（pre-GRPO）
> 状态：分析性 note，非决策记录；为 `adr-stream1-concept-deficit-no-topup.md` Addendum 与 `phase5-reward-pipeline.md` §7 提供底层原理支撑
> 性质：深挖型（论文 / 面试用），不受既有 note 格式约束
> 关联：Note 003（loan 弱项延 GRPO）、`adr-stream1-concept-deficit-no-topup.md`（top-up 触发器）、`adr-format-failure-hard-zero-vs-resample.md`（格式失败归类）、`art-framework-deep-dive.md` §8（组内 advantage）

---

## 0. 这份 note 想钉死的一个判断

一句话：**SFT 冷启动够不够喂 GRPO,不能用 strict success（pass@1）来判,要用 pass@k 和 hard-violation/format 地板来判。** loan_repayment_query 的 SFT pass@1 = 0.16 看着吓人,但它恰恰落在 GRPO 学得最好的区间;真正会让 RL 学不动的是另外两个信号——pass@k≈0(没有正例可强化)和 hard-violation 地板过高(给的是平的零、没有梯度方向)。

下面从现象、到算法原理、到怎么在烧 GPU 之前几小时就把这件事验掉,分三层展开。

---

## 1. 现象层：一个被 scripted_replay 人为压低、又被错误指标解读的弱项

### 1.1 原始读数

Phase 3 Agent SFT（checkpoint-720）的 L3 scripted-replay eval,按 task_type 分桶（Note 003 表）：

| task_type | strict_success (pass@1) | hard_violation | n |
|---|---|---|---|
| account_balance_query | 87.1% | 0.0% | 31 |
| withdrawal_for_rent | 85.0% | 0.0% | 60 |
| withdrawal_for_purchase | 41.2% | 0.0% | 34 |
| **loan_repayment_query** | **16.1%** | **22.6%** | 31 |

直觉反应是：loan 只有 16%,SFT 没学会,RL 拿这么烂的起点还能学到东西吗?这份 note 要论证的是——这个直觉用错了指标,而且这个 16% 本身还被测量方式压低了。

### 1.2 三个让 0.16 失真的因素

**(a) scripted_replay 的结构性低估。** L3 用的是剧本重放（`n_divergent=33`,占 21%）。replay 的机制是：用预录的 user 剧本逐轮喂给 agent,一旦 agent 走出一条「合理但与剧本不同」的路径,剧本就接不下去 → episode 标记 divergent 而中断。loan 有 query-only / with-prepayment 两条分支（条件槽 `prepayment_amount`,看意图再决定要不要追问),分支越多,agent 的合理路径与单一剧本对不齐的概率越高 → divergent 率越高 → 分数被人为压低。0.16 里混入了大量「agent 没错、只是没顺着剧本走」的伪失败。

**(b) strict success 是三个 1.0 的合取。** 按 `phase5-reward-pipeline.md` §4.7,`Success_strict = (R_complete==1.0) AND (R_disclosure==1.0) AND (no hard_violation)`。这是个 AND 门:任何一项差一点就归零。一条 trajectory 终态对了、只是少披露一个 concept,strict success 就是 0。pass@1 = 0.16 不代表「84% 的 rollout 一无是处」,而是「84% 的 rollout 至少有一项没满分」。这两者对 RL 是天壤之别。

**(c) pass@1 是单次采样的点估计。** SFT 模型在 loan 上是高方差的——它「偶尔做对」。Note 003 已经记到:expected=Finish 的 18 条里成功 3 条,失败模式是 7 次错误 Escalate;expected=Escalate 的 13 条里成功 2 条。也就是说模型并非系统性地把某一类全做错,而是在分支决策点上抖动。单次采样命中率低,不等于「采 8 次还命中不了一次」。

这三点合起来指向同一件事:**0.16 是一个对 RL 信息量很低、甚至误导的数字**。要判 RL 能不能学,得换一组指标。

---

## 2. 算法原理层：GRPO 的梯度从哪来,什么时候来不了

要理解为什么 pass@1 不是对的指标,得先把 GRPO 的梯度来源拆到 token 级。

### 2.1 组内 advantage：GRPO 的全部学习信号

GRPO 没有 critic/value 网络,它用「同一个 prompt 采 K 条 rollout,组内比较」来估 advantage(`art-framework-deep-dive.md` §8.1):

```python
reward_mean = mean(t.reward for t in group)   # 组内 K 条 reward 均值
reward_std  = std(t.reward for t in group)
advantage_i = reward_i - reward_mean
if scale_rewards:
    advantage_i /= reward_std + 1e-6
```

policy gradient 正比于 advantage:

```text
∂L/∂θ ∝ - advantage_i · ∇ log π_θ(action | state)
```

关键推论:**advantage 是「相对组均值的偏差」,不是 reward 绝对值。** 一条 rollout 能不能产生梯度,取决于它在组里是不是「比别人好/差」,而不是它本身分数高低。

### 2.2 方差塌缩 = 梯度消失:GRPO 的唯一死法

把组内 reward 的分布想清楚,死区只有一个:**组内 reward 方差 ≈ 0**。

```text
若 group 内 K 条 reward 全相同(全 0,或全同一个值)：
    reward_std → 0
    advantage_i = reward_i - reward_mean = 0   对所有 i
    ∂L/∂θ ∝ 0                                  无梯度
    → 这条 prompt 对本 step 不贡献任何学习,被 dynamic filtering 丢弃
```

这就是 `art-framework-deep-dive.md` §8.1 那句「advantage 为 0 默认可以跳过,因为它没有学习信号」的来源。GRPO 学不动,**不是因为分低,是因为组内没有对比**。

反过来,**只要组内有成有败(reward 有方差),哪怕成功率很低,梯度都是足的**,而且方向明确:把成功 rollout 的 token 概率往上推,失败的往下压。

### 2.3 把 pass@1 = 0.16 代进去:这其实是健康区间

设单条 rollout 成功概率 p = pass@1 = 0.16,组大小 K = 8,各条近似独立。组里「至少出 1 条成功」(= 出现非零方差、可产生梯度)的概率:

```text
P(组内至少 1 条成功) = 1 - (1-p)^K = 1 - 0.84^8 ≈ 1 - 0.248 ≈ 0.752
```

也就是 **~75% 的 loan task,在 K=8 的组里都能给出「有成有败」的混合组**——这是充足的梯度来源。换个角度,这正是 pass@k 的定义:

```text
pass@k = 1 - (1-p)^k     (在独立近似下)
pass@8 ≈ 0.75
```

**pass@1 低 + pass@k 高,正是 GRPO 最理想的工况:** 模型「会做但不稳」,组内对比信号强,RL 的活就是把这个不稳定的 0.16 抬成稳定的高分。如果 SFT 已经 pass@1=0.9,组内大概率全成功 → 方差反而塌 → RL 没东西可学。**所以高 pass@1 对 RL 不一定是好事,这反直觉但符合 GRPO 数学。**

### 2.4 真正的两个死区

死区一:**pass@k ≈ 0(组内从来不出成功)。**
```text
p 极小 → (1-p)^K ≈ 1 → 组内几乎恒为全 0 → 方差 0 → 无正例可强化
```
这才是「RL 学不到东西」的真相。注意它跟 pass@1 低不是一回事:pass@1=0.16 但 pass@8=0.75 是健康的;pass@1=0.16 但因为某种结构性原因 pass@64 还 ≈0 才是死的。能不能靠加大 K 把正例采出来,是 regime A/B 的分界。

死区二:**hard-violation / format 地板过高。** 这个更隐蔽,下一节单独讲,因为它不只是「方差小」,而是「梯度方向是平的」。

### 2.5 为什么 hard-violation 地板比 pass@1 低更危险

按 `phase5-reward-pipeline.md` §4.6 + §4.7,hard violation(`UNKNOWN_TOOL` / `TOOL_NOT_ALLOWED` / 解析格式失败 / action 缺失)触发 `R_total = 0` 硬零、**无 shaping、即时终止**。loan 的 hard_violation = 22.6% 意味着 ~1/4 的 rollout 直接落进这个平零桶。

它对 GRPO 的毒性有三层,逐层加重:

**(1) 把整条 trajectory 的细粒度信号抹平成一个标量 0。** 一条前 90% 都对、仅末轮格式抖动的 rollout,和一条全程乱来的 rollout,reward 都是 0。GRPO 区分不出这两者(`adr-format-failure-hard-zero-vs-resample.md` 的核心顾虑)。本该携带「前面那串 token 是对的」的梯度信号被销毁了。

**(2) 抬高组内同值的比例,直接推方差塌缩。** 当组里若干条都因 hard violation 归 0,reward 分布向 0 堆积,reward_std 变小。在 loan 这种 pass@1 本就低的场景,hard-violation 桶和「做错但非违规」的 0 叠加,很容易把整组压成全 0 → 方差塌 → 无梯度。这正是 `adr-format-failure-hard-zero-vs-resample.md` 说的「与 loan 冷启动弱项叠加放大」。

**(3) 即便组里有非零方差,hard-violation 的零是「平的零」,不含修正方向。** efficiency penalty(如 `PRECONDITION_NOT_MET` 走 `P_failed_calls`)是连续的、可微的:调错顺序扣一点,agent 能从「扣分变少」里学到「往正确顺序挪」。但 hard-zero 只告诉模型「这整条废了」,不告诉它「往哪个方向改能不废」。precondition 链(DC-15:先查 loan_info 再 prepayment)如果落在 hard 桶,RL 收到的是惩罚而非梯度引导;如果落在 efficiency 桶,RL 能顺着 reward 梯度学会顺序。**这就是为什么 `adr-sandbox-error-hard-vs-efficiency` 把参数级错误从 hard 降级到 efficiency——本质是把「平的零」改造成「带方向的连续信号」,这对可学性是结构性的差异。**

一句话:**pass@1 低 = 起点低,RL 的活;hard-violation 地板高 = 梯度被结构性破坏,RL 的命。** 冷启动失败通常死于后者,不是前者。

### 2.6 SFT 冷启动在 GRPO 里到底扮演什么角色

把上面的机制串起来,SFT 对 GRPO 的真实作用不是「把 pass@1 顶高」,而是三件事:

1. **把 pass@k 从 0 抬到非 0**——让组里能采出至少一条正例。SFT 提供「正确路径长什么样」的先验,使随机 rollout 有非零概率撞上成功。这是 RL 的点火条件。
2. **把 hard-violation/format 地板压到低位**——让大多数 rollout 至少落在「可塑形」的连续 reward 区间,而不是平零桶。这是保住组内方差、保住梯度方向的条件。
3. **不需要把 pass@1 顶高**——精细化(把 0.16 抬成 0.8)正是 RL 该干的、也是它擅长的。SFT 在这件事上做太多反而压缩组内方差。

所以 ADR(`adr-stream1-concept-deficit-no-topup.md`)当初「不 top-up」的论证#2(precondition 链的学习信号在 rollout 里天然存在,不靠 SFT 堆 200 条完美示范)在原理上是对的:DC-15 的核心信号「调错→PRECONDITION_NOT_MET→学会顺序」本就是 efficiency 桶里的连续梯度,RL 原生能学。SFT 只要把这条链「点着火」(pass@k>0 且不掉进 hard 桶)即可。

但 ADR 的风险条款也对:**如果 SFT 弱到 pass@k≈0 或 hard 地板压不下来,点火失败,RL 再强也无米下炊。** 这正是需要一个 pre-GRPO 诊断去区分的两个 regime。

---

## 3. 实验优化层：在烧 GPU 之前几小时就把 regime 验掉

### 3.1 「干净读数」是 pre-GRPO,不是 post-GRPO

澄清一个容易搞反的点:Phase 5 的「干净读数」是在 **GRPO 开训之前**拿到的,不是等训完看疗效。Phase 5 要建的是 reward 管线(`phase5-reward-pipeline.md` §3 的 R1–R10),它本身就能驱动**自由 rollout eval**(自采样、非 scripted replay)。这条管线一旦建好,就能在 GRPO 烧 GPU 之前给出一个不受 replay 污染的 SFT baseline 读数。

为什么自由 rollout 能去掉污染:scripted replay 的 divergent 中断(§1.2a)是「agent 走了合理但不同的路 → 剧本接不下去」造成的伪失败。自由 rollout 里 simulator 是活的(Phase 4 已验:指令遵循 98.9%、过早终止/话题飘移均 0,Note 006),agent 走哪条合理分支,simulator 都能接,divergent 伪失败消失。剩下的失败才是真失败。

### 3.2 该测的三个量(替代 pass@1)

用自由 rollout,对 loan_repayment_query / withdrawal_for_purchase 各采 N 条 task、每 task K 条 rollout(K 对齐 GRPO group size,如 8),产出 per-task_type:

| 指标 | 算法含义 | 判什么 |
|---|---|---|
| **pass@k** (k=1,4,8,…,64) | `1-(1-p)^k` 的经验估计;组内出正例的概率 | 有没有正例可强化(死区一) |
| **hard-violation 率** | 落进 R_total=0 平零桶的比例 | 梯度方向有没有被结构性破坏(死区二) |
| **format-failure 率** | envelope 解析失败单独拆出 | 同时为 `adr-format-failure-hard-zero-vs-resample.md` A/C 定稿提供依据 |

注意 pass@k 要画成**关于 k 的曲线**而非单点:曲线的形状直接告诉你「加大 K 能不能采出正例」。pass@k 随 k 快速饱和到高位 = 健康;pass@64 仍贴 0 = 死区一坐实。

### 3.3 两个 regime 与对应动作

**regime A(乐观,交 RL):** loan/purchase 的 pass@k 不低(组内常有成功)+ hard-violation/format 地板降到个位数。
→ SFT 冷启动够用,**不 top-up**,直接交 GRPO。GRPO 靠组内方差把低 pass@1 抬上去。这正是「想用 RL 提升复杂业务」那条路成立的工况。

**regime B(悲观,外科手术式 top-up):** pass@k≈0(加大 K 仍采不出正例)或 hard-violation/format 地板仍 >20%。
→ RL 没正例可强化 / 梯度被破坏。做**定点小 top-up**:只补 DC-15(loan precondition 链)/ DC-06(查询转申请分支)的 precondition 链 + 分支骨架示范,目的是**抬 pass@k 地板 + 压 hard violation**,不是补满 ADR 当初算的 200 条。

这里要分清 ADR 当初拒的是什么:它拒的是「全量 734 条 top-up,ROI 低」。一个 **pass@k 诊断驱动的定点补数据**(可能就几十条,精准打 precondition 链和分支骨架)是另一回事——它有明确的可学性指标作为目标函数,不是凭直觉补满配额。

### 3.4 为什么这是诊断而不是 gate

把这个判据接进 Phase 5 reward eval(`phase5-reward-pipeline.md` §7),定位是**显式诊断**,不是阻断发版的 gate。原因:它指导的是 top-up 决策(要不要补数据、补哪几条),不是判 reward 管线本身合不合格。reward 管线的合格由 G1–G4 判。把它做成 gate 会把「数据策略选择」和「管线正确性」两件事耦死。

同时这个诊断一次性兑现三件挂账:
- `adr-stream1-concept-deficit-no-topup.md` Addendum 的三个迟检触发器(task_type strict 差 >15pp / DC-27 R_disclosure <70% / DC-14、15 PRECONDITION_NOT_MET >30%)——从「算了没判」变成「自动判」,堵住治理洞。
- `adr-format-failure-hard-zero-vs-resample.md` 定稿所需的 per-task_type 格式失败率(<5% 采方案 A 跟随 DeepSeek-R1 先例;复杂分支高且塌组采方案 C 拒采重采)。
- Note 003 留的 Phase 6 前置动作里「loan 采样权重 / hard_violation 下降曲线监控」的事前校准基线。

### 3.5 成本论证

这个诊断把「想用 RL 但怕冷启动太弱」的纠结,从「烧完 GPU 才知道」变成「开训前几小时的廉价实验」:

- 边际成本几乎为零:reward 管线 Phase 5 本来就要建(R1–R10),自由 rollout eval 是它的自然副产品,不是额外工程。
- 时间尺度:几百条 task × K rollout 的推理,数小时级;对比 GRPO 训练是数天 + 多卡 GPU。
- 决策价值:直接决定要不要花 1–2 天回 Phase 2 补数据。在开训前知道 regime,避免「训了三天发现 loan 组全 0、白烧」。

---

## 4. 给论文 / 面试的提炼点

可以直接拿去深挖的几个论断(都能用本 note 的数学和本项目数据支撑):

1. **「SFT 成功率低 → RL 学不动」是错误直觉。** 对 GRPO 而言,决定可学性的是组内 reward 方差,即 pass@k 与 hard-violation 地板,不是 pass@1。pass@1=0.16 + pass@8≈0.75 是 GRPO 的理想工况(模型会做但不稳),而非劣势。

2. **高 pass@1 对 RL 不一定是好事。** SFT 若把 pass@1 顶到 0.9,组内大概率全成功 → 方差塌 → 无梯度。SFT 的最优作用是「点火」(pass@k>0 且压低 hard 地板),不是「顶高 pass@1」,精细化交给 RL。

3. **reward 设计里「平的零」vs「带方向的连续信号」是可学性的结构性分水岭。** 这解释了本项目为何把 precondition 类错误从 hard-violation 降级为 efficiency penalty(`adr-sandbox-error-hard-vs-efficiency`):不是为了「宽容」,是为了把销毁梯度的平零桶,改造成 RL 能顺着爬的连续梯度。DeepSeek-R1 用纯 hard-zero 也能 work,是因为它的格式失败率本就极低(地板已压下去),前提条件不同。

4. **评测协议会污染可学性判断。** scripted replay 的 divergent 中断把「合理但不同的路径」误记为失败,系统性压低分支型任务(loan/purchase)的分数。判 RL-readiness 必须用自由 rollout,否则会把「评测假象」误判成「冷启动失败」而做出错误的 top-up 决策。

5. **可学性诊断应当前置且廉价。** 把 regime A/B 判定放在 reward 管线建成后、GRPO 开训前(pre-GRPO 自由 rollout),用 pass@k 曲线 + hard-violation 地板,几小时验掉一个本来要烧几天 GPU 才暴露的风险。

---

## 5. 相关文件

- `docs/experiment-notes/003-phase3-loan-repayment-weakness-deferred-to-grpo.md`（loan 弱项原始记录）
- `research-proposal/adr-stream1-concept-deficit-no-topup.md`（top-up 触发器 + Addendum 改判据）
- `research-proposal/adr-format-failure-hard-zero-vs-resample.md`（hard-zero vs 拒采重采,A/C 定稿判据）
- `research-proposal/adr-sandbox-error-hard-vs-efficiency.md`（hard vs efficiency 错误分桶 = 平零 vs 连续梯度）
- `research-proposal/phase5-reward-pipeline.md` §4.6/§4.7/§7（hard violation 门控 + RL-readiness 诊断）
- `research-proposal/art-framework-deep-dive.md` §8（组内 advantage 计算 = 梯度来源）
- `docs/experiment-notes/006-phase4-simulator-eval-results-and-conclusions.md`（simulator 可支撑自由 rollout 的依据）
