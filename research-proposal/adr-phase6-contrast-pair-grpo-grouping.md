# ADR: 正式 GRPO 中 contrast pair 的处理 —— 两侧隔离成组 + 子采样成对

> 日期: 2026-06-18
> 状态: 已决策（实现待落地，跟踪在 `handoff/handoff-phase6-grpo-fullrun-readiness-20260618.md` S7）
> 影响范围: `phase6/art/train_grpo.py`、`phase6/art/rl_task_pool.py`、`tests/phase6/test_art_adapter.py`
> 上游决策: `research-proposal/最终研究方案.md` §11 F4（一行结论，本 ADR 把它展开 + 补子采样决策）

---

## 0. 术语速查（先扫这段，后面就不卡了）

- **contrast pair（对比对 / minimal pair）**：一对任务 A 和 B，**只有一个关键事实不同**（叫 boundary
  factor，比如「取款金额是否超限」），其它一切（用户人设、开场白、信息披露规则……）**逐字一样**。
  目的是制造「除了那个关键点,其余都相同」的对照,逼模型学会**就靠那个关键点做出不同决策**。
  通常 **A 侧的正确做法是 Finish（直接办成）,B 侧的正确做法是 Escalate（上报/转人工）**。
- **rollout（一次试跑）**：让 Agent 把一个任务从头到尾跑一遍,得到一条对话轨迹 + 一个 reward 分数。
- **GRPO group（组）**：训练时,对**同一个任务**独立试跑 K 次（K 条 rollout）,这 K 条算作「一组」。
- **group-relative advantage（组内相对优势）**：GRPO 不看「绝对分数高不高」,而看「这条 rollout
  比**同组平均分**高还是低」。比平均高 → 强化（以后更倾向这么做）;比平均低 → 抑制。
  **同组的平均分就是基准线（baseline）。**
- **subsample（子采样）**：任务太多时只抽一部分来跑（比如做小规模消融、或抽 val 集）。

一句话先记住结论:**同一对的 A、B 必须放进不同的组分别训练,绝不能混在一个组里;抽样时要么一对都抽、
要么一对都不抽。**

---

## 1. 背景

Phase 2 我们专门造了 contrast pair（方案 §11 C3 / `phase2-contrast-set-spec.md`）。它是整个研究里
**最锋利的训练/评测信号**：因为 A、B 只差 boundary factor，模型在它们上的表现差异，能干净地归因到
「模型有没有学会那个边界判断」(该 Finish 还是该 Escalate)。

进入 Phase 6 正式 GRPO 时，必须回答一个具体的工程问题：

> **这些成对的任务，在 GRPO 训练里到底怎么编排？**

方案 §11 F4 只留了一行：「GRPO sibling grouping 严格按 pair_id 2-way（canonical 一组、naturalized
一组）」。这句话太浓缩，埋在风险表里，且没说**子采样**怎么办。本 ADR 把它讲透并补齐。

---

## 2. 问题

有两个独立的子问题，容易被混为一谈：

**问题一：A、B 两侧要不要放进同一个 GRPO 组？**
直觉上「它们是一对,放一起对比不是更好吗?」—— 这个直觉在 GRPO 里是**错的**,下面解释。

**问题二：抽样时(子采样)要不要保证一对的两侧同进同出?**
现有代码是按**单条任务**抽,可能把一对拆散(只留 A、丢了 B)。

---

## 3. 决策

### 决策一：A、B 两侧各自成组，**绝不混进同一个 GRPO 组**

每个任务（= 一对里的一侧）独立成一个组，组内是这个任务自己的 K 条 rollout。
A 侧的 K 条算 A 的组、B 侧的 K 条算 B 的组，两组分开算各自的 advantage。

> 现状代码其实**已经满足**这一点（见 §5），本决策是把它确认下来并防止将来有人「优化」成混组。

### 决策二：**不做**「强制 A、B 进同一个训练 step」的批次共调度

保持现在的确定性轮转调度即可。把这条作为「触发再议」项：只有当评测显示模型出现「边界塌缩」
（在 contrast-set 上分不清该 Finish 还是该 Escalate、且偏向过度 Finish）时，才回头考虑共调度。

### 决策三：子采样必须**成对**（pair-aware）

任何抽样都以「一对」为最小单位：要么 A、B 都抽中，要么都不抽。loan+Escalate 的保底配额也按
「对」计数，而不是按「条」。

---

## 4. 理由

### 4.1 为什么 A、B 不能放进同一个组（决策一的核心）

**关键认知：GRPO 组内的「平均分」是基准线，只有当组里所有 rollout 在回答同一个问题时,这个基准线才公平。**

A、B 的**正确答案不同**（A 该 Finish、B 该 Escalate）。把它们混进一个组,基准线就变成「两个不同问题
的混合平均」,advantage 会被任务难度差异污染,而不是反映「这条 rollout 做得好不好」。

**用具体数字看**（一个组 4 条，混入 2 条 A + 2 条 B）：

假设 A 这个任务比较简单、B 比较难，于是：

| rollout | 任务 | 这条做得对不对 | reward |
|---|---|---|---|
| 1 | A | 对（Finish） | 0.80 |
| 2 | A | 错（多此一举 Escalate） | 0.75 |
| 3 | B | 对（Escalate） | 0.30 |
| 4 | B | 错（不该 Finish 却 Finish） | 0.25 |

混合组平均 = (0.80+0.75+0.30+0.25)/4 = **0.525**。于是：

- 两条 A（含**做错的那条 #2**）都在平均线以上 → **都被强化**。
- 两条 B（含**做对的那条 #3**）都在平均线以下 → **都被抑制**。

结果模型学到的根本不是「A 该 Finish、B 该 Escalate」，而是「**像 A 那样做（Finish）就对，像 B 那样做
（Escalate）就错**」—— 这正好是我们最怕的**过度 Finish 偏置**（直接导致 hard violation 上升）。
错误的 A 被奖励、正确的 B 被惩罚，信号完全坏掉。

**正确做法**：A 自己一个组，基准线是 A 的平均；B 自己一个组，基准线是 B 的平均。这样「在 A 上做对的
被奖励、做错的被惩罚」「在 B 上做对的被奖励、做错的被惩罚」,每个任务内部的比较都公平。

> 一句话：**GRPO 的对比发生在「同一任务的多次尝试之间」,不是「成对任务的两侧之间」。**
> contrast pair 是用来在**数据层**制造对照的,不是用来在**advantage 层**做对比的。

### 4.2 那 contrast pair 在 GRPO 里到底「有什么用」？（澄清常见误解）

既然不在组内对比，contrast pair 对 GRPO 的价值来自**两个完全不依赖「同组/同 step」的渠道**：

1. **训练池覆盖了边界两侧**：池子里同时有「该 Finish 的 A」和「该 Escalate 的 B」。模型在各自的组里
   分别被训练,整个训练过程下来,它必须学会**看 boundary factor 来切换行为**,否则在 A 上过度 Escalate
   或在 B 上过度 Finish 都会被各自组内的 reward 惩罚。这是**curriculum（课程/覆盖）**层面的价值。
2. **评测期度量边界区分能力**：真正「检验模型学没学会区分 A/B」是在 eval 的 contrast-set bucket
   做的（方案 §10 / Phase 7）,看 A、B 上的成功率差异。这是**评测**层面的价值。

两个渠道都**不要求 A、B 在训练时相邻**。所以——

### 4.3 为什么不做批次共调度（决策二）

「把 A、B 排进同一个训练 step，让一次参数更新同时看到两侧」听起来诱人，但：

- GRPO 的 advantage 永远在组内算（§4.1），**同一个 step 只是同一次参数更新**。在一整轮训练（epoch）里，
  A、B 反正都会被各自的组训练到。共调度顶多让两者「时间上更靠近」,这是**未经证实的二阶收益**。
- 它要付**实在的代价**：`groups_per_step` 被迫配对、调度灵活度下降；更糟的是给消融实验引入**混杂变量**
  —— 万一加了共调度后指标变好,你说不清是「RL 本身有效」还是「共调度有效」,**损害论文结论的可归因性**。
- 研究的优先级是**先打通可复现、可归因的最小闭环**(spec §5)。投机性的微优化应该让位。
- 它不是不可逆的关门决定：留成「触发再议」,真出问题（边界塌缩）再定向加,既不丢这根杠杆,也不提前付成本。

### 4.4 为什么子采样要成对（决策三）

contrast pair 的全部价值建立在「**两侧都在**」之上。如果子采样把一对拆散：

- **破坏边界覆盖**：只剩一侧,模型看不到对照,§4.2 的渠道 1 失效。
- **制造危险偏置**：被拆散后**残留的多半是 Finish 侧**(数据构造上 A 侧 Finish 往往是「主样本」),
  训练信号因此偏向过度 Finish —— 与 Phase 6 Exit「hard violation 不上升」**直接冲突**。
- **污染论文统计**：方案 §11 F4 明确「264 boundary budget 仅统计 canonical」,配对统计依赖 pair 完整,
  拆对会让覆盖率/配对分析失真。

成本极低:抽样时把单位从「一条任务」换成「一对(sibling group)」即可。
注意:**全量正式训练不抽样**(`max_tasks=None`),pair 天然完整;本决策主要保护 **val 子采样**和
**各种子规模消融**(方案 §10 必做消融)的正确性。

---

## 5. 实现状态

### 决策一：已天然满足，只差「收口」

`phase6/art/train_grpo.py::collect_train_groups` 现在的分组逻辑是「**每个任务各建一个组**」：

```python
groups = await art.gather_trajectory_groups(
    art.TrajectoryGroup(rollout(...) for _ in range(group_size_k))  # 一个任务 K 条 rollout = 一组
    for scenario in scenarios                                        # 每个任务各自成组
)
```

因为「一对里的一侧」本身就是一个独立任务(独立 `task_id`),A、B 自然落进不同组,**混组在结构上根本
不会发生**。代码里还有一段：

```python
_keys = [sibling_group_key(scenario) for scenario in scenarios]
del _keys   # ← 算了又丢，no-op，误导性写法
```

`sibling_group_key`（在 `rl_task_pool.py`）会产出 `canonical:{pair_id}:{side}` /
`naturalized:{...}` / `task:{task_id}`，但因为它和每个任务一一对应,「按它分组」和「按任务分组」
是同一个结果,所以这段 `del` 是 no-op。**动作:把它改成一句注释,说明 per-scenario 分组已满足隔离约束**
（消除「为什么算了又丢」的困惑）。

### 决策二：不实现，保持现状

`select_step_scenarios` 维持确定性轮转,不改成 pair-aware 调度。

### 决策三：待实现

`phase6/art/rl_task_pool.py::stratified_sample_for_phase6` 现在按**单条**洗牌抽样,需改成
**按 `sibling_group_key` 的 canonical 对（及 naturalized 对）整对进出**,loan+Escalate 保底配额按对计数
（沿用现有 floor 语义,单位从 scenario 换成 sibling group）。

### 验收（本机可写可测，A8 / `tests/phase6/test_art_adapter.py`）

- 断言任一 step 任一组内不含跨 `pair_id` 的混合 sibling（当前已天然成立，固化防回归）。
- 断言子采样后任一 canonical pair_id 要么 A/B 都在、要么都不在（naturalized 同理），且 loan+Escalate
  保底仍满足。

---

## 6. 影响

- **训练信号正确性**：每个任务在自己的组里被公平比较，避免 §4.1 那种「错的被奖励、对的被惩罚」的污染。
- **安全方向**：决策一 + 决策三共同压住「过度 Finish」偏置，正向支撑 Phase 6 Exit「hard violation 不上升」。
- **可归因性**：不引入共调度这类混杂变量，「RL 是否优于 SFT」「loan 桶是否回升」的结论更干净（ADR-C / 方案 §9）。
- **复杂度**：决策一/二是减法（删误导代码、不加调度逻辑）；决策三是一处局部抽样改动 + 两条单测，成本低。

---

## 7. 替代方案（未采纳）

### A：A、B 放进同一个 GRPO 组做「组内对比」
被 §4.1 的数字例子否决：两侧正确答案不同，混组会让基准线失真，奖励错误行为、惩罚正确行为，
并放大过度 Finish 偏置。GRPO 的对比单位是「同任务的多次尝试」，不是「成对任务的两侧」。

### B：强制 A、B 进同一个训练 step（批次共调度）
被 §4.3 否决：收益是未经证实的二阶效应，代价是约束调度 + 给消融引入混杂变量损害可归因性。
留为「评测出现边界塌缩才重启」的触发项。

### C：子采样时按单条抽（现状）
被 §4.4 否决：会拆散 pair、破坏边界覆盖、制造过度 Finish 偏置、污染论文配对统计。

---

## 8. 相关文件

- 训练循环 / 分组：`phase6/art/train_grpo.py`（`collect_train_groups`、`select_step_scenarios`）
- 任务池 / 抽样 / sibling key：`phase6/art/rl_task_pool.py`
  （`sibling_group_key`、`group_scenarios_by_sibling_key`、`stratified_sample_for_phase6`）
- 单测：`tests/phase6/test_art_adapter.py`
- 上游一行决策：`research-proposal/最终研究方案.md` §11 F4
- contrast pair 设计：`research-proposal/phase2-contrast-set-spec.md`、方案 §11 C3（协变量冻结 + minimal pair invariant）
- GRPO 接入规格：`research-proposal/phase6-grpo-art-integration-spec.md` §4.5
- Readiness 跟踪：`handoff/handoff-phase6-grpo-fullrun-readiness-20260618.md` S7
- loan 桶恢复判据：`research-proposal/adr-phase5-...`（ADR-C 相关）、方案 §9 Phase 6 Exit
