# ADR: Phase 6 GRPO 采样顺序前置 bug 修复 + loan+Escalate floor 归零

> 日期: 2026-06-23
> 状态: 已决策（实现待落地，跟踪在 `handoff/handoff-phase6-grpo-sampler-frontloading-fix-20260623.md`）
> 影响范围: `phase6/art/rl_task_pool.py`、`phase6/art/train_grpo.py`、`phase6/art/minloop_launcher.py`、
> `scripts/phase6_full_grpo.sh`、`tests/phase6/test_art_adapter.py`
> 上游 / 被修订决策:
> - `research-proposal/adr-phase6-contrast-pair-grpo-grouping.md` 决策三（floor 按对计数）—— **本 ADR 修订其 floor 取值,保留其 pair-aware 子采样**
> - ADR-C（loan 桶恢复 / `loan_escalate_min_fraction` 的最初理由）—— **本 ADR 宣告该理由已过时**
> 证据来源: `docs/experiment-notes/021-phase6-grpo-fullrun-throughput-and-droprate-investigation.md`
> Problem 3（重写版）+ 分桶饱和表

---

## 0. 一句话结论

正式 GRPO run 的 ~0.94 drop **不是**奖励整体饱和,而是**采样顺序 bug**:`loan_escalate_min_fraction=0.20`
把 loan+Escalate 单元堆到池子最前面,`select_step_scenarios` 又顺序消费,导致 36 步只采到了**唯一饱和的那个角落**
(loan+Escalate, val strict=1.0)。修法是把 **floor 归零 + 在 flatten 前对单元洗牌**,让 floor 只管"在不在",不管"在哪"。
顺带否决"把 max reward 调到 1.0"(对 GRPO 是空操作),reward shaping 留作后续单独讨论。

---

## 1. 背景

正式 run `phase6_full_grpo_20260622_202357` 跑到 step ~36 时 `train/dynamic_filter/drop_rate` 均值 ≈ 0.941,
1681 组提交只有 24 组可训练、约 10 次有效梯度更新,`val/strict_success` 在 0.81–0.84 之间不动。按既定决策规则
(cumulative drop > 0.5 → 停并调采样器)停机分析。

三路独立证据(详见 note 021 Problem 3):

- **(A) 实际采到了什么**:32 个 train step 的 1192 条 rollout,**100% 是 `loan_repayment_query`**,终局
  Escalate 1096 / Finish 96;reward **1087/1192 ≈ 91% 精确 = 0.8**。全程没碰过 rent / balance / purchase。
- **(B) 为什么只有这个角落**:本地以 `seed=20260609, max_tasks=1600` 重建池子 → 前 320 个 scenario 全是
  loan+Escalate(floor = ceil(1600×0.20) = 320 单元),首个非 loan 任务出现在 index 334 = step 41;run 只到
  step ~36,从没走出前置块。
- **(C) 分桶饱和画像**(val K=1,≈SFT 策略):`loan/Finish` strict **0.250**、`purchase/Finish` 0.735 才是带信号的桶;
  `balance/Finish`、`rent/Finish`、所有 Escalate、所有 FinishWithRefusal 都 strict≈1.0 已饱和。**run 偏偏训了 loan 里
  唯一饱和的子类(Escalate)。**

---

## 2. 问题

三个独立问题,容易混为一谈:

**问题一:为什么 36 步只采到 loan+Escalate?** —— 采样顺序。
**问题二:`loan_escalate_min_fraction=0.20` 这个 floor 现在还该不该留?** —— 它在保护一个饱和桶。
**问题三:用户提出"把 max reward 从 0.8 调到 1.0 更符合常理",该不该做?** —— 需要明确否决并记录理由。

---

## 3. 决策

### 决策一:floor 与"顺序"解耦 —— flatten 前对 `selected_units` 洗牌

`stratified_sample_for_phase6` 当前把 priority_units(loan+Escalate)选进 `selected_units` 的**最前面**,再接
shuffled remaining,flatten 后就是前置块。**在 flatten 前加一次 `rng.shuffle(selected_units)`**,使 floor 只保证
"这些单元在池子里",不再决定"它们排在最前"。这样任何非零 floor 都会被打散,而不是堆头。

### 决策二:`loan_escalate_min_fraction` 默认值 0.20 → 0.0,并做成可配置

默认不再为 loan+Escalate 预留配额,让它按自然占比(~9.6%)随机进池。保留参数本身(`load_rl_task_pool` /
`stratified_sample_for_phase6` 签名、`GRPOTrainConfig` 字段、`LOAN_ESCALATE_MIN_FRACTION` 环境变量),非零值仍可表达,
但需配合决策一才不会再前置。

> 注:在 `floor=0` 下,既有的 `rng.shuffle(remaining_units)` 已经把池子完全打散,所以**决策二单独就能消除前置**;
> 决策一是为任意非零 floor 提供的稳健性兜底(presence ≠ position)。

### 决策三:**不**把 max reward 从 0.8 调到 1.0(为解决本问题而做的缩放被否决)

reward 系数维持现状(`weight_complete=0.5 / disclosure=0.25 / escalate=0.05 / turns=-0.1 / failed_calls=-0.1`,
proposal §6.2)。Escalate 任务上限 0.80、Finish/FinishWithRefusal 上限 0.75 的现状保留。

### 决策四:reward shaping(拉开天花板)留作后续单独讨论,本 ADR 不决策

明确登记为 parked 项,由用户重新开启讨论。**当前不动 reward。**

### 决策五:分两步执行,第二步用数据门控

- **第一步(本 ADR + handoff 的交付物)**:决策一 + 决策二,先跑一个 step-1-only 短诊断 run。
- **第二步**:variance-aware 过采样器(过采 `loan/Finish` + `purchase/Finish`),**在同一分支里实现但默认关闭**,
  权重用第一步 run 测得的**逐桶 K=8 drop**标定,确认 drop ≥ 0.5 后再激活。

---

## 4. 理由

### 4.1 决策一/二:为什么 floor 既是 bug 又该归零

**floor 同时身兼两职,这是 bug 的核心。** 当前实现里,floor 不只是"保证 loan+Escalate 占比 ≥ 20%",它还顺手把这些
单元**排到了池子最前**(选进 selected_units 的第一段),而 `select_step_scenarios` 顺序消费 → 前 40 步全在啃这个块。
即"保底配额"被误用成了"排序键"。决策一把这两件事拆开:floor 管 presence,洗牌管 position。

**为什么归零(决策二):**
1. **它在保护一个饱和桶。** post-SFT 的 `loan/Escalate` 已 strict=1.0、零 GRPO 信号。把 20% 池子(自然占比才 9.6%)
   留给它,等于翻倍塞进零信号数据,挤掉真正带信号的 18% `loan/Finish`。
2. **floor 的最初理由已过时。** ADR-C 设这个 floor 是怕子采样把"高价值 loan+Escalate 修复桶"丢光 —— 那是在拿到
   SFT 分桶数据**之前**的对冲。现在 val 数据显示它饱和,留多留少对训练无差别(零方差组照样被 dynamic filter 丢)。
3. **floor 的另外两个潜在作用,都不靠 floor 兜底:**
   - **防遗忘/退化监控**:val 池由 `assert_val_covers_phase6_buckets` 强制覆盖 loan+Escalate,每个 val interval 都在看;
     防遗忘靠 KL penalty(`KL_PENALTY_COEF=0.04`),不靠训练数据配比 —— 在 GRPO 里零方差组不产生梯度,留着它**起不到**
     "持续训练 escalate 行为"的作用。
   - **边界塌缩 tripwire**:`floor=0` 时 loan+Escalate 仍按自然 ~9.6% 出现在池里;一旦策略因猛练 loan/Finish 而开始
     误 Finish,这些组立刻产生方差、自动重新进入训练。tripwire 靠自然占比就有,不需要强行 20%(强行 >9.6% 反而稀释信号)。

**取值结论:推荐 0.0;若要明面下限,最多 0.10(≈自然占比,实际等价于 0);坚决不要 0.20 或任何 > 自然占比的值。**

### 4.2 为什么这不破坏 contrast pair 的处理(与上游 ADR 的关系)

`adr-phase6-contrast-pair-grpo-grouping.md` 有两条与此相关:
- **决策一(A/B 各自成组,绝不混组)**:由构造保证 —— 一个 GRPO group 是**单个 scenario** 的 K 条 rollout
  (`train_grpo.py:136`),A、B 是不同 scenario,天然不同组,**与顺序无关**。洗牌动不了它。**完全保留。**
- **决策三(子采样按对整进整出)**:`_sampling_units` 仍以 sibling 单元为最小抽样单位,本 ADR 的洗牌是在**单元层**做的
  (`rng.shuffle(selected_units)`),A/B 仍捆在同一单元里同进同出。**保留其 pair-aware 语义,仅修订其中的 floor 取值
  (20% → 0%)。**

即:本 ADR **修订** contrast-pair ADR 决策三里"loan+Escalate 保底配额"的数值,**不触碰**其分组隔离与成对抽样机制。

### 4.3 决策三:为什么 0.8→1.0 的缩放是空操作

GRPO 的 advantage 是**组内相对**的(`(r − mean)/std`),对 reward 做线性缩放(×1.25)**不改变任何东西**:一个全 0.8
的组缩放后变全 1.0,仍是零方差、仍被丢。它对 drop_rate **毫无影响**,却要付两笔成本:(a) 破坏与 SFT 基线及之前所有 run
的可比性;(b) 偏离 proposal §6.2("最好情况 0.80"),按项目惯例需另立偏离 ADR。**收益为零,成本非零 → 否决。**

用户"max=1 更符合常理"的直觉是观感层面的,不是对 drop 的修复。真正影响 drop 的 reward 改动是"拉开天花板"
(见 4.4),与缩放无关。

### 4.4 决策四:为什么 reward shaping 值得谈,但现在 park

值得谈的不是绝对上限,而是 **0.75(Finish)vs 0.80(Escalate)的不对称**,以及"在近满分 episode 之间制造区分度"
(如"完美且快" > "完美但慢")—— 后者能在**成功样本内部**也造出组内方差,从而独立于采样降低 drop。但这是 reward 设计改动,
带校准与可比性成本,且用户已明确要单独开会讨论。**现在动采样(便宜、可逆、不改训练数学)就够推进,reward 留到那次讨论。**

### 4.5 决策五:为什么分两步、第二步用数据门控

- 我们有强证据(~73% 池子饱和)判断**第一步单独无法把 drop 压到 0.5 以下**(预计 0.70–0.85)。
- 但过采样器的权重应当来自**实测的逐桶 K=8 drop**,而这只有第一步 run 能给(val 是 K=1 的代理,不能直接当权重)。
- 第一步单独跑还能**干净验证前置诊断**(洗牌后其它 task_type 是否真的出现、各桶 drop 是否如分桶表预测),不被过采样器
  当作混杂变量。
- 因此:第二步代码**先建好但默认关闭**,用第一步数据标定权重后再激活 —— 既省二次实现往返,又保持实验可归因。

**第二步的承重原则:按方差(实测 drop)加权,不按难度加权(note 007)。** GRPO 梯度来自组内方差,方差在 pass-rate
**≈0.5** 时最大,而非最难(p≈0)处。一个策略从没做对的桶(p≈0)与饱和桶(p≈1)一样是零方差 → 被丢 → 学不动。所以过采样器
必须用第一步实测的 K=8 trainable-fraction / drop 加权,**严禁**用"逆通过率/越难越采"启发式(会扎进 p≈0 死区)。方差导向天然
瞄准 p≈0.5 的"可提升前沿"并在两个极端自限。note 007 已实证 `loan/Finish`(holdout 0.16)是高方差("偶尔做对",
pass@k ≫ pass@1),落在可学区间,是合法目标。**护栏**(写进实现):过采比例设上限、每个非饱和桶留比例基线、逐桶 val 监控
(loan 提升时 purchase/rent 不退化)、第一步实测若发现某高 drop 桶是 p≈0 全失败则判其为死区而非目标。

**一个 GRPO 可达性限制(必须诚实记录)**:`loan/Escalate` train 饱和(val 1.0、本 run rollout 91% 钉在 0.8)但
holdout 弱(0.29、hv 0.129)。dynamic filter 丢掉零方差 train 组 → GRPO 在当前 train 池上**够不到**它的 OOD 弱点。
关闭这个特定 gap 需要更难/更泛化的 **train** Escalate 场景(curriculum),不是加步数,也不是采样器能解决的 —— 这是**数据覆盖**
问题,不是采样问题。

---

## 5. 实现状态

| 决策 | 文件 / 位置 | 状态 |
|---|---|---|
| 一:flatten 前 `rng.shuffle(selected_units)` | `rl_task_pool.py::stratified_sample_for_phase6` (~L221) | 待实现 |
| 二:floor 默认 0.0 + 可配置 | `rl_task_pool.py`(两处签名 ~L80/L172)、`train_grpo.py::GRPOTrainConfig`、`minloop_launcher.py::train()`、(可选)`scripts/phase6_full_grpo.sh` | 待实现 |
| 三:不缩放 reward | 无代码改动(记录决策) | 已决策 |
| 四:reward shaping parked | 无代码改动(note 021 parked section 登记) | 已登记,待用户重启讨论 |
| 五:第二步过采样器默认关闭 + 数据门控 | 新增 sampling stage + 配置 flag(`VARIANCE_AWARE_SAMPLING=0` 默认) | 待实现(第一步 run 后激活) |

### 验收(本机可写可测)
- 前置回归测试:合成一个单桶占多数的 manifest,断言 `floor=0.0` 时前 `groups_per_step` 个 scenario 的 task_type 非单一。
- floor=presence-not-position 测试:`floor=0.2` 时 loan+Escalate 占比 ≈ floor 且头部不全是 loan+Escalate(钉死决策一)。
- pair 完整性:子采样后任一 canonical `pair_id` A/B 同在或同不在(洗牌不拆单元)。
- 默认值:`GRPOTrainConfig().loan_escalate_min_fraction == 0.0`,`load_rl_task_pool` 默认 0.0。

---

## 6. 影响

- **训练信号密度**:第一步预计把 drop 从 0.94 降到 ~0.70–0.85(其它 task_type 重新进入训练);第二步把它压到 < 0.5。
- **RL 目标对齐**:梯度预算从"loan 里唯一饱和的 Escalate 子类"转向真正有头部空间的 `loan/Finish`(val 0.25)+
  `purchase/Finish`(0.735),直接服务 Phase 6 Exit"显著优于 SFT 基线"。
- **安全方向**:保留 loan+Escalate 自然占比 + KL + val 覆盖,作为过采 loan/Finish 后的边界塌缩 tripwire,正向支撑
  "hard violation 不上升"。
- **可比性**:不改 reward,保留与 SFT 基线及历史 run 的可比;过采样器以 flag 门控,消融时可干净对照(shuffle-only vs +oversample)。
- **可逆性**:全部是采样层改动,不改训练数学;任意 run 可通过设 `LOAN_ESCALATE_MIN_FRACTION` / 关 flag 回退。

### 6.1 开放问题(登记,待用户/后续决策)

- **train 分布 ≠ eval 分布(已查证,结论:train 偏斜是合成副产品,非刻意频率模型)。** train = rent 48% / loan 28% /
  purchase 13% / balance 10%;eval_holdout 被**刻意**均衡为 38/22/20/20。查证结论(2026-06-23,核 `research-proposal/`):
  - Stream① 的合成预算单位是 **decision concept,不是 task_type**——`DECISION_CONCEPT_DENSITY`(31 concept、总和 4800,
    按 `concept_primary` 独占归属计数,`phase2-scenario-design.md` §2.4/§2.4b),覆盖判据是**每 concept ≥120/≥200**
    (`phase2-data-synthesis-framework.md:253`、`phase2-data-streams.md:573`),**全程没有任何 task_type 占比 / 真实请求
    频率目标**。task_type 占比 = "归属该 task_type 的 concept 密度之和 + 该类型分到的 contrast pair/adversarial",是
    **派生量**;rent 最多是因为它承载最多 concept/boundary(且是全方案的 canonical 范例)。
  - `adr-stream1-concept-deficit-no-topup.md` 用**完全相同**的分布(48.4/27.5/13.7/10.4)且把它当作**需监控的涌现属性**
    (逐 concept 欠配如 DC-15 74/200),从未当作选定比例;其 §风险条还把 "purchase 13.7% 偏少" 当成意外来盯。
  - **含义**:**eval 的均衡是 intentional,train 的偏斜是 incidental**。因此采样层重加权(决策一/二 + 第二步)是
    **纠正合成副产品,不违背任何既定分布设计目标**,无需池层再造数据。**本 ADR 据此关闭该开放问题:不做池层再平衡,
    采样重加权即足够;真实请求频率建模属未来真实部署范畴,不在 V1 单事项范围。**
- **eval 口径**:最终结论须落在 `eval_holdout`(0.62,gate 0.55),不是 Phase 6 in-dist val(0.81,rent 重 + L3 scripted_replay
  更严,33/156 divergent)。论文须写明 eval_holdout 是 in-distribution 泛化测试、非外部真实世界测试(三者共担 Phase 2 合成偏差)。

---

## 7. 替代方案(未采纳)

- **A:保留 floor=0.2,仅在消费端洗牌 `select_step_scenarios`。** 能打散顺序,但仍强行塞 20% 饱和数据进池,白占信号预算;
  且把"采样顺序"逻辑分散到消费端,不如在采样器内一处解决。
- **B:floor 直接删除参数。** 过激;失去"必要时保证某桶最低占比"的能力(将来别的桶可能需要)。改默认 0 + 可配置即可。
- **C:把 max reward 缩放到 1.0。** §4.3 否决:对 GRPO 是空操作,且破坏可比性 + 偏离 proposal。
- **D:第一步就同时上过采样器。** §4.5 否决:权重缺实测 K=8 数据、且会污染前置诊断的可归因性。改为同分支实现、数据门控激活。
- **E:不修采样、改用更小 K 或调低 dynamic filter epsilon。** 不对症:问题是真·相同 reward(零方差),不是方差被阈值卡掉;
  调 epsilon 会把噪声当信号训练。

---

## 8. 相关文件

- 任务池 / 抽样 / floor:`phase6/art/rl_task_pool.py`(`load_rl_task_pool`、`stratified_sample_for_phase6`、`_sampling_units`、`_is_loan_escalate`)
- 训练循环 / 消费 / 分组:`phase6/art/train_grpo.py`(`select_step_scenarios`、`collect_train_groups`、`GRPOTrainConfig`)
- 配置注入:`phase6/art/minloop_launcher.py::train()`、`scripts/phase6_full_grpo.sh`
- reward 上限来源:`src/agentic_gov/reward/escalate.py`、`reward/aggregate.py`、`reward/schemas.py`(权重)、proposal §6.2
- 单测:`tests/phase6/test_art_adapter.py`
- 调查证据:`docs/experiment-notes/021-phase6-grpo-fullrun-throughput-and-droprate-investigation.md`(Problem 3 重写版 + 分桶表 + parked reward shaping)
- 执行计划:`handoff/handoff-phase6-grpo-sampler-frontloading-fix-20260623.md`
- 上游 / 被修订:`research-proposal/adr-phase6-contrast-pair-grpo-grouping.md`(决策三 floor 取值被本 ADR 修订;分组与成对抽样保留)、ADR-C(loan 桶恢复理由,本 ADR 宣告过时)
- Phase 6 Exit 判据:`research-proposal/最终研究方案.md` §9
