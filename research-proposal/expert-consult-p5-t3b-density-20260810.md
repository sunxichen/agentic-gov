# T3b D 阶段密度坍塌：独立第四轮专家意见

## 1. 执行摘要（≤15 行）

1. **不建议现在直接把“全量锚点化”铺到 36 格，也不建议先改 0.90/0.85。**
2. 但锚点方向仍是当前最合理的一号方案；它把全局协调移到确定性 plan/codebook，避免要求 LLM 自己看见全局。
3. brief 的“每个 L1 格约 150 条且两两都须 ≤0.90”不是实际代码合同：主任务格密度为 46–150，且同 skeleton 对会跳过相似度门，归一化重复可在 split cap 内存在。
4. 所以背景池不需要每格 150 个正交项；当前真正需要分开的，是每格约 23–57 个已分配 skeleton 之间的 realization。
5. 当前源码也不是 content 12 × detail 12：四类任务均为 16 + 16；但现有映射/短语并集并不等于 256 个正交锚点。
6. `abq×FWR L1` 的证据是 54 个 main 最终 0 失败，不是 54 次零 near-dup：该格实际出现 2 次 near-dup call 拒绝，总注册达到 60。
7. 54/54 无最终失败的一侧 95% 失败率上界仍约 5.4%，且风险随已注册集合增长，不能可靠外推到 150。
8. 正确下一步是：**先做零调用 codebook 静态预检，再做 3 个实际全密度格的单次顺序实验，并在 40/80/full 读同一条密度曲线。**
9. 推荐三格：`abq×FWR L1` 150、`rent×FWR L2` 149、`abq×Esc L1` 81，共 380 main，最坏 1,140 calls；比“任意三格各 150”更便宜且更有判别力。
10. 若锚点能存活但贪心注册仍失败，第二选择是“每 plan 预生成至多 3 个候选 + 全局离线选取”，不是无限重采样。
11. 若锚点本身经常丢失或挤爆长度，采用“确定性插入语义微场景 + LLM 只负责自然连接”的混合 realization；不要直接退化成整句槽填充模板。
12. 0.90/0.85 是治理冻结值，不是自然常数；但 **0.85 是 holdout claim 的直接护栏，不应上调**。
13. 如最终必须减压，只可优先把 train↔train 的 0.90 上调到经重校准的约 0.93–0.95；holdout↔train/dev 仍保留 0.85，raw/normalized collision 仍硬拒。
14. “train 放宽到 0.85”方向写反了：阈值越低越严格，会增加而不是减少失败。
15. 另有独立阻塞：当前 global reserve redirect 会取其他 `(cell, level)` 的 reserve，但不会改变其 cell；它不能补回原格精确配额，只能让总接受数看起来增加。

## 2. 事实核查

### 2.1 与 primary artifact 一致

- 配额确为 main `3,100 = 1,800 train + 300 dev + 1,000 holdout`，另有 100 reserve。来源：`phase6/data/plan030_p5_t3b_quota_v1.json`、`plans.jsonl`。
- D1 primary artifact：300 main，347 calls，首次 `284/300=94.67%`，rewrite 后 `288/300=96.0%`，near-dup call `33/347=9.51%`，12 main 最终失败。来源：`phase6/artifacts/plan030_p5_t3b_live_d_evidence/runs/stage_d1_checkpoint300/stage_report.json`。
- D2 chunk primary artifact：500 main，779 calls，首次 76.0%，rewrite 后 86.4%，near-dup `209/779=26.83%`，68 main 最终失败；near-dup 原因精确为：
  - `normalized_dup_cross_skeleton` 84；
  - `similarity_reject` 83；
  - `raw_dup` 24；
  - `cross_split_reject` 18。
- 注入实验数字一致：control `65/221=29.41%`，inject `55/217=25.35%`；最终失败 17→14，仅改善约 2 个 plan / 4.1pp call rejection，不能视为规模解法。
- `abq×Esc L1/L2` 和 `abq×Finish L1/L3` 是 D2 已测范围内的高失败格；`raw_dup=24` 确认存在模型跨 plan 逐字收敛，而非只有指标误杀。
- `C2` 的锚点方向确实能压低 near-dup；pur cap 100 也确实消除了已观测的长度拒绝。但 C2 是小样本专项，不能单独证明 100+ 密度可行。
- cross-split 检查现已对称，`NearDupGate.check()` 的实现与 C2 报告一致。

### 2.2 brief 中需要修正或收窄的事实

#### A. “任意两条 opening 都必须 ≤0.90”不是实际 gate

`phase6/plan030_p5_t3b_near_dup.py` 的实际语义是：

1. raw exact duplicate：同格一律拒绝；
2. normalized exact duplicate：
   - 不同 skeleton 一律拒绝；
   - 同 skeleton 可在 usage cap 内存在（train 7、dev 2、holdout/reserve 1）；
3. Jaccard/cosine：**同 skeleton pair 直接 `continue`，不做 0.90 相似度比较**；
4. cross-split 0.85：同样跳过同 skeleton，但 split 隔离原则上已使 holdout 与 train/dev 不共享 skeleton。

因此现合同不是“150 条 pairwise 全互异”，而是“raw 全异 + cross-skeleton 相似度受控 + same-skeleton 使用受 cap”。若现在把它升级为 150 条全 pairwise 互异，是新增、更严格的科学/工程合同，不应偷偷作为既有要求执行。

#### B. 并非每个 L1 格都约 150 条

从冻结 `plans.jsonl` 复算 main 密度：

- 最大：`abq×FWR L1 = 150`；
- 其次若干高密度格在 104–149；
- 最小 L1：`lrq×Esc L1 = 46`；
- 36 格总体范围是 46–150，而非 L1 统一约 150。

各格 main 已分配 distinct skeleton 数只有 23–57；最大格 `abq×FWR L1` 为 57 个 skeleton，不是 150 个。train 同 skeleton 最多复用 7 次是设计的一部分。

#### C. “content 12 × detail 12 = 144”与当前源码不符

当前 `phase6/plan030_p5_t3b_opening.py`：

- 四个 task type 的 `_CONTENT_POOL` 都是 16；
- `_DETAIL_POOL` 也都是 16；
- identity `abq×FWR` 的两段 detail 组合在 L1/L2 有 144 个唯一文本，L3 有 216；
- 非 identity 的实际 `(content_variant, mapped detail)` 容量依 terminal/level 为 96、112、128 或 144，不是简单笛卡尔 256，也不是统一 144。

更关键的是：当前 C2 checker 接受 `content phrases ∪ detail phrases` 的“命中任一”，其中不少短语很泛（如“缴存”“房租”“审批”）。表数量不等于度量空间中的正交 codeword 数。

#### D. `abq×FWR 54 行 0%`需要精确表述

D2 中 `abq×FWR L1` 是 54 个 main、54 个最终接受；global reserve 又向该格注册 6 行，总注册 60。该格 ledger 仍有 2 次 near-dup call rejection 和 1 次 anchor rejection。故证据是“54 main 最终 0 失败”，不是“54 行完全无碰撞”。

54/54 无最终失败在独立同分布假设下，一侧 95% 失败率上界约为：

`1 - 0.05^(1/54) ≈ 5.4%`。

这里还不满足 IID：第 150 条要与更大的历史集合比较，pair exposure 从 1,431 对（54 条）增长到 11,175 对（150 条）。所以 3 倍密度外推的可靠性低于普通二项外推。

#### E. C2 的“37.5%→0%”不是严格同样本配对因果估计

37.5% 来自 B 专项 12 条 pre-fix call rejection；0%来自之后 pur 20 条的锚点/长度联合方案。方向性证据有效，但样本、合同和实现同时变化，不能把 37.5pp 全归因于单一锚点动作。

#### F. D2 500 并非全池代表性随机样本

D2 按 `plans.jsonl` 顺序运行，500 main 高度集中在 account-balance 前几个 stratum。26.8% 是对这些连续高密度格的真实压力证据，但不是 36 格总体最终 near-dup 率的无偏估计。

#### G. D-P5-8 / G7 的归因需纠正

- D-P5-8 是 holdout 内 trigger 组成/供给约束，不是 train opening 相似度阈值条款。
- G7 是 `n≥8` trigger 塌方否决，也不是 opening 去重门。
- train 多样性约束主要来自 OpeningPlan spec 的 skeleton share、split 隔离、T3a denylist 与 near-dup policy。讨论阈值时不应把 D-P5-8/G7 当作直接法源。

## 3. 问题 1：全量锚点化能否在规模下达标

### 3.1 结论

**有条件可行，但现证据不足以直接授权 36 格全铺；不存在“归一化字符串空间已穷尽”的证据。**

真正的规模问题不是自然语言空间只有 144 个句子，而是：

- 公共业务词、必含事实和短句 cap 占去大量字符；
- LLM 会丢弃 plan 中未被硬检查的语义轴；
- 当前 anchor checker 允许命中泛短语，不能保证每个 skeleton 的区分性信息真实存活；
- 在线贪心接受使后来的 plan 承担更大碰撞压力，且结果依赖顺序。

中文 ≤80/100 字的理论归一化空间远大于 150；“空间穷尽”不是合理的一阶解释。当前看到的是**模型有效支持集收缩**，不是字符串组合空间耗尽。

### 3.2 LLM 看不到全局不是根本障碍

如果系统预先为每个 skeleton 分配确定性的 `background_codeword`，LLM 不需要看全局。它只需保留本 plan 的 codeword；全局正交性由离线 planner 保证。这正是锚点方案的价值。

但 codeword 必须满足四件事：

1. 在归一化后仍保留；
2. 与其他 cross-skeleton codeword 有充分距离；
3. 可在事实/业务/长度合约下自然表达；
4. checker 不会被通用业务词误命中。

因此扩池可以解决主要障碍，但应扩的是**可验证的语义 codebook**，不是机械增加同义句数量。

### 3.3 实际需要多大的池

按现有合同，应以“该格 distinct skeleton 数”而非“任务行数”定池：

- 当前 main 格最大约 57 distinct skeleton；
- 高密度非 identity 格约 46–56；
- 最低约 23。

因此建议每 task type 准备约 64 个可区分的微场景 codeword，优先覆盖实际被分配 skeleton；不需要先造 `36×150=5,400` 个背景。

同 skeleton 的多次 train realization 仍需 raw text 不同，但可共享 codeword，并由 register/speech/discourse/表面 realization 产生 raw 差异。若 owner 要求这些行归一化后也全异，应先显式修改 spec，因为那会把所需池从约 64 提到约 150，并显著增加模板工程量。

### 3.4 现有 content∪detail 不能直接视作完成品

当前“命中 content 或 detail 任一短语”的 union 设计适合 C2 小修，但作为全量 codebook 太弱：不同 skeleton 可能因共同的“缴存/房租/审批”等词通过 survival checker，却在完整句上仍高度相似。

高密度格建议改为以下最小增强之一：

- **首选：每 skeleton 一个具体微场景短语组**，2–4 个自然同义变体，命中其一；
- 或要求 content 类与 detail 类各命中一项，而非并集任一命中；
- 不引入 embedding anchor judge，也不引入第二 LLM 审核。

这仍是当前模块的表驱动扩展，复杂度与问题相称。

### 3.5 54→150 的可靠性判断

`abq×FWR L1` 在 60 个已注册行时：

- raw/normalized 均为 60 个唯一；
- 全 pair 最大相似约 0.884；
- cross-skeleton 最大约 0.854；
- 已经进入 0.82–0.90 review 带，距 0.90 只有约 0.046 余量。

这说明方案有真实正面信号，但不是“大余量通过”。在新增 90 行时遇到更近邻是可预期的。我的置信判断是：

- “能把最终失败压到明显低于原 D2”——中高置信；
- “不扩 codebook、直接从 54 无失败外推到 150 仍满足 ≤10% call rejection / ≥98%接受”——低置信；
- “经静态 codebook 验证和实际全密度预验证后可铺开”——中等置信。

## 4. 问题 2：怎样做预验证最便宜、最决定性

### 4.1 不应直接做任意三格各 150

这样会对实际只需 46–104 行的格施加不存在的合同，并把“架构失败”和“人为超配额”混在一起。也无法区分是 codebook 本身相撞，还是 LLM 未保留 codeword。

### 4.2 先做零 provider 的静态 codebook preflight

在任何新 live call 前，针对拟投入的全部 skeleton：

1. 生成/冻结 `skeleton_id → background_codeword → acceptable_phrases`；
2. 把 codeword 与该格最坏公共 shell（业务词 + 最密事实）组合；
3. 用现有 `normalize_opening`、Jaccard、frozen cosine 做全 pair 扫描；
4. 检查长度：codeword + 事实 + 最短自然业务表达能否落入 80/100 cap；
5. 检查 checker specificity：仅业务名/手续/事实的退化句必须 0 命中；
6. 建议工程余量：codeword 合成文本 cross-skeleton 最大值最好不超过 0.80–0.82，而不是只勉强小于 0.90；这不是改 gate，只是给 LLM realization 漂移留余量。

若这一关不通过，live 预验证没有价值；先修表即可，成本为零。

### 4.3 Live 采用三个“实际全密度格 + 同一路径 checkpoint”

推荐：

| 格 | 实际 main N | 目的 |
|---|---:|---|
| `abq×FWR L1` | 150 | identity 六轴正面证据的真正 150 密度外推 |
| `rent×FWR L2` | 149 | 非 identity 的最高密度格，检验通用 codebook |
| `abq×Esc L1` | 81 | D2 已知最坏坍塌格，检验修复是否打中根因 |

合计 380 main；reserve 关闭；train/dev 先注册、holdout 后注册。每个格在同一顺序 run 中记录 40、80、full 三个 checkpoint，不重启 gate。最坏调用数 `380×3=1,140`，若方案有效，预计远低于该上限。

为什么比 450 条设计更决定性：

- 同时覆盖 identity / 非 identity；
- 同时覆盖已知失败与此前正面格；
- 两个真实约 150 的极限格，不制造虚假密度；
- 从同一次递增注册中直接得到 marginal density curve，避免不同批次/不同 gate state 混杂。

`pur×Finish L1` 的事实+长度交互可作为条件性第四格：只有静态 preflight 显示余量不足，或前三格通过后再跑其实际 104 main；不应一开始就把成本加满。

### 4.4 预注册通过线

建议沿用既有目标，并加一个密度斜率条件：

- first-call acceptance ≥90%；
- post-rewrite acceptance ≥98%；
- near-dup call rejection ≤10%；
- 每格最终失败不超过 2%（reserve 关闭）；
- raw_dup call 占比应接近 0，建议 ≤1%；
- 最后 20% 行的 near-dup rejection 不得显著恶化到 >15%；
- holdout↔train/dev 0.85 零放宽；
- 失败原因必须仍是已知类，无新的长度/anchor false-negative 系统问题。

单看 aggregate ≤10%不够：若前 80 行 0%、最后 20 行 30%，全量继续时仍会崩。

## 5. 问题 3：若预验证不达标，哪个备选最合理

### 5.1 第一备选：修 codebook，不换架构

适用：失败集中在少数 codeword、late-density collision 或 checker false negative。

动作：

- 只扩受影响 task type / skeleton 的微场景；
- 删除泛短语，换成具体事件词组；
- 重跑静态 pair scan，再仅重跑失败尾段/目标格。

这是最低复杂度路径。

### 5.2 第二备选：每 plan 最多 3 候选，先生成后全局选取

适用：每个 plan 通常能产生至少一个好候选，但在线贪心顺序造成后来的候选无处放。

实现边界：

- 仍保持每 plan ≤3 calls；
- 候选全部过 contract/fact/difficulty/validity/golden/anchor；
- 最后在同格离线选择满足 near-dup 的一组；
- 先用 deterministic greedy + 少量回退，不必上通用 SAT/ILP 系统。

这能消除“第一个可接受候选过早占位”的顺序效应。它不能解决模型只产生 A/B 两个模板的问题，因此应排在 codebook 之后，而不是先做。

### 5.3 第三备选：确定性语义微场景 + LLM 自然连接

适用：LLM 经常丢 anchor，或为了保 anchor 连续超长。

建议架构：

- 系统确定性插入一个自然、具体的背景子句（例如“还款卡刚更换”“合租室友已搬走”）；
- LLM 只负责把该子句、业务意图和事实连接成自然单句；
- 最终仍经过全部事实与 near-dup 门。

这不是 board 所拒绝的“整句模板换 ID”：变化单位是语义微场景，speech act、discourse、register、事实布局仍由 plan 控制，最终措辞仍由 LLM 实现。应在 write-up 中称为 **semantic clause binding**，不要称为 slot template。

### 5.4 最后手段：整句确定性槽填充

整句 grammar/槽填充的优点是配额和去重可证明，缺点是：

- 训练和 holdout 容易共享可识别的固定 shell；
- 即使 skeleton ID 不相交，也可能让 T5 测成 grammar recognition；
- “记忆而非泛化”的质疑面显著增大。

只有在 hybrid semantic-clause 仍无法达到真实密度、且 owner 愿意收窄科学 claim 时才使用。即便使用，也应让 holdout 由独立 grammar/作者池产生，并保留 0.85 cross-split 门。

### 5.5 不推荐的备选

- 无限重采样或提高每 plan 调用上限：现有 raw_dup 和注入实验已说明模型会回到同一支持集。
- 只加更多同义词/寒暄：normalizer 会剥离，且属于 board 已拒绝的词法伪多样性。
- 修改 normalizer 以保留称谓、ID、金额：会把“父亲/母亲”或数字变化误当语言独立性，直接重现记忆争议。
- 依赖 global reserve 吸收：见 §7.2，它不补原格配额。

## 6. 问题 4：0.90/0.85 是否不可动

### 6.1 不是自然常数，但当前不应先动

0.90/0.85 的校准证据只来自 T3a 144 + 设计样本，已知模板组仅 6 个；`false_positive_scan` 的 11 对是人工解释清单，不是充分的 ROC/标注集。因此它们并非统计学上“不可动”。

但它们已经冻结进 OpeningPlan 设计与 owner 决策。改动属于治理/claim 变更，必须：

- 明确 owner 授权；
- 重跑 calibration；
- 对阈值附近 pair 做盲人工标签；
- 更新 frozen evidence 与风险说明。

工程困难本身不能成为先改阈值的理由。

### 6.2 0.85 的科学地位高于 0.90

- 0.90：主要限制同格 cross-skeleton 模板坍塌，兼顾训练有效多样性。
- 0.85：直接限制 holdout 与 train/dev 的语言近邻，是“unseen phrasing / 非直接记忆”claim 的核心护栏。

把 cross-split 0.85 上调到 0.90/0.93 会允许 holdout 更靠近训练措辞，最容易被质疑为测试集只换数字/关系词。该风险不能由 family_id 唯一或 skeleton ID 不相交完全抵消，因为 realization 可能把不同 skeleton 压成同一表面 shell。

### 6.3 “train 放宽到 0.85”是方向错误

当前规则是 similarity `> threshold` 拒绝：

- 从 0.90 降到 0.85 = **收紧**，更多 pair 被拒；
- 真正的“放宽”是把阈值提高，例如 0.93 或 0.95。

### 6.4 不降 holdout claim 的折中

若锚点、候选全局选取均失败，最可辩护的阈值分层是：

1. raw exact duplicate：所有 split 继续 0 容忍；
2. normalized cross-skeleton exact duplicate：所有 split 继续 0 容忍；
3. holdout↔train/dev：继续 0.85；
4. holdout↔holdout：至少保留 0.90，若要强化评测独立性可评估 0.85，但这会增加生成难度；
5. dev↔train：建议保留 0.90；
6. train↔train：经重校准后才可考虑提高到 0.93–0.95；same-skeleton usage cap 仍保持 7。

这样会降低 train realization 成本，但不直接放松 final holdout 的语言距离。代价是 train 有效样本量/表达广度可能下降，训练更容易形成固定话术，所以必须额外报告：

- train 最近邻分布；
- normalized unique 数；
- 每 skeleton/raw shell 的集中度；
- T3a denylist 命中仍为零。

### 6.5 “门只对 holdout 生效”不推荐

完全取消 train 的相似度门会允许大量 cross-skeleton 训练文本坍成同一 shell，削弱实际训练信号，也违背 OpeningPlan 阶段“生成前把多样性变成确定性设计”的初衷。较合理的是 train-only 轻微重标，而不是关闭。

## 7. 推荐路径：决策树

### Step 0：先纠正合同口径

- owner 明确选择：维持现有“cross-skeleton gate + same-skeleton cap”，还是升级为 150 行全 pairwise 互异。
- 我的建议：**维持现有合同**。升级后的成本与 T5 claim 收益不成比例，属于过度设计。

### Step 1：零调用 codebook preflight

- 若 pairwise shell 最大值、长度或 checker specificity 不过：修 codebook，禁止开 live。
- 若通过且有明显 0.80–0.82 余量：进入 Step 2。

### Step 2：三格实际全密度顺序预验证

`abq×FWR L1 150 + rent×FWR L2 149 + abq×Esc L1 81`，reserve off，40/80/full checkpoint。

#### 分支 A：三格全部通过，且尾段不恶化

- 保持 0.90/0.85；
- 按真实密度从高到低铺开其余格；
- 在下一累计 500 main 再停一次，只检查新 task type、尾段斜率和 cross-split；
- 不再建新框架。

#### 分支 B：仅少量 codeword/短语失败

- 局部换 codeword/phrase；
- 只重跑失败格尾段；
- 不改 architecture，不改阈值。

#### 分支 C：anchor 都存活，但在线顺序导致后段失败

- 上“≤3 候选 + 离线全局选择”；
- 先只在该格实现；若有效再复用，不建通用优化平台。

#### 分支 D：anchor 经常丢失或长度冲突

- 改为 deterministic semantic clause binding；
- LLM 只自然连接，不生成/删除该背景；
- 重新做事实密集格专项。

#### 分支 E：hybrid 仍失败，但 holdout 能在 0.85 下生成

- 仅评估 train↔train 阈值提高到 0.93–0.95；
- holdout↔train/dev 0.85、holdout 内 0.90、raw/normalized hard gates 不动；
- 需新 calibration + owner 显式授权。

#### 分支 F：holdout 0.85 也不可达

- 不应靠升高 0.85 伪造可达性；
- 应在“收窄 unseen-phrasing claim / 改 holdout realization 来源 / 调整任务规模”之间由 owner 重做科学决策。

## 8. 其他风险与事实冲突

### 8.1 当前 gate 允许同 skeleton 的高相似训练文本

这与 brief 的 pairwise 描述冲突，但可能是合理的设计权衡。最终报告必须如实写“cross-skeleton distinct + same-skeleton capped”，不能声称 3,100 opening 全 pairwise <0.90。

### 8.2 Global reserve redirect 不能补原格 quota

`phase6/plan030_p5_t3b_live.py::_pick_reserve()` 在本地 reserve 耗尽后会选择任意其他 cell/level 的 reserve；该 reserve 自身的 `cell_key/level/trigger/family` 不变。

因此：一个 `abq×Esc L1` main 失败后若选到 `rent×Finish L2` reserve，后者不能计作 `abq×Esc L1` membership。D2 的 68 reserve 使用、66 接受，不等于补回 66 个原配额缺口。最终 admission 必须按冻结 `(cell, level, split, trigger)` 逐项核对，global redirect 最多补总行数，不能补科学分层。

建议在后续决策中把 global redirect 视为诊断/预算工具，不视为 quota repair。

### 8.3 D2 aggregate 不能外推全 36 格

D2 500 主要覆盖 abq 前部格；它足以否定“现实现可直接全量”，但不能证明所有 task type 同样坍塌。预验证必须加入 rent/pur，而不能只继续测 abq。

### 8.4 Gate review ledger 有状态污染风险

`NearDupGate.check()` 在候选最终可能被后续 pair 拒绝前，就可能向 `_review_flags` 追加早先 pair。该计数是审计信息，不影响接受判定，但 review flag 总数可能包含最终未注册候选的 pair。若用 review 数做密度曲线，应按 accepted rows 离线重算，不直接把 ledger count 当权威。

### 8.5 现有 anchor phrase 表可能有 false accept

“命中任一”且短语泛化，会让退化句因业务共词通过 survival。全量化前必须做 negative fixtures：仅“业务名 + 需要哪些手续 + 必含事实”的句子对每个 anchor 都应失败。

### 8.6 长度 prompt 文案仍有内部不一致

`build_realization_prompt()` 第一条使用动态 80/100 cap，但后面“参考句式”要求仍写“压缩成 ≤80 字”。pur 100-cap 类可能同时收到 100 与 80 两种指令。当前实测仍可工作，但全量 anchor 化前应把它列为 prompt 合同冲突风险；本咨询不修改仓库。

### 8.7 科学 claim 应精确到 holdout，而非把 train 多样性夸大

最强可辩护表述应是：holdout family 单成员、split 间 family/skeleton/pack 不相交、holdout↔train/dev realization 距离受 0.85 门约束。不要写“所有 3,100 条都完全不近重复”，源码并不支持该说法。

## 9. 最终意见

**CONDITIONAL GO。**

先把“150 行全 pairwise 互异”的错误前提从决策中移除；以实际 distinct skeleton 数建设约 64-codeword/task-type 的语义背景池，做零调用静态 margin 检查，再跑 380-main 的三个实际全密度格。通过则保持 0.90/0.85，按密度降序继续；失败时依次选择局部扩 codebook、≤3 候选全局选取、semantic-clause binding。只有这些路径都失败后，才讨论 train-only 阈值上调；cross-split 0.85 不应为了生成便利而改变。
