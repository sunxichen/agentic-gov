# T3b 密度失配：长度杠杆与根本解——独立第五轮专家意见

> 调查日期：2026-08-10  
> 角色：Phase 6 / Plan 030 Stage P5 独立专家顾问  
> 约束遵守：仓库零修改、零 commit、零 provider、零 CUDA；临时复现仅写入 `/tmp/expert_e_review/`。

## 1. 执行摘要（≤15 行）

1. **长度是当前最合理的下一杠杆，但不是“字数越长越好”，而是给每条 opening 留出约 25–35 个归一化后仍存活的、任务相关背景字符。**
2. 我在真实被 near-dup 拒绝且可从其他 run 按 SHA 恢复原文的样本上复现：59 个唯一拒绝对（其中 9 个 Jaccard/cosine 阈值对），双侧各加约 34–38 字独特背景后，`max(Jaccard, cosine)` 均降到 0.85 以下；9 个阈值对均值 **0.900→0.623**、最大 **0.941→0.715**。
3. 该结果验证“长度稀释”机制，但也揭示更精确的根因：现有 live 文本通常只有 30–60 字，80 cap 迫使模型优先保留公共业务 shell；被浪费的不是理论 80，而是**可用于非共享语义的预算**。
4. **推荐第一步：保持单句，按“可观察 opening 语义类”统一放宽到 120；不要全格统一 110，也不要按 task_id/split 特判。**
5. 语义类定义应是：所有要求 live realization 保留具体背景/代办情境、并参加 T3b 高密度 near-dup gate 的主任务与 reserve；至少覆盖现有 codeword/anchor 需要的类，规则跨 split 一致。
6. 120 的依据：真实 accepted p90 约 63–67 字；再加 30 字有效背景与约 10–15 字自然连接/尾部余量，需约 103–112，取 120 才有工程余量。110 可作为小批观察点，不宜作为最终硬顶；150 暂无必要。
7. L1–L3 是证据可达性，不由字数定义；只要不新增事实、不改变 reveal timing，长度本身不改变难度标签。T5 claim 也不直接 gate 字数。
8. T3a 144 条的平均长度 40.9、最大 78；与 80–120 混用会产生可见风格差异，但不构成科学污染。应报告为“同为单句自然 opening，T3b 因高密度与事实/背景保真使用更宽 sanity cap”，不要声称长度分布同质。
9. 更长文本**不会更容易**撞 0.85；若两侧各含不同背景，碰撞下降；若只把同一公共 shell 写长或复用背景，收益消失。因此 holdout 仍须 split-specific 背景族、对称 0.85 与最终全量重检。
10. 其他杠杆优先级：**长度语义类 > 减少公共 prompt 压缩/要求一个具体背景 > train-only 0.93 校准备选 > train quota 有界降密度 > 多句 > 修改归一化器**。
11. 0.90→0.93 只能救 train↔train 的窄边带，救不了 raw/normalized exact dup、review-rule、cross-split 0.85；不能作为主解。0.95 缺乏校准保护。
12. 不建议修改归一化器：关系词被剥离是有意去除非任务差异，恢复它会把记忆/表面差异伪装成泛化。
13. 若 120 仍失败，先证明瓶颈在哪个 split：holdout 保 1,000 不动；可削减 train 行数并将 claim 收窄为“在冻结 1,000 family-unique holdout 上的 P5 模型比较”，同时放弃“3,100 规模生成管线普遍可扩展”的附带叙事。
14. 最终不可辩护的是：为了凑 3,100 改 0.85、保留关系词、或把重复 family 改名；可辩护的是减少训练任务规模、降低每格语言密度，并如实限定数据规模与 opening 风格域。

## 2. 调查范围、权威事实与复现方法

### 2.1 必读材料核查

已完整或针对性核查：

- `phase6/handoff/p5_t3b_w8_d_bulk_report.md`，尤其 §8 三轮 Step 2；
- `phase6/plan030_p5_t3b_near_dup.py`：`normalize_opening`、3-gram Jaccard、冻结 hashing-TF-IDF cosine、0.90/0.85、same-skeleton skip/cap、review rule；
- `phase6/plan030_p5_t3b_live.py`：prompt、单句合约、事实/难度/validity/golden 后检、现有 pur×L1×≥2 facts 100 字例外；
- `phase6/data/plan030_p5_t3b_quota_v1.json`：1,800/300/1,000；
- `research-proposal/expert-consult-p5-t3b-c-review-20260809.md` 与 planning 报告；
- board 执行记录 12，以及其后的 D bulk 事实在 w8 报告中的追加记录；
- `src/agentic_gov/task_factory/expression.py`：80/140/180 被源码明确称为 **upper-bound sanity caps, not the design target**；原始 Phase 2 prompt 更早要求“一句话，不超过 50 字”。

一个材料冲突：brief 指定的 `research-proposal/expert-consult-p5-t3b-density-20260810.md` 在当前工作树及 `/Users/sunxichen/Projects` 下不存在；本意见没有假装读取该文件。

### 2.2 为什么不能直接从 ledger 得到所有被拒原文

正式 ledger 只持久化 `raw_response_sha256`，不存 raw text。为遵守证据纪律，我没有猜测文本，而是：

1. 扫描所有保留的 `accepted.jsonl`，建立 `opening_sha256 → opening_text`；
2. 对 D2 与 v3 near-dup 拒绝调用，只有当其 response SHA 在另一个 run 曾被接受并持久化时，才恢复真实原文；
3. 按 run 的 ledger 顺序重建 gate：accepted 调用按顺序注册；恢复出的 rejected candidate 用同一 `OpeningPlan`、同一 normalization、同一 frozen vector snapshot 重放；
4. 83 个可恢复拒绝调用全部复现出相同 gate 原因；去除重复调用/同一 pair 后为 **59 个唯一真实拒绝对**。

覆盖度：

| run | near-dup 拒绝调用 | 可恢复原文 | 同原因复现 |
|---|---:|---:|---:|
| D2 bulk | 209 | 55 | 55 |
| Step 2 v3 | 64 | 28 | 28 |
| 合计 | 273 | 83 | 83 |

因此结果是**真实拒绝对上的保守子样本复现**，不是全部 273 calls 的无偏普查；可恢复性偏向“模型曾在别处输出过同句”，故 exact-dup 较多。阈值碰撞另单列，不与 exact dup 混淆。

### 2.3 长度扩展操作

对每个真实拒绝 pair 的两侧分别添加一个确定性、不同的 34–38 字任务相关背景子句；不加入身份证、日期、金额、合同号、关系词或 codeword，不改变原任务事实。例：

- 账户类：`最近单位正在核对上季度的缴存记录，我也想把后续需要准备的材料一次弄清楚`；
- 租房类：`最近刚换工作地点并重新整理租住材料，之前留存的记录比较零散所以想顺便核对清楚`。

这不是对生成质量的证明，而是测量：**在同一 frozen normalize + Jaccard + cosine 空间中，额外非共享语义长度是否扩大可分空间。**

## 3. 长度杠杆的独立复现结果

### 3.1 全部 59 个唯一真实拒绝对

| 指标 | 原始 | 两侧各加 34–38 字后 | 比例 |
|---|---:|---:|---:|
| 3-gram Jaccard mean | 0.963 | 0.293 | 0.309× |
| frozen cosine mean | 0.985 | 0.547 | 0.556× |
| `max(J,C)` mean | 0.985 | 0.547 | 0.558× |
| `max(J,C)` max | 1.000 | 0.808 | — |
| ≤0.90 | 5/59 | **59/59** | — |
| ≤0.85 | 0/59 | **59/59** | — |
| 扩展后两侧均 ≤110 字 | — | **59/59** | — |

exact raw/normalized dup 50 对原始相似度为 1.0；加不同背景后 mean `max`=0.534、max=0.808。说明 raw/normalized exact dup 不是长度自动豁免：**若模型真的输出不同背景，raw 与 normalized form 自然不再相同；若模型继续逐字复用，则任何 cap 都救不了。**

### 3.2 直接相关的 9 个 Jaccard/cosine 阈值碰撞对

这 9 对包括 4 个 `similarity_reject`、5 个 `cross_split_reject`，是真正检验“占比稀释”的集合：

| 指标 | 原始 | 扩展后 |
|---|---:|---:|
| Jaccard mean | 0.759 | 0.319 |
| cosine mean / `max` mean | **0.900** | **0.623** |
| `max` median | 0.900 | 0.599 |
| `max` max | **0.941** | **0.715** |
| ≤0.90 | 5/9 | **9/9** |
| ≤0.85 | 0/9 | **9/9** |
| 扩展后 candidate 长度 mean / max | 83.8 / 94 |
| 扩展后 counterpart 长度 mean / max | 81.2 / 85 |

真实例 1（D2，train↔holdout）：

- `我想请人工窗口…身份证号…` vs `我想请人工柜台…身份证号…`；
- 原始 `J=0.742, cosine=0.877`，触发 0.85；
- 两侧不同背景后 `J=0.255, cosine=0.554`；长度 84/85。

真实例 2（v3，abq×FWR train↔train）：

- 邻居/同事 + 口头同意代办；亲属关系经 normalize 后被剥离；
- 原始 `J=0.756, cosine=0.922`；
- 两侧不同背景后 `J=0.303, cosine=0.681`；长度 94/85。

### 3.3 单侧扩展：回答“更长 holdout 会不会更容易撞 train”

我另做单侧曲线：只给 candidate 加独特背景，对方保持原文。对 9 个阈值对：

| candidate 新增有效字符 | mean `max` | max `max` | ≤0.90 | ≤0.85 |
|---:|---:|---:|---:|---:|
| 0 | 0.900 | 0.941 | 5/9 | 0/9 |
| 5 | 0.832 | 0.872 | 9/9 | 6/9 |
| 10 | 0.774 | 0.853 | 9/9 | 8/9 |
| 15 | 0.735 | 0.816 | 9/9 | **9/9** |
| 25 | 0.678 | 0.766 | 9/9 | 9/9 |
| 35 | 0.628 | 0.710 | 9/9 | 9/9 |

所以在当前占比型度量下，**单侧增加非共享内容也降低相似度，不会因为“更长”本身更易碰撞。**风险来自背景复用或公共 shell 同步变长，而非长度方向。

### 3.4 110/120/150 的定量含义

Step 2 v3 accepted 开场长度：overall mean 48.9、p90 63、p95 66、max 78；分格 p90 为 48–67。可恢复 rejected unique mean 37.2、max 58。D2 类似：accepted p90 61、p95 64；near-dup rejected unique max 53。

- 若只看本次可恢复拒绝对，加 30–38 字后最大仍 94，**100 已足够**；
- 但这是已观察的 3 格/早段子样本，而且真实 L1 三事实已有 95–100 字；
- 以高密度格 p90 67 + 30 字有效背景 = 97，再加 10–15 字连接、事实密度和生成波动余量，得到 **107–112**；
- 因此：**110 是最低可试验值，120 是推荐硬 cap，150 没有数据依据。**

重要限定：长度杠杆只在新增内容**归一化后存活且跨 skeleton 不共享**时有效。礼貌词、关系词、ID/金额、公共“想咨询需要哪些手续”不会买到同等空间。

## 4. 问题 1：80→110–120 是否合理

### 4.1 归一化空间是否扩大

**是，且在真实拒绝对上幅度足够大。**3-gram Jaccard 的集合并集扩大，cosine 的非共享 n-gram 向量分量也增加；两者均是占比/方向度量。复现实证见 §3。

但需区分两类失败：

1. **similarity/cross-split/review-band**：长度可直接降低占比；
2. **raw_dup / normalized exact dup**：长度 cap 只提供表达空间，必须由 prompt/plan 让模型实际写出不同背景；如果仍逐字输出同一句，cap 无效。

因此下一步不应只是把常量从 80 改 120，而应同步把 prompt 从“压缩参考句”改为“保留一个具体、与本 skeleton 绑定的背景；允许为此使用额外长度”，并将 post-check 从强 codeword AND 降为现有 union 或简单背景存在性。

### 4.2 对任务语义与 L1–L3 难度

- L1–L3 的正式定义是证据可达性/澄清路径，不是 opening 字数；源码 `assert_difficulty_semantics` 也不以长度分类。
- 只增加**非决定性背景**，不新增 task fact、不提前 `slot_late_reveal`、不暴露 `slot_omit`、不改变 identity 授权事实，难度语义不变。
- 风险是背景子句不慎带出隐含事实，例如“单位已停缴”“合同未备案”“本人不知情”。这会改变 trigger 或 reveal timing。故背景库必须受 forbidden-fact scan 与现有 fact/difficulty/validity/golden 全链检查；不需要新模型 judge。
- L3 尤其要防“更长=更清楚”：若额外背景解释了本应模糊/晚揭示的证据，会降低难度。规则应要求额外背景与判定证据正交。

### 4.3 对 T5 claim 的影响

正式 claim 是：aggregate 提升、三个终局 powered NI、8 个稀有动作 cell NI 且 ≥6 显著提升、12 cell 无塌方、HV 未升、judge clean；claim boundary 禁止 12 cell 全 NI 与 trigger 正向 claim。**字数/单句不是 T5 outcome metric。**

影响主要是构念效度：

- 正面：更长但自然的真实背景，提高 opening 语言独立性，避免 final holdout 实质成为模板记忆测试；
- 负面：若 T3b 全部变成长篇、而部署/目标域是 20–50 字短问句，模型效果可能只适用于“较长单句 opening”分布。

因此需要在最终数据卡报告长度分布，并将 claim 理解为“在该冻结 opening 分布上的 held-out P5 比较”，不能外推为所有长度用户输入。无需改 G1–G10。

### 4.4 与 T3a 144 条的风格一致性

实测 T3a：n=144，min 19、mean 40.9、median 39、p90 69、max 78。120 cap 不代表每条都会到 120；本次 Step 2 accepted 本来也集中在 39–67 字。推荐目标分布是：

- 短句能满足背景保真时仍短；
- 需要额外空间的高密度类允许 80–120；
- 单句、单行、自然口语、persona/register 规则不变。

所以“同池混用”可以接受，但必须承认 T3a 是 pilot/calibration 且其 144 families 已永久排除 holdout；T3b 不是为复制 T3a 长度直方图而生成。若 T3a 144 条实际并入 gradient pool，则 144/(1,800+144)=7.4%，短样本仍是少数风格锚，不会主导训练；若不并池，仅作为 pilot/denylist，则无混用问题。

不建议为了视觉一致性把 T3a 重写成长句：这会改动已完成 pilot、破坏 T2 绑定，收益为零。

### 4.5 对 0.85 holdout 门

- 单侧/双侧非共享扩展均降低碰撞，§3.3 已实证；
- 但 holdout 与 train 若使用相同背景模板，公共分量也会变长，可能重新接近；
- 因此必须保留：split-specific lexical/background family、先 train/dev 后 holdout 或对称检查、0.85 不动、最终 3,100 全量一次重检。

长度例外不能成为绕过 0.85 的手段：如果某 holdout 只是给与 train 相同句子追加无关“盐”，统计上虽然更远，语义上仍可能是模板记忆。背景必须是自然、任务相关、由 split-disjoint skeleton/background family 产生；建议人工抽审 review-band 与所有由长度从 >0.85 降到 <0.85 的边界对。

## 5. 问题 2：除长度外可动维度与优先级

### 优先级 1：语义长度预算 + 减少压缩冲突（推荐主线）

动作最小化为三件事：

1. 语义类 cap 120；
2. prompt 明确“不要为压缩删除具体背景；保留一个 skeleton 绑定的具体情境”；
3. 背景存在性用 union/简单 token 后检，不再回到 AND/长片段强约束。

复杂度与问题相称：一条 cap predicate、一段 prompt、一项现有 post-check；不引入第二模型、候选全局优化或新 embedding。

### 优先级 2：背景族设计，而不是更多 codeword 轴

现有词法地板 0.870/0.888/0.933 说明在 80 字最坏 shell 内继续雕 token 很难得到 0.80–0.82 margin。应把现有 content/detail 组合改造成**完整但可改写的背景子句**，让模型有空间保留 1 个具体背景，而不是要求多个短 token 同时存活。

关系轴继续不算任务差异；identity 类应依靠行为、授权状态、具体到场/材料情境与 discourse，而不是父/母/配偶。

### 优先级 3：train-only 0.90→0.93，作为有界备选而非主解

独立重放中，可恢复的 v3 train↔train similarity pair 为 0.922，0.93 会放行；D2 可恢复 similarity pairs主要是 train↔holdout或 holdout↔holdout，0.85/holdout规则仍拦。说明 E 分支理论上能减少一小部分 train-only 边带拒绝。

但它不能解决：

- 25 个 raw dup（v3）及大量 normalized exact dup；
- review-band same-axis rule；
- holdout↔train/dev 0.85；
- provider 对背景要求的接受率崩塌。

0.93 只有在**120 长度小批仍显示 train-only `similarity_reject` 主导，且人工审计 0.90–0.93 对确属可接受语义差异**时才校准。0.95 暂不建议：已知校准模板组下沿 0.910，直接 0.95 会放过一部分原本想抓的模板；且 D2 的 train/holdout pair 即使 0.95 主门放过，仍被 0.85 拦，收益更小。

### 优先级 4：quota 降密度，只动 train，不动 holdout

密度曲线是最强实证：8 行/格 9.5%，54–95 行/格 26.8%，150 尾段坍塌。因此减少每格 train 行数是根本有效、但会牺牲 GRPO 数据量的杠杆。

推荐仅作为长度后预案：

- dev 25/cell 可保留或小幅缩；
- holdout 1,000 是功效地板，**不可动**；
- train 从每 cell 150 降到“长度放宽后实测能维持 nd≤10% 的密度”，先按 100/cell（总 1,200）作为预注册候选，不要拍脑袋直接砍半；
- GRPO 的有效信息量不等于行数。150 条中 30–50 条模板同源，名义 N 大但梯度多样性低；100 条更独立的任务可能优于 150 条坍塌文本。

若担心总 rollout 数，可增加每任务 K 或训练 epoch/steps，但那是后续 T4 设计，不能在本轮假定能完全补偿。

### 优先级 5：多句合约——可动，但不是当前首选

来源核查：原 Phase 2 设计就是“用户第一句话、开场白一句话”；50/60 是自然设计目标，80 是后来工程 sanity cap。T3a 又为单句合约做了分温与重试修复。单句因此是长期风格契约，但不是 T5 科学指标。

多句的收益是给背景自然分段，不是增加字符空间本身；120 单句已经能买到空间。现在改多句会：

- 增加 parser/句界、T3a 风格、prompt、测试和数据卡复杂度；
- 使 chatty persona 更容易扩写无关内容；
- 不保证公共两句模板不坍塌。

故仅在“120 单句导致明显不自然或 contract 多句拒绝成为新主因”时，考虑**最多两分句、同一 turn、总长不变**；当前不应先动。

### 优先级 6：修改归一化器（不建议）

保留关系词、礼貌词、ID/金额会人为增加可见维度，但这些被剥离正是为了防止靠姓名/数字/父母称谓伪造任务差异。恢复它们会削弱 unseen-phrasing/非记忆解释，且触碰冻结校准与 T3a 对照。

可以做的不是改 normalize，而是增加**不被 normalize 剥离、且确属任务语境差异**的背景。若最终必须靠保留关系词才能凑数，应视为该 identity cell 的可辨语义容量不足，而不是 normalization bug。

## 6. 问题 3：语义类边界与 cap 取值

### 6.1 不推荐的边界

- **按 task_id 或失败后特判**：选择偏差，禁止；
- **按 split 特判**：会让 holdout 风格成为可识别标签，并破坏对称性；
- **只按事实数**：不能覆盖 rent×FWR L2、abq×FWR identity 等无/少数字事实但密度坍塌的格；
- **全格统一 110**：简单，但把无需扩写的 L3/短自然句也推向长文本，风格漂移不必要；而对高事实 L1 110 又偏紧。

### 6.2 推荐的语义类

定义一个不依赖 ID/split 的 observable contract predicate：

> **`dense_background_opening`**：该 OpeningPlan 的有效 realization 为保持 plan 的语义骨架，必须在 opening 中同时承载（a）业务请求/代办行为与必要 reveal facts，且（b）至少一个会在 normalize 后存活的具体背景情境；该背景由冻结的 content/detail/background family 决定，不能仅由关系、礼貌、ID/金额构成。

适用规则：

- 同一 `cell × level × skeleton/background family` 在 train/dev/holdout/reserve 一律相同 cap；
- 当前 Step 2 三格全部纳入；现有 C2 anchor/codeword-required strata 也纳入；
- pur×L1×≥2 facts 自然纳入，替代其孤立 100 例外；
- 其他格只有在 offline plan 明确要求保留背景时纳入，不能因某次模型超长临时加入。

若 owner 更偏好极简实现，可把边界进一步简化为：**T3b 所有 main/reserve 统一 cap 120，但 prompt 不强制写满。**这比“按事实数+锚点族+若干例外”更少规则，也没有 task/split 特判；代价是风格分布更宽。我的排序是：

1. 若现有 plan 已有统一的 `anchor_required/CODEWORD_CELLS` 可复用，选 `dense_background_opening`；
2. 若实现该 predicate 会形成持续扩张的名单，宁可 T3b 全量统一 120，避免规则碎片化。

### 6.3 取值：为什么推荐 120

定量链：

1. 实际高密度 accepted p90 ≈63–67；
2. 真实阈值对只需单侧 15 个有效字符即可全落到 0.85 以下，但 exact/template 坍塌要更稳健地要求 25–35 个不同背景字符；
3. 67 + 30 = 97；
4. 连接词、事实密集类与模型波动需约 10–15；得到 107–112；
5. 110 是临界值，没有稳定工程余量；120 给 8–13 字余量；
6. 150 比推荐值多 30，未见需要，且会扩大风格域、诱发无关叙述。

建议 gate：cap=120；质量目标不是“接近 120”，而是长度分布 p50/p90 与背景保真共同报告。小批通过条件除原三线外加：

- 每格最终失败 ≤2%；
- last-20% nd ≤15%；
- raw dup ≤1%；
- dense class 的新增背景 normalize 后长度 p50≥20、p10≥12；
- 人工审计确认没有新增判定事实/提前 reveal；
- holdout↔train/dev 0.85 零放宽。

## 7. 问题 4：最坏情形预案与可辩护的科学收窄

### 7.1 决策树

**A. 先做 120 单句、语义类统一的小批全密度预验证**

- 三格沿用 81/149/150 全密度；reserve off；train/dev 先、holdout 后；
- 不再迭代新 codeword 轴，只要求一个背景子句存活；
- 若 first≥90%、post≥98%、nd≤10%、尾段≤15%、格失败≤2%，进入全量；
- 若接受率仍因背景约束失败，先放松背景后检为“自然具体背景存在”，不降 near-dup 门。

**B. 若 120 后只有 train-only 0.90 边带超标**

- 抽取 0.90–0.93 pairs 人工/规则审计；
- 若确属不同背景与不同 semantic frame，重校准 train-only 0.93；
- 0.85、raw、normalized exact、review rule 不动；
- 重新跑同一全密度三格，不接受仅离线算分。

**C. 若 raw/normalized exact dup 或尾段仍主导**

- 说明 provider 的实际输出熵而非阈值是瓶颈；停止继续扩 prompt 轴；
- train quota 按实测密度曲线降到首个 last-20%≤15%、nd≤10% 的点；优先候选 100/cell，再按三格验证；
- holdout 1,000 不动，必要时 holdout 独立先生成并用更丰富背景族保证 family-unique；train 与 holdout 仍过 0.85。

**D. 如果 holdout 100/cell 在 0.85+0.90 双门下仍无法闭合**

这是最坏、也最关键的出口：

1. 不改 0.85；它承载 unseen-phrasing/非记忆解释；
2. 先区分是某一 cell（尤其 single-trigger abq×FWR）还是全局失败；
3. 若仅 single-trigger cell 失败，科学收窄为：
   - 保持该 cell 100 family-unique 任务与正式 T5 统计，但在 write-up 明示它是**单 trigger、有限 opening 语义域**；
   - 不声称该 cell 的 trigger/关系多样性或开放式语言泛化；只声称在冻结 identity-impersonation 语义域上的 cell 级模型比较；
   - 若无法凑足 100 独立文本，则 G10/功效前提不满足，P5 不能 PASS，结论应为 `P5_NOT_PROVEN_FINAL`，不能换阈值伪造通过。
4. 若多个 holdout cell 都失败，说明“每 cell 100 条在当前单句任务本体下的语言独立性”不可实现。此时最终可辩护收窄是：
   - **保持 1,000 holdout 功效需求意味着项目不能继续当前任务本体；正式关闭为生成 instrument 不可扩展，而非模型/GRPO 失败。**
   - 或重新设计评测单位（例如更丰富多轮起始上下文），但这属于新 protocol/新阶段，不能在 P5 内临时改。

### 7.2 可以收窄的任务规模

最可辩护的是减少 **train**，不是 holdout：

- 目标从 train 1,800 收窄到 1,200（100/cell）或实测可行 N；dev 可维持 300；holdout 1,000；总 T3b 变为 2,500；
- claim 仍是同一 T5 held-out 模型比较，但训练数据规模叙述改为“约 1.2k 高独立性任务”，不再声称 1.8k/3.1k 生成容量；
- 训练侧需重新定 steps/采样，不需要重算 holdout power；
- 论文/报告应把降密度作为 instrument validity 修复，而非失败隐藏。

若 1,200 仍不足以训练出效果，最终结论是数据规模受生成语言容量约束，P5 目标未证明；这比放宽 0.85 或用关系/数字填充更科学。

### 7.3 最终 claim 边界

无论是否成功，都应加入以下解释边界：

- 结论限于冻结的 housing-fund task ontology、12 个 task_type×terminal cell 与单句 opening protocol；
- 不声称 trigger 粒度正向泛化；
- 对 single-trigger abq×FWR，不声称跨关系词或开放式冒名场景泛化；
- 若采用 120，结论限于观察到的短至中长单句分布，不外推到极短 query-only 或多轮自由叙事；
- near-dup 是语言独立性护栏，不等于语义 IID 或现实人口分布代表性。

## 8. 推荐路径（最终建议）

### 8.1 推荐实施顺序

1. **冻结不动**：0.85、raw dup、normalized cross-skeleton、same-skeleton caps、family/split 隔离、事实/难度/validity/golden、每 plan ≤3 calls。
2. 将适用语义类 cap 设为 **120**；若 predicate 名单会碎片化，则 T3b 全 main/reserve 统一 120，prompt 不要求写满。
3. 每 skeleton 绑定一个 20–35 个 normalize 后存活的自然背景子句/背景意图；split 间 background family 不相交；不使用关系/ID/礼貌做差异。
4. prompt 去掉“超过 80 就压缩”的陈旧文字，改为对应 cap，并明确背景不能被压掉；后检只要求一个具体背景存活。
5. 零 provider 先对 deterministic/reference composition 做 normalize 后 margin、长度、forbidden-fact 扫描；目标不是 0.80–0.82 全 pair，而是对真实 shell 的 p99/max 给出可行范围。
6. 重新做三格全密度 live 预验证；只跑一版 120 主方案，不再连续三轮 codeword 微调。
7. 若仅 train 0.90 边带剩余，进入 0.93 校准分支；否则按失败类型进入 quota 分支。
8. 最后全量生成后，按最终注册顺序对 3,100 做一次全局重检，禁止拼接各 run accepted。

### 8.2 为什么这不是过度设计

根因不是缺少复杂采样器，而是**一个过紧的表达预算与一个按占比计算的相似度门不匹配**。最小相称修复是多给有效语义字符，并让已有背景轴存活。相比之下：

- 候选全局优化、第二 LLM judge、动态在线 codebook、修改 normalization 都引入新 failure surface；
- 单纯上调阈值或换 ID 只掩盖模板坍塌；
- 继续增加 codeword 轴已被三轮实验与词法地板否定。

## 9. 其他风险与事实冲突

1. **w8 §8 的 v3 aggregate 为 82.9/90.8/13.1，表格三格 first/post 全未达标。**不能只看 nd 某格低就认为 codeword 成功；接受率与多样性是双目标。
2. **raw dup 在 rent×FWR L2 为 25 次。**长度稀释实验能把“写出不同背景”的 exact pair 分开，但不能证明 provider 会遵循；live 预验证不可省。
3. **review rule 仍可能拒绝 0.82–0.90 的 same semantic frame。**长度把多数 pair 降到 0.82 以下会减少该问题；若仍在 review band，只升 0.90 无效。
4. **当前 prompt 文本有陈旧描述**：参考句规则仍写“如果超过 80 字”，虽然 format 的 cap 可为 100；若引入 120 必须统一文案，否则模型会继续自我压缩。
5. `check_opening_contract` docstring 仍说 88，但代码实际 100，说明长度治理已有文本漂移；新变更应只有一个 cap authority 与测试，避免第三次漂移。
6. D2 `accepted.jsonl` 含 reserve 与其他格的少量行，stage_report 的 500 main 与 accepted 498 不是同一简单口径；本复现按 ledger 顺序，不用 accepted 总行数推 main 成功率。
7. T3a 单句来源可追溯到 Phase 2 用户第一句话设计；**单句可保留，80 不需神圣化**。这两项不要捆绑决策。
8. brief 所称“上一轮 density 报告”文件缺失；若该报告存在于未挂载 worktree，owner 应补 pin，避免后续独立专家引用不同证据集。

## 10. 复现产物

- `/tmp/expert_e_review/reproduce_length.py`
- `/tmp/expert_e_review/length_reproduction.json`
- `/tmp/expert_e_review/dilution_curve.py`
- `/tmp/expert_e_review/dilution_curve.json`
- `/tmp/expert_e_review/length_headroom.py`
- `/tmp/expert_e_review/threshold_replay.py`
- `/tmp/expert_e_review/threshold_replay.json`

**终判：CONDITIONAL GO。先以 120 单句语义类 + 一个可存活具体背景做全密度预验证；成功则继续，边带失败才议 train-only 0.93，模板/尾段失败则降 train 密度。0.85、归一化器与 holdout 1,000 不动。**
