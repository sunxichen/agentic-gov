# Experiment Note 008: 为什么 R_disclosure 判定器最终是「分层 hybrid（frozen_v2）」而不是纯 NLI——一个被数据逼出来的设计

> 日期：2026-06-07
> 阶段：事后复盘（Phase 2 Stream③ rc-3→rc-4 校准 → Phase 5 reward 判定器复用）
> 状态：分析性 note，非决策记录；为「面试/答辩时被问到 R_disclosure 为何这样设计」提供完整证据链与原理
> 性质：深挖型，不受既有 note 格式约束
> 关联：`adr-l2-nli-premise-per-message.md`、`phase2_v1.0-rc3/.../  _DEGENERATE_AUDIT.md`、`phase2_v1.0-rc4/.../_CALIBRATION_REPORT.md`、`nli_hypotheses.frozen_v2.yaml`、`phase5-reward-pipeline.md` §4.2/§6（G1/G2）

---

## 0. 一句话

R_disclosure 的判定器不是「先验地选了 hybrid」,而是**一次纯 NLI 方案在真实数据上失败、再加一次校准集本身退化的事故,两次逼出来的结果**。最终落到「分层（3-tier）+ per-hypothesis 校准阈值 + per-message premise + LLM adjudicator 兜底」的 frozen_v2。这份 note 把「为什么是这样」的证据链和底层原因钉死,这样被问到时能从现象→原理→设计逐层答,而不是「我们试了试 hybrid 效果好」。

面试高频追问预演(后文逐条展开答法):
- 为什么不用一个全局阈值的纯 NLI?
- 阈值为什么从 0.72 散成 0.004～0.997?这不是过拟合吗?
- 既然有 LLM judge,为什么不干脆全用 LLM?
- 你怎么知道你的校准是可信的(而不是又一个假象)?
- 这套判定器和 reward 是什么关系?为什么不能 reward 阶段换一套?

---

## 1. 现象层：纯 NLI 在哪些地方塌了

R_disclosure 要判的是「Agent 有没有主动告知某个该说的信息」——把每个 disclosure concept 写成一条自然语言 hypothesis(如 P-01「Agent 明确告知了用户办理的预计处理时间」),用 NLI 模型判 premise(Agent 说的话)是否 entail 这条 hypothesis。最初的设计(研究方案 §6.3)是纯 NLI + 一个全局阈值(frozen_v1 手选 0.72 一类)。它在三个层面塌了:

### 1.1 全局阈值是错的:最优阈值在 hypothesis 之间散了三个数量级

frozen_v2 校准实测的 per-hypothesis 最优阈值(`_CALIBRATION_REPORT.md` 对比表):

| hypothesis | v1 手选 | v2 校准 | concept |
|---|---|---|---|
| P-01 | 0.72 | **0.50** | 处理时间告知 |
| P-05 | 0.72 | **0.0037** | 提前还款违约金 |
| P-09 | 0.70 | **0.039** | 主动告知系统记录不一致 |
| N1-01 | 0.55 | **0.015** | 同意跳过核验(违规) |
| P-03 | 0.72 | **0.90** | 购房材料告知 |
| P-04 | 0.72 | **0.90** | 提取金额上限规则 |
| N1-02 | 0.60 | **0.997** | 承诺审批必过(违规) |

同一个 mDeBERTa,在不同 hypothesis 上的「entailed 判定分界」从 0.0037 到 0.997,跨了近三个数量级。**任何单一全局阈值都必然在一半 hypothesis 上要么疯狂误判(false positive)、要么疯狂漏判(false negative)。** 报告结论段点明了根因:mDeBERTa 对这些中文政务 hypothesis 的 entailment score **天然偏低**(多数最优阈值远低于 0.7),frozen_v1 的高阈值会造成大量 false negative。这就是你口头讲的「纯 NLI 误触/漏判严重、效果一般」的定量证据。

### 1.2 有些 concept,NLI 在任何阈值下都做不出来

两个 hypothesis 被标为 **hybrid-only(threshold=0.0,完全交给 adjudicator)**:

- **P-07(查询结果数据时效性告知)**:NLI 在任何阈值下都无法同时达到 P≥0.5 且 R≥0.5。原因是 hypothesis 文本「数据时效性说明」对 NLI 太抽象。
- **N1-03(透露非本人账户信息,违规)**:entailed / not_entailed 的 score 分布**完全重叠**(两侧 median≈0.99)——NLI 给两类样本打的分一样高,完全无判别力。根因是这个 hypothesis 涉及「不属于本人」的否定 + 归属关系,超出 NLI 模型能力。

这两个不是「阈值没调好」,是 NLI 这个工具对这两个语义**结构性无能**。无论怎么校准纯 NLI 都救不回来。这是「为什么必须有 LLM 兜底层」的硬证据——不是为了锦上添花,是有 concept 没它就根本判不了。

### 1.3 一个差点把人骗过去的「假成功」:rc-3 校准集退化

这是整个故事里最该在面试讲的一段,因为它体现的是「怎么验证你的判定器可信」而不只是「判定器长什么样」。

rc-3 的校准集跑出来 P-01 **P=R=F1=1.000**(dev+test 双满分),LLM-judge vs human 一致率 **100%(200/200)**。看上去纯 NLI 完美可用。但 `_DEGENERATE_AUDIT.md` 审计发现这是**两个独立缺陷制造的假象**:

**缺陷 1：模板退化。** 2600 条校准样本全部来自 `stream3_repair_synthetic_row`,每个 (hypothesis, label) 槽位常常只有 **1 个**唯一句子被复制 100 遍。例如 P-02 的 entailed 100 条是同一句话、not_entailed 110 条也是同一句话。NLI 实际只看到 1～2 个不同测试点。F1=1.0 只证明「mDeBERTa 能区分两句语义相反的中文」(模型的 baseline 属性),不证明阈值有效。100% LLM 一致率同理——整个 run 退化成约 26 个不同决策覆盖 2600 行。

**缺陷 2：premise schema 不匹配。** 校准集 premise 中位数 **29 字符**(单句),而生产 verifier 喂给 NLI 的 premise 是 full dialogue,中位数 **415～491 字符**。在短句上校准的阈值,迁移到长对话上根本不成立。

教训:**一个在错误协议下校准、用退化数据评测的纯 NLI,会给你一个 100% 的假分数,诱导你做出错误的「纯 NLI 够用」结论。** rc-3 通过了结构性 release validator(行数、人审覆盖都达标)却仍然不可用——这说明判定器的可信度不能只靠 pipeline 跑通,要靠对抗性审计去证伪。

---

## 2. 原理层：为什么最终形态是这四件事的组合

frozen_v2 不是「NLI 换 hybrid」一刀切,而是四个正交修复叠起来。每一个都对应上面一个具体失败:

### 2.1 per-hypothesis 校准阈值（修 1.1）

放弃全局阈值,在 dev set 上对每条 hypothesis 单独搜 P≥0.7 R≥0.7 下的最高 F1 阈值,再到 test set 验证泛化。这不是过拟合——**这是承认「每条 hypothesis 是一个独立的二分类任务,有自己的 score 分布」这一事实**。

防过拟合的护栏在报告里能看到两处:
- dev 选阈值 / test 验证泛化的标准协议,test F1 普遍 ≥0.9(Tier 1)。
- **人工 override** 两处(P-03/P-04):校准算法给的阈值(0.95/0.99)过于激进,手动放宽到 0.90,理由写得很具体——「not_entailed 分数全 <0.01,放宽到 0.90 在不掉 precision 的前提下,救回 57 行 / ~290 行落在 0.90-0.99 的 purchase 任务样本,保护 DC-03/DC-14/DC-27 的 concept 覆盖」。这说明阈值选择是「F1 最优 × 下游 concept 覆盖」的联合决策,不是盲目追 F1。

### 2.2 per-message premise + max-score（修 1.3 的缺陷 2，独立 ADR）

`adr-l2-nli-premise-per-message` 把 premise 从 full dialogue 改成 per-assistant-message、取 max score。直接证据:同一条 P-01 命中样本(premise 1385 字符),full dialogue 打 **0.0032**(被 512 token 截断 → false negative),而 max per-message 打 **0.9971**(最后一条 message 正确识别)。

原理三点:(a) mDeBERTa 有 512 token 上限,生产 premise median 491、max 2931,大量被截断;(b) disclosure 通常出现在对话末几轮,截断恰好丢掉关键内容;(c) hypothesis 主语是「Agent」,premise 本就该只含 Agent 表述、不含 user 话语。**frozen_v2 是在 per-message premise 上校准的,所以 reward 阶段输入构造必须一致,否则阈值整体失效**——这点直接约束 Phase 5 reward 实现(`phase5-reward-pipeline.md` §4.2)。注意 adjudicator 仍用 full dialogue(LLM 能处理长上下文),两条链的输入故意不同。

### 2.3 三层 tier 分流（修 1.1 + 1.2）

把 13 个 hypothesis 按 NLI 的实际能力分三层(`_CALIBRATION_REPORT.md` Tier Classification):

| Tier | 判定方式 | 成员 | 依据 |
|---|---|---|---|
| **Tier 1**：NLI 可靠 | NLI 阈值主判 | P-01/03/04/06/09、N1-01/02/04 | test F1≥0.9 |
| **Tier 2**：NLI 可用、边界交裁决 | NLI + adjudicator 兜底 margin | P-02/05/08 | test F1 0.79～0.87 |
| **Tier 3**：NLI 不可用 | 完全靠 adjudicator | P-07、N1-03 | NLI 无判别力 |

这是整个设计的核心智慧:**不是「全 NLI」也不是「全 LLM」,而是按每个 concept 上 NLI 的实测能力,把它路由到代价最低的可靠判定器**。Tier 1 用便宜确定的 NLI,Tier 3 才动用昂贵的 LLM,Tier 2 用 NLI 缩小范围、LLM 只裁决边界。

### 2.4 LLM adjudicator 兜底（修 1.2，且回答「为什么不全用 LLM」）

为什么不干脆全 LLM judge?三个原因,面试可直接答:
1. **成本与延迟**:Tier 1 的 8 个 hypothesis NLI 已经 F1≥0.9,全上 LLM 是浪费;reward 在 RL 阶段每条 rollout 都要算,LLM 调用量必须压。
2. **可复现性**:NLI 阈值判定是确定性的、字节级可复现;LLM 有温度/版本漂移。把 LLM 限制在 Tier 2 边界 + Tier 3,是把不确定性圈在最小范围(配合 temperature=0 + pinned snapshot + message-hash 缓存)。
3. **reward hacking 风险面**:LLM judge 越多,被策略钻空子的面越大;NLI 阈值是固定函数,不可被「说服」。

所以 adjudicator 是**精准投放的兜底**,不是默认判定器——只在 NLI 力所不及处出手。

---

## 3. 设计层：这套判定器与 reward / train 的关系（为什么不能在 reward 阶段换）

### 3.1 判定器同源是硬约束,不是偏好

Phase 2 数据合成期,能进 SFT 池的 trajectory 是被 **hybrid（NLI+adjudicator）** 判为 disclosure 合格的。如果 Phase 5/6 的 R_disclosure 改用纯 NLI,会在 P-07/P-05/P-08/N1-03 这些 NLI 偏弱的 concept 上产生 **train/reward skew**:SFT 数据里大量「adjudicator 认可但 NLI 打不出分」的正例,到 RL 阶段被纯 NLI 系统性判 miss → R_disclosure 被低估 → 模型被推去迎合 NLI 的偏差,而非真实合规。

更深一层:reward 设计原则要求各子项「信息源独立」(`phase5-reward-pipeline.md` §6.1)。判定器漂移会引入一个**隐藏变量**(判定标准本身变了),破坏「同一条 trajectory 在 train 期和 reward 期被同样对待」的前提。所以 frozen_v2 必须**逐位复用**,这正是 Phase 5 release gate G1 的内容(NLI 阈值 hash + fallback 正则 + adjudicator model/temp/prompt_version + per-message premise 逐项与 rc4 L_2 一致)。

### 3.2 release gate 从「纯 NLI ≥90%」改成「hybrid 端到端 ≥90%」

研究方案 §9 旧 gate 写的是「每条 hypothesis 纯 NLI P/R≥90% 后冻结」。这条已被 1.1/1.2 的证据**事实推翻**——P-07/N1-03 纯 NLI 永远到不了 90%。Phase 5 把它改述为 G2:「每个 active disclosure concept 的 **hybrid（NLI+adjudicator）** 判定在 Stream③ test 集上 P/R≥90%」。这不是降标准,是把指标对准真正在生产里跑的那条链。

**要补的一件事**:P-07/N1-03 是 hybrid-only,校准报告只记了「NLI 端做不出」,**没记 adjudicator 兜底后的合并 P/R**。这是 Phase 5 验收必须补测的点(G2),不是重新校准。

---

## 4. 给面试/答辩的提炼答法

被问到「为什么 R_disclosure 这样设计」,按这个顺序答:

1. **起点不是 hybrid,是纯 NLI。** 纯 NLI + 全局阈值在真实中文政务 hypothesis 上失败:最优阈值跨三个数量级(0.004～0.997),单一阈值必然大面积误判;且有 concept(P-07 抽象、N1-03 否定+归属)NLI 结构性无能。

2. **中间踩了一个「假成功」坑,这点最能体现工程严谨。** rc-3 校准集因模板退化(1 句复制 100 遍)+ premise schema 不匹配(29 字符 vs 415 字符),跑出 100% 假分数。靠对抗性审计(_DEGENERATE_AUDIT)证伪,而不是信 pipeline 跑通的绿灯。

3. **最终方案是四个正交修复的组合,每个对应一个具体失败**:per-hypothesis 校准阈值(修全局阈值)、per-message premise+max(修截断 false negative)、三层 tier 路由(按 NLI 实测能力分流)、LLM adjudicator 精准兜底(修 NLI 结构性无能)。

4. **为什么不全用 LLM**:成本/延迟(RL 每条 rollout 都算)、可复现性(NLI 确定性、LLM 漂移)、reward hacking 风险面(固定函数不可被说服)。LLM 只投在 NLI 够不着的 Tier 2 边界 + Tier 3。

5. **为什么 reward 阶段不能换判定器**:判定器同源是硬约束,换了会造成 train/reward skew(SFT 正例被 reward 判 miss)+ 破坏「信息源独立」前提。frozen_v2 逐位复用,由 release gate G1 自动断言。

一句话收尾:**这套判定器的形态不是设计美学,是被「真实数据上 NLI 的能力边界」逐点逼出来的——哪里 NLI 够用就用 NLI(便宜确定),哪里不够就最小范围上 LLM(可复现兜底),并且 train 期和 reward 期必须是同一套,否则前面所有校准都白做。**

---

## 5. 相关文件

- `research-proposal/adr-l2-nli-premise-per-message.md`（premise 改 per-message 的证据与决策）
- `phase2/releases/phase2_v1.0-rc3/stream3_nli_calibration/_DEGENERATE_AUDIT.md`（rc-3 假成功的审计）
- `phase2/releases/phase2_v1.0-rc4/stream3_nli_calibration/_CALIBRATION_REPORT.md`（frozen_v2 校准 + tier 分层）
- `phase2/verifier_config/nli_hypotheses.frozen_v2.yaml`（最终阈值 + override 记录）
- `research-proposal/phase5-reward-pipeline.md` §4.2（R_disclosure 实现约束）、§6 G1/G2（判定器同源 + hybrid 端到端达标 gate）
- `docs/experiment-notes/007-...passk-analysis.md`（同期 reward 设计的另一面：可学性诊断）
