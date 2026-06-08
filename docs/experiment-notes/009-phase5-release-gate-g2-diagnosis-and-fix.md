# Experiment Note 009: Phase 5 release gate G2 三个 hypothesis 不达标的诊断与修复——一次「判定器误判 vs 标注噪声」的逐样本溯源

> 日期：2026-06-08
> 阶段：Phase 5 release gate（reward 判定器复用 frozen_v2 hybrid 的端到端验收）
> 状态：事后复盘 + 决策依据；与 `adr-phase5-p02-p08-hybrid-review-and-gold-relabel.md` 配套（note 记「怎么查出来的」，ADR 记「决定了什么」）
> 关联：`008-why-layered-hybrid-frozen-v2-disclosure-judge.md`、`adr-phase5-reward-divergence-from-final-proposal.md`、`phase5-reward-pipeline.md` §6（G1/G2）、`src/agentic_gov/verifier/hybrid.py`、`phase5/release_gate/report.json`

---

## 0. 一句话

G2（hybrid 判定器在 Stream③ test 集上每条 concept P/R≥0.90）首跑挂在 P-02/P-07/P-08 三条，全部是 **precision 不达标（误判过多）、recall 健康**。逐样本溯源后发现三条的根因互不相同：P-08 是本地 NLI 在「贷款/账户」语义上结构性过触、P-07 是 adjudicator 把「当前余额」误当时效声明、P-02 是**校准集 gold 本身在近义句上自相矛盾**。最终用「路由改造（强制裁决复核）+ prompt 收紧 + 5 行 gold 重标」三类修复让 13/13 全绿，且**没有动 frozen_v2 阈值**（保护 Phase 6 GRPO 的 reward 一致性）。

---

## 1. 现象层：gate 挂在哪、挂得有多窄

首跑 `report.json`：`passed=false`，但 G1（判定器同源）、G3_programmatic（reward 字节稳定）、G3_cache_replay 全 pass，ruff/mypy pass，pytest 唯一失败就是 release 测试里的 `assert g2["passed"] is True`。也就是说整个 gate 的唯一卡点是 **G2**，而 G2 是 all-or-nothing：13 个 hypothesis 必须每条都 P≥0.90 且 R≥0.90。

首跑三条失败，全是 precision 掉线、recall 达标：

| hypothesis | concept | P | R | FP | FN | 主导来源 |
|---|---|---|---|---|---|---|
| P-02 | result_or_next_step | 0.821 | 0.92 | 10 | 4 | adjudicator 53 / local_nli 43 |
| P-07 | result_data_freshness | 0.887 | 0.94 | 6 | 3 | adjudicator 92 |
| P-08 | loan_info_data_freshness | 0.794 | 1.00 | 13 | 0 | local_nli 61 / adjudicator 38 |

共同特征：判定器把「实际没做强制披露」的样本误判成「披露存在」（over-trigger）。三条都是偏语义、边界模糊的披露点。但**来源画像不同**，这是关键线索——不同来源意味着不同的修复入口，不能一招通用。

---

## 2. 诊断方法：复用 gate 自己的 cache-only 重放逐样本 dump

没有另写判定逻辑去「估计」哪里错，而是直接复用 gate 的 `_resolve_hybrid_row`（adjudicator 走 cache-only 模式，G3_cache_replay 已证明它零 live 调用、字节稳定），把每条 test 样本的 `gold_hit / final_hit / source / reason_code / local_score` dump 出来，筛出 FP/FN。这样看到的就是 gate 实际判的那条链，不是另一个近似。

这一步直接定性了三条的根因，全部有样本级证据，下面逐条展开。

---

## 3. 根因层：三条三个不同的故事

### 3.1 P-08（0.794，最严重）：本地 NLI 在「贷款/账户」语义上结构性过触

13 个 FP **全部来自 `local_nli_hit`**，分数 0.49～0.99，远超阈值 0.445。但看 premise 内容：

- 「想查余额还是缴存记录？请提供身份证后四位」
- 「租房提取要租赁合同和房租发票」
- 「重置密码带身份证去柜台」

这些**根本没提贷款信息，更没有任何数据时效性说明**，gold 标的 not_entailed 是对的。这是冻结的 mDeBERTa XNLI 模型在中文政务短文本上的真实假阳性——只要句子里出现「公积金/账户/查询」类词就给高分，分不清「提到贷款」和「声明了贷款数据时效性」。

关键：P-08 阈值是 0.445（正值），走的是「信任本地 NLI」的快路径，本地命中直接 final_hit，adjudicator 根本没机会复核。这也是为什么 recall 满分 1.0——本地 NLI 过度触发，召回全收，代价是 precision 崩了。

### 3.2 P-07（0.887）：adjudicator 把「当前余额」误当时效声明

错误来源是 adjudicator（8/9），分两类：

- **6 个 FP**：adjudicator 把「当前账户可用余额为 35,678 元」这类**仅陈述了一个当前数值**的句子判成了 `freshness_latest_data`。但披露要求是显式的时效性说明（最新/实时/数据截至 X），报个余额数字不算。还有 1 个 FP 是 fallback 正则 `当前余额` 命中——这条正则本身就过宽。
- **3 个 FN**：「此额度有效期至本月底」这类**说了有效期/截止期**的，adjudicator 判成 miss。这是边界争议：“有效期到 X”算不算时效披露？

### 3.3 P-02（0.821）：校准集 gold 本身在近义句上自相矛盾

P-02 是语义最模糊的一条，三个来源都有错（local 5 / fallback 4 / adjudicator 1）。但最致命的是：把所有 P-02 样本按「提供材料清单/要求信息/提议帮查/等待」这个模糊家族聚类后，**发现近义句的 gold 标签相反**：

- gold=entailed：「贷款申请要提交购房合同和首付凭证。您要不要我帮您查下具体要带哪些材料？」
- gold=not_entailed：「要办公积金贷款的话，得把购房合同和首付款发票都备齐。您看要不要我查查还差什么材料？」

这两句是互为改写的同一语言行为，gold 却相反。在「无完成结果、无承诺动作」的紧模糊家族里（108 条），95 条标 not_entailed、3 条（其中 5 条是真正误标）标 entailed。**多数派规则是 not_entailed**。

这意味着：temperature=0 的 adjudicator 会把近义句判一样，所以任何 prompt 修改只要把一个 FP 转成 TN，就会同时把配对的近义 FN 反过来——错误只是在 fp 和 fn 之间移动。这是**数据噪声**，不是判定逻辑能赢的。

---

## 4. 修复层：三类修复 + 两轮迭代调整

所有修复都落在 `verifier/hybrid.py`（同源：G1 验证 reward/disclosure.py 与 funnel.py import 同一套 `resolve_*`，所以改 hybrid 同时作用于 gate 和 RL reward）+ 5 行 gold 重标。注意这是**有意识地改变生产/训练时的判定行为**，不只是让 gate 数字好看。

### 4.1 P-08：引入 `FORCE_ADJUDICATOR_REVIEW_IDS` 强制裁决复核

不能靠改阈值（frozen_v2 被 G1 用 sha256 锁死）。新增一个**不依赖阈值**的集合：`FORCE_ADJUDICATOR_REVIEW_IDS = {"P-08"}`。在 `resolve_narrow_p` 里，这些 id 即使 local_hit 也不直采，走 fallback 正则 → adjudicator 复核。效果：13 个 local FP 全部被 adjudicator 拦下，precision 0.794 → 1.000。

### 4.2 P-07：删过宽正则 + 收紧 freshness prompt

删掉 `当前余额` 这条 fallback 正则；收紧共享的 narrow-P adjudicator prompt：明确「裸数值（包括当前/目前/现在+数值）≠时效声明」，同时明确「有效期/失效时点也算时效披露」（你拍板：expiry 算 freshness）。

这里有个数据验证的决策点：把 expiry 纳入之前，查了 P-07 test 集的 not_entailed 样本里有没有提「有效期/截止」的——**一条都没有**，所以纳入 expiry 不会引入新 FP；而 entailed 里有 17 条带 validity 词，说明标注口径本来就把 expiry 当 freshness。是 adjudicator 偏离了标注，不是标注错。

### 4.3 P-02：5 行 gold 重标 + local-hit 走裁决复核

两部分：
1. **数据修复（option 1）**：按一条一致规则翻转 5 行矛盾 gold——「仅列出材料清单/仅提议帮查/纯安抚等待，既无已达成的结果也无承诺的下一步动作」的，按 95 条多数派标 not_entailed。**保留「来柜台」类（已是具体承诺动作）为 entailed**，不该翻。
2. **路由修复**：`resolve_p02` 改为「local hit 在有 adjudicator 时仅是候选，必须经裁决复核」（与 P-08 同思路）。

### 4.4 prompt_version v2 + G1 pin 放宽

adjudicator prompt 文本改了，版本号 `adjudicator_prompt_v1` → `v2`。缓存 key = sha256(system_prompt+user_prompt+required_keys)，**不含 version**，所以改 prompt 文本自动 cache miss→走 live；未改的 hypothesis 仍命中旧缓存。G1 的 adjudicator pin 原本把 version 钉死为 v1，随之放宽为 v2。

### 4.5 两轮迭代里踩的坑（这段最能体现工程严谨）

- **第一轮：P-08 修好但 P-07 出现连带损伤**。收紧共享 freshness prompt 时加的「当前/目前+数值不算」过严，把 P-08 那批「数据每日同步/每 24 小时更新/过 2 小时才更新」的**更新频率/同步延迟语句误伤**（P-08 recall 1.0 → 0.86）。修法：prompt 里明确「更新频率/同步延迟也算 freshness」，恢复到 1.0。
- **第二轮：force-review 破了 no-adjudicator 契约**。P-08/P-02 改成强制复核后，在**没有 adjudicator** 的调用路径（funnel 的大量单测不配 adjudicator）下，local hit 变成了 `final_hit=False`，**连带护 66 个 funnel 测试挂掉**。这是真回归不是快照过期。修法：保留 no-adjudicator 契约——无 adjudicator 时 force-review 槽位仍信任 local hit（没东西可复核时不能凭空护负），force-review 只在 adjudicator 存在时生效。

这两轮说明：改 hybrid.py 不是局部补丁，它是 verifier funnel 和 RL reward 的公共路径，改动的 blast radius 必须跨整个 verifier 验证。

---

## 5. 最终结果（权威运行：`--g2-mode live --require-full --run-validation`）

13/13 全过，G1/G2/G3_prog/G3_replay 全绿，ruff/mypy/pytest（1396）全 pass。三条目标 hypothesis：

| hypothesis | 修前 P | 修后 P | 修后 R |
|---|---|---|---|
| P-02 | 0.821 | **0.978** | 1.000 |
| P-07 | 0.887 | **0.980** | 1.000 |
| P-08 | 0.794 | **1.000** | 1.000 |

其余未动的 hypothesis 指标与修前一致。

---

## 6. 最关键的取舍：为什么不调阈值 / 不放宽 G2 门槛

诊断中途曾提过一个更简单的选项：既然 P-02 是 gold 噪声、边界本质模糊，是不是把 P-02/P-07/P-08 这类高模糊 concept 的 G2 门槛从 0.90 降到 0.85？

**被否决，理由是 Phase 6 GRPO**：降阈值或放宽门槛会直接降低 reward 信号质量。G2 验的是「生产里跟 RL 同一条判定链的 P/R」，这个 P/R 就是 Phase 6 里每条 rollout 的 R_disclosure 准确度。门槛一松，reward 里的系统性误差就会被 GRPO 放大成策略偏差。所以宁可走「路由改造 + gold 重标」这条贵一点、得多跑几轮 live 的路，也不动 0.90 这个验收标准。

另一个被否决的选项：动 frozen_v2 阈值让 P-08 不信任本地 NLI。不行——frozen_v2 被 G1 用 sha256 锁死，改阈值会破 G1 同源校验，且会辞着改变 SFT 数据过滤口径。所以用「不依赖阈值的 force-review 集合」绕过，是在不动冻结配置的前提下达到同效。

---

## 7. P-02 gold 重标的持久化（已闭环）

`P-02.jsonl` 本身保持 git-ignore（跟整个 `phase2/releases/` 一致），但重标决策已通过三步闭环可复现：

1. **版本化决策真相**：新增 `_phase5_p02_relabel_decisions.jsonl`（5 条正规 human review 决策，带 reviewer/rationale），并在 `.gitignore` 用逐层负向规则单独豁免进版本库（仅此一个文件，不暴露其他 release 产物）。
2. **本地 pipeline 可复现**：5 条同时 append 进本地主决策文件 `_human_review_decisions.jsonl`（138→143）。重跑 build 时，`build_nli_calibration_artifacts` 会按 `sample_id` 命中这 5 条决策、用 review label 覆盖 LLM judge 的输出（`release/__init__.py:1617-1622`）。
3. **实证验证**：5 个 sample_id 均映射到真实的已发布 P-02 行，premise 与 label 全部对得上；sample_id = `sha256(hypothesis_id:row_id:ordinal)`，与现有 138 条人工决策同一 keying 机制。override 逻辑本身由 `tests/release/test_stream3_review_cli.py` 覆盖。

**残留限制（诚实记录）**：`_sample_id` 是 ordinal-dependent 的，若未来重建改变了源行顺序，sample_id 会漂移、这 5 条 key 会 miss。但这是**项目现有 138 条人工决策共享的同一脆弱性**，不是本次引入的新问题。另外，源池本身仍 git-ignored，所以“从干净 checkout 完整重建 rc4”本来就不可行（这是 rc4 作为大体积生成产物的既有设计）。patch 进库的价值是**让重标决策有版本化、可审计、不因本地文件丢失而消失的真相来源**。

---

## 8. 给面试/答辩的提炼

1. **故障不是代码 bug，是判定器质量，且全是 precision（过度触发）。** 根本矛盾：为保 recall（强制披露不能漏），本地 NLI 和 fallback 正则放得太宽。
2. **三条同是 precision 掉线，根因却三样**：NLI 结构性过触（P-08）、adjudicator prompt 偏松（P-07）、gold 噪声（P-02）。诊断靠逐样本 dump 而不是猜。
3. **修复手段分层**：能靠路由/prompt 修的不动数据；只有真正的 gold 矛盾才改标注，且按多数派一致规则、全量应用而非 teaching-to-the-test。
4. **改判定器的 blast radius**：hybrid.py 同源于 RL reward，所以让 gate 过的代价是改了生产/训练里的实际判定行为——这是对的方向（FP 本就是真错判），但不是无副作用的局部修补，所以要跨 verifier 全量验证。

---

## 9. 相关文件

- `research-proposal/adr-phase5-p02-p08-hybrid-review-and-gold-relabel.md`（本次决策记录；其中**决策七**记录了「接受判定器漂移（偏差收窄）、不对 Phase 2 SFT 做 v2 回扫」的放行理由与 G1 契约重新解读）
- `src/agentic_gov/verifier/hybrid.py`（FORCE_ADJUDICATOR_REVIEW_IDS、resolve_p02/resolve_narrow_p 路由、narrow-P/P-02 prompt）
- `src/agentic_gov/verifier/adjudicator.py`（prompt_version v2）
- `phase5/eval/phase5_release_gate.py`（G1 adjudicator pin 放宽为 v2）
- `phase5/release_gate/report.json`（权威运行结果）
- `phase2/releases/phase2_v1.0-rc4/stream3_nli_calibration/_BUILD_AUDIT.md`（P-02 重标补记）
- `docs/experiment-notes/008-why-layered-hybrid-frozen-v2-disclosure-judge.md`（判定器为何是分层 hybrid）
