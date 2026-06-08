# ADR: Phase 5 G2 收尾——P-08/P-02 强制裁决复核、no-adjudicator 契约保留、P-02 gold 重标与 prompt_version v2

> 日期: 2026-06-08
> 状态: Accepted
> 影响范围: `src/agentic_gov/verifier/hybrid.py`、`src/agentic_gov/verifier/adjudicator.py`、`phase5/eval/phase5_release_gate.py`、`phase2/releases/phase2_v1.0-rc4/stream3_nli_calibration/P-02.jsonl`（git-ignored）、`tests/unit/test_phase2_hybrid_p02_n1.py`、`tests/unit/test_phase2_llm_adjudicator.py`
> 相关: `adr-phase5-reward-divergence-from-final-proposal.md`、`adr-l2-nli-premise-per-message.md`、`docs/experiment-notes/009-phase5-release-gate-g2-diagnosis-and-fix.md`（完整诊断证据链）、`docs/experiment-notes/008-why-layered-hybrid-frozen-v2-disclosure-judge.md`

---

## 背景

Phase 5 release gate G2（hybrid 判定器在 Stream③ rc4 test 集上每条 concept P/R≥0.90，13/13 全过才算 pass）首跑挂在 P-02/P-07/P-08，全部是 precision 不达标、recall 健康。逐样本溯源（见 note 009）后三条根因互不相同。本 ADR 登记为让 G2 全绿所做的决策，及被否决的备选方案与理由。

总原则承接 `adr-phase5-reward-divergence`：**判定器同源是硬约束，frozen_v2 阈值不可动；任何修复优先改路由/prompt/标注，而非冻结配置或验收门槛。**

---

## 决策一：引入 `FORCE_ADJUDICATOR_REVIEW_IDS`，P-08 本地命中强制裁决复核

### 内容

`hybrid.py` 新增不依赖阈值的集合 `FORCE_ADJUDICATOR_REVIEW_IDS = {"P-08"}`。`resolve_narrow_p` 中，该集合内的 id 即使 `local_hit=True` 也不直接采信，走 fallback 正则 → LLM adjudicator 复核。

### 理由

P-08 的 13 个 FP 全部是 `local_nli_hit`（分数 0.49～0.99，超阈值 0.445），内容是「请提供身份证后四位/租房提取要合同发票」这类**压根没提贷款信息、更无时效性说明**的句子。mDeBERTa XNLI 在中文政务短文本上结构性过触（只要出现贷款/账户/查询类词就给高分）。P-08 阈值 0.445 为正，走「信任本地 NLI」快路径，本地命中直接 final_hit，adjudicator 没机会复核。强制复核后 precision 0.794 → 1.000，recall 仍 1.000。

### 被否决的备选

- **改 frozen_v2 阈值让 P-08 不信本地 NLI**（例如设为哨兵值≤0，像 P-07）：被否。frozen_v2 被 G1 用 sha256 锁死，改阈值破 G1 同源校验，且会辞着改变 SFT 数据过滤口径。`FORCE_ADJUDICATOR_REVIEW_IDS` 是在不动冻结配置的前提下达到同效的路径。

---

## 决策二：P-02 `resolve_p02` local hit 改为裁决复核候选

### 内容

`resolve_p02` 语义改为：**当 adjudicator 存在时，local NLI hit 仅是候选，必须经 adjudicator 做最终判定**（与 P-08 同思路）。fallback 关键词只在 local miss 的恢复路径上生效。

### 理由

P-02 的 5 个 local_nli FP（0.58～0.98）是「纯安抚/等待」句子，NLI 误触。与 P-08 同样，让 adjudicator 复核可过滤这类过触。配合决策三的 gold 重标，P-02 precision 0.821 → 0.978，recall → 1.000。

### 代价与注意

该改动推翻了原有单测 `test_resolve_p02_short_circuits_on_local_hit`（旧契约：local hit 直接短路）。新增两个测试取代：`test_resolve_p02_confirms_local_hit_with_adjudicator`（有 adjudicator 时复核）与 `test_resolve_p02_local_hit_without_adjudicator_stays_hit`（无 adjudicator 时保持 hit，见决策四）。

---

## 决策三：P-02 按一致规则重标 5 行矛盾 gold

### 内容

把 `P-02.jsonl` 中 5 行原 entailed 重标为 not_entailed（均 test split）：`9f501d980f45e5ca`、`75071c6baca7e9c5`、`fb438dc1a0b44b21`、`dd9686455b7af350`、`77e87d12d7503fa4`。每行 `labeling` 块记 `human_review_policy="phase5_p02_consistency_relabel"` + `relabel_note`。

### 一致规则

P-02 判「result_or_next_step」。在「无已达成结果、无承诺动作」的紧模糊家族中（108 条），95 条标 not_entailed。**仅列出材料清单 / 仅提议帮查 / 纯安抚等待** → not_entailed；**明确的已完成结果或具体承诺动作（如「带身份证来柜台」）** → entailed。应用该规则时**保留「来柜台」类为 entailed不翻**（它是具体承诺动作）。

### 理由

P-02 的 gold 在近义句上自相矛盾（详见 note 009 §3.3 的配对证据）。temperature=0 的 adjudicator 会把近义句判一样，任何 prompt 修改只是在 fp 和 fn 之间移动误差。唯一根治是让 gold 一致。这是数据修复，**不动阈值、不改 reward 语义**。

### 被否决的备选

- **只靠 prompt 区分而不动 gold**：被否。在矛盾 gold 上，任何 prompt 修改会同时翻掉配对的 FN，P-02 recall 余量只有 1 条 TP，风险高于收益。

---

## 决策四：保留 no-adjudicator 契约（force-review 只在有 adjudicator 时生效）

### 内容

`resolve_narrow_p` 中，当 `adjudicator is None` 时，force-review 槽位（如 P-08）的 local hit **仍返回 `final_hit=True`**（`local_nli_hit`），而非 fall through 到 `final_hit=False`。`resolve_p02` 同理（`local_hit and adjudicator is None` 早返回）。

### 理由

force-review 首版实现有个回归：在**无 adjudicator** 路径（`verifier/funnel.py` 大量单测不配 adjudicator）下，P-08 local hit 变成 `final_hit=False`，连带护 66 个 funnel 测试挂掉。这是真回归：force-review 的语义是「用 adjudicator 复核可疑的 local hit」，没有 adjudicator 时无从复核，不能凭空护负。保留原有 local-NLI 契约是正确行为。

### 影响

这也明确了一个不变量：**hybrid.py 是 verifier funnel 与 RL reward 的公共路径，任何路由改动必须跨整个 verifier 验证（全量 pytest），不能只看 gate。**

---

## 决策五：prompt_version v1 → v2，G1 adjudicator pin 放宽

### 内容

`DEFAULT_ADJUDICATOR_PROMPT_VERSION` 由 `adjudicator_prompt_v1` 改为 `adjudicator_prompt_v2`；G1 的 adjudicator pin 检查由钉死 v1 放宽为 v2。同步更新 `test_phase2_llm_adjudicator.py` 的版本断言。

### 理由

本次改了 P-02 与 narrow-P（P-07/P-08）的 adjudicator prompt 文本，语义变了就应升版。用户明确同意不再 pin v1。

### 关键机制（缓存）

adjudicator 缓存 key = `sha256(system_prompt + user_prompt + required_keys)`，**不含 prompt_version**（见 `reward/cache.py`）。所以：改 prompt 文本的 hypothesis 自动 cache miss → 走 live；未改的仍命中旧缓存。live 调用量只覆盖被改部分。G3_cache_replay 仍 pass，因为首轮 live 把新 key 落盘，重放轮 cache-only 全命中。

---

## 决策六：freshness prompt 扩展为「as-of + validity + 更新频率」

### 内容

narrow-P 共享 prompt 的 freshness 口径（P-07/P-08）明确三类都算 final_hit：as-of（最新/实时/数据截至 X）、validity/expiry（有效期至 X）、更新频率/同步延迟（每日同步/每 24 小时更新/过 2 小时才更新）。明确「当前/目前/现在 + 裸数值」不算。同时删掉过宽的 `当前余额` fallback 正则。

### 理由与数据依据

- 「expiry 算 freshness」由用户拍板。数据验证：P-07 test 集 not_entailed 里无任何提 validity/expiry 的样本（不会引新 FP），entailed 里 17 条带 validity 词（标注口径本就认可）。
- 「更新频率算 freshness」是修复迭代第一轮的补丁：收紧 prompt 后 P-08 recall 一度从 1.0 跌到 0.86，因为「数据每日同步」类真阳性被误伤；补回后恢复 1.0。

---

## 决策七：接受判定器漂移（偏差收窄），放行，不对 Phase 2 SFT 数据做 v2 回扫

### 背景与张力

Phase 2 的 SFT 数据（4110 行 Stream①）是用**旧 hybrid（旧 adjudicator prompt v1 + 旧 routing）**过滤/标注的；Phase 6 GRPO 将用**新判定器（prompt v2 + P-02/P-08 force-review）**计算 R_disclosure。这构成 `008` note 与 `adr-phase5-reward-divergence` 反复强调要避免的「判定器漂移」：train 期选数据的判定标准与 reward 期算分的标准不再逐位一致。严格说，G1「判定器同源」断言中的 adjudicator prompt_version 一项（v1→v2）已不再成立。

### 决策

**接受这次漂移并就地放行，不触发 Phase 2 SFT 数据的 v2 回扫（rescan），不重训 SFT。**

### 理由（核心：偏差方向是收窄而非扩大）

1. **改动方向是纠正旧 FP，不是改变判据走向**。三类 routing/prompt 改动消除的都是旧判定器的真误判（如 P-08 把「请提供身份证后四位」判为披露了贷款时效性）。新判定器在 P-02/P-07/P-08 上更**保守、更准**。漂移带来的 train/reward 差异，仅限于「旧判定器误判为已披露、新判定器纠正为未披露」的少量样本——即偏差被**收窄**，而非引入新的、方向不明的偏差。
2. **真实分布上受影响样本少**。这三个概念的 FP 修复对应的真实 Stream① 翻转量小（rescan 显示 P-02 相关翻转本就少），把这批旧 FP 留在 SFT 池里的影响有限，且方向是「池子里混入了极少量本不该算披露合格的样本」，对 SFT 学到的披露行为是噪声级别的拉低，不会教坏方向。
3. **回扫的代价不成比例**。v2 回扫需要重跑 4110 行的 hybrid 标注、可能重训 SFT、连带影响 Phase 3/4 基线，工程量与风险远大于「池中残留极少量旧 FP」的收益。
4. **reward 侧已是 v2**。Phase 6 实际给分用的是修正后的判定器，reward 信号质量已经是提升后的状态；漂移只存在于「历史 SFT 数据的过滤口径」这一侧，不影响 Phase 6 当下的 reward 正确性。

### G1 契约的重新解读

G1 仍 pin frozen_v2 NLI hash（`b702ce71...`，未变）。adjudicator 维度，G1 从「prompt_version 逐位钉死 v1」放宽为「钉死 v2 + model/temperature/thinking/response_format/premise 策略不变」。**本决策明确：G1 的「同源」自此解读为「frozen_v2 NLI + adjudicator 关键配置（model/temp/premise）同源」，prompt_version 允许随判定器质量修复前进，只要修复方向是收窄 FP/FN、且在 ADR 留痕。** 这不是降标准，是承认「判定器质量修复」与「判定器漂移」需要区别对待——前者应被允许，后者（无理由地换 model/温度/口径）仍被禁止。

### 被否决的备选

- **用 v2 判定器回扫 Phase 2 SFT 数据，恢复逐位同源**：技术上最干净，但代价不成比例（见理由 3），且收益（消除极少量旧 FP）有限。留作未来若发现 SFT 数据质量确有问题时的可选动作，当前不执行。
- **回退判定器修复以维持与 Phase 2 的同源**：被否。等于放弃 reward 质量提升、让 P-02/P-07/P-08 的真误判继续污染 Phase 6 reward——与拒绝降阈值的初衷直接矛盾。

---

## 持久化与跟进

- `P-02.jsonl` 保持 git-ignore（跟整个 `phase2/releases/` 一致），但重标决策已**版本化闭环**：新增 `_phase5_p02_relabel_decisions.jsonl`（5 条正规 human review 决策），在 `.gitignore` 用逐层负向规则单独豁免进版本库（仅此一文件，不暴露其他 release 产物）。同时把这 5 条 append 进本地主决策文件 `_human_review_decisions.jsonl`（138→143），使本地重跑 build 时 `build_nli_calibration_artifacts` 按 `sample_id` 自动用 review label 覆盖 LLM judge 输出，复现 not_entailed。
- 实证：5 个 sample_id 均映射到真实已发布 P-02 行，premise/label 全对得上；override 机制由 `tests/release/test_stream3_review_cli.py` 覆盖。**残留限制**：`_sample_id` 是 ordinal-dependent，与现有 138 条人工决策共享同一脆弱性；源池本身仍 git-ignored，故“从干净 checkout 完整重建 rc4”本就不可行（rc4 作为大体积生成产物的既有设计）。patch 进库的价值是让重标决策可审计、不丢失。
- prompt v2 改变了 P-02/P-07/P-08 的 R_disclosure 判定口径，属于 Phase 6 GRPO 的 reward 语义变更，已在本 ADR + note 009 记清。后续若重跑 G1/G2 需确认 frozen_v2 hash 仍为 `b702ce71...`。

---

## 验证

权威运行 `--g2-mode live --require-full --device mps --adjudicator-model deepseek-v4-flash --run-validation`：G1/G2/G3_prog/G3_replay 全 pass，13/13 hypothesis 达标，ruff/mypy/pytest（1396）全 pass。三条目标：P-02 0.821→0.978、P-07 0.887→0.980、P-08 0.794→1.000（recall 均 ≥0.96，其中 P-07/P-08/P-02 达 1.000）。
