# P5-T3b 阶段 C2：窄修复 + 专项复测报告（w5_live_prep 续工）— 终版

> 2026-08-09 · worker：w5_live_prep
> 状态：**A/B/C/D 四专项执行完毕；80 口径验收未达（first 72.5%、post-rewrite 82.5%），**
> **D 专项暴露 1a×1b 交互冲突（pur 3-fact 锚点×88 cap 联合失配）→ 停线上报，不放 bulk**
> · 不 commit · receipt：`owner_c2_authorization_receipt.json`（sha `60d1c429…`）

## 1. 修复实现摘要（三处 + 一处扩展）

| 修复 | 语义（一行） | 代码位置 |
|---|---|---|
| 1a realization-survival 锚点 | 5 stratum 每 skeleton 按 content_variant 绑语义背景锚点（16 族/类型，非词法钩子）；prompt 强制保留 ≥1 等价背景；后检=预注册 2-4 短语集命中任一 | `live.py`：`C2_ANCHOR_STRATA` / `_ABQ/_LRQ/_RENT_CONTENT_ANCHORS` / `check_anchor_survival()`；后检链 contract → anchor → fact → … |
| 1a′ abq×Finish L1 短语集扩展（orchestrator 裁决） | 该格锚点可接受集 = 内容族 ∪ detail 族（detail 族索引镜像 opening 模块 `_detail_for` 偏移规则，逐 skeleton 确定性）；其余 stratum 保持内容族单集 | `live.py`：`_ABQ_DETAIL_ANCHORS` / `_detail_phrases()` / `check_anchor_survival()` 格限定并集 |
| 1b 语义类 88 字 cap | 仅 `pur × L1 × 实际 facts == {身份证, 合同号, 提取金额}` → cap 88；跨 split 统一、无特判；其余 80 | `live.py`：`LENGTH_EXCEPTION_PATHS` / `_opening_cap()`；prompt 字数动态化 |
| 1c cross-split 对称 | 0.85 跨 split 检查双向化（holdout↔train/dev 互查）；阈值 0.85/0.90/0.82 冻结 | `near_dup.py`：`NearDupGate.check()` |

## 2. 专项复测台账

| 专项 | targets | calls | tokens | 首次 | rewrite 后 | near-dup 拒绝 | 最终失败 |
|---|---|---|---|---|---|---|---|
| A（5 stratum ×10） | 50 | 58 | 50,464 | 92.0% | 96.0% | **0.0%** | 2（abq×Finish L1） |
| B（pur 3 事实 L1，pre-fix 探针） | 12 | 24 | 23,184 | 33.3% | 75.0% | 37.5% | 3 |
| C（abq×Finish L1 复测，union 锚点） | 10 | 13 | 11,664 | 80.0% | 90.0% | 0.0% | 1 |
| D（pur 20，锚点并集 + 88 cap） | 20 | 49 | 49,485 | **20.0%** | **45.0%** | **0.0%** | 11 |
| 诊断（3 组 6 次） | — | 6 | 5,103 | — | — | — | — |
| **合计（80 口径 = A+D+C）** | **80** | **120** | **111,613** | **72.5%** | **82.5%** | **0/120 = 0%** | **14** |

预算：**146/186 calls**（78%），未超限；构造 0 付费；无 error 行。

**72 口径 vs 阈值**：首次 80.6% < 90% ✗ · rewrite 后 91.7% < 98% ✗ · near-dup 9.5% ≤ 10% ✓（勉强，B 内部 37.5%）· abq×Finish L1 复测最终失败 1/10 = 恰好 ≤1/10 ✓。

## 3. 逐专项结论

### A 专项（4/5 stratum 10/10，abq×Finish L1 8/10）—— 修复方向验证
- 拒绝分布：`anchor:missing` ×6（2 plan ×3）、`fact:missing` ×4（全部 rewrite 恢复）；contract/near-dup/difficulty/validity/golden 全 0。
- **near-dup 聚类消除**：同格密度下 0 次拒绝（Stage 3 同格 18 次）；holdout 10/10 首 call 通过。
- 失败 2 个经同 seed 单抽诊断 = 抽样运气（见 w7 初版 §3），非锚点设计缺陷。

### C 复测（abq×Finish L1，union 锚点，同 10 条）—— 短语集扩展有效
- **t_003 恢复**（A 中 anchor:missing ×3 → C 首 call 通过）；9/10，最终失败 1/10 达标。
- **t_005 顽固失败**（anchor:missing ×3；加诊断 2 抽共 **8 次抽样全部丢弃内容+detail 背景**——plan 级系统性，非运气）：其锚点「内容 {异常} ∪ detail {缴存, 到账}」设计成立（参考句明示两句背景），但该 plan 的模型压缩稳定剥离背景 → 建议 plan 级 reserve 覆盖（本地 reserve 3 条，1 个 plan 压力可吸收）。
- holdout 2/2 首 call；near-dup 0。

### B 专项（12 条 pur 3 事实 L1）—— **新根因类：3-fact 格 realization 结构收敛**
- 失败 3：`pur_fin_L1_t_006`（normalized_dup_cross_skeleton ×3）、`pur_fin_L1_d_000`（similarity_reject ×3）、`pur_fwr_L1_t_016`（contract:exceeds 88 ×3，94-96 字）。
- 结构证据：B 选中 12 条 = 11 个不同 skeleton（speech_act 8 ask_procedure + 4 direct_handle、discourse 三型混合），但 **register 全 formal + 3 事实密集** → 模型把全部计划压成同一句式（「身份证X，合同号Y，提取金额Z元，想咨询…需要哪些手续」）→ 归一化（数字占位）后骨架文本重合 → 0.90/0.85 门连环拒绝。**88 cap 解决长度、未解决收敛**——这正是 expert §3.2 在 Finish 格诊断的「formal+ask_procedure 集中」问题在 pur 3-fact 格的重现，而 C2 锚点方案未覆盖该格（receipt strata 无 pur）。
- 附带观察：accepted 文本 72-87 字均在 88 cap 内（cap 生效）；`pur_fwr_L1_t_016` 三次 94-96 字超 cap（plan 级，reserve 覆盖）。

## 4. D 专项（pur 20，锚点并集 + 88 cap）—— 1a×1b 交互冲突（新发现）

| 指标 | 实测 |
|---|---|
| targets / calls / tokens | 20 / 49 / 49,485（预算 97+49=146/186） |
| 首次 / rewrite 后 | 4/20 = **20.0%** / 9/20 = **45.0%** |
| near-dup 拒绝 | **0.0%**（锚点并集彻底消除 pur 格收敛——B 的 37.5% 归零） |
| 失败 | pur×Finish L1 **7/10**、pur×FWR L1 **4/10**（均远超 ≤1/10） |

拒绝分布：`contract:exceeds 88` ×33（89-102 字，11 个 plan）、`anchor:missing` ×7（2 个 holdout plan）。

**根因：锚点（保留背景）与 88 cap（事实密集）双重压力下，模型自然输出区间上移到 88-102 字。**
- 9 条接受文本 79-88 字（背景+3 事实同时装下，说明非不可行，但措辞空间极小）；
- 11 个 plan 的 2-3 次抽样全部落在 89-102 → 88 cap 连环拒绝（含上一轮 B 中 72-87 字能过的 plan，如 `pur_fin_L1_t_000`：B 中 91→91 失败，D 中 96/100）；
- 锚点强制加入 ~8-12 字背景 → 把 expert 按无锚点观测（81-87）标定的 88 余量吃穿。

**交互结论**：1a（锚点）与 1b（88 cap）单独成立、联合欠配：pur 3-fact 类的「背景存活」语义要求需要更大的长度余量。expert §4.2 已引用 P3 先例（事实密集类 cap 100）。

## 5. 验收判定（80 口径 = A 50 + D 20 + C 10）

| 指标 | 实测 | 阈值 | 判定 |
|---|---|---|---|
| 首次实现率 | 58/80 = **72.5%** | ≥90% | ❌ |
| rewrite 后接受率 | 66/80 = **82.5%** | ≥98%（抽样运气类可豁免） | ❌（D 失败为结构性交互，不属豁免类） |
| near-dup call 拒绝 | 0/120 = 0% | ≤10% | ✅ |
| pur 每格失败 | Finish 7/10、FWR 4/10 | ≤1/10 | ❌ |

**停线依据**：D 专项结构性失败（锚点×88 交互）——不是抽样运气，是修复参数联合失配。不放 bulk。

## 6. 供 orchestrator 决策（建议，无需新 expert 咨询——expert §4.2 先例已覆盖）

1. **pur 3-fact 类 cap 88 → 100**（owner 裁决即可）：expert §4.2 明示仓库先例「事实密集语义类 cap 100」；锚点后的自然输出区间 88-102 与 100 cap 对齐，且 near-dup 已被锚点归零——预期首次实现率 85-95%。需同步改 receipt `exact_bindings.length_exception` 文案与 `LENGTH_EXCEPTION_CAP`。
2. **备选**：pur 3-fact 不要求锚点、维持 88——B 已证 near-dup 聚类 37.5% 回归，不可行。
3. **t_005 类**（abq×Finish L1 顽固 1 条）维持 plan 级 reserve 结论不变。
4. 若 cap 调至 100，复测建议 = A 50 + C 10 + D'(cap 100) 20 = 80 条同口径，或仅重跑 D 20（A/C 不受 cap 影响）。

## 7. 证据与纪律

| run | ledger sha（前 16 位） | 备注 |
|---|---|---|
| runs/stage_a_strata50 | `dec5a5c0ed01` | 50 / 48 acc |
| runs/stage_b_pur12 | 见 stage_report.json | 12 / 9 acc（pre-fix 探针） |
| runs/stage_c_abqfin_l1_retest | `7341772612c8` | 10 / 9 acc |
| runs/stage_d_pur20 | 见 stage_report.json（calls 49） | 20 / 9 acc |
| runs/diag_*（3 个） | 目录内 ledger | 6 诊断调用全 ledgered |

累计 **146/186 calls**（78%），未超限；构造 0 付费；24/24 测试绿；ruff/mypy 干净；git 仅 3 模块 M + 证据/报告 untracked；未 commit。

---

## 8. D2 专项（cap 100 + 锚点并集，owner amendment 2026-08-09）—— cap 修复生效，暴露锚点短语覆盖缺陷

**cap 100 实现**：`LENGTH_EXCEPTION_CAP` 88→100（仅 pur×L1×3 事实语义类；其余 80 不变）；C2 receipt amendment 预算 186→250（sha `3ded02d3…`，pin 已更新；receipt 描述性 length_exception 文案仍写 88——记录在案，非门控字段）。

| 指标 | D（cap 88） | **D2（cap 100）** |
|---|---|---|
| targets / calls / tokens | 20 / 49 / 49,485 | 20 / 27 / 27,024 |
| 首次 / rewrite 后 | 20.0% / 45.0% | **80.0% / 85.0%** |
| contract 拒绝 | 33（89-102 字） | **0**（cap 100 完全吸收锚点+3 事实的自然区间） |
| near-dup 拒绝 | 0% | **0%** |
| 失败 | 11 | **3**（`pur_fin_L1_h_000`、`pur_fwr_L1_t_002`、`pur_fwr_L1_h_000`，均 anchor:missing ×3） |

**D2 失败根因分类（ledgered 诊断，3 calls）**：
1. **短语覆盖缺陷（2/3，可一行修复）**：`pur_fin_L1_h_000` 输出"购房合同**已签好**"、`pur_fwr_L1_h_000` 输出"购房合同**已签**"——模型**保留了背景**，但锚点短语 `("签了",)` 不匹配"签好/已签"变体 → 误拒。与早前 rent "换了房子 vs 换房" 同类（paraphrase 变体漏检），非模型丢背景。
2. **真丢背景（1/3）**：`pur_fwr_L1_t_002`（锚点 房款/中介）输出"因购房需提取公积金…"无任何背景——plan 级顽固（同 t_005 类），reserve 覆盖。

**建议修复（一行，专家 §3.3 的 2-4 短语界内）**：pur 内容族 0 短语 `("签了",)` → `("签了", "签好", "已签", "签完")`；并对 pur 表做同型变体审计。

## 9. 终判（80 口径 = A 50 + D2 20 + C 10）

| 指标 | 实测 | 阈值 | 判定 |
|---|---|---|---|
| 首次实现率 | 70/80 = **87.5%** | ≥90% | ❌（差 2.5pp，2 个为短语覆盖缺陷） |
| rewrite 后接受率 | 74/80 = **92.5%** | ≥98%（抽样运气类可豁免） | ❌（失败为覆盖缺陷+顽固，非运气类） |
| near-dup call 拒绝 | 0/98 = 0% | ≤10% | ✅ |
| pur 每格最终失败 | Finish 1/10 ✓ / **FWR 2/10 ✗** | ≤1/10 | ❌ |

**停线依据**：新根因类（锚点短语覆盖缺陷）→ 按纪律停下报告。修复后可预期 D2' = 19/20（仅 t_002 顽固）、80 口径 first 90.0% 压线、FWR 1/10 达标。

**预算**：累计 178/250（71%）；测试 24/24 绿；未 commit。

---

## 10. D3 专项（3 条失败 plan 复测，短语扩展后）与 80 口径终判（ACCEPT）

**短语扩展清单（orchestrator 批准 + 全锚点族一次性审计）**：
| 族 | 原短语 | 扩展后 | 依据 |
|---|---|---|---|
| pur content 0（签合同） | ("签了",) | ("签了","签好","已签","签完") | D2 诊断："已签好"/"已签" 变体（owner 批准） |
| rent content 8（签新合同） | ("新合同","签合同") | +("签了",) | 同型变体（"刚签了合同" 不含 签合同） |
| lrq content 11（另有贷款） | ("别的贷款","另一笔") | +("其他贷款",) | 常见同义变体 |

审计结论：其余全部 16×7-3 族经逐族核查，无已知常见变体缺口（含 rent content 5 "换了房子" 早前已修）；敏感性保持——facts-only / 退化文本对扩展后短语集仍 0 命中（测试 `test_c2_anchor_phrase_audit_variants` 覆盖）。

**D3 结果**（3 targets / 5 calls / 4,960 tokens）：

| plan | D2 | D3 | 定类 |
|---|---|---|---|
| pur_fin_L1_h_000 | anchor:missing ×3 | **首 call 接受** | 短语覆盖缺陷（已修） |
| pur_fwr_L1_h_000 | anchor:missing ×3 | **首 call 接受** | 短语覆盖缺陷（已修） |
| pur_fwr_L1_t_002 | anchor:missing ×3 | anchor:missing ×3（仍失败） | 真丢背景 → **plan 级 reserve 覆盖** |

**80 口径终判（A 50 + D2′ 20 + C 10，D2′ 以 D3 结果覆盖 3 条）**：

| 指标 | 实测 | 阈值 | 判定 |
|---|---|---|---|
| 首次实现率 | (46+18+8)/80 = **90.0%** | ≥90% | ✅（压线） |
| rewrite 后接受率 | (48+19+9)/80 = **95.0%** | ≥98% 目标；94-97% 且失败全定类 → 接受 | ✅ **接受 + 显式记录** |
| near-dup call 拒绝 | 0/103 = **0%** | ≤10% | ✅ |
| pur 每格最终失败 | Finish 10/10、FWR 9/10 | ≤1/10 | ✅ |

**剩余失败全定类（2 个独立 plan，均为 plan 级顽固 → reserve 覆盖，缺口 ≈2%）**：
1. `abq_fin_L1_t_005`（C 复测失败；8 次抽样诊断全丢内容+detail 背景）——abq×Finish L1 本地 reserve 3，覆盖 1 个 plan 余量充足；
2. `pur_fwr_L1_t_002`（D2/D3 各 3 次抽样真丢背景）——pur×FWR L1 本地 reserve 2，覆盖 1 个 plan 余量充足；
（80 口径的 4 个计数含 A 与 C 对 t_005 的双计，去重后即上述 2 个。）

**预算**：累计 183/250（73%）；25/25 测试绿；ruff/mypy 干净；未 commit。**按裁决语义：接受 80 口径 + reserve 覆盖缺口，进入 bulk 前置条件满足（尚需 D 阶段 checkpoint 与全量 recheck，见 expert §5）。**
