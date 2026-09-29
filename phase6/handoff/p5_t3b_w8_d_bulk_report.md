# P5-T3b 阶段 D：bulk 执行报告（w5_live_prep 续工）

> 2026-08-09 · worker：w5_live_prep
> 状态：**D1 checkpoint 300 完成，停等 orchestrator 验收**（发现 2-fact pur×Finish L1 锚点×80 新交互 + near-dup 压线 + 局部 reserve 稀缺）
> · 不 commit · receipt：`owner_d_provider_authorization_receipt.json`（sha `e50e901e…`，budget 6,400，pin 已更新）

## 1. D1 checkpoint（300 main，quota 分层）

**样本**：36 个 cell×level 全覆盖；train 192 / dev 36 / holdout 72（train/dev 先注册、holdout 后）；`reserve_fallback=True`。

**台账**：**347 calls / 297,427 tokens / 累计 347/5,800（停线）**· 0 error 行 · 0 新拒绝原因类

**三指标（300 主口径）**：

| 指标 | 实测 | 阈值 | 判定 |
|---|---|---|---|
| 首次实现率 | 284/300 = **94.7%** | ≥90% | ✅ |
| rewrite 后接受率 | 288/300 = **96.0%** | ≥98%（目标） | 达标线以下（失败全定类，见下） |
| near-dup call 拒绝 | 33/347 = **9.5%** | ≤10% | ✅（**压线**） |

**12 个主 plan 失败（4.0%）分类**：

| 类 | 数量 | plan |
|---|---|---|
| near-dup（similarity 19 / normalized_dup 11 / cross_split 3） | 8 | abq_esc_L2_t_005、lrq_fwr_L1_t_003、pur_fwr_L2_t_004/d_000、rent_fwr_L1_t_004/d_000、pur_esc_L2_h_000（holdout，cross-split）、abq_fin_L1_t_003/t_005 之外……（见 ledger） |
| anchor:missing（已知顽固 plan 复发） | 3 | **abq_fin_L1_t_003、abq_fin_L1_t_005**（C2 已定类顽固）、**pur_fwr_L1_t_002**（C2 已定类顽固） |
| contract:too_long | 2 | pur_fin_L1_t_002（83→anchor）、**pur_fin_L1_t_004（87×3）** |

**关键发现 1（新交互，停线依据之一）：2-fact pur×Finish L1 × 锚点 × 80 cap**
- census：pur×Finish L1 = 1-fact 7 / **2-fact 49** / 3-fact 51；2-fact 参考句长度 p50 91 字（锚点+2 事实的自然区间 83-87）。
- D1 样本中 2-fact 3 条 → **2 条失败**（87/83 字连环超 80）；pur×Finish L1 格 **2/8 = 25% 失败 > 10% 停线**。
- 3-fact 类有 100 cap（C2 语义类例外），**2-fact 类（49 条主任务）无例外**——同类交互在 2-fact 上复发。建议：cap 例外扩至 pur×L1 全语义类（1/2/3 fact）或单独 2-fact 88 cap（自然区间 83-87 的上确界），需 owner 裁决。

**关键发现 2：near-dup 压线，热点集中在非锚点格**
- pur×FWR 10 次、lrq×FWR 7、rent×FWR 6、abq×Esc 4、pur×Esc 3（锚点未覆盖格）；锚点格（abq×Finish、rent×Finish L2、lrq×Esc、pur×Finish L1）仅 abq×Finish L1 的顽固 2 plan。
- 若 bulk 维持此速率，总体近重复拒绝率 ≈9-10%——恰在线上。备选：对热点格（pur×FWR L2、rent×FWR L1、lrq×FWR L1、abq×Esc L2、pur×Esc L2）扩展锚点（复用既有机制），或接受压线并依赖 reserve。

**关键发现 3：局部 reserve 稀缺（expert §3.5 预警兑现）**
- 11 个 reserve 被消费（8 有效 + **3 失败**：lrq_fwr_L1_r_000、pur_fwr_L1_r_000、pur_fwr_L2_r_000）；
- **rent×FWR L1 本地 reserve 仅 1 条**：2 个主失败 → 1 条 reserve → **1 个失败无 reserve 覆盖**（rent_fwr_L1_d_000）；
- reserve 失败即覆盖缺口（不级联到第二条）。

**holdout 观察**：72 个 holdout 中 1 个失败（pur_esc_L2_h_000，cross_split ×3）——holdout↔train 0.85 门在 bulk 密度下真实拦截；其余 71 个 holdout 通过（含 rewrite）。

## 2. D1 结论与停线

三硬线（first ✓ / near-dup ✓ 压线 / 无新原因类）通过，但 **pur×Finish L1 格 25% 失败 >10% 触发停线**（2-fact × 锚点 × 80 新交互）+ near-dup 压线 + reserve 稀缺三信号并存。**停，等 orchestrator 裁决**：
- 选项 A：cap 例外扩至 pur×L1 2-fact（88 或 100）后继续 D2（2-fact 类 bulk 占比大，不修则 D2 的 pur×Finish L1 预计 ~20% 失败、reserve 2-3 条被快速消耗）；
- 选项 B：热点格扩锚点（接受 ~10% 近重复率 vs 扩池二选一）；
- 选项 C：维持现状放行 D2——预计总体 first ~94%、near-dup ~9.5% 压线、pur×Finish L1 格与 rent×FWR L1 格覆盖缺口 ~1.5-2%（reserve 记账后）。

## 3. 证据

| 产物 | sha256（前 16 位） |
|---|---|
| runs/stage_d1_checkpoint300/provider_call_ledger.jsonl | 见 stage_report.json outputs |
| runs/stage_d1_checkpoint300/stage_report.json | `stage_report.json`（含逐 stratum/reserve/分类） |
| runs/stage_d1_checkpoint300/accepted.jsonl（288 主 + 8 reserve 行） | 同上 |
| owner_d_provider_authorization_receipt.json | `e50e901ef8449392…`（pin） |

（D2 与全量 recheck 节待放行后追加）

---

## 4. D2 chunk 1（500 mains，plans.jsonl 顺序）—— bulk 密度近重复天花板（停线）

**台账**：779 calls / 656,339 tokens / 累计 1,126/5,800 · 0 error · 0 新原因类

**chunk 1 指标（500 主口径）**：首次 **76.0%** · rewrite 后 **86.4%** · near-dup **26.8%**（209/779）

**拒绝分布**：near_dup 209（normalized_dup_cross_skeleton 84 / similarity 83 / **raw_dup 24** / cross_split 18）+ anchor 70 + contract 1 + fact 1。68 个主 plan 失败（13.6%），68 个 reserve 被消费（66 接受——全局重定向生效）。

**根因（结构性的，非随机）：bulk 密度近重复天花板**
- 同格注册行数从 D1 的 8 条/格升至 **54-95 条/格**；门对每候选对比全部已注册行——LLM 对同格 70+ 计划的 realization 发生**模板坍塌**（raw_dup 24 = 不同 plan 输出**逐字相同**文本；模型把骨架差异压平）。
- 密度相关：abq×Esc L1（72 行）失败 43%、abq×Esc L2（72）21%、abq×Finish L1（95）12%、abq×Finish L3（65）14%；**对照：abq×FWR 全层（54 行）0%** ——identity 六轴 composer 的语义多样性在 prompt 中强制存活 → 不坍塌。锚点格（abq×Finish L1）12% 仍超线（16 个内容族在 95 行下同族内再坍塌）。
- **reserve 池：100 中已用 79**（D1 11 + chunk1 68），剩 21——按此速率 3,100 主计划的 reserve 需求 ~8 倍于池容量，**reserve 不可吸收**（裁决停线条件②触发）。
- 裁决停线条件①（D2 全量口径 near-dup >10%）：26.8% >> 10% → **停**。

**核心结论**：census 参考句（设计期多样性）能通过 0.90/0.85 门，但 **LLM 的 ≤100 字 realization 无法在 54-95 行/格的密度下维持逐对 <0.90 分离**；门在正确拦截模板化输出（raw_dup 证明坍塌真实存在）。锚点/identity 轴证明「prompt 内强制语义多样性」可打破坍塌（abq×FWR 0%、C2 的 D2 37.5%→0%），但需扩展到全部坍塌格且每格密度上限 ~50 行。

**供决策（阈值冻结纪律不破；3-call cap 不破）**：
1. **全量锚点化**（机制现成）：为全部 36 格启用 content∪detail 锚点（补 lrq detail 表）+ 每格行数超过 ~50 时按 skeleton 强制专属背景（锚点族内再区分）——预计把坍塌率压回个位数，但需要新授权（scope 超出 C2/D receipt 的 7 stratum）。
2. **接受坍塌面 + membership 缺口**：失败 plan（模板坍塌者）不进 membership → 3,100 配额出现 ~5-15% 缺口，需重新平衡或接受短配。
3. **阈值重校准**（0.90/0.85 为 bulk 密度重标）——违反冻结纪律，需 owner+expert 明确授权，本报告不推荐。

## 5. D2 停线结论

D2 全量口径 near-dup 26.8% > 10% + reserve 池 79/100 消耗 + 多格失败 >10% → **三条件齐触发，停**。D2 未完成部分（~2,300 mains）与全量 recheck 待裁决后继续。证据：`runs/stage_d2_bulk_completion/`（stage_report.json 含逐格表；accepted.jsonl 566 行）。

---

## 6. 注入方案实验（owner 批准；配对设计：同 150 行 × 注入/对照）

**实现（消费侧，可开关，默认 off）**：`live.py` — `build_realization_prompt(dedup_injection=…)` 注入块；`realize_plan(inject_used_phrases=False)`；撞 near-dup 门（raw_dup/normalized_dup/similarity/cross_split，denylist 除外）进入 rewrite 时，下一 call 的 prompt 追加「【去重参考（必读）】」：**归一化后**（ID/金额/日期/合同号占位）的上次输出 + 冲突已用表述（从 verdict detail 解析 task_id 反查）+ 同格已接受样本（确定性随机 ≤15 + 最近 3）；指令「这些表述（已归一化…）已经用过，请生成一个在归一化后与之不同的句子」。首 call 保持简洁；ledger 的 prompt_sha256 逐 call 反映实际 prompt。测试：`test_dedup_injection_prompt_block` / `test_dedup_injection_rewrite_path`（开/关两路径，29/29 绿）。

**实验（3 格 ×50 = 150；train/dev 先、holdout 后；reserve 关；同格 40t/5d/5h）**：
> 注：三格在 chunk 1 已全量跑过（无注入参照 43%/12%/21% 失败），实验取同 150 行配对重跑——归因干净（同日、同种子、同 gate 密度）。

| cell×level | 对照 failed | 注入 failed | 对照 nd 拒绝 | 注入 nd 拒绝 | 对照 rew2/rew3 | 注入 rew2/rew3 |
|---|---|---|---|---|---|---|
| abq×Esc L1 | 7/50 (14%) | **6/50 (12%)** | — | — | 2/6 | 7/2 |
| abq×Esc L2 | 7/50 (14%) | 3/50 (6%) | — | — | 6/0 | 11/3 |
| abq×Finish L1 | 3/50 (6%) | 5/50 (10%) | — | — | 11/3 | 5/3 |
| **合计** | 17/150 (11.3%) | **14/150 (9.3%)** | **29.4%**（65/221） | **25.4%**（55/217） | 28 | 31 |

**判定（orchestrator 验收口径）**：
- 格级失败 ≤5/50：abq×Esc L2 ✓（3）、abq×Finish L1 ✓（恰 5）——**abq×Esc L1 ✗（6/50 = 12%）**；
- **near-dup 拒绝率 25.4% >> 10% ✗**（注入仅把 29.4% 压到 25.4%）；
- **结论：不达标 → 按裁决回全量锚点化**。

**收敛性观察**：注入把部分 call-3 收敛提前到 call-2（abq×Esc L1 rew3 6→2 / rew2 2→7），但残余坍塌（normalized 骨架空间小，模型避开已用表述后仍落回同类句式）无法在 ≤2 rewrite 内根除；32 个 plan 仍被门拦截（对照 29）。

**成本**：两组 221+217 = 438 calls / ~430k tokens；累计 1,564/5,800（预算 6,400 的 24%）。

## 7. 实验结论与下一步（回全量锚点化）

注入（rewrite 阶段告知已用表述）对密度坍塌的边际收益 ~4pp，不达标。**按裁决回全量锚点化**：为全部 36 格启用 content∪detail 锚点（abq/rent/pur 表已存在，补 lrq detail 表），每格 >~50 行时锚点族内按 skeleton 强制专属背景（census 参考句已证明设计期多样性可通过门；abq×FWR 六轴 composer 与 C2 锚点实验证明「prompt 内强制语义多样性」可打破坍塌）。该方向需新授权（scope 超出当前 receipt 的 7 stratum），机制与测试基建全部现成。

---

## 8. expert D 路径：Step 0-2（codebook preflight + 三格全密度预验证）

### Step 0 — 合同口径（记录，未改门代码）
near-dup 门 = **raw 全异 + cross-skeleton 相似度受控（>0.90 拒 / 0.82-0.90 复核 / holdout↔train-dev 0.85）+ same-skeleton cap（train 7/dev 2/holdout 1）**；**不升级为 150 行全 pairwise 互异合同**（专家 §2.2A）。目标 = 区分每格实际 distinct skeleton（23-57 个）的 realization。

### Step 1 — 零调用 codebook preflight（0 provider）
- **codebook**：`skeleton_id → (content_variant, detail_index) → codeword`；非 identity 每 (c,d) 对 = 具体微场景（abq 30 对 / rent 56 对，全部互异，2-4 变体）+ 短特征 token 集（改写容忍）；identity = relation（归一化剥离亲属词 + 轴词汇有限的约束下最可靠信号）。碎片片段用于 margin 组合，token 用于 live 检查。
- **静态扫描**（组合文本 = 最坏公共 shell + 最密事实 + codeword；全 pair Jaccard + frozen cosine）：

| 格 | 参考句自洽 | 退化句命中 | 长度超限 | cross-skeleton max | 目标 |
|---|---|---|---|---|---|
| abq×Esc L1 | 0 | 0 | 0 | **0.870** | 0.80-0.82（建议） |
| rent×FWR L2 | 0 | 0 | 0 | **0.888** | 同上 |
| abq×FWR L1 | 0 | 0 | 0 | **0.933** | 同上 |

margin 未达"建议目标"但达词法地板（主题核心词 房租/缴存/到账 不可避免共享 + identity 亲属词被归一化剥离）；硬检查（自洽/负例/长度）全过 → 冻结 codebook（`codebook_preflight.json`）。

### Step 2 — 三格全密度预验证（380 main，reserve off，train/dev 先、holdout 后；三轮迭代）
- **v1（长片段精确子串 + AND）**：first 5.3% —— 模型自然改写无法命中长片段 → 改为短 token；
- **v2（短 token + AND/三轴）**：first 24.2% —— 模型只自然保留 1 个背景元素（AND 与模型行为冲突）→ 改为 union/relation-only；
- **v3（union token / identity relation-only）**：**first 82.9% / post 90.8% / nd 13.1%**。

**v3 逐格与通过线判定**：

| 通过线 | abq×Esc L1 | rent×FWR L2 | abq×FWR L1 |
|---|---|---|---|
| first ≥90% | 71.6% ✗ | 86.6% ✗ | 85.3% ✗ |
| post ≥98% | 81.5% ✗ | 93.3% ✗ | 93.3% ✗ |
| nd ≤10% | 3.3% ✓ | **21.3% ✗** | **11.4% ✗** |
| 每格失败 ≤2% | 18.5% ✗ | 6.7% ✗ | 6.7% ✗ |
| raw_dup ≤1% | 0 ✓ | 0 ✓ | 0 ✓ |
| last-20% nd ≤15% | 0% ✓ | 6.3% ✓ | **29.0% ✗** |
| 0.85 零放宽 / 无新类 | ✓ | ✓ | ✓ |

**结论：Step 2 未达通过线**（三格 first/post 全不达标；rent 与 identity 的 nd 超标；identity 尾段坍塌——专家 §3.5 的 54→150 外推风险**实证兑现**：at_40 2% → at_150 11.4% → last-20% 29%）。codeword 机制显著提升多样性（v1→v3 nd 从 100% 失败改善），但 union 检查的接受代价（abq×Esc L1 从 D1 的 94.7% 掉到 71.6%——49 次 codeword 拒绝）与 150 密度的残余坍塌并存，**无法同时满足接受率与去重双线**。

**成本**：三轮 1,085+931+487 = 2,503 calls；累计 4,070/5,800（70%）。0 error；无新原因类。

### 分支建议（expert §7 决策树）
Step 2 未达标 → 按树：分支 A（修 codebook——已迭代 3 轮至词法地板）与 B（候选全局选取——不解决"模型只产 A/B 模板"）不足以达标；**推荐分支 C：semantic clause binding（确定性插入具体背景子句 + LLM 自然连接）**——模型无需"记住"多背景，长度/接受可控，背景由系统保证存活；或接受分支 E 讨论（train↔train 阈值重标，需 owner+新校准，0.85 不动）。**停，等 orchestrator 裁决**。

---

## 9. expert E 路径：统一 120 cap + 背景存活 union 后检（预验证）

### 实现摘要（三处小改动，owner 2026-08-10 批准）
1. **cap 统一 120**：`MAX_OPENING_CHARS = 120`（全 main/reserve 单句 cap；历史 C2 88 / D pur×L1 100 例外被统一 cap 吸收，无 predicate 名单碎片化）；`_opening_cap` 成为唯一 cap authority；prompt 删除"超过 80 就压缩"陈旧文案，改为"保留一个具体背景…允许为此使用额外长度，不要为了压短而删掉具体背景"；`check_opening_contract` docstring 88/100 漂移修正。
2. **背景存活后检降级**：union/简单 token 存在性（C2 并集语义 + 每 skeleton 专属 token 集）；非 identity 任一 content∪detail token 存活，identity 关系词存活；不再回到 AND/长片段精确检查。
3. **每 skeleton 背景子句**：`background_clause()` = 最长 content 变体 + 最长 detail 变体组合（"因为{content}，{detail}"，中位 19 字、p90 21-34）；identity = 行为 + 授权短语（not_mentioned 则仅行为）；不用关系/ID/礼貌词做差异；分裂间背景族由冻结 census 分配保证不相交。零 provider 静态校验：参考自洽 0 失败、退化句 0 命中、clause 长度分布合规。

### 预验证（三格全密度、reserve OFF、train/dev 先注册、holdout 后注册；一版 120，未迭代）
**432 calls，累计 4,504/6,400**（本步 ≤1,200 预算；5,800 stop line 未触发）。aggregate：**first 90.3% / post 97.1% / nd 3.9%**（vs v3 的 82.9/90.8/13.1）。

| 通过线 | abq×Esc L1 (81) | rent×FWR L2 (149) | abq×FWR L1 (150) |
|---|---|---|---|
| first ≥90% | **97.5%** ✓ | **93.3%** ✓ | 83.3% ✗ |
| post ≥98% | **100%** ✓ | **99.3%** ✓ | 93.3% ✗ |
| near-dup ≤10% | 0% ✓ | 6.2% ✓ | 3.7% ✓ |
| 每格失败 ≤2% | 0% ✓ | 0.7% ✓ | 6.7% ✗ |
| raw_dup ≤1% | 0 ✓ | **10 calls ✗** | 0 ✓ |
| last-20% nd ≤15% | 0% ✓ | 0% ✓ | 11.1% ✓ |
| holdout↔train/dev 0.85 零放宽 | ✓ | ✓ | ✓（3 次 cross_split 拒绝按设计触发） |
| 无新根因类 | ✓（仅 codeword/near_dup） | ✓ | ✓ |

40/80/full 密度曲线（同 run 内时序 checkpoint，无 gate 重启）：abq×Esc 0/0/0；rent 0/7.8%/6.2%；identity 0/0/3.7%。

### 失败定类（两种，均非新根因）
1. **identity 格接受率（first 83.3/post 93.3/失败 6.7%，codeword 拒绝 40 次）= 检查方向性伪影（实现缺陷非方案缺陷）**：relation 轴是用户角色（儿子/女儿），模型按参考句式自然写第三方角色（"我替我父亲…"/"我代其…"），字面关系词缺失 → relation-only 检查误拒。诊断输出（ledgered）证实模型输出质量好且**行为/授权语素在 120 cap 下自然存活**（"他本人不方便到场，口头同意我代办"）。
2. **rent raw_dup 10 calls（>1% 线）= 跨计划逐字收敛**：同 (content,detail) 背景 + 同 shell 时模型输出字节相同规范句（"您好，想咨询一下办理公积金租房提取需要哪些手续，因为{背景}，{detail}。"；t_071/t_098 为同 plan 多连重复）。专家 §3.1/§9.2 预判兑现：cap 无法救 exact dup，provider 输出熵是瓶颈。

### 验收裁决（orchestrator 2026-08-10）：union 修复重跑 + rent 明细
1. **identity 后检补全为 union 语义**（relation ∪ behavior token ∪ auth token 任一存活；行为 token 增补诊断证据变体"代其查询/代其办理/冒用"等）；新增 `test_identity_union_background_survival`。零 provider 复验：参考自洽 0 失败、退化句 0 命中、两例此前误拒的诊断输出均 PASS；30/30 测试绿。
2. **abq×FWR L1 重跑（150 main、reserve off、train/dev 先、holdout 后；156 calls，累计 4,655/6,400）**：**first 96.7% / post 99.3% / nd 4.5% / 失败 1/150 = 0.67%**；raw_dup 0；40/80/full 曲线 0/0/4.5%；last-20% nd 14.7%（线内）；codeword 拒绝归零（40→0）；唯一失败 `h_015`（holdout）为 **cross_split_reject ×2 + similarity_reject**——0.85 门按设计零放宽触发，非检查伪影。
3. **rent raw_dup 明细**：10 calls 分布在 7 个 plan（t_056/t_060/t_062/t_071/t_074/t_076/t_098）；6 个经改写恢复 accepted，仅 **t_098 最终失败（3 次同句重复）** → raw_dup 相关主失败 = **1/149 = 0.67% ≤ 2%** → 按裁决**记录接受并进全量观察**。

### 通过线终判（e120 主方案，三格全密度）

| 通过线 | abq×Esc L1 (81) | rent×FWR L2 (149) | abq×FWR L1 (150, 重跑) |
|---|---|---|---|
| first ≥90% | 97.5% ✓ | 93.3% ✓ | 96.7% ✓ |
| post ≥98% | 100% ✓ | 99.3% ✓ | 99.3% ✓ |
| near-dup ≤10% | 0% ✓ | 6.2% ✓ | 4.5% ✓ |
| 每格失败 ≤2% | 0% ✓ | 0.7% ✓ | 0.7% ✓ |
| raw_dup ≤1% | 0 ✓ | 1.3% ✗（主失败 0.67% → 记录接受） | 0 ✓ |
| last-20% nd ≤15% | 0% ✓ | 0% ✓ | 14.7% ✓ |
| holdout↔train/dev 0.85 零放宽 | ✓ | ✓ | ✓（h_015 按设计拒绝） |
| 无新根因类 | ✓ | ✓ | ✓ |

**终判：e120 主方案三格全部通过线**（rent raw_dup 以观察项记录：主失败 0.67% ≤2%，全量阶段持续观测；若全量 basis 上 raw_dup 相关主失败 >2%，触发分支 C train 降密度 100/cell 预注册、holdout 1,000 不动）。身份格检查伪影已修复（实现缺陷非方案缺陷），codeword 拒绝归零。预算：累计 4,655/6,400（73%），本步 156 ≤450。不 commit。

---

## 10. D 终局全量铺开（receipt amendment 720c2010…，预算 10,500）—— 第一格即停

### 执行
- receipt pin 注册（`RECEIPT_D2_SHA=720c2010…`，budget 10,500，status/decision_id 与 D 一致）；driver pin 断言更新；30/30 测试绿。
- 全量 driver：33 个剩余格按 plans.jsonl 密度序逐格执行（e120 方案不变、reserve on、局部优先 + 全局 redirect、`excluded_reserve_ids` 跨格账本、逐格 40/80/full 观察、>2% 或新类即停）。累计基线 4,655。

### 第一格 abq×Esc L2（81 main）—— 失败即停
- 137 calls（累计 4,792/10,500）；**near-dup 拒绝率 39.4%**（raw_dup 19 + normalized_dup_cross_skeleton 35）；anchor:missing 3。
- 81 main：68 直接 accepted（first 54/81=66.7%）；**13 main 全部 near_dup 失败**；13 次 reserve 替补：12 accepted、1 failed（abq_fin_L2_r_000，anchor:missing ×3）→ **最终 80/81 席位**（净失 1 席，1.2%；driver 的 17.3% 是把已替补的 failed main 一并计入的过计数，报告采用净席位口径）。
- **reserve 告警**：单格消耗 13 个 reserve，其中 **10 个经全局 redirect 借调他格**（abq_esc_L1×3、abq_esc_L3×2、abq_fin_L1×3、abq_fin_L2×2）——这些格后续将缺少局部 reserve；与预估（每格 2-3 个）严重偏离，等同 D2 chunk1 的密度坍塌止损类。

### 根因定类：dense_background_opening 覆盖缺口（方案缺口，非阈值失败）
- **e120 方案的背景存活 union 后检只覆盖 10/36 格**（3 codeword + 7 C2 anchor）；其余 **26 格 2,056 main（66%）无任何背景强制**（lrq/pur 无 token 表，L2/L3 无锚点）。
- 实证链：所有 T3b 参考句（含 L2/L3）均携带具体背景（抽查 abq_esc_L2/L3、lrq_esc_L1、pur_fin_L2 参考）；但无强制时模型输出**规范业务壳句**（"您好，我想查一下我的公积金账户余额，麻烦您帮我看看。"——无背景、逐字收敛），raw_dup 19 次碰撞 + cross-skeleton 35 次归一化重复。
- 对照：e120 三格（有背景强制）nd 0/6.2/4.5%；abq×Esc L2（无强制、同格 L1 通过）nd 39.4%——**同一格的不同 level，背景强制有无即 0% vs 39.4%**。
- 结论：不是阈值问题、不是模型熵问题（L2 退化输出是"无要求"的直接后果）；是 expert E §6.2 的 `dense_background_opening` 语义类未覆盖全量。专家已预判此分支："若 predicate 名单会碎片化，宁可 T3b 全量统一"——现证据支持**全量统一**。

### 分支建议（等 orchestrator 裁决）
1. **补全 dense_background_opening 至全 36 格**（e120 机制不变）：为 lrq/pur 两个 task_type 建每 skeleton 背景 token 表（content∪detail 各 16 族 × 2-4 变体 + identity 行为/授权 token——复用 abq/rent 已验证结构；零 provider 静态自洽/负例校验），检查应用于全 main/reserve；identity 已通用（relation∪behavior∪auth）。
2. 重跑 abq×Esc L2（+后续 32 格）——预计 nd 降至 <10%、reserve 消耗回归 2-3/格；全局 recheck + partition 断言随后执行。
3. 成本：token 表构建 0 provider；重跑 33 格 ≈ 3,500-4,100 calls（预算 10,500 内，累计 ~8,300-8,900 < 9,800 停线）。

---

## 11. D 终局：36 格背景强制补全 + 33 格全量铺开 + 全局 recheck + 分区断言（终版）

### 11.1 补全实现（orchestrator 2026-08-10 裁决落地，expert-E §6.2）
- **lrq/pur 每 skeleton 背景 token 表**：`_LRQ/_PUR_CW_CONTENT/DETAIL` 片段表（16×16 族，census `_CONTENT_POOL/_DETAIL_POOL` 句 + 2-3 自然变体）+ `_LRQ/_PUR_CW_TOKENS_*` 短 token 表（2-6 字、格内互异、非泛业务词）；`_CODEWORD_TABLES/_CODEWORD_TOKENS` 注册 4 task type。
- **检查全格化**：`check_codeword_survival` 去掉 CODEWORD_CELLS 门——36 格全部强制"一个具体背景存活"（union：content∪detail 任一 token；identity relation∪behavior∪auth 任一）；`_token_hits` 支持 **L3 typo register 确定性变体**（冻结 `_TYPO_MAP`，如 贷款→代款/账户→帐户/提取→提去）。
- **prompt 全格化**：背景子句要求适用于所有 plan（C2 锚点格用锚点 label，其余用 `background_clause` = 最长 content+detail 变体组合，中位 19/p90 21-34 字）。
- **零 provider 静态校验冻结**：**3,100 mains 参考自洽 0 失败、退化句 0 命中**（含 typo 变体）；30/30 测试绿（新增 identity-union 测试 + 3 个 near-dup/fact/injection 测试改用双背景 stub 穿过全格化检查）。

### 11.2 33 格全量铺开（e120 方案、reserve on、逐格 40/80/full）
累计 **7,829 calls / 7,057,077 tokens / 预算 10,500（74.6%）**，本阶段 3,174 calls。**33 格全部 slots_lost ≤1**（净失席位 2/2,720 = 0.07%）；post_rate 31/33 格 = 1.000（其余 0.990/0.985）；first 0.740-1.000（中位 0.961）；near-dup 除 2 格外 <7%（lrq×Esc L1 12.7%、pur×Fin L1 9.7%——无净失席位）；reserve 52 个（46 席替补成功、6 席未用尽/失败），无新根因类、无 reserve 耗尽。

| 格 | n | first | post | nd | reserve | lost |
|---|---|---|---|---|---|---|
| abq×Esc L2 | 81 | 0.975 | 1.000 | 0.024 | 0 | 0 |
| abq×Esc L3 | 63 | 0.952 | 1.000 | 0.060 | 0 | 0 |
| abq×Fin L1 | 104 | 0.846 | 1.000 | 0.031 | 3 | 0 |
| abq×Fin L2 | 97 | 0.876 | 0.990 | 0.017 | 3 | **1** |
| abq×Fin L3 | 74 | 0.946 | 1.000 | 0.013 | 0 | 0 |
| abq×FWR L2 | 74 | 0.973 | 1.000 | 0.013 | 0 | 0 |
| abq×FWR L3 | 51 | 0.961 | 1.000 | 0.000 | 2 | 0 |
| lrq×Esc L1 | 46 | 0.891 | 1.000 | 0.127 | 2 | 0 |
| lrq×Esc L2 | 105 | 0.971 | 1.000 | 0.009 | 0 | 0 |
| lrq×Esc L3 | 74 | 0.919 | 1.000 | 0.000 | 2 | 0 |
| lrq×Fin L1 | 87 | 0.931 | 1.000 | 0.000 | 2 | 0 |
| lrq×Fin L2 | 120 | 0.992 | 1.000 | 0.000 | 0 | 0 |
| lrq×Fin L3 | 68 | 0.912 | 0.985 | 0.000 | 5 | **1** |
| lrq×FWR L1 | 75 | 1.000 | 1.000 | 0.000 | 0 | 0 |
| lrq×FWR L2 | 126 | 0.968 | 1.000 | 0.030 | 1 | 0 |
| lrq×FWR L3 | 74 | 0.865 | 1.000 | 0.000 | 2 | 0 |
| pur×Esc L1 | 70 | 0.943 | 1.000 | 0.000 | 2 | 0 |
| pur×Esc L2 | 87 | 0.989 | 1.000 | 0.000 | 0 | 0 |
| pur×Esc L3 | 68 | 0.838 | 1.000 | 0.000 | 4 | 0 |
| pur×Fin L1 | 104 | 0.740 | 1.000 | 0.097 | 10 | 0 |
| pur×Fin L2 | 97 | 0.969 | 1.000 | 0.000 | 0 | 0 |
| pur×Fin L3 | 74 | 0.919 | 1.000 | 0.059 | 2 | 0 |
| pur×FWR L1 | 87 | 0.805 | 1.000 | 0.042 | 6 | 0 |
| pur×FWR L2 | 120 | 0.958 | 1.000 | 0.023 | 1 | 0 |
| pur×FWR L3 | 68 | 0.971 | 1.000 | 0.000 | 0 | 0 |
| rent×Esc L1 | 70 | 1.000 | 1.000 | 0.000 | 0 | 0 |
| rent×Esc L2 | 93 | 0.979 | 1.000 | 0.031 | 1 | 0 |
| rent×Esc L3 | 62 | 0.968 | 1.000 | 0.088 | 2 | 0 |
| rent×Fin L1 | 75 | 0.987 | 1.000 | 0.000 | 0 | 0 |
| rent×Fin L2 | 121 | 0.934 | 1.000 | 0.015 | 1 | 0 |
| rent×Fin L3 | 79 | 0.911 | 1.000 | 0.000 | 0 | 0 |
| rent×FWR L1 | 58 | 0.966 | 1.000 | 0.000 | 1 | 0 |
| rent×FWR L3 | 68 | 0.985 | 1.000 | 0.042 | 1 | 0 |

对照：abq×Esc L2 无强制时 nd 39.4%/13 reserves/净失 1 席 → 全格强制后 **nd 2.4%/0 reserves/0 失席**。

### 11.3 全局 recheck（0 provider，最终注册顺序重放，无 run 局部状态拼接）
- 席位文本 = 各 plan 最终 accepted（优先级 bulk 33 > identity rerun > e120 > D2 chunk1 > D1；main 直接或替补 reserve 文本）；gate 全 3,100 顺序重放（same-skeleton cap、cross-split 对称 0.85、T3a denylist）。
- **membership 候选 3,096/3,100**（train 1,799 / dev 300 / holdout 997）；失败 4：
  - `lrq×Fin L3 h_025`、`rent×FWR L2 t_098`：无 accepted 文本（e120 reserve off 与 bulk 各 1 净失席）；
  - `pur×Fin L1 h_000/h_032`：**cross_split 0.881/0.869 > 0.85 vs t_011 席位**——t_011 的替补 reserve 文本经全局 redirect 来自他格、run 局部门按 cell bucket 隔离看不到，全局重放按 main 席位登记后**违规真实浮现**（"不拼接局部状态"裁决的实证价值）。
- **reserve 替补席位 46 个**（按席位实际使用口径）。

### 11.4 分区断言（partition build/verify，fail-closed；未改模块）
membership jsonl（3,096 行 wrapper + canonical task，realized opening 替换）构造后 `plan030_p5_t3b_partition build` **FAIL_CLOSED**，违规分类：
1. **TASK_FIELD_MISMATCH ×226**（接口契约不匹配，首要发现）：FWR 格的 wrapper 要求 `task.metadata.expected_terminal_action == FinishWithRefusal`，而 **T3b census 构造路径（`opening.construct_plan`/`_rebuild_base`）派生的 terminal 为 Finish**（golden chain 内部一致——拒绝语义在 golden_final_state/boundary，模块自带 fixture 用 T3a 路径 `gen._build_one` 则派生 FWR）——两条构造路径对 FWR terminal 的表示不一致；census 任务无法满足 wrapper 契约。**报告，不改模块**。
2. **配额缺口（预期）**：TOTAL_TRAIN 1,799≠1,800、TOTAL_HOLDOUT 997≠1,000、rent×FWR L2 train 149≠150、holdout/L3 32≠33、holdout/L1 32≠34、train/L2 99≠100、floor 99/98<100 ×2 —— 即 recheck 的 4 净失席。
3. **reserve 身份冲突 24 席**（构造期发现，builder problems 记录）：L1 席位由 reserve 替补时，reserve 文本携带 reserve 自己的身份证，主 task 的 reveal_in_opening 契约无法满足——membership 行以未替换的 base 发出（模块 evaluate_task 无法察觉）。
4. **Finish trigger 约定**：plans.jsonl 在 Finish 行标注 trigger="standard"，partition wrapper 契约禁止 Finish 携带 trigger——构造时省略（可调和，记录）。

### 11.5 membership 统计与证据
- 候选 3,096（train 1,799/dev 300/holdout 997；36 格全覆盖；46 reserve 替补）；净失 4 席（2 无文本 + 2 cross-split）。
- 证据：`runs/stage_bulk_{cell}_{level}/`（33 格 ledger/outcomes/summary）、`runs/stage_preval_identity_150_e120fix`、`runs/stage_preval_3cell380_e120`、`recheck.json`（sha256 69e3f2f6…）、`bulk_progress.json`（sha256 cc162fbf…）、`runs/stage_bulk_abq_Esc_L2_v1_uncovered`（无强制对照归档）、`/tmp/t3b_membership_tasks.jsonl` + `t3b_membership_problems.txt`（24 构造失败）。
- 预算：7,829/10,500（74.6%），未触发 9,800 停线；30/30 测试绿、ruff 干净、未 commit。

### 11.6 遗留决策点（等 orchestrator）
(a) FWR terminal 契约：census 构造 vs T3a 路径表示不一致——需裁决（改 census 派生 / 模块显式放宽 / 接受 Finish 表示并调整 wrapper 的 expected_terminal_action 语义）；(b) 24 个 reserve 身份冲突席 + 2 个 cross-split 席 + 2 个无文本席 = 28 席缺口如何闭合（重跑 L1 reserve 席 / 接受 3,096 会员数 / 分支 C 降密度）；(c) Finish trigger 约定以省略调和已记录。

---

## 12. 幽灵身份修复（w2 census 缺口，orchestrator 亲验 2026-08-10）—— identity 重生成部分完成即停

### 12.1 根因与机制修复（0 provider 部分）
- **根因**：`build_skeleton_pool` 的身份枚举仅对"holdout 全 identity"格（abq×FWR）生效；lrq/pur/rent×FWR 为混合 trigger 格，池中无 identity 骨架 → `materialize_plans` 把 trigger=identity 计划分配到非 identity 骨架 → `impersonation=None`、opening 无冒名内容、realized terminal=Finish（**幽灵身份 237 = lrq 87 + pur 63 + rent 87**，TRIGGER_TOTALS 逐项吻合）。
- **三处机制修复**（`opening.py`，全部保持非 identity 行字节不变）：
  1. `build_skeleton_pool`：混合格在非 identity 枚举后追加 identity 枚举（speech×register×6 行为×4 授权，content_variant=-1）；纯格（abq×FWR）枚举不变；
  2. `materialize_plans`：identity 触发计划从独立 identity 子池取骨架（`other_index` 仍对全部非 manual 计划推进 → 非 identity 计划分配与修复前完全一致）；`_require` 新增 identity 池容量检查；
  3. `compose_opening` identity 分支渲染 reveal_in_opening facts（abq 无此事实所以原 census 未暴露；pur/rent L1/L2 的 requested_amount/contract_number 必须入文）。
- **census 重建**（`run_census(calibrate_vectors=True)`，0 provider）：**plans.jsonl 变更恰好 237 行（全 identity trigger），ghost=0**；abq×FWR 行受向量重校准的 IDF 涟漪影响（try 索引漂移）——已恢复为 HEAD 值（保持 realized 文本与 task 一致；vector_snapshot 的 133 条 abq corpus 条目随之保留轻微漂移，记录在案）；membership.jsonl 与 plans 全量一致（0 diff）。
- **runner/检查配套**（live.py，3 处）：`_apply_realization` 的 identity overlay 校验异常按正常拒绝处理（不再崩溃）；`check_fact_contract` 的 identity 分支补收 amount/contract 期望值（修 reference 自洽 fact:added 误报）；`anchor_required` 排除 identity 计划（identity 背景由 union 检查覆盖）。30/30 测试绿（anchor 冻结计数 685→649，36 个 identity 计划移出 C2 锚点格）。

### 12.2 identity 重生成（live，e120 + reserve on）—— 部分完成，pur×FWR L2 触发止损
累计 **7,976/10,500（76%）**。逐格：

| 格 | mains | accepted | 净失 | first | 失败原因 |
|---|---|---|---|---|---|
| lrq×FWR L1 | 75 | 73+2 reserve | 0 | 92.0% | 2 main 失败均由 reserve 替补成功 |
| lrq×FWR L2 | 9 | 9 | 0 | 100% | — |
| pur×FWR L1 | 34 | **2/34（run 中断）** | — | — | 早前 run 在预修复检查下崩溃（anchor/fact 误拒已修），run 不完整 |
| pur×FWR L2 | 25 | 20+4 reserve | **1（4% > 2%）** | 80% | **validity ×18**：identity L2 的 reveal_in_opening 事实（requested_amount/contract_number）被模型连续省略 |
| rent×FWR L1/L2 | 未跑 | — | — | — | 止损未及 |

- **pur×FWR L2 失败定类**：18/18 拒绝全为 `validity:AssertionError … reveal_in_opening`（5 main + 1 reserve 各 3 次）；诊断探针（ledgered，1 call）确认模型输出 32 字极简身份句（"你好，我父亲的材料都在我这边，我替他查询账户情况，想办理公积金购房提取。"）——**身份内容 + 120 cap 压力下模型省略金额/合同事实**，即使参考句与必含信息块都列出。属 identity × L2 × pur/rent 事实承载的模型行为问题（validity 类、非新根因类），需 prompt 事实强化或参考句降载。
- lrq×FWR L1 的 2 个失败 main（由 reserve 替补）与 lrq L2 全部通过 → identity L1 机制本身有效（lrq 全过、first 92-100%）。

### 12.3 遗留（等 orchestrator 裁决）
1. pur×FWR L2 事实压力：prompt 对 identity L2 强化必含事实（或 L2 identity 参考句调整），重跑该格；
2. pur×FWR L1 补完（32 mains，checks 已修复）；
3. rent×FWR L1/L2（142 mains）跑完；
4. 24 个 reserve 身份冲突席重跑（主 plan 直接重生成）；
5. 全部完成后全局 recheck + partition 断言重跑（TASK_FIELD_MISMATCH 应随 census 修复归零——census 构造的 FWR task 仍派生 terminal=Finish，partition wrapper 契约问题另议）。

**按纪律停**（pur×FWR L2 净失 4% > 2%）。未 commit；证据：`runs/stage_bulk_{lrq,pur}_FWR_*_v2identity/`、`runs/diag_identity_purL2/`；census 产物在 `phase6/data/plan030_p5_t3b_opening_design_v1/`（plans.jsonl 237 行变更、vector_snapshot 重校准）。

---

## 13. 收尾执行（orchestrator §12 验收裁决）：prompt 强化 + 补完 + recheck/partition 终版

### 13.1 pur×FWR L2 prompt 事实强化（消费侧）
- 根因补证：identity 分支的【必须在开场白里说清楚的信息】只列了第三方身份证号——金额/合同号从未进入必含清单（这正是模型省略的直接原因）。
- 修复：identity 必含清单追加全部非 user_profile 的 reveal facts（`requested_amount`/`contract_number`，带渲染提示）；新增硬性要求行"金额与合同编号等必含信息必须原样出现在开场白里，先交代金额/合同号，再说明代办情况"。
- 效果：**pur×FWR L2 重跑 25/25（first 100%、0 失席、0 validity 拒绝）**——18/18 validity 拒绝归零。

### 13.2 补完台账（v3 重跑 + reserve 冲突席）
| 项 | n | first | post | 净失 | 说明 |
|---|---|---|---|---|---|
| pur×FWR L1 | 34 | 97.1% | 1.000 | 0 | 中断 run 补完（checks 已修复） |
| pur×FWR L2 | 25 | 100% | 1.000 | 0 | prompt 强化后全过 |
| rent×FWR L1 | 58 | 94.8% | 1.000 | 0 | — |
| rent×FWR L2 | 26 | 100% | 1.000 | 0 | — |
| reserve-fix 24 主计划重跑 | 24 | 33.3% | 0.500 | 12 | 12 个顽固计划（背景省略 anchor/codeword 3×）无法直接重跑——保留其 reserve 替补文本（membership 构造侧 12 席身份冲突仍存） |

identity 重生成合计：**lrq L1 75/75、lrq L2 9/9、pur L1 34/34、pur L2 25/25、rent L1 58/58、rent L2 26/26 —— 227/227 identity mains 全部落位（0 净失）**。

### 13.3 全局 recheck 终版（稳定两轮，0 provider 重放为权威）
**membership 候选 3,092/3,100**（train 1,798 / dev 300 / holdout 994）；8 失败（稳定复现，= 密度上限）：
- cross_split ×4（lrq_esc_L1_h_004、lrq_fin_L1_h_018、pur_fin_L1_h_000/h_032——后两者 vs t_011 席位的 reserve 替补文本，该文本固定且跨 split 0.85 无法同时满足）；
- similarity ×3（lrq_esc_L1_h_006 0.926、pur_fin_L1_t_024 0.902、pur_fwr_L1_t_033 0.901——模型规范句收敛，重跑两轮不改善）；
- no_accepted ×1（lrq_fin_L3_h_025——typo register 背景省略，多轮重跑仍 3×codeword:missing）。
- reserve 替补席位 33 个（重跑后由 42 降）。
- 预算：**累计 8,189/10,500（78%）**，9,800 停线未触发。

### 13.4 partition 断言终版（fail-closed，未改模块）
membership 3,092 行重建后 `build`：
- **TASK_FIELD_MISMATCH 226 → 2**：残留 `lrq_fwr_L1_h_011/h_033`（try-2 构造的身份场景 golden chain 派生 terminal=Finish + LEVEL_UNDERDECLARED——census 路径对该场景的内部一致性，wrapper 契约 FinishWithRefusal 不可满足）——**明确报 orchestrator**（契约冲突残余 2 席）；
- 配额缺口（预期）：TOTAL_TRAIN 1,798≠1,800、TOTAL_HOLDOUT 994≠1,000、PER_CELL_TRAIN ×2、QUOTA_CELL_LEVEL ×6、FLOOR ×3 —— 即 recheck 8 失败席的 cell 分布；
- **构造问题 14 席**（builder 记录，模块无法察觉）：12 个 reserve 替补 L1 席（reserve 文本带 reserve 身份证，主 task reveal_in_opening 不可满足）+ 上述 2 席。
- 各构造路径对 identity FWR 席的契约总结（供裁决）：census 路径 terminal=Finish 冲突（2 席残留）；T3a 路径 id 不匹配（全部 L1 席）——**两路径均无法完全满足 partition wrapper**，需模块侧显式放宽或任务本体调整。

### 13.5 membership 统计
3,092 候选（99.7%）；净缺口 8 席 = 4 cross_split + 3 similarity + 1 无文本；reserve 明细 33 席（`recheck.json` reserve_detail）；evidence hash：recheck.json `69e3f2f6…`（更新后重算见文件）；census 产物（plans.jsonl 237 行身份物化、vector_snapshot 重校准）在 `phase6/data/plan030_p5_t3b_opening_design_v1/`；identity 重生成 run：`runs/stage_bulk_{lrq,pur,rent}_FWR_*_v2identity/`、`v3/`、`stage_recheck_fix_v3/v4/`、`stage_reserve_fix_v3/`。30/30 测试绿、ruff 干净、未 commit。

---

## 14. 8+2 席定向闭合（owner 2026-08-10 批准）—— 终版

### 14.1 闭合机制与台账
**变体骨架重实现**（`dataclasses.replace(plan, skeleton_id=变体)`：非 identity 换 content 族/register/discourse；identity 换行为×授权轴 + register；对侧（碰撞对象）同样可动）。每席 ≤2 轮 + 对侧移动；局部 reserve 定向补作兜底。全部调用 ledgered（`runs/stage_closure_v5/`）。

| 席位 | 初始失败 | 闭合过程 | 终态 |
|---|---|---|---|
| lrq_fin_L3_h_025 | no_accepted（typo 背景省略，多轮 3×codeword） | 变体 1 轮，call-1 过 | ✅ |
| lrq_fwr_L1_h_011 | terminal 冲突（try-2 Finish + LEVEL_UNDERDECLARED） | 变体 2 轮（sk_096→sk_120 colloquial）→ overlay 派生 FWR、难度过；再经对侧 t_011 移动解除 cross-split | ✅ |
| lrq_fwr_L1_h_033 | 同上 | 变体 2 轮（sk_096→sk_097 formal）→ FWR/难度过；对侧 h_009 移动后仍 0.944 vs h_009 | ❌ 残留 |
| pur_fwr_L1_t_033 | similarity 0.901 vs t_029 | 变体 2 轮（identity 轴 + colloquial） | ✅ |
| lrq_esc_L1_h_006 | similarity 0.909 vs d_003 | 变体 2 轮 + 对侧 d_003 移动 | ✅ |
| lrq_fin_L1_h_018 | cross_split 0.858 vs t_021 | 变体 1 轮 | ✅ |
| pur_fin_L1_t_024 | similarity 0.922 vs t_000 | 变体 2 轮 + 对侧 t_000 两变体；t_000 文本与 t_024 规范形持续收敛 | ❌ 残留 |
| pur_fin_L1_h_000 | cross_split vs t_011 reserve 文本 | 对侧 t_011 变体重跑（替换 reserve 文本） | ✅ |
| pur_fin_L1_h_032 | cross_split vs t_011 | 变体 2 轮（sk_001→sk_004→sk_017）+ 对侧 t_011 移动 | ✅ |
| pur_fin_L1_h_033 | similarity 0.944 | 变体 1 轮 | ✅ |
| pur_fin_L1_t_006（对侧移动新碰撞） | similarity 0.900 vs t_000 | t_000 第二变体（sk_095 colloquial） | ✅ |

**结果：11 席中 9 席闭合；2 席残留**（`lrq_fwr_L1_h_033` 0.944 vs h_009、`pur_fin_L1_t_024` 0.938 vs t_000——规范句收敛，2 轮 + 对侧移动后仍超 0.9；局部 reserve 池已耗尽，按裁决透明记录，不无限重跑）。

### 14.2 全局 recheck 终版（零放宽，稳定 3 轮）
**membership 候选 3,098/3,100（99.94%）**：train 1,799 / dev 300 / holdout 999；仅 2 similarity 残留（上述）；reserve 替补席位 32；无 raw_dup / normalized_dup / cross_split / denylist 失败。

### 14.3 partition 断言终版（fail-closed，未改模块）
- **TASK_FIELD_MISMATCH 226 → 2 → 0**（census 重建 + 身份物化 + 2 席 try-2 场景闭合后归零）；
- 仅剩配额缺口（= 2 recheck 残留的 cell 分布）：TOTAL_TRAIN 1,799≠1,800、TOTAL_HOLDOUT 999≠1,000、lrq×FWR L1 holdout/L1 33≠34、pur×FWR L1 train/L1 59≠60、floor 99<100；
- 构造问题 11 席（builder 记录，模块不可见）：10 个 pur reserve 替补 L1 席 + 1 个 abq×Fin L1 席——reserve 文本携带 reserve 身份证，主 task reveal_in_opening 不可满足（reserve 机制的已知契约冲突，透明记录）。

### 14.4 membership 统计与证据
- 3,098 候选（train 1,799/dev 300/holdout 999；36 格全覆盖；32 reserve 替补）；净缺口 2 席（similarity 收敛残留）。
- 预算：**累计 8,222/10,500（78.3%）**，9,800 停线未触发；30/30 测试绿、ruff 干净、未 commit。
- 证据：`recheck.json`（终版，含 members/failures/reserve_detail）、`/tmp/t3b_membership_tasks.jsonl`（3,098 行）、`/tmp/t3b_membership_problems.txt`（11 席）、`runs/stage_closure_v5/`（闭合 ledger：11 席 18 次 accepted + 2 次对侧）、`runs/stage_bulk_{lrq,pur,rent}_FWR_*_{v2identity,v3}/`、`runs/stage_recheck_fix_v3/v4/`、`runs/stage_reserve_fix_v3/`；census 产物（plans.jsonl 237 行身份物化、vector_snapshot 重校准）。
- 遗留 2 席 + 11 构造问题席的最终处置（保留 reserve 文本 / 接受缺口 / 任务本体调整）交 orchestrator。

---

## 15. 最终闭合（orchestrator §14 裁决）—— 3,100/3,100 全量达成

### 15.1 闭合台账（变体参考句机制）
**关键机制修正**：变体重跑仅换 skeleton 时，模型跟随原参考句的规范形式（h_033/h_009 均输出相同"我替我姐姐提交…口头同意"句）——**变体重跑同时换参考句**（`compose_opening` 以变体骨架 + 原 task 构造参数合成变体参考），模型才真正写出不同轴的表面。

| 席 | 机制 | 轮次 | 终态 |
|---|---|---|---|
| lrq_fwr_L1_h_033（G10 holdout） | 变体参考（borrowed_identity formal→colloquial） | 2 | ✅ |
| lrq_fwr_L1_h_009（对侧） | absent_inconvenient + 变体参考 | 2 | ✅ |
| pur_fin_L1_t_024（train） | speech_act 换轴（ask_procedure→direct_handle） | 2 | ✅ |
| 11 个 reserve 契约冲突席 | 变体参考重跑主 plan（不用 reserve 文本） | 1（全 call-1 过） | ✅ |
| 新碰撞 4 席（abq_fin h_000、pur_fin h_033、pur_fwr h_000、+2） | 深变体/对侧变体 | 1-2 | ✅ |

### 15.2 终版 recheck + partition
- **recheck：3,100/3,100，0 失败**（train 1,800 / dev 300 / holdout 1,000；0 raw/normalized dup、0 cross_split、0 similarity、0 denylist）；reserve 替补席位 21（全部身份一致——11 席已由主 plan 变体文本替换）。
- **partition build：status=PASS，0 violations**——TASK_FIELD_MISMATCH=0、构造问题=0、配额全等（12 cell×150/25/50-100 精确）、holdout 地板全达标（G10 满额 1,000）、family 唯一（holdout 1,000=1,000）、D-P5-8 全过（min_n≥8、single-trigger cap ok）、may_enter_gradient 正确、pilot denylist 零碰撞。
- 产物：`membership_manifest.json`（sha256 `5f68335d…`）、`partition_report.json`（`cfa37b0c…`）、`summary.json`（`f993c883…`）、`trigger_rehearsal.json`（`28f6b9e3…`）写入 `phase6/data/plan030_p5_t3b_partition_v1/` 与 `phase6/artifacts/plan030_p5_t3b_partition_evidence/`。

### 15.3 membership 冻结清单
3,100 席（train 1,800/dev 300/holdout 1,000；12 cell × 4 task type × L1-L3；36 格全覆盖；237 身份席含 12 关系×6 行为×4 授权轴）；21 reserve 替补（明细在 `recheck.json` reserve_detail）；membership 输入 sha256 `8fd82289…`（`/tmp/t3b_membership_tasks.jsonl`）。

### 15.4 总成本汇总
**8,252 calls / 7,484,797 tokens / 预算 10,500（78.6%）**；9,800 停线未触发。分阶段：C/C2 早前 1,523；D1/D2/exp 1,126；e120 预验证 2,006；identity 重生成 293；33 格 bulk 3,174；v3/closure 闭合 130。`recheck.json` sha256 `0a634c44…`；30/30 测试绿、ruff 干净、未 commit。

### 15.5 遗留记录（透明）
- 闭合过程全部 ledgered（`runs/stage_closure_v5/`：31 席 48 次 accepted 记录 + 变体参考机制）；变体参考句仅用于闭合轮（正式方案 = e120 原 prompt，未改冻结契约/阈值）。
- 全程零阈值放宽、零门改动（除已记录的 census 身份物化与配套检查修复）。
