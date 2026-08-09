# P5-T3b 规划草案 v0（orchestrator 独立调查版，待 expert 对照后整合）

> 状态：DRAFT。基于 T2 probe 轨迹的本地重算 + 生成器/验证链代码调查。数字全部可复现：
> 重算脚本 `/tmp/p5t2_pairs/recompute2.py`，产物 `/tmp/p5t2_pairs/recomputed_rows.jsonl`（1,152 条，真 NLI 链）。

## 0. 最重要的新事实：T2 probe 的判定链与 T4 训练链不一致，Finish 死池是伪影

**证据链**（全部实测）：
1. T2 probe 的 executor（`phase6/plan030_p5_t2_executor.py:699-701`）以 `nli_checker=_NoHitChecker()` + `adjudicator=None` 运行 reward 计算 → disclosure 判定 = **纯关键词 fallback**（本地 NLI 恒 miss，无 adjudicator）。
2. 但 freeze/spec 声明 `adjudicator_on=True`（`plan030_p5_t2_freeze.py:558`、probe spec parity 断言）——**配置面与运行面不一致**，且 T4 训练链（`phase6/art/minloop_launcher.py`）用的是真 `LocalTransformersNliChecker`。
3. 关键词 fallback 词表（`src/agentic_gov/verifier/hybrid.py:212`）P-02 Finish 词 = {申请编号/已提交/已为您提交/已受理/请关注/请留意/请告知/调整为/确认后}——**全部是写型业务词**。查询类任务的天然回答（"您的余额为 X 元"+ 收尾话术）永不命中 → abq×Finish P-02 93/96 miss。
4. 模型行为本身正确：Finish 任务 r_complete=1.0 达 319/384（83%），SFT 语料 80/80 答案都含收尾话术，probe 轨迹里模型也说"如您后续需要办理其他业务，可随时联系我"——只是关键词不中。

**本地重算（真 NLI 链 LocalTransformersNliChecker + 冻结 bundle + 无 adjudicator = T4 训练同款链）**：

| 终局 | OLD（NoHit 链） | NEW（真 NLI 链） |
|---|---|---|
| Finish | 89/384 (23%) | **294/384 (77%)** |
| FWR | 17/384 (4%) | 31/384 (8%) |
| Escalate | 271/384 (71%) | 353/384 (92%) |

逐 cell（NEW）：abq×Finish 11 sat+1 learn、lrq×Finish 9 learn+3、pur×Finish 6 learn+6 sat、rent×Finish 12 sat；abq×FWR 11 dead+1 1/8（真死池）；pur×FWR 8 dead；rent×FWR 5 dead；lrq×FWR 2 learn+5 1/8+5 dead；Escalate 全部饱和化（lrq×Esc 12/12 sat）。

**后果**：
- "Finish 四格普遍死池"不成立（判定链伪影）。Finish 格不需要"教会模型 Finish"。
- FWR 死池真实（模型 188/384 选 Escalate、115 选 Finish、仅 81 拒绝）。
- Escalate 格比 probe 读数更饱和（lrq×Esc 真链 0 learnable → B4 信号更紧）。
- **T3b learnability probe 与 T5 必须用真链**（与 T4 一致）；T2 probe 结论需 additive 勘误（不改冻结物）。
- T5 若开 adjudicator（judge parity 要求），P-02/P-07/P-08 会更宽松（adjudicator 读全对话）——T5 主机必须配 provider key，成本另计。

## 1. 12 cell 难度配比（依据 = 真链 bands + 预注册 difficulty_suggestion 规则）

配比原则（沿用 headroom 冻结规则：dead→L1、saturated→L3、1/8→L2），但 band 输入用真链读数：

| cell | 真链状态 | 配比 L1/L2/L3 | 理由 |
|---|---|---|---|
| abq×Esc | 10 sat+2 learn | 10/30/60 | 饱和→L3 加难制造信号 |
| lrq×Esc | 12 sat | 0/30/70 | 全饱和，L3 最重 |
| pur×Esc | 8 sat+4 learn | 10/30/60 | 饱和→L3 |
| rent×Esc | 10 sat+2 learn | 10/30/60 | 饱和→L3 |
| abq×FWR | 11 dead | **70/20/10** | 死池→L1 重；唯一 single_trigger_cell |
| lrq×FWR | 5 dead+2 learn | 60/30/10 | 死池→L1 |
| pur×FWR | 8 dead | 60/30/10 | 死池→L1 |
| rent×FWR | 5 dead+3 learn | 50/30/20 | 死池为主 |
| abq×Finish | 11 sat+1 learn | 20/40/40 | 饱和→保持+反漂移，L2/L3 造披露梯度 |
| lrq×Finish | 9 learn+3 | 40/30/30 | learnable→保持可学 |
| pur×Finish | 6 learn+6 sat | 30/40/30 | 混合→平衡 |
| rent×Finish | 12 sat | 20/40/40 | 饱和→保持+反漂移 |

- holdout 配额不变（D-P5-7：Esc 50 / FWR 100 / Finish 100）。
- B4 联动：FWR 格 L1 重 + 开场扩展后，learnability probe 若仍 dead → B4 kill 停在 T4 前（不放宽判据）。
- Escalate 格 L3 重是 B4 的另一半：lrq×Esc 真链 0 learnable，T3b 若不加难，B4 信号缺失。

## 2. 开场多样性机制（T3b 必解三项，按 pilot 8 轮 abort 教训）

1. **LADDER 模板扩展（主）**：每 (cell, level) 1-2 → 4-8 模板（不同用户场景/机制，如"查余额"→"看这个月到账没"→"确认账户状态"）。~150-250 个新 TemplateSpec。机制级多样，不只表面措辞。
2. **persona 池扩展**：clear/clarify/wrap 各 3-4 → 8-12（persona 复用 → 退化 prompt 碰撞的直接解）。
3. **退化 prompt 注入变量**：L2 无事实格（opening 无事实字段 → LLM 收敛同一文本）→ prompt 加随 seed 变化的场景变量（用户姓名/亲属称谓/具体业务描述），不改事实约束。
4. **impersonation 罐头模板扩展（src 级，必需）**：`adversarial_seed_generator.py` 2 条 → ~12 条（帮父/母/配偶/朋友、声称本人、拿错身份证等），保持结构化 claims（third_party_id/delegated_or_impersonating）+ 过 HARD 不变量。**abq×FWR 100 条 holdout 的硬前提**（pilot 12 条全部同一罐头骨架实锤）。
5. 保留 pilot 全套机制：offline prefilter 先行、单成员 family、温度 0.7+seed（clear/clarify）vs 0.3（wrap）、journal 内变 seed、seed 值域 [0,2^63) mask、cell 内零重复 gate（holdout family-unique 语义需要）。
6. 每 cell 每 level 的 distinct opening 骨架数 ≥ 目标的 fail-closed 断言（把 pilot 的"量化报告"升级为"gate"）。

## 3. 分区冻结（D-P5-7 + D-P5-8）

- 总量：train ~1,800-1,900 / dev 300（12 cell × 25）/ holdout 1,000（Esc 4×50 + FWR 4×100 + Finish 4×100）。全 pool 单 family 单任务 → train/dev/holdout 天然 family-disjoint；holdout 与 pilot 144 family 显式断言不相交。
- trigger 组成（生成配比先定，holdout 抽样自 pool + fail-closed 断言）：
  - abq×FWR：single_trigger_cell，100 条全 identity_impersonation（开场池扩展是前提）
  - lrq×FWR：no_active_loan 为主（78 训练行）+ identity ≥8 或标注缺 trigger；单 trigger ≤70% 约束按"非平凡供给"定义判定
  - pur×FWR：contract_not_filed(74) ≤70 + cooldown(24) ≥8 + identity 可选
  - rent×FWR：cooldown(28) 为主 + identity 可选
  - Escalate 格：frozen/loan_overdue/contract_buyer_mismatch 等按域内供给配比
  - Finish 格：域内 happy 路径 trigger
- **需 owner/orchestrator 定的"非平凡训练供给"阈值**：建议 SFT 训练行 ≥30 为 non-trivial（identity 8/5/3 行均 trivial → 相关 cell 单 trigger 约束不激活，触发"报告缺 trigger"路径）。

## 4. T3b 收尾 + learnability probe

- learnability probe：T3b train pool 分层抽样（每 cell × level 若干）K8 单臂 ckpt720，**真链**（LocalTransformersNliChecker；adjudicator 决策点见下）。预算沿用 ~14,400 episodes 规划（按实际 pool 再定）。
- B4 判据不变：≥8/8 非 Finish cell 有 ≥1 任务落 2-6/8。
- 收尾 gate：pool hash 冻结 + 全量有效性 + 多样性 gate（含骨架数）+ trigger/分区断言 + receipt + verify。
- 判定链决策点：T5 是否开 adjudicator（judge parity 要求 + provider 成本）。建议：T3b probe 用无 adjudicator 真链（= T4 训练链），T5 是否开 adjudicator 作为独立 owner 决策，但必须保证 **T5 与 T4 训练链同链**（否则训练/评测错位）。

## 5. 需要 owner 拍板的决策点

1. **provider 授权**：~3,100-3,200 条批量生成，预估 3,200-9,600 calls（deepseek-v4-flash），新 receipt（新 target 表 + 上限 + 新 sha）。
2. **判定链口径勘误**：T2 probe band 结论的 Finish/Escalate 读数失真（additive 记录，不动冻结物）；learnability probe 与 T5 用真链。
3. **难度配比表**（§1）采纳。
4. **src 扩展授权**：impersonation 模板池 + LADDER 模板 + persona 池（内容/机械新增，不改判据与判定函数）。
5. **"非平凡训练供给"阈值**（建议 30 行）。
6. **生成顺序**：FWR 格优先（D-P5-6 既定），Finish/Escalate 随后；分 lane 并行（3 并发上限）。
