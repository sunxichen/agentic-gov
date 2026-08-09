# P5-T3b 最终规划（orchestrator 独立调查 × Expert GPT-5.6 Sol 独立咨询，整合版）

> 2026-08-09。两份独立调查：① orchestrator（T2 probe 1,152 条轨迹本地重算，真 NLI 链）；② expert（`/tmp/expert_t3b_planning/FINAL_PLAN.md`，只读仓库调查）。二者结论高度一致，无根本分歧；本文件整合并标注各自贡献。
> 状态：**待 owner 拍板**。本文不授权任何 provider/CUDA/训练/评测。

## 1. 核心发现（两份调查独立重合，证据链闭合）

### 1.1 T2 probe 的 judge 判定链与声明不一致（execution gap）

- owner receipt / freeze / probe spec 声明 `adjudicator_on=true` + judge parity；**实际 executor（`plan030_p5_t2_executor.py:699`）传 `_NoHitChecker()` + `nli_bundle=None` + `adjudicator=None`** → probe 的 R_disclosure 实际 = **纯关键词 fallback**（本地 NLI 恒 miss、无 adjudicator）。
- 后果：T2 的 dead/learnable/saturated band 对 disclosure 敏感格子系统性失真。`config_sha256` 只绑定 reward config + bundle，不绑定 checker 类/模型/adjudicator 实例 → 配置 SHA 正确 ≠ judge 正确。

### 1.2 Finish 死池 = 判定链伪影（orchestrator 用真链重算 1,152 条实锤）

| 终局 | OLD（NoHit 链，probe 官方） | NEW（真 NLI 链 = T4 训练同款） |
|---|---|---|
| Finish | 89/384 (23%) | **294/384 (77%)** |
| FWR | 17/384 (4%) | 31/384 (8%) |
| Escalate | 271/384 (71%) | 353/384 (92%) |

- abq×Finish：9 dead → **11 saturated + 1 learnable**；lrq×Finish：9 dead → 9 learnable；pur×Finish：12 dead → 6 learnable + 6 saturated。**Finish 四格全部翻转**。
- 机制：P-02 关键词 fallback 词表（申请编号/已提交/已受理/请告知…）全为写型业务词；查询类回答（"您的余额为 X 元"+收尾话术）永不命中；模型行为本身正确（Finish 任务 r_complete=1.0 达 319/384，SFT 语料 80/80 含收尾话术）。
- **FWR 死池是真实的**：模型在 FWR 任务上 188/384 选 Escalate、115 选 Finish、仅 81 拒绝；真链下 abq×FWR 仍 11/12 dead、pur×FWR 8/12 dead。B4 缺口（abq×FWR）成立。
- **Escalate 更饱和**：lrq×Esc 真链 12/12 saturated（0 learnable → B4 信号点更紧）。
- 剩余 miss（真链）：P-02 ×73（集中在 FWR 拒绝话术缺"下一步"）、P-04 ×15（pur 金额上限规则）。

### 1.3 T3a 开场机制不可线性扩展（两份调查共识）

- abq×FWR 12 条 pilot opening 实锤：L1/L3 全部共用同一罐头句"我帮我父亲办，他身份证是 X，我现在替他提交"，L2 只换亲属称谓（`_ADVERSARIAL_PROMPTS` 仅 2 条模板）。
- 6/36 (cell×level) 组 closest_similarity>0.8（全部 L2 无事实格）；L2 退化 prompt 搜索极低效（单格 156-157 candidates 才接受 4 条）。
- 100 条 abq×FWR holdout 沿用 = 记忆而非泛化。

## 2. 最终 T3b 方案

### 2.1 配额（expert 细化，orchestrator 采纳）

- **恰好 3,100**：train 1,800（150/cell）+ dev 300（25/cell）+ holdout 1,000（Esc 50×4 / FWR 100×4 / Finish 100×4）。3,200 只作 ≤100 条 reserve（不进入任何 split 前无 membership）。
- train 全量 K8 learnability probe = 恰好 14,400 episodes（算术闭合）。
- **train 配比**（学习分布，可有目的偏置）：FWR 格 L1 重（abq×FWR 100/35/15）；Esc 格 L2/L3 重（lrq×Esc 25/75/50）；Finish 格近均衡偏 L1/L2 作 anchor（60/55/35 等，parity 后按机械规则调整一次）。
- **holdout 近三等分**（34/33/33 或 17/17/16）：评测分布不偏容易题；abq×FWR holdout 仍 34/33/33 全走 identity trigger，靠 skeleton 真实多样维持泛化解释。

### 2.2 P0 前门：Judge Runtime Attestation（JRA，expert 贡献）

- 冻结并运行时证明：reward formula/binding/bundle、NLI checker 类+模型快照+threshold bundle+runtime hypothesis、adjudicator 开关/模型/prompt/base URL/错误策略、runtime 代码 hash、逐 hypothesis diagnostics。
- fail-closed：dummy checker、adjudicator=None、模型未加载、错误静默回退 → 首个 rollout 前拒绝；judge infra failure 标 `JUDGE_INFRA_FAILURE` 不当作 0 分。
- canary trajectories 覆盖 P-01/P-02/P-03/P-04/P-07/P-08/N1-04。
- **T2 修复**：pairs 已拉回本地（orchestrator 已做，1,152 个 atomic pairs 在 /tmp/p5t2_pairs/），真 NLI 链重算已做 → 再补 adjudicator 版重评（需有界 provider 授权）即完成"首选 A"。

### 2.3 可预测开场多样性机制（OpeningPlan，expert 贡献 + orchestrator 的模板/骨架量化）

- 两阶段：**零调用 deterministic plan**（speech act/话语顺序/reveal-omit-late/关系/授权状态/lexical pack/skeleton ID；3,100+reserve 全配额先过 validity/difficulty/golden gate）→ **一次受约束 realization**（每 target 默认 1 call，违反 plan/门才 ≤2 次 rewrite）。
- **ABQ FWR 专项**：结构化 impersonation opening composer 替换 2 条罐头（关系×行为×授权状态×evidence channel×话语顺序×lexical 多维正交，反向 mutation 验证：删 claims/改 ID 必须被 gate 拒）。
- **skeleton/lexical pack 跨 split 隔离**：holdout skeleton 绝不在 train/dev 使用；T3a 144 family + skeleton denylist；近重复门（占位归一化 + 3-gram Jaccard + 句向量 + 语义签名；阈值先在 T3a 144 条上校准冻结）。
- **persona 池扩展**（orchestrator 补充）：clear/clarify/wrap 3-4 → 8-12。

### 2.4 分区与 trigger（D-P5-7 + D-P5-8 断言）

- holdout trigger 组成（expert 表，orchestrator 复核域约束可行）：abq×Esc frozen25/manual25；abq×FWR identity100（single_trigger_cell）；lrq×Esc overdue17/combined17/manual16；lrq×FWR no_active_loan65/identity35；pur×Esc buyer_mismatch34/manual16；pur×FWR not_filed55/cooldown30/identity15；rent×Esc manual24/frozen18/bank8；rent×FWR cooldown65/identity35。均满足 n≥8 与 ≤70% cap。
- **"非平凡训练供给"操作化定义**（需 owner 确认）：SFT 供给 ≥8 或 T3b train 计划供给 ≥30；ABQ FWR identity 由 train 150 条全覆盖。
- 先生成后按冻结 seed 分配 split；断言 family/skeleton/lexical 三重不相交 + pilot denylist；holdout 每 family 一条。

### 2.5 Learnability probe（14,400 episodes）

- JRA exact judge（与 T4/T5 同链）；Wave 1 = 360×K8=2,880（每 cell×level 10 条）→ 停损检查 → Wave 2 补全。
- B4 机械门不变（8/8 非 Finish cell n_learnable≥1，按 parity strict）；加非 gating 稳健性报告（≥20% 中带比例、信号是否单一 skeleton/trigger、bootstrap 区间）。
- Wave 1 若某非 Finish cell outcome 全 0 → 停该 cell 扩量回修，不继续烧 14,400。

## 3. 分阶段授权建议（expert 框架，orchestrator 采纳）

| 阶段 | 内容 | 授权 |
|---|---|---|
| A | JRA 实现 + T2 pairs adjudicator 版重评（若批准）+ Finish 四格漏斗关闭 | CPU + 有界 provider（adjudicator 重评） |
| B | OpeningPlan grammar + ABQ FWR composer + skeleton/lexical packs + 近重复校准 + 3,100 配额 v1 + offline 全配额 census（0 provider） | CPU |
| C | live 小批：高风险 120 + 全表面 240；验收标准（首次实现率≥90%、rewrite 后接受率≥98%、近重复拒绝≤10%） | 有界 provider receipt |
| D | bulk 3,100 + ≤100 reserve；调用规划 ~3,200 基线、硬 cap ≤6,400 | provider receipt（不授权 CUDA/train/eval） |
| E | learnability probe 14,400（Wave1 2,880 停损）→ B4 + judge audit + train admission | GPU receipt |
| — | T4 GPU-E gate（B4=8/8 等） | owner 单独 |

## 4. 需要 owner 拍板的决策点

1. **接受本规划 + 分阶段授权框架**（A→E 各阶段独立 gate）。
2. **adjudicator 贯穿策略**：T2 重评/T3 probe/T4/T5 是否全部 adjudicator_on=true（expert 立场：正式路径必须 on，否则 parity 不成立；成本：窄 slot 每 episode 多次 provider 调用，可用 cache 缓解；T4 训练 32,000 rollouts 的 adjudicator 成本需单独定价）。orchestrator 倾向：**T5 评测与 learnability probe 必须 on（契约要求），T4 训练侧 on/off 由 owner 按成本权衡，但须在 JRA 显式声明差异**——这是与 expert 的唯一分歧点，请 owner 定。
3. **阶段 A 的 provider 授权**：T2 pairs adjudicator 版重评（1,152 episodes × 窄 slot，预估 ~2,000-3,500 calls）是否现在批。
4. **"非平凡训练供给"定义**（≥8 或 train 计划 ≥30）。
5. **配额表 v1 采纳**（§2.1 + expert 表 3.2，parity 后一次性机械调整规则同批冻结）。
6. **事实冲突勘误清单**（见 §5）随阶段 A 一并 additive 落档。

## 5. 事实冲突/勘误清单（expert §1.6 + orchestrator 复核）

1. receipt `adjudicator_on=true` ↔ executor `_NoHitChecker()+adjudicator=None`。
2. receipt "judge parity field-by-field" ↔ `_NoHitChecker`。
3. T2 evidence summary 的 `cuda=false/k8_executed=false/status=NOT_EXECUTED` 与同目录 1,152 条结果并存（execution receipt vs analysis summary 未拆开）。
4. `phase6/artifacts/plan030_p5_t3a_fwr_probe_v1` 路径不存在（实际 `plan030_p5_t3a_fwr_feasibility_evidence`）。
5. verifier frozen 文件实际路径 `phase2/verifier_config/nli_hypotheses.frozen_v2.yaml`。
6. board "Finish 不是模型不会、像构造问题"的早期解释：ABQ/pur 实为 judge 伪死池，LRQ 兼有真实 state 失败（42/96 complete）——additive 更正。
7. board "碰撞是 pilot 独有"更正在先；本规划再补：T2 band 结论需标注判定链口径。

## 6. 我的独立调查证据位置（可复现）

- 重算脚本/产物：`/tmp/p5t2_pairs/recompute2.py`、`recomputed_rows.jsonl`（1,152 条真 NLI 链 strict/disc 重算）
- T2 atomic pairs：`/tmp/p5t2_pairs/pairs/`（1,152 个，从 GPU 主机拉回）
- orchestrator 草案：`/tmp/t3b_plan_draft_orchestrator.md`
- expert 报告：`/tmp/expert_t3b_planning/FINAL_PLAN.md`

## 7. Owner 决策记录（2026-08-09，additive）

1. **adjudicator 贯穿策略**：LLM adjudicator（deepseek-v4-flash）**全程开启**——T2 pairs 重评、T3 learnability probe、T4 训练、T5 评测统一用 hybrid 链（真 NLI + adjudicator）。采纳 expert JRA 立场；分层机制下本地 NLI 命中（阈值>0 且非 force-review）或关键词 fallback 命中的假设不调 LLM，费用可控。唯一例外项 P-02（local hit 也需 adjudicator 确认，设计如此）在 JRA 中显式记录。
2. **执行节奏**：**小步走**。阶段 A（JRA + T2 pairs 重评）→ 结果给 owner → 阶段 B（offline census）→ … 每阶段独立 gate。
3. **T2 判定链勘误**：additive 落档（事实冲突清单 §5），不动任何冻结产物。
4. **"非平凡训练供给"操作化**：SFT 供给 ≥8 或 T3b train 计划供给 ≥30（orchestrator 按 D-P5-8 授权定，待分区冻结时显式冻结）。
