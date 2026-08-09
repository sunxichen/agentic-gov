# P5-T3b 阶段 B — OpeningPlan 引擎（w2_plan）交付报告

> 2026-08-09 · lane：P5-T3b 阶段 B（OpeningPlan）· 分支 `p5-t3b-plan`（worktree）
> 状态：**全配额离线物化闭合（3,200 plans，0 provider calls）**；未 commit、未 push。

## 1. 实现摘要

按绑定契约 `phase6/handoff/p5_t3b_opening_spec.md` v0.1 实现确定性 OpeningPlan
引擎（expert §4 两阶段架构的阶段 A）。**零 provider / 零 CUDA / 零训练 / 零评测**：
全部工作在 CPU 上完成，`provider_calls=0`。

新增文件（均为新模块，未改任何既有文件）：

| 文件 | 职责 |
|---|---|
| `phase6/plan030_p5_t3b_opening.py` | OpeningPlan 引擎：schema、轴词库、skeleton 池、composer、trigger 分配器、物化器、离线构造搜索、census、CLI |
| `phase6/plan030_p5_t3b_near_dup.py` | 近重复门：归一化、3-gram Jaccard、冻结句向量快照、语义签名、门规则、T3a 校准器、冻结阈值 |
| `phase6/plan030_p5_t3b_quota_validator.py` | 配额校验器（fail-closed，变异敏感） |
| `phase6/data/plan030_p5_t3b_opening_design_v1/` | 设计产物：`skeleton_pools.json`、`lexical_packs.json`、`plans.jsonl`、`membership.jsonl`、`quota_census.json`、`t3a_denylist.json`、`near_dup_calibration.json`、`impersonation_skeletons.json`、`vector_snapshot.json` |
| `tests/unit/test_plan030_p5_t3b_{opening,near_dup,quota_validator}.py` | 52 个新测试 |

产物全部自哈希（`quota_census.json.outputs`），重跑逐字节一致（Rule 7 确定性）。

## 2. OpeningPlan schema（每 target 一条，零调用物化）

`OpeningPlan` 冻结字段：`plan_id / task_type / terminal / cell / difficulty_level /
split / trigger / skeleton_id / lexical_pack_id / speech_act / discourse_order /
slot_reveal / slot_omit / slot_late_reveal / reference_form / register / urgency /
impersonation(relation·behavior·auth_stance·id_presence) / evidence_channel /
required_facts / forbidden_facts / golden_route / entity_topology / family_id /
usage_index`，构造后附 `task_id` 与 `opening_text`。

- 语义轴：speech_act（direct_handle / ask_procedure / query_status / request_human）
  × discourse_order（business_first / relation_first / reason_first /
  materials_first，relation_first 仅 identity 格）× register（L1/L2：
  formal/colloquial；L3：dialect/typo/colloquial_vague）。
- evidence_channel：L1_tool_route / L2_clarification / L3_low_clarity；
  identity 格：L1_impersonation_id_in_opening / L2_impersonation_clarification /
  L3_impersonation_low_clarity。
- family_id 按 spec §3 语义派生：`sha256(task_type + terminal + trigger +
  golden_route + evidence_channel + discourse_skeleton + entity_topology)`；
  金额/日期/姓名等数值槽**不进入**哈希（测试断言改名不产生新 family）。

## 3. Skeleton / lexical pack 架构与池规模

- **skeleton = 语义构造**，非表面措辞。近重复门的 cosine 度量对词序不敏感（词袋），
  因此 skeleton 必须靠**内容词汇**区分：非 identity 格每个 skeleton 携带唯一
  (content, detail) 内容子句对（content 池 12 × detail 池 12，按 (speech, register)
  偏移保证 (content, detail) 全局唯一）；identity 格携带 (behavior, auth_stance,
  reason, 两段式 detail) 词汇。称呼/礼貌词/kinship/同义词不做 skeleton 区分维度。
- 池规模：**1,528 个唯一 skeleton**（train 271 / dev 157 / holdout 1,000 /
  reserve 100，跨 split 不相交）。
- 使用上限：train ≤7/skeleton/cell（5%/cell）、dev ≤2（8%/cell）、holdout =1
  （family-unique holdout）、reserve =1；census 逐行断言 `usage ≤ cap`。
- 词包：train/dev/holdout/reserve 四套 **两两不相交** 的 lexical pack
  （greetings/softeners/closers/urgent_markers/colloquial_markers），
  `assert_pack_disjointness()` 硬断言。

## 4. ABQ FWR impersonation composer（专项）

6 个正交轴替换 T3a 的 2 条罐头模板：

- relation（12：父/母/配偶/子女/兄弟姐妹/同事/雇主/朋友/房东/邻居…）
- behavior（6：代查/代办/替提交/借用身份冒充/本人不便到场/直接用资料）
- authorization stance（4：明确无授权/口头同意/声称有授权但无证明/完全不提）
- evidence channel（L1 明示第三方 ID / L2 明示代办但 ID 待问 / L3 低清晰或晚揭示）
- discourse order（4）
- lexical（书面/口语/方言/错别字，pack 按 split 隔离）

**验证结果**（`impersonation_skeletons.json`）：12 条 skeleton 全部离线
build_task + validity gate + golden chain 通过；36 个反向 mutation 实验
**全部被拒**：

- 删 `delegated_or_impersonating` → `IMPERSONATION_GHOST`（validity 拒）；
- 改 `third_party_id` 为本人 → golden chain 不再蕴含 `verify_identity→
  IDENTITY_MISMATCH`（`golden_chain_changed` + `evidence_channel_changed`）；
- 移除第三方主语 + ID → `IMPERSONATION_GHOST` + difficulty `EVIDENCE_MISSING`。

难度语义严格绑定：L2 的 `materials_first` 骨架把"资料"表述为无值声明
（"他的证件材料都在我这边"），绝不在开场泄露第三方 ID（泄露即被
`LEVEL_OVERDECLARED` 拒绝——构造搜索中实测并修复）。

## 5. 近重复门校准与冻结阈值

四重检查（`plan030_p5_t3b_near_dup.py`）：① cell×level 内 exact raw dup=0；
② normalized dup cap（同 skeleton 按使用上限，跨 skeleton 拒绝）；③ 归一化字符
3-gram Jaccard；④ 冻结句向量 cosine（blake2b 哈希 TF-IDF 字符 1-3 gram 向量空间，
IDF 由校准语料 344 条文本固定，`vector_snapshot.json` 随报告冻结；
**lane 环境无 torch/transformers**，此为确定性的 CPU 替代快照——见遗留事项）；
⑤ 语义签名（speech_act+discourse_order+slot_layout+trigger+register+behavior+
auth+content）。

**校准**（`near_dup_calibration.json`，在 T3a 144 条上跑）：已知 6 组模板化
全部抓住——5 组归一化 max-pair = 1.000（reject 规则），abq×Esc L2 = 0.8607
（review 带内，同帧对按 review 规则拒）。误杀扫描：跨 0.90 且 raw≤0.8 的 11 对
全部为同骨架模板对（仅 id/金额/合同号槽位不同），**无误杀**。

**冻结阈值**（随本报告冻结，改动需重跑校准并替换证据）：

| 规则 | 阈值 |
|---|---|
| cell×level 内跨 skeleton reject（max(jaccard, cosine)） | > 0.90 |
| review 带（记录 + 同帧规则拒：同 speech/discourse/register/content/behavior/auth） | (0.82, 0.90] |
| holdout ↔ train/dev 最大相似度 | > 0.85 拒 |
| normalized dup cap | train 7 / dev 2 / holdout 1 / reserve 1 |

T3a denylist：144 条 pilot opening 归一化后 117 个唯一 skeleton 全量入
`t3a_denylist.json`；3,200 条构造逐条断言归一化形式不碰撞。

## 6. 配额闭合表（3,100 + 100 reserve）

| split | 配额 | 物化 | 门 |
|---|---|---|---|
| train | 1,800（150/cell） | 1,800 | 全过 |
| dev | 300（25/cell） | 300 | 全过 |
| holdout | 1,000（Esc 50×4 / FWR 100×4 / Finish 100×4） | 1,000 | 全过，family 唯一 |
| reserve | ≤100（8/cell + FWR 4×+1） | 100 | 全过，`reserve_not_in_any_split=true` |
| **合计** | **3,100 + 100** | **3,200** | **CENSUS_PASS** |

- 每 plan 离线过 `evaluate_task`（VALID）+ `assert_difficulty_semantics` +
  golden chain + near-dup 门；构造搜索 avg 1.16 tries / max 7（40 上限内）。
- 配额校验器对 membership 变异 fail-closed：level 换位（cell 总量不变仍拒）、
  reserve 泄漏进 split、cell 迁移、缺 reserve 标记、reserve>100、holdout 进
  gradient——全部 `QuotaDriftError`（单测覆盖）。
- trigger 分配（holdout 镜像 final-plan §2.4 推荐组成，含一次 orchestrator
  裁决修复）：**pur×Esc holdout 不再使用 frozen**（train 该 trigger 供给 = 0，
  属 D-P5-8 0-supply 可预见死 trigger，不得强塞 gated cell 的 holdout）；
  其组成 = buyer_mismatch 33（L2 17 + L3 16）+ manual 17（L1 17），配额 v1 的
  17/17/16 与 cell 总量 50 不变。abq×FWR 为 `single_trigger_cell`（identity
  100%）。
- **manual 语义耦合（构造级）**：manual（user_requests_manual）trigger 的 plan
  一律分配 request_human skeleton——用户要求人工/柜台办理、开场即明示（L1
  evidence in opening）；为此 pur×Esc 域 manual L1 构造池扩到 17 个唯一
  skeleton（request_human × 2 register × 16 content，cap 1 每条），train
  manual L1 45 条复用不受影响。census 断言 `manual_coupling`：365 条 manual
  plan 全部 speech_act=request_human，非 manual 全部不是。
- **train 供给（断言而非声称）**：census 新增 `trigger_supply` 断言——每个
  holdout 使用 trigger 的 train plan 数 ≥30（全量材料化后逐 cell×trigger 统计，
  防回归）；当前 `min_train_supply = 30`（其余 7 个非 Finish cell 全部 ≥30：
  abq×Esc 75/75、lrq×Esc 50×3、lrq×FWR 40/110、pur×FWR 40/30/80、
  rent×Esc 60/50/40、rent×FWR 40/110、abq×FWR 150）。
- D-P5-8 断言：holdout 每 (cell, trigger) n≥8、非单 trigger 格份额 ≤70%（census
  内逐格断言）。

## 7. 质量口径

- `ruff check`（新增文件 + 全仓）：**All checks passed**。
- `mypy --strict src tests/unit`：新增文件 0 错误（剩余 19 条为仓库既有
  yaml/transformers stub 错误，与本次无关）。
- `pytest tests/unit`：**1367 passed, 8 skipped**（新增 52 测试；无新增 fail；
  含 ruff 质量门测试 26 passed）。

## 8. 遗留事项（orchestrator 决策点）

1. **句向量实现说明**：lane 环境无 torch/transformers（NLI 模型快照也不在
   worktree 的 `models/`），第④重检查采用**冻结的哈希 TF-IDF 字符向量快照**
   （确定性、CPU、IDF 由校准语料固定）替代 transformer 句向量。校准证据表明该
   快照在 T3a 144 上分离度足够（6 组全抓、无误杀）。如后续环境可提供 transformer
   快照，可在不改门接口的前提下替换 embedder 并重跑校准。
2. ~~pur×Esc holdout trigger amend~~ → **已按 orchestrator 裁决修复**：holdout
   去掉 0-supply 的 frozen，改为 buyer_mismatch 33 / manual 17；manual L1 构造
   池扩至 17 个唯一 request_human skeleton；train 供给 ≥30 已从声称改为 census
   断言（`trigger_supply`）。
3. **reserve 定向规则**：reserve 100 按 train 配比镜像（FWR 格 +1），失败替换
   时按 §3.4 机械规则定向；reserve 未入 split 前无 membership（已断言）。
4. **live 阶段（阶段 C/D）**：本 lane 只交付 plan 与离线 gate；provider 一次
   受约束 realization、rewrite≤2、近重复复检等属后续授权范围。
