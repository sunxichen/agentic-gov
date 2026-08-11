# P5-T3b W11 pur×Esc L1 trigger 修复报告（P5_T3B_W11_PURFIX）

> 2026-08-11 · worker：P5_T3B_W11_PURFIX
> 状态：**P5_T3B_W11_DONE**（70 条替换完成 + 全部校验通过；**未 commit**，供 orchestrator 亲验）
> 预算：95 calls（D receipt 累计 8,261 → 8,356/10,500，剩余 2,144）；0 error 行；probe receipt 未触碰

---

## 1. 根因（orchestrator 亲验，本报告复述）

B4 learnability probe Wave1（2,880 episodes）初判 7/8 FAIL，唯一缺口 `withdrawal_for_purchase×Escalate`（0 learnable）。
根因：pur×Esc L1 的 10 条 wave1 任务全是 manual trigger（DC-23）——`TRIGGER_TOTALS` 中 pur×Esc train = buyer_mismatch 100 + manual 50，
`TRIGGER_LEVELS` 中 buyer_mismatch 仅 {L2,L3}、manual 仅 {L1,L3} → L1 配额 45 全落 manual；DC-23 的 SFT 训练供给 0 行 → 不可学。

**本次修复**：pur×Esc L1 全量换 trigger manual → frozen（DC-03+BD-C3，T2 pilot 实证可学 10/12），
manual 仅保留 train L3 侧 5 条；dev/holdout 的 manual 移除。

---

## 2. 代码改动（orchestrator 亲验重点）

### 2.1 `phase6/plan030_p5_t3b_opening.py` — TRIGGER_TOTALS pur×Esc 三行（owner 批准 2026-08-11）

| (cell, split, trigger) | 旧 → 新 |
|---|---|
| train buyer_mismatch | 100（不变） |
| train manual | 50 → **5** |
| train frozen | 新增 **45** |
| dev buyer_mismatch | 17（不变） |
| dev manual | 8 → **0** |
| dev frozen | 新增 **8** |
| holdout buyer_mismatch | 33（不变） |
| holdout manual | 17 → **0** |
| holdout frozen | 新增 **17** |

同时更新 TRIGGER_TOTALS 上方注释（pur×Esc amendment 段），如实记录：
manual 从 dev/holdout 移除的语义（train 只供给 5 条，无法支撑 holdout 17 条 manual 的可学性，
避免 T5 评测被不可学 trigger 拖垮）；frozen 45/8/17 加入（T2 pilot 实证可学，全 L1）。

### 2.2 ⚠️ `allocate_trigger_levels` 作用域优先级覆盖（owner 2026-08-11 批准「选择 1：作用域分配对齐」）

**执行中发现并上报的偏差**：工作单声明的分配「train L1=45 frozen / L2=60 mismatch / L3=40 mismatch+5 manual」
与给定 TRIGGER_TOTALS 下 `allocate_trigger_levels` 的实际确定性回溯输出**不符**——通用排序
`(len(TRIGGER_LEVELS), -total)` 让 buyer_mismatch(100) 先于 manual(5) 被分配，先吃掉 L2=55/L3=45，
frozen 覆盖 L2 残余 5，manual 被挤到 L1 → 实际输出 L1=40 frozen+5 manual / L2=55 mismatch+5 frozen / L3=45 mismatch。
该输出违反校验门「pur×Esc train L1 45 条全 frozen（0 manual）」，且会把 5 条 manual 留在 L1（本次修复要消除的问题）。

**owner 裁决（2026-08-11）**：选择作用域分配对齐。实现：新增模块级
`_TRIGGER_ORDER_PRIORITY = {("withdrawal_for_purchase×Escalate", "train"): {"manual": -1}}`，
仅降低 pur×Esc train 的 manual 排序优先级；其余 35 个 (cell, split) 优先级恒为 0，行为与旧代码逐字节一致。

**钉住（owner 要求 1/2）**：新增 `tests/phase6/test_plan030_p5_t3b_opening.py`（6 项回归测试）：
- pur×Esc train / dev / holdout 分配精确钉住（L1=45 frozen、L2=60 mismatch、L3=40 mismatch+5 manual；dev 8/10/7；holdout 17/17/16）
- 其余 35 个 (cell, split) 分配**冻结快照逐字节钉住**（`_OTHER_ALLOCATIONS` 35 项）
- 覆盖作用域钉住（`_TRIGGER_ORDER_PRIORITY` 仅含 pur×Esc train 一个键）
- 通用不变量（36 对 (cell, split) 的 per-level 求和 == quota、per-trigger 求和 == TRIGGER_TOTALS）

**验证**：模拟 + 实测确认其余 35 个 (cell, split) 分配 0 变化；6/6 测试绿；ruff 干净；mypy 与基线一致（34 预存错误，无新增）。

---

## 3. Census 重新生成（`opening.py --census`，offline_test 模式，0 provider）

**触发分配结果（实测）**：

| split | 配额 (L1,L2,L3) | L1 | L2 | L3 |
|---|---|---|---|---|
| train | (45,60,45) | **frozen 45** | buyer_mismatch 60 | buyer_mismatch 40 + manual 5 |
| dev | (8,10,7) | **frozen 8** | buyer_mismatch 10 | buyer_mismatch 7 |
| holdout | (17,17,16) | **frozen 17** | buyer_mismatch 17 | buyer_mismatch 16 |

pur×Esc L1 plans（73 含 reserve 3）全部 `trigger=frozen`、`golden_route=DC-03/BD-C3:frozen`。
D-P5-8 全部满足：holdout frozen 17 的训练供给 45 ≥ 30；holdout 无 manual → manual train 5 无供给要求。

**design-dir 变更**（sha 前 16 位）：

| 文件 | 旧 | 新 | 说明 |
|---|---|---|---|
| plans.jsonl | `dbcb5fb670dbdee6` | `dbcb6e2b58968e18` | pur×Esc L1 73 行重生成 |
| membership.jsonl | `6e6f90d95bf24b5c` | `eabddf295d8b2f44` | 随 plans 重生成 |
| quota_census.json | `32f017798b1e7735` | `21064b919ba367f1` | 随 census 重生成 |
| skeleton_pools.json | `19a00e7cff14ef6f` | `6255d5175e83b30c` | 随 census 重生成 |
| vector_snapshot / lexical_packs / t3a_denylist / impersonation_skeletons / near_dup_calibration | — | **未触碰** | 与 git HEAD 逐字节一致 |

**⚠️ 预存不一致（非本次改动引入，需 orchestrator 知悉）**：当前 checkout 重跑 census 无法逐字节复现
07aaada 提交的 plans.jsonl——提交内 artifacts 本身不自洽（提交的 `quota_census.json` 记录的 plans.jsonl
sha `b83c90de…` 与本 checkout 代码输出一致，而提交的 `plans.jsonl` 文件 sha `dbcb5fb6…` 来自更早的 census）。
受影响范围（本次 census 实测，新旧 plans 行 diff）：**abq×FWR 133 行**（L1 116 + L2 12 + L3 5，为 07aaada
ghost-identity 修复后代码的正确输出）+ pur×Esc L3 46 行（trigger 顺序翻转：manual 5 条落到 L3 train 索引
0-4 而非 40-44，plans 行骨架/文本随之改变）+ pur×Esc L2 1 行（reserve 镜像 train 混合：1 frozen）。
**不影响 membership**：tasks.jsonl 其他 3,030 行逐字节未动（见 §5），wave1 已测的 L2/L3 任务数据继续有效。

---

## 4. Realization（live 真实 API，D receipt 门）

驱动：`scripts/p5_t3b_w11_purfix_realize.py`（`run_realization`，`mode=llm_required`，
`plan_ids` = 70 个 pur×Esc L1 主计划，train→dev→holdout 顺序，`reserve_fallback=True`，
receipt = `owner_d_provider_authorization_receipt.json`（sha `720c2010…`，cap 10,500 已 pin），
`provider_call_budget` = 剩余预算；模型 deepseek-v4-flash）。

| run | targets | calls | 结果 |
|---|---|---|---|
| stage_w11_purfix | 70 mains | 85 | 68 主接受 + 2 失败（t_036、h_014，codeword:missing ×3）+ 2 reserve 接受 |
| stage_w11_purfix_topup | t_036 + h_014 | 5 | t_036 **接受**（call 1）；h_014 再败 ×3 |
| stage_w11_purfix_topup2 | h_014 | 4 | h_014 再败 ×3（同 D 的 h_014 多轮恢复模式） |
| stage_w11_purfix_topup3 | h_014 | 1 | h_014 **接受**（call 1） |

**70/70 主计划全部接受**（train 45 / dev 8 / holdout 17）。reserve 接受仅作台账记录，不进入 membership。
预算：**95 calls**（D 累计 8,261 → 8,356/10,500，剩余 2,144）；0 error 行；probe receipt（14,400）未触碰。

重建校验：70 条新任务经 `_rebuild_base` + `_apply_realization` 字节级重建后，重跑
contract（单句 ≤120）/codeword/难度/validity/golden-chain 全链 **0 问题**（closure 脚本内置，见 §5）。

---

## 5. Closure：70 条替换（`scripts/p5_t3b_w11_purfix_closure.py`）

- `phase6/data/plan030_p5_t3b_members_v1/tasks.jsonl`：**恰好 70 行被替换**（train 45 / dev 8 / holdout 17），
  全部 trigger=frozen；其余 **3,030 行逐字节不变**（脚本断言 changed_positions == 70 个 pur×Esc L1 位置）。
- 任务内容：realized 开场白 + 新 frozen 计划（family/skeleton/lexical 均来自新 census plans 行；
  metadata `concept_primary=DC-03`、`boundary_tags=[{BD-C3, frozen}]`）。
- 新旧 task_id 对照：70 条中 48 条 task_id 不变，22 条 try 后缀变化（如
  `p5t3b_pur_esc_L1_t_000_00 → _01`、`h_014_00 → _01`），见下方明细。
- `membership_manifest.json`：**新 sha `1fe126ecfba0f7aa92b98522e60acf642b82e2f6f3562208213dfb213484f990`**
  （partition build 产出，见 §6）。
- 变更记录：tasks.jsonl 旧 sha `8fd822892520e0c7` → 新 sha `8fbc21c189503969`。

task_id 变更明细（22 条）：

```
p5t3b_pur_esc_L1_d_002_00 -> _002_03   p5t3b_pur_esc_L1_d_003_00 -> _003_02
p5t3b_pur_esc_L1_h_002_00 -> _002_01   h_006_00 -> _006_01   h_007_00 -> _007_01
h_010_00 -> _010_01   h_011_00 -> _011_01   h_013_00 -> _013_01
h_014_00 -> _014_01
t_000_00 -> _000_01   t_004_00 -> _004_01   t_006_00 -> _006_02
t_009_00 -> _009_02   t_011_00 -> _011_03   t_014_00 -> _014_01
t_016_00 -> _016_05   t_022_00 -> _022_01   t_023_00 -> _023_01
t_024_00 -> _024_01   t_033_00 -> _033_02   t_038_00 -> _038_01   t_039_00 -> _039_02
```

---

## 6. 校验（全部 fail-closed 通过）

| 校验 | 结果 |
|---|---|
| quota validator（`plan030_p5_t3b_quota_validator.py`，对 census membership.jsonl） | **PASS**：train 1,800 / dev 300 / holdout 1,000 / reserve 100，0 violations |
| partition 断言器（`partition.py build` + `verify`，对 tasks.jsonl） | **PASS**：status PASS，violations 0；verify 逐字节复现 PASS |
| G10 holdout 地板 | 全部满额：Esc 50（12 cell 中 Esc 类）× 各 50 / FWR 100 / Finish 100，0 below_floor |
| near-dup gate（frozen 校准策略，pur×Esc L1 全桶逐对 + 跨 split） | **0 violations**；holdout↔train/dev 最坏相似度 0.835 ≤ 0.85 |
| trigger 分布亲验 | **pur×Esc train L1 45 条全 frozen（0 manual）** ✓；dev 8 frozen / holdout 17 frozen |
| dp58（partition report） | pur×Esc holdout used_triggers {contract_buyer_mismatch:33, frozen_sealed_account:17}，单 trigger 份额 0.66 ≤ 0.7，min_n ≥ 8 ✓ |
| validity（partition report） | 3,100 条全部 valid，0 invalid |
| 回归测试 | `test_plan030_p5_t3b_opening.py` 6/6 + live 30/30 + partition 58/58 = **94 passed**；ruff 全绿；mypy 34 预存错误无新增 |

**⚠️ 预期失效（需 wave2 worker 处理）**：probe freeze（`baf923bc…`）pin 的是旧 tasks.jsonl 内容身份；
tasks.jsonl 变更后 `test_plan030_p5_t3b_probe.py` 的 3 项 freeze-pin 测试按设计 fail-closed
（`membership manifest content identity drifts from the freeze`）。按工作单分工，pur×Esc L1 小 wave 重测（80 episodes）
与 Wave2 全量的 probe freeze 重 pin 由另一 worker 负责；本任务未触碰 probe 模块。

---

## 7. 证据与文件清单

| 产物 | sha256（前 16 位） |
|---|---|
| `phase6/data/plan030_p5_t3b_members_v1/tasks.jsonl`（70 条替换） | `8fbc21c189503969`（旧 `8fd822892520e0c7`） |
| `phase6/data/plan030_p5_t3b_partition_v1/membership_manifest.json` | `1fe126ecfba0f7aa`（旧 `5f68335deaf31189`） |
| `phase6/data/plan030_p5_t3b_opening_design_v1/plans.jsonl` | `dbcb6e2b58968e18` |
| `runs/stage_w11_purfix{,_topup,_topup2,_topup3}/`（ledger/accepted/outcomes/summary） | 目录内 |
| `scripts/p5_t3b_w11_purfix_realize.py` / `_closure.py` | 新脚本 |
| `tests/phase6/test_plan030_p5_t3b_opening.py` | 新测试（6 项） |

**代码改动**：`phase6/plan030_p5_t3b_opening.py`（TRIGGER_TOTALS + `_TRIGGER_ORDER_PRIORITY` + 注释）；
其余为新增测试与脚本。未改 quota_v1.json、未动其他 cell 的 tasks、未动 probe 模块。

**未 commit**（按纪律，orchestrator 亲验后统一 commit）。
