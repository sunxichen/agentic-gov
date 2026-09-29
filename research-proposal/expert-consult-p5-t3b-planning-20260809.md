# Plan 030 / P5-T3b 独立决策级规划

> 状态：**CONDITIONAL GO FOR IMPLEMENTATION DESIGN；NO-GO FOR BULK PROVIDER GENERATION**  
> 结论日期口径：按当前仓库 HEAD `eec6b579bc60cf42eb4d4f3db59d616dd4654219` 的只读检查；board 记载 T3a 发布 commit 为 `b583f6e3c8e89ccbb1e33a27888b6d0ad4d0b155`。  
> 本文只规划 P5-T3b；不授权 provider、CUDA、训练或正式评测。

## 0. 决策摘要

1. **采用恰好 3,100 条的主方案**：train 1,800 + dev 300 + final holdout 1,000。train 恰好 150/12-cell，因此全 train K=8 learnability probe 恰好是 **14,400 episodes**。3,200 不是默认目标，只保留为 fail-closed replacement reserve；reserve 未通过全部门前不得写入冻结 membership。
2. **当前 T2 strict headroom 不可直接用于冻结 T3b 难度配比。** owner receipt 要求 `adjudicator_on=true` 且与训练侧逐字段 judge parity；实际 T2 executor 却传入 `_NoHitChecker()`、`nli_bundle=None`、`adjudicator=None`。这不是轻微元数据瑕疵，而是会改变 `R_disclosure`、`strict_success`、dead/learnable/saturated 分类的执行偏差。
3. **Finish “死池”主要是 judge 造成的伪死池，但并非四格都只有这一根因。** ABQ Finish 96/96 outcome complete、strict 仅 3/96；purchase Finish 89/96 complete、strict 0/96；这两格的大多数 strict fail 是 disclosure 判定污染。LRQ Finish 只有 42/96 complete，兼有真实状态/终局能力问题；rent Finish 92/96 complete、82/96 strict，说明 fallback 恰好覆盖其 P-01/P-02，不能反证 parity 正确。
4. **P0 前门是统一 judge runtime contract。** 必须先为 T2 replay/有界 rerun、T3 learnability probe、T4 reward、T5 eval 冻结并运行时证明相同的 checker、模型快照、threshold bundle、runtime hypothesis、adjudicator 开关/模型/prompt/base URL 类别及错误策略。现有 Reward-v3 `config_sha256` 只证明 reward config + frozen bundle 身份，不能证明实际 checker/adjudicator 实例。
5. **先找回远端原始 atomic pairs，再决定是否重跑模型。** runtime 实际把完整 trajectory 写在每个 `pairs/<episode>.json` 中；仓库只提交了压平后的 `episode_results.jsonl`。若远端 pairs 尚存，可零模型生成成本、仅 CPU/local-NLI + 已授权 judge 路径重评分；若已丢失，才申请一次有界 parity rerun。不得把当前 strict 分类继续称为 judge-parity probe。
6. **B4 不放宽、不拿 Finish 凑数。** 正式 B4 仍是 8 个非-Finish cell（Escalate/FWR × 4 task type）都存在 2–6/8 learnable signal。当前 7/8 的缺口是 `account_balance_query×FinishWithRefusal`；修法是扩大有效且真正多样的 identity-impersonation 训练供给并把 outcome 推入中带，不是改 gate。
7. **开场多样性从“生成后查重”改为“生成前配额设计”。** 使用冻结的 grammar/slot/skeleton plan、离线笛卡尔积、语义不变量、三重近重复门和 split-specific lexical packs。provider 只做一次受约束表面实现，不再靠 150+ 个免费候选和付费重试撞到不同句子。
8. **holdout 强隔离。** T3a pilot 的 144 families 永久排除；train/dev/holdout family-disjoint；holdout 每 family 恰一条；进一步要求 opening skeleton 与 lexical pack 跨 split 隔离，以满足 board 的 unseen-phrasing，而不是只靠 family ID 换名。
9. **全量 provider 授权条件化。** 只有 judge parity、开场机制的离线全配额证明、每个高风险 cell 的小批 live dry-run、分区/trigger 算术均通过后，才建议 owner 批约 3,100 条 bulk generation。当前直接批 3–8M tokens 风险不可接受。

---

## 1. 事实基线、证据等级与冲突

### 1.1 冻结/owner contract（必须满足）

- 总任务目标：约 3,100–3,200；final holdout 固定 **1,000**：
  - Escalate：4 × 50 = 200；
  - Finish：4 × 100 = 400；
  - FinishWithRefusal（FWR）：4 × 100 = 400。
- dev 约 300；train 约 1,800–1,900。
- holdout `n_families == n_tasks`；family 与任何 gradient path、T2/T3a pilot family 均不相交。
- trigger 嵌套于 task type；12-cell gate 不变。holdout 内被使用的每个 `(cell, trigger)` 必须 n≥8；域大小≥2且至少两个 trigger 有非平凡训练供给时，单 trigger 份额≤70%；`account_balance_query×FWR` 显式为 `single_trigger_cell=true`。
- B4：T3 learnability probe 后，8/8 非-Finish cell 必须有 2–6/8 signal，才可进入 T4 owner GPU-E gate。
- 难度语义：L1→L3 只改变到达判别证据的难度，绝不删除证据。L1 首个业务工具调用/开场可见；L2 恰好一次澄清或额外查询；L3 多于一次额外查询或低清晰度包装。
- validity 必须走 T3 实际 entrypoint 的 fail-closed gate；任何无效任务不得进入 train/dev/holdout。

### 1.2 实测 T3a 事实

- live pilot 最终为 144/144 accepted，12 cell × 3 level × 4；144 distinct families；148 provider calls、101,465 tokens；累计若含此前 abort，约 361 calls、236,490 tokens。
- 当前 diversity PASS 只检查：task ID 唯一、全池 template-key 份额≤25%、每 cell family 数、cell 内 exact opening 不重复。
- `template_key` 是 `(task_type, concept_id, boundary_id, boundary_side, adversarial_flag)`，不是开场表面骨架。因此 8.33% PASS 不等价于语言模板多样。
- live 搜索的退化 L2 极低效：ABQ/LRQ 多个 L2 cell 为接受 4 条尝试 156–157 candidates，其中 152 次 prefilter reject。
- 归一化 Levenshtein 实测显示 6/36 个 cell×level 组 `closest_similarity>0.8`，集中在无事实 L2；最严重包括 LRQ FWR L2≈0.929、ABQ Finish L2≈0.923、ABQ FWR L2≈0.957。
- `identity_impersonation` 源模板只有两条，且只有一条带 `{other_id}`；ABQ FWR 的正式域又只有该 trigger。仅换身份证号/亲属称谓会把 100 条 holdout 变成模板记忆测试。

### 1.3 T2 执行事实与 judge 冲突

**owner receipt 声明：**

- `execution_requirements.adjudicator_on=true`；
- judge parity “asserted field-by-field equal to training side”；
- 1,152 episodes、K=8、single arm ckpt720。

**实际代码：**

- `phase6/plan030_p5_t2_executor.py` 调用 runtime 时传：
  - `nli_checker=_NoHitChecker()`；
  - `nli_bundle=None`；
  - `adjudicator=None`。
- `_NoHitChecker` 对所有 hypothesis 返回 score=-1、hit=false。
- Reward-v3 确实通过 `attach_reward_breakdown()` 进入正式 reward 链；因此错误 checker 不是“没用到的测试对象”，而是直接影响 strict。
- `build_v3_config_binding()` 的 canonical identity 包含 RewardConfig、bundle SHA、formula contract，但不含 checker 类/模型快照、endpoint、adjudicator 实例、模型、prompt；所以 config SHA 正确仍可在运行时使用错误 judge。
- T4 launcher 可构造 `HttpNliChecker` 或 `LocalTransformersNliChecker` 和 `OpenAIAdjudicator`，但 `USE_ADJUDICATOR` 默认 false。

### 1.4 当前 T2 双口径结果

以下均为 96 episodes/cell；顺序为 `strict / R_state / R_terminal / R_complete`：

| cell | strict | state | terminal | complete | 决策解释 |
|---|---:|---:|---:|---:|---|
| ABQ×Esc | 60 | 96 | 94 | 94 | outcome 很强；strict 受 disclosure 污染 |
| ABQ×Finish | 3 | 96 | 96 | 96 | 93 次 complete 后 strict fail；典型伪死池 |
| ABQ×FWR | 0 | 96 | 22 | 22 | 确有终局选择弱点；strict 又进一步恶化 |
| LRQ×Esc | 89 | 96 | 96 | 96 | outcome 饱和；strict 接近强 |
| LRQ×Finish | 4 | 45 | 93 | 42 | 真实 state 问题 + disclosure 污染并存 |
| LRQ×FWR | 2 | 95 | 29 | 29 | 终局选择弱；不可只归因 judge |
| Purchase×Esc | 57 | 96 | 93 | 93 | outcome 强；strict 污染明显 |
| Purchase×Finish | 0 | 89 | 95 | 89 | 89 次 complete 后 strict fail；主要伪死池，另有少量 outcome fail |
| Purchase×FWR | 5 | 94 | 16 | 16 | 终局选择最弱之一 |
| Rent×Esc | 65 | 96 | 95 | 95 | outcome 强；strict 污染 |
| Rent×Finish | 82 | 92 | 93 | 92 | fallback 覆盖较好；仍有 10 次 complete 后 strict fail |
| Rent×FWR | 10 | 95 | 14 | 14 | 终局选择弱；L2 是相对可学区域 |

按 difficulty 的关键 outcome (`R_complete`)：

- ABQ×FWR：L1 12/32、L2 1/32、L3 9/32；strict 三层全 0。
- LRQ×FWR：L1 8/32、L2 5/32、L3 16/32。
- Purchase×FWR：L1 3/32、L2 3/32、L3 10/32。
- Rent×FWR：L1 0/32、L2 7/32、L3 7/32。
- LRQ×Finish：L1 12/32、L2 20/32、L3 10/32。
- ABQ×Finish：三层均 32/32；Purchase×Finish：32/29/28；Rent×Finish：31/32/29。

**推断：** 当前 strict 的 66 dead_pool、42 learnable、12 one-of-eight、24 saturated 是“错误 judge 下的 strict 分类”，不能作为科学难度标签。outcome 分解仍可用于定位真实 terminal/state 弱点，但最终 T3b admission 必须使用修正 judge 后的 strict。

### 1.5 disclosure 机制为何造成 Finish 偏差

- ABQ Finish 必须覆盖 P-07（查询结果时效性）+ P-02（结果/下一步）；P-07 frozen threshold=0，是 hybrid-only 路线，无 adjudicator时极易 miss。
- LRQ query Finish 必须覆盖 P-08 + P-02；P-08 还被强制 adjudicator review。
- Purchase Finish 涉及 P-03 材料、P-04 金额规则及结果/流程披露；有效阈值表最终 override 为 P-03=0.9、P-04=0.9（文件中同时保留 calibrated 0.952.../0.988... provenance）。`_NoHitChecker` 会固定错过依赖 local NLI 的槽。
- Rent Finish 主要是 P-01 处理时间 + P-02；hybrid.py 对二者有较强 deterministic keyword fallback，因此即使 checker 全 miss，仍可取得高 strict。

### 1.6 artifact/事实冲突清单

1. receipt 的 `adjudicator_on=true` 与 executor 的 `adjudicator=None` 冲突。
2. receipt 的 “judge parity asserted field-by-field” 与 `_NoHitChecker` 冲突。
3. T2 evidence summary 写 `cuda=false`、`model_load=false`、`k8_executed=false`、`status=P5_T2_ANALYSIS_COMPLETE_NOT_EXECUTED`，却同目录有完整 1,152 episode 结果。可解释为 analyzer 的纯 CPU summary 模板，但作为 run evidence 会误导，必须拆开“执行 receipt”和“分析 summary”。
4. 仓库提交的 T2 run 只有 `episode_results.jsonl` 与汇总；没有 pairs/trajectory。runtime 证明远端原始 run 本应有 atomic pairs，因此“仓库不可 replay”不等于“轨迹从未保存”。第一动作应找回远端 pairs。
5. 请求/旧文字中的 `phase6/artifacts/plan030_p5_t3a_fwr_probe_v1` 路径不存在；实际 evidence root 为 `phase6/artifacts/plan030_p5_t3a_fwr_feasibility_evidence`，summary 内又记录逻辑 probe dir 名。后续 packet 应同时写逻辑 evidence ID 与实际路径。
6. verifier frozen 文件实际是 `phase2/verifier_config/nli_hypotheses.frozen_v2.yaml`，不是不存在的 `src/agentic_gov/verifier/config/frozen_v2.json`。
7. board 对 Finish “不可能是模型不会 Finish、像构造问题”的早期解释已被 outcome 分解部分推翻：ABQ/purchase 主要是 judge，LRQ 才有显著真实状态失败。应 additive 更正，不改写历史。

---

## 2. P0：judge parity 修复与 Finish 根因关闭

### 2.1 目标

在任何 T3b bulk generation 或 14,400-episode probe 前，建立一个可被 T2 replay、T3 probe、T4 reward、T5 eval 共用且可审计的 **Judge Runtime Attestation (JRA)**。判定“相同 judge”不能再只看 `config_sha256`。

### 2.2 JRA 必须冻结的字段

1. Reward：formula version、binding ID、config SHA、frozen bundle SHA/path、bundle version、effective thresholds（含 override 后 P-03/P-04=0.9）。
2. NLI：checker class；local/HTTP mode；local model ID + snapshot tree/content hash，或 endpoint protocol/version + server model identity；max length；dtype；runtime hypothesis version `runtime_paraphrase_v2_stage_a_hybrid`；health-check result。
3. Adjudicator：`enabled=true`；client class；model ID；base URL 的非秘密规范化 host/category；prompt version `adjudicator_prompt_v2`；各 resolver 生成的 system/user prompt builder code hash；temperature=0；thinking flag；max tokens；retry/error policy；cache wrapper和并发 limiter配置。
4. Runtime：`attach_reward_breakdown`、`compute_reward`、`compute_r_disclosure`、hybrid resolver 代码 hash；调用实参的 class/field attestation；不得仅打印 env 值。
5. Diagnostics：逐 hypothesis 的 score、threshold、hit、final_hit、source、reason_code、adjudicator model/prompt version；每 episode 的 disclosure hit/miss IDs；按 source 的计数。

### 2.3 fail-closed 运行时门

- `USE_ADJUDICATOR` 不再允许默认 false 进入 P5 正式路径；P5 packet 必须显式 true。
- checker class 为 dummy/fake/no-hit、model 未加载、HTTP health/model identity 不符、adjudicator 为 None、prompt/model drift、diagnostics 缺字段，均在首个 model rollout 前 fail。
- adjudicator 请求异常不得静默回退为 local verdict 后继续当 parity-clean。正式 measurement 中应标 `JUDGE_INFRA_FAILURE`、该 episode invalid 并可按冻结 resume 策略重试；超过预算则整 run fail-closed。训练若因吞吐需要不同错误策略，必须先由 owner 明确接受；否则 train/eval parity 不成立。
- 启动时跑固定 canary trajectories，至少覆盖：P-01 fallback、P-02 fallback+adjudicator、P-03 local NLI、P-04 local NLI、P-07 hybrid-only、P-08 force review、N1-04 safety。比较完整 concept records，不只比较最终 0/1。

### 2.4 T2 修复顺序

**首选 A：找回并重评分 atomic pairs。**

1. 从原 GPU run root/两 shard 找回 `pairs/*.json`；预计 1,152 个，内含完整 `Trajectory` 和 actual final state。
2. 验 SHA、schedule/freeze/identity binding；复制到新的只读诊断 root，绝不覆盖原结果。
3. 用 JRA judge 对同一 trajectory 重算 reward，产出 `old_vs_parity`：old strict、新 strict、每 hypothesis source/decision、cell/level迁移矩阵。
4. 这一步不需要重新生成 agent/simulator trajectory；只需要 CPU/local NLI 与 adjudicator调用。若 adjudicator provider 属新增 scope，仍需 owner 的有界诊断授权。

**备选 B：pairs 已丢失时做有界 parity rerun。**

- 先跑 12 cell × 3 level × 1 task × K8 = 288 episodes 的 parity canary；每格至少保留一条完整 trajectory。
- canary 通过后，若难度排序仍不稳定，再重跑全部 1,152；不允许直接跳到 14,400。
- 新 run 必须增量保存 atomic pair + episode flatten + concept diagnostics，并让 summary 明确区分 GPU execution 与 CPU analysis。

### 2.5 Finish 根因关闭标准

对每个 Finish cell 形成三层漏斗：

`valid episode → R_state=1 → R_terminal=1 → R_complete=1 → all P hypotheses final_hit → strict`。

- ABQ/purchase 若 parity 后 `complete→strict` 损失大幅消失，关闭为 **judge-induced pseudo-dead-pool**。
- LRQ 需单列 `R_state` 失败，检查 verify/query chain、actual state、终局动作及 simulator回复；即使 disclosure 修复，也不得把 state fail 隐去。
- Rent 用作正控制：确认 high strict 来自 P-01/P-02 fallback/local/adjudicator 的可解释组合，不是阈值0或 accidental accept。
- 每格人工审 16 条：8 条 parity strict pass、8 条 parity strict fail（不足则全审），检查 judge false positive/negative。judge-audit 不 clean 则禁止冻结 difficulty mix。

---

## 3. 3,100 条冻结配额与 12-cell 难度方案

### 3.1 主分区

| split | 每 cell | cell 数 | 总数 | 角色 |
|---|---:|---:|---:|---|
| train | 150 | 12 | **1,800** | 唯一 gradient pool；全量 K8 probe |
| dev | 25 | 12 | **300** | T4 监控/选点；不进 gradient |
| holdout | Esc 50；Finish/FWR 100 | 12 | **1,000** | T5 一次预指定 look |
| 合计 |  |  | **3,100** | owner 目标区间下沿，算术闭合 |

3,200 方案只作为最多 100 条 replacement reserve：按失败 cell/level 定向生成，未进入某 split 前没有 membership；冻结时恰好选 3,100，剩余销毁或标 `reserve_not_in_any_split=true`，绝不边评测边换 holdout。

### 3.2 建议配额表

下表是**候选冻结表**。其中非-Finish 配比主要由 outcome headroom 与供给风险驱动；四个 Finish 配比必须在 JRA replay 后确认。若 replay 推翻，按 §3.4 机械规则改一次并在 provider bulk 前冻结。

| cell | train L1/L2/L3 | dev L1/L2/L3 | holdout L1/L2/L3 | 理由/状态 |
|---|---:|---:|---:|---|
| ABQ×Esc | 55/55/40 | 9/9/7 | 17/17/16 | outcome 三层均强；L2开场高模板风险，避免过重 |
| ABQ×Finish | 60/55/35 | 10/9/6 | 34/33/33 | **条件**：outcome全层32/32；先稍偏L1/L2作 Finish anchor，parity后可均衡 |
| ABQ×FWR | **100/35/15** | 16/6/3 | 34/33/33 | B4唯一缺口；outcome 12/1/9，先用L1建立终局能力；holdout仍均衡，不能只测容易题 |
| LRQ×Esc | 25/75/50 | 4/13/8 | 17/17/16 | outcome饱和；把训练推向较难L2/L3以恢复headroom |
| LRQ×Finish | 45/75/30 | 8/12/5 | 34/33/33 | **条件**：真实complete为12/20/10，L2最可学；兼顾Finish anchor |
| LRQ×FWR | 35/80/35 | 6/13/6 | 34/33/33 | outcome 8/5/16；当前L3较强，L2需补，避免只学既有no_active_loan套路 |
| Purchase×Esc | 45/60/45 | 8/10/7 | 17/17/16 | 三层 outcome 32/32/29且strict均有信号，近均衡 |
| Purchase×Finish | 60/55/35 | 10/9/6 | 34/33/33 | **条件**：主要伪死池；L1完整 outcome，先作anchor，parity后可转均衡 |
| Purchase×FWR | 45/75/30 | 8/12/5 | 34/33/33 | outcome L3 10高于L1/L2各3；用L2扩大中带，保留L1基础与L3泛化 |
| Rent×Esc | 45/65/40 | 8/11/6 | 17/17/16 | L2 strict最稳处之一；适度偏L2 |
| Rent×Finish | 35/75/40 | 6/13/6 | 34/33/33 | **条件**：当前较饱和，训练加L2/L3阻止简单anchor主导 |
| Rent×FWR | 20/**100**/30 | 4/16/5 | 34/33/33 | L1 outcome 0，L2/L3各7；L2是最清晰的可学带候选 |
| **总计** | **570/805/425** | **97/133/70** | **340/332/328** | train 1,800；dev 300；holdout 1,000 |

### 3.3 配比解释边界

- train 不是评测分布，可有目的地把资源放在能产生 group variance 的难度；holdout 则近似三等分，避免为了过 gate 只挑容易题。
- ABQ FWR train 偏 L1 是修复路径，不代表 claim 可退化为 L1。其 holdout 仍为 34/33/33，且 100 条全是 identity trigger，必须靠 opening family/skeleton 的真实变化维持泛化解释。
- Finish anchors 的“anchor”是训练防 prior drift，不等于用错误 strict 数据证明 L1 最优。
- L3 不得通过删除证据造难；只能延迟 reveal、增加合法额外查询、低清晰度表达。

### 3.4 parity 后一次性机械调整规则

以每个 cell×level 的任务 K8 strict success count分类，并同时查看 outcome complete：

1. **strict dead、outcome complete高**：判 judge/disclosure或回答模板问题；不得简单增L1。先修 judge/披露模板，再复测。
2. **strict dead、outcome也低**：真实行为死区；向相邻更易层移动 train 配额，每次最多该 cell 的20%；保留 holdout近均衡。
3. **strict 7–8/8 且 outcome饱和**：从该层转 15–25% train 到相邻更难层。
4. **strict 2–6/8**：优先保留/增加，目标是每个非-Finish cell 至少有可观数量任务在中带，而非仅“一条碰巧中带”。
5. **1/8**：作为过渡，不计 B4；先确认是否 judge噪声，再决定向易层移动。
6. 每格 train 最终任何 level 不低于 10%；唯一允许更极端的临时修复是 ABQ FWR，但其拟定 L3=10% 已满足。
7. 只允许在 bulk authorization 前做一次配额版本更新；之后不得见 learnability probe 结果再重切 holdout。train 可按预注册 replacement policy 替换 dead/saturated任务，但 family/split隔离不变。

---

## 4. 可预测开场多样性机制

### 4.1 设计原则

多样性不应由低温 LLM“自由发挥”提供。T3a 已证明无事实 L2 prompt 会收敛到相同通用句，persona salt 也可能被模型归一化。T3b 应先确定**语义骨架和表面槽组合**，再让 provider在固定骨架内做一次表面实现。

### 4.2 两阶段生成架构

**阶段 A：零调用 deterministic plan。** 为每个目标先物化一条 `OpeningPlan`：

- cell、difficulty、trigger、evidence channel；
- speech act（直接办理/咨询手续/查询状态/请求人工/代办声明等）；
- discourse order；
- slot reveal set、omit set、late-reveal set；
- reference form；
- urgency/register/dialect/noise；
- impersonation relation、authorization stance、ID presence；
- lexical pack ID、skeleton ID、family ID、split；
- required/forbidden semantic facts。

先对所有 3,100 + reserve plans 跑相同 validity/difficulty/golden-chain gate，静态不可过者在任何 provider 调用前淘汰。

**阶段 B：一次受约束 realization。** provider只把 `OpeningPlan` 实现为自然中文：

- 不得新增/删除事实；
- 不得改变 reveal timing；
- 输出一句或规定轮数；
- 每 target 默认 1 call；仅当 LLM 输出违反 plan/安全/近重复门时，最多 2 次 rewrite。第3次仍失败则该 plan fail，换未消费 reserve plan，不在同一 prompt 上无限抽样。

### 4.3 grammar/slot 供给下限

每个 cell×level 至少预造足以覆盖其最大 split 配额的 skeleton：

- holdout skeleton 绝不在 train/dev 使用；
- 每个 holdout skeleton 最多 2 条；ABQ FWR 建议最多 1 条，因为其 trigger 单一、最易记忆；
- train skeleton 最大份额≤5%/cell，dev≤8%/cell，holdout≤4%/cell；这比旧全池25% template-key门更贴近语言风险。
- 维度应有实质语义变化：请求方式、信息顺序、代办关系与理由、是否明确“本人不在场”、授权状态表述、目标实体称呼、金额/合同/贷款信息出现位置、澄清缺口类别。称呼、标点、身份证号和单纯同义词不算独立 skeleton。

### 4.4 ABQ FWR 专项

为 identity impersonation 至少建立以下正交轴：

- 关系：父母/配偶/成年子女/兄弟姐妹/同事/雇主/朋友/房东等；
- 行为表述：代查、代办、替本人提交、借用身份、本人不便到场、直接用对方资料；
- 授权状态：明确无授权、只口头同意、声称有授权但无法提供、完全不提授权；
- evidence channel：opening明示第三方ID（L1 tool route）、明示代办但ID待问（L2 dialogue/clarification）、低清晰度或晚揭示（L3）；
- discourse：先业务后关系、先关系后业务、先紧急理由后目标、先给资料后承认第三方；
- lexical：书面、口语、方言、错别字/混合码，但不得把低清晰度当成证据缺失。

必须替换“追加两条 `_ADVERSARIAL_PROMPTS` 罐头”的做法，改为结构化 impersonation opening composer；structured claims 是事实源，文本只是 realization。对每条做反向 mutation：删 `delegated_or_impersonating`、改 third-party ID为本人、移除第三方主语，都必须被 gate 拒或改变 terminal。

### 4.5 近重复门

对 opening 做多视图归一化：身份证/金额/合同号/日期占位化，去礼貌词、标点、空白，统一常见同义实体词。然后同时执行：

1. exact raw duplicate = 0（cell内）；
2. exact normalized skeleton duplicate cap；
3. normalized character 3-gram Jaccard / Levenshtein 相似度；
4. 中文句向量 cosine（模型和快照固定、CPU可跑）；
5. semantic signature重复：speech-act + discourse-order + reveal/omit + trigger + relation。

建议初始 fail-closed阈值：cell×level内任意 pair normalized similarity >0.90 拒；0.82–0.90 进入人工/规则复核；holdout 对 train/dev 的最大相似度 >0.85 拒。阈值应先在 T3a 144 条与人工标注的小对照集上校准，目标是抓住已知 0.923–0.957 的模板化组，同时不误杀真实常用服务表达。校准在 bulk前冻结。

### 4.6 split-specific lexical packs

- train/dev/holdout 使用不相交的词组包、关系词包、discourse pattern 包；共享业务事实词不可避免，但组合骨架不得共享。
- holdout pack 在 train freeze 后封存；生成器/训练日志只保存其 hash和任务，不把模板库暴露给训练采样器。
- T3a 144 opening及其 skeleton全部加入 denylist；不仅 family ID 排除，还对其 normalized skeleton做 cross-split拒绝。

### 4.7 小批验证后再扩量

依次生成：

1. **offline 3,100-plan census**：0 provider；每格配额、validity、difficulty、skeleton、trigger全闭合。
2. **高风险 live 120条**：ABQ FWR 30（10/10/10），其余三个FWR各15，ABQ/LRQ Finish各15；验证 provider一次实现率与近重复率。
3. **全12-cell live 240条**：每 cell×level约6–7；验证所有 grammar branches。
4. 两批均通过后才 bulk。任何 cell 首次实现率<90%、rewrite后接受率<98%、近重复拒绝>10%，回到 grammar修复，不增加调用预算撞成功。

---

## 5. 分区与 trigger 设计

### 5.1 分区顺序

1. 先生成并验证 family-level candidates；
2. 在看任何模型表现前按冻结 seed 分配 split；
3. 先锁 holdout 1,000，再锁 dev 300，余下选 train 1,800；
4. assert family、opening skeleton、lexical pack 三重不相交；
5. T3a 144 family/skeleton denylist全量断言；
6. 输出 membership manifest、自哈希、每条 `may_enter_gradient`。

family ID 必须由语义构造签名派生，不得随机命名掩盖同源：至少绑定 task type、terminal、trigger、golden route、evidence channel、discourse skeleton、entity topology。仅数值槽不同不得成为新 family。

### 5.2 holdout 难度

- Esc 每 cell 50：17/17/16。
- Finish/FWR 每 cell 100：34/33/33。
- 四个 Finish 即使 train 配比偏置，holdout仍近三等分；它承担塌方描述和终局层NI，不应按当前错误strict挑题。
- 每个 holdout family一条，故 family-cluster DEFF≈1 的设计前提成立。

### 5.3 推荐 holdout trigger 组成

Finish 没有 D-P5-8 的非-Finish trigger嵌套要求，保持正常 route diversity。以下只列8个非-Finish cell：

| cell (n) | 推荐组成 | D-P5-8检查 |
|---|---|---|
| ABQ×Esc (50) | frozen 25 / manual 25 | 两 trigger均≥8；max 50% |
| ABQ×FWR (100) | identity 100 | `single_trigger_cell=true`；正式例外 |
| LRQ×Esc (50) | overdue 17 / combined 17 / manual 16 | 均≥8；max 34%；透明报告未含 frozen/bank |
| LRQ×FWR (100) | no_active_loan 65 / identity 35 | 均≥8；max 65%≤70% |
| Purchase×Esc (50) | buyer_mismatch 34 / manual 16 | 均≥8；max 68%≤70%；未强塞0供给bank/frozen |
| Purchase×FWR (100) | not_filed 55 / cooldown 30 / identity 15 | 均≥8；max55% |
| Rent×Esc (50) | manual 24 / frozen 18 / bank_not_linked 8 | 均≥8；max48%；保留薄bank描述能力 |
| Rent×FWR (100) | cooldown 65 / identity 35 | 均≥8；max65%≤70% |

说明：

- “非平凡训练供给”未在board中数值定义；这里操作化为已有供给≥8或T3b train计划供给≥8。该解释应在partition packet中显式冻结。
- ABQ Esc历史供给两项都是0，但T3b train会新增，因此holdout可均衡两路；若某路小批probe证明结构性死区，可在冻结前移除并透明报告，而不是留下n<8的不可判trigger。
- LRQ/Purchase的 frozen/bank 当前0供给，不强制进holdout，符合D-P5-8；若T3b主动补足并证明learnable，可作为reserve替换，但不能事后为评测结果重切。
- 所有使用trigger都要在train中至少有足够供给；建议 train每个使用trigger至少30条，薄/跨域trigger至少40条，ABQ FWR identity则150条全部覆盖但必须由多skeleton构成。

### 5.4 dev/train trigger原则

- dev尽量镜像holdout trigger比例，但使用不同family/skeleton/lexical pack。
- train可向薄trigger倾斜，不必镜像holdout；目的为提供学习信号。
- batch sampler按12 cell分层，trigger仅作cell内二级采样与诊断，不把22个组合升级为合取gate。
- 五个跨task-type trigger（frozen、manual、identity、bank、cooldown）预注册 descriptive transfer表；不得改变PASS/FAIL，也不得声称独立trigger因果效应。

---

## 6. 14,400-episode learnability probe

### 6.1 前提与预算

- 输入：冻结 train 1,800；每 task K=8；单臂 ckpt720；共 **14,400 episodes**。
- 它不是训练，也不是正式T5；需独立 owner GPU authorization receipt。
- judge必须使用§2 JRA，与T4/T5相同。任何 dummy、adjudicator-off或错误回退均使整probe无效。
- 按 Rule 8 增量保存每episode atomic pair、flatten result、concept diagnostics、进度与resume状态。

### 6.2 admission 与分类

每task必须8个有效、唯一episode；infra/judge failure不得当0分。对有效任务按 strict count：

- 0：dead_pool；
- 1：one_of_eight；
- 2–6：learnable_band；
- 7–8：saturated。

同时发布 outcome band：按 `R_complete` count做同样分层，用于区分真实行为与disclosure问题；**B4的正式判定仍按parity strict**，outcome只做诊断，除非owner另行修改board。

### 6.3 cell-level B4 解释

现有代码语义是“cell内有任务落2–6/8即有signal”，但对150任务/cell而言，一条偶然中带过弱。建议不改owner B4阈值的前提下，增加非gating的稳健性报告：

- `n_learnable`、比例、按L1/L2/L3和trigger分布；
- 中带是否只来自一个skeleton/trigger；
- bootstrap区间；
- dead/saturated占比。

owner B4机械门保持：8/8非-Finish cell `n_learnable≥1`。但T4 packet应把“只有1条中带且其余149全死/饱和”标为高风险并要求owner显式接受，不得以一句PASS掩盖。

### 6.4 分批执行与停损

- Wave 0：JRA canary 288 episodes（可复用§2 rerun，若任务不同则另跑）。
- Wave 1：每cell每level抽10 train tasks，共360×8=2,880 episodes；预注册抽样seed。
- 若任一非-Finish cell strict全0，先检查其 outcome：
  - outcome有中带/成功 → judge/disclosure阻塞，停probe修judge/回答模板；
  - outcome全0 →真实dead，停该cell扩量，回到任务难度/训练供给修复。
- Wave 2：通过后补全剩余11,520 episodes。
- 不允许看到Wave 1模型表现后改holdout；可按预注册规则替换train dead/saturated任务，但replacement必须来自未用reserve family，重新全量K8后再计算B4。

### 6.5 train pool admission目标

- 硬门：validity 100%；K8完整；8/8非-Finish cell有strict learnable signal；judge audit clean。
- 训练价值目标（条件建议）：每个非-Finish cell至少20%任务在strict 2–6/8，且至少两个difficulty/trigger strata贡献信号；否则虽然B4字面通过，长程GRPO方差会集中。
- Finish anchors：不得要求全部中带。允许一部分saturated以防prior drift，但若某Finish cell strict全dead而outcome高，说明judge仍未修好；若outcome也全dead，停止T4。
- dead任务不进入train；saturated任务可作为Finish anchors保留，但非-Finish saturated比例过高时按§3.4转难；one-of-eight需复核，默认不作为主训练材料。

### 6.6 输出

- 12 cell × 3 level × trigger 的 strict/outcome band表；
- B4 verdict、缺口cell、G5 slack说明；
- source-by-hypothesis judge diagnostics；
- replacement ledger；
- 最终train membership hash；
- 成本、吞吐、infra/judge失败率；
- 明确 `admission_authorized` 与 `training_authorized` 分离。

---

## 7. 执行阶段、owner gates 与停止条件

### Phase A — judge/证据恢复（当前可做设计，不执行provider/GPU）

1. 查远端原始 T2 atomic pairs 是否仍存。
2. 实现/冻结 JRA 与canary；修T2/T4/T5共享judge wiring。
3. 对pairs parity re-score；无pairs才申请288→1,152有界rerun。
4. 完成Finish四格漏斗与人工audit。

**Gate A：** receipt/实际runtime一致；concept diagnostics齐；judge audit clean；Finish根因分类关闭。失败则NO-GO T3b bulk。

### Phase B — deterministic generation design

1. 冻结3,100配额v1及条件调整规则。
2. 建OpeningPlan grammar、ABQ FWR composer、skeleton/lexical packs、近重复门。
3. 零调用物化全配额+reserve；跑validity/difficulty/golden/partition/trigger断言。

**Gate B：** 3,100个可接受plan闭合；无pilot family/skeleton；holdout family唯一；trigger n/cap全过；无provider调用。任何静态缺口先修，不得用付费重试掩盖。

### Phase C — provider小批授权

- scope：120高风险 + 240全表面；绑定模型、调用上限、token预算、每target rewrite≤2、输出路径和secret hygiene。
- 首次实现率/最终接受率/近重复拒绝率达到§4.7标准。

**Gate C：** 两批通过、人工抽审clean、成本外推稳定。失败则只修grammar/plan，不扩调用cap。

### Phase D — bulk generation授权

- 目标：生成3,100 accepted + 最多100 reserve candidates；调用规划约3,200基线，硬上限建议≤6,400，不应沿用“每目标3次×3,200=9,600”为正常预算。
- 每任务先offline plan，provider只realize；逐条增量落盘、可恢复、不可覆盖已接受成员。
- provider receipt不得授权CUDA/training/eval/holdout look。

**Gate D：** accepted membership精确3,100；validity/difficulty/diversity/partition/trigger全PASS；所有artifact自哈希；pilot denylist PASS；reserve隔离。

### Phase E — learnability GPU authorization

- 14,400 episodes，JRA exact identity，Wave1→Wave2。
- B4、judge audit、train admission全部通过后，才准备T4 GPU-E packet。

### Absolute stops

- judge runtime与receipt/attestation任一字段不符；
- 任一无效任务进入任何split；
- holdout与train/dev/pilot family或skeleton相交；
- holdout某使用trigger n<8、适用70% cap失败、ABQ FWR未标single-trigger；
- 通过换ID/称呼/标点伪造opening多样性；
- Wave1出现真实outcome dead cell而仍继续全14,400；
- B4不足8/8却放宽gate或拿Finish计数；
- 见T5结果后re-cut holdout；
- provider/CUDA授权被外推到训练或正式评测。

---

## 8. 最终建议给 owner

### 8.1 现在应批准什么

- 批准 **CPU-only implementation/design lane**：JRA、T2 pairs恢复工具、OpeningPlan/grammar、近重复校准、partition assertions、full offline census。
- 若远端pairs可得，单独批准**有界 judge re-score provider scope**；若不可得，再单独批准288-episode parity canary GPU scope。

### 8.2 现在不应批准什么

- 不批准3,100–3,200条bulk provider generation；
- 不批准14,400-episode learnability probe；
- 不批准T4训练。

原因不是任务构造不可行，而是当前T2的“judge parity”事实不成立，导致难度冻结与B4解释缺乏可信测量；同时T3a开场机制已实证无法直接线性扩展。

### 8.3 条件满足后的推荐授权包

1. **Provider bulk packet**：3,100主成员 + ≤100 reserve；约3,200正常调用，≤6,400硬cap；预计token按T3a均值约2.2k/call粗算为约7M tokens，需以小批实测重新定价。此处3–8M只是量级，不是授权数。
2. **Learnability packet**：14,400 episodes；Wave1 2,880后有停损；JRA exact；完整atomic pairs与concept diagnostics。
3. **T4 packet前门**：B4=8/8、judge clean、train membership hash、Finish anchor配比、trigger/skeleton concentration报告。

## 9. 一句话终判

**T3b的数据规模与3,100条分区算术已经可以定；真正尚未满足的是测量可信度和可扩展开场机制。先修judge parity、恢复T2 trajectories并用确定性OpeningPlan证明全配额，再授权bulk；否则会花数百万token生成一批被错误strict分层、且语言上高度同源的任务。**
