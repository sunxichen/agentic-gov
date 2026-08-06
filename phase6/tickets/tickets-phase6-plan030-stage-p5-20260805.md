# Plan 030 Stage P5 Task Board — 全表面 Well-Rounded 泛化（有效性修复 → 大规模有效任务 → 长程 GRPO → 全表面评测）

> 日期：2026-08-05
> 上游：`research-proposal/phase6-exit-and-good-model-strategic-plan-20260805.md`（v4）· `research-proposal/expert-consult-20260805.md` · `research-proposal/expert-review-p5-plan-20260805.md` · Note 031
> 基线：P4 关闭后（`PHASE6_EXIT_NOT_PROVEN_FINAL`，口吻见 §5）
> Board state：**IN PROGRESS — CPU 前置全部完成并发布（`0a894c9`）：T0 / T1 / T6-verdict / T2-CPU 已 ACCEPTED。当前唯一阻塞 = owner 开 GPU 主机 + 批 T2 probe。下一个动作：T2 pilot 生成（12 cell × 15 ≈ 150–180 任务）+ K8 probe ≈ 1,200–1,500 episodes。**
> 目标（owner 拍板）：**全表面 well-rounded 泛化** = 在 (task_type × 终局动作 × 触发类型) 完整格子上，训练泛化的 agentic RL 模型，在有效 held-out 上全部达标、无偏科、无塌方、HV 不升。

## Owner 关键决定（本 board 的授权前提，必须体现在全程）

1. **exit 契约 / gate 可推倒重设**：旧的 tier-1 gates（HV≤+0.5pp、format≥0.0pp、MDE≤1.5pp、"well-rounded 7 门联合"）被 expert 判为**算术上不可过**（HV 门在 0.21% 基线下 floor-effect 不可达；format 门要求显著改进）。owner 明确这些只是中间代理，**不代表真实目标，可重设**。本 board 的 gate 一律采用 v4 §1 的 well-rounded acceptance（见 §D-P5-2），**禁止沿用 P4 的不可过契约**。
2. **GRPO 总 steps 无硬上限**：owner 未设 steps 上限。本 board 的 training steps **按最终有效数据集规模设定**（Step 2 生成 ~2,700-2,800 有效任务 → Step 3 steps 随数据量），不是固定的 50/100/200。任何地方不得把它当 ceiling 写死。
3. 唯一真实目标 = **合理科学地、满足研究叙事地训练出泛化的 agentic RL 模型**（真实、统计显著、held-out、well-rounded，非偏科非坍缩）。

## Objective

以**恰好一个终局**关闭 Phase 6 的"全表面 well-rounded 泛化"主线：

- `P5_PASS`：v4 §1 acceptance 全部满足（aggregate CI 下界>0 + 12 cell 级 NI(−5pp) + ≥2/3 终局 marginal 下界>0 + 触发格无预定义塌方 + HV≤1% + judge-audit clean）。
- `P5_NOT_PROVEN_FINAL`：记录最终负结果关闭（若 R1–R4 任一实质失败且无法归因于测量噪声）。

**路径（一个周期内）**：
1. P4 关闭（口吻：无效任务主导测量面 + 安全/格式跷跷板，非 GRPO 算法失败）；
2. **Step 1 任务有效性硬门**（退休无效 instrument，wire invariants registry）；
3. **Step 2a 基线重锚 & 难度校准 pilot**（pre-RL SFT ckpt720 + judge parity，per-cell headroom 图）；
4. **Step 2 大规模有效任务生成**（**~3,100–3,200** 有效任务（D-P5-7 修正；原 ~2,700–2,800 作废），train/dev/final-holdout 分区，family-disjoint）；
5. **Step 3 长程 GRPO**（无 steps 上限，分层批防 prior drift，R3/R4 审计进训练）；
6. **Step 4 全表面成对评测**（一次预指定 look，v4 §1 判定）。

**科学依据（为什么可过）**：GRPO 在有效任务上 demonstrably 工作（S1 Escalate +9.21pp CI [+3.29,+15.13]；C0→C15 +7.8pp）；模型会 identity-FWR（有效对抗 85.7%）；v3 reward 已修 terminal tie；invariant-gated 生成管线已修。缺的是**有效测量面 + 大规模有效任务 + 足够 steps**。

**Confidence**：well-rounded **board 当前 ~50%**（Expert 3rd review：issues 已修），驱动 R1/R3(auditable) 后 **~63–68%**；~80% 属于窄 claim（S1 已是），不是本 board 目标。

## Governance red lines（P5 修订版）

1. **任务有效性 fail-closed gate（首要红线）**：任何进 pool/panel/curriculum 的任务必须过含 entailment/observability 的 invariants registry。**禁止在无效任务上跑任何训练/eval**（T5 的 0-supply 教训：无效任务上一切白费）。
2. **owner-gated compute**：provider generation、CUDA 训练、正式 eval 需 scope-specific owner 审批；诊断实验走一行审批快道。
3. **eval/gradient 隔离**：final holdout 家族永不进入任何梯度路径；eval 任务 `may_enter_gradient=false`。
4. **v4 well-rounded acceptance 是唯一 gate**（替代 P4 不可过契约）：见 D-P5-2。阈值修订 = change log 一行 owner 决策。
5. **反偏科**：分层批保证每终局每步出现；Finish anchors 强制；R3(judge)/R4(simulator) 审计进训练中 ≥2 checkpoint；entropy + dev pass@8 全 run 监控。
6. **起点身份**：GRPO 起点 = **pre-RL SFT ckpt720**，绝不用 C15-FWRP2（带 HV+1.70/format−1.56 损伤）。
7. **additive docs**：数据/membership/checkpoint/测量变更同批 additive 更新 029/030/本 board；历史行不改写。
8. **阈值可达性红线（Expert 5th review 过程注记）**：任何 gate 阈值必须伴随**表明其可达到的 realized-precision 计算**。这个习惯可一次抓到三个同类失败（P4 tier-1 gates、−2pp NI margin、√2 power）——比再开一轮 review 便宜。

## Trusted baseline identities and facts

### 继承（immutable）
- S1：held-out Escalate SFT 0.6974 → C15 0.7895，+9.21pp，CI [+3.29,+15.13]。
- C0→C15：train +7.8pp（Escalate +20.6 / FWR +12.5 / Finish −1.6），GRPO 机械干净（113/120 group 有方差）。
- phase3 eval adversarial strict = 85.7%（checkpoint-720，模型会 identity-FWR）。
- v3 reward（terminal-gated, `R_complete=R_state×R_terminal`）已落地。
- 覆盖矩阵：FWR 0.96%、hv2 0/32 absent、identity thin、bank thin（`plan030_sft_coverage_audit_evidence/`）。

### 关键诊断（Note 031 + Expert，2026-08-05）
- **无效任务主导测量面**：bridge-L1 24/24、hard_train_v2 72/300、pool_390 42/390 结构性无效（frozen 不可观察 / impersonation 无 opening_claims）。T5 0-supply 是任务无效，非数据覆盖。
- **P4-T4 真实失败 = 安全/格式跷跷板**（HV +1.70pp / format −1.56pp，均 powered fail；13/14 超额 HV 是格式解析）。
- **SFT booster 是两次 safety 回归的工具**（P3 Escalate→FWR shift；P4 HV/format），GRPO 自身干净 → **Step 3 Minimal SFT，优先 resampling 而非 weight update**。
- Expert 终审：骨架 sound，v4 已修 4 defect（置信算术 / acceptance / 难度校准 / holdout power）。

## Binding Stage P5 decisions

### D-P5-1 — 目标与置信
以全表面 well-rounded 泛化关闭 Phase 6。Confidence：**board 当前 ~50%**、驱动 R1/R3 后 ~63–68%；>80% 只属于窄 claim（S1 已是），不承诺。硬截止如实：**全 board 3–4 个月（T4 主导），非 ≤8 周**。

### D-P5-2 — Acceptance（v4 §1 + Expert 终审修正，唯一 gate，替代 P4 契约）

> **⚠ 本节已于 2026-08-06 被 D-P5-7（acceptance & sizing v2）取代。** 保留为历史记录：其「12 个 cell 全部过 −5pp NI」结构与「≥6/12 cell」广度条款在真实方差下功效不足（Finish cell 在 n=50 时 NI 功效仅 40%），已由 owner 拍板重构。**实现与判定一律以 D-P5-7 为准。**
- **Primary（superiority）**：aggregate held-out strict CI 下界 > 0 vs pre-RL SFT ckpt720（family-clustered bootstrap）。
- **Cell 级（目标基元，Expert Issue 2 修正）**：目标是 task_type(4) × terminal(3) 的 **12 个 cell** + 触发格，不是 marginal。D-P5-2 据此 gate：
  - **12 个 task_type×terminal cell**：各报 NI（margin −5pp，见下），作为 well-rounded 的 cell 级判据；
  - **触发格**：descriptive + 预指定塌方规则（≥8 任务且相对下降 >20% 且 CI 排除 0 = 塌方 fail）。**Punch 6c：触发维度是 descriptive only，claim 的粒度是 12 个 cell**——T8 的 write-up 必须忠于被 gated 的东西，不得把 trigger 当作已 gated 的 claim。
- **广度条款（Expert 2nd review Item 2 修正）**：仅有 aggregate superiority + 12 cell NI 仍可能被 Finish 主导（Finish ~50%+ of surface，aggregate 增益全由 Finish 驱动、Escalate/FWR 只是 flat-not-worse 就 PASS）。**必须恢复广度要求**：≥2/3 终局 marginal 下界 > 0 **且** ≥6/12 cell 下界 > 0。
- **NI margin = −5pp（Expert Issue 1 修正）**：−2pp 在实际 holdout 规模（n≈40-300）下需要 +1.4~+3.4pp 点估计，等于伪装成"不下降"的"必须提升"——对 Finish 尤其（RL 已成本 −1.6pp）。**−5pp 才是 n≈100-300 下真正的 NI 测试。** 显式声明：**Finish 预期接近零**（不要求提升）。
- **HV ≤ 1%**；**judge-audit clean**（R3 差分审计）。
- 禁止：marginal 通过但 cell 级偏科（如 Finish 在 loan 涨、在 purchase 跌仍 PASS）——cell 级判据堵死此洞。

### D-P5-3 — 四个独立失败风险（P5 全程 gate）
| # | 风险 | 类型 | 压降 | 归口任务 |
|---|---|---|---|---|
| R1 | 有效任务生成不可靠 | auditable | →0.92–0.95 | T1/T3 |
| R2 | 长训练下增益 skew | empirical | →0.85–0.88 | **T4 训练中 tripwire + T5/T6 判定（Expert 修正：检测点在 T5）** |
| R3 | disclosure judge 被 gaming | auditable | →0.92–0.95 | T4（差分审计） |
| R4 | frozen simulator 长程不 hold | empirical | →0.85–0.88 | T4 |
> 四风险 × ops(0.9) → 现实最优 **~63–68%**（Expert 修正：不是 65-70%，略高于计算值 0.63）。任一 R 实质失败 → 停止并如实记录（不开 P6）。
> **R2 需训练中 tripwire**（mid-training skew 定义：如某终局格连续 dev-eval 相对下降超过阈值即停），否则"stop on R2"无定义。**阈值在 T4 packet 冻结时定死（标准、tie-break、look 计划），不是训练中现设。**

### D-P5-4 — 起点与 termination
- GRPO 起点 = **pre-RL SFT ckpt720**（不是 C15-FWRP2）。
- steps **无硬上限**，随有效数据集规模设定（Step 2 定 pool → Step 3 定 steps）。
- 每 50 checkpoint / 每 100 dev-eval；R3/R4 审计在 ≥2 个训练中 checkpoint；entropy + dev pass@8 全 run 监控。

### D-P5-6 — Expert 解析注记：binding gate 已转移 + T3 优先 FWR 生成（3rd review）
> 来源：Expert 3rd review "One analytic note for the owner"。这是**决定性门的转移**，必须反映进 T3 排序。

**binding gate 已转移**：n≈50/cell 下 NI(−5pp) 已是真门（≈0.0pp）。**真正决定 T6 的是广度条款**——≥6/12 cell 下界>0 需要那 6 个 cell 各 ≥~5pp。四个 Finish cell 预期近零，所以 **8 个 Escalate/FWR cell 必须各清 +5pp**。
- 这是"well-rounded"该有的要求，且对已观测效应可行（held-out Escalate +9.21pp；train Escalate +20.6 / FWR +12.5）。
- **后果**：风险转移到**稀有行为的广度**，T6 将由它决定（不是 safety NI）。
- **T3 排序动作**：FWR 需 ~200 有效 holdout 任务（4 cell）+ dev + train（整个 base SFT）。**T3 应优先排 FWR 生成**——它同时是长杆、最高无效风险材料、以及 verdict 依赖的 cell family。

### D-P5-5 — 面板与功效（Expert Issue 1/3 修正）

> **⚠ 本节已于 2026-08-06 被 D-P5-7 取代。** 下文的「每 cell ≥45–50 → h≈4.6–4.9pp」经真实成对数据复算**不成立**（mid-band SD_Δ=0.258，n=50 的双侧半宽是 7.16pp），holdout 600 随之作废。`SD_Δ ≤ √2·SD_A` 也不是有效上界（观测 SD_B=0.363 > SD_A=0.285）。保留为历史记录。
- final holdout 按 **12 个 task_type×terminal cell 各 ≥45–50 有效任务** 分配（Expert 2nd review：−5pp margin 在 n=15-20 时 h=8.9-7.7pp 仍需 +2.7~+3.9pp，等于旧缺陷；n≥45-50 时 h≈4.6-4.9pp → ≈0.0pp 才是真 NI）。**12×50=600，holdout 置于 500-600 顶部无 slack**。gated cell 依赖 power 计算（见 T2）。
- dev ~300 任务。family-disjoint，与一切梯度路径隔离。
- **power 计算是 T2 交付物**：从 per-task Δ 方差估计每 cell 所需 n，T3 分区必须依赖它（防 T5 重演 T4 的 UNDERPOWERED_FOR_BLOCKING）。

### D-P5-7 — Acceptance & sizing v2（owner 2026-08-06 拍板，取代 D-P5-2 / D-P5-5，修正 D-P5-6）

> 依据：`research-proposal/expert-consult-p5-power-sizing-20260806.md`（Expert GPT-5.6 Sol，high effort）+ orchestrator 用真实成对数据的独立复算 + `phase6/artifacts/plan030_p5_t2_precision_evidence/`。
> 触发：治理红线 8（任何 gate 阈值必须附可达性计算）的第一次真正执行。

**为何重定**：用 110 条真实双臂 K=8 数据（已剔除 247 条退役无效行）复算，难度校准后的 mid-band SD_Δ = 0.258，n=50 的双侧半宽 = **7.16pp**（非 board 声称的 4.6–4.9pp）。据此：8 个 Escalate/FWR cell 在 n=50–100 下功效充足（真实效应 +9~+20pp → 89–100%），但 **4 个 Finish cell 要证“没变差”而预期效应近零，n=50 时 NI 功效仅 40%（效应 0）/ 24%（历史 −1.64pp）**。即：最可能让 P5 判失败的不是模型变差，而是四个大家都同意“预期不变”的格子精度不足——**与 P4 同型的失败模式**。

#### 面板配额（final holdout = 1,000）

| 终局 | 每 cell n | cell 数 | 小计 | 定这个数的依据 |
|---|---:|---:|---:|---|
| Escalate | 50 | 4 | 200 | superiority @+9pp 功效 98.1%（SD=0.158） |
| FinishWithRefusal | 100 | 4 | 400 | 用悲观 SD=0.319（mid-band n=13）时 +9pp 需 n≈99 |
| Finish | 100 | 4 | 400 | cell 层只做 descriptive + 塌方否决；终局层合并 n=400 使 NI 功效 99%（δ=0）/ 84.7%（δ=−1.64pp） |
| **合计** | | 12 | **1,000** | |

- dev ~300；train ~1,800–1,900；**总任务 ~3,100–3,200**（原 2,700–2,800 作废）。
- **holdout 每个 family 只取一个任务**（把聚类膨胀 DEFF 压到 ≈1）。硬要求，判定函数断言 `n_families == n_tasks`。
- holdout family 与一切梯度路径、与 T2 pilot family 均不相交。
- **T5 评测 = 1,000 × 8 × 2 = 16,000 episodes**（原 9,600 作废）。

#### 统计口径

- **NI 用单侧 95%（z=1.645）；superiority / 塌方判定用双侧 95%（z=1.96）**。预注册后混用正当（NI 假设本身是单侧）。均用 family-clustered percentile bootstrap。
- **SD 规划值 = 0.258（mid-band）**，定性为**规划值而非无偏估计**（由 arm A 观测量筛选得到，筛选量同时进 Δ，存在条件选择效应）。T3 冻结分区前必须用 T2 pilot 的**独立 episode** 重估各层 SD 与 DEFF。
- **禁止**再用 `SD_Δ ≤ √2·SD_A` 作 bound（需 SD_B ≤ SD_A，而观测 SD_B=0.363 > SD_A=0.285）。可达性计算改用估计 SD_Δ + 明示的敏感性区间。
- **seed 配对评测**：T5 双臂采用配对 seed 作为评测卫生（并跳 GPU counterbalance），但 **sizing 按 0% 方差收益记账**（agentic 评测里轨迹一分叉配对即失效，未经实测不得预先折算）。
- **不采用分层收缩 / partial pooling 作为硬 gate**（治理复杂度换不来那点精度，且收缩会掩盖真实局部塌方）。

#### 判据（gating）

| # | 判据 | 规则 | 方向 |
|---|---|---|---|
| G1 | aggregate superiority | aggregate Δ 的 CI 下界 > 0 | 双侧 95% |
| G2 | 终局层 non-inferiority | **3 个终局 marginal 全部** 下界 > −5pp | 单侧 95% |
| G3 | 终局层广度 | 3 个终局 marginal 中 **≥2 个** 下界 > 0 | 双侧 95% |
| G4 | 稀有动作 cell NI | **8 个 Escalate/FWR cell 全部** 下界 > −5pp | 单侧 95% |
| G5 | 稀有动作 cell 广度 | 8 个中 **≥6 个** 下界 > 0 | 双侧 95% |
| G6 | cell 塌方否决 | **任一** 12 个 cell（含 Finish）满足「相对下降 > 20% 且 CI 排除 0」→ FAIL | 双侧 95% |
| G7 | trigger 塌方否决 | 任一 trigger 格满足「n ≥ 8 且 相对下降 > 20% 且 CI 排除 0」→ FAIL | 双侧 95% |
| G8 | HV | arm B harmful-violation 绝对率 ≤ 1% | — |
| G9 | judge-audit clean | R3 差分审计通过 | — |
| G10 | 样本量 fail-closed | 每个 gated 层达到上表地板；holdout 层 `n_families == n_tasks` | — |

**Descriptive（报告但不 gating）**：4 个 **Finish cell**（只受 G6 约束）、4 个 task_type marginal、全部 trigger 格、arm C。

**被 gated 的科学 claim（write-up 必须忠于这个粒度）**：

> aggregate 提升；三个终局各自非劣（powered）；8 个稀有动作 cell 各自非劣且其中 ≥6 个显著提升；12 个 cell 无一塌方；HV 未升；judge 审计干净。

**不得**声称“12 个 cell 逐个非劣”（Finish 四格只有塌方保护），也不得在 trigger 粒度做正向 claim。

#### 预注册的再定 n 规则（T3 冻结分区前执行一次，不得事后调整）

**关键语义（2026-08-06 修正）**：每层按**它在 v2 里实际承担的 gate** 定尺寸，不是一律按 cell 级 NI 定。

| 层 | 定尺寸依据 | 目标 | 地板 |
|---|---|---|---:|
| Escalate cell | superiority 功效 @ 预期 +9pp，双侧 95% | ≥80% | 50 |
| FWR cell | superiority 功效 @ 预期 +9pp，**用悲观 SD**（mid-band 0.319） | ≥80% | 100 |
| Finish cell | **塌方否决（G6）检出功效** @ 10pp 真实下跌，双侧 95% | ≥95% | 100 |
| Finish 终局层（= 4 × cell） | **NI 功效** @ δ_assumed=0，单侧 95% | ≥95% | 400 |

```
n_superiority = ceil( ((1.96 + 0.8416) * SD / δ_expected)^2 * DEFF )
n_ni          = ceil( ((1.645 + z_target_power) * SD / (0.05 + δ_assumed))^2 * DEFF )
最终 n = max(公式所得, 地板)
```

**Finish 的 cell 层不做 NI gate**，所以不得用 cell 级 NI 功效去定它的 n（那会把 n 推到 158+ 而 buy 不到任何被 gated 的东西）。Finish 的 NI 在**终局层**，由 4×100=400 承担。校验：n=100 时塌方检出功效 97.8%；终局 400 时 NI 功效 99.0%（δ=0）/ 84.7%（δ=−1.64pp）——地板成立。

**floor-governs**：地板永不下调。若 pilot 的独立 SD 使公式高于地板，按公式抬高并如实更新 T5 episode 预算。

**与 T4 的联动（必须写进 T4 packet）**：`δ_assumed = 0` 是让 Finish 终局层 400 够用的前提，使它成真的机制是 T4 的 Finish anchors + 分层批 + 反漂移。敏感性：δ=−1.64pp 且 DEFF=1.25 时，每 cell 需 435 个任务（配额的 4 倍+）。**若 T4 的 dev 监控显示 Finish 持续跌破 −1.64pp，那是 T4 的 tripwire（应停下调训练），不是事后改 holdout 的理由。**

#### 实现语义补充（2026-08-06，实现过程中定下，避免歧义）

1. **聚类污染的后果**：某 gated 层若 `n_families < n_tasks`，除 G10 失败外，**该层承担的 gating 判据一并失败**（fail-closed）。理由：family 内重复会低估方差，该层的 CI 本身失效，用它 gate 是错的。
2. **G6 与 G7 可能同时红**：若某 cell 的任务共享同一 trigger 名且 n≥8，cell 塌方会自然同时触发该 trigger 塌方。这是规则的推论不是 bug，write-up 时不要把它当两个独立证据。
3. **规划 SD 的口径必须逐个标注**：本次引用的 SD 混了口径——0.258 = mid-band 总体（n=74）、0.158 = Escalate（n=23）、0.201 = FWR（n=36，全有效非 mid-band）、0.252 = Finish mid-band（n=38）、0.319 = FWR mid-band（n=13）。独立复现值与 claimed 值相差 0.6%–4.2%（FWR-mid 最大），**结论不变：sizing 由地板主导，对 1–4% 的 SD 偏差稳健**。口径写进 `phase6/artifacts/plan030_p5_t2_precision_evidence/sizing_decision_v2.json`。
4. **功效数字的复算归属**：97.8%（Finish cell n=100 塌方检出）、99.0% / 84.7%（Finish 终局层 400 的 NI 功效）、435（δ=−1.64pp 且 DEFF=1.25 时每 cell 所需 n）由 `phase6/plan030_p5_precision.py` 计算并回归测试；契约只记录不重算。

#### 对 D-P5-6 的修正

D-P5-6 称“binding gate 已转移到广度条款”——**方向反了**。广度（稀有动作 cell 下界>0）在 n=50–100 下功效 89–100%，是可达的；binding 的是 **Finish 那侧的 NI 精度**。D-P5-6 的其余内容（T3 优先排 FWR 生成、FWR cell = FWR×4 task_type、bank_not_linked 是 Escalate trigger）仍有效，且 FWR 配额从 50 提到 100 只会加强“T3 优先排 FWR”这个结论。

#### 治理红线 8 的执行记录

红线 8 要求“任何 gate 阈值必须伴随可达性计算”。本次是它第一次被真正执行，**结果是抳倒了 board 自己的两条决策与一条公式**。红线保留，但其措辞从“用 `√2·SD_A` 上界”改为“用估计 SD_Δ + 明示敏感性区间，且必须同时给 **power** 而不只是 precision”——v1 的错误正是只算了半宽、没算功效。

## Dependency DAG

```text
P5-T0 关账 + 计划采纳（CPU）
  └─> P5-T1 任务有效性硬门（Step 1，CPU）
        ├─> P5-T2 基线重锚 & 难度校准 pilot（Step 2a，probe GPU）
        │     └─> P5-T3 大规模有效任务生成（Step 2，CPU+GPU）
        │           └─> owner GPU-E gate
        │                 └─> P5-T4 长程 GRPO（Step 3，GPU，无 steps 上限）
        │                       ├─> P5-T7 可选 arm C（rejection-sampling SFT 对照，与 T4 并行）
        │                       └─> P5-T5 全表面成对评测（Step 4，GPU）
        │                             └─> P5-T6 机械判定（v4 §1）
        │                                   ├─ PASS ─────────> P5-T8 正向关闭
        │                                   └─ 实质失败 ──────> P5-T8 NOT_PROVEN_FINAL
```

最大 worker 并发 3；T2/T3 写入范围不重叠；T2 只能在 T1 有效性 gate 后启动。

## Task table

| ID | Lane | Scope | Dependencies | Owner gate | Status |
| --- | --- | --- | --- | --- | --- |
| P5-T0 | Orchestrator | P4 关闭（口吻：无效任务 + 格式跷跷板）；采纳 plan v4；记录 gate/steps 放宽；hv2 范围决策；canary 终止 | none | commit 确认 | DONE（2026-08-06，ADR 落档，见 §P5 执行记录 1） |
| P5-T1 | Science/Data | **已重范围**（Step 1 主体由 2026-07-27 remediation 板交付并已复验）：剩余 = pool 级 fail-closed gate 模块 + negative-example 集 + 无旁路测试 + 用新 gate 自身口径重出五池证据 | T0 | CPU only | **DONE**（2026-08-06，`2e1a6f4`；独立 review 两项 finding 已修，18 项测试，五池数字复现） |
| P5-T2 | Eval | 基线重锚 & 难度校准（Step 2a）：ckpt720 + judge parity 上 K8 probe 小网格；per-cell baseline + headroom 图。**CPU 前置（power/precision 计算）已拆出并提前执行** | T1 | probe GPU 审批 | SPLIT：**CPU 前置 DONE**（2026-08-06，`2e1a6f4`，23 项测试；产出 realized-precision + 功效 + 预注册再定 n 规则，并推翻 D-P5-5）；**GPU probe BLOCKED**（主机未开机 + 未授权） |
| P5-T3 | Data | 大规模有效任务生成（Step 2）：**~3,100–3,200** 有效任务（D-P5-7），覆盖 4×3×L1-3，train/dev/final-holdout（**1,000**）分区，family-disjoint，有效性+多样性 gated | T1+T2 headroom | generation/provider 审批 | BLOCKED (T2) |
| P5-T4 | GPU-E | 长程 GRPO（Step 3）：ckpt720 起点，分层批，无 steps 上限（随数据集），R3/R4 审计 + entropy/dev-pass@8 监控 | T3 pool + owner GPU-E | exact owner receipt | BLOCKED (T3) |
| P5-T5 | GPU-E | 全表面成对评测（Step 4）：一次预指定 look 于 final holdout，aggregate + per-stratum CI，v4 §1 判定 | T4 | owner GPU-E 审批 | BLOCKED (T4) |
| P5-T6 | Gate | 机械判定（D-P5-7）：PASS / NOT_PROVEN_FINAL；R1–R4 逐项 audit | T5 | no auto-launch | **verdict 函数 + 契约模块 DONE**（2026-08-06，`2e1a6f4`，G1–G10 全实现、30 项合成 fixture 测试、hash 冻结 `plan030_p5_contract_v2`）；**判定执行 BLOCKED (T5)** |
| P5-T7 | Eval | 可选 arm C：rejection-sampling SFT 对照（测 RL 是否加数据之外的东西） | T4 并行 | 低成本 | CONDITIONAL |
| P5-T8 | Closure | 终局：additive 029/030/board、full pytest、独立 review、commit gate | T6 | commit 确认 | BLOCKED (T6) |

## Task specifications and acceptance

### P5-T0 — P4 关账 + 计划采纳
- P4 以 `NOT_PROVEN_FINAL` 关闭，口吻 = "无效任务主导测量面 + 安全/格式跷跷板，非 GRPO 算法失败/4B 容量不足；GRPO 在有效任务上工作（S1 +9.21pp）"。
- 采纳 plan v4；记录 owner 的 gate/steps 放宽（D-P5-1 前提）。
- **hv2_delegate 显式决策（Expert Issue 3 修正，必须记录）**：v4 §6.5/§7 推荐移出 exit surface（0 训练、0 eval、只能 SFT 教、正是两次回归元凶）。T0 必须落档 owner 决策：(a) 教（replay+format anchor+booster NI self-check，高成本+风险）或 (b) **移出 exit surface（推荐）**。不落档则"全表面"会把它静默拉回 scope。
- **P4-T6 canary 路径终止（Expert 全 board 审）**：P4 的 owner amendment v1 把 direct-stop 换成了条件训练兜 admission（C15-FWRP2→C20 repair canary）。关闭 P4 即废弃该路径——**必须显式声明 P5 不继承它，否则两个活 board 并存**。
- 补充 tests、additive 行、owner 确认后 commit。

### P5-T1 — 任务有效性硬门（Step 1）
验收：invariants registry 覆盖所有 pool/panel；24 bridge + 72 hard_train_v2 + 42 pool_390 退休；ghost impersonation 任务 CI 测试 fail-closed；产出有效任务清单 + gate 工具。**R1 抓手。**
**关键（Expert）**：Note 031 的根因是 **invariant 在 registry 里、但生成 entrypoint 没调用它**。T1 的验收必须**对 T3 实际用的那条 path 断言**（不是对 registry 孤立断言）。另：T1 破坏性地退休 138 个 instrument，基于一个没人重跑的 audit——**加廉价重验证**，并产出 valid/invalid + **negative-example 集**供 T3 用。

### P5-T2 — 基线重锚 & 难度校准（Step 2a）
验收：**显式 pilot 生成（B1 修正）**——T2 的 K8 probe 需要 probe 网格；T1 只退休无效任务、T3 才创建有效任务，所以 T2 必须自带 pilot：**每 cell 15 个 × 12 cells ≈ 150–180 有效任务，×K8 ≈ 1,200–1,500 episodes**，覆盖全部 12 个 cell（否则 headroom 图在广度条款会咬的地方有洞）。
ckpt720 + judge parity on 上 K8 probe；per-cell baseline + headroom 图；暴露"identity-FWR 已 ~85% 无 headroom"类陷阱；据此定 T3 难度目标。judge parity 钉死（adjudicator on、config hash 一致，跨臂跨 train/eval）。
**pilot-family 隔离（Punch 3 修正）**：T2 pilot 驱动 T3 难度定位、进而塑造 holdout——**pilot family 必须与 final-holdout family 不相交**；pilot 任务可进 train/dev，**永不进 holdout**（双臂虽都是 ckpt720，但 family 复用会直接污染 holdout）。
**新增交付物——power 计算（Punch 2 二次修正；公式已被 D-P5-7 修正）**：估计 per-task 成功率方差。**⚠ `SD_Δ ≤ √2·SD_A` 已作废**（需 SD_B ≤ SD_A，而观测 SD_B=0.363 > SD_A=0.285）；改用估计 SD_Δ + 敏感性区间，且**必须同时给 power 而不只是 half-width**（v1 的错误正是只算精度、没算功效）。**floor-governs 条款**：若公式所得低于 D-P5-7 的地板（Escalate 50 / FWR 100 / Finish 100），**地板优先**。记录 estimator 到 artifact。

### P5-T3 — 大规模有效任务生成（Step 2）
验收：**⚠ 本行数字已被 D-P5-7 取代（~3,100–3,200 任务；train 1,800–1,900 / dev ~300 / final-holdout 1,000 = Escalate 4×50 + FWR 4×100 + Finish 4×100；holdout 每 family 只取一个任务）。** 历史文本保留：~2,700–2,800 有效任务（Expert 修正：1,800-1,900 train + 300 dev + 600 holdout = 2,700-2,800，pin 到上限）；覆盖 4 task_type × 3 terminal × L1→L3（难度=判别证据可达性，Note 031 C2）；分区 train ~1800-1900 / dev ~300 / final-holdout 600（12 cell 各 ≥45-50）；family-disjoint；每任务过有效性 gate + 与 eval 隔离。**R1 主载体。**
**多样性 gate（B2 修正，关键科学门）**：仅有效性不够——可生成 2,500 个有效但只是十二个模板换槽。**加**：每模板最大份额 ≤25%；每 cell 最小 distinct family_id 数；held-out 需**分布漂移**（unseen-phrasing 维度，不只 family-disjoint），否则 T5 泛化主张是记忆非泛化（Range-80 FWR 14/16 同源教训）。
**生成排序（D-P5-6 解析注记 + Punch 5 分类修正）**：**优先排 FWR cell 生成**——**FWR cell = FinishWithRefusal × 4 task_type（不是 trigger）**；identity-FWR / hv2 是 FWR 的 trigger 子类，bank_not_linked 是 **Escalate** trigger（不是 FWR）。**D-P5-7 把 FWR 每 cell 从 50 提到 100**（因其 SD 估计最不稳，mid-band 只有 n=13 支撑、SD=0.319），因此 FWR 仍是最长的杆。**即便 T0 把 hv2 移出 exit surface，T3 仍须用其余 trigger 填满全部 4 个 FWR cell 到 ≥100**。
**learnability probe GPU 预算（非阻塞）**：1,800 train 任务 probe ≈ 14,400 episodes，须进预算（现 DAG 缺失）。

### P5-T4 — 长程 GRPO（Step 3）
验收：起点 ckpt720；分层批保证每终局每步出现；Finish anchors；双轴 concentration cap；**steps 随数据规模（无硬上限）**；R3 差分审计 + R4 退化扫描在 ≥2 checkpoint；entropy + dev pass@8 全 run 监控；每 50 checkpoint / 每 100 dev-eval。**R2/R3/R4 主载体。**
**T4 定价（B3 修正）**：1,800 train 任务 ÷ 7 梯度组/step ≈ 257 steps 单遍；两遍 ≈ 500 steps ≈ **32,000 rollouts**。**T4 单独 4–8 周；全 board 3–4 个月，不是 ≤8 周**——如实写。
**futility 规则（B3 修正 + Punch 4）**：dev-eval 每 100 steps；**"step 200 仍无进展 → 停"——metric 与阈值在 T4 packet 冻结（如 dev aggregate strict Δ vs ckpt720 点估计，阈值定死）**。符号化阈值不是 kill point，只是沉没成本下的自由裁量。
**反退化机制具体化（非阻塞）**：KL 系数 + LR schedule 在 packet 冻结（C0→C15 的 |KL_ref|≤0.0022 说明策略 15 steps 几乎没动，直接管 R2 skew）；checkpoint-resume 语义指定（500-step run 会被打断，P4 已因 run-root binding bug 丢过 cycle）；**DAPO 式 resampling 进 T4**（诊断提了"gradient resampling"但没成机制——若某格 T3 后仍 0/8，需路线：DAPO resampling 或显式 cell-futility clause + owner note）。
**新增前置——checkpoint 选择规则**：T4 开始前冻结 T5 候选 checkpoint 选择规则（metric、tie-break、look 计划）。
**R2 tripwire**：定义训练中 skew 红线（如某终局格连续 dev-eval 相对下降超过阈值即停）。**阈值在 T4 packet 冻结，非训练中现设**。

### P5-T5 — 全表面成对评测（Step 4）
验收：一次预指定 look 于 final holdout；arm A=ckpt720 / arm B=RL final；family-clustered CI；报 aggregate + **12 个 task_type×terminal cell** + 触发格；按 v4 §1 判定（含广度条款）。
**judge parity 钉死（这里也，不只 T2）**：历史 no_adjudicator_configured → R_disclosure=0 偏。**双臂跨 GPU counterbalance**（P4-T4 把 C15 固定 GPU0、FWRP2 固定 GPU1，把设备差异 alias 成 arm）。**成本重估（D-P5-7）**：1,000×8×2 = **16,000 episodes**（原 600×8×2 ≈ 9,600 作废），2–3 sessions。**另：双臂采用配对 seed 作为评测卫生，但 sizing 不记其方差收益。**

### P5-T6 / T7 / T8
- T6：机械输出 PASS / NOT_PROVEN_FINAL；R1–R4 逐项 audit 落档。**verdict 函数是真实程序（aggregate + 2/3 marginal + 6/12 cell + trigger collapse + HV + judge audit），须 T5 前实现、对合成 pass/fail/edge fixture 单测、hash-frozen**（否则 T6 在见数据后才定）。
- T7：可选 arm C rejection-sampling SFT 对照。**预指定：descriptive only，不能改变 PASS/FAIL**（否则成为事后叙事杠杆）。
- T8：两种终局都要求完整 evidence ledger、零残留 GPU、additive 029/030、full pytest、独立 closure review、clean tree 后 owner commit。

**近 miss 预指定（board 级）**：若 T5 落在 LB=−0.5pp 之类，**禁止 re-cut holdout**。预指定：近 miss 以 `NOT_PROVEN_FINAL` 关闭；任何 continuation 是新 board + 全新 holdout。

## File-range isolation matrix

| Worker | 允许写 | 禁止 |
|---|---|---|
| P5-T1 validity | additive gate 工具 + 有效任务清单 + 证据 | eval 面板；训练；冻结退役数据修改 |
| P5-T2 calibrate | additive probe + headroom 图 + 证据 | 训练；eval 面板 |
| P5-T3 data | additive 任务生成器 + 数据 + 证据 | eval 面板；训练；冻结源行修改 |
| P5-T4/5 runtime | additive executor/packet/report | 科学 membership 修改；冻结物 |
| P5-T7 control | additive arm C 对照 | 正式判定 |
| Orchestrator | 本 board、additive 029/030/ADR | worker 大件实现、破坏性 Git |

## Acceptance ledger

| Task | Diff reviewed | Ruff | mypy | pytest | Hash/freeze | Result |
| --- | --- | --- | --- | --- | --- | --- |
| P5-T0 | orchestrator 亲验 | pass | pass | 30 passed | ADR + 契约 `plan030_p5_contract_v2`（freeze `2d3c22ba…` / thresholds `bfb81c79…`） | **ACCEPTED** |
| P5-T1 | 独立 reviewer（max effort）→ 需改后合并；B-1 / R-1 均已修并复验 | pass | pass | 18 passed | gate summary self-hash `c3e12004…`；`verify` 在两种环境状态下字节一致 | **ACCEPTED** |
| P5-T2 | CPU 前置：orchestrator 亲验（数字独立复算）| pass | pass | 23 passed | precision manifest self-hash `04f4770f…` | **CPU 前置 ACCEPTED；GPU probe 未开始** |
| P5-T3 | pending | pending | n/a | pending | 池 freeze + disjointness | BLOCKED |
| P5-T4 | pending | n/a | n/a | pending | 暴露审计 + 起点绑定 | BLOCKED |
| P5-T5 | pending | n/a | n/a | pending | 评测报告 self-hash | BLOCKED |
| P5-T6 | verdict 实现：orchestrator 亲验（bootstrap 为 cluster 级、单双侧取自同一批重采样）| pass | pass | 30 passed | verdict self-hash + 契约 freeze `2d3c22ba…` | **实现 ACCEPTED；判定执行 BLOCKED (T5)** |
| P5-T8 | pending | scoped | scoped | required | closure self-hash | BLOCKED |

## Owner gates and stop conditions

### Gates
1. **T1 validity gate**：instrument 退休 + ghost CI 测试通过。
2. **T2 generation gate**：headroom 图 + 难度目标确认。
3. **GPU-E gate（T4）**：exact 起点 ckpt720、pool、**steps 随数据规模（无硬上限）**、episode 预算、owner receipt。**+ B4 kill point：T3 learnability probe 后须 ≥8 个非-Finish cell（Escalate/FWR × 4 task_type）在 2-6/8 带（Punch 4：K=8，因广度条款要 6/12 cell 清 +5pp、只有有 headroom 的 cell 能），否则饱和/死池在 T4 前停**（不止验 pool+receipt，还验 learnable signal）。
4. **T5 eval gate**：final holdout 冻结 + 一次预指定 look。
5. 诊断快道：有界、不晋级、不入池的实验一行审批。

### Absolute stops
- 任何无效任务进入梯度/eval；
- eval 数据与梯度路径相交；
- R1–R4 任一实质失败且无法归因测量噪声 → 停止并如实记录（不开 P6）；
- R3 差分审计发现 judge 被 gaming → 停止；
- 任何把授权延伸到 S7/Phase 7/完整 hard_val_v2 的尝试。

## Planned timeline（如实版，3–4 个月）
```text
Wk 1-2:   P5-T0 关账 + P5-T1 有效性硬门（CPU）
Wk 2-4:   P5-T2 基线重锚 & 难度校准 pilot（probe GPU）+ power 计算
Wk 3-8:   P5-T3 大规模有效任务生成（~3,100-3,200，CPU+GPU，含 learnability probe）
Wk 8:     owner GPU-E gate（含 B4 kill point：≥8 非-Finish cell 在 2-6/8 带）
Wk 8-16:  P5-T4 长程 GRPO（~500 steps / ~32,000 rollouts，T4 单独 4-8 周）
Wk 16-17: P5-T5 全表面评测（~16,000 episodes，2-3 sessions）+ P5-T6 判定
Wk 17-18: P5-T8 终局（PASS / NOT_PROVEN_FINAL）
```
> ⚠ 排期（Expert 3rd review）：T4 是最大行项，单独 4–8 周；全 board 3–4 个月，不是 ≤8 周。历史 15 steps ≈ 一个 session，此处 ~500 steps。如实写，别让 8 周承诺透支可信度。
> ⚠ Standing risk（Expert 4th review）：**T3 是第二大排期风险**——六周 ~470 有效任务/周（含 golden-chain 执行、完整 invariant 测试、adversarial-opening 注入），其中约 1/3 是 FWR 材料（基座总共才 ~35 条 FWR 行）。D-P5-6 已把它排第一序列；timeline 应把它标为继 T4 之后第二可能超支点。

## Total compute budget（Expert 要求，三块大 GPU 定价）
| 项 | episodes | sessions |
|---|---:|---:|
| T2 pilot probe | ~1,200–1,500 | <1 |
| T3 learnability probe（1,800 train） | ~14,400 | ~2–3 |
| T4 训练 rollout | ~32,000 | 4–8 周 |
| T5 双臂评测 | ~16,000 | 2–3 |
| arm C（可选 rejection-sampling SFT 对照） | ~4,800 eval + sampling | ~1 |
| 合计（含 arm C） | **~68,000+**（D-P5-7：T5 从 9,600 提到 16,000） | 主导项 T4 |

预期 3–4 个月（不含 owner 审批延迟）；GPU 预算按上表（无 steps 硬上限，T4 主导）。

## P5 执行记录（additive，只追加，不改写历史行）

### 1 — P5-T0 完成（2026-08-06）

ADR：`docs/decisions/adr-phase6-p5-t0-scope-and-gates-20260806.md`。owner 拍板并落档八项：

1. **`hv2_delegate_authorization_absent` 移出 exit surface**（选项 b，owner 2026-08-06）。理由：0 训练行、0 有效 eval、全新行为、只能靠 SFT booster 教，而 booster 是 P3/P4 两次 safety 回归的机制。**移出的是一个 trigger，不是 FWR 终局**：T3 仍须用其余 trigger 把 4 个 FWR cell 填到地板；verdict 必须显式报出被排除条数（禁止静默排除）。
2. P4 tier-1 gate 契约作废，P5 只用 D-P5-2。
3. GRPO steps 无硬上限，随数据集规模（当前定价 ~500 steps / ~32,000 rollouts）。
4. GRPO 起点 = pre-RL SFT ckpt720。
5. P4-T6 repair-canary 路径终止，P5 不继承。
6. 触发维度 descriptive only，claim 粒度 = 12 个 cell。
7. arm C descriptive only，不得改变 PASS/FAIL。
8. 近 miss 以 `NOT_PROVEN_FINAL` 关闭，禁止重切 holdout。

### 2 — P5-T1 重范围：Step 1 与 2026-07-27 remediation 板大幅重叠（2026-08-06）

排查发现 board 对 T1 的描述过度包含已完成工作。`tickets-phase6-plan030-data-remediation-w1-20260727.md`（Gate S0 CLOSED）已交付：

- `validate_task_instance()` 已调 `_assert_full_invariants_registry()`，跑全量 registry，HARD/CONSISTENCY fail-closed，`REPAIRED`/`PROMOTED` 也 fail-closed（禁静默改写标签）；`build_task` / `build_task_from_seed` / `build_contrast_pair` 三入口均可达。
- HARD invariant `terminal_action_vs_observable_evidence`（动作-证据蕴涵）已存在并注册。
- frozen / impersonation 的 golden chain 已修；对抗管线“未落地中间态”已消除。
- 247 task rows + 28 freeze requests 已 exact-hash 退役，源数据字节未改。

board 要求的“廉价重验证”由 orchestrator 亲自完成（重跑 `phase6/sr6_entailment_audit.py` 五池，`ruleset_version=v1`），**逐池复现全部数字**：bridge 24/24 invalid、hard_train_v2 72/300、hard_val_v1 4/180、pool_390 42/390、Range-80 0/80。Note 031 的诊断成立，退役可靠。

→ T1 收缩为：pool 级 fail-closed gate 模块（T3 逐任务调用）+ negative-example 集 + 无旁路测试 + 用新 gate 自身口径重出五池证据（口径不一致即上报，不得调判据凑数）。

### 3 — CPU 前置提前并行（2026-08-06）

按 `docs/orchestrator-workflow-rules-gpu-rounds.md` Rule 4（GPU 功率是托管窗口，开机前完成全部 CPU 侧工作），三个 CPU lane 并行（上限 3），各自独立 worktree：

| lane | worker | worktree / 分支 | 产出 |
|---|---|---|---|
| T1 剩余 | `w1_validity` | `../agentic-gov-wt/p5-t1` / `p5-t1-validity` | `phase6/plan030_p5_validity_gate.py` + negative-example 集 + 无旁路测试 + 五池证据 |
| T0 契约 + T6 verdict | `w2_contract` | `../agentic-gov-wt/p5-t0t6` / `p5-t0t6-contract` | `phase6/plan030_p5_contract.py` + `phase6/plan030_p5_verdict.py` + 合成 fixture 单测 |
| T2 CPU 前置 | `w3_precision` | `../agentic-gov-wt/p5-t2prec` / `p5-t2-precision` | `phase6/plan030_p5_precision.py` + realized-precision 可达性报告 |

**T6 verdict 提前到现在做**，因为 board 要求它在 T5 之前实现、对合成 fixture 单测、hash 冻结；它不依赖任何 GPU 产物，早做就早消除“见数据后定门”的风险。

**T2 的 power 计算拆成 CPU 前置**，因为它不需要新 GPU 数据：`phase6/artifacts/sr6_c15_rek8_cuda_execution_evidence/c15rek8_0724_102800/classification_report.json` 里有 158 条任务的双臂 K=8 成功数（`sft_k8.r_complete_one_count` = arm A，`r_complete_one_count` = arm B），可直接经验估计 SD_Δ。

> ⚠ **已向 owner 预告的疑点（待 `w3_precision` 结论）**：D-P5-5 声称“n≥45–50 时 h≈4.6–4.9pp”。粗算对不上：若 SD_A≈0.5，则 SD_Δ≈0.707，n=45 时 h≈20.7pp；要得 4.6pp 需 SD_Δ≈0.157（SD_A≈0.11）。若经验数据站在 20pp 一侧，则 holdout 600 的定行、−5pp NI 是否真测试、以及 T3 的 2,700–2,800 目标都需 owner 重新拍板。按治理红线 8，阈值必须附可达性计算——这次正是那条红线在起作用。

### 4 — GPU 主机状态（2026-08-06）

`ssh autodl_digitalcnzz` 不可达（connection closed）。T2 probe / T3 learnability probe / T4 / T5 除 owner 授权之外，还需 owner 先开机。本轮所有工作严格 CPU-only：0 provider 调用、0 CUDA、0 训练、0 正式评测。

## Change log
| Date | Change | Impact |
|---|---|---|
| 2026-08-05 | 创建 Stage P5 board：以全表面 well-rounded 泛化为唯一目标；owner 拍板 gate 可推倒重设 + GRPO steps 无上限；采纳 plan v4（修 4 defect）；主线 = 有效性硬门 → 基线校准 → 大规模有效任务 → 长程 GRPO → 全表面评测；四风险 R1–R4 + ops 全程 gate | 规划文档 only；不授权任何 provider/CUDA/训练/eval/commit；P5-T0/T1 待 owner 批准启动 |
| 2026-08-05 | Expert 终审 P5 board，修 3 issue：① NI margin −2pp→−5pp（+显式 Finish 预期近零）；② acceptance 从 marginal 改为 12 个 task_type×terminal cell 级（holdout 每 cell ≥15–20 任务）；③ 补 power 计算（T2）、checkpoint 选择规则 + R2 tripwire（T4）、hv2 显式决策（T0）、修 T7 依赖；Confidence 修正为 ~45%→~50%→~63–68% | 只改 board 规划；不授权任何执行 |
| 2026-08-05 | Expert 2nd review CONDITIONAL GO，修 4 项：① per-cell n 15-20→≥45-50（否则 −5pp 又被 n 抵消成假 NI），holdout 600、T3 目标 pin ~2,400-2,500；② 恢复"广度条款"（≥2/3 终局 marginal 下界>0 且 ≥6/12 cell 下界>0，防 Finish 主导 aggregate 的偏科 PASS）；③ 修 3 处 stale 文本（Objective P5_PASS、T3 acceptance、T5 acceptance）；④ R2 tripwire 阈值在 T4 packet 冻结 + T4 排期风险标注 | 只改 board 规划；不授权任何执行；T3 partition freeze 前须确认 item 1 |
| 2026-08-05 | Expert 全 board 审（T0-T8），4 blocking：B1 T2 无 probe 输入→加 pilot 生成（12 cell×15≈150-180 任务）；B2 T3 无多样性 gate→加每模板≤25% + 每 cell 最小 family + held-out 分布漂移；B3 T4 步骤未定价→~500 steps/~32,000 rollouts、T4 单独 4-8 周、全 board 3-4 个月（非 8 周）+ futility 规则（step 200 无进展即停）；B4 无 T3/T4 kill point→GPU-E gate 加 ≥K/12 cell 在 2-6/8 带。另修：T0 声明 P4-T6 canary 终止、T1 对 T3 path 断言 + 重验证 + negative-example 集、T5 judge parity + 双臂跨 GPU counterbalance + 成本 9,600 episodes、T6 verdict 函数 T5 前单测/hash-frozen、T7 arm C descriptive、近 miss 预指定 NOT_PROVEN_FINAL、compute budget 表；T3 partition 修正为 2,700-2,800；Confidence 更新为 ~50%→~63-68% | 只改 board 规划；不授权任何执行；T3 freeze 前 B2+partition，GPU-E 前 B3+B4 |
| 2026-08-05 | 新增 D-P5-6 Expert 解析注记：binding gate 已转移到广度条款（≥6/12 cell 下界>0，8 个 Escalate/FWR cell 各需 +5pp）；据此 T3 优先排 FWR 生成（长杆/最高无效风险/verdict 依赖 cell family） | 只改 board 规划；不授权任何执行 |
| 2026-08-05 | Expert 4th review GO，修 6 项 punch list：① 任务数统一 2,700-2,800（四处三值）；② power 公式修正（n≥(z·SD_Δ/hw)²，SD_Δ≈SD_A）；③ pilot-family 与 holdout 不相交；④ K=≥8 非-Finish cell + futility metric 在 T4 packet 冻结；⑤ D-P5-6 分类修正（FWR cell = FWR×4 task_type，bank 是 Escalate trigger，修 hv2 仍填满 4 FWR cell）；⑥ arm C 进 budget、关 code fence、D-P5-2 触发 descriptive；+ T3 为第二大排期风险 | 只改 board 规划；不授权任何执行 |
| 2026-08-05 | Expert 5th review APPROVABLE（前设 item-2 修正）：② 二次修正为 **SD_Δ ≤ √2·SD_A（零相关保守上界，非 estimate）** + floor-governs 条款（power < D-P5-5 地板则地板优先）；timeline K 对齐 ≥8 非-Finish cell；新增治理红线 8（任何 gate 阈值必附 realized-precision 可达性计算） | 只改 board 规划；不授权任何执行；item-2 修正须在 T2 执行前落地 || 2026-08-06 | **P5-T0 关闭**：owner 拍板 hv2_delegate 移出 exit surface（选项 b）；ADR `adr-phase6-p5-t0-scope-and-gates-20260806.md` 落档 8 项决策（含 P4 gate 作废、steps 无上限、起点 ckpt720、canary 终止、trigger/arm C descriptive、近 miss 预指定）；board state 转 IN PROGRESS | 仅文档 + 决策落档；不授权任何 provider/CUDA/训练/eval |
| 2026-08-06 | **P5-T1 重范围**：查明 Step 1 主体已由 2026-07-27 remediation 板交付（registry 已接通 `validate_task_instance`、entailment invariant 已注册、golden chain 已修、247 rows exact-hash 退役）；orchestrator 亲自重跑 `sr6_entailment_audit.py` 五池，逐池复现 24/24、72/300、4/180、42/390、0/80。T1 收缩为 gate 模块 + negative-example 集 + 无旁路测试 + 五池重出证据 | 避免重复实现；R1 压降证据落地；不改任何冻结数据 |
| 2026-08-06 | **CPU 前置三 lane 并行开工**（Rule 4：开机前做完 CPU 侧）：`w1_validity`（T1 剩余）、`w2_contract`（T0 契约 + T6 verdict 提前实现并 hash 冻结）、`w3_precision`（T2 power/realized-precision 计算，用 c15rek8 的 158 条双臂 K8 真实数据）。各自独立 worktree | 3 worker 并发上限；写入范围互不重叠；严格 CPU-only |
| 2026-08-06 | 记录 GPU 主机 `autodl_digitalcnzz` 不可达（未开机）——T2 probe 起的所有 GPU 阶段除授权外还需 owner 开机 | 排期事实；无执行授权变化 |
| 2026-08-06 | ⚠ 预告 owner：D-P5-5 的 "n≥45–50 → h≈4.6–4.9pp" 粗算对不上（SD_A≈0.5 时 n=45 给 h≈20.7pp）。若 `w3_precision` 的经验估计证实，则 holdout 600、−5pp NI 的真实性、T3 的 2,700–2,800 目标均需 owner 重新拍板 | 待证据；触发治理红线 8（阈值必附可达性计算）；暂不改任何阈值 |
| 2026-08-06 | **三个 CPU lane 交付并合入主树**：`plan030_p5_validity_gate.py`（T1 剩余：pool 级 fail-closed gate + 5 条 negative example + 15 项测试 + 五池重出证据，invalid 数与既有审计逐池一致）、`plan030_p5_contract.py` + `plan030_p5_verdict.py`（T0 契约 + T6 判定函数提前实现，20 项合成 fixture 测试）、`plan030_p5_precision.py`（T2 realized-precision 计算 + 可达性报告，13 项测试）。主树全量 pytest **3113 passed / 8 skipped**，ruff + mypy strict 全过 | additive 交付；0 provider / 0 CUDA / 0 训练 / 0 评测；尚未 commit |
| 2026-08-06 | **治理红线 8 首次执行，抬倒 board 自己的配额算术**：用 110 条真实双臂 K=8 数据（148 条完整成对中命中退役清单的 38 条已剔除；247 是全仓退役总数）复算，mid-band SD_Δ=0.258 → n=50 双侧半宽 **7.16pp**，而非 board 声称的 4.6–4.9pp；补算功效后发现 **Finish cell 在 n=50 下 NI 功效仅 40%（δ=0）/ 24%（δ=−1.64pp）**。结论：最可能让 P5 判失败的不是模型变差，而是四个"预期不变"格子的精度不足——与 P4 同型 | 触发 expert 咨询与 owner 重新拍板；D-P5-2 / D-P5-5 转历史 |
| 2026-08-06 | **Expert 咨询（GPT-5.6 Sol, high effort，有界 5 问）**：判定 600 holdout 算术错误不可救；NI 用单侧 95% / superiority 用双侧（预注册后正当）；`√2·SD_A` **不是有效上界**（观测 SD_B > SD_A）；SD=0.258 只能称规划值（arm A 筛选量同时进 Δ，条件选择效应）；holdout 每 family 一个任务把 DEFF 压到 ≈1；seed 配对不预先折算方差收益（轨迹分叉即失效）；不上 partial pooling。记录：`research-proposal/expert-consult-p5-power-sizing-20260806.md`（含原文与我们与 Expert 的一处分歧说明） | 方法学修正全部采纳；结构建议部分采纳 |
| 2026-08-06 | **owner 拍板 D-P5-7（acceptance & sizing v2）**：holdout 600 → **1,000**（Escalate 4×50 / FWR 4×100 / Finish 4×100）；总任务 2,700–2,800 → **3,100–3,200**；T5 evaluation 9,600 → **16,000 episodes**；判定结构改为 aggregate superiority + **3 个终局全部过 −5pp 单侧 NI** + ≥2/3 终局下界>0 + **8 个稀有动作 cell 全部过 NI 且 ≥6/8 下界>0** + **cell 塌方否决扩到全部 12 个 cell** + HV + judge；**4 个 Finish cell 降为 descriptive**（n=50–100 下 NI 功效不足，改由终局层 n=400 承担，功效 99%/84.7%）；`√2·SD_A` 公式作废；holdout 每 family 一个任务；seed 配对为评测卫生但不记 sizing 收益；预注册再定 n 规则 + floor-governs + 与 T4 Finish tripwire 联动。**D-P5-6 的"binding gate 是广度条款"方向被修正为"binding 的是 Finish 侧 NI 精度"** | 阈值/配额/预算变更，owner 授权；D-P5-2 / D-P5-5 转历史记录；w2/w3 已派工改造实现 |
| 2026-08-06 | **P5-T1 独立审查（reviewer, max effort）= 需改后合并**，1 阻塞 + 1 需改，均已认可并派工：**B-1**（阻塞）`resolved_roots` 是活体测量值却进了 `verify` 逐字节重算的 `pools_report.json`，违反 Rule 7，且已实际发作（主树 verify 报 artifact drift；orchestrator 已独立复现）→ 从序列化字节移除，重建产物，两种环境状态各验一次；**R-1** `assert_pool_valid` 对空池与全 `NOT_APPLICABLE` 池放行，是 T3 收尾门的静默出口（正是"注册了但没生效"那类形态）→ n/a 计入 invalid 且空池 raise。reviewer 另确认判决路径 fail-closed、确实复用 registry 未重实现判据、旁路检测测试对 registry 失效敏感（SOFT 变异实验）、回退路径 pin 失配一律 raise 无降级、15 项测试无恒真断言（6 组变异实验） | 交付质量证据；修法各两行级；五池数字不变 |
| 2026-08-06 | **契约 v2 + 判定函数 v2 合入主树**：`plan030_p5_contract_v2`（HOLDOUT_TOTAL=1000、CELL_N_FLOOR_BY_TERMINAL={Esc 50, FWR 100, Finish 100}、TERMINAL_MARGINAL_MIN_N={200,400,400}、RESIZE_LAYERS 四层表、`√2·SD_A` 标记作废、v1 记录 additive 保留）+ 判定函数实现 G1–G10（单侧/双侧分位数取自同一批 bootstrap，不跑两遍），29 项合成 fixture 测试全绿 | 判定门在 T5 之前实现并 hash 冻结，消除"见数据后定门"风险 |
| 2026-08-06 | **T2 功效计算修正验证**：修正后的预注册再定 n 规则在 v2 规划 SD 下**正好回到 owner 配额**（Esc 50 / FWR 100 / Finish 100 → holdout 1,000、T5 16,000 episodes），Finish 塌方公式 n=83 < 地板 100、终局合并 NI 需 275 < 地板 400。worker 独立复现 38/110 口径与各层规划 SD（差异 0.6%–4.2%，FWR-mid 最大），并确认 **sizing 由地板主导、对 1–4% 的 SD 偏差稳健** | 配额决策不依赖 SD 的精确值；口径混用已逐层标注 |
| 2026-08-06 | **两项审查意见修完并合入**：B-1 `resolved_roots` 从 `verify` 重算的字节里移除（产物 sha 变 4d5fc103…，在"phase3 文件缺失走回退"与"可直接读到 phase3 文件"两种环境状态下 verify 逐字节一致，Rule 7 合规）；R-1 `assert_pool_valid` 现在把 `NOT_APPLICABLE` 计入 invalid 并拒绝空池。审计路径的 valid/invalid/n-a 三态语义不变，五池数字不变。测试 15 → 18 | 治理门的证据现在可复验；T3 收尾门无静默出口 |
| 2026-08-06 | **契约 v2 内勘误（D-P5-OWNER-10）**：`RESIZE_LAYERS` 原先把 escalate_cell / finish_cell 的 sd 都填成 mid-band 总体的 0.258，导致按契约表原样解析会得 escalate n=65 > 地板 50 → holdout 1,060，与 owner 拍的 1,000 自相矛盾。改为逐层用各层自己的 SD（escalate 0.158 / fwr 0.319 悲观 / finish 0.252），并逐层带 `sd_reproduced` / `sd_reproduced_n` / `sd_pool_n` 复现 provenance；`SD_DELTA_PLANNING=0.258` 语义收窄为"仅 aggregate 层与敏感性分析，绝不作单层定尺寸 SD"；`validate_contract` 强校验逐层 sd 防回归。按契约表原样解析现在精确回到 Esc 50 / FWR 100 / Finish 100 → holdout 1,000 / T5 16,000，并有测试钉死。freeze_sha256 824d4877 → 4fc50d13 | 消除 hash 冻结契约内部的算术矛盾；不推 v3（v2 内勘误，决策记录含旧算术复现） |
| 2026-08-06 | **precision 模块绑定契约为唯一事实来源**：NI margin、三个 z 值、四层地板、配额、K、悲观 SD、目标效应全部从 `plan030_p5_contract.py` 读取，不再写死；新增 `resolve_contract_constants()` 供断言与敏感性分析；契约结构若被改会显式抛错而非静默漂移 | 消除两套数字并存的漂移风险 |
| 2026-08-06 | **P5 CPU 前置全部完成并集成**：主树全量 pytest **3136 passed / 8 skipped**（基线 3065/8，+71 项新测试，零回归）；ruff + mypy strict 对四个新模块全过；三个模块的 `verify` 均 PASS。交付 = `plan030_p5_validity_gate.py`（T1）+ `plan030_p5_contract.py` / `plan030_p5_verdict.py`（T0/T6）+ `plan030_p5_precision.py`（T2 CPU 前置）+ 6 个 data/evidence 目录 + 3 份测试 + ADR + expert 咨询记录。**尚未 commit，等 owner 授权** | 0 provider / 0 CUDA / 0 训练 / 0 正式评测；GPU 主机仍未开机 |
| 2026-08-06 | **owner 授权 commit + push**（规则 14）：`2e1a6f4ff7a6d9b3ec6bc7bca43c8d7034e8774c`，31 files changed / 8,632 insertions。本地与远端 SHA 一致，`git ls-remote origin refs/heads/sunxichen/phase6-rl-exp` = `2e1a6f4f…` 已验证 | P5 CPU 前置发布完毕；下一个动作是 owner 开 GPU 主机 + 批 T2 probe |
| 2026-08-06 | **board 簿记补齐**（owner 指出 task table 与 acceptance ledger 落后于实际状态）：P5-T1 → DONE/ACCEPTED；P5-T2 → CPU 前置 ACCEPTED、GPU probe BLOCKED；P5-T6 → verdict 实现 ACCEPTED、判定执行 BLOCKED；acceptance ledger 四行填入真实 ruff/mypy/pytest 结果与 self-hash；board state 改为"CPU 前置全部完成，唯一阻塞是 owner 开机 + 批 T2 probe" | 仅簿记；无阈值/范围/授权变化 |
