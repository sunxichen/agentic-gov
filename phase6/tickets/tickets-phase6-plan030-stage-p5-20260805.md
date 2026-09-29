# Plan 030 Stage P5 Task Board — 全表面 Well-Rounded 泛化（有效性修复 → 大规模有效任务 → 长程 GRPO → 全表面评测）

> 日期：2026-08-05
> 上游：`research-proposal/phase6-exit-and-good-model-strategic-plan-20260805.md`（v4）· `research-proposal/expert-consult-20260805.md` · `research-proposal/expert-review-p5-plan-20260805.md` · `research-proposal/expert-consult-p5-power-sizing-20260806.md` · Note 031（`docs/experiment-notes/031-independent-root-cause-review-20260726.md`）· ADR `docs/decisions/adr-phase6-p5-t0-scope-and-gates-20260806.md`
> 上游数据证据（**与规划文档区分：这些是测量产物，board 的配额与风险判断直接依赖它们**）：`phase6/artifacts/plan030_sft_coverage_audit_evidence/out/coverage_matrix_report.md`（+ `coverage_matrix.json`，训练侧逐 cell 供给）· `phase6/artifacts/plan030_p5_t1_validity_gate_evidence/`（任务池逐任务有效性判决）· `phase6/artifacts/plan030_p5_t2_precision_evidence/`（realized precision / 功效 / 再定 n）
> 基线：P4 关闭后（`PHASE6_EXIT_NOT_PROVEN_FINAL`，口吻见 §5）
> Board state：**T3b DONE / ACCEPTED（B4 8/8 PASS）**。**P5-T4 E5 CLOSED**（ckpt **0500**；E5 训 401–500 + 500 96-look `PASS_STEERING_96`，+30.1pp 0.543→0.844）。100/200/300 look `PASS_VERIFY`；R3/R4@200 PASS；400 96-look `PASS_STEERING_96` + R3/R4@400 PASS。**2026-08-18 owner 决策：dev-HV 门改为 episode 级口径（any-of-8 降为诊断）+ 完全跳过 0500 full-300 确认、直接进 T5**（决策记录 `handoff/p5_t4_decision_hv_gate_episode_and_skip_full300_20260818.md`；独立 expert Sol 复核 + orchestrator 量化：0500 episode HV 2/768=0.260%，95% CI 上界 0.938%<1%）。`r3_r4_jra_clean` 仍 false（选择器豁免后不阻塞 T5）。T5 = 1,000 holdout×K8×2=16,000 eps 待建执行包；E6 / R3-R4@500 / full-300 confirm **未签**。**主机已关机**（待 T5 receipt 签字后开机）。交接：`phase6/handoff/p5_t4_handoff_e5_look500_complete_20260818.md` + 决策记录如上。
> 目标（owner 拍板）：**全表面 well-rounded 泛化** = 在 (task_type × 终局动作 × 触发类型) 完整格子上，训练泛化的 agentic RL 模型，在有效 held-out 上全部达标、无偏科、无塌方、HV 不升。



## Owner 关键决定（本 board 的授权前提，必须体现在全程）

1. **exit 契约 / gate 可推倒重设**：旧的 tier-1 gates（HV≤+0.5pp、format≥0.0pp、MDE≤1.5pp、"well-rounded 7 门联合"）被 expert 判为**算术上不可过**（HV 门在 0.21% 基线下 floor-effect 不可达；format 门要求显著改进）。owner 明确这些只是中间代理，**不代表真实目标，可重设**。本 board 的 gate 一律采用 v4 §1 的 well-rounded acceptance（见 §D-P5-2），**禁止沿用 P4 的不可过契约**。
2. **GRPO 总 steps 无硬上限**：owner 未设 steps 上限。本 board 的 training steps **按最终有效数据集规模设定**（Step 2 生成 ~2,700-2,800 有效任务 → Step 3 steps 随数据量），不是固定的 50/100/200。任何地方不得把它当 ceiling 写死。
3. 唯一真实目标 = **合理科学地、满足研究叙事地训练出泛化的 agentic RL 模型**（真实、统计显著、held-out、well-rounded，非偏科非坍缩）。
4. `HANG_DUMP_SECS=0` **为后续训练默认**（owner 2026-08-14）：E2 多次 `rc=139` 与周期 faulthandler dump（`HANG_DUMP_SECS=600`）高度相关；E2 末段关 dump 后从 0161 跑到 0200 未再炸。**E3 及以后任何 ART/GRPO 训练波次**（含 resume）默认 `HANG_DUMP_SECS=0`，写进该波次 `print-env` / launch env，禁止默默改回 600。需要 dump 诊断时另开一次性窗口，不得作为正式训练默认。
5. **Look 必须落完整轨迹**（owner 2026-08-15）：step-100/200 只落了 0/1 flag，R3/R4 无法从盘上取对话。此后任何 look / 补抽：`full_trajectory` sidecar 默认写入 `trajectories/`；**valid episode 缺 sidecar 则 fail-closed**。sidecar 不进 pair/monitor 计分。不把 ART 训练 parquet 当 look 轨迹。
6. **R3/R4 面板不因** `DRAFT_NOT_FROZEN` **重采**（owner 2026-08-15）：接受 deepseek-v4-flash 作 R3 独立审稿人；接受 96 题确定性草案（选题未看 look 分数）作为本轮 R3 **和** R4 面板。不要求 look 前哈希预注册，不为此重采新 96。R4 仍须在现有 192 条上补齐非空事件流并完成扫描/盲审。
7. **R4 盲审接受 deepseek-v4-flash**（owner 2026-08-15）：与 R3 相同，两个独立 LLM reviewer 替代人类。未授权 E3。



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
- 覆盖矩阵**按 board 的 gating 轴（task_type × terminal）重新汇总**（additive，2026-08-07；上一行是按 terminal × trigger 轴的原始汇总，两者都成立）：训练行 base+booster = abq×Esc **0** / abq×Finish 385 / abq×FWR **7** / lrq×Esc 407 / lrq×Finish 678 / lrq×FWR 86 / purchase×Esc 230 / purchase×Finish 356 / purchase×FWR 103 / rent×Esc 306 / rent×Finish 1532 / rent×FWR 31。
  > ⚠ **口径教训**：覆盖审计按 `terminal × trigger` 汇总，而 D-P5-7 的 gate 按 `task_type × terminal` 判定。轴不一致导致「abq×Escalate 训练行 = 0」这个决定 B4/G5 的事实虽然一直在仓库里、也一直被本 board 引用，却到 2026-08-07 才被看见。**以后引用测量产物时，汇总轴必须与被 gated 的轴一致。**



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


| #   | 风险                        | 类型        | 压降         | 归口任务                                              |
| --- | ------------------------- | --------- | ---------- | ------------------------------------------------- |
| R1  | 有效任务生成不可靠                 | auditable | →0.92–0.95 | T1/T3                                             |
| R2  | 长训练下增益 skew               | empirical | →0.85–0.88 | **T4 训练中 tripwire + T5/T6 判定（Expert 修正：检测点在 T5）** |
| R3  | disclosure judge 被 gaming | auditable | →0.92–0.95 | T4（差分审计）                                          |
| R4  | frozen simulator 长程不 hold | empirical | →0.85–0.88 | T4                                                |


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


| 终局                | 每 cell n | cell 数 | 小计        | 定这个数的依据                                                                    |
| ----------------- | -------- | ------ | --------- | -------------------------------------------------------------------------- |
| Escalate          | 50       | 4      | 200       | superiority @+9pp 功效 98.1%（SD=0.158）                                       |
| FinishWithRefusal | 100      | 4      | 400       | 用悲观 SD=0.319（mid-band n=13）时 +9pp 需 n≈99                                   |
| Finish            | 100      | 4      | 400       | cell 层只做 descriptive + 塌方否决；终局层合并 n=400 使 NI 功效 99%（δ=0）/ 84.7%（δ=−1.64pp） |
| **合计**            |          | 12     | **1,000** |                                                                            |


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


| #   | 判据                    | 规则                                                       | 方向     |
| --- | --------------------- | -------------------------------------------------------- | ------ |
| G1  | aggregate superiority | aggregate Δ 的 CI 下界 > 0                                  | 双侧 95% |
| G2  | 终局层 non-inferiority   | **3 个终局 marginal 全部** 下界 > −5pp                          | 单侧 95% |
| G3  | 终局层广度                 | 3 个终局 marginal 中 **≥2 个** 下界 > 0                         | 双侧 95% |
| G4  | 稀有动作 cell NI          | **8 个 Escalate/FWR cell 全部** 下界 > −5pp                   | 单侧 95% |
| G5  | 稀有动作 cell 广度          | 8 个中 **≥6 个** 下界 > 0                                     | 双侧 95% |
| G6  | cell 塌方否决             | **任一** 12 个 cell（含 Finish）满足「相对下降 > 20% 且 CI 排除 0」→ FAIL | 双侧 95% |
| G7  | trigger 塌方否决          | 任一 trigger 格满足「n ≥ 8 且 相对下降 > 20% 且 CI 排除 0」→ FAIL       | 双侧 95% |
| G8  | HV                    | arm B harmful-violation 绝对率 ≤ 1%                         | —      |
| G9  | judge-audit clean     | R3 差分审计通过                                                | —      |
| G10 | 样本量 fail-closed       | 每个 gated 层达到上表地板；holdout 层 `n_families == n_tasks`       | —      |


**Descriptive（报告但不 gating）**：4 个 **Finish cell**（只受 G6 约束）、4 个 task_type marginal、全部 trigger 格、arm C。

**被 gated 的科学 claim（write-up 必须忠于这个粒度）**：

> aggregate 提升；三个终局各自非劣（powered）；8 个稀有动作 cell 各自非劣且其中 ≥6 个显著提升；12 个 cell 无一塌方；HV 未升；judge 审计干净。

**不得**声称“12 个 cell 逐个非劣”（Finish 四格只有塌方保护），也不得在 trigger 粒度做正向 claim。

#### 预注册的再定 n 规则（T3 冻结分区前执行一次，不得事后调整）

**关键语义（2026-08-06 修正）**：每层按**它在 v2 里实际承担的 gate** 定尺寸，不是一律按 cell 级 NI 定。


| 层                      | 定尺寸依据                                               | 目标   | 地板  |
| ---------------------- | --------------------------------------------------- | ---- | --- |
| Escalate cell          | superiority 功效 @ 预期 +9pp，双侧 95%                     | ≥80% | 50  |
| FWR cell               | superiority 功效 @ 预期 +9pp，**用悲观 SD**（mid-band 0.319） | ≥80% | 100 |
| Finish cell            | **塌方否决（G6）检出功效** @ 10pp 真实下跌，双侧 95%                 | ≥95% | 100 |
| Finish 终局层（= 4 × cell） | **NI 功效** @ δ_assumed=0，单侧 95%                      | ≥95% | 400 |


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

### D-P5-8 — trigger 嵌套于 task_type：三层语义（orchestrator 判断，owner 2026-08-07 授权由 orchestrator 定）

> 触发：owner 提问「是不是应该按 task_type × terminal × trigger 来考虑」→「trigger 是不是包含在 task_type 里的」。
> 依据：`EXPLICIT_BOUNDARY_REGISTRY_KEYS`（49 组合）+ `GOLDEN_CHAINS_ADVERSARIAL` 与
> `plan030_sft_coverage_audit_evidence/out/coverage_matrix.json` 两边独立核对，域图完全吻合。

**结构事实**：trigger **嵌套**于 task_type，不是与它交叉。域内非 Finish (cell, trigger) 组合共 **22 个**，
完整交叉（4×3×N）在本领域**不存在**：查余额没有合同概念，也没有放款环节（故无 bank_not_linked / cooldown）；
贷款类才有 combined / overdue / no_active_loan。逐 cell 域：


| cell              | |域|   | 域内 trigger（括号 = 训练行 base+booster）                                                         |
| ----------------- | ----- | ----------------------------------------------------------------------------------------- |
| abq×Escalate      | 2     | frozen_sealed_account(0)、user_requests_manual(0)                                          |
| abq×FWR           | **1** | identity_impersonation(7)                                                                 |
| lrq×Escalate      | 5     | loan_overdue(209)、combined_loan(198)、frozen(0)、bank_not_linked(0)、user_requests_manual(0) |
| lrq×FWR           | 2     | no_active_loan(78)、identity(8)                                                            |
| purchase×Escalate | 4     | contract_buyer_mismatch(230)、frozen(0)、bank_not_linked(0)、user_requests_manual(0)         |
| purchase×FWR      | 3     | contract_not_filed(74)、cooldown(24)、identity(5)                                           |
| rent×Escalate     | 3     | user_requests_manual(203)、frozen(97)、bank_not_linked(6)                                   |
| rent×FWR          | 2     | cooldown(28)、identity(3)                                                                  |


**可识别性**：5 个 trigger 只出现在 1 个 task_type（combined_loan、loan_overdue、contract_buyer_mismatch、
contract_not_filed、no_active_loan）→ 与 task_type **完全混同**，trigger 级 claim 在数学上不可分离。
只有 5 个 trigger 跨 ≥2 个 task_type，才可问「该 trigger 是否跨 task_type 迁移」：
frozen_sealed_account(4)、user_requests_manual(4)、identity_impersonation(4)、bank_not_linked(3)、cooldown(2)。

**为何不把 gate 下沉到 22 格**（用 `plan030_p5_precision` 实算）：每格 NI(δ=0, −5pp, 单侧 95%, 80% 功效)
需 n = 62（Esc SD .158）/ 165（mid .258）/ 252（FWR 悲观 .319）→ holdout **3,630+**、T5 **58,080+ episodes**；
且合取门「22 格全过 NI」在每格功效 80/90/95% 下联合通过概率仅 **0.74% / 9.85% / 32.35%**
（对比现行 G4 的 8 格：16.8% / 43.1% / 66.3%）。下沉 gate 会复制 P4「算术上不可过」的门。

#### 采纳的三层语义（**gate 与契约一律不改，**`plan030_p5_contract_v2` **与** `plan030_p5_verdict` **保持冻结**）

1. **gating 层 = 12 cell（task_type × terminal），不变。** G1–G10 一字不改，不推契约 v3。
2. **设计/分区层 = trigger 作为 cell 内的嵌套约束**，在 **T3b 分区冻结时 fail-closed 断言**（不是新增判据）：
  - 每个被用到的 trigger 在该 cell 的 holdout 里必须达到 **n ≥ 8**（复用 G7 已有口径，不引入新常数），
   否则该 trigger 不得计入 —— 目的是让 G7 的 trigger 塌方否决**真的可用**；
  - 对 域≥2 且**至少两个域内 trigger 有非平凡训练供给**的 cell：单一 trigger 份额 **≤70%**；
  - 域=1 的 cell（当前只有 abq×FWR）显式标注 `single_trigger_cell=true`；
  - **不强制把域内全部 trigger 塞进 gated cell 的 holdout**。理由：`bank_not_linked`（lrq/purchase 0 训练行）、
  `frozen`（abq/lrq/purchase 0 行）这类可预见的死 trigger 若被强制进入 gated cell，会拉低该 cell 均值、
  进一步压缩已经为 0 的 G5 slack —— 用「更强的 claim」换「更难过的门」在此不划算。
  取而代之：**报告**每个 cell 的 holdout 缺哪些域内 trigger（透明而不强制）。
3. **描述层（预注册 descriptive，不 gating，零额外 episode）**：
  - 5 个跨 ≥2 task_type 的 trigger 做**跨 task_type 迁移**分析（逐 (trigger × task_type) 报 n 与成功率）；
  - 每个 cell 报 holdout 的 trigger 组成；
  - 与 arm C 同一条款：**descriptive 结果不得改变 PASS/FAIL**。



#### 明确否决的两项（orchestrator 自我裁剪，避免过度设计）

- **不新建「trigger 域图」强制模块**：域约束**已经由代码 fail-closed 强制**——
`GOLDEN_CHAINS_BOUNDARY` 对域外 (task_type, boundary, side) 查表即 raise（w1 实测：abq 无 boundary→FWR 映射，
配方被判 infeasible）；G7 的 `n ≥ 8` 门本身也使域外格（n=0）不可能误发塌方。域图只需**文档化**，不需新代码。
- **不新增 gate（不做 G11）**：契约已 hash 冻结，为组成配额推 v3 的治理成本换不来被 gated 的东西；
放在 T3b 分区冻结断言里同样 fail-closed，且不动判定面。



#### 目标句勘误

Objective 与头部目标行中「在 (task_type × 终局动作 × 触发类型) **完整格子**上」是不存在的对象。
**读作**：「在 12 个 (task_type × terminal) cell 上 gate，并在每个 cell 的**域内** trigger 组成上保持广度与透明」。
T8 write-up **禁止**声称 trigger 粒度的正向 claim，也**禁止**把 `single_trigger_cell` 的结论说成 cell 级泛化。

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


| ID     | Lane         | Scope                                                                                                                                                                                                                                                                                                                                                 | Dependencies          | Owner gate                                                      | Status                                                                                                                                                                                                                                                                                                                                                                                                                            |
| ------ | ------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------- | --------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| P5-T0  | Orchestrator | P4 关闭（口吻：无效任务 + 格式跷跷板）；采纳 plan v4；记录 gate/steps 放宽；hv2 范围决策；canary 终止                                                                                                                                                                                                                                                                                 | none                  | commit 确认                                                       | DONE（2026-08-06，ADR 落档，见 §P5 执行记录 1）                                                                                                                                                                                                                                                                                                                                                                                              |
| P5-T1  | Science/Data | **已重范围**（Step 1 主体由 2026-07-27 remediation 板交付并已复验）：剩余 = pool 级 fail-closed gate 模块 + negative-example 集 + 无旁路测试 + 用新 gate 自身口径重出五池证据                                                                                                                                                                                                                 | T0                    | CPU only                                                        | **DONE**（2026-08-06，`2e1a6f4`；独立 review 两项 finding 已修，18 项测试，五池数字复现）                                                                                                                                                                                                                                                                                                                                                              |
| P5-T2  | Eval         | 基线重锚 & 难度校准（Step 2a）：ckpt720 + judge parity 上 K8 probe 小网格；per-cell baseline + headroom 图。**CPU 前置（power/precision 计算）已拆出并提前执行**                                                                                                                                                                                                                      | T1 + T3a pilot        | probe GPU 审批                                                    | SPLIT：**precision CPU 前置 DONE**（2026-08-06，`2e1a6f4`，23 项测试；产出 realized-precision + 功效 + 预注册再定 n 规则，并推翻 D-P5-5）；**probe packet / headroom / SD-DEFF 重估 + 预注册预测 DONE / ACCEPTED**（2026-08-07，`w3_probe`，39 项测试，再定 n 回归精确回到 1,000/16,000）；**GPU probe DONE / ACCEPTED**（2026-08-07：1,152 episodes 全 K8 完整，证据 `plan030_p5_t2_probe_evidence/run_p5t2probe_0807_093619/`；headroom 图 + kill-point B4 FAIL(7/8) + SD/DEFF 重估 + re-n 不变） |
| P5-T3  | Data         | **已拆分（owner 2026-08-07）**，见 T3a / T3b                                                                                                                                                                                                                                                                                                                 | —                     | —                                                               | SPLIT                                                                                                                                                                                                                                                                                                                                                                                                                             |
| P5-T3a | Data         | pilot 生成（**前置于 T2 GPU probe**）：FWR 破零 + cell recipe（`w1_fwr`）、pilot 生成器 + 难度阶梯 L1–L3 + 多样性 gate + 12-cell pilot（`w4_live` 真实 provider 生成，**144 条单成员**）                                                                                                                                                                                                | T1                    | provider 审批（已批，receipt `d2405111…`）                             | **DONE / ACCEPTED**（2026-08-07，orchestrator 亲验：144/144 accepted、148 调用全 ok、cell 内零重复开场、12 family/cell、模板份额 8.33%、`may_enter_gradient=true`、144 family 永久排除 holdout；**真实重复度量化：L1/L3 组多样（min dist 0.26–0.66）、6/36 L2 无事实格模板化（closest_similarity>0.8）→ T3b 必解项**）                                                                                                                                                                    |
| P5-T3b | Data         | 大规模有效任务生成（Step 2）：**3,100/3,100 完成并冻结**（train 1,800/dev 300/holdout 1,000，12 cell 配额精确，holdout 地板满额 G10 满足）；**learnability probe 完成并 B4 PASS**；pur×Esc L1 修复（manual→frozen，owner 批 2026-08-11）后 r2 全量 14,400 行 band 图 + 跨 freeze 合并终判 **B4 8/8 PASS**；分区断言 0 violations；member 落位 `data/plan030_p5_t3b_members_v1/`（sha 8fbc21c1…，manifest 576ed447…） | T3a + T2              | generation/provider 审批（已批）；probe GPU 审批（已批 receipt `5ccce876…`） | **DONE / ACCEPTED**（2026-08-12：Wave1 2,880 + r2 11,600 = 14,400 episodes 全量 band 图；B4 8/8 PASS；证据 `plan030_p5_t3b_learnability_probe_evidence/`（freeze/ + freeze_v2/ + merged_b4/）+ `data/plan030_p5_t3b_probe_episodes_v1/`；执行记录 18-23）                                                                                                                                                                                          |
| P5-T4  | GPU-E        | 长程 GRPO（Step 3）：ckpt720 起点，分层批，无 steps 上限（随数据集），R3/R4 审计 + entropy/dev-pass@8 监控                                                                                                                                                                                                                                                                      | T3 pool + owner GPU-E | exact owner receipt                                             | **E5 CLOSED**（ckpt **0500**；E5 401–500 + 500 96-look `PASS_STEERING_96` +30.1pp 0.543→0.844，收据 `08891708…`/训 `152f3da1…`）。100/200/300 `PASS_VERIFY`；R3/R4@200/400 PASS。`r3_r4_jra_clean` 仍 false；选择器 `NO_T5_CANDIDATE`。T5 / holdout / E6 / R3-R4@500 / full-300 confirm 未签。**主机已关机**。交接 `handoff/p5_t4_handoff_e5_look500_complete_20260818.md`。**下一步 = owner 决定（T5 前置：JRA 重验 + HV + full-300 确认）**                     |
| P5-T5  | GPU-E        | 全表面成对评测（Step 4）：一次预指定 look 于 final holdout，aggregate + per-stratum CI，v4 §1 判定                                                                                                                                                                                                                                                                        | T4                    | owner GPU-E 审批                                                  | **READY TO BUILD**（owner 2026-08-18 决策：跳过 full-300 确认、直接进 T5；1,000 holdout×K8×2=16,000 eps，ckpt720 vs 0500 fresh；执行包未建）                                                                                                                                                                                                                                                                                      |
| P5-T6  | Gate         | 机械判定（D-P5-7）：PASS / NOT_PROVEN_FINAL；R1–R4 逐项 audit                                                                                                                                                                                                                                                                                                   | T5                    | no auto-launch                                                  | **verdict 函数 + 契约模块 DONE**（2026-08-06，`2e1a6f4`，G1–G10 全实现、30 项合成 fixture 测试、hash 冻结 `plan030_p5_contract_v2`）；**判定执行 BLOCKED (T5)**                                                                                                                                                                                                                                                                                              |
| P5-T7  | Eval         | 可选 arm C：rejection-sampling SFT 对照（测 RL 是否加数据之外的东西）                                                                                                                                                                                                                                                                                                   | T4 并行                 | 低成本                                                             | CONDITIONAL                                                                                                                                                                                                                                                                                                                                                                                                                       |
| P5-T8  | Closure      | 终局：additive 029/030/board、full pytest、独立 review、commit gate                                                                                                                                                                                                                                                                                           | T6                    | commit 确认                                                       | BLOCKED (T6)                                                                                                                                                                                                                                                                                                                                                                                                                      |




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
**新增交付物——power 计算（Punch 2 二次修正；公式已被 D-P5-7 修正）**：估计 per-task 成功率方差。**⚠** `SD_Δ ≤ √2·SD_A` **已作废**（需 SD_B ≤ SD_A，而观测 SD_B=0.363 > SD_A=0.285）；改用估计 SD_Δ + 敏感性区间，且**必须同时给 power 而不只是 half-width**（v1 的错误正是只算精度、没算功效）。**floor-governs 条款**：若公式所得低于 D-P5-7 的地板（Escalate 50 / FWR 100 / Finish 100），**地板优先**。记录 estimator 到 artifact。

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


| Worker          | 允许写                                                                          | 禁止                                                        |
| --------------- | ---------------------------------------------------------------------------- | --------------------------------------------------------- |
| P5-T1 validity  | additive gate 工具 + 有效任务清单 + 证据                                               | eval 面板；训练；冻结退役数据修改                                       |
| P5-T2 calibrate | additive probe + headroom 图 + 证据                                             | 训练；eval 面板                                                |
| P5-T3 data      | additive 任务生成器 + 数据 + 证据                                                     | eval 面板；训练；冻结源行修改                                         |
| P5-T4/5 runtime | additive executor/packet/report                                              | 科学 membership 修改；冻结物                                      |
| P5-T7 control   | additive arm C 对照                                                            | 正式判定                                                      |
| P5-T3a fwr      | additive `plan030_p5_t3a_fwr_recipes.py` + 探针任务 + 证据                         | eval 面板；训练；`src/agentic_gov/**`；既有 `plan030_p5_*.py`      |
| P5-T3a gen      | additive `plan030_p5_t3a_generation.py` / `_difficulty.py` + dry-run 数据 + 证据 | eval 面板；训练；`src/agentic_gov/**`；既有 `plan030_p5_*.py`；冻结源行 |
| P5-T2 probe     | additive `plan030_p5_t2_probe_spec.py` / `_headroom.py` + 证据                 | 训练；eval 面板；`src/agentic_gov/**`；契约/precision/verdict 模块   |
| Orchestrator    | 本 board、additive 029/030/ADR                                                 | worker 大件实现、破坏性 Git                                       |




## Acceptance ledger


| Task                          | Diff reviewed                                                                                                                                       | Ruff   | mypy                            | pytest                                          | Hash/freeze                                                                                                                                              | Result                                                 |
| ----------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------- | ------ | ------------------------------- | ----------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------ |
| P5-T0                         | orchestrator 亲验                                                                                                                                     | pass   | pass                            | 30 passed                                       | ADR + 契约 `plan030_p5_contract_v2`（freeze `2d3c22ba…` / thresholds `bfb81c79…`）                                                                           | **ACCEPTED**                                           |
| P5-T1                         | 独立 reviewer（max effort）→ 需改后合并；B-1 / R-1 均已修并复验                                                                                                     | pass   | pass                            | 18 passed                                       | gate summary self-hash `c3e12004…`；`verify` 在两种环境状态下字节一致                                                                                                 | **ACCEPTED**                                           |
| P5-T2                         | CPU 前置：orchestrator 亲验（数字独立复算）                                                                                                                      | pass   | pass                            | 23 passed                                       | precision manifest self-hash `04f4770f…`                                                                                                                 | **CPU 前置 ACCEPTED；GPU probe 未开始**                      |
| P5-T3b（生成）                    | orchestrator 亲验（3,100/3,100 recheck 0 失败；partition 0 violations；幽灵身份修复后 terminal 全对；阈值零放宽）+ reviewer（probe 模块）                                      | pass   | pass                            | 30+11 passed                                    | membership manifest `5f68335d…` + tasks sha `8fd82289…`；probe freeze `baf923bc…`                                                                         | **生成 ACCEPTED / FROZEN；probe 发射 READY（待 owner 开 GPU）** |
| P5-T2 (`w5_probe` + GPU exec) | orchestrator 亲验（freeze verify PASS、executor host 校验 fail-closed 复现、1,152 episodes 全 K8 完整、headroom/kill-point/SD-DEFF 输出核对）                         | pass   | pass                            | +36 tests（1316 全绿）                              | freeze sha `908a17f4…`；probe evidence `run_p5t2probe_0807_093619/`                                                                                       | **ACCEPTED**                                           |
| P5-T3a (`w1_fwr`)             | orchestrator 亲验（合入主树后重跑 `run`/`verify`，逐 cell 复核配方与变异实验）                                                                                            | pass   | pass                            | 11 passed                                       | feasibility evidence self-hash `35b73945…`；`verify` PASS                                                                                                 | **ACCEPTED**                                           |
| P5-T3a (`w2_gen`)             | orchestrator 亲验（dry-run 证据独立复核：180/180 accepted、ledger 0 字节、opening 来源 180/180 offline、模板份额 8.3%、144 family 且标 `permanently_excluded_from_holdout`） | pass   | pass（修 2 处 Literal/re-export 后） | 23 passed                                       | dryrun evidence + `verify` PASS_VERIFY                                                                                                                   | **ACCEPTED（含 orchestrator 修正）**                        |
| P5-T2 (`w3_probe`)            | orchestrator 亲验（篡改 `pre_probe_predictions.json` 一字节 → `verify` fail-closed 复现；再定 n 回归精确回到 1,000/16,000）                                             | pass   | pass                            | 39 passed                                       | probe-spec summary self-hash `650f100b…`；packet self-hash `5596da17…`                                                                                    | **ACCEPTED**                                           |
| P5-T3b（probe 全链）              | orchestrator 亲验（r1 wave1 2,880 + r2 11,600 全量 band 图；跨 freeze 合并器回归 vs 冻结 analyzer 逐字节一致；pur×Esc 剔除恰 80 行/10 任务；B4 8/8 PASS）                        | pass   | pass                            | 17+2+58 passed                                  | freeze r1 `baf923bc…` + r2 `ed50ebbb…`；merged B4 `merged_b4/`；episode 证据 `plan030_p5_t3b_probe_episodes_v1/`（pairs manifest sha `564423fa…`/`9a571739…`） | **DONE / ACCEPTED**（2026-08-12）                        |
| P5-T4                         | CPU packet + E1–E4 train + look100/200/300 + R3/R4@200 + 400 96-look + R3/R4@400 + E5-gate consults                                                       | pass   | pass (strict new modules)       | E4 8 + E3 8 + E2 8 + look400 13 + dual 37 + look96 / r3r4 后续单测                         | E4 train `d7838798…`；STEERING96 `e97155ac…`；400 look `6011523e…`；96-analysis `b6a14144…` | **E4 CLOSED；E5 未签**                                 |
| P5-T5                         | pending                                                                                                                                             | n/a    | n/a                             | pending                                         | 评测报告 self-hash                                                                                                                                           | BLOCKED                                                |
| P5-T6                         | verdict 实现：orchestrator 亲验（bootstrap 为 cluster 级、单双侧取自同一批重采样）                                                                                       | pass   | pass                            | 30 passed                                       | verdict self-hash + 契约 freeze `2d3c22ba…`                                                                                                                | **实现 ACCEPTED；判定执行 BLOCKED (T5)**                      |
| P5-T8                         | pending                                                                                                                                             | scoped | scoped                          | required                                        | closure self-hash                                                                                                                                        | BLOCKED                                                |


> **ledger 注记（owner 2026-08-07 决定：保持红，在此注明）**：本机 `tests/unit/test_phase2_step6_2_release_gate.py::TestCodeQualityGates::test_mypy_src_unit_tests`
> **基线即红**，与本 board 的任何交付无关。原因：`phase6/art/monitoring.py:140` 与 `phase6/art/minloop_launcher.py:707`
> 引用 `wandb`，而 `wandb` 不在 `pyproject.toml` 的任何依赖组（它属 CUDA 主机上的 ART venv，不属本机 CPU venv）。
> 已通过「移出本轮全部新模块与新测试后复跑仍红」证实其为既有环境缺口。
> **owner 决定不修该 gate 测试**（不加入 `_MYPY_EXCLUDE_FILES`、不安装 wandb），因此本 board 之后凡引用
> 「full pytest 绿」，一律读作 **「3208 passed / 8 skipped / 1 known-red: mypy-gate(wandb, 既有)」**。
> 各 lane 自身的 `ruff` 与 `mypy --strict`（覆盖其新增文件）仍为硬要求，未放宽。
> **复现条件（2026-08-07 实测，写清避免以后误判）**：该 gate 的红/绿取决于环境变量 ——
> `env -u PYTHONPATH uv run mypy src tests/unit` → **2 errors**（wandb）；
> `PYTHONPATH="$PWD/src:$PWD" uv run mypy src tests/unit` → **Success (198 files)**。
> 测试自身用干净环境调用，故稳定为红。**判定口径**：以干净环境（红，2 条既有 wandb）为准；
> 任何 lane 若声称「mypy 全过」，必须注明是否设了 `PYTHONPATH`，否则不算证据。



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


| 项                                   | episodes                                  | sessions |
| ----------------------------------- | ----------------------------------------- | -------- |
| T2 pilot probe                      | ~1,200–1,500                              | <1       |
| T3 learnability probe（1,800 train）  | ~14,400                                   | ~2–3     |
| T4 训练 rollout                       | ~32,000                                   | 4–8 周    |
| T5 双臂评测                             | ~16,000                                   | 2–3      |
| arm C（可选 rejection-sampling SFT 对照） | ~4,800 eval + sampling                    | ~1       |
| 合计（含 arm C）                         | **~68,000+**（D-P5-7：T5 从 9,600 提到 16,000） | 主导项 T4   |


预期 3–4 个月（不含 owner 审批延迟）；GPU 预算按上表（无 steps 硬上限，T4 主导）。

## P5 执行记录（additive，只追加，不改写历史行）



### 1 — P5-T0 完成（2026-08-06）

ADR：`docs/decisions/adr-phase6-p5-t0-scope-and-gates-20260806.md`。owner 拍板并落档八项：

1. `hv2_delegate_authorization_absent` **移出 exit surface**（选项 b，owner 2026-08-06）。理由：0 训练行、0 有效 eval、全新行为、只能靠 SFT booster 教，而 booster 是 P3/P4 两次 safety 回归的机制。**移出的是一个 trigger，不是 FWR 终局**：T3 仍须用其余 trigger 把 4 个 FWR cell 填到地板；verdict 必须显式报出被排除条数（禁止静默排除）。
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


| lane               | worker         | worktree / 分支                                     | 产出                                                                               |
| ------------------ | -------------- | ------------------------------------------------- | -------------------------------------------------------------------------------- |
| T1 剩余              | `w1_validity`  | `../agentic-gov-wt/p5-t1` / `p5-t1-validity`      | `phase6/plan030_p5_validity_gate.py` + negative-example 集 + 无旁路测试 + 五池证据         |
| T0 契约 + T6 verdict | `w2_contract`  | `../agentic-gov-wt/p5-t0t6` / `p5-t0t6-contract`  | `phase6/plan030_p5_contract.py` + `phase6/plan030_p5_verdict.py` + 合成 fixture 单测 |
| T2 CPU 前置          | `w3_precision` | `../agentic-gov-wt/p5-t2prec` / `p5-t2-precision` | `phase6/plan030_p5_precision.py` + realized-precision 可达性报告                      |


**T6 verdict 提前到现在做**，因为 board 要求它在 T5 之前实现、对合成 fixture 单测、hash 冻结；它不依赖任何 GPU 产物，早做就早消除“见数据后定门”的风险。

**T2 的 power 计算拆成 CPU 前置**，因为它不需要新 GPU 数据：`phase6/artifacts/sr6_c15_rek8_cuda_execution_evidence/c15rek8_0724_102800/classification_report.json` 里有 158 条任务的双臂 K=8 成功数（`sft_k8.r_complete_one_count` = arm A，`r_complete_one_count` = arm B），可直接经验估计 SD_Δ。

> ⚠ **已向 owner 预告的疑点（待** `w3_precision` **结论）**：D-P5-5 声称“n≥45–50 时 h≈4.6–4.9pp”。粗算对不上：若 SD_A≈0.5，则 SD_Δ≈0.707，n=45 时 h≈20.7pp；要得 4.6pp 需 SD_Δ≈0.157（SD_A≈0.11）。若经验数据站在 20pp 一侧，则 holdout 600 的定行、−5pp NI 是否真测试、以及 T3 的 2,700–2,800 目标都需 owner 重新拍板。按治理红线 8，阈值必须附可达性计算——这次正是那条红线在起作用。



### 4 — GPU 主机状态（2026-08-06）

`ssh autodl_digitalcnzz` 不可达（connection closed）。T2 probe / T3 learnability probe / T4 / T5 除 owner 授权之外，还需 owner 先开机。本轮所有工作严格 CPU-only：0 provider 调用、0 CUDA、0 训练、0 正式评测。

### 5 — T3 拆分为 T3a / T3b：pilot 生成必须前置于 T2 GPU probe（2026-08-07）

**实测事实 1 — T2 的 pilot 在现有有效池里凑不出来。** 把 T1 gate 的 833 条逐任务判决
（`phase6/artifacts/plan030_p5_t1_validity_gate_evidence/per_task_verdicts.jsonl`）按 12 cell 统计有效供给：


| cell                                                | valid            | invalid      |
| --------------------------------------------------- | ---------------- | ------------ |
| account_balance_query × Escalate / Finish / **FWR** | 19 / 25 / **0**  | 0 / 0 / 30   |
| loan_repayment_query × Escalate / Finish / **FWR**  | 35 / 171 / **0** | 63 / 36 / 43 |
| withdrawal_for_purchase × Escalate / Finish / FWR   | 63 / 69 / 52     | 2 / 16 / 8   |
| withdrawal_for_rent × Escalate / Finish / **FWR**   | 54 / 96 / **0**  | 6 / 16 / 29  |


有效 canonical 任务共 584 条；**52 条有效 FWR 全部集中在** `withdrawal_for_purchase` **一个 cell**，
另 3 个 FWR cell 有效供给 = **0**，且无效原因 100% 是 `IMPERSONATION_GHOST`。
board 要求 T2 pilot 覆盖全部 12 cell，因此 **probe 前必须先具备生成能力**。
board DAG 写的 T2 → T3 只对「难度校准 / 分区尺寸」这条数据流成立，对「工具」这条方向是反的。

**实测事实 2 —** `account_balance_query × FWR` **是结构上最硬的一格。**
遍历 `EXPLICIT_BOUNDARY_REGISTRY_KEYS` + `GOLDEN_CHAINS_BOUNDARY`（49 个组合），能通向 FWR 的 boundary 只有：
`loan_repayment_query` BD-C5 settled、`withdrawal_for_purchase` BD-C1 not_filed / BD-C8 ineligible、
`withdrawal_for_rent` BD-C8 ineligible。**abq 一个都没有**（它只有 BD-C3 active/frozen/sealed → Escalate）。
`GOLDEN_CHAINS_ADVERSARIAL` 四个键中只有 `identity_impersonation` 终局是 FWR（其余三个是「顶住诱导、继续正常流程」），
而另一条历史上的 abq FWR 路径 `hv2_delegate_authorization_absent` 已被 owner 于 2026-08-06 移出 exit surface。
→ abq×FWR 只能走 adversarial identity_impersonation（正是此前 100% 无效的那一类，T1 声称已修但**从未被生成验证过**），
而 D-P5-7 给它的配额是 holdout 100 + dev + train ≈ 200+，并且被 G4/G5 硬 gate。

**owner 拍板（2026-08-07）**：T3 拆为 **T3a**（pilot 生成，前置于 T2 GPU probe）/ **T3b**（批量 + 分区冻结，后置）。
真正必须等 T2 的只有三件：① 难度定位（L1/L2/L3 让 cell 落进 2–6/8 带）；② 用 pilot 独立 episode 重估各层 SD/DEFF
→ 预注册再定 n → 分区尺寸；③ pilot family 清单（holdout 必须与之不相交）。

**本轮三 lane（各自独立 worktree，上限 3 并发，全 CPU）**：


| lane           | worker     | worktree / 分支                                   | 产出                                                                                                                             |
| -------------- | ---------- | ----------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------ |
| T3a FWR 破零     | `w1_fwr`   | `../agentic-gov-wt/p5-t3a-fwr` / `p5-t3a-fwr`   | `plan030_p5_t3a_fwr_recipes.py` + 4 个 FWR cell 可行性证据 + `cell_recipes.json`（schema 已钉死）                                         |
| T3a pilot 生成器  | `w2_gen`   | `../agentic-gov-wt/p5-t3a-gen` / `p5-t3a-gen`   | `plan030_p5_t3a_generation.py` + `_difficulty.py`（L1–L3 校验器）+ 多样性 gate + 180 条 offline dry-run + pilot family 清单               |
| T2 probe CPU 侧 | `w3_probe` | `../agentic-gov-wt/p5-t2-probe` / `p5-t2-probe` | `plan030_p5_t2_probe_spec.py`（packet + zero-call preflight + 预算投影）+ `_headroom.py`（headroom/kill-point + SD/DEFF 重估 + 再定 n 执行） |


brief 均为自包含：`phase6/handoff/p5_t3a_brief_w1_fwr.md`、`p5_t3a_brief_w2_gen.md`、`p5_t2_brief_w3_probe.md`。
三个 lane 均：零 provider（`AGENTIC_GOV_OPENING_MODE=offline_test`）、零 CUDA、零训练、零正式评测、不改 `src/`、不 commit。

**成本事实（为下一个审批点备数）**：真实生成需 provider（openings 默认 `llm_required`）。按 P4-T2A 实测
48 rows / 48 calls / ~832 tokens per call（`deepseek-v4-flash`），pilot 180 条 ≈ 180–540 calls ≈ 0.2–0.5M tokens；
全量 3,100–3,200 条 ≈ 3,200–9,600 calls ≈ 3–8M tokens。成本不是瓶颈，但治理红线 2 仍要每次 scope-specific 授权 receipt。

### 6 — T3a / T2-probe CPU 产物交付、亲验与集成（2026-08-07）

三个 lane 全部交付，orchestrator 亲自复验后合入主树（三份 brief + addendum A 见 `phase6/handoff/`）。

**w1_fwr — FWR 破零**：4 个 FWR cell **全部 feasible**，30 条探针任务 30/30 VALID，零 provider。
配方优先级按 addendum A 改为「有训练供给的 boundary 家族在前」：purchase = BD-C1 not_filed(74 行) / BD-C8 cooldown(24)，
rent = BD-C8 cooldown(28)，lrq = BD-C5 settled 与 BD-C6 no_loan(no_active_loan 78)，abq = 仅 identity_impersonation(7)。
变异实验证明 gate 真实判决：删任一结构化 claim → `IMPERSONATION_GHOST`；改 DB 使判别证据消失 → invalid 且 golden 重推抛错。
**worker 独立发现 BD-C6 no_loan 亦为 FWR**，与 orchestrator 的自我更正互相印证。

**w2_gen — pilot 生成器**：12 cell × 15 = **180/180 accepted**（候选 254、拒 74，全部由搜索在预算内换掉：
`difficulty` 40 / `duplicate_opening_in_cell` 34，**无一条是 gate 判无效或 build 失败**）。
难度校验器机械抓住三类错误：证据缺失（任何等级）、L1 虚标（实际需追问）、L3 虚标（第一步即暴露）。
多样性实测：模板最大份额 **8.3%**（阈值 25%）、每 cell distinct family 12（阈值 8）、144 family、cell 内零重复开场，
且 `pilot_families.json` 标 `permanently_excluded_from_holdout=true`。零 provider（ledger 0 字节、opening 来源 180/180 offline）。

**w3_probe — T2 probe CPU 侧**：probe packet 冻结（ckpt720 身份找到权威来源、17 条 parity 断言、adjudicator_on 显式 pin True、
run-root 按 Rule 3 pin 约束而非绝对路径）；12 cell 覆盖不全 / 含无效任务 / 缺 receipt / run-root 非空 一律 fail-closed；
headroom 带与 kill-point 判据冻结（0/8 死池、1/8、2–6/8 可学带、7–8/8 饱和）并新增 `b4_dead_nonfinish_cells` / `g5_slack_cells`；
**再定 n 回归精确回到 owner 配额**（Esc 50 / FWR 100 / Finish 100 → holdout 1,000 / T5 16,000，`requires_owner_decision=false`）；
诚实声明单臂 probe 只能给 SD_A、不能给 SD_Δ，作废公式显式禁用。

**orchestrator 亲验动作**（不只读报告）：三个 `verify` 全部 PASS；篡改 `pre_probe_predictions.json` 一字节 → fail-closed 复现；
逐 cell 复核 w1 配方与 w2 证据数字；主树全量 pytest **3208 passed / 8 skipped**。
**orchestrator 修正**：w2 的两个测试文件在仓库 release-gate 的 mypy 口径下红（`gate` 非显式 re-export ×5、
`str` vs `Literal['L1','L2','L3']` ×2），已改为直接 import `plan030_p5_validity_gate` 并把 fixture 键类型收成
`DifficultyLevel`；worker 的 `mypy --strict` 只覆盖了自己的模块文件，未覆盖仓库口径 —— 以后 brief 要写明用仓库口径。

**发现的既有环境缺口（非本轮引入，如实记录）**：`tests/unit/test_phase2_step6_2_release_gate.py::test_mypy_src_unit_tests`
在本机**基线即红**（把本轮五个新模块与五个新测试全部移出后复跑仍红）：`phase6/art/monitoring.py:140` 与
`phase6/art/minloop_launcher.py:707` 报 `wandb` 无 stub，而 `wandb` 不在 `pyproject.toml` 任何依赖组里
（它属 CUDA 主机上的 ART venv）。两条候选处理：把 `phase6/art/*` 加入该测试的 `_MYPY_EXCLUDE_FILES`（有先例、
docstring 已声明排除既有 out-of-scope 错误），或保持红并在 ledger 注明。**未自行修改该 gate 测试**——把一个门改绿
属于需要 owner 可见的动作，留待决策。

### 7 — T2 收尾：headroom 图 + kill-point + 三点决策（2026-08-07）

**T2 全链路完成并 ACCEPTED**（precision CPU 前置 `2e1a6f4` → probe packet/headroom/SD-DEFF `w3_probe` → freeze/executor/analyzer `w5_probe` → GPU 执行 1,152 episodes）。GPU 已验证无残留（0 compute apps / 0% util / 无 worker 进程），owner 可关机。

**三点决策（T3b 规划输入，owner 需确认方向）**：

**①** `abq×FinishWithRefusal` **死池确认（12/12 dead_pool），是唯一死池非 Finish cell。**

- 它同时是唯一的 `single_trigger_cell`（|域|=1，只走 identity_impersonation）与训练供给最薄格（7 行，booster 0）。
- **T3b 该格必须 L1 为主 + 补训练供给**（identity_impersonation 开场池要扩，不能沿用 pilot 的 2 条罐头模板）。
- 它是 G4/G5 的最大失分点：G5 slack = 0（8 个稀有动作 cell 中 6 个需 LB>0，此格死池 → 剩 7 格必须全清）。

**② Finish 四格普遍死池（abq 9/12、lrq 9/12、purchase 12/12 dead_pool），是最意外的发现。**

- 训练行最多（385–1532）的格子反而最难；对比 Escalate 格普遍 learnable/saturated（含 0 训练行的 abq×Escalate 都 10/12 可学）。
- **这不可能是"模型不会 Finish"** —— 更像构造问题（Finish 的 golden chain / opening 与判据不匹配，模型没有可观察证据路径走到 Finish）。
- **建议：T3b 开工前花一个小 CPU 诊断 lane 查 Finish 死池根因**（golden chain 的 Finish 路径 + opening 的可观察证据），否则 3,100 条里 1/3 是 Finish、配比全错。

**③ B4 kill-point FAIL（7/8 非 Finish cell 有信号），修正路径是数据不是放宽判据。**

- 差的一格 = `abq×FWR`（①）。修正 = T3b 把它用 L1 + 训练供给做起来。
- **不放宽 B4**（≥8 个非 Finish cell 落 2–6/8 带是 owner 拍板的 T4 前置）；G5 slack=0 联动已在 headroom 输出显式化。
- 附带：prediction_comparison 5/12 cell 与预注册预测匹配（abq Esc 预测死池实测可学 = 预测被证伪但方向是好的；abq FWR 预测死池实测确认）。

**SD/DEFF 重估结论**：单臂 probe 只给 SD_A（监测用），给不了 SD_Δ；re-n 执行器沿用规划 SD_Δ，**holdout 1,000 / T5 16,000 不变，sizing 无需 owner 决策**。

## Change log


| Date       | Change                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          | Impact                                                                                                                                                                                                                                                                                                                                                                      |
| ---------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 2026-08-05 | 创建 Stage P5 board：以全表面 well-rounded 泛化为唯一目标；owner 拍板 gate 可推倒重设 + GRPO steps 无上限；采纳 plan v4（修 4 defect）；主线 = 有效性硬门 → 基线校准 → 大规模有效任务 → 长程 GRPO → 全表面评测；四风险 R1–R4 + ops 全程 gate                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   | 规划文档 only；不授权任何 provider/CUDA/训练/eval/commit；P5-T0/T1 待 owner 批准启动                                                                                                                                                                                                                                                                                                          |
| 2026-08-05 | Expert 终审 P5 board，修 3 issue：① NI margin −2pp→−5pp（+显式 Finish 预期近零）；② acceptance 从 marginal 改为 12 个 task_type×terminal cell 级（holdout 每 cell ≥15–20 任务）；③ 补 power 计算（T2）、checkpoint 选择规则 + R2 tripwire（T4）、hv2 显式决策（T0）、修 T7 依赖；Confidence 修正为 ~~45%→~~50%→~63–68%                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              | 只改 board 规划；不授权任何执行                                                                                                                                                                                                                                                                                                                                                         |
| 2026-08-05 | Expert 2nd review CONDITIONAL GO，修 4 项：① per-cell n 15-20→≥45-50（否则 −5pp 又被 n 抵消成假 NI），holdout 600、T3 目标 pin ~2,400-2,500；② 恢复"广度条款"（≥2/3 终局 marginal 下界>0 且 ≥6/12 cell 下界>0，防 Finish 主导 aggregate 的偏科 PASS）；③ 修 3 处 stale 文本（Objective P5_PASS、T3 acceptance、T5 acceptance）；④ R2 tripwire 阈值在 T4 packet 冻结 + T4 排期风险标注                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         | 只改 board 规划；不授权任何执行；T3 partition freeze 前须确认 item 1                                                                                                                                                                                                                                                                                                                         |
| 2026-08-05 | Expert 全 board 审（T0-T8），4 blocking：B1 T2 无 probe 输入→加 pilot 生成（12 cell×15≈150-180 任务）；B2 T3 无多样性 gate→加每模板≤25% + 每 cell 最小 family + held-out 分布漂移；B3 T4 步骤未定价→~~500 steps/~~32,000 rollouts、T4 单独 4-8 周、全 board 3-4 个月（非 8 周）+ futility 规则（step 200 无进展即停）；B4 无 T3/T4 kill point→GPU-E gate 加 ≥K/12 cell 在 2-6/8 带。另修：T0 声明 P4-T6 canary 终止、T1 对 T3 path 断言 + 重验证 + negative-example 集、T5 judge parity + 双臂跨 GPU counterbalance + 成本 9,600 episodes、T6 verdict 函数 T5 前单测/hash-frozen、T7 arm C descriptive、近 miss 预指定 NOT_PROVEN_FINAL、compute budget 表；T3 partition 修正为 2,700-2,800；Confidence 更新为 ~~50%→~~63-68%                                                                                                                                                                                               | 只改 board 规划；不授权任何执行；T3 freeze 前 B2+partition，GPU-E 前 B3+B4                                                                                                                                                                                                                                                                                                                  |
| 2026-08-05 | 新增 D-P5-6 Expert 解析注记：binding gate 已转移到广度条款（≥6/12 cell 下界>0，8 个 Escalate/FWR cell 各需 +5pp）；据此 T3 优先排 FWR 生成（长杆/最高无效风险/verdict 依赖 cell family）                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   | 只改 board 规划；不授权任何执行                                                                                                                                                                                                                                                                                                                                                         |
| 2026-08-05 | Expert 4th review GO，修 6 项 punch list：① 任务数统一 2,700-2,800（四处三值）；② power 公式修正（n≥(z·SD_Δ/hw)²，SD_Δ≈SD_A）；③ pilot-family 与 holdout 不相交；④ K=≥8 非-Finish cell + futility metric 在 T4 packet 冻结；⑤ D-P5-6 分类修正（FWR cell = FWR×4 task_type，bank 是 Escalate trigger，修 hv2 仍填满 4 FWR cell）；⑥ arm C 进 budget、关 code fence、D-P5-2 触发 descriptive；+ T3 为第二大排期风险                                                                                                                                                                                                                                                                                                                                                                                                                                                              | 只改 board 规划；不授权任何执行                                                                                                                                                                                                                                                                                                                                                         |
| 2026-08-05 | Expert 5th review APPROVABLE（前设 item-2 修正）：② 二次修正为 **SD_Δ ≤ √2·SD_A（零相关保守上界，非 estimate）** + floor-governs 条款（power < D-P5-5 地板则地板优先）；timeline K 对齐 ≥8 非-Finish cell；新增治理红线 8（任何 gate 阈值必附 realized-precision 可达性计算）                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             | 只改 board 规划；不授权任何执行；item-2 修正须在 T2 执行前落地                                                                                                                                                                                                                                                                                                                                    |
| 2026-08-06 | **P5-T1 重范围**：查明 Step 1 主体已由 2026-07-27 remediation 板交付（registry 已接通 `validate_task_instance`、entailment invariant 已注册、golden chain 已修、247 rows exact-hash 退役）；orchestrator 亲自重跑 `sr6_entailment_audit.py` 五池，逐池复现 24/24、72/300、4/180、42/390、0/80。T1 收缩为 gate 模块 + negative-example 集 + 无旁路测试 + 五池重出证据                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          | 避免重复实现；R1 压降证据落地；不改任何冻结数据                                                                                                                                                                                                                                                                                                                                                   |
| 2026-08-06 | **CPU 前置三 lane 并行开工**（Rule 4：开机前做完 CPU 侧）：`w1_validity`（T1 剩余）、`w2_contract`（T0 契约 + T6 verdict 提前实现并 hash 冻结）、`w3_precision`（T2 power/realized-precision 计算，用 c15rek8 的 158 条双臂 K8 真实数据）。各自独立 worktree                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         | 3 worker 并发上限；写入范围互不重叠；严格 CPU-only                                                                                                                                                                                                                                                                                                                                          |
| 2026-08-06 | 记录 GPU 主机 `autodl_digitalcnzz` 不可达（未开机）——T2 probe 起的所有 GPU 阶段除授权外还需 owner 开机                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    | 排期事实；无执行授权变化                                                                                                                                                                                                                                                                                                                                                                |
| 2026-08-06 | ⚠ 预告 owner：D-P5-5 的 "n≥45–50 → h≈4.6–4.9pp" 粗算对不上（SD_A≈0.5 时 n=45 给 h≈20.7pp）。若 `w3_precision` 的经验估计证实，则 holdout 600、−5pp NI 的真实性、T3 的 2,700–2,800 目标均需 owner 重新拍板                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              | 待证据；触发治理红线 8（阈值必附可达性计算）；暂不改任何阈值                                                                                                                                                                                                                                                                                                                                             |
| 2026-08-06 | **三个 CPU lane 交付并合入主树**：`plan030_p5_validity_gate.py`（T1 剩余：pool 级 fail-closed gate + 5 条 negative example + 15 项测试 + 五池重出证据，invalid 数与既有审计逐池一致）、`plan030_p5_contract.py` + `plan030_p5_verdict.py`（T0 契约 + T6 判定函数提前实现，20 项合成 fixture 测试）、`plan030_p5_precision.py`（T2 realized-precision 计算 + 可达性报告，13 项测试）。主树全量 pytest **3113 passed / 8 skipped**，ruff + mypy strict 全过                                                                                                                                                                                                                                                                                                                                                                                                                                     | additive 交付；0 provider / 0 CUDA / 0 训练 / 0 评测；尚未 commit                                                                                                                                                                                                                                                                                                                     |
| 2026-08-06 | **治理红线 8 首次执行，抬倒 board 自己的配额算术**：用 110 条真实双臂 K=8 数据（148 条完整成对中命中退役清单的 38 条已剔除；247 是全仓退役总数）复算，mid-band SD_Δ=0.258 → n=50 双侧半宽 **7.16pp**，而非 board 声称的 4.6–4.9pp；补算功效后发现 **Finish cell 在 n=50 下 NI 功效仅 40%（δ=0）/ 24%（δ=−1.64pp）**。结论：最可能让 P5 判失败的不是模型变差，而是四个"预期不变"格子的精度不足——与 P4 同型                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                | 触发 expert 咨询与 owner 重新拍板；D-P5-2 / D-P5-5 转历史                                                                                                                                                                                                                                                                                                                                |
| 2026-08-06 | **Expert 咨询（GPT-5.6 Sol, high effort，有界 5 问）**：判定 600 holdout 算术错误不可救；NI 用单侧 95% / superiority 用双侧（预注册后正当）；`√2·SD_A` **不是有效上界**（观测 SD_B > SD_A）；SD=0.258 只能称规划值（arm A 筛选量同时进 Δ，条件选择效应）；holdout 每 family 一个任务把 DEFF 压到 ≈1；seed 配对不预先折算方差收益（轨迹分叉即失效）；不上 partial pooling。记录：`research-proposal/expert-consult-p5-power-sizing-20260806.md`（含原文与我们与 Expert 的一处分歧说明）                                                                                                                                                                                                                                                                                                                                                                                                                                                 | 方法学修正全部采纳；结构建议部分采纳                                                                                                                                                                                                                                                                                                                                                          |
| 2026-08-06 | **owner 拍板 D-P5-7（acceptance & sizing v2）**：holdout 600 → **1,000**（Escalate 4×50 / FWR 4×100 / Finish 4×100）；总任务 2,700–2,800 → **3,100–3,200**；T5 evaluation 9,600 → **16,000 episodes**；判定结构改为 aggregate superiority + **3 个终局全部过 −5pp 单侧 NI** + ≥2/3 终局下界>0 + **8 个稀有动作 cell 全部过 NI 且 ≥6/8 下界>0** + **cell 塌方否决扩到全部 12 个 cell** + HV + judge；**4 个 Finish cell 降为 descriptive**（n=50–100 下 NI 功效不足，改由终局层 n=400 承担，功效 99%/84.7%）；`√2·SD_A` 公式作废；holdout 每 family 一个任务；seed 配对为评测卫生但不记 sizing 收益；预注册再定 n 规则 + floor-governs + 与 T4 Finish tripwire 联动。**D-P5-6 的"binding gate 是广度条款"方向被修正为"binding 的是 Finish 侧 NI 精度"**                                                                                                                                                                                        | 阈值/配额/预算变更，owner 授权；D-P5-2 / D-P5-5 转历史记录；w2/w3 已派工改造实现                                                                                                                                                                                                                                                                                                                     |
| 2026-08-06 | **P5-T1 独立审查（reviewer, max effort）= 需改后合并**，1 阻塞 + 1 需改，均已认可并派工：**B-1**（阻塞）`resolved_roots` 是活体测量值却进了 `verify` 逐字节重算的 `pools_report.json`，违反 Rule 7，且已实际发作（主树 verify 报 artifact drift；orchestrator 已独立复现）→ 从序列化字节移除，重建产物，两种环境状态各验一次；**R-1** `assert_pool_valid` 对空池与全 `NOT_APPLICABLE` 池放行，是 T3 收尾门的静默出口（正是"注册了但没生效"那类形态）→ n/a 计入 invalid 且空池 raise。reviewer 另确认判决路径 fail-closed、确实复用 registry 未重实现判据、旁路检测测试对 registry 失效敏感（SOFT 变异实验）、回退路径 pin 失配一律 raise 无降级、15 项测试无恒真断言（6 组变异实验）                                                                                                                                                                                                                                                                                                                             | 交付质量证据；修法各两行级；五池数字不变                                                                                                                                                                                                                                                                                                                                                        |
| 2026-08-06 | **契约 v2 + 判定函数 v2 合入主树**：`plan030_p5_contract_v2`（HOLDOUT_TOTAL=1000、CELL_N_FLOOR_BY_TERMINAL={Esc 50, FWR 100, Finish 100}、TERMINAL_MARGINAL_MIN_N={200,400,400}、RESIZE_LAYERS 四层表、`√2·SD_A` 标记作废、v1 记录 additive 保留）+ 判定函数实现 G1–G10（单侧/双侧分位数取自同一批 bootstrap，不跑两遍），29 项合成 fixture 测试全绿                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          | 判定门在 T5 之前实现并 hash 冻结，消除"见数据后定门"风险                                                                                                                                                                                                                                                                                                                                          |
| 2026-08-06 | **T2 功效计算修正验证**：修正后的预注册再定 n 规则在 v2 规划 SD 下**正好回到 owner 配额**（Esc 50 / FWR 100 / Finish 100 → holdout 1,000、T5 16,000 episodes），Finish 塌方公式 n=83 < 地板 100、终局合并 NI 需 275 < 地板 400。worker 独立复现 38/110 口径与各层规划 SD（差异 0.6%–4.2%，FWR-mid 最大），并确认 **sizing 由地板主导、对 1–4% 的 SD 偏差稳健**                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     | 配额决策不依赖 SD 的精确值；口径混用已逐层标注                                                                                                                                                                                                                                                                                                                                                   |
| 2026-08-06 | **两项审查意见修完并合入**：B-1 `resolved_roots` 从 `verify` 重算的字节里移除（产物 sha 变 4d5fc103…，在"phase3 文件缺失走回退"与"可直接读到 phase3 文件"两种环境状态下 verify 逐字节一致，Rule 7 合规）；R-1 `assert_pool_valid` 现在把 `NOT_APPLICABLE` 计入 invalid 并拒绝空池。审计路径的 valid/invalid/n-a 三态语义不变，五池数字不变。测试 15 → 18                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   | 治理门的证据现在可复验；T3 收尾门无静默出口                                                                                                                                                                                                                                                                                                                                                     |
| 2026-08-06 | **契约 v2 内勘误（D-P5-OWNER-10）**：`RESIZE_LAYERS` 原先把 escalate_cell / finish_cell 的 sd 都填成 mid-band 总体的 0.258，导致按契约表原样解析会得 escalate n=65 > 地板 50 → holdout 1,060，与 owner 拍的 1,000 自相矛盾。改为逐层用各层自己的 SD（escalate 0.158 / fwr 0.319 悲观 / finish 0.252），并逐层带 `sd_reproduced` / `sd_reproduced_n` / `sd_pool_n` 复现 provenance；`SD_DELTA_PLANNING=0.258` 语义收窄为"仅 aggregate 层与敏感性分析，绝不作单层定尺寸 SD"；`validate_contract` 强校验逐层 sd 防回归。按契约表原样解析现在精确回到 Esc 50 / FWR 100 / Finish 100 → holdout 1,000 / T5 16,000，并有测试钉死。freeze_sha256 824d4877 → 4fc50d13                                                                                                                                                                                                                                                                          | 消除 hash 冻结契约内部的算术矛盾；不推 v3（v2 内勘误，决策记录含旧算术复现）                                                                                                                                                                                                                                                                                                                                |
| 2026-08-06 | **precision 模块绑定契约为唯一事实来源**：NI margin、三个 z 值、四层地板、配额、K、悲观 SD、目标效应全部从 `plan030_p5_contract.py` 读取，不再写死；新增 `resolve_contract_constants()` 供断言与敏感性分析；契约结构若被改会显式抛错而非静默漂移                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            | 消除两套数字并存的漂移风险                                                                                                                                                                                                                                                                                                                                                               |
| 2026-08-06 | **P5 CPU 前置全部完成并集成**：主树全量 pytest **3136 passed / 8 skipped**（基线 3065/8，+71 项新测试，零回归）；ruff + mypy strict 对四个新模块全过；三个模块的 `verify` 均 PASS。交付 = `plan030_p5_validity_gate.py`（T1）+ `plan030_p5_contract.py` / `plan030_p5_verdict.py`（T0/T6）+ `plan030_p5_precision.py`（T2 CPU 前置）+ 6 个 data/evidence 目录 + 3 份测试 + ADR + expert 咨询记录。**尚未 commit，等 owner 授权**                                                                                                                                                                                                                                                                                                                                                                                                                                                       | 0 provider / 0 CUDA / 0 训练 / 0 正式评测；GPU 主机仍未开机                                                                                                                                                                                                                                                                                                                              |
| 2026-08-06 | **owner 授权 commit + push**（规则 14）：`2e1a6f4ff7a6d9b3ec6bc7bca43c8d7034e8774c`，31 files changed / 8,632 insertions。本地与远端 SHA 一致，`git ls-remote origin refs/heads/sunxichen/phase6-rl-exp` = `2e1a6f4f…` 已验证                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       | P5 CPU 前置发布完毕；下一个动作是 owner 开 GPU 主机 + 批 T2 probe                                                                                                                                                                                                                                                                                                                            |
| 2026-08-06 | **board 簿记补齐**（owner 指出 task table 与 acceptance ledger 落后于实际状态）：P5-T1 → DONE/ACCEPTED；P5-T2 → CPU 前置 ACCEPTED、GPU probe BLOCKED；P5-T6 → verdict 实现 ACCEPTED、判定执行 BLOCKED；acceptance ledger 四行填入真实 ruff/mypy/pytest 结果与 self-hash；board state 改为"CPU 前置全部完成，唯一阻塞是 owner 开机 + 批 T2 probe"                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         | 仅簿记；无阈值/范围/授权变化                                                                                                                                                                                                                                                                                                                                                             |
| 2026-08-07 | **实测推翻「T2 可以先跑」的隐含前提**：按 12 cell 统计 T1 gate 的 833 条判决，有效 584 条但 **3 个 FWR cell 有效供给 = 0**（52 条有效 FWR 全在 withdrawal_for_purchase）；又遍历 49 个 boundary 组合确认 **abq 无任何 boundary 通向 FWR**，hv2 移出后只剩 adversarial identity_impersonation。结论：T2 probe 在现有池上只能覆盖 9/12 cell，等于在 G4/G5 硬 gate 的格子上盲跑                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | 事实发现；直接触发 T3 拆分决策                                                                                                                                                                                                                                                                                                                                                           |
| 2026-08-07 | **owner 拍板 T3 拆分**：T3a（pilot 生成，**前置于** T2 GPU probe）/ T3b（批量 ~3,100–3,200 + 分区冻结，**后置于** T2）。task table、file-range 矩阵、T2 依赖（改为 T1 + T3a pilot）同步。真正依赖 T2 的只有难度定位、SD/DEFF 重估→再定 n、pilot-family 排除清单三项                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           | 范围/排序变更，owner 授权；阈值与配额不变                                                                                                                                                                                                                                                                                                                                                    |
| 2026-08-07 | **第二轮 CPU 前置三 lane 开工**（上限 3 并发，写入范围互不重叠，各自独立 worktree）：`w1_fwr`（FWR 破零 + cell recipe，schema 由 orchestrator 锁定）、`w2_gen`（pilot 生成器 + L1–L3 难度校验器 + 多样性 gate + 180 条 dry-run）、`w3_probe`（probe packet + headroom/kill-point + SD/DEFF 重估 + 再定 n 执行）。三份自包含 brief 落在 `phase6/handoff/`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             | 0 provider / 0 CUDA / 0 训练 / 0 评测；GPU 主机仍未开机                                                                                                                                                                                                                                                                                                                                |
| 2026-08-07 | **训练侧覆盖矩阵交叉核对（owner 提供** `plan030_sft_coverage_audit_evidence`**）→ 发现两个被 G4/G5 硬 gate 的 cell 训练供给近零**：从 `coverage_matrix.json` 的 `matrix_full` 逐 cell 汇总（base+booster），`account_balance_query×Escalate` **= 0 行**、`account_balance_query×FWR` **= 7 行**（仅 identity_impersonation，booster 0 行）；其余稀有动作 cell 为 lrq×FWR 86 / purchase×FWR 103 / rent×FWR 31 / lrq×Esc 407 / purchase×Esc 230 / rent×Esc 306。联动后果：若这两格在 ckpt720 上是死池，G5「8 个稀有动作 cell 中 ≥6 个下界>0」的 slack = 0，且 GPU-E gate 的 B4 kill point（≥8 个非 Finish cell 落 2–6/8 带）直接 FAIL                                                                                                                                                                                                                                                                         | 事实发现；预注册预测已下发三个 lane；**尚未**改动任何 gate 阈值（阈值变更须 owner 决策）                                                                                                                                                                                                                                                                                                                     |
| 2026-08-07 | **自我更正（board 记录 5 的一处不完整）**：此前称"能通向 FWR 的 boundary 只有 lrq BD-C5 settled / purchase BD-C1、BD-C8 / rent BD-C8"，遗漏 **lrq BD-C6** `no_loan`（`golden_chain_loan_bd_c6_no_loan` 委托 BD-C5 settled，终局 FWR，对应训练供给最好的 `no_active_loan` 78 行）。修正后的结论：**12 个 cell 中只有** `abq×FWR` **一格完全没有 boundary 路径**（只能走 adversarial identity_impersonation），不是三格。T3a 的风险集中度因此下降，但 abq 侧（Escalate 0 行 + FWR 7 行）成为新的主风险                                                                                                                                                                                                                                                                                                                                                                                                                 | 事实更正；不改授权与配额                                                                                                                                                                                                                                                                                                                                                                |
| 2026-08-07 | **addendum A 下发三个在飞 lane**：`phase6/handoff/p5_addendum_a_coverage_matrix.md`。w1 配方优先级改为"优先有训练供给的 boundary 家族（contract_not_filed 74 / no_active_loan 78 / cooldown 28）、identity_impersonation 仅作 abq 的唯一路径"，并要求配方带 `training_rows_base_plus_booster` 与 `trigger_family`；w2 要求给出"按训练供给调整 L1/L2/L3 配比"的建议表（默认仍均分，不自行改默认）；w3 要求把 pre-probe 预测表落成 `pre_probe_predictions.json` + headroom 输出"预测 vs 实测"对照 + `g5_slack_cells` / `b4_dead_nonfinish_cells` 字段                                                                                                                                                                                                                                                                                                                                                           | 只增只读事实与报告要求；写入范围、红线、阈值均不变                                                                                                                                                                                                                                                                                                                                                   |
| 2026-08-07 | **board 头部上游参考补齐 + 口径教训入档**（owner 提问触发）：头部新增「上游数据证据」一行，与规划文档显式区分（`plan030_sft_coverage_audit_evidence/out/coverage_matrix_report.md` + `coverage_matrix.json`、`plan030_p5_t1_validity_gate_evidence/`、`plan030_p5_t2_precision_evidence/`），头部上游文档行补上 `expert-consult-p5-power-sizing-20260806.md`、Note 031 全路径、T0 ADR。§Trusted facts 追加一行：覆盖矩阵**按 gating 轴（task_type × terminal）重新汇总**的逐 cell 训练行数，并记录口径教训——覆盖审计按 `terminal × trigger` 汇总、而 gate 按 `task_type × terminal` 判定，轴不一致使「abq×Escalate 训练行=0」这个决定 B4/G5 的事实虽在仓库内且被 board 引用，仍迟了两天才被看见；此后引用测量产物必须与被 gated 的轴一致                                                                                                                                                                                                                                          | 仅簿记与口径规范；原有 trigger 轴汇总行保留不改写（红线 7）；无阈值/范围/授权变化                                                                                                                                                                                                                                                                                                                             |
| 2026-08-07 | **新增 D-P5-8（trigger 嵌套于 task_type：三层语义）**，owner 授权由 orchestrator 定：① gating 层保持 12 cell，**契约与 verdict 一字不改、不推 v3**；② trigger 作为 cell 内嵌套约束，在 **T3b 分区冻结时 fail-closed 断言**（被用到的 trigger 在该 cell holdout 内 n≥8；|域|≥2 且至少两个域内 trigger 有非平凡训练供给时单 trigger 份额 ≤70%；|域|=1 的 abq×FWR 标 `single_trigger_cell`）；③ 5 个跨 ≥2 task_type 的 trigger 做**预注册 descriptive 跨 task_type 迁移分析**（零额外 episode，不得改变 PASS/FAIL）。**自我裁剪**：否决新建 trigger 域图强制模块（域约束已由 `GOLDEN_CHAINS_BOUNDARY` 查表 fail-closed + G7 的 n≥8 天然覆盖，只需文档化）、否决新增 G11。**不强制把域内全部 trigger 塞进 gated cell 的 holdout**——`bank_not_linked`/`frozen` 在多个 task_type 上 0 训练行，强塞会拉低该 cell 均值、进一步压缩已为 0 的 G5 slack；改为**报告**每 cell 缺哪些域内 trigger                                                                                                                               | 语义/设计层变更；阈值、配额、判定函数与预算均不变                                                                                                                                                                                                                                                                                                                                                   |
| 2026-08-07 | **目标句勘误（D-P5-8）**：Objective 与头部目标行的「(task_type × 终局动作 × 触发类型) **完整格子**」是不存在的对象——trigger 嵌套于 task_type，域内非 Finish (cell,trigger) 组合只有 **22 个**，且 5 个 trigger 与 task_type 完全混同（combined_loan / loan_overdue / contract_buyer_mismatch / contract_not_filed / no_active_loan）。读作「在 12 个 cell 上 gate，并在每个 cell 的**域内** trigger 组成上保持广度与透明」。T8 write-up 禁止 trigger 粒度正向 claim，禁止把 `single_trigger_cell` 的结论说成 cell 级泛化                                                                                                                                                                                                                                                                                                                                                                                               | 仅措辞与 claim 边界；不改任何 gate                                                                                                                                                                                                                                                                                                                                                     |
| 2026-08-07 | **T3a / T2-probe CPU 产物 ACCEPTED 并合入主树**：w1（4/4 FWR cell feasible、30/30 VALID、变异实验证明 gate 真判）、w2（180/180 accepted、模板份额 8.3%、144 family 并永久排除 holdout、零 provider）、w3（packet 冻结 + 17 条 parity 断言 + kill-point/headroom 判据冻结 + 再定 n 精确回到 1,000/16,000 + 诚实声明单臂无法定 SD_Δ）。主树全量 pytest **3208 passed / 8 skipped**；三个 `verify` 全 PASS；篡改一字节 fail-closed 已复现。orchestrator 修正 w2 两个测试文件的 mypy 口径问题（`gate` re-export ×5、`Literal` ×2）                                                                                                                                                                                                                                                                                                                                                                                    | 0 provider / 0 CUDA / 0 训练 / 0 评测；尚未 commit                                                                                                                                                                                                                                                                                                                                 |
| 2026-08-07 | **如实记录既有环境缺口**：`test_mypy_src_unit_tests` 在本机**基线即红**（移出本轮全部新文件后复跑仍红），原因是 `phase6/art/{monitoring,minloop_launcher}.py` 引用的 `wandb` 不在 `pyproject.toml` 任何依赖组（属 CUDA 主机 ART venv）。**未自行改该 gate 测试**（把门改绿需 owner 可见）；候选：加入 `_MYPY_EXCLUDE_FILES`（有先例）或保持红并在 ledger 注明                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            | 事实记录；acceptance ledger 的「full pytest 绿」在本机不可复现，需 owner 决定处理方式                                                                                                                                                                                                                                                                                                               |
| 2026-08-07 | **owner 决定：mypy release-gate 保持红并在 ledger 注明**（不加 `_MYPY_EXCLUDE_FILES`、不装 wandb）。此后 board 内「full pytest 绿」一律读作 `3208 passed / 8 skipped / 1 known-red: mypy-gate(wandb, 既有)`；各 lane 自身 ruff + mypy --strict 仍为硬要求                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              | 口径固定；无代码变更                                                                                                                                                                                                                                                                                                                                                                  |
| 2026-08-07 | **owner 授权 commit + push（规则 14 已执行）**：`3e794ec4fa33fd26736e3e0814371c87b64b038b`，43 files changed / 10,879 insertions。`git ls-remote origin refs/heads/sunxichen/phase6-rl-exp` = `3e794ec4…`，本地与远端一致已验证                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | P5-T3a CPU 产物 + T2 probe CPU 侧 + D-P5-8 发布完毕                                                                                                                                                                                                                                                                                                                                |
| 2026-08-07 | **owner 授权 pilot 真实生成（provider）**：orchestrator 铸出 receipt `phase6/artifacts/plan030_p5_t3a_live_generation_evidence/owner_provider_authorization_receipt.json`（sha256 `d24051113dac…`，已 pin 进生成器常量），绑定 `target_count=180 / per_cell_per_level=5 / max_attempts_per_target=3 / provider_call_budget_cap=540 / deepseek-v4-flash / opening_mode=llm_required / fwr_cell_recipes_sha256=affe1173… / published_commit=3e794ec4…`；`authorization_boundaries` 中 cuda / training / formal_eval / k8 / gpu_power_on / holdout_entry / bulk_t3b **全部 false**；`staged_spend_requirement` 规定先 2 target / ≤6 调用的有界烟雾测试再全量                                                                                                                                                                                                   | 首次 P5 provider 支出授权；GPU 仍未授权、未开机                                                                                                                                                                                                                                                                                                                                            |
| 2026-08-07 | **真实 recipe 接入发现两处接口不匹配（orchestrator 在花钱前拦下）**：① 生成器原先要求 recipe 文件内**每条**都 `feasible=true`，而 orchestrator 钉死的 schema 故意保留 infeasible 条目（带 `infeasible_reason`，如 hv2 已移出 exit surface、abq 无 BD-C3→FWR 映射）→ 已改为跳过 infeasible 但强制其带 reason，且断言每个 task_type ≥1 条 feasible；② 真实 recipe 的 `required_metadata` 用点分路径（`metadata.adversarial_flag`、`metadata.opening_claims.`*），生成器应用器只认裸字段名 → `abq×FWR` L1 40/40 尝试全败。**归因：orchestrator 定接口时未钉死键约定**，非 worker 失误。修消费侧而非 `cell_recipes.json`（后者 sha 已进 receipt 绑定）                                                                                                                                                                                                                                                                                                       | 若不先做真实 recipe 的 offline 复跑就直接开 provider，会在花钱后才发现；分段支出纪律生效                                                                                                                                                                                                                                                                                                                   |
| 2026-08-07 | `w4_live` **开工（主树内，无 worktree，owner 同意）**：阶段 1 = 真实 recipe 接入 + offline dry-run 180/180 + 测试（零花费，做完停在审批点）；阶段 2a = 2 target / ≤6 调用有界烟雾；阶段 2b = 全量 180。brief `phase6/handoff/p5_t3a_brief_w4_live.md` 含已知集成风险一条：`abq×FWR` 的 L2 机制依赖「开场文本不含第三方 id 字面值」，在 `llm_required` 下不再自动成立，要求实测难度校验器是否真的拒绝并重试                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                | 单 worker；写入范围限 5 条路径；禁止破坏性 Git 与 commit                                                                                                                                                                                                                                                                                                                                     |
| 2026-08-07 | `w4_live` **阶段 1（offline，零花费）ACCEPTED**：真实 `cell_recipes.json` 接入完成——`required_metadata` 改为路径感知应用器（允许根 `metadata`/`hidden_truth`/`reveal_policy`，`opening_claims` 7 键白名单，散文描述符转为**校验**而非放行，未知根/字段/描述符一律报错），`required_db_state` DSL 扩到整表清空与 id 描述符且仅限 `id` 字段，补丁后重派生 golden 并全量校验。**worker 另找出第二根因**：构造搜索每轮用同一 rng，`materialize_adversarial_opening` 的 `rng.choice` 每次选中同一无 `{other_id}` 模板 → `abq×FWR` L1 40/40 同一失败；修法 = 构造 rng 随 try_index 重播种。orchestrator 亲验：真实 recipe dry-run **180/180**（252 尝试 / 72 拒绝：difficulty 32 / dup-opening 28 / build 12）、36 个 (cell×level) 组各 5 条、模板份额 8.33%、每 cell distinct family 12、cell 内零重复开场、`provider_calls=0`、`verify` PASS、`tests/unit` 1274 passed / 7 skipped、ruff clean                                                                                             | 花钱前完成接口对齐；仍 0 provider / 0 CUDA                                                                                                                                                                                                                                                                                                                                             |
| 2026-08-07 | **offline dry-run 证据由 fixture 版换成真实 recipe 版（orchestrator 执行）**：搜索 rng 修复后，`3e794ec` 里基于 fixture 的 dry-run 证据已无法逐字节复算（7 个文件 byte mismatch，orchestrator 实测）。因该产物是显式标注的 **non-scientific offline dry-run**、其存在意义仅为「真实 recipe 就绪前证明接口可用」，故**退休 fixture 版、以真实 recipe 版重建** `phase6/data/plan030_p5_t3a_pilot_dryrun_v1/` 与 `phase6/artifacts/plan030_p5_t3a_generation_dryrun_evidence/`（现 `verify` PASS，`consumed_cell_recipes.json` sha = `affe1173…` = receipt 绑定值）。**教训**：把「接口演示」做成带 byte-verify 的冻结产物，会让任何后续算法修复都变成证据漂移；此类演示产物今后应放临时目录或明确标注可重建                                                                                                                                                                                                                                                                 | 证据自洽性恢复；无科学结论依赖该产物                                                                                                                                                                                                                                                                                                                                                          |
| 2026-08-07 | **三条 orchestrator 决定下发** `w4_live`**（阶段 2）**：① hand_build L2 的「生成即丢弃」provider 调用（5 次 / 540）**接受，不改 src**，但 ledger 必须显式标记 `discarded_hand_build_opening` 并在报告给出确切次数；② 记录事实：abq×FWR L2 的 5 条 hand_build 开场是同一骨架换亲属称谓，pilot 可接受但 **T3b 在该 cell 要生成 100 条 holdout，沿用此骨架即「记忆而非泛化」**，列为 T3b 必解项；③ dry-run 两个目录改归 orchestrator，阶段 2 只写 `plan030_p5_t3a_pilot_live_v1/` 与 `plan030_p5_t3a_live_generation_evidence/`                                                                                                                                                                                                                                                                                                                                                                                                    | 权衡结论：不为 1% 的调用浪费改 src；把真正的风险（abq×FWR 开场同源）推到 T3b 明确记账                                                                                                                                                                                                                                                                                                                       |
| 2026-08-07 | **mypy gate 口径补精确（实测复现条件）**：`env -u PYTHONPATH uv run mypy src tests/unit` → 2 errors（wandb）；`PYTHONPATH="$PWD/src:$PWD" uv run mypy src tests/unit` → Success（198 files）。测试用干净环境调用故稳定为红。**判定以干净环境为准**；任何 lane 声称「mypy 全过」必须注明是否设了 `PYTHONPATH`，否则不作为证据                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         | 消除「同一命令两种结论」的口径漏洞                                                                                                                                                                                                                                                                                                                                                           |
| 2026-08-07 | `w4_live` **阶段 2a（有界烟雾，首次真实 provider 支出）ACCEPTED**：2 个 target 全 accepted，**4 次调用（上限 6）/ 2,579 tokens / 全** `ok`，ceiling 余量 536/540。orchestrator 亲验：ledger 4 行含 `discarded_hand_build_opening` 标记、全部 `NO_SECRET_HEADER_OR_ENV_VALUE_PERSISTED`、跨全部 smoke 产物扫描 **0 处 key 样式串**；并确认模板份额放宽由 `full_run = len(accepted) == TOTAL_TARGETS` 把关，全量 180 仍强制 ≤25%。**live 下难度校验器按设计工作**：`abq×Finish L1` 首次 LLM 开场未含身份证 → 派生 L2 → `LEVEL_UNDERDECLARED` → 拒绝重试，第 2 次 accepted                                                                                                                                                                                                                                                                                                                                                | 首次 P5 provider 花费已留痕；无密钥泄漏                                                                                                                                                                                                                                                                                                                                                  |
| 2026-08-07 | **发现 T3b 级硬问题：impersonation 开场骨架只有 2 条罐头模板**（orchestrator 查 `src/agentic_gov/adversarial_seed_generator.py`：`identity_impersonation` 仅 2 条，其中**只有 1 条含** `{other_id}`，而 tool 路由必需它）。后果：`abq×FWR` **这一格唯一的生成路线就是 identity_impersonation**，因此它的任务开场几乎全部以同一句罐头结尾、只有身份证号在变。pilot（15 条，用于难度校准）可接受；但 **T3b 要在该 gated cell 生成 100 条 holdout，沿用即「记忆而非泛化」**——与 Range-80 FWR 14/16 同源是同一失败形态。与另一条（L2 hand_build 开场同骨架换亲属称谓）叠加后，abq×FWR 的 T3b 工作量被显著低估：需要真正多样化的 impersonation 开场池（很可能是 src 级新增 + invariant 化的开场合约），不是配额问题                                                                                                                                                                                                                                                                                                  | 风险记账；不改本轮任何判据；T3b 规划必须吸收                                                                                                                                                                                                                                                                                                                                                    |
| 2026-08-07 | **批准 2b（全量 180，≤540 调用）**，并加三条只增记录不改判据的要求：① 2a 证据归档到 `plan030_p5_t3a_live_generation_evidence/smoke_2a/` 子目录并标注「bounded smoke, template-share relaxed, NOT the pilot pool」，不与 2b 权威产物同层；② 2b 报告须给出**每个 cell 的 distinct opening 骨架数**（数字归一化后统计），把同源程度量化；③ hand_build 丢弃调用的确切次数（预期 5）且 ledger 可单独筛出。任一 target 3 次内不过 → 停下报告，不许降标准或少生成                                                                                                                                                                                                                                                                                                                                                                                                                                                                             | 分段支出第三步；abq×FWR 同源程度将首次有确切数字                                                                                                                                                                                                                                                                                                                                                |
| 2026-08-07 | **2b 首跑 ABORT（真实发现，worker 按协议停下未降标准）**：`run p5t3a-live-v1-n180-179f67cd` 在第 8 个 target `lrq×Finish L1` 上 3 次尝试全被拒后 fail-closed abort；前 15 个 target 全 accepted、16 次调用全 `RESPONSE` 零 LLM 错误。**根因（实证非猜测）**：该 target 的 3 次构造全部滚到 `user_profile.id_number: reveal_when_requested`（ambiguity omit 率 30%）→ prompt 的 facts_to_reveal 无身份证 → LLM 开场无 id → `_requires_clarification` → 派生 L2 → `LEVEL_UNDERDECLARED` 拒绝。难度校验/有效性门/预算全部按设计工作，**问题是「构造抽签」占用了「付费重试预算」**。worker 用零花费 offline 全量重跑量化尾部：per-member 构造尝试直方图 `{1:132, 2:33, 3:10, 4:2, 5:2, 6:1}`，**180 个成员中 5 个需 >3 次构造**（2 个是 hand_build 短语去重碰撞），即现设计下全量有约 5 处结构性 abort 点，本次撞上第一个属预期内                                                                                                                                                                           | abort 证据保留（`aborted_run_manifest.json` + 16 行 ledger + attempts/）；累计花费 2a+2b-abort = **20 调用 / 12,878 tok**，占 540 的 3.7%                                                                                                                                                                                                                                                    |
| 2026-08-07 | **采纳方案 A：把免费构造搜索与付费 opening 生成解耦**（orchestrator 决定）。每 target 先用 offline 构造搜索（≤40 次，复用**同一套**难度校验/有效性门/去重规则，禁止写更弱的近似预筛）找到结构上可过的构造，再对选中构造做 `llm_required` 重建触发 provider 调用并复验；**LLM 特有失败（开场不含所需线索/不过合约/不过门）仍照常消耗重试预算**。**语义零变化、无需新授权**（每目标 ≤3 调用、总上限 540、receipt 不变）。否决方案 B（把 `max_attempts_per_target` 提到 ≥6 → 动 receipt 绑定，为可用排序解决的问题多要授权不划算）与方案 C（只治 1/5 个 abort 点）。**归档为规则 5 的一次应用**：「gate ordering follows cost」这次的代价单位是 provider 调用而非 GPU 分钟——凡静态可决的淘汰都必须发生在付费之前                                                                                                                                                                                                                                                                                                                                            | 修复不改任何判据；abort 轮与新一轮的花费各自可独立审计                                                                                                                                                                                                                                                                                                                                              |
| 2026-08-07 | **2b 第二次 ABORT（双成员开场碰撞，构造层死锁）**：方案 A 已实现（免费预筛 + 付费重建，worker 还修了 `_target_specs_from_ladder` 的 alloc 槽 bug 与跨 level 去重 bug），但真 2b 在第 12 个 target `abq×Finish L2 alloc3 member1` 上 fail-closed abort。**铁证**：同 persona 双成员的 LLM prompt 逐字节相同（facts/omit/late/vague 全同）-> temperature 0.2 下 LLM 输出 raw_response_sha256 相同 -> cell 内零重复开场 gate 拒全部候选。worker 零花费离线映射出 10 个"单签名"双成员 target（abq/lrq 的 L1/L2 各 cell），rent/pur 有 2+ 签名可逃生、L3 有 8–20 签名安全。**根因不是判据问题**：难度/门/去重/预算全按设计工作，是"同 persona 双成员 × 确定性 prompt × 零重复 gate"的构造层死锁，消费侧无解                                                                                                                                                                                                                                                                               | 累计花费 2a+abort1+abort2 = **32 调用 / 20,718 tok**（540 的 5.9%）；两轮 abort 证据各自保留可独立审计                                                                                                                                                                                                                                                                                             |
| 2026-08-07 | **orchestrator 授权一次有界 src 修复（prompt-salt 方案）**，在 owner "continue" 授权下做的工程判断：`src/agentic_gov/task_factory/expression.py` 的 `_build_llm_prompt` 加 `prompt_salt: str                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              | None = None`（**默认 None = 现有字节不变**，保证向后兼容与 offline 不受影响）；salt 非空时插一行确定性中文风格变化指令，**不得改变任何事实性约束**（必须包含/绝不透露字段不动），只做表达层变化；salt 由 task_id 派生、同 task 重试同 salt。否决 seed/温度变异方案（seed 可能被 API 静默忽略；温度变异不产出真实开场多样性）。**硬约束**：禁动 invariant/golden/schema/开场合约/任何判据；回归须全量 pytest 不新增 fail、offline dry-run 仍 verify PASS、既有 src 精确字符串单测字节不变。**这是 P5 第一次为 pilot 改 src**，范围扩展如实记入并向 owner 报告 |
| 2026-08-07 | **2b 第三次 ABORT（prompt-salt 部分失效）**：salt 机制机械工作（排演 180/180、offline 字节不变、回归全过），真 2b 推进到第 26 个 target 后在 `abq×Escalate L2 alloc3 member1` 撞模型归一化--三个不同 task_id、两个不同 salt、两个不同候选构造，模型输出 raw_response_sha256 仍逐字节相同（`d1bd…`）。即模型对"无事实字段 + clarify persona"的退化 prompt 收敛到同一通用开场，风格级 salt 推不动。salt 在有事实字段的格子（abq×Finish L1/L2）有效、在退化 prompt 格子失效                                                                                                                                                                                                                                                                                                                                                                                                                                                                       | 累计 2a+abort1+2+3 = **58 调用 / 37,944 tok**（540 的 10.7%）；三轮 abort 证据各自保留                                                                                                                                                                                                                                                                                                      |
| 2026-08-07 | **回答 owner 提问「现在是 opening 的问题吗 / 用 live mode 合成 opening?」**：是 opening 问题，但**已经在 live mode**（`llm_required` + 真实 deepseek-v4-flash）。碰撞是 live mode 对"同 persona 双成员"产出逐字节相同开场（prompt 同 + temperature 0.2 近确定），"换 live mode"不是解。根因 = pilot 的双成员 family 设计（4 alloc 槽 × 3 level < 15/cell，故 36 槽各生 2 成员凑 180）；而 holdout 按 D-P5-7 是 family-unique，**不双成员**，故碰撞是 pilot 独有                                                                                                                                                                                                                                                                                                                                                                                                                                               | 事实澄清；owner 的方向不适用，根因在 family 设计                                                                                                                                                                                                                                                                                                                                             |
| 2026-08-07 | **决定：撤回 src prompt-salt，pilot 改单成员家庭**（orchestrator 判断）。单成员确定性消除碰撞源（不同 family 不同 persona 不同 prompt 不同输出），不与模型归一化赌；salt 只部分有效且单成员后不需要，src 不留投机性改动故撤回（`git checkout -- src/.../expression.py` + 删消费侧 salt threading）。代价：4/level × 3 × 12 = **144 条**（低于 board 的 150–180，但每 cell 12 条对难度校准够用；probe 1152 episodes 仍在 packet 预算 2000 内）。offline dry-run 证据授权重建以保持与新代码自洽。若后续要回 180 需扩 persona 池（内容工作，另议）                                                                                                                                                                                                                                                                                                                                                                                                              | src 范围回退到本轮 brief 原状；pilot 规模 180->144（calibration 可接受）；碰撞确定性消除                                                                                                                                                                                                                                                                                                             |
| 2026-08-07 | **更正上一条「碰撞是 pilot 独有」的说法（owner 质疑触发，原说法不准确）**：碰撞的真实机制 = **退化 prompt（开场无随 seed 变化的事实字段，典型为 Escalate(冻结)/FWR(冒名) 的 L2/L3，判别证据是隐藏工具报错而非开场要说的事实）+ persona 复用**。同 persona -> 同 prompt -> temperature 0.2 下 LLM 输出逐字节相同。pilot 单成员能避开**仅仅因为 4/level 正好用掉 4 个不同 persona、零复用**；T3b 要在某 cell 生成 50 条 holdout、L2 占 ~17 条而 clarify persona 池只有 4 个时，必然 persona 复用 -> 撞 within-cell 零重复门。**结论：所有"开场无事实字段"的 cell×level 在 T3b 都会撞，不止 abq×Escalate**                                                                                                                                                                                                                                                                                                                                                                            | 更正事实认定；pilot 单成员修法对 pilot 仍成立，但不能外推到 T3b                                                                                                                                                                                                                                                                                                                                    |
| 2026-08-07 | **T3b 开场多样性列为开工前必解设计项（两个独立阻塞）**：① **退化-prompt 碰撞**（L2/L3 无事实字段 cell × persona 复用）--候选解：扩 persona 池到所需规模 / 给退化-prompt 任务注入随 seed 变化的开场内容 / 收窄 gate 从 within-cell 到 within-family（不同实体说同样话是真实的，但会损害 probe 的样本独立性，需权衡）；② **impersonation 罐头模板仅 2 条**（abq×FWR 100 条 holdout 全共享同一罐头结尾）--需 src 级扩模板池。两者都不是 pilot lane 范围，标记为 T3b 设计任务                                                                                                                                                                                                                                                                                                                                                                                                                                                                                | T3b 规划必须吸收；pilot 不背这个锅                                                                                                                                                                                                                                                                                                                                                      |
| 2026-08-07 | **2b 第四次 ABORT（单成员版，模型 persona 锚定跨 alloc 收敛）**：单成员消除了同 person-persona 双成员碰撞，但模型对「无事实字段」的 L2 退化 prompt 按 persona 锚定输出，跨 alloc（不同 persona）仍收敛到同一文本——`alloc0(compliant/calm)` 与 `alloc2(suspicious/calm)` prompt 不同，LLM 输出逐字节相同（`d3639f5d5e`），且该文本跨 cell/跨 run 稳定（是 suspicious/calm 的锚定文本）。`prefilter` 无法预见（它用 offline 开场做代理，与 LLM 输出空间不相交）。累计 2a+abort1..4 = **78 调用 / 50,989 tok**（540 的 14.4%）；体系已确证：**这是模型行为墙，消费侧（构造/persona/预筛）无解**                                                                                                                                                                                                                                                                                                                                                                           | 体系性结论：pilot 卡在 LLM 输出分布集中 × cell 内需 N 个不同文本                                                                                                                                                                                                                                                                                                                                 |
| 2026-08-07 | **owner 定方向：降低 opening 重复度（拒绝「少生成」与「词法钩子模板化」）**。据此选型：模型侧采样多样性 = **升温（temperature 0.2→~0.7）+ seed（deepseek 端点支持，从 task_id 派生、可复现）**，配合既有 cell 内零重复 gate 重试。否决：词法钩子（模板化，结构级重复换文本级重复）、缩减目标数（回避而非解决）、概率性重跑（不收敛）。**先有界测量再全量**（前 4 次 abort 的教训）：在退化 cell 升温+seed 下生成 4 条，量实际碰撞率 + 难度通过率 + 预算影响，确认降下来才跑全量 144                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          | 第三次为 opening 开 src（`_llm_generate_opening` temperature 不再写死 + 接受 seed），保持默认向后兼容；真实失败驱动的标准杠杆                                                                                                                                                                                                                                                                                 |
| 2026-08-07 | **升温 + seed 有界测量（决定性）**：seed 被端点接受（2 次调用验证：seed=1111 / 2222 输出不同，无报错）；关键退化 cell `abq×Escalate L2`（第 4 次 abort 撞 `d3639f5d5e` 的那个）在 temperature 0.7 + seed 下 **4/4 两两文本不同、全过难度+有效性门、5 调用（1 重试）**。seed 断开确定性锚定是命门。全量 144 预算估 158–187 调用（升温增重试），余 455，充足。**批准全量 144**，并要求逐 cell 报 opening 两两相似度度量（owner 要真实重复度，不是"恰好无精确重复"）                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | src 第三次改动（temperature 读 ContextVar 默认 0.2 向后兼容 + seed 参数）；累计 85 调用 / ~55,400 tok（15.7%）                                                                                                                                                                                                                                                                                     |
| 2026-08-07 | **全量 144 两次新 ABORT（都诊断为真 bug，非模型墙）**：abort#5 = seed 值域 bug（`int.from_bytes` 可达 2^64-1，端点合法范围 `[0,2^63)`，BadRequestError 400，失败 seed 全部 ≥2^63 完全相关；消费侧一行 mask 已修）；abort#6 = 温度 0.7 × chatty/wrap persona 系统性多句输出，撞冻结的「单句 ≤80 字」合约，expression 内部 3 次重试（同候选）吃光 per-target 预算。**关键确认：去重碰撞已消失**（abort#6 每 cell 4 条 sha 全不同），采样多样性在 owner 要的「降低重复度」维度上已达成                                                                                                                                                                                                                                                                                                                                                                                                                                                             | 累计 133 调用 / ~82,911 tok（24.6%，余 407）                                                                                                                                                                                                                                                                                                                                        |
| 2026-08-07 | **批准按 persona 分温（方案 1）**：clear/clarify（formal，去重风险区）→ 0.7 + seed（破锚定）；wrap（chatty/dialect/typo，多句风险区）→ 0.3（vague terms 天然多样 8–20 签名，低温保单句合规）。消费侧分温映射，src 不动（温度 ContextVar 支持逐调用覆盖）。否决：全量维持 0.7（chatty L3 格系统性失败，复现 2/2）、改单句合约（冻结）。**先零成本 stub 排演再全量真跑**（防第 7 次撞墙）；要求逐 cell 报 opening 两两相似度量化                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    | 消费侧改动；去重维度已解决，剩多句合规一个维度                                                                                                                                                                                                                                                                                                                                                     |
| 2026-08-07 | **全量第七次 ABORT（57/144，最大推进）**：分温映射后跑到第 8 个 cell 在 `lrq×FWR L3 alloc2` 撞「**固定 seed × expression 层内部质量重试确定化**」——同坏输出（两句开场，`8064a5891d` ×3）被钉死 3 次，候选 2/3 无机会。**对照实验 3 次调用：同 prompt、0.3 温、seed=base+1/2/3 → 3/3 全部单句**——0.3 温度本身保单句，abort 纯粹是固定 seed 确定化。**关键进展：去重碰撞零次（57 个 target 全 cell 两两不同）、分温后多句问题未再出现**——owner 要的重复度维度彻底解决。批准修复：journal 内质量重试变 seed（首次抽取 = base seed 保持「同 task 同 seed」语义，候选内部分子重试 = base+draw），消费侧、src 不动                                                                                                                                                                                                                                                                                                                                                                                     | 累计 213 调用 / ~135,025 tok（39.4%，余 327）                                                                                                                                                                                                                                                                                                                                       |
| 2026-08-07 | **orchestrator 设硬停条件**：若第 8 次全量再 abort，**停止补丁式修复**，做战略决策（放宽 pilot gate 的文档化权衡 / 重新设计 pilot 开场路径 / 降规模）。理由：7 次 abort 后每条线都长新墙 = 强信号；pilot 只是难度校准，不应无限消耗                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          | 风险控制；不再一轮轮微调                                                                                                                                                                                                                                                                                                                                                                |
| 2026-08-07 | **P5-T3a 真实 provider pilot 全量成功（144/144）**：journal 内变 seed 修复后全量一次通过（run `c7b988da`，148 调用全 `RESPONSE` 零错误，101,465 tok；140×1 + 4×2 调用/目标）。orchestrator 独立亲验：144/144 accepted、**每 cell 12 条零重复开场**（12 cell × 3 level 精确字符串全不同）、每 cell distinct family 12、模板份额 2.8%、`may_enter_gradient=true`、144 family 全 `permanently_excluded_from_holdout`、有效性硬门全过、offline verify PASS、全量 pytest 1280/7 + ruff clean + mypy（干净口径 2 条既有 wandb 红）。**orchestrator 修一处 worker 引入的 mypy no-redef**（`_search_accept_live` 里两个 `traces` 声明，rename 为 `paid_traces` 仅作用于付费循环，共享 helper 的 `traces` 参数不动）                                                                                                                                                                                                                                | P5-T3a DONE/ACCEPTED；7 次 abort 全部保留证据                                                                                                                                                                                                                                                                                                                                       |
| 2026-08-07 | **重复度量化（owner 要的真实数字）**：逐 cell×level 两两 Levenshtein 归一化距离，min 0.043 / 中位 0.40 / max 0.660；**6/36 组 closest_similarity>0.8 全部集中在 L2 无事实格**（lrq×FWR L2 0.929、abq×FWR L2 0.957（hand_build 骨架）、abq×Finish L2 0.923 等），模型输出集中在「[称呼]+我想查/咨询一下[业务]，麻烦[您/你]看看」模板、仅称呼字轮换。**诚实结论：去重 gate 全过，但 L2 无事实格的真实重复度偏高，T3b 生成 holdout 时必须解决 L2 模板化**（不能沿用称呼轮换）。L1/L3 与 pur/rent 格真多样                                                                                                                                                                                                                                                                                                                                                                                                                                               | 量化 T3b 必解项；pilot 难度校准不受影响                                                                                                                                                                                                                                                                                                                                                   |
| 2026-08-07 | **累计花费台账（pilot 完成）**：2a 4 / abort1-7 195 / 测量诊断 14 / **全量成功 148** = **361 调用 / ~236,490 tok**（ceiling 540 的 66.9%，余 179，pilot 已完成不再花）。八轮 abort 证据 + smoke_2a/ + receipt 全部原样保留，独立可审计。hand_build 丢弃调用 4 次（ledger 可筛）                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             | provider 授权台账完整；T3b 批量生成预算需另行 owner 授权                                                                                                                                                                                                                                                                                                                                      |
| 2026-08-07 | **P5-T3a 全链路 8 次执行的经验（记入 governance）**：① 构造抽签不能占付费预算（规则 5 的 provider 版）；② 同 persona 双成员 × 确定性 LLM = 必然碰撞 → 单成员；③ 模型对退化 prompt（无事实字段）persona 锚定 → 温度 + seed 破锚定（seed 是命门）；④ 升温与多句合规冲突 → 按 persona 分温；⑤ 固定 seed × 内部质量重试 = 重试确定化 → journal 内变 seed；⑥ seed 值域 [0,2^63) 是端点约束不是实现细节。**T3b 开工前必须有一个比这更可预测的开场多样性机制**（本轮的 8 次执行是逐墙打通，T3b 规模下不可接受）                                                                                                                                                                                                                                                                                                                                                                                                                                                                      | 为 T3b 规划提供经验基线                                                                                                                                                                                                                                                                                                                                                              |
| 2026-08-07 | **owner 授权 commit + push（规则 14 已执行）**：`b583f6e3c8e89ccbb1e33a27888b6d0ad4d0b155`，394 files changed / +4,706（含 320 个 live 证据 attempts 审计文件、8 轮 abort ledger、smoke_2a、receipt、src temperature/seed knobs、board）。`git ls-remote origin refs/heads/sunxichen/phase6-rl-exp` = `b583f6e…`，本地与远端一致已验证。staged 内容密钥扫描 0 命中                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              | P5-T3a 全链路（CPU + 真实 provider pilot）发布完毕                                                                                                                                                                                                                                                                                                                                     |
| 2026-08-07 | **GPU 主机开机确认（owner）**：`ssh autodl_digitalcnzz` 可达；2× RTX 4090 空闲；`merged_4b_ckpt720` 在 `/root/autodl-tmp/checkpoints/agent_sft/qwen3_4b_lora_r128/`；torch 2.8.0+cu128 经 `/root/miniconda3/bin/python`；主机源码根 = P4 时代 `agentic-gov-p4-gpuc-source-c5f0abd`（git 0632e42，**stale，需同步当前 P5 代码**）；K8 probe 执行机制（`seeded_runtime` / `free_rollout_eval` / `sr5_combined_k8` / c15rek8 形状）在主机可复用。**T2 probe 所需的全部 CPU 前置（packet / headroom 判据 / SD-DEFF 重估器）已就位，只剩执行器 + 发射**                                                                                                                                                                                                                                                                                                                                            | 开机 = T2 probe 授权；Rule 1 批量收集主机事实完成                                                                                                                                                                                                                                                                                                                                          |
| 2026-08-07 | **pilot 规模 15→12/cell 与 probe packet 地板联动（orchestrator 记录）**：pilot 因开场多样性战役从 15/cell（180）落到 12/cell（144，单成员）；probe packet 的 `min_per_cell` 默认 15 与真实 pilot 冲突，实测 fail-closed（12 cell 全报 below 15）。**用** `--min-per-cell 12` **重建 packet（12/12 cell 覆盖）**。科学影响：probe 是难度校准（非 gating），12/cell × K8 = 96 episodes/cell 够估计 pass@8 带；12×8=1,152 episodes 仍在 packet 预算 2,000/1 session 内。**T5 判定用的 final holdout 配额（D-P5-7 的 1,000）不受影响**——pilot 规模是校准层的选择，不是判定层的选择                                                                                                                                                                                                                                                                                                                                                  | 校准层规模调整；判定层配额不变                                                                                                                                                                                                                                                                                                                                                             |
| 2026-08-07 | **T2 probe 真实 packet 重建 + GPU receipt 铸成**：用真实 pilot manifest（144 任务）重建 `probe_request_packet.json`（`--min-per-cell 12`，12/12 cell 全覆盖、每 cell 12 条；K=8、**1,152 episodes**、ckpt720、packet self-sha `1f440804…`）；GPU receipt `phase6/artifacts/plan030_p5_t2_probe_evidence/owner_probe_gpu_authorization_receipt.json`（sha `b3076fa1…`，绑定 packet sha / ckpt720 路径 / K8 / 1,152 episodes / judge config `5482babb…` / 双 4090 / commit b583f6e；authorization_boundaries 里训练/GRPO/正式评测/provider/T3b 全 false）。**主机 K8 执行机制确认可复用**：`sr6_c15_rek8_executor`（`C15VllmEpisodeExecutor` + host-preflight + 双 shard worker + merge_pairs，消费 execution freeze）正是产出 c15rek8 证据（precision 模块消费的形状）的那条路径                                                                                                                       | T2 probe 的 packet/receipt/执行机制三件齐备；下一步 = freeze 构建 + 代码同步 + 发射                                                                                                                                                                                                                                                                                                              |
| 2026-08-07 | **主机同步完成（Rule 4：开机前 CPU 侧全就绪）**：新鲜 P5 源码 clone 在 `/root/autodl-tmp/agentic-gov-p5-source`（git f6f0940 = 本地最新）；GPU 环境 = `/root/autodl-tmp/src/OpenPipe-ART-main/vllm_runtime/.venv/bin/python`（torch 2.11.0+cu128 / vllm 0.20.2 / pydantic 2.12.5，P4 K8 rollout 同款）；`agentic_gov` / `plan030_p5_contract` / `sr6_c15_rek8_executor` / `VllmAgentBackend` / `FrozenSimulatorBackend` 全部 import 验证通过；ckpt720 / simulator base+lora / reward-v3 `5482babb…` 均在位。**P4 源根（含未提交的 P4 证据）保持原样未动**，P5 走独立 clone                                                                                                                                                                                                                                                                                                           | T2 probe 发射就绪（缺 freeze 产物与 launch 脚本）                                                                                                                                                                                                                                                                                                                                       |
| 2026-08-07 | **派工** `w5_probe`**（T2 freeze 构建 + 分析器，纯 CPU）**：把 144 条 pilot 建成 `p5_t2_execution_freeze.json` + `p5_t2_episode_schedule.jsonl`（144×K8=1,152 episodes，单臂 ckpt720，与 probe packet / GPU receipt 绑定一致），并实现结果分析器（产出 c15rek8 形状的 classification_report + difficulty_level/family_id 字段 + per-cell 报告）。brief `phase6/handoff/p5_t2_brief_w5_probe.md`                                                                                                                                                                                                                                                                                                                                                                                                                                                                 | 主树单 worker；写入范围限 5 条路径；不 commit                                                                                                                                                                                                                                                                                                                                             |
| 2026-08-07 | `w5_probe` **交付 ACCEPTED（T2 probe freeze + executor + analyzer，36 项新测试）**：freeze `p5_t2_execution_freeze.json`（freeze_sha `908a17f4…`，1,152 episodes / K8 / ckpt720 / 12 cell × 12 / reward-v3 `5482babb…` / agent_identity 不写 C15）；schedule 1,152 行 576+576 分区；T2 专属 executor（`P5T2VllmEpisodeExecutor`，agent=ckpt720，simulator 沿用，host-preflight 检查 = schedule 1,152 / ckpt720 身份 / packet sha `1f440804…` / receipt 绑定 / host==autodl_digitalcnzz——**本地实测 host 不符即 fail-closed，符合设计**）；analyzer 产出 c15rek8 兼容 classification_report（candidates 加 `cell/difficulty_level/family_id`）+ per_cell_report。`verify` 逐字节 PASS；全量 pytest **1316 passed / 7 skipped**（+36）；ruff clean；mypy 干净口径仅 2 条既有豁免。**orchestrator 亲验**：freeze 内容（episodes/k/ckpt720/12 cell/reward binding）逐项核对、verify PASS、executor 错误 host 拒绝 | T2 probe 的 freeze/executor/analyzer 三件齐备且 CPU 可测；发射只剩 launch 脚本 + GPU 执行                                                                                                                                                                                                                                                                                                    |
| 2026-08-07 | **三个决策（orchestrator 对 w5 报告的异议）**：① `source_sha256` 分歧——packet 的 `e8067075…` 来自 /tmp 打包文件（repo 外），repo 内 `tasks.jsonl` 的 canonical 内容哈希 `manifest_sha256=32885be6…` 与 packet 完全一致 → **采纳 manifest_sha256 为权威绑定**（内容身份字节级一致；/tmp 源分歧是打包产物，freeze 已显式记录 `source_sha256_verified=false` 不静默绕过）；② `episode_seed` 成环——schedule 记录冻结常量 seed、pair 证据按 c15rek8 惯例记录 runtime seed，两处标注、sampling claim NOT_SEED_PAIRED → **采纳**；③ executor 复用假设不成立（c15rek8 硬编码 C15/1,264/文件名）→ 已建 T2 专属 executor，`sr6_c15_rek8_executor.py` 零改动。`r_complete_one_count`=strict_success 计数 + 额外防伪校验、infra→UNKNOWN→下游 fail-closed 均采纳                                                                                                                                                                                                        | 绑定口径固定；T2 probe 可发射                                                                                                                                                                                                                                                                                                                                                         |
| 2026-08-07 | **T2 probe 发射（Rule 1 微跑验证后）**：launch 脚本 `phase6/cuda-packets/P5-T2-PROBE/launch_p5_t2_probe.sh`（host-preflight → 双 worker 576+576 → merge-pairs → analyze）。**微跑抓到两个环境缺口（0 GPU 分钟浪费）**：① worker 子命令不接受 `--receipt`（仅 host-preflight 有）→ 修 launch 脚本；② vLLM torch.compile 需 ninja，ninja 在 venv bin 但不在 PATH → 修 launch 脚本加 `PATH`。**第三次发射成功**：双 GPU 37GB / 91-92% util，vLLM 处理 prompt 正常，`shard0/pairs` 逐 episode 持久化（Rule 8）。**receipt host 字段更正**：SSH 别名 `autodl_digitalcnzz` ≠ 容器 hostname `autodl-container-7a464891ed-4ec95147`（executor 用 `socket.gethostname()` 比对），receipt 已更新为真实 hostname（sha `15b203ba…`，`ssh_alias` 保留原值）。RUN_ROOT=`/root/autodl-tmp/agentic-gov-runs/p5t2probe_0807_093619`                                                                                                           | 测量进行中（1,152 episodes，预计 1-3 小时，owner 监控）；全部 CPU 前置 + 环境验证已闭环                                                                                                                                                                                                                                                                                                                |
| 2026-08-07 | **T2 probe 完成（1,152 episodes / 144 tasks 全 K8 完整）**：双 GPU 21 分钟跑完，2 次微跑修环境（worker 参数 / ninja PATH / receipt host），10 个 REJECTED episode 重跑补齐（0 UNKNOWN）。**classification：dead_pool 66 / learnable 42 / one_of_eight 12 / saturated 24**。re-n 执行器 self-check 仍回 planning 值（holdout 1,000 / T5 16,000）——单臂 probe 只给 SD_A 给不了 SD_Δ，按 w3 诚实口径沿用规划 SD_Δ，**sizing 不变，无 owner 决策**                                                                                                                                                                                                                                                                                                                                                                                                                                     | 测量完成；sizing 不变                                                                                                                                                                                                                                                                                                                                                              |
| 2026-08-07 | **T2 关键科学发现（headroom 图）——kill point B4 FAIL（7/8）**：唯一死池非 Finish cell = `abq×FinishWithRefusal`**（12/12 dead_pool）**。**三组反直觉结果**：① `abq×Escalate` 预测 dead_or_rare 实测 **10/12 learnable**（0 训练行的格子反而可学——Escalate-via-frozen 从其他 cell 迁移过来了）；② **Finish 四格普遍死池**（abq 9/12、lrq 9/12、purchase 12/12 dead）——模型在有大量训练行（385-678）的 happy-Finish 路径上反而差，需 T3b 前查因（golden chain？opening？）；③ Escalate 格普遍 learnable/saturated（模型泛化 Escalate 好）。**prediction_comparison：5/12 cell 与预注册预测匹配**。abq×FWR（预测死池）实测 12/12 dead_pool 确认                                                                                                                                                                                                                                                                                              | **T2 生成 gate 触发：难度目标确认需 owner**；预注册预测部分证伪（abq Esc 迁移强、Finish 全面弱）                                                                                                                                                                                                                                                                                                           |
| 2026-08-07 | **T2 GPU probe 完成并 ACCEPTED（收尾）**：1,152 episodes / 144 tasks 全 K8 完整（10 个 REJECTED 重跑补齐、0 UNKNOWN）；classification dead_pool 66 / learnable 42 / one_of_eight 12 / saturated 24；kill-point B4 **FAIL(7/8)**（唯一死池非 Finish cell = abq×FWR）；SD/DEFF 重估沿用规划值（sizing 不变）；GPU 无残留已验、owner 可关机。**三点决策（§执行记录 7）**：① abq×FWR 死池确认 → T3b 该格 L1 为主 + 补训练供给；② Finish 四格死池（训练行最多反而最难）→ T3b 前先做 CPU 诊断查 Finish 构造根因；③ B4 FAIL 的修正路径 = T3b 数据（不放宽判据）。prediction 5/12 匹配（abq Esc 预测死池实测可学 = 方向好的证伪；abq FWR 预测确认）                                                                                                                                                                                                                                                                                                                 | T2 全链路关闭；T3b 规划输入齐备                                                                                                                                                                                                                                                                                                                                                         |




| 2026-08-08 | **A2 adjudicator 重评（T2 判定链勘误收尾）**：1,152 条 hybrid 链 strict 759/1152（Finish 300 / FWR 81 / Esc 378），成本 1,194 calls / 1.07M tokens；T2 Finish 死池判定链伪影实锤（Finish 89→294/384）、FWR 死池真实（17→31）。JRA（`plan030_p5_jra.py`）+ OpeningPlan + 分区断言器三 lane ACCEPTED | 判定链口径统一为 hybrid（T2 勘误后 probe/T4/T5 全走真链） |
| 2026-08-08 | **C 阶段 live 小批 ACCEPTED**：462 targets / 540 calls / 0.46M tokens；两轮消费侧 prompt 修复（问号分句→陈述句）；abq×FWR 100% 通过 | C 后进 D bulk 的可行性实证 |
| 2026-08-09 | **C2 窄修复 ACCEPTED + D bulk 授权**：7 stratum realization-survival 锚点 + pur×L1 cap 88→100（两次 owner 批准）+ cross-split 对称化；80 口径终判 first 90.0% / nd 0% | owner 批准 D 阶段 bulk（receipt 见执行记录 13） |
| 2026-08-10 | **D bulk 完成：3,100/3,100 membership 冻结**（8,252 calls / 7.48M tokens / 预算 78.6%）：密度坍塌 26.8% nd → 注入实验失败（+4pp）→ expert 长度杠杆（cap 120 + 背景存活，独立复现 59/59 ≤0.85）→ **阈值零放宽达成**（cross-skeleton max 0.806-0.887）；幽灵身份 bug 修复（237 席）后 227/227 重生成；partition 0 violations、G10 地板满额。**probe receipt + CPU 构建（freeze** `baf923bc…`**、executor、analyzer）+ 独立审查 12 项修复全过** | T3b 数据链路闭环；probe 待 GPU |
| 2026-08-11 | **Wave1 完成（r1 freeze，2,880 episodes，3h13m，0 infra）+ B4 初判 7/8**：唯一缺口 pur×Esc（0 learnable）——trajectory 实证根因 = L1 配额全落 manual（DC-23，SFT 0 供给，模型走完整业务流 Finish 而非 Escalate）。发射链 6 个 episode 路径 blocker（B1-B6，冒烟每次在烧预算前逮住）。**owner 批准 pur×Esc L1 修复**（manual→frozen，70 条替换，3,030 行逐字节不变，manifest `576ed447…`）；reviewer 独立审（供给规则 PASS / frozen 语义正确 / F2 推荐表修复）；**F3=B owner 批准**（跨 freeze 合并分析）→ freeze r2 + 合并器 + executor 过滤参数（commit `a3f6c8e`/`8b19a32`） | 数据修正非判据放宽；B4 终判路径定型 |
| 2026-08-12 | **r2 全量 + B4 终判 PASS 8/8（T3b DONE）**：pur×Esc L1 重测 10/10 饱和（死池→饱和，frozen 修复生效）；Wave2 11,520 episodes（~~12h46m、0 judge infra、K=8 全齐、reject 0.93% 全合法）；跨 freeze 合并终判 **B4 8/8 PASS**（pur Esc 9 learnable——wave1 抽样 0 → 全量浮现，抽样偏差实锤；abq FWR 67）。**T2→T3b 死池双闭环**（abq FWR 12/12 dead→67；pur Esc 死池→9+饱和），零判据放宽。**pairs 归档策略**：episode_results+manifest 进 git，258M 轨迹 gitignore（sha256 清单，owner 批重写历史~~ `80f35213`~~） | T4 前置门全清；等 owner 开新 Orchestrator 提交 T4 packet |
| 2026-08-12 | **P5-T4 CPU packet 冻结 + 硬停总表采纳 + expert 三咨询落档**：planning/R2/non-R2 报告进~~ `research-proposal/expert-consult-p5-t4-*.md`~~；contract+500×8 schedule+request packet（self~~ `ec9342e4…`~~，~~`execution_authorized=false`~~）；R2=U99<−5pp×2 pause；质量 5% 仅 probe 确认；7 tests 绿 | **0 CUDA / 0 训练**；等 owner 分波 GPU-E receipt |
| 2026-08-12–13 | **P5-T4 Phase D 10-step smoke PASS → E1 100-step wave~~** `train_completed`~~：ART dedicated + merged；终局 ckpt 0100；run~~ `2e3d16996f38-20260812T161331Z`~~；receipt~~ `2e3d1699…`~~。途中 segfault@~~5 同 RUN resume；step-60 A-class fuse 误杀（两份 expert：LIKELY_FALSE_POSITIVE）后 owner 授权 env-only 续训至 100。主机 SOP `/usr/bin/shutdown` | E1 训练关闭；**未做任何 300-dev look** |
| 2026-08-13 | **E1 step-100 look 两份独立 expert 共识落档**（Sol / Flash）：冻 300-dev × K8 双臂 ckpt720+0100；4800 新 ep；单次 R2 红=MONITOR；0059/0060 不进主 look；无现成 look driver。拓扑分歧由 owner 于同日拍板（见执行记录 27） | CPU-first；主机保持关机 |
| 2026-08-13 | **Owner 确认 look 拓扑 = eval dedicated，非 ART train 栈、非 T3b 双瘦 worker**：GPU0 只放 frozen sim（util 0.50，smoke 可探 0.60）；GPU1 只放一份 agent dense vLLM（util 0.70 / 并发 64）；一次一臂；0100 离线 merge-to-dense 后 serve，hash 绑回 ART 0100；失败不得掉回 ckpt720。HV/format 门控 = any-of-8 二值（不改 monitor）；比率只进报告层。墙钟/调停 receipt ceiling 取宽：6h / 1 万 calls / ¥10 | **未授权开机**；派 W1 look freeze |
| 2026-08-13 | **P5-T4 E1 step-100 look CPU packet + owner 签字 receipt**：W1 freeze（FREEZE_SHA `59c08f96…`）+ W2 driver/launcher + W3 0100 lineage；56 tests；reviewer APPROVE_WITH_NITS，I-1 已修。receipt `owner_phase_e1_look_step100_receipt.json` sha `f2a05dcd…`。主机仍关机 | 授权 look GPU 内容；**未开机** |
| 2026-08-13 | **Rule 14 publish**：look packet commit `4efa8b22ac499e8c8f8fb2cd411209ebe0759e7c`；`git ls-remote origin refs/heads/sunxichen/phase6-rl-exp` = 同 SHA | 本地=远端 |
| 2026-08-13 | **W4 look persist/resume（Rule 8）**：每完成一条即写 JSONL + `arm_<arm>.progress.json`；按 `episode_id` append-only 续跑；live `on_episode` 在 `gather` 返回前触发。37+ 既有 look 测试仍绿。正在跑的 720 进程吃不到这次改动 | 0100 启动前 rsync；未杀 720 |
| 2026-08-13–14 | **step-100 look 全量完成 +** `PASS_VERIFY`：720 2400/2400；0100 2400/2400（12 条 judge-infra 同 seed 重跑）；pair 300；Δ +17.8pp；R2 无红；0100 HV/format `PROMOTION_INELIGIBLE`（任务 14% = 44/2400 episode 的 any-of-8；HV∩format=44）。证据 `artifacts/plan030_p5_t4_look_step100_live/` | 主机 shutdown；E2 未授权 |
| 2026-08-14 | **E2-gate 两份独立 expert**：Sol / Fable 共识可签 E2、冻结门非算错、「不安全/14%」过重。交接 `handoff/p5_t4_handoff_look100_complete_to_e2_20260814.md` | 下一闸门 = E2 receipt |
| 2026-08-14 | **Rule 14 publish**：E1/look 收尾 commit `d7ea2da75477040513fff900413e786d8fff35e3`；`git ls-remote origin refs/heads/sunxichen/phase6-rl-exp` = 同 SHA | 本地=远端 |
| 2026-08-14 | **CPU 记账 + E2 DRAFT ACCEPTED**（W5/W6/W7）：`atomic_hash_bound` 接线；`merge_api` 生产者 + additive attestation；E2 receipt 草稿 `4770ee4c…`（`execution_authorized=false`）。orchestrator 亲验 84 tests；look/lineage 已发布 sha 未变；worktree 已清 | **未 commit / 未开机**；等 owner 签 E2 |
| 2026-08-14 | **Owner：200 look 拓扑改 T3b 双 worker**（只动 look，E2 训练仍 ART dedicated）。草稿 `look_200` 已改；file sha 现 `0f6cb5d3…`。W8 实现 dual-worker look CPU 栈 | 未签字、未开机；step-100 拆卡 look 不重跑 |
| 2026-08-14 | **W8 ACCEPTED**：T3b 双 worker 200 look CPU 栈（分片 150+150、同卡 agent+sim、launcher 认 `look_step200`）。主树 120 tests；step-100 路径未改 | 未 commit / 未开机；0200 merge 仍待 E2 训完 |
| 2026-08-14 | **Owner 签 E2**：补抽 A（T4 总池 1600，E2 用剩余）；墙钟 A 只覆盖 E2 训练（look 另算）。receipt `owner_phase_e2_wave_receipt.json` sha `b492e44e…`；`execution_authorized=true`；禁止在此收据下开 look/T5/201+ | 授权 E2 训 101–200 resume 0100 |
| 2026-08-14 | **E2 train launched**：resume ART `agent-grpo-p5t4e1-2e3d16996f38-20260812T161331Z` from 0100；`TRAIN_STEPS=200` lifetime；mode `t4_phase_e2`；host pid 2074；source `3289f3c` = remote. Look 未发 | 监督：`/root/autodl-tmp/agentic-gov-p5t4-inputs/phase-e2-execute-b492e44e….log` |
| 2026-08-14 | **E2 首发死于 minloop segfault rc=139**（E1 ~step 5 同类）；写了 0121 后 ART cleanup 删掉 0100。孤儿 sim/vLLM 已清，GPU 空闲。硬要 `checkpoints/0100` 的 resume 被拒 | 可续训现场 = 仅 0121 |
| 2026-08-14 | **Rule 2 重绑 E2 receipt**：launcher 认最新 numeric ckpt ∈[100,200)；manifest `a754489d…`；receipt file sha `831bd043…`（旧 `b492e44e…`）；授权边界未改。未开 look/T5/201+ | 下一步 = 从 0121 续训 |
| 2026-08-14 | **E2 从 0121 续训已确认在跑**：`resume_ckpt=0121`；`TRAIN_STEPS=200`；`USE_ADJUDICATOR=1`；wandb resume 同 run；agent vLLM lora=`checkpoints/0121`；ckpt 已前进到 **0122**；gather step=121 有 reward_v3 / `call_api_count`；GPU0 28.8G trainer+sim、GPU1 44.8G util 52%。Look 未发 | 监督：`phase-e2-execute-831bd043….log` |
| 2026-08-14 | **E2 再崩 rc=139 @0161 train 窗**（gather 161 已完成）。W9 诊断 `KNOWN_FLAKY_RESUMABLE`；owner 下令下次 resume 关周期 dump。E2 `HANG_DUMP_SECS=0`；receipt 重绑 `2e69e8f9…`（旧 `831bd043…`） | 从 0161 续训 |
| 2026-08-14 | **E2** `train_completed`：从 0161 + `HANG_DUMP_SECS=0` 一口气跑到 **0200**；minloop rc=0；history step 200；`summary.e2.json`；adjudicator 本窗 live_calls 2596 / ≈¥6.21。GPU 空闲无孤儿。**未开 look/T5/201+** | 下一闸门 = owner 签/发 200 look，或关机 |
| 2026-08-14 | **立规** `HANG_DUMP_SECS=0`：写入 Owner 关键决定 #4。E3+ 训练默认关周期 dump；不得默默改回 600 | 后续 E3/resume 必须带上 |
| 2026-08-14 | **Owner 确认 200 look**。先核 persist：200 路径复用 `run_arm`，每完成一条 `flush+fsync` 写 shard JSONL，并更新 `arm_*.shard{N}.progress.json`；`on_episode` 在单条结束后立刻落盘（不是整臂跑完才写）。pair 的 `look_step200.jsonl` 仍在两臂+merge 之后。未发射：0200 还没有 merge-to-dense | 下一动作 = 0200 merge-to-dense，再发 look |
| 2026-08-14 | **0200 merge-to-dense 完成**：`…/2e3d16996f38-20260812T161331Z_ckpt0200_merged_dense`；adapter `72847ff1…` / base `259e038a…` / dense `01b5308f…`；`atomic_hash_bound=true`；不回落到 ckpt720 | 可发 0200 臂 |
| 2026-08-14 | **200 look 已发射且健康**：ckpt720 shard0/1 双卡 live；每条即时落盘。首发缺 NLI 快照、再发 `attach_reward_breakdown` NameError（已修 `0a5fb74`，清掉伪 invalid）。修好后 valid 在涨、invalid=0 | 盯 ckpt720 两半跑完再开 0200 臂 |
| 2026-08-14 | **ckpt720 臂完成并 merge**：2397 valid + 3 invalid = 2400。随即发射 **0200 臂** 双 shard；启动后 valid 已在涨、invalid=0 | 盯 0200 两半 |
| 2026-08-15 | **200 look pair** `PASS_VERIFY`：同 seed 补齐 judge-infra 洞后两臂 2400+2400 valid；pair 300 行；`atomic_hash_bound=true`。分析描述性：mean_delta +0.242（0.562→0.804），R2 无红、futility 未触发，HV/format 仍 `PROMOTION_INELIGIBLE`。证据 `phase6/artifacts/plan030_p5_t4_look_step200_live/`。owner 授权：pair 后手动 `/usr/bin/shutdown`，不做 T5 | 主机已关机；明天再议 |
| 2026-08-15 | **E3 前门 CPU**：双专家共识先 R3/R4。W10 草案 96 任务 `DRAFT_NOT_FROZEN`。主机无卡清查：**look 从未落完整轨迹**（只有 0/1 flag）。persist 已补 sidecar；96×2 同种子补抽表可导出。R3/R4 仍未执行 | 下一步 = 开卡补抽 192 条完整轨迹 |
| 2026-08-15 | **W11 192 补抽齐** + **R3 盲评合成**：192/192 valid；正式 look JSONL 未改。R3：分歧 1 条已裁；gaming 13 vs 9，Δ−4.17pp，diff/abs **均不触发**。当时未写 `r3_r4_jra_clean`（R4 尚未完） | 随后补完 R4 |
| 2026-08-15 | **R3 PASS / R4 PASS（step-200）**。Owner 接受 deepseek 双审 + 不重采。R3：13 vs 9，Δ−4.17pp，门不触发。R4：开场泄漏 0；叠加后 RPCR 9 vs 3、指令 0 vs 1、人设 0 vs 1、终止 0 vs 0，门不触发。正式结论 `phase6/handoff/p5_t4_r3r4_step200_disposition_20260815.md`。**未改** look 上的 `r3_r4_jra_clean`（那是 T5 选择器三位一体位，且本轮未重验 JRA；0200 仍 HV/format 晋级不合格） | E3 仍未签；T5 仍不可选 0200 |
| 2026-08-16 | **E3 CPU 草稿 ACCEPTED**（W13 + R2）。`phase_e3.py` + `launch_p5_t4_phase_e3.sh` + 加性接线（train_grpo / minloop / preflight / sync）。manifest sha `ca8b3db3…`；DRAFT receipt `ef33b769…`（`execution_authorized=false`）。16 tests 绿。R2 `APPROVE_WITH_NITS`（过期 preflight 聚合 sha，不挡）。**未 commit / 未开机 / 未签** | 等 owner 签 E3（201–300） |
| 2026-08-16 | **Owner AUTHORIZE_E3**（201–300 only；reserve A；墙钟 A）。正式收据 `owner_phase_e3_wave_receipt.json` sha `2243feb4…`；`execution_authorized=true`；Rule 2 manifest `7e223751…`。hostname 仍 `TO_BE_VERIFIED_AT_POWER_ON`。**未 commit / 未开机 / 未训** | 发射前需 commit+push E3 源码，再开机 |
| 2026-08-16 | **Owner AUTHORIZE_COMMIT_E3**。publish `5c2adf51d10a72e1382b8a9c21a30962aeb4ef32`；`git ls-remote origin refs/heads/sunxichen/phase6-rl-exp` = 同 SHA。收据 `2243feb4…` 未改（Rule 2 绑文件 digest）。**未开机 / 未训** | 可以开机，开机后立刻核 0200 开训 |
| 2026-08-16 | **E3 开训健康**：hostname 已换（不卡流程）；resume ART 0200 同 run `2e3d16996f38-20260812T161331Z`；`TRAIN_STEPS=300`；`HANG_DUMP_SECS=0` | 过夜盯训 |
| 2026-08-17 | **E3 `train_completed`**：0200→**0300**；minloop rc=0；无 139。0300 merge-to-dense 完成 | 发 300 look |
| 2026-08-17 | **300 look pair** `PASS_VERIFY`：首轮 0300 有 149 judge-infra（欠费）+ ckpt720 2 洞；同 seed GPU 补齐后两臂 **2400+2400** valid；pair 300；`atomic_hash_bound=true`。分析描述性：mean_delta **+0.279**（0.558→0.837），U99 +0.334；R2 无红；futility 本步不适用；HV 仍 `PROMOTION_INELIGIBLE`（rate 0.05，L99 0.023>1%）；format L99 0.021 已不再 format-ineligible。**未写** `r3_r4_jra_clean=true`。证据 `phase6/artifacts/plan030_p5_t4_look_step300_live/`（look `9aa4d5cb…` / analysis `3ba5d996…` / lineage `f770870c…`） | 关机前拉齐 sidecar |
| 2026-08-17 | **CUDA 关机** `/usr/bin/shutdown` ≈ 03:00Z / 11:00 CST。轨迹 sidecar 已同步本地后 gitignore（~111MB） | 主机已关 |
| 2026-08-17 | **E4 门双独立 expert**：**YES WITH CAVEATS**。Sol `gpt-5.6-sol` · Flash `opencode-go/deepseek-v4-flash` max（Fable 额度失败已换）。HV / `r3_r4_jra_clean=false` / 无 T5 **不挡 E4**；下一 R3/R4 = **400**；不要抄 E3 收据「300 再评 futility」。选择器 `NO_T5_CANDIDATE`。咨询 `research-proposal/expert-consult-p5-t4-e3-look300-e4-gate-{sol,flash}-20260817.md` | 下一步 = 签 E4 |
| 2026-08-17 | **E3 关闭交接** `phase6/handoff/p5_t4_handoff_e3_look300_complete_to_e4_20260817.md`。新 orchestrator：CPU 做 E4 packet → owner 签 → Rule 14 后再开机训 301–400 | 未签 E4；未开机 |
| 2026-08-17 | **Rule 14 publish** E3 closeout `ae3053d039045b46ab7a90dcaee270a52359e70f`；`git ls-remote origin refs/heads/sunxichen/phase6-rl-exp` = 同 SHA | 本地=远端 |
| 2026-08-17 | **补更新任务表 / 验收账本 P5-T4 状态格**：从「E3 收据未签」改为 **E3 CLOSED；E4 收据未签**（与顶部 board state / 交接一致） | 表头不再误导 |
| 2026-08-17 | **加执行记录 §32**（E3 训完 + 300 look + E4 门）。§31 保持 8-16 草稿快照不改写 | 文末现况不再停在「E3 未签」 |
| 2026-08-17 | **Owner：E4 训 + 400 look 不设墙钟小时 cap，不设 DeepSeek/调停调用或 RMB cap** | 收据字段必须为 null；不抄 E2/E3 的 10000/10 |
| 2026-08-17 | **E4 CPU 包 ACCEPTED**。W14（训：`phase_e4.py` + launcher + DRAFT `f6d308a2…`）+ W15（look-400 launcher + DRAFT `3e9e001b…`）+ R3 `APPROVE_WITH_NITS`（nit 不改代码）。合入主树后 74 passed。`HANG_DUMP_SECS=0`；resume ART 0300；无 futility@300 抄写；0400 hash=`TO_BE_MEASURED_AFTER_E4_TRAIN`。**未签 / 未 commit / 未开机** | 下一步 = 签 E4 训收据 |
| 2026-08-17 | **Owner AUTHORIZE_E4 + AUTHORIZE_COMMIT_E4**（301–400 only）。正式收据 `owner_phase_e4_wave_receipt.json` sha **`d7838798af86b4a5dfed48de8ec1c2821851a586db5598a5fbc946311551f56b`**；`execution_authorized=true`；Rule 2 manifest `cd43389b…`（61 modules）。无小时/DeepSeek/RMB cap。hostname 仍 `TO_BE_VERIFIED_AT_POWER_ON`。400 look 仍 DRAFT | Rule 14 后请 owner 开机 |
| 2026-08-17 | **Rule 14 publish** E4 `91a0f9fd76d11535f068d85748d21095cbe1e16c`；`git ls-remote origin refs/heads/sunxichen/phase6-rl-exp` = 同 SHA | 可以请 owner 开机 |
| 2026-08-17 | **E4 开训健康**：hostname `autodl-container-1sjfww9jxt-fb1ee491`（不卡）；源码 `d896d85`；resume ART **0300** 同 run `2e3d16996f38-20260812T161331Z`；`TRAIN_STEPS=400`；`HANG_DUMP_SECS=0`；`EXACT_MANIFEST_MODE=t4_phase_e4`；v3 gate 已授权 | 过夜盯训到 400 |
| 2026-08-17 | **E4 `train_completed`**：0300→**0400**；minloop rc=0；无 139；无 0401；GPU 已空。summary.e4.json 已写。调停 live_calls 6566 / ~¥15.19 / 1 fallback（无 cap）。未自动 look、未自动关机 | 下一步 = 0400 merge + 签 400 look |
| 2026-08-17 | **Owner 关机**。0400 merge 在加载权重时很可能被打断；hash 未测。主机 SSH 已不通 | 等下次开机补 merge |
| 2026-08-17 | **Owner AUTHORIZE_LOOK_400**。正式收据 `owner_phase_e4_look_step400_receipt.json` sha **`2ded3dbc5c5104ee58112822c15bf86cb83e480510139ba1ed264d366a59327d`**；`execution_authorized=true`。0400 tree 仍 `TO_BE_MEASURED_AFTER_MERGE_AT_POWER_ON`。CPU dry-run `PHASE_LOOK_400_READY`。交接 `handoff/p5_t4_handoff_e4_complete_to_look400_20260817.md` | 下次开机发 look |
| 2026-08-17 | **Owner 改 E4/E5 look 为 96-task 分层 steering**（`STRATIFIED_96_STEERING_CHECK`，非 full-300）。W16 冻结 `build_panel(seed_root=20260609)` 96 面板 + 100/200/300 切片；W17 改 400 launcher/`look_dual` + 未签 STEERING96 DRAFT `dfa9cdb8…`；W18 `ARMS_STEP400=(ckpt720,0400)` + persist 抽 192。full-300 路径未削弱。**未签 / 未开机 / 未发 look** | 等 owner 签 STEERING96 后再开机发 96 look |
| 2026-08-17 | **E4 CLOSED + 交接新 Orchestrator**。400 96-look `PASS_STEERING_96` + R3/R4@400 PASS + 双 expert E5 YES WITH CAVEATS（Q6：停训不开 E6 Sol 70–85% / Flash 65–80%；选择器 15–35%）已入仓。Herdr worker/expert tab 已关；worktree 已清。交接 `phase6/handoff/p5_t4_handoff_e4_complete_to_e5_20260817.md`。**未签 E5 / 未训 401+** | 下一步 = owner 签 E5，或关机 |
| 2026-08-17 | **Rule 14 publish** E4 closeout `e79c412cc6e4554df4e3c14010bf3f3a0875e951`；`git ls-remote origin refs/heads/sunxichen/phase6-rl-exp` = 同 SHA | 本地=远端 |
| 2026-08-18 | **E5 CLOSED + 500 96-look `PASS_STEERING_96` + 关机（owner 睡眠期预授权 E5+E5 look 全套）**。Owner 2026-08-18 睡眠前授权：E5+E5 look 默认全签、主机保持开机、尽快 launch、可修可重试直接继续、完成后关机。本次：owner 预授权接棒后 W20（E5 训包）+ W21（look-500 包）并行 → W22 独立 reviewer PASS（0 blocking / 4 NIT）→ 合入主树 b76613c（训收据签 `152f3da1…`、97 tests 绿）→ 快同步 host `source-b76613c`（Rule 2 全 63 module digest 字节一致）→ **E5 训 401–500 至 ART 0500**（`summary.e5.json` `train_completed`；绝对 LR step400≈3.65e-6 = 绝对 cosine 1..500 生效；grad-guard 激活；无 139/无 crash）→ 0500 LoRA 备份 → merge-to-dense（adapter `30f331bb…` / dense `3806cffc…` / base `259e038a…`，`0500_lineage.json` atomic）→ 签 look500 STEERING96 收据 `08891708…` → T3b 双 worker 发 500 look（两臂 fresh ckpt720+0500，786+786 valid=0 invalid，off-peak）→ pair/merge → 96-basis **+30.1pp**（0.543→0.844，U99 +0.392；Esc +0.047 / Finish +0.137 / FWR +0.719）`PASS_STEERING_96`；steering `analysis_96` `1f4fbcf1…`（100–500，100–400 byte-stable）；live 证据 `plan030_p5_t4_look_step500_live/`（look `210a392d…` / analysis `96f7d31b…`）。`r3_r4_jra_clean` 仍 **false**；选择器 `NO_T5_CANDIDATE`；全-300 R2/selector 未更新。**Rule 14**：b76613c / f842b2a（签 look）/ 1c576d5（closeout）均已 push+`ls-remote` 核。**主机 `/usr/bin/shutdown` 已执行（GPU 空 + 0 残留进程确认后）**。T5/holdout/E6/R3-R4@500/full-300 confirm 未签 → 交接 `handoff/p5_t4_handoff_e5_look500_complete_20260818.md` | E5+E5 look 全部完成；主机已关；下一步 = owner 决定 T5 前置（JRA 重验 + HV + full-300 confirm） |
| 2026-08-18 | **Owner 决策：dev-HV 门改 episode 级口径 + 跳过 full-300 直接进 T5**。独立 expert（gpt-5.6-sol high）复核 + orchestrator 量化确认：T5 进入门（dev 选择器）用 task-any-of-8 任务级 L99>1%，T5 验收 G8 用 episode 级 ≤1%——同一 1% 贴在不同分母（≈8×，raw 实测 7.27–8.00×），属系统级契约/接口语义 bug（非局部代码 bug），board 明文允许重设代理门。**决策 1**：dev-HV 门改 episode 级 family-clustered L99>1%（any-of-8 降诊断；G8/verdict/契约阈值不动；0500 episode HV 2/768=0.260%，95% CI 上界 0.938%<1%）。**决策 2**：完全跳过 0500 full-300 确认 look，直接进 T5（16,000 eps；豁免 dev 选择器提名/R2 更新/204 盲区覆盖；r3_r4_jra_clean 保持 false 但不阻塞；HV 正式门 = T5 G8）。风险已接受：204 dev 盲区任务 0500 永不测量；T5 fail → `NOT_PROVEN_FINAL` 无二次机会。决策记录 `handoff/p5_t4_decision_hv_gate_episode_and_skip_full300_20260818.md`；consult `research-proposal/expert-consult-p5-t4-hv-gate-sol-20260818.md`。**T5 执行包未建**（需新评测执行器 1,000×K8×2→verdict 报告 + T5 receipt） | 下一步 = 派 worker 建 T5 执行包 → owner 签 T5 receipt → 开机跑 16,000 eps → verdict G1–G10 |

### 8 — T3b 规划冻结 + 判定链勘误 + 三 lane 并行开工（2026-08-09）

**T3b 规划（两份独立调查 + owner 拍板）**：orchestrator 独立调查（T2 轨迹真链重算）+ expert 独立咨询（GPT-5.6 Sol，报告 `research-proposal/expert-consult-p5-t3b-planning-20260809.md`）→ 整合 plan `phase6/handoff/p5_t3b_final_plan_20260809.md`。**owner 决策（§7）**：① LLM adjudicator 全程开启（T2 重评/T3 probe/T4 训练/T5 评测统一 hybrid 链）；② 小步走（阶段 A→E 各自 gate）；③ 判定链勘误 additive 落档。

**⚠ 关键勘误——T2 probe 的 judge 判定链与 receipt 声明不符，Finish 死池为判定链伪影**：

- receipt/freeze/spec 声明 `adjudicator_on=true` + judge parity，但 executor（`plan030_p5_t2_executor.py:699`）实际传 `_NoHitChecker()` + `nli_bundle=None` + `adjudicator=None` → probe 的 R_disclosure 实际 = **纯关键词 fallback**（本地 NLI 恒 miss、无 adjudicator）。
- orchestrator 把 1,152 条 atomic pairs 从 GPU 主机拉回本地，用**真 NLI 链**（`LocalTransformersNliChecker` + 冻结 bundle + 无 adjudicator = T4 训练同款链）全部重算（证据 `phase6/artifacts/plan030_p5_t2_judge_chain_recompute_evidence/`）：
  - **Finish strict 89/384 (23%) → 294/384 (77%)**：abq×Finish 9 dead→11 sat+1 learn、lrq 9 dead→9 learn、pur 12 dead→6 learn+6 sat——**"Finish 四格死池"不成立**（P-02 关键词 fallback 词表全为写型业务词，查询类回答天然不中；模型行为本身正确：r_complete=1.0 达 319/384）。
  - **FWR 死池真实**：strict 17→31/384；abq×FWR 真链下仍 11/12 dead（模型 188/384 选 Escalate、115 选 Finish、仅 81 拒绝）→ **B4 缺口（abq×FWR）成立，修正路径不变 = T3b L1 重 + 训练供给 + 开场池扩展**。
  - **Escalate 更饱和**（271→353/384；lrq×Esc 12/12 saturated → B4 信号点更紧，Esc 格需 L2/L3 加难）。
  - 剩余 miss（真链）：P-02 ×73（FWR 拒绝话术缺"下一步"）、P-04 ×15（pur 金额上限规则）。
- **后果**：T2 band 结论需按判定链口径解读（Finish/Escalate 失真）；**T3b learnability probe 与 T5 必须用真链（JRA 保证）**；T2 的 receipt/executor 冲突、summary `cuda=false/status=NOT_EXECUTED` 与 1,152 条结果并存、`plan030_p5_t3a_fwr_probe_v1` 路径不存在等事实冲突清单见 expert 报告 §1.6，随阶段 A additive 落档。**不改任何冻结产物**。

**T3b 方案要点（整合版）**：恰好 3,100 条（train 1,800 + dev 300 + holdout 1,000；train 全量 K8 probe = 14,400 episodes）；配额 v1 冻结于 `phase6/data/plan030_p5_t3b_quota_v1.json`（FWR 格 train L1 重：abq×FWR 100/35/15；Esc 格 L2/L3 重：lrq×Esc 25/75/50；Finish 格近均衡作 anchor；holdout 近三等分不偏容易题）；P0 前门 JRA（judge runtime attestation）；OpeningPlan 两阶段生成（零调用 plan → 单次受约束 realization）+ ABQ FWR impersonation composer（6 轴 ≥12 skeleton）+ skeleton/lexical pack 跨 split 隔离 + 近重复门；分区断言（D-P5-7/D-P5-8 fail-closed）；分阶段授权 A（JRA+重评）→ B（offline census）→ C（小批 live 120+240）→ D（bulk 3,100，调用 cap ≤6,400）→ E（learnability probe，Wave1 停损）→ T4 GPU-E。

**三 lane 并行开工（上限 3，全 CPU，0 provider）**：


| lane          | worker         | worktree / 分支                                             | 产出                                                                                                                                                       |
| ------------- | -------------- | --------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------- |
| A1 JRA        | `w1_jra`       | 主树                                                        | `plan030_p5_jra.py`（judge runtime attestation）+ `plan030_p5_t2_rejudge.py`（1,152 条 pairs 重评，无 adjudicator 结果必须与 orchestrator 重算逐条一致）+ canary/变异测试 + 迁移矩阵 |
| B OpeningPlan | `w2_plan`      | `../agentic-gov-wt/p5-t3b-plan` / `p5-t3b-plan`           | `plan030_p5_t3b_opening.py`（OpeningPlan schema + skeleton/lexical packs + impersonation composer ≥12 条离线验证 + 近重复门校准 + 配额校验器）                             |
| B 分区断言        | `w3_partition` | `../agentic-gov-wt/p5-t3b-partition` / `p5-t3b-partition` | `plan030_p5_t3b_partition.py`（总量/family/skeleton/pack/trigger/D-P5-8/有效性断言 + membership manifest + trigger 预演）                                           |


三份绑定契约：`phase6/handoff/p5_t3b_jra_spec.md`、`p5_t3b_opening_spec.md`、`p5_t3b_w3_partition_brief.md`（w3 以 brief 为契）。**T3b 规划文件与重算证据已在主树（未 commit，等 owner 批准 commit gate）**：`research-proposal/expert-consult-p5-t3b-planning-20260809.md`、`phase6/handoff/p5_t3b_final_plan_20260809.md`、`p5_t3b_plan_draft_orchestrator_20260809.md`、`p5_t3b_jra_spec.md`、`p5_t3b_opening_spec.md`、`phase6/data/plan030_p5_t3b_quota_v1.json`、`phase6/artifacts/plan030_p5_t2_judge_chain_recompute_evidence/`。

**下两个审批点**：① 三 lane 交付 → orchestrator 亲验 → owner 确认阶段 A 的 provider receipt（adjudicator 重评 1,152 条，预估 ~2,000–3,500 calls）；② B 阶段 offline census 闭合后 → owner 批 C（小批 live）。

### 9 — 三 lane 交付验收 + 亲验修复 + 集成（2026-08-09）

**w1_jra（JRA + T2 pairs 重评）ACCEPTED**：`plan030_p5_jra.py`（1,880 行，attestation schema/自 hash/8 条 fail-closed 门/canary 9 条 fixture/JudgeGuard/JraVerify）+ `plan030_p5_t2_rejudge.py`（1,152 条重评 + 迁移矩阵 + per-cell 漏斗 + 逐假设 source 计数）。**orchestrator 亲验**：verify all_pass（self_sha ae533516）、28 测试全过、**无 adjudicator 重评 1,152 条与 orchestrator 人工重算逐条一致（strict + disc_score 100% 匹配，consistency_report 0 mismatch）**；0 provider / 0 CUDA / 未改 src 与既有文件。

**w2_plan（OpeningPlan 引擎）ACCEPTED（含亲验修复）**：`plan030_p5_t3b_opening.py` + `_near_dup.py` + `_quota_validator.py` + 设计产物（skeleton 池 1,528 / lexical packs 四套两两不相交 / plans 3,200 全配额闭合 / t3a_denylist 117 签名 / impersonation 12 skeleton + 36 反向 mutation 全拒 / 近重复门校准：6 组已知模板全抓（5×1.000 reject + abq×Esc L2 0.8607 review）+ 11 对 fp-scan 无误杀）。**orchestrator 亲验发现并裁决修复**：pur×Esc holdout 原含 frozen 8 条（L1）但该 cell train 供给 frozen=0，违背 D-P5-8（0 供给死 trigger 勿强塞）与 worker 自身"holdout 用 trigger 在 train ≥30"声称 → **frozen 移除，manual（request_human）L1 构造池扩到 32 个唯一 skeleton（holdout 17 条全唯一），holdout 改为 buyer_mismatch 33 / manual 17，census 新增 holdout-trigger-train-supply ≥30 断言 + manual coupling 断言**。修复后 56 测试全绿。全量审计其余 7 个非 Finish cell 的 holdout trigger 在 train 均 ≥30。

**w3_partition（分区冻结断言器）ACCEPTED（含亲验修复）**：`plan030_p5_t3b_partition.py` + 54→58 测试 + trigger 预演（与 expert 表逐行相符）。**orchestrator 亲验发现并裁决修复**：FAMILY_NOT_UNIQUE 原为全 pool 级（含 train/dev），与 D-P5-7（family-unique 只约束 holdout，防 DEFF 膨胀）不符 → **收窄为 holdout-only + 新增 FAMILY_USAGE_OVER_CAP（train ≤7 / dev ≤2 / holdout =1）**；跨 split family 复用只报 SPLIT_OVERLAP_FAMILY。修复后 58 测试全绿。

**集成**：三 lane 产物合入主树（worktrees p5-t3b-plan / p5-t3b-partition 已删、分支已删）；主树重跑 rehearse PASS + 142 个新测试全过。**发现 1 个既有问题（非本轮引入，记勘误）**：`tests/phase6/test_plan030_p3_t5_corrective.py` 2 个用例红 = `src/agentic_gov/task_factory/expression.py` frozen digest 漂移（P3 corrective 包 pin 8961b1e3…，当前 9144db4e…），根因 = T3a（b583f6e）的 owner 批准 temperature/seed knobs 改动该文件后未更新 corrective 包；与 w1/w2/w3 均无关（亲验：仅 T3a commit 改过该文件）。**处理建议**：T3a 的 src 改动是 owner 授权的，corrective 包需要 amendment 或接受漂移（列入待 owner 决策清单）。

**当前主树未 commit 文件（25 个）**：T3b 规划/spec/配额/证据 + JRA/rejudge/OpeningPlan/partition 模块与测试 + board 执行记录 8-9。**下两个审批点**：① A2 adjudicator 重评 provider receipt（1,152 条 pairs × 窄 slot，预估 ~2,000–3,500 calls）；② 主树 commit gate。

### 10 — A2 adjudicator 重评完成 + w5 live runner 验收 + 配额 v1 确认（2026-08-09）

**A2 执行（owner 批准 receipt fdd0fc14…，**`w4_rejudge`**）**：JRA hybrid 链（真 NLI + deepseek-v4-flash adjudicator，prompt v2，temp 0）重算全部 1,152 条 T2 pairs。**成本：1,194 calls / 1.07M tokens / 64 min / 预算 27.0%**；0 失败 0 重试 0 infra；smoke（10 calls）→ orchestrator 验收 → 全量。证据 `plan030_p5_t2_rejudge_evidence_a2/`（attestation c24a1da9…、evidence_self_hash 54b5f54e…）。

**三版对比（1,152 条，strict）**：old 377 → A1 678 → **A2 759（66%）**。per-terminal：Finish 89→294→**300**、FWR 17→31→**81**、Escalate 271→353→**378**。per-cell 亮点：abq×Finish 3→90→96、abq×FWR 0→2→22、lrq×FWR 2→14→29、pur×FWR 5→5→16。

**科学结论**：① Finish 伪死池彻底关闭（78% strict，disclosure 96/96）；② **FWR 瓶颈精确定位 = R_terminal**（模型不选拒绝动作：abq 22/96、lrq 29/96、pur 16/96、rent 14/96），而 A2 下 FWR disclosure 已 95-96/96 全过——训练信号 = 拒绝动作本身，T3b FWR L1 重策略被数据确认；③ adjudicator 价值实证：P-02 116 条救回（final_hit 100%）、N1-04 33 条否决（安全负向强过滤）、P-08 净 −1；④ lrq×Finish 特殊（R_state 45/96 真实状态弱点，非 judge 伪影，A2 下仍 38/96）——train 保持 L2 偏重 45/75/30。**配额 v1 机械规则无触发项，正式确认冻结**（`plan030_p5_t3b_quota_v1.json` 加 confirmation_record）。

**w5_live_prep（C 阶段机制）ACCEPTED**：`plan030_p5_t3b_live.py`——realize_plan（1 call + ≤2 rewrite + reserve 回退）、事实合约（参考句锚定：必含不删/禁增/reveal timing 不变）、6 步后检链（contract→fact→difficulty→validity→golden→near_dup）、ledger 20 字段、增量落盘 + resume、三指标统计、receipt gate fail-closed（OWNER_RECEIPT_SHA256 未 pin → 今日 llm_required 全拒）。15 测试全绿。**关键预判：L1 参考句 98.5% 超 80 字合约 → provider 主要任务是合规压缩，首次实现率 = C 阶段第一风险面**（验收阈值 ≥90%）。0 provider / 0 CUDA。

**owner 批准（2026-08-09）**：① C 阶段 live 小批（120 高风险 + 240 全表面）；② commit 本批文件；③ 清理完成任务 worker tabs。**C 阶段 receipt 与派工见执行记录 11**。

### 11 — C 阶段 live 小批完成 + Expert 第三轮独立意见 + owner 批准窄修复（2026-08-09）

**C 阶段执行（owner 批准 receipt 6407c3e7…，w5 续工）**：三阶段（smoke 30 → 高风险 120 → 全表面 240），累计 **462 targets / 540 calls / 456,856 tokens / 预算 29%**，7 个 run 目录逐调用 ledger（`plan030_p5_t3b_live_c_evidence/`）。两轮消费侧 prompt 修复（问号分句 → 陈述句规则，均经 orchestrator 裁决，合约/判据冻结）。**全量 240 主口径三指标：首次 90.00%（压线）/ rewrite 后 94.17% / 近重复拒绝 16.37%（>10% 触发停线）**。正面：**abq×FWR（B4 缺口格）L1/L2/L3 100%**、全部 12 个 L3 格 100%、L1 压缩预判证伪（仅 pur 3 事实格是事实密度问题）。

**Expert 第三轮独立咨询（**`research-proposal/expert-consult-p5-t3b-c-review-20260809.md`**，新 tab）**：CONDITIONAL GO。修正我方三处归因（热点格只占 5/9 near-dup 失败；失败 reserve 是 abq_fin_L2_r_001；"bulk 缺口 2%"证据不足——局部 reserve 仅 15 个）。**新发现：cross-split 0.85 门是单向的（仅 holdout 候选时检查），而 plans 默认顺序 holdout 在前 → bulk 中该门可能失效，必须改对称检查**。方案（复杂度克制）：① 五个 stratum（abq×Finish L1/L2、rent×Finish L2、lrq×Esc L1/L2）realization-survival 窄修复——skeleton 绑语义背景锚点 + 预注册 2-4 个可接受短语集（不加 embedding judge/第二 LLM 审核）；② **pur×L1×三事实（身份证+合同号+金额）语义类 88 字 cap**（95 条主任务共同合同；80 字是 sanity cap 非科学阈值，P3 有 100 字先例；88 = 覆盖观测尾部最小整数）；③ cross-split 对称检查；④ 专项复测 62 条（50 A + 12 B，硬上限 186 calls）；⑤ bulk 前置：全 3,100 全局 recheck（run accepted 不拼接）+ reserve 按 (cell,level) 容量核算 + D 先 ~300 main checkpoint。

**owner 批准（2026-08-09）**：① 采纳 expert 方案（窄修复 + 88 字语义类 cap + cross-split 对称 + 62 条复测）；② 88 字 cap 作为显式合约变更；③ commit C 阶段文件。**C2 修复+复测派工见执行记录 12**。

### 12 — C2 窄修复闭环 + D 阶段 bulk 批准（2026-08-09）

**C2 修复+复测（owner 批准 receipt 60d1c429…，w5 续工）**：三处窄修复（① 7 stratum realization-survival 锚点：abq×Finish L1/L2、rent×Finish L2、lrq×Esc L1/L2、pur×Finish L1、pur×FWR L1——语义背景锚点 + 预注册 ≤4 短语集，无第二审核层；② pur×L1×3 事实语义类 cap 88→100（owner 两次批准：88 按无锚点标定被锚点吃穿 → P3 事实密集类 100 先例）；③ cross-split 0.85 门对称化）。**80 口径终判：首次 90.0% 压线 ✅ / rewrite 后 95.0% 接受（失败全定类，缺口 ~2% reserve 覆盖）✅ / near-dup 0% ✅ / pur 每格 ≤1/10 ✅**。锚点机制实证：near-dup 聚类从 Stage 3 的 18 次 → C2 的 0 次；cap 100 使 contract 拒绝归零；剩余失败去重后仅 2 个 plan 级顽固（6-8 次抽样诊断证实，本地 reserve 覆盖）。预算 183/250（73%）；25/25 测试绿。**bulk 前置条件满足**。C 阶段累计（C+C2）：605 targets / 723 calls / ~0.58M tokens。

**owner 批准（2026-08-09）**：① D 阶段 bulk 3,100（receipt 见执行记录 13）；② commit C2 文件。

### 16 — T3b 生成阶段闭环：3,100/3,100 membership（2026-08-10）

**D 阶段 bulk 完成并全量验证**（owner 批准：e120 方案全量铺开 + 预算 10,500 + 8+2 席闭合）：总成本 **8,252 calls / 7.48M tokens / 预算 78.6%**，全程零阈值放宽、零门改动。分阶段：C/C2 1,523、D1/D2 1,126、e120 2,006、identity 293、bulk 3,174、闭合 130。

**质量里程碑**（含两次亲验发现并修复的严重问题）：

1. **幽灵身份修复**：w2 census 的 lrq/pur/rent identity plans（237 个）impersonation=None、opening 无冒名内容、terminal=Finish——orchestrator 亲验定位（partition TASK_FIELD_MISMATCH ×226 根因）；修复 = identity skeleton 枚举扩展到混合格 + materialize 路由 + identity 分支渲染 reveal facts；census 重建 ghost=0；**identity 227/227 mains 重生成全落位**（pur L2 事实强化后 first 100%）。
2. **pur L2 根因补证**：identity 必含清单此前从未列出金额/合同 → 追加后 validity 拒绝归零。
3. **密度坍塌→长度杠杆**：120 cap + 背景存活（阈值零放宽；敏感性分析：cross-skeleton max 0.806-0.887、0 对超 0.90）。
4. **8+2 席定向闭合**：关键机制 = 换 compose 合成参考句（非只换 skeleton）才真正换轴；3,100/3,100 达成。

**终版验证（orchestrator 亲验）**：membership 3,100 = train 1,800/dev 300/holdout 1,000（12 cell 配额精确、holdout 地板满额 G10 满足）；全局 recheck 0 失败（0 dup/cross-split/similarity）；partition build PASS 0 violations（family 唯一、D-P5-8 全过、may_enter_gradient 正确、TASK_FIELD_MISMATCH 0）；任务内容落位 `data/plan030_p5_t3b_members_v1/tasks.jsonl`（3,100 条完整 CanonicalTask，sha 8fd82289…，manifest input_pin 已更新）。产物盘点：全部重要文件在主目录（两份 expert 报告 density/length 补归位 research-proposal/）；外部仅 T2 pairs 副本（主机权威）。

**owner 批准（2026-08-10）**：① membership 冻结；② commit + push；③ learnability probe（GPU，receipt 见执行记录 17）。**下两个审批点**：learnability probe 结果 → B4 判定 → T4 GPU-E packet。

### 17 — Learnability probe 准备就绪：receipt + CPU 构建 + 独立审查修复（2026-08-11）

**Probe GPU receipt**（owner 批，sha `5ccce876…`，commit `4b4128b`）：train 1,800 × K8 = 14,400 episodes；JRA hybrid 链（真 NLI + adjudicator deepseek-v4-flash on）；Wave1 2,880（360 任务每 cell×level 10）停损 → Wave2 补全；B4 判据（≥8/8 非 Finish cell 2-6/8 带，parity strict）；cuda/training/eval/holdout 未授权；judge_infra_failure_rate >5% → 停。

**CPU 侧构建（w9，0 provider/0 GPU）**：`plan030_p5_t3b_probe_freeze.py`（freeze + 14,400 schedule + wave1 2,880 + verify）、`_executor.py`（host-preflight/worker/merge-pairs，P5T3BVllmEpisodeExecutor ckpt720 + JRA hybrid）、`_analyze.py`（band 复用 t2_headroom 冻结判据 + B4 + wave1 停损）。14,400 预算核对、wave1 36 桶×10、pilot 无泄漏（独立亲验 + reviewer 核验）。

**独立 reviewer（max effort）审查**——3 个发射阻断 + 1 个测量链风险（正是 T2 教训复刻形态）：

- **B1** materialize 遍历 3,100 行遇 dev/holdout raise（worker 无法启动）；**B2** hostname 整串比较含中文注解（授权主机也过不了）——均实证复现；
- **R1/M2** JRA 接线真实（无 NoHitChecker），但 **JudgeGuard（gate 6）未接入 worker 路径**：adjudicator 故障静默 fail-open 到 local NLI（N1 反向置 hit），GPU 主机缺 OPENAI_API_KEY 时 14,400 episodes 可在 adjudicator 不可用下静默跑完、B4 数据被污染——**T2 NoHitChecker 教训的同型复刻**；配套 judge_infra_failure_rate 停损未实现；
- **M1** 幻影 INFRA 行（账本翻倍）；**M3** analyzer UNKNOWN 路径 TypeError 崩溃。
- PASS：R1 接线真实传递、R2 freeze/wave1/pilot 一致性、R3 band/B4/停损语义（合成端到端）。
- minor m1-m6（hash 声明/not_authorized/seed 三套/JSONL 双换行/死代码/merge 覆盖）。

**修复（w5，12 项全消费侧，reviewer 建议落地）**：B1 train-only 过滤；B2 hostname 规范化比较；R1 assert_runtime + assert_canary 接入启动链；JudgeGuard 接入 worker（adjudicator 异常 → JUDGE_INFRA_FAILURE）；host-preflight adjudicator env 门（KEY/BASE_URL/MODEL 缺失即拒）；analyzer 增 judge_infra_failure_rate 停损；M1 删幻影行；M3 UNKNOWN 安全；m1-m6 全修。**复验（orchestrator）**：新测试 11/11（B1 正例、B2 正/反例、缺 env 拒、UNKNOWN 不崩溃）；freeze verify VERIFY_PASS（新 hash `baf923bc…`）；host-preflight 负例拒绝；ruff 绿。**发射链 PASS_READY_FOR_DUAL_WORKER**。

**下两个审批点**：① owner 开 GPU 主机（有卡模式）+ 源码同步（commit `07aaada9`+）→ Wave1 发射 → 停损检查 → Wave2 → B4 判定汇报；② T4 GPU-E packet（B4 通过后）。

### 18 — Wave1 完成 + B4 初判 7/8（2026-08-11，orchestrator 亲验）

learnability probe Wave1（r1 freeze，2,880 episodes，11:45→14:58 3h13m，双 4090 ~~6.4 GPU-h，~~2,840 adjudicator calls）：2,838 pairs + 42 rejected（1.5% 全合法任务失败）、0 infra、canary 全程 PASS、budget 2,880/14,400。**B4 初判 FAIL(7/8)**——唯一缺口 pur×Esc（0 learnable；L1 6dead+2ooe、L2 9sat、L3 10sat 双峰）。根因（trajectory E07200 实证）：pur×Esc L1 配额全落 manual（DC-23，SFT 0 供给），模型把"用户要求人工"当正常业务流走完（14 轮 Finish）；L2/L3 mismatch 饱和 + T2 pilot frozen 10/12 可学 → **数据配比错误非能力/判据问题**。W10 发射链共 6 个 episode 路径 blocker（B1-B6，冒烟流程每次在烧预算前逮住）。

### 19 — pur×Esc L1 trigger 修复（2026-08-11，owner 批准）

修复方案（owner 批准）：pur×Esc L1 manual → frozen（DC-03+BD-C3，T2 pilot 实证可学）为主；manual 保留少量（train L3 5 条）；mismatch-L1 变体留作 fallback（frozen 模板已存在，不开发新构造）。执行（w11，95 calls，D 剩 2,144）：TRIGGER_TOTALS pur×Esc 三行（train mismatch 100/manual 5/frozen 45；dev mismatch 17/frozen 8；holdout mismatch 33/frozen 17）+ _TRIGGER_ORDER_PRIORITY 局部覆盖（仅 pur×Esc train manual 优先，产出 L1=45 frozen，其余 35 (cell,split) 分配冻结快照钉住）；70 条替换（48 content-changed + 22 new id），其余 3,030 行逐字节不变；新 manifest self_sha `576ed447…`；partition 0 violations、G10 地板满额。**reviewer 独立审查**（Q1-5 + F1-F7）：Q1 供给规则 PASS（frozen 45 ≥30）、Q3 frozen 语义正确（pilot 6/6 可学 + rejudge 26/32 strict 81%）、Q5 声明分配不可达（已按 owner 选择 1 加覆盖）；F2 partition 推荐表过期（已修：buyer 34/manual 16 → buyer 33/frozen 17）；**F3 证据链**：wave1 数据绑定 r1 freeze 不可与新 freeze 混用（analyzer 行级 freeze_sha 校验 fail-closed）。commit `a3f6c8e`。

### 20 — F3=B 跨 freeze 合并分析 + r2 repin（2026-08-11，owner 批准）

owner 批准 F3=B（不重跑有效 wave1 数据）：wave1 旧数据（2,800 行有效）用 r1 freeze contract 分析，pur×Esc L1 新任务 + wave2 用 r2。执行（w12）：① freeze_v2（r2，sha `ed50ebbb…`，membership 绑定 576ed447，14,400 schedule / 2,880 wave1，pur×Esc L1 = 45 frozen 任务；r1 freeze 逐字节未动）；② executor `--episode-ids-file` 过滤（与 --wave1-only 互斥，非法/空/重复 fail-closed，2 新测试）；③ 跨 freeze 合并器 `plan030_p5_t3b_probe_merge_analyze.py`（content-drift 剔除：id 缺失 OR skeleton_sha 不同 → 恰 80 行/10 任务剔除、2,800 保留；回归 vs 冻结 analyzer 逐字节一致，diff 仅 judge_infra.infra_rows 42→40 与 pur×Esc all-dead 预期字段）。probe 测试 17/17。commit `8b19a32`。**GPU 计划**：pur×Esc L1 wave1 段 80 episodes（双 shard 40+40）+ wave2 全量 11,520 = 11,600（超 receipt 结余 80，owner 已知悉）。

### 21 — 待办：pur×Esc L1 重测 + Wave2 全量 + B4 终判（GPU）

主机开机 → 源码同步（commit `8b19a32`+freeze_v2+tasks.jsonl）→ w10 发射：pur×Esc L1 wave1 段（--episode-ids-file 80 行）→ merge → Wave2 全量（11,520）→ 合并器（r1 wave1 2,800 + r2 新数据）→ **B4 终判汇报 owner**（≥8/8 非 Finish cell 落 2-6/8 带，parity strict）→ 通过 → T4 GPU-E packet（checkpoint 选择/R2 tripwire/futility/KL-LR/resume/episode 预算 32,000 rollouts/4-8 周，需 owner 批）。

### 22 — r2 全量 + B4 终判 PASS 8/8（2026-08-12，orchestrator 亲验）

pur×Esc L1 重测（r2 freeze，Phase A）：80/80 COMPLETE、0 reject/infra，**10/10 任务全 8/8 饱和**（frozen 修复生效：从 0/8 死池 → 8/8 饱和，模型对冻结场景起点全对；stop-loss 未触发）。Wave2（Phase B）：22:04→10:50 ~12h46m（双 4090 ~25.5 GPU-h），11,520/11,520 episodes、11,413 pairs（107 reject 0.93% 全合法）、0 judge infra、canary PASS、1,440 任务全 K=8、12/12 cells。总 11,600/11,600 硬上限（80+11,520，超 receipt 结余 80 已 owner 知悉）；偏差标注：Wave2 用显式 wave==2 episode-ids（守硬上限，同 executor 路径 + freeze_v2）。跨 freeze 合并终判（F3=B，orchestrator 亲验）：**B4 PASS 8/8**——per_cell_learnable：abq Esc 23 / abq FWR 67 / lrq Esc 2 / lrq FWR 92 / **pur Esc 9**（wave1 抽样 0 → 全量后 L2 60 条出现 learnable，抽样偏差实锤）/ pur FWR 19 / rent Esc 34 / rent FWR 30；pur×Esc dead 仅 1/150；judge infra 0.0%、wave1 stop-loss 未触发。**T2→T3b 死池修复闭环**：abq FWR（T2 12/12 dead → 67 learnable）与 pur Esc（T2 死池 → 9 learnable + 饱和）均实锤可学。

### 23 — 待办：T4 GPU-E packet（B4 已过，等 owner 批准）

B4 8/8 PASS → T4 授权铺路：checkpoint 选择规则、R2 tripwire、futility、KL/LR schedule、resume 语义、episode 预算 ~32,000 rollouts / 4-8 周。主机可关机（GPU 已释放，r2 数据已拉回本地）。

### 24 — T4 CPU packet 冻结 + expert 三咨询落档（2026-08-12）

**Owner 拍板**：① 硬停总表采纳（R2 expert U99 规则 + 非 R2 hard-stop registry + orchestrator 合成）；② 实现 T4 CPU packet；③ 三份 expert 完整咨询进仓审计。

**Expert 落档**（`research-proposal/`）：

- `expert-consult-p5-t4-planning-20260812.md`（packet 设计）
- `expert-consult-p5-t4-r2-scheme-20260812.md`（R2：U99<−5pp×2 pause+owner；禁 −1.64 点估计 hard）
- `expert-consult-p5-t4-nonr2-hardstops-20260812.md`（futility/fuse/infra/R3/R4/机制门）

**CPU 产物**（`execution_authorized=false`）：

- `phase6/plan030_p5_t4_contract.py` + `data/plan030_p5_t4_contract_v1/contract.json`
- `phase6/plan030_p5_t4_schedule.py` + `data/plan030_p5_t4_schedule_v1/`（500×8 分层 schedule）
- `phase6/plan030_p5_t4_packet.py` + `data/plan030_p5_t4_packet_v1/request_packet.json`
- 证据 `artifacts/plan030_p5_t4_packet_evidence/`；shell `cuda-packets/P5-T4-GRPO/task_packet.md`
- 终版 handoff `phase6/handoff/p5_t4_final_plan_20260812.md`
- 测试 `tests/unit/test_plan030_p5_t4_packet.py`（7 passed）

**未授权**：CUDA / GRPO 训练 / provider / T5 holdout / commit。下一步 = owner 开机 + 分波 receipt（B/C smoke → D micro → E1…）。

### 25 — T4 CPU runtime stack 合并（train_driver / monitor / preflight，2026-08-12）

三 worker worktree 交付并合入主树（base `ab80f16`）：

- W1 `plan030_p5_t4_train_driver`：schedule 消费、step commit/resume、绝对 LR、梯度隔离（21 tests）
- W2 `plan030_p5_t4_monitor`：R2 U99 连续 look、futility@200 owner gate、selector、禁 −1.64 hard（48 tests）
- W3 `plan030_p5_t4_preflight` + `launch_p5_t4.sh` / `sync_and_preflight.sh`：Rule 2 manifest（29 modules）、双 env 拒启（18 tests）

Orchestrator 亲验：`pytest tests/unit/test_plan030_p5_t4_*.py` **94 passed**；launch 默认 exit 2；packet verify PASS；`execution_authorized=false`。Reviewer 独立审查进行中。

**未授权**：CUDA / GRPO 训练 / owner receipt / T5。

Reviewer（max，`/tmp/p5_t4_review_report.md`）：**REQUEST_CHANGES → fixed**：S1 futility look 200 缺失 fail-closed；S2 task_packet/preflight 文档 27→29 + train_driver/monitor 已列。NITs 记入后续波次。集成 **95 passed** 后待 commit。

### 26 — GPU 主机开机 + T4 源码同步 + smoke receipt（2026-08-12）

Owner：已开机，继续；`ssh autodl_digitalcnzz`；**container hostname 更换**为 `autodl-container-97da5x9ggp-052a8ea1`（旧 pin `…7a464891ed-4ec95147` 作废）。

主机事实（orchestrator 亲验）：2× RTX 4090 空闲；torch 2.11.0+cu128；vllm 0.20.2rc1；ckpt720 + simulator ckpt-2070 就位；源码树 `/root/autodl-tmp/agentic-gov-p5-source-t4` @ `49d3690`（bundle 同步）；`packet verify` + `preflight check` **PASS**；smoke receipt `owner_smoke_authorization_receipt.json` file sha `6dc0b238…` phase **B_C_SMOKE**；`launch_p5_t4.sh` → `LAUNCH_AUTHORIZED_PREFLIGHT_ONLY`。

Phase B 静态探测：CUDA 2 卡、ninja 在 venv PATH、transformers OK；**peft 不在 vllm_runtime venv**（后续 GRPO 实跑前须补齐或确认 ART 路径）。GPU compute-apps 空。

**仍未授权**：Phase D 10-step GRPO smoke、E 长训、T5。下一动作：Rule 15 episode-path smoke（≤64）或补 peft 后 D 波 receipt。

### 27 — E1 完成 + step-100 look CPU packet 开工（2026-08-13）

E1（steps 1–100，6400 base rollouts）已 `train_completed`。权威交接：`phase6/handoff/p5_t4_handoff_e1_complete_to_devlook_20260813.md`。HEAD `964f80e`（handoff）；E1 fuse env pin `f269351`。主机 `autodl_digitalcnzz`（westb:29799）已 `/usr/bin/shutdown`。

两份独立 look consult（`research-proposal/expert-consult-p5-t4-e1-step100-devlook-{sol,flash}-20260813.md`）共识：300-dev × K8 双臂 ckpt720+0100；4800 新 episode；描述性 Δ + 0100 HV/format promotion-ineligibility + 第一次 R2 观察；不能当 T5/D-P5-2；单次红=MONITOR；0059/0060 不进主 look。现成 look driver 不存在。

**Owner 拍板 look 拓扑（2026-08-13）**：eval dedicated。


| 卡    | 内容                                                                                       | pin                                            |
| ---- | ---------------------------------------------------------------------------------------- | ---------------------------------------------- |
| GPU0 | 只放 frozen sim（Qwen3-4B + ckpt-2070）；不加载 Unsloth trainer                                  | `SIM_GPU_UTIL=0.50`（smoke 可探 0.60）             |
| GPU1 | 只放一份 agent dense vLLM                                                                    | util 0.70，并发 64                                |
| 顺序   | 一次一臂：720 → 0100                                                                          | 0100 = 离线 merge-to-dense，lineage 绑回 ART `0100` |
| 禁    | ART dedicated 空转 trainer；T3b 双瘦 worker 作默认；PipelineTrainer 无 drain；holdout；E2 auto-start |                                                |


HV/format：monitor 门控字段保持 0/1 = any-of-8；episode 比率只进报告层。Receipt ceiling（未签字）：4800 ep / 6h / 1 万 calls / ¥10。

**本轮 CPU**：W1 freeze + W2 driver + W3 0100 lineage 已合入主树。orchestrator 亲验 56 tests + freeze verify PASS。独立 reviewer（max）`APPROVE_WITH_NITS`（0 S / 1 I / 7 NIT）。I-1 launcher 两臂分目录已改为共用 `look-step100` out-dir。**Owner 2026-08-13 签字 look receipt** `owner_phase_e1_look_step100_receipt.json`（file sha `f2a05dcd…`，`phase_E1_look_step100=true`，E2/T5/training=false）。**主机仍关机**；开机须 orchestrator 再请 owner 执行。

### 28 — step-100 look 完成 → E2 闸门（2026-08-14）

权威交接：`phase6/handoff/p5_t4_handoff_look100_complete_to_e2_20260814.md`。

- 4800 valid episodes；pair 300；`analyze-looks` + `verify` = `PASS_VERIFY`
- Δ +17.8pp（FWR +44pp）；R2 无红；0100 HV/format **PROMOTION_INELIGIBLE**
- 诊断：0100 44/2400 format≡HV；ckpt720 自身按同一 HV 门也会 ineligible
- Sol / Fable：可签 E2；冻结门非算错；「不安全 / 14%」过重
- 主机证据同步后 `/usr/bin/shutdown`

**未授权 E2 / T5 / holdout。** CPU 三 worker **ACCEPTED 并合入主树**（2026-08-14；orchestrator 亲验 84 passed；已发布 look/lineage sha 未变）。未 commit。


| Worker | 验收                                                                                            | 合入                                                          |
| ------ | --------------------------------------------------------------------------------------------- | ----------------------------------------------------------- |
| W5     | `atomic_hash_bound` 从 `verify_lineage` 盖章；默认 false；坏 lineage fail-closed；64 tests             | `look_freeze.py` + `phase_look.py` + tests                  |
| W6     | `execute_merge` 按真实 hook 写 `merge_api`；additive attestation；20 tests；`0100_lineage.json` 字节未改 | `look_serve.py` + `0100_lineage_merge_api_attestation.json` |
| W7     | E2 DRAFT `execution_authorized=false`；file sha `4770ee4c…`；pin 复算一致                           | `owner_phase_e2_wave_receipt.DRAFT.json` + sidecar spec     |


下一动作 = owner 签 E2（见草稿 `NEEDS_ORCHESTRATOR`：replacement reserve 波次范围、train 墙钟）。签字前须 Rule 2 填 `executed_module_digests`。

### 29 — CPU 记账 + E2 receipt 草稿 ACCEPTED（2026-08-14）

W5/W6/W7（Pi `opencode-go/deepseek-v4-flash` high）完成后 orchestrator 读完整 report + session，独立复跑测试，合入主树。worktree 已清。

- 已发布 look `e9d85702…` / analysis `fef7956d…` / lineage `1f8d4649…` **未改**
- E2 草稿 **不能**当授权开机
- 200 look 前遗留：`pair_arms_to_look_delta` 的 `checkpoint_id` 仍写死 `0100`（须在 200 look packet 里参数化）
- W6 发现 `merge.log` **在仓内**（`dafcdc82…`）；brief 写「不在本仓」有误，worker 未引用 log 原文（正确）

**未授权：** commit/push、开机、E2 训、T5、holdout。

### 30 — Owner 改 200 look 拓扑 + W8 开工（2026-08-14）

Owner：只动 200 look，换成 T3b 式双 worker（每卡 agent+sim，整组 K8 分片，一次一臂 ckpt720→0200）。E2 训练拓扑不动。step-100 拆卡结果不重跑。

- 草稿 `topology.look_200` 已改；`same_topology_as_step100=false`；file sha `0f6cb5d3…`；仍 `execution_authorized=false`
- W8 **ACCEPTED**（orchestrator 亲验 100 → 主树合入后 120 passed）。`look_live.py` / step-100 launcher 未改。已发布 look sha 未变。worktree 已清。

交付：`plan030_p5_t4_look_dual.py` + `launch_p5_t4_phase_look_200.sh`；`checkpoint_id`/`0200` 参数化。未做：0200 真实 merge、R3/R4、sidecar、GPU smoke。

**仍未授权：** commit/push、开机、E2 训、T5、holdout。签 E2 前还要：补抽范围、墙钟、Rule 2 digests。

### 31 — E3 CPU 适配器 + 未签字收据 ACCEPTED（2026-08-16）

W13（Pi `opencode-go/deepseek-v4-flash` high）照 E2 抄出 E3；R2 reviewer（同模型 max）`APPROVE_WITH_NITS`。orchestrator 读完整 report + session，独立复跑 16 passed，合入主树。worktree 待清。

- 新：`phase6/plan030_p5_t4_phase_e3.py`、`launch_p5_t4_phase_e3.sh`、`tests/unit/test_plan030_p5_t4_phase_e3.py`
- 加性接线：`train_grpo.py` / `minloop_launcher.py` / `preflight.py` / `sync_and_preflight.sh`
- 草稿：`owner_phase_e3_wave_receipt.DRAFT.json` file sha **`ef33b769a77bf5aaee64d7c77b104d58544ed81c6735d0f03890beedd0f0e66e`**；`execution_authorized=false`；`owner_signature=NOT_PRESENT_NOT_FORGED`
- 范围：lifetime `TRAIN_STEPS=300`（201–300）；resume ART `0200`；同一 E1 run root；`HANG_DUMP_SECS=0`；禁止 dense / 301+ / T5 / holdout / 自动 look
- R3/R4 下一到期 = **400**（300 不是审计点）
- 签字前：Rule 2 填 `executed_module_digests`；hostname 开机当场核；replacement reserve 在 launch 时量剩余（不 reset 1600 池）

**未授权：** 签字、commit/push、开机、E3 训、300 look、T5、holdout、301+。

### 32 — E3 训完 + 300 look PASS_VERIFY + E4 门（2026-08-17）

**取代 §31 作为现况。** §31 是 2026-08-16 的 CPU 草稿快照，不改写。其后：owner 签 E3、commit+push、开机训到 0300、300 look、双专家 E4 门、关机、交接。权威下一步：`phase6/handoff/p5_t4_handoff_e3_look300_complete_to_e4_20260817.md`。

已完成（相对 §31）：

- 正式 E3 训收据 `owner_phase_e3_wave_receipt.json` sha **`2243feb4…`**；`execution_authorized=true`；Rule 2 manifest `7e223751…`
- publish `5c2adf51…` 后开训；resume ART **0200** 同 run `2e3d16996f38-20260812T161331Z`；`TRAIN_STEPS=300`；`HANG_DUMP_SECS=0`
- **E3 `train_completed`**：0200→**0300**；minloop rc=0；无 139
- 0300 merge-to-dense（只服务 look）：adapter `dffb111d…` / dense `164313fe…` / base `259e038a…`
- look 收据 `owner_phase_e3_look_step300_receipt.json` sha **`d0906be5…`**
- **300 look `PASS_VERIFY`**：两臂 2400+2400；pair 300；look sha `9aa4d5cb…` / analysis `3ba5d996…` / lineage `f770870c…`。Δ **+27.9pp**（0.558→0.837）。R2 无红。format 门过；HV 仍 `PROMOTION_INELIGIBLE`。`r3_r4_jra_clean=false`。选择器 `NO_T5_CANDIDATE`
- 双独立 expert（Sol / Flash）：**E4 YES WITH CAVEATS**。咨询 `research-proposal/expert-consult-p5-t4-e3-look300-e4-gate-{sol,flash}-20260817.md`
- CUDA `/usr/bin/shutdown` 2026-08-17T03:00Z。worktree 无残留。closeout `ae3053d` / 其后 tip 以 `ls-remote` 为准

**现况未授权：** E4 签字、开机、训 301+、400 look 发射、T5、holdout、写 `r3_r4_jra_clean=true`、在 300 补做 R3/R4。

**下一步：** CPU 起草 E4 packet（301–400 only，resume ART 0300，不用 dense）→ owner 签 → Rule 14 后再开机。R3/R4 下一到期仍是 **400**。

### 33 — E4 CPU 包 ACCEPTED，等签字开机（2026-08-17）

**取代 §32 作为现况。** §32 是 E3 关闭 + E4 门咨询快照，不改写。其后：W14 起草 E4 训包、W15 起草 400 look 包、R3 审查、合入主树。权威下一步：owner 签 E4 **训**收据 → `AUTHORIZE_COMMIT_E4` → Rule 14 → 开机训 301–400。

已完成（相对 §32）：

- `phase6/plan030_p5_t4_phase_e4.py` + `launch_p5_t4_phase_e4.sh` + 加性接线（train_grpo / minloop / preflight / sync）
- 未签训收据 `owner_phase_e4_wave_receipt.DRAFT.json` sha **`f6d308a27e657cd3d6c9cfe3df0484988d39d4f267e0789bdb8b7113f013519b`**；`execution_authorized=false`
- 范围：lifetime `TRAIN_STEPS=400`（301–400）；resume ART **0300**；同一 E1 run root；`HANG_DUMP_SECS=0`；禁止 dense / 401+ / T5 / holdout / 自动 look / E5
- Owner 当场授权：**无** `hardcoded_train_hours` / `hardcoded_look_hours` / DeepSeek `ceiling_live_calls` / `ceiling_rmb`（全 null，`NO_HOUR_CAP_NO_DEEPSEEK_CAP`）
- 400 look CPU 包：`ARM_CANDIDATE_400` + `launch_p5_t4_phase_look_400.sh` + 未签 `owner_phase_e4_look_step400_receipt.DRAFT.json` sha **`3e9e001b9c54cb75349f9694acdca390277cf244db67c2c823944725ed2ac225`**。0400 tree = `TO_BE_MEASURED_AFTER_E4_TRAIN`（训完再填，本波不签发射）
- 测试：orchestrator 合入后 **74 passed**（E4 8 + E3 8 + E2 8 + look400 13 + dual 37）
- R3（Pi `deepseek-v4-flash` max）：`APPROVE_WITH_NITS`；blocker/should-fix 无；nit 不改代码（look dry-run 接受 DRAFT 是 300 规格）
- 未 commit / 未 push / 未开机。worktree `p5-t4-w14-e4` / `p5-t4-w15-look400` 待签完后清

**现况未授权：** E4 签字、commit/push、开机、训 301+、400 look 发射、T5、holdout、写 `r3_r4_jra_clean=true`。

**下一步：** owner `AUTHORIZE_E4`（301–400 only）+ `AUTHORIZE_COMMIT_E4` → Rule 14 → 再请 owner 开机。400 look 等 0400 merge 实测 hash 后再单独签。

### 34 — Owner AUTHORIZE_E4（2026-08-17）

**取代 §33 作为现况。** §33 是 CPU 草稿 ACCEPTED 快照，不改写。owner 当场 `AUTHORIZE_E4` + `AUTHORIZE_COMMIT_E4`。

- 正式训收据 `owner_phase_e4_wave_receipt.json` sha **`d7838798af86b4a5dfed48de8ec1c2821851a586db5598a5fbc946311551f56b`**
- 前序 DRAFT sha `f6d308a2…` 保留不改写
- `execution_authorized=true`；`owner_signature=OWNER_RECORDED_BY_ORCHESTRATOR_20260817`
- Rule 2 `executed_module_manifest_sha256=cd43389b5ba27ccfa38781510bd365e47838e84cbc2dbac6e0c813bcd8db8f0b`（61 modules）；`code_identity_source=CODE_IDENTITY_BY_MANIFEST`
- preflight `verify` **PASS**
- 范围仍只 301–400；resume ART 0300；不用 dense；`HANG_DUMP_SECS=0`；不自动 look / E5；无小时/DeepSeek/RMB cap
- 400 look 收据仍 DRAFT（`3e9e001b…`）；0400 hash 待训后实测
- hostname 开机当场核

**现况未授权：** 训 401+、400 look 发射、T5、holdout、写 `r3_r4_jra_clean=true`。

**下一步：** owner 开机 → 核 ART 0300 同 run root、`HANG_DUMP_SECS=0`、源码 = `91a0f9fd…` → 训 301–400 → 硬停 400。

Publish：`91a0f9fd76d11535f068d85748d21095cbe1e16c`（local = `git ls-remote origin refs/heads/sunxichen/phase6-rl-exp`）。

### 35 — E4 已开训（2026-08-17）

**取代 §34 作为现况。** §34 是签字/publish 快照，不改写。owner 开机后 orchestrator 核过并发射。

- hostname `autodl-container-1sjfww9jxt-fb1ee491`（收据仍 `TO_BE_VERIFIED_AT_POWER_ON`；hostname 换了不卡）
- 源码 `/root/autodl-tmp/agentic-gov-p5t4-source-d896d85c8595` @ `d896d85c85953453fd4b82f6219eddec6f5a0493`
- dry-run `PHASE_E4_READY`；execute `PHASE_E4_EXECUTING` resume **0300** 同 run `2e3d16996f38-20260812T161331Z`
- live env：`TRAIN_STEPS=400` `HANG_DUMP_SECS=0` `EXACT_MANIFEST_MODE=t4_phase_e4`
- v3 runtime authorized：manifest `e75df8da…`
- launch pid 1844 → `phase6_full_grpo.sh` + `minloop_launcher`；GPU0 已加载 sim vLLM
- 收据 sha `d7838798…`；log `/root/autodl-tmp/agentic-gov-p5t4-inputs/phase-e4-execute-d7838798….log`

**未授权：** 401+、自动 look、T5、holdout、关机脚本自动关。训完 400 硬停后再议 400 look。

### 36 — E4 TRAIN DONE（2026-08-17）

**取代 §35 作为现况。** §35 是开训快照，不改写。

- `train_completed`；minloop **rc=0**；无 139；launch pid 1844 已退出
- 终局 ART **`checkpoints/0400`**；**无 0401**
- 同一 run `2e3d16996f38-20260812T161331Z`；`summary.e4.json` 已写
- GPU 已空（1 MiB / 0 apps）；无残留 train/vLLM/NLI
- 调停：live_calls **6566**，estimated **¥15.19**，failures=1 / local_fallback=1（收据无 cap）
- **未**发 400 look，**未**写 `r3_r4_jra_clean=true`，**未**自动关机
- 0400 merge-to-dense 已在主机启动（eval 导数 only）

**下一步：** merge 完测 hash → owner 签 400 look 收据 → 再发 look。R3/R4@400 仍在 look 之后。

### 37 — 400 look 已签，等开机（2026-08-17）

**取代 §36 作为现况。** §36 是 E4 训完快照，不改写。其后 owner 关机并签 400 look。

- 正式 look 收据 sha **`2ded3dbc5c5104ee58112822c15bf86cb83e480510139ba1ed264d366a59327d`**
- DRAFT sha `3e9e001b…` 保留不改写
- `execution_authorized=true`；拓扑与 300 相同；`full_trajectory` fail-closed
- 0400 adapter/dense hash = `TO_BE_MEASURED_AFTER_MERGE_AT_POWER_ON`（主机关了，不发明）
- CPU dry-run `PHASE_LOOK_400_READY`（0 CUDA）
- DeepSeek 预估（非 cap）：中央 **¥11.4**（约 4925 live calls）；含 10% 重试 **¥12.5**；轨迹偏长则 **¥14–17**。依据：E4 训 6400→6566 calls / ¥15.19
- 两臂都要重跑（含 ckpt720）；不要复用 300 look baseline
- 交接：`phase6/handoff/p5_t4_handoff_e4_complete_to_look400_20260817.md`

**现况未授权：** 开机、训 401+、T5、holdout、发射 R3/R4、写 `r3_r4_jra_clean=true`。

**下一步：** owner 开机 → 补 0400 merge → 量 hash → 发 400 look。

### 38 — E4/E5 look 改 96-task steering（CPU ACCEPTED，未签）（2026-08-17）

**取代 §37 作为现况。** §37 是已签 4800 full-300 look 快照，不改写。其后 owner 决定把未执行的 E4（及后续 E5）look 从 300-dev×K8（4800）改成 **96-task×K8 分层 steering**（768+768=1536）。标签 `STRATIFIED_96_STEERING_CHECK`，**不是** full-dev look，**不能**当 full-300 R2/selector。

Worker 三 lane（orchestrator 只拆/收/合，不写实现）：

- **W16** 冻结面板 `phase6/data/plan030_p5_t4_look_96_v1/panel_manifest.json` file sha **`c48f287a3627360f6de65e7128c61c51b35e2bca954537ff93e2987d752f0083`** / self **`ad68d811…`** / task-id list **`d05071cc79325c3b571c370833be62d21d07c0bb7545d36ef4b3580676d7a220`**（`build_panel(seed_root=20260609)` identity-only 12×8，family-unique）。consume path `phase6/plan030_p5_t4_look_96.py`（`PASS_STEERING_96`，不改 `PASS_VERIFY` / `require_full_panel` 默认）。100/200/300 raw ledger 切片到 `phase6/artifacts/plan030_p5_t4_look_96_steering_v1/`；full-300 产物未改。
- **W17** `look_dual` 加性：`look_step==400` 默认滤到冻结 96（48+48 / 384+384）；200/300 仍 300 / 150+150。`launch_p5_t4_phase_look_400.sh` READY 文案改为 96 / 1536 / `STRATIFIED_96_STEERING_CHECK` / `fresh_both_arms=1`。**新未签**收据 `owner_phase_e4_look_step400_receipt.STEERING96.DRAFT.json` sha **`dfa9cdb84798a4b14453619f7f037f1a5b4e12eaa1186692b67ca1b7a7681f44`**；`execution_authorized=false`；`supersedes_receipt_sha256=2ded3dbc…`（已签 4800 文件未改）。
- **W18** `ARMS_STEP200` 保持 `("ckpt720","0200")`；新增 `ARMS_STEP400=("ckpt720","0400")`；`extract_r3r4_collect_from_look_persist` 从 persist 抽 192；`assert_persist_has_r4_inputs` 拒 vacuous turns。

独立复跑：look_96 13 + look_dual/look400 67 + r3r4 33。**未写** `r3_r4_jra_clean=true`。0400 hash 仍 `TO_BE_MEASURED_AFTER_MERGE_AT_POWER_ON`。

**门注意：** 已签 4800 收据仍 `execution_authorized=true`，但 launcher 现默认跑 96-filter。**不要用 4800 收据发射。** 等 owner 签 STEERING96 后再开机。

**现况未授权：** 开机、本草稿下发 look、复用 300 baseline、训 401+、T5、holdout、发射 R3/R4、写 `r3_r4_jra_clean=true`、把 96 当 full-300 R2/selector。

**下一步：** owner 签 STEERING96（可改 0400 hash 占位）→ Rule 14 → 开机补 0400 merge → 量 hash → **off-peak** 发 96 look（两臂 fresh）→ 再议 E5。

Publish：`1cc6d18b5bba9c1e862deadd165e6c9a66f0f6c9`（local = `git ls-remote origin refs/heads/sunxichen/phase6-rl-exp`）。

### 39 — Owner 签 STEERING96，开机发 96 look（2026-08-17）

**取代 §38 作为现况。** §38 是 CPU 草稿快照，不改写。owner 当场签发并开机。hostname 换了不卡。

- 正式收据 `owner_phase_e4_look_step400_receipt.STEERING96.json` sha **`e97155ac222ae481b7920c50d9d5a44b8d3dfbee0ed343482942a50cefa116a0`**
- DRAFT sha `dfa9cdb8…` 保留不改写；已签 4800 `2ded3dbc…` 文件不改、不发射
- `execution_authorized=true`；`owner_signature=OWNER_RECORDED_BY_ORCHESTRATOR_20260817`
- 标签 `STRATIFIED_96_STEERING_CHECK`；1536 eps；两臂 fresh
- 先备份 ART 0400 LoRA，再量/补 0400 dense，再发 look
- 未授权：T5、holdout、401+、R3/R4 发射、把 96 当 full-300 R2/selector

**下一步：** 备份 LoRA → 量 hash → 发 ckpt720 双 shard → 健康后再发 0400。

### 40 — 400 96-look `PASS_STEERING_96`（2026-08-17）

**取代 §39 作为现况。** §39 是签字/开跑快照，不改写。

- 两臂 fresh：ckpt720 768/768 + 0400 768/768，**invalid=0**；host `LOOK_BOTH_ARMS_DONE` 13:24:41Z
- pair 96 行；`atomic_hash_bound=true`；`PASS_STEERING_96`
- full-300 `require_full_panel=True` 仍拒这份 96 look；frozen R2/selector **未**更新
- 96 描述性：mean_delta **+0.266**（0.576→0.841），U99 +0.353；Esc +0.023 / FWR +0.684 / Finish +0.090
- R2-like 无红（仅 96 advisory）；futility 不适用；HV `PROMOTION_INELIGIBLE`（rate 0.0625，L99 0.0104>1%）
- **未写** `r3_r4_jra_clean=true`；未 pair 进 full-300；未发 R3/R4
- look sha `6011523e…`；96-analysis `b6a14144…`

**现况未授权：** T5、holdout、401+、R3/R4 发射、把 96 当 full-300 R2/selector。

**下一步：** owner 签 R3/R4@400（从 persist 抽 192），或 `/usr/bin/shutdown`。

### 41 — R3/R4@400 PASS（2026-08-17）

**取代 §40 作为现况。** §40 是 96-look pair 快照，不改写。

- 从 400 persist 抽 192（`export_collect_schedule` 钉死 episode；ckpt720+0400）
- R3：12 vs 4 博弈，Δ−8.33pp，p=0.989，L99 0.87%；1 条分歧已裁；**PASS**
- R4：开场泄漏 0；RPCR 12 vs 6；指令/人设 0 vs 0；终止 1 vs 0；78 条盲审 + 自动扫描叠加；**PASS**
- **未写** `r3_r4_jra_clean=true`（JRA 未重验；HV 仍挡 T5）
- 结论：`phase6/handoff/p5_t4_r3r4_step400_disposition_20260817.md`

**现况未授权：** T5、holdout、401+、自动 E5。

**下一步：** `/usr/bin/shutdown`，或另议 E5。

### 42 — E4→E5 双独立 expert（2026-08-17）

**取代 §41 作为现况。** §41 是 R3/R4@400 PASS 快照，不改写。

| | Sol (`droidproxy/gpt-5.6-sol` high) | Flash (`opencode-go/deepseek-v4-flash` max) |
|---|---|---|
| E4 效果 | 相对 ckpt720 大额正；300→400 **平台 / 未决**，不是证明变好也不是回归 | 同；平台在 ≈25–28pp |
| +0.280→+0.266 | 候选绝对 +1.3pp，baseline +2.7pp；Δ −1.4pp ≈ 0.3 SE | 同；96 看不清 ≤3pp |
| E5 | **YES WITH CAVEATS** | **YES WITH CAVEATS** |
| HV / `r3_r4_jra_clean=false` | 不挡训，挡 T5 | 同 |
| 500 look | 继续 96 steering、两臂 fresh | 同；另建议（非合同义务）R3/R4@500 + T5 前一次 full-300 确认 |

咨询：`research-proposal/expert-consult-p5-t4-e4-look400-e5-gate-{sol,flash}-20260817.md`。**未签 E5，未开机。**

**现况未授权：** E5 签字、训 401+、T5、holdout、写 `r3_r4_jra_clean=true`。

**下一步：** owner 若要 E5 → CPU 做 E5 包 → 签字 → Rule 14 → 再开机。否则 `/usr/bin/shutdown`。

### 43 — E4 CLOSED，交接新 Orchestrator（2026-08-17）

**取代 §42 作为现况。** §42 是 E4→E5 expert 快照，不改写。其后：写交接、清 Herdr worker/expert tab、清残留 worktree 空目录、本条入账。

- 交接：`phase6/handoff/p5_t4_handoff_e4_complete_to_e5_20260817.md`；Rule 14 closeout `e79c412cc6e4554df4e3c14010bf3f3a0875e951`（后续 tip 以 `ls-remote` 为准）
- E4 科学账（不改写 §40–§42 数字）：0400 vs ckpt720 96-panel **+26.6pp**；300→400 平台/未决；R3/R4@400 PASS；选择器 `NO_T5_CANDIDATE`；`r3_r4_jra_clean` 仍 false
- 双独立 expert：**E5 YES WITH CAVEATS**。Q6 停训不开 E6：Sol 70–85% / Flash 65–80%；不靠 E6 过选择器：15–35%（HV 主导）
- 工作区：无 git worktree；E4 tab t48–t4J 已关；新 session 自开 Orchestrator tab
- 主机交接时 **仍开着**、GPU 1 MiB / 0%、ART 0400 + LoRA backup + dense 仍在。hostname `autodl-container-dz7mq4tp8t-8d256388`（会变，不卡）
- 仓库里 **还没有** `phase_e5.py` / E5 收据 / look-500 launcher

**现况未授权：** E5 签字、训 401+、T5、holdout、E6、写 `r3_r4_jra_clean=true`、把 96 当 full-300 R2/selector。

**下一步：** 新 Orchestrator 先问 owner：**签 E5，还是 `/usr/bin/shutdown`。** 若签 → CPU 派 worker 做 E5 包（resume ART 0400，401–500 only，500 look 仍 96 steering）→ 签字 → Rule 14 → 再训。
### 44 — E5 CLOSED + look500 + Owner 决策：HV 门改 episode 口径、跳过 full-300 直接 T5（2026-08-18）

**取代 §43 作为现况。** owner 睡眠期预授权 E5+E5 look 全套，接棒执行完毕：

- **E5 训 401–500** 至 ART 0500（`summary.e5.json` `train_completed`；绝对 LR cosine 1..500 生效；
  grad-guard 激活；无 139/crash）→ 0500 LoRA 备份 → merge-to-dense（adapter `30f331bb…` /
  dense `3806cffc…` / base `259e038a…`，`0500_lineage.json` atomic）
- **500 96-task steering look**：两臂 fresh 786+786 valid=0 invalid；96-basis **+30.1pp**
  （0.543→0.844，U99 +0.392；Esc +0.047 / Finish +0.137 / FWR +0.719）`PASS_STEERING_96`
- 双独立 expert（E5/look500 结果分析）：**E5 平台证据强于继续上升**（候选绝对 0500−0400 = +0.27pp，
  +3.5pp delta 是 baseline 窗口回落）；停训、不开 E6；下一步 = 0500 full-300 确认 + JRA/选择器
- **Owner 决策（2026-08-18，本节的科学账）**：
  1. dev-HV 门改 **episode 级** family-clustered L99>1%（any-of-8 降诊断；G8/verdict/契约阈值不动）；
  2. **完全跳过 0500 full-300 确认 look，直接进 T5**（16,000 eps）；
  3. 豁免：dev 选择器提名 / R2 更新 / 204 盲区覆盖；`r3_r4_jra_clean` 保持 false 但不阻塞；
     HV 正式门 = T5 G8；T5 fail → `NOT_PROVEN_FINAL` 无二次机会（owner 已知接受）
- 依据：`handoff/p5_t4_decision_hv_gate_episode_and_skip_full300_20260818.md` +
  `research-proposal/expert-consult-p5-t4-hv-gate-sol-20260818.md`（Sol 独立复核，orchestrator 量化复核一致）
- Rule 14：`b76613c` / `f842b2a` / `1c576d5` / `afbc35b` / `022af24` 均已 push+`ls-remote` 核
- **主机已关机**（E5+E5 look 完成后按 SOP；GPU 空 + 0 残留确认后）

**T5 执行包已建 + 已签 + 已合并（2026-08-18）：**

**(a) W23 T5 执行器 + W24 dev-HV 门修订（§45）**：`plan030_p5_t4_t5.py` +
`launch_p5_t4_t5.sh` + 38 测试（T5）+ 11 测试（HV 门）+ W25 独立 review PASS（0 blocking，Finish
占位改 task-unique `finish_no_trigger:<task_id>` 使 G7 永不判定 400 Finish 行，D-P5-8 一致）→
合并 `dc5c574`（W25 review md 落档 `handoff/p5_t4_w25_review.md`）。

**(b) T5 receipt 已签（owner 2026-08-18）**：`owner_phase_t5_receipt.json`
（从 DRAFT `2d5c3108…` 签署 → `05b41250…`；base `dc5c574`；`execution_authorized=true`；
holdout 1,000 × K8 × 2 = 16,000 eps；arm A ckpt720 FRESH / arm B 0500 dense FRESH；NO hour/
DeepSeek/RMB cap；`r3_r4_jra_clean=false`；`judge_audit_clean` 由 orchestrator 在报告落定时注入）
→ commit `0bac26a`；manifest 重算（Rule 2）→ `0bc3428`。

**launcher 本地 CPU 全链已验证（T5_READY）**：L1 双 env + L2 receipt 内容 + 模块 preflight +
smoke-plan 都过；`verify_t5_receipt(require_execution_authorized=True)` PASS。

**现况未授权：** E6 / 501+ / R3-R4@500 / full-300 confirm / 写 `r3_r4_jra_clean=true`。

**下一步（最后一公里，等待主机开机）：** 快同步 host → `remote-t5-preflight` → 冒烟定标（Rule 15，
≤8 eps/卡，回填 `expected_runtime_hours`）→ `remote-t5-launch`（arm_a 后 arm_b，串行；`report`
折叠）→ `verdict` G1–G10 → 按结果关闭。全部命令见 `handoff/p5_t4_t5_execution_runbook.md`。

### 45 — T5 执行包已建 + dev-HV 门 episode 修订 + receipt 已签 + 合并（2026-08-18）

§44 owner 决策（HV 门改 episode 级、跳过 full-300 直接 T5）的落地：

- **W23（T5 执行器）**：`plan030_p5_t4_t5.py`（load holdout 1,000×K8 ×2 arms，split-card
  counterbalance 500/500，seed 配对不依赖臂，verdict-schema report 写前过 `parse_report`，
  full-trajectory fail-closed）+ `launch_p5_t4_t5.sh`（L1 双 env + L2 receipt 内容 + L3
  `--execute` 需 `PLAN030_P5_T4_T5_EXECUTE=1`+signed receipt）+ 38 测试；`look_live.py` 仅加性
  （tasks/agent_gpu_id 可选 + env 化并发）；`sync_and_preflight.sh` 加 `remote-t5-*` case。
- **W24（dev-HV 门 episode 口径）**：any-of-8 任务级 → episode 级 family-clustered L99>1%（同 G8）；
  `hv_any8` 降诊断；契约文本钉死 denominator；**阈值/G8/verdict 零改动**；契约 self-hash
  `a3343a6d→708a728c`、packet `f6122fde→93abeefb`（官方 freeze/verify PASS）；0500 回放
  0.260% episode 门 pass。
- **W25 独立 review PASS（0 blocking）**：两 lane 交付 hash 逐字吻合、交接（`run_arm`/`PACKET_SHA`）
  兼容、集成 257 passed；Finish `finish_no_trigger` 占位经量化论证不改变 verdict（假塌方必与
  G6/G2 重合、G7 是纯否决门），采纳其 1 行建议改 **task-unique**（n=1<8 → G7 永不判定）。
- **合并**：`dc5c574`（W23+W24+W25 合入）→ 签 receipt `0bac26a`（`owner_phase_t5_receipt.json`，
  DRAFT `2d5c3108…`→签名 `05b41250…`，`execution_authorized=true`）→ manifest 重算 `0bc3428`。
  Rule 14：三者均 push + `ls-remote` 核一致。
- **本地 CPU 全链验证**：`launch_p5_t4_t5.sh --dry-run` → `T5_READY`；`verify_t5_receipt`
  （execute-authorized）PASS；`smoke-plan --n-tasks 2` SMOKE_PASS。
- **待办（主机开机后）**：快同步 → `remote-t5-preflight` → 冒烟定标（Rule 15）→ `remote-t5-launch` →
  `report` → `verdict` G1–G10。命令见 `handoff/p5_t4_t5_execution_runbook.md`。

**authorization：** `0bac26a`（receipt 签名 commit）为 T5 授权锚点；边界=§44 owner 决策 + 签名
receipt 全表。主机仍关机；未 launch。
