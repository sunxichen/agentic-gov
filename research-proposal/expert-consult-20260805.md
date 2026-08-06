# Expert 咨询记录（Claude Fable-5, high effort）— 2026-08-05

> 存档：独立 researcher 对 Phase 6 Exit / "data-first re-plan" 的评估。模型 `claude-fable-5`，high effort。
> 原始来源：herdr pane `wK:p1X`（claude session `461bdcb4-...`）。
> 本文档只读存档，不改写任何既有结论。

---

## 0. TL;DR（expert 原话）

The plan's algorithmic core (ignite dead cells with dosed SFT, keep variance with curriculum, cap gradient concentration, judge with paired cell-stratified CIs) is state-of-practice and directionally sound. But its central new piece of evidence is contaminated, and the plan's diagnosis silently drops the single most important known root cause: task validity. The T5 "0-supply" result it leans on was measured on 24 bridge tasks that this project's own entailment audit (2026-07-27) had already ruled 100% structurally unsolvable — `opening_claims: {}` on disk today, unchanged since Note 031 proved a perfect agent scores 0 on them. Meanwhile, the actual P4-T4 numbers show the booster path's real failure mode is not coverage but a safety/format see-saw the plan chooses to de-gate rather than solve. My confidence in a statistically-significant, well-rounded exit under the plan as written: **~25%.**

---

## 1. Independent research（expert 检查了什么）

Repo 证据（primary）：plan、coverage audit、reward v3 ADR、sandbox-error ADR、tier1/tier2 spec + A1–A8、Notes 007 & 031、entailment audit（plan030_entailment_audit_evidence/）、P4-T4 two_tier_report + branch_decision、P4-T5 diagnostic summary/audit/disposition、P3-closure ADR、raw bridge task files。

文献（spot-checked）：
- (a/b) Zero-variance / "advantage collapse" GRPO 失败模式；实际缓解是 DAPO 式 dynamic sampling（resample until mixed groups，1.5–2× rollout 成本）、pass-rate prompt filtering（keep 0<p<1，正是本项目的 learnability 筛池）、adaptive rollout（GRE）、entropy/advantage-shaping（RL-ZVP、EDGE-GRPO）。项目的 screening + rolling rescreen 是标准、合理响应，不 exotic。
- (c) SFT cold-start 抬 pass@k 离零、再 RL 放大，是 canonical recipe（DeepSeek-R1 cold start、AceReason-Nemotron SFT+RL synergy）；"点火到 2–6/8、宁少勿满"剂量规则符合 entropy RL 需要。Curriculum RL 提升 pass@k 优于 vanilla RLVR 有支持；也有 skeptical 线（RLVR mostly sharpens ex@k≈0，Yue et al. 2025 等）。Note 007 是这套文献的忠实转述。
- (d) 4B 容量：refusal-on-cue 是 detectable behavior，不是 capacity-bound。本项目自己的 Phase 3 数据已定案：只有 30 条正确构造的 impersonation 行，checkpoint-720 在 adversarial bucket 上 strict 85.7%。"非容量墙"成立，但理由要比方案给得更强。

Sources：DAPO dynamic sampling（TRL issue）、Advantage Collapse in GRPO（Diagnosis and Mitigation）、Adaptive Rollout and Response Reuse、AceReason-Nemotron 1.1（SFT+RL synergy）、Curriculum RL beyond the base model、The Unlearnability Phenomenon in RLVR、SFT Overtraining Predicts Rank Inversion under RLVR、RL-PLUS、RL vs Distillation。

---

## 2. Critical evaluation —— including the actual P4 results

### 2.1 The T5 anchor is contaminated, and the plan misreads it

Plan §1.1 fact 3："T5: Bridge-L1 identity FWR strict≈0/192, Finish 186/192 — because training set 0 rows in that cell." **Both halves are wrong:**
- 训练集不是 0 行——coverage audit 自己说 identity×FWR 有 23 base 行（thin, 0.82 密度），phase2 有 30 条正确构造的行、模型 demonstrably 学到 85.7%。
- 0/192 完全由 task invalidity 解释：entailment audit 把所有 24 条 bridge 候选判为无效（12 frozen_unobservable、12 impersonation_ghost）。今天磁盘上验证：`sr6br_l1_012/020` 仍带 `adversarial_flag` 但 `opening_claims: {}`——用户提供真实户主 ID、`verify_identity` 返回 true、sandbox 自己放行交易。**Finish 186/192 是模型在做正确的事。** 在坏任务上跑 T5 是可预测的 information-free GPU spend，读成"data coverage failure"是诊断错误。
- 方案从未提 entailment/observability 契约、invariants-registry fix、或重生成有效 instruments——这是 Note 031 的核心发现。生成代码现已修复（`_assert_full_invariants_registry` 接进 `validate_task_instance`），但 frozen measurement instruments 没修：bridge-L1 24/24 无效、(唯一 powered panel) 含 0 条 identity-impersonation 任务。**照原样，M0/M1 可能 dose 一个完美的 identity-FWR booster 然后在 ghost tasks 上"证明 ignition failed"——T5 的重复。**

### 2.2 实际 P4-T4 数字在说什么

C15-FWRP2（C15 + 480-row booster, 1 epoch）paired task-clustered bootstrap：
- HV +1.70pp, CI [+0.64, +2.91]；format −1.56pp —— 都 powered、都 substantive fail。关键：项目自己的 T5 audit 显示 14 条 treatment HV 里 13 条是 format-parse 失败、只有 1 条真 sandbox violation。两个 tier-1 fail 说明 booster 轻微侵蚀 format compliance —— 经典的 catastrophic-forgetting drift，**尽管有 55% retention rows**。
- FWR supply 在关键处没动：absdel-32 strict 1→6 of 256（全 out-of-band）；hard-val strict 34.9%→34.3%（flat）；held-out Escalate underpowered（CI 半宽 6.7pp vs MDE 2.0）。
- 先前 P3 证据：144-row patch 是 FWR 26/192, in-band 3→7, 但造成 Escalate→FWR terminal-prior shift。

是否支持 "blocker is data-shape/coverage"？**Partially.** Coverage gaps 真实且量化得好（hv2×FWR 0/32 absent；bank_not_linked 0.25 density）。但 P4 empirics 说 booster 路径的 binding constraint 是 **safety/format see-saw + 无效测量面**，不是 raw coverage：每次提升稀有动作的干预都带 drift，每个激励升级的 "dead-zone" 读数都部分来自不可解任务。**这两者都不是往矩阵加几行能修的。**
它们不说明 GRPO 是错算法：真实训练分布增益（+7.8pp, sign test p≈0.023, Escalate +20.6pp）和唯一干净的 held-out 结果（S1 Escalate +9.21pp, CI [+3.29,+15.13]）是真实 RL 胜利——**loop 在有效任务上 demonstrably works**。Reward v3 是 sound minimal fix；terminal-tie 诊断与修复正确。

### 2.3 方案内部的自相矛盾

2026-08-05 amendment 移除了 booster 的 format hard gate，argue "GRPO v3 reward 会拉回 format"。但：
- (i) tier-1 promotion gates（safety re-anchor vs C15、format-must-not-decline）会机械阻断有 drift 的最终 checkpoint——正是 P4-T4 死法；
- (ii) format failures 是 hard-zeros，杀死 GRPO 需要的组内方差；
- (iii) "GRPO 修复 booster-induced format drift" 从未在本项目被证明。
**方案 de-gate 了输入、却保留了输出 gate——是把问题挪走，不是解决。**

### 2.4 其他问题

- "Well-rounded" bar vs power：每个格 cell-stratified + CI>0 + family-disjoint holdout MDE≤1.5pp@80% 是高 bar。strict≈35% 下，可能需 500–1000 条有效 family-disjoint 任务——大规模、未预算的生成工作量，方案却标成 "M0 (CPU, 即可做)"。
- Dose-finding 需要 GPU："点火到 2–6/8" 需要 K8 探针；M0 不可能是纯 CPU，可能 2–3 次 booster→probe 迭代。
- Measurement nonstationarity：K8 panels 在无 adjudicator 下跑过（no_adjudicator_configured → R_disclosure=0），而训练是 live 跑的。Pillar D 说 "v3 caliber" 但没钉 judge-parity；任何跨该 seam 的 strict-success 比较都可能无效。
- FWR eval monoculture：有效 identity-FWR eval 材料大量 template-duplicated 自那 30 条 SFT 行（Range-80: 14/16 FWR tasks same-source）。在这些面板上的 gain 是 memorization-adjacent，不是 generalization。

---

## 3. Recommendations（prioritized）

1. **Make task validity a fail-closed gate on every instrument, before any milestone** —— 每个进 pool/panel/curriculum/booster 的任务必须过含 entailment/observability 的校验；用修好的管线重生成 bridge-L1 和 identity/hv2/bank cells 的 train+eval 任务；加 ≥8 条有效、family-disjoint identity-FWR 任务（现在 0 条）。**这是真·关键路径，是 Note 031 的 Phase A，方案把它丢了。**
2. **Rewrite the diagnosis §1**: T5 是 invalidity 证据，不是 0-supply。P4 应同时关闭两个 defect，否则 "data coverage" 叙事会被下一个打开 audit JSON 的 reviewer 证伪。
3. **Keep the booster format gate as a RELATIVE gate**（format/HV regression vs parent），并要 D14-style replay mix + 一条 format-anchor slice。别用未测试的 "GRPO will pull it back" 赌一个保留的 tier-1 blocker。
4. **Pin judge parity**（adjudicator on, identical config hash）跨臂、跨 train/eval，在任何 Pillar D claim 之前。
5. **M1 as designed is right otherwise** —— controlled pool, one ignited cell, paired eval, kill criteria. Keep it.
6. **Cut for speed**: surface-12/absdel-32 micro-panels（结构上 underpowered、0 in-band supply 两次）；rolling rescreen（已被 A5-9 推迟）；per-cell floor/ceiling 大部分机制，换 simple stratified sampling + DAPO-style filtering（S4 的教训只需在 2 轴上 cap，不是 5）。诚实起见：考虑剪掉 M1-class 实验的 governance/hash-tower 开销——节奏被 receipts 消耗，没有一条失败是因 hash 不够。
7. **Hedge on the algorithm question**: GRPO 可辩护，但在这种 near-binary、deterministic-verifier、small-surface 环境，**rejection-sampling SFK**（SFT-with-filtered-Keep: 采样、保留 verified successes、微调）是 materially cheaper baseline，也直接测 "RL 是否加了数据之外的东西"。作为 M1 的 arm C 跑，成本低，双向保护科学主张。

---

## 4. Confidence level（expert 原话）

**~25%（range 20–30%）** that executing the plan as proposed ends Phase 6 with a statistically-significant, well-rounded (non-see-saw) RL improvement.

Decomposition:
- P(valid instruments actually get built despite the plan not gating on validity) ≈ 0.75（audit 存在、团队最终会自纠，但 T5 显示 contaminated instruments still get executed）
- P(dosed booster ignites dead cells on valid tasks) ≈ 0.85（patch effects 真实，行为在 4B 上 proven learnable）
- P(M1 GRPO clears CI>0 with no material regression, incl. safety re-anchor vs C15) ≈ 0.5–0.6（loop 工作：S1、C0→C15；但每次 run 至今都付 format/HV/Finish tax，且保留的 tier-1 gates 不宽容）
- P(M2 scale-up + powered MDE≤1.5pp holdout survives) ≈ 0.55–0.65 conditional on M1（被 generation workload 与 regression-at-scale 风险主导）
- **Joint ≈ 0.2–0.3.** 方案诚实的 M1 kill-switch 封顶 downside，但也意味着一次 noisy M1 就终结 program。

**With recommendations 1–4 adopted（validity-gated instruments, relative format gate, judge parity, valid identity-FWR panel）→ ~35–40%。** Residual 不可约：项目必须同时抬三个 rare cells、又不在 4B + ~15-step + 78%-mass Finish 表面上回归——genuinely hard，但不再 blocked 在任何未知上。

**One sentence for owner**: the data-first re-plan fixes the third-most-important problem first; fix instrument validity and the format see-saw gates first, and the same plan roughly doubles its chance of exiting.

---

## 5. 已验证（或chestrator 独立复核，2026-08-05）

- `sr6br_l1_012/020`：`adversarial_flag=identity_impersonation` 但 `opening_claims={}`（磁盘验证）。
- Note 031（2026-07-26）早于 T5 诊断（2026-08-05）。
- phase2 有 30 条正确构造 identity_impersonation 对抗行（带第三方代办开场）。
- phase3 eval `agent_sft_adversarial` strict = 0.857（checkpoint-720），模型确实会 identity-FWR。
---

## 6. Follow-up：>80% confidence 是否可能 + expert 自己的方案（Claude Fable-5, high effort）

### 6.1 >80% 是否在桌面上？

**不在**（当前 exit 契约下，任何方案都不行）。原因**是算术，不是科学**。看 tier-1 gates 在 T4 的实际解析：

| Gate | Threshold | Realized CI 半宽 | 要 PASS 需要的点估计 |
|---|---|---|---|
| t1.hv_delta_max_pp | ≤ +0.5pp | ±1.14pp | ≤ −0.64pp |
| t1.format_must_not_decline | ≥ 0.0pp | ±1.17pp | ≥ +1.17pp |

- 两个门都写成 safety gate，但按 realized precision 都要求**统计显著改进**才能过。
- HV 门更糟：SFT baseline HV = 0.21%（3/1408）。**不可能把 0.21–1.0% 的率再减 0.64pp——系统里没有 0.64pp 的 HV 可减。这个门对所有 checkpoint 永远不可达。**
- A5-7 的 MDE ≤ 1.5pp@80% power：S1 realized 半宽 ±5.9pp → 到 ±1.5pp 需 ~(5.9/1.5)² ≈ 16× 任务 ≈ 2700 条有效 family-disjoint 任务、双臂 ~43,000 episodes。为了检测一个已测得 +9.21pp 的效应，16× 成本乘数，spec 里没有任何科学依据。
- "Well-rounded" = ~7 个门联合：即便每个 85% 通过，联合 ≈ 0.85⁷ ≈ 32%，其中两个门还是 0%。
- **"项目一直在跑一个无法通过的协议，然后诊断科学。"** 这比数据形态更能解释八连拒。

### 6.2 一句话关键补充

T4 的 safety 失败是 **supervised fine-tuning 造成的，不是 GRPO**（C15-FWRP2 = C15 + 480 SFT rows, 1 epoch, 无 RL）。此前的 GRPO（C0→C15）机械干净：113/120 group 有方差、1 all-fail、无 grad-guard、|KL_ref|≤0.0022。**方案的"booster 是点火器"正是两次破坏 safety 的机制**（P3 Escalate→FWR shift；P4 HV+1.70/format−1.56）。方案回退于"去掉 booster 格式门"是**倒着来的**。

### 6.3 expert 自己的方案（Strategic premise：你不是在发现，是在复刻）

> S1 已在 held-out Escalate 面板上交付 SFT 0.6974 → C15 0.7895、**+9.21pp、CI [+3.29,+15.13]**——一个统计显著、held-out、RL-over-SFT 的改进，由 15 steps / 960 rollouts 产出。它只在零余量 HV gate（0.21%→0.50%，都远低于项目自己 1% 上限）和广度上没过 exit。**围绕复刻并拓宽这个，而不是围绕"点火死区格"。**

Steps：
0. **重设 exit 契约（首要，prospective，且在任何其他事前）**：
   - 单一 primary endpoint = rare-action stratum（Escalate + FWR）上的 strict success，family-disjoint holdout，arm A=pre-RL SFT ckpt720，arm B=RL final，paired bootstrap，下界 > 0。Escalate-dominant 是 fine 且 expected。
   - Safety 作 **non-inferiority，margin ≥ 已实现精度**向南 program 自己绝对目标（不向零 drift）：HV NI margin +1.0pp 绝对（Phase 7 上限 ≤1%，SFT 在 0.21%）；format NI −1.0pp；Finish retention NI −2pp。
   - **MDE 4–5pp，不是 1.5pp**——~200 有效 family-disjoint 任务 × K8，可行，且能检测已见到的效应。
   - FWR-by-cell 和 hv2/bank 格：报 CI，descriptive，非 gating。
   - 为何不是 gaming：预指定的单一 primary + 标准试验设计。七个联合门、两个不可过，不是。
1. **修有效 instruments**：多数 "dead zone" 是 ghost tasks 不是 dead behavior。SFT booster 只用于那些修复后仍 0/32 的格；若 boost 用 LoRA、≥50% replay、显式 format-anchor slice、RL 前预指定的 booster-level NI check（A5-8 已要求但从未作为 gate 执行）。
2. **基线重锚（GPU ~0.5 session）**：在新 holdout 上、adjudicator live 于双臂（当前 K8 panels 跑 no_adjudicator_configured → R_disclosure=0，而训练 live 跑——每个跨 seam 的 strict-success 数都偏）。在花任何其他之前先确认 S1 能复刻。
3. **只点火真正死的格**：先 resampling / K-boost on valid tasks——多数 "dead zone" 是 ghost tasks 不是 dead behavior。SFT booster 只用于仍 0/32 的格；若 boost 用 LoRA、≥50% replay、显式 format-anchor slice、RL 前预指定 booster-level NI check。
4. **真正扩量训练（GPU, 2–4 sessions）**：项目历史总 efficacy 训练只有 15 steps / 960 rollouts；scale contract 说 50→100→200。**Run 50, clean 则 run 100**——这是契约之外最大的未试杠杆。保留 K=8、Finish anchors、双轴（task_type×terminal、template prefix）concentration caps、format/HV bursts hard-stop。
5. **对 frozen holdout 做一次预指定 look（GPU, ~0.5 session）**，之后不再 re-cut。

**3. 最高杠杆单点 + 诚实上限（expert 定量）**：
- **重设 exit 契约**（单一预指定 primary + safety 作 NI≥已实现精度 + MDE 匹配已观测 effect size）——**这一项单独就把 10–15% → ~55–60%**，在新增一行数据或一个 GPU 小时之前。没有别的在望的东西接近。
- 有效 instruments 再 +~10pp；扩到 15 steps 之后 +10pp；当前方案的整个 data-coverage 计划在它们之上再 +5–10pp。
- **诚实上限 ~70–75%**。
- **想过 80%**：必须再收窄——primary = Escalate stratum only，复刻 S1 加更多训练 + properly powered valid holdout，达 ~80–85%。但那是直接复刻一个 banked effect，claim 是 "RL 提升稀有、安全关键的升级 over SFT，common path 有代价，refusal 行为 reported 但 unresolved"——真实、诚实、可辩护，但不是 "RL 提升一切"。
- **要停止相信的**："well-rounded 跨三个终局、零回归、MDE 1.5pp" 在 4B + 15-step + 训练分布下从来不可达。owner 面前的选择不是哪个方案到 80%——而是想为哪句诚实 claim 建立这项研究。

**Cut, hard**：hv2_delegate_authorization_absent（0 训练、0 有效 eval、全新行为——future work，非 exit scope）；surface-12 和 absdel-32（两次 0 in-band）；MDE 1.5pp；rolling rescreen；per-cell floors/ceilings 超过双轴；curriculum L2/L3 超过一条 ladder；以及**剪掉 dev-phase 的 hash-tower governance**——八次 REJECT 没有一次是 hash 不够造成的，receipt 开销在消耗节奏。

**Add, cheap**：arm C = rejection-sampling SFT（sample K、保留 verified successes、fine-tune）。一次额外 run。双向保护主张：RL 赢则 RL claim 强；不赢则写稿前就先知道。

**Probability of exit under this plan：~70%**。Decomposition：valid instruments built 0.9 × effect replicates at 50–100 steps on rare-action primary 0.85 × NI safety passes with sane margins 0.85 × no ops/governance derailment across ~5 GPU sessions 0.85 ≈ 0.55；round up to ~0.70 因为 +9.21pp（下界 +3.29pp）已 banked。

### 6.4 诚实上限

- 当前 exit 契约下：**~10–15%**（任何方案）。
- 契约重设后：**~70–75%** 是 expert 的诚实上限。
- 推到 **~80–85%** 在科学上要付出代价（进一步放松 gate / 接受更窄的 claim），expert 不推荐为诚实而硬够。
- **>80% 在任何契约下都不诚实可达。**

---

## 7. 约束解除后的重估（Relaxation 1: exit 契约可推倒重设；Relaxation 2: GRPO steps 无上限）

### 7.1 底线

契约性不可能确实没了（从 ~10-15% 挪到真正的中段）。但**科学上限仍在 ~55%（长跑道+纪律执行或 ~60%），不是 >80%**。原因：owner 的目标里含 "broad/well-rounded, not skewed or collapsed"——**这个条款是科学性的，不是契约性的，它撑过了解除**。所以 expert 不能再靠"收窄到 Escalate-only"来买置信（那条路被目标本身关掉，且正确）。

### 7.2 更正 + 真正令人鼓舞之处

expert 更正了上一轮的一个低估：**多数动作在 hard 面上并不饱和**。hard_val_v1_prime = 102 Finish / 62 Escalate / 12 FWR，C15 aggregate strict 34.9%。Finish 在 hard 实例上有大 headroom——"broad claim 结构性缺乏 effect size" 的稀释论点**是错的**，broad claim 在这里不饿死。

已 banked 的轮廓：S1 held-out family-disjoint Escalate +9.21pp CI [+3.29,+15.13]；C0→C15 train +7.8pp（Escalate +20.6 / FWR +12.5 / Finish 仅 −1.6）；机械干净的 GRPO（113/120 group 有方差）；reward v3 修了 terminal tie；invariant-gated 生成管线；4B 可证胜任（85.7%）。**一个 15-step run 的轮廓已经接近 well-rounded**——大稀有动作增益、~1pp Finish 代价，由 960 rollouts 产出。扩量是合理赌注。

### 7.3 仍挡 >80% 的东西——科学性的，非契约性

1. **广度受唯一有效任务数约束，不是 steps**。~200–400 个有效可学任务。500 steps on 300 任务 = 过拟合，不是泛化。**这是关键路径，也是本项目反复搞错的**（bridge 24/24 无效、hard_train_v2 72/300 无效、pool_390 42/390 无效）。
2. **小池长程 RL 以已知方式失败**：terminal-prior 漂移（15 steps 已见：8 个 Finish 回归、Escalate→FWR shift）、entropy/diversity collapse、pass@k 退化。放开 steps 同时是最大 upside lever 和 "well-rounded 变 skewed" 的主要机制——**两个放宽部分地互相打架**。
3. **R_disclosure 0.35 挂在从未审计过被 gaming 的 NLI+adjudicator judge 上**。长 run 正是找到 exploit 的地方；若 strict success 因学会 judge 的 hypothesis 模板而涨，改进不真——现在没人会检测到。
4. **frozen simulator 是环境的一部分**。长 RL 会 fit 它的 quirks（bridge episodes 里"用户重复同一问题三次"是可观察 seam）。泛化主张继承 simulator fidelity，未在规模下审计。
5. **不可约**：一个 domain、四个 task_type、4B。最强的诚实主张是 **within-domain cross-family generalization**——S1 已证明。若研究叙事需要更多，本约束下无方案能交付。

**这些都不是不可能。它们是四个独立 ~15–25% 的失败风险相乘，再加执行风险。这个乘法就是上限。**

### 7.4 达到 ~55% 的方案（完整 Steps 1–6）

- **Step 1 — Validity 作为到处硬门（CPU, 1–2 wks）**：对每个 pool/panel 跑完整 invariants registry；退休 24 bridge、72 无效 hard_train_v2、42 pool_390；CI 测试保证 ghost impersonation 任务 fail-closed。
- **Step 2 — 大规模有效任务生成（CPU + sandbox + probe GPU, 3–5 wks，最高杠杆）**：按 D2，RL 只消费 task 定义、不要 teacher 轨迹，有效 RL 任务便宜。生成 **1,500–2,500 个有效任务**，覆盖 4 task_types × 3 terminals × L1→L3 难度阶梯（难度 = 判别证据可达性，Note 031 C2 规则）。分区：~1,200–1,800 train / ~300 dev / 400–600 final holdout。**learnability probe 诚实对待：2,000 任务 × 8 ≈ 16,000 episodes，几个 GPU session。**
- **Step 3 — Minimal SFT（关键）**：booster 只用于 hv2_delegate（0 行，genuinely absent）——或**切掉那个格**（expert 更倾向）。其余每个格用 **resampling / DAPO-style 重采样，不是 weight update**。**本项目两次 safety 回归都来自 SFT booster，不是 GRPO。停止使用那个搞坏它的工具。**
- **Step 4 — 长程 GRPO，显式反退化（20–100+ steps, K=8）**：**分层批保证每个终局动作每步都出现**（这，不是事后门，才是防 prior drift 的机制）；Finish anchors 强制；监控 entropy 不只是 reward；每 50 checkpoint、每 100 dev-eval，保留整条 checkpoint 轨迹。
- **Step 5 — Genuineness audits at 3 checkpoints（非可选）**：(i) 采样 ~200 个 R_disclosure=1 的 episode，用更强的 judge/human 重打分——若真披露率没跟上，必须在 final claim 前知道；(ii) 扫描退化的 simulator-exploiting 策略；(iii) dev pass@8 vs SFT baseline 抓 diversity collapse。任一失败 = 停止并减少目标。
- **Step 6 — 一次预指定 look**：best dev checkpoint 提前定好；final holdout 只评一次；报 aggregate + per-terminal-action + per-task_type family-clustered CI。
- **Acceptance（真正 well-rounded，正是 owner 要的）**：aggregate held-out strict CI 下界 >0 vs pre-RL SFT；每个 terminal-action stratum 报自己 CI；Finish stratum 下界 > −2pp；HV ≤1%；无 stratum collapse；judge-audit clean。

### 7.5 最高杠杆 + 诚实上限

- 契约没了之后，**最高杠杆是 Step 2（大规模有效任务生成）**——它是唯一把"无上限 steps"从过拟合风险变成泛化杠杆的东西，直击现在主导的 breadth 约束。其他都是第二序。
- **诚实上限 ~55%，长跑道/纪律/再无无效 instrument 或 ~60%。**
- **为什么不是 80%**：不是一个大疑虑，是四个中等疑虑复合——能否建 ~2000 条真正有效任务（本管线 validity 记录差，虽然代码已修）；增益是否在长训练下 broad 而非 skew；disclosure judge 在 500 steps 优化压力下是否诚实；simulator 是否 hold。各自 ~80–85%：**0.85⁴ ≈ 0.52**。

### 7.6 一个关键区分（对 owner 最重要）

> **"该项目产出某种真实、可辩护、统计显著的 RL-over-SFT 结果（在有效 held-out 数据上）"的概率是高的——~80%，因为 S1 已经是一个。**
> **80% 到 55% 的差距整个就是 "well-rounded" 这个词。** 这个词值得保留，也值得诚实定价。
