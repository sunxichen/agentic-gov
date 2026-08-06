# Phase 6 Exit 战略方案 v4（终版，2026-08-05）— 全表面 Well-Rounded 泛化

> 状态：planning draft（非授权；不授权任何 provider/CUDA/训练/eval/commit）
> 目标（owner 拍板）：**全表面 well-rounded 泛化** = 在 (task_type × 终局动作 × 触发类型) 完整格子上，训练泛化的 agentic RL 模型，在有效 held-out 上全部达标、无偏科、无塌方、HV 不升。
> 依据：Note 031 + Expert 完整咨询（`research-proposal/expert-consult-20260805.md`）+ Expert 终审（`research-proposal/expert-review-p5-plan-20260805.md`）+ 覆盖矩阵 + GRPO 坍缩史。
> **v4 修复 Expert 终审的 4 个 defect**（置信算术、acceptance 未实现 well-rounded、缺难度校准、缺 holdout power 预算）。由本方案派生 P5 task board。

---

## 0. TL;DR

**Phase 6 卡住的真根因**：(1) 测量面被结构性无效任务主导（Note 031：bridge 24/24、hard_train_v2 72/300、pool_390 42/390 无效）；(2) booster 路径的安全/格式跷跷板（P4-T4：HV +1.70pp、format −1.56pp，均 powered fail）。**不是** GRPO 算法失败，**不是** 4B 容量墙（有效 identity-FWR strict 85.7%）。

**修复路径**：任务有效性硬门 → 基线/难度校准（pilot）→ 大规模有效任务生成 → 长程 GRPO（反偏科）→ 全表面成对评测。GRPO 在有效任务上 demonstrably 工作（S1 Escalate +9.21pp CI [+3.29,+15.13]）。

**Confidence（全表面 well-rounded）**：~50%（方案原样）；驱动 auditable 风险（R1/R3）后 **~65–70% 是现实最优**（**不是** 81%——见 Defect 1 修正）。>80% 不属于 well-rounded，只属于窄 claim（S1 已是）。

---

## 1. 目标与 Acceptance（v4 修复 Defect 2）

Agent 任务空间 = 格子网格：`task_type(4) × 终局动作(Finish/Escalate/FWR) × 触发类型(几十种)`。

**well-rounded 泛化** = 模型在**所有格子**上变好，无偏科、无塌方。对照当前轮廓（C15：Escalate +20.6pp / FWR +12.5pp / Finish −1.6pp），well-rounded 要求 **Finish 也至少不跌、HV 不升、无任何格子塌方**。

**Acceptance（真·全表面 well-rounded，v4 修复）**——必须是**一个 superiority primary + 各层 non-inferiority**，避免重建旧契约的多重比较陷阱：

- **Primary（superiority）**：aggregate held-out strict success CI 下界 > 0 vs pre-RL SFT（family-clustered bootstrap）。
- **Terminal 层（NI，margin −2pp）**：3 个终局格各报 NI 于 −2pp，且 **≥2 个**终局格 CI 下界 > 0。
- **task_type 层（NI，margin −2pp）**：4 个 task_type 各报 NI 于 −2pp。
- **触发格（descriptive + 预指定塌方规则）**：非 gating；有 ≥8 任务且相对下降 >20% 且 CI 排除 0 的格 = 塌方（fail）。
- **HV** 绝对 ≤ 1%。
- **judge-audit clean**（R3 差分审计通过）。
- **禁止**：Escalate +15pp / FWR flat / 若干触发格回退 → 直接 FAIL（这是 v4 修掉的漏洞）。

---

## 2. 诊断（五个科学障碍，撑起 well-rounded 上限）

1. **广度受唯一有效任务数约束，不是 steps**（有效任务 ~200–400；500 steps on 300 任务 = 过拟合）。**泛化 ∝ 有效任务数。**
2. **小池长程 RL 失败方式已知**：terminal-prior 漂移（15 steps 已见）、entropy/diversity collapse、pass@k 退化。放开 steps 与 well-rounded 部分打架。
3. **R_disclosure（0.35）挂在从未审计过被 gaming 的 NLI+adjudicator judge 上**。
4. **frozen simulator 长程会 fit 其 quirks**，泛化主张继承其 fidelity。
5. **不可约**：单 domain、4 task_type、4B。最强诚实主张 = within-domain cross-family generalization（S1 已证明）。

---

## 3. 四个独立失败风险（v4 修复 Defect 1：分 auditable/empirical，恢复 ops，修正 81%）

**四项失败风险 × 执行风险（ops≈0.9）= 联合上限。** 关键修正：**R1/R3 是 auditable（可用门/盲评分驱动到 0.92–0.95）；R2/R4 是 empirical（只能缓解+检测到 ~0.85–0.88，不能预先验证到 95%）。**

| # | 风险 | 类型 | 单独成功率 | 压降动作 |
|---|---|---|---|---|
| R1 | 有效任务生成不可靠 | **auditable** | 0.85→**0.92–0.95** | 有效性硬门 + ghost CI 测试 + 大规模生成质量门 |
| R2 | 长训练下增益 skew 而非 broad | **empirical** | 0.80–0.85→**0.85–0.88** | 分层批保证每终局每步出现 + Finish anchor + 熵/背靠背监控（可检测，不可预证） |
| R3 | disclosure judge 被 gaming | **auditable** | 0.85→**0.92–0.95** | **差分审计**（重打分双臂 R_disclosure=1，验真实披露率是否同幅上升）+ 盲重评分 |
| R4 | frozen simulator 长程不 hold | **empirical** | 0.80–0.85→**0.85–0.88** | 退化策略扫描 + 与 Phase 4 acceptance 的分布一致性检查（可检测，不可预证） |

**联合（现实最优）**：`0.95(R1) × 0.88(R2) × 0.95(R3) × 0.88(R4) × 0.9(ops) ≈ 0.63–0.70`。**诚实取值 ~65–70%，不是 81%。** §0 已按此修正。

---

## 4. 执行方案（v4 修复 Defect 3 & 4）

**Step 1 — 任务有效性硬门（CPU, 1–2 wks）**
- 对每个 pool/panel 跑完整 invariants registry（含 entailment/observability）。
- 退休无效 instrument：24 bridge、72 hard_train_v2、42 pool_390。
- CI 测试：ghost impersonation 任务 fail-closed。
- 产出：有效任务清单 + 有效性 gate 工具。

**Step 2a — 基线重锚 & 难度校准 pilot（CPU + probe GPU, ~1 wk，v4 新增）**
- 在重生成的有效任务小网格上，用 **pre-RL SFT ckpt720**（judge parity on）跑 K8 probe。
- 产出 **per-cell 基线 + headroom 图**（哪些格 8/8 饱和、0/8 死区、2-6/8 可学）。
- **关键**：ghost 修好后，模型在 identity-FWR L1 已 ~85%（phase3 adversarial 85.7%）——无 headroom → 无 RL delta → 该格会在 well-rounded 上因非 RL 原因失败。**Step 2a 在盲目大规模生成前暴露这个。**
- 据此设 Step 2 的难度目标：在**存在 headroom 的难度**处生成。

**Step 2 — 大规模有效任务生成（CPU + sandbox + probe GPU, 3–5 wks）**
- 按 D2：RL 只消费 task 定义。生成 **1,500–2,500 有效任务**，覆盖 4×3×L1→L3 阶梯（难度=判别证据可达性，Note 031 C2 规则）。
- 分区：~1,200–1,800 train / ~300 dev / **500–600 final holdout（Defect 4：≥40 有效任务 / 被 gating 的 stratum）**。
- 每任务过有效性 gate + family-disjoint + 与 eval/holdout 隔离。
- **holdout power 预算（Defect 4）**：提前声明哪些 stratum gated、哪些 descriptive-only（基于 power）。避免重蹈 T4 26-task ±6.73pp 的 UNDERPOWERED 结局。

**Step 3 — 长程 GRPO（GPU，steps 随数据规模，反偏科）**
- **起点固定 = pre-RL SFT ckpt720（Defect 4 修正：绝不用 C15-FWRP2，它带 HV+1.70/format−1.56 损伤会污染双臂）。**
- K=8，**分层批保证每个终局动作每步都出现**（防 prior drift 的机制，不是事后门），Finish anchors 强制。
- 双轴 concentration cap（task_type×terminal、template prefix）。
- **反退化 instrument（Defect 4 修正）**：监控奖励 + **熵 + dev pass@8**（防 diversity/pass@k 坍缩），每 50 checkpoint / 每 100 dev-eval。
- **R3/R4 审计放在训练中 ≥2 个 checkpoint（Defect 4 修正）**，不是只在风险表里：
  - R3 差分审计：重打分双臂 R_disclosure=1 的 episode，验真实披露率是否同幅上升（hypothesis-template 测试不够）。
  - R4 退化策略扫描：查 simulator-exploiting 策略。
  - 任一失败 → 停止并如实记录。
- **hv2_delegate_authorization_absent 决策（Defect 4 修正，必须显式）**：0 训练、0 eval，"全表面"把它纳入 scope。它只能靠 SFT 教（而 SFT 正是两次 safety 回归的元凶）。**二选一**：(a) 用 replay + format anchor + booster-level NI self-check 教；(b) **声明移出 exit surface**（推荐，见 §7）。不能沉默。

**Step 4 — 全表面成对评测（GPU ~0.5 session）**
- 一次预指定 look 于 final holdout，不 re-cut。
- arm A = pre-RL SFT ckpt720，arm B = RL final；family-clustered CI。
- 报 aggregate + per-terminal + per-task_type + trigger 格（按 §1 Acceptance 判定）。
- **可选 arm C — rejection-sampling SFT 对照**：测"RL 是否真加了数据之外的东西"。

---

## 5. P4 收口 vs P5 开启

### P4 收口（口吻）
> "Phase 6 无净收益的成因是 (1) 结构无效任务主导测量面（Note 031），(2) booster 路径的安全/格式跷跷板（P4-T4）；而非 GRPO 算法失败或 4B 容量不足。GRPO 在有效任务上 demonstrably 工作（S1 Escalate +9.21pp）。"
- 正面结论照旧（S1 Escalate +9.21pp）。

### P5 开启
- 主线 = Step 1 → 2a → 2 → 3 → 4。
- **Step 1 是第一 milestone；Step 3 前需 Step 2/2a 达标。**
- Confidence：well-rounded ~50%（原样）/ ~65–70%（驱动 R1/R3 后）；~80%（仅需"某真实 RL-over-SFT 结果"，S1 已是）。

---

## 6. 给 Owner 的决策记录

1. 目标 = 全表面 well-rounded（task_type × 终局 × 触发）——已选定。
2. exit 契约可推倒重设；GRPO steps 无硬上限——已确认。
3. 诚实置信：well-rounded 原样 ~50%，驱动 auditable 风险后 ~65–70%；>80% 只属于窄 claim。
4. 四个独立风险 R1–R4 + ops 记录于 §3；R1/R3 auditable、R2/R4 empirical。
5. **hv2 格显式决策**：教（高成本+风险）还是移出 exit surface（推荐）。

---

## 7. 风险与诚实边界
- 55%/65-70% 是"所有格子同时达标"的**联合概率**，不是覆盖率（覆盖率是输入，须 100%）。
- **hv2_delegate 推荐移出 exit surface**：全新行为、0 训练、只能 SFT 教（正是两次回归元凶），纳入会显著拖低整体置信。
- 本方案 planning draft，不授权任何执行；commit/CUDA/训练/provider 均单独 gate。