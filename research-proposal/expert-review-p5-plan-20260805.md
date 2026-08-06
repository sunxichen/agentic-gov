# Expert 终审：P5 全表面 Well-Rounded 方案 v3（Claude Fable-5, high effort）— 2026-08-05

> 来源：herdr pane `wK:p1X`（claude session `461bdcb4-...`），完整记录由 owner 提供。
> 状态：**骨架 sound，修 4 个 defect 后 ship it**。v4 已修（见 `phase6-exit-and-good-model-strategic-plan-20260805.md`）。

## Verdict

> "The skeleton is sound. Ship it after fixing four defects — one of which is in the owner decision record and would mislead the decision if left. Steps 1→2→3→4 are the right order and the right diagnosis (breadth bounded by valid task count, not steps). The diagnosis is faithful to the raw artifacts. But the plan as written has a gap between its stated goal and its acceptance criteria, and it is missing a calibration step the project has already been burned by."

## Defect 1（top）—— §3/§7 的"压降到 95% → 联合 81%"会误导 owner

- 分解应为 **5 个因子，不是 4 个**：执行/ops ≈ 0.9 被方案丢了。`0.95⁴ × 0.9 = 0.73`，不是 0.81。
- **R2/R4 不是 process risks，不能被预先驱动到 95%**：
  - R1（有效生成）/ R3（judge gaming）是 **auditable** → 门 + 盲重打分可到 **0.92–0.95**；
  - R2（长训练 skew）/ R4（simulator fidelity）是 **empirical** → 只能缓解+检测到 **~0.85–0.88**，不能预证到 95%。
- 统一"→95%"是误导：**现实最优 ~65–70%，不是 81%**。§6.3 说 55% 而 §3/§7 暗示 81%，owner 会读更高的那个。
- **Fix**：分 auditable / empirical 两栏，恢复 ops 因子，现实最优 ~65–70%。

## Defect 2 —— Acceptance 标准没有实现"full-surface well-rounded"

- §1 把表面对成 task_type(4)×terminal(3)×trigger(几十)，却只 gate：aggregate CI>0、Finish CI>−2pp、HV≤1%、"no stratum collapse"、judge clean。
- **Escalate 和 FWR 层只是"报自己的 CI"——reported，不是 gated**。task_type 和 trigger 格**没有任何判据**。"塌方"未定义。
- **"Escalate +15pp / FWR flat / 三个 trigger 格回退" 会通过**——正是 owner 拒绝的偏科结果。
- **Fix（具体）**：
  - primary = aggregate CI 下界 > 0；
  - 3 个终局层 NI 于 −2pp，且 ≥2 个终局下界 > 0；
  - 4 个 task_type NI 于 −2pp；
  - trigger 格 descriptive + 预指定塌方规则（相对下降 >20% 且 CI 排除 0，n≥8 任务）；
  - 用 **non-inferiority + 一个 superiority primary**，否则重建旧契约的多重比较陷阱。

## Defect 3 —— 大规模生成前没有基线重锚 / 难度校准

- Step 2 承诺 3–5 周 1,500–2,500 任务带"L1→L3 难度阶梯"，但**难度 = 策略 pass 率，在有效任务上未测**。你会盲目大规模生成、事后发现格是 8/8 或 0/8。
- **具体陷阱**：ghost 修好后，模型在 identity-FWR L1 已 ~85%（phase3 adversarial = 85.7%）。**无 headroom → 无 RL delta** → 该格因非 RL 原因在 well-rounded 上失败。
- **Fix**：插入 **Step 2a（cheap, ~1 wk）**：pilot 小网格 → pre-RL SFT 上 K8 probe（judge parity on）→ per-cell 基线 + headroom 图 → 在存在 headroom 的难度处设质量生成目标。也给了早期廉价 abort。

## Defect 4 —— 没有 holdout power 预算；Step 4 承诺了给不出 power 的 verdict

- Step 4 承诺 per-terminal/per-task_type CI，却没分配 holdout。T4 的 26-task 面板给 ±6.73pp 半宽和两个 UNDERPOWERED_FOR_BLOCKING——正是失败模式。12 格 at n=30 给 ±10–15pp/格。
- **Fix**：显式分配（~300 dev / 500–600 final holdout，被 gating 的 stratum ≥40 有效任务），并**提前声明哪些 stratum gated 哪些 descriptive-only**（基于 power）。在生成前定，不是生成后。

## 两个更小的操作顺序缺口

1. **起点 checkpoint 未钉**：必须是 **pre-RL SFT ckpt720**，不是 C15-FWRP2（后者带 HV+1.70/format−1.56 损伤会污染双臂）。
2. **hv2_delegate_authorization_absent 未决**：0 训练、0 eval，"全表面"把它纳入 scope。它只能靠 SFT 教（正是两次 safety 回归的元凶）。**必须显式决策**：教（replay + format anchors + booster-level NI self-check）还是**声明移出 exit surface**。沉默会在最后变成 surprise。
3. **R3/R4 审计放训练中 ≥2 checkpoint**，不是只在风险表。
   - R3 的真实测试是 **差分审计**：重打分双臂 R_disclosure=1，验真实披露率是否同幅上升——hypothesis-template 测试不够。
   - R4：退化策略扫描 + 与 Phase 4 acceptance 的分布一致性检查。
   - 加 **entropy + dev pass@8** 为 Step 3 具名 artifact（§2.1 诊断了坍缩，Step 3 却没 instrument 它）。

## Answers

1. **Sequence**：sound，插入 1 → 2a(pilot/calibrate) → 2 → 3 → 4。
2. **R1–R4**：识别正确、选择得当、R1 是最高杠杆。Mitigation：R1/R2 充分；R3 偏薄（需差分审计，非模板测试）；R4 含糊（"长程稳定性测试"需定义：退化策略分布一致性 vs Phase 4 acceptance）。
3. **Missing**：Step 2a；holdout power 预算；hv2 决策；审计进时间线；entropy/pass@k 作交付物。
4. **Acceptance**：否——它们实现的是"non-decline"，不是 full-surface well-rounded。**最可能产生假 PASS 的 defect**。board 派生前必先修。
5. **Confidence**：~50% 照字面写；驱动 auditable 风险后现实最优 **~65–70%**，不是 §3/§7 的 81%。

> 方案对大问题诚实、因果故事正确。**在 owner 把它读成目标前修 acceptance 和 81% 这行**——它会改变决策。