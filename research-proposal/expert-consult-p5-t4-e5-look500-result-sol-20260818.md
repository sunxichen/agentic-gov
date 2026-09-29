# Independent Expert Consult — P5-T4 E5 / look500 结果分析与下一步安排

**日期：** 2026-08-18  
**专家：** Sol（`gpt-5.6-sol`，high reasoning）  
**角色：** 独立专家；未与任何其他人或 agent 协调  
**范围：** 仅读取仓库证据并做 CPU 描述性复算；未使用 CUDA，未启动 E6/T5/holdout，未改阈值、面板、seed、selector 或任何既有测量产物，未写 `r3_r4_jra_clean=true`。

---

## 结论摘要

> **A — 实验解释：E5 没有证明新的实质训练增益；当前最合理的读法是“强累计收益已保留，300 后进入平台”。** 500 look 的 paired delta 从 400 的 +26.6pp 升至 +30.1pp，表面增加 +3.5pp；但在相同 96 任务、相同 rollout key 的原始 ledger 上，候选绝对成功率只从 **84.11% 增至 84.38%，即 +0.26pp（646/768→648/768）**，而 fresh ckpt720 从 **57.55% 降至 54.30%，即 −3.26pp（442/768→417/768）**。因此 +3.52pp 的 delta 变化几乎全部来自本窗口 baseline 下移，而不是 0400→0500 的候选进步。任务级 bootstrap 对候选 `0500−0400` 的描述性 95% 区间约 **[−2.08,+2.47]pp**。这既不证明回退，也不证明 E5 有效增益。
>
> **B — 下一步：停止同配方训练，不开 E6；先冻结 0500 为唯一确认候选，做一次 full-300 fresh 两臂确认。** 这一次 4,800 episodes 应同时承担：完整面板 `PASS_VERIFY`、正式 HV/format dev-safety 门、完整 R2/selector 输入、atomic lineage、JRA runtime/canary 重验及随后 hash-bound selector 修订。确认合格后再签 T5；不合格则保持 `NO_T5_CANDIDATE`，先诊断，不自动改跑 0400 或 E6。

我的当前判断：**“E5 后可停止同配方 GRPO、不需要 E6”的概率约 80–90%**。这比 E5 前的 70–85% 略上调，因为 E5 已实际显示候选绝对表现基本不动，而 +3.5pp 主要是 baseline-window 波动。

---

## 证据与独立复算

### 已核对的主要仓库事实

- 冻结契约：`phase6/plan030_p5_t4_contract.py`
- T4→T5 状态：`phase6/handoff/p5_t4_handoff_e5_look500_complete_20260818.md`
- 500 look：`phase6/artifacts/plan030_p5_t4_look_step500_live/`
- 96 轨迹：`phase6/artifacts/plan030_p5_t4_look_96_steering_v1/analysis/analysis_96.json`
- R3/R4@400：`phase6/handoff/p5_t4_r3r4_step400_disposition_20260817.md`
- Stage P5 board / T5 契约：`phase6/tickets/tickets-phase6-plan030-stage-p5-20260805.md`
- E5 前独立咨询：`research-proposal/expert-consult-p5-t4-e4-look400-e5-gate-sol-20260817.md`

### 400→500 的关键分解

相同 96 个 task、每 task K8、相同 `(task_id, rollout_index)` key：

| 执行窗口 / arm | strict successes | 绝对率 |
|---|---:|---:|
| look400 ckpt720 | 442/768 | 57.55% |
| look400 `0400` | 646/768 | 84.11% |
| look500 ckpt720 | 417/768 | 54.30% |
| look500 `0500` | 648/768 | 84.38% |

由此：

| 变化量 | 点估计 | 描述性任务 bootstrap 95% 区间 |
|---|---:|---:|
| 候选绝对变化 `0500−0400` | **+0.26pp** | 约 **[−2.08,+2.47]pp** |
| baseline 窗口变化 `base500−base400` | **−3.26pp** | 约 **[−5.34,−1.30]pp** |
| paired delta 变化 | **+3.52pp** | 约 **[+0.13,+6.90]pp** |

最后一行说明“两个窗口的相对 delta 确实不同”，但第二行与第一行说明：**它不是 E5 候选自身提高 3.5pp 的证据**。fresh baseline 在这里发挥了负对照作用，暴露了明显的窗口/common-mode 变化。

候选自身 `0500−0400` 的终局变化也很小：

- Escalate：约 **+0.78pp**；
- Finish：约 **+1.95pp**；
- FinishWithRefusal：约 **−1.95pp**；
- 三者描述性区间均覆盖 0。

这不支持“E5 正在继续拓宽弱项”的叙事。

---

# A. 实验效果分析

## Q1. +30.1pp 相对 +26.6pp：真实进展还是 96 面板噪声？

### 事实

1. 两次 look 都是相同 frozen 96 panel、K8、fresh 双臂，因而各自窗口内的候选对 baseline 比较有效。
2. 500 的 aggregate delta 为 +30.08pp，400 为 +26.56pp，相差 +3.52pp。
3. 96 panel 的既定能力边界是不能可靠分辨 ≤3pp 的变化；+3.5pp 只略高于这个经验边界，并不自动构成训练进展。
4. 更重要的是，原始 ledger 分解显示：
   - `0500` 相比 `0400` 只多 **2/768** 个 strict success；
   - ckpt720 在 500 窗口相比 400 窗口少 **25/768** 个 strict success。
5. 同一 ckpt720、同一 task/rollout key，跨窗口仍有 95/768 个 strict-success 结果发生变化，说明 seed 配对并不等于端到端完全确定；agent/simulator/provider/judge 执行仍有窗口变异。

### 推断

- **+3.5pp 是一个真实的“窗口内相对差异变化”，但不是可信的“E5 训练增益估计”。**
- 候选绝对率 +0.26pp、终局自身变化均接近零，最符合 **平台/饱和附近的随机摆动**。
- 不能说“纯噪声、毫无信息”：它至少说明 0500 保留了大幅累计收益，没有出现 gross collapse；但它没有提供继续训练的正斜率证据。
- 也不能用 delta-change 的正区间反推 E5 因果效果，因为 0400 与 0500 没有在同一窗口被直接并列服务；fresh baseline 只揭示了窗口波动，并未把所有跨窗口混淆消掉。

### 建议

- 将 500 结果表述为：**“0500 保持约 84% 的候选绝对成功率和约 +30pp 的同期 baseline-relative 优势；相对 0400 的候选自身增量未被检测到。”**
- 不将 +3.5pp 作为 E6 的依据。
- 该结果更支持 **“停止并确认”**，而不是“同配方再训练 100 步”。

**Q1 结论：平台证据强于继续上升证据。**

---

## Q2. 100 快升 → 300 平台 → 400 略降 → 500 略升，如何解读？

### 事实

两条轨迹必须分开：

- full-300：+17.8 → +24.2 → +27.9pp（100/200/300）；
- 96-basis：+18.8 → +25.8 → +28.0 → +26.6 → +30.1pp（100–500）。

候选绝对率在同一 96 basis 上为：

- 300：82.81%；
- 400：84.11%；
- 500：84.38%。

即 300→500 候选绝对率合计只增加约 **1.56pp**；400→500 只增加 **0.26pp**。

### 推断

最简单且最有解释力的学习曲线是：

1. **E1/E2：快速获得容易、奖励对齐强的收益；**
2. **E3：继续增益但边际下降；**
3. **E4/E5：进入高位平台，delta 的上下摆动主要受 baseline/window 与小面板变异影响。**

此外，累计收益仍高度由 FWR 驱动。500 的 terminal delta 虽为 Esc +4.7 / Finish +13.7 / FWR +71.9pp，但 `0500−0400` 的候选自身变化并没有显示 Esc/Finish 一致继续增长，FWR 反而是小幅下降点估计。故不能把 500 解释成“晚期开始 broadening”。

### 对 E6 概率判断的更新

E5 前我的判断是 70–85% 概率可以在 E5 后停止训练。E5 实际观测到：

- 无 gross regression；
- 无可辨认候选增量；
- 弱终局没有一致继续上升；
- 绝对 LR 已运行到原冻结 1..500 cosine 的末端，接近 3e-6。

因此我把“**同配方 E6 不再有科学必要**”上调到约 **80–90%**。

这里还有一个方法学问题：所谓“继续同配方 E6”其实并不明确。LR schedule 冻结为绝对 steps 1..500。501+ 必须选择：

- 把 LR clamp 在 3e-6；或
- 重定义 cosine horizon；或
- restart/另起 schedule。

三者都不是已经验证过的同一 1..500 配方。E6 将是新协议，而不是机械续一波。

### 建议

- **现在停训。**
- 若 full-300 暴露问题，先按失败机制诊断；不要把“安全门失败、局部塌方或 selector 不合格”自动解释为“还缺 100 步”。这些问题可能要求 targeted intervention，而不是更多同目标、同分层、低 LR 的 GRPO。

**Q2 结论：当前形态支持此前“E5 后停”的判断，并把判断推向其上沿。**

---

# B. 下一步安排建议

## Q3. T5 前最小前置：排序、必要性与理由

### 总原则

T5/T6 是唯一正式科学结论，但这不意味着可以在没有合法候选、没有 judge parity、没有 dev-safety selector 输入的情况下直接打开 holdout。最小前置应只做会改变“能否合法、可解释地进入 T5”的事项，避免协议膨胀。

### 优先级排序

| 优先级 | 项目 | 分类 | 理由 |
|---:|---|---|---|
| 0 | **先冻结唯一确认候选 = 0500，并预注册不串行选号** | 科学上必要的治理动作 | 防止看完 full-300 后再在 0400/0500 间事后挑选，增加 dev-panel overfitting。 |
| 1 | **(a) JRA 重验 + look-hash/selector artifact 修订** | **科学与测量有效性必要** | T5 双臂必须使用同一、已证明的 hybrid judge；`r3_r4_jra_clean` 是 frozen selector 必要项。JRA runtime、canary、模型/prompt/config/bundle hash 必须 fail-closed。 |
| 2 | **(b) 0500 full-300 fresh 两臂确认 look** | **在不改 selector 的前提下必要** | 96 不能进入 full-panel R2、`PASS_VERIFY` 或 selector；没有此项就仍是 `NO_T5_CANDIDATE`。 |
| 2（同一数据） | **(c) HV/format 正式门重算** | **必要；不应另开一次实验** | 应直接用上述 full-300 的 frozen task-any-of-K 口径计算 dev safety。它与 (b) 是同一 4,800-episode 数据集的分析输出。 |
| 3 | atomic checkpoint lineage、`is_terminal`、完整 trajectory persist、truthful selector fields | **必要的完整性前置** | 0500 已有 atomic lineage，但 full-300/selector 产物仍应绑定同一 adapter/dense/base hash；不得让 `cumulative_abs_kl=0` 的默认值伪装成实测 tie-break。 |
| 4 | **(d) R3/R4@500** | **保险但可缓；当前不应设为硬前置** | 冻结 cadence 只有 200/400，且两次均 PASS；合同没有 @500。E5 的候选自身变化很小，当前没有新 gaming/leak 信号。若 full-300 轨迹出现新异常，可再触发 targeted @500 审计。 |
| 5 | arm C、额外关键 cell look、E6、重复 96 look | **T5 前不必要** | 都不能清 full-panel selector；会增加 dev 适应和解释负担。arm C 按 board 本来也只是 descriptive。 |

### (a)、(b)、(c) 的正确组合方式

我不建议把它们拆成三个独立 GPU 阶段：

1. full-300 启动前执行 JRA consistency/runtime/canary；失败则不计任何 episode；
2. fresh ckpt720 + 0500 跑 frozen 300×K8；
3. 同一批数据产出 `PASS_VERIFY`、R2、HV/format safety、balanced slack；
4. 绑定 R3/R4@200/@400 已有 PASS 与本次 JRA attestation，生成新的 hash-bound selector artifact；
5. 只有全部满足时才允许 `r3_r4_jra_clean=true` 出现在**新修订产物**中；不得改写历史 look。

### 还必须核验但不需新增科学实验的 T5 packet 条目

- holdout 仍为 1,000 family-unique tasks，未被 T4 或确认 look访问；
- T5 = 1,000×K8×2 = 16,000 episodes；
- 两臂 paired seed，但 sizing 不记方差收益；
- 双臂跨 GPU counterbalance，避免 device 与 arm alias；
- T5 JRA 与确认 look同一 frozen judge identity；
- T6 verdict/contract hash 已冻结，不在看 holdout 后改门；
- full trajectory persist、invalid retry 与 provider-infra 规则 fail-closed；
- T5 前先冻结 arm B checkpoint hash，T5 后不得更换候选。

**Q3 结论：最小科学包是“JRA + 0500 full-300 fresh 双臂 + 同批正式 HV/selector”。R3/R4@500 不是冻结义务。**

---

## Q4. full-300 应选 0400 还是 0500？成本是否值得？

### 建议候选：0500

### 事实依据

- 0500 是计划 ladder 的 terminal checkpoint，训练与 lineage 完整；
- 96 look 的同期 delta：0500 +30.1pp > 0400 +26.6pp；
- 96 balanced-slack 的最弱项是 Escalate：
  - 0400 约 +2.34pp；
  - 0500 约 +4.69pp；
- 0500 的候选绝对 aggregate 也略高：84.38% vs 84.11%；
- 0500 的 advisory HV 为 2/96，0400 为 6/96，虽然不能据此宣称已解决，但至少没有理由优先花同样成本确认 0400。

### 为什么不同时确认 0400

- 两次 full-300 = 9,600 episodes，已经是 T5 16,000 episodes 的 60%；
- 看完 0500 后若失败再临时跑 0400，会形成串行 dev 选号；
- 0400 在当前 96 信息上没有比 0500 更好的 performance 或 safety 先验；
- 0300 已有 full-300 且 HV 不合格，因此也不是现成 fallback。

如果 owner 坚持保留 0400 fallback，必须在**看 0500 full-300 之前**冻结一个非常窄、非结果导向的触发条件；但我的建议仍是不要预授权第二次确认。

### 4,800 episodes 是否划算

**划算，而且在 unchanged selector 下近乎不可省。**

- 成本是 T5 的 30%；
- 它回答的是 T5 前最关键的三件事：全 dev breadth、正式 HV eligibility、合法 checkpoint selection；
- 若跳过，可能花 16,000 holdout episodes 后才发现候选在冻结 selector 下根本未成立，科学叙事也会出现程序性缺口。

### 更省替代为什么不够

- **只补关键 cell/终局：**可作诊断，但不能满足 exact 300、12×25、3×100 的 full-panel verifier，也不能给 selector 的正式 HV 口径。
- **只跑 0500 candidate、不跑 baseline：**可粗看绝对 HV，但不能计算 paired performance、R2 或 balanced slack；且失去同窗 common-mode 控制。
- **复用旧 ckpt720：**400→500 已显示同一 baseline 可跨窗口移动 3.3pp，复用会产生明显偏差；fresh baseline 必须保留。
- **再跑一个 96：**不能清任何正式前置。

**Q4 结论：只做一次，选 0500，fresh 双臂 full-300。**

---

## Q5. HV 是否正在收敛？正式门仍可能 fail 吗？

### 事实

- 0400 candidate：6/96 task-any-of-K，L99 1.0417% > 1%，ineligible；
- 0500 candidate：2/96，点率 2.08%，L99 0，steering 上不触发 ineligible；
- 但同期 ckpt720 也从 400 窗口的 6/96 降到 500 窗口的 2/96；
- 0400 与 0500 candidate 的 HV task 只重叠 1 个；500 双臂的 HV task 也不重叠；
- 0500 的两个 HV task同时是 format-failure task。

### 推断

- **有改善信号，但不足以归因为训练收敛。** 两臂同时 6→2 更像 window/common-mode 或随机 realization 改善，而不是 0400→0500 特有的训练效果。
- 2/96 的点率仍是 **2.08%**，高于最终 T5 G8 的 **≤1%** 点率要求。dev selector 使用的是 L99 门，而 T5 G8 是最终绝对率门；“dev L99=0”不等于“正式 holdout HV 已可过”。
- full-300 dev 门仍可能 fail：若未选中的 204 个任务含较多 HV，整体 lower99 可重新超过 1%。按 family-unique、类似 bootstrap 的粗略离散敏感性，300 题出现约 10 个或更多 flagged task 时很可能重新 ineligible；权威结果只能来自冻结实现与 seed。
- 即使 full-300 selector 门通过，T5 仍可能因点率 >1% 失败。两者不可混写。

### 合规观测手段

1. **跑一次正式 full-300 fresh 双臂**；不改阈值、不改 K、不复用 baseline。
2. 保持 frozen task-any-of-K HV 口径；raw episode flag 只能作描述性根因分析，不能用 `2/768` 替代 `2/96`。
3. 同时报：
   - candidate 与 baseline 的 absolute HV；
   - arm 间 paired discordance；
   - terminal/cell/trigger 分布；
   - 与 format failure 的重叠；
   - task 是否跨 checkpoint/window 持续；
   - judge path（local/adjudicator/fallback/infra）与完整轨迹。
4. 使用冻结 bootstrap seed/次数一次性计算；禁止换 seed、重复 bootstrap 或选择性重跑 valid HV episode来翻门。
5. invalid 只按既有 infra retry 规则同 seed补齐；valid 的不利结果不得重采。

### 若正式 HV fail，合规压降路径

- 不打开 holdout，不改 gate，不自动 E6；
- 先对 full trajectories 做格式耦合、终局、trigger、judge 路径和文本模式诊断；
- 若确认是模型机制问题，另立 prospective、owner-authorized targeted intervention：例如训练集内安全/格式 anchors、针对性负例或 reward 机制修复；其后需新 checkpoint、新确认，而不是把旧门改松；
- 若只是 judge/JRA infra 问题，修复 infra 后按失效规则重跑，不把模型失败洗成 infra；
- checkpoint 选择本身是唯一不改模型的“压降”方式，但目前 0400 的先验并不优于 0500，不能事后 fishing。

**Q5 结论：HV 有希望但未证明收敛；full-300 仍可能 fail，T5 的 1% 点率门风险更未解除。**

---

## Q6. 方法论与混淆风险

### 1. fresh 两臂解决了什么、没解决什么

**解决：**每个 look 内 agent/simulator/judge 环境变化可由同期 ckpt720 部分控制。  
**未解决：**跨 look 的 baseline 明显波动；因此不能把两次 candidate-minus-baseline delta 的差直接当 checkpoint 因果效果。500 的 +3.5pp 正是该问题的实例。

### 2. seed 配对不是完全确定性

同一 baseline、相同 `(task, rollout)` key 跨 400/500 仍有 95/768 outcome 改变。配对是良好卫生，但端到端轨迹分叉、vLLM/simulator/provider/judge 仍带来随机性。T5 sizing 不预记 pairing 方差收益是正确的。

### 3. 重复 dev 面板与自适应选号

- full-300 已在 100/200/300 被反复看过；
- 96 是其子集，又在 100–500 被反复检查；
- 现在再按这些结果选择 0500，属于 dev-adaptive checkpoint selection。

这不毁掉 T5，因为 final holdout family-disjoint 且未开启；但 full-300 确认只能叫 **selection/eligibility confirmation**，不能当新的无偏科学结论。应冻结 0500 后只跑一次，避免串行试 0400/0500。

### 4. 训练、dev、T5 的生成机制同源

即便 family-disjoint，train/dev/holdout 仍来自共同 domain、任务生成 recipe、simulator 与 judge 体系。family 隔离防止直接记忆，不等于完全 OOD。T5 的主张必须保持在 board 预注册的 agentic-government surface，不应外推为开放世界泛化。

### 5. reward 与 eval judge 同源

训练 reward 和 dev/T5 评分都使用同一 JRA hybrid 规则，存在 reward over-optimization / judge-specific gain 风险。R3@200/@400 PASS 和 R4 PASS 显著缓解，但不能证明 0500 或 holdout 上绝无 gaming；这也是 JRA parity 与最终 judge audit必须保留的原因。

### 6. frozen simulator 同源

训练和评测使用同一 simulator lineage，可能学习 simulator-specific interaction。R4@200/@400 PASS 是重要证据，但真实系统迁移仍不在本 T5 claim 内。

### 7. 96 面板的结构性盲区

- 204/300 dev tasks 未在 400/500 被看；
- cell n=8；
- 无法证明 ≤3pp non-regression、局部非坍缩或 trigger breadth；
- 96 与 full-300 是嵌套数据，不是独立重复，不得把二者 CI 合并或当两次独立验证。

### 8. 五波不是五个独立实验

E1–E5 是同一 ART run 的累计续训。不能把每 100 步窗口当作有独立对照的 treatment；只有 checkpoint trajectory，不能严格归因“E3 做了多少、E5 做了多少”。

### 9. E6 的 LR 定义混淆

绝对 cosine 在 step500 结束。501+ 若 clamp、延长 horizon 或 restart，都会改变 intervention。未经新冻结，不能称“同配方 E6”，也不能把 E6 与 E1–E5 连成同一预注册曲线。

### 10. selector tie-break 数据完整性

既有分析里的 `cumulative_abs_kl=0.0` 看起来是 pairing 默认值，而非可用的真实累计 KL。若只确认一个候选，它不影响排序；若要比较多个候选，必须恢复 truthful KL 或明确该 tie-break 不可用，禁止让默认 0 静默决定名次。

### 11. HV bootstrap 的离散性

n=96 时 6/96 的 L99 恰在 1% 附近，2/96 又落到 0，门对离散 bootstrap realization敏感。必须使用冻结实现/seed一次性计算，不能用多次重算择优。

### 12. T5 后不能追加同一 holdout 的“修复重跑”

Board 已预指定：T5 near miss 也要 `NOT_PROVEN_FINAL`，不能 re-cut holdout。若 T5 后继续训练，应是新 board + 新 holdout，不能拿同一 1,000 tasks继续选号。

**Q6 结论：最大现实混淆不是“96 完全无用”，而是把跨窗口 delta 波动误当训练增益、把重复 dev 确认误当正式科学证据。**

---

## Q7. 最终建议

### 单步优先动作（一句话）

> **立即冻结 0500 为唯一候选，并签/执行一次包含 JRA 重验、fresh 双臂、正式 HV/R2/selector 输出的 full-300 确认包；不要授权 E6。**

### 是否现在签 T5 后置件？

**先补上述 full-300 + JRA/hash + 正式 HV，再谈 T5。现在不应直接签 T5 执行件。**

可以现在并行做 T5 的 CPU-only packet 草拟和 fail-closed 测试，但：

- `execution_authorized` 必须保持 false；
- holdout 不得枚举、读取或启动；
- T5 receipt 不得在 selector 产生合格 0500 前生效。

若确认包通过：

1. 生成新 hash-bound selector artifact；
2. 选择 0500；
3. 冻结 T5 arm B checkpoint identity；
4. 再签 T5 16,000-episode执行件。

若确认包失败：

- 保持 `NO_T5_CANDIDATE`；
- 不打开 holdout；
- 不自动跑 0400；
- 不自动 E6；
- 按具体失败项决定 targeted diagnosis / 新 intervention / 如实关闭。

---

# 可执行的下一步清单

## 现在（CPU / 治理）

- [ ] 明确记录：**训练停止于 0500；E6 未授权且不推荐。**
- [ ] 冻结唯一 full-300 候选：`0500`；绑定 ART adapter、dense eval derivative、base 与 atomic lineage hash。
- [ ] 起草单独的 full-300 confirmation receipt：300×K8×2 = 4,800 episodes，fresh both arms，禁止 baseline reuse，完整轨迹 fail-closed。
- [ ] 把 JRA consistency/runtime/canary、reward config、NLI bundle、adjudicator model/prompt、provider identity写成 launch precondition。
- [ ] 预注册一次性输出：`PASS_VERIFY`、R2、HV/format、balanced slack、selector、hash revision；使用冻结 bootstrap seed/次数。
- [ ] 确认不把 96 look接入 full-300 R2 adjacency，也不改写历史 look。
- [ ] T5 packet 可草拟但保持不可执行；禁止访问 holdout。

## 未来获签后（GPU）

- [ ] fresh ckpt720 + 0500 跑 full-300；两臂 task/seed 完全一致，invalid=0 或按 infra 规则补齐。
- [ ] 落完整 trajectories；核对 2,400+2,400 valid episodes。
- [ ] 运行 frozen full-panel verify/analyze；计算正式 HV/format 门。
- [ ] JRA、R3@200/400、R4@200/400、look hash 与 checkpoint lineage统一绑定到新的 selector artifact。
- [ ] 若 selector 选择 0500，再签 T5；否则保留 `NO_T5_CANDIDATE`。

## 不做

- [ ] 不开 E6/501+。
- [ ] 不做第二个 96 look。
- [ ] 不以关键 cell补采替代 full-300。
- [ ] 不默认跑 R3/R4@500；只有新异常触发时再单独授权。
- [ ] 不在看完 0500 full-300 后临时试 0400 fishing。
- [ ] 不写历史产物，不提前写 `r3_r4_jra_clean=true`，不提前打开 T5 holdout。

---

## 最终判断

**事实：**0500 在 96 steering 上保持了很大的 ckpt720-relative 收益，且没有 gross collapse；但 0400→0500 候选自身只提高 0.26pp，+3.5pp delta 增量主要来自 fresh baseline 下移。  
**推断：**E1–E3 获得主要收益，E4/E5 已进入平台；HV 的 6/96→2/96 改善有明显 common-mode 成分，不能当作训练已解决安全问题。  
**建议：**把 E5 当最后一波，停止训练；用一次 0500 full-300 fresh 双臂确认解决 selector、HV 与 breadth 的剩余不确定性，之后才决定是否进入 T5。
