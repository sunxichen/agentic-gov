# Independent Expert Consult — P5-T4 E5 / step-500 96-steering look 结果分析与下一步（2026-08-18）

**Role:** independent expert, sole author of this consult. No coordination.
**Brief:** `phase6/handoff/p5_t4_expert_consult_20260818.md`
**Scope:** repo evidence review + CPU-only recomputation over committed raw ledgers. No CUDA, no
launch, no training, no holdout access, no threshold/panel/seed/selector mutation, no
`r3_r4_jra_clean=true` write, no commit/push.

**Sources verified (all cross-checked against committed artifacts):**
`phase6/artifacts/plan030_p5_t4_look_step500_live/*`（analysis.json `96f7d31b…`、STATUS.md、
raw_episodes 两臂 768+768）、`plan030_p5_t4_look_96_steering_v1/analysis/analysis_96.json`
（`1f4fbcf1…`，100–500）、`plan030_p5_t4_look_step{100,200,300}_live/analysis/analysis.json`
（full-300）、`handoff/p5_t4_handoff_e5_look500_complete_20260818.md`、
`handoff/p5_t4_decision_e4e5_look_96task_20260817.md`、`handoff/p5_t4_w22_e5_review.md`、
`plan030_p5_t4_contract.py`、`plan030_p5_jra_spec`（p5_t3b_jra_spec.md）、
`tickets/tickets-phase6-plan030-stage-p5-20260805.md`、以及前序专家 consult（96 面板切换、
e4-look400-e5-gate flash/sol、baseline-arm-cost）。

---

## Executive verdict box

> **Q1 — 500 的 +30.1pp 相对 400 的 +26.6pp 不是「真实进展」：近乎全部是基线回落的算术效应，候选绝对率基本未动。** 同一冻结 96 面板上，candidate 绝对率 400→500 只升 **+0.26pp**（0.8411→0.8438，≈ 0.06 SE），而 fresh ckpt720 基线在同一窗口回落 **−3.26pp**（0.5755→0.5430）。delta +3.5pp ≈ 0.53 个独立 look 的 SE（且同面板跨 look 相关性使有效 SE 更小），在 96 检测力之内不可分辨。这条 +3.5pp 不构成「继续同配方训练 E6」的证据；它与候选率自 ~step300 以来 +1.6pp 的平直（0.828→0.844）合在一起，是**平台/接近饱和**的证据，方向与前一 consult Q6 的模态预期一致。
> **Q2 — 收益形态 100 快速爬升 → 300 平台 ≈ +28pp → 400/500 波动，读作「饱和」，支持 E5 后停训。** 候选绝对率的边际增量单调萎缩：+5.60 → +2.73 → +1.30 → **+0.26pp**/100 步。delta 序列的 400/500 摆动全部由同一面板上 fresh 基线窗口噪声（0.543–0.576）解释，候选绝对是最干净的读数，它在 300→500 之间的累计移动仅 +1.6pp。另有一个结构性事实：LR cosine 是绝对步 1..500 的调度，**501+ 没有冻结的 LR 定义**——「E6 = 再跑一波同样配方」在食谱意义上并不成立。
> **Q3 — 到 T5 的最小前置，按我的排序：**(b) 对短名单候选（0500）跑 **full-300 fresh 两臂确认 look**（科学上必要、证据生成器、解锁 HV 正式门+选择器）；(a) JRA 重验 + look-hash 修订（科学上必要、纯 CPU、可与 (b) 并行，翻 `r3_r4_jra_clean` 必需）；(c) HV 正式门重算**随 (b) 自动发生，不是独立步骤**；(d) R3/R4@500（**保险但可缓**——冻结 cadence 只有 (200,400)，均已 PASS，且 0400 的 gaming 趋势是下降的）；(e) 我另外发现：候选短名单决策必须先于 (b) 花 GPU；per-window judge/adjudicator canary（防跨窗口漂移）；HV-format 完美共线性的机制诊断（可能把「HV 是瓶颈」重构成「HV ⊂ format 子集」）。
> **Q4 — 若做 full-300 确认，候选 = 0500**（终局 checkpoint、96 读数最高、与 500 look 的 HV/口径对齐；0400 与之统计不可分，边际成本零差异）。4800 eps 值不值：值。它是 202 天来**唯一**能恢复 full-300 R2/选择器语义、跑正式 HV 门、并检查 96 面板视野外的 204 个 dev 任务的测量。更省的替代只在「别再跑 3 个候选」层面成立（只跑一个）；K<8、切片面板、复用基线都不能解除选择器的 full-300 输入形状，不合法。
> **Q5 — HV 不能视为已收敛。** 500 的 96-L99=0.0 是小样本/窄面板读数：点率 2/96 = 2.08% 仍是 1% 正式 bound 的 ~2 倍；且同一窗口**基线臂也是 2/96、两臂 100% 与 format 共线**。正式 full-300 门自 0200 起从未清过；按当前点率外推 n=300，约在 **k≈7–8 个 flagged task 处跨越 1% L99，属刀刃态**——正式门仍可能 fail。合规观测/压降手段都在不改门、不改 episode 率口径内：跑 full-300 确认本身、CPU 上做 HV⊂format 分解、加 judge canary；**不要**为此开额外 96 look 窗口。
> **Q6 — 主要混淆/风险点：** 同一 96 面板被 5 个 look 反复审视（多重比较+面板认知盲区）；fresh 基线窗口噪声（±3.3pp）在 delta 里被 1:1 放大——跨窗口只读 candidate 绝对；judge/adjudicator 跨窗口漂移（JRA 未逐窗重验）；绝对 LR 尾部使 E4/E5 天然「平」；96 面板曾在 step300 巧合复现 full-300 aggregate 但不可外推；selector 的 balanced-slack 对 32-task terminal 切片极敏感；CLs/KL 遥测未进 look 产物（`cumulative_abs_kl=0.0` 是 pairing 默认）。
> **Q7 — 单步优先动作**（一句话）：**先补 (a)+(b) 再谈 T5——现在是 CPU 上做 JRA 重验 + look-hash 修订 + 定 0500 为唯一候选，下一个 GPU 窗口对 0500 跑 full-300 fresh 两臂确认 look，用其结果做正式 HV 门 + 选择器，之后才谈签 T5；建议现在不签 T5/holdout 授权。**

---

# A 部分 — 实验效果分析

## A0. 已核实的事实基线（只列可验证数字）

**full-300 轨迹（原样，勿与 96 拼接）：**
100 +17.83pp（base 0.568→cand 0.747，U99 +22.2）→ 200 +24.21pp（U99 +29.8）→
300 +27.92pp（base 0.558→cand 0.837，U99 +33.4）。R2 无 red、consecutive 0、无 hard_pause；
futility 唯一到点 200，applies=true / fires=false。

**96-basis steering 轨迹（同一冻结 96 面板 × K8，两臂各自窗口 fresh；禁止与上面拼接）：**

| step | p_base | p_cand | Δ | SE | U99 | Esc Δ | Finish Δ | FWR Δ | HV(task-any8) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | 0.5573 | 0.7448 | +18.75 | 0.0351 | +26.0 | +5.1 | +0.8 | +50.4 | 12/96 |
| 200 | 0.5430 | 0.8008 | +25.78 | 0.0469 | +34.8 | +1.2 | +9.4 | +66.8 | 14/96 |
| 300 | 0.5482 | 0.8281 | +27.99 | 0.0472 | +36.8 | +4.3 | +12.5 | +67.2 | 5/96 |
| 400 | 0.5755 | 0.8411 | +26.56 | 0.0459 | +35.3 | +2.3 | +9.0 | +68.4 | 6/96 |
| 500 | 0.5430 | 0.8438 | +30.08 | 0.0478 | +39.2 | +4.7 | +13.7 | +71.9 | 2/96 |

（500 末三列与 96-series/STATUS 逐字一致；我另对 raw ledger 直接读了 500 的 HV/format 构成。）

我额外计算/核实的派生量：
- **400→500 delta 变化分解**：Δ +3.52pp = candidate +0.26pp −（baseline −3.26pp）。即 +3.52 中
  +3.26 是基线回落，+0.26 才是候选「进步」。
- **候选绝对边际**（同面板最干净读数）：+5.60 → +2.73 → +1.30 → **+0.26** pp/100 步，单调衰减。
- **500 窗口 HV/format 构成**（raw ledger，两臂）：
  - 0500：hv 2 条、format 2 条，**全同一两 task**，全部 `strict_success=false`，HV∩format 共线 2/2。
  - ckpt720（同窗口 fresh）：同样 hv 2 条、format 2 条，同样共线 2/2，且 flagged task 与 0500 不同。
- **500 终局**（cell n=8 描述性）：Esc +4.7 / Finish +13.7 / FWR +71.9；无 red、hard_pause=false；
  aggregate U99 +39.2 远在 R2 red 界（U99 < −5pp）之上。
- **操作事实**：E5 401–500 同 run 续训、rc=0、无 139；0500 merge-to-dense；500 look 两臂 fresh
  768+768 valid=0 invalid；`atomic_hash_bound=true`；`r3_r4_jra_clean=false`；选择器
  `NO_T5_CANDIDATE`；主机已关机；T5/holdout/E6/R3-R4@500/full-300 confirm 均未签。

## A1. Q1 — +30.1 相对 +26.6「真实进展」还是 96 面板噪声？

**事实：** 两个数与面板无关的确定性成分是——候选绝对率 400→500 变动 +0.26pp，基线绝对率 −3.26pp。
**推断：** 这不是「真实进展」，也不是单纯「噪声」；它是一个被**基线窗口噪声**解释的算术移动。delta
+3.52pp 相对独立-look 的 SE（√(0.046²+0.048²)≈6.6pp）只有 ≈0.53 SE；同一面板 task 级 Δ 跨 look
高度相关（前序 consult 实测 ρ≈0.85），有效 SE 更小，+3.5pp 仍不显著。96 面板设计上就不能分辨 ≤3pp
（aggregate 功效 ~43%、terminal 18–31%），所以「+3.5pp 变化」本身正是这个面板会产生的典型读出：
**它无法证明进步，也无法证明回归**。唯一稳定的结论来自候选绝对——0.844 与 0.841 统计不可分，且自
300 起就停在 ~0.84。
**建议：** 把这个 +3.5pp 记为「基线效应 + 平直候选」：**不是 E6 的证据，是平台证据**。「应该继续同配方
训练」需要候选绝对出现可检测上行；而现在每 100 步候选边际已衰减到 +0.3pp。若把它当「再开 E6 的理由」，
方向反了——它是「别再开」的理由。

## A2. Q2 — 收益形态如何解读？是否支持「E5 后停训」？

**事实：** 候选绝对边际单调衰减（A0）；delta 序列 300 后呈 27.99 → 26.56 → 30.08 的平台±摆动，全部可
由 fresh 基线窗口噪声解释（400 窗口基线 0.5755 是 5 个窗口的最高值，500 回到 0.5430）。
**推断：**
1. 标准饱和形态：E1才是主要增益源，300 已达平直。用「candidate 绝对」度量，300→500 累计仅 +1.6pp。
2. **结构性停训论据（我新增，前序 consult 未强调）**：LR 是绝对步 1..500 的 cosine（1e-5→3e-6）。
   E5 在 3.7e-6→3.0e-6 的低 LR 尾端只换来 +0.26pp——训练已走到调度末尾。**501+ 没有冻结的 LR 定义**，
   「E6 = 原样续训」在食谱意义上不成立：要么把 LR 压到 3e-6 以下（无先例、需新决策），要么重开一个
   cosine（需 owner 决定）。这本身就构成强停训理由。
3. 对前一 consult Q6 的校准：我当时给 65–85%（flash 系 65–80%、sol 系 70–85%）P(E5 后不再需要 E6)。
   现在 500 的实际读数（候选平直、HV 未清、无 gross 回归）落在该区间的**模态路径**上；我更新为
   **75–90%**。残余 10–25% 的尾部主要是「full-300 确认发现 96 视野外的 whole-dev 退化」或「HV 正式门
   仍 fail 让 owner 想再多训」——但这两者都不是「再开一波同样同配方 GRPO」能可靠修复的（HV 已证明对
   泛化 GRPO 不敏感，见 A5）。
**建议：** 支持 E5 后停训，进入 stop-and-confirm。不再续 E6；E6 的预算转给 full-300 确认 + JRA/选择器
这一真正的 T5 杠杆。

## A3. Q3 — 到 T5 之间必须补齐的最小前置（排序 + 必要/保险/不必要）

按「证据-生成价值 × 解锁后向依赖 × 成本」排序：

| 排序 | 项 | 类别 | 理由（一句话） |
|---|---|---|---|
| 1 | (b) **0500 full-300 fresh 两臂确认 look** | **科学上必要** | 自 step300 以来 full-300 表面零输入；它是唯一能恢复 full-300 R2/选择器语义、跑正式 HV 门、检查 96 视野外 204 个 dev 任务的测量（Q4）。 |
| 2 | (a) **JRA 重验 + look-hash 修订**（翻 `r3_r4_jra_clean`） | **科学上必要（过程）** | 选择器四位一体要求 `r3_r4_jra_clean`；R3/R4 PASS 不等于翻位（receipt 明确）。纯 CPU、GPL 0，可立即并行做。 |
| 3 | (c) **HV 正式门重算**（选择器/full-300 口径） | **必要但随 (b) 发生** | 它是 (b) 的派生读数，不是独立步骤；在 (b) 之前重算没有合法输入（无 full-300 look）。 |
| 4 | (d) **R3/R4@500** | **保险但可缓** | 冻结 cadence=(200,400)，均已 PASS；0400 的 R3 gaming 12→4 是下降趋势、R4 opening-leak 0。若 (b) 显示实质劣化再跑；轨迹已在 host 持久化，抽 192 行成本低。 |
| 5 | (e) **候选短名单决策**（先于 (b)） | 必要的前置 | 决定「只确认 0500」还是「比选」，否则 (b) 的 4800 eps 花在错误候选上是浪费。 |
| 6 | (e) **judge/adjudicator canary 逐窗**（最好并入 (a)） | 保险 | 跨窗口 dev delta 的核心隐形混淆（A6）。8–10 条 canary 轨迹 + JRA 断言即可 bound。 |
| 7 | (e) **HV⊂format 机制诊断**（CPU） | 保险但高杠杆 | 两臂 HV 与 format 100% 共线（A5）；先弄清 HV 是不是 format 失败子集，再定它是不是 T5 的 make-or-break。 |
| 8 | **不必要/红线外** | — | 再开额外 96 look 窗口只为压 HV/delta 精度（正式门仍要 full-300，钱只花一次）；K<8 面板；复用历史基线；任何 THRESHOLD/panel/seed/selector 修改。 |

**我的明确标签：** 科学上必要 = (b)、(a)（以及内嵌于 (b) 的 (c)）；保险但可缓 = (d)、(e-judge canary)、
(e-HV 诊断)；**不必要** = (e-额外 96 look)、(e-改门)。这不是「先 JRA 还是先 full-300」的二选一：
(a) 是 CPU 免费件、(b) 是 GPU 唯一重头，二者应并行排布，先做哪个都行，但**都不能不做**才能进 T5。

## A4. Q4 — full-300 确认看哪个 checkpoint？成本 vs 信息增量？更省的替代？

**候选：0500。** 理由：
1. 它是终局 checkpoint 与 500 look 的测量对象——500 的 HV 读数（2/96）与它对齐，400 的 HV 读数属于
   0400；跑 0400 的确认无法解释「0500 的 HV 是否过门」。
2. 0400 与 0500 在同一 96 面板统计不可分（cand 0.841 vs 0.844），但 0500 是自然终点；若 0500 确认失败，
   再跑 0400 的边际成本只是又一次 4800 eps——所以先跑 0500 是占优策略。
3. 选择确认 look 应「看短名单再看确认可选的哪个」，不能「因为 0400 在某个 96 读数好看」而跳过 0500。

**成本 vs 信息增量：** full-300 × K8 × 两臂 = 4800 eps/次 ≈ 30 分钟级 GPU + DeepSeek adjudicator 费用
（为 400 已跑满的旧 4800 full look 的中央估值 ≈¥11–17）。对照 T5（1000×8×2 = 16,000 eps）、E6（6400
train + 另一次 look），4800 eps 是**即将做的所有测量里最便宜、解锁能力最直接**的一项。它一次性给出：
（i）真正可进选择器的 full-300 结果；（ii）正式 HV/format 门（Q5 的唯一合法裁决面）；（iii）对 204 个
96 面板未选 dev 任务的 whole-dev 坍缩检查；（iv）balanced-slack（selector 的 lexicographic 主导项）。
**建议：值——这是当下单点信息增量最高的一笔支出。**

**更省的替代（我的诚实评估）：**
- **只确认一个候选（0500），不做 0300/0400/0500 三连**——这是主要「省」。三连会花 3×4800 eps 而信息
  高度冗余（三者同面板不可分）。
- **关键 cell/terminal 加采（partial）**：能改善某个 cell 的 n=8 描述精度（比如 Escalate 或 HV 敏感层），
  但**不能**解除选择器的 full-300 输入形状（`require_full_panel=True` 拒 <300），也不能检查 204 个未选
  task。它回答的是「某个 cell 是否坍缩」的诊断问题，不是「能否提名进 T5」的资格问题。**定位为：(b) 之后
  若 owner 还想追某个 amber cell 的补充诊断**，不作为 (b) 的替代。
- **K 缩减、面板切片、基线复用**：全部破坏 estimand/安全门/禁用规则——不合法。
- **结论**：4800 eps 的 full-300 确认是「省不下、也值得花」的那一项。

## A5. Q5 — HV：是否收敛？正式门仍可能 fail 吗？合规观测/压降手段？

**事实（我直接从 raw ledger 验的）：**
- 96-basis 候选 HV（task-any-of-8，同一固定面板）：12 → 14 → 5 → 6 → **2**（/96）。
- 500 窗口：**两臂都恰好 2/96**；两臂 HV 与 format 共线 2/2、全部 `strict_success=false`；0500 的
  flagged task 与 ckpt720 的不重合（换了一批 task）。
- 正式 full-300 记录：HV rate/L99 100=0.14/0.093、200=0.14/0.096、300=0.05/**0.0229**——**从未清过
  1% L99 bound**。
- 400 时 flash 已验：6/6 候选 HV 都与 format 共线、都在不成功 episode 上。

**推断：**
1. 固定面板上 14 → 5 → 6 → 2 是**真实的下行趋势**（同一批 task，非抽样混淆），但：
2. **HV 与 format 近乎完美共线**（两臂、两个窗口都是）→ HV 率大量被 format 失败率牵着走；「HV 下降」
   很大程度是「format 失败下降」的投影，不是独立有害行为被压制的证据。
3. 500 的 **L99=0.0 是小样本产物，不等价于收敛**：点率 2.08% 仍是 1% bound 的 ~2 倍；96 面板上 0/96 或
   1/96 事件才能得到 L99=0.0 的错觉，可 2~6 个事件都在二项噪声内。
4. **正式门仍可能 fail，且是刀刃态**：按当前点率（~2%）外推到 full-300 的 n=300，期望 ≈6 个 flagged
   task；用 Jeffreys 后验算 1% L99 界，**k≈7 事件时 L99≈0.88%（勉强清）、k≈8 时 ≈1.08%（fail）**。
   因 2/96 的 95% 区间粗算涵盖 k=8+ 完全可能（且 family-cluster bootstrap 比二项更保守一点），
   **正式门是一个掷币——倾向于清，但绝不保证**。注意 300 的 full-300 记录（15/300 → L99 2.29%）说明
   这个面板在全量下更严。
5. 结论：**不能宣称 HV 收敛**。「HV 名义点在下降、两臂对称、共线 format」是事实；「HV 问题解决、正式门可以跳过」不成立。

**合规的观测/压降手段（不改门、不改 episode 率口径）：**
1. **跑 full-300 确认看正式门**（合法且唯一裁决面）——这是 Q5 的一号手段。
2. **CPU 分解诊断**：把 300 个 dev task 的 HV 事件按「是否 format-fail」「是否 strict-success」分层，
   输出 HV⊂format 的隶属度与跨 checkpoint 的迁移矩阵；再查 HV 判定规则是否**只会在 format 失败路径上
   触发**（若是，HV 门实质上是在测一个 format 子集——这对 owner 理解「为什么 HV 老不过」极有价值，
   但仍不改门）。
3. **逐窗 judge canary**：排除「HV 事件是 adjudicator 窗口漂移造成」的解释。
4. **不建新观测量**：不要为 HV 开额外 96 look 窗口；不要用 500 的 96-L99=0.0 当正式门 pass；不要 waive。

## A6. Q6 — 进 T5 前的方法论/混淆排查

**训练-评测同源 / 面板选号：**
- 96 面板是前瞻性、identity-only、family-unique 冻结（seed 20260609），未读 outcome——**干净**。
- 但同一 96 面板被 5 个 look 反复审视：多重比较 + 面板越来越「熟」。它曾在 step300 巧合复现 full-300
  aggregate（+27.995 vs +27.917）——**一个检查点的巧合，不可外推为代表性**；不得据此把 96 当 full-300。
- 96 面板对 204 个未选 dev task 永久盲区（cell 内 3/25 影响时 8-task 面板 ~30% 全漏示意）——这正是
  full-300 确认必须存在的原因。

**测量层面的混淆（按重要性）：**
1. **fresh 基线窗口噪声**：同一 ckpt720、同一冻结 task/seed、只是不同窗口，p_base 在 0.543–0.576（±3.3pp）
   之间跳。它在 delta 里 1:1 放大、且与候选移动可反号（Q1 就是实例）。→ 跨窗口只读 candidate 绝对；
   delta 只用于同窗口的 candidate-vs-baseline。
2. **judge/adjudicator 跨窗口漂移**：5 个 look 窗口横跨 8-18，adjudicator = deepseek-v4-flash 未逐窗
   re-attest（JRA 未重验）。若判定行为漂移，**所有跨窗口 delta 共线受染**。这是唯一无法从本地 artifact
   排除的隐形混淆 → 强烈建议 canary（A3 第 6 项）。
3. **同面板跨 look 相关**：task 级 Δ 在重复面板上高度相关（ρ≈0.85），「5 点轨迹」的有效独立信息远小于
   5 次独立 look；不要把 96 序列当 5 个独立点做趋势显著性。
4. **绝对 LR 尾部**：E4/E5 在 3.7e-6→3.0e-6 学习，平台读出一部分就是低 LR 的机械结果——不全是「真的
   到顶」。这不改变停训建议（E6 无 LR 定义），但应把话术写成「调度尾端+边际衰减」，而不是纯「模型到顶」。
5. **KL/熵遥测缺失**：look 行的 `cumulative_abs_kl=0.0` 是 pairing 默认，不是真 0；selector 的
   `lower_abs_kl` tiebreak 在这些产物里是 inert 的。若把「KL 平」写进叙事会错。
6. **balanced-slack 对面板敏感**：96 面板在 step300 时 balanced-slack 比 full-300 低 1.83pp；96 结果
   绝不能混进 full-300 selector 排名（receipt/consult 已声明，我复核同意）。
7. **sizing 不记成对收益 + seed 配对**：这是 T5 的既定卫生（配对 seed 只用于 hygiene、sizing 按 0% 方差
   记账）。对今天无影响，但提示：T5 的 1000×8×2 双臂配对也带同一个 fresh-baseline 窗口噪声（±3pp 级），
   T5 判定的 CI 必须按「candidate 绝对移动 + 配对 seed 的相关性」设计，不要把 dev delta 的 SE 直接搬到
   holdout 功率上。
8. **多波续训的 resume 保真**：5 波连续 resume 的同源/状态/调取已由 receipt+preflight 管理，本次未见违例；
   唯一 reminder——E5 的低 LR 尾端意味着「最后 100 步」对结果的贡献本身极小，选 checkpoint 时不必相信
   0400/0500 之间的 96 差异有意义。

**其它：** R3/R4@500 尚未做（adequ 保留，见 A3）；`r3_r4_jra_clean=false` 是过程态不是科学 FAIL；
主机已关机是操作事实，不是科学信号。

---

# B 部分 — 下一步安排建议

## B1. Q7 单步优先动作（一句话）

> **先补 (a)+(b) 再谈 T5：现在是纯 CPU 上定 0500 为唯一候选并做 JRA 重验 + look-hash 修订（翻
> `r3_r4_jra_clean`），下一个 GPU 窗口对 0500 跑 full-300 fresh 两臂确认 look（4800 eps），用其结果
> 算正式 HV 门 + 选择器，之后才谈签 T5——现在不签 T5/holdout 授权。**

理由（为什么不是「现在签 T5」）：
1. 今天签 T5 在**程序上空洞**：冻结选择器对无 full-300 look（300 之后）、HV 未清、`r3_r4_jra_clean`
   未净的状态必然输出 `NO_T5_CANDIDATE`；把 96 steering 赢家直接送 T5 违反选择器契约。
2. T5 是 16,000 eps 的正式判决；用 4800 eps 先在 full-300 表面把「提名谁」钉死，是整条决策链上性价比
   最高的一步，且与主机下一次开机天然合并（同一个窗口）。
3. 0500 的 96 读数（候选平直 + HV 未清 + 无 gross red）已经足以做「停训」决定（不需要任何新证据）；
   而「能不能进 T5」必须要 full-300 的证据。两个决定解耦：停训现在就能定，T5 提名等确认。

## B2. 可执行下一步清单（按序）

**立即（CPU、零 GPU、可与一切并行）：**
1. 定候选：**0500 为唯一 full-300 确认对象**；书面记录 0400 与 0500 统计不可分、确认只跑 0500。
2. 做 (a)：JRA 运行时重验（含 canary fixture 断言）+ look-hash 修订（把 100–500 look 分析/收据的
   judge/JRA 字段 re-bound），产出可翻 `r3_r4_jra_clean` 的收据。
3. 做 (e-HV 诊断，CPU)：300 dev task 的 HV×format×strict 四分表 + HV 判定规则机制检查；归档。
4. 起草 0500 full-300 确认 look 的 receipt/launcher（照 4800 旧 full look 模板 + fresh 两臂 + K8 +
   full-trajectory persist + `atomic_hash_bound`），待 owner 签。
5. 明确不授权清单：E6/501+、T5/holdout、自动 R3/R4@500、改任何冻结阈值/面板/seed/selector。

**下个 GPU 窗口（owner 签 confirm 收据后一次性）：**
6. 开机 → 验 ART 0500 + lineage → 跑 **0500 full-300 fresh 两臂确认 look（4800 eps）**。
7. （可选并行，低成本）R3/R4@500：从持久化 500 轨迹抽 192 行跑 blinded 审计——若 6 显示实质劣化则必须，
   否则按 A3 判定为保险项。
8. 分析 + 形式化：full-300 `PASS_VERIFY`/R2、**正式 HV/format 门（Q5 裁决面）**、选择器 lexicographic
   排序（balanced-slack 首位）。此时再看是否出现 eligible candidate；若无 → 如实报 `NO_T5_CANDIDATE`。

**T5 决策（第 8 步之后，单独签约）：**
9. 有了干净 full-300 提名 + `r3_r4_jra_clean=true` + HV 过门才签 T5；近 miss 按 board 预定以
   `NOT_PROVEN_FINAL` 关闭，不 re-cut holdout。

## B3. 一句话给 owner

> 500 看下来：**候选在 ~0.84 平台（400→500 只 +0.26pp，+3.5pp delta 是基线回落造的），HV 名义在降但
> 正式门仍未清且与 format 共线，整段轨迹呈现标准饱和——停训、别开 E6；把下一笔 4800 eps 花在 0500 的
> full-300 确认 + JRA/选择器上，那才是此刻通往 T5 的唯一合法桥梁。**

---

*End of consult. 事实/推断/建议已在文中显式区分；无 CUDA、无 launch、无 holdout/training、无
`r3_r4_jra_clean=true` 写入、无 commit/push。T5/T6 仍是唯一正式科学结论。*
