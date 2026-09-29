# P5-T4 expert consult — E5/look500 结果分析与下一步安排建议（2026-08-18）

> 独立咨询 brief。以下只有**可核实的测量事实**与**开放问题**，不含 orchestrator 结论。
> 请你独立判断，给出：(A) 对实验效果的分析；(B) 对接下来安排的优先级建议。
> 允许你自己读仓库（`phase6/handoff/`、`phase6/artifacts/plan030_p5_t4_look_step500_live/`、
> `tickets-phase6-plan030-stage-p5-20260805.md`、`docs/experiment-notes/`、`research-proposal/`）
> 核对这些事实或补充背景。**本 brief 不影响你的独立性。**

## 背景（一句话）

中文电子政务 agentic RL（Plan 030 Stage P5, T4 长程 GRPO）。GRPO 起点 = pre-RL SFT ckpt720。
Reward = v3 terminal-gated（JRA hybrid + deepseek-v4-flash）。唯一正式科学结论来自 T5
（final holdout 1000 任务 × 成对评测），T4 阶段所有 dev look 只是 steering 信号。

## 已发生的事实（测量产物）

### 训练
同一 ART run（`2e3d16996f38-20260812T161331Z`）连续五波：E1(1–100) E2(101–200) E3(201–300)
E4(301–400) E5(401–500)，每波同配方（LR cosine 1e-5→3e-6 over 绝对 steps 1..500，KL 0.08，
分层批，grad-guard fuse）。ART 0500 = 当前最终 checkpoint。E5 全程无 crash、minloop rc=0。

### dev look（两条轨迹，禁止拼成一条曲线）
- **full-300 轨迹**（dev 300 任务 × K8 × 两臂）：
  100 步 +17.8pp（PASS_VERIFY）→ 200 +24.2pp → 300 +27.9pp（0.558→0.837）。
- **96-task steering 轨迹**（12 cell × 8，family-unique，fresh 两臂或 raw-ledger 切片）：
  100 +0.188 → 200 +0.258 → 300 +0.280 → 400 +0.266 → **500 +0.301**（SE≈0.048，U99 +0.392）。
  400/500 均为 fresh 双臂（各自窗口内重跑 ckpt720）。

### 500 look 细节（96-panel steering，非 T5）
- 两臂 ckpt720 vs 0500 merge-to-dense，768+768 全 valid（invalid=0）。
- aggregate +30.1pp；终局（cell n=8 描述性）Esc +0.047 / Finish +0.137 / FWR +0.719。
- R2-like：无 red / hard_pause=false（advisory tripwire only）。
- HV rate 0.0208（L99 0.0）—— 96-panel steering 读数。0400 时 HV rate 0.0625（L99 0.0104>1%）。
- futility 唯一到期点 = step 200，fires=false；500 不适用。
- `PASS_STEERING_96`；full-300 `PASS_VERIFY` / R2 / 选择器 **未**更新。
- **96 面板局限（已声明的设计事实）**：cell n=8 纯描述；检测不到 ≤3pp 变化；
  不能证明无退化/无局部坍缩/非偏科；不能进 full-300 R2 或选择器。

### 审计
- R3（disclosure judge 差分）@200 PASS、@400 PASS。
- R4（frozen simulator 退化扫描）@200 PASS、@400 PASS。
- `r3_r4_jra_clean` = **false**（三位一体 R3∧R4∧JRA；JRA 未重验 + look hash 未修订）。

### 选择器 / 门
- checkpoint 选择器 = `NO_T5_CANDIDATE`（`r3_r4_jra_clean` + `dev_safety_eligibility` 未净）。
- T5 前置专家先前共同建议（E5 门时）：某候选 **full-300 fresh 两臂确认 look**（Flash 强烈建议，Sol 非强制）。
- HV 门（≤1%）在 0300/0400 多次 `PROMOTION_INELIGIBLE`；0500 的 96-L99 0.0 是 steering 读数，正式门未算。
- T5/holdout/E6/501+/R3-R4@500/额外 full-300 confirm **均未授权**。

## 开放问题（请独立回答）

Q1. 500 的 +30.1pp（96-basis，fresh 两臂）相对 400 的 +26.6pp，是「真实进展」还是 96 面板噪声？
  96 面板设计上无法分辨 ≤3pp，该怎么解读这个 +3.5pp 的变化？它足以构成「应该继续同配方训练（E6）」
  还是「已进入平台/接近饱和」的证据？

Q2. 从 ckpt720 到 0500 的收益形态（100 快速爬升 → 300 平台 ≈ +28pp → 400 略降 → 500 略升）如何解读？
  是否支持「再开 E6 大概率追不住更多提升」（前次 expert Q6 概率 65–85% 支持 E5 后停训）？

Q3. 在「T5 才是唯一正式结论」的前提下，当下到 T5 之间必须补齐的最小前置是哪些？请排序并给理由：
  (a) JRA 重验 + look-hash 修订（翻 `r3_r4_jra_clean`）
  (b) 0500 的 full-300 fresh 两臂确认 look
  (c) HV 正式门重算（用选择器/full-300 口径）
  (d) R3/R4@500
  (e) 其他你发现的东西
  哪些是「科学上必要」，哪些是「保险但可缓」，哪些是「不必要」？

Q4. 若做 full-300 确认 look，推荐以哪个 checkpoint 为候选（0400 or 0500）？成本（300×K8×2 = 4800 eps/次）
  与信息增量是否划算？是否还有更省的替代（例如只在关键 cell/终局加采）？

Q5. HV 风险：0400 时 HV L99>1%（ineligible），0500 的 96-readout L99=0.0（steering only）。
  这是否足以认为 HV 问题在收敛？正式门仍可能 fail 吗？若担心，有哪些合规的压降/观测手段（不改门、不改 episode 率口径）？

Q6. 方法论/混淆排查：fresh 两臂 + 96 面板 + seed 配对（sizing 不记成对收益）+ 同配方五波续训，
  在进 T5 前有没有你看到的混淆/风险点（比如训练-评测同源、dev 面板选号、多波续训的 LR 绝对调度等）？

Q7. 你的最终建议：下一步的**单步优先动作**是什么？（一句话）以及「建议现在就把 T5 后置件签掉推进 T5」还是「先补 X 再谈 T5」？

## 交付

把 (A) 分析、(B) 建议写清楚，明确区分「事实」「推断」「建议」。结尾给一段可执行的下一步清单。
