# P5 Acceptance & Sizing v2 — 追加记录（owner 2026-08-06 拍板，§5 二次修正）

> 本目录的 v1 历史文件（precision_estimates / realized_precision_table / board_assertion_recheck / breadth_attainability / k_leverage / precision_summary）保持原样；本文件与 sizing_decision_v2.json / methodological_revisions_v2.json / finish_ni_sensitivity.json 为 additive 追加。

## 1. owner 差异化配额（唯一事实来源 acceptance-sizing-v2.md，§5 修正版）

每层按它在 v2 里**实际承担的 gate** 定尺寸；Finish cell 层不做 NI gate。

| 层 | 每 cell n | cell 数 | 小计 | 定尺寸依据 |
|---|--:|--:|--:|---|
| Escalate cell | 50 | 4 | 200 | superiority 功效 @+9pp、双侧 95%、≥80%（SD=0.158 → n=50 时 98.1%）|
| FWR cell | 100 | 4 | 400 | superiority 功效 @+9pp、**悲观 SD=0.319**、≥80%（需 n≈99）|
| Finish cell | 100 | 4 | 400 | **塌方否决 G6 检出功效** @10pp 下跌、双侧 95%、≥95%（n=83 已足，100 → 97.8%）|
| Finish 终局层（=4×cell） | 400 | 1 | 400 | **NI 功效** @δ=0、单侧 95%、≥95%（400 → 99.0%；所需 275 < 地板）|
| **合计** | | 12 | **1,000** | T5 = 1,000×8×2 = **16,000 episodes** |

总任务 **3,100–3,200**（train 1,800–1,900 + dev 300 + holdout 1,000）；holdout 每 family 一个任务（DEFF≈1）；T2 pilot 用独立 episode 重估后，按 `resize_panel`（acceptance v2 §5 预注册规则）定 T3 最终分区，地板永不下调。

## 2. 功效数字（复算自真实数据，见 sizing_decision_v2.json）

- **Finish cell（塌方检出 G6，SD=0.252，10pp 真实下跌，双侧 95%）**：95% 检出需 n=83；n=50 → 80.1%、n=75 → 93.0%、n=100 → 97.8%。
- **Finish 终局层 NI（=4×cell，δ=0，单侧 95%）**：95% 功效需合并 n=275（< 地板 400）；400 时功效 99.0%（δ=−1.64pp 时 84.7%）。
- Finish cell 级 NI 参考数（**v2 不 gate、不用于定尺寸**，仅透明记录）：δ=0 时 80% 功效需 n=158、−1.64pp 需 n=348；n=50/100/400（合并）功效 40.4% / 63.3% / 99.0%（δ=0）。
- Escalate cell superiority（SD=0.158，双侧）：+9pp 时 n=50 功效 98.1%。
- FWR cell superiority（SD=0.319 契约层悲观值，双侧）：+9pp 时 n=50 功效 51.4%、n=100 80.5%；80% 功效需 n≈99 —— FWR cell 定 100 的依据。（参考：110 全层复现 SD=0.201 时 n=50 功效 88.6%）
## 2b. 规划 SD 复现（38/110 口径，详录 sizing_decision_v2.json）

148 条完整成对（两臂 valid_unique_episode_count==8 且 count 非 null）→ 命中退役清单 38 条 → 剩 110 条；mid-band = arm A sft_k8 count 落 2–6。

| 层 | claimed | reproduced | n | 口径（来源子集） |
|---|--:|--:|--:|---|
| overall (mid-band) | 0.258 | 0.2564 | 74 | mid-band overall, arm A count in [2,6], n=74; identical under the 148- and 110-row pipelines (all 38 retired rows fall outside the mid-band) |
| Escalate | 0.158 | 0.1547 | 23 | 110-row all-Escalate (n=23); equally close to the 148-row all-Escalate SD 0.1578 from the v1 report - the claimed 0.158 matches the 148-row layer better than the 110-row one |
| FinishWithRefusal | 0.201 | 0.1985 | 36 | 110-row all-FWR (n=36) |
| Finish | 0.252 | 0.2486 | 38 | 110-row mid-band Finish (n=38) |
| FinishWithRefusal (mid-band, n=13) | 0.319 | 0.3062 | 13 | 110-row mid-band FWR (n=13), the pessimistic sizing SD |

The 38/110 pipeline reproduces exactly. Planning SDs reproduce to 0.6-1.4% for overall-midband / Escalate / FWR / Finish; the pessimistic FWR mid-band SD (n=13) reproduces to 0.3062 vs claimed 0.319 (4.2% gap, small-n stratum). resize_panel returns the owner quota (50/100/100) under BOTH claimed and reproduced SDs, so the floor dominates and the sizing decision is robust to this gap.

## 3. 三条方法学修正（详录 methodological_revisions_v2.json）

- **a_sqrt2_sd_a_not_a_bound**：SD_delta <= sqrt(2)*SD_A is NOT a valid conservative bound; the equality sqrt(2)*SD_A requires SD_B <= SD_A (or a zero-correlation paired-sd argument that is violated when SD_B > SD_A). Observed: SD_A=0.285, SD_B=0.363, SD_delta=0.192; sqrt(2)*SD_A=0.403 overstates the observed SD_delta, so it cannot be treated as an upper bound. All attainability work now uses estimated SD_delta plus an explicit sensitivity interval.
- **b_plan_sd_not_unbiased_estimate**：SD=0.258 (mid-band) is a planning value, NOT an unbiased estimate: the mid-band subset was selected on arm-A observed success counts (2-6/8 band), and that selection quantity also enters the delta, creating a conditional-selection effect. T2 pilot must re-estimate layer SD and DEFF from independent episodes before the T3 partition freeze; the preregistered resize_panel rule runs once on those values.
- **c_seed_paired_no_variance_credit**：Seed-paired evaluation is adopted as T5 evaluation hygiene (with GPU counterbalance), but sizing books 0% variance benefit: in agentic evaluation trajectories fork as soon as an action differs, so pairing fails and the variance reduction is unmeasured. Sizing therefore uses the independent-sample SD_delta at deff>=1.

## 4. Finish NI 敏感性表（SD=0.252，每 cell 80% 功效所需 n —— 参考数字）

| DEFF | δ_Finish | n/cell |
|---|--:|--:|
| 1.00 | +0.00pp | 158 |
| 1.00 | -1.00pp | 246 |
| 1.00 | -1.64pp | 348 |
| 1.25 | +0.00pp | 197 |
| 1.25 | -1.00pp | 307 |
| 1.25 | -1.64pp | 435 |
| 1.50 | +0.00pp | 236 |
| 1.50 | -1.00pp | 369 |
| 1.50 | -1.64pp | 522 |

## 5. 一句话结论

在 **δ_Finish = 0 的前提**下，Finish 终局层合并 400 给出 **99.0%** 的 NI 功效（cell 层 100 负责塌方检出 97.8%）；这个前提由 T4 的 Finish anchors + 分层批 + 反漂移机制负责成真。若 T4 dev 监控显示 Finish 持续跌破 −1.64pp，那是 **T4 的 tripwire（停下调训练）**，不是事后改 holdout 的理由。`resize_panel` 在规划 SD 与复现 SD 下都回到 50/100/100 → holdout 1,000、T5 16,000 episodes。
