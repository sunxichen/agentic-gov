# P5-T2 功效/精度可达性核算（realized precision）

数据源：`phase6/artifacts/sr6_c15_rek8_cuda_execution_evidence/c15rek8_0724_102800/classification_report.json`（sha256 6c5f24ab1e7cee60…），采样声明 `C15_INDEPENDENT_K8_ROUTING_SAMPLE_NOT_SEED_PAIRED_NOT_REPLAY_EQUIVALENT`。158 条候选中 148 条为两臂完整 K=8 成对；10 条 arm-B 仅 7 个有效 episode（count=null）已排除，见 §6 保留。

## 1. 经验估计（148 条完整成对，K=8）

| 层 | n | 观测 Δ(pp) | SD_A | SD_B | SD_Δ 观测 | √2·SD_A 上界 |
|---|--:|--:|--:|--:|--:|--:|
| 总体 | 148 | +4.81 | 0.2847 | 0.3630 | 0.1920 | 0.4026 |
| Escalate | 37 | +12.84 | 0.3041 | 0.4100 | 0.1578 | 0.4301 |
| FinishWithRefusal | 60 | +3.12 | 0.2042 | 0.2799 | 0.1558 | 0.2888 |
| Finish | 51 | +0.98 | 0.2459 | 0.3103 | 0.2320 | 0.3477 |

方差分解（Δ 的方差 = 任务间异质性 + 两臂二项采样噪声）：总体 between=29% / within=71%；Escalate 层 between 估计为负（截断为 0，纯采样噪声口径）；Finish 层 between=23%。观测 SD_Δ=0.192 显著低于 √2·SD_A 上界 0.403 —— 两臂成功率强正相关（共享任务难度），即便独立采样，Δ 的方差也远小于两臂方差之和。

## 2. realized precision 表（总体观测 SD_Δ vs √2·SD_A bound）

| n | h(观测 SD_Δ) pp | h(√2·SD_A) pp |
|---|--:|--:|
| 15 | 9.71 | 20.38 |
| 20 | 8.41 | 17.65 |
| 45 | 5.61 | 11.76 |
| 50 | 5.32 | 11.16 |
| 100 | 3.76 | 7.89 |
| 200 | 2.66 | 5.58 |
| 300 | 2.17 | 4.56 |
| 600 | 1.54 | 3.22 |

## 3. board 断言复核

1. **NI margin −5pp**：`HOLDS_DIRECTIONALLY`。观测口径下 −2pp 在 n=40 需 +3.95pp、n=300 需 +0.17pp 点估计（board 声称 +3.4/+1.4）；−5pp 在 n=45–50 只需 +0.61/+0.32pp。方向成立且更强，但 board 引用的 +1.4~+3.4pp 数值内部不自洽。

2. **n≥45–50 → h≈4.6–4.9pp**：`DOES_NOT_HOLD_AS_STATED`。观测 SD_Δ=0.192 下 n=45→5.61pp、n=50→5.32pp；board 的 4.6–4.9pp 隐含 SD_Δ≈0.157–0.177（比观测低 8–18%）。若按 board 自己的 power 公式（√2·SD_A=0.403 bound），n=50 的 h=11.16pp，−5pp NI 需 +6.16pp 点估计 —— 「≈0.0pp 才是真 NI」在 bound 口径下不成立。观测口径下需 n≥57/cell 才让 −5pp NI 在零提升时可过。

3. **广度条款（8 个 Escalate/FWR cell 各清 +5pp）**：`HOLDS`。n=50 下 superiority 下界>0 需点估计：总体 SD 口径 +5.32pp、Escalate 层 +4.37pp、FWR 层 +4.32pp；均显著低于已观测效应（held-out Escalate +9.21pp、train Escalate +20.6pp、train FWR +12.5pp）。算术上现实，cell 级样本量与聚类设计效应是主要保留。

## 4. K 杠杆与成本

| 选项 | n/cell | K | h(pp) | episodes/cell | episodes/12 cell |
|---|--:|--:|--:|--:|--:|
| 50 tasks x K=8 | 50 | 8 | 5.32 | 800 | 9600 |
| 50 tasks x K=16 | 50 | 16 | 4.27 | 1600 | 19200 |
| 100 tasks x K=8 | 100 | 8 | 3.76 | 1600 | 19200 |
| 45 tasks x K=8 (board floor) | 45 | 8 | 5.61 | 720 | 8640 |

同成本（1600 episodes/cell）下 100×K8 的 h=3.76pp < 50×K16 的 h=4.27pp：总体方差混合下**加任务数优于加 K**（每 episode 的精度收益更高）。

## 5. 保留与不确定性

1. **非 seed-paired**：采样声明为独立采样（非配对/非 replay 等价），观测 SD_Δ 逼近零相关上界的方向，但仍低于 √2·SD_A bound，因为任务难度在两臂间共享。
2. **family 聚类不可识别**：158 条记录无 family 字段；task_id 前缀剥离仅得 58 个粗略分组（均值大小 ~2.7），非正式 family，不能作为正式 design-effect 计算输入。正式判定用 family-clustered bootstrap → 有效样本量 < 任务数，上表是乐观下界。
3. **分层样本量小**：Escalate 层 n=37、cell 级仅 4–32，分层 SD 估计不稳（Escalate 层 between 方差为负即证据）。
4. **cell 级观测样本**：Escalate 37 / FWR 60 / Finish 51 —— 本报告数据不是 final holdout，只是 sr6 面板 158 条；board 的 n=45–50/cell 是规划值。
5. K 杠杆表基于总体方差分解（between/within），分层口径下 Escalate/FWR 的 within 占比更高，加 K 的相对收益略大，但加 n 仍不劣。

## 6. 文件

本目录：`precision_estimates.json`、`realized_precision_table.json`、`board_assertion_recheck.json`、`breadth_attainability.json`、`k_leverage.json`、`manifest.json`（self-hash 单层，无时间戳/绝对路径/活体 digest）。
