# P5-T4 决策记录 — E4 / E5 look 切换为 96-task stratified steering 面板（2026-08-17）

> 类型：**前瞻性测量协议修订**（非 frozen 程序的静默实现优化）。
> 决策人：Owner（经两轮 independent expert consult）。
> 生效：**E4 (step-400) look 起即切换**——E4 training 已完成（`git 4465452 E4 train_completed at 0400`）、step-400 look 已授权但尚未执行（`git 4ed4078 authorize step-400 look; wait for next power-on`）。本次 E4 look 按本决策执行。
> 状态：已记录；派发 P5-Orchestrator 落地。

## 决策内容

把 **E4 (400) 与 E5 (500) 的 look 从 full-300 × K8 改为 96-task stratified × K8 steering look**：

- 面板 = 复用现有 R3/R4 `phase6.plan030_p5_t4_r3r4_packet.build_panel(seed_root=20260609)` 的 96 个 task（12 cell × 8，**family-unique 96 个**，identity-only selection，不读任何 outcome）。
- **K=8 保留**；**两臂都 fresh**（ckpt720 + candidate，同窗口）——**基线复用被禁止**（baseline-reuse consult 仍 binding）。
- 每臂 96 × 8 = **768** 有效 episodes；每次 look 4800 → **1536** live episodes（−68%）。
- **100/200/300 不重跑**：用现有 raw ledgers（已核，96 面板 task 在每臂都齐 8 条有效）**纯 CPU 切片**到同一 96 面板，产出**另开的 96-basis 轨迹**；full-300 原文件/分析保持不可变。
- **R3/R4@400 骑 96 look**：从完整持久化的 K8 轨迹里抽那 192 条（每 task 1 rollout/臂，`export_collect_schedule` 规则），不需要独立 96×1 collect。需把 `r3r4_packet.ARMS` 从 `("ckpt720","0200")` 改为 `("ckpt720","0400")`，并确保 400 持久化字段足够（step-200 R4 有 vacuous 字段问题）。
- 报告**两条轨迹**（full-300 100/200/300；96-basis 切片 100/200/300 + fresh 400/500），绝不把不同面板连成一条线。400/500 标注为 `STRATIFIED_96_STEERING_CHECK`，不是 full-dev look。
- 错峰执行以压低 deepseek 成本。

## 为什么（owner 尺子）

tier-1 gates（R2 red/hard-pause、selector、R3/R4、PASS_VERIFY full-panel）是**可重设代理**；唯一真实目标 = 训练泛化、well-rounded、不坍缩的 agentic RL 模型，正式科学结论只来自 **T5/T6 held-out (1000 task)**。dev look 100–500 是 **steering 信号**，不是判决。在此框架下 96-task steering look 省 ~68% episodes（400+500 省 6528 episodes）且保持 12 cell / terminal / 粗坍缩 / 平衡监测能力。

## 代价与边界（必须如实声明）

- 96-basis aggregate 在 step-300 碰巧几乎复现（+27.995 vs +27.917pp），但未来不代表可代表。
- 99% CI 宽 12.5 → 19.4pp（1.55×）；per-terminal 14.5–25pp。
- **3pp 变化在 96 上检测不到**（aggregate 功效 ~43%，terminal 18–31%）：96 只能抓大方向 + 粗坍缩 + terminal 失衡，**不能证明无退化 / 无局部坍缩 / cell 级非偏科**（cell n=8 纯描述性 tripwire）。
- balanced slack 面板敏感（step-300 时 6.125 → 4.297pp，−1.83pp）→ 不得把 96 混进 full-300 selector 排名；如需 selector，用同一 96 基座重排并按 steering selector 标注。
- 96 面板对未选中 cell task 有固定盲区（示意：cell 内 3/25 受影响时 8-task 面板 ~30% 全漏）。
- 本决策**不** waive T5/T6；**不** 满足未修订的 full-300 R2 相邻 / selector / PASS_VERIFY 语义。

## 底线（expert refuse limit）

**96 task、8/cell、K=8、fresh 两臂**——再小（更少 task / 缺 cell / K<8）拒绝；预算不足宁可跳过 look 也别发伪精确小面板。盈亏平衡 ~50% 全口径可变成本（本方案 −68% 且 R3/R4 骑 look，稳稳过线）。

## 依据（expert consult，均已自核只写授权文件）

- consult（面板切换）：`research-proposal/expert-consult-p5-t4-e4e5-look-96task-20260817.md`
- brief（面板切换）：`research-proposal/expert-brief-p5-t4-e4e5-look-96task-20260817.md`
- consult（基线复用，仍 binding，禁止复用 baseline）：`research-proposal/expert-consult-p5-t4-look-baseline-arm-cost-20260817.md`
- 背景 handoff：`phase6/handoff/p5_t4_handoff_e3_look300_complete_to_e4_20260817.md`

## 给 P5-Orchestrator 的落地清单

见随后的 orchestrator dispatch（本文件不重复展开）；核心：冻结 96 面板 manifest → 建 `STRATIFIED_96_STEERING_CHECK` 小面板 consume 路径 → 切片 100/200/300（CPU-only）→ 改写 E4 look 收据/launcher 为 96-task 并请 owner 签 → R3/R4@400 骑 look + ARMS→0400 → 开机错峰执行 96-task E4 look → 96-basis analyze+verify → 再议 E5（同样 96）。

---

EDGE: 本决策为 technical/protocol 层记录；不改变任何冻结的科学阈值/面板/seed 定义本身（那些仍属 T5/T6 正式裁决前可修订的"中间代理"层）。
