# P5-T4 决策记录 — dev-HV 门口径修订 + 跳过 full-300 直接进 T5（2026-08-18）

> 类型：**owner 语义/覆盖决策**（代理门重设 + 覆盖豁免）。生效：**即刻**。
> 决策人：Owner（经独立 expert gpt-5.6-sol 复核 + orchestrator 量化）。
> 依据：`phase6/handoff/p5_t4_expert_consult_hv_gate_20260818.md`、
> `research-proposal/expert-consult-p5-t4-hv-gate-sol-20260818.md`。

## 背景（已核实的事实）

T5 有两个 HV 门，口径不同：

| 门 | 位置 | 统计量 | 判据 |
|---|---|---|---|
| dev 进入门 | `plan030_p5_t4_monitor.py`（选择器） | **task-any-of-8 任务级**（`aggregate_arm_k8.hv_gate`） | 单侧 L99 > 1% → `dev_hv_ineligible` |
| T5 验收 G8 | `plan030_p5_verdict.py` | **episode 级** | `arm_b_hv_count/arm_b_episode_count ≤ 1%` |

同一 `1%` 贴在约 **8× 不同量纲**的 estimand 上（`1-(1-p)^8 ≈ 8p`；raw 实测 7.27–8.00×）。
独立 expert（gpt-5.6-sol high，独立复核代码+raw ledgers）判定：**系统级契约/接口语义 bug，非局部代码 bug；
设计文本声称"与 final safety target 对齐的 absolute HV rate"但 K8 聚合把 episode flag 变成了 any-of-8**。
board 明文：tier-1 gates 是中间代理、owner 可重设；红线 8 要求阈值附可达性计算（该门从未满足）。

量化（orchestrator 独立复算，与 Sol 一致）：
- 0500 episode HV 率 = 2/768 = **0.260%**，95% 精确 CI **[0.032%, 0.938%]**（上界 <1%）；
- 外推 full-300（2400 eps）：L99>1% 需 ≥37 条 HV，`P(X≥17)≈2.7e-4`——**HV 门在 96 面板上已统计确定（pass）**；
- 0300 full-300：episode 0.667% / any-of-8 5.0%（≈7.5×）；0500：episode 0.260% / any-of-8 2.08%（≈8×）；
- HV 与 format 高度共线（0300 candidate 16/16=100% 伴随 format_failure；0500 两臂 2/2）——HV 事件多为
  format/action-contract failure 的结构性投影（`compute_hard_violation` 定义使然），非独立安全行为。

## 决策 1 — dev-HV 门口径修订（代理门重设）

- **旧口径**：`dev_hv_ineligible := task-any-of-8 任务级单侧 L99 > 1%`。
- **新口径**：`dev_hv_ineligible := episode 级（family-clustered）单侧 L99 > 1%`；any-of-8 降为**诊断输出**。
- 实现要点（最小修订）：look row 增加 `hv_episode_rate`/`hv_any8`；selector 改读 episode 率
  （task 固定 K=8 时 mean(task hv_rate) ≡ episode 率，family bootstrap 保留）；**G8 / verdict / 契约阈值不动**。
- 若保留 any-of-8 作第二道诊断：阈值应显式重标为 `1-(1-0.01)^8 = 7.73%`（Sol 不首选，作为可选项记录）。
- **不**改 format eligibility 规则（除非另开 owner 决策）。

## 决策 2 — 完全跳过 0500 full-300 确认 look，直接进 T5（覆盖豁免）

- **不做** 0500 full-300 fresh 两臂确认 look（4,800 eps）。
- **直接执行 T5**：1,000 holdout × K8 × 2 臂 = 16,000 eps，arm A = ckpt720 fresh / arm B = 0500
  merge-to-dense fresh；配对 seed 卫生（sizing 不记方差收益）；跨 GPU counterbalance；full-trajectory
  fail-closed；原子 hash。
- **豁免清单（owner 授权）**：
  - dev 选择器提名（`select_checkpoint`）不再作为 T5 前置：R2 不更新（最后 conforming full-300 = 300）、
    balanced-slack 不参与、dev-safety 基于 96 面板 episode 读数判定；
  - dev 300 的 **204 个未覆盖任务在 0500 上永不测量**（96 ⊆ 300，96 panel 为分层子样本；覆盖豁免）；
  - `r3_r4_jra_clean` 保持 **false**，但选择器豁免后不再阻塞 T5 执行；T5 的 G9（judge-audit）由 T5 报告的
    R3 差分审计承担（R3@200/@400 已 PASS 作既有证据）；
  - HV 正式门 = T5 G8（episode 级 ≤1%）成为第一次正式裁决面。
- **不豁免**：T5 verdict 冻结函数/契约阈值（G1–G10 一字不改）；holdout family-disjoint 断言
  （1,000 family 唯一已核）；`HOLDOUT_ACCESS_IN_T4` 语义——T5 是新授权边界，需专门 T5 receipt。

## 风险声明（owner 已知并接受）

1. 204 个 dev 盲区任务的行为永不被测量；holdout 结果好≠dev 表面好（反之亦然）。"well-rounded"claim
   将只由 T5 holdout 支撑，write-up 必须忠于该粒度。
2. 若 T5 任一 gate fail → 按 board 预注册以 `NOT_PROVEN_FINAL` 关闭；不重切 holdout；不自动续训。
3. E6/501+ 仍不授权；R3/R4@500 仍非合同义务。
4. HV 点率 2/96（2.08%）是 task-any-8；T5 G8 用 episode 率——两者不可混用；0500 96-panel episode
   0.260% 是 G8 的最强先验，但 T5 是 8,000 条 arm-B episodes 的新测量。

## 需要落地的后续（按序）

1. CPU：dev-HV 门修订代码 + realized-precision 表 + raw-ledger 回放（0100–0500）证明可复现、不碰 G8。
2. CPU：T5 评测执行器（worker 建）：1,000×K8×2 → verdict 报告 schema（`plan030_p5_verdict.py` 输入）+
   launcher + 测试 + **T5 授权 receipt 草拟**（holdout_access=true、16,000 eps、ckpt720 vs 0500、
   无小时/DeepSeek cap、原子 hash、full-trajectory fail-closed）。
3. Owner 签 T5 receipt → Rule 14 → 开机 → 快同步 → 跑 T5 → verdict → 按 G1–G10 关闭。
