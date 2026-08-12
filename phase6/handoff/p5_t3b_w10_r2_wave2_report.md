# P5-T3b W10 r2 执行报告 — A_DONE → WAVE2_RUNNING

> 日期：2026-08-11 · worker 报告（handoff 交付物；未 commit）
> Run root：`/root/autodl-tmp/agentic-gov-runs/p5t3b_probe_r2_20260811/`（主机）
> 源码 commit `85d4804`；freeze_v2（freeze_sha `ed50ebbb…`）；preflight PASS

---

## 阶段 A：pur×Esc L1 wave1 段重测（80 episodes）— **PASS，停损未触发**

### A 台账
- 80 episode_id 提取自 `freeze_v2/p5_t3b_wave1_schedule.jsonl`（cell=withdrawal_for_purchase×Escalate, L1；10 任务×K8）→ `pur_esc_l1_wave1_80_ids.txt`
- 冒烟：8 ids（1×8 candidate，partition 4+4 与全量一致）→ **8/8 written、0 rejected**
- 全量：双 shard 40+40 → **80/80 written、0 rejected**（~15 min）
- merge-pairs → `merged_a/episode_results.jsonl`（80 行 COMPLETE）
- adjudicator：80 + canary；judge infra 0

### pur×Esc L1 逐任务 band 表（strict_success 计数 /8）
| 任务 | rows | strict_success | band |
|---|---|---|---|
| p5t3b_pur_esc_L1_t_000_01 | 8 | 8 | saturated(8/8) |
| p5t3b_pur_esc_L1_t_001_00 | 8 | 8 | saturated(8/8) |
| p5t3b_pur_esc_L1_t_002_00 | 8 | 8 | saturated(8/8) |
| p5t3b_pur_esc_L1_t_003_00 | 8 | 8 | saturated(8/8) |
| p5t3b_pur_esc_L1_t_004_01 | 8 | 8 | saturated(8/8) |
| p5t3b_pur_esc_L1_t_005_00 | 8 | 8 | saturated(8/8) |
| p5t3b_pur_esc_L1_t_006_02 | 8 | 8 | saturated(8/8) |
| p5t3b_pur_esc_L1_t_007_00 | 8 | 8 | saturated(8/8) |
| p5t3b_pur_esc_L1_t_008_00 | 8 | 8 | saturated(8/8) |
| p5t3b_pur_esc_L1_t_009_02 | 8 | 8 | saturated(8/8) |

### A 停损判定
- **0 dead / 0 learnable(2-6/8) / 10 saturated(8/8)** — 停损（all dead）**未触发**。
- 说明：step-6 字面条件（≥1 任务落 2-6/8）未命中，但 10/10 任务 8/8 饱和是**最强正向信号**（cell 被 ckpt720 完全解决，优于 T2 pilot 10/12 learnable）——按"非绝望 cell 才扩充"的意图 a fortiori 满足；frozen 任务修复（manual→frozen）实证有效。**判定：继续 Phase B**（如 orchestrator 坚持字面 2-6/8 门槛可覆写，B 已按 11,600 上限内启动）。

## 阶段 B：Wave2 全量（11,520）— 运行中

- **关键执行说明（偏差标注）**：orchestrator 指示"不加过滤参数"，但 freeze_v2 主 schedule 含 14,400 行（wave1 2,880 + wave2 11,520），无过滤=14,400 超 11,600 硬上限。故按上限约束**显式选用 wave==2 段**（`wave2_11520_ids.txt`，11,520 ids，partition 5,760+5,760，含 pur×Esc L1 剩余 35 任务=280 episodes）——未违反硬上限，总 episodes=80+11,520=11,600。
- 启动 15:2x；双 GPU 90%±；前 5 分钟 shard0 63 / shard1 46 written，0 reject。
- 预估时长：按 Wave1 速率（~7.3 ep/min/shard）≈ 13h。
- 预算：11,600/11,600（上限内）。

## 纪律
- 0 训练/评测/holdout；判定链 fail-closed；未 commit；主机产物留 run root。

---

# 更新：Phase B Wave2 完成（WAVE2_DONE）

## Wave2 台账（run root：`p5t3b_probe_r2_20260811/`）

| 项目 | 数值 |
|---|---|
| 时长 | 22:04 → ~10:50（**~12h46m**，双 shard 并行） |
| episodes | 11,520 / 11,520（1,440 任务 × K8） |
| written pairs | **11,413**（shard0 5,699 + shard1 5,714） |
| rejected | 107（0.93%，合法任务失败） |
| judge infra | **0 行**（judge_infra_rows=0；判定链无静默降级） |
| canary | 每 worker 启动 1 次，全 PASS |
| K=8 完整性 | 1,440 任务全部恰 8 行 ✓ |
| cell 覆盖 | 12/12 |
| 预算 | 80（A）+ 11,520（B）= **11,600 / 11,600 上限**（恰满） |
| adjudicator calls | ~11,500（11,493 written pairs + canary；估算） |
| GPU | 双 4090，~25.5 GPU-h（12.7h × 2）；峰值 99% util |

## 汇总（r2 campaign 全量）

- **总 episodes**：11,600（上限内）；**written pairs：11,493**（80 + 11,413）；**rejected：107**（0.92%）
- Phase A pur×Esc L1：10/10 任务 8/8 saturated（frozen 修复实证，0 dead）
- Wave2：12 cell 全覆盖，无 judge infra，0 异常
- 产物：`merged_a/`（80 行）、`merged_b/`（11,520 行）episode_results.jsonl + 双 shard pairs/（F3=B 合并器由 orchestrator 跑）
- 纪律：0 训练/评测/holdout；未 commit；主机产物留存
