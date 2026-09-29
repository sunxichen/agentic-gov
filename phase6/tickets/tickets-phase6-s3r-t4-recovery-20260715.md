# Tickets: Phase 6 S3-R — T4 B1 rejection recovery

> 日期：2026-07-15
> 状态：ready-for-agent（owner 已批准方向）
> 来源 spec：`phase6/spec/spec-phase6-tier1-tier2-rl-effectiveness-20260709.md`（含 Amendment A1）
> RCA 依据：`handoff/handoff-phase6-s3-acceptance-20260715.md` 与 `phase6/runs/s3_control/cuda-t4-b1/evidence/`
> 阶段定位：S3-R，插在 S3（rejected）与 S4 之间；退出门 = T4-R accepted
> 环境契约：`phase6/tickets/cuda-server-environment-phase6-tier1-tier2-20260713.md` 原样适用

## 背景一句话

T4-B1 的三个失败经独立 RCA 归因为：drop 分母算错（真实 10.0% 而非
11.11%）、验收线对含 27% 边界任务的池在统计上不可达（静态期望 drop
约 12.9%）、Escalate drop 实为全对饱和而非死区，reward "下降"是
loan/Finish 构成噪声，grad-guard 7 次 skip 全部是长序列单轨迹批次且
防护正常工作。本 recovery 修口径、整理池、复检边界，然后重跑一次
可比的短程 B1-R。

## DAG 与 Agent

```text
R1 (Dev) ─┐
R2 (Dev) ─┼─→ R3 (CUDA 小) ─→ T4-R (CUDA) ─→ S4 gate
R5 (Dev) ─┘
```

- R1、R2、R5 可并行；R3 依赖 R2 的复检队列；T4-R 依赖 R1+R2+R3。
- CUDA Agent：`cuda-r3-edge-reprobe`、`cuda-t4r-b1r`。一单元一 Agent、
  单 GPU lease 串行、packet/handoff 模板与编排文档一致。
- R5 只读远端保留的 run dir，不占 lease。

## 冻结原则

池重组规则只允许引用 B1 之前已冻结的证据（T2 sidecar
`6dcd1ed7d7ade5c8b580dc865f6e51898404bb1beac136c51ca063b84ce94b5c`、
T7 manifest）。禁止依据 B1 的 drop/reward 结果挑任务。B1 的 rejected
结论不追溯改判；T4-R 是新执行单元，不是 B1 重跑。

---

## R1. Drop 口径修正与极性遥测

**What to build:** 按 Amendment A1-1/A1-2 修正 drop rate 分母为
`dropped / (dropped + kept)`，并让 dynamic filter 遥测对每个 dropped
group 标记 all_pass / all_fail 极性，输出总量与按
task_type × expected_terminal_action 分桶的两类 drop 计数。

**Blocked by:** None — can start immediately.

- [ ] overall drop rate 分母为过滤前提交组数；重放 B1 history 的单测
      精确得到 `12/120 = 0.100000`
- [ ] 每个 dropped group 输出 all_pass / all_fail 极性；合成 fixture
      单测覆盖两种极性与混合场景
- [ ] 分桶遥测新增 `all_pass_dropped` / `all_fail_dropped` 计数
- [ ] 不改变 reward、sampler、过滤保留行为本身（纯口径与遥测）
- [ ] Ruff / format / mypy / pytest 全绿

## R2. B1-R 池重组（learnability-v2）

**What to build:** 只依赖 T2 sidecar 与 T7 manifest，按 Amendment
A1-3 重组训练池并产出新池版本 `learnability-v2-<sidecar-sha8>`：
core = `2 <= s <= 6`（约 592 任务 + pair 原子补全）；`s=7`（约 186）
降级 easy canary 桶；`s=1`（35 任务）进入 R3 复检队列；并入 T7 的
207 个 learnable hard 实例；恢复 spec D6 的 80/10/10 配比并启用
task_type × expected_terminal_action 分层采样权重。

**Blocked by:** R1（复用极性口径做静态期望计算）。

- [ ] 池构成表（task_type × action × bucket）可由脚本从 sidecar/manifest
      复算，输入输出带 SHA256
- [ ] 文档显式声明规则未引用任何 B1 运行结果
- [ ] pair 原子性沿用 `6c79f87` 规则并有单测
- [ ] 二项模型静态期望 all-fail drop <= 6%，计算过程写入 report
- [ ] T7 实例的 probe pass_rate 进入池元数据（供 T4-R 残差判据使用）
- [ ] join / 过滤 / 配比 / 分层权重单测通过（复用 T3 测试先例）

## R3. s=1 边界任务 K=16 复检

**What to build:** 对 35 个 `success_count=1` 任务，用同一 checkpoint
`merged_4b_ckpt720`、与 RL rollout 完全一致的采样契约补 K=16 probe
（约 560 rollouts）；`>=1` 成功留 core，0 成功转 curriculum 队列；
结果写回 learnability-v2 池版本。

**Blocked by:** R2。Agent：`cuda-r3-edge-reprobe`。

- [ ] 35 任务全覆盖，sidecar 增量行记录 `k=16`、pass 判据、checkpoint
- [ ] 分诊结果（留 core / 转 curriculum 各多少）写入 report 与池版本
- [ ] 单 GPU lease、run dir 证据齐全、lease 释放、GPU 空闲

## T4-R. B1-R 短程训练（15 步，learnability-v2）

**What to build:** 同 checkpoint `merged_4b_ckpt720`、K=8、15 outer
步、Tier 0 配置原样（熔断 / grad guard / cosine LR 1e-5→3e-6 /
KL 0.08 / merged weights）、`SIM_MAX_MODEL_LEN=8192` 起步；使用
learnability-v2 池 + 80/10/10 配比 + 分层采样；packet 要求逐步落盘
selected task_id 及其 probe pass_rate，供构成校正残差计算。

**Blocked by:** R1 + R2 + R3。Agent：`cuda-t4r-b1r`。

冻结验收（全部满足才 accepted）：

- [ ] 15/15 outer 步完成，无 OOM / 致命挂起
- [ ] 修正口径 overall drop < 10%，且 all-fail drop < 5%
- [ ] all-pass drop 单列报告，不计失败（饱和归 D8 路径）
- [ ] 趋势（A1-4 残差）：`mean residual(11–15) > 0` 且
      `mean residual(11–15) >= mean residual(1–5) − 0.02`
- [ ] 每步 reward 有限且 >= 0.35；format_failure / hard_violation
      每步 <= 5%；无质量熔断
- [ ] grad-guard：skip 事件率 <= 2%、单步 skip <= 4、无熔断；每个
      skip 事件含 seq_len / assistant_tokens 元数据
- [ ] run dir 证据齐全（task_packet / config.env / startup / final /
      run_report / handoff / history / lineage）；compact 证据
      checksum 回传；lease 释放、GPU 空闲

## R5. B1 step-7 长序列梯度尖峰取证

**What to build:** 从远端保留的
`/root/autodl-tmp/agentic-gov-runs/s3_t4_b1_20260715_203639/` 只读
拉取 step 7 的 5 个被 skip 批次（seq_len 6144、assistant_tokens
206–251）对应轨迹，定位具体 group / task_id / scenario family，判断
是否存在长上下文 + 短补全的系统性梯度集中问题。

**Blocked by:** None — can start immediately（只读，不占 lease）。

- [ ] 定位到 5 个批次对应的 group 与 task_id
- [ ] 给出结论：孤立事件 / 特定 family 系统性问题 / 需要 loss
      归一化检查（若需改训练代码，另开 ticket，不在本单元内改）
- [ ] 结论写入 RCA 附录并链接进 S3-R 验收 ledger

---

## S3-R 退出门

- [ ] R1 / R2 / R3 / R5 各自验收通过
- [ ] T4-R accepted（上表全勾）
- [ ] S3-R 验收 ledger 落盘（handoff/ 下新文件），S4 的进入条件更新为
      "S3-R 通过"
