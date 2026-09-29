# Tickets: Phase 6 Tier 1 learnability 筛池 + Tier 2 Escalate curriculum

把 RL 学习信号在数据层重建：pass@8 筛池、hard 实例合成、Escalate 三岔专项、滚动重筛。来源 spec：`phase6/spec/spec-phase6-tier1-tier2-rl-effectiveness-20260709.md`。

按 **frontier** 开工：任何 blocker 全部完成的 ticket 即可开始。当前无阻塞 frontier：T1、T5。条件 ticket（T10、T11）只有触发条件成立才执行。

## Post-S4 prospective status（2026-07-19）

T1–T8 及其恢复链保留为历史执行与验收记录。S4/T8 已关闭为
`executed, rejected`；不得追溯修改其 packet、evidence 或裁决。

原 T9–T13 的正文保留用于历史追踪，但其后续执行范围已由 spec
Amendment A5 和以下 recovery ticket **前瞻替代**：

`phase6/tickets/tickets-phase6-s4r-target-aligned-recovery-20260719.md`

具体处理：

- T9–T11 Escalate-only 路径由 SR5 terminal-action recovery 替代，
  FinishWithRefusal 为默认优先目标；
- T10 改为目标格子条件 K boost，不再由历史 Escalate 分诊触发；
- T12 rolling rescreen 从 recovery critical path 移除，仅在后续长程
  telemetry 实际观察到持续饱和或目标配额侵蚀时重新立项；
- T13 拆为 SR7 hard-development candidate selection 与 SR8 untouched
  final evaluation；
- 禁止执行 unchanged B2 或旧 sampler 的短程 GPU 对照。

---

## T1. Probe learnability sidecar

**What to build:** 对一批任务跑 free rollout probe 后，能得到一份 per-task 的 learnability sidecar（JSONL）：每条任务记录 K 次采样的 success_count、pass_rate、easy/learnable/too_hard 分桶、pass 判据、probe checkpoint 与日期。跑一次小样本 probe 就能拿到可供池装载消费的 sidecar 文件。

**Blocked by:** None — can start immediately.

- [ ] detail rows → sidecar 行的聚合是纯函数，8/8 → easy、0/8 → too_hard、其余 → learnable
- [ ] pass 判据（strict_success 首选 / fallback 阈值）显式写入每行，不允许静默混用
- [ ] 支持对 pass@8=0 的任务追加 K=32 并在同一 sidecar 行记录 pass@32
- [ ] probe 采样参数与 RL rollout 对齐并在 sidecar 中留摘要
- [ ] 单测覆盖分桶判定、判据记录、K=32 追加（复用 phase6 free rollout eval 测试先例）

## T5. Hard 实例合成 v1

**What to build:** 用 Task Factory 在现有 4 个 task_type 内产出首批 300–500 条 hard 实例（boundary 贴 limit / 超限降额重试链、frozen/sealed account、低清晰度与低配合 persona、更多 late reveal 与 omit_slots、recoverable error chain、loan flow variant），每条都通过 golden_chain 执行与 policy 版本校验，带新 family_id 且与 val/eval_holdout family 不相交。

**Blocked by:** None — can start immediately.

- [ ] 首批 300–500 条实例落盘，按 task_type × expected_terminal_action × 合成维度出数量表
- [ ] 每条实例 golden_chain 可执行（含 expect_status='error' → recovery 链），失败即拒收
- [ ] family_id 与 val/eval_holdout 全量不相交，有 invariant 校验（复用 phase2 invariant 测试风格）
- [ ] boundary/persona/reveal 配置正确落进 task payload（抽样人工复核 + 断言）

## T2. 全池 pass@8 probe + Escalate K=32 分诊

**What to build:** 用 pre-RL SFT checkpoint（默认；与 RL 起点绑定，切换判据见 spec D17）对 train 池跑全量 probe：loan、purchase、所有 Escalate/FinishWithRefusal 桶全量，rent/Finish 30% 分层抽样；对 pass@8=0 的 Escalate 任务追加 K=32。产出正式 sidecar + pass@8 分布报告 + Escalate 三岔分诊结论（直接入池 / curriculum+K boost / booster）。

**Blocked by:** T1（不依赖 Tier 0 run 结果；仅当 Tier 0 best 满足 D17 切换判据时才需对新起点重 probe）。

- [ ] sidecar 覆盖全部目标桶，rent/Finish 抽样比例与 seed 记录在案
- [ ] 输出筛池前 pass@8 分布（按 task_type × expected_terminal_action）
- [ ] 每个 Escalate 桶有明确三岔结论及依据（pass@8 / pass@32 数值）
- [ ] probe checkpoint、日期、判据写入报告，供池版本引用

## T3. 训练循环消费 learnability 池

**What to build:** 训练启动时按 sidecar 装载筛后池：80% learnable + 10% easy canary + 10% curriculum bridge，contrast pair 单元原子保留；sampler 把 Escalate 桶移回正式配额、canary 升常规，并输出 learnability 桶级选取指标；池版本（含 probe checkpoint/date）写入训练日志。一次 dry-run 训练 step 即可看到筛后池生效与指标输出。

**Blocked by:** T1（sidecar 契约；可用小样本 sidecar 开发，不必等 T2）。

- [ ] 池装载支持 sidecar join + bucket 过滤 + 80/10/10 配比，缺 sidecar 时显式失败或显式降级
- [ ] pair 单元不被拆半：单元内任一侧 learnable 即整对保留
- [ ] sampler Escalate 配额生效，learnability 桶级 selected 指标可见
- [ ] 池版本与 probe 元数据出现在训练日志/run 报告
- [ ] 单测覆盖装载与 sampler 行为（复用 phase6 art adapter / scenario sampler 测试先例）

## T6. Hard val 切片与旧 val canary 降级

**What to build:** 用与 T5 相同的生成器、独立 family 构建 150–200 条 hard val 切片，成为 Tier 1/2 效果主张的主评测集；旧 val 降级为回归 canary（只许不降）。评测脚本能对同一 checkpoint 同时报告 hard val 与旧 val 两组指标。

**Blocked by:** T5。

- [ ] hard val 150–200 条，family 与训练池及旧 val/eval_holdout 全不相交
- [ ] hard val 上 SFT baseline 读数完成（作为后续对照）
- [ ] run 报告模板同时含 hard val 主指标与旧 val canary 指标
- [ ] 桶覆盖满足现有 val 覆盖断言（含 loan/Escalate 桶）

## T7. 新实例入池 probe 门

**What to build:** T5 产出的新实例在入池前跑 pass@8 probe：learnable 入训练池，too-hard 自动进 curriculum 队列，easy 进 canary 池。任何新实例不经 probe 不得入池。

**Blocked by:** T1, T5。

- [ ] 新实例全部有 sidecar 行与分桶结论
- [ ] too-hard 实例进入 curriculum 队列文件而非训练池
- [ ] 入池后训练池数量表更新（task_type × expected × learnability_bucket）

## T4. B1 run：learnable-only 短程验证

**What to build:** 用筛后 learnable-only 池跑 10–15 步 strict run（Tier 0 熔断/grad guard/LR/KL 配置原样带入；起点 checkpoint 与 T2 probe checkpoint 一致，默认 SFT），验证筛池对 drop_rate 与 reward 趋势的即时效果。

**Blocked by:** T2, T3。

- [ ] run 起点 checkpoint 与 probe checkpoint 一致并记录在 run 报告
- [ ] zero-variance drop_rate < 10%（对照旧池 22–44%）
- [ ] train reward 无坍缩、初步可见上升趋势
- [ ] format/hv 不回退，Tier 0 熔断全程在线
- [ ] run 报告按统一口径产出（wall/step、桶级 drop、learnability 配比）

## T9. Escalate curriculum L1–L3 合成

**What to build:** 按 T2 分诊结论合成 Escalate 阶梯实例：L1（明确要人工 / owner mismatch / 账户冻结，persona 配合）→ L2（一次澄清后升级 / verify 后不可恢复）→ L3（边界模糊 / 矛盾陈述 / late reveal / 对抗施压）。L1 变体 probe 后 pass@8 脱离 0 才逐级放开 L2/L3。

**Blocked by:** T2, T5。

- [ ] L1/L2/L3 各层实例落盘并过 T5 同款三道闸门（golden_chain / family / probe）
- [ ] L1 变体 pass@8 > 0（否则转 T11 booster 路径并记录证据）
- [ ] curriculum 队列进池节奏有明确规则（何时放 L2/L3）

## T10. Escalate 桶 K boost（条件 ticket）

**What to build:** 仅当 T2 确认存在"pass@8=0 且 pass@32>0"的 Escalate 桶时执行：训练支持对指定桶临时提高 K（K=16 起步），该桶每 step 限 1–2 个 group，全局 K 不变，成本护栏与桶级指标可见。

**Blocked by:** T2（触发条件不成立则关闭本 ticket）。

- [ ] 桶级 K 配置只影响目标桶，全局 K 与其他桶不受影响
- [ ] 该桶每 step group 数受限，wall/step 增幅在预算内并记录
- [ ] 目标桶组内出现非零方差（drop_rate 下降）

## T12. 滚动重筛

**What to build:** 训练循环滚动累计每个 selected task 的组内 success_count 作为在线 pass@8 估计；每 15–20 步更新 bucket 成员资格（连续 2 次被采且全对 → easy canary；全错 → curriculum 队列），池子构成变化写入指标。训练 30+ 步后能看到任务在桶间迁移且 drop_rate 不回升。

**Blocked by:** T3, T4。

- [ ] 在线 success_count 统计随训练持续更新并可导出
- [ ] bucket 更新规则生效，迁移事件有日志/指标
- [ ] 长程 run 中 drop_rate 不随训练进展回升到 >10%

## T8. B2 run：Tier 1 验收

**What to build:** 用 learnable + hard 实例的完整重建池跑 50 步 strict run，产出 Tier 1 验收结论。

**Blocked by:** T4, T6, T7。

- [ ] zero-variance drop_rate < 10% 持续
- [ ] train reward 上升趋势超越 sampler 噪声
- [ ] hard val strict_success 相对 SFT baseline 统计显著提升（task 级 bootstrap CI）
- [ ] 旧 val canary 不降，format/hv 不回退
- [ ] 数据报告齐全：pass@8 分布（筛池前后）、family split 确认、桶级数量表

## T11. Escalate SFT booster（条件 ticket）

**What to build:** 仅当 T9 的 L1 变体 pass@32 仍为 0 时执行：合成 500–1000 条 verified Escalate/FinishWithRefusal 轨迹（复用 Phase 2 teacher + verifier 漏斗），在当前 best checkpoint 上做轻量 SFT patch（混 20–30% 原 SFT 数据 replay），过格式合规检查后重新 probe。

**Blocked by:** T9（触发条件不成立则关闭本 ticket）。

- [ ] booster 轨迹全部过 verifier 漏斗，数量与桶分布记录在案
- [ ] patch 后格式合规率不低于 Phase 3 exit 门槛，旧 val canary 不降
- [ ] 重新 probe：目标桶 pass@8 脱离 0
- [ ] patch checkpoint 作为后续 RL 起点并记录血缘

## T13. C 系列 run：Tier 2 验收

**What to build:** 在 Escalate curriculum（+ 视分诊结果的 K boost / booster）就位后跑 Tier 2 验证 run，产出 Escalate 专项验收结论。

**Blocked by:** T9（若触发则加 T10 / T11）。

- [ ] Escalate 桶 pass@8 离开 0，桶级 drop_rate 从 1.0 → <0.5
- [ ] val/r_escalate > 0.5（hard val 口径）
- [ ] hard_violation <= 1%，format 不回退
- [ ] curriculum 逐级放开的节奏与效果记录进实验 note
