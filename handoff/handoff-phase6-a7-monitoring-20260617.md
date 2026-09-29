# Handoff: Phase 6 A6+A7 收尾 — 监控扩展 + 任务池补测

> 创建时间: 2026-06-17
> 工作目录: `/Users/sunxichen/Projects/agentic-gov`
> 分支: `sunxichen/phase6-rl-exp`
> 上游 handoff: `handoff/handoff-phase6-grpo-art-integration-20260609.md`
> 实施规格: `research-proposal/phase6-grpo-art-integration-spec.md`（A1–A9 契约、§5 实施顺序）

---

## 0. 这次 handoff 要你做什么

A2+A5 最小闭环已通过（2026-06-17）。本 handoff 收尾 spec §5 **第 5 步：A6 任务池 + A7 监控挂载**，
重点是把 A7 监控从"占位实现"升级为"能定位正式 GRPO 失败模式"的可用监控，并补齐 A6 缺失的本机夹具测。

**强约束：本机 Mac M1 无 CUDA、无 torch/art/vllm。** 本 handoff 的全部工作都属于**纯逻辑层**
（A7 summarize/leak、A6 task pool、A8 测试），本机 `uv run ruff/mypy/pytest` 可全测；
唯一需 server 的是把 A7 挂进真实训练 loop 跑（见 §4 步骤 6）。`phase6/art/*.py` 内
`import art/torch/vllm` 必须延迟 import（沿用现有 import-guard）。

---

## 1. 实施优先级（先做 1+2，风险最低）

> 这是上轮对话给用户的建议，按此顺序执行：

1. **A7 挂载进 loop**（本机写、server 验证）：把 `log_training_monitoring` +
   `monitor_simulator_leaks_for_rollouts` 接进 `train_grpo.py` 的每 step，落 wandb；
   加 `leak_opening_events > 0 立即停` 的硬 guard（handoff-20260609 §4/§6 红线）。
2. **A8 补测**（本机可全测）：`load_rl_task_pool` 的 manifest↔task join、
   `assert_val_covers_phase6_buckets`、A7 三个汇总函数的纯逻辑夹具测。

完成 1+2 后再做 §3 的监控维度扩展（#1–#7），最后 server 侧验证（§4 步骤 6）。

---

## 2. 现状盘点（实际代码比 spec 文档状态更靠前）

spec 文档把 A6/A7 标 "待实施"，但代码已存在且部分接入。事实状态：

| 件 | 文件 | 状态 |
|---|---|---|
| A6 task pool | `phase6/art/rl_task_pool.py` | 实现完整，**已接入** `train_grpo.py`；`load_rl_task_pool`/`sibling_group_key`/`stratified_sample_for_phase6`(loan+Escalate floor)/`assert_val_covers_phase6_buckets` 都在 |
| A7 monitoring | `phase6/art/monitoring.py` | 实现存在，**但完全没接进 loop**，且零测试 |
| 训练 loop | `phase6/art/train_grpo.py` | 已含 A6 + dynamic filter；**未调用 A7**；sibling key 算了就 `del`（no-op）；**无 val 评估/log 分支** |
| A8 测试 | `tests/phase6/test_art_adapter.py` | 覆盖 adapter/mask/reward 映射、`sibling_group_key`、`stratified_sample`；**缺** `load_rl_task_pool` 端到端、`assert_val_covers_phase6_buckets`、A7 全部 |

- 数据已就位：`phase3/datasets/stream1_v1.0/splits/{train,val,eval_holdout}/agent_sft_{split}.manifest.jsonl` 均存在，resolver 路径对得上。
- rollout 关键事实：`phase6/art/rollout.py` 拿到了 `completion`（含 `usage`）但**丢弃了 token 计数**；`max_completion_tokens=1024` 截断未统计。失败信息（`failure_class`/`sandbox_error_code`）经 `episode_result.metrics` → A1 `reward_metrics` 折进 `metadata`（categorical），未做分布聚合。

---

## 3. 监控范围分析 + 要补的维度（核心交付）

### 3.1 现在三层会 monitor 到什么

- **Layer 1 — ART `backend.train()` 的 `result.metrics`**：`train_grpo.py` 整个 log 出去。trl GRPOTrainer 通常含 policy loss / KL-to-ref / entropy / grad_norm / clip ratio / lr / reward mean&std。**具体 key 取决于 ART 版本，需 server 实跑确认**（与 O5 钉版本一并核对）。
- **Layer 2 — ART `model.log()` 自动聚合 `trajectory.metrics`**：A1 喂入的 numeric metrics 被自动取均值 + reward 直方图，**全局/per-split，不分桶**：`r_total,r_complete,r_disclosure,r_escalate,p_turns,p_failed_calls,hard_violation,strict_success,turn_count,format_failure`。
- **Layer 3 — A7（⚠️ 未接进 loop）**：`summarize_art_trajectories`(全局 + per-task_type 的 strict_success/hard_violation/format_failure 率)；`monitor_simulator_leaks_for_rollouts`(`leak_rate`/`leak_events`/`leak_opening_events`/`reveal_when_requested_after_delay` 率)；loop 自带 `dynamic_filter/{kept,dropped,drop_rate}`。

### 3.2 够用的部分

回答"在不在变好 / 有没有破"：reward 趋势、策略是否稳定(KL/entropy/grad_norm，若 ART 暴露)、group 信号坍缩(drop_rate)、行为正确性 per-task_type、harness 回归红线、安全不回升。

### 3.3 要补的监控维度（正式 GRPO 定位，全部要做，含次要项 #7）

| # | 缺口 | 为什么挡定位 | 最小改动点 |
|---|---|---|---|
| 1 ⭐ | **loan × expected=Escalate 切片缺失** | A7 只按 task_type 切，没按 `(task_type, expected_terminal_action)` 切；而 ADR-C 的 loan-Escalate 恢复曲线是 **Phase 6 Exit 明确判据** | `summarize_art_trajectories` 增加按 `(task_type, expected_terminal_action)` 的二维 slice（metadata 已带 `expected_terminal_action`） |
| 2 | **reward 子项不分桶** | r_complete/disclosure/escalate/p_turns/p_failed_calls 只有全局均值；reward 涨时不知哪个子项驱动，reward hacking 难定位 | summarize 对 reward 子项做 per-task_type 均值（metrics 已含这些 numeric 字段） |
| 3 | **response length / 截断率没采** | rollout 拿到 `completion.usage` 却丢弃；length explosion / 思维链膨胀是 GRPO 经典失败模式，现在盲 | rollout 保留 `completion.usage.completion_tokens`；加 `completion_tokens` 进 metrics + `truncated`(命中 `max_completion_tokens`) flag；summarize 聚合均值/截断率 |
| 4 | **failure_class 分布没聚合** | `failure_class`/`sandbox_error_code` 在 metadata 但没计数；失败原因分布(format/unknown_tool/各 sandbox code/no-finish/divergent)看不到 | summarize 对 `failure_class`（从 metadata 读）做计数分布 → `failure_class/<name>/count` 或 rate |
| 5 | **无 val 评估/log 分支** | train reward 涨但 val 退（过拟合/刷分）看不到；`best_checkpoint_metric="val/strict_success"` 无 val log 无法工作 | `train_grpo` 加 val rollout（不训练，只算 reward+summarize）按周期 `model.log(..., split="val")`，确保 log 出 `val/.../strict_success` |
| 6 | **A7 整体没接进 loop** | 现在跑正式训练 Layer 3 一条都不触发 | 在 `train_grpo` 每 step `collect_train_groups` 后调 `log_training_monitoring` + `monitor_simulator_leaks_for_rollouts`；`leak_opening_events>0` 抛错停训 |
| 7 | **reward std / Ask_User vs Call_API 配比不分桶**（次要，本次一并加） | advantage 信号强弱看不出；是否学会"少问直接 Finish 刷分"看不出 | summarize 加 group 内 reward std 分布统计；rollout 计 `ask_user_count`/`call_api_count` 进 metrics，summarize 按 task_type 聚合配比 |

> 实现注意：A1 `reward_metrics` 只把 numeric 进 `metrics`，categorical(failure_class 等)进 `metadata`。
> #4 要从 `metadata` 读 failure_class 做计数；#3/#7 新增的 `completion_tokens`/`ask_user_count`/`call_api_count`
> 是 numeric，走 `metrics` 即可被 ART 自动均值聚合（但分桶仍要 A7 自己做）。

---

## 4. 验证与门禁

1. 本机：`uv run ruff check .` / `uv run mypy` / `uv run pytest tests/phase6 -q` 全绿（A8 新增测全过）。
2. A8 新增测必须覆盖：`load_rl_task_pool` join 正确性 + task-only(丢 gold)、`assert_val_covers_phase6_buckets`(含 loan+Escalate 桶)、`summarize_art_trajectories` 的二维 slice/reward 子项/failure_class 计数/length/配比，全部用**夹具假 trajectory**（不需 GPU/art）。
3. A7 不进 reward/advantage/终止（`adr-simulator-information-boundary.md` 红线）；测里断言 reward 不被监控触碰。
4. server 侧（步骤 6）：最小训练 loop 跑 2 step，确认 wandb 真出 `val/.../strict_success`、`leak_opening_events=0`、Layer 1 的 KL/entropy key 名（回填 spec O5）。

---

## 5. 必守硬约束（沿用，勿违）

- ❌ leak monitor / simulator 任何信号绝不进 reward/advantage/终止。
- ✅ `phase6/art/*.py` 的 `import art/torch/vllm` 一律延迟 import。
- ✅ A7 只读 telemetry；`leak_opening_events` 恒 0，>0 立即停（harness 回归）。
- ⚠️ 不动 Phase 5 reward / Phase 4 simulator（已冻结）；不动 A1–A5 既有契约。

---

## 6. 关键代码地标

- A7 监控：`phase6/art/monitoring.py`（`summarize_art_trajectories` / `log_training_monitoring` / `monitor_simulator_leaks_for_rollouts`）。
- 训练 loop：`phase6/art/train_grpo.py`（`collect_train_groups` 后是 A7 挂点；`train_grpo` 缺 val 分支）。
- rollout：`phase6/art/rollout.py`（`completion.usage` 丢弃点在主循环 `completion = await client...` 之后；metrics dict 构造处加字段）。
- A1 adapter：`phase6/art/trajectory_adapter.py`（`reward_metrics` numeric / `task_metadata` categorical 分流）。
- A6 task pool：`phase6/art/rl_task_pool.py`（`load_rl_task_pool` / `assert_val_covers_phase6_buckets`）。
- leak monitor 底座：`src/agentic_gov/runtime/simulator_leak_monitor.py`（`by_timing`/`by_rule` 分桶）。
- 测试：`tests/phase6/test_art_adapter.py`。
- 监控登记：`phase6/MONITORING.md`（delayed-reveal 监控项 + opening leak 恒 0）。

---

## 7. Phase 6 Exit 关联（方案 §9，本次监控要能支撑）

- Strict Success 显著 > SFT 基线；hard violation 不上升 → 靠 #1/#6 per-bucket 曲线。
- **loan 桶 strict success 明显回升（ADR-C）** → 靠 #1 的 `(loan, Escalate)` 切片，这是本次最关键交付。
- 训练期 `leak_opening_events` 恒 0、format-failure 率持续 <5% → 靠 #4/#6。
- 过拟合/reward hacking 早发现 → 靠 #2/#5/#7。

---

## 8. Suggested Skills

- **`tdd`**：A8 夹具测有明确 I/O（假 trajectory → 期望聚合值），先写 red 测再实现 A7 扩展最稳。
- **`diagnose`**：若 server 侧 KL/entropy 缺失或 reward 曲线异常，进诊断循环定位 ART 版本暴露的 metrics key / train-inference skew。
- **`worker`**：A8 多个夹具测 + A7 多维度 summarize 可并行委派。

---

## 9. 待办：分支未 push

`sunxichen/phase6-rl-exp` 含 readiness commit + spec/handoff，未 push 也无 upstream。
动远端需用户许可（`git push -u origin sunxichen/phase6-rl-exp`）。
