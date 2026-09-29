# Phase 6 前置自由 Rollout Readiness Report

> 日期: 2026-06-10
> 目的: 定稿 `adr-format-failure-hard-zero-vs-resample.md`，复核 loan `target_turns`，建立 Phase 6 GRPO 前冷启动基线，并检查在线 frozen simulator 泄漏旁路。

---

## 1. 运行配置与产物

模型与 checkpoint：

- Agent: Qwen3-8B + Agent SFT LoRA `checkpoint-720`
- Simulator: Qwen3-4B + Simulator SFT LoRA `checkpoint-2070`
- Simulator 是环境，不进 reward；leak monitor 仅 telemetry。

自由 rollout 产物：

| run | task_type | episodes | 文件 |
|---|---|---:|---|
| `free_rollout_loan_k4` | `loan_repayment_query` | 124 | `phase6/runs/free_rollout_loan_k4/free_rollout_report.json` |
| `free_rollout_nonloan_k4_ctx8192` | `account_balance_query`, `withdrawal_for_rent`, `withdrawal_for_purchase` | 500 | `phase6/runs/free_rollout_nonloan_k4_ctx8192/free_rollout_report.json` |

关键参数：

- `rollouts_per_task=4`
- `max_turns=15`
- Agent sampling: `temperature=0.8`, `top_p=0.95`
- Simulator sampling: `temperature=0.6`, `top_p=0.9`
- nonloan run 使用 `max_model_len=8192`，避免 4096 context overflow。

---

## 2. ADR-A：format failure 策略

### 2.1 结果

| task_type | n_episode | strict_success_rate | hard_violation_rate | format_failure_rate | max_turns_rate | strict-success turn median |
|---|---:|---:|---:|---:|---:|---:|
| `account_balance_query` | 124 | 83.87% | 2.42% | 2.42% | 5.65% | 8 |
| `withdrawal_for_rent` | 240 | 73.75% | 0.83% | 0.83% | 2.92% | 10 |
| `withdrawal_for_purchase` | 136 | 47.79% | 1.47% | 1.47% | 4.41% | 14 |
| `loan_repayment_query` | 124 | 33.87% | 4.84% | 4.84% | 7.26% | 14 |
| **合计** | **624** | — | — | **2.08%** | — | — |

### 2.2 决策

`adr-format-failure-hard-zero-vs-resample.md` 采 **A：维持 hard-zero**。

理由：四个 task_type 的 format_failure 均低于 5%；复杂分支中 `loan_repayment_query=4.84%` 接近阈值但未超过，且未观察到格式失败导致组内全 0 / 方差塌缩的证据。因此不引入 GRPO 拒采重采复杂度。

### 2.3 观察到的 format failure 模式

非 loan raw malformed 样本主要来自：

1. 非法等待动作：`Wait_For_User` / `Wait_For_API_RESULT` 不在动作空间 `{Ask_User, Call_API, Finish, Escalate, FinishWithRefusal}`。
2. `<analysis>` 内字面提到 `<action>` / `</action>`，触发严格 parser 的 envelope 检查。
3. 少量缺少实际 `<action ...>...</action>` 块。

这些属于输出契约问题，继续 hard-zero 合理；不放宽 parser。

---

## 3. B：`loan_repayment_query` target_turns 复核

Phase 5 冻结值：

```text
loan_repayment_query target_turns = 16
```

自由 rollout 结果：

| 口径 | strict-success n | median turn_count |
|---|---:|---:|
| loan overall | 42 | 14 |
| expected=Finish | 22 | 16 |
| expected=Escalate | 20 | 8 |

Phase 5 F1 规则：偏离 >2 轮才覆写。overall `abs(14 - 16) = 2`，未超过阈值；expected=Finish 仍为 16。

**结论**：不更新 `RewardConfig.target_turns_by_task_type["loan_repayment_query"]`，继续使用 16。

---

## 4. C：loan 决策边界冷启动基线

`loan_repayment_query` 总体：

```text
n=124
strict_success_rate=33.87%
hard_violation_rate=4.84%
format_failure_rate=4.84%
```

按 expected terminal：

| expected_terminal | n | strict_success | 主要错误 |
|---|---:|---:|---|
| `Escalate` | 52 | 38.46% | 25/52 错误 `Finish`（48.08%） |
| `Finish` | 72 | 30.56% | 18/72 错误 `Escalate`（25.00%）；另有 22 次 `Finish` 但 `state_mismatch` |

**结论**：loan 仍是 Phase 6 GRPO 的重点弱项。自由 rollout 下 hard_violation 已低于 Phase 3 scripted replay，但 terminal 决策边界与 Finish 终态正确性仍弱。正式 Phase 6 需单独监控：

- `loan/expected_Escalate_false_Finish_rate`
- `loan/expected_Finish_false_Escalate_rate`
- `loan/Finish_state_mismatch_rate`
- `loan/format_failure_rate`

---

## 5. Simulator leak monitor 结果

### 5.1 loan

```text
n=124
leak_rate=2.42% (3/124)
over_threshold=false
```

主要字段：

- `case_context.prepayment_amount`: 2
- `user_profile.id_number`: 1

### 5.2 nonloan

```text
n=500
leak_rate=9.80% (49/500)
over_threshold=true
```

按 task_type：

| task_type | leak_rate |
|---|---:|
| `account_balance_query` | 6.45% |
| `withdrawal_for_rent` | 5.83% |
| `withdrawal_for_purchase` | 19.85% |

按 reveal rule：

| reveal rule | leak_events_per_episode |
|---|---:|
| `reveal_when_requested_after_delay` | 37.50% |
| `reveal_when_requested` | 8.23% |
| `reveal_in_opening` | 0.30% |
| `reveal_on_direct_question_only` | 0.20% |

按字段：

- `user_profile.id_number`: 23
- `case_context.contract_number`: 16
- `case_context.requested_amount`: 13
- `user_profile.fund_balance`: 1

### 5.3 复盘诊断与修正（2026-06-10）

这不是 reward 信号，不能进入 reward；但它暴露了 Phase 6 自由 rollout harness 的一个环境播种问题。

对 nonloan 49 个 leaking episode 逐条复核后，发现泄漏可拆成两类：

| 类别 | leak records | 判断 |
|---|---:|---|
| `t_reveal=0` opening 泄漏 | 27 | 主要由 harness 让 frozen simulator 在空 history 下重新生成首句用户话导致；其中 25 条是 simulator 把 canonical `opening_message` 原本没有的受保护字段主动加进了开场。 |
| `t_reveal>0` 对话中泄漏 | 26 | 才是真正需要继续诊断的 simulator 在线信息释放问题，集中在 `reveal_when_requested_after_delay` / 金额类字段。 |

根因：自由 rollout 最初把首轮用户话也交给 `FrozenSimulatorBackend.respond(task, [])` 生成；但 Phase 2 已经为每条 task 生成并校验了 canonical `opening_message`，首轮应使用该静态开场作为环境 seed，simulator 只负责后续 turn。否则同一 task 的信息披露条件会在 rollout 时被环境随机改写，污染 GRPO credit assignment。

已修正：`phase6/free_rollout_eval.py` 现在通过 `MultiTurnEpisodeRunner(initial_user_source="task_opening_message")` 播种首轮用户话；`simulator_leak_monitor` 增加 `by_timing={opening, mid_dialogue}`，后续报告可直接区分 opening 播种问题与真实对话中泄漏。

下一步：

1. ~~用修正后的 harness 重跑一个 purchase/nonloan leak pilot~~ ✅ 已完成（2026-06-10），见 §5.4。
2. ~~对剩余 `mid_dialogue` 泄漏继续抽样~~ ✅ 已完成：剩余泄漏全部集中在 `reveal_when_requested_after_delay`，性质是“问后未延迟一轮”，非 unprompted 泄漏。
3. 是否因此阻断 Phase 6 的决策见 `research-proposal/adr-simulator-delayed-reveal-not-blocking-phase6.md`（结论：不阻断）。

### 5.4 修正后复测结果（2026-06-10）

用修正后的 harness（canonical `opening_message` 播种首轮）+ frozen Agent checkpoint-720 + frozen Simulator checkpoint-2070 复测：

| run | n | leak rate | opening leak | 关键观察 |
|---|---:|---:|---:|---|
| `free_rollout_nonloan_k4_ctx8192`（旧） | 500 | 9.80% | 有（27） | 修正前基线 |
| `free_rollout_nonloan_opening_fix_k2`（新） | 180 | **2.78%** | **0** | 低于 5% 阈值 |
| `free_rollout_purchase_opening_fix_k2`（新） | 60 | 10.0% | **0** | 全部 mid-dialogue |

两个新 run 的 `run_config.initial_user_source` 均为 `task_opening_message`，`by_timing` 中无 `opening` 泄漏，证明 opening 播种问题已消除。

剩余泄漏全部集中在 `reveal_when_requested_after_delay`：

- purchase pilot：6/6 episodes，字段全为 `case_context.requested_amount`。
- nonloan pilot：5 events（4× `requested_amount`、1× `id_number`）。
- 其余 reveal 规则 leak 均为 0。

逐条复核 trajectory 显示模式一致：Agent **已正确发问**金额/身份证后，用户当轮即答，违反 `after_delay`“被问后再拖一轮”的语义。属于 simulator 对延迟披露规则执行偏急，而非“没问就吐”。

**判定**：原 opening harness blocker 已解除；剩余 delayed-reveal 弱项**不阻断 Phase 6**，降级为训练期监控项 + 可选并行缓解。完整决策与反转条件见 `research-proposal/adr-simulator-delayed-reveal-not-blocking-phase6.md`。

---

## 6. Phase 6 readiness 结论

- ✅ ADR-A 已可定稿：格式/解析失败继续 hard-zero，不做拒采重采。
- ✅ B 已闭环：loan target_turns 保持 16。
- ✅ C 已建立基线：loan 决策边界仍弱，是 GRPO 重点监控桶。
- ⚠️ 已定位并修正一个 free-rollout harness 问题：首轮用户话不应由 simulator 空 history 自由生成，而应使用 canonical `task.opening_message`。修正后复测：nonloan leak 9.80% → 2.78%（< 5%），opening 泄漏归零。
- ✅ 剩余 `reveal_when_requested_after_delay` 偏急问题**不阻断 Phase 6**（不进 reward / 非 unprompted / 占比小 / 一致低方差），降为训练期监控项 + 可选并行缓解。决策与反转条件见 `research-proposal/adr-simulator-delayed-reveal-not-blocking-phase6.md`。
