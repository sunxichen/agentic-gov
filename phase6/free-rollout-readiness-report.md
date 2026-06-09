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

### 5.3 判断

这不是 reward 信号，不能进入 reward；但它是 Phase 6 训练质量风险。相比 Phase 4 静态 eval 的 1.9%，自由 rollout online 分布出现明显 simulator 泄漏放大，尤其 `withdrawal_for_purchase` 和 delayed reveal 规则。

**结论**：format-failure ADR 不被 leak 结果阻断；但正式 GRPO 前应先做 simulator leak 诊断/缓解，否则 Agent 可能从过早泄漏的信息中获益，污染训练分布。

建议下一步：

1. 抽取 `withdrawal_for_purchase` 泄漏样本，区分真实 simulator 违规 vs RPCR 误报。
2. 若真实违规为主：降低 simulator temperature 或补一个 simulator inference prompt guard，要求严格按 reveal_policy；重新跑 purchase leak pilot。
3. 若 RPCR 误报为主：修正 monitor 口径，但仍保持其不进 reward。

---

## 6. Phase 6 readiness 结论

- ✅ ADR-A 已可定稿：格式/解析失败继续 hard-zero，不做拒采重采。
- ✅ B 已闭环：loan target_turns 保持 16。
- ✅ C 已建立基线：loan 决策边界仍弱，是 GRPO 重点监控桶。
- ⚠️ 新风险：online frozen simulator leak rate nonloan=9.8%，purchase=19.85%，超过 `phase6/MONITORING.md` 初始阈值 5%。正式 GRPO 前建议先诊断/缓解。
