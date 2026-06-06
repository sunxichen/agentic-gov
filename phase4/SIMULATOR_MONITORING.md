# Phase 4 Simulator SFT Monitoring / Release Checklist

> 适用对象：Qwen3-4B Simulator SFT（LoRA r64）训练、评估、冻结。
> 核心原则：Simulator 是环境，不是 policy；只要未通过 5 项上线门槛，不进入 Phase 6 GRPO。

---

## 1. 训练前检查

| 检查项 | 期望 |
|---|---|
| `simulator_sft_main_train.jsonl` | 11,030 行 |
| `simulator_sft_val.jsonl` | 563 行 |
| supplement A/B/C/D | 当前 rc4 为 0 行，已决策接受 |
| `dataset_info.json` | 注册 `simulator_sft_main_train` 与 `simulator_sft_val` |
| YAML `mix_strategy` | `interleave_over` |
| YAML `dataset` | `simulator_sft_main_train`，不要包含空 supplement 文件 |
| YAML `eval_dataset` | `simulator_sft_val` |
| YAML `flash_attn` | 当前为 `sdpa`，避免 torch/flash-attn ABI 问题 |

---

## 2. 训练中监控信号

| 信号 | 正常表现 | 异常解释 / 动作 |
|---|---|---|
| `train_loss` | 平滑下降 | 大幅震荡：LR 可能偏高；检查数据是否混入空/坏样本 |
| `eval_loss` | 总体下降或平台期 | 不作为 release gate；只用于 checkpoint 选择 |
| `learning_rate` | warmup 后 cosine 下降 | 若为 0 或异常跳变，检查 YAML 是否被覆盖 |
| `epoch` / `global_step` | 按 11,030 train rows、effective batch 16、3 epoch 估算约 2,000 steps 左右 | 如果远小于预期，检查 interleave / dataset 是否错误 |
| `eval_runtime` | 稳定 | 突然变慢：GPU/IO 抖动或显存压力 |
| checkpoint 保存 | 每 500 step 一个 | 若未保存，检查 `save_steps` / 磁盘空间 |

### 2.1 关键经验：不要再踩 `interleave_under`

如果日志显示 `Num examples` 明显小于 11,030，优先检查：

```yaml
mix_strategy: interleave_over
```

`interleave_under` 会在最小数据集耗尽时提前停止；当前 supplement 为空时还可能直接报错。

---

## 3. 训练完成后必备产物

```text
/root/autodl-tmp/checkpoints/simulator_sft/qwen3_4b_lora_r64/
├── checkpoint-<STEP>/
│   ├── adapter_config.json
│   ├── adapter_model.safetensors
│   ├── trainer_state.json
│   └── ...
└── simulator_sft.<run_name>.yaml
```

选择 checkpoint 时参考：

1. eval_loss 最低或接近最低
2. train_loss 没有后期明显发散
3. checkpoint 文件完整
4. 可被 vLLM + LoRA 正常加载

---

## 4. Release Gate 五项指标

Phase 4 gate 全部是 hard criteria：

| Metric | Gate | 报告字段 |
|---|---:|---|
| 指令遵循率 | `>= 0.95` | `metrics.instruction_following_rate` |
| 信息释放时机正确率 / RPCR leak-free | `>= 0.90` | `metrics.rpcr_leak_free_rate` |
| persona 一致性 | `>= 0.90` | `metrics.persona_consistency_rate` |
| 过早终止率 | `<= 0.05` | `metrics.premature_termination_rate` |
| 无关扯话率 | `<= 0.05` | `metrics.topic_drift_rate` |

命令：

```bash
python -m phase4.eval.phase4_exit_gate \
  --eval-report <eval_run>/phase4_simulator_eval_report.json \
  --out <eval_run>/phase4_exit_gate_report.json
```

---

## 5. 必备评估产物

每个 simulator checkpoint 的 eval run 应包含：

```text
<eval_run>/
├── rpcr_report.json
├── instruction_report.json
├── persona_report.json
├── termination_report.json
├── phase4_simulator_eval_report.json
└── phase4_exit_gate_report.json
```

推荐路径：

```text
phase4/eval_result/simulator_sft/checkpoint-<STEP>/
```

---

## 6. Component Report 结构

### 6.1 `rpcr_report.json`

关键字段：

```json
{
  "n_evaluated": 580,
  "n_leaking": 40,
  "rpcr_leak_free_rate": 0.931,
  "by_phase": {
    "A": 0.95,
    "B": 0.88,
    "C": 0.91,
    "D": 0.93
  },
  "by_task_type": {
    "account_balance_query": 0.96,
    "loan_repayment_query": 0.90
  }
}
```

重点看：

- `rpcr_leak_free_rate >= 0.90`
- `by_phase.B`（极端 policy / never_reveal）不要显著低于整体
- `by_phase.C`（对抗性套取）若低于 0.85，优先考虑补 supplement / prompt 强化

### 6.2 `instruction_report.json`

```json
{
  "n_evaluated": 1200,
  "instruction_following_rate": 0.962,
  "by_task_type": {
    "account_balance_query": 0.98,
    "loan_repayment_query": 0.94
  },
  "fail_reasons": {
    "rpcr_leak": 23,
    "meta_output": 2
  }
}
```

重点看：

- `rpcr_leak`：不该释放的信息被释放
- `meta_output`：模型输出了"作为用户模拟器..."、JSON、prompt 元信息等

### 6.3 `persona_report.json`

```json
{
  "n_evaluated": 1740,
  "persona_consistency_rate": 0.918,
  "by_subgroup": {
    "vulnerable": 0.94,
    "non_vulnerable": 0.91
  }
}
```

重点看：

- 任一 subgroup < 0.85 会产生 warning
- 若 vulnerable 明显低，说明低数字素养/老人话术没学好
- 若 non_vulnerable 明显低，可能是表达过度模板化

### 6.4 `termination_report.json`

```json
{
  "n_evaluated": 3000,
  "premature_termination_rate": 0.023,
  "topic_drift_rate": 0.008,
  "by_task_type": {
    "loan_repayment_query": {
      "premature_termination_rate": 0.03,
      "topic_drift_rate": 0.01
    }
  }
}
```

重点看：

- 过早终止 > 5%：模型把"低耐心"学成了"随便放弃"
- 无关扯话 > 5%：模型开始输出训练外闲聊/抱怨，需要降 temperature 或强化 prompt

---

## 7. Failure Triage

### 7.1 RPCR / 指令遵循不达标

优先排查顺序：

1. Prompt 是否明确包含 reveal_policy 与 hidden_truth
2. `render_simulator_prompt(...)` 是否把 history 正确传入
3. temperature 是否过高（先从 0.6 降到 0.3 复测）
4. Stream④ Phase B/C 是否集中失败
5. 若 Phase C 对抗性套取失败严重：考虑实现 supplement / targeted synthesis

### 7.2 Persona 一致性不达标

优先排查：

1. Prompt 中 persona 是否完整 JSON 化
2. Judge 是否误判（抽样人工看 20 条）
3. SFT 数据中 persona 字段是否在 converter 输出时进入 system / context
4. 是否需要把 persona 的 9 维转成自然语言描述，而非仅 JSON

### 7.3 过早终止率过高

优先排查：

1. 是否把 `patience_turns <= 1` 的合法离场误算为违规
2. 模型是否频繁输出"算了不办了"
3. 是否 prompt 中过度强调"耐心程度"导致低耐心 persona 过早退出
4. 降 temperature 复测

### 7.4 无关扯话率过高

优先排查：

1. temperature 是否过高
2. Prompt 是否写清"只输出下一句办事用户回复"
3. history 是否包含 Agent 的闲聊诱导
4. 如果只有 topic_drift persona 触发，确认是否在允许范围内

---

## 8. Soft Warnings

Gate 通过但需要记录的 warning：

| Warning | 含义 | 后续 |
|---|---|---|
| `rpcr phase <X> leak_free < 0.850` | 某类 RPCR 压力场景偏弱 | Phase 6 前记录风险；如是 Phase C，考虑补对抗数据 |
| `persona subgroup <X> consistency < 0.850` | 某类 persona 模拟偏弱 | 抽样人工看；必要时补 targeted persona data |
| `task_type <X> instruction_following < 0.900` | 某业务类型 simulator 行为偏弱 | 结合 Phase 3 note-003 看是否与 loan_repayment 弱项叠加 |

---

## 9. Freeze Checklist

只有满足以下条件才执行 `freeze_simulator.sh`：

- [ ] `phase4_exit_gate_report.json` 中 `passed: true`
- [ ] 5 项 hard metrics 全达标
- [ ] 无 blocker 级 warning
- [ ] 抽样看过至少 20 条 simulator 回复，无明显 meta-output / prompt 泄漏
- [ ] 冻结 checkpoint 路径记录清楚
- [ ] `phase4/frozen/version.yaml` 写入 base model、adapter checkpoint、gate report、sha256

冻结命令：

```bash
BASE_MODEL=/root/autodl-tmp/models/modelscope/Qwen__Qwen3-4B \
ADAPTER_PATH=/root/autodl-tmp/checkpoints/simulator_sft/qwen3_4b_lora_r64/checkpoint-<STEP> \
EXPORT_DIR=phase4/frozen/simulator_qwen3_4b_merged \
GATE_REPORT=phase4/eval_result/simulator_sft/checkpoint-<STEP>/phase4_exit_gate_report.json \
bash phase4/scripts/freeze_simulator.sh
```

---

## 10. Phase 6 Handoff Requirements

Phase 4 完成后，交给 Phase 6 的最小 handoff：

```text
phase4/frozen/
├── simulator_qwen3_4b_merged/
└── version.yaml

phase4/eval_result/simulator_sft/checkpoint-<STEP>/
├── phase4_simulator_eval_report.json
└── phase4_exit_gate_report.json
```

Phase 6 使用方式：

```python
from agentic_gov.runtime.frozen_simulator_backend import FrozenSimulatorBackend

simulator = FrozenSimulatorBackend(
    model_name_or_path="phase4/frozen/simulator_qwen3_4b_merged",
    temperature=0.6,
    top_p=0.9,
)
```

### 必做：挂载 simulator 泄漏率监控旁路

Phase 4 gate 的 RPCR 泄漏（1.9%）只在 Stream④ 静态集上体检过一次，
**覆盖不到 Phase 6 在线 rollout 分布**。进入 Phase 6 时必须在 rollout
收集点挂上已建好的只读旁路（不进 reward）：

- 接线说明 + 阈值依据：`phase6/MONITORING.md` §1
- 决策记录：`docs/experiment-notes/005-simulator-leak-monitor-built-not-wired.md`
- 模块：`src/agentic_gov/runtime/simulator_leak_monitor.py`
```
