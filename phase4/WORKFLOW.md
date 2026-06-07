# Phase 4 Workflow Commands

> 目标：不先训练也能先验证工程入口；训练完成后，用同一套命令跑 simulator 上线门槛评估与冻结。
> 工作目录：`/Users/sunxichen/Projects/agentic-gov` 或服务器上的 repo 根目录。

---

## 0. 本地工程验证（无需 GPU）

```bash
cd /Users/sunxichen/Projects/agentic-gov
export PYTHONPATH=src:.

pytest tests/phase4/test_phase4_simulator_eval.py -q
pytest tests/phase3/test_phase3_eval_and_runner.py tests/phase4/test_phase4_simulator_eval.py -q
```

预期：

```text
6 passed
10 passed
```

---

## 1. 准备 / 确认 Simulator SFT 数据

如果 `phase3/datasets/stream2_v1.0/` 已存在，可只检查：

```bash
cd /path/to/agentic-gov

wc -l phase3/datasets/stream2_v1.0/llamafactory/simulator_sft_main_train.jsonl
wc -l phase3/datasets/stream2_v1.0/llamafactory/simulator_sft_val.jsonl
cat phase3/datasets/stream2_v1.0/_meta/conversion_report.json
cat phase3/datasets/stream2_v1.0/_meta/simulator_split_report.json
```

当前 rc4 预期：

```text
simulator_sft_main_train.jsonl: 11030
simulator_sft_val.jsonl: 563
supplement_A/B/C/D: 0
```

如需重建：

```bash
cd /path/to/agentic-gov
export PYTHONPATH=src:.

bash phase3/scripts/prepare_simulator_sft_dataset.sh
```

---

## 2. 训练前 dry-run（服务器，需 LlamaFactory 环境）

```bash
cd /path/to/agentic-gov

bash phase3/scripts/run_simulator_sft.sh \
  --model /root/autodl-tmp/models/modelscope/Qwen__Qwen3-4B \
  --dataset-dir /root/autodl-tmp/data/stream2_v1.0/llamafactory \
  --output-dir /root/autodl-tmp/checkpoints/simulator_sft/qwen3_4b_lora_r64 \
  --run-name sim_sft_rc4_dryrun \
  --dry-run
```

检查 dry-run 输出的 YAML：

- `dataset: simulator_sft_main_train`
- `eval_dataset: simulator_sft_val`
- `mix_strategy: interleave_over`
- `flash_attn: sdpa`
- `output_dir` 指向服务器 checkpoint 目录

---

## 3. 正式训练（服务器）

```bash
cd /path/to/agentic-gov

bash phase3/scripts/run_simulator_sft.sh \
  --model /root/autodl-tmp/models/modelscope/Qwen__Qwen3-4B \
  --dataset-dir /root/autodl-tmp/data/stream2_v1.0/llamafactory \
  --output-dir /root/autodl-tmp/checkpoints/simulator_sft/qwen3_4b_lora_r64 \
  --run-name sim_sft_rc4_main_only
```

训练中另开窗口监控：

```bash
watch -n 10 'ls -lh /root/autodl-tmp/checkpoints/simulator_sft/qwen3_4b_lora_r64 | tail'

tail -f /root/autodl-tmp/checkpoints/simulator_sft/qwen3_4b_lora_r64/trainer_log.jsonl
```

选 checkpoint：优先用 eval_loss 最低且训练稳定的 checkpoint；若无明显差异，先用最后一个 checkpoint。

```bash
export SIM_CKPT=/root/autodl-tmp/checkpoints/simulator_sft/qwen3_4b_lora_r64/checkpoint-<STEP>
```

---

## 4. Phase 4 评估：rollout 生成 component reports + gate 聚合

完整评估分两步：

1. `run_simulator_rollout_eval.sh` 加载 Agent + candidate Simulator，驱动 Stream④ 任务，生成 4 个 component report。
2. 该 launcher 会继续调用聚合逻辑，输出 `phase4_simulator_eval_report.json` 与 `phase4_exit_gate_report.json`。

服务器命令示例：

```bash
cd /path/to/agentic-gov
export PYTHONPATH=src:.

export AGENT_MODEL=/root/autodl-tmp/models/modelscope/Qwen__Qwen3-8B
# 如 Agent 使用 LoRA checkpoint，填这里；若是已 merge 模型，可不设 AGENT_LORA_PATH。
export AGENT_LORA_PATH=/root/autodl-tmp/checkpoints/agent_sft/qwen3_8b_lora_r128/checkpoint-<AGENT_STEP>

export SIMULATOR_MODEL=/root/autodl-tmp/models/modelscope/Qwen__Qwen3-4B
export SIMULATOR_LORA_PATH=/root/autodl-tmp/checkpoints/simulator_sft/qwen3_4b_lora_r64/checkpoint-<STEP>
export OUT_DIR=phase4/eval_result/simulator_sft/checkpoint-<STEP>

# 可选：先 smoke 小样本
MAX_SAMPLES=5 bash phase4/scripts/run_simulator_rollout_eval.sh

# 全量评估
bash phase4/scripts/run_simulator_rollout_eval.sh
```

输出：

```text
phase4/eval_result/simulator_sft/checkpoint-<STEP>/rpcr_report.json
phase4/eval_result/simulator_sft/checkpoint-<STEP>/instruction_report.json
phase4/eval_result/simulator_sft/checkpoint-<STEP>/persona_report.json
phase4/eval_result/simulator_sft/checkpoint-<STEP>/termination_report.json
phase4/eval_result/simulator_sft/checkpoint-<STEP>/phase4_simulator_eval_report.json
phase4/eval_result/simulator_sft/checkpoint-<STEP>/phase4_exit_gate_report.json
phase4/eval_result/simulator_sft/checkpoint-<STEP>/rollout_detail.jsonl
phase4/eval_result/simulator_sft/checkpoint-<STEP>/simulator_turn_rows.jsonl
phase4/eval_result/simulator_sft/checkpoint-<STEP>/trajectories.jsonl
```

如果 4 个 component report 已由其他 rollout job 生成，也可以只跑聚合：

```bash
cd /path/to/agentic-gov
export PYTHONPATH=src:.

RPCR_REPORT=phase4/eval_result/simulator_sft/checkpoint-<STEP>/rpcr_report.json \
INSTRUCTION_REPORT=phase4/eval_result/simulator_sft/checkpoint-<STEP>/instruction_report.json \
PERSONA_REPORT=phase4/eval_result/simulator_sft/checkpoint-<STEP>/persona_report.json \
TERMINATION_REPORT=phase4/eval_result/simulator_sft/checkpoint-<STEP>/termination_report.json \
OUT_DIR=phase4/eval_result/simulator_sft/checkpoint-<STEP> \
bash phase4/scripts/run_simulator_eval.sh
```

---

## 5. Exit Gate 单独判定

如果已有完整 eval report：

```bash
cd /path/to/agentic-gov
export PYTHONPATH=src:.

python -m phase4.eval.phase4_exit_gate \
  --eval-report phase4/eval_result/simulator_sft/checkpoint-<STEP>/phase4_simulator_eval_report.json \
  --out phase4/eval_result/simulator_sft/checkpoint-<STEP>/phase4_exit_gate_report.json
```

Exit code：

- `0`：PASS
- `2`：FAIL

---

## 6. 冻结 Simulator（仅 gate 通过后）

```bash
cd /path/to/agentic-gov

BASE_MODEL=/root/autodl-tmp/models/modelscope/Qwen__Qwen3-4B \
ADAPTER_PATH=/root/autodl-tmp/checkpoints/simulator_sft/qwen3_4b_lora_r64/checkpoint-<STEP> \
EXPORT_DIR=phase4/frozen/simulator_qwen3_4b_merged \
GATE_REPORT=phase4/eval_result/simulator_sft/checkpoint-<STEP>/phase4_exit_gate_report.json \
bash phase4/scripts/freeze_simulator.sh
```

冻结后检查：

```bash
cat phase4/frozen/version.yaml
ls -lh phase4/frozen/simulator_qwen3_4b_merged
```

---

## 7. 最小 smoke：验证 FrozenSimulatorBackend prompt 渲染

无需 GPU：

```bash
cd /path/to/agentic-gov
export PYTHONPATH=src:.

python - <<'PY'
from types import SimpleNamespace
from agentic_gov.runtime.frozen_simulator_backend import render_simulator_prompt

task = SimpleNamespace(
    task_id='smoke',
    task_type='account_balance_query',
    persona={'style': 'colloquial', 'patience_turns': 3},
    hidden_truth={'user_profile': {'id_number': '610102196512211485'}, 'case_context': {}},
    reveal_policy={'user_profile.id_number': 'reveal_when_requested'},
    opening_message='我想查余额',
)
print(render_simulator_prompt(task, [{'role':'assistant','content':'请提供身份证号'}])[:1200])
PY
```

---

## 8. 推荐执行顺序

```text
本地：pytest phase4 smoke
  ↓
服务器：数据确认
  ↓
服务器：run_simulator_sft.sh --dry-run
  ↓
服务器：正式训练
  ↓
服务器：选 checkpoint
  ↓
服务器：生成四个 component report
  ↓
服务器：run_simulator_eval.sh 聚合 + gate
  ↓
若 PASS：freeze_simulator.sh
  ↓
Phase 6 使用 phase4/frozen/simulator_qwen3_4b_merged
```
