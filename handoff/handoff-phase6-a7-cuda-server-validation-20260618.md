# Handoff: Phase 6 A7 CUDA Server Validation — 2-step GRPO monitoring run

> 创建时间: 2026-06-18  
> 本机工作目录: `/Users/sunxichen/Projects/agentic-gov`  
> CUDA server 预期目录: `/root/agentic-gov`  
> 分支: `sunxichen/phase6-rl-exp`  
> 上游 handoff: `handoff/handoff-phase6-a7-monitoring-20260617.md`  
> 交接对象: CUDA server 上的 coding/ops agent  
> 文件同步: **由用户手动完成，本 handoff 不要求 server agent 做同步**

---

## 0. 你要做什么

用户会先把当前本机代码同步到 CUDA server。同步完成后，你在 CUDA server 上负责：

1. 做一次快速代码/环境 sanity check。
2. 跑 Phase 6 A7 monitoring 的 **最小 2-step GRPO train minloop**。
3. **长时间任务必须后台运行**：使用 `nohup` / `tmux` / 等价后台机制启动，不要前台阻塞交互；记录 `RUN_DIR` 和 PID，通过日志/进程/summary 轮询监控。
4. 实时监控日志，判断是否通过/失败。
5. 从日志与 W&B/ART 输出里确认 A7 监控是否真正挂进训练 loop。
6. 给用户一个明确结论：
   - 可以进入更大规模训练；或
   - 需要先修复什么，附证据与最小修复建议。

这次目标不是提升 reward，而是验证：**A7 监控扩展在真实 CUDA/ART/vLLM 训练 loop 中可运行、可打点、不会绕过 leak guard。**

---

## 1. 当前本机状态，供你对照

本机已经完成并通过以下门禁：

```bash
uv run ruff check .      # pass
uv run mypy              # pass
uv run pytest tests/phase6 -q
# 27 passed
```

当前代码状态应包含以下改动/能力：

- `phase6/art/train_grpo.py`
  - A7 `log_training_monitoring` 已接入 train 每 step。
  - `monitor_simulator_leaks_for_rollouts` 已接入 train/val rollout。
  - `simulator/leak_opening_events > 0` 会立即 `RuntimeError` 停训。
  - 若 rollout trajectory 缺少 leak monitor payload，会报错，避免 guard 被绕过。
  - 已有 val rollout/log 分支。
- `phase6/art/monitoring.py`
  - 汇总全局、per-task_type、`task_type × expected_terminal_action` slice。
  - 汇总 reward 子项、failure_class 分布、length/truncated、Ask_User/Call_API 配比、group reward std。
- `phase6/art/rollout.py`
  - 记录 `completion_tokens`、`truncated`、`ask_user_count`、`call_api_count`。
- `phase6/art/trajectory_adapter.py`
  - 将新增 numeric rollout metrics 带入 ART trajectory metrics。
- `tests/phase6/test_art_adapter.py`
  - A6 task pool、val bucket、A7 summary/leak/loop guard 夹具测已覆盖。

如果 server 上看不到这些能力，说明用户同步不完整：请停止并告知用户重新同步。

---

## 2. 必守约束

- 不要改 Phase 5 reward。
- 不要改 Phase 4 simulator。
- 不要把 simulator leak monitor 信号接入 reward/advantage/episode termination。
- `phase6/art/*.py` 里的 `art` / `torch` / `vllm` import 必须继续保持 server-only/lazy import。
- 本次只做 CUDA server 运行验证与结论，不做长期大规模训练。
- 如果出现 `simulator/leak_opening_events > 0`，这是 hard failure：停止训练并报告。

---

## 3. 同步后先做 sanity check

在 CUDA server：

```bash
cd /root/agentic-gov
pwd
git status --short || true
python --version || true
```

建议检查关键代码是否已同步：

```bash
rg -n "log_training_monitoring|monitor_simulator_leaks_for_rollouts|leak_opening_events|val_interval_steps|completion_tokens|ask_user_count" phase6/art tests/phase6 -S
```

预期至少能看到：

- `phase6/art/train_grpo.py` 中 import/call `log_training_monitoring`、`monitor_simulator_leaks_for_rollouts`。
- `phase6/art/train_grpo.py` 中检查 `simulator/leak_opening_events`。
- `phase6/art/rollout.py` 中记录 `completion_tokens`、`ask_user_count`。
- `tests/phase6/test_art_adapter.py` 中有 A7 tests。

如果 server venv 支持本仓普通测试，可选跑：

```bash
uv run pytest tests/phase6 -q
```

若 server 没有 uv 或 CPU test env 不一致，不要卡住；本机已经过测。核心是 CUDA minloop。

---

## 4. 推荐运行配置：2-step GRPO minloop

> 以下路径来自历史 accepted server run。若 server 实际路径不同，请先定位再调整。
>
> **运行策略：本节 train/minloop 必须按长时间任务处理，后台启动。** 不要用前台命令把 agent 主交互挂死。启动后保存 `RUN_DIR`/PID，用 `tail`、`summary.json`、进程状态和 W&B 指标监控；完成后再下 PASS/FAIL 结论。

```bash
cd /root/agentic-gov

export REPO=/root/agentic-gov
export PYTHONPATH="$REPO/src:$REPO"
export PYTHON_BIN=/root/autodl-tmp/conda_envs/agentic-gov-art/bin/python

export ART_SRC=/root/autodl-tmp/src/OpenPipe-ART-main

RUN_NAME="a7_monitoring_minloop_$(date +%Y%m%d_%H%M%S)"
export RUN_DIR="$REPO/phase6/runs/$RUN_NAME"
export ART_DIR="$RUN_DIR/.art"
export OUTPUT_PATH="$RUN_DIR/summary.json"
mkdir -p "$RUN_DIR/logs"

# Agent seed：已接受的 merged SFT
export MERGED_AGENT=/root/autodl-tmp/checkpoints/agent_sft/qwen3_8b_lora_r128/merged_artenv_peft_20260614_180212

# Frozen simulator：Qwen3-4B base + Phase 4 frozen LoRA
export SIM_BASE=/root/autodl-tmp/models/modelscope/Qwen__Qwen3-4B
export SIM_TOKENIZER=/root/autodl-tmp/models/modelscope/Qwen__Qwen3-4B
export SIM_LORA=/root/agentic-gov/phase4/eval_result/simulator_sft/checkpoint-2070

# 推荐 HTTP simulator split，launcher 会自拉起 simulator vLLM server
export SIM_BACKEND=http
export SIM_GPU_ID=0
export SIM_GPU_UTIL=0.25
export SIM_MAX_MODEL_LEN=4096
export SIM_SERVER_READY_TIMEOUT=600

# 最小训练参数：验证 loop/monitor，不追求性能
export MODE=train
export TRAIN_STEPS=2
export GROUPS_PER_STEP=1
export GROUP_SIZE_K=4
export MAX_TRAIN_TASKS=2
export TASK_TYPE=loan_repayment_query

# rollout 控制
export MAX_TURNS=8
export AGENT_MAX_TOKENS=1024
export AGENT_MAX_CONCURRENT_REQUESTS=1

# ART/model
export ART_MODEL_NAME=agent-grpo-a7-monitoring-minloop
export ART_PROJECT=agentic-gov-phase6-a7-monitoring
export MAX_SEQ_LENGTH=8192
export MAX_LORA_RANK=128
export INCLUDE_LORA_CONFIG=1

# 常用 server 兼容项
export UNSLOTH_DISABLE_STATISTICS=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export AGENTIC_GOV_DISABLE_PEFT_TORCHAO=1

nohup "$PYTHON_BIN" -m phase6.art.minloop_launcher \
  > "$RUN_DIR/logs/driver.nohup.log" 2>&1 &

echo $! > "$RUN_DIR/pid"
echo "RUN_DIR=$RUN_DIR"
echo "PID=$(cat "$RUN_DIR/pid")"
tail -f "$RUN_DIR/logs/driver.nohup.log"
```

### 多卡/显存说明

当前 launcher 里：

- `DEDICATED=1` 时，Agent trainer 用 GPU 0，Agent inference 用 GPU 1。
- simulator 默认用 `SIM_GPU_ID`。

如果单卡/双卡显存不足，优先尝试：

```bash
export DEDICATED=1
export SIM_GPU_ID=2   # 如果有第 3 张卡
```

若只有 2 张卡，可能需要根据实际显存调整：

```bash
export SIM_GPU_UTIL=0.20
export GROUP_SIZE_K=2
```

但本次首选仍是 `GROUP_SIZE_K=4`，因为这是 GRPO minimal loop 的历史验证配置。

---

## 5. 可选 smoke：只验证模型/simulator 起得来

如果 train minloop 一上来环境报错太多，可先跑 smoke 缩小问题：

```bash
cd /root/agentic-gov
# 复用第 4 节大部分 env，只改：
export MODE=smoke
export TASK_TYPE=loan_repayment_query
"$PYTHON_BIN" -m phase6.art.minloop_launcher
```

Smoke 通过只说明 rollout 基本可用；最终仍必须跑 `MODE=train TRAIN_STEPS=2`。

---

## 6. 运行期间重点盯这些失败信号

### 6.1 hard failure：opening leak

如果日志出现：

```text
simulator opening leak detected; stopping Phase 6 training
```

结论：**失败**。

要报告：

- 出现在哪个 step/split。
- `simulator/leak_opening_events` 数值。
- 对应 log 上下文。
- 不要绕过这个 guard。

### 6.2 hard failure：leak payload missing

如果日志出现：

```text
Phase 6 rollout monitoring payload missing; simulator opening-leak guard would be bypassed
```

结论：**失败**。

这说明 rollout artifacts 没把 leak monitor payload 带进 trajectory metadata，A7 guard 实际不可用。需要回到 `rollout.py` / `trajectory_adapter.py` 查 payload 传递。

### 6.3 train 过程异常

常见环境问题处理方向：

- vLLM/TRL import mismatch：看 `phase6/art/model_config.py` 的 compat shim 是否生效。
- ART readiness probe 失败：看 `model.register(... _openai_client_config host=127.0.0.1)` 是否同步。
- simulator server 起不来：看 `$RUN_DIR/logs/sim_vllm_server.log`。
- CUDA OOM：降低 `SIM_GPU_UTIL`、`GROUP_SIZE_K`，或启用/调整 `DEDICATED` 和 `SIM_GPU_ID`。
- NLI local 模型问题：如果有 `NLI_ENDPOINT` 可用，改走 HTTP NLI；否则确认 server 原先 accepted run 的 NLI 配置。

---

## 7. 成功判据

这次 2-step run 只有同时满足以下条件，才算通过：

1. 进程正常结束，`summary.json` 存在，内容类似：

```json
{
  "status": "train_completed"
}
```

2. 日志没有：

```text
simulator opening leak detected
Phase 6 rollout monitoring payload missing
```

3. W&B/ART logs 中能看到 train 监控指标，包括至少部分：

```text
train/rollout/strict_success_rate
train/rollout/hard_violation_rate
train/rollout/format_failure_rate
train/rollout/completion_tokens_mean
train/rollout/truncated_rate
train/rollout/loan_repayment_query/strict_success_rate
train/simulator/leak_opening_events
train/dynamic_filter/kept_groups
train/dynamic_filter/dropped_groups
train/dynamic_filter/drop_rate
```

4. W&B/ART logs 中能看到 val 指标，包括：

```text
val/strict_success
val/hard_violation
val/format_failure
```

以及最好能看到 A7 val summary：

```text
val/rollout/strict_success_rate
val/rollout/hard_violation_rate
val/rollout/format_failure_rate
val/simulator/leak_opening_events
```

5. `simulator/leak_opening_events` 必须恒为 0。

6. 记录 ART backend.train 实际暴露的 Layer 1 metric key 名，尤其寻找：

```text
kl / kl_to_ref / approx_kl / policy/kl
entropy
policy_loss / loss
grad_norm
clip_ratio
learning_rate / lr
reward_mean
reward_std
```

实际 key 取决于 ART/TRL 版本；请把真实 key 回报给用户，后续要回填 spec O5。

---

## 8. 跑完后收集证据

请在 server 上执行并整理输出：

```bash
cd /root/agentic-gov

echo "RUN_DIR=$RUN_DIR"
tail -200 "$RUN_DIR/logs/driver.nohup.log"
echo "--- summary.json ---"
cat "$RUN_DIR/summary.json" || true
echo "--- files ---"
find "$RUN_DIR" -maxdepth 3 -type f | sort
```

如果 simulator server 有独立 log：

```bash
tail -120 "$RUN_DIR/logs/sim_vllm_server.log" || true
```

如果失败，请同时收集：

```bash
nvidia-smi || true
ps aux | rg 'vllm|phase6.art.minloop_launcher|art' || true
```

---

## 9. 你最终要给用户的结论模板

请按这个结构回复用户：

```markdown
## CUDA A7 minloop 结论

结论: PASS / FAIL
RUN_DIR: ...
PID/退出状态: ...

### 关键证据
- summary.json: ...
- leak_opening_events: ...
- payload missing guard: 未触发 / 触发
- train A7 metrics: 已出现 / 缺失，列举 key
- val metrics: 已出现 / 缺失，列举 key
- ART Layer 1 metrics key: 列举真实 key

### 日志摘录
```text
...
```

### 判断
- 是否可以进入更大规模训练: 是/否
- 如果否，最小修复建议: ...
```

---

## 10. 若需要最小修复，优先级

如果 run 失败，按这个顺序定位：

1. **同步不完整**：先对照第 3 节 `rg` 检查。
2. **环境/路径错**：检查 `MERGED_AGENT`、`SIM_BASE`、`SIM_LORA`、`ART_SRC`、`PYTHON_BIN`。
3. **simulator server 起不来**：看 `sim_vllm_server.log`。
4. **ART/vLLM import 或 readiness**：看 `model_config.py` shims 和 `127.0.0.1` register config 是否生效。
5. **monitor payload missing**：查 `rollout.py` 产物到 `trajectory_adapter.py` metadata 的传递。
6. **opening leak > 0**：不要绕过，提取对应 rollout/task，回报为 harness/simulator 回归问题。
7. **OOM**：再考虑降低 `GROUP_SIZE_K` 或调整 GPU 分配。

---

## 11. 本次不要做的事

- 不要启动长时间正式训练。
- 不要为了让 run 过而禁用 leak guard。
- 不要把 val 分支关掉来规避错误。
- 不要修改 reward 权重或 simulator 行为。
- 不要提交/推送代码，除非用户明确要求。

本 handoff 到此结束。同步由用户完成；你只负责 CUDA server 运行验证、监控与结论。
