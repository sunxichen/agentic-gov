# Experiment Note 017: Phase 6 full-run readiness ensure

> Date: 2026-06-21
> Scope: implement `handoff/handoff-phase6-grpo-fullrun-readiness-20260618.md` code-side readiness items and run adjudicator throughput probe.

## Code readiness changes

- B1: `phase6/art/minloop_launcher.py` now supports `USE_ADJUDICATOR=1` and constructs `CachedAdjudicator(OpenAIAdjudicator(...))` from env only.
- B2: `phase6/art/rollout.py` moves blocking reward computation (`attach_reward_breakdown`: local NLI + LLM adjudicator) into `asyncio.to_thread`; `RolloutConfig.reward_limiter` provides an optional semaphore.
- B2 hardening: `src/agentic_gov/reward/cache.py` is thread-safe and writes cache JSON via atomic replace.
- B4 hardening: `OpenAIAdjudicator` supports request retries/backoff for retryable transport/rate-limit/server errors; timeout is configurable.
- B4: added `phase6/art/bench_adjudicator.py` for DeepSeek/OpenAI-compatible throughput probes.
- B3: launcher supports `TASK_TYPE=all`/empty as full task pool and empty `MAX_TRAIN_TASKS` as unbounded; val params and seed are env-exposed.
- S2: `train_grpo` calls `model.delete_checkpoints(best_checkpoint_metric="val/strict_success")` on a configurable interval when available.
- S6: leak monitor metrics receive the ART/W&B run object so `simulator/leak_opening_events` is logged to dashboard.
- S7: contrast-pair subsampling is pair-aware; canonical A/B and naturalized A/B are kept or dropped together.

## Local validation

```bash
uv run ruff check .
uv run mypy
uv run pytest tests/phase6 -q
uv run pytest -q
```

Results:

- `ruff`: pass
- `mypy`: pass (`219 source files`)
- `tests/phase6`: `31 passed`
- full pytest: `1430 passed, 7 warnings` (warnings are existing torch JIT deprecations)

## Adjudicator throughput probe

Command shape (API key loaded from local `.env`, not printed):

```bash
uv run python -m phase6.art.bench_adjudicator --env-file .env --requests 24 --concurrency 1,4,8 --timeout 30 --output tmp/adjudicator_bench_20260621.json
uv run python -m phase6.art.bench_adjudicator --env-file .env --requests 96 --concurrency 3 --timeout 30 --output tmp/adjudicator_bench_c3_96_20260621.json
uv run python -m phase6.art.bench_adjudicator --env-file .env --requests 96 --concurrency 4 --timeout 30 --output tmp/adjudicator_bench_c4_96_retry2_20260621.json
```

Model: `deepseek-v4-flash`; endpoint configured via `.env`.

| concurrency | requests | ok | errors | error_rate | wall_s | throughput_rps | p50_s | p95_s | max_s | verdict |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 24 | 24 | 0 | 0.0% | 86.88 | 0.276 | 2.63 | 8.05 | 13.54 | usable but slow |
| 4 | 24 | 24 | 0 | 0.0% | 18.75 | 1.280 | 2.76 | 5.59 | 6.40 | pass |
| 8 | 24 | 24 | 0 | 0.0% | 23.36 | 1.027 | 2.71 | 15.55 | 16.61 | fail: tail latency |
| 3 | 96 | 96 | 0 | 0.0% | 118.81 | 0.808 | 2.60 | 7.07 | 24.98 | conservative pass |
| 4 | 96 | 96 | 0 | 0.0% | 90.60 | 1.060 | 2.46 | 7.82 | 23.60 | recommended pass |

One earlier 96-request C=4 run produced 95/96 ok (`1.04%` parse/required-key failure), but an immediate repeat with the same parameters was 96/96 ok. Treat C=4 as acceptable with monitoring; fall back to C=3 if production run sees >1% adjudicator failures.

## Recommended initial full-run env deltas

```bash
USE_ADJUDICATOR=1
ADJUDICATOR_TIMEOUT=30
ADJUDICATOR_REQUEST_RETRIES=3
ADJUDICATOR_MAX_CONCURRENCY=4
TASK_TYPE=all
MAX_TRAIN_TASKS=
DEDICATED=1
SIM_GPU_ID=2
SIM_GPU_UTIL=0.6
NLI_DEVICE=cuda:2
CHECKPOINT_CLEANUP_INTERVAL_STEPS=1
CHECKPOINT_CLEANUP_METRIC=val/strict_success
```

If adjudicator tail latency or JSON failures spike, set `ADJUDICATOR_MAX_CONCURRENCY=3` and rerun a 2-step probe before resuming full GRPO.

---

## Appendix: GRPO readiness 3-GPU CUDA run (2026-06-22, 回填)

> 相关：`handoff/handoff-phase6-grpo-fullrun-readiness-20260618.md`（B1–B4, S1–S7）、
> `docs/experiment-notes/018-...md`（adjudicator 压测结论）、
> `scripts/phase6_grpo_readiness_run.sh`（本次启动脚本）、
> `phase6/runs/grpo_readiness_3gpu_20260622_114320/`（run 产物）。

### 环境

- CUDA server：3× RTX 4090 48G（本次由 2 卡升级到 3 卡，S1 三卡拓扑首次可验证）。
- Python：`OpenPipe-ART-main/.venv/bin/python`（训练栈，torch 2.11 + unsloth + art）；
  simulator/agent inference vLLM 走 `OpenPipe-ART-main/vllm_runtime/.venv`（vLLM 0.20.2rc1）。
- 配置：`MODE=train TRAIN_STEPS=2 GROUPS_PER_STEP=2 GROUP_SIZE_K=4 TASK_TYPE=all MAX_TRAIN_TASKS=(空)
  MAX_VAL_TASKS=(空) DEDICATED=1 SIM_GPU_ID=2 SIM_GPU_UTIL=0.6 NLI_DEVICE=cuda:2
  USE_ADJUDICATOR=1 AGENTIC_GOV_ADJUDICATOR_MODEL=deepseek-v4-flash
  ADJUDICATOR_MAX_CONCURRENCY=4 ADJUDICATOR_TIMEOUT=30 ADJUDICATOR_REQUEST_RETRIES=3
  CHECKPOINT_CLEANUP_INTERVAL_STEPS=1 CHECKPOINT_CLEANUP_METRIC=val/strict_success`。

### 结论：**PASS** —— 可进入正式全量 GRPO。

`summary.json = {"status": "train_completed"}`，退出码 0，三卡显存峰值均 <48G、无 OOM，
GPU 正常释放（teardown 残留进程为已知良性 ART 收尾竞态，note 016 §4，已 kill）。

### Readiness 项逐条核对

| 项 | 状态 | 证据 |
|---|---|---|
| **B1 adjudicator 接入** | PASS | `adjudicator_cache.json` 27 条唯一请求，全 `deepseek-v4-flash`、`finish_reason=stop`；reward 跑通（`r_disclosure` 有非 1 值，如 step0 val `reward=0.7438`） |
| **B2 to_thread 异步化** | PASS | 8 条 rollout gather 未被 reward 串行卡死；CachedAdjudicator 线程安全（无损坏） |
| **B3 全量参数 + val bucket assert** | PASS | `TASK_TYPE=all MAX_VAL_TASKS=(空)` 触发 `assert_val_covers_phase6_buckets`（未抛错 = val 覆盖 loan+Escalate 桶） |
| **B4 adjudicator 压测** | PASS | 见 note 018：C_use=4，burst makespan=105s < 300s 窗口 |
| **S1 三卡拓扑** | PASS | GPU0=trainer 17.6G，GPU1=agent inference 44.8G，GPU2=sim 29.8G + NLI~1G，均 <48G |
| **S2 checkpoint 清理** | PASS | `checkpoints/` 只留 `0000`+`0001`（best+最近）；`Adapters before/after cleanup` 日志可见 |
| **S3 val 采样量** | 部分 | `VAL_GROUPS_PER_STEP=4`（K=1 → 4 条/val）；正式 run 应调大并降频（见下） |
| **S5 NLI→GPU** | PASS | `NLI_DEVICE=cuda:2`，与 sim 同卡未抢崩，reward 数值正常 |
| **S6 leak→wandb** | PASS | wandb offline run 二进制含 `train/simulator/leak_opening_events` 等 5 个 leak key；guard 恒 0（run 完成 = 未触发 RuntimeError） |
| **S7 pair-aware 子采样** | PASS（本机测） | note 017 已述代码落地；本次 `TASK_TYPE=all` 全量池不采样，pair 天然完整 |
| **§5 rollout↔episode_runner parity** | PASS（本机测） | 47/47 `tests/phase6` green（含 parity 夹具） |

### ART Layer 1 metric key（`history.jsonl`，4 行：step0/1 × train/val）

- `loss/train`、`loss/grad_norm`、`loss/entropy`、`loss/learning_rate`
- `train/{reward, reward_std_dev, strict_success, hard_violation, format_failure}`
- `train/dynamic_filter/{kept_groups, dropped_groups, drop_rate, skipped_all_groups}`
- `val/{reward, reward_std_dev, strict_success, hard_violation, format_failure}`
- **仍无** `kl/approx_kl/policy_loss/clip_ratio`（与 note 016 §2 一致）→ 靠 `loss/entropy`+`grad_norm`+val 兜底。
- step0：`train/reward=0.7375, reward_std_dev=0, drop_rate=1.0`（整组丢弃，无梯度）；
  step1：`train/reward=0.7312, reward_std_dev=0.0108, loss/train=0.0205`（保留 1 组，3 梯度步）。

### 本次新发现并修复的 1 个 Blocker（代码侧）

**`model_config.register_model_with_backend` 未把 `max_lora_rank` 透传到 split vLLM inference server。**
现象：ART `.venv`（split vLLM 0.20）下 agent inference vLLM 子进程启动即
`LoRA rank 128 is greater than max_lora_rank 16` 退出码 1。
根因：`InitArgs.max_lora_rank` 只喂 trainer（unsloth），dedicated vLLM runtime 的 `max_lora_rank`
来自 `OpenAIServerConfig.engine_args`，而 `register_model_with_backend` 此前只传了 `server_args.host`。
修复：`register_model_with_backend` 的 `openai_server_config` 增加
`"engine_args": {"max_lora_rank": model_config.max_lora_rank}`。
（旧 a7 run 用 conda env 的进程内 vLLM 0.17，不走 dedicated runtime，故未暴露此缺口。）
**此修复是正式全量训练在 split-venv 下的前置必要条件。**

### 正式全量 GRPO 前的最后建议

1. **S3 val 采样量**：正式 run 调大 `VAL_GROUPS_PER_STEP`（覆盖整个 val 池或每桶足量）、
   `VAL_INTERVAL_STEPS=5–10`，避免 4 条样本的 `val/strict_success` 噪声带偏 best-checkpoint。
2. **S4 K/G 显存探针**：按阶梯放大 `GROUP_SIZE_K 4→8`、`GROUPS_PER_STEP 2→4→8` 各跑 1–2 step，
   记录三卡峰值显存与单 step 墙钟；本次 K=4/G=2 三卡峰值 {17.6, 44.8, 29.8}G 余量充足。
3. **D1 超参定稿**：起点 `K=4 lr=1e-5`，按 S4 探针定 `(K, groups_per_step)`；GRPO 无可见 KL，
   若 ART/TRL `train()` 支持 `beta`(KL 系数) 则明确设定（按钉定版本 API 核对）。
4. **D3 版本钉选**：把 server `OpenPipe-ART-main/.venv` 的 ART/TRL/vLLM/unsloth 精确版本钉进 spec O5。
5. **长任务编排**：`nohup` 后台；`HANG_DUMP_SECS=600–900`（保留卡死诊断）；演练异常退出回收（确认无孤儿 vLLM）。
6. **adjudicator 监控**：正式 run 若 `>1%` adjudicator 失败，降 `ADJUDICATOR_MAX_CONCURRENCY=3` 并重跑 2-step 探针。

---

## 附录 B: S4 K/G 探针 + NLI 修复 + 墙钟外推 + D1 定稿 (2026-06-22)

### S4 探针结果

3-GPU 拓扑: `DEDICATED=1 SIM_GPU_ID=2 NLI_DEVICE=cpu` (trainer=GPU0, inference=GPU1, sim=GPU2, NLI=CPU).

| 配置 | K | G | 轨迹/步 | gather(s) | train(s) | 总/步(s) | GPU0峰值 | GPU1峰值 | GPU2峰值 | 判定 |
|------|---|---|---------|-----------|----------|---------|---------|---------|---------|------|
| k4g4 | 4 | 4 | 16      | ~92       | 14       | ~106    | 18.4G   | 45.2G   | 32.5G   | PASS |
| k8g4 | 8 | 4 | 32      | ~109      | 37       | ~146    | 26.9G   | 45.2G   | 32.5G   | PASS |
| k8g8 | 8 | 8 | 64      | 164.5     | 79       | 243.5   | 26.9G   | 45.2G   | 29.8G   | PASS |

- 所有配置三卡峰值均 < 48G, 无 OOM 风险.
- k8g8 gather 164.5s = 2.57s/轨迹 (vLLM 高并发); train 79s (56 微批 × 1.42s).
- val 步 (VAL_GROUPS=2, K=8, 16 轨迹): 6.46s.

### NLI mDeBERTa dtype 崩溃根因与修复 (Blocker)

**现象**: K=8/G=8 (64 并发 rollout) 时 mDeBERTa forward 崩溃 `RuntimeError: mat1 and mat2 must have the same dtype, but got Float and Half`, 崩溃点在 `DisentangledSelfAttention.disentangled_attention_bias` → `query_proj(rel_embeddings)`. K≤32 不触发.

**根因**: 本地 mDeBERTa 快照以 `torch_dtype=float16` 存储 (`config.json` 明确标注). DeBERTa-v2 的 DisentangledSelfAttention 在 forward 中构造的相对位置中间张量使用默认 dtype (float32), 与 float16 模型权重混算即报错. 在 GRPO 管线中, trainer 侧 mixed-precision autocast 状态通过 `asyncio.to_thread` 的线程池复用泄漏到 NLI forward, 将部分中间张量精度污染, 64 并发时触发概率显著升高. `threading.Lock` 串行化 forward 不足消除此问题 (锁已串行但 dtype 污染是时序竞争, 非并发度问题). `NLI_DEVICE=cpu` 单独亦不足消除 (模型本身 float16 + 中间张量 float32 不匹配).

**修复** (`src/agentic_gov/verifier/nli.py`):
1. `_load()`: `AutoModelForSequenceClassification.from_pretrained(..., torch_dtype=torch.float32)` — 强制 float32 加载, 消除所有 dtype 不匹配路径. 模型 ~1.1GB fp32, 对 CPU/GPU 内存预算可忽略.
2. `check()`: `with torch.autocast(device_type=model.device.type, enabled=False)` — 显式禁用 autocast, 防止 trainer 侧 autocast 泄漏.
3. 保留 `threading.Lock` 作为额外安全层.

**验证**: k8g8 修复后 PASS (64/64 轨迹零异常, train 56/56 微批完成, `train_completed`). 47/47 `tests/phase6` green.

**专家意见**: 专家确认根因是 autocast 时序竞争而非并发度, 推荐 `NLI_DEVICE=cpu` 消崩. 实际修复为 `torch_dtype=float32` + autocast 禁用 (比单纯 CPU 设备更彻底, 同时解决 float16 模型本身的 dtype 不匹配).

### 孤儿 vLLM 回收演练

- 启动 smoke run → 30s 后 SIGKILL 主进程 → 检查: 无孤儿 vLLM 进程, 三卡 GPU 显存归零.
- DEDICATED=1 架构下 vLLM 为子进程, 父进程被 kill 后子进程自动终止.

### 墙钟外推表

基于 S4 探针实测单步时间, 线性外推全量训练总墙钟:
- 训练池 3641 场景, 验证池 199 场景 (S3).
- val 步时间按 16 轨迹 6.46s 线性外推: K=8/199 组/1592 轨迹 ≈ 642s ≈ 10.7 min (保守估计, 实际可能因 vLLM 批处理更优).

**K=8, G=8 (推荐配置, per_train_step=243.5s=4.06min, per_val_step≈11min):**

| TRAIN_STEPS | VAL_INTERVAL | val次数 | 训练总时 | 验证总时 | 总墙钟 |
|-------------|-------------|---------|---------|---------|--------|
| 100         | 10          | 10      | 6.8h    | 1.8h    | 8.6h   |
| 200         | 10          | 20      | 13.6h   | 3.7h    | 17.3h  |
| 500         | 10          | 50      | 33.9h   | 9.2h    | 43.1h  |

**K=8, G=4 (备选配置, per_train_step=146s=2.43min, per_val_step≈11min):**

| TRAIN_STEPS | VAL_INTERVAL | val次数 | 训练总时 | 验证总时 | 总墙钟 |
|-------------|-------------|---------|---------|---------|--------|
| 100         | 10          | 10      | 4.1h    | 1.8h    | 5.9h   |
| 200         | 10          | 20      | 8.1h    | 3.6h    | 11.7h  |
| 500         | 10          | 50      | 20.3h   | 8.9h    | 29.2h  |

### D1 超参定稿

```bash
# === D1: 正式全量 GRPO 超参 (2026-06-22 定稿) ===
export MODE=train
export GROUP_SIZE_K=8
export GROUPS_PER_STEP=8
export TRAIN_STEPS=200          # 首轮: ~17h; 按 val 曲线决定是否延长
export LR=1e-5
export VAL_INTERVAL_STEPS=10
export VAL_GROUPS_PER_STEP=199  # 全量 val 池 (S3)
export SEED=20260609
export TASK_TYPE=all             # 全量训练池 (3641 场景)
export MAX_TRAIN_TASKS=          # 空 = 不限
export MAX_VAL_TASKS=            # 空 = 不限

# === 拓扑 ===
export DEDICATED=1 SIM_GPU_ID=2 SIM_GPU_UTIL=0.6
export NLI_DEVICE=cpu            # mDeBERTa float32 on CPU (dtype fix)
export MAX_LORA_RANK=128 INCLUDE_LORA_CONFIG=1 MAX_SEQ_LENGTH=8192

# === Adjudicator ===
export USE_ADJUDICATOR=1
export ADJUDICATOR_MAX_CONCURRENCY=4

# === Checkpoint & 监控 ===
export CHECKPOINT_CLEANUP_INTERVAL_STEPS=1
export CHECKPOINT_CLEANUP_METRIC=val/strict_success
export HANG_DUMP_SECS=600
export ART_PROJECT=agentic-gov-phase6-fullrun

# === KL penalty (ART unsloth path, LoRA-disable ref, 零额外显存) ===
export KL_PENALTY_COEF=0.04      # GRPO 标准 KL 系数; metric: loss/kl_policy_ref

# === wandb ===
# report_to=wandb + log_completions=True 已硬编码在 model_config.py
# completions table 可见 prompt+response, 用于检测 reward hacking / mode collapse
# 切换 online: 把 .env 中 WANDB_MODE 改为 online (安全: 仅上传数值指标+生成样本)

# === Rollout ===
export MAX_TURNS=8 AGENT_MAX_TOKENS=1024 AGENT_MAX_CONCURRENT_REQUESTS=4
```

**决策依据**:
- K=8/G=8: S4 探针确认 3 卡峰值 {26.9, 45.2, 29.8}G < 48G, 单步 4.06 min.
- TRAIN_STEPS=200: 首轮 17h 可过夜完成; 3641 场景 / 8 组/步 = 455 步一轮 epoch, 200 步 ≈ 0.44 epoch, 按 val 曲线决定是否延长.
- NLI_DEVICE=cpu: mDeBERTa float32 + autocast 禁用, 确定消崩; CPU ~150ms/call 被 rollout 异步吸收, 对墙钟零影响.
- LR=1e-5: 探针中 loss/grad_norm 稳定 (0.06–0.22), 未发散.
- KL_PENALTY_COEF=0.04: ART unsloth 路径的 KL-penalized advantage adjustment. LoRA 模式下禁用 adapter 即得 reference logprobs, 零额外显存. metric `loss/kl_policy_ref` 自动写入 wandb. 补偿此前无 KL 监控的缺口, 检测 policy collapse.
- wandb completions: `report_to=wandb` + `log_completions=True` 在 model_config.py 中硬编码. TRL GRPOTrainer 按 `logging_steps` 间隔采样 prompt+response 上传 wandb Table, 用于检测 reward hacking / mode collapse. 首轮开, 稳定后可关.
