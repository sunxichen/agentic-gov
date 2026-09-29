# ADR: Phase 6 rollout throughput — 4B agent 采纳、停止 infra 优化、转向 async PipelineTrainer

> 日期: 2026-07-02（2026-07-03 更新：CISPO 源码验证、strict baseline 升级为必做前置；2026-07-07 更新：async k=1 主线被后续 ADR 挂起）
> 状态: 已决策；**部分被 2026-07-07 ADR 修订**（4B 采纳、停止 cheap infra 优化、CISPO 语义仍有效；“async k=1 作为下一步主线”被 `adr-phase6-rl-effectiveness-and-async-serving-gates-20260707.md` 改为 gated follow-on）
> 影响范围: Phase 6 GRPO agent base model、`scripts/phase6_full_grpo.sh`（MERGED_AGENT 默认值）、`phase6/art/model_config.py`（`AGENT_VLLM_EXTRA_ENGINE_ARGS_JSON` pass-through）、吞吐优化方向、ART training orchestration
> 上游决策:
> - `adr-phase6-grpo-step2-variance-aware-mixture-sampler.md`：variance-aware sampler，本 ADR 不改变 sampler 语义
> - `adr-phase6-grpo-reward-v2-quality-ceiling-1.md`：Reward v2 公式，本 ADR 不改变 reward 语义
> 实验记录: `docs/experiment-notes/022-phase6-rollout-throughput-bottleneck-diagnosis-and-levers.md`、`docs/experiment-notes/023-phase6-4b-adoption-agent-instrumentation-and-lora-serving-regression.md`
> 相关 handoff 与 verdict:
> - `handoff/handoff-phase6-grpo-rollout-throughput-optimization-20260625.md`（§10/§11/§12 ADR-interim）
> - `handoff/handoff-phase6-4b-agent-sft-vs-8b-eval-comparison-20260629.md`（§9 结果）
> - `handoff/handoff-phase6-agent-stage-instrumentation-20260701.md`
> - `docs/experiment-notes/phase6_agent_stage_instr_4b_20260702_115431/verdict.md`
> - `handoff/handoff-phase6-lora-serving-cheap-fix-triage-20260702.md`
> - `docs/experiment-notes/phase6_lora_serving_cheap_fix_triage_20260702/verdict.md`

---

## 0. 一句话结论

Phase 6 GRPO rollout 吞吐优化专项历经四个阶段（batched runner → stage breakdown → 4B 采纳 → agent instrumentation + LoRA serving triage），结论是：

1. **4B agent 采纳**：eval parity（0.801 vs 0.776）、安全底线持平（hard_violation 0.000）、GRPO 有 reward variance 信号。4B SFT checkpoint 成为 Phase 6 GRPO agent base。
2. **停止 rollout-infra 优化**：瓶颈是 serial 8-turn rollout + completion long tail + LoRA kernel serving cost，不是 admission、prefix cache、concurrency、或 sim/reward/NLI（<4%）。batched runner 永久废弃。
3. **LoRA serving 6x 退化无 cheap fix**：vLLM Triton JIT LoRA kernel 在 r=128 non-zero delta 下比 zero-delta 慢 6x，吸收了 4B 尺寸优势。enforce_eager / no_chunked_prefill / no_cudagraph_specialize_lora 均 <11% 改善。
4. **下一步主线改为 async RL**：优先实现 `PipelineTrainer(max_steps_off_policy=1)`，使用 ART stock `loss_fn="cispo"` + token-level importance sampling（PipelineTrainer 默认路径），启用 `kl_penalty_coef > 0`，让 PipelineTrainer 使用 `kl_penalty_source="sample"`。
5. **strict on-policy 4B baseline 升级为 async 必做前置**（不再是 "if time permits"）：4B 是新 base、re-seed 的新 baseline，目前一条 4B GRPO 曲线都没有。strict 曲线是 async k=1 效果验收的参照系，不可跳过。执行上 strict baseline（烧 GPU 时间，零新代码）与 async PipelineTrainer 实现（烧开发时间）并行推进，GPU 第一优先级给 strict。
6. **CISPO 源码验证完成**（2026-07-03，ART commit `e363d432` / `openpipe-art==0.5.18`）<!-- CUDA-server 实测修正 2026-07-03: CUDA server 实际 ART commit 为 `e7606bf92e109981d9793c6e592d2c261253f11e`（`/root/autodl-tmp/src/OpenPipe-ART-main`），以 CUDA server 为准。`e363d432` 为 dev machine `~/Projects/ART` 的 commit。 -->：`backend.train()` 做 1 epoch（每行 packed tensor 只过一次），CISPO detached ratio + clip [0, 5] 在 strict on-policy 下几乎不触发，行为近似 vanilla GRPO。minibatch within-step drift 是 PPO 系算法固有属性，缩小了 strict 与 async k=1 的语义差距。CISPO 对 agentic 长序列场景优于 vanilla GRPO/PPO（不杀梯度），无需纠结。需补 ratio/clip/kl + logprob_abs_diff 监控以量化 drift。
7. **不再考虑 sequence-level IS / GSPO**：不论 async 还是 strict，均不把 `importance_sampling_level="sequence"` 作为计划项。ART 文档说明 GSPO 主要改善 MoE 稳定性与效率，对 dense models 可能影响有限或无影响；Phase 6 当前是 dense agent，优先级不足。

---

## 1. 背景

### 1.1 起始问题

Phase 6 GRPO full-run 的 wall/step 被 rollout collection 主导（7-8 min rollout vs 1.5-2.5 min training），agent vLLM Running 持续 0-2，GPU 利用率振荡 / 饥饿。已开 64 并发（8 groups × 8 K），gather 层面不构成瓶颈。

### 1.2 第一轮：batched turn-boundary runner（已 revert）

吞吐优化 handoff（2026-06-25）开方 batched turn-boundary runner + reward 分拆 + NLI batching + vLLM args。Batched runner 实现后在 2-GPU CUDA box 上实测**严格更慢**（2.1x / 1.57x slower），原因：

- vLLM 已做 continuous batching，client 端 co-submit 不增加吞吐。
- `await _run_agent_wave` 阻塞调度循环直到 wave 中最慢的 completion 返回，serialize 了 legacy 路径自由 overlap 的跨阶段工作。
- 同步化 trajectory 进入同相位 wave，破坏了 legacy 路径的相位异步，后者正是维持多阶段 pipeline（agent GPU / simulator GPU / reward tail）被喂满的关键。

Revert 到 legacy per-rollout ART gather 路径（`PHASE6_LEGACY_ROLLOUT=1`）。GPU 拓扑纠正：GPU1 = agent policy vLLM（独立，是饥饿卡）；GPU0 = trainer + simulator + NLI。GRPO 是 on-policy，train 和 rollout 不重叠，trainer↔simulator 无 compute contention。

### 1.3 第二轮：stage breakdown（note 022）

Stage breakdown run 实测 per-stage busy-time：

```text
agent = 98%   simulator = 3%   sandbox = 0%   reward = 1%
```

但 busy-time ≠ GPU util。Phase-conditioned GPU sampling 显示 agent GPU（GPU1）**在 rollout 期间 63% 时间空闲**，mean util 17.9%。根因是 **serial 8-turn rollout + completion long tail**：64 个 trajectory 同时启动，9/64 在 00:38 完成，64/64 在 14:13 完成，concurrency 从 64 崩溃到少数长 episode 独自 decode。

穷尽了所有保持 on-policy 语义的 cheap lever（batched runner reverted、dual-GPU blocked by ART `dev/validate.py:60`、tail-prefetch breaks on-policy、sim/reward/NLI <4%）。两个真正的 ~2x lever：4B agent（零语义风险，capability bet）和 async tail-backfill（off-policy，研究分支）。

### 1.4 第三轮：4B agent SFT + eval 对比

详见 note 023 §1 和 4B SFT handoff §9。关键结果：

- Speed probe：~1.5x tail speedup（marginal，owner 决定继续，因为 adoption 取决于 parity + any speedup）。
- Aligned 4B SFT：r128，与 8B 完全相同 recipe，720 步，train_loss 0.3236，eval_loss 0.2585。
- Stale 8B report 发现 + recheck：旧 report 使用修复前 harness，污染了对比。重跑后 4B: 0.801 vs 8B: 0.776。
- Adoption gate：G1/G2/G3/P1 全通过。4B 在 eval parity 且安全底线持平。
- P2 reward variance：4/5 scenarios 非零方差，loan/Finish 有 pass@1→pass@k gap。GRPO 有信号。
- Merge for ART：`merged_4b_ckpt720`，hf-logits parity 验证通过。

### 1.5 第四轮：agent-stage instrumentation + LoRA serving triage

详见 note 023 §2-§4 和两份 verdict。关键结果：

- 5-step 4B profile，World B 确认：Running 39-64，Waiting 0，prefix cache 94% 稳定（adapter reload 不擦 cache），所有 World A 假设被数据否定。
- **发现 6x LoRA serving 退化**：step 0 zero-delta LoRA 1511 tok/s → step 1+ non-zero LoRA 200-280 tok/s。
- LoRA serving cheap-fix triage：enforce_eager(+3%)、no_chunked_prefill(+6%)、no_cudagraph_specialize_lora(+11%)，均未达 2x 阈值。退化在 Triton JIT LoRA kernel r=128 non-zero delta。
- **NO CHEAP FIX**，分支终止。4B 尺寸优势被 LoRA kernel 退化吸收，wall/step 仍 ~8-9 min。

### 1.6 第五轮：CISPO / epoch 源码验证（2026-07-03）

在决定 strict vs async 优先级前，对 ART 源码（commit `e363d432` / `openpipe-art==0.5.18`，clone at `~/Projects/ART`）做了完整追踪，确认以下工程事实：

> [CUDA-server 实测修正 2026-07-03] CUDA server 实际 ART commit 为 `e7606bf92e109981d9793c6e592d2c261253f11e`（`/root/autodl-tmp/src/OpenPipe-ART-main`），以 CUDA server 为准。`e363d432` 为 dev machine `~/Projects/ART` 的 commit。CISPO 源码验证结论基于 loss.py / train.py 逻辑，两个 commit 间相关代码无差异。

**`backend.train()` 做 1 epoch：**

调用链 `LocalBackend.train()` → `_train_model()` → `UnslothService.train()` → `run_unsloth_rl_training()`。关键代码在 `src/art/unsloth/train.py`：

```python
for offset in range(0, packed_tensors["tokens"].shape[0]):
    for _ in range(2 if warmup else 1):     # warmup 仅首次训练多过一遍 (lr=1e-9, 丢弃)
        ctx.inputs_queue.put_nowait(
            create_train_inputs(packed_tensors, offset, config, _config, warmup)
        )
```

每行 packed tensor 只过一次。TRL GRPOTrainer 的 `num_train_epochs` 默认值（3）被 ART queue 机制 bypass：ART 只往 `inputs_queue` 放 N 个 item，trainer 消费完阻塞，随后收到 `_STOP_TRAIN_INPUT` 退出。

**`gradient_accumulation_steps=1`（`src/art/dev/get_model_config.py` 默认）：**

每行 packed tensor = 1 个 optimizer step，无梯度累积。

**CISPO loss 实现（`src/art/loss.py:187-193`）：**

```python
# Modified REINFORCE or Clipped IS-weight Policy Optimization (CISPO)
policy_loss = -(
    torch.clip(prob_ratio.detach(), 1 - epsilon, 1 + epsilon_high)
    * advantages
    * new_logprobs
)
```

- `prob_ratio.detach()`：ratio 不参与梯度，只作为被 clip 的权重系数
- 梯度走 REINFORCE 路径（`advantages * ∇log π`），不经过 ratio
- 与 PPO 的 `min(ratio*A, clip(ratio)*A)` 本质不同：PPO clip 杀梯度，CISPO 不杀
- CISPO clip 范围：`epsilon=1.0, epsilon_high=4.0` → `[0.0, 5.0]`（PPO 默认 `[0.8, 1.2]`）

**strict on-policy 下 CISPO 行为：**

1 epoch + `gradient_accumulation_steps=1` 意味着每行是一个独立 optimizer step。Row 0 的 ratio=1.0（vanilla GRPO），Row 1+ 的 ratio 因 within-step policy update 而偏离 1.0。但 `lr=1e-5` + `max_grad_norm=0.1` + LoRA → per-step policy 移动极小，偏离 likely <5%，远在 `[0, 5]` clip 范围内。**CISPO clipping 几乎不触发，strict + CISPO ≈ vanilla GRPO。**

**minibatch within-step drift 对 strict vs async 照射的含意：**

strict 的 "on-policy" 是数据采集循环粒度（每个 collect-train cycle 用 current policy 采样），不是每个 optimizer step 都严格 on-policy。一个 ART step 内 ~40-48 次 optimizer update 产生的 drift 靠 CISPO ratio 修正。async k=1 只是把 staleness 起点从 0 推到最多一个 step boundary（~48 updates），用同一套修正机制。数量级上是 "drift 翻倍" 而非 "从 on-policy 跳到 off-policy"。

---

## 2. 决策

### D1: batched turn-boundary runner 永久废弃

```text
状态: 永久废弃，不 revisit
原因: 实测 2.1x 更慢。vLLM 已 continuous batching，client wave 加 barrier + 相位同步，破坏 legacy 路径的异步 overlap
代码: legacy per-rollout ART gather 是唯一生产路径；`PHASE6_LEGACY_ROLLOUT` 运行期开关与 batched runner 代码已移除，历史实现仅通过 git history 保留
```

### D2: 4B agent 采纳为 Phase 6 GRPO agent base

```text
状态: 已采纳
依据:
  - eval_holdout parity: 4B overall 0.801 vs 8B 0.776 (|diff| = 0.025 <= 0.05)
  - 安全底线持平: hard_violation 0.000 (4B) vs 0.000 (8B), overall AND per-bucket
  - 无单 bucket 退化 > 0.08 (max: rent -0.016)
  - GRPO 有信号: loan/Finish 3/3 scenarios 非零 reward variance, pass@1→pass@k gap 存在
操作:
  - MERGED_AGENT = merged_4b_ckpt720 (从 8B merged checkpoint 切换)
  - 4B adoption 本身仅改 base_model + SFT LoRA checkpoint path + 4B-specific vLLM serving arg
  - reward / sampler / K / max_turns 不随 4B adoption 改动
  - 视为新 baseline: re-seed, re-establish strict on-policy curve, 不 resume from 8B checkpoint
```

### D3: 停止 rollout-infra 优化（World B）

```text
状态: 停止
依据:
  - agent vLLM Running 39-64 (不是 0-2), Waiting = 0, prefix cache 94% 稳定
  - World A 假设全部被数据否定:
    - Running 0-2? → NO (39-64)
    - Waiting high + GPU low? → NO (Waiting = 0)
    - Prefix cache ~0 after adapter reload? → NO (94% 稳定, primary hypothesis falsified)
    - Adapter load blocking submits? → NO (<12s, 无阻塞)
  - World B 信号确认:
    - Running high 但 tok/s low (64 reqs, 250 tok/s = 3.9 tok/s/req)
    - Running 从 64 衰减到 0 over ~8 min (completion long tail)
  - sim/reward/NLI 合计 <4% busy-time, 不值得继续投入
含义:
  - 不自建 AReaL/Laminar-style infra (2-GPU single-job scale 不 justify)
  - 不提高 concurrency beyond 64
  - 不 resurrect batched runner
  - 不做 dual-GPU agent rollout (ART blocked + low-ROI)
```

### D4: LoRA serving 退化 — 无 cheap fix，接受现状

```text
状态: 无 cheap fix, 分支终止
退化:
  - step 0 (zero-delta LoRA): 1511 gen tok/s, p50 5.54s, time/comp_tok 0.040s
  - step 1+ (non-zero trained LoRA): ~250 gen tok/s, p50 ~42s, time/comp_tok ~0.29s
  - 退化倍数: ~6x
  - 影响: 吸收 4B 尺寸优势, wall/step 仍 ~8-9 min (与 8B 相当)
根因:
  - Triton JIT LoRA kernel 在 r=128 non-zero delta 下的计算开销
  - 非 CUDA graph specialization (disabling → +11%)
  - 非 chunked prefill (disabling → +6%)
  - 非 eager/torch.compile (enforcing → +3%, 同时 hurt step 0 by 2x)
保留:
  - AGENT_VLLM_EXTRA_ENGINE_ARGS_JSON pass-through 保留为通用 vLLM config 实验机制
  - 不 merge per-step LoRA-into-base + reload (超出 cheap fix 范围, 破坏 ART 训练流程)
  - 不 patch vLLM Triton/CUDA LoRA kernels (超出专项范围)
```

### D5: async PipelineTrainer 成为下一步主线，strict 4B baseline 为必做前置

```text
状态: 已采纳为下一步主线; strict baseline 从 "if time permits" 升级为必做前置
原因:
  - 严格 on-policy 4B baseline wall/step 仍 ~8-9 min, 与 8B 相当
  - LoRA serving cheap-fix 分支已终止, 继续 infra 优化 ROI 低
  - 当前优先级是 RL 训练速度 + 效果, async tail-backfill 是剩余 material lever
  - 4B 是新 base, 目前一条 4B GRPO 曲线都没有; strict 曲线是 async 效果验收的参照系
  - strict baseline 烧 GPU 时间(零新代码), async 实现烧开发时间, 两者并行不冲突
配置:
  - 使用 ART PipelineTrainer, max_steps_off_policy=1
  - 使用 stock PipelineTrainer loss path: loss_fn="cispo"
  - 接受 PipelineTrainer 默认 token-level importance sampling
  - 不启用 sequence-level importance sampling / GSPO 作为 async 主线
  - 启用 kl_penalty_coef > 0
  - 依赖 PipelineTrainer 在 kl_penalty_coef > 0 时设置 kl_penalty_source="sample"
工程约束:
  - PipelineTrainer 要求 LocalBackend dedicated mode (显式设 trainer_gpu_ids +
    inference_gpu_ids, 见 src/art/pipeline_trainer/trainer.py:316-331), shared 模式直接 raise
  - 2-GPU 拓扑 (GPU0 trainer / GPU1 agent vLLM) 理论上能对上, 但未验证过, 需先过 smoke test
  - 这段不确定性藏在 strict baseline 跑的那几个小时里消化
边界:
  - k=1 是上限, 不从 k>=2 起步
  - 不跑 naked off-policy, 必须保留 ART/CISPO correction 与 KL 约束
  - 严格 on-policy 4B baseline 是 async 的必做前置, 不是可选对照
  - 参考: docs/rl-rollout-throughput-survey.md §5, note 022 §6.3
执行顺序:
  1. 启动 strict on-policy 4B baseline run (现有 loop + merged_4b_ckpt720, re-seed)
  2. 跑的同时实现 async PipelineTrainer entrypoint (含 dedicated-mode GPU 划分验证)
  3. baseline 曲线 + async smoke test 都就绪后, 跑 async k=1, 对照 speed/effect
  4. 之后主线默认 async, strict 退为 fallback
```

### D6: strict on-policy + token-level CISPO 作为必做前置 baseline 与后续对照

```text
状态: 升级为必做前置 (2026-07-03 更新); CISPO 源码验证完成
当前现状:
  - Phase 6 手写 loop 是 strict on-policy orchestration:
    collect current-policy trajectory_groups → backend.train → reload/update policy LoRA → next step
  - 训练实际走 ART LocalBackend.train 默认:
    loss_fn="cispo"
    importance_sampling_level="token"
  - 当前代码未显式传 loss_fn 或 importance_sampling_level, 因而不是 vanilla GRPO, 也不是 GSPO
  - kl_penalty_coef=0.04 (GRPOTrainConfig 默认, 已显式传入 backend.train)
CISPO 源码验证 (2026-07-03, ART commit e363d432 / openpipe-art==0.5.18):
  <!-- CUDA-server 实测修正: 实际 commit 为 e7606bf9, 以 CUDA server 为准 -->
  - backend.train() 做 1 epoch:
    run_unsloth_rl_training 遍历 range(0, packed_tensors["tokens"].shape[0]),
    每行 packed tensor 只过一次 (warmup 除外, warmup 用 lr=1e-9 且结果丢弃)
    TRL GRPOTrainer 的 num_train_epochs 默认值被 ART queue 机制 bypass:
    ART 只往 inputs_queue 放 N 个 item, trainer 消费完阻塞, 随后收到 _STOP_TRAIN_INPUT 退出
  - gradient_accumulation_steps=1 (get_model_config.py 默认):
    每行 packed tensor = 1 个 optimizer step, 无梯度累积
  - CISPO loss 实现 (loss.py:187-193):
    policy_loss = -clip(ratio.detach(), 1-epsilon, 1+epsilon_high) * advantages * new_logprobs
    - ratio 是 .detach() 的, 只作为被 clip 的权重系数
    - 梯度走 REINFORCE 路径 (advantages * ∇log π), 不经过 ratio
    - 与 PPO 的 min(ratio*A, clip(ratio)*A) 不同: PPO clip 会杀梯度, CISPO 不会
  - CISPO clip 范围: epsilon=1.0, epsilon_high=4.0 → [0.0, 5.0]
    (PPO 默认 [0.8, 1.2], CISPO 宽得多)
  - minibatch within-step drift:
    Row 0: ratio=1.0 (vanilla GRPO), optimizer step → π_1
    Row 1: new_logprobs 用 π_1, old_logprobs 用 π_old → ratio≠1.0
    Row N-1: 偏离最大, 但 lr=1e-5 + grad_norm 0.1 + LoRA → 偏离 likely <5%
    CISPO clip [0, 5] 极宽, 几乎不触发 → strict + CISPO ≈ vanilla GRPO
  - 对 strict vs async 照射的含意:
    strict 的 "on-policy" 描述的是数据采集循环粒度 (每个 collect-train cycle 用 current policy 采样),
    不是每个 optimizer step 都严格 on-policy; minibatch drift 是 PPO 系算法固有属性
    async k=1 只是把 staleness 起点从 0 推到最多一个 step boundary (~40-48 optimizer updates)
    数量级上是 "drift 翻倍" 而非 "从 on-policy 跳到 off-policy", 用同一套 CISPO 修正机制
    → strict 与 async k=1 的语义差距比直觉更小
CISPO vs vanilla GRPO (不需要纠结):
  - CISPO (MiniMax-M1 提出) 对 agentic 长序列场景是净收益:
    vanilla GRPO/PPO 的 clip 会杀死梯度 (token ratio 出 trust region → 梯度归零)
    低概率但重要的 token (恰恰是 agent 行为修正的关键) 最容易被 clip 掉
    CISPO detached ratio: ratio 再离谱也只是权重被截断, 梯度永远不会消失
  - 对外表述: pipeline 是 "GRPO-style group-relative advantages + CISPO loss", 不是 vanilla GRPO
  - 不需要切换到 vanilla GRPO 或 PPO
用途:
  - 作为 async PipelineTrainer 主线的必做前置: 先拿到 strict 4B 曲线, 再跑 async 对照
  - 对照目标是确认 async k=1 的 speed/effect trade-off
  - 若 strict 曲线本身有问题 (drop_rate 飙、reward 不涨), 先修路线再提速
监控要求 (必做):
  - 补 prob_ratio_mean / prob_ratio_p95 / prob_ratio_p99 / prob_ratio_max、clip_frac、approx_kl(old, new) 日志
    → 量化 within-step drift 幅度, 是判断 async k=1 staleness 是否 "在 CISPO 舒适区内" 的直接证据
  - 补 logprob_abs_diff_mean / logprob_abs_diff_p95 / logprob_abs_diff_p99 日志
    → 与 Dressage-style train_rollout_logprob_abs_diff 口径对齐；作为更直观的 staleness dashboard 指标, 防止 approx_kl 均值正负抵消掩盖 drift magnitude
  - Loss 对象已有 probs_corr (old/new prob 相关系数, loss.py:117), 若已上报可先当低成本 drift proxy
  - 当前 ART/TRL 版本不暴露 kl/approx_kl/policy_loss/clip_ratio/logprob_abs_diff (见 note 016 §2),
    需在 compute_loss 或 log 回调中手动提取
边界:
  - strict 路线同样保持 token-level IS
  - strict 路线同样不切 sequence-level IS / GSPO
```

### D7: sequence-level IS / GSPO 不再作为计划项

```text
状态: 不采用, async 与 strict 两条路线均不考虑
调查结果:
  - 当前手写 Phase 6 loop 调用 LocalBackend.train, 未显式传 loss_fn 或 importance_sampling_level
  - ART LocalBackend.train 默认 loss_fn="cispo", importance_sampling_level="token"
  - ART GSPO 等价于 importance_sampling_level="sequence", 不是 loss_fn="gspo"
  - ART PipelineTrainer 目前未暴露 importance_sampling_level / truncated_importance_sampling / epsilon / epsilon_high
  - ART GSPO 文档说明:
    - GSPO introduced for Qwen large MoE training
    - can improve training stability and efficiency for Mixture-of-Experts (MoE) models
    - may have limited or no impact for dense models
    - GSPO is experimental and API/behavior may change
决策:
  - Phase 6 当前 agent 是 dense model, 不以 GSPO/MoE-specific benefit 为优化方向
  - async 主线接受 PipelineTrainer stock token-level CISPO 路径
  - strict on-policy 对照也保留 token-level CISPO 路径
  - 不为了 sequence-level IS patch ART PipelineTrainer API
  - 不纠结 CISPO vs vanilla GRPO: CISPO detached ratio 对 agentic 长序列场景是净收益
    (不杀低概率关键 token 的梯度), 见 D6 源码验证
参考:
  - https://art.openpipe.ai/experimental/gspo#technical-details
  - ART 源码: src/art/loss.py:187-193 (CISPO 实现), src/art/unsloth/train.py (1 epoch 验证)
```

---

## 3. 保留但低优先级的方向

以下方向在吞吐优化 handoff 中提出，经评估后确认架构正确但不是当前瓶颈，保留但不优先：

```text
§5.2 split reward limiter (ADJUDICATOR_MAX_CONCURRENCY 仅限 adjudicator live calls)
  - 架构正确, 但 reward <4% busy-time, 无 material wall gain

§5.3/5.4 NLI micro-batching service (HTTP + GPU + batching)
  - 架构正确, CPU NLI 在当前 scale 足够
  - 保留用于 placement flexibility, 非 wall gain

§5.5 explicit agent/simulator vLLM serving args
  - 已实现 (AGENT_VLLM_ENABLE_PREFIX_CACHING, AGENT_VLLM_MAX_NUM_SEQS,
    AGENT_VLLM_MAX_NUM_BATCHED_TOKENS, AGENT_VLLM_EXTRA_ENGINE_ARGS_JSON)
  - prefix cache 已确认工作正常 (94% hit rate)
```

---

## 4. 不做的事情

```text
不改 K (GROUP_SIZE_K=8), 不改 GROUPS_PER_STEP=8
不改 max_turns=8, AGENT_MAX_TOKENS=1024
不改 reward 公式 / NLI / adjudicator 语义
不改 sampler / variance-aware filter / boundary canary
允许为了 async 主线切换 trainer orchestration 与启用 KL penalty
不启用 sequence-level IS / GSPO (async 与 strict 均不考虑)
不改 rollout 语义 (turn order, observation/tool message shape, ART Choice/logprob)
不 resume from 8B checkpoint
不 revive batched turn-boundary runner
不自建 AReaL/Laminar-style infra at 2-GPU scale
不做 dual-GPU agent rollout (ART blocked)
不做 per-step LoRA merge/reload serving
不 patch vLLM kernels
不改 LoRA rank / SFT recipe
不纠结 CISPO vs vanilla GRPO (CISPO 对 agentic 长序列场景是净收益, 见 D6 源码验证)
不跳过 strict 4B baseline 直接跑 async (strict 曲线是 async 效果验收的参照系)
```

---

## 5. 执行计划与 follow-on

### 5.1 当前执行顺序（已拍板）

```text
1. [立即] 启动 strict on-policy 4B baseline run
   - 现有 loop + merged_4b_ckpt720, re-seed
   - 监控 drop_rate 是否 stay ~13%
   - 补 prob_ratio_mean/p95/p99/max, clip_frac, approx_kl(old,new), logprob_abs_diff_mean/p95/p99 监控 (见 D6)
   - GPU 第一优先级给 strict

2. [并行] 实现 async PipelineTrainer entrypoint
   - 含 dedicated-mode GPU 划分验证 (trainer_gpu_ids=[0], inference_gpu_ids=[1])
   - 保留 reward、sampler、leak guard、dynamic filtering、监控语义
   - smoke test

3. [strict 曲线 + async smoke 都就绪] 跑 async k=1, 对照 speed/effect
   - 对照 strict baseline 曲线: reward ceiling, 收敛步数, drop_rate, final eval
   - 对照 ratio/clip/kl/logprob_abs_diff drift: 确认 async k=1 staleness 在 CISPO 舒适区内

4. [对照通过] 主线默认 async, strict 退为 fallback
   - ADR D5/D6 原有结论不用改, 只是把 strict baseline 从 "if time permits" 提到必做前置
```

### 5.2 潜在 follow-on（未启动）

```text
1. LoRA kernel 调查 (独立于本专项):
   - 如果 Triton LoRA kernel r=128 可替换为 fused CUDA kernel
     → agent throughput 可能恢复到 step-0 水平 (~1511 tok/s)
     → wall/step 从 ~8 min 降到 ~2-3 min, 无训练语义改变
   - 如果 per-step merge-into-base + no-LoRA serving 可行
     → 同样恢复 throughput, 但需要 per-step reload (破坏 ART 训练流程)
   - 两者均超出 cheap fix 范围, 需要独立 handoff

2. loan/Escalate curriculum (orthogonal to throughput):
   - GRPO 在当前 train pool 无法 reach 这个 saturated-but-weak bucket
   - 需要更难/更多样化的 train Escalate scenarios
   - 参考 note 022 §4.4
```

---

## 6. 验证证据汇总

| 决策 | 验证 run | 关键数据 |
|------|---------|---------|
| batched runner revert | `phase6_grpo_varmix_rewardv2_diag_20260625_114108` | baseline ~538s vs batched ~1127s (2.1x slower) |
| 4B eval parity | 4B `l3_report.json` + 8B recheck `l3_report.json` | 4B 0.801 vs 8B 0.776, hv 0.000 both |
| 4B GRPO 有信号 | `p2_variance_20260701_163625/p2_report.json` | 4/5 scenarios 非零方差, loan/Finish pass@1→pass@k gap |
| World B | `phase6_agent_stage_instr_4b_20260702_115431` | Running 39-64, Waiting 0, prefix cache 94%, gen tok/s 250 vs 1511 |
| No cheap LoRA fix | `lora_triage_base/eager/nochunk2/nocgspec` | 全部 <11% 改善, 未达 2x 阈值 |
| Stage breakdown | `phase6_stage_breakdown_legacy_cpunli_20260629_171304` | agent 98%, sim+sandbox+reward <4% |
| CISPO 1-epoch 验证 | ART 源码 `e363d432` / `openpipe-art==0.5.18` <!-- CUDA-server 实测: 实际 e7606bf9, 以 CUDA server 为准 --> | `run_unsloth_rl_training` 每行只过一次, TRL `num_train_epochs` 被 queue bypass |
| CISPO clip 不触发 | `src/art/loss.py:187-193` + `get_model_config.py` | clip [0,5], lr=1e-5, grad_norm 0.1 → within-step ratio 偏离 <5%, 几乎不 clip |
| CISPO vs vanilla GRPO | `src/art/loss.py:187-193` | detached ratio 不杀梯度, PPO clip 杀梯度 → CISPO 对 agentic 场景更优 |
| PipelineTrainer dedicated | `src/art/pipeline_trainer/trainer.py:316-331` | shared 模式 raise, 需显式 trainer_gpu_ids + inference_gpu_ids |
| 2-GPU launch defaults | smoke `s4bsmoke_130246` (2026-07-10) | `VAL_GROUPS_PER_STEP=199` stable; `REWARD_MAX_CONCURRENCY=16`, agent vLLM `gpu_memory_utilization=0.70`, `NLI_DEVICE=cuda` + `NLI_GPU_ID=1`, `SIM_GPU_ID=0` / `SIM_GPU_UTIL=0.3` promoted into `phase6_full_grpo.sh` + Tier 0 launchers |

---

## 7. Addendum (2026-07-10): 2-GPU CUDA validated launch defaults

Smoke `s4bsmoke_130246` on 2×48G showed unlimited reward concurrency and default agent vLLM memory caused NLI instability / GPU1 OOM. Promoted defaults (detail: `handoff/handoff-phase6-cuda-2gpu-validated-launch-defaults-20260710.md`):

- `REWARD_MAX_CONCURRENCY=16` (was unlimited)
- `AGENT_VLLM_EXTRA_ENGINE_ARGS_JSON={"gpu_memory_utilization":0.70}` (was implicit ~0.95)
- `NLI_DEVICE=cuda`, `NLI_GPU_ID=1` (not CPU; empty must not fall back to GPU 2 on 2-GPU hosts)
- Keep: `VAL_GROUPS_PER_STEP=199`, `ADJUDICATOR_MAX_CONCURRENCY=8`, `AGENT_MAX_CONCURRENT_REQUESTS=64`, `SIM_GPU_UTIL=0.3`
