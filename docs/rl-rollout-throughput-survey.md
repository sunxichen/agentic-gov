# RL Rollout 吞吐优化系统调研

> 调研日期：2026-06-28
> 起点问题：Phase 6 GRPO rollout 成本高、训练时间长，学术界/工业界现状如何？NVIDIA PivotRL、Alibaba RollMux 能否解决我们的问题？
> 关联：
> - [handoff/handoff-phase6-grpo-rollout-throughput-optimization-20260625.md](../handoff/handoff-phase6-grpo-rollout-throughput-optimization-20260625.md)：本专项的工程实施 handoff（含 batched runner 已 revert 的 ADR-interim）
> - [docs/on-policy-distillation-survey.md](on-policy-distillation-survey.md)：另一条后训练路线的调研
> - [research-proposal/技术选型-模型与RL框架.md](../research-proposal/技术选型-模型与RL框架.md)：ART + 2×4090 选型
> 本笔记覆盖三件事：
> 1. RL rollout 成本/吞吐优化的**学术与工业界研究现状**（含逐篇文献分析）；
> 2. **放松 strict on-policy 后训练效果**的学界看法；
> 3. **ART PipelineTrainer 与 AReaL 的功能对比**，以及用它切换 strict / bounded-staleness 的可行性与工程细节。

---

## 0. TL;DR

- **rollout 成本高是业界共性问题。当前主流解法不是「client 侧把请求攒成大波次」，而是：服务端 continuous batching、generation/training/reward 解耦、异步/streaming、长尾调度、资源隔离、以及在上层减少需要 rollout 的 turn 数。**
- 我们自己实测的「batched turn-boundary runner」变慢，**根因与文献一致**：vLLM 已做 continuous batching，外部 wave batching 反而引入 slowest-completion barrier、破坏 legacy path 的 phase-desynchronized pipeline。
- **放松 strict on-policy 没有学界共识**。bounded-staleness async RL 是热门吞吐路线，但它是算法-系统联合改动，有收敛/效果风险，需任务级实验验证。RollMux 明确批评 async 会损害 accuracy/convergence，主张保持 on-policy 改集群调度；AReaL/StreamRL/Laminar 则报告适度 staleness 可持平甚至提升效果。
- **ART 提供 AReaL-like 的 bounded-staleness async pipeline 子集（`PipelineTrainer + max_steps_off_policy`），但不是 AReaL 完整等价物**：无 partial rollout、无 decoupled PPO objective、无 parallel reward service。我们当前 ART 集成仍是同步 GRPO loop。
- **可以用 PipelineTrainer + `max_steps_off_policy=0` 保证 strict accepted batch on-policy**，但它**不会带来有用的 rollout↔train overlap**（on-policy 依赖链本身阻断了 overlap）。真正的吞吐收益来自 `max_steps_off_policy>0`，那是真实算法语义变化。
- **ART dedicated backend 只要求 policy vLLM 与 trainer 分 GPU；simulator 在 ART 视角外，可放 GPU0**。但需注意内存共存（trainer + simulator 同驻 GPU0 限制 simulator KV cache）和隐藏 overlap（overprovisioned workers、async eval stage）。

---

## 1. 问题背景：为什么 rollout 是瓶颈

### 1.1 我们的实测现状（Phase 6 GRPO）

```text
GROUPS_PER_STEP=8
GROUP_SIZE_K=8
AGENT_MAX_CONCURRENT_REQUESTS=64
ADJUDICATOR_MAX_CONCURRENCY=8

wall/step ≈ 8–11 min
trainer/step ≈ 1.5–2.5 min
rollout gather+reward ≈ 7–8 min
agent vLLM Running: 0–2  ← starvation
GPU util oscillates
```

2-GPU 拓扑（经 ADR-interim 修正后的确认）：

```text
GPU1: agent policy vLLM（underutilized，等其它阶段）
GPU0: trainer + simulator（--gpu-memory-utilization 0.25）+ NLI(部分实验)
```

GRPO on-policy → train 与 rollout phase 时间上不重叠。

### 1.2 已经试过并被否决的方向

handoff §5.1 的 **batched turn-boundary runner** 已实测**变慢**并 revert（`PHASE6_LEGACY_ROLLOUT=1`）：

| Stage | Steps | NLI | Runner | regular step wall | vs baseline |
|---|---|---|---|---|---|
| Baseline | 1-30 | CPU in-process | legacy serial | ~538s | 1.0x |
| Node A | 32-39 | GPU0 HTTP batch | batched(new) | ~1127s | 2.1x slower |
| Node B | 42-43 | CPU HTTP batch | batched(same) | ~846s | 1.57x slower |

根因（ADR-interim 记录）：

1. `_run_agent_wave` 发 N 个并发 `chat.completions.create`，与 legacy 64 独立 coroutine 等价；vLLM 已 continuous batching → client 侧攒 batch 无收益。
2. `await _run_agent_wave` 阻塞调度循环直到**最慢** completion 返回 → 引入 legacy 没有的 barrier。
3. 把 trajectories 同步成同 phase wave（all-agent → all-sim → all-reward），破坏了 legacy 的 phase-desynchronized pipeline，而这正是多阶段流水（agent GPU / simulator GPU / reward tail）能被喂满的关键。

**结论与文献方向一致：不要再做 client 侧 turn wave batching。** 这条结论是后续所有讨论的前提。

---

## 2. 学术/工业界研究现状地图

把现有工作分成四类。每篇只记**核心机制 + 报告数字 + 是否改算法语义 + 对我们适用性**。

### 2.1 减少 rollout 数量/turn 数：算法层

#### PivotRL — NVIDIA, arXiv:2603.21383 (2026-03)

- **问题**：长 horizon agentic task 的 E2E RL 需要大量 on-policy multi-turn rollout，成本高。
- **机制**：不做完整 E2E rollout；基于已有 SFT 轨迹，在中间 turn 找 **pivot**（局部动作选择会导致 outcome 高方差的关键状态），只对这些 pivot 做 local on-policy rollout；reward 用 functional-equivalent action 而非字符串匹配。
- **结果**：相比标准 SFT，in-domain +4.17%、OOD +10.04%；agentic coding 上用 **4× fewer rollout turns** 达到接近 E2E RL；用于 NVIDIA Nemotron-3-Super-120B-A12B。
- **是否改语义**：是。从「完整任务 E2E GRPO」变成「已有轨迹 + 局部 pivot RL」。
- **对我们**：**有启发但非 drop-in**。短期 Phase 6 throughput 专项不改 trainer/sampler/reward 语义，不适用；若后续允许改训练范式，是上层「减少需要 rollout 的 turn 数」的代表路线。

### 2.2 保持 on-policy，改集群调度：系统层

#### RollMux — Alibaba/HKUST, arXiv:2512.11306 (2025-12)

- **问题**：disaggregated RL（rollout cluster + training cluster）下，on-policy 严格同步造成 **dependency bubbles**：A rollout 时 B train 空闲，反之亦然。
- **机制**：把多个 RL job 编成 co-execution group，把每个 job 的 rollout/train phase 当作一等调度对象，在 job 之间做 **phase-level multiplexing**（A rollout ↔ B train）；host-memory residency 缓存大模型状态做 warm-start context switching；topology-aware model sync（跨集群只传一份参数，本地 NVLink 广播）。
- **结果**：328 H20 + 328 H800 production testbed；cost efficiency 比标准 disaggregation **1.84×**、比 SOTA colocated(veRL) **1.38×**；model sync 比 veRL **2.62×–8.33×**；100% SLO attainment；context switch 延迟降两个数量级。
- **是否改语义**：否。保持 on-policy，靠多 job 填 bubble。
- **对我们**：**当前 2-GPU 单 job 基本不能直接用**。RollMux 回收的是「job A train 时 job B rollout」的资源空泡；我们单 job rollout phase 内部 simulator/reward/NLI tail 让 agent GPU 饿死，它不解决。若未来有多 job/大集群，思想（多 job 交错 + host-memory warm state + topology-aware sync）值得借鉴。

### 2.3 异步 RL / bounded staleness：算法-系统联合

这条线最活跃：**不再严格同步 generation 与 training**，rollout workers 持续生成，trainer 有 batch 就训。代价是 rollout 数据可能来自旧 policy（staleness）。

#### AReaL — Ant/Tsinghua/HKUST, arXiv:2505.24298

- **机制**：完全异步 decouple generation/training；rollout workers 持续生成；trainer 收到 batch 就 update；`max_head_offpolicyness=0` 退化回同步；staleness-enhanced / decoupled PPO objective；系统优化：interruptible rollout workers、dynamic batching、parallel reward service、weight sync。
- **结果**：最高 **2.77× training speedup**、**2.57× throughput**，支持 32B / 512 GPU；声称 final performance 匹配或超过同步 baseline。
- **staleness 表（小规模，DeepSeek-Distilled-Qwen-1.5B）**：

  | η | AIME24 | AIME25 | AMC23 | MATH500 | Throughput |
  |---|---|---|---|---|---|
  | 0 | 31.7 | 26.1 | 78.9 | 86.7 | 27.1k |
  | 1 | 32.6 | 26.4 | 76.6 | 86.4 | 47.8k |
  | 2 | 32.4 | 26.7 | 76.0 | 86.6 | 47.8k |
  | 4 | 34.1 | 28.1 | 75.5 | 86.9 | 49.0k |
  | 8 | 29.9 | 23.2 | 76.1 | 86.1 | 51.5k |
  | 16 | 32.8 | 25.9 | 78.1 | 86.3 | 52.0k |

  → 吞吐单调升，效果非单调（η=8 部分指标掉）。**结论不是「staleness 越大越好」，而是适度 staleness 可显著提吞吐、效果通常可控，需算法修正+调参。**
- **是否改语义**：是（off-policy / bounded staleness，需 decoupled PPO）。
- **对我们**：parallel reward service / dynamic batching / interruptible generation 有直接启发；若可接受 bounded staleness 可作研究分支。

#### StreamRL — arXiv:2504.15930 (2025-04)

- **问题**：disaggregated RL 有 pipeline bubbles + skewness bubbles（长尾输出）；colocated 有 resource coupling。
- **机制**：Stream Generation Service（generation 结果 stream 返回，不等整 batch）；trainer 收够样本动态组 minibatch；async 下 full overlap；**output-length ranker** 预测长尾；skewness-aware dispatch/scheduling；异构跨 DC disaggregation。
- **结果**：throughput 最高 **2.66×**，异构跨 DC cost-effectiveness 最高 **1.33×**。
- **对 staleness 的态度（重要）**：one-step async RL 在他们实验和已有研究中**没有明显损害 performance/convergence**；但论文明确承认只是特定 LLM task 的经验验证，理论保证与普适性不在范围内；若担心 async convergence，可只用 streaming/disaggregation 做不改语义的优化。→ **中间立场：小 staleness（尤其 k=1）常是可接受工程折中，但不能当数学等价。**
- **对我们**：长尾处理思想可借鉴（先统计 per-rollout length/latency 分布，长尾 scenario 隔离/限流），但要小心不破坏 GRPO group K 完整性。

#### AsyncFlow — arXiv:2507.01663 (2025-07)

- **机制**：asynchronous streaming RL；distributed data storage/transfer module（TransferQueue）；fine-grained scheduling；producer-consumer async workflow；在 staleness threshold 内推迟 parameter update；service-oriented interface 解耦底层 engine。
- **结果**：平均 **1.59× throughput**，大规模最高约 **2.03×**。
- **对我们**：streaming dataloader + transfer queue + producer/consumer 思想适合大规模重构；短期对 Phase 6 太重。最小可借鉴：rollout result/reward result 进队列，reward/simulator 服务解耦，避免全局 barrier 卡住全部 active rollouts。

#### Laminar（前身 PipelineRL）— ByteDance, arXiv:2510.12633 (2025-10)

- **问题**：长尾 trajectory generation 导致 GPU underutilization；现有 async 系统依赖 **global weight synchronization**，不适合高度 skewed 的 generation latency。
- **机制**：trajectory-level asynchrony；relay workers 作 distributed parameter service（rollout 随时 pull latest weight，不阻塞 actor training loop）；**dynamic repack**（长尾 trajectory consolidate 到少数 dedicated rollouts，释放大多数 capacity）；failure isolation。
- **结果**：1024-GPU 上最高 **5.48× training throughput speedup**，减少 convergence time。
- **对 staleness 的态度**：`k=1` 常见但藏不住长尾；`k>1` 可吸收 skewness 但**可能负面影响 convergence**；最优 staleness 是难调的效率/收敛权衡。
- **对我们**：「dynamic repack / 长尾隔离」值得关注；多 turn agent + simulator/tool/reward 很可能也有 long-tail，下一步 instrumentation 应重点看 simulator/sandbox/reward/adjudicator latency 分布 + episode turn 数 p50/p90/p99。

### 2.4 RLHF 系统框架：工程效率

#### HybridFlow / verl — arXiv:2409.19256 (EuroSys'25)

- **机制**：RLHF 是两层 dataflow（high-level RL control + intra-node distributed LLM computation）；hybrid controller（inter-node single-controller + intra-node multi-controller）；**3D-HybridEngine**（actor train/gen 不同并行策略，efficient resharding，zero memory redundancy）。
- **结果**：PPO/ReMax/Safe-RLHF 报告 **1.53×–20.57× throughput**。
- **对我们**：长期要扩成标准大规模 GRPO stack 时是最相关工程参照；短期瓶颈不是 resharding overhead 而是 rollout 内 simulator/reward tail。可借鉴：明确 actor/ref/reward/sim 资源池、generation 用 vLLM/SGLang 服务、reward/verifier 服务化+batching、避免 client-side barrier。

#### ReaLHF — arXiv:2406.14088 (MLSys line)

- **机制**：RLHF 不同阶段最佳并行策略不同，固定放置→underutilization；**parameter reallocation** 动态重分布参数；augmented dataflow graph + cost estimator 搜 execution plan。
- **结果**：7B–70B / 8–128 A100，比 baseline **2.0×–10.6×**，搜索 plan 比 heuristic Megatron 平均 +26%。
- **对我们**：直接启发是**不要假设固定 GPU placement 最优**。我们已发现 NLI 放 GPU0 拖慢 simulator、GPU1 agent 反而 underutilized、GPU0 memory cap 限制 simulator vLLM → 应做资源重排（simulator 独占 GPU 或提高 KV、NLI 移 CPU/非争用 GPU、reward verifier 独立服务）。

#### OpenRLHF（文档）

- **要点**：Ray + vLLM；Hybrid Engine（Actor/Critic/Reward/Reference/vLLM colocate + sleep-mode memory sharing）；**Async training & Partial Rollout**（rollout↔train overlap、weight sync↔generation overlap、vLLM pause/resume）；multi-turn agents、HTTP remote RM、自定义 Python reward、OpenAI-compatible chat server。
- **对我们**：小集群 colocation + sleep mode 实用；但我们 trainer memory-resident 导致 simulator `SIM_GPU_UTIL=0.25`，说明 colocation 已带来 memory contention。可研究 vLLM sleep/offload/pause-resume，但需先确认框架支持 train/rollout 切换时释放 KV/cache。

#### slime — THUDM/lmsys, SGLang-native post-training

- **要点**：SGLang server mode + `sgl-router` 统一 OpenAI-compatible endpoint；colocated/decoupled 一 flag 切换；Ray async `.remote()` 支持异步；SGLang/Megatron 参数 pass-through 保留 standalone 性能；**SGLang `/abort_request`**（终止 ongoing request、reclaim partial content、支持 partial rollouts/dynamic sampling，与 AReaL 团队合作上游化）。
- **对我们**：高度相关的是「不要自己在 client 层做 batching，用成熟推理服务的 router/continuous batching」「rollout-only debug mode」「expose OpenAI-compatible endpoint 让复杂 agent environment 直接调用」；`/abort_request` 可用于长尾控制但会改语义，慎用。

---

## 3. 放松 strict on-policy 后效果会变差吗？

### 3.1 为什么会有差别

标准 GRPO/PPO 假设 rollout 来自某个旧策略：

```text
rollout policy = π_old
training policy = π_θ
ratio = π_θ(a|s) / π_old(a|s)
```

同步 GRPO 中 `π_old` 通常就是当前 step 开始前的 policy。若 rollout 与 training 重叠，训练时用到的 trajectory 可能来自几步之前：

```text
training step t 使用 rollout from policy t-k   (k>0)
```

这就是 staleness / off-policyness。只要 `k>0`，strict on-policy 已放松。但不等于「错」——若记录 behavior policy logprob、训练时 recompute 当前 logprob、用 importance sampling ratio、clip/mask 过大 ratio、限制最大 staleness、丢弃过旧样本，则可成为合理的 off-policy / bounded-staleness PPO/GRPO 变体。

### 3.2 学界没有共识，更接近这个判断

> bounded staleness / async RL 是很有吸引力、越来越常用的吞吐优化；但它是算法-系统联合改动，不是纯系统优化。能不能放弃 strict on-policy，要靠任务级实验验证。

各方立场：

| 工作 | 立场 |
|---|---|
| **AReaL** | 适度 staleness 可显著提吞吐，效果通常可控；需算法修正（decoupled PPO）+ 调参；η 太大效果会掉 |
| **StreamRL** | one-step async 通常无明显伤害，但不保证普适；理论保证不在范围；担心则用不改语义的 streaming/disaggregation |
| **Laminar** | staleness 能隐藏长尾但调大可能伤 convergence；最优 staleness 是难调的效率/收敛权衡 |
| **RollMux** | **反方**：async 通过 relaxed sync 提利用率，但 sample staleness 经常损害 accuracy/convergence stability，对要求 strict on-policy 的任务不适合；生产常因此回到同步执行，接受资源 idle |

### 3.3 对我们项目的判断

| 场景 | 是否建议放松 on-policy |
|---|---|
| 大规模 reasoning RL，吞吐第一瓶颈，能做大量消融 | 可尝试 bounded staleness |
| single-turn math/code，verifiable reward | 比较适合 |
| **multi-turn agent + environment + tool + sparse/复杂 reward（我们）** | **要谨慎** |
| 小集群、样本少、任务分布窄、reward 噪声大 | 不建议直接切主线 |
| 需要可解释、可复现、严格对比实验 | 先保留 strict on-policy baseline |
| 生产追求 wall-clock 和 GPU 利用率 | 常接受适度 staleness |

具体到我们政务 agent 任务：

1. **主线先保留 strict GRPO**，拿稳定 baseline；
2. **另开 async/bounded-staleness branch**，不混入 Phase 6 throughput 专项；
3. 从 `max_steps_off_policy=1` 开始，不要一上来 4/8；
4. 必须同时看：task strict success、hard violation、disclosure reward、NLI/adjudicator reward、format/tool error、通用能力退化、per-wall-clock improvement、per-sample efficiency 是否变差。

判断准则：async 让 wall-clock 快 2x 但 strict success 掉 5–10 点 → 不一定划算；async 快 1.5–2x 且指标持平 → 值得切。

---

## 4. ART 有没有 AReaL 相同功能？

### 4.1 我们当前 ART 集成是什么

`phase6/art/train_grpo.py` 主循环本质：

```python
for step in range(start_step, train_steps):
    batch = select_train_step_scenarios(...)
    groups = await collect_train_groups(...)        # 所有 rollout+reward 完成
    train_groups = filter_zero_variance_groups(groups)
    result = await backend.train(model, train_groups, ...)
    await model.log(...)
    await _maybe_log_val_rollouts(...)
    await _maybe_cleanup_checkpoints(...)
```

`collect_train_groups` legacy path 用 `art.gather_trajectory_groups(...)`。即：

```text
rollout 全部收完 → reward 全部 attach → filter → backend.train → 加载新 LoRA → 下一轮
```

**同步 on-policy loop。** ART 官方 docs 对默认 loop 也写明："when all rollouts have finished, groups sent to backend; inference is blocked while training executes."

### 4.2 ART 现在有的 AReaL-like 能力：PipelineTrainer

ART repo `src/art/pipeline_trainer/trainer.py`：

```python
class PipelineTrainer:
    """Async 3-stage pipeline for rollouts, training, and eval."""
```

支持：

```python
num_rollout_workers: int = 16
min_batch_size: int = 4
max_batch_size: int | None = None
max_steps_off_policy: int = 4      # ← staleness 开关
```

训练时并发启动 `rollout_stage / training_stage / eval_stage / status_loop`。每个 rollout worker：

```text
_wait_for_policy()
initial_version = policy_version
adapter_lease(initial_version)      # pin 该 step 的 LoRA
group = rollout_fn(model, scenario, config)
标记 group initial/final policy version
put output_queue
```

training_stage：

```text
batch = collect from output_queue
discard stale groups (initial_version < current_step - max_steps_off_policy)
discard zero-variance groups
next_training_step = current_step + 1
backend.train(...)
policy_version = result.step
notify rollout workers
```

并记录 `initial_policy_version / final_policy_version / steps_off_policy / discarded_stale_groups / actor_idle_s / trainer_idle_s`。

### 4.3 对比表

| 能力 | AReaL | ART 当前默认 loop | ART PipelineTrainer |
|---|:---:|:---:|:---:|
| strict sync GRPO | ✅ | ✅ | 可近似（`max_steps_off_policy=0`） |
| rollout/training overlap | ✅ | ❌ | ✅ |
| bounded staleness | ✅ (`max_head_offpolicyness`) | ❌ | ✅ (`max_steps_off_policy`) |
| partial rollout / interruptible generation | ✅ | ❌ | ❌/不等价 |
| decoupled PPO objective | ✅ | ❌ | 部分相关旋钮但不等价 |
| dynamic batching for variable-length rollout | ✅ | vLLM 层 continuous batching | 部分依赖 rollout queue/vLLM |
| parallel reward service | ✅ | 用户自做 | 用户自做 |
| NLI/adjudicator batching | 用户实现/服务化 | 用户自做 | 用户自做 |
| dedicated train/inference GPUs | ✅ | 可配置但 sync | ✅ LocalBackend dedicated |
| multi-turn agent integration | 可做但偏系统框架 | ✅ ART 强项 | ✅ 但要适配 |

### 4.4 ART 与 AReaL 的关键差异

1. **PipelineTrainer 是 group/trajectory-level async，不是 AReaL 的 partial rollout**。ART 保证 "in-flight request 保持启动时的 adapter；reload 只影响后续 request"，单条 trajectory 不跨 policy version。语义更简单、debug 更容易，但隐藏长尾能力不如 AReaL。
2. **AReaL 有 decoupled PPO objective（`use_decoupled_loss=true` + `recompute_logprobs=true`）；ART 不是同一套算法实现**。ART LocalBackend 有 `loss_fn="cispo"|"ppo"`、`importance_sampling_level`、`kl_penalty_source="current_learner"|"sample"`、`epsilon/epsilon_high`、`truncated_importance_sampling`、experimental GSPO，但不能等同于 AReaL decoupled PPO stack。
3. **PipelineTrainer 对 backend 有硬限制**：`PipelineTrainer only supports LocalBackend in dedicated mode`；shared LocalBackend pause inference during training，被拒绝。
4. **ART 不负责 reward/NLI/adjudicator batching**——AReaL 有 parallel reward service 方向；ART 哲学是用户自写 rollout/reward，ART 只管 LLM inference + trajectory + backend.train。

> **结论：ART 提供 AReaL-like bounded-staleness async pipeline 子集，但不是 AReaL 完整替代。我们当前 ART 集成也没启用这个子集。**

---

## 5. 用 PipelineTrainer 切换 strict / bounded-staleness

### 5.1 `max_steps_off_policy` 确实是主开关

- `=0` → 只训练当前 policy version 生成的 group（accepted batch strict）
- `=1` → 允许最多旧 1 个 train step
- `=2/4/8` → 允许更旧，吞吐更高、稳定性风险更大

概念上对应 AReaL `rollout.max_head_offpolicyness`。

### 5.2 但 `max_steps_off_policy=0` 不完全等价于我们当前 strict loop

我们当前 loop：按 step 选 scenarios → 收全部 group → reward → filter zero variance → train → val → checkpoint → 下一 step，无 rollout/train overlap。

`PipelineTrainer(max_steps_off_policy=0)` 行为：rollout workers 持续跑；training_stage 收够 `min_batch_size` 就 train；train 开始后阻止新旧 policy rollout 启动（`while policy_version < next_training_step: wait`），但已 in-flight 旧 policy rollout 可能仍完成、下一步被判 stale 丢弃。**保证 accepted batch strict，但可能多跑被丢弃的 rollout 浪费成本。**

要接近当前 strict loop：

```python
max_steps_off_policy = 0
min_batch_size = GROUPS_PER_STEP
max_batch_size = GROUPS_PER_STEP
num_rollout_workers = GROUPS_PER_STEP
```

### 5.3 strict Pipeline 的时间线（实例+时序）

设 `rollout+reward=8m, train=2m, val=2m`。

**手写 loop**：

```text
time →
step0:
GPU1 policy:  [ rollout 64 traj ............ ] idle [ val? ]
GPU0 trainer: idle............................ [ train ] [ val/sim? ]
control:      collect waits                   train    val/cleanup

step1:
GPU1 policy:                         [ rollout 64 traj ............ ]
GPU0 trainer:                          idle........................... [train]
```

strict? yes。overlap? no。每 step ≈ 8+2+2+0.5 = 12.5m。

**PipelineTrainer strict, aligned config**（`num_workers=min=max=8`）：

```text
GPU1 policy: [ rollout v0 ........ ] wait/train [ rollout v1 ........ ]
GPU0 trainer: idle.................. [ train v0->v1 ] idle............. [ train v1->v2 ]
```

strict? yes。**有用 overlap? no**——依赖链 `rollout(v0) → train(v0→v1) → rollout(v1)` 阻断 overlap。Pipeline 不能合法做 `train(v0→v1) || rollout(v1)`（v1 未就绪）；只能偶然做 `train(v0→v1) || rollout(v0)`，但 v0 group 在 step1 strict 下被丢弃 = 浪费。

**PipelineTrainer strict, overprovisioned**（`num_workers=16, max_batch=8`）：8 group 完成即 train，另 8 个 v0 rollout 还在跑 → train 时仍在用 simulator GPU0 → **trainer/simulator GPU contention**，且旧 group 最终丢弃 = 浪费。strict accepted data 仍 yes，但效率更差。**规则：strict 模式 `num_rollout_workers` 不应超过 `max_batch_size`。**

**PipelineTrainer async, staleness=1**（`num_workers=16, min=8, max=16`）：

```text
GPU1 policy: [ rollout v0 ........ ][ rollout v0/v1 ........ ][ rollout v1/v2 ...]
GPU0 trainer: idle.................. [ train step0 ] [ train step1 ] [ train step2 ]
```

train step0 与「为未来 train step1 的 generation」overlap → wall-clock 改善。但 step1 数据可能来自旧 policy → bounded-staleness RL，**非 strict**。

### 5.4 strict Pipeline 能不能提高训练效率？

- 若「效率」= **更少 wall-clock per train step**：**基本不能**。strict 依赖链阻断了 rollout/train overlap，strict overlap 只能是浪费的旧 policy work。
- 若「效率」= **更少 infra overhead**：**可能小幅**。dedicated backend 避免 vLLM sleep/wake、adapter lease 更安全、eval/checkpoint 后台、status/metrics 更好。但相对 8min rollout 收益小。

### 5.5 minimal strict parity 配置

```python
PipelineTrainer(
    model=model,
    backend=backend,                         # LocalBackend dedicated
    rollout_fn=group_rollout_fn,             # K rollouts/scenario
    scenarios=scenario_stream,               # 保留我们 sampler 顺序
    config=cfg,
    learning_rate=train_config.learning_rate,
    kl_penalty_coef=train_config.kl_penalty_coef,

    max_steps_off_policy=0,
    num_rollout_workers=train_config.groups_per_step,
    min_batch_size=train_config.groups_per_step,
    max_batch_size=train_config.groups_per_step,

    max_steps=train_config.train_steps,
    eval_fn=eval_fn,
    eval_every_n_steps=train_config.val_interval_steps,
)
```

### 5.6 迁移要注意的项目语义缺口

PipelineTrainer 不会自动保留我们当前 loop 的：

1. `select_train_step_scenarios`（variance-aware sampler、bucket weights、boundary canary）→ 需转成 scenario iterator；
2. `filter_zero_variance_groups`（PipelineTrainer 有 built-in zero-variance discard/collapse，但阈值/行为可能不同）；
3. `_log_and_guard_monitoring`（leak guard、monitoring payload 检查）→ 需 rewire；
4. `_maybe_log_val_rollouts`（PipelineTrainer 有 async eval_stage，但 timing/语义不同）；
5. `_maybe_cleanup_checkpoints`（PipelineTrainer 有 checkpoint retention strategy）；
6. `kl_penalty_coef` 行为：PipelineTrainer 在 `kl_penalty_coef>0` 时传 `kl_penalty_source="sample"` + `kl_penalty_reference_step`，可能与当前 `backend.train(...)` 默认不同 → A/B 前必须对齐；
7. `loss_fn`：PipelineTrainer 默认 `"cispo"`，LocalBackend 默认也是 `"cispo"`，但我们当前 `backend.train(...)` 未显式传 → 迁移前用 `inspect.signature(backend.train)` 确认安装版本实际默认值，对齐 `loss_fn / importance_sampling_level / epsilon / epsilon_high / normalize_advantages / kl_penalty_coef / kl_penalty_source`。

**建议：新增 `phase6/art/train_grpo_pipeline.py` 实验入口，先做 strict parity 再做 async 消融，不直接替换主线。**

### 5.7 strict 保证成立的全部条件

```text
max_steps_off_policy=0
rollout_fn 只通过 PipelineTrainer adapter lease pin 步骤（不绕过 model.get_inference_name(latest) 自定义 endpoint）
min_batch_size == max_batch_size（parity）
num_rollout_workers <= max_batch_size（避免浪费 + contention）
TrajectoryGroup initial_policy_version 由 trainer 设置
training_stage stale filter 激活
```

保证的是「accepted train groups 的 `initial_policy_version == current_step`」；**不保证** scenario 顺序、val timing、checkpoint policy、wall-clock、KL/loss kwargs 与旧 loop 完全一致。

---

## 6. dedicated backend 下 simulator 能否放 GPU0？

**可以。** ART dedicated 约束只针对 ART 自己的 policy/trainer：

```python
InternalModelConfig(
    trainer_gpu_ids=[0],
    inference_gpu_ids=[1],
)
```

即 `GPU0: ART trainer`、`GPU1: ART policy vLLM`。simulator 在 ART 视角外，ART 不关心其放置，可继续放 GPU0（`CUDA_VISIBLE_DEVICES=0 python phase6/art/sim_server.py ...`）。

### 6.1 strict 配置下时间线（simulator GPU0 OK）

```text
GPU1 policy:    [ policy rollout v0 ........ ] wait/train [ policy rollout v1 ........ ]
GPU0 simulator: [ sim turns for v0 .......... ] idle/train [ sim turns for v1 .......... ]
GPU0 trainer:   idle.......................... [ train ]    idle.........................
```

rollout phase trainer idle、simulator active；train phase rollout workers wait、simulator idle → **无 compute overlap**。

### 6.2 三个 caveat

1. **内存共存仍是问题**：trainer 模型与 simulator vLLM 同驻 GPU0，simulator 仍需低 cap（`SIM_GPU_UTIL=0.25` 之类）。这正是当前 simulator 吞吐受限的根因，PipelineTrainer strict 不解决。
2. **避免隐藏 overlap**：
   - strict 模式 `num_rollout_workers <= max_batch_size`，否则 train 时多余 v0 rollout 仍在用 simulator GPU0 → contention + 浪费；
   - PipelineTrainer `eval_stage` 是 async，train 后 eval 可能与下一 rollout/train 并发；若 `eval_fn` 用 GPU0 simulator → 与 trainer 争用。选项：throughput 测试时 `eval_fn=None` / `eval_every_n_steps` 调大 / eval blocking / eval simulator 放别处；
   - NLI 不要放 GPU0（与 trainer+sim 争）。
3. **NLI 放 CPU 或独立 GPU**。

### 6.3 推荐放置

```text
GPU0: ART trainer + simulator vLLM（低 gpu_memory_utilization）+ 不放 NLI
GPU1: ART policy vLLM
NLI: CPU 或独立 GPU
```

---

## 7. 对 Phase 6 的优先级建议

### P0（继续 handoff 保留下来的方向，不改语义）

1. **stage breakdown 仪表盘**（`PHASE6_STAGE_BREAKDOWN`，已 default-on）：先证明 simulator/reward/NLI/adjudicator 谁是 dominant，区分 service time / queue time / tail time；
2. **split reward limiter**：`ADJUDICATOR_MAX_CONCURRENCY` 只包 live adjudicator call，`REWARD_MAX_CONCURRENCY` 才限全路径（如需）；
3. **NLI HTTP micro-batch service**：CPU batch baseline + 非争用 GPU baseline，**避免 GPU0 simulator contention**；
4. **explicit vLLM args**（agent + simulator：prefix caching / max_num_seqs / max_num_batched_tokens）；
5. **保留 legacy rollout path**，不恢复 wave runner。

### P1（资源放置优化）

1. simulator 独占更多 GPU memory；
2. trainer rollout phase sleep/offload 释放 GPU0；
3. NLI 独立 CPU/GPU；
4. 多 simulator replicas + router；
5. reward/adjudicator 服务独立线程池/进程池。

### P2（长尾优化）

1. 统计 episode turn count 与 wall time p95/p99；
2. scenario-aware scheduling；
3. 长尾 scenario 隔离；
4. adjudicator cache 命中率优化；
5. sandbox/tool timeout 与并发池优化。

### P3（研究分支，改语义）

1. **ART PipelineTrainer strict parity**（`max_steps_off_policy=0`）→ 证明与手写 loop 等价；
2. **ART PipelineTrainer bounded-staleness=1** → 看 wall-clock 与指标；
3. 稳定后再试 2；
4. AReaL-style / StreamRL / Laminar 思想的更完整实现（partial rollout、parallel reward service、dynamic repack）；
5. PivotRL-style pivot mining 减少 E2E rollout turns；
6. RollMux-style multi-job phase multiplexing（若有多 job/大集群）。

### 心智模型

```text
max_steps_off_policy=0 : PipelineTrainer = 更干净的 orchestrator，strict，低语义风险，仅小幅提速
max_steps_off_policy=1 : PipelineTrainer = 真 async RL，更高吞吐，语义变化
max_steps_off_policy≥2 : 更高吞吐 maybe，更高 convergence 风险
```

---

## 8. 参考文献

| 工作 | arXiv / 来源 | 类别 | 报告数字 |
|---|---|---|---|
| PivotRL | arXiv:2603.21383 (2026-03) | 减少 rollout turn 数 | 4× fewer rollout turns |
| RollMux | arXiv:2512.11306 (2025-12) | 多 job phase multiplexing | cost eff 1.84× / 1.38×；sync 2.62×–8.33× |
| AReaL | arXiv:2505.24298 | async / bounded staleness | 2.77× speedup / 2.57× throughput |
| StreamRL | arXiv:2504.15930 (2025-04) | disaggregated stream gen | 2.66× throughput / 1.33× cost-eff |
| AsyncFlow | arXiv:2507.01663 (2025-07) | async streaming RL | avg 1.59× / max 2.03× throughput |
| Laminar (PipelineRL) | arXiv:2510.12633 (2025-10) | trajectory-level async + repack | 5.48× throughput |
| HybridFlow / verl | arXiv:2409.19256 (EuroSys'25) | RLHF dataflow 框架 | 1.53×–20.57× throughput |
| ReaLHF | arXiv:2406.14088 (MLSys) | parameter reallocation | 2.0×–10.6× speedup |
| OpenRLHF | openrlhf.readthedocs.io | Ray+vLLM 框架 | — |
| slime | thudm.github.io/slime, lmsys.org/blog/2025-07-09-slime | SGLang-native post-training | — |
| ART | github.com/OpenPipe/ART, art.openpipe.ai | 我们所用框架 | — |
| TBA (off-policy replay) | arXiv:2503.18929 (NeurIPS 2025) | 异步 off-policy + Trajectory Balance | 4×–50× speedup |

> 注：本调研中 PivotRL/RollMux/AReaL/StreamRL/AsyncFlow/Laminar/HybridFlow/ReaLHF 的 PDF 通过本地工具提取，ART 源码来自 `github.com/OpenPipe/ART` main 分支 clone（`src/art/pipeline_trainer/trainer.py`、`src/art/gather.py`、`src/art/local/backend.py`、`src/art/dev/model.py`、`docs/fundamentals/training-loop.mdx`、`docs/fundamentals/art-backend.mdx`、`docs/experimental/gspo.mdx`）。AReaL 文档来自 `areal-project.github.io/AReaL/en/algorithms/{async,grpo_series}.html`。
