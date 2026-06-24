# Phase 6: GRPO 训练实施规格（ART 接入）

> 日期：2026-06-09
> 状态：**A2 smoke + A5 小规模 GRPO 已通过（2026-06-17）**；A6/A7 待实施
> 上游：`技术选型-模型与RL框架.md`（定 ART）、`phase5-reward-pipeline.md`（reward 已就位）、
> `phase6/free-rollout-readiness-report.md`（前置全绿）
> 调研依据：OpenPipe ART 源码 `src/art/`（commit 见调研时点）+ `docs/` + `.agents/skills/train-rl`

---

## 0. 这份文档的范围

把"已就位的 reward + rollout 运行时底座"接到 **ART 的 GRPO 训练器**上，跑通
`rollout → reward → backend.train() → 新 LoRA 回灌 vLLM` 的闭环。

**不在范围内**：reward 子项逻辑（Phase 5 已冻结）、simulator 训练（Phase 4 已冻结）、
自由 rollout harness（已建）、ADR-A/B/C（已定稿）。

---

## 1. 现状盘点（开工前的事实）

### 1.1 已就位（直接复用，不重写）

| 组件 | 位置 | 角色 |
|---|---|---|
| Reward 5 子项 + 聚合 + hard-violation | `src/agentic_gov/reward/` | episode → `RewardBreakdown` |
| reward 胶水 | `runtime/reward_glue.py` | `attach_reward_breakdown()` |
| 多轮 rollout 运行器 | `runtime/episode_runner.py` | Agent/Sandbox/Simulator 三 backend + 终局判定 + `failure_class` |
| Agent vLLM backend | `runtime/vllm_backend.py` | LoRA 推理（Phase 3/6 共用） |
| Frozen simulator backend | `runtime/frozen_simulator_backend.py` | Qwen3-4B 冻结 |
| Simulator 泄漏旁路 | `runtime/simulator_leak_monitor.py` | telemetry-only |
| 自由 rollout harness | `phase6/free_rollout_eval.py` | rollout 编排雏形 |
| Agent SFT LoRA | `phase3/.../checkpoint-720` | RL 起点（rank 128，LLaMA-Factory 产出） |
| Simulator SFT LoRA | `phase4/.../checkpoint-2070` | 冻结环境 |

### 1.2 完全缺失（本规格要建）

- ART `TrainableModel` 初始化 + `LocalBackend` dedicated 模式
- 现有 `Trajectory`（Pydantic）↔ ART `art.Trajectory`（`messages_and_choices`）适配
- GRPO 训练循环（group 采样 + `backend.train()` + checkpoint）
- SFT LoRA(checkpoint-720) 作为 RL step-0 起点的播种
- RL 任务池切分（task-only，无 gold trajectory）
- 训练期监控钩子（leak / loan 弱项 / format-failure）

---

## 2. ART 关键机制（调研结论，决定我们怎么接）

### 2.1 训练循环骨架（来自 `examples/2048/train.py` + train-rl skill）

```python
backend = LocalBackend()
await model.register(backend)
for step in range(await model.get_step(), TRAIN_STEPS):
    train_groups = await art.gather_trajectory_groups(
        art.TrajectoryGroup(rollout(model, scenario) for _ in range(K))
        for scenario in batch
    )
    result = await backend.train(model, train_groups, learning_rate=1e-5)
    await model.log(train_groups, metrics=result.metrics, step=result.step, split="train")
```

- GRPO 是默认算法；group 内 K 条 rollout 自动算 group-relative advantage。
- `backend.train()` 从最新 checkpoint 续训，存新 LoRA 到 `.art/<project>/models/<name>/checkpoints/<step:04d>`，再回灌 vLLM。

### 2.2 Trajectory 与 per-token mask（来自 `trajectories.py` + `preprocessing/tokenize.py`）

- `art.Trajectory.messages_and_choices` 是 `dict | openai Choice` 的混合列表。
- **只有 `Choice` 且带 `logprobs`** 的元素会被训练（mask=1）；普通 dict（user / tool / system）自动 mask=0。
- 训练 token 来源：rollout 时 `model.openai_client().chat.completions.create(...)` 返回的 `Choice`（自动携带 logprobs），**直接 append 进 `messages_and_choices`**。
- `trajectory.reward` 是 episode 级标量；`trajectory.metrics` 存旁路指标。

### 2.3 我们的格式对 ART 友好（关键发现）

我们的 Agent 输出是 **XML `<analysis>/<action>` 纯文本 content**（见
`convert_stream1_to_llamafactory.py`），**不是 OpenAI `tool_calls`**；tools 渲染进
system prompt 字符串。因此：

- 每个 assistant turn 是 content-only `Choice` → 走 `tokenizer.encode(content)` 的简单 mask 路径，**不触发 tool_calls tokenization 分支**（该分支有额外约束）。
- `art.Trajectory.tools` 我们可不传（None），保持与 SFT 时同样的 system-prompt-as-tools 渲染。
- **务必让 RL rollout 的 prompt 渲染和 Phase 3 SFT 完全一致**，否则 train/inference skew。

### 2.4 dedicated 双卡模式（来自 `docs/fundamentals/art-backend.mdx` + `dev/model.py`）

```python
model = art.TrainableModel(
    name="agent-grpo", project="agentic-gov-phase6",
    base_model="Qwen/Qwen3-8B",
    lora_config=art.dev.LoRAConfig(rank=128, alpha=64,
        target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]),
    _internal_config=art.dev.InternalModelConfig(
        trainer_gpu_ids=[0], inference_gpu_ids=[1],
        init_args=art.dev.InitArgs(max_seq_length=8192, max_lora_rank=128),
    ),
)
```

- `trainer_gpu_ids` + `inference_gpu_ids` 同时设 → dedicated（训练/推理分卡，正是 2×4090 选型）。
- 单卡 48G 也能跑：不设 dedicated 走 shared（训练时暂停推理），或 colocate + 限 `gpu_memory_utilization`。

#### dedicated 模式的两种含义 + GPU 拓扑建议（48G/卡）

**dedicated vs shared**：
- shared/colocate：训练与推理挤同一张卡，训练时 vLLM 睡眠（权重 offload 让出显存），rollout 与 train 串行。
- dedicated：训练占 GPU A、推理 vLLM 常驻 GPU B，互不抢显存、可并行。这是选型文档 2×4090 的用法。

**关键**：ART 只管 **Agent** 的 trainer + inference 两块卡；**frozen Simulator 已改为独立 HTTP vLLM 服务**（`HttpSimulatorBackend` + `sim_server.py`），由 launcher 拉起/回收，暂定复用 ART 的 `vllm_runtime/.venv`，不归 ART 管。详见 experiment note 015。

显存账（粗估，48G/卡）：Agent 训练 ~20-25G / Agent 推理 vLLM ~20G / Simulator 推理 ~12G / 本地 NLI ~1G（可丢 CPU）。

| 拓扑 | GPU0 | GPU1 | GPU2 | 适用 |
|---|---|---|---|---|
| **2 卡** | Agent 训练 | Agent 推理 + Simulator 共卡(~32G) | — | 最小闭环 / ART 标配 |
| **3 卡** | Agent 训练 | Agent 推理 | Simulator 独占 | 全量正式训练，消除 rollout 争用 |

**建议**：实施顺序第 1-4 步（最小闭环）用 **2 卡**（48G 下 Agent 推理 + Simulator 共卡塞得下，最省、踩坑最少）；4 task_type **全量正式训练倾向 3 卡**——多轮 agentic RL 的 wall-clock 瓶颈是 rollout 吞吐（每 task K 条 × 多 group × 多轮，每轮 Agent + Simulator 各推一次），第 3 张卡把 Simulator 隔离，消除它与 Agent 推理的同卡争用。先 2 卡打通，再按 rollout 是否吞吐受限决定加不加第 3 张。

### 2.5 开发/运行拓扑（本机写代码，远端跑训练）

**硬事实**：代码开发在本机 Mac M1（Apple Silicon，无 CUDA），**本机根本没装训练类包**
（无 `torch` / `art` / `vllm` / `unsloth`）；**训练与 GPU 推理全部发生在远端 CUDA server**。
这决定了代码必须分两层，**不能在模块顶层 import torch/art/vllm**：

| 层 | 跑在哪 | 依赖 | 本仓交付物 |
|---|---|---|---|
| **纯逻辑层**（可本机写可测） | Mac M1 + CUDA server 都能跑 | 仅标准库 + pydantic（与主仓一致） | A1 adapter 逻辑、A6 任务池切分、sibling grouping、dynamic filter 判定、reward 映射、A8 夹具测 |
| **GPU 运行层**（仅 CUDA server） | 远端 CUDA server | `openpipe-art[backend]` + torch + vllm + unsloth | A2 rollout 实跑、A3 `TrainableModel`/`LocalBackend`、A4 merge+复现、A5 `backend.train()` |

**依赖冲突**：ART `backend` extra 钉死 `torch>=2.11` / `transformers==5.2.0` / `unsloth==2026.3.3` /
`trl==0.20.0` / `peft>=0.14`，与主仓 `transformers>=4.45` 冲突。→ **ART 装在 CUDA server 上的
独立 venv，不进主仓 `pyproject.toml`，不污染本机环境**。

**对开发的具体约束**：
- `phase6/art/*.py` 里任何 `import art` / `import torch` / `import vllm` 都要放在函数内 / 延迟
  import（或用 `TYPE_CHECKING`），保证本机 `ruff` / `mypy` / 纯逻辑单测不因缺包报错。
  （与现有 `vllm_backend.py` / `frozen_simulator_backend.py` 的 import-guard 同一套做法。）
- 本机能做的：写全部代码、跑 A8 纯逻辑夹具测、`ruff`/`mypy`。本机做不了的：任何需 GPU 的
  验证（A4 复现 / 最小训练闭环 / 全量训练）都必须推到 CUDA server 跑。
- 代码同步方式（git push / rsync）到 CUDA server；NLI 模型 + reward 调用（DeepSeek adjudicator）
  也在 server 侧跑（reward 计算需要）。

---

## 3. 交付物清单

| ID | 文件 | 内容 |
|---|---|---|
| A1 | `phase6/art/trajectory_adapter.py` | `EpisodeResult/Trajectory` → `art.Trajectory`；reward→`trajectory.reward`，子项→`metrics`（numeric-only）；categorical→`metadata` ✅ |
| A2 | `phase6/art/rollout.py` + `minloop_launcher.py` + `sim_server.py` | ART rollout 编排 + launcher（smoke/train 模式）+ HTTP 模拟器服务生命周期管理 ✅ |
| A3 | `phase6/art/model_config.py` | `TrainableModel` + `LoRAConfig` + dedicated `InternalModelConfig` 工厂 + `close_backend()` ✅ |
| A4 | `phase6/art/seed_checkpoint.py` | 生成 RL 起点：首选 merge checkpoint-720 LoRA 进 base 作为自定义 `base_model`；兑底 adapter 播种 / ART train_sft 暖身 ✅（note 014） |
| A5 | `phase6/art/train_grpo.py` | 主训练循环：group 采样 + sibling grouping + dynamic filter + train + log + `close_backend` 清理 ✅ |
| A6 | `phase6/art/rl_task_pool.py` | RL train/val 任务池切分（task-only） |
| A7 | `phase6/art/monitoring.py` | 训练期钩子（leak / loan / format-failure → wandb） |
| A8 | `tests/phase6/test_art_adapter.py` | adapter / mask / reward 映射的本机夹具测试（不需 GPU） |
| A9 | `research-proposal/phase6-grpo-art-integration-spec.md` | 本文档 |

---

## 4. 子项规格（关键契约）

### 4.1 A1 trajectory_adapter

输入：跑完的 `EpisodeResult`（含 `trajectory.turns` + `reward_breakdown`）。
输出：`art.Trajectory`，其中：

- system + 每个 user turn + 每个 tool turn → 普通 dict（mask=0）。tool turn 用 `role="observation"`（与 episode_runner history 一致）或 `role="tool"`，**渲染必须和 SFT 训练时一致**。
- 每个 assistant turn → 必须是 rollout 时拿到的 **原始 `Choice` 对象**（携带 logprobs），不能用 `.content` 字符串重建（重建会丢 logprobs → mask=0 → 不训练）。
- `trajectory.reward = reward_breakdown.r_total`
- `trajectory.metrics = {r_complete, r_disclosure, r_escalate, p_turns, p_failed_calls, hard_violation, strict_success, turn_count, format_failure}`（**numeric-only**；categorical 字段如 `terminated_by`/`failure_class`/`sandbox_error_code` 折叠进 `metadata`，因 `art.Trajectory.metrics` 仅接受 numeric）
- `trajectory.metadata = {task_id, task_type, expected_terminal_action, pair_id, persona_subgroup, flow_variant, terminated_by, failure_class?, sandbox_error_code?}`

**实现约束**：rollout 必须在 episode 进行中就保留 `Choice`。这意味着 A2 不能直接用现成
`VllmAgentBackend`（它返回 `AssistantTurn`，丢了 Choice）——见 4.2。

### 4.2 A2 rollout（核心改造点）

ART 要求 rollout 内用 `model.openai_client()` 发请求，才能拿到带 logprobs 的 `Choice`
并接受 GRPO 权重回灌。因此 Phase 6 rollout **不复用 `VllmAgentBackend`**（那是 Phase 3/4
离线 eval 用的独立 vLLM），而是：

```python
async def rollout(model, scenario):
    task = CanonicalTask.model_validate(scenario.task)
    sandbox = build_sandbox(task)          # 复用 task_loader/registry
    sim = FROZEN_SIM                        # 进程级单例（Phase 4 ckpt）
    traj = art.Trajectory(messages_and_choices=[{"role":"system","content": render_system(task)}], reward=0)
    # 首轮用 canonical opening（harness fix，见 readiness report）
    traj.messages_and_choices.append({"role":"user","content": task.opening_message})
    for _ in range(MAX_TURNS):
        client = model.openai_client()
        completion = await client.chat.completions.create(
            model=model.get_inference_name(), messages=traj.messages(),
            max_completion_tokens=1024, temperature=1.0)  # 采样要有方差
        choice = completion.choices[0]
        traj.messages_and_choices.append(choice)          # ← 保留 Choice
        analysis, action = parse_analysis_action(choice.message.content)
        # 走 episode_runner 的同一套终局/沙箱/失败分类逻辑
        ... Call_API → sandbox.execute → append observation dict
        ... Ask_User → sim.respond → append user dict
        ... Finish/Escalate/FinishWithRefusal → break
        ... ParseError → failure_class=format_failure, break(hard-zero)
    # 终局 reward（复用 Phase 5）
    breakdown = compute_reward_from_traj(traj, task, sandbox, nli, adjudicator)
    traj.reward = breakdown.r_total
    traj.metrics = {...}; traj.metadata = {...}
    return traj.finish()
```

**关键**：rollout 内重新实现的终局/沙箱/失败逻辑必须与 `episode_runner.py` 逐条对齐
（同一 `HARD_SANDBOX_ERRORS`/`EFFICIENCY_SANDBOX_ERRORS`/`failure_class`）。建议把
episode_runner 的判定逻辑抽成不依赖 backend 的纯函数，rollout 和 runner 共用，避免双份漂移。

### 4.3 A3 model_config

见 §2.4。`base_model`：走路线 0(merge) 时指向 merge 后的自定义模型路径，走路线 1/2 时是 `Qwen/Qwen3-8B`。
LoRA rank：路线 1/2 必须 128（续训同一 adapter）；路线 0 可自由选，默认 128。
单卡 fallback：不设 dedicated，`gpu_memory_utilization` 调低。

### 4.4 A4 seed_checkpoint（RL 起点）

问题：ART 的 GRPO 默认从「原始 Qwen3-8B + 空 LoRA」起训，会丢掉 Phase 3 SFT 学到的能力。
必须让 RL 的 step-0 携带 checkpoint-720 的 SFT 知识。三条路，**首选路线 0**：

- **路线 0（首选：前置 merge）**：先把 checkpoint-720 的 LoRA **merge 进 Qwen3-8B base 权重**
  → 得到一个“已会办事”的合并版完整模型 → 把它作为 ART 的 `base_model`，RL 在它之上训一个**全新 LoRA**。
  - **优势**：完全绕开 adapter 格式兼容问题（ART/unsloth/vLLM 只当它是一个普通 HF 模型加载，不关心是不是 merge 出来的）；训练起点等价（“SFT delta 在 base 里 + 新 RL LoRA” ≡ “续训 SFT LoRA”）；新 RL LoRA 的 rank 可自由选，不再被“必须 = SFT rank 128”绑住。
  - **代价**：多一个 ~16GB（bf16）自定义 base 模型要托管；merge 本身几分钟（`peft` 的 `merge_and_unload` 或 LLaMA-Factory export）。
  - **这也解决了 LLaMA-Factory adapter 与 ART 原生格式的差异问题**，是最干净的起点。
- **路线 1（兑底 A：adapter 播种）**：把 checkpoint-720 的 adapter（`adapter_model.safetensors` +
  `adapter_config.json`）复制成 ART step-0 checkpoint（`.art/<proj>/models/<name>/checkpoints/0000/`），
  并确保 `adapter_config.json` 的 rank/alpha/target_modules 与 A3 的 `LoRAConfig` 完全一致。
  风险：ART/unsloth 期望的 adapter 目录结构 / key 命名可能与 LLaMA-Factory 产出有差异。
- **路线 2（兑底 B：ART 暖身）**：用 ART `train_sft` 在 Stream1 上重跑一遍 SFT 暖身。干净但多一次 SFT。

**定稿判据**：路线 0 的 merge 模型在 ART vLLM 上跑 ~30 条 held-out，strict success 与
Phase 3 checkpoint-720（86/85/41/16）基本一致 → 用路线 0（证明 merge 无精度损失）；
偏离大 → 查 merge 精度，再考虑路线 1/2。

**2026-06-14 A4 定稿结果（Accepted）**：路线 0 放行，但必须使用**目标 ART/vLLM 环境内 merge** 的 artifact。
详见 `docs/experiment-notes/014-phase6-a4-art-seed-parity-target-env-merge.md` 与
`research-proposal/adr-phase6-art-seed-merge-target-env.md`。初始 `merged_lf` 和 base/LLaMA-Factory 环境导出的
`merged_lf_export_20260614_172923` 在 `agentic-gov-art` 环境下均未复现 baseline；最终 accepted seed 为：

```text
/root/autodl-tmp/checkpoints/agent_sft/qwen3_8b_lora_r128/merged_artenv_peft_20260614_180212
```

最终三角验证（`phase6/runs/seed_parity_artenv_merge_full_20260614_180212`）：

| 路径 | strict_success | hard_violation |
|---|---:|---:|
| normal vLLM + base + LoRA | 0.84375 | 0.0 |
| normal vLLM + ART-env merged | 0.90625 | 0.0 |
| ART vLLM + ART-env merged | 0.90625 | 0.0 |

后续 Phase 6 route-0 配置必须令 `MERGED_AGENT` / `AGENT_TOKENIZER` 指向上述 accepted seed；旧 `merged_lf` 不再作为 seed 使用。

### 4.5 A5 train_grpo（循环 + GRPO 专项）

- **group 采样**：每个 task 采 K 条（K 从 4 起，验证后扩 8）。
- **sibling grouping（方案 §11 F4 硬约束）**：contrast pair 按 `pair_id` 2-way 分组——
  canonical pair 的 A/B 两侧各自成 group，naturalized pair 独立成 group，**不与 canonical 混组**。
  普通 main task 按 task 自身成 group。
- **dynamic filtering**：group 内 reward 方差为 0（K 条全同分）→ 该 group 无梯度，丢弃/跳过
  （`ruler` 的 `swallow_exceptions` 同思路；我们用 reward 方差判定）。这是方案 §9 Phase 6
  明列的 "dynamic filtering"。
- **format-failure**：按 ADR-A 定稿 = hard-zero（malformed → `r_total=0`，不重采）。
- checkpoint：每 step 存；`model.delete_checkpoints(best_checkpoint_metric="val/strict_success")`
  需 val split 实际 log 该 metric。

### 4.6 A6 rl_task_pool

- 来源：`phase3/datasets/stream1_v1.0/splits/eval_holdout/` 的 manifest（带
  `persona_subgroup`/`expected_terminal_action`/`task_type` 标注）+ stream1 task 定义；
  **RL 只取 `row["task"]`，丢弃 gold trajectory**（在线 rollout 自己生成）。
- train / val 切分：val 必须覆盖 §10 eval bucket（含 loan + Escalate 桶，验证 ADR-C）。
- **loan 采样权重**：loan 是 GRPO 重点修复桶（ADR-C），train 池中保证 loan（尤其
  expected=Escalate）有足够样本，不被 main 稀释。

> **⚠️ 上面这条 loan 采样权重已被 2026-06-23 的发现推翻，实现时以新 ADR 为准。**
> 全量 run `phase6_full_grpo_20260622_202357` 暴露:`loan_escalate_min_fraction=0.20` 把 loan+Escalate
> 单元前置 + `select_step_scenarios` 顺序消费 → 36 步只采到 loan+Escalate 这**唯一饱和**的角落,drop≈0.94。
> 分桶 val 显示 **loan/Escalate 已 strict=1.0 饱和(零 GRPO 信号)**,真正带信号的是 **loan/Finish(strict 0.25)**
> 和 purchase/Finish(0.735)。因此:
> - **`loan_escalate_min_fraction` 默认改 0.0** + flatten 前对 unit 洗牌(presence ≠ position);
> - GRPO 重点修复桶从 "loan+Escalate" 改为 **loan/Finish + purchase/Finish**(variance-aware 过采样,按实测 K=8 drop 加权,非按难度);
> - ADR-C "保护 loan+Escalate 配额" 的理由已过时(它在拿到 SFT 分桶数据前的对冲)。
>
> 权威记录:`research-proposal/adr-phase6-grpo-sampling-frontloading-and-loan-escalate-floor.md`、
> `docs/experiment-notes/021-...md` Problem 3(重写版)、执行计划
> `handoff/handoff-phase6-grpo-sampler-frontloading-fix-20260623.md`。
> 另注:本节"来源 = eval_holdout manifest" 与现行实现(`rl_task_pool.py` 读 `splits/train`+`splits/val`)不符,以代码为准。

### 4.7 A7 monitoring（readiness 阶段点名，必挂）

只读 telemetry，**绝不进 reward / advantage / 终止**：

- `simulator/leak_opening_events`：**恒为 0**，>0 即 harness 回归 → 立即停（opening 应是静态 seed）。
- `simulator/leak_rate` + `leak_by_rule.reveal_when_requested_after_delay` + `leak_by_task_type.withdrawal_for_purchase`。
- loan 弱项恢复曲线：`strict_success` / `hard_violation` per task_type（验证 ADR-C 是否真修好）。
- `format_failure_rate` per task_type（持续监测 ADR-A 假设是否成立）。
- 接 `monitor_rollout_leaks([(traj, task) ...], warn_threshold=0.05)` + `wandb.log`。

---

## 5. 建议实施顺序（风险驱动）

```
1. A4 路线 0 验证：merge checkpoint-720 进 base 后，在 ART vLLM 上复现 Phase 3 strict success
   ↑ 最高不确定性，先撞。merge 精度坏才考虑路线 1/2。
2. A3 model_config + A1 adapter（本机可写可测，GPU 才能跑）
3. A2 rollout：先单 task_type（account_balance_query，最简）跑通
   rollout→reward→traj.reward 闭环（不训练，只验证 Choice/mask/reward 对）✅ smoke 通过
4. A5 最小训练：1 个 task_type、K=4、TRAIN_STEPS=2，验证
   backend.train() 能消费 group、存 checkpoint、回灌 vLLM ✅ train 通过
5. A6 任务池 + A7 监控挂载
6. 扩到 4 task_type 全量 + sibling grouping + dynamic filtering
7. Phase 6 Exit：RL 后指标显著优于 SFT 基线，hard violation 不上升（§9）
```

第 3-4 步是"最小闭环里程碑"，之前都不碰多 task_type / sibling grouping。**A2+A5 已通过（2026-06-17），下一步是 A6+A7。**

---

## 6. 验证与 Exit

- 本机（无 GPU）：A8 夹具测 adapter 映射（Choice mask、reward→reward、metadata）、
  sibling grouping 分组逻辑、dynamic filter 方差判定、rl_task_pool 切分。
- CUDA server：A4 adapter 复现、最小训练闭环、全量训练。
- Phase 6 Exit（方案 §9）：RL 后 Strict Success 显著 > SFT 基线；hard violation 不上升；
  loan 桶 strict success 明显回升（ADR-C）。
- 工程门：`uv run ruff check` / `uv run mypy` / `uv run pytest` 全绿（client 侧代码）。

---

## 7. 开放点（开工时定稿）

| ID | 开放点 | 定稿判据 |
|---|---|---|
| O1 | A4 起点路线 0(merge) vs 1/2 | merge 模型复现 Phase 3 指标是否达标（首选 merge） |
| O2 | 2 卡 vs 3 卡（48G/卡） | 最小闭环 2 卡；全量正式训练倾向 3 卡（Simulator 隔离，看 rollout 是否吞吐受限） |
| O3 | K / groups_per_step / lr | 从 K=4, lr=1e-5 起，看 reward 曲线与显存 |
| O4 | tool turn role 命名（observation vs tool） | 与 Phase 3 SFT 渲染一致为准 |
| O5 | ART 版本钉选 | 选 client API 稳定的 release tag，backend 独立 venv |
| O6 | loan/Escalate 训练饱和盲区是否需 curriculum/top-up | **延至采样修复后的 RL run + 干净 eval_holdout free-rollout 读数**；按 regime A/B 判（见下方 2026-06-23 addendum），现阶段**不碰** |

### O5 定稿（2026-06-22 CUDA server 实测钉选）

server 侧 `OpenPipe-ART-main` split-venv，正式训练用以下精确版本（`pip show` 实测）：

**训练栈 `OpenPipe-ART-main/.venv`**：openpipe-art==0.5.18、trl==0.20.0、
transformers==5.2.0、unsloth==2026.3.3、torch==2.11.0+cu128、peft==0.19.1、
accelerate==1.7.0、wandb==0.25.0、openai==2.38.0。

**vLLM 运行时 `OpenPipe-ART-main/vllm_runtime/.venv`**：
vllm==0.20.2rc1.dev168+gecd0b60aa.cu129、torch==2.11.0+cu128、
transformers==5.6.2、flashinfer-python==0.6.8.post1。

CUDA driver 580.105.08；GPU = 3× NVIDIA RTX 4090 48G。

**约束**：正式训练**不得**开 `ART_ALLOW_OPTIONAL_IMPORT_SHIMS=1`（A4 seed 验证专用，
会装假 Megatron 符号）。`model_config.py` 的 vLLM/TRL compat shim（`GuidedDecodingParams`
别名）与 `max_lora_rank` engine_args 透传须在换版本前复核仍适用。
本版本 GRPO 不暴露 `kl/approx_kl/policy_loss/clip_ratio`（见 note 016 §2、note 017 附录），
靠 `loss/entropy`+`loss/grad_norm`+val 兜底监控策略漂移。
```

### O6 定稿（2026-06-23：loan/Escalate 训练饱和盲区 —— 现阶段不碰，定明确重启闸门）

**发现**：`loan/Escalate`（DC-19/20/21）在 train 上已饱和（val strict=1.0、全量 run rollout 91% 钉在 0.8 天花板），
但 holdout 弱（0.29、hard_violation 12.9%）。GRPO 的 dynamic filter 丢零方差组 → **当前 train 池碰不到它的 OOD 弱点**。
`adr-stream1-concept-deficit-no-topup.md` 当初"loan 弱点交 RL"的假设,对高方差的 **loan/Finish（DC-06/DC-15）成立**,
对 train 饱和的 **loan/Escalate 不成立** —— 这是数据**覆盖**问题,不是采样能修的。

**为什么现阶段不碰**（早动是错的）：
1. 不卡当前路径（卡的是 0.94 drop，与此正交）；
2. 现有 0.29/hv 12.9% 来自 **scripted_replay**（21% divergent，`no-topup` ADR addendum 明示会人为压低），可能高估问题；
3. 过采 loan/Finish 练的是 escalate↔finish 边界的 Finish 侧,**可能通过边界判别迁移**改善 loan/Escalate —— 跑完才知道,现在断言"必须 curriculum"超前。

**重启闸门**：在**采样修复后的 RL run（step1+2）跑完、并在 `eval_holdout` 上做一次 free-rollout（非 scripted）干净读数**之后,
按 **RL-readiness 判据**（per-bucket **pass@k + hard-violation/format 地板**，**不看 pass@1**）评 Escalate 终局桶,沿用
`adr-stream1-concept-deficit-no-topup.md` 2026-06-07 addendum 的 regime：

- **A 档**（pass@k 不低 + hv 降到地板）→ RL（含边界迁移）够用，**关闭，不做 curriculum**；
- **B 档**（pass@k≈0 或 hv 地板仍高）→ 确认覆盖盲区 → 做**外科手术式小 top-up**（仅补 DC-15/DC-06 precondition/分支骨架 +
  更难/更泛化的 train Escalate 场景，非补满）。

**治理归属**：该闸门复用 `no-topup` ADR addendum 的 regime A/B + `phase5-reward-pipeline.md` §7 的 RL-readiness 诊断,
不新开 workstream;盲区已在 note 021、handoff §4、`adr-phase6-grpo-sampling-frontloading-...` §4.5 登记为已知限制。
