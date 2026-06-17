# Handoff: Phase 6 正式 GRPO 训练 — ART 接入

> 创建时间: 2026-06-09
> 工作目录: `/Users/sunxichen/Projects/agentic-gov`
> 分支: `sunxichen/phase6-rl-exp`（4 个 readiness commit 未 push，无 upstream）
> 上游 handoff: `handoff/handoff-phase6-free-rollout-20260609.md`

---

## 0. 这次 handoff 要你做什么

把 Phase 5 已就位的 reward + 已建好的 rollout 运行时底座，接到 **OpenPipe ART 的 GRPO
训练器**上，跑通 `rollout → reward → backend.train() → 新 LoRA 回灌 vLLM` 的完整闭环，
完成 4 个 task_type 的 GRPO 精调。

**权威文档（先读，不在本 handoff 重复）**：
- 实施规格：`research-proposal/phase6-grpo-art-integration-spec.md`（交付物 A1–A9、子项契约、
  实施顺序、开放点）。
- 选型依据：`research-proposal/技术选型-模型与RL框架.md`（为什么是 ART + 2×4090 dedicated）。
- 前置闭环：`phase6/free-rollout-readiness-report.md`（ADR-A/B/C 已定稿、harness fix 已落）。

---

## 1. 前置状态（全绿，可直接进 GRPO）

- ADR-A（格式失败 → hard-zero，不重采）已 Accepted。
- B（loan `target_turns=16`）复测后保持。
- C（loan 决策边界弱项）基线已建，列为 GRPO 重点修复桶。
- harness 开场播种 bug 已修（首轮用 canonical `opening_message`）；leak 9.8%→2.78%。
- 剩余 `reveal_when_requested_after_delay` 偏急 → ADR 判定不阻断，降为训练期监控项。
- Reward 管线（Phase 5）merge 进 main，release gate G1–G4 全绿。

---

## 2. ART 调研结论（已读源码，落进 spec §2，这里给最关键 5 条）

1. **训练循环**：`backend.train(model, trajectory_groups, learning_rate=...)`，GRPO 是默认算法；
   group 内 K 条 rollout 自动算 group-relative advantage。骨架见 `examples/2048/train.py`。
2. **per-token mask 自动**：`art.Trajectory.messages_and_choices` 里只有带 logprobs 的
   **`Choice` 对象**会被训练；user/tool/system 普通 dict 自动 mask=0。**assistant turn 必须 append
   rollout 时拿到的原始 Choice，不能用 content 字符串重建**（重建丢 logprobs → 不训练）。
3. **我们的格式对 ART 友好**：Agent 输出是 XML `<analysis>/<action>` 纯文本 content，不是
   OpenAI tool_calls，tools 进 system prompt。→ 走简单 content mask 路径，不碰 tool_calls
   tokenization 分支。`Trajectory.tools` 传 None。
4. **dedicated GPU 模式 + 拓扑**：`InternalModelConfig(trainer_gpu_ids=[0], inference_gpu_ids=[1])`
   = dedicated（Agent 训练/推理分卡、可并行）。**ART 只管 Agent 两块卡；frozen Simulator 已改为独立
   HTTP vLLM 服务**（`HttpSimulatorBackend` + `sim_server.py`），由 launcher 拉起/回收，暂定复用 ART
   的 `vllm_runtime/.venv`。详 experiment note 015。拓扑建议（48G/卡）：最小闭环用 **2 卡**
   （GPU0 Agent 训练 / GPU1 Agent 推理 + Simulator 共卡～32G）；4 task_type 全量正式训练
   **倾向 3 卡**（第 3 张隔离 Simulator，消除 rollout 争用，提吞吐）。详 spec §2.4。
5. **本机无训练栈 + 依赖冲突**：代码在 Mac M1（无 CUDA）开发，本机不装 `torch`/`art`/`vllm`；
   训练全在远端 CUDA server。ART backend 钉死 `transformers==5.2.0` / `torch>=2.11` / `unsloth==2026.3.3`，
   与主仓 `transformers>=4.45` 冲突 → **装在 server 独立 venv，import 必须延迟**。详 §8。

---

## 3. 实施顺序（风险驱动，spec §5 详版）

```
1. A4 起点 ★最高风险先撞：**首选前置 merge**——把 checkpoint-720 的 LoRA merge 进 Qwen3-8B base，
   得到自定义 `base_model`，RL 在其上训全新 LoRA。验证：merge 模型在 ART vLLM 上复现
   Phase 3 strict success（86/85/41/16）。达标 → 用 merge；偏离大 → 查精度后考虑兑底
   （路线 1 adapter 播种 / 路线 2 ART train_sft 暖身）。merge 同时绕开了 LLaMA-Factory adapter
   与 ART 原生格式的不确定性。
2. A3 model_config + A1 trajectory_adapter（本机可写可测）
3. A2 rollout：单 task_type（account_balance_query 最简）跑通 rollout→reward→traj.reward
   （先不训练，只验证 Choice/mask/reward 映射对）✅ **smoke 通过（2026-06-17）**
4. A5 最小训练：1 task_type、K=4、TRAIN_STEPS=2，验证 backend.train 消费 group +
   存 checkpoint + 回灌 vLLM ✅ **已通过（2026-06-17）**
5. A6 任务池 + A7 监控挂载
6. 扩到 4 task_type 全量 + sibling grouping + dynamic filtering
7. Phase 6 Exit（§6）
```

第 3-4 步是"最小闭环里程碑"，之前不碰多 task_type / sibling grouping。

---

## 4. 必须遵守的硬约束

- ❌ **不复用 `VllmAgentBackend` 做 RL rollout**：它返回 `AssistantTurn`（丢了 Choice/logprobs）。
  RL rollout 必须用 `model.openai_client().chat.completions.create(...)` 拿带 logprobs 的 Choice。
  （`VllmAgentBackend` 仍用于 Phase 3/7 离线 eval。）
- ✅ **rollout 的终局/沙箱/失败分类必须与 `episode_runner.py` 逐条对齐**（同一
  `HARD_SANDBOX_ERRORS` / `EFFICIENCY_SANDBOX_ERRORS` / `failure_class`）。建议把 runner 判定
  抽成纯函数，rollout 和 runner 共用，避免双份漂移。
- ✅ **RL rollout 的 prompt 渲染必须与 Phase 3 SFT 完全一致**（system-prompt-as-tools、tool turn
  role 命名），否则 train/inference skew。
- ✅ **首轮用 canonical `task.opening_message` 播种**，不让 simulator 空 history 生成（harness fix，
  已在 `episode_runner.initial_user_source="task_opening_message"`）。
- ✅ **sibling grouping 按 `pair_id` 2-way**（方案 §11 F4）：canonical pair A/B 各自成 group，
  naturalized pair 独立成 group，不与 canonical 混。
- ✅ **dynamic filtering**：group 内 reward 方差=0 → 丢弃（方案 §9 Phase 6 明列）。
- ❌ **leak monitor / simulator 信号绝不进 reward / advantage / 终止**
  （`adr-simulator-information-boundary.md` / `phase6/MONITORING.md`）。
- ⚠️ **LoRA rank**：走路线 1/2（续训同一 adapter）时 rank 必须 = 128（与 SFT 一致）；走路线 0（merge）
  时新 RL LoRA 的 rank 可自由选（不再继承 SFT adapter），默认仍用 128 保持一致。
- ❌ **不重新校准 Phase 5 reward / Phase 4 simulator**（都已冻结）。

---

## 5. 关键代码地标

- Reward 入口：`src/agentic_gov/runtime/reward_glue.py` `attach_reward_breakdown()`；
  聚合 `src/agentic_gov/reward/aggregate.py compute_reward()`。
- Rollout 底座：`src/agentic_gov/runtime/episode_runner.py`（`HARD_SANDBOX_ERRORS`@:39 /
  `EFFICIENCY_SANDBOX_ERRORS`@:50 / `failure_class` / `initial_user_source`）。
- 自由 rollout 编排雏形（直接参考改造）：`phase6/free_rollout_eval.py`。
- Sandbox 构造：`phase6/free_rollout_eval.py` 的 `_make_sandbox` / `task_loader` / `TaskTypeRegistry`。
- Frozen simulator：`src/agentic_gov/runtime/frozen_simulator_backend.py`。
- Leak monitor：`src/agentic_gov/runtime/simulator_leak_monitor.py`（已支持 `by_timing` 分桶）。
- 监控登记：`phase6/MONITORING.md`（含 delayed-reveal 监控项 + opening leak 必须恒 0）。
- Prompt 渲染真相源：`phase3/data/convert_stream1_to_llamafactory.py`
  （`tools_string_for_task_type` / `<analysis>/<action>` 渲染）。
- SFT checkpoint：`phase3/eval_result/agent_sft/checkpoint-720`（RL 起点）。
- Simulator checkpoint：`phase4/eval_result/simulator_sft/checkpoint-2070`（冻结）。
- RL 任务池来源：`phase3/datasets/stream1_v1.0/splits/eval_holdout/`（manifest + task；只取 `row["task"]`）。

---

## 6. Phase 6 Exit（方案 §9）

- RL 后 Strict Success 显著优于 SFT 基线；hard violation 不上升。
- **loan 桶 strict success 明显回升**（验证 ADR-C 修复假设）。
- 训练期监控：`simulator/leak_opening_events` 恒为 0（>0 即 harness 回归立即停）；
  format-failure 率持续 <5%（维持 ADR-A 假设）。
- 工程门：client 侧代码 `uv run ruff check` / `uv run mypy` / `uv run pytest` 全绿。

---

## 7. 开放点（开工时定稿，spec §7）

| ID | 开放点 | 判据 |
|---|---|---|
| O1 | A4 起点路线 0(merge) vs 1/2 | merge 模型在 ART vLLM 复现 Phase 3 指标是否达标（首选 merge） |
| O2 | 2 卡 vs 3 卡（48G/卡） | 最小闭环 2 卡；全量正式训练倾向 3 卡（Simulator 隔离） |
| O3 | K / groups_per_step / lr | 从 K=4, lr=1e-5 起，看 reward 曲线与显存 |
| O4 | tool turn role 命名 | 与 Phase 3 SFT 渲染一致为准 |
| O5 | ART 版本钉选 | 选 client API 稳定 release tag；backend 独立 venv |

---

## 8. 环境信息（关键：本机写代码，远端跑训练）

**代码在本机 Mac M1（Apple Silicon，无 CUDA）开发，本机根本没装训练类包**
（无 `torch` / `art` / `vllm` / `unsloth`）；**训练与 GPU 推理全部在远端 CUDA server**。详 spec §2.5。

- 代码分两层：**纯逻辑层**（本机可写可测，A1/A6/sibling/dynamic-filter/reward 映射/A8）仅依赖标准
  库+pydantic；**GPU 运行层**（A2 rollout 实跑/A3/A4 merge/A5 train）仅 CUDA server。
- **`phase6/art/*.py` 中 `import art`/`torch`/`vllm` 必须放函数内或延迟 import**（同现有
  `vllm_backend.py` / `frozen_simulator_backend.py` 的 import-guard），保证本机 ruff/mypy/单测不报错。
- 本机做：写代码 + A8 纯逻辑夹具测 + `uv run ruff check . / mypy / pytest`（client 侧）。
- CUDA server 做：代码 git push/rsync 过去后，A4 merge+复现 / 最小训练闭环 / 全量训练；
  ART 装在 server 上的**独立 venv**（`pip install openpipe-art[backend]`，不进主仓 pyproject）。
- Python 3.12（`uv`）。
- 基座：Agent `Qwen/Qwen3-8B`（走路线 0 时为 merge 后的自定义模型）+ LoRA rank 128；Simulator `Qwen3-4B` 冻结。
- 本地 NLI（reward 用，跑在 server）：`models/huggingface/MoritzLaurer__mDeBERTa-v3-base-mnli-xnli`。
- adjudicator（reward 用）：DeepSeek-v4-flash，`.env` 注入，勿外泄。
- 算力：CUDA server——最小闭环 2×48G，全量正式训练倾向 3×48G（选型 §4）。

---

## 9. Suggested Skills

- **`pi-subagents`**：A4 adapter 兼容性验证 / 多 task_type 全量训练可并行委派子代理。
- **`tdd`**：A1 adapter 的 Choice-mask / reward 映射有明确 I/O，适合先写 A8 夹具做 red 测试。
- **`diagnose`**：若 RL rollout 与 Phase 3 SFT 在同一 task 上行为漂移（train/inference skew），
  进入诊断循环定位 prompt 渲染差异。

---

## 10. 待办：当前分支未 push

`sunxichen/phase6-rl-exp` 有 4 个 readiness commit（`906efe4` / `859657e` / `e446ab5` / `0aa6dd8`）
+ 本次新增的 spec/handoff，均未 push 也无 upstream。开工前先与用户确认是否
`git push -u origin sunxichen/phase6-rl-exp`（动远端，需用户许可）。
