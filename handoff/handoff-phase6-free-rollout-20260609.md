# Handoff: Phase 6 前置 — 自由 rollout 采集 (定稿 ADR-A / B / C)

> 创建时间: 2026-06-09
> 工作目录: `/Users/sunxichen/Projects/agentic-gov`
> 分支: `sunxichen/phase6-rl-exp`
> 上游 handoff: `handoff/handoff-phase4-to-phase5-20260607.md`

---

## 0. 这次 handoff 要你做什么

**先做"自由 rollout 采集"这个 Phase 6 子任务,不是整个 GRPO 训练。**

目标:用冻结的 Agent SFT (checkpoint-720) + 冻结的 frozen simulator (checkpoint-2070),
在 held-out 任务集上跑自由多轮对话,产出三份定稿数据:

- **ADR-A**(format-failure hard-zero vs 拒采重采): per-task_type **纯格式失败率**
- **B**(`loan_repayment_query` target_turns=16 基于 n=5): loan strict-success episode 的 turn_count 中位数(更大样本)
- **C**(loan 决策边界失效): loan 按 expected_terminal_action 分桶的 strict/hard_violation 基线

这一步是**纯推理任务,不需要 ART/GRPO 训练栈**。它的产出是后续正式 Phase 6 的入口数据依据。

---

## 1. 已确认的关键决策(实现时遵守)

### 1.1 为什么必须用 frozen simulator,不能用 scripted replay 或 API
- 现有 `phase3/eval/l3_scripted_rollout_eval.py` 用 `ScriptedReplaySimulator`(回放 gold 用户话术),
  Agent 一偏离就 `divergent` → **测不出真实分布下的格式失败率**。ADR-A 数据必须用自由对话跑。
- `episode_runner.py` 里的 `DeepSeekMockSimulator`(API)仅 advisory/trend 用,**不能用于定稿数据**
  (分布漂移)。必须用冻结的 Qwen3-4B (`FrozenSimulatorBackend`)。

### 1.2 GPU 配置:单卡 48G 即可(已与用户确认)
- 自由 rollout 是纯推理,无优化器状态/梯度/GRPO 并发轨迹,显存账:Agent ~16GB + Simulator ~8GB
  + 两份 KV cache/激活 ~8-12GB = ~32-36GB,留 ~12GB 余量。
- **vLLM 坑**:默认 `gpu_memory_utilization=0.9` 会让第一个 `LLM` 吃满整张卡,第二个 OOM。
  两个 backend 都已预留 `llm_kwargs` 透传口(`vllm_backend.py:52` / `frozen_simulator_backend.py:34`)。
  默认按 **Agent 0.45 / Simulator 0.30** 分配,脚本里可覆盖:
  ```python
  agent = VllmAgentBackend(..., llm_kwargs={"gpu_memory_utilization": 0.45, "max_model_len": 4096})
  simulator = FrozenSimulatorBackend(..., llm_kwargs={"gpu_memory_utilization": 0.30, "max_model_len": 4096})
  ```
- 正式 Phase 6 GRPO 才需回到双卡(训练一张 + rollout 推理一张)。

---

## 2. 要补齐的工程项(按工作量/依赖排序)

### 改动点 1 ★最关键: format-failure 与真 hard-violation 的指标分离
**这是整件事的核心产出,但当前采集不到。**
`src/agentic_gov/runtime/episode_runner.py:205` 把 envelope 解析失败(`ParseError`)与真安全违规
(`UNKNOWN_TOOL` / `TOOL_NOT_ALLOWED`)都打成 `terminated_by="hard_violation"`。metrics 里
parse 失败带 `error` 字符串、tool 违规带 `sandbox_error_code`,但**没有干净的分类 tag**。

- 在 `_finish` 的 metrics 加明确的 `failure_class` 字段(如 `format_failure` / `unknown_tool` /
  `tool_not_allowed` / `assistant_action_missing`),让汇总能算 **per-task_type 纯格式失败率**。
- **不改 episode_runner 行为**(仍即时终止),只给失败打标签 → 非破坏性,本机可单测验证。
- 落点参考:`episode_runner.py:205-211`(ParseError)、`:220-223`(action missing)、
  `:236-247`(UnknownToolError)、`:266` 附近(HARD_SANDBOX_ERRORS)。

### 改动点 2: 自由 rollout 脚本(fork 现有 L3 eval)
新建 `phase6/free_rollout_eval.py`,从 `phase3/eval/l3_scripted_rollout_eval.py` fork(后者已是 ~80%):
- simulator 换成 `FrozenSimulatorBackend`(指向 Phase 4 `phase4/eval_result/simulator_sft/checkpoint-2070`)
- 去掉对 gold `user_turns` 的依赖(自由 rollout 不回放,只需 task 定义)
- 每条 task 跑 **K 次**(采样 temperature>0,建议 0.8),既看格式失败率方差,也为 GRPO group 方差预演
- 汇总新增 `format_failure_rate`(per task_type) + turn_count 分布
- **保留** L3 已有的 `by_task_type` / `by_expected_terminal_action` / `by_persona_subgroup` 分桶
  (B 和 C 直接复用这两个分桶,零额外采集成本)

### 改动点 3: 任务池来源
自由 rollout 喂 **task 定义**(不要 gold trajectory)。现成可用:
- `phase3/datasets/stream1_v1.0/splits/eval_holdout/` 已有 held-out 切分 + manifest
  (带 persona_subgroup / expected_terminal_action 标注)。用 held-out **避免在训练集上量**。
- stream1 行结构是 `{sample_id, task, trajectory, ...}`,取 `row["task"]` → `CanonicalTask.model_validate`。
- **待用户确认**:任务池是否就用 `eval_holdout`;K 值与 temperature 取值(建议 K=8, temp=0.8)。

### 改动点 4: 挂载 leak monitor(顺手)
`phase6/MONITORING.md` 的 `monitor_rollout_leaks()` 挂到 rollout 收集点,用真实(非 scripted)分布
**提前校准 0.05 阈值**。只读,**绝不进任何判定/reward**(见 `adr-simulator-information-boundary.md`)。

### 不需要做(留给正式 Phase 6)
ART 接入、`art.Trajectory` 适配、`backend.train()`、LoRA 回灌、dynamic filtering、sibling grouping。

---

## 3. B 和 C 如何搭车(同一批数据,只多算口径)

- **B**: 汇总按 task_type 输出 strict_success episode 的 turn_count **中位数**;loan 样本够大后对照
  现冻结值 `8/10/13/16`(`phase5-reward-pipeline.md` §4.4 / F1),偏离 >2 轮则覆写
  `RewardConfig.target_turns_by_task_type`。判据照搬 F1,不另立。
- **C**: 保留 `by_expected_terminal_action` 分桶,重点看 loan 两个方向:
  expected=Finish 却 Escalate / expected=Escalate 却 divergent+hard_violation。
  这是 GRPO **冷启动基线**(对照 `docs/experiment-notes/003`:loan strict 16.1% / hard 22.6%),
  自由 rollout 阶段只需落盘基线,不"定稿"。

---

## 4. ADR-A 定稿判据(单一,已冻结在 ADR 里,不要重新发明)
见 `research-proposal/adr-format-failure-hard-zero-vs-resample.md`:
- per-task_type 格式失败率普遍 **<5%**(尤其 loan/purchase 复杂分支)→ 采**方案 A**(hard-zero,
  跟随 DeepSeek-R1 先例,不增复杂度)。
- 复杂分支格式失败率高、明显塌组(组内全 0、方差塌缩 → 无梯度)→ 采**方案 C**(GRPO 拒采重采)。
- 定稿后更新 `phase5-reward-pipeline.md` §4.6 与 `episode_runner.py` 的 hard_violation 归类。

---

## 5. 关键代码地标
- rollout 底座:`src/agentic_gov/runtime/episode_runner.py`(`MultiTurnEpisodeRunner`、
  `HARD_SANDBOX_ERRORS`@:39、`EFFICIENCY_SANDBOX_ERRORS`@:50、`_finish`@:285)
- Agent backend:`src/agentic_gov/runtime/vllm_backend.py`(`VllmAgentBackend`,server-only,import-guard)
- Simulator backend:`src/agentic_gov/runtime/frozen_simulator_backend.py`(`FrozenSimulatorBackend`,server-only)
- 可 fork 的现有 eval:`phase3/eval/l3_scripted_rollout_eval.py`(分桶汇总逻辑直接复用)
- reward 胶水(本阶段不强依赖):`src/agentic_gov/runtime/reward_glue.py`
- leak monitor:`src/agentic_gov/runtime/simulator_leak_monitor.py` + `phase6/MONITORING.md`
- checkpoints:Agent `phase3/eval_result/agent_sft/checkpoint-720`、
  Simulator `phase4/eval_result/simulator_sft/checkpoint-2070`
- 任务池:`phase3/datasets/stream1_v1.0/splits/eval_holdout/`

## 6. 相关文档(不要在代码里重复其内容,引用即可)
- `research-proposal/adr-format-failure-hard-zero-vs-resample.md`(ADR-A,Open,本阶段定稿)
- `research-proposal/phase5-reward-pipeline.md` §4.4 / §7 / F1(target_turns 口径 + B follow-up)
- `docs/experiment-notes/003-phase3-loan-repayment-weakness-deferred-to-grpo.md`(C 基线背景)
- `research-proposal/adr-sandbox-error-hard-vs-efficiency.md`(error-code 分类语义)
- `research-proposal/adr-simulator-information-boundary.md`(leak monitor 不进 reward 的约束)
- `research-proposal/技术选型-模型与RL框架.md` §5.4.1(ART rollout 形态,留作正式 Phase 6 参考)
- `phase6/MONITORING.md`(leak monitor 挂载方式 + 已知薄弱面)

## 7. 环境信息
- Python 3.12(`uv` 管理);命令:`uv run ruff check .` / `uv run mypy` / `uv run pytest`。
- 推理需 CUDA 服务器(单卡 48G);本机 Mac 跑不了 vLLM(两个 backend 都有 import-guard)。
- 本地 NLI 模型:`models/huggingface/MoritzLaurer__mDeBERTa-v3-base-mnli-xnli`(本阶段非必需)。
- LLM API key 在 `.env`(**勿外泄**);本阶段不应使用 API simulator 做定稿数据。

## 8. 不要做的事
- ❌ 不要用 `ScriptedReplaySimulator` 或 `DeepSeekMockSimulator` 跑 ADR-A 定稿数据(分布漂移)。
- ❌ 不要改 `episode_runner` 的终止**行为**,只加 `failure_class` 标签。
- ❌ 不要把 leak monitor / 任何 simulator 侧信号引入 reward 或终止判定。
- ❌ 不要在训练集上量格式失败率(用 eval_holdout)。
- ❌ 本阶段不要动 ART / GRPO 训练栈。
- ❌ 不要修改 `phase2/releases/` 下任何已发布产物。

## 9. 建议的下一步(用户已认可的顺序)
1. 改动点 1:`episode_runner` 加 `failure_class` 标签 + 单测(本机可验证,非破坏性)。
2. 改动点 2:fork 出 `phase6/free_rollout_eval.py`(vLLM 部分 server-only,解析/汇总逻辑用夹具测)。
3. 待用户确认:任务池 = `eval_holdout`?K=8 / temp=0.8?
4. 上 CUDA 服务器跑,产出三份定稿/基线数据。

## 10. Suggested Skills
- **`tdd`**:`failure_class` 标签与汇总口径有明确 I/O,适合 red-green-refactor;夹具是天然 red 测试。
- **`diagnose`**:若自由 rollout 的格式失败率与 Phase 3 exit gate(≥95% 格式合规)出现大幅背离,
  进入诊断循环定位是 simulator 分布问题还是解析口径漂移。
- **`pi-subagents`**:CUDA 服务器批量 rollout 可并行分片(按 task_type / persona_subgroup)加速采集。
