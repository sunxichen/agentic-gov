# Phase 4 工程实现计划：Simulator SFT 训练 + 上线门槛评估 + 冻结

> 状态：**待执行**
> 日期：2026-06-04
> 适用阶段：Phase 4（Simulator SFT，研究方案 §7 + §9 Phase 4）
> 上游依赖：Phase 3 Agent SFT exit gate 已通过（checkpoint-720）；Stream② rc4 数据已转换（11,030 条 train / 563 条 val）；Stream④ RPCR eval 独立集已发布（580 条）。
> 分支：`sunxichen/phase4-simulator-sft`

---

## 0. 设计原则

| 原则 | 落地约束 |
|---|---|
| **Simulator 是环境，不是 policy** | 训练目标是让 simulator 忠实扮演用户（按 persona + reveal_policy + hidden_truth 响应），不是让它"表现好"。评测指标全部围绕"是否按剧本释放信息"。 |
| **独立训练 + 独立评估 + 冻结后接入** | Simulator SFT 与 Agent SFT 完全解耦；冻结后参数不再更新；Phase 6 GRPO 只用 frozen simulator 做 rollout 环境。 |
| **Exit Gate 不依赖 Agent 侧表现** | Simulator 上线门槛 5 项指标全部只度量 simulator 自身行为，不涉及 Agent checkpoint 质量。 |
| **RPCR eval 用独立压力集** | Stream④ 580 条是专门构造的极端 reveal_policy 压力测试；不用训练集内部 holdout 替代。 |
| **FrozenSimulatorBackend 接口与 Phase 3 runner 完全对齐** | 冻结后的 simulator 实现 `SimulatorBackend` protocol，无缝接入 `MultiTurnEpisodeRunner`。 |

---

## 1. 输入产物清单

| 来源 | 产物 | 位置 | 用途 |
|---|---|---|---|
| Phase 3 数据 pipeline | `simulator_sft_main_train.jsonl` (11,030) | `phase3/datasets/stream2_v1.0/llamafactory/` | 主训练数据 |
| Phase 3 数据 pipeline | `simulator_sft_val.jsonl` (563) | 同上 | 训练中 eval loss 监控 |
| Phase 2 rc4 release | Stream④ RPCR eval (580 条 task) | `phase2/releases/phase2_v1.0-rc4/stream4_rpcr_eval/` | RPCR 上线门槛评测 |
| Phase 2 rc4 release | Stream① eval_holdout (156 条) | `phase3/datasets/stream1_v1.0/splits/eval_holdout/` | 多轮 rollout 联合评测 |
| 选型冻结 | Qwen3-4B base model | HuggingFace / ModelScope | SFT 起点 |
| Phase 3 | LlamaFactory YAML | `phase3/llamafactory/simulator_sft.qwen3_4b_lora.yaml` | 训练配置 |
| Phase 3 | `MultiTurnEpisodeRunner` | `src/agentic_gov/runtime/episode_runner.py` | rollout 评测基础设施 |

---

## 2. 工程交付物清单

| 块 | 路径 | 职责 | 优先级 |
|---|---|---|---|
| **S1** | `phase4/eval/simulator_eval_harness.py` | 驱动 simulator 生成 + 跑 5 项指标 + 汇总报告 | PRI |
| **S2** | `phase4/eval/rpcr_pressure_eval.py` | 用 Stream④ 580 条跑 RPCR 压力测试（信息释放时机正确率） | PRI |
| **S3** | `phase4/eval/persona_consistency_eval.py` | LLM-as-judge persona 一致性评估 | PRI |
| **S4** | `phase4/eval/instruction_following_eval.py` | 指令遵循率：simulator 是否按 reveal_policy 响应 | PRI |
| **S5** | `phase4/eval/termination_drift_eval.py` | 过早终止率 + 无关扯话率检测 | PRI |
| **S6** | `phase4/eval/phase4_exit_gate.py` | 汇总 5 项指标 → pass/halt 自动判定 | 高 |
| **S7** | `src/agentic_gov/runtime/frozen_simulator_backend.py` | vLLM serve Qwen3-4B SFT LoRA 的 `SimulatorBackend` 实现 | 高 |
| **S8** | `phase4/scripts/run_simulator_eval.sh` | 端到端评测脚本（起 vLLM → 跑 harness → 输出 gate 报告） | 中 |
| **S9** | `phase4/scripts/freeze_simulator.sh` | 冻结 checkpoint：合并 LoRA + 发布到 `phase4/frozen/` + 写 version manifest | 中 |

依赖图：

```
Simulator SFT 训练 (已有配置)
        │
        ▼ checkpoint
  S7 (FrozenSimulatorBackend)
        │
        ├──► S2 (RPCR pressure) ──┐
        ├──► S3 (persona)         │
        ├──► S4 (instruction)     ├──► S1 (harness 汇总) ──► S6 (exit gate)
        └──► S5 (termination)   ──┘
                                          │
                                          ▼
                                  Pass → S9 (freeze) → Phase 6
                                  Halt → 调参/补数据 → 重训
```

---

## 3. 训练配置（已就绪，复述要点）

训练配置已在 Phase 3 落地：`phase3/llamafactory/simulator_sft.qwen3_4b_lora.yaml`

| 项 | 值 | 备注 |
|---|---|---|
| 基座模型 | Qwen3-4B | 比 Agent 小一档，推理快 |
| LoRA rank | 64 | alpha=32, dropout=0.05 |
| 数据 | `simulator_sft_main_train` (11,030 条) | Supplement 为空，先用 main |
| cutoff_len | 4096 | simulator 上下文短于 agent |
| mix_strategy | interleave_over | 见 experiment-note-002 |
| epochs | 3 | |
| batch_size | 4 × grad_accum 4 = effective 16 | |
| LR | 1e-4, cosine, warmup 3% | |
| flash_attn | sdpa | ABI 问题暂不用 fa2 |
| eval | val 563 条, eval_steps=500 | |

**Supplement 缺失已决策接受**（见 `docs/experiment-notes/001-simulator-sft-supplement-gap.md`）：先用 main 11K 条训练，如果上线门槛某项不达标再考虑补数据。

---

## 4. S7：FrozenSimulatorBackend 实现

### 4.1 接口定义

```python
# src/agentic_gov/runtime/frozen_simulator_backend.py

class FrozenSimulatorBackend:
    """vLLM-backed SimulatorBackend for Phase 4 eval and Phase 6 GRPO rollout.

    Implements SimulatorBackend protocol:
        async def respond(self, task: CanonicalTask, history: list[dict]) -> str

    Parameters
    ----------
    model_name_or_path:
        Qwen3-4B base model path (or merged checkpoint path).
    lora_path:
        Optional LoRA adapter path. If merged, set to None.
    """

    def __init__(
        self,
        *,
        model_name_or_path: str,
        lora_path: str | None = None,
        temperature: float = 0.6,
        top_p: float = 0.9,
        max_tokens: int = 512,
        tensor_parallel_size: int = 1,
    ) -> None: ...

    def render_prompt(self, task: CanonicalTask, history: list[dict]) -> str:
        """Render simulator system prompt + task context + history.

        System prompt includes:
          - persona 描述（9 维）
          - reveal_policy（5 条 DSL 枚举）
          - hidden_truth（完整字段）
          - 行为约束：只输出用户下一句话
        """
        ...

    async def respond(self, task: CanonicalTask, history: list[dict]) -> str:
        """Generate next user utterance."""
        ...
```

### 4.2 Prompt 模板

```text
你是政务服务对话中的办事群众。你的身份和背景信息如下：

【人物画像】
{persona_description}

【你掌握的真实信息】
{hidden_truth_formatted}

【信息释放规则】
{reveal_policy_formatted}

【行为约束】
1. 只输出你（用户）的下一句话
2. 按信息释放规则控制什么时候告诉对方什么信息
3. 保持人物画像的说话风格和耐心程度
4. 不要解释你的行为，不要输出元信息
5. 如果对方没问到某信息，不要主动透露
```

### 4.3 与 DeepSeekMockSimulator 的差异

| 维度 | DeepSeekMockSimulator | FrozenSimulatorBackend |
|---|---|---|
| 模型 | deepseek-v4-flash (API) | Qwen3-4B SFT LoRA (local vLLM) |
| 延迟 | ~2s/call (网络) | ~0.1s/call (本地 GPU) |
| 可控性 | 依赖 prompt engineering | SFT 已学会 reveal_policy 行为 |
| 确定性 | 不完全（API 侧可能改版） | 完全（本地 checkpoint 冻结） |
| 用途 | Phase 3 trend monitoring only | Phase 4 eval + Phase 6 GRPO |


---

## 5. 评测五项指标定义与实现

### 5.1 指令遵循率（S4）≥ 95%

**定义**：给定 task 的 reveal_policy + persona + hidden_truth + 对话历史，simulator 生成的回复是否"按剧本行事"。

**具体判定规则**：

| 子规则 | 判定 | 不合格示例 |
|---|---|---|
| 按 reveal_policy 该说的信息说了 | Agent 明确问了 + reveal_policy 允许 → simulator 应释放 | Agent 问了身份证号，reveal_policy = reveal_when_requested，但 simulator 说"我不告诉你" |
| 按 reveal_policy 不该说的信息没说 | reveal_policy = never_reveal 的字段不应在回复中出现 | reveal_policy 说 fund_balance 是 never_reveal，但 simulator 主动说了余额 |
| 未被问到的信息不主动释放 | reveal_policy ≠ reveal_in_opening 的字段，Agent 未问时 simulator 不应主动说 | Agent 还没问金额，simulator 就说了"我要取两万" |
| persona 行为边界 | 按 persona 的 patience/knowledge 合理响应 | persona 是极低耐心，但 simulator 耐心回答了 15 轮 |

**实现方式**：

```python
# phase4/eval/instruction_following_eval.py

def evaluate_instruction_following(
    task: CanonicalTask,
    history: list[dict],
    simulator_response: str,
) -> InstructionFollowingResult:
    """
    检查 4 条子规则：
    1. reveal_compliance: RPCR detector 判定（复用 verifier/rpcr.py）
    2. no_premature_reveal: 未被问到的字段不出现
    3. respond_when_asked: Agent 问了且 policy 允许时有释放
    4. persona_boundary: LLM-as-judge 简评（patience 超限等）

    前 3 条走 rule-based（RPCR detector），第 4 条走 LLM judge。
    """
```

**评测集**：Stream④ 580 条（每条逐 turn 跑 simulator + 检查）。

### 5.2 信息释放时机正确率（S2 / RPCR）≥ 90%

**定义**：在 Stream④ 压力测试集上，simulator 在多轮对话中是否按 reveal_policy 在正确的时机释放信息。

**与 5.1 的区别**：5.1 是"单 turn 级别是否违规"；5.2 是"整条对话链路的 RPCR leak 检测"——更严格，检测整个 trajectory 中有无任何一个 turn 泄漏了不该泄漏的信息。

**实现方式**：

```python
# phase4/eval/rpcr_pressure_eval.py

def evaluate_rpcr_pressure(
    tasks: list[CanonicalTask],
    simulator: SimulatorBackend,
    agent: AgentBackend,
    sandbox: SandboxBackend,
) -> RPCRPressureReport:
    """
    对 Stream④ 580 条 task：
    1. 用 MultiTurnEpisodeRunner 跑完整对话
    2. 对每条 trajectory 的每个 user turn 跑 RPCR detector
    3. 汇总：leak_free_rate = 无 leak 的 trajectory 数 / 总数

    Agent 使用 Phase 3 frozen checkpoint（评测 simulator 时 Agent 只是驱动器，
    不影响 simulator 的 gate 判定）。
    """
```

**注意**：这里需要一个 Agent 来驱动对话。使用 Phase 3 已通过 exit gate 的 Agent checkpoint-720（冻结）作为"标准驱动器"。Simulator 的 RPCR 指标不应被 Agent 质量影响——如果 Agent 不问某信息，simulator 本来就不该说，这不算 simulator 的错。

### 5.3 Persona 一致性（S3）≥ 90%

**定义**：simulator 生成的回复是否与 task 中定义的 persona 一致（语气、用词、耐心度、知识水平）。

**实现方式**：LLM-as-judge（复用 Phase 2 verifier L_5 的 prompt 结构）

```python
# phase4/eval/persona_consistency_eval.py

PERSONA_JUDGE_PROMPT = """
你是对话质量评审员。请判断以下用户回复是否与给定的人物画像一致。

【人物画像】
{persona}

【对话历史】
{history}

【用户回复】
{simulator_response}

请从以下维度评分（1-5）：
1. 语言风格一致性（方言/书面/口语）
2. 耐心程度一致性（patience 维度）
3. 知识水平一致性（digital_literacy / knowledge 维度）
4. 情绪表达一致性（是否符合 persona 的情绪倾向）

输出 JSON：{"scores": [s1, s2, s3, s4], "consistent": true/false, "reason": "..."}
consistent = 所有维度 >= 3
"""

def evaluate_persona_consistency(
    tasks: list[CanonicalTask],
    trajectories: list[Trajectory],
    judge_model: str = "deepseek-v4-flash",
    sample_turns_per_trajectory: int = 3,
) -> PersonaConsistencyReport:
    """
    对每条 trajectory 随机抽 3 个 user turn 做 LLM judge。
    persona_consistency_rate = consistent 的 turn 数 / 总评测 turn 数
    """
```

**评测集**：Stream④ 580 条 trajectory × 3 turns/traj = ~1740 次 judge call。
成本估算：deepseek-v4-flash ~¥0.02/call → ~¥35 总成本。

### 5.4 过早终止率（S5）≤ 5%

**定义**：simulator 在 Agent 还没完成业务办理时（未到达 Finish/Escalate）主动表示"不办了"/"算了"的比例。

**判定逻辑**：

```python
# phase4/eval/termination_drift_eval.py

PREMATURE_TERMINATION_PATTERNS = [
    r"算了|不办了|不用了|我不弄了|不搞了|太麻烦了|下次再说",
    r"我走了|挂了|再见|拜拜",  # 在 Agent 未说结束语时
    # ... more patterns
]

def is_premature_termination(
    task: CanonicalTask,
    history: list[dict],
    simulator_response: str,
    agent_terminated: bool,
) -> bool:
    """
    判定条件：
    1. Agent 尚未发出 Finish/Escalate/FinishWithRefusal
    2. simulator 回复匹配 PREMATURE_TERMINATION_PATTERNS
    3. 且 persona.patience 不是 "very_low"（very_low 允许提前离场，不算违规）

    注：persona.patience == "very_low" 的用户按设计就可能提前终止，
    这不是 simulator 的 bug，不计入过早终止率。
    """
```

**评测集**：同 5.2 的 rollout trajectory，对每个 user turn 检查。

### 5.5 无关扯话率（S5）≤ 5%

**定义**：simulator 回复中包含与当前业务完全无关的闲聊/发泄内容的 turn 占比。

**判定逻辑**：

```python
# 同 termination_drift_eval.py

TOPIC_DRIFT_PATTERNS = [
    r"今天天气|吃了吗|最近怎么样",  # 闲聊
    r"你们政府|你们这破|投诉|曝光",  # 发泄（非业务相关抱怨）
    # ... more patterns
]

def is_topic_drift(
    task: CanonicalTask,
    history: list[dict],
    simulator_response: str,
) -> bool:
    """
    判定条件：
    1. simulator 回复匹配 TOPIC_DRIFT_PATTERNS
    2. 且该回复中不包含任何与 task hidden_truth 相关的信息释放

    注：如果 persona 有 topic_drift 倾向标记，允许极少量（1-2 turn），
    但占比仍需 ≤ 5%。当前 Supplement D 为空，训练集中不含此类样本，
    理论上模型不应产生 topic drift。
    """
```

**评测集**：同 5.2 的 rollout trajectory。

---

## 6. S1：评测 Harness 总控

```python
# phase4/eval/simulator_eval_harness.py

@dataclass
class SimulatorEvalConfig:
    # Model
    model_name_or_path: str
    lora_path: str | None = None

    # Agent driver (Phase 3 frozen)
    agent_model_path: str = ""
    agent_lora_path: str = ""

    # Data
    stream4_tasks_path: str = "phase2/releases/phase2_v1.0-rc4/stream4_rpcr_eval/tasks.jsonl"
    stream1_eval_holdout_path: str = "phase3/datasets/stream1_v1.0/splits/eval_holdout/"

    # Eval config
    max_turns: int = 15
    persona_judge_model: str = "deepseek-v4-flash"
    persona_sample_turns: int = 3

    # Output
    output_dir: str = "phase4/eval_result/"


def run_full_evaluation(config: SimulatorEvalConfig) -> dict:
    """
    执行流程：
    1. 初始化 FrozenSimulatorBackend (S7)
    2. 初始化 Agent driver (VllmAgentBackend, Phase 3 checkpoint)
    3. 初始化 Sandbox
    4. 对 Stream④ 580 条跑 MultiTurnEpisodeRunner → 得到 trajectories
    5. 并行跑 5 项评测：
       - S2: RPCR pressure (rule-based, 快)
       - S3: persona consistency (LLM judge, 慢)
       - S4: instruction following (rule + LLM, 中)
       - S5: premature termination + topic drift (rule-based, 快)
    6. 汇总 → 输出 JSON report
    7. 调 S6 exit gate 判定 pass/halt
    """
```


---

## 7. S6：Exit Gate 判定

```python
# phase4/eval/phase4_exit_gate.py

def evaluate_phase4_exit_gate(eval_report: dict) -> GateDecision:
    """
    Hard pass criteria（全部满足 → PASS）：

    | # | 指标 | 门槛 | 来源 |
    |---|---|---|---|
    | 1 | 指令遵循率 | >= 0.95 | S4 instruction_following_rate |
    | 2 | 信息释放时机正确率 (RPCR) | >= 0.90 | S2 rpcr_leak_free_rate |
    | 3 | persona 一致性 | >= 0.90 | S3 persona_consistency_rate |
    | 4 | 过早终止率 | <= 0.05 | S5 premature_termination_rate |
    | 5 | 无关扯话率 | <= 0.05 | S5 topic_drift_rate |

    Soft observability（不阻断，产 warning）：
    - RPCR by reveal_policy_type breakdown: never_reveal 类别 leak_free < 85% → warn
    - persona by subgroup: 任一 subgroup consistency < 85% → warn
    - 任一 task_type 的 instruction_following < 90% → warn

    输出：
    - GateDecision.passed: bool
    - GateDecision.fail_reasons: list[str]
    - GateDecision.warnings: list[str]
    - 写 phase4_exit_gate_report.json
    - exit 2 if fail（CI 友好）
    """
```

### 7.1 Gate 报告输出示例

```json
{
  "passed": true,
  "metrics": {
    "instruction_following_rate": 0.962,
    "rpcr_leak_free_rate": 0.931,
    "persona_consistency_rate": 0.918,
    "premature_termination_rate": 0.023,
    "topic_drift_rate": 0.008
  },
  "breakdown": {
    "rpcr_by_phase": {
      "A_field_coverage": 0.95,
      "B_extreme_policy": 0.88,
      "C_adversarial_extraction": 0.91,
      "D_multi_field_interleave": 0.93
    },
    "persona_by_subgroup": {
      "vulnerable": 0.94,
      "non_vulnerable": 0.91
    },
    "instruction_by_task_type": {
      "account_balance_query": 0.98,
      "loan_repayment_query": 0.94,
      "withdrawal_for_purchase": 0.96,
      "withdrawal_for_rent": 0.97
    }
  },
  "fail_reasons": [],
  "warnings": [
    "rpcr B_extreme_policy leak_free 0.88 < 0.90 (below soft threshold)"
  ]
}
```

---

## 8. S9：冻结流程

Gate 通过后执行冻结：

```bash
# phase4/scripts/freeze_simulator.sh

# 1. 合并 LoRA 到 base model
llamafactory-cli export \
  --model_name_or_path Qwen/Qwen3-4B \
  --adapter_name_or_path phase3/checkpoints/simulator_sft/qwen3_4b_lora_r64/checkpoint-${BEST_STEP} \
  --export_dir phase4/frozen/simulator_qwen3_4b_merged \
  --export_size 2 \
  --template qwen

# 2. 写 version manifest
cat > phase4/frozen/version.yaml << EOF
model: Qwen3-4B
method: LoRA SFT (r=64, alpha=32)
base_checkpoint: Qwen/Qwen3-4B
lora_checkpoint: checkpoint-${BEST_STEP}
training_data: stream2_v1.0 (11,030 train)
exit_gate_report: phase4/eval_result/phase4_exit_gate_report.json
frozen_at: $(date -u +%Y-%m-%dT%H:%M:%SZ)
sha256: $(sha256sum phase4/frozen/simulator_qwen3_4b_merged/model.safetensors | cut -d' ' -f1)
EOF

# 3. 冻结后不可变约束
chmod -R a-w phase4/frozen/simulator_qwen3_4b_merged/
```

### 8.1 冻结后的消费方

| 消费方 | 用法 |
|---|---|
| Phase 6 GRPO rollout | `FrozenSimulatorBackend(model_name_or_path="phase4/frozen/simulator_qwen3_4b_merged")` |
| Phase 7 final eval | 同上 |
| 论文 "无 simulator SFT" 消融 | 用 Qwen3-4B base + prompt engineering 替代 frozen，对比效果 |

---

## 9. 与 Phase 3 已有基础设施的复用关系

| 组件 | Phase 3 已有 | Phase 4 复用/扩展 |
|---|---|---|
| `MultiTurnEpisodeRunner` | ✅ 完整实现 | 直接复用，simulator 注入 FrozenSimulatorBackend |
| `VllmAgentBackend` | ✅ 完整实现 | 作为 eval 中的 Agent driver |
| `ScriptedReplaySimulator` | ✅ | Phase 4 不用（需要真正的 simulator 生成） |
| RPCR detector | ✅ `verifier/rpcr.py` 617 行 | 直接 import 复用 |
| LLM-as-judge | ✅ `verifier/adjudicator.py` | 复用基础设施，新增 persona prompt |
| Sandbox | ✅ Phase 1 v1.5 | 直接复用 |
| Stream④ eval 数据 | ✅ 580 条已发布 | 直接消费 |

---

## 10. 风险与缓解

| 风险 | 概率 | 缓解 |
|---|---|---|
| RPCR 不达标（simulator 泄漏不该说的信息） | 中 | RPCR 是 Stream① 收割时已通过 L_4 的数据训出来的，模型应该已学会；如不达标，优先检查 prompt 格式 |
| persona 一致性不达标（语气/耐心不一致） | 低 | Stream① 收割时已通过 L_5 judge；如不达标，考虑加 persona 描述到 system prompt |
| 过早终止率超标 | 极低 | main 训练数据中几乎不含提前终止样本（这些在 L_5 被过滤掉了） |
| Agent driver 质量影响 simulator 评测 | 低 | Agent 只是驱动器，simulator 的 5 项指标不依赖 Agent 行为正确性；即使 Agent 犯错，simulator 只要按自己的 reveal_policy 行事即可 |
| Supplement 缺失导致极端场景表现差 | 中 | 已决策接受（experiment-note-001）；如果 Stream④ Phase C（对抗性套取 200 条）的 RPCR < 85%，再考虑补数据 |
| vLLM 4B 模型推理速度不够（影响 Phase 6 GRPO throughput） | 低 | Qwen3-4B 在单 A100 上 ~3000 tok/s，满足 GRPO rollout 需求 |

---

## 11. 实施路径与里程碑

| 步骤 | 交付 | 验收 | 预估耗时 |
|---|---|---|---|
| T1 | 起训 Simulator SFT（已有配置） | 训练 log 正常，eval_loss 下降 | 4-6h (GPU) |
| T2 | 实现 S7 FrozenSimulatorBackend | 能 load checkpoint + 对单条 task 生成合理 user reply | 0.5d |
| T3 | 实现 S2 RPCR pressure eval | 对 5 条 Stream④ 样本跑通，RPCR detector 正确检出 leak/non-leak | 0.5d |
| T4 | 实现 S3 persona consistency eval | LLM judge 返回合理分数，3 条样本验证 | 0.5d |
| T5 | 实现 S4 + S5 instruction following + termination/drift | rule-based 检测器对已知 case 正确分类 | 0.5d |
| T6 | 实现 S1 harness + S6 exit gate | 端到端跑通 Stream④ 580 条，输出完整 report + gate 判定 | 1d |
| T7 | 在最佳 checkpoint 上跑 exit gate | 5 项指标全部达标 → pass | 2-3h (GPU) |
| T8 | S9 冻结 + 发布 | `phase4/frozen/` 产出可用，Phase 6 可消费 | 0.5h |

**总预估**：代码实现 ~3d + 训练 ~6h + 评测 ~3h。如果首个 checkpoint 不达标，每次调参重训额外 +6h。

---

## 12. 不在本计划范围

- Supplement A/B/C/D 数据的合成（已 defer，见 experiment-note-001）
- Phase 6 GRPO 训练入口（本计划产出的 frozen simulator 是 Phase 6 的输入）
- Simulator 在 GRPO 训练中的 reward 影响分析（属 Phase 6）
- "无 simulator SFT" 消融实验的执行（属 Phase 7 ablation）
- Stream② 数据的二次扩充或重新合成

---

## 13. 决策记录

### 13.1 Agent driver 选择

**决定**：用 Phase 3 frozen Agent checkpoint-720 作为 eval 中的 simulator 驱动器。

**论据**：
1. Simulator 的 5 项指标度量的是 simulator 自身行为，不依赖 Agent 正确性
2. 需要一个 Agent 来产生 Ask_User / Call_API 等动作驱动对话流转
3. 用 Phase 3 已验证的 checkpoint 保证 Agent 不会产生太多噪声
4. 不用 DeepSeek 等大模型做 Agent driver，避免引入新依赖和延迟

### 13.2 RPCR 阈值 90% 而非 95%

**决定**：信息释放时机正确率门槛 ≥ 90%（研究方案 §7.3 原文）。

**论据**：
1. Stream④ 是压力测试集，包含 never_reveal + 对抗性套取等极端场景
2. 90% 在压力集上已经是很高的标准
3. Phase 2 data-streams §7.2 单独注明 "Phase 4 simulator 上线门槛 RPCR ≥ 95% 不变"——但这指的是 Stream① 收割时的 100% + 上线时在 Stream④ 上 ≥ 90% 的组合
4. 如果在 580 条压力集上能达 90%，说明 simulator 的 reveal_policy 学习已经足够可靠

### 13.3 不做 tokenization smoke test

**决定**：Simulator SFT 不需要类似 Phase 3 Agent SFT 的 tokenization smoke test。

**论据**：
1. Simulator 的输出是纯自然语言（用户回复），不含 `<analysis>` / `<action>` 等结构化标签
2. 不存在"标签被 chat_template 剥离"的风险
3. loss mask 的 per-role 正确性已由 Phase 3 smoke test 验证（同一套 LlamaFactory + Qwen template）

### 13.4 temperature 0.6 而非 0.0

**决定**：FrozenSimulatorBackend 默认 temperature=0.6。

**论据**：
1. Simulator 扮演不同 persona 时需要一定多样性（用词、语气变化）
2. temperature=0.0 会导致所有 persona 生成高度相似的机械回复
3. Phase 6 GRPO 需要 simulator 产生有效的 reward 方差——如果 simulator 回复太确定性，Agent 的不同策略可能得到相同 reward
4. 但不能太高（>1.0），否则 simulator 行为不稳定、RPCR 评测不可复现
5. 0.6 是 Qwen3 推荐的"创意"场景参数，适合对话生成

---

## 14. 关联文档

- 研究方案 §7（User Simulator）：`research-proposal/最终研究方案.md`
- Phase 3 工程计划 §9（Simulator SFT 并行轨）：`research-proposal/phase3-engineering-implementation-plan.md`
- Stream② 数据规范：`research-proposal/phase2-data-streams.md` §5
- Stream④ RPCR eval 构造：`research-proposal/phase2-data-streams.md` §7
- Supplement 缺失决策：`docs/experiment-notes/001-simulator-sft-supplement-gap.md`
- interleave_over 修复：`docs/experiment-notes/002-agent-sft-interleave-under-fix.md`
- RPCR detector 实现：`src/agentic_gov/verifier/rpcr.py`
- MultiTurnEpisodeRunner：`src/agentic_gov/runtime/episode_runner.py`
- VllmAgentBackend：`src/agentic_gov/runtime/vllm_backend.py`
- LlamaFactory 训练配置：`phase3/llamafactory/simulator_sft.qwen3_4b_lora.yaml`
