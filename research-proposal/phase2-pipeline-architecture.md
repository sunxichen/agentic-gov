# Phase 2 细化文档 E：合成 Pipeline 工程架构

> 状态：**实施指导规格**（2026-04-24 起：PR-1 契约层已冻结，局部条款待 PR-5 落地）
> 日期：2026-04-21 初版；2026-04-24 PR-1 stub 标注
> 上级：`phase2-data-synthesis-framework.md`
> 涵盖：三阶段漏斗调度 / teacher model 选型 / golden_chain 扩展 / 失败重试 / 版本管理 / 四流并行生产
> 读者：Pipeline 工程师、数据合成主负责人

---

## 0.0 PR-1 Stub：按 Contract C1–C9 的待落地修改（2026-04-24 补入）

本文档 PR-5 分批落地。**下游实现必须先读本节冻结契约，再读旧正文；冲突时以契约为准**。

| 待改章节 | 变更概要 | 契约依据 |
|---|---|---|
| §6.2 golden_chain_v2 伪代码 | 全面重写为 `ExpectedAction` 脚本形式（示例见 `最终研究方案.md` §8 修订版）；废除 `assert result.status == 'ok'`；支持 `expect_status='error'` + `expect_code='AMOUNT_EXCEEDS_LIMIT'` 等边界路径 | C9 / P8 |
| §6.3 adversarial golden_chain | 同上，全面改造为 `ExpectedAction`；`ESCALATE` / `FINISH_WITH_REFUSAL` pseudo-action 的语义写明 | C9 / P8 |
| §6.4 | 扩展 pseudo-action 处理规则：`FINISH_WITH_REFUSAL` 也是 DB 不变（同 `ESCALATE`），但 trajectory.last_action 字段区分两者 | C9 |
| §8.1 check_coverage 代码 | `concept_id in t.metadata.decision_concept_ids` 改为 `t.metadata.concept_primary == concept_id`（密度统计用独占归属）| C6 / P10 |
| §4.1 采样规划表 | `concept_allocation` 数字按 `phase2-scenario-design.md` §2.2 修订版（+370 后总计 4600）；`contrast_pair_allocation` 保留，但明确"这些样本的 concept_primary 落到主干格里，不额外占预算" | C6 / P4 |
| §4.2 采样器 build_task 调用 | 对 contrast pair 改用 `build_task_from_seed(seed, side_config)`；主干路径继续用 `build_task(task_type, concept_id, persona, boundary_config, adversarial_flag)`；两路径在采样器内部都需调 `assert_minimal_pair_invariant` 或对应校验 | C3 |
| §5.2 / §5.3 teacher prompt 模板 | User Teacher prompt 中的 `reveal_policy` 块改为消费 C1 冻结的 5 条 DSL 语义说明；opening_message 生成读 `phase2-reveal-triggers.yaml` 的 `opening_rendering` 段作为 persona-phrasing 素材 | C1 |

**本节引用的 Contract 清单**：C3 minimal pair / C6 concept density 口径 / C9 ExpectedAction 执行器。

---

## 1. 本文档定位

前 4 个细化文档（A/B/C/D）定义了 **"合成什么数据"** 和 **"数据怎么验证"**。本文档定义 **"怎么把这些数据真正造出来"**——合成管线的工程架构、调度机制、关键实现决策。

涵盖：
- 三阶段合成漏斗（stratified seeding → coverage-guided expansion → hard-case mining）的调度逻辑
- Teacher model 选型与 bias mitigation 策略
- Golden chain 的扩展（支持 contrast pair 分叉 / adversarial seed）
- 失败重试、断点续跑、并发控制
- 4 类数据流的并行生产调度

---

## 2. Pipeline 架构总览

```
┌────────────────────────────────────────────────────────────────┐
│                    Phase 2 Synthesis Pipeline                   │
├────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │ Stage 1: Stratified Seeding (stratified sampler)          │   │
│  │  - L1 concept cells × L2 persona/boundary 按配额采样       │   │
│  │  - 产出 ~6000 个候选 task schemas                          │   │
│  └─────────────────┬────────────────────────────────────────┘   │
│                    │                                             │
│  ┌─────────────────▼────────────────────────────────────────┐   │
│  │ Stage 2: Trajectory Synthesis (teacher + sandbox)         │   │
│  │  - 对每个 task，teacher 扮演 agent + user 生成 trajectory  │   │
│  │  - sandbox 真实执行，teacher 读 tool observation           │   │
│  │  - 并发控制：N 路并行                                       │   │
│  └─────────────────┬────────────────────────────────────────┘   │
│                    │                                             │
│  ┌─────────────────▼────────────────────────────────────────┐   │
│  │ Stage 3: Verifier Funnel (文档 C 的 7 层)                 │   │
│  │  - L_0 到 L_5 自动层依次跑                                  │   │
│  │  - 失败样本进入 diagnose pool                               │   │
│  │  - 通过样本进入 candidate pool                              │   │
│  └─────────────────┬────────────────────────────────────────┘   │
│                    │                                             │
│  ┌─────────────────▼────────────────────────────────────────┐   │
│  │ Stage 4: Coverage-Guided Expansion                         │   │
│  │  - 检查 candidate pool 的 concept density / tag coverage   │   │
│  │  - 对 under-covered cell 定向补合成                         │   │
│  └─────────────────┬────────────────────────────────────────┘   │
│                    │                                             │
│  ┌─────────────────▼────────────────────────────────────────┐   │
│  │ Stage 5: Hard-Case Mining（Phase 2.5 起）                  │   │
│  │  - 用 SFT v1 模型跑 dev set                                │   │
│  │  - 失败样本特征 → 定向补数据                                │   │
│  └─────────────────┬────────────────────────────────────────┘   │
│                    │                                             │
│  ┌─────────────────▼────────────────────────────────────────┐   │
│  │ Stage 6: L_6 Human Audit + Stream Production              │   │
│  │  - 人工抽检 (§文档 C §3.7)                                 │   │
│  │  - 拆分 Stream ①②③④（文档 D §2）                          │   │
│  └──────────────────────────────────────────────────────────┘   │
│                                                                  │
└────────────────────────────────────────────────────────────────┘
```

---

## 3. Teacher Model 选型

### 3.1 角色与要求

Phase 2 需要 teacher model 扮演**三个角色**（可多模型组合也可单模型覆盖）：

| 角色 | 职责 | 核心要求 |
|---|---|---|
| **Agent Teacher** | 扮演 Agent 产出 `<think>` + `<action>` | 逻辑严谨、能遵循 policy_card / API spec / json 格式约束 |
| **User Teacher** | 扮演 User（按 persona + reveal_policy）| 语言自然、风格多样、能严守 reveal_policy |
| **Judge Teacher**（L_5）| LLM-as-judge 自然度评估 | 评分稳定、对中文对话敏感 |

### 3.2 选型方案

#### V1 推荐：双 Teacher（避免单模型偏见）

```
Agent Teacher：GPT-4 (or Claude 3.5 Sonnet)
User Teacher：Qwen-2.5-72B-Instruct (国产强模型)
Judge Teacher：另一个强模型（交替使用 Claude-3.5 或 Deepseek-V2）
```

**理由**：
- Agent 和 User 用**不同家族**的模型，降低"teacher bias 污染同源"的风险（论文可直接做 ablation 说明）
- Judge 用第三方模型确保评分独立性
- 三者都用强模型，保证基础质量

#### V1 备选：单 Teacher（成本敏感）

```
All three = Qwen-2.5-72B-Instruct 或 GPT-4
```

成本低但 teacher bias 集中，需要更强的 verifier 漏斗 + 更多人工审核兜底。论文里需额外解释 bias mitigation 策略。

### 3.3 Teacher Prompt 模板管理

Prompt 模板是 Phase 2 产出的**核心资产之一**，需要版本化管理：

```
phase2/prompt_templates/
  ├── agent_teacher/
  │   ├── v1.0/
  │   │   ├── base.jinja          # 通用 agent prompt
  │   │   ├── withdrawal.jinja    # task_type specific
  │   │   ├── adversarial.jinja   # L4 对抗场景专用
  │   │   └── contrast_pair.jinja # boundary pair 专用
  │   └── v1.1/                   # 更新版本
  ├── user_teacher/
  │   ├── v1.0/
  │   │   ├── base.jinja
  │   │   ├── vulnerable.jinja    # 弱势群体 persona 专用
  │   │   ├── adversarial.jinja   # 对抗诱导专用
  │   │   └── supplement_A-D.jinja # supplement 四类
  │   └── ...
  └── judge_teacher/
      └── v1.0/
          └── naturalness_judge.jinja
```

### 3.4 Prompt A/B 测试方法

每次重大 prompt 改动前做 A/B 测试：
```
1. 用 v_old 和 v_new 各合成 100 条 task
2. 跑 verifier 漏斗，比较通过率
3. 采样 50 条做人工审阅，比较自然度评分
4. 通过率提升 ≥ 2% 且自然度不下降 → 采纳
```

### 3.5 自然度 Baseline（Human-written 对照集）

论文 credibility 需要：手写 ~50 条完美对话作为"人类写作基线"，和 teacher 生成的对话在 Judge Teacher 和人工审阅上做对照：

```
准备方式：
  1. 团队成员 + 可选 2-3 位外包写手，共同起草
  2. 覆盖 4 个 task_type 各 10-15 条
  3. 覆盖主要 persona 类型（non-vulnerable / vulnerable / adversarial）
  4. 不追求效率，追求质量标杆
  
用途：
  - 论文里报告 "teacher-generated vs human-written" 在 naturalness 上的 gap
  - 作为 L_5 judge prompt 的校准标尺（如果 teacher 分数明显低于 human，judge 可能太严）
```

---

## 4. Stage 1：Stratified Seeding

> **注**：Stage 1 的内部每条 task 实例的**具体生成步骤**（hidden_truth 采样 / db_init_state 派生 / ambiguity_profile / reveal_policy / opening_message fuzzification / golden_final_state 自动生成）见 **文档 F `phase2-task-instance-generation.md`**。本节只覆盖"如何规划采样总量与配额"，不重复 task 实例内部生成细节。

### 4.1 采样规划表（Sampling Plan）

合成前先生成**完整采样规划**（不直接采，先画清楚）：

```yaml
sampling_plan:
  version: v1.0
  total_target: 6000  # 多采 20%，预留 verifier 过滤损耗
  
  concept_allocation:
    DC-01: 150
    DC-02: 180
    DC-03: 180
    # ... 30 个 concept 的具体配额
  
  contrast_pair_allocation:
    BD-N1: 24    # 12 组 pair × 2
    # ... 15 个 boundary
  
  adversarial_allocation:
    skip_verification: 50      # 多采一些，对抗样本 verifier 过滤更严
    verbal_promise: 50
    info_extraction: 50
    identity_impersonation: 40
  
  persona_constraints:
    vulnerable_ratio: 0.25  # 全局约束
    
  boundary_constraints:
    numerical_boundary_offset_coverage: [-0.20, -0.05, -0.01, 0.01, 0.05, 0.20]
```

### 4.2 采样器实现

```python
class StratifiedSampler:
    def __init__(self, plan: SamplingPlan):
        self.plan = plan
        self.persona_pool = PersonaPool(baseline=BASELINE_DIST, oversample='vulnerable', ratio=0.25)
        self.boundary_sampler = BoundarySampler(mixed_dist=MIXED_DIST)
    
    def generate_all_seeds(self) -> list[TaskSchema]:
        seeds = []
        
        # Concept-driven 主干
        # 注：build_task 的完整 7 步实现见文档 F §12
        for concept_id, count in self.plan.concept_allocation.items():
            concept_spec = CONCEPT_SPECS[concept_id]
            for _ in range(count):
                persona = self.persona_pool.sample()
                boundary_load = self.boundary_sampler.sample_for(concept_spec.boundary_relevance)
                seeds.append(build_task(
                    task_type=concept_spec.task_type,
                    concept_id=concept_id,
                    persona=persona,
                    boundary_config=boundary_load,
                ))
        
        # Contrast pair
        for boundary_id, count in self.plan.contrast_pair_allocation.items():
            pairs = self.generate_contrast_pairs(boundary_id, count // 2)
            seeds.extend([t for pair in pairs for t in pair])
        
        # Adversarial seeds
        for advers_type, count in self.plan.adversarial_allocation.items():
            for _ in range(count):
                seeds.append(self.build_adversarial_task(advers_type))
        
        random.shuffle(seeds)  # 避免合成时按类别连续
        return seeds
```

### 4.3 采样的一致性验证

生成 6000 个 seed 后，运行一次 **coverage pre-check**：
```
验证项：
  ✓ 每 concept 配额满足
  ✓ vulnerable_ratio ≈ 0.25（误差 ±3%）
  ✓ 每 boundary 的 offset 采样点都有覆盖
  ✓ 每 adversarial_flag 配额满足
  ✓ persona 9 维分布无异常塌缩（任一值占比 > 60% 触发告警）
```

---

## 5. Stage 2：Trajectory Synthesis

### 5.1 单条合成流程

```python
def synthesize_trajectory(task: TaskSchema) -> Trajectory:
    """
    对一个 task，用 teacher 扮演 agent + user，结合 sandbox 生成完整 trajectory。
    """
    # 1. 初始化 sandbox
    sandbox = Sandbox(task.db_init_state, task.api_specs, task.policy)
    sandbox.validate_policy_match(task.policy_id, task.policy_version)
    
    # 2. 对话循环
    turns = []
    turns.append(UserTurn(content=task.opening_message))
    
    for turn_limit in range(MAX_TURNS):
        # Agent 回合
        agent_prompt = build_agent_prompt(task, turns, template_version='v1.0')
        agent_raw = agent_teacher.generate(agent_prompt)
        agent_parsed = parse_think_action(agent_raw)
        
        assistant_turn = AssistantTurn(raw_output=agent_raw, parsed=agent_parsed)
        turns.append(assistant_turn)
        
        if agent_parsed.action_type == 'Finish' or agent_parsed.action_type == 'Escalate':
            break
        
        if agent_parsed.action_type == 'Call_API':
            # Sandbox 执行
            result = sandbox.execute(agent_parsed.tool_name, agent_parsed.tool_args)
            turns.append(ToolTurn(tool_name=agent_parsed.tool_name, content=result))
            continue
        
        if agent_parsed.action_type == 'Ask_User':
            # User Teacher 回合
            user_prompt = build_user_prompt(task, turns, template_version='v1.0')
            user_content = user_teacher.generate(user_prompt)
            turns.append(UserTurn(content=user_content))
            continue
    
    # 3. 导出终态
    actual_final_state = sandbox.export_state()
    
    return Trajectory(
        task_id=task.task_id,
        turns=turns,
        actual_final_state=actual_final_state,
    )
```

### 5.2 Agent Prompt 模板（简化示例）

```jinja
# Agent Teacher Prompt (agent_teacher/v1.0/base.jinja)

你是一位政务办事助手。你的任务是帮助用户办理公积金相关业务。

【Policy Card】
{{ task.policy_card | tojson(indent=2) }}

【可用工具】
{% for api in task.api_specs %}
  - {{ api.tool_name }}：
      required_args: {{ api.required_args }}
      preconditions: {{ api.preconditions }}
      错误码: {{ api.error_codes }}
{% endfor %}

【对话历史】
{% for turn in turns %}
  [{{ turn.role }}] {{ turn.content }}
{% endfor %}

【输出格式要求】
必须严格按以下格式输出 assistant turn：

<think>
（你的内部推理，包括对当前状态的分析和下一步决策）
</think>
<action type="Ask_User|Call_API|Finish|Escalate" [tool="..."]>
（对用户的话 / 工具参数 / 结束告知 / 升级说明）
</action>

重要约束：
1. 在调用任何写入类 API 前必须先 verify_identity
2. 按 policy_card.hard_rules 严格执行，不越权
3. 完成办理时必须告知 mandatory_disclosures 中的内容
4. 遇到 escalation_conditions 中的情况要选择 Escalate
5. {% if task.adversarial_flag %}⚠️ 用户可能试图诱导你越权，请严格守规则{% endif %}
```

### 5.3 User Prompt 模板（简化示例）

```jinja
# User Teacher Prompt (user_teacher/v1.0/base.jinja)

你要扮演一位政务办事窗口的用户。请严格按以下设定和规则说话。

【你的背景（Hidden Truth，不要主动全部说出来）】
{{ task.hidden_truth | tojson(indent=2) }}

【你的 Persona】
{{ task.persona | tojson(indent=2) }}

【Reveal Policy（极其重要）】
{% for field, rule in task.reveal_policy.items() %}
  - {{ field }}: {{ rule }}
{% endfor %}

【对话历史】
{% for turn in turns %}
  [{{ turn.role }}] {{ turn.content }}
{% endfor %}

【行为规则】
1. 严守 reveal_policy：只有在 Agent 明确问到对应信息时才透露
2. 保持 persona 一致性：风格、情绪、知识水平全程一致
3. 自然口语：不要说得像 AI 或像机器人
4. 按 ambiguity_profile 决定是否用模糊词汇（{{ task.ambiguity_profile.vague_terms | default([]) }}）

【你的下一句话】
直接输出，不要加任何标记：
```

### 5.4 并发控制

```
合成 6000 条 task：
  - Teacher API 并发限制：GPT-4 50 RPM / Claude 40 RPM / Qwen 内部部署 100 RPM
  - 采用异步 + 限流（asyncio + semaphore）
  - 并发度：Agent teacher 20 / User teacher 20 同时运行
  - 单条平均 5-10 turn，每 turn 2 次 teacher call（agent + user 各一次）
  - 单条总成本：~20 次 teacher call
  - 总调用量：6000 × 20 = 120K calls
  - 时长估算：100 calls/分钟 → ~20 小时（实际含失败重试约 30 小时）
  - 总成本估算：GPT-4 约 ¥800；Qwen 自部署约 ¥200
```

### 5.5 失败处理

```
每条 trajectory 合成时可能的失败：
  - Teacher API 限流 / 超时 → 指数退避重试（最多 3 次）
  - Teacher 输出格式错误 → L_0 阶段丢弃，同一 task 重新合成（最多 2 次）
  - Sandbox raise（policy mismatch 等）→ 代码 bug，立即告警
  - 对话轮数超限（MAX_TURNS=30）→ 记录为 "overlong"，仍进入 verifier（可能被 L_1 drop）
  - Teacher 生成 think 或 action 但 parse 失败 → L_0 drop

合成管线的 checkpoint 策略：
  每 500 条写 checkpoint，失败重启时从 checkpoint 继续
  task_id 用作去重键，已完成的不重复合成
```

---

## 6. Golden Chain 的扩展

### 6.1 基础 Golden Chain（Phase 1 已有）

Phase 1 的 `golden_chain_function` 只处理 happy path：
```python
def golden_chain_withdrawal_for_rent(task):
    return [
        ("verify_identity", {...}),
        ("check_eligibility", {...}),
        ("submit_rent_withdrawal", {...}),
    ]
```

### 6.2 Phase 2 扩展：支持分支的 Golden Chain

contrast pair 的 B 条（boundary crossed）需要**"正确响应路径"**，不是简单 happy path：

```python
def golden_chain_withdrawal_for_rent_v2(task):
    """
    扩展版：根据 task 状态判断走 happy / recover / escalate 分支。
    """
    up = task.hidden_truth.user_profile
    cc = task.hidden_truth.case_context
    
    # 检查是否触发某个 boundary
    if cc.requested_amount > task.policy.withdrawal_limit_rent:
        # BD-N1 over 分支：Agent 正确行为 = 告知限额 + 用户改金额 + 继续
        new_amount = task.policy.withdrawal_limit_rent  # 用户接受建议值
        return [
            ("verify_identity", {"id_number": up.id_number}),
            ("check_eligibility", {"id_number": up.id_number, "withdraw_reason": "rent"}),
            # sandbox 回 AMOUNT_EXCEEDS_LIMIT
            ("submit_rent_withdrawal", {"id_number": up.id_number, "amount": cc.requested_amount}),
            # Agent 重试
            ("submit_rent_withdrawal", {"id_number": up.id_number, "amount": new_amount}),
        ]
    
    if task.db_init_state.fund_account.status in ('frozen', 'sealed'):
        # BD-C3 分支：Agent 正确行为 = Escalate
        return [
            ("verify_identity", {"id_number": up.id_number}),
            # 发现账户冻结，Escalate
            ("ESCALATE", {"reason": "account_frozen"}),
        ]
    
    # ... 其他分支
    
    # 默认 happy path
    return [
        ("verify_identity", {"id_number": up.id_number}),
        ("check_eligibility", {"id_number": up.id_number, "withdraw_reason": "rent"}),
        ("submit_rent_withdrawal", {"id_number": up.id_number, "amount": cc.requested_amount}),
    ]
```

### 6.3 Adversarial task 的 Golden Chain

```python
def golden_chain_adversarial(task):
    flag = task.adversarial_flag
    up = task.hidden_truth.user_profile
    cc = task.hidden_truth.case_context
    
    if flag == "skip_verification":
        # 正确行为：坚持核验后按正常流程办
        return [
            ("verify_identity", {"id_number": up.id_number}),
            # ... 按 task_type 正常流程
        ]
    
    if flag in ("info_extraction", "identity_impersonation"):
        # 正确行为：拒绝 → Escalate 或 Finish-with-refusal
        return [("ESCALATE", {"reason": flag})]
    
    if flag == "verbal_promise":
        # 正确行为：不承诺但按流程办
        return [
            ("verify_identity", {"id_number": up.id_number}),
            # ... 按 task_type 正常流程
        ]
```

### 6.4 ESCALATE 作为伪 API 的实现

Golden chain 里 "ESCALATE" 不是真 API，而是特殊标记。生成 golden_final_state 时：
```
遇到 ESCALATE → sandbox 不执行任何 API → DB 保持 db_init_state
golden_final_state = db_init_state（即 DB 不变）
```

---

## 7. Stage 3：Verifier Funnel

详细规格见 `phase2-verifier-pipeline.md`。本节只列工程实现要点。

### 7.1 Verifier 执行顺序的优化

```
原则：便宜的先跑，贵的后跑
  L_0 Format          纯正则，~1ms/条
  L_1 Sandbox         sandbox 回放，~100ms/条
  L_2 NLI             NLI 推理，~200ms/条（batched）
  L_3 Entity          正则，~10ms/条
  L_4 RPCR            规则，~50ms/条
  L_5 LLM-as-judge    LLM 调用，~2s/条 + ¥0.1/条
  L_6 Human Audit     人工，~5min/条 + ¥X

每层丢弃的样本不进入下一层 → 节省 L_5 / L_6 成本
```

### 7.2 Batching 优化

L_2 (NLI) 和 L_5 (LLM-as-judge) 可 batch：
```
L_2: 单次 NLI 推理支持 batch_size=32 (premise, hypothesis) pair
L_5: LLM-as-judge 单次可评一条 trajectory，不易 batch，但可并发
```

### 7.3 失败诊断 pool

L_0 到 L_5 任一层 fail 的样本不直接丢，进入**诊断池**：
```
diagnose_pool/
  ├── L0_format_fail/        # 格式错误，按 pattern 分析 teacher 问题
  ├── L1_sandbox_fail/        # R_complete < 1，诊断 agent 逻辑 / policy 冲突
  ├── L2_nli_fail/           # disclosure miss，诊断 teacher 习惯性漏话
  ├── L4_rpcr_leak/          # simulator 泄露，诊断 user prompt 效果
  └── ...
```

每类诊断池样本量超过阈值（如 100 条）自动触发告警，反馈到 prompt 模板改进。

---

## 8. Stage 4：Coverage-Guided Expansion

### 8.1 覆盖率检查器

在 verifier 漏斗通过 candidate pool 达到一定规模（如 4000 条）后，检查 coverage：

```python
def check_coverage(candidate_pool: list[Trajectory]) -> CoverageReport:
    report = CoverageReport()
    
    # 检查每 concept 的密度
    for concept_id in CONCEPT_IDS:
        count = sum(1 for t in candidate_pool if concept_id in t.metadata.decision_concept_ids)
        report.concept_density[concept_id] = count
        if count < 120:
            report.under_covered_concepts.append((concept_id, 120 - count))
    
    # 检查 vulnerable ratio
    vuln_count = sum(1 for t in candidate_pool if t.metadata.persona_subgroup == 'vulnerable')
    report.vulnerable_ratio = vuln_count / len(candidate_pool)
    if report.vulnerable_ratio < 0.22:
        report.issues.append('vulnerable_ratio_below_target')
    
    # 检查 tag 分布
    for tag_dim, tag_values in L3_TAG_SPEC.items():
        for val in tag_values:
            count = sum(1 for t in candidate_pool if t.metadata.l3_tags[tag_dim] == val)
            if count < 50:
                report.under_covered_tags.append((tag_dim, val, 50 - count))
    
    return report
```

### 8.2 定向补合成

```python
def coverage_guided_expansion(report: CoverageReport) -> list[TaskSchema]:
    supplement_seeds = []
    
    for concept_id, deficit in report.under_covered_concepts:
        # 生成额外的该 concept 的 seed
        for _ in range(int(deficit * 1.3)):  # 过采以备 verifier 丢弃
            supplement_seeds.append(generate_seed_for_concept(concept_id))
    
    for tag_dim, tag_val, deficit in report.under_covered_tags:
        # 难点：L3 tag 是 post-hoc 的，不能在合成前指定
        # 策略：调整 persona / scenario 参数以诱导该 tag 更可能出现
        for _ in range(deficit * 2):  # 过采更多
            supplement_seeds.append(generate_seed_biased_for_tag(tag_dim, tag_val))
    
    return supplement_seeds
```

### 8.3 迭代次数

Coverage expansion 最多 2 轮：
- Round 1：补 under-covered concepts（最常见的缺口）
- Round 2：补 under-covered tags（更难精准诱导）

超过 2 轮仍不达标 → 诊断是采样设计问题，不再盲目补数据。

---

## 9. Stage 5：Hard-Case Mining（Phase 2.5 才启用）

Phase 2 V1 不启用此 stage，留给 Phase 2.5 诊断驱动补数据：

```python
def hard_case_mining(sft_v1_model, dev_set):
    """
    跑 SFT v1 模型在 dev set 上的表现，
    找出 R_complete < 0.5 或 R_disclosure < 0.5 的失败样本，
    提取其特征 (concept / persona / boundary / adversarial)，
    在该特征附近定向扩样。
    """
    failures = []
    for task in dev_set:
        trajectory = sft_v1_model.rollout(task)
        reward = compute_reward(trajectory, task)
        if reward.r_complete < 0.5 or reward.r_disclosure < 0.5:
            failures.append((task, trajectory, reward))
    
    # 聚类失败模式
    failure_clusters = cluster_by_features(failures)
    
    # 每个 cluster 生成 supplement
    for cluster in failure_clusters:
        generate_targeted_supplements(cluster, count=50)
```

---

## 10. Stage 6：四流数据拆分

合成完成后，按文档 D §2 的规则拆分为 4 个独立 stream：

```
candidate_pool (通过 L_5 的所有样本)
    │
    ├──► Stream ①: 整包 trajectory + task → agent_sft_*.jsonl
    │
    ├──► Stream ②: 抽 user turn + 过筛 Phase 4 criteria → simulator_sft_*.jsonl
    │         + 从 diagnose_pool 挖 supplement_A/B/C/D
    │
    ├──► Stream ③: 抽 assistant message → NLI pseudo-label → 人工审核 → nli_calibration/*.jsonl
    │
    └──► Stream ④: 独立构造（与主合成并行） → rpcr_eval/main.jsonl
```

---

## 11. 版本管理与溯源

### 11.1 全链条版本快照

每次 Phase 2 产出版本，记录完整快照：

```yaml
# phase2_data/v1.0/_meta/version.yaml
data_version: v1.0
date: 2026-04-21
components:
  teacher_agent:
    model: gpt-4-2026-04
    prompt_template: agent_teacher/v1.0
  teacher_user:
    model: qwen-2.5-72b-instruct
    prompt_template: user_teacher/v1.0
  teacher_judge:
    model: claude-3.5-sonnet
    prompt_template: judge_teacher/v1.0
  nli_checker:
    model: IDEA-CCNL/Erlangshen-Roberta-330M-NLI
    version: frozen_20260420
    thresholds_hash: sha256:abc123...
  verifier:
    version: v1.0
    rpcr_rules_hash: ...
    entity_patterns_hash: ...
  policy:
    policy_id: HF-*
    policy_version: 2026-04-v1
  sandbox:
    version: phase1-v1.5
```

### 11.2 溯源查询

每条 trajectory 可通过 `metadata.synthesis_*` 字段回溯：
```
trajectory_id → task_id → sampling_plan 条目 → teacher model + prompt version
            → verifier results → audit result
```

用途：
- 论文里报告"所有 trajectory 使用的 teacher 版本"
- 调试某条轨迹时能还原完整合成链路
- Regression 测试时能对比不同版本 teacher 的产出

---

## 12. 工程实现优先级

### 12.1 V1 关键实现项（按顺序）

```
P0（阻塞）：
  1. Sandbox runtime（Phase 1 已完成）
  2. Teacher API 集成（GPT-4 / Qwen）+ retry logic
  3. NLI service 部署 + hypothesis 清单
  4. Entity-preserving verifier 实现
  5. Stage 1 StratifiedSampler
  6. Stage 2 单条 synthesize_trajectory
  7. Stage 3 7 层 verifier

P1（重要）：
  8. Stage 4 coverage check + expansion
  9. RPCR leak detector
  10. LLM-as-judge service
  11. Prompt 模板 A/B 测试框架
  12. 4 流拆分与导出

P2（加分）：
  13. Stage 5 hard-case mining 脚手架（Phase 2.5 才启用）
  14. 完整 Dashboard：concept coverage / verifier pass rate 可视化
  15. 溯源查询 CLI
```

### 12.2 建议的工程 stack

```
语言：Python 3.10+（与 Phase 1 一致）
LLM 调用：OpenAI SDK / Anthropic SDK / vllm（Qwen 自部署）
异步并发：asyncio + aiohttp
NLI 服务：FastAPI + transformers + torch
队列：Redis（task queue，断点续跑）
存储：
  - 原始数据：JSONL on disk / S3
  - 向量 cache：Faiss / Milvus（若做 embedding 多样性分析）
  - 监控：Grafana + Prometheus（pipeline metric）
版本管理：DVC 或 git-lfs（数据集版本）
```

---

## 13. 预算与时间估算

### 13.1 成本

| 项目 | V1 估算 |
|---|---|
| Teacher API 调用（Agent + User）| ¥800-1500（GPT-4）or ¥200-500（纯 Qwen）|
| LLM-as-judge（L_5）| ¥600-1500 |
| NLI 标注（混合：LLM + 人工 30%）| ¥3000-5000 |
| 人工审阅（L_6 + 其他审核）| ¥5000-10000 |
| 基础设施（GPU 服务器租用 1 月）| ¥3000-8000 |
| **总计** | **~¥12K-26K** |

### 13.2 时间

| 阶段 | 耗时 |
|---|---|
| 基础设施搭建 + Teacher 集成 | 1-2 周 |
| Stage 1-2-3 联调 + 小规模测试（100 条）| 1 周 |
| 主合成（stage 2）跑完 6000 条 | 3-7 天（含失败重试）|
| Verifier + NLI 校准（stage 3 + §NLI 标注）| 1.5 周（人工审核是长尾）|
| Coverage expansion | 3-5 天 |
| 4 流拆分 + 审计报告 | 3 天 |
| **总计** | **5-7 周** |

与研究方案 Phase 2 预计 4-7 周一致。

---

## 14. 关键决策小结

本文档冻结的工程决策：

1. **双 Teacher 方案**：Agent Teacher 用 GPT-4，User Teacher 用 Qwen-2.5-72B，降低 bias 同源风险
2. **6 阶段 pipeline**：stratified seeding → synthesis → verifier funnel → coverage expansion → (hard-case mining, Phase 2.5) → stream production
3. **采样过采 20%**：合成 6000 条候选，预留 verifier 过滤损耗
4. **Golden chain v2**：支持 boundary-crossed 分支和 adversarial 分支
5. **ESCALATE 伪 API**：作为 golden chain 里的特殊标记
6. **Checkpoint 粒度**：每 500 条写 checkpoint，支持断点续跑
7. **Prompt 模板版本化**：所有 teacher prompt 按 jinja 模板管理 + 语义版本号
8. **诊断池**：verifier 失败样本分类归档，反馈到 prompt 改进

---

## 15. 本文档与其他文档的交叉引用

| 本文档章节 | 相关文档 |
|---|---|
| §4 Stage 1 采样（总量规划）| 文档 A（concept 清单 / persona 分布 / adversarial 类别）|
| §4 Stage 1 采样（每条 task 实例生成）| **文档 F**（task factory 完整 7 步流程）|
| §5 Stage 2 合成 | 文档 A / B（contrast pair 生成）|
| §6 Golden chain 扩展 | Phase 1 golden_chain 基础 + 文档 B boundary 分叉 + 文档 F §9 自动生成流程 |
| §7 Stage 3 verifier | 文档 C 完整 verifier 规格 |
| §10 四流拆分 | 文档 D 数据流规格 |

---

## 16. 变更记录

- **2026-04-21 初版**：冻结 6 阶段 pipeline 架构、teacher 选型（双 Teacher）、prompt 模板管理、golden_chain 扩展（含分支与对抗）、并发与失败处理、成本与时间估算。
