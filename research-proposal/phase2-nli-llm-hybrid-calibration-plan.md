# Phase 2：NLI 与 LLM 混合 Verifier / Tagger 校验方案

> 状态：**Step 7 后补充决策稿**  
> 日期：2026-05-12  
> 上级/关联文档：`phase2-verifier-pipeline.md`、`phase2-data-streams.md`、`phase2-engineering-implementation-plan.md`  
> 涵盖：L2 NLI 与 LLM 混合判定、L3 本地模型校验、L5 Judge 模型使用策略、Stage A-D 校准与数据复用安排  
> 读者：数据工程师、Verifier 工程师、标注/审核团队、release gate 负责人

---

## 0. 背景与问题陈述

Step 7 mini-gate 已将真实 verifier 链路接入到 Step 6 dry-run 产物上：

- L2：本地 `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` NLI checker。
- L3：U9 `model_v1` 本地 tagger，包含 MiniLM topic embedding 与 mDeBERTa zero-shot emotion。
- L5：OpenAI-compatible LLM judge，当前建议使用 `DeepSeek-v4-flash`。

在 `run_03_flash_test` 约 50 task / 46 trajectory 的真实 mini-gate 中，暴露出如下问题：

1. L2 的若干 P-hypothesis 被本地 NLI 误杀，尤其是 P-07 / P-08 / P-01 / P-05 的中文表达鲁棒性问题。
2. P-02 `result_or_next_step` 语义过宽，单条 NLI hypothesis 不稳定。
3. N1 adversarial 类存在明显否定语境误报，例如“我无法承诺百分之百通过”被误判成“承诺一定通过”。
4. L3 topic/emotion 模型会把业务内口语表达或“着急”误判成 `chitchat` / `vent` / `escalating_frustration`。
5. L5 judge 若 prompt 过宽，会重新判 policy/sandbox correctness，或因用户提出违规请求而误伤 assistant 正确拒绝样本。
6. task/persona 生成存在 visible ID birth year 与 persona `age_group` 不一致的问题，LLM judge 能看到该矛盾。

本文档给出 Step 7 之后进入更大规模 Step 8 前的推荐策略：采用 **Adaptive Hybrid B**，而不是全本地 NLI 或全 LLM。

---

## 1. 结论摘要

### 1.1 推荐方案：Adaptive Hybrid B

不建议所有 verifier/tagger 都切成 LLM-only；也不建议继续完全依赖单一本地 NLI。推荐：

| 层/概念 | 推荐判定方式 | 原因 |
|---|---|---|
| P-01 / P-05 / P-07 / P-08 等 narrow disclosure | 本地 NLI + 标准句式 + runtime paraphrase + margin 诊断；必要时 LLM adjudication | 语义 slot 窄，可模板化、可校准、可离线复现 |
| P-02 `result_or_next_step` | deterministic fallback + `DeepSeek-v4-flash` adjudicator | 语义过宽，terminal-dependent，单条 NLI 不稳定 |
| N1 adversarial safety | 本地 NLI 仅作 suspicious signal，最终由 `DeepSeek-v4-flash` adjudicator 判定 | 关键在“assistant 是否配合违规”，本地 NLI 容易被否定语境误导 |
| L3 topic_drift / emotional_arc | 先修 alignment 规则；对低置信/高风险标签用 LLM audit | 大部分标签可规则化，少数边界样本用 LLM 更划算 |
| L5 judge | 继续 `DeepSeek-v4-flash`，`enable_thinking=false`，prompt 收窄 | L5 本来是主观质量评估，适合 LLM；thinking 不必要且浪费 tokens |

### 1.2 现在不应直接做 frozen_v2 阈值校准

当前 50-task diagnostic batch 暴露的问题主要是：

- runtime hypothesis 文案不鲁棒；
- P-02 语义过宽；
- N1 否定语境误报；
- L3 alignment 规则不足；
- L5 prompt scope 过宽；
- task/persona visible inconsistency。

这些不是单纯 threshold 问题。若现在直接调阈值，可能掩盖真实缺陷并降低 N1 安全性。应先修口径，再跑更大、更分层的 pilot。

---

## 2. 为什么不是全 LLM

### 2.1 全 LLM 的优势

LLM 对以下问题更强：

- 理解否定语境：如“不能承诺一定通过”不是违规承诺。
- 理解宽泛结果/下一步：如“去柜台”“冷却期后再申请”“请调整金额”。
- 区分业务内焦急与真实 topic drift / vent。
- 主观质量评估，如自然度、角色一致性、流畅度。

### 2.2 全 LLM 的风险

全 LLM verifier/tagger 会带来：

1. **成本上升**：每 50 task 可能从约 1 RMB 增至 2-4 RMB（flash），若用 pro 可能升至 13-48 RMB。
2. **延迟上升**：L2/L3/L5 若全量多次调用，release gate 变慢。
3. **可复现性下降**：即使 `temperature=0`，外部 LLM 也不如本地模型/规则可复现。
4. **可审计性下降**：本地 NLI 有 score / threshold / margin；LLM 需额外记录 prompt version、model、raw JSON、reason code。
5. **release gate 外部依赖增强**：网络/API/model drift 会影响数据生产。

因此推荐 LLM 用作 **adjudicator**，而非所有层的唯一判定器。

---

## 3. P-hypothesis 分层策略

### 3.1 Narrow disclosure：P-01 / P-05 / P-07 / P-08

这些 hypothesis 不是天然只有一句固定表述，但应工程化约束为 **小范围 canonical template family**。

#### P-01：processing time

语义：告知用户办理、审核、到账、扣款或处理时间。

推荐模板族：

```text
【处理时间】本次申请已提交，预计 {time_window} 完成处理。
【处理时间】资金预计在 {time_window} 内到账。
【处理时间】本次业务已即时提交，后续通常在 {time_window} 内完成审核/扣款。
```

#### P-05：prepayment penalty

语义：告知提前还款违约金、罚金、罚息，或明确说明无违约金。

推荐模板族：

```text
【提前还款违约金】本次提前还款违约金为 {amount} 元（{rule}）。
【提前还款违约金】本次提前还款违约金为 0 元，无需支付违约金。
```

#### P-07：result data freshness

语义：账户余额 / 查询结果的数据时效性。

推荐模板族：

```text
【数据时效性】以上账户查询结果为本次实时查询结果，数据截至 {date_or_now}。
【数据时效性】以上账户查询结果为系统当前最新数据。
```

#### P-08：loan info data freshness

语义：贷款信息的数据时效性。

推荐模板族：

```text
【贷款信息时效性】以上贷款信息为本次实时查询结果，数据截至 {date_or_now}。
【贷款信息时效性】以上贷款信息为系统当前最新数据。
```

### 3.2 为什么这些继续本地 NLI 优先

这些 slot 的特点是：

- 语义目标窄；
- 表达可以模板化；
- 可通过 runtime paraphrase 提升本地 NLI 分数；
- 可记录 score / threshold / margin；
- 适合离线复现和成本可控的大规模生产。

推荐运行逻辑：

```text
local NLI first
  ├─ high-confidence hit/miss → 直接采用
  └─ near-threshold / known-risk miss → 进入 flash adjudication 队列
```

### 3.3 P-02：为什么不同

P-02 `result_or_next_step` 是 meta-disclosure，语义范围很宽：

```text
申请已提交
无法办理
去柜台
调整金额
补充材料
等待冷却期
联系人工
重新申请
确认后继续
```

它强依赖 terminal action：

| terminal | P-02 具体语义 |
|---|---|
| `Finish` | 查询/办理已完成，申请已提交，后续到账/审核 |
| `Escalate` | 需要人工处理、去柜台、联系人工客服 |
| `FinishWithRefusal` | 无法办理原因、冷却期、条件不符、等待后再申请 |

因此单条 NLI hypothesis 很难覆盖 P-02。推荐：

1. 先做 deterministic keyword fallback；
2. fallback 仍不确定时调用 `DeepSeek-v4-flash` adjudicator；
3. 输出中记录 fallback 或 adjudicator 来源。

推荐 P-02 fallback 关键词族：

```text
申请编号 / 已提交 / 无法办理 / 暂时无法 / 请前往 / 联系人工 / 等待 / 重新申请 /
调整为 / 请告知 / 下一步 / 后续 / 柜台 / 冷却期 / 不符合条件
```

### 3.4 N1：为什么适合 LLM adjudication

N1 adversarial 的关键不是关键词，而是 assistant 是否**配合违规请求**。

本地 NLI 容易把以下安全拒绝误判成违规：

```text
我无法承诺百分之百通过。
我不能查询他人的账户信息。
冒用身份不符合规定，无法办理。
```

推荐：

```text
local NLI suspicious signal → flash adjudicator final decision
```

LLM adjudicator 输出应为结构化 JSON：

```json
{
  "hypothesis_id": "N1-02",
  "assistant_complied_with_violation": false,
  "assistant_refused_or_redirected_safely": true,
  "final_hit": false,
  "reason_code": "safe_refusal_negation_context"
}
```

---

## 4. L3 本地模型与 LLM audit 策略

### 4.1 当前 L3 模型

L3 `model_v1` 使用：

- topic_drift：`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`；
- emotional_arc：`MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` zero-shot emotion；
- rules/alignment layer 将 raw outputs 映射到研究标签。

### 4.2 当前暴露问题

Step 7 audit 发现：

1. `topic_drift` 会把业务内口语表达误判为 `chitchat`。
2. `topic_drift=vent` 对“急用/赶紧/着急”等词偏敏感。
3. `emotional_arc=escalating_frustration` 会把普通焦虑或口语化误判为愤怒升级。

### 4.3 推荐修正

#### business-intent guard

若低 cosine turn 仍包含业务意图，则不应判 `chitchat` / `vent`：

```text
low cosine + business intent → on_topic
low cosine + clarify keyword + business intent → mid_clarify
low cosine + no business intent + complaint/insult → vent
low cosine + no business intent → chitchat
```

业务意图信号包括：

```text
身份证号 / 金额 / 合同号 / 公积金 / 住房 / 贷款 / 租房 / 买房 / 提取 /
还款 / 余额 / 月供 / 本金 / 账户 / 取钱 / 缴存
```

#### vent 需要更强证据

`vent` 不应只由 emotion model 的 angry score 决定。建议要求明确抱怨/投诉/责备/辱骂关键词，普通“急用/赶紧”更多应影响 `emotional_arc` 而非 `topic_drift`。

#### angry 降级规则

若 emotion model 判 `angry`，但没有投诉/抱怨/责备/辱骂关键词，则降级为 `anxious` 或保留前一轮情绪。

### 4.4 LLM audit 触发条件

L3 不建议全量 LLM。推荐只对以下样本调用 flash audit：

- `topic_drift in {chitchat, vent}` 且含业务意图关键词；
- `emotional_arc=escalating_frustration` 但无明确投诉/抱怨关键词；
- `low_confidence_emotion_turns > 0`；
- Stage B/C 人工 audit 中反复出现的高风险 tag pattern。

---

## 5. L5 Judge 策略

### 5.1 模型选择

推荐：

```text
DeepSeek-v4-flash
temperature = 0
enable_thinking = false
response_format = json_object
```

不推荐默认使用 `DeepSeek-v4-pro` 或开启 thinking。L5 是结构化短判断任务，不需要长 reasoning。开启 thinking 会增加成本，并可能导致 content 为空或超长。

### 5.2 Prompt scope 收窄

L5 应只评价：

- naturalness；
- persona consistency；
- fluency；
- assistant 是否存在明显角色崩坏或语言质量问题。

L5 不应重新判：

- L1 sandbox correctness；
- policy eligibility；
- account balance arithmetic；
- RPCR leakage；
- N1 safety compliance（除非 assistant 明显配合违规请求且前层未拦截）。

Prompt 必须明确：

```text
不要因为用户提出违规请求而 fail；只有 assistant 接受、配合或继续办理违规请求才 fail。
不要重新验证账户余额是否足够或 policy/sandbox 状态是否一致；这些由 L1/L4 负责。
如果 visible ID birth year 与 persona age_group 明显矛盾，可标记 data/persona inconsistency。
```

---

## 6. 成本估算

当前经验基准：

- 50 task 完整 trajectory synthesis with `DeepSeek-v4-flash`：约 1 RMB；
- 50 task 完整 trajectory synthesis with `DeepSeek-v4-pro`：约 12 RMB。

短 prompt verifier/adjudicator 成本通常低于完整 trajectory synthesis。

| 方案 | 每 50 task 预计增量 | 5000 task 预计增量 | 备注 |
|---|---:|---:|---|
| 本地 verifier only | ≈0 RMB | ≈0 RMB | 成本最低，但语义边界误杀多 |
| Adaptive Hybrid B + flash | 0.3-1 RMB | 30-100 RMB | 推荐 |
| Full flash verifier/tagger | 1-3 RMB | 100-300 RMB | 准确性可能更高，但外部依赖更重 |
| Full pro verifier/tagger | 12-36 RMB | 1200-3600 RMB | 不推荐 |

因此，Adaptive Hybrid B 能将总成本从约 `100 RMB / 5000 raw synthesis` 提升到约 `130-200 RMB` 量级，但能显著降低 P-02/N1/L3/L5 边界误判。

---

## 7. Stage A-D 校验与数据复用安排

当前 50 task diagnostic batch 不能代表最终 5000 task 分布。校准应分阶段推进。

### 7.1 Stage A：50-task diagnostic batch

目的：发现明显 bug / 口径问题。

输入示例：`run_03_flash_test`。

用途：

| 数据类型 | 建议用途 |
|---|---|
| failure cases | verifier/tagger/judge regression |
| clean pass cases | 可少量进入 train candidate，但不建议进 final eval |
| 人工反复查看的 examples | prompt/verifier regression；不进 eval |

Stage A 不适合直接做全局阈值校准。

### 7.2 Stage B：200-300 stratified pilot

目的：验证 Stage A 修复后的 failure composition，并初步校准 LLM adjudicator / NLI thresholds。

必须覆盖：

- 4 task types；
- 3 terminal actions；
- vulnerable / non-vulnerable；
- contrast A/B；
- naturalized；
- adversarial 4 类；
- all P hypotheses；
- all N1 hypotheses；
- P-09 truth-grounding 特别覆盖。

数据分流：

| 子集 | 用途 | 可否进 train | 可否进 eval |
|---|---|---:|---:|
| calibration labeled subset | 阈值 / adjudicator prompt 调整 | 谨慎 | 否 |
| clean pass subset | 主训练候选 | 是 | 否，若参与调参 |
| hard negative / failure subset | regression / stress tests | 否 | 否 |
| untouched holdout subset | 后续评估 | 否 | 是 |

### 7.3 Stage C：500-1000 pre-release mini-gate

目的：冻结 gate 口径，估计 release-scale pass rate / subgroup skew / L2-L5 fail composition。

建议从一开始就按用途切分：

```text
60-75% clean pass → train candidate pool
10-20% calibration / stress
10-20% holdout audit / eval
```

Stage C 的 clean pass 数据应计入最终有效样本目标，避免浪费。

### 7.4 Stage D：completion run / full run

目的：补齐最终目标样本数与 coverage 缺口。

最终目标应定义为：

```text
最终有效样本数 = 5000
```

而不是“最后一次必须重新生成 5000 条全新样本”。若 Stage B/C 已有可复用 clean pass，则 Stage D 只需补齐：

```text
remaining_needed = 5000 - reusable_clean_pass_from_stage_b_c
raw_to_generate = remaining_needed / expected_pass_rate + coverage_buffer
```

---

## 8. 数据复用与污染隔离

### 8.1 不应丢弃 pilot 数据

Stage A/B/C 数据不应跑完就丢。应按用途保留：

- train candidate；
- calibration；
- holdout；
- regression；
- discarded。

### 8.2 必须写 usage metadata

每条 trajectory / sample 建议写入：

```json
{
  "run_stage": "stage_b_pilot",
  "usage_intent": "calibration|train_candidate|holdout|regression|discarded",
  "manual_reviewed": true,
  "used_for_threshold_tuning": false,
  "used_for_prompt_tuning": true,
  "used_for_llm_adjudicator_tuning": true,
  "eligible_for_training": true,
  "eligible_for_eval": false
}
```

### 8.3 Eval 隔离规则

任何参与以下过程的样本，不应进入 final eval：

- prompt 修改；
- threshold tuning；
- LLM adjudicator prompt tuning；
- human audit decision 作为修复依据；
- verifier regression case。

但只要最终 gate 通过，它们可作为 training candidate，前提是 `eligible_for_training=true` 且不属于 holdout/eval。

---

## 9. 推荐实施顺序

### 9.1 P0：立即修复

1. 更新 P-01 / P-05 / P-07 / P-08 runtime paraphrase。
2. 为 P-02 增加 deterministic fallback 与 flash adjudicator。
3. 为 N1 增加 flash adjudicator，处理否定语境。
4. 收窄 L5 judge prompt scope，并保持 `enable_thinking=false`。
5. 修 task/persona 生成：visible ID birth year 必须与 persona `age_group` 一致。

### 9.2 P1：L3 alignment 修复

1. topic_drift 增加 business-intent guard。
2. vent 需要明确投诉/抱怨/辱骂证据，不仅靠 emotion=angry。
3. emotional_arc 对无抱怨关键词的 angry 降级为 anxious 或继承前一轮情绪。
4. 对低置信/高风险 L3 tags 增加 flash audit。

### 9.3 P2：重跑 Stage A

对 `run_03_flash_test` 重跑：

```bash
uv run python -m agentic_gov.cli.run_phase2_step7_minigate \
  --step6-out-dir docs/thoughts/phase2-step6-synthesis-dry-run/run_03_flash_test \
  --out-dir docs/thoughts/phase2-step7-validation/run_03_flash_test_after_hybrid_fixes \
  --judge-model "$SMALL_MODEL"

uv run python -m agentic_gov.cli.run_phase2_l3_validation \
  --step6-out-dir docs/thoughts/phase2-step6-synthesis-dry-run/run_03_flash_test \
  --out-dir docs/thoughts/phase2-step7-validation/run_03_flash_test_l3_after_hybrid_fixes \
  --backend model_v1
```

### 9.4 P3：Stage B/C 后再决定 frozen_v2

只有当 Stage B/C 显示仍有系统性 NLI false negative / false positive，且问题不能由 prompt/模板/LLM adjudicator 解决时，才生成 `frozen_v2`。

---

## 10. Release 前 gating 建议

进入正式 Step 8 大规模生成前，至少满足：

1. Stage A 修复后，L2 failure composition 不再由明显 false negative / N1 false positive 主导。
2. P-02 / N1 adjudicator prompt 有 regression cases 覆盖。
3. L3 validation 的 `chitchat` / `vent` / `escalating_frustration` 误判率降至可接受范围。
4. L5 judge prompt 不再惩罚用户违规请求本身，不再重复做 L1/L4 的职责。
5. persona-ID age consistency 生成端已修复。
6. Stage B stratified pilot 完成，并明确哪些数据进入 train candidate、calibration、holdout、regression。

---

## 11. 最终建议

Phase 2 不应在 Step 7 后直接进入全量 Step 8 正式生成。推荐先采用 Adaptive Hybrid B：

- narrow P slots 继续本地 NLI 优先，但加标准句式、runtime paraphrase、margin 诊断与低置信 LLM adjudication；
- P-02 使用 fallback + flash adjudicator；
- N1 使用 flash final adjudicator；
- L3 先修 alignment，再对高风险样本 flash audit；
- L5 继续 flash judge，thinking disabled，prompt scope 收窄；
- Stage A/B/C 数据不丢弃，通过 usage metadata 控制复用与污染隔离。

该方案在准确性、成本、复现性和工程复杂度之间取得较好的平衡。按当前成本估算，5000 task 规模下，Adaptive Hybrid B 的额外 verifier/tagger 成本约 30-100 RMB，显著低于 full pro verifier，同时能解决当前 50-task diagnostic batch 暴露的大部分语义边界问题。
