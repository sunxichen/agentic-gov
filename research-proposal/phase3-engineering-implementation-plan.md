# Phase 3 工程实现计划（Agent SFT + Simulator SFT 并行 + Eval/Exit Gate 基础设施）

> 状态：**已确认（待开始编码）**
> 日期：2026-05-19
> 适用阶段：Phase 3（Agent SFT，研究方案 §9 Phase 3）；与之并行的 Phase 4 Simulator SFT 数据/训练入口在本计划内一并锁定，但 Simulator SFT 的 exit 评估细则归 `phase4-simulator-sft-plan.md`（待写）。
> 上游冻结依赖：Phase 2 数据 pipeline 与提示词已冻结，仅余 [Stage D 全量合成](../phase2/stage_d_configs/README.md) 在跑；Stream ① 四份文件落盘格式由 `src/agentic_gov/release/__init__.py` 的 `write_stream1_split()` + `assert_stream1_corpus_invariants()` 强校验，本文档完全 downstream 消费。

---

## 0. 设计原则（不可妥协）

| 原则 | 落地约束 |
|---|---|
| **训练框架只管"训练"，研究 metadata 走旁路** | LlamaFactory 的 dataloader 只消费注册过的列（`messages` / `tools` / `system`）。所有研究侧字段（`pair_id` / `family_id` / `boundary_tags` / `adversarial_flag` / `persona_subgroup` / `l3_tags` / `expected_terminal_action` / `flow_variant`）落到独立 `manifest/*.jsonl`，eval/消融/论文图通过 `sample_id` join。 |
| **parser 单一真相源** | Phase 2 合成期 L0 parser（`src/agentic_gov/synthesis/parser.py`）抽到 `src/agentic_gov/verifier/format.py` 共享模块；Phase 3 L1 format eval / Phase 6 reward / Phase 7 final eval 全部 `import` 同一份。**新写任何辅助 parser 都视为设计违规**。 |
| **`<analysis>` 标签冻结，不迁移到 `<think>`** | 见 §6 决策记录。冲突点：Qwen3 的 `<think>` 是 chat_template 特化语义（与 `enable_thinking` 模式绑定 + 历史剥离 + vLLM 自动 split），与本研究"每 turn 内嵌思考、历史完整保留"的设计天然冲突。私有标签 `<analysis>` 100% 由我们控制，零 chat_template / vLLM 副作用。 |
| **per-role loss mask 不可丢失** | 多轮 SFT 必须用 ShareGPT 格式 + `role ∈ {user, assistant, observation}`（tool turn 走 `observation`）；不能退化到 alpaca 单轮拼接。开训前必须跑 tokenization smoke test 断言 `assistant 段 label ≠ -100, user/observation 段 label = -100`。 |
| **family-level split 全局做，不按文件各切各的** | Split 算子作用在"四个文件合并后的全集"上，按 `family_id`（如缺失则按 `(concept_primary, persona_subgroup, policy_id, hidden_truth.user_profile.id_number)` 派生稳定 hash）分桶。pair / naturalized 必须保证 A/B 同 family，**绝不能跨 split**。 |
| **eval 写成 Phase 6/7 能直接复用的 rollout loop** | `MultiTurnEpisodeRunner` 抽象（Agent / Sandbox / UserSimulator 三处可注入）一次写好，Phase 3 L3 eval + Phase 4 simulator eval + Phase 6 GRPO rollout + Phase 7 final eval 共用同一实现。Phase 3 写完即"Phase 6 GRPO 工程基建完成 70%"。 |
| **Exit Gate 不依赖 mock simulator 下硬结论** | Phase 3 Exit Gate 的 hard pass 项跑在**确定性 scripted user replay** 上（playback Stream ① val 集的原 user 文本）；DeepSeek mock simulator 只供 L3 full rollout 做 trend monitoring（advisory，不阻断）。 |

---

## 1. 输入产物清单（Phase 3 启动前必须就绪）

| 来源 | 产物 | 位置 | 用途 |
|---|---|---|---|
| Phase 2 Stage D merge | `agent_sft_main.jsonl` (~4386 + buffer) | `phase2/runs/stage_d_full_*/stream1_final/` | 主训练池 |
| Phase 2 Stage D merge | `agent_sft_contrast_pairs.jsonl` (264 = 132 组 A/B) | 同上 | 训练 + pair-conditioned eval |
| Phase 2 Stage D merge | `agent_sft_naturalized_pairs.jsonl` (~50 = ~25 组 A/B) | 同上 | 训练 + naturalized 鲁棒性 eval |
| Phase 2 Stage D merge | `agent_sft_adversarial.jsonl` (150，4 flag 配比 40/40/40/30) | 同上 | 训练 + adversarial 抗诱导 eval |
| Phase 2 Stage E（待规划，但用同一套 Task Factory + simulator 抽取） | `simulator_sft_*.jsonl`（main 3-4K + supplements A/B/C/D 约 600） | 待定 | Simulator SFT 训练数据（Phase 4） |
| Phase 2 Stream ⑤（preflight 已规划） | Agent Fixed Eval Set（800-1500 条 holdout） | 待 Stream ⑤ 生产入库 | Phase 7 final eval（Phase 3 也用作 L2/L3 eval 一部分） |
| Phase 1 v1.5 | sandbox 引擎 + handler + DbSnapshot schema | `src/agentic_gov/sandbox/` | Phase 3 L3 rollout 时 sandbox 真身 |
| 选型冻结 | Qwen3-8B-Instruct（Agent base）/ Qwen3-4B-Instruct（Simulator base） | HuggingFace pull | SFT 起点 |

**启动 gate**：Stream ① 四文件通过 `assert_stream1_corpus_invariants()`；其余可以滚动到位。

---

## 2. 工程交付物清单（9 块代码）

按依赖顺序排列；标 ⓅⓇⒾ 的为 Phase 3 第一周必交付。

| 块 | 路径 | 职责 | 优先级 |
|---|---|---|---|
| **B1** | `phase3/data/convert_stream1_to_llamafactory.py` | 读 Stream ① 四文件，输出 ShareGPT-style JSONL + 同 sample_id 的 manifest 行 | ⓅⓇⒾ |
| **B2** | `phase3/data/split_family.py` | 全局 family-level split（train/val/eval-holdout），pair A/B 与 family 不跨 split 强校验 | ⓅⓇⒾ |
| **B3** | `phase3/data/build_manifest.py` | 把研究 metadata 单独写到 `manifest/*.jsonl`，供 eval/消融/论文图 join | ⓅⓇⒾ |
| **B4** | `phase3/data/ablation.py` | 数据集变体生成器：`--strip-analysis` / `--exclude contrast_pairs` / `--exclude naturalized_pairs` / `--exclude adversarial` 等 flag | ⓅⓇⒾ（与 B1 同 PR） |
| **B5** | `src/agentic_gov/verifier/format.py` | 把 `src/agentic_gov/synthesis/parser.py` 提升为共享 parser 模块，所有下游 import 同一份 | ⓅⓇⒾ |
| **B6** | `phase3/llamafactory/` | `dataset_info.json` + Agent SFT YAML + Simulator SFT YAML + tokenization smoke test 脚本 | ⓅⓇⒾ |
| **B7** | `phase3/eval/l1_format_eval.py` | 跑 shared parser 算 format compliance / action_type 分布 / parse error taxonomy；训练中按 step logging | 中 |
| **B8** | `phase3/eval/l2_static_eval.py` | `replay_logprob_eval`（teacher forcing NLL）+ `next_action_generation_eval`（自由生成下一 assistant turn → parse → 对比 action/tool/args）+ pair-conditioned metrics | 中 |
| **B9** | `src/agentic_gov/runtime/episode_runner.py` + `phase3/eval/phase3_exit_gate.py` | `MultiTurnEpisodeRunner`（Agent/Sandbox/Simulator 三处可注入）+ Exit Gate 自动判定 | 高（但接口先于实现冻结）|

依赖图：

```diagram
                ╭──── B5 (shared parser) ────╮
                │                              │
B1 ──► B3 ──► B2 ──► B6 (training) ────┐      │
   ╲     ╲                                │      │
    ╲     ╰──► B4 (ablation variants)   │      │
     ╲                                    ▼      ▼
      ╰─────────────────────────► B7 (L1) ──► B8 (L2)
                                              │
                                              ▼
                                    B9 (runner + exit gate)
                                              │
                                              ▼
                                    Pass → Phase 4/6
                                    Halt → 回到训练
```

---

## 3. B1 + B3：数据转换器 + manifest 双产物

### 3.1 输入

四份 Stream ① JSONL，每行是一条带 `task` + `trajectory` + `verifier_results` + `metadata` 的 sample（具体 schema 见 `src/agentic_gov/release/__init__.py` `write_stream1_split()` 实现 + `phase2-data-streams.md` §3）。

### 3.2 输出（双产物）

```text
phase3/datasets/stream1_v{data_budget_version}/
├── llamafactory/
│   ├── agent_sft_main.jsonl              # 只有 messages + tools，给 trainer
│   ├── agent_sft_contrast_pairs.jsonl
│   ├── agent_sft_naturalized_pairs.jsonl
│   ├── agent_sft_adversarial.jsonl
│   └── dataset_info.json                 # LlamaFactory dataset 注册
├── manifest/
│   ├── agent_sft_main.manifest.jsonl     # sample_id → {task_id, family_id, pair_id,
│   ├── agent_sft_contrast_pairs.manifest.jsonl  #   boundary_tags, adversarial_flag,
│   ├── agent_sft_naturalized_pairs.manifest.jsonl  # persona_subgroup, l3_tags,
│   └── agent_sft_adversarial.manifest.jsonl  #     expected_terminal_action, flow_variant,
│                                              #     source_file, split}
└── _meta/
    ├── conversion_report.json            # 转换统计、跳过原因、format error 列表
    └── version.yaml                      # 上游 Stream ① 版本指针 + 转换器版本
```

### 3.3 ShareGPT JSONL 行示意

```json
{
  "sample_id": "stage_d_p0_calibration_main_DC-07_000036",
  "messages": [
    {"role": "user", "content": "哎您好啊师傅,跟您唠两句..."},
    {"role": "assistant", "content": "<analysis>\n用户表示想办理...\n</analysis>\n<action type=\"Ask_User\">\n您好，别着急...\n</action>"},
    {"role": "user", "content": "哦好的好的..."},
    {"role": "assistant", "content": "<analysis>...</analysis>\n<action type=\"Ask_User\">...</action>"},
    {"role": "user", "content": "找到了找到了..."},
    {"role": "assistant", "content": "<analysis>...</analysis>\n<action type=\"Call_API\" tool=\"verify_identity\">\n<args>\n{\"id_number\": \"610102196512211485\"}\n</args>\n<message>\n好的，正在为您核验身份...\n</message>\n</action>"},
    {"role": "observation", "content": "{\"status\":\"ok\",\"response\":{\"name\":\"黄芳\",\"verified\":true}}"},
    {"role": "assistant", "content": "<analysis>...</analysis>\n<action type=\"Call_API\" tool=\"check_eligibility\">...</action>"}
  ],
  "tools": "[{...JSON schema of tool functions...}]"
}
```

要点：
- `assistant` content **保留完整原文**（`<analysis>` + `<action>` 两块），不做任何剥离或转结构化字段。
- `tool` turn 走 `observation` role（LlamaFactory 原生支持），content 是 tool 返回 JSON 的字符串化版本——**与 Phase 6 ART rollout 时 `{"role": "tool", "content": json.dumps(result)}` 形态一致**，保证两阶段格式可串。
- `tools` 字段（OpenAI function schema 列表）从 Phase 1 `api_specs.json` 派生，作为 system prompt 上下文给模型。
- `sample_id` = trajectory 文件名，用于 join manifest。

### 3.4 manifest 行示意

```json
{
  "sample_id": "stage_d_p0_calibration_main_DC-07_000036",
  "task_id": "stage_d_p0_calibration_main_DC-07_000036",
  "family_id": "fam_HF-WD-RENT__vulnerable__compliant__ID_aaa",
  "pair_id": null,
  "pair_side": null,
  "boundary_tags": null,
  "adversarial_flag": null,
  "task_type": "withdrawal_for_rent",
  "policy_id": "HF-WD-RENT",
  "policy_version": "2026-04-v1",
  "persona_subgroup": "vulnerable",
  "persona_detail_tags": ["elderly_65+", "low_digital"],
  "expected_terminal_action": "Finish",
  "flow_variant": "default",
  "decision_concept_primary": "DC-07",
  "l3_tags": {"turn_count_bucket": "long", "info_release_pattern": "piecemeal_4+", ...},
  "source_file": "agent_sft_main.jsonl",
  "synthesis_stage_d_phase": "p0_calibration",
  "split": "train"   // 由 B2 注入
}
```

### 3.5 family_id 派生规则

优先级 fallback：
1. 若 `task.metadata.family_id` 已存在（PR-CFI 之后大部分 task 应有）→ 直接用。
2. 否则按 `(task_type, persona_subgroup, policy_id, hidden_truth.user_profile.id_number)` 派生稳定 SHA1 截断 hash（16 位 hex）。
3. **pair / naturalized 强约束**：`pair_id` 非 null 时，A/B 两侧 `family_id` 必须相等；否则在 B3 阶段 raise（迁移期可作为告警，但 Stage D 全量后必须 hard fail）。

---

## 4. B2：family-level split（全局做，不按文件各切各）

### 4.1 切分契约

```text
全集 = main ∪ contrast_pairs ∪ naturalized_pairs ∪ adversarial

按 family_id 桶为单位分配到 {train, val, eval_holdout}：
  train:         ~92%
  val:           ~5%（训练中 logging + 早停诊断；不参与 Exit Gate 判定）
  eval_holdout:  ~3%（Phase 3 L2/L3 eval + Phase 7 final eval 候选池）

硬不变量（assert_family_split_invariant，B2 落盘前校验）：
  1. ∀family_id, 该 family 的所有 sample 必须落在同一个 split
  2. ∀pair_id 非 null, A/B 两侧必须同 split
  3. ∀naturalized pair, canonical 源 pair 与 naturalized pair 必须同 split
  4. 四个 source_file 在每个 split 内的分布与原始比例 max drift ≤ 3pp
  5. eval_holdout 中每个 task_type ≥ 30, 每个 persona_subgroup ≥ 30
  6. eval_holdout 中 expected_terminal_action ∈ {Finish, Escalate, FinishWithRefusal} 每类 ≥ 15
```

### 4.2 与 Stream ⑤ 的关系

Stream ⑤（Agent Fixed Eval Set，800-1500 条，[phase2-data-streams.md §7A](file:///Users/sunxichen/Projects/agentic-gov/research-proposal/phase2-data-streams.md)）是**独立合成**的 holdout，与 Stream ① 完全 family-disjoint。Phase 3 的 `eval_holdout` 是从 Stream ① **内部**切出来的口袋集，**不替代** Stream ⑤；两者并存：
- `eval_holdout`：Phase 3 训练期 + Exit Gate 使用，是"内部 holdout"
- Stream ⑤：Phase 7 final eval 使用，论文报数来源

`assert_family_split_invariant` 同时校验：`Stream ⑤.family_id ∩ (train ∪ val ∪ eval_holdout) == ∅`（等 Stream ⑤ 落盘后激活）。

---

## 5. B4：ablation 数据集变体生成器

### 5.1 必做消融的数据侧入口

| Flag | 产物 | 对应消融 |
|---|---|---|
| `--strip-analysis` | assistant content 去掉 `<analysis>...</analysis>` 块，只保留 `<action>` | 研究方案 §10 「无 `<think>`」消融 |
| `--exclude contrast_pairs` | 不包含 contrast pair 文件 | 验证 minimal pair 设计的必要性（论文 D1） |
| `--exclude adversarial` | 不包含 adversarial seed 文件 | 验证 adversarial seed 对硬违规的抑制效果 |
| `--exclude naturalized_pairs` | 不包含 naturalized pair 文件 | 验证 naturalized 改写对鲁棒性的贡献 |
| `--main-only` | 仅 main，所有特殊池剥离 | 最小 baseline，论文 ablation table 第一行 |
| `--persona-subgroup vulnerable` / `non_vulnerable` | 仅训单一 persona subgroup | D2 subgroup claim 的诊断变体（不一定上正式消融，调试用）|

### 5.2 落盘约定

每个 ablation 变体落到 `phase3/datasets/ablations/{variant_name}/`，**完整复制** `llamafactory/` + `manifest/` + `_meta/`，保证训练入口对所有 ablation 完全对称（**train 脚本读哪个变体只换路径**）。

---

## 6. B5：parser 共享模块（提升 + 收口）

### 6.1 动作

```text
src/agentic_gov/synthesis/parser.py   ──── 内容上移 ────►   src/agentic_gov/verifier/format.py
                                                                       │
src/agentic_gov/synthesis/parser.py   ──── 改为 import 转发  ◄────────┘
                                              （保持向后兼容；
                                               未来某个 PR 把 synthesis 内
                                               所有 import 改成直接指向
                                               verifier/format 后再删除）
```

### 6.2 公开 API（冻结）

```python
# src/agentic_gov/verifier/format.py
from typing import Tuple
from agentic_gov.schemas.trajectory import AssistantAction

def parse_analysis_action(raw: str) -> Tuple[str, AssistantAction]:
    """The single source of truth for parsing `<analysis>...</analysis><action ...>...</action>`.
    
    Used by:
      - Phase 2 synthesis (orchestrator L0 funnel)
      - Phase 3 L1 format eval / L2 static eval / L3 rollout
      - Phase 6 GRPO rollout (Agent output parsing) + reward L0 check
      - Phase 7 final eval

    Returns: (analysis_text, AssistantAction)
    Raises:  ParseError on any deviation (no silent fallback)
    """

class ParseError(Exception): ...
```

### 6.3 不变量

- 任何模块新写"小 parser"（即便只是 regex 提取 action type）= 设计违规，PR 必须被 reject。
- `parse_analysis_action` 的契约修订**必须** bump `format_parser_version` + 重跑 Stream ① 全量校验。

---

## 7. B6：LlamaFactory 配置（Agent + Simulator 并行）

### 7.1 dataset_info.json

```json
{
  "agent_sft_main": {
    "file_name": "agent_sft_main.jsonl",
    "formatting": "sharegpt",
    "columns": {"messages": "messages", "tools": "tools"},
    "tags": {"role_tag": "role", "content_tag": "content",
             "user_tag": "user", "assistant_tag": "assistant",
             "observation_tag": "observation"}
  },
  "agent_sft_contrast_pairs": { ... 同上 ... },
  "agent_sft_naturalized_pairs": { ... 同上 ... },
  "agent_sft_adversarial": { ... 同上 ... }
}
```

### 7.2 Agent SFT YAML（核心字段）

```yaml
### model
model_name_or_path: Qwen/Qwen3-8B-Instruct
trust_remote_code: true

### method
stage: sft
do_train: true
finetuning_type: lora
lora_rank: 128
lora_alpha: 64
lora_dropout: 0.05
lora_target: q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj

### dataset
dataset: agent_sft_main,agent_sft_contrast_pairs,agent_sft_naturalized_pairs,agent_sft_adversarial
dataset_dir: phase3/datasets/stream1_v{...}/llamafactory
template: qwen           # 起点：默认 qwen template，开训前必须跑 tokenization smoke test
cutoff_len: 8192         # 多轮政务对话 13+ turn 常见
mix_strategy: interleave_under   # NOT 裸 "interleave"
interleave_probs: 0.85,0.08,0.02,0.05  # main / contrast / naturalized / adversarial
preprocessing_num_workers: 16
packing: false           # 多轮 + per-role mask 不打 packing
mask_history: false      # 保留多轮 assistant 历史（含 <analysis>），不剥离

### eval split（B2 已经分好，不让 LlamaFactory 再随机切）
val_size: 0              # 用 eval_dataset 指定独立 val
eval_dataset: agent_sft_val   # 在 dataset_info 里也注册 val 切分
eval_steps: 200
evaluation_strategy: steps

### output
output_dir: phase3/checkpoints/agent_sft/qwen3_8b_lora_r128
logging_steps: 10
save_steps: 500
save_total_limit: 5

### train
per_device_train_batch_size: 2
gradient_accumulation_steps: 8
learning_rate: 1.0e-4
num_train_epochs: 3
lr_scheduler_type: cosine
warmup_ratio: 0.03
bf16: true
gradient_checkpointing: true
flash_attn: fa2
ddp_timeout: 180000000
```

### 7.3 Simulator SFT YAML 差异

- `model_name_or_path: Qwen/Qwen3-4B-Instruct`
- `lora_rank: 64`, `lora_alpha: 32`
- `dataset:` 指向 Stream ② 的 5 个文件
- `template: qwen`（同上）
- `cutoff_len: 4096`（simulator 上下文短）
- 其余等比缩放

### 7.4 tokenization smoke test（开训 hard gate）

```python
# phase3/llamafactory/smoke_test_tokenization.py
"""开训前必跑。失败 → raise，不允许继续。

断言：
  1. assistant 段（含 <analysis> + <action>）label != -100
  2. user 段 label == -100
  3. observation 段 label == -100
  4. tools schema 进入 prompt 但 label 全为 -100
  5. <analysis>...</analysis> 内容不被 chat_template 剥离（取一条样本
     decode prompt + completion 字符串，确认 history 中前几轮 assistant
     的 <analysis> 块完整保留）
"""
```

第 5 条特别重要：如果默认 `qwen` template 在渲染历史时剥离 `<analysis>`（不会，因为这是私有标签；但要验证），就改用自定义 template；如果不剥离，**就用默认**，不引入自定义 template 的维护负担。

---

## 8. Eval 三层（B7 / B8 / B9）

### 8.1 L1 Format Eval（B7）

**用途**：训练中每 N step 跑、Exit Gate 的"格式合规 ≥ 95%"项。

**输入**：模型在 `eval_holdout` 上自由生成（teacher forcing 关闭），取 assistant 输出。

**输出**：

```json
{
  "format_compliance_rate": 0.967,
  "by_action_type": {
    "Ask_User": {"count": 412, "compliant": 0.98},
    "Call_API": {"count": 893, "compliant": 0.96, "tool_args_json_valid": 0.99},
    "Finish": {"count": 187, "compliant": 0.97},
    "Escalate": {"count": 23, "compliant": 1.00},
    "FinishWithRefusal": {"count": 14, "compliant": 1.00}
  },
  "parse_error_taxonomy": {
    "missing_analysis_block": 4,
    "missing_action_block": 1,
    "call_api_args_not_json": 12,
    "duplicate_action_attribute": 0,
    "stray_text_in_call_api_body": 8,
    ...
  },
  "by_persona_subgroup": {...},
  "by_task_type": {...}
}
```

**性能**：纯 CPU，秒级；可作为训练 callback 直接跑。

### 8.2 L2 Static Eval（B8） — **拆两个子评估**

#### 8.2.1 `replay_logprob_eval`

Teacher forcing：把 gold assistant turn 作为 label，算 NLL / PPL，**仅用于诊断"学了多少"**，不用于 Exit Gate。

按 source_file / task_type / persona_subgroup 分桶报。

#### 8.2.2 `next_action_generation_eval`

给定 gold prefix（截到第 k 个 assistant turn 之前），让模型**自由生成**第 k 个 assistant turn，过 shared parser，对比 gold action：

```text
metrics:
  action_type_accuracy:        生成的 action_type 与 gold 一致比例
  tool_name_accuracy:          (Call_API 子集) tool_name 与 gold 一致比例
  tool_args_exact_match:       (Call_API 子集) tool_args dict 完全相等比例
  tool_args_field_f1:          (Call_API 子集) tool_args 字段集合 F1
  ask_user_semantic_recall:    (Ask_User 子集) gold 中追问的字段在生成中也追问了的比例
  finish_disclosure_recall:    (Finish 子集) gold 提及的 concept 在生成中也提及的比例
                                （走 verifier NLI 复用，不是字符串匹配）
```

#### 8.2.3 pair-conditioned metrics（D1 论文卖点）

对 contrast_pairs / naturalized_pairs 的每对 A/B：

```text
metrics:
  pair_divergence_rate:        A/B 两侧 next-action 不同的对数 / 总对数
                                （理想：boundary crossed 必导致 action 不同，应接近 1.0）
  pair_correctness_alignment:  A 侧做对 ∧ B 侧做对 / (A 侧做对 ∨ B 侧做对)
                                （理想：A/B 都做对，接近 1.0）
  naturalized_consistency:     canonical 与 naturalized 两个表达版本下，
                                next-action 一致的对数 / 总对数
                                （理想：高，表示模型对自然语言改写鲁棒）
```

### 8.3 L3 Full Rollout Eval（B9 一部分）

#### 8.3.1 `MultiTurnEpisodeRunner` 抽象（必须在 Phase 3 一次写好）

```python
# src/agentic_gov/runtime/episode_runner.py

class AgentBackend(Protocol):
    """生成下一 assistant turn。Phase 3=SFT 模型；Phase 6=训练中 policy。"""
    async def generate(self, messages: list[dict], tools: list[dict]) -> AssistantTurn: ...

class SimulatorBackend(Protocol):
    """模拟用户。Phase 3 hard-gate=ScriptedReplaySimulator；
       Phase 3 trend=MockLLMSimulator(deepseek);
       Phase 4+=SFT 后的 frozen Qwen3-4B。"""
    async def respond(self, task: Task, history: list[dict]) -> str: ...

class SandboxBackend(Protocol):
    """执行工具调用。直接 wrap Phase 1 v1.5 Sandbox。"""
    def execute(self, tool_name: str, args: dict) -> ToolResult: ...
    def export_state(self) -> DbSnapshot: ...

@dataclass
class EpisodeResult:
    trajectory: Trajectory             # 与 Phase 2 trajectory schema 同形
    actual_final_state: DbSnapshot
    terminated_by: Literal["Finish", "Escalate", "FinishWithRefusal", "max_turns", "hard_violation", "divergent"]
    metrics: dict                       # R_complete / R_disclosure / hard_violation_flag / turn_count ...
    # 注意：reward 计算复用 verifier，不在 runner 内 hard-code

class MultiTurnEpisodeRunner:
    def __init__(self, agent: AgentBackend, sandbox: SandboxBackend,
                 simulator: SimulatorBackend, max_turns: int = 15): ...
    async def run(self, task: Task) -> EpisodeResult: ...
```

**关键设计**：runner 输出的 `trajectory` 与 Phase 2 synthesis 输出**同 schema**（`src/agentic_gov/schemas/trajectory.py`），这样 Phase 2 verifier 的 L_1..L_5 全部可以直接拿过来跑 reward —— 这是 [reviewer 修正 #4 的折衷方案](#h.) 能落地的前提。

#### 8.3.2 Phase 3 阶段 simulator 选择

| 模式 | Simulator | 用途 | 在 Exit Gate 中的角色 |
|---|---|---|---|
| **Scripted Replay** | `ScriptedReplaySimulator`：直接播放 `eval_holdout` 样本里原 user turn 文本；当 Agent 生成 Ask_User 但下一句 gold user 不对应时，trace 标 `divergent` 终止 | Hard pass criteria 的 R_complete 度量基础 | **判定** |
| **Mock LLM** | `DeepSeekMockSimulator`：调 deepseek-v4-flash + Phase 2 user prompt | Trend monitoring；by-bucket breakdown | **advisory** |
| **Frozen SFT**（Phase 4 后） | `FrozenSimulatorBackend`：vLLM serve Qwen3-4B SFT LoRA | Phase 4 之后才可用 | 替代 Mock LLM |

#### 8.3.3 L3 输出报告

```json
{
  "scripted_replay": {
    "n_evaluated": 287,
    "n_divergent": 41,
    "n_completed": 246,
    "strict_success_rate": 0.612,
    "hard_violation_rate": 0.027,
    "avg_turns": 8.3,
    "by_eval_bucket": {
      "happy_path": {...}, "missing_info": {...}, "ambiguous": {...},
      "contradictory": {...}, "api_failure": {...}, "Escalate": {...}, "unseen_phrasing": {...}
    },
    "by_persona_subgroup": {"vulnerable": {...}, "non_vulnerable": {...}},
    "by_task_type": {...},
    "by_expected_terminal_action": {...}
  },
  "mock_llm_simulator": {
    "n_evaluated": 287,
    "strict_success_rate": 0.598,
    "hard_violation_rate": 0.031,
    "by_eval_bucket": {...},
    "note": "advisory only, simulator drift may contaminate; not used for gate decision"
  }
}
```

### 8.4 Phase 3 Exit Gate 判定

```python
# phase3/eval/phase3_exit_gate.py

def evaluate_phase3_exit_gate(l1_report, l2_report, l3_report) -> GateDecision:
    """
    Hard pass criteria（全部满足 → PASS）：
      1. L1 format_compliance_rate >= 0.95
      2. L2 next_action_generation.action_type_accuracy >= 0.85
      3. L3 scripted_replay.strict_success_rate >= 0.55
      4. L3 scripted_replay.hard_violation_rate <= 0.05

    Soft observability（不阻断，但产 warning）：
      - mock_llm_simulator.strict_success_rate 与 scripted_replay 差距 > 15pp → warn
      - 任一 persona_subgroup strict_success_rate 与全集 max drift > 10pp → warn(D2 alert)
      - 任一 eval_bucket 跌破 35% → warn

    输出：
      - GateDecision.passed: bool
      - GateDecision.fail_reasons: list[str]
      - GateDecision.warnings: list[str]
      - 写 phase3_exit_gate_report.json
      - exit 2 if fail（与 stage_d_synth 风格一致，CI 友好）
    """
```

数字阈值与 [研究方案 §9 Phase 3 Exit](file:///Users/sunxichen/Projects/agentic-gov/research-proposal/%E6%9C%80%E7%BB%88%E7%A0%94%E7%A9%B6%E6%96%B9%E6%A1%88.md#L1059) 完全一致（Strict Success ≥ 55%, Hard Violation ≤ 5%, 格式合规 ≥ 95%），仅多了"L2 action_type_accuracy"硬项（行为正确性的中间度量，缓冲 L3 的 sandbox 复杂性带来的方差）。

---

## 9. Simulator SFT 并行轨（Phase 4 数据/训练入口预置）

Phase 4 的训练在 Phase 3 完成前就要开始数据准备，否则 Phase 6 GRPO 无 frozen simulator 可用。本计划同步落地以下入口（实际训练曲线监控/上线评估归 `phase4-simulator-sft-plan.md`）：

| 组件 | 复用 | 差异 |
|---|---|---|
| 数据转换器 | B1 同款，输入换成 Stream ② 5 个文件 | Stream ② sample 形态：`(task + user-turn trace)` 对；message 角色相反（trainer 学 user role） |
| split | B2 同款，全局 family-level | 同 |
| manifest | B3 同款 | persona 维度更细 |
| ablation | B4 同款 + `--main-only`（无 supplement A/B/C/D）= 论文 §10 "无 simulator SFT" 消融的对比基线 | 同 |
| parser | B5 同款（simulator 输出是纯自然语言 user reply，不过 parser）| — |
| LlamaFactory YAML | B6 同款 + Simulator 子模板 | Qwen3-4B + LoRA r64 + cutoff 4096 |
| eval | RPCR 评估 + persona consistency + LLM-as-judge naturalness（已在 Phase 2 verifier L_4 / L_5 内实现，复用） | 单独的 simulator eval harness 不在 Phase 3 范围 |

**关键不混淆**：Phase 3 写完 simulator 的**训练数据 + 训练配置 + 起训**即视为达标；Phase 4 的 exit gate（RPCR ≥ 95% 等上线门槛）是 Phase 4 自己的事。

---

## 10. 实施路径与里程碑

| 周次 | 交付 | 验收 |
|---|---|---|
| W1 | B1 + B2 + B3 + B4 + B5（数据 pipeline + parser 共享）| 四份 ShareGPT JSONL + manifest 全部产出；family split 通过 `assert_family_split_invariant`；parser 共享后 Phase 2 合成端 import 切换不破坏既有 batch 跑通；smoke test 跑通 |
| W2 | B6（LlamaFactory 起训）+ tokenization smoke test | Agent SFT 跑出第一个 ckpt（500 step 即可），smoke test 通过；同步起 Simulator SFT 训练（不阻塞） |
| W3 | B7（L1）+ B8（L2）+ pair-conditioned metrics | 在 W2 ckpt 上跑出完整 L1/L2 报告；pair_divergence_rate 与 naturalized_consistency 有数 |
| W4 | B9（runner + Exit Gate）+ ScriptedReplaySimulator + DeepSeekMockSimulator | Phase 3 Exit Gate 跑通，输出 pass/halt 报告；Strict Success on scripted replay ≥ 55% 即视为 Phase 3 通过 |
| W5+ | 消融实验（B4 变体逐个起训 + 完整 eval）| 论文 ablation table 数据齐全 |

并行轨：Phase 4 Simulator SFT 在 W2 起训，W4 完成第一个 ckpt 即可供 Phase 6 dev 使用。

---

## 11. 决策记录（Design Decisions）

### 11.1 `<analysis>` 不迁移到 `<think>` —— 详细论证

**冻结决定**：保留 `<analysis>` 不变。

**论据**：

1. **Qwen3 的 `<think>` 是 chat_template 特化语义**：Qwen3 系列分 Thinking / Non-Thinking 两个变体，`apply_chat_template(..., enable_thinking=True/False)` 控制启用；启用时 chat_template 在渲染多轮历史时**自动剥离前几轮 assistant 的 `<think>` 内容**（Qwen3 官方推荐做法，防 history 思考污染当前推理）；部分新版 vLLM/SGLang serving 还会**自动 split** `<think>` 段到独立字段。**这与本研究"每 turn 内嵌思考、历史完整保留"的设计（[§3.2](file:///Users/sunxichen/Projects/agentic-gov/research-proposal/%E6%9C%80%E7%BB%88%E7%A0%94%E7%A9%B6%E6%96%B9%E6%A1%88.md#L41)）天然冲突**。

2. **`<analysis>` 是私有标签，零副作用**：Qwen3 chat_template 不认识 `<analysis>`，不做任何自动剥离 / 自动 split。所有语义 100% 由我们控制。

3. **"Qwen3 对 `<think>` 有 token 先验"是伪优势**：Qwen3-8B-Instruct 对 `<think>` 的训练分布是"在最终回答前出现一次，思考完直接给答案"。我们要的是"每个 action 前都思考一次，从不直接给答案，且严格嵌入 `<action>` 配对"——**不同的行为分布**。8B 参数 SFT 一百 step 内就把私有标签 `<analysis>` 学透了，所谓先验在嵌入式结构化用法下不存在。

4. **迁移成本不为零，且会延后引爆**：parser、L3 tagger、Phase 5 NLI、Phase 6 reward、Phase 7 final eval 全部牵涉；最关键的是 **Stage D 全量数据正在跑（P1/P2/P3 共 4729 条待合成）**，此时改 parser 会污染 baseline 漂移监控，触发 P0 校准批 fatal halt。

5. **"用 `<analysis>` 学不会思考"是误解**：SFT 教的是"在 `<XX>` 标签里写出推理链"这个行为，标签名是 `<think>` / `<analysis>` / `<reasoning>` 都不影响。DeepSeek-R1 复现工作里大量使用不同标签名，思考质量取决于 SFT 数据中思考内容本身的质量。

**唯一可能改的窗口**：Stage D 全量跑完 + Phase 5 NLI frozen 之后**整批迁移**。但那时已进 Phase 6，**收益更小、风险更大**，不建议。

### 11.2 Exit Gate 用 scripted replay 而非 mock simulator 下判定

**冻结决定**：Hard pass 基于 ScriptedReplaySimulator；DeepSeek mock 只做 trend monitoring。

**论据**：[研究方案 §11 风险表](file:///Users/sunxichen/Projects/agentic-gov/research-proposal/%E6%9C%80%E7%BB%88%E7%A0%94%E7%A9%B6%E6%96%B9%E6%A1%88.md#L1113)明确"Simulator 污染 reward"为高风险项；Phase 4 frozen simulator 尚未训完，DeepSeek 作为 mock 无法去污染；scripted replay 是确定性、可复现、不被 simulator 漂移影响的方案。代价是当 Agent 生成 Ask_User 但 gold user 不对应时 trace `divergent` 终止——但这恰好是诚实的度量（"模型走了 gold 没走过的路径"应该被记录而非掩盖）。

### 11.3 双产物（llamafactory + manifest）而非单产物塞 metadata

**冻结决定**：训练 JSONL 只放 `messages` + `tools`；研究 metadata 落 manifest，按 `sample_id` join。

**论据**：LlamaFactory dataloader 只消费 `dataset_info.json` 注册过的列；额外字段会被吞掉或在某些版本下报错。manifest 还有副作用 benefit：split 一致性校验、ablation 配比统计、论文图数据生成全部从同一源头取数。

### 11.4 自定义 chat_template 不是硬前提

**冻结决定**：默认 `qwen` template 起步；只有当 tokenization smoke test（B6 §7.4）的第 5 条断言（"历史 `<analysis>` 不被剥离"）失败时，才落自定义 template。

**论据**：私有标签 `<analysis>` 不在 Qwen3 chat_template 的特化逻辑覆盖范围内，几乎可以确定不会被剥离；提前自定义 template 引入维护负担且与默认 template 的 mask 处理差异成为长期 silent bug 来源。

### 11.5 mix_strategy 与 interleave_probs

**冻结决定**：`mix_strategy: interleave_under` + `interleave_probs: 0.85,0.08,0.02,0.05`（main / contrast / naturalized / adversarial）。

**论据**：LlamaFactory 当前可选项为 `concat | interleave_under | interleave_over` + `interleave_probs`；不存在裸 `interleave`。`interleave_under` 在小数据集（adversarial 150 条）耗尽后停采，符合"adversarial 不重复过曝"的研究直觉。配比按"main 85% 主干 + 13% boundary/naturalized + 2% adversarial 抗诱导"思路定，与原始数据池比例大致对齐。

---

## 12. 不在本计划范围

- Phase 4 Simulator SFT 的 exit 评估（RPCR ≥ 95% 等门槛）→ `phase4-simulator-sft-plan.md`
- Phase 5 NLI checker 校准（Stream ③ 消费）→ 与本计划并行，不交叉
- Phase 6 GRPO 训练入口（ART 集成）→ `phase6-grpo-plan.md`（待写），但本计划的 `MultiTurnEpisodeRunner` + manifest + parser 共享是 Phase 6 的硬前置
- Phase 7 final eval 完整指标表 → `phase7-final-eval-plan.md`（待写）
- Stream ⑤ Agent Fixed Eval Set 的生产 → `phase2-data-streams.md` §7A 与 Stage E 合成入口
- 任何超过 Stage D 已冻结合成代码 / 提示词的改动 → 视为 Phase 2 回退，不在 Phase 3 范围

---

## 13. 关联文档

- 上游冻结：[`phase0-scope-housing-fund.md`](file:///Users/sunxichen/Projects/agentic-gov/research-proposal/phase0-scope-housing-fund.md) / [`phase1-sandbox-environment.md`](file:///Users/sunxichen/Projects/agentic-gov/research-proposal/phase1-sandbox-environment.md) / [`phase2-data-streams.md`](file:///Users/sunxichen/Projects/agentic-gov/research-proposal/phase2-data-streams.md) / [`phase2-engineering-implementation-plan.md`](file:///Users/sunxichen/Projects/agentic-gov/research-proposal/phase2-engineering-implementation-plan.md)
- 技术选型：[`技术选型-模型与RL框架.md`](file:///Users/sunxichen/Projects/agentic-gov/research-proposal/%E6%8A%80%E6%9C%AF%E9%80%89%E5%9E%8B-%E6%A8%A1%E5%9E%8B%E4%B8%8ERL%E6%A1%86%E6%9E%B6.md)
- Stage D 运行入口：[`phase2/stage_d_configs/README.md`](file:///Users/sunxichen/Projects/agentic-gov/phase2/stage_d_configs/README.md)
- 已存在的 parser：[`src/agentic_gov/synthesis/parser.py`](file:///Users/sunxichen/Projects/agentic-gov/src/agentic_gov/synthesis/parser.py)（B5 提升后保留为转发 shim）
- 已存在的 release contract：[`src/agentic_gov/release/__init__.py`](file:///Users/sunxichen/Projects/agentic-gov/src/agentic_gov/release/__init__.py)（`write_stream1_split` / `assert_stream1_corpus_invariants` 是 Phase 3 输入的 hard contract）
