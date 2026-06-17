# ADR: Phase 6 ART route-0 seed 必须在目标 ART/vLLM 环境内 merge 并验收

> 日期: 2026-06-14  
> 状态: **Accepted**  
> 影响范围: `phase6/art/seed_checkpoint.py`、`phase6/art/seed_verify_l3.py`、`scripts/phase6_seed_parity_autodl.sh`、Phase 6 GRPO 训练启动配置  
> 相关: `research-proposal/phase6-grpo-art-integration-spec.md` §4.4、`docs/experiment-notes/014-phase6-a4-art-seed-parity-target-env-merge.md`、`docs/experiment-notes/012-train-infer-render-skew-tokendiff-jinja-fix.md`

---

## 背景

Phase 6 A4 需要把 Phase 3 Agent SFT LoRA `checkpoint-720` 带入 ART GRPO 起点。首选路线 0 是：

```text
Qwen3-8B base + checkpoint-720 LoRA
  → merge 成 full HF model
  → 作为 ART TrainableModel.base_model
  → GRPO 在其上训练新的 RL LoRA
```

理论上，`base + LoRA` 与 `merged full model` 应近似等价。但实际 A4 seed parity 初始失败：旧 `merged_lf` 在 L3 scripted replay 中出现大量 format failure，且 ART candidate 明显低于 baseline。

---

## 决策

**Route 0 仍采用，但 merged seed artifact 必须满足以下约束：**

1. **在最终 ART/vLLM 目标环境内 merge。**  
   对当前项目，即使用 `/root/autodl-tmp/conda_envs/agentic-gov-art` 中的 `torch/transformers/peft` 栈执行 merge。
2. **使用修正后的 qwen LF-equivalent chat template。**  
   即覆盖 `chat_template.jinja` 并同步 `tokenizer_config.json["chat_template"]` 为：
   ```text
   phase3/llamafactory/chat_template.qwen_lf_equivalent.jinja
   ```
3. **规范化 tokenizer config。**  
   删除 list 型 `extra_special_tokens`，避免当前 Transformers tokenizer loader 报：
   ```text
   AttributeError: 'list' object has no attribute 'keys'
   ```
4. **目标环境内验收。**  
   至少跑：
   - prompt token diff；
   - ART env 下 HF logits parity；
   - normal vLLM + merged L3；
   - ART vLLM + merged L3。
5. **不得把 base/LLaMA-Factory 环境下的 export/HF parity 当作 ART seed 通过证据。**  
   它只能作为辅助诊断，不能替代目标环境验收。

当前 accepted artifact：

```text
/root/autodl-tmp/checkpoints/agent_sft/qwen3_8b_lora_r128/merged_artenv_peft_20260614_180212
```

明确废弃作为 Phase 6 route-0 seed 的 artifact：

```text
/root/autodl-tmp/checkpoints/agent_sft/qwen3_8b_lora_r128/merged_lf
/root/autodl-tmp/checkpoints/agent_sft/qwen3_8b_lora_r128/merged_lf_export_20260614_172923
```

---

## 证据

详见实验记录：

```text
docs/experiment-notes/014-phase6-a4-art-seed-parity-target-env-merge.md
```

关键结果：

### 旧/异环境 artifact 失败

旧 `merged_lf` 在 `agentic-gov-art` env 下 HF logits parity：

| task | max_abs | mean_abs | rmse |
|---|---:|---:|---:|
| `stage_b_main_DC-01_00118` | 6.578125 | 1.1907619 | 1.4868098 |
| `stage_d_p3_main_main_DC-05_000424` | 8.3984375 | 1.9079970 | 2.2615158 |

normal vLLM + old merged L3：

```text
strict_success = 0.625
hard_violation = 0.34375
```

LLaMA-Factory/base 环境导出的 `merged_lf_export_20260614_172923` 在 base env 下 HF parity 改善，但在 ART env 下仍回到上述坏水平，并且 L3 输出与旧 `merged_lf` 逐字节相同。

### ART env merge 通过

ART env 内 merge artifact：

```text
merged_artenv_peft_20260614_180212
```

ART env HF logits parity：

| task | max_abs | mean_abs | rmse | argmax_equal |
|---|---:|---:|---:|---|
| `stage_b_main_DC-01_00118` | 0.65625 | 0.1279071 | 0.1582424 | true |
| `stage_d_p3_main_main_DC-05_000424` | 0.6875 | 0.1059376 | 0.1355917 | true |

Final A4 L3 (`phase6/runs/seed_parity_artenv_merge_full_20260614_180212`)：

| 路径 | strict_success | hard_violation |
|---|---:|---:|
| normal vLLM + base + LoRA | 0.84375 | 0.0 |
| normal vLLM + ART-env merged | 0.90625 | 0.0 |
| ART vLLM + ART-env merged | 0.90625 | 0.0 |

`normal merged` vs `ART merged`：

```text
strict_success delta = 0.0
hard_violation delta = 0.0
```

---

## 后果

### 正面

- Route 0 保留，仍是 Phase 6 GRPO 最干净的 SFT seed 方案。
- ART/vLLM seed parity 已有目标环境证据，后续 GRPO 结果可解释。
- 避免 route 1 adapter seeding / route 2 ART SFT warmup 的额外复杂性。

### 代价

- 不能把任意环境导出的 merged model 直接用于 ART。每个 seed artifact 必须记录 merge 环境和验收结果。
- 需要维护 ART env 的启动兼容 shim：
  - `load_in_4bit=False` 用于 A4 seed verify；
  - `AGENTIC_GOV_DISABLE_PEFT_TORCHAO=1` 禁用不兼容 torchao optional dispatcher。

### 操作约束

后续 Phase 6 route-0 训练/验证应默认：

```bash
export MERGED_AGENT=/root/autodl-tmp/checkpoints/agent_sft/qwen3_8b_lora_r128/merged_artenv_peft_20260614_180212
export AGENT_TOKENIZER=$MERGED_AGENT
export MERGED_TOKENIZER=$MERGED_AGENT
export AGENTIC_GOV_DISABLE_PEFT_TORCHAO=1
```

A4 deterministic eval：

```text
temperature = 0.0
top_p = 1.0
```

GRPO rollout：

```text
temperature ≈ 0.8~1.0
top_p ≈ 0.95
```
