# Experiment Note 014: Phase 6 A4 ART seed parity — 环境内 merge、三角对照与 route 0 放行

> 日期：2026-06-14  
> 阶段：Phase 6 A4 seed_checkpoint（`base+LoRA` vs `merged` vs `ART/vLLM+merged`）  
> 状态：**完成；route 0 accepted**  
> 相关：`research-proposal/phase6-grpo-art-integration-spec.md` §4.4、
> `research-proposal/adr-phase3-chat-template-qwen-not-qwen3.md`、
> `docs/experiment-notes/012-train-infer-render-skew-tokendiff-jinja-fix.md`、
> `phase6/art/seed_verify_l3.py`、`phase6/art/seed_parity_debug.py`、
> `scripts/phase6_seed_parity_autodl.sh`

---

## 1. 一句话结论

A4 route 0（把 Phase 3 `checkpoint-720` LoRA merge 进 Qwen3-8B，作为 ART `base_model`）**可以继续采用**，但有一个硬约束：

> **merge 必须在最终 ART/vLLM 目标环境（`agentic-gov-art`）内完成，并用修正后的 qwen LF-equivalent jinja。**

旧的 `merged_lf` 以及在 base/LLaMA-Factory 环境导出的 `merged_lf_export_20260614_172923`，在 `agentic-gov-art` 环境下都不能作为 A4 可信 seed。
最终 accepted seed 是：

```text
/root/autodl-tmp/checkpoints/agent_sft/qwen3_8b_lora_r128/merged_artenv_peft_20260614_180212
```

最终三角对照（`phase6/runs/seed_parity_artenv_merge_full_20260614_180212`）结果：

| 路径 | strict_success | hard_violation | divergent | completed |
|---|---:|---:|---:|---:|
| normal vLLM + base + LoRA | 0.84375 | 0.0 | 3 | 29 |
| normal vLLM + ART-env merged | 0.90625 | 0.0 | 1 | 31 |
| ART vLLM + ART-env merged | 0.90625 | 0.0 | 2 | 30 |

`normal merged` 与 `ART merged` 的关键指标完全一致：

```text
strict_success delta = 0.0
hard_violation delta = 0.0
```

因此最初观察到的 `baseline > candidate` 不是样本量问题，也不是 ART/GRPO 理论问题，而是**坏 merged artifact + export/eval 环境不一致**造成的。

---

## 2. 背景：A4 要证明什么

`research-proposal/phase6-grpo-art-integration-spec.md` §4.4 规定 route 0：

```text
Qwen3-8B base + Phase 3 SFT LoRA checkpoint-720
  → merge 成 full model
  → 作为 ART TrainableModel.base_model
  → RL 在其上训练新 LoRA
```

A4 的判据不是“candidate 是否绝对高”，而是证明：

```text
normal vLLM + base + LoRA
≈ normal vLLM + merged full model
≈ ART vLLM + merged full model
```

只有这条链路成立，后续 GRPO 的 seed 才能解释为“Phase 3 SFT 起点”。否则后续训练结果会混入 seed 损坏、template skew、serving skew 等混淆源。

---

## 3. 调查方法：四层三角定位

本轮排查使用了四类信号，从最便宜到最接近目标运行态：

1. **prompt token diff**  
   检查 `base tokenizer`、`agent/merged tokenizer`、`enable_thinking` 变体是否有渲染 skew。
2. **HF logits parity**  
   在同一 Python 环境内比较：
   ```text
   HF AutoModel(base) + PeftModel(checkpoint-720)
   vs
   HF AutoModel(merged full model)
   ```
3. **normal vLLM L3**  
   比较：
   ```text
   vLLM base+LoRA
   vs
   vLLM merged full model
   ```
4. **ART vLLM L3**  
   比较：
   ```text
   normal vLLM merged
   vs
   ART LocalBackend OpenAI server merged
   ```

关键产物：

```text
phase6/runs/seed_parity_debug/
phase6/runs/seed_parity_lf_export_20260614_172923/
phase6/runs/seed_parity_artenv_merge_20260614_180212/
phase6/runs/seed_parity_artenv_merge_full_20260614_180212/
```

---

## 4. 过程与定位

### 4.1 第一轮：旧 `merged_lf` candidate 明显退化

初始实验中：

```text
baseline:  normal vLLM + base + LoRA
candidate: ART vLLM +旧 merged_lf
```

观察到 candidate 明显退化并出现 format failure。随后补齐三角对照：

```text
phase6/runs/seed_parity_debug/
```

核心结果：

| 路径 | strict_success | hard_violation |
|---|---:|---:|
| normal vLLM + base + LoRA | 0.84375 | 0.0 |
| normal vLLM +旧 merged_lf | 0.625 | 0.34375 |
| ART vLLM +旧 merged_lf | 0.71875 | 0.125 |

这一步把问题从“ART candidate 为什么低”切成：

```text
normal vLLM + merged 已经坏了
→ ART 不是唯一根因
→ merge artifact 本身可疑
```

### 4.2 prompt token diff 排除 jinja 路径错误

`phase6/runs/seed_parity_debug/prompt_token_diff.json`：

```json
{
  "agent_vs_merged_all_identical": true,
  "base_vs_merged_all_identical": false,
  "enable_thinking_false_changes_any": false,
  "n_prefixes": 11
}
```

解释：

- `agent_tokenizer == merged_tokenizer`：baseline 和 candidate 实际使用的修正 jinja 一致。
- `base_tokenizer != merged_tokenizer`：base 原始 jinja 与修正版不同，这是预期，用来证明 baseline 不能回退到 base tokenizer。
- 没有发现新的 prompt token skew。

所以旧 `merged_lf` 的退化不是 note 012 那类 jinja skew。

### 4.3 旧 `merged_lf` 在 ART env 下 HF logits parity 很差

旧 `merged_lf` 的 ART env HF parity：

| task | max_abs | mean_abs | rmse | argmax_equal |
|---|---:|---:|---:|---|
| `stage_b_main_DC-01_00118` | 6.578125 | 1.1907619 | 1.4868098 | true |
| `stage_d_p3_main_main_DC-05_000424` | 8.3984375 | 1.9079970 | 2.2615158 | true |

这说明在目标环境中：

```text
HF base+LoRA != HF merged_lf
```

即使首 token argmax 恰好相同，logit 分布已显著偏移，多轮 greedy rollout 中会迅速放大为格式失败。

### 4.4 LLaMA-Factory export：base 环境 parity 好，但 ART 环境 parity 坏

随后用 LLaMA-Factory export 得到：

```text
/root/autodl-tmp/checkpoints/agent_sft/qwen3_8b_lora_r128/merged_lf_export_20260614_172923
```

并应用固定后处理：

- 覆盖 `chat_template.jinja` 为 `phase3/llamafactory/chat_template.qwen_lf_equivalent.jinja`
- 同步 `tokenizer_config.json["chat_template"]`
- 删除 list 型 `extra_special_tokens`，避免：
  ```text
  AttributeError: 'list' object has no attribute 'keys'
  ```

在 **base/LLaMA-Factory 环境**中，HF logits parity 明显改善：

| task | max_abs | mean_abs | rmse | argmax_equal |
|---|---:|---:|---:|---|
| `stage_b_main_DC-01_00118` | 0.71875 | 0.1288760 | 0.1612586 | true |
| `stage_d_p3_main_main_DC-05_000424` | 0.71875 | 0.1060612 | 0.1331475 | true |

但切到 **`agentic-gov-art` 环境**复测，同一 export 又回到坏水平：

| task | max_abs | mean_abs | rmse | argmax_equal |
|---|---:|---:|---:|---|
| `stage_b_main_DC-01_00118` | 6.578125 | 1.1907619 | 1.4868098 | true |
| `stage_d_p3_main_main_DC-05_000424` | 8.3984375 | 1.9079970 | 2.2615158 | true |

并且 `normal vLLM + LF export merged` 的 L3 输出与旧坏 `merged_lf` **逐字节相同**：

```text
sha256(old normal merged detail) == sha256(new LF export normal merged detail)
```

结论：

> base 环境下的 export/HF parity 不能外推到 ART/vLLM 目标环境。A4 seed 必须在目标环境内验证。

### 4.5 ART env 内 PEFT merge 修复问题

随后在 `agentic-gov-art` 环境内重新用 HF/PEFT merge：

```text
/root/autodl-tmp/checkpoints/agent_sft/qwen3_8b_lora_r128/merged_artenv_peft_20260614_180212
```

关键操作：

- 使用 `agentic-gov-art` 的 `torch/transformers/peft` 栈执行 `PeftModel.merge_and_unload()`。
- 保存 full model safetensors。
- 覆盖 qwen LF-equivalent jinja。
- 同步 `tokenizer_config.json["chat_template"]`。
- 删除 list 型 `extra_special_tokens`。
- 写入 manifest，标记该 artifact 来源。

ART env HF logits parity 恢复：

| task | max_abs | mean_abs | rmse | argmax_equal |
|---|---:|---:|---:|---|
| `stage_b_main_DC-01_00118` | 0.65625 | 0.1279071 | 0.1582424 | true |
| `stage_d_p3_main_main_DC-05_000424` | 0.6875 | 0.1059376 | 0.1355917 | true |

### 4.6 normal vLLM merged L3 恢复

Run：

```text
phase6/runs/seed_parity_artenv_merge_20260614_180212/
```

`normal vLLM + merged_artenv_peft_20260614_180212` 对比 baseline：

| 路径 | strict_success | hard_violation | divergent | completed |
|---|---:|---:|---:|---:|
| normal vLLM + base + LoRA | 0.84375 | 0.0 | 3 | 29 |
| normal vLLM + ART-env merged | 0.90625 | 0.0 | 1 | 31 |

只有 2 个 per-task diff，且都是 baseline divergent、candidate 成功。

### 4.7 ART vLLM merged L3 最终通过

最终一键脚本 run：

```text
phase6/runs/seed_parity_artenv_merge_full_20260614_180212/
```

结果：

#### baseline vs normal merged

```text
compare_original_lora_vs_normal_merged.json
```

| 路径 | strict_success | hard_violation | divergent | completed |
|---|---:|---:|---:|---:|
| normal vLLM + base + LoRA | 0.84375 | 0.0 | 3 | 29 |
| normal vLLM + ART-env merged | 0.90625 | 0.0 | 1 | 31 |

#### baseline vs ART merged

```text
compare_original_lora_vs_art_merged.json
```

| 路径 | strict_success | hard_violation | divergent | completed |
|---|---:|---:|---:|---:|
| normal vLLM + base + LoRA | 0.84375 | 0.0 | 3 | 29 |
| ART vLLM + ART-env merged | 0.90625 | 0.0 | 2 | 30 |

#### normal merged vs ART merged

```text
compare_normal_merged_vs_art_merged.json
```

| 路径 | strict_success | hard_violation | divergent | completed |
|---|---:|---:|---:|---:|
| normal vLLM + ART-env merged | 0.90625 | 0.0 | 1 | 31 |
| ART vLLM + ART-env merged | 0.90625 | 0.0 | 2 | 30 |

`normal merged` 与 `ART merged`：

```text
strict_success delta = 0.0
hard_violation delta = 0.0
```

---

## 5. 运行期问题与工程修复

### 5.1 Unsloth 4bit 在线解析导致 HF timeout

ART 0.5.17 的默认 model config 会设置：

```python
load_in_4bit=True
```

A4 seed verify 是本地 full merged model 的 inference-only 验证，不需要 4bit。默认 4bit 会触发 Unsloth 尝试解析/下载 4bit 资源，导致：

```text
TimeoutError: Unsloth: HuggingFace seems to be down after trying for 120 seconds
```

修复：`phase6/art/seed_verify_l3.py` 的 `art-l3` 默认传入：

```python
extra_init_args={"load_in_4bit": False}
```

并新增可选开关：

```bash
--art-load-in-4bit
```

只有显式传入时才启用 4bit。

### 5.2 PEFT torchao optional dispatcher 与 ART venv 不兼容

ART venv 组合：

```text
torch 2.10.0+cu128
torchao 0.15.0
peft 期望 torchao >0.16.0
```

PEFT 的 optional torchao LoRA dispatcher 会在 fallback 前 raise：

```text
ImportError: Found an incompatible version of torchao. Found version 0.15.0, but only versions above 0.16.0 are supported
```

修复：新增 repo-local `sitecustomize.py`，在显式设置：

```bash
AGENTIC_GOV_DISABLE_PEFT_TORCHAO=1
```

时 monkeypatch：

```python
peft.import_utils.is_torchao_available = lambda: False
peft.tuners.lora.torchao.is_torchao_available = lambda: False
```

`sitecustomize.py` 会被 Python 和 vLLM/ART 子进程自动 import（前提是 repo root 在 `PYTHONPATH`），因此能覆盖 worker 子进程。`scripts/phase6_seed_parity_autodl.sh` 默认设置该环境变量。

### 5.3 可忽略 warning

本轮出现但不阻塞的 warning：

- LiteLLM 下载 cost map 失败：回退本地备份，与模型输出无关。
- Unsloth import order warning：对当前 A4 inference-only seed verify 不构成阻塞；正式训练可再评估 import 顺序。
- torchao cpp extension warning：只要 PEFT torchao dispatcher 已禁用，不影响 seed verify。

---

## 6. 最终判据与结论

A4 route 0 的 accept 条件：

1. prompt 渲染无新 skew；
2. 目标 ART env 内 HF logits parity 不出现大幅偏移；
3. `normal vLLM + merged` 不低于 `normal vLLM + base+LoRA`，且 hard violation 不升高；
4. `ART vLLM + merged` 与 `normal vLLM + merged` 指标一致或无系统性退化。

`merged_artenv_peft_20260614_180212` 满足上述条件。

因此结论：

> **Route 0 accepted.** Phase 6 GRPO 可使用 `merged_artenv_peft_20260614_180212` 作为 ART `base_model`，在其上训练新的 RL LoRA。

同时废弃以下 artifact 作为 A4 seed：

```text
/root/autodl-tmp/checkpoints/agent_sft/qwen3_8b_lora_r128/merged_lf
/root/autodl-tmp/checkpoints/agent_sft/qwen3_8b_lora_r128/merged_lf_export_20260614_172923
```

---

## 7. 后续操作约束

后续 Phase 6 脚本应设置：

```bash
export MERGED_AGENT=/root/autodl-tmp/checkpoints/agent_sft/qwen3_8b_lora_r128/merged_artenv_peft_20260614_180212
export AGENT_TOKENIZER=$MERGED_AGENT
export MERGED_TOKENIZER=$MERGED_AGENT
export AGENTIC_GOV_DISABLE_PEFT_TORCHAO=1
```

A4 deterministic eval 继续使用：

```text
temperature = 0.0
top_p = 1.0
```

GRPO train rollout 应使用采样以获得 group 内多样性：

```text
temperature ≈ 0.8~1.0
top_p ≈ 0.95
K >= 4
```

---

## 8. 论文/报告口径

> We verified that Phase 6 route-0 seeding must be performed in the same dependency stack as ART/vLLM. A merged model produced or validated only in a different LLaMA-Factory/base environment can pass local HF checks yet fail under the ART runtime. After producing the merged SFT seed inside the ART environment and enforcing the LF-equivalent Qwen chat template, normal vLLM merged and ART-vLLM merged both reproduced the Phase-3 LoRA baseline without increased hard violations. Therefore, subsequent GRPO starts from an ART-runtime-validated merged SFT base.
