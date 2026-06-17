# ADR: Qwen3 基座下采用 `template: qwen`（ChatML 无 thinking）而非 `qwen3` / `qwen3_nothink`

> 日期: 2026-06-13
> 状态: **Accepted**
> 影响范围: `phase3/llamafactory/agent_sft.qwen3_8b_lora.yaml`、`phase3/llamafactory/simulator_sft.qwen3_4b_lora.yaml`、
> `src/agentic_gov/runtime/vllm_backend.py`（直推渲染）、`phase6/art/seed_verify_l3.py` + `phase6/art/rollout.py`（ART/vLLM 渲染）
> 相关: `docs/experiment-notes/010-phase6-free-rollout-readiness-and-format-policy.md`、
> `docs/experiment-notes/014-phase6-a4-art-seed-parity-target-env-merge.md`、
> `adr-format-failure-hard-zero-vs-resample.md`、`research-proposal/phase6-grpo-art-integration-spec.md` §4.4

---

## 背景

Agent / Simulator 的基座都是 Qwen3 系列（Agent: Qwen3-8B，Simulator: Qwen3-4B）。
Phase 3 SFT 用 LLaMA-Factory 训练，模板选的是：

```yaml
template: qwen
```

而不是 Qwen3 系列原生的 `template: qwen3`（带 thinking）或 `template: qwen3_nothink`（禁思考变体）。

直觉上"Qwen3 基座就该配 Qwen3 模板"，这条 ADR 记录为什么我们刻意不这么做，以及它带来的硬约束。

## 关键区分：base model 权重 ≠ chat template

- base model = Qwen3-8B 的**权重**。
- chat template = 把多轮对话包装成字符串的**数据格式约定**（ChatML 的 `<|im_start|>role ... <|im_end|>`）。

template 不在权重里，只是渲染格式。SFT 的本质是"用什么格式训练，模型就学会什么格式"。
基座自带的 template 只是一个默认先验；一旦在某个固定渲染上做了 SFT，那个渲染就成了**这个 checkpoint 的格式**。
因此"Qwen3 base + 非 Qwen3 原生 template"在逻辑上没有矛盾，是 SFT 常规操作。
唯一硬约束是 **训练渲染 = 推理渲染（token 序列一致）**，绑定的是这个，而不是模板的名字。

并且 `template: qwen` 不是"别的模型的模板"：Qwen2.5 与 Qwen3 共用同一套 ChatML 结构与特殊 token
（`<|im_start|>` / `<|im_end|>`）。`template: qwen` = 纯 ChatML（无 thinking 控制 token）；
`template: qwen3` = ChatML + Qwen3 thinking 扩展（`<think>` 块 + `enable_thinking` 开关）。
所以选 `qwen` 等价于"把 Qwen3 当 non-thinking 模式用"，Qwen3 官方本就支持该模式，能正常识别 ChatML 渲染。

## 问题

我们的 agent 推理通道是自定义的 `<analysis>/<action>` XML envelope（见 `agentic_gov.verifier.format`），
**它本身就是模型的思考区**。在此前提下，Qwen3 原生的 `<think>` 通道是冗余且有害的：

1. 两套 reasoning 机制并存会互相干扰，且语义重复。
2. reward / format verifier 严格解析 `<analysis>/<action>`；原生 `<think>` 会破坏格式契约。
3. Qwen3 系列原生模板有已知的**训推 token 不一致**问题（LLaMA-Factory issue #10530：
   `qwen3_5`/`qwen3_6` 训练 encode 与 vLLM native jinja 渲染存在多处结构性差异）。
   主动避开带 thinking 控制 token 的模板，可降低 train/infer skew 面。

## 候选方案

- **A（采纳）`template: qwen`（纯 ChatML，无 thinking token）**：generation prompt 干净到
  `<|im_start|>assistant\n`，模型直接输出 `<analysis>`。版本无关、skew 面最小。
  代价：放弃 Qwen3 原生 thinking-mode 能力（但这正是有意为之，已用 `<analysis>` 替代）。
- **B `template: qwen3`（带 thinking）**：会引入 `<think>` 通道，与自定义 envelope 冲突，
  且需在推理端严格复刻 thinking token 序列，skew 风险高。否决。
- **C `template: qwen3_nothink`**：会在 assistant 起始插入空 `<think>\n\n</think>` 块。
  这串 token 对我们无用，却必须在推理端逐字复刻，否则 skew。比 A 更脆、更依赖具体模板实现。否决。

## 决策

采 **A：`template: qwen`**。Agent 与 Simulator SFT 均用纯 ChatML 渲染（无任何 thinking 控制 token），
推理端必须复现同一渲染路径。**约束我们的是训推一致性，而非模板名称。**

**推理端硬约束（由此决策派生）**：
- 直推 baseline（`vllm_backend.py`）：`apply_chat_template(..., add_generation_prompt=True, tools=...)`，
  **不传 `enable_thinking` 这种 hard-switch kwarg**——除非证明它产生的 token 序列与 `template: qwen` 训练时一致。
- ART/vLLM merged 路径（`seed_verify_l3.py` / `rollout.py`）：用 native Qwen tools 模板（`tools=` 传原生），
  **不手搓 "可用工具(JSON Schema)" system prompt**，也不加 `chat_template_kwargs={"enable_thinking": False}`。

## 证据

- 直推 vLLM + LoRA baseline（已知可用渲染路径）：`hard_violation_rate = 0.0`，`strict_success ≈ 0.47`。
- 一旦给直推 baseline 强加 `enable_thinking=False`（Qwen3 hard-switch）：
  `hard_violation_rate` 飙到 **0.6875**、`strict_success` 跌到 0.21875——因为 hard-switch 插入的
  think 控制 token 在 `template: qwen` 训练序列里从未出现，造成分布漂移。这反向坐实了：
  **正确对齐方向是复现纯 ChatML，而不是叠加 thinking hard-switch。**
- 训练数据侧佐证：`phase3/datasets/stream1_v1.0/llamafactory/agent_sft_main.jsonl` 中 `<think>` 计数为 0。

## 影响 / 后续

- Phase 6 A4 seed verify（merge + ART vLLM）的"训推一致"判据，应以**复现 `template: qwen` 那条纯
  ChatML 路径**为基准，而非 Qwen3 原生模板。
- ✅ 2026-06-13：token-diff gate 已落地并验收，见
  `docs/experiment-notes/012-train-infer-render-skew-tokendiff-jinja-fix.md`。修正 jinja 为
  `phase3/llamafactory/chat_template.qwen_lf_equivalent.jinja`。
- ✅ 2026-06-14：Phase 6 A4 route-0 seed parity 已完成，见
  `docs/experiment-notes/014-phase6-a4-art-seed-parity-target-env-merge.md`。关键补充结论是：
  chat template 正确还不够，merged full model 必须在最终 `agentic-gov-art` / ART-vLLM 目标环境内 merge 并验收。
  Accepted seed：
  `/root/autodl-tmp/checkpoints/agent_sft/qwen3_8b_lora_r128/merged_artenv_peft_20260614_180212`。

## 论文/答辩口径

> 我们以 Qwen3-8B 为基座，但由于 agent 推理被设计为自定义的 `<analysis>/<action>` 结构化 envelope，
> 我们不使用 Qwen3 原生的 `<think>` 思考通道。SFT 采用最简 ChatML 渲染（不含任何 thinking 控制 token），
> 并保证推理端使用完全相同的渲染。约束我们的是训推一致性，而非模板名称；chat template 是数据格式选择，
> SFT 会将该格式固化进模型。代价是放弃基座原生 thinking-mode，但这是有意为之——推理过程由 `<analysis>`
> 显式承载，从而服从我们的格式契约与可验证 reward。
