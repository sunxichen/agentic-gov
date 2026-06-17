# Experiment Note 011: LLaMA-Factory 训推一致性方法论 —— 自定义 / 非原生 template（如 Qwen3 base 配 `qwen` template）下如何保证 train/inference token 序列一致

> 日期：2026-06-13
> 阶段：Phase 6 A4 seed verify（merge + ART/vLLM）调查衍生
> 状态：方法论沉淀（无新实验数据，问题驱动）
> 相关：`research-proposal/adr-phase3-chat-template-qwen-not-qwen3.md`、
> `phase3/llamafactory/agent_sft.qwen3_8b_lora.yaml`、`src/agentic_gov/runtime/vllm_backend.py`、
> `phase6/art/seed_verify_l3.py`、`phase6/art/rollout.py`
> 外部依据：LLaMA-Factory README、issue #7785（保存 template 不一致）、issue #10530（qwen3_5 训推 token 4 处差异）

---

## 1. 为什么要写这篇

Phase 3 用 Qwen3-8B 基座，但 LLaMA-Factory 训练配置用的是 `template: qwen`（纯 ChatML，无 thinking），
而不是 Qwen3 原生的 `template: qwen3` / `qwen3_nothink`。这引出一个普适问题：

> 当你用 LLaMA-Factory 训练时用了**自定义 template** 或**非模型原生 template**，
> 之后换别的框架（vLLM / SGLang / ART / 裸 HF）推理，train/inference 的 token 序列怎么保证一致？

这是 SFT 工程里一个被低估但很能体现深度的点。本篇沉淀根因 + 方法论 + 可落地清单，
既服务本项目（Phase 6 RL 的地基），也作为通用经验。

---

## 2. 根因：存在两套相互独立的 renderer

train/infer 不一致的本质，是**渲染逻辑有两份独立实现**：

| 侧 | 谁来渲染 | 实现形态 | 入口 |
|---|---|---|---|
| **训练侧** | LLaMA-Factory 自己 | Python（`template.py` 的 `register_template` + 各 Formatter） | `Template.encode_multiturn` 直接拼 token |
| **推理侧**（vLLM / SGLang / ART / HF） | 模型目录里的 jinja | `tokenizer_config.json` 的 `chat_template` 字段 | `tokenizer.apply_chat_template` |

只要这两份实现不逐 token 等价，就 skew。**模板越复杂，两份实现越容易分叉**：

- `qwen`（纯 ChatML）结构简单、无动态逻辑 → 两份通常能撞上甚至相等（这也是本项目 baseline 能拿 0 hard-violation 的原因）。
- `qwen3` / `qwen3_5`（带 `<think>`、`last_query_index` 等动态分支）→ 容易出结构性差异（见 §5 证据）。

**关键认知**：不要假设“用了 `template: qwen` 训练 → 模型自带正确 jinja → 任何框架推理都一致”。这条链默认是断的。

---

## 3. `template.py` 是什么，什么时候写

很多人卡在“`template.py` 里 `register_template` 定义清楚”这句话上。澄清：

- `src/llamafactory/data/template.py` 是 **LLaMA-Factory 源码里的一个文件**，集中注册所有内置对话模板
  （`qwen`、`qwen3`、`llama3`、`chatml` …）。每个模板用 `register_template(...)` 声明：
  - `format_user` / `format_assistant` / `format_system`：各角色如何包成字符串（`StringFormatter` 的 slots）。
  - `format_function` / `format_observation` / `format_tools`：tool call / tool 结果 / tools schema 如何渲染（`FunctionFormatter` / `ToolFormatter`，`tool_format="qwen"` 等）。
  - `default_system`：默认 system 文案。
  - `stop_words`：如 `<|im_end|>`。
- **什么时候你需要动它**：只有当内置模板都不满足、你要定义**自己的对话格式**时，才在 `template.py` 里
  `register_template` 加一个新模板（或改已有的）。本项目**没有改 `template.py`**——我们直接用内置的 `template: qwen`，
  自定义的只是 assistant 内容里的 `<analysis>/<action>` XML（那是数据内容，不是 template 结构）。
- 即使你只是“用 Qwen3 base 配内置 `qwen` template”（不写自定义模板），仍可能踩 §4 的保存问题——
  因为问题出在“导出时 jinja 有没有被写成与训练 template 一致”，而不是你有没有改 `template.py`。

---

## 4. 解决思路（按推荐度排序）

### 思路一（最稳）：训推共用同一个 renderer

直接用 LLaMA-Factory 自带的推理 serving：

```bash
llamafactory-cli api examples/inference/xxx.yaml infer_backend=vllm
```

它内部 `get_template_and_fix_tokenizer(tokenizer, data_args)`，用的是**和训练同一套 Python 模板逻辑**
（见 `src/llamafactory/chat/vllm_engine.py`）。一致性是**构造上保证**，不靠运气。

- 优点：零 skew 风险，推理 `--template` 填和训练一样即可。
- 缺点：把你锁死在 LF 的 serving 栈。本项目用 ART / 自定义 harness，这条路用不了——这正是我们会踩坑的原因。

### 思路二（通用）：让 jinja 成为唯一真相 + export 时强制写回

推理必须用第三方框架时，唯一可靠做法是让 `chat_template.jinja` 准确反映训练渲染，然后所有人只认这份 jinja。

LLaMA-Factory 官方机制：

- `register_template(..., replace_jinja_template=True)`：export 时用 LF 模板逻辑**生成一份等价 jinja 写回**
  `tokenizer_config.json`，而不是沿用 base 原始那份。**默认常常是不替换的**（issue #7785 的坑）。
- `llamafactory-cli export` 后，**打开导出目录肉眼确认** `tokenizer_config.json` 的 `chat_template` 字段确实变了——别信默认。

### 思路三（兜底，应常态化）：token-diff 作为 release gate

不论走思路一还是二，都应有**自动化等价性校验**，而不是用下游指标（strict_success / hard_violation）反推：

1. 准备代表性对话：多轮、带 tool call、带 observation、带 system、空 system、长 history、边界 case。
2. 分别用 (a) 训练侧 encode 和 (b) 推理侧 `apply_chat_template` 渲染。
3. 断言两者 token id 逐位置相等；不等就 fail 并打印 diff 位置。
4. 做成 CI / release gate。

这是把“我以为一致”变成“我证明一致”的唯一办法，也是本项目目前缺的一环（待补，见 §7）。

---

## 5. 证据（外部 issue 实锤）

- **README 措辞**：官方写的是 “use the **SAME** template in training and inference”，
  即要求“用同一个 template”，而**不是**“导出模型自带正确 template、随便换框架都一致”。措辞本身暴露了不自动保证。
- **Issue #7785（保存 template 不一致）**：用户自定义 template、改了 default system，保存后
  `tokenizer_config.json` / `chat_template.json` 里**仍是 base（Qwen2.5VL）原始 chat_template**。
  结论：“训练用自定义 template，save 时又用了原始 tokenizer_config.json”。修法：`register_template(replace_jinja_template=True)`。
- **Issue #10530（训推 token 4 处差异）**：`--template qwen3_5` 训练后，vLLM 按模型自带 jinja 推理，
  token 序列至少 4 处结构性差异。根因：**vLLM 读 jinja，训练用 LF Python template，两份实现不同**。
  典型差异点：CoT/think 块在历史轮的处理（`last_query_index` 机制）、system 与 tools 的拼接顺序。
  其验证脚本思路即 token-diff（`apply_chat_template(..., tools=...) → encode` vs LF `encode_multiturn`）。

---

## 6. 最容易 skew 的点（排查 check list，面试可直接讲）

经验上分叉几乎都集中在这几处，排查优先看：

1. **CoT / think 块在历史轮的处理** —— 训练给所有 assistant turn 加，jinja 推理只给最后几轮加（#10530 根因）。
2. **system 与 tools 的拼接顺序** —— tools 放 system 前/后、用 `\n` 还是 `\n\n` 分隔。
3. **observation / tool 消息合并** —— 连续 tool 结果是否合并成一条。
4. **generation prompt** —— `add_generation_prompt`、结尾是否干净的 `<|im_start|>assistant\n`。
5. **thinking 开关** —— `enable_thinking` 会**增删 token**（本项目刚踩过：给直推 baseline 加 `enable_thinking=False`，
   hard_violation 从 0.0 飙到 0.6875，因为它插入了训练时不存在的 `<think>\n\n</think>` 块）。
6. **尾部空白 / BOS / EOS / default system 注入** —— 最隐蔽，常差一个 `\n`。

---

## 7. 对本项目的具体结论与待办（2026-06-13 已实查，红旗解除）

### 7.1 我们并没有走 LLaMA-Factory export —— `replace_jinja_template` 不适用

`phase6/art/seed_checkpoint.py::merge_lora_into_base` 走的是**纯 HF + PEFT 手动 merge**，不是 `llamafactory-cli export`：

```python
base = AutoModelForCausalLM.from_pretrained(base_model, ...)
model = PeftModel.from_pretrained(base, lora_path)
merged = model.merge_and_unload()
merged.save_pretrained(output_dir)
tokenizer = AutoTokenizer.from_pretrained(base_model, ...)  # tokenizer/jinja 直接取自 base
tokenizer.save_pretrained(output_dir)
normalize_tokenizer_config(output_dir)                       # 见 7.3
```

因此 §4 思路二里的 `replace_jinja_template=True` 在本项目**不涉及**——那是 LF export 的参数。
我们的 merged 模型 `chat_template.jinja` = **base Qwen3-8B 原始 jinja**，未被任何 LF 逻辑改写。

### 7.2 两条推理路的 jinja 同源 → 只证明「横向一致」，不解释绝对表现

- baseline（直推 base+LoRA）：`vllm_backend.py` 用 `AutoTokenizer.from_pretrained(base)` 的 jinja。
- candidate（merged + ART/vLLM）：merged 目录 `chat_template.jinja`，源自 base、未改写。
- 两者 jinja **同源** → **只能**推出「两条推理路彼此渲染一致」（横向一致），即 baseline 与 candidate 行为应接近。

**纠正一处早前误述**：jinja 同源 **不能** 当作「baseline 0 hard-violation」的证据。这是两件事：

- **横向一致**（两条推理路像不像）—— 由 jinja 同源决定。
- **纵向一致**（推理路像不像训练）—— 由「base 原始 jinja vs LF `template: qwen` encode」决定，即 §7.4 的待证 gap。

反例：若 base jinja 与训练 encode 有差异（纵向不一致），两条推理路仍可因同源而**互相一致**，却**一起**偏离训练、
一起 hard-violation 偏高。可见「同源」与「表现好坏」可以正交。

正确理解：baseline 的 0 hard-violation 是**经验观测**，它**暗示**（非证明）baseline 渲染与训练够接近；
jinja 同源只让我们**有理由期待** candidate 也差不多，但仍需实跑/diff 验证。真正下定论的是 §7.4 的 token-diff。

### 7.3 那次手改 `tokenizer_config.json` 已实查，安全（红旗解除）

背景：unsloth 在 Transformers 4.57.x 下加载 tokenizer 失败
（`extra_special_tokens` 为 list，期望是 mapping，报 `AttributeError: 'list' object has no attribute 'keys'`）。
`normalize_tokenizer_config()` 删掉了这个畸形字段，并留下 `.bak.20260611_174249`。

逐字段比对 `.bak`(693B) vs 当前(377B)，**唯一差异**就是当前版本去掉了：

```json
"extra_special_tokens": ["<|im_start|>", "<|im_end|>", "<|object_ref_start|>", ...]
```

为什么对训推一致**无影响**：

- 这些特殊 token 的真实定义在 `tokenizer.json` 的 `added_tokens` 里，**没动** → token id 与分词结果不变。
- `extra_special_tokens` 只是冗余/畸形 metadata 副本，删它不改变任何渲染。
- `chat_template` 字段在 `.bak` 与当前版本里**都不存在**（template 早已拆到独立 `chat_template.jinja`，4168B）；
  手改完全没碰到 template。HF `apply_chat_template` 与 vLLM 都优先读 `chat_template.jinja`，行为正常。

结论：手改 = 纯兼容性修复，对训推一致无副作用。之前“tokenizer_config 被改过”这个红旗**解除**。

### 7.4 唯一剩余 gap 与待办

当前全貌：

```
训练真相:  LLaMA-Factory template:qwen 的 encode_multiturn（纯 ChatML Python 渲染）   ← 待确认
推理两条路（jinja 同源，均来自 base Qwen3-8B 原始 chat_template.jinja）:
  baseline:  base+LoRA，HF tokenizer jinja
  candidate: merged 模型 chat_template.jinja（与 base 同源，手改仅删 metadata）
```

- 推理路之间：已一致（7.2）。
- 手改风险：已排除（7.3）。
- **唯一剩余 gap**：`base 原始 jinja`（两条推理路共用） vs `LLaMA-Factory template:qwen 的 Python encode`（训练）是否逐 token 等价。
  纯 ChatML 通常成立，但仍需证明。
- **待办（收紧后的单一 token-diff）**：用一组代表性多轮+tool 对话，比对
  (1) LF `template: qwen` 的 `encode_multiturn` 输出 与 (2) merged/base `chat_template.jinja` 的
  `apply_chat_template(..., tools=...)` 渲染，逐 token diff；归零即确定性排除“渲染”这个变量。脚本另起。

### 7.5 token-diff 脚本（已落地）

脚本：`phase3/llamafactory/token_diff_train_vs_infer.py`。数据取真实 Phase 3 ShareGPT 行
（多轮 + tool_call + observation），逐 token 比对并在分叉时打印首处 divergence 的解码上下文。
退出码 0 = IDENTICAL，1 = DIVERGENT，可直接做 CI / release gate。

两种模式：

```bash
# A. 真 §7.4 纵向门（需训练服务器装了 llamafactory）：训练 LF 模板 encode vs 推理 jinja。
#    --tokenizer 指 merged 模型目录 → 验证 candidate；指 base Qwen3-8B → 验证 baseline。
#    --jinja-enable-thinking unset 对齐真实推理 recipe（vllm_backend / seed_verify 都不传该 kwarg）。
python phase3/llamafactory/token_diff_train_vs_infer.py \
  --mode lf-vs-jinja \
  --dataset-dir phase3/datasets/stream1_v1.0/llamafactory \
  --dataset agent_sft_main \
  --lf-template qwen \
  --tokenizer /root/autodl-tmp/checkpoints/agent_sft/qwen3_8b_lora_r128/merged \
  --jinja-enable-thinking unset \
  --num-rows 8

# B. 无需 llamafactory，演示 thinking kwarg 会“插入” token（即 0.0→0.6875 回归的成因）：
#    比对 jinja 不传 kwarg vs 传 enable_thinking=False。期望 DIVERGENT。
python phase3/llamafactory/token_diff_train_vs_infer.py \
  --mode jinja-variants \
  --dataset-dir phase3/datasets/stream1_v1.0/llamafactory \
  --tokenizer /root/autodl-tmp/checkpoints/agent_sft/qwen3_8b_lora_r128/merged \
  --num-rows 8
```

判读：

- 模式 A 归零（IDENTICAL）→ 纵向一致确证，“渲染”变量被确定性排除，A4 残余差异只能归因到
  merge 精度或服务栈。
- 模式 A 分叉（DIVERGENT）→ 训练 LF 模板与 jinja 不等价（§2 双 renderer 分叉），首处 divergence
  的解码上下文会直接指明差异点（对照 §6 check list）。
- 模式 B 期望 DIVERGENT，用来佐证“给 `template: qwen` checkpoint 加 `enable_thinking=False`
  反而插入训练时不存在的 token”，从而坐实推理端不应传该 kwarg。

---

## 8. 一句话方法论（可背）

> 训推一致约束的是**渲染后的 token 序列**，不是 template 的名字。保证手段只有两类：
> **要么训推共用同一个 renderer**（用框架自带 serving），**要么让 jinja 成为唯一真相并用自动 token-diff 校验**。
> 在 LLaMA-Factory 这种“训练用 Python 模板、推理用 jinja”的双实现架构下，一致性默认不成立，
> 必须显式导出正确 jinja（`replace_jinja_template=True`）并把等价性校验做成 release gate。
> 选简单模板（纯 ChatML、无动态 CoT）能大幅缩小分叉面 —— 这也是我们用 `qwen` 而非 `qwen3` 的原因之一。
