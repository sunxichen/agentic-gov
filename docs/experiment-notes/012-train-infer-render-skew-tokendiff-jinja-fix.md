# Experiment Note 012: Phase 3→6 训推渲染 skew 实证、token-diff 定位与 jinja 修复落地

> 日期：2026-06-13
> 阶段：Phase 6 A4 seed-verify（merge + ART/vLLM）调查的实证收尾
> 状态：Agent 与 Simulator 路径均已修复并 token-diff 验收 IDENTICAL；Simulator 的“提示词设计差异”（问题 B）按设计保持现状
> 相关：`docs/experiment-notes/011-llamafactory-train-inference-template-consistency.md`（方法论）、
> `research-proposal/adr-phase3-chat-template-qwen-not-qwen3.md`、
> `phase3/llamafactory/token_diff_train_vs_infer.py`、`phase3/llamafactory/agent_export.qwen3_8b_lora.yaml`、
> `scripts/agent_export_and_verify.sh`、`phase6/art/seed_checkpoint.py`、`phase6/art/seed_verify_l3.py`、
> `src/agentic_gov/runtime/vllm_backend.py`
> 外部依据：LLaMA-Factory `src/llamafactory/data/template.py`（`fix_jinja_template`、`register_template(name="qwen")`）、
> issue #7785、issue #10530

---

## 1. 一句话结论

Agent SFT 存在**训推渲染 skew**：训练用 LLaMA-Factory `template: qwen` 的 Python encode，推理用 Qwen3 base 自带 jinja，
两者在 system 段与末轮 assistant 段不一致。用 token-diff 脚本定位到**精确两处**差异，手写等价 jinja 覆盖进 merged 模型，
token-diff 逼到 IDENTICAL（全绿）后，baseline（vLLM base+LoRA）与 candidate（ART/vLLM merged）共用这份 jinja。
**这是 011 方法论的实证落地。Simulator 有一个同构的渲染 skew（末轮 `<think>`），已修复并验收 IDENTICAL；
另有一个性质不同的“提示词不一致”（设计选择，非 bug，行为达标即可，Phase 5 gate 已部分背书），见 §6。**

## 2. 我们发现了什么（skew 实证）

A4 调查中用 token-diff 脚本（`--mode lf-vs-jinja`）比对“训练真相 vs 推理渲染”，8/8 行全部 DIVERGENT，
且都在 `index 3`（`<|im_start|>system\n` 之后）首次分叉。dump 出完整渲染串后，差异收敛为**恰好两处**：

- **差异 A — default_system 缺失**：
  - 训练（LF qwen）：`_encode` 用 `system or self.default_system`，注入 `You are Qwen, created by Alibaba Cloud. You are a helpful assistant.`
  - 推理（base jinja）：`{%- if tools %}` 分支只在“消息含 system”时拼 `messages[0].content`；我们的数据**无 system 消息** → 直接进 `# Tools`，丢了 default_system。
- **差异 B — 末轮 assistant 被注入空 `<think>`**：
  - 推理（base jinja）：`last_query_index` + `loop.last` 逻辑给**最后一个** assistant turn 包 `<think>\n\n</think>\n\n`。
  - 训练（LF qwen）：`qwen` 是**非 reasoning** 模板，从不注入 `<think>`。
  - 注意只在末轮分叉；前面的 assistant turn 两边都无 `<think>`。

**未分叉的部分**：tools 段（`# Tools ... <tools>...</tools> ... <tool_call>`）与 observation 段（`<tool_response>`）
两边字节级相同——LF 的 `tool_format="qwen"` 与 Qwen3 base jinja 的 tool 渲染恰好一致。这把修复面缩到只剩 A、B 两处。

## 3. 根因（源码实锤）

LF `src/llamafactory/data/template.py`：

```python
register_template(
    name="qwen",
    default_system="You are Qwen, created by Alibaba Cloud. You are a helpful assistant.",
    format_tools=ToolFormatter(tool_format="qwen"),
    # 没有 replace_jinja_template=True → 默认 False
)

def fix_jinja_template(self, tokenizer):
    if tokenizer.chat_template is None or self.replace_jinja_template:  # 二者皆 False → 不改 jinja
        tokenizer.chat_template = self._get_jinja_template(tokenizer)
```

- Qwen3 base 自带 `chat_template`（非 None），且 `qwen` 模板 `replace_jinja_template=False`
  → **export 根本不改写 jinja**，保留 base 原始那份。这就是 issue #7785 的模式。
- 即便强行开 `replace_jinja_template=True`，`_get_jinja_template()` **只转 prefix/system/user/assistant 四个 slot，
  不处理 `format_tools` / `format_observation`** → 对带 tool 的对话仍不可靠。故放弃“让 LF 生成 jinja”，改为手写。

这正是 011 §2 的“两套独立 renderer”在我们项目里的具体兑现：训练 = LF Python encode，推理 = base jinja。

## 4. 我们做了什么（修复路径）

按“先排除最便宜、最致命的混淆源（渲染）”的原则，落地顺序：

1. **造 token-diff gate**：`phase3/llamafactory/token_diff_train_vs_infer.py`
   - `--mode lf-vs-jinja`：LF `encode_multiturn`（训练真相）vs `apply_chat_template(..., tools=...)`（推理）逐 token diff。
   - `--mode dump`：并排打印两边完整渲染串，用于人工定位差异点（本次靠它把差异收敛到 A、B 两处）。
   - `--mode jinja-variants`：演示 `enable_thinking=False` 会**插入**训练时不存在的 token（0.0→0.6875 回归的成因）。
   - 退出码 0=IDENTICAL / 1=DIVERGENT，可做 release gate。observation→tool 重映射、tools 双形态（list / JSON 串）已处理。
2. **试过官方 export 路**：`agent_export.qwen3_8b_lora.yaml` + `scripts/agent_export_and_verify.sh`（export→自动 token-diff 闭环）。
   结果 DIVERGENT，实锤 §3 的 `replace_jinja_template=False`。保留脚本作记录与回归。
3. **手写等价 jinja**（最终方案）：以 base jinja 为底，只改两处——
   - 无 system 消息时注入 default_system；
   - 删掉 `last_query_index` / `loop.last` 全部 `<think>` 注入机制（含末尾 `add_generation_prompt` 的空 think）。
   tools / observation 段原样保留（已验证一致）。
4. **验收**：覆盖进 merged 模型 `chat_template.jinja`，`--mode lf-vs-jinja` 全绿（IDENTICAL）。
   baseline 用 `--tokenizer <merged_lf>` 借这份 jinja（权重仍 base+LoRA，不 merge）；candidate 用 `--merged-model <merged_lf>`。
   → 训练、baseline、candidate **三方对齐**。

## 5. 关键认知（防止重蹈）

- **约束训推一致的是渲染后的 token 序列，不是 template 名字**（011 §8）。
- **权重是 merged 还是 base+LoRA，与 jinja 一致性正交**：baseline 要 vLLM+LoRA，只需 `--tokenizer` 指向带正确 jinja 的目录即可，无需 merge。
- **不要相信 export 自动写回正确 jinja**：`qwen` 模板 `replace_jinja_template=False`，且 LF 的 jinja 生成器不处理 tools/observation。必须 token-diff 验收。
- **`enable_thinking=False` 不是“关思考”，是“插入空 `<think>` 块”**：对 `template: qwen` checkpoint 是增加 skew，推理端一律不传该 kwarg。
- default_system `You are Qwen...` 是 LF qwen 模板被动继承，非有意设计；GRPO 阶段保留以维持一致，结束后若改人设需重验（见 ADR）。

## 6. Simulator：一层真渲染 skew（已修） + 一层提示词设计差异（保持现状）

Simulator SFT 同样 `model: Qwen/Qwen3-4B` + `template: qwen`，但数据形态与 Agent 不同：
自定义角色 `agent`/`simulator`（tags 映射 `agent→user`、`simulator→assistant`，动机见 note 013）、**无 tools**、
**每行都带独立 `system` 列**（11030/11030）。核查后要把两件性质不同的事**分开**看：

### 问题 A（真渲染 skew，同 Agent 差异 B，该修）：末轮注入空 `<think>`

simulator 训练用 LF `template: qwen`（非 reasoning 模板，`encode_multiturn` 不注入任何 `<think>`）；
推理 `render_simulator_prompt` 用 Qwen3-4B base jinja + `add_generation_prompt=True`，末尾注入 `<think>\n\n</think>\n\n`。
这是无意义 token 漂移，与 Agent 差异 B 完全同构，**该修**：simulator 专用修正 jinja（无 tools 分支 + 去 `<think>`，保留 system 传入）。

### 问题 B（提示词设计差异，**不是 jinja 问题，也不默认是 bug**）：推理 system 文本 ≠ 训练 system 文本

两段是**不同的提示词**（不是渲染 skew，是内容本身不同）：

- 训练（`convert_stream2_to_llamafactory.py::_simulator_system`）= 紧凑 JSON：
  ```json
  {"instruction": "你扮演政务服务对话中的办事群众。根据画像、真实信息和披露策略，只输出下一句用户话术。",
   "task_type": "...", "persona": {...}, "hidden_truth": {...}, "reveal_policy": {...}}
  ```
- 推理（`frozen_simulator_backend.py::_system_prompt`）= 中文小标题模板（【人物画像】【真实信息】【信息释放规则】【开场意图】【行为约束】1-5）。

**关键判断（修正早前过度断言）**：这不是 jinja 问题，也不能默认它是 bug。chat template 是无意义的格式包装，**必须**训推一致；
但提示词是**有意的设计选择**——simulator 在 GRPO 里是“环境”，环境要的是**行为合理且稳定**，不一定是“与 SFT 提示词逐字一致”。
真正的风险不在“不一致”本身，而在“不一致是否导致行为退化/不稳定”（如 reveal_policy 遵守率下降、persona 漂移）。

**现有反证**：Phase 5 release gate 是在这段中文模板 system 下验收的，且**已过**——这是 simulator 在当前推理 system 下行为达标的经验证据。
因此不能把问题 B 当作“严重 skew / 污染 reward”；除非看到 simulator 在线行为异常（泄漏率、persona 漂移），否则不必强行对齐；
强行对齐反而是 unmotivated 的改动。

**原则提炼**：渲染一致（jinja、`<think>`）是必须的，因为那是无意义 token 漂移；
提示词一致不是必须的，因为提示词是有意设计，只要行为达标即可。

### 修复方向（已落地并验收 IDENTICAL）

> 重要前提：simulator **没有也不需要 merged checkpoint**——Phase 6 是 base Qwen3-4B + simulator LoRA 跑
> （`FrozenSimulatorBackend` 有 `lora_path`）。所以 jinja 一致只走 **tokenizer 路径**，与 Agent baseline 同理。

**验收结果（2026-06-13）**：`--mode lf-vs-jinja --role-map agent=user,simulator=assistant --system-field system`
对 simulator_sft_main_train：
- 未修正（base Qwen3-4B jinja）：8/8 DIVERGENT，且首处分叉**全部**在末轮 assistant 的 `<think>\n\n</think>\n\n`（token `151667,271,151668,271`），
  其余字节级相同→坐实“**唯一差异就是问题 A**”，不存在第二个独立渲染问题。
- 修正后：**IDENTICAL**。

**实际修复**：
1. 脚本已扩展：`token_diff_train_vs_infer.py` 加了 `--role-map` 与 `--system-field`，能处理 simulator 数据形态。
2. 修正 jinja 复用 Agent 那份：`phase3/llamafactory/chat_template.qwen_lf_equivalent.jinja`。
   已确认 simulator checkpoint 自带的 `chat_template.jinja` 与 Agent base jinja **字节相同**（都是 Qwen3 原始版，带 `<think>`），
   所以一份修正 jinja 同时服务 4B/8B。
3. **部署**：simulator LoRA checkpoint 目录自带 tokenizer 文件，直接把修正 jinja 覆盖进
   `checkpoint-2070/chat_template.jinja`（覆盖前备份 `.orig`），`FrozenSimulatorBackend.tokenizer_name_or_path` 指向 checkpoint-2070 即可。

**问题 B（保持现状）**：未动。frozen simulator 推理实际喂的是 `_system_prompt` 那段中文模板 system，非训练 JSON system；
但据 §6 判断这是设计选择，Phase 5 gate 已背书行为达标，不强行对齐。与问题 A 正交。

### 通用结论（对 agent 和 simulator 都成立，值得记住）

**LF `template: qwen` 下，任何 checkpoint / merged / adapter 目录里 LF 存的 `chat_template.jinja` 都是 base 原始版，一律不可信，必须换成修正版。**
原因：`qwen` 模板 `replace_jinja_template=False` → `fix_jinja_template` 不生成训练等价 jinja，直接 copy base 的。
agent merged_lf、simulator checkpoint-2070 两者自带 jinja 实测字节相同且都带 `<think>`，均不可用。

## 7. 验收证据

- **Agent**：`--mode lf-vs-jinja` 对 `merged_lf`（已覆盖修正 jinja）：8/8 rows IDENTICAL（2026-06-13，全绿）。
- **Simulator**：`--mode lf-vs-jinja --role-map agent=user,simulator=assistant --system-field system` 对
  simulator_sft_main_train：未修正 8/8 DIVERGENT（均仅差末轮 `<think>`），修正后 **IDENTICAL**（2026-06-13）。
- 本机 jinja2 渲染交叉验证修正 jinja（agent + simulator 各 200 行）：default_system/system 已注入、零 `<think>`、结构与训练一致。
- 反证（`--mode jinja-variants` / 历史实验）：给直推 baseline 加 `enable_thinking=False`，hard_violation 0.0→0.6875，strict_success 0.47→0.219。

## 8. 产物清单（本轮落地）

- `phase3/llamafactory/token_diff_train_vs_infer.py`：token-diff gate，含 `lf-vs-jinja` / `jinja-variants` / `dump` 三模式 + `--role-map` / `--system-field`。
- `phase3/llamafactory/chat_template.qwen_lf_equivalent.jinja`：修正 jinja（agent + simulator 共用，版本受控）。
- `phase3/llamafactory/agent_export.qwen3_8b_lora.yaml` + `scripts/agent_export_and_verify.sh`：export→自动 token-diff 闭环（记录用，证明 `replace_jinja_template=False`）。
- `phase6/free_rollout_eval.py`：`--agent-tokenizer` / `--simulator-tokenizer` 加了 help 文案，明确必须传带修正 jinja 的 tokenizer 目录。
- 补充 note 013（simulator 角色命名动机）。

## 9. 接线状态（需操作端传参，非代码 bug）

两个 backend 都已有 `tokenizer_name_or_path` 口子（`VllmAgentBackend` / `FrozenSimulatorBackend`），`free_rollout_eval.py`
也已透传 `--agent-tokenizer` / `--simulator-tokenizer`。因此接线**不需改代码**，只需运行时传入修正 jinja 的 tokenizer 目录：

- Agent：`--agent-tokenizer <accepted seed 或其他已通过 token-diff 的目录>`；Phase 6 A4 后续默认用 note 014 的 accepted seed。
- Simulator：`--simulator-tokenizer <checkpoint-2070（已覆盖修正 jinja）>`

未传时 backend fallback 到 base 原始 jinja（带 `<think>`）→ skew 重现。help 文案已点名这个陷阱。

### CUDA server 实际路径（备忘，用的时候别指错）

仓库里的修正 jinja 源文件（agent + simulator 共用）：
```
phase3/llamafactory/chat_template.qwen_lf_equivalent.jinja
```

**Agent（merge 路线，Phase 6 A4 accepted seed；见 note 014）**：
```
merged 模型 / candidate base_model / agent tokenizer：
  /root/autodl-tmp/checkpoints/agent_sft/qwen3_8b_lora_r128/merged_artenv_peft_20260614_180212
baseline 权重（不变）：base /root/autodl-tmp/models/modelscope/Qwen__Qwen3-8B + LoRA checkpoint-720
baseline 渲染：--tokenizer /root/autodl-tmp/checkpoints/agent_sft/qwen3_8b_lora_r128/merged_artenv_peft_20260614_180212

历史反例（不要作为 Phase 6 route-0 seed）：
  /root/autodl-tmp/checkpoints/agent_sft/qwen3_8b_lora_r128/merged_lf
```

**Simulator（无 merged，修正 jinja 已覆盖进 checkpoint 目录）**：
```
权重：base /root/autodl-tmp/models/modelscope/Qwen__Qwen3-4B + simulator LoRA
simulator tokenizer（带修正 jinja）：
  /root/autodl-tmp/checkpoints/simulator_sft/qwen3_4b_lora_r64/checkpoint-2070
  （该目录自带 tokenizer.json/tokenizer_config.json；chat_template.jinja 已覆盖为修正版，原始版备份为 .orig）
```

一句话：**agent 指带修正 jinja 的 accepted seed/tokenizer，simulator 指 `checkpoint-2070`**——两者的
`chat_template.jinja` 都必须是修正版。任何时候拿不准，跨 token-diff gate 跑一遍，要 IDENTICAL 才能用。

**2026-06-14 更新（Phase 6 A4）**：`merged_lf` 虽然修正了 jinja，但后续 seed parity 发现它不是可接受的 ART seed；
A4 route-0 最终 accepted seed 改为目标 `agentic-gov-art` 环境内 merge 的：

```text
/root/autodl-tmp/checkpoints/agent_sft/qwen3_8b_lora_r128/merged_artenv_peft_20260614_180212
```

详见 `docs/experiment-notes/014-phase6-a4-art-seed-parity-target-env-merge.md`。因此 Phase 6 后续不要再把旧
`merged_lf` 作为 `MERGED_AGENT`；只能把它作为“曾用于 jinja 修复调查的历史目录/反例”。

