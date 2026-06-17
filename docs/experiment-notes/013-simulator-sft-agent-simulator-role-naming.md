# Experiment Note 013: 为什么 Simulator SFT 用 `agent`/`simulator` 角色而非 `user`/`assistant`

> 日期：2026-06-13
> 阶段：Phase 3 Simulator SFT 数据约定（回溯记录）
> 状态：已确认（源码实锤），记录动机以防后人误改
> 相关：`phase3/data/convert_stream2_to_llamafactory.py`、
> `phase3/datasets/stream2_v1.0/llamafactory/dataset_info.json`、
> `phase3/llamafactory/simulator_sft.qwen3_4b_lora.yaml`、
> `docs/experiment-notes/012-train-infer-render-skew-tokendiff-jinja-fix.md`

---

## 1. 结论

Simulator SFT 数据故意用自定义 ShareGPT 角色 `agent` / `simulator`，并在 `dataset_info.json` 里映射：

```json
"tags": {
  "role_tag": "role",
  "content_tag": "content",
  "user_tag": "agent",          // 政务 agent 的话 → ShareGPT user 侧（masked，不算 loss）
  "assistant_tag": "simulator", // 用户/目标话术 → ShareGPT assistant 侧（算 loss）
  "observation_tag": "observation"
}
```

这不是命名随意，而是为了**视角反转 + 借用 LF 标准 assistant-loss 路径**，同时**避免与 Agent SFT 的角色语义混淆**。

## 2. 动机（源码实锤）

`convert_stream2_to_llamafactory.py` 头部 docstring 写明：

> LlamaFactory SFT computes loss on the ShareGPT `assistant` role, so this
> converter exposes the simulator persona as the assistant role via custom tags:
> - real government-agent assistant → ShareGPT role `agent` (user_tag)
> - real citizen user / target reply → ShareGPT role `simulator` (assistant_tag)

要点拆解：

1. **视角反转**：在一条政务对话里，真实「用户（办事群众）」说的话，正是 simulator 要**学着生成**的目标；
   真实「政务 agent」说的话，是 simulator 要**响应的上下文**。因此在 simulator 训练集中：
   - 真实 user 话术 → 必须落在 ShareGPT 的 **assistant** 侧（这样才进 loss、被模型学习）；
   - 真实 agent 话术 → 落在 ShareGPT 的 **user** 侧（masked，只作上下文）。
2. **借用 LF 标准 loss 路径**：LF 的 ShareGPT 格式只对 `assistant` 角色算 loss。把目标用户话映射到 assistant 侧，
   就能直接复用 LF 既有的 per-role mask 逻辑，无需自定义 loss mask。
3. **消除歧义命名**：若直接用 `user`/`assistant`，会出现「真实用户被标成 assistant、真实客服被标成 user」的拧巴，
   且极易与 Agent SFT（那边 `assistant` = 政务 agent）混淆。用 `agent`/`simulator` 这对显式自定义名，
   让「这是 simulator 训练集、simulator 是被学的那方」在数据层面一目了然。渲染时再由 tags 映射回 ChatML 的 user/assistant。

## 3. 附带的格式不变量（理解 role 命名时一并记下）

`stream2_row_to_messages` + `has_valid_llamafactory_role_order` 维护两条不变量：

- **必须以 `agent`（user 侧）开头**：若开场就是用户话（无 agent 历史），插入中性引导
  `BOOTSTRAP_AGENT_PROMPT = "请以办事群众身份开始本轮政务咨询。"` 作为 prompt 侧。
- **必须严格交替 `agent, simulator, agent, simulator, ...`**：历史里连续同角色会先 `_merge_consecutive_roles` 合并；
  但若历史以真实 user 轮结尾，append 目标用户话后会产生连续两个 `simulator`，此时**不合并**（合并会把历史污染进 loss 目标），
  改由 `has_valid_llamafactory_role_order` 判定为非法并在 tokenization 前丢弃（LF 报 `Dropped invalid example`）。

## 4. 给后人的提醒

- **不要把 `agent`/`simulator` 改成 `user`/`assistant` 图省事**：会破坏 loss 侧语义（变成学 agent 话而非用户话）。
- 推理侧（`frozen_simulator_backend.py`）把对话历史映射回 `user`/`assistant` 是正常的——
  关键是保证「真实用户话 = 被生成的 assistant 侧」这一视角，与训练 tags 的 `simulator→assistant` 一致。
  此 role 映射的一致性核查列为 note 012 §6 的待办（脚本 `--role-map agent=user,simulator=assistant`）。
- 这里讨论的是**角色与 loss 侧的映射**，与 note 012 的 chat-template 渲染一致性是两件正交的事，勿混。
