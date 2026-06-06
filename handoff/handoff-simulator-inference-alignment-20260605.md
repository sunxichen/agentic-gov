# Handoff: Simulator 推理侧信息边界对齐

> 日期: 2026-06-05
> 来源会话: Simulator SFT 数据修复 + mask_history + ADR 讨论
> 目标: 修改 `FrozenSimulatorBackend._normalize_history()` 使推理侧与训练侧信息边界一致

---

## 背景（30 秒版）

我们刚做完 Simulator SFT 训练侧的修复：训练时 simulator 只看 agent 的自然语言 turn，跳过 tool/observation turn，连续 agent turn 合并。详见 ADR：

- `research-proposal/adr-simulator-information-boundary.md`

但推理侧还没对齐。当前 `FrozenSimulatorBackend._normalize_history()` 仍然保留 tool role，导致**训推不一致**。

## 需要做什么

### 核心改动

修改 `src/agentic_gov/runtime/frozen_simulator_backend.py` 中的 `_normalize_history()`：

**当前实现：**
```python
def _normalize_history(history: list[dict[str, str]]) -> list[dict[str, str]]:
    normalized: list[dict[str, str]] = []
    for msg in history:
        role = msg.get("role", "")
        content = msg.get("content", "")
        if role == "observation":
            role = "tool"
        if role in {"user", "assistant", "tool"}:
            normalized.append({"role": role, "content": content})
    return normalized
```

**目标实现：**
1. 只保留 `user` 和 `assistant`，跳过 `tool` / `observation` / `system`
2. 合并连续的 `assistant` messages（`\n` 连接 content）
3. 合并连续的 `user` messages（同理）

逻辑与训练侧的 `_merge_consecutive_roles()` 对齐：
- 参考: `phase3/data/convert_stream2_to_llamafactory.py` 中的 `_merge_consecutive_roles()`

### 注意事项

- `MultiTurnEpisodeRunner`（`src/agentic_gov/runtime/episode_runner.py`）传给 `simulator.respond(task, history)` 的 history 包含 `{"role": "observation", "content": result.model_dump_json()}`。**不需要改 episode_runner**——让 simulator 内部自己过滤，这样无论谁调 simulator，信息边界都一致。

- `render_simulator_prompt()` 是公开函数，被 `FrozenSimulatorBackend.render_prompt()` 调用，也可能被外部直接调用。确保改动覆盖这条路径。

- 不要动 `ScriptedReplaySimulator` 和 `DeepSeekMockSimulator`——前者不涉及 history 处理（纯回放），后者是 Phase 3 advisory 用途，不在本次 scope。

### 测试

1. 单测验证 `_normalize_history` 跳过 tool/observation、合并连续 assistant
2. 单测验证 `render_simulator_prompt` 对含 tool turn 的 history 输出正确（无 tool 内容）
3. 如果有现成的 `tests/` 下相关测试文件，在那里加；如果没有，新建 `tests/runtime/test_frozen_simulator_backend.py`

### 验证

```bash
PYTHONPATH=src:. pytest tests/runtime/test_frozen_simulator_backend.py -v
```

## 不需要做什么

- ❌ 不需要改训练侧代码（已完成）
- ❌ 不需要改 episode_runner.py（simulator 内部过滤即可）
- ❌ 不需要改 LlamaFactory YAML 或数据 pipeline
- ❌ 不需要重跑训练（正在跑的不受影响）

## 关键文件清单

| 文件 | 作用 |
|------|------|
| `src/agentic_gov/runtime/frozen_simulator_backend.py` | **主改动文件** |
| `phase3/data/convert_stream2_to_llamafactory.py` | 训练侧参考（`_merge_consecutive_roles` 实现） |
| `research-proposal/adr-simulator-information-boundary.md` | ADR，决策理由 |
| `docs/experiment-notes/004-simulator-sft-role-order-fix-and-mask-history.md` | 背景实验记录 |
| `src/agentic_gov/runtime/episode_runner.py` | 上游调用方（只读参考，不改） |

## 完成标准

- [ ] `_normalize_history` 只保留 user/assistant，跳过 tool/observation/system
- [ ] 连续同 role messages 合并（`\n` 连接）
- [ ] 单测通过
- [ ] ADR 状态更新为"已实施"（`research-proposal/adr-simulator-information-boundary.md` 开头的"部分实施"改为"已实施"）

## Suggested Skills

- 无特殊 skill 需要，标准代码编辑 + 测试即可
