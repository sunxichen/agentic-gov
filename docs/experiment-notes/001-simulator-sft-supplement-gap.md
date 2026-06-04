# Experiment Note 001: Simulator SFT 启动 — Supplement 数据缺失分析与决策

> 日期：2026-06-04
> 阶段：Phase 4 Simulator SFT 准备
> 状态：决策已确定，训练启动

---

## 现状

Stream② rc4 release (`phase2/releases/phase2_v1.0-rc4/stream2/`) 的数据分布：

| 文件 | 行数 | 说明 |
|---|---|---|
| `simulator_sft_main.jsonl` | 11,593 | 从 Stream① 4110 条 trajectory 逐 user-turn 收割 |
| `simulator_sft_supplement_A.jsonl` | 0 | 不配合/发怒离场用户 |
| `simulator_sft_supplement_B.jsonl` | 0 | 极端低数字素养用户 |
| `simulator_sft_supplement_C.jsonl` | 0 | 自我纠错用户 |
| `simulator_sft_supplement_D.jsonl` | 0 | 话题飘移用户 |

Phase 3 转换后 (`phase3/datasets/stream2_v1.0/llamafactory/`)：
- `simulator_sft_main_train.jsonl`: 11,030 条（95% train split）
- `simulator_sft_val.jsonl`: 563 条（5% val split）

## 为什么 Supplement 为空

Supplement 不是 release 流程的 bug。rc4 的 stream2 构建逻辑
(`extract_stream2_candidates_from_stream1`) 只从 Stream① 收割
user turn 放入 main。Supplement 需要额外的数据源输入：

- `source_type="diagnose_pool"` — 来自 verifier 丢弃池的二次挖掘
- `source_type="targeted_synthesis"` — 来自专门的定向合成

这两条产线在 Phase 2 pipeline (`stage_d_full_2026-05-19`) 中
从未被执行。代码框架已就绪（`build_simulator_sft()` 的路由逻辑、
HC-11/HC-13 契约），但没有实际的 candidate 数据被生产出来。

rc4 的 stream2 manifest 实际上直接复用了 rc2 时期的产物
（`created_at: 2026-05-27T09:45:20`，路径指向 rc2），从 rc1 到 rc4
supplement 一直是空文件。

## Supplement 设计用途回顾

研究方案 `phase2-data-streams.md` §5.4 定义的 4 类 targeted supplement：

| 类别 | 来源 | 预期规模 | 训练目标 |
|---|---|---|---|
| A: 不配合/发怒离场 | Stream① 丢弃池（R_complete=0） | ~200 | simulator 学会扮演愤怒退出用户 |
| B: 极端低数字素养 | Stream① 特定 persona + 专门合成 | ~200 | 强化"听不懂"响应 |
| C: 自我纠错 | Stream① l3_tags.correction_pattern != none | ~100 | 学会"先说错再纠正" |
| D: 话题飘移 | Stream① l3_tags.topic_drift ∈ {chitchat, vent} | ~100 | 模拟"会扯闲篇的用户" |

总计预期 ~500-600 条，占 Stream② 总量的 ~10%。

## 影响分析

### 对研究核心 claim 的影响：低

1. **Simulator 是环境，不是 policy**（最终研究方案 §7.1）。论文核心 claim
   围绕 Agent 侧指标（Strict Success Rate、Hard Violation Rate、R_disclosure）。

2. **必做消融**只对比"有无 simulator SFT"，不对比"有无极端用户 supplement"。

3. **D2 subgroup 公平性** claim 由 Stream① 的 subgroup-level release gate
   保护，不依赖 simulator 训练数据的 supplement 覆盖。

4. **D5 RPCR** claim 由 Stream④ 独立 eval 集（580 条）验证，不依赖
   simulator 是否见过极端用户。

### 对 simulator 上线门槛的影响：待观察

§7.3 上线门槛 5 项指标中，可能受影响的：
- "过早终止率 ≤ 5%" — 不配合用户可能触发过早终止
- "无关扯话率 ≤ 5%" — 话题飘移用户相关

但这两项是 upper bound 约束（不超过某阈值），main 数据中的正常用户
行为本身不会产生高过早终止/无关扯话，因此不太可能因缺 supplement 而超标。

### 对 RL rollout 质量的影响：低

Phase 6 GRPO 需要 simulator 产生有效的 reward 方差。极端行为缺失
意味着 RL 阶段 Agent 不会遇到"不配合""低素养"等 edge case，但：
- Agent 对这类 case 的评测由 Stream⑤ fixed eval 覆盖（独立于 simulator）
- GRPO 的核心训练信号来自 happy/missing-info/ambiguous path 的方差

## 决策

**先用 main 11,030 条（train split）启动 Phase 4 Simulator SFT。**

理由：
1. main 数据已通过全部 exit criteria（RPCR 100%、persona 一致性 ≥ 90%）
2. 11K 条 per-turn 样本覆盖了足够丰富的对话历史长度分布
   （1-2 turn: 4110, 3-6 turn: 4391, 7+ turn: 3092）
3. 核心研究 claim 不依赖 supplement 数据
4. 上线门槛评测（Stream④ 580 条 RPCR eval）可作为客观判断

## 后续 TODO（低优先级）

- [ ] 如果 simulator 上线门槛某项指标未达标，优先排查是否因极端用户
      行为缺失导致，再决定是否实现 supplement pipeline
- [ ] 实现丢弃池挖掘脚本（从 `phase2/runs/` 中 L1/L5 失败样本提取）
- [ ] 实现定向合成入口（复用 Task Factory + U13 + frozen verifier）
- [ ] 补充后需重新 publish stream2 并重跑 phase3 converter

## 相关文件

- 研究方案：`research-proposal/phase2-data-streams.md` §5.1–§5.6
- 上游 release：`phase2/releases/phase2_v1.0-rc4/stream2/manifest.yaml`
- Phase 3 转换器：`phase3/data/convert_stream2_to_llamafactory.py`
- 转换报告：`phase3/datasets/stream2_v1.0/_meta/conversion_report.json`
- 训练配置：`phase3/llamafactory/simulator_sft.qwen3_4b_lora.yaml`
