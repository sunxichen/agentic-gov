# ADR: 输出格式/解析失败的处理——hard-zero vs 拒采重采

> 日期: 2026-06-07
> 状态: **Open（开放设计点，待 Phase 5 reward 实现时定稿）**
> 影响范围: `src/agentic_gov/reward/`（待建）、`src/agentic_gov/runtime/episode_runner.py`、Phase 6 GRPO reward
> 相关: `adr-sandbox-error-hard-vs-efficiency.md`、`adr-phase5-reward-divergence-from-final-proposal.md`、`research-proposal/phase5-reward-pipeline.md` §4.6

---

## 背景

当前 `episode_runner.py` 把 assistant 输出 envelope 解析失败（`<analysis>/<action>` 解析不出、action 缺失，`episode_runner.py:201-207` 抛 `ParseError` → `terminated_by="hard_violation"`）与真正的安全违规（`UNKNOWN_TOOL` / `TOOL_NOT_ALLOWED`）**归入同一个 hard-zero 桶**：`R_total=0`、无 shaping、即时终止。

讨论中（2026-06-07）质疑：把**输出格式失败**当安全红线硬零，是否合理？

## 问题

`adr-sandbox-error-hard-vs-efficiency` 已经把参数级错误（`PRECONDITION_NOT_MET` / `MISSING_REQUIRED_ARG` / `INVALID_FORMAT`）从 hard violation 降级为 efficiency penalty，理由是"可恢复试错，不是安全红线"。但 envelope 解析失败仍留在 hard-zero 桶。它的性质更接近**输出契约/能力问题**，不是安全问题：

- 一条 trajectory 前面都对、仅末轮格式抖动 → 整条归零；GRPO 区分不出"90% 对 + 1 次格式抖"与"全错"，两者皆 0。
- 早期训练格式不稳时，格式失败会主导 group → 组内全 0、**方差塌缩 → 无梯度**（与 loan 冷启动弱项叠加放大，见 `docs/experiment-notes/003`）。

反面约束：**真安全违规（`TOOL_NOT_ALLOWED` 越权调用）的 hard-zero 是 intentional，必须保留**，不在本 ADR 讨论范围。

缓和事实：Phase 3 exit gate 已要求输出格式合规率 ≥95%，SFT 后纯格式失败本应 <5%；因此本问题影响面主要在早期训练 / 复杂分支场景。

## 候选方案

- **A 维持现状（hard-zero）**：实现最简；依赖 SFT 的 ≥95% 格式地板把影响压到很低。风险：复杂分支早期仍可能塌组。
  - **外部先例（支持 A）**：DeepSeek-R1 的 reward 设计极简——纯 rule-based（accuracy + format），**没遵循格式 / parse 不出来的输出直接给 total reward = 0**，且刻意不用 neural reward model 避免 reward hacking。这说明“简单硬零”在大规模 RL 上是被验证可行的工程选择，不一定需要更复杂的处理。供参考。
- **B 小固定负分**：格式失败给一个小的固定负 reward（不归零整条其余信号）。保留部分 shaping，但引入一个需调的超参，且语义含糊（格式失败时其余子项还可信吗？）。
- **C GRPO 拒采重采**：malformed rollout 不计入 reward，直接从 group 丢弃并重采。把 hard_violation 的语义收拢为**只剩真安全/越权**，与 `adr-sandbox-error-hard-vs-efficiency` 的拆分精神一脉相承。代价：重采增加 rollout 开销；需定义重采上限与"连续 malformed 即判失败"的兜底。

## 暂定倾向（未定稿，真正开放）

两条路都有立足点，不预设结论：

- **A（hard-zero）**有**大规模实证先例**（DeepSeek-R1 parse error → reward=0）且实现最简；若 SFT 后格式失败率确实 <5%，继续硬零是合理的默认。
- **C（拒采重采）**在复杂分支早期格式不稳、格式失败率高时更能保住组内方差；代价是重采开销 + 需设重采上限。

**定稿判据（单一）**：Phase 5 自由 rollout 的 **per-task_type 格式失败率**。若普遍 <5%（尤其 loan/purchase 这类复杂分支）→ 采 A（跟随 R1 先例，不增复杂度）；若复杂分支格式失败率高、明显塌组 → 采 C。在拿到该数据前不预先锁定。

## 待定稿前的记录义务

- Phase 5 reward eval 必须产出 **per-task_type 的格式失败率 / hard-violation 率**（见 `phase5-reward-pipeline.md` §7），作为本 ADR 定稿的数据依据。
- 本 ADR 定稿后，更新 `phase5-reward-pipeline.md` §4.6 与 `episode_runner.py` 的 hard_violation 归类。
