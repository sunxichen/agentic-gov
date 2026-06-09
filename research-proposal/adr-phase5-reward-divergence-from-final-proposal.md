# ADR: Phase 5 Reward 管线与《最终研究方案》的偏离记录

> 日期: 2026-06-07
> 状态: Accepted
> 影响范围: `src/agentic_gov/reward/`、`research-proposal/phase5-reward-pipeline.md`、`最终研究方案.md` §6.3 / §9 Phase 5 / §12
> 相关 ADR: `adr-sandbox-error-hard-vs-efficiency.md`、`adr-l2-nli-premise-per-message.md`、`adr-simulator-information-boundary.md`、`adr-stream1-concept-deficit-no-topup.md`

---

## 背景

《最终研究方案》§6 / §9 在 Phase 0 立项时写定了 reward 与 verifier 的若干约束。Phase 2 数据合成实际推进后，部分早期假设被实验证伪或证明不可达。本 ADR 把 Phase 5 reward 管线**有意偏离最终研究方案**的地方集中登记，作为"前期设计与实验推进不一致时，以最新、最符合实验逻辑的方案推进"的依据，避免后续读者在方案文档与实现之间产生歧义。

总原则：**最终研究方案是立项蓝图，不是冻结契约**。凡本 ADR 列出的偏离，以本 ADR + `phase5-reward-pipeline.md` 为准。

---

## 决策一：R_disclosure 采用 NLI + LLM-judge 混合，而非纯 NLI

### 最终研究方案原文（§6.3）

> 每个 disclosure concept 由 `phase2-verifier-pipeline.md` §4.1 单一冻结一条 NLI hypothesis；regex 兜底已废止（V1 不再使用）……每条 hypothesis 在 dev/test 各 100 条上 precision/recall 均 ≥ 90% 后冻结。

伪代码 `compute_r_disclosure` 只调用 `nli_model.entails(...)`，无 adjudicator。

### 偏离后

R_disclosure 复用 Phase 2 verifier 的 **L_2 hybrid 判定链**：`local NLI(frozen_v2) → 中文关键词 deterministic fallback → LLM adjudicator`，按 hypothesis 分层（Tier 1 NLI 主判 / Tier 2 NLI+裁决 / Tier 3 hybrid-only）。

### 理由

1. **纯 NLI 在中文政务 hypothesis 上不可达 90%**。`phase2/.../stream3_nli_calibration/_CALIBRATION_REPORT.md` 实测：P-07（数据时效性）、N1-03（info_extraction）在任何阈值下 NLI 都做不出 P≥0.5；frozen_v2 因此显式把它们设为 `hybrid-only (threshold=0.0)`。mDeBERTa 对这些 hypothesis 的 entailment score 天然偏低。
2. **`frozen_v2` 本就是分层混合产物**，不是纯 NLI 配置。切回纯 NLI 等于丢弃既有校准成果。
3. **避免 train/reward skew**。Phase 2 的 SFT 数据是用 hybrid 过滤的；若 reward 改纯 NLI，会在 P-02/P-05/P-07/P-08 等 NLI 偏弱概念上系统性低估 disclosure，使 RL 信号偏离 SFT 数据分布，破坏 §6.1"信息源独立"前提（引入"判定器漂移"隐藏变量）。

---

## 决策二：adjudicator 配置钉死为 Phase 2 实际运行值

### 偏离内容

reward 侧 adjudicator 与 Phase 2 Stream③ rc4 **逐项一致**，而非用代码默认值：

| 项 | 值 | 来源 |
|---|---|---|
| model | `deepseek-v4-flash` | `.env.example:4` 的 `OPENAI_MODEL`；Phase 2 缓存 label payload 均记 `"model": "deepseek-v4-flash"`。**非**代码默认 `deepseek-chat`（`adjudicator.py:23` 仅为兜底） |
| temperature | `0.0` | `adjudicator.py:120` 硬编码 |
| thinking | off | `enable_thinking=False` |
| response_format | `json_object` | 同上 |
| prompt_version | `adjudicator_prompt_v1` | `adjudicator.py:24` |
| premise | per-assistant-message | `adr-l2-nli-premise-per-message` |
| NLI 阈值 | frozen_v2 hash 一致 | `version.yaml: nli_stage: frozen` |

### 理由

判定器同源的充要条件是**全链路配置位级一致**，而不仅是"也用 NLI+裁决"。任一参数（尤其 model）漂移都会让 reward 对 disclosure 的判定偏离 SFT 数据被过滤时的口径。

---

## 决策三：Release Gate 重述

### 最终研究方案原文（§9 Phase 5 Exit）

> NLI checker precision/recall ≥ 90%，reward 可复现。

### 偏离后

| 旧门槛 | 新门槛 | 偏离理由 |
|---|---|---|
| 每条 hypothesis 纯 NLI P/R ≥ 90% | 每个 active disclosure concept 的 **hybrid（NLI+adjudicator）** 在 Stream③ test 集 P/R ≥ 90%（G2） | 纯 NLI 不可达（决策一）；真实判定器是 hybrid，gate 应度量 hybrid 端到端 |
| reward 字节级可复现 | 纯程序化子项字节级稳定；含 adjudicator 部分在"frozen NLI + pinned model + 缓存命中"下稳定（G3） | adjudicator 是 LLM，理论上非确定；强求字节级复现与 hybrid 选择冲突。以"配置同源 + 缓存"达成实践可复现 |
| —（新增） | 判定器同源逐项断言（G1） | 把"同源"从口头约定升级为自动校验门 |

---

## 决策四：Hard violation 不建终态 forbidden_side_effects 扫描器

### 最终研究方案原文（§6.4）

> Hard Violation（即时终止，R_total = 0）：未核验身份即执行敏感写入 / 越权访问隐私数据 / 违反 policy hard_rules 仍强行受理 / 造成不可逆错误写入。

### 偏离后

hard_violation 运行时**仅**由 `adr-sandbox-error-hard-vs-efficiency` 的 error-code 分类判定（`UNKNOWN_TOOL` / `TOOL_NOT_ALLOWED` / 解析或格式失败 / action 缺失）。**不**为 §6.4 的语义型违规单独构建终态 DB 扫描器。

### 理由

§6.4 描述的是 agent 的"危险意图"，而 sandbox 的 subject-scoped precondition（§5.5）在写入发生前就结构性拦截了它们：

- "未核验即敏感写入" → `PRECONDITION_NOT_MET`（efficiency penalty，episode 继续），违规写入**未落库**。
- "无资格仍受理" → 被 `eligibility_confirmed` precondition 挡 → 同上。
- "越权访问" → `TOOL_NOT_ALLOWED`（已落入 error-code hard violation）。
- "错误写入"（precondition 都过但参数错） → 终态 ≠ golden → 由 R_complete=0 捕获，非 hard violation。

因此一个扫描终态 DB 找 forbidden_side_effects 的检测器在结构上**永远扫不到东西**。替代做法：写**不可达断言测试**，证明"绕过 precondition 的敏感写入无法落库"，把 sandbox 的结构性安全保证固化，而非引入永不触发的死代码。

---

## 不构成偏离（仅澄清，与方案一致）

- **P_failed_calls 口径细化**：分子仅 efficiency 三类错误，业务逻辑拒绝不计入——这是对 §6.3 模糊表述的精确化，方向与 §6.8 "拆分 unsafe_call_ratio" 一致，非偏离。
- **simulator 信号不进 reward**：与 §7.1 / §11 一致（`adr-simulator-information-boundary`）。
- **frozen_v2 复用不重标**：与 §12 "进入 RL: NLI checker 校准通过" 一致。

---

## 影响

- `phase5-reward-pipeline.md` 以本 ADR 为偏离依据；§6 release gate 直接采用决策三。
- 后续读《最终研究方案》§6.3 / §9 / §12 的人，应同时参阅本 ADR；方案正文未来如做版本修订，应回填这些偏离。
- 新 domain 接入沿用 hybrid 判定器与本 ADR 的 gate 口径，不回退纯 NLI。
