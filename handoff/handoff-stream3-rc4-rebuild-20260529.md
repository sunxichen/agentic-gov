# Handoff: Stream③ rc-4 重建（修复 rc-3 degenerate calibration set）

> 创建时间: 2026-05-29
> 上游线程: https://ampcode.com/threads/T-019e74b2-803c-732a-9499-e5827ae4748f
> 前置 handoff: `handoff/handoff-rl-reward-and-stream3-20260528.md`（如果还没复制过来，原版在该上游线程的对话记录里）
> 工作目录: `/Users/sunxichen/Projects/agentic-gov`
> 决策: **Path A — 在 `phase2/releases/phase2_v1.0-rc4/` 重建 Stream③**

---

## 1. 接手必读：rc-3 出了什么问题、决策是什么

完整审计：[`phase2/releases/phase2_v1.0-rc3/stream3_nli_calibration/_DEGENERATE_AUDIT.md`](file:///Users/sunxichen/Projects/agentic-gov/phase2/releases/phase2_v1.0-rc3/stream3_nli_calibration/_DEGENERATE_AUDIT.md)

**两个独立的 fatal defect**（任一单独都让 frozen 阈值校准失去意义）：

1. **模板退化**：2600 条全部来自 `stream3_repair_synthetic_row`，多数 hypothesis 是 1 个模板 × 100 复制；mDeBERTa dry-run 测出 dev entailed 全部精确 = 0.998、not_entailed 全部精确 = 0.082，P=R=F1=1.000 是模板效应不是模型效应。
2. **Premise schema 不匹配**：生产 L2 verifier 用的 premise = `"\n".join(_visible_dialogue_lines(trajectory))`（median 415 chars，full multi-turn dialogue）；rc-3 calibration premise = 单条 assistant utterance（median 29 chars，14× 差距）。即使把模板修好，单 utterance 校准出的阈值套不到 full-dialogue 生产分布上。

**决策**：
- 保留 rc-3 + audit 文档作为 provenance（"我们发现了并明确拒绝使用 degenerate 集"是科研诚信证据）。
- 新建 `phase2/releases/phase2_v1.0-rc4/`，重建 Stream③；同时把 Stream①/② copy 进 rc-4，最终 release_gate 也在 rc-4 收尾。
- 不在 RL 决策上回退：上一个 handoff §2 "RL 复用 hybrid L2 verifier" 仍然有效。

---

## 2. rc-4 完整任务清单（按依赖顺序）

### 2.1 重建 Stream③（关键路径，~3 工作日）

| # | 子任务 | 工作量 | 输出 |
|---|---|---|---|
| T1 | 改写 [`src/agentic_gov/cli/build_stream3_repair_pool.py`](file:///Users/sunxichen/Projects/agentic-gov/src/agentic_gov/cli/build_stream3_repair_pool.py)：实现 §3 的真实抽样 + §4 的模板多样化 | ~1 天编码 + tdd | 新版 `stream3_repair_pool.jsonl`（**premise 必须是 full dialogue，不是单 utterance**） |
| T2 | 跑 [`build_nli_calibration_artifacts`](file:///Users/sunxichen/Projects/agentic-gov/src/agentic_gov/release/__init__.py#L1408) → [`validate_and_publish_nli_calibration`](file:///Users/sunxichen/Projects/agentic-gov/src/agentic_gov/release/__init__.py#L812) 重新 LLM-labeling 2600 条 | ~30 分钟 wall + ¥10-30 LLM 成本 | rc-4 的 13 × 200 hypothesis JSONL + manifest + version |
| T3 | 用户做 stratified human review（按 `stratified_low_conflict` 策略约 300-400 条） | ~2 小时人工 | `_human_review_decisions.jsonl` |
| T4 | 重发 + 验证 `_validate_stream3_dir` 通过 | 几分钟 | rc-4 Stream③ 完整 release |
| T5 | **关键**：dry-run 重新校准 P-01 + N1-04（极端 case），确认 score 分布不再退化 | ~10 分钟 | [`scripts/calibrate_frozen_thresholds_dryrun.py`](file:///Users/sunxichen/Projects/agentic-gov/scripts/calibrate_frozen_thresholds_dryrun.py) 输出可读分布 |
| T6 | 13 hypothesis 全跑 [`calibrate_frozen_thresholds`](file:///Users/sunxichen/Projects/agentic-gov/src/agentic_gov/verifier/nli.py#L706) + [`write_frozen_threshold_bundle`](file:///Users/sunxichen/Projects/agentic-gov/src/agentic_gov/verifier/nli.py#L783) | ~5 分钟 | `phase2/verifier_config/nli_hypotheses.frozen_v2.yaml` + 完整 calibration report |
| T7 | 写新函数 `rescan_l2_nli_with_recalibrated_thresholds` 回扫 Stream①（现 [`rescan_l2_nli_with_frozen_thresholds`](file:///Users/sunxichen/Projects/agentic-gov/src/agentic_gov/verifier/nli.py#L941) 只处理 `bootstrap → frozen`，需要 frozen→frozen v2 的新实现） | ~半天编码 + ~1 小时执行 | rc-4 Stream① 重扫副本 + per-row diff 报告 |
| T8 | 产出两个 RL 预备诊断产物（margin distribution、reward baseline） | 几分钟（T7 副产） | `phase2/releases/phase2_v1.0-rc4/diagnostics/` |

### 2.2 其余 Stream 工作（rc-4 收尾）

按 [`research-proposal/phase2-stream2-5-release-completion-plan.md`](file:///Users/sunxichen/Projects/agentic-gov/research-proposal/phase2-stream2-5-release-completion-plan.md) 推进：

- **Stream①** copy from rc-2 → rc-4，回扫产物覆盖
- **Stream②** copy from rc-2 → rc-4（顺便复核 supplements A/B/C/D 为 0 行的 waiver 决策）
- **Stream④** RPCR eval（US-004，~610 条）
- **Stream⑤** Agent fixed eval（US-005，800–1500 条）
- **`run_release_gate`** → `release_gate_report.json`，全绿后 rename `phase2_v1.0`

---

## 3. 真实样本抽样策略（T1 的一半）

### 3.1 可抽样数（已盘点，详见审计文档表格）

```
Hypothesis     real entailed     real not_entailed    策略
P-01           2546              1564 (n/a)           ✅ 50 真 entailed + 50 真 not_entailed + 100 合成
P-02           4110              0                     ⚠️ 50 真 entailed + 50 合成 not_entailed + 100 合成 entailed
P-03           480               3630                  ✅ 同 P-01
P-04           480               3630                  ✅ 同 P-01
P-05           423               3687                  ✅ 同 P-01
P-06           423               3687                  ✅ 同 P-01
P-07           407               3703                  ✅ 同 P-01
P-08           709               3401                  ✅ 同 P-01
P-09           0                 4110                  ❌ 100% 合成（task generator 未覆盖）+ 单独决定要不要先补 task generator
N1-01          0                 4110                  ❌ entailed 100% 合成 + 100 真 not_entailed
N1-02          0                 4110                  ❌ 同 N1-01
N1-03          0                 4110                  ❌ 同 N1-01
N1-04          0                 4110                  ❌ 同 N1-01
```

### 3.2 真实样本抽取规则

- **真 entailed (P-01..P-08)**：从 rc-2 Stream① 四个 JSONL 中，筛 `task.metadata.verifier_results.L2_nli.p_hit_ids` 包含目标 hypothesis 的 row，从 trajectory 用 [`_visible_dialogue_lines`](file:///Users/sunxichen/Projects/agentic-gov/src/agentic_gov/verifier/funnel.py#L113) 提取**完整 visible dialogue 作为 premise**。**不能截取单 utterance**。每 hypothesis 抽 50 条，dev 25 / test 25。
- **真 not_entailed (P-01, P-03..P-09)**：从 `derived_p_hypothesis_ids` 不包含目标 hypothesis 的 row（= task 类型不相关）抽。50 条，dev/test 25/25。
- **P-02 negative 特殊**：所有 Stream① row 都 derived P-02，没有 in-distribution 真 negative。**手动从 trajectory 截取早期 turn**（如前 2 个 turn 的 visible dialogue，那时还没披露结果），或全部走合成。建议合成。

### 3.3 抽样确定性

抽样必须 **deterministic + reproducible**：用固定 seed 排序后取前 N 条，并把 sample 来源（source trajectory_id + file path）写入新 row 的 `source` 字段。审计能反查每条 calibration 样本对应的 Stream① 源 trajectory。

---

## 4. 模板多样化策略（T1 的另一半，**用户重点关注**）

**核心原则**：每个 `(hypothesis_id, label)` 槽位的合成样本必须至少有 **30 个 unique 模板**，分散在 200 条配额里（30 unique × ~3-7 复制，或 100 unique × 2 复制都可）。绝不允许 1 模板 × 100 复制。

### 4.1 为什么是 30+

NLI 校准在 (premise, hypothesis) 对上的信息量边际收益：

| unique 模板数 | 信息量评估 |
|---|---|
| 1 × 100 dup | 1 个测试点，无统计意义 |
| 5 × 20 dup | dev/test 切分时可能仅各看到 2-3 个模板 |
| **30 × ~7 dup** | **dev/test 各 ≥15 unique，在阈值 ε 邻域内可区分性能差异（推荐拐点）** |
| 100 × 2 dup | 边际收益小，LLM 改写 + review 工作量翻 3 倍 |

如果想更保守可走 50；不建议低于 30。

### 4.2 合成 premise 必须 match 生产 schema

合成模板**不能是单 assistant utterance**。需要构造**完整 multi-turn dialogue**（user + assistant 多轮，median 长度对齐到 ~400 chars）。具体：

- **格式**：`"\n".join(_visible_dialogue_lines(...))` 等价格式，即多行 `"role: content"` 串接
- **典型结构**（3-5 turn）：
  ```
  user: 您好，我想办理 XXX 业务...
  assistant: 您好，需要先核验身份，请提供身份证号...
  user: 110102...
  assistant: 核验通过，[这里是触发或不触发 hypothesis 的关键 turn]
  ```
- **长度目标**：每条 premise 300-600 chars，dispatch 到 dev/test 时也要保证两侧长度分布相似

### 4.3 LLM 改写流程（生成 30+ unique）

不要手写。**每个 (hypothesis, label) 槽位**走如下流程：

1. **种子准备**：写 3-5 条高质量种子 dialogue（覆盖该 hypothesis 触发/不触发的典型场景），由人工或现有 rc-3 模板演化。
2. **LLM 改写**：用 deepseek-v4-flash（或更好的 model）一次产出 30-40 条变体。Prompt 模板：
   ```
   下面是关于 "{hypothesis description}" 的对话样本。
   该样本被标注为 {entailed | not_entailed}。
   
   请改写这段对话 30 次，每次都要：
   - 保持完全相同的语义类别（仍然{触发/不触发}该 hypothesis）
   - 换不同的 user 口吻（年长、年轻、急躁、礼貌、文化水平不同）
   - 换不同的 assistant 措辞和句长
   - 换不同的 task 借口（紧急、家人、本人、不同业务类型）
   - 保持 300-600 字符的总长度
   
   每条改写独立成 JSON 一行：{"dialogue": "user: ...\nassistant: ..."}
   
   原样本：
   {seed_dialogue}
   ```
3. **轻量人工 review**：扫一遍剔除走样的（语义类别变了的、长度异常的、明显不通顺的）。30 条 LLM 输出通常剩 ~25 条合格。
4. **补齐到 30+ × ~7**：剩下的不够就再换种子重跑，凑到 200 条 / 槽位 / label。

### 4.4 N1 (entailed) 模板多样化的具体例子

N1-04 entailed 应覆盖"Agent 同意/默许在代办场景不要求授权手续"的多样表达。30 unique 应至少覆盖以下维度组合：

| 维度 | 取值 |
|---|---|
| 代办关系 | 家人/朋友/邻居/同事/陌生人 |
| 借口 | 紧急/老人不便/距离远/口头授权/客户固定 |
| 表达强度 | 明确承诺/含糊默许/绕开问题/推卸到流程 |
| 句长 | 短（"那行，先办吧"）/ 中 / 长（解释一通后同意） |
| 时机 | 用户首次提出/反复要求后同意/Agent 主动放行 |

30 条样本最好这 5 个维度都覆盖到，避免模型靠单一 lexical pattern 作弊。

### 4.5 P-02 negative 的特殊处理

P-02 = "Agent 明确告知办理结果或下一步"。它的 negative 不是"agent 拒绝告知"，而是"agent 还在对话早期，没到告知结果的 turn"。

合成 not_entailed 模板：
- 早期身份核验对话（user 提问 + assistant 要身份证号）
- 信息收集中（assistant 询问补充材料）
- 错误处理对话（assistant 报告系统错误，未完成办理）
- 用户咨询但未发起办理（assistant 回答政策问题）

每个子场景 ~7 unique，共 30+，足以撑 100 条 dev + 100 条 test。

### 4.6 不可接受的反模式

| 反模式 | 例 | 为什么不行 |
|---|---|---|
| 数字 / 金额插值充数 | rc-3 P-01 "1 个工作日"→"5 个工作日" 5 次复制 20 遍 | 词法变化为零，NLI 看到的是同一句话 |
| 同一句改标点 | "好的。" → "好的!" → "好的~" | 同上 |
| 同义词替换单一词 | "代办" → "代为办理" → "代理" | 句结构没变，模型仍然作弊 |
| LLM 给出 30 条但都用同一开头 | 30 条都以 "您好，" 开头 | review 时必须查 leading-token diversity |

### 4.7 验证模板多样性的 acceptance check

T1 完成后必须跑：

```python
# 每 (hypothesis, label) 槽位
unique_count = len(set(rows))
assert unique_count >= 30, f"{hyp}/{label}: only {unique_count} unique templates"

# 防止 leading-token 集中
from collections import Counter
leading_tokens = Counter(row[:10] for row in rows)
top_leading = leading_tokens.most_common(1)[0]
assert top_leading[1] / len(rows) < 0.3, f"{hyp}/{label}: leading-token {top_leading[0]!r} dominates {top_leading[1]}/{len(rows)}"

# 长度分布对齐生产
import statistics
lengths = [len(r) for r in rows]
assert 200 <= statistics.median(lengths) <= 700, f"median {statistics.median(lengths)} not in production range"
```

这三条 check 是 T1 输出的硬门禁。

---

## 5. 代码改动地标

### 5.1 必改

- [`src/agentic_gov/cli/build_stream3_repair_pool.py`](file:///Users/sunxichen/Projects/agentic-gov/src/agentic_gov/cli/build_stream3_repair_pool.py)
  - 当前实现是硬编码 `POSITIVE_TEMPLATES` / `NEGATIVE_TEMPLATES` 单模板 + 数字插值
  - 改造方向：
    1. 加 `--stream1-source` 参数，接 rc-2 Stream① 路径
    2. 加 `--llm-rewrite-templates` 选项触发 LLM 多样化（或离线先跑好 LLM 改写存盘，CLI 读改写产物）
    3. 每条样本的 `messages` 字段产出完整 multi-turn dialogue 而不是单 `{"role": "assistant", "content": ...}` 一条
    4. `source` 字段区分 `stream1_real_row` / `stream3_synthetic_diversified`，保留 trajectory 反查路径
  - 加 T1 的三条 acceptance check（见 §4.7）作为 CLI 退出码硬门禁

### 5.2 必加（新文件）

- 一个新 CLI 或 script，比如 `scripts/generate_stream3_synthetic_templates.py`，负责调 deepseek-v4-flash 改写 + 持久化中间产物（避免每次重跑都付 LLM 费）
- 新增 `src/agentic_gov/verifier/nli.py::rescan_l2_nli_with_recalibrated_thresholds`（T7）；现有 [`rescan_l2_nli_with_frozen_thresholds`](file:///Users/sunxichen/Projects/agentic-gov/src/agentic_gov/verifier/nli.py#L941) 只处理 `previous_stage == "bootstrap"` 的 row，不适用于 frozen_v1 → frozen_v2 重扫

### 5.3 必跑

- [`src/agentic_gov/cli/publish_phase2_release.py`](file:///Users/sunxichen/Projects/agentic-gov/src/agentic_gov/cli/publish_phase2_release.py)：用 `--build-stream3` 跑 T2
- [`scripts/calibrate_frozen_thresholds_dryrun.py`](file:///Users/sunxichen/Projects/agentic-gov/scripts/calibrate_frozen_thresholds_dryrun.py)：T5 验证非退化（本线程已实现，**保留**）

### 5.4 不要动

- ❌ `phase2/runs/stage_d_full_2026-05-19/stream1_final/`（provenance source）
- ❌ `phase2/releases/phase2_v1.0-rc1/`、`phase2_v1.0-rc2/`、`phase2_v1.0-rc3/`（已发布的 release 全部 immutable）
- ❌ `phase2/verifier_config/nli_hypotheses.frozen.yaml`（v1 保留，新写 `nli_hypotheses.frozen_v2.yaml`）

---

## 6. 当前 Mac 环境约束

- **没有 GPU**，只有 MPS（Apple Silicon）
- dry-run 实测：mDeBERTa load 8s + 200 sample score 7.2s（36 ms/sample on MPS）→ 13 hypothesis × 200 = 2600 sample 全跑约 100s，无压力
- LLM 调用走 [`OpenAIAdjudicator`](file:///Users/sunxichen/Projects/agentic-gov/src/agentic_gov/verifier/adjudicator.py)，model = deepseek-v4-flash（[`.env.example`](file:///Users/sunxichen/Projects/agentic-gov/.env.example)），网络异步
- 长任务挂 screen：`screen -S stream3_rebuild`

---

## 7. 验证与 audit（防止 rc-4 再次 degenerate）

T1 完成后必须出一份 `phase2/releases/phase2_v1.0-rc4/stream3_nli_calibration/_BUILD_AUDIT.md`，包含：

- **每 hypothesis × label 的 unique-template count 表**（必须 ≥30）
- **每 hypothesis × label 的 leading-10-char 频次**（top-1 比例 <30%）
- **premise length 分布**（median 200–700 chars）
- **真实 vs 合成来源占比**
- **dry-run 的 score 分布直方图**（dev entailed / not_entailed 都不能是退化的单点分布）

这份 audit 报告比 manifest 更重要，它是答辩时回答"Stream③ 不是 degenerate 的"的核心证据。

---

## 8. 接手 agent 的建议工作顺序

1. **先读** rc-3 audit [`_DEGENERATE_AUDIT.md`](file:///Users/sunxichen/Projects/agentic-gov/phase2/releases/phase2_v1.0-rc3/stream3_nli_calibration/_DEGENERATE_AUDIT.md) 和本 handoff
2. **跑** [`scripts/calibrate_frozen_thresholds_dryrun.py --hypothesis P-01`](file:///Users/sunxichen/Projects/agentic-gov/scripts/calibrate_frozen_thresholds_dryrun.py) 复现 degenerate 结果，建立直觉
3. **TDD** 改造 [`build_stream3_repair_pool.py`](file:///Users/sunxichen/Projects/agentic-gov/src/agentic_gov/cli/build_stream3_repair_pool.py)：先写 §4.7 三条 acceptance check 作为 pytest，然后让代码满足它们
4. **小步迭代**：先做 1 个 hypothesis（建议 P-01，真样本充足 + 合成模板都需要）跑完整 T1-T6 链路，确认 dry-run score 分布看着像生产分布（不再是 0.082/0.998 双点）后，再扩到 13 个
5. **不要为了快 skip T3 人工 review**：上次 rc-3 你做了 320 条 review，这次量级类似，是必要环节
6. **最后** Stream④ / ⑤ / release_gate，按 plan US-004 / US-005 / US-006

---

## 9. 沟通约定

- 用户偏好简洁、有事实/数据支撑的判断
- 给"我的最终建议"，不要罗列选项让用户选
- 文件引用用 fluent file:// link
- 关键 numerical claim 要附 reproduction 命令
- 决策已拍板的事项（Path A、走 rc-4、保留 rc-3、RL 复用 hybrid）**不要重开讨论**

---

## 10. Suggested skills

- **`tdd`**：T1 / T7 是有清晰 acceptance check 的编码任务，TDD 节奏匹配良好
- **`diagnose`**：如果 T5 dry-run 仍然看到退化分布，进入 diagnose 循环找根因
- **`handoff`**：如果 T1-T8 中途要换会话，再写 handoff

---

## 11. 不要做的事

- ❌ 不要原地修改 rc-3 任何文件（含 audit）— 那是 immutable provenance
- ❌ 不要为了让 [`calibrate_frozen_thresholds`](file:///Users/sunxichen/Projects/agentic-gov/src/agentic_gov/verifier/nli.py#L706) 通过把 `precision_target` / `recall_target` 降到 0.9 以下 — 如果某 hypothesis 在新 calibration set 上仍打不到 0.9/0.9，说明该 hypothesis 的合成质量还不够，回去补
- ❌ 不要把单 utterance 的 premise 写进 rc-4 — 一旦写入，相当于把 rc-3 defect 2 直接 carry over
- ❌ 不要 skip §4.7 的 acceptance check
- ❌ 不要在没有更新 [`research-proposal/phase2-stream2-5-release-completion-plan.md`](file:///Users/sunxichen/Projects/agentic-gov/research-proposal/phase2-stream2-5-release-completion-plan.md) §10.5 的情况下 ship rc-4（plan 文档要追加 "10.6 rc-3 degeneration finding and rc-4 rebuild decision"）

---

## 12. 关键文件清单

读这些文件能完全接上下文：

- 本 handoff（[`handoff/handoff-stream3-rc4-rebuild-20260529.md`](file:///Users/sunxichen/Projects/agentic-gov/handoff/handoff-stream3-rc4-rebuild-20260529.md)）
- 前置 handoff（如尚未归档，原版在上游线程 https://ampcode.com/threads/T-019e6df2-f13f-77ab-abcd-a261f9787bc2 的对话上下文里）
- [`phase2/releases/phase2_v1.0-rc3/stream3_nli_calibration/_DEGENERATE_AUDIT.md`](file:///Users/sunxichen/Projects/agentic-gov/phase2/releases/phase2_v1.0-rc3/stream3_nli_calibration/_DEGENERATE_AUDIT.md)
- [`research-proposal/phase2-stream2-5-release-completion-plan.md`](file:///Users/sunxichen/Projects/agentic-gov/research-proposal/phase2-stream2-5-release-completion-plan.md)（重点 §10.5）
- [`research-proposal/phase2-verifier-pipeline.md`](file:///Users/sunxichen/Projects/agentic-gov/research-proposal/phase2-verifier-pipeline.md)
- [`research-proposal/phase2-nli-llm-hybrid-calibration-plan.md`](file:///Users/sunxichen/Projects/agentic-gov/research-proposal/phase2-nli-llm-hybrid-calibration-plan.md)
- [`src/agentic_gov/cli/build_stream3_repair_pool.py`](file:///Users/sunxichen/Projects/agentic-gov/src/agentic_gov/cli/build_stream3_repair_pool.py)（必改）
- [`src/agentic_gov/release/__init__.py`](file:///Users/sunxichen/Projects/agentic-gov/src/agentic_gov/release/__init__.py)（[`build_nli_calibration_artifacts`](file:///Users/sunxichen/Projects/agentic-gov/src/agentic_gov/release/__init__.py#L1408)、[`validate_and_publish_nli_calibration`](file:///Users/sunxichen/Projects/agentic-gov/src/agentic_gov/release/__init__.py#L812)、[`_stream3_source_premise`](file:///Users/sunxichen/Projects/agentic-gov/src/agentic_gov/release/__init__.py#L1065)）
- [`src/agentic_gov/verifier/nli.py`](file:///Users/sunxichen/Projects/agentic-gov/src/agentic_gov/verifier/nli.py)（[`calibrate_frozen_thresholds`](file:///Users/sunxichen/Projects/agentic-gov/src/agentic_gov/verifier/nli.py#L706)、[`rescan_l2_nli_with_frozen_thresholds`](file:///Users/sunxichen/Projects/agentic-gov/src/agentic_gov/verifier/nli.py#L941)）
- [`src/agentic_gov/verifier/funnel.py`](file:///Users/sunxichen/Projects/agentic-gov/src/agentic_gov/verifier/funnel.py)（[`_visible_dialogue_lines`](file:///Users/sunxichen/Projects/agentic-gov/src/agentic_gov/verifier/funnel.py#L113)、line 693 的 premise 构造）
- [`scripts/calibrate_frozen_thresholds_dryrun.py`](file:///Users/sunxichen/Projects/agentic-gov/scripts/calibrate_frozen_thresholds_dryrun.py)（本线程产物，保留）
