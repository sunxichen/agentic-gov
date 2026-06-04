# Handoff: Phase 2 完成 → Phase 3 Agent SFT 启动

> 创建时间: 2026-06-01
> 工作目录: `/Users/sunxichen/Projects/agentic-gov`
> 分支: `sunxichen/phase3-sft`
> 上游 handoff: `handoff/handoff-stream3-rc4-rebuild-20260529.md`

---

## 1. 当前状态：Phase 2 Release Gate 全绿

`phase2/releases/phase2_v1.0-rc4/` 已通过 9/9 release gate（`_meta/release_report.yaml`）。

```
phase2/releases/phase2_v1.0-rc4/
├── _meta/release_report.yaml     ← ALL PASSED
├── version.yaml                  ← 含 Stream⑤ prompt version 记录
├── u10_frozen_audit_report.yaml
├── diagnostics/                  ← T8 RL 诊断产物
│   ├── margin_distribution.json
│   ├── reward_baseline.json
│   ├── adj_call_rate_estimate.json
│   ├── rescan_final_summary.json
│   └── rescan_diff.jsonl
├── stream1/ → ../phase2_v1.0-rc2/stream1  (4110 rows, 3996 post-rescan)
├── stream2/ → ../phase2_v1.0-rc2/stream2
├── stream3_nli_calibration/      ← 13×200=2600 samples
├── stream4_rpcr_eval/            ← 580 rows
└── stream5_agent_fixed_eval/     ← 1200 rows
    ├── eval.jsonl
    └── manifest.yaml
```

---

## 2. Phase 2 关键决策（Phase 3 必须遵守）

### 2.1 L2 NLI Verifier 改为 per-assistant-message + max-score

- **ADR**: `research-proposal/adr-l2-nli-premise-per-message.md`
- **实现**: `src/agentic_gov/verifier/funnel.py` → `_assistant_visible_messages()` + per-message scoring
- **LLM adjudicator 仍用 full dialogue**（LLM 能处理长上下文）
- **影响 Phase 3**: Phase 3 L2 eval 和 Phase 6 RL reward 都走这个 verifier，不需要额外适配

### 2.2 frozen_v2 阈值已切生产

- **配置**: `phase2/verifier_config/nli_hypotheses.frozen_v2.yaml`
- **代码**: `src/agentic_gov/verifier/nli.py` → `FROZEN_CONFIG_PATH` 已指向 frozen_v2
- **Override**: P-03 (0.9521→0.90), P-04 (0.9888→0.90)，理由见 yaml 内 `threshold_overrides`
- **Tier 分类**:
  - Tier 1 (NLI reliable, F1≥0.9): P-01, P-03, P-04, P-06, P-09, N1-01, N1-02, N1-04
  - Tier 2 (NLI useful + adjudicator): P-02, P-05, P-08
  - Tier 3 (hybrid-only): P-07, N1-03

### 2.3 Stream① 回扫结果

- 4110 → 3996 (drop 2.8%, 114 rows)
- **不执行 top-up**: ADR `research-proposal/adr-stream1-concept-deficit-no-topup.md`
- Phase 3 训练数据应使用 **3996 条 post-rescan passed rows**（通过 `rescan_diff.jsonl` 过滤 114 条 dropped）

### 2.4 RL 在线 judge 成本预估

- adj 调用率: 0.052 calls/row（主要来自 P-02）
- 成本: ¥0.038/1000 episodes（可忽略）
- 详见 `diagnostics/adj_call_rate_estimate.json`

### 2.5 Stream⑤ Opening Prompt Version

- Stream⑤ 使用 `phase2-step5-prep-v3`（金额格式约束更严）
- Stream① 使用更早版本（已冻结）
- 差异是 intentional，eval set 独立于训练集

---

## 3. Phase 3 启动条件（已满足）

| 条件 | 状态 |
|---|---|
| Stream① 四文件通过 `assert_stream1_corpus_invariants()` | ✅ |
| frozen_v2 阈值已切生产 | ✅ |
| Phase 3 代码骨架已存在 (`phase3/data/`, `phase3/eval/`, `phase3/llamafactory/`) | ✅ |
| Stream⑤ Agent Fixed Eval (1200 rows) | ✅ |
| 选型冻结: Qwen3-8B (Agent) / Qwen3-4B (Simulator) | ✅ (见 plan §1) |

---

## 4. Phase 3 工程计划参考

完整计划: `research-proposal/phase3-engineering-implementation-plan.md` (635 行)

核心交付物 9 块（B1-B9），按优先级：

| 块 | 路径 | 状态 |
|---|---|---|
| B1 | `phase3/data/convert_stream1_to_llamafactory.py` | ✅ 已存在 |
| B2 | `phase3/data/split_family.py` | ✅ 已存在 |
| B3 | `phase3/data/build_manifest.py` | ✅ 已存在 |
| B4 | `phase3/data/ablation.py` | ✅ 已存在 |
| B5 | `src/agentic_gov/verifier/format.py` | 需确认是否已提取 |
| B6 | `phase3/llamafactory/` | ✅ 已存在 |
| B7 | `phase3/eval/l1_format_eval.py` | ✅ 已存在 |
| B8 | `phase3/eval/l2_static_eval.py` | ✅ 已存在 |
| B9 | `phase3/eval/phase3_exit_gate.py` | ✅ 已存在 |

**注意**: 这些文件存在但可能是骨架/stub，需要确认实现完整度。

---

## 5. Phase 3 第一步建议

1. **确认 B1 转换器是否处理 rescan drop**: 114 条 dropped rows 需要从训练集排除。检查 `convert_stream1_to_llamafactory.py` 是否读 `rescan_diff.jsonl` 做过滤。
2. **跑 tokenization smoke test**: `phase3/llamafactory/smoke_test_tokenization.py`，确认 per-role loss mask 正确。
3. **确认 `<analysis>` 标签处理**: Phase 3 plan §6 决策是保留 `<analysis>` 不迁移到 `<think>`。确认 B1 转换器保留了 `<analysis>` 内容。

---

## 6. 关键代码地标

- L2 hybrid verifier: `src/agentic_gov/verifier/funnel.py` (per-message NLI + adjudicator)
- NLI checker: `src/agentic_gov/verifier/nli.py` (frozen_v2 config)
- Adjudicator: `src/agentic_gov/verifier/adjudicator.py` (DeepSeek LLM judge)
- Task factory: `src/agentic_gov/task_factory/expression.py` (opening generation)
- Release validators: `src/agentic_gov/release/__init__.py`
- Phase 3 plan: `research-proposal/phase3-engineering-implementation-plan.md`

---

## 7. 环境信息

- Python: 3.12 (`.venv/bin/python`)
- LLM: DeepSeek-v4-flash (API key in `.env`)
- NLI model: `models/huggingface/MoritzLaurer__mDeBERTa-v3-base-mnli-xnli` (local)
- Device: Apple Silicon MPS
- Git remote: `git@github.com:sunxichen/agentic-gov.git` (SSH, 当前网络不通需手动 push)
- 未 push commit: `46fdc59 phase2 rc-4 release gate passed: frozen_v2 + Stream④/⑤`

---

## 8. 不要做的事

- ❌ 不要重开 "per-message vs full-dialogue" 讨论（已决策，ADR 已写）
- ❌ 不要修改 `phase2/releases/` 下任何已发布产物
- ❌ 不要把 frozen_v2 阈值改回 frozen_v1
- ❌ 不要为 Stream① 做 top-up（已决策，ADR 已写）
- ❌ 不要把 `<analysis>` 改成 `<think>`（Phase 3 plan §6 决策）

---

## 9. Suggested Skills

- **`tdd`**: B1-B6 都有明确的 acceptance criteria，适合 red-green-refactor
- **`diagnose`**: 如果 tokenization smoke test 失败或 loss mask 不对，进入诊断循环
- **`to-issues`**: 如果需要把 Phase 3 plan 拆成 issue tickets
