# Handoff: Phase 4 完成 → Phase 5 Verifier + Reward 管线实现

> 创建时间: 2026-06-07
> 工作目录: `/Users/sunxichen/Projects/agentic-gov`
> 分支: `sunxichen/phase5-verifier-reward`
> 上游 handoff: `handoff/handoff-phase2-to-phase3-20260601.md`、`handoff/handoff-simulator-inference-alignment-20260605.md`

---

## 0. 这次 handoff 要你做什么

实现 **Phase 5：Verifier + Reward 管线**——把一条 rollout 的 `EpisodeResult` 映射为 `reward_breakdown`（5 子项 + hard-violation 门控 → `R_total`），供 Phase 6 GRPO 与 Phase 3/7 eval 复用。

**权威文档（先读这两份，不要在本 handoff 里重复其内容）**：
- 实施规格：`research-proposal/phase5-reward-pipeline.md`（交付物清单 R1–R10、子项规格、release gate、验证）
- 偏离记录：`research-proposal/adr-phase5-reward-divergence-from-final-proposal.md`（与《最终研究方案》的 4 处有意偏离）

研究方案正文 `最终研究方案.md` §6.3 / §6.4 / §9 Phase 5 / §12 已回填指向上述两份文档的偏离提示块。

---

## 1. 当前状态（Phase 1–4 全部完成）

- Phase 1 sandbox / Phase 2 数据合成（rc4 release gate 全绿）/ Phase 3 Agent SFT（checkpoint-720）/ Phase 4 Simulator SFT（已冻结、过上线门槛）均已合入 `main`。
- 本分支 `sunxichen/phase5-verifier-reward` 从 `main` 切出，**reward 模块尚未动工**。
- 本次会话产出仅文档（spec + ADR + 正文回填），**未提交**。

---

## 2. 已锁定的关键决策（实现时必须遵守）

详见偏离 ADR；摘要：

- **D1 R_disclosure 用 NLI + LLM-judge 混合，且与 Phase 2 同源**：直接复用 `verifier/funnel.py` 的 L_2 hybrid 判定链，**不重写、不改回纯 NLI**。理由：frozen_v2 本就是分层混合产物（P-07/N1-03 为 hybrid-only），纯 NLI 不可达 90% 且会造成 train/reward skew。
- **D2 adjudicator 配置钉死为 Phase 2 实际值**：model = `deepseek-v4-flash`（经 `.env` 的 `OPENAI_MODEL` 注入；**不是**代码默认的 `deepseek-chat`，后者仅是 `adjudicator.py:23` 的兜底）、`temperature=0`、`enable_thinking=off`、`response_format=json_object`、`prompt_version=adjudicator_prompt_v1`、premise=per-assistant-message、frozen_v2 阈值 hash 一致。
- **D3 release gate 重述**：废弃"纯 NLI 每条 ≥90%"与"reward 字节级可复现"。新门槛 G1–G4 见 spec §6。
- **D4 hard violation 不建终态扫描器**：§6.4 的写入型语义违规被 sandbox subject-scoped precondition（§5.5）结构性拦截，产生不出"已落库违规"。运行时仅按 `adr-sandbox-error-hard-vs-efficiency` 的 error-code 判定；另写**不可达断言测试**固化保证。
- **D5 adjudicator 结果按 message-hash 缓存**：纯工程优化（省 API + RL 内复用），不作为硬门。

---

## 3. 建议的实现顺序

对照 spec §3 交付物清单与 §5 子任务：

1. `reward/schemas.py`（`RewardBreakdown` + `RewardConfig`）→ 先把数据契约钉死。
2. `reward/complete.py`：从 `verifier/funnel.py` 的 L_1 终态比对**抽取共享函数**（`compare_spec[terminal]` 子集 + no-write equality + 剥离 sandbox-only shadow table `runtime_policy`），避免 reward 与 verifier 口径分叉。
3. `reward/disclosure.py`：封装 L_2 hybrid 为可调用入口；务必复用 `derive_p_hypotheses`（terminal-conditioned，含 loan_repayment_query 双层 flow_variant dict）+ `HYPOTHESIS_BY_CONCEPT`；per-message premise。
4. `reward/escalate.py` / `efficiency.py` / `hard_violation.py` / `aggregate.py`。
5. `reward/config.py`（pin D2）+ `reward/cache.py`（D5）。
6. `runtime/` glue + 回归夹具 + 不可达断言测试。

**待你确认后冻结的开放点**：`P_turns` 的 `target_turns` 来源（spec §4.4 / §5 子任务 3）——候选是 golden_chain 步数 + required_slots 追问轮次估计，需对照 `schemas/task.py` 的 metadata 字段确认。

---

## 4. 关键代码地标

- 输入源：`src/agentic_gov/runtime/episode_runner.py`（`EpisodeResult`；`HARD_SANDBOX_ERRORS`@`:39` / `EFFICIENCY_SANDBOX_ERRORS`@`:50`）
- L_1 终态比对：`src/agentic_gov/verifier/funnel.py`
- L_2 hybrid：`src/agentic_gov/verifier/funnel.py` + `verifier/hybrid.py` + `verifier/nli.py` + `verifier/adjudicator.py`
- NLI 校准产物：`phase2/verifier_config/nli_hypotheses.frozen_v2.yaml`、`version.yaml`（`nli_stage: frozen`）；校准报告 `phase2/releases/phase2_v1.0-rc4/stream3_nli_calibration/_CALIBRATION_REPORT.md`
- Phase 6 监控（已建待挂，**不进 reward**）：`phase6/MONITORING.md`、`src/agentic_gov/runtime/simulator_leak_monitor.py`

---

## 5. 不要做的事

- ❌ 不要把 R_disclosure 改回纯 NLI（D1，ADR 决策一）。
- ❌ 不要用代码默认 `deepseek-chat`；用 `deepseek-v4-flash`（D2）。
- ❌ 不要把 simulator 侧信号（含 leak monitor）引入 reward 计算（`adr-simulator-information-boundary` / `phase6/MONITORING.md`）。
- ❌ 不要重新校准 frozen_v2（明确复用，不重标）。
- ❌ 不要为 §6.4 造终态 forbidden_side_effects 扫描器（D4）。
- ❌ 不要修改 `phase2/releases/` 下任何已发布产物。

---

## 6. 环境信息

- Python 3.12（`uv` 管理）；命令：`uv run ruff check .` / `uv run mypy` / `uv run pytest`。
- LLM：DeepSeek-v4-flash（API key 在 `.env`，**勿外泄**；`OPENAI_BASE_URL=https://api.deepseek.com`）。
- 本地 NLI 模型：`models/huggingface/MoritzLaurer__mDeBERTa-v3-base-mnli-xnli`。
- 设备：Apple Silicon MPS。

---

## 7. Suggested Skills

- **`tdd`**：reward 各子项有明确 I/O 与 acceptance（spec §4 / §6），适合 red-green-refactor；回归夹具是天然的 red 测试。
- **`improve-codebase-architecture`**：抽取 L_1 / L_2 为 verifier 与 reward 的共享层时，参考 CONTEXT.md / ADR 做去重，避免双份实现漂移。
- **`diagnose`**：若 reward 与 Phase 2 verifier 在同一 trajectory 上判定不一致（G1 同源断言失败），进入诊断循环定位配置漂移。
