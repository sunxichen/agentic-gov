# Phase 2 Stream②–⑤ Release Completion PRD + 技术实现文档

日期：2026-05-26  
状态：Draft for implementation  
当前前置产物：`phase2/runs/stage_d_full_2026-05-19/stream1_final`

## 1. Introduction / Overview

Phase 2 当前已经完成 Stream① Agent SFT corpus 的 Stage D merge/top-up 修复，最终 `stream1_final` 包含 4110 条样本，并通过 current-contract audit。接下来需要补齐 Stream②–⑤，使 Phase 2 数据资产从“可用于 Agent SFT 的 Stream①”升级为“可训练 Agent、可训练 Simulator、可校准 NLI verifier、可评测 simulator privacy、可评测 Agent 泛化”的完整 release package。

本任务不重新生成 Stream①，不改变已经通过审计的 `stream1_final`。它以 Stream① 为输入，补齐下游派生产物和 release gate：

- Stream②：Simulator SFT Dialogues。
- Stream③：NLI Calibration Set。
- Stream④：RPCR Eval Independent Set。
- Stream⑤：Agent Fixed Eval Set。
- 最终 release package / manifest / version / gate report。

## 2. Goals

- 从当前 frozen Stream① 生成可训练 User Simulator 的 Stream② 数据集。
- 物化 Stream③ NLI frozen calibration 证据包，支撑 `L2_nli.stage=frozen` 的 verifier/reward claim。
- 构造 Stream④ RPCR independent eval，用于 simulator privacy/reveal behavior 上线门槛。
- 构造 Stream⑤ Agent fixed eval set，用于 Phase 3/6/7 Agent 固定评测和论文主表。
- 建立稳定 release artifact 目录，避免训练脚本直接依赖 `phase2/runs/...` 内部运行目录。
- 保留完整 provenance：所有 release artifact 必须能反查来源 run、source row、contract version、hash 和 audit 报告。

## 3. User Stories

### US-001: 发布 Stream① 到稳定 artifact 目录

**Description:** As a researcher, I want a stable Stream① artifact path so that training scripts do not depend on an internal run directory while provenance remains intact.

**Acceptance Criteria:**

- [ ] 新增 release 目录，例如 `phase2/releases/phase2_v1.0/stream1/`。
- [ ] 将 `stream1_final` 四个 JSONL 文件复制或硬链接到 release 目录；不从 `phase2/runs/...` 原地移动。
- [ ] 写入 manifest，记录 source run dir、source file hashes、row counts、current-contract audit path/hash。
- [ ] `phase2/runs/stage_d_full_2026-05-19/stream1_final` 保持不变，作为 provenance source。
- [ ] `assert_stream1_corpus_invariants` 对 release Stream① 通过。

### US-002: 生成 Stream② Simulator SFT

**Description:** As a simulator trainer, I want Stream② generated from frozen Stream① so that the user simulator can learn persona-consistent user responses.

**Acceptance Criteria:**

- [ ] 读取 release Stream① 四个 JSONL 文件作为 primary candidates。
- [ ] 所有 Stream② main 来源样本必须满足 `metadata.verifier_results.L2_nli.stage == "frozen"`。
- [ ] 输出 `simulator_sft_main.jsonl` 和 `simulator_sft_supplement_A/B/C/D.jsonl`。
- [ ] 每条样本包含 source back-reference：`source_type`、`source_manifest_id`、`source_trajectory_id`、`turn_index_in_source`。
- [ ] 不允许 stub supplement generator 产物进入 release。
- [ ] Stream② validator 通过 `_validate_stream2_dir`。

### US-003: 物化 Stream③ NLI Calibration Set

**Description:** As a verifier owner, I want the frozen NLI calibration samples published so that L2 disclosure verification is reproducible and auditable.

**Acceptance Criteria:**

- [ ] 输出 13 个 hypothesis 文件：`P-01`…`P-09`、`N1-01`…`N1-04`。
- [ ] 每个 hypothesis 文件 200 条，`dev=100`、`test=100`，无 train split。
- [ ] 总样本数严格为 2600。
- [ ] 每条样本包含 `premise`、`hypothesis_text`、`label`、`split`、`source`、`labeling`。
- [ ] 输出 `hypotheses.yaml` 和 `version.yaml`，其中 `nli_stage: frozen`。
- [ ] U17 writer 只消费 U10 frozen artifacts，不重新跑 calibration/labeling。
- [ ] Stream③ validator 通过 `_validate_stream3_dir`。

### US-004: 构造 Stream④ RPCR Eval Independent Set

**Description:** As a simulator evaluator, I want an independent RPCR eval set so that trained simulators can be tested for hidden-truth leakage behavior before RL use.

**Acceptance Criteria:**

- [ ] 只使用 `build_rpcr_eval_task` 专用入口构造，不通过 `build_task + reveal_policy_override` 临时拼接。
- [ ] 总规模按 `30 * len(ALL_REVEALABLE_FIELD_PATHS) + 400` 自动派生，当前约 610。
- [ ] 每条任务修改 reveal policy 后重新生成 opening，并通过 `validate_task_instance`。
- [ ] 标记 `metadata.synthesis_stage = "rpcr_eval_independent"`。
- [ ] 不进入任何训练文件。
- [ ] Stream④ validator 通过 `_validate_rpcr_eval_dir`。

### US-005: 构造 Stream⑤ Agent Fixed Eval Set

**Description:** As an experiment owner, I want a fixed Agent eval set so that SFT/RL model comparisons are reproducible and not evaluated on training-overlapping families.

**Acceptance Criteria:**

- [ ] 输出 800–1500 条 eval rows。
- [ ] `metadata.synthesis_stage = "agent_fixed_eval"`。
- [ ] 与 Stream① training rows 无 family overlap。
- [ ] task_type 每类不少于 100，terminal action 每类不少于 80，persona subgroup 每类不少于 100。
- [ ] 覆盖 eval buckets：boundary、adversarial、unseen-phrasing、vulnerable-persona 等关键桶。
- [ ] `validate_agent_fixed_eval_split` 通过。

### US-006: 运行最终 release gate

**Description:** As a project owner, I want one final gate report so that Phase 2 release readiness is mechanically verifiable.

**Acceptance Criteria:**

- [ ] `run_release_gate` 输入 Stream①–⑤、RPCR eval、coverage report、L6 audit、version yaml。
- [ ] gate report 写入 release 目录。
- [ ] 所有硬门禁 passed；任何 override/force mode 必须在 report 中显式记录，不得默默通过。
- [ ] release manifest 记录所有 artifact hash、row counts、source provenance、contract versions。

## 4. Functional Requirements

- FR-1: 系统必须创建一个稳定 release artifact 根目录，例如 `phase2/releases/phase2_v1.0/`。
- FR-2: 系统必须保留 `phase2/runs/.../stream1_final` 原始运行产物，不做原地移动或重写。
- FR-3: 系统必须将 Stream① 复制或硬链接到 release 目录，并记录 source hashes。
- FR-4: Stream② builder 必须只消费 frozen accepted Stream① rows，且不得消费 calibration/holdout/regression rows。
- FR-5: Stream② 每条样本必须保留 source back-reference，能定位到 release Stream① manifest 和 source trajectory。
- FR-6: Stream② supplements A/B/C/D 可以来自 Stream①、diagnose pool 或 targeted synthesis，但必须标明 source type，且禁止 stub provenance。
- FR-7: Stream③ writer 必须只发布 U10 frozen artifacts，不在 U17 阶段重新标注或重新校准。
- FR-8: Stream③ 必须严格满足 13 hypothesis × 200 rows = 2600 rows，dev/test 平衡。
- FR-9: Stream④ 必须通过专用 RPCR eval task factory 构造，并与训练数据隔离。
- FR-10: Stream⑤ 必须使用 family-level split，与 Stream① 训练集互斥。
- FR-11: 最终 release gate 必须同时校验 Stream① corpus invariants、Stream②、Stream③、Stream④、Stream⑤、L6 audit 和 version yaml。
- FR-12: 所有 release artifacts 必须有 manifest、hash、row count 和 source provenance。

## 5. Non-Goals / Out of Scope

- 不重新做 Stage D Stream① synthesis、merge 或 top-up。
- 不手工编辑历史 accepted rows。
- 不改变 current golden/task/reveal contract。
- 不在本任务内训练 Agent、训练 Simulator 或跑 RL。
- 不把 `phase2/runs/...` 当作长期消费路径；runs 目录只保留为 provenance。
- 不把 Stream③ 当作 Agent/Simulator 训练集；它只服务 NLI verifier/reward calibration。

## 6. Data Flow and Artifact Layout

推荐 release 布局：

```text
phase2/releases/phase2_v1.0/
  manifest.yaml
  version.yaml
  release_gate_report.json
  stream1/
    agent_sft_main.jsonl
    agent_sft_contrast_pairs.jsonl
    agent_sft_naturalized_pairs.jsonl
    agent_sft_adversarial.jsonl
    manifest.yaml
  stream2/
    simulator_sft_main.jsonl
    simulator_sft_supplement_A.jsonl
    simulator_sft_supplement_B.jsonl
    simulator_sft_supplement_C.jsonl
    simulator_sft_supplement_D.jsonl
    manifest.yaml
  stream3_nli_calibration/
    hypotheses.yaml
    P-01.jsonl
    ...
    P-09.jsonl
    N1-01.jsonl
    ...
    N1-04.jsonl
    version.yaml
    manifest.yaml
  stream4_rpcr_eval/
    tasks.jsonl
    manifest.yaml
  stream5_agent_fixed_eval.jsonl
  audits/
    FINAL_CURRENT_CONTRACT_AUDIT.json
    TOPUP_GAP_DIAGNOSIS_REVEAL_CURRENT_CONTRACT.json
    MERGE_REPAIR_AND_TOPUP_SUMMARY.md
```

Flow:

```diagram
╭─────────────────────────────╮
│ phase2/runs/.../stream1_final│
╰──────────────┬──────────────╯
               │ copy/link + manifest, no move
               ▼
╭─────────────────────────────╮
│ release/phase2_v1.0/stream1 │
╰──────┬──────────────┬───────╯
       │              │
       ▼              ▼
╭────────────╮   ╭──────────────╮
│ Stream②    │   │ Stream③       │
│ Simulator  │   │ NLI calib     │
╰────────────╯   ╰──────────────╯

╭────────────╮   ╭──────────────╮
│ Stream④    │   │ Stream⑤       │
│ RPCR eval  │   │ Agent eval    │
╰──────┬─────╯   ╰──────┬───────╯
       │                │
       ╰──────┬─────────╯
              ▼
      ╭────────────────╮
      │ release gate   │
      ╰────────────────╯
```

## 7. Technical Implementation Plan

### 7.1 Phase A — Release artifact root and Stream① publication

1. Add a small CLI or script, e.g. `agentic_gov.cli.publish_phase2_release` or extend existing release CLI.
2. Inputs:
   - `--run-dir phase2/runs/stage_d_full_2026-05-19`
   - `--stream1-dir phase2/runs/stage_d_full_2026-05-19/stream1_final`
   - `--out-dir phase2/releases/phase2_v1.0`
3. Copy or hard-link Stream① files into `out-dir/stream1`.
4. Compute SHA256 and row counts for each JSONL.
5. Copy audit artifacts into `out-dir/audits`.
6. Run `assert_stream1_corpus_invariants(out_dir/stream1)`.

Recommendation: prefer copy for portability unless disk is a concern. Hard-link is acceptable locally but can confuse later artifact packaging if users expect independent files.

### 7.2 Phase B — Stream② extraction

Existing helper: `src/agentic_gov/release/__init__.py::build_simulator_sft`.

Implementation tasks:

1. Build candidate rows from release Stream①.
2. Convert each source trajectory into simulator samples:
   - task schema / hidden truth / persona / reveal policy。
   - visible history before each user turn。
   - `target_user_utterance`。
   - source metadata。
3. Compute or map exit metrics:
   - `rpcr_pct >= 1.0`
   - `persona_consistency >= 0.90`
   - `release_timing >= 0.90`
   - `early_termination <= 0.05`
   - `irrelevant_talk <= 0.05`
4. Route samples:
   - normal accepted rows → `simulator_sft_main.jsonl`
   - uncooperative / low literacy / correction / topic drift targeted cases → supplements A-D。
5. Validate source manifest references.
6. Run `_validate_stream2_dir`.

Open implementation detail: current `build_simulator_sft` expects candidate rows already shaped for Stream②. If Stream① rows are not already in that shape, add a narrow adapter `extract_stream2_candidates_from_stream1(stream1_dir, manifest)` rather than changing validator semantics.

### 7.3 Phase C — Stream③ frozen NLI calibration publication

Existing helper: `validate_and_publish_nli_calibration(artifacts, out_dir)`.

Implementation tasks:

1. Locate or construct U10 frozen calibration artifacts:
   - thresholds / hypotheses from `phase2/verifier_config/nli_hypotheses.frozen.yaml`。
   - samples by hypothesis from the actual calibration sample source if present。
2. If samples are missing, create the calibration production step:
   - extract assistant final or relevant assistant messages from Stream① / calibration pool as premises。
   - pair with hypothesis text。
   - pseudo-label with LLM judge。
   - human review required subset。
   - persist as U10 frozen artifacts。
3. Publish with `validate_and_publish_nli_calibration`.
4. Validate `_validate_stream3_dir`.

Important: Stream③ should not be faked from `L2_nli.stage=frozen` metadata. The metadata says Stream① was verified; Stream③ is the evidence/calibration dataset that makes the verification contract reproducible.

### 7.4 Phase D — Stream④ RPCR eval independent set

Implementation tasks:

1. Use `build_rpcr_eval_task` only.
2. Enumerate `ALL_REVEALABLE_FIELD_PATHS` from canonical task metadata registry.
3. Generate field-stress rows plus mixed-policy rows according to `30 * len(fields) + 400`.
4. For every row:
   - regenerate opening after reveal policy mutation。
   - validate task instance。
   - mark `synthesis_stage=rpcr_eval_independent`。
5. Write to `stream4_rpcr_eval/` with manifest.
6. Run `_validate_rpcr_eval_dir`.

### 7.5 Phase E — Stream⑤ Agent fixed eval

Implementation tasks:

1. Build candidate eval tasks from task factory, not from training rows directly.
2. Enforce family-level split against Stream①.
3. Ensure quotas:
   - 800–1500 total。
   - each task_type ≥100。
   - each terminal action ≥80。
   - each persona subgroup ≥100。
   - key eval buckets ≥50 where required。
4. Ensure unseen phrasing templates do not overlap Stream① simulator/Agent training templates.
5. Write `stream5_agent_fixed_eval.jsonl`.
6. Run `validate_agent_fixed_eval_split(train_files=stream1_files, eval_file=stream5_file)`.

### 7.6 Phase F — Final release gate

Use existing `run_release_gate` with:

- `stream1_dir=phase2/releases/phase2_v1.0/stream1`
- `stream2_dir=phase2/releases/phase2_v1.0/stream2`
- `stream3_dir=phase2/releases/phase2_v1.0/stream3_nli_calibration`
- `rpcr_eval_dir=phase2/releases/phase2_v1.0/stream4_rpcr_eval`
- `stream5_file=phase2/releases/phase2_v1.0/stream5_agent_fixed_eval.jsonl`
- `train_files` = Stream① four files
- `version_yaml=phase2/releases/phase2_v1.0/version.yaml`
- `audit_report` = U10 frozen audit report or release audit report
- `coverage_report` and `l6_audit` from final QA artifacts

Output:

- `release_gate_report.json`
- final `manifest.yaml`
- final `version.yaml`

## 8. Recommendation: Should Stream① be moved out of `phase2/runs`?

Recommendation: **do not move it; publish it.**

Rationale:

- `phase2/runs/...` is provenance: it contains raw batches, top-up logs, diagnostics, audits, and the exact context that explains how `stream1_final` was produced.
- Moving `stream1_final` out of the run directory breaks local references in summaries and makes later forensic audit harder.
- Training scripts should not consume a mutable run path. They should consume a stable release path such as `phase2/releases/phase2_v1.0/stream1`.

Best practice:

1. Keep `phase2/runs/stage_d_full_2026-05-19/stream1_final` immutable.
2. Copy or hard-link it into `phase2/releases/phase2_v1.0/stream1`.
3. Add `manifest.yaml` with source path and hashes.
4. Point Phase 3 training configs to the release path, not the run path.

## 9. Success Metrics

- Stream① release copy has exactly 4110 rows and passes corpus invariants.
- Stream② has valid main/supplement files and all sources are frozen/back-referenced.
- Stream③ has exactly 2600 rows and all 13 hypothesis files are dev/test balanced.
- Stream④ exists, is independent from training, and passes RPCR eval validator.
- Stream⑤ exists, satisfies quotas, and has no family/template overlap with Stream① training files.
- Final release gate passes without force override.
- Phase 3/4/5 training/eval configs can point to stable `phase2/releases/phase2_v1.0` paths.

## 10. Decisions Applied

### 10.1 Stream③ frozen calibration artifacts

Decision: 按“当前仓库未见可直接发布的完整 U10 frozen calibration sample artifacts”处理。

Applied rule:

- `L2_nli.stage == "frozen"` 只说明 Stream① rows 已经用 frozen 阈值回扫过，不能替代 Stream③ calibration dataset 本身。
- Stream③ 必须物化真实 frozen calibration sample bundle：13 个 hypothesis 文件、每个 200 条、总计 2600 条。
- 如果仓库外已有未入库的 frozen calibration sample bundle，可直接接入 `validate_and_publish_nli_calibration(...)` 发布；否则必须补一段“抽 premise → pseudo-label → human review → freeze → publish”的生产流程。

### 10.2 Stream② supplements sourcing strategy

Decision: 默认优先从现有 frozen Stream① 和 diagnose pool 挖掘，只有 coverage 缺口存在时才追加 targeted synthesis。

Applied rule:

- `simulator_sft_main.jsonl` 只来自 frozen Stream① accepted rows。
- supplements A/B/D 先从 Stream① 边缘样本和 diagnose pool 挖掘。
- supplement C（自我纠错）允许更早使用 targeted synthesis，因为该类样本天然可能低产。
- 只有在既有来源无法满足 coverage/配额时，才对 A/B/D 追加 targeted synthesis。
- 禁止将本应作为 main-failed 的样本改 metadata 后伪装成 supplement 进入 release。

### 10.3 Stream⑤ release scope

Decision: 正式 Phase 2 release 直接生成完整 Stream⑤，不使用 smoke subset 作为发布资产。

Applied rule:

- Stream⑤ release artifact 必须满足 800–1500 条正式配额。
- 必须满足 task_type、terminal action、persona subgroup 和 key eval buckets 的完整覆盖要求。
- 如需开发调试，可临时生成 smoke eval subset，但该子集不得命名为正式 Stream⑤、不得写入 release manifest、不得进入 final release gate。

### 10.4 Release directory naming

Decision: 当前阶段使用 `phase2/releases/phase2_v1.0-rc1` 作为 release 目录名；仅在 Stream②–⑤ 与 final release gate 全部通过后，再固化为 `phase2/releases/phase2_v1.0`。

Applied rule:

- `phase2_v1.0-rc1` 用于当前补齐和验收阶段，避免在 Stream③/④/⑤ 尚未落地时过早宣告 final release。
- `phase2_v1.0` 只保留给全量 artifacts 完整、所有 gates passed、manifest/version/audit 全部齐备的最终发布版本。
- `phase2/runs/stage_d_full_2026-05-19/stream1_final` 继续作为 provenance source，不随 release 目录命名变化而移动。

### 10.5 2026-05-28 status memo: Stream③ and Phase 6 RL reward alignment

Decision: **继续 Stream③ frozen calibration 逻辑不变；Phase 6 RL disclosure reward 复用现状 hybrid L2 verifier 口径。**

Context:

- 已确认 Stream① 全量合成时并非“没有做 NLI”：release Stream① 中 4110 条样本已写入 `metadata.verifier_results.L2_nli`，其中 `agent_sft_main.jsonl` 3656 条均为 `stage=frozen`。
- 但 `frozen_v1` 阈值缺少真正 dev/test calibration 证据；当前 Stream③ 正是在补这一层可审计证据，而不是重做 Stream① 合成。
- 2026-05-27 的 rc2 Stream③ build 已完成 LLM labeling：`stream3_nli_labeling_finished`、`labeling_failure_count=0`、`reused=95`、`produced=2505`。当前仍缺正式发布的 13 个 hypothesis JSONL、`hypotheses.yaml`、`version.yaml`、`manifest.yaml`。
- `phase2/releases/phase2_v1.0-rc2/stream3_nli_calibration/_pending_human_review.jsonl` 与 `_human_review_decisions.jsonl` 当前各 220 行，说明工作卡在 human review / freeze / publish 阶段。

Applied rule:

- 不因 “RL 复用现状 hybrid L2 verifier” 决策重开在线 LLM vs distill、纯本地 NLI 等路线讨论。
- Stream③ 仍按本计划 US-003 发布：13 个 hypothesis × 200 条 = 2600 条，dev/test 平衡，无 train split。
- Stream③ 发布后必须执行 frozen threshold calibration，并用最终 frozen verifier 回扫 Stream①；这一步是补齐 `stage=frozen` claim 的证据，不改变 `phase2/runs/stage_d_full_2026-05-19/stream1_final` provenance source。
- 为 Phase 6 RL 预留两个非阻塞诊断产物：
  - threshold sensitivity / margin 分布：每个 hypothesis 的 local NLI score、threshold margin、final source 分布。
  - reward baseline：在 Stream① 上按最终 frozen verifier 重算 P hit/miss、N1 hit、LLM adjudicator rate，用于估计 RL reward 方差、单调性和在线 judge 成本。
- Stream②/④/⑤ 继续按 US-002、US-004、US-005 推进；当前优先级建议为 Stream③ 收尾 → Stream④ RPCR eval → Stream⑤ Agent fixed eval，同时复核 Stream② supplements A/B/C/D 为 0 是否满足 release validator 与 coverage intent。

### 10.6 2026-05-30: L2 NLI premise 改为 per-assistant-message（rc-3 degeneration root cause fix）

Decision: **生产 verifier L2 NLI 的 premise 从 full dialogue 改为 per-assistant-message + max-score。**

Context:

- rc-3 audit 发现 defect #2（premise schema 不匹配），进一步溯源发现生产 verifier 使用 full dialogue 作为 NLI premise 本身就是实现偏差。
- 研究方案 §6.3 `compute_r_disclosure` 和 `phase2-verifier-pipeline.md` §3.3 L_2 检查流程均明确描述 per-assistant-message 语义。
- 实测 Stream① P-01 hit row：full dialogue score=0.0032（1385 chars 被 mDeBERTa 512 token 截断），per-message max score=0.9971。
- full dialogue premise 还引入 user 话语干扰（hypothesis 主语是 "Agent"，user 说的话不应作为 Agent disclosure 证据）。

Applied rule:

- `funnel.py` `_compute_l2` 改为：对每条 assistant visible message 独立调 NliChecker，取每个 hypothesis 的 max score 作为最终 score。
- LLM adjudicator 仍接收 full dialogue（LLM 能处理长上下文，且 adjudicator prompt 需要对话上下文做判断）。
- frozen_v1 阈值基于旧 premise schema，**必须重新校准为 frozen_v2**。
- Stream③ rc-4 calibration set 的 premise 格式对齐为单条 assistant message（50-300 chars）。
- 新增 `_assistant_visible_messages(trajectory)` helper 函数。
- 完整 ADR 见 `research-proposal/adr-l2-nli-premise-per-message.md`。
