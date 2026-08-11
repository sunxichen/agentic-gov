# P5-T3b Learnability Probe — CPU 侧构建报告（w9）

> 日期：2026-08-11 ｜ 阶段：Plan 030 / P5-T3b learnability probe（CPU 侧，0 provider / 0 CUDA）
> 授权：owner GPU receipt（sha `5ccce876…`，`phase6/artifacts/plan030_p5_t3b_learnability_probe_evidence/owner_learnability_probe_authorization_receipt.json`）
> 范围声明：本阶段**零 provider、零 GPU**——freeze 构建、executor host 校验、schedule 完整性全部为纯 CPU；后端（vLLM/NLI/adjudicator）仅由 executor 工厂在授权主机的 preflight 之后构造。

## 1. 实现摘要（三个新文件，未改 src/ 与既有 plan030_p5_*.py；t2_* 只读复用）

| 模块 | 职责 |
|---|---|
| `phase6/plan030_p5_t3b_probe_freeze.py`（新） | CPU freeze 构建：train 1,800 → 候选骨架 + 14,400 episode 调度 + wave1 子集（360×8=2,880）；receipt/membership 绑定；`verify` 逐字节重算（Rule 7）；`load_t3b_freeze_contract` + `deterministic_two_worker_partition` |
| `phase6/plan030_p5_t3b_probe_executor.py`（新） | T3b executor（T2 executor 模式）：`host-preflight`（fail-closed）/ `worker`（双 shard，`--wave1-only`）/ `merge-pairs`（Rule 8 增量持久化）；P5T3BVllmEpisodeExecutor（ckpt720 merged、无 LoRA）+ JRA hybrid 链（`build_jra_attestation(mode="probe")` → LocalTransformersNliChecker + frozen bundle + OpenAIAdjudicator deepseek-v4-flash **on**） |
| `phase6/plan030_p5_t3b_probe_analyze.py`（新） | 结果分析：band 分类（**复用 `t2_headroom.classify_count`/BAND 常量，只读不改**）+ B4 kill-point（≥8/8 非 Finish cell 有 ≥1 任务落 2-6/8 带，parity strict）+ wave1 停损（非 Finish cell wave1 全 dead → 停该 cell 扩量）；classification/per_cell/b4/summary 四输出 |

## 2. Freeze 与 Schedule（14,400 预算核对）

- **输入绑定**：membership `phase6/data/plan030_p5_t3b_members_v1/tasks.jsonl`（split=train 1,800；12 cell × 150；`may_enter_gradient=true` 全过；action 向量 Finish/Escalate/FWR = 600/600/600）；GPU receipt sha `5ccce876…` pin。
- **产物**（`phase6/artifacts/plan030_p5_t3b_learnability_probe_evidence/freeze/`）：
  - `p5_t3b_probe_execution_freeze.json`（sha `ab70a1d1…`，含 self_sha256 `3cf4fd82…`、membership/receipt/agent/judge 绑定、wave 拆分配额）
  - `p5_t3b_candidate_skeleton.jsonl`（1,800 候选，sha `3ee5c06c…`）
  - `p5_t3b_episode_schedule.jsonl`（**14,400** episodes = 1,800×K8，sha `36adf6a0…`）
  - `p5_t3b_wave1_schedule.jsonl`（**2,880** = 360×8，sha `5c2e6911…`）
  - `cpu_freeze_receipt.json` / `hashes.json` / `summary.json`
- **14,400 预算核对**：episode_budget 14,400 = train 1,800 × K=8 ✓；wave1 360 任务 × 8 = 2,880 ✓（每 cell×level 10 任务 × 36 桶，逐桶 80 episodes）；wave2 1,440 任务 × 8 = 11,520 ✓；1,800+1,440=…（wave1 360 + wave2 1,440 = 1,800 ✓）。
- **调度完整性（verify 重算）**：`VERIFY_PASS`——1,800×8 双射、episode_id 唯一、skeleton 绑定逐行校验、status 全 `K8_EPISODE_PENDING_NOT_EXECUTED`、wave1 ⊆ schedule、wave1 任务数 360。

## 3. 分片与 Wave 拆分

- `deterministic_two_worker_partition`：候选整分、严格对半（T2 的 576+576 是 1,152-episode 情形；T3b 全量 = **7,200+7,200**，wave1 = **1,440+1,440**——verify 已断言）。
- **Wave1 清单**（2,880 episodes / 360 任务）：36 个 cell×level 桶各 10 个 train 任务（members 文件序）；桶分布见表：

| cell × level | tasks | episodes | cell × level | tasks | episodes |
|---|---|---|---|---|---|
| abq×Esc L1/L2/L3 | 10×3 | 240 | lrq×FWR L1/L2/L3 | 10×3 | 240 |
| abq×Fin L1/L2/L3 | 10×3 | 240 | pur×Esc L1/L2/L3 | 10×3 | 240 |
| abq×FWR L1/L2/L3 | 10×3 | 240 | pur×Fin L1/L2/L3 | 10×3 | 240 |
| lrq×Esc L1/L2/L3 | 10×3 | 240 | pur×FWR L1/L2/L3 | 10×3 | 240 |
| lrq×Fin L1/L2/L3 | 10×3 | 240 | rent×Esc L1/L2/L3 | 10×3 | 240 |
| — | | | rent×Fin / rent×FWR L1/L2/L3 | 10×6 | 480 |

（36 桶合计 360 任务 / 2,880 episodes）

## 4. Executor 适配要点

- **host-preflight fail-closed 链**（按序）：freeze 精确 14,400 → agent identity=ckpt720 → receipt sha pin（`5ccce876…`）→ receipt 绑定（document_type/status/episode_budget/agent 路径/授权 host `autodl_digitalcnzz`/JRA judge 链含 LocalTransformersNliChecker+OpenAIAdjudicator deepseek-v4-flash）→ membership manifest 内容 sha → host 实测匹配 → GPU/模型身份测量 → execution_identity 写入。
- **worker**：`--shard 0|1`（分区 episode 集）+ `--wave1-only`（wave1 子集 2,880 → 1,440+1,440）；后端仅由 factory 在 `run_freeze_bound_k8_adapter` 门后构造；JRA hybrid：`build_jra_attestation(mode="probe", adjudicator_on=True)` → `build_judge()` → (LocalTransformersNliChecker, LimitedAdjudicator(OpenAIAdjudicator)) + `load_frozen_bundle()`；`resume=True`（增量持久化 Rule 8）；seed 记录但不被后端消费。
- **merge-pairs**：双 shard 对证据合并（冲突即错）+ rejected ledger + `episode_results.jsonl`（analyzer 输入契约：strict_success/r_complete/r_terminal/r_state，record_type `p5_t3b_episode_result`）。

## 5. Analyzer 复用与输出

- **只读复用**：`t2_headroom.classify_count` + BAND 常量（dead_pool/one_of_eight/learnable_band/saturated）；fail-closed 规则同 T2（每任务恰 K=8 行、strict_success 0/1、r_* ∈[0,1]、success=1 ⇒ r_complete=1.0；行数 <K → UNKNOWN/INCOMPLETE_K8）。
- **B4 kill-point**：8/8 非 Finish cell（Escalate+FWR × 4 task type）各有 ≥1 任务落 learnable 2-6/8 带（parity strict）→ PASS；否则 FAIL。
- **Wave1 停损**：任一非 Finish cell 的 wave1 任务全部 dead_pool → 停该 cell 扩量（B4 前置，回修任务/难度）。
- 输出：`classification_report.json` / `per_cell_report.json` / `b4_report.json` / `summary.json`。

## 6. 零 provider / 零 GPU 自检（全部通过）

1. **freeze verify**：`VERIFY_PASS`（逐字节重算；14,400 双射；wave1 2,880 ⊆ 14,400；分区 7,200+7,200 / 1,440+1,440）。
2. **executor host 校验 fail-closed**：本机（非授权 host）执行 `host-preflight` → 在 GPU/模型测量**之前**被拒：`host 'sunxichendeMacBook-Pro.local' is not the authorized host 'autodl_digitalcnzz（双 RTX 4090）'`——门链完整（freeze→receipt→membership→host）。
3. **schedule 完整性**：见 §2（verify 内断言）。
4. **analyzer 合成自检**（40 任务×8 合成结果，0 provider）：分类 40/40；band 分布正确；b4 6/8 FAIL 计数正确（one_of_eight 不算 learnable）；停损触发正确（lrq×Esc 全 dead → stop_loss=True）。产物在 `/tmp/t3b_analyze_selfcheck{,2}/`。
5. ruff/mypy：三新文件 All checks passed（own-code 0 error；预存 sr5 错误除外）。

## 7. 发射步骤（GPU host：autodl_digitalcnzz，双 RTX 4090）

1. `python phase6/plan030_p5_t3b_probe_executor.py host-preflight --output-dir <preflight_dir>`（在授权 host 上 → PASS，产出 execution_identity + partition_manifest）。
2. Wave1（先）：`worker --shard 0 --wave1-only --identity <identity> --output-dir <shard0>` 与 `worker --shard 1 --wave1-only …`（每 shard 1,440 episodes；`resume=True` 增量）。
3. `merge-pairs --shard0 … --shard1 … --merged-dir <merged> --identity …` → `episode_results.jsonl`。
4. Wave1 停损检查：`python phase6/plan030_p5_t3b_probe_analyze.py --results <merged>/episode_results.jsonl` → 读 `b4_report.json` 的 `wave1_stop_loss`；任一非 Finish cell 全 dead → 停该 cell 扩量回修；否则继续。
5. Wave2（补全 1,440 任务）：同 2-4（不带 `--wave1-only` 的对应子集；可用 episode_ids 限定）。
6. 全量后 analyze → `b4_report.json` 终判（B4 ≥8/8 parity strict）+ per_cell/difficulty 三指标。

## 8. 证据

- Freeze 产物目录：`phase6/artifacts/plan030_p5_t3b_learnability_probe_evidence/freeze/`（hash 见 §2）
- 模块：`phase6/plan030_p5_t3b_probe_freeze.py` / `_executor.py` / `_analyze.py`（新文件）
- 自检产物：`/tmp/t3b_preflight_selfcheck`（fail-closed 证据）、`/tmp/t3b_analyze_selfcheck{,2}`、`/tmp/t3b_synth_results{,2}.jsonl`
- 未 commit；未改 src/、未改既有 plan030_p5_*.py 与 t2_*.py。

---

## 9. 独立 reviewer 修复（w5 工单）—— 全部消费侧，不碰 src/ 与冻结判据

### 9.1 修复对照表（/tmp/reviewer_probe/FINDINGS.md 逐项）

| # | 项 | 修复 | verdict |
|---|---|---|---|
| B1 | materialize_t3b_tasks 遇 dev/holdout raise | skeleton 查找前 `split != "train" → continue` | **FIXED**（正例：train-only 2 行通过；members 文件 dev 行前置不炸） |
| B2 | hostname 整串比较含中文注解 | `verify_receipt_binding` 落规范化 host token（`split('（')[0].strip()`）；相等比较用 token | **FIXED**（正例：模拟 `gethostname()='autodl_digitalcnzz'` + 注入 GPU/模型 → preflight PASS；负例：非授权 host 拒） |
| R1 | adjudicator 故障静默 fail-open | `_judge_chain()` 返回 attestation；adapter 前 `assert_runtime(env, checker, adjudicator)` + `assert_canary(checker, adjudicator)`（jra.py 现成 API） | **FIXED**（缺 env 本地实测 JraGateError fail-closed；0 provider） |
| R1/M2 | JudgeGuard 未接线 | adapter 只读（不改）；**emit 期 judge-infra 审计**：merged pair trajectory 的 reward_breakdown concepts 扫描 `adjudicator_error:*`/`local_nli_adjudicator_error_fallback` → 该 episode 行 `JUDGE_INFRA_FAILURE`（valid=False）→ analyzer 侧任务落 UNKNOWN（等价于 pair 不进入分类，测量链语义一致） | **FIXED**（消费侧等价实现） |
| M2 | 停损 judge_infra_failure_rate 缺失 + env 门缺失 | host-preflight + `_judge_chain` 增加 env 门（OPENAI_API_KEY/OPENAI_BASE_URL/OPENAI_MODEL 缺失即拒）；b4_report 增 `judge_infra{infra_rows, judge_infra_rows, total_rows, judge_infra_failure_rate, stop_threshold=0.05, stop_triggered}` | **FIXED**（缺 key 负例拒；合成 1/20=0.05 rate 正确落地） |
| M1 | 幻影 INFRA 行（pair 无 status 字段恒真） | 删除幻影循环；INFRA 行改由（a）shard `rejected_episodes.jsonl` 账本 +（b）judge-infra 审计产生 | **FIXED**（1 pair → 1 行；带 adjudicator-error marker 的 pair → 1 行 JUDGE_INFRA_FAILURE） |
| M3 | UNKNOWN 排序 TypeError 崩溃 | UNKNOWN（strict_success_count=None）**不入 success_counts**（int 键唯一，band_counts 记录 UNKNOWN 带）；valid=False 行在 load 校验直接跳过 | **FIXED**（合成 4 行/7+1INFRA 任务 → UNKNOWN/INCOMPLETE_K8 不崩溃） |
| m1 | hashes.json files 误存 self_sha256 | files 存**文件字节 hash**；`freeze_self_sha256` 单列 | **FIXED**（字节 hash 与文件一致测试） |
| m2 | not_authorized 与 receipt 矛盾 | 对齐 receipt 边界：删 provider_calls/k8_execution/cuda/model_load，保留 grpo/training/sft/merge/formal_eval/holdout_entry/final_membership_freeze/commit/push | **FIXED** |
| m4 | JSONL 双换行 | `_write_jsonl` 与 verify 内联重算统一单 `\n`（`_canonical` 自带尾换行）；`_read_jsonl` 保持空行兼容 | **FIXED**（产物无空行，14,400 物理行） |
| m5 | 死代码 | 删 `_wave_for` 与 `verify_freeze_self_hash` 的 `and False` 分支 | **FIXED** |
| m6 | merge 半挂 shard 静默 | `merge_pairs(expected_episodes=...)`：合并 pair 数 < 期望 → fail-closed；CLI `--expected-episodes` | **FIXED** |

### 9.2 复验（全部通过）

- **测试**（新文件 `tests/phase6/test_plan030_p5_t3b_probe.py`，11 项）：B1 正例 + B2 正/反例 + M2 env 缺 key 负例 + R1 缺 env fail-closed + M1 无幻影行/judge-infra 标记 + M3 UNKNOWN 不崩溃 + m1 字节 hash + m2 not_authorized + m4 单换行/14,400 行 + freeze verify —— **11/11 passed**；ruff 全绿。
- **freeze verify**：`VERIFY_PASS`（重建后 freeze_sha `baf923bc…`、schedule `f7938c96…`、skeleton `51f66dfc…`、wave1 `4c6670d1…`）。
- **analyzer 合成自检（含 UNKNOWN/INFRA 路径）**：saturated 8/8 ✓、7+1 JUDGE_INFRA → UNKNOWN ✓、4 行 → UNKNOWN ✓；`judge_infra_failure_rate=0.05`（1/20）落地，`stop_triggered=False` ✓。
- **host-preflight**：负例（本机）仍拒；正例（模拟授权 hostname + env + 注入 GPU/模型）过全部门链 → `PASS_READY_FOR_DUAL_WORKER`。

### 9.3 说明

- R1/M2 的 JudgeGuard 以 **emit 期审计**实现（adapter `run_freeze_bound_k8_adapter` 为只读冻结代码，消费侧不可拦截其内部 attach_reward_breakdown）：adjudicator 异常在 trajectory 概念上留下 `adjudicator_error:*`/`local_nli_adjudicator_error_fallback` 标记，审计在 merge 边界将这些 pair 标记为 JUDGE_INFRA_FAILURE（valid=False）——分类侧与"pair 不写入"等价（任务落 UNKNOWN），且 infra 率计入 receipt 停损。
- 全程未改 src/、未改既有 plan030_p5_*.py / t2_*.py；未 commit。
