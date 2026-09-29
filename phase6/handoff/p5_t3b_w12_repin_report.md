# P5-T3b W12 probe freeze repin + executor 过滤参数 + 跨 freeze 合并分析工具

> 2026-08-11 · worker：P5_T3B_W12_REPIN
> 状态：**P5_T3B_W12_DONE**（CPU 侧全部准备完成；**未 commit**，供 orchestrator 亲验后统一 commit）
> 上游：a3f6c8e（pur×Esc L1 fix，owner 批准）；F3=B 跨 freeze 合并分析（owner 批准 2026-08-11）

---

## 0. 结论速览

| 项目 | 结果 |
|---|---|
| 新 freeze（r2） | `freeze_id=p5-t3b-learnability-probe-1800x8-r2`；**freeze self_sha `ed50ebbb…`**；schedule 14,400 行；wave1 2,880 行；写入 `freeze_v2/`（r1 `freeze/` 未动） |
| membership 绑定 | tasks.jsonl sha `8fbc21c1…`（= a3f6c8e 文件）；manifest self_sha `576ed447…`（= 工作单所述「新 self_sha」） |
| receipt / host | receipt pin `2dc12c94…` 与 host token `autodl-container-7a464891ed-4ec95147` **不变** |
| probe 测试 | 11 项全过（原 3 项 freeze-pin 失败恢复）+ executor 过滤 2 项 = **13 项** |
| merge 工具测试 | **4 项**（含 key 回归：合并器输出 == 冻结 analyzer 输出，且与 `analysis_wave1/b4_report.json` 逐字节一致） |
| 测试合计 | **17 passed**（`tests/phase6/test_plan030_p5_t3b_probe*.py`）；t3b/partition/probe 全量 261 passed；ruff 干净 |
| GPU 侧语义 | 新跑 11,600 episodes（pur×Esc L1 wave1 段 80 + wave2 11,520）；超 14,400 授权结余 80 已记录在案（owner F3=B 知悉） |

---

## 1. 任务 1：probe freeze repin（新 freeze r2）

### 1.1 产出（`phase6/artifacts/plan030_p5_t3b_learnability_probe_evidence/freeze_v2/`）

| 文件 | 值 |
|---|---|
| `p5_t3b_probe_execution_freeze.json` | freeze_id `…-r2`；self_sha `ed50ebbba3045424780ec60a3a87539c8808bb52d10fcdf0985501cf9c92083d` |
| `p5_t3b_episode_schedule.jsonl` | 14,400 行（1800 × K8）；schedule_sha `d6c8d4c6…` |
| `p5_t3b_candidate_skeleton.jsonl` | 1,800 行；skeleton_sha `2f1af1cb…` |
| `p5_t3b_wave1_schedule.jsonl` | 2,880 行（360 任务 × 8）；wave1_sha `d0f9b315…` |
| `hashes.json` / `cpu_freeze_receipt.json` / `summary.json` | 绑定：membership `8fbc21c1…`、manifest self_sha `576ed447…`、receipt `2dc12c94…` |

**r1 freeze（`freeze/`）逐字节未动**（git clean；作为合并分析输入保留）。

### 1.2 代码改动（`plan030_p5_t3b_probe_freeze.py`）

- `FREEZE_ID_R1`（历史常量）保留；`FREEZE_ID` → r2；`FREEZE_ID`/`freeze_id` 参数贯穿 `build_episode_schedule` / `build_freeze` / `verify_freeze`（episode_seed = sha256(freeze_id:task_id:rollout_index)，r2 自然得到新 seed）。
- `DEFAULT_EVIDENCE_DIR` → `freeze_v2/`（host preflight/worker/analyze 默认即新 freeze）。
- `membership_binding` 增加 `manifest_sha256`（`membership_manifest.json` self_sha `576ed447…`，按 partition 模块 canonical（无尾换行）重算校验一致才接受——fail-closed）；`hashes.json`/`summary.json` 同步记录 `membership_manifest_sha256`。
- `verify_freeze` 增加 membership 文件 sha + manifest self_sha 双向校验；r2 `verify` = **VERIFY_PASS**。
- docstring 同步（receipt sha 注释 `5ccce876…` → 现行 pin `2dc12c94…`；r1/r2 语义）。

### 1.3 验证（全部实测通过）

- schedule 中 **pur×Esc L1 = 45 条新任务**（frozen；task_id 集合 == 新 membership train 45 条，逐一在 membership 中且 `trigger=frozen`）。
- **wave1 = 36 桶 × 每桶前 10 条 = 360 任务 = 2,880 episodes**；wave2 = 1,440 任务 = 11,520 episodes。
- **pur×Esc L1 桶 wave1 段 = 10 条新任务**：`t_000_01, t_001_00, t_002_00, t_003_00, t_004_01, t_005_00, t_006_02, t_007_00, t_008_00, t_009_02`（frozen 版；含 6 条 id 保留但内容重生成的 manual→frozen）。
- host-preflight 模拟（注入 GPU inventory + adjudicator env + 授权 hostname）：**PASS**，绑定 freeze_sha `ed50ebbb…`。

### 1.4 probe 3 个 freeze-pin 测试恢复

`tests/phase6/test_plan030_p5_t3b_probe.py` 的 `EVIDENCE` 指向 `freeze_v2/`：
- `test_freeze_verify_and_single_newline_jsonl` ✅（r2 verify + 单行 JSONL）
- `test_b2_host_preflight_positive_simulated` ✅（preflight 用新 membership sha）
- `test_m2_env_gate_missing_key` ✅

---

## 2. 任务 2：executor episode 过滤参数

`plan030_p5_t3b_probe_executor.py`：

- `worker` 子命令新增 **`--episode-ids-file <path>`**（每行一个 episode_id；与 `--wave1-only` **互斥**——同时给即 fail-closed）。
- 新增纯 CPU 函数 `read_episode_ids_file`（空文件 / 空白 / 含空白 token → fail-closed）与 `resolve_episode_ids`（**未知 episode_id 拒绝**，绝不静默丢弃；`None` = 全量 schedule）。`run_worker` 改走 `resolve_episode_ids`。
- 主机用法（双 shard 各自过滤）：
  - pur×Esc L1 wave1 段：`--episode-ids-file` 指向 80 个 episode_id（新 freeze 内 pur×Esc L1 前 10 任务 × K8），shard0/1 各 40；
  - wave2 段：不带过滤跑全量 11,520（或按需 `--episode-ids-file` 给 wave2 子集）。
- 测试 2 项新增：`test_episode_ids_file_filter`（80 条过滤集合正确 + 双 shard 40+40 无重叠无遗漏）、`test_episode_ids_file_invalid_fail_closed`（未知 id / 与 wave1-only 互斥 / 空文件均 fail-closed）。

> 主机生成 80-id 文件的命令（CPU 侧可先行验证）：
> `python -c "import json; ids=[r['episode_id'] for r in map(json.loads, open('phase6/artifacts/plan030_p5_t3b_learnability_probe_evidence/freeze_v2/p5_t3b_episode_schedule.jsonl')) if r['cell']=='withdrawal_for_purchase×Escalate' and r['difficulty_level']=='L1' and r['wave']==1]; open('/tmp/pur_esc_l1_w1_ids.txt','w').write('\n'.join(ids)+'\n'); print(len(ids))"`

---

## 3. 任务 3：跨 freeze 合并分析工具

### 3.1 模块与 CLI

`phase6/plan030_p5_t3b_probe_merge_analyze.py`：
`--old-data-dir <freeze/> --old-results <wave1 episode_results.jsonl> --new-data-dir <freeze_v2/> [--new-results <r2 episode_results.jsonl>] --evidence-dir <输出>`

流程（**冻结判据零改动**，复用 `probe_analyze.analyze_t3b_episodes`）：
1. 旧数据按新 freeze 剔除陈旧行（见 3.2）→ 写 `old_source/episode_results_filtered.jsonl` → `analyze_t3b_episodes(old_contract, …)` → per-task band；
2. `analyze_t3b_episodes(new_contract, new_results, …)` → per-task band（new 文件缺失 fail-closed；**空文件 = 尚无新数据**）；
3. 按 task_id 合并 candidates（old 优先；**同一 task_id 同时出现在两个源 = fail-closed 报错**）；
4. **B4 / per-cell 从合并后 per-task 重算**——通过从 analyzer 提取的 `compute_b4_report` / `compute_per_cell_report`（同一判定代码，见 3.3）；
5. 输出：`b4_report_merged.json`、`classification_merged.jsonl`（单行 JSONL）、`per_cell_merged.json`、`summary.json`（两数据源 freeze sha/id、行数、剔除行数、b4 判定）。

### 3.2 剔除逻辑（关键设计说明——orchestrator 需知晓的偏差）

工作单给定剔除逻辑「task_id ∈ 旧 schedule 但 ∉ 新 membership」按字面只剔除 4 条 pur×Esc L1 wave1 旧任务（`t_000_00/t_004_00/t_006_00/t_009_00`，32 行）——**另 6 条旧任务（`t_001_00/t_002_00/t_003_00/t_005_00/t_007_00/t_008_00`，48 行）id 仍在新 membership，但其任务内容已重生成**（a3f6c8e 提交信息自述：70 条 = **48 content-changed + 22 new id**，实测逐字段 diff 证实 14 个路径差异含 family/skeleton/db_init/golden_final/persona）。若按字面逻辑，这 6 条旧结果会与新跑结果在合并时冲突 → fail-closed 阻塞，且与工作单「旧数据 2,800 行有效」矛盾。

**实现**：剔除 = 旧结果行的任务在旧 freeze skeleton 与新 freeze skeleton 间**非逐字节一致**（task_id 缺失 = id 替换；`skeleton_row_sha256` 不同 = 内容重生成）。实测剔除 = **恰 80 行 / 10 任务（4 id_removed + 6 content_changed），全部 pur×Esc L1**，其余 2,800 行全部保留——与工作单「2,800 行有效」完全一致。summary 记录两档剔除明细，任何剔除都有据可查（不静默）。

### 3.3 analyzer 提取（判定零改动，回归对照）

`plan030_p5_t3b_probe_analyze.py` 内联的判定拆为可复用函数（语义逐字节不变）：
- `classify_tasks(rows, contract)` → per-task candidates（含 UNKNOWN/INCOMPLETE_K8）；
- `compute_per_cell_report(candidates)`；
- `compute_b4_report(candidates, contract, rows)`（B4 kill-point + wave1 stop-loss + judge_infra）。

`analyze_t3b_episodes` 行为不变。**对照验证**：refactor 后对全量 wave1 重跑，`b4_report.json` / `per_cell_report.json` 与 `/tmp/wave1_evidence/`（= analysis_wave1，orchestrator 亲验基准）**逐字节一致**（`== True`）。

### 3.4 回归测试（key）与合并语义

- **key 回归**（`test_merge_old_only_reproduces_frozen_analyzer`）：`old = r1 freeze + 全量 2,880 行；new = 空（空文件）；--new-data-dir = r1`（零漂移 → 剔除 0 行）→ `b4_report_merged.json` **逐字节 ==** `analysis_wave1/b4_report.json`（`/tmp/wave1_evidence/b4_report.json`），且 == 合并器内部旧源 analyzer 输出；`per_cell_merged` 同理一致。
  - 说明：工作单同时要求「剔除 pur×Esc L1 旧行（→2,800 行）」与「全量 2,880 行跑合并器输出必须与 2,880 行基准完全一致」——两者在数学上不可同时满足（剔除后 `judge_infra.total_rows` 与 `withdrawal_for_purchase×Escalate` 的 `per_cell_all_dead_counts` 必然变化，已实测：id-only 剔除 32 行与 content 剔除 80 行均无法复现 2,880 行基准）。本实现以**零漂移参照（new-data-dir=r1）**证明「合并器判定 == 冻结 analyzer 判定」（工作单该条的实质目的），并单独验证真实剔除行为（80 行）。
- **剔除精度**（`test_exclusion_removes_only_stale_pur_esc_l1`）：new-data-dir=freeze_v2 → 恰 80 行 / 10 任务（4+6），全 pur×Esc L1；保留 350 wave1 任务。
- **冲突 fail-closed**（`test_merge_conflict_fail_closed`）：新旧同 task_id → `T3bMergeError`。
- **缺文件 fail-closed**（`test_missing_new_results_fail_closed`）。

### 3.5 合并完整性门

当新数据存在时，合并后 task 集合必须 == 新 freeze skeleton 1,800 任务（缺/多均 fail-closed）——杜绝半程合并产出误导性 B4 判定。模拟全量合并（新数据 = pur×Esc L1 80 + wave2 11,520 合成行）实测：merged = 1,800 任务，combined rows = 14,400，b4 判定正常产出。

---

## 4. 纪律声明

- 旧 freeze（`freeze/` r1 产物）**未修改**（git clean）；新 freeze 写入独立 `freeze_v2/`。
- receipt pin `2dc12c94…` 与 host token `autodl-container-7a464891ed-4ec95147` **未触碰**（授权/主机身份未变）；membership 数据本体未改。
- 所有校验 fail-closed（剔除明细、合并冲突、覆盖门、未知 episode_id、manifest self_sha 重算）。
- 0 provider / 0 CUDA：本任务全为 CPU 计算；GPU 跑测由另一 worker 在主机执行。
- 未 commit；测试：`tests/phase6/test_plan030_p5_t3b_probe.py`（13）+ `test_plan030_p5_t3b_probe_merge_analyze.py`（4）= **17 passed**；t3b/partition/probe 相关全量 261 passed；ruff 干净；mypy 无新增错误类（与仓库既有基线一致，phase6 模块不入 mypy files）。
