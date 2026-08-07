# P5-T2 lane 报告 — w5_probe（T2 probe freeze builder + executor + analyzer，CPU）

worker：`w5_probe`。工作目录：主树 `/Users/sunxichen/Projects/agentic-gov`（未开 worktree）。
范围：brief §3.1/3.2/3.3 + orchestrator 范围更正（新增 T2 专属 executor）。未 commit/push，未加载模型、
未碰 GPU、未调 provider、未跑 rollout。全部产物 CPU 可测。

---

## 0. 交付清单（写入范围核验通过）

| 文件 | 说明 |
|---|---|
| `phase6/plan030_p5_t2_freeze.py` | freeze 构建器（纯函数）+ schedule + verify + contract loader + 双 shard partition |
| `phase6/plan030_p5_t2_executor.py` | T2 专属 executor（orchestrator 更正后新增；`sr6_c15_rek8_executor.py` 未改） |
| `phase6/plan030_p5_t2_analyze.py` | 结果分析器（合成输入单测） |
| `tests/unit/test_plan030_p5_t2_freeze.py` | 13 tests |
| `tests/unit/test_plan030_p5_t2_analyze.py` | 11 tests |
| `tests/unit/test_plan030_p5_t2_executor.py` | 12 tests |
| `phase6/artifacts/plan030_p5_t2_probe_freeze_evidence/` | 正式 freeze 产物（6 文件，见 §5） |
| `phase6/handoff/p5_t2_w5_probe_report.md` | 本报告 |

既有文件零改动（`sr6_c15_rek8_executor.py` / `sr6_c15_rek8_freeze.py` / `sr5_*_runtime.py` /
`plan030_p5_t2_probe_spec.py` / `plan030_p5_t2_headroom.py` / pilot 数据等全部只读）。

---

## 1. freeze / schedule 结构（`p5_t2_execution_freeze.json` 顶层字段表）

```
freeze_id            p5-t2-difficulty-probe-144x8-r1
schema_version       1
status               PREPARED
freeze_sha256        908a17f4…   （validity-gate 约定：canonical JSON、sort_keys、紧凑、
                                  self-hash 字段先置空后哈希；与 receipt/contract 对齐）
authorization_boundary  cpu_only_preflight=true；cuda/k8_execution/model_load/provider_calls/
                       training/sft/grpo/formal_eval/task_generation/admission=false；
                       seed_paired_claim/replay_equivalent_claim=false
agent_identity       checkpoint_identity=pre-rl-sft:qwen3-4b:checkpoint-720:merged_4b_ckpt720
                       agent_path=/root/autodl-tmp/checkpoints/agent_sft/qwen3_4b_lora_r128/
                       merged_4b_ckpt720；agent_lora_path=null；remote_path_pinned=true（receipt 绑定）
panel                role=P5_T2_DIFFICULTY_PROBE；count=144；12 cell × 12；difficulty 48/48/48；
                       actions Finish/Escalate/FinishWithRefusal = 48/48/48；unique_tasks=true
reward_v3_k8_contract  authoritative_reward.binding_id=sr5-final-prepared-pool-k8-v3-r1；
                       config_sha256=5482babb…；judge_config（adjudicator_on=true、
                       strict_success、terminal_matching=exact_case_sensitive）镜像 packet（parity）
skeleton             count=144；file=p5_t2_candidate_skeleton.jsonl；sha256=74699184…
episodes             count=1152；k=8；file=p5_t2_episode_schedule.jsonl；schedule_sha256=14992029…；
                       max_turns_per_episode=15；partition={worker_episodes:576, workers:2}
sampling             claim=P5_T2_INDEPENDENT_K8_ROUTING_SAMPLE；
                       seed_strategy=seeds_recorded_in_pair_never_consumed_by_backends；
                       not_claimed=[seed_paired_with_sft_k8, replay_equivalent_generation,
                       automatic_admission, automatic_training, C30, grpo, training, sft, merge,
                       formal_eval, checkpoint_promotion, commit, push, provider_calls,
                       model_load, k8_execution, cuda]
manifest_binding     见 §6 异议 1（source_sha256 分歧显式化）
runtime_requirements  agent_base=ckpt720 路径；agent_lora_path=null；
                       simulator_base=/root/autodl-tmp/models/modelscope/Qwen__Qwen3-4B；
                       simulator_lora=/root/autodl-tmp/checkpoints/simulator_sft/qwen3_4b_lora_r64/
                       checkpoint-2070（从既有 freeze 抄）；external_provider_call_budget=0；
                       hard_wallclock_cap_seconds=OWNER_MONITORED_NO_TOTAL_CAP
input_hashes         manifest 行：{source_sha256=f2bb13dc…, manifest_sha256=32885be6…}；
                       packet 行：{packet_self_sha256=1f440804…, file_sha256=5235db5b…}
                       （repo-relative label，非绝对路径）
```

### schedule 行形状（`p5_t2_episode_schedule.jsonl`，1,152 行）

```
schema_version / episode_id="P5-T2:<task_id>:<rollout_index>" / prepared_candidate_id=task_id /
task_id / rollout_index(0..7) / expected_terminal_action /
panel_role="P5_T2_DIFFICULTY_PROBE" / skeleton_row_sha256 /
episode_seed=<冻结常量，见 §6 异议 2> /
status="K8_EPISODE_PENDING_NOT_EXECUTED" /
sampling_claim="P5_T2_INDEPENDENT_K8_ROUTING_SAMPLE_NOT_SEED_PAIRED_NOT_REPLAY_EQUIVALENT" /
episode_row_sha256（自哈希）
```

校验：恰好 1,152 行；`(task_id, rollout_index)` 是 freeze skeleton 的精确双射；episode_id 无碰撞；
每行 `episode_row_sha256` 自洽（单测覆盖）。skeleton 行每任务一条，携带
`task_type / cell / difficulty_level / family_id / manifest_row_sha256 / task_payload_sha256`。

### freeze_sha256 约定

与 `plan030_p5_validity_gate` 同约定：`sha256(canonical(freeze_without_freeze_sha256))`，
canonical = `json.dumps(sort_keys=True, separators=(",",":"), ensure_ascii=False)`（无尾换行）。
JSONL 行用 runtime `_canonical` 约定（带尾换行）。`load_t2_freeze_contract` 返回的
`FreezeContract.freeze_sha256` = 该 self-hash（pair 证据与 freeze/receipt 绑定同一值）；
文件字节 hash（46b2a348…）记入 `hashes.json` 作文件级账目。

---

## 2. 与 `sr6_c15_rek8_freeze.py` 的字段差异表（加/改/删）

| 维度 | c15rek8 | T2（本交付） | 类型 |
|---|---|---|---|
| freeze status | `FROZEN_C15_REK8_CPU_READY_FOR_OWNER_AUTHORIZED_CUDA` | `PREPARED`（brief §3.1 字面要求） | 改 |
| identity 块 | `c15_identity`（run_name/checkpoint/merged-tree-sha/remote_run） | `agent_identity`（ckpt720 身份 + agent_path + lora=null；**不写 C15**） | 改 |
| panel | promotion_queue(78)/retention_saturation(80)/union(158) | 单 panel 144 = 12 cell × 12，每 cell 4L1+4L2+4L3 | 改 |
| skeleton 行 | prepared_candidate_id 是池 id，带 source/tier/structural_level/sft_k8 迁移块 | prepared_candidate_id = task_id；带 cell/difficulty_level/family_id/行哈希 | 改 |
| episodes | 1,264（158×8），632+632 | 1,152（144×8），576+576 | 改 |
| schedule 行 | 无 seed 字段 | **新增 `episode_seed`**（recorded，executor `del seed` 不消费） | 加 |
| sampling claim | `C15_INDEPENDENT_K8_ROUTING_SAMPLE…` | `P5_T2_INDEPENDENT_K8_ROUTING_SAMPLE…` | 改 |
| manifest 绑定 | 无（输入是 pool/classification/range80） | **新增 `manifest_binding`**（manifest_sha256 绑定 + source_sha256 分歧显式化） | 加 |
| runtime_requirements | 无 agent_lora_path 字段；agent 为 C15 merged | agent_base=ckpt720 merged、agent_lora_path=null（ADR D3 同语义） | 改 |
| 未保留 | serving_mode / merged_agent_tree_sha256 / enable_lora 检查 / expected_host 常量 | 无（T2 不做 C15 merged-tree 检查；host 从 receipt 读） | 删 |
| 复用 | — | reward-v3 绑定（binding `sr5-final-prepared-pool-k8-v3-r1`、config_sha `5482babb…`）原样复用 | 同 |

### 与 `sr6_c15_rek8_executor.py` 的差异（orchestrator 更正后的 T2 executor）

- agent：`P5T2VllmEpisodeExecutor`，`AGENT_PATH`（ckpt720 merged）为 model_name_or_path，`lora_path=None`，
  temperature 1.0 / top_p 0.95 / max_tokens 1024 / gpu_memory_utilization 0.45；simulator 原样
  （0.6 / 0.9 / 512 / 0.30）。
- `run_host_preflight`：T2 检查集——freeze schedule==1,152、agent_identity==ckpt720 身份、
  packet self-sha==1f440804…、`verify_receipt_binding`（episodes/k/checkpoint/agent_path/
  judge sha/simulator 路径/owner decision id/host/authorization_boundaries 全 false）、
  manifest content identity==packet manifest_sha256、host==receipt host。**不做 C15 merged-tree 检查**。
  `gpu_inventory`/`models` 可注入（CPU 测试全分支覆盖）。
- `worker`：单 GPU shard ×2，复用 `run_freeze_bound_k8_adapter`（同一后端构件：pair 证据、
  resume、rejected-episodes 记账）；`materialize_t2_tasks` 直接从 pilot manifest 物化 144 任务并
  逐字段绑定 skeleton（terminal/task_type/family/difficulty）。
- `merge_pairs`：合并双 shard pair + 校验 ledger + **emit `episode_results.jsonl`**（分析器输入契约）。
- seed 策略与 c15rek8 一致：`run()` 内 `del seed`，后端不消费。

---

## 3. 分析器输入契约（`episode_results.jsonl`，executor merge 输出 = analyzer 输入）

一行一个 canonical JSON 对象（逐字节校验）：

```
schema_version=1 / record_type="p5_t2_episode_result" /
episode_id="P5-T2:<task_id>:<rollout_index>" / task_id / rollout_index /
episode_row_sha256 / episode_seed / expected_terminal_action /
status ∈ {COMPLETE, INFRA_FAILURE} / valid ∈ {true,false} /
strict_success ∈ {0,1}|null（valid=true 时必须为 int 0/1）/
r_complete / r_terminal / r_state（valid=true 时必须为 [0,1] 有限数）/
pair_seed / reason / freeze_sha256 / schedule_sha256 / binding_id / config_sha256 /
result_row_sha256（自哈希）
```

fail-closed 规则（全部单测覆盖）：
- 总行数必须恰好 1,152；每任务必须恰好 8 行（缺行抛错）；
- episode_id 必须全部在 freeze schedule 内且无重复；任务集合必须等于 skeleton 任务集；
- valid 行的 strict_success 必须是 int 0/1（bool/2 等拒绝）；`strict_success==1 ⇒ r_complete==1.0`；
- 有效（非 infra）episode 数逐任务记录为 `valid_unique_episode_count`；
- 行数=K 但有效数<K 的任务 → classification=UNKNOWN、count=null、reason=INCOMPLETE_K8
  （headroom `load_probe_results` 会拒绝该 report——下游同样 fail-closed，与 sr6 UNKNOWN_FAIL_CLOSED 一致）。

### 输出（`classification_report.json` 形状，c15rek8 兼容 + T2 加字段）

顶层：`schema_version / analysis_type / freeze_sha256 / schedule_sha256 / binding_id /
config_sha256 / agent_identity / arm / candidate_count / episode_count_seen / pair_count_seen /
global_invalid_pair / classification_counts / difficulty_counts / cell_counts / candidates /
authorization_boundary / sampling_claim`。
每个 candidate：c15rek8 字段全集（`prepared_candidate_id / task_id / task_type /
expected_terminal_action / k / valid_unique_episode_count / r_complete_one_count / reason /
sft_k8 / panel_role / admission / training / c30`）+ **新增** `cell / difficulty_level / family_id`
（headroom 难度分层直接需要；加字段不删字段）。`classification` 用 headroom band 名
（`dead_pool / one_of_eight / learnable_band / saturated` + `UNKNOWN`），
`classification_counts` 即 band 计数——headroom 可直接消费（单测跑通了
`load_probe_results` + `analyze_headroom`，n_tasks=144、12 cell、kill-point 字段齐全）。
另产出 `per_cell_report.json`（12 cell × L1/L2/L3 的 success_counts 直方图 + band_counts +
n_tasks/complete_k8/incomplete_k8）与 `summary.json`（self-hash + binding + provider_calls=0 等）。

---

## 4. 测试 / ruff / mypy 实际数字

- **T2 新增单测：36 passed**（freeze 13 / analyzer 11 / executor 12），`pytest tests/unit -q` **全量 1316 passed、7 skipped、0 failed**（质量门 `test_ruff_check_src_unit_tests` 与 `test_mypy_src_unit_tests` 均过）。
- **ruff**：`ruff check`（6 个新文件）`All checks passed!`（0 错误）。
- **mypy**：新文件（含传递分析的 phase6 模块）`0 errors`；repo 口径 `uv run mypy src tests/unit`
  仅剩 2 条既有豁免（`funnel.py` / `run_phase2_step6_dry_run.py`，与质量门 `_MYPY_EXCLUDE_FILES` 一致）。
- 抓错覆盖（brief §3.3 逐条）：manifest/packet sha 不一致、12-cell 覆盖缺一格、difficulty 非法、
  schedule ≠1,152、episode_id 碰撞、分析器缺 episode / 非 0/1 / 任务行数≠8、headroom 消费检查、
  verify 改一字节失败、无恒真断言（hash/计数/字段均有具体值断言）。

---

## 5. 证据文件 sha256（`phase6/artifacts/plan030_p5_t2_probe_freeze_evidence/`）

| 文件 | sha256 |
|---|---|
| p5_t2_execution_freeze.json | `46b2a348f966d8d0fc30eb9f4f2d51cabb0e6f055fb2307a65cd30da7da72d56` |
| p5_t2_candidate_skeleton.jsonl | `74699184c5aa9c83f81531aa032954edf549108cae6373762701473f463ad93a` |
| p5_t2_episode_schedule.jsonl | `14992029e4b40b10bc9d71dd3b65e37ac959c47bf42f6112535cc04666ac3d91` |
| cpu_freeze_receipt.json | `7104902f0f91aff9a2d2d64526b04be37dec931f95b0ba09be4bab74568b97c4` |
| hashes.json | `9cff9a8303ec1560cab22582e7fcc355f699bf9ef27efbb75272505645f684d6` |
| summary.json | `823abce9c7485c8be42374f096dde48955c56020a9683125d91375ae453bef38` |

`freeze_sha256`（canonical self-hash）= `908a17f4b0886d8f2b0a12f4f865afaacf348570519483f5d8568722bc1f3d5b`
（freeze 内嵌、receipt、contract 三者一致）。`verify` 逐字节 PASS（1,152 行 / 144 skeleton /
576+576 partition / payload 无时间戳、无绝对本地路径、无工作树摘要）。

---

## 6. 对 brief 上游事实的异议（需要 orchestrator 决策）

1. **【必须决策】packet/receipt 的 `source_sha256`（e8067075…）无法用 repo 内 manifest 复现。**
   实证：packet `task_manifest.source_sha256=e8067075…`（=`p5_real_pilot_manifest.jsonl` 的 raw
   bytes，该文件**不在 repo 内**，probe_spec 的 `source_label` 只记录了 basename）；repo 内已提交的
   `tasks.jsonl` raw sha=`f2bb13dc…`，但其 canonical 条目 hash（`manifest_sha256=32885be6…`）与
   packet **完全一致**（144 行内容字节级相同）。后果：probe_spec 自己的 `verify_evidence`
   （min_per_cell=12）在真实数据上会失败——probe-spec evidence 目录当前无法从 repo 内输入逐字节复现。
   我的处理：freeze 对 `manifest_sha256`（内容身份）fail-closed；`source_sha256` 分歧**显式记录**
   （`manifest_binding.source_sha256_verified=false, orchestrator_decision_required=true`）而非
   静默绕过；preflight 同样记录不阻塞。**请决定**：接受 manifest_sha256 作为 T2 权威 manifest 绑定
   （推荐，内容身份一致），还是恢复与 e8067075… 字节一致的原始 manifest 文件并重出 packet/receipt。
2. **【需确认】schedule 行的 `episode_seed` 无法与 pair 证据的 seed 同源。**
   runtime 的 `episode_seed(contract, episode_id)` 依赖 `freeze_sha256`；若 schedule 行也用它，
   freeze_sha → schedule → freeze_sha 成环，无法构造。故 schedule 记录**冻结常量** seed
   （`sha256(FREEZE_ID:task_id:rollout_index)[:8]` 转 int），executor 的 pair 证据按 c15rek8 惯例
   记录 runtime-derived seed；两处都标注、sampling claim 明确 NOT_SEED_PAIRED。若要求 pair 也绑定
   schedule seed，需写 T2 专用 build_pair（超出 thin 范围），请指示。
3. **【已按更正执行】brief §2.4 假设「executor 可复用」不成立**（orchestrator 已发现：c15rek8
   executor 硬编码 C15 merged-tree / 1,264 / 文件名），已新增 `plan030_p5_t2_executor.py`，
   `sr6_c15_rek8_executor.py` 零改动。
4. **【口径说明】`r_complete_one_count` 按 brief 定义为 strict_success 计数**（非历史
   `R_complete==1.0` 计数）。两者在 strict 成功时一致；仅「R_complete=1.0 但 disclosure 失败」时
   历史口径会多计。分析器额外校验 `strict_success==1 ⇒ r_complete==1.0` 防伪。
5. **【语义说明】infra/rejected episode**：行数=K 但含 INFRA_FAILURE 行 → 任务标 UNKNOWN
   （headroom 拒绝该 report，下游 fail-closed）。若希望 infra 任务也能产出 headroom 可读结果，
   需另行决策（当前行为刻意保守）。

## 7. 执行器与后续链路（GPU 侧，未运行）

`host-preflight`（T2 检查全绿后产出 execution_identity/partition_manifest）→
`worker --shard 0/1`（每 shard 576 episodes，单 GPU）→ `merge-pairs`（合并 + emit
`episode_results.jsonl`）→ `plan030_p5_t2_analyze --episodes … --data-dir … --out-dir …` →
`plan030_p5_t2_headroom` 消费 classification_report。所有 preflight 门在 backend 构造前 fail-closed；
worker 的 backend 构造是唯一的 GPU 触点（本交付未触发）。
