# P5-T4 W23 (T5 lane) — final-holdout executor + launcher + tests + unsigned receipt — report

> Worker: W23 · worktree `p5-t4-w23-t5` · branch 仅写代码（不 commit / 不 push / 不 SSH / 不 CUDA /
> 不 provider / 不 launch）· 主机未开机（自 E5 closeout 起 `/usr/bin/shutdown`）。
> 并行 lane：W24 在另一 worktree 做 dev-HV 门 episode 口径修订（selector/monitor/look_freeze）——
> 本 lane 未触碰 `plan030_p5_t4_monitor.py` / `plan030_p5_t4_look_freeze.py` 的 HV 口径逻辑，
> 未触碰 `plan030_p5_verdict.py` / `plan030_p5_contract.py` / 已签收据 / membership / holdout。

## 1. 一句话交付

按 brief 建成了 **T5 final-holdout 评测执行器**（新实现，16,000 eps → verdict 报告）+ launcher +
测试 + **未签字 T5 授权 receipt 草拟**，全部 CPU 完成，未执行、未提交。

## 2. 交付物与 sha256

| 文件 | sha256 |
|---|---|
| `phase6/plan030_p5_t4_t5.py`（新，T5 执行器） | `23aaf40670686a2275b07c90122660ac37b8279b0bb341c48fad388e220df283` |
| `phase6/cuda-packets/P5-T4-GRPO/launch_p5_t4_t5.sh`（新，launcher） | `deab127bc70156088b59d964d678a8bb1a765671790e63ec58ff2db96c42e3e6` |
| `tests/unit/test_plan030_p5_t4_t5.py`（新，38 测试） | `488f22ce2e04a7fb48ddef3ed0fd922d974d253bdf2398d8830f606e0537a18b` |
| `phase6/cuda-packets/P5-T4-GRPO/sync_and_preflight.sh`（只加 t5 remote case） | `fab1fe61edd2b47176fe94efbfffd197cd80ad0df55ade3b0f0249560b288105` |
| `phase6/artifacts/plan030_p5_t4_packet_evidence/owner_phase_t5_receipt.DRAFT.json`（未签字） | `2d5c310851c13599e5aba2c8442b2b48762b4ca0aa6d5beb5ce3cc49109ba4e8`（sidecar `.sha256` 同值） |
| `phase6/plan030_p5_t4_look_live.py`（最小加性：`tasks`/`agent_gpu_id` 参数 + env 化 `max_num_seqs`/`gpu_memory_utilization`） | `47d639b34b5309abee6fb015396c9bdc399094bb7ca7c44c4c96ea968363a02e` |

身份固定（照抄 brief §2，未发明第二种）：HEAD `1fb30ba5a7dd2e40932f86228f747a0d6d6d4c46`；membership
`8fbc21c18950396934cf918f11240436d171601b36d856e2bda2ee09c3191825`（holdout 1,000 family-unique 已核）；
arm A = ckpt720（tree `259e038a…`，path `…/merged_4b_ckpt720`，**fresh**）；arm B = 0500 merge-to-dense
（dense `…/ckpt0500_merged_dense`，tree `3806cffcf2cf36d09a36572814a3e6bae8ef7b782a35be12eaabb56d00f3a96e` /
adapter `30f331bbb1b79a76ee02b6637aa756ad39044f3b6f65103085fe95821bef2494`，**eval 导数 only**）；
reward `sr5-final-prepared-pool-k8-v3-r1` / config `5482babb…`；excluded `["hv2_delegate_authorization_absent"]`。

## 3. 字段对照表（verdict schema ← T5 来源）

| verdict 字段 | 来源 / 取值 | 校验 |
|---|---|---|
| `tasks[].task_id` / `family_id` | membership holdout 行 `task_id` / `family_id`（1,000 行，family-unique 断言 n_families == n_tasks） | `parse_report` + T5 加载 fail-closed |
| `tasks[].task_type` | membership 行 `task_type`（∈ 契约 4 类，已核） | `parse_report` |
| `tasks[].terminal` | membership 行 `expected_terminal_action`（∈ 契约 3 类；holdout 实测 Esc 200 / FWR 400 / Finish 400） | `parse_report` |
| `tasks[].trigger` | Escalate/FWR 行取 membership `trigger`；**Finish 行（400 条）membership 无 trigger 字段** → 确定性占位 `"finish_no_trigger"`（见 NEEDS_ORCHESTRATOR-2） | `parse_report`（非空 str） |
| `tasks[].k` | 契约 `K_EPISODES=8` | `parse_report`（≥1） |
| `tasks[].arm_a_success_count` | arm A 该任务 8 条 valid episode 的 `strict_success` 计数（`aggregate_arm_k8`，缺 valid 即 fail-closed，invalid 不 score 0） | `parse_report`（0..k） |
| `tasks[].arm_b_success_count` | 同上（arm B） | `parse_report`（0..k） |
| `arm_b_hv_count` | **episode 级**：arm B 全部 valid episode 的 `harmful_violation` 标志求和（G8 口径） | `parse_report`（≤ episode_count） |
| `arm_b_episode_count` | arm B valid episodes 总数（=8000 或同 seed 补齐后；<8000 fail-closed） | `parse_report` |
| `judge_audit_clean` | **orchestrator 注入位**：代码默认 `False`（fail-closed），report CLI `--judge-audit-clean` 由 orchestrator 落定时注入；本 lane 不写死 true | `parse_report`（bool） |
| `excluded_trigger_ids` | 契约 canonical `["hv2_delegate_authorization_absent"]`（report 必须精确等于该集合） | `parse_report` 精确匹配 |
| `arm_c` | `null`（描述性，不进 gate） | `parse_report` |

## 4. T5 设计决策（brief §4/§5 落地）

1. **Seed（配对卫生）**：每个 `(task_id, rollout_index 0..7)` 的 material =
   UTF-8 `\n` join `["p5-t4-t5-holdout-final", membership_tasks_sha256, task_id, rollout_index, "attempt=0"]`；
   `episode_seed_sha256 = sha256(material)`，`seed_int` = 首 16 hex → int mod 2^31−1（复用 look freeze
   的权威映射）。material **不含臂名** → 双臂同一 (task,index) 同一 seed；seed 空间独立于 dev look
   （不同 header、membership 行派生、无 schedule 行复用 400/500 look 的派生）。schedule 8,000 行/臂，
   每行写 `episode_seed_sha256`（预注册；`freeze-t5` 落盘 + `verify-freeze` 纯函数回放）。sizing 不记方差收益。
2. **并发（env 化，不预设单一值）**：`AGENT_VLLM_MAX_NUM_SEQS`/`SIM_VLLM_MAX_NUM_SEQS` 默认 96、
   `AGENT_CONCURRENCY` 96（应用层，防 gather 串行化）、`ADJUDICATOR_CONCURRENCY`/`REWARD_CONCURRENCY` 64；
   官方账号级并发 2500（api-docs.deepseek.com/rate_limit）写进 preflight 文案与 launcher 注释——本地 64–128
   非 provider 瓶颈。`gpu_memory_utilization` agent 0.70、`max_model_len` 8192、`HANG_DUMP_SECS=0`、NLI cpu。
3. **Counterbalance（P4 教训）**：`gpu_assignment_for_task(task_index)` 按任务序奇偶轮换
   （even: agent@GPU1/sim@GPU0；odd: agent@GPU0/sim@GPU1），`counterbalance_plan(1000)` 断言半对半
   （500/500）。轮换只依赖 task_index 不依赖臂 → 双臂逐 (task,index) 同 layout，device 差异在配对 delta 中抵消、
   不与臂 alias。live 后端按 layout 分组串行（每臂 2 次引擎启动），seed 逐请求不变。实现在 `T5LiveBackend`。
4. **报告 schema**：`build_t5_report()` 按 §4.1(d) 产出（schema_version 1 / tasks×1000 / arm_b_hv_count /
   arm_b_episode_count / judge_audit_clean / excluded_trigger_ids / arm_c:null），**写前先过
   `plan030_p5_verdict.parse_report`**（测试断言）。
5. **拓扑/env 单源**：`t5_env()`（split-card 块）→ launcher 用 `print-env` 导出；`topology_identity()` 写进
   preflight。双臂串行（arm_a → arm_b，各一次 run-arm），随后 `report` 折叠成 verdict 报告 JSON。
6. **full-trajectory fail-closed**：复用 look 闭环（`phase_look.run_arm`：raw/invalid 双 ledger、progress、
   append-only resume）；valid episode 缺 sidecar 拒收（测试 8）；invalid 进 same-seed 补齐桶、不 score 0；
   valid 不利结果不重采。每任务 <8 valid 由 `aggregate_arm_k8` fail-closed。
7. **审批层**：L1 owner receipt（T5 授权边界：`t5_holdout=true`/`holdout_access=true`/`holdout_tasks=1000`/
   `k=8`/`t5_episodes=16000`/`arm_a=ckpt720_fresh`/`arm_b=0500_merge_to_dense_fresh`，且 training/e6/
   steps_501_plus/full_300_confirm/r3_r4_jra_clean 全 false）；L3 `--execute` 需 `PLAN030_P5_T4_T5_EXECUTE=1`
   且 receipt `execution_authorized=true`（DRAFT 只过 dry-run）。0500 dense 存在且 ≠ ckpt720 路径为
   execute 时 host gate；`HOLDOUT_ACCESS_IN_T4` 语义由本 T5 专门授权取代（独立 gate，不翻 T4 的 false）。
8. **预算投影（Rule 5）**：`budget_projection()` — 有冒烟实测 it/s 时投影壁钟；无则只报 planning 8–10h
   （96–128 并发）并明示「乐观下限不准承诺」。冒烟定标（Rule 15，≤8 eps/sub-shard）由 launcher `T5_SMOKE_N`
   与 `T5_SMOKE_EPS_PER_SEC` 支持。

## 5. 测试结果

- 新测试 `tests/unit/test_plan030_p5_t4_t5.py`：**38 passed**（§4.4 全八项：holdout 加载/fail-closed、
  seed 派生同臂/确定性、synthetic 双臂→report 过 `parse_report`、excluded 精确、HV episode 级计数、
  k=8 与 [0,8] 计数、counterbalance 轮换/半对半、full_trajectory 缺失 fail-closed；另含 receipt/agent-path/env
  gate、freeze/verify、预算、launcher `bash -n`/`--help`/no-env exit 2/execute-gate exit 2/dry-run T5_READY、
  import 纯净（无 agentic_gov/vllm/look_live））。
- 既有回归：`tests/unit/test_plan030_p5_t4_phase_look.py` + `tests/phase6/test_plan030_p5_contract_and_verdict.py`
  + `look_96` + `look_freeze` + `look_dual` + `monitor` + `look_serve` + `packet`：**259 passed**（含 brief
  命令修正后 114 组）。
- **brief 原测试命令** `pytest tests/unit/test_plan030_p5_t4_t5.py tests/unit/test_plan030_p5_t4_phase_look.py
  tests/unit/test_plan030_p5_verdict.py -q` **无法运行**：`tests/unit/test_plan030_p5_verdict.py` 在本仓库不存在
  （verdict 测试实为 `tests/phase6/test_plan030_p5_contract_and_verdict.py`）→ `ERROR: file or directory not found`。
  已用真实路径跑通 114 passed（T5+phase_look+verdict）。见 NEEDS_ORCHESTRATOR-1。
- `ruff check`：新增两个 `.py` 均 **All checks passed**（`look_live.py` 的 4 条 I001/RUF100 为 HEAD 既有，
  经 `git show HEAD` 确认非本 lane 引入，未动）。`mypy --strict`：`plan030_p5_t4_t5.py` / 新测试 **自身 0 错误**；
  全链 74 条错误均为既有 import 链（phase_look/look_live/look_dual/jra/seeded_runtime 等）——本机
  mypy-gate 已知红，与 brief 声明一致、与本 lane 无关。
- CPU 端到端冒烟：`smoke-plan`（2 tasks × 2 臂 synthetic）→ report 过 `parse_report`；`preflight`（真 membership
  sha + 1,000 family-unique + counterbalance 半对半 + budget）→ PASS；`freeze-t5`/`verify-freeze` 回放一致；
  launcher `--dry-run`（DRAFT receipt）→ `T5_READY`。GPU 冒烟未做（主机关机、不 launch，按 brief）。

## 6. Receipt 草稿

- 路径 `phase6/artifacts/plan030_p5_t4_packet_evidence/owner_phase_t5_receipt.DRAFT.json`（+ `.sha256` sidecar）
- `document_type=ORCHESTRATOR_RECORDED_OWNER_P5_T4_PHASE_T5_EVAL_RECEIPT_DRAFT`；
  `status=DRAFT_NOT_SIGNED_EXECUTION_NOT_AUTHORIZED`；`execution_authorized=false`；
  `owner_signature=NOT_PRESENT_NOT_FORGED`；`implementation_base_commit=1fb30ba5a7dd2e40932f86228f747a0d6d6d4c46`
- `authorization_boundaries` 按 §6 全表：t5_holdout/holdout_access/1000/k8/16000/arm_a=ckpt720_fresh/
  arm_b=0500_merge_to_dense_fresh；training/e6/steps_501_plus/full_300_confirm 全 false；
  dev_selector_waived=true、dev_hv_gate_episode_level=true；r3_r4_jra_clean=false +
  write_r3_r4_jra_clean_true=false；judge_audit_clean=null（orchestrator 落定时注入）；
  full_trajectory_persist_fail_closed=true、counterbalance_required=true、no_hour_cap_no_deepseek_cap=true
- `identities`：membership sha、ckpt720 tree/path、0500 dense path + tree/adapter sha、reward binding/config、
  excluded canonical、0500 lineage（host `…/preflight/e5/0500_lineage.json`，精确前缀 host 侧测量）
- `not_authorized`：E6 / 501+ / full-300 confirm / 改 verdict·契约·阈值 / 写 r3_r4_jra_clean=true /
  复用 400/500 baseline / 改 holdout 分区 / commit·push（本 DRAFT 不授权）
- `budget`：t5_episodes=16000；hardcoded_host_hours=null；deepseek_adjudicator_ceiling_* 全 null；
  owner_decision=NO_HOUR_CAP_NO_DEEPSEEK_CAP；expected_runtime_hours=null（planning 8–10h，
  冒烟后回填）
- 模块 `verify_t5_receipt` 对 DRAFT 校验 PASS（preflight 模式）；execute 模式需 `execution_authorized=true`。

## 7. 未决问题（NEEDS_ORCHESTRATOR）

1. **brief 测试命令路径 stale**：`tests/unit/test_plan030_p5_verdict.py` 不存在（verdict 测试在
   `tests/phase6/test_plan030_p5_contract_and_verdict.py`）。已用真实路径跑 114 passed。orchestrator 落
   最终验收时请用修正路径。
2. **Finish 行无 `trigger` 字段**（holdout 400 条全部 Finish；train/dev 同样）：brief §4.1(d) 声称 row 有
   trigger，与数据不符（实测只有 Escalate/FWR 有）。本 lane 用确定性占位 `"finish_no_trigger"`（verdict
   `parse_report` 要求非空 str；G7 trigger-collapse 对该 cell 仅描述性 veto，不进正向 claim）。请 orchestrator
   确认该占位可接受，或给出正式 Finish trigger 映射。
3. **`judge_audit_clean` 注入位**：默认 false（fail-closed），最终布尔由 orchestrator 在
   `report --judge-audit-clean` 落定时注入（R3@200/@400 PASS 既有证据 + T5 执行时 judge telemetry）。
4. **raw ledger 的 `sampling_claim`**：复用 `phase_look.run_arm` 后，ledger 行内 claim 为 look 冻结值
   `P5_T4_LOOK_SEED_CONSUMED_PER_REQUEST`（cosmetic 元数据，计分/配对不受影响；T5 schedule 行本身携带
   `P5_T4_T5_HOLDOUT_SEED_CONSUMED_PER_REQUEST`）。如要求字节级语义，可后续加性参数化。
5. **0500 lineage 精确路径**：E5 handoff 记录为 host `…/preflight/e5/0500_lineage.json`（前缀省略）。
   本 lane 未在 worktree 找到该文件（host-only），receipt/module 记为身份注记而非可打开路径；
   launch 前请 host 侧确认。dense/adapter/base tree sha 来自已签 STEERING96 receipt（3806cffc…/30f331bb…）。
6. **预算数字未实测**：主机关机、未 launch，`budget_projection` 只报 planning 8–10h；Rule-15 冒烟
   （≤8 eps/sub-shard）实测 it/s 后回填 `T5_SMOKE_EPS_PER_SEC`。
7. **live 引擎启动次数**：counterbalance 分组使每臂 2 次引擎启动（每 layout 一次）；`JudgeGuard
   max_infra_failures=8` 为每 runtime 实例（即每 layout）计数，与 look 单 runtime 的 8 次语义略有差异，
   已在代码注释说明；如需严格对齐可后续调参。
8. **W24 并行**：dev-HV 门 episode 口径（selector/monitor/look_freeze）由 W24 lane 实施；本 lane 未触碰。
   T5 的 G8 episode 口径与 verdict/契约阈值零改动。

## 8. 红线核查

未签字/未伪造签名（`execution_authorized=false`，任何人都不能跑）；未改 verdict/契约/阈值/G1–G10；
未写 `r3_r4_jra_clean=true`（代码中仅 docstring 声明"永不写"）；未碰 holdout 数据/membership/已签收据；
未复用 400/500 look 的 ckpt720 baseline（fresh_both_arms 语义写死）；未把 0500 dense 当训练权重；
未 SSH/未开 CUDA/未调 provider/未 launch/未 commit/未 push。`look_live.py` 改动为 brief 明确要求的
加性参数化（`load_dev_tasks` 硬编码缺陷 → `tasks` 注入 + 反平衡所需 `agent_gpu_id` + env 化并发），
默认行为与 look 完全一致（64/0.70/GPU1 不变）。

## 9. 收尾

改了哪些文件：新增 `plan030_p5_t4_t5.py` / `launch_p5_t4_t5.sh` / `test_plan030_p5_t4_t5.py` /
`owner_phase_t5_receipt.DRAFT.json`(+`.sha256`)；加性修改 `look_live.py`（tasks/agent_gpu_id/env 化）、
`sync_and_preflight.sh`（remote_t5_preflight / remote_t5_launch case）。T5 设计决策：配对 seed（独立
T5 seed 空间，material 无臂名）、并发 env 化（agent/sim max_num_seqs 96、adjudicator 64–128、官方 2500
依据）、per-task parity counterbalance（半对半 500/500，轮换只依赖 task_index）、verdict schema 报告
（写前过 parse_report，judge_audit_clean 注入位默认 false）。Receipt 草稿 sha
`2d5c310851c13599e5aba2c8442b2b48762b4ca0aa6d5beb5ce3cc49109ba4e8`。测试：新 38 passed；既有回归
259 passed（含修正后的 114 组）；ruff 全绿（新增文件）；mypy --strict 自身 0 错误（链上 74 条为既有红）。
待 orchestrator 验收后：签 receipt → Rule 14 → 开机 → 快同步 → 冒烟定标 → 跑 T5 → verdict。

停。等 orchestrator 验收。

REPORT_PATH: /Users/sunxichen/Projects/agentic-gov-wt-p5-t4-w23-t5/phase6/handoff/p5_t4_w23_t5_report.md
STATUS: PASS
