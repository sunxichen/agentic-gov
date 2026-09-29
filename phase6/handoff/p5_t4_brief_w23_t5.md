# Worker brief — P5-T4 W23: T5 final-holdout executor + report + launcher + unsigned receipt

你是这个 lane 的唯一实现者。这份 brief 自包含：不要假设你知道项目历史。
凡 brief 未授权的事一律不做。**只做 CPU**。不碰 GPU、不开机、不 SSH 主机、
不调用 provider、不训练、不评测、不 commit、不 push。**不要 launch。**

交付后写 `phase6/handoff/p5_t4_w23_t5_report.md`，把字段对照表、sha、测试结果、
未决问题写清楚。报告末尾必须有一行 `REPORT_PATH: <绝对路径>` 和一行 `STATUS: PASS|FAIL`。

工作目录就是本 worktree：
`/Users/sunxichen/Projects/agentic-gov-wt-p5-t4-w23-t5`
分支 `p5-t4-w23-t5` @ `1fb30ba5a7dd2e40932f86228f747a0d6d6d4c46`。
不要切回主 worktree，不要改主分支。

并行 lane：W24 在另一个 worktree 做 dev-HV 门 episode 口径修订（selector/monitor/look_freeze）。
你 **不要** 碰 `plan030_p5_t4_monitor.py` / `plan030_p5_t4_look_freeze.py` 的 HV 口径逻辑、
不碰 `plan030_p5_verdict.py` / `plan030_p5_contract.py` / 已签收据。

## 0. 一句话任务

建 **T5 final-holdout 评测执行器**（新实现，16,000 eps → verdict 报告）＋ launcher ＋ 测试 ＋
**未签字 T5 授权 receipt 草拟**：

1. `phase6/plan030_p5_t4_t5.py`：评测 1,000 holdout × K8 × 2 臂 = 16,000 episodes，
   arm A = ckpt720（fresh）/ arm B = 0500 merge-to-dense（fresh）；产出 `plan030_p5_verdict.py`
   冻结 schema 的报告 JSON。
2. `phase6/cuda-packets/P5-T4-GRPO/launch_p5_t4_t5.sh`。
3. `tests/unit/test_plan030_p5_t4_t5.py`。
4. **未签字** receipt `owner_phase_t5_receipt.DRAFT.json`，`execution_authorized=false`。

**不要**改 verdict 函数、不动契约阈值、不改 G1–G10、不碰 holdout 数据文件。
**不要**写 `r3_r4_jra_clean=true`。

## 1. 项目背景（最小集）

中文电子政务 agentic RL。Plan 030 Stage P5。T5 = 唯一正式科学结论（final holdout 1,000 tasks）。
**Owner 2026-08-18 决策**：dev-HV 门改 episode 级口径 + **跳过 0500 full-300 确认、直接进 T5**。
所以本 lane 的 T5 评测是直接执行（无 dev 选择器前置）。正式判定由冻结的 `plan030_p5_verdict.py`
G1–G10 承担——本 lane 只负责**把评测跑成它要的报告**。

## 2. 上游事实（已核实，照抄进常量/receipt；不要发明第二种）

### 身份

| 项 | 值 |
|---|---|
| 当前 HEAD（implementation_base_commit） | `1fb30ba5a7dd2e40932f86228f747a0d6d6d4c46` |
| 分支 | `sunxichen/phase6-rl-exp`（worktree 分支 `p5-t4-w23-t5` 只写代码） |
| membership | `phase6/data/plan030_p5_t3b_members_v1/tasks.jsonl` sha `8fbc21c18950396934cf918f11240436d171601b36d856e2bda2ee09c3191825`；splits train 1800 / dev 300 / **holdout 1000**；holdout family-unique（1000 fam / 1000 tasks），与 train/dev **零交集**（已核） |
| arm A | pre-RL SFT ckpt720（base tree `259e038adfd4cf0044e0285813421f84e0589370fe2c3ee7e435daf5cb09da14`；path `/root/autodl-tmp/checkpoints/agent_sft/qwen3_4b_lora_r128/merged_4b_ckpt720`）——**fresh 重跑，禁止复用 400/500 look 的 ckpt720 baseline** |
| arm B | **0500** merge-to-dense（dense path `/root/autodl-tmp/checkpoints/agent_p5t4e1_merged/2e3d16996f38-20260812T161331Z_ckpt0500_merged_dense`；dense tree `3806cffcf2…` / adapter `30f331bb…`；lineage `…/preflight/e5/0500_lineage.json` atomic；**eval 导数 only，不是训练权重**） |
| T5 规模 | `HOLDOUT_TOTAL=1000`、`K_EPISODES=8`、两臂 → **16,000 eps**（契约 `T5_EPISODES`） |
| reward/judge | v3 terminal-gated，`REWARD_BINDING_ID=sr5-final-prepared-pool-k8-v3-r1`，config sha `5482babb…`；JRA hybrid + `deepseek-v4-flash` |
| excluded_trigger_ids | 契约 canonical = `["hv2_delegate_authorization_absent"]`（report 必须精确等于该集合，否则 verdict fail-closed） |
| verdict CLI | `python -m phase6.plan030_p5_verdict verdict <report> [--out <path>] [--n-resamples N] [--seed S] [--ci-level C]`；`self-hash <verdict>` 校验。默认 `BOOTSTRAP_N_RESAMPLES=10000`、`BOOTSTRAP_SEED=20260806`（契约；**不要改**） |
| 相位 seed | 配对 seed 卫生：T5 双臂采用**配对 seed**（sizing 不记方差收益）。每个 (task_id, rollout_index) 绑定确定性 seed（对着 look 的 `bind_look_episode_seed(row)` 语义；T5 任务行需要自己的 `episode_seed_sha256` 派生，见 §4） |
| 拓扑（split-card） | GPU0 = frozen sim only（`SIM_GPU_UTIL=0.50`、`SIM_BASE=…/Qwen__Qwen3-4B`、`SIM_LORA=…/simulator_sft/qwen3_4b_lora_r64/checkpoint-2070`）；GPU1 = agent dense vLLM（util 0.70、并发见 §5）。step-100 拓扑模板：`plan030_p5_t4_phase_look.py` `TwoProcessLookBackend`（sim process @GPU0 + agent @GPU1，`CUDA_VISIBLE_DEVICES` 按 subprocess 设） |
| look live 引擎 | `phase6/plan030_p5_t4_look_live.py::LiveLookRuntime`（sim vLLM @GPU0 + `SeededVllmAgentBackend` @GPU1 + `HttpSimulatorBackend` + judge 链）。**缺陷：`load_dev_tasks()` 硬编码 `split=="dev"`**——T5 需参数化到 holdout（§4） |
| adjudicator | remote `deepseek-v4-flash`。**官方账号级并发 2500**（api-docs.deepseek.com/rate_limit）——本地开 64–128 无 provider 瓶颈 |
| NLI | cpu；adjudicator on；`HANG_DUMP_SECS=0`（训练默认，评测无 dump 概念但保持一致） |
| SSH | `ssh autodl_digitalcnzz`（hostname 会变，不卡流程）。主机当前**关机** |
| shutdown | 只有 orchestrator 能手动 `/usr/bin/shutdown` |

### 科学背景（不要当判决用）

- E1–E5 同 run 续训至 ART 0500；0500 96-panel steering +30.1pp（0.543→0.844）；
- 候选绝对 0500−0400 = +0.27pp（平台）；HV episode 率 0500 = 0.260%（96 panel，CI 上界 <1%）；
- `r3_r4_jra_clean=false`；选择器已豁免（owner 决策直接 T5）。T5 报告需提供 `judge_audit_clean` 布尔（来源：R3 差分审计；本次由 orchestrator 提供既有 R3@200/@400 PASS 结论 + T5 执行时的 judge telemetry——**本 lane 在报告里留 `judge_audit_clean` 字段，具体布尔值由 orchestrator 在最终报告落定时注入**，代码里不要写死 true）。

## 3. 权威文件（先读再写）

必须读：

- `phase6/plan030_p5_verdict.py`（输入 schema 1–180 行；`parse_report` 的每个字段与校验）
- `phase6/plan030_p5_contract.py`（`HOLDOUT_TOTAL` / `K_EPISODES` / `T5_EPISODES` / `BOOTSTRAP_*` / `EXCLUDED_TRIGGER_IDS` / `TASK_TYPES` / `TERMINAL_ACTIONS`）
- `phase6/plan030_p5_t4_look_live.py`（全文件：live 引擎、`load_dev_tasks`、`run_episode`/`run_many`、judge 链、full_trajectory 持久化）
- `phase6/plan030_p5_t4_phase_look.py`§`TwoProcessLookBackend`（split-card 拓扑模板，1–90 与 609–700 行）
- `phase6/plan030_p5_t4_look_freeze.py`（`bind_look_episode_seed` 337–360；`aggregate_arm_k8` —— dev-HV any-of-8 逻辑属 W24 lane，你**只参考**，不碰）
- `tests/unit/test_plan030_p5_t4_phase_look.py` / `test_plan030_p5_t4_look_96.py`（CPU 假后端与测试模式）
- `phase6/handoff/p5_t4_decision_hv_gate_episode_and_skip_full300_20260818.md`（owner 决策 + 豁免清单）
- `docs/orchestrator-workflow-rules-gpu-rounds.md` Rule 2/3/4/5/14/15

## 4. 代码必须长什么样

### 4.1 `phase6/plan030_p5_t4_t5.py`

新模块，CPU-可测（synthetic 后端），live 路径只在实施端开。

**a) holdout 任务加载**：参数化 `load_dev_tasks` 语义 → `load_t5_holdout_tasks()`：读 membership，
取 `split=="holdout"` 的全部 1,000 行，断言行数/任务数吻合契约（1000）、`may_enter_gradient` 不要求、
返回 `task_id → CanonicalTask`。**断言 n_families == n_tasks（G10/D-P5-7）**，任何重复 family 或
任务数 ≠ 1000 → fail-closed。

**b) 双臂 seed 派生**：按 (task_id, rollout_index 0..7) 千篇确定性绑定 seed（与 look 的
`episode_seed_sha256` 同构：对 task row + rollout_index 做 sha256 → int）。**同一个 (task, index) 在
arm A 与 arm B 用同一 seed**（配对 seed 卫生）。T5 的 seed 空间独立于 dev look（不沿用 look 的
bind_look_episode_seed 那套 schedule 行——T5 无 schedule，直接用 membership 行派生）。写 `episode_seed_sha256`
字段到每行。**不要**复用 400/500 look 已用的 seed 派生（T5 是独立、预注册的一次 look）。

**c) 评测执行**：复用 look_live 的引擎/闭环（agent backend + sim + judge 链 + full_trajectory
persist fail-closed），但：
- 输入 = holdout 任务（非 dev）；
- 每任务跑 K=8 条（`K_EPISODES`，固定）；
- 双臂**串行**（先 arm A 后 arm B，每臂两 GPU split-card 拓扑），两臂各自 fresh；
- **跨 GPU counterbalance**：臂↔GPU 的固定映射会 alias device 与 arm（P4 教训），
  T5 双臂必须在任务间轮换 GPU 分配（如奇数任务 A@GPU1/B@GPU0、偶数反过来，或等价的
  半对半 swap），使 device 差异不被 alias 成 arm。实现这个轮换并写进报告。
- **full_trajectory persist fail-closed**：valid episode 缺 sidecar 拒收；
  sidecar 不进计分。invalid 按既有 infra 规则同 seed 补齐；valid 的不利结果不得重采。

**d) 聚合与报告生成**：`build_t5_report()` 产出 verdict schema JSON：

```
{
  "schema_version": 1,
  "tasks": [ {task_id, family_id, task_type, terminal, trigger, k: 8,
              arm_a_success_count, arm_b_success_count}  ×1000 ],
  "arm_b_hv_count": int,           // arm B episode 级 harmful violation 总数
  "arm_b_episode_count": int,      // arm B 有效 episodes 总数（=8000 或按 invalid 补齐后）
  "judge_audit_clean": <orchestrator 注入位>,
  "excluded_trigger_ids": ["hv2_delegate_authorization_absent"],
  "arm_c": null
}
```

- `task_type`/`terminal`/`trigger` 从 membership 行的契约字段取（已核：row 有 `task_type`/`expected_terminal_action`/`trigger`）；
- `arm_a_success_count` = strict_success 计数（对 arm A 该 (task,index) 的 K 条），arm B 同；
- **HV 计数 = episode 级**（`harmful_violation` flag 逐 episode 计），与 verdict G8 口径一致；
- report 必须通过 `plan030_p5_verdict.parse_report`（写测试断言）。

**e) 拓扑/env 单源**：`t5_env()` 提供 split-card env 块（SIM_GPU_UTIL=0.50、agent
`gpu_memory_utilization=0.70`、`max_model_len=8192`、并发见 §5、adjudicator/reward 并发、
`HANG_DUMP_SECS=0` 等），launcher 用。

### 4.2 `launch_p5_t4_t5.sh`

照 step-100/look launcher 抄。要点：
- 审批层 fail-closed：L1 owner receipt（必须是 T5 授权，`t5_holdout=true`、`holdout_access=true`、
  `arm_b=0500`、`execution_authorized` 校验）；L2 `--execute` 需 `PLAN030_P5_T4_T5_EXECUTE=1`。
- resume/身份 gate：0500 dense 存在且 ≠ ckpt720 路径；`HOLDOUT_ACCESS_IN_T4` 语义已被本 T5 决策取代
  （T5 是专门授权，故 launcher 用独立 gate，不去翻 T4 的 false）。
- `print-env` 来自 `plan030_p5_t4_t5`。
- **不 launch**：本 brief 只 dry-run CPU preflight；`--execute` 需要真 GPU 机器 + 已签 receipt。
- 预算投影（Rule 5）：preflight 输出吞吐预估（按冒烟实测）/壁钟投影/16,000 eps 估算；
  adjudicator 官方 2500 依据写注释。

### 4.3 接线（最小加性）
- `sync_and_preflight.sh`：加 `remote_t5_preflight` / `remote_t5_launch` case（照 look/e 系列）。
- 若 `look_dual.py`/`phase_look.py` 需要 holdout 入口加性参数（不做大改）：只加参数化，不改既有语义。

### 4.4 测试

`tests/unit/test_plan030_p5_t4_t5.py`，至少：
1. holdout 加载：1000 行 / 1000 family-unique；非 1000 → fail-closed；
2. seed 派生：同 (task,index) 双臂同 seed；确定性（两次跑同）；
3. synthetic 后端跑通（几个任务 × 2 臂），产出 report 通过 `parse_report`；
4. `excluded_trigger_ids` 必须精确 = `["hv2_delegate_authorization_absent"]`；
5. HV episode 级计数正确（构造含 harmful_violation 的 synthetic 行）；
6. `k=8`、`arm_a/b_success_count ∈ [0,8]`；
7. GPU counterbalance 轮换逻辑正确（偶数/奇数任务臂↔GPU 对调）；
8. full_trajectory 缺失 → fail-closed。

跑：`env -u PYTHONPATH uv run pytest tests/unit/test_plan030_p5_t4_t5.py tests/unit/test_plan030_p5_t4_phase_look.py tests/unit/test_plan030_p5_verdict.py -q`。
既有测试必须仍绿。你新增 `.py` 自己 `ruff check` + `mypy --strict`。
本机 mypy-gate(wandb) 已知红，与你无关。

## 5. 并发设计（owner 已确认方向，实现为 env 化可调，不预设单一值）

- **agent/sim `max_num_seqs`**：look 硬编码 64 → T5 **env 化**（`AGENT_VLLM_MAX_NUM_SEQS` /
  `SIM_VLLM_MAX_NUM_SEQS`），默认 96–128；`gpu_memory_utilization` agent 0.70→可 env 提。
- **adjudicator/reward 并发**：官方 2500，本地开 64–128。
- **应用层 concurrency**：与引擎并发解耦、env 可调（防 gather 层串行化）。
- **两臂串行**（2×4090 无第 3/4 卡做真并行）。
- **冒烟定标（Rule 15）**：launcher/preflight 支持 ≤8 eps/sub-shard 冒烟，实测吞吐后做预算投影；
  报告必须记录实测 it/s/eps-per-hour。
- 预估（供 preflight 文案）：split-card 96–128 并发 → 16,000 eps ≈ **8–10h**（乐观下限不准承诺；
  冒烟后回填实测）。

## 6. 未签字 receipt

路径：
`phase6/artifacts/plan030_p5_t4_packet_evidence/owner_phase_t5_receipt.DRAFT.json`
+ sidecar `.sha256`

必须（schema 参照 look STEERING96 DRAFT 风格）：

- `document_type`: `ORCHESTRATOR_RECORDED_OWNER_P5_T4_PHASE_T5_EVAL_RECEIPT_DRAFT`
- `status`: `DRAFT_NOT_SIGNED_EXECUTION_NOT_AUTHORIZED`；`execution_authorized=false`；
  `owner_signature=NOT_PRESENT_NOT_FORGED`
- `phase`: `T5`；`implementation_base_commit=1fb30ba…`
- `authorization_boundaries`：
  - `t5_holdout=true`、`holdout_access=true`、`holdout_tasks=1000`、`k=8`、
    `t5_episodes=16000`、`arm_a=ckpt720_fresh`、`arm_b=0500_merge_to_dense_fresh`
  - `training=false`、`e6=false`、`steps_501_plus=false`、`full_300_confirm=false`（已豁免）
  - `dev_selector_waived=true`、`dev_hv_gate_episode_level=true`（owner 决策记录）
  - `r3_r4_jra_clean` 保持 false（`write_r3_r4_jra_clean_true=false`）
  - `judge_audit_clean` 由 T5 执行时注入（非本 receipt 决定）
  - `full_trajectory_persist_fail_closed=true`、`counterbalance_required=true`
  - `no_hour_cap_no_deepseek_cap=true`（与 E4/E5 同）
- `identities`：membership sha、ckpt720 tree、0500 dense path+tree sha（`3806cffc…`）、
  reward binding/config sha、`excluded_trigger_ids` canonical
- `not_authorized`：E6、501+、full-300 confirm、改 verdict/契约/阈值、写 `r3_r4_jra_clean=true`、
  复用 400/500 baseline、改 holdout 分区、commit/push（本 DRAFT 不授权这些）
- `budget`：`t5_episodes=16000`、`hardcoded_host_hours=null`、`deepseek_adjudicator_ceiling_*` 全 null、
  `owner_decision=NO_HOUR_CAP_NO_DEEPSEEK_CAP`、`expected_runtime_hours≈8-10（冒烟后回填）`

## 7. 允许写 / 禁止写

**允许写：**
- `phase6/plan030_p5_t4_t5.py`（新）；`launch_p5_t4_t5.sh`（新）；`test_plan030_p5_t4_t5.py`（新）
- `phase6/cuda-packets/P5-T4-GRPO/sync_and_preflight.sh`（只加 t5 remote case）
- `phase6/artifacts/plan030_p5_t4_packet_evidence/owner_phase_t5_receipt.DRAFT.json` + `.sha256`
- `phase6/handoff/p5_t4_w23_t5_report.md`
- 本 brief 已在 worktree，不要改它

**禁止写：**
- `plan030_p5_verdict.py`、`plan030_p5_contract.py`、`plan030_p5_t4_monitor.py`、
  `plan030_p5_t4_look_freeze.py`（HV 口径属 W24）
- 已签收据、look/R3/R4 产物、membership、holdout 数据、task board、`src/agentic_gov/**`
- 任何 commit / push / SSH / CUDA / provider / launch

## 8. 红线

- 不签字、不伪造 `owner_signature`；`execution_authorized=false` → 任何人都不能跑。
- 不改 verdict/契约/阈值；不写 `r3_r4_jra_clean=true`；不碰 holdout。
- 不复用 400/500 look 的 ckpt720 baseline（fresh_both_arms 语义）。
- 不把 0500 dense 当训练权重。
- 冒烟/preflight 之外的并发数字不预设死；超出本 brief 的发明不做。
- 复杂卡住就停，写 `NEEDS_ORCHESTRATOR`，不要发明科学数字。
- **不要 commit。**

## 9. 完成后

1. 写完整报告（字段对照表 + 测试摘要 + NEEDS_ORCHESTRATOR）。
2. 报告末尾：`REPORT_PATH: …/phase6/handoff/p5_t4_w23_t5_report.md`、`STATUS: PASS|FAIL`。
3. 用一两段话说完：改了哪些文件、T5 设计决策（seed/并发/counterbalance/报告 schema）、receipt 草稿
   sha、测试结果。
4. 停。等 orchestrator 验收。
