# Worker brief — P5-T4 W21: E5 step-500 steering-96 look launcher + unsigned 96-task look receipt

你是这个 lane 的唯一实现者。这份 brief 自包含：不要假设你知道项目历史。
凡 brief 未授权的事一律不做。**只做 CPU**。不碰 GPU、不开机、不 SSH 主机、
不调用 provider、不训练、不评测、不 commit、不 push。**不要 launch。**

交付后写 `phase6/handoff/p5_t4_w21_e5_look_report.md`，把字段对照表、sha、
测试结果、未决问题写清楚。报告末尾必须有一行 `REPORT_PATH: <绝对路径>`
和一行 `STATUS: PASS|FAIL`。

工作目录就是本 worktree：
`/Users/sunxichen/Projects/agentic-gov-wt-p5-t4-w21-e5-look`
分支 `p5-t4-w21-e5-look` @ `766a1baafe8d80c0bfb7cdc122f580eb001267d3`。
不要切回主 worktree，不要改主分支。

并行 lane：W20 在另一个 worktree 做 E5 训包。你 **不要** 碰 train 模块
（`phase_e5.py`、`launch_p5_t4_phase_e5.sh`、`train_grpo.py`、`minloop_launcher.py`、
E5 训收据、`sync_and_preflight.sh` 的 e5 分支）。

## 0. 一句话任务

照 W17 做 step-400 look 的 **E5 look（step-500）** 加性版：

1. `look_dual.py` 加性：`look_step==500` 默认也滤到**冻结 96-task steering 面板**
   （48+48 / 384+384），与 400 一致；200/300 仍 full-300。
2. 新 launcher `phase6/cuda-packets/P5-T4-GRPO/launch_p5_t4_phase_look_500.sh`。
3. 测试 `tests/unit/test_plan030_p5_t4_phase_look_500.py`（或对现有 look-500 测试加性）。
4. **未签字** E5 look receipt：
   `owner_phase_e5_look_step500_receipt.STEERING96.DRAFT.json`，`execution_authorized=false`。

**不要**改 R3 / R4 / membership / contract / 已签字收据 / task board /
冻结 96 面板 manifest / 100/200/300 look 产物。
**不要**把 500 look 塞进 E5 训收据自动发射。
**不要**写 `r3_r4_jra_clean=true`。
**不要**用已作废的 4800 收据 `2ded3dbc…` 当模板发射端。

## 1. 项目背景（最小集）

中文电子政务（公积金）agentic RL。Plan 030 Stage P5。T4 长程 GRPO。
起点 = pre-RL SFT ckpt720。Reward = v3 terminal-gated。判定 = JRA hybrid +
`deepseek-v4-flash`。Holdout 在 T4 **禁止**。正式科学结论只在 T5/T6。

已完成（look 侧）：

- 100/200/300 **full-300** look `PASS_VERIFY`（+17.8 / +24.2 / +27.9pp）
- **400 改 96-task steering**（owner 2026-08-17 决策 `…_look_96task_20260817.md`）：
  `PASS_STEERING_96`，+26.6pp（0.576→0.841，fresh 两臂 768+768，invalid=0）
- R3/R4@400 PASS / PASS（`…_r3r4_step400_disposition_20260817.md`）
- E5 训包（W20 并行 lane）将 resume ART 0400 → 0500。**0500 尚不存在**：
  本 brief 只准备 look **launcher + 未签收据**，不执行、不依赖 0500 实物
- 两份 expert：E5 YES WITH CAVEATS；500 look 继续 96 steering、两臂 fresh

**look_step=500 语义**：以 **STRATIFIED_96_STEERING_CHECK**（= 96-task × K8 steering）
继续 400 的 look 轨迹。不是 full-300 look。两臂 **fresh**：ckpt720 + **0500** merge-to-dense。
禁止复用 400 baseline。

## 2. 上游事实（已核实，照抄进代码常量 / receipt 绑定；不要发明第二种）

### 身份

| 项 | 值 |
|---|---|
| 当前 HEAD（implementation_base_commit） | `766a1baafe8d80c0bfb7cdc122f580eb001267d3` |
| 分支 | `sunxichen/phase6-rl-exp`（worktree 分支 `p5-t4-w21-e5-look` 只用于写代码，receipt 记实现基线 commit） |
| base ckpt720 tree | `259e038adfd4cf0044e0285813421f84e0589370fe2c3ee7e435daf5cb09da14` |
| ckpt720 agent path | `/root/autodl-tmp/checkpoints/agent_sft/qwen3_4b_lora_r128/merged_4b_ckpt720` |
| membership tasks sha | `8fbc21c18950396934cf918f11240436d171601b36d856e2bda2ee09c3191825` |
| reward binding | `sr5-final-prepared-pool-k8-v3-r1` |
| reward config sha | `5482babb477eec3a03f5a97884bb1c49fed555a42bc195269ece0bfc9669aba9` |
| look freeze id | `p5-t4-e1-step100-devlook-v1` |
| look freeze self sha | `59c08f963d2f7c7c528a67a99346e67f9d1c139b6a869c546388067b3d70d7f8` |
| 200 look freeze self sha（历史 refer） | `d0906be55e40b76bb506e02681606e06ebccf99d2c915d1b7b2fe1c597bdfb25`（E3 look receipt file sha，同 freeze） |
| 同 ART run | `/root/autodl-tmp/agentic-gov-runs/p5-t4/2e3d16996f38-20260812T161331Z` |
| E5 候选 = **0500** | ART `checkpoints/0500` 训练态 → merge-to-dense（本 brief 不测量；写 `TO_BE_MEASURED_AFTER_E5_TRAIN`） |
| 0500 dense path（待生成） | `/root/autodl-tmp/checkpoints/agent_p5t4e1_merged/2e3d16996f38-20260812T161331Z_ckpt0500_merged_dense` |
| 96 面板 manifest | `phase6/data/plan030_p5_t4_look_96_v1/panel_manifest.json` |
| 96 面板 manifest file sha | `c48f287a3627360f6de65e7128c61c51b35e2bca954537ff93e2987d752f0083` |
| 96 面板 self sha | `ad68d81101e8c8bffb9950c0f78403bd033eff1b21cea830514c91ed7510981d` |
| 96 task-id list sha | `d05071cc79325c3b571c370833be62d21d07c0bb7545d36ef4b3580676d7a220` |
| 96 面板 seed_root | `20260609`（12 cell × 8，family-unique 96） |
| 400 look_step400.jsonl sha | `6011523e4d126e4e5a54db3c132aae0d1036703b627e23e713dede60aeda17ce` |
| 400 analysis.json sha | `a632df73ed9e6f8ff06bebc9f85b5dc979486b583c223c4607443e56524a4c01` |
| 96-analysis sha | `b6a1414426290140336860912370ddb3cfbab4e19c3e58bd4bddce81dd2435aa` |
| E4 STEERING96 look receipt file sha | `e97155ac222ae481b7920c50d9d5a44b8d3dfbee0ed343482942a50cefa116a0` |
| E4 作废 4800 look 收据 sha（**勿发射**） | `2ded3dbc5c5104ee58112822c15bf86cb83e480510139ba1ed264d366a59327d` |
| E4 训收据 file sha | `d7838798af86b4a5dfed48de8ec1c2821851a586db5598a5fbc946311551f56b` |
| look 拓扑（400/500） | T3b 双 worker：同卡 dense agent + frozen sim in-process，`agent_util=0.45` / `sim_util=0.30`，并发 8，48+48 / 384+384。**不是** step-100 那种 64 split-card |
| adjudicator | `deepseek-v4-flash`（JRA hybrid），adjudicator on |
| NLI | cpu |
| `full_trajectory` | persist fail-closed；valid episode 缺 sidecar 拒收 |
| SSH | `ssh autodl_digitalcnzz`（hostname 会变，**不要因 hostname 卡流程**） |
| shutdown | 只有 orchestrator 能手动 `/usr/bin/shutdown`；不要脚本关 |

### 400 look 科学状态（描述性；写进 receipt 的 look_binding，不当 T5）

来自 96-analysis `b6a14144…`：96-basis 400 fresh 两臂 Δ = **+0.266**（SE≈0.046，
U99 +0.353）；终局 Δ Esc +0.023 / Finish +0.090 / FWR +0.684。R2 无红、consecutive 全 0。
futility 只在 200。`r3_r4_jra_clean=false`。96 不能当 full-300 R2 / `PASS_VERIFY` / 选择器。

## 3. 权威文件（先读再写）

必须读：

- `phase6/plan030_p5_t4_look_dual.py`（重点：`resolve_dual_panel`、`filter_steering_96_schedule`、
  `partition_identity`、preflight / run-shard / merge / collect-shard 的 arm-choices 与 look-flag）
- `phase6/cuda-packets/P5-T4-GRPO/launch_p5_t4_phase_look_400.sh`（整文件抄结构）
- `phase6/plan030_p5_t4_phase_look.py`（`LOOK_STEP_*` / `ARM_CANDIDATE_*` / `DUAL_CANDIDATE_ARMS`）
- `tests/unit/test_plan030_p5_t4_phase_look_400.py`、`tests/unit/test_plan030_p5_t4_look_dual.py`
  （现有测试，了解断言形状）
- `phase6/handoff/p5_t4_decision_e4e5_look_96task_20260817.md`
- `phase6/handoff/p5_t4_handoff_e4_complete_to_e5_20260817.md`（§500 look 包 / 红线）
- `phase6/artifacts/plan030_p5_t4_packet_evidence/owner_phase_e4_look_step400_receipt.STEERING96.json`
  (已签 400) 与 `.STEERING96.DRAFT.json`（模板）
- `docs/orchestrator-workflow-rules-gpu-rounds.md` Rule 2 / 3 / 4 / 14 / 15

不要重写 look_dual 的既有逻辑。加性接入。

## 4. 代码必须长什么样

### 4.1 `phase6/plan030_p5_t4_look_dual.py` 加性

- 加 `LOOK_STEP_500 = 500` / `ARM_CANDIDATE_500 = "0500"`（进口自 `phase_look` 或在本模块对齐
  `LOOK_STEP_400` / `ARM_CANDIDATE_400` 的同构位置新增；**优先**在 `phase_look.py` 加常量再
  re-export，与 300/400 同构；若加进 `phase_look.py`，`__all__` 同步）。同时
  `CANDIDATE_CHECKPOINT_ID_500 = "0500"`。
- `DUAL_CANDIDATE_ARMS` 扩为含 `ARM_CANDIDATE_500`（**加性**，不删 200/300/400）。
- `resolve_dual_panel`：默认 `96` 的条件从 `int(look_step) == LOOK_STEP_400` 扩为
  `int(look_step) in (LOOK_STEP_400, LOOK_STEP_500)`（400 与 500 都默认 96；200/300 仍 full）。
- preflight 的 receipts `look_flag`：`look_step==500 → "look_step500"`。
- arm-choices（preflight/run-shard/merge/collect-shard）扩为含 `ARM_CANDIDATE_500`。
- arm 校验报错文案里的「0200/0300/0400」扩为含 0500（保持 fail-closed 语义不变）。
- partition identity / steering-96 过滤路径已与 look_step 解耦（按 `--panel` / resolved panel 判定），
  确认 500 走 96 分支自动成立；若另有按 `look_step` 硬编码 400 的地方，加性扩到 500。

### 4.2 `launch_p5_t4_phase_look_500.sh`

照 400 launcher 抄。改：

- 所有 `400` → `500`、`look_step400` → `look_step500`、`PHASE_LOOK_400_READY` → `PHASE_LOOK_500_READY`
- `--arm ckpt720|0500`；`--look-step 500`；`LOOK_OUT_DIR` 默认 `.../look-step500`
- READY 文案：`look_step=500 label=STRATIFIED_96_STEERING_CHECK not_full_dev_look=1`；
  `dev_tasks=96 k=8`；`arms=ckpt720_baseline+0500_candidate one_arm_at_a_time fresh_both_arms=1
  baseline_reuse=0`；`episodes=768+768=1536`；`shards=48_tasks+384_episodes_per_card whole_K8_groups`
- 收据 L2：仍要求 `look_step500=true`；t5/holdout false；`train_from_dense_merge` /
  `promote_0400_to_t5` / `promote_0500_to_t5` 不得为 true。receipt 若带 `steering_96=true` /
  `STEERING96` 则校验 `label=STRATIFIED_96_STEERING_CHECK`、`baseline_reuse!=true`、
  `fresh_both_arms=true`、`budget.look_episodes in (None, 1536)`
- execute 仍走 `look_dual run-shard --look-step 500`（会吃 96 过滤）
- `full_trajectory` persist fail-closed 保留
- off_peak 注记保留（北京 09–12 / 14–18 除外）
- dry-run 只是 CPU preflight + READY，绝不 launch

### 4.3 测试

新文件 `tests/unit/test_plan030_p5_t4_phase_look_500.py`，覆盖至少：

1. `resolve_dual_panel(500, None)` → `96`；`resolve_dual_panel(500, "full")` → `full`；
   `resolve_dual_panel(200, None)` → `full`（回归）
2. preflight `--look-step 500` partition identity = 96 / 48+48 / 384+384
3. `look_step==500` → `look_flag "look_step500"`（receipt verify 出口）
4. DRAFT receipt `execution_authorized` 不是 true
5. launcher dry-run 打印 96 / 1536 / STEERING_96（subprocess）

跑：

```
env -u PYTHONPATH uv run pytest tests/unit/test_plan030_p5_t4_phase_look_500.py tests/unit/test_plan030_p5_t4_phase_look_400.py tests/unit/test_plan030_p5_t4_look_dual.py tests/unit/test_plan030_p5_t4_look_96.py -q
```

400 / look_dual / look_96 测试必须仍绿。不要改既有测试迁就 500。
本机 mypy-gate(wandb) 已知红，与你无关。新增 `.py` 自己 `ruff check` + `mypy --strict`。

## 5. 未签字收据

路径：
`phase6/artifacts/plan030_p5_t4_packet_evidence/owner_phase_e5_look_step500_receipt.STEERING96.DRAFT.json`
+ sidecar `.sha256`

schema 对照已签 400 STEERING96 / 其 DRAFT。不得另发明 document_type 家族。

必须：

- `document_type`: `ORCHESTRATOR_RECORDED_OWNER_P5_T4_PHASE_E5_LOOK_STEP500_RECEIPT_STEERING96_DRAFT`
- `status`: `DRAFT_NOT_SIGNED_EXECUTION_NOT_AUTHORIZED`
- `execution_authorized`: false
- `owner_signature`: `NOT_PRESENT_NOT_FORGED`
- `phase`: `E5_LOOK_500`；`label`: `STRATIFIED_96_STEERING_CHECK`
- `not_full_dev_look=true`；`steering_96=true`；`fresh_both_arms=true`；`baseline_reuse=false`
- `implementation_base_commit`: `766a1baafe8d80c0bfb7cdc122f580eb001267d3`
- `e4_train_receipt_sha256`: `d7838798af86b4a5dfed48de8ec1c2821851a586db5598a5fbc946311551f56b`
- `e4_look_step400_steering96_receipt_sha256`: `e97155ac222ae481b7920c50d9d5a44b8d3dfbee0ed343482942a50cefa116a0`
- 不写/不指向作废 4800 `2ded3dbc…` 作为发射模板（可以字段级注明该文件已作废勿发射，作为历史事实）
- 0500 adapter/dense tree sha：**`TO_BE_MEASURED_AFTER_E5_TRAIN`**
- 0500 dense path：填上面 §2 的预测路径并注明「待 E5 训练后生成」
- `owner_decision_id`：显式新 id（如 `PLAN030-P5-T4-PHASE-E5-LOOK-STEP500-STEERING96-20260817-DRAFT`）
- `recorded_at_utc`：写你落盘时的 UTC；`previous_draft_file_sha256`：无前稿可不写或写空态并注明

`authorization_boundaries` 必须显式 boolean：

| 键 | 值 |
|---|---|
| look_step500 | true |
| steering_96 | true |
| training | false |
| cuda | true（仅签字后；DRAFT 注明不可执行） |
| t5_holdout / holdout_access | false |
| train_from_dense_merge | false |
| promote_0400_to_t5 / promote_0500_to_t5 | false |
| phase_E5_and_beyond / steps_501_plus | false |
| r3_r4_at_400 | true（已执行，PASE，注明这是已完成义务的事实记录） |
| r3_r4_at_500 | false（**非**合同义务；本收据**不**授权执行 R3/R4@500） |
| r3_r4_executed_by_this_receipt | false |
| write_r3_r4_jra_clean_true_without_jra_reattest | false |
| full_trajectory_persist_fail_closed | true |

`look` 块：`look_step: 500`、`look_episodes: 1536`、`episodes_per_arm: 768`、
`n_tasks: 96`、`k: 8`、`shards: "48_tasks+384_episodes_per_card"`、panel 三 sha +
`seed_root: 20260609`、`not_full_dev_look: true`、`fresh_both_arms: true`、
`baseline_reuse: false`、`off_peak_preferred: true`。

`not_authorized` 至少列：T5、holdout、401+（含 501+）、从 dense 训、把 96 当 full-300
R2/selector/`PASS_VERIFY`、把 0500 当 T5 候选、在本草稿下 launch、复用 400 (ckpt720) baseline、
写 `r3_r4_jra_clean=true`、自动执行 R3/R4@500、commit/push、改阈值/面板/种子、
发射作废 4800 收据。

`budget`：`look_episodes=1536`，`hardcoded_look_hours=null`、
`deepseek_adjudicator_ceiling_live_calls=null`、`deepseek_adjudicator_ceiling_rmb=null`、
`owner_decision=NO_HOUR_CAP_NO_DEEPSEEK_CAP`、`off_peak_preferred=true`。

## 6. 允许写 / 禁止写

**允许写：**

- `phase6/cuda-packets/P5-T4-GRPO/launch_p5_t4_phase_look_500.sh`（新）
- `phase6/plan030_p5_t4_look_dual.py`（只加 500 支持，加性）
- `phase6/plan030_p5_t4_phase_look.py`（只加 500 常量，加性；__all__ 同步）
- `tests/unit/test_plan030_p5_t4_phase_look_500.py`（新）
- `phase6/artifacts/plan030_p5_t4_packet_evidence/owner_phase_e5_look_step500_receipt.STEERING96.DRAFT.json`
- `phase6/artifacts/plan030_p5_t4_packet_evidence/owner_phase_e5_look_step500_receipt.STEERING96.DRAFT.json.sha256`
- `phase6/handoff/p5_t4_w21_e5_look_report.md`
- 本 brief 已在 worktree，不要改它

**禁止写：**

- 已有 E1..E4 收据 / look 产物 / lineage / membership / contract / schedule / task board
- 冻结 96 面板 manifest（`look_96_v1/panel_manifest.json`）与 `look_96.py`
- `src/agentic_gov/**`
- W20 lane 的 train 文件（phase_e5、train_grpo、minloop_launcher、preflight、sync e5 分支、E5 训收据）
- 改 400/300/200 look launcher 或既有测试来迁就 500
- 任何 commit / push / SSH / CUDA / provider

## 7. 验收

1. `resolve_dual_panel(500)`=96；200/300 回归 full
2. preflight 500 partition = 96/48/48、384+384
3. 500 测试绿；400/look_dual/look_96 测试仍绿
4. launcher dry-run READY 文案含 96 / 1536 / STEERING_96 / fresh_both_arms=1
5. DRAFT JSON 合法；`execution_authorized` 不是 true
6. 收据无小时 / DeepSeek / RMB cap（null）
7. 0500 hash 字段 = `TO_BE_MEASURED_AFTER_E5_TRAIN`
8. 报告有字段对照表 + 测试输出摘要 + `NEEDS_ORCHESTRATOR` 清单

## 8. 红线

- 不签字、不伪造 `owner_signature`。
- 不开机、不 SSH、不训练、不评测、不碰 holdout、**不 launch**。
- 不改冻结阈值 / 面板 / seed / 选择器。
- 不把 96 当 full-300 `PASS_VERIFY` / 选择器输入。
- 不写 `r3_r4_jra_clean=true`。
- 不发射作废 4800 收据 `2ded3dbc…`。
- 不复用上一 look 的 ckpt720 baseline（fresh_both_arms 语义）。
- 不把 500 look 塞进 E5 训收据。
- 复杂卡住就停，写 `NEEDS_ORCHESTRATOR`，不要发明科学数字。
- **不要 commit。**

## 9. 完成后

1. 写完整报告。
2. 报告末尾：
   `REPORT_PATH: /Users/sunxichen/Projects/agentic-gov-wt-p5-t4-w21-e5-look/phase6/handoff/p5_t4_w21_e5_look_report.md`
   `STATUS: PASS` 或 `STATUS: FAIL`
3. 用一两段话说完：改了哪些文件、500 look 收据草稿 sha、测试结果。
4. 停。等 orchestrator 验收。
