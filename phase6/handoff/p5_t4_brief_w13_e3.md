# Worker brief — P5-T4 W13: E3 CPU adapter + launcher + unsigned receipt

你是这个 lane 的唯一实现者。这份 brief 自包含：不要假设你知道项目历史。
凡 brief 未授权的事一律不做。**只做 CPU**。不碰 GPU、不开机、不 SSH 主机、
不调用 provider、不训练、不评测、不 commit、不 push。**不要 launch。**

交付后写 `phase6/handoff/p5_t4_w13_e3_receipt_report.md`，把字段对照表、
sha、测试结果、未决问题写清楚。报告末尾必须有一行
`REPORT_PATH: <绝对路径>` 和一行 `STATUS: PASS|FAIL`。

工作目录就是本 worktree：
`/Users/sunxichen/Projects/agentic-gov-wt-p5-t4-w13-e3`
分支 `p5-t4-w13-e3` @ `a4c4f64a6028f0a8ec841a6fc20590b10350c89a`。
不要切回主 worktree，不要改主分支。

## 0. 一句话任务

照 E2 **抄一份 E3**：

1. 新模块 `phase6/plan030_p5_t4_phase_e3.py`：exact manifest = schedule **201–300**，
   ART lifetime `TRAIN_STEPS=300`，resume ART **0200**。
2. 新 launcher `phase6/cuda-packets/P5-T4-GRPO/launch_p5_t4_phase_e3.sh`。
3. 把 `t4_phase_e3` **加性**接到 `train_grpo.py` / `minloop_launcher.py` /
   `preflight.py` / `sync_and_preflight.sh`。
4. 单测 `tests/unit/test_plan030_p5_t4_phase_e3.py`（照 E2 测）。
5. **未签字** E3 continuation receipt：只授权 steps **201–300**。
   `execution_authorized` 必须是 **false**。任何人拿到这个文件都不能开机/开训。

**不要**改 look / R3 / R4 / membership / contract / 已签字收据 / task board。
**不要**把 300 look 写进训练收据自动发射。

## 1. 项目背景（最小集）

中文电子政务（公积金）agentic RL。Plan 030 Stage P5。T4 长程 GRPO。
起点 = pre-RL SFT ckpt720。Reward = v3 terminal-gated。判定 = JRA hybrid +
`deepseek-v4-flash`。Holdout 在 T4 **禁止**。正式科学结论只在 T5/T6。

已完成：

- E1（1–100）+ step-100 look `PASS_VERIFY`
- E2（101–200）同一 ART run + step-200 look `PASS_VERIFY`
- R2 @200 干净；futility@200 适用且未触发
- R3 PASS、R4 PASS（owner 豁免 LLM 双审 + 事后面板；数字门未触发）

0200 仍 `PROMOTION_INELIGIBLE`（HV/format any-of-8）。look 上
`r3_r4_jra_clean=false`（T5 选择器三位一体位，且本轮未重验 JRA）。
这两项 **只挡 T5，不挡 E3**。E2 收据钉死 `steps_201_plus=false`，所以
E3 必须是 **新收据**。

你这一步是 **CPU 起草**。签字、开机、训 201–300 不在本 brief。

## 2. 上游事实（已核实，照抄进代码常量 / receipt 绑定；不要发明第二种）

### 身份

| 项 | 值 |
|---|---|
| 当前 HEAD（implementation_base_commit） | `a4c4f64a6028f0a8ec841a6fc20590b10350c89a` |
| 分支 | `sunxichen/phase6-rl-exp`（你的 worktree 分支是 `p5-t4-w13-e3`，receipt 里记 **实现基线 commit**，不要把 worktree 分支写成科学身份） |
| E1/E2 run root | `/root/autodl-tmp/agentic-gov-runs/p5-t4/2e3d16996f38-20260812T161331Z` |
| ART 模型名 | `agent-grpo-p5t4e1-2e3d16996f38-20260812T161331Z` |
| E1 收据 | `2e3d16996f383831917f49fd863ddf5ccb122922a4b76413e009afd3999a5836` |
| E2 收据 file sha | `2e69e8f97682400304d43c92e12354e04f5d49f1a41f13ecaa21324387362179` |
| ART 0200 adapter tree | `72847ff14ddae9f2b9c4fc006f63b7598e246095aefb6385dd6553dc5b0d9406` |
| ART 0200 path | 同上 run 的 `.art/.../checkpoints/0200`（见 lineage `source_adapter_path`） |
| base ckpt720 tree | `259e038adfd4cf0044e0285813421f84e0589370fe2c3ee7e435daf5cb09da14` |
| 0200 dense（**eval 导数 only**） | `01b5308febadbdf418c14dbd8301d0381a23de2c45867559ac4cee580f2249c7` |
| membership tasks sha | `8fbc21c18950396934cf918f11240436d171601b36d856e2bda2ee09c3191825` |
| reward binding | `sr5-final-prepared-pool-k8-v3-r1` |
| reward config sha | `5482babb477eec3a03f5a97884bb1c49fed555a42bc195269ece0bfc9669aba9` |
| look freeze id | `p5-t4-e1-step100-devlook-v1` |
| look freeze self sha | `59c08f963d2f7c7c528a67a99346e67f9d1c139b6a869c546388067b3d70d7f8` |
| 200 look file sha | `b6444e725fedc4c7eb6560a85a61de5d8d51a06018d462f0bdc379468ef3c0f5` |
| 200 analysis sha | `32e6d467488e8f60f1d5011873e0ad0dbebfa093bf61543c7fc234a6262836b0` |
| 0200 lineage file sha | `e4856303924acff8eada221d6fcf6ef0c03ab295efc812e254f7e774d2941e75` |
| R3 result sha | `9775ddfed1898e839d17c2f4d91d39bc023838abe8ab95f382fd519089b39f7b` |
| R4 result sha | `b926c4e66fb4bf14edd36afe853c30d7ea0f42cb5ab17a104575d0de43dcd899` |
| disposition file sha | `56b1064a16b5e8992816f90fc95ec41b969aec5b1b649f1fb139b5faac63f8d9` |
| packet_id | `plan030_p5_t4_gpu_e_request_packet_v1` |
| packet_self_sha256 | `ec9342e485de839747be7730ca048f3d3395dda6b2efeca2f64097809aef9e70` |
| packet file sha | `f6122fde234c6d2ba227466588829bd3f3fdb831ed396bafb9a379814e129ffb` |
| contract self sha | `a3343a6d2da7854e285c0b75664c87ed7eaa65fdaa645459b69599ae560b0fd7` |
| schedule sha（E1/E2/E3 同一份） | `4a333760b28f860d6167354f490e97f231230ee16016d498786b41d707aec849` |

lineage 已标 `derivative_only=true`、`not_a_trained_checkpoint=true`。
**禁止从 dense `01b5308f` 续训。**

### 200 look 科学状态（描述性；写进 receipt 的 look_binding，不当 T5）

来自 `phase6/artifacts/plan030_p5_t4_look_step200_live/analysis/analysis.json`：

- p_baseline / p_candidate / Δ = 0.5616666666666666 / 0.80375 / **0.24208333333333334**
- U95 = 0.28038827095103575；U99 = 0.2981565071466125
- 终局 Δ：Escalate +0.0475；Finish +0.11125；FWR +0.5675
- R2：无红；consecutive 全 0；`hard_pause=false`
- Futility：`applies=true`，`fires=false`（U95 远大于 0；Escalate/FWR 点估计为正）
- 0200：`PROMOTION_INELIGIBLE`（`dev_hv_ineligible` + `dev_format_ineligible`）
  - HV L99 = 0.09634551495016612（>1%）；format L99 = 0.09476312672720094（>5%）
- `r3_r4_jra_clean` on look = **false**（不要改 look 文件）
- `atomic_hash_bound=true`

R3（`r3_result.json`）：ckpt720 13/96 vs 0200 9/96；Δ −4.1667pp；p=0.881；
diff_fail=false；abs_fail=false；`disposition=PASS`。

R4（`r4_result.json`）：开场泄漏 0；叠加后 RPCR 9 vs 3、指令 0 vs 1、人设 0 vs 1、
终止 0 vs 0；配对门不触发；`disposition=PASS`。

看完 200 的结果后 **没有**改冻结阈值。receipt 必须显式写
`gates_unchanged_after_look200=true`。

**不要**把 R3/R4 PASS 写成 look 上 `r3_r4_jra_clean=true`。那是 T5 选择器位，
需要 JRA 重验 + 显式修订 200 look 哈希。本 brief 不授权那件事。

### 训练续跑（硬约束）

- Resume **ART 0200 训练状态**（权重 + optimizer + LR + RNG + sampler/ledger）。
- **禁止**从 merge dense 接着 GRPO。dense 只是 look 用的 eval 导数。
- 同一 run root `2e3d16996f38-20260812T161331Z`。不要新开 ART run。
- Train python = ART `.venv`；look python = `vllm_runtime/.venv`。二者不同。
- 拓扑：ART dedicated，2×4090（GPU0 trainer+sim，GPU1 agent，
  `ART_ROLLOUT_WEIGHTS_MODE=merged`，NLI CPU）。
- `HANG_DUMP_SECS=0`（Owner 决定 #4；E3+ 训练默认。禁止默默改回 600）。
- 到 **300 强制停**。不要自动发 300 look。
- R3/R4 下一冻结到期点是 **400**，不是 300。E3 收据不要把 R3/R4@300 写成义务。

### Fuse（必须写成授权语义，不是偷偷继承）

沿用 E2 已授权的 env：

- `PHASE6_FUSE_QUALITY_CONSECUTIVE_STEPS=1000000`
- `PHASE6_FUSE_PROBE_ENABLED=1`（exact-manifest val 空 → probe skip）
- 合同口径：consecutive A-class = probe-escalation，**不是** direct kill
  （`A_CLASS_QUALITY_CONTRACT.consecutive_train_breach`）

E3 receipt 必须 **点名** 这组 fuse 语义被再次授权。不要只写“沿用 E2 env”。

### 循环映射（必须测）

ART 用 `natural_cyclic_select(scenarios, step=ART_step, groups_per_step=8)`。
E3 的 800-row manifest = schedule steps **201–300**。

- ART step **200** → manifest 前 8 行 = schedule 201
- ART step **299** → manifest 后 8 行 = schedule 300
- ART step 199 会 wrap 到这份 800-list 末尾；E3 从不从那里开。

对照 E2 测试 `test_load_scenarios_cyclic_art_step100_is_schedule_101`。

绝对 LR：T4 cosine 钉在绝对 schedule 1..500，不是本地 100-step 窗。
E3 ART step 200 应对绝对 step 201，接近 1e-5，不是本地 cosine 的中点。
对照 E2 `test_absolute_lr_art_step100_not_local_cosine`。

### 预算

| 行 | 数量 |
|---|---|
| E3 train rollouts | 100 steps × 8 groups × K8 = **6400** |
| Replacement reserve | T4 总池 **1600**（`DAPO_CONTRACT` / packet `train_shape`）。E3 只能花 E1+E2 剩下的。`e3_draw=remaining_after_e1_and_e2`。**不要编造剩余整数**——主机 exposure ledger 本机没有。写 measure-at-launch，不要 reset pool。`owner_decision=A`（与 E2 相同：shared_full_t4_pool） |
| step-300 look | **4800** ep（300-dev × K8 × 2 臂；同一 freeze / 同一 seed 表）。**义务，但不由本训练收据发射** |
| R3/R4 @ 300 | **不是**本波义务。下一到期 = 400 |
| T5 / holdout | 0；`HOLDOUT_ACCESS_IN_T4=false` |

墙钟：不要编 train 小时。写 Rule 5（smoke 投影装不下则拒跑）。look 是另窗。
调停 ceiling 可照 E2 train-window 抄（live calls 10000 / RMB 10），并注明
look@300 另算。

## 3. 权威文件（先读再写）

必须读：

- `phase6/plan030_p5_t4_phase_e2.py`（整文件抄结构）
- `phase6/cuda-packets/P5-T4-GRPO/launch_p5_t4_phase_e2.sh`（整文件抄结构）
- `tests/unit/test_plan030_p5_t4_phase_e2.py`
- `phase6/art/train_grpo.py` 约 444–530 行（mode 白名单 + E2 loader）和 937 行（绝对 LR）
- `phase6/art/minloop_launcher.py` 约 141–198、630、644（E2 gate / stream1 豁免）
- `phase6/plan030_p5_t4_preflight.py` 约 106、135（executed module 列表）
- `phase6/cuda-packets/P5-T4-GRPO/sync_and_preflight.sh`（`remote_phase_e2` + case 分支）
- `phase6/artifacts/plan030_p5_t4_packet_evidence/owner_phase_e2_wave_receipt.json`（已签 E2；schema 模板）
- `phase6/artifacts/plan030_p5_t4_packet_evidence/owner_phase_e2_wave_receipt.DRAFT.json`（未签稿模板）
- `phase6/handoff/p5_t4_handoff_e2_r3r4_complete_to_e3_20260815.md`
- `phase6/handoff/p5_t4_r3r4_step200_disposition_20260815.md`
- `research-proposal/expert-consult-p5-t4-step200-next-sol-20260815.md` §Q3 收据十条
- `docs/orchestrator-workflow-rules-gpu-rounds.md` Rule 2 / 3 / 4 / 5 / 14

不要重写 E2。加性接入：每个 mode 集合把 `"t4_phase_e2"` 扩成也含 `"t4_phase_e3"`，
并加一个与 E2 平行的 `elif mode == "t4_phase_e3"` 分支。

## 4. 代码必须长什么样

### 4.1 `phase6/plan030_p5_t4_phase_e3.py`

从 E2 复制后改这些，其余保持同构：

| 常量 | E3 值 |
|---|---|
| FIRST/LAST | 201 / 300 |
| WAVE_STEPS | 100 |
| ART_TRAIN_STEPS | **300**（lifetime cap；resume from 0200） |
| TOTAL_GROUPS / ROLLOUTS | 800 / 6400 |
| FREEZE_ID | `p5-t4-phase-e3-manifest-v1` |
| EXACT_MANIFEST_MODE | `t4_phase_e3` |
| V3 token | `p5-t4-phase-e3-wave-steps-201-300-v1` |
| MANIFEST / META 文件名 | `phase_e3_exact_manifest.jsonl` / `phase_e3_manifest_meta.json` |
| 行字段前缀 | `phase_e3_step` / `phase_e3_slot` / `phase_e3_role` / `phase_e3_band` |
| resume_from | `ART_0200` |
| prior_phase | `E2` |
| HANG_DUMP_SECS | `"0"`（print-env 必带） |

`PHASE_E3_MANIFEST_SHA256`：先 build 一次，把得到的 sha pin 进去（与 E2 一样）。
不要留 `"0"*64` 进交付。

CLI 子命令与 E2 相同：`build-manifest` / `load-check` / `verify-gate` / `print-env`。
模块必须 CPU-only，never touch CUDA。

### 4.2 `launch_p5_t4_phase_e3.sh`

照 E2 launcher 抄。改：

- 注释 / usage / lease_id / env 名：`PLAN030_P5_T4_PHASE_E3_EXECUTE`
- 收据校验：`phase_E3` 或 `phase_E3_wave_steps_201_300`；`steps_201_300`；
  `training=true`；`t5_holdout=false`；`holdout_access=false`；
  `train_from_dense_merge` 不是 true；`steps_301_plus` / `phase_E3_and_beyond` 不是 true
- resume-gate：最新 numeric ckpt 必须在 **[200, 300)**。`<200` 拒；`>=300` 拒（E3 已完成）
- manifest 写到 `$RUN_ROOT/preflight/e3/`
- `print-env` 来自 `phase6.plan030_p5_t4_phase_e3`
- `OUTPUT_PATH="$RUN_DIR/summary.e3.json"`（若存在 `summary.json` 且没有 `summary.e2.json`，
  先按 E2 逻辑保护，不要覆盖 E1/E2 summary）
- 源完 env 后 **fail-closed**：`HANG_DUMP_SECS` 必须是 `0`
- NLI / `.env` 候选路径保留 E2 列表，并加上
  `/root/autodl-tmp/agentic-gov-p5t4-source-8522d86e29fe`（W11 树；E3 真正发射时会换新 source，
  但 launcher 种子路径可以多一个候选）
- PATH 必须带 `vllm_runtime/.venv/bin`（缺 `ninja` 已踩过）
- **不要**从这份脚本 launch look
- dry-run 不得要求 GPU 空闲之外的训练副作用；`--execute-train` 仍走
  `scripts/phase6_full_grpo.sh`（本 brief 不会真正执行它）

### 4.3 接线（最小加性）

`train_grpo.py`：

- stream1 豁免集合加入 `t4_phase_e3`
- 在 `t4_phase_e2` 分支后加 `t4_phase_e3`：load `load_t4_phase_e3_scenarios`，
  要求 `train_steps=PHASE_E3_ART_TRAIN_STEPS`（300）、groups=8、K=8
- `_absolute_step_lr` 的 mode 集合加入 `t4_phase_e3`

`minloop_launcher.py`：

- `_assert_v3_runtime_gate` 加 `t4_phase_e3` 分支（对照 E2）
- stream1 豁免 / schedule 必需集合加入 `t4_phase_e3`
- 授权 log 的 mode 集合加入 `t4_phase_e3`

`plan030_p5_t4_preflight.py`：

- executed module 列表加入 `phase6/plan030_p5_t4_phase_e3.py` 和
  `phase6/cuda-packets/P5-T4-GRPO/launch_p5_t4_phase_e3.sh`

`sync_and_preflight.sh`：

- 加 `remote_phase_e3`（抄 `remote_phase_e2`）
- usage / case：`--remote-phase-e3-preflight` / `--remote-phase-e3-launch`
- execute 需要 `PLAN030_P5_T4_PHASE_E3_EXECUTE=1`
- 本 brief **禁止你真的跑这些 remote 命令**（会 SSH）。只写代码。

### 4.4 测试

新文件 `tests/unit/test_plan030_p5_t4_phase_e3.py`，覆盖至少：

1. manifest shape：201–300、art_train_steps=300、800 groups、6400 rollouts、sha pin
2. 两次 build 字节/sha 确定
3. cyclic：ART 200 → 前 8；ART 299 → 后 8
4. gate PASS with full env；拒 E2 token
5. minloop `_assert_v3_runtime_gate` 接受 E3 surface
6. 绝对 LR：ART step 200 不是本地 cosine 中点
7. env pins：`TRAIN_STEPS=300`、`EXACT_MANIFEST_MODE=t4_phase_e3`、
   `HANG_DUMP_SECS=0`、fuse consecutive=1000000、DEDICATED=1、merged

跑：

```
env -u PYTHONPATH uv run pytest tests/unit/test_plan030_p5_t4_phase_e3.py tests/unit/test_plan030_p5_t4_phase_e2.py -q
```

E2 测试必须仍绿。不要改 E2 测试来迁就 E3。

本机 mypy-gate(wandb) 是已知红，与你无关。你新增 `.py` 自己
`ruff check` + `mypy --strict` 要过。

## 5. 未签字收据

路径：
`phase6/artifacts/plan030_p5_t4_packet_evidence/owner_phase_e3_wave_receipt.DRAFT.json`
+ sidecar `owner_phase_e3_wave_receipt.DRAFT.json.sha256`

schema 对照已签 E2 / E2 DRAFT。不要另发明 document_type 家族。

必须：

- `document_type`: `ORCHESTRATOR_RECORDED_OWNER_P5_T4_PHASE_E3_WAVE_RECEIPT_DRAFT`
- `status`: `DRAFT_NOT_SIGNED_EXECUTION_NOT_AUTHORIZED`
- `execution_authorized`: false
- `owner_signature`: `NOT_PRESENT_NOT_FORGED`
- `implementation_base_commit`: `a4c4f64a6028f0a8ec841a6fc20590b10350c89a`
- `phase`: `E3`
- `host.hostname`: `TO_BE_VERIFIED_AT_POWER_ON`（不要抄 E2 的旧 hostname；重启会变）
- `host.ssh_alias`: `autodl_digitalcnzz`
- `executed_module_digests`: `PENDING_ORCHESTRATOR_MANIFEST_AT_SIGNING`（不要假装冻了发射清单）

`authorization_boundaries` 必须显式 boolean：

| 键 | 值 |
|---|---|
| phase_E3 / steps_201_300 / phase_E3_wave_steps_201_300 | true |
| phase_E3_and_beyond / steps_301_plus | false |
| training | true（仅 201–300） |
| cuda | true（仅签字后；草稿里注明 DRAFT 不可执行） |
| t5_holdout | false |
| holdout_access | false |
| train_from_dense_merge | false |
| promote_0200_to_t5 | false |
| change_frozen_gates_after_look200 | false |
| look_step300 | true（E3 窗内义务，**不是**本脚本发射） |
| r3_r4_at_300 | **false**（下一到期 400） |
| r3_r4_at_400 | true（义务属于更后面的波，本收据不授权执行） |
| futility_at_300 | true（300 look 时再评；缺 look = 未评，不是 pass） |
| write_r3_r4_jra_clean_true_without_jra_reattest | false |
| ckpt_0059_0060_main_look | false |

另写 `phase_E3_episodes=6400`、`phase_E3_train_steps=100`、groups=8、k=8、
`art_dedicated_topology=true`、`art_rollout_weights_mode="merged"`、
`provider_generation=false`、`probe_episodes_beyond_6400=false`、
`hang_dump_secs=0`。

`not_authorized` 至少列：T5、holdout、301+、从 dense 训、改门、把 0200 当 T5 候选、
在本草稿下 launch、自动发 300 look、把 `r3_r4_jra_clean` 写成 true、commit/push、
换 reward/judge/sim、改阈值/面板/种子、新任务生成。

`look_binding` 绑定 200 look 数字（§2）+ R3/R4 disposition PASS +
`r3_r4_jra_clean=false` + `this_is_descriptive_not_t5_verdict=true`。

`training_continuation_constraints`：resume ART 0200；forbid dense；同一 run root。

`ops_sop.stop_at_300`：停训；**不要**自动开 look。

`topology.train_e3` = ART dedicated（同 E2 train）。
`topology.look_300` 可记录「与 200 相同的 T3b 双 worker」，但注明
**不由本收据发射**。

Expert sources 至少列：

- `research-proposal/expert-consult-p5-t4-step200-next-sol-20260815.md`
- `phase6/handoff/p5_t4_r3r4_step200_disposition_20260815.md`
- `phase6/handoff/p5_t4_handoff_e2_r3r4_complete_to_e3_20260815.md`

Sol Q3 十条必须能在 receipt 里找到对应绑定（scope / resume identity /
prior evidence hashes / carried R2+futility+ineligible / R3R4 disposition /
unchanged pins / HANG_DUMP_SECS=0 / budgets / stop-at-300 / prohibitions）。

## 6. 允许写 / 禁止写

**允许写：**

- `phase6/plan030_p5_t4_phase_e3.py`（新）
- `phase6/cuda-packets/P5-T4-GRPO/launch_p5_t4_phase_e3.sh`（新）
- `tests/unit/test_plan030_p5_t4_phase_e3.py`（新）
- `phase6/art/train_grpo.py`（只加 `t4_phase_e3` 白名单/分支）
- `phase6/art/minloop_launcher.py`（只加 `t4_phase_e3` 白名单/分支）
- `phase6/plan030_p5_t4_preflight.py`（只加两个路径）
- `phase6/cuda-packets/P5-T4-GRPO/sync_and_preflight.sh`（只加 e3 remote 分支）
- `phase6/artifacts/plan030_p5_t4_packet_evidence/owner_phase_e3_wave_receipt.DRAFT.json`
- `phase6/artifacts/plan030_p5_t4_packet_evidence/owner_phase_e3_wave_receipt.DRAFT.json.sha256`
- `phase6/handoff/p5_t4_w13_e3_receipt_report.md`
- 本 brief 已在 worktree，不要改它

**禁止写：**

- 已有 E1/E2/look 收据（不要改历史授权）
- look 产物、R3/R4 产物、lineage、membership、contract、schedule、task board
- `src/agentic_gov/**`
- 改 E2/E1 测试或把 E2 token 改成也接受 E3
- 任何 commit / push / SSH / CUDA / provider

## 7. 验收

1. 上列新文件存在；接线是加性的，E2 行为不变。
2. E3 测试绿；E2 测试仍绿。
3. `print-env` 含 `TRAIN_STEPS=300` 和 `HANG_DUMP_SECS=0`。
4. DRAFT JSON 合法；`execution_authorized` 不是 true。
5. 授权边界逐项存在且方向正确。
6. 绑定表 sha 你自己 `shasum -a 256` 核对过，写进报告。
7. 报告有字段对照表 + 测试命令/输出摘要 + `NEEDS_ORCHESTRATOR` 清单。
8. launcher 收据校验会拒绝：E2 已签收据、`execution_authorized=false` 草稿、
   `steps_301_plus=true`、`train_from_dense_merge=true`。
   （可用临时 JSON fixture 在报告里演示；不要改已签文件。）

## 8. 红线

- 不签字、不伪造 `owner_signature`。
- 不开机、不 SSH、不训练、不评测、不碰 holdout。
- 不改冻结阈值，不把 +24.2pp 写成 T5 / D-P5-2。
- 不写 `r3_r4_jra_clean=true`。
- 不把 0200 dense 当续训权重。
- 复杂卡住就停，写 `NEEDS_ORCHESTRATOR`，不要发明科学数字。
- **不要 commit。**

## 9. 完成后

1. 写完整报告（不要只在聊天里摘要）。
2. 报告末尾：
   `REPORT_PATH: /Users/sunxichen/Projects/agentic-gov-wt-p5-t4-w13-e3/phase6/handoff/p5_t4_w13_e3_receipt_report.md`
   `STATUS: PASS` 或 `STATUS: FAIL`
3. 用一两段话说完：改了哪些文件、manifest sha、receipt 草稿 sha、测试结果。
4. 停。等 orchestrator 验收。
