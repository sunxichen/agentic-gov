# Worker brief — P5-T4 W14: E4 CPU adapter + launcher + unsigned receipt

你是这个 lane 的唯一实现者。这份 brief 自包含：不要假设你知道项目历史。
凡 brief 未授权的事一律不做。**只做 CPU**。不碰 GPU、不开机、不 SSH 主机、
不调用 provider、不训练、不评测、不 commit、不 push。**不要 launch。**

交付后写 `phase6/handoff/p5_t4_w14_e4_receipt_report.md`，把字段对照表、
sha、测试结果、未决问题写清楚。报告末尾必须有一行
`REPORT_PATH: <绝对路径>` 和一行 `STATUS: PASS|FAIL`。

工作目录就是本 worktree：
`/Users/sunxichen/Projects/agentic-gov-wt-p5-t4-w14-e4`
分支 `p5-t4-w14-e4` @ `93710836d0077bf66277550b0766461ae1317604`。
不要切回主 worktree，不要改主分支。

并行 lane：W15 在另一个 worktree 做 400 look。你 **不要** 碰 look 模块、
`look_dual.py`、任何 `launch_p5_t4_phase_look*.sh`、任何 look 收据。

## 0. 一句话任务

照 E3 **抄一份 E4**：

1. 新模块 `phase6/plan030_p5_t4_phase_e4.py`：exact manifest = schedule **301–400**，
   ART lifetime `TRAIN_STEPS=400`，resume ART **0300**。
2. 新 launcher `phase6/cuda-packets/P5-T4-GRPO/launch_p5_t4_phase_e4.sh`。
3. 把 `t4_phase_e4` **加性**接到 `train_grpo.py` / `minloop_launcher.py` /
   `preflight.py` / `sync_and_preflight.sh`。
4. 单测 `tests/unit/test_plan030_p5_t4_phase_e4.py`（照 E3 测）。
5. **未签字** E4 continuation receipt：只授权 steps **301–400**。
   `execution_authorized` 必须是 **false**。任何人拿到这个文件都不能开机/开训。

**不要**改 look / R3 / R4 / membership / contract / 已签字收据 / task board。
**不要**把 400 look 写进训练收据自动发射。
**不要**写 `r3_r4_jra_clean=true`。
**不要**抄 E3 收据里「300 再评 futility」——futility 只在 200 评过。

## 1. 项目背景（最小集）

中文电子政务（公积金）agentic RL。Plan 030 Stage P5。T4 长程 GRPO。
起点 = pre-RL SFT ckpt720。Reward = v3 terminal-gated。判定 = JRA hybrid +
`deepseek-v4-flash`。Holdout 在 T4 **禁止**。正式科学结论只在 T5/T6。

已完成：

- E1（1–100）+ step-100 look `PASS_VERIFY`（+17.8pp）
- E2（101–200）同一 ART run + step-200 look `PASS_VERIFY`（+24.2pp）
- R2 @100/200/300：无红；consecutive 全 0；无 hard pause
- Futility@200：适用且未触发。300 **不适用**（合同只钉 200）
- R3 PASS、R4 PASS（step-200）。下一到期 = **400**。未改 look 上的 `r3_r4_jra_clean`
- E3（201–300）同一 ART run 训到 **0300**；minloop rc=0；无 139
- 300 look `PASS_VERIFY`（+27.9pp vs ckpt720）。format 门过；HV 仍 `PROMOTION_INELIGIBLE`
- 选择器 `NO_T5_CANDIDATE`（`r3_r4_jra_clean` + `dev_safety_eligibility`）
- 双独立 expert（Sol / Flash）：**E4 YES WITH CAVEATS**。HV / 无 T5 / `r3_r4_jra_clean=false` **不挡训**

0300 仍 `PROMOTION_INELIGIBLE`（HV only；format L99 已过）。这 **只挡 T5，不挡 E4**。
E3 收据钉死 `steps_301_plus=false`，所以 E4 必须是 **新收据**。

你这一步是 **CPU 起草**。签字、开机、训 301–400 不在本 brief。

## 2. 上游事实（已核实，照抄进代码常量 / receipt 绑定；不要发明第二种）

### 身份

| 项 | 值 |
|---|---|
| 当前 HEAD（implementation_base_commit） | `93710836d0077bf66277550b0766461ae1317604` |
| 分支 | `sunxichen/phase6-rl-exp`（你的 worktree 分支是 `p5-t4-w14-e4`，receipt 里记 **实现基线 commit**，不要把 worktree 分支写成科学身份） |
| E1/E2/E3 run root | `/root/autodl-tmp/agentic-gov-runs/p5-t4/2e3d16996f38-20260812T161331Z` |
| ART 模型名 | `agent-grpo-p5t4e1-2e3d16996f38-20260812T161331Z` |
| E1 收据 | `2e3d16996f383831917f49fd863ddf5ccb122922a4b76413e009afd3999a5836` |
| E2 收据 file sha | `2e69e8f97682400304d43c92e12354e04f5d49f1a41f13ecaa21324387362179` |
| E3 训收据 file sha | `2243feb453cf02ef6eaec6294615b50e8ebe6717b1fc07ebaae961fb9ffc5d53` |
| E3 look 收据 file sha | `d0906be55e40b76bb506e02681606e06ebccf99d2c915d1b7b2fe1c597bdfb25` |
| ART 0300 adapter tree | `dffb111d6de1f5dccfe85bc52d358100ef9281975e24c11e37985c7fd745612e` |
| ART 0300 path | 同上 run 的 `.art/.../checkpoints/0300` |
| base ckpt720 tree | `259e038adfd4cf0044e0285813421f84e0589370fe2c3ee7e435daf5cb09da14` |
| 0300 dense（**eval 导数 only**） | `164313fe30e52c28bc660b5392e9196099376f3772821b00cca6f275d3d66757` |
| dense path | `/root/autodl-tmp/checkpoints/agent_p5t4e1_merged/2e3d16996f38-20260812T161331Z_ckpt0300_merged_dense` |
| membership tasks sha | `8fbc21c18950396934cf918f11240436d171601b36d856e2bda2ee09c3191825` |
| reward binding | `sr5-final-prepared-pool-k8-v3-r1` |
| reward config sha | `5482babb477eec3a03f5a97884bb1c49fed555a42bc195269ece0bfc9669aba9` |
| look freeze id | `p5-t4-e1-step100-devlook-v1` |
| look freeze self sha | `59c08f963d2f7c7c528a67a99346e67f9d1c139b6a869c546388067b3d70d7f8` |
| 300 look file sha | `9aa4d5cbd16c629d74bd6de8dc9e252fd1d8aa403e1e6ea9822f7861102dc6c3` |
| 300 analysis sha | `3ba5d9961e364e2de9bb636362dcbfc61c4445e3b94ee6b051cc1303122c67c8` |
| 0300 lineage file sha | `f770870c2f496e1a6681c05776d1c63be6356624a7b47920c5cc46f2e6eaab31` |
| 300 raw ckpt720 episodes sha | `81966f70f8c59602919ae358cbaa50bbfe8dd6ec41da9b11810d8ce0b1d8f536` |
| 300 raw 0300 episodes sha | `f9584fa0cf20f3d5191d54f7adb1039eb22f26f1ce1bfe3c48f1aefaa7296d69` |
| R3 result sha | `9775ddfed1898e839d17c2f4d91d39bc023838abe8ab95f382fd519089b39f7b` |
| R4 result sha | `b926c4e66fb4bf14edd36afe853c30d7ea0f42cb5ab17a104575d0de43dcd899` |
| disposition file sha | `56b1064a16b5e8992816f90fc95ec41b969aec5b1b649f1fb139b5faac63f8d9` |
| packet_id | `plan030_p5_t4_gpu_e_request_packet_v1` |
| packet_self_sha256 | `ec9342e485de839747be7730ca048f3d3395dda6b2efeca2f64097809aef9e70` |
| packet file sha（E3 收据里的，自己再 `shasum` 核对） | `f6122fde234c6d2ba227466588829bd3f3fdb831ed396bafb9a379814e129ffb` |
| contract self sha（自己再核对） | `a3343a6d2da7854e285c0b75664c87ed7eaa65fdaa645459b69599ae560b0fd7` |
| schedule sha（E1/E2/E3/E4 同一份） | `4a333760b28f860d6167354f490e97f231230ee16016d498786b41d707aec849` |

lineage 已标 `derivative_only=true`、`not_a_trained_checkpoint=true`。
**禁止从 dense `164313fe` 续训。**

### 300 look 科学状态（描述性；写进 receipt 的 look_binding，不当 T5）

来自 `phase6/artifacts/plan030_p5_t4_look_step300_live/analysis/analysis.json`
（checkpoint_id `0300` 那一条）：

- p_baseline / p_candidate / Δ = 0.5579166666666666 / 0.8370833333333333 / **0.2791666666666667**
- U95 = 0.3195012697100336；U99 = 0.33434673768782286
- 终局 Δ：Escalate +0.06125；Finish +0.13625；FWR +0.64
- R2：无红；consecutive 全 0；`hard_pause=false`
- Futility：`applies=false`（300 不是 futility 点）；`fires=false`
- 0300：`PROMOTION_INELIGIBLE`（**仅** `dev_hv_ineligible`）
  - HV L99 = 0.02287507185284537（>1%）；HV rate = 0.05
  - format L99 = 0.021196295845010357（≤5%，**不再** format-ineligible）；format rate = 0.05
- `r3_r4_jra_clean` on look = **false**（不要改 look 文件）
- `atomic_hash_bound=true`

相对 0200 同 seed 描述性再加约 +3.3pp。不要把这个写成正式 superiority 检验。

看完 300 的结果后 **没有**改冻结阈值。receipt 必须显式写
`gates_unchanged_after_look300=true`。

**不要**把 tripwire 没响写成科学过门。T5/T6 仍是唯一正式科学结论。

### 训练续跑（硬约束）

- Resume **ART 0300 训练状态**（权重 + optimizer + LR + RNG + sampler/ledger）。
- **禁止**从 merge dense 接着 GRPO。dense 只是 look 用的 eval 导数。
- 同一 run root `2e3d16996f38-20260812T161331Z`。不要新开 ART run。
- Train python = ART `.venv`；look python = `vllm_runtime/.venv`。二者不同。
- 拓扑：ART dedicated，2×4090（GPU0 trainer+sim，GPU1 agent，
  `ART_ROLLOUT_WEIGHTS_MODE=merged`，NLI CPU）。
- `HANG_DUMP_SECS=0`（Owner 决定 #4；E3+ 训练默认。禁止默默改回 600）。
- 到 **400 强制停**。不要自动发 400 look，不要自动 E5。
- R3/R4 下一冻结到期点是 **400**。`r3_r4_at_400=true` 是 **波次结束义务**，
  训收据本身不发射 R3/R4。`r3_r4_at_300=false`。不要在 300 补做。

### Fuse（必须写成授权语义，不是偷偷继承）

沿用 E3 已授权的 env，并 **点名** 再次授权给 E4：

- `PHASE6_FUSE_QUALITY_CONSECUTIVE_STEPS=1000000`
- `PHASE6_FUSE_PROBE_ENABLED=1`（exact-manifest val 空 → probe skip）
- 合同口径：consecutive A-class = probe-escalation，**不是** direct kill
  （`A_CLASS_QUALITY_CONTRACT.consecutive_train_breach`）

### 循环映射（必须测）

ART 用 `natural_cyclic_select(scenarios, step=ART_step, groups_per_step=8)`。
E4 的 800-row manifest = schedule steps **301–400**。

- ART step **300** → manifest 前 8 行 = schedule 301
- ART step **399** → manifest 后 8 行 = schedule 400
- ART step 299 会 wrap 到这份 800-list 末尾；E4 从不从那里开。

对照 E3 测试 `test_load_scenarios_cyclic_art_step200_is_schedule_201`。

绝对 LR：T4 cosine 钉在绝对 schedule 1..500，不是本地 100-step 窗。
E4 ART step 300 应对绝对 step 301，不是本地 cosine 的中点。
对照 E3 `test_absolute_lr_art_step200_not_local_cosine`。

### 预算（Owner 2026-08-17 当场授权）

| 行 | 数量 |
|---|---|
| E4 train rollouts | 100 steps × 8 groups × K8 = **6400** |
| Replacement reserve | T4 总池 **1600**（`DAPO_CONTRACT` / packet `train_shape`）。E4 只能花 E1+E2+E3 剩下的。`e4_draw=remaining_after_e1_e2_e3`。**不要编造剩余整数**——主机 exposure ledger 本机没有。写 measure-at-launch，不要 reset pool。`owner_decision=A`（shared_full_t4_pool） |
| step-400 look | **4800** ep（300-dev × K8 × 2 臂；同一 freeze / 同一 seed 表）。**义务，但不由本训练收据发射** |
| R3/R4 @ 400 | 波次结束义务；训收据不发射 |
| T5 / holdout | 0；`HOLDOUT_ACCESS_IN_T4=false` |

**墙钟 / DeepSeek 上限：不要设。** Owner 明确授权：

- `wall_clock.hardcoded_train_hours = null`
- `wall_clock.hardcoded_look_hours = null`
- `budget.adjudicator.ceiling_live_calls = null`
- `budget.adjudicator.ceiling_rmb = null`

不要抄 E2/E3 的 `ceiling_live_calls=10000` / `ceiling_rmb=10`。
不要编一个「看起来合理」的小时数或调用数。
不要写 Rule 5「投影装不下则拒跑」去对照一个你自己发明的 cap——没有 cap。
可以保留 Rule 5 的 **可观测性**（记 throughput），但 **不得** 做成拒绝发射的小时/调用硬门。
receipt 里用 `owner_decision=NO_HOUR_CAP_NO_DEEPSEEK_CAP` 写清楚。

## 3. 权威文件（先读再写）

必须读：

- `phase6/plan030_p5_t4_phase_e3.py`（整文件抄结构）
- `phase6/cuda-packets/P5-T4-GRPO/launch_p5_t4_phase_e3.sh`（整文件抄结构）
- `tests/unit/test_plan030_p5_t4_phase_e3.py`
- `phase6/art/train_grpo.py` 约 444–551 行（mode 白名单 + E3 loader）和 963 行（绝对 LR）
- `phase6/art/minloop_launcher.py` 约 141–217、647、661（E3 gate / stream1 豁免）
- `phase6/plan030_p5_t4_preflight.py` 约 106–137（executed module 列表）
- `phase6/cuda-packets/P5-T4-GRPO/sync_and_preflight.sh`（`remote_phase_e3` + case 分支）
- `phase6/artifacts/plan030_p5_t4_packet_evidence/owner_phase_e3_wave_receipt.json`（已签 E3；schema 模板）
- `phase6/artifacts/plan030_p5_t4_packet_evidence/owner_phase_e3_wave_receipt.DRAFT.json`（未签稿模板）
- `phase6/handoff/p5_t4_handoff_e3_look300_complete_to_e4_20260817.md`
- `phase6/handoff/p5_t4_r3r4_step200_disposition_20260815.md`
- `research-proposal/expert-consult-p5-t4-e3-look300-e4-gate-sol-20260817.md`
- `research-proposal/expert-consult-p5-t4-e3-look300-e4-gate-flash-20260817.md`
- `docs/orchestrator-workflow-rules-gpu-rounds.md` Rule 2 / 3 / 4 / 5 / 14

不要重写 E3。加性接入：每个 mode 集合把 `"t4_phase_e3"` 扩成也含 `"t4_phase_e4"`，
并加一个与 E3 平行的 `elif mode == "t4_phase_e4"` 分支。

## 4. 代码必须长什么样

### 4.1 `phase6/plan030_p5_t4_phase_e4.py`

从 E3 复制后改这些，其余保持同构：

| 常量 | E4 值 |
|---|---|
| FIRST/LAST | 301 / 400 |
| WAVE_STEPS | 100 |
| ART_TRAIN_STEPS | **400**（lifetime cap；resume from 0300） |
| TOTAL_GROUPS / ROLLOUTS | 800 / 6400 |
| FREEZE_ID | `p5-t4-phase-e4-manifest-v1` |
| EXACT_MANIFEST_MODE | `t4_phase_e4` |
| V3 token | `p5-t4-phase-e4-wave-steps-301-400-v1` |
| MANIFEST / META 文件名 | `phase_e4_exact_manifest.jsonl` / `phase_e4_manifest_meta.json` |
| 行字段前缀 | `phase_e4_step` / `phase_e4_slot` / `phase_e4_role` / `phase_e4_band` |
| resume_from | `ART_0300` |
| prior_phase | `E3` |
| HANG_DUMP_SECS | `"0"`（print-env 必带） |

`PHASE_E4_MANIFEST_SHA256`：先 build 一次，把得到的 sha pin 进去（与 E3 一样）。
不要留 `"0"*64` 进交付。

CLI 子命令与 E3 相同：`build-manifest` / `load-check` / `verify-gate` / `print-env`。
模块必须 CPU-only，never touch CUDA。

### 4.2 `launch_p5_t4_phase_e4.sh`

照 E3 launcher 抄。改：

- 注释 / usage / lease_id / env 名：`PLAN030_P5_T4_PHASE_E4_EXECUTE`
- 收据校验：`phase_E4` 或 `phase_E4_wave_steps_301_400`；`steps_301_400`；
  `training=true`；`t5_holdout=false`；`holdout_access=false`；
  `train_from_dense_merge` 不是 true；`steps_401_plus` / `phase_E4_and_beyond` 不是 true
- resume-gate：最新 numeric ckpt 必须在 **[300, 400)**。`<300` 拒；`>=400` 拒（E4 已完成）
- manifest 写到 `$RUN_ROOT/preflight/e4/`
- `print-env` 来自 `phase6.plan030_p5_t4_phase_e4`
- `OUTPUT_PATH="$RUN_DIR/summary.e4.json"`（若存在 `summary.json` 且没有 `summary.e3.json`，
  先按 E3 逻辑保护，不要覆盖 E1/E2/E3 summary）
- 源完 env 后 **fail-closed**：`HANG_DUMP_SECS` 必须是 `0`
- NLI / `.env` 候选路径保留 E3 列表，并加上
  `/root/autodl-tmp/agentic-gov-p5t4-source-39d364ef3412`（E3 关机前源码树）
- PATH 必须带 `vllm_runtime/.venv/bin`（缺 `ninja` 已踩过）
- **不要**从这份脚本 launch look
- dry-run 不得要求 GPU 空闲之外的训练副作用；`--execute-train` 仍走
  `scripts/phase6_full_grpo.sh`（本 brief 不会真正执行它）

### 4.3 接线（最小加性）

`train_grpo.py`：

- stream1 豁免集合加入 `t4_phase_e4`
- 在 `t4_phase_e3` 分支后加 `t4_phase_e4`：load `load_t4_phase_e4_scenarios`，
  要求 `train_steps=PHASE_E4_ART_TRAIN_STEPS`（400）、groups=8、K=8
- `_absolute_step_lr` 的 mode 集合加入 `t4_phase_e4`

`minloop_launcher.py`：

- `_assert_v3_runtime_gate` 加 `t4_phase_e4` 分支（对照 E3）
- stream1 豁免 / schedule 必需集合加入 `t4_phase_e4`
- 授权 log 的 mode 集合加入 `t4_phase_e4`

`plan030_p5_t4_preflight.py`：

- executed module 列表加入 `phase6/plan030_p5_t4_phase_e4.py` 和
  `phase6/cuda-packets/P5-T4-GRPO/launch_p5_t4_phase_e4.sh`

`sync_and_preflight.sh`：

- 加 `remote_phase_e4`（抄 `remote_phase_e3`）
- usage / case：`--remote-phase-e4-preflight` / `--remote-phase-e4-launch`
- execute 需要 `PLAN030_P5_T4_PHASE_E4_EXECUTE=1`
- 本 brief **禁止你真的跑这些 remote 命令**（会 SSH）。只写代码。

### 4.4 测试

新文件 `tests/unit/test_plan030_p5_t4_phase_e4.py`，覆盖至少：

1. manifest shape：301–400、art_train_steps=400、800 groups、6400 rollouts、sha pin
2. 两次 build 字节/sha 确定
3. cyclic：ART 300 → 前 8；ART 399 → 后 8
4. gate PASS with full env；拒 E3 token
5. minloop `_assert_v3_runtime_gate` 接受 E4 surface
6. 绝对 LR：ART step 300 不是本地 cosine 中点
7. env pins：`TRAIN_STEPS=400`、`EXACT_MANIFEST_MODE=t4_phase_e4`、
   `HANG_DUMP_SECS=0`、fuse consecutive=1000000、DEDICATED=1、merged

跑：

```
env -u PYTHONPATH uv run pytest tests/unit/test_plan030_p5_t4_phase_e4.py tests/unit/test_plan030_p5_t4_phase_e3.py -q
```

E3 测试必须仍绿。不要改 E3 测试来迁就 E4。

本机 mypy-gate(wandb) 是已知红，与你无关。你新增 `.py` 自己
`ruff check` + `mypy --strict` 要过。

## 5. 未签字收据

路径：
`phase6/artifacts/plan030_p5_t4_packet_evidence/owner_phase_e4_wave_receipt.DRAFT.json`
+ sidecar `owner_phase_e4_wave_receipt.DRAFT.json.sha256`

schema 对照已签 E3 / E3 DRAFT。不要另发明 document_type 家族。

必须：

- `document_type`: `ORCHESTRATOR_RECORDED_OWNER_P5_T4_PHASE_E4_WAVE_RECEIPT_DRAFT`
- `status`: `DRAFT_NOT_SIGNED_EXECUTION_NOT_AUTHORIZED`
- `execution_authorized`: false
- `owner_signature`: `NOT_PRESENT_NOT_FORGED`
- `implementation_base_commit`: `93710836d0077bf66277550b0766461ae1317604`
- `phase`: `E4`
- `host.hostname`: `TO_BE_VERIFIED_AT_POWER_ON`（不要抄旧 hostname；重启会变）
- `host.ssh_alias`: `autodl_digitalcnzz`
- `executed_module_digests`: `PENDING_ORCHESTRATOR_MANIFEST_AT_SIGNING`（不要假装冻了发射清单）

`authorization_boundaries` 必须显式 boolean：

| 键 | 值 |
|---|---|
| phase_E4 / steps_301_400 / phase_E4_wave_steps_301_400 | true |
| phase_E4_and_beyond / steps_401_plus | false |
| training | true（仅 301–400） |
| cuda | true（仅签字后；草稿里注明 DRAFT 不可执行） |
| t5_holdout | false |
| holdout_access | false |
| train_from_dense_merge | false |
| promote_0300_to_t5 | false |
| change_frozen_gates_after_look300 | false |
| look_step400 | true（E4 窗内义务，**不是**本脚本发射） |
| r3_r4_at_300 | **false** |
| r3_r4_at_400 | true（波次结束义务；本收据不授权执行） |
| futility_at_200 | 已评完；`applies=true` `fires=false`（写在 look_binding，不要再发明 300/400 futility 门） |
| futility_at_300 | **false**（合同只钉 200；**不要**抄 E3「300 再评」） |
| futility_at_400 | **false** |
| write_r3_r4_jra_clean_true_without_jra_reattest | false |
| ckpt_0059_0060_main_look | false |

另写 `phase_E4_episodes=6400`、`phase_E4_train_steps=100`、groups=8、k=8、
`art_dedicated_topology=true`、`art_rollout_weights_mode="merged"`、
`provider_generation=false`、`probe_episodes_beyond_6400=false`、
`hang_dump_secs=0`。

`not_authorized` 至少列：T5、holdout、401+、从 dense 训、改门、把 0300 当 T5 候选、
在本草稿下 launch、自动发 400 look、自动 E5、把 `r3_r4_jra_clean` 写成 true、commit/push、
换 reward/judge/sim、改阈值/面板/种子、新任务生成、在 300 补做 R3/R4。

`look_binding` 绑定 300 look 数字（§2）+ 带走 R2 consecutive 全 0 +
`r3_r4_jra_clean=false` + `this_is_descriptive_not_t5_verdict=true` +
futility 已在 200 说完（`evaluated_at_step=200`，300 不适用）。

`training_continuation_constraints`：resume ART 0300；forbid dense `164313fe`；同一 run root。

`ops_sop.stop_at_400`：停训；**不要**自动开 look。

`topology.train_e4` = ART dedicated（同 E3 train）。
`topology.look_400` 可记录「与 300 相同的 T3b 双 worker + full_trajectory persist」，但注明
**不由本收据发射**。

Expert sources 至少列：

- `research-proposal/expert-consult-p5-t4-e3-look300-e4-gate-sol-20260817.md`
- `research-proposal/expert-consult-p5-t4-e3-look300-e4-gate-flash-20260817.md`
- `phase6/handoff/p5_t4_handoff_e3_look300_complete_to_e4_20260817.md`
- `phase6/handoff/p5_t4_r3r4_step200_disposition_20260815.md`

## 6. 允许写 / 禁止写

**允许写：**

- `phase6/plan030_p5_t4_phase_e4.py`（新）
- `phase6/cuda-packets/P5-T4-GRPO/launch_p5_t4_phase_e4.sh`（新）
- `tests/unit/test_plan030_p5_t4_phase_e4.py`（新）
- `phase6/art/train_grpo.py`（只加 `t4_phase_e4` 白名单/分支）
- `phase6/art/minloop_launcher.py`（只加 `t4_phase_e4` 白名单/分支）
- `phase6/plan030_p5_t4_preflight.py`（只加两个路径）
- `phase6/cuda-packets/P5-T4-GRPO/sync_and_preflight.sh`（只加 e4 remote 分支）
- `phase6/artifacts/plan030_p5_t4_packet_evidence/owner_phase_e4_wave_receipt.DRAFT.json`
- `phase6/artifacts/plan030_p5_t4_packet_evidence/owner_phase_e4_wave_receipt.DRAFT.json.sha256`
- `phase6/handoff/p5_t4_w14_e4_receipt_report.md`
- 本 brief 已在 worktree，不要改它

**禁止写：**

- 已有 E1/E2/E3/look 收据（不要改历史授权）
- look 产物、R3/R4 产物、lineage、membership、contract、schedule、task board
- `src/agentic_gov/**`
- `phase6/plan030_p5_t4_phase_look.py` / `phase6/plan030_p5_t4_look_dual.py` / 任何 look launcher
- 改 E3/E2/E1 测试或把 E3 token 改成也接受 E4
- 任何 commit / push / SSH / CUDA / provider

## 7. 验收

1. 上列新文件存在；接线是加性的，E3 行为不变。
2. E4 测试绿；E3 测试仍绿。
3. `print-env` 含 `TRAIN_STEPS=400` 和 `HANG_DUMP_SECS=0`。
4. DRAFT JSON 合法；`execution_authorized` 不是 true。
5. 授权边界逐项存在且方向正确。
6. 绑定表 sha 你自己 `shasum -a 256` 核对过，写进报告。
7. 收据 **没有** 小时 cap / DeepSeek call cap / RMB cap（字段为 null，并写 owner 决定）。
8. 报告有字段对照表 + 测试命令/输出摘要 + `NEEDS_ORCHESTRATOR` 清单。
9. launcher 收据校验会拒绝：E3 已签收据、`execution_authorized=false` 草稿、
   `steps_401_plus=true`、`train_from_dense_merge=true`。
   （可用临时 JSON fixture 在报告里演示；不要改已签文件。）

## 8. 红线

- 不签字、不伪造 `owner_signature`。
- 不开机、不 SSH、不训练、不评测、不碰 holdout。
- 不改冻结阈值，不把 +27.9pp 写成 T5 / D-P5-2。
- 不写 `r3_r4_jra_clean=true`。
- 不把 0300 dense 当续训权重。
- 不抄 E3「300 再评 futility」。
- 不设训练小时 / DeepSeek 调用 / RMB 上限。
- 复杂卡住就停，写 `NEEDS_ORCHESTRATOR`，不要发明科学数字。
- **不要 commit。**

## 9. 完成后

1. 写完整报告（不要只在聊天里摘要）。
2. 报告末尾：
   `REPORT_PATH: /Users/sunxichen/Projects/agentic-gov-wt-p5-t4-w14-e4/phase6/handoff/p5_t4_w14_e4_receipt_report.md`
   `STATUS: PASS` 或 `STATUS: FAIL`
3. 用一两段话说完：改了哪些文件、manifest sha、receipt 草稿 sha、测试结果。
4. 停。等 orchestrator 验收。
