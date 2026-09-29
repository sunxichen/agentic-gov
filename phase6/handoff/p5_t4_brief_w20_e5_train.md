# Worker brief — P5-T4 W20: E5 CPU adapter + launcher + unsigned receipt

你是这个 lane 的唯一实现者。这份 brief 自包含：不要假设你知道项目历史。
凡 brief 未授权的事一律不做。**只做 CPU**。不碰 GPU、不开机、不 SSH 主机、
不调用 provider、不训练、不评测、不 commit、不 push。**不要 launch。**

交付后写 `phase6/handoff/p5_t4_w20_e5_train_report.md`，把字段对照表、sha、
测试结果、未决问题写清楚。报告末尾必须有一行 `REPORT_PATH: <绝对路径>`
和一行 `STATUS: PASS|FAIL`。

工作目录就是本 worktree：
`/Users/sunxichen/Projects/agentic-gov-wt-p5-t4-w20-e5-train`
分支 `p5-t4-w20-e5-train` @ `766a1baafe8d80c0bfb7cdc122f580eb001267d3`。
不要切回主 worktree，不要改主分支。

并行 lane：W21 在另一个 worktree 做 500 look。你 **不要** 碰 look 模块、
`look_dual.py`、任何 `launch_p5_t4_phase_look*.sh`、任何 look 收据。

## 0. 一句话任务

照 E4 **抄一份 E5**：

1. 新模块 `phase6/plan030_p5_t4_phase_e5.py`：exact manifest = schedule **401–500**，
   ART lifetime `TRAIN_STEPS=500`，resume ART **0400**。
2. 新 launcher `phase6/cuda-packets/P5-T4-GRPO/launch_p5_t4_phase_e5.sh`。
3. 把 `t4_phase_e5` **加性**接到 `train_grpo.py` / `minloop_launcher.py` /
   `preflight.py` / `sync_and_preflight.sh`。
4. 单测 `tests/unit/test_plan030_p5_t4_phase_e5.py`（照 E4 测）。
5. **未签字** E5 continuation receipt：只授权 steps **401–500**。
   `execution_authorized` 必须是 **false**。任何人拿到这个文件都不能开机/开训。

**不要**改 look / R3 / R4 / membership / contract / 已签字收据 / task board。
**不要**把 500 look 或 R3/R4@500 写进训练收据自动发射（R3/R4@400 已做完；
R3/R4@500 不是合同义务，Flash/Sol 意见见 §2，**不要**发明自动发射点）。
**不要**写 `r3_r4_jra_clean=true`。
**不要**抄任何「300/400 再评 futility」——futility 只在 200 评过，已结案。
**不要**抄 E4 收据里被作废的 4800 look 收据哈希 `2ded3dbc…` 作为可发射模板。

## 1. 项目背景（最小集）

中文电子政务（公积金）agentic RL。Plan 030 Stage P5。T4 长程 GRPO。
起点 = pre-RL SFT ckpt720。Reward = v3 terminal-gated。判定 = JRA hybrid +
`deepseek-v4-flash`。Holdout 在 T4 **禁止**。正式科学结论只在 T5/T6。

已完成：

- E1（1–100）+ step-100 look `PASS_VERIFY`（+17.8pp）
- E2（101–200）同一 ART run + step-200 look `PASS_VERIFY`（+24.2pp）
- R2 @100/200/300：无红；consecutive 全 0；无 hard pause。
  最后 conforming **full-300** = 300。futility 唯一到期点 = 200，`fires=false`。
- R3 PASS、R4 PASS（step-200）：`phase6/handoff/p5_t4_r3r4_step200_disposition_20260815.md`
- R3 PASS、R4 PASS（**step-400**）：`phase6/handoff/p5_t4_r3r4_step400_disposition_20260817.md`
  （R3@400 博弈 12 vs 4，Δ −8.33pp，p=0.989，L99 0.87%，`r3_result.json` sha
  `7cb6992e…`；R4@400 开场泄漏 0，RPCR 12 vs 6，`r4_result.json` sha `a7d184bc…`）
- E3（201–300）同一 ART run 训到 **0300**；E4（301–400）resume ART 0300 训到 **0400**；
  minloop rc=0；无 139；无 0401
- 400 96-task steering look `PASS_STEERING_96`：**+26.6pp**（0.576→0.841，SE 4.6pp，
  U99 +35.3pp；Esc +2.3 / Finish +9.0 / FWR +68.4pp）；两臂 fresh 768+768，invalid=0
- `r3_r4_jra_clean` **仍 false**——三位一体 = R3 ∧ R4 ∧ **JRA**。JRA 未重验，
  look hash 未修订。翻这一位也过不了 HV 门，且**不属于本 brief**
- 选择器 `NO_T5_CANDIDATE`（`r3_r4_jra_clean` + `dev_safety_eligibility`）
- 双独立 expert（Sol / Flash）对 E5：**YES WITH CAVEATS**。
  Q6：P(E5 后停训、不开 E6) Sol 70–85% / Flash 65–80%。
  200/300/400 是 raw ledger 或 fresh 96 **steering**；正式结论只在 T5/T6

0400 仍 `PROMOTION_INELIGIBLE`（HV rate 0.0625，L99 0.0104 > 1%）。这**只挡 T5，
不挡 E5**。E4 收据钉死 `steps_401_plus=false`，所以 E5 必须是 **新收据**。

你这一步是 **CPU 起草**。签字、开机、训 401–500 不在本 brief。

## 2. 上游事实（已核实，照抄进代码常量 / receipt 绑定；不要发明第二种）

### 身份

| 项 | 值 |
|---|---|
| 当前 HEAD（implementation_base_commit） | `766a1baafe8d80c0bfb7cdc122f580eb001267d3` |
| 分支 | `sunxichen/phase6-rl-exp`（你的 worktree 分支是 `p5-t4-w20-e5-train`，receipt 里记 **实现基线 commit**，不要把 worktree 分支写成科学身份） |
| E1..E4 run root | `/root/autodl-tmp/agentic-gov-runs/p5-t4/2e3d16996f38-20260812T161331Z` |
| ART 模型名 | `agent-grpo-p5t4e1-2e3d16996f38-20260812T161331Z` |
| E1 收据 | `2e3d16996f383831917f49fd863ddf5ccb122922a4b76413e009afd3999a5836` |
| E2 收据 file sha | `2e69e8f97682400304d43c92e12354e04f5d49f1a41f13ecaa21324387362179` |
| E3 训收据 file sha | `2243feb453cf02ef6eaec6294615b50e8ebe6717b1fc07ebaae961fb9ffc5d53` |
| E3 look 收据 file sha | `d0906be55e40b76bb506e02681606e06ebccf99d2c915d1b7b2fe1c597bdfb25` |
| E4 训收据 file sha | `d7838798af86b4a5dfed48de8ec1c2821851a586db5598a5fbc946311551f56b` |
| E4 STEERING96 look 收据 file sha | `e97155ac222ae481b7920c50d9d5a44b8d3dfbee0ed343482942a50cefa116a0` |
| E4 作废 4800 look 收据 sha（**勿发射**） | `2ded3dbc5c5104ee58112822c15bf86cb83e480510139ba1ed264d366a59327d` |
| ART 0400 adapter tree sha | **`TO_BE_MEASURED_AFTER_MERGE_AT_POWER_ON`**（E4 收据从未写回；主机上现量，**不要发明**） |
| ART 0400 训练态 path | 同上 run 的 `.art/.../models/.../checkpoints/0400`（**续训必须用这个**，含 optimizer/LR/RNG/sampler/ledger） |
| 0400 LoRA 备份 | `/root/autodl-tmp/checkpoints/agent_p5t4e1_lora_backup/2e3d16996f38-20260812T161331Z_ckpt0400_lora` |
| 0400 dense（**eval 导数 only**） | `/root/autodl-tmp/checkpoints/agent_p5t4e1_merged/2e3d16996f38-20260812T161331Z_ckpt0400_merged_dense`（~7.6G，**只给 look，不能当续训权重**） |
| base ckpt720 tree | `259e038adfd4cf0044e0285813421f84e0589370fe2c3ee7e435daf5cb09da14` |
| membership tasks sha | `8fbc21c18950396934cf918f11240436d171601b36d856e2bda2ee09c3191825` |
| reward binding | `sr5-final-prepared-pool-k8-v3-r1` |
| reward config sha | `5482babb477eec3a03f5a97884bb1c49fed555a42bc195269ece0bfc9669aba9` |
| look freeze id | `p5-t4-e1-step100-devlook-v1` |
| look freeze self sha | `59c08f963d2f7c7c528a67a99346e67f9d1c139b6a869c546388067b3d70d7f8` |
| 96 面板 manifest file sha | `c48f287a3627360f6de65e7128c61c51b35e2bca954537ff93e2987d752f0083` |
| 96 面板 self sha | `ad68d81101e8c8bffb9950c0f78403bd033eff1b21cea830514c91ed7510981d` |
| 96 task-id list sha | `d05071cc79325c3b571c370833be62d21d07c0bb7545d36ef4b3580676d7a220` |
| 96 面板 seed_root | `20260609`（build_panel identity-only 12×8, family-unique 96） |
| 400 look_step400.jsonl sha | `6011523e4d126e4e5a54db3c132aae0d1036703b627e23e713dede60aeda17ce` |
| 400 analysis.json sha | `a632df73ed9e6f8ff06bebc9f85b5dc979486b583c223c4607443e56524a4c01` |
| 96-analysis sha | `b6a1414426290140336860912370ddb3cfbab4e19c3e58bd4bddce81dd2435aa` |
| R3@400 result sha | `7cb6992e819f8d1dcbd1b68dab6b3d5cef9dc62f6d68b4597a9cfe872221b90a`（前 8 位 `7cb6992e…`） |
| R4@400 result sha | `a7d184bc6de0f8cb52851fe09cd4109629c5a04dc9d429489bcd178e5b151b11`（前 8 位 `a7d184bc…`） |
| R3/R4@400 disposition | `phase6/handoff/p5_t4_r3r4_step400_disposition_20260817.md`（自行 shasum 填 receipt） |
| packet_id | `plan030_p5_t4_gpu_e_request_packet_v1` |
| E4 收据里 packet_self_sha256 | `ec9342e485de839747be7730ca048f3d3395dda6b2efeca2f64097809aef9e70` |
| E4 收据里 packet file sha | `f6122fde234c6d2ba227466588829bd3f3fdb831ed396bafb9a379814e129ffb`（自己 `shasum` 再核对） |
| E4 收据里 contract self sha | `a3343a6d2da7854e285c0b75664c87ed7eaa65fdaa645459b69599ae560b0fd7` |
| schedule sha（E1..E5 同一份） | `4a333760b28f860d6167354f490e97f231230ee16016d498786b41d707aec849` |

lineage（0300/0400 dense）已标 `derivative_only=true`、`not_a_trained_checkpoint=true`。
**禁止从 dense 续训。** MT 规则：hostname 会变，**不要因 hostname 卡流程**。

### 400 96-look 科学状态（描述性；写进 receipt 的 look_binding，不当 T5）

来自 `phase6/artifacts/plan030_p5_t4_look_96_steering_v1/analysis/analysis_96.json`
（sha `b6a14144…`；注意：**不是** `look_step400_live/analysis/analysis.json` 的 300-dev full look）：

- 96-basis 400（fresh 两臂）：p_baseline / p_candidate / Δ = 0.576 / 0.841 / **+0.266**
  （SE ≈ 0.046，U99 +0.353）
- 终局 Δ（描述）：Escalate +0.023 / Finish +0.090 / FWR +0.684
- R2：**无 red、consecutive 全 0、无 hard pause**（带走：last conforming full-300 = 300）
- Futility：**只有 200 到期**，`applies=true fires=false`；300/400/500 **不适用**
- 96 **不能**当 full-300 `PASS_VERIFY` / 不能进冻结选择器 / 不能证明无 ≤3pp 退化 /
  不能证明 cell 级非偏科（cell n=8 纯描述）。两条轨迹（full-300 100/200/300、
  96-basis 切片 100/200/300 + fresh 400/500）**禁止拼成一条科学曲线**
- `r3_r4_jra_clean=false`（不要改 look 文件，不要写 true）
- `atomic_hash_bound=true`（400）

**不要**把 tripwire 没响写成科学过门。T5/T6 仍是唯一正式科学结论。

### 训练续跑（硬约束）

- Resume **ART 0400 训练状态**（权重 + optimizer + LR + RNG + sampler/ledger）。
- **禁止**从 merge dense 接着 GRPO。dense 只是 look 用的 eval 导数。
- 同一 run root `2e3d16996f38-20260812T161331Z`。不要新开 ART run。
- Train python = ART `.venv`；look python = `vllm_runtime/.venv`。二者不同。
- 拓扑：ART dedicated，2×4090（GPU0 trainer+sim，GPU1 agent，
  `ART_ROLLOUT_WEIGHTS_MODE=merged`，NLI CPU）。
- `HANG_DUMP_SECS=0`（Owner 决定 #4；E3+ 训练默认。禁止默默改回 600）。
- 到 **500 强制停**。不要自动发 look，不要自动 E6，不要自动 T5。
- R3/R4@400 **已做完**。E5 训收据**不自动发射** R3/R4@500 / 500 look。
  R3/R4@500 不是合同义务（Flash 建议另签，Sol 不建议加强制）——本 brief 只负责
  在 receipt 里**如实记录该现状**，不发明义务。

### Fuse（必须写成授权语义，不是偷偷继承）

沿用 E3/E4 已授权的 env，并 **点名** 再次授权给 E5：

- `PHASE6_FUSE_QUALITY_CONSECUTIVE_STEPS=1000000`
- `PHASE6_FUSE_PROBE_ENABLED=1`（exact-manifest val 空 → probe skip）
- 合同口径：consecutive A-class = probe-escalation，**不是** direct kill
  （`A_CLASS_QUALITY_CONTRACT.consecutive_train_breach`）

### 循环映射（必须测）

ART 用 `natural_cyclic_select(scenarios, step=ART_step, groups_per_step=8)`。
E5 的 800-row manifest = schedule steps **401–500**。

- ART step **400** → manifest 前 8 行 = schedule 401
- ART step **499** → manifest 后 8 行 = schedule 500
- ART step 399 会 wrap 到这份 800-list 末尾；E5 从不从那里开。

对照 E4 测试 `test_load_scenarios_cyclic_art_step300_is_schedule_301`。

绝对 LR：T4 cosine 钉在绝对 schedule 1..500，不是本地 100-step 窗。
E5 ART step 400 应对绝对 step 401，不是本地 cosine 的中点。
对照 E4 `test_absolute_lr_art_step300_not_local_cosine`。

### 预算（Owner 2026-08-17 授权，与 E4 同）

| 行 | 数量 |
|---|---|
| E5 train rollouts | 100 steps × 8 groups × K8 = **6400** |
| Replacement reserve | T4 总池 **1600**（`DAPO_CONTRACT` / packet `train_shape`）。E5 只能花 E1+E2+E3+E4 剩下的。`e5_draw=remaining_after_e1_e2_e3_e4`。**不要编造剩余整数**——主机 exposure ledger 本机没有。写 measure-at-launch，不要 reset pool。`owner_decision=A`（shared_full_t4_pool） |
| step-500 look | **1536** ep（96-task × K8 × 2 臂 steering；fresh both arms）。**义务/计划，不由本训练收据发射** |
| R3/R4 @ 400 | 已做完（PASS/PASS），收据记录即可，不发射 |
| R3/R4 @ 500 | **非合同义务**；收据如实记录现状，不发射 |
| T5 / holdout | 0；`HOLDOUT_ACCESS_IN_T4=false` |

**墙钟 / DeepSeek 上限：不要设。** Owner 明确授权（E4 原话沿用）：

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

- `phase6/plan030_p5_t4_phase_e4.py`（整文件抄结构；本 brief 的目标是 E5 = E4 加 100）
- `phase6/cuda-packets/P5-T4-GRPO/launch_p5_t4_phase_e4.sh`（整文件抄结构）
- `tests/unit/test_plan030_p5_t4_phase_e4.py`（照抄并平移数字）
- `phase6/art/train_grpo.py` 约 444–582 行（mode 白名单 + E4 loader 分支）和约 993 行（绝对 LR）
- `phase6/art/minloop_launcher.py` 约 141–240、647、661、678、702（E4 gate / stream1 豁免 / 授权集合）
- `phase6/plan030_p5_t4_preflight.py` 约 100–145（executed module 列表）
- `phase6/cuda-packets/P5-T4-GRPO/sync_and_preflight.sh`（`remote_phase_e4` + case 分支）
- `phase6/artifacts/plan030_p5_t4_packet_evidence/owner_phase_e4_wave_receipt.json`（已签 E4；schema 模板）
- `phase6/artifacts/plan030_p5_t4_packet_evidence/owner_phase_e4_wave_receipt.DRAFT.json`（未签稿模板）
- `phase6/handoff/p5_t4_handoff_e4_complete_to_e5_20260817.md`
- `phase6/handoff/p5_t4_r3r4_step400_disposition_20260817.md`
- `research-proposal/expert-consult-p5-t4-e4-look400-e5-gate-{sol,flash}-20260817.md`
- `docs/orchestrator-workflow-rules-gpu-rounds.md` Rule 2 / 3 / 4 / 5 / 14

不要重写 E4。加性接入：每个 mode 集合把 `"t4_phase_e4"` 扩成也含 `"t4_phase_e5"`，
并加一个与 E4 平行的 `elif mode == "t4_phase_e5"` 分支。

## 4. 代码必须长什么样

### 4.1 `phase6/plan030_p5_t4_phase_e5.py`

从 E4 复制后改这些，其余保持同构：

| 常量 | E5 值 |
|---|---|
| FIRST/LAST | 401 / 500 |
| WAVE_STEPS | 100 |
| ART_TRAIN_STEPS | **500**（lifetime cap；resume from 0400） |
| TOTAL_GROUPS / ROLLOUTS | 800 / 6400 |
| FREEZE_ID | `p5-t4-phase-e5-manifest-v1` |
| EXACT_MANIFEST_MODE | `t4_phase_e5` |
| V3 token | `p5-t4-phase-e5-wave-steps-401-500-v1` |
| MANIFEST / META 文件名 | `phase_e5_exact_manifest.jsonl` / `phase_e5_manifest_meta.json` |
| 行字段前缀 | `phase_e5_step` / `phase_e5_slot` / `phase_e5_role` / `phase_e5_band` |
| resume_from | `ART_0400` |
| prior_phase | `E4` |
| HANG_DUMP_SECS | `"0"`（print-env 必带） |

`PHASE_E5_MANIFEST_SHA256`：先 build 一次，把得到的 sha pin 进去（与 E4 一样）。
不要留 `"0"*64` 进交付。

CLI 子命令与 E4 相同：`build-manifest` / `load-check` / `verify-gate` / `print-env`。
模块必须 CPU-only，never touch CUDA。

### 4.2 `launch_p5_t4_phase_e5.sh`

照 E4 launcher 抄。改：

- 注释 / usage / lease_id / env 名：`PLAN030_P5_T4_PHASE_E5_EXECUTE`
- 收据校验：`phase_E5` 或 `phase_E5_wave_steps_401_500`；`steps_401_500`；
  `training=true`；`t5_holdout=false`；`holdout_access=false`；
  `train_from_dense_merge` 不是 true；`steps_501_plus` / `phase_E5_and_beyond` 不是 true
- resume-gate：最新 numeric ckpt 必须在 **[400, 500)**。`<400` 拒；`>=500` 拒（E5 已完成）
- manifest 写到 `$RUN_ROOT/preflight/e5/`
- `print-env` 来自 `phase6.plan030_p5_t4_phase_e5`
- `OUTPUT_PATH="$RUN_DIR/summary.e5.json"`（若存在 `summary.json` 且没有 `summary.e4.json`，
  先按 E4 逻辑保护，不要覆盖 E1..E4 summary）
- 源完 env 后 **fail-closed**：`HANG_DUMP_SECS` 必须是 `0`
- NLI / `.env` 候选路径保留 E4 列表（含 `agentic-gov-p5t4-source-437c2b5*`），并加上
  `/root/autodl-tmp/agentic-gov-p5t4-source-437c2b5-look`（400 look 源码树）
- PATH 必须带 `vllm_runtime/.venv/bin`（缺 `ninja` 已踩过）
- **不要**从这份脚本 launch look
- dry-run 不得要求 GPU 空闲之外的训练副作用；`--execute-train` 仍走
  `scripts/phase6_full_grpo.sh`（本 brief 不会真正执行它）

### 4.3 接线（最小加性）

`train_grpo.py`：

- stream1 豁免集合加入 `t4_phase_e5`
- 在 `t4_phase_e4` 分支后加 `t4_phase_e5`：load `load_t4_phase_e5_scenarios`，
  要求 `train_steps=PHASE_E5_ART_TRAIN_STEPS`（500）、groups=8、K=8
- `_absolute_step_lr` 的 mode 集合加入 `t4_phase_e5`

`minloop_launcher.py`：

- `_assert_v3_runtime_gate` 加 `t4_phase_e5` 分支（对照 E4）
- stream1 豁免 / schedule 必需集合加入 `t4_phase_e5`
- 授权 log / executed modules 的 mode 集合加入 `t4_phase_e5`

`plan030_p5_t4_preflight.py`：

- executed module 列表加入 `phase6/plan030_p5_t4_phase_e5.py` 和
  `phase6/cuda-packets/P5-T4-GRPO/launch_p5_t4_phase_e5.sh`

`sync_and_preflight.sh`：

- 加 `remote_phase_e5`（抄 `remote_phase_e4`）
- usage / case：`--remote-phase-e5-preflight` / `--remote-phase-e5-launch`
- execute 需要 `PLAN030_P5_T4_PHASE_E5_EXECUTE=1`
- 本 brief **禁止你真的跑这些 remote 命令**（会 SSH）。只写代码。

### 4.4 测试

新文件 `tests/unit/test_plan030_p5_t4_phase_e5.py`，覆盖至少：

1. manifest shape：401–500、art_train_steps=500、800 groups、6400 rollouts、sha pin
2. 两次 build 字节/sha 确定
3. cyclic：ART 400 → 前 8；ART 499 → 后 8
4. gate PASS with full env；拒 E4 token
5. minloop `_assert_v3_runtime_gate` 接受 E5 surface
6. 绝对 LR：ART step 400 不是本地 cosine 中点
7. env pins：`TRAIN_STEPS=500`、`EXACT_MANIFEST_MODE=t4_phase_e5`、
   `HANG_DUMP_SECS=0`、fuse consecutive=1000000、DEDICATED=1、merged

跑：

```
env -u PYTHONPATH uv run pytest tests/unit/test_plan030_p5_t4_phase_e5.py tests/unit/test_plan030_p5_t4_phase_e4.py -q
```

E4 测试必须仍绿。不要改 E4 测试来迁就 E5。

本机 mypy-gate(wandb) 是已知红，与你无关。你新增 `.py` 自己
`ruff check` + `mypy --strict` 要过。

## 5. 未签字收据

路径：
`phase6/artifacts/plan030_p5_t4_packet_evidence/owner_phase_e5_wave_receipt.DRAFT.json`
+ sidecar `owner_phase_e5_wave_receipt.DRAFT.json.sha256`

schema 对照已签 E4 / E4 DRAFT。不要另发明 document_type 家族。

必须：

- `document_type`: `ORCHESTRATOR_RECORDED_OWNER_P5_T4_PHASE_E5_WAVE_RECEIPT_DRAFT`
- `status`: `DRAFT_NOT_SIGNED_EXECUTION_NOT_AUTHORIZED`
- `execution_authorized`: false
- `owner_signature`: `NOT_PRESENT_NOT_FORGED`
- `implementation_base_commit`: `766a1baafe8d80c0bfb7cdc122f580eb001267d3`
- `phase`: `E5`
- `host.hostname`: `TO_BE_VERIFIED_AT_POWER_ON`（不要抄旧 hostname；重启会变）
- `host.ssh_alias`: `autodl_digitalcnzz`
- `executed_module_digests`: `PENDING_ORCHESTRATOR_MANIFEST_AT_SIGNING`（不要假装冻了发射清单）

`authorization_boundaries` 必须显式 boolean：

| 键 | 值 |
|---|---|
| phase_E5 / steps_401_500 / phase_E5_wave_steps_401_500 | true |
| phase_E5_and_beyond / steps_501_plus | false |
| training | true（仅 401–500） |
| cuda | true（仅签字后；草稿里注明 DRAFT 不可执行） |
| t5_holdout | false |
| holdout_access | false |
| train_from_dense_merge | false |
| promote_0400_to_t5 | false |
| change_frozen_gates_after_look300 | false |
| look_step500 | true（E5 波次末段计划 look；**不是**本脚本发射，另走签好的 look 收据） |
| r3_r4_at_400 | 已做完 → 收据里写 `r3_r4_at_400=true` 且 `r3_r4_executed_at_400=true`（或等价显式字段，注明已执行 PASE） |
| r3_r4_at_500 | **false**（非合同义务；如实记录现有 consult 意见，不发明自动发射） |
| futility_at_200 | 已评完；`applies=true` `fires=false`。**不再抄任何 300/400 再评** |
| futility_at_500 | **false**（合同只钉 200） |
| write_r3_r4_jra_clean_true_without_jra_reattest | false |
| ckpt_0059_0060_main_look | false |

另写 `phase_E5_episodes=6400`、`phase_E5_train_steps=100`、groups=8、k=8、
`art_dedicated_topology=true`、`art_rollout_weights_mode="merged"`、
`provider_generation=false`、`probe_episodes_beyond_6400=false`、
`hang_dump_secs=0`。

`not_authorized` 至少列：T5、holdout、501+、从 dense 训、改门、把 0400 当 T5 候选、
在本草稿下 launch、自动发 500 look、自动 E6、自动 R3/R4@500、把 `r3_r4_jra_clean`
写成 true、commit/push、换 reward/judge/sim、改阈值/面板/种子、新任务生成、
在 400 补做 R3/R4（已做完，不得重跑改写）。

`look_binding` 绑定 400 96-analysis 数字（§2）+ 带走 R2 consecutive 全 0 +
`r3_r4_disposition@400` PASS/PASS（sha 见 §2）+ `r3_r4_jra_clean=false` +
`this_is_descriptive_not_t5_verdict=true` + futility 已在 200 说完
（`evaluated_at_step=200`，500 不适用）。

`training_continuation_constraints`：resume ART 0400；forbid dense（0400 dense 路径
填 `/root/autodl-tmp/checkpoints/agent_p5t4e1_merged/2e3d16996f38-20260812T161331Z_ckpt0400_merged_dense`，
标注 eval-derivative）；同一 run root；`steps_501_plus` 禁。

`ops_sop.stop_at_500`：停训；**不要**自动开 look / E6。

`topology.train_e5` = ART dedicated（同 E4 train）。
`topology.look_500` 可记录「96-task steering，T3b 双 worker + full_trajectory persist，
两臂 fresh ckpt720 vs 0500」，但注明**不由本收据发射**（另走 `owner_phase_e5_look_step500_receipt.STEERING96`）。

Expert sources 至少列：

- `research-proposal/expert-consult-p5-t4-e4-look400-e5-gate-sol-20260817.md`
- `research-proposal/expert-consult-p5-t4-e4-look400-e5-gate-flash-20260817.md`
- `research-proposal/expert-brief-p5-t4-e5-sufficiency-addendum-20260817.md`
- `phase6/handoff/p5_t4_handoff_e4_complete_to_e5_20260817.md`
- `phase6/handoff/p5_t4_r3r4_step400_disposition_20260817.md`

## 6. 允许写 / 禁止写

**允许写：**

- `phase6/plan030_p5_t4_phase_e5.py`（新）
- `phase6/cuda-packets/P5-T4-GRPO/launch_p5_t4_phase_e5.sh`（新）
- `tests/unit/test_plan030_p5_t4_phase_e5.py`（新）
- `phase6/art/train_grpo.py`（只加 `t4_phase_e5` 白名单/分支）
- `phase6/art/minloop_launcher.py`（只加 `t4_phase_e5` 白名单/分支）
- `phase6/plan030_p5_t4_preflight.py`（只加两个路径 + mode 集合）
- `phase6/cuda-packets/P5-T4-GRPO/sync_and_preflight.sh`（只加 e5 remote 分支）
- `phase6/artifacts/plan030_p5_t4_packet_evidence/owner_phase_e5_wave_receipt.DRAFT.json`
- `phase6/artifacts/plan030_p5_t4_packet_evidence/owner_phase_e5_wave_receipt.DRAFT.json.sha256`
- `phase6/handoff/p5_t4_w20_e5_train_report.md`
- 本 brief 已在 worktree，不要改它

**禁止写：**

- 已有 E1..E4 / look 收据（不要改历史授权）
- look 产物、R3/R4 产物、lineage、membership、contract、schedule、task board
- `src/agentic_gov/**`
- `phase6/plan030_p5_t4_phase_look.py` / `phase6/plan030_p5_t4_look_dual.py` / 任何 look launcher
- 改 E4/E3/E2/E1 测试或把 E4 token 改成也接受 E5
- 任何 commit / push / SSH / CUDA / provider

## 7. 验收

1. 上列新文件存在；接线是加性的，E4 行为不变。
2. E5 测试绿；E4 测试仍绿。
3. `print-env` 含 `TRAIN_STEPS=500` 和 `HANG_DUMP_SECS=0`。
4. DRAFT JSON 合法；`execution_authorized` 不是 true。
5. 授权边界逐项存在且方向正确；`steps_501_plus=false`、`phase_E5_and_beyond=false`。
6. 绑定表 sha 你自己 `shasum -a 256` 核对过，写进报告。
7. 收据 **没有** 小时 cap / DeepSeek call cap / RMB cap（字段为 null，并写 owner 决定）。
8. 报告有字段对照表 + 测试命令/输出摘要 + `NEEDS_ORCHESTRATOR` 清单。
9. launcher 收据校验会拒绝：E4 已签收据、`execution_authorized=false` 草稿、
   `steps_501_plus=true`、`train_from_dense_merge=true`。
   （可用临时 JSON fixture 在报告里演示；不要改已签文件。）

## 8. 红线

- 不签字、不伪造 `owner_signature`。
- 不开机、不 SSH、不训练、不评测、不碰 holdout。
- 不改冻结阈值，不把 +26.6pp 写成 T5 / D-P5-2。
- 不写 `r3_r4_jra_clean=true`。
- 不把 0400 dense 当续训权重。
- 不抄「300/400 再评 futility」；不发明 R3/R4@500 自动发射。
- 不发射作废 4800 收据 `2ded3dbc…`。
- 不设训练小时 / DeepSeek 调用 / RMB 上限。
- 不把 96 steering 拼进 full-300 曲线 / 选择器。
- 复杂卡住就停，写 `NEEDS_ORCHESTRATOR`，不要发明科学数字。
- **不要 commit。**

## 9. 完成后

1. 写完整报告（不要只在聊天里摘要）。
2. 报告末尾：
   `REPORT_PATH: /Users/sunxichen/Projects/agentic-gov-wt-p5-t4-w20-e5-train/phase6/handoff/p5_t4_w20_e5_train_report.md`
   `STATUS: PASS` 或 `STATUS: FAIL`
3. 用一两段话说完：改了哪些文件、manifest sha、receipt 草稿 sha、测试结果。
4. 停。等 orchestrator 验收。
