# P5-T4 Handoff — E4 关闭，交给新 Orchestrator 推进 E5 门（2026-08-17）

> 前 Orchestrator 交接。**E1–E4 训完 + 100/200/300 full-300 look + 400 96-steering look + R3/R4@200 + R3/R4@400 + 双独立 expert E5 门** 已完成。  
> 你的任务是 **等 owner 签 E5（401–500），或请 owner 关机**。未签前只做 CPU 包；签字并 Rule 14 后再开机续训。  
> 正式科学结论仍只在 T5/T6。不要从零摸索。不要开 T5 / holdout / 401+ / E6。不要写 `r3_r4_jra_clean=true`。

权威前序（本文取代它们作为「下一步」）：

- E4 训完、等开机发 look：`phase6/handoff/p5_t4_handoff_e4_complete_to_look400_20260817.md`（已被 96 决策 + 已执行 look 取代）
- E3 + 300 look 完、准备 E4：`phase6/handoff/p5_t4_handoff_e3_look300_complete_to_e4_20260817.md`
- 96-task steering 决策：`phase6/handoff/p5_t4_decision_e4e5_look_96task_20260817.md`
- R3/R4@400 正式结论：`phase6/handoff/p5_t4_r3r4_step400_disposition_20260817.md`
- E5 门独立咨询：`research-proposal/expert-consult-p5-t4-e4-look400-e5-gate-{sol,flash}-20260817.md`
- E5 够不够、还要不要 E6（Q6）：两份 consult 文末 Addendum；brief `research-proposal/expert-brief-p5-t4-e5-sufficiency-addendum-20260817.md`

Board：`phase6/tickets/tickets-phase6-plan030-stage-p5-20260805.md`  
规则：`docs/orchestrator-workflow-rules-gpu-rounds.md`（尤其 Rule 2 / 4 / 14）

---

## 现状一句话

0400 相对 ckpt720 在冻结 **96-task steering** 面板上 **+26.6pp**（0.576→0.841，U99 +35.3pp）。300→400 是 **平台 / 未决**，不是证明变好也不是回归（候选绝对 +1.3pp，fresh baseline +2.7pp，Δ −1.4pp ≈ 0.3 SE；96 看不清 ≤3pp）。R3/R4@400 **PASS / PASS**。选择器仍 **`NO_T5_CANDIDATE`**（`r3_r4_jra_clean` + HV）。两份独立 expert：**E5 YES WITH CAVEATS**。Q6：训完 E5 后不再开 E6 的概率 Sol **70–85%** / Flash **65–80%**；不靠 E6 就过选择器 **15–35%**（HV 主导）。**E5 收据未签，401+ 未授权。**

**主机此刻仍开着、GPU 空闲（在计费）。** 若 owner 不立刻签 E5，下一动作是 `/usr/bin/shutdown`，不要让双 4090 空转。

---

## 冻结事实（pin）

| 项 | 值 |
|---|---|
| 分支 | `sunxichen/phase6-rl-exp`；本 closeout **`e79c412cc6e4554df4e3c14010bf3f3a0875e951`**（`git ls-remote` 已核，与 local HEAD 同）。上一 tip `b453ecdb65e75dba826dd80c3b97e96c25bcc5cd`（E5-sufficiency addendum） |
| Membership | `phase6/data/plan030_p5_t3b_members_v1/tasks.jsonl` sha `8fbc21c1…`（train 1800 / **dev 300** / holdout 1000） |
| Holdout | **T4 禁止**（`HOLDOUT_ACCESS_IN_T4=false`） |
| Reward | v3 terminal-gated；binding `sr5-final-prepared-pool-k8-v3-r1`；config sha `5482babb…` |
| 判定链 | JRA hybrid + `deepseek-v4-flash` |
| Look freeze | `p5-t4-e1-step100-devlook-v1`（freeze sha `59c08f96…`） |
| GRPO 起点 | **pre-RL SFT ckpt720**（host `…/merged_4b_ckpt720`，tree `259e038a…`） |
| 同一 ART run | `/root/autodl-tmp/agentic-gov-runs/p5-t4/2e3d16996f38-20260812T161331Z` |
| ART 模型名 | `agent-grpo-p5t4e1-2e3d16996f38-20260812T161331Z` |
| ART 0400 训练态 | `…/.art/agentic-gov-phase6-grpo/models/agent-grpo-p5t4e1-2e3d16996f38-20260812T161331Z/checkpoints/0400`（**续训必须用这个**，含 optimizer / LR / RNG / sampler / ledger） |
| ART 0100/0200/0300 LoRA | **已按 `CHECKPOINT_CLEANUP_INTERVAL_STEPS=1` 清掉**；只留最新 ART LoRA。dense 0100–0300 仍是 eval-only 衍生物 |
| 0400 LoRA 备份 | `/root/autodl-tmp/checkpoints/agent_p5t4e1_lora_backup/2e3d16996f38-20260812T161331Z_ckpt0400_lora`（merge 前克隆） |
| 0400 eval dense | `/root/autodl-tmp/checkpoints/agent_p5t4e1_merged/2e3d16996f38-20260812T161331Z_ckpt0400_merged_dense`（~7.6G，`model.safetensors` 在；**只给 look，不能当续训权重**） |
| 0400 adapter / dense tree sha | 收据里仍是 `TO_BE_MEASURED_AFTER_MERGE_AT_POWER_ON`。merge 已做成、look 已跑完，**但哈希从未写回已签收据**。需要时在主机上现量，**不要发明，也不要改已执行的 STEERING96 收据** |
| E1 收据 | `2e3d16996f383831917f49fd863ddf5ccb122922a4b76413e009afd3999a5836` |
| E2 收据 | `owner_phase_e2_wave_receipt.json` sha **`2e69e8f9…`** |
| E3 训收据 | `owner_phase_e3_wave_receipt.json` sha **`2243feb453cf02ef6eaec6294615b50e8ebe6717b1fc07ebaae961fb9ffc5d53`** |
| E3 look 收据 | `owner_phase_e3_look_step300_receipt.json` sha **`d0906be55e40b76bb506e02681606e06ebccf99d2c915d1b7b2fe1c597bdfb25`** |
| E4 训收据 | `owner_phase_e4_wave_receipt.json` sha **`d7838798af86b4a5dfed48de8ec1c2821851a586db5598a5fbc946311551f56b`**；Rule 2 manifest `cd43389b…`（61 modules）；`execution_authorized=true`；**无小时 / DeepSeek / RMB cap** |
| 已签但**作废勿发射**的 4800 收据 | `owner_phase_e4_look_step400_receipt.json` sha **`2ded3dbc5c5104ee58112822c15bf86cb83e480510139ba1ed264d366a59327d`**。文件不改、不删、不发射 |
| 实际执行的 400 look 收据 | `owner_phase_e4_look_step400_receipt.STEERING96.json` sha **`e97155ac222ae481b7920c50d9d5a44b8d3dfbee0ed343482942a50cefa116a0`**；`execution_authorized=true`；1536 eps；`STRATIFIED_96_STEERING_CHECK` |
| STEERING96 DRAFT（保留不改） | `owner_phase_e4_look_step400_receipt.STEERING96.DRAFT.json` sha **`dfa9cdb84798a4b14453619f7f037f1a5b4e12eaa1186692b67ca1b7a7681f44`** |
| 96 面板 | `phase6/data/plan030_p5_t4_look_96_v1/panel_manifest.json` file sha **`c48f287a3627360f6de65e7128c61c51b35e2bca954537ff93e2987d752f0083`** / self `ad68d811…` / task-id list **`d05071cc79325c3b571c370833be62d21d07c0bb7545d36ef4b3580676d7a220`**。`build_panel(seed_root=20260609)` identity-only 12×8，family-unique |
| Look 拓扑（400/500） | **T3b 双 worker**：同卡 dense agent + frozen sim in-process，`agent_util=0.45` / `sim_util=0.30`，并发 8，48+48 / 384+384。**不是** step-100 那种 64 split-card |
| Train 拓扑 | **ART dedicated**。Train python = ART `.venv`；look python = `vllm_runtime/.venv`。主机默认 PATH **没有** `python3`，用 `/root/miniconda3` 或 `/usr/local/bin` 链接 |
| `HANG_DUMP_SECS` | **`0`**（Owner 决定 #4；E3+ 默认。禁止默默改回 600） |
| `full_trajectory` | persist fail-closed；valid episode 缺 sidecar 拒收 |
| SSH | `ssh autodl_digitalcnzz`（hostname 会变，**不要因 hostname 卡流程**） |
| 关机 | **只能** orchestrator 手动 `/usr/bin/shutdown`。不要脚本自动关 |
| 主机上次源码 | 多个历史目录并存。实际发 400 look 用的是 **`/root/autodl-tmp/agentic-gov-p5t4-source-437c2b5-look`**（`cp -al` 自 `d896d85` + 49KB overlay）。另有 `/root/autodl-tmp/agentic-gov-p5t4-source-437c2b5` |
| 主机状态（交接时） | **开着**。hostname `autodl-container-dz7mq4tp8t-8d256388`。双 4090 **1 MiB / 0%**，无 look/train/vLLM 进程。ART 0400 仍在。CUDA 在计费 |

### 两条 look 轨迹（禁止拼成一条线）

**Full-300**（`PASS_VERIFY` / 冻结 R2 / 选择器）。最后一次完整面板 = **300**。

| look | 路径 | Δ vs ckpt720 | SHA |
|---|---|---|---|
| 100 | `phase6/artifacts/plan030_p5_t4_look_step100_live/` | +17.8pp | look 见该目录 |
| 200 | `phase6/artifacts/plan030_p5_t4_look_step200_live/` | +24.2pp | |
| 300 | `phase6/artifacts/plan030_p5_t4_look_step300_live/` | +27.9pp（0.558→0.837，U99 +33.4pp） | look `9aa4d5cb…` / analysis `3ba5d996…` / lineage `f770870c…` |
| 400 | **没有** full-300 | — | 按 96 决策故意没跑 |

`verify`（100+200+300）→ **`PASS_VERIFY`, looks=3**。`select-checkpoint` → **`NO_T5_CANDIDATE`**（0200/0300：`r3_r4_jra_clean` + `dev_safety_eligibility`）。0400 **不在** full-300 选择器流里。

**96-basis steering**（`PASS_STEERING_96`）。100/200/300 是 raw ledger **CPU 切片**；400 是 fresh 两臂。

| look | 基座 | Δ | 注 |
|---|---|---|---|
| 100 | 切片 | +18.8pp | 不改 full-300 原件 |
| 200 | 切片 | +25.8pp | |
| 300 | 切片 | +28.0pp | 碰巧几乎复现 full-300 +27.9 |
| **400** | **fresh** | **+26.6pp**（0.576→0.841，SE 4.6pp，U99 +35.3） | Esc +2.3 / Finish +9.0 / FWR +68.4pp |

切片与 400 分析：`phase6/artifacts/plan030_p5_t4_look_96_steering_v1/analysis/analysis_96.json` sha **`b6a1414426290140336860912370ddb3cfbab4e19c3e58bd4bddce81dd2435aa`**。

### 400 look 证据（本地）

目录：`phase6/artifacts/plan030_p5_t4_look_step400_live/`

| 文件 | SHA-256 |
|---|---|
| `looks/look_step400.jsonl`（96 行） | `6011523e4d126e4e5a54db3c132aae0d1036703b627e23e713dede60aeda17ce` |
| `analysis/analysis.json` | `a632df73ed9e6f8ff06bebc9f85b5dc979486b583c223c4607443e56524a4c01` |
| 96-analysis（上表） | `b6a14144…` |

两臂 fresh：ckpt720 768/768 + 0400 768/768，**invalid=0**。host `LOOK_BOTH_ARMS_DONE` 2026-08-17T13:24:41Z。`atomic_hash_bound=true`。`PASS_STEERING_96`。  
`require_full_panel=True` **仍拒** 这份 96 look。冻结 R2 / 选择器 **未**更新。  
HV `PROMOTION_INELIGIBLE`（rate 0.0625，L99 0.0104>1%）。Futility 在 400 **不适用**（合同只钉 200）。  
`trajectories/` 在主机 `look-step400/trajectories/`（本地 gitignore，~35MB persist）。

### 96 不能当什么

- 不能当 full-300 `PASS_VERIFY`
- 不能创造 / 延续 / 清除 full-panel R2 hard pause（hard pause 要 **两个相邻完整 full-panel look**）
- 不能进冻结选择器排名
- 不能证明无 ≤3pp 退化、无局部坍缩、cell 级非偏科（cell n=8 纯描述）
- 两条轨迹禁止拼接：不要写「100 +17.8 → … → 400 +26.6」当一条科学曲线

---

## R2 / R3 / R4 / 选择器

| 机制 | 状态 |
|---|---|
| R2 full-300 | 说到 300：无红、consecutive=0、无 hard pause。400 **没有** full-300 R2 读数（设计如此） |
| Futility | 只在 look **200** 适用且未触发。300/400/500 不适用。**不要**把「300 再评 futility」抄进 E5 |
| R3/R4@200 | PASS / PASS。`phase6/handoff/p5_t4_r3r4_step200_disposition_20260815.md` |
| R3/R4@400 | PASS / PASS。`phase6/handoff/p5_t4_r3r4_step400_disposition_20260817.md` |
| R3@400 | 博弈 12 vs 4，Δ −8.33pp，p=0.989，L99 0.87%。`r3_result.json` sha `7cb6992e…` |
| R4@400 | 开场泄漏 0；RPCR 12 vs 6；指令/人设 0 vs 0；终止 1 vs 0。`r4_result.json` sha `a7d184bc…` |
| 冻结合同 R3/R4 点 | **`(200, 400)` 已说完**。R3/R4@500 **不是**合同义务；Flash 建议另签，Sol 不建议现在加强制 |
| `r3_r4_jra_clean` | **仍 false**。三位一体 = R3 ∧ R4 ∧ **JRA**。JRA 未重验，look hash 未修订。翻这一位也过不了 HV 门 |
| 选择器 | `NO_T5_CANDIDATE`。在 T5 前需要：某 ckpt 的 **full-300** fresh 两臂 look + HV 合格 + `r3_r4_jra_clean` + atomic hash |

---

## 两份 expert 共识（独立，未互相看）

| | Sol (`droidproxy/gpt-5.6-sol` high) | Flash (`opencode-go/deepseek-v4-flash` max) |
|---|---|---|
| E4 增量 | 平台 / 未决；候选绝对 +1.3pp，Δ −1.4pp；96 排除不了小回归 | 同；平台在 ≈25–28pp；**不是** E4 回归 |
| E5 | **YES WITH CAVEATS** | **YES WITH CAVEATS** |
| HV / `r3_r4_jra_clean=false` | 不挡训，挡 T5 | 同 |
| 500 look | 继续 96 steering、两臂 fresh | 同；另建议（非合同）T5 前一次 full-300 确认 |
| Q6.1 P(E5 后停训、不开 E6) | **70–85%** | **65–80%** |
| Q6.2 P(≤500 某 ckpt 不靠 E6 过选择器) | **15–35%**（HV 主导） | **15–35%**（HV 主导） |
| Q6.3 若 500 仍平台 | 更支持 stop-and-confirm，不是再开 E6 | 同 |
| Q6.4 一句话 | 把 E5 当最后一波训，残差风险主要是 HV / Esc / Finish 会不会还在同一配方下好转 | 残差风险主要是 0500 在 96 上检出回归，或想用更多同配方 steps 追 HV/Esc（证据说追不住） |

不要把「tripwire 没响」写成科学过门。T5/T6 仍是唯一正式科学结论。

---

## 已经做完什么

1. **E1** 训到 0100；100 look `PASS_VERIFY`（+17.8pp）。
2. **E2** 训到 0200（`HANG_DUMP_SECS=0` 后稳住）；200 look `PASS_VERIFY`（+24.2pp）。
3. **R2@100/200/300** 无红。Futility@200 未触发。
4. **R3/R4@200** PASS / PASS。
5. **E3** 训到 0300；300 look `PASS_VERIFY`（+27.9pp）。format 门过；HV 仍不合格。
6. **E4** 签收据 `d7838798…`、publish、resume ART **0300**、训到 **0400**；minloop rc=0；无 139；无 0401。调停 6566 live calls / ~¥15.19。
7. **0400 LoRA 备份** 后 merge-to-dense（eval-only）。
8. Owner 把 E4/E5 look 改成 96-task steering。W16/W17/W18 已合入。
9. **400 96-look**：两臂 768+768 valid；`PASS_STEERING_96`；~2h40m（10:46Z–13:24Z）。
10. **R3/R4@400** PASS / PASS。**未写** `r3_r4_jra_clean=true`。
11. **双独立 expert + Q6 addendum** 同意 E5（caveats）。
12. E4 worker/expert Herdr tab 已关；git worktree 已清。

仓库里 **还没有** `phase_e5.py` / `launch_p5_t4_phase_e5.sh` / E5 收据 / look-500 launcher。

---

## 你接下来要做的（按序）

### 0. 落地后立刻问 owner 一件事

主机 **开着、GPU 空、在计费**。

- 若现在就要推进 E5：先做 §1 CPU 包，**未签字不要训**。
- 若 owner 这几小时不签：请他授权后你执行 `/usr/bin/shutdown`，CPU 包在关机后做。

不要默默空转，也不要自己关。

### 1. CPU 现在 — 做 E5 执行包（未授权 CUDA）

**你自己不要写大实现。** 派 worker（Herdr + Pi；max 3）。模型：`opencode-go/deepseek-v4-flash` high/max 做实现；独立审查；Sol 走 `droidproxy/gpt-5.6-sol` high，且须 owner 批准才开 expert。Brief 必须自包含。

照 E4 加性抄：

**训包（lane A）**

- `phase6/plan030_p5_t4_phase_e5.py` + `phase6/cuda-packets/P5-T4-GRPO/launch_p5_t4_phase_e5.sh` + `tests/unit/test_plan030_p5_t4_phase_e5.py`
- 未签收据 `owner_phase_e5_wave_receipt.DRAFT.json`，`execution_authorized=false`
- lifetime `TRAIN_STEPS=500`；范围 **401–500 only**（6400 episodes / 800 groups）
- resume 同一 ART run 的 **`checkpoints/0400`**（训练态，不是 dense，不是 LoRA backup）
- `HANG_DUMP_SECS=0`；print-env 必带；sourcing 后 fail-closed
- 补抽池：寿命 1600 的 **剩余**，launch 时从 ledger 量，不 reset
- 钉死 400 96-look / analysis_96 / E4 训收据 hashes
- 带走 R2 全 0 consecutive（last conforming full-300 = 300）；futility 已在 200 说完
- `r3_r4_at_400` 已做完；**不要**在训收据里自动发射 R3/R4@500 或 500 look
- 停在 ART **500**；不自动 look、不自动 E6、不自动 T5
- 无小时 / DeepSeek / RMB cap（与 E4 同，除非 owner 另说）
- Rule 2 `executed_module_digests`
- 禁写 `r3_r4_jra_clean=true`

**500 look 包（lane B，不执行）**

- `look_dual`：**加性**让 `look_step==500` 与 400 一样滤到冻结 96（48+48 / 384+384）。200/300 仍 full-300
- `launch_p5_t4_phase_look_500.sh`（或等价）；READY 文案 = 96 / 1536 / `STRATIFIED_96_STEERING_CHECK` / `fresh_both_arms=1`
- 未签 `owner_phase_e5_look_step500_receipt.STEERING96.DRAFT.json`
- 两臂 fresh（ckpt720 vs **0500** merge-to-dense）；禁止复用 400 baseline
- `full_trajectory` fail-closed
- 0500 hash = `TO_BE_MEASURED_AFTER_E5_TRAIN` / merge 后现量
- 不要用已作废的 4800 收据 `2ded3dbc…` 当模板发射端

**审查（lane C）** 独立过一遍再合入主树。合入后跑相关单测。

### 2. Owner 签 E5

E4 授权已在 400 结束。新收据未签前：**不训、不花新的训练 provider。**  
签完再 `AUTHORIZE_COMMIT_E5` → Rule 14 commit+push+`ls-remote` → 确认主机开着再训。

500 look 等 0500 merge 实测 hash 后再 **单独**签。不要把 look 绑进训收据自动发射。

### 3. GPU（两份收据都签了之后，按序）

1. SSH 核 GPU 空、ART **0400** 仍在同一 run、无残留 vLLM/train。hostname 换了不卡。
2. **快同步，不要全仓 rsync/clone**（见下）。
3. `HANG_DUMP_SECS=0`。resume ART 0400。训 401–500。硬停 500。
4. 先备份 ART 0500 LoRA，再 merge-to-dense，再量 hash。
5. 单独 look 收据下发 500 96-look（先 ckpt720 双 shard，健康后再 0500）。错峰（北京 09–12、14–18 是官方 peak，flash 价 2×）。
6. pair + `PASS_STEERING_96`（96-series 100–500）。**不要**把 96 推进 full-300 R2/selector。
7. **停。** 再议：是否另签 full-300 确认、是否另签 R3/R4@500、是否进 T5。不要自动 E6。

### 4. 若 owner 不训 E5

关机。T5 前仍欠：JRA 重验 + look-hash 修订 + 某候选的 full-300 确认 + HV 过门。那是另一份收据，不是本 handoff 的默认下一步。

---

## 主机快同步（400 look 的教训，必须遵守）

全仓 rsync / 新 clone 在计费 GPU 上会卡几十分钟。正确做法：

1. 找一个已有的 host source（优先 `…-source-d896d85c8595` 或 `…-source-437c2b5-look`）。
2. `cp -al` 出新目录 `…-source-<shortsha>`。
3. 只 overlay 本 tip 相对那个 base 的差额（上次 49KB tar 就够）。
4. **禁止** `pkill -f "rsync --server"`：这个模式会匹配 SSH 包装进程，直接把会话杀掉（exit 255）。

默认 PATH 没有 `python3`。supervisor / look 用 `/root/miniconda3/bin/python` 或事先做好的 `/usr/local/bin/python3` 链接。

---

## 红线（不要破）

- 不开 T5 / holdout / 401+ / E6（除非 owner **另签**）
- 不写 `r3_r4_jra_clean=true`（要 JRA 重验 + look-hash 修订）
- 不用 0400/0500 **dense** 当训练权重
- 不改冻结阈值 / 面板 / seed / 选择器
- 不把 96 当 full-300 R2 / `PASS_VERIFY` / 选择器输入
- 不发射已作废的 4800 收据 `2ded3dbc…`
- 不把 HV 门改成 episode 率来「洗白」晋级
- 不复用上一 look 的 ckpt720 baseline
- hostname 换了不卡流程
- Rule 14：commit 后立刻 push，再 `ls-remote` 对 SHA
- 关机必须手动 `/usr/bin/shutdown`
- 大实现派 worker，orchestrator 只拆 / 收 / 合 / 记账

---

## 工作区（已清）

- 主树：`/Users/sunxichen/Projects/agentic-gov` @ `sunxichen/phase6-rl-exp`
- **无残留 git worktree**。空目录 `~/Projects/agentic-gov-wt` 已删
- E4 worker / R3 / expert Herdr tab（t48–t4J）已关
- 本 session 的 `wK:t47`「P5 Orchestrator」可能还在；你在**新 session** 里自己开 tab，不要复用已死会话
- 轨迹 sidecar 已 gitignore（`look_step400_live/trajectories/`、`r3r4_400_collect/trajectories/`）

---

## 新 session 开场必读（按这个顺序）

1. 本文
2. Board 顶部 + §42 / §43
3. `docs/orchestrator-workflow-rules-gpu-rounds.md`
4. `phase6/handoff/p5_t4_decision_e4e5_look_96task_20260817.md`
5. `phase6/handoff/p5_t4_r3r4_step400_disposition_20260817.md`
6. 两份 E5 consult（含 Q6 addendum）
7. 若要派 E5 包：对照 `phase6/plan030_p5_t4_phase_e4.py` + `launch_p5_t4_phase_e4.sh` + W14/W15/W17 briefs

读完后先向 owner 确认：**签 E5，还是关机。**
