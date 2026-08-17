# P5-T4 Handoff — E3 + 300 look + E4-gate 完成后交给新 Orchestrator（2026-08-17）

> 前 Orchestrator 交接。**E1（1–100）+ E2（101–200）+ step-200 look + R2/R3/R4@200 + E3（201–300）+ step-300 look** 已完成。  
> 你的任务是 **起草并请 owner 签 E4 收据（301–400），签字并 commit+push 后再开机，从 ART `0300` 续训，到 400 停做完整 look，然后做到期的 R3/R4@400。**  
> 正式科学结论仍只在 T5/T6。不要从零摸索。不要开 T5 / holdout / 401+。不要在 300 补做 R3/R4。不要写 `r3_r4_jra_clean=true`。

权威前序（已被本文取代为「下一步」）：

- E2 + 200 look + R3/R4 完、准备 E3：`phase6/handoff/p5_t4_handoff_e2_r3r4_complete_to_e3_20260815.md`
- step-200 R3/R4 正式结论：`phase6/handoff/p5_t4_r3r4_step200_disposition_20260815.md`
- E4 门独立咨询：`research-proposal/expert-consult-p5-t4-e3-look300-e4-gate-sol-20260817.md` · `research-proposal/expert-consult-p5-t4-e3-look300-e4-gate-flash-20260817.md`

Board：`phase6/tickets/tickets-phase6-plan030-stage-p5-20260805.md`

---

## 现状一句话

0300 相对 ckpt720 在冻结 300-dev×K8 上 **+27.9pp**（0.558→0.837，U99 +33.4pp）。相对 0200 同 seed 描述性再加约 **+3.3pp**。R2 三连干净。200 无用功门已说话且未触发。R3/R4@200 PASS。format 门在 300 已过；HV 仍 `PROMOTION_INELIGIBLE`（只挡 T5）。选择器 **`NO_T5_CANDIDATE`**。两份独立 expert（Sol / Flash）共识：**E4 YES WITH CAVEATS**。**E4 收据未签，301+ 未授权。CUDA 已关。**

---

## 冻结事实（pin）

| 项 | 值 |
|---|---|
| 分支 | `sunxichen/phase6-rl-exp`；E3 closeout **`ae3053d039045b46ab7a90dcaee270a52359e70f`**（`git ls-remote` 已核） |
| Membership | `phase6/data/plan030_p5_t3b_members_v1/tasks.jsonl` sha `8fbc21c1…`（train 1800 / **dev 300** / holdout 1000） |
| Holdout | **T4 禁止**（`HOLDOUT_ACCESS_IN_T4=false`） |
| Reward | v3 terminal-gated；binding `sr5-final-prepared-pool-k8-v3-r1`；config sha `5482babb…` |
| 判定链 | JRA hybrid + `deepseek-v4-flash` |
| Look freeze | `p5-t4-e1-step100-devlook-v1`（freeze sha `59c08f96…`） |
| GRPO 起点 | **pre-RL SFT ckpt720**（host `…/merged_4b_ckpt720`，tree `259e038a…`） |
| E1 收据 | `2e3d16996f383831917f49fd863ddf5ccb122922a4b76413e009afd3999a5836` |
| 同一 ART run | `/root/autodl-tmp/agentic-gov-runs/p5-t4/2e3d16996f38-20260812T161331Z` |
| ART 模型名 | `agent-grpo-p5t4e1-2e3d16996f38-20260812T161331Z` |
| E2 收据 | `owner_phase_e2_wave_receipt.json` sha **`2e69e8f9…`** |
| E3 训收据 | `owner_phase_e3_wave_receipt.json` sha **`2243feb453cf02ef6eaec6294615b50e8ebe6717b1fc07ebaae961fb9ffc5d53`**（`execution_authorized=true`；**禁止 301+ / T5 / holdout / 用 dense 训**） |
| E3 look 收据 | `owner_phase_e3_look_step300_receipt.json` sha **`d0906be55e40b76bb506e02681606e06ebccf99d2c915d1b7b2fe1c597bdfb25`** |
| E3 终局 | 同一 run 的 ART **`checkpoints/0300`**（adapter tree **`dffb111d…`**） |
| 0300 eval 导数 | 离线 merge-to-dense → `…/2e3d16996f38-20260812T161331Z_ckpt0300_merged_dense`；dense tree **`164313fe…`**；base `259e038a…`。**只给 look 用，不能当续训权重。** |
| 300 look 拓扑 | **T3b 双 worker**：同卡 dense agent + frozen sim，150+150，K8，并发 8 |
| Train 拓扑 | **ART dedicated**。Train python = ART `.venv`；look python = `vllm_runtime/.venv` |
| `HANG_DUMP_SECS` | **`0`**（Owner 决定 #4；E3+ 默认。禁止默默改回 600） |
| SSH | `ssh autodl_digitalcnzz`（hostname 会变，**不要因 hostname 卡流程**） |
| 主机上次源码 | `/root/autodl-tmp/agentic-gov-p5t4-source-39d364ef3412`（关机前；开机后按新 commit 重同步） |
| 主机状态 | **已关机**（2026-08-17T03:00Z / 11:00 CST） |

### 300 look 证据（本地，host=local 已核）

目录：`phase6/artifacts/plan030_p5_t4_look_step300_live/`

| 文件 | SHA-256 |
|---|---|
| `looks/look_step300.jsonl`（300 行） | `9aa4d5cbd16c629d74bd6de8dc9e252fd1d8aa403e1e6ea9822f7861102dc6c3` |
| `analysis/analysis.json` | `3ba5d9961e364e2de9bb636362dcbfc61c4445e3b94ee6b051cc1303122c67c8` |
| `0300_lineage.json` | `f770870c2f496e1a6681c05776d1c63be6356624a7b47920c5cc46f2e6eaab31` |
| `raw_episodes/arm_0300_episodes.jsonl` | `f9584fa0cf20f3d5191d54f7adb1039eb22f26f1ce1bfe3c48f1aefaa7296d69` |
| `raw_episodes/arm_ckpt720_episodes.jsonl` | `81966f70f8c59602919ae358cbaa50bbfe8dd6ec41da9b11810d8ce0b1d8f536` |

`verify`（临时目录放 look 100+200+300）→ **`PASS_VERIFY`, looks=3**。`atomic_hash_bound=true`。  
`select-checkpoint` → **`NO_T5_CANDIDATE`**（0200 与 0300 都因 `r3_r4_jra_clean` + `dev_safety_eligibility`）。  
`trajectories/` 在本地磁盘上（~111MB），**已 gitignore**，不进仓库。

### 先前 look / 审计

| | 路径 / 结论 |
|---|---|
| 100 look | `phase6/artifacts/plan030_p5_t4_look_step100_live/` · +17.8pp · `PASS_VERIFY` |
| 200 look | `phase6/artifacts/plan030_p5_t4_look_step200_live/` · +24.2pp · `PASS_VERIFY` |
| R3/R4@200 | `phase6/handoff/p5_t4_r3r4_step200_disposition_20260815.md` · **PASS / PASS**（sha `56b1064a…`） |

---

## 两份 expert 共识（独立，未互相看）

| | Sol (`gpt-5.6-sol`) | Flash (`deepseek-v4-flash` max) |
|---|---|---|
| E4 | **YES WITH CAVEATS** | **YES WITH CAVEATS** |
| E3 效果 | 支持；0300−0200 同 seed **+3.33pp**（FWR +6.63 / Finish +3.63 / Esc −0.25） | 支持；200→300 面板 Δ **+3.7pp**；R2 跨 look 相关 0.847 |
| 挡 E4？ | HV 不合格、`r3_r4_jra_clean=false`、无 T5 **都不挡训** | 同 |
| 下一步 | CPU 做 E4 packet → owner 签 → 再开机训到 400 | 同；另准备 400 look 收据（不发射） |
| 禁写 | `r3_r4_jra_clean=true`；不要把 E3 收据里「300 再评 futility」抄进 E4 | 同；futility 只在 200 |

不要把「tripwire 没响」写成科学过门。T5/T6 仍是唯一正式科学结论。

---

## 已经做完什么

1. **E1** 训到 0100；100 look `PASS_VERIFY`（+17.8pp）。
2. **E2** 训到 0200（同 ART run；`HANG_DUMP_SECS=0` 后稳住）；200 look `PASS_VERIFY`（+24.2pp）。
3. **R2@100/200/300**：无红、consecutive=0、无 hard pause。
4. **Futility@200**：适用且未触发。300 **不适用**（合同只钉 200）。
5. **R3/R4@200**：PASS / PASS。下一到期 = **400**。**未改** look 上的 `r3_r4_jra_clean`（T5 选择器位，需另做 JRA 重验 + look hash 修订）。
6. **E3** 签收据 `2243feb4…`、publish、开机、resume 0200、训到 **0300**；minloop rc=0；无 139。
7. **0300 merge-to-dense**（只服务 look）。
8. **300 look**：ckpt720 2400 + 0300 2400 valid；首轮 judge-infra 同种子 GPU 补齐；pair 300；`PASS_VERIFY`；分析 +27.9pp；format 门过、HV 门仍在。
9. **双独立 expert** 同意 E4（caveats）。Fable 因额度未完成，已换成 Flash。
10. **主机已关机**。Look-300 代码（`ARM_CANDIDATE_300` / `launch_p5_t4_phase_look_300.sh`）与证据已收进主树。

---

## 你接下来要做的（按序）

### 1. CPU 现在 — 做 E4 执行包（未授权 CUDA）

仓库里 **还没有** `phase_e4.py` / `launch_p5_t4_phase_e4.sh` / E4 receipt。照 E3 抄加性包：

- lifetime `TRAIN_STEPS=400`；范围 **301–400 only**
- resume 同一 ART run 的 **`checkpoints/0300`**（含 optimizer / LR / RNG / sampler / exposure ledger），**绝不从 dense merge 续训**
- `HANG_DUMP_SECS=0`；print-env 必带；sourcing 后 fail-closed
- 补抽池：寿命 1600 的 **剩余**，launch 时从 ledger 量，不 reset
- 钉死 300 look / analysis / lineage / raw / E3 收据 hashes
- 带走 R2 全 0 consecutive；futility 已在 200 说完（**不要**抄 E3 收据里「300 再评 futility」的过期句子）
- `r3_r4_at_300=false`；`r3_r4_at_400=true` 是 **波次结束义务**，训收据本身不发射 R3/R4
- 停在 ART **400**；不自动 look、不自动 E5
- 测试 + Rule 2 `executed_module_digests`；`execution_authorized=false` 直到 owner 签

### 2. Owner 签 E4

E3 授权已在 300 结束。新收据未签前：**不开机、不训、不花 provider。** 签完再 `AUTHORIZE_COMMIT_E4` → Rule 14 commit+push+`ls-remote` → 开机。

### 3. 同一 CPU 窗 — 准备 400 look 收据/launcher（不执行）

另开 look 收据：T3b 双 worker，ckpt720 vs **0400** merge-to-dense，同一 freeze/seed 表，**full_trajectory persist fail-closed**（R3/R4@400 要用）。等训完 + 单独签字再发。

### 4. GPU（两份收据都签了之后，按序）

开机 → 核 ART 0300 同 run root、`HANG_DUMP_SECS=0`、源码 = 刚 push 的 commit → 训 301–400 → **硬停 400** → 单独 look 收据下跑 400 look → analyze+verify（100+200+300+400）→ 选择器更新 → **R3/R4@400** → 再议 E5。

---

## 红线（不要破）

- 不开 T5 / holdout / 401+ / E5
- 不写 `r3_r4_jra_clean=true`
- 不在 300 补做 R3/R4
- 不用 0300 dense 当训练权重
- 不改冻结阈值 / 面板 / seed / 选择器
- 不把 HV 门改成 episode 率来「洗白」晋级
- hostname 换了不卡流程
- Rule 14：commit 后立刻 push，再 `ls-remote` 对 SHA
- 关机必须 orchestrator 手动 `/usr/bin/shutdown`，不要脚本自动关

---

## 工作区

- 主树：`/Users/sunxichen/Projects/agentic-gov` @ `sunxichen/phase6-rl-exp`
- **无残留 worktree**
- E4 门 expert tab 已关；新 orchestrator 自己开 Herdr tab
- CUDA 关着
