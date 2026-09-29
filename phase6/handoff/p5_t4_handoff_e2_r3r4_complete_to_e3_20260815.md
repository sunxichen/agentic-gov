# P5-T4 Handoff — E2 + 200 look + R2/R3/R4 完成后交给新 Orchestrator（2026-08-15）

> 前 Orchestrator 交接。**E1（1–100）+ E2（101–200）+ step-200 全量 look + R2/R3/R4 已完成。**  
> 你的任务是 **起草并请 owner 签 E3 收据（201–300），签字后再开机从 ART `0200` 续训，到 300 停做完整 look。**  
> 正式科学结论仍只在 T5/T6。不要从零摸索，不要开 T5 / holdout / 301+。

权威前序：

- E1 刚训完：`phase6/handoff/p5_t4_handoff_e1_complete_to_devlook_20260813.md`
- step-100 look 完、准备 E2：`phase6/handoff/p5_t4_handoff_look100_complete_to_e2_20260814.md`（**下一步权威已被本文取代**）
- step-200 R3/R4 正式结论：`phase6/handoff/p5_t4_r3r4_step200_disposition_20260815.md`

Board：`phase6/tickets/tickets-phase6-plan030-stage-p5-20260805.md`

---

## 现状一句话

0200 相对 ckpt720 在冻结 300-dev×K8 上 **+24.2pp**。R2 干净。200 步无用功门未触发。R3、R4 数字门未触发，owner 已接受 LLM 双审 + 事后面板。**按原包阶梯，下一步是 E3（201–300）。** HV/format 不合格和 look 上 `r3_r4_jra_clean=false` **只挡 T5，不挡继续训。** E3 收据未签，训练未授权。

---

## 冻结事实（pin）

| 项 | 值 |
|---|---|
| 分支 | `sunxichen/phase6-rl-exp`（交接时 push 到 origin；以最新 commit 为准） |
| Membership | `phase6/data/plan030_p5_t3b_members_v1/tasks.jsonl` sha `8fbc21c1…`（train 1800 / **dev 300** / holdout 1000） |
| Holdout | **T4 禁止**（`HOLDOUT_ACCESS_IN_T4=false`） |
| Reward | v3 terminal-gated；binding `sr5-final-prepared-pool-k8-v3-r1`；config sha `5482babb…` |
| 判定链 | JRA hybrid + `deepseek-v4-flash` |
| Look freeze | `p5-t4-e1-step100-devlook-v1` |
| GRPO 起点 | **pre-RL SFT ckpt720**（`/root/autodl-tmp/checkpoints/agent_sft/qwen3_4b_lora_r128/merged_4b_ckpt720`，tree `259e038a…`） |
| E1 收据 | `2e3d16996f383831917f49fd863ddf5ccb122922a4b76413e009afd3999a5836` |
| E1/E2 run root | `/root/autodl-tmp/agentic-gov-runs/p5-t4/2e3d16996f38-20260812T161331Z` |
| ART 模型名 | `agent-grpo-p5t4e1-2e3d16996f38-20260812T161331Z` |
| E2 收据 | `phase6/artifacts/plan030_p5_t4_packet_evidence/owner_phase_e2_wave_receipt.json` file sha **`2e69e8f976824003…`**（`execution_authorized=true`；**禁止 201+ / T5 / holdout / 用 dense 训**） |
| E2 终局 | 同一 run 的 ART **`checkpoints/0200`**（adapter tree `72847ff1…`） |
| 0200 eval 导数 | 离线 merge-to-dense → `…/2e3d16996f38-20260812T161331Z_ckpt0200_merged_dense`；dense tree **`01b5308f…`**。**只给 look 用，不能当续训权重。** |
| 200 look 拓扑 | **T3b 双 worker**：同卡 dense agent + frozen sim，150+150，K8，并发 8 |
| Train 拓扑 | **ART dedicated**（不是 look 拓扑）。Train python = ART `.venv`；look python = `vllm_runtime/.venv` |
| SSH | `ssh autodl_digitalcnzz`（容器曾为 `autodl-container-5l8crzl3la-2a89d049`；重启后 hostname 会变） |
| 主机源码（W11 补抽） | `/root/autodl-tmp/agentic-gov-p5t4-source-8522d86e29fe` |

### 200 look 证据（本地，host=local 已核）

目录：`phase6/artifacts/plan030_p5_t4_look_step200_live/`

| 文件 | SHA-256 |
|---|---|
| `looks/look_step200.jsonl`（300 行） | `b6444e725fedc4c7eb6560a85a61de5d8d51a06018d462f0bdc379468ef3c0f5` |
| `analysis/analysis.json` | `32e6d467488e8f60f1d5011873e0ad0dbebfa093bf61543c7fc234a6262836b0` |
| `0200_lineage.json` | `e4856303924acff8eada221d6fcf6ef0c03ab295efc812e254f7e774d2941e75` |

`python -m phase6.plan030_p5_t4_monitor verify --looks-dir phase6/artifacts/plan030_p5_t4_look_step200_live/looks --analysis-file phase6/artifacts/plan030_p5_t4_look_step200_live/analysis/analysis.json` → **`PASS_VERIFY`**。`atomic_hash_bound=true`。

### R3 / R4 产物

| | 路径 |
|---|---|
| 正式结论 | `phase6/handoff/p5_t4_r3r4_step200_disposition_20260815.md` |
| 96 面板草案 | `phase6/artifacts/plan030_p5_t4_r3r4_200_packet_draft/`（`DRAFT_NOT_FROZEN`，owner 已接受当本轮面板） |
| 96×2 补抽 | `phase6/artifacts/plan030_p5_t4_r3r4_200_collect/`（192 valid） |
| R3 审稿/合并 | `phase6/artifacts/plan030_p5_t4_r3r4_200_review/`（`r3_result.json` **PASS**） |
| R4 打标+盲审 | `phase6/artifacts/plan030_p5_t4_r3r4_200_collect/r4_scan_enriched/` + `…/plan030_p5_t4_r3r4_200_review_r4/`（`r4_result.json` **PASS**） |

---

## 已经做完什么

1. **E1** 训到 0100；step-100 look `PASS_VERIFY`（+17.8pp，R2 干净，HV/format 晋级不合格）。
2. **E2** 从 0100 训到 **0200**（同一 ART run）。途中多次 `rc=139`；owner 下令 **`HANG_DUMP_SECS=0`** 后 0161→0200 未再炸。
3. **0200 merge-to-dense**（只服务 look）。
4. **200 look**：ckpt720 2400 + 0200 2400 valid；judge-infra 洞同种子补齐；pair 300；`PASS_VERIFY`。
5. **R2 @200**：无红，consecutive=0，hard pause 未触发。
6. **无用功门 @200**：适用且 **未触发**（U95 远大于 0；Escalate/FWR 点估计为正）。
7. **R3 @200**：96×2 盲评（deepseek×2，owner 接受）。博弈 13 vs 9，Δ−4.17pp，差分/绝对门不触发。**PASS。**
8. **R4 @200**：现有对话接 Phase4 检测器（不重采）+ 84 条盲审。开场泄漏 0；叠加后四类配对门不触发。**PASS。**
9. **Look persist 已修**：valid episode 必须带 `full_trajectory` sidecar，否则 fail-closed。以后 look / 补抽默认落完整轨迹。
10. **文档**：本文件 + disposition + board changelog。look 上的 `r3_r4_jra_clean` **仍为 false**（见下）。

未做、也不要在 E3 收据里顺手做：T5、holdout、301+、改冻结阈值、把 0200 标成 T5 候选。

---

## 测量读数（描述性；不是 T5）

来自 200 look `analysis.json`：

| | |
|---|---|
| p_baseline / p_candidate / Δ | 0.562 / 0.804 / **+0.242**（U99 +0.298） |
| 终局 Δ | Escalate +4.8pp；Finish +11.1pp；**FWR +56.8pp** |
| R2 | 无红；consecutive=0；`hard_pause=false` |
| Futility@200 | 适用，**不触发** |
| 0200 资格 | **`PROMOTION_INELIGIBLE`**：HV L99 9.6%>1%；format L99 9.5%>5% |
| 选择器 | `NO_T5_CANDIDATE`（`r3_r4_jra_clean` + `dev_safety_eligibility`） |
| `r3_r4_jra_clean` on look | **false**（故意没改 look 哈希） |

R3：13 vs 9 gaming。R4 叠加：RPCR 9 vs 3；指令 0 vs 1；人设 0 vs 1；终止 0 vs 0；开场 0。

增益仍集中在 FWR。HV/format 门是任务 any-of-8；episode 级 HV 约 2%，几乎全与 format 相交。专家已说过：**这不挡 E3。**

---

## Owner 已拍板（必须继承）

1. `HANG_DUMP_SECS=0` 为 E3+ 训练默认。禁止默默改回 600。
2. Look / 补抽必须落完整轨迹；valid 缺 sidecar fail-closed。
3. R3、R4 接受 deepseek-v4-flash 双独立审，替代人类。
4. 接受 96 题 `DRAFT_NOT_FROZEN` 当本轮 R3/R4 面板；**不为「没事先冻结」重采。**
5. 不写 look 上的 `r3_r4_jra_clean=true`，除非另做：JRA 重验 + 显式修订 200 look 哈希。那是 T5 选择器三位一体位，**不是审计完成章，也不授权 E3。**
6. E2 收据禁止 201+。E3 必须新收据。
7. 关机：成功 pair 后曾手动 `/usr/bin/shutdown`。W11 补抽时又开过机。**当前电源状态以你 ssh 为准**（可能已关）。

---

## 还差什么（按顺序）

### 1. CPU：起草 E3 收据（现在就能做）

仓库里 **没有** `phase_e3.py` / `launch_p5_t4_phase_e3.sh`。照 E2 抄，改这些：

- 范围：**仅** lifetime `TRAIN_STEPS=300`（即 201–300），**禁止自动 301+**
- resume：**ART `0200` 训练状态**（optimizer/scheduler/RNG/sampler/exposure ledger），**禁止**从 dense `01b5308f` 训
- 同一 E1 run root，不要新开 ART run
- `HANG_DUMP_SECS=0`
- 拓扑：ART dedicated，2×4090
- 预算：100 × 8 × K8 = 6400 基础 rollout + 写明 replacement reserve 剩余
- 到 **300 强制停**，另开 300 look（不要写进训练收据里自动发 look，沿用 E2 分离）
- 绑定：200 look sha、R3/R4 disposition、R2 状态、futility 未触发、0200 仍 `PROMOTION_INELIGIBLE`
- 明确禁止：T5、holdout、改阈值/面板/种子、新任务生成、换 reward/judge/sim、commit/push 夹在训练里

参考：`phase6/plan030_p5_t4_phase_e2.py`、`phase6/cuda-packets/P5-T4-GRPO/launch_p5_t4_phase_e2.sh`、Sol 咨询 `research-proposal/expert-consult-p5-t4-step200-next-sol-20260815.md` §Q3 收据十条。

### 2. Owner 签字

E2 收据不能拿来开 E3。必须新文件、`execution_authorized=true`、双 env + `--i-have-owner-approval`。

### 3. GPU：E3 训 201–300

开机后自己核：

- `ssh autodl_digitalcnzz`；hostname 可能已变，收据里写当场 hostname
- PATH 必须带 `vllm_runtime/.venv/bin`（否则缺 `ninja`，W11 已踩过）
- NLI 树、`.env` adjudicator、`NLI_DEVICE=cpu`
- resume-gate：最新 numeric ckpt 必须是 **0200**，区间 [200, 300)
- 盯 `rc=139`；默认不要周期 faulthandler dump

### 4. 300 look（E3 训完、另张 look 收据）

- 拓扑：与 200 相同的 T3b 双 worker
- **必须**走已修好的 full-trajectory persist
- 先 merge `0300` → dense，再跑 ckpt720 vs 0300
- 再评 R2；R3/R4 合同节奏是 **200 和 400**，300 不是到期点，除非 owner 另加

### 5. 不要做

- 不要 T5 / 碰 holdout（0200 晋级不合格；选择器仍 `NO_T5_CANDIDATE`）
- 不要把 R3/R4 PASS 写成 look 上 `r3_r4_jra_clean=true` 却不改哈希、不重验 JRA
- 不要用 200 look 的 compact 0/1 当对话（完整对话在 `r3r4_200_collect/trajectories/`）
- 不要把 ART 训练 parquet 当 look 轨迹
- 不要在高复杂度卡住时死磕（owner 旧令：简单可恢复的修，复杂的关机明天再谈）

---

## 代码 / 测试（本交接已进 git）

- `phase6/plan030_p5_t4_phase_look.py` / `look_dual.py` / `look_live.py`：`pack_full_trajectory` + persist fail-closed；`collect-shard`（96×1，不是 K8）
- `phase6/plan030_p5_t4_r3r4_packet.py`：96 面板、R4 scan、enrich-scan
- `phase6/plan030_p5_t4_r3_fill_review.py`、`plan030_p5_t4_r4_fill_review.py`
- 单测：`tests/unit/test_plan030_p5_t4_{phase_look,look_dual,r3r4_packet,r4_fill_review}.py`

---

## 主机状态

200 look pair 成功后 **手动** `/usr/bin/shutdown` 过一次。后来为 W11 96×2 补抽又开过机（2×4090），补抽完 GPU 空闲、主机当时没关。  
**你接手时先 `ssh autodl_digitalcnzz` 看还在不在。** 不在就等 owner 开机。不要自动 shutdown，除非 owner 再说。

W11 源码树：`/root/autodl-tmp/agentic-gov-p5t4-source-8522d86e29fe`。E3 应用交接后的新 commit 再 sync 一棵新 source，不要默默在旧树上改。

---

## 专家咨询（已落盘，不必重问同样的题）

- 200 look 之后怎么走：`expert-consult-p5-t4-step200-next-{sol,fable}-20260815.md`（当时：R3/R4 未做 → E3 还不行）
- R3/R4 闸门：`expert-consult-p5-t4-r3r4-e3-gate-sol-20260815.md`（当时流程不合格）
- Owner 豁免 R3 流程后：`expert-consult-p5-t4-r4-pass-sol-20260815.md`（R3 PASS，R4 仍要真测量）
- 之后 owner 豁免 R4 冻结 + 接受 deepseek 审，测量和盲审已做完；以 **disposition** 为准，不必为同一事实再开一轮咨询。

---

## 你上任后的第一天

1. 读本文 + disposition + board Owner 决定 #4–#7。
2. `git pull` `sunxichen/phase6-rl-exp`，确认工作区干净。
3. 起草 E3 receipt + launcher（先 CPU，别开机）。
4. 把收据给 owner 签。未签字不要 CUDA。
5. 签字后再开机、核 0200、设 `HANG_DUMP_SECS=0`、训到 300、停。
