# P5-T4 Handoff — step-100 look 完成后交给新 Orchestrator（2026-08-14）

> **SUPERSEDED for next-step authority.** E2 + 200 look + R2/R3/R4 are done. Current handoff: `phase6/handoff/p5_t4_handoff_e2_r3r4_complete_to_e3_20260815.md`. Keep this file for the step-100 look pins.

> 前 Orchestrator 交接。**E1（steps 1–100）+ 冻结 300-dev × K=8 双臂 look 已测完并 `PASS_VERIFY`。** 你的任务是 **CPU 收口 + 起草 E2（101–200）continuation receipt，等 owner 签字后再开机训。** 正式科学结论仍只在 T5/T6。勿从零摸索。

权威前序交接（E1 刚训完、look 尚未跑）：`phase6/handoff/p5_t4_handoff_e1_complete_to_devlook_20260813.md`。本文取代它对「下一步」的权威；E1 审计事实仍以那份为准。

## 现状一句话

ckpt720 vs 0100 的 step-100 look **完整、已 verify**。聚合 Δ **+17.8pp**，R2 **无红**，0100 因 HV/format **PROMOTION_INELIGIBLE**。两份独立 expert（Sol / Fable，2026-08-14）共识：**可以签 E2，门本身没算错，但「0100 不安全 / 14% 格式烂」读法过重。** 主机已 SOP shutdown。**E2 / T5 / holdout 均未授权。**

## 冻结事实（pin）

| 项 | 值 |
|---|---|
| 分支 | `sunxichen/phase6-rl-exp` @ **`d7ea2da75477040513fff900413e786d8fff35e3`**（Rule 14：local = `origin/sunxichen/phase6-rl-exp`） |
| Membership | `phase6/data/plan030_p5_t3b_members_v1/tasks.jsonl` sha `8fbc21c1…`（train 1800 / **dev 300** / holdout 1000） |
| Holdout | **T4 禁止**（`HOLDOUT_ACCESS_IN_T4=false`） |
| Reward | v3 terminal-gated；binding `sr5-final-prepared-pool-k8-v3-r1`；config sha `5482babb…` |
| 判定链 | JRA hybrid + `deepseek-v4-flash` |
| Look freeze | FREEZE_SHA `59c08f963d2f7c7c528a67a99346e67f9d1c139b6a869c546388067b3d70d7f8` |
| Look receipt | `owner_phase_e1_look_step100_receipt.json` file sha `f2a05dcd…`（`phase_E1_look_step100=true`，E2/T5/training=false） |
| E1 run | `/root/autodl-tmp/agentic-gov-runs/p5-t4/2e3d16996f38-20260812T161331Z` |
| E1 receipt | `2e3d16996f383831917f49fd863ddf5ccb122922a4b76413e009afd3999a5836` |
| E1 终局 ckpt | 同上 run 的 ART `checkpoints/0100`（adapter tree `419908fe93f0…`） |
| 0100 eval 导数 | 离线 merge-to-dense → `…/2e3d16996f38-20260812T161331Z_ckpt0100_merged_dense`；dense tree `1190ed48…`；base ckpt720 `259e038a…` |
| Look 产物（本地） | `phase6/artifacts/plan030_p5_t4_look_step100_live/` |
| 主机 | `ssh autodl_digitalcnzz`（westb **29799**；容器 `autodl-container-5l8crzl3la-2a89d049`）。证据同步后已 `/usr/bin/shutdown` |
| Look 拓扑 | **eval dedicated**：GPU0 frozen sim only `SIM_GPU_UTIL=0.50`；GPU1 一份 agent dense vLLM util 0.70 / 并发 64；一次一臂；NLI CPU |
| Look python | `vllm_runtime/.venv`。**Train 必须用 ART `.venv`** |

### 已同步证据哈希（host = local）

| 文件 | SHA-256 |
|---|---|
| `looks/look_step100.jsonl`（300 行，文件字节） | `e9d8570263b45400f54e4d151c79c9e31d4c408e81e88beb782843eeef8c2f86` |
| analysis 内 `looks_sha256`（**解析后行**，不是文件字节） | `26ec7dfb56e2ba87600529a2ed2810ef358d20e01294028a8255b80e7622deb5` |
| `analysis/analysis.json` | `fef7956dd1e32744813997e3c18b3ddeda4774350336270553ab4e2ece672469` |
| `raw_episodes/arm_ckpt720_episodes.jsonl` | `ec3a67469806b6eee101e414b2941a057ff0e2871a34ef0dcaf03a2970f51930` |
| `raw_episodes/arm_0100_episodes.jsonl` | `bffc0b6abed4de4428f2f837a71c9a6f60109093bc882411747f521d24aaeba3` |
| `0100_lineage.json` | `1f8d4649dfa69712c281fdd8e5c9d44ecf34ca5f2493553d557a4f3066136db1` |

`python -m phase6.plan030_p5_t4_monitor verify --looks-dir phase6/artifacts/plan030_p5_t4_look_step100_live/looks --analysis-file phase6/artifacts/plan030_p5_t4_look_step100_live/analysis/analysis.json` → **`PASS_VERIFY`**。

## 这一窗做完了什么

1. **Look CPU packet**（已在 `4efa8b2` / `becfcf4`）：freeze + driver + launcher + owner look receipt。
2. **Live 路径**（本轮落地、随本 handoff 提交）：`plan030_p5_t4_look_live.py`；Rule 8 逐条 JSONL + `episode_id` resume + `arm_<arm>.progress.json`。
3. **GPU 测量**：smoke 16/16 → 全量 720（2400 valid）→ 0100（2400 valid）。第一轮 12 条 `JUDGE_INFRA_FAILURE`（多数 P-02 `RuntimeError`）未计分，按原 seed 重跑后补齐。最后一条 `p5t3b_rent_fwr_L1_d_001_06:0`（N1-04 `ValueError`）同 seed 再跑一次成功。
4. **Pair + analyze**：300 任务，bootstrap 2000 / seed 20260609。
5. **证据拉回 + 主机关机。**

未提交进 git 的主机大 log / adjudicator cache 不在本仓库；判定输入是上面的 JSONL + analysis。

## 测量读数（描述性；不是 T5）

来自 `analysis.json`（family-clustered）：

| | |
|---|---|
| p_baseline / p_candidate / Δ | 0.568 / 0.747 / **+0.178**（U99 +0.222） |
| 终局 Δ | Escalate +6.3pp；Finish +3.0pp；**FWR +44.3pp** |
| R2 | 无红事件；consecutive=0；`hard_pause=false` |
| Futility | `applies=false`（200 才评） |
| 0100 资格 | **`PROMOTION_INELIGIBLE`**：`dev_hv_ineligible` + `dev_format_ineligible` |
| 任务 any-of-8 | HV 14%、format 14%；L99 ≈ 9.3% / 9.4% |
| `is_terminal` / `r3_r4_jra_clean` | false / false（step 100 正确） |
| look 行 `atomic_hash_bound` | **false**（lineage 文件是 true — 记账缺口，见下） |

Finish 格接近零或略负（abq/pur/rent Finish −0.5 到 −2pp）。增益几乎全在拒答格。

### HV/format 诊断（orchestrator 亲验 raw JSONL）

| | ckpt720 | 0100 |
|---|---|---|
| episode format | 22/2400 = 0.92% | 44/2400 = **1.83%** |
| episode HV | 25/2400 = 1.04%（3 条 HV-only） | 44/2400 = 1.83% |
| HV ∩ format | 22 | **44（HV-only = 0）** |
| 任务 any-of-8 HV | 24/300 = 8% | 42/300 = 14% |
| 任务 any-of-8 format | 21/300 = 7% | 42/300 = 14% |

0100 的 HV 与 format **是同一批 44 条**。`hard_violation.py` 把 parse/信封失败同时打成 HV+format。ckpt720 **自己按同一 HV 门也会 ineligible**（任务 8%）。14% 是「8 次里至少一次」的任务暴露率，不是 14% episode。

## 两份 E2-gate expert 共识（已落地）

| 文件 | 模型 |
|---|---|
| `research-proposal/expert-consult-p5-t4-e1-look100-e2-gate-sol-20260814.md` | Pi / droidproxy gpt-5.6-sol high |
| `research-proposal/expert-consult-p5-t4-e1-look100-e2-gate-fable-20260814.md` | Droid interactive / claude-fable-5 high |
| Brief | `research-proposal/expert-brief-p5-t4-e1-look100-e2-gate-{sol,fable}-20260814.md` |

**按此执行，勿重开科学争论：**

1. **E2 = YES，with caveats。** 新 receipt，只授权 101–200。0100 ineligible **不挡** E2。
2. **冻结 gate 不是 false positive**（any-of-8 + L99 算对了）。**「0100 不安全 / 14% episode 格式烂」是误读。** 有真实、温和的 format 变差（约 +0.8pp/episode）；HV 在 0100 上没有独立非 format 事件。
3. **不要改冻结 monitor / 阈值 / 分母**，不要为翻盘重跑这 44 条。
4. **E2 必须 resume ART 0100 训练状态**（权重+opt+LR+RNG+sampler/ledger），**不要**从 merge dense 接着训。dense 只是 eval 导数。
5. **200 必须做**：满盘 look、futility owner gate、R3、R4。缺 futility look = 未评，不是 pass。
6. step 100 无 R2 红 → 200 即使第一次红也只是 MONITOR，构不成「连续两窗」。
7. 0100 **不得**进 T5 selector。

**必须在 E2 / step-200 look 前修的记账（不改科学门）：**

1. look 行 `atomic_hash_bound=false`，lineage 已 `true`。200 起 selector 会因这个 plumbing 误杀合格 ckpt。要把已验证的 lineage 写进 look 行。
2. `0100_lineage.json` 的 `merge_api` 仍是 CPU smoke 模板句（`fake_merge_dense … never loads 4B`），与 `merge.log` 的真 merge 矛盾。
3. 建议 200 起 **附加** sidecar：被打标 episode 的 judge reason / 文本。不要改 monitor 的 0/1 字段。

## 明确下一步（按序）

### A. CPU-only（主机保持关机）

1. 读本 handoff + 两份 2026-08-14 consult + `plan030_p5_t4_{contract,monitor,look_freeze}.py`。
2. 台账：step-100 完成、R2 干净、0100 ineligible 保留。
3. 修记账 1–2（atomic_hash_bound 接线 + lineage `merge_api`）；可选准备 200 的 attribution sidecar 规格。
4. **起草 E2 continuation receipt**（不要自己 launch）：
   - `phase_E2` / steps 101–200 only；T5/holdout/training-beyond-200 = false
   - resume 绑 ART 0100 adapter `419908fe…` + 完整 opt 状态；run root `2e3d16996f38-20260812T161331Z`
   - 6400 train rollouts + 另列 200-look 4800 ep + R3/R4 192×2
   - 写明 E1 末 fuse env（consecutive A-class 不直接杀）是 **授权语义**，不是偷偷继承
   - 绑 step-100 analysis sha `fef7956d…` 与 0100 ineligible
   - 阈值声明：看完 100 的结果后 **没有**改门
5. 可选：E1 crash-boundary exposure ledger（前序 handoff 就欠着，仍是 CPU）。

### B. Owner 签 E2 receipt 后再开机

一次窗：E2 训 101–200 → 停 → step-200 look（同一 freeze/seeds/拓扑）+ futility + R3/R4 → shutdown。  
**不要**在 E1 look receipt 下开训。

### C. 然后才是 200 之后 / T5

Selector 地板 step ≥ 200 + R3/R4 clean + atomic hash + 该 ckpt 自己的 dev HV/format。T5 仍是唯一正式科学判定。

## 禁止

- T5 / holdout / 把 +17.8pp 写成 D-P5-2 或 well-rounded 毕业
- 未签 E2 receipt 就训 101+
- 从 dense merge 接着 GRPO
- 改 any-of-8 / L99、或重跑 44 条去「修好」ineligible
- 把 0100 当 T5 候选
- 0059/0060 主 look
- GPU 空转等 review
- commit 后不 push（Rule 14）

## 经验（本窗新踩的）

- Look 必须 **逐条落盘 + resume**。一次 `gather` 整臂再写 = 看不到进度、崩了重来。
- `pgrep -f "run-arm --arm ckpt720"` 会匹配 **监视用 bash**，监督脚本曾空等 ~4h。等进程用 **精确 python pid**。
- eval-dedicated 拆卡比 T3b 双 worker 慢约 40%（~11 vs ~15 ep/min）；200 look 若要改拓扑须 **owner 先拍**，不能看完结果再换。
- 并发 64 已顶 `max_num_seqs=64`；128 in-flight 可能有用，引擎 128 不稳。
- Adjudicator 偶发 `RuntimeError`/`ValueError`；invalid 不得计 0；同 seed 重跑通常能救。N1-04 缺字段会 `ValueError`。
- 主机 SSH 长连接会被掐；监督逻辑必须 **落在主机脚本**，不要只靠本机 monitor。
- Train python ≠ look python。

## 新 Orchestrator 第一周建议切片

| 序 | 工作 | 依赖 |
|---|---|---|
| 1 | 读本 handoff + 两份 E2-gate consult | — |
| 2 | CPU：台账 + atomic_hash_bound + lineage 字串 | 1 |
| 3 | CPU：E2 receipt 草稿 | 2 |
| 4 | Owner 签 E2 | 3 |
| 5 | 开机：E2 101–200 → 200 look / futility / R3 / R4 → shutdown | 4 |
| 6 | Owner 决定 200 之后（你准备材料，不自动续） | 5 |

## 关键路径

```
E1 train_completed                 ← DONE
step-100 look PASS_VERIFY          ← DONE（本文）
E2 receipt                         ← 你来做（闸门）
E2 101–200 + look@200 + R3/R4      ← 一次窗
owner 200 后决策                   ← 下一闸门
T5                                 ← 仍禁止直到单独授权
```
