# P5-T4 Handoff — E1 完成后交给新 Orchestrator（2026-08-13）

> **SUPERSEDED for next-step authority (2026-08-14).** Step-100 look is done. New orchestrator starts at `phase6/handoff/p5_t4_handoff_look100_complete_to_e2_20260814.md`. Keep this file for E1 audit (fuse, 0060 resume, look-packet P0 list).

> 前 Orchestrator 交接。T4 正式波 **E1（steps 1–100）已 `train_completed`**。你的任务是 **step-100 frozen-dev look 的 CPU 封包 + owner 授权后的 300×K8 双臂评测**，再根据结果让 owner 决定 E2。正式科学结论仍只在 T5/T6。勿从零摸索。

## 现状一句话

E1 训完了（ckpt **0100**，host 已按 SOP shutdown）。**还没有做任何冻结 300-dev 评测。** 两名独立 expert（Sol / Flash）共识：先 CPU 冻 packet，再一次 GPU 窗滚 **ckpt720 + 0100**；这是评估 E1 训练效果的官方窗口，但不是 T5。

## 冻结事实（pin）

| 项 | 值 |
|---|---|
| 分支 | `sunxichen/phase6-rl-exp` @ **`f269351`**（E1 fuse env-only pin；已 push） |
| Membership | `phase6/data/plan030_p5_t3b_members_v1/tasks.jsonl` sha `8fbc21c1…`（train 1800 / **dev 300** / holdout 1000） |
| Holdout | **T4 禁止**（`HOLDOUT_ACCESS_IN_T4=false`） |
| GRPO 起点 | **pre-RL SFT ckpt720**（禁止 C15-FWRP2） |
| Reward | v3 terminal-gated；binding `sr5-final-prepared-pool-k8-v3-r1`；config sha `5482babb…` |
| 判定链 | JRA hybrid + `deepseek-v4-flash` |
| E1 run | `/root/autodl-tmp/agentic-gov-runs/p5-t4/2e3d16996f38-20260812T161331Z` |
| E1 receipt | `2e3d16996f383831917f49fd863ddf5ccb122922a4b76413e009afd3999a5836` |
| E1 终局 ckpt | `…/.art/…/agent-grpo-p5t4e1-2e3d16996f38-20260812T161331Z/checkpoints/0100` |
| `summary.json` | `train_completed`；`cleanup_status=art_close_skipped`（merged NCCL 惯例） |
| 主机 | `ssh autodl_digitalcnzz`（**westb:29799**；容器 `autodl-container-5l8crzl3la-2a89d049`）。E1 结束后已 `/usr/bin/shutdown`，需 owner 再开机 |
| ART python | `/root/autodl-tmp/src/OpenPipe-ART-main/.venv/bin/python`（有 `art`）。**不要**用 `vllm_runtime/.venv` 跑 train |
| 训练拓扑 | ART dedicated：GPU0 trainer+sim，GPU1 agent，`ART_ROLLOUT_WEIGHTS_MODE=merged`，NLI CPU |

## E1 波次发生过什么（审计必须写进 look receipt）

1. 首次 launch 后 **segfault rc=139** @ gather ~step 5；同一 RUN/ART resume，ckpt 0005/0006。
2. **step 60 A-class fuse 误杀**：5/64 format≡HV（parser 双计，4/5 一个 group）。两份 fuse consult 判 **LIKELY_FALSE_POSITIVE**。`PHASE6_FUSE_PROBE_ENABLED=0` + consecutive=2 违反已冻 T4 合同（5% 只该 alert/probe）。
3. Owner 授权 **只改 env 续训**：`CONSECUTIVE=1e6`，`PROBE=1`，probe n=60 / 阈 0.116。exact-manifest **val 为空 → probe skip 继续**。从 **ckpt 0060** 续到 100。
4. 完成 note：`evidence/e1_completion_note.json`。旧 `e1_scientific_fuse_stop_note.json` 的 `do_not_resume` **必须书面 supersede**，否则审计会留下假“科学停训”。
5. 已知缺口：exposure ledger 缺 crash-boundary 一行（CPU 可从 log+manifest 补）；fuse/grad-guard 状态在 resume 时重置。

## 两份 step-100 expert 共识（已落地）

| 文件 | 模型 |
|---|---|
| `research-proposal/expert-consult-p5-t4-e1-step100-devlook-sol-20260813.md` | Pi / droidproxy gpt-5.6-sol |
| `research-proposal/expert-consult-p5-t4-e1-step100-devlook-flash-20260813.md` | Pi / opencode-go deepseek-v4-flash |
| Brief | `research-proposal/expert-brief-p5-t4-e1-step100-devlook-20260813.md` |

**共识（按此执行，勿重开科学争论）：**

1. Look = 冻结 **300 dev × K=8**，双臂 **ckpt720（step 0）+ 0100（step 100）**，task-level 配对 Δ，family-clustered bootstrap。
2. 一臂 2400 ep；**baseline 从未滚过** → 这次要 **4800** 新 episode（单独预算，不计入 E1 6400）。
3. **这是 T4 内评估 E1 效果的正确窗口**；能报描述性 Δ、0100 的 HV/format **promotion-ineligibility**、R2 **第一次** look。
4. **不能**声称：held-out 泛化、D-P5-2 PASS、well-rounded 毕业、T5 候选、100 步科学天花板。
5. R2 红事件要 **同一终局连续两次 full look** 才 hard pause → **单次 step-100 红 = MONITOR**，不能单独停 E2。
6. Futility 只在 **200**。Selector 候选地板 **step ≥ 200** + R3/R4。
7. **不要**把 0059/0060 塞进主 look（未预注册；浪费 2400 ep；开 multiplicity）。fuse 诊断用 train ledger/history，CPU 即可。
8. **先 CPU 封包，再一次 GPU 窗。现在不要开机。**
9. **没有**现成的 T4 300×K8 配对 look driver。`plan030_p5_t4_monitor.py` 只消费 `p5_t4_look_delta` fixture。E1 launcher 只训。
10. 必须冻：per-request **episode seeds**（R2 pin `ckpt720_K8_frozen_task_episode_seeds` 还没有文件）；T3b 的 `episode_seed` **执行器没消费**，不能当 baseline。
11. HV/format 的 K8→task 聚合（any-of-8 vs 比率）**GPU 前必须冻死**，不能看完 0100 再选。
12. E1 receipt **没有** dev-look 预算行；需要新 owner receipt：`phase_E1_look_step100=true`，E2/T5/holdout=false。

**唯一实质分歧（新 Orchestrator 必须在 packet 里写死，勿拖到 GPU-on）：**

| | Sol | Flash |
|---|---|---|
| Look 拓扑 | **纯 eval**：T3b 式双 worker（每卡 agent+sim），一臂一跑；**0100 离线 merge 成 dense** 再评 | **与训练相同** ART dedicated + merged serving |
| 墙钟 | 4800 ep 授权窗 **~6h**（规划 3–5h） | **~2.5–3h** |
| 调停预算 | 双臂 ceiling **1万 calls / ¥10** | **8000 calls / ¥8** |

**交接建议（写进 packet 时的默认）：** pairing hygiene 倾向 Flash（look 必须与 train 同 judge/sim/sampling/serving 语义）；若 ART merged eval 的 0100 服务路径在 CPU 预检里证不清，退回 Sol 的 **merge-to-dense**。两种都禁止 T3b **训练**布局，禁止 PipelineTrainer 无 drain。墙钟/调停取 **更宽的 Sol 上限** 做 receipt ceiling，用 smoke 校准后再拒跑（Rule 5）。

## 明确下一步（按序，CPU → owner → GPU）

### A. CPU-only（主机保持关机）

1. **治理收口**：supersede `do_not_resume`；CPU 补 crash-boundary ledger 行；把 E1 `summary.json` / history / ledger / completion note **sync 进 repo evidence**（host 开机后也可在 GPU 窗开头做，但草稿先写）。
2. **P0-1 冻 look 表面**：300-dev skeleton + **2400 episode schedule + 被 runtime 真正消费的 seeds**；12×25 / 100/终局 fail-closed 校验。
3. **P0-2 冻 schema**：`p5_t4_look_delta` 行；K8 聚合；HV/format 推断单位；bootstrap seed **20260609** / n=2000。
4. **P0-3 look driver + launcher**：`plan030_p5_t4_phase_look.py` + `launch_p5_t4_phase_look.sh --execute-look`，双 env + owner receipt 门（照抄 E1 launcher 结构）。输出能被 `python -m phase6.plan030_p5_t4_monitor analyze-looks` 吃进去。
5. **P0-4 服务 0100**：量 ART adapter tree；二选一写死（merged vLLM **或** 离线 merge dense）；lineage receipt 绑回 0100；失败不得 silently 掉回 ckpt720。
6. **P0-5 16 或 64 ep 全路径 smoke**（再 4800）。
7. **P0-6 packet + receipt 草稿**：dev 4800 ep；调停 ceiling 取宽；wall ≤6h；`t5_holdout=false`；`E2=false`；禁 extra ckpt / extra seed / 看完再改阈。

### B. Owner 签字后再开机

一次 2×4090 窗：

1. 量 ckpt720 + 0100 tree sha（`atomic_hash_bound` 未验证前不要写 true）。
2. 滚 arm A ckpt720 300×K8 → arm B 0100 300×K8（同一 seed 表）。
3. CPU `monitor analyze-looks` + `verify`。
4. 报告：aggregate / 终局 / 12 cell Δ；HV/format eligibility；R2 第一次观察；train 侧 54–60 vs 61–100 format 漂移（CPU，无新 rollout）。
5. **正常结束也 `/usr/bin/shutdown`**（沿用 E1 SOP）。

### C. 然后才是 E2（另 receipt）

Look 完整 + E1 lineage 干净 + 无 identity/split/JRA/leak → owner 可签 E2（101–200）。  
0100 因 HV/format **ineligible 仍可 E2**（后来 ckpt 可恢复）。  
单次 R2 红 **不挡 E2**。  
E2 末才有 futility@200 + R3/R4。

## 禁止

- T5 / holdout / 把 look 写成 D-P5-2
- 未授权就开 E2 或继续训 101+
- 把 0059/0060 塞进主 300-dev look
- 复用 T3b probe 轨迹当 step-0
- 只开 `PROBE=1` 却保留 consecutive=2 当 train kill（E1 后半已用 1e6 绕开；真正改 `_check_a_class` 是 E2 前可选，非 look P0）
- GPU 空转等 review（Rule 4）
- commit 后不 push（Rule 14）

## 经验（别踩）

- SSH：克隆机会换 **HostName/Port**；当前 westb **29799**。代理开着时 SSH 会挂。
- Train python 必须是 ART **`.venv`**，不是 `vllm_runtime/.venv`。
- NLI 要 hardlink/copy 进 source tree，symlink 会 `repo_relative` 失败。
- vLLM `TMPDIR` 必须短（`/tmp/p5t4e1`），AF_UNIX 107 字符。
- `VLLM_WORKER_MULTIPROC_METHOD=spawn`。
- merged 成功后 ART close 可 hang → `PHASE6_SKIP_ART_CLOSE_ON_SUCCESS=1`。
- 长训可能 segfault：同一 RUN/ART resume，别当科学失败。
- Rule 2：receipt 绑 **executed module digests**，不是只绑 commit。
- 最多 3 并发 worker；brief 自包含。

## 新 Orchestrator 第一周建议切片

| 序 | 工作 | 依赖 |
|---|---|---|
| 1 | 读本 handoff + 两份 look consult + fuse consult + `plan030_p5_t4_{contract,monitor}.py` | — |
| 2 | CPU：look freeze + seed 文件 + 测试 | 1 |
| 3 | CPU：look driver/launcher + 0100 服务身份 | 2 |
| 4 | Owner look receipt | 3 |
| 5 | 开机：smoke → 4800 look → analyze → shutdown | 4 |
| 6 | Owner E2 决策（你准备 receipt，不自动 launch） | 5 |

## 关键路径

```
contract.py / monitor.py          ← 已有 CPU 分析器
phase_e1 训练                     ← DONE
phase_look freeze + driver        ← 你来做（P0）
owner look receipt                ← 闸门
GPU 720+0100                      ← 一次窗
owner E2 receipt                  ← 下一闸门
```
