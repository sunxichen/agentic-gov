# P5-T4 Handoff — 新 Orchestrator 交接（2026-08-12）

> **SUPERSEDED for next-step authority.** E2 + 200 look + R3/R4 are done. Current handoff: `phase6/handoff/p5_t4_handoff_e2_r3r4_complete_to_e3_20260815.md`. Keep this file for T3b→T4 packet pins.

> 前 Orchestrator 交接。T3b 全链已 DONE/ACCEPTED，B4 8/8 PASS。你的任务是 **T4 GPU-E packet**（提交 owner 授权后执行长程 GRPO）。所有冻结事实在此，勿从零摸索。

## 现状一句话

T3b 数据（3,100 任务冻结）+ learnability probe（14,400 episodes 全量 band 图）完成，**B4 kill-point PASS 8/8**——T4 前置门全清，等 owner 授权。

## 冻结事实（pin 清单）

| 项 | 值 |
|---|---|
| 分支 | `sunxichen/phase6-rl-exp`（最新 `a4aa9c9`，本交接前 commit） |
| Membership | `phase6/data/plan030_p5_t3b_members_v1/tasks.jsonl`（内容 sha `8fbc21c1…`；manifest self_sha **`576ed447…`**）——pur×Esc L1 已修复（frozen 45 train / 8 dev / 17 holdout），3,100 任务 |
| 分区 | train 1,800 / dev 300 / holdout 1,000（G10 地板满额：Esc 50 / FWR 100 / Finish 100） |
| Probe freeze r1 | `baf923bc…`（freeze_id `p5-t3b-learnability-probe-1800x8-r1`，`artifacts/.../freeze/`）——wave1 数据绑定它 |
| Probe freeze r2 | `ed50ebbb…`（freeze_id `...-r2`，`artifacts/.../freeze_v2/`）——pur×Esc L1 重测 + wave2 绑定它 |
| Episode 证据 | `data/plan030_p5_t3b_probe_episodes_v1/`：r1_wave1（2,880 行）+ r2（11,600 行）episode_results；pairs 轨迹 gitignore（`pairs_archive/`，sha 清单 `pairs_manifest.json`） |
| B4 终判 | `artifacts/plan030_p5_t3b_learnability_probe_evidence/merged_b4/`（**PASS 8/8**；per-cell learnable：abq Esc 23 / abq FWR 67 / lrq Esc 2 / lrq FWR 92 / pur Esc 9 / pur FWR 19 / rent Esc 34 / rent FWR 30） |
| 判定链 | **JRA hybrid 全程开启**（adjudicator deepseek-v4-flash；T2 勘误后统一链；judge infra 率 0.0%）；reward config sha `5482babb…`（`reward_formula_version="phase6_reward_v3_terminal_gated_outcome"`） |
| GRPO 起点 | **pre-RL SFT ckpt720**（`/root/autodl-tmp/checkpoints/agent_sft/qwen3_4b_lora_r128/merged_4b_ckpt720`）——D-P5-4 冻结契约，**绝不用 C15-FWRP2** |
| 预算/成本 | probe 授权 14,400 episodes（超支 80 已 owner 知悉）；D 生成 receipt 剩 2,144 calls；**T4 训练/cuda/eval/holdout 均未授权**——packet 必须列全 |

## 主机状态（autodl_digitalcnzz，已关机待用）

- 源码 `/root/autodl-tmp/agentic-gov-p5-source`（bundle 同步，origin 是 /tmp/p5-sync.bundle）；venv `/root/autodl-tmp/src/OpenPipe-ART-main/vllm_runtime/.venv/bin/python`（torch 2.11.0+cu128 / vllm 0.20.2）；**ninja 在 venv bin 需 export PATH**；hostname `autodl-container-7a464891ed-4ec95147`（receipt/executor pin）；NLI 模型快照已就位；run root 惯例 `/root/autodl-tmp/agentic-gov-runs/`（r2 原件 `p5t3b_probe_r2_20260811/` 保留）
- SSH 注意：主机重启后 SSH 可能短暂不可达（等 1-2 分钟重试）；用户机器全局代理打开时 SSH/git 会失败

## T4 packet 必须包含（board §Owner gates + expert 已 pin）

1. **checkpoint 选择规则**（保存 cadence、选择标准——board 规划有雏形）
2. **R2 tripwire**（阈值在 packet 冻结；参考 D-P5-4 分层批 + entropy/dev-pass@8 监控；futility：~step 200 无进展即停）
3. **KL/LR schedule**（GRPO 超参、KL 惩罚、learning rate、batch/rollout 编排）
4. **resume 语义**（断点恢复、checkpoint 一致性、失败恢复不重算已审计 step）
5. **episode 预算**：~32,000 rollouts / 4-8 周（board 定价）；分层批策略（learnability band 2-6/8 的任务优先——B4 数据给出了每格难度分布，直接用）
6. **治理**：R3/R4 审计链（JRA 同款 fail-closed）、每步 canary、judge infra >5% 停、owner receipt 每阶段

## 经验（别踩）

- **冒烟先跑（Phase B/C only）**：任何 Phase B/C **episode-path 冒烟**先 8-episode/ shard 验证 pairs 真实写入（Rule 15）。**Phase D 训练不是 dual-shard 布局**——训练用历史 ART dedicated 拓扑（trainer GPU0 / agent GPU1 / merged serving），见 `research-proposal/expert-consult-p5-t4-phase-d-gpu-topology-merged-serving-20260812.md`。B1-B6 全是 review 没覆盖的 episode 路径——review 必须跑通一次全链
- **判定链 fail-closed**：adjudicator 故障不得静默降级（JudgeGuard）；analyzer 的 freeze_sha 行级校验是硬约束（跨 freeze 合并 = `plan030_p5_t3b_probe_merge_analyze.py`，已冻结判据复用）
- **wave 语义**：probe 的 wave1 段 10 条/桶（r1 数据）+ wave2 全量（r2）——新数据用 r2 freeze；旧数据绑定 r1——**不要混 freeze**
- **B4 band 图用途**：每 cell×level 的 learnable/dead/saturated 分布是 T4 分层批的直接输入（`classification_merged.jsonl`）
- worker 纪律：max 3 并发、brief 自包含、orchestrator 亲验、commit 后立即 push（Rule 14）
