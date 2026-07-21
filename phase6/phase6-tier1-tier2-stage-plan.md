# Phase 6 Tier 1 / Tier 2 阶段计划（living document）

> 创建：2026-07-15（此前只存在于 orchestrator 会话中，本文件为其落盘版）
> 维护者：orchestrator；每个阶段状态变化时更新本文件
> 上游：`phase6/spec/spec-phase6-tier1-tier2-rl-effectiveness-20260709.md`（含 Amendment A1–A5）
> 编排：`phase6/phase6-tier1-tier2-herdr-agent-orchestration.md`
> 环境：`phase6/tickets/cuda-server-environment-phase6-tier1-tier2-20260713.md`

## 执行原则

1. 一次只进入一个阶段。每阶段结束提交产物、验证结果、风险与下一阶段
   输入，等待 owner 明确批准后才进入下一阶段。
2. CUDA 严格单 GPU lease；一个执行单元一个短生命周期 Agent
   （`--model grok-4.5 --reasoning-effort high --no-subagents`）；
   Agent 间连续性只靠 commit / packet / manifest / artifact /
   handoff，不靠聊天记忆。
3. 验收口径在 packet 冻结后不得因结果而修改；口径变更只能走 spec
   Amendment 并由 owner 批准，且不追溯改判已完成的 run。
4. 失败的 run 保留全部诊断证据；同单元仅允许不改科学参数的
   operational 重试，其余一律新建执行单元。

## 阶段总表

| 阶段 | 范围 | 环境 | 本阶段 Agent | 退出门 | 状态 |
|---|---|---|---|---|---|
| S0 控制面与基线冻结 | HERDR_ENV、本地/远程 Herdr、Git 状态、Tier 0 integration base、Dev→CUDA 同步路径、packet/handoff 模板 | Dev + CUDA（仅连接与路径，不跑 GPU） | 不启动执行 Subagent | 基线 commit、环境清单、同步与 lease 规则确认 | **done** |
| S1 契约与首批数据 | T1 sidecar contract；T5 hard instances v1 | 仅 Dev | A1(T1)、A3(T5) | T1 单测通过；T5 300–500 条数据及 invariant 通过 | **done** |
| S2 全池诊断与下游开发 | T2 全池 probe；并行开发 T3 pool/sampler、T6 hard val、T7 manifests | Dev + CUDA | Dev：A2/A3/A4；CUDA：`cuda-t2-probe` | 正式 sidecar、Escalate 三岔结论；T3/T6/T7 Dev 产物验证通过 | **done**（ledger：`handoff/`，commit `c99318d`） |
| S3 Tier 1 前置验证 | T3 smoke → T7 hard probe → T6 baseline eval → T4 B1，GPU 严格串行 | Dev + CUDA | `cuda-t3-smoke` → `cuda-t7-hard-probe` → `cuda-t6-baseline-eval` → `cuda-t4-b1` | T3 生效；新实例分桶完成；双 val baseline 完成；B1 drop rate 等门槛通过 | **executed, rejected**（T3/T7/T6 accepted；T4 三项失败；ledger：`handoff/handoff-phase6-s3-acceptance-20260715.md`，commit `65b0792`） |
| **S3-R T4 recovery** | RCA 落地：R1 drop 口径修正 → R2 池重组 learnability-v2 → R3 s=1 复检 → T4-R B1-R 15 步 → R5 step-7 取证 | Dev + CUDA | Dev：R1/R2/R5；CUDA：`cuda-r3-edge-reprobe` → `cuda-t4r-b1r` | `tickets-phase6-s3r-t4-recovery-20260715.md` 的 S3-R 退出门全勾 | **executed, rejected**（R1/R2/R3/R5 accepted；T4-R 15/15 完成，但 overall drop、late residual retention、单步 skip concentration 三门失败；ledger：`handoff/handoff-phase6-s3r-acceptance-20260716.md`） |
| **S3-R2 T4-R recovery** | 独立 RCA 落地：F1 long-context short-completion 损失归一化（ART patch）→ F1-V adv family A/B 验证 → F2 梯度采样面去饱和 → F3 A2 + **A3** → T4-R2 15 步；F5 DAPO-lite refill 仅按 gate 触发 | Dev + CUDA | Dev：F1/F2/F3/A3；CUDA：`cuda-f1v-gradnorm-ab` → `cuda-t4r2-b1r2` | `tickets-phase6-s3r2-t4r2-recovery-20260716.md` 的 S3-R2 退出门全勾 | **executed, rejected**（F1/F2/A3 operational goals passed；T4-R2 15/15，但 late residual `-0.108705 <= 0`；F5 未触发；ledger：`handoff/handoff-phase6-s3r2-acceptance-20260717.md`） |
| **S3-R3 A4 paired-eval recovery** | Amendment **A4**：废止绝对 late residual 主功效门（仅 diagnostic）；冻结 T4-R2 selection 恢复面板 + T7 supplemental；SFT start vs T4-R2 final 成对 free-rollout（K=16）；family-clustered bootstrap 优越性门 + hard safety；**不训练 / 不 F5 / 不 T8** | Dev + CUDA（eval only） | Dev：A4 telemetry + analyzer + manifest + packet；CUDA：`cuda-s3r3-a4-paired-eval` | `tickets-phase6-s3r3-a4-recovery-20260717.md` 退出门全勾 | **accepted under A4**（run `s3r3_a4_paired_eval_20260717_130916`，lineage `1ee4c60`；primary CI LB `0.00442…>0`；safety pass；T4-R2 residual gate-v1 REJECT unchanged；ledger：`handoff/handoff-phase6-s3r3-a4-acceptance-20260718.md`；local evidence `phase6/artifacts/s3r3_cuda_evidence/a4_paired_eval/`） |
| S4 Tier 1 正式验收 | T8 B2 50-step train → 双 val eval → bootstrap 分析 | Dev + CUDA | `cuda-t8-b2-run` 完成并归档后，才启动 `cuda-t8-b2-eval` | Tier 1 验收结论、显著性 CI、旧 val canary 与完整数据报告 | **executed, rejected**（variant `B2-resume38-optimizer-reset`；train operational **PASS_WITH_DEVIATION** resume@0038；primary CI LB `-0.0243…≤0` **FAIL**；safety+old-val **PASS**；canonical uninterrupted B2 unresolved；no F5；ledger `phase6/artifacts/s4_cuda_evidence/s4_t8_adjudication_ledger.md`；evidence `t8_b2_run/` + `t8_b2_eval/`） |
| S5 Escalate curriculum 诊断（historical plan） | T9 L1/L2/L3 生成、闸门与 probe | Dev + CUDA | Dev A5；随后 `cuda-t9-escalate-probe` | 得到 direct RL / T10 / T11 分支结论 | **superseded prospectively by Amendment A5 / SR5** |
| S6 条件修复路径（historical plan） | 按 S5 证据执行 T10 K boost 或 T11 booster | 视分支而定 | T11 data → patch → reprobe | Escalate pass@8 脱离 0，checkpoint/配置血缘冻结 | **superseded prospectively by Amendment A5 / SR5** |
| S7 滚动重筛验收（historical plan） | T12 online success_count、bucket migration、30+ step run | Dev + CUDA | Dev A2；`cuda-t12-rescreen` | 迁移事件可审计，drop rate 不回升 | **deferred; re-open only on observed saturation/quota erosion** |
| S8 Tier 2 正式验收与收口（historical plan） | T13 C-series train → eval → 最终统计 | Dev + CUDA | `cuda-t13-c-run` → `cuda-t13-c-eval` | Tier 2 指标裁决与完整 handoff | **superseded prospectively by SR7 development + SR8 final eval** |
| **S4-R0 recovery freeze** | Amendment A5 + S4-R ticket/DAG，前瞻替代原 T9–T13 执行路径 | 仅 Dev | Orchestrator 文档与验证 | A5、ticket、stage/orchestration 一致并由 owner 批准 | **done** |
| S4-R1 exposure + contract | SR1 exposure audit → SR2 target capability / final-eval contract | 仅 Dev | 独立短生命周期 Dev Agent | 事实复算完成；owner 已冻结最小硬约束与 final `MDE <= 1.5pp`、power `>=80%` capacity contract | **done, accepted-with-actions.** SR1 remains accepted-with-actions; SR2 is owner-approved prospectively. Evidence `phase6/artifacts/s4r1_dev_evidence/`. |
| S4-R2 data + sampler | SR3 hard-train-v2 generation/probe → SR4 sampler-v3 + pre-run exposure gate; execute SR5 only when evidence requires it | Dev + conditional CUDA probe/SFT | Dev data/sampler Agent; only start evidence-triggered probe/booster Agents | target cells, source, family/concept concentration, curriculum contract (when claimed it must be non-zero), and AP/AF gates all pass | **Prospective SR2 amendment applied (canary-only ABF); SR4 still pending SR5.** Owner-approved prospective SR2 amendment (2026-07-21) makes `account_balance_query × Finish` exactly 0% among gradient-eligible non-canary training groups and retains the cell as canary-monitor-only; the 18 ABF canary rows stay non-gradient and excluded from backend.train, drop-gate, AP/AF, source-share and concentration denominators. SR8/final-eval ABF × Finish representation stays 2%–10% unchanged. The ABF non-canary training blocker is removed; SR4 still requires separately accepted SR5 curriculum activation before SR6. `hard_train_v2`, SR3 K8/K16 evidence, SR3 closure, and committed historical SR4 evidence remain immutable inputs. The rejected `S4-R2-SR3-ABF-DELTA1` narrow-reopen draft was never accepted or executed; its four untracked roots were owner-authorized deleted at HEAD `721c9e4`. The cleanup record at `phase6/artifacts/s4r2_sr4_amendment_evidence/rejected_abf_delta1_cleanup_record.json` also records four owner-authorized ignored compiled-remnant deletions. Its paths/hashes/bytes are deletion-time operator observations of untracked/ignored files, not independently verified evidence and not anchored by a pre-delete Git commit or immutable snapshot. CUDA power OFF, no lease; no provider calls, CUDA, probe, training, SR5, sampler-mechanics change, or final holdout. Prospective amendment evidence `phase6/artifacts/s4r2_sr4_amendment_evidence/`; historical SR4 evidence `phase6/artifacts/s4r2_sr4_dev_evidence/` (unchanged). |
| S4-R3 mechanical validation | SR6 sampler-v3 单臂 10-step real-trainer 验证 | CUDA | `cuda-s4r-sampler-smoke` | 只验实际暴露、集中度、方差与安全；不设短程 efficacy 方向门 | pending |
| S4-R4 candidate / prospective scale | SR7 first 50-total-step candidate → 当前 hard-dev paired eval；仅按 prepared doubling contract 在已接受 checkpoint 后可选延伸 | Dev + CUDA | `cuda-s4r-candidate-run` → `cuda-s4r-dev-eval` | candidate selection rule 原样执行；安全/old-val 通过；hash 冻结；不作 untouched-final 主张；extension requires deterministic total-horizon replay and owner-recorded justification | pending |
| S4-R5 final close | SR8 用冻结 T6-compatible 协议生成全新 family-disjoint panel → one-shot final eval | Dev + CUDA | Dev final-panel freeze → `cuda-s4r-final-eval` | panel 满足冻结 power/MDE；primary CI、安全、old-val 与双基线归因完成 | pending |

## 当前状态快照（2026-07-18）

- 分支：`sunxichen/phase6-rl-exp`；S4 **three-field lineage**（no self-hash）：
  - `implementation_base`：`e5fa874aa88dfdfce217835e6ff166bd62708b40`（code only）
  - `packet_freeze_commit`：`52d2667eb0f8693a3363ab215392c72ab7f3b184`（scientific freeze parent；unchanged）
  - `sync_lineage`：`c4ccc41772ff17a0eaa4fb7e3e4e3fd2e0bbd304`（executed CUDA lineage）
- S4 **closed executed, rejected** under Tier-1 primary for
  `B2-resume38-optimizer-reset` only；train `s4_t8_b2_20260718_092012`
  operational PASS_WITH_DEVIATION；eval `s4_t8_b2_eval_20260718_123322`
  primary CI FAIL；first attempt `s4_t8_b2_20260718_063357` remains FAIL_CLOSED.
- S3-R2 T4-R2 historical packet Dev HEAD：`4241a7d`（immutable evidence only）。
- S3 结论：execution complete, acceptance rejected。T4-B1 三项失败经
  独立 RCA 归因为口径错位 + 池边界噪声 + 构成噪声 + 遥测通胀，详见
  S3 ledger 与 Amendment A1。
- S3-R 历史结论：R1/R5 accepted；原 R2 15 步 sampler replay 的静态
  all-fail 为 `11.037543%`，未满足冻结的 `<= 6%` 门。
- Dev correction：恢复 `6c79f87` 的 D6 分支顺序，并将未决 `s=0/s=1`
  证据移出 normal-K runtime。冻结输入下重放为 `0.984663% <= 6%`。
- R3 accepted：35 tasks、K=16、560 rollouts；33 个任务进入 runtime core，
  2 个任务进入 diagnostic。post-R3 runtime core/easy/curriculum/diagnostic
  为 `858/1915/0/19`，静态 all-fail 为 `1.3315% <= 6%`。
- T4-R executed, rejected：15/15 步完成；overall drop
  `14/120 = 11.6667%`，late residual `0.010417 < 0.022054`，单步
  actual grad-guard skips 最大值 `8 > 4`。其余 all-fail、reward、quality、
  skip-rate 与 selection-audit 门通过。
- CUDA server：两卡空闲，无 lease owner；unsafe async worktree
  （`agentic-gov-async-pipeline`）保留未动。
- T4-R rejection 独立 RCA 完成
  （`handoff/handoff-phase6-t4r-rejection-rca-20260716.md`）：
  all-fail 病灶已被 S3-R 消灭（0/120）；本次失败归因为 (1) 冻结
  采样面的 all-pass 饱和结构地板（静态期望 23.8%，实测 11.67%）
  与残留 overall 硬门跟 A1-2 的自相矛盾，(2) R5 未修的
  long-context short-completion 损失归一化缺陷在 step 14 复现
  （adv_identity_impersonation family 整组 8 skip），并大概率诱发
  step 15 residual 崩塌。
- S3-R2 已执行并 rejected
  （`tickets-phase6-s3r2-t4r2-recovery-20260716.md`）：
  - F3 A2（2026-07-16）+ **A3（2026-07-17）** 已并入 spec。
  - Erratum：D6 promoted total=26；规则 p≥7/8 排除=25；例外
    `BD-N2-007_A`（diagnostic_queue，k=8 s=0 p=0）。
  - F2 离线门（A3）：gradient non-canary AP/AF 5.730%/1.504% accepted；
    overall 15.873%/1.316% 仅观测。
  - Dev F1 policy-only patch + F2 surface 就绪；Dev 证据
    `phase6/artifacts/s3r2_dev_evidence/`。
  - CUDA F1-V 已 accepted：冻结 T4-R step-14 trajectories 的 OFF
    目标 max grad_norm `18.4`；最终 `N_norm=2560` 时目标 max
    `1.59 < 2.0`，control median ratio `0.681/0.526/0.630`；
    `N_norm=4096` 因 control 系统性抑制记 rejected attempt。
    compact evidence：`phase6/artifacts/s3r2_cuda_evidence/f1v/`。
  - T4-R2 15/15 完成：non-canary AF/AP `0%/1.9048%`，grad guard
    `0/823`，raw batch grad_norm max `0.658`；F1/F2/A3 目标均生效。
  - early/late residual 为 `-0.110268/-0.108705`；retention 通过，
    但 late residual 正值硬门失败。collapse history steps
    `4/9/14` 已按 audit outer steps `3/8/13` 更正归因。
  - F5 literal 数值两门成立，但第三项“无可继续压缩的 F2 饱和来源”
    未建立，因此未触发关闭；D8 未触发。
  - compact evidence：`phase6/artifacts/s3r2_cuda_evidence/t4r2/`；
    ledger：`handoff/handoff-phase6-s3r2-acceptance-20260717.md`。
  - **Historical T4-R2 residual gate-v1 REJECT remains frozen/unchanged.**
- **S3-R3 / Amendment A4 — accepted（2026-07-18 governance close）：**
  - 历史 T4-R2 residual gate v1 REJECT **不变**；operational PASS；
    residual-gate efficacy 仍记 INCONCLUSIVE under gate v1。
  - A4  prospectively 废止绝对 `late residual > 0` 作为主功效门；
    matched residual 仅 diagnostic（pre-filter gradient-eligible
    non-canary；canary 排除；dropped AP/AF 保留）。
  - 主功效改为成对 checkpoint eval：SFT `merged_4b_ckpt720` vs
    T4-R2 final adapter SHA
    `ef3389856fbf5e8657e4cb68eae8a7ff0132f6149d5271bc080a282742f1bc98`，
    K=16，family-clustered 95% CI 下界 > 0（prospective）。
  - Dev freeze：`phase6/artifacts/s3r3_a4_dev_evidence/`（99 non-canary
    + 15 canary）；packet
    `phase6/cuda-packets/S3-R3-A4-PAIRED-EVAL/task_packet.md`；
    ticket `phase6/tickets/tickets-phase6-s3r3-a4-recovery-20260717.md`。
  - 配对语义为 identical task/K/runtime contract + task-level Δ
    （`free_rollout_eval` **不**消费全局 SEED；仅 bootstrap seed
    决定性）。T7 17 条 hard 任务走 `--supplemental-task-jsonl`
    fail-closed 合并。
  - **Historical CUDA attempt（immutable; not acceptance；run retained）：**
    run `s3r3_a4_paired_eval_20260717_124409`。两项 pre-acceptance
    executable blockers：
    1. `BLOCKED_PACKET_PATH_MISMATCH` — packet 曾冻结 dataset root
       `/root/autodl-tmp/data/stream1_v1.0`，free_rollout 需要 flat
       corpus。
    2. ZMQ IPC path too long — attempt2 在 TMPDIR 置于长
       `$RUN_DIR/tmp/armA_gpu*` 下时 vLLM 绑定失败（path len **119 >
       107** `sockaddr_un.sun_path`）；详见
       `path_blocker/preflight/launch_failure_diagnostics.txt`。
    **无** accepted rollout；lease released 2026-07-17T12:47:59Z；
    证据 `phase6/artifacts/s3r3_cuda_evidence/path_blocker/`。
  - **Accepted CUDA run（frozen evidence）：**
    `s3r3_a4_paired_eval_20260717_130916`，dev lineage `1ee4c60`。
    Local compact evidence：
    `phase6/artifacts/s3r3_cuda_evidence/a4_paired_eval/`。
    - Both arms exactly **1824** clean rows；**114** tasks；**K=16**.
    - Arm B frozen adapter
      `ef3389856fbf5e8657e4cb68eae8a7ff0132f6149d5271bc080a282742f1bc98`.
    - Primary family-clustered 95% CI
      `0.004419191919191919`–`0.06378865979381443`；
      point `0.03409090909090909`（CI lower bound > 0 → pass）.
    - Safety passed：format/hard SFT
      `0.003289473684210526` → final `0.003837719298245614`；
      delta `0.0005482456140350877`.
    - Analyzer exit **0**；`overall_gate_passed=true`；
      report `historical_t4r2_residual_gate_v1=REJECT_frozen_unchanged`.
    - Lease released **2026-07-17T16:46:58Z**；GPUs idle；no residual
      processes；short TMP cleaned.
  - Ledger：`handoff/handoff-phase6-s3r3-a4-acceptance-20260718.md`。
- **S4 / T8 (2026-07-18) — CLOSED executed, rejected (primary gate):**
  - Scientific freeze parent **unchanged**: `packet_freeze_commit=52d2667…`.
  - Lineage at execution: `implementation_base=e5fa874…`；
    `packet_freeze_commit=52d2667…`；`sync_lineage=c4ccc417…`.
  - **Immutable FAIL_CLOSED prior:** `s4_t8_b2_20260718_063357` (SIGSEGV@11/50)；
    evidence `phase6/artifacts/s4_cuda_evidence/t8_b2_failed_20260718_063357/`.
  - **Train (operational PASS_WITH_DEVIATION):** `s4_t8_b2_20260718_092012`
    local disk；50/50 history steps 1–50；ckpt `0050`；rc=0；adapter
    `463d2891ba5a90a391cc4685e0459e28347d0899b1fa4a4261fe8fd20c3a3e10`.
    Owner-directed resume from **0038** after SIGSEGV (override vs packet
    fresh-retry wording；not rewritten in frozen packets)：weights/step/LR
    continued；optimizer + process-local fuse/grad-guard state reset.
    Selection audit raw **408** / analytical last-8-per-step **400**.
    Aborted fresh `s4_t8_b2_20260718_112657` no accepted weights.
    Lease released `2026-07-18T12:14:53Z`. Compact：`…/t8_b2_run/`.
  - **Eval (primary FAIL):** `s4_t8_b2_eval_20260718_123322` arm
    **`B2-resume38-optimizer-reset`** only（never claim uninterrupted B2）.
    Hard 1440 / old 1592 clean rows. Hard B2 pass@8
    `0.8555555555555555`；strict `0.6645833333333333`. Frozen bootstrap
    seed 20260718 n=10000 α=0.05：point `-0.002083…`，CI
    `[-0.0243…, 0.0201…]` → CI lower ≤0 → **FAIL**. Safety PASS；old-val
    canary PASS. Helper dual_val `bootstrap_ci.status=evaluated` vs T6
    helper expecting `pending_s3_cuda_execution` = schema incompatibility
    only（not scientific rejection reason）. Lease released
    `2026-07-18T15:03:42Z`；GPUs 0 MiB/0%；residual none.
    Compact：`…/t8_b2_eval/`.
  - Ledger：`phase6/artifacts/s4_cuda_evidence/s4_t8_adjudication_ledger.{json,md}`
  - Ticket：`phase6/tickets/tickets-phase6-s4-t8-b2-20260718.md`
  - **Non-claims：** no positive superiority；canonical uninterrupted B2
    unresolved；no F5；no retroactive gate change；T4-R2 residual REJECT
    frozen unchanged.
  - **Next at S4 close（historical）：** S5–S8 were blocked pending owner
    amendment；the owner subsequently approved Amendment A5 / S4-R on
    2026-07-19. Any uninterrupted-B2 re-attempt remains a new unit and is not
    in the S4-R efficacy path.
- Historical S5–S8 / T9–T13 execution path is prospectively superseded by
  Amendment A5 and
  `phase6/tickets/tickets-phase6-s4r-target-aligned-recovery-20260719.md`.
  S4-R0 and S4-R1 are done. S4-R2 SR3 is **complete,
  `ACCEPT_WITH_DEVIATION`**, not a clean PASS. K16's effective route manifests
  are frozen in the K16 evidence overlay; K8 and `hard_train_v2` remain
  immutable. CUDA power is OFF and no lease is active. SR4 Dev-only
  sampler-v3 code, focused tests, and deterministic 10/50-step preflight are
  remediated but blocked, not accepted. It authenticates Stream1/T7/overlay
  lineage, preserves F2 pair-unit exclusions, and passes source, marginal,
  concentration, and AP/AF gates. The sole failure is no non-canary
  `account_balance_query × Finish` row, because all 18 rows are canary. SR3
  data/routing remediation or an owner-approved scope amendment is required
  before SR4 acceptance/SR6; SR5 is not silently broadened. No final holdout
  exists. Do not rejudge completed T4-R / T4-R2 residual-gate results.

## 更新规则

- 每个阶段状态只允许：`pending` → `current` → `done` /
  `executed, rejected`（附 ledger 链接）；rejected 阶段的恢复以
  `Sx-R` 形式插入新行，不覆盖原行。
- 本文件不承载验收细节；细节一律指向对应 ticket 与 handoff ledger。
