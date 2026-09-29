# Plan 030 Stage P4 Task Board — Phase 6 双轴 Exit 收口（FWR 轴闭合 + GRPO 正式判定）

> Date: 2026-08-02
> Branch: `sunxichen/phase6-rl-exp`
> Baseline commit: `b1e5a548eb60487371a4161cc5253e70aace033d`（`phase6: restore P2-pinned runtime bytes, move seeding to phase6 wrapper`）
> Baseline note: 本 board 与 workflow rules 10–13 修订、P3 board 追加内容属于同一 additive batch；P4-T0 完成 P3 关账后随批 commit，该 commit 即 P4 正式基线。
> Prerequisite: P3 以 `PHASE6_EXIT_NOT_PROVEN`（P3 口径）负向关闭（P4-T0 承担）。P3 的 NOT_PROVEN 语义 = "144 行 SFT 补丁不足以解锁 FWR 供给"，**不是** GRPO 失败——P3 中 GRPO 未被执行，其负面证据为零。
> Board state: **INITIALIZED — PENDING OWNER APPROVAL OF P4-T0/T1**
>
> Orchestrator workflow rules（对本 stage 全程 binding）：
> `docs/orchestrator-workflow-rules-gpu-rounds.md`（Rules 1–9 owner-approved 2026-07-31；Rules 10–13 amended 2026-08-02）。
> 本 stage 特别强调：Rule 10（哈希只保护梯度/eval 输入与结论报告；工具代码用单层 provenance manifest + 测试；禁止 hash-of-hash 塔；工具侧 digest 不匹配 = regenerate-and-log）；Rule 11（两层 gate，出厂前必须通过 baseline 可达性与统计功效检查）；Rule 12（诊断实验一行审批快道，晋级从严）；Rule 13（固定节奏，gate fail 产出决策而非新 stage）。
> Hard budget（红线 7）：**最多 2 个周期 / ≤4 个 GPU session / 硬截止 2026-08-23**。第 2 周期结束时无论结果如何，Phase 6 以当时的 PASS 或 NOT_PROVEN_FINAL **最终关闭，不开 P5**。
> Authorization boundary: 本 board 的创建不授权任何 generation、provider call、CUDA、model load、训练、K8、eval execution、commit 或 push。每个 owner gate 单独审批。
>
> **Current amendment override — 2026-08-04:** The owner-approved v1 amendment supersedes the uncommitted direct-stop draft at pre-GRPO T4. `PHASE6_EXIT_NOT_PROVEN_FINAL` remains historical frozen-contract vocabulary and forensic draft content only; no accepted terminal exists in the active machine disposition. The active disposition is `PROMOTION_BLOCKED_CONDITIONAL_REPAIR_CANARY_ADMISSION` plus `OWNER_APPROVAL_REQUIRED_BEFORE_ANY_CUDA`.

## Objective

以恰好一个终局关闭 Phase 6：

- `PHASE6_EXIT_PASS`：GRPO 后 checkpoint 在正式 held-out 面板上显著优于同 policy 的 patched-SFT 基线（配对 task-clustered bootstrap CI 下界 >0），FWR 语义 held-out 增量 >0，tier-1 安全门全绿；或
- `PHASE6_EXIT_NOT_PROVEN_FINAL`：记录最终负结果并关闭 Phase 6。该结论必须同时正式落档已证实的正面结果——"GRPO 对 Escalate 家族泛化显著有效（S1：held-out +9.21pp，CI [+3.29, +15.13] 全正）；FWR 类稀有拒绝行为受 SFT 种子多样性硬约束"——作为可发表的 agentic RL 科学结论移交 Phase 7 规划。

路径（一个周期内）：

1. 诚实关闭 P3（关账 + S1 HV 读数补档）；
2. 冻结两层 gate 契约（含 baseline 可达性与功效检查）；
3. 数据侧对症修复：contract 通道对比对（T9 确诊的最大能力洞与 escalate 边界漂移是同一缺陷）+ no_active_loan disclosure 补给 + 测量面板加宽；
4. 从 C15 重训 patch v2（不叠在 C15-FWRP 上）；
5. Bridge-32 + GRPO canary（C15-FWRP2 → C20-FWRP2，320 rollouts）；
6. 正式面板机械判定。

**科学依据（为什么 PASS 可达）**：T9 独立复核确认补丁效应真实（FWR strict 7.3%→13.5%，三家族全部改善）；held-out escalate 回退是 Escalate→FWR 先验偏移（2→15 次翻转）而非遗忘——这正是 GRPO 组内对比最擅长校准的对象（C0→C15 先例：训练分布 Escalate +20.6pp）；补丁把 FWR in-band 供给从 3 提到 7，GRPO 在 FWR 轴上**第一次拥有梯度供给**。

P4 **不做**：Plan 030 S7 wave scaling、Range-160/240、完整 72 行 `hard_val_v2`、Phase 7 消融、reward/simulator 重设计、SFT 或 C0→C15 重训。

## Governance red lines（P4 修订版）

1. **fail-closed 只作用于科学字节**（Rule 10）：冻结数据、eval membership、schedule、checkpoint/tokenizer/simulator/reward 身份与结论报告 hash-bound、不可修改；工具代码由测试 + 单层 provenance manifest 保护，不建 hash 塔；工具侧 digest 不匹配 = 重新生成并在 change log 记录，不停机。
2. **owner-gated compute**：provider generation、CUDA 训练、正式 eval 执行需 scope-specific owner 审批；符合 Rule 12 定义的诊断实验（有界 episodes、不晋级 checkpoint、不入长期训练池）走一行审批快道。
3. **eval/gradient 隔离**：正式 held-out 家族永不进入任何梯度路径；面板重划分（D-P4-3）只允许发生在 P4 首次梯度暴露**之前**，且必须在本 board 与 030 中 additive 落档。
4. **两层 gate**（Rule 11）：只有 tier-1 安全增量门可以 block；能力类指标一律 tracked；任何 gate 条目冻结前必须通过 baseline 可达性检查与统计功效检查，不通过的条目自动降为 tier-2。阈值修订 = change log 一行 owner 决策。
5. **泛化底线**：任何单 semantic family ≤ 训练池 30%；模板任务禁入一切 eval；within-family surface 面板永远只作诊断。
6. **same-policy comparison**：配对科学结论只能在 serving/采样身份逐字段一致的两臂之间做出（沿用 P3 已验证的 matched-condition 机制）。
7. **bounded program**：最多 2 个周期；周期 2 的进入条件与内容由 D-P4-6 预注册；周期 2 结束强制终局，不开 P5。
8. **additive docs**：数据、membership、checkpoint、测量变更在同批次 additive 更新 029/030/本 board；历史行不改写。

## Trusted baseline identities and facts

### 继承自 P3（全部 immutable）

- `C15-FWRP` tree `bdd777fe...`；T8 eval 3520 episodes；evidence `phase6/artifacts/plan030_p3_t8_gpua_execution_evidence/`。
- T8R matched-condition C15 probe：FWR 14/192 vs C15-FWRP 26/192，in-band 3 vs 7；evidence `phase6/artifacts/plan030_p3_t9_c15_probe_refresh/`。
- T9 verdict `PATCH_GATE_FAIL_PHASE6_NOT_PROVEN`，report self-hash `b9ec413e...`；evidence `phase6/artifacts/plan030_p3_t9_gate/`。
- 冻结数据层：T3 144 FWR patch rows（`efd45af2...`）、T4 retention 144（`52ce279b...`）、T5C absdel-16 + surface-12（`454088ca...`）、`hard_val_v1_prime` 176（`166c605a...`）。
- S1：held-out Escalate SFT `0.6974` → C15 `0.7895`，配对 delta `+9.21pp`，family-clustered bootstrap 95% CI `[+3.29, +15.13]`。

### Post-T9 独立复核结论（P3 board "Post-T9 independent review" 章节，2026-08-02）

- held-out Escalate −5.59pp = Escalate→FWR terminal 先验偏移（observed FWR 2→15），集中于 `contract_buyer_mismatch`（74→64/96）与 `frozen_observable`（107→99/160）；Escalate terminal 保持 93.4% 正确，非遗忘。
- 三家族机制分化（C15-FWRP probe，每族 64 episodes）：`cooldown` 已学会（strict 15、disclosure 63）；`no_active_loan` terminal 42 但 disclosure 仅 13（瓶颈在"说到位"）；`contract_not_filed` 54/64 走 Escalate（`verify_purchase_contract` 通道上 not_filed→FWR 与 buyer_mismatch→Escalate 的镜像语义未建立边界）。
- P3 gate 设计缺陷：`overall_hv_max ≤1%` baseline 不可达（C15 = 2.70%）；24 任务 probe 对 blocking bootstrap 判定功效不足（CI ≈ ±5pp）。

## Binding Stage P4 decisions

### D-P4-1 — 终局与硬预算

P4 以恰好一个终局关闭 Phase 6：`PHASE6_EXIT_PASS` 或 `PHASE6_EXIT_NOT_PROVEN_FINAL`。最多 2 个周期（周期 = 一次 SFT/数据干预 + 一次 GRPO canary + 一次正式面板判定，或 D-P4-6 定义的 C25 延伸）。周期 2 结束时强制出终局；`NOT_PROVEN_FINAL` 必须正式落档 Escalate 轴的正面结论与 FWR 轴的约束机制，Phase 7 规划接管。

### D-P4-2 — 两层 gate 契约

**Tier-1（blocking，全部为相对同 policy 对照臂的增量）**：

1. HV 增量 ≤ 0.5pp；
2. `hard_val_v1_prime` Finish 回退 ≤ 2pp；
3. 正式 held-out Escalate 回退 ≤ 2pp；
4. format 合规率不下降；
5. 无家族级塌方（任一 held-out 家族 strict 相对下降 > 50% 即触发）。

**Tier-2（tracked，永不单独 block）**：绝对 HV、in-band 供给数、aggregate strict、surface-12 诊断、turns / failed-calls。

**出厂检查（T1 冻结前机械执行）**：

- baseline 可达性：每条 tier-1 条目先对对照臂自身求值，对照臂不可达的条目无效，必须改写为增量式或降为 tier-2（P3 的 `HV≤1%` 即死于此检查）；
- 统计功效：每个承担 blocking 判定的面板，其 CI 宽度必须小于预注册的最小关注效应（MDE），否则加宽面板或降为 tier-2。

阈值修订 = change log 一行 owner 决策 + 生效于其后的测量，不开新契约文档。

### D-P4-3 — 正式面板重划分（必须在 P4 首次梯度暴露之前冻结）

`contract_buyer_mismatch`（12 任务）从 semantic-held-out 移出 → **trained-family monitor**（单独报告，不再支撑 held-out 结论）。理由：T9 确诊的 contract 通道边界混淆是双向缺陷，必须用双侧对比对训练（D-P4-4），该家族因此进入梯度。

**正式 held-out 面板 v2** = 26 条 Escalate（`frozen_observable` 20 + `combined_loan` 3 + `loan_overdue` 3）+ absdel FWR（T2C 加宽后 32 条，加宽失败则维持 16）= 58（或 42）任务 × K8。

owner 备选项（不推荐，成本高）：为 `contract_authenticity_disputed` 落地环境契约（error code / policy / golden，参照 D-P2-7 的 delegation 先例，约 1 天）作为 contract 通道的 Escalate 镜像，保住 38 任务面板不动。默认走重划分。

### D-P4-4 — Patch v2 组成（周期 1 的 SFT 干预）

- 起点：**C15**（干净重训，不叠在 C15-FWRP 上，避免 patch-on-patch lineage）；one LoRA epoch；LR ≤ 5e-6；复用 T8 已验证的 ART-native `train_sft` 路线与 launcher 环境修复。
- 数据组成（上限 ~432 行）：
  1. 既有冻结 144 FWR patch rows（原样复用，hash 引用）；
  2. **contract 通道对比对**（T2A 新造）：`contract_not_filed`→FWR 与 `contract_buyer_mismatch`→Escalate，minimal-pair 约束（同 surface、同工具链、仅 filing/buyer 事实差异，复用 `assert_minimal_pair_invariant` 机制），每侧最少 24、上限 48；
  3. `no_active_loan` disclosure 强化行 24 条（T2B 新造；terminal 已 66% 正确，监督重心是 disclosure 内容）；
  4. retention 重配比（T2D）：Finish 96 + Escalate 份额 ≥ 全池 FWR 份额（防 terminal 先验再漂移；P3 补丁 50% FWR 是漂移主因）。
- 全池任何单 family ≤ 30%；全部新行过 S0 entailment 校验器 + golden + no-write + disclosure 验证。

### D-P4-5 — Bridge-32、canary 与正式判定

- Bridge-32 外形沿用 D-P3-8：16 Finish anchors + 2 Escalate anchors + 2 FWR anchors + 4 新 Escalate bridge + 8 新 FWR bridge；FWR bridge 必须是 C15-FWRP2 下 2–6/8 的任务；contract 对比对的两侧任务优先入组（同组内 refuse-vs-escalate 对比信号）。
- Canary：`C15-FWRP2 → C20-FWRP2`，5 outer steps × 8 groups × K8 = 320 rollouts，C20 硬停；tier-1 stop conditions 在训练中生效。
- 主因果对比：`C20-FWRP2` vs `C15-FWRP2`，正式面板 v2，同 policy、同 schedule、配对 task-clustered bootstrap。
- `PHASE6_EXIT_PASS` 判据：pooled delta CI 下界 > 0，且 absdel FWR delta > 0，且 tier-1 全绿；Escalate/FWR 分层报告，不允许 pooled-only 结论；对 C15 与原始 SFT 的 descriptive lineage 一并报告（标注 cross-policy/historical）。

### D-P4-6 — 周期 2（预注册的机械分支，仅一次）

进入条件：周期 1 判定为 tier-1 全绿 + 正点估计 + CI 跨零（narrow miss），或 FWR 有改善但 bridge 供给不足。

- CI narrow miss → `C20-FWRP2 → C25-FWRP2`（再 5 steps / 320 rollouts）+ 一次重复正式面板判定；
- 供给不足 / FWR 平坦 → 一次数据 top-up（既有家族内新 strata，≤144 行）+ patch v3 + 重复 T5–T7 一次。

两条路都以强制终局结束。tier-1 安全门在周期 1 破了且无法归因于测量噪声 → 直接 `NOT_PROVEN_FINAL`，不进周期 2。

### D-P4-7 — 测量功效

- FWR capability probe 从 24 加宽到 48 任务（既有 24 + T2C 新造 24 条 eval-only、S0 校验、与全部梯度路径 family/surface 隔离）；
- absdel semantic-held-out 从 16 加宽到 32（沿用 D-P2-7 环境契约与 T5C dual-ID 风格，eval-only）；
- T1 时用两臂既有 evidence 预注册各面板 MDE 与 CI 判定规则；任何 blocking 判定只允许出自功效达标的面板。

## Dependency DAG

```text
P4-T0 P3 关账 + 补档（CPU）
  └─> P4-T1 P4 契约冻结：D-P4-1..7 机器可读 + 两层 gate 实现 + 面板 v2 冻结（CPU）
        ├─> P4-T2A contract 对比对生成/冻结          ┐
        ├─> P4-T2B no_active_loan disclosure 行      ├ 并行 CPU/provider lanes
        ├─> P4-T2C probe 48 + absdel 32 加宽（eval-only）┘
        └─> P4-T2D retention 重配比冻结
P4-T2A–D ─> P4-T3 patch v2 训练/eval packet（CPU，单层 manifest）
  └─> owner GPU-C gate
        └─> P4-T4 C15→C15-FWRP2 训练 + 全面板 eval + 两层报告
              └─> P4-T5 Bridge-32 冻结/review（CPU）
                    └─> owner GPU-D gate
                          └─> P4-T6 canary 320 rollouts + 正式面板 eval
                                └─> P4-T7 机械判定（两层）
                                      ├─ PASS ────────────────> P4-T9 正向关闭
                                      ├─ D-P4-6 条件命中 ─> P4-T8 周期 2（仅一次）─> P4-T9
                                      └─ 实质失败 ──────────> P4-T9 NOT_PROVEN_FINAL
```

最大 worker 并发 3；T2 各 lane 写入范围不重叠；T2 只能在 T1 契约冻结后启动。

## Task table

| ID | Lane | Scope | Dependencies | Owner gate | Status |
| --- | --- | --- | --- | --- | --- |
| P4-T0 | Orchestrator | **= P3-T15 的唯一执行点**（P3 侧不再单独执行）：P3 负向关闭 ADR；S1 报告读出 SFT vs C15 的 HV 对比并正式落档（补齐方案 §9 "hard violation 不上升"半句）；补跑 post-T8 full pytest；029/030 additive 行；随批 commit | none | commit 确认 | READY |
| P4-T1 | Science/Governance | 机器可读 D-P4-1..7；两层 gate 实现（baseline 可达性 + 功效检查机械执行并留证）；正式面板 v2 冻结（buyer_mismatch 重划分）；各面板 MDE 预注册 | T0 | CPU only | BLOCKED (T0) |
| P4-T2A | Data | contract 通道对比对：not_filed→FWR / buyer_mismatch→Escalate，minimal-pair，24–48/侧；S0 校验；轨迹级验证与冻结 | T1 | generation/provider 审批 | ACCEPTED — fresh 48 rows / 24 pairs; independent GO |
| P4-T2B | Data | no_active_loan disclosure 强化 24 行（监督重心为 disclosure 内容） | T1 | generation/provider 审批 | ACCEPTED BY OWNER EXCEPTION — 24 rows; original slot_02 4>3 preserved |
| P4-T2C | Eval | FWR probe 24→48 + absdel 16→32 加宽，全部 eval-only，disjointness proof | T1 | generation/provider 审批 | ACCEPTED BY OWNER EXCEPTION — 40 eval-only rows; original PROBE-016 8>3 preserved |
| P4-T2D | Data | retention 重配比冻结：Finish 96 + Escalate 份额 ≥ FWR 份额；仅已验证 lineage | T1 | CPU only | PASS — deterministic 264-row retention bundle |
| P4-T3 | Runtime | patch v2 训练/eval packet：复用 T8 driver 与 launcher；单层 provenance manifest（Rule 10，不建 receipt 塔）；schedule 冻结 | T2A–D | no execution | **ACCEPTED — CPU packet frozen; GPU-C gate request ready; live execution still blocked pending signed owner receipt** |
| P4-T4 | GPU-C | C15→C15-FWRP2 训练（1 epoch）+ 全部 standing panels 双臂 eval + 两层机械报告 | T3 | owner GPU-C 审批 | **COMPLETE — exact dual-GPU eval 2144/arm, 4288 total; promotion blocked by powered HV/format regressions; no accepted terminal at T4 under owner amendment v1** |
| P4-T5 | Curriculum | T5 CPU audit；Bridge-L1 gradient candidate provenance；C15-FWRP2 diagnostic K8 packet；满足供给后才可冻结 Bridge-32 + review | T4 measurement + owner amendment v1 | CPU only；diagnostic K8 另行 owner receipt | **CPU AUDIT COMPLETE — `T5_BRIDGE32_NOT_YET_FREEZABLE_C15_FWRP2_DIAGNOSTIC_K8_REQUIRED`; Bridge-32 not frozen; independent review pending** |
| P4-T6 | GPU-D | staged repair canary：C15-FWRP2→C20（5 steps/320）；条件满足才到 C25、C30；总上限 15 steps/960；C20/C30 formal，C25 train-safe diagnostic | T5 diagnostic K8 proves supply + Bridge-32 freeze/review | exact owner GPU-D receipt | **BLOCKED — no CUDA/GRPO authorization; requires diagnostic K8 result and owner approval** |
| P4-T7 | Gate | C20 或 C30 两层判定；主因果对比 vs C15-FWRP2 + 安全 re-anchor vs C15；禁止用 regressed parent 洗白 | T6 | no downstream auto-launch | BLOCKED (T6) |
| P4-T8 | Original Cycle 2（frozen） | 原 D-P4-6 C25/top-up 分支保持原字节；owner amendment v1 的 pre-GRPO 路径不自动进入该分支 | T7 exact outcome | 新 owner 审批 | FROZEN / NOT ACTIVE AUTOMATICALLY |
| P4-T9 | Closure | 只有实际 GRPO 路径完成或经 owner 接受的终止条件触发后，才输出 PASS / NOT_PROVEN_FINAL；029/030/board、full pytest、独立 review、commit gate | T7 或 accepted stop | commit 确认 | **NOT ACTIVE — uncommitted direct-final draft superseded; no accepted terminal** |

## Task specifications and acceptance

### P4-T0 — P3 关账与补档

- ADR：P3 终局 `PHASE6_EXIT_NOT_PROVEN`（P3 口径），明确语义为"144 行补丁不足以解锁 FWR 供给"，GRPO 未被执行、无负面证据；引用 T9 report 与 post-T9 独立复核。
- 从 S1 strict report（`916c0917...`）机械读出 SFT vs C15 的 hard violation 对比，落档方案 §9 后半句；若 S1 报告缺该字段，从 S1 episodes 重算（CPU）。
- 补跑 full pytest（T8 后一直缺失）；029/030 additive 行；owner 确认后随批 commit（含 rules 10–13 与 P3/P4 board）。

### P4-T1 — 契约冻结

- 机器可读 decision record（D-P4-1..7）；两层 gate 判定器实现 + 单元测试。
- baseline 可达性检查：对 C15 / C15-FWRP 既有 evidence 逐条求值 tier-1 条目并留证。
- 功效检查：用 T8/T8R 方差估计各面板 MDE；probe-48、absdel-32、held-out-26 面板的 CI 判定规则预注册。
- 面板 v2 冻结（重划分证明：buyer_mismatch 移出后各面板与全部梯度路径 family 交集 = 0）。

### P4-T2A — contract 对比对（周期 1 核心数据）

验收：minimal-pair 不变量逐对强校验（frozen 协变量逐字段一致，仅 boundary factor 翻转）；每侧 ≥24 条、≥4 个 surface 变体；0 模板命中；0 eval/probe 任务复用；S0 entailment / golden / no-write / disclosure 100%；确定性 membership 重建。

### P4-T2B / T2C / T2D

- T2B：24 条 no_active_loan FWR 轨迹，disclosure 内容按 HYPOTHESIS_BY_CONCEPT 逐条可验证；terminal 通道沿用 `query_loan_info → NO_ACTIVE_LOAN`。
- T2C：新 24 probe 任务（trained-family capability，eval-only）+ 16 absdel 任务（dual-ID 风格，cap 100 类沿用）；collision/ambiguity = 0；K8 schedule 冻结；`k8_executed=false`。
- T2D：retention membership 冻结，全池份额报告（Escalate ≥ FWR），仅已验证 lineage，源字节不变。

### P4-T4 — GPU-C（周期 1 训练 + 测量）

- 训练：exact 组成行、1 epoch、LR ≤5e-6、batch 2、shuffle=false；输出 `C15-FWRP2` tree hash。
- eval：双臂（C15 与 C15-FWRP2）在 probe-48、`hard_val_v1_prime`、absdel-32、surface-12 上同条件执行；per-episode 记录齐 T9 全字段；预算上限 ~4400 episodes/臂 ×2 内由 T3 精确冻结。
- 报告：两层机械报告（tier-1 判定 + tier-2 tracked 全量）；tier-1 全绿 → T5 放行；tier-1 破 → 停下 owner 决策（诊断快道可用）。

### P4-T6 / T7 — canary 与判定

- T6：320 rollouts + 正式面板 v2 双臂 eval（C15-FWRP2 vs C20-FWRP2）；canary 期间 tier-1 stop conditions 生效。
- T7：机械输出 PASS / narrow（D-P4-6 资格逐条判定）/ 实质失败；分层（Escalate / FWR × trained / held-out）报告强制；不允许 pooled-only。

### P4-T9 — 关闭

两种终局都要求：完整 evidence ledger（Rule 10 口径）、零残留 GPU 进程、additive 029/030、full pytest、独立 closure review、clean tree 后 owner commit 决策。PASS → S7/Phase 7 另行提案，无隐含授权；NOT_PROVEN_FINAL → Escalate 轴正面结论 + FWR 约束机制正式落档，移交 Phase 7 规划。

## File-range isolation matrix

| Worker | Allowed writes | Explicitly forbidden |
| --- | --- | --- |
| P4-T1 contract | additive P4 decision/gate/panel 文件与专属测试 | 数据生成；runtime；冻结 P2/P3 evidence |
| P4-T2A/B data | additive 对比对/disclosure 生成器、数据、evidence、专属测试 | eval 面板；retention；runtime；冻结旧数据 |
| P4-T2C eval | additive probe/absdel 加宽生成、freeze、schedule、evidence | 训练 membership；Bridge；runtime |
| P4-T2D retention | additive retention selector/data/evidence | 新 FWR 数据；eval 面板；源行修改 |
| P4-T3/T6 runtime | additive executor/packet/report/治理测试 | 科学 membership 修改；冻结物 |
| P4-T5 Bridge | additive Bridge selector/freeze/evidence | eval 数据集；checkpoint；runtime |
| CUDA worker | run-local checkout 与 evidence 路径 | 仓库修改、commit、未审批执行 |
| Orchestrator | 本 board、integration glue、additive 029/030/ADR | worker 大件实现、破坏性 Git、冻结输入修改 |

## Acceptance ledger

| Task | Diff reviewed | Ruff | Scoped mypy | Scoped pytest | Full pytest | Hash/freeze checks | Result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| P4-T0 | pending | n/a | n/a | n/a | required（补 T8 欠账） | S1 HV 读数 + ADR self-hash | READY |
| P4-T1 | pending | pending | pending | pending | n/a | 契约 freeze + 可达性/功效证明 | BLOCKED |
| P4-T2A | independent high-effort GO | PASS | n/a | 5 passed review run; 21 passed worker scope | n/a | pair/disjointness/freeze/provider accounting PASS | ACCEPTED |
| P4-T2B | independent review: content GO, original admission NO | PASS | n/a | 11 passed | n/a | cumulative accounting 29; slot_02 4>3; exception pin verified | ACCEPTED_BY_OWNER_EXCEPTION |
| P4-T2C | independent review: content GO, original admission NO | PASS | n/a | 8 passed | n/a | disjointness PASS; PROBE-016 8>3; exception pin verified | ACCEPTED_BY_OWNER_EXCEPTION |
| P4-T2D | reviewed during recovery | PASS | PASS | 18 passed with T2B/T2D scope | n/a | membership freeze `282d2155...d864a` | PASS |
| P4-T3 | final independent high-effort `GO` | PASS | PASS (scoped command) | 27 passed | n/a | freeze `0e9a1d21…753d`; composition `dc1f87bf…a6f2`; Rule-10 PASS | **ACCEPTED / GPU-C GATE REQUEST READY** |

| P4-T4 | attempt 1 + retry 1 fail-closed; retry1 train owner-admitted | n/a | n/a | continuation-chain suite 48 PASS/1 skip locally | n/a | valid train tree `29c63bf7…1a99`; report `0187b869…c0f`; no merge report yet | **CONTINUATION FINALIZER REVIEW / NEW RECEIPT REQUIRED** |
| P4-T5 | pending | pending | pending | pending | n/a | Bridge freeze | BLOCKED |
| P4-T6 | pending | n/a | n/a | report tests | n/a | canary/eval evidence | BLOCKED |
| P4-T7 | pending | n/a | n/a | report tests | n/a | verdict self-hash | BLOCKED |
| P4-T8 | conditional | n/a | n/a | n/a | n/a | 周期 2 evidence | CONDITIONAL |
| P4-T9 | pending | scoped | scoped | focused | required | closure self-hash | BLOCKED |

## Owner gates and stop conditions

### Gates

1. **T0 commit gate**：P3 关账批次确认。
2. **T2 generation gate**：provider 路线与预算（每 target ≤3 次尝试；T2A ≤ 96×3 + T2B 24×3 + T2C 40×3 = 总上限 ~480 calls）。
3. **GPU-C gate（T4）**：exact 组成、schedule、episode 上限、≤5.5h、双 4090。
4. **GPU-D gate（T6）**：Bridge freeze 通过 + 320 rollouts + 正式面板 schedule。
5. **周期 2 gate（T8）**：D-P4-6 机械资格 + 新审批。
6. 诊断快道（Rule 12）：有界、不晋级、不入池的实验一行审批。

### Absolute stops

- eval 数据与任何梯度路径相交；
- 科学字节身份漂移（工具字节漂移走 regenerate-and-log，不停机）；
- canary 期间 tier-1 安全门破；
- provider 尝试上限耗尽；
- 任何将 P4 授权延伸到 S7 / Phase 7 / 完整 hard_val_v2 的尝试。

## Planned timeline

```text
Day 1:      P4-T0 关账 + P4-T1 契约（可同日）
Day 2–4:    T2A/B/C/D 并行 lanes + T3 packet
Day 4–5:    owner GPU-C gate → T4 训练 + 全面板 eval + 两层报告
Day 5–7:    T5 Bridge 冻结 → owner GPU-D gate → T6 canary + 正式面板 → T7 判定
Week 3:     仅当 D-P4-6 命中 → T8 周期 2 → T9 终局
```

预期：周期 1 约 7–10 个工作日（不含 owner 审批延迟）；GPU 总预算 ≤4 sessions；硬截止 2026-08-23，届时无论进度以当时证据出终局。

## Change log

| Date | Change | Impact |
| --- | --- | --- |
| 2026-08-02 | 创建 Stage P4 board：以 Phase 6 双轴 Exit 收口为唯一目标；继承 P3/T8/T8R/T9 全部冻结 evidence 与 post-T9 独立复核结论；冻结两层 gate（Rule 11）、正式面板 v2 重划分（buyer_mismatch 入训、held-out 26+32）、patch v2 组成（C15 起点 + contract 对比对 + disclosure 补给 + retention 重配比）、Bridge/canary/判定契约与 2 周期硬预算（硬截止 2026-08-23，不开 P5） | 规划与治理文档 only；不授权任何 generation、provider、CUDA、训练、K8、eval、commit 或 push；P3 冻结物与历史行未改动；P4-T0/T1 待 owner 批准启动 |
| 2026-08-02 | Owner 路径收敛决策：本 board 为唯一活跃 board。P3-T15 不在 P3 侧单独执行，由 P4-T0 承担；P3 的 R1–R5 提案 superseded（R1→T1、R2→T2A、R3→T2B、R5→T2C/D-P4-7）；R4（从 C15-FWRP 并行诊断 canary）删除不执行，理由已在 P3 board 落档（contract_not_filed 0 in-band → GRPO 无梯度，R4 结果不改变后续决策）；"GRPO 校准边界"假设由 P4-T6 在更强供给条件下检验 | 路径收敛 only；无新授权；从此刻起所有待办、验收与变更均以本 board 为准 |
| 2026-08-03 | P4-T0 CPU-only 关账批次完成，待独立 closure review 与 owner commit gate：新增 P3 closure ADR、S1 HV 机械补档、029/030 additive maintenance、T0 ledger；T8=3520、T8R=256、累计=3776；S1 HV SFT 3/1408、C15 7/1408、delta +0.2841pp；full pytest `2809 passed, 1 skipped, 7 warnings`; 当前未启动 P4-T1、provider、CUDA、model、K8、eval、commit 或 push |
| 2026-08-03 | P4-T0 独立 Grok 4.5/high review：`DONE / GO`，blocker=0、high=0、medium=0；两项 low 已由 orchestrator 补齐（ADR 增 post-T9 review 引用；本 supplement 明确覆盖原 acceptance ledger 的 READY→CPU complete/review GO 状态）；唯一保留的 pre-existing finding 是 P3 board L9 的 T8=3776 摘要混淆，按 owner 指令不改写 |

## Latest additive status override — 2026-08-03

- **P4-T0:** `CPU_COMPLETE_REVIEW_GO_PENDING_OWNER_COMMIT_GATE`.
- **Evidence:** `phase6/artifacts/plan030_p4_t0_closure_evidence/p3_closure.json`, evidence self-hash `6e7541fc3f971fed75ca2bb90218cdfe851c3d0d7abaa20e8cde7fc3c6456506`, file SHA-256 `3f27aec926a451cb830c2e99e5ebbcea7b8fe2d9c86a219be86b39d86c30ff9e`.
- **Tests:** `uv run pytest` → `2809 passed, 1 skipped, 7 warnings`.
- **Independent review:** Grok 4.5/high, initial `DONE/GO` followed by remediation re-review `DONE/GO`; final T0-owned blocker/high/medium/low = 0/0/0/0. Review was read-only. The only remaining note is the pre-existing P3 board L9 T8=3776 conflation; it is intentionally not rewritten.
- **Current acceptance supplement:** T0 diff reviewed=PASS; scoped checks `git diff --check`=PASS; source/evidence hashes recomputed; P4-T0 is ready for the separate owner commit gate.
- **P4-T1:** not started; remains blocked until the owner commit gate is resolved.
- **Authorization:** no provider generation, CUDA, model load, training, K8, eval, commit, or push occurred in T0 or review.

### Current acceptance ledger supplement — P4-T0

| Task | Diff reviewed | Full pytest | Review | Blocker | High | Medium | Low | Result |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| P4-T0 | PASS | `2809 passed, 1 skipped, 7 warnings` | Grok 4.5/high `GO` | 0 | 0 | 0 | 0 T0-owned / 1 pre-existing P3 board note | **READY FOR OWNER COMMIT GATE** |

## Workspace-incident recovery supplement — 2026-08-03

- Recovery ledger: `phase6/artifacts/plan030_recovery_incident_evidence/recovery_manifest.json` (self-hash `ba39227464de9f17a012f14c9876766934828c99659d1b60cd03776228a0f994`).
- The original unpushed `ce618f9` tree and raw T0/T2 generation outputs were lost in the workspace incident. T0/T1/T2 CPU source and contract files were reconstructed from preserved Pi/Grok transcripts; the reconstructed T0 ledger explicitly marks the pytest file as a transcript-summary recovery artifact rather than silently claiming byte identity.
- T2C entered a live-generation command before deletion and surviving accounting is insufficient; provider exposure is therefore **UNKNOWN**, not zero. Generation workers were stopped and no provider/CUDA/model/K8/eval/training work is restarted during recovery.
- T2D’s historical CPU result (264 retained rows: Finish 96, Escalate 168, FWR 0; membership hash `282d21556f82bbb3a28be23d18de624916637098e01f9ed575dc6768e08d864a`) was recovered from `autodl_digitalcnzz`. The restored rc2 source has SHA-256 `14d29a85de60b45f2794b379bb3d1a2e3acbca7fbe352f57d721ba4ee7c6a724`; deterministic T2D write/verify now passes with freeze hash `74b7dd101edb61aac0c72f78706cd442978732b58f2f43e2ccf18b774e57e1db`. The rows remain lineage-derived, not fabricated.
- Recovery stops before P4-T3, CUDA, eval, training, commit, and push. A fresh owner decision is required before any future action involving the unknown-exposure generation incident.

### Recovery-effective status override

- **P4-T0:** `HISTORICAL_ACCEPTANCE_RECONSTRUCTED_WITH_RAW_LEDGER_BYTES_UNAVAILABLE`; the historical `ce618f9` acceptance remains recorded in the recovery manifest, while the current `p3_closure.json` is a clearly marked transcript-summary recovery artifact with file SHA-256 `36a29ff44b4e9c989d553bbb25c8c937a85a5a8cb33258b4f045c94ad13f1a80` and evidence self-hash `c0f195ddfd48c3b343ead4512d0689f62ca9adefb01633d715ec1cbf8b1840df`.
- **P4-T1:** CPU contract reconstructed and locally verified; current recovery hashes are recorded in `phase6/data/plan030_p4_contract_v1/freeze.json` and its provenance manifest. No provider/CUDA/model/K8/eval activity occurred during recovery.
- **P4-T2A/B/C:** CPU packets reconstructed; all current gates remain `BLOCKED_PENDING_OWNER_GENERATION_APPROVAL`, with current CPU evidence recording zero calls/rows. These are preparation artifacts only; no generation is restarted.
- **P4-T2C incident exposure:** historical live-generation exposure is `UNKNOWN`; do not interpret the current CPU packet’s zero counters as a statement about the deleted generation turn.
- **P4-T2D:** source bytes restored from `autodl_digitalcnzz`; current deterministic bundle is `PASS` with Finish 96, Escalate 168, FWR 0 and membership hash `282d21556f82bbb3a28be23d18de624916637098e01f9ed575dc6768e08d864a`.
- **Recovered ignored assets:** complete remote `phase2/` restored to `phase2/`; CUDA-side Stream 1 SFT and Stream 2 simulator data plus simulator checkpoint are preserved outside the Git tree at `/Users/sunxichen/Projects/agentic-gov-recovered-assets-20260803/`; local NLI model restored to `models/huggingface/MoritzLaurer__mDeBERTa-v3-base-mnli-xnli/`; `.env` restored with mode `0600` and its contents excluded from logs.
- **Owner incident disposition:** discard the interrupted incident-era T2C attempt completely; do not resume or admit any deleted output. Any replacement is a fresh post-recovery run with a new receipt, run root, call/attempt ledgers, and accepted-row hashes. Historical provider accounting remains `UNKNOWN_HISTORICAL_ONLY` for forensic accuracy.
- **Fresh T2 generation receipts:** T2A receipt SHA-256 `897d8704eaf2672c8f0fe0d2e55f3e4b320bb9d53a2aa6cee2c80a37d0cf8397` authorizes 24 pairs/side (48 targets, ≤144 attempts); T2B receipt SHA-256 `bb7cb59045614b9e4638e85f808f9d6608777645e8bbf40efa726e8abdab012f` authorizes 24 targets (≤72 attempts); T2C receipt SHA-256 `96333662b5aa02ce57d9500edbc216258482cfd7898e0fdebaf6a7165630a037` authorizes 40 fresh eval-only targets (≤120 calls). These receipts authorize fresh provider generation only, not CUDA/model load/K8/eval/training.
- **Post-recovery full CPU verification:** `PYTHONPATH=src:. python -m pytest -q` → `2860 passed, 8 skipped, 1 warning in 379.87s`; summary `phase6/artifacts/plan030_recovery_incident_evidence/full_pytest_post_recovery.txt`, SHA-256 `77e472a2f4f539439cb10308a5ff9db2cc90f63f99e6bc807c988b8812072542`.

### Fresh generation disposition — 2026-08-03

- **P4-T2A accepted:** fresh run `p4t2a-fresh-cbdd54ca4dcc` used 48 provider calls and produced 48 rows / 24 minimal pairs. Four surface variants each contribute six pairs; S0, golden, no-write, and disclosure checks are 48/48; template collisions are zero. Independent high-effort CPU review verdict is `GO`.
- **P4-T2B original quarantine preserved:** fresh-lane accounting is 29 provider calls across the failed and published runs. `p4t2b_slot_02` accumulated four calls/attempts against the original receipt ceiling of three. Independent review accepted the content/evidence packet but correctly issued original `ADMIT_ROWS=NO` before an owner exception existed.
- **P4-T2C original quarantine preserved:** two failed intermediate runs, one diagnostic call, and the published run yield 79 preferred reconstructed provider calls (conservative upper bound 155). `P4T2C-PROBE-016` accumulated eight outer attempts against the original ceiling of three. Independent review accepted content, disjointness, and eval-only boundaries but correctly issued original `ADMIT_ROWS=NO` before an owner exception existed.
- **Owner admission exception:** interactive owner decision `PLAN030-P4-T2BC-ADMISSION-EXCEPTION-20260803` explicitly waives the operational attempt/call ceilings for the already-published final rows only. Exception SHA-256 `ea645392be3198b964d7e5451aa0ac5ff1965cdf16cc7ac3d4999c32981153a6`. The original receipts remain noncompliant and all violations remain visible; they are not rewritten as compliant.
- **Effective admission:** T2B final 24 rows are admitted to the training-data composition by exception. T2C final 40 rows are admitted for formal panel use by exception and remain `may_enter_gradient=false`. Failed/intermediate rows and incident-era outputs remain non-admitted.
- **Compute boundary:** the exception authorizes zero new provider calls and does not authorize `deepseek-v4-pro`, CUDA, model load, K8, eval execution, or training execution.
- **P4-T3 effective state:** T2A–D composition is complete after integration; CPU-only T3 packet preparation may proceed, but execution remains separately gated.

### P4-T3 CPU packet + independent-review remediation — 2026-08-03

- **CPU packet status:** Additive `phase6/plan030_p4_t3_packet.py` freezes exact patch-v2 composition 480 (P3 FWR 144 + T2A 48 + T2B 24 + T2D 264; Finish 96 / Escalate 192 / FWR 192). Data tree `phase6/data/plan030_p4_t3_packet_v1/`; evidence `phase6/artifacts/plan030_p4_t3_packet_evidence/` (canonical Rule-10 single-layer provenance). `execution_authorized=false`; provider/model/CUDA/K8/eval/training all zero.
- **Independent review:** verdict `GO` (CPU packet freeze only); GPU-C readiness `NO_GO`. Findings F1 (T8 288-row program drift / missing 480 adapter), F2 (formal-26 dual-scheduled vs hard_val), F3 (T2D nested source absent at review time), F4 (artifacts vs packets path), F5 (tests omitted adapter/subset semantics). Canonical copy preserved byte-for-byte at `phase6/artifacts/plan030_p4_t3_packet_evidence/independent_review.json`; accidental `phase6/packets/plan030_p4_t3_packet_evidence/` duplicate removed. Historical verdict/findings not rewritten.
- **Owner reporting-subset decision (F2):** formal held-out Escalate-v2 **26** is a **REPORTING SUBSET** of `hard_val_v1_prime`-176, not additional execution. Tasks remain frozen; evaluated exactly once inside hard-val; metrics sliced from the same hard-val episodes/seeds. Evidence: `owner_eval_subset_decision.json` + data `formal_heldout_escalate_v2_reporting_subset.json`. Stale formal K8 schedule files removed from T3 output.
- **Executable eval budget (remediated):** 4 panels/arm — probe48=384, hardval176=1408, absdel32=256, surface12=96 → **2144 episodes/arm**, **4288 two-arm total** (under board ~4400). Legacy dual-exec figure 2352/4704 retained only as documentation of the remediated bug.
- **Runtime adapter remediation (F1/F3):** additive `plan030_p4_t3_art_adapter.py`, `plan030_p4_t3_train_driver.py`, `plan030_p4_t3_eval_driver.py` (P3-T8 drivers unmodified). Resolves all four row kinds (144 embedded FWR; 48 T2A traj by task_id+SHA; 24 embedded T2B; 264 T2D nested `agent_sft_main.jsonl` by row number+hash). Constants: program `plan030_p4_t3_packet_v1`, rows 480, optimizer steps 240, batch 2, shuffle false, 1 epoch, lr=5e-6, start C15 never C15-FWRP, output C15-FWRP2. Nested source restored locally at `phase2/releases/phase2_v1.0-rc2/stream1/agent_sft_main.jsonl` SHA `14d29a85de60b45f2794b379bb3d1a2e3acbca7fbe352f57d721ba4ee7c6a724` (gitignored; private bytes never logged/tracked). Eval driver loads only 8 executable schedules; formal-26 metrics from hard-val slice.
- **GPU-C:** remains **NO_GO** pending fresh independent acceptance of the remediated packet+adapter **and** exact owner GPU-C execution receipt binding freeze_contract_sha256 + composition SHA. Default/dry-run/preflight CPU-safe and fail-closed; execute paths uncalled without receipt.

### P4-T3 R1 launcher readiness remediation — 2026-08-03

- **R1 implemented (CPU construction only):** Additive live ART train handoff (`plan030_p4_t3_live_train.py`), live eval handoff (`plan030_p4_t3_live_eval.py`), task catalog (`plan030_p4_t3_task_catalog.py`), split pipeline finalizer (`plan030_p4_t3_pipeline.py`), and shell launcher `phase6/cuda-packets/PLAN030-P4-GPUC-FWRP2/launch_gpuc_fwrp2.sh`. P3-T8 source files unmodified; low-level ART helper imported only inside live train after gates.
- **Live train contract:** materialize exact 480 via P4 art adapter → single ART `train_sft`, batch 2, grad accum 1, LR 5e-6, 1 epoch, optimizer steps 240, LoRA 128/64, start C15 never C15-FWRP, output **C15-FWRP2**, gradient membership recorded. No LLaMAFactory/HF Trainer/GRPO/provider.
- **Live eval contract:** 8 schedules / **4288** unique episodes; arms C15 + C15-FWRP2; T9 per-episode fields; formal-26 only as hard_val reporting slice (zero extra episodes). Task catalog resolves s2min+T2C probe48, T5C+T2C absdel32, hardval176, surface12; fail closed on missing sources. Probe48 **reuse-invalidation** proof records intentional C15 probe rerun (P3 REUSE invalid).
- **Pipeline:** `PIPELINE_COMPLETE` only with exact receipt binding, `sft_executed`, exact 4288 records, no duplicate episode IDs, formal additional_executions=0, train→eval checkpoint tree handoff match, residual GPU idle (or dry-run skip). Bridge/GRPO/C20/C25 not authorized.
- **Launcher gates:** `PLAN030_P4_GPUC_OWNER_APPROVAL`, `PLAN030_P4_GPUC_LAUNCH_APPROVAL`, CLI `--i-have-owner-approval`, exact `OWNER_RECEIPT`+SHA, dual interpreters, offline env, ulimit/ninja/spawn, preflight before GPU, idle/residual GPU, train≤1.5h eval≤4h total≤5.5h. **Not executed** in this CPU session.
- **Receipt template only:** `owner_gpu_c_receipt_template.json` with `execution_authorized=false` / TEMPLATE status. Actual owner receipt must be created separately after approval.
- **GPU-C remains NO_GO** pending fresh independent acceptance of R1 + actual owner execution receipt. Independent reviews preserved byte-for-byte.

### P4-T3 launcher correctives (A–H) — 2026-08-03

- **A fixed:** Removed wrapper that called P3 `run_art_native_train_sft` and relabeled outputs. Additive `plan030_p4_t3_art_native_train.run_p4_art_native_train_sft` promotes only to `checkpoints/C15-FWRP2` with metadata row_count=480, optimizer_steps=240. Static forbid of P3 runner call sites.
- **B fixed:** `build_default_p4_live_eval_backend` lazy-constructs dual-arm merged vLLM runtimes via P3 `_open_runtime_for_agent` + P4 task catalog (all scheduled IDs incl. T2C 24+16). No global injection required for launcher; tests may still monkeypatch.
- **C fixed:** Additive `plan030_p4_t3_merge` PEFT `merge_and_unload` BF16 path → `run_root/merged/C15-FWRP2`, finite-weight scan, tokenizer continuity, bind exact adapter tree from train, no SR6 pair gates, no overwrite. Merge wall-clock ≤0.5h inside 5.5h total.
- **D fixed:** Launcher sequence preflight → ART train → read adapter path/tree → merge → read merged path/tree → vLLM eval with `--train-checkpoint-dir`, `--merged-path`, `--merged-tree-sha256` → finalizer. Handoff asserts C15-FWRP2 / 480 / 240.
- **E–F:** Eval loads C15 + C15-FWRP2 merged (`enable_lora=false`); finalizer requires merge_executed + adapter/merged tree bindings + 4288 + residual GPU.
- **G:** Receipt template extended with base/adapter/merged contracts, runtime identity fields, dual interpreter + run_root placeholders; still `execution_authorized=false`.
- **H:** Focused tests cover A/B/C forbids, promote path, merge handoffs, factory constructibility, pipeline merge requirement, launcher chain.
- **GPU-C remains NO_GO** pending fresh independent rereview + actual owner receipt. Independent reviews preserved byte-for-byte. Live compute not executed.
- **mypy:** `python -m mypy phase6/plan030_p4_t3_art_native_train.py phase6/plan030_p4_t3_merge.py phase6/plan030_p4_t3_live_train.py phase6/plan030_p4_t3_live_eval.py phase6/plan030_p4_t3_pipeline.py --follow-imports=skip --ignore-missing-imports`

### P4-T3 final runtime corrections (CPU-only) — 2026-08-03

- **P3 scientific contamination removed from P4 ART path:** do not call P3 `assert_train_sft_config_bindings` (returns `optimizer_steps=144`). Local `assert_p4_train_sft_config_bindings` verifies batch=2, LR=5e-6, grad accum absent/1, reports `optimizer_steps=240`. Recursive contamination guard rejects semantic `row_count=288`, `optimizer_steps=144`, label exactly `C15-FWRP`, or P3 program in generated train identity/report. Low-level P3 helpers remain allowed.
- **Runtime identity before heavy import:** live train + merge call `gate_runtime_before_phase(phase=train)`, `require_art_native_training_block`, and exact batch checks after receipt validation and before ART/torch. Live eval calls `gate_runtime_before_phase(phase=eval)` + identity bundle (or file-only equivalent) before `_open_runtime_for_agent`. Gate reports stored under `train/` and `eval/`. Tests monkeypatch gates; suite stays CPU-safe.
- **Rule-3 run-root binding:** launcher matches proven P3 pattern — `validate-run-root` when `RUN_ROOT` supplied else `resolve-run-root`. Receipt template carries `run_root_prefix` / Rule-3 exact-or-prefix fields + `episode_concurrency=8` + `training` block. Live Python entrypoints re-bind run_root via `plan030_receipt_binding`; shell alone is not authority.
- **Panel-level episode concurrency:** first episode serial per panel, then `ThreadPoolExecutor` up to owner-pinned/default 8; exact frozen schedule order preserved; exact 4288 unique. Sequential 4288 loop removed. Receipt pins `episode_concurrency`; live path enforces it. CPU fake tests cover concurrency path + order fidelity.
- **Unique eval catalog = 268** (=48+176+32+12), not 296. Catalog validates `task_id` key match + `opening_message`/`task_type` + environment surface fields before heavy open; preserves 24 probe + 16 absdel T2C additions.
- **Finalizer strengthened:** eval report binds adapter path/tree and merged path/tree; finalizer requires train freeze/composition == eval freeze/composition, receipt SHA is 64-hex, adapter tree matches eval, merged tree/path matches merge report, all three reports share receipt/freeze/composition when present. `receipt_sha256` fields on train/eval/merge reports. `PIPELINE_COMPLETE` only after all checks.
- **mypy scoped:** `python -m mypy --follow-imports=skip --ignore-missing-imports phase6/plan030_p4_t3_*.py` → zero local arg-type/redundant-cast errors.
- **GPU-C remains NO_GO** pending fresh high-effort rereview + actual owner receipt. The initial independent review remained byte-preserved at this point; the later forensic note records the subsequently lost transient rereview separately. No provider/.env/model/CUDA/K8/eval/training/merge/SSH/commit/push executed in this CPU session.

### P4-T3 final independent acceptance — 2026-08-03

- **Final review:** `independent_final_review.json` verdicts are `CPU_PACKET_FREEZE=GO`, `GPU_C_GATE_REQUEST_READINESS=GO`, and `LIVE_EXECUTION_AUTHORIZATION=NO_GO`. The packet is ready for an owner GPU-C gate request, but no live compute is authorized.
- **Exact pins:** freeze contract `0e9a1d21ce6b8bcd8cafb4a01222da5204417a338b020453a0d9cc5ad629753d`; training composition `dc1f87bf05d47419c4d2e000ef359906d0f8a438e06701dc009230d4c904a6f2`; T2D private nested source `14d29a85de60b45f2794b379bb3d1a2e3acbca7fbe352f57d721ba4ee7c6a724`.
- **Validation:** 27 focused tests passed; Ruff passed; scoped mypy passed; launcher `bash -n` passed; deterministic packet rebuild and `--verify` passed; fake-backend traversal produced exactly 4288 unique episodes; `git diff --check` passed.
- **Forensic review-chain note:** the earlier `independent_rereview.json` existed transiently and reported `CPU_PACKET_FREEZE=GO` / `GPU_C_GATE_REQUEST_READINESS=NO_GO`; its final observed SHA-256 was `306962f253e53b396416a4b4bee62afe9332d9ba94dcf3463ac8d2d29720e897`. A later deterministic evidence rebuild removed the untracked file before commit. It is **not** claimed as byte-recovered or included as original evidence. The preserved initial `independent_review.json` and additive final review remain available, and the final review explicitly records the missing intermediate rereview.
- **Live block:** the only owner artifact present is a non-authorizing template (`execution_authorized=false`). Live train/merge/eval requires a separately signed receipt bound to the exact freeze/composition, Rule-3 run root, runtime identities, 480/240 training contract, 2144/4288 eval budget, and dual environment gates.

### P4-T4 GPU-C attempt 1 fail-closed — 2026-08-03

- **Authorization:** owner decision `PLAN030-P4-GPUC-EXACT-EXECUTION-AUTHORIZATION-20260803`; receipt SHA-256 `4ecdd403a2ef8389847c7a7d1e7da47cbb241181f366742b9a82640f16aba3a4`; implementation commit `c5f0abddbbed963e0ddaa839b416aad161105272`.
- **Preflight:** exact clean source, T2D private source SHA, packet/train/eval CPU preflight, 27 focused tests, C15/simulator/ART/interpreter identities, 2×4090 idle gate, Rule-3 run-root binding, and receipt validation all passed before launch.
- **Observed execution:** one ART-native SFT call ran the frozen 480 rows for exactly 240 optimizer steps. The train loop reached 240/240. No provider calls occurred.
- **Fail-closed error:** after promotion to the valid directory `checkpoints/C15-FWRP2`, `plan030_p4_t3_art_native_train.py` evaluated `_FORBIDDEN_LABEL not in promoted.name`. Because `C15-FWRP` is a substring of `C15-FWRP2`, the valid output was rejected with `P4T3Error: path must not be bare C15-FWRP`.
- **No downstream execution:** live train report was not completed; merge and eval were not started. GPUs returned to 0 MiB / zero active compute processes.
- **Quarantine:** attempt-1 checkpoint tree `f45e493601ab0845c1ab5ae531cbab3978935bf703e5643fbb9eb33408a2084c` is not admitted for merge, eval, or scientific claims. Run root remains preserved at `/root/autodl-tmp/runs/plan030_p4_gpuc/4ecdd403a2ef-20260803T130332Z`.
- **Physical exposure:** one GPU launch occurred and remains recorded. The failed run is not silently resumed.
- **Owner session-accounting exception:** decision `PLAN030-P4-GPUC-ATTEMPT1-SESSION-ACCOUNTING-EXCEPTION-20260803` declares this program-bug failure **not charged** against the owner-referenced session-count limit. Quota consumption is zero; the exception applies to attempt 1 only. It does not admit the checkpoint or authorize another launch.
- **CPU hotfix:** extracted an exact promotion-path regression seam, reproduced red deterministically, then changed the forbidden-label condition from substring rejection to exact equality rejection. The valid `C15-FWRP2` path passes; bare `C15-FWRP` fails. Focused suite is 28 passed. A fresh independent review, commit/push, and new session-specific owner receipt are required before another GPU launch.

### P4-T4 GPU-C hotfix retry 1 fail-closed — 2026-08-03

- **Authorization:** owner decision `PLAN030-P4-GPUC-HOTFIX-RETRY1-EXECUTION-AUTHORIZATION-20260803`; receipt SHA-256 `2bdfb5c17994a620f3c27f4dceef5327ff9f49ea957fecf263f8028827484b99`; implementation commit `4399e3d1879591fa3d452d516ce5f51f72149791`.
- **Fresh execution:** retry used a new Rule-3 root and did not reuse attempt-1 checkpoint. Exact 480-row ART SFT completed 240/240 and emitted a complete live train report.
- **Valid train output:** `C15-FWRP2` checkpoint tree `29c63bf70549f9709e382ef7e560853ce512afa2a7b05094904c67404e241a99`; train report file SHA-256 `0187b86947d414651da741e5183cb4894ec906c324b803aa0b61d0820fa44c0f`; report self-hash `913fc8192d5aa8826073c4b21be1d0a2610d98b71697f3e295b030ad2c819af4`.
- **Second fail-closed program bug:** merge entrypoint called `validate_resolved_run_root` after training. That validator incorrectly reapplied the launch-only absent-or-empty check, so the legitimately populated shared run root failed with `P3T6Error: resolved run_root is non-empty`.
- **No merge/eval:** failure occurred before PEFT/torch merge model loading; no merge report exists and eval did not start. GPUs returned idle with no active compute process.
- **Owner train-admission decision:** `PLAN030-P4-GPUC-RETRY1-TRAIN-ADMISSION-CONTINUATION-20260803` admits only the exact retry1 train tree/report/run-root and selects merge→eval→finalize continuation. Fresh retraining, attempt1 reuse, and silent resume remain unauthorized. A new exact continuation receipt is mandatory.
- **Owner session-accounting exception:** `PLAN030-P4-GPUC-RETRY1-SESSION-ACCOUNTING-EXCEPTION-20260803` preserves physical launch count 2 but sets charged sessions back to 0 because retry1 stopped on a second program gate bug. The exception does not itself authorize execution.
- **Rule-3 CPU fix:** launch-time `resolve_run_root` retains the absent-or-empty freshness gate. Later `validate_resolved_run_root` now validates receipt SHA leaf, prefix, absolute path, and non-symlink directory identity without requiring the shared root to remain empty. Deterministic regression was red before and green after; combined Rule-3/P4 suites were 47 passed, 1 environment skip.
- **Continuation finalizer hardening:** the original finalizer required train/merge/eval to share one receipt SHA, which would reject an explicit continuation where the valid train report remains bound to the prior receipt and merge/eval use a new receipt. The additive receipt-chain gate now requires canonical new receipt bytes, old train receipt SHA, exact train report file/self hashes, exact adapter tree/run root, no retraining, merge/eval/finalize-only scope, and attempt1 non-admission. Normal same-receipt finalization is unchanged. Combined focused suites are 48 passed, 1 environment skip.

### P4-T4 GPU-C owner shutdown + dual-GPU eval redesign (CPU-only) — 2026-08-03

- **Owner-requested shutdown:** during the eval-only short-TMPDIR resume (physical launch #4), the owner requested an autodl instance shutdown at 2026-08-03T14:42:13Z. The runner was stopped cleanly; both GPUs returned to 0 MiB / zero active compute processes. Evidence: `phase6/artifacts/plan030_p4_t4_gpu_c_eval_shutdown_evidence/` (pre/post stop snapshots, local evidence hashes, resume script/log).
- **Durable partial panel quarantined:** exactly one panel completed before the shutdown — C15 probe48, 384 rows, SHA-256 `7c1a04684366b1fd8ce46bb3fdb50031a64c2860f0c782da43607faa32a1dc41` (panel manifest `f473bbf573464e7b5552233c38c19ec00fe5b8652e60706ecae76db7a318bf64`). It is preserved under local evidence and must **never** be mixed into a fresh formal run. The production preflight now requires a fresh empty canonical eval destination or explicit quarantine-before-start; arm staging is additive and fail-closed.
- **Physical/charged accounting (all four launches preserved):** physical_launches=**4**, charged_sessions=**1**. #1 attempt1 label-guard program bug (owner-exempted); #2 retry1 Rule-3 program bug after a fully valid 480-row/240-step train (owner-exempted; train owner-admitted); #3 continuation merge succeeded, then eval failed at 0 episodes on the ZMQ TMPDIR path-length bug (owner-exempted); #4 eval-only short-TMPDIR resume with merge reused, owner-requested shutdown after durable C15 probe48=384 (charged session 1 by default). One charged session remains unless a later explicit owner decision changes it.
- **Admitted artifacts for exact reuse (no retrain, no remerge):** train receipt `2bdfb5c17994a620f3c27f4dceef5327ff9f49ea957fecf263f8028827484b99`, train report file SHA `0187b86947d414651da741e5183cb4894ec906c324b803aa0b61d0820fa44c0f`, self SHA `913fc8192d5aa8826073c4b21be1d0a2610d98b71697f3e295b030ad2c819af4`, adapter tree `29c63bf70549f9709e382ef7e560853ce512afa2a7b05094904c67404e241a99`; merge receipt `ad7b71032a7e902eef35c502bca69b1d4cffcfb809b70e0779b799fd5c519f7c`, merge report file SHA `eb93cb2100a03a663a608c52e228b2395dbb7cae271facc1000000e599008136`, self SHA `8abdf499c8261d2ef849f99ffff79e3d4deeacee60beed515aa93322c0b5f0a0`, merged tree `a3079a2100ccec2b1ae5e6f5231a529ea4212d9814af5c6df1a28e5d3d9c1f55`; run root `/root/autodl-tmp/runs/plan030_p4_gpuc/2bdfb5c17994-20260803T133152Z`. Attempt-1 tree `f45e493601ab0845c1ab5ae531cbab3978935bf703e5643fbb9eb33408a2084c` remains forbidden.
- **Dual-GPU redesign gate (owner decision):** the serial two-arm evaluator is replaced by an exact **2-GPU parallel two-arm** implementation: parent evaluator stays CUDA/model-load free; two subprocess workers run concurrently with deterministic mapping C15→physical GPU 0 and C15-FWRP2→physical GPU 1; each worker opens exactly one arm runtime (agent + frozen simulator), executes exactly its four frozen schedules into unique staging, with short per-worker TMPDIRs validated against ZMQ unix-socket limits before model load. Parent behavior is fail-closed: any worker failure terminates the sibling, preserves staging/logs, and publishes no canonical eval report; only after both pass does the parent validate 2144 rows/arm against the frozen schedules (membership/order/episode IDs/hashes) and deterministically promote into the canonical 8-file order with unchanged 4288-row report semantics. Frozen schedules, seeds, task catalog, evaluator/reward binding, K=8, episode_concurrency=8 per arm, 2144/arm, 4288 total are unchanged. The finalizer now supports the exact **three-stage chain** (old train receipt/report/tree + middle merge receipt/report/tree + new eval/finalize receipt); same-receipt and two-stage continuation paths are unchanged. GPU-C execution remains **NO_GO** pending fresh independent review and a new exact owner eval/finalize receipt. No CUDA/model load/eval/merge/train/commit/push occurred for this redesign.
- **Standing owner GPU-utilization policy (recorded additively):** all subsequent GPU work must **prefer using both allocated GPUs** whenever technically and scientifically compatible. Every GPU request/preflight must state the two-card utilization plan; single-card execution requires an explicit reason and an owner-visible exception. This policy does not authorize CUDA by itself.
- **CPU validation:** 42 new dual-GPU/three-stage tests passed; focused launcher suite regression-clean (same 2 pre-existing local failures as baseline, caused by the gitignored private T2D nested source being absent in this worktree); Ruff check + format check passed on changed files; scoped mypy matches baseline (same 2 pre-existing `no-any-return` notes); `git diff --check` passed. Evidence: `phase6/artifacts/plan030_p4_t4_dualgpu_eval_implementation_evidence/`.

#### P4-T4 dual-GPU independent-review remediation (CPU-only) — 2026-08-03

- **Review:** `phase6/artifacts/plan030_p4_t4_dualgpu_eval_implementation_evidence/independent_review.json` verdict `NO_GO` (SHA-256 `61cc77ddc851b3980835929280e4c4bbe1b505c5c11c515d8e7a4a6b1d5b4222`; preserved byte-for-byte, unmodified).
- **F1 (HIGH) fixed:** spawn loop and poll loop now clean up every started process group on any `BaseException` — second-spawn failure, parent `KeyboardInterrupt`/`SystemExit`, poll errors, and wall-clock timeout — via terminate-all + reap-all before propagation; `_PopenArmWorkerHandle.terminate` escalates SIGTERM→`killpg(SIGKILL)` with verify/reap.
- **F2 fixed:** receipt-bound internal wall clock enforced in the parent wait loop (`EVAL_WALL_CLOCK_HOURS_MAX=4.0`, pinned exactly by the dual-GPU receipt gate); no reliance on the external `timeout` wrapper.
- **F3 fixed:** staging validation now compares all schedule-bound fields per record (task_id, task_index, sample_index, panel, expected_terminal, schedule_seed, task_binding_sha256, semantic_family_id, training_stratum_id, governed_role, measurement_label), recomputes `record_sha256` over each staged record's own content, and validates the worker manifest (GPU mapping, CUDA visibility, receipt SHA, per-arm concurrency, counts).
- **F4 fixed:** real CPU subprocess tests cover the production Popen runner/log lifecycle, process-group kill with no surviving grandchild, SIGTERM→SIGKILL escalation for SIGTERM-ignoring children, second-spawn failure cleanup, parent-interruption cleanup, and timeout enforcement.
- **F5 fixed:** `implementation_commit` is mandatory and must equal actual `git rev-parse HEAD` in both parent and each worker; propagated via worker spec/CLI (`--expected-implementation-commit`); worker re-verifies its own checkout HEAD.
- **F6/F7 fixed:** freshness/quarantine preflight now runs before ANY eval-root write on every path (dual-GPU, injected seam, dry run), and the receipt gate runs before any quarantine; quarantine moves the ENTIRE prior eval directory atomically/additively with a collision-safe manifest preserving gates/logs/unknown files.
- **F8 fixed:** the three new redundant casts removed (typed bindings instead); scoped mypy matches baseline in both `--follow-imports=skip` (same 2 pre-existing notes) and full-follow mode (0 errors in changed files vs 2 at baseline).
- **F9 fixed:** `VLLM_WORKER_MULTIPROC_METHOD=spawn` is forced (never setdefault); worker TMPDIRs must be fresh/empty at spawn and are re-validated worker-side before model load.
- **F10 noted:** legacy serial factory explicitly marked test-only compatibility seam (unreachable in production).
- **Promotion hardening:** canonical promotion rolls back exactly the files written by the failed attempt on any injected failure (no partial canonical publication; staging untouched); covered by tests.
- **CPU validation:** 59 dual-GPU/three-stage tests + 11 launcher tests passed (2 launcher failures pre-existing/environmental, identical at baseline); wider phase6 P4 scope 183 passed, 10 pre-existing baseline failures; Ruff check + format PASS; `git diff --check` PASS. GPU-C execution remains **NO_GO** pending a fresh independent review and a new exact owner eval/finalize receipt pinned to the exact post-commit implementation hash.

### P4-T4 measurement + owner amendment v1 + T5 CPU disposition — 2026-08-04

- **Scope of this worker:** additive `phase6/plan030_p4_t4_report.py` (deep, CPU-safe measurement module) + `tests/phase6/test_plan030_p4_t4_report.py`. It reads the frozen P4-T1 contract and the completed dual-GPU live evidence only; it does **not** load models, call providers, run CUDA/K8/training/merge/eval, freeze Bridge-32, authorize P4-T5/T6/T7/T8 or P5, commit, or push. `execution_authorized=false` throughout.
- **Live evidence validated (all pins):** source commit `0632e4282d50bf60155dfac98cf9b6af0068d6a9`; continuation receipt `a53189b6…a739e`; three-stage receipt chain (train `2bdfb5c1…84b99`, merge `ad7b7103…9f7c`, continuation `a53189b6…a739e`); eval report self `574a9053…883f4`; pipeline self `7a4bd789…a1060`; `PIPELINE_COMPLETE`; C15->physical GPU0 / C15-FWRP2->physical GPU1; both worker rc=0; provider_calls=0; retrain/remerge=false; final GPUs idle; 2144 episodes/arm, 4288 total, 268 unique eval tasks, 8 schedules; schedule_seed 20260803; no duplicate episode IDs; formal held-out Escalate-v2 26 is a reporting subset of hard-val-176 (additional_executions=0). The quarantined prior 384-row partial panel (SHA `7c1a0468…1dc41`) is verified to differ from the canonical probe file and is never mixed. The remote `evidence_files.sha256` self-referential line is preserved and never rewritten; the correct local ledger is `local_verified_files.sha256` (all entries verified).
- **Bootstrap semantics:** deterministic task-clustered paired bootstrap identical in LCG/seed/alpha to `phase6.plan030_p3_t6_report.bootstrap_ci` (multiplier 1664525, increment 1013904223, modulus 2^32), **10,000 resamples, seed 20260730, alpha 0.05, per-task K8 rates**. Tests assert byte-equivalence against the P3 implementation on a shared vector.
- **Tier-1 exact outcomes (mechanically reproduced, not hardcoded):**
  - `t1.hv_delta_max_pp`: treatment−control HV +1.704545pp, CI [+0.639205, +2.911932]pp, half-width 1.136364pp (< MDE 2pp -> powered) -> **SUBSTANTIVE_FAIL** (CI lower > 0.5pp threshold). C15 14/1408 vs C15-FWRP2 38/1408.
  - `t1.format_must_not_decline`: treatment−control format −1.5625pp, CI [−2.769886, −0.426136]pp, half-width 1.171875pp (powered) -> **SUBSTANTIVE_FAIL** (CI upper < 0). 1395/1408 vs 1373/1408.
  - `t1.finish_regression_max_pp`: control−treatment Finish +0.857843pp, CI [−0.735294, +2.573529]pp, half-width 1.654412pp (powered) -> **PASS** (point ≤ 2pp, CI lower ≤ threshold). 183/816 vs 176/816.
  - `t1.formal_heldout_escalate_regression_max_pp`: control−treatment Escalate −5.769231pp (point improvement), CI [−12.5, +0.961538]pp, half-width 6.730769pp (≥ MDE 2pp) -> **NON_BLOCKING_UNDERPOWERED** (point improvement, non-blocking). 143/208 vs 155/208.
  - `t1.no_heldout_family_collapse`: families frozen_observable 99/160->112/160 (improvement), combined_loan 20/24->19/24 (5% relative decline), loan_overdue 24/24->24/24; max relative decline 5% ≤ 50%; panel underpowered -> **NON_BLOCKING_UNDERPOWERED** (no pointwise collapse, non-blocking).
  - No underpowered criterion emits a blocking verdict; thresholds are never silently rewritten.
- **Tier-2 tracked metrics:** absolute HV (C15 0.994318%, FWRP2 2.698864%); aggregate strict deltas — hard-val −0.639205pp, probe-48 +1.302083pp (28/384->33/384, in-band 8->8), absdel-32 +1.953125pp (1/256->6/256, in-band 0->0), surface-12 −3.125pp diagnostic (8/96->5/96); K8 zero/one/in-band/saturated counts per panel per arm; mean turns; failed-calls totals; family-stratified formal outcomes. None block alone.
- **Unaccepted direct-stop draft superseded:** an uncommitted worker draft mechanically selected `C2_DIRECT_FINAL_STOP` and emitted `PHASE6_EXIT_NOT_PROVEN_FINAL` before P4 GRPO. It was never committed, pushed, independently accepted, or owner-approved. Exact draft hashes are preserved in `phase6/artifacts/plan030_p4_t9_closure_evidence/supersession_record.json`; `accepted_terminal=null` and the draft is not the active P4-T9 outcome.
- **Owner amendment v1:** owner approved **“批准文档更新 + T5 CPU（推荐）”**. Active disposition is `PROMOTION_BLOCKED_CONDITIONAL_REPAIR_CANARY_ADMISSION` plus `OWNER_APPROVAL_REQUIRED_BEFORE_ANY_CUDA`. C15-FWRP2 remains non-promotable; pre-GRPO failures do not categorically establish GRPO failure. Training admission, checkpoint promotion, and deployment are separate gates.
- **Staged repair protocol:** maximum 15 outer steps / 960 rollouts, staged 5+5+5. C20 after 5 steps is mandatory and receives the first formal comparison; C25 is train-safe diagnostic only; C30 is the hard maximum and receives a second formal comparison only if extension conditions hold. Every segment has an explicit recorded `STOP`/`CONTINUE` gate, defaults to STOP, and C30 must stop; blind always-15 is forbidden. A full PASS at C20 stops early. Final interpretation requires both C20/C30 vs C15-FWRP2 and C20/C30 vs C15; improving only against the regressed parent cannot pass.
- **T5 format/HV audit:** C15 HV decomposes into 13 format failures + 1 format-ok hard violation; C15-FWRP2 into 35 + 3. Thus 22/24 excess HV events are the same format/action-contract failures counted by the format gate. These failures remain real; preserved metric rows do not contain transcripts, so no unsupported semantic-harmlessness claim is made.
- **T5 probe/gradient boundary:** all T4 probe rows have `may_enter_gradient=false`; all 24 `p4t2c_probe_*` rows remain permanent eval-only. None of the eight C15-FWRP2 strict-in-band probe tasks may be used to fill Bridge-32.
- **T5 honest disposition:** the existing 24 Bridge-L1 task definitions are the gradient-authorized candidate class, but historical exact K8 evidence is C15-bound and found zero strict 2–6/8 candidates; it does not prove C15-FWRP2 supply. Status is **`T5_BRIDGE32_NOT_YET_FREEZABLE_C15_FWRP2_DIAGNOSTIC_K8_REQUIRED`**. Bridge-32 is not frozen. A separate deterministic CPU-only request packet binds the exact 24 task IDs, construction seeds, existing schedule hash, admitted merged C15-FWRP2 tree `a3079a21…`, and frozen simulator/reward/evaluator identities; it is separate from an unsigned owner receipt and is not executed. Future selection requires at least 8 FWR and 4 new Escalate candidates with actual frozen-reward variance; strict 2–6/8 remains the target.
- **Evidence:** active T4 measurement evidence remains under `plan030_p4_t4_measurement_evidence/`; owner amendment evidence is under `plan030_p4_owner_amendment_v1_evidence/`; T5 audit/diagnostic request is under `plan030_p4_t5_audit_evidence/`. The `plan030_p4_t9_closure_evidence/` files are forensic superseded drafts only, not accepted closure evidence.
- **Checks so far:** 47 focused amendment/T4/T5 tests passed before documentation completion; broader checks and independent review remain pending and must be rerun on final bytes. No full pytest or independent acceptance is claimed.
- **Authorization boundary:** owner approval covers additive documentation/machine-contract updates and CPU-only T5 preparation only. No provider generation, CUDA, model load, diagnostic K8 execution, GRPO, SFT, merge, formal eval, Bridge-32 freeze, commit, or push is authorized. Before any CUDA start, ask the owner for exact receipt approval.

### P4-T4/T5 independent-review remediation — CPU-only, 2026-08-04

The eight-findings Luna xhigh remediation is mechanically implemented and rebuilt in dependency order: T4 report → owner amendment → T5 audit. The live tree remains immutable and anchored to the exact local ledger/file set; formal reporting rows are required to equal their hard-val source rows canonically. The amendment now pins exact T4 report/branch file and self-hashes and derives all preserved metrics from the final report. T5 binds exact historical Bridge candidate/K8/classification inputs, packet self-hash, packet file hash, exact receipt scope, 24 task/seed identities, 192-row schedule, C15 control execution identity, C15-FWRP2 tree, simulator/reward/evaluator identities, and explicit zero authorizations.

Admission is still blocked. Every machine-readable admission gate requires ≥8 gradient-authorized FWR groups with actual frozen-reward variance, strict 2–6/8 targeting, explicit owner decision for the <8-strict/≥8-variable case, ≥4 new gradient-authorized Escalate groups with actual variance, completed format/HV root-cause audit, frozen Bridge-32 composition, independent review, exact owner receipt, and no held-out/eval-gradient rows. The exact train-side format/HV stop rule uses the baseline supplied by the future owner-admitted C15-FWRP2 Bridge-L1 diagnostic K8 (24×8=192): the baseline is a one-sided exact-binomial 95% Clopper–Pearson UCB, the canary uses a one-sided exact-binomial LCB, and predeclared cumulative looks occur after outer steps 2..15 with per-look α = 0.01/14; stop only when `LCB_canary > min(1, 2 * UCB_baseline)`. No numeric threshold is frozen before the diagnostic artifact is owner-admitted and hash-bound. The formal 38/1408 baseline and raw 2× point estimate are forbidden.

Current disposition is unchanged: `PROMOTION_BLOCKED_CONDITIONAL_REPAIR_CANARY_ADMISSION`, `OWNER_APPROVAL_REQUIRED_BEFORE_ANY_CUDA`, `accepted_terminal=null`, Bridge-32 unfrozen, T5 status `T5_BRIDGE32_NOT_YET_FREEZABLE_C15_FWRP2_DIAGNOSTIC_K8_REQUIRED`, and remaining gate `company/k3` high independent review followed by owner commit decision.

### P4-T5 diagnostic authorization + exact CPU preflight — additive status override, 2026-08-05

This section supersedes only the earlier live-authorization status; it does not rewrite the historical CPU-only record above. In original orchestrator session `019fc585-af22-7370-b89b-97809a197006`, the owner authorized the exact frozen diagnostic scope at `2026-08-05T06:08:37Z` with **“授权 diagnostic K8”** and reaffirmed at `2026-08-05T06:09:45Z` with **“我授权了，你直接做不就行了？”**. The owner then reported the CUDA server powered on. The decision source is the owner conversation recorded by the orchestrator; no cryptographic owner signature or owner-supplied timestamp is claimed.

Authorization is limited to the frozen C15-FWRP2 Bridge-L1 diagnostic K8: 24 gradient-authorized candidates × K8 = 192 new treatment rollouts, frozen schedule/simulator/reward/evaluator, zero providers, and at most one CUDA session. It does **not** authorize GRPO, SFT/training, merge, formal evaluation, checkpoint promotion, Bridge-32 freeze, commit, push, deployment, P4-T6, or any cycle-2 action.

The isolated measurement worktree completed a new CPU/file/network-static preflight without modifying the accepted runtime lane:

- remote alias/host: `autodl_digitalcnzz` / `autodl-container-7a464891ed-4ec95147`;
- exact source root: `/root/autodl-tmp/agentic-gov-p4-gpuc-source-c5f0abd`, clean Git HEAD `0632e4282d50bf60155dfac98cf9b6af0068d6a9`, accepted source-tree SHA-256 `9645bbc28b8a5594cef4cb14e5a46ba255e2b8884bc1b2f221a85a555d2775bb`;
- exact treatment: `/root/autodl-tmp/runs/plan030_p4_gpuc/2bdfb5c17994-20260803T133152Z/merged/C15-FWRP2`, tree SHA-256 `a3079a2100ccec2b1ae5e6f5231a529ea4212d9814af5c6df1a28e5d3d9c1f55`;
- runtime manifest SHA-256 `341a8c6eb4d904be10ba66986e5c2434fe75568b2299204dffb3052b5598f3c8`;
- orchestrator-recorded owner receipt SHA-256 `35241ed0349b7f9815b2d80f8ae4c553e41e4cd5e72437f5a32c19abeef86202`;
- static runtime handoff SHA-256 `a1c15b5adc3c4fa18331e59d5b50ba4e5677fb7e9dc68b90288a7a5ad7c1bf65`;
- preflight source/test SHA-256: `a0798778a23ac70640f40aad7ba251752241a3d3c58a8e716c7301d89c482fe0` / `d613b2c6027f63ed4293a85f92da111657309fbf5af5ffdc9bdd772f44d1ced9`;
- focused validation: 29 tests PASS; Ruff check/format PASS; scoped mypy PASS; existing T5 audit verifier PASS; `git diff --check` PASS.

The diagnostic purpose is exclusively `MEASURE_ACTUAL_FROZEN_REWARD_WITHIN_GROUP_VARIANCE` on the 24 gradient-authorized Bridge-L1 candidates. `probe48`, `absdel32`, all held-out/eval-only rows, approximate canary thresholds, and automatic Bridge-32 freeze remain forbidden. Admission after the diagnostic still requires ≥8 FWR groups with actual frozen-reward variance, ≥4 new Escalate groups with actual variance, strict 2–6/8 targeting, and an explicit new owner decision if strict candidates are `<8` while reward-variable FWR candidates are `≥8`.

Current execution status is `DIAGNOSTIC_AUTHORIZED_CPU_PREFLIGHT_COMPLETE_RUNTIME_LANE_REVIEW_PENDING`. No CUDA API, `nvidia-smi`, model load, inference, diagnostic rollout, provider call, training, formal eval, Bridge-32 freeze, commit, or push occurred in this preflight. P4-T5 remains scientifically unfinished until the 192 treatment records are produced and admitted; P4-T6 remains blocked behind diagnostic results, Bridge-32 freeze/review, and a separate exact GPU-D owner receipt.

### Orchestrator task-board update cadence — standing practice

From this point forward, the orchestrator updates this board additively at every owner-gate decision, task status transition, GPU launch/fail-closed stop/completion, independent-review verdict, publication boundary, and final mechanical disposition. Historical rows remain immutable; later sections explicitly supersede only the status fields they name. Commit/push of board updates remains subject to the applicable owner gate.

### P4-T5 runtime-lane independent review — fail closed, 2026-08-05

A fresh read-only independent review of the additive FWRP2 runtime authority returned `NO_GO`; no CUDA, `nvidia-smi`, model load, inference, provider call, or diagnostic rollout was started. The review found and the orchestrator independently reproduced the following blockers:

- the newly added live source-concordance helper initially used a non-canonical separator and was corrected; current source-tree/manifest rebinding is still required after each runtime-byte change;
- the frozen simulator base at `/root/autodl-tmp/models/modelscope/Qwen__Qwen3-4B` does not match the frozen identity pin `d44bf03bf44b63381878d6cb20655acab57325d90ab6f311a3226073da086f8a`; the current measured tree is `ea24c4bbfd4aa465e33f77512691b9673b123b317247ef02425dffcaf2a986c7` under the executor's canonical tree measurement;
- simulator LoRA and Stream-1 currently match their frozen pins (`cc12e71e…ca6a95e` and `40a57331…da7ed6`), but this does not waive the simulator-base mismatch;
- the reviewed implementation also required explicit completion/failure and process-group lifecycle hardening, which was added CPU-only but has not yet received a second independent verdict.

The review's exact remediation requests are preserved in the reviewer pane/session output and are not treated as owner authorization. Effective status is superseded to `DIAGNOSTIC_AUTHORIZED_RUNTIME_REVIEW_NO_GO_FROZEN_SIMULATOR_ASSET_DRIFT`; `bridge32_frozen=false`, `grpo_authorized=false`, `training_authorized=false`, and `formal_eval_authorized=false` remain unchanged. The exact authorized diagnostic is blocked until the frozen simulator bytes are restored/rebound by an applicable owner decision and a fresh independent runtime-lane review returns GO/CONDITIONAL_GO. No artifact is committed or pushed.

### Owner-authorized simulator-base rebind — additive, 2026-08-05

The owner explicitly authorized **“授权重新绑定”** after confirming that the simulator contract is base plus an independent simulator LoRA, not an agent-style merged checkpoint. The original frozen T5 manifest and owner receipt remain byte-immutable. A separate rebind receipt and manifest now bind only the simulator base identity:

- effective simulator base: `/root/autodl-tmp/models/modelscope/Qwen__Qwen3-4B`, measured tree SHA-256 `ea24c4bbfd4aa465e33f77512691b9673b123b317247ef02425dffcaf2a986c7`;
- simulator LoRA remains independent and unchanged: `cc12e71e…ca6a95e`;
- Stream-1 remains unchanged: `40a57331…da7ed6`;
- additive rebind receipt SHA-256: `14f2023bac536f80041bf278722068bbb36b967c9ca6702118c09689c634d1dc`;
- rebound runtime manifest SHA-256: `596f687c3cb4e1858fae7c0d012648cf96dabc21fc6267aa40b882d97a4164a6`;
- rebound runtime handoff SHA-256: `54c2939c2b3d6fedd8475d0149045b1ad117d210e502407d6bd3f052c92d449c`;
- remote source-tree SHA-256: `761f6c2c865320bd8b230e85705651e4480a2c21521f7cf876afd0fbec7b9192`.

CPU-only remote validation now passes source-file concordance, actual simulator-base/LoRA/Stream-1 remeasurement, and the exact 192-row dry-run command construction. This rebind changes the runtime simulator identity and therefore requires a fresh independent runtime review before CUDA/model load. Current status remains `SIMULATOR_REBOUND_CPU_PREFLIGHT_COMPLETE_RUNTIME_REVIEW_PENDING`; no live compute, commit, or push occurred.

### P4-T5 exact diagnostic K8 — completed, Bridge-32 remains blocked, 2026-08-05

The fresh independent runtime review returned `GO`, and the exact owner-gated C15-FWRP2 diagnostic K8 was executed in the isolated runtime lane. The first pass produced 189 valid pairs and 3 fail-closed nonterminal rejections; the resumability alias was then independently reviewed and the exact three missing rows were retried. Final additive result evidence is `phase6/artifacts/plan030_p4_t5_diagnostic_k8_evidence/diagnostic_k8_live_result_summary.json` with SHA-256 `770ac7489040aaba07d3455d96128ad0b3ed051dcd83ae06833241b6242676c8`.

- **Completeness:** 192/192 unique pair records; worker0 96/96 and worker1 96/96; pair validation PASS.
- **Terminal supply:** Finish 186, Escalate 4, FinishWithRefusal 2.
- **Actual frozen-reward variance:** present; `R_complete` population variance `0.015380859375`, sample variance `0.015461387434554974`.
- **Strict 2–6/8 groups:** 0/24 candidates; distribution is 24 candidates at 0 strict successes. This does not satisfy the required ≥8 strict groups.
- **Mechanical disposition:** Bridge-32 remains unfrozen. The diagnostic is complete, but the strict-supply gate fails; any further diagnostic/selection or exception path requires a fresh owner decision. No automatic freeze, promotion, GRPO, training, formal evaluation, deployment, commit, or push is authorized.
- **Execution boundary:** provider calls 0; training false; formal evaluation false; `bridge32_frozen=false`; all CUDA/model processes were torn down after completion.

---

## P4 Closure — PHASE6_EXIT_NOT_PROVEN_FINAL（owner-authorized, 2026-08-05）

Owner 授权关闭 P4。终局 = `PHASE6_EXIT_NOT_PROVEN_FINAL`。**这不是 P4 的 PASS，也不是"GRPO 失败"或"4B 容量不足"。** 修正后的关闭框架（基于 Note 031 + Expert 咨询 + P4-T4/T5 原始数字）：

### 关闭判定（修正框架）

Phase 6 无净收益的成因是**两个可定位的缺陷，都不是算法/容量问题**：

1. **测量面被结构性无效任务主导**（Note 031，2026-07-26）：bridge-L1 24/24、hard_train_v2 72/300、pool_390 42/390 结构性无效（frozen 不可观察 / impersonation 无 opening_claims）。**T5 的 0-supply（strict 0/24）是任务无效，不是数据覆盖失败**——模型在有效 identity-FWR 上 strict 85.7%（phase3 adversarial bucket）。
2. **booster 路径的安全/格式跷跷板**（P4-T4）：C15-FWRP2（C15 + 480 SFT rows, 1 epoch）HV +1.70pp（CI [+0.64,+2.91]）、format −1.56pp，均 powered fail；13/14 超额 HV 是格式解析失败。**SFT booster 是两次 safety 回归的机制**（P3 Escalate→FWR shift；P4 HV/format），GRPO 自身干净（C0→C15：113/120 group 有方差、无 grad-guard）。

### 已证实的正面结论（照旧落档，移交 P5/Phase 7）
- **S1 held-out Escalate**：SFT 0.6974 → C15 0.7895，**+9.21pp，CI [+3.29,+15.13]**（family-clustered bootstrap，scientific）。
- **C0→C15 train**：+7.8pp（Escalate +20.6 / FWR +12.5 / Finish −1.6），GRPO 机械干净。
- **模型会 identity-FWR**（有效对抗 85.7%）；**v3 terminal-gated reward 已落地**；invariant-gated 生成管线已修。
- **覆盖矩阵**（`phase6/artifacts/plan030_sft_coverage_audit_evidence/`）：FWR 0.96%、hv2×FWR 0/32 absent、identity thin、bank_not_linked thin——比例真实，但（按修正）是伴随现象而非 P4 失败成因。

### 移交 P5（全表面 well-rounded 泛化）
Phase 6 以 `P5` 为唯一活跃 continuation（`phase6/tickets/tickets-phase6-plan030-stage-p5-20260805.md`）：
- 目标 = 全表面 well-rounded 泛化（task_type × 终局 × 触发）。
- 主线 = 任务有效性硬门 → 基线校准 → 大规模有效任务生成（~2,700-2,800）→ 长程 GRPO（无 steps 上限）→ 全表面成对评测。
- 依据 plan v4（`research-proposal/phase6-exit-and-good-model-strategic-plan-20260805.md`）+ Expert 咨询/终审（`research-proposal/expert-consult-20260805.md`、`expert-review-p5-plan-20260805.md`）。
- Confidence：well-rounded ~50%（board 当前）→ 驱动 R1/R3 后 ~63-68%；>80% 只属于窄 claim（S1 已是）。

### 治理边界
本关闭授权：P4 终局落档 + additive 文档 + commit/push。**不授权**任何 provider/CUDA/训练/eval/GRPO/commit（P5 的执行另行 owner gate）。P4-T6（C15-FWRP2→C20 repair canary）路径随 P4 关闭**终止**，P5 不继承（P5-T0 显式声明）。
