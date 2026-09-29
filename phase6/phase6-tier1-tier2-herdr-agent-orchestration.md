# Phase 6 Tier 1 / Tier 2：Herdr 本地与 CUDA 远程多 Agent 编排

> 日期：2026-07-10（2026-07-13 修订 CUDA Agent 拆分）
> 适用范围：`spec-phase6-tier1-tier2-rl-effectiveness-20260709.md` 与 `tickets-phase6-tier1-tier2-20260709.md`
> 目标：说明 Dev 常驻 Agent 与 CUDA 任务级短生命周期 Agent 的角色边界、运行环境、ticket DAG、Herdr remote 调度方式，以及代码与运行产物的交接关系。

---

## 2026-07-19 prospective override：S4-R

S4/T8 已关闭为 `executed, rejected`。下文原 T1–T13 编排保留为历史
执行说明；尚未执行的 T9–T13 路径由 Amendment A5 和
`phase6/tickets/tickets-phase6-s4r-target-aligned-recovery-20260719.md`
前瞻替代。不得用本文件后文的旧 Wave 5、T9–T13 Agent 表启动新任务。

### S4-R 最小执行骨架

```text
Dev SR1 exposure audit                    [done]
  → Dev SR2 capability/power contract     [done, accepted-with-actions]
  → Dev SR3 data generation               [done, ACCEPTED 2026-07-20; Commit A 8f020b4…]
  → CUDA SR3 frozen probe                 [complete, ACCEPT_WITH_DEVIATION; power OFF, no lease]
  → Dev SR4 sampler-v3 + offline exposure preflight   [prospective ABF canary-only amendment applied; pending SR5]
  → conditional SR5 probe/K/booster
  → CUDA SR6 single-arm 10-step mechanical validation
  → CUDA SR7 first 50-total-step candidate
  → CUDA SR7 hard-development eval
  → optional owner-justified doubling extension after deterministic total-horizon replay
  → Dev SR8 untouched final-panel generation/freeze
  → CUDA SR8 one-shot final eval
```

### S4-R status note (2026-07-20 / SR3 closure)

- SR3 Dev generation **accepted** after post-generation review: hard-train-v2
  n=300, seed 20260719, Flash=300/Pro=0, reserved exclusion 892,
  concentration gates pass. Pool immutable under Commit A
  `8f020b4dfff40cbd279faeff95a345cd40c76fce`
  (`phase6/data/hard_train_v2/`).
- SR3 K=16 s1 recheck is **complete, `ACCEPT_WITH_DEVIATION`**, rather than a
  clean PASS. Both GPU shards wrote exactly 144 raw details, then exited 1 in
  sidecar aggregation because frozen shard manifests lacked
  `expected_terminal_action`. The accepted offline repair is proven to alter
  only that field, sourced exactly from frozen candidate and staged metadata.
  Effective route manifests are frozen only in
  `s4r2_sr3_k16_s1_recheck_20260720_101442/classification_k16_overlay/`:
  direct_rl=102, curriculum=92, canary=106, rejected=0, s1_recheck=0.
- CUDA power is **OFF** and no Phase 6 GPU lease is active. `hard_train_v2`
  and K8 evidence are immutable. Closure evidence:
  `phase6/artifacts/s4r2_sr3_dev_evidence/sr3_k16_closure_adjudication.{json,md}`.
- SR4 Dev-only sampler-v3, focused tests, and deterministic 10/50-step
  exposure replays are remediated. Under the owner-approved prospective SR2
  amendment (2026-07-21, canary-only ABF), `account_balance_query × Finish`
  is exactly 0% among gradient-eligible non-canary training groups and is
  retained as canary-monitor-only; the 18 ABF canary rows stay non-gradient
  and excluded from backend.train, drop-gate, AP/AF, source-share and
  concentration denominators. SR8/final-eval ABF × Finish representation
  remains 2%–10% unchanged. The ABF non-canary training blocker is removed;
  SR4 still requires separately accepted SR5 curriculum activation before
  SR6. Existing curriculum rows remain selected/audited but non-gradient
  until separately accepted SR5. No final holdout has been generated.
  Historical SR4 evidence (`phase6/artifacts/s4r2_sr4_dev_evidence/`) is
  immutable and unchanged; prospective amendment evidence is at
  `phase6/artifacts/s4r2_sr4_amendment_evidence/`.
- Immutable S4/S4-R1 evidence is not rewritten.
- The prospective doubling-scale contract is **owner-confirmed governance
  only** at
  `phase6/artifacts/s4r_scale_protocol_evidence/prospective_doubling_scale_contract.json`.
  The owner approved the prospective SR2 canary-only ABF amendment
  (2026-07-21), which is a training-exposure semantics change only and does
  not authorize provider calls, CUDA, probes, training, SR5, sampler
  mechanics changes beyond the ABF training exception, or final holdout
  access. The rejected `S4-R2-SR3-ABF-DELTA1` narrow-reopen draft was never accepted or executed; its four untracked roots were owner-authorized deleted at HEAD
  `721c9e4`; four ignored compiled remnants were also owner-authorized deleted.
  The record at
  `phase6/artifacts/s4r2_sr4_amendment_evidence/rejected_abf_delta1_cleanup_record.json`
  contains deletion-time operator observations only: the untracked/ignored
  paths, hashes, and bytes were not independently verified or anchored by a
  pre-delete Git commit or immutable snapshot.
  CUDA probe still requires separate confirmation.

### S4-R Agent 边界

| Agent | 环境 | 单一职责 | 启动条件 |
|---|---|---|---|
| `dev-s4r-exposure` | Dev | SR1 joined audit 与 concentration report | S4-R0 close |
| `dev-s4r-contract` | Dev | SR2 target ranges、MDE/power、final protocol | SR1 accepted |
| `dev-s4r-data` | Dev | SR3 hard-train-v2 生成与 invariants | SR2 accepted — **generation ACCEPTED** |
| `cuda-s4r-probe` | CUDA | SR3 K=8 probe + K=16 s1 recheck | **SR3 complete, `ACCEPT_WITH_DEVIATION`**; no rerun, CUDA power OFF, no active lease |
| `dev-s4r-sampler` | Dev | SR4 sampler-v3、单测、10/50-step replay | SR3 route frozen |
| `cuda-s4r-terminal-probe` | CUDA | SR5 target curriculum probe | 仅目标格子触发 |
| `cuda-s4r-booster-data` | CUDA | SR5 verified trajectories | easiest L1 pass@32=0 |
| `cuda-s4r-booster-patch` | CUDA | SR5 SFT patch | verified data accepted |
| `cuda-s4r-booster-reprobe` | CUDA | SR5 patch 后重 probe | patch safety accepted |
| `cuda-s4r-sampler-smoke` | CUDA | SR6 单臂 10-step mechanical run | SR4 + required SR5 accepted |
| `cuda-s4r-candidate-run` | CUDA | SR7 first 50-total-step candidate, then only owner-justified total-horizon continuation | SR6 accepted; each extension has a passing deterministic capacity replay |
| `cuda-s4r-dev-eval` | CUDA | SR7 当前 hard-dev paired eval | candidate archived |
| `dev-s4r-final-panel` | Dev | SR8 按冻结协议生成/校验 final panel | candidate hash frozen |
| `cuda-s4r-final-eval` | CUDA | SR8 one-shot paired final eval | panel power/disjoint gates pass |

### S4-R 资源和科学约束

- CUDA 仍严格一次一个 execution unit 持有 lease。
- 不创建旧 sampler Arm A；S4 B2 只作 observational reference。
- SR6 不设 efficacy 方向门，只验 exposure、concentration、方差、稳定性
  与安全。
- Rolling rescreen 没有 S4-R Agent；只有 SR7 实际观察到持续饱和或目标
  配额侵蚀后才能另提 prospective ticket。
- Reward audit 只检查 FWR/Escalate terminal-action ordering，只阻塞
  对应 SR5 分支。
- 当前 hard-val 只用于 SR7 development selection；SR8 必须使用新
  family-disjoint panel，并在执行前验证冻结的 `MDE <= 1.5pp`、
  `power >=80%`。
- 若使用 SFT booster，SR7/SR8 必须同时保留 original SFT、
  post-booster 与 final candidate 三个冻结 checkpoint 身份。

---

## 1. 总体结论

采用 **1 个 orchestrator + 5 个 Dev 常驻 Agent + 11–15 个 CUDA 任务级短生命周期 Agent**：

- **Dev machine：A1–A5**
  - 按稳定模块 seam 持续负责代码、单测、程序化数据生成、统计分析和最终报告。
- **CUDA server：按执行单元创建 Agent**
  - 每个 Agent 只消费一个冻结的 task packet，只执行一个 ticket 或一个 ticket 内单一 GPU 阶段。
  - 必选执行单元 11 个；若触发 T10/T11，最多增加 4 个条件执行单元。
  - Agent 完成 handoff 后停止或归档，不复用于下一个 ticket，避免上下文跨任务累积。
- **Orchestrator**
  - 冻结接口、合并代码、生成 task packet、控制代码/数据同步、串行发放 GPU lease，并通过 `herdr --remote` 启停对应 CUDA Agent。

CUDA 拆分解决的是**会话上下文隔离**，不是 GPU 并发：远程 Herdr 可以保留多个 Agent 记录，但 2×A6000 同一时刻仍只有一个执行单元持有 GPU lease。

```mermaid
flowchart LR
    O["Orchestrator<br/>Review / Merge / Packet / Lease / Gate"]

    subgraph DEV["Dev machine · macOS arm64 · 本地 Herdr"]
        A1["A1 Probe Contract<br/>T1"]
        A2["A2 Pool / Sampler<br/>T3 · T10 · T12"]
        A3["A3 Hard Data<br/>T5 · T7 data-side"]
        A4["A4 Eval / Statistics<br/>T6 · T8/T13 analysis"]
        A5["A5 Escalate Curriculum<br/>T9 · T11 recipe"]
    end

    subgraph CUDA["CUDA server · 2× RTX A6000 · 远程 Herdr"]
        CP["CUDA control workspace<br/>queue / lease / monitors"]
        P["Probe Agents<br/>T2 · T7 · T9 · T11-reprobe"]
        R["Run Agents<br/>T3 · T4 · T8 · T10 · T12 · T13"]
        E["Eval Agents<br/>T6 · T8-eval · T13-eval"]
        S["Booster Agents<br/>T11-data · T11-patch"]
        GPU["单一 GPU lease<br/>GPU0 + GPU1"]
    end

    O --> A1
    O --> A2
    O --> A3
    O --> A4
    O --> A5
    O == "herdr --remote" ==> CP
    CP --> P
    CP --> R
    CP --> E
    CP --> S
    P --> GPU
    R --> GPU
    E --> GPU
    S --> GPU
```

---

## 2. Herdr 控制面

Dev 与 CUDA 各自运行一套持久 Herdr session。Dev workspace 按稳定职责常驻；CUDA session 只让 control workspace 与 shell monitor 常驻，coding agent 按 task packet 即时创建。

```mermaid
flowchart TB
    USER["User / Orchestrator"]

    subgraph LOCAL_HERDR["Local Herdr session: phase6-dev"]
        OW["orchestrator workspace"]
        W1["workspace: p6-probe"]
        W2["workspace: p6-train"]
        W3["workspace: p6-harddata"]
        W4["workspace: p6-hardval"]
        W5["workspace: p6-escalate"]
    end

    subgraph REMOTE_HERDR["Remote Herdr session: phase6-cuda"]
        RW["workspace: p6-cuda-control"]
        Q["CUDA execution queue<br/>packet + lease state"]
        CA["ticket-scoped agents<br/>cuda-t2-probe / cuda-t4-b1 / …"]
        MON["shell panes:<br/>nvidia-smi / logs / processes"]
        ARC["stopped/archived agents<br/>只保留审计记录"]
    end

    USER -->|"herdr --session phase6-dev"| LOCAL_HERDR
    USER -->|"herdr --remote gpu-server<br/>--session phase6-cuda"| REMOTE_HERDR

    OW --> W1
    OW --> W2
    OW --> W3
    OW --> W4
    OW --> W5

    RW --> Q
    RW --> MON
    Q --> CA
    CA --> ARC
```

建议命令：

```bash
# 本地 Dev Herdr
herdr --session phase6-dev

# 远程 CUDA Herdr
herdr --remote gpu-server --session phase6-cuda

# 示例：T2 到达 frontier 后才创建 T2 专属 Agent
herdr agent start cuda-t2-probe \
  --cwd /root/agentic-gov \
  --no-focus \
  -- pi
```

当前 Herdr `0.7.1` 的 `agent send` 写入的是 literal text。显式附加换行更稳妥。首条消息只给 packet 路径和执行阶段，不把整份 spec/tickets 再塞入会话：

```bash
herdr agent send cuda-t2-probe $'读取 /root/agentic-gov/phase6/cuda-packets/T2/task_packet.md；仅执行 preflight，未获 GPU lease 前不得启动正式 probe。\n'
```

等待与读取：

```bash
herdr agent wait cuda-t2-probe --status working --timeout 30000
herdr agent wait cuda-t2-probe --status idle --timeout 7200000
herdr agent read cuda-t2-probe --source recent-unwrapped --lines 200
```

任务验收并写完 handoff 后，不再向 `cuda-t2-probe` 派发 T3/T4 等后续任务；后续 ticket 创建新 Agent。

> Agent 回到 `idle` 只表示当前会话任务结束。若它启动了后台 probe/train/eval，不代表 GPU 进程已经结束；释放 lease 前仍需检查 PID、history、run status 与日志。

---

## 3. Agent 角色与环境边界

```mermaid
flowchart TB
    subgraph DEV_ROLE["Dev machine：代码与分析"]
        D1["A1<br/>Sidecar contract<br/>纯函数与单测"]
        D2["A2<br/>Pool / sampler / online rescreen<br/>实现与单测"]
        D3["A3<br/>Hard Task Factory<br/>golden / invariant / family"]
        D4["A4<br/>Hard val / bootstrap CI<br/>最终效果报告"]
        D5["A5<br/>Escalate L1–L3<br/>booster recipe"]
    end

    subgraph GPU_ROLE["CUDA server：任务级执行 Agent"]
        CP["cuda control<br/>packet / queue / lease"]
        P["Probe<br/>T2 · T7 · T9 · T11-reprobe"]
        TR["Train / Smoke<br/>T3 · T4 · T8 · T10 · T12 · T13"]
        EV["Eval<br/>T6 · T8-eval · T13-eval"]
        BF["Booster<br/>T11-data · T11-patch"]
    end

    D1 -->|"probe contract"| P
    D2 -->|"train code + run config"| TR
    D3 -->|"hard candidates"| P
    D4 -->|"hard val manifest"| EV
    D5 -->|"curriculum candidates"| P
    D5 -->|"booster recipe"| BF

    CP --> P
    CP --> TR
    CP --> EV
    CP --> BF

    P -->|"sidecar / triage handoff"| D1
    P -->|"bucket result"| D3
    P -->|"Escalate result"| D5
    EV -->|"detail + summary"| D4
    TR -->|"history + run report"| D4
    BF -->|"checkpoint lineage"| D5
```

### A1 — Probe Contract Engineer（Dev）

负责：

- T1 learnability sidecar schema。
- detail rows → per-task 聚合纯函数。
- strict/fallback pass criterion。
- pass@8/pass@32 合并与记录。
- synthetic fixture 单测。

不负责：真实 checkpoint rollout、全池 T2 probe。

### A2 — Pool / Sampler / Rolling Rescreen Engineer（Dev）

负责：

- T3 sidecar join、80/10/10、pair 原子性。
- sampler Escalate 配额和 learnability metrics。
- T10 per-bucket K boost 代码。
- T12 online success_count 与 bucket migration。

不负责：真实 ART train step、30+ step GPU 验收。

### A3 — Hard Task Factory Engineer（Dev）

负责：

- T5 首批 300–500 条 hard task。
- golden_chain、policy version、family split invariant。
- T7 candidate/queue/manifest 的数据侧处理。

不负责：根据模型表现自行猜测 learnability bucket。

### A4 — Hard Val / Evaluation / Statistics Engineer（Dev）

负责：

- T6 hard val 生成和 family disjoint。
- task-level bootstrap CI。
- 旧 val canary 对比。
- T8/T13 的最终统计结论和 experiment note。

不负责：在 Dev 上加载真实 SFT/RL checkpoint。

### A5 — Escalate Curriculum / Booster Engineer（Dev）

负责：

- T9 L1/L2/L3 数据和放开规则。
- T11 booster recipe、replay 比例和 checkpoint lineage 约束。
- 根据 T2/T9/T11 probe Agent 返回的 pass@8/pass@32 做三岔决策。

### CUDA — Task-scoped Execution Agents（CUDA server）

CUDA 不再设置跨 T2–T13 的常驻 `A6`。每个执行单元使用独立 Agent 名称、独立 packet、独立 run dir 和独立 handoff。

| Agent 名称 | 执行单元 | 创建条件 | 上游输入 | 完成即交付 |
|---|---|---|---|---|
| `cuda-t2-probe` | T2 全池 pass@8 + Escalate K=32 | T1 accepted | probe contract、checkpoint、抽样计划 | 正式 sidecar、分布报告、三岔结果 |
| `cuda-t3-smoke` | T3 真实 1-step smoke | T3 Dev code synced | pool/sampler config、小 sidecar | smoke report、metrics、兼容性结论 |
| `cuda-t7-hard-probe` | T7 新 hard 实例 pass@8 | T5/T7 data ready | candidate manifest、probe contract | sidecar、train/curriculum/canary manifest |
| `cuda-t6-baseline-eval` | T6 SFT baseline 双 val | hard val frozen | SFT checkpoint、hard/old val | eval detail/summary、baseline metrics |
| `cuda-t4-b1` | T4 10–15 step B1 | T2/T3 accepted | frozen pool、起点 checkpoint | history、run report、B1 acceptance evidence |
| `cuda-t8-b2-run` | T8 50-step Tier 1 train | T4/T6/T7 accepted | Tier 1 pool、Tier 0 config | checkpoint lineage、history、train report |
| `cuda-t8-b2-eval` | T8 checkpoint 双 val | B2 checkpoint ready | B2 checkpoint、hard/old val | eval detail/summary，供 A4 bootstrap |
| `cuda-t9-escalate-probe` | T9 L1/L2/L3 probe | curriculum data ready | curriculum manifest、probe contract | 各层 pass@8/pass@32、放开依据 |
| `cuda-t10-kboost` | T10 K=16 成本/方差验证 | T2 触发条件成立 | bucket K config、目标桶 | wall/step、drop_rate、非零方差证据 |
| `cuda-t11-data` | T11 teacher + verifier 漏斗 | T9 L1 pass@32=0 | booster recipe、teacher/verifier config | verified trajectories、桶分布、拒收报告 |
| `cuda-t11-patch` | T11 SFT patch | verified data ready | verified data、replay、base checkpoint | patch checkpoint、格式/旧 val结果、lineage |
| `cuda-t11-reprobe` | T11 patch 后重 probe | patch accepted | patch checkpoint、目标桶 manifest | 新 sidecar、pass@8 是否脱零 |
| `cuda-t12-rescreen` | T12 30+ step rolling rescreen 验收 | T3/T4 + T12 code | online state config、训练池 | migration events、drop_rate/history、报告 |
| `cuda-t13-c-run` | T13 Tier 2 C-series train | T9 + 条件 T10/T11 complete | curriculum/K/patch 决策、起点 checkpoint | checkpoint lineage、history、train report |
| `cuda-t13-c-eval` | T13 checkpoint 双 val | C-series checkpoint ready | C checkpoint、hard/old val | Escalate/hard/old val 评测明细与摘要 |

其中必选执行单元为 11 个：T2、T3、T7、T6、T4、T8-run、T8-eval、T9、T12、T13-run、T13-eval。T10 增加 1 个；T11 若触发增加 3 个。

所有 CUDA Agent 共同遵守：

- 不自行改变 sidecar schema、Task Factory 接口、reward、sampler、验收阈值或最终 ADR/spec。
- 不依赖前一个 Agent 的聊天上下文；连续性只通过 commit、packet、manifest、run artifacts、checkpoint lineage 和 handoff 文件传递。
- 一个 Agent 只负责表中一个执行单元。失败重试可复用同一 Agent；需求变化或进入下一执行单元必须新建 Agent。
- Agent 完成后允许保留为 idle 供审计，但禁止继续接收别的 ticket；资源紧张时直接 stop/archive。

---

## 4. Ticket DAG

Tickets 是一个 fork–join DAG，不是 13 条互相独立的 pipeline。

```mermaid
flowchart TD
    T1["T1 Probe sidecar"]
    T2["T2 Full pool probe"]
    T3["T3 Pool + sampler integration"]
    T4["T4 B1 short run"]
    T5["T5 Hard instances v1"]
    T6["T6 Hard val"]
    T7["T7 New-instance probe gate"]
    T8["T8 Tier 1 B2 run"]
    T9["T9 Escalate L1–L3"]
    T10["T10 Bucket K boost<br/>conditional"]
    T11["T11 SFT booster<br/>conditional"]
    T12["T12 Rolling rescreen"]
    T13["T13 Tier 2 C-series"]

    T1 --> T2
    T1 --> T3
    T1 --> T7

    T5 --> T6
    T5 --> T7
    T5 --> T9

    T2 --> T4
    T3 --> T4

    T4 --> T8
    T6 --> T8
    T7 --> T8

    T3 --> T12
    T4 --> T12

    T2 --> T9
    T2 -. "存在 pass@8=0 且 pass@32>0" .-> T10
    T9 -. "L1 pass@32=0" .-> T11

    T9 --> T13
    T10 -. "若触发" .-> T13
    T11 -. "若触发" .-> T13
```

### Escalate 三岔

```mermaid
flowchart TD
    P8["Escalate L1 pass@8"]
    GT0{"pass@8 > 0?"}
    P32["追加 pass@32"]
    GT032{"pass@32 > 0?"}
    DIRECT["直接进入 RL"]
    KBOOST["T10：curriculum + bucket K=16"]
    BOOSTER["T11：500–1000 条 SFT booster"]
    REPROBE["Patch 后重新 probe"]

    P8 --> GT0
    GT0 -->|Yes| DIRECT
    GT0 -->|No| P32
    P32 --> GT032
    GT032 -->|Yes| KBOOST
    GT032 -->|No| BOOSTER
    BOOSTER --> REPROBE
    REPROBE --> P8
```

---

## 5. Dev 与 CUDA 的 ticket 分工

```mermaid
flowchart LR
    subgraph DEV_TICKETS["Dev 实现 / 数据 / 分析"]
        DT1["T1 code"]
        DT3["T3 code"]
        DT5["T5 data"]
        DT6["T6 hard-val definition"]
        DT7["T7 manifests"]
        DT9["T9 curriculum data"]
        DT10["T10 code"]
        DT11["T11 recipe"]
        DT12["T12 code"]
        DA["T8/T13 statistical analysis"]
    end

    subgraph CUDA_TICKETS["CUDA 任务级 Agent 执行 / 验收"]
        CT2["cuda-t2-probe"]
        CT3["cuda-t3-smoke"]
        CT4["cuda-t4-b1"]
        CT6["cuda-t6-baseline-eval"]
        CT7["cuda-t7-hard-probe"]
        CT8["cuda-t8-b2-run<br/>→ cuda-t8-b2-eval"]
        CT9["cuda-t9-escalate-probe"]
        CT10["cuda-t10-kboost"]
        CT11["cuda-t11-data<br/>→ patch → reprobe"]
        CT12["cuda-t12-rescreen"]
        CT13["cuda-t13-c-run<br/>→ cuda-t13-c-eval"]
    end

    DT1 --> CT2
    DT3 --> CT3
    DT5 --> CT7
    DT6 --> CT6
    DT7 --> CT7
    DT9 --> CT9
    DT10 --> CT10
    DT11 --> CT11
    DT12 --> CT12

    CT4 --> DA
    CT6 --> DA
    CT8 --> DA
    CT13 --> DA
```

| Ticket | Dev machine | CUDA server | CUDA Agent |
|---|---|---|---|
| T1 | 聚合函数、schema、单测 | 可选小 smoke | 不单设；由 `cuda-t2-probe` preflight 覆盖 |
| T2 | 抽样计划、报告模板 | **全池 pass@8、Escalate K=32** | `cuda-t2-probe` |
| T3 | pool/sampler/train integration | **真实 1-step smoke** | `cuda-t3-smoke` |
| T4 | 分析模板 | **10–15 step GRPO** | `cuda-t4-b1` |
| T5 | **300–500 条生成、golden/invariant** | 无需 GPU | 无 |
| T6 | hard val、family、bootstrap CI | **SFT baseline checkpoint 双 val eval** | `cuda-t6-baseline-eval` |
| T7 | candidate/queue/manifest | **新实例 pass@8** | `cuda-t7-hard-probe` |
| T8 | 显著性分析、最终 note | **50-step GRPO + 双 val** | `cuda-t8-b2-run` → `cuda-t8-b2-eval` |
| T9 | L1/L2/L3 生成和规则 | **各层 probe** | `cuda-t9-escalate-probe` |
| T10 | bucket K 代码和单测 | **K=16 成本/方差验证** | `cuda-t10-kboost`（条件） |
| T11 | booster recipe | **轨迹漏斗 + SFT patch + re-probe** | `cuda-t11-data` → `cuda-t11-patch` → `cuda-t11-reprobe`（条件） |
| T12 | 在线状态机与迁移逻辑 | **30+ step 验收** | `cuda-t12-rescreen` |
| T13 | 最终统计与 note | **Tier 2 run + 双 val** | `cuda-t13-c-run` → `cuda-t13-c-eval` |

---

## 6. 代码与运行产物的数据面

`herdr --remote` 提供控制面，但不替代代码/数据同步。

```mermaid
sequenceDiagram
    participant O as Orchestrator
    participant D as Dev Agent
    participant R as Dev Repo / Integration
    participant S as Offline Sync
    participant P as CUDA Task Packet
    participant C as Ticket-scoped CUDA Agent
    participant G as GPU Run
    participant A as CUDA Run Artifacts / Handoff

    O->>D: 派发实现 ticket
    D->>D: 编码 + 单测
    D-->>O: commit SHA + test report
    O->>R: review + merge
    R->>S: dev1-to-cuda package
    S-->>O: CUDA apply status
    O->>P: 冻结 commit / inputs / command / acceptance
    O->>C: 创建专属 Agent，仅发送 packet 路径
    C->>P: 读取最小任务上下文
    C->>C: preflight + 申请 lease
    C->>G: probe / eval / train / SFT
    G-->>A: sidecar / history / report / checkpoint lineage
    C-->>A: handoff.json + final_status.md
    C-->>O: run dir + handoff path
    A->>S: cuda-run package
    S->>R: 回传非 checkpoint 产物
    O->>D: 派发分析或修复
    O->>C: stop/archive，不追加下一个 ticket
```

### Dev → CUDA

```text
Dev Agent branch
→ coordinator review
→ integration commit
→ PROFILE=cuda sync package
→ CUDA apply
→ freeze task packet
→ start ticket-scoped CUDA Agent
→ preflight + GPU lease
→ GPU run
```

### CUDA → Dev

建议回传：

- `config.env`（不得含 secret）
- `learnability_sidecar.jsonl`
- pass 分布与 Escalate triage
- `run_report.json` / `run_report.md`
- history、metrics、必要日志
- W&B offline files（如需要）
- startup/final status

默认不回传：

- checkpoints
- `*.safetensors`
- `*.bin`
- `*.pt`
- 模型/cache
- `.env`

T11 patch checkpoint 可继续保留在 CUDA，后续 RL 直接引用；Dev 记录其 lineage、路径和摘要。

### CUDA Agent 之间的连续性

禁止依赖“上一个 CUDA Agent 记得什么”。每个执行单元的输入只能来自以下可审计载体：

1. integration commit 与 sync package checksum；
2. 上游 manifest / sidecar / run report；
3. CUDA 本地 checkpoint 的绝对路径与 lineage 摘要；
4. orchestrator 冻结的 `task_packet.md`；
5. 上游执行单元写出的 `handoff.json`。

建议每个 run dir 至少包含：

```text
$RUN_DIR/
├── task_packet.md
├── gpu_lease.json
├── startup_status.md
├── final_status.md
├── handoff.json
├── config.env
├── run_report.json
└── run_report.md
```

`handoff.json` 至少记录：

```json
{
  "ticket": "T8",
  "execution_unit": "T8-run",
  "agent": "cuda-t8-b2-run",
  "status": "accepted",
  "dev_commit": "<sha>",
  "inputs": {"checkpoint": "<path>", "pool_version": "<version>"},
  "outputs": {"checkpoint": "<path>", "history": "<path>", "report": "<path>"},
  "acceptance": {"passed": true, "failed_checks": []},
  "next_execution_unit": "T8-eval"
}
```

---

## 7. 每个 CUDA 执行单元的远程派发状态机

```mermaid
stateDiagram-v2
    [*] --> DevImplement
    DevImplement: Dev Agent 实现 / 生成 / 单测

    DevImplement --> Review: commit + tests
    Review --> DevImplement: review 不通过
    Review --> SyncToCuda: review 通过

    SyncToCuda --> FreezePacket
    FreezePacket: 冻结 task_packet.md 与上游 handoff
    FreezePacket --> StartAgent
    StartAgent: 创建 ticket-scoped CUDA Agent
    StartAgent --> CudaPreflight

    CudaPreflight --> DevImplement: 代码/数据缺陷
    CudaPreflight --> FreezePacket: packet/运行配置缺陷
    CudaPreflight --> AcquireLease: 环境与输入通过
    AcquireLease --> CudaRun: GPU lease 获得

    CudaRun --> RuntimeFailure: OOM / traceback / mismatch
    RuntimeFailure --> DevImplement: 需要代码修复
    RuntimeFailure --> FreezePacket: 仅 packet/配置修复
    RuntimeFailure --> CudaPreflight: 同执行单元可直接重试

    CudaRun --> WriteHandoff: run 完成
    WriteHandoff: final status + report + handoff.json
    WriteHandoff --> ReleaseLease
    ReleaseLease --> DevAnalysis
    DevAnalysis --> Accepted: acceptance 通过
    DevAnalysis --> DevImplement: 软件/数据问题
    DevAnalysis --> FreezePacket: 仅需重跑

    Accepted --> StopArchive
    StopArchive: stop/archive Agent，禁止接收下一 ticket
    StopArchive --> [*]
```

同一执行单元的运行失败可以在原 Agent 内重试，因为上下文仍围绕同一个 packet；一旦 packet 的目标、输入 checkpoint、验收口径或 ticket 发生变化，应结束旧 Agent 并创建新 Agent。

---

## 8. 推荐开工波次

```mermaid
flowchart TB
    W0["Wave 0<br/>Tier 0 收口、冻结 integration base"]
    W1["Wave 1<br/>A1:T1 ∥ A3:T5"]
    W2["Wave 2<br/>cuda-t2-probe ∥ Dev:T3/T6/T7"]
    W3["Wave 3<br/>T3-smoke → T7-probe → T6-eval → T4-B1"]
    W4["Wave 4<br/>T8-run → T8-eval ∥ A2:T12 development"]
    W5["Wave 5<br/>T9-probe → conditional T10/T11 → T12/T13"]

    W0 --> W1 --> W2 --> W3 --> W4 --> W5
```

### Wave 0

- 完成当前 Tier 0 fuse 修改与测试。
- 合并为新的 integration base。
- 不从 dirty working tree 创建 Tier 1/2 正式 worktree。

### Wave 1

并行启动：

```text
A1：T1 Probe contract
A3：T5 Hard instances
```

### Wave 2

```text
cuda-t2-probe：T2 full probe（独立上下文）
A2 Dev：T3 pool/sampler
A4 Dev：T6 hard val
A3 Dev：T7 manifests
```

### Wave 3

GPU lease 串行交给四个独立 Agent：

```text
cuda-t3-smoke
→ cuda-t7-hard-probe
→ cuda-t6-baseline-eval
→ cuda-t4-b1
```

Dev 可并行：

```text
A5 Dev：T9 curriculum
A2 Dev：若 T2 触发则准备 T10
```

### Wave 4

```text
cuda-t8-b2-run：只负责 50-step train 与 checkpoint/history handoff
→ cuda-t8-b2-eval：只负责 hard val + old val
A2 Dev：T12 开发，默认 feature flag 关闭
```

为了保持 T8 的干净归因，建议 T12 可以并行开发，但不要在 B2 run 中无意启用。

### Wave 5

```text
cuda-t9-escalate-probe：T9 probe 三岔
→ cuda-t10-kboost（若 pass@8=0 且 pass@32>0）
或 cuda-t11-data → cuda-t11-patch → cuda-t11-reprobe（若 L1 pass@32=0）
→ cuda-t12-rescreen（独立 30+ step 验收）
→ cuda-t13-c-run → cuda-t13-c-eval
```

T12 与 T13 的先后可由 orchestrator 根据 GPU 时间窗调整，但不得由同一个 Agent 连续承接；每个执行单元仍需独立 packet 与 handoff。

---

## 9. CUDA 单租约规则

虽然远程 Herdr 可以有多个 ticket-scoped Agent、tab 和 pane，但 2×A6000 同一时间只允许一个 GPU 主任务、一个 lease owner。Agent 拆分不改变串行 GPU 队列。

```mermaid
flowchart TD
    Q["待执行 CUDA tickets"]
    L{"GPU lease 空闲?"}
    PRE["nvidia-smi + process preflight"]
    RUN["唯一主任务<br/>probe / eval / GRPO / SFT"]
    MON["startup / health monitoring"]
    RELEASE["写 report、释放 lease"]
    NEXT["下一个 CUDA ticket"]

    Q --> L
    L -->|No| Q
    L -->|Yes| PRE
    PRE --> RUN
    RUN --> MON
    MON --> RELEASE
    RELEASE --> NEXT
    NEXT --> L
```

不能并发的主任务包括：

```text
T2 probe
T3 real smoke
T4 GRPO
T6 checkpoint eval
T7 probe
T8 GRPO / eval
T9 probe
T10 K validation
T11 teacher/verifier / SFT / re-probe
T12 GRPO
T13 GRPO / eval
```

建议每个 run 写入：

```text
$RUN_DIR/gpu_lease.json
```

示例：

```json
{
  "ticket": "T4",
  "execution_unit": "T4-B1",
  "run_name": "phase6_tier1_b1_...",
  "owner": "cuda-t4-b1",
  "gpus": [0, 1],
  "started_at": "2026-07-10T00:00:00Z"
}
```

---

## 10. CUDA 标准运行环境

```mermaid
flowchart LR
    subgraph PATHS["CUDA filesystem"]
        REPO["/root/agentic-gov<br/>源码"]
        DATA["/root/autodl-tmp/data/stream1_v1.0<br/>数据集"]
        ART["/root/autodl-tmp/src/OpenPipe-ART-main<br/>ART + Python env"]
        RUNS["/root/autodl-tmp/agentic-gov-runs<br/>运行产物"]
        MODEL["/root/autodl-tmp/checkpoints + models<br/>模型与 checkpoint"]
    end

    CA["current ticket-scoped Agent<br/>lease owner"] --> REPO
    CA --> DATA
    CA --> ART
    CA --> RUNS
    CA --> MODEL
```

推荐环境：

```bash
export REPO=/root/agentic-gov
export DATA_ROOT=/root/autodl-tmp/agentic-gov-runs
export STREAM1=/root/autodl-tmp/data/stream1_v1.0
export ART_SRC=/root/autodl-tmp/src/OpenPipe-ART-main
export PYTHON_BIN=/root/autodl-tmp/src/OpenPipe-ART-main/.venv/bin/python

cd "$REPO"
export PYTHONPATH="$REPO/src:$REPO:${PYTHONPATH:-}"
```

2-GPU 已验证默认 topology：

```bash
export REWARD_MAX_CONCURRENCY=16
export AGENT_VLLM_EXTRA_ENGINE_ARGS_JSON='{"gpu_memory_utilization":0.70}'

export SIM_GPU_ID=0
export SIM_GPU_UTIL=0.3

export NLI_DEVICE=cuda
export NLI_GPU_ID=1
```

```mermaid
flowchart TB
    JOB["Phase 6 CUDA job"]
    G0["GPU0 · RTX A6000<br/>Trainer<br/>Simulator util=0.3"]
    G1["GPU1 · RTX A6000<br/>Agent vLLM util=0.70<br/>NLI"]

    JOB --> G0
    JOB --> G1
```

所有大型运行产物必须写到 `/root/autodl-tmp`。`/root/agentic-gov/phase6/runs/` 最多放指向真实 run dir 的 symlink。

---

## 11. CUDA 任务包模板

每次创建 CUDA Agent 时，应先落盘结构化 packet。Agent 首轮只读取该 packet 及 packet 明确列出的文件，不默认通读整份 spec、tickets、历史聊天或其他 run dir。

```text
Ticket: T4
Execution unit: T4-B1
Agent: cuda-t4-b1
Mode: CUDA execution only

Objective:
- one-sentence goal
- explicit non-goals

Source:
- dev commit: <sha>
- sync package: <name / sha256>
- expected pool/schema version: <version>
- relevant spec decisions: D15, D17
- ticket acceptance source: T4

Upstream handoffs:
- T2: <absolute path>/handoff.json
- T3: <absolute path>/handoff.json

Inputs:
- checkpoint: <path>
- dataset root: <path>
- sidecar: <path>
- pool version: <name>
- seed: <seed>

GPU lease:
- GPUs: 0,1
- topology: 2× A6000
- concurrent GPU jobs: forbidden
- lease file: <run dir>/gpu_lease.json
- auto-shutdown: yes/no

Commands:
- preflight command
- exact launcher or command
- permitted env overrides
- monitoring command

Allowed reads:
- exact source/config/manifest paths required for this unit

Allowed writes:
- /root/autodl-tmp/agentic-gov-runs/<run-name>/
- optional symlink under phase6/runs/

Forbidden:
- do not modify core Python
- do not change reward/sampler/probe criterion
- do not silently switch checkpoint
- do not delete old runs/checkpoints
- do not execute another ticket
- do not reuse another Agent's unstated chat context

Acceptance:
- exact metrics and thresholds

Stop conditions:
- OOM
- fatal traceback
- checkpoint/data mismatch
- fuse trigger
- no-progress timeout

Required outputs:
- task_packet.md copy
- config.env
- startup_status.md
- final_status.md
- run_report.json
- run_report.md
- handoff.json
- metrics/history paths
- checkpoint lineage when applicable
- PID and resume command when background execution is allowed
```

---

## 12. CUDA Agent 上下文预算与退出准则

每个 CUDA Agent 的上下文应保持在单一执行目标内：

1. **只读最小上下文**：packet 只引用相关 spec decisions、当前 ticket 验收项、必要代码路径和直接上游 handoff；不要把完整仓库历史和所有 ticket 一次性注入。
2. **一 Agent 一执行单元**：probe、train、eval、SFT patch 视为不同运行模式；T8/T13 的 train 与 eval 拆开，T11 的数据漏斗、patch、re-probe 拆开。
3. **长日志不进对话**：完整 stdout/stderr 写文件；对话只返回 tail、异常摘要和 artifact 路径。
4. **状态落盘优先**：任何可能跨小时的后台进程必须立即写 PID、命令、run dir、checkpoint 输入与 resume/monitor 方法。
5. **重试不扩 scope**：同 packet 的 OOM、瞬时服务失败、配置微调可在原 Agent 内重试；涉及代码修改、checkpoint 切换、验收口径变化时退出并重新冻结 packet。
6. **明确退出**：完成 `final_status.md` 与 `handoff.json`、释放 GPU lease、得到 orchestrator ack 后 stop/archive。
7. **下游零聊天依赖**：下游 Agent 能否只凭 packet + handoff 重现当前状态，是 handoff 是否合格的判据。

---

## 13. 最终原则

```mermaid
flowchart LR
    DEV["Dev machine"] -->|"代码 / 数据定义 / 单测 / 分析"| MERGE["Orchestrator Gate"]
    MERGE -->|"sync"| CUDA["CUDA server"]
    CUDA -->|"probe / eval / GRPO / SFT"| ARTIFACT["Run artifacts"]
    ARTIFACT -->|"cuda-run sync"| DEV
```

1. **Dev 是代码真源。**
2. **CUDA 是模型执行环境。**
3. **CUDA coding agent 按执行单元短生命周期创建，不设置承接 T2–T13 的常驻 A6。**
4. **每个 CUDA Agent 是 remote executor，不是独立设计者。**
5. **Agent 间连续性只通过 packet、commit、manifest、artifact、checkpoint lineage 和 handoff 文件传递，不通过聊天记忆传递。**
6. **`herdr --remote` 解决控制面，不替代代码和 artifact 同步。**
7. **所有正式 GPU run 使用单租约；Agent 可多，GPU lease owner 只能有一个。**
8. **sidecar contract 先由 A1 冻结，hard generator contract 先由 A3 冻结。**
9. **T3/T10/T12 的训练主循环改动统一由 A2 所有。**
10. **最终 experiment note 和显著性结论由 A4 在 Dev 上生成。**
11. **T10/T11 只能由实际 probe 结果触发，未触发不得预创建 CUDA Agent 占用上下文。**
12. **Orchestrator 在每个 CUDA 执行单元前冻结 packet，在完成后验收 handoff 并 stop/archive Agent。**
