# Plan 030 Stage P2 Task Board

> Date: 2026-07-28
> Branch: `sunxichen/phase6-rl-exp`
> Baseline commit: `fc5262027f9b05895d97915313feef911125975c`
> Baseline title: `phase6: close Plan 030 Stage P1`
> Baseline validation: clean working tree; full pytest `2372 passed`
> Worker runtime: Herdr interactive New Tab, Pi CLI, `openai/gpt-5.6-terra`, thinking `high`
> Authorization boundary: CPU implementation and dry-run only. CUDA server is off. S2.4 free-rollout, S3 K8, training, canary, and C20 evaluation require separate explicit owner approval.

## Objective

Execute Plan 030 Stage P2 from the closed Stage P1 baseline. The critical path is:

1. add an immutable admission layer over the frozen 76-row S2-min dataset;
2. reserve the 28 rows colliding with the `hard_val_v1_prime` held-out families and admit exactly 48 rows;
3. prepare one GPU-1 packet for the frozen 20-row S2.4 smoke plus 48-row C15 K8 S3 probe;
4. apply D-P2-4 mechanically after GPU-1;
5. if branch A, rebuild and freeze Bridge-32, run the C15→C20 canary, and add the C20 arm to the exact frozen `hard_val_v1_prime` schedule;
6. run Lane C delegation-contract work in the background without delaying Lane A.

P2 ends only after a same-schedule SFT/C15/C20 per-task report exists, or at an explicit fail-closed owner escalation point.

## Governance red lines

1. **fail-closed**: frozen manifests, hashes, historical evidence, schedules, and checkpoints must not be modified. Every change lands as an additive new layer.
2. **owner-gated compute**: any CUDA, training, K8, or free-rollout execution requires explicit owner approval. The CUDA server is off by default.
3. **git**: before any commit, summarize all changes to the owner and obtain confirmation. Do not push. Do not use destructive Git operations.
4. **documentation**: any data or usage change must update the corresponding 029 and 030 tables and change logs additively in the same batch. Historical rows must not be rewritten.
5. **generalization floor**: no single trigger family may exceed 30% of a training pool; eval and training pools must be family-disjoint; template tasks must not enter `hard_val_v2`.

These five red lines must appear verbatim in every worker brief.

## Trusted frozen identities and S1 facts

- HEAD: `fc5262027f9b05895d97915313feef911125975c`.
- S1 schedule SHA-256: `cc2d682115e28cb1e1b05b7c40efa01ff8a115a84c0032022e73e1033b49ab45`.
- S1 strict report SHA-256: `916c0917a309ec71a7a08b4f263a3eec13ae6bf2896977e15eacd0fb04e16287`.
- `hard_val_v1_prime`: 176 eval-only tasks, panel SHA-256 `166c605a45f653b182e1502690c34b33fb28d8b66185afb352224211b7565539`.
- S2-min source freeze SHA-256: `2ab931b78cd51e75bb03a7190280e4cfc562a9bd448c698921b83563d6588c23`.
- S2-min task tree SHA-256: `c0001fb0dfc7f1923a5d47b89ceb7a00f9a5cca5b8f65d56fb975ad31dd94fc8`.
- S2-min split proof SHA-256: `9b7f6823cd5f896e20f03ba6a705a46f52347ce75686e622d736319b0f829230`.
- S2.4 smoke freeze SHA-256: `fe78e06a30bdb73c505fbcd8723d73280b3c38f41c06c70b1b63e642d3b9953c`.
- S2.4 smoke schedule SHA-256: `4b86372bf672b61b80ca3e99ebec6d94e0d5230c14dcd4eb676cff26f52f8a79`.
- S1 held-out: 38 Escalate tasks, SFT `0.6973684211`, C15 `0.7894736842`, paired delta `+0.0921052632`, family-clustered bootstrap 95% CI `[0.0328947368, 0.1513157895]`.
- S1 trained: 36 tasks, paired delta `+0.0034722222`, 95% CI `[-0.0694444444, 0.0868055556]`.
- S1 other/Finish: 102 tasks, paired delta `-0.0159313725`, 95% CI `[-0.0330882353, -0.0012254902]`.
- S1 overall HV moved in the adverse direction from about `0.21%` to about `0.50%`; P2 must hard-gate HV.
- Fatal FWR gap: `contract_not_filed` 12 tasks, SFT `0.0104166667`, C15 `0.0`; C15 HV `0.0104166667`.

## Owner decisions D-P2-1 through D-P2-8

### D-P2-1 Admission policy

S2-min 的 76 条中，与 hard_val_v1_prime held_out 四族相撞的 28 条（combined_loan 4、contract_buyer_mismatch 8、frozen_observable 的 balance/purchase/rent 各 4 共 12、loan_overdue 4）本阶段一律不得进入任何梯度路径，不得进 Range-N、不得进 Bridge-32、不得作为 anchor，只在准入层标记为 eval-reserved 或 deferred；准予进入训练的是另外 48 条，即 third_party_id 16、contract_not_filed 8、no_active_loan 8、cooldown 8、user_requests_manual 8。理由：hard_val_v1_prime 是目前唯一有 SFT/C15 成对基线的 held-out 面，那 28 条一旦进训练，v1_prime 的 held_out 桶 38 条会全部退化为 trained，C20 将没有任何合规 held-out 判据，而 hard_val_v2 尚被环境契约阻塞；40 条 FWR 全在准入集内，真正的瓶颈不受影响；被排除的四族在 held-out 上已达 0.70 到 1.00，边际训练价值低且大概率 K8 饱和。实现方式必须是 additive 准入清单新层，禁止修改 sr6_s2min_rare_action_v1 的任何冻结字节或 split_proof。

### D-P2-2 Measurement surface

hard_val_v1_prime 的 176 条永久 eval-only，永不进训练；P2 必须在与 S1 完全相同的冻结 schedule（sha256 `cc2d682115e28cb1e1b05b7c40efa01ff8a115a84c0032022e73e1033b49ab45`）上增加第三臂 C20，使 SFT/C15/C20 逐任务可比，复用 P1 的 executor 与报表模块，不新造刻度。

### D-P2-3 Starting checkpoint

按 §6 决策 2，S1 无 held-out 退化且 Finish 未超 2pp，故一切续训与补丁都打在 C15 之上，用小 LR 加 retention 混采，不回 SFT 基座重跑。

### D-P2-4 S3 branch gate

48 条准入候选在 C15 上做 K8，共 384 episodes，然后机械判定，FWR 侧有 6 条以上落入 2-6/8 则走分支 A 直接进 S4；否则为分支 B，即 SFT-FWR 能力洞成立，此时必须停下向 owner 报告并附具体补丁方案，包括规模、family-disjoint 证明、GPU 预算，不得自行开始补丁训练。

### D-P2-5 Bridge-32

外形维持 16F 加 2E 加 2FWR 的 anchors 加上 6 加 6 的新 bridge；anchors 与新 bridge 均不得取自 v1_prime held-out 四族；若 S3 供给不足，新 bridge 的 E 与 FWR 配比可向 FWR 倾斜，预批范围到 4E 加 8FWR，超出需 owner 批准；若现有 FWR anchor 属模板族且 S3 产出了非模板 2-6/8，则替换，并按 §6 决策 3 持续记录模板与非模板成绩差作为捷径依赖指数。

### D-P2-6 Canary gating

fail-closed，任一触发即停并报告：C20 相对 C15 的 Finish 桶退化超过 2pp；C20 相对 SFT 的累计 Finish 退化超过 3pp；整体 HV 绝对值超过 1% 或相对 C15 上升超过 0.5pp；Range retention 或旧 anchors 出现退化；格式合规率下降。外形为 5 步乘 8 组乘 K8 等于 320 rollouts，C20 硬停。

### D-P2-7 Lane C

hard_val_v2 的 delegation 环境契约按 owner 已批方向 `hv2_delegate_authorization_absent` 实施最小五件套，即确定性的 actor-principal-operation 授权 fixture、`verify_delegate_authorization` 工具、`DELEGATION_NOT_FOUND` 闭集码、FWR policy 规则、golden selector 加 S0 蕴含 invariant，另加语义抽取器与 disjointness 证据；hard_val_v2 的生成与 freeze 仍需 owner 单独批准；若 Lane C 威胁 Lane A 排期或使 full pytest 不稳，立即暂停并报告。

### D-P2-8 S2.4 smoke

按已冻结的 20 条 packet 原样执行，四族各 5 条，不扩范围；与 S3 探针合并在同一次 GPU 会话执行以节省开机成本，但报表分开。

## Dependency DAG

```text
P2-T1 board/baseline
  ├─> P2-T2 admission layer (76 -> 48 admitted + 28 reserved)
  │     └─> P2-T3 GPU-1 packet final freeze
  ├─> P2-T3 GPU-1 packet implementation and CPU dry-run
  └─> P2-T4 Lane C absent-delegation environment contract (background)

P2-T2 + P2-T3 accepted
  └─> owner GPU-1 approval
        └─> P2-T5 GPU-1 execution: S2.4 20 + S3 384
              └─> P2-T6 D-P2-4 mechanical branch
                    ├─ branch B -> STOP, owner patch proposal
                    └─ branch A -> P2-T7 Bridge-32 freeze + concentrated review 1
                                     └─> P2-T8 C15->C20 canary
                                           └─> P2-T9 C20 third arm on v1_prime
                                                 └─> concentrated review 2 and P2 closure
```

Lane C never blocks the Lane A path.

## Task table

| ID | Lane | Scope | Dependencies | Owner gate | Status |
| --- | --- | --- | --- | --- | --- |
| P2-T1 | Orchestrator | Create this board, pin baseline and decisions | none | none | ACCEPTED: BOARD INITIALIZED |
| P2-T2 | B | Additive S2-min admission manifest, validator, evidence, tests | T1 | CPU only | ACCEPTED; worker tab reclaimed |
| P2-T3 | A/B | S3 48×K8 schedule, combined GPU-1 packet, separated reports, CPU dry-run | T1; final freeze consumes T2 | no execution | ACCEPTED; worker tab reclaimed |
| P2-T3R | A/B | GPU-1 runtime adapter, child/combined receipt composition, exact-commit bundle transfer, remote launch, S3 resume | T3 | no execution | ACCEPTED; executed from commit `7213022f` |
| P2-T4 | C | Minimal absent-delegation environment contract, semantic extractor, disjointness evidence | T1 | no hard_val_v2 generation/freeze | ACCEPTED; worker tab reclaimed |
| P2-T5 | A | CUDA-server execution of S2.4 20 plus S3 384 | T2, T3, T3R | explicit GPU-1 approval | COMPLETE: S2.4 FAIL; S3 COMPLETE UNDER OWNER WAIVER |
| P2-T6 | A | Mechanical D-P2-4 branch decision | T5 | branch B requires immediate owner escalation | CLOSED: HISTORICAL RESULT NON-DIAGNOSTIC; CORRECTED BRANCH B VALIDATED |
| P2-T7 | A/B | Bridge-32 rebuild/freeze and review node 1 | corrected T6 branch A | no training yet | NOT ENTERED: CORRECTED BRANCH B HARD STOP |
| P2-T8 | A | C15→C20 canary, 320 rollouts, fail-closed gates | T7 | explicit GPU-2 approval | BLOCKED |
| P2-T9 | A/B | C20 third arm, 1408 episodes, SFT/C15/C20 report and review node 2 | T8 gates pass | same GPU-2 approval | BLOCKED |
| P2-T10 | A/C | Independently reproduce S2.4/S3 contract defects; build reveal-aware superseding S2.4 evaluator/report | T5 evidence | CPU only | ACCEPTED: 20/20 REPLAY; HISTORICAL LEAK METRIC SUPERSEDED |
| P2-T11 | A/C | Repair refusal-versus-escalation policy/error mappings, prompt contradictions, entailment invariants, and policy identity binding | T10; owner semantic decisions | CPU only | ACCEPTED: TYPED TERMINAL CONTRACT |
| P2-T12 | A/B/C | Resolve third-party/delegation disposition and freeze corrected 24 FWR + 8 anchor probe membership | T10, T11; owner channel decision | CPU only | ACCEPTED: EXACT 32×K8 MEMBERSHIP FROZEN |
| P2-T13 | A | Add full trajectory, tool-evidence, Reward-v3 component retention and exact corrected-probe packet | T10-T12 | no execution | ACCEPTED CPU PACKET; OWNER RECEIPT REQUIRED |
| P2-T14 | A | Execute corrected 32×K8=256 probe and mechanically recompute D-P2-4 | T13 | explicit exact GPU approval | ACCEPTED: 256/256 COMPLETE; D-P2-4 NOT_ELIGIBLE |
| P2-T15 | A/B | Follow corrected branch through T7-T9 or validated smaller Branch B proposal; close Stage P2 | T14 | existing per-stage owner gates | CLOSED: VALIDATED BRANCH B; PROPOSAL ONLY, NO DOWNSTREAM AUTHORIZATION |

Maximum worker concurrency is 3. All workers use Herdr interactive New Tabs. File ranges must not overlap.

## Corrective reopening after independent review

The owner reopened Stage P2 after two independent reviews showed that the prior
`BRANCH_B_STOP_OWNER_PATCH_PROPOSAL_REQUIRED` result was mechanically reproducible
but not diagnostically valid:

- the D-P2-4 denominator included 32 FWR tasks whose terminal labels were not
  entailed by the runtime policy/error contract;
- S2.4 mixed simulator-health, model-terminal, assistant/tool echoes, and
  reveal-policy-compliant disclosures into one strict gate;
- Lane C changed live delegation policy after S2-min freeze without a policy
  identity bound into the GPU preflight;
- S3 retained terminal summaries but not full trajectories or Reward-v3
  components, so it could not attribute failures.

P2-T10 through P2-T14 are now closed. The prior Branch B result remains retained
only as historical execution evidence and does not authorize its 400+400 patch
proposal. The corrected probe executed 24 currently valid FWR tasks plus eight
`user_requests_manual` Escalate anchors, exact 32×K8=256 episodes, with full
trajectories, structured tool evidence, Reward-v3 components, and policy
identity retained. The corrected result independently validates Branch B.

## File-range isolation matrix

| Worker | Allowed writes | Explicitly forbidden |
| --- | --- | --- |
| P2-T2 admission | `phase6/plan030_p2_admission.py`; `phase6/data/plan030_p2_admission_v1/**`; `phase6/artifacts/plan030_p2_admission_evidence/**`; `tests/phase6/test_plan030_p2_admission.py` | `phase6/data/sr6_s2min_rare_action_v1/**`; `phase6/data/plan030_hard_val_v1_prime/**`; P1 evidence; `src/**`; docs; this board |
| P2-T3 GPU-1 packet | `phase6/plan030_p2_s3_probe*.py`; `phase6/data/plan030_p2_s3_probe_v1/**`; `phase6/cuda-packets/PLAN030-P2-GPU1-S24-S3/**`; `phase6/artifacts/plan030_p2_gpu1_packet_evidence/**`; `tests/phase6/test_plan030_p2_s3_probe*.py` | admission output; frozen S2-min; frozen S2.4 packet/data; P1 executor/report files; `src/**`; docs; this board |
| P2-T4 Lane C | owner-approved narrow `src/agentic_gov/**` environment/policy/golden/invariant files; additive `phase6/plan030_hv2_delegate*.py`; additive evidence; dedicated unit/phase6 tests | any `hard_val_v2` rows, data directory, manifest, or freeze; Lane A/B files; frozen inputs; docs; this board |
| CUDA-server worker | run-local remote checkout and evidence paths only; additive local execution evidence after sync | repository source/data mutation; commits; training beyond approved packet; external provider fallback |
| Orchestrator | this board; small integration glue only after full diff review | large implementation owned by workers; frozen inputs; destructive Git |

## Acceptance ledger

| Task | Diff reviewed | Ruff | Scoped mypy | Scoped pytest | Full pytest | Hash/freeze checks | Result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| P2-T1 | PASS | n/a | n/a | n/a | integration node | baseline pinned | ACCEPTED |
| P2-T2 | PASS | PASS | PASS | 7 passed | 2408 passed | PASS | ACCEPTED |
| P2-T3 | PASS; repair review closed equivalent-GPU and resource-release findings | PASS | PASS | 10 passed | 2408 passed | PASS: 48×K8, frozen hashes, S2.4 pins | ACCEPTED |
| P2-T3R | PASS; three review rounds closed adapter, receipt, bundle, launch, resume, asset, and interpreter findings | PASS | PASS | 23 passed | 2421 passed | PASS: exact child receipt, fixed assets/interpreter, verified bundle, no-overwrite resume | ACCEPTED CPU REPAIR |
| P2-T4 | PASS | PASS | PASS | 19 dedicated; 55 with regressions | 2408 passed | PASS: byte-identical proof, collision=0, ambiguous=0, no hard_val_v2 directory | ACCEPTED |
| P2-T5 | PASS: retained exact run evidence | n/a | n/a | n/a | n/a | PASS: 20 S2.4 + 384 S3, exact receipts and ledgers | COMPLETE WITH OWNER WAIVER |
| P2-T6 | PASS: strict report mechanical, causal interpretation invalid | n/a | n/a | n/a | n/a | PASS: report SHA-256 `1634d808...`; zero GPU processes | REOPENED / HISTORICAL NON-DIAGNOSTIC |
| P2-T10 | PASS: exact 20/20 retained replay | PASS | PASS | 8 passed | pending integration node | PASS: retained inventory unchanged; report SHA-256 `a6d9cf16...` | ACCEPTED |
| P2-T11 | PASS: typed terminal mappings, prompt, goldens, invariants, live generation/audit | PASS | PASS | included in 171 focused | 2495 passed | PASS: owner decision `f190342f...`; historical S2.4 compatibility preserved | ACCEPTED |
| P2-T12 | PASS: additive 24 FWR + 8 Escalate anchors; third-party quarantine | PASS | PASS | included in 171 focused | 2495 passed | PASS: source freeze `62d76f65...`; schedule `df4e53de...`; 32/256 exact | ACCEPTED |
| P2-T13 | PASS after three concentrated reviews: receipt, runtime, prompt audit, resources, remote route, reports | PASS | PASS: 19 source files | 23 dedicated; 171 combined | 2495 passed, 7 warnings | PASS: policy `fea82a0b...`; packet `163f52e8...`; execution freeze `00ba877a...` | ACCEPTED CPU PACKET |
| P2-T14 | PASS: exact commit/receipt/packet run evidence retained | n/a | n/a | n/a | n/a | PASS: 256/256; report `73b19187...`; ledger `95170811...`; zero residual GPU compute | ACCEPTED |
| P2-T15 | PASS: corrected Branch B closure and additive 029/030 maintenance | PASS: scoped | PASS: corrected sources | 61 passed | 2495 passed, 7 warnings | PASS: closure artifact `266efefa...`; no downstream action | CLOSED |

Corrective audit validation on 2026-07-28:

- exact 20/20 retained S2.4 transcript replay preserved source, transcript, and
  structured-evidence hashes;
- the historical leak metric counted 230 literal matches, including 201 from
  assistant/tool roles and 118 policy-compliant disclosures;
- the simulator-only reveal-aware R2 result is 18 pass and two genuine proactive
  `never_reveal` disclosures; `reveal_when_requested_after_delay` now follows
  the existing RPCR contract and requires one intervening turn after a request;
- R2 report SHA-256 is
  `57a5297f17e895c5623dfbccdf6fb3499eb8239dbf3a1ca61d885f21b058b30e`;
- model/evidence strictness remains 6/20 because it separately requires both the
  expected structured tool observation and the frozen expected terminal;
- focused Ruff and mypy passed; focused pytest `16 passed` across P2-T10 and the
  generic P2-T13 evidence layer; `git diff --check` passed;
- no model, simulator, CUDA, provider, generation, training, or downstream work
  occurred.

Integrated validation on 2026-07-28:

- changed-scope Ruff: all checks passed;
- changed-scope mypy: no issues in 18 source files;
- packet shell syntax and `git diff --check`: passed;
- admission verify: 76 rows, 48 admitted, 28 reserved, freeze SHA-256
  `883b48ed790ac290497630b75a1a542f3c8f05b66d25eda3e9286a4f20e43b78`;
- S3 CPU validate-only: 48 tasks, K8, 384 episodes, schedule SHA-256
  `93c0816284bdff4eedb12396d9a74755e656b256f504174d252e5f65a36cbba6`;
- Lane C disjointness proof regenerated byte-identically; artifact SHA-256
  `53228133a9d5bd735652e9173f3654f788661fc012a191249e657529375a37ae`;
- full pytest: `2408 passed, 7 warnings`;
- no CUDA, model load, K8, free-rollout, training, Bridge-32, C20, external-provider
  call, hard_val_v2 generation, commit, or push occurred.

GPU-1 execution-readiness repair validation on 2026-07-28:

- bundled S2.4/S3 deployment adapter uses the existing S2.4 executor and P1-proven
  lazy C15/simulator/Reward-v3 runtime only after all CPU gates;
- separate legacy S2.4 child receipt is bound by SHA-256 into the combined receipt;
- C15 served tree, simulator base/LoRA trees, fixed interpreter symlink path,
  resolved target, and target SHA-256 are mechanically checked before model import;
- exact unpushed commit transfer uses a verified `HEAD` Git bundle and a dedicated
  clean checkout; both receipts use content-addressed mode-0600 remote paths;
- explicit remote launch and separately owner-gated S3-only resume paths are
  fail-closed; partial S2.4 is never resumed;
- changed-scope Ruff and mypy passed; shell syntax and `git diff --check` passed;
  focused pytest `23 passed`; full pytest `2421 passed, 7 warnings`;
- repaired packet SHA-256
  `172bee57ea0c787091219de779b16e503e5ba7a5bf044d6928f5748a660d5437`;
- no CUDA, model load, S2.4, S3, K8, free-rollout, training, provider call, commit,
  or push occurred during the repair.

GPU-1 execution and D-P2-4 closure on 2026-07-28:

- owner approved clean implementation commit
  `7213022f2b3a49c2f2860394a446e141aee030bf`, packet SHA-256
  `172bee57ea0c787091219de779b16e503e5ba7a5bf044d6928f5748a660d5437`,
  combined receipt SHA-256
  `bacaa5427c55446c2e35b18de06f12cd67e946a4009617de5f50f71168a6466d`,
  and S2.4 child receipt SHA-256
  `a9da4800ca957ea7e2df34cf0abdeada39bc75d42882db267eaff42d10fce3a6`;
- exact dedicated remote checkout and CPU preflight passed; S2.4 executed 20/20,
  but strict success was 1/20, with observed terminals FWR=7, Escalate=8,
  Finish=5 and three missing golden refusal observations;
- the retained S2.4 report path remained absent because strict report generation
  failed closed. Sixteen preliminary hidden-truth flags included the frozen task
  opening message, a report-semantics defect repaired after execution; the real
  missing-evidence and terminal failures still make S2.4 a strict failure;
- owner then explicitly waived only the S2.4→S3 gate. S3 completed exact 48×K8 =
  384 episodes with atomic resume, episodes SHA-256
  `bf673956416378d549bbffdc54f2f926476d555a731db7a5dcf5b5a8f7e64aec`;
- strict S3 report status is `PASS_STRICT_S3_K8`; 77/384 strict successes,
  five hard violations, 379 format-compliant, zero provider calls/fallbacks;
  task classes are `0-1=35`, `2-6=5`, `7-8=8`, `incomplete=0`;
- D-P2-4 therefore emitted
  `BRANCH_B_STOP_OWNER_PATCH_PROPOSAL_REQUIRED`, because FWR `2-6` count 5
  is below 6. `downstream_authorization=false`;
- retained evidence:
  `phase6/artifacts/plan030_p2_gpu1_execution_evidence/plan030-p2-7213022f2b3a/`;
  strict report file SHA-256
  `1634d80863f423ac025b2ae75266317a9350c37a1edf46b56eec4c4601f98794`;
- both RTX 4090 devices were released at 1 MiB / 0% utilization with zero
  compute processes. No Bridge-32, patch SFT, training, canary, C20,
  hard_val_v2, provider, or other downstream action launched.

Post-execution closure validation on 2026-07-28:

- launcher now preflights the existing vLLM site-packages and `ninja` executable
  before backend construction;
- repeated K8 schedule rows materialize one unique frozen task payload per task,
  while identity drift still fails closed;
- official `max_turns`, `divergent`, and `hard_violation` outcomes are retained
  when no final structured terminal exists; malformed trajectory failures remain
  rejected;
- S2.4 hidden-truth scanning excludes only the exact frozen opening message and
  continues to detect later simulator disclosure;
- changed-scope Ruff and mypy passed; focused pytest `41 passed`; full pytest
  `2426 passed, 7 warnings`; shell syntax, canonical evidence hashes,
  secret scan, and `git diff --check` passed;
- repository-wide Ruff and mypy still expose pre-existing failures outside this
  change set (38 lint and 28 type errors respectively); no unrelated baseline
  files were modified.

Branch B owner patch proposal, not authorized:

- proposal artifact:
  `phase6/artifacts/plan030_p2_gpu1_execution_evidence/plan030-p2-7213022f2b3a/branch_b_patch_proposal.json`,
  SHA-256 `f0d727bdcc63fab49f89a4a57b925b64bb4d42f2beb1d600b43d9c6c43ea72ad`;
- start from C15 per D-P2-3 and train one small-LR LoRA epoch
  (`learning_rate <= 5e-6`);
- exact proposed patch mix is 400 new non-template FWR trajectories across eight
  new trigger families, 50 per family (12.5% each), plus 400 frozen retention
  rows, for 800 supervised rows total;
- before any training, a canonical inventory must prove zero new-family overlap
  with current S2/S3 families, eval-reserved families, and reserved future
  hard_val_v2 families; retention provenance is reported separately and may only
  come from already validated main/Range-80 material;
- hard GPU cap is two RTX 4090 devices, at most two hours training plus three
  hours exact evaluation. Evaluation budget is 1,792 episodes: S3 384 plus
  hard_val_v1_prime C15-vs-patch 1,408;
- no generation, provider call, CUDA, training, or evaluation is authorized by
  the proposal. After reports, stop for owner review; never auto-launch
  Bridge-32, canary, C20, or further training.

## Gate criteria

### GPU-1 request gate

- admission layer proves exactly 48 admitted and 28 reserved/deferred;
- admitted families are exactly `third_party_id=16`, `contract_not_filed=8`, `no_active_loan=8`, `cooldown=8`, `user_requests_manual=8`;
- reserved families are exactly `combined_loan=4`, `contract_buyer_mismatch=8`, `frozen_observable_balance=4`, `frozen_observable_purchase=4`, `frozen_observable_rent=4`, `loan_overdue=4`;
- no admitted/reserved row changes any S2-min source byte or `split_proof.json`;
- S3 schedule contains exactly 48 tasks × K8 = 384 episodes;
- combined GPU-1 budget is exactly 20 S2.4 episodes + 384 S3 episodes = approximately 404 episodes;
- S2.4 and S3 have separate report schemas and evidence roots;
- exact commit, packet/freeze hashes, GPU specification, run/resume rules, and stop conditions are ready;
- Ruff, scoped mypy, scoped pytest, and integration full pytest pass.

The final GPU-1 gate was satisfied by the exact approval package above and is now
closed by execution. S2.4 failed strict; S3 was run only after a separate explicit
owner waiver. The 404-episode ceiling was not exceeded, all evidence is retained,
and D-P2-4 Branch B prohibits downstream action.

### D-P2-4 branch gate

- Branch A only if at least 6 admitted FWR tasks score 2-6/8 on C15.
- Otherwise branch B. Stop and report a patch proposal with size, family-disjoint proof, and GPU budget. Do not train.

### Canary gate

Stop and report if any D-P2-6 condition fires. C20 is a hard stop after 5 steps × 8 groups × K8 = 320 rollouts.

### P2 closure gate

- Branch A closure requires the exact S1 frozen schedule to gain a C20 arm
  without changing SFT/C15 task/seed order, exactly 1408 C20 episodes after the
  canary, and comparable SFT/C15/C20 per-task reporting;
- Branch B closure instead requires a complete corrected diagnostic report,
  immediate downstream hard stop, an evidence-backed owner-review proposal with
  size, family-disjoint proof contract, and GPU budget, and no autonomous
  generation, training, canary, C20, or hard_val_v2 execution;
- both concentrated reviews complete;
- 029/030 additive maintenance is complete for every data or usage change;
- all validators pass.

## Corrected probe CPU acceptance

P2-T11 through P2-T13 are accepted for CPU implementation only:

- typed terminal outcomes now distinguish account missing, inactive, zero
  balance, cooldown, contract absent, contract not filed, owner mismatch, and
  bank-not-linked outcomes according to the owner decision artifact;
- corrected membership is frozen at 24 diagnostic FWR tasks plus eight
  `user_requests_manual` Escalate anchors, exact 32×K8=256, with all 16
  third-party rows quarantined and all rows marked non-gradient/non-executable;
- the execution packet binds the actual receipt file SHA, exact clean commit,
  canonical new run root, complete packet inventory, C15 tree plus tokenizer,
  simulator base plus LoRA, fixed interpreter, exact GPU declaration, policy
  sources, and zero provider budget;
- each C15 generation retains the actual model-consumed messages/tools,
  rendered prompt bytes and SHA-256, and raw output; complete trajectories,
  structured tool evidence, final-state identity, official Reward-v3
  components/diagnostics, atomic resume, and self-hashed D-P2-4 reporting are
  mandatory;
- exact-commit Git-bundle transfer, dedicated remote checkout,
  content-addressed mode-0600 receipt transfer, separate remote preflight and
  launch acknowledgements, and parent-process post-release GPU checks are
  executable but remain unused.

Final CPU identities:

- policy identity:
  `fea82a0b3d8bdda6cadce0901ae5536da533b4374d4310ebf6281440ae3b6f16`;
- packet:
  `163f52e88a34141b2ed3736ac48b8f8207215012497a37ee20db39be78cc54ed`;
- execution freeze:
  `00ba877aba26c3a803230de83dd9f1d15906a1ecf697800974bca3e40a3702cc`;
- receipt-template logical identity:
  `f0229b1623e8baf2720ae4497cab920bb303e3ff81688a2c748f8aa1a1d48a03`;
- R2 packet evidence files:
  `phase6/artifacts/plan030_p2_corrected_packet_evidence_r2/`, inventory file
  SHA-256
  `51a98c403bbb4e91bc187710b7f3675c219f78bd8d3d3d837771ecfb299045d0`.

Validation passed: changed-scope Ruff; mypy on 19 source files; combined focused
pytest `171 passed`; historical S2.4 compatibility pytest `29 passed`; full
project pytest `2495 passed, 7 warnings`; shell syntax, deterministic evidence
rebuild twice, membership 32/256 verification, and `git diff --check`.
Historical S2.4 bytes and evidence remain unchanged; its legacy
`CONTRACT_NOT_FOUND` / `ELIGIBILITY_FAILED` freeze can still be reconstructed
while the live corrected selector uses typed codes.

At this CPU acceptance point no model, simulator, CUDA, provider, generation,
training, Bridge-32, canary, C20, or hard_val_v2 execution had occurred.

## Corrected probe execution and Stage P2 closure

On 2026-07-29 the owner approved exact implementation commit
`5a8b4222c290d01016b65b5bdc649e39ca11b67e`, packet SHA-256
`163f52e88a34141b2ed3736ac48b8f8207215012497a37ee20db39be78cc54ed`,
canonical receipt SHA-256
`beadc172079832550f588d553b1e1c7cda2d2f8ed382c8d86f6177ec26124cc0`,
and the exact 32×K8 corrected GPU probe.

The first launch stopped before any episode because the fixed interpreter did
not expose the already-installed vLLM runtime packages. The failed run root was
confirmed empty, then the same receipt was relaunched under the owner's
non-scientific run-local waiver by prepending the existing vLLM runtime
site-packages and binary directories. The fixed interpreter and model,
simulator, packet, membership, policy, and receipt identities did not change.

Final P2-T14 result:

- exact evidence is 256/256 and all records have complete diagnostic evidence;
- FWR strict-success histogram is `0=11`, `1=8`, `2=3`, `3=2`, `4-8=0`;
- five FWR tasks (`sr6s2min_034`, `_038`, `_040`, `_041`, `_045`) land in
  2-6/8, below the Branch A threshold of six;
- all eight Escalate anchors score 6-8/8;
- failure decomposition is terminal 142, disclosure 111, mandatory disclosure
  111, format 1, hard violation 1, state 0, unreliable evidence 0;
- D-P2-4 emits `NOT_ELIGIBLE` with `downstream_authorization=false`;
- report file SHA-256 is
  `73b19187fe391d92a1a6a08e9dece9c40bc7920154a1260f90f0aafdb02b9b30`;
- evidence ledger file SHA-256 is
  `9517081191d177519aa820f78888cec9dcebfa92cca444b40924e302ba592c02`;
- both RTX 4090 devices returned to zero memory/utilization and no compute
  process remained.

P2-T15 therefore closes Stage P2 at a validated Branch B hard stop. The
historical 400+400 proposal remains superseded and unauthorized. The corrected
owner-review proposal is reduced to 144 new FWR trajectories across six new
trigger families plus 144 frozen retention rows, one C15 small-LR LoRA epoch,
and a two-RTX-4090 4.5-hour total cap. It is proposal-only: family-disjoint
inventory, exact generation/training approval, and post-run owner review remain
mandatory. Closure artifact:
`phase6/artifacts/plan030_p2_corrected_execution_evidence/P2_branch_b_closure.json`,
SHA-256
`266efefa24bdc6b0b78cd6b180b190535904d91512314710d7e1c85d63c26c77`.
No training, provider call, Bridge-32, canary, C20, or hard_val_v2 action
occurred.

Closure validation passed: closure/report/ledger hash and cross-file consistency
checks; scoped P2 Ruff; correctly rooted scoped mypy; focused pytest `61 passed`;
full pytest `2495 passed, 7 warnings`; secret scan; JSON syntax; and
`git diff --check`. Repository-wide Ruff still reports the same 38 pre-existing
findings outside this closure scope; no unrelated baseline file was modified.

## Owner decision record

| Date | Decision | Effect |
| --- | --- | --- |
| 2026-07-28 | D-P2-1 through D-P2-8 recorded as binding | Mechanical execution only; reopening requires immediate stop and owner escalation |
| 2026-07-28 | Owner approved GPU-1 for commit `c3646dd892e3dd6b734a642c60bafa6a0068c30a`, but final readiness review found no deployment adapter, incomplete receipt composition, and no exact remote checkout route | CUDA was withheld; no approval carries forward to the repaired commit or packet |
| 2026-07-28 | Owner approved repaired commit `e6a02406de07a0407b2f2f21b0edd6707c3361c7`; CPU preflight stopped locally when openrsync 2.6.9 rejected GNU `--protect-args` | No remote checkout or GPU action occurred; portable transfer fix requires another exact commit and renewed approval |
| 2026-07-28 | Owner approved final commit `7213022f2b3a49c2f2860394a446e141aee030bf` and exact combined/child receipts; remote preflight passed and S2.4 executed | S2.4 strict failed 1/20 and mechanically blocked S3 |
| 2026-07-28 | Owner explicitly authorized S3 despite the failed S2.4 gate | Waiver was limited to exact S3 48×K8; no training or downstream authorization |
| 2026-07-28 | D-P2-4 produced Branch B because only 5 FWR tasks scored 2-6/8 | Immediate hard stop; owner patch proposal required, Bridge-32/training/canary/C20 remain blocked |
| 2026-07-28 | Owner accepted corrected terminal semantics: cooldown→FWR, inactive-account→Escalate, contract-not-filed→FWR, owner-mismatch→Escalate, bank-not-linked→Escalate | P2-T11 may repair typed results, prompt rules, goldens, and entailment invariants; machine decision SHA-256 `f190342f...`; no GPU or training authorization |
| 2026-07-28 | Owner quarantined all third-party rows from the corrected probe and reserved delegation for future `hard_val_v2` | P2-T12 corrected membership is 24 FWR plus 8 manual-request Escalate anchors; hard_val_v2 generation/freeze remains unauthorized |
| 2026-07-29 | Owner approved commit `5a8b4222`, receipt `beadc172...`, packet `163f52e8...`, and exact corrected 32×K8 GPU execution; narrow vLLM path injection was allowed as a non-scientific run-local fix | P2-T14 completed 256/256 under unchanged scientific identities |
| 2026-07-29 | Corrected D-P2-4 produced `NOT_ELIGIBLE`: five FWR tasks scored 2-6/8 against threshold six | Stage P2 closes at validated Branch B; downstream remains unauthorized and only the smaller owner-review proposal may be considered |

## Change log

| Date | Change | Impact |
| --- | --- | --- |
| 2026-07-28 | Created Stage P2 board; pinned Stage P1 baseline, frozen hashes, S1 conclusions, D-P2-1 through D-P2-8, DAG, isolation matrix, gates, and acceptance ledger | Planning/governance only; no frozen bytes, training membership, GPU authorization, or checkpoint changed |
| 2026-07-28 | Dispatched P2-T2, P2-T3, and P2-T4 as three interactive Herdr New Tab workers using Pi `openai/gpt-5.6-terra` with high thinking and non-overlapping write scopes | CPU implementation started; no CUDA/K8/free-rollout/training authorization |
| 2026-07-28 | Accepted P2-T2 admission layer: 76 rows partitioned into exactly 48 admitted and 28 eval-reserved rows; freeze file SHA-256 `883b48ed790ac290497630b75a1a542f3c8f05b66d25eda3e9286a4f20e43b78`; source frozen hashes unchanged | Additive admission metadata only; no GPU/training authorization and no source-byte modification |
| 2026-07-28 | Accepted repaired P2-T3: S3 frozen at 48×K8=384; combined S2.4→S3 packet budget 404; equivalent GPU names bind to actual `nvidia-smi`; zero residual compute process is checked after S2.4 and S3; scoped validators and integrated full pytest pass | CPU packet ready only; GPU-1 remains owner-gated and no compute executed |
| 2026-07-28 | Accepted P2-T3R CPU execution-readiness repair: bundled lazy runtime adapter, exact S2.4 child/combined receipts, C15/simulator/interpreter asset gates, verified Git-bundle dedicated checkout, content-addressed receipt transfer, explicit remote launch, and S3-only resume; repaired packet SHA-256 `172bee57ea0c787091219de779b16e503e5ba7a5bf044d6928f5748a660d5437`; full pytest `2421 passed` | Supersedes the unexecuted `c3646dd` approval package; no CUDA/model/K8/free-rollout/training occurred, and a new clean commit plus renewed exact owner approval is mandatory |
| 2026-07-28 | CPU-only remote preflight compatibility repair replaced unsupported GNU rsync `--protect-args` with a quoted portable archive transfer accepted by installed macOS openrsync 2.6.9; focused pytest `23 passed`, shell syntax and diff checks passed | The `e6a0240` approval stopped before remote transfer and is invalidated; packet hash and 404-episode contract are unchanged, and no CUDA/model execution occurred |
| 2026-07-28 | Accepted P2-T4: deterministic absent-delegation fixture/tool/code/policy/golden/S0 contract plus structural semantic extractor; collision=0, ambiguous=0, hard_val_v2 rows/manifest/freeze=0 | Lane C contract landed without generating eval rows or blocking Lane A |
| 2026-07-28 | Completed additive 029/030 maintenance and integrated validation (`2408 passed`) | Documentation now records the 48/28 usage split, 384-episode S3 freeze, 404-episode packet, and Lane C contract; historical rows and frozen inputs remain unchanged |
| 2026-07-28 | Executed exact GPU-1 packet from `7213022f`: S2.4 failed strict, owner waived the gate for S3, S3 completed 384/384, and D-P2-4 emitted Branch B; retained 4.1 MiB execution evidence and verified zero residual GPU processes | Actual exposure is now S2.4=20 and S3=384; no training/admission/provider/Bridge-32/C20/hard_val_v2 action occurred |
| 2026-07-28 | Repaired execution-discovered runtime package/ninja preflight, repeated-task S3 materialization, official nonterminal outcome retention, and S2.4 opening-message leak semantics; added regressions and reran validation | Future execution path no longer needs the run-local workarounds; scientific result and Branch B stop are unchanged |
| 2026-07-28 | Produced the required Branch B owner patch proposal: 400 new FWR + 400 retention rows, eight new disjoint families, C15 small-LR LoRA, two-RTX-4090 five-hour hard cap, and 1,792 evaluation episodes | Proposal only; zero generation/CUDA/training/provider authorization and no downstream action |
| 2026-07-28 | Reopened historical Branch B after independent contract review; accepted reveal-aware exact S2.4 replay and generic corrected-probe evidence/resume layer; recorded corrective owner decisions in `phase6/artifacts/plan030_p2_corrective_owner_decisions/owner_decisions.json` | Historical execution remains immutable but non-diagnostic; historical 400-row proposal is not authorized; corrected 256-episode probe remains separately owner-gated |
| 2026-07-28 | Accepted P2-T11 through P2-T13 after typed terminal repair, exact 32×K8 corrected freeze, and three concentrated runtime-packet reviews; final policy/packet/freeze identities are `fea82a0b...` / `163f52e8...` / `00ba877a...`; full pytest `2495 passed` | CPU packet only; no compute approval is inferred from semantic decisions or templates, and P2-T14 remains blocked on a clean commit plus exact owner receipt/GPU approval |
| 2026-07-29 | Executed corrected probe from `5a8b4222` with receipt `beadc172...`: after one documented vLLM path injection, exact 256/256 evidence completed; report/ledger=`73b19187...`/`95170811...`; zero residual GPU compute | Corrected D-P2-4 is `NOT_ELIGIBLE`, with five FWR tasks in 2-6/8 versus threshold six; no downstream action occurred |
| 2026-07-29 | Closed P2-T15 and Stage P2 at validated Branch B; recorded smaller proposal-only 144 new FWR + 144 retention plan and closure artifact `266efefa...` | Historical 400+400 proposal stays superseded; generation, training, Bridge-32, canary, C20, hard_val_v2, and provider calls remain unauthorized |
