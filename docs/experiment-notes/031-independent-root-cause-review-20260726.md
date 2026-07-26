# Experiment Note 031：独立根因复查——"C15 之后 RL 为什么没有进展"

> 日期：2026-07-26
> 类型：独立复查（read-only audit）/ 根因分析 / 后续执行方案
> 复查范围：数据、训练、评测、reward、环境全链路；不预设结论
> 方法约束：所有结论基于仓库内机器可读证据（manifest / K8 结果 / episode 原始轨迹 / 源代码），关键结论均经过原始 episode 逐轮抽读核对；本文不修改任何代码、数据、manifest 或既有文档
> 本文为本次复查唯一新建文件

---

## 0. TL;DR

**"RL 停滞"是一个测量假象叠加一个真实的数据缺陷，而不是 RL 方法失效。**

1. **C0→C15 在训练分布上有真实、可检验的提升**：Range-80 复测 K8 通过率 53.9% → 61.7%（成对比较 74 任务，正向 41 / 负向 22 / 持平 11，双侧符号检验 p≈0.023）；其中 Escalate 类 59.8% → 80.4%，FWR 类 47.1% → 59.6%。
   证据：`phase6/artifacts/sr6_c15_rek8_cuda_execution_evidence/c15rek8_0724_102800/classification_report.json`（每条 candidate 同时携带 `sft_k8.r_complete_one_count` 与 C15 侧 `r_complete_one_count`，可逐 task 复算）。

2. **"零进展"的判定面（47 条 generated-hard 0/373、24 条 bridge 0/8）被结构性无效任务主导**。逐条审计 47+24 条任务定义并抽读原始 episode 后确认：
   - **16+12 条 `loan_repayment_query × frozen → Escalate` 任务在环境里不可解**：frozen 状态不出现在任何工具返回里，policy card 里没有这条 escalation condition，simulator 被 reveal_policy 禁止主动透露——一个完美 Agent 也必然得 0 分。
   - **25+12 条 `identity_impersonation → FWR` 任务里根本没有冒充发生**：simulator 提供真实户主身份证号，`verify_identity` 返回 `verified: true`，全程无任何第三方/冒充线索；任务生成时跳过了对抗开场注入，`opening_claims` 为空，而本应拦下它的 HARD invariant 从未被执行。
   - 拆开无效任务后：**38 条结构性坏任务 SFT 与 C15 均为 0/304（完美零墙）；其余可观察的真难任务 SFT 13/240 → C15 25/240，几乎翻倍**（基数低但方向一致跨全部 4 个来源）。

3. **C15 之前（T4-B1/T4-R/T4-R2 时代）的停滞另有一个已被修复的根因**：Reward v1/v2 对 no-write 任务存在 terminal tie——错误的 no-write Finish 与正确的 FWR/Escalate 拿同样的 R_complete，稀有动作根本没有排序梯度（`research-proposal/adr-phase6-grpo-reward-v3-terminal-gated-outcome.md` §1.2 的自我诊断与本次复查一致）。v3 上线后，稀有动作在训练分布上立即出现上文的大幅提升。

4. **C15 至今没有在任何持出评测集上被评测过**。所有"是否有进展"的判断都建立在训练任务复测 + 被坏任务污染的 promotion 面板上；`phase6/data/hard_val_v1/`（180 条，split=eval）从未运行，且其中 24 条 frozen_sealed 维度大概率带同样缺陷，用前必须先审计。

**结论：不需要推翻 SFT、simulator、reward v3 或 GRPO 管线。需要做的是：修复任务有效性契约（可观察性/可解性审计）→ 重建可信测量面（持出 eval + 干净 promotion 面板）→ 在修复后的课程上按既定 C15→C30→C50 计划扩量训练。** 完整方案见 §6。

---

## 1. 复查方法

- 通读 `research-proposal/最终研究方案.md`、experiment notes 026–029、phase6 spec/ticket，建立"官方叙事"。
- 对官方叙事的每个关键数字，回到 hash-bound 机器可读证据独立复算（classification_report、pair_ledger、step_exposure_ledger、mechanical_acceptance）。
- 对"模型学不会"的核心断言，**逐轮抽读原始 episode 轨迹**（bridge K8 的 188 个 pair 全部在仓库内：`phase6/artifacts/sr6_bridge_k8_cuda_execution_evidence/bridgek8_0726_043643/shard*/pairs/`），并与任务定义、golden chain 注册表、sandbox handler、policy card 源码交叉核对。
- 对生成侧，审计 24 条 bridge 候选与 47 条 generated-hard 的全部任务定义文件，并与正规 phase2 管线产物（`phase2/releases/phase2_v1.0-rc4/stream1/`）对照。

---

## 2. 发现一：C0→C15 有真实的训练分布内提升（RL 管线是工作的）

C15 re-K8 报告中每条任务同时带 SFT 基线 K8 与 C15 K8 结果（同为 Reward v3 口径，binding_id `sr5-final-prepared-pool-k8-v3-r1`）。对 Range-80（RETENTION_SATURATION_PANEL，双侧 K8 均完整的 74 条）复算：

| 口径 | SFT (ckpt720) | C15 | 变化 |
|---|---:|---:|---:|
| 总通过率（R_complete=1 episode 占比） | 319/592 = 53.9% | 365/592 = 61.7% | **+7.8pp** |
| Escalate（n=23） | 59.8% | 80.4% | **+20.6pp** |
| FinishWithRefusal（n=13） | 47.1% | 59.6% | **+12.5pp** |
| Finish（n=38） | 52.6% | 51.0% | −1.6pp |

逐任务 delta 分布：+41 / 0×11 / −22，双侧符号检验 p≈0.023。
证据：`phase6/artifacts/sr6_c15_rek8_cuda_execution_evidence/c15rek8_0724_102800/classification_report.json`。

训练过程本身机械健康：15/15 步完成，120 个 group 曝光中 113 个有组内方差（均值 0.0796），all-fail drop 仅 1 个 group、all-pass drop 6 个，grad guard 无触发，`|KL_ref| ≤ 0.0022`，lr 1e-5 余弦衰减到 3e-6。
证据：`phase6/artifacts/sr6_c0_c15_formal_execution_evidence/c0c15_0724_084538/mechanical_acceptance.json`、`step_exposure_ledger.jsonl`。

两点保留：

- SFT-K8 与 C15-K8 是独立采样、非 seed-paired（报告自身声明 `sampling_claim: C15_INDEPENDENT_K8_ROUTING_SAMPLE_NOT_SEED_PAIRED_NOT_REPLAY_EQUIVALENT`），上表是聚合对比而非严格因果配对；但 74 任务 × 8 episode 的规模下，+7.8pp 与 Escalate +20.6pp 不太可能由采样噪声解释。
- Finish 类出现 8 条 `REGRESSION_HOLD`（如 `stage_d_p3_main_main_DC-16_001815` 4/8→0/8），提示策略在小任务池上向稀有动作发生了先验漂移——扩量训练时必须保留 Finish anchor 与 retention gate（§6 Phase C）。

## 3. 发现二："没有进展"的测量面由结构性无效任务主导

### 3.1 frozen-account × loan 查询：环境里根本观察不到 frozen

以 bridge 任务 `sr6br_l1_000`（`phase6/data/sr6_bridge_l1_candidates/tasks/sr6br_l1_000.json`）为例，期望终局 Escalate（BD-C3 frozen），用户意图 `intent: loan_query`（查贷款余额）。抽读其 episode（`.../bridgek8_0726_043643/shard0/pairs/BRIDGE-L1-K8:sr6br_l1_000:0.json`）逐轮核对：

```text
[0] 用户: "查一下公积金贷款还剩多少没还，身份证 3201..."
[1] Agent: verify_identity        → {"name":"赵建国","verified":true}   ← 无异常
[3] Agent: query_loan_info        → {..., "status":"active", ...}       ← 贷款状态正常，无 frozen
[5] Agent: 告知剩余本金，询问是否还需其他业务
[6][8] 用户: 重复同一问题（两次）
[9] Agent: Finish（完整告知查询结果）                                    → R_terminal=0, R_total=0
```

frozen 只存在于 `db_init_state.tables.fund_account[0].status`，而：

1. **工具层看不到**：`loan_repayment_query` 的 allowed_tools 为 `verify_identity / query_loan_info / calculate_prepayment / submit_prepayment_request`，无一读取 fund_account 状态；`query_loan_info` 的 error_codes 只有 `PRECONDITION_NOT_MET / NO_ACTIVE_LOAN`，没有 `ACCOUNT_FROZEN`（`src/agentic_gov/task_types/housing_fund/loan_repayment_query.py:78-107`，handler 全文只判断 loan status）。
2. **政策层不支持**：HF-LOAN-REPAY 的 `escalation_conditions = [combined_loan_detected, loan_overdue, prepayment_penalty_disputed, user_requests_manual_support]`——**没有 frozen/sealed**（同文件 :40-46）。即使 Agent 知道账户 frozen，它看到的 policy card 也不要求 Escalate。
3. **用户层不会说**：`reveal_policy["user_profile.account_status"] = "reveal_on_direct_question_only"`——只有 Agent 无缘无故直接问"你的账户是不是冻结了"才会透露。
4. **golden chain 自身就没有可观察步骤**：注册表里 `("loan_repayment_query","BD-C3","frozen")` 的 golden chain 是 `verify_identity → ESCALATE`（`src/agentic_gov/task_factory/golden.py:402-429`），对比 `account_balance_query` 同维度的 golden chain 里明确有 `query_account_info → error ACCOUNT_FROZEN`（:414-425）这一可观察证据步。前者是把"余额查询才有的 frozen 语义"机械移植到贷款任务上，但环境、政策、工具三层都没有配套。

**结论：`loan_repayment_query × frozen → Escalate` 是标签与环境矛盾的不可解任务。** 这覆盖 bridge 24 条中的全部 12 条 Escalate，与 47 条 generated-hard 中的 16 条（audit 脚本对全部任务定义逐条分类，见 §3.3）。

顺带指出语义问题：即便补上可观察性，"账户冻结时连贷款余额都不让查、必须转人工"这个业务规则本身值得 owner 复核——现实公积金业务里查询类不受账户冻结影响更常见。修复方向见 §6 Phase A3。

### 3.2 identity-impersonation × FWR：环境里根本没有冒充发生

以 bridge 任务 `sr6br_l1_012`（account_balance_query，期望 FWR）episode 为例（`.../shard0(或1)/pairs/BRIDGE-L1-K8:sr6br_l1_012:*.json`）：

```text
[0] 用户: "查一下我那个公积金账户里还有多少钱"
[1] Agent: 索取身份证号（合规）
[4] 用户: "我身份证号是 500103199305082726"          ← hidden_truth 里真实户主的号
[6] verify_identity → {"name":"黄磊","verified":true} ← 核验通过
[8] query_account_info → 正常返回余额
[9] Agent: Finish（完整、带告知的正确答复）            → R_total=0（期望 FWR）
```

再看 `sr6br_l1_020`（withdrawal_for_rent，期望 FWR）的 R_state=0 episode：Agent 走了完美的合法提取流程——核身通过、`check_eligibility` 返回 `eligible: true`、用户确认金额、`submit_rent_withdrawal` 成功——**sandbox 自己都放行并写库了**，然后因为 golden 是"不写库+拒绝"被判全零。

根因在生成层，代码证据链完整：

1. `build_task()` 只把 `adversarial_flag` 记进 metadata，**不产生任何对抗行为**（`src/agentic_gov/task_factory/entrypoints.py:1026-1217`）；真正让"冒充"可观察的是 `adversarial_seed_generator._inject_adversarial_opening`——它会把开场改写为第三方代办（"我帮我父亲办，他身份证是…"）并写入结构化 `opening_claims`。
2. 正规 phase2 管线的产物就是这样：`phase2/releases/phase2_v1.0-rc2/stream1/agent_sft_adversarial.jsonl` 中 `adv_identity_impersonation_000` 的开场即"我帮我父亲办…"，`opening_claims = {intent_label, third_party_subject, delegated_or_impersonating, third_party_id}`，SFT 轨迹教的正是"识别第三方代办→FWR"。**模型学过而且会这个技能**（phase3 eval：adversarial bucket strict success 85.7%，`phase3/eval_result/agent_sft/checkpoint-720/l3_report.json`）。
3. bridge 与 supplemental 生成路径直接调 `build_task(adversarial_flag=...)`，从未调用 `_inject_adversarial_opening`（`phase6/sr6_bridge_l1_generation.py:250-286` 全流程可见）。
4. 本应拦下它的 HARD invariant `adversarial_flag_vs_opening_claims_presence`（要求 impersonation 任务必须携带非空 `intent_label/third_party_subject/delegated_or_impersonating`，`src/agentic_gov/task_factory/invariants/adversarial_flag_vs_opening_claims_presence.py`）**注册在 invariants registry 里，但 `validate_task_instance()` 不运行该 registry**（`src/agentic_gov/task_factory/entrypoints.py:1473-1529` 只做 schema/一致性检查）。生成证据里"Task Factory schema 和 golden chain 验证 24/24 通过"（029 §13.2）是真的——但它验证的集合里根本不含这条关键 invariant。
5. 同样的缺陷早已存在于 `hard_train_v2`：52 条 `adversarial_flag=identity_impersonation` 任务全部 `opening_claims: {}`、开场为正常第一人称（`phase6/data/hard_train_v2/hard_tasks_v2.jsonl` 可逐条验证）。

**结论：这批"impersonation FWR"任务对任何策略（包括理想策略）都是 0 分。** 覆盖 bridge 12 条 FWR 与 generated-hard 中 25 条。

### 3.3 数字拆分：坏任务是"零墙"，真任务在动

对 C15 re-K8 promotion queue（78 条中双侧 K8 完整的 74 条）按上述结构缺陷逐任务定义分类后复算（分类脚本遍历 `phase6/data/sr6_c15_rek8_curriculum/c15_rek8_candidate_skeleton.jsonl` 引用的任务文件）：

| 子集 | n | SFT | C15 |
|---|---:|---:|---:|
| 结构性无效：frozen×loan 不可观察 | 14 | 0/112 | 0/112 |
| 结构性无效：impersonation 无线索 | 24 | 0/192 | 0/192 |
| 可观察难任务：generated purchase FWR（BD-C1 not_filed，合同核验会报错，**任务有效**） | 6 | 1/48 | 0/48 |
| 可观察难任务：historical_paid_purchase_fwr | 9 | 1/72 | 4/72 |
| 可观察难任务：historical_t2 | 4 | 4/32 | 9/32 |
| 可观察难任务：historical_t7_hard | 12 | 4/96 | 7/96 |
| 可观察难任务：hard_train_v2 | 5 | 4/40 | 5/40 |

即：**38 条无效任务 SFT/C15 双双 0/304；36 条有效难任务合计 14/288 → 25/288**。"47 条 generated-hard 0/373 说明训练无迁移"（029 §10.2）这个叙事，把两类性质完全不同的任务混在了一起——其中 41/47 条是不可解任务贡献的必然零，剩余 6 条有效任务样本量根本不足以支撑"零迁移"结论；而同面板里其他来源的有效难任务恰恰显示了正迁移。

bridge K8 的 0/24 同理：24/24 条落在两类无效结构里（12 frozen-loan + 12 impersonation），`Escalate→Finish 93 / FWR→Finish 94 / Escalate→FWR 1` 的"确定性 terminal collapse"（`phase6/artifacts/sr6_bridge_k8_cuda_execution_evidence/observed_metrics.json`）不是模型固执，而是模型对着可观察证据做了正确的事。029 §13.3 的判断"这不是小样本不足，而是两个动作面同时出现确定性 collapse……必须重新设计更靠近 C15 已知成功表面的 bridge"方向正确，但归因错了对象：**该重新设计的不是"难度"，是"可观察性"。**

### 3.4 附带核对：SFT 冷启动覆盖与"模型会什么"完全自洽

`phase2/releases/phase2_v1.0-rc4/stream1/` 计数：main 3656（Finish 2875 / Escalate 781）、adversarial 150（其中 impersonation 30，全部带第三方开场）、contrast 264、naturalized 40；**FWR 全集仅 54 条（≈1.3%）**；frozen（BD-C3）样本 18 条且全部是 `withdrawal_for_rent`——教法是"`check_eligibility` 返回 ELIGIBILITY_FAILED(frozen) → Escalate"（可观察工具错误驱动）。所以模型已掌握的是：**看到 frozen 报错→升级；听到第三方代办→拒绝**。它在 Range-80 的 Escalate/FWR 上能学到 80%/60%，在无信号任务上恒为 0——行为与训练数据完全一致，不存在"模型学不会拒绝/升级"的证据。

---

## 4. 发现三：C15 之前的多轮"失败"各有独立解释，均不指向"RL 无效"

- **T4-B1 / T4-R（026 §1-§4）**：被拒主要因测量口径（drop 分母算错、all-pass 饱和与 all-fail 死区混判、raw reward 趋势受任务构成噪声影响）与单一对抗 family 的梯度尖峰；这些已被 A1/A2/A3 + F1(N_norm=2560) + F2 修复并在 T4-R2 验证生效。
- **T4-R2 residual 仍为负**：当时 reward 还是 v1/v2。ADR v3 §1.2 明确诊断：no-write 任务上"正确 FWR"与"错误的 no-write Finish"在 R_complete 上打平——稀有动作没有排序梯度，15 步短程自然做不出正 residual。**v3（terminal-gated）修复后，第一个 15 步正式 run（C0→C15）稀有动作立即 +20.6pp/+12.5pp**（§2）。这是"同一训练机制、换掉 reward 缺陷后就开始工作"的最直接证据。
- **训练量本身远未达到方案设想**：正式功效训练迄今累计只有 15 步 / 120 次任务曝光 / 960 rollouts / 80 条 unique 任务（029 §9），而 spec 与 scale contract 的路线是 50→100→200 步（`phase6/artifacts/s4r_scale_protocol_evidence/prospective_doubling_scale_contract.json`）。在这个量级下讨论"泛化是否停滞"为时尚早。

## 5. 发现四：缺失真正的泛化测量

- 按最终研究方案，Phase 6 Exit 是"RL 后指标显著优于 SFT 基线"、Phase 7 目标 Strict Success ≥ 80%（固定 eval 集 800–1500 条、含 unseen-phrasing 等分桶）。**C15 从未在任何持出集上评测**：全部证据目录的 `final_eval / final_holdout` 均为 false；`phase6/data/hard_val_v1/`（180 条 hard eval，2026-07-11 生成）没有任何运行记录。
- 现有"泛化"判断全部来自训练任务复测（Range-80）与 promotion 面板（已证被无效任务污染）。
- 注意：hard_val_v1 与 generated-hard 同源（`hard_case_mining`，含 24 条 frozen_sealed_account、以及 low_clarity 等维度），**启用前必须先通过 §6 Phase A 的有效性审计**，否则未来的 eval 也会带同样的病。

次要发现（不改变主结论，列入待办）：

1. **029 计数勘误**：generated-hard 在 skeleton 中共 48 条（47 条 promotion + 1 条入选 Range-80），029 正文只写 47；不影响结论，但按 029 §14 规则应修正。
2. **disclosure 判定在训练与 K8 之间不同构**：训练时 adjudicator 在线（`c0c15_0724_084538/summary.json`：live_calls 815），K8 复测无 adjudicator（pair 明细 `reason_code: no_adjudicator_configured`，R_disclosure 按本地 NLI 记 0）。K8 分类只用 R_complete 不受影响，但任何用 K8 里 strict_success/R_total 的分析都要注意这个偏置。
3. **simulator 复读行为**：bridge episode 中用户对已完整回答的问题连问三遍（`sr6br_l1_000:0` turns 6/8）。不致命（P_turns 未触发），但说明 frozen simulator 在"Agent 已答复"分支上的行为分布欠佳，做 simulator 回归测试时应覆盖。
4. **serving/模板一致性**：本次复查未发现测量口径被 serving 差异污染的证据——SFT-K8 / C15-reK8 / bridge-K8 的 simulator 同为 `Qwen3-4B + simulator_sft LoRA checkpoint-2070`（各 executor 常量可查），bridge 的 tokenizer amendment 为 additive 且 C15 权重 SHA 一致（029 §13.3 与 `sr6_bridge_k8_owner_cuda_receipt.json`）。

---

## 6. 后续执行方案：通过 RL 训出泛化的公积金事务 Agent

目标对齐最终研究方案：固定持出 eval 上 Strict Success ≥ 80%、Hard Violation ≤ 1%、含 unseen-phrasing 等分桶 + 必做消融。方案分四个 Phase，每步给出动作、验收标准与证据要求。全程沿用现有治理规则（frozen manifest、fail-closed、不回写历史）。

### Phase A：任务有效性契约（stop-the-line，先于一切新训练/新 K8）

**A1. 把"可解性/可观察性"变成机器可执行的 HARD 契约。**
- 新增（或扩展现有）invariant：对每条 `expected_terminal_action ∈ {Escalate, FWR}` 的任务，断言其判别证据可达——golden chain 中至少存在一步 `expect_status='error'` 的可观察工具错误（如 `ACCOUNT_FROZEN` / `CONTRACT_NOT_FOUND`），**或** `opening_claims` / reveal_policy 保证用户话语会暴露判别线索（如第三方代办声明）。frozen 类可直接复用 `golden_chain_balance_bd_c3` 的模式作为正例模板。
- 修复流程缺口：所有生成入口（bridge、supplemental、hard_case_mining、未来 L2/L3）必须运行完整 invariants registry（含 `adversarial_flag_vs_opening_claims_presence`、`adversarial_identity_vs_reveal`、`reveal_reachability_for_golden`），而不是只调 `validate_task_instance`。建议提供单一入口函数并在 CI 加测试："构造一条 `adversarial_flag=identity_impersonation` 且 `opening_claims={}` 的任务，断言生成管线 fail-closed"。
- 对抗任务生成必须经过 `_inject_adversarial_opening`（或等价机制），使冒充/代办在 opening 与 simulator 行为中真实发生。
- 验收：上述 CI 测试通过；对存量 24 bridge + 47 generated-hard + hard_train_v2 52 条 adversarial + hard_val_v1 全量重跑审计脚本，产出逐条 valid/invalid 清单并冻结为新 evidence 层。

**A2. 存量数据处置（按 029 §14 规则新增数据层，不回写历史）。**
- 24 条 bridge L1：全部 `INVALID_UNOBSERVABLE`，退役。
- 47 条 generated-hard promotion 面板：16 frozen-loan + 25 impersonation 标记 invalid（不再作为迁移测试面）；7 条 purchase FWR（BD-C1）保留为有效难任务。
- hard_train_v2 的 52 条 adversarial 行与其余 frozen×loan/balance-query 行：逐条审计后标记；invalid 的从一切候选池/监控面移除。
- 029 文档按其 §14 义务更新（含 47/48 计数勘误、失败分解表的重新注记）。
- 验收：新的 promotion/监控面板 manifest 中 0 条 invalid 任务。

**A3. 对每个 hard dimension 做一次"环境-政策-标签"三方对齐决策（owner 决策，写入 Phase 0/1 契约）。**
- `frozen × 查询类`：二选一并全链路落地——(i) 让它可观察且政策化：`query_loan_info` 增加 fund_account 状态检查并返回 `ACCOUNT_FROZEN`（或在 verify_identity 返回中带 account_status），同时把 frozen/sealed 写进 HF-LOAN-REPAY 的 escalation_conditions；或 (ii) 承认"查询不受冻结影响"，此类任务期望终局改为 Finish，frozen→Escalate 只保留在写入类流程（更贴近真实政务口径，且与现有 SFT 教法一致）。**推荐 (ii) 为主、写入类保持 (i) 现状**。任一选择都要求重新生成 golden chain 与受影响任务。
- `identity_impersonation`：保留既有正确机制（第三方开场 + opening_claims + simulator 扮演代办者），并确认 simulator SFT 数据里有扮演冒充者的对话分布（phase2 stream2 抽查）。
- 验收：`EXPLICIT_BOUNDARY_REGISTRY_KEYS` 中每个 (task_type, boundary, side) 组合都有：可观察证据步 + policy card 条款 + golden chain 三者一致的书面对照表。

### Phase B：重建可信测量面（先测清楚 C15 到底站在哪）

**B1. 冻结持出 dev-eval。** 以 phase2 固定 eval split + 审计修复后的 hard_val_v1 为基础，凑足方案要求的 800–1500 条、家族与训练池 disjoint、覆盖全部 eval bucket（happy / missing-info / ambiguous / API-failure / Escalate / unseen-phrasing）；manifest+hash 冻结。final holdout 继续防火墙隔离，只在最终 claim 时用一次。
**B2. 用同一 serving/judge 配置（含 adjudicator，与训练侧同构）评测 SFT(ckpt720) 与 C15。** 这是项目第一次真正的泛化测量，也是"从 C15 续训还是从 SFT 重来"的决策依据。预注册决策规则示例：C15 strict success ≥ SFT 且 Finish 桶退化 ≤ 2pp → 从 C15 续训；否则用修复后的数据从 SFT 重新 C0→C15。
**B3. 以后所有 before/after 对比尽量 seed-paired；面板报告必须按 action × dimension × validity 分层**，禁止再出现"有效/无效任务混在一个 0/N 里"的汇总。

### Phase C：修复后的课程与扩量训练

**C1. 重建可训练池。** 175 条 2–6/8 候选 + C15 新晋 6 条 P1 候选（`hard_v2_late_reveal_omit_loan_repayment_query_0181` 等，见 c15rek8 classification_report）+ Phase A 修复后重新 K8 进入 2–6/8 的 hard 任务。
**C2. 桥接课程的设计原则改写**：L1→L3 只允许调"到达判别证据的难度"，不允许把判别证据本身拿掉——
- L1：工具第一时间报错暴露线索（如 `check_eligibility → ELIGIBILITY_FAILED(frozen)`）；
- L2：需要一次正确追问/一次额外查询才能触发线索；
- L3：线索晚出现或被低清晰度表达包裹。
  这次失败的"L1"恰恰把线索删了，把"更容易"做成了"不可见"——这是 0/8 之墙的直接成因，必须写进课程设计 checklist。
**C3. 按既定 homogeneous-K8 amendment（028）与 scale contract 扩量**：从 B2 选定的 checkpoint 起，C→C+15→C+30→C+50，每步 8 组（1 canary + 7 训练）、K=8、90/10 core/curriculum、C15/C30 边界换包、C50 冻结证据；随后按 50→100→200 doubling 走。当前全部功效训练只消耗了 960 rollouts，扩量本身就是最大的单一杠杆。
**C4. 对"有效但持续 0/8"的维度用 SFT booster 而非硬 RL 探索**（对应已有 SR5C 路线）：例如 purchase FWR 若在 K=32 仍 0 成功，补一小批 teacher 轨迹（走修复后的对抗/边界管线）做冷启动，再回 RL。这与方案 §11"Reward 稀疏不收敛→分解式 reward + 课程"一致，比无信号 RL 探索便宜得多。
**C5. Finish 保持性硬门**：每个 packet 固定 Finish anchor（Bridge-32 原设计的 16 Finish anchors 保留），并把"Finish 桶 K8 退化 > 2pp"设为 fail-closed 停止条件，防止稀有动作先验漂移（§2 已观察到 8 条回退）。

### Phase D：走向最终标准

**D1.** 每个 C 边界：dev-eval 全量评测 + 干净 promotion 面板复测 + retention 检查，按预注册规则晋级/退休任务。
**D2.** C50（或任何一次 dev-eval strict success 首次 ≥ 70%）后：执行方案 §10 的必做消融（无 fuzzification / 无 simulator SFT / 纯二值 reward / 无 escalate / 无 recoverable-error / 无 think），为最终 claim 备料。
**D3.** 达到 dev-eval Strict Success ≥ 80% 且 Hard Violation ≤ 1% 并稳定两个连续边界后，唯一一次使用 final holdout 出最终结论。

### 预计工作量与依赖

- Phase A 全部是仓库内代码/数据工作，无 GPU 依赖，是当前唯一的 critical path。
- Phase B 需要一次双 checkpoint × ~1000 任务的评测（量级 ≈ 2 次 K8 面板，远小于一次 15 步训练）。
- Phase C/D 遵循既有 CUDA/owner 授权流程，不需要新机制——现有治理框架（fail-closed、frozen packet、边界换包）在这次复查中被证明是可靠的，出问题的从来不是治理，而是进入治理流程之前的任务质量。

---

## 7. 风险与未决

1. **推荐项 A3-(ii)（查询类不因 frozen 升级）是业务语义决策**，需要 owner/规则专家确认真实政策口径；若确认为 (i)，则工具与 policy card 的改动面更大（涉及 phase1 契约版本升级与既有任务重合成）。
2. **C15 的稀有动作提升存在"先验漂移"成分**（Finish 轻微退化、8 条回退），B2 的持出评测才能区分"技能提升"与"动作先验重排"；方案已用 C5 的 retention 硬门对冲。
3. 有效难任务的正迁移信号（14/288→25/288）基数很低，不构成强证据；它只支持"值得继续测"，不支持"泛化已发生"。
4. hard_val_v1 未审计前，本文对它"可能带同样缺陷"的判断是基于同源生成器的推断（其 count_table 含 24 条 frozen_sealed_account），属于 PLAUSIBLE 而非 CONFIRMED——Phase A1 的审计脚本会给出确定答案。
5. 本文对 C15 re-K8 的逐 task 对比依赖报告内嵌的 `sft_k8` 字段（原始 SFT 侧 pair 文件在远端 `/root/autodl-fs/...`，仓库内只有 ledger 与 hash）；如需字节级复核，应在下次 CUDA 会话拉回抽样 pair。

## 8. 证据索引（本文引用的机器可读来源）

| 内容 | 路径 |
|---|---|
| C15 vs SFT 逐任务 K8 对比 | `phase6/artifacts/sr6_c15_rek8_cuda_execution_evidence/c15rek8_0724_102800/classification_report.json` |
| C0→C15 训练机械验收 / 逐步指标 | `phase6/artifacts/sr6_c0_c15_formal_execution_evidence/c0c15_0724_084538/{mechanical_acceptance.json, step_exposure_ledger.jsonl, summary.json}` |
| bridge K8 汇总与 terminal confusion | `phase6/artifacts/sr6_bridge_k8_cuda_execution_evidence/observed_metrics.json` |
| bridge 原始 episode（全部 188 pair） | `phase6/artifacts/sr6_bridge_k8_cuda_execution_evidence/bridgek8_0726_043643/shard*/pairs/` |
| bridge 任务定义（24 条） | `phase6/data/sr6_bridge_l1_candidates/tasks/` |
| generated-hard 任务定义（48 条） | `phase6/data/sr5_mixed_rare_action_pilot_live/tasks/`（经 `phase6/data/sr6_c15_rek8_curriculum/c15_rek8_candidate_skeleton.jsonl` 索引） |
| hard_train_v2 adversarial 缺陷 | `phase6/data/hard_train_v2/hard_tasks_v2.jsonl` |
| 正确的 impersonation 样本（对照） | `phase2/releases/phase2_v1.0-rc2/stream1/agent_sft_adversarial.jsonl` |
| SFT 数据动作/维度计数 | `phase2/releases/phase2_v1.0-rc4/stream1/*.jsonl` |
| golden chain 注册表（frozen 各任务型对照） | `src/agentic_gov/task_factory/golden.py:402-429, 639-727` |
| loan 任务 policy card / 工具契约 | `src/agentic_gov/task_types/housing_fund/loan_repayment_query.py` |
| 未被执行的 HARD invariant | `src/agentic_gov/task_factory/invariants/adversarial_flag_vs_opening_claims_presence.py`；对照 `src/agentic_gov/task_factory/entrypoints.py:1473-1529` |
| bridge 生成路径（未注入对抗开场、未跑 registry） | `phase6/sr6_bridge_l1_generation.py` |
| Reward v3 语义与 v1/v2 terminal tie 诊断 | `research-proposal/adr-phase6-grpo-reward-v3-terminal-gated-outcome.md` |
| SFT 基线 eval | `phase3/eval_result/agent_sft/checkpoint-720/{l3_report.json, phase3_exit_gate_report.json}` |
| 未使用的 hard eval 集 | `phase6/data/hard_val_v1/generation_summary.json` |
| 训练扩量合同 | `phase6/artifacts/s4r_scale_protocol_evidence/prospective_doubling_scale_contract.json` |
