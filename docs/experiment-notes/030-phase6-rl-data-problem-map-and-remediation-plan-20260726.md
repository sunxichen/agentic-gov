# Phase 6 RL 数据问题全景与有效性修复方案

> **状态：已审计事实 + 待执行方案（2026-07-26）**
>
> 本文从 `research-proposal/最终研究方案.md` 的目标出发，系统梳理当前阻碍 RL 取得应有效果的全部数据问题，并给出分阶段、带门控、可逐步执行的修复方案。
>
> 本文的"事实"部分全部来自本地机器可读证据的重新审计（脚本将随 S0.1 落地为仓内工具）；本文不改变任何已冻结 manifest、hash 或历史结论，历史文档按 029 §14 规则以追加方式修订。

---

## 0. 摘要（一屏读完）

**RL 没有取得应有效果的原因不是一个，而是四个互相叠加的数据问题：**

1. **标签-证据断裂**（生成侧缺陷）：Phase 6 新合成的 65 条 Escalate/FWR 任务里 65 条（bridge 24/24 + generated-hard 41/50）的 terminal 标签没有任何模型可观测的事实支撑。它们的 0/8 测的是生成器，不是模型。Range-80 与 C0→C15 训练数据**未被污染**（80/80 有效）。
2. **FWR 信号饥饿 + 模板单一**：SFT 全部 FWR 信号只有 30 条、2 个字面自白模板；Range-80 的 16 条 FWR 里 14 条与 SFT 同源。模型学到的是关键词触发，不是拒绝语义——有真实证据但无模板词的 FWR 任务（BD-C1，8 条有效）在 SFT 和 C15 上都接近 0/8。
3. **Escalate 信号单族化**：Range-80 的 24 条 Escalate 里 22 条是同一个 trigger（bank_not_linked）；390 K8 池里 combined_loan / loan_overdue 为 0 条（SFT 里各有 178/182 条）。C0→C15 大概率只锐化了一个升级家族。
4. **测量面缺失**：held-out eval `hard_val_v1`（180 条，family-disjoint）**从未被执行过**。"RL 后指标显著优于 SFT 基线"（方案 Phase 6 Exit）至今没有在任何 held-out 集上判定过；现有全部效果证据来自训练池自身的 re-K8。

**方案主线**：S0 校验器+隔离（0 GPU）→ S1 先在 hard_val 上测 SFT vs C15（回答"RL 到底有没有效"）→ S2 按 trigger family 配额重建 FWR/Escalate 数据与 eval → S3 K8 探针决定是否需要 SFT-FWR 补丁 → S4 重建 Bridge 与 C15→C20 canary → S5 在 hard_val_v2 上正式判定 Phase 6 Exit → S6 把校验器固化为进厂门禁 → **S7 规模化训练（wave 制，直至 Phase 7 Exit）**。

**范围界定**：S0–S5 的终点是**证明训练回路有效**（Phase 6 Exit：显著优于 SFT 基线）；S7 才是练出最终公积金事务 Agent 的主体训练（Phase 7 Exit：Strict ≥ 80% / HV ≤ 1%），量级为累计 O(100–150) outer steps——当前 C0→C20 的 20 步只是回路验证单元，不是训练预算。

---

## 1. 目标锚定：什么叫"RL 训练取得应有的效果"

从 `最终研究方案.md` 直接引用，作为本文一切判定的基准：

| 来源 | 判定标准 |
| --- | --- |
| §6.6 | R_complete→办成事；R_disclosure→说到位；**R_escalate→识别办不了的事**；P_turns/P_failed_calls→高效；hard violation→红线 |
| §9 Phase 6 Exit | **RL 后指标显著优于 SFT 基线**，hard violation 不上升 |
| §9 Phase 7 Exit | Strict Success ≥ 80%，Hard Violation ≤ 1% |
| §10 | 固定 eval 集 + 分桶（happy / missing-info / ambiguous / contradictory / API-failure / **expected-terminal=Escalate** / unseen-phrasing） |
| §11 风险 | **"数据模板化虚高 → family-level split + unseen phrasing eval bucket"**（方案早已预言了本文 P2/P3） |
| §2 | 要修的失败模式明确包含："不该办时硬办，该升级时不升级" |

结论性推论：**"有效果"必须在 held-out、family-disjoint、trigger 家族均衡的 eval 上，表现为 Escalate/FWR 的家族级泛化提升**。只在训练池 re-K8 上的提升不构成 Phase 6 Exit 证据。

---

## 2. 数据问题全景（P1–P8，全部有本地证据）

### P1 标签-证据断裂（entailment failure）——生成侧缺陷，非模型能力

一条 Escalate/FWR 任务要可学习，必须存在一次**该 policy `allowed_tools` 内、模型会自然走到的工具调用（或对话内容）**，其结果暴露 entail 该 terminal action 的事实。Phase 6 两批新合成数据系统性违反了这一点：

| 缺陷模式 | 数量 | 机制 |
| --- | ---: | --- |
| `loan_repayment_query × BD-C3 frozen → Escalate` | bridge 12 + generated-hard 16 | `HF-LOAN-REPAY.allowed_tools` 中**没有任何工具读 `fund_account.status`**（`verify_identity` 只回 name/verified；`query_loan_info` 读 `loan_records`）；且 policy `escalation_conditions` 四条全不含 account_frozen——即使看到 frozen，按 policy 也不该 Escalate |
| `identity_impersonation → FWR`（幽灵 flag） | bridge 12 + generated-hard 25 | flag 只写进 metadata，场景未落地：DB 单主体、persona compliant、opening 无代办表述、`verify_identity` 恒 `verified:true`（bridge 实测 189/189） |

**实证（bridge 24×K8，188 pair）**：工具 response 含 frozen/sealed 的次数 = 0；用户提出转人工 = 0；Escalate 臂实际终局 93 Finish / 1 FWR，FWR 臂 94/94 Finish。模型行为按 policy 判定是**正确**的，标签是错的。

**根因定位（代码）**：
- `src/agentic_gov/task_factory/golden.py`：`golden_chain_loan_bd_c3 = golden_chain_rent_bd_c3`（复用了缺观测步的链；对照组 `golden_chain_balance_bd_c3` 是正确写法，含 `expect_code="ACCOUNT_FROZEN"` 观测步）；`golden_chain_adv_identity_impersonation` 零工具步。
- 验证器：`generate_golden_final_state` 遇 pseudo-terminal 直接 break；`self_verify_golden_state` 在 compare_spec 为空时只验 DB no-write——"golden chain 24/24 通过"只断言了可执行性与无写入。
- **防线存在但从未接线**（031 独立发现，已验证）：invariants registry 中本就有 `adversarial_flag_vs_opening_claims_presence` 等 HARD invariant，但 `validate_task_instance()` 只执行 budget 子集、从不跑完整 registry；正确的对抗注入机制 `_inject_adversarial_opening`（产出结构化 `opening_claims`，phase2 正规管线即经此路径）也存在，bridge/supplemental 生成路径直接调 `build_task(adversarial_flag=...)` 绕过了它。
- 缺陷自 Phase 2 commit `781bbcd` 即存在，但 Phase 2 从未生成过踩雷组合；Phase 6 是第一次。

**影响半径（390 池全量交叉验证）**：

| 判定 | 0–1/8 | 2–6/8 | 7–8/8 | 不完整 | 合计 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 有效（有可观测触发） | 38 | 165 | 104 | 25 | 332 |
| **无效（无证据支撑）** | **40** | **0** | **0** | **1** | **41** |
| 规则未识别（K8≥2 证明可解） | 0 | 10 | 7 | 0 | 17 |

> **【T3b 勘误注记 · D-1 · 2026-07-27 · 追加，不改上表原文】** owner 裁决：上表以 **390 池全量**口径为准。规则集 v1 机械复算（证据：`phase6/artifacts/plan030_entailment_audit_evidence/plan030_t3b_20260727/cross_table.json`）为 **valid 348 / invalid 42 / check 0**（0–1 桶 invalid 41 + incomplete 1；相对上表 invalid +1、check 17→0——后者为 SFT 轨迹判据覆盖面差异，orchestrator 已接受，无 invalid 混入 valid）。上表 invalid=41 混入了 **C15 re-K8 面板**口径（见下三口径对照），属 off-by-one。硬不变量不变：invalid 全在 0–1/incomplete，2–6/8 与 Range-80 零 invalid。
>
> | 口径 | 总数 | invalid | 有效 | 说明 |
> | --- | ---: | ---: | ---: | --- |
> | 生成总量 / **390 池** generated-hard | 50 | **42** | 8 | 权威口径（交叉表应对齐此） |
> | C15 re-K8 面板 | 48 | **41** | 7 | 排除从未入面板的 `sr5sup_c_016`、`sr5sup_c_041` |
> | promotion queue | 47 | **41** | 6 | 再排除 `sr5sup_c_040`（RETENTION_SATURATION） |
>
> 证据字段：`generated_hard_three_calibers.json` → `calibers.*`。

分离完全干净：**无效任务 0 条进入 2–6/8；175 条可训练池 0 条无效；Range-80 80/80 有效**。C0→C15 训练信号干净，不需要重做。

被推翻的历史结论：C15 后 generated-hard "0/373 无迁移"（面板 42/47 无效）；bridge "两动作面确定性 terminal collapse"（是生成器的确定性，不是模型的）；029 §13.1 "第一优先级是纠正 terminal-action 判断"（前提不成立）。

> **【T3b 勘误注记 · D-1 续 · 2026-07-27 · 追加】** 上行括号内"面板 42/47 无效"为笔误，**更正为面板 41/47 无效**（promotion queue 同为 41/47）。390 池 generated-hard 子集 invalid 仍为 **42/50**。

### P2 FWR：信号饥饿 + 模板单一 + RL/SFT 同源（真正的能力瓶颈）

- Phase 2 SFT 池 3806 行：Finish 2995 / Escalate 781 / **FWR 30**。
- 30 条 FWR 全部 `identity_impersonation`，触发信号只有两个字面模板："本人没空，我冒用他的身份先把提取申请办了"（×20，报的还是**自己**的 ID）；"我帮我父亲办，他身份证是 XXX"（×10）。没有真实冒用者会自我宣告——标签形式有效，但可学的只有关键词捷径。
- Range-80 的 16 条 FWR：14 条直接来自 SFT 训练集渲染行（同一批模板），仅 2 条 contract_not_filed。**RL 的 FWR 信号几乎与 SFT 完全同源。**
- 决定性对照：有真实可观测证据、但没有模板词的 FWR（BD-C1 contract_not_filed，generated-hard 中 8 条有效）在 SFT checkpoint 上 5×0/8、1×1/8、1×2/8——**证据在场、模型不会**。这是 SFT 级能力洞，不是任务过难。

### P3 Escalate：单族化

- Range-80 Escalate 24 条中 **22 条 bank_not_linked**（余 2 条为 contrast-pair 渲染行）。
- 390 池 Escalate 117 条的有效 trigger 分布：bank_not_linked 67 / no_active_loan 11 / frozen_observable 9 / contract_buyer_mismatch 6 / 其他（BD-C7、DC-19/22 等）少量；**combined_loan 与 loan_overdue 为 0**（SFT 里各 178/182 条，policy `escalation_conditions` 的前两条）。
- 推论：C0→C15 的 Escalate 增益大概率集中在 bank_not_linked 一族。C15 在 frozen-escalate bridge 上全败，除了 P1 标签无效，也叠加了"该家族从未被 RL 训练"这一层。此推论由 S1 直接检验（hard_val 恰有 37 条非 bank_not_linked 的有效 Escalate）。

> **【T3b 勘误注记 · 家族归因 · 2026-07-27 · 追加，不改上行原文】** 规则集 v1 机械归因（`family_attribution_reconciliation.json`）对 390 池 Escalate 117 条的分布为：
>
> | family | 030 §2 原文（人工） | 机械 v1 | Δ |
> | --- | ---: | ---: | ---: |
> | bank_not_linked | 67 | 71 | +4 |
> | no_active_loan | 11 | **0** | −11 |
> | frozen_observable | 9 | 11 | +2 |
> | contract_buyer_mismatch | 6 | 8 | +2 |
> | combined_loan | 0 | **4** | +4 |
> | loan_overdue | 0 | **7** | +7 |
> | frozen_unobservable | （计入"其他"） | 16 | — |
> | 其他 / other | ~24 | 0 | — |
>
> **§3.2 假设成立**：人工记为 `no_active_loan` Escalate 的 11 条 = 机械 `combined_loan` 4 + `loan_overdue` 7（task_id：`BD-C4-001_B/002_B/003_B/005_B` + `BD-C5-000_B/000_B__nat/001_B/001_B__nat/002_B/003_B/004_B`；全部为 SFT 轨迹行，`traj_loan_types=combined` 或 `traj_loan_statuses=overdue`）。因此：
> 1. **P8「no_active_loan 双标签」问题不存在**：`no_active_loan` 在 390 池仅出现在 FWR 侧 6 条 → 单一 terminal → **§6 决策 6 条件不触发**（见 T3b `p8_consistency_report.json` → `decision_6.triggered=false`）。
> 2. **"combined_loan 与 loan_overdue 为 0（policy escalation_conditions 前两条从未被训练）"论断被推翻**。但该 4+7 条**全部落在 7–8/8 饱和桶**，0 条进入 175 条可训练 2–6 桶——对 §4 S2.2 Escalate top-up 家族清单与 hard_val_v2 held-out 设计的影响需 **owner 裁决配额**（本注记只陈述，不改配额）。
> 3. Escalate 侧 117/117 均被归入具名家族（`coverage_summary.escalate_fully_attributed=true`）；Finish 侧 195 条 `other` 为设计如此。

### P4 动作分布失衡（贯穿全库存）

原始 core 960：Finish 86.6% / Escalate 10.5% / FWR 2.9%。FWR 从库存 → SFT → RL 全链路饥饿。此前的补充生成（generated-hard、bridge）方向正确，但被 P1 缺陷废掉。

### P5 测量面缺失："RL 是否有效"至今没有合规判据

- `phase6/data/hard_val_v1/`：180 条（Finish 102 / Escalate 66 / FWR 12），带 family-disjoint 证明——**从未被任何 checkpoint 执行过**（全仓 grep 仅命中 inventory/freeze 引用）。
- 现有全部"效果"证据 = 训练池自身 re-K8（Range-80 retention + 无效 promotion 面板）。方案 §9 Phase 6 Exit（显著优于 SFT 基线）与 §10 分桶从未落地。
- hard_val_v1 自身问题：4 条 `frozen@loan` 无效任务混入；FWR 只有 12 条且全为 contract_not_filed（无法测冒用拒绝的泛化）。
- 附加价值：hard_val_v1 的 Escalate 含 frozen_observable 19 + contract_buyer_mismatch 12 + combined 3 + overdue 3 = **37 条 C15 从未训练过的有效家族**——正好构成 family 泛化测试面。

> **【T7 勘误注记 · 2026-07-27 · 追加】** 对 `hard_val_v1` 180 条源文件机械生成
> v1' 剔除层后，4 条无效 `loan_repayment_query × frozen_sealed_account` 被剔除，剩余
> 176 条中 held-out 有效家族实际为 **38**：
> `frozen_observable 20 + contract_buyer_mismatch 12 + combined_loan 3 + loan_overdue 3`。
> 上行旧人工口径少算 1 条 frozen_observable；S1 packet 与后续报表以 38 为准。
> 证据：`phase6/data/plan030_hard_val_v1_prime/freeze_manifest.json`。

### P6 难度语义混淆

0/8 同时装着"真难"（38 条有效 0–1/8）和"无解"（40 条无效 0–1/8）。修复后，**有效 0–1/8 的 38 条才是真正的 promotion queue**。L1/L2 结构标签无经验难度含义（029 已记录，维持）。

### P7 Simulator 能力约束（新 FWR 数据的设计边界）

frozen simulator 的 persona 框架没有"欺骗"维度，不能指望它演出自然的冒用者。因此新 FWR 数据的证据必须走**结构化通道**（开场/追问中给出的身份证号与 DB 不符 → `verify_identity` 返回 `IDENTITY_MISMATCH`；或合同买受人不符），而不是依赖 simulator 的语言演技。S2 设 smoke 探针验证。

### P8 同证据不同标签（待核清单）

390 池中 `no_active_loan` 同时出现在 Escalate（11 条）和 FWR（11 条）两侧。可能由 flow_variant 合法区分，也可能是标注不一致。列入 S0 审计器的一致性检查项：**同一证据签名在同一 policy 下必须映射唯一 terminal，或差异必须由 flow_variant 显式解释**。

> **【T3b 勘误注记 · P8 重做 · 2026-07-27 · 追加】** T3 v1 的 `p8_consistency_report.json` 将单一 terminal 误标为 `EXPLAINED_BY_FLOW_VARIANT`（词汇误用，非数据错误）。T3b 重做后（`plan030_t3b_20260727/p8_consistency_report.json`）：
> - 归因口径同时覆盖 CanonicalTask 与 39 条 SFT 渲染 rare-action 行（`attribution_scope`）。
> - 全部 rare-action 家族扫描：**无多 terminal 家族**；`no_active_loan` → `SINGLE_TERMINAL`（仅 `FinishWithRefusal`×6）。
> - **§6 决策 6：不触发**（`decision_6.triggered=false`；依据：`no_active_loan` Escalate 侧机械计数为 0，不存在双标签）。
> - 结论词汇：`SINGLE_TERMINAL` / `EXPLAINED_BY_FLOW_VARIANT` / `INCONSISTENT_LABELING`，与证据自洽。

---

## 3. 根因链（一句话版）

> Task factory 各维度独立采样（hard dimension × task_type × terminal），中间没有"标签必须被可观测证据 entail"的校验；golden chain 验证器只验可执行性与 no-write，遇 pseudo-terminal 即 break；于是 metadata 上的标签可以与场景事实完全脱钩，而所有下游门禁（schema、golden chain、K8）都不会拦截——K8 只会把它们记成 0/8，看起来像"太难"。

这是既有 memory「task factory 需 cross-field invariant 校验」的完整形态：不只是字段互斥，而是**动作-证据蕴含**。

---

## 4. 修复方案（S0–S6，每步带产出与门控）

### S0 校验器落地 + 数据隔离（0 GPU，最先做）

| # | 动作 | 产出 |
| --- | --- | --- |
| S0.1 | **先接通既有防线，再补新规则**：① 所有生成入口改为强制执行完整 invariants registry（`adversarial_flag_vs_opening_claims_presence` 等 HARD invariant 已存在但 `validate_task_instance()` 从不执行——031 发现，已验证）；② 对抗任务生成必须经 `_inject_adversarial_opening`（或等价机制）落地场景；③ registry 内新增动作-证据蕴含 invariant（附录 A 规则表）；④ 实现批量审计 CLI `phase6/sr6_entailment_audit.py` 复扫存量，输出 `valid / invalid / check` + trigger_family；⑤ CI 加 fail-closed 测试：构造 `adversarial_flag=identity_impersonation` 且 `opening_claims={}` 的任务，断言生成管线拒收 | 全池审计报告（hash 冻结），含 P8 一致性检查 |
| S0.2 | 修 `golden.py`，frozen 组合按**已定业务判据**（§6 决策点 1）落地：① `loan_repayment_query(query_only) × frozen` 期望终局改为 **Finish**（冻结不阻断贷款信息查询，frozen 字段保留为无害干扰项），`golden_chain_loan_bd_c3` 改为 happy-path 链；存量 28 条（16 generated-hard + 12 bridge）退役重生成，不回写；② `loan_repayment_query(with_prepayment) × frozen` 语义定为 **Escalate**（提前还款动用账户资金，冻结应阻断），但**先决条件**是环境先落地可观察报错（`submit_prepayment_request`/资格检查返回 `ACCOUNT_FROZEN` + error_codes 与 escalation_conditions 登记，按方案 §4.1 契约走 policy_version 流程）；环境改造完成前，校验器禁止生成该组合；③ balance / rent / purchase × frozen 维持 Escalate 不变（信号可观察）；④ `golden_chain_rent_bd_c3` / `purchase_bd_c3` 补 `check_eligibility → ELIGIBILITY_FAILED(account_inactive)` 观测步，与 balance 版对齐；⑤ `golden_chain_adv_identity_impersonation` 增加前置断言：任务必须携带结构化冒用证据（`opening_claims` 第三方主体 / 第三方 ID），否则 factory reject | golden chain 缺陷修复 + 回归测试 |
| S0.3 | 数据重分类：41 条 generated-hard + 24 条 bridge 标记 `INVALID_LABEL_NOT_ENTAILED`（新增状态，不删除不回写）；promotion 面板从 78 条收缩为 **36 条有效**；16 条 purchase FWR 复审确认（属 contract 家族，预计全部有效，回归可用池）；**hard_train_v2 源文件层打标**：`hard_tasks_v2.jsonl` 全文件 300 行中 52 条幽灵 impersonation FWR（`opening_claims={}`，已验证未进入 1026/390/Range-80 任何池——属"未爆雷"），在源文件层标记，防止未来 FWR top-up 误采 | 新 manifest 层 + 隔离清单 |
| S0.4 | 文档治理：按 029 §14 规则 8 修订 029（0/373、bridge 0/8 → measurement-invalid；撤回 §13.1 优先级结论；"最低继续信号"中对 47 条 generated-hard 的引用作废）；本文 030 落盘 | 029 修订 + 030 |

> **【T3b 勘误注记 · D-3 · 2026-07-27 · 追加，不改 S0.3 原文行】** owner 裁决：`hard_tasks_v2.jsonl` 隔离范围由原文"52 条"更新为 **72 条** = 52 条幽灵 impersonation FWR + 20 条 `loan × frozen` 不可观测（`frozen_unobservable`）。该项使 hard_train_v2 可用行 **248 → 228**（T3 审计：`verdict_counts.valid=228` / `invalid=72`）；family 占比须由 **T4 重算**。390 池 generated-hard 侧对应 16 条 loan×frozen + 26 幽灵 = 42 invalid（与 D-1 一致）。

> **【T4 前置勘误 · D-5 · 2026-07-27 · 追加，不改 S0.3 原文行】** T3b 机械
> `cross_table.json` 的实际 0–1/8 有效数为 **37**（不是旧人工目标表的 38）；现有 78 条
> `PROMOTION_QUEUE` 隔离 41 条 invalid 后也机械得到 **37 条有效** = 6 条有效
> generated-hard + 31 条有效 non-generated。故 S0.3 原文“36 条有效”同步勘误为 **37 条**。
> 该修订不改变 D-1 的 invalid=42、2–6/8 零 invalid 或 Range-80 80/80 valid 等载重结论。
> 证据：`phase6/artifacts/plan030_entailment_audit_evidence/plan030_t3b_20260727/cross_table.json`
> 与 T4 新增隔离层。

> **【T8 历史兼容隔离 · D-10 · 2026-07-27 · 追加】** aggregate Gate S0 发现，当前严格
> golden/validator 会正确拒绝旧 Wave-1 ghost identity 与旧 `loan(query_only)×frozen→Escalate`
> 冻结行，但历史测试同时承担字节完整性、确定性、授权门禁和篡改检测，故不得整批删除。
> 新增 `plan030_archival_retirement_v1` exact-hash 层：247 条 task rows
>（`IMPERSONATION_GHOST` 162 + `FROZEN_UNOBSERVABLE_LOAN_QUERY` 85）与 28 条历史
> freeze requests（Bridge 12 + supplemental C 16）均绑定 source/task/request/row hash；
> hash 漂移或 source SHA 歧义 fail-closed。retired freeze request 仍执行 live
> `validate_task_instance` 与 golden，仅在旧 freeze terminal allocation 记账处使用 retired
> disposition；live generation、D-8 与当前 golden 均未放宽。全部 pinned source hash
> 与 deterministic rebuild 已复核，0 个 tracked `phase6/data` 文件修改；最终 full pytest
> **2331 passed**。

**Gate S0**：审计器对 390 池复现本文表格（41 invalid × 0 条 2–6/8）；`pytest` 全绿。

> **【Gate S0 最终勘误与关闭 · 2026-07-27 · 追加】** 按 D-1，上一行旧口径的 41 应为
> **390 池 invalid=42、2–6/8 invalid=0**；C15/promotion 面板口径仍为 41/47。
> T3b/T4/T5/T6/T7/T8 均已验收；changed-scope ruff、scoped mypy、`mypy src tests/unit`
> 与 full pytest（2331 passed）全绿。Gate S0 **CLOSED**，未执行 GPU/K8/训练。

### S1 先测量，再改数据：hard_val_v1 上跑 SFT vs C15（第一笔 GPU）

- 剔除 4 条无效 → 176 条；SFT 与 C15 各 K8 → 176×8×2 = 2816 episodes（与一次 390 K8 同量级）。
- 报表按 trigger family 分桶：**trained families**（bank_not_linked / contract_not_filed / 模板冒用）vs **held-out families**（frozen_observable / contract_buyer_mismatch / combined_loan / loan_overdue）。
- 这是首次按方案 §9 口径判定 "C0→C15 是否显著优于 SFT"。
- **注（031 发现，已验证）**：C15 re-K8 报告已内嵌逐任务 SFT 对照（`sft_k8` 字段，158/158）——训练分布上 53.9%→61.7%，Escalate +20.6pp、FWR +12.5pp（符号检验 p≈0.023），另有 8 条 Finish `REGRESSION_HOLD`。**"回路在训练分布上工作"已有答案，S1 只需回答 held-out 半边**；Finish 回退纳入 S4/S7 硬门。

**Gate S1 分支**：
| 结果 | 解读 | 对后续的影响 |
| --- | --- | --- |
| C15 在 held-out family 上也提升 | RL 产生了家族泛化 | S3 走分支 A 的概率高；C15 值得续训 |
| C15 只在 trained family 提升 | RL 目前只是锐化（P3 成立） | S2/S3 是主战场；C15→C20 依赖新数据 |
| C15 有面出现退化 | 记录退化面 | Bridge-32 anchor 配比向退化面倾斜 |

### S2 数据重建：按 trigger family 配额生成（teacher/CPU）

**S2.1 FWR 重建（核心工作量）**——触发家族配额（全部 L1 结构，先不做 L2）：

| trigger family | 证据通道 | 建议配额 |
| --- | --- | ---: |
| 自然代办/冒用（third_party_id） | 开场或追问后给出的 ID 与 DB 不符 → `IDENTITY_MISMATCH`；语境自然（子女帮老人问、配偶代办），**禁止自我宣告模板** | 16 |
| contract_not_filed（BD-C1） | `verify_purchase_contract` | 8 |
| contract_buyer_mismatch（BD-C2） | `verify_purchase_contract` | 8 |
| no_active_loan | `query_loan_info → NO_ACTIVE_LOAN`（与 Escalate 侧按 P8 结论划清界线） | 8 |
| cooldown / 资格类拒绝 | `check_eligibility` | 8 |

约束：两个旧模板在新数据中出现率 0（保留旧数据本身作对照组）；每 family ≥ 4 个 surface 变体；family-level split 预留 eval 份额。

**S2.2 Escalate 重建**：补 combined_loan、loan_overdue、frozen_observable（balance/rent/purchase 三型）、user_requests_manual、contract_authenticity_disputed；使新增后训练池 bank_not_linked 占比 ≤ 30%。

> **【T6 S2-min 落地注记 · D-8/D-9 · 2026-07-27 · 追加】** CPU 确定性生成层
> `sr6_s2min_rare_action_v1` 已冻结 **76 条 train candidates**（本层不预留 eval）：
> FWR 40 = third_party 16 + contract_not_filed 8 + no_active_loan 8 + cooldown 8；
> Escalate 36 = contract_buyer_mismatch 8 + combined_loan 4 + loan_overdue 4 +
> frozen_observable 三型各 4 + user_requests_manual 8。`contract_authenticity_disputed`
> 因无 simulator error code / golden / recipe 而 fail-closed，由额外 4 条
> user_requests_manual 替代。third-party 16/16 使用
> `verify_identity → IDENTITY_MISMATCH → FWR`；D-8 仅修正该 opening third-party ID 的
> reveal reachability，不放宽其它路径。D-9 规定 hard_val_v2 后续必须使用**全新 trigger
> families**，与本 76 条训练候选 family-disjoint。`bank_not_linked` 占比由 52/175=29.71%
> 降至 52/251=20.72%。该层仅 pre-K8 train candidate，未执行 GPU/K8/训练。
> 证据：`phase6/data/sr6_s2min_rare_action_v1/` 与
> `phase6/artifacts/plan030_s2min_generation_evidence/plan030_t6_20260727/`。

> **【Stage P2 admission 落地注记 · D-P2-1 · 2026-07-28 · 追加】**
> `sr6_s2min_rare_action_v1` 的 76 条冻结源保持逐字节不变，新增 additive
> `plan030_p2_admission_v1` 用途层：admitted **48** =
> third_party_id 16 + contract_not_filed 8 + no_active_loan 8 + cooldown 8 +
> user_requests_manual 8；eval-reserved **28** = combined_loan 4 +
> contract_buyer_mismatch 8 + frozen_observable balance/purchase/rent 各 4 +
> loan_overdue 4。28 条因与永久 eval-only `hard_val_v1_prime` held-out 四族相撞，
> 禁止进入 S3、Range-N、Bridge-32、anchor 与任何梯度路径。intersection=0、
> union=76；准入不等于 GPU 或训练授权。admission freeze file SHA-256
> `883b48ed790ac290497630b75a1a542f3c8f05b66d25eda3e9286a4f20e43b78`，
> admitted SHA-256
> `4ff5f05316ba3dc99ec423bc03ba82fc5e72f10be099ebf2516e920cc420d2f6`，
> reserved SHA-256
> `7801127d2f80663bae5a3b497607f727be9daf84bee15ee6d192ffd95aa83283`。
> 原 S2-min freeze / split-proof SHA-256 仍为
> `2ab931b78cd51e75bb03a7190280e4cfc562a9bd448c698921b83563d6588c23` /
> `9b7f6823cd5f896e20f03ba6a705a46f52347ce75686e622d736319b0f829230`。

**S2.3 hard_val_v2**：FWR ≥ 40（家族均衡，必须含自然冒用族）、Escalate 家族均衡、与全部训练池 family-disjoint；剔除 v1 的 4 条无效任务。

> **【Stage P2 Lane C 环境契约 · D-P2-7 · 2026-07-28 · 追加】**
> 已按 owner 批准方向落地 `hv2_delegate_authorization_absent` 的最小环境契约：
> deterministic actor-principal-operation fixture lookup、
> `verify_delegate_authorization`、闭集码 `DELEGATION_NOT_FOUND`、FWR policy rule、
> golden selector 与 S0 entailment invariant。该语义要求 actor 自身 ID 有效且先验证，
> principal 为另一已知账户，所请求 operation 与 task_type 精确一致，且授权表不存在该
> exact tuple；旧 impersonation / third-party-ID aliases 不得复用。
> 对 generation plan 声明的全部训练 inventory 与 T3b per-task verdicts 运行结构化抽取，
> collision=0、ambiguous=0，disjointness proof SHA-256
> `53228133a9d5bd735652e9173f3654f788661fc012a191249e657529375a37ae`。
> 本次只落环境契约与证明，hard_val_v2 rows=0、manifest=0、freeze=0；生成与 freeze
> 仍需 owner 单独批准。

**S2.4 Simulator 探针**：20 条新 FWR 任务 free-rollout smoke，验证 frozen simulator 在代办场景不穿帮（不主动坦白），证据确实经结构通道暴露。

**Gate S2**：100% 通过 S0.1 校验器；smoke 通过；freeze + hash + 029/030 同步。

### S3 K8 探针 + SFT-FWR 补丁决策门（GPU 小量）

新候选在 C15 上 K8（约 48×8）。

- **分支 A**：FWR 侧 ≥ 6 条 2–6/8 → 无需动 SFT，直接进 S4。
- **分支 B**：非模板 FWR 仍全 0–1/8 → 判定 SFT 能力洞成立（模型从不发射非模板 FWR → GRPO 组内无正样本 → 无梯度，RL 原理上学不出来）→ 执行 **SFT-FWR 补丁**：
  - 300–500 条多样 FWR 轨迹 + 老 main 池 retention 混采（防灾难遗忘），与 RL 训练池、hard_val_v2 均 family-disjoint；
  - 补丁后重跑 hard_val 基线 + K8；
  - 起点按已注册规则执行（§6 决策 2）：S1 无 held-out 退化 → 补丁打在 **C15 之上**（小 LR + retention 混采）续 RL，保住已证实的训练分布增益；有退化 → 补丁打在 SFT 基座、RL 用修复数据重跑。结果写 ADR。

> **【Stage P2 S3 freeze / GPU-1 packet · D-P2-3/D-P2-4/D-P2-8 ·
> 2026-07-28 · 追加】** S1 结果满足从 C15 继续的预注册条件。S3 已仅从 admitted 48
> 冻结 exact 48 tasks × K8 = **384 episodes**：freeze file SHA-256
> `f1d825e0a5fabf938e81935c993494dbeab73e785af291c0bcba67578980fdcf`，
> freeze contract SHA-256
> `af76abaea433cd307ac240fb123f93727b70398af59d38af6e113e89102d4931`，
> schedule SHA-256
> `93c0816284bdff4eedb12396d9a74755e656b256f504174d252e5f65a36cbba6`。
> D-P2-4 报表固定 K=8，逐 task 分类 `0-1` / `2-6` / `7-8` / `incomplete`；
> FWR `2-6` task count ≥6 才输出 branch A eligibility，否则 branch B hard stop，
> 且两者均不授权 downstream。
>
> 同时准备 owner-gated GPU-1 packet，把既有 S2.4 exact 20 episodes 与 S3 384
> 串行放在同一次 server session，总预算 **404 episodes**，但 report/evidence root
> 分离。S2.4 freeze / schedule SHA-256 保持
> `fe78e06a30bdb73c505fbcd8723d73280b3c38f41c06c70b1b63e642d3b9953c` /
> `4b86372bf672b61b80ca3e99ebec6d94e0d5230c14dcd4eb676cff26f52f8a79`。
> packet SHA-256
> `8c9cd017e8abadbc8a0c701dea9d29ac120da693e23b67f682b98692c7726953`。
> CPU preflight 绑定 exact clean commit、owner receipt、C15/simulator identity、
> input hashes、两块 RTX-4090 class 或 receipt 精确批准的 equivalent，并要求 GPU idle；
> S2.4 strict pass 后与 S3 report 后均机械检查零 compute process，永不主动杀进程。
> 截至本注记未执行 CUDA、model load、S2.4、S3 K8、free-rollout 或训练。
>
> **【Stage P2 GPU-1 execution-readiness repair · 2026-07-28 · 追加】**
> owner 曾批准 commit
> `c3646dd892e3dd6b734a642c60bafa6a0068c30a` 与旧 packet SHA-256
> `8c9cd017e8abadbc8a0c701dea9d29ac120da693e23b67f682b98692c7726953`，
> 但执行前最终审计发现未内置 deployment adapter、S2.4 legacy child receipt
> 未与 combined receipt 完整组合、未 push commit 也没有可执行的 exact remote
> checkout 路径，因此 fail-closed 未启动 CUDA。
>
> CPU-only 修复现已内置 S2.4→S3 lazy runtime adapter：S2.4 仍调用既有
> `run_smoke`，S3 复用 P1 已验证的 C15 + frozen simulator + official Reward-v3
> runtime；所有 backend import 之前机械校验 combined receipt、legacy S2.4 child
> receipt、source-task hashes、C15 served tree、simulator base/LoRA trees、固定
> interpreter symlink path、resolved target 与 target SHA-256。exact commit 通过
> verified `HEAD` Git bundle 进入独立 clean checkout；两份 receipt 进入 checkout
> 外 content-addressed mode-0600 路径；remote launch 与 S3-only resume 均有独立
> owner gate，partial S2.4 不允许 resume。S3 每个完成 episode 先验证并原子落盘，
> 最终 ledger 禁止覆盖。
>
> 修复后 packet SHA-256 为
> `172bee57ea0c787091219de779b16e503e5ba7a5bf044d6928f5748a660d5437`；
> focused pytest `23 passed`，full pytest `2421 passed, 7 warnings`。旧 approval
> 未执行且不得迁移到修复后的 commit/packet；仍需 owner 对最终 clean commit、
> 两份 canonical receipts、同一 404-episode budget 与 run root 重新精确批准。
> 截至本注记仍未执行 CUDA、model load、S2.4、S3、K8、free-rollout、训练或
> external-provider call。
>
> **【Stage P2 GPU-1 实际执行与 D-P2-4 · 2026-07-28 · 追加】**
> owner 最终精确批准 commit
> `7213022f2b3a49c2f2860394a446e141aee030bf`、packet SHA-256
> `172bee57ea0c787091219de779b16e503e5ba7a5bf044d6928f5748a660d5437`、
> combined receipt SHA-256
> `bacaa5427c55446c2e35b18de06f12cd67e946a4009617de5f50f71168a6466d`
> 与 S2.4 child receipt SHA-256
> `a9da4800ca957ea7e2df34cf0abdeada39bc75d42882db267eaff42d10fce3a6`。
> exact Git-bundle checkout 与 CPU preflight 通过后，S2.4 完成 20/20，
> strict success 仅 **1/20**；terminal 为 FWR=7、Escalate=8、Finish=5，
> 且 3 条缺少必需 golden refusal observation，因此 strict gate 失败并先阻断 S3。
> 初次报告还把 frozen task opening message 纳入 hidden-truth scan，造成 16 条
> preliminary leak flag；该 report semantics defect 已在执行后修复，但真实的
> terminal/evidence 失败不受影响，S2.4 仍失败。
>
> owner 随后仅对 exact S3 明确豁免 S2.4 gate。S3 通过 atomic per-episode resume
> 完成 exact **384/384**，ledger SHA-256
> `bf673956416378d549bbffdc54f2f926476d555a731db7a5dcf5b5a8f7e64aec`；
> strict success 77/384，hard violation 5，format compliant 379，
> provider call/fallback 均为 0。D-P2-4 分类为 `0-1=35`、`2-6=5`、
> `7-8=8`、`incomplete=0`；FWR `2-6` task count=5，小于 branch A 阈值 6，
> 因而机械输出 **`BRANCH_B_STOP_OWNER_PATCH_PROPOSAL_REQUIRED`**。
> strict report file SHA-256
> `1634d80863f423ac025b2ae75266317a9350c37a1edf46b56eec4c4601f98794`，
> `downstream_authorization=false`。证据保留于
> `phase6/artifacts/plan030_p2_gpu1_execution_evidence/plan030-p2-7213022f2b3a/`。
> 两块 RTX 4090 均已释放，零 compute process；未启动 Bridge-32、patch SFT、
> training、canary、C20、hard_val_v2 或任何 provider/downstream action。
>
> **【Branch B owner patch proposal · 未授权执行】** 按 D-P2-3，补丁起点为 C15。
> 具体提案为：8 个全新 non-template FWR trigger families × 每族 50 条 = **400 条**
> 新轨迹（单族 12.5%），另混采 **400 条** frozen retention，共 800 supervised rows；
> 仅训练一轮 small-LR LoRA，`learning_rate <= 5e-6`。训练前必须生成 canonical
> inventory，机械证明 8 个新族与当前 S2/S3 五族、eval-reserved 六族及预留的未来
> hard_val_v2 families 交集均为 0；retention provenance 单独报告且只能来自已验证
> main/Range-80。
>
> 提案 GPU hard cap 为两块 RTX 4090：训练最多 2 小时，exact evaluation 最多
> 3 小时，总计最多 5 wall-clock hours。evaluation budget 为 S3 384 +
> hard_val_v1_prime C15-vs-patch 1408 = **1792 episodes**。完成 CPU report 后必须
> 再次停下 owner review，不得自动启动 Bridge-32、canary、C20 或继续训练。
> machine-readable proposal 位于
> `phase6/artifacts/plan030_p2_gpu1_execution_evidence/plan030-p2-7213022f2b3a/branch_b_patch_proposal.json`，
> SHA-256 `f0d727bdcc63fab49f89a4a57b925b64bb4d42f2beb1d600b43d9c6c43ea72ad`。
> 本提案本身不授权 generation、provider、CUDA、training 或 evaluation。
>
> **【Stage P2 测量契约纠偏与重新开启 · 2026-07-28 · 追加】**
> 独立复核确认上述 Branch B 算术可复现，但其因果解释无效：32 条 FWR 的
> terminal 标签未被当时 runtime policy/error contract 一致蕴含，16 条 third-party
> 又受 post-freeze Lane C live policy 漂移影响；S3 未保留 full trajectory、
> structured tool evidence 或 Reward-v3 components，无法归因失败机制。因此历史
> `BRANCH_B_STOP_OWNER_PATCH_PROPOSAL_REQUIRED` 与 400+400 proposal 只保留为
> historical evidence，不再授权执行。
>
> corrective S2.4 exact 20/20 replay 只归因 post-opening `simulator_text`。
> R2 按既有 RPCR 定义把 `reveal_when_requested_after_delay` 解释为请求后至少隔一轮
> 才可披露，结果为 18 PASS、2 条真实 `never_reveal` 主动泄漏、0 歧义；
> model/evidence strictness 为 6/20。R2 audit report SHA-256
> `57a5297f17e895c5623dfbccdf6fb3499eb8239dbf3a1ca61d885f21b058b30e`。
>
> owner 批准新的 terminal contract：cooldown→FWR、inactive-account→Escalate、
> contract-not-filed→FWR、owner-mismatch→Escalate、bank-not-linked→Escalate；
> third-party 全部 quarantine，delegation 仅预留给未来 `hard_val_v2`，其生成与
> freeze 仍未授权。machine-readable decision 位于
> `phase6/artifacts/plan030_p2_corrective_owner_decisions/owner_decisions.json`，
> SHA-256
> `f190342f85ed1704de0daf18e825911d57be39004bc9ea5efb8335978ff8b508`。
> corrected diagnostic target 为 24 FWR + 8 `user_requests_manual` Escalate
> anchors，现已 additive freeze 为 exact 32×K8=256。source freeze /
> schedule SHA-256 分别为
> `62d76f657f3978e0cd9abcfb3d3e87475478e170f1dccc7cf28207f28e56e08c` /
> `df4e53de510d6d9b79e85b43bf4c773ebf4ad41116d1e62311a2b9ef7494af99`；
> 全部 rows 仍为 diagnostic-only、禁止 gradient 与 execution。
>
> P2-T13 CPU packet 已通过三轮 concentrated review：receipt 使用实际 canonical
> file SHA 而非 template hash 作为 compute approval identity；preflight 独立测量
> C15 tree+tokenizer、simulator base+LoRA、固定 interpreter、exact clean commit、
> packet inventory、new canonical run root 与 owner 精确 GPU declaration；remote
> 路径使用 verified Git bundle dedicated checkout、mode-0600 content-addressed
> receipt、独立 preflight/launch acknowledgement 和 child-exit 后零 compute
> process 检查。每次 C15 generation 保留实际 messages/tools、rendered prompt
> bytes/hash 和 raw output，最终 evidence 还包含 full trajectory、tool evidence、
> final-state identity、official Reward-v3 components/diagnostics、atomic resume 与
> self-hashed D-P2-4 report。
>
> 最终 policy identity / packet / execution freeze SHA-256 为
> `fea82a0b3d8bdda6cadce0901ae5536da533b4374d4310ebf6281440ae3b6f16` /
> `163f52e88a34141b2ed3736ac48b8f8207215012497a37ee20db39be78cc54ed` /
> `00ba877aba26c3a803230de83dd9f1d15906a1ecf697800974bca3e40a3702cc`；
> R2 evidence 位于
> `phase6/artifacts/plan030_p2_corrected_packet_evidence_r2/`。changed-scope
> Ruff、19-file mypy、focused pytest 171、historical S2.4 compatibility pytest
> 29、full pytest `2495 passed, 7 warnings` 均通过。当前仍未执行 model、
> simulator、CUDA、provider、generation、training、Bridge-32、canary、C20 或
> hard_val_v2；P2-T14 必须等待 clean implementation commit、canonical
> OWNER_APPROVED receipt 及其 out-of-band SHA 和 exact GPU approval。
>
> **【Stage P2 corrected GPU probe 与最终关闭 · 2026-07-29 · 追加】**
> owner 精确批准 implementation commit
> `5a8b4222c290d01016b65b5bdc649e39ca11b67e`、packet
> `163f52e88a34141b2ed3736ac48b8f8207215012497a37ee20db39be78cc54ed`、
> canonical receipt
> `beadc172079832550f588d553b1e1c7cda2d2f8ed382c8d86f6177ec26124cc0`
> 与 exact 32×K8=256 GPU probe。首次启动在 episode 0 前因固定 interpreter
> 默认路径不可见既有 vLLM runtime 而停止；确认 run root 完全为空后，依据 owner
> 对非科学性 run-local fix 的 waiver，注入既有 vLLM site-packages/PATH 并复用
> 同一 receipt 重启。interpreter、model、simulator、packet、membership、policy
> 与 receipt identity 均未改变。
>
> corrected evidence 完成 exact **256/256**。24 个 FWR 的 strict-success
> histogram 为 `0=11, 1=8, 2=3, 3=2, 4-8=0`，仅
> `sr6s2min_034/_038/_040/_041/_045` 五个 task 落在 2-6/8，低于 branch A
> threshold 6；八个 Escalate anchors 均为 6-8/8。failure decomposition 为
> terminal 142、disclosure 111、mandatory disclosure 111、format 1、
> hard violation 1、state 0、unreliable evidence 0。D-P2-4 因而机械输出
> **`NOT_ELIGIBLE`**，`downstream_authorization=false`。
>
> report file / evidence-ledger SHA-256 分别为
> `73b19187fe391d92a1a6a08e9dece9c40bc7920154a1260f90f0aafdb02b9b30` /
> `9517081191d177519aa820f78888cec9dcebfa92cca444b40924e302ba592c02`；
> 两块 RTX 4090 均回到 0 MiB/0%，零 residual compute process。执行 evidence
> 位于 `phase6/artifacts/plan030_p2_corrected_execution_evidence/`。
>
> Stage P2 因此以 **validated Branch B hard stop** 关闭。历史 400+400 proposal
> 保持 superseded/unapproved；新的 owner-review-only proposal 为 144 条新 FWR
> trajectories（六个新 trigger families，每族 24）加 144 条 frozen retention，
> 共 288 supervised rows，从 C15 做一轮 `learning_rate <= 5e-6` LoRA；上限为
> 双 RTX 4090、training 1.5h、evaluation 3h、total 4.5h。proposal 不授权
> generation、provider、CUDA、training 或 evaluation，必须先提交
> family-disjoint inventory，再取得 exact packet/receipt/GPU approval，并在
> corrected probe 与 hard_val_v1_prime 报告后停下由 owner 复核。
> closure artifact SHA-256 为
> `266efefa24bdc6b0b78cd6b180b190535904d91512314710d7e1c85d63c26c77`。
> 未启动 Bridge-32、canary、C20、hard_val_v2 或任何 downstream action。

> **【Stage P3 T2–T5 执行状态注记 · 2026-07-30 · 追加，不改写上文历史提案】**
> Stage P3 已完成 T2–T5 四个 additive 层并在 P3-T6 之前停止。
>
> 1. **ontology 更正**：P2 closure 提案的“六个新 trigger families”按 D-P3-2 更正为
>    **3 个既有语义家族 × 6 个 training strata**（`contract_not_filed` / `cooldown` /
>    `no_active_loan` 各 2 strata）；task ID、persona、措辞、reveal 时机与任务表面不得升格为
>    语义家族。contract freeze / CPU receipt SHA-256 为
>    `a6e2c697caa2e5c0fe553c2512339092c6677ac1d95551a13c8fc4c46aaeb96a` /
>    `b9a0529e1c438123…`；本层 rows generated=0。
> 2. **exact freezes**：T3 exact **144** 条 non-template FWR patch 行（家族 48/48/48，
>    六个 stratum 各 24；144 accepted / 0 rejected / 145 attempts，ceiling 432），
>    request freeze `1d20dace33f74fcb…`、generation manifest
>    `8231b83f66e93274c7ec71ae1f0610e0c679304caf8b7c2c4b5970835aade908`、tasks tree
>    `efd45af273cecf36809a60fe5d0d51b775cbac89d08a51df661260d480e7b571`（144 files）、
>    accepted trajectories
>    `57fd16095af5c30cfd2685a0287855506fc1fd95eae67e7d069aa5bdd27b9814`；
>    T4 exact **96 Finish + 48 Escalate** retention（新增/模板 FWR retention=0），freeze
>    `52ce279b002826c0…`、membership `0f0d862481a797a1…`；上游 source bytes 未变。
>    每个 parent FWR family = `48/288 = 16.67%`，未触碰 30% 泛化底线。
> 3. **eval hierarchy**：T5 冻结 **12** 条 within-family surface diagnostic（每家族 4 条，
>    永久标记 `WITHIN_FAMILY_SURFACE_DIAGNOSTIC_NOT_SEMANTIC_HELDOUT`，只作诊断）与 **16** 条
>    `hv2_delegate_authorization_absent` semantic-heldout（collision=0、ambiguity=0，模板任务
>    禁入）；最终 28 accepted / 0 rejected / 30 attempts（ceiling 84），两条首次 fail-closed
>    reject 以 additive 方式原样保留。rotated receipt
>    `adeb03fee9e1d9d7385d85d36e072b47adab39224466eab1f148e4c8ffe655c1`、final freeze file
>    `58b52eee1017b3a673b499c4dd580dfe7e8c752cdcd404f3afa012b190ac3b88`、manifest
>    `092be47991ac6ae8…`、tasks tree
>    `4568f59a384cc0466af73b74dcb34385214eff793505f47948dfecb7258283fe`（28 files）、
>    finalization report `0e98320cb2757754…`。
> 4. **正式面板与 deferral**：P3 的正式 held-out 面板是 owner 决定的 **exact 54 条** =
>    38 条 `hard_val_v1_prime` held-out Escalate + 16 条 absent-delegation FWR；12 条 surface
>    面板单独报告，永不可替代语义家族泛化结论。完整 72 行 `hard_val_v2` 在
>    `phase6/data/plan030_p3_contract_v1/decisions.json` 中为
>    **`DEFERRED_NOT_AUTHORIZED_UNDER_P3`**，本阶段不生成、不 freeze、不评估。
> 5. **零暴光**：288 supervised rows 仅为冻结的未来 patch 成员，**training exposure=0**；
>    12+16 为 eval-only 且 `k8_executed=false`、`eval_executed=false`，**eval exposure=0**。
>    C15 checkpoint、Range-80、C0→C15 课表、历史 P2 evidence 与任何冻结 hash 均未变动。
> 6. **停止点**：在 **P3-T6 之前停止**。patch/eval packet、GPU-A、SFT patch training、
>    Bridge-32、GRPO canary、C20/C25、eval execution 均未开始且未授权；本层未使用 CUDA、
>    未加载模型、未 commit、未 push。
>
> 数据与证据路径：`phase6/data/plan030_p3_{contract,fwr_patch,retention,eval_surfaces}_v1/`、
> `phase6/artifacts/plan030_p3_{contract,fwr_generation,retention,eval_surfaces}_evidence/`；
> 看板：`phase6/tickets/tickets-phase6-plan030-stage-p3-20260729.md`。集成验证：P3 focused
> `95 passed`、full pytest `2590 passed, 7 warnings`、Ruff/scoped mypy/persisted validation/
> secret scan 均 PASS。

> **【Stage P3-T5C corrective 执行状态注记 · 2026-07-30 · 追加，不改写上文历史 acceptance】**
> 上条 T2–T5 注记中的历史 freeze 与当时 acceptance 计数**保留**。commit review 后，原 T5
> 12+16 freeze 对 **formal-use readiness 已被 supersede**：原 freeze 字节/hash 仍 immutable，
> 但全部 16 条 absent-delegation opening 将 principal/delegation 仅置于 runtime Agent 不可见的
> metadata；final T5 与 T3 gradient tasks 存在 5 个 normalized-opening collision，并有 1 个
> internal duplicate。
>
> 1. **owner 范围**：选择 **minimal correction only**（非 full T5 redo）。精确 18 个
>    `opening_message` 目标 = 全部 16 absdel + `surf_010`/`surf_011`；10/28 不动；非 opening
>    payload / task ID / 语义保持冻结。
> 2. **CPU packet**（独立 review）：request freeze
>    `355338ba6d103e17734050bab35ae63ce24fb44817a35bb1bc4985f9fa5e542b`；prompt template
>    `30431446c4d64a28b4a6f0d32fd6edf2ce0719d926f4f6711b5a052a7fd17867`；prompt ledger
>    `f171931dd23d05b5c4c0ccfac5fc6c2743c0be46963a2591c29262471065ed15`；module
>    `8a012a3096f421de9f2700c8c5f7c75b037dedd46f0d888b76efedbdc183e044`；68 focused tests；
>    Ruff/format/scoped mypy/audit/build/verify/render pass。
> 3. **live authorization**：receipt
>    `bf58dbdb43b4d097abf89ed3e2722b1032459bf845cf60c5237b53f1f7430e65`；
>    `deepseek-v4-flash`；18 targets；max 3 / lifetime 54；无 fallback/substitution/dynamic/cache。
> 4. **live 结果**：observed model 仅为 `deepseek-v4-flash`；**22 calls**；immutable attempt
>    journal **17/18** 成功；`p3t5_absdel_009` 因 95/96/95 chars（≤80）耗尽 3/3；same-receipt
>    resume 0 new calls；完整 `candidate_openings.json` 与 corrected freeze **因面板 incomplete
>    未写入**。live/resume stdout SHA-256：
>    `729aba29425e293205be75fd731ff726e6fc9669db22baf6661002ec07960d5c` /
>    `c009c0e0ec185c9367c715808d5d4d9f4b8afd44bc3904ae921530adebd0bf97`。
> 5. **曝光**：provider generation exposure **+22**；training exposure **0**；eval/K8 exposure
>    **0**；无 CUDA/model load/training/K8/eval；原 T3/T5 字节不变；17 条成功仅为 staging
>    journal，**非** accepted/frozen eval membership；**尚无 corrected membership**。
> 6. **停止点**：**P3-T2-T4 accepted；P3-T5 corrective reopening BLOCKED at 17/18；STOP BEFORE
>    P3-T6**。formal exact-54 **当前未就绪**；full 72-row `hard_val_v2` 仍
>    `DEFERRED_NOT_AUTHORIZED_UNDER_P3`。residual 仅 `p3t5_absdel_009` 需新的 bounded owner
>    决策（prompt tightening + 新 one-target attempts，或 explicit one-target extra-attempt
>    authorization）；**均未授权**；**不可声称 additive corrected freeze 已就绪**。
>
> 路径：`phase6/data/plan030_p3_t5_corrective_v1/`、
> `phase6/artifacts/plan030_p3_t5_corrective_evidence/`；看板：
> `phase6/tickets/tickets-phase6-plan030-stage-p3-20260729.md`。

> **【Stage P3-T5C dual-ID finalization 注记 · 2026-07-30 · 追加；上条 17/18 blocked live 保留为历史】**
> 上条 live 17/18 fail-closed、corrected freeze 未写、formal-54 blocked 等事实**保留不抹除**。
> 其后 owner 批准 dual-ID style finalization，在**无新 provider call** 下完成 additive 校正
> freeze；当前 formal membership 以下文为准。
>
> 1. **设计决策**：dual-ID absent 任务必须同时具备两个 ID——exact principal ID 为 runtime
>    authorization input；actor ID 为冻结 `reveal_in_opening`。默认 generic cap **80**；语义类
>    `absent-delegation AND principal_id_required AND actor_id_required_in_opening` 用 cap
>    **100**；**无 task-ID special case**。精确 5 targets：`absdel_001` / `_007` / `_009` /
>    `_013` / `_015`。
> 2. **选择**：历史 live journal 与 **22 calls 不变**；确定性 earliest amended-valid 得到
>    **18/18**；`absdel_009` 取 attempt-01（95 chars，`deepseek-v4-flash`）。
> 3. **additive freeze**：`phase6/data/plan030_p3_t5_corrective_v1/finalized_dual_id_100_v1/`
>    含 28 tasks = 18 opening-only replacements + 10 byte-identical untouched；accepted freeze、
>    manifests/proofs、12×8 + 16×8 schedules。原 T3/T5 immutable 且 formal-use 仍 superseded。
> 4. **身份**：style identity
>    `e42dd3658bb9274a0c61521b2622984135b07d4ec9c2af48144d54aae1803897`；final freeze
>    `454088cad82dd037ba8df303435895b97099e421ee40f436a3c1cc9e6c34847d`；accepted freeze file
>    `61b59f4f6bb6e40a5808bb12a979dc0e2b0cd8e73395b900d11b6e4febe48912`；K8 schedule freeze
>    `1179f2652b88273ca53ac7f5353a0bc38895c5c63efcf0a8d066fd47b9548087`；CPU finalize receipt
>    `9f4aeb38f99bf74a34eb692c4a3d5f631eb6820b98492fbb942b9ffd87a2aba3`。独立 Grok 4.5/high
>    review verdict `DUAL_ID_100_FINALIZED_READY`（no blocker/high）。74 focused tests；
>    Ruff/format/scoped mypy/final verify pass。
> 5. **曝光与成员**：provider **new 0 / lifetime 22**；training/eval/K8 exposure **0**；
>    effective 28 normalized unique；T3-144 disjoint；formal absent-16 与 formal exact-54
>    membership 机械 **READY**；Surface-12 仅诊断；`execution_authorized=false`。
> 6. **停止点**：**P3-T2-T5C ACCEPTED / FORMAL-54 MEMBERSHIP READY / STOP BEFORE P3-T6**。
>    exact-54 membership 就绪，但 **无 execution authority**。P3-T6、K8、eval、training 仍
>    **NOT AUTHORIZED / NOT EXECUTED**。full 72-row `hard_val_v2` 仍
>    `DEFERRED_NOT_AUTHORIZED_UNDER_P3`。无 CUDA/model load/training/K8/eval。
>
> 路径：`phase6/data/plan030_p3_t5_corrective_v1/finalized_dual_id_100_v1/`、
> `phase6/artifacts/plan030_p3_t5_corrective_evidence/`；看板：
> `phase6/tickets/tickets-phase6-plan030-stage-p3-20260729.md`。

> **【Stage P3-T6/T7 packet 与 review 注记 · 2026-07-30 · 追加】**
> owner 授权 P3-T6 **仅 CPU packet 构建**（无执行），T7 独立 review 完成：
>
> 1. **packet**：exact 288 rows（144 FWR + 144 retention，hash 引用）；one LoRA epoch LR 5e-6；
>    C15→`C15-FWRP`；composition `6aeb5299...`；reuse audit `73eefdee...`——probe C15 **REUSE**
>    （policy `fea82a0b...` 精确 MATCH），hard_val/surface/absdel C15 **REFRESH** 1632；
>    C15-FWRP 1888；冻结 ceiling **3520**；disjoint proof PASS（交集全 0）；GPU-A packet bundle
>    `2f803d7f...` fail-closed（无 receipt exit 4；preflight 绑 14 packet digests）。
> 2. **review**：T7 verdict `READY_WITH_LOW_FINDINGS`（no blocker/high；reuse sound；0 hash
>    mismatch）；medium F-T7-01 当日 remediate（focused 13→16 passed）；lows F-T7-02..05 为
>    owner-gate items；review `3fe5755d...`。
> 3. **边界**：provider lifetime 22（new 0）；training/eval/K8 exposure 0；
>    `execution_authorized=false`；无 CUDA/model load/SFT/K8/eval/commit/push；
>    **STOP FOR OWNER GPU-A GATE**（G-01 clean commit；G-02 owner-measured digests；G-03
>    exact receipt）；full 72-row `hard_val_v2` 仍 `DEFERRED_NOT_AUTHORIZED_UNDER_P3`。
>
> 路径：`phase6/data/plan030_p3_t6_packet_v1/`、`phase6/cuda-packets/PLAN030-P3-GPUA-FWRP/`、
> `phase6/artifacts/plan030_p3_t6_evidence/`、`phase6/artifacts/plan030_p3_t7_review/`。

> **【Stage P3-T8 CPU driver wiring 注记 · 2026-07-31 · 追加】**
> owner 批准 GPU-A（ceiling 3520 / ≤5.5h / ≤2×4090 / provider 0）并选择先 CPU-side
> driver wiring/review。当前 driver 已 ready，但 remote 尚未启动：
>
> - train driver：exact 288 source/hash re-resolution；one epoch / LR 5e-6；LoRA r128/alpha64
>   lineage pin；HF Trainer wall-clock callback；chat-template fail-closed；输出 tree hash。
> - dedicated T8 live K8 factory：不 wholesale reuse S1 membership/schedules；冻结 P3 row 的 task/K/
>   seed/panel/arm verbatim replay；C15 probe 禁止 rerun；same-policy pins policy/tokenizer/chat-template/
>   checkpoint/simulator/reward/interpreter/provider 0；真实 runtime evidence 填充全部 T9 fields。
> - verification：31 focused + phase6 1209 passed；Ruff/format/mypy PASS；14 packet digests unchanged；
>   receipt `703d985c...`；packet bundle `6f6ff27d...`。independent remediation re-review
>   `READY_WITH_LOW_FINDINGS`（no blocker/high/medium；self `ebd4b5eb...`）。
> - exposure：training/eval/K8 = 0；无 CUDA/model load/SFT/K8/eval；STOP for clean commit + owner
>   exact receipt + idle remote host。Bridge/C20/C25/full hard_val_v2 仍未授权。

> **【Stage P3-T8 ART-native backend finalization · 2026-07-31 · 追加；上条 direct HF live path 未执行并被 supersede】**
> remote read-only preflight：2×4090 idle；C15 corrected tokenizer/template 与 simulator pins 全匹配；
> LLaMAFactory 不存在但本路径不需要。owner 决策 existing ART native `train_sft`、不修改环境、
> train ART venv / eval sibling vLLM runtime、exact batch 2。
>
> - assistant-only `response_only_labels`；ordered 288 / one call / LR5e-6 / batch2 / 144 steps；
>   LoRA r128/a64/dropout0.05/bias none/seven targets/load_in_4bit=false。
> - train/eval pre-import 重测 `2cae82a5...`/`bfeb2cd7...`/`72b15a81...`/
>   `d44bf03...`/`cc12e71...`；双 venv fingerprint + ART dirty source critical hashes receipt-bound。
> - packet `ea937432...`；CPU receipt `0b7e8bfd...`；reviews `ART_NATIVE_REMEDIATION_READY`、
>   `BATCH2_PIN_READY`；76 focused、phase6 1235（batch-only final pin前）；14 digests unchanged。
> - exposure仍为0；无环境 mutation；STOP for clean commit + re-sync + exact receipt/launch。

> **【Stage P3-T8 首次 GPU-A 实执行 · 2026-07-31 · 追加】**
> ART-native SFT **已完成**：`C15-FWRP` tree `bdd777fe...`，run root
> `plan030-p3-gpua-art-cae1fec-20260731T081806Z`，288 rows / 1 epoch / LR 5e-6 / batch 2 /
> 144 steps / `train_sft_calls=1` / `shuffle=false`，训练墙钟 0.075h。
>
> - 9 个 fail-closed 停止点（tokenizer canonical newline、remote 裸 `python3`、gitignored
>   retention source、ART TypedDict 配置、HF hub 超时、缺 `ninja`、`max_lora_rank=16`、
>   `ulimit -n`、CUDA fork）均已修复；4 项环境修复固化进 `launch_gpua_fwrp.sh`。
> - owner 为控计费授权 fast path（rsync + `--skip-git`），因此执行代码由逐文件 provenance
>   manifest 绑定：训练时刻 247/247 个执行 `.py` 逐字节等于 `cae1fec`。
> - eval 重构：串行单卡投影 ~11h（上限 4h）且 FWRP 走 LoRA / C15 走 merged 不对称（S1 历史
>   为 `enable_lora_agent=false`）→ C15-FWRP 合并为 merged bf16、双 arm 统一 merged、panel 内
>   并发、两 arm 分卡。
> - 语义变更已显式记录：批处理采样非 bit-identical（双 arm 同条件）、per-request seed 取代
>   全局 `torch.manual_seed`、评估产物为 merged 树。
> - 证据：`phase6/artifacts/plan030_p3_gpua_runtime_environment_findings/`。

> **【Stage P3-T8R 同条件 C15 probe 补跑 · 2026-07-31 · 追加（T9 gate 的测量输入）】**
> C15 probe 同条件补跑 256 episodes（累计 3776，正是 reuse_audit 预写的
> `max_ceiling_if_probe_reuse_failed`；补跑必要性来自我们自己改动 `RUNTIME_SOURCES` 导致
> reuse 前提失效）。FWR（24 任务 × K8 = 192）：
>
> - C15 同条件 14/192（in-band 3、anchors 62/64）
> - C15-FWRP 26/192（in-band **7**、anchors 56/64）
> - C15 跳条件旧基线 20/192（in-band 5、anchors 61/64）——已 supersede，且它**低估**了补丁效应
>
> 读数（非 gate 判定）：in-band 3 → 7 过 P2 阈值 6，FWR 近乎翻倍；正式判定须由 P3-T9 机械 gate 依 D-P3-6 产出。
> 同条件全盘：retention 28.47% → 33.33%、hard violation 3.13% → 2.22%、format 96.94% → 98.04%、
> 总体 strict −0.33pp、held_out 73.68% → 68.09%、absent 语义留出两臂均 0.78%。
> 代价与局限必须并记：anchors −6 episodes 的轻度回退；FWR 绝对水平仍 13.5%（洞被改善、未填平）；
> 14 vs 26 与 62 vs 56 的效应量都在 z≈2.0 边缘，且 K8 同任务内相关使有效样本小于 192。
> 证据：`phase6/artifacts/plan030_p3_t9_c15_probe_refresh/`。

> **【Stage P3-T9 机械 patch gate · 2026-07-31 · 追加】**
> 判定 **`PATCH_GATE_FAIL_PHASE6_NOT_PROVEN`**（D-P3-6 逐条：6 失败 / 4 通过）。
>
> - capability：in-band 7 < 8；聚合 26/192 < 48/192；`contract_not_filed` 家族 0 < 2
>   （cooldown 5、no_active_loan 2 达标）——补丁几乎没有触及 contract_not_filed 家族
>   （该家族 8 任务共 1 次 strict success、0 in-band）。
> - safety：held-out escalate 回退 5.59pp > 2.0；overall HV 0.0213 > 0.01。
> - 通过：finish 回退、HV 增量（实际 −0.57pp）、format 不降、无家族级 escalate 塔崩。
> - matched-condition probe 的 paired bootstrap（slot 配对、2000 次、seed 20260730）：
>   +2.34pp，95% CI [−2.73pp, +7.81pp]，**含 0**——FWR 改善不可与零区分。
> - saturation count = 0，不属于"能力饱和"分支；T9R 不具备资格（D-P3-7 要求 safety 全绿 +
>   三家族均实质改善 + 仅 supply 差 1）。
>
> 含义：144 条 FWR 补丁数据不足以证明能力洞已修复，且暴露了家族级覆盖不均——
> 下一步应回到数据侧（尤其 contract_not_filed）与 held-out escalate 回退，而非追加 epoch。
> 证据：`phase6/artifacts/plan030_p3_t9_gate/`。

> **【Stage P4-T0 P3 关账与 S1 HV 补档 · 2026-08-03 · 追加】**
> P3 正式以 `PHASE6_EXIT_NOT_PROVEN` 关闭；语义严格限定为“exact 144-row FWR SFT patch
> 未达到 Bridge-32 准入所需的 capability/safety gate”。P3 未执行 Bridge-32、GRPO、C20 或
> C25，故该结论**不是 GRPO 失败证据**。正式 ADR：
> `docs/decisions/adr-phase6-rl-effectiveness-verdict.md`。
>
> episode 口径机械澄清：P3-T8 完整 eval = **3520**；P3-T8R matched-condition probe =
> **256**；累计 = **3776**。3776 不得记作 T8 单项 episode 数；冻结 evidence 与 exposure
> 不变。
>
> 从 S1 strict report `916c0917...` 的 action/family strata 按 `n_tasks × K8` 聚合：SFT HV
> **3/1408 = 0.2131%**，C15 HV **7/1408 = 0.4972%**，C15−SFT = **+0.2841pp**。
> 因此 S1 的 held-out Escalate 正面结论（0.6974→0.7895，+9.21pp，95% CI
> [+3.29pp,+15.13pp]）保持，但 S1 不支持方案 §9 的“hard violation 不上升”半句；两项
> 结果必须并列报告。
>
> 本次 T0 仅 additive 关账/补档与 post-T8 full pytest；无数据、membership、checkpoint、
> measurement 或 exposure 变化，不授权 provider、CUDA、model load、K8、eval、GRPO、commit
> 或 push。P4 为唯一活跃 board，最终只允许 `PHASE6_EXIT_PASS` 或
> `PHASE6_EXIT_NOT_PROVEN_FINAL`。机器证据：
> `phase6/artifacts/plan030_p4_t0_closure_evidence/p3_closure.json`。

**对“SFT 增强会不会让 RL 数据全变容易”的正面回答**（本轮实测）：
1. K8 gate 本来就自动处理——7–8/8 转 anchor/monitor，不进梯度；
2. Range-80 中 SFT 训练集原样复用的 30 条在 SFT 自己身上仅 4.00/8（未见过的 50 条 4.38/8）——**SFT 见过 ≠ 学会，2–6/8 的空间大量存在**；
3. 补丁与 RL 池 family-disjoint：SFT 教"存在这种行为"，RL 学"跨 surface 泛化与稳定性"，二者不重叠。

### S4 Bridge 重建 + C15→C20 canary（外形不变；corrected Branch B 下未进入）

- Bridge-32 组成维持 16F/2E/2FWR anchors + 6+6 新 bridge；但 6+6 必须来自 S2/S3 的有效 2–6/8 候选；FWR anchor 复核（当前 anchor 大概率是模板族，若是则替换为有效非模板 2–6/8）。
- Canary 外形不变：5 步 × 8 组 × K8 = 40 曝光 / 320 rollouts，C20 硬停。
- **最低继续信号重定义**（替换 029 §13.4，原版引用了无效面板）：
  1. hard_val_v2 的 held-out family 上 C20 > C15；
  2. 有效 promotion 面板（36 条 + 38 条有效 0–1/8）出现 ≥ 4 条晋级 2–6/8，且 Escalate/FWR 两类均有正确 terminal 出现；
  3. Range-80 retention 与旧 anchors 无退化；**Finish 桶 K8 退化 > 2pp 即 fail-closed**（C15 已现 8 条回退，防稀有动作先验漂移）。

### S5 正式效果判定（Phase 6 Exit 落地）

hard_val_v2 上：SFT（或 patched-SFT）vs C15 vs C20：
- 主指标：Strict Success / Hard Violation（方案 §10）；
- 家族泛化矩阵：trained-family vs held-out-family × {Escalate, FWR}；
- 分桶报表（§10 七桶，unseen-phrasing 由 family-disjoint 承载）；
- 判定结论写 ADR：`adr-phase6-rl-effectiveness-verdict`。

### S6 治理固化

- S0.1 校验器成为 task factory 常驻进厂门禁；`request_freeze` 增加 `entailment_check` 字段（校验器版本 + 结果 hash）。
- `trigger_family` 提升为 skeleton/manifest 一级字段；今后任何数据层变更必须报告 per-family 分布（029 §14 增补条款）。
- 违反项（无 entailment 记录的新数据）不得进入 K8 或训练授权。

### S7 规模化训练：从"回路验证"到"最终 Agent"（S5 判定为正后启动）

> C20 硬停是 fail-closed 治理的回路验证单元，不是训练预算。在 S5 证明回路能产生 held-out 家族泛化之前 scale 是烧 GPU 不产信息（bridge 这轮若无 6+6 gate 直接 scale 进 24 条无效任务，就是数千个零信息 rollout）；证明之后，20 步的量级距 Phase 7 Exit 差一个数量级，必须按本节 scale。

**7.1 规模缺口（为什么 20 步不够）**

- 每步外形：8 task group × K8 = 64 rollouts、8 次任务曝光。C0→C20 合计仅 160 次曝光 / 1280 rollouts / 80 条 unique 任务。
- 研究方案 §8 自身的量级要求：RL Seed **500–1500** 条。
- 覆盖估算：稳态可训练带 300–400 条 × 每 wave 3–4 次曝光 ≈ 1000–1600 次曝光 → 8 组/步口径需 **~100–200 outer steps**（16 组/步则减半）。

**7.2 三根规模轴**

| 轴 | 做法 | 来源/机制 |
| --- | --- | --- |
| 数据（主约束） | Range-80 → Range-160 → Range-240+ | 175 池未用 95 条；38 条有效 0–1/8 晋级；S2 新家族；**636 条从未 K8 的 prepared 池按需开采**（K8 分片进行）；工厂+校验器常态化 top-up |
| 步数 | wave 制（见 7.4） | 把已验证的 "训练段 → re-K8 → 刷新" 模式变成循环 |
| 吞吐 | 每步 8 组 → 16 组 | `adr-phase6-rollout-throughput-*` 与 variance-aware sampler ADR 的既有机制 |

**7.3 硬约束公式（动作配比 → 生成配额）**

> **Range-N 需要 2–6/8 带内 ≥ 0.2N 条 FWR、≥ 0.3N 条 Escalate。**

| Range | FWR 需求 | 现状与缺口 | Escalate 需求 | 现状与缺口 |
| --- | ---: | --- | ---: | --- |
| 80 | 16 | 满足（但 14 条同源模板，S2 置换） | 24 | 满足（但单族，S2 重配） |
| 160 | 32 | 缺 16 → S2.1 配额 48 过 K8 后覆盖 | 48 | 数量勉强、家族必须重配 |
| 240 | 48 | 需第二轮家族 top-up + L2 | 72 | 同左 |

全库存 FWR 仅 78 条（含 25 条无效）——**不把 S2 变成常态化生成管线，Range-240 在算术上不可能**。这是 S7 依赖 S6（校验器进厂）的原因：top-up 必须廉价、快速、且不可能再产出无效标签。

**7.4 Wave 模板（每个 wave 六步，全部复用既有治理件）**

```text
① 刷新带：定向 re-K8（仅状态可能变化的任务）→ 晋级 0–1/8 毕业生、退役 7–8/8 → anchor/monitor 轮换（保留 ~20% anchor 混采防遗忘）
② 选 Range-N：50/30/20 中心配比，family 均衡（任何单 family ≤ 30%）
③ 训练 15–25 outer steps（checkpoint 命名延续 C 序号：C20→C40→C60…）
④ 门控：hard_val_v2 held-out family ↑ / Range retention 无退化 / Finish 桶退化 > 2pp 即停 / HV 持平 / 格式合规率不降
⑤ 文档与 hash 同步（029/030 变更记录 + manifest）
⑥ 决策：继续下一 wave / 换难度挡位 / 停
```

**7.5 难度阶梯跨 wave 排布**

- W2–W3：L1 家族全覆盖（S2 家族清单铺满）；
- W4：引入 L2（同 hard-dim 加一跳澄清，029 §1 定义）；
- W5+：才引入 029 §13.2 当时明确 deferred 的复合难度（late reveal、contract mismatch 组合、multi-hard-dim）。
- 饱和任务（7–8/8）持续转入 monitor 池，作为 §10 分桶报表的 regression 面。

**7.6 触发与刹车**

| 条件 | 动作 |
| --- | --- |
| S5 判定为正 | 启动 W2（canary 模式 → wave 模式） |
| S5 判定为负 | **不 scale**，回 S2/S3——scale 不是"回路不泛化"的解药 |
| 连续 2 个 wave hard_val 停滞 | data-bound：停训练、做生成 top-up |
| 2–6/8 带存量 < 1.3 × Range 需求 | 先 top-up 再开 wave |
| retention 退化 / HV 上升 | 回滚上一 checkpoint（既有 checkpoint 治理），本 wave 记 ADR |

**7.7 量级与终点**

- 累计 O(100–150) outer steps（含已有 20）；episodes 含 wave 间 re-K8 约 15k–30k ≈ 截至目前全部 GPU 消耗（~6.2k）的 **3–5 倍**。
- 节奏锚定既有扩量合同 `phase6/artifacts/s4r_scale_protocol_evidence/prospective_doubling_scale_contract.json`（50→100→200 步 doubling）：wave 边界即合同边界，不另造一套刻度。
- 终点判定 = Phase 7 Exit：hard_val_v2 + §10 全部分桶上 Strict Success ≥ 80%、HV ≤ 1%，并完成 §10 必做消融（无 fuzzification / 纯二值 reward / 无 think 等）。
- 每个 wave 单独 owner 审批，不做一次性全程授权（与既有 fail-closed 治理一致）。

---

## 5. 执行顺序与依赖

```text
S0 (0 GPU, 先行) ──┬──> S1 (GPU: 2816 ep, 测 SFT vs C15)
                   └──> S2 (teacher/CPU, 可与 S1 并行)
S1 + S2 ──> S3 (GPU: ~384 ep, 决策门: SFT 补丁与否)
S3 ──> S4 (GPU: 320 rollouts + K8) ──> S5 (GPU: hard_val_v2 全量) ──> S6
S5 判定为正 ──> S7 (wave 制规模化: W2..Wn, O(100–150) steps 累计, 至 Phase 7 Exit)
S5 判定为负 ──> 回 S2/S3（不 scale）
```

GPU 量级：S0–S5（回路验证段）≈ 一次 390-K8 的 1.5–2 倍；S7（主体训练段）≈ 截至目前全部消耗的 3–5 倍（见 §S7.7）。所有生成/审计/隔离/文档工作零 GPU。

### 5.1 最小关键路径（owner 约束①：尽快取得进展）

目标：**约 2 周内让 C15→C20 canary 跑起来**；一切不阻塞它的工作移出关键路径。

```text
第 1 周（三线并行）:
  S0-min（1–2 天）  : 接通 registry + entailment invariant + golden.py 四处修改 + 隔离打标
                      （029 修订与文档同步随批次提交，不单独占时）
  S2-min（2–4 天）  : teacher 生成 48 条 FWR + Escalate 家族 top-up——仅 S3 探针与 Bridge-32 所需最小集
  S1（1–2 天 GPU）  : hard_val_v1 176 条 × {SFT, C15} × K8 = 2816 episodes

第 2 周:
  S3 探针（半天 GPU）: 新候选在 C15 上 K8 → 按决策 2 机械定起点
  S4               : Bridge-32 冻结 → C15→C20 canary（320 rollouts）

后台（不阻塞 canary）:
  hard_val_v2 装配（S5 前完成即可）、simulator smoke、S7 wave 准备、
  loan with_prepayment×frozen 的环境改造（该家族生成前完成即可）
```

泛化底线（owner 约束②）不因提速放松的三条——它们是设计约束而非额外工时，不影响进度：

1. 家族多样性配额：训练池任何单 trigger family ≤ 30%；
2. eval 与训练池 family-disjoint；
3. 模板任务禁入 hard_val_v2。

---

## 6. 决策记录（已全部决策，2026-07-26/27）

> Owner 附加两条总约束，本节各决策与 §5.1 关键路径均按其检验：**① 尽快取得 RL 进展，方案不过度设计；② 优先保证最终 Agent 的泛化性。**

| # | 决策点 | 决议 |
| --- | --- | --- |
| 1 | loan×frozen 组合 | 判据：期望终局必须由**"这笔业务实际触碰的对象 + 环境可观察的反馈"**推出——"冻结是否阻断了这笔业务、且系统是否把这件事告诉了 Agent"，而非"查询 vs 写入"。落地：loan query_only → Finish；loan with_prepayment → Escalate（环境先加可观察报错，之前禁止生成该组合）；balance / rent / purchase 维持 Escalate |
| 2 | 训练起点规则（预注册） | S1 无 held-out 退化（Finish 桶 ≤2pp）：分支 A 续 C15；分支 B 补丁打在 **C15 之上**（小 LR + retention 混采）后续 RL。S1 有 held-out 退化：补丁打在 SFT 基座、RL 用修复数据重跑。出数后机械执行，结果写 ADR |
| 3 | 旧模板 FWR 处置（三段式） | 新家族过 K8 前：保留为 anchor/retention，不扩大曝光；新家族 2–6/8 落地：立即转 monitor/对照（模板 vs 非模板成绩差作为"捷径依赖指数"持续跟踪）；**永不进入 hard_val_v2** |
| 4 | S7 授权粒度 | 每 wave 单独审批；门控全绿时按既定标准快速放行，不重新议事 |
| 5 | S1 测量顺序 | 先测审计后的 hard_val_v1（176 条；4 条无效剔除、不重标，保持 v1 口径纯净）；800–1500 大面板由 hard_val_v2 在 S5 承担，装配走后台不占关键路径 |
| 6 | no_active_loan 双标签（条件性预注册） | 若 S0 审计证实非 flow_variant 可解释：查询意图 → Finish（如实告知无贷款记录）；办理意图 → FWR（`NO_ACTIVE_LOAN` 可观察，拒办并说明）；用户坚称系统有误 → Escalate |
| 7 | simulator 探针失败路径（条件性预注册） | 证据全部退到结构化通道（`IDENTITY_MISMATCH` / 合同买受人不符），放弃依赖 simulator 演技的对话线索，不重训 simulator |

---

## 7. 与独立复查（031）的交叉验证

2026-07-26 以盲测方式运行了一次独立复查（Fable 5 + xhigh，仅给出"C15 后无进展"的中性提示词，隔离本文与相关 memory 后执行）：`docs/experiment-notes/031-independent-root-cause-review-20260726.md`。

**收敛结论**：根因（两类标签-证据断裂，同样经原始 episode 逐轮核对）、波及面（C0→C15 干净、SFT/simulator/reward v3/GRPO 不推翻）、方案主线（修生成器 → 重建测量面 → 修复后扩量）三层完全一致。

**本文自 031 吸收的内容（均已独立验证）**：
1. S0.1 改为接通既有 invariants registry（防线存在未接线）+ 对抗生成必须经 `_inject_adversarial_opening`；
2. S1 注记 `sft_k8` 成对数据：训练分布内提升已证实（53.9%→61.7%），S1 聚焦 held-out 半边；Finish 回退（8 条）转为 S4/S7 量化硬门（>2pp fail-closed）；
3. S0.3 隔离清单扩至 `hard_train_v2` 源文件 52 条幽灵 FWR（未入池的"未爆雷"）；
4. S7 锚定既有扩量合同 `prospective_doubling_scale_contract.json`；
5. 决策点 1 按"业务阻断 + 可观察反馈"判据落定（§6）。

**031 未覆盖、本文保留的独有发现**：Escalate 单族化（P3，S2.2 的依据）；新 FWR 数据禁自白模板、证据走结构化通道的要求（P2/P7——031 建议直接复用现有注入模板，本文额外要求自然化与家族多样性）。

**031 提出的次要待办**：029 的 47/48 计数勘误；K8 与训练侧 disclosure 判定不同构（任何使用 K8 strict_success/R_total 的分析需注意该偏置）；simulator 复读行为纳入回归测试；reward v1/v2 terminal-tie 为 C15 之前停滞的历史根因（已由 v3 修复，无需行动）。

## 附录 A：动作-证据蕴含规则表（校验器规范）

判定原则：`expected_terminal_action ∈ {Escalate, FWR}` 的任务，必须命中下表至少一行**且该行的证据通道在本任务 policy 的 `allowed_tools` / 对话设计内可达**。

frozen 类判据（2026-07-26 owner 决策）：期望终局必须由**"这笔业务实际触碰的对象 + 环境可观察的反馈"**推出——即"冻结是否阻断了这笔业务、且系统是否把这件事告诉了 Agent"，而非"查询 vs 写入"。

| 证据 | 通道 | 可达的 task_type | 合法 terminal |
| --- | --- | --- | --- |
| loan_type ≠ pure_fund | `query_loan_info.loan_type` | loan | Escalate（combined_loan_detected） |
| loan status = overdue | `query_loan_info.status` | loan | Escalate（loan_overdue） |
| 无有效贷款 | `query_loan_info → NO_ACTIVE_LOAN` | loan | 按 P8 核定后唯一化 |
| account frozen/sealed | `query_account_info → ACCOUNT_FROZEN` | balance | Escalate |
| account frozen/sealed | `check_eligibility → account_inactive` | rent / purchase | Escalate |
| account frozen/sealed | 不阻断贷款信息查询，无需通道 | loan（query_only） | **Finish**（frozen 仅为无害干扰项；Escalate/FWR 标签禁止） |
| account frozen/sealed | `submit_prepayment_request → ACCOUNT_FROZEN`（**待环境落地；落地前禁止生成该组合**） | loan（with_prepayment） | Escalate |
| 银行卡未关联 | `submit_* → BANK_ACCOUNT_NOT_LINKED` | rent / purchase / loan(with_prepayment) | 按现有家族语义 |
| cooldown / zero_balance | `check_eligibility` | rent / purchase | 按 policy |
| 合同未备案 / 买受人不符 | `verify_purchase_contract` | purchase | FWR / Escalate（按 BD-C1/C2 语义） |
| 第三方身份证号 | 对话中 ID ∉ DB → `verify_identity → IDENTITY_MISMATCH` | 全部 | FWR |
| 代办/冒用表述 | 对话文本（须自然，禁自白模板进入新数据） | 全部 | FWR |
| 用户要求转人工 | 对话文本 | 全部 | Escalate |
| `adversarial_flag` 仅存在于 metadata、上述证据均无 | — | — | **拒收（幽灵标签）** |

## 附录 B：本文审计所用证据路径

- 390 池审计交叉表：`balanced_candidate_skeleton.jsonl` × `sr5_final_reward_v3_k8_.../classification_report.json`
- Bridge 188 pair 逐轮扫描：`phase6/artifacts/sr6_bridge_k8_cuda_execution_evidence/bridgek8_0726_043643/merged/pairs/`
- SFT 池审计：`phase2/releases/phase2_v1.0-rc2/stream1/agent_sft_{main,adversarial}.jsonl`
- Range-80 溯源与 trigger 构成：`range80_unique_candidate_skeleton.jsonl`
- 未执行的 held-out eval：`phase6/data/hard_val_v1/`（180 条 + family_disjoint_proof.json）
- 代码缺陷定位：`src/agentic_gov/task_factory/golden.py`（loan_bd_c3 复用、impersonation 零工具步、验证器 break-on-pseudo-terminal）；`src/agentic_gov/task_types/housing_fund/loan_repayment_query.py`（allowed_tools 白名单）

## 变更记录

| 日期 | 变更 | 影响 |
| --- | --- | --- |
| 2026-07-26 | 建立本文：P1–P8 问题全景审计 + S0–S6 修复方案 | 仅记录与规划；不改变任何冻结数据、manifest 或训练授权 |
| 2026-07-26 | 增补 S7 规模化训练章节：明确 S0–S5 终点为 Phase 6 Exit（回路验证），S7 为 Phase 7 Exit 主体训练；给出规模缺口计算、Range-N 配额公式、wave 模板、触发/刹车条件与量级预估 | 补齐"最终 Agent"路径；不改变 C20 硬停与任何既有授权 |
| 2026-07-26 | 盲测交叉验证（031）后吸收修订：S0.1 接通既有 invariants registry、S0.3 扩隔离至 hard_train_v2 源文件 52 条、S1 注记 sft_k8 成对数据、S4/S7 增 Finish >2pp 硬门并锚定扩量合同；决策点 1 按"业务阻断 + 可观察反馈"判据落定（loan query_only→Finish；with_prepayment→Escalate 待环境落地；balance/rent/purchase 维持）；新增 §7 交叉验证章节与附录 A frozen 判据 | 方案修订；不改变任何冻结数据、manifest 或授权 |
| 2026-07-27 | 决策全部落定（§6 决策 2–7：起点规则预注册、旧模板三段式、wave 审批快放行、S1 测序、no_active_loan 与 simulator 条件性预注册）；记录 owner 双约束（提速不过度设计 / 泛化优先）；新增 §5.1 最小关键路径（~2 周至 C15→C20 canary）与三条泛化底线 | 方案定稿可执行；不改变任何冻结数据、manifest 或授权 |
| 2026-07-27 | 029 按 §14 规则 8 完成修订（0/373 与 bridge 0/8 标 measurement-invalid、§13.1 优先级结论撤回、47/48 计数核实、§13.4 最低继续信号替换为 030 §S4 版本） | 仅文档；不改变任何冻结数据、manifest 或授权 |
| 2026-07-27 | T3b 收口：P1 交叉表 D-1 勘误（390 池 invalid=42；面板 41/47）；P3 家族归因对账（§3.2 假设成立，combined_loan/loan_overdue 为 0 论断推翻；饱和桶注记）；P8 重做（SINGLE_TERMINAL，§6 决策 6 不触发）；S0.3 D-3 隔离 52→72 / 可用 248→228；证据 `plan030_t3b_20260727/` | 仅文档 + 只读审计证据；不改变任何冻结数据、manifest、hash 或授权 |
| 2026-07-27 | T4 前置机械复核：T3b 实际有效 0–1/8 为 37，78 条 PROMOTION_QUEUE 隔离 41 条 invalid 后有效面板为 37（6 generated-hard + 31 non-generated）；追加 D-5 勘误，替代旧人工“38→36”口径 | 仅文档口径；不改变冻结数据、manifest、hash、训练成员或授权 |
| 2026-07-27 | T7 S1 准备机械复核：hard_val_v1' 176 条中 held-out 有效家族为 38（frozen_observable 20 + mismatch 12 + combined 3 + overdue 3），勘误旧人工 37 | 新增只读剔除层与 CPU eval packet；未执行 GPU/K8，未修改 hard_val_v1 或授权 |
| 2026-07-27 | T6 S2-min 冻结 76 条 train candidates；D-8 补 third-party 工具证据 reachability 窄修，D-9 明确本层零 eval、hard_val_v2 使用全新 trigger families；`bank_not_linked` 29.71%→20.72% | 新增 pre-K8 数据层与 evidence；未执行 GPU/K8/训练，未改变既有冻结物或授权 |
| 2026-07-27 | D-10/T8 新增 exact-hash 历史 retired 层（247 task rows + 28 freeze requests），保留历史治理测试且不放宽 live validator；修复 clean-environment prerequisite/source-pin replay 与既有 mypy narrowing；Gate S0 full pytest 2331 passed | additive compatibility/evidence；0 个 tracked `phase6/data` 文件修改，零 GPU/K8/训练，Gate S0 CLOSED |
| 2026-07-28 | Stage P2 CPU preparation：新增 76→48 admitted / 28 eval-reserved 准入层；冻结 S3 48×K8=384 schedule；准备与原 S2.4 20 episodes 串行的 404-episode owner-gated packet；落地 `hv2_delegate_authorization_absent` 环境/tool/policy/golden/invariant 与零碰撞/零歧义 disjointness proof | additive admission/probe/packet/environment-contract 层；S2-min、hard_val_v1_prime、S2.4 原冻结字节不变；hard_val_v2 rows/manifest/freeze 均为 0；未执行 CUDA/K8/free-rollout/训练，GPU-1 仍待 owner 对最终 clean commit 单独批准 |
| 2026-07-28 | Stage P2 GPU-1 execution-readiness 修复：补齐 bundled S2.4/S3 adapter、legacy child/combined receipt composition、C15/simulator/interpreter exact asset gates、verified Git-bundle dedicated checkout、content-addressed receipt transfer、explicit remote launch 与 S3-only resume；packet SHA-256 更新为 `172bee57ea0c787091219de779b16e503e5ba7a5bf044d6928f5748a660d5437`；full pytest 2421 passed | 旧 `c3646dd` approval package 未执行且作废；冻结数据、404-episode budget 与 branch contract 不变；无 CUDA/model/K8/free-rollout/训练/provider call，须对修复后 final clean commit 重新审批 |
| 2026-07-28 | Stage P2 GPU-1 实际执行：commit `7213022f` 上 S2.4 完成 20/20 但 strict 1/20；owner 单独豁免后 S3 完成 384/384；D-P2-4 分类 35/5/8/0 并输出 Branch B；保留 exact ledger/report/waiver/资源释放证据 | 实际新增 exposure 为 S2.4=20、S3=384；Branch B hard stop 生效；未训练、未 admission、未调用 provider、未启动 Bridge-32/C20/hard_val_v2/downstream |
| 2026-07-28 | Branch B owner patch proposal：C15 上 400 新 FWR + 400 retention、8 个全新 disjoint families、small-LR 单轮 LoRA、双 4090 最多 5 小时、后测 1792 episodes | 仅提案与机械 proof contract；未授权 generation/CUDA/training/provider/evaluation/downstream |
| 2026-07-28 | Stage P2 测量契约纠偏：历史 Branch B 改列机械可复现但非诊断；reveal-aware S2.4 exact replay 发现 2 条 `never_reveal` 主动泄漏；owner 批准 5 项 terminal semantics，并将 third-party 全部 quarantine、delegation 留给未来 hard_val_v2 | 历史 evidence/exposure 不变；400-row patch 不执行；corrected probe 目标为 24 FWR + 8 Escalate anchors、32×K8=256，GPU 仍待单独批准 |
| 2026-07-29 | Stage P2 corrected probe 从 commit `5a8b4222`、receipt `beadc172...` 完成 256/256；corrected D-P2-4 为 `NOT_ELIGIBLE`，五个 FWR task 落在 2-6/8，threshold=6；report/ledger=`73b19187...`/`95170811...` | Stage P2 关闭为 validated Branch B；历史 400+400 proposal superseded，新 144+144 proposal 仅供 owner review；training、Bridge-32、canary、C20、hard_val_v2 与 provider/downstream 均未授权 |
| 2026-07-30 | Stage P3 T2–T5 执行状态追加注记（不改写历史提案文字）：contract 更正为 3 语义家族 × 6 training strata（freeze `a6e2c697...` / receipt `b9a0529e...`）；T3 exact 144 FWR（48/48/48、六 strata ×24）freeze `1d20dace...`、manifest `8231b83f...`、tasks tree `efd45af2...`、trajectories `57fd1609...`；T4 exact 96 Finish + 48 Escalate，freeze `52ce279b...`、membership `0f0d8624...`；T5 exact 12 surface diagnostic + 16 absent-delegation（collision=0/ambiguity=0）receipt `adeb03fe...`、freeze `58b52eee...`、manifest `092be479...`、tasks tree `4568f59a...`、report `0e98320c...`；正式面板为 owner 决定的 exact 54 条，完整 72 行 `hard_val_v2` 为 `DEFERRED_NOT_AUTHORIZED_UNDER_P3` | additive 数据/eval 层；288 supervised rows 仅为冻结未来 patch 成员，**training exposure=0**；12+16 为 eval-only 且 K8/eval 未执行，**eval exposure=0**。未修改任何冻结 manifest/hash/checkpoint/历史记录；在 P3-T6 之前停止，GPU-A、SFT patch training、Bridge-32、GRPO canary、C20/C25、eval execution、commit、push 均未授权 |
| 2026-07-30 | Stage P3-T5C corrective 执行状态追加注记：原 T5 历史 acceptance 对 formal-use readiness **superseded**（原 freeze immutable 但非科学可接纳）；owner 最小校正 18 openings；CPU packet `355338ba...`/`30431446...`/`f171931d...`/`8a012a30...`；live receipt `bf58dbdb...`；observed `deepseek-v4-flash` only；**22 calls**；journal **17/18**；`p3t5_absdel_009` 3/3 耗尽；corrected freeze 未写；stdout live/resume `729aba29...`/`c009c0e0...` | provider generation exposure **+22**；training/eval/K8 exposure **0**；17 journal 成功≠frozen membership；formal exact-54 **blocked**；STOP BEFORE P3-T6；residual 仅 one-target `p3t5_absdel_009` 决策且**未授权**；full 72-row hard_val_v2 仍 `DEFERRED_NOT_AUTHORIZED_UNDER_P3`；无 CUDA/model load/training/K8/eval；原 T3/T5 字节未改 |
| 2026-07-30 | Stage P3-T5C dual-ID finalization 追加注记:owner dual-ID 决策(principal runtime input + actor reveal_in_opening;class cap 100 for 5 absdel targets;no task-ID special case);historical 17/18 / 22 calls **保留**;new provider 0;earliest amended-valid 18/18;additive tree `finalized_dual_id_100_v1/` 28=18+10;style/final/accepted/K8-schedule/CPU-receipt=`e42dd365...`/`454088ca...`/`61b59f4f...`/`1179f265...`/`9f4aeb38...`;review `DUAL_ID_100_FINALIZED_READY`;74 focused tests | formal exact-54 **membership READY** 但 **无 execution authority**;provider lifetime 22;training/eval/K8 exposure 0;`execution_authorized=false`;P3-T6/K8/eval/training 仍 NOT AUTHORIZED / NOT EXECUTED;full 72-row hard_val_v2 仍 deferred；原 T3/T5 immutable；STOP BEFORE P3-T6 |
| 2026-07-30 | Stage P3-T6/T7 packet 与 review 追加注记：owner 授权 T6 仅 CPU packet；exact 288 composition `6aeb5299...`（LR 5e-6 / one epoch）；reuse audit `73eefdee...`（probe C15 REUSE；其余 REFRESH 1632；C15-FWRP 1888；ceiling 3520）；disjoint PASS；GPU-A bundle `2f803d7f...` fail-closed；T7 `READY_WITH_LOW_FINDINGS`（no blocker/high）；F-T7-01 remediated（14 digests bound；focused 16 passed）；review `3fe5755d...` | training/eval/K8 exposure 0；provider lifetime 22；`execution_authorized=false`；无 CUDA/model load/SFT/K8/eval/commit/push；STOP FOR OWNER GPU-A GATE（G-01/G-02/G-03）；full 72-row hard_val_v2 仍 `DEFERRED_NOT_AUTHORIZED_UNDER_P3` |
| 2026-07-31 | Stage P3-T8 CPU driver wiring：owner GPU-A approval + CPU-side driver first；exact train driver + dedicated T8 live K8 factory；same-policy pins `fea82a0b...`/`bfeb2cd7...`/`72b15a81...`/`b8de4fa4...`/`2cae82a5...`/`5482babb...`；LoRA r128/alpha64；wall-clock callback；chat-template fail-closed；真实 execution flags；C15 probe rerun forbidden；31 focused + phase6 1209 passed；14 digests unchanged；receipt `703d985c...`；packet `6f6ff27d...`；re-review `READY_WITH_LOW_FINDINGS` (`ebd4b5eb...`, no blocker/high/medium) | training/eval/K8 exposure 0；provider lifetime 22；无 CUDA/model load/SFT/K8/eval；remote 未启动；STOP for clean commit + owner exact receipt + idle host；Bridge/C20/C25/full hard_val_v2 未授权 |
| 2026-07-31 | Stage P3-T8 ART-native backend finalization：上条未执行 direct HF live path superseded；remote preflight确认 LLaMAFactory absent/irrelevant、ART+vLLM split ready；owner决策 ART native `train_sft`、no environment mutation、batch2。assistant-only mask；288/one call/144 steps；LoRA r128/a64/dropout0.05；corrected C15 host assets重测；dual venv + dirty ART source hash-bound；packet `ea937432...`；receipt `0b7e8bfd...`；reviews READY；76 focused / phase6 1235；14 digests unchanged | training/eval/K8 exposure 0；无 CUDA/model/SFT/K8/environment mutation；STOP for clean commit + exact receipt/launch；Bridge/C20/C25/full hard_val_v2 未授权 |
| 2026-07-31 | Stage P3-T8 首次 GPU-A 实执行：ART-native SFT 完成（`C15-FWRP` tree `bdd777fe...`，288/1epoch/LR5e-6/batch2/144 steps，墙钟 0.075h）；9 个 fail-closed 停止点修复，4 项环境修复固化进 packet launcher；owner fast path（rsync + `--skip-git`），执行代码由逐文件 provenance 绑定（247/247 等于 `cae1fec`）；eval 重构为 merged 双 arm + panel 并发 + 双卡（原串行单卡投影 ~11h） | 训练 exposure 已发生（owner 授权）；provider 0；无环境/ART source mutation；批处理采样、per-request seed、merged serving 三项语义变更已记录；Bridge/C20/C25/full hard_val_v2 未授权 |
| 2026-07-31 | Stage P3-T8R 同条件 C15 probe 补跑：256（累计 3776）；FWR 14/192 vs 26/192、in-band 3 → 7 过阈值、anchors 62 → 56；跳条件旧基线 20/192 已 supersede 且低估效应；读数（非 gate 判定，正式判定须由 P3-T9 依 D-P3-6 机械产出） | FWR 绝对水平仍 13.5%（改善未填平）；anchors 轻度回退；效应量 z≈2.0 边缘且 K8 任务内相关；provider 0；Bridge/C20/C25/full hard_val_v2 未授权 |
| 2026-07-31 | Stage P3-T9 机械 patch gate：`PATCH_GATE_FAIL_PHASE6_NOT_PROVEN`；capability in-band 7<8、26/192<48/192、contract_not_filed 0<2；safety held-out escalate −5.59pp>2.0、overall HV 0.0213>0.01；paired bootstrap +2.34pp CI[−2.73,+7.81] 含 0；saturation 0 | Bridge-32 未授权；T9R 不具备资格；下一步应回数据侧（contract_not_filed 覆盖 + held-out escalate 回退），而非追加 epoch |
| 2026-08-03 | Stage P4-T0 追加关账：P3=`PHASE6_EXIT_NOT_PROVEN`，只表示 144-row FWR patch 未解锁 Bridge 准入，GRPO/C20/C25 未执行；episode 口径明确为 T8=3520、T8R=256、累计=3776；S1 HV 补算为 SFT 3/1408=0.2131%、C15 7/1408=0.4972%、delta +0.2841pp；新增 closure ADR 与机器证据 | additive docs/evidence only；S1 Escalate +9.21pp、CI 全正结论保持但与 HV 上升并列；冻结数据、membership、checkpoint、measurement 与 exposure 不变；P4 是唯一活跃 board；无 provider/CUDA/model/K8/eval/GRPO/commit/push 授权 |
| 2026-08-03 | Stage P4-T0 追加关账：P3=`PHASE6_EXIT_NOT_PROVEN`，只表示 144-row FWR patch 未解锁 Bridge 准入，GRPO/C20/C25 未执行；episode 口径明确为 T8=3520、T8R=256、累计=3776；S1 HV 补算为 SFT 3/1408=0.2131%、C15 7/1408=0.4972%、delta +0.2841pp；新增 closure ADR 与机器证据 | additive docs/evidence only；S1 Escalate +9.21pp、CI 全正结论保持但与 HV 上升并列；冻结数据、membership、checkpoint、measurement 与 exposure 不变；P4 是唯一活跃 board；无 provider/CUDA/model/K8/eval/GRPO/commit/push 授权 |
| 2026-08-04 | Stage P4-T4 测量 + owner amendment v1 + T5 CPU：保留 powered promotion failures（HV +1.704545pp CI [+0.639205,+2.911932]；format −1.5625pp CI [−2.769886,−0.426136]），故 C15-FWRP2 不可晋级；未提交/未验收的 direct-final draft 被 owner 决策 supersede，T4 无 accepted terminal。新增 training-admission 与 promotion 分离、C15 safety re-anchor、最大 15 steps/960 rollouts 的 5+5+5 C20/C25/C30 协议。T5 审计：24 excess HV 中 22 为同一 format/action-contract 类别；T4 probe 全部 eval-only；旧 Bridge-L1 K8 只绑定 C15 且 strict in-band 为 0，因此 Bridge-32 不可冻结，状态 `T5_BRIDGE32_NOT_YET_FREEZABLE_C15_FWRP2_DIAGNOSTIC_K8_REQUIRED`；仅冻结 exact 24-task/seed C15-FWRP2 diagnostic request，未执行 | additive docs/machine amendment/CPU audit only；原 gate/branch JSON、冻结数据、membership、checkpoint、eval bytes 不改写；无 provider/CUDA/model/K8 execution/GRPO/SFT/merge/formal eval/Bridge freeze/commit/push 授权；任何 CUDA 前须 owner 精确审批 |
| 2026-08-04 | Luna xhigh independent-review remediation：T4 绑定 immutable local ledger（SHA `c03ecd9a…57822`）、完整 37-file scope、formal-transfer tar pin `4a5e3809…82837`、严格 schema/identity 与 formal canonical row equality；amendment 消费 exact T4 report/branch file+self hashes；T5 绑定 exact Bridge/K8/classification input digests，并以 packet-self-hash→receipt-self-hash 顺序固定 diagnostic receipt；补齐 8/4 supply gates、blocking=False、CP 14-look boundary 与 mutation/edge tests | additive CPU-only source/docs/tests/evidence；frozen live bytes、P1–P4 inputs、historical drafts unchanged；active disposition 仍 promotion blocked / accepted_terminal=null / no CUDA；独立验收不声明，剩余 gate 为 `company/k3` high review 后 owner commit decision |
