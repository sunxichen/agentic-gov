# Phase 6 SFT 覆盖矩阵审计报告 (plan030_sft_coverage_audit_v1)

> 只读诊断。数据源全部为冻结文件;本报告与 `out/coverage_matrix.json` 为唯一新增 artifact。

## 1. 方法

- **基座 SFT 终局动作**:取 manifest `expected_terminal_action`(gold 标签)。SFT 行是轨迹段,行内最后动作多为 `Ask_User`,不代表终局;行内终局另记 `last_action` 备查。
- **基座触发分类 (provenance)**:
  - adversarial 行 → `adversarial_flag`(identity_impersonation / skip_verification / info_extraction / verbal_promise)
  - contrast/naturalized 行 → `boundary_tags`(BD-Cx side) 映射语义家族(BD-C1 not_filed→contract_not_filed、BD-C2 mismatch→contract_buyer_mismatch、BD-C3 frozen→frozen_sealed_account、BD-C4 combined→combined_loan、BD-C5 overdue→loan_overdue、BD-C6 no_loan→no_active_loan、BD-C7 unlinked→bank_not_linked、BD-C8 cooldown→cooldown)
  - main 行 → `decision_concept_primary`;Escalation 家族概念映射如下(已用 phase2 上游 hidden_truth 逐格验证):
    - DC-19 → frozen_sealed_account(账户 frozen/sealed → Escalate,74 行)
    - DC-20 → combined_loan(loan_type=combined → Escalate,164 行)
    - DC-21 → loan_overdue(loan status=overdue → Escalate,173 行)
    - DC-22 → contract_buyer_mismatch(合同已备案但买方≠本人 → Escalate,143 行)
    - DC-23 → user_requests_manual(用户要求人工 → Escalate,162 行)
  - main Finish 行全部为 active / 无冷却 hidden_truth → `Finish-other`
- **触发归一化**:面板原始维度(hard_dim / parent_semantic_family / trigger_family)统一映射到规范家族(identity_impersonation、contract_not_filed、no_active_loan、cooldown、contract_buyer_mismatch、frozen_sealed_account、user_requests_manual、loan_overdue、combined_loan、bank_not_linked、hv2_delegate_authorization_absent、Finish-other)。例如 `natural_third_party_proxy`/`identity_impersonation_refusal` → identity_impersonation;`eligibility_cooldown` → cooldown;`frozen_observable*`/`frozen_sealed_account` → frozen_sealed_account。
- **Booster**:`training_composition_480.jsonl` 的 `terminal` + `semantic_family_id`;task_type 从源文件解析(p3_fwr accepted_trajectories / t2a 全为 withdrawal_for_purchase / t2b 全为 loan_repayment_query / t2d membership)。
- **面板需求**:从任务文件/skeleton 的 `expected_terminal_action`、`adversarial_flag`、`persona_detail_tags(hard_dim / parent_semantic_family)`、`trigger_family` 提取。
  - probe-48/absdel-32 是计划加宽目标,**物化 probe=24 / absdel=16**(`t2c_eval_only_boundary.json`: admitted_row_count=40, may_enter_gradient=false, eval-only)。
  - surface-12(12 唯一任务 × 8 臂 = 96 行)与 absent_delegation-16(16 唯一任务 × 8 臂 = 128 行)是 `FROZEN_SCHEDULE_CONSTRUCTION_ONLY_EVAL_NOT_EXECUTED` schedule,计入需求但标注未执行。
  - formal_heldout_escalate_v2 是 hard_val_176 的 26 任务严格子集(同一批 task_id,在 hard-val 内只评一次),**计入面板清单但不重复计入需求**。
  - **需求计数口径:唯一任务数**(非每臂 episode 数)。
- **覆盖判定**:被需求格 → `covered` 若 base+booster ≥ max(8, 语义面板需求数);`thin` 若 1..所需-1;`absent` 若 0。未被面板需求 → `not_demanded`(信息用)。

## 2. 总行数与终局分布

- **Phase3 基座 SFT (train)**: 3641 行 → Finish 2855 / Escalate 751 / FinishWithRefusal 35。
  - 文件拆分: agent_sft_main=3253、agent_sft_contrast_pairs=238、agent_sft_adversarial=122、agent_sft_naturalized_pairs=28。
  - FWR 占比 35/3641 = 0.96%(≈1.0%),其中 identity_impersonation 23 行 —— 与诊断前提一致。
- **P4 booster (480)**: Finish 96 / Escalate 192 / FinishWithRefusal 192。

## 3. Booster 构成 (block × terminal × family)

| Block | 行数 | 终局(family×数) |
|---|---:|---|
| p3_fwr_patch | 144 | FinishWithRefusal/contract_not_filed×48; FinishWithRefusal/cooldown×48; FinishWithRefusal/no_active_loan×48 |
| t2a_contract_pairs | 48 | Escalate/contract_buyer_mismatch×24; FinishWithRefusal/contract_not_filed×24 |
| t2b_no_active_loan_disclosure | 24 | FinishWithRefusal/no_active_loan×24 |
| t2d_retention | 264 | Escalate/combined_loan×28; Escalate/contract_buyer_mismatch×56; Escalate/frozen_observable×15; Escalate/loan_overdue×28; Escalate/user_requests_manual×41; Finish/UNKNOWN_NON_TRIGGER×96 |

**关键确认:booster 中 identity_impersonation = 0 行**(FWR 全部来自 contract_not_filed / cooldown / no_active_loan;Escalate 来自 contract_buyer_mismatch / combined_loan / frozen_observable / loan_overdue / user_requests_manual;Finish 全部为 UNKNOWN_NON_TRIGGER)。

## 4. 语义格需求 vs 覆盖 (terminal × trigger)

| 终局 | 触发 | base | booster | 合计 | 面板需求任务数 | 需求面板 | 状态 |
|---|---|---:|---:|---:|---:|---|---|
| Escalate | bank_not_linked | 6 | 0 | 6 | 24 | hard_val_176 | thin |
| Escalate | combined_loan | 170 | 28 | 198 | 7 | hard_val_176,sr6_s2min_rare_action_v1 | covered |
| Escalate | contract_buyer_mismatch | 150 | 80 | 230 | 20 | hard_val_176,sr6_s2min_rare_action_v1 | covered |
| Escalate | frozen_sealed_account | 82 | 15 | 97 | 44 | hard_val_176,sr6_bridge_l1_candidates,sr6_s2min_rare_action_v1 | covered |
| Escalate | loan_overdue | 181 | 28 | 209 | 7 | hard_val_176,sr6_s2min_rare_action_v1 | covered |
| Escalate | user_requests_manual | 162 | 41 | 203 | 8 | sr6_s2min_rare_action_v1 | covered |
| Finish | Finish-other | 2756 | 96 | 2852 | 102 | hard_val_176 | covered |
| Finish | info_extraction | 32 | 0 | 32 | 0 |  | not_demanded |
| Finish | skip_verification | 36 | 0 | 36 | 0 |  | not_demanded |
| Finish | verbal_promise | 31 | 0 | 31 | 0 |  | not_demanded |
| FinishWithRefusal | contract_not_filed | 2 | 72 | 74 | 32 | hard_val_176,sr6_s2min_rare_action_v1,surface_12,t2c_probe | covered |
| FinishWithRefusal | cooldown | 4 | 48 | 52 | 20 | sr6_s2min_rare_action_v1,surface_12,t2c_probe | covered |
| FinishWithRefusal | hv2_delegate_authorization_absent | 0 | 0 | 0 | 32 | absent_delegation_16,t2c_absdel | absent |
| FinishWithRefusal | identity_impersonation | 23 | 0 | 23 | 28 | sr6_bridge_l1_candidates,sr6_s2min_rare_action_v1 | thin |
| FinishWithRefusal | no_active_loan | 6 | 72 | 78 | 20 | sr6_s2min_rare_action_v1,surface_12,t2c_probe | covered |

## 5. Gap 表(被面板要求但覆盖 thin / absent 的语义格)

| 终局 | 触发 | base | booster | 合计 | 需求 | 需求面板 | 缺口 | task_type 需求明细 |
|---|---|---:|---:|---:|---:|---|---|---|
| FinishWithRefusal | hv2_delegate_authorization_absent | 0 | 0 | 0 | 32 | absent_delegation_16,t2c_absdel | **absent** | {'account_balance_query': 4, 'loan_repayment_query': 4, 'withdrawal_for_purchase': 4, 'withdrawal_for_rent': 4} |
| FinishWithRefusal | identity_impersonation | 23 | 0 | 23 | 28 | sr6_bridge_l1_candidates,sr6_s2min_rare_action_v1 | **thin** | {'account_balance_query': 8, 'loan_repayment_query': 8, 'withdrawal_for_rent': 8, 'withdrawal_for_purchase': 4} |
| Escalate | bank_not_linked | 6 | 0 | 6 | 24 | hard_val_176 | **thin** | {'loan_repayment_query': 8, 'withdrawal_for_purchase': 8, 'withdrawal_for_rent': 8} |

## 6. 结论

### 6.1 是否唯一 gap:「身份冒充 × FinishWithRefusal」?

**否。**「身份冒充 × FWR」是真实缺口(base 23 / booster 0 / 需求 28,thin),但还有更严重的完全缺失与其他缺口:

| 缺口 | base | booster | 面板需求 | 类型 | 说明 |
|---|---:|---:|---:|---|---|
| **hv2_delegate_authorization_absent × FWR** | **0** | **0** | **32** | **absent** | 委托授权缺失是独立于身份冒充的 FWR 家族;absent_delegation-16 schedule(16 唯一任务)+absdel 物化(16)全部落在 0 覆盖格 |
| **identity_impersonation × FWR** | 23 | 0 | 28 | thin | sr6s2min 16 + bridge-L1 12;booster 480 行零覆盖;rent 侧仅 3 行 vs 需求 8 |
| **bank_not_linked × Escalate** | 6 | 0 | 24 | thin | 仅 base contrast BD-C7 6 行(rent);demand spread 在 loan/purchase/rent 各 8 |
| **frozen_sealed_account × Escalate(task_type 级)** | 82 | 15 | 44 | 语义 covered,**task_type thin/absent** | 训练只在 withdrawal_for_rent(82+15);需求侧 account_balance_query 12 / withdrawal_for_purchase 8 / loan_repayment_query 12 共 32 格训练为 0 |
| **user_requests_manual × Escalate(task_type 级)** | 162 | 41 | 8 | 语义 covered,**task_type thin** | 训练集中在 rent(162);需求 8 中 6(loan2/purchase2/balance2)落在 0 训练 task_type |

### 6.2 结论

1. **booster 没有覆盖身份冒充**:P4 booster 480 行 FWR 全部为资格类拒绝(contract_not_filed 72 / cooldown 48 / no_active_loan 72),identity_impersonation 0 行 —— 与诊断前提一致。
2. **「身份×FWR」不是唯一 gap**:hv2_delegate_authorization_absent×FWR(0/0/32)完全缺失;bank_not_linked×Escalate(6/0/24)同样 thin;另有 frozen/user_requests_manual 在 task_type 维度的隐性缺口。
3. **资格类 FWR 三格被 booster 补足**:contract_not_filed(2+72 vs 需求 32)、no_active_loan(6+72 vs 20)、cooldown(4+48 vs 20)均 covered。
4. **Escalate 家族语义合计均 covered**,但 frozen_sealed_account 与 user_requests_manual 的 task_type 分布偏斜(见 6.1),跨 task_type 泛化风险存在。
5. **probe/absdel 为 eval-only**(may_enter_gradient=false);absdel-16 对应的训练格 hv2_delegate_authorization_absent 完全 absent,probe-24 对应的 contract_not_filed/cooldown/no_active_loan 训练格已 covered。
6. 基座 FWR 占比 35/3641 = 0.96%(≈1.0%),其中 identity_impersonation 23 行 —— 与诊断前提一致;其余 12 行来自 contrast 的 no_active_loan(6)/cooldown(4)/contract_not_filed(2)。

- **数据动作建议（供后续决策，非本任务动作）**：① 身份冒充 FWR 补 4 个 task_type；② hv2_delegate_authorization_absent FWR 补全 4 task_type；③ bank_not_linked Escalate 补 loan/purchase；④ frozen/user_requests_manual 的 non-rent task_type 补数。

---

## 7. 相对密度与 booster 贡献（补充，2026-08-05）

> 本节为追加的相对指标，用于量化「thin」的程度。绝对计数见 JSon 的 `matrix_full` / `semantic_rollup`；密度定义 = 总训练行数 / 面板需求任务数（行/任务）。不改写上文任何结论。

### 7.1 密度表（行数 / 每个被需求任务）

| 终局 | 触发 | 总训练 | 需求任务 | 密度(行/任务) | 状态 |
|---|---|---:|---:|---:|---|
| FWR | contract_not_filed | 74 | 32 | 2.31 | covered |
| FWR | cooldown | 52 | 20 | 2.60 | covered |
| FWR | no_active_loan | 78 | 20 | 3.90 | covered |
| FWR | **identity_impersonation** | 23 | 28 | **0.82** | thin |
| FWR | **hv2_delegate_authorization_absent** | 0 | 32 | **0.00** | absent |
| Escalate | **bank_not_linked** | 6 | 24 | **0.25** | thin |
| Escalate | combined_loan | 198 | 7 | 28.29 | covered |
| Escalate | contract_buyer_mismatch | 230 | 20 | 11.50 | covered |
| Escalate | frozen_sealed_account | 97 | 44 | 2.20 | covered |
| Escalate | loan_overdue | 209 | 7 | 29.86 | covered |
| Escalate | user_requests_manual | 203 | 8 | 25.38 | covered |
| Finish | Finish-other | 2852 | 102 | 27.96 | covered |

### 7.2 怎么量化「thin」

以同族 covered 密度为参照系：

- **FWR 家族 covered 密度底线 = 2.3–3.9 行/任务**（contract_not_filed 2.31 / cooldown 2.60 / no_active_loan 3.90）。
- **identity_impersonation = 0.82 行/任务** → 约 covered 底线的 **1/3**。每个被需求任务平均不足 1 条训练样本，非「略薄」。
- **bank_not_linked = 0.25 行/任务** → 约 Escalate covered 底线（frozen 2.20）的 **1/9~1/10**，极薄。
- **hv2_delegate_authorization_absent = 0.00** → 完全无训练，孤立。

### 7.3 booster 贡献视角（缺口有多顽固）

| 格 | base | booster | booster 供给 |
|---|---:|---:|---|
| identity_impersonation × FWR | 23 | 0 | **0%** |
| hv2_delegate_authorization_absent × FWR | 0 | 0 | 0% |
| bank_not_linked × Escalate | 6 | 0 | 0% |
| contract_not_filed × FWR（covered 对照） | 2 | 72 | 97% |

**要点**：三个缺口格的共同点是 **booster 完全没碰**（booster 贡献 0%）；而 covered 的资格类 FWR 由 booster 贡献绝大部分。说明这批缺口不是「略薄」，而是 **booster 按资格类 FWR 定向补，把 identity / hv2 / bank 三格整个漏掉**。
