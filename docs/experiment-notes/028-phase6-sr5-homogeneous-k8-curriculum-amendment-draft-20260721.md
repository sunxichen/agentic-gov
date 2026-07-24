# SR5 homogeneous-K8 curriculum amendment（草案）

> **状态：`OWNER_APPROVED_AUTHORITATIVE_DOCUMENT_UPDATE_ONLY`**
>
> **仅面向未来（prospective only）。Owner 已批准路线及权威 spec/ticket 更新；本文件仍不是执行授权，也不改写任何历史证据。**
> 本次批准不授权 provider 调用、CUDA、真实 probe、训练、SFT、最终 holdout 访问、提交或推送。
>
> 本草案只提出 SR5/SR7 当前路径的窄修改；不修改已冻结的 SR3 K8/K16 overlay、SR4 回放/预检、SR6 草案、历史 run 或历史裁决。
>
> **Reward 边界更新：** A7 本身仍不实现或改变 reward；但 Wave-1 SR5A failure 后，
> owner 已另行同意 [Phase 6 Reward v3 ADR](../../research-proposal/adr-phase6-grpo-reward-v3-terminal-gated-outcome.md)
> 的前瞻设计：版本为 `phase6_reward_v3_terminal_gated_outcome`。该 ADR 使用
> `R_state`、`R_terminal` 和 `R_complete = R_state * R_terminal`，不表示 v3 已实现、默认启用或获准执行。

## 1. 决策摘要（白话）

当前恢复路线的主要问题不是“训练步数不够”，而是目标桶全败时没有可用的组内学习信号，同时既有 SR5 的 **K=16 训练**会引入额外的 ART（训练后端）组损失权重与保留语义问题。现有 SR5 readiness 已明确：K=16 与 K=8 混训时，K=16 组可能比 K=8 组对 packed loss 贡献更多；目前没有已接受的加权合同来证明这种贡献符合目标配比。因此，在尚未验证“由易到难能否迁移到 Target”前，为 K=16 增加实现、验证和维护，不值得。

本草案采用更小的路线：

- 所有会产生梯度（更新模型）的组一律 **K=8**；
- K=32 只保留给最易 L1 的 `0/8` 决策测试：`0/32` 才可另案提议 SR5C SFT booster；它绝不更新模型，也不参加组损失权重；
- 用 `L1 → L2 → L3 → Target` 的阶梯训练；只把在冻结 K=8 probe 中观测为 `2–6/8` 的任务放入 K=8 梯度训练；
- 只有在 `C15`、`C30` 两个预先冻结的 routing 边界才可换成员；`C50` 只作冻结 evidence evaluation，不产生 P3、C100、continuation 或 CUDA authority；段内不换包；
- Target 一旦在冻结 K=8 probe 中观测为 `2–6/8`，可走普通 K=8 route；已饱和的 L1/L2 (`7–8/8`) 退出梯度，改为监控候选；
- 保持原有训练来源为绝大多数：每步 8 组，其中 1 组 canary（只监控、不产生梯度）和 7 组训练；在冻结 packet/replay horizon 内约 90% 为既有非-curriculum source，约 10% 为 accepted curriculum source。

这不是对 K=16 的科学否定，也不是永久关闭 K=16。它是一个有意的延期：先以同质 K=8 测试课程迁移；若以后需要 K=16，必须重新获得 owner 决定和已接受的生产组损失加权/保留合同。

### 为什么这项窄修改值得保留

| 原始发现 / 现有证据 | 严重性与可能性 | 复杂度权衡 | 结论 |
|---|---|---|---|
| S4 的梯度暴露严重偏向 loan/Finish，curriculum 为 `0/400`；hard-dev 主功效失败。A5 已据此要求目标格子、来源和集中度约束。 | 已发生，且会直接破坏“是否对目标有效”的解释。 | 保留既有 SR4 约束和 90/10 小 curriculum 份额，不另建配额面。 | **必须保留**。 |
| 最易 L1 `0/8` 是全败死区；只有它的 `0/32` 与 `>0/32` 会改变后续动作（能否提议 booster）。 | 已知且高风险：若最易桥接层也未观察到成功，继续 RL 没有可用信号。 | 仅保留这一处 K=32；Target K32 两种结果均不改变本 K8-only 路由，故已删除。 | **保留 L1 K32，删除 Target K32**。 |
| SR5 readiness 的 ART 本地审查指出异质 K 的 K=16 组可能约有双倍 batch/loss 影响；无已接受 weighting contract。 | 直接影响训练目标份额和可复现性；不确定性尚未被证明消除。 | 若现在采 K16，需要生产加权、部分保留、回放和额外测试；远大于先跑固定 K=8 段的成本。 | **当前不采用 K=16 梯度训练**。 |
| 旧 spec 的 15–20 step rolling rescreen 会在训练中换成员。 | 会弱化归因和可重放性；当前没有证据说明必须逐步自动换包才能见效。 | 仅 C15/C30 的固定 routing 边界可换包；C50 只冻结 evidence，且不新增在线机制。 | **改为边界换包**。 |

## 2. 范围、定义与非目标

### 范围

- 仅限当前 SR5/SR7 的 FinishWithRefusal 默认目标和经具体诊断后进入 SR5 的 Escalate 目标；不扩大 task taxonomy。

- **K**：同一 task/group 的独立 rollout 数。K=8 是本路线唯一的梯度 K。
- **Target**：最终要改善的困难任务；**L1/L2/L3**：同一能力从最易到更接近 Target 的三个桥接层。
- **Probe（测试）**：只计算成功数，不更新模型。**梯度训练**：会更新模型。
- **Packet（训练包）**：某一训练段固定的 checkpoint 起点、任务成员、manifest/hash、采样/训练配置、预检和预先写好的决策规则。任务的**来源/provenance**（冻结的 `hard_train_v2`、historical T2、historical T7 hard 或 curriculum）不可因当前**路由/role**（direct RL、curriculum、monitoring）而改名。
- **Harder reserve（更难储备）**：仅当前支持的 task type/tool/schema 的 candidate；每项须通过 golden-chain、policy、formal-family-disjoint、既有 invariant 检查并有冻结 K8 结果。但它不是 effective L1/L2/L3/Target，不进梯度或 packet/P0/P1/P2，也不能仅因 `2–6/8` 计入 curriculum source。只有后续明确、hash-bound 的 packet decision 在既有 A7/SR5B（exact-cell SR5A、K8 route、source/route shares、concentration、lineage、preflight、fail-closed）下才可提名指定 candidate；不设数目，count/IDs/hashes 属 generation/packet artifact；不建 reserve bank、不自动 promotion。
- **C0/C15/C30/C50**：从同一 C0 起点累计训练到 0、15、30、50 个外层 step 的 checkpoint；C15/C30 是下一段成员变更边界，C50 只冻结 checkpoint/probe/评估证据，不产生 P3、C100、continuation 或 CUDA authority。

### 当前 reward/SR5 状态（白话）

- 四个 `FinishWithRefusal` branches 在获得单独的 v3 授权、实现、独立审查及新建、独立持久化、version/config/hash-bound exact-cell SR5A PASS 前，继续 blocked；不得进入 K8、admission、P0/P1/P2、packet 或 training。
- `loan_repayment_query × Escalate` 的 immutable generation-time `sr5a_report` 仍为 `EXECUTED_PASS_PENDING_INDEPENDENT_ACCEPTANCE` 且 `owner_accepted: false`，不得修改或称该 report 已 accepted。generation 后独立 Wave-1 Standards 与 Scientific-Governance reviews 返回 `ACCEPT`，owner 随后只接受该 cell 的 historical v1 exact-cell ordering result；本权威 amendment/ticket 记录的是该 later scoped decision。它只满足对一个另行授权 frozen K8 probe **consideration** 的 narrow reward-ordering prerequisite，绝非 automatic probe qualification，且不是 v3 evidence、packet acceptance、admission 或 training authorization。
- `withdrawal_for_purchase × FinishWithRefusal` 还保留独立的 `NOT_ELIGIBLE_AS_MONOTONIC_LADDER` blocker。A7 的 curriculum/K8 设计及 v3 ADR acceptance 都不解除它，也不构成执行授权。

### 非目标

- 不实现 trainer、sampler、runtime、ART weighting 或自动路由代码。
- A7 本身不实现或改变 reward、verifier、terminal-action ranking audit 范围、task taxonomy、SR2 目标格子/来源/集中度合同、family-disjoint 规则或最终评测规则；Wave-1 failure 后另行冻结的 v3 ADR 仍须单独授权、实现与审查，不能由本草案启用。
- 不修改 `phase6/s4r2_sr5_art_weighting_contract.py`、其测试或其 evidence；不触碰未跟踪的 experiment note 027。
- 不让最易 L1 的 K=32 决策 probe 参与训练、group-loss weighting、来源份额、集中度、AP/AF 或梯度分母；Target K32 已因不改变预先声明的动作而删除。
- 不将 SR6 的 10 step 计入 C0→C50 的功效前缀，也不因本草案自动启动 SR6/SR7/SR8。
- 不在活动段内滚动重筛、自动换成员或访问最终 holdout。

## 3. 旧路线与拟议路线

| 项目 | 当前权威文字的 SR5 路线 | 拟议 homogeneous-K8 路线 |
|---|---|---|
| Target `0–1/8` | `0/8 && >0/32` 曾路由到 L1 + target-bucket K=16；A1-3 对 `1/8` 有 K=16 复检。 | 不进 homogeneous-K8 梯度；训练已接受、更易且在冻结 K=8 probe 中观测为 `2–6/8` 的 L 层。Target K32 已删除：两种结果都不改变本路线动作。 |
| `2–6/8` | 可 direct RL。 | 可作为普通 K=8 梯度成员；route 的改变不改 provenance，curriculum 来源的 Target 仍计 curriculum 10% 来源份额。 |
| `7–8/8` | `7/8` 是 easy canary；现有文字没有把 `8/8` 统一列为监控。 | 都是 monitoring-only；不产生梯度。饱和 L1/L2 可退休或成为 canary 候选。 |
| 成员更新 | 原 D8 是每 15–20 step rolling rescreen（A5-9 已从当前 critical path 降级）。 | 只在 C15/C30 的 routing probe 后换 packet；C50 只冻结证据且不产生 P3/C100/continuation/CUDA authority；活动段固定。 |
| K 的损失语义 | D13/SR5B 的 K=16 boost 需要尚未接受的 ART weighting contract。 | 无混合 K；所有梯度组 K=8，不需要新增 weighting/partial-retention 合同。 |

## 4. K=8 训练与最易 L1 的 K=32 决策 probe：严格分开

| 操作 | 触发 | 是否更新模型 | 是否进入组损失/训练份额 | 目的 |
|---|---|---:|---:|---|
| K=8 梯度组 | 仅已接受的 effective task/L 层，且在冻结 K=8 probe 中观测为 `2–6/8`；不含 harder reserve | 是 | 是 | 从同组成功与失败中学习。 |
| K=8 routing probe | C0、C15、C30；C50 另作冻结的候选评估证据 | 否 | 否 | 用冻结的 routing panel 决定下一段成员，不能使用 hard-dev 或 final holdout。 |
| K=32 决策 probe | **仅**最易 L1 K=8 为 `0/8` | 否 | 否 | `0/32` 才可提议 SR5C；`>0/32` 则不提议 booster。 |
| K=16 梯度或训练 | 不在本 amendment 路线中 | 否 | 否 | D13 的 boost 对该未来路线延期；不得暗中启用。 |

Target K32 曾被考虑，但 `0/32` 和 `>0/32` 都只会令 Target 留在梯度外，不能选择不同的预先声明动作；依比例原则已删除。未来只有 K32 能选择一个不同且预先冻结的行动时，才可另案重开。最易 L1 的 K32 保留，因为它仍决定能否提出 SR5C。

## 5. C0 → C15 → C30 → C50 时间线与不可变 packet

```text
C0：冻结基线和统一 K=8 probe
 │  形成 packet P0（C0→C15）；P0 内不改成员、不改规则
 ├─ 训练 15 steps ─► C15：统一 K=8 probe，冻结 P1
 │                                  │
 │                                  └─ P1（C15→C30）内不改成员、不改规则
 ├─ 再训练 15 steps ─► C30：统一 K=8 probe，冻结 P2
 │                                  │
 │                                  └─ P2（C30→C50）内不改成员、不改规则
 └─ 再训练 20 steps ─► C50：统一 K=8 probe + 已冻结的开发功效/安全检查
```

- C0 probe 先确定 P0：只训练在冻结 K=8 probe 中观测为 `2–6/8` 的 L1 或其他可学 L 层；Target `0–1/8` 不进梯度，也不做 Target K32。
- C15、C30 是唯一的 routing/晋级/退休与下一 packet 冻结点。C50 只冻结 checkpoint 与开发 evaluation evidence；它不产生 P3、C100、continuation 或 CUDA authority。
- 每一新 packet 都必须绑定前一 checkpoint 的 lineage，冻结精确 manifests/hashes、采样参数、deterministic preflight、预期 AP/AF、source shares 与 route-role shares；任一份额/target/concentration/exposure 检查不符即 fail closed。来源不可因 route promotion 重标。
- 每个受影响 SR5 target cell 的 L-level/Target packet，均须先有同 cell、已接受且 reward-version/config/hash-bound 的窄 SR5A terminal-action ranking **PASS**；missing/not-run 和 FAIL 都 fail closed。四个 `FinishWithRefusal` cells 只能使用单独授权、实现、独立审查后新建并独立持久化的 v3 PASS；历史 v1/v2 evidence 不能替代它。该要求不扩大 SR5A 范围。
- C0/C15/C30 routing probes 只用冻结 training tasks 或独立冻结 routing panel；每 packet 记录 panel IDs/hashes、角色及其与 hard-dev、未生成 final holdout 的 formal-family disjoint 断言。hard-dev 保留给 C50 的冻结 candidate evaluation/continuation 角色。
- 每步仍为 8 组：1 个 non-gradient canary + 7 个训练组。约 90/10 和 `hard_train_v2` 50%、historical T2 25%、historical T7 hard 15%、curriculum 10% 是在每个冻结 packet/replay horizon 内按容差审计的来源计划，不要求单一 seven-group step 精确实现；仅可由另一个已接受 amendment 改变。

### SR6 与此时间线的关系

SR6 仍是单独的、从 C0 起点出发的 10-step 机械验证：它只验证真实 trainer 下的 sampler、路由、暴露和安全契约。它不是功效实验，**不得**被当作 C0→C50 的前 10 步，不得产生 C10→C15 的续跑关系，也不得因为通过 SR6 自动接受任何 C0→C15 packet。SR7 的 C0→C50 功效序列另行从冻结的 C0 开始。

## 6. 每个边界的路由表

以下表在 C0/C15/C30 routing probe（以及 C50 的冻结证据）后，对每个 L 层和 Target 独立应用；同一 packet 内不得重判。`2–6/8` 均指**在冻结 K=8 probe 中观测到**的成功数，不声称额外复制后的稳定性。

| 观察结果 | L1/L2/L3 的下一段路由 | Target 的下一段路由 | K=32 / SFT 处理 |
|---|---|---|---|
| `2–6/8` | 作为已接受 curriculum，按其 immutable curriculum provenance 进入下一段来源份额。 | 可用 direct-K8 **route**；仅原本属冻结非-curriculum source 的任务可占 direct/core 来源份额，curriculum 来源的 Target 仍计 curriculum 10%。 | 无 K boost。 |
| `7–8/8` | monitoring-only；退休或转 canary 候选，不进梯度。 | monitoring-only；不进梯度。 | 不做 K32 或 K16 来“挽回”梯度资格。 |
| `0–1/8` | 不进 homogeneous-K8 梯度；若有更易、已接受且观测为 `2–6/8` 的层则使用它，否则停止该分支。 | 不进 homogeneous-K8 梯度；继续训练更易、已接受的 L 层（若存在）。 | 不做 Target K32；不走 A1-3 K=16 复检。 |
| 最易 L1 `0/8` 且 K32 `>0/32` | L1 仍不进梯度；停止该 L1 分支。 | Target 留在梯度外。 | 不自动 SFT。 |
| **最易 L1 `0/8` 且 K32 `0/32`** | 停止该分支的 RL curriculum。 | Target 留在梯度外。 | **唯一可以提出 SR5C SFT booster 的情形**；仍需单独 owner 授权、独立 packet 与原有双基线规则。 |

在 C50，仅作以下 frozen evidence handling：

| C50 结果 | 后续处理 |
|---|---|
| Target 在冻结 K=8 probe 为 `2–6/8`，且**全部** H=50 scale-contract 条件通过 | C50 仅冻结证据，不产生 P3、C100、continuation 或 CUDA authority。任何日后独立的 C50→C100 proposal 仍须冻结 SR2 candidate-selection rule 选出的 accepted hard-dev checkpoint、checkpoint-bound retention/eligibility artifact、全部安全/运营/暴露/集中度 gate 及 owner-recorded continuation justification；它不由 C50 自动创建。 |
| curriculum 有改善，但 Target 仍为 `0–1/8` | 停止该分支；如需新 bridge，另提 prospective proposal，不得静默启用 K=16。 |
| 最易 L1 仍为 `0/32` | 仅可**提议** SR5C booster；不等于已授权执行。 |
| 任何 packet、lineage、预检或安全/运营 gate 不通过 | fail closed，保留最后接受 checkpoint；不在活动 packet 内补丁或换成员。 |

## 7. 不变的数据份额与治理边界

1. **组结构不变**：每个 outer step 选 8 组；1 个 canary 只选择/审计、不进梯度；剩余 7 组才计训练组。
2. **来源与路由分离**：来源/provenance 是不可变字段：`hard_train_v2` 50%、historical T2 25%、historical T7 hard 15%、accepted curriculum 10%。direct RL/curriculum/monitoring 是当前 route-role，不可重标来源；curriculum 生成的 Target 即使走 direct-K8 route，仍计 curriculum 来源份额。只有原属冻结非-curriculum source 的任务可占 direct/core 来源份额。
3. **按 packet 审计**：约 90% direct/core、10% curriculum 及 50/25/15/10 在每个冻结 packet/replay horizon 按容差执行，而非每七组逐步精确取整。preflight 必须同时报告 source shares 和 route-role shares，任一不符 fail closed；不得以额外 core 静默填补 curriculum。
4. **既有约束继续有效**：SR2 的 target-cell 范围、ABF×Finish canary-only 例外、formal-family/concept concentration、contrast-pair atomicity、routing-panel 与 hard-dev/final 的 family-disjoint、预期 AP/AF 与安全规则不因本草案放松。
5. **每段重新审计、段内不重写**：P0/P1/P2 需要 checkpoint lineage、精确 manifest/hash、deterministic preflight 和 exposure/concentration 检查；C50 只冻结证据。已执行前缀和已接受历史 evidence 均不可重写或重新解释。

## 8. 采用、延期与暂不采用的决策表

| 决策 | 状态 | 理由 | 以后重新打开所需证据 |
|---|---|---|---|
| homogeneous K=8 梯度训练 | **现在采用** | 消除异质 K 的未解决 group-loss 权重/保留风险，最小化实现面。 | 不适用；除非另提改变 K 的 amendment。 |
| 最易 L1 K=32 决策 probe | **现在采用** | 仅它的 `0/32` 与 `>0/32` 选择不同动作：能否提议 SR5C；不碰训练语义。 | 若不再改变预先声明的 booster 决策，删除。 |
| L1→L2→L3→Target，C15/C30 routing 边界 + C50 evidence boundary | **现在采用** | 以少量固定切换验证迁移，避免在线滚动机制；C50 不换成员。 | 若多段证据显示固定 routing 边界总是错过有效迁移窗口，可提议不同边界；需仍可重放的 packet 合同。 |
| 每段固定 packet | **现在采用** | 保留归因、可重放和历史前缀不可变性。 | 只有证明固定段造成实质且反复的容量/安全问题，并有更简单可审计替代方案时才讨论。 |
| Target 在冻结 K=8 probe 为 `2–6/8` 后进入 K=8 route | **现在采用** | Target 已有组内差异，训练目标回到真正困难任务；route promotion 不改变来源份额。 | 若 frozen probe 与真实训练 K=8 信号系统性不一致，需先做独立 RCA。 |
| existing direct/core 维持绝大多数 | **现在采用** | 直接回应 S4 的暴露失衡，同时避免 curriculum 独占更新。 | 只有新的 exposure/efficacy 审计证明 90/10 与已接受 SR2/SR4 gate 不可兼容时，才以独立 amendment 调整。 |
| mixed K8/K16 梯度训练 | **延期，不是科学否定** | 还没检验 curriculum transfer；ART weighting、partial-retention 与目标份额语义的实现/测试/维护成本不成比例。 | owner 新决定 + 已接受的生产 group-loss weighting/retention contract + 独立测试和 packet/preflight 证明。 |
| 一个固定 curriculum packet 跑满 50 steps | **不优先采用** | 早期 L 层可能饱和，会浪费固定 10% curriculum 份额。 | 证据显示 L 层在完整 50 step 内稳定不饱和，且固定包比边界切换更简单可靠。 |
| 每 step 或全自动 rolling membership | **不采用** | 会削弱复现、扩大 runtime 复杂度；当前问题不需要为此增加在线系统。 | 多段固定边界 run 显示持续 AP 饱和或 target-quota erosion，且有预先审计的最小替代方案和 owner 批准。 |
| Target K32 诊断 | **不采用（已删除）** | `0/32` 与 `>0/32` 都不改变本 K8-only 路由，复杂度不值得保留。 | 仅当它能选择一个不同、预先冻结且科学上合理的动作时，另案重开。 |
| 立即 SR5C SFT booster | **条件禁止** | 先测试较低成本的 K=8 curriculum transfer；SFT 会改变基线与归因。 | 仅当最易 L1 在冻结 K=32 probe 仍为 `0/32`，并由 owner 单独授权 booster packet、验证和双基线报告。 |

## 9. 已完成的权威文字更新（精确条款）

Owner 已批准并完成 A7/spec/ticket 的 prospective 文档更新；下表记录其精确映射。历史裁决不追溯变更，且该更新仍不授权执行：

| 权威位置 | 需要替换/澄清的文字 |
|---|---|
| Spec **D2** | 仅对**未来本 SR5/SR7 homogeneous-K8 route** supersede `pass@8=0 && pass@16/32>0 → K boost` 与 `pass@32=0 → booster` 的自动路由；`0–1/8` 留在梯度外，只有最易 L1 的冻结 K32 `0/32` 可另案提议 SR5C。保留 D2 的历史理由、证据和既往 run 不变。 |
| Spec **D5** | 仅对该未来 route supersede Target/Escalate `pass@8=0` 自动追加 K32；K32 只保留给最易 L1 `0/8`，因为它选择是否可提议 SR5C。保留 D5 的历史理由、证据和既往 run 不变。 |
| Spec **D13** | 对**未来本 SR5/SR7 homogeneous-K8 route**明确 supersede `pass@8=0 && pass@32>0` 的 Escalate-only K=16 boost；保留 D13 的历史理由、证据和历史适用性，不宣称 K=16 被科学否定。K16 仍须新 owner 决定及 accepted weighting/retention contract 才能重开。 |
| Spec Amendment **A1-3** | 保留 `2 <= success_count <= 6` 为 homogeneous-K8 的唯一梯度资格；将 `7–8/8` 统一为 monitoring-only；将 `0–1/8` 排除在该路线的梯度外。停用“`s=1` 先过 K=16 复检、成功则留 core”的 SR5/SR7 当前路径适用性，不影响历史 A1-3 结论。 |
| Spec Amendment **A5-2**（适用） | 澄清 1/8 canary 非梯度；其余训练组的约 90/10 和 50/25/15/10 是 immutable source 的 packet/replay-horizon 份额。route-role 不改来源；两类份额均须 preflight，通过前不得执行。 |
| Spec Amendment **A5-4** | 保持 FinishWithRefusal 默认优先和经诊断 Escalate 范围，但改为：冻结 K8 probe `2–6/8` 可进 K8 route，`7–8/8` 仅监控，`0–1/8` 不进梯度；删除 Target K32→K16 路由。最易 L1 `0/32` 才可提议 booster。 |
| Spec Amendment **A5-9** | 明确 rolling rescreen 不在此路线：仅 C15/C30 routing boundary 可换 packet，C50 只冻结证据；活动段不得在线换包。A7 自身不改 reward；已发生的 Wave-1 SR5A failure 由独立 prospective v3 ADR 冻结，仍需单独授权、实现与审查。 |
| Ticket **SR5A** | 对每个受影响 cell，已接受且 reward-version/config/hash-bound 的 exact-cell 窄 terminal-action ranking **PASS** 是 L-level/Target packet 被接受或执行的前提；四个 `FinishWithRefusal` cells 需要新建、独立持久化的 v3 PASS，missing/not-run/FAIL 均 fail closed，不扩大审计范围。 |
| Ticket **SR5B. Curriculum and K routing** | 删除 Target K32 与 target-bucket K16；补入 L1→L2→L3→Target、冻结 K8 probe `2–6/8` 梯度、`7–8/8` 监控、`0–1/8` 非梯度、最易 L1 K32 决策及 C15/C30 固定 packet 边界。 |
| Ticket **SR5C** | 触发条件收紧为“最易 L1 的冻结 K32 probe 为 `0/32`”；仍须单独 owner 授权，保留 verifier、安全、old-val 与 dual-baseline 要求。 |
| Ticket **SR6** | 明确 SR6 是独立 C0-based 10-step 机械验证；不计入、不复用为 C0→C50 功效前缀，且其通过不自动改变 curriculum 成员。 |
| Ticket **SR7** | 具体化为 C0→C15→C30→C50 三段，P0/P1/P2 固定，C15/C30 才 routing；C50 只冻结 evidence，不产生 P3/C100/continuation/CUDA authority。任何日后独立 C50→C100 proposal 还须通过全部 H=50 scale-contract retention/eligibility、冻结 SR2 candidate selection、accepted hard-dev checkpoint 与 owner continuation justification。 |

`prospective_doubling_scale_contract.json` 的 50→100 总步数、accepted checkpoint continuation、H=50 checkpoint-bound retention/eligibility、冻结 SR2 candidate selection、历史前缀 append-only 和 SR6 一般治理规则均不改；但 SR6 的“reuse”不得与本草案的“不得计入功效前缀”混同。

## 10. Owner 确认后的开发顺序（仍需逐项执行授权）

1. 将本草案批准的决定写成权威 spec/ticket 的 prospective amendment；记录 owner 确认和适用范围。
2. 对四个 `FinishWithRefusal` branches，先单独授权 v3、完成实现与独立审查，并取得新建、独立持久化、version/config/hash-bound exact-cell SR5A PASS；之后才可为它们形成 L1/L2/L3/Target 候选或 K8 routing packet。`loan_repayment_query × Escalate` 依本节所记 immutable-report / later scoped-acceptance chronology，只满足 separately authorized frozen K8 probe **consideration** 的窄 prerequisite，不自动取得 probe qualification，也不是 v3 evidence、packet acceptance、admission 或 training authorization；purchase-FWR 的独立 ladder blocker 仍须保留。
3. 仅在上述适用 SR5A prerequisites、packet review 与另行授权后，执行 C0 的 K8 routing probe；最易 L1 为 `0/8` 时才执行其 K32 决策 probe。先接受有效 evidence，后冻结 P0。
4. 为 P0/P1/P2 分别完成 deterministic preflight、source shares 与 route-role shares、目标格子/浓度/暴露/AP-AF 检查和 packet review；不得重标来源或以 core 填补 curriculum。
5. 另行授权后，SR6 只做独立 10-step 机械验证；SR7 按 P0→C15、P1→C30、P2→C50 执行。每段结束后冻结 checkpoint 与 routing evidence，才允许建立下一段 packet。
6. C50 只冻结 checkpoint/probe/hard-dev evidence，不产生 P3、C100、continuation 或 CUDA authority。任何日后独立的 C50→C100 proposal 仍须完整 H=50 contract（SR2 selection、accepted hard-dev checkpoint、retention/eligibility artifact、全部 gates）和 owner-recorded continuation justification。

## 11. 明确停止条件

立即 fail closed、停止当前分支或拒绝下一 packet，且不在运行中补丁，若出现任一情况：

- owner 未确认本 amendment，或未单独授权相应 provider/CUDA/probe/training/SFT 工作；
- 任一 packet 缺 checkpoint lineage、精确 manifests/hashes、routing-panel IDs/hashes/family-disjoint 断言、deterministic preflight、source/route-role shares、exposure/concentration 或预先写明的路由；
- 受影响 cell 缺 accepted、reward-version/config/hash-bound exact-cell SR5A PASS，或其 audit 为 missing/not-run/FAIL；四个 `FinishWithRefusal` cells 若未先完成单独授权的 v3 implementation、independent review 与新建、独立持久化的 v3 PASS，也必须停止；
- 活动段试图改成员、来源比例、K、最易 L1 K32 的非训练性质或基本训练/监控比例；
- curriculum 10% 不存在、被额外 core 静默填补，或既有 SR2/SR4 的 target/source/concentration/AP-AF/family-disjoint gate 不通过；
- K=16 或混合 K 梯度被激活，或 L1 K32 被计入模型更新、损失、配额或梯度分母；
- 最易 L1 `0/32` 前就启动 SFT；或任何 booster 没有单独 owner 授权及双基线合同；
- C50 时 Target 仍 `0–1/8`：停止该分支；新 bridge 只能另提 prospective proposal，不转 K16；
- 任一 H=50 retention/eligibility、冻结 candidate selection、机械、安全、格式、hard-violation、旧 val 或冻结开发功效 gate 不通过；
- 需要最终 holdout、reward 改动、source/concentration 合同改动、sampler/runtime 语义改动或新 task taxonomy：另提 amendment，不借本草案绕过。

## 12. Owner 确认块

Owner 已确认以下决定并授权写入权威 spec/ticket；该确认仍不自动授权任何执行资源。

- [x] 在当前 SR5/SR7 路径，所有**梯度**组均为 K=8；不做 mixed K8/K16 gradient training。
- [x] K=32 只用于最易 L1 K8 `0/8` 的 SR5C 决策；永不更新模型、进入损失或改变训练份额。Target K32 因无不同预先声明动作而删除。
- [x] 采用 L1→L2→L3→Target，且只让冻结 K8 probe `2–6/8` 进入梯度、`7–8/8` 只监控、`0–1/8` 留在梯度外。
- [x] 每个受影响 SR5 cell 的 curriculum/Target packet 都以 accepted、reward-version/config/hash-bound exact-cell SR5A PASS 为前提；四个 `FinishWithRefusal` cells 只能以新建、独立持久化的 v3 PASS 满足该条件，missing/not-run/FAIL 均 fail closed。
- [x] 采用 C15/C30 routing 边界与 C50 evidence boundary；P0/P1/P2 固定，不做每步/自动 rolling membership；routing probes 与 hard-dev/final panels family-disjoint。
- [x] 保持每步 8 组（1 non-gradient canary + 7 training），以及在冻结 packet/replay horizon 审计的约 90/10 和原 50/25/15/10 immutable source plan；route promotion 不重标来源。
- [x] SR6 是独立 C0-based 10-step mechanical validation，不计入 C0→C50 efficacy prefix；C50 只冻结证据，不产生 P3/C100/continuation/CUDA authority；任何日后独立 C100 proposal 还须全部 H=50 contract、accepted hard-dev checkpoint 和 owner continuation justification。
- [x] 先更新权威 spec/ticket；每个 provider/CUDA/probe/training/SFT 行动仍需单独明确授权。

**Owner 批准记录：** 权威文档更新已授权。

**执行授权：** 未授予。

## 参考的现有证据（只读）

- `phase6/spec/spec-phase6-tier1-tier2-rl-effectiveness-20260709.md`（尤其 A1-3、A5-2、A5-4、A5-9）
- `phase6/tickets/tickets-phase6-s4r-target-aligned-recovery-20260719.md`（尤其 SR5B、SR5C、SR6、SR7）
- `phase6/artifacts/s4r_scale_protocol_evidence/prospective_doubling_scale_contract.json`
- `phase6/artifacts/s4r2_sr4_amendment_evidence/sr4_pre_run_exposure_report.json`
- `phase6/s4r2_sr5_readiness.py`
- `phase6/artifacts/s4r2_sr5_dev_evidence/sr5_readiness_packet.json`
- `docs/experiment-notes/027-phase6-sr5-k8-curriculum-checkpoint-probe-and-scaling-20260721.md`（未修改、仅作讨论背景）
