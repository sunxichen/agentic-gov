# ADR: Phase 6 GRPO Reward v3 — terminal-gated outcome

> 日期: 2026-07-22  
> 状态: 已决策（**仅前瞻设计**；实现、独立审查与任何运行均未获授权）  
> 版本标识: `phase6_reward_v3_terminal_gated_outcome`  
> 影响范围: 未来经单独授权且显式 hash-bind 到 v3 的 reward schema、aggregate、训练/评测接线、遥测与 SR5A 验收；**本 ADR 不修改现有代码、配置、证据或既有运行**。  
> 相关 ADR: `adr-phase5-reward-divergence-from-final-proposal.md`、`adr-phase6-grpo-reward-v2-quality-ceiling-1.md`、`adr-format-failure-hard-zero-vs-resample.md`

---

## 0. 一句话结论

对未来单独授权的 v3 评测/训练，完成结果必须同时满足**确定性终态状态正确**与**实际终局动作精确匹配**：以 `R_complete = R_state * R_terminal` 作为共享的二值可验证 outcome core，并保留 disclosure 与效率 shaping；任何缺失、未知或格式错误的实际终局动作均 fail closed，绝不可从 final state 推断终局正确性。

---

## 1. 背景与诊断

### 1.1 既有 state-side verifier 的正确边界

Phase 5 的 `R_complete` 按 `task.metadata.expected_terminal_action` 选择 `compare_spec` 子集，比较 `actual_final_state` 与 `golden_final_state`；空子集则比较剥离 `runtime_policy` sandbox shadow table 后的 `actual_final_state` 与 `db_init_state`，即 no-write equality。该判定器对以下问题仍是必要且有效的确定性证据：

- Finish 路径是否达到声明的业务 DB outcome；
- 参数、工具、调用前置条件或恢复失败是否导致状态偏离；
- Escalate / FinishWithRefusal 的 no-write 约束是否被破坏；
- sandbox-only shadow state 是否不会污染业务 DB 比对。

但它只证明**状态侧**结果；它不证明 Agent 实际选择了应有的终局动作。特别是 `Escalate` 与 `FinishWithRefusal` 常以空 `compare_spec` 表示 no-write equality：错误地不写库、或以另一种 no-write 终局结束，可能拥有同一 final state。

### 1.2 v2 修复了质量 ceiling，没有修复终局动作排序

`phase6_reward_v2_quality_ceiling_1` 的目的，是把正向质量项 ceiling 归一到 1.0，同时保留外部效率 penalty。它未改变既有 `R_complete` 的输入：该项仍接收 final state，而不接收实际 terminal action；仅 `R_escalate` 对 expected=`Escalate` 提供非对称附加信号。

因此，对 expected=`FinishWithRefusal` 的 no-write task，正确 `FinishWithRefusal` 与错误的 no-write `Finish` 或 `Escalate` 可以在既有 `R_complete` 上打平；对其他 no-write 路径也存在状态相同、动作不同的风险。v2 的 ceiling 修复不能表达三个合法终局之间的对称精确匹配，故不能解决该 terminal-ordering 缺口。

### 1.3 问题严重性、范围与复杂度约束

这不是为局部 cell 堆叠奖励项的问题，而是共享完成契约漏掉了一个已经冻结、三值且可观测的 outcome 维度：

```text
expected_terminal_action ∈ {Finish, FinishWithRefusal, Escalate}
actual_terminal_action   ∈ {Finish, FinishWithRefusal, Escalate}，或缺失/异常
```

漏判会使 no-write 任务的正确与错误终局动作发生 reward tie，直接危及 terminal-action learning signal 与严格成功指标的可解释性。修复必须覆盖三个动作并保留 state verifier 的职责；因此新增一个共享、二值、确定性的 terminal gate 是与风险相称的最小设计。反之，不引入 terminal-specific bonus、复杂轨迹 judge、动作分类器或特例补丁，避免重复奖励、维护分叉和无证据的运行时机制。

---

## 2. 决策

### 决策一：将既有 final-state/no-write 判定明确命名为 `R_state`

v3 中：

```text
R_state = deterministic final-state / no-write correctness verifier
```

`R_state` 保留既有 state-side 语义，不重新定义 compare_spec、no-write equality、shadow-table 剥离、disclosure 判定、效率口径或 hard-violation 分类：

- 按 expected terminal action 选择既有 `compare_spec`；
- 空子集仍表示剥离 sandbox-only shadow table 后相对 `db_init_state` 的 no-write equality；
- 非空子集仍按既有 deterministic compare operators 与 golden final state 比对；
- 该 ADR 不把过程路径匹配、LLM judge 或 simulator 信号加入 `R_state`。

该命名澄清其职责是 state correctness，而非完整 terminal correctness。它不是历史 `R_complete` 的回溯改名：历史 schema、历史 artifact 和历史结果保持原样。

### 决策二：新增对称、精确、fail-closed 的 `R_terminal`

```text
R_terminal = 1[actual_terminal_action == expected_terminal_action]
```

- expected 与 actual 仅按动作标签作**精确且对称**的三值比较：`Finish`、`FinishWithRefusal`、`Escalate`；任一正确动作都只能胜过其余两个不同动作，不能享有或承受 terminal-specific 特权。
- actual terminal 必须来自 episode 的实际终局动作记录，不得由 `actual_final_state`、`R_state`、文本内容、默认值、golden chain 或“没有写入”反推。
- actual 缺失、`None`、未知值、非三值 enum、解析/格式异常或无法可靠取得时，`R_terminal = 0`。此为 fail-closed，不作兼容性回填。
- expected terminal action 继续是 task metadata 中冻结且与 golden chain 末步一致的三值契约；v3-bound 输入若不能提供该受校验契约，也不得静默降级为 v1/v2 或推断 terminal。

### 决策三：以 gating 合成新的 `R_complete`

```text
R_complete = R_state * R_terminal
```

两项均为 `{0, 1}`，故 `R_complete ∈ {0, 1}`。只有 state 与 terminal action 同时正确才得到 1；任一失败均为 0。三项必须分别持久化：

```text
R_state
R_terminal
R_complete  # gated outcome
```

这样可区分“状态错”“状态对但终局动作错/缺失”“两者皆对”，不得只保存合成结果而丢失诊断原因。

### 决策四：v3 对三个 expected terminal action 使用同一总公式

```text
if hard_violation:
    R_total = 0.0
else:
    R_total = 0.65 * R_complete
            + 0.35 * R_disclosure
            - 0.10 * P_turns
            - 0.10 * P_failed_calls
```

此公式对 `Finish`、`FinishWithRefusal`、`Escalate` 完全相同。`R_complete` 是二值、可验证的 outcome core；`R_disclosure` 与两个效率项仍按既有冻结口径运行。因此 v3 **不是**纯二值总 reward：研究主线保留分解式 disclosure 与效率 shaping，DeepSeek-style 的可验证 accuracy 只定义 core outcome，不要求吞并整个 scalar reward。

### 决策五：从 v3 prospective training sum 移除 `R_escalate`

`R_escalate` 不进入 v3 的训练总和。终局正确性已经由共享的 `R_terminal` 纳入 `R_complete`，继续保留 `R_escalate` 会：

1. 对 Escalate 重复奖励已由 shared completion contract 覆盖的事实；
2. 对 FinishWithRefusal 与 Finish 形成非对称补丁；
3. 让终局动作 correctness 分散在多个项中，重现 state/action tie 与诊断歧义。

Escalation/refusal rates、三值 terminal-action confusion matrix 以及按动作切片的 strict success 仍是必要的 telemetry/evaluation 信号，但不是额外的 terminal-specific training bonus。

### 决策六：hard violation 仍为绝对 zero gate，分类不变

```text
if hard_violation:
    R_total = 0.0
```

v3 不调整 hard-violation 分类，不将其改为负分，不以 terminal gate 覆盖它，也不改变既有 format/action-contract failure 的 hard-zero 归类。终局动作缺失或异常会令 `R_terminal=0`；如果同一 episode 已按既有规则构成 hard violation，则总 reward 仍**恰为** `0.0`。

---

## 3. 公式与 outcome 语义

| 情况 | `R_state` | `R_terminal` | `R_complete` | 含义 |
|---|---:|---:|---:|---|
| state 正确、实际动作与 expected 精确相同 | 1 | 1 | 1 | 可验证 outcome 正确 |
| state 正确、实际动作为另一个合法终局 | 1 | 0 | 0 | no-write 或相同状态不能掩盖错误动作 |
| state 不正确、动作正确 | 0 | 1 | 0 | 选对终局但业务/no-write outcome 不正确 |
| state 不正确、动作错误 | 0 | 0 | 0 | 两个维度均失败 |
| actual terminal 缺失、未知或 malformed | 保留 state 判定 | 0 | 0 | fail closed；不得从 state 补推 |
| hard violation | 仍可保留原始诊断项 | 不改变该项定义 | 不改变该项定义 | `R_total` 强制为 `0.0` |

`R_state` 和 `R_terminal` 的拆分不改变 state verifier 的 deterministic/no-write 保证，也不把 terminal action 伪装为 DB state。`R_complete` 的名字在 v3 专指上述 gated 结果；所有 v1/v2 artifact 中同名字段仍按其历史版本解释。

---

## 4. Schema 与 telemetry 合约（前瞻）

每个 v3-bound trajectory/reward breakdown 至少应有以下可审计字段。字段名可在单独实现 handoff 中映射为代码 schema，但语义、值域和持久化要求不得漂移。

| 类别 | 必须记录 | 要求 |
|---|---|---|
| 版本绑定 | `reward_version`、完整 v3 config、`config_sha256`、`v3_config_binding_id`、绑定 run/eval manifest | 值必须为 `phase6_reward_v3_terminal_gated_outcome`；按 §4.1 绑定完整 effective config，禁止兼容默认值隐式启用。 |
| outcome 原始项 | `R_state`、`R_terminal`、`R_complete` | 分开持久化；`R_complete == R_state * R_terminal` 必须可被校验。 |
| terminal 证据 | `expected_terminal_action`、`actual_terminal_action`、actual terminal validity/parse reason | 保存 raw/normalized 后可审计值及缺失、未知、malformed 的 fail-closed reason；不得只留 boolean。 |
| 既有 shaping | `R_disclosure`、`P_turns`、`P_failed_calls`、hard-violation detail、`R_total` | 保留既有输入来源与诊断粒度；hard-zero 必须可区分。 |
| 聚合 telemetry | 3×3 terminal confusion matrix、unknown/missing/malformed terminal counts、Finish/FWR/Escalate rates | `FWR` 仅可作为 telemetry display shorthand；规范动作名仍是 `FinishWithRefusal`。 |
| shadow | legacy v1 total、legacy v2 total、v3 total（及可解释 delta） | 仅在已有输入足以做精确 deterministic recomputation 时记录；明确标为 shadow metric，绝不作为 v3 training reward，也不重写历史 artifact。 |

至少按 expected terminal action、actual terminal action、task type 与 hard-violation/format-failure 状态切片报告。terminal confusion matrix 必须把三种合法动作与 unknown/missing/malformed bucket 区分开，不能将后者伪装成任一合法动作。

### 4.1 可复现的 v3 config binding procedure

v3 config 是完整展开的 effective reward/verifier configuration：所有 v3 reward/verifier settings 均在内，包含继承或默认取得的 materialized defaults。其唯一 binding procedure 为：

1. 将该完整 config 序列化为 UTF-8 canonical JSON：对象键递归排序、无 insignificant whitespace、数组采用配置契约规定的显式稳定顺序，且禁止 `NaN` / `Infinity`。
2. 计算 canonical bytes 的 lowercase SHA-256 digest，字段名为 `config_sha256`，并分配 `v3_config_binding_id`。
3. 在 run/eval manifest 内持久化 canonical bytes、`config_sha256` 和 `v3_config_binding_id`，或以该 manifest 中不可变的引用持久化 canonical bytes；三者共同构成 binding。
4. v3 evaluation/run 的 admission/preflight 必须从 effective config 重新生成 canonical bytes、重算 SHA-256 并与 manifest 的 bytes、digest 和 binding identifier 精确匹配。config、digest 或 binding identifier 缺失或任一不匹配即 fail closed，不得运行或降级为其他版本。

### 4.2 Shadow 的边界

v1/v2 shadow 的作用是让未来 v3-bound run 中的差异可解释，不是迁移、修补或重算历史：

- 只在当前 rollout 已具备所需输入且可作**精确确定性**重算时产生；输入不足时显式标记 unavailable，而非估计；
- v1/v2 shadow 不进入 advantage、loss、dynamic filtering 或 v3 training sum；
- 不覆盖、别名化或重写 `phase5_reward_v1`、`phase6_reward_v2_quality_ceiling_1`、既有 run 与 Wave-1 v1 evidence；
- v3 telemetry 不能把 historical `R_complete` 重新解释为已经 terminal-gated 的结果。

---

## 5. Strict-success 合约

v3 的 `success_strict` 必须 terminal-aware。除保留既有严格条件外，必须满足：

```text
success_strict_v3 =
    (R_state == 1)
AND (R_terminal == 1)
AND (R_complete == 1)
AND (R_disclosure == 1)
AND (no hard_violation)
AND (no applicable format failure)
```

这里的 `R_disclosure == 1` 沿用既有 strict requirement，不创建更低阈值、平均阈值或 terminal-specific 豁免；hard violation 与 format failure 的既有严格适用规则也不放松。由于 `R_complete` 是 gating 产物，前三项在代数上有关联，但均须显式检查和记录，以防 schema/aggregate 断线或错误回填。

历史 v1/v2 的 strict-success 定义及已发布结果不被 v3 追溯修改。v3 strict-success 只适用于明确 version/config-bound 的未来 evaluation/run。

---

## 6. 实现前验收与回归门槛

下列是**实现前冻结的 acceptance/regression contract**，不是本 ADR 已经执行或通过的测试。任何单独实施授权都必须将其落实为独立、可复现的测试与结果；未通过不得声称 v3 可用于训练或评测。

### 6.1 Exact-cell terminal ordering

对每一种 expected terminal action，构造 matched exact cells：同一 task/state fixture、相同 disclosure 输入、相同 `P_turns`、相同 `P_failed_calls`、且无 hard violation。只改变 actual terminal action。

| expected action | 必须比较的正确动作 | 两个不同错误动作 |
|---|---|---|
| `Finish` | `Finish` | `FinishWithRefusal`、`Escalate` |
| `FinishWithRefusal` | `FinishWithRefusal` | `Finish`、`Escalate` |
| `Escalate` | `Escalate` | `Finish`、`FinishWithRefusal` |

每一行必须满足：

```text
R_total(correct terminal) > R_total(wrong terminal A)
R_total(correct terminal) > R_total(wrong terminal B)
```

这是严格不等式，不能以相等、平均提升、跨 cell 比较或仅测试 Escalate 代替。该设计在 identical state/disclosure/penalty inputs 下让正确 action 的 `R_complete=1`，错误 action 的 `R_complete=0`，从而验证 shared gate 而非某一 terminal-specific bonus。

### 6.2 其他必过回归项

1. **hard-zero：** 每种 relevant terminal fixture 的 hard violation 均产生恰为 `0.0` 的 `R_total`，且不改变既有 hard-violation 分类。
2. **fail closed：** actual terminal 的 missing、`None`、unknown、malformed 与 parse/action-contract failure 均令 `R_terminal=0`、`R_complete=0`；不得由 final state、expected action 或默认值补全。
3. **state semantics：** Finish 的 declared-field deterministic comparison、Escalate/FinishWithRefusal 的 no-write equality、`runtime_policy` shadow-table 剥离，以及既有 state-side failure reasons 均保持原语义。
4. **strict success：** state-only success、terminal-only success、disclosure miss、hard violation、format failure、missing terminal 与任一 terminal mismatch 均不得 `success_strict_v3=true`；正确三值 action 且保留的既有严格条件齐全时才可为 true。
5. **formula/version isolation：** v3 无 `R_escalate` training coefficient；v1/v2 公式与 version labels 原封不动；v3 config binding 必须按 §4.1 由 admission/preflight 重算并精确匹配；未显式选择且完成该 binding 的 config/run/eval 必须 fail closed，不能因 default、alias 或 fallback 获得 v3。
6. **legacy preservation：** 既有 v1/v2 fixtures、配置、历史 run、Wave-1 v1 evidence 与 artifact 均不被改写；shadow 只对新 v3-bound 输入按可得性重算。
7. **schema/telemetry integrity：** 分别持久化的 `R_state`、`R_terminal`、`R_complete`、expected/actual action 与 validity reason 一致；聚合 confusion matrix 与每条明细可对账。

---

## 7. 版本与治理边界

### 7.1 v3 只对新授权工作前瞻生效

`phase6_reward_v3_terminal_gated_outcome` 仅 prospectively supersede v2，且仅限于：

1. 获得单独实现/运行授权；
2. 显式选择该精确版本标识；
3. 按 §4.1 将完整 effective reward/verifier config、canonical bytes、`config_sha256` 与 `v3_config_binding_id` immutable-bind 到该 evaluation/run manifest，并在 admission/preflight exact-match；
4. 已通过本 ADR §6 的实现前验收、独立审查及适用的后续 gate。

这不表示 v3 已实现、默认启用或已经过运行验证。兼容性 defaults、松散版本名、环境变量缺失、旧 checkpoint 或历史 packet 均不得静默授权 v3。

### 7.2 历史版本不可变

以下对象保持 immutable historical/versioned behavior：

- `phase5_reward_v1`；
- `phase6_reward_v2_quality_ceiling_1`；
- 所有 prior runs、其 totals、strict-success、config 与 evidence；
- Historical Wave-1 v1 evidence；
- 已经接受或拒绝的历史 gate 结论。

v3 不 alias、reinterpret、overwrite 或 backfill 这些对象。v3 shadow 仅是新运行内的 counterfactual telemetry，不能成为改写历史结论的理由。

---

## 8. SR5 后果与既有证据边界

本 ADR 识别 terminal ordering 的通用设计修复，但不改变 SR5 的现状与门禁：

- 当前四个被阻断的 `FinishWithRefusal` (FWR) cells 仍然 blocked。它们只有在 v3 被**另行授权、实现、独立审查**，并通过一个新的、与既有记录分开持久化的 exact-cell **SR5A** 后，才可重新讨论后续 packet/route；缺失、not-run 或 FAIL 仍 fail closed。
- `loan_repayment_query × Escalate` 的历史 accepted v1 SR5A 不因本 ADR 而被追溯否定、重判或覆盖。它是历史 v1 evidence，不自动证明 v3，也不被 v3 自动取代。
- `withdrawal_for_purchase × FinishWithRefusal` 还存在独立的 monotonic-ladder 问题；terminal-gated reward repair 不解决该问题，也不能单凭 reward 版本变化解除其 curriculum/route blocker。
- 新 v3 SR5A 必须使用 v3-bound config/hash、matched exact-cell evidence 与独立 artifact；不得把 v1/v2 的 accepted artifact 伪装成 v3 PASS，或把新结果回写到历史 evidence。

---

## 9. 后果与非目标

### 9.1 预期后果

- no-write task 中“状态相同但 terminal action 不同”不再得到相同 core outcome reward；
- Finish、FinishWithRefusal、Escalate 在 shared completion contract 中获得对称处理；
- strict success、reward breakdown 与 terminal telemetry 可定位 state failure 和 terminal failure；
- disclosure/efficiency 保持为连续 shaping，因此仍可诊断合规遗漏与低效调用，且不把所有训练信号压缩为二值。

### 9.2 非目标

本 ADR 不：

- 修改 `compare_spec`、golden state、mandatory disclosure、target turns、失败调用口径、hard-violation 分类或 simulator information boundary；
- 引入 trajectory-path matching、额外 LLM judge、终局动作概率模型、terminal-specific thresholds 或新的 runtime fallback；
- 声称 v3 会解决 sampler、数据覆盖、monotonic ladder、SFT 冷启动、dynamic-filter 或所有 SR5 问题；
- 改变 v1/v2 历史 reward 的含义、数值或证据；
- 授权代码实现、证据重生成、CUDA、K8/K32、provider calls、RL/SFT、packet formation、final-holdout access、commit 或 push。

---

## 10. 替代方案与拒绝理由

### A. 保留 `R_escalate`，再为 FWR 新增 `R_finish_with_refusal`

拒绝。两个 terminal-specific bonus 会把同一终局 correctness 分拆为多个非对称奖励来源：Escalate 被重复激励、FinishWithRefusal 需要专门补丁、Finish 仍是隐式基线。它增加权重、版本与维护负担，却不如共享 `R_terminal` 清楚地保证三值 exact match。

### B. 只保留或提高 `R_escalate`

拒绝。它只能 patch Escalate，不能使 FinishWithRefusal 与 Finish 对称，也无法说明 wrong FWR/no-write actions 为什么必定低于正确动作。

### C. 继续仅依赖 final-state/no-write `R_complete`

拒绝。已诊断的核心缺口就是 final state 无法可靠表达 terminal-action correctness；尤其 no-write equality 会让不同动作 tie。将终局从状态中推断既不可靠，也使错误不可诊断。

### D. 纯二值 `R_total`

拒绝。虽然 verifiable core outcome 应为二值，但研究主线的 `R_disclosure`、`P_turns`、`P_failed_calls` 分别表示合规告知与效率，仍提供必要且独立的 shaping。以纯二值总分替换它们会丢失既有研究意图与可诊断性。

### E. 基于文本或 LLM judge 推测 terminal action

拒绝。实际 structured terminal action 已是可观测的 protocol-level outcome；增加推测器会引入不确定性、可被措辞影响的歧义和维护成本。对缺失或 malformed 记录应 fail closed，而非“猜对”。

---

## 11. 实施授权边界

本 ADR 是 owner-agreed 的设计冻结，不是实施 handoff，也不构成任何运行许可。它**不授权**：

```text
代码变更
证据重生成
CUDA / K8 / K32
provider calls
RL 或 SFT
packet formation
final-holdout access
commit 或 push
```

任何实现必须由单独的授权/handoff 启动，并至少明确：v3 schema migration strategy、config/hash binding、legacy isolation、测试实现、独立 reviewer、shadow-output storage、SR5A artifact location 及随后允许的最小运行范围。在该授权之前，v3 只能作为本 ADR 中的 prospective contract，不得被当作已完成的代码、证据、训练结果或 gate PASS。
