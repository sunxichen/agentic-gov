# Handoff：Phase 6 GRPO Reward v3 terminal-gated outcome（Dev-only）

> 日期：2026-07-22  
> Owner：Reward v3 Dev implementation agent → 独立 Standards reviewer → 独立 Scientific-Governance reviewer  
> 状态：**已授权 Dev-only 实现；未授权任何 evaluation/runtime**  
> Reward version：`phase6_reward_v3_terminal_gated_outcome`  
> 权威设计：`research-proposal/adr-phase6-grpo-reward-v3-terminal-gated-outcome.md`  
> 适用 amendment：Phase 6 spec Amendment A8、SR5 ticket、Amendment A7  

---

## 0. 本 handoff 授权什么

本轮只授权：

1. 实现 Reward v3 的纯 reward/verifier/config-binding/telemetry 逻辑；
2. 增加确定性单元与 CPU 测试；
3. 保持 v1/v2 行为与历史证据不可变；
4. 增加 fail-closed runtime interlock，保证尚未授权的 v3 不能通过 launcher 启动；
5. 运行本地静态检查和非 CUDA 测试；
6. 接受独立 Standards 与 Scientific-Governance 审查并修复阻断问题。

本轮**不授权**：

```text
Wave-1 SR5A 重算或新 evidence 持久化
修改任何历史 Wave-1 artifact
provider/API call
CUDA、K8、K32
GRPO/RL/SFT
packet formation 或 packet execution
SR6/SR7
final holdout
commit 或 push
```

ADR、spec、ticket、note 028 的 acceptance 不是 runtime authority。配置 hash/binding 只是身份与复现控制，也不是 caller 可自证的执行授权。

---

## 1. 冻结的 v3 公式与语义

合法 terminal action 只有：

```text
Finish
FinishWithRefusal
Escalate
```

定义：

```text
R_state = 既有 deterministic final-state/no-write verifier 的结果
R_terminal = 1[actual_terminal_action == expected_terminal_action]
R_complete = R_state * R_terminal
```

总公式对三个 terminal 完全对称：

```text
if hard_violation:
    R_total = 0.0
else:
    R_total = 0.65 * R_complete
            + 0.35 * R_disclosure
            - 0.10 * P_turns
            - 0.10 * P_failed_calls
```

约束：

- `R_terminal` 只使用 episode 的 structured actual terminal record 与 task metadata 的 expected terminal；
- 不得从 final state、no-write equality、文本、expected action、golden chain 或默认值反推 actual terminal；
- actual terminal 缺失、`None`、未知、malformed、non-terminal termination 或不可靠时，`R_terminal=0`；
- expected terminal 缺失或不是三值契约时同样 fail closed；
- `R_escalate` 不进入 v3 training sum，但现有 escalation/refusal telemetry 可以保留；
- hard-violation 分类、state verifier、disclosure、efficiency 口径均不改变；
- v3 不是纯二值总 reward。

v3 strict success：

```text
success_strict_v3 =
    R_state == 1
    and R_terminal == 1
    and R_complete == 1
    and R_disclosure == 1
    and not hard_violation
    and not applicable_format_failure
```

历史 v1/v2 strict-success 不得改变。

---

## 2. 当前代码事实与必须保留的 seam

当前 reward 主 seam：

- `src/agentic_gov/reward/schemas.py`
- `src/agentic_gov/reward/complete.py`
- `src/agentic_gov/reward/aggregate.py`
- `src/agentic_gov/runtime/reward_glue.py`
- `phase6/art/rollout.py`
- `phase6/art/trajectory_adapter.py`
- `phase6/art/minloop_launcher.py`

当前 `compute_r_complete(task, actual_final_state)` 只验证 state/no-write；它不接收 actual terminal。v3 不应破坏或重写这个已验证 module。将其输出解释为 v3 的 raw `R_state`，然后在 reward aggregate seam 内与新的 terminal verifier 合成 gated `R_complete`。

### 2.1 深 module 原则

建立一个小 interface、集中规则的 terminal module；不要把 terminal comparison 复制到 aggregate、adapter、SR5A、launcher 和测试 fixture 中。

推荐 interface：

```python
compute_r_terminal(expected_terminal_action, actual_terminal_action) -> TerminalRewardResult
summarize_terminal_telemetry(results) -> TerminalTelemetrySummary
```

所有合法值、fail-closed 分类、confusion bucket 与 action rates 在该 module 内统一定义。

不要建立 provider、packet、controller、registry 或 speculative runtime framework。

---

## 3. 文件级实现要求

### 3.1 `src/agentic_gov/reward/schemas.py`

必须：

1. 将 `RewardConfig.reward_formula_version` 扩展为：

```python
Literal[
    "phase5_reward_v1",
    "phase6_reward_v2_quality_ceiling_1",
    "phase6_reward_v3_terminal_gated_outcome",
]
```

2. 增加严格 typed、`extra="forbid"` 的 v3 terminal/config-binding 结果模型，例如：

```python
TerminalRewardResult
RewardV3ConfigBinding
TerminalTelemetrySummary  # 若使用 Pydantic；dataclass 亦可
```

3. `TerminalRewardResult` 至少表达：

```text
score / R_terminal
expected_terminal_action
actual_terminal_action（normalized，可为 None）
validity bucket/reason
raw actual type 或可审计分类信息
```

4. 不要给现有 `RewardBreakdown` 或 `CompleteRewardResult` 增加会在 v1/v2 `model_dump()` 中自动出现的新默认字段。历史 Wave-1 validator 会比较完整序列化结果；即使新增字段为 `None`，也可能追溯改变历史 bytes/shape。

兼容策略：

- v3 新的 `R_state`、`R_terminal`、terminal evidence、config binding 先放入 v3-only `diagnostics`；
- 现有 top-level `r_complete` 在 v3 表示 gated outcome；
- nested `complete.score` 继续是 state verifier 原始结果，并在 v3 diagnostics 中以 `r_state` 显式镜像；
- v1/v2 的 top-level/nested 语义和序列化 shape 保持原样。

不要添加会改变历史 `RewardConfig(...).model_dump(mode="json")` 的 v3-only默认字段。v3 固定公式与 binding payload 应放入单独 effective-config 构造器。

### 3.2 新建 `src/agentic_gov/reward/terminal.py`

实现唯一 terminal correctness module。

建议常量：

```python
TERMINAL_ACTIONS = ("Finish", "FinishWithRefusal", "Escalate")
```

要求：

- exact、case-sensitive、symmetric comparison；
- 三个合法 action 无 terminal-specific bonus；
- actual `None`/missing、非字符串、未知字符串、`max_turns`、`hard_violation`、`divergent` 均 score 0，并保留不同 validity reason；
- expected missing/unknown 也 score 0；
- 不从 trajectory text 或 state 推断；
- 输出必须可 JSON 序列化、可稳定聚合；
- 提供纯函数 aggregation，至少生成：
  - 3×3 legal-action confusion counts；
  - missing/unknown/malformed/non-terminal buckets；
  - Finish/FWR/Escalate actual rates；
  - total/valid/matched counts；
- `FWR` 只可作为 display label；持久化动作名保持 `FinishWithRefusal`。

不要修改 `complete.py` 的 state/no-write 算法，除非存在具体阻断且 reviewer 同意；默认应保持其文件内容和 hash 不变。

### 3.3 新建 `src/agentic_gov/reward/v3_config_binding.py`

实现一个小而严格的 config identity module。

推荐 interface：

```python
materialize_v3_effective_config(config: RewardConfig) -> dict[str, Any]
canonicalize_v3_config(config: RewardConfig) -> bytes
build_v3_config_binding(config, *, binding_id: str) -> RewardV3ConfigBinding
validate_v3_config_binding(
    config,
    binding,
    *,
    expected_binding_id: str,
) -> None
```

`materialize_v3_effective_config()` 必须：

- 仅接受精确 v3 version；
- 完整 materialize 所有 reward/verifier defaults；
- 包含当前 `RewardConfig.model_dump(mode="json")` 的全部有效 verifier 配置；
- 额外包含固定 v3 contract：合法 terminal 稳定顺序、exact matching、`0.65/0.35/-0.10/-0.10`、hard-zero、terminal-aware strict-success、state verifier identity；
- 不把 digest 或 binding ID 放进被 hash 的 config，避免自引用。

canonical JSON：

```text
UTF-8
对象键递归排序
无 insignificant whitespace
数组顺序显式稳定
allow_nan=False（NaN/Infinity 必须报错）
不添加换行
```

`config_sha256`：

- 对 canonical bytes 计算 lowercase SHA-256 hex；
- 不使用 caller 提供的 digest；
- validation 必须重建 bytes、重算 digest，并 exact-match canonical JSON、digest 和 externally expected binding ID；
- 缺任一字段或任一不匹配必须 fail closed。

`binding_id` 必须由调用方显式提供、非空、稳定。它是 identity，不是 execution authorization。

### 3.4 `src/agentic_gov/reward/aggregate.py`

保持 v1/v2 分支数值与 diagnostics 完全不变，增加独立 v3 分支。

`compute_reward()` 建议增加 keyword-only 参数：

```python
v3_config_binding: RewardV3ConfigBinding | None = None
expected_v3_config_binding_id: str | None = None
```

规则：

- v1/v2：不得要求 v3 binding；若 caller 混入 v3 binding，建议 fail closed，避免版本混淆；
- v3：两项 binding 输入均必须存在，并通过 `validate_v3_config_binding()`；缺失或 mismatch 在 reward 计算前抛出明确错误；
- `complete = compute_r_complete(...)` 的 score 是 `R_state`；
- `terminal = compute_r_terminal(expected, actual)`；
- `gated_complete = complete.score * terminal.score`；
- v3 top-level `r_complete = gated_complete`；
- nested `complete` 保留原 state result；
- v3 `success_strict` 显式检查 `R_state`、`R_terminal`、gated complete、disclosure、hard violation、format failure；
- hard violation 总分必须恰为 `0.0`，但 raw diagnostic 项仍可保留；
- v3 effective weights 必须始终为：

```python
{
    "R_complete": 0.65,
    "R_disclosure": 0.35,
    "R_escalate": 0.0,
    "P_turns": -0.10,
    "P_failed_calls": -0.10,
}
```

v3 diagnostics 至少包含：

```text
reward_formula_version
r_state
r_terminal
r_complete
expected_terminal_action
actual_terminal_action
terminal_validity_reason/bucket
config_sha256
v3_config_binding_id
canonical config identity/reference information
format_failure
```

shadow：

- 对新 v3-bound input，现有输入足够时计算 deterministic v1/v2 shadow totals；
- hard violation 时 shadow total 同样按历史公式 hard-zero；
- 明确命名为 shadow，不进入 `r_total`、advantage、loss 或 dynamic filtering；
- 不回写历史 run/evidence；
- 推荐 diagnostics keys：

```text
reward_v1_shadow_total
reward_v2_shadow_total
reward_v3_total
reward_delta_v3_minus_v1
reward_delta_v3_minus_v2
```

不要改变历史 v2 diagnostics key `reward_v2_total` 的现有语义。

### 3.5 `src/agentic_gov/runtime/reward_glue.py`

只做薄 propagation：

- 接收 optional v3 binding 与 externally expected binding ID；
- 原样传给 `compute_reward()`；
- 不在 glue 内生成 digest、binding ID 或授权判断；
- v1/v2 caller 不受影响。

### 3.6 `phase6/art/rollout.py`

为 `RewardClients` 增加 optional binding fields，并薄传递给 reward glue。

禁止：

- 在 rollout 中自行生成 binding；
- 从 env、task、state 或 defaults 推断 accepted binding ID；
- 把 binding 存在视为 owner/runtime authorization。

本轮不允许实际调用 v3 rollout。

### 3.7 `phase6/art/minloop_launcher.py`

当前 launcher 只有 env `REWARD_FORMULA_VERSION`，没有 accepted packet/eval manifest authority seam。故本轮必须保持 v3 runtime fail closed。

要求：

- v1/v2 launcher 行为不变；
- 若 `REWARD_FORMULA_VERSION=phase6_reward_v3_terminal_gated_outcome`，在 model/backend、simulator、NLI/adjudicator、ART 或 CUDA 初始化之前立即报错；
- 错误明确说明：v3 core 已可 Dev 测试，但 runtime/evaluation 未授权，且尚未提供 accepted manifest-bound preflight；
- 不接受任意 env digest、任意 path 或 caller boolean 作为授权；
- 不实现未来 packet/runtime admission framework。

后续只有在 owner 单独批准 v3 evaluation/runtime handoff 后，才可把该 interlock 替换为 accepted manifest-bound preflight。

### 3.8 `phase6/art/trajectory_adapter.py`

扩展 v3-only flattening，不能改变实际训练 reward：

```python
reward = breakdown.r_total
```

v3 数值 metrics 至少包括：

```text
r_state
r_terminal
r_complete
r_total
reward_v1_shadow_total
reward_v2_shadow_total
reward_v3_total
```

字符串/类别信息进入 metadata（`to_art_trajectory()` 已会把 non-numeric metrics 移入 metadata）：

```text
reward_formula_version
expected_terminal_action
actual_terminal_action
terminal validity bucket/reason
config_sha256
v3_config_binding_id
```

保留现有 v1/v2 metric names 与值。

### 3.9 `phase6/s4r2_sr5_generation.py`

本轮不实现、不执行 v3 SR5A，不创建新的 evidence writer，不改变 `_reward_config()` 的历史 v1 default，也不改变历史 artifact 路径。

但是 `aggregate.py` 修改后其文件 SHA 会变化。当前 Wave-1 validator 把 persisted execution-time code hashes 与当前源文件 hash 比较，这会使任何前瞻 reward 实现错误地破坏历史验证。

必须做最小兼容修复：

1. 冻结并验证历史 Wave-1 execution-time code identities：

```json
{
  "aggregate": "c67614de59d85ce64282d05b1aa3e873dbeaab39f7d39af90184e1350872b39f",
  "complete": "d7461d703a1f0f1b9d8bd6750cf68f6320c84f82f8978f89c3988975f80b83e9",
  "escalate": "6c99369694991eaba9a93765419cd0417baeb70cf32607cc7f971d9d67678b55"
}
```

2. historical validator 应检查 persisted record 等于上述 immutable execution identities，而不是要求前瞻源文件永远保持相同 hash；
3. validator 仍须使用当前显式 v1 path 完整重算每条 historical reward，并与 persisted breakdown exact-match，因此任何 v1 数值/shape 漂移仍会 fail；
4. 不修改任何 Wave-1 JSON/JSONL/hash ledger；
5. 不把这个兼容修复用于声称 v3 SR5A 已运行。

未来 v3 SR5A 的预留 artifact location（只记录，不创建）：

```text
phase6/artifacts/s4r2_sr5_reward_v3_sr5a_evidence/
```

实际命名、写入、hash ledger 与 acceptance 要等单独 SR5A authorization。

### 3.10 `src/agentic_gov/reward/__init__.py`

只导出真正需要的稳定 interface，例如：

```text
compute_r_terminal
build_v3_config_binding
validate_v3_config_binding
```

不要把内部 canonicalization helper 全部变成 public interface。

---

## 4. 必须新增或扩展的测试

主要文件：

- `tests/unit/test_phase5_reward_pipeline.py`
- 建议新建 `tests/unit/test_reward_v3_terminal_gated_outcome.py`
- `tests/phase6/test_art_adapter.py`
- `tests/phase6/test_s4r2_sr5_generation.py`
- launcher/interlock 测试放在现有最接近的 Phase 6 test file；若无合适文件，可新建小型 CPU-only test。

### 4.1 Exact three-action ordering

对每个 expected action，固定相同 state、disclosure、turn/call penalties，只改变 actual action：

| expected | correct | wrong A | wrong B |
|---|---|---|---|
| Finish | Finish | FinishWithRefusal | Escalate |
| FinishWithRefusal | FinishWithRefusal | Finish | Escalate |
| Escalate | Escalate | Finish | FinishWithRefusal |

每行必须断言：

```text
correct.r_total > wrong_a.r_total
correct.r_total > wrong_b.r_total
```

并验证差异来自 shared `R_terminal` gate，而非 terminal-specific bonus。

### 4.2 Gating truth table

覆盖：

```text
state=1, terminal=1 -> complete=1
state=1, terminal=0 -> complete=0
state=0, terminal=1 -> complete=0
state=0, terminal=0 -> complete=0
```

分别断言 nested state result、diagnostic `r_state`、`r_terminal` 与 top-level gated `r_complete`。

### 4.3 Fail closed actual terminal

覆盖至少：

```text
None
未知字符串
max_turns
hard_violation
divergent
非字符串/malformed record
```

全部不得从 state 或 text 补全，`R_terminal=0`。

expected terminal missing/unknown 也必须 fail closed。

### 4.4 Hard-zero

Finish、FinishWithRefusal、Escalate 各一组 hard violation fixture：

- `r_total == 0.0` 精确成立；
- raw state/terminal diagnostics 可保留；
- `success_strict=False`；
- 不改变原 hard-violation reason/format classification。

### 4.5 Strict success

必须证明以下任一情况不能 strict-pass：

```text
state-only success
terminal-only success
disclosure miss
terminal mismatch
missing/malformed terminal
hard violation
format failure
```

正确 state + 正确 terminal + disclosure=1 + 无 violation/format failure 才能 pass。

### 4.6 Config binding

覆盖：

- 同一 effective config + 同一 binding ID 产生相同 canonical bytes/digest；
- nested object key 顺序不影响结果；
- stable arrays 保持契约顺序；
- UTF-8/non-ASCII 可复现；
- 无 whitespace、无尾换行；
- digest 为 64 位 lowercase hex；
- config、canonical JSON、digest、binding ID 任一 mutation/missing 均 fail；
- `NaN`/`Infinity` fail；
- v1/v2 config 不能伪装成 v3 binding；
- v3 `compute_reward()` 无 binding 或 expected ID 时 fail closed。

### 4.7 Legacy isolation

必须保留并扩展：

- v1 perfect Finish 仍为现有 `0.75`；
- v2 Finish、Escalate、penalty、hard-zero 测试数值完全不变；
- v1/v2 `RewardBreakdown.model_dump(mode="json")` 不出现 v3-only fields；
- v1/v2 diagnostics 不新增 v3 keys；
- v2 仍保留原 `reward_v2_total` key；
- historical `validate_persisted_bundle()` 继续通过并复现四个 FWR FAIL / Escalate pending PASS；
- Wave-1 artifacts 的 bytes/hash ledger 完全不变。

### 4.8 Telemetry

覆盖：

- trajectory adapter 输出数值 `r_state/r_terminal/r_complete`；
- version、terminal labels、validity、binding ID/hash 作为 categorical metadata 可保留；
- confusion matrix 每条 detail 可对账；
- legal 3×3 与 missing/unknown/malformed/non-terminal bucket 不混淆；
- shadow metrics 不替换 `spec.reward`。

### 4.9 Runtime interlock

纯 CPU 测试断言：

- v1/v2 launcher config 仍可构建；
- v3 在任何 backend/simulator/provider 初始化前 fail；
- 任意 env digest/path/boolean 不能绕过；
- interlock 错误不能被 fallback 到 v1/v2。

---

## 5. 明确禁止的实现方式

拒绝以下方案：

1. 修改 `compute_r_complete()` 让它从 state 猜 terminal；
2. 为 FWR 新增 terminal-specific bonus，或继续让 `R_escalate` 进入 v3 training sum；
3. 把 total reward 改成纯二值；
4. 修改 v1/v2 formula、weights、strict success、diagnostics 或历史结果；
5. 给历史 schema 增加默认序列化字段导致 Wave-1 bytes/shape 漂移；
6. 将 `REWARD_FORMULA_VERSION=v3` 或任意 digest/env/path 视为 execution authorization；
7. 自动生成/接受 binding ID；
8. 从 final state、文本或 golden expected action 补 actual terminal；
9. 创建 rolling controller、packet framework、reserve bank、runtime admission registry 或 provider integration；
10. 重写 Wave-1 v1 evidence、生成 v2/v3 evidence，或把 read-only shadow 当新证据；
11. 在本轮运行 CUDA、K8/K32、RL/SFT、SR6/SR7 或 final holdout；
12. 因必要实现行数较多而直接拒绝；复杂度只在造成具体 correctness、duplication、maintenance、cost 或 governance risk 时成立。

实现 agent 必须权衡修复复杂度与原问题的严重性/发生概率；无具体价值的复杂度应删除，但不得仅因必要实现跨多个 seam 就省略 fail-closed、legacy isolation 或 telemetry。

---

## 6. 验证命令与完成标准

实现 agent 至少运行：

```bash
python -m pytest tests/unit/test_phase5_reward_pipeline.py -q
python -m pytest tests/unit/test_reward_v3_terminal_gated_outcome.py -q
python -m pytest tests/phase6/test_art_adapter.py -q
python -m pytest tests/phase6/test_s4r2_sr5_generation.py -q
python -m ruff check <changed-python-files>
python -m ruff format --check <changed-python-files>
python -m mypy src phase6
python -m pytest -q

git diff --check
```

如果 repo 的实际命令入口不同，可用项目现有等价命令，但必须报告精确命令和结果。

还必须执行只读验证：

```text
validate_persisted_bundle() 成功
Wave-1 data/evidence 文件 hash 未变化
ADR/spec/ticket/note 027/note 028 未被 implementation agent 修改
无 provider/CUDA/final-holdout access
```

完成标准：

- 所有冻结 contract 测试通过；
- v1/v2 历史完全隔离；
- v3 无 binding 不能计算；
- launcher v3 runtime 仍 fail closed；
- 没有生成任何新 SR5A evidence；
- 独立 Standards 与 Scientific-Governance review 均 `ACCEPT`；
- 未 commit、未 push。

---

## 7. 实现 agent 交付格式

实现完成后必须报告：

1. 修改/新增的文件清单；
2. terminal module 的 interface 与 validity buckets；
3. config canonicalization/binding 的精确行为；
4. v3 aggregate、strict success、shadow telemetry；
5. launcher fail-closed interlock；
6. historical Wave-1 validator 如何在源代码前瞻演进后仍验证 immutable execution hashes；
7. focused/full tests、Ruff、format、mypy、diff check 结果；
8. 明确确认未执行 provider、CUDA、K8/K32、RL/SFT、SR6/SR7、final holdout、commit 或 push；
9. 尚未授权的下一步：新建、独立持久化、v3 version/config/hash-bound Wave-1 SR5A。

---

## 8. 后续但不在本 handoff 内

本实现独立接受后，下一次必须再次向 owner 请求单独授权，才可：

1. 为 immutable Wave-1 120 tasks / 240 matched comparisons 建立 v3 SR5A evaluator/evidence bundle；
2. 使用精确 v3 config、canonical bytes、`config_sha256`、`v3_config_binding_id`；
3. 将结果写入与 historical v1 evidence 分离的新目录；
4. 独立审查各 exact cell；
5. 只有 accepted v3 PASS 的 FWR cell 才能再申请 frozen K8 probe。

`withdrawal_for_purchase × FinishWithRefusal` 即使 v3 SR5A PASS，也仍受 `NOT_ELIGIBLE_AS_MONOTONIC_LADDER` 独立 blocker 约束。
