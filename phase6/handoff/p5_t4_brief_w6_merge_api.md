# Worker brief — P5-T4 W6: lineage `merge_api` producer + additive attestation (CPU only)

你是这个 lane 的唯一实现者。这份 brief 自包含：不要假设你知道项目历史。
凡 brief 未授权的事一律不做。**只做 CPU**。不碰 GPU、不开机、不 SSH 主机、
不调用 provider、不训练、不评测、不 commit、不 push。

交付后写 `phase6/handoff/p5_t4_w6_merge_api_report.md`，把命令、sha、测试、
你做的选择和未做事项写清楚。报告末尾必须有一行
`REPORT_PATH: <绝对路径>` 和一行 `STATUS: PASS|FAIL`。

## 0. 一句话任务

1. 修 **生产者**：`execute_merge` 无论真假 merge 都把 `merge_api` 写成
   CPU smoke 模板句。200 look 再 merge 会再写错。
2. 给已发布的 `0100_lineage.json` 加 **additive attestation**，说明
   `merge_api` 是过期模板、真实 merge 已发生、三棵 tree sha 仍绑定。

**不要**改写已发布 lineage / look JSONL 的测量字段。
**不要**碰 `look_freeze.py` / `phase_look.py` / `monitor.py`（W5 在改配对）。

## 1. 项目背景（最小集）

中文电子政务（公积金）agentic RL。Plan 030 Stage P5。T4 长程 GRPO。
E1 已训完。step-100 look 用 **离线 merge-to-dense** 在 GPU1 上 serve 0100。
dense 只是 eval 导数；E2 必须 resume ART adapter，禁止从 dense 接着训。

lineage 文件是评测身份收据。它的 tree sha 是真的；`merge_api` 字串是假的。
两份独立 expert（2026-08-14 Sol / Fable）要求在 step-200 look 前修正记账，
**不改科学门**。

## 2. 上游事实（已核实，不要推翻；可质疑并报告）

1. 分支 `sunxichen/phase6-rl-exp` @ `39cdf453787a2819345d975aee9bc19cc1c4742a`。
2. 已发布 lineage（**禁止改该文件字节**，sha 已钉在交接与 expert 报告里）：
   `phase6/artifacts/plan030_p5_t4_look_step100_live/0100_lineage.json`
   sha `1f8d4649dfa69712c281fdd8e5c9d44ecf34ca5f2493553d557a4f3066136db1`
   ```
   atomic_hash_bound: true
   source_adapter_tree_sha256: 419908fe93f02c750a708f1486b362d3d135141a64cf361f9eac0cb9e010dbce
   base_tree_sha256:           259e038adfd4cf0044e0285813421f84e0589370fe2c3ee7e435daf5cb09da14
   dense_tree_sha256:          1190ed48bbdb0e4b9d1f9297f660c38d7cd21fe9d51c638b901a36d0e032cb09
   merge_api: "fake_merge_dense (CPU lineage smoke; fake dense marker; never loads 4B)"
   derivative_only: true
   not_a_trained_checkpoint: true
   fallback_to_ckpt720: false
   ```
3. 主机 `merge.log`（不在本仓；交接与 Fable 已读）记录：真实 merge，
   398 params 落地，shards 写出，`MERGE_EXECUTE` / `MERGE_DONE` / `MERGE_OK`，
   ~65s，2026-08-13T11:00–11:01Z。adapter/base sha 与上表一致。
   你 **没有** merge.log 原文；不要编造 log 行。只引用上述已核实事实。
4. 代码：
   - `write_lineage_receipt` 的默认 `merge_api` 已经是正确的 PEFT 描述
     （`peft.PeftModel.merge_and_unload (safe_serialization=True); offline; exact base ckpt720`）。
   - `execute_merge`（`phase6/plan030_p5_t4_look_serve.py` 约 L504–513）
     **总是**覆盖成 smoke 句，即使 `PLAN030_P5_T4_LOOK_REAL_MERGE=1` 走了
     `peft_merge_dense`，或调用方传了 `merge_hook`。
5. `plan` 输出里的 `expected_merge_api.api == peft.PeftModel.merge_and_unload`
   （见 `tests/unit/test_plan030_p5_t4_look_serve.py`）。CPU 默认 hook 仍是
   `fake_merge_dense`，这没问题——字串必须反映 **实际跑的 hook**。
6. 真实 PEFT API 与 P4 merge 一致：`peft.PeftModel.merge_and_unload`
   （`phase6/plan030_p4_t3_merge.py`）。

## 3. 必须交付的行为

### 3.1 生产者：`merge_api` = 实际 hook

改 `execute_merge`（以及任何同样写死 smoke 句的路径）：

| 实际 hook | `merge_api` 必须 |
|---|---|
| `fake_merge_dense`（CPU 默认） | 保留现有 smoke 句（测试依赖它说明“没 load 4B”） |
| `peft_merge_dense` 或 `PLAN030_P5_T4_LOOK_REAL_MERGE=1` | 用 `write_lineage_receipt` 的真实 PEFT 描述，或等价且不含 `fake_merge_dense` / `never loads 4B` 的字串 |
| 调用方传入的 `merge_hook` | 若能识别为上面两者则对号入座；否则用 hook 的 `__name__` / 显式参数，**禁止**一律写成 fake |

建议：把 `merge_api` 当 `write_lineage_receipt(...)` 的实参，按 `hook is fake_merge_dense` 分支。不要在真实 merge 后再硬编码 fake 句。

### 3.2 additive attestation（不要改写已发布文件）

新建（建议路径，可微调但必须在同一 live 目录旁、additive）：

`phase6/artifacts/plan030_p5_t4_look_step100_live/0100_lineage_merge_api_attestation.json`

要求：

- 引用原文件相对路径 + **原 file sha** `1f8d4649…`（你自己重算核对，不要盲抄错）
- 声明 `document_type` 类似 `P5_T4_LINEAGE_MERGE_API_ATTESTATION`
- `amends_field`: `merge_api`
- `original_merge_api`: 原文
- `attested_merge_api`: 真实 PEFT 描述
- `reason`: stale CPU-smoke template left in after real GPU merge
- 回绑三棵 tree sha（与原文件逐字相同）
- `does_not_change`: 列出不改的测量字段（tree sha / atomic_hash_bound / paths / freeze_id / e1_receipt）
- `not_a_trained_checkpoint`: true；dense 仍是 eval 导数
- `schema_version` + `attested_at_utc`
- **禁止**声称你重新跑了 merge 或重新 hash 了主机上的目录

可选：一个 `verify` 小函数或测试，断言 attestation 引用的 sha 仍等于
现文件字节。

### 3.3 不要做的

- 不要改 `0100_lineage.json` 本身（会破坏已发布 sha）。
- 不要改 look 行、analysis、freeze 数据。
- 不要改 `verify_lineage` 去“接受假 merge_api”——问题在字串，不在门。
- 不要实现新的真 4B merge。

## 4. 允许写 / 禁止写

**允许写：**

- `phase6/plan030_p5_t4_look_serve.py`
- `tests/unit/test_plan030_p5_t4_look_serve.py`
- `phase6/artifacts/plan030_p5_t4_look_step100_live/0100_lineage_merge_api_attestation.json`
  （仅此新文件；目录内其他文件只读）
- 如需：`phase6/artifacts/plan030_p5_t4_look_evidence/` 下 **新** evidence
- `phase6/handoff/p5_t4_w6_merge_api_report.md`

**禁止写：**

- `0100_lineage.json` 以及 live 目录里任何已有文件
- `phase6/plan030_p5_t4_look_freeze.py` / `phase_look.py` / `look_live.py` / `monitor.py`
- contract、receipt、membership、holdout、task board、E2 receipt（W7）
- `src/agentic_gov/**`

## 5. 测试（必须红→绿，CPU only）

1. 默认 `execute_merge`（fake hook）→ `merge_api` 仍含 `fake_merge_dense`。
2. `merge_hook=peft_merge_dense` **或** 用一个命名 hook 模拟真实 merge
   → receipt `merge_api` **不含** `fake_merge_dense` / `never loads 4B`，
   且提到 `merge_and_unload` 或 PEFT。
3. 现有 execute / verify / plan 测试仍绿。
4. attestation 文件存在；`sha256(0100_lineage.json)` 仍是 `1f8d4649…`；
   attestation 引用该 sha；三棵 tree sha 与原文件一致。
5. 跑：
   ```
   pytest tests/unit/test_plan030_p5_t4_look_serve.py -q
   ```
   全绿。不要跑全库。

## 6. 红线

- 不改科学门、不重跑 44 条、不碰 holdout、不授权 E2/T5。
- 不 commit / push。
- 不 SSH、不 CUDA、不 load 4B。
- 不编造 merge.log 原文。
- 发现事实冲突：停下来写进报告。

## 7. 交付格式

1. 代码 + 测试 + attestation 在本 worktree。
2. 报告至少含：生产者改动、attestation 路径与原文件 sha 复算、测试结果、未做事项。
3. 工作结束后 **停在 idle**，不要关 pane、不要 commit。
