# P5-T4 W21 — E5 step-500 steering-96 look launcher + unsigned 96-task look receipt

Worker: W21 (worktree `p5-t4-w21-e5-look`), CPU-only, no commit / push / SSH / CUDA / provider.
Branch: `p5-t4-w21-e5-look` @ `766a1baafe8d80c0bfb7cdc122f580eb001267d3`.
Brief: `phase6/handoff/p5_t4_brief_w21_e5_look.md` (read-only, not modified).
Status: **PASS** (see final STATUS line).

## 一句话

Additively made `look_step==500` behave like `step-400` on the **frozen 96-task steering
panel** (48+48 / 384+384, `STRATIFIED_96_STEERING_CHECK`), added a `look_step500` launcher,
added CPU unit tests, and wrote the **unsigned** E5 look receipt DRAFT
(`execution_authorized=false`). No launch, no execution, no train-module changes.

## 改动文件

| 文件 | 变更 |
|---|---|
| `phase6/plan030_p5_t4_phase_look.py` | +`LOOK_STEP_500=500` / `ARM_CANDIDATE_500="0500"` / `CANDIDATE_CHECKPOINT_ID_500="0500"`; `DUAL_CANDIDATE_ARMS` += 0500; `__all__` += 3 names. 加性常量 only. |
| `phase6/plan030_p5_t4_look_dual.py` | 加性: import + re-export 500 pins; `resolve_dual_panel` defaults 96 for `(LOOK_STEP_400, LOOK_STEP_500)`; preflight receipt `look_flag="look_step500"`; CLI `--arm` choices (preflight/run-shard/merge/collect-shard) += `ARM_CANDIDATE_500`; arm 报错文案 `ckpt720|0200|0300|0400|0500` / `0200/0300/0400/0500`. |
| `phase6/cuda-packets/P5-T4-GRPO/launch_p5_t4_phase_look_500.sh` | 新 launcher（照 400 抄）：`--arm ckpt720|0500`、`--look-step 500`、`LOOK_OUT_DIR=.../look-step500`、`PHASE_LOOK_500_READY`、READY 文案 96/1536/fresh_both_arms=1、L2 校验 `look_step500=true` + t5/holdout false + reject `train_from_dense_merge`/`promote_0400_to_t5`/`promote_0500_to_t5`，STEERING96 分支校验 label/fresh_both_arms/baseline_reuse/budget; dry-run 只 preflight 不 launch。未改任何既有 launcher。 |
| `tests/unit/test_plan030_p5_t4_phase_look_500.py` | 新测试（14 例）。 |
| `phase6/artifacts/plan030_p5_t4_packet_evidence/owner_phase_e5_look_step500_receipt.STEERING96.DRAFT.json` | 新 DRAFT 收据（uses old E4 DRAFT JSON + handoff facts）. |
| `phase6/artifacts/plan030_p5_t4_packet_evidence/owner_phase_e5_look_step500_receipt.STEERING96.DRAFT.json.sha256` | sidecar. |
| `phase6/handoff/p5_t4_w21_e5_look_report.md` | 本报告. |

未改：R3/R4 / membership / contract / schedule / task board / 已签收据 / 冻结面板 manifest /
`plan030_p5_t4_look_96.py` / `src/agentic_gov/**` / W20 train 模块（phase_e5、train_grpo、
minloop_launcher、sync e5 分支、E5 训收据）/ 100/200/300 look launcher / 既有测试。

## 500 look 收据字段对照表（§5 → 实际）

| 字段 | 要求 | 实际值 |
|---|---|---|
| document_type | ..._E5_LOOK_STEP500_RECEIPT_STEERING96_DRAFT | `ORCHESTRATOR_RECORDED_OWNER_P5_T4_PHASE_E5_LOOK_STEP500_RECEIPT_STEERING96_DRAFT` |
| status | DRAFT_NOT_SIGNED_EXECUTION_NOT_AUTHORIZED | ✅ 同左 |
| execution_authorized | false | ✅ `false` |
| owner_signature | NOT_PRESENT_NOT_FORGED | ✅ |
| phase | E5_LOOK_500 | ✅ |
| label | STRATIFIED_96_STEERING_CHECK | ✅ |
| not_full_dev_look / steering_96 | true | ✅ |
| fresh_both_arms / baseline_reuse | true / false | ✅（top-level 与 `look` 块均置） |
| implementation_base_commit | `766a1baa…267d3` | ✅ |
| e4_train_receipt_sha256 | `d7838798…1551f56b` | ✅ |
| e4_look_step400_steering96_receipt_sha256 | `e97155ac…cefa116a0` | ✅ |
| 0500 dense/adapter tree sha | `TO_BE_MEASURED_AFTER_E5_TRAIN` | ✅（不发明） |
| 0500 dense path | 预测路径 + 注明待生成 | ✅ `…_ckpt0500_merged_dense` + note |
| owner_decision_id | 新显式 id | `PLAN030-P5-T4-PHASE-E5-LOOK-STEP500-STEERING96-20260817-DRAFT` |
| supersede / 4800 | 不作为发射模板 | 仅 `void_4800_look_receipt_sha256_historical` + `launch_void_4800_receipt_2ded3dbc` 注明作废勿发射 |
| recorded_at_utc | 落盘 UTC | `2026-08-17T15:50:07Z` |
| previous_draft_file_sha256 | 无前稿写空态 | `""` + note |

「authorization_boundaries」显式 boolean：

| 键 | 要求 | 实际 |
|---|---|---|
| look_step500 | true | ✅ true |
| steering_96 | true | ✅ true |
| training | false | ✅ false |
| cuda | true (仅签字后) | ✅ true + cuda_note “DRAFT 不可执行” |
| t5_holdout / holdout_access | false | ✅ false / false |
| train_from_dense_merge | false | ✅ false |
| promote_0400_to_t5 / promote_0500_to_t5 | false | ✅ false / false |
| phase_E5_and_beyond / steps_501_plus | false | ✅ false / false |
| r3_r4_at_400 | true (已完成义务事实) | ✅ true + note |
| r3_r4_at_500 | false (非合同义务) | ✅ false + note |
| r3_r4_executed_by_this_receipt | false | ✅ false |
| write_r3_r4_jra_clean_true_without_jra_reattest | false | ✅ false |
| full_trajectory_persist_fail_closed | true | ✅ true |

`look` 块：look_step 500 / look_episodes 1536 / episodes_per_arm 768 / n_tasks 96 / k 8 /
shards `"48_tasks+384_episodes_per_card"` / panel 三 sha
(`task_id_list_sha256=d05071cc…`、`manifest_file_sha256=c48f287a…`、`manifest_self_sha256=ad68d811…`)
+ seed_root 20260609 / not_full_dev_look true / fresh_both_arms true / baseline_reuse false /
off_peak_preferred true。

`not_authorized`（至少列）：T5、holdout、501+ train、96 当 full-300 R2/selector/`PASS_VERIFY`、
0500 当 T5 候选、本草稿下 launch、复用 400 (ckpt720) baseline、写 `r3_r4_jra_clean=true`、
自动执行 R3/R4@500、commit/push、改阈值/面板/种子、发射作废 4800 收据 — 全部在列。

`budget`：look_episodes 1536，hardcoded_look_hours / deepseek_adjudicator_ceiling_live_calls /
deepseek_adjudicator_ceiling_rmb 均 `null`，owner_decision `NO_HOUR_CAP_NO_DEEPSEEK_CAP`，
off_peak_preferred true。

## 验收核对（§7）

1. `resolve_dual_panel(500,None)=96`；`resolve(500,"full")=full`；`resolve(200,None)=full`（回归）✅
2. preflight `--look-step 500` partition = 96 / 48+48 tasks / 384+384 episodes，label `STRATIFIED_96_STEERING_CHECK` ✅
3. 500 测试绿（14）；400 / look_dual / look_96 测试仍绿（无改动迁就 500）✅
4. launcher dry-run READY 文案含 96 / 1536 / STEERING_96 / fresh_both_arms=1 ✅
5. DRAFT JSON 合法；`execution_authorized=false` ✅
6. 收据无小时 / DeepSeek / RMB cap（三空 null）✅
7. 0500 hash 字段 = `TO_BE_MEASURED_AFTER_E5_TRAIN` ✅
8. 本报告含字段对照表 + 测试输出摘要 + `NEEDS_ORCHESTRATOR` 清单 ✅

## 测试输出摘要

运行：`env -u PYTHONPATH uv run pytest tests/unit/test_plan030_p5_t4_phase_look_500.py tests/unit/test_plan030_p5_t4_phase_look_400.py tests/unit/test_plan030_p5_t4_look_dual.py tests/unit/test_plan030_p5_t4_look_96.py -q`

```
81 passed in 3.37s
```

（14 new step-500 + 67 existing = 81；含 `resolve_dual_panel` 回归、preflight 96/48+48/384+384、
receipt `look_step500` 出口、0500 agent-path fail-closed、launcher dry-run subprocess、DRAFT
shape guards。）

新 `.py` 自检：
- `ruff check tests/unit/test_plan030_p5_t4_phase_look_500.py` → `All checks passed!`
- `ruff check --select RUF022,I001` on 两个 source 文件已自修（`__all__` 排序 / import 排序）；其余
  ruff/mypy 报的 `import-untyped` / `dict-item` / `no-any-return` 等均为既有 look_dual / phase_look
  代码的红（本 brief §4.3 明示本机 mypy-gate 已知红，与我无关）。我的 test 文件无自身 mypy 错误。

## 红线核对（§8）

- 未签字 / 未伪造 `owner_signature`（`NOT_PRESENT_NOT_FORGED`）✅
- 未开机 / SSH / 训练 / 评测 / holdout / launch（dry-run 只跑 CPU preflight）✅
- 未改冻结阈值 / 面板 / seed / 选择器 ✅
- 未把 96 当 full-300 `PASS_VERIFY` / 选择器输入（README/look 均标 `not_full_dev_look=true`）✅
- 未写 `r3_r4_jra_clean=true`（boundary false + not_authorized 在列）✅
- 未发射作废 4800 收据 `2ded3dbc…`（仅历史事实注明）✅
- 无 0500/ckpt720 复用 400 baseline（`fresh_both_arms=true` / `baseline_reuse=false`）✅
- 未把 500 look 塞进 E5 训收据（独立 look DRAFT；绝不自动发射）✅
- **未 commit / push** ✅（git status 仅未跟踪新文件 + 两处加性源码修改）

## 5 个待 ORCHESTRATOR 决策 / 事项（NEEDS_ORCHESTRATOR）

1. **签 E5 训收据 + E5 训练（401–500）** 是 W20 lane 的职责；本 W21 lane 不碰训包。
2. **0500 adapter/dense tree sha** 为 `TO_BE_MEASURED_AFTER_E5_TRAIN`——E5 训完 + merge-to-dense 后
   在主机实测哈希并回填**已签** 500 look 收据；本草稿不发明。
3. **500 look 条目独立签署**：本 DRAFT 仅准备 launcher + 未签收据；owner 签 → 下发 → 先 ckpt720
   双 shard 健康再 0500，错峰；**不要**把它自动发射进训收据。
4. **R3/R4@500 非合同义务**：本收据不授权执行（`r3_r4_at_500=false`）；是否另签由 owner 定。
5. **不要 commit**：交付后由 orchestrator 验收、合入主树、按 Rule 14 走 commit/push（本 worker 不 commit）。

## 500 look 收据草稿 sha

```
62b1aecd8ec6e3de56817aba328a855d9737961aecde50941776c38b97969edc
```
（sidecar `owner_phase_e5_look_step500_receipt.STEERING96.DRAFT.json.sha256` 与之一致。）

REPORT_PATH: /Users/sunxichen/Projects/agentic-gov-wt-p5-t4-w21-e5-look/phase6/handoff/p5_t4_w21_e5_look_report.md
STATUS: PASS
