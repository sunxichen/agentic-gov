# P5-T4 W15 — 400-look CPU packet + unsigned look receipt（不执行）报告

- **Worktree**: `/Users/sunxichen/Projects/agentic-gov-wt-p5-t4-w15-look400`
- **Branch**: `p5-t4-w15-look400` @ `93710836d0077bf66277550b0766461ae1317604`（与 brief 的 implementation_base_commit 一致）
- **执行范围**: 纯 CPU。未 launch、未 SSH、未 CUDA、未调 provider、未训、未评测、未 commit / push。
- **并行 lane 隔离**: 未触碰 `phase_e4.py` / `launch_p5_t4_phase_e4.sh` / `train_grpo.py` / `minloop_launcher.py` / `preflight.py` / `sync_and_preflight.sh` / 任何 E4 训收据。

## 一句话任务完成度

照 step-300 look 抄了一份 **400 look 的 CPU 包（不执行）**：phase_look 加性 400 pins、look_dual 400 arm / look_flag / 报错文案、新 400 launcher、**未签字** DRAFT look 收据 + sidecar、最小单测。**未**发射 look、**未**写 `r3_r4_jra_clean=true`、**未**发明 0400 tree hash、**未**设任何 cap。

## 改了哪些文件（§5 允许清单内）

| 文件 | 变更 |
|---|---|
| `phase6/plan030_p5_t4_phase_look.py` | 加性新增 `LOOK_STEP_400=400` / `ARM_CANDIDATE_400="0400"` / `CANDIDATE_CHECKPOINT_ID_400="0400"`；`DUAL_CANDIDATE_ARMS` 扩为 `(0200, 0300, 0400)`；`__all__` 导出新常量；pair 允许组合加入 `(ARM_BASELINE, ARM_CANDIDATE_400)`；`--candidate-arm` 与 dual `--arm` CLI choices 加入 `0400` |
| `phase6/plan030_p5_t4_look_dual.py` | import `ARM_CANDIDATE_400` / `LOOK_STEP_400`；全部 4 处 `--arm` choices 加入 `ARM_CANDIDATE_400`；preflight look_flag 三分支（400→`look_step400`，300→`look_step300`，否则→`look_step200`）；未知臂报错扩为 `ckpt720\|0200\|0300\|0400`（3 处）；`validate_dual_agent_path` 对 0400 与 0200/0300 同样要求非空、非 ckpt720 agent-path |
| `phase6/cuda-packets/P5-T4-GRPO/launch_p5_t4_phase_look_400.sh` | **新**；照 300 launcher 抄，改：usage/注释全为 400/0400（无 200/300 复制残留）；`PHASE_LOOK_400_READY`；`LOOK_OUT_DIR` 默认 `look-step400`；L2 收据检查 `look_step400=true` / `t5_holdout=false` / `holdout_access=false`，拒 `train_from_dense_merge` / `promote_0300_to_t5` / `promote_0400_to_t5`（不要求 `look_step300`、不要求 `training=false`）；`--arm ckpt720\|0400`；`--look-step 400`；`TMPDIR=/tmp/p5t4look400`；`--execute` 仍需 execute gate + arm + agent-path + shard |
| `phase6/artifacts/plan030_p5_t4_packet_evidence/owner_phase_e4_look_step400_receipt.DRAFT.json` | **新**（未签字收据，见下） |
| `phase6/artifacts/plan030_p5_t4_packet_evidence/owner_phase_e4_look_step400_receipt.DRAFT.json.sha256` | **新**（sidecar） |
| `tests/unit/test_plan030_p5_t4_phase_look_400.py` | **新**（最小单测，见下；未改现有 dual 测试 200 路径断言） |

## 400 拓扑（与 300 相同，收据钉约束不钉值）

T3b 双 worker（同卡 dense agent + frozen sim）、whole K8 150+150、每卡 1200 episodes、并发 8/卡、agent util 0.45 / sim 0.30、NLI CPU、同一 freeze `p5-t4-e1-step100-devlook-v1` / 同一 seed 表（`bind_look_episode_seed`）、candidate = **0400 merge-to-dense**（eval 导数 only，缺失时禁止 fallback 到 ckpt720）、`full_trajectory` persist fail-closed（R3/R4@400 要用）、look python = `vllm_runtime/.venv`。**0400 dense 路径 / tree sha = `TO_BE_MEASURED_AFTER_E4_TRAIN`**——训完 merge 后再填，本收据不发明。

## DRAFT look 收据（未签字）

- `document_type`: `ORCHESTRATOR_RECORDED_OWNER_P5_T4_PHASE_E4_LOOK_STEP400_RECEIPT_DRAFT`
- `status`: `DRAFT_NOT_SIGNED_EXECUTION_NOT_AUTHORIZED`；`execution_authorized=false`；`owner_signature=NOT_PRESENT_NOT_FORGED`；`phase=E4_LOOK_400`
- `implementation_base_commit=93710836d0077bf66277550b0766461ae1317604`
- `e3_train_receipt_sha256=2243feb453cf02ef6eaec6294615b50e8ebe6717b1fc07ebaae961fb9ffc5d53`；`e3_look_receipt_sha256=d0906be55e40b76bb506e02681606e06ebccf99d2c915d1b7b2fe1c597bdfb25`；`e4_train_receipt_sha256=PENDING_E4_SIGNED_RECEIPT`（W14 草稿未签，不伪造）
- `authorization_boundaries` 对照表：

| 键 | 值 |
|---|---|
| look_step400 | true |
| training | false |
| cuda | true（`cuda_note`：仅签字后；草稿不可执行） |
| t5_holdout / holdout_access | false |
| train_from_dense_merge | false |
| steps_401_plus / phase_E4_and_beyond | false |
| promote_0300_to_t5 / promote_0400_to_t5 | false |
| r3_r4_at_300 | false |
| r3_r4_at_400 | true（义务注记，`r3_r4_executed_by_this_receipt=false`） |
| write_r3_r4_jra_clean_true_without_jra_reattest | false |
| full_trajectory_persist_fail_closed | true |

- **预算块（Owner 2026-08-17 额外 pin）**：`hardcoded_look_hours=null`、`deepseek_adjudicator_ceiling_live_calls=null`、`deepseek_adjudicator_ceiling_rmb=null`；`owner_decision=NO_HOUR_CAP_NO_DEEPSEEK_CAP`；`look_episodes=4800`
- **0400 hashes**：`source_adapter_0400_tree_sha256` / `dense_0400_tree_sha256` 均为 `TO_BE_MEASURED_AFTER_E4_TRAIN`；0300 历史 tree（`dffb111d…` / `164313fe…`）只以 `_historical` 标签记录在 identities，**未**冒充 0400
- `not_authorized`：T5 / holdout / 401+ / phase_E4_and_beyond / train_from_dense_merge / 本草稿下 launch / 改阈值面板种子 / 写 `r3_r4_jra_clean=true` / 发射 R3/R4 审稿 / commit_or_push

## 对照表（§2 上游事实，照抄钉入）

| 项 | 值 | 落在 |
|---|---|---|
| HEAD（implementation_base_commit） | `93710836d0077bf66277550b0766461ae1317604` | 收据 `implementation_base_commit` |
| 分支 | `sunxichen/phase6-rl-exp` | 收据 identities.branch |
| 同一 ART run | `/root/autodl-tmp/agentic-gov-runs/p5-t4/2e3d16996f38-20260812T161331Z` | 收据 identities.same_art_run_root |
| E3 训收据 sha | `2243feb4…c5d53` | 收据 `e3_train_receipt_sha256` |
| E3 look 收据 sha | `d0906be5…bdfb25` | 收据 `e3_look_receipt_sha256` |
| look freeze id / self sha | `p5-t4-e1-step100-devlook-v1` / `59c08f96…d7f8` | 收据 identities |
| membership tasks sha | `8fbc21c1…91825` | 收据 identities |
| reward binding / config sha | `sr5-final-prepared-pool-k8-v3-r1` / `5482babb…aba9` | 收据 identities + preflight 输出核对 |
| packet_id / self sha | `plan030_p5_t4_gpu_e_request_packet_v1` / `ec9342e4…ef9e70` | 收据 |
| 300 look file / analysis sha | `9aa4d5cb…2dc6c3` / `3ba5d996…2c67c8` | 收据 identities |
| base ckpt720 tree | `259e038a…9da14` | 收据 identities |
| 0300 adapter / dense tree（历史） | `dffb111d…` / `164313fe…` | 收据 identities（`_historical` 标签） |
| 0400 dense 路径 / tree sha | `TO_BE_MEASURED_AFTER_E4_TRAIN` | 收据 identities（不发明） |

## 测试摘要

命令（brief §4.5 原文）：

```
env -u PYTHONPATH uv run pytest tests/unit/test_plan030_p5_t4_phase_look_400.py tests/unit/test_plan030_p5_t4_look_dual.py -q
```

**结果：50 passed（2.66s）**——13 个新 400 测试 + 37 个现有 dual 测试全绿（300/200 look 行为不变）。

新测试覆盖：
1. `ARM_CANDIDATE_400 == "0400"` 且在 `DUAL_CANDIDATE_ARMS`（200/300 pins 回归不变）
2. dual CLI `--look-step 400 --arm 0400` 被接受；`preflight(look_step=400, receipt_path=DRAFT)` PASS 且 receipt 绑定 `look_step400=true`
3. 300 look 收据（`look_step300=true` 无 `look_step400`）走 look-step 400 必须拒；同一收据走 look-step 300 仍 PASS
4. `validate_dual_agent_path("0400", None)` 拒；`"0400"` + ckpt720 path 拒（`REFUSES_SILENT_FALLBACK_TO_CKPT720`）
5. launcher 400：`bash -n`、usage 无 200/300 复制残留、dry-run 出 `PHASE_LOOK_400_READY` + `0 CUDA`、`--execute` 无 gate 时 NOT_AUTHORIZED exit 2、300-only 收据被 L2 拒
6. DRAFT 收据形状：unsigned / 无 cap / 0400 hash 为占位

**静态检查**：新 `.py` 过 `ruff check`（All checks passed）。`mypy --strict` 对新测试文件 0 个归因错误（67 个 error 全部来自 transitively imported 的既有模块——`agentic_gov.*` 无 py.typed 等，与既有文件同一基线，改前改后 ruff 均 15 errors，无新增）。两个被改模块的 ruff 错误数与改前基线一致（15→15，全部 pre-existing，未触碰的既有行）。

**手动验收（§6.2）**：launcher 400 dry-run 实跑输出 `PHASE_LOOK_400_READY` / `look_step=400 dev_tasks=300 k=8` / `arms=ckpt720_baseline+0400_candidate one_arm_at_a_time` / `0 CUDA (dry path)` / `dry_run=1 execute=0`；L2 打印 `look_step400=1 (receipt-bound) t5_holdout=0 holdout_access=0 no_step300_flag_required no_training_false_required`。

## 文件 SHA-256（`shasum -a 256` 自核）

| 文件 | SHA-256 |
|---|---|
| `owner_phase_e4_look_step400_receipt.DRAFT.json` | `3e9e001b9c54cb75349f9694acdca390277cf244db67c2c823944725ed2ac225` |
| `owner_phase_e4_look_step400_receipt.DRAFT.json.sha256`（sidecar，内容一致） | `3e9e001b…ac225` |
| `launch_p5_t4_phase_look_400.sh` | `8e7fe954ff53b2e65a49f1cfdcfdfa70865ec5a3e39ae9df0eff9192957f34fb` |
| `tests/unit/test_plan030_p5_t4_phase_look_400.py` | `ca63a7176f4f6693f4c2b25ca45821bbca589aa98fe85f2c8b1ff23913592dca` |
| `phase6/plan030_p5_t4_phase_look.py`（改后） | `66790ec8098c28f0843e6821723413192279c57c4f3cd2de97e9b4b95cb2396c` |
| `phase6/plan030_p5_t4_look_dual.py`（改后） | `cb31b07b946c30135c669616324b26d3409fd68afc8b1d013a16338bc8cc6f7a` |

## 红线核对（全部未破）

- ✅ 未签字、未伪造 owner_signature（`NOT_PRESENT_NOT_FORGED`）
- ✅ 未发明 0400 tree hash（`TO_BE_MEASURED_AFTER_E4_TRAIN`；0300 历史 hash 仅带 `_historical` 标签）
- ✅ 未写 `r3_r4_jra_clean=true`（全文件扫描确认）
- ✅ 未设 look 小时 / DeepSeek 调用 / RMB cap（三个字段全 `null`）
- ✅ 未发射 look（未跑 `--execute`；DRAFT `execution_authorized=false`）、未碰 holdout、未训
- ✅ 未 commit / push / SSH / CUDA / provider

## 给 orchestrator 的下一步（本轮不做）

`NEEDS_ORCHESTRATOR`

1. W14 完成 E4 训包并获 owner 签字后，在训收据下开机训 301–400，硬停 400。
2. 0400 merge-to-dense 完成后，实测 0400 adapter / dense tree sha，替换收据里的 `TO_BE_MEASURED_AFTER_E4_TRAIN`。
3. owner 单独签字本 400 look 收据（`execution_authorized=true`、status 改非 DRAFT、重算 sidecar sha），再以本 launcher `--execute` 发 look（仍须 L1/L3 全 gate）。
4. look 后做 analyze + verify（100+200+300+400）→ 选择器更新 → 再履行 `r3_r4_at_400` 义务（本收据不发射 R3/R4 审稿）。

---

REPORT_PATH: /Users/sunxichen/Projects/agentic-gov-wt-p5-t4-w15-look400/phase6/handoff/p5_t4_w15_look400_report.md
STATUS: PASS
