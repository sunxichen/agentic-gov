# P5-T4 R2 — W13 E3 CPU adapter + unsigned receipt — 独立审查报告

- **Reviewer**: 独立 reviewer（只读 + 复跑测试；未改任何实现）
- **Worktree**: `/Users/sunxichen/Projects/agentic-gov-wt-p5-t4-w13-e3`
- **分支**: `p5-t4-w13-e3`；实现基线 commit `a4c4f64a6028f0a8ec841a6fc20590b10350c89a`
- **UTC**: 2026-08-16（审查会话）
- **范围**: 仅 CPU。未 SSH / 开机 / 训练 / commit / push / launch。除本报告外未写任何文件。

---

## 0. 结论摘要

E3 CPU 适配器、launcher、加性接线、单测、未签字收据逐项核对通过。**授权 fail-closed 全链路验证成立**：E2 已签收据、`execution_authorized=false` 草稿、`steps_301_plus=true`、`train_from_dense_merge=true` 全部被 launcher 内嵌校验 REJECT；resume-gate 为 [200, 300)；lifetime `TRAIN_STEPS=300`；`HANG_DUMP_SECS=0` 在 print-env 且 execute 路径 fail-closed；收据草稿不可执行；R3/R4@300 非义务（下一到期 400）；look@300 为义务但不由训练收据/launcher 发射；未写 `r3_r4_jra_clean=true`；接线纯加性；E2 测试仍绿。绑定 sha 全部与磁盘一致（`shasum -a 256` 独立复核）。

唯一 nit：worker 报告 §4 中 preflight `manifest_sha256=7741399c…` 与本机当前复算值 `7e223751…` 不一致（报告内文件 sha 表全部吻合，仅此一个 preflight 汇总值过期）。不影响授权语义（收据 `executed_module_digests=PENDING_ORCHESTRATOR_MANIFEST_AT_SIGNING`，签字时 orchestrator 重新生成）。

---

## 1. 必须核对 10 项

### 1.1 授权 fail-closed — ✅ PASS

从 `launch_p5_t4_phase_e3.sh` 原样提取内嵌收据校验片段（heredoc），逐 fixture 复跑：

| fixture | 结果 |
|---|---|
| E2 已签收据（副本） | **REJECT**（无 phase_E3 授权边界） |
| E3 DRAFT（`execution_authorized=false`） | **REJECT**（launcher 有显式 `execution_authorized is not True` 检查，E2 launcher 没有该项，E3 是新增） |
| 已签 E3 式样 + `steps_301_plus=true` | **REJECT** |
| 已签 E3 式样 + `phase_E3_and_beyond=true` | **REJECT** |
| 已签 E3 式样 + `training=false` | **REJECT** |
| 已签 E3 式样 + `t5_holdout=true` | **REJECT** |
| 已签 E3 式样 + `holdout_access=true` | **REJECT** |
| 已签 E3 式样 + `train_from_dense_merge=true` | **REJECT** |
| 已签 E3 式样（阳性对照，全边界合规） | **ACCEPT** |

校验采用 `phase_E3` **或** `phase_E3_wave_steps_201_300` 任一为 true 即过（E2 launcher 同构的 OR 语义），与 E2 行为对齐，按审查口径不算缺陷。

### 1.2 resume — ✅ PASS

- 适配器 meta `resume_from=ART_0200`、`prior_phase=E2`；收据 `training_continuation_constraints` 显式 `resume_art_0200_training_state`（weights+optimizer+LR+RNG+sampler/ledger）、`forbid_train_from_dense_merge=true`、`train_from_dense_01b5308f_forbidden=true`。
- 0200 dense `01b5308f…` 在收据中只标 `dense_derivative_only=true`（eval 导数），未当作续训权重。
- resume-gate 逻辑（脚本内 `10#$LATEST_CKPT` 数值比较）复跑：199 → REFUSE（<0200）；200 / 250 / 299 → RESUME OK；300 → REFUSE（>=0300，E3 已完成）。区间严格 **[200, 300)**。

### 1.3 lifetime cap — ✅ PASS

- `phase_e3_env()["TRAIN_STEPS"]="300"`（print-env 实测 `export TRAIN_STEPS='300'`）。
- manifest = schedule 201–300：两次独立 build 字节级相同（`cmp` IDENTICAL），800 rows / 6400 rollouts，首 8 行 `phase_e3_step=201`（slots 0–7）、末 8 行 `phase_e3_step=300`。
- cyclic 映射测试 `test_load_scenarios_cyclic_art_step200_is_schedule_201` 通过：ART 200 → 前 8 行（schedule 201）；ART 299 → 后 8 行（schedule 300）；ART 199 wrap 到 800-list 末尾（E3 从不从那里开）。
- manifest sha 实测 `ca8b3db3…` == 代码内 pin（非 `"0"*64`）。

### 1.4 HANG_DUMP_SECS=0 — ✅ PASS

- print-env 实测 `export HANG_DUMP_SECS='0'`。
- execute 路径 fail-closed：source `phase_e3.env` 后 `if [[ "${HANG_DUMP_SECS:-}" != "0" ]]; then refuse`。
- 新文件全树 grep 无 `HANG_DUMP_SECS=600` / 无 600 残留。

### 1.5 收据草稿不能当授权 — ✅ PASS

- `execution_authorized=false`；`status=DRAFT_NOT_SIGNED_EXECUTION_NOT_AUTHORIZED`；`owner_signature=NOT_PRESENT_NOT_FORGED`。
- `host.hostname=TO_BE_VERIFIED_AT_POWER_ON`（≠ 旧 E2 hostname `autodl-container-5l8crzl3la-2a89d049`）；`ssh_alias=autodl_digitalcnzz`。
- launcher 实测 REJECT 该草稿（见 1.1）。
- `document_type=ORCHESTRATOR_RECORDED_OWNER_P5_T4_PHASE_E3_WAVE_RECEIPT_DRAFT`，与 E2 DRAFT 同一 schema 家族（逐键对照：E2 有 receipt_amendment/implementation_commit/executed_module_manifest_sha256 等签字时字段，E3 DRAFT 正确未填）。

### 1.6 R3/R4@300 非义务；look@300 义务但不由训练收据发射 — ✅ PASS

- 收据 `r3_r4_at_300=false`（note：下一冻结到期 400）；`r3_r4_at_400=true`（note：义务属更后波，本收据不授权执行）；`futility_at_300=true`（300 look 时再评；缺 look = 未评，不是 pass）。
- `look_step300=true` + `look_step300_note`（E3 窗内义务，**NOT launched with this E3 train receipt/script**）。
- launcher 全文 grep：无任何 look 启动代码（仅注释与 `look_not_launched=1` 标记）。
- `ops_sop.stop_at_300`：停训 hard stop，**不自动开 look**。
- `budget.step300_look_episodes=4800` 仅记录义务，另窗另张收据。

### 1.7 不把 R3/R4 PASS 写成 `r3_r4_jra_clean=true` — ✅ PASS

- `look_binding.r3_r4_jra_clean=false`；`this_is_descriptive_not_t5_verdict=true`；`gates_unchanged_after_look200=true`。
- 新文件 grep `r3_r4_jra_clean.*true` 仅命中反向禁令键 `write_r3_r4_jra_clean_true_without_jra_reattest=false`（方向正确）。
- 未改任何 look / R3 / R4 产物（git 变更面核对，见 §3）。

### 1.8 接线加性；E2 测试仍绿 — ✅ PASS

- `git diff a4c4f64` 只动 4 个允许文件：`train_grpo.py`（stream1 豁免集合 + `t4_phase_e3` 分支 + `_absolute_step_lr` 集合）、`minloop_launcher.py`（`_assert_v3_runtime_gate` E3 分支 + surface 串 + 授权 log 集合 + stream1/schedule 集合）、`preflight.py`（+2 模块路径）、`sync_and_preflight.sh`（`remote_phase_e3` + usage/case）。全部为扩集合/加平行分支，E2 分支原样未动。
- 复跑 `env -u PYTHONPATH uv run pytest tests/unit/test_plan030_p5_t4_phase_e3.py tests/unit/test_plan030_p5_t4_phase_e2.py -q` → **16 passed in 1.81s**（E3 8 + E2 8；E2 测试文件未改）。

### 1.9 绑定 sha 与磁盘一致 — ✅ PASS

本机 `shasum -a 256` 独立复核（全部与 brief §2 / 报告一致）：

| 项 | 值 | 核对 |
|---|---|---|
| E3 适配器 `phase6/plan030_p5_t4_phase_e3.py` | `83aa7af36103e3355f4b893efeeb59ec1529115cb2e8ca83599342673e31f994` | ✅ |
| E3 launcher `launch_p5_t4_phase_e3.sh` | `f7d1c1c42198ed79638be9f9a07464db0f8e5365491e81a19e9183f2284d2722` | ✅ |
| E3 测试 | `2ada5a16b337e3e535bd72e3adc17dd354cad8d99e9f44c9b5a56499d0d99895` | ✅ |
| E3 DRAFT 收据 | `ef33b769a77bf5aaee64d7c77b104d58544ed81c6735d0f03890beedd0f0e66e` | ✅ |
| DRAFT sidecar 内容 | 同 `ef33b769…` | ✅（sidecar 与文件一致） |
| membership tasks | `8fbc21c1…` | ✅ |
| 200 look file | `b6444e72…` | ✅ |
| 200 analysis | `32e6d467…` | ✅ |
| 0200 lineage | `e4856303…` | ✅ |
| R3 result | `9775ddfe…` | ✅ |
| R4 result | `b926c4e6…` | ✅ |
| disposition | `56b1064a…` | ✅ |
| E2 已签收据 file sha | `2e69e8f9…` | ✅ |
| schedule sha（schedule_meta 内 `schedule_sha256`） | `4a333760…` | ✅（E1/E2/E3 同一份） |
| E3 manifest（两次 build） | `ca8b3db3…` == 代码 pin | ✅ |

### 1.10 复跑 — ✅ PASS

命令与输出见 §2。E3/E2 共 16 个测试全绿；CLI 四子命令实测；launcher fixture 矩阵实测；resume-gate 边界实测；mypy/ruff/bash -n 复核。

---

## 2. 复核记录（本次独立执行）

| 检查 | 命令/方式 | 结果 |
|---|---|---|
| 单测 | `env -u PYTHONPATH uv run pytest tests/unit/test_plan030_p5_t4_phase_e3.py tests/unit/test_plan030_p5_t4_phase_e2.py -q` | `16 passed in 1.81s` |
| build 确定性 | `build-manifest` 两次到独立目录 + `cmp` | exit=0 ×2；字节 IDENTICAL；sha `ca8b3db3…` 一致且 == pin |
| load-check | `python -m phase6.plan030_p5_t4_phase_e3 load-check` | status=PASS, scenarios=800 |
| verify-gate 满 env | 构造 E3 全 env | PASS（freeze_id=p5-t4-phase-e3-manifest-v1） |
| verify-gate 换 E2 token | E2 token `p5-t4-phase-e2-wave-steps-101-200-v1` | `P5_T4_E3_FAIL_CLOSED: …wrong T4 E3 token` |
| print-env | 全量 76 行 | `TRAIN_STEPS='300'`、`HANG_DUMP_SECS='0'`、`EXACT_MANIFEST_MODE='t4_phase_e3'`、fuse consecutive=1000000、`DEDICATED='1'`、`ART_ROLLOUT_WEIGHTS_MODE='merged'`、E3 token |
| 绝对 LR | `lr_for_step(201)=7.573e-6` vs 本地 300-step cosine @200 `4.729e-6` | 绝对位 ≠ 本地窗中点 ✅（测试 `test_absolute_lr_art_step200_not_local_cosine` 绿） |
| minloop gate | `_assert_v3_runtime_gate` 满 E3 env | 接受 E3 surface（测试绿） |
| launcher 收据校验 | 提取 heredoc 跑 14 个 fixture | 拒 13 / 阳控 ACCEPT（§1.1） |
| resume-gate | 数值边界 199/200/250/299/300 | REFUSE/RESUME×3/REFUSE ✅ |
| preflight `check` | CPU 只读 | status=PASS，module_count=59，含 2 个 E3 模块路径；aggregate `7e223751…` 独立重算一致（trailing-newline canonical） |
| ruff | 新 + 改 5 个 .py | `All checks passed!` |
| mypy --strict | E3 vs E2 模块 | 两者均恰 7 个既有传递导入报错（`phase3/data/convert_stream1_to_llamafactory.py`），E3 与 E2 基线一致 |
| bash -n | e3/e2 launcher + sync_and_preflight.sh | 全过 |
| 变更面 | `git diff a4c4f64 --stat` + untracked | 仅 4 个允许文件修改 + 8 个允许 untracked；无 look/R3/R4/membership/contract/schedule/E2 测试改动 |

---

## 3. 变更面核对（vs 基线 `a4c4f64`）

- 修改（4）：`phase6/art/minloop_launcher.py`（+23/−2）、`phase6/art/train_grpo.py`（+31/−2）、`phase6/cuda-packets/P5-T4-GRPO/sync_and_preflight.sh`（+32）、`phase6/plan030_p5_t4_preflight.py`（+2）。均纯加性。
- 新增（允许清单内）：E3 适配器、E3 launcher、E3 测试、DRAFT 收据 + sidecar、worker 报告、两份 brief。
- 禁止写清单全部未触碰；`executed_module_manifest.json` 未被重写（evidence 目录无该文件，签字时由 orchestrator 生成）。

---

## 4. 收据内容核对（Sol Q3 十条 ↔ 绑定位置）

1. 精确阶段范围 → `authorization_boundaries`（phase_E3/steps_201_300=true；steps_301_plus/phase_E3_and_beyond=false）✅
2. Resume 身份 → `training_continuation_constraints` + `identities`（resume_art_0200_training_state；dense 仅 eval 导数）✅
3. 前序证据哈希 → `identities`（200 look / lineage / R3/R4 / disposition / E2 收据）✅
4. 携带状态 → `look_binding`（R2 全 0、futility applies+fires=false、0200 PROMOTION_INELIGIBLE、gates_unchanged_after_look200）✅
5. 审计处置 → `look_binding.r3_r4_disposition`（R3 PASS Δ−4.1667pp；R4 PASS 开场泄漏 0）✅
6. 不变科学 pin → `unchanged_scientific_pins`（schedule/K=8/8 groups/绝对 LR/KL 0.08/membership 谓词/reward-v3/JRA+flash/sim 身份）✅
7. 运维缓解 → `fuse_authorized_semantics`（点名再授权，非"沿用 E2 env"；probe skip ≠ pass）+ `hang_dump_secs=0` ✅
8. 预算与 run 绑定 → `budget`（train 6400；reserve 1600 shared pool、`e3_draw=remaining_after_e1_and_e2` 未编造整数、measure-at-launch 不 reset、owner_decision=A；adjudicator 10000 calls/RMB 10 照 E2 且注明 look@300 另算；wall-clock Rule 5 口径与 `docs/orchestrator-workflow-rules-gpu-rounds.md` Rule 5 原文一致）✅
9. 波末义务 → `ops_sop.stop_at_300` + `obligations_at_300`（停训；不自动开 look；R3/R4 下一到期 400；look 另张收据）✅
10. 明确禁止 → `not_authorized`（T5/holdout/301+/dense 训/改门/0200 当 T5/本草稿下 launch/自动发 300 look/写 jra_clean=true/commit/push/换 reward·judge·sim/改阈值·面板·种子/新任务生成）✅

`replacement_reserve` 未写剩余整数（本机无 ledger）→ 符合审查口径。`executed_module_digests=PENDING_ORCHESTRATOR_MANIFEST_AT_SIGNING` → 符合审查口径。

---

## 5. Nits（不阻塞）

1. **worker 报告 preflight 汇总值过期**：报告 §4 写 preflight `manifest_sha256=7741399c…`，本机当前复算（59 模块、trailing-newline canonical）为 `7e223751…`，且 `preflight check` 现跑一致。报告内逐文件 sha 表全部与磁盘吻合，仅此一个聚合值对不上（推测为报告写作时点早于最终编辑）。无授权影响：DRAFT 的 digests 本就是 `PENDING_ORCHESTRATOR_MANIFEST_AT_SIGNING`，签字时 orchestrator 在精确 commit 上重新生成并绑定。建议 worker 后续报告以最终文件的复算值为准。
2. **launcher 校验 OR 语义**：`phase_E3` / `phase_E3_wave_steps_201_300` 任一为 true 即通过边界检查（单独删 `phase_E3` 仍 ACCEPT）。与 E2 launcher 完全同构，且两键在收据中恒同时为 true，不构成授权漏洞；按审查口径记 nit 备查。

---

## 6. 结论

- 未发现会错授权、会训错权重、会跑过 300、会默默改回 dump、会把草稿当授权的问题。
- E3 适配器 = E2 同构抄写 + 正确常量（201/300/300/800/6400/ART_0200/E2/pin sha）；launcher 在 E2 基础上新增 `execution_authorized` 显式检查与 HANG_DUMP_SECS 拒跑检查（更严，方向正确）。
- 复跑全绿：E3 8 测试 + E2 8 测试；launcher 拒收矩阵 13 REJECT / 1 阳控 ACCEPT；resume-gate [200,300) 边界正确。
- 收据 DRAFT 完整覆盖 Sol Q3 十条与 brief §5 全部必填字段，方向逐项正确，且本身不可执行。
- 唯一 nit（报告内一个过期的 preflight 聚合值）不涉及任何授权/训练/停跑语义。

---

REPORT_PATH: /Users/sunxichen/Projects/agentic-gov-wt-p5-t4-w13-e3/phase6/handoff/p5_t4_r2_e3_review.md
VERDICT: APPROVE_WITH_NITS
STATUS: PASS
