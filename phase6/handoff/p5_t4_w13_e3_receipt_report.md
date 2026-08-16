# P5-T4 W13 — E3 CPU adapter + launcher + unsigned receipt — 报告

> Orchestrator note（2026-08-16）：R2 复算 preflight 聚合 sha 现为 `7e223751…`，本报告 §4 的 `7741399c…` 是写作时点的过期值。不改授权语义；签字时按 Rule 2 重新生成 `executed_module_digests`。

- **Worker**: W13（worktree `p5-t4-w13-e3`）
- **实现基线 commit（implementation_base_commit）**: `a4c4f64a6028f0a8ec841a6fc20590b10350c89a`
- **科学身份分支**: `sunxichen/phase6-rl-exp`（receipt 记实现基线 commit，不记 worktree 分支）
- **UTC**: 2026-08-16T12:00:23Z
- **范围**: 仅 CPU 起草。未 commit / push / SSH / 开机 / 训练 / 评测 / 碰 holdout。**未 launch。**

---

## 1. 一句话交付

照 E2 抄出 E3：新 adapter `phase6/plan030_p5_t4_phase_e3.py`（exact manifest = schedule 201–300，ART lifetime `TRAIN_STEPS=300`，resume `ART_0200`），新 launcher `launch_p5_t4_phase_e3.sh`，加性接线 4 处，单测 8 个全绿（E2 8 个仍绿），**未签字** E3 continuation receipt（`execution_authorized=false`）+ sha256 sidecar，本报告。

---

## 2. 文件清单与 sha（本机 `shasum -a 256` 核对）

| 文件 | SHA-256 |
|---|---|
| `phase6/plan030_p5_t4_phase_e3.py` | `83aa7af36103e3355f4b893efeeb59ec1529115cb2e8ca83599342673e31f994` |
| `phase6/cuda-packets/P5-T4-GRPO/launch_p5_t4_phase_e3.sh` | `f7d1c1c42198ed79638be9f9a07464db0f8e5365491e81a19e9183f2284d2722` |
| `tests/unit/test_plan030_p5_t4_phase_e3.py` | `2ada5a16b337e3e535bd72e3adc17dd354cad8d99e9f44c9b5a56499d0d99895` |
| `phase6/artifacts/plan030_p5_t4_packet_evidence/owner_phase_e3_wave_receipt.DRAFT.json` | `ef33b769a77bf5aaee64d7c77b104d58544ed81c6735d0f03890beedd0f0e66e` |
| `phase6/artifacts/plan030_p5_t4_packet_evidence/owner_phase_e3_wave_receipt.DRAFT.json.sha256` | `a115d2db852563b34c74d6437495156c26af72235ac985965775931fef8a5bdd` |

### E3 exact manifest（`phase_e3_exact_manifest.jsonl`）

- manifest sha（两次独立 build 字节/sha 一致）: **`ca8b3db3785043de2246836d0aa7212d9f874aef43926f6ae57ac377facf7411`**
- schedule sha（E1/E2/E3 同一份）: `4a333760b28f860d6167354f490e97f231230ee16016d498786b41d707aec849`
- membership tasks sha: `8fbc21c18950396934cf918f11240436d171601b36d856e2bda2ee09c3191825`
- 800 rows / 6400 rollouts；role_counts = breadth_bridge 200 / finish_anchor 200 / rare_action_core 400（与 E2 同构）

### 绑定 sha（brief §2 上游事实，均已 `shasum -a 256` 核对）

| 项 | 值 | 核对 |
|---|---|---|
| E2 收据 file sha | `2e69e8f97682400304d43c92e12354e04f5d49f1a41f13ecaa21324387362179` | ✅ 与本机一致 |
| 200 look file sha | `b6444e725fedc4c7eb6560a85a61de5d8d51a06018d462f0bdc379468ef3c0f5` | ✅ 与 brief 表一致（brief 提供） |
| 200 analysis sha | `32e6d467488e8f60f1d5011873e0ad0dbebfa093bf61543c7fc234a6262836b0` | ✅ 与 brief 表一致 |
| 0200 lineage sha | `e4856303924acff8eada221d6fcf6ef0c03ab295efc812e254f7e774d2941e75` | ✅ 与 brief 表一致 |
| R3 result sha | `9775ddfed1898e839d17c2f4d91d39bc023838abe8ab95f382fd519089b39f7b` | ✅ 本机核对一致 |
| R4 result sha | `b926c4e66fb4bf14edd36afe853c30d7ea0f42cb5ab17a104575d0de43dcd899` | ✅ 本机核对一致 |
| disposition sha | `56b1064a16b5e8992816f90fc95ec41b969aec5b1b649f1fb139b5faac63f8d9` | ✅ 本机核对一致 |

> 200 look file / analysis / lineage 三项为 brief 表直接提供（本机无对应副本或未另行校验的文件），报告中注明来源为 brief §2，不改动任何 look 产物。

---

## 3. 字段对照表（E2 → E3）

| 常量 | E2 值 | E3 值 |
|---|---|---|
| FIRST / LAST | 101 / 200 | **201 / 300** |
| WAVE_STEPS | 100 | 100 |
| ART_TRAIN_STEPS（lifetime） | 200 | **300** |
| TOTAL_GROUPS / ROLLOUTS | 800 / 6400 | 800 / 6400 |
| FREEZE_ID | `p5-t4-phase-e2-manifest-v1` | `p5-t4-phase-e3-manifest-v1` |
| EXACT_MANIFEST_MODE | `t4_phase_e2` | `t4_phase_e3` |
| V3 token | `p5-t4-phase-e2-wave-steps-101-200-v1` | `p5-t4-phase-e3-wave-steps-201-300-v1` |
| MANIFEST / META 文件名 | `phase_e2_exact_manifest.jsonl` / `phase_e2_manifest_meta.json` | `phase_e3_exact_manifest.jsonl` / `phase_e3_manifest_meta.json` |
| 行字段前缀 | `phase_e2_step/slot/role/band` | `phase_e3_step/slot/role/band` |
| resume_from | `ART_0100` | `ART_0200` |
| prior_phase | `E1` | `E2` |
| HANG_DUMP_SECS | `"0"` | `"0"`（print-env 必带） |
| MANIFEST_SHA256 | `5ee84dc8…` | `ca8b3db3…`（已 pin，非 `"0"*64`） |

---

## 4. 加性接线（只扩集合/加平行分支，未改 E2 行为）

| 文件 | 改动 |
|---|---|
| `phase6/art/train_grpo.py` | stream1 豁免集合加入 `t4_phase_e3`；`t4_phase_e2` 分支后加 `elif mode == "t4_phase_e3"`（load `load_t4_phase_e3_scenarios`，要求 train_steps=300 / groups=8 / K=8）；`_absolute_step_lr` 集合加入 `t4_phase_e3` |
| `phase6/art/minloop_launcher.py` | `_assert_v3_runtime_gate` 加 `t4_phase_e3` 分支（E3 manifest/schedule/token pin）；surface 字符串加 E3；授权 log 集合加入 `t4_phase_e3`；stream1 豁免 / schedule 必需集合加入 `t4_phase_e3` |
| `phase6/plan030_p5_t4_preflight.py` | executed module 列表加 `phase6/plan030_p5_t4_phase_e3.py` 与 `launch_p5_t4_phase_e3.sh`（59 个模块） |
| `phase6/cuda-packets/P5-T4-GRPO/sync_and_preflight.sh` | 加 `remote_phase_e3`（抄 `remote_phase_e2`）；usage/case 加 `--remote-phase-e3-preflight` / `--remote-phase-e3-launch`；execute 需 `PLAN030_P5_T4_PHASE_E3_EXECUTE=1` |

E2 收据校验、E2 loader、E2 env、E2 测试均未改动。`git diff` 确认改动为纯加性。

---

## 5. 测试结果

命令（照 brief §4.4）：

```
env -u PYTHONPATH uv run pytest tests/unit/test_plan030_p5_t4_phase_e3.py tests/unit/test_plan030_p5_t4_phase_e2.py -q
```

输出：`16 passed in 1.80s`（E3 8 个 + E2 8 个，E2 未改、仍绿）。

E3 覆盖（≥ brief 要求 7 项）：

1. `test_build_manifest_shape` — 201–300 / art_train_steps=300 / 800 groups / 6400 rollouts / sha pin ✅
2. `test_build_manifest_deterministic` — 两次 build 字节/sha 确定 ✅
3. `test_load_scenarios_cyclic_art_step200_is_schedule_201` — ART 200 → 前 8（schedule 201）；ART 299 → 后 8（schedule 300）；ART 199 wrap 到 800-list 末尾 ✅
4. `test_gate_passes_with_full_env` + `test_gate_refuses_e2_token` ✅
5. `test_minloop_gate_t4_e3_surface_accepted` — minloop `_assert_v3_runtime_gate` 接受 E3 surface ✅
6. `test_absolute_lr_art_step200_not_local_cosine` — absolute `lr_for_step(201)`≈7.573e-6 > 7.4e-6，≠ 本地 cosine（4.729e-6）✅
7. `test_env_block_pins` — TRAIN_STEPS=300 / EXACT_MANIFEST_MODE=t4_phase_e3 / HANG_DUMP_SECS=0 / fuse consecutive=1000000 / DEDICATED=1 / merged ✅

静态检查：

- `ruff check`：新 .py + 改过的 .py 全过（`All checks passed!`）。
- `mypy --strict phase6/plan030_p5_t4_phase_e3.py`：与 E2 模块**完全相同的**既有传递导入报错（`phase3/data/convert_stream1_to_llamafactory.py` 缺 py.typed 7 条），非本文件引入；E2 同样 7 条，E3 与 E2 基线一致。
- `bash -n`：`launch_p5_t4_phase_e3.sh`、`sync_and_preflight.sh`（改后）、`launch_p5_t4_phase_e2.sh`（未改）全过。
- preflight（CPU，只读）`check`：`status=PASS`，module_count=59，manifest_sha256=`7741399c981b99fad2ec05165de5e4ab9e5aa83cf9b9bc0f7f0c4282d56cc8e4`。**未**重写 tracked 的 `executed_module_manifest.json`（签字时由 orchestrator 在远端重新生成）。
- CLI：`build-manifest` / `load-check` / `verify-gate`（满 env PASS；换 E2 token FAIL exit=2）/ `print-env`（含 `TRAIN_STEPS=300`、`HANG_DUMP_SECS=0`、`EXACT_MANIFEST_MODE=t4_phase_e3`、fuse consecutive=1000000、DEDICATED=1、merged）全验证。

### 验收 8：launcher 收据校验拒绝演示（临时 fixture，未改已签文件）

用从 `launch_p5_t4_phase_e3.sh` 原样抽出的内嵌校验片段跑临时 fixture：

| fixture | 结果 |
|---|---|
| E2 已签收据（副本） | **REJECT**（phase_E3 不在授权边界） |
| E3 DRAFT（`execution_authorized=false`） | **REJECT**（新增显式 `execution_authorized is not True` 检查） |
| `steps_301_plus=true` | **REJECT** |
| `train_from_dense_merge=true` | **REJECT** |
| 合法 signed E3 式样（阳性对照） | **ACCEPT** |

resume-gate 逻辑（镜像脚本逻辑）：ckpt 199 → REFUSE（<0200）；200/250/299 → RESUME OK；300 → REFUSE（>=0300，E3 已完成）。

---

## 6. 未签字收据（DRAFT）

路径：`phase6/artifacts/plan030_p5_t4_packet_evidence/owner_phase_e3_wave_receipt.DRAFT.json`
sidecar：`owner_phase_e3_wave_receipt.DRAFT.json.sha256`（DRAFT 文件 sha `ef33b769…`）

关键字段：

- `document_type` = `ORCHESTRATOR_RECORDED_OWNER_P5_T4_PHASE_E3_WAVE_RECEIPT_DRAFT`
- `status` = `DRAFT_NOT_SIGNED_EXECUTION_NOT_AUTHORIZED`
- `execution_authorized` = **false**
- `owner_signature` = `NOT_PRESENT_NOT_FORGED`
- `implementation_base_commit` = `a4c4f64a6028f0a8ec841a6fc20590b10350c89a`
- `phase` = `E3`；`host.hostname` = `TO_BE_VERIFIED_AT_POWER_ON`；`host.ssh_alias` = `autodl_digitalcnzz`
- `executed_module_digests` = `PENDING_ORCHESTRATOR_MANIFEST_AT_SIGNING`

`authorization_boundaries` 逐项（方向已核对）：

| 键 | 值 |
|---|---|
| phase_E3 / steps_201_300 / phase_E3_wave_steps_201_300 | true |
| phase_E3_and_beyond / steps_301_plus | false |
| training | true（仅 201–300） |
| cuda | true（仅签字后；cuda_note 注明 DRAFT 不可执行） |
| t5_holdout / holdout_access | false |
| train_from_dense_merge | false |
| promote_0200_to_t5 | false |
| change_frozen_gates_after_look200 | false |
| look_step300 | true（E3 窗内义务，**不由本脚本发射**） |
| r3_r4_at_300 | **false**（下一到期 400） |
| r3_r4_at_400 | true（义务属更后波，本收据不授权执行） |
| futility_at_300 | true（300 look 时再评；缺 look = 未评，不是 pass） |
| write_r3_r4_jra_clean_true_without_jra_reattest | false |
| ckpt_0059_0060_main_look | false |
| phase_E3_episodes=6400 / phase_E3_train_steps=100 / groups=8 / k=8 | true |
| art_dedicated_topology=true / art_rollout_weights_mode="merged" | true |
| provider_generation=false / probe_episodes_beyond_6400=false / hang_dump_secs=0 | 已写 |

Sol Q3 收据十条 ↔ receipt 绑定位置：

1. 精确阶段范围 → `authorization_boundaries`（phase_E3 / steps_201_300 / steps_301_plus=false）
2. Resume 身份 → `training_continuation_constraints` + `identities.source_adapter_0200_*`（`resume_art_0200_training_state`；dense `01b5308f` 只标 eval 导数）
3. 前序证据哈希 → `identities`（200 look / lineage / R3/R4 / disposition）
4. 携带状态 → `look_binding`（R2 全 0、futility applies+fires=false、0200 PROMOTION_INELIGIBLE）
5. 审计处置 → `look_binding.r3_r4_disposition`（R3 PASS Δ−4.17pp；R4 PASS opening leak 0）
6. 不变科学 pin → `unchanged_scientific_pins`
7. 运维缓解 → `fuse_authorized_semantics` + `authorization_boundaries.hang_dump_secs=0`
8. 预算与 run 绑定 → `budget`（train 6400 / reserve 1600 shared pool / adjudicator 10000 calls·RMB 10 / wall-clock Rule 5）
9. 波末义务 → `ops_sop.stop_at_300` + `obligations_at_300`（停训；**不自动开 look**；R3/R4 下一到期 400）
10. 明确禁止 → `not_authorized`（T5、holdout、301+、dense 训、改门、0200 当 T5、本草稿下 launch、自动发 300 look、写 jra_clean=true、commit/push、换 reward/judge/sim、改阈值/面板/种子、新任务生成）

`look_binding` 绑 200 look 数字（p_baseline 0.56167 / p_candidate 0.80375 / Δ 0.24208；U95 0.28039 / U99 0.29816；终局 Escalate +0.0475 / Finish +0.11125 / FWR +0.5675；R2 无红 consecutive 全 0 hard_pause=false；futility applies=true fires=false；0200 HV L99 0.09635 / format L99 0.09476 均不合格）+ R3/R4 disposition PASS + `r3_r4_jra_clean=false` + `this_is_descriptive_not_t5_verdict=true` + `gates_unchanged_after_look200=true` + `atomic_hash_bound=true`。

`fuse_authorized_semantics` 点名再授权（非“沿用 E2 env”）：`PHASE6_FUSE_QUALITY_CONSECUTIVE_STEPS=1000000`、`PHASE6_FUSE_PROBE_ENABLED=1`（exact-manifest val 空 → probe skip，skip ≠ pass）、`A_CLASS_QUALITY_CONTRACT.consecutive_train_breach` = probe-escalation 非 direct kill，`reauthorized_for_e3=true`。

`topology.train_e3` = ART dedicated（同 E2 train）；`topology.look_300` 记录“与 200 相同的 T3b 双 worker + full-trajectory persist”，注明**不由本收据发射**。

---

## 7. NEEDS_ORCHESTRATOR 清单

1. **E3 收据签字**：本 DRAFT 需 owner 签字（`execution_authorized=true`、`owner_signature` 由 owner/orchestrator 填），签字前**禁止** CUDA / 开机 / 训练。
2. **执行清单冻结**：`executed_module_digests` 为 `PENDING_ORCHESTRATOR_MANIFEST_AT_SIGNING`；签字时 orchestrator 需在精确 commit 上重新生成 `executed_module_manifest.json` 并绑定（本 worktree 未重写 tracked manifest，避免越权写）。
3. **Replacement reserve 剩余量**：`e3_draw=remaining_after_e1_and_e2`，本机无 exposure ledger 副本，**未编造剩余整数**；需在主机 launch 时 measure-at-launch（不 reset pool，owner_decision=A shared_full_t4_pool）。
4. **hostname**：`TO_BE_VERIFIED_AT_POWER_ON`；重启后 hostname 会变，签字时当场核验并回填。
5. **look@300 独立窗口**：4800 ep（300-dev×K8×2 臂，同 freeze / 同 seed 表）为义务但**不由本训练收据/launcher 发射**，需另张 look 收据。R3/R4@300 **不是**本波义务（下一到期 400）。
6. **source 树**：E3 真正发射时需用交接后的新 commit sync 新 source 树（launcher 种子路径已加 W11 树 `/root/autodl-tmp/agentic-gov-p5t4-source-8522d86e29fe` 作候选）。
7. **已知红**：mypy-gate(wandb) 为已知红，与本波无关；mypy --strict 在 `phase3/data/convert_stream1_to_llamafactory.py` 的传递导入报错与 E2 基线完全一致。

---

## 8. 红线合规

- 未签字、`owner_signature=NOT_PRESENT_NOT_FORGED`。
- 未开机 / SSH / 训练 / 评测 / 碰 holdout；未跑任何 remote 命令（`sync_and_preflight.sh` 只写代码）。
- 未改冻结阈值；未把 +24.2pp 写成 T5 / D-P5-2；未写 `r3_r4_jra_clean=true`。
- 未把 0200 dense `01b5308f` 当续训权重（收据显式 forbid）。
- 未 commit / push；未改 E1/E2/look 收据、look/R3/R4 产物、lineage、membership、contract、schedule、task board、`src/agentic_gov/**`。

---

REPORT_PATH: /Users/sunxichen/Projects/agentic-gov-wt-p5-t4-w13-e3/phase6/handoff/p5_t4_w13_e3_receipt_report.md
STATUS: PASS
