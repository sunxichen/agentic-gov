# P5-T4 W20 — E5 CPU adapter + launcher + unsigned receipt — 完成报告

> worker W20（worktree `p5-t4-w20-e5-train` @ `766a1baafe8d80c0bfb7cdc122f580eb001267d3`）
> 纯 CPU，未开机，未 SSH，未训，未 commit，未 push。本 brief 只授权 CPU 起草。

## 一句话

照 E4 抄 E5：新模块 `phase6/plan030_p5_t4_phase_e5.py`（schedule 401–500，
`TRAIN_STEPS=500` 生命周期，resume ART 0400）+ 新 launcher + 加性接线 +
E5 单测 + **未签字** continuation receipt（`execution_authorized=false`）。全部验收点通过。

## 1. 改了哪些文件

**新建**
- `phase6/plan030_p5_t4_phase_e5.py`
- `phase6/cuda-packets/P5-T4-GRPO/launch_p5_t4_phase_e5.sh`
- `tests/unit/test_plan030_p5_t4_phase_e5.py`
- `phase6/artifacts/plan030_p5_t4_packet_evidence/owner_phase_e5_wave_receipt.DRAFT.json`（+ `.sha256` sidecar）
- `phase6/handoff/p5_t4_w20_e5_train_report.md`（本文件）

**加性接线（只加 `t4_phase_e5` 白名单/分支，E4 行为不变）**
- `phase6/art/train_grpo.py`：exact-manifest stream1 豁免集合 + `_absolute_step_lr` mode 集合 +
  `elif mode == "t4_phase_e5"` loader 分支
- `phase6/art/minloop_launcher.py`：`_assert_v3_runtime_gate` 加 E5 分支 + surface 三元 +
  两个 exact-manifest 集合（stream1 豁免 / schedule 必需）+ 授权 print 集合
- `phase6/plan030_p5_t4_preflight.py`：executed-module 列表加 `phase_e5.py` 与 `launch_p5_t4_phase_e5.sh`
- `phase6/cuda-packets/P5-T4-GRPO/sync_and_preflight.sh`：`remote_phase_e5` + `--remote-phase-e5-preflight/launch` case
- `phase6/artifacts/plan030_p5_t4_preflight_evidence/executed_module_manifest.json`：Rule 2 再生（含两个 E5 模块 digest + 被改接线文件的刷新 sha）——这是 preflight 加性接线的自然产物

## 2. 字段对照表（E4 → E5）

| 常量 / 字段 | E4 值 | E5 值 |
|---|---|---|
| FIRST / LAST | 301 / 400 | **401 / 500** |
| WAVE_STEPS | 100 | 100 |
| ART_TRAIN_STEPS（生命周期） | 400 | **500** |
| TOTAL_GROUPS / ROLLOUTS | 800 / 6400 | 800 / 6400 |
| FREEZE_ID | `p5-t4-phase-e4-manifest-v1` | `p5-t4-phase-e5-manifest-v1` |
| EXACT_MANIFEST_MODE | `t4_phase_e4` | `t4_phase_e5` |
| V3 token | `p5-t4-phase-e4-wave-steps-301-400-v1` | `p5-t4-phase-e5-wave-steps-401-500-v1` |
| MANIFEST / META 文件名 | `phase_e4_exact_manifest.jsonl` / `phase_e4_manifest_meta.json` | `phase_e5_exact_manifest.jsonl` / `phase_e5_manifest_meta.json` |
| 行字段前缀 | `phase_e4_step/slot/role/band` | `phase_e5_step/slot/role/band` |
| resume_from | ART_0300 | **ART_0400** |
| prior_phase | E3 | **E4** |
| MANIFEST_SHA256 | `e75df8da…` | **`b235abd1c8bad5563d7408c9b9b662218bb08a9366f6aaba37b0b34442e3d851`** |
| HANG_DUMP_SECS | 0 | 0 |
| step_range | 301-400 | **401-500** |
| role_counts | breadth_bridge 200 / finish_anchor 200 / rare_action_core 400 | 同上（同构） |

launcher：lease_id `p5-t4-phase-e5-wave-steps-401-500`；env `PLAN030_P5_T4_PHASE_E5_EXECUTE`；
manifest → `$RUN_ROOT/preflight/e5/`；`OUTPUT_PATH=summary.e5.json`；ckpt 门 `[400,500)`；
sourcing 后 HANG_DUMP_SECS 必须为 0；NLI/.env 候选保留 E4 列表并加
`/root/autodl-tmp/agentic-gov-p5t4-source-437c2b5-look`；PATH 带 `vllm_runtime/.venv/bin`。

## 3. 绑定 sha（本次自 `shasum -a 256` 核对）

| 项 | sha256 |
|---|---|
| E5 exact manifest（`phase_e5_exact_manifest.jsonl`） | `b235abd1c8bad5563d7408c9b9b662218bb08a9366f6aaba37b0b34442e3d851` |
| owner_phase_e5_wave_receipt.DRAFT.json | `8ab327a35730db33d2415015437614c86bdbb30b636f64996f10b3de7a30b845` |
| owner_phase_e5_wave_receipt.DRAFT.json.sha256（内容=上 64 hex） | 文件自身 `742ddf31bda80e0e9f5f7ae276892ea3bcb6d2efefb83ca4e05dd335c00f2a34` |
| phase6/plan030_p5_t4_phase_e5.py | `0eee5c494e2b283b87c220c0d078ccf7a86f4ad4b480c69afe5a4d7f53b5859d` |
| launch_p5_t4_phase_e5.sh | `c8e221bdd2ac8284e5a7a59e1a277c3465d46acc901a59f7c0d882e2bad39265` |
| tests/unit/test_plan030_p5_t4_phase_e5.py | `d5170dec420aa9915946720bde4f2537091e0c8fd808090d6512c6c647552527` |

**不发明、留空待量**：ART **0400** adapter/dense tree sha = `TO_BE_MEASURED_AFTER_MERGE_AT_POWER_ON`
（E4 收据也未写回，收据里只写占位，签名时不伪造）。`e5_draw` 不从本机发明整数
（replacement reserve 1600 是 T4 池，剩余量 launch 时由 exposure ledger 实测）。

E5 收据内已核对并写死：r3r4@400 disposition sha `1f123a9b…`（自行 shasum 本 brief 指定文件）、
R3@400 result `7cb6992e…`、R4@400 result `a7d184bc…`、96-analysis `b6a14144…`、
look_step400.jsonl `6011523e…` / analysis `a632df73…`、E4 训收据 `d7838798…`、
E4 STEERING96 look `e97155ac…`、作废 4800 `2ded3dbc…`（勿发射）。

## 4. 测试结果

命令：
```
env -u PYTHONPATH uv run pytest tests/unit/test_plan030_p5_t4_phase_e5.py tests/unit/test_plan030_p5_t4_phase_e4.py -q
```
结果：**16 passed**（E5 8 项 + E4 8 项）。E4 测试未改、仍绿。覆盖：
1) manifest shape（401–500、art_train_steps=500、800 groups、6400 rollouts、sha pin）
2) 两次 build 字节/sha 确定
3) cyclic：ART 400→前 8（schedule 401）、ART 499→后 8（schedule 500）、ART 399 wrap
4) gate PASS full env；拒 E4 token
5) minloop `_assert_v3_runtime_gate` 接受 E5 surface
6) 绝对 LR：ART step 400 = lr_for_step(401) ≈ 3.658e-6，**非** lifetime-500 cosine 中点（≈6.49e-6）、非 re-zeroed 1e-5
7) env pins：`TRAIN_STEPS=500`、`EXACT_MANIFEST_MODE=t4_phase_e5`、`HANG_DUMP_SECS=0`、
   fuse consecutive=1000000、probe=1、DEDICATED=1、merged、E5 token

`print-env` 实测含 `TRAIN_STEPS='500'` 与 `HANG_DUMP_SECS='0'`。

**静态检查**：`ruff check` 对 5 个 .py 全过；`mypy --strict` 对新增模块
`phase6/plan030_p5_t4_phase_e5.py` 无任何报错。单测文件的 mypy 提示与已接受的 E4 测试
基线**完全同型**（`REWARD_BINDING_ID` 未显式导出、`_E5Cfg` 类型、dict type-arg）；
其余 mypy 红（train_grpo/minloop 既有 `PhaseE*Loaded` 赋值、wandb 已知）均属既有基线，
与本 brief 无关。

## 5. 未签字收据验收

`owner_phase_e5_wave_receipt.DRAFT.json`：
- `document_type=ORCHESTRATOR_RECORDED_OWNER_P5_T4_PHASE_E5_WAVE_RECEIPT_DRAFT`
- `status=DRAFT_NOT_SIGNED_EXECUTION_NOT_AUTHORIZED`；`execution_authorized=false`
- `owner_signature=NOT_PRESENT_NOT_FORGED`；`implementation_base_commit=766a1baafe8d80c0bfb7cdc122f580eb001267d3`
- `executed_module_digests=PENDING_ORCHESTRATOR_MANIFEST_AT_SIGNING`
- 授权边界方向逐项正确：`phase_E5/steps_401_500/phase_E5_wave_steps_401_500=true`；
  `phase_E5_and_beyond=false`；`steps_501_plus=false`；`training=true`（仅 401–500）；
  `cuda=true`（DRAFT 注明不可执行）；`t5_holdout/holdout_access=false`；
  `train_from_dense_merge=false`；`promote_0400_to_t5=false`；`change_frozen_gates_after_look300=false`；
  `look_step500=true`（计划，非本脚本发射）；`r3_r4_at_400=true` 且 `r3_r4_executed_at_400=true`（已执行 PASS）；
  `r3_r4_at_500=false`；`futility_at_200` applies=true fires=false、`futility_at_500=false`；
  `write_r3_r4_jra_clean_true_without_jra_reattest=false`；`ckpt_0059_0060_main_look=false`
- 附加：`phase_E5_episodes=6400`、`phase_E5_train_steps=100`、groups=8、k=8、
  `art_dedicated_topology=true`、`art_rollout_weights_mode=merged`、`provider_generation=false`、
  `probe_episodes_beyond_6400=false`、`hang_dump_secs=0`
- `budget`：wall_clock.train/look hours、adjudicator ceiling_live_calls / ceiling_rmb **全部 null**，
  `owner_decision=NO_HOUR_CAP_NO_DEEPSEEK_CAP`
- `not_authorized` 列全（T5、holdout、501+、dense 训、改门、0400 当 T5、草稿下 launch、
  自动 500 look、自动 E6、自动 R3/R4@500、写 jra_clean、commit/push、换 reward/judge/sim、
  改阈值/面板/种子、新任务生成、400 补重跑）
- `look_binding` 绑定 400 96-analysis（0.576/0.841/+0.266、SE≈0.046、U99+0.353、Esc+0.023/
  Finish+0.090/FWR+0.684）+ R2 consecutive 全 0 + `r3_r4_disposition_400` PASS/PASS +
  `r3_r4_jra_clean=false` + `this_is_descriptive_not_t5_verdict=true` + futility 在 200 说完
- `training_continuation_constraints`：resume ART 0400 训练态；forbid dense（0400 dense 路径标注 eval-derivative）；
  同一 run root；`steps_501_plus_forbidden=true`
- `ops_sop.stop_at_500`：硬停 500，不自动 look/E6/T5
- `topology.train_e5`=ART dedicated；`topology.look_500` 记录 96-task STEERING96 T3b 双 worker、
  两臂 fresh ckpt720 vs 0500、1536 eps，注明**不由本收据发射**（另走 `owner_phase_e5_look_step500_receipt.STEERING96`）
- expert_sources 列 5 个文件（含两份 consult + sufficiency addendum + handoff + r3r4@400 disposition）

**Launcher 收据校验（acceptance 9，临时 JSON fixture 实测）**：
| fixture | 结果 |
|---|---|
| E4 已签收据（phase_E4/steps_301_400） | **拒** |
| E5 DRAFT（execution_authorized=false） | **拒** |
| E5 `steps_501_plus=true` | **拒** |
| E5 `train_from_dense_merge=true` | **拒** |
| E5 合法（execution_authorized=true，边界正确） | **接受**（rc=0） |

## 6. NEEDS_ORCHESTRATOR 清单（等验收 / 后续）

1. **签字** E5（401–500 only）→ 生成非 DRAFT、`execution_authorized=true` 的收据；power-on 时记录真实 hostname。
2. 开机后现量 **ART 0400** adapter/dense tree sha（收据当前为 `TO_BE_MEASURED_AFTER_MERGE_AT_POWER_ON`），不要发明。
3. launch 时从 exposure ledger 实测 **e5_draw = remaining_after_e1_e2_e3_e4**（不 reset 1600 池）。
4. 训到 500 后：备份 ART 0500 LoRA → merge-to-dense → 现量 hash。
5. 500 look 需**单独签名** `owner_phase_e5_look_step500_receipt.STEERING96` 后再发射（两臂 fresh，禁复用 400 baseline 臂）。
6. Rule 2 `executed_module_digests` 在签名时由 orchestrator 冻结为真实 manifest（本 DRAFT 用 `PENDING…`）。
7. **不要**自动发射 R3/R4@500 或 500 look 自训收据；R3/R4@500 非合同义务，如实记录即可。
8. **不要**写 `r3_r4_jra_clean=true`；**不要**把 +26.6pp 96 steering 当 T5/full-300 结论。
9. **不要 commit**（本 brief 已交付未 commit）。

## 7. 红线自查（全绿）

- 未签字 / 未伪造 `owner_signature`；`execution_authorized=false` → 任何人拿到 DRAFT 都不能开机/开训。
- 未碰 look 模块 / R3 / R4 / membership / contract / 已签收据 / task board / `src/agentic_gov/**` / E4 测试。
- 未写 `r3_r4_jra_clean=true`；未把 0400 dense 当续训权重；未抄 300/400 futility 再评；未发明 R3/R4@500 自动发射；
  未发射作废 `2ded3dbc…`；无小时/DeepSeek/RMB cap；未把 96 拼进 full-300 曲线；未 commit。

---

REPORT_PATH: /Users/sunxichen/Projects/agentic-gov-wt-p5-t4-w20-e5-train/phase6/handoff/p5_t4_w20_e5_train_report.md
STATUS: PASS
