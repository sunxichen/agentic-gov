# P5-T4 W22 — Independent review of E5 train (W20) + step-500 look (W21)

> Reviewer (independent, CPU only): reviewed both worktrees' working-tree diffs
> relative to `766a1baafe8d80c0bfb7cdc122f580eb001267d3`, ran the CPU unit
> suites in each tree, and re-ran the launcher L2 receipt gates against
> fixtures. No commit / push / SSH / CUDA / training / eval / holdout.
> **No w20/w21 implementation was modified** (worktree `git status` confirmed
> identical before and after review).

Brief: `phase6/handoff/p5_t4_brief_w22_e5_review.md`
W20: `/Users/sunxichen/Projects/agentic-gov-wt-p5-t4-w20-e5-train` (branch `p5-t4-w20-e5-train`)
W21: `/Users/sunxichen/Projects/agentic-gov-wt-p5-t4-w21-e5-look` (branch `p5-t4-w21-e5-look`)

Precondition check: both worktree report files exist and are `STATUS: PASS`:
- w20 `phase6/handoff/p5_t4_w20_e5_train_report.md` → `STATUS: PASS` ✅
- w21 `phase6/handoff/p5_t4_w21_e5_look_report.md` → `STATUS: PASS` ✅

---

## Lane 1 — W20 E5 train (resume ART 0400 → 500)

### 1.1 加性对照 E4（项 / w20 值 / 期望 / OK?）

| 项 | w20 值 | 期望（照 E4 平移） | OK? |
|---|---|---|---|
| 新模块 `phase6/plan030_p5_t4_phase_e5.py` | exists; 结构 = E4 逐行平移 | yes | ✅ |
| E4 模块/launcher/测试 是否被改 | `diff` vs base：byte-identical | 未改 | ✅ |
| `train_grpo.py` / `minloop_launcher.py` 接线 | 仅把 `t4_phase_e4` 集合扩为也含 `t4_phase_e5` + 并行 `elif` 分支 | 最小加性 | ✅ |
| `preflight.py` executed-module 列表 | 只加 `phase_e5.py` + `launch_p5_t4_phase_e5.sh` 两行 | 加性 | ✅ |
| `sync_and_preflight.sh` | 只加 `remote_phase_e5` + 两个 case（e5-preflight/launch） | 加性 | ✅ |
| `executed_module_manifest.json` | Rule-2 再生（digests 逐个核对一致；module_count 61→63） | 加性产物 | ✅ |
| runtime-gate surface（minloop `_assert_v3_runtime_gate`） | E5 分支与 E4 平行；表面文案 + 三元列全 | 同构 | ✅ |

### 1.2 数字 / 常量（项 / w20 值 / 期望 / OK?）

| 项 | w20 值 | 期望 | OK? |
|---|---|---|---|
| FIRST / LAST step | 401 / 500 | 401–500 | ✅ |
| WAVE_STEPS | 100 | 100 | ✅ |
| `TRAIN_STEPS`（生命周期 cap） | 500 | 500 | ✅ |
| resume | `ART_0400`（prior_phase=E4，同 run root `2e3d1699…`) | ART 0400 | ✅ |
| GROUP/SIZE_TOTAL | 8 / 8 / 800 / 6400 | 8×8→6400 | ✅ |
| `FREEZE_ID` / mode / token | `p5-t4-phase-e5-manifest-v1` / `t4_phase_e5` / `p5-t4-phase-e5-wave-steps-401-500-v1` | 照 E4 平移 | ✅ |
| MANIFEST_SHA256 pin | `b235abd1c8bad5563d7408c9b9b662218bb08a9366f6aaba37b0b34442e3d851`（build 两次字节确定性通过） | pin 非 `0*64` | ✅ |
| 循环映射 | ART 400→manifest 前 8（schedule 401）；ART 499→后 8（schedule 500）；399 wrap（E5 不从 399 开） | 测过 | ✅ |
| 绝对 LR | ART step 400 → lr_for_step(401) ≈ 3.658e-6，非本地窗/非中点/非 1e-5 | 绝对 cosine 1..500 | ✅ |
| ckpt resume-gate | `LATEST_CKPT < 400` 拒；`>= 500` 拒 → [400,500) | [400,500) | ✅ |
| print-env | `TRAIN_STEPS='500'`、`HANG_DUMP_SECS='0'`、`DEDICATED=1`、`merged`、E5 token | 实测 | ✅ |

### 1.3 红线合规（w20）

| 红线 | 结果 |
|---|---|
| `HANG_DUMP_SECS=0`（print-env + launcher 源 env 后 fail-closed） | ✅ env=`"0"`；launcher `!= "0"` → refuse |
| 禁写 `r3_r4_jra_clean=true` | ✅ 收据 `false`，代码无 |
| 不用 dense 当训练权重 | ✅ `train_from_dense_merge=false`，dense 标 eval-derivative；L2 拒 `=true`（独立验证见 §4） |
| futility 只评 200 | ✅ `futility_at_200` applies=true/fires=false；`futility_at_500=false`；不再评 300/400 |
| 不发明 R3/R4@500 自动发射 | ✅ `r3_r4_at_500=false` + `not_authorized:auto_start_r3_r4_at_500` |
| 不把 500 look 塞进训收据自动发射 | ✅ `not_authorized:auto_launch_look_step500_from_train_receipt`；launcher 不 launch look |
| 不发射作废 4800 `2ded3dbc…` | ✅ 仅历史记录/勿发射 |
| 收据无 hour/DeepSeek/RMB cap | ✅ ceiling 全 `null` + `owner_decision=NO_HOUR_CAP_NO_DEEPSEEK_CAP` |
| `execution_authorized=false` / `owner_signature=NOT_PRESENT_NOT_FORGED` / `status=DRAFT_...` | ✅ 逐字核对 |
| w20 不得发明 0400 adapter tree sha | ✅ `0400_adapter_tree_sha256` / `source_adapter_0400_tree_sha256` = `TO_BE_MEASURED_AFTER_MERGE_AT_POWER_ON`（E4 未写回，不伪造） |
| 不签字 / 不伪造 / 不 commit | ✅ |

### 1.4 fail-closed / 安全

- manifest sha pin：build/load 都校验 `b235…`（`!= 0*64` 时），测试验证两次 build 确定性 ✅
- resume-gate 语义 [400,500)：`<400` 拒、`>=500` 拒 ✅
- 共享 `plan030_p5_t4_preflight verify` 要求 `execution_authorized=true` → DRAFT 收据在任何 launch/dry-run 路径都被拒 ✅（与 E4 launcher 同构）
- Launcher L2 embedded python **独立重跑验证**（fixture，`/tmp` 临时文件，未动仓库/已签收据）：

  | fixture | 结果 |
  |---|---|
  | E4 已签收据（phase_E4/steps_301_400） | **拒** ✅ |
  | E5 DRAFT（execution_authorized=false） | **拒** ✅ |
  | E5 `steps_501_plus=true` | **拒** ✅ |
  | E5 `train_from_dense_merge=true` | **拒** ✅ |
  | E5 合法（execution_authorized=true，边界正确） | **接受** ✅ |

- `phase_e5.env` sourcing 后 HANG_DUMP_SECS 必须 `0`（`!=0` → refuse）✅
- 坚持 `ART_ROLLOUT_WEIGHTS_MODE=merged`（E1..E4 拓扑，不做 dense 续训）✅

---

## Lane 2 — W21 step-500 steering-96 look

### 2.1 加性对照 W17/400（项 / w21 值 / 期望 / OK?）

| 项 | w21 值 | 期望（照 400 平移） | OK? |
|---|---|---|---|
| `phase_look.py` 改动 | 仅加 `LOOK_STEP_500` / `ARM_CANDIDATE_500` / `CANDIDATE_CHECKPOINT_ID_500` 常量 + `DUAL_CANDIDATE_ARMS` 扩展 + `__all__` | 加性常量 only | ✅ |
| `look_dual.py` 改动 | import/re-export 500 pins；`resolve_dual_panel` (400,500)→96；preflight look_flag 500；CLI arm choices += 0500；arm 报错文案 += 0500；`_arun` 局部 import 顺序/`__all__` 排序（纯 cosmetic） | 加性 | ✅ |
| 400 launcher / 200/300 launcher / look_96.py / schedule | byte-identical vs base | 未改 | ✅ |
| `DUAL_CANDIDATE_ARMS` 扩展安全性 | 仅用于 allowed-arm 成员校验（无迭代自动跑臂） | 加性安全 | ✅ |
| 新 launcher `launch_p5_t4_phase_look_500.sh` | 照 400 launcher 抄；`400→500`、`look_step400→look_step500`、`PHASE_LOOK_500_READY` | 加性 | ✅ |

### 2.2 数字 / 常量（项 / w21 值 / 期望 / OK?）

| 项 | w21 值 | 期望 | OK? |
|---|---|---|---|
| `LOOK_STEP_500` | 500 | 500 | ✅ |
| `ARM_CANDIDATE_500` / `CANDIDATE_CHECKPOINT_ID_500` | `"0500"` / `"0500"` | 0500 | ✅ |
| `resolve_dual_panel(500,None)` | `96`（测试+代码 `in (LOOK_STEP_400, LOOK_STEP_500)`） | 96 | ✅ |
| 200/300 回归 | 仍 `full`（测试回归绿） | full | ✅ |
| preflight look_step=500 | partition 96 / 48+48 tasks / 384+384 eps；label `STRATIFIED_96_STEERING_CHECK`；receipt `look_flag=look_step500` | 96/48+48/384+384 | ✅ |
| 500 look 规模 | 1536 eps（96×K8×2 臂 fresh；768/臂） | 1536 | ✅ |
| launcher READY 文案 | 96 / 1536 / `STEERING_96` / `fresh_both_arms=1 baseline_reuse=0` / `0 CUDA` | 逐项 | ✅ |

### 2.3 红线合规（w21）

| 红线 | 结果 |
|---|---|
| 0500 hash = `TO_BE_MEASURED_AFTER_E5_TRAIN` | ✅ 收据 `dense_0500_tree_sha256` / `source_adapter_0500_tree_sha256` 逐字；不发明 |
| 0500 dense path 注明待生成 | ✅ `…_ckpt0500_merged_dense` + note |
| 禁复用 400 baseline（fresh both arms） | ✅ `fresh_both_arms=true` `baseline_reuse=false`；`not_authorized:reuse_400_baseline_for_step500_look`；0500 agent-path 不能 = ckpt720（`REFUSES_SILENT_FALLBACK_TO_CKPT720`） |
| 收据无 hour/DeepSeek/RMB cap | ✅ `hardcoded_look_hours` / `deepseek_adjudicator_ceiling_live_calls` / `ceiling_rmb` 全 `null` + `owner_decision=NO_HOUR_CAP_NO_DEEPSEEK_CAP` |
| 不把 500 look 塞进训收据 | ✅ 独立 look DRAFT；`owner_phase_e5_look_step500_receipt.STEERING96`；train receipt 不发射 |
| 禁写 `r3_r4_jra_clean=true` | ✅ `false` + `not_authorized` 在列 |
| 不发明 R3/R4@500 | ✅ `r3_r4_at_500=false` + `not_authorized:auto_execute_r3_r4_at_500` |
| 不发射作废 4800 `2ded3dbc…` | ✅ 仅 `void_4800_look_receipt_sha256_historical` / `not_authorized:launch_void_4800_receipt_2ded3dbc` |
| `execution_authorized=false` / `NOT_PRESENT_NOT_FORGED` / `DRAFT_...` | ✅ 逐字核对 |
| 不把 96 当 full-300/selector/PASS_VERIFY | ✅ `not_full_dev_look=true` + `not_authorized:treat_96_steering_look_as_full_300...` |
| `training=false` / `steps_501_plus=false` / `phase_E5_and_beyond=false` | ✅（launcher 明确不要求 training=false，符合 brief） |

### 2.4 fail-closed / 安全

- 0500 agent-path：`--arm 0500` 无 `--agent-path` → 拒；`--agent-path == ckpt720` → `REFUSES_SILENT_FALLBACK_TO_CKPT720`；`require_exists` 且不存在 → 拒 ✅
- Launcher L2 embedded python **独立重跑验证**（fixture）：

  | fixture | 结果 |
  |---|---|
  | E5 look DRAFT（合法） | **接受**（steering96=1） ✅ |
  | 400 STEERING96 已签收据（无 look_step500） | **拒** ✅ |
  | `t5_holdout=true` | **拒** ✅ |
  | `train_from_dense_merge=true` | **拒** ✅ |
  | `promote_0500_to_t5=true` | **拒** ✅ |
  | `baseline_reuse=true` | **拒** ✅ |
  | `budget.look_episodes=999` | **拒** ✅ |

- `--execute` 至少三层 fail-closed（L1 owner/launch e2e + receipt sha；L2 收据 look_step500；L3 `PLAN030_P5_T4_PHASE_LOOK_EXECUTE=1` + arm/agent-path/shard）——`test_launcher500_execute_fails_closed_without_gates` 验证 rc=2 ✅
- 400→500 平移一致：w21 launcher 的 reject 列表 = 400 launcher 的 `train_from_dense_merge`+`promote_0400_to_t5`+`promote_0500_to_t5`（W17 模板 shift）✅

---

## 测试

### w20 tree（E5 训包测试 + 其上游既有测试仍绿）

```
cd /Users/sunxichen/Projects/agentic-gov-wt-p5-t4-w20-e5-train
env -u PYTHONPATH uv run pytest \
  tests/unit/test_plan030_p5_t4_phase_e5.py \
  tests/unit/test_plan030_p5_t4_phase_e4.py \
  tests/unit/test_plan030_p5_t4_phase_look_400.py \
  tests/unit/test_plan030_p5_t4_look_dual.py \
  tests/unit/test_plan030_p5_t4_look_96.py -q
```
→ **83 passed in 5.31s**（E5 8 + E4 8 + look_400 + look_dual + look_96；0 skipped 0 red）
（E5+E4 成对：**16 passed**，与 w20 报告一致。w20 tree 无 `look_500` 测试文件 —— 该文件只存在于 w21 tree，故此处按 brief 建议在各自 tree 跑各自测试。）

### w21 tree（500-look 测试 + 其上游既有测试仍绿）

```
cd /Users/sunxichen/Projects/agentic-gov-wt-p5-t4-w21-e5-look
env -u PYTHONPATH uv run pytest \
  tests/unit/test_plan030_p5_t4_phase_look_500.py \
  tests/unit/test_plan030_p5_t4_phase_look_400.py \
  tests/unit/test_plan030_p5_t4_look_dual.py \
  tests/unit/test_plan030_p5_t4_look_96.py -q
```
→ **81 passed in 3.42s**（14 new step-500 + 67 existing；0 skipped 0 red）

### 补充独立验证

- `python -m phase6.plan030_p5_t4_preflight check`（w20 tree）→ `status:PASS`；`executed_module_set` PASS；manifest_sha256 `3f246b…`（= pin），module_count 63 ✅
- `print-env`（w20）实测 `TRAIN_STEPS='500'`、`HANG_DUMP_SECS='0'`、`DEDICATED=1`、`merged`、E5 token ✅
- 收据 sidecar `.sha256` 与 JSON 实测一致：w20 `8ab327a3…`；w21 `62b1aecd…` ✅
- `bash -n`（两个新 launcher + sync_and_preflight.sh）→ OK ✅
- ruff：w20 两个新 `.py` clean；w21 新 test `.py` clean（另两个源文件的房产报错为既有基线：base 版本分别 2/15 处，改后 1/10 处，未新增）✅
- mypy --strict：w20 `phase_e5.py` 与已接受的 E4 基线**完全同型**（仅 1 个依赖文件 `convert_stream1_to_llamafactory.py` 的 import-untyped/no-any-return 噪音 7 处，E4 同 7 处；模块自身 0 报错）✅
- 工作树 `git status` review 前后一致 —— reviewer 未改两 worktree 任何文件 ✅

---

## Blocking findings

**无（0）。** 两条 lane 均未破坏安全 / 科学 / 授权边界，且与 E4（训练）/ 400（look）同构。

## Non-blocking / NIT

1. **w21 NIT**：`look_dual.py` 共享的 `verify_dual_look_receipt` 仍用旧 reject-list
   `(train_from_dense_merge, promote_0100_to_t5, promote_0200_to_t5)`，故**单独调用 dual
   preflight** 时不会直接拒 `promote_0500_to_t5=true`；但可执行路径必经 launcher，其自身 L2
   （已独立验证）拒 `promote_0400/0500_to_t5=true`。与 400 的既有模式完全一致，非 fail-closed 缺口。
2. **w20 NIT**：E5 绝对 LR 测试对 `lr_for_step(401)` 用 `pytest.approx(3.658…e-6)` 精确断言（E4 用
   `>5.2e-6` 界断言），略脆；当前附加 `absolute < 6e-6` / `!= approx(1e-5)` 守卫，功能等价。
3. **w20 NIT**：E5 launcher dry-run 仍执行与 E4 相同的 nvidia-smi GPU-idle 检查 + lease 写入 ——
   属 brief“照 E4 抄”的既定结构（E4 launcher 同构），非训练副作用之外的发明。
4. **w21 cosmetic**：`look_dual._arun` 局部 import 顺序与 `__all__` 排序调整（RUF022），无行为变化。

以上均不影响科学正确性、不破坏 fail-closed、不改任何门 —— 记为 NIT 而非 blocking。

---

## 结论

两个 worktree 都满足 brief 的验收点：

- **W20（E5 训包）**：E5 是完全的 E4 加性平移（模块/launcher/测试/接线），数字正确
  （401–500、`TRAIN_STEPS=500`、resume ART 0400、循环 400→401/499→500、绝对 LR、ckpt 门
  [400,500)），红线全绿（HANG_DUMP_SECS=0、不写 jra_clean、不 dense 续训、futility 只 200、
  不发明 R3/R4@500、500 look 不自动发射、4800 不发射、无 cap、DRAFT 不签名/不可执行、
  不发明 0400 tree sha）。Launcher L2 对 E4 收据 / DRAFT / 501+ / dense 逐项拒（独立复测通过）。
- **W21（500 look）**：500 是 400 的加性平移（`resolve_dual_panel(500)=96`、200/300 仍 full、
  `ARM_CANDIDATE_500=0500`、preflight 96/48+48/384+384、look_flag look_step500），红线全绿
  （0500 hash `TO_BE_MEASURED_AFTER_E5_TRAIN`、fresh both arms、无 cap、DRAFT 不可执行、
  R3/R4@500 不发明、4800 不发射、不写 jra_clean）。DRAFT 授权边界逐项正确，L2 独立复测通过。

两个 worktree 的既有 E4/400 测试与冻结物全部仍绿 / byte-identical，报告字段与自检声明与我独立
复测结果一致。允许合并。

REPORT_PATH: /Users/sunxichen/Projects/agentic-gov/phase6/handoff/p5_t4_w22_e5_review.md
STATUS: PASS
