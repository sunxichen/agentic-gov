# Reviewer report — P5-T4 E1 step-100 look CPU packet (R1, read-only)

```
VERDICT: APPROVE_WITH_NITS
REVIEWED: 2026-08-13 (independent, read-only)
SCOPE: W1 freeze + W2 driver/launcher + W3 look-serve vs frozen contract + 3 briefs
COMMANDS: freeze verify PASS; pytest 56 passed; ruff clean; bash -n clean;
          launcher no-env exit 2; monitor consumes synthetic_look100.jsonl
S-LEVEL: 0   I-LEVEL: 1   NIT: 7
```

Reviewer position: independent reviewer. No files were modified; this report is
the only write. All commands below were executed by the reviewer in the repo
root (`/Users/sunxichen/Projects/agentic-gov`).

---

## 0. 结论 (Verdict)

**APPROVE_WITH_NITS** — CPU 收口不阻塞。

- 没有 S 级（发射前必须修）问题。四个发射阻断类别（静默 fallback、拆 K8、
  不消费 seed、invalid 写成 0）逐一排查全部 fail-closed。
- 1 个 I 级问题：launcher 每臂写独立 out-dir，与 driver 的 `pair` 缝对不上
  （§3.1，GPU 窗操作流断裂但 fail-closed、可手工恢复）。不挡本轮 CPU 收口，
  但 GPU 窗若按 launcher 原样执行，pair 步会硬失败 —— **建议在开 GPU 窗前修**。
- 7 个 NIT（可推迟），全部是文档/形状检查类，无数据正确性风险。

---

## 1. 亲自执行的命令与抽查（全部通过）

| # | 命令 / 抽查 | 结果 |
|---|---|---|
| 1 | `python -m phase6.plan030_p5_t4_look_freeze verify` | `VERIFY_PASS`, exit 0；`freeze_sha256=59c08f96…`, `schedule_sha256=45831078…`, `packet_sha256=f6122fde…`, `monitor_accept={look_steps:[100], rows:300}`，replay 全 true |
| 2 | `pytest -q` 三个新测试文件 | **56 passed**（freeze 16 + driver 27 + serve 13），8.09s |
| 3 | `ruff check` 三模块 + 三测试 | All checks passed |
| 4 | `bash -n launch_p5_t4_phase_look.sh` | OK |
| 5 | launcher 无 env `--i-have-owner-approval --dry-run`（env -i） | **exit 2**, `NOT_AUTHORIZED: PLAN030_P5_T4_OWNER_APPROVAL must be exactly 1` |
| 6 | seed 材料不含 look_step/ckpt/arm：2400 行重放 `episode_seed_material`（header/`f6122fde…`/task_id/rollout_index/`attempt=0`，无尾换行） | 0 处 digest 不一致；0 处含禁词；样本材料逐行核对符合 brief §3.1 |
| 7 | `bind_look_episode_seed` 进入 mock generate | 8/8 次调用 `seed == bind_look_episode_seed(row) == row[seed_int]`（Spy backend 实测）；测试 5 另锁 16/16 |
| 8 | 0100 path == ckpt720 被拒 | 拒（`require_exists=False` 下确认命中等值门，含尾斜杠变体）；ckpt720 臂拒外来路径 |
| 9 | monitor 吃 `synthetic_look100.jsonl` | `analyze-looks --no-write` → `ANALYZED, looks: 1`（step 100 全面板 300 行） |
| 10 | raw 合成 episodes → `aggregate_arm_k8` → look 行链一致性 | 300/300 行 `p_baseline`/`p_candidate`/`hv`/`format_failure` 与 raw 聚合 0 不一致；`look_step` 只有 100；`record_type` 只有 `p5_t4_look_delta` |
| 11 | int31 公式 vs 权威模块 | `plan030_p3_seeded_runtime.seed_int_from_episode_seed_sha256` 在本机可导入，与 freeze 本地公式 0/2400 不一致（公式逐行一致：前 16 hex → `% (2**31-1)`） |
| 12 | W2/W3 模块导入边界 | import 后 `sys.modules` 无 `vllm`/`train_grpo`/`agentic_gov` |
| 13 | W3 `tree_sha256` 格式 | 与 `plan030_p3_t6_common.tree_sha256`（`relpath\0sha\n` 排序流）逐字节同格式 |

---

## 2. Spec 判定（Q1）—— 三份 brief + 冻结 contract 逐项核过

### 2.1 W1 freeze（brief w1）— 满足

- §3.1 seed 材料：header `p5-t4-e1-step100-devlook`、packet 文件 sha、task_id、
  rollout_index、`attempt=0`，`\n` join 无尾换行 —— 逐行重放一致（抽查 #6）。
  双臂同一张表、材料不含 look_step/ckpt/arm —— 成立（构造上排除 + 断言）。
- §3.2 K8→look_delta：`p=n/8`、`pass_at_8`、`success_count`、any-of-8
  `hv_gate`/`format_gate` → monitor `hv`/`format_failure`（0/1）；
  `hv_rate`/`format_rate` 只进 sidecar —— 成立。配对 `delta=p_candidate-p_baseline`，
  hv/format 取 0100 臂，只发 `look_step=100`（无 step-0 行）—— 成立。
- §3.3 invalid episode：缺 1 条 / `valid!=true` / 缺字段 / 非有限 → 聚合器 raise，
  分母永不变、invalid 永不当 0 分 —— 成立（单测 + 代码路径均覆盖）。
- §4.1 常量与函数面：`FREEZE_ID/K/DEV_TASKS/EPISODES_PER_ARM`、skeleton/schedule/
  seed/聚合/配对/`build_freeze`/`verify`、CLI `build|verify` —— 全齐。Schedule 16
  字段（含 `sampling_claim`、`status`、`episode_row_sha256`）与 brief 一致；
  `episode_id = P5-T4-LOOK:<task_id>:<rollout_index>`。
- §4.2 数据：300 skeleton / 2400 schedule / freeze.json / distribution /
  seed_uniqueness / synthetic_look100 / verify_report / raw_episodes 两臂 —— 全齐。
- §4.3 测试 11 项 + 2 项 CLI 补强 = 16 —— 全绿。
- Freeze JSON 声明面：无 holdout、无梯度、拓扑（GPU0 sim only 0.50 / GPU1 dense
  0.70/64 / 一次一臂 / no-fallback / NLI cpu / adjudicator remote）、双臂共享 seed
  表、seeds consumed via `bind_look_episode_seed`、0100 offline merge-to-dense ——
  全部写入且值正确。

### 2.2 W2 driver + launcher（brief w2）— 满足（一处 I 级见 §3）

- §2.7 门：L1（双 env + receipt path/sha）、L2（receipt 内容
  `phase_E1_look_step100=true` 且 `t5_holdout/E2/training=false`）、L3
  （`PLAN030_P5_T4_PHASE_LOOK_EXECUTE=1` + `--arm` + `--agent-path`）；
  缺门 exit 2 `NOT_AUTHORIZED`；无 `--execute-look` 只 dry preflight 打印
  `PHASE_LOOK_READY` —— 全部实测。
- §3.1 缝：`verify_look_freeze_pins`（freeze/schedule/packet/membership/manifest/
  reward 六 pin，篡改任一被拒）、`verify_look_receipt`、`load_arm_schedule`
  （smoke 整 K8 组、smoke_n 必须 8 的倍数）、`run_arm`（每行 seed 传入 backend、
  逐条持久化 Rule 8、invalid 进 invalid 桶）、merge→aggregate→pair 直调 W1 函数
  （无重写）、`analyze_ready` 直调 monitor `load_looks_from_dir` —— 全齐。
- §3.2 launcher env pins：`SIM_GPU_ID=0 SIM_GPU_UTIL=0.50 NLI_DEVICE=cpu
  AGENT_VLLM_EXTRA_ENGINE_ARGS_JSON={"gpu_memory_utilization":0.70}
  AGENT_MAX_CONCURRENT_REQUESTS=64 VLLM_WORKER_MULTIPROC_METHOD=spawn
  TMPDIR=/tmp/p5t4look`；无 DEDICATED/ART/trainer 变量 —— 全齐。
- 0100：`--agent-path` 必须存在且规范化 ≠ ckpt720，失败硬停无 fallback —— 成立。
- §3.3 测试 9 项 = 27 —— 全绿。

### 2.3 W3 look-serve（brief w3）— 满足

- `tree_sha256`（稳定目录摘要，空/缺/symlink 拒）、`assert_not_ckpt720`
  （`REFUSES_SILENT_FALLBACK_TO_CKPT720`）、`plan_merge`（纯计划、
  `derivative_only=true`/`not_a_trained_checkpoint=true`）、`execute_merge`
  （`PLAN030_P5_T4_LOOK_MERGE_EXECUTE=1` 且 `allow_real_weights=True` 双门；
  默认 fake merge 不加载 4B）、`write_lineage_receipt`（brief §3.1 全字段 +
  `atomic_hash_bound=false` 默认）、`verify_lineage`（缺 sha 时 bound 必须 false、
  dense==ckpt720 fail、freeze_id 不符 fail、e1_receipt 不符 fail）、
  `bind_measured_hashes`（三 hash 齐才翻 true）—— 全齐。
- 测试 13 = brief 7 项 + 6 补强 —— 全绿。不 import `train_grpo`、不碰 W1 data。

### 2.4 冻结 contract（plan030_p5_t4_contract.py / monitor.py）

- `is_terminal=false`、`r3_r4_jra_clean=false`、`atomic_hash_bound=false` —— freeze
  eligibility 与全部 300 条 synthetic look 行一致。
- `DEV_LOOK_STEPS=(0,…,500)`：本 look 用 step 100 ✓；不产生 step-0 delta 行 ✓。
- `R2_CONTRACT["baseline"]="ckpt720_K8_frozen_task_episode_seeds"` —— freeze
  `look.baseline_pin` 引用一致（brief 说该 pin "还没有文件"，W1 以
  episode_schedule.jsonl seed 表 + freeze 声明交付，未发明多余文件名 —— 合理）。
- `SEED_ROOT=20260609` / n=2000 bootstrap —— freeze `look.bootstrap` 一致。
- HV/format 门阈值与 monitor 0/1 契约：配对行直接过 `_validate_look_row` +
  `_validate_full_panel`（pair 函数内嵌校验，300 行实测通过）。
- 梯度隔离：dev 永不进梯度（skeleton `gradient_eligible=false`、
  `may_enter_gradient_source=true` 只作来源标记）；holdout 0 行；
  `HOLDOUT_ACCESS_IN_T4=false` 写入 eligibility。W2 receipt 边界禁
  `t5_holdout=true`。→ 成立。

---

## 3. 发射阻断判定（Q2）—— 四个类别全部 fail-closed，无静默路径

1. **GPU 窗静默 fallback → 不存在**。0100==ckpt720 双保险（driver
   `validate_agent_path` 规范化等值门 + W3 `assert_not_ckpt720` resolve 等值门），
   实测含 `/./`、尾斜杠变体均拒；merge 失败无降级路径；`TwoProcessLookBackend`
   CPU 上 `start()/run_episode()` 一律 raise。
2. **拆 K8 → 不存在**。smoke 取整组（smoke_n 非 8 倍数拒）；聚合器恰好 8 条
   valid，不足 raise；invalid 桶不参与聚合。
3. **不消费 seed → 不存在**。driver 每行 `seed = bind_look_episode_seed(row)`
   传入 backend（实测 8/8 + 测试 16/16）；live 协议文档写明 seed →
   `SamplingParams.seed`（引擎绑定属 GPU 窗实现，brief 明示本轮不实例化 LLM）。
4. **invalid 写成 0 → 不存在**。invalid → `invalid/` 桶（`valid=false`,
   metrics=None, `LOOK_EPISODE_INVALID`），聚合 raise → pair fail-closed。

### I-1（应修；不挡 CPU 收口，但 GPU 窗操作流断裂）— launcher out-dir 与 driver pair 缝不一致

- 现象：launcher execute 路径把每臂写进
  `--out-dir /root/autodl-tmp/agentic-gov-runs/p5-t4/look-step100/arm-$ARM`
  （两个兄弟目录）；而 driver 的 `pair` / `analyze_ready` 要求**同一个 out-dir**
  下有 `raw_episodes/arm_ckpt720_episodes.jsonl` 和
  `raw_episodes/arm_0100_episodes.jsonl`（`merge_arm_episodes` 按
  `out_dir/raw_episodes/arm_<arm>_episodes.jsonl` 读）。按 launcher 原样跑完两臂后，
  `pair --out-dir` 指向任何一个 `arm-*` 目录都会缺另一臂 → fail-closed raise。
- 影响：不会产生错误数据（硬失败），但 GPU 窗 happy path 缺一环，且没有任何
  文档步骤说明如何合并两臂目录。操作者需要手工 mkdir/拷贝或换个共享 out-dir 重跑。
- 建议（GPU 窗之前做，二选一）：
  a) launcher 两臂共用同一 out-dir（如 `look-step100/run`，`run_arm` 用
  `arm_<arm>_episodes.jsonl` 文件名天然不冲突）；或
  b) driver 加 `pair --arm-dirs <ckpt720-dir> <0100-dir>` 缝。
- 判定：**I**（fail-closed、可恢复、CPU 收口不依赖它；若 owner 计划原样执行
  launcher 开 GPU 窗，请先修，届时视作 S 处理）。

---

## 4. 过度设计 / 可推迟（Q3）

以下均为 brief 明示交付或无害复杂度，**不需要在本轮削**：

- NIT-1 **freeze 模块 docstring 言过其实**：`seed_int_from_episode_seed_sha256`
  docstring 声称"authoritative module is preferred when importable"，但实现从不
  import（永远用本地公式）。本机 `plan030_p3_seeded_runtime` 可导入且 0/2400
  不一致，但这是巧合级一致 —— 若权威模块契约未来变化，freeze 不会感知。
  建议：改 docstring，或当 `src` 可导入时加一条交叉校验测试。
- NIT-2 **freeze docstring 对 raw 合成 episodes 的承诺与 W2 实际不符**：freeze
  说"the real driver overwrites these files before the GPU window"，实际 W2
  driver 写自己的 artifacts 目录、从不覆盖 evidence 下合成占位文件；若真有人
  覆盖，`verify` 会 fail-closed（安全但意外）。文档对齐即可。
- NIT-3 **`verify` 不交叉核对 freeze.json 的 `files` 映射**：只重放底层文件字节
  + 重算 self_sha256；手改 `files` 表并重算 self-sha 可过。底层文件字节才是
  约束对象，风险极低。可在 verify 里加 files 表重算（可选）。
- NIT-4 **W3 `verify_lineage` 只做 receipt 形状检查**，不重测磁盘树与声称 sha
  是否一致。brief 范围即形状检查；GPU 窗协议（measure→bind→verify）已缓解。
- NIT-5 **W3 CLI fail 退出码为 1**，与 W1/W2/monitor 的 fail-closed exit 2
  不一致（brief 未规定；纯习惯问题）。
- NIT-6 **`aggregate_arm_k8` 只跨 8 集校验 task_id**，不校验 cell/family/
  terminal 一致性。schedule 每 task 单 membership 行，构造上不可能混 cell；
  配对层另有 cell/family/terminal drift 检查。风险近零。
- NIT-7 **两处 hash 派生合成 episode 生成器**（W1 `_synthetic_arm_episodes`、
  W2 `SyntheticLookBackend`）模式重复但形状/用途不同（fixture vs smoke），
  可推迟合并。
- NIT-8 **`run_arm` 无续跑/重试**：半途崩溃留下部分 ledger，重跑被拒
  （fail-closed）；retry `attempt=1…` 属 brief 明示的未来 driver 职责。可推迟。

不构成过度设计的（brief 点名要的，保留）：`TwoProcessLookBackend` +
`build_live_backend` + `build_judge_chain`/`verify_judge_chain_ready`（lazy
import 隔离 src 依赖，合理）、`smoke_plan` 证据链、`bind_measured_hashes`。

未发明新科学门：本包没有新增硬停/资格门，全部复用 contract 的
PROMOTION_INELIGIBLE/HARD_PAUSE 语义；look 是 dev 面监控，未写成 D-P5-2/T5。

---

## 5. 观察（非缺陷）

- 全部 look 文件在 git 中仍是 untracked（工作树位于 E1 handoff commit
  `964f80e` 之上，`git status` 显示 `??`）；本审查基于工作树内容。合入主树由
  orchestrator 在本轮之后执行。
- `phase6/tickets/…` 的 25 行改动属于 E1 handoff 的 board-state 更新（上一
  commit），不是本包引入。
- W2 测试 9（fresh-interpreter import 边界）用 `PYTHONPATH=src` 跑，与 freeze
  模块"CPU-only worktree 无 src"的假设不同 —— 本机 src 可用且两公式一致，
  无冲突。
- E1 handoff 文档第 56 行确认需要新 owner receipt（`phase_E1_look_step100=true`，
  E2/T5/holdout=false），与 W2 L2 边界完全一致；receipt 文件本身由 owner 在
  GPU 窗创建，不在本包交付范围。

---

## 6. 结论

- **Spec（Q1）**：W1/W2/W3 三份 brief + 冻结 contract 逐项满足；配对、K8、
  HV any-of-8、holdout/梯度隔离、`atomic_hash_bound=false` 全部正确。
- **发射阻断（Q2）**：四类静默失败路径均不存在，全部 fail-closed。
- **过度设计（Q3）**：无需要削的实质复杂度；8 项 NIT 可推迟。
- 亲手跑过：freeze `verify` PASS、56/56 pytest、ruff、`bash -n`、launcher
  无 env exit 2、monitor 消费 synthetic look、seed 材料/消费/等值门抽查全过。

**VERDICT: APPROVE_WITH_NITS**（1 个 I 级：launcher out-dir ↔ pair 缝，建议
GPU 窗前修；7 个 NIT 可推迟）。本轮 CPU 收口无阻塞。
