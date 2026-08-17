# Worker brief — P5-T4 W15: 400-look launcher + unsigned look receipt（不执行）

你是这个 lane 的唯一实现者。这份 brief 自包含：不要假设你知道项目历史。
凡 brief 未授权的事一律不做。**只做 CPU**。不碰 GPU、不开机、不 SSH 主机、
不调用 provider、不训练、不评测、不 commit、不 push。**不要 launch。**
0400 checkpoint **还不存在**——不要发明它的 tree hash。

交付后写 `phase6/handoff/p5_t4_w15_look400_report.md`。报告末尾必须有一行
`REPORT_PATH: <绝对路径>` 和一行 `STATUS: PASS|FAIL`。

工作目录就是本 worktree：
`/Users/sunxichen/Projects/agentic-gov-wt-p5-t4-w15-look400`
分支 `p5-t4-w15-look400` @ `93710836d0077bf66277550b0766461ae1317604`。
不要切回主 worktree，不要改主分支。

并行 lane：W14 在另一个 worktree 做 E4 训包。你 **不要** 碰
`phase_e4.py`、`launch_p5_t4_phase_e4.sh`、`train_grpo.py`、`minloop_launcher.py`、
`preflight.py`、`sync_and_preflight.sh`、任何 E4 训收据。

## 0. 一句话任务

照 step-300 look **抄一份 400 look 的 CPU 包**（不执行）：

1. 在 `phase6/plan030_p5_t4_phase_look.py` 加性加入 `LOOK_STEP_400` /
   `ARM_CANDIDATE_400="0400"` / `CANDIDATE_CHECKPOINT_ID_400`，并扩
   `DUAL_CANDIDATE_ARMS` 与 pair/CLI choices。
2. 在 `phase6/plan030_p5_t4_look_dual.py` 把 CLI `--arm` choices 和
   preflight `look_flag` 扩到 400（`look_step400`）。未知臂报错文案带上 0400。
3. 新 launcher `phase6/cuda-packets/P5-T4-GRPO/launch_p5_t4_phase_look_400.sh`
   （照 `launch_p5_t4_phase_look_300.sh` 抄，改 400 / 0400）。
4. **未签字** look 收据
   `phase6/artifacts/plan030_p5_t4_packet_evidence/owner_phase_e4_look_step400_receipt.DRAFT.json`
   + sidecar sha256。`execution_authorized=false`。
5. 最小单测：0400 被 dual 接受；`--look-step 400` 读 `look_step400`；
   300 look 行为不变。不要重写整份 dual 测试套。

**不要**自动发射 look。**不要**写 `r3_r4_jra_clean=true`。
**不要**编造 0400 adapter/dense tree hash。
**不要**设 look 小时 cap / DeepSeek 调用 cap / RMB cap。

## 1. 项目背景（最小集）

中文电子政务（公积金）agentic RL。Plan 030 Stage P5。T4 长程 GRPO。
起点 = pre-RL SFT ckpt720。Reward = v3 terminal-gated。判定 = JRA hybrid +
`deepseek-v4-flash`。Holdout 在 T4 **禁止**。正式科学结论只在 T5/T6。

已完成 100/200/300 look，都 `PASS_VERIFY`。R3/R4@200 PASS。下一审计点 = **400**。
E4 训（301–400）由并行 W14 起草；0400 要等训完才存在。
本 brief 只准备 look 发射器 + 未签收据，等训完 + 单独签字再发。

Owner 决定 #5：任何 look / 补抽必须落 `full_trajectory` sidecar 到 `trajectories/`；
valid episode 缺 sidecar 则 fail-closed。300 look 已有这条；400 必须保留。

## 2. 上游事实（照抄；不要发明第二种）

| 项 | 值 |
|---|---|
| HEAD（implementation_base_commit） | `93710836d0077bf66277550b0766461ae1317604` |
| 分支 | `sunxichen/phase6-rl-exp` |
| 同一 ART run | `/root/autodl-tmp/agentic-gov-runs/p5-t4/2e3d16996f38-20260812T161331Z` |
| ART 模型名 | `agent-grpo-p5t4e1-2e3d16996f38-20260812T161331Z` |
| E3 训收据 sha | `2243feb453cf02ef6eaec6294615b50e8ebe6717b1fc07ebaae961fb9ffc5d53` |
| E3 look 收据 sha | `d0906be55e40b76bb506e02681606e06ebccf99d2c915d1b7b2fe1c597bdfb25` |
| look freeze id | `p5-t4-e1-step100-devlook-v1` |
| look freeze self sha | `59c08f963d2f7c7c528a67a99346e67f9d1c139b6a869c546388067b3d70d7f8` |
| membership tasks sha | `8fbc21c18950396934cf918f11240436d171601b36d856e2bda2ee09c3191825` |
| reward binding | `sr5-final-prepared-pool-k8-v3-r1` |
| reward config sha | `5482babb477eec3a03f5a97884bb1c49fed555a42bc195269ece0bfc9669aba9` |
| packet_id | `plan030_p5_t4_gpu_e_request_packet_v1` |
| packet_self_sha256 | `ec9342e485de839747be7730ca048f3d3395dda6b2efeca2f64097809aef9e70` |
| 300 look file sha | `9aa4d5cbd16c629d74bd6de8dc9e252fd1d8aa403e1e6ea9822f7861102dc6c3` |
| 300 analysis sha | `3ba5d9961e364e2de9bb636362dcbfc61c4445e3b94ee6b051cc1303122c67c8` |
| base ckpt720 tree | `259e038adfd4cf0044e0285813421f84e0589370fe2c3ee7e435daf5cb09da14` |
| 0300 adapter tree（历史；不是 0400） | `dffb111d6de1f5dccfe85bc52d358100ef9281975e24c11e37985c7fd745612e` |
| 0300 dense tree（历史；不是 0400） | `164313fe30e52c28bc660b5392e9196099376f3772821b00cca6f275d3d66757` |

### 400 look 拓扑（与 300 相同）

- **T3b 双 worker**：每卡一个进程，同卡 dense agent + frozen sim
- 分区：whole K8 groups，150+150 任务，每卡 1200 episodes
- 顺序：一臂一次（先 `ckpt720`，再 `0400`）
- 并发 8 / 卡；agent util 0.45 / sim 0.30；NLI CPU
- 种子：同一 freeze / 同一 seed 表（`bind_look_episode_seed`）
- candidate = **0400 merge-to-dense**（eval 导数 only；缺失时 **禁止** fallback 到 ckpt720）
- `full_trajectory` persist fail-closed（R3/R4@400 要用）
- python = `vllm_runtime/.venv`（不是 ART train venv）
- 0400 dense path / tree sha：**`TO_BE_MEASURED_AFTER_E4_TRAIN`**
  （训完 merge 后再填；本收据只钉约束，不钉还不存在的值）

### 预算（Owner 2026-08-17）

- look episodes = 4800（300-dev × K8 × 2）
- **不要设** `hardcoded_look_hours`
- **不要设** DeepSeek / adjudicator `ceiling_live_calls` 或 `ceiling_rmb`
- 写 `owner_decision=NO_HOUR_CAP_NO_DEEPSEEK_CAP`

R3/R4@400 是 look **之后** 的单独义务。本收据授权 look，不发射 R3/R4 审稿。
收据可写 `r3_r4_at_400=true` 作为义务注记，并写 `r3_r4_executed_by_this_receipt=false`。

## 3. 权威文件（先读再写）

必须读：

- `phase6/cuda-packets/P5-T4-GRPO/launch_p5_t4_phase_look_300.sh`（整文件抄）
- `phase6/artifacts/plan030_p5_t4_packet_evidence/owner_phase_e3_look_step300_receipt.json`（schema 骨架）
- `phase6/plan030_p5_t4_phase_look.py` 约 99–140、1145–1465（300 arm pins + CLI）
- `phase6/plan030_p5_t4_look_dual.py` 约 60–135、300–430、790–820、1088–1175
- `phase6/handoff/p5_t4_handoff_e3_look300_complete_to_e4_20260817.md`
- `docs/orchestrator-workflow-rules-gpu-rounds.md` Rule 2 / 3 / 15

不要重写 100/200/300 look。300 路径必须保持可跑。

## 4. 代码必须长什么样

### 4.1 `phase_look.py`（最小加性）

在 300 pins 旁加：

```
LOOK_STEP_400 = 400
ARM_CANDIDATE_400 = "0400"
CANDIDATE_CHECKPOINT_ID_400 = "0400"
DUAL_CANDIDATE_ARMS = (ARM_CANDIDATE_200, ARM_CANDIDATE_300, ARM_CANDIDATE_400)
```

- `__all__` 导出新常量
- pair 允许的 arm 组合加入 `(ARM_BASELINE, ARM_CANDIDATE_400)`
- CLI `--candidate-arm` / dual `--arm` choices 加入 `0400`
- 不要改 0100/0200/0300 语义

### 4.2 `look_dual.py`（最小加性）

- import `ARM_CANDIDATE_400` / `LOOK_STEP_400`
- 所有 `--arm` choices 加入 `ARM_CANDIDATE_400`
- `preflight` 的 look_flag：

```
if look_step == LOOK_STEP_400: look_flag = "look_step400"
elif look_step == LOOK_STEP_300: look_flag = "look_step300"
else: look_flag = "look_step200"
```

- 未知臂报错从 `ckpt720|0200|0300` 扩到含 `0400`
- `validate_dual_agent_path`：0400 与 0200/0300 一样，必须有非空、非 ckpt720 的 agent-path
- **不要**改 200/300 默认值，避免破坏现有测试

### 4.3 `launch_p5_t4_phase_look_400.sh`

照 300 launcher 抄。改：

- 注释 / usage / `PHASE_LOOK_400_READY` / `LOOK_OUT_DIR` 默认
  `/root/autodl-tmp/agentic-gov-runs/p5-t4/look-step400`
- `--arm ckpt720|0400`
- 收据 L2：`look_step400` 必须 true；`t5_holdout=false`；`holdout_access=false`；
  拒 `train_from_dense_merge=true` / `promote_0300_to_t5=true` / `promote_0400_to_t5=true`
- **不要**要求 `look_step300`（E4 已过 300）
- `--execute` 仍要 `PLAN030_P5_T4_PHASE_LOOK_EXECUTE=1` + arm + agent-path + shard
- `look_dual` 调用 `--look-step 400`
- `TMPDIR` 短路径 `/tmp/p5t4look400`
- dry-run 0 CUDA；本 brief 禁止 `--execute`
- 300 launcher 里 usage 文案有复制残留（写着 look_200）。400 不要再抄错；usage 必须说 400/0400

### 4.4 未签字 look 收据

路径：
`phase6/artifacts/plan030_p5_t4_packet_evidence/owner_phase_e4_look_step400_receipt.DRAFT.json`
+ `.sha256` sidecar。

对照 300 look 收据骨架，但必须是 DRAFT：

- `document_type`: `ORCHESTRATOR_RECORDED_OWNER_P5_T4_PHASE_E4_LOOK_STEP400_RECEIPT_DRAFT`
- `status`: `DRAFT_NOT_SIGNED_EXECUTION_NOT_AUTHORIZED`
- `execution_authorized`: false
- `owner_signature`: `NOT_PRESENT_NOT_FORGED`
- `phase`: `E4_LOOK_400`
- `implementation_base_commit`: `93710836d0077bf66277550b0766461ae1317604`
- `e3_train_receipt_sha256` / `e3_look_receipt_sha256` 钉上表
- `e4_train_receipt_sha256`: `PENDING_E4_SIGNED_RECEIPT`（W14 草稿还没签；不要伪造）

`authorization_boundaries`：

| 键 | 值 |
|---|---|
| look_step400 | true |
| training | false |
| cuda | true（仅签字后；草稿不可执行） |
| t5_holdout / holdout_access | false |
| train_from_dense_merge | false |
| steps_401_plus / phase_E4_and_beyond | false |
| promote_0300_to_t5 / promote_0400_to_t5 | false |
| r3_r4_at_300 | false |
| r3_r4_at_400 | true（义务注记） |
| r3_r4_executed_by_this_receipt | false |
| write_r3_r4_jra_clean_true_without_jra_reattest | false |

拓扑与 300 相同，candidate = `0400_merge_to_dense`。
`full_trajectory_persist_fail_closed=true`。

0400 hashes：

```
"source_adapter_0400_tree_sha256": "TO_BE_MEASURED_AFTER_E4_TRAIN"
"dense_0400_tree_sha256": "TO_BE_MEASURED_AFTER_E4_TRAIN"
```

不要填 0300 的 `dffb111d` / `164313fe` 冒充 0400。

预算块：hours / live_calls / rmb 全是 `null`，owner_decision 如上。

`not_authorized`：T5、holdout、401+、从 dense 训、本草稿下 launch、改阈值/面板/种子、
写 `r3_r4_jra_clean=true`、发射 R3/R4 审稿、commit/push。

### 4.5 测试

在 `tests/unit/` 加一个小文件
`tests/unit/test_plan030_p5_t4_phase_look_400.py`（新），不要改现有
`test_plan030_p5_t4_look_dual.py` 的 200 路径断言。覆盖：

1. `ARM_CANDIDATE_400 == "0400"` 且在 `DUAL_CANDIDATE_ARMS`
2. `preflight(..., look_step=400, receipt_path=draft)` PASS，且 receipt 绑定 `look_step400`
3. 用 300 look 收据（`look_step300=true` 但没有 `look_step400`）走 look-step 400 必须拒
4. `validate_dual_agent_path("0400", None)` 拒；0400 + ckpt720 path 拒

跑：

```
env -u PYTHONPATH uv run pytest tests/unit/test_plan030_p5_t4_phase_look_400.py tests/unit/test_plan030_p5_t4_look_dual.py -q
```

现有 dual 测试必须仍绿。新 `.py` 过 `ruff check` + `mypy --strict`。

## 5. 允许写 / 禁止写

**允许写：**

- `phase6/plan030_p5_t4_phase_look.py`（只加 400 pins / choices）
- `phase6/plan030_p5_t4_look_dual.py`（只加 400 arm / look_flag / 报错文案）
- `phase6/cuda-packets/P5-T4-GRPO/launch_p5_t4_phase_look_400.sh`（新）
- `tests/unit/test_plan030_p5_t4_phase_look_400.py`（新）
- `phase6/artifacts/plan030_p5_t4_packet_evidence/owner_phase_e4_look_step400_receipt.DRAFT.json`
- `phase6/artifacts/plan030_p5_t4_packet_evidence/owner_phase_e4_look_step400_receipt.DRAFT.json.sha256`
- `phase6/handoff/p5_t4_w15_look400_report.md`
- 本 brief 不要改

**禁止写：**

- 任何已签收据、300/200/100 look 产物、membership、contract、schedule、board
- `train_grpo.py` / `minloop_launcher.py` / `preflight.py` / `sync_and_preflight.sh`
- `phase_e3.py` / `phase_e4.py` / E3/E4 训 launcher
- `src/agentic_gov/**`
- 改现有 200 dual 测试的期望值
- 任何 commit / push / SSH / CUDA / provider / `--execute`

## 6. 验收

1. 300 look 代码路径语义不变；dual 旧测试绿。
2. 400 launcher dry 文案正确；0 CUDA。
3. DRAFT look 收据 `execution_authorized` 不是 true；0400 hash 是待测占位。
4. 无小时 / DeepSeek / RMB cap。
5. sha 自己 `shasum -a 256` 核对进报告。
6. 报告含对照表 + 测试摘要 + `NEEDS_ORCHESTRATOR`。

## 7. 红线

- 不签字、不伪造 owner_signature。
- 不发明 0400 tree hash。
- 不写 `r3_r4_jra_clean=true`。
- 不发射 look，不碰 holdout，不训。
- 不设 cap。
- 卡住写 `NEEDS_ORCHESTRATOR`，不要发明科学数字。
- **不要 commit。**

## 8. 完成后

1. 写完整报告。
2. 末尾：
   `REPORT_PATH: /Users/sunxichen/Projects/agentic-gov-wt-p5-t4-w15-look400/phase6/handoff/p5_t4_w15_look400_report.md`
   `STATUS: PASS` 或 `STATUS: FAIL`
3. 一两段话：改了哪些文件、receipt sha、测试结果。
4. 停。等 orchestrator 验收。
