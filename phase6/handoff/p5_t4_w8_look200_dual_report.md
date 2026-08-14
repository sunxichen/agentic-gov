# W8 report — P5-T4 step-200 look, T3b-style dual worker (CPU only)

Worker: **W8** · Lane: `p5-t4-w8-look200-dual` · Worktree:
`/Users/sunxichen/Projects/agentic-gov-wt-p5-t4-w8-look200-dual`
Brief: `phase6/handoff/p5_t4_brief_w8_look200_dual.md`
Date: 2026-08-14 (local)

## 0. 一句话

为 **step-200 look** 交付了完整的 **T3b 式双 worker** 评测栈（CPU 可测）：
每张卡 = 该臂 dense agent + frozen sim 同进程；300 任务按整组 K8 切成 150+150；
仍一次一臂（ckpt720 → 0200 merge-to-dense）；0200 臂 path 解析到 ckpt720 即
`REFUSES_SILENT_FALLBACK_TO_CKPT720`；step-100 的 `LiveLookRuntime`（GPU0 sim /
GPU1 agent）未动，回归全绿。未实现 0200 真实 merge、未写 R3/R4、未写 attribution
sidecar、未跑 GPU、未 commit/push/SSH。

## 1. 交付清单

| 文件 | 类型 | 内容 |
|---|---|---|
| `phase6/plan030_p5_t4_look_dual.py` | 新增 | 分片、单卡 worker、`merge_arm_shards`、200 配对应答、live runtime（结构，门内懒加载）、CLI |
| `phase6/cuda-packets/P5-T4-GRPO/launch_p5_t4_phase_look_200.sh` | 新增 | step-200 launcher（L1/L2/L3 门 + dry-run + execute 结构） |
| `tests/unit/test_plan030_p5_t4_look_dual.py` | 新增 | 36 个 CPU 单测（§5 的 7 项全覆盖 + 门/CLI/launcher） |
| `phase6/plan030_p5_t4_look_freeze.py` | 只加参数 | `pair_arms_to_look_delta(..., checkpoint_id: str = CANDIDATE_CHECKPOINT_ID)`（默认仍 "0100"） |
| `phase6/plan030_p5_t4_phase_look.py` | 加入口 | `run_arm(..., shard=0|1)`、`pair` 加 `--checkpoint-id/--candidate-arm`、CLI 加 `run-arm-dual`；100 路径不动 |
| `phase6/handoff/p5_t4_w8_look200_dual_report.md` | 新增 | 本报告 |

未写（红线/禁止表）：`look_live.py`、`launch_p5_t4_phase_look.sh`、`look_serve.py`
（本树中的 W5/W6 版本原样保留，未再改动）、`train_driver.py`/`phase_e1.py`/`phase_d.py`/ART、
`monitor` 阈值、`contract.py`、membership/holdout、E2 receipt JSON、
`look_step100_live/**` 既有文件、`src/agentic_gov/**`、task board。

## 2. 分片规则（§3.1）

`phase6/plan030_p5_t4_look_dual.deterministic_two_worker_partition(rows)`：

- 输入 look schedule rows（2400 行同一 schedule，字段为 look 版，**不** import T3b
  `FreezeContract`；look 版重写）。
- 任务顺序 = schedule 中 task_id 首次出现顺序（= members 文件序，与 T3b 精神一致）。
- 每个 task 的 8 条必须完整在同一 shard（组长度 ≠ K 即 fail-closed）。
- 任务数必须为偶数：300 → shard0=150 任务 / 1200 ep，shard1=150 任务 / 1200 ep；
  测试面板 2 → 1+1、4 → 2+2；奇数（1/3/5）→ fail-closed。
- 纯函数、确定性；返回 `{"0": rows0, "1": rows1}`，校验：两半 episode 数相等、
  交集空、并集 = 全集（bijection）。`partition_identity()` 提供可读摘要（preflight 打印）。

## 3. 文件布局（§3.3，两进程永不写同一文件）

- shard 0 写 `raw_episodes/arm_<arm>_shard0_episodes.jsonl`、`invalid/arm_<arm>_shard0_invalid.jsonl`、
  `arm_<arm>.shard0.progress.json`
- shard 1 写 `..._shard1_...` 同构
- `merge_arm_shards(out_dir, arm)`：按 shard 顺序拼成 `arm_<arm>_episodes.jsonl`
  （invalid 同理 → `arm_<arm>_invalid.jsonl`），原子替换、幂等可重跑；
  **重复 episode_id（shard 内或跨 shard）→ fail-closed**；raw∩invalid 重复 → fail-closed；
  缺 episode 不在此处判定 —— pair 时由 `aggregate_arm_k8` 的「不足 8 条 fail-closed」兜底。
- resume：按该 shard 自己的 ledger 跳过（复用 `run_arm` 的 `_completed_from_ledgers`
  语义，只换文件名）；已存在行字节不变（有测试断言）。
- `pair` 只吃 merge 后的 `arm_ckpt720_episodes.jsonl` + `arm_0200_episodes.jsonl`。

## 4. 与 T3b / step-100 的差异

| 维度 | step-100（既有，未改） | T3b probe（参考） | step-200 dual（本次） |
|---|---|---|---|
| 拓扑 | GPU0 sim server / GPU1 agent（两进程分卡） | 同卡 dense agent + frozen sim | 同卡 dense agent + frozen sim，**每卡一个 worker 进程**（`CUDA_VISIBLE_DEVICES`=shard） |
| 臂 | ckpt720 / 0100 | 写死 ckpt720 | ckpt720 / **0200** |
| LoRA | agent dense（`lora_path=None`） | 禁 LoRA | agent dense（`lora_path=None`），sim 为冻结 ckpt-2070 snapshot |
| util | sim 0.50 / agent 0.70 | agent 0.45 / sim 0.30 | agent **0.45** / sim **0.30**（T3b 同卡实证，§2.5） |
| concurrency | 64（agent 独占卡） | 8 | **每卡 8**（不抄 64） |
| seed | 吃：`set_request_seed` + `SeededVllmAgentBackend` | 只记不吃（`del seed`） | **吃**：与 step-100 相同机制（`bind_look_episode_seed(row)` → `SamplingParams.seed`） |
| 分片 | 无（一次一臂全量） | 候选整组切半 | 整组 K8 切半（150+150 任务 / 1200+1200 ep） |
| 落盘 | `arm_0100_episodes.jsonl` | 各 shard 自带 resume | `arm_0200_shard{N}_*.jsonl` + `merge_arm_shards` |
| 配对身份 | `look_step=100` / `checkpoint_id="0100"` | — | `look_step=200` / `checkpoint_id="0200"` / 臂 `0200`（默认参数仍 0100，100 测试不改） |
| 门 | `...PHASE_LOOK_EXECUTE=1` + `...LOOK_LIVE_ENGINES=1` | — | `...PHASE_LOOK_EXECUTE=1` + 平行门 `PLAN030_P5_T4_LOOK_DUAL_LIVE_ENGINES=1` |

step-100 的 eval-dedicated `LiveLookRuntime`（GPU0 sim / GPU1 agent）与
`launch_p5_t4_phase_look.sh` 均未改动；`RUNTIME_TOPOLOGY` 常量未改。

## 5. 200 配对身份（§3.4）

- `pair_arms_to_look_delta` 与 `pair_arms_to_look` 增加可选 `checkpoint_id`
  （默认 `CANDIDATE_CHECKPOINT_ID="0100"`，step-100 调用零改动）；200 路径传
  `look_step=200`、`checkpoint_id="0200"`、`candidate_arm="0200"`。
- lineage 仍走 W5 `look_serve.verify_lineage` 门（0200 lineage 文件现在不存在；
  测试用 `E1_RECEIPT`/`FREEZE_ID` 字段造假 receipt，W5 测试同款）。
- 未改写 `phase6/data/plan030_p5_t4_look_v1/freeze.json` 字节（freeze pin
  `59c08f96…` 校验通过）；未改 `RUNTIME_TOPOLOGY`。

## 6. 200 launcher（§3.5）

`launch_p5_t4_phase_look_200.sh`：

- 门：owner receipt + 双 env（`PLAN030_P5_T4_OWNER_APPROVAL=1` /
  `PLAN030_P5_T4_LAUNCH_APPROVAL=1`）+ `--i-have-owner-approval`（照抄 100 结构）。
- L2 认 E2 草稿/签字 receipt：`look_step200 is true`、`t5_holdout is false`、
  `holdout_access is false`；**不**要求 `phase_E1_look_step100`（脚本中无该 token）、
  **不**要求 `training is false`（E2 receipt 里 training=true 是训 101–200；launcher
  不设任何训练 env）；`train_from_dense_merge is true` / `promote_0100_to_t5 is true`
  （若存在）→ 拒绝。
- dry-run：CPU preflight（freeze pins + receipt + agent path + 分片 identity），打印
  `topology=dual_worker ...` 与 `0 CUDA (dry path)`，输出 `PHASE_LOOK_200_READY`。
- execute（仅结构，CPU 机仍 fail-closed）：`PLAN030_P5_T4_PHASE_LOOK_EXECUTE=1` +
  `--arm ckpt720|0200` + `--agent-path` + `--shard 0|1`；导出平行门
  `PLAN030_P5_T4_LOOK_DUAL_LIVE_ENGINES=1`。
- 默认 `LOOK_OUT_DIR=/root/autodl-tmp/agentic-gov-runs/p5-t4/look-step200`（与
  step-100 分开）。禁止 export ART dedicated / trainer GPU 变量；不启动训练。

## 7. 测试（红→绿，CPU only）

必跑命令（§5）结果：

```
pytest tests/unit/test_plan030_p5_t4_look_dual.py \
       tests/unit/test_plan030_p5_t4_look_freeze.py \
       tests/unit/test_plan030_p5_t4_phase_look.py -q
→ 100 passed (36 dual + 28 freeze + 36 phase_look), ~12s
```

`test_plan030_p5_t4_look_dual.py` 覆盖 §5 的 7 项：

1. 分片：6 任务 × K8 → shard 各 3 任务 / 24 ep；无交集、并集=全集；同 task 不拆卡。
2. 奇数任务（1/3/5）fail-closed；空集、非 K8 组 fail-closed。
3. 双 shard 落盘 + `merge_arm_shards` + `pair`（`look_step=200`、`checkpoint_id=0200`、
   `require_full_panel=False` 小面板）+ monitor 部分面板可读。
4. 0200 不得落成 0100 文件名/checkpoint_id：无 `arm_0100*` 文件、record 全部 `arm=="0200"`、
   只写 `look_step200.jsonl`。
5. fallback：臂 0200 + agent_path=ckpt720 → `REFUSES_SILENT_FALLBACK_TO_CKPT720`，
   不写任何成功行（runtime 构造器同拒）。
6. resume：shard0 已有 2 条 → 再跑只调剩余 22 次、跳过数=2、已有行字节不变、merge 幂等。
7. step-100 默认：不传新参数 `checkpoint_id` 仍 "0100"；`run_arm` 无 shard 时文件布局
   与 100 一致；旧套件（freeze/phase_look，含 W5 新测试）全绿。

另加：2/4 任务面板、`partition_identity` 300→150/150、`run_shard` 全量 schedule 时
shard0=150 任务/1200 ep、merge 重复 id fail-closed、E2 receipt 边界（`look_step200`
必需；`t5_holdout`/`holdout_access` 必须 false；`train_from_dense_merge`/
`promote_0100_to_t5` true 拒绝；`training=true` 且无 step-100 flag 允许）、dual live
工厂双门 fail-closed（CPU 永不建引擎）、干净解释器导入不拉 vLLM/agentic_gov/
seeded_runtime/trainer、launcher（`bash -n`、`--help`、无 env exit 2、dry-run READY、
execute 缺门/缺 shard exit 2、step-100-only receipt 被 L2 拒、文本护栏）。

未跑全库（遵守 §5「不要跑全库」）。未 load 4B。

## 8. 未做事项（明确 out of scope）

- **0200 真实 merge** 未实现（`look_serve` 的 `plan_merge`/`execute_merge` 为既有能力；
  worker 只收 `--agent-path`，dense 失败绝不掉回 ckpt720）。
- R3/R4（`r3_r4_jra_clean` 恒 false）、attribution sidecar 未实现/未接。
- 未跑 GPU smoke（CPU 机无 CUDA；live 引擎在门后结构完整，`start()` 未在本机执行）。
- E2 receipt JSON 由 orchestrator 改，本 lane 未动。
- `analyze_ready` 保持 step-100 语义（200 的 monitor 消费由 `load_looks_from_dir` 按
  `look_step` 通用路径覆盖，测试已含部分面板读）。

## 9. 环境备注

`tests/unit/test_plan030_p5_t4_look_serve.py` 有 2 例失败
（`test_published_lineage_sha_is_pinned` /
`test_lineage_merge_api_attestation_consistent_with_published_file`），原因是父树中
**untracked** 的 GPU 产物 `phase6/artifacts/plan030_p5_t4_look_step100_live/0100_lineage_merge_api_attestation.json`
不会随 worktree 拷贝，本树缺失该文件；该套件不在 §3.6/§5 必跑清单内，且父树同测试通过
（20 passed），与本 lane 改动无关。未发现 pin 冲突：freeze pin `59c08f96…`、
schedule `45831078…`、packet `f6122fde…` 校验通过；已发布 step-100 产物
`look_step100.jsonl`(e9d85702…)、`analysis.json`(fef7956d…)、`0100_lineage.json`(1f8d4649…)
字节未变。

## 10. 红线核对

- 未改 E2 训练拓扑、未改 step-100 已测 look、未重跑 44 条、未改门。
- 同卡并发 = 8（未抄 64）；未两臂同跑；未把同一任务 K8 拆卡。
- 未 commit / push / SSH / CUDA。停 idle，不关 pane。

REPORT_PATH: /Users/sunxichen/Projects/agentic-gov-wt-p5-t4-w8-look200-dual/phase6/handoff/p5_t4_w8_look200_dual_report.md
STATUS: PASS
