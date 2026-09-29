# Worker brief — P5-T4 W2: step-100 look driver + launcher (CPU-testable)

你是这个 lane 的唯一实现者。brief 自包含。未授权的事不做。
**这一轮只写 CPU 可测的 driver/launcher 骨架与门。禁止开机、SSH、CUDA 实跑、provider、commit、push。**

报告写到：`phase6/handoff/p5_t4_w2_look_driver_report.md`

## 0. 一句话

实现 `plan030_p5_t4_phase_look.py` + `launch_p5_t4_phase_look.sh --execute-look`：
一次一臂、eval dedicated 拓扑、消费 W1 冻好的 seed 表、JRA/reward-v3 路径、
产出能被 `python -m phase6.plan030_p5_t4_monitor analyze-looks` 吃进去的
`p5_t4_look_delta`。本轮用合成 episode / mock backend 把整条链测绿。
真 GPU 留给 owner receipt 之后。

## 1. 项目背景（最小集）

P5-T4 E1 已训完（ckpt 0100）。下一步是冻结 300-dev × K=8 双臂 look
（ckpt720 vs 0100），不是 T5、不是 holdout。W1 已冻输入面（你只读不改）。

## 2. 上游事实（不要推翻）

1. W1 freeze 已合入本 worktree / 主树：
   - 模块 `phase6/plan030_p5_t4_look_freeze.py`
   - `phase6/data/plan030_p5_t4_look_v1/{freeze.json,dev_skeleton.jsonl,episode_schedule.jsonl}`
   - FREEZE_SHA `59c08f963d2f7c7c528a67a99346e67f9d1c139b6a869c546388067b3d70d7f8`
   - SCHEDULE_SHA `458310789ada2f2fb57cb0ab1e6d0b19fa4bbdab1af3460a4af9d3a8acd4b618`
   - PACKET_SHA `f6122fde234c6d2ba227466588829bd3f3fdb831ed396bafb9a379814e129ffb`
   - membership tasks `8fbc21c1…` / manifest `576ed447…`
2. Seed **必须消费**：`bind_look_episode_seed(row) -> int` → 未来
   `SamplingParams.seed`。禁止再走 T3b「只记不吃」。
   用 `phase6.plan030_p3_seeded_runtime` 的 per-request 绑定（若 import 因 src
   失败，driver 里调用 freeze 的 `bind_look_episode_seed`，在 live 路径再接到
   seeded_runtime；CPU 测试证明 int 被传到 mock generate 的 seed 参数）。
3. Monitor：`phase6/plan030_p5_t4_monitor.py`。只发 look_step=100 配对行。
   `hv`/`format_failure` = 0100 臂 any-of-8 二值。`is_terminal=false`，
   `r3_r4_jra_clean=false`，`atomic_hash_bound=false`（除非调用方显式传入
   已验证的 tree sha；默认 false）。
4. 聚合：直接调用 W1 的 `aggregate_arm_k8` + `pair_arms_to_look_delta`。
   不要重写一份。
5. Judge：JRA hybrid + reward-v3 binding `sr5-final-prepared-pool-k8-v3-r1`
   config `5482babb477eec3a03f5a97884bb1c49fed555a42bc195269ece0bfc9669aba9`。
   **不要**用 `free_rollout_eval._strict_success`（它不走 Phase 5 adjudicator）。
   模式抄 `phase6/plan030_p5_t3b_probe_executor.py` 的 JRA/JudgeGuard/canary，
   但拓扑不要抄 T3b 双瘦 worker。
6. Owner 冻结拓扑（identity，必须写进 launcher env 与 driver 预检）：

| 卡 | 内容 |
|---|---|
| GPU0 | **只**放 frozen sim（Qwen3-4B + ckpt-2070），`SIM_GPU_UTIL=0.50`，**不加载 trainer** |
| GPU1 | **只**放一份 agent **dense** vLLM，util 0.70，并发 64 |
| 顺序 | 一次一臂：`--arm ckpt720` 然后 `--arm 0100` |
| 0100 | 离线 merge-to-dense 后的 **dense 路径**（W3 负责 merge 配方）。Driver 只收 `--agent-path`。失败不得 fallback 到 ckpt720 |
| NLI | CPU |
| adjudicator | 远端 `deepseek-v4-flash` |

7. 对照 launcher 门（抄结构，改授权键）：
   `phase6/cuda-packets/P5-T4-GRPO/launch_p5_t4_phase_e1.sh`
   - L1: `PLAN030_P5_T4_OWNER_APPROVAL=1` + `PLAN030_P5_T4_LAUNCH_APPROVAL=1` + receipt path/sha
   - L2: receipt 必须 `phase_E1_look_step100=true`，且 `t5_holdout=false`、`E2=false`、`training=false`
   - L3: `--execute-look` 另需 `PLAN030_P5_T4_PHASE_LOOK_EXECUTE=1`
   - 无 `--execute-look` 时只做 CPU dry preflight，打印 `PHASE_LOOK_READY`，不碰 CUDA
   - 默认缺门 exit 2
8. 主机 Python 提示（仅文档/注释）：ART `.venv` 用于训练；look 是纯 vLLM eval，
   可用 `vllm_runtime/.venv`。**本轮不要 SSH 去验证。**
9. Holdout 禁。0059/0060 禁。E2 禁。不要启动 ART / Unsloth / train_grpo。

## 3. 交付物（只写这些）

### 3.1 `phase6/plan030_p5_t4_phase_look.py`

CPU 可测缝：

- `verify_look_freeze_pins()`：核对 freeze/schedule/membership sha
- `verify_look_receipt(receipt)`：授权边界 fail-closed
- `load_arm_schedule(arm, *, smoke_n=None)`：读 2400 行；smoke 取整 task 的 K8
  （例如 2 task × 8 = 16，或 8 task × 8 = 64）。禁止拆开一组 K8。
- `run_arm(..., backend)`：对每个 schedule 行调用 backend，**必须**把
  `bind_look_episode_seed(row)` 传进 backend。persist 每条 episode（Rule 8）。
- `merge_arm_episodes` → `aggregate` → 两臂齐全后 `pair_arms_to_look_delta`
  → 写出 `looks/look_step100.jsonl`
- `analyze_ready(looks_dir)`：调用 monitor `load_looks_from_dir` 确认 300 行
- CLI：`preflight | run-arm | pair | smoke-plan`
- dry 默认：不 import vLLM、不建 LLM

Live backend（**不要在本轮实例化 LLM**）：一个清晰的 protocol / factory，
文档写明 GPU0=sim / GPU1=agent。若现有 `VllmAgentBackend` 只认
`CUDA_VISIBLE_DEVICES`、单进程双引擎不稳，就设计 **两个进程**
（sim server @ GPU0，agent worker @ GPU1），与历史 `sim_server` 同类。
不要改 `src/agentic_gov/**`。

0100：`--agent-path` 必须存在且 **路径规范化后 ≠ ckpt720 路径**；
否则 fail-closed。不要静默换权重。

### 3.2 `phase6/cuda-packets/P5-T4-GRPO/launch_p5_t4_phase_look.sh`

可执行。`--i-have-owner-approval [--dry-run | --execute-look]`。
`--execute-look` 还要 `--arm ckpt720|0100` 与 `--agent-path`。
env 钉：`SIM_GPU_ID=0` `SIM_GPU_UTIL=0.50` `NLI_DEVICE=cpu`
`AGENT_VLLM_EXTRA_ENGINE_ARGS_JSON={"gpu_memory_utilization":0.70}`
`AGENT_MAX_CONCURRENT_REQUESTS=64` `VLLM_WORKER_MULTIPROC_METHOD=spawn`
`DEDICATED` / ART / trainer 一律不要设。
短 `TMPDIR`（`/tmp/p5t4look`）防 AF_UNIX 107。

无批准时打印 `NOT_AUTHORIZED` exit 2。
dry-run：CPU preflight + `PHASE_LOOK_READY`。

### 3.3 测试 `tests/unit/test_plan030_p5_t4_phase_look.py`

至少：

1. 无 env / 坏 receipt → 拒
2. receipt 缺 `phase_E1_look_step100` 或 `t5_holdout=true` / `training=true` → 拒
3. freeze sha 被改 → 拒
4. mock backend：seed_int 出现在每次 generate 调用
5. 两臂 mock 16-ep smoke（2 task × 8）→ pair → monitor 在
   `require_full_panel=False` 下能读；再测 300 合成走 W1 pair 函数
6. 0100 agent-path 等于 ckpt720 或缺失 → 拒
7. 无效 judge episode 不能变成 0 分（进 retry/invalid 桶）
8. launcher 脚本 `--help` 可用；用 bash -n 语法检查
9. 不加载 trainer / 不 import `phase6.art.train_grpo`

### 3.4 可选小证据

`phase6/artifacts/plan030_p5_t4_look_evidence/driver_cpu_smoke.json`
（mock 跑出来的 16-ep 形状）。不要覆盖 W1 的 freeze 产物。

## 4. 验收

```
pytest -q tests/unit/test_plan030_p5_t4_phase_look.py
ruff check phase6/plan030_p5_t4_phase_look.py tests/unit/test_plan030_p5_t4_phase_look.py
bash -n phase6/cuda-packets/P5-T4-GRPO/launch_p5_t4_phase_look.sh
# launcher 无 env 必须 exit 2
```

mypy `--strict` 覆盖新 py。不要跑全量 pytest。不要改 W1 文件。

## 5. 禁止写

- `phase6/plan030_p5_t4_look_freeze.py` 及 `data/plan030_p5_t4_look_v1/**`（只读）
- `plan030_p5_t4_contract.py` / `monitor.py` / `phase_e1.py` / `phase_d.py`
- `src/**`
- membership / holdout
- 0100 真实 merge 实现（那是 W3）
- git commit / push / SSH / CUDA

## 6. 复杂度

最小能过门、能消费 seed、能 pair。不要新框架、不要 PipelineTrainer、
不要 ART dedicated。报告层 pass@8 可用 W1 sidecar，不要改 monitor。

## 7. 交付格式

```
STATUS: DONE | BLOCKED
PYTEST: N passed
LAUNCHER_NO_ENV: exit 2
SEED_CONSUMED_IN_TEST: yes
```

做完停。不要开 W3。
