# Worker brief — P5-T2 lane (`w5_probe`): T2 probe freeze builder + analyzer (CPU)

你是这个 lane 的唯一实现者。这份 brief 是自包含的：不要假设你知道项目历史。凡 brief 未授权的事一律不做。
**这一轮只做 CPU 侧**：T2 probe 的 freeze 构建 + 结果分析器。**不碰 GPU、不发射、不调用任何模型后端。**
GPU 发射由 orchestrator 在 freeze 通过验收后另走 launch 脚本。

## 0. 一句话任务

把 P5-T3a 的真实 pilot（144 个任务）建成 **T2 难度校准 probe 的 execution freeze + episode schedule**
（144 × K=8 = **1,152 episodes**，单臂 = pre-RL SFT **ckpt720**），并实现**结果分析器**
（把 executor 产出的 episode 结果归约为 headroom/precision 模块消费的 classification-report 形状）。
全程 CPU 可测：freeze 构建是纯函数；分析器对合成 episode 结果有完整单测。

## 1. 项目背景（最小集）

- 中文电子政务（公积金）agentic RL。任务 = 用户开场 + 隐藏 DB 状态 + 政策边界 + 期望终局动作
  （Finish / Escalate / FinishWithRefusal）。4 task_type × 3 terminal = **12 个 cell**。
- 当前阶段 Plan 030 Stage P5，目标是在 12 cell 上训练泛化的 agentic RL 模型并一次性判定。
  **T2 = 难度校准**：在 ckpt720 上对 pilot 任务跑 K=8，得到每 cell 的基线成功率与 headroom
  （0/8 死池 / 2–6/8 可学带 / 7–8/8 饱和），据此定后续 3,100–3,200 条任务的难度配比。
- 你的产物是 T2 probe 的「CPU 发射前件」：freeze（冻结契约）+ schedule（逐 episode 行）+
  分析器（post-run 归约）。发射本身在主机上由 `sr6_c15_rek8_executor` 机制执行（orchestrator 负责）。

## 2. 上游事实（已核实，不要重新推翻，可以质疑并报告）

1. **pilot 任务**：`phase6/data/plan030_p5_t3a_pilot_live_v1/tasks.jsonl`（144 行，每行含
   `task`（完整 CanonicalTask payload）+ `difficulty_level` L1/L2/L3 + `cell` + `family_id` + `task_id`）。
   这是真实 provider 生成、全过有效性硬门与多样性 gate 的 pilot。
2. **probe packet（权威）**：`phase6/artifacts/plan030_p5_t2_probe_spec_evidence/probe_request_packet.json`
   —— 已用真实 manifest 重建，12 cell 全覆盖（每 cell 12 条）、K=8、**1,152 episodes**、
   checkpoint=`pre-rl-sft:qwen3-4b:checkpoint-720:merged_4b_ckpt720`、packet self-sha `1f440804…`。
   **你的 freeze 必须与 packet 的绑定一致**（任务清单 sha、K、episode 数、checkpoint、judge config）。
3. **GPU receipt（权威）**：`phase6/artifacts/plan030_p5_t2_probe_evidence/owner_probe_gpu_authorization_receipt.json`
   —— 绑定 packet sha `1f440804…`、ckpt720 路径、K8、1,152 episodes、judge config `5482babb…`。
   receipt 的 `authorization_boundaries` 里训练/GRPO/正式评测/provider/T3b 全 false。
4. **可复用的执行机制（主机与本地都有）**：
   - `phase6/sr6_c15_rek8_executor.py`：`C15VllmEpisodeExecutor`（vLLM agent + frozen simulator + sandbox +
     reward-v3 terminal-gated）、`run_host_preflight`、双 shard `worker`、`merge_pairs`。
     它消费 `c15_rek8_execution_freeze.json` + `c15_rek8_episode_schedule.jsonl`。
   - `phase6/sr6_c15_rek8_freeze.py`：现有 freeze 构建器（C15 用）。**你的 T2 freeze 结构必须与它同构**，
     这样 executor 不用改就能跑。
   - **reward-v3 配置 sha `5482babb477eec3a03f5a97884bb1c49fed555a42bc195269ece0bfc9669aba9`**
     （binding `sr5-final-prepared-pool-k8-v3-r1`）——与 packet 的 `judge_config_sha256` 一致，**复用**。
5. **episode schedule 行形状**（executor 消费，见 `sr6_c15_rek8_episode_schedule.jsonl` 既有行）：
   `episode_id / episode_row_sha256 / expected_terminal_action / panel_role / prepared_candidate_id /
   rollout_index / sampling_claim / status / task_id`。你的 T2 schedule 必须同构。
6. **seed 策略（packet 冻结）**：`seeds_recorded_in_pair_never_consumed_by_backends` ——
   **episode 行要记录 seed（episode_seed 字段），但 executor/后端不得消费它**（历史教训：executor 曾丢弃
   episode seed，导致 sampling claim 失效；T2 沿用 c15rek8 的 `C15_INDEPENDENT_K8_ROUTING_SAMPLE` 语义，
   不声称 seed-paired、不声称 replay-equivalent）。
7. **分类报告形状**（headroom/precision 模块消费，见
   `phase6/artifacts/sr6_c15_rek8_cuda_execution_evidence/c15rek8_0724_102800/classification_report.json`）：
   顶层 `binding_id / config_sha256 / candidates / classification_counts / sampling_claim / schedule_sha256 …`；
   每个 candidate 含 `task_id / task_type / expected_terminal_action / k / r_complete_one_count /
   valid_unique_episode_count / reason / sft_k8（arm-A 计数，本 probe 单臂则记 SFT ckpt720 计数）/ …`。
   **你的分析器要产出这个形状**，让 `plan030_p5_t2_headroom.py` 与 `plan030_p5_precision.py` 直接消费。

## 3. 交付物（具体）

### 3.1 `phase6/plan030_p5_t2_freeze.py` — freeze 构建器（纯函数，CPU）

1. `build_t2_freeze(*, manifest_path, packet_path, out_dir, k=8)`：
   - 读真实 pilot manifest（144 行）与 probe packet；
   - 校验：144 行、12 cell 全覆盖、每行 difficulty_level ∈ {L1,L2,L3}、family_id 非空；
     **manifest sha 与 packet 的 `task_manifest.source_sha256` 一致**（fail-closed，不一致即抛错）；
   - 构建 `p5_t2_execution_freeze.json`：字段与 `c15_rek8_execution_freeze.json` 同构——
     `freeze_id / schema_version / status=PREPARED / episodes=1152 / authorization_boundary /
     agent_identity（= ckpt720 identity，**不要写 C15**）/ input_hashes（manifest sha + packet sha）/
     panel（12 cell 各 12 的组成）/ reward_v3_k8_contract（binding `sr5-final-prepared-pool-k8-v3-r1`、
     config_sha `5482babb…`）/ runtime_requirements（agent_base=
     `/root/autodl-tmp/checkpoints/agent_sft/qwen3_4b_lora_r128/merged_4b_ckpt720`、agent_lora_path=null、
     simulator_base/lora 从既有 freeze 抄）/ sampling（claim = `P5_T2_INDEPENDENT_K8_ROUTING_SAMPLE`，
     not_claimed 同 c15rek8 语义）/ skeleton。
   - `freeze_sha256`：canonical JSON + sha256（与 `plan030_p5_validity_gate` 同一约定：sort_keys、紧凑、
     self-hash 字段先置空）。
2. `build_t2_schedule(freeze)` → `p5_t2_episode_schedule.jsonl`：144 × 8 = 1,152 行，每行
   `episode_id = "P5-T2:<task_id>:<rollout_index>"`、`task_id / expected_terminal_action /
   rollout_index / panel_role="P5_T2_DIFFICULTY_PROBE" / prepared_candidate_id=task_id /
   sampling_claim="P5_T2_INDEPENDENT_K8_ROUTING_SAMPLE_NOT_SEED_PAIRED_NOT_REPLAY_EQUIVALENT" /
   episode_seed=<recorded，executor 不消费> / status="K8_EPISODE_PENDING_NOT_EXECUTED" / episode_row_sha256`。
   校验：恰好 1,152 行、episode_id 无碰撞。
3. `verify_t2_freeze(out_dir)`：逐字节重算（Rule 7：payload 不含活体测量值——无时间戳、无绝对路径、
   无工作树摘要；seed 是冻结常量不是活体）。
4. CLI：`build` / `verify`。

### 3.2 `phase6/plan030_p5_t2_analyze.py` — 结果分析器（CPU，对合成输入单测）

1. `analyze_t2_episodes(*, episodes_jsonl, freeze, out_dir)`：输入 = executor 产出的 episode 结果
   （逐 episode 行含 `episode_id / task_id / strict_success / r_complete / r_terminal / …`，形状以
   `sr6_c15_rek8` 的 merge 输出为准，你从既有 evidence 推断并写成**输入契约**），输出：
   - `classification_report.json`：c15rek8 形状（candidates 每任务一个：`r_complete_one_count` = 该任务
     K=8 中 strict_success 计数、`valid_unique_episode_count`、`task_type / expected_terminal_action /
     difficulty_level / family_id`（**你的候选要额外带 difficulty_level 与 family_id**，headroom 分析按
     难度分层需要它；这是对既有形状的**加字段**，不删字段）；
   - `per_cell_report.json`：12 cell × 3 难度的 success 数分布（这是 headroom 的直接输入）；
   - `summary.json`：self-hash、binding、calls 等。
2. **严格校验**：每任务 episode 数必须恰好 K（8），缺则 fail-closed；strict_success 必须是 0/1；
   有效 episode 数（非 infra 失败）必须记录。
3. 对合成 episode 输入（包括：K=8 全成功 / 全失败 / 混合 / 缺 episode / 非 0/1 值）有完整单测。

### 3.3 测试 `tests/unit/test_plan030_p5_t2_freeze.py` + `test_plan030_p5_t2_analyze.py`

必须能抓错：
- manifest 与 packet sha 不一致 → 抛错；
- 12 cell 覆盖不全（删一格）→ 抛错；
- difficulty_level 非法 → 抛错；
- schedule 行数 ≠ 1,152 → 抛错；episode_id 碰撞 → 抛错；
- 分析器：缺 episode / 非 0/1 / 任务 episode 数 ≠ 8 → 抛错；
- 分析器产出的 classification_report 能被 `plan030_p5_t2_headroom` 的输入契约接受
  （跑一次 `headroom` 的合成输入检查）；
- verify 改一字节 → 失败；
- 无恒真断言。

## 4. 你的工作区与写入范围

**主树** `/Users/sunxichen/Projects/agentic-gov`（当前 clean 已 push）。

```bash
cd /Users/sunxichen/Projects/agentic-gov
export PYTHONPATH="$PWD/src:$PWD"
PY=.venv/bin/python
```

**允许新建/写入（仅这些）**：
- `phase6/plan030_p5_t2_freeze.py`、`phase6/plan030_p5_t2_analyze.py`
- `tests/unit/test_plan030_p5_t2_freeze.py`、`tests/unit/test_plan030_p5_t2_analyze.py`
- `phase6/artifacts/plan030_p5_t2_probe_freeze_evidence/`（freeze 产物，新建）
- `phase6/handoff/p5_t2_w5_probe_report.md`

**禁止**：
- 任何 `src/agentic_gov/**`
- 既有 `phase6/plan030_p5_*.py`（contract/verdict/precision/validity_gate/probe_spec/headroom/t3a_*）
- `phase6/sr6_c15_rek8_executor.py`、`sr6_c15_rek8_freeze.py`、`sr6_bridge_k8_*`（只读参考）
- 任何既有 `phase6/data/**`、`phase6/artifacts/**` 里的既有文件
- `phase6/tickets/**`、`docs/**`、`research-proposal/**`
- **不 commit、不 push、不破坏性 Git**
- **不加载模型 / 不碰 GPU / 不调 provider / 不跑 rollout**（你的模块必须纯 CPU 可测）

## 5. 验收标准（orchestrator 会亲自复验）

1. `build` 产物 freeze + schedule：1,152 行、12 cell 全覆盖、manifest sha 与 packet 一致、
   `verify` 逐字节 PASS、payload 无活体测量值。
2. 分析器对合成输入的 classification_report 能被 `plan030_p5_t2_headroom` 消费（字段对齐）。
3. `pytest tests/unit -q`（全量）无新增 fail；ruff clean；mypy（干净口径，只有 2 条既有 wandb 红）。
4. 报告给出：freeze 结构说明、与 c15rek8 freeze 的字段差异表（你加/改/删了什么）、
   分析器输入契约的确切形状、测试数字。

## 6. 交付格式

完成后把**完整**报告写进 `phase6/handoff/p5_t2_w5_probe_report.md`，终端只回复该路径 + ≤10 行摘要。
报告必须包含：freeze/schedule 的字段表、与 c15rek8 的差异、分析器输入契约、测试/ruff/mypy 实际数字、
证据文件 sha256、需要 orchestrator 决策的事项、对 brief 上游事实的异议（如果有）。
不要复述 brief。写你发现的东西。宁可提出异议，不要沉默地绕过。
