# Handoff: Phase 6 GRPO 正式全量铺开前 —— Readiness Ensure（一次性补齐）

> 创建时间: 2026-06-18
> 执行状态: **代码侧 readiness ensure 已完成（2026-06-21）**；实现与压测结果见 `docs/experiment-notes/017-phase6-fullrun-readiness-ensure-20260621.md`
> 本机工作目录: `/Users/sunxichen/Projects/agentic-gov`（Mac M1，无 CUDA）
> CUDA server 预期目录: `/root/agentic-gov`
> 分支: `sunxichen/phase6-rl-exp`
> 上游: `handoff/handoff-phase6-a7-cuda-server-validation-20260618.md`、
> `docs/experiment-notes/016-phase6-a7-monitoring-minloop-cuda-validation-and-grpo-readiness.md`
> 规格: `research-proposal/phase6-grpo-art-integration-spec.md`（A1–A9 契约、§5 顺序、§7 开放点）
> 交接对象: 接手「把 minloop 升级为正式全量 GRPO」的 coding/ops agent

---

## 0. 这次 handoff 的定位（务必读）

A2+A5 最小闭环 + A6 任务池 + A7 监控均已在真实 CUDA/ART/vLLM loop 验证通过
（note 016 = PASS）。**用户只做这一次 readiness ensure**，所以本 handoff 的目标是：
在起更大规模 GRPO 之前，把**所有已知与未被记录的缺口一次性列清、定 owner、定验收标准**，
不留「跑到一半才发现」的坑。

本 handoff 把缺口分三类：

- **Blocker（B1–B4）**：不补，正式 reward 口径错 / loop 被阻塞 / 跑不起来。必须先做。
- **Scale & Hygiene（S1–S6）**：不补，能跑但会 OOM / 撑爆磁盘 / 选错 checkpoint / 指标画不出。
- **Decisions & Pin（D1–D3）**：开工前要定的超参与版本钉选（spec §7 O1–O5 收口）。

note 016 §6 的 R1–R4 已被吸收进下面：R1→B1、R4→B2、R3→S5、R2→S6。**其余为本次新发现。**

每条都给了：现状证据（文件路径）、为什么挡正式训练、最小改动、验收标准。
**不复述已在 note 016 / spec 里写清的内容，按路径引用。**

---

## 1. 必守硬约束（沿用，勿违）

- ❌ leak monitor / simulator 任何信号绝不进 reward / advantage / 终止
  （`research-proposal/adr-simulator-information-boundary.md` 红线）。
- ✅ `phase6/art/*.py` 内 `import art/torch/vllm` 一律延迟/函数内 import（本机要能 ruff/mypy/pytest）。
- ⚠️ 不动 Phase 5 reward 逻辑、Phase 4 simulator、A1–A5 既有契约。
- ✅ `simulator/leak_opening_events` 恒 0；>0 立即停（已由 `train_grpo._log_and_guard_monitoring` 强制）。
- 🔒 任何 API key（DeepSeek/`OPENAI_API_KEY`）只走 server 环境变量，**绝不写进代码/handoff/commit**。

---

## 2. Blockers（B1–B4）：不补则 reward 口径错或 loop 被阻塞

### B1（= R1）接入 DeepSeek adjudicator，对齐 Phase 5 完整 reward 口径

**现状证据**：
- `phase6/art/minloop_launcher.py` 只有 `make_nli()`，**无 `make_adjudicator()`**；
  `train()` / `smoke()` 里 `RewardClients(nli_checker=make_nli())`，`adjudicator` 恒为 `None`。
- 好消息：**reward 阈值口径默认已对**。`runtime/reward_glue.py` → `reward/aggregate.py::compute_reward`
  在 `config=None`/`nli_bundle=None` 时走 `RewardConfig()`（`frozen_v2`）+ `reward/disclosure.py::load_frozen_bundle()`。
  所以 **唯一缺口是 adjudicator 没接**，不是阈值。
- 复用现成件：`verifier/adjudicator.py::OpenAIAdjudicator`（已具 DeepSeek `enable_thinking=false`/temp=0/json_object）
  + `reward/cache.py::CachedAdjudicator`（满足 `verifier/hybrid.py::AdjudicatorClient` Protocol）。

**为什么挡**：spec §2 行140 + §4.2 行205 明确正式训练 reward = local NLI + DeepSeek adjudicator 的完整 hybrid 链；
note 016 §5 已声明 minloop 的 local-NLI-only **不等价于** Phase 5 release gate 口径。

**最小改动**：
- `minloop_launcher.py` 新增 `make_adjudicator()`：env 开关（如 `USE_ADJUDICATOR=1`），
  构造 `CachedAdjudicator(OpenAIAdjudicator(...), cache_path=...)`，传入 `RewardClients(adjudicator=...)`。
- key/endpoint 走 env（`OPENAI_API_KEY`/`OPENAI_BASE_URL`/`AGENTIC_GOV_ADJUDICATOR_MODEL`）。

**接入前必须先做吞吐压测**（B1 的前置，见下）。

**验收**：开 adjudicator 跑一个 2-step minloop，`r_disclosure` 数值随 adjudicator 判定变化、
日志可见 DeepSeek 调用、无 key 泄漏；reward 口径与 Phase 5 gate 一致（抽查若干条 trajectory 的
disclosure 决策与 local-only 不同处合理）。

### B2（= R4）reward 路径异步化，避免 adjudicator 阻塞 event loop

**现状证据**：`phase6/art/rollout.py::rollout_spec` 末尾 `attach_reward_breakdown(...)` 是**同步**调用，
内含两处阻塞：① local NLI（torch 前向）② adjudicator（同步网络 `OpenAIAdjudicator.adjudicate`）。
当前在 async rollout 协程里同步调，会**串行化** K 条 rollout 的 reward。

**为什么挡**：接 B1 后每条 trajectory ~1–3 次 DeepSeek 调用，同步阻塞会把整个 step 的 gather 窗口拖长，
正式全量（K=8、groups 多）下尤其致命（note 016 §7 方法论详述）。

**最小改动（首选 `to_thread`，note 016 §6 R4 / §7.7 结论）**：
- 在 `rollout_spec` 计算 reward 处包 `await asyncio.to_thread(attach_reward_breakdown, ...)`，
  一次性把 NLI + adjudicator 两处阻塞移出主线程。
- 外层加 `asyncio.Semaphore` 尊重 DeepSeek 限流（并发上限由 B1 压测定）。

**⚠️ 连带必修：`CachedAdjudicator` 不是线程安全的**（`reward/cache.py`）。`to_thread` 并发后多线程
共享同一 `self._cache` dict 且每次 miss 都**全量重写**整个 JSON 文件（O(n) + 写竞争 → 缓存文件可能损坏）。
- 加锁保护 `_cache` 读写；把「每次 miss 全量重写文件」改成进程退出时落盘或按批 flush（RL 命中率低，
  写盘价值有限，可考虑 `cache_path=None` 纯内存 + 定期快照）。

**验收**：开 adjudicator + `to_thread` 跑 2-step，单 step gather 墙钟不随 K 线性恶化（K 条 reward 并发）；
缓存文件不损坏；reward 数值与同步路径一致。

### B3（新发现）launcher `train()` 无法表达「全部 task_type」与全量任务池

**现状证据**：`minloop_launcher.py::train()` 里 `task_type_filter={os.getenv("TASK_TYPE","account_balance_query")}`
**永远是单一 task_type**；`max_train_tasks=_env_int("MAX_TRAIN_TASKS", 1)` 默认只取 1 个 task。
即当前 launcher **没有任何途径**跑「4 个 task_type 全量、不限 task 数」的正式训练。
同时 `GROUPS_PER_STEP` 已可由 env 传，但 **val 相关参数全未透出**：`max_val_tasks`/`val_interval_steps`/
`val_groups_per_step`/`seed` 都吃 `GRPOTrainConfig` 默认值。

**为什么挡**：spec §5 第 6 步要求「扩到 4 task_type 全量 + sibling grouping + dynamic filtering」。
另外 `train_grpo.py` 里 `assert_val_covers_phase6_buckets` **只在 `task_type_filter is None` 且
`max_val_tasks is None` 时才触发** —— 当前 launcher 恒传 filter，等于全量训练时这条 Phase 6 Exit
关键护栏（val 必须覆盖 loan+Escalate 桶）从不执行。

**最小改动**：`train()` 支持：
- `TASK_TYPE` 为空/`all` → `task_type_filter=None`；`MAX_TRAIN_TASKS` 支持空值 → `None`（全量）。
- 透出 `MAX_VAL_TASKS`/`VAL_INTERVAL_STEPS`/`VAL_GROUPS_PER_STEP`/`SEED` 到 `GRPOTrainConfig`。

**验收**：`TASK_TYPE=all MAX_TRAIN_TASKS=`（空）能加载全 4 类任务池，且 `assert_val_covers_phase6_buckets`
实际执行（构造一个缺 loan-Escalate 的 val 应抛错——A8 已有该夹具测可参照）。

### B4（= B1 前置）adjudicator 吞吐压测脚本（接入前先撞）

**现状**：无 `phase6/art/bench_adjudicator.py`。

**为什么挡**：正式训练是 `steps×groups×K×~2` 次外部 LLM 调用；不先量饱和点 / 尾延迟 / 限流，
接上去要么拖慢训练要么撞 429。note 016 §6 R1 + §7 已给完整方法论与指标。

**最小改动**：落 `phase6/art/bench_adjudicator.py`：取/造 200–500 段整段对话 premise（覆盖 P-02/narrow-P/N1），
`ThreadPoolExecutor(max_workers=C)` 扫 `C∈{1,4,8,16}`，记录 latency/tokens/finish_reason/429/timeout/empty/JSON 失败。

**验收（note 016 §7.6 判据）**：选定 C 下 `L_p95 ≤ 5s`（可接受 ≤10s）、sustained throughput ≥
`J/T_window`、错误率（含退避后）<1%。**顺带在压测里验证 B1 的 hardening**：把 `OpenAIAdjudicator`
的 `timeout` 调到 20–30s（别让单条卡满 60s 阻塞 GRPO barrier）、补 429 指数退避（现 `max_retries=0`，
仅对空响应重试 —— 见 `adjudicator.py`）。产出「可用并发 C」写回本 handoff/note。

---

## 3. Scale & Hygiene（S1–S6）：跑得起但会崩/撑爆/选错

### S1（新发现）3 张 48G 卡的拆分要落成标准配置

**现状证据**：`minloop_launcher.py::model_config()` 把 `trainer_gpu_ids=(0,)`、`inference_gpu_ids=(1,)`
**硬编码**在 `DEDICATED` 分支里；simulator 走 `SIM_GPU_ID`（默认 `"0"`）。note 016 §3 实测 2 卡下
**必须 `DEDICATED=1`** 否则 GPU0 OOM（trainer + agent 推理 vLLM 默认 0.9 利用率 ≈42.6G 与 simulator
~13.5G 撞车）。

**3 卡目标拓扑**（spec §2.4 表）：GPU0 = Agent trainer，GPU1 = Agent 推理，GPU2 = Simulator 独占。
**好消息**：现有 env 已能表达 —— `DEDICATED=1`（trainer=0/inference=1）+ `SIM_GPU_ID=2`。
**但有两个要落实的点**：
1. trainer/inference 卡号在 launcher 里写死为 0/1，3 卡正好契合，无需改代码；**但要在标准配置里固化**
   `DEDICATED=1 SIM_GPU_ID=2`，并把 `SIM_GPU_UTIL` 提高（独占卡可给 0.5–0.8，比 2 卡共卡的 0.25 宽松）。
2. **NLI 放哪张卡**（与 S5 联动）：3 卡下 GPU2 仅 simulator(~12–13G)，余量大 →
   `NLI_DEVICE=cuda:2` 最稳，避开 trainer(GPU0)。2 卡下放 GPU0（trainer+sim 同卡，note 016 §6 R3 估 ~1G 可吸收）。

**决策依据**（spec O2）：先 2 卡打通正式配置；若 rollout 吞吐受限（每 task K×多 group×多轮，
Agent+Simulator 同卡 GPU? 不，2卡时 simulator 与 trainer 同卡 GPU0、agent 推理独占 GPU1），
观察 agent 推理(GPU1) 与 trainer(GPU0) 是否互等 —— 多轮 agentic 的瓶颈是 rollout 吞吐，
**simulator 与 trainer 共卡(GPU0)在 train 阶段会争用**，故全量正式训练倾向 3 卡把 simulator 隔到 GPU2。

**验收**：3 卡 `DEDICATED=1 SIM_GPU_ID=2 SIM_GPU_UTIL=0.6 NLI_DEVICE=cuda:2` 跑 2-step 全 4 task_type，
三张卡显存峰值都 <48G、无 OOM；记录每卡峰值与 rollout 墙钟，对比 2 卡判断是否加第 3 卡（spec O2 收口）。

### S2（新发现）checkpoint 磁盘管理 + best-checkpoint 选择未接

**现状证据**：`train_grpo.py` 每个 `backend.train()` 后 ART 会在
`.art/<project>/models/<name>/checkpoints/<step:04d>/` 存一份新 LoRA（rank128，每份数百 MB）。
**没有任何 `model.delete_checkpoints(...)` 调用**。spec §4.5 明列要
`model.delete_checkpoints(best_checkpoint_metric="val/strict_success")`。

**为什么挡**：正式训练几十到几百 step → checkpoints 累积几十 GB，`/root/autodl-tmp` 会被撑爆中断训练；
且训练结束后没有「按 val 指标挑最优 checkpoint」的机制，无法产出 Phase 6 交付模型。

**最小改动**：
- 在 `train_grpo` 训练循环中按周期调 `model.delete_checkpoints(best_checkpoint_metric="val/strict_success")`
  （保留 best + 最近若干）。**前置条件已满足**：此前对话「第 3 点」要补的 **val 评估分支其实已在代码里**
  —— `_maybe_log_val_rollouts` 已 `model.log(..., split="val")` 出 `val/strict_success`
  （key 经 ART split 前缀化为 `val/strict_success`）。即 val-checkpoint 设计问题的「评估分支」已落地，
  **本条只差「用它来选/清 checkpoint」这一步**（叠加 S3 的 val 采样量修复才可信）。
- 确认 best 指标语义（strict_success 越大越好；ART 的 `best_checkpoint_metric` 方向是否需配 `higher_is_better`，
  按钉定的 ART 版本 API 核对）。

**验收**：长 step 跑后 `.art/.../checkpoints/` 只保留 best + 最近 N，磁盘不单调增长；
最终能定位「val/strict_success 最优」的 step。

### S3（新发现）val 采样量太小，best-checkpoint 会被噪声带偏

**现状证据**：`_maybe_log_val_rollouts` 用 `group_size_k=1`，`val_groups_per_step` 默认 4 →
**每次 val 仅 4 条 rollout**。`val_interval_steps` 默认 1（每 step 都 val）。

**为什么挡**：4 条样本的 `val/strict_success` 方差极大，拿它当 `best_checkpoint_metric`（S2）会选错；
且每 step 都跑 val 会显著拉长 wall-clock。

**最小改动（与 B3 透出 val 参数联动）**：正式 run 调大 `VAL_GROUPS_PER_STEP`（覆盖更多 val 任务，
建议覆盖整个 val 池或至少每桶足量），降低 val 频率（`VAL_INTERVAL_STEPS` 设 5–10），
确保每次 val 至少覆盖 loan×Escalate 桶足够样本（ADR-C 恢复曲线是 Phase 6 Exit 判据）。

**验收**：val 指标在相邻评估点不剧烈抖动（同分布下方差可接受）；loan×Escalate 切片每次 val 有
≥ 阈值条样本（`task_expected/loan_repayment_query/Escalate/count` 可查）。

### S4（新发现）full-scale K/G 下需重测显存与 rollout 吞吐

**现状证据**：note 016 minloop 是 `K=4 G=1 MAX_TRAIN_TASKS=2`；spec O3 计划 `K 4→8`、`groups_per_step` 扩到 8。
单 step `N_traj=G×K` 从 4 →最多 64，训练 batch token 量与 rollout 次数都数量级上升；`MAX_SEQ_LENGTH=8192`。

**为什么挡**：trainer 显存随有效 batch / 序列长度上升，可能 OOM；rollout 墙钟随 N_traj 线性增长，
是 agentic RL 的主瓶颈（note 016 §7）。minloop 的显存余量结论不能外推到全量。

**最小改动/动作**：按阶梯放大 `GROUP_SIZE_K`(4→8)、`GROUPS_PER_STEP`(1→4→8) 各跑 1–2 step 探针，
记录三卡峰值显存与单 step 墙钟；OOM 时按 note 016 §6 顺序降 `SIM_GPU_UTIL`/K，或上第 3 卡（S1）。
`AGENT_MAX_CONCURRENT_REQUESTS` 控制 rollout 并发以平衡推理卡压力。

**验收**：选定的 `(K, groups_per_step)` 在 3 卡下稳定不 OOM，单 step 墙钟可接受（结合 B4 的 adjudicator
并发使 reward 不成为额外瓶颈）。

### S5（= R3）NLI 改 GPU 运行并复测数值一致

note 016 §6 R3 已写清。要点：`make_nli()` 默认 `NLI_DEVICE=cpu`（`minloop_launcher.py`），
mDeBERTa-base ~1G，正式 run 设 `NLI_DEVICE=cuda`（3 卡建议 `cuda:2`，见 S1）。
**验收**：device 改变后 reward 判定数值与 frozen 阈值结果**完全一致**（device 只改速度不改判定），
且不与 trainer/sim 抢崩；reward 阶段 NLI 前向提速。

### S6（= R2）leak 指标 flush 到 W&B 的缺口

note 016 §6 R2 已写清。`monitor_simulator_leaks_for_rollouts` 在不传 `wandb_run` 时
**不回退全局 `wandb.run`**（对比 `log_training_monitoring` 有回退），导致 `simulator/leak_opening_events`
画不出曲线。**修复（~1 行）**：`train_grpo._log_and_guard_monitoring` 把 `model._get_wandb_run()` 透传给
`monitor_simulator_leaks_for_rollouts(... wandb_run=...)`；或在该函数内补与 `log_training_monitoring`
相同的全局回退。guard 强制逻辑不依赖 W&B（已验证），此项纯为安全指标上 dashboard。
**W&B 接入**：ART 在 env 有 `WANDB_API_KEY` 时自动 init；autodl 可在线或 `WANDB_MODE=offline` + 事后 `wandb sync`。
**验收**：dashboard 能画出 `train/simulator/leak_opening_events` 与 `val/...` 恒 0 的曲线。

### S7（已决策）contrast pair 在 GRPO 的处理 —— 隔离成组 + 成对采样

> 收口此前对话「第 3 点前置」的 **sibling grouping** 设计问题（val-checkpoint 部分已落在 S2+S3）。
> 下面两条**已拍板**（2026-06-18），实现者直接照做，不再是开放选项。
> **决策依据与详细论证见 `research-proposal/adr-phase6-contrast-pair-grpo-grouping.md`。**

**背景（关键，先理解再动手）**：contrast pair 是 minimal pair —— A/B 只在 boundary factor 不同、
其余协变量冻结（方案 §11 C3 + `phase2-contrast-set-spec.md`），且**两侧正确终局通常不同**（一侧 Finish、
另一侧 Escalate/error-recovery）。因此 contrast pair 在 GRPO 里的价值是**让策略学到「该 Finish 还是该
Escalate」的决策边界（curriculum/覆盖）**，**不是在一个 group 内对比 A/B**：若把 A/B 塞进同一 GRPO group，
group-relative advantage 会跨两个「正确答案不同」的 task 归一化 → 信号被污染。

**现状证据**：`train_grpo.py::collect_train_groups` 算了 `_keys = [sibling_group_key(s) ...]` 后立即
`del _keys`（**no-op**）；真正分组是 `gather_trajectory_groups` 对**每个 scenario 各建一个 `TrajectoryGroup`**。
因 `sibling_group_key` 与 scenario 一一对应，「按 sibling_key 分组」≡「按 scenario 分组」，故隔离约束
（spec §4.5「canonical A/B 各自成 group、naturalized 独立、不与 canonical 混组」）**已被天然满足，no-op 不是 bug**。

**决策 1 — 不做批次共调度，保持隔离，仅收口 no-op**：
- 不实现「强制 A/B siblings 进同一 step」的 pair-aware 调度。理由：GRPO advantage 永远在 group 内归一化，
  同 step 只是同一次 optimizer 更新，整 epoch 下两侧都会被看到，共调度只是**未经证实的二阶收益**，
  却会约束 `groups_per_step` 配对、降低调度灵活度、给消融引入混杂变量（损害「RL>SFT」的可归因性）。
  contrast pair 的研究价值来自①池覆盖两侧（已保证）②eval 期 contrast-set 度量边界区分（方案 §10/Phase 7），
  **均不依赖 step 相邻**。
- **动作**：把 `collect_train_groups` 里 `_keys=...; del _keys` 改成一句注释，说明 per-scenario 分组
  已满足隔离约束（消除「算了又丢」的误导）。
- **触发再议**：仅当 eval 出现「边界塌缩」证据（contrast-set 上无法区分 Finish/Escalate、偏向过度 Finish）时，
  再把共调度作为定向干预重启。

**决策 2 — 子采样必须成对（pair-aware），保护边界覆盖**：
- `rl_task_pool.stratified_sample_for_phase6` 现在按**单个 scenario** 洗牌挑选，`max_tasks` 限额下可能
  **只留 canonical pair 的一侧、丢另一侧**。这会破坏边界覆盖，且**残留侧多为 Finish 侧 → 训练信号偏向
  过度 Finish**，与 Phase 6 Exit「hard violation 不上升」直接冲突；并污染论文 contrast-set 配对统计
  （方案 §11 F4「264 budget 仅统计 canonical」）。
- **动作**：改子采样为**按 `sibling_group_key` 的 canonical pair（及 naturalized 对）整对进出**，
  loan+Escalate floor 也按「对」计数（沿用现有 floor 语义，只是单位从 scenario 改成 sibling group）。
- **范围**：全量 train（`max_tasks=None`）不采样、pair 天然完整；本决策主要保护 **val 子采样**与
  **各种子规模消融**（方案 §10 必做消融）的正确性。

**验收（本机可写可测，A8）**：
- 断言任一 step 的任一 group 内不含跨 `pair_id` 的混合 sibling（当前已天然成立，固化防回归）。
- 断言 `stratified_sample_for_phase6` 子采样后，任一 canonical pair_id 要么 A/B 都在、要么都不在
  （naturalized 同理）；loan+Escalate floor 仍满足。

**验收**：A8 加一条断言「任一 step 的任一 group 内不含跨 `pair_id` 的混合 sibling」（当前已天然成立，
测可固化防回归）；若选 B，再断言同 pair 的 A/B 在同 step 出现。

---

## 4. Decisions & Pin（D1–D3）：开工前定稿（收口 spec §7 O1–O5）

### D1 超参定稿（O3）：K / groups_per_step / lr / train_steps / val 频率 / loan 权重
- 起点：`K=4, lr=1e-5`（spec O3），按 S4 探针定 `(K, groups_per_step)`。
- **GRPO 无可见 KL（重要）**：note 016 §2 实测本 ART/TRL 版本**不暴露** `kl/approx_kl/policy_loss/clip_ratio`，
  只有 `loss/train`、`loss/grad_norm`、`loss/entropy`、`loss/learning_rate`。→ 无法靠 KL 曲线发现策略漂移，
  须靠 `loss/entropy` + `loss/grad_norm` + val 指标 + format_failure_rate 兜底监控；如 ART/TRL 的 `train()`
  支持 `beta`(KL 系数) 参数，明确设定以防过度偏离 SFT 起点（按钉定版本 API 核对，见 D3）。
- **loan 采样权重**（ADR-C / spec §4.6）：确认 `rl_task_pool.stratified_sample_for_phase6` 的 loan+Escalate
  floor 在全量池下实际生效（A8 已测，但要在正式 `MAX_TRAIN_TASKS` 下复核 loan 不被 main 稀释）。

### D2 起点路线（O1）已定稿，仅需固化
路线 0（merge）已 Accepted（spec §4.4 + note 014）。固化：`MERGED_AGENT`/`AGENT_TOKENIZER` 指向
`/root/autodl-tmp/checkpoints/agent_sft/qwen3_8b_lora_r128/merged_artenv_peft_20260614_180212`，
**旧 `merged_lf` 不得用作 seed**。`SIM_LORA` 正确路径（note 016 §3 修正）：
`/root/autodl-tmp/checkpoints/simulator_sft/qwen3_4b_lora_r64/checkpoint-2070`（**handoff-20260618 §4 给的
`/root/agentic-gov/phase4/...` 路径已失效，勿用**）。

### D3 ART 版本钉选（O5）+ 回填真实 metric key
note 016 §2 已实测本 ART/TRL 暴露的真实 key（`loss/*`、`data/*`、`time/*`、`throughput/*`，无 KL/clip）。
**动作**：把当前 server venv（`/root/autodl-tmp/conda_envs/agentic-gov-art`）的 ART/TRL/vLLM/unsloth 精确版本
钉进 spec O5 与一份 server 侧 `requirements` 记录（注意 `model_config.py` 已有 vLLM/TRL compat shim 与
Megatron stub，换版本前先确认 shim 仍适用）。**正式训练不得用 `ART_ALLOW_OPTIONAL_IMPORT_SHIMS=1`**
（那是 A4 seed 验证专用，会装假 Megatron 符号 —— 见 `model_config._install_art_optional_import_stubs`）。

---

## 5. 还要顺手确认的小风险（low effort，列出避免遗漏）

- **rollout 与 episode_runner 终局逻辑双份漂移**（spec §4.2 警告）：`rollout.py` 重实现了
  `Finish/Escalate/Call_API/Ask_User/ParseError/hard_sandbox` 判定，须与 `runtime/episode_runner.py`
  的 `HARD_SANDBOX_ERRORS`/`failure_class` 逐条一致。建议加一个轻量 parity 断言/测试（本机可测），
  防止全量训练时 reward 因判定漂移而错。
- **长任务编排**：正式 run 用 `nohup`/`tmux` 后台（handoff-20260618 §0/§4 已述）；注意 `minloop_launcher`
  的 `_enable_hang_diagnostics` 每 `HANG_DUMP_SECS`(默认300) dump traceback —— 长训练建议设 600–900（保留），
  小验证 `HANG_DUMP_SECS=0` 关掉（note 016 §4）。
- **sim server 生命周期**：launcher 用 `start_sim_server` 拉起、`finally` `terminate`；若 launcher 被 kill,
  确认无孤儿 vLLM 占卡（`ps aux | rg vllm`），长训练前演练一次异常退出回收。
- **teardown 噪音**（note 016 §4）：`Event loop stopped before Future completed` 是 ART 库收尾竞态，
  退出码 0、不影响结果，不必修；嫌脏可在 `async_main` 收尾 `suppress`。
- **secrets 卫生**：commit 前 `git diff --cached` 自查无 `OPENAI_API_KEY`/`WANDB_API_KEY` 等。

---

## 6. 建议执行顺序（风险驱动，一次做完）

1. **B4 压测** → 定可用 adjudicator 并发 C + hardening（timeout/429）。
2. **B1 + B2 同改**（接 adjudicator 必须连 `to_thread` + CachedAdjudicator 线程安全），2-step 验证 reward 口径。
3. **B3 launcher 全量参数透出** + `assert_val_covers_phase6_buckets` 实跑。
4. **S6 leak→wandb** + **S5 NLI→GPU 复测一致** + **S7 收口 no-op & 成对子采样**（小改，先清干净再放大）。
5. **S1 3 卡标准配置** + **S4 K/G 显存/吞吐探针**（2-step，全 4 task_type）。
6. **S2 checkpoint 清理 + best-checkpoint** + **S3 val 采样量**（长跑前最后两块拼图）。
7. **D1/D3 超参与版本钉死**，**D2 路径固化** → 更新标准启动配置（替换 handoff-20260618 §4 模板）。
8. 全绿后起正式全量 GRPO（spec §5 第 6–7 步 → Phase 6 Exit 判据 §6/§9）。

---

## 7. 验收门禁（client 侧代码，每次改完跑）

```bash
uv run ruff check .
uv run mypy
uv run pytest tests/phase6 -q   # 现 27 passed，新增 B2/B3/S2/§5 parity 须补测且保持全绿
```
- 新增本机夹具测覆盖：`make_adjudicator` 开关与降级、`to_thread` reward 不阻塞（可用假 adjudicator）、
  CachedAdjudicator 并发安全、launcher 全量参数解析（`TASK_TYPE=all`/空 `MAX_TRAIN_TASKS`）、
  rollout↔episode_runner 终局 parity。
- server 侧最终验收：2-step 全 4 task_type、3 卡、adjudicator-on、`val/strict_success` 与
  `simulator/leak_opening_events=0` 上 dashboard、checkpoint 清理生效、显存不 OOM。

---

## 8. Suggested Skills

- **`tdd`**：B2/B3/S2 与 §5 parity 都有明确 I/O（假 trajectory/假 adjudicator → 期望行为），先 red 后绿最稳。
- **`diagnose`**：S4 显存/吞吐探针、S1 多卡争用、B4 压测尾延迟异常，进诊断循环定位最快。
- **`worker`**：B4 压测脚本、A8 多个新增夹具测、S 系列多处小改可并行委派。

---

## 9. 分支状态

`sunxichen/phase6-rl-exp` 含 A7 改动 + spec/handoff/note，**未 push、无 upstream**。
动远端需用户明确许可（`git push -u origin sunxichen/phase6-rl-exp`）。本 handoff 不要求 server agent 做同步
（文件同步由用户手动完成，沿用 handoff-20260618 约定）。

本 handoff 到此结束。
