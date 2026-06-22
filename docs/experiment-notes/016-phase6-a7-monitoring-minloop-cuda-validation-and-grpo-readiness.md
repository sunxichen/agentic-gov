
> 日期：2026-06-18
> 阶段：Phase 6 A7 监控扩展 CUDA server 验证（`MODE=train`，2-step GRPO minloop）
> 状态：**A7 监控 minloop 通过（green）**；正式 GRPO 前仍有 4 项 readiness 缺口（见 §6）
> 相关：`research-proposal/phase6-grpo-art-integration-spec.md`、
> `handoff/handoff-phase6-a7-cuda-server-validation-20260618.md`、
> `docs/experiment-notes/015-phase6-a2-minloop-split-venv-bringup-and-http-simulator.md`、
> `phase6/art/train_grpo.py`、`phase6/art/monitoring.py`、`phase6/art/rollout.py`、
> `phase6/art/trajectory_adapter.py`、`phase6/art/minloop_launcher.py`、
> `src/agentic_gov/reward/disclosure.py`、`src/agentic_gov/verifier/hybrid.py`、
> `src/agentic_gov/verifier/adjudicator.py`

---

## 1. 一句话结论

A7 监控扩展（训练期 rollout 汇总 + simulator opening-leak guard）在真实 CUDA / ART / vLLM
GRPO 训练 loop 中**可运行、可打点、leak guard 强制生效且不被绕过**，reward 与 simulator 行为
未被污染。**结论：PASS，可进入更大规模训练**，但需先补齐 §6 的 4 项 readiness。

本次目标不是提升 reward，而是验证监控接入；故 reward 不变是预期。

---

## 2. Run 配置与证据

- RUN_DIR：`phase6/runs/a7_monitoring_minloop_20260618_222011`
- 配置：`MODE=train TRAIN_STEPS=2 GROUPS_PER_STEP=1 GROUP_SIZE_K=4 MAX_TRAIN_TASKS=2
  TASK_TYPE=loan_repayment_query`，`DEDICATED=1`（见 §3）。
- Agent = merged SFT Qwen3-8B（`merged_artenv_peft_20260614_180212`）；
  Simulator = frozen Qwen3-4B + Phase4 LoRA `checkpoint-2070`（HTTP vLLM split）。
- `summary.json = {"status": "train_completed"}`，进程退出码 0，GPU 显存正常释放。

成功判据逐条核对：

1. **进程正常结束 + summary 存在**：✅ `train_completed`。
2. **无 hard failure**：✅ 日志中 `leak detected` / `payload missing` 均 0 命中。
3. **train 监控指标**（持久化在 ART `history.jsonl`）：✅ 含新增 A7 rollout 数值
   `train/completion_tokens`、`train/truncated`、`train/ask_user_count`、`train/call_api_count`，
   以及 `train/dynamic_filter/{kept_groups,dropped_groups,drop_rate,skipped_all_groups}`、
   `train/{reward,reward_std_dev,strict_success,hard_violation,format_failure,r_complete,
   r_disclosure,r_escalate,turn_count}`。
4. **val 指标**：✅ 两个 step 都跑了 val（`val/strict_success`、`val/hard_violation`、
   `val/format_failure` + 上述 numeric 子项）。
5. **`simulator/leak_opening_events` 恒为 0**：✅ 4 个 batch（step0/1 各 train+val）全过 guard。
6. **ART Layer 1 真实 metric key（回填 spec O5）**：
   - `loss/train`、`loss/grad_norm`、`loss/entropy`、`loss/learning_rate`
   - `data/step_*` 与 `data/cum/*`（num_groups_submitted/trainable、num_trajectories、
     trainer_tokens、num_gradient_steps）
   - `time/step_*`、`time/cum/*`、`throughput/avg_trainer_tok_per_s`
   - **注意**：本 ART/TRL 版本**没有**独立的 `kl/approx_kl/policy_loss/clip_ratio/reward_mean`
     key；reward 走我们自己的 `train/reward`/`train/reward_std_dev`，KL/clip 未单独暴露。

GRPO 行为观察（两步只有一步真正更新权重）：
- step0：4 条 reward 全 = 0.8（`reward_std_dev=0`）→ dynamic filter `drop_rate=1.0`，整组丢弃，
  **无梯度更新**。
- step1：reward 有差异（`reward_std_dev≈0.21`）→ 保留，跑了 3 个 gradient step（`loss/train≈0.025`）。

A7 接线确认（`train_grpo.py`）：`_log_and_guard_monitoring` 在**每个 train step
（`backend.train` 之前）**与**每个 val step**都被调用，内部先 `log_training_monitoring`，
再校验 leak payload 是否存在（缺失即 `RuntimeError`），最后 `monitor_simulator_leaks_for_rollouts`
（`leak_opening_events>0` 即 `RuntimeError`）。run 跑到 `train_completed` 且无对应 RuntimeError，
即证明监控真实挂进 loop、payload 未缺失、leak 恒 0。

---

## 3. 两个环境/配置修正（与 handoff 不一致处）

1. **`SIM_LORA` 路径过期。** handoff 第 4 节给的
   `/root/agentic-gov/phase4/eval_result/simulator_sft/checkpoint-2070` 在 server 上不存在；
   实际有效路径是
   `/root/autodl-tmp/checkpoints/simulator_sft/qwen3_4b_lora_r64/checkpoint-2070`
   （与上次 accepted run 的 `sim_vllm_server.log` 一致，`max_lora_rank=64`）。后续 handoff 需更新。

2. **必须 `DEDICATED=1` 才能避开 GPU0 OOM。** 不加 `DEDICATED` 时 ART 把 Agent trainer 与
   Agent 推理 vLLM 都放 GPU0，推理引擎默认 `gpu_memory_utilization=0.9`（≈42.6GB），
   而 simulator 已占 GPU0 ~13.5GB → 启动即报
   `Free memory on device cuda:0 (33.81/47.37 GiB) ... less than desired (0.9, 42.64 GiB)`。
   设 `DEDICATED=1` 后：trainer + simulator 共用 GPU0（峰值 ~29.5GB），Agent 推理独占 GPU1
   （~46GB），成功跑通。**建议把 `DEDICATED=1` 作为双卡（2× RTX 4090 48G）标准配置。**

---

## 4. 运行期发现的两条日志噪音（均为良性，非错误）

1. **teardown-only `Event loop stopped before Future completed`。**
   根因在 ART 库内部：`art/unsloth/service.py:_async_prepare_inputs` 在已运行的 loop 里用
   `asyncio.run()`（靠 `nest_asyncio` patch）准备 inputs，主进程 loop 收尾时该嵌套 task 还挂着，
   抛出后以 `Task exception was never retrieved` 打印。**发生在 `train_completed` 写出之后**，
   退出码 0，对结果无影响。属第三方库收尾竞态，**不值得专门修**；嫌脏可在我方
   `async_main` 收尾处 `suppress(RuntimeError)`，纯美化。

2. **每 300s 的多线程 traceback dump。** 来自 `minloop_launcher._enable_hang_diagnostics()` 的
   `faulthandler.dump_traceback_later(HANG_DUMP_SECS=300, repeat=True)`，是卡死诊断工具。
   step2 单条 rollout ~95s 偏慢触发了一次。小验证可 `export HANG_DUMP_SECS=0` 关掉；
   **大规模长训练建议保留**（设 600~900），是唯一能定位「卡在哪一行」的手段。

---

## 5. 本次 reward 语义：local-NLI-only（降级版，非正式 reward）

本次 `RewardClients(nli_checker=make_nli())`，**`adjudicator=None`**。因此 disclosure（`r_disclosure`）
只走本地 mDeBERTa-v3-base-mnli-xnli（日志可见其加载），**未调用 DeepSeek adjudicator**，
也无任何 LLM judge / 外部 API。这对「验证 loop + A7 监控」是合理简化，但**不等价于
Phase 5 release gate 的 reward 口径**（见 §6 R1）。

adjudicator 触发逻辑（`hybrid.py`，供 §6 估算并发用）：接了 adjudicator 后，
- **P-02**：基本每条 trajectory 都调（local 命中只算候选，必须 LLM 确认；miss 时 keyword 不中再调）；
- **narrow-P**：local 命中且阈值>0 且非 force-review → 本地接受不调；否则 keyword 不中再调；
- **N1**：suspicious-only，local miss 不调，仅 local hit 调。
  ⇒ 每条 trajectory 实际 ≈ 1~3 次 DeepSeek 调用；premise 为整段可见对话，RL 中缓存命中率低。

---

## 6. 正式 GRPO 之前仍缺失的部分（readiness checklist）

> 以下 4 项是进入正式（更大规模）GRPO 训练前应补齐的工作；R1 为对齐 reward 口径的硬要求，
> R2/R3/R4 为可观测性与性能。

### R1（硬要求）接入 DeepSeek adjudicator + 先做吞吐压测

spec 明确要求正式训练 reward = Phase 5 完整 hybrid 链（local NLI + DeepSeek-v4-flash adjudicator）：
- spec §2 行 140：「NLI 模型 + reward 调用（DeepSeek adjudicator）也在 server 侧跑（reward 计算需要）」；
- spec §4.2 A2 reference rollout 行 205：`compute_reward_from_traj(traj, task, sandbox, nli, adjudicator)`。

当前 `minloop_launcher` 只有 `make_nli()`，**没有 adjudicator 构造路径**。需新增
`make_adjudicator()`（走 `verifier/adjudicator.py`：`deepseek-chat`/temperature=0/json_object/
`enable_thinking=false`，套 `CachedAdjudicator`），由 env 开关，传入 `RewardClients(adjudicator=...)`。

**接入前先做吞吐压测（离线、无 GPU、~1-2h）**，因为正式训练是 `steps×groups×K×~2` 次外部 LLM 调用。
（如何从「不拖慢 GRPO」反推出期望并发与压测指标的完整逻辑链，见 §7 方法论。）
压测脚本（建议落 `phase6/art/bench_adjudicator.py`）：取/造 200~500 段整段对话 premise（覆盖
P-02 / narrow-P / N1），用 `ThreadPoolExecutor(max_workers=C)` 扫并发 `C∈{1,4,8,16}`，
记录每次 latency / tokens / finish_reason / 429 / timeout / empty / JSON 失败。

期望指标（结合任务目标：disclosure 是核心 reward，要保真又不拖垮训练）：
- **延迟预算**：adjudicator 给每条 trajectory 增加的 wall-time < rollout 本身的 10~20%。
  本次 minloop 单条 rollout ~15~95s、单 step gather(K=4) ~1~6min，reward 在 rollout 后算。
  目标在计划并发下 **p95 单调延迟 ≤5s（可接受 ≤10s）**。
- **吞吐 ≥ 每 step 调用速率**：每 step ~(traj 数 × ~2) 次调用须在该 step 的 gather 窗口内打完，
  通常**并发 8~16 足够**；确认 DeepSeek 在该并发不限流（找饱和点）。
- **错误/超时率 < 1%（含重试后）**：建议把 `timeout` 调到 20~30s（别让单条卡满 60s），
  并补 429 指数退避（现 client `max_retries=0`，仅对空响应重试）。
- **成本不是约束**：deepseek-chat 每次 ~1k in + 几百 out token，量级下总成本可忽略；
  真正瓶颈是尾延迟与限流。

### R2 修复 W&B leak 指标 flush 缺口

A7 交付物明文为「leak / loan / format-failure → wandb」。但 `monitor_simulator_leaks_for_rollouts`
在不传 `wandb_run` 时**不像 `log_training_monitoring` 那样回退全局 `wandb.run`**，导致
`simulator/leak_opening_events` 曲线画不出来（只能靠日志没报错反推安全性）。

修复（二选一，~1 行）：
- `train_grpo._log_and_guard_monitoring` 里把 `model._get_wandb_run()` 透传给
  `monitor_simulator_leaks_for_rollouts(... wandb_run=...)`；或
- 在该函数内补上与 `log_training_monitoring` 相同的「`wandb_run is None` 时回退全局 `wandb.run`」。

guard 的强制逻辑不依赖 W&B（已验证），此项纯为安全指标上 dashboard。
W&B 接入方式：ART 在环境有 `WANDB_API_KEY` 时自动 `wandb.init(project=model.project, name=model.name)`，
ART-native 指标自动上报；autodl 可用在线（`WANDB_API_KEY`）或离线（`WANDB_MODE=offline` + 事后
`wandb sync`）。

### R3（新增）NLI 改到 GPU 运行

观察：simulator（GPU0，~13GB）所在卡仍有富余（DEDICATED 下 GPU0 峰值 ~29.5GB / 47GB，~18GB 空闲）。
当前 `make_nli()` 默认 `NLI_DEVICE=cpu`（spec §1「本地 NLI ~1G（可丢 CPU）」）。mDeBERTa-base 仅 ~1GB，
放 GPU 可显著降低 reward 阶段的 NLI 前向延迟（CPU 上 deberta 前向是 reward 的一大块时间）。

落地：正式 run 设 `export NLI_DEVICE=cuda`（默认 cuda:0，即 DEDICATED 下与 trainer+sim 同卡 GPU0，
~1GB 占用可吸收）。需复测确认：① NLI 在 launcher 进程的 CUDA context 下与 trainer/sim 不抢崩；
② reward 数值与 frozen 阈值结果一致（device 不应改变判定，仅改速度）。
若 GPU0 偏紧，可考虑放 GPU1（与 Agent 推理同卡）或保持 CPU。

### R4（新增）reward 路径整体异步化

正式接 adjudicator 后，终局 reward（`compute_reward_from_traj → compute_r_disclosure`）是**同步**的，
且含两处阻塞：① local NLI（torch 前向）② adjudicator（网络）。若在 async rollout 协程里同步调，
会**阻塞 event loop**，把本应并发的 K 条 rollout reward 串行化。

方案对比与结论：
- **`AsyncOpenAI` + `await`**：原生异步、可扩展性最好，但只解决「网络」一处；NLI（torch）仍阻塞，
  要拿全并发得把整条 reward 异步化，改动面大。需给 adjudicator 加 async 路径 + 异步缓存。
- **`await asyncio.to_thread(整段 reward)`**（在 `rollout_spec` 算 reward 处包一层）：**首选**。
  一次性把 NLI + adjudicator 两处阻塞都移出主线程，K 条 rollout reward 在各自线程并发；改动极小。
  注意：① 建固定大小 executor（如 16）当并发上限；② `CachedAdjudicator` 跨线程共享 cache dict 要加锁；
  ③ 外层再套 `asyncio.Semaphore` 尊重 DeepSeek 限流（并发上限与速率上限是两件事）。

**结论**：现阶段（NLI 同步 torch + adjudicator 同步网络）用 `to_thread(整段 reward)` 性价比最高；
将来若 reward 路径整体异步化 / NLI 走远端 HTTP，再切 `AsyncOpenAI` 是更自然的终态。
此项列入正式 GRPO 前 readiness。

---

## 7. 方法论：以「不拖慢 GRPO」为目标，如何预估 LLM-judge 并发与压测指标

> LLM-as-judge 是 GRPO reward 的常见手段（reward 信号来自一个外部/自建 LLM 的判定）。
> 这一节把「judge 并发该开多大、压测要打到什么指标」从拍脑袋变成一条可推导、可测量、
> 可证伪的逻辑链，结合本项目实际数字给出结论。核心三件事：**Little's Law + GRPO 的
> barrier 结构 + agentic rollout 主导 wall-time**。

### 7.1 先把目标量化对：真正要省的是「GPU 空转」，不是「judge 快不快」

GRPO 一个 training step 的结构是：

```
rollout（policy 多轮生成，吃 inference GPU）
  → reward（其中部分/全部需要 LLM judge 调用）
  → backward（梯度更新，吃 trainer GPU）
```

judge 调用本身在哪台机器、多少钱都不是第一目标。**第一目标是：别让昂贵的 trainer/inference
GPU 因为等 judge 结果而空转。** 所以效率指标应写成：

> 目标：因 judge 引入的 **GPU 空转时间 / step 总时间 < ε**，ε 取 10~20%。

等价地，judge 给每个 step 增加的 wall-time 占 `T_rollout + T_train` 的比例 < ε。这把「judge 性能」
翻译成了「训练吞吐损失」，是面试里能讲清楚的那一层。

### 7.2 第一步：估算每个 step 的 judge 调用量 J

```
N_traj = G × K                      # 每 step 的 trajectory 数（groups_per_step × group_size）
J      = N_traj × c × (1 − f_cache) # 每 step 的 judge 调用数
```

- `c` = 每条 trajectory 期望触发的 judge 调用数。由 §5 的触发逻辑给出：本项目 P-02 ~1 +
  narrow-P misses + N1 hits ⇒ **c ≈ 1~3**。
- `f_cache` = 缓存命中率。RL 里每条 rollout 对话都不同 ⇒ **保守取 0**。

本项目代入：
- minloop（G=1, K=4）：N_traj=4 ⇒ **J ≈ 8 calls/step**。
- 设想的较大 run（G=8, K=8）：N_traj=64 ⇒ **J ≈ 128 calls/step**。

### 7.3 第二步：找到「藏」judge 延迟的时间窗口 T_window

关键洞察:judge 调用**不需要立刻返回**,只需要在 backward 这个 **barrier** 之前到齐
(GRPO 要用一个 group 内所有 reward 算 advantage + dynamic filter,所以是**整批 barrier**)。
所以可用来吸收 judge 延迟的窗口,取决于调度方式:

- **同步串行(最差)**:rollout 全跑完 → 再逐条算 reward → 再 train。judge 时间是叠加在
  `T_rollout + T_train` 之上的纯额外开销。**这正是 R4 要消灭的形态。**
- **异步重叠(理想,靠 R4)**:某条 trajectory 一 rollout 完就立刻起它的 reward/judge,与其他
  仍在 rollout 的 trajectory **重叠**。此时可隐藏窗口 ≈ `T_rollout`(rollout 阶段的墙钟时间)。

本项目实测(minloop,MAX_TURNS=8 / AGENT_MAX_TOKENS=1024):
- 单条 rollout ~15~95s(多轮 agent 生成);
- gather(K=4)整批墙钟 ~60~360s。

⇒ 取 **T_window ≈ T_rollout ≈ 60~360s/step**(较大 run rollout 更久,窗口只会更大)。

### 7.4 第三步：用 Little's Law 推出所需并发 C

要在窗口 `T_window` 内把 `J` 个调用打完，所需的稳定调用速率 `λ = J / T_window`。
由 Little's Law（在制请求数 = 到达率 × 单请求服务时间）：

```
C_required = λ × L_mean = (J × L_mean) / T_window
```

其中 `L_mean` = judge 单调用平均延迟。代入本项目（DeepSeek `deepseek-chat`，假设 L_mean≈3s）：

| 场景 | J | T_window | L_mean | C_required |
|---|---|---|---|---|
| minloop K=4（最差窄窗 60s） | 8 | 60s | 3s | **0.4** → C=1 足够 |
| 较大 run N_traj=64（窗 300s） | 128 | 300s | 3s | **1.3** → C=2~4 |
| 较大 run + 悲观尾延迟 | 128 | 180s | 10s(p95) | **7.1** → C=8~16 |

**这条链路解释了为什么"并发 8~16"是合理上限,而不是凭感觉**:即使按 p95 尾延迟、窄窗口算,
C 也就到个位数到十几。**根因是 agentic RL 里 rollout(几十秒/条多轮生成)远慢于 judge
(几秒/次),judge 有非常宽裕的窗口可藏**——只要它被异步重叠且尾部被截断。

### 7.5 第四步：barrier 决定「要管尾延迟,不能只看均值」

step 不能在所有 trainable group 的 reward 到齐前 backward,所以 step 时间被**关键路径上最慢的
那次 judge 调用**卡住,而非均值。两个推论:

1. 并发按 §7.4 的均值吞吐供给(Little's Law),但**额外为尾延迟留余量**(用 p95/p99 而非 mean 复算一遍 C)。
2. **必须给单次调用设超时 + fallback**:`timeout` 取「明显小于 T_window」(如 20~30s),超时后
   回退到 local-NLI 判定或安全默认值,**让一次卡死的调用不阻塞整个 step 的 barrier**。
   (现 `OpenAIAdjudicator` `timeout=60s`、`max_retries=0` 且只对空响应重试,需补 429 退避 + 调低 timeout。)

### 7.6 第五步：用 API 饱和点给 C 设上限(压测的核心产出)

`C_required` 只是「需求侧」。还要量「供给侧」上限 `C_saturation`：并发加大到某点后，provider 端排队
导致 `L_p95` 暴涨 / 触发 429。**可用并发 = min(满足 budget 的 C, C_saturation)。** 压测的并发扫描
（`C∈{1,4,8,16,...}`）就是为了画出 `L_p95(C)` 和 `throughput(C)` 两条曲线，定位 `C_saturation`
与「延迟还在预算内」的最大 C。

判据(把 §6 R1 的指标接到这套逻辑上):
- **延迟预算**:在选定 C 下 `L_p95 ≤ 5s`(可接受 ≤10s),使 §7.1 的 ε<10~20% 成立。
- **吞吐**:选定 C 下 sustained throughput(calls/min)≥ `J / T_window × 60`。
- **错误/超时率 < 1%(含退避重试后)**,且 timeout < T_window。
- **tokens / 成本**:确认成本可忽略(deepseek-chat 每次 ~1k in + 几百 out,量级下可忽略),
  即确认「瓶颈是延迟与限流,不是钱」。

### 7.7 第六步：如果 C_required > C_saturation,有哪些杠杆（按性价比）

1. **降 c(每条调用数)**:把 P-02 + narrow-P + N1 合并成**单次 judge 调用**(一个 prompt 让它一次性
   返回多个 slot 判定),`c: 1~3 → 1`。这是最大的杠杆,直接砍 J。
2. **异步重叠(R4)**:没有它,T_window 退化为 0(纯叠加),再大并发也救不了。是前提而非优化。
3. **自建 judge 上备用 GPU**(呼应 R3 的显存富余观察):simulator 那张卡还有 ~18GB 空闲,可用 vLLM
   起一个小 judge 模型本地服务。**好处**:消灭网络尾延迟 + API 限流,C 上限由本地吞吐决定、可控;
   **代价**:judge 质量(本地小模型 vs DeepSeek)与显存/调度复杂度的权衡。是「API judge」之外
   值得评估的另一条路。
4. **截断 premise / 限 max_tokens**:缩短输入输出降低 L_mean。
5. **缓存**:RL 中命中率低,但 P-02 prompt 结构相近,可评估部分命中。

### 7.8 一页纸方法论（可复用模板）

```
1. 定目标：judge 引入的 GPU 空转 / step 时间 < ε（10~20%）。
2. 估负载：J = G·K·c·(1−f_cache)         # c 来自 judge 触发分析
3. 找窗口：T_window ≈ T_rollout            # 前提是 reward 异步、与 rollout 重叠
4. 推并发：C_required = J·L_mean / T_window  # Little's Law（均值）
5. 防尾部：用 p95/p99 复算 C；设 timeout < T_window + fallback（barrier 不被单次卡死）
6. 量上限：压测扫 C，定 C_saturation；可用 C = min(预算内 C, C_saturation)
7. 不够则上杠杆：降 c（合并调用）＞异步重叠（前提）＞自建本地 judge ＞截断/缓存
```

**一句话洞察(面试可用)**:在 agentic RL 里,rollout(多轮生成)主导墙钟时间,LLM-judge 只发生在
轨迹末端且有 rollout 这个宽裕窗口可藏,所以 judge 极少是吞吐瓶颈——**真正的坑是三件事:同步阻塞
(把并发串行化)、无界尾延迟(卡住 barrier)、以及规模上的 API 限流。** 把 reward 异步重叠、给单次
调用设超时+fallback、用 Little's Law 配并发并压测验证饱和点,这三招就能让 LLM-judge reward
对 GRPO 训练吞吐「基本免费」。

---

## 8. 后续行动（建议顺序）

1. R1 吞吐压测 → 通过后接 adjudicator（对齐 Phase 5 reward 口径）。
2. R4 reward 路径 `to_thread` 异步化（与 R1 一起，避免 adjudicator 阻塞 loop）。
3. R3 `NLI_DEVICE=cuda` 复测（数值一致 + 不抢崩 + 提速）。
4. R2 leak→wandb flush 修复（安全指标上 dashboard）。
5. 固化 `DEDICATED=1` + 正确 `SIM_LORA` 路径为标准启动配置；更新 handoff。
6. 全部就绪后再起更大规模 GRPO（更多 steps / groups / task_type）。
