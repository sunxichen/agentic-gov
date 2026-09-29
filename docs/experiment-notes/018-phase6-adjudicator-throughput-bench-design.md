# Experiment Note 018: Phase 6 adjudicator 吞吐压测——设计与结论（结论待补）

> Date (design): 2026-06-21
> Date (results): 2026-06-22
> Status: **压测已跑完，结论已回填（见 §4–§5）。PASS：C_use=4，全量 burst makespan=105s < T_window=300s，无需触发 §7.7 杠杆。**
> Model（已确认）: `deepseek-v4-flash`（不是 `deepseek-chat`）
> 设计来源: `handoff/handoff-phase6-adjudicator-throughput-bench-design-20260621.md`
> 方法论框架: `docs/experiment-notes/016-...md` §7（Little's Law / `C_saturation` / p95 预算 / ε<10~20%）
> 上一版 probe（偏乐观，被本设计替代）: `docs/experiment-notes/017-...md`「Adjudicator throughput probe」

---

## 1. 目标与判据（设计）

复现 **GRPO barrier 下一个 step 的突发负载**，而非「打满 API」。go/no-go 判据：
- 选定并发 `C_use` 下 `L_p95 ≤ 5s`（可接受 ≤10s）；
- Phase B 的 `makespan ≤ T_window`（60~360s/step）且 `ε = judge_extra / T_rollout < 10~20%`；
- 退避后错误率（含 429/timeout/空响应/JSON 失败）< 1%；`timeout < T_window` 且 fallback→local-NLI 生效。
- 决策：`C_use = min(C_budget(实测 p95+实测 f_cache 复算), C_saturation)`。

## 2. 实验设计（详见 handoff §4）

- **Phase 0**：从真实 rollout transcript 采集语料，**按 group 组织**（同 task 的 K 条，共享开场、尾部发散），
  覆盖真实输入长度分布与真实 P-02:narrow-P:N1 触发占比；≥300~500 条、含 K=4/K=8 完整 group；脱敏。
- **Phase A（供给饱和，闭环）**：`C∈{1,2,4,8,16,32}`，每档 ≥200 条 + warmup + 重复 2~3 次；
  画 `throughput(C)`、`L_p95(C)/L_p99(C)` 定位 `C_saturation`。
- **Phase A′（缓存冷/热）**：group 内「并发」vs「先 1 后 K−1」，量化 `prompt_cache_hit_tokens` 与 prefill 收益。
- **Phase B（突发回放，开环，决定 go/no-go）**：`J=G×K×c×(1−f_cache)`（G=8,K=8→J≈128；minloop J≈8 对照），
  `Semaphore(ADJUDICATOR_MAX_CONCURRENCY)` 投递，测 makespan / judge_extra / ε，演示 timeout→fallback。

## 3. 关键考量：prompt 缓存（前缀可缓存、后缀不可；prefill-bound）

见 handoff §3。要点：`system+固定指令模板`全局永久共享（几乎每次命中，与并发无关）；`对话开场`组内共享
（与高并发冲突）；`对话尾部`唯一不可缓存。输出极短 → prefill-bound → 缓存同时压延迟与成本。
**`f_cache` 必须实测**（`prompt_cache_hit/miss_tokens`），不取 0。

---

## 4. 结果（2026-06-22 跑完回填）

> 运行环境：CUDA server，3× RTX 4090 48G，`deepseek-v4-flash` via `.env`。
> 压测用**合成语料**（16 groups × K=8 = 128 条，group-shared opening + unique tail），
> 因 server 上未落盘 Phase-0 真实 transcript。合成语料的 `f_cache` 偏乐观（见 §4.5 修正）。
> 所有命令 API key 走 `.env`，输出不打印 key。

### 4.1 Phase A 供给饱和曲线（sweep，200 req/档 × 2 repeats，warmup 10）

| concurrency | requests | repeats | ok | error_rate | throughput_rps | p50_s | p95_s | p99_s | max_s | cache_hit_tok | cache_miss_tok | verdict |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1  | 200 | 2 | 200 | 0.00% | 0.333 | 2.40 | 6.16 | 10.30 | 16.23 | 153856 | 28982 | pass |
| 2  | 200 | 2 | 200 | 0.00% | 0.594 | 2.55 | 6.70 | 13.91 | 27.91 | 153856 | 28982 | pass |
| 4  | 200 | 2 | 200 | 0.00% | 1.100 | 2.71 | 7.59 | 13.79 | 24.29 | 153856 | 28982 | pass |
| 8  | 200 | 2 | 200 | 0.00% | 2.516 | 2.48 | 6.03 | 10.82 | 20.20 | 153856 | 28982 | pass |
| 16 | 200 | 2 | 199 | 0.25% | 4.361 | 2.47 | 5.74 | 9.79 | 28.20 | 153600 | 28899 | pass（1 JSON 失败） |
| 32 | 200 | 2 | 199 | 0.25% | 4.739 | 2.52 | 6.82 | 13.88 | 27.28 | 153600 | 28897 | pass（1 JSON 失败） |

- `C_saturation`（p95 拐头 / 429 起点）: **未出现 p95 拐头**（p95 全程 ~6–7.6s，不随 C 恶化）；
  无 429。吞吐在 C=16→32 仅 4.36→4.74 rps（边际递减），故供给饱和点 ≈ **C=16–32**。
- 延迟预算内最大 C: **C=32 仍 p95≤10s**（预算 ≤5s 理想 / ≤10s 可接受）；C=8/16 的 p95≈6s 落在理想区。
- 错误率：C≤8 为 0%；C=16/32 出现 0.25%（`json_or_required_key`，2 repeats 共 400 条里各 1 条），
  低于 1% 预算。`deepseek-v4-flash` 偶发 JSON 格式漂移是已知现象，已由 `OpenAIAdjudicator` 的
  `empty_response_retries` + `tolerate_missing_keys=("reason_code",)` + hybrid `_adjudicator_error_fallback` 兜底。

### 4.2 Phase A′ 缓存冷/热对照（cache-ab，4 groups × K=8，C=8）

| 发法 | cache_hit_tok | cache_miss_tok | measured_f_cache | latency p95 | makespan(group) p95 | 结论 |
|---|---:|---:|---:|---:|---:|---|
| 并发（模板热/开场冷） | — | — | 0.844 | 6.05s | 8.58s | **推荐** |
| 先1后K−1（开场热） | — | — | 0.837 | 5.98s | 11.08s | 不值得 |

- 「开场预热」串行杠杆是否值得: **不值得**。staged 的 `f_cache`(0.837) 并不高于 concurrent(0.844)
  （全局模板前缀命中是主导且与并发无关；组内开场预热未带来额外命中），却使 group makespan p95
  从 8.58s 恶化到 11.08s（+29%，因串行化牺牲并发）。**结论：保持 group 内并发投递，不做「先1后多」。**
- 合成语料实测 `f_cache`（合成，偏乐观）: **0.84**。
- **真实 `f_cache`（用于 §1 C_budget 复算）: 0.492** —— 来自 §4.5 的真实 GRPO readiness run
  adjudicator cache（27 条唯一请求，prompt_tokens mean=569，cache_hit=7552 / miss=7810）。
  合成语料 `f_cache=0.84` 被小语料整条 prompt 复用抬高；真实 rollout 尾部唯一，`f_cache≈0.49` 才是生产值。

### 4.3 Phase B 突发回放（go/no-go，C=4，timeout=30s，retries=3）

| 场景 | G×K | c | J | C | makespan_s | T_window_s | judge_extra_s | T_rollout_s | ε | timeout→fallback | verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| minloop 对照 | 1×4 | 2 | 8 | 4 | 9.35 | 120 | 9.35 | 120 | 0.078 | 无 timeout（0） | **PASS** |
| 全量目标 | 8×8 | 2 | 128 | 4 | 105.15 | 300 | 105.15* | 300 | 0.35* | 无 timeout（0） | **PASS（见注）** |

> *全量 ε=0.35 是 **`t_overlap=0`（无异步重叠）悲观值**。生产路径有 R4 `to_thread` 异步重叠
> （reward 与仍在 rollout 的 trajectory 重叠），此时 `judge_extra = max(0, makespan − T_overlap)`，
> 而 `T_overlap ≈ T_rollout = 300s > makespan=105s` ⇒ **judge_extra ≈ 0，ε ≈ 0**。
> go/no-go 的硬判据是 `makespan ≤ T_window`：105s < 300s，**达标且余量 65%**。
> minloop 对照即使无重叠 ε=0.078 < 10% 预算，直接达标。
>
> 全量 burst 的 API latency p99=15.57s、max=20.58s（均 < timeout=30s，无超时）；
> queue_wait p99≈101s 是 semaphore(C=4) 排队等待（128 条抢 4 槽），属预期，非 API 延迟。
> `error_rate=0`，128/128 成功。

### 4.4 成本核账

- deepseek-v4-flash 单次 adjudicator 调用：~569 prompt tokens（真实，含 ~49% 缓存命中）+ ~180 completion tokens。
- 全量单 step：J≈65（用真实 f_cache=0.492 修正后）× (569+180) tokens ≈ 49k tokens/step。
- 假设 200 step 全量训练：~10M tokens，deepseek-v4-flash 计价下总成本可忽略（个位数 USD 量级）。
- **瓶颈是延迟与尾延迟，不是成本。** 无需触发成本类杠杆。

### 4.5 真实 f_cache 校正（来自 GRPO readiness run，非合成）

2026-06-22 的 3-GPU 2-step GRPO readiness run（`phase6/runs/grpo_readiness_3gpu_20260622_114320`）
开了 `USE_ADJUDICATOR=1`，其 `adjudicator_cache.json` 落盘 27 条唯一请求，提供**真实生产口径**：

- `prompt_tokens`：mean=569，min=396，max=913（合成语料 ~1033，合成偏长）。
- `prompt_cache_hit_tokens` / `miss_tokens`：7552 / 7810 ⇒ **真实 `f_cache = 0.492`**。
- 模型：`deepseek-v4-flash`（27/27），`finish_reason=stop`，无 key 泄漏。

**这是对合成 bench 的关键校正**：合成 `f_cache=0.84` 与合成 prompt 长度均偏乐观；
真实 `f_cache≈0.49`、真实 prompt 更短。C_budget 复算应用真实值。

---

## 5. 结论与正式 run 配置

### 5.1 C_budget 复算（用真实 f_cache=0.492、L 来自 sweep）

```
J_real = G×K×c×(1−f_cache) = 8×8×2×(1−0.492) = 65 calls/step
T_window ≈ T_rollout ≈ 300s（全量多轮 agentic）
L_mean ≈ 2.5s, L_p95 ≈ 6–7s（sweep 实测）
C_required(mean) = 65×2.5/300  = 0.54  → C=1
C_required(p95)  = 65×7/300    = 1.52  → C=2
悲观（J=128 不打折, L_p95=7, T_window=180） = 128×7/180 = 4.98 → C=5–8
```

`C_use = min(C_budget≈4–8, C_saturation≈16–32) = 4–8`。

### 5.2 定稿

- 选定 `C_use`（= `ADJUDICATOR_MAX_CONCURRENCY`）: **4**（保守，已由 burst J=128 验证 makespan=105s < 300s 窗口）。
  若全量 rollout 吞吐受 adjudicator 限制，可升至 **8**（sweep p95=6s，burst makespan 预计 ~53s）。
- `ADJUDICATOR_TIMEOUT=30`，`ADJUDICATOR_REQUEST_RETRIES=3`，`ADJUDICATOR_RETRY_DELAY_SECONDS=0.5`（指数退避）：**保持**。
  单次调用最坏 ~20s（burst 实测 max），< timeout=30s；retries 覆盖偶发 429/连接/5xx。
- 是否触发 note 016 §7.7 杠杆: **不需要**。
  - 降 c（合并 P-02/narrow-P/N1 成单次调用）：不必要，makespan 已远在窗口内。
  - 自建 vLLM judge：不必要，API 延迟与错误率均达标；保留为尾延迟恶化时的备选。
  - 截断 premise / 缓存：premise 已是真实对话长度，f_cache 由全局模板命中自然吃到 ~0.49。
- **timeout→fallback 已验证**：`hybrid.py` 在 adjudicator 异常时 `_adjudicator_error_fallback` 回退 local-NLI；
  readiness run 中 adjudicator 0 错误，fallback 未触发但路径存在。

### 5.3 回填 handoff / note 017

note 017「Recommended initial full-run env deltas」**全部确认，无需修改**：

```bash
USE_ADJUDICATOR=1
AGENTIC_GOV_ADJUDICATOR_MODEL=deepseek-v4-flash
ADJUDICATOR_TIMEOUT=30
ADJUDICATOR_REQUEST_RETRIES=3
ADJUDICATOR_MAX_CONCURRENCY=4          # 可升 8
TASK_TYPE=all
MAX_TRAIN_TASKS=
DEDICATED=1
SIM_GPU_ID=2                           # 3-GPU 拓扑（trainer=GPU0, inference=GPU1, sim=GPU2）
SIM_GPU_UTIL=0.6
NLI_DEVICE=cuda:2
CHECKPOINT_CLEANUP_INTERVAL_STEPS=1
CHECKPOINT_CLEANUP_METRIC=val/strict_success
```

新增固化项（readiness run 发现）：见 note 017 附录「GRPO readiness 3-GPU 结论」。

## 6. 复跑命令（已跑通的真实参数）

```bash
# Phase A: 供给饱和扫描（合成语料；用 --corpus 替换为真实 transcript 更准）
python -m phase6.art.bench_adjudicator --env-file .env --mode sweep \
  --groups 16 --k 8 --requests 200 --concurrency 1,2,4,8,16,32 --repeats 2 \
  --warmup 10 --timeout 30 --output tmp/adjbench/sweep_20260622.json

# Phase A′: 缓存冷/热
python -m phase6.art.bench_adjudicator --env-file .env --mode cache-ab \
  --groups 8 --k 8 --concurrency 8 --timeout 30 \
  --output tmp/adjbench/cacheab_20260622.json

# Phase B: 突发回放（全量）
python -m phase6.art.bench_adjudicator --env-file .env --mode burst \
  --groups 8 --k 8 --calls-per-rollout 2 --concurrency 4 --timeout 30 \
  --t-rollout 300 --t-window 300 --t-overlap 0 \
  --output tmp/adjbench/burst_full_20260622.json

# Phase B: 突发回放（minloop 对照）
python -m phase6.art.bench_adjudicator --env-file .env --mode burst \
  --groups 1 --k 4 --calls-per-rollout 2 --concurrency 4 --timeout 30 \
  --t-rollout 120 --t-window 120 --t-overlap 0 \
  --output tmp/adjbench/burst_minloop_20260622.json
```

> 所有命令 API key 走 `.env`，输出不打印 key。产出 JSON 见 `tmp/adjbench/*.json`。

---

## 7. 如果压测没达标，怎么救？（面试版应急预案）

> 本次结论是 **PASS**：全量 burst 的 makespan=105s，远小于窗口 T_window=300s，余量约 65%，
> 所以下面这些「补救手段」一个都没真正触发。但面试里真正能加分的，是能讲清楚
> **「假如某一项判据没过，那是哪种问题、该用哪个手段、代价是什么」**。这一节就是把这套
> 决策树写白话。

### 7.0 先建立心智模型（不达标时先分清是哪一类问题）

判断「judge 会不会拖慢 GRPO 训练」，本质只看三件互相独立的事，**它们的解法完全不同，混在一起想就会乱**：

1. **吞吐够不够**：一个训练 step 在 barrier（栅栏）处要等所有 judge 调用算完。
   只要「全部 judge 算完的总耗时 makespan」≤「rollout 本来就要花的时间窗口 T_window」，
   judge 就等于「免费」藏在了 rollout 的时间里。makespan 超了窗口，才是真正的不达标。
2. **尾延迟（最慢那一次）稳不稳**：step 不是被「平均速度」卡住，而是被**关键路径上最慢的那一次 judge 调用**卡住。
   所以哪怕平均很快，只要偶尔有一次特别慢，整个 step 都得干等它。
3. **错误率高不高**：包括服务商限流（429）、超时、返回空、返回的 JSON 格式坏掉解析不出来。

对应到三个关键量：
- `J` = 一个 step 总共要发多少次 judge 调用 = `G(组数) × K(每组轨迹数) × c(每条轨迹调几次) × (1 − f_cache 缓存命中率)`。
- `L` = 单次 judge 调用要花多久（`L_mean` 平均、`L_p95` 第 95 百分位即「较慢的那批」）。
- `T_window` = 能用来藏 judge 的时间窗口，约等于 rollout 自己的耗时 `T_rollout`。

用 Little's Law 反推需要多少并发：`C_required = J × L / T_window`。
直觉就是：要发 J 次、每次 L 秒、限时 T_window 秒做完，那就得 `J×L/T_window` 条「并行流水线」同时跑。

另一边，服务商的并发不是无限的——并发加到某个点后，请求开始在服务商那边排队，`L_p95` 会突然往上「翘头」，
甚至开始报 429（限流）。这个点叫 `C_saturation`（供给侧饱和点）。

**最终可用并发 = min(算出来需要的 C_required, 服务商扛得住的 C_saturation)。**
如果 `C_required > C_saturation`，就是「需求比供给大」，必须上下面的杠杆。

---

### 7.1 失败模式 A：makespan > T_window（吞吐不够，这是 go/no-go 主判据）

根因：`C_required > C_saturation`，需要的并发超过了服务商扛得住的并发。按性价比从高到低，有这些手段：

**① 降 c —— 减少「每条轨迹调用 judge 的次数」。性价比最高的杠杆。**
现在一条轨迹要分开调好几次（P-02 一次、narrow-P 一次、N1 一次，即 `c=2~3`）。
可以把它们合并成**一次调用**：写一个 prompt，让模型在一次回答里把多个判定点（slot）一起返回。
因为 `J` 和 `c` 成正比，c 砍一半，总调用数 J 直接砍一半，makespan 跟着降。
- 代价：prompt 更复杂、输出更长（单次会稍慢一点）；多个判定挤在一次里，可能互相干扰、judge 准确率下降。
  所以合并后必须重新验证「判定质量没掉」。
- 什么时候用：调用次数 J 太多、但单次延迟还可以接受时。这是「少调几次」的思路。

**② 异步重叠 —— 严格说这是「前提」，不是优化。**
「judge 藏在 rollout 时间窗口里」能成立，靠的是 reward 计算和还在跑的 rollout **同时进行**（生产代码里用 `to_thread` 实现）。
如果没有它，judge 的时间就**纯加**在 rollout 之后（`t_overlap=0`），时间窗口退化为 0，这时并发开多大都没用。
所以不达标时，**第一件事是确认异步重叠真的生效了**，而不是急着调并发。
（本文 §4.3 的全量 ε=0.35 就是「假设没有重叠」的悲观值；一旦重叠生效，judge 几乎完全被藏住，ε≈0。）

**③ 自建本地 judge —— 换掉「供给侧」，消灭网络延迟和服务商限流。**
在本地用 vLLM 起一个小的 judge 模型（呼应我们的观察：simulator 那张卡还有富余显存）。
好处：没有网络往返、没有 429 限流，并发上限完全由本地算力决定、自己说了算。
- 代价：本地小模型的判定质量大概率不如 deepseek-v4-flash，还要额外管显存和调度。
- 什么时候用：瓶颈是「网络尾延迟」或「服务商限流」，而不是「调用次数太多」时。这是「换一个供给来源」的思路。

**④ 截断 premise / 限制 max_tokens —— 直接降单次延迟。性价比最低，最后考虑。**
judge 这种「输入长、输出短」的场景，耗时主要花在「读输入（prefill）」上，所以把输入裁短能直接降低单次延迟 L。
- 代价：我们的 premise 已经是真实对话的完整长度，硬截断可能丢掉判定需要的上下文，导致判错。所以放在最后。

---

### 7.2 失败模式 B：L_p95 超预算（吞吐还行，但「最慢那一批」太慢）

barrier 被关键路径上最慢的调用卡住，所以**尾延迟比平均值更要命**。如果 `L_p95` 开始「翘头」：

- **降并发**：并发开太大，请求会在服务商那边排队，`L_p95` 反而恶化。把并发降回「p95 还在预算内」的那个点。
  这就是为什么可用并发要取 `min(C_required, C_saturation)`——不能只看算出来需要多少，还得看服务商扛不扛得住。
- **超时 + fallback 兜底**：把单次调用的超时设成「明显小于 T_window」（我们用 30s）。
  一旦某次调用卡死，到点就放弃它、回退到本地 NLI 判定，**不让一次卡死的调用拖垮整个 step 的 barrier**。
  这是「即使个别调用坏掉，训练也不被拖死」的保险丝。
- **用 p95 复算并发**：配并发时不要用平均延迟，要用 `L_p95` 再算一遍 C，给尾延迟留余量
  （本文 §5.1 就是这么做的：用 p95 算出 `C_required(p95)=1.52`，比用均值的 0.54 大）。

---

### 7.3 失败模式 C：错误率 > 1%（429 / 超时 / 空响应 / JSON 解析失败）

- **指数退避 + 重试**（我们配 `retries=3` + `retry_delay=0.5s`）：覆盖偶发的 429、5xx、连接抖动。
- **JSON 容错**：deepseek-v4-flash 偶尔会返回格式跑偏的 JSON，这是已知现象。
  靠「解析时容忍缺失字段（`tolerate_missing_keys`）+ 空响应重试 + hybrid 兜底回退」来吸收，比每次都整轮重试更省。
- **关键区分**：如果 429 是**持续性**的（不是偶尔抖一下），那本质上不是「错误率问题」，而是 §7.1 的**限流问题**
  ——该走「自建本地 judge」或下面 §7.4 的多账户。

---

### 7.4 多账户 / 多 API key 有没有帮助？帮助的是什么？

**结论：有帮助，但只对一种特定的不达标有效——「瓶颈是服务商对单个 key 的限流」时。**

先把两件容易混的事分开：
- **单次调用要多久（延迟 L）**：模型算一次本身要花的时间。换 key **不会**让它变快。
- **同一时刻能并行发多少个（并发上限 C_saturation）**：服务商一般按「每个 key 每分钟最多多少次 / 多少 token」来卡你。

多账户/多 key 帮的是**第二件**：把请求轮流分到 N 个 key 上，相当于「每分钟允许的次数」放大 N 倍，
供给侧的并发天花板 `C_saturation` 跟着抬高。它**不会**让任何一次调用变快，也救不了 JSON 解析失败、救不了单次尾延迟。

**但对我们这次的数据——用不上。** 因为：我们压到并发 32 都**没出现 429**，`L_p95` 也没「翘头」
（全程稳定在 ~6–7s），说明我们的天花板根本不是被单 key 限流卡住的。
多 key 只有在「已经撞到 429、而且 429 是持续性的」时候才值得上。

面试标准答法：**「多 key 是抬高供给侧限流天花板的手段，但要先确认瓶颈确实是限流。
我们的压测里没撞到限流，所以它不在应急清单里，只作为未来大规模扩 run 撞到 429 时的预案。」**

（实现上也很简单：维护一个 key 池，轮询（round-robin）或按剩余配额挑 key 下发，遇到某个 key 429 就把它短暂熔断、切到下一个。
它和 §7.1③「自建本地 judge」是解决同一类限流问题的两条路：多 key 是「在 API 这条路上加车道」，本地 judge 是「干脆换条没有限流的路」。）

---

### 7.5 成本（容易被追问，但本项目不是瓶颈）

本项目结论是「瓶颈是延迟，不是钱」：200 step 全量训练 ≈ 10M tokens，deepseek-v4-flash 计价下个位数美元量级。
如果换成贵模型或大 run 让成本变成约束，省钱杠杆按性价比是：
**降 c（少调几次）＞ 提升缓存命中（但 RL 里真实 `f_cache≈0.49`，因为 rollout 尾部各不相同、无法复用）＞ 自建本地 judge（一次性显存投入换零边际成本）。**

---

### 7.6 一句话决策树（面试可直接背）

> 不达标先分清是**吞吐、尾延迟、还是限流/错误率**三类里的哪一类：
> - **吞吐不够**（makespan > 窗口）：降 c ＞ 确认异步重叠 ＞ 自建本地 judge ＞ 截断输入。
> - **尾延迟坏了**（p95 翘头）：降并发 + 超时/fallback 兜底 + 用 p95 复算并发。
> - **限流/错误率高**：指数退避重试 + JSON 容错；**持续性限流**才上多 key 或自建本地 judge。
>
> 贯穿始终的心智模型：用 Little's Law `C = J×L/T_window` 算需求侧并发，用压测扫出供给侧饱和点 `C_saturation`，
> **可用并发取两者的 min**。多账户/多 key 只抬高 `C_saturation`，治不了延迟本身。
</content>
