# Handoff: Phase 6 adjudicator 吞吐压测（B4）——「贴近真实」的正确实验设计

> 创建时间: 2026-06-21
> 执行状态: **设计已定稿，压测未跑**（结论待补，见 `docs/experiment-notes/018-phase6-adjudicator-throughput-bench-design.md`）
> 本机工作目录: `/Users/sunxichen/Projects/agentic-gov`（Mac M1，无 CUDA；压测纯网络，可本机跑）
> 分支: `sunxichen/phase6-rl-exp`
> 模型（已确认）: **`deepseek-v4-flash`**（不是 `deepseek-chat`；后者只是 `adjudicator.py` 的兜底默认）
> 交接对象: 接手「重做 adjudicator 吞吐压测、把结论回填 note 018」的 coding/ops agent

---

## 0. 这份 handoff 的定位

handoff-phase6-grpo-fullrun-readiness（§2 B4）+ note 016 §7 已给出压测**方法论**；
note 017 已经跑过**第一版 probe**（`phase6/art/bench_adjudicator.py` 已存在）。但那一版在
「贴近真实」上有系统性偏乐观的硬伤。**本 handoff 只做一件事**：把这个压测重做成
**能代表 GRPO 正式全量真实负载**的实验，定 owner、定指标、定验收，跑完把结论回填 note 018。

不复述已写清的内容，按路径引用：
- 方法论框架（Little's Law / `C_saturation` / p95 预算 / ε<10~20%）：`docs/experiment-notes/016-...md` §7。
- 第一版 probe 命令与结果表：`docs/experiment-notes/017-...md`「Adjudicator throughput probe」。
- 接入位置：`phase6/art/minloop_launcher.py::make_adjudicator`（B1）、`phase6/art/rollout.py`（B2 `to_thread`）、
  `src/agentic_gov/verifier/adjudicator.py`、`src/agentic_gov/reward/cache.py`、
  prompt 构造 `src/agentic_gov/verifier/hybrid.py::build_{p02,narrow_p,n1}_adjudicator_request`。

---

## 1. 必守硬约束

- 🔒 API key（`OPENAI_API_KEY` 等）只走 env / 本地 `.env`，**绝不进代码/handoff/commit/日志**。
  bench 已用 `load_env_file` + `os.environ.setdefault`，输出不打印 key——保持。
- ✅ 压测必须用**正式训练同一模型同一 endpoint**：`AGENTIC_GOV_ADJUDICATOR_MODEL=deepseek-v4-flash`。
  别拿 `deepseek-chat` 的数外推（缓存计费/TTFT/限流都可能不同）。
- ✅ 压测应在**接近正式训练的时段**跑（API 负载随时段波动），别只取凌晨低峰漂亮数。
- ⚠️ 不动 reward 判定逻辑、不动 hybrid 触发口径；bench 只读 prompt 构造器、只发请求。

---

## 2. 为什么 note 017 的 probe 偏乐观（5 个真实性硬伤）

1. **prompt-cache 污染（最严重）**：bench 只用 5 段 premise × 3 builder = 15 个**整条 prompt** 循环。
   整条重复会连**唯一的对话尾部**也被缓存假命中 → 延迟虚低、吞吐虚高。真实里对话尾部每条 rollout 唯一。
   （但前缀确实可缓存，见 §3——这是要**正确建模**而非简单清零的点。）
2. **premise 太短**：真实 premise 是整段多轮对话（`MAX_SEQ_LENGTH=8192`、`MAX_TURNS=8`），
   输入 token 量远大于那 5 行片段。输入长度直接驱动 prefill/TTFT/`L_mean`。
3. **触发分布不真实**：bench 按 P-02/narrow-P/N1 均匀 1/3 循环；真实 `c≈1~3` 由 hybrid 触发逻辑给出
   （多数 P-02，narrow-P miss 与 N1 hit 才升级），分布不均，且 premise 内容与触发类型应当匹配。
4. **样本小、无方差控制、模型漂移**：24/96 条、单次跑；note 017 自己撞到一次 C=4 出现 1.04% JSON 失败、
   重跑又好——典型样本小+无重复导致不可复现。且实跑模型已是 `deepseek-v4-flash`，与 spec 写的 `chat` 不一致。
5. **只有闭环、没有突发**：`ThreadPoolExecutor(max_workers=C)` 一次性 submit 全部请求 = **闭环固定并发**，
   只能测供给侧饱和点；测不出「一个 step 的 J 个调用能否在 `T_window` 内打完、尾延迟会不会卡 barrier」。

---

## 3. KV / prompt 缓存：必须建模的真实有利条件（不能取 f_cache=0）

**结论先行**：GRPO 一个 group = 同一 task 的 K 条 rollout，它们的 adjudicator prompt **共享一个很大的前缀**，
这是真实且可观的缓存红利，必须**建模 + 实测**，不能像 note 016 §7.2 那样直接取 `f_cache≈0`。

**结构证据**（`hybrid.py::build_p02_adjudicator_request`，narrow-P/N1 同构）：
```
messages[0] = _P02_SYSTEM_PROMPT            # 固定，整个 run 每次 P-02 调用一字不差
messages[1] = [固定指令模板 + JSON schema]   # 固定
            + f"Dialogue:\n{premise}\n"     # premise(对话) 追加在最末尾
```
按 token 序列分两段（前缀可缓存、后缀不可）：
```
[ system + 固定指令模板 ]            +   [ 对话开场(组内共享) ... 对话尾部(每条 rollout 唯一) ]
   ↑ 全局永久共享，几乎每次命中            ↑ 组内共享(K 条同 task)        ↑ 唯一，不可缓存
```

**为什么这里比一般场景更值钱**：adjudicator 输出极短（P-02 就 `{"final_hit":..., "reason_code":...}`，几十 token），
所以单次调用是 **prefill-bound 而非 decode-bound**——`L_mean` 主要花在吃输入上。而 prompt 缓存省的正是 prefill，
所以它能同时压**延迟**和**输入成本**，是个比通常更明显的顺风，会把 §7.4 复算出来的 `C_required` 拉低（好消息）。

**两个不能想当然的微妙点**（决定「能省多少」）：
1. **全局模板命中（稳赚，与并发无关）** vs **组内开场命中（与高并发冲突）**：
   - `system+指令模板`跨 step 永久共享，从第二次调用起几乎必中，**不依赖并发**。
   - `对话开场`组内共享，但若一个 group 的 K 条**同时**发出，它们都在第一条把开场写进缓存前发起 → 这部分全 miss。
     要吃组内开场缓存得「先发 1 条、命中后再发剩下 K−1」，**会串行化、拖长 makespan**（而 makespan 正是 barrier 关心的）。
     → 组内开场缓存是**可选杠杆，多半不值得为它牺牲并发**；真正稳的是全局模板那段。
2. **省的是 prefill 不是 decode**：premise 很长、发散点越早可缓存开场越短，
   真实 `f_cache ≈ (模板+共享开场 token)/(模板+整段对话 token)`——**必须实测，不能拍**。

---

## 4. 正确实验设计（覆盖 §2 全部硬伤；这是本 handoff 的核心交付）

总目标（锚定 note 016 §7.1/7.5）：要复现的不是「打满 API」，而是 **GRPO barrier 下一个 step 的突发负载**，
判据是 ε = (judge 额外墙钟 / `T_rollout`) < 10~20%，且尾延迟不卡 barrier。

### Phase 0 —— 构造真实语料（一次性，最关键）
- 从**真实 rollout transcript** 采样，而非手写 premise。跑一个 minloop（A2 reference rollout 已有），
  把实际进入 adjudicator 的 `AdjudicatorRequest`（system+user）落盘。
- **按真实 group 组织**：每个 group = 同一 scenario 的 K 条 rollout（共享开场、尾部发散），
  这样 §3 的前缀/后缀结构（模板永久共享、开场组内共享、尾部唯一）被如实复现，`f_cache` 自然就是真实值。
- 覆盖真实的**输入长度分布**（短/中/8k 上限）与真实的 **P-02 : narrow-P : N1 触发占比**。
- 目标规模：≥ 300~500 条，且至少含若干完整 group（K=4 与 K=8 各若干）。
- **脱敏**：transcript 落盘前确认无 key/PII。

### Phase A —— 供给侧饱和曲线（闭环，复用现有脚本，跑硬）
- 真实语料；`C ∈ {1,2,4,8,16,32}`；每档 **≥200 条 + warmup 丢弃前若干条 + 重复 2~3 次**取分布。
- 画两条曲线定位 `C_saturation`（p95 拐头暴涨或出现 429 的点）：`throughput(C)` 与 `L_p95(C)/L_p99(C)`。
- 每档分别记录：p50/p95/**p99**/max、`finish_reason`、空响应率、JSON/required-key 失败率、429/timeout 率、
  `completion_tokens` 分布、以及 **`prompt_cache_hit_tokens`/`prompt_cache_miss_tokens`**（实测 `f_cache`）。

### Phase B —— 突发回放（开环，新增，决定 go/no-go）
- 模拟一个 step：取 `J = G×K×c×(1−f_cache_measured)` 个真实请求（按 spec 目标 G=8,K=8 → J≈128；
  并跑 minloop J≈8 做对照）。
- **开环投递**：t=0 把这 J 个请求按 rollout 完成时刻分布（近似突发，或按实测完成时刻打点）丢进
  一个受 `ADJUDICATOR_MAX_CONCURRENCY=C` 限制的 **semaphore（与生产同一限流）**。
- 度量 **makespan**（最后一条返回时刻）与 `judge_extra = max(0, makespan − T_overlap)`，对照：
  - makespan ≤ `T_window`（60~360s/step，note 016 §7.3）；
  - `judge_extra / T_rollout` < 10~20%（ε 预算）；
  - 单条 `timeout` < `T_window`，且**超时回退到 local-NLI 的 fallback 路径真的被触发且不阻塞 barrier**。
- **按 group 投递**：第一条暖该 group 开场；主路径以并发投递测 makespan，「先 1 后多」只作对照杠杆评估。

### Phase A′ —— 缓存冷/热对照（量化 §3 的杠杆值不值得）
- 同一 group 两种发法：(a) K 条并发（模板热、开场冷）；(b) 先 1 后 K−1（开场热）。
- 比较两者的 `prompt_cache_hit_tokens`、prefill 延迟、makespan，判断「开场预热」串行杠杆是否值得。
- 顺带为 note 016 §7.7 的**自建 vLLM judge** 选项提供依据（本地 prefix caching 对巨大固定模板同样命中、且可控）。

### 测量卫生（容易漏但影响结论）
- 钉死模型/endpoint，报告写进 model id（`deepseek-v4-flash`）。
- 分离 connect 延迟与 total 延迟（尾延迟常来自建连/排队而非生成）。
- 把「偶发 1% 失败」当**信号**：跑到错误率统计可信（每档几百条×多次），不靠重跑掩盖。
- 成本核账（in/out tokens × 单价 × J × steps），确认瓶颈是延迟/限流而非钱（note 016 §7.6）。

### 决策规则与杠杆
```
C_use = min( C_budget(用实测 p95 + 实测 f_cache 经 Little's Law 复算), C_saturation )
```
并在 Phase B 验证 `C_use` 下 makespan 与 ε 达标。任一不过，按 note 016 §7.7 杠杆顺序：
**先降 c（P-02+narrow-P+N1 合并成单次 judge 调用，最大杠杆）→ 确认异步重叠生效 → 评估本机自建 judge → 截断/缓存**。

---

## 5. 需要落地的 bench 代码改动（`phase6/art/bench_adjudicator.py`）

1. **采集缓存 token**：`run_one`/`BenchResult` 增加 `prompt_cache_hit_tokens`/`prompt_cache_miss_tokens`
   （`OpenAIAdjudicator._usage_payload` 已透出这两字段），summary 输出 `measured_f_cache`。
2. **真实 group 语料加载器**：替掉 5 条硬编码 `PREMISES`，支持从 Phase 0 落盘的 transcript（按 group 组织）读入。
3. **缓存冷/热对照模式**：group 内「并发」vs「先 1 后多」两种发法，分别报缓存命中与 prefill 延迟。
4. **开环突发回放模式（Phase B）**：新增 `--mode burst`，用 `Semaphore(C)`（= `ADJUDICATOR_MAX_CONCURRENCY`）
   投递一个 step 的 J 个请求，输出 makespan、`judge_extra`、ε，并演示 timeout→fallback。
5. **统计强化**：percentiles 补 **p99**；每档 `--repeats` 多次取分布；warmup 丢弃；记录 `finish_reason`/错误分类（已部分有）。
6. **参数透出**：`--groups`、`--k`、`--corpus <path>`、`--mode {sweep,burst,cache-ab}`、`--repeats`、`--warmup`。

> 现有脚本保留 Phase A 的 `C` 扫描骨架（`run_benchmark`/`summarize`/`percentile`）可复用，主要是**加真实语料 + Phase B + 缓存度量**。

---

## 6. 验收（client 侧每次改完跑）

```bash
uv run ruff check .
uv run mypy
uv run pytest tests/phase6 -q
```
- 新增本机夹具测：corpus 加载器解析、`measured_f_cache` 计算、burst 模式的 makespan/ε 计算（可用假 adjudicator 注入固定延迟，不打真网络）、缓存 token 字段提取。
- **压测产出**（回填 note 018）：Phase A 饱和曲线表 + `C_saturation`、Phase A′ 冷/热对照、Phase B 的 makespan/ε 表、
  实测 `f_cache`、选定 `C_use` 与验收结论；全程无 key 泄漏。

---

## 7. Suggested Skills

- **`diagnose`**：Phase A 尾延迟拐点、Phase B makespan 异常、429/timeout 归因，进诊断循环最快。
- **`tdd`**：corpus 加载器、`measured_f_cache`、burst makespan/ε 都有明确 I/O，先 red 后绿最稳（用假 adjudicator 注延迟）。
- **`worker`**：Phase 0 语料采集、多个新增夹具测、Phase A/A′/B 多档跑可并行委派。

---

## 8. 分支状态

`sunxichen/phase6-rl-exp`，未 push、无 upstream。动远端需用户明确许可。文件同步由用户手动完成。

本 handoff 到此结束。