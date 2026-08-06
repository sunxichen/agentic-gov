# Expert consultation — P5 holdout sizing / NI margin 可达性（2026-08-06）

> 咨询方：orchestrator（Phase 6 Stage P5）
> Expert 配置：GPT-5.6 Sol，high effort，有界评审（只回答 5 个预设问题）
> 触发原因：P5 board 治理红线 8「任何 gate 阈值必须伴随表明其可达到的 realized-precision 计算」——这是该红线第一次被真正执行
> 咨询稿：`/tmp/p5-briefs/expert-consult-power-sizing.md`（送审内容见下 §1 摘要）
> Expert 原文：见 §3（原样保存）
> 结果：owner 2026-08-06 拍板"差异化配额"，acceptance & sizing v2 生效

## 1 送审的证据（orchestrator 独立复算）

数据源：`phase6/artifacts/sr6_c15_rek8_cuda_execution_evidence/c15rek8_0724_102800/classification_report.json`。
158 条候选中 148 条双臂 K=8 完整（`sft_k8.r_complete_one_count` = arm A / SFT ckpt720，`r_complete_one_count` = arm B / C15）。
用 `phase6/data/plan030_archival_retirement_v1/retirement_manifest.jsonl` 的退役清单（全仓共 247 个 task_id）去匹配本面板，命中 **38** 条，剔除后剩 **110** 条（148 − 38 = 110；247 是全仓退役总数，不是本面板内的命中数）。

观测：SD_A = 0.285、SD_B = 0.363、观测 SD_Δ = 0.19–0.26（按分层）。

| 分层（已剔除退役无效任务） | n | 观测 Δ | SD_Δ | between% | h@50（双侧） | −5pp NI 需点估计 ≥ | 下界>0 需点估计 ≥ |
|---|---:|---:|---:|---:|---:|---:|---:|
| 全部有效 | 110 | +6.48pp | 0.221 | 27.8% | 6.13pp | +1.13pp | 6.13pp |
| **mid-band（arm A 落 2–6/8）** | 74 | +7.77pp | 0.258 | 30.8% | **7.16pp** | **+2.16pp** | 7.16pp |
| Escalate | 23 | +20.65pp | 0.158 | 0% | 4.38pp | −0.62pp | 4.38pp |
| FWR | 36 | +5.21pp | 0.201 | 48.7% | 5.58pp | +0.58pp | 5.58pp |
| FWR mid-band | 13 | +12.50pp | 0.319 | 53.7% | 8.83pp | +3.83pp | 8.83pp |
| Finish | 51 | +0.98pp | 0.234 | 24.7% | 6.49pp | +1.49pp | 6.49pp |
| **Finish mid-band** | 38 | **−1.64pp** | 0.252 | 26.6% | **6.98pp** | **+1.98pp** | 6.98pp |

为什么看 mid-band：该历史池 40% 的任务 arm A 是 0/8（饱和零墙，含后来被退役的无效任务），其 SD_Δ 仅 0.079，把整体 SD 压低。而 P5 的 holdout 会被难度校准到 2–6/8（board 自己的 B4 kill point 要求），刻意做成 mid-band 的面板恰好落在二项方差最大的区间。

功效（orchestrator 补算，v1 只算了精度未算功效）：

| 层 | n | NI(−5pp) 功效 @δ=0 | @δ=−1.64pp |
|---|---:|---:|---:|
| Finish cell | 50 | 40.4% | 24.1% |
| Finish cell | 100 | 63.3% | 37.8% |
| Finish cell | 165 | 81.7% | 52.7% |
| Finish 终局层合并 | 400 | 99.0% | 84.7% |

Escalate cell superiority @+9pp：n=50 功效 98.1%。FWR cell @+9pp：SD=0.201 时 n=50 为 88.6%；用悲观 SD=0.319 时需 n≈99。
cell 塌方检出（双侧、10pp 真实下跌）：Finish n=50 → 80.1%，n=75 → 93.0%。

### 送审的三条结论

1. board 的"n≥45–50 → h≈4.6–4.9pp"**不成立**；现实规划值 h ≈ 6–7pp。
2. 因此 −5pp NI 在 n=50 下仍要求 +1~+2pp 点估计——正是前几轮评审判定 −2pp 有的"伪装成非劣的必须提升"缺陷。对 4 个 **Finish** cell 尤其致命（预期近零，历史 −1.64pp）。**最可能让 P5 判失败的不是模型变差，而是四个"预期不变"的格子精度不足——与 P4 同型。**
3. 广度条款（8 个 Escalate/FWR cell 下界>0）在 n=50 下**可达**，所以 D-P5-6 说"广度条款是 binding gate"方向反了；binding 的是 Finish 那侧的 NI 精度。

## 2 Expert 的裁决与我们的处置

| Expert 结论 | 处置 |
|---|---|
| **D-P5-5 不可救**（600 holdout 的算术是错的）；坚持 cell 级 NI 需 n≈165（无聚类）/ 210（DEFF 1.25） | **采纳**。600 作废 |
| NI 用单侧 95%（z=1.645），superiority 用双侧 95%；预注册后混用正当，非便利性选择 | **采纳**（v2 §2） |
| 规划 SD 用 mid-band 0.258，但只能称**规划值**不是无偏估计（arm A 观测量既进筛选条件又进 Δ，存在条件选择效应） | **采纳**。并要求 T2 pilot 用**独立 episode** 重估 SD 与 DEFF |
| **`√2·SD_A` 不是有效上界**：该 bound 需 SD_B ≤ SD_A 等附加条件，而观测 SD_B(0.363) > SD_A(0.285)，board 对它的定性不成立 | **采纳**。作废该公式；治理红线 8 仍要求附可达性计算，但改用估计 SD_Δ + 敏感性区间 |
| 没有 family 字段就不存在"诚实的固定 inflation factor"；最好让 holdout 每 cell 每 family 只取一个任务，把 DEFF 压到 ≈1 | **采纳**。写成硬要求，判定函数断言 `n_families == n_tasks` |
| **seed 配对不能作为主要修法**，sizing 时按 0% 方差收益记账（agentic 评测里轨迹一分叉，顺序 PRNG 消费错位，配对失效）；采纳为评测卫生，实测出稳定正协方差后才可给 sizing credit | **采纳** |
| **不要上 partial pooling 作为硬 gate**（需冻结 likelihood/层级/先验/收缩强度；只有 12 个 cell，模型假设主导结论；收缩会掩盖真实局部塌方；治理复杂度 > 省下的精度） | **采纳** |
| Finish 下界 ≈ −8.6pp 的算术站得住，但外推需降格（正态近似 vs bootstrap、合并 vs 逐 cell、C15 效应 vs P5 效应、arm-A 筛选影响） | **采纳**。表述降格为"n=50 很可能使近零 Finish 效应因精度不足而失败" |
| 加 n 优于加 K（n 同时压异质性与 episode 噪声、并增加 family 多样性），但必须计入生成成本；K=8→16 约等于任务数 +54% | **采纳方向**。owner 明确本项目**生成成本不是约束**（provider 为 deepseek-v4-flash，¥1/M 输入、¥2/M 输出），真正的约束是 GPU 评测 episode 数 |

### 我们与 Expert 的一处分歧（明确记录）

Expert 建议方案 D：**holdout 保持 600，gated claim 降到终局层**，cell 层只做 descriptive + 塌方否决；并指出"n=100/cell 也没有真正解决联合 gate 的低 power"。

owner 选择了**差异化配额**（v2 §1/§3）。理由：

1. Expert 反对 n=100 的前提是"cell 级 NI 仍是 gate"。v2 里 **4 个 Finish cell 不再是 gate**（只受塌方否决约束），所以那条反对不适用——被 gated 的 Finish NI 在**终局层**、n=400，功效 99%（δ=0）/ 84.7%（δ=−1.64pp），正是 Expert 自己认可的口径。
2. 与此同时，8 个稀有动作 cell 的功效在 n=50–100 下**本来就足够**（Escalate 98%、FWR 用悲观 SD 需 n≈99 → 定 100），所以把它们保留为 gated 是**免费**拿到更细粒度的 claim，不是过度设计。
3. FWR cell 从 50 提到 100 的直接依据就是 Expert 提出的"SD 估计不稳"保留（FWR mid-band 只有 n=13 支撑，SD=0.319）——用悲观 SD 定 n 是对该保留的正面回应。
4. 代价是 GPU 评测从 9,600 涨到 16,000 episodes；生成多 300–400 个任务在本项目里近乎免费。owner 判断这个交换值得。

净效果：v2 在 Expert 认可的结构（终局层 powered NI + cell 层塌方保护）之上，额外把 8 个有功效的稀有动作 cell 升级为 gated，并把 Finish 的精度买到终局层够用。

## 3 Expert 原文

（原样保存，未改写。）

---

### 1. D-P5-5 是否可救？

**按现有“12 个 cell 全部过 −5pp NI”的结构，不可救。600 holdout 的算术是错的。**

以 `SD=0.258、n=50` 算：

- 双侧 95%：半宽 **7.15pp**，点估计至少 **+2.15pp** 才能过；
- 单侧 95%：半宽 **6.00pp**，仍需至少 **+1.00pp**；
- 若真实效应为 0，单个 cell 通过单侧 NI 的概率仅约 **39%**。四个近零 Finish cell 全过的概率会很低。

“点估计 0 刚好能过”也只是精度门槛，不等于有足够 power。若坚持 cell 级 NI，按真实效应 0、单侧 95%、80% 单-cell power，约需：

- 无聚类：**n≈165/cell**；
- 假设 design effect=1.25：**n≈210/cell**。

而要求多个 cell 同时通过，整体成功率仍更差。因此我不建议靠 A 把 holdout 堆到 1,200；**n=100/cell 也没有真正解决联合 gate 的低 power。**

我的建议是 **D + acceptance 简化**：

| 项目 | 建议 |
|---|---:|
| 每 cell | **n=50**，总计 600 |
| NI 层级 | 改为三个终局 marginal，每终局 n≈200 |
| NI margin | **−5pp** |
| NI 临界值 | **单侧 95%，z=1.645** |
| superiority | 仍用双侧 95% / `z≈1.96` |
| cell | descriptive + 预指定严重塌方否决，不再要求 12/12 NI |

终局 n=200 时，按 `SD=0.258`，单侧半宽约 **3.0pp**；即使暂按 design effect=1.25，约 **3.36pp**。这才是可用的 NI。预注册后 NI 用单侧、superiority 用双侧完全正当，不是便利性选择。

---

### 2. 规划该用哪个 SD？聚类如何处理？

三者中，当前应使用 **mid-band 的 0.258**，但把它定义为**相关目标分布上的保守规划值**，不能称为无偏估计。

- `0.221` 被大量 0/8 饱和任务压低，与 P5 刻意校准到 2–6/8 的目标面不匹配；
- `0.258` 更接近计划评测面的方差；
- `0.403=√2·SD_A` **严格说不是 bound**。只有在 `SD_B≤SD_A` 且协方差非负等附加条件下才成立；历史上 `SD_B=0.363>SD_A=0.285`，所以 board 对它的定性不成立。

关于 family clustering：**没有 family 字段就不存在一个“诚实的固定 inflation factor”。**  
`DEFF=1+(\bar m-1)ρ`，既不知道平均族大小，也不知道 ICC，直接写 1.2 或 1.25 都只是规划假设，不是估计。

稳健顺序应是：

1. 最好让 final holdout 每个 cell **每 family 只取一个任务**，直接把 cluster inflation 压到接近 1；
2. 否则预注册规则：由独立 pilot 的 family 数据估 DEFF，并采用其保守上界决定最终任务数；
3. 在 pilot 之前做预算，可以预留 **25% 的任务数余量**，同时给出 `DEFF=1.0/1.25/1.5` 敏感性表。但必须明确：1.25 是预算假设，不是历史证据。

如果既允许同 family 多任务，又不做 pilot，也没有余量，那么不能声称 600 已 powered。

---

### 3. E：seed-paired / 共同随机数是否现实？

**可以做，但不能作为主要修法，sizing 时应按 0% 方差收益记账。**

共享 seed 能稳定共享的主要是：

- 初始用户画像、隐含事实和初始请求；
- 第一次策略分歧以前的模拟器随机量；
- 与策略动作无关、按语义键索引的外生随机量。

一旦两臂轨迹分叉，普通顺序 PRNG 的随机数消费也会错位，后续响应不再构成有效配对。此时“同 seed”可能只提供少量正相关，甚至没有稳定收益。**历史分解不能支持“within 降 50%–75%”这一假设。**

若要尽量保留 CRN，需使用按“潜在事实/事件/轮次语义键”索引的随机量，而不是共享一个会随轨迹推进的随机流。但即便如此，不同动作触发不同事件，仍无法完全配对。

结论：

- 应采用 seed pairing，作为评测卫生和潜在免费增益；
- 不应预先把它折算进 n；
- 只有独立 pilot 实测出稳定的正协方差后，才能在预注册规则下给它 sizing credit；
- **E 单独不能救 D-P5-5。F（增加 K）也只能辅助，不能替代独立任务/family 数。**

---

### 4. acceptance 结构是否应改？

**应该改，但不要上 partial pooling。**

12 个 cell 全部 NI 属于 intersection-union gate：它主要不是造成假阳性，而是造成极高的**假失败概率**。此外，“≥6/12 cell 下界>0”又把 cell 级噪声硬编码成晋级门，治理负担和样本成本都过高。

我建议改成：

1. aggregate superiority；
2. **三个终局 marginal 全部过 −5pp 单侧 NI**；
3. 至少 2/3 终局 marginal 显著改善；
4. 12 个 cell 完整报告，但仅作 descriptive；
5. cell 层保留预指定的严重塌方 veto；
6. 删除“≥6/12 cell 下界>0”。

不建议把 partial pooling 用作硬 gate。原因是：

- 需要冻结 likelihood、层级结构、先验、收缩强度和决策阈值；
- 只有 12 个 cell，模型假设对结论影响会很大；
- 收缩可能掩盖真正的局部塌方；
- 它增加的治理复杂度远大于省下的少量精度。

**终局层 NI + cell 层塌方保护**是更简单、可预注册、也更符合实际科学 claim 的结构。

---

### 5. 第 3 节三条结论是否有误？

总体方向正确，但有三处需要收窄表述。

#### (a) mid-band SD 是否有选择偏差？

**有。**

你用观测到的 arm A K8 结果筛选 2–6/8，而 `Δ=B−A` 又包含同一个 A。A 的采样误差同时进入筛选条件和 Δ，存在回归均值/条件选择效应。对均值和方差的偏差方向不一定固定。

因此：

- `SD=0.258` 可以作为目标难度面的规划敏感性值；
- 不能称为严格无偏的 P5 SD 估计；
- 正式难度校准与最终 A/B 计分必须使用独立 episode/seed，不能复用同一批 A 结果。

这不推翻“0.221 会被零墙压低”的判断，但会削弱对 0.258 小数点级精确性的信心。

#### (b) Finish 下界约 −8.6pp 是否站得住？

**算术站得住，外推需要降格。**

`−1.64−6.98≈−8.62pp` 没算错，足以证明“n=50 存在严重精度风险”。但它是：

- 正态近似，而正式判定是 family-clustered percentile bootstrap；
- 合并的 Finish mid-band 结果，不是四个 Finish cell 各自的估计；
- 历史 C15 效应，不是 P5 RL 效应；
- 还受到上述 arm-A 筛选影响。

所以正确结论是：

> 按历史 Finish 场景，n=50 很可能使近零 Finish 效应因精度不足而失败。

不能直接断言四个 Finish cell 都必然得到 −8.6pp 下界。

#### (c) between/within 能否证明“加 n 比加 K 更划算”？

**统计效率方向正确，但不能直接推出项目成本效率。**

固定总 episode 数时，增加独立任务通常优于给同一任务增加 K，因为：

- n 同时压低任务间异质性和 episode 噪声；
- K 只能压低 episode 内噪声；
- K 不能增加 family 多样性，也不能修复 cluster design effect。

但这里新任务生成非常昂贵，所以“更划算”必须把生成成本纳入。按你给出的约 70% within：

- K 从 8 增至 16，within 方差约减半；
- 总方差约从 `0.30+0.70` 降至 `0.30+0.35=0.65`；
- SD/半宽约缩至原来的 `√0.65≈0.81`，相当于约增加 **54%** 的任务数。

所以 **F 对 Finish 可以是有价值的辅助措施**，尤其当评测 episode 比生成新任务便宜时；但它不能解决任务间异质性、family clustering 或 12-cell 联合 gate 的结构性低 power。
