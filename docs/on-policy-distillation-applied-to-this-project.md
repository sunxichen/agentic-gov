# On-Policy Distillation 在本项目的适用性与扩展方案

> 日期：2026-05-23
> 状态：研究计划的**后续拓展补充**（不是当前主路径）
> 上游材料：
> - [docs/on-policy-distillation-survey.md](on-policy-distillation-survey.md)：领域综述
> - [research-proposal/最终研究方案.md](../research-proposal/最终研究方案.md)：主路径（GRPO + frozen simulator + 分解式终局 reward）
> - [research-proposal/技术选型-模型与RL框架.md](../research-proposal/技术选型-模型与RL框架.md)：当前 ART + 2×4090 选型

本文档把"OPD 这个新范式跟本项目到底什么关系、能不能用、怎么用、风险在哪"四个问题一次性写清楚，作为研究计划的可选拓展，便于在 Phase 6 之后决策是否纳入。

---

## 0. TL;DR

1. **Tinker 是 SaaS、按 token 计费、目前 waitlist 起步**。本项目作为求职作品集 / 论文复现工件**不应该把 Tinker 当核心依赖**，但可以把它当作"教师 log-prob 服务"按次使用，比本地装大教师便宜很多。
2. **DeepSeek-R1 本体是 GRPO（RLVR），R1-Distill-* 是 off-policy SFT 蒸馏，两个都不是 OPD**。OPD 的判据是：① 轨迹由学生采样；② 教师在每个 token 上给 log-prob 信号。两条同时满足。
3. **本项目的研究方案不是 OPD，而且 OPD 也不是合适的主线**。原因：领域没有 ground-truth oracle teacher（Qwen3-32B 不懂你的 sandbox 协议），监督信号来自 sandbox + verifier 的 episode-level reward，这正是 GRPO/RLVR 的天然场景。
4. **但 OPD 在 Phase 6 之后有两个值得做的延伸**：
   - **首选**：用 **GRPO 之前的自己**当 teacher，做 self-distillation 恢复 instruction-following / 通用 chat 能力（Thinking Machines 博客 personalization 章节的做法），是本项目最容易拿到的 OPD 收益，可作为 Phase 7 一个消融点。
   - **次选**：作为对比基线，让 "off-policy SFT 蒸馏（R1 style）" 跟你的 GRPO 主路径打一架，验证 RLVR 在 sandbox 强约束多轮任务上的相对优势（学术价值）。

---

## 1. Tinker 是什么、怎么收费

### 1.1 性质

- **SaaS 训练 API**，由 Thinking Machines 提供。你写 `forward_backward / optim_step / sample / save_state` 这四个 Python 函数，**训练实际跑在他们的 GPU 集群上**。
- **强制 LoRA**：Tinker 只支持 LoRA fine-tune —— 这是它能共用 GPU 池、把价格压下去的前提。
- **状态**：private beta + waitlist（2026-05 仍如此），新用户 waitlist 通过后送 **$150 起步 credits**（来源：VentureBeat / DataCamp 教程）。
- **模型范围**：从他们的 model lineup 里挑（Qwen3 / Llama3 / DeepSeek-V3 / GPT-OSS / Kimi 等），**不能上传自定义架构**。
- **数据保密**："不用于训练我们自己的模型"。Checkpoint 可下载。

### 1.2 计价（截至 2026-05，USD / 1M tokens；存储 $0.10 / GB-月）

跟本项目相关的几行：

| 模型 | Context | Prefill | Sample | Train |
|---|---|---|---|---|
| **Qwen3-8B**（你的 student） | 32K | $0.13 | $0.40 | $0.40 |
| Qwen3-32B（OPD 教师候选） | 32K | $0.49 | $1.47 | $1.47 |
| Qwen3-30B-A3B-Instruct-2507 | 32K | $0.12 | $0.30 | $0.36 |
| Qwen3-4B-Instruct-2507 | 32K | $0.07 | $0.22 | $0.22 |
| DeepSeek-V3.1 | 32K | $1.13 | $2.81 | $3.38 |

### 1.3 跟你 2×4090 自托管方案的成本对照

- **本地 AutoDL 2×4090**：Phase 6 GRPO 预算 ¥300-600（来自你的选型表）。
- **Tinker 上跑 Thinking Machines 博客那种规模的 OPD**（~150 step × 77K prompts × 4 samples，量级几百万 tokens）：按 Qwen3-8B Sample $0.40 + Train $0.40 / M 算，**$20-50 区间**，折合 ¥150-350。
- **Tinker 跑 Qwen3-32B 当教师做 log-prob 评分**（只 prefill，不 train）：Prefill $0.49 / M，跑一轮百万 token 级别只要几美元。

### 1.4 对本项目的判断

- **不要把 Tinker 当作 GRPO 主训练后端**：waitlist + 闭源服务，复现门槛高，对求职作品集 / 论文都不利。
- **可以把 Tinker 当作"教师 log-prob 即用即走"服务**：如果做下面 §4.A 的 self-distillation，需要一个 32B 教师跑 forward log-prob，本地 2×4090 装不下；走 Tinker 按次付费是最务实的组合。
- **不要把 LoRA 唯一支持当作劣势**：你的选型表里 GRPO 已经是 LoRA rank 128，本来就匹配。

---

## 2. DeepSeek-R1 跟 OPD 的关系（澄清）

很容易混的两件事：

### 2.1 DeepSeek-R1 **本体**：GRPO RL（不是 distillation）

R1 训练用的是 **GRPO**：

```diagram
prompt ──▶ student 采 K 个 rollout ──▶ verifiable reward (答案对/错、code 跑通)
                                                │
                                                ▼
                                   group-relative advantage
                                                │
                                                ▼
                                       policy gradient (GRPO)
```

- 这里**没有教师模型在 per-token 上给信号**。
- Reward 是 **episode-level scalar**，来自规则验证器。
- 这是经典的 **on-policy RL (RLVR — RL with verifiable rewards)**。

### 2.2 DeepSeek-R1-Distill-* 系列：off-policy SFT 蒸馏（也不是 OPD）

把训好的 R1 当教师，生成 **800K 高质量 reasoning traces**（教师自己产出的轨迹），对 Qwen2.5 / Llama-3 系列做**纯 SFT**：

- 教师生成的是**完整 trajectory**，不是 per-token 监督，学生从来没在自己的分布上走过。
- **没有任何 RL 阶段**。
- 这是教科书级别的 **off-policy distillation / SeqKD**。

### 2.3 三者位置

| 方法 | 数据来自 | 监督信号 | 是 OPD 吗？ |
|---|---|---|---|
| DeepSeek-R1 训练 | 学生自己采样 (on-policy) | episode-level verifiable reward | ❌ RLVR |
| DeepSeek-R1-Distill-* | 教师 R1 采样 (off-policy) | per-token forward KL (SFT) | ❌ off-policy SFT 蒸馏 |
| GKD / MiniLLM / Tinker OPD | **学生自己采样** | **教师 per-token reverse KL** | ✅ |

**OPD 的两条判据要同时满足**：
1. 轨迹由学生生成；
2. 教师在每个 token 上给 log-prob 信号（reverse KL）。

---

## 3. 本项目的研究方案是不是 OPD？

**不是。** 而且就你的研究问题来说，**OPD 也不是合适的主线方案**。

### 3.1 方案里完全没有"教师 per-token 评分"

- 监督信号（方案 §6）：
  ```
  R_total = R_complete + R_disclosure + R_escalate - P_turns - P_failed_calls
  ```
  - `R_complete`：golden_final_state 比对
  - `R_disclosure`：NLI checker
  - `R_escalate / P_turns / P_failed_calls`：规则
  这是 **episode-level scalar**，不是 per-token KL。
- "教师"角色在你这里其实是 **verifier + sandbox + NLI checker** 的组合，**不是另一个 LLM**。

### 3.2 你的领域不存在 OPD 所需的 oracle teacher

OPD 需要一个**比 student 强、且在该任务上 ground-truth 行为分布正确**的 teacher LLM。但是：

- Qwen3-32B 不知道你的 `policy_card`、sandbox API spec、`hidden_truth`，它对"该不该先 `verify_identity` 再 `submit_rent_withdrawal`"这种问题**几乎无信息量**；
- DeepSeek-R1 / GPT-5 同理，它们都不懂你的 sandbox 协议。

在你这种**"教师不存在、ground truth 来自可执行 sandbox"**的场景，RLVR / GRPO 才是天然路线，DeepSeek-R1 的成功也印证了这一点。

### 3.3 你的方案跟"经典 OPD 论文"的根本差别

| 维度 | OPD 论文场景 | 本项目场景 |
|---|---|---|
| 教师 | 32B/70B 更强 LLM | **不存在领域内 oracle teacher** |
| Ground truth | 教师分布 | **可执行 sandbox + golden_final_state** |
| 监督密度 | per-token KL | episode-level reward + hard violation 门控 |
| 探索性 | 不需要超越教师 | 必须超越（教师都不会调 `submit_rent_withdrawal`） |
| 多轮交互 | 通常没有 | 是核心 |

一句话：**OPD 是把"已知最强的能力"压缩进小模型，RL 是去"探索教师都没掌握的能力"**。你的任务后者更贴。

### 3.4 那 OPD 在本项目里完全没用吗？

也不是 —— 有两个完全不同的延伸用法，见 §4。

---

## 4. 在 GRPO 之后接 OPD：可行性与风险

### 4.A 用法一：用 OPD 防止 GRPO 之后的"通用能力退化"（推荐，低风险）

**Motivation**：GRPO 在你这种**窄域受限决策任务**上有一个公认副作用 —— 模型在 reward signal 之外的能力（IF-eval、多轮 chat 自然度、跨域指令遵循）会被腐蚀。Thinking Machines 博客的 "Distillation for personalization" 章节正是处理这个问题，IF-eval 报告从 45% 恢复到 83%，且新学的领域 QA 知识不丢。

**做法**：

```diagram
SFT-后 GRPO-前 checkpoint ──── 当 teacher
                                    │
                                    │ per-token log-prob
                                    ▼
GRPO 后的 student ───► 在 Tulu3-zh / 通用 chat prompt 上采样 ───► reverse KL ──► 更新 student
                                    ▲
            (这一阶段完全不碰政务 task，只是修复通用能力)
```

1. Phase 6 GRPO 训练完之后，**存一份"早期 SFT 后、GRPO 前"的 checkpoint** 当 teacher；
2. 在 Tulu3-zh 或同类通用 chat prompt 上，让 GRPO 后的 student 采样；
3. 拿早期 checkpoint 算 per-token log-prob → reverse KL；
4. 训练 ~100-300 step（Thinking Machines 报告这个量级就够）。

**关键设计要点**：

- 教师必须是**同 family** 的更早自己 —— 同模型、同 tokenizer、同 vocab，**没有任何 cross-tokenizer 风险**；
- 不要换成完全无关的 Qwen3-32B（它的 chat style 跟你的 GRPO 模型不在一个分布上，reverse KL 反而会拉偏 task 表现）；
- 时间很短，不太可能崩；
- 这一阶段**完全不碰政务 task**，目的就是恢复 IF-eval。

**对本项目的额外价值**：可以塞到 Phase 7 "评估 & 消融" 里作为一个消融点 ——

| 实验 | 对比的核心问题 |
|---|---|
| GRPO only | 主路径 |
| **GRPO + 通用能力恢复 distill** | GRPO 的副作用能否用 OPD 缓解 |

这本身就是一个值得写进论文的消融点，复用 Thinking Machines 博客的 narrative，方法成本极低。

### 4.B 用法二：用 OPD 替代 GRPO（**不推荐**作为主路径，但可作为消融基线）

可以设想 Qwen3-32B 当教师对你的 8B student 做 OPD，但**在你的任务上几乎肯定不工作**，原因 §3.2 已经说过：教师不懂你的 sandbox 协议。

如果非要做，可以走 **"教师 trace + R1 蒸馏"** 路线（off-policy）当一个对照基线，**和 GRPO 比一比谁强**。这反而是有学术价值的负向结果：

> "在我们这种 sandbox 强约束的多轮任务上，纯 distillation 不如 RLVR" —— 这跟 DeepSeek-R1 论文对 32B 上的发现一致。

可以作为 Phase 7 消融的另一项。

### 4.C 框架层：用 ART 接 OPD 的工程坑

**整体不难，但有几个具体坑**：

| # | 坑点 | 解法 |
|---|------|------|
| 1 | **ART 是 TRL/Unsloth 底层**。TRL 已经有 `GKDTrainer` 和 `GOLDTrainer`，原理一致；但 ART 本身没有现成的 OPD recipe。 | 在 ART 的 `Trajectory` → packed tensors → trainer 这条路里**把 reward 换成 `-reverse_kl`**。这就是 Thinking Machines 博客里说的"一行改动"，在 ART 上要稍微多写点胶水代码（参考 [tinker-cookbook/recipes/distillation](https://github.com/thinking-machines-lab/tinker-cookbook/tree/main/tinker_cookbook/recipes/distillation) 的实现思路）。 |
| 2 | **教师 forward pass 怎么放**。OPD 教师只需要 `compute_logprobs(trajectory)`，单次 forward 即可。 | 两个选项：(a) 本地起 vLLM 服务跑 Qwen3-32B INT4（22GB+，单卡 4090 装不下，必须借另一张卡，整个 2×4090 编排会很挤）；(b) **走 Tinker 当教师**，按 $0.49+$1.47 / M tokens 计费，跑 §4.A 这种规模（百万 tokens）只要十几刀。**推荐 (b)**。 |
| 3 | **assistant mask 必须对齐**。你的轨迹里有 user / tool / assistant 三种 token，per-token reverse KL **只能在 assistant 生成的 token 上计算**。 | ART 已经有 `assistant_mask`，直接复用，确保 simulator 回复和 tool observation 的 token mask=0。 |
| 4 | **格式忠诚**。你方案里强制 `<think>...</think><action>...</action>` XML。OPD 的 reverse KL 会**强迫学生在每个 token 上贴近教师**，如果教师的 chat template 跟你的 XML 格式不完全一样，学生会被往教师的格式上拽 → 破坏你的 ParserGuard / verifier 假设。 | §4.A 的"用自己早期 checkpoint 当教师"是最安全的，因为格式已经在 SFT 阶段对齐。如果用 Qwen3-32B，要先给它 SFT 一下让它学会 XML 格式，再当教师 —— 这其实就是 Qwen3 论文 §4.5 的做法（先 mid-train teacher，再 strong-to-weak distill）。 |
| 5 | **数据效率优势可以吃到**。Thinking Machines 的发现："OPD 同 prompt 多 epoch 不退化"。 | 如果 §4.A 那一步的 Tulu3-zh prompt 量不大，可以放心多 epoch，是 OPD 而不是 SFT 的话不会过拟合。 |
| 6 | **不要在 OPD 里同时学新东西**。 | Phase 6 GRPO 已经学完任务，OPD 只是修复通用能力；不要试图在同一阶段又学 task 又防退化，会两边都不稳。 |
| 7 | **训练稳定性**（来自 [QwenLM/Qwen3 issue #1799](https://github.com/QwenLM/Qwen3/issues/1799) 的踩坑） | 加 **sentence-level importance sampling + ratio clipping**，小 batch 起步、`lmbda` 从 0.5 慢慢拉到 1.0、reverse KL clip 在某阈值内。 |

### 4.D 一句话路径建议（按你目前的项目目标排序）

```diagram
╭───────────────────────────────────────────────────╮
│ Phase 0 ─ Phase 6 (维持现有 GRPO 主路径，不变)    │
╰─────────────────────┬─────────────────────────────╯
                      │
                      ▼
        ╭─────────────────────────────╮
        │ Phase 6.5 (新增，可选)      │
        │ Self-distillation 恢复      │
        │ GRPO 前 checkpoint 当 teacher│
        │ Tulu3-zh prompts            │
        │ 100-300 step reverse KL     │
        ╰──────────────┬──────────────╯
                       ▼
        ╭─────────────────────────────╮
        │ Phase 7 评估 & 消融         │
        │ 新增对比：                  │
        │ - GRPO only                 │
        │ - GRPO + 6.5 OPD 恢复       │
        │ - off-policy SFT 蒸馏基线   │
        ╰─────────────────────────────╯
```

**首选**：Phase 6 GRPO 之后，加一个 **Phase 6.5 — Self-distillation 恢复**（§4.A）。
**次选/可选消融**：作为 Phase 7 消融加一个 "off-policy SFT 蒸馏（R1 style）vs GRPO（main）" 的对比。
**不建议**：把 GRPO 整段换成 OPD 作为主路径。
**基础设施建议**：如果走 §4.A，把教师 log-prob 调用放到 Tinker 上（按 token 收费、用完即走），训练循环留在本地 ART 上跑 student，是成本最低的组合。

---

## 5. 对求职 / 论文叙事的影响

把 §4.A 这条 Phase 6.5 加进来，你的研究故事可以从

> "在政务事项上用 GRPO 拿到 X% Strict Success Rate"

升级为

> "我们设计了一个 sandbox + outcome-based RL 主路径，在政务事项上拿到 X% Strict Success；同时识别出 GRPO 对通用 chat 能力有腐蚀副作用，并用一个轻量的 self-distillation 阶段把 IF-eval 从 X1 恢复到 X2，且不损失任务表现。"

这套叙事的好处：
1. **覆盖了 2025-10 之后的 SOTA 思路**（Thinking Machines 博客一发出来就是各家面试常聊的话题）；
2. **方法成本极低**（百分之几的训练时间），但 narrative 完整度大幅提升；
3. **天然回答了"为什么不直接用 SFT 蒸 R1"**：因为我们做的是 sandbox-grounded 而不是教师-grounded 的任务；
4. **天然回答了"为什么不用 Tinker / 商业 SaaS"**：因为我们的复现门槛要保证 self-host 可行，Tinker 只在某个边缘步骤被使用，可以替换为本地 vLLM。

---

## 6. 决策清单

如果要在 Phase 6 之后纳入这条扩展，按以下顺序确认：

- [ ] **明确 Phase 6.5 的 motivation 是"防退化"而非"超越 GRPO"**（否则 OPD 在本任务上不会带来 task-level 收益）
- [ ] **准备好"GRPO 前 checkpoint"** —— Phase 6 开始前显式 dump 一份
- [ ] **选定通用 chat prompt 集**（Tulu3-zh / Ultrachat-zh / Belle-1M 抽样均可）
- [ ] **决定教师 log-prob 计算位置**：
  - 选 A：本地 vLLM + 同 8B checkpoint（最简，但只能用 self-distill 模式）
  - 选 B：Tinker 调用 Qwen3-32B（需要 Tinker waitlist 通过）
  - **本项目场景下 §4.A 推荐选 A**，因为教师就是"早期的自己"
- [ ] **写 ART trainer 的 OPD adapter**：核心是把 `trajectory.advantage = -reverse_kl_per_token`，loss 走 importance sampling
- [ ] **跑 100-300 step 监控 reverse KL 曲线 + IF-eval 曲线**：曲线同步下降说明工作正常
- [ ] **回跑 Phase 7 主指标**：确认 Strict Success 不退化 / Hard Violation 不上升
- [ ] **写消融对比表**：GRPO only vs GRPO + 6.5 vs off-policy SFT baseline

---

## 7. 相关文档索引

- [docs/on-policy-distillation-survey.md](on-policy-distillation-survey.md) — OPD 领域综述
- [research-proposal/最终研究方案.md](../research-proposal/最终研究方案.md) — 主路径方案 §6 / §9
- [research-proposal/技术选型-模型与RL框架.md](../research-proposal/技术选型-模型与RL框架.md) — ART / 2×4090 / Qwen3-8B 选型
- [Thinking Machines: On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation) — Personalization 章节就是 §4.A 的原型
- [Tinker pricing](https://thinkingmachines.ai/tinker/) — 教师 log-prob 计算的备选基础设施
- [QwenLM/Qwen3 issue #1799](https://github.com/QwenLM/Qwen3/issues/1799) — OPD 训练稳定性踩坑参考
