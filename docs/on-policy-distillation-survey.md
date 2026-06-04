# On-Policy Distillation 系统调研

> 起点博客：[On-Policy Distillation — Thinking Machines Lab, Kevin Lu, 2025-10](https://thinkingmachines.ai/blog/on-policy-distillation)
> 调研日期：2026-05-23
> 目的：建立对 On-Policy Distillation（OPD）这一方向**学术研究脉络 + 工业实践 + 当前痛点与解法**的整体认知。

---

## 0. TL;DR（先看这一段就够了）

- **On-Policy Distillation = 学生自己走轨迹 + 教师对每个 token 打分**。它把 RL 的「on-policy 相关性」和 SFT 的「逐 token 稠密信号」合到一起，是近一年最被验证的小模型后训练范式。
- **核心 loss 是 per-token reverse KL `KL(π_student ‖ π_teacher)`**，在学生采样的轨迹上计算。这种 loss 在数学上等价于 RL 里的「负 reward」，所以一行代码就能在已有 RL 框架里跑起来（Thinking Machines 的 Tinker、HuggingFace 的 `GKDTrainer/GOLDTrainer` 都是这样实现的）。
- **奠基论文有两篇并发工作**：
  - Agarwal et al. 2023 — GKD (ICLR 2024)，提出 generalized framework，强调 on-policy data + 可换 divergence。
  - Gu et al. 2023 — MiniLLM (ICLR 2024)，把 reverse KL + REINFORCE 用于 LLM KD，理论上分析了 mode seeking。
- **工业上已被反复使用**：Qwen3（小模型 1/10 RL 成本达到同性能）、Gemma 2/3、DeepSeek-V3.2、Llama 4 的 co-distillation，以及 OpenAI/Anthropic 内部据传也大量使用。
- **目前主要痛点**：(1) cross-tokenizer（教师学生 vocab 不同），(2) capacity gap（教师太强学生学不来），(3) 训练不稳定（importance sampling 方差爆炸），(4) cold start（学生太弱时教师反馈失真），(5) 连续学习中 SFT 自蒸馏会退化。
- **2024–2026 的主要解法**：DistiLLM（skew KL）、SKD（teacher 接管学生差 token）、TAID（capacity gap 桥接）、ULD/MinED/MultiLevelOT/CDM/GOLD（cross-tokenizer）、LUFFY/KDRL（OPD + RL 混合）。

---

## 1. 大图景：为什么需要 On-Policy Distillation

### 1.1 LLM 三段式训练栈与「学生模型」的诉求

按 Thinking Machines 的划分：

```diagram
╭──────────────╮   ╭──────────────╮   ╭──────────────╮
│ Pre-training │ ─▶│ Mid-training │ ─▶│ Post-training│
│ 语言/世界知识 │   │ 领域知识     │   │ 目标行为     │
╰──────────────╯   ╰──────────────╯   ╰──────────────╯
```

业界对「小而强」的学生模型的诉求来自三个方面：
1. **隐私/安全**：本地部署、不出域；
2. **持续更新**：小模型再训练成本可控，能跟上知识漂移；
3. **推理成本**：单 GPU、单笔记本就能跑。

要拿到这些好处，关键在**后两个阶段（mid- + post-training）能不能高效地从一个大的「教师」模型把能力搬过来**。

### 1.2 后训练的两条根本路径

| 路径 | 数据来源 | 反馈密度 |
|------|----------|----------|
| **Off-policy（SFT / 经典蒸馏）** | 教师/标注产生的 trajectory | 稠密（每个 token） |
| **On-policy（RL）** | 学生自己采样的 trajectory | 稀疏（episode-level reward） |
| **On-Policy Distillation** | 学生自己采样 | 稠密（教师在每个 token 上打分） |

两条经典路径的问题：

- **SFT/off-policy KD 的痛点**：训练分布 ≠ 推理分布 → exposure bias / compounding error。学生学的是"教师身处的状态"，但推理时进入的是"自己漂出去之后的状态"，没人教它如何**从自己的错误里恢复**。同时 Gudibande 等人（"False Promise of Imitating Proprietary LLMs"）已经指出，学生很容易学会**教师的风格和自信，但学不到事实正确性**。
- **RL 的痛点**：信号只在 episode 末端给一个 scalar reward，信息量是 O(1) bits / episode；相比之下蒸馏是 O(N) bits / episode（N=token 数）。RL 的大部分算力花在 search（采样 + credit assignment），而不是 update。

OPD 的「best of both worlds」就是从这里来的：**采样在 on-policy 的轨迹上（解决 exposure bias），监督信号像蒸馏一样稠密（解决 sample efficiency）**。

类比：学下棋 → RL 是自己下完一盘只告诉你"输/赢"；off-policy 蒸馏是看大师下棋（但大师不会进入你的菜鸡棋局）；OPD 则像一个教练**在你自己的每一步落子后立刻评分** ——「妙手 / 失误 / 漏招」。

---

### 1.3 核心病灶：Exposure Bias（曝光偏差 / 暴露偏差）

> 上面 §1.2 反复出现的 "exposure bias / compounding error / 训练分布 ≠ 推理分布 / 学生从自己错误里恢复" 这些说法，背后是一个具体的、有数学定义、且自 2015 年起就被反复研究的现象。这一节把它从零讲清楚 —— 因为整个 §2 数学、§3 学术脉络、§5 痛点全都建立在这个概念上。

#### A. 一句话定义

> **Exposure bias** = autoregressive 模型在 **训练时**条件于的 prefix（ground truth）和 **推理时**条件于的 prefix（自己生成的 token）来自不同分布，导致模型在推理时进入训练从未见过的状态，errors 沿序列**指数级累积**。

简单说就是：训练时学生"只见过教师走过的好状态"，推理时却要自己一步一步走，一旦走偏就走进了没人教过它的领域。

#### B. 词源：为什么叫"曝光"

"Exposure bias"（曝光偏差）一词由 **Ranzato et al. 2015**（论文 *Sequence Level Training with Recurrent Neural Networks*，提出了 MIXER 算法）正式引入 NLP 文献，描述 seq2seq 模型在 **teacher-forcing** 训练范式下的根本缺陷。同一年 **Bengio et al. 2015** 在 *Scheduled Sampling for Sequence Prediction with Recurrent Neural Networks*（NeurIPS）中提出了第一个流行解法，被 Thinking Machines 博客在 reverse KL 那段引用。

字面理解：
- *Exposure* = 训练时模型 **暴露**给的输入；
- *Bias* = 这些"被暴露的输入"系统性地偏向"漂亮的、教师产生的"prefix；
- 结果：模型对自己生成的、可能带错误的 prefix 完全没"曝光"过 → 推理时这些 prefix 出现就懵了。

#### C. 数学化：两个分布的失配

设训练数据中的 ground-truth 序列是 $y = (y_1, \dots, y_T)$。

**训练时**，对位置 $t$，损失（cross-entropy / forward KL）是：
$$
\mathcal{L}_\text{train}(\theta) \;=\; -\sum_t \log p_\theta(y_t \mid \underbrace{y_{<t}}_{\text{ground truth prefix}})
$$
注意 prefix $y_{<t}$ 是**真值**，来自数据分布 $p_\text{data}$。这种"用真值当 prefix"的训练范式叫 **teacher forcing**。

**推理时**，第 $t$ 个 token 实际上条件于的是**模型自己之前生成的** $\hat{y}_{<t}$，整段序列概率为：
$$
p_\theta(\hat{y}) \;=\; \prod_t p_\theta(\hat{y}_t \mid \underbrace{\hat{y}_{<t}}_{\text{model-generated prefix}})
$$

**两个分布不一样**：
- 训练时模型见到的 context 来自 $p_\text{data}(y_{<t})$；
- 推理时模型见到的 context 来自 $p_\theta(\hat{y}_{<t})$（模型自己的 marginal）。

只要 $p_\theta \neq p_\text{data}$（永远成立，除非模型完美收敛），**这两个分布就有 gap**。模型在前者上被训练，在后者上被评估 —— **这就是 exposure bias**。

#### D. Compounding error：为什么这个 gap 会指数级放大

假设模型在每个 token 上独立地有概率 $p$ 出错（"出错"= 写出训练分布以外的 token）。设序列长 $T$，则全程不出错的概率是 $(1-p)^T$，**随序列长度指数衰减**：

| 单步错误率 $p$ | 序列长 $T$ | 全程正确概率 $(1-p)^T$ |
|---|---|---|
| 1% | 10 | 90% |
| 1% | 100 | 37% |
| 1% | 1000 | 0.004% |
| 5% | 50 | 8% |
| 5% | 500 | 实际上是 0 |

这只是**乐观估计** —— 实际上一旦模型走进训练未见过的状态，**后续的单步错误率会上升**（因为模型从未在那个状态上被训练），所以真实衰减比指数还快。这就是 *cascading errors* 或 *compounding errors* 的来源。

**Ross & Bagnell 2010** 在 imitation learning 文献里给出了正式 bound：teacher forcing 训出的模型在序列长 $T$ 上的最差期望误差是 $O(T^2 \cdot \epsilon)$，其中 $\epsilon$ 是单步分类错误率；而 on-policy 方法（如 DAGGER）能把它压到 $O(T \cdot \epsilon)$。**多出来的那一个 $T$ 因子就是 exposure bias 的代价**。

#### E. 一个具体例子：让你"亲眼看到"它发生

教学生写一段话 *"今天天气很好，我想出去散步"*。

**Teacher forcing 训练**（每步喂真值）：

```
步骤 1: prefix=[""]                          → 学生预测下一个: "今天"  ✓
步骤 2: prefix=["今天"]                      → 学生预测: "天气"  ✓
步骤 3: prefix=["今天","天气"]               → 学生预测: "很好"  ✓
步骤 4: prefix=["今天","天气","很好",","]   → 学生预测: "我想"  ✓
...
每一步喂的 prefix 都是真值，学生永远在"漂亮的状态"上被训练。
```

**推理时**（每步喂自己生成的）：

```
步骤 1: prefix=[""]                          → 学生生成: "今天"  ✓
步骤 2: prefix=["今天"]                      → 学生生成: "天气"  ✓
步骤 3: prefix=["今天","天气"]               → 学生生成: "不错"  ⚠ (训练里没见过)
步骤 4: prefix=["今天","天气","不错"]        → 学生生成: "呢"    ⚠⚠ (越来越偏)
步骤 5: prefix=["今天","天气","不错","呢"]   → 学生生成: "！"   ⚠⚠⚠
步骤 6: prefix=["今天","天气","不错","呢！"] → 学生生成: ???
       ← 这个 prefix 在训练集里根本没出现过，学生在猜
步骤 7: 学生进入"幻觉模式"，开始胡说
```

**注意 step 3 那个 "不错"**：单看那一步不算大错（在教师分布上也合理），但因为它跟训练时这个位置的真值 "很好" 不一样，**学生从 step 4 开始就进入了训练分布外的状态**。从这一刻起，所有后续 token 的预测**都是在它从未训练过的 context 上进行的**，质量自然崩塌。

这就是 §A 定义里说的 *"漂出去之后没人教它如何回来"*。

#### F. 为什么 classification 没有这个问题

把上面的过程跟 BERT 做文本分类比一下：

| | Classification (BERT) | Autoregressive Generation (GPT) |
|---|---|---|
| 推理 = 几次 forward | 1 次 | $T$ 次（一个 token 一次） |
| 第 $t$ 次 forward 的输入 | 同一个固定 input | 依赖前 $t-1$ 次的输出 |
| 训练-推理分布差距 | 0（输入分布相同） | 随 $t$ 累积 |
| 错误会传染下去吗 | 不会，每个样本独立 | 会，前面错后面更错 |

**Classification 是 "single-step decision"，没有 trajectory 概念**，所以传统 KD（Hinton 2015）在 BERT/图像分类上没问题。**Autoregressive 是 "sequential decision"**，把传统 KD 直接搬过来用就会撞到 exposure bias —— 但因为短文本任务上 $T$ 小、衰减还不致命，所以 DistilBERT / DistilGPT2 时代没人意识到这是个结构性 bug。直到 Long-CoT reasoning（$T$ 上千）、多轮对话（$T$ 上万）兴起，这个 bug 才变得致命。

#### G. 跟 imitation learning / RL 的关系：MDP 视角

把 autoregressive generation 形式化成一个 MDP：
- **State** $s_t$ = prefix $y_{<t}$
- **Action** $a_t$ = 下一个 token $y_t$
- **Transition** = 确定性，$s_{t+1} = s_t \cup \{a_t\}$
- **Expert policy** $\pi^*$ = 教师（或数据分布）
- **Learner policy** $\pi_\theta$ = 学生

在这个视角下：

- **Teacher forcing / SFT** = behavior cloning（行为克隆）：在专家 trajectory 的 $(s, a)$ pair 上做监督学习；
- **Exposure bias** = covariate shift（协变量偏移）：训练时的 state 分布 $d_{\pi^*}(s)$ ≠ 推理时的 state 分布 $d_{\pi_\theta}(s)$。

**Ross et al. 2011** 在 *A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning*（DAGGER 论文，AISTATS 2011）证明了上面 §D 提到的 $O(T^2 \cdot \epsilon)$ 上界，并提出 DAGGER 算法：**让学生自己走 trajectory，再让专家在学生走过的 state 上重新给出 action label**，迭代训练。这就是 13 年后 GKD/OPD 在 LLM 上做的同一件事 —— 只不过把"专家给 action label"换成"教师给 token-level log-prob"。

**这也是为什么 Agarwal 2023 的 GKD 论文反复强调："KD for autoregressive sequence models can be viewed as an imitation learning problem with an interactive expert"** —— 这句话不是漂亮话，它是在指：**LLM 蒸馏要解决的根本问题不是"压缩"，而是"imitation under covariate shift"**，这是 Ross 2011 的老问题，只是换了个领域。

#### H. 历史上的解法链：从 scheduled sampling 到 OPD

按时间顺序，对 exposure bias 的各种"打补丁"：

| 年份 | 方法 | 核心想法 | 局限 |
|---|---|---|---|
| 2010 | DAGGER (Ross & Bagnell) | 学生自走 → 专家重新标注 → 加进训练集，迭代 | 需要 oracle expert 在任意 state 上能给标签 |
| 2015 | Scheduled Sampling (Bengio) | 训练时**随机**用 ground truth 或模型自己的预测当 prefix；混合比例随时间从 0 ramp 到 1 | Huszár 2015 指出它是 biased estimator，目标函数不一致 |
| 2015 | MIXER (Ranzato) | 前期 teacher forcing，后期切到 REINFORCE 优化序列级 reward | RL 方差大，reward 稀疏 |
| 2016 | Professor Forcing | 用 GAN 让 student-generated trajectory 在判别器看来"长得像"teacher trajectory | GAN 训练不稳 |
| 2019 | He et al. *Exposure bias vs self-recovery* | 反向质疑：实验显示模型其实有一定的"自我恢复"能力，exposure bias 没那么严重 | 仅在中等长度任务上成立，long-CoT 时代被反驳 |
| 2020 | ImitKD (Lin) | 在 KD 里引入 mixed teacher/student data | 是 GKD 的特例 |
| **2023** | **GKD (Agarwal)** | 把 KD 重新表述成 DAGGER：**学生自走 + 教师在每个 token 上给 log-prob** | **现代 OPD 的标准范式** |
| **2023** | **MiniLLM (Gu)** | 直接用 sequence-level reverse KL + REINFORCE | 训练稳定性是后续工作主要修复对象 |
| 2024 | SKD (Xu) | **interleaved sampling**：学生提议 token，教师在低质量处接管（speculative-decoding 思路） | 早期是 SFT、后期是 OPD 的自然过渡 |
| 2025+ | OPD 全面工业化 | Thinking Machines / Qwen3 / Gemma / DeepSeek-V3.2 | 见 §3.5、§4 |

**关键里程碑**：2023 年 GKD 之后，社区基本统一了认识 —— **解决 exposure bias 的最自然方法不是给 SFT 打补丁，而是把整个训练目标改写成 on-policy imitation learning**。OPD 是这条认识链 13 年的终点。

#### I. 一个 2019 年的争议：exposure bias 真的有那么严重吗？

**He et al. 2019** (*Exposure Bias versus Self-Recovery: Are Distortions Really Incremental for Autoregressive Text Generation?*) 用对照实验质疑了 §D 的指数衰减叙事：他们发现在某些 NMT 任务上，**模型有一定的 self-recovery 能力** —— 即便 prefix 里被注入了人工噪声，模型仍能"绕回正确轨道"，错误并不像理论 bound 那样指数累积。

这个 paper 在 2019–2022 之间是 exposure bias 文献里的一个反向声音。**但 2023 后的 long-CoT reasoning、multi-turn agent、tool use 场景把它的论点反驳了**：
- He et al. 实验的序列长度 $T$ 都在 30–50 之内，short-text 场景下 self-recovery 还来得及；
- 一旦 $T$ > 几百（数学推理链）、$T$ > 几千（多轮对话），self-recovery 不再够 —— 这正是 Qwen3 / DeepSeek-R1 / Thinking Machines 报告 OPD 显著优于 SFT 的场景。

**结论**：exposure bias 在短文本任务上不致命，但**在 long-horizon / multi-turn 任务上就是个核心痛点**。这恰好是 LLM 时代的主战场，也是为什么 OPD 在 2023 之后才被全面采纳。

#### J. 怎么诊断你的模型是不是被 exposure bias 拖累

实操中识别 exposure bias 的几个症状：

1. **长度衰减曲线**：把推理序列按长度分桶，看 task-level 准确率随长度的曲线。如果曲线在 $T$ 增大时**陡降**（不是温和下降），多半是 exposure bias 在咬人。
2. **Self-BLEU / repetition 异常**：模型在长序列后段开始重复或"卡壳"，是典型的 OOD context → 进入退化分布。
3. **Hallucination 在序列后段集中**：早段事实正确率高、后段集中崩坏。
4. **Teacher-forced vs free-running 困惑度差距大**：用 teacher forcing 跑 perplexity 很好看，free-run 生成 perplexity 高很多。差距越大，exposure bias 越严重。
5. **多轮对话中，越后面的 turn 准确率越低**（你的政务"边聊边办"项目里如果 Phase 7 评估发现这个，就是经典 exposure bias 信号）。

#### K. OPD 怎么"解"它：

回到 §1.2 末尾那个"best of both worlds"：

```diagram
       ╭────────────────────────────╮
       │ SFT (Teacher Forcing):     │
       │  context 来自 p_data       │ ← 只学了"漂亮 prefix"上的行为
       ╰────────────────────────────╯
                    │
                    │  推理时 context 来自 p_θ
                    │  → 进入 OOD state → 崩
                    ▼

       ╭────────────────────────────╮
       │ OPD (On-Policy):           │
       │  context 来自 p_θ          │ ← 学到的就是"自己会进入的 state"
       │  教师在 p_θ 上给 per-token │ ← 加上稠密 token-level 信号
       │  reverse KL                │
       ╰────────────────────────────╯
                    │
                    │  推理时 context 还是 p_θ
                    │  → 训练和推理的 state 分布相同
                    ▼
              没有 covariate shift
              → 没有 exposure bias
```

**核心操作就一条**：把训练时学生看到的 context 从 ground truth 换成学生自己 sample 出来的。这一条同时关掉了 exposure bias 的所有路径 —— 因为根据 §C 的定义，**只要训练 context = 推理 context，gap 就消失了**。

但 OPD 还多做了一步：在学生自己的 context 上，仍然让教师给每个 token 的密集监督（log-prob → reverse KL）。这就把 RL 的稀疏 reward 问题也顺手解决了。**这就是为什么 OPD 被称为 "best of both worlds"**：on-policy 解决 exposure bias，per-token 教师监督解决 sparse reward。

#### L. 给本项目（agentic-gov）的具体含义

你的政务"边聊边办"是典型的 **multi-turn + long-horizon** 任务（最多 ~10 turn，每 turn 可能数百 token，整 episode 几千 token），是 exposure bias 的"高风险区"。具体表现可能是：

- SFT 后的 Agent 在前 2–3 turn 表现正常，但**走到第 5+ turn 后开始幻觉、丢 slot、忘记之前的 verification 结果** —— 这是经典 exposure bias 信号；
- 一旦某个工具调用因 precondition 失败，agent 进入"它没在 SFT 训练里见过的 error recovery context"，可能会反复重试同一个错误 call，或者直接放弃；
- Phase 7 的 eval bucket 里 "API-failure" 和 "recovery success rate" 两个指标如果显著低于 happy path，就是 exposure bias 在咬。

**你的 GRPO 主路径其实就在解决这个问题**：on-policy rollout 让 Agent 在自己产生的 error context 里被训练。所以**严格说，你的 RL 部分已经在对抗 exposure bias** —— OPD 只是它的另一个亲戚（同样 on-policy，但用 reverse KL 而不是 sandbox reward 作监督）。

这也回到了 [on-policy-distillation-applied-to-this-project.md](on-policy-distillation-applied-to-this-project.md) §3 的判断：你的项目**不需要 OPD 来解 exposure bias**（GRPO 已经解了），OPD 在你这里的合理用法是 §4.A 的"自蒸馏防退化"，跟 exposure bias 是两件事。

---

## 2. 数学与方法学：from forward KL to reverse KL

### 2.1 三种 loss 的本质区别

记 $p_T$ 为教师在 token 位置的分布，$p_\theta$ 为学生分布。

- **SFT / 经典 KD**：在**固定数据集** $y \sim p_T$ 上最小化
  $$D_\text{KL}(p_T \| p_\theta) = \mathbb{E}_{y \sim p_T}\bigl[\log p_T - \log p_\theta\bigr]$$
  这是 **forward KL**，mode-covering，学生被迫覆盖教师的所有 mode，容易在低概率区域被"撑开"，产生幻觉。
- **On-policy KD（GKD λ=1 / Thinking Machines 的方案）**：在**学生采样的轨迹** $y \sim p_\theta$ 上最小化
  $$D_\text{KL}(p_\theta \| p_T) = \mathbb{E}_{y \sim p_\theta}\bigl[\log p_\theta - \log p_T\bigr]$$
  这是 **reverse KL**，mode-seeking，学生会集中到教师认为高概率的那一支行为上。
- **MiniLLM 路线**：sequence-level reverse KL，通过 REINFORCE / policy gradient 求导。

### 2.1.1 深入：为什么"换一下 KL 方向"就会变出 mode-covering 与 mode-seeking 两种学习模式

> 这是 §2.1 三种 loss 公式背后**最常被一句话带过、但其实是整个 OPD 故事核心**的事情。本节从离散数字 → 几何直觉 → 容量受限 → LLM 实际语义，五层把它讲透。

#### A. 先把两个公式拆开看：期望是谁的，求和被谁加权

KL 散度的定义是
$$
D_\text{KL}(P \,\|\, Q) \;=\; \mathbb{E}_{x \sim P}\!\Bigl[\log \frac{P(x)}{Q(x)}\Bigr] \;=\; \sum_x P(x) \,\log \frac{P(x)}{Q(x)}
$$

**关键观察**：求和里的每一项被 $P(x)$ **加权**。也就是说 —— 哪里 $P$ 大，哪里就在 loss 里有发言权；哪里 $P$ ≈ 0，哪里就被无视。

把 $P$ 换成 $Q$（也就是 reverse KL）后变成
$$
D_\text{KL}(Q \,\|\, P) \;=\; \sum_x Q(x) \,\log \frac{Q(x)}{P(x)}
$$

求和现在被 $Q(x)$ 加权 —— 哪里 $Q$ 大才有发言权。

**这一处差别看似无害，但它决定了"谁在监督谁"**：

- Forward KL：教师 $P$ 在监督学生 $Q$。教师把目光放在 *"我自己经常去的地方"*，看你（$Q$）在那里给的概率够不够。
- Reverse KL：学生 $Q$ 在被自己的行为反过来约束。loss 把目光放在 *"学生自己想去的地方"*，问 *"教师在那里也认可吗？"*

#### B. 不对称性来自 log：每种 KL 都有一个"不能容忍"的方向

把 $\log(P/Q)$ 的渐近行为列出来：

| 情形 | $\log\dfrac{P(x)}{Q(x)}$ 的值 | 在 forward KL 里乘以 $P(x)$ 是 | 在 reverse KL 里（把 $P,Q$ 角色对调）乘以 $Q(x)$ 是 |
|---|---|---|---|
| $P(x)>0$，$Q(x)\to 0$ | $+\infty$ | **$P(x)\cdot\infty = +\infty$** ← 爆炸 | $0 \cdot \log(0/P) = 0$（用 $0\log 0 = 0$ 约定）→ 不惩罚 |
| $P(x)\to 0$，$Q(x)>0$ | $-\infty$ | $0 \cdot (-\infty) = 0$ → 不惩罚 | **$Q(x)\cdot \log(Q/0) = +\infty$** ← 爆炸 |
| $P(x)\approx Q(x)$ | $\approx 0$ | $\approx 0$ | $\approx 0$ |

**整理成两条"禁律"**：

- **Forward KL `KL(P‖Q)` 禁止 "P 有但 Q 没有"** —— 如果 $P$ 在某 mode 上有概率而 $Q$ 在那里是 0，无穷大惩罚。所以 $Q$ **必须 cover 住 $P$ 的整个支集**（叫 *zero-avoiding* 或 *mass-covering*）。
- **Reverse KL `KL(Q‖P)` 禁止 "Q 有但 P 没有"** —— 如果 $Q$ 在某 mode 上有概率而 $P$ 在那里是 0，无穷大惩罚。所以 $Q$ **必须躲在 $P$ 的支集里**（叫 *zero-forcing* 或 *mode-seeking*）。

注意一个微妙但极关键的事：**reverse KL 允许 $Q$ 在 $P$ 的某个 mode 上变成 0** —— 因为 $0 \cdot \log(0/P) = 0$，不算违反禁律。这就是 reverse KL "**容许学生放弃覆盖教师的某些 mode**"的数学根源。Forward KL 没有这种容许 —— 它不准 $Q$ 在 $P$ 的支集内的任何地方变 0。

#### C. 跑一组真实数字：2 个 token 上的极端情形

抽象的直觉用具体数字最好验证。设词表只有两个 token $\{A, B\}$，教师 $P = [0.4, 0.6]$（B 是主 mode）。我们看学生 $Q$ 在 4 种典型选择下，两种 KL 各是多少：

| 学生 $Q$ | 含义 | $D_\text{KL}(P\|Q)$（forward） | $D_\text{KL}(Q\|P)$（reverse） |
|---|---|---|---|
| $[0.4, 0.6]$ | 完美匹配 | $0$ | $0$ |
| $[0.5, 0.5]$ | "摊开"覆盖 | $0.4\log\frac{0.4}{0.5}+0.6\log\frac{0.6}{0.5}\approx \mathbf{0.020}$ | $0.5\log\frac{0.5}{0.4}+0.5\log\frac{0.5}{0.6}\approx 0.020$ |
| $[1.0, 0.0]$ | 单 mode 选 A（次要 mode） | $0.4\log\frac{0.4}{1}+0.6\log\frac{0.6}{0}=$ **$+\infty$** | $1\log\frac{1}{0.4}+0\log\frac{0}{0.6} \approx \mathbf{0.916}$（有限） |
| $[0.0, 1.0]$ | 单 mode 选 B（主要 mode） | $0.4\log\frac{0.4}{0}+\dots=$ **$+\infty$** | $0\log\frac{0}{0.4}+1\log\frac{1}{0.6}\approx \mathbf{0.511}$（有限） |

**看这张表里的两件事**：

1. **Forward KL 爆炸了**：只要 $Q$ 在 $P$ 有支集的地方变 0，loss = $+\infty$。所以 forward KL 优化时**绝对不会让 $Q$ 塌成单 mode** —— 它必须摊开。
2. **Reverse KL 没爆炸，反而偏好聚焦主 mode**：在 reverse KL 下
   - 完美匹配最佳 (0)；
   - "摊开覆盖" (0.020) 跟最佳很接近；
   - **但如果被迫只能选单 mode，它会选 $[0,1]$（主 mode B，loss 0.511）而不是 $[1,0]$（次 mode A，loss 0.916）**。

第 2 点尤其重要：**reverse KL 是有"主 mode 偏好"的** —— 在容量受限时，它倾向于把所有概率塞给教师的最大 mode。这就是它叫 mode-seeking 的本意。

#### D. 几何直觉：把双峰高斯用单峰高斯去拟合

KL 文献里最经典的演示：教师 $P$ 是双峰高斯（两个相距较远的山头），学生 $Q$ 只能是**单峰高斯**（容量受限）。

```diagram
教师 P (双峰)：
                ╭─╮             ╭─╮
              ╭─╯ ╰─╮         ╭─╯ ╰─╮
            ╭─╯     ╰─╮     ╭─╯     ╰─╮
       ─────╯         ╰─────╯         ╰─────
            mode A              mode B

Forward KL 最优 Q (mode-covering)：       Reverse KL 最优 Q (mode-seeking)：
              ╭──────╮                                            ╭─╮
            ╭─╯      ╰─╮                                        ╭─╯ ╰─╮
          ╭─╯          ╰─╮                                    ╭─╯     ╰─╮
       ───╯              ╰───                       ─────────╯           ╰─────
       Q 摊开横跨两个 mode                       Q 收缩到其中一个 mode（通常是较大的）
       两个 mode 都"覆盖到了"                    完全放弃另一个 mode
       但 mode 之间的"低谷"被 Q 给           "宁可漏一个，也不在低谷里乱给概率"
        了不该有的概率（hallucination）
```

为什么会这样？回到 §B 的禁律：

- Forward KL 禁止 $Q$ 在 $P$ 的支集里变 0 → $Q$ 必须同时罩住 mode A 和 mode B → 只能拉到中间摊开（**结果：在两个 mode 中间的"低谷"区域，$Q$ 给了很高的概率，但 $P$ 在那里其实概率很低**。这就是 *"教师并不会输出的话，学生学会了说"* —— Gudibande 2023 *False Promise* 论文里观察到的现象就是这个）；
- Reverse KL 禁止 $Q$ 在 $P$ ≈ 0 的地方有概率 → $Q$ 不敢去两个 mode 之间的低谷 → 只能塌到其中一个 mode 上，专精它 → 选哪个？选 $P$ 最大的那个（C 节数字已经验证）。

#### E. 容量受限是 mode 行为分化的"必要前提"

这是一个常被忽略的细节：**当学生容量充分时，两种 KL 的最优解都是 $Q = P$，没有差别**。

只有在 $Q$ 受参数家族限制（比如必须是单峰高斯、或 LLM 学生的层数/参数量不够、或 LoRA rank 太小）**无法完美等于 $P$** 时，两种 KL 的优化方向才分化：

- Forward KL 在"摊开覆盖" vs "塌一个 mode"之间，**只允许摊开**（塌一个 mode 是 $\infty$ loss）；
- Reverse KL 在"摊开覆盖" vs "塌一个 mode"之间，**两者都允许，且常常偏好塌一个**（因为塌主 mode 的有限 loss 比"四不像式摊开"的 loss 可能还小）。

这就解释了为什么在 LLM 蒸馏文献里，**只有学生模型比教师小的时候**（120M ← 1.5B、7B ← 70B 这种），mode-covering 和 mode-seeking 的差别才显眼。

#### F. 回到 LLM：什么是这里的 "mode"？

LLM 里的 $P$ 和 $Q$ 是在词表上的概率分布。"mode" 在两个 scale 上都出现：

##### Token 级 mode

教师在某个 context 后面，可能对 10 个不同的下一个 token 都给非零概率（比如教师写到 "今天天气" 后，"很好 / 不错 / 还行 / 晴朗 / 真好 / ..." 都是合理候选，假设各 0.1 概率）。学生容量不够，只能集中给少数几个 token 概率。

- Forward KL 的学生：被迫给所有 10 个候选都分一些概率（mode-covering）→ 输出多样性高，但每个候选概率都不高 → 采样出来容易"四不像"或者**插入教师没说过的低概率词**（hallucination）；
- Reverse KL 的学生：会塌到 1–2 个候选上（比如全押"很好"）→ 行为更聚焦、更确定 → 但 diversity 下降。

##### 序列级（trajectory 级）mode

教师在某道数学题上可能有两种合理解法（mode 1: 代数法、mode 2: 几何法），各 50% 概率写出来。学生容量受限：

- Forward KL 学生：被迫学一个 *"代数 + 几何的平均"* —— 听起来很可怕，实际上确实就是这样：会写出一段半代数半几何的混合推理，两边都做不对（这就是 GKD 论文里 *student under-specification* 的核心案例）；
- Reverse KL 学生：选其中一种解法专精，那一种解法做对的概率反而比 forward KL 学生高。

**这就是为什么 OPD 在容量受限的"小模型学大模型"场景下效果显著**：它允许学生**放弃覆盖教师的所有 mode**，专精到它学得动的那一支。在小模型上，mode-covering 是个**陷阱**（什么都想学结果什么都没学好），mode-seeking 是个**美德**（选一条做精）。

#### G. 一张图总结：每种 KL 的"画风"

```diagram
Forward KL (KL(P‖Q))                Reverse KL (KL(Q‖P))
─────────────────────────           ─────────────────────────
被 P 加权，看 P 的视角              被 Q 加权，看 Q 的视角
"教师监督学生"                       "学生在自己的行为上被约束"

禁律：Q 不准在 P 的支集里变 0       禁律：Q 不准在 P=0 的地方有概率
后果：Q 必须 cover 所有 P 的 mode    后果：Q 可以放弃部分 mode，
      → mode-covering                       聚焦剩下的
                                            → mode-seeking

容量充足时：→ Q = P，无差别          容量充足时：→ Q = P，无差别
容量不足时：Q 摊成"四不像"           容量不足时：Q 塌到主 mode 专精

LLM 行为：高 diversity、有             LLM 行为：低 diversity、行为
hallucination、风格学到但事实差        聚焦、像专家但创造力低

工程上：SFT-like，固定数据集          工程上：RL-like，需要 student
       上算 cross-entropy 就行              sampling + REINFORCE/IS

代表方法：经典 KD、DistilBERT、         代表方法:MiniLLM、GKD、Thinking
         SFT、Hinton 2015                   Machines OPD
```

#### H. 一句话凝练

> Forward KL 的内涵是 **"$P$ 在哪儿，你 $Q$ 就得也在哪儿"**（不许漏）；
> Reverse KL 的内涵是 **"$Q$ 在哪儿，$P$ 也必须在哪儿"**（不许越界，但允许漏）。
>
> 一个是 *"全勤覆盖型学习"*，一个是 *"专精模仿型学习"*。当学生容量等于教师时两者等价；学生容量不足时，前者把学生培养成 *"什么都说一点的话痨"*，后者把学生培养成 *"只说自己有把握的事的专家"*。OPD 选择 reverse KL，本质是在赌 —— **对一个比教师小的学生而言，"专精一条路"比"摊开覆盖"更有用**。

#### I. 想再深一层？

- **JSD (Jensen-Shannon Divergence)** 是 forward 和 reverse 的对称化：$\text{JSD}(P,Q)=\tfrac{1}{2}D_\text{KL}(P\|M)+\tfrac{1}{2}D_\text{KL}(Q\|M)$，其中 $M=\tfrac{1}{2}(P+Q)$。它"取中间"，行为介于两者之间。GKD 论文里 JSD($\beta$) 把这个权重做成可调的，是不少 OPD 实现的实际默认选择。
- **$f$-divergence** 家族用 $D_f(P\|Q) = \sum P(x) f(Q(x)/P(x))$ 统一所有 KL/JSD/$\chi^2$/TV/Hellinger，不同的凸函数 $f$ 对应不同的 mode 行为。Wen et al. 2023 的 *f-distill* 就是把这个家族系统扫了一遍，发现 total variation 在某些任务上比 KL 都好。
- **Variational Bayes / VAE 的经验也是同一个分歧**：variational inference 默认用 reverse KL（因为可以从 $q$ 上算期望），所以 VAE 的隐变量后验也是 mode-seeking，这是它生成图样本"更像但更模糊单一"的根源之一。Eric Jang 的 [Mode-seeking vs Mode-covering 博客](https://blog.evjang.com/2016/08/variational-bayes.html) 是这条线上最经典的科普文（Thinking Machines 博客也引用了它）。

---

### 2.1.2 与传统 logit 蒸馏的本质区别（FAQ 性质，必读）

> 这是 OPD **最容易被误读**的一点：表面上看，OPD 和"传统基于 logits 的蒸馏"（Hinton 2015、DistilBERT、TinyBERT、经典 SeqKD 的 logit 变体）都是"教师 logit vs 学生 logit"的 per-token KL，看似没差。但实际上两者是**两个不同的算法、解决两个不同的问题**。区别不在「用不用 logit」，而在 **logit 是在哪条 trajectory 上算的**。

#### A. 数学上：就一个采样下标不同，但下游性质全变

记 $p_T, p_S$ 分别是教师/学生在某 token 位置的分布，$y_{<t}$ 是该位置的前缀（context），$y_t$ 是当前位置 token。

- **传统 logit KD（Hinton 2015 / DistilBERT / classical seq-KD）**：在**教师的 trajectory** 上算 KL
  $$
  \mathcal{L}_\text{KD} \;=\; \mathbb{E}_{\,y \sim p_T\,}\!\Bigl[\, D_\text{KL}\bigl(p_T(\cdot \mid y_{<t}) \,\|\, p_S(\cdot \mid y_{<t})\bigr) \,\Bigr]
  $$
  - 期望 $\mathbb{E}_{y \sim p_T}$ 决定了 **context 是教师走出来的**；
  - KL 方向 $\text{KL}(p_T \| p_S)$ 决定了这是 **forward KL，mode-covering**。

- **OPD**：在**学生自己采样的 trajectory** 上算 KL
  $$
  \mathcal{L}_\text{OPD} \;=\; \mathbb{E}_{\,y \sim p_S\,}\!\Bigl[\, D_\text{KL}\bigl(p_S(\cdot \mid y_{<t}) \,\|\, p_T(\cdot \mid y_{<t})\bigr) \,\Bigr]
  $$
  - 期望 $\mathbb{E}_{y \sim p_S}$ 决定了 **context 是学生走出来的**；
  - KL 方向 $\text{KL}(p_S \| p_T)$ 决定了这是 **reverse KL，mode-seeking**。

**就一个字母变了**（$y \sim p_T$ → $y \sim p_S$），但所有下游性质都跟着变。这两个改动各自独立、且常常被一起做，但它们带来的影响要分开看。

#### B. 这一处改动引发的 4 个根本差异

| 维度 | 传统 logit KD | OPD |
|---|---|---|
| **轨迹来自谁** | 教师采样（或固定数据集 / 人写标签） | **学生自己采样**（动态、随训练演化） |
| **学生训练时看到的 context** | 教师走过的"漂亮状态" | **学生推理时会真正进入的状态**（包括自己的错误状态） |
| **KL 方向** | forward KL `KL(p_T ‖ p_S)`，**mode-covering** | **reverse KL `KL(p_S ‖ p_T)`，mode-seeking** |
| **训练动力学** | 静态数据集上的 SFT-like 监督学习，一个 epoch = 把数据过一遍 | **imitation learning / RL 风格**，需要 rollout + REINFORCE 或 stop-gradient + sampling |

下面挨个详解这 4 条为什么会让最终模型行为差很多。

##### B.1 解决的根本问题不同：**compression vs exposure bias**

- **传统 KD 解决的是"参数压缩"**：把大模型的输入-输出映射塞进小模型，**不假设学生会"漂出去"**。在 BERT / 图像分类这种 single-step inference 任务上完全没问题，因为每次 forward 都是独立的 —— 推理一次就出结果，没有"自己生成的 prefix 影响下一步"的问题。
- **OPD 解决的是"自回归 exposure bias"**：autoregressive LM 在推理时每一步 $y_t$ 的输入 $y_{<t}$ 是**自己之前生成的**。学生一旦走错一步，就进入它训练时**从来没见过**的状态空间，error compounding 直到序列结束。传统 logit KD 不解决这个，因为学生在训练时**只见过教师的"漂亮状态"**。

**直观对比**：

```diagram
任务："教学生解一道数学题"

传统 logit KD（teacher trajectory）:        OPD（student trajectory）:
  教师 step1 →  对 ─► 学生对齐 logit          学生 step1 → 错（教师从来没写过这个 token）
  教师 step2 →  对 ─► 学生对齐 logit          学生 step2 → 在错的基础上继续错
  教师 step3 →  对 ─► 学生对齐 logit          教师在"学生这条错路上的每个 token"打分：
  ...                                           "你在 step1 不该这样写"
  教师 final →  对 ─► 学生对齐 logit          学生学会"从我自己犯的错里恢复"
```

传统 KD 教出来的学生**在它自己的错误状态上完全没接受过训练** → 推理时一旦出错，行为完全不可控；OPD 教出来的学生**专门在自己会进入的状态上接受教师指导** → 推理时如果走偏，已经被训练过"在这种偏离状态下应该怎么回到正轨"。

这正是 Agarwal et al. 2023 (GKD) 论文里把这件事 reframe 为 **imitation learning with interactive expert**（DAGGER 范式）的原因 —— autoregressive LM 在推理时本质上是一个 sequential decision process，跟机器人控制、强化学习是同一类问题，而不是分类任务。

##### B.2 几何上的差别：**mode-covering vs mode-seeking**

- **Forward KL `KL(p_T ‖ p_S)`** 对 $p_S(y) \approx 0$ 但 $p_T(y) > 0$ 的 token 给**巨大惩罚**（$\log[p_T/p_S] \to +\infty$）→ 学生被迫**覆盖**教师的所有 mode → 在容量不够时把概率摊薄到所有教师认为可能的 token → 产生 hallucination 和"教师风格的胡说"（Gudibande 2023 的 *False Promise of Imitating Proprietary LLMs* 实证：学生学到了教师的 confidence 和 style，但**没学到事实正确性**）。
- **Reverse KL `KL(p_S ‖ p_T)`** 对 $p_S(y) > 0$ 但 $p_T(y) \approx 0$ 的 token 给惩罚 → 学生**避免去那些教师不会去的地方** → mode-seeking → 在容量受限时**选一个教师认可的 mode 走专精**，行为更聚焦、更"像专家"，但 diversity 会下降。

**这两条性质跟"用不用 logit"无关，是 KL 方向选择的几何后果。** 但 reverse KL 在传统 off-policy 设定下**很难实现** —— 期望 $\mathbb{E}_{y \sim p_S}$ 里的 $p_S$ 正在被训练（gradient 流过这个采样），需要 REINFORCE 或类似 trick。所以**历史上 logit KD 几乎清一色用 forward KL**，不是因为它更好，而是因为它工程上简单。**OPD 这个 framing 是让 reverse KL 变得"工程上可行"的关键** —— 一旦你把它写成 imitation learning / RL 问题，REINFORCE / importance sampling / stop-gradient 这些工具都能套上来。

补充：MiniLLM (Gu et al. 2023) 走的是 sequence-level reverse KL + 完整 REINFORCE（梯度通过 sampling，方差大但理论干净）；GKD / Thinking Machines 走的是 token-level reverse KL + stop-gradient on sampling（简单、稳，但严格说是有偏的）。两者都属于 OPD 家族，区别只在 reverse KL 的求导技术。

##### B.3 训练动力学完全不同：**static SL vs dynamic imitation/RL**

- **传统 logit KD = 监督学习**：固定数据集（教师事先生成好），一个 epoch = 把所有 `(input, teacher_logits)` pair 过一遍。可以预计算并缓存 teacher logits、可以多机数据并行、batch 大小不受约束、能用所有 SFT 优化技巧（AdamW + cosine LR + label smoothing 等）。基础设施跟 SFT 完全一样。
- **OPD = imitation learning / RL**：每个 training step 的循环必须是
  ```
  1. student.forward + sample      → 拿到 trajectory + sampled_logprobs
  2. teacher.forward(trajectory)   → 拿到 teacher_logprobs
  3. compute reverse_kl per token  → 作为 per-token advantage
  4. importance-sampling loss → backward
  ```
  **数据是动态变化的**：学生越训越好，自采样的轨迹分布也在演化，所以"训练分布"本身在动。这也是为什么 OPD 在工程上**长得像 RL 而不像 SFT** —— 用 importance sampling loss、需要 rollout buffer、能用 partial trajectory、可以用 RL 框架（GRPO / PPO infra）直接跑（Thinking Machines 在 Tinker 上做到"对 RL 脚本一行改动"，HuggingFace TRL 的 `GKDTrainer` 也是从 SFTTrainer 派生但加 teacher sampling 循环）。
- **副作用**：OPD 的 wall-clock per-step **比 SFT 慢**（多了一次教师 forward + 学生 sample），但 **per-step 的信息量更大**，所以总 step 数往往少一个数量级（Thinking Machines: 9–30× FLOPs 节省）。

##### B.4 实证后果：数据效率天差地别

Thinking Machines 博客里的几个对比数字，**都是上面这三条差异共同产生的后果**，而不是因为 loss 公式不同：

| 指标 | 传统 off-policy KD (SFT-2M) | OPD |
|---|---|---|
| 达到 AIME 70% 所需 prompts | ~2M prompts | **~77K prompts × 4 samples** |
| FLOPs 节省 | 1× baseline | **9–30×**（取决于是否需要算教师 sample 成本） |
| 同 prompt 多 epoch | 容易 memorize 答案、过拟合 | reverse KL 是**分布匹配**，不是答案 memorization → **可以多 epoch 不退化**（极端案例：单 prompt × 20 step × 256 rollouts 也能逼近教师 AIME 成绩） |
| 长序列上的 compounding error | 严重 | 显著缓解 |
| 解决 exposure bias | ❌ | ✅ |
| Train infra 复杂度 | 同 SFT | 同 RL（需 rollout buffer + teacher logprob 服务） |

#### C. 但是！它们有共同点（这正是容易混的地方）

- **两者都用了教师 logit**（不像 DeepSeek-R1-Distill 那种纯 SeqKD 只用 teacher token），所以 monitoring 起来都是"per-token KL"曲线，**长得很像**；
- **两者教师都只需要 forward pass**（不需要反传），所以教师服务接口都长成 `compute_logprobs(trajectory)`；
- **两者都属于"白盒蒸馏"家族**（需要教师 logit 访问），跟黑盒 SeqKD（只拿教师生成的文本做 SFT）区分开；
- **当 GKD 的 `lmbda` (student data fraction) → 0 时，OPD 形式上退化成传统 logit KD**。GKD 论文 (Agarwal 2023) 的"统一框架"贡献就是这一点：在 (loss type) × (data source) 二维表里，**传统 KD 和 OPD 是同一族算法的两个端点**，中间的 `lmbda ∈ (0, 1)` 是 mixed-policy 变体。

GKD 二维表回顾：

```
                     Data source (student fraction λ)
                  ┌────────────────────────────────────────┐
                  │  λ = 0         λ ∈ (0,1)      λ = 1   │
                  │  教师轨迹       混合轨迹       学生轨迹 │
 ┌────────────────┼────────────────────────────────────────┤
 │ Forward KL     │ 经典 logit KD  ImitKD (Lin 2020)       │ ← 历史上的主路径
 │                │ (Hinton 2015) (λ=0.5, F-KL)            │
 ├────────────────┼────────────────────────────────────────┤
 │ Reverse KL     │ (理论上可     混合 reverse  MiniLLM /  │ ← OPD 的现代形态
 │                │  能,实际罕用) KL            on-policy  │
 │                │                             GKD (λ=1)  │
 ├────────────────┼────────────────────────────────────────┤
 │ JSD(β) /       │ f-distill    GKD 默认       Thinking  │
 │ Skew KL        │ (Wen 2023)   (λ=1, JSD)    Machines   │
 └────────────────┴────────────────────────────────────────┘
```

**所以严格说**：传统 logit KD 是 GKD 二维表的左上角 cell，OPD 是右下角 cell。**叫它们"差不多"是把整个表压成一个点 —— 公式形状相似不代表算法相同**。

#### D. 为什么这件事过去 10 年没人做？—— 历史背景

传统 logit KD（Hinton 2015 起）兴起的年代，主流任务是 **classification / single-step prediction**（图像分类、BERT 的 MLM）：
- 没有 trajectory 的概念 → 不存在 exposure bias → 没有 on-policy 的需求；
- $p_S$ 不会"自己进入未见过的 state" → 在固定数据集上算 forward KL 就够用；
- 工程上 forward KL 简单（不涉及 sampling 梯度）→ 默认就选它。

到了 autoregressive LM 时代（2018+ 的 GPT 系），人们直接把传统 logit KD 搬过来用（DistilBERT、DistilGPT2、TinyBERT 都是这个套路），**几年时间里没人意识到** "教师 trajectory 上算 forward KL" 在自回归任务上有结构性 bug：
- 这个 bug 在短文本任务（QA、单句翻译）上不显眼；
- 在长文本生成（reasoning chain、多轮对话）上才暴露成 compounding error；
- 直到 2023 年同时期出现 GKD (Agarwal) 和 MiniLLM (Gu)，才把这件事的诊断（exposure bias + forward KL 不适合生成任务）和解药（on-policy sampling + reverse KL）一起讲清楚。
- 工业上的全面采纳到 2024–2025 才发生：DistiLLM (Ko 2024) 解决了稳定性、Qwen3 (2025) 在大规模上验证了 1/10 RL 成本、Thinking Machines (2025-10) 把它"民主化"。

换句话说：**OPD 不是"在 logit KD 上加了点东西"，而是把 KD 这件事在自回归 LM 上重新表述了一遍**。

#### E. 一句话总结

> **传统 logit KD = "在教师走过的路上比对师徒每一步的分布"**
> **OPD = "在学生自己走的路上比对师徒每一步的分布"**
>
> 数学表达式上换了一个采样下标，几何上从 mode-covering 变 mode-seeking，工程上从监督学习变 RL，理论上从 supervised compression 变 imitation learning，**实际上解决的是两个根本不同的问题**（参数压缩 vs 自回归 exposure bias）。**OPD 不是"更精致的 logit KD"，而是把 KD 重新表述成了 imitation learning / RL 问题**。这也是为什么它能塞进 GRPO 的代码框架（一行改 advantage = -reverse_kl），而传统 logit KD 塞进 SFTTrainer 就完事了 —— 它们的基础设施同构关系跟它们的算法本质是一致的。

#### F. 给本项目的影响

回到 agentic-gov 这个项目的语境：
- 你的 GRPO 主路径**本质上就在做 on-policy learning**，只不过 reward 来自 sandbox 而不是 teacher 的 reverse KL；
- 所以 Phase 6.5 接 OPD 的时候，复用 ART 的 rollout + advantage 机制是天然的，**不需要换基础设施**；
- 但**不要把它当成"再来一轮 SFT"** —— 数据循环、loss 形式、稳定性 trick（importance sampling clip 等）都跟 SFT 不同，更像在跑一个 reward 是 `-reverse_kl` 的 GRPO；
- 如果你以前对"distillation = SFT-on-teacher-data"有印象，看到 OPD 文献时**不要套用 SFT 的直觉**（比如"多 epoch 就过拟合"、"数据量越多越好"），它的训练动力学更接近 RL。

### 2.2 Reverse KL 的几个好性质（Thinking Machines 强调）

1. **Unhackable**：reward = -KL，当且仅当学生行为等同教师时为 0；不会像 reward model 那样被 hack；
2. **Mode-seeking**：在学生能力有限时，强制聚焦到一种"好"行为，而不是把概率摊薄到多个次优；
3. **降低 exposure bias**：训练分布即推理分布；
4. **能用 RL 基础设施直接实现**：把 advantage 设为 `-reverse_kl`，调用 importance-sampling loss 即可（Thinking Machines 的实现可以做到对 RL 脚本"一行改动"）。
5. **不需要等 rollout 跑完**：可以用 partial trajectory，省算力。
6. **教师只需 forward pass**：只调用 `compute_logprobs(trajectory)`，不需要反传，比 RL 的 reward model 还便宜。

### 2.3 GKD 的统一框架（Agarwal et al. 2023, ICLR 2024）

GKD 把以上所有方法纳入一个二维设计空间：

```
Loss 形式 ─┬─ 数据来源（student fraction λ）
           │
─────────────────────────────────────────
Forward KL  | λ=0: 经典 KD     | λ=1: On-policy KD
Reverse KL  | (off-policy 少用) | MiniLLM-like
JSD(β)      | β ∈ [0,1] 可调   | β 任意
Total Var.  | f-distill 的特例 | ImitKD 的特例
```

`GKDTrainer`（HuggingFace TRL）就是按这个二维表来配置的：

- `lmbda` = student data fraction（GKD 的 λ），论文与 HF 都建议 `lmbda=1.0`（纯 on-policy）；
- `beta` = JSD 的混合系数，0 → reverse KL，1 → forward KL，0.5 → 对称 JSD。
- TRL 的实验观察：on-policy data 越多（`lmbda` 越高）越好，但最优 `beta` 任务相关。

---

## 3. 学术脉络（按时间和方法分类）

### 3.1 起点：模仿学习里的 DAGGER（Ross et al. 2010）

OPD 的思想血统来自 imitation learning。DAGGER 的核心循环是：
1. 用当前策略走一条轨迹；
2. 让"专家"在这条轨迹上给标签；
3. 把新数据加入训练集，重新训学生；
4. 反复迭代。

这就是 GKD/OPD 的雏形：**采样用学生策略，标签用教师**。

### 3.2 LLM 时代的两个起手式（2023）

| 论文 | 主要贡献 | 关键技术 |
|---|---|---|
| **Agarwal et al. 2023 (GKD)** | 把 on-policy KD 从 imitation learning 引入 autoregressive LM；提出统一的 divergence × data-source 框架 | 学生自采样 + 任意 f-divergence；T5 / GSM8K / XSum / WMT 实验 |
| **Gu et al. 2023 (MiniLLM)** | 第一次系统论证 reverse KL 在 LLM KD 中的优越性；用 policy gradient（REINFORCE）求 sequence-level reverse KL | 120M ~ 13B 模型；强调 long-text 生成、calibration 更好 |

两者并发出现，方法上互补：GKD 偏 token-level 更稳，MiniLLM 偏 sequence-level，更接近 RL 视角。两篇都进 ICLR 2024。

### 3.3 2024：稳定性与教师-学生 gap

| 论文 | 核心问题 | 解法 |
|---|---|---|
| **DistiLLM (Ko et al. 2024)** | MiniLLM 的 RL 训练不稳定 | **Skew KL**：把 forward/reverse KL 混入一个 $\alpha p_T + (1-\alpha) p_\theta$ 的 mixture，避免除零；on-policy scheduling |
| **Rethinking KL (AKL, Wu et al. 2024)** | F-KL 关注头部、R-KL 关注尾部，哪种好不固定 | 提出 **Adaptive KL**：按 token 局部分布动态混合 |
| **TAID (Shing et al. 2025)** | 教师 >> 学生时 mode averaging 严重 | **Temporally Adaptive Interpolated Distillation**：构造 $P_t = (1-\lambda_t)P_\theta + \lambda_t P_T$，$\lambda_t$ 随训练从 0 → 1，把大 gap 拆成小步 |
| **PromptKD (Kim et al. 2024)** | 同上 capacity gap | 给教师加可训练的 prompt token，让教师产出"学生友好"的分布 |
| **Speculative KD (Xu et al. 2024, ICLR 2025)** | On-policy KD 早期学生采样质量低，教师反馈失真 | **interleaved sampling**：学生提议 token，教师如果觉得不在 top-K 就替换；早期像 SFT，后期像 on-policy；统一 SFT 和 on-policy KD |
| **ULD (Boizard et al. 2024)** | 教师学生 vocab 不同时 logit KD 不能直接做 | **Universal Logit Distillation**：用 Wasserstein/optimal transport 度量 logit 间距离 |

### 3.4 2024–2025：跨 tokenizer 与 RL+KD 融合

跨 tokenizer 这一块已经成为一个独立子方向：
- **ULD (2024)**：optimal transport，统一 cost = 1；
- **MinED (Wan et al. 2024)**：用 edit distance 在词表中找最近 token；
- **MultiLevelOT (Cui et al. 2024, AAAI 2025)**：token-level 和 sequence-level 双 OT；
- **CDM (Chen et al. 2025, ACL Findings)**：先做序列级 span 对齐再做词表级动态映射，对 instruction-following / 代码 / 数学都比 ULD/MinED 强；
- **GOLD / HuggingFace H4 (2025-10)**：把跨 tokenizer 的 ULD + on-policy 合到 TRL 里，"任意一对 HuggingFace 模型都能 OPD"。

RL + KD 融合：
- **KDRL (2025)**：RL 损失里加上 distillation 项，让小 reasoner 同时享受 RL 的探索和 KD 的稠密信号；
- **LUFFY (Yan et al. 2025)**：在 GRPO 里混入 off-policy 教师 trace（如 DeepSeek-R1）+ on-policy rollout，policy shaping 防止只学习高概率 token；
- **G-OPD (2026)**：on-policy distillation + reward extrapolation 让学生"超越教师"；
- **REOPOLD (2026)**：证明教师-学生 log-likelihood ratio 本身就是一个 token-level reward，把 OPD 和 PPO 统一起来。

### 3.5 2025：Thinking Machines 把它"工程化 + 民主化"

Kevin Lu 在 2025-10 的博客做了三件特别重要的事：
1. **方法上一行改动**：把 RL 里的 KL 正则器换成"对教师的 reverse KL"，不引入新基础设施；
2. **数值上替 Qwen3 复现**：从 SFT-400K 出发，~150 step (~77K prompts × 4 samples) 就在 AIME'24 达到 70%；
3. **指出两个关键应用**：
   - **Reasoning**：相比 SFT-2M，~9–30× 算力节省；
   - **Personalization / 持续学习**：mid-train 在公司内部文档上之后，instruction-following 行为受损；用早期版本的自己当 teacher 做 OPD 可以**完整恢复 IF-eval 表现且不损失新学的知识**。
4. **理论 insight**：
   - "RL 把大部分算力花在 search 而非 learning，找到 strategy 之后 distill 一下就能 7–10× 步数复现 RL 学到的 policy（折算下来 50–100× FLOPs 节省）"；
   - "在自己 sample 上做 SFT 也会退化（因为 finite batch 和真实分布有偏差），on-policy distillation 是真正的 KL=0、不会漂"。

### 3.6 2025–2026 的最新方向（来自 Awesome-LLM-OPD repo）

| 方向 | 代表工作 |
|---|---|
| **自蒸馏 / 无教师** | SPIN（self-play）；Anti-Self-Distillation；ThinkTuning |
| **训练效率** | f-OPD（freshness-aware control 防长 horizon collapse）；PACED；AdaSwitch；fast on-policy distillation from reasoning prefixes |
| **Token 重要性** | SelecTKD（高熵 forking token 权重更大）；AdaKD |
| **黑盒 OPD** | Black-Box On-Policy Distillation (Llama → GPT-5)；ORPO-Distill |
| **多模态 OPD** | VOLD（VLM）、Video-OPD、X-OPD（speech） |
| **稳定性** | Stable On-Policy Distillation through Adaptive Target Reformulation；VESPO；Jackpot（处理 actor-policy 漂移） |
| **数据集 / Long-CoT** | DASD（distribution-aligned sequence distillation）；KEPO |

---

## 4. 工业界实践

### 4.1 Qwen3：strong-to-weak distillation，公开报告 1/10 RL 成本

来自 Qwen3 Technical Report (2025)：
- 对小模型 (0.6B / 1.7B / 4B / 8B / 14B / 32B) 不再独立跑四阶段 post-training，而是**直接从 235B-A22B / 32B 教师 logit 上蒸馏**；
- 表 21 给出了基线对比（数据是博客也引用的那张表）：

| 方法 | AIME'24 | GPQA-Diamond | GPU Hours |
|---|---|---|---|
| Off-policy distillation | 55.0 | 55.6 | — |
| + Reinforcement learning | 67.6 | 61.3 | **17,920** |
| + On-policy distillation | **74.4** | **63.3** | **1,800** |

- Qwen3 同时验证了 distillation 比 RL 不仅**更快**而且**Pass@64 更高**（即不损失探索性）；
- 不过社区也报告（[QwenLM/Qwen3 issue #1799](https://github.com/QwenLM/Qwen3/issues/1799)）：在没有 sentence-level importance sampling/clipping 时 on-policy 会逐渐塌掉，工业实现需要稳定化技巧（这一点 Qwen team 没有完全公开）。

### 4.2 DeepSeek 系列：纯 off-policy SFT 蒸馏的极限示范

DeepSeek-R1 (2025-01) 用 R1 生成 **800K 高质量 reasoning trace**，对 Qwen2.5 / Llama-3 系列模型做 **纯 SFT 蒸馏（不加 RL）**：
- R1-Distill-Qwen-32B：AIME 72.6 / MATH-500 94.3，已经超过 QwQ-32B-Preview；
- R1-Distill-Llama-70B：AIME 70.0 / MATH-500 94.5。

DeepSeek 在论文中明确写：在小模型上**蒸馏 > 从头跑 RL**，因为 32B 上跑 10K step 大规模 RL 仍打不过同等规模的 distill 模型。

DeepSeek-V3.2-Exp 进一步把"specialist distillation"（多个专家模型蒸馏到一个 dense 模型）作为标准流程。

### 4.3 Gemma 2/3：GKD 是默认配方（Rishabh Agarwal 公开说）

GKD 第一作者 Agarwal 在 2025-10 Twitter 上确认：**Gemma 2 / Gemma 3 / Qwen3-Thinking 都用了 on-policy distillation，许多 closed frontier model 大概率也在用**。

Gemma 系列还有一个工程化教训：HuggingFace TRL 的 `GKDTrainer` 文档专门提示，训练 Gemma 时要用 flash-attn2，否则 soft-capping 会让 logits 出现 NaN。

### 4.4 Llama 4：co-distillation（同时训）

Meta 在 Llama 4 (2025) 引入 **co-distillation**：Behemoth (2T) 在训练时实时指导 Scout / Maverick，loss 动态权衡 teacher signal 与 ground-truth label。这本质上是 on-policy + 联合训练的变体。

### 4.5 HuggingFace：从 GKDTrainer 到 GOLDTrainer

| 工具 | 类型 | 关键能力 |
|---|---|---|
| `trl.GKDTrainer` | TRL 1.x experimental | 标准 GKD：teacher/student 同 tokenizer；`lmbda` + `beta` 二维配置 |
| `trl.GOLDTrainer` | HuggingFace H4 2025-10 发布 | **跨 tokenizer**（ULD + hybrid）、支持 LoRA、可与 SFT 串联；社区已在 Qwen3-4B → Qwen2.5-1.5B / Llama-3.2-1B 上复现 0.63/0.56 的 Countdown 准确率 |
| Thinking Machines **Tinker** | API 形式 | 一行改 RL → OPD；提供 [tinker-cookbook/recipes/distillation](https://github.com/thinking-machines-lab/tinker-cookbook/tree/main/tinker_cookbook/recipes/distillation) |
| HuggingFaceTB `trl-distillation-trainer` Space | 演示 | "Distilling 100B+ Models 40× Faster with TRL" |

### 4.6 一个独立公司的真实工业经验：Decagon (2025)

Decagon 在他们的 blog "Why off-policy training isn't enough" 里描述了真实的生产 pipeline：

```diagram
╭───────╮   ╭───────────────────╮   ╭────╮
│  SFT  │──▶│ On-Policy KD      │──▶│ RL │
│ (off) │   │ (teacher scoring) │   │RLVR│
╰───────╯   ╰───────────────────╯   ╰────╯
  奠基       关闭训练-推理 gap    超越教师
```

关键经验：
1. **顺序很重要**：直接对 base model 跑 RL 收敛慢且最终更差；SFT 提供 reasoning 结构的稠密 prior，是后两步成功的前提（DeepSeek-R1 也是同样的"cold-start SFT → RL"经验）；
2. **OPD 比 SFT 在准确率和 steerability 上都更好**，但**OPD 的天花板是教师的天花板**：教师对新出现的类别推理不自信时，学生会继承这个偏差；
3. **RL 才能真正越过教师**，因为它的信号是 verifiable reward 而不是 teacher judgement。

---

## 5. 当前主要问题与解法（按"痛点"组织）

### 5.1 Train-inference 分布不匹配（exposure bias）

- **症状**：SFT 学生在长序列上 compounding error，越走越偏。
- **解法**：GKD / MiniLLM / 所有 OPD 方法的存在理由；进一步 SKD 的 interleaved sampling 在早期教师托住，后期学生自走。

### 5.2 Forward vs Reverse KL 的取舍

- **Forward KL**：mode-covering、收敛快、易稳定，但容易"撑开"低概率区域，产生 hallucination；适合 token-level 任务、教师学生 vocab 相同、学生容量充足。
- **Reverse KL**：mode-seeking、行为更专一，但 RL 风格的梯度方差大，对学生 cold start 敏感；适合 instruction tuning、reasoning、学生容量有限时。
- **混合**：JSD(β)、Skew KL（DistiLLM）、AKL（按 token 自适应）、TAID（按时间自适应）。
- 注意：[ICLR Blog 2025 的复现实验](https://d2jud02ci9yv69.cloudfront.net/2025-04-28-llm-knowledge-distil-157/) 显示在 token-level 上两者差别其实**很小**，重要的是有没有 on-policy 数据。

### 5.3 Capacity gap：教师太强学生学不来

- **症状**：teacher/student 容量比 > 10×，学生发生 mode averaging，把多个教师 mode 糊成一团。
- **解法**：
  - **TAID**：从学生分布慢慢插值到教师分布；
  - **PromptKD**：给教师加 prompt token，产出"学生友好"分布；
  - **Veto**：在 logit space 做 geometric bridge，并对低置信 token 做 gradient veto；
  - **PACED**：在"学生能力前沿"上 self-distillation。

### 5.4 Cross-tokenizer（教师学生词表不同）

- **症状**：不同模型族 vocab overlap 经常只有 10–30%，logit KD 直接失效。
- **解法谱系**：
  - **基于字符相似度**（Fu 2023 / MinED）：用 DTW + edit distance 做 token 对齐；
  - **Optimal Transport**：ULD（uniform cost, Wasserstein）、MultiLevelOT（多粒度 OT + Sinkhorn）；
  - **基于上下文 semantic**：CDM（contextual dynamic mapping，比 ULD/MinED 强 4–12%）；
  - **Likelihood Matching**：Universal Cross-Tokenizer Distillation via Approximate Likelihood Matching (NeurIPS 2025)；
  - **生产化**：HuggingFace **GOLD** 把这些封到 TRL 里。

### 5.5 训练稳定性（importance sampling、clipping、staleness）

- **症状**：OPD 训练到几百 step 时 KL 暴涨、梯度爆炸、reward 崩塌。Qwen3 issue #1799 是公开的复现踩坑案例。
- **解法**：
  - **Sentence-level importance sampling + ratio clipping**（Qwen team 没公开但社区在补）；
  - **VESPO** (2026)：variational sequence-level soft policy optimization；
  - **Jackpot** (2026)：optimal budget rejection sampling 处理 actor-policy 漂移；
  - **f-OPD** (2026)：freshness-aware control，长 horizon 稳定。
- 简易工程化建议：先用小 batch、`lmbda` 不要直接 = 1（可以从 0.5 慢慢拉）、reverse KL clip 在某阈值内。

### 5.6 Cold start：学生太弱时 OPD 启动不了

- **症状**：学生连相关 token 的概率都是 0，reverse KL 学不出梯度。Thinking Machines 在 personalization 实验里明确指出这一点。
- **解法**：
  - **先做 SFT mid-train**（"forward KL adds support"），再切到 reverse KL 做 mode seeking；
  - **SKD**：teacher 早期接管；
  - **TAID/Veto**：用插值分布渐进过渡；
  - **DeepSeek-R1 风格**：先做一波 cold-start SFT 再上 RL。

### 5.7 Continual learning / 灾难性遗忘

- **症状**：mid-train 学新知识，post-train 的 instruction-following / chat 行为退化（Qwen3-8B 上 IF-eval 85% → 45%）。
- **解法**：
  - 在 mid-train 阶段混入 chat 背景数据（Thinking Machines 推荐用学生**自己采样**的 Tulu3 prompt 完成，比用教师采更稳）；
  - 在 mid-train 之后用**早期版本的自己**当 teacher，做 OPD 恢复行为，且不损失新知识（Thinking Machines 的核心实验，IF-eval 恢复到 83%）；
  - "RL's Razor" (Shenfeld et al. 2025) 解释了为什么 on-policy 学习比 off-policy 遗忘更少。
- **一个反直觉的发现**：在自己 KL=0 的样本上做 SFT 也会让 IF-eval 退化 —— 因为 finite batch 的统计涨落把训练拖成事实上的 off-policy。**OPD 永远是真正 on-policy，所以不会退化**。

### 5.8 教师反馈本身就不够好

- **症状**：教师对新 schema / OOD 不自信，学生继承偏差。Decagon 报告里非常明确。
- **解法**：把 OPD 当中间步，**最后一步用 RLVR（reinforcement learning with verifiable reward）**取代教师 judgement。Distillation 的天花板是教师，RL 的天花板是 reward 函数。

### 5.9 数据效率与"一题多刷"

- RL 的一大问题：同 prompt 多 epoch 容易 memorize。
- OPD 因为优化的是教师分布，而不是单一答案，**可以多次复用同一 prompt 不退化**。Thinking Machines 给的极端例子：单 prompt × 20 step × 256 rollouts，照样能接近 teacher 的 AIME 成绩。
- 实用含义：对于"prompt 收集难，但教师便宜"的私有场景，OPD 是数据效率最优解。

---

## 6. 决策框架：什么时候用哪种方法

来自这次综述的几个 source 共同提炼出的实用 decision tree：

```diagram
                         需要把大模型能力搬到小模型？
                                    │
                  ┌─────────────────┼─────────────────┐
                  ▼                                   ▼
        教师有 logit 访问？                       只能调 API（黑盒）
                  │                                   │
        ┌─────────┴─────────┐                        ▼
        ▼                   ▼                 SeqKD / OVD /
   同 tokenizer?         不同 tokenizer        Black-Box OPD
        │                   │                   (2025–2026 新方向)
        ▼                   ▼
   GKD / OPD          ULD / CDM / GOLD
   (TRL/Tinker)       (跨 vocab)
        │
   ┌────┴────┐
   ▼         ▼
学生很弱?   学生中等及以上
   │         │
   ▼         ▼
先 SFT     直接 OPD
mid-train  (Thinking Machines
+ SKD/TAID Tinker 一行改动)
渐进过渡
        │
        ▼
   还需要超越教师? → 串联 RLVR (Decagon / DeepSeek 模式)
```

**几条 Thinking Machines / DistiLLM / Qwen3 都同意的工程口诀**：
1. **能 SFT 就先 SFT 一波**（forward KL 把 support 建起来），再切 reverse KL 做精修；
2. **on-policy data 比 divergence 选择更重要**（`lmbda` 接近 1.0）；
3. **教师的 logprob 计算可以异步 + 大并行**，是 GPU 上 OPD 比 RL 便宜的关键工程点；
4. **prompt 可以反复用**（OPD 的天然优势），不要担心 memorization；
5. **小 batch 起步、加 clipping**，防止 IS 方差爆炸（Qwen3 复现踩过坑）。

---

## 7. 还未解决的开放问题（A Survey of OPD for LLMs, 2026 总结）

1. **OPD 的 scaling law**：教师容量 × 学生容量 × 数据量的最优配比是什么？OPD 的 token efficiency 比 SFT 大几个数量级，但还没有"Chinchilla 式"的清晰曲线。
2. **教师不确定性的处理**：如何让学生既学到教师的高置信知识，又对教师不自信的地方保持开放（uncertainty-aware OPD）？
3. **多模态 OPD**：VLM / 语音 / 视频，目前还非常早期（VOLD / Video-OPD / X-OPD）。
4. **Distillation–RL 闭环**：什么时候在 distill 和 RL 之间切？收敛性能否证明？
5. **自蒸馏的饱和**：纯自蒸馏（无外部教师）会陷入 mode collapse，怎么避免？
6. **黑盒 OPD**：在只能调 API（如 GPT-5）的情况下，怎么尽量近似 reverse KL？目前的 Black-Box On-Policy Distillation (2511.10643) 给了第一个可用方案。
7. **跨 tokenizer OPD 的理论保证**：optimal transport / contextual mapping 都是启发式的，缺乏 KL 等价的理论保证。

---

## 8. 进一步阅读

### 8.1 必读
- [Thinking Machines: On-Policy Distillation (2025-10)](https://thinkingmachines.ai/blog/on-policy-distillation) —— 最易读的入门 + 一行改动的工程示例
- [Agarwal et al. 2023, GKD (ICLR 2024)](https://arxiv.org/abs/2306.13649)
- [Gu et al. 2023, MiniLLM (ICLR 2024)](https://arxiv.org/abs/2306.08543)
- [Qwen3 Technical Report (2025)](https://arxiv.org/abs/2505.09388) —— 工业验证
- [A Survey of On-Policy Distillation for Large Language Models (2026)](https://arxiv.org/abs/2604.00626) —— 综述
- [Awesome-LLM-On-Policy-Distillation (持续更新的论文清单)](https://github.com/nick7nlp/Awesome-LLM-On-Policy-Distillation)

### 8.2 进阶
- DistiLLM (Ko et al. 2024)：稳定性的当代经典
- Speculative KD (Xu et al. 2024, ICLR 2025)：用 interleaved sampling 统一 SFT 和 OPD
- TAID / PromptKD / Veto：capacity gap
- ULD / MultiLevelOT / CDM / GOLD：跨 tokenizer
- LUFFY / KDRL / REOPOLD：OPD + RL 融合
- RL's Razor (Shenfeld et al. 2025)：on-policy 为什么遗忘更少

### 8.3 工程上手
- `trl.GKDTrainer` / `trl.GOLDTrainer` 文档
- HuggingFaceTB `trl-distillation-trainer` Space（演示 100B+ → 小模型 40× 加速）
- Thinking Machines [tinker-cookbook](https://github.com/thinking-machines-lab/tinker-cookbook/tree/main/tinker_cookbook/recipes/distillation)
- microsoft/LMOps/minillm（MiniLLM 官方实现）

---

## 9. 给本项目（agentic-gov）的可能启示

> 这一节是个人 reading-into-our-context 的思考，不是文献结论，请按需采纳。

- 项目里现在的 Stage D / P3 主路径仍是**教师生成 + 学生 SFT**（off-policy）的形态。OPD 视角下，至少有两个低成本可尝试的改动：
  1. **在已有 SFT 之上加一阶段 OPD**：用早期 mid-train 后的 student 自采样轨迹，让 teacher（同 family 的更强模型，例如 32B → 8B）给 per-token reward。Thinking Machines 报告中 SFT-400K → +OPD-77K prompts → AIME 60→70%，性价比远高于再加 SFT 数据。
  2. **personalization 思路用于 IF-eval / persona 恢复**：如果发现 mid-train 之后某些 chat / 指令遵循行为退化，可以用 *早期版本的自己* 作为 teacher 跑一轮 OPD，恢复原行为而不丢新知识。这条对"持续训练 + 不能丢老能力"的政府/审计型任务尤其相关。
- 跨 tokenizer 场景如果存在（例如把 OpenAI/Anthropic 的输出蒸到本地小模型），优先看 **HuggingFace H4 的 GOLDTrainer**，已经把 ULD + hybrid 串好了，且社区已有复现案例。
- 实现层面：Tinker 的"把 RL 框架里的 KL 正则器换成 teacher 的 reverse KL"模式，比从 0 写 OPD 系统快得多；如果项目里已经有 RL/GRPO 基础设施，复用收益最大。

---
