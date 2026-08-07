# Worker brief — P5-T2 lane 3 (`w3_probe`): probe packet + headroom 分析 + SD/DEFF 重估

你是这个 lane 的唯一实现者。这份 brief 是自包含的：不要假设你知道项目历史，也不要假设 orchestrator 的上下文。
凡 brief 未授权的事，一律不做；有疑问就在最终报告里写成"需要 orchestrator 决策"，不要自行扩大范围。

## 0. 一句话任务

把 P5-T2 的 **GPU probe 做成 CPU 侧完全就绪**：交付
（a）一份**冻结的 probe 请求 packet**（任务清单 + 采样/judge 配置 pin + 预算投影 + owner receipt 校验位），
（b）**headroom 分析器**（把 probe 的 per-task K=8 成功数变成逐 cell 的 2–6/8 带分类与难度建议），
（c）**独立 SD/DEFF 重估器 + 预注册再定 n 规则执行器**（绑定既有契约，不重算契约里的数字）。

**你不启动 GPU、不加载模型、不跑 K8、不调 provider。** 你的模块必须在没有 GPU 的机器上跑通全部测试。

## 1. 项目背景（你需要知道的最小集）

- 中文电子政务（公积金）agentic RL 项目。终局动作 3 个：`Finish` / `Escalate` / `FinishWithRefusal`（FWR）；
  任务类型 4 个：`account_balance_query`、`loan_repayment_query`、`withdrawal_for_purchase`、
  `withdrawal_for_rent`。4 × 3 = **12 个 cell**，是评测基元与判定粒度。
- 当前阶段 Plan 030 Stage P5，主线：有效性硬门 → **基线重锚 & 难度校准（= 你这个 T2）** →
  大规模有效任务生成 → 长程 GRPO → 全表面成对评测 → 机械判定。
- P5-T2 的科学目的有两个：
  1. 用 **pre-RL SFT checkpoint-720**（不是任何 RL 后的 checkpoint）在 pilot 任务上跑 **K=8**，
     得到**逐 cell 的基线成功率与 headroom**，据此定后续大规模生成的难度；
  2. 用 probe 的**独立 episode** 重估各层的 **SD_Δ 与 DEFF**，据此执行预注册的**再定 n 规则**，
     确认（或抬高）最终 holdout 的配额。

## 2. 上游事实（已核实，不要重新推翻，但可以质疑并报告）

1. **为什么要 headroom 图**：历史上有一格（identity-FWR）基线已经 ~85.7%，几乎没有提升空间；
   还有一批任务是"死池"（K=8 全 0）。两者都不产生学习信号。可训练/可测量的带是
   **2–6/8**（即 K=8 里成功 2 到 6 次）。**如果 probe 不覆盖某个 cell，那个 cell 就是在盲跑。**
2. **难度的定义（必须遵守）**：`docs/experiment-notes/031-independent-root-cause-review-20260726.md` §C2 规定
   L1→L3 只允许调"到达判别证据的难度"，**不允许把判别证据本身拿掉**。
   历史上那次"L1"把线索删了，造成 0/8 之墙。你的 headroom 分析器在给"难度建议"时，
   只能建议调**证据可达性**（L1 首步暴露 / L2 需一次追问 / L3 晚出现或低清晰度），
   **绝不能建议删证据或降低判据**。
3. **judge parity 是历史事故点**：曾出现 `no_adjudicator_configured` 导致 disclosure 奖励恒 0 的偏置。
   probe packet 必须把 judge/adjudicator 配置 **逐字段 pin**，并断言训练侧与评测侧、两臂之间一致。
4. **配额与统计口径已由 owner 拍板并 hash 冻结**（`phase6/plan030_p5_contract.py`，契约 id
   `plan030_p5_contract_v2`）：final holdout = 1,000（Escalate 4×50 / FWR 4×100 / Finish 4×100）；
   NI margin −5pp 用**单侧 95%**，superiority / 塌方判定用**双侧 95%**；
   规划 SD_Δ = 0.258 仅用于 aggregate 层与敏感性分析，**逐层定尺寸必须用各层自己的 SD**；
   `SD_Δ ≤ √2·SD_A` 这个上界公式**已作废**（观测到 SD_B > SD_A）。
5. **已有的精度/功效模块不要重写**：`phase6/plan030_p5_precision.py` 已实现
   `estimate_sd_delta_empirical`、`required_n_for_effect`、`n_for_ni`、`power_ni`、
   `n_for_superiority`、`power_superiority`、`power_collapse_detect`、`n_for_collapse_detect`、
   `floor_governs` 等，并且**绑定契约为唯一事实来源**。你要做的是"用 probe 的新数据喂它"，
   不是再造一套公式。项目已经出过"两套数字并存"的漂移事故。
6. **预注册的再定 n 规则**（不得事后调整；每层按**它实际承担的 gate** 定尺寸）：

   | 层 | 定尺寸依据 | 目标功效 | 地板 |
   |---|---|---:|---:|
   | Escalate cell | superiority @ +9pp，双侧 95% | ≥80% | 50 |
   | FWR cell | superiority @ +9pp，用悲观 SD | ≥80% | 100 |
   | Finish cell | 塌方检出 @ 10pp 真实下跌，双侧 95% | ≥95% | 100 |
   | Finish 终局层（4×cell） | NI @ δ=0，单侧 95% | ≥95% | 400 |

   **floor-governs**：地板永不下调；公式高于地板则按公式抬高并如实更新 episode 预算。
7. **DEFF**：final holdout 规定**每个 family 只取一个任务**，把聚类膨胀压到 ≈1。
   probe 的 pilot 任务不受这条约束（pilot 可以同 family 多条），所以你从 probe 估 DEFF 时
   **必须显式区分"pilot 的 DEFF"与"holdout 规定下的 DEFF≈1"**，不要把前者直接套到后者。
8. **pilot family 永不进 final holdout**（pilot 会塑造难度、进而塑造 holdout，family 复用即污染）。
   你的产物要把 pilot family 清单显式传递下去。
9. **GPU 主机当前未开机**，probe 未授权。你交付的一切必须在纯 CPU 上完成并可测。

## 3. 为什么是现在做这个（任务原因）

治理规则要求：**GPU 功率是托管窗口**，开机前必须完成全部 CPU 侧工作（packet、receipt 准备、
预算投影、审阅、测试），开机后必须能连续消耗算力。现在 GPU 未开机，正是把 probe 的 CPU 侧一次性做完的时候。
另外还有一条成本更硬的理由：probe 的分析口径（headroom 判定带、SD/DEFF 重估、再定 n）
如果等看到数据再定，就等于"见数据后定门"—— 这正是本项目反复付学费的失败模式。
**所以口径必须现在冻结、单测、hash。**

## 4. 权威文件（只读，按需读，不要通读）

| 用途 | 路径 |
|---|---|
| 判定契约（配额/地板/z 值/层定义的唯一事实来源） | `phase6/plan030_p5_contract.py` |
| 精度与功效计算（复用，不要重写） | `phase6/plan030_p5_precision.py` |
| 已有的 realized-precision 证据（口径、逐层 SD 及其 provenance） | `phase6/artifacts/plan030_p5_t2_precision_evidence/` |
| 判定函数（G1–G10，看它消费什么形状的输入，你的产物要能对接） | `phase6/plan030_p5_verdict.py` |
| 有效性硬门（probe 任务清单入口前必须过） | `phase6/plan030_p5_validity_gate.py` |
| **CPU-only preflight/packet 的既有范式**（强烈建议照它的形状写） | `phase6/plan030_p4_t5_diagnostic_k8_preflight.py` |
| family-clustered bootstrap / 面板报告的既有范式 | `phase6/paired_checkpoint_eval.py` |
| 历史双臂 K=8 真实数据（SD 估计的现有来源，字段 `sft_k8.r_complete_one_count` = arm A，`r_complete_one_count` = arm B） | `phase6/artifacts/sr6_c15_rek8_cuda_execution_evidence/c15rek8_0724_102800/classification_report.json` |
| 难度定义 §C2、2–6/8 带、死池教训 | `docs/experiment-notes/031-independent-root-cause-review-20260726.md` |
| GPU 轮次治理规则（Rule 1/2/4/5/7/8 与你直接相关） | `docs/orchestrator-workflow-rules-gpu-rounds.md` |
| task board（背景，不要写） | `phase6/tickets/tickets-phase6-plan030-stage-p5-20260805.md` |

## 5. 你的工作区与写入范围

**worktree**：`/Users/sunxichen/Projects/agentic-gov-wt/p5-t2-probe`（分支 `p5-t2-probe`）。只在这里工作。

```bash
cd /Users/sunxichen/Projects/agentic-gov-wt/p5-t2-probe
export PYTHONPATH="$PWD/src:$PWD"
PY=/Users/sunxichen/Projects/agentic-gov/.venv/bin/python
$PY -c "import phase6.plan030_p5_precision as p; print(p.__file__)"
# 必须打印本 worktree 下的路径；若打印主树路径，停下并报告
```

**允许新建/写入（仅这些）**：

- `phase6/plan030_p5_t2_probe_spec.py` — packet 构建 + preflight + 预算投影
- `phase6/plan030_p5_t2_headroom.py` — headroom 分析器 + SD/DEFF 重估 + 再定 n 执行器
- `tests/unit/test_plan030_p5_t2_probe_spec.py`、`tests/unit/test_plan030_p5_t2_headroom.py`
- `phase6/artifacts/plan030_p5_t2_probe_spec_evidence/` — 证据目录（新建）
- `phase6/handoff/p5_t2_w3_probe_report.md` — 你的最终报告

**禁止写入（硬红线，违反即整个 lane 作废）**：

- 任何 `src/agentic_gov/**`
- 任何既有 `phase6/plan030_p5_*.py`（contract / precision / verdict / validity_gate）——
  **需要扩展 precision 时，在你自己的模块里包装它**；若你确信必须改 precision/contract，
  停下来在报告里写明位置与理由，由 orchestrator 决定（契约是 hash 冻结的，改动需 owner 决策）
- 任何既有 `phase6/artifacts/**`、`phase6/data/**` 里的既有文件
- 任何 `phase6/tickets/**`、`docs/**`、`research-proposal/**`
- 另外两个 lane 的文件：`phase6/plan030_p5_t3a_fwr_recipes.py`、`phase6/plan030_p5_t3a_generation.py`、
  `phase6/plan030_p5_t3a_difficulty.py` 及其测试/证据目录
- 不 `git commit`、不 `git push`、不合并分支、不动 worktree
- **不要**导入或触发任何 GPU / vLLM / ART / 模型加载代码路径

## 6. 交付物（具体）

### 6.1 `phase6/plan030_p5_t2_probe_spec.py`

1. **probe 请求 packet 构建器**：输入 = pilot 任务清单（一个 JSONL / 目录路径，由另一个 lane 产出；
   你用 `--tasks PATH` 参数接，并允许 fixture）；输出 `probe_request_packet.json`，内容至少：
   - `arm`：单臂 = **pre-RL SFT checkpoint-720**（起点身份是硬约束，写成显式常量并在报告里标注它的
     来源；如果你在仓库里找不到权威的 ckpt720 标识符，**不要编**，用占位符 + 在报告里列为待确认项）；
   - `K = 8`；`episodes = n_tasks × 8`；预算投影（episode 数、预计 session 数的算式）；
   - **逐字段 pin 的采样与 judge 配置**（temperature / top_p / max_tokens / seed 策略 /
     adjudicator on / judge config hash），并附 `parity_assertions`：哪些字段必须与训练侧一致、
     必须两臂一致（本 probe 只有一臂，但字段结构要为 T5 双臂预留）；
   - `task_manifest`：每条任务的 `task_id` / `cell` / `difficulty_level` / `family_id` +
     整份清单的 sha256；
   - **有效性前置断言**：清单里每条任务都过 `plan030_p5_validity_gate`（调 `evaluate_pool` +
     `assert_pool_valid`），不过即拒绝出 packet；
   - **cell 覆盖断言**：12 个 cell 全覆盖且每 cell ≥ 一个显式下限（默认 15，从参数读）。
     覆盖不全 → 拒绝出 packet 并明确报出缺哪几格（这是本 packet 存在的核心理由之一）。
2. **`zero_call_preflight`（CPU-only）**：所有静态可决的检查（清单有效性、覆盖、预算投影是否在
   声明上限内、配置 pin 完整性、输出目录为空、pilot family 清单存在），产出
   `zero_call_preflight.json`。**不加载权重、不查 GPU 状态。**
3. **owner receipt 校验位**：`--owner-receipt PATH` + 期望 sha256；缺 receipt 时任何"可发射"的路径
   必须拒绝。参考 `plan030_p4_t5_diagnostic_k8_preflight.py` 的 receipt 语义
   （orchestrator 记录的 owner 授权工件，不伪造签名）。
4. **Rule 3（pin 约束而不是偶然值）**：不要把每次重试都会变的值（绝对 run root、时间戳）
   pin 进 packet；pin 的应该是**约束**（run-root 前缀 + 目录必须为空）。
5. `verify` 子命令：逐字节重算证据（Rule 7：payload 里不得含活体测量值）。

### 6.2 `phase6/plan030_p5_t2_headroom.py`

1. **headroom 分析器**：输入 = probe 的 per-task K=8 结果（用**既有**的 classification_report /
   free-rollout detail 形状；参考上表里的历史数据文件，并允许 `--results PATH`）。输出：
   - 逐 cell 的成功数分布、`pass@8`、以及按 **0/8（死池）/ 1/8 / 2–6/8（可学带）/ 7–8/8（饱和）**
     的分类计数；
   - 逐 cell 的 **headroom 判定**与**难度建议**（只允许 L1/L2/L3 三档证据可达性的建议，
     见 §2.2 红线）；
   - 一个显式的 **kill-point 判据**：`≥8 个非 Finish cell（Escalate/FWR × 4 task_type）
     是否有足够任务落在 2–6/8 带`。这是后续训练开工前的 owner gate 条件之一，
     必须机械输出 true/false + 逐 cell 明细。
2. **独立 SD/DEFF 重估器**：从 probe 的独立 episode 估各层 SD（Escalate / FWR / Finish 各自的，
   以及 mid-band 口径），**逐层标注口径与 n**（这是既有证据的硬要求：口径混用曾导致契约内部算术矛盾）。
   DEFF 用 family 聚类估计，并**显式区分** pilot 的 DEFF 与 holdout（每 family 一条 → DEFF≈1）的 DEFF。
3. **再定 n 规则执行器**：按 §2.6 的表逐层执行（调用 `plan030_p5_precision` 的函数，
   **参数与常量从 `plan030_p5_contract` 读，禁止写死**），输出：
   - 逐层 `n_formula` / `n_floor` / `n_final = max(formula, floor)`；
   - 若任一层 `n_final > floor` → 显式输出**新的 holdout 总量与 T5 episode 预算**，
     并标记 `requires_owner_decision = true`（预算变更必须 owner 拍板，你不得自行采纳）；
   - 敏感性区间（至少给 δ_assumed = 0 与 δ_assumed = −1.64pp 两个点，以及 DEFF = 1.0 / 1.25）。
4. **单臂 probe 的边界要说清**：probe 只有 arm A（ckpt720），**没有 Δ**。因此你能直接估的是
   `SD_A` 与各层基线率，**不是 SD_Δ**。如何从 probe 得到 SD_Δ 的规划值必须**显式写明假设**
   （例如沿用既有 mid-band SD_Δ 口径、或给出保守区间），**禁止**使用已作废的
   `SD_Δ ≤ √2·SD_A`。这条如果处理不诚实，整个 lane 的价值就没了 —— 宁可输出"probe 无法定 SD_Δ，
   需要双臂数据或沿用既有规划值"这样的负结论。

### 6.3 证据目录 `phase6/artifacts/plan030_p5_t2_probe_spec_evidence/`

至少：`probe_request_packet.json`、`zero_call_preflight.json`、`budget_projection.json`、
`headroom_report_schema.json`（你的输出 schema，供下游/T5 对接）、
`resize_rule_execution.json`（用**既有历史数据**跑一遍作为自检基线，明确标注"这是自检，不是 probe 结果"）、
`summary.json`（`schema_version`、`evidence_id`、自哈希；算法与 `plan030_p5_validity_gate.py` 一致：
canonical JSON + sha256，自哈希字段先置空再算）。

### 6.4 测试

必须能抓错：

- 12 个 cell 覆盖不全时 packet **拒绝生成**（构造缺 1 格的 fixture）；
- 清单里混入一条无效任务 → 拒绝生成；
- 缺 owner receipt → 可发射路径拒绝；
- headroom 分类器的边界用例：0/8、1/8、2/8、6/8、7/8、8/8 各归对带；
- kill-point 判据在"7 个非 Finish cell 有信号"时为 false、"8 个"时为 true；
- 再定 n 执行器：**用契约里的规划 SD 跑，结果必须正好回到 owner 拍板的配额**
  （Escalate 50 / FWR 100 / Finish 100 → holdout 1,000 / T5 16,000 episodes）——
  这是防漂移的关键回归测试；
- 人为把某层 SD 抬高 → `n_final > floor` 且 `requires_owner_decision = true`；
- `verify` 在证据被改一个字节后失败；
- 无恒真断言（不要断言一个刚由同一函数算出的值）。

## 7. 验收标准（orchestrator 会亲自复验）

1. 全程 **0 GPU / 0 模型加载 / 0 provider**；测试在纯 CPU 上全绿。
2. packet 在 12 cell 覆盖不全或含无效任务时**拒绝**生成（fail-closed 演示）。
3. 再定 n 回归测试证明口径没漂：契约规划 SD 下精确回到 1,000 / 16,000。
4. SD_Δ 的假设被显式写出来，且没有使用作废公式。
5. `ruff check` + `mypy --strict`（对你新增文件）全过。
6. 跑 `pytest tests/unit -q -k "p5"` 确认既有测试未被打破。
7. `verify` PASS，payload 不含活体测量值。

## 8. 硬红线

1. **不重算契约**：契约里的数字（配额、地板、z、NI margin、逐层 SD 及其 provenance）
   只读不改、不复制成第二份。需要用就 import。
2. **不重实现公式**：功效/精度计算复用 `plan030_p5_precision`。
3. **fail-closed**：覆盖不全、任务无效、配置缺 pin、缺 receipt → 拒绝，不降级、不警告放行。
4. **Rule 7**：`verify` 逐字节重算的 payload 里不得含活体测量值（工作树摘要、绝对路径、
   live policy identity）；必须可变的字段排除在比对外并在代码里注明。
5. **不许"见数据后定门"**：headroom 带、kill-point 判据、再定 n 规则必须现在定死并单测，
   不留"到时候再看"的参数。
6. **零 GPU / 零 provider / 零训练 / 零评测**；不 `pip install`、不联网、不下载模型。
7. 不 commit、不 push。
8. **不要过度设计**：不要加 brief 没要求的可视化、Web 报表、并发、缓存、插件系统。
   画"headroom 图"指的是**结构化数据 + 文本表**，不是 matplotlib。

## 9. 交付格式（最终报告）

完成后把**完整**报告写进 `phase6/handoff/p5_t2_w3_probe_report.md`，终端只回复该路径 + ≤10 行摘要。
报告必须包含：

1. packet 的关键 pin 清单（哪些字段被 pin、哪些是约束而非固定值），以及 ckpt720 起点标识符
   你是否找到权威来源（找不到就列为待确认项，不要编）。
2. headroom 分类与 kill-point 判据的确切定义（阈值、边界归属）。
3. 再定 n 执行结果表（逐层 formula / floor / final），以及回归测试是否精确回到 1,000 / 16,000。
4. **SD_Δ 的假设**：单臂 probe 能给什么、不能给什么，你采用了什么口径，为什么诚实。
5. `ruff` / `mypy` / `pytest` 实际数字。
6. 证据文件清单 + sha256。
7. probe 真实发射还缺什么（owner receipt 内容、开机、清单来源、剩余未知项）。
8. 未解决问题 / 需要 orchestrator 决策的事项，以及你对 brief 中上游事实的**异议**（如果有）。

不要复述 brief。写你发现的东西。
