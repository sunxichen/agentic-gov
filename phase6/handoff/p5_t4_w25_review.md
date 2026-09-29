# P5-T4 W25 — 独立 review：W23 (T5 executor) + W24 (dev-HV gate episode 口径)

> Reviewer: W25 · CPU-only · 未修改任何实现 / 未 commit / 未 SSH / 未 CUDA / 未 launch。
> 审查对象：主树 `sunxichen/phase6-rl-exp` @ `1fb30ba5a7dd2e40932f86228f747a0d6d6d4c46`（HEAD 即 base）
> 的未提交合并工作区（W23 + W24 两 lane 的 diff 均已并入）。先读两份 worker 报告
> （`p5_t4_w23_t5_report.md` / `p5_t4_w24_hvgate_report.md`，均 `STATUS: PASS`），再对照 diff 与实测复核。

---

## 0. 交付物完整性 / hash 核查（两 lane 共核）

| 项 | 期望 | 实测 | OK? |
|---|---|---|---|
| HEAD == base commit | `1fb30ba5…` | `git log -1` = `1fb30ba5…`，工作区未提交 | ✅ |
| `plan030_p5_t4_t5.py` sha | `23aaf406…` | 一致 | ✅ |
| `launch_p5_t4_t5.sh` sha | `deab127b…` | 一致 | ✅ |
| `test_plan030_p5_t4_t5.py` sha | `488f22ce…` | 一致 | ✅ |
| `sync_and_preflight.sh` sha | `fab1fe61…` | 一致 | ✅ |
| `owner_phase_t5_receipt.DRAFT.json` sha | `2d5c3108…` | 一致；sidecar 内容 = 该值 | ✅ |
| `plan030_p5_t4_look_live.py` sha | `47d639b3…` | 一致 | ✅ |
| 已签收据 / holdout / membership / verdict / `plan030_p5_contract.py` | 未被改动 | `git status` 无相关条目 | ✅ |
| E1 look freeze（FREEZE_SHA/SCHEDULE_SHA、look_96 工件） | 字节不变 | 未在改动集；`59c08f96…/45831078…` 原值 | ✅ |
| schedule sha | 不变 | `4a333760…` 全程未漂移（packet/evidence 均同值） | ✅ |

---

## 1. W23（T5 执行器）lane 对照表

| 项（brief §4/§5） | w23 值 | 期望 | OK? |
|---|---|---|---|
| Holdout 加载 fail-closed | `load_t5_holdout_rows`：count==1000、task_id 唯一、family 唯一（n_families==n_tasks）、task_type/terminal ∈ 契约 | brief §4.1(a)；G10/DEFF~1 | ✅ |
| Seed 配对卫生 | material = `p5-t4-t5-holdout-final` + membership sha + task_id + rollout_index + `attempt=0`，**无臂名** → 双臂同 (task,index) 同 seed；int31 映射复用 look freeze 权威公式；独立于 dev look 空间 | brief §4.1(b) | ✅ |
| Schedule 预注册 | 8,000 行/臂，每行 `episode_seed_sha256`；`freeze-t5`/`verify-freeze` 纯函数回放（实测 PASS_VERIFY，sha `8dd7897f…`） | brief §4.1(b) | ✅ |
| 并发 env 化 | `AGENT_VLLM_MAX_NUM_SEQS`/`SIM_VLLM_MAX_NUM_SEQS` 默认 96、`AGENT_CONCURRENCY` 96、`ADJUDICATOR_CONCURRENCY`/`REWARD_CONCURRENCY` 64；官方账号级 2500 写进 preflight/launcher 注释 | brief §5；不预设单一值 | ✅ |
| Counterbalance | `gpu_assignment_for_task` 按 task_index 奇偶轮换（even: agent@GPU1/sim@GPU0；odd: 反）；`counterbalance_plan(1000)` 断言 500/500；轮换只依赖 task_index 不依赖臂 | brief §4.1(c)；P4 教训 | ✅（preflight 实测 `half_half_swap: True`，0/1 layout 各 500） |
| Verdict schema 报告 | `build_t5_report` 写前过 `parse_report`；`arm_b_hv_count`/`arm_b_episode_count` episode 级；`judge_audit_clean` 注入位默认 False；`excluded_trigger_ids` 精确 == canonical；`arm_c: null` | brief §4.1(d)；G8 口径 | ✅（smoke 实测 parse OK） |
| Full-trajectory fail-closed | 复用 `phase_look.run_arm` 闭环（raw/invalid 双 ledger、append-only resume）；valid 缺 sidecar 拒收（测试 8）；invalid 进 same-seed 补齐桶不 score 0；每任务 <8 valid 由 `aggregate_arm_k8` fail-closed | brief §4.2/§4.3 | ✅ |
| 双臂串行 | arm_a → arm_b 各一次 run-arm，随后 report 折叠 | brief §4.1(e) | ✅ |
| 审批层 | DRAFT 不可执行（`execution_authorized=false`）；L3 `--execute` 需 `PLAN030_P5_T4_T5_EXECUTE=1` + receipt `execution_authorized=true`；`verify_t5_receipt` 双模式 | brief §6；fail-closed | ✅（实测：execute 无 env → exit 2；execute + DRAFT → exit 2 `NOT_AUTHORIZED`；preflight 模式 PASS） |
| 0500 dense 边界 | arm B path 必须存在且 ≠ ckpt720 path（`validate_t5_agent_path`）；`dense_is_eval_derivative_only`；fresh_both_arms、baseline_reuse=false | 不复用 400/500 baseline；dense 非训练权重 | ✅ |
| `r3_r4_jra_clean` | 代码中仅 docstring 声明与 receipt 门禁，无任何写入 | 永不写 true | ✅（grep 确认） |
| Budget（Rule 5） | 无冒烟实测 → 只报 planning 8–10h 且明示不承诺；冒烟定标由 `T5_SMOKE_N`/`T5_SMOKE_EPS_PER_SEC` 支持 | brief §4.4 | ✅ |
| Receipt DRAFT 内容 | `DRAFT_NOT_SIGNED_EXECUTION_NOT_AUTHORIZED` / `owner_signature=NOT_PRESENT_NOT_FORGED` / 边界全表（t5_holdout/holdout_access/1000/8/16000/臂标；training·e6·501+·full-300·r3r4 全 false；judge_audit_clean=null 注入位；无小时/DeepSeek cap） | brief §6 全表 | ✅ |
| `look_live.py` 加性 | `tasks`/`agent_gpu_id` 可选参数 + env 化并发（默认 64/0.70/GPU1 不变）；错误文案微调 | brief 明确要求的最小加性 | ✅（diff 核对；默认行为不变） |
| Launcher | L1 双 env + receipt 路径/sha 精确校验；L2 内容门禁；L3 execute 门禁；dry-run 打 `T5_READY`；`bash -n` OK | brief §5/§6 | ✅（实测 dry-run `T5_READY`，两次 execute 拒绝路径均正确） |
| 测试 | 新 38 passed（含 brief 全八项 + receipt/env/launcher gate + 导入纯净） | 报告声明 | ✅（实测 38 passed） |
| 不越界 | 未改 verdict/契约/阈值/G1–G10；未碰 monitor/look_freeze HV 口径（W24 并行）；未 commit | brief 红线 | ✅ |

**W23 NIT（非 blocking）**：
1. 报告 §7-1：brief 原测试命令路径 `tests/unit/test_plan030_p5_verdict.py` 不存在（真实文件
   `tests/phase6/test_plan030_p5_contract_and_verdict.py`）——本 review 的 brief 命令已用真实路径，不构成缺陷。
2. raw ledger 行的 `sampling_claim` 为 look 冻结值（cosmetic 元数据；T5 schedule 行本身带
   `P5_T4_T5_HOLDOUT_SEED_CONSUMED_PER_REQUEST`，计分/配对不受影响）。
3. `JudgeGuard max_infra_failures=8` 为每 runtime（每 layout）计数，与 look 单 runtime 语义略有差异——已注释，后续可调参。
4. 0500 lineage 文件为 host-only 路径（身份注记而非可打开路径）——launch 前 host 侧确认即可，属预期交接项。

---

## 2. W24（dev-HV 门 episode 口径）lane 对照表

| 项 | w24 值 | 期望 | OK? |
|---|---|---|---|
| 契约文本钉死 | `hv_ineligible` = `one_sided_99pct_family_clustered_lower_CI of candidate episode-level HV rate > 0.01; denominator = candidate valid episodes; K fixed 8; task-any-of-8 reported diagnostic only`；`format_ineligible`/`action` 未动 | 决策书 2026-08-18 | ✅ |
| Additive 常量 | legacy 文本/分母 + 旧 hash `a3343a6d…` + 新 hash `708a728c…` | 审计留痕 | ✅ |
| 契约数值 | 阈值/配额/G1–G10 全未动（`plan030_p5_verdict.py`、`plan030_p5_contract.py` 不在改动集） | 冻结面不变 | ✅ |
| Monitor 主门 | `analyze_look` HV 门改读 episode 级 `hv_episode_rate`（family-clustered L99 > 1%）；`_continuous_stats` 新增；0/1 `_binary_stats` 路径未改（format 门不变） | 决策书口径 | ✅ |
| any-of-8 诊断 | `hv_any8_rate`/`hv_any8_lower99` + `hv_any8_diagnostic_only: true`，不进 eligibility | 决策书（7.73% 重标未采纳，已记录） | ✅ |
| look_freeze 行 | 增 `hv_episode_rate`/`hv_any8`，`hv` 保留向后兼容；`aggregate_arm_k8` 仅 docstring | 最小加性 | ✅ |
| pre-W24 兜底 | 缺 `hv_episode_rate` → 保守 `hv/8`（K=8 固定，文档化）；非有限值/越界 fail-closed | 向后兼容 + fail-closed | ✅ |
| 契约/packet 重冻结 | 官方 `freeze_contract()`/`freeze_packet()` 重算：contract self `a3343a6d→708a728c`；packet 文件 sha `f6122fde→93abeefb`；packet self `ec9342e→dc1e38a`；**schedule sha 不变** | 官方流程 | ✅（本人重算一致） |
| `verify_contract` | `{'status':'PASS_VERIFY', …}` | brief 要求 | ✅（实测 PASS_VERIFY） |
| `phase_look.PACKET_SHA` | 1 行同步为 `93abeefb…`（= 新 packet 文件 sha，本人实测文件 sha 一致） | 预检不破 | ✅（`verify_packet` PASS_VERIFY；phase_look 全测试绿） |
| 已签收据 / E1 freeze / schedule | 未触碰（历史事实：E1 freeze 仍绑旧 packet sha，不要求重算） | brief 明示 | ✅ |
| 0500 回放 | 2/768 = 0.2604% episode 率，L99 0.0 → pass；any8 2/96 = 2.083% 诊断照报；分离性场景（episode L99 0.333% ≤1% vs any8 L99 2.33% >1%） | 核心断言 | ✅（测试实测通过） |
| 测试 | 新 11 passed；hvgate+monitor+contract_and_verdict = 90 passed；W24 全集 281 passed | 报告声明 | ✅（11/90 实测复核；合并树全量见 §4） |
| 静态检查 | ruff 新增/改动文件全绿；phase_look:881 UP017 为基线 | 报告声明 | ✅（见 §4 逐码比对） |

**W24 NIT（非 blocking）**：决策书中的 7.73% 诊断重标选项未采纳——已明确记录为"需另行 owner 决策"，诊断仅照报 any-of-8，不设第二道门；符合"最小修订"。

---

## 3. w23 ↔ w24 交接兼容性

| 交接点 | 实测 | OK? |
|---|---|---|
| `phase_look.run_arm` 签名未变 → T5 `run_t5_arm` 直调，参数一致 | 代码核对 + smoke 全链通过 | ✅ |
| `LiveLookRuntime` 加性 `tasks`/`agent_gpu_id` 默认走 look 语义（未传时 = `load_dev_tasks()`/GPU1） | diff 核对；`run_arm` 既有调用点零改动 | ✅ |
| `aggregate_arm_k8`（T5 聚合依赖）仅 docstring 变化，输出形状不变 | diff 核对 | ✅ |
| `PACKET_SHA` 同步（w24）与 T5 预检（w23） | `verify_packet` PASS_VERIFY；phase_look 测试全绿 | ✅ |
| 合并树集成测试 | brief 9 文件命令 **257 passed**；全量 P5-T4 444 passed（2 个顺序污染见 §4） | ✅ |

---

## 4. 测试命令 + 输出摘要（主树合并态实测）

**Brief 必跑命令**（真实路径）：
```
env -u PYTHONPATH uv run pytest tests/unit/test_plan030_p5_t4_t5.py tests/unit/test_plan030_p5_t4_hvgate.py \
  tests/unit/test_plan030_p5_t4_monitor.py tests/unit/test_plan030_p5_t4_look_freeze.py \
  tests/unit/test_plan030_p5_t4_look_96.py tests/unit/test_plan030_p5_t4_look_dual.py \
  tests/unit/test_plan030_p5_t4_phase_look.py tests/unit/test_plan030_p5_t4_phase_look_500.py \
  tests/phase6/test_plan030_p5_contract_and_verdict.py -q
```
→ **257 passed in 46.27s**（含 T5 38、hvgate 11、monitor/look_freeze/look_96/look_dual/phase_look(500)/contract_and_verdict）。

**全量 P5-T4 扩展**：`pytest tests/unit/test_plan030_p5_t4_*.py tests/phase6/test_plan030_p5_contract_and_verdict.py -q`
→ **444 passed, 2 failed**。两个失败均为导入隔离测试的顺序污染（见下），单独运行全过。

**抽查/复现（均实测）**：
- `verify_contract` → `PASS_VERIFY`（self-sha `708a728c…`）；`verify_packet` → `PASS_VERIFY`（schedule `4a333760…` 不变）。
- `freeze-t5` → `FROZEN`；`verify-freeze` → `PASS_VERIFY`（schedule sha `8dd7897f…`）。
- `preflight --receipt DRAFT` → `PASS`：holdout 1000 / family_unique True / 8000 行每臂 / counterbalance 500·500 / receipt `PASS`（`execution_authorized: false`）/ budget `planning_estimate_only [8,10]h`。
- `smoke-plan --n-tasks 2` → `SMOKE_PASS`；报告过 `parse_report`（2 tasks，hv 0/16）；verdict 门机制可跑（G7/G8 pass，小样本其余门 INSUFFICIENT 属预期）。
- Launcher：dry-run → `T5_READY`；`--execute` 无 `T5_EXECUTE=1` → exit 2；`--execute` + DRAFT（即使 `T5_EXECUTE=1`）→ exit 2 `NOT_AUTHORIZED`；`bash -n` 两个脚本 OK。
- `verify_t5_receipt`：preflight 模式 PASS；`require_execution_authorized=True` → refuse；`build_t5_live_backend` CPU 上 fail-closed。
- ruff：新增/改动 6 个 .py 全绿；`look_live.py`/`phase_look.py` 的 5 条（I001×2/RUF100×2/UP017）与 `git show HEAD` 版本**逐码一致**（仅行号位移）→ 全为基线既有。`mypy --strict` 链上红与本 review 无关（brief 声明）。
- 数据事实复核：holdout 1,000 = Esc 200 / FWR 400 / Finish 400；trigger 仅 Esc/FWR 有（600 has / 400 missing）；family 1,000 唯一；12 cell。0500 steering 实测 Finish 率 0.86–1.00（anchor）。

**顺序污染说明（NIT，非本 lane 引入）**：`test_plan030_p5_t4_{phase_look,t5}.py::test_driver_import_does_not_pull_trainer_or_vllm`
在全量组合运行时失败——pytest 收集阶段先导入 `phase_d`/`phase_e1…e5` 测试模块（base 既有文件）把 vllm/agentic_gov 拉进
`sys.modules`，快照断言随之失效；两文件单独运行均 PASS，且各自 `*_clean_in_fresh_interpreter` 子进程权威变体 PASS。
W24 报告已声明 phase_look 版在 base 复现；t5 版为同模式新测试。非科学/安全缺陷。

---

## 5. Finish trigger 占位专项结论（MUST 项）

**事实链**（本人复核）：holdout 400 条 Finish 行无 `trigger` 字段（Esc/FWR 有，600/400 实测）；冻结的
`parse_report` 要求每行 `trigger` 为非空 str（`_as_str`），且 `excluded_trigger_ids` 必须**精确等于**契约 canonical
（`hv2_delegate_authorization_absent`），不可把占位符加入排除集 → 占位符是 T5 报告过 `parse_report` 的**必要**机制。
`_evaluate_triggers` 对 `finish_no_trigger` 组（n=400 ≥ `TRIGGER_COLLAPSE_MIN_N=8`）会正式判定 collapse。

**(a) 占位是否可接受 —— 结论：可接受（无假 PASS、无 outcome-changing 假塌方），但存在 D-P5-8 一致性与误读风险，建议执行 (b) 的最小修法。**

量化论证（用冻结 verdict 实跑 + 解析推导，未改任何代码）：
1. **假塌方（假 FAIL）**：`finish_no_trigger` 组 COLLAPSED 需 pooled 相对降幅 >20% 且双尾 CI 排除 0。
   pooled 相对降幅 = 各 Finish cell 相对降幅的加权平均（权重 ∝ n_i·rate_a_i）→ pooled >20% ⟹ 至少一个 cell 相对降幅 ≥25%
   （K=8 粒度 12.5%）。对该 cell（n=100）：实测 0500 Finish 率 0.86–1.00 → delta ≥ 0.215 → CI 必然排除 0 → G6（cell
   collapse veto）同时 FAIL；在低率角落（rate_a ≤ ~0.5）CI 可跨 0，但此时 G2（Finish terminal NI，margin −5pp）必然 FAIL。
   实测扫描（uniform 4/8→3/8、3/8→2/8、7/8→5/8 等 8+ 场景）：**凡 G7 因占位组 FAIL，G6 或 G2 必已 FAIL** →
   占位组永远不可能是唯一失败门，不改变 verdict 结果。方向也是保守的（多一个与真门重合的否决，绝不产生假 PASS）。
2. **假 PASS**：无。G7 是纯否决门（veto-only），trigger 统计只进 descriptive 输出（verdict 自带 note：
   "trigger cells are descriptive and veto via G7 only"），不参与任何正向 claim；占位组不遮盖真实 trigger 组的判定。
3. **与 board D-P5-8 的一致性**：不一致。D-P5-8 明言 trigger 嵌套于非 Finish cell、Finish 无 trigger 语义，
   且其防误判的机制假设是"**域外格（n=0）不可能误发塌方**"——占位符把 Finish 伪构造成 n=400 的域外组，绕开了该设计前提；
   冻结 verdict 自身注释也写明 "Finish cells … are protected **only** by the cell-collapse veto (G6)"。
   后果不是结果错误，而是：(i) G7 detail 行/`trigger_cells` 会出现 `finish_no_trigger` 伪 stratum（在真实 Finish 大降幅
   场景下会显示 COLLAPSED），T8 write-up 有把它误读为"trigger 级发现"的风险；(ii) G7 的判定被注入对 Finish 结果的依赖，
   与冻结设计意图不符。

**(b) 最小合规修法（不动冻结函数/契约）**：把 `plan030_p5_t4_t5.py::_trigger_for`（W23 自有未冻结代码，1 行）对
Finish 行的占位改为**按任务唯一**，如 `f"finish_no_trigger:{task_id}"`：400 组 n=1 < 8 → 全部
`BELOW_N_THRESHOLD`（"never judged, never a collapse"）→ 占位组永不判定、永不 veto、`trigger_cells` 中显式无判定，
与"Finish 无 trigger 语义"完全一致；`parse_report` 仍满足（非空 str）。代价仅为 descriptive 输出 400 个 n=1 条目
（纯 cosmetic）。备选：维持 `finish_no_trigger` 并在 T8 write-up 显式声明该 stratum 为占位伪组（可接受但不推荐）。

**判定**：按 brief 的 NIT/blocking 分界（不破坏 fail-closed、不改门、不改 frozen 物、不影响科学正确性=结果不变）→
**非 blocking**；但这是本 review 唯一建议在 T5 launch 前修掉（或至少书面记录）的项。

---

## 6. Blocking findings

**无（0 项）→ 不需要 FAIL。**

## 7. Non-blocking / NIT 汇总

| # | 项 | 级别 | 说明 |
|---|---|---|---|
| 1 | Finish 占位组被 G7 判定（n=400 伪 stratum） | NIT（建议修） | 见 §5；结果等价但 D-P5-8 语义不符 + T8 误读风险；1 行修法在 `_trigger_for` |
| 2 | brief 原测试命令路径 stale（`test_plan030_p5_verdict.py` 不存在） | NIT | 本 review 命令已用真实路径 `tests/phase6/test_plan030_p5_contract_and_verdict.py` |
| 3 | 全量组合下 2 个 import 隔离测试的顺序污染（phase_d/e1–e5 模块先拉 vllm） | NIT | base 既有模式；单独运行 PASS；fresh-interpreter 权威变体 PASS |
| 4 | T5 live 的 `max_infra_failures=8` 为每 layout 计数（vs look 单 runtime） | NIT | 已注释；后续可调参对齐 |
| 5 | raw ledger `sampling_claim` 为 look 值（cosmetic） | NIT | 计分/配对不受影响；已记录 |
| 6 | 0500 lineage 为 host-only 路径注记 | NIT | launch 前 host 确认，属交接项 |
| 7 | 决策书 7.73% 诊断重标未采纳 | NIT | 已记录为需 owner 决策；当前无第二道门，符合最小修订 |

---

## 8. 结论

两 lane 均与其报告一致，且满足 brief 的加性/最少实现、安全/科学边界与交接要求：

- **W23**：T5 执行器按 brief §4/§5 完整落地（seed 配对、env 化并发、task_index 奇偶 counterbalance 500/500、
  verdict schema 写前过 `parse_report`、full-trajectory fail-closed、双审批层、DRAFT 不可执行）；所有文件 hash 与报告逐字一致；
  launcher/preflight/smoke/freeze/verify 全链 CPU 实测通过；未触碰 verdict/契约/阈值/已签收据/holdout。
- **W24**：dev-HV 门 episode 级口径为最小修订——契约文本钉死 + additive 常量、数值/阈值/G8/format 零改动；
  官方 freeze/verify 流程重算一致（contract `708a728c…`、packet `93abeefb…`/`dc1e38a…`、schedule 不变）；
  已签收据与 E1 freeze 历史绑定未误改；`verify_contract` PASS_VERIFY。
- **交接**：`run_arm`/`aggregate_arm_k8` 接口不变、`PACKET_SHA` 同步正确、合并树集成 257 passed。

**合并 OK（STATUS: PASS）**。唯一建议项（非 blocking）：T5 launch 前把 Finish 占位改为按任务唯一
（`finish_no_trigger:<task_id>`），或在 T8 write-up 显式声明该伪 stratum 无判定语义；否则维持现状也不改变任何
verdict 结果（已论证与 G6/G2 冗余）。

---

REPORT_PATH: /Users/sunxichen/Projects/agentic-gov/phase6/handoff/p5_t4_w25_review.md
STATUS: PASS
