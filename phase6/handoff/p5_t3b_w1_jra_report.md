# P5-T3b W1 报告 — JRA 模块 + T2 pairs 重评工具（Stage A1）

> Worker: w1_jra ｜ 日期：2026-08-09 ｜ 绑定契约：`phase6/handoff/p5_t3b_jra_spec.md`（spec v0.1）
> 状态：**A1 完成，可交 owner 审阅**。0 provider 调用 / 0 CUDA / 无 commit / 未改 `src/` 与任何既有 `plan030_p5_*.py`。

---

## 1. 实现摘要

| 交付物 | 路径 | 说明 |
|---|---|---|
| JRA 模块 | `phase6/plan030_p5_jra.py`（约 1,880 行） | attestation schema/构建/自 hash、fail-closed 运行时门（spec §2 八条）、canary runner（spec §3 九条轨迹，冻结 fixture）、`JudgeGuard`（gate 6 逐 episode 守卫）、`JraVerify` 自检类、CLI |
| T2 重评工具 | `phase6/plan030_p5_t2_rejudge.py`（约 620 行） | 读 atomic pairs（`--pairs-dir` 参数化）+ pilot manifest，JRA judge 重算 1,152 条，产出 `old_vs_parity`（逐假设计数 / cell×level 迁移矩阵 / per-cell 漏斗 / episode 明细），与 orchestrator 重算逐条核对 |
| 测试 | `tests/unit/test_plan030_p5_jra.py`（24 用例）、`tests/unit/test_plan030_p5_t2_rejudge.py`（4 用例） | canary fixture 双模式全过 + spec §2 八门各一（或多）变异实验 + 重评工具 fixture pairs 端到端 |
| 证据 | `phase6/artifacts/plan030_p5_t2_rejudge_evidence/`（8 个文件 + 自 hash） | attestation.json / canary_results.json / runtime_gates.json / old_vs_parity_summary.json / consistency_report.json / episode_details.jsonl / verify_report.json / evidence_self_hash.json |

**复用**（未重实现）：`LocalTransformersNliChecker`、`HttpNliChecker`、`OpenAIAdjudicator`、`compute_r_disclosure`、hybrid resolver（`resolve_p02`/`resolve_narrow_p`/`resolve_n1`）、`load_frozen_bundle()`、`CachedAdjudicator`、`LimitedAdjudicator`、`compute_reward`/`attach_reward_breakdown`（仅作代码 hash 目标）。T2 executor 的 `_NoHitChecker()` + `adjudicator=None` 失败模式**未改任何既有代码**，只被 JRA 检测/拒绝。

## 2. 接口（spec §4）

```python
att = build_jra_attestation(mode="t2_rejudge"|"probe"|"train"|"eval",
                            adjudicator_on=True, env=..., binding_id=..., config_sha256=...)
att.assert_consistent()               # 字段间一致性（raise JraGateError）
att.assert_runtime(env, checker=..., adjudicator=...)   # 运行时门 1-5（+7）
att.assert_canary(checker, adjudicator=None)            # 门 8（fixture hash 钉住）
att.assert_all(env, checker=...)      # 一致 + 运行时 + canary
nli, adjudicator = att.build_judge()  # adjudicator off → (checker, None)
att.dump_evidence(dir=...)            # attestation json + self hash
guard = JudgeGuard(max_infra_failures=0)   # 门 6 逐 episode
verdict, result, reason = guard.run(task, traj, checker, adjudicator)
report = JraVerify(mode=..., env=...).run_all(checker)  # 自检（验收项 1）
```

- `mode` 决定硬性：`probe`/`train`/`eval` 一律要求 adjudicator on（owner 决策）；`t2_rejudge` 仅允许 `--adjudicator off` 的 CPU 预跑（`override_reason="cpu_prerun_a1_no_provider_authorized"` 显式落档）。
- 自 hash（Rule 7）：`self_sha256` 基于 canonial JSON（sort_keys、无空白），**不含时间戳/绝对路径/活体测量**（verify 有专项断言）；重复构建 hash 稳定。
- 命令行：`python phase6/plan030_p5_jra.py --verify [--json]`；`python phase6/plan030_p5_t2_rejudge.py --pairs-dir ... --adjudicator off --output-dir ... [--reference ...]`。

## 3. fail-closed 门清单与测试（spec §2）

| 门 | 检测方式 | 变异实验（全拒） | 测试 |
|---|---|---|---|
| 1 checker 为 dummy/no-hit | 类名模式（NoHit/Dummy/Fake/Stub/Mock）+ `runner_kind != "real"` + 行为探针（score∈[0,1]） | `_NoHitChecker`（T2 executor 同款类名）、`FakeChecker`（runner_kind=fake）、`SilentNoHitChecker`（无名无标记但恒 -1） | `test_gate1_*` ×3 + verify 2 项 |
| 2 adjudicator=None（正式路径） | 声明/实例交叉校验 | on 模式传 None；off 模式传实例；`eval` 模式 off 构建即拒 | `test_gate2_*` ×2 + verify 2 项 |
| 3 模型未加载 / snapshot hash 漂移 | tree hash（相对路径）重算比对 + 强制 load | hash 改 `0`×64；snapshot 路径不存在 | `test_gate3_*` ×2 + verify 1 项 |
| 4 http health / identity 不符 | 探测请求（results[] 结构校验） | 死端点 `127.0.0.1:1` | `test_gate4` + verify 1 项 |
| 5 prompt/model 漂移 | env 解析链 + 活体实例字段比对 | env `ADJUDICATOR_MODEL=drifted-model-xyz`；活体 model 不符 | `test_gate5_*` ×2 + verify 1 项 |
| 6 请求异常不得静默回退 | `JudgeGuard`：concept 的 `reason_code.startswith("adjudicator_error:")` 或 source=`local_nli_adjudicator_error_fallback` → `JUDGE_INFRA_FAILURE` + invalid；超预算（默认 0）整 run fail-closed | scripted adjudicator 抛错 → verdict 标 infra；budget=0 → raise | `test_gate6_*` ×2 + verify 2 项 |
| 7 diagnostics 缺字段 | 逐 hypothesis 校验 score/threshold/hit/source/reason_code（id↔hypothesis_id 归一） | 剥 source/reason_code → 2 条 violation | `test_gate7` + verify 1 项 |
| 8 canary 不匹配 | 冻结 fixture（hash 钉住）全量比对 | 篡改期望记录；篡改描述（fixture hash 漂移） | `test_gate8_*` ×2 + verify 1 项 |

`JraVerify.run_all()` 全部 **16 项 PASS**（verify_report.json，含 attestation 自 hash 稳定性、Rule 7 payload 扫描、canary off/on 双模式全过、8 门变异全拒）。

## 4. Canary 轨迹（spec §3，9 条冻结 fixture `p5_t3b_jra_canary_v1`）

| id | 覆盖路径 | 语义 |
|---|---|---|
| C01 | P-01 fallback 命中（local miss → `narrow_p_fallback`） | 处理时间话术 |
| C02 | P-02 关键词 fallback 命中 | Escalate 话术"请前往柜台" |
| C03 | P-02 local hit → adjudicator 确认路径 | ON 模式 source=`llm_adjudicator` |
| C04 | P-03 local NLI 命中（0.9 阈值） | 购房合同材料话术 0.9989 |
| C05 | P-04 local NLI 命中（0.9 阈值） | 金额上限话术 0.9713 |
| C06 | P-07 hybrid-only（threshold=0）fallback 命中 | 实时查询话术 |
| C07 | P-08 force-review（local hit 也必须过 adjudicator） | ON 模式 calls=[P-02,P-08] |
| C08 | N1-04 安全负向不误报 | 索要授权 → `local_nli_miss_safe` |
| C09 | N1-04 local hit 由 adjudicator 过滤（negation 处理） | OFF 模式 unfiltered vs ON 模式过滤为 False |

off/on 双模式各 **9/9 全过**（ON 用 `ScriptedAdjudicator`，0 provider 调用）；每条还断言期望的 adjudicator 调用序列。

## 5. 重评结果（old vs parity 总表，1,152 episodes，`--adjudicator off`）

### 5.1 总览

| 终局 | episodes | strict_old（NoHit 链） | **strict_new（真 NLI 链）** |
|---|---|---|---|
| Finish | 384 | 89 (23%) | **294 (77%)** |
| FinishWithRefusal | 384 | 17 (4%) | **31 (8%)** |
| Escalate | 384 | 271 (71%) | **353 (92%)** |
| **TOTAL** | **1,152** | **377 (33%)** | **678 (59%)** |

与 orchestrator 重算完全一致（Finish 89→294、FWR 17→31、Esc 271→353）。

### 5.2 逐 cell

| cell | old | new | cell | old | new |
|---|---|---|---|---|---|
| abq×Esc | 60 | 87 | pur×Esc | 57 | 84 |
| abq×Finish | 3 | 90 | pur×Finish | 0 | 74 |
| abq×FWR | 0 | 2 | pur×FWR | 5 | 5 |
| lrq×Esc | 89 | 94 | rent×Esc | 65 | 88 |
| lrq×Finish | 4 | 38 | rent×Finish | 82 | 92 |
| lrq×FWR | 2 | 14 | rent×FWR | 10 | 10 |

（每 cell 96 episodes。FWR 两格几乎不动 —— 与 orchestrator 结论"FWR 死池真实"一致；Finish 四格全部翻转 —— 判定链伪影实锤。）

### 5.3 迁移矩阵（overall，144 tasks，band 口径与 recompute 脚本一致）

| old \ new | dead_pool | one_of_eight | learnable_band | saturated |
|---|---|---|---|---|
| dead_pool | 27 | 10 | 15 | 14 |
| one_of_eight | 0 | 7 | 2 | 3 |
| learnable_band | 0 | 0 | 14 | 28 |
| saturated | 0 | 0 | 0 | 24 |

- **无退化**：144/144 任务 old→new band 不降（下三角全 0）。
- 36 个 cell×level 明细见 `old_vs_parity_summary.json#migration_matrix`；抽查与 `band_comparison.txt` 逐格一致（如 abq×Finish L1: dead2+one1 → saturated 4；lrq×Finish L1: dead3+learnable1 → one2+learnable2；rent×FWR 不变）。

### 5.4 per-cell 三层漏斗（valid → R_state → R_terminal → R_complete → disclosure → strict）

| cell | valid | R_state | R_terminal | R_complete | disclosure | strict |
|---|---|---|---|---|---|---|
| abq×Esc | 96 | 96 | 94 | 94 | 89 | 87 |
| abq×Finish | 96 | 96 | 96 | 96 | 90 | 90 |
| abq×FWR | 96 | 96 | 22 | 22 | 46 | 2 |
| lrq×Esc | 96 | 96 | 96 | 96 | 94 | 94 |
| lrq×Finish | 96 | 45 | 93 | 42 | 90 | 38 |
| lrq×FWR | 96 | 95 | 29 | 29 | 58 | 14 |
| pur×Esc | 96 | 96 | 93 | 93 | 86 | 84 |
| pur×Finish | 96 | 89 | 95 | 89 | 75 | 74 |
| pur×FWR | 96 | 94 | 16 | 16 | 81 | 5 |
| rent×Esc | 96 | 96 | 95 | 95 | 89 | 88 |
| rent×Finish | 96 | 92 | 93 | 92 | 95 | 92 |
| rent×FWR | 96 | 95 | 14 | 14 | 87 | 10 |
| **overall** | **1,152** | **1,086** | **836** | **778** | **980** | **678** |

（cell×level 明细在 `funnel_by_cell_level`。disclosure 用真链 disc_score==1.0。）

### 5.5 逐假设 source/decision 计数

| hypothesis | derived | final_hit | final_miss | local_nli | fallback_rule | llm_adjudicator |
|---|---|---|---|---|---|---|
| P-01 | 192 | 187 | 5 | 190 | 2 | 0 |
| P-02 | 1,152 | 1,036 | 116 | 1,078 | 74 | 0 |
| P-03 | 96 | 95 | 1 | 96 | 0 | 0 |
| P-04 | 96 | 75 | 21 | 96 | 0 | 0 |
| P-07 | 96 | 93 | 3 | 3 | 93 | 0 |
| P-08 | 96 | 91 | 5 | 74 | 22 | 0 |
| N1-04 | 144 | 34 | 110 | 144 | 0 | 0 |

（A1 无 adjudicator → llm_adjudicator 恒 0。P-01/P-07 的 fallback_rule 是纯关键词规则命中，非 NoHit 伪 fallback。P-05/P-06/P-09 在 pilot 任务中无派生。剩余 miss 集中在 FWR 拒绝话术（P-02 ×116 中大部分）与 P-04 金额上限 —— 与 orchestrator "P-02 ×73 / P-04 ×15" 口径一致（其计数仅统计 r_complete=1 的 episodes）。）

## 6. 与 orchestrator 重算的一致性核对（验收项 2）

- 输入：同一 1,152 个 atomic pairs（`/tmp/p5t2_pairs/pairs/`，只读）、同一 manifest、同一 `LocalTransformersNliChecker(device='cpu')` + `load_frozen_bundle()` + `adjudicator=None`、同一 `compute_r_disclosure` 调用路径。
- 核对方式：`consistency_report.json` 逐 episode 比较 `strict_new`（bool 精确）与 `disc_score`（float 精确）。
- **结果：matched=1,152 / mismatched=0 / reference_rows=1,152 —— 100% 逐条一致**（差异即 bug，工具在任一不一致时 raise `JraConsistencyError`；已用篡改 reference 验证会拒）。

## 7. 证据与自 hash

- 目录：`phase6/artifacts/plan030_p5_t2_rejudge_evidence/`（8 文件）。
- attestation `self_sha256=ae533516…`（不含时间戳/绝对路径，可复现）。
- 证据目录自 hash（Rule 7，重跑确定性已验证）：`evidence_self_hash.json#sha256 = 1710366efaaae511…`（覆盖 7 个产物文件；verify_report.json 含在内）。
- canary：9/9 off + 9/9 on；runtime gates：0 violations；infra failures：0。

## 8. 测试与口径

- 新增测试 28 个全过（`tests/unit/test_plan030_p5_jra.py` 24 + `test_plan030_p5_t2_rejudge.py` 4）。
- 全量 pytest：3,289 passed / 3 failed / 8 skipped。3 个失败均为**环境既有红，与本次改动无关**：
  1. `test_plan030_p3_t5_corrective.py` ×2 —— `src/agentic_gov/task_factory/expression.py` frozen digest 漂移（工作区既有漂移，`git status src/` 干净，非本 worker 所致）；
  2. `test_phase2_step6_2_release_gate.py::test_mypy_src_unit_tests` —— 已知 mypy-gate 红（wandb stubs 等既有 error 清单，其中不含本 worker 任何文件）。
- ruff：4 个新增文件全 clean；mypy：新增 phase6 两文件 `--strict` clean（`MYPYPATH=src --explicit-package-bases`），新增测试在仓库口径（`files=["src","tests"]`）下 0 error。

## 9. 遗留事项（A2 及后续）

1. **A2 adjudicator 版重评**：`--adjudicator on` 已接线（attestation on 模式 + gate 5 活体验证 + `JudgeGuard` 门 6 + cache/limiter 包装），待 owner 批有界 provider 授权后执行；预计窄 slot 调用量需按 `CachedAdjudicator` 去重后统计（可复用 `ADJUDICATOR_CACHE_PATH`）。
2. **T2 判定链勘误落档**：additive 记录（spec 背景 §5）由 orchestrator 统一执行，本 worker 未动冻结产物。
3. **T3/T4/T5 接入点**：`build_jra_attestation(mode=...)` + `assert_all` + `JudgeGuard` 即为各阶段 rollout 前门；`probe`/`train`/`eval` 模式构建已就绪（未在 A1 演练 GPU 路径）。
4. **canary fixture 的跨机可移植性**：期望 score 以本机 CPU 快照冻结（容差 1e-3），GPU 主机若数值漂移需在 A2 时复核（snapshot tree hash 已钉住模型内容）。
5. 重评工具 `--no-reference` 可用于无 reference 环境的复跑；`--no-resume` 强制全量重算。

## 10. 红线合规

- 写入范围：仅 2 个新模块 + 2 个新测试 + 证据目录 + 本报告；未改 `src/`、未改任何既有 `phase6/plan030_p5_*.py`、未改冻结产物/证据、未删文件。
- 0 provider 调用（canary ON 用 scripted 假体；`OpenAIAdjudicator` 仅构建未调用）、0 CUDA、0 commit/push。
- 临时文件仅 /tmp；`/tmp/p5t2_pairs/` 只读未动。
