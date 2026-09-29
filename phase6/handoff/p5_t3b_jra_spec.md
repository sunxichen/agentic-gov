# P5-T3b 阶段 A1 — Judge Runtime Attestation（JRA）Spec v0.1

> Orchestrator 设计交付，2026-08-09。供 worker 实现的绑定契约 + owner 审阅依据。
> 背景：T2 probe 的 receipt/freeze 声明 `adjudicator_on=true` + judge parity，但 executor
> 实际传 `_NoHitChecker()` + `adjudicator=None` → disclosure 判定退化为纯关键词 fallback，
> 导致 Finish 死池伪影（真 NLI 链重算：Finish strict 89→294/384，证据
> `phase6/artifacts/plan030_p5_t2_judge_chain_recompute_evidence/`）。
> 目标：让"同一 judge"从配置声明变成**运行时证明**，T2 重评 / T3 learnability probe /
> T4 reward / T5 eval 共用；任何与声明不符的 judge 必须在首个 rollout 前 fail-closed。
> Owner 决策（2026-08-09）：adjudicator **全程开启**（T2 重评/T3/T4/T5 统一 hybrid 链）。

## 1. JRA 必须证明的字段（attestation 内容）

### 1.1 Reward 层
- reward formula version（`phase6_reward_v3_terminal_gated_outcome`）
- v3 config binding ID + config_sha256
- frozen bundle：nli_bundle_sha256 + bundle 文件路径（`phase2/verifier_config/nli_hypotheses.frozen_v2.yaml`）+ 逐 hypothesis 有效阈值（含 override 后 P-03=0.9 / P-04=0.9 的 provenance）

### 1.2 NLI 层
- checker class（`LocalTransformersNliChecker` 或 `HttpNliChecker`）
- local 模式：model id + snapshot 目录内容 hash（tree hash）+ max_length + device + dtype
- http 模式：endpoint health check + 协议版本 + server model identity
- runtime hypothesis 版本：`runtime_paraphrase_v2_stage_a_hybrid`

### 1.3 Adjudicator 层
- enabled=true（P5 正式路径硬要求）
- client class（`OpenAIAdjudicator` / 包装）
- model id（deepseek-v4-flash）+ base_url 的规范化类别（非秘密）
- prompt 版本（`adjudicator_prompt_v2` 及窄 slot prompt 版本）
- temperature=0 / enable_thinking=false / max_tokens / timeout / retry 策略 / 空响应重试
- cache 配置（`ADJUDICATOR_CACHE_PATH` 开/关）+ 并发 limiter 配置

### 1.4 Runtime 层
- `attach_reward_breakdown` / `compute_reward` / `compute_r_disclosure` / hybrid resolver
  （`resolve_p02` / `resolve_narrow_p`）的代码内容 hash
- 调用实参的 class/字段 attestation（不是只打印 env 值）

### 1.5 Diagnostics 层（逐 hypothesis 必须产出）
- score / threshold / hit / final_hit / source / reason_code
- per episode：disclosure hit/miss IDs、按 source 的计数
- adjudicator 调用记录：model / prompt_version / 是否 cache hit / 是否 error

## 2. fail-closed 运行时门（任一违反 → 首个 rollout 前拒绝）

1. checker class 为 dummy/fake/no-hit（`_NoHitChecker` 类或等价）→ 拒绝
2. adjudicator 为 None（P5 正式路径 `adjudicator_on=false`）→ 拒绝
3. local 模式模型未加载 / snapshot hash 与 attestation 不符 → 拒绝
4. http 模式 health check 失败 / model identity 不符 → 拒绝
5. prompt 版本 / model id 与 attestation 漂移 → 拒绝
6. adjudicator 请求异常：**不得静默回退为 local verdict 继续当 parity-clean** →
   该 episode 标 `JUDGE_INFRA_FAILURE`、invalid；按冻结 resume 策略重试；超预算整 run fail-closed
7. diagnostics 缺字段（逐假设记录不完整）→ 拒绝
8. canary 校验失败（见 §3）→ 拒绝

## 3. Canary 轨迹（启动时运行，比较完整 concept records 而非最终 0/1）

固定 8-10 条轨迹，覆盖：
- P-01 processing_time fallback 命中
- P-02 fallback 命中 + P-02 local-hit-需确认（adjudicator 调用路径）
- P-03 / P-04 local NLI 命中路径
- P-07 hybrid-only 路径（threshold=0，只能 fallback/adjudicator）
- P-08 force-review 路径（local hit 也必须过 adjudicator）
- N1-04 safety 负向假设不误报

canary 轨迹 + 期望 decision records 作为冻结 fixture（hash）。

## 4. 使用方与接口

```python
# 构建（从 receipt/env/代码自省）
att = build_jra_attestation(receipt=..., mode="t2_rejudge" | "probe" | "train" | "eval")
# 校验（fail-closed；返回 violations 或 raise）
att.assert_consistent()          # 字段间一致性（如 receipt.adjudicator_on 与运行时实例）
att.assert_runtime(env=os.environ)  # 运行时实例与 attestation 一致
# 产生 judge
nli, adjudicator = att.build_judge()  # checker + (adjudicator | raise)
# 证据
att.dump_evidence(dir=...)       # attestation json + 代码 hash 清单 + canary 结果
```

- `mode` 决定硬性：`t2_rejudge`/`probe`/`eval` 要求 adjudicator on；`train` 允许显式
  owner 批准的差异（本 board 当前无此差异——owner 已定全程 on，故全部模式要求 on）。
- 输出 self-hash 冻结（Rule 7：不含时间戳/绝对路径/活体测量）。

## 5. 本阶段交付物（A1，CPU）

1. `phase6/plan030_p5_jra.py`：attestation schema/构建/校验 + canary runner + diagnostics 校验
2. `phase6/plan030_p5_t2_rejudge.py`：读 T2 atomic pairs（`merged/pairs/*.json`）+ pilot
   manifest（`phase6/data/plan030_p5_t3a_pilot_live_v1/tasks.jsonl`），用 JRA judge
   （真 NLI 本地 + adjudicator 可选）重算 1,152 条 → `old_vs_parity` 报告：
   - 逐假设 source/decision 计数（local_nli / fallback_rule / llm_adjudicator）
   - cell×level 新旧 strict band 迁移矩阵
   - per-cell 三层漏斗（valid→R_state→R_terminal→R_complete→disclosure→strict）
   - `--adjudicator on|off` 开关（off = A1 CPU 结果；on = A2 provider 授权后跑）
3. 测试（canary fixture + fail-closed 变异实验：NoHit checker、None adjudicator、
   hash 漂移、缺 diagnostics 各自必须拒绝）
4. 证据目录 `phase6/artifacts/plan030_p5_t2_rejudge_evidence/`

## 6. 写入范围 / 红线

- 允许写：`phase6/plan030_p5_jra.py`、`phase6/plan030_p5_t2_rejudge.py`、
  `phase6/artifacts/plan030_p5_t2_rejudge_evidence/`、`tests/`（新增测试文件）、
  `phase6/handoff/`（报告）
- 禁止：改 `src/`、改任何既有 `plan030_p5_*.py`、改冻结产物/证据、commit/push、
  provider 调用、CUDA/训练/评测
- 复用既有真链代码：`src/agentic_gov/verifier/nli.py:LocalTransformersNliChecker`、
  `src/agentic_gov/verifier/hybrid.py`（resolve_p02/resolve_narrow_p）、
  `src/agentic_gov/reward/disclosure.py:compute_r_disclosure`、
  `phase2/verifier_config/nli_hypotheses.frozen_v2.yaml`（`load_frozen_bundle`）
- 仓库口径：ruff + mypy --strict 对新增文件；pytest 不新增 fail（已知红：
  mypy-gate wandb 2 条，干净环境口径）

## 7. 验收

- `verify` 类自检（attestation 自 hash + canary 全过 + 变异实验全拒）PASS
- 无 adjudicator 重评结果与 orchestrator 已做的真 NLI 重算
  （`phase6/artifacts/plan030_p5_t2_judge_chain_recompute_evidence/recomputed_rows.jsonl`）
  逐条一致（strict_new 100% 一致；同一 checker/bundle）
- 报告含迁移矩阵与漏斗；证据目录 self-hash
