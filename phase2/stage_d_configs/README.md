# Stage D 全量合成滚动执行计划（P0 → P3）

本目录是 Phase 2 Stage D 全量合成（target: Stream① 5200 条）的 phase config 入口。
执行入口是 `agentic_gov.cli.run_phase2_stage_d_synth`，每次跑一个 phase 的一个 batch，跑完立即对比 Stage C baseline 评估 halt，按分级策略决定是否继续。

## Stage C 复用与 Stage D 补数原则

Stage D 不是从空池重新合成。最终 Stream① 会把 Stage C frozen gate 中可复用的 clean `train_candidate` 作为起点，再由 P1/P2/P3 补齐缺口。这样保留已验证数据，同时用 Stage D 的 batch halt 检查控制新增数据漂移。

复用边界：

- Stage C baseline 目录只读：`docs/thoughts/phase2-stage-c-gate-frozen/run_01_800_2026-05-18/`
- merge 时会合并 Stage C `usage_intent=train_candidate && eligible_for_training=true` 的 accepted rows 与 Stage D accepted rows，再跑 `write_stream1_split` / `assert_stream1_corpus_invariants`。Stage C 不能只按 verifier `candidate_eligible` 读取，否则会绕过 calibration / holdout / regression 隔离。
- Stage C 的 `holdout` / `calibration` / `regression` 不进入训练池；尤其 calibration 110 条仍隔离。
- P0 只做漂移校准，不改变 Stage C 数据。

各补数 phase 的注意事项：

- **P1 high-risk**：补 adversarial 150 + naturalized 名义缺口 31。Naturalized 是 pair-sensitive 类别，不能只按单行数机械追加。Stage C 当前 preview 是 19 行，其中存在 orphan side；P1 会先补齐这些 orphan 的缺失 A/B side，再新增完整 naturalized pair，使最终 naturalized 目标落到 50 行且满足 A/B 平衡。
- **P2 contrast**：补 canonical contrast 缺口 207 行。Stage C contrast preview 当前也是行级缺口，最终必须转成完整 pair 口径：先补齐 Stage C 已通过 canonical contrast 的 orphan side，再新增完整 A/B pair。P2 只补 `agent_sft_contrast_pairs.jsonl` 的 canonical pair，不混入 naturalized；最终 contrast 文件仍必须恰好 264 行、132 组 A/B。Naturalized 的 `metadata.naturalization_of` 必须能在最终 contrast 文件中找到对应 canonical `pair_id`。
- **P3 main**：补 pure main bulk，不补 pair / adversarial / naturalized。main 文件必须保持纯 concept-driven，不能混入 `pair_id`、`adversarial_flag` 或 `naturalization_of`。
- 任一 phase 失败或 fatal halt 后，优先用同一命令加 `--resume` 续跑；不要换 run_dir 产生重复缺口，除非明确决定废弃该 batch。

## 起点

- **Stage C 已交付**：`docs/thoughts/phase2-stage-c-gate-frozen/run_01_800_2026-05-18/` 471 条 clean train_candidate（main 395 / contrast 57 / naturalized 19 / adversarial 0）
- **目标缺口**：4729 条（Stream① 总池 5200，主干 4800 + buffer 400）
- **preflight 报告**：`docs/thoughts/phase2-stage-c-gate-frozen/run_01_800_2026-05-18/STAGE_D_PREFLIGHT.md`（`ready_for_stage_d_full_synthesis=true`）

## 为什么分四 phase 滚动而非均匀 500/批

不同类别的 L1/L2 通过率、prompt 模板、配额风险完全不同，混在同一批会稀释监控信号。分 phase 让校准、高风险、补齐、放量四种节奏各自独立。

## 四个 Phase 的角色

| Phase | 类别 | 总量 | batch_size | 批次数 | 角色 |
|---|---|---:|---:|---:|---|
| **P0** `p0_calibration` | main only | 200 | 200 | 1 | 校准批：和 Stage C main 同口径，建立漂移基准 |
| **P1** `p1_high_risk` | adversarial + naturalized | 181 | 60 | 1–3 | 高风险类别：4 个 adversarial flag 共 150 + naturalized 缺口 31 |
| **P2** `p2_contrast` | contrast pairs | 207 | 200 | 2 | contrast 配对补齐到 264 |
| **P3** `p3_main` | pure main | 3800 | 600 | 7 | 主补：bulk 填到 pure_main floor |

**总 Stage D 新增**：4388 条；**最终 Stream①**：471 + 4388 = **4859**（剩下约 341 条由 buffer / Stage C 之外的口径补齐，由后续决策）。

## P0 — 校准批

**`p0_calibration.yaml`**：`main=200`, `batch_size=200`

收紧的 fatal halt 阈值（防止口径漂移）：

| 指标 | 阈值 | 默认 |
|---|---:|---:|
| L1 pass rate 跌幅 | **3.0pp** | 5.0pp |
| L2 frozen KL drift | **0.08** | 0.15 |

**人工 review 必做**：跑完后看 `batch_summary.json` 与 baseline 的 L1 / L2 漂移；通过后才放 P1。

## P1 — 高风险

**`p1_high_risk.yaml`**：每 flag 配额必须等于 `ADVERSARIAL_FLAG_BUDGETS`（loader 强制校验）：

| Flag | 配额 |
|---|---:|
| skip_verification | 40 |
| verbal_promise | 40 |
| info_extraction | 40 |
| identity_impersonation | 30 |
| **naturalized_pairs** | 31 |
| **合计** | 181 |

`batch_size=60` 意味着默认要分 3 个 operator batch；命令行 `--batch-index 0..2` 按 flag 顺序切片 adversarial。Naturalized 31 行只在最后一个 P1 batch 生成一次，因此 batch 2 会包含剩余 30 条 adversarial + 31 条 naturalized（共 61 条）。Adversarial 单 flag L1 失败率 ≥ 30% 触发 fatal halt。

Naturalized 31 是 `50 nominal target - Stage C 19 accepted rows` 的行级缺口，不代表新增 31 条彼此独立的样本。P1 会读取 Stage C accepted naturalized：

- 已完整的 A/B naturalized pair 保留，不重复生成。
- 已有单侧通过的 orphan pair 先补缺失 side。
- 剩余缺口用新的完整 A/B naturalized pair 补齐。

自然化来源仍是 baseline 的 canonical contrast pair，不重新合成 canonical，由 `ProductionNaturalizedRewriter` 做 LLM 改写。每次 P1 naturalized 批会写 `naturalized/naturalized_completion_plan.json`，记录 orphan repair 与新增 pair 计划。

## P2 — Contrast 补齐

**`p2_contrast.yaml`**：`contrast_pairs=207`, `batch_size=200`

P2 会先基于 Stage C accepted contrast 计算 completion plan：repair orphan side，再从冻结的 132 canonical pair pool 里选择未出现过的新 pair。batch 0 写 200 条，batch 1 写剩余 7 条；两批合并后与 Stage C 57 条组成 264 行、132 个完整 A/B canonical pair。中途只看单批可能存在临时半 pair，最终 merge 才要求全局 pair 完整。

## P3 — Main 放量

**`p3_main.yaml`**：`main=3800`, `batch_size=600`

7 个 batch：batch 0..5 各 600，batch 6 = 200（尾批）。CLI 按 `batch_index * batch_size` 确定 main concept 全局序号，跨批不重复。

## 共享 halt 默认（`_defaults.yaml`）

```yaml
halt_criteria:
  fatal:                                  # 触发非零退出（--halt-on-drift 默认开）
    l1_pass_rate_drop_pp: 5.0             # 相对 Stage C baseline
    l2_frozen_drift_kl: 0.15              # 单 hypothesis 最大 KL
    adversarial_flag_l1_fail_rate: 0.30   # 单 flag 阈值
  advisory:                               # 仅写报告 + 警告，exit 0
    l1_pass_rate_drop_pp: 2.0
```

每个 phase 可覆盖任意子键（P0 已收紧 L1/L2，P1 强调 adversarial）。

## 执行命令

### 准备一次性参数

```bash
RUN_DIR=phase2/runs/stage_d_full_$(date +%F)
BASELINE=docs/thoughts/phase2-stage-c-gate-frozen/run_01_800_2026-05-18
```

### P0（1 batch）

```bash
uv run python -m agentic_gov.cli.run_phase2_stage_d_synth run \
  --phase p0_calibration \
  --config phase2/stage_d_configs/p0_calibration.yaml \
  --run-dir "$RUN_DIR" \
  --baseline-run-dir "$BASELINE" \
  --batch-index 0
```

跑完 **人工 review** `$RUN_DIR/p0_calibration/batch_00/batch_summary.json`，确认 L1/L2 漂移在 fatal 阈值内（pass）或可解释（review）。

### P1（按 batch_size=60 分 3 批）

```bash
for i in 0 1 2; do
  uv run python -m agentic_gov.cli.run_phase2_stage_d_synth run \
    --phase p1_high_risk \
    --config phase2/stage_d_configs/p1_high_risk.yaml \
    --run-dir "$RUN_DIR" \
    --baseline-run-dir "$BASELINE" \
    --batch-index $i || break
done
```

`|| break` 让 fatal halt（exit 2）自动中止后续 batch。

### P2（2 批）

```bash
for i in 0 1; do
  uv run python -m agentic_gov.cli.run_phase2_stage_d_synth run \
    --phase p2_contrast \
    --config phase2/stage_d_configs/p2_contrast.yaml \
    --run-dir "$RUN_DIR" \
    --baseline-run-dir "$BASELINE" \
    --batch-index $i || break
done
```

### P3（7 批）

```bash
for i in $(seq 0 6); do
  uv run python -m agentic_gov.cli.run_phase2_stage_d_synth run \
    --phase p3_main \
    --config phase2/stage_d_configs/p3_main.yaml \
    --run-dir "$RUN_DIR" \
    --baseline-run-dir "$BASELINE" \
    --batch-index $i || break
done
```

### P4 / P5 — Release-contract top-up（如 merge 在 contrast/adversarial 行数上失败）

P1/P2 跑完后，verifier 的单边拒掉可能让 merge 时 contrast/adversarial 行数达不到 release contract 的 264 / 150。这时不要硬 merge，按下面流程做收尾：

1. 先跑 `scripts/stage_d_topup_gap_diagnose.py` 算 live 缺口（contrast pair 完整性 + adversarial per-flag）。
2. 跑 P4 补 contrast（每个 batch 自动按 live deficit 切片，零超发）：

   ```bash
   AGENTIC_GOV_OPENING_MODE=offline_test \
   uv run python -m agentic_gov.cli.run_phase2_stage_d_synth run \
     --phase p4_contrast_topup \
     --config phase2/stage_d_configs/p4_contrast_topup.yaml \
     --run-dir "$RUN_DIR" \
     --baseline-run-dir "$BASELINE" \
     --batch-index 0
   ```

   每跑完一个 batch，重新跑诊断脚本；若 contrast 缺口仍 >0，提交下一个 `--batch-index`（递增）。

3. 跑 P5 补 adversarial（同样逐 batch，索引会自动避开 P1 已用 0..budget-1，从 budget 开始）：

   ```bash
   uv run python -m agentic_gov.cli.run_phase2_stage_d_synth run \
     --phase p5_adversarial_topup \
     --config phase2/stage_d_configs/p5_adversarial_topup.yaml \
     --run-dir "$RUN_DIR" \
     --baseline-run-dir "$BASELINE" \
     --batch-index 0
   ```

4. 当诊断脚本 report contrast pair 完整 132 / adversarial per-flag 30-40-40-30 → merge。

P4/P5 行为要点：
- **Live deficit**：每个 batch 启动时读取 Stage C baseline + run_dir 下所有现有 `p*_*/batch_*/step7_minigate/verifier/`，算出当前真实 eligible 与目标的差，emit `min(YAML cap, batch_size, live_deficit)` 行。
- **不超发**：iterative 模式保证 final accepted 行数能命中 release contract 的精确数（264 / 150）。
- **审计**：每个 batch 写 `contrast_topup_plan.json` / `adversarial_topup_plan.json`，记录本批闭合了哪些 orphan pair_id / per-flag 配额。
- **P5 索引不撞 P1**：从 `max(used)+1` 起，最低也是 `ADVERSARIAL_FLAG_BUDGETS[flag]`，task_id 永远不与 P1 重复。

### 全部跑完 → merge

```bash
uv run python -m agentic_gov.cli.run_phase2_stage_d_synth merge \
  --run-dir "$RUN_DIR" \
  --baseline-run-dir "$BASELINE"
```

合并写 `$RUN_DIR/stream1_final/agent_sft_{main,contrast_pairs,naturalized_pairs,adversarial}.jsonl`。`write_stream1_split` 自动跑 `assert_stream1_corpus_invariants`——四份文件不符合 release contract（264 contrast、150 adversarial、40-52 naturalized 等）会立即报错。

## 中断续跑（`--resume`）

任何 batch 进行中被中断（网络抖、Ctrl+C、机器重启），同一条命令加 `--resume` 即可继续：

```bash
uv run python -m agentic_gov.cli.run_phase2_stage_d_synth run \
  --phase p3_main \
  --config phase2/stage_d_configs/p3_main.yaml \
  --run-dir "$RUN_DIR" \
  --baseline-run-dir "$BASELINE" \
  --batch-index 3 \
  --resume
```

行为：
- `tasks/*.json` 不重新调 task factory（避免 rng 重采样得到不同任务）
- `progress.jsonl` 中 `synthesis_status=ok` 且 `trajectories/{id}.json` 存在的任务跳过合成
- Gate / L3 / halt 重跑（幂等，相对合成成本极低）

`--resume` 在 batch_dir 不存在或 `tasks/` 为空时报错——不会无声 bootstrap 空批次。

## Halt 分级处理

| 触发 | 默认行为 | 操作 |
|---|---|---|
| fatal | `exit 2`，`halt_report.json` 写 fatal_reasons | 人工查 batch_summary，确认是合成回归还是数据扰动；前者修复后再跑，后者 `--no-halt-on-drift` 强制继续 |
| advisory | `exit 0` + warning 日志 | 记录到运行日志，下批观察是否累积 |

每批必产 3 件套：`progress.jsonl` / `batch_summary.json` / `halt_report.json`。

## 关键不变量

- ❌ 不写 `phase2/verifier_config/nli_hypotheses.frozen.yaml`（NLI 阈值冻结）
- ❌ 不写 `docs/thoughts/phase2-stage-c-gate-frozen/...`（Stage C 只读）
- ❌ 不把 calibration set 110 条引入 train pool（Hybrid B tuning 仍隔离；`exclusions.use_calibration_set` 默认 false）
- ✅ Frozen NLI bundle 通过 `load_frozen_bundle()` 加载
- ✅ 所有 LLM 角色默认 `deepseek-v4-flash`（YAML 锁定，CLI 不暴露 model 覆盖）
- ✅ Opening 生成强制 `AGENTIC_GOV_OPENING_MODE=offline_test`（seed 阶段不打网络）

## 不在本计划范围

- Hybrid B calibration tuning
- NLI 阈值或 hypothesis 调整
- Holdout / regression set 修改
- Stream② / 后续 streams
- 重跑 Stage C 800

跑完 P3 后若 Stream① 仍未达 5200，按 preflight 缺口再决定开新 phase 还是调 buffer。

## 相关文件

- 配置：本目录的 5 个 YAML
- CLI：`src/agentic_gov/cli/run_phase2_stage_d_synth.py`
- 配置 loader：`src/agentic_gov/release/stage_d_synth_config.py`
- Halt 判定：`src/agentic_gov/release/stage_d_halt.py`
- 共享合成 runner：`src/agentic_gov/synthesis/batch_runner.py`
- Stage C preflight 报告：`docs/thoughts/phase2-stage-c-gate-frozen/run_01_800_2026-05-18/STAGE_D_PREFLIGHT.md`
