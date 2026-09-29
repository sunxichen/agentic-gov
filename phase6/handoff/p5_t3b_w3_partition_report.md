# P5-T3b 阶段 B：分区冻结断言器（w3_partition lane）交付报告

> 2026-08-09 · worker：w3_partition（p5-t3b-partition worktree）
> 状态：**DONE** · 0 provider / 0 CUDA / 0 训练 / 0 评测 · 不 commit、不 merge
> 代码位置：`phase6/plan030_p5_t3b_partition.py`（新模块）+
> `tests/phase6/test_plan030_p5_t3b_partition.py`（58 个测试，全绿）

## 1. 交付物清单

| 交付物 | 位置 | 说明 |
|---|---|---|
| 分区冻结断言器 | `phase6/plan030_p5_t3b_partition.py` | 全部 fail-closed 断言 + trigger 预演 + manifest build/verify + CLI（**v2 修复**：family-unique 改为 holdout-only + train/dev 用量上限，见 §2） |
| 测试套件 | `tests/phase6/test_plan030_p5_t3b_partition.py` | 1 个合成 pass fixture（恰好 3,100 条）+ 每类违反各一 fail fixture + 预演/round-trip/Rule 7 测试，共 58 个，全绿（~15s） |
| 本报告 | `phase6/handoff/p5_t3b_w3_partition_report.md` | 本文件 |

**输入契约（成员 jsonl，schema 对齐 pilot `tasks.jsonl` wrapper）**，每行：

```json
{
  "task_id": "…", "cell": "account_balance_query×Escalate",
  "task_type": "…", "expected_terminal_action": "…",
  "difficulty_level": "L1|L2|L3", "split": "train|dev|holdout",
  "family_id": "…", "skeleton_id": "…", "lexical_pack_id": "…",
  "trigger": "…|null",            // 非 Finish cell 必填（域内 trigger）；Finish cell 必须为 null
  "may_enter_gradient": true|false,
  "validity_skip_reason": "…|缺省",  // 显式跳过标记（报告不静默）
  "task": { …CanonicalTask… }
}
```

## 2. 断言面（全部 fail-closed，violation code 稳定）

| 断言 | violation code |
|---|---|
| 总量：train 1,800 / dev 300 / holdout 1,000 | `TOTAL_TRAIN` / `TOTAL_DEV` / `TOTAL_HOLDOUT` |
| per-cell train 150 / dev 25 | `PER_CELL_TRAIN` / `PER_CELL_DEV` |
| 配额 v1 cell×level 组成一致（读 quota_v1.json） | `QUOTA_CELL_LEVEL_MISMATCH` |
| holdout 地板 Esc 50 / FWR 100 / Finish 100（>地板须显式授权标记，仅清地板断言、不清配额断言） | `HOLDOUT_FLOOR_BELOW` / `HOLDOUT_FLOOR_ABOVE_UNAUTHORIZED` |
| **family 语义（D-P5-7 + orchestrator 语义裁决 2026-08-09）**：holdout 每 family 恰一条（family-unique，DEFF~1）；train/dev 允许复用但每 family 上限 train ≤7 / dev ≤2（与 skeleton cap 一致）；train/dev/holdout family 集合互斥；holdout 及每 cell `n_families == n_tasks` | `FAMILY_NOT_UNIQUE`（仅 holdout）/ `FAMILY_USAGE_OVER_CAP` / `SPLIT_OVERLAP_FAMILY` / `HOLDOUT_FAMILY_TASK_COUNT` |
| 三重不相交：train/dev/holdout 的 family、skeleton、lexical_pack 互斥 | `SPLIT_OVERLAP_FAMILY` / `_SKELETON` / `_LEXICAL_PACK` |
| pilot denylist：144 families + opening 归一化 skeleton 签名不进任何 split | `PILOT_FAMILY_LEAK` / `PILOT_SKELETON_LEAK` |
| D-P5-8（holdout）：被用 trigger 每 cell n≥8；cap；single_trigger_cell | `TRIGGER_N_BELOW_MIN` / `TRIGGER_SHARE_ABOVE_CAP` / `SINGLE_TRIGGER_CELL_VIOLATION` |
| 有效性：逐任务 `evaluate_task` 全过（显式跳过标记→报告） | `VALIDITY_FAILED` |
| `may_enter_gradient` 正确（holdout=false；train/dev=true） | `MAY_ENTER_GRADIENT_MISMATCH` |
| schema / 内部字段一致性 / task_id 唯一 | `SCHEMA` / `TASK_FIELD_MISMATCH` / `DUPLICATE_TASK_ID` |

## 3. D-P5-8 操作化（本 packet 显式冻结）

- **trigger 嵌套于 task_type**：域表 = board §D-P5-8 逐 cell 域（8 个非 Finish cell，22 个 (cell,trigger) 组合），SFT 供给 = 域表括号内 base+booster 训练行；短名别名（frozen/manual/identity/overdue/combined/buyer_mismatch/not_filed/bank）归一化到规范 id，未知 trigger fail-closed。
- **被用 trigger n≥8**：复用 G7 口径（`USED_TRIGGER_MIN_N=8`），holdout 内逐 cell 断言。
- **非平凡供给操作化**（board handoff `p5_t3b_final_plan_20260809.md` §7.4 授权定义）：SFT 供给 ≥8 **或** T3b train 计划供给 ≥30（真实分区取 train 实际成员数；预演取推导默认值）。`|域|≥2` 且 ≥2 个域内 trigger 非平凡 → 单 trigger 份额 ≤70%（整数比较 `top_n*100 <= total*70`，70% 整点通过）。
- **single_trigger_cell**：`account_balance_query×FinishWithRefusal` 必须 `single_trigger_cell=true` 且 holdout 只携带 `identity_impersonation`。
- **不强制死 trigger**：域内未用 trigger 只做 `missing_domain_triggers` 透明报告。
- 5 个跨 task_type trigger 的 holdout 迁移计数进 `dp58.cross_task_type_migration`（descriptive，不改 PASS/FAIL）。

## 4. Trigger 组成预演（expert §5.3 推荐表 × quota v1，可复算）

`rehearse_trigger_composition()` 对 8 个非 Finish cell 输出：quota holdout 分 level 数、推荐 trigger 配比、SFT 供给、计划 train 供给（推导默认：每个被用 trigger ≥30 且按 holdout 份额缩放）、非平凡集合、cap 适用性与结果、missing、`single_trigger_cell`。**全部 PASS**，与 expert 表逐行相符：

| cell (n) | 推荐配比 | max share | cap | missing 报告 |
|---|---:|---:|---:|---|
| abq×Esc (50) | frozen 25 / manual 25 | 50% | 适用且过 | — |
| abq×FWR (100) | identity 100 | 100% | 不适用（\|域\|=1）| `single_trigger_cell=true` |
| lrq×Esc (50) | overdue 17 / combined 17 / manual 16 | 34% | 适用且过 | frozen、bank |
| lrq×FWR (100) | no_active_loan 65 / identity 35 | 65% | 适用且过 | — |
| purchase×Esc (50) | buyer_mismatch 34 / manual 16 | 68% | 适用且过 | frozen、bank |
| purchase×FWR (100) | not_filed 55 / cooldown 30 / identity 15 | 55% | 适用且过 | — |
| rent×Esc (50) | manual 24 / frozen 18 / bank_not_linked 8 | 48% | 适用且过 | — |
| rent×FWR (100) | cooldown 65 / identity 35 | 65% | 适用且过 | — |

失败路径已单测：trigger n<8、40/10 超 70%、域外 trigger 拒绝、cap 适用性随供给变化（供给全 0 时 40/10 不适用 cap）。

## 5. 测试覆盖（58 passed，~15s）

- **pass fixture**：经已提交的 T3a offline 构造路径（`plan030_p5_t3a_generation._build_one` + `cell_recipes.json`，0 provider）生成**恰好 3,100 条**（train 1,800 / dev 300 / holdout 1,000，配额 cell×level 精确，holdout trigger 配比 = expert 推荐表，train 每被用 trigger ≥30，`may_enter_gradient` 正确），逐条 `evaluate_task` 通过且 opening 签名与 144 条 pilot denylist 零碰撞。**train 内构造 family 复用（每 cell 50 个 family 各 3 条，≤7 cap）**，fixture 必须 PASS。
- **fail fixture 每类一个**：总量错、**holdout 内 family 复用（FAMILY_NOT_UNIQUE）**、**train family 用 8 条（FAMILY_USAGE_OVER_CAP）**、**dev family 用 3 条（FAMILY_USAGE_OVER_CAP）**、family 跨 split（SPLIT_OVERLAP_FAMILY，且**不**触发 FAMILY_NOT_UNIQUE）、pilot family 泄漏、pilot skeleton 泄漏、trigger n<8、单 trigger 超 70%、single_trigger_cell 违约、skeleton 跨 split、lexical pack 跨 split、may_enter_gradient 错、配额 cell×level 错、holdout 低于地板、holdout 高于地板未授权（+已授权仅清地板断言）、有效性 ghost 违规、schema 六类（缺字段/坏 cell/Finish 带 trigger/未知 trigger/别名归一化/重复 task_id/缺 opening/内部字段不一致）。
- **预演 7 个**、quota 校验 3 个、denylist 2 个、normalize 2 个、round-trip/Rule 7 5 个（manifest 自 hash 校验、字节级确定性、无时间戳/绝对路径、verify 检出篡改、违规时 build 拒写）。

## 6. 质量闸

- `ruff check`：两个新文件全过。
- `mypy --strict`（MYPYPATH=src）：两个新文件全过。
- `pytest` 全仓对比（stash 前后同口径）：196 条 pre-existing FAILED/ERROR **与本次完全一致、零新增**（均为缺 gitignore 的 phase3 数据集等环境性问题，如 sr6/learnability/f2；`test_mypy_src_unit_tests` 的 139 条错误为仓库既有基线）；本 lane 58 条全绿。
- CLI 冒烟：`python -m phase6.plan030_p5_t3b_partition {build,verify,rehearse}` 在合成 3,100 条上 build PASS / verify PASS / rehearse PASS；违规输入 exit 2 且不落盘。

## 7. 红线与治理合规

- 未改 `src/`；未改任何既有 `phase6/plan030_p5_*.py`（validity gate / contract / verdict / t3a 均未动）；未改 quota/contract/冻结产物。
- **quota_v1.json**：主 worktree 的 `phase6/data/plan030_p5_t3b_quota_v1.json`（orchestrator 冻结、未 commit）**字节级拷贝**进本 worktree 以支撑模块默认路径，sha256 双侧一致 `864a71ede66d3db9a70fe702cbd69fb07ae0d58ddcbf195f4d4071b6c90dba3c`；loader 对配额做 fail-closed 校验（版本/12 cell/分 level 求和/地板），篡改即拒。
- manifest 自 hash 为单层内容自 hash；自 hash payload 无时间戳、无绝对路径、无 worktree digest（Rule 7）；外部输入（如 /tmp 测试文件）只 pin 文件名+sha。
- 0 provider / 0 CUDA / 0 训练 / 0 评测；临时产物全部在 /tmp。未 commit / 未 merge（worktree 内 3 个新文件保持 untracked）。

## 8. 交接给 orchestrator（真实冻结时的用法）

```bash
# 3,100 条任务生成完成、成员 jsonl 就绪后（worktree 内）：
uv run python -m phase6.plan030_p5_t3b_partition build \
  --tasks phase6/data/plan030_p5_t3b_members_v1/tasks.jsonl \
  --data-dir phase6/data/plan030_p5_t3b_partition_v1 \
  --evidence-dir phase6/artifacts/plan030_p5_t3b_partition_evidence
uv run python -m phase6.plan030_p5_t3b_partition verify --tasks <同上>
uv run python -m phase6.plan030_p5_t3b_partition rehearse
```

- 任一断言不过 → exit 2 + 全量 violation 清单，**不写任何产物**。
- holdout 某 cell 需超地板 → 必须显式 `--authorize-above-floor <cell>`（owner 授权标记；配额 cell×level 断言仍独立生效）。
- 产物：`membership_manifest.json`（自 hash，含 3,100 行成员 ledger：split/cell/level/family/skeleton/lexical_pack/trigger/may_enter_gradient/validity/task_sha256）、`partition_report.json`、`trigger_rehearsal.json`（自 hash）、`summary.json`（自 hash）。
- 注意：pilot skeleton 签名来自 pilot `tasks.jsonl` 的 realized `opening_message`（135 个归一化签名），故真实冻结必须在 **realized 文本**上跑（生成 lane 的 near-dup 门可后续 supersede 归一化约定，denylist 断言本身保持 fail-closed）。
