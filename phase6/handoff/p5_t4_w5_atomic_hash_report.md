# W5 report — wire `atomic_hash_bound` from verified lineage (CPU only)

- Worktree: `/Users/sunxichen/Projects/agentic-gov-wt-p5-t4-w5-atomic-hash`
- Branch: `p5-t4-w5-atomic-hash`
- HEAD: `39cdf453787a2819345d975aee9bc19cc1c4742a` (unchanged — no commit made)
- Brief: `phase6/handoff/p5_t4_brief_w5_atomic_hash.md`
- Date: 2026-08-13 (CPU round)

## 1. 任务与结果

把已验证的 0100 lineage（`verify_lineage` 通过）接到 look 配对路径的
`atomic_hash_bound` 字段上：step-200 起的生产者传入 lineage receipt 后，
look 行的 `atomic_hash_bound` 才盖章 `true`，不再因 plumbing 默认 `false`
被 `select_checkpoint` 以 `atomic_hash_bound_checkpoint` 误杀。

**STATUS: PASS** — 目标测试全绿（64 passed），行为 4 项全部满足，
已发布产物零改动（见 §4、§5）。

## 2. 上游事实核实（未发现冲突）

| 项 | 期望（brief §2） | 实测 | 结论 |
|---|---|---|---|
| HEAD | 39cdf453787a… | 39cdf453787a2819345d975aee9bc19cc1c4742a | 一致 |
| `look_step100.jsonl` file sha | e9d85702…c2f86 | e9d8570263b45400f54e4d151c79c9e31d4c408e81e88beb782843eeef8c2f86 | 一致（发布后未改） |
| `analysis.json` sha | fef7956d…2672469 | fef7956dd1e32744813997e3c18b3ddeda4774350336270553ab4e2ece672469 | 一致 |
| `0100_lineage.json` sha | 1f8d4649…06136db1 | 1f8d4649dfa69712c281fdd8e5c9d44ecf34ca5f2493553d557a4f3066136db1 | 一致 |
| lineage `atomic_hash_bound` | true | true | 一致 |
| adapter / base / dense sha | 419908fe… / 259e038a… / 1190ed48… | 逐字节一致 | 一致 |
| `pair_arms_to_look_delta` 写死 false（约 L577） | 存在 | 存在于 L577 附近 | 已泛化（见 §3） |
| `phase_look.pair_arms_to_look` 无 lineage 参数 | 存在 | 存在于 L1069 | 已加可选参数 |

未发现事实冲突，未自行改任何 pin。

## 3. 改动（函数 / 参数）

### 3.1 `phase6/plan030_p5_t4_look_freeze.py`（允许写）

`pair_arms_to_look_delta` 增加两个 keyword-only 参数（默认 fail-closed）：

- `look_step: int = LOOK_STEP`（默认 100）：
  - 行内 `"look_step"` 用该值替换写死的 `LOOK_STEP`；
  - 校验：拒绝 bool / 非 int / ≤0（`P5T4LookFreezeError`）；
  - 行校验 `_validate_look_row(row, look_step)` 与 full-panel
    `_validate_full_panel(look_step, rows)` 跟随该值，monitor 行/面板校验器
    本身按行内 look_step 取值，step-200 行可直接被 monitor 消费；
  - `LOOK_STEP` 常量未改；W1 freeze / step-100 byte replay 默认路径字节不变。
- `atomic_hash_bound: bool = False`：
  - 行内 `"atomic_hash_bound"` 用该值替换写死的 `False`；
  - 校验：必须是真 `bool`（`1` / `0` / `"true"` / `1.0` 一律拒绝）——
    禁止“有文件就算 true”。

`build_freeze` / `verify` 调用处不传新参数 → 默认路径逐字节不变。

### 3.2 `phase6/plan030_p5_t4_phase_look.py`（允许写）

- `pair_arms_to_look` 增加 keyword-only 参数：
  - `lineage_receipt: Mapping | None = None`（receipt 对象）；
  - `lineage_receipt_path: str | Path | None = None`（receipt JSON 文件路径）；
  - `look_step: int = LOOK_STEP`。
- 新增私有辅助 `_resolve_lineage_receipt`：对象 xor 路径（两者都给 → raise）；
  路径必须存在、是合法 JSON 对象（否则 raise）。
- 新增私有辅助 `_lineage_atomic_hash_bound(receipt) -> bool`：
  - **懒加载** import `phase6.plan030_p5_t4_look_serve.verify_lineage`
    （CPU-only，import 不拉 vLLM / trainer / agentic_gov）；
  - `verify_lineage` 失败（缺字段、freeze_id/e1_receipt 漂移、
    fallback/derivative 标志错、claim true 但 tree sha 缺失或非 64-hex）
    → 包装为 `P5T4PhaseLookError` **raise**，绝不 silently false + PAIRED
    （调用方给了 lineage 却验不过 = 配置错误）；
  - verify 通过且 `atomic_hash_bound is True`（verify 后等价于三棵 tree sha
    齐全且 64-hex）→ 返回 `True`；verify 通过但未 bound → 返回 `False`
    （brief §3.1：bound 不是 true → 行保持 false）。
- `pair_arms_to_look` 语义：
  - 无 lineage → 行为与 W2 完全一致，行 `atomic_hash_bound=false`；
  - 提供 lineage → 先 verify（失败即 raise，**任何行都未写入**），
    bound 才给**每一行**盖章 `True`；
  - 文件名按 look_step：100 → 现名 `look_step100.jsonl`；
    其他 → `look_step{N}.jsonl`（step-200 复用同一配对路径，不借机重写
    live 目录）；
  - 返回 dict 增加 `lineage_verified` 与 `atomic_hash_bound` 两个字段，
    使“验过但未 bound → 仍 false”不再是静默。
- CLI `pair` 子命令增加 `--lineage-receipt PATH` 与 `--look-step N`
  （默认 `LOOK_STEP`）。失败路径照旧 `P5_T4_LOOK_FAIL_CLOSED` + exit 2。

### 3.3 未触碰

`look_serve.py`（W6）、`monitor.py`、`contract.py`、`look_live.py`、
`src/agentic_gov/**`、任何 receipt / membership / holdout / 已发布产物——
零改动（`git status` 仅 4 个允许文件 + brief 文件）。

## 4. 已发布产物零改动（明确声明）

运行 `verify_lineage` / 测试 / CLI smoke **均未改写**：
`phase6/artifacts/plan030_p5_t4_look_step100_live/**`（looks/analysis/0100_lineage
及其余文件）与 `phase6/data/plan030_p5_t4_look_v1/**`。

改动后再次核对（与 brief §2 一致）：

```
e9d8570263b45400f54e4d151c79c9e31d4c408e81e88beb782843eeef8c2f86  .../looks/look_step100.jsonl
fef7956dd1e32744813997e3c18b3ddeda4774350336270553ab4e2ece672469  .../analysis/analysis.json
1f8d4649dfa69712c281fdd8e5c9d44ecf34ca5f2493553d557a4f3066136db1  .../0100_lineage.json
```

step-100 行内 `atomic_hash_bound=false` 是历史事实，保留不动；本任务只改
**200 起的生产者**。未重冻 W1 freeze、未写 200 look packet。

## 5. 测试（红 → 绿，CPU only）

先跑基线（改动前）53 passed，改动后新增 11 条，再跑：

```
pytest tests/unit/test_plan030_p5_t4_look_freeze.py \
       tests/unit/test_plan030_p5_t4_phase_look.py -q
```

结果：**64 passed in 9.79s**（未跑全库）。

新增覆盖（对应 brief §5 的 1–5）：

1. 默认 false：`test_pair_without_lineage_stays_false` + 既有
   `test_frozen_flags` 仍绿（build_freeze 默认路径行内 false）；
2. verified lineage → true：`test_pair_verified_lineage_stamps_all_rows_true`
   与 `test_pair_lineage_receipt_path_stamps_true`（receipt 三 sha 齐全、
   freeze_id/e1_receipt 取自 serve 模块 pin、fallback=false、
   derivative_only=true → 配对后**全部**行 `True`）；
3. 坏 lineage fail-closed：`test_pair_bad_lineage_raises_and_writes_no_look`
   （缺一个 tree sha 却 claim true、freeze_id 漂移、非 64-hex 均 raise，
   且 look 文件**不产生**——无半套 true）+ CLI 版
   `test_cli_pair_bad_lineage_exits_fail_closed`（exit 2）；
4. 未提供 lineage 的 CLI/函数路径行为与改前一致：既有
   `test_16ep_smoke_pair_monitor_partial_read`、
   `test_300_synthetic_full_panel_through_w1_pair`、
   `test_invalid_episode_goes_to_invalid_bucket_not_scored_zero` 等仍绿；
5. look_step 泛化 + 参数校验：`test_pair_look_step_generalization` /
   `test_pair_look_step_invalid_rejected` / `test_pair_look_step_200_filename_rows_and_stamp`
   （step 200 → `look_step200.jsonl`，行 `look_step=200` 且可被 monitor
   validator 接受）；
   freeze 层盖章校验：`test_pair_atomic_hash_bound_stamp_and_fail_closed`
   （显式 True → 全 true；`1`/`"true"`/`1.0` 拒绝）。

另做一次端到端 CLI smoke（tmp 目录 + synthetic 后端，跑完即删）：
用**真实发布**的 `0100_lineage.json` 走
`run-arm ×2 → pair --lineage-receipt`，输出
`lineage_verified=true, atomic_hash_bound=true`，行内全 `True`，`look_step=100`。

## 6. 改动文件 sha（工作树内，未 commit）

```
b85331e3faa99ac190cedbf530e5ea3fbeb33daf66d8dde2586d77cfb67d704a  phase6/plan030_p5_t4_look_freeze.py
fabca94cb17885b182e380a695fe7a4bca03cdc6ab1085a63a13552d8a46998b  phase6/plan030_p5_t4_phase_look.py
840d2f8c140ebbdd7b30d89e442b6083667be1dc4098f28864118602be6fb415  tests/unit/test_plan030_p5_t4_look_freeze.py
d920edc44adb2305d27f8e520d09a0feee8e278405c6e36770229b8e73eb783c  tests/unit/test_plan030_p5_t4_phase_look.py
```

## 7. 选择记录

- **入口形态**：`pair_arms_to_look_delta` 采用
  `atomic_hash_bound: bool = False`（brief 3.2 二选一的第一个形态），
  保持 freeze 模块纯函数；receipt → `verify_lineage` → bool 的权威门禁
  放在 `phase_look` 配对入口（brief 3.2 第二段要求的语义）。
- **验过但未 bound 的 receipt**：不 raise（brief 只对 **verify 失败**
  raise：“验不过 = 配置错误”），行保持 false 并返回 PAIRED，同时在返回
  dict 里显式给出 `lineage_verified=true / atomic_hash_bound=false`，
  避免静默（brief §3.1 字面语义：bound 不是 true → 行必须仍 false）。
- **三棵 tree sha 64-hex 检查**：委托给权威 `verify_lineage`
  （其契约已覆盖：claim true 时任何 hash 缺失即拒、present hash 必须
  64-hex），不在 phase_look 重复实现。
- **serve import 懒加载**：避免在 phase_look 模块加载期引入 W6 文件
  （保持既有“import 不拉 vLLM/trainer/agentic_gov”测试不变量）。
- **look_step 文件名**：100 → 现名；其他 → `look_step{N}.jsonl`
  （brief 3.4 允许形态之一），`LOOK_STEP` 常量未动。

## 8. 未做事项（显式声明）

- 未 commit / push；未改 HEAD；未关 session（停在 idle）。
- 未改 `look_serve.py`（W6）、`monitor.py` 门/阈值、`contract.py`、
  `look_live.py` 引擎；未重跑/未改 44 条 flagged episode；
  未改 HV/format 分母、any-of-8、L99、monitor 阈值。
- 未把 +17.8pp 写成科学结论（正式结论留给 T5/T6）。
- 未授权 E2 / T5 / holdout；未写 E2 receipt；未写 200 look packet；
  未重冻 W1 freeze；未写 live 目录。
- 未跑全库 pytest（按 brief §5 只跑两个目标文件）。
- 未用 GPU / 未 SSH / 未调 provider / 未训练 / 未评测。

REPORT_PATH: /Users/sunxichen/Projects/agentic-gov-wt-p5-t4-w5-atomic-hash/phase6/handoff/p5_t4_w5_atomic_hash_report.md
STATUS: PASS
