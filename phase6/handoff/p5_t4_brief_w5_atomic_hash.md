# Worker brief — P5-T4 W5: wire `atomic_hash_bound` from verified lineage (CPU only)

你是这个 lane 的唯一实现者。这份 brief 自包含：不要假设你知道项目历史。
凡 brief 未授权的事一律不做。**只做 CPU**。不碰 GPU、不开机、不 SSH 主机、
不调用 provider、不训练、不评测、不 commit、不 push。

交付后写 `phase6/handoff/p5_t4_w5_atomic_hash_report.md`，把命令、sha、测试、
你做的选择和未做事项写清楚。报告末尾必须有一行
`REPORT_PATH: <绝对路径>` 和一行 `STATUS: PASS|FAIL`。

## 0. 一句话任务

把 **已验证的 0100 lineage** 接到 look 行的 `atomic_hash_bound` 上，
让 **200 起** 的 selector 不再因为 plumbing 默认 `false` 误杀合格 ckpt。

**不要**改写已发布的 step-100 look JSONL / analysis（哈希已钉死）。
**不要**改 any-of-8 / L99 / monitor 阈值。**不要**碰 `look_serve.py`。

## 1. 项目背景（最小集）

中文电子政务（公积金）agentic RL。Plan 030 Stage P5。
T4 = 长程 GRPO。E1（steps 1–100）已 `train_completed`，终局 ART ckpt **0100**。
step-100 冻结 300-dev × K=8 双臂 look（ckpt720 vs 0100）已测完并 `PASS_VERIFY`。
正式科学结论只在 T5/T6。本窗是 CPU 收口，为 E2 / step-200 look 铺路。

Selector（`plan030_p5_t4_monitor.select_checkpoint`）在 step ≥ 200 才启用。
它要求 `analysis["atomic_hash_bound"] is True`，否则理由
`atomic_hash_bound_checkpoint`。analysis 从 **look 行** 读这个字段
（`first_row["atomic_hash_bound"]`），不是从 lineage 文件读。

## 2. 上游事实（已核实，不要推翻；可质疑并报告）

1. 分支 `sunxichen/phase6-rl-exp` @ `39cdf453787a2819345d975aee9bc19cc1c4742a`。
   你的 worktree 应从该 SHA 分出。
2. 已发布 step-100 look（**禁止改字节**）：
   - `phase6/artifacts/plan030_p5_t4_look_step100_live/looks/look_step100.jsonl`
     file sha `e9d8570263b45400f54e4d151c79c9e31d4c408e81e88beb782843eeef8c2f86`
   - `analysis/analysis.json` sha `fef7956dd1e32744813997e3c18b3ddeda4774350336270553ab4e2ece672469`
   - 行内 `atomic_hash_bound=false`（step-100 历史记录，保留）。
3. 已发布 lineage（**本 lane 只读**；W6 另修 `merge_api` 字串）：
   - `phase6/artifacts/plan030_p5_t4_look_step100_live/0100_lineage.json`
   - file sha `1f8d4649dfa69712c281fdd8e5c9d44ecf34ca5f2493553d557a4f3066136db1`
   - `atomic_hash_bound=true`
   - adapter `419908fe93f02c750a708f1486b362d3d135141a64cf361f9eac0cb9e010dbce`
   - base `259e038adfd4cf0044e0285813421f84e0589370fe2c3ee7e435daf5cb09da14`
   - dense `1190ed48bbdb0e4b9d1f9297f660c38d7cd21fe9d51c638b901a36d0e032cb09`
4. `verify_lineage(receipt)` 在 `phase6/plan030_p5_t4_look_serve.py`。
   你 **可以 import 调用**，**禁止改该文件**。
5. 配对入口：
   - `phase6.plan030_p5_t4_look_freeze.pair_arms_to_look_delta` 把
     `atomic_hash_bound` **写死 False**（约 L577）。
   - `phase6.plan030_p5_t4_phase_look.pair_arms_to_look` 调用上面的函数后写
     `looks/look_step100.jsonl`，没有 lineage 参数。
6. Monitor **只消费** look 行。不要改 `plan030_p5_t4_monitor.py` 的门/阈值。
7. 现有测试 `tests/unit/test_plan030_p5_t4_look_freeze.py::test_frozen_flags`
   断言 **synthetic** look 的 `atomic_hash_bound is False`。这条必须继续绿
   （无 lineage 时默认 false）。

## 3. 必须交付的行为

### 3.1 fail-closed 默认不变

无 lineage / lineage 未通过 `verify_lineage` / `atomic_hash_bound` 不是 true
→ look 行必须仍是 `false`。禁止“有文件就算 true”。

### 3.2 验证通过才盖章

给配对路径加一个可选入口（名字自定，但语义必须是这个）：

- `pair_arms_to_look_delta(..., atomic_hash_bound: bool = False)`  
  **或** 接收已 `verify_lineage` 的 receipt / path。
- `phase_look.pair_arms_to_look` 增加可选 `--lineage-receipt` / 函数参数。
  若提供：先 `verify_lineage`；只有 `atomic_hash_bound is True` 且三棵 tree
  sha 都是 64-hex 才把 **每一行** `atomic_hash_bound` 写成 `True`。
- verify 失败 → **raise**，不要 silently 写成 false 还返回 PAIRED
  （调用方给了 lineage 却验不过 = 配置错误）。

### 3.3 不要改写已发布的 step-100 产物

禁止修改：

- `phase6/artifacts/plan030_p5_t4_look_step100_live/**` 下任何已发布文件
- `phase6/data/plan030_p5_t4_look_v1/**` 冻结数据（除非你的改动让
  `verify` 字节重放失败——那时只许修 **代码默认路径** 使旧 freeze 仍绿，
  不许改冻结数据来迁就新代码）

step-100 行保持 `false` 是历史事实。本任务修的是 **200 起的生产者**。

### 3.4 look_step 泛化（最小）

`pair_arms_to_look_delta` 现在把 `look_step` 写死 100。
加可选 `look_step: int = LOOK_STEP`，默认 100，这样 200 能复用。
**不要**改 `LOOK_STEP` 常量，不要重冻 W1 freeze，不要写 200 look packet。

`pair_arms_to_look` 若仍写死 `look_step100.jsonl` 文件名，可按
`look_step` 选文件名（100 → 现名；其他 → `look_step{N}.jsonl`），
或保持 100 默认文件名。不要借机重写 live 目录。

## 4. 允许写 / 禁止写

**允许写：**

- `phase6/plan030_p5_t4_look_freeze.py`
- `phase6/plan030_p5_t4_phase_look.py`
- `tests/unit/test_plan030_p5_t4_look_freeze.py`
- `tests/unit/test_plan030_p5_t4_phase_look.py`
- 如确有必要：`tests/unit/test_plan030_p5_t4_look_live.py`（只加测试，不改 live 引擎）
- `phase6/handoff/p5_t4_w5_atomic_hash_report.md`

**禁止写：**

- `phase6/plan030_p5_t4_look_serve.py`（W6）
- `phase6/plan030_p5_t4_monitor.py`（阈值/selector 逻辑）
- `phase6/plan030_p5_t4_contract.py`
- `phase6/plan030_p5_t4_look_live.py`（引擎）
- 任何 receipt / membership / holdout / 已发布 look 产物
- task board、expert consult、E2 receipt（W7）
- `src/agentic_gov/**`

## 5. 测试（必须红→绿，CPU only）

在现有 test 文件加（不要另起一套科学口径）：

1. **默认 false**：不传 lineage，配对行 `atomic_hash_bound is False`。
   现有 `test_frozen_flags` 仍绿。
2. **verified lineage → true**：构造一份通过 `verify_lineage` 的 receipt
   （三 sha 齐全、freeze_id / e1_receipt 与 serve 模块 pin 一致、
   `fallback_to_ckpt720=false`、`derivative_only=true`），配对后
   全部行 `True`。
3. **坏 lineage fail-closed**：缺一个 tree sha 却声称 `atomic_hash_bound=true`
   → raise；look 文件不得写成半套 true。
4. **未提供 lineage 的 CLI/函数路径** 行为与改前一致。
5. 跑：
   ```
   pytest tests/unit/test_plan030_p5_t4_look_freeze.py \
          tests/unit/test_plan030_p5_t4_phase_look.py -q
   ```
   全绿。不要跑全库。

## 6. 红线

- 不改 HV/format 分母、any-of-8、L99、阈值。
- 不重跑 / 不改 44 条 flagged episode。
- 不把 +17.8pp 写成科学结论。
- 不授权 E2 / T5 / holdout。
- 不 commit / push。
- 不 SSH、不 CUDA。
- 发现事实冲突：停下来写进报告，不要自行改 pin。

## 7. 交付格式

1. 代码 + 测试在本 worktree。
2. 报告 `phase6/handoff/p5_t4_w5_atomic_hash_report.md`，至少含：
   - 改了哪些函数/参数
   - 测试命令与结果
   - 明确声明未改写 `look_step100_live` 产物
   - 未做事项
3. 工作结束后 **停在 idle**，不要关 pane、不要 commit。
