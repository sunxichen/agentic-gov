# P5-T4 W3 报告 — `look_serve`：0100 ART adapter → dense merge lineage（CPU only）

- 任务：`phase6/plan030_p5_t4_look_serve.py`（计划 / fail-closed 门 / lineage receipt / verify / gated execute）+ `tests/unit/test_plan030_p5_t4_look_serve.py`
- 交付状态：**CPU-only 全绿**；0 真实 merge / 0 模型加载 / 0 CUDA / 0 provider / 0 SSH / 0 commit / 0 push
- 证据：`phase6/artifacts/plan030_p5_t4_look_evidence/look_serve_cpu_plan.json`
- 验收：`pytest -q` 13 passed ｜ `ruff check` all checks passed ｜ `mypy --strict` success

---

## 1. 一句话

冻死「0100 怎么变成 GPU1 上那份 dense 权重」：量 ART adapter tree → 离线 merge 进**恰好** ckpt720 基座 → 量 dense tree → lineage receipt 绑回 0100。任何会把 dense 服务路径（或 adapter 路径）静默落到 ckpt720 的路径都会 raise `P5T4LookServeError("REFUSES_SILENT_FALLBACK_TO_CKPT720")`。本轮全部用临时假目录模拟，不碰主机。

## 2. 上游事实绑定（模块内常量）

| 项 | 值 | 来源 |
|---|---|---|
| `FREEZE_ID` | `p5-t4-e1-step100-devlook-v1` | brief §2.5 |
| `FREEZE_SHA` | `59c08f963d…0d70d7f8` | brief §2.5 |
| `E1_RECEIPT` | `2e3d16996f38…3999a5836` | brief §2.1 |
| `E1_RUN_ROOT` | `/root/autodl-tmp/agentic-gov-runs/p5-t4/2e3d16996f38-20260812T161331Z` | brief §2.1 |
| adapter 默认路径 | `…/.art/agentic-gov-phase6-grpo/models/agent-grpo-p5t4e1-2e3d16996f38-20260812T161331Z/checkpoints/0100` | brief §2.1 + C15 ART 布局模式（package leaf 需 GPU 窗实测复核） |
| `DEFAULT_BASE_PATH` | `/root/autodl-tmp/checkpoints/agent_sft/qwen3_4b_lora_r128/merged_4b_ckpt720` | brief §2.2 |
| dense out 默认 | `/root/autodl-tmp/checkpoints/agent_p5t4e1_merged/2e3d16996f38-20260812T161331Z_ckpt0100_merged_dense` | 本模块（sr6 命名约定） |

不引用 C15-FWRP2；不 live `--enable-lora`（receipt/plan 均记录 `enable_lora_serving_default=false`）。

## 3. 交付物 API（§3.1 逐项）

| 函数 | 行为 |
|---|---|
| `tree_sha256(path) -> str` | 稳定目录摘要：`relpath\0file-sha256\n` 排序流；与 `plan030_p3_t6_common.tree_sha256` / sr6 `_sha256_tree_v1` 同格式，保证 GPU 窗测量一致。不存在 / symlink / 非目录 / **空目录 → raise** |
| `assert_not_ckpt720(path, ckpt720_path)` | `resolve()` 规范化后相等 → raise `REFUSES_SILENT_FALLBACK_TO_CKPT720` |
| `plan_merge(adapter_dir, base_dir, out_dir) -> dict` | 纯计划：三路径、预期 API（peft `merge_and_unload` / 仓库只读参考 `sr6_c15_rek8_merge_checkpoint.merge`）、`derivative_only=true`、`not_a_trained_checkpoint=true`、`fallback_to_ckpt720=false`；out 或 adapter 落到 base → 拒绝 |
| `execute_merge(...)` | 仅当 `PLAN030_P5_T4_LOOK_MERGE_EXECUTE=1` **且** `allow_real_weights=True`。默认走确定性 `fake_merge_dense`（写 `adapter_config.json` + 假 weight + `fake_dense_marker.json`，**不加载 4B**）；可注入 `merge_hook` 供 GPU 窗接真 merge。真实 4B merge 不属于本 lane |
| `fake_merge_dense(...)` | 确定性 CPU mock：同样输入 → 同样 tree sha；拒绝覆盖已存在 out dir |
| `write_lineage_receipt(...)` | 至少含：`source_adapter_path`、`source_adapter_tree_sha256`(null until measured)、`base_ckpt720_path`、`base_tree_sha256`(null)、`dense_out_path`、`dense_tree_sha256`(null)、`freeze_id`、`e1_receipt`、`atomic_hash_bound=false`、`fallback_to_ckpt720=false`、`derivative_only=true` |
| `bind_measured_hashes(...)` | GPU 窗填写实测 sha 的入口；三 hash 齐全才 `atomic_hash_bound=true`（§2.4） |
| `verify_lineage(receipt)` | 缺字段 → fail；缺 sha 时 `atomic_hash_bound` 必须 false；dense==ckpt720 → fail；`freeze_id` 不符 → fail；`e1_receipt` 不符 / `fallback_to_ckpt720!=false` / `derivative_only!=true` / sha 非 64-hex → fail |
| CLI | `plan`（默认写证据）、`verify --receipt-path`、`execute --allow-real-weights`（gated） |

## 4. fail-closed 门演示（单测锁定）

- execute 无 env → `REFUSES_MERGE_EXECUTE`；无 `allow_real_weights` → 拒（CLI 实测 exit=1）
- dense_out 指到 base → verify `REFUSES_SILENT_FALLBACK_TO_CKPT720`
- 篡改 `freeze_id` → verify `freeze_id mismatch`
- `atomic_hash_bound=true` 但 hash 未量 → verify 拒
- `tree_sha256` 空目录 / 不存在 → raise
- plan 阶段 out==base → 拒

## 5. 测试（§3.2 全 7 项 + 6 项补强 = 13 passed）

1. 假 adapter/base/out：plan 成功、receipt `atomic_hash_bound=false`、verify 过
2. `assert_not_ckpt720` 正反例（含 `/./` 规范化）
3. execute 无 env → 拒；无 allow → 拒
4. mock execute：dense tree sha 跨 run 可复现；`bind_measured_hashes` 翻 `atomic_hash_bound`；verify 过
5. dense_out 指到 base → verify 失败
6. 篡改 freeze_id → verify 失败
7. 不 import `train_grpo` / 不碰 W1 data（`plan030_p5_t4_look_v1`）、不 import `phase_look`

补强：tree_sha 缺/空拒绝、tree_sha 可复现、bound=true 缺 sha 拒绝、plan out==base 拒绝、坏 sha 格式拒绝、receipt 落盘 round-trip verify。

## 6. 证据

`phase6/artifacts/plan030_p5_t4_look_evidence/look_serve_cpu_plan.json`：plan 输出（三 sha 全 null）+ lineage receipt draft（`atomic_hash_bound=false`）+ verify `PASS`。未覆盖 W1 的 skeleton / schedule / synthetic look。

## 7. 边界遵守

- 未创建 `phase_look.py` / launcher（W2 归属）
- 未改任何 W1 freeze 模块与 `data/plan030_p5_t4_look_v1/**`
- 未碰 `src/**`、contract、monitor、phase_e1、membership
- 未做真实 4B merge / SSH / CUDA / provider；未 commit / push（`git status` 仅含本任务新文件）
- 只读复用了 `phase6/plan030_p3_t6_common.is_sha256` 与 `sr6_c15_rek8_merge_checkpoint.py` 的 merge API 模式，未改其默认行为

## 8. GPU 窗待办（本 lane 不执行）

1. 在主机确认 ART package leaf 后，用 `tree_sha256` 量 0100 adapter / ckpt720 / merged dense 三棵真树
2. 真 PEFT `merge_and_unload` → `safe_serialization` 落盘（恰好 ckpt720 基座）
3. `bind_measured_hashes` + `write_lineage_receipt` → `verify_lineage` PASS 后再 serving
4. 任何失败不得静默掉回 ckpt720（`FALLBACK_REFUSED: yes`）
