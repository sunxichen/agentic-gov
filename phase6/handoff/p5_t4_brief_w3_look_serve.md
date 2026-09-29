# Worker brief — P5-T4 W3: 0100 merge-to-dense lineage (CPU only)

你是这个 lane 的唯一实现者。brief 自包含。未授权的事不做。
**只做 CPU**：0100 ART adapter → dense 评测衍生物的配方、lineage receipt、
fail-closed 门、用假目录测。禁止开机、SSH、真实 merge、CUDA、provider、
commit、push。

报告：`phase6/handoff/p5_t4_w3_look_serve_report.md`

## 0. 一句话

冻死「0100 怎么变成 GPU1 上那份 dense 权重」：量 ART adapter tree、
离线 merge 进 **恰好** ckpt720 基座、量 dense tree、lineage 绑回 0100。
失败必须硬停，**不得** fallback 到 ckpt720。本轮用临时目录模拟，不碰主机。

## 1. 背景

E1 终局是 ART checkpoint `0100`（LoRA adapter tree，不是 dense HF）。
Look 拓扑：GPU1 只 serve **dense** vLLM。所以 0100 必须先 merge-to-dense。
这是评测衍生物，不是新训练 ckpt。ckpt720 本身已是 dense，不用 merge。

## 2. 上游事实

1. E1 run（主机上，你现在读不到）：
   `/root/autodl-tmp/agentic-gov-runs/p5-t4/2e3d16996f38-20260812T161331Z`
   ckpt：`…/.art/…/agent-grpo-p5t4e1-2e3d16996f38-20260812T161331Z/checkpoints/0100`
   receipt `2e3d16996f383831917f49fd863ddf5ccb122922a4b76413e009afd3999a5836`
2. Dense 基座：
   `/root/autodl-tmp/checkpoints/agent_sft/qwen3_4b_lora_r128/merged_4b_ckpt720`
3. 不要用 C15-FWRP2。不要改 adapter。不要 live `--enable-lora` 当默认
   （历史非零 LoRA ~6× 慢，且 serving 语义歧义）。
4. `atomic_hash_bound=true` **只有**在真实 tree sha 被量过之后。你的模块默认
   输出 `atomic_hash_bound=false`，并提供 `bind_measured_hashes(...)` 给以后
   GPU 窗填写。
5. W1 freeze 身份：`FREEZE_ID=p5-t4-e1-step100-devlook-v1`，
   FREEZE_SHA `59c08f963d2f7c7c528a67a99346e67f9d1c139b6a869c546388067b3d70d7f8`。
   lineage receipt 要绑这个 freeze id。不要改 W1 文件。
6. 参考（只读）：`phase6/sr6_c15_rek8_merge_checkpoint.py` 若存在 merge 模式；
   历史 PEFT merge。能复用函数就复用，不要改那些模块的默认行为。

## 3. 交付物

### 3.1 `phase6/plan030_p5_t4_look_serve.py`

- `tree_sha256(path) -> str`：稳定的目录内容摘要（文件相对路径 + sha，
  排序后 hash）。空目录 / 不存在 → raise。
- `assert_not_ckpt720(path, ckpt720_path)`：规范化后相等 → raise
  `P5T4LookServeError("REFUSES_SILENT_FALLBACK_TO_CKPT720")`
- `plan_merge(adapter_dir, base_dir, out_dir) -> dict`：纯计划，不跑 merge。
  记录三路径、预期命令/API（peft `merge_and_unload` 或仓库已有 helper）、
  `derivative_only=true`、`not_a_trained_checkpoint=true`。
- `execute_merge(...)`：仅当 `PLAN030_P5_T4_LOOK_MERGE_EXECUTE=1` **且**
  `allow_real_weights=True`。本轮测试走假目录 / mock merge（写一个
  `adapter_config.json` + 假 weight 文件 → 写出 fake dense marker）。
  默认 `execute_merge` 在 CPU 测试里用 hook，不加载 4B。
- `write_lineage_receipt(...)` 字段至少：
  `source_adapter_path`, `source_adapter_tree_sha256` (or null if unmeasured),
  `base_ckpt720_path`, `base_tree_sha256` (null until measured),
  `dense_out_path`, `dense_tree_sha256` (null until measured),
  `freeze_id`, `e1_receipt`, `atomic_hash_bound=false`,
  `fallback_to_ckpt720=false`, `derivative_only=true`
- `verify_lineage(receipt)`：缺 sha 时 `atomic_hash_bound` 必须 false；
  dense path == ckpt720 → fail；freeze_id 不对 → fail
- CLI：`plan | verify | (execute gated)`

### 3.2 测试 `tests/unit/test_plan030_p5_t4_look_serve.py`

1. 假 adapter/base/out 目录：plan 成功，receipt `atomic_hash_bound=false`
2. `assert_not_ckpt720` 正反例
3. execute 无 env → 拒
4. mock execute 后 tree_sha 可复现；verify 过
5. 把 dense_out 指到 base → verify 失败
6. 篡改 freeze_id → verify 失败
7. 不 import train_grpo / 不碰 W1 data 文件

### 3.3 证据

`phase6/artifacts/plan030_p5_t4_look_evidence/look_serve_cpu_plan.json`
（plan 输出；可含空 sha）。不要覆盖 W1 的 skeleton/schedule/synthetic look。

## 4. 验收

```
pytest -q tests/unit/test_plan030_p5_t4_look_serve.py
ruff check phase6/plan030_p5_t4_look_serve.py tests/unit/test_plan030_p5_t4_look_serve.py
```

mypy `--strict` 两新文件。

## 5. 禁止写

- W1 freeze 模块与 `data/plan030_p5_t4_look_v1/**`
- W2 将写的 `phase_look.py` / launcher（你不要创建这些）
- `src/**`、contract、monitor、phase_e1、membership
- 真实 4B merge、SSH、CUDA
- commit / push

## 6. 复杂度

一个模块 + 测试。不要做通用 checkpoint 平台。

## 7. 交付格式

```
STATUS: DONE | BLOCKED
PYTEST: N passed
ATOMIC_HASH_BOUND_DEFAULT: false
FALLBACK_REFUSED: yes
```

做完停。
