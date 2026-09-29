# Worker brief — P5-T4 W11: R3/R4 96×2 same-seed full-persist collect (GPU)

你是这个 lane 的唯一实现者。brief 自包含。未授权的事不做。

**可以 SSH `autodl_digitalcnzz`，可以 CUDA。** 只做下面写明的 192 条补抽。
不训 E3、不 201+、不 T5、不 holdout、不改 look_step200.jsonl、不关机、不 commit、不 push。

报告：`phase6/handoff/p5_t4_w11_r3r4_collect_report.md`  
末尾必须有 `REPORT_PATH:` 和 `STATUS: PASS|FAIL`。

---

## 0. 一句话

用 **已钉死的 96 任务 × 1 seed × 2 臂 = 192 条**，在主机上 live 重跑 look 栈，**完整落盘**对话/tool/judge。这是 R3/R4 的原料，不是新的 300-dev look，也不是训练。

---

## 1. 为什么必须补抽

step-200 look 只落了 compact flags。主机清查（2026-08-15）确认没有完整轨迹。R3/R4 合同要 192 条完整轨迹。persist 已改：outcome 带 `full_trajectory` 时写入 `trajectories/arm_*_trajectories.jsonl`，**不进** pair 用的 `arm_*_episodes.jsonl`。

`run-shard` 的 K8 partition **不能**用于 96×1。必须用新命令 `collect-shard`。

---

## 2. 身份与路径

| 项 | 值 |
|---|---|
| SSH | `ssh autodl_digitalcnzz` |
| GPU | 2×4090，T3b 同卡：每进程 dense agent + frozen sim |
| SOURCE | `/root/autodl-tmp/agentic-gov-p5t4-source-8522d86e29fe` |
| OUT | `/root/autodl-tmp/agentic-gov-runs/p5-t4/r3r4-step200-collect` **新目录**，禁止写进 `look-step200/` |
| RECEIPT | `/root/autodl-tmp/agentic-gov-p5t4-inputs/owner-2e69e8f97682400304d43c92e12354e04f5d49f1a41f13ecaa21324387362179.json` |
| RECEIPT_SHA | `2e69e8f97682400304d43c92e12354e04f5d49f1a41f13ecaa21324387362179` |
| ckpt720 | `/root/autodl-tmp/checkpoints/agent_sft/qwen3_4b_lora_r128/merged_4b_ckpt720` |
| 0200 dense | `/root/autodl-tmp/checkpoints/agent_p5t4e1_merged/2e3d16996f38-20260812T161331Z_ckpt0200_merged_dense` |
| VLLM_PY | `/root/autodl-tmp/src/OpenPipe-ART-main/vllm_runtime/.venv/bin/python` |
| 本地 repo | `/Users/sunxichen/Projects/agentic-gov` |

---

## 3. 你必须先做的同步（本地 → 主机 SOURCE）

把这些文件 rsync 到 SOURCE 的同相对路径（覆盖 8522 树）：

- `phase6/plan030_p5_t4_look_dual.py`
- `phase6/plan030_p5_t4_phase_look.py`
- `phase6/plan030_p5_t4_r3r4_packet.py`

本地导出 96 行表并放到主机：

```bash
cd /Users/sunxichen/Projects/agentic-gov
python3 -m phase6.plan030_p5_t4_r3r4_packet export-collect \
  --out-dir /tmp/p5t4-r3r4-collect
# 得到 /tmp/p5t4-r3r4-collect/collect_schedule_96.jsonl （恰好 96 行）
rsync -avz /tmp/p5t4-r3r4-collect/collect_schedule_96.jsonl \
  autodl_digitalcnzz:/root/autodl-tmp/agentic-gov-p5t4-inputs/collect_schedule_96.jsonl
```

核：`wc -l` = 96。

NLI / `.env`：若 SOURCE 没有 `.env` 或 NLI 树，从上次 look 用的 0213/8522 种子拷（与 look200 相同硬链）。缺 NLI 就硬链，不要发明路径。

---

## 4. 发射（每臂双 shard，一次一臂）

在 SOURCE 上：

```bash
cd $SOURCE
export PYTHONPATH="$SOURCE/src:$SOURCE"
export PLAN030_P5_T4_OWNER_APPROVAL=1
export PLAN030_P5_T4_LAUNCH_APPROVAL=1
export PLAN030_P5_T4_PHASE_LOOK_EXECUTE=1
export PLAN030_P5_T4_LOOK_DUAL_LIVE_ENGINES=1
export OWNER_RECEIPT=/root/autodl-tmp/agentic-gov-p5t4-inputs/owner-2e69e8f97682400304d43c92e12354e04f5d49f1a41f13ecaa21324387362179.json
export OWNER_RECEIPT_SHA256=2e69e8f97682400304d43c92e12354e04f5d49f1a41f13ecaa21324387362179
export LOOK_OUT_DIR=/root/autodl-tmp/agentic-gov-runs/p5-t4/r3r4-step200-collect
export LOOK_DUAL_CONCURRENCY=8
export NLI_DEVICE=cpu
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export TMPDIR=/tmp/p5t4r3r4
mkdir -p "$TMPDIR" "$LOOK_OUT_DIR"
# source .env if present (adjudicator keys)
set -a; [ -f .env ] && . ./.env; set +a
```

**先 ckpt720 两 shard 并行**，完成后再 **0200 两 shard 并行**。不要四进程同时占卡。

```bash
ROWS=/root/autodl-tmp/agentic-gov-p5t4-inputs/collect_schedule_96.jsonl
# arm=ckpt720 shard=0 → GPU0 ; shard=1 → GPU1
nohup $VLLM_PY -m phase6.plan030_p5_t4_look_dual collect-shard \
  --arm ckpt720 --shard 0 --rows-file "$ROWS" --backend live \
  --agent-path /root/autodl-tmp/checkpoints/agent_sft/qwen3_4b_lora_r128/merged_4b_ckpt720 \
  --out-dir "$LOOK_OUT_DIR" \
  > /root/autodl-tmp/agentic-gov-p5t4-inputs/r3r4-ckpt720-s0.log 2>&1 &
# shard 1 同理，--shard 1
```

0200：

```bash
--arm 0200 --agent-path /root/autodl-tmp/checkpoints/agent_p5t4e1_merged/2e3d16996f38-20260812T161331Z_ckpt0200_merged_dense
```

`collect-shard` 把 96 任务切成 48+48（每任务 1 条），**不是** K8 partition。

---

## 5. 验收

每臂结束后：

- `trajectories/arm_<arm>_shard{0,1}_trajectories.jsonl` 各 48 行
- 每行有 `full_trajectory.turns`（非空）
- compact `raw_episodes/arm_*_shard*_episodes.jsonl` 也是 48+48，**不含** `full_trajectory` 字段
- invalid 尽量 0；若 judge-infra invalid：丢掉该 invalid 行、同 seed 再跑该 shard（最多 2 次）。再短就写进报告停，不要改科学规则
- 不要 merge 进 `look-step200/`，不要重写 `look_step200.jsonl`

把整个 `$LOOK_OUT_DIR` rsync 回本地：

`phase6/artifacts/plan030_p5_t4_r3r4_200_collect/`

然后（CPU，可在本地）：若 192 条完整轨迹都在，跑

`python3 -m phase6.plan030_p5_t4_r3r4_packet scan --ledger <trajectories jsonl>`

把扫描结果写入报告。R3 **人盲评不要做**（本 lane 只收集原料 + 可选 R4 自动扫）。不要写 `r3_r4_jra_clean=true`。

---

## 6. 红线

- 不训、不 E3、不 T5、不 holdout、不关机
- 不改冻结阈值 / 96 面板挑选规则 / look 正式 pair 产物
- 0200 失败不得回落到 ckpt720
- 简单可修：死 pid、缺 NLI、缺 `.env`、一行 import。高复杂度（新科学决策、改门）停并报告
- 报告写清 pid、log、valid/invalid、轨迹行数、sha
