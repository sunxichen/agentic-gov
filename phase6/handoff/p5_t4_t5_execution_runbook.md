# P5-T4 T5 final-holdout — 执行 runbook（主机开机后）

> 状态：代码已签（`0bc3428`）、T5 receipt 已签（`05b41250…`，`execution_authorized=true`）、
> launcher 本地 CPU 全链 `T5_READY`。本篇是**主机 `autodl_digitalcnzz` 开机后**的操作手册。
> 主机当前关机（2026-08-18）。

## 0. 不变式

- **Rule 14**：任何 GPU 前已 commit+push+`ls-remote`（已满足，HEAD `0bc3428`，remote 一致）。
- **签名 receipt**：`phase6/artifacts/plan030_p5_t4_packet_evidence/owner_phase_t5_receipt.json`
  sha `05b4125077446d7fdf665480649c4b0a849ad99ab7a79df567aad49b486d192a`
  （sidecar `.sha256` 同值）。
- 主机同步用**快速覆盖法**：`cp -al` 自既有 `-…-look` 源树快照硬链复制 + 只覆盖 tip 差额 tar；
  **禁 `git pull` on autodl、禁 `pkill -f "rsync --server"`**。
- 权重路径（host 本地，须存在）：
  - arm A（ckpt720）：`/root/autodl-tmp/checkpoints/agent_sft/qwen3_4b_lora_r128/merged_4b_ckpt720`
  - arm B（0500 dense）：`/root/autodl-tmp/checkpoints/agent_p5t4e1_merged/2e3d16996f38-20260812T161331Z_ckpt0500_merged_dense`
  - 核对：0500 dense 必须存在且 ≠ ckpt720（launcher `validate_t5_agent_path` 强制，无 silent fallback）。

## 1. 开机后立即：快同步（快速覆盖法）

把本地 HEAD `0bc3428` 的源代码树同步到 host。以 host 上已存在的 P5-T4 源树快照为 base
（例如 `-437c2b5-look` 或其他 `-…` 快照），用 `cp -al` 硬链复制 + 覆盖 tip 差额。

```bash
# 本地：导出 HEAD 作为部署 tar（或直接用 sync_and_preflight.sh 的 git bundle 通道）
cd /Users/sunxichen/Projects/agentic-gov
git rev-parse HEAD                # 期望 0bc342867e3bb572c47ba9f0d1ca1eecc2d37902
# 确认 receipt 在树内 + sidecar 一致
sha256sum -c phase6/artifacts/plan030_p5_t4_packet_evidence/owner_phase_t5_receipt.json.sha256
```

host 上执行（快速覆盖）：
```bash
# cp -al 硬链复制 base 快照 + overlay tip 差额（具体命令以主机上实际 base 名称为准）
# 禁 git pull、禁 kill rsync server
```

## 2. remote preflight（CPU）

```bash
export PLAN030_P5_T4_OWNER_APPROVAL=1
export OWNER_RECEIPT=/Users/sunxichen/Projects/agentic-gov/phase6/artifacts/plan030_p5_t4_packet_evidence/owner_phase_t5_receipt.json
export OWNER_RECEIPT_SHA256=05b4125077446d7fdf665480649c4b0a849ad99ab7a79df567aad49b486d192a
phase6/cuda-packets/P5-T4-GRPO/sync_and_preflight.sh --remote-t5-preflight --i-have-owner-approval
# 期望：manifest verify + 模块 digest ✓ + receipt boundary ✓（CPU，无 CUDA）
```

## 3. 冒烟定标（Rule 15）

> brief §4.4：无冒烟前只报 planning 8–10h，**不得承诺**。开机后必须先跑到足够小样本回填吞吐。

```bash
export T5_SMOKE_N=<小样本，建议每卡 ~8-16 eps>
export PLAN030_P5_T4_LAUNCH_APPROVAL=1
phase6/cuda-packets/P5-T4-GRPO/sync_and_preflight.sh --remote-t5-launch --i-have-owner-approval --i-have-owner-launch-approval
# 或本地直跑：
# env PLAN030_P5_T4_OWNER_APPROVAL=1 PLAN030_P5_T4_T5_EXECUTE=1 T5_SMOKE_N=... launch_p5_t4_t5.sh --execute --arm arm_a
# 记录实测 eps/秒（T5_SMOKE_EPS_PER_SEC）→ preflight 用它投影 expected_runtime_hours 回填 receipt.budget
```

## 4. 全量执行（两臂串行）

```bash
# arm A（ckpt720 fresh）
env PLAN030_P5_T4_OWNER_APPROVAL=1 PLAN030_P5_T4_LAUNCH_APPROVAL=1 \
  PLAN030_P5_T4_T5_EXECUTE=1 \
  OWNER_RECEIPT=... OWNER_RECEIPT_SHA256=... \
  bash phase6/cuda-packets/P5-T4-GRPO/launch_p5_t4_t5.sh --i-have-owner-approval \
  --execute --arm arm_a

# arm B（0500 dense，必须 --agent-path 指向 0500 dense，且 ≠ckpt720）
env ... bash .../launch_p5_t4_t5.sh --i-have-owner-approval \
  --execute --arm arm_b \
  --agent-path /root/autodl-tmp/checkpoints/agent_p5t4e1_merged/2e3d16996f38-20260812T161331Z_ckpt0500_merged_dense
```

> 推荐经 `sync_and_preflight.sh --remote-t5-launch`（nohup + pid/log，断连安全）。

## 5. 折叠 report + verdict

```bash
# 两臂都结束后：
python -m phase6.plan030_p5_t4_t5 report \
  --out-dir "$T5_OUT_DIR" --out "$T5_OUT_DIR/report.json" \
  --judge-audit-clean   # orchestrator 注入；R3@200/@400 PASS 为既有证据

# verdict G1–G10（默认 seed 20260806 / 10000 resamples；excluded_trigger_ids 精确）
python -m phase6.plan030_p5_verdict verdict "$T5_OUT_DIR/report.json"
```

## 6. 收尾

- 按 G1–G10 记录结果（PASS 或 `NOT_PROVEN_FINAL`，无二次机会，owner 已知接受）。
- 更新 board/handoff；主机不用时关机（SOP）；清理 tabs/worktrees。
