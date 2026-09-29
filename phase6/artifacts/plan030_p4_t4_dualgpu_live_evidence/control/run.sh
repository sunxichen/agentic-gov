#!/usr/bin/env bash
set -euo pipefail
D=/root/autodl-tmp/agentic-gov-p4-gpuc-source-c5f0abd
R=/root/autodl-tmp/owner-receipts/plan030_p4_gpuc_0632e42_dualgpu_eval_owner_authorization.json
S=a53189b6b808e9e29e2c5d35a6336ff273b5fecccc6c7aa57d77ffcc7e0a739e
RUN=/root/autodl-tmp/runs/plan030_p4_gpuc/2bdfb5c17994-20260803T133152Z
ADAPTER="$RUN/checkpoints/C15-FWRP2"
ADAPTER_TREE=29c63bf70549f9709e382ef7e560853ce512afa2a7b05094904c67404e241a99
MERGED="$RUN/merged/C15-FWRP2"
MERGED_TREE=a3079a2100ccec2b1ae5e6f5231a529ea4212d9814af5c6df1a28e5d3d9c1f55
C15=/root/autodl-tmp/checkpoints/agent_c15_merged/c0c15_0724_084538_ckpt0015_merged_bf16
T=/root/autodl-tmp/src/OpenPipe-ART-main/.venv/bin/python
E=/root/autodl-tmp/src/OpenPipe-ART-main/vllm_runtime/.venv/bin/python
EVAL_REPORT="$RUN/eval/eval_driver_report.json"
PIPELINE_REPORT="$RUN/pipeline_report.json"

export REPO_ROOT="$D"
export PYTHONPATH="$D/src:$D${PYTHONPATH:+:$PYTHONPATH}"
export PLAN030_P4_GPUC_OWNER_APPROVAL=1
export PLAN030_P4_GPUC_LAUNCH_APPROVAL=1
export CUDA_VISIBLE_DEVICES=0,1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
export WANDB_MODE=offline
export WANDB_DISABLED=true
export TOKENIZERS_PARALLELISM=false
export XDG_CACHE_HOME=/root/autodl-tmp/.cache
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export PATH="$PATH:$(dirname "$E")"

if [[ "$(ulimit -Sn)" -lt 65535 ]]; then
  ulimit -n 65535 2>/dev/null || ulimit -n "$(ulimit -Hn)"
fi

cleanup_gpu_processes() {
  local pids
  pids="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | sed '/^$/d' || true)"
  if [[ -n "${pids//[[:space:]]/}" ]]; then
    echo "CONTROL CLEANUP GPU PIDS: $pids" >&2
    while read -r pid; do [[ -n "$pid" ]] && kill -TERM "$pid" 2>/dev/null || true; done <<< "$pids"
    sleep 10
    pids="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | sed '/^$/d' || true)"
    while read -r pid; do [[ -n "$pid" ]] && kill -KILL "$pid" 2>/dev/null || true; done <<< "$pids"
  fi
}

check_gpu_idle() {
  local active
  active="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null || true)"
  [[ -z "${active//[[:space:]]/}" ]]
}

trap 'status=$?; cleanup_gpu_processes; check_gpu_idle || status=90; exit "$status"' EXIT
cd "$D"
test "$(git rev-parse HEAD)" = 0632e4282d50bf60155dfac98cf9b6af0068d6a9
test -z "$(git status --porcelain --untracked-files=all)"
test "$(sha256sum "$R" | cut -d" " -f1)" = "$S"
test -f "$RUN/train/train_driver_report.json"
test -f "$RUN/merged/merge_report.json"
test -d "$ADAPTER"
test -d "$MERGED"
test ! -e /tmp/p4c-a53189b6-c15
test ! -e /tmp/p4c-a53189b6-c15_fwrp2
check_gpu_idle

echo "DUALGPU EVAL START C15=GPU0 C15-FWRP2=GPU1" >&2
timeout --signal=TERM --kill-after=60 15000 \
  "$E" -m phase6.plan030_p4_t3_live_eval \
    --live-execute \
    --owner-receipt "$R" \
    --owner-receipt-sha256 "$S" \
    --run-root "$RUN" \
    --data-dir "$D/phase6/data/plan030_p4_t3_packet_v1" \
    --train-checkpoint-dir "$ADAPTER" \
    --train-checkpoint-tree-sha256 "$ADAPTER_TREE" \
    --merged-path "$MERGED" \
    --merged-tree-sha256 "$MERGED_TREE" \
    --c15-merged-path "$C15" \
    --episode-concurrency 8 \
    --quarantine-existing-eval \
    --expected-implementation-commit 0632e4282d50bf60155dfac98cf9b6af0068d6a9 \
    --i-have-owner-approval

test -f "$EVAL_REPORT"
echo "DUALGPU EVAL COMPLETE" >&2
check_gpu_idle

"$T" -m phase6.plan030_p4_t3_pipeline \
  --finalize-split \
  --run-root "$RUN" \
  --owner-receipt "$R" \
  --owner-receipt-sha256 "$S"

test -f "$PIPELINE_REPORT"
echo "PIPELINE_COMPLETE DUALGPU" >&2
