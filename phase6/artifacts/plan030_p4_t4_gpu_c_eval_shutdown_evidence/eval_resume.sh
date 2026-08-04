#!/usr/bin/env bash
set -euo pipefail
D=/root/autodl-tmp/agentic-gov-p4-gpuc-source-c5f0abd
R=/root/autodl-tmp/owner-receipts/plan030_p4_gpuc_96d64fe_continuation1_owner_authorization.json
S=ad7b71032a7e902eef35c502bca69b1d4cffcfb809b70e0779b799fd5c519f7c
RUN=/root/autodl-tmp/runs/plan030_p4_gpuc/2bdfb5c17994-20260803T133152Z
ADAPTER="$RUN/checkpoints/C15-FWRP2"
ADAPTER_TREE=29c63bf70549f9709e382ef7e560853ce512afa2a7b05094904c67404e241a99
MERGED="$RUN/merged/C15-FWRP2"
MERGED_TREE=a3079a2100ccec2b1ae5e6f5231a529ea4212d9814af5c6df1a28e5d3d9c1f55
TRAIN_REPORT="$RUN/train/train_driver_report.json"
MERGE_REPORT="$RUN/merged/merge_report.json"
EVAL_REPORT="$RUN/eval/eval_driver_report.json"
T=/root/autodl-tmp/src/OpenPipe-ART-main/.venv/bin/python
E=/root/autodl-tmp/src/OpenPipe-ART-main/vllm_runtime/.venv/bin/python
SHORT_TMP=/tmp/p4c-ad7b7103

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
export TMPDIR="$SHORT_TMP"
export TORCHINDUCTOR_CACHE_DIR="$RUN/torchinductor_cache_eval_resume1"
export TRITON_CACHE_DIR="$RUN/triton_cache_eval_resume1"
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export PATH="$PATH:$(dirname "$E")"

rm -rf "$SHORT_TMP"
mkdir -p "$SHORT_TMP"
chmod 700 "$SHORT_TMP"
if [[ "$(ulimit -Sn)" -lt 65535 ]]; then
  ulimit -n 65535 2>/dev/null || ulimit -n "$(ulimit -Hn)"
fi

check_gpu_idle() {
  local active
  active="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null || true)"
  [[ -z "${active//[[:space:]]/}" ]] || {
    echo "STOP: residual GPU process: $active" >&2
    return 6
  }
}
trap 'status=$?; check_gpu_idle || status=$?; exit "$status"' EXIT
cd "$D"

test "$(git rev-parse HEAD)" = 96d64fe74481f0bb5db56a0518b9747050d3ec8a
test -z "$(git status --porcelain --untracked-files=all)"
test "$(sha256sum "$R" | cut -d" " -f1)" = "$S"
test "$(sha256sum "$TRAIN_REPORT" | cut -d" " -f1)" = 0187b86947d414651da741e5183cb4894ec906c324b803aa0b61d0820fa44c0f
test "$(sha256sum "$MERGE_REPORT" | cut -d" " -f1)" = eb93cb2100a03a663a608c52e228b2395dbb7cae271facc1000000e599008136
test ! -f "$EVAL_REPORT"
test "$(find "$RUN/eval" -type f -name "*episodes.jsonl" -exec cat {} + 2>/dev/null | wc -l)" -eq 0
check_gpu_idle

"$T" - <<'PY'
import json
from pathlib import Path
from phase6.plan030_p3_t6_common import tree_sha256
r=json.loads(Path('/root/autodl-tmp/owner-receipts/plan030_p4_gpuc_96d64fe_continuation1_owner_authorization.json').read_text())
run=Path(r['run_root'])
merge=json.loads((run/'merged/merge_report.json').read_text())
assert r['execution_authorized'] is True and r['resume_authorized'] is True
assert r['fresh_retraining_authorized'] is False and r['retrain_authorized'] is False
assert r['merge_eval_finalize_only'] is True and r['attempt1_output_admitted'] is False
assert tree_sha256(run/'checkpoints/C15-FWRP2')=='29c63bf70549f9709e382ef7e560853ce512afa2a7b05094904c67404e241a99'
assert tree_sha256(run/'merged/C15-FWRP2')=='a3079a2100ccec2b1ae5e6f5231a529ea4212d9814af5c6df1a28e5d3d9c1f55'
assert merge['report_sha256']=='8abdf499c8261d2ef849f99ffff79e3d4deeacee60beed515aa93322c0b5f0a0'
assert merge['receipt_sha256']=='ad7b71032a7e902eef35c502bca69b1d4cffcfb809b70e0779b799fd5c519f7c'
print('EVAL_RESUME_EXACT_PREFLIGHT_PASS')
PY

echo "EVAL-ONLY RESUME START tmp=$SHORT_TMP" >&2
timeout --signal=TERM --kill-after=30 14400 \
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
    --i-have-owner-approval

test -f "$EVAL_REPORT"
echo "EVAL-ONLY RESUME COMPLETE" >&2

"$T" -m phase6.plan030_p4_t3_pipeline \
  --finalize-split \
  --run-root "$RUN" \
  --owner-receipt "$R" \
  --owner-receipt-sha256 "$S"

echo "PIPELINE_COMPLETE EVAL-ONLY RESUME" >&2
