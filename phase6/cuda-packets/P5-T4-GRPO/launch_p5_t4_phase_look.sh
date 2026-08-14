#!/usr/bin/env bash
# P5-T4 look launcher: step-100 frozen 300-dev x K=8 paired look (ckpt720 vs
# 0100) on the owner-frozen eval topology (brief §2.6):
#   GPU0 = frozen sim ONLY (Qwen3-4B + ckpt-2070), SIM_GPU_UTIL=0.50, NO trainer
#   GPU1 = ONE agent dense vLLM, util 0.70, concurrency 64
#   order = one arm at a time (--arm ckpt720, then --arm 0100)
#   0100   = offline merge-to-dense (W3 owns the merge recipe); the driver only
#            receives --agent-path; a failure NEVER falls back to ckpt720
#   NLI = cpu, adjudicator = remote deepseek-v4-flash
# Look is a PURE vLLM eval — no ART trainer, no DEDICATED, no training env.
#
# Approval layers (all fail closed, mirroring launch_p5_t4_phase_e1.sh):
#   L1 owner receipt + dual env vars  --i-have-owner-approval
#   L2 receipt content must authorize phase_E1_look_step100=true and keep
#      t5_holdout=false / E2=false / training=false
#   L3 --execute-look additionally requires PLAN030_P5_T4_PHASE_LOOK_EXECUTE=1
#
# Without --execute-look this launcher performs the full CPU dry preflight and
# prints PHASE_LOOK_READY; it never touches CUDA.
set -euo pipefail

ROOT="${REPO_ROOT:-$(cd "$(dirname "$0")/../../.." && pwd)}"
# Host Python hint (doc-only, brief §2.8): the ART .venv is the TRAIN python;
# the look is a pure vLLM eval and may use vllm_runtime/.venv (has vllm).  We
# do not SSH to verify anything here; the CPU dry path needs only python3.
if [[ -x /root/autodl-tmp/src/OpenPipe-ART-main/vllm_runtime/.venv/bin/python ]]; then
  PYTHON_BIN="${PYTHON_BIN:-/root/autodl-tmp/src/OpenPipe-ART-main/vllm_runtime/.venv/bin/python}"
else
  PYTHON_BIN="${PYTHON_BIN:-python3}"
fi
export PYTHONPATH="$ROOT/src:$ROOT${PYTHONPATH:+:$PYTHONPATH}"

sha_file() { sha256sum "$1" 2>/dev/null | awk '{print $1}' || shasum -a 256 "$1" | awk '{print $1}'; }

usage() {
  cat <<'EOF'
Usage: launch_p5_t4_phase_look.sh --i-have-owner-approval [--dry-run | --execute-look]
                                    [--arm ckpt720|0100] [--agent-path PATH]

Required environment (layer 1):
  PLAN030_P5_T4_OWNER_APPROVAL=1
  PLAN030_P5_T4_LAUNCH_APPROVAL=1
  OWNER_RECEIPT=/path/to/owner_receipt.json
  OWNER_RECEIPT_SHA256=<64-hex>

--execute-look additionally requires (layer 3):
  PLAN030_P5_T4_PHASE_LOOK_EXECUTE=1
  --arm ckpt720|0100        one arm at a time
  --agent-path PATH         required for --arm 0100 (offline merge-to-dense);
                            must exist and must NOT equal the ckpt720 path

Without --execute-look the launcher runs the CPU dry preflight and prints
PHASE_LOOK_READY (no CUDA).  Any missing gate prints NOT_AUTHORIZED and
exits 2.
EOF
}

refuse() {
  echo "NOT_AUTHORIZED: $1" >&2
  exit 2
}

MODE=dry-run
ARM=""
AGENT_PATH=""
seen_approval=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --i-have-owner-approval) seen_approval=1 ;;
    --dry-run) MODE=dry-run ;;
    --execute-look) MODE=execute ;;
    --arm) ARM="${2:-}"; shift ;;
    --agent-path) AGENT_PATH="${2:-}"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
  esac
  shift
done

[[ "$seen_approval" == 1 ]] || refuse "--i-have-owner-approval is required"

# L1: dual env gates + receipt path/sha.
[[ "${PLAN030_P5_T4_OWNER_APPROVAL:-0}" == 1 ]] || \
  refuse "PLAN030_P5_T4_OWNER_APPROVAL must be exactly 1"
[[ "${PLAN030_P5_T4_LAUNCH_APPROVAL:-0}" == 1 ]] || \
  refuse "PLAN030_P5_T4_LAUNCH_APPROVAL must be exactly 1"
[[ -n "${OWNER_RECEIPT:-}" ]] || refuse "OWNER_RECEIPT path required"
[[ -n "${OWNER_RECEIPT_SHA256:-}" ]] || refuse "OWNER_RECEIPT_SHA256 required"
[[ "$OWNER_RECEIPT_SHA256" =~ ^[0-9a-f]{64}$ ]] || refuse "malformed OWNER_RECEIPT_SHA256"
[[ -f "$OWNER_RECEIPT" && ! -L "$OWNER_RECEIPT" ]] || \
  refuse "owner receipt missing or not a regular file: $OWNER_RECEIPT"
[[ "$(sha_file "$OWNER_RECEIPT")" == "$OWNER_RECEIPT_SHA256" ]] || \
  refuse "owner receipt SHA mismatch vs OWNER_RECEIPT_SHA256"

# L3: execute mode needs the execute gate + arm + agent path.
if [[ "$MODE" == execute ]]; then
  [[ "${PLAN030_P5_T4_PHASE_LOOK_EXECUTE:-0}" == 1 ]] || \
    refuse "--execute-look requires PLAN030_P5_T4_PHASE_LOOK_EXECUTE=1"
  [[ -n "$ARM" && ( "$ARM" == ckpt720 || "$ARM" == 0100 ) ]] || \
    refuse "--execute-look requires --arm ckpt720|0100"
  [[ -n "$AGENT_PATH" ]] || \
    refuse "--execute-look requires --agent-path"
fi

# Layer 2: receipt content must authorize the step-100 look and forbid
# holdout / E2 / training.
"$PYTHON_BIN" - <<'PY' || refuse "receipt does not authorize phase_E1_look_step100=true (L2)"
import json
import os
import sys

receipt = json.load(open(os.environ["OWNER_RECEIPT"], encoding="utf-8"))
boundaries = receipt.get("authorization_boundaries", {})
if boundaries.get("phase_E1_look_step100") is not True:
    sys.exit(1)
for flag in ("t5_holdout", "E2", "training"):
    if boundaries.get(flag) is not False:
        sys.exit(1)
print(
    "phase_E1_look_step100=1 (receipt-bound)",
    "t5_holdout=0 E2=0 training=0",
    flush=True,
)
PY

# Frozen topology env pins (brief §2.6) — export so the driver preflight and
# the future live path see the exact identity.  No DEDICATED / ART / trainer
# variables are ever set here.
export SIM_GPU_ID="${SIM_GPU_ID:-0}"
export SIM_GPU_UTIL="${SIM_GPU_UTIL:-0.50}"
export NLI_DEVICE="${NLI_DEVICE:-cpu}"
export AGENT_VLLM_EXTRA_ENGINE_ARGS_JSON="${AGENT_VLLM_EXTRA_ENGINE_ARGS_JSON:-{\"gpu_memory_utilization\":0.70}}"
export AGENT_MAX_CONCURRENT_REQUESTS="${AGENT_MAX_CONCURRENT_REQUESTS:-64}"
export VLLM_WORKER_MULTIPROC_METHOD="${VLLM_WORKER_MULTIPROC_METHOD:-spawn}"
# vLLM/flashinfer JIT needs ninja; it lives in the vllm_runtime venv bin.
if [[ -d /root/autodl-tmp/src/OpenPipe-ART-main/vllm_runtime/.venv/bin ]]; then
  export PATH="/root/autodl-tmp/src/OpenPipe-ART-main/vllm_runtime/.venv/bin:${PATH}"
fi
# vLLM IPC uses AF_UNIX; sockaddr_un.sun_path is 107 chars. Keep TMPDIR short.
export TMPDIR="${TMPDIR:-/tmp/p5t4look}"
mkdir -p "$TMPDIR"
LOOK_OUT_DIR="${LOOK_OUT_DIR:-/root/autodl-tmp/agentic-gov-runs/p5-t4/look-step100}"
export LOOK_OUT_DIR
export LOOK_EPISODE_CONCURRENCY="${LOOK_EPISODE_CONCURRENCY:-64}"

PREFLIGHT_ARGS=(--receipt "$OWNER_RECEIPT")
if [[ -n "$ARM" ]]; then
  PREFLIGHT_ARGS+=(--arm "$ARM")
  [[ -n "$AGENT_PATH" ]] && PREFLIGHT_ARGS+=(--agent-path "$AGENT_PATH")
fi
"$PYTHON_BIN" -m phase6.plan030_p5_t4_phase_look preflight \
  "${PREFLIGHT_ARGS[@]}" \
  || refuse "CPU dry preflight failed (freeze pins / receipt / agent path)"

echo "PHASE_LOOK_READY"
echo "look_step=100 dev_tasks=300 k=8"
echo "arms=ckpt720_baseline+0100_candidate one_arm_at_a_time"
echo "topology=GPU0=frozen_sim_only(SIM_GPU_UTIL=0.50,no_trainer) GPU1=agent_dense_vllm(util=0.70,concurrency=64)"
echo "nli=cpu adjudicator=remote_deepseek-v4-flash"
echo "reward_binding=sr5-final-prepared-pool-k8-v3-r1"
echo "dry_run=$([[ "$MODE" == dry-run ]] && echo 1 || echo 0)"
echo "execute_look=$([[ "$MODE" == execute ]] && echo 1 || echo 0)"

if [[ "$MODE" == dry-run ]]; then
  exit 0
fi

# Execute path (owner-gated): the live backend fails closed unless the GPU
# host + execute gate are present; the driver never falls back to ckpt720.
[[ "${PLAN030_P5_T4_PHASE_LOOK_EXECUTE:-0}" == 1 ]] || \
  refuse "--execute-look requires PLAN030_P5_T4_PHASE_LOOK_EXECUTE=1 (lost)"

echo "PHASE_LOOK_EXECUTING: arm=$ARM agent_path=$AGENT_PATH"
# Both arms must share one out-dir so `pair` can find
# raw_episodes/arm_ckpt720_episodes.jsonl and arm_0100_episodes.jsonl
# (R1 I-1: per-arm sibling dirs break the pair seam).
export PLAN030_P5_T4_LOOK_LIVE_ENGINES=1
export PLAN030_P5_T4_LOOK_ARM="$ARM"
SMOKE_ARGS=()
if [[ -n "${LOOK_SMOKE_N:-}" ]]; then
  SMOKE_ARGS+=(--smoke-n "$LOOK_SMOKE_N")
fi
exec "$PYTHON_BIN" -m phase6.plan030_p5_t4_phase_look run-arm \
  --arm "$ARM" \
  --agent-path "$AGENT_PATH" \
  --backend live \
  --out-dir "$LOOK_OUT_DIR" \
  "${SMOKE_ARGS[@]}"
