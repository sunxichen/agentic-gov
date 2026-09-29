#!/usr/bin/env bash
# P5-T4 E5 (step-500) look launcher: 96-task stratified × K8 steering look
# (owner decision 2026-08-17; consult p5-t4-e4e5-look-96task; W21).  This
# brief (P5-T4 W21) prepares the launcher + unsigned receipt ONLY.
#
#   label       = STRATIFIED_96_STEERING_CHECK (NOT a full-dev look)
#   panel       = frozen 96-task stratified panel (12 cell × 8, family-unique)
#                 from panel_manifest.json (W16), PINNED by this receipt
#   every GPU card = ONE worker process running the dense agent + frozen sim
#                    IN THE SAME PROCESS (T3b same-card shape)
#   shard 0    = first 48 of the 96 frozen tasks (whole K8 groups, 384 episodes)
#   shard 1    = last 48 of the 96 frozen tasks (whole K8 groups, 384 episodes)
#   episodes   = 768 + 768 = 1536 live episodes (vs 4,800 full-300; −68%)
#   arms       = fresh ckpt720 + fresh 0500, one arm at a time; baseline reuse
#                is PROHIBITED (fresh_both_arms=1, baseline_reuse=0).  The
#                400 (ckpt720) baseline is NEVER reused for the 500 look.
#   order      = one arm at a time (--arm ckpt720, then --arm 0500)
#   0500       = ART 0500 merge-to-dense (candidate; the merge itself is NOT
#                 implemented here — the worker only receives --agent-path and
#                 a failure NEVER falls back to ckpt720).  0500 exists only
#                 after the E5 train wave (401-500) completes; its dense path /
#                 tree hash are TO_BE_MEASURED_AFTER_E5_TRAIN and are pinned by
#                 the unsigned steering-96 look receipt, not invented.
#   util        = agent 0.45 / sim 0.30 per card (T3b same-card evidence)
#   concurrency = 8 per card (NOT the step-100 64 split-card number)
#   seeds       = consumed per request: bind_look_episode_seed(row) ->
#                 SamplingParams.seed (SeededVllmAgentBackend)
#   NLI = cpu, adjudicator = remote deepseek-v4-flash
#   off-peak    = preferred (Beijing peak 09-12 / 14-18 excluded) to cut cost
# The step-100 look (launch_p5_t4_phase_look.sh / LiveLookRuntime) is untouched.
#
# Approval layers (all fail closed):
#   L1 owner receipt + dual env vars + --i-have-owner-approval
#   L2 the E5 look receipt (draft or signed) must authorize look_step500=true
#      and keep t5_holdout=false / holdout_access=false.  It must NOT require
#      the step-400 look flag and must NOT require training=false.  If the
#      receipt already carries the STEERING96 amendment (steering_96=true /
#      document_type ..._STEERING96_DRAFT) its steering pins must hold:
#      look_episodes==1536, label=STRATIFIED_96_STEERING_CHECK,
#      baseline_reuse!=true, fresh_both_arms=true.  Legacy full-500 receipts
#      without those keys remain acceptable (look_step500 is still required).
#      train_from_dense_merge=true / promote_0400_to_t5=true /
#      promote_0500_to_t5=true are rejected outright.
#   L3 --execute additionally requires PLAN030_P5_T4_PHASE_LOOK_EXECUTE=1
#      --arm ckpt720|0500 --agent-path PATH --shard 0|1
#
# Without --execute this launcher performs the full CPU dry preflight and
# prints PHASE_LOOK_500_READY (0 CUDA); it never starts training.  This brief
# (P5-T4 W21) prepares the launcher only — no --execute run is authorized
# (execution_authorized=false until the owner signs the steering-96 receipt).
set -euo pipefail

ROOT="${REPO_ROOT:-$(cd "$(dirname "$0")/../../.." && pwd)}"
# Host Python hint (doc-only): the ART .venv is the TRAIN python; the look is
# a pure vLLM eval and may use vllm_runtime/.venv (has vllm).  We do not SSH
# to verify anything here; the CPU dry path needs only python3.
if [[ -x /root/autodl-tmp/src/OpenPipe-ART-main/vllm_runtime/.venv/bin/python ]]; then
  PYTHON_BIN="${PYTHON_BIN:-/root/autodl-tmp/src/OpenPipe-ART-main/vllm_runtime/.venv/bin/python}"
else
  PYTHON_BIN="${PYTHON_BIN:-python3}"
fi
export PYTHONPATH="$ROOT/src:$ROOT${PYTHONPATH:+:$PYTHONPATH}"

sha_file() { sha256sum "$1" 2>/dev/null | awk '{print $1}' || shasum -a 256 "$1" | awk '{print $1}'; }

usage() {
  cat <<'EOF'
Usage: launch_p5_t4_phase_look_500.sh --i-have-owner-approval [--dry-run | --execute]
                                       [--arm ckpt720|0500] [--agent-path PATH] [--shard 0|1]

Required environment (layer 1):
  PLAN030_P5_T4_OWNER_APPROVAL=1
  PLAN030_P5_T4_LAUNCH_APPROVAL=1
  OWNER_RECEIPT=/path/to/E5_look_receipt.json   (draft or signed)
  OWNER_RECEIPT_SHA256=<64-hex>

Layer 2 (receipt content, checked in-script AND by the dual preflight):
  authorization_boundaries.look_step500 must be true
  t5_holdout=false and holdout_access=false
  NOT required: the step-400 look flag, training=false
  Rejected if present as true: train_from_dense_merge, promote_0400_to_t5,
  promote_0500_to_t5

--execute additionally requires (layer 3):
  PLAN030_P5_T4_PHASE_LOOK_EXECUTE=1
  --arm ckpt720|0500        one arm at a time
  --agent-path PATH         required for --arm 0500 (merge-to-dense); must
                            exist and must NOT equal the ckpt720 path
  --shard 0|1               this process's shard (one GPU per process)

Without --execute the launcher runs the CPU dry preflight and prints
PHASE_LOOK_500_READY (0 CUDA).  Any missing gate prints NOT_AUTHORIZED and
exits 2.  Two workers (--shard 0 and --shard 1) are launched separately for
each arm; merge_arm_shards + pair fold the shard ledgers afterwards.
EOF
}

refuse() {
  echo "NOT_AUTHORIZED: $1" >&2
  exit 2
}

MODE=dry-run
ARM=""
AGENT_PATH=""
SHARD=""
seen_approval=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --i-have-owner-approval) seen_approval=1 ;;
    --dry-run) MODE=dry-run ;;
    --execute) MODE=execute ;;
    --arm) ARM="${2:-}"; shift ;;
    --agent-path) AGENT_PATH="${2:-}"; shift ;;
    --shard) SHARD="${2:-}"; shift ;;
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

# L3: execute mode needs the execute gate + arm + agent path + shard.
if [[ "$MODE" == execute ]]; then
  [[ "${PLAN030_P5_T4_PHASE_LOOK_EXECUTE:-0}" == 1 ]] || \
    refuse "--execute requires PLAN030_P5_T4_PHASE_LOOK_EXECUTE=1"
  [[ -n "$ARM" && ( "$ARM" == ckpt720 || "$ARM" == 0500 ) ]] || \
    refuse "--execute requires --arm ckpt720|0500"
  [[ -n "$AGENT_PATH" ]] || \
    refuse "--execute requires --agent-path"
  [[ -n "$SHARD" && ( "$SHARD" == 0 || "$SHARD" == 1 ) ]] || \
    refuse "--execute requires --shard 0|1"
fi

# Layer 2: the E5 look receipt (draft or signed) must authorize look_step500=true
# and keep t5_holdout=false / holdout_access=false.  It must NOT require the
# step-400 look flag (E5 has moved on) and must NOT require training=false
# (the E5 wave trains 401-500).  If present, train_from_dense_merge=true /
# promote_0400_to_t5=true / promote_0500_to_t5=true are rejected outright.
# W17 steering-96 addendum: when the receipt already declares the STEERING96
# amendment (steering_96=true or document_type ..._STEERING96_DRAFT) its
# steering pins must hold (look_episodes==1536, label, baseline_reuse!=true,
# fresh_both_arms=true).  Legacy full-500 receipts carry none of those keys
# and remain acceptable.
"$PYTHON_BIN" - <<'PY' || refuse "receipt does not authorize look_step500=true (L2)"
import json
import os
import sys

receipt = json.load(open(os.environ["OWNER_RECEIPT"], encoding="utf-8"))
boundaries = receipt.get("authorization_boundaries", {})
if boundaries.get("look_step500") is not True:
    sys.exit(1)
for flag in ("t5_holdout", "holdout_access"):
    if boundaries.get(flag) is not False:
        sys.exit(1)
for flag in ("train_from_dense_merge", "promote_0400_to_t5", "promote_0500_to_t5"):
    if boundaries.get(flag) is True:
        sys.exit(1)
# W17 steering-96 addendum (additive, backward compatible).
steer = boundaries.get("steering_96")
if steer is not None and steer is not True:
    sys.exit(1)
doc_type = str(receipt.get("document_type", ""))
is_steering = steer is True or "STEERING96" in doc_type
if is_steering:
    if receipt.get("label") not in (None, "STRATIFIED_96_STEERING_CHECK"):
        sys.exit(1)
    if receipt.get("baseline_reuse") is True or receipt.get("fresh_both_arms") is not True:
        sys.exit(1)
    budget = receipt.get("budget", {}) or {}
    if budget.get("look_episodes") not in (None, 1536):
        sys.exit(1)
print(
    "look_step500=1 (receipt-bound)",
    "steering96=" + ("1" if is_steering else "0"),
    "t5_holdout=0 holdout_access=0",
    "no_step400_flag_required no_training_false_required",
    flush=True,
)
PY

# Step-500 dual-worker topology notes (no DEDICATED / ART / trainer variables
# are ever set; nothing here starts training).
export NLI_DEVICE="${NLI_DEVICE:-cpu}"
export LOOK_DUAL_CONCURRENCY="${LOOK_DUAL_CONCURRENCY:-8}"
export VLLM_WORKER_MULTIPROC_METHOD="${VLLM_WORKER_MULTIPROC_METHOD:-spawn}"
# vLLM/flashinfer JIT needs ninja; it lives in the vllm_runtime venv bin.
if [[ -d /root/autodl-tmp/src/OpenPipe-ART-main/vllm_runtime/.venv/bin ]]; then
  export PATH="/root/autodl-tmp/src/OpenPipe-ART-main/vllm_runtime/.venv/bin:${PATH}"
fi
# vLLM IPC uses AF_UNIX; sockaddr_un.sun_path is 107 chars. Keep TMPDIR short.
export TMPDIR="${TMPDIR:-/tmp/p5t4look500}"
mkdir -p "$TMPDIR"
LOOK_OUT_DIR="${LOOK_OUT_DIR:-/root/autodl-tmp/agentic-gov-runs/p5-t4/look-step500}"
export LOOK_OUT_DIR

PREFLIGHT_ARGS=(--receipt "$OWNER_RECEIPT" --look-step 500)
if [[ -n "$ARM" ]]; then
  PREFLIGHT_ARGS+=(--arm "$ARM")
  [[ -n "$AGENT_PATH" ]] && PREFLIGHT_ARGS+=(--agent-path "$AGENT_PATH")
fi
if [[ -n "$SHARD" ]]; then
  PREFLIGHT_ARGS+=(--shard "$SHARD")
fi
"$PYTHON_BIN" -m phase6.plan030_p5_t4_look_dual preflight \
  "${PREFLIGHT_ARGS[@]}" \
  || refuse "CPU dry preflight failed (freeze pins / E5 look receipt / agent path)"

echo "PHASE_LOOK_500_READY"
echo "look_step=500 label=STRATIFIED_96_STEERING_CHECK not_full_dev_look=1"
echo "dev_tasks=96 k=8 (frozen stratified 96-task panel; 12 cell x 8, family-unique)"
echo "arms=ckpt720_baseline+0500_candidate one_arm_at_a_time fresh_both_arms=1 baseline_reuse=0"
echo "episodes=768+768=1536 (vs 4800 full-300; steering-96 panel)"
echo "topology=dual_worker (one GPU per process: dense agent + frozen sim in-process, agent_util=0.45 sim_util=0.30 concurrency=8)"
echo "shards=48_tasks+384_episodes_per_card whole_K8_groups (96_task_panel)"
echo "off_peak=preferred (Beijing peak 09-12 / 14-18 excluded; no hour/DeepSeek cap)"
echo "nli=cpu adjudicator=remote_deepseek-v4-flash"
echo "reward_binding=sr5-final-prepared-pool-k8-v3-r1"
echo "0 CUDA (dry path)"
echo "dry_run=$([[ "$MODE" == dry-run ]] && echo 1 || echo 0)"
echo "execute=$([[ "$MODE" == execute ]] && echo 1 || echo 0)"

if [[ "$MODE" == dry-run ]]; then
  exit 0
fi

# Execute path (owner-gated): the dual live backend fails closed unless the
# GPU host + execute gate + dual live gate are present; the worker never falls
# back to ckpt720 and never starts training.
[[ "${PLAN030_P5_T4_PHASE_LOOK_EXECUTE:-0}" == 1 ]] || \
  refuse "--execute requires PLAN030_P5_T4_PHASE_LOOK_EXECUTE=1 (lost)"

echo "PHASE_LOOK_500_EXECUTING: arm=$ARM shard=$SHARD agent_path=$AGENT_PATH"
# One process, one GPU.  Both shards share one out-dir so `merge` + `pair`
# can find the per-arm shard ledgers afterwards.
export PLAN030_P5_T4_LOOK_DUAL_LIVE_ENGINES=1
exec "$PYTHON_BIN" -m phase6.plan030_p5_t4_look_dual run-shard \
  --look-step 500 \
  --arm "$ARM" \
  --shard "$SHARD" \
  --agent-path "$AGENT_PATH" \
  --backend live \
  --out-dir "$LOOK_OUT_DIR"
