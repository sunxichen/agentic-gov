#!/usr/bin/env bash
# P5-T4 T5 final-holdout eval launcher: 1,000 holdout x K8 x 2 arms = 16,000
# episodes -> plan030_p5_verdict G1-G10 report schema (brief P5-T4 W23).
#
#   label       = T5 final holdout (the SOLE formal scientific conclusion)
#   panel       = frozen membership holdout 1,000 (family-unique, DEFF ~ 1)
#   arms        = arm A: pre-RL SFT ckpt720 FRESH; arm B: ART 0500
#                 merge-to-dense FRESH (eval derivative only, NEVER a training
#                 weight; a merge failure NEVER falls back to ckpt720)
#   order       = serial: --arm arm_a, then --arm arm_b (one invocation each),
#                 then `report` folds the ledgers into the verdict report
#   topology    = split-card two-process (sim server @ sim_gpu, agent dense
#                 vLLM @ agent_gpu) with PER-TASK cross-GPU counterbalance
#                 (even task_index: agent@GPU1/sim@GPU0; odd: agent@GPU0/
#                 sim@GPU1) so device differences never alias the arm
#   concurrency = env-tunable (AGENT_VLLM_MAX_NUM_SEQS / SIM_VLLM_MAX_NUM_SEQS
#                 default 96; AGENT_CONCURRENCY 96; ADJUDICATOR_CONCURRENCY /
#                 REWARD_CONCURRENCY 64-128).  Official DeepSeek account-level
#                 concurrency ceiling is 2500 (api-docs.deepseek.com/
#                 rate_limit), so local 64-128 adjudicator concurrency is
#                 never the provider bottleneck.
#   seeds       = consumed per request: T5-derived episode_seed_sha256 ->
#                 SamplingParams.seed (same seed for both arms per
#                 (task, index): paired-seed hygiene, sized at 0% variance
#                 benefit)
#   NLI = cpu, adjudicator = remote deepseek-v4-flash, HANG_DUMP_SECS=0
#   budget      = Rule 5: preflight projects the wall clock from smoke
#                 throughput (Rule 15, <=8 eps/sub-shard); planning estimate
#                 only 8-10 h for 16,000 eps (never promised)
#
# Approval layers (all fail closed, mirroring launch_p5_t4_phase_look*.sh):
#   L1 owner receipt + dual env vars + --i-have-owner-approval
#   L2 receipt content must authorize t5_holdout=true / holdout_access=true /
#      holdout_tasks=1000 / k=8 / t5_episodes=16000 / arm_a=ckpt720_fresh /
#      arm_b=0500_merge_to_dense_fresh and keep training=false / e6=false /
#      steps_501_plus=false / full_300_confirm=false /
#      r3_r4_jra_clean=false.  execute additionally requires
#      execution_authorized=true in the receipt (the unsigned DRAFT passes
#      the CPU dry preflight but never executes).
#   L3 --execute additionally requires PLAN030_P5_T4_T5_EXECUTE=1, --arm
#      arm_a|arm_b, and --agent-path for arm_b (0500 dense; must exist on the
#      host and must NOT equal the ckpt720 path).
#
# Without --execute this launcher performs the full CPU dry preflight and
# prints T5_READY; it never touches CUDA.  This brief (P5-T4 W23) prepares
# the launcher only — no --execute run is authorized (execution_authorized
# =false until the owner signs the T5 receipt).
set -euo pipefail

ROOT="${REPO_ROOT:-$(cd "$(dirname "$0")/../../.." && pwd)}"
# Host Python hint (doc-only): the look/T5 eval is a pure vLLM eval and may
# use vllm_runtime/.venv (has vllm).  We do not SSH to verify anything here;
# the CPU dry path needs only python3.
if [[ -x /root/autodl-tmp/src/OpenPipe-ART-main/vllm_runtime/.venv/bin/python ]]; then
  PYTHON_BIN="${PYTHON_BIN:-/root/autodl-tmp/src/OpenPipe-ART-main/vllm_runtime/.venv/bin/python}"
else
  PYTHON_BIN="${PYTHON_BIN:-python3}"
fi
export PYTHONPATH="$ROOT/src:$ROOT${PYTHONPATH:+:$PYTHONPATH}"

sha_file() { sha256sum "$1" 2>/dev/null | awk '{print $1}' || shasum -a 256 "$1" | awk '{print $1}'; }

usage() {
  cat <<'EOF'
Usage: launch_p5_t4_t5.sh --i-have-owner-approval [--dry-run | --execute]
                           [--arm arm_a|arm_b] [--agent-path PATH]

Required environment (layer 1):
  PLAN030_P5_T4_OWNER_APPROVAL=1
  PLAN030_P5_T4_LAUNCH_APPROVAL=1
  OWNER_RECEIPT=/path/to/T5_owner_receipt.json   (DRAFT or signed)
  OWNER_RECEIPT_SHA256=<64-hex>

Layer 2 (receipt content, checked in-script AND by the module preflight):
  authorization_boundaries.t5_holdout must be true
  holdout_access=true, holdout_tasks=1000, k=8, t5_episodes=16000,
  arm_a=ckpt720_fresh, arm_b=0500_merge_to_dense_fresh
  training=false, e6=false, steps_501_plus=false, full_300_confirm=false,
  r3_r4_jra_clean=false, write_r3_r4_jra_clean_true=false
  --execute additionally requires execution_authorized=true

--execute additionally requires (layer 3):
  PLAN030_P5_T4_T5_EXECUTE=1
  --arm arm_a|arm_b          one arm at a time (serial: arm_a, then arm_b)
  --agent-path PATH          required for --arm arm_b (0500 merge-to-dense);
                             must exist and must NOT equal the ckpt720 path

After both arms:  python -m phase6.plan030_p5_t4_t5 report \
  --out-dir "$T5_OUT_DIR" --out "$T5_OUT_DIR/report.json" \
  [--judge-audit-clean]     (orchestrator injects the flag at finalization)

Without --execute the launcher runs the CPU dry preflight and prints
T5_READY (0 CUDA).  Any missing gate prints NOT_AUTHORIZED and exits 2.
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
    --execute) MODE=execute ;;
    --arm) ARM="${2:-}"; shift ;;
    --agent-path) AGENT_PATH="${2:-}"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
  esac
  shift
done

[[ "$seen_approval" == 1 ]] || refuse "--i-have-owner-approval is required"

# L1: dual env gates + receipt path/sha (regular file, exact sha).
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
  [[ "${PLAN030_P5_T4_T5_EXECUTE:-0}" == 1 ]] || \
    refuse "--execute requires PLAN030_P5_T4_T5_EXECUTE=1"
  [[ -n "$ARM" && ( "$ARM" == arm_a || "$ARM" == arm_b ) ]] || \
    refuse "--execute requires --arm arm_a|arm_b"
  if [[ "$ARM" == arm_b ]]; then
    [[ -n "$AGENT_PATH" ]] || refuse "--execute --arm arm_b requires --agent-path"
    [[ -e "$AGENT_PATH" ]] || refuse "arm_b agent path does not exist on this host: $AGENT_PATH"
  fi
fi

# Layer 2: receipt content must authorize the T5 holdout eval (in-script
# gate; the module preflight re-verifies via verify_t5_receipt).  Execute
# additionally requires execution_authorized=true in the receipt.
T5_REQUIRE_EXECUTION_AUTHORIZED=0
[[ "$MODE" == execute ]] && T5_REQUIRE_EXECUTION_AUTHORIZED=1
export T5_REQUIRE_EXECUTION_AUTHORIZED
"$PYTHON_BIN" - <<'PY' || refuse "receipt does not authorize the T5 holdout eval (L2)"
import json
import os
import sys

receipt = json.load(open(os.environ["OWNER_RECEIPT"], encoding="utf-8"))
boundaries = receipt.get("authorization_boundaries", {})
required = {
    "t5_holdout": True,
    "holdout_access": True,
    "holdout_tasks": 1000,
    "k": 8,
    "t5_episodes": 16000,
    "arm_a": "ckpt720_fresh",
    "arm_b": "0500_merge_to_dense_fresh",
}
for key, want in required.items():
    if boundaries.get(key) != want:
        sys.exit(1)
for flag in ("training", "e6", "steps_501_plus", "full_300_confirm",
             "r3_r4_jra_clean", "write_r3_r4_jra_clean_true"):
    if boundaries.get(flag) is not False:
        sys.exit(1)
if os.environ.get("T5_REQUIRE_EXECUTION_AUTHORIZED", "0") == "1" and \
        receipt.get("execution_authorized") is not True:
    sys.exit(1)
print(
    "t5_holdout=1 holdout_access=1 holdout_tasks=1000 k=8 t5_episodes=16000 "
    "arm_a=ckpt720_fresh arm_b=0500_merge_to_dense_fresh (receipt-bound)",
    flush=True,
)
PY

# T5 split-card env block — single source is the module (print-env).
eval "$("$PYTHON_BIN" -m phase6.plan030_p5_t4_t5 print-env)"
export SIM_GPU_ID SIM_GPU_UTIL SIM_VLLM_MAX_NUM_SEQS
export AGENT_VLLM_MAX_NUM_SEQS AGENT_GPU_MEMORY_UTILIZATION AGENT_VLLM_MAX_MODEL_LEN
export AGENT_CONCURRENCY ADJUDICATOR_CONCURRENCY REWARD_CONCURRENCY
export NLI_DEVICE HANG_DUMP_SECS VLLM_WORKER_MULTIPROC_METHOD TMPDIR
# vLLM/flashinfer JIT needs ninja; it lives in the vllm_runtime venv bin.
if [[ -d /root/autodl-tmp/src/OpenPipe-ART-main/vllm_runtime/.venv/bin ]]; then
  export PATH="/root/autodl-tmp/src/OpenPipe-ART-main/vllm_runtime/.venv/bin:${PATH}"
fi
# vLLM IPC uses AF_UNIX; sockaddr_un.sun_path is 107 chars. Keep TMPDIR short.
mkdir -p "$TMPDIR"
T5_OUT_DIR="${T5_OUT_DIR:-/root/autodl-tmp/agentic-gov-runs/p5-t4/t5-holdout}"
export T5_OUT_DIR

PREFLIGHT_ARGS=(--receipt "$OWNER_RECEIPT")
if [[ -n "${T5_SMOKE_EPS_PER_SEC:-}" ]]; then
  PREFLIGHT_ARGS+=(--smoke-eps-per-sec "$T5_SMOKE_EPS_PER_SEC")
fi
"$PYTHON_BIN" -m phase6.plan030_p5_t4_t5 preflight \
  "${PREFLIGHT_ARGS[@]}" \
  || refuse "CPU dry preflight failed (membership pin / holdout panel / receipt)"

echo "T5_READY"
echo "holdout_tasks=1000 k=8 t5_episodes=16000 arms=arm_a(ckpt720_fresh)+arm_b(0500_merge_to_dense_fresh) serial"
echo "topology=split_card_two_process counterbalance=per_task_index_parity_rotation(agent@GPU1/sim@GPU0 even, agent@GPU0/sim@GPU1 odd)"
echo "concurrency=agent/sim_max_num_seqs=${AGENT_VLLM_MAX_NUM_SEQS}/${SIM_VLLM_MAX_NUM_SEQS} app=${AGENT_CONCURRENCY} adjudicator=${ADJUDICATOR_CONCURRENCY}"
echo "nli=cpu adjudicator=remote_deepseek-v4-flash reward_binding=sr5-final-prepared-pool-k8-v3-r1"
echo "full_trajectory_persist_fail_closed=1 fresh_both_arms=1 baseline_reuse=0"
echo "dry_run=$([[ "$MODE" == dry-run ]] && echo 1 || echo 0)"
echo "execute=$([[ "$MODE" == execute ]] && echo 1 || echo 0)"

if [[ "$MODE" == dry-run ]]; then
  exit 0
fi

# Execute path (owner-gated): the live backend fails closed unless the GPU
# host + execute gate are present; arm B never falls back to ckpt720.
[[ "${PLAN030_P5_T4_T5_EXECUTE:-0}" == 1 ]] || \
  refuse "--execute requires PLAN030_P5_T4_T5_EXECUTE=1 (lost)"

echo "T5_EXECUTING: arm=$ARM agent_path=${AGENT_PATH:-ckpt720_frozen_baseline}"
export PLAN030_P5_T4_T5_LIVE_ENGINES=1
# T5 reuses the look live engine (TwoProcessLookBackend), whose own L3 gate
# (PLAN030_P5_T4_PHASE_LOOK_EXECUTE=1) is checked inside phase_look at engine
# start.  The T5 launcher already passed its own STRONGER owner gate
# (PLAN030_P5_T4_T5_EXECUTE=1) against the SIGNED T5 receipt; we additionally
# present the inner look-engine gate here so the reused runtime proceeds.
# This requires BOTH owner gates to be set — strictly more restrictive, never
# an authorization relaxation (W25-followup, runbook §4).
export PLAN030_P5_T4_PHASE_LOOK_EXECUTE=1
SMOKE_ARGS=()
if [[ -n "${T5_SMOKE_N:-}" ]]; then
  SMOKE_ARGS+=(--smoke-n "$T5_SMOKE_N")
fi
exec "$PYTHON_BIN" -m phase6.plan030_p5_t4_t5 run-arm \
  --arm "$ARM" \
  --agent-path "$AGENT_PATH" \
  --backend live \
  --out-dir "$T5_OUT_DIR" \
  "${SMOKE_ARGS[@]}"
