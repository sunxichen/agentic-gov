#!/usr/bin/env bash
# P5-T4 Phase E1 launcher: formal long-wave GRPO steps 1–100 on the historical
# ART dedicated stack (trainer_gpu_ids=[0], inference_gpu_ids=[1]), NOT the T3b
# dual-worker probe topology.  Shape: 100 x 8 x K=8 = 6400 base rollouts.
#
# Approval layers (all fail closed):
#   L1 owner receipt + dual env vars  --i-have-owner-approval
#   L2 receipt content must authorize phase_E1_wave_steps_1_100=true
#   L3 --execute-train additionally requires PLAN030_P5_T4_PHASE_E1_EXECUTE=1
#
# Without --execute-train this launcher performs the full CPU dry preflight
# and prints PHASE_E1_READY; it never touches CUDA.
set -euo pipefail

ROOT="${REPO_ROOT:-$(cd "$(dirname "$0")/../../.." && pwd)}"
# Historical train path uses the ART checkout .venv (has `art` installed).
# vllm_runtime/.venv does NOT ship `art` — Phase D used .venv via REMOTE_PYTHON_BIN.
PYTHON_BIN="${PYTHON_BIN:-/root/autodl-tmp/src/OpenPipe-ART-main/.venv/bin/python}"
export PYTHONPATH="$ROOT/src:$ROOT${PYTHONPATH:+:$PYTHONPATH}"

sha_file() { sha256sum "$1" 2>/dev/null | awk '{print $1}' || shasum -a 256 "$1" | awk '{print $1}'; }

usage() {
  cat <<'EOF'
Usage: launch_p5_t4_phase_e1.sh --i-have-owner-approval [--dry-run | --execute-train]

Required environment (layer 1):
  PLAN030_P5_T4_OWNER_APPROVAL=1
  PLAN030_P5_T4_LAUNCH_APPROVAL=1
  OWNER_RECEIPT=/path/to/owner_receipt.json
  OWNER_RECEIPT_SHA256=<64-hex>

--execute-train additionally requires (layer 3):
  PLAN030_P5_T4_PHASE_E1_EXECUTE=1

Without all gates the launcher prints NOT_AUTHORIZED and exits 2.
EOF
}

refuse() {
  echo "NOT_AUTHORIZED: $1" >&2
  exit 2
}

MODE=dry-run
[[ "$#" -le 2 ]] || { usage >&2; exit 2; }
for arg in "$@"; do
  case "$arg" in
    --i-have-owner-approval) : ;;
    --dry-run) MODE=dry-run ;;
    --execute-train) MODE=execute ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
  esac
done

[[ "${PLAN030_P5_T4_OWNER_APPROVAL:-0}" == 1 ]] || \
  refuse "PLAN030_P5_T4_OWNER_APPROVAL must be exactly 1"
[[ "${PLAN030_P5_T4_LAUNCH_APPROVAL:-0}" == 1 ]] || \
  refuse "PLAN030_P5_T4_LAUNCH_APPROVAL must be exactly 1"

if [[ "$MODE" == execute ]]; then
  [[ "${PLAN030_P5_T4_PHASE_E1_EXECUTE:-0}" == 1 ]] || \
    refuse "--execute-train requires PLAN030_P5_T4_PHASE_E1_EXECUTE=1"
fi

[[ -n "${OWNER_RECEIPT:-}" ]] || refuse "OWNER_RECEIPT path required"
[[ -n "${OWNER_RECEIPT_SHA256:-}" ]] || refuse "OWNER_RECEIPT_SHA256 required"
[[ "$OWNER_RECEIPT_SHA256" =~ ^[0-9a-f]{64}$ ]] || refuse "malformed OWNER_RECEIPT_SHA256"
[[ -f "$OWNER_RECEIPT" && ! -L "$OWNER_RECEIPT" ]] || \
  refuse "owner receipt missing or not a regular file: $OWNER_RECEIPT"
[[ "$(sha_file "$OWNER_RECEIPT")" == "$OWNER_RECEIPT_SHA256" ]] || \
  refuse "owner receipt SHA mismatch vs OWNER_RECEIPT_SHA256"

# Layer 2: receipt content must explicitly authorize Phase E1.
"$PYTHON_BIN" - <<'PY' || refuse "receipt does not authorize phase_E1_wave_steps_1_100=true"
import json
import os
import sys

receipt = json.load(open(os.environ["OWNER_RECEIPT"], encoding="utf-8"))
boundaries = receipt.get("authorization_boundaries", {})
if boundaries.get("phase_E1_wave_steps_1_100") is not True:
    sys.exit(1)
print(
    "phase_E1_wave_steps_1_100=1 (receipt-bound)",
    "phase=" + str(receipt.get("phase")),
    flush=True,
)
PY

if ! "$PYTHON_BIN" -m phase6.plan030_p5_t4_preflight verify \
    --owner-receipt "$OWNER_RECEIPT" \
    --owner-receipt-sha256 "$OWNER_RECEIPT_SHA256" \
    --now-utc "$(date -u +%Y%m%dT%H%M%SZ)"; then
  refuse "receipt binding or CPU preflight failed"
fi

RESOLVED_RUN_ROOT="$("$PYTHON_BIN" -m phase6.plan030_receipt_binding resolve-run-root \
  --owner-receipt "$OWNER_RECEIPT" \
  --owner-receipt-sha256 "$OWNER_RECEIPT_SHA256" \
  --now-utc "$(date -u +%Y%m%dT%H%M%SZ)")"
[[ -n "$RESOLVED_RUN_ROOT" ]] || refuse "resolve-run-root returned empty"
[[ "$RESOLVED_RUN_ROOT" == /root/autodl-tmp/agentic-gov-runs/p5-t4/* ]] || \
  refuse "resolved run root escapes the T4 prefix: $RESOLVED_RUN_ROOT"
[[ ! -e "$RESOLVED_RUN_ROOT" ]] || \
  refuse "resolved run root already exists (fresh E1 wave only): $RESOLVED_RUN_ROOT"

RUN_ROOT="$RESOLVED_RUN_ROOT"
RUN_NAME="$(basename "$RUN_ROOT")"
mkdir -p "$RUN_ROOT/preflight" "$RUN_ROOT/logs" "$RUN_ROOT/ledger" "$RUN_ROOT/evidence"
mkdir -p "$RUN_ROOT/tmp" "$RUN_ROOT/wandb" "$RUN_ROOT/triton_cache"
echo "RUN_NAME=$RUN_NAME" > "$RUN_ROOT/preflight/launch_identity.env"
echo "RUN_ROOT=$RUN_ROOT" >> "$RUN_ROOT/preflight/launch_identity.env"
echo "mode=t4_phase_e1" >> "$RUN_ROOT/preflight/launch_identity.env"
echo "owner_receipt_sha256=$OWNER_RECEIPT_SHA256" >> "$RUN_ROOT/preflight/launch_identity.env"
echo "started_at_utc=$(date -u +%Y%m%dT%H%M%SZ)" >> "$RUN_ROOT/preflight/launch_identity.env"

MANIFEST_DIR="$RUN_ROOT/preflight"
"$PYTHON_BIN" -m phase6.plan030_p5_t4_phase_e1 build-manifest \
  --out-dir "$MANIFEST_DIR"
"$PYTHON_BIN" -m phase6.plan030_p5_t4_phase_e1 load-check \
  --manifest "$MANIFEST_DIR/phase_e1_exact_manifest.jsonl"
MANIFEST_SHA="$("$PYTHON_BIN" -m phase6.plan030_p5_t4_phase_e1 print-env \
  | sed -n "s/^export EXACT_CANDIDATE_MANIFEST_SHA256='\([^']*\)'$/\1/p" | head -1)"
SCHEDULE_SHA="$("$PYTHON_BIN" -m phase6.plan030_p5_t4_phase_e1 print-env \
  | sed -n "s/^export EXACT_FORMAL_SCHEDULE_SHA256='\([^']*\)'$/\1/p" | head -1)"

nvidia-smi --query-gpu=index,name,uuid,memory.used,memory.total,utilization.gpu --format=csv \
  > "$RUN_ROOT/preflight/gpu_before.csv"
"$PYTHON_BIN" - "$RUN_ROOT" <<'PY'
import json
import os
import subprocess
import sys
import time

run_root = sys.argv[1]
raw = subprocess.check_output(
    [
        "nvidia-smi",
        "--query-gpu=index,name,uuid,memory.used,memory.total,utilization.gpu",
        "--format=csv,noheader",
    ],
    text=True,
)
devices = []
for line in raw.strip().splitlines():
    parts = [p.strip() for p in line.split(",")]
    devices.append(
        {"index": parts[0], "name": parts[1], "uuid": parts[2],
         "memory_used": parts[3], "memory_total": parts[4], "utilization_gpu": parts[5]}
    )
    used = int(parts[3].split()[0])
    util = int(parts[5].split()[0])
    if used > 256 or util > 0:
        raise SystemExit(f"GPU not idle: {line}")
lease = {
    "lease_id": "p5-t4-phase-e1-wave-steps-1-100",
    "claimed_gpus": [0, 1],
    "devices": devices,
    "claimed_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "owner": "p5-t4-phase-e1-launcher",
    "shape": "100x8x8=6400 base rollouts",
}
path = os.path.join(run_root, "preflight", "gpu_lease.json")
with open(path, "w", encoding="utf-8") as fh:
    json.dump(lease, fh, indent=2)
    fh.write("\n")
print(json.dumps(lease, indent=2))
PY

echo "PHASE_E1_READY"
echo "packet=plan030_p5_t4_packet_v1"
echo "run_root=$RUN_ROOT"
echo "run_name=$RUN_NAME"
echo "owner_receipt_sha256=$OWNER_RECEIPT_SHA256"
echo "manifest_sha256=$MANIFEST_SHA"
echo "schedule_sha256=$SCHEDULE_SHA"
echo "shape=TRAIN_STEPS=100 GROUPS_PER_STEP=8 GROUP_SIZE_K=8 -> 6400 base rollouts"
echo "topology=DEDICATED=1 trainer_gpu_ids=[0] inference_gpu_ids=[1] SIM_GPU_ID=0 NLI=cpu adjudicator=deepseek-v4-flash"
echo "rollout_weights_mode=merged"

if [[ "$MODE" == dry-run ]]; then
  echo "dry_run=1"
  echo "execute_train=0"
  echo "--- resolved Phase E1 env (audit; single source: phase6.plan030_p5_t4_phase_e1.phase_e1_env) ---"
  "$PYTHON_BIN" -m phase6.plan030_p5_t4_phase_e1 print-env
  exit 0
fi

[[ "${PLAN030_P5_T4_PHASE_E1_EXECUTE:-0}" == 1 ]] || \
  refuse "--execute-train requires PLAN030_P5_T4_PHASE_E1_EXECUTE=1"
[[ "${PLAN030_P5_T4_LAUNCH_APPROVAL:-0}" == 1 ]] || refuse "PLAN030_P5_T4_LAUNCH_APPROVAL lost"

export REPO="${REPO:-$ROOT}"
cd "$REPO"
"$PYTHON_BIN" -m phase6.plan030_p5_t4_phase_e1 print-env > "$RUN_ROOT/preflight/phase_e1.env"
set -a
# shellcheck disable=SC1090
. "$RUN_ROOT/preflight/phase_e1.env"
set +a

export DATA_ROOT="/root/autodl-tmp/agentic-gov-runs/p5-t4"
export RUN_NAME
export RUN_DIR="$RUN_ROOT"
export ART_DIR="$RUN_DIR/.art"
export ART_MODEL_NAME="${ART_MODEL_NAME:-agent-grpo-p5t4e1-$RUN_NAME}"
export ART_PROJECT="${ART_PROJECT:-agentic-gov-plan030-p5-t4}"
export OUTPUT_PATH="$RUN_DIR/summary.json"
export EXACT_CANDIDATE_MANIFEST_PATH="$MANIFEST_DIR/phase_e1_exact_manifest.jsonl"
export EXACT_FORMAL_SCHEDULE_PATH="$ROOT/phase6/data/plan030_p5_t4_schedule_v1/schedule_groups.jsonl"
export EXACT_EXPOSURE_LEDGER_PATH="$RUN_ROOT/ledger/exact_exposure_ledger.jsonl"
export ADJUDICATOR_CACHE_PATH="$RUN_DIR/adjudicator_cache.json"
export ART_SRC="${ART_SRC:-/root/autodl-tmp/src/OpenPipe-ART-main}"
export PATH="$ART_SRC/vllm_runtime/.venv/bin:$PATH"
export HF_HOME="${HF_HOME:-/root/autodl-tmp/hf-home}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME/transformers}"
export WANDB_DIR="$RUN_DIR/wandb"
# vLLM IPC uses AF_UNIX; sockaddr_un.sun_path is 107 chars. Keep TMPDIR short.
export TMPDIR="${TMPDIR:-/tmp/p5t4e1}"
mkdir -p "$TMPDIR"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$RUN_ROOT/triton_cache}"

# Seed NLI snapshot into source tree (hardlink/copy; symlink fails repo_relative).
# Host stores the snapshot under prior source trees after reboots — try known paths.
NLI_DST="$ROOT/models/huggingface/MoritzLaurer__mDeBERTa-v3-base-mnli-xnli"
if [[ ! -f "$NLI_DST/config.json" ]]; then
  NLI_SRC=""
  for _nli_cand in \
    "${NLI_SRC_OVERRIDE:-}" \
    /root/autodl-tmp/agentic-gov-p5-source-t4/models/huggingface/MoritzLaurer__mDeBERTa-v3-base-mnli-xnli \
    /root/autodl-tmp/agentic-gov-p5-source/models/huggingface/MoritzLaurer__mDeBERTa-v3-base-mnli-xnli \
    /root/autodl-tmp/models/huggingface/MoritzLaurer__mDeBERTa-v3-base-mnli-xnli \
    /root/agentic-gov/models/huggingface/MoritzLaurer__mDeBERTa-v3-base-mnli-xnli; do
    [[ -n "$_nli_cand" && -f "$_nli_cand/config.json" ]] || continue
    NLI_SRC="$_nli_cand"
    break
  done
  [[ -n "$NLI_SRC" ]] || refuse "NLI snapshot not found on host (MoritzLaurer mDeBERTa)"
  mkdir -p "$(dirname "$NLI_DST")"
  # Prefer hardlink tree (cp -a --link) then full copy.
  if cp -a --link "$NLI_SRC" "$NLI_DST" 2>/dev/null; then
    echo "seeded_nli=hardlink from=$NLI_SRC"
  else
    cp -a "$NLI_SRC" "$NLI_DST"
    echo "seeded_nli=copy from=$NLI_SRC"
  fi
fi
[[ -f "$NLI_DST/config.json" ]] || refuse "NLI seed failed: missing $NLI_DST/config.json"

# Seed secrets (.env: DeepSeek / W&B) from a known host tree — never print contents.
if [[ ! -f "$ROOT/.env" ]]; then
  for _env_src in \
    /root/autodl-tmp/agentic-gov-p5-source/.env \
    /root/autodl-tmp/agentic-gov-p5-source-t4/.env \
    /root/autodl-tmp/agentic-gov-p5t4-source-4832b57a2afd/.env; do
    if [[ -f "$_env_src" && ! -L "$_env_src" ]]; then
      cp -a "$_env_src" "$ROOT/.env"
      chmod 600 "$ROOT/.env"
      echo "seeded_env_from=$(basename "$(dirname "$_env_src")")"
      break
    fi
  done
fi
[[ -f "$ROOT/.env" ]] || refuse "missing $ROOT/.env (DeepSeek/W&B secrets required)"

echo "PHASE_E1_EXECUTING: historical ART train path via scripts/phase6_full_grpo.sh"
exec bash "$ROOT/scripts/phase6_full_grpo.sh"
