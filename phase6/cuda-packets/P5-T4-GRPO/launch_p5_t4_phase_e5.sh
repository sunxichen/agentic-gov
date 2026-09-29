#!/usr/bin/env bash
# P5-T4 Phase E5 launcher: resume ART 0400 and train lifetime steps 401–500
# on the same E1..E4 run root. ART dedicated topology (NOT T3b look, NOT
# new run). Shape: +100 steps x 8 groups x K=8 = 6400 base rollouts.
# TRAIN_STEPS=500 (ART lifetime cap; resume from 0400). Manifest = schedule
# 401–500.
#
# Approval layers (fail closed):
#   L1 owner receipt + dual env vars + --i-have-owner-approval
#   L2 receipt: phase_E5 / steps_401_500 / training=true; t5/holdout false;
#      train_from_dense_merge != true; steps_501_plus / phase_E5_and_beyond != true
#   L3 --execute-train requires PLAN030_P5_T4_PHASE_E5_EXECUTE=1
#
# Look@500 is NOT launched from this script (separate look receipt/window).
set -euo pipefail

ROOT="${REPO_ROOT:-$(cd "$(dirname "$0")/../../.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-/root/autodl-tmp/src/OpenPipe-ART-main/.venv/bin/python}"
export PYTHONPATH="$ROOT/src:$ROOT${PYTHONPATH:+:$PYTHONPATH}"

E1_RUN_ROOT="/root/autodl-tmp/agentic-gov-runs/p5-t4/2e3d16996f38-20260812T161331Z"
E1_ART_MODEL_NAME="agent-grpo-p5t4e1-2e3d16996f38-20260812T161331Z"
CKPT_DIR="$E1_RUN_ROOT/.art/agentic-gov-phase6-grpo/models/$E1_ART_MODEL_NAME/checkpoints"

sha_file() { sha256sum "$1" 2>/dev/null | awk '{print $1}' || shasum -a 256 "$1" | awk '{print $1}'; }

usage() {
  cat <<'EOF'
Usage: launch_p5_t4_phase_e5.sh --i-have-owner-approval [--dry-run | --execute-train]

Resumes the existing E1..E4 run root (0400). Does not create a new run root.
Look@500 is NOT launched from this script.

Required environment (layer 1):
  PLAN030_P5_T4_OWNER_APPROVAL=1
  PLAN030_P5_T4_LAUNCH_APPROVAL=1
  OWNER_RECEIPT=/path/to/signed_e5_receipt.json
  OWNER_RECEIPT_SHA256=<64-hex>

--execute-train additionally requires:
  PLAN030_P5_T4_PHASE_E5_EXECUTE=1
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
  [[ "${PLAN030_P5_T4_PHASE_E5_EXECUTE:-0}" == 1 ]] || \
    refuse "--execute-train requires PLAN030_P5_T4_PHASE_E5_EXECUTE=1"
fi
[[ -n "${OWNER_RECEIPT:-}" ]] || refuse "OWNER_RECEIPT path required"
[[ -n "${OWNER_RECEIPT_SHA256:-}" ]] || refuse "OWNER_RECEIPT_SHA256 required"
[[ "$OWNER_RECEIPT_SHA256" =~ ^[0-9a-f]{64}$ ]] || refuse "malformed OWNER_RECEIPT_SHA256"
[[ -f "$OWNER_RECEIPT" && ! -L "$OWNER_RECEIPT" ]] || \
  refuse "owner receipt missing or not a regular file: $OWNER_RECEIPT"
[[ "$(sha_file "$OWNER_RECEIPT")" == "$OWNER_RECEIPT_SHA256" ]] || \
  refuse "owner receipt SHA mismatch vs OWNER_RECEIPT_SHA256"

"$PYTHON_BIN" - <<'PY' || refuse "receipt does not authorize E5 steps 401-500"
import json, os, sys
receipt = json.load(open(os.environ["OWNER_RECEIPT"], encoding="utf-8"))
if receipt.get("execution_authorized") is not True:
    sys.exit(1)
b = receipt.get("authorization_boundaries", {})
if b.get("phase_E5") is not True and b.get("phase_E5_wave_steps_401_500") is not True:
    sys.exit(1)
if b.get("steps_401_500") is not True and b.get("phase_E5_wave_steps_401_500") is not True:
    sys.exit(1)
if b.get("training") is not True:
    sys.exit(1)
if b.get("t5_holdout") is not False:
    sys.exit(1)
if b.get("holdout_access") is not False:
    sys.exit(1)
if b.get("train_from_dense_merge") is True:
    sys.exit(1)
if b.get("steps_501_plus") is True or b.get("phase_E5_and_beyond") is True:
    sys.exit(1)
print("phase_E5=1 steps_401_500=1 training=1 t5=0 holdout=0 dense_merge=0 501plus=0", flush=True)
PY

if ! "$PYTHON_BIN" -m phase6.plan030_p5_t4_preflight verify \
    --owner-receipt "$OWNER_RECEIPT" \
    --owner-receipt-sha256 "$OWNER_RECEIPT_SHA256" \
    --now-utc "$(date -u +%Y%m%dT%H%M%SZ)"; then
  refuse "receipt binding or CPU preflight failed"
fi

RUN_ROOT="$E1_RUN_ROOT"
[[ -d "$RUN_ROOT" ]] || refuse "E1 run root missing: $RUN_ROOT"
[[ -d "$RUN_ROOT/.art" ]] || refuse "ART_DIR missing under E1 run root"
[[ -d "$CKPT_DIR" ]] || refuse "ART checkpoints dir missing: $CKPT_DIR"
LATEST_CKPT="$(ls -1 "$CKPT_DIR" 2>/dev/null | sort | tail -1 || true)"
[[ -n "$LATEST_CKPT" ]] || refuse "no ART checkpoints under $CKPT_DIR"
[[ "$LATEST_CKPT" =~ ^[0-9]+$ ]] || refuse "unexpected checkpoint name: $LATEST_CKPT"
if (( 10#$LATEST_CKPT < 400 )); then
  refuse "latest ART checkpoint $LATEST_CKPT < 0400; E5 must resume at or after 0400"
fi
if (( 10#$LATEST_CKPT >= 500 )); then
  refuse "latest ART checkpoint $LATEST_CKPT already >= 0500; E5 train is done"
fi

MANIFEST_DIR="$RUN_ROOT/preflight/e5"
mkdir -p "$MANIFEST_DIR" "$RUN_ROOT/logs" "$RUN_ROOT/ledger" "$RUN_ROOT/evidence" \
  "$RUN_ROOT/tmp" "$RUN_ROOT/wandb" "$RUN_ROOT/triton_cache"
"$PYTHON_BIN" -m phase6.plan030_p5_t4_phase_e5 build-manifest --out-dir "$MANIFEST_DIR"
"$PYTHON_BIN" -m phase6.plan030_p5_t4_phase_e5 load-check \
  --manifest "$MANIFEST_DIR/phase_e5_exact_manifest.jsonl"

nvidia-smi --query-gpu=index,name,uuid,memory.used,memory.total,utilization.gpu --format=csv \
  > "$RUN_ROOT/preflight/e5_gpu_before.csv"
"$PYTHON_BIN" - "$RUN_ROOT" <<'PY'
import json, os, subprocess, sys, time
run_root = sys.argv[1]
raw = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=index,name,uuid,memory.used,memory.total,utilization.gpu",
     "--format=csv,noheader"],
    text=True,
)
devices = []
for line in raw.strip().splitlines():
    parts = [p.strip() for p in line.split(",")]
    devices.append({"index": parts[0], "name": parts[1], "uuid": parts[2],
                    "memory_used": parts[3], "memory_total": parts[4],
                    "utilization_gpu": parts[5]})
    used = int(parts[3].split()[0])
    util = int(parts[5].split()[0])
    if used > 256 or util > 0:
        raise SystemExit(f"GPU not idle: {line}")
lease = {
    "lease_id": "p5-t4-phase-e5-wave-steps-401-500",
    "claimed_gpus": [0, 1],
    "devices": devices,
    "claimed_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "owner": "p5-t4-phase-e5-launcher",
    "shape": "resume 0400; TRAIN_STEPS=500 lifetime; +6400 base rollouts",
    "run_root": run_root,
}
path = os.path.join(run_root, "preflight", "e5_gpu_lease.json")
with open(path, "w", encoding="utf-8") as fh:
    json.dump(lease, fh, indent=2)
    fh.write("\n")
print(json.dumps(lease, indent=2))
PY

echo "PHASE_E5_READY"
echo "resume_run_root=$RUN_ROOT"
echo "resume_ckpt=$LATEST_CKPT"
echo "art_model=$E1_ART_MODEL_NAME"
echo "owner_receipt_sha256=$OWNER_RECEIPT_SHA256"
echo "shape=TRAIN_STEPS=500 lifetime (ART steps 401-500) 8x8 -> 6400 base rollouts"
echo "topology=DEDICATED=1 trainer_gpu_ids=[0] inference_gpu_ids=[1] SIM_GPU_ID=0 NLI=cpu"
echo "look_not_launched=1"

if [[ "$MODE" == dry-run ]]; then
  echo "dry_run=1"
  echo "execute_train=0"
  "$PYTHON_BIN" -m phase6.plan030_p5_t4_phase_e5 print-env
  exit 0
fi

[[ "${PLAN030_P5_T4_PHASE_E5_EXECUTE:-0}" == 1 ]] || \
  refuse "--execute-train requires PLAN030_P5_T4_PHASE_E5_EXECUTE=1"

export REPO="${REPO:-$ROOT}"
cd "$REPO"
"$PYTHON_BIN" -m phase6.plan030_p5_t4_phase_e5 print-env > "$RUN_ROOT/preflight/phase_e5.env"
set -a
# shellcheck disable=SC1090
. "$RUN_ROOT/preflight/phase_e5.env"
set +a

# Fail-closed: E3+ training default is HANG_DUMP_SECS=0 (Owner decision #4).
if [[ "${HANG_DUMP_SECS:-}" != "0" ]]; then
  refuse "HANG_DUMP_SECS must be 0 after sourcing phase_e5.env (got '${HANG_DUMP_SECS:-}')"
fi

export DATA_ROOT="/root/autodl-tmp/agentic-gov-runs/p5-t4"
export RUN_NAME="2e3d16996f38-20260812T161331Z"
export RUN_DIR="$RUN_ROOT"
export ART_DIR="$RUN_DIR/.art"
export ART_MODEL_NAME="$E1_ART_MODEL_NAME"
export ART_PROJECT="${ART_PROJECT:-agentic-gov-plan030-p5-t4}"
# Preserve E1..E4 summaries; new wave writes summary.e5.json then we keep all.
if [[ -f "$RUN_DIR/summary.json" && ! -f "$RUN_DIR/summary.e4.json" ]]; then
  cp -a "$RUN_DIR/summary.json" "$RUN_DIR/summary.e4.json"
fi
export OUTPUT_PATH="$RUN_DIR/summary.e5.json"
export EXACT_CANDIDATE_MANIFEST_PATH="$MANIFEST_DIR/phase_e5_exact_manifest.jsonl"
export EXACT_FORMAL_SCHEDULE_PATH="$ROOT/phase6/data/plan030_p5_t4_schedule_v1/schedule_groups.jsonl"
export EXACT_EXPOSURE_LEDGER_PATH="$RUN_ROOT/ledger/exact_exposure_ledger.jsonl"
export ADJUDICATOR_CACHE_PATH="$RUN_DIR/adjudicator_cache.json"
export ART_SRC="${ART_SRC:-/root/autodl-tmp/src/OpenPipe-ART-main}"
export PATH="$ART_SRC/vllm_runtime/.venv/bin:$PATH"
export HF_HOME="${HF_HOME:-/root/autodl-tmp/hf-home}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME/transformers}"
export WANDB_DIR="$RUN_DIR/wandb"
export TMPDIR="${TMPDIR:-/tmp/p5t4e5}"
mkdir -p "$TMPDIR"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$RUN_ROOT/triton_cache}"

NLI_DST="$ROOT/models/huggingface/MoritzLaurer__mDeBERTa-v3-base-mnli-xnli"
if [[ ! -f "$NLI_DST/config.json" ]]; then
  NLI_SRC=""
  for _nli_cand in \
    "${NLI_SRC_OVERRIDE:-}" \
    /root/autodl-tmp/agentic-gov-p5-source-t4/models/huggingface/MoritzLaurer__mDeBERTa-v3-base-mnli-xnli \
    /root/autodl-tmp/agentic-gov-p5-source/models/huggingface/MoritzLaurer__mDeBERTa-v3-base-mnli-xnli \
    /root/autodl-tmp/models/huggingface/MoritzLaurer__mDeBERTa-v3-base-mnli-xnli \
    /root/agentic-gov/models/huggingface/MoritzLaurer__mDeBERTa-v3-base-mnli-xnli \
    /root/autodl-tmp/agentic-gov-p5t4-source-437c2b5-look/models/huggingface/MoritzLaurer__mDeBERTa-v3-base-mnli-xnli; do
    [[ -n "$_nli_cand" && -f "$_nli_cand/config.json" ]] || continue
    NLI_SRC="$_nli_cand"
    break
  done
  [[ -n "$NLI_SRC" ]] || refuse "NLI snapshot not found on host"
  mkdir -p "$(dirname "$NLI_DST")"
  if cp -a --link "$NLI_SRC" "$NLI_DST" 2>/dev/null; then
    echo "seeded_nli=hardlink from=$NLI_SRC"
  else
    cp -a "$NLI_SRC" "$NLI_DST"
    echo "seeded_nli=copy from=$NLI_SRC"
  fi
fi
[[ -f "$NLI_DST/config.json" ]] || refuse "NLI seed failed"

if [[ ! -f "$ROOT/.env" ]]; then
  for _env_src in \
    /root/autodl-tmp/agentic-gov-p5-source/.env \
    /root/autodl-tmp/agentic-gov-p5-source-t4/.env \
    /root/autodl-tmp/agentic-gov-p5t4-source-4832b57a2afd/.env \
    /root/autodl-tmp/agentic-gov-p5t4-source-8522d86e29fe/.env \
    /root/autodl-tmp/agentic-gov-p5t4-source-39d364ef3412/.env \
    /root/autodl-tmp/agentic-gov-p5t4-source-437c2b5/.env \
    /root/autodl-tmp/agentic-gov-p5t4-source-437c2b5-look/.env; do
    if [[ -f "$_env_src" && ! -L "$_env_src" ]]; then
      cp -a "$_env_src" "$ROOT/.env"
      chmod 600 "$ROOT/.env"
      echo "seeded_env_from=$(basename "$(dirname "$_env_src")")"
      break
    fi
  done
fi
[[ -f "$ROOT/.env" ]] || refuse "missing $ROOT/.env"

echo "PHASE_E5_EXECUTING: resume $E1_ART_MODEL_NAME from $LATEST_CKPT via scripts/phase6_full_grpo.sh"
exec bash "$ROOT/scripts/phase6_full_grpo.sh"
