#!/usr/bin/env bash
# PLAN030-S1: exactly 176 tasks × K=8 × SFT/C15 = 2816 episodes.
#
# 需 owner 批准后方可执行 / REQUIRES OWNER APPROVAL BEFORE ANY GPU WORK.
# Flags/environment are only a human-presence gate; the immutable receipt and
# host-preflight are the authorization and identity gates.
set -euo pipefail

readonly EXPECTED_SFT_DIGEST_ALGORITHM="sha256_content_bag_v1_sorted_file_sha256_lf"
readonly DEFAULT_REPO_ROOT="/root/agentic-gov"
readonly DEFAULT_DATA_DIR_SUFFIX="phase6/data/plan030_s1_hardval_eval"
readonly DEFAULT_PACKET_SUFFIX="phase6/cuda-packets/PLAN030-S1-HARDVAL-SFT-VS-C15/task_packet.md"
readonly FIXED_INTERPRETER_PATH="/root/autodl-tmp/src/OpenPipe-ART-main/.venv/bin/python"

usage() {
  cat <<'EOF'
Usage (all owner inputs are mandatory):
  PLAN030_S1_HARDVAL_OWNER_APPROVAL=1 bash launch_hardval_eval.sh \
    --i-have-owner-approval \
    --implementation-commit <40-lowercase-hex> \
    --owner-receipt <canonical-json-path> --owner-receipt-sha256 <sha256> \
    --packet-sha256 <sha256> --interpreter-sha256 <sha256> \
    --sft-content-digest-algorithm sha256_content_bag_v1_sorted_file_sha256_lf \
    --sft-content-digest-sha256 <sha256> \
    --run-root <absolute-deterministic-path>

Optional: --repo-root PATH --data-dir PATH --packet-path PATH
          --sft-agent-path PATH --c15-agent-path PATH --episode-concurrency N

The interpreter and executor are fixed to the receipt-bound paths; override
arguments are rejected.

Both the flag and PLAN030_S1_HARDVAL_OWNER_APPROVAL=1 are required, but do not
constitute authorization. The supplied receipt must bind every displayed input.
EOF
}

sha256_file() {
  local path="$1"
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum -- "$path" | awk '{print $1}'
  else
    shasum -a 256 -- "$path" | awk '{print $1}'
  fi
}

require_sha256() {
  [[ "$1" =~ ^[0-9a-f]{64}$ ]] || { echo "REFUSING: $2 must be a lowercase SHA-256" >&2; exit 3; }
}

OWNER_FLAG=0
IMPLEMENTATION_COMMIT=""
OWNER_RECEIPT=""
OWNER_RECEIPT_SHA256=""
PACKET_SHA256=""
INTERPRETER_SHA256=""
SFT_CONTENT_DIGEST_ALGORITHM=""
SFT_CONTENT_DIGEST_SHA256=""
RUN_ROOT=""
REPO_ROOT="${REPO_ROOT:-$DEFAULT_REPO_ROOT}"
DATA_DIR=""
PACKET_PATH=""
SFT_AGENT_PATH="/root/autodl-tmp/checkpoints/agent_sft/qwen3_4b_lora_r128/merged_4b_ckpt720"
C15_AGENT_PATH="/root/autodl-tmp/checkpoints/agent_c15_merged/c0c15_0724_084538_ckpt0015_merged_bf16"
EPISODE_CONCURRENCY=8

while [[ $# -gt 0 ]]; do
  case "$1" in
    --i-have-owner-approval) OWNER_FLAG=1 ;;
    --implementation-commit) IMPLEMENTATION_COMMIT="${2:?missing implementation commit}"; shift ;;
    --owner-receipt) OWNER_RECEIPT="${2:?missing receipt path}"; shift ;;
    --owner-receipt-sha256) OWNER_RECEIPT_SHA256="${2:?missing receipt SHA}"; shift ;;
    --packet-sha256) PACKET_SHA256="${2:?missing packet SHA}"; shift ;;
    --interpreter-sha256) INTERPRETER_SHA256="${2:?missing interpreter SHA}"; shift ;;
    --sft-content-digest-algorithm) SFT_CONTENT_DIGEST_ALGORITHM="${2:?missing SFT digest algorithm}"; shift ;;
    --sft-content-digest-sha256) SFT_CONTENT_DIGEST_SHA256="${2:?missing SFT digest SHA}"; shift ;;
    --run-root) RUN_ROOT="${2:?missing run root}"; shift ;;
    --repo-root) REPO_ROOT="${2:?missing repo root}"; shift ;;
    --data-dir) DATA_DIR="${2:?missing data dir}"; shift ;;
    --packet-path) PACKET_PATH="${2:?missing packet path}"; shift ;;
    --venv-python|--executor-module)
      echo "REFUSING: interpreter and executor overrides are forbidden" >&2; exit 3 ;;
    --sft-agent-path) SFT_AGENT_PATH="${2:?missing SFT path}"; shift ;;
    --c15-agent-path) C15_AGENT_PATH="${2:?missing C15 path}"; shift ;;
    --episode-concurrency) EPISODE_CONCURRENCY="${2:?missing concurrency}"; shift ;;
    --help|-h) usage; exit 0 ;;
    *) echo "REFUSING: unknown argument: $1" >&2; usage >&2; exit 3 ;;
  esac
  shift
done

# Refuse before Python/module import, model process, or output directory creation.
if [[ "$OWNER_FLAG" -ne 1 || "${PLAN030_S1_HARDVAL_OWNER_APPROVAL:-0}" != "1" ]]; then
  echo "REFUSING: both owner gates are required; flags/environment alone never authorize execution." >&2
  exit 3
fi
[[ "$IMPLEMENTATION_COMMIT" =~ ^[0-9a-f]{40}$ ]] || { echo "REFUSING: implementation commit must be exact full SHA" >&2; exit 3; }
require_sha256 "$OWNER_RECEIPT_SHA256" "owner receipt SHA"
require_sha256 "$PACKET_SHA256" "packet SHA"
require_sha256 "$INTERPRETER_SHA256" "fixed interpreter SHA"
require_sha256 "$SFT_CONTENT_DIGEST_SHA256" "SFT content digest"
[[ "$SFT_CONTENT_DIGEST_ALGORITHM" == "$EXPECTED_SFT_DIGEST_ALGORITHM" ]] || {
  echo "REFUSING: SFT digest algorithm is not the executor's exact content-bag algorithm." >&2; exit 3;
}
[[ -n "$RUN_ROOT" && "$RUN_ROOT" = /* ]] || { echo "REFUSING: --run-root must be an owner-supplied absolute deterministic path" >&2; exit 3; }
[[ "$EPISODE_CONCURRENCY" =~ ^[1-9][0-9]*$ ]] || { echo "REFUSING: episode concurrency must be a positive integer" >&2; exit 3; }
[[ -f "$OWNER_RECEIPT" ]] || { echo "REFUSING: owner receipt is missing" >&2; exit 3; }

DATA_DIR="${DATA_DIR:-$REPO_ROOT/$DEFAULT_DATA_DIR_SUFFIX}"
PACKET_PATH="${PACKET_PATH:-$REPO_ROOT/$DEFAULT_PACKET_SUFFIX}"
[[ -f "$PACKET_PATH" ]] || { echo "REFUSING: task packet is missing" >&2; exit 3; }
[[ "$(sha256_file "$OWNER_RECEIPT")" == "$OWNER_RECEIPT_SHA256" ]] || { echo "REFUSING: owner receipt SHA drift" >&2; exit 3; }
[[ "$(sha256_file "$PACKET_PATH")" == "$PACKET_SHA256" ]] || { echo "REFUSING: task packet SHA drift" >&2; exit 3; }
# Canonical receipt ordering puts the SFT algorithm immediately before its value.
# T2 validates the full receipt schema; this additionally binds the caller's
# explicit SFT input to that exact schema field before preflight.
grep -Fq "\"content_digest_algorithm\":\"$SFT_CONTENT_DIGEST_ALGORITHM\",\"content_digest_sha256\":\"$SFT_CONTENT_DIGEST_SHA256\"" "$OWNER_RECEIPT" || {
  echo "REFUSING: supplied SFT content digest does not bind canonical owner receipt" >&2; exit 3;
}
grep -Fq "\"fixed_interpreter_path\":\"$FIXED_INTERPRETER_PATH\",\"fixed_interpreter_sha256\":\"$INTERPRETER_SHA256\"" "$OWNER_RECEIPT" || {
  echo "REFUSING: supplied fixed interpreter SHA does not bind canonical owner receipt" >&2; exit 3;
}
[[ -x "$FIXED_INTERPRETER_PATH" ]] || { echo "REFUSING: fixed Python is not executable" >&2; exit 3; }
[[ "$(sha256_file "$FIXED_INTERPRETER_PATH")" == "$INTERPRETER_SHA256" ]] || {
  echo "REFUSING: fixed interpreter SHA drift" >&2; exit 3;
}

# A pre-existing root is resumable only when it already identifies this exact
# authorization. A non-empty root without that identity is never repurposed.
if [[ -e "$RUN_ROOT" ]]; then
  if [[ ! -d "$RUN_ROOT" ]]; then
    echo "REFUSING: run root exists but is not a directory" >&2; exit 3
  fi
  if [[ -f "$RUN_ROOT/execution_identity.json" ]]; then
    # T2 writes canonical JSON. A shell-level binding check avoids executing any
    # configurable interpreter before the resume decision; host-preflight then
    # fully revalidates this identity before a backend can load.
    RUN_ROOT_REAL="$(cd "$RUN_ROOT" && pwd -P)"
    if ! grep -Fq "\"implementation_commit\":\"$IMPLEMENTATION_COMMIT\"" "$RUN_ROOT/execution_identity.json" \
      || ! grep -Fq "\"owner_receipt_sha256\":\"$OWNER_RECEIPT_SHA256\"" "$RUN_ROOT/execution_identity.json" \
      || ! grep -Fq "\"packet_sha256\":\"$PACKET_SHA256\"" "$RUN_ROOT/execution_identity.json" \
      || ! grep -Fq "\"run_root\":\"$RUN_ROOT_REAL\"" "$RUN_ROOT/execution_identity.json"; then
      echo "REFUSING: non-empty run root has a conflicting execution identity" >&2
      exit 3
    fi
  elif [[ -n "$(find "$RUN_ROOT" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
    echo "REFUSING: non-empty run root lacks execution_identity.json; will not overwrite it" >&2
    exit 3
  fi
fi

cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT/src:$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"

# T2 host-preflight performs the clean exact checkout, frozen schedule, receipt,
# checkpoint lineage/content, simulator, Reward-v3, and idle dual-GPU gates.
# It is deliberately the first Python module invoked and imports no model backend.
"$FIXED_INTERPRETER_PATH" -m phase6.plan030_s1_hardval_eval_executor host-preflight \
  --output-dir "$RUN_ROOT" \
  --data-dir "$DATA_DIR" \
  --sft-agent-path "$SFT_AGENT_PATH" \
  --c15-agent-path "$C15_AGENT_PATH" \
  --implementation-commit "$IMPLEMENTATION_COMMIT" \
  --owner-receipt "$OWNER_RECEIPT" \
  --owner-receipt-sha256 "$OWNER_RECEIPT_SHA256" \
  --packet-path "$PACKET_PATH" \
  --packet-sha256 "$PACKET_SHA256" \
  --interpreter-sha256 "$INTERPRETER_SHA256"

IDENTITY="$RUN_ROOT/execution_identity.json"
[[ -f "$IDENTITY" ]] || { echo "REFUSING: host preflight did not write identity" >&2; exit 1; }
mkdir -p "$RUN_ROOT/logs" "$RUN_ROOT/evidence"

pid0=""
pid1=""
cleanup_workers() {
  local pid
  for pid in "$pid0" "$pid1"; do
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
      kill "$pid" 2>/dev/null || true
      wait "$pid" 2>/dev/null || true
    fi
  done
}
trap cleanup_workers EXIT INT TERM

assert_arm_released() {
  local arm="$1" agent_path="$2" arm_root="$3"
  local inventory="$RUN_ROOT/logs/${arm}_compute_after.csv"
  local inventory_sha
  # wait() below proves the recorded worker PIDs exited. Keep the targeted
  # process checks, then independently require no generic GPU compute process:
  # this catches an unlabelled simulator/vLLM child before C15 may start.
  if [[ -n "$pid0" ]] && kill -0 "$pid0" 2>/dev/null; then echo "REFUSING: shard0 PID remains live" >&2; return 1; fi
  if [[ -n "$pid1" ]] && kill -0 "$pid1" 2>/dev/null; then echo "REFUSING: shard1 PID remains live" >&2; return 1; fi
  if pgrep -f -- "$arm_root" >/dev/null 2>&1 || pgrep -f -- "$agent_path" >/dev/null 2>&1; then
    echo "REFUSING: arm=$arm server/process remains after workers exited" >&2
    return 1
  fi
  if ! nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory --format=csv,noheader >"$inventory"; then
    echo "REFUSING: cannot prove generic GPU compute inventory is empty after arm=$arm" >&2
    return 1
  fi
  if grep -q '[^[:space:]]' "$inventory"; then
    echo "REFUSING: generic GPU compute process remains after arm=$arm; next arm is forbidden" >&2
    return 1
  fi
  inventory_sha="$(sha256_file "$inventory")"
  printf '%s\n' "released arm=$arm pid0=$pid0 pid1=$pid1 compute_inventory=$inventory compute_inventory_sha256=$inventory_sha compute_processes=0" >"$RUN_ROOT/logs/${arm}_release_proof.txt"
  pid0=""; pid1=""
}

run_arm() {
  local arm="$1" agent_path="$2" arm_root="$RUN_ROOT/$1"
  mkdir -p "$arm_root/shard0" "$arm_root/shard1" "$arm_root/merged"
  echo "[plan030-s1] starting arm=$arm only after prior arm release"
  CUDA_VISIBLE_DEVICES=0 "$FIXED_INTERPRETER_PATH" -m phase6.plan030_s1_hardval_eval_executor worker \
    --arm "$arm" --agent-path "$agent_path" --output-dir "$arm_root/shard0" \
    --identity "$IDENTITY" --shard 0 --assigned-gpu 0 --data-dir "$DATA_DIR" \
    --episode-concurrency "$EPISODE_CONCURRENCY" \
    --implementation-commit "$IMPLEMENTATION_COMMIT" --owner-receipt "$OWNER_RECEIPT" \
    --owner-receipt-sha256 "$OWNER_RECEIPT_SHA256" --packet-path "$PACKET_PATH" \
    --packet-sha256 "$PACKET_SHA256" >"$RUN_ROOT/logs/${arm}_shard0.log" 2>&1 &
  pid0=$!
  CUDA_VISIBLE_DEVICES=1 "$FIXED_INTERPRETER_PATH" -m phase6.plan030_s1_hardval_eval_executor worker \
    --arm "$arm" --agent-path "$agent_path" --output-dir "$arm_root/shard1" \
    --identity "$IDENTITY" --shard 1 --assigned-gpu 1 --data-dir "$DATA_DIR" \
    --episode-concurrency "$EPISODE_CONCURRENCY" \
    --implementation-commit "$IMPLEMENTATION_COMMIT" --owner-receipt "$OWNER_RECEIPT" \
    --owner-receipt-sha256 "$OWNER_RECEIPT_SHA256" --packet-path "$PACKET_PATH" \
    --packet-sha256 "$PACKET_SHA256" >"$RUN_ROOT/logs/${arm}_shard1.log" 2>&1 &
  pid1=$!
  printf '%s\n' "$pid0" >"$RUN_ROOT/logs/${arm}_shard0.pid"
  printf '%s\n' "$pid1" >"$RUN_ROOT/logs/${arm}_shard1.pid"

  set +e
  wait "$pid0"; local rc0=$?
  wait "$pid1"; local rc1=$?
  set -e
  if [[ "$rc0" -ne 0 || "$rc1" -ne 0 ]]; then
    echo "FAIL: arm=$arm worker failure (shard0=$rc0 shard1=$rc1); next arm is forbidden" >&2
    exit 1
  fi
  "$FIXED_INTERPRETER_PATH" -m phase6.plan030_s1_hardval_eval_executor merge-pairs \
    --arm "$arm" --shard0 "$arm_root/shard0" --shard1 "$arm_root/shard1" \
    --merged-dir "$arm_root/merged" --identity "$IDENTITY" --data-dir "$DATA_DIR"
  assert_arm_released "$arm" "$agent_path" "$arm_root"
}

# This order is intentional: C15 cannot start before SFT's merge and release proof.
run_arm sft "$SFT_AGENT_PATH"
run_arm c15 "$C15_AGENT_PATH"

REPORT="$RUN_ROOT/evidence/hardval_sft_vs_c15_report.json"
"$FIXED_INTERPRETER_PATH" -m phase6.plan030_s1_hardval_eval_report \
  --sft-detail "$RUN_ROOT/sft/merged/detail.jsonl" \
  --c15-detail "$RUN_ROOT/c15/merged/detail.jsonl" \
  --identity "$IDENTITY" --data-dir "$DATA_DIR" --output "$REPORT" --k 8

# Canonical completion evidence is written only after the strict CPU report.
"$FIXED_INTERPRETER_PATH" -m phase6.plan030_s1_hardval_eval_report \
  --write-completion-manifest --run-root "$RUN_ROOT" --identity "$IDENTITY" \
  --report "$REPORT" --owner-receipt "$OWNER_RECEIPT" --packet-path "$PACKET_PATH"

trap - EXIT INT TERM
echo "[plan030-s1] COMPLETE: CPU report written; training_started=false; hard stop reached."
