#!/usr/bin/env bash
set -euo pipefail
export REPO=/root/agentic-gov
export ART_SRC=/root/autodl-tmp/src/OpenPipe-ART-main
export PYTHON_BIN=/root/autodl-tmp/src/OpenPipe-ART-main/.venv/bin/python
export PYTHONPATH="$REPO/src:$REPO:${PYTHONPATH:-}"
export PATH=/root/autodl-tmp/src/OpenPipe-ART-main/vllm_runtime/.venv/bin:$PATH

RUN_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"

# Secrets for adjudicator / wandb — process env only
set -a
# shellcheck disable=SC1091
source "$REPO/.env"
set +a

set -a
# shellcheck disable=SC1091
source "$RUN_DIR/packet_overrides.env"
set +a

export AGENT_VLLM_EXTRA_ENGINE_ARGS_JSON='{"gpu_memory_utilization":0.70}'
unset PHASE6_A4_RESIDUAL_ACCOUNTING 2>/dev/null || true

"$PYTHON_BIN" - <<'PY'
import json, os, sys
req = {
  "LEARNABILITY_POOL_ENABLED": "1",
  "LEARNABILITY_V2_ROUTE_PATH": "/root/agentic-gov/phase6/artifacts/learnability_v2/learnability_v2_route.jsonl",
  "LEARNABILITY_V2_T7_TASK_PATH": "/root/agentic-gov/phase6/data/hard_instances_v1/hard_tasks_v1.jsonl",
  "LEARNABILITY_V2_T7_MANIFEST_PATH": "/root/autodl-tmp/agentic-gov-runs/s3_t7_hard_probe_20260715_143403/classification/training_manifest.jsonl",
  "LEARNABILITY_REQUIRE_FULL_COVERAGE": "1",
  "LEARNABILITY_ALLOW_LEGACY_FALLBACK": "0",
  "LEARNABILITY_LEARNABLE_FRACTION": "0.8",
  "LEARNABILITY_EASY_CANARY_FRACTION": "0.1",
  "LEARNABILITY_CURRICULUM_BRIDGE_FRACTION": "0.1",
  "TRAIN_STEPS": "50",
  "GROUPS_PER_STEP": "8",
  "GROUP_SIZE_K": "8",
  "MAX_TRAIN_TASKS": "858",
  "MAX_TURNS": "15",
  "ART_ROLLOUT_WEIGHTS_MODE": "merged",
  "PHASE6_GRAD_GUARD_ENABLED": "1",
  "PHASE6_LOSS_NORM_FLOOR": "1",
  "PHASE6_LOSS_NORM_N": "2560",
  "PHASE6_F2_DESAT_SURFACE": "1",
  "KL_PENALTY_COEF": "0.08",
  "SEED": "20260609",
  "VAL_INTERVAL_STEPS": "0",
  "SIM_MAX_MODEL_LEN": "8192",
}
missing=[]
for k,v in req.items():
    got=os.environ.get(k)
    if got != v:
        missing.append((k, got, v))
audit=os.environ.get("LEARNABILITY_SELECTION_AUDIT_PATH","")
if not audit.endswith("selection_audit.jsonl"):
    missing.append(("LEARNABILITY_SELECTION_AUDIT_PATH", audit, "*selection_audit.jsonl"))
# Fresh ART model name must include this run (not T4-R2)
model=os.environ.get("ART_MODEL_NAME","")
run=os.environ.get("RUN_NAME","")
if not run.startswith("s4_t8_b2_") or run not in model:
    missing.append(("ART_MODEL_NAME", model, f"agent-grpo-{run}"))
if "t4r2" in model.lower() or "s3r2_t4r2" in model:
    missing.append(("ART_MODEL_NAME_FORBIDDEN_T4R2", model, "fresh s4_t8_b2 model"))
merged=os.environ.get("MERGED_AGENT","")
if "merged_4b_ckpt720" not in merged:
    missing.append(("MERGED_AGENT", merged, "SFT merged_4b_ckpt720"))
j=json.loads(os.environ["AGENT_VLLM_EXTRA_ENGINE_ARGS_JSON"])
assert isinstance(j, dict) and j.get("gpu_memory_utilization")==0.70
if not os.environ.get("OPENAI_API_KEY"):
    missing.append(("OPENAI_API_KEY", None, "set"))
if missing:
    print("ENV_MISMATCH", missing)
    sys.exit(2)
print("packet_env_ok t8b2 f1+f2+a3 learnability_v2 train_steps=50 sft_cold_start")
print("RUN_DIR=", os.environ["RUN_DIR"])
print("RUN_NAME=", os.environ["RUN_NAME"])
print("ART_MODEL_NAME=", os.environ["ART_MODEL_NAME"])
print("MERGED_AGENT=", os.environ["MERGED_AGENT"])
print("TRAIN_STEPS=", os.environ["TRAIN_STEPS"])
print("PHASE6_LOSS_NORM_N=", os.environ["PHASE6_LOSS_NORM_N"])
print("PHASE6_F2_DESAT_SURFACE=", os.environ["PHASE6_F2_DESAT_SURFACE"])
print("LEARNABILITY_V2_ROUTE_PATH=", os.environ["LEARNABILITY_V2_ROUTE_PATH"])
print("LEARNABILITY_SELECTION_AUDIT_PATH=", os.environ["LEARNABILITY_SELECTION_AUDIT_PATH"])
print("json_ok", j)
PY

mkdir -p "$RUN_DIR/logs" "$RUN_DIR/tmp" "$RUN_DIR/wandb" "$RUN_DIR/triton_cache" "$RUN_DIR/.art"

{
  echo "# packet_overrides re-asserted at launch $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  env | grep -E '^(LEARNABILITY_|VARIANCE_AWARE_SAMPLING|ART_ROLLOUT|TRAIN_STEPS|GROUPS_PER_STEP|GROUP_SIZE_K|MAX_TRAIN_TASKS|MAX_TURNS|SIM_MAX_MODEL_LEN|KL_PENALTY|PHASE6_|SEED|MERGED_AGENT|STREAM1|AGENT_TEMP|AGENT_TOP_P|AGENT_MAX_|VAL_INTERVAL|LR|RUN_NAME|RUN_DIR|ART_DIR|ART_MODEL|ART_PROJECT)=' | sort
} > "$RUN_DIR/packet_env_at_launch.txt"

grep -E '^(LEARNABILITY_|VARIANCE_AWARE|ART_ROLLOUT|TRAIN_STEPS|GROUPS|GROUP_SIZE|MAX_TRAIN|MAX_TURNS|SIM_MAX|KL_|PHASE6_|SEED|MERGED|STREAM1|AGENT_|VAL_|LR|RUN_|ART_)' "$RUN_DIR/packet_env_at_launch.txt" > "$RUN_DIR/launch_command.env" || true

date -u +%Y-%m-%dT%H:%M:%SZ > "$RUN_DIR/logs/launch_start.txt"
echo "$$" > "$RUN_DIR/logs/launcher.pid"

set -a
# shellcheck disable=SC1091
source "$RUN_DIR/packet_overrides.env"
set +a
export AGENT_VLLM_EXTRA_ENGINE_ARGS_JSON='{"gpu_memory_utilization":0.70}'
unset PHASE6_A4_RESIDUAL_ACCOUNTING 2>/dev/null || true

# Critical: re-export VAL_INTERVAL_STEPS=0 after launch script defaults
# launch_phase6_strict_4b_tier0 defaults VAL=10; packet requires 0.
# packet_overrides is sourced again; TRAIN_STEPS etc. already set.
# Also force after sourcing launch defaults by wrapping:
export VAL_INTERVAL_STEPS=0
export TRAIN_STEPS=50
export PHASE6_FUSE_CALIBRATION_ENABLED=1

exec bash /root/agentic-gov/scripts/launch_phase6_strict_4b_tier0.sh
