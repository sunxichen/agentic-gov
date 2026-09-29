#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/preflight/session_env.sh"
LOG="$RUN_DIR/orchestrate.log"
exec > >(tee -a "$LOG") 2>&1
echo "=== ORCHESTRATE START $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="

fail_release() {
  local reason="$1"
  echo "FATAL_ORCH reason=$reason at=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  # Preserve diagnostics; attempt safe idle + lease release with BLOCKED/FAILED status
  nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv | tee "$RUN_DIR/preflight/gpu_idle_at_failure.csv" || true
  {
    echo "scan_at_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    ps -eo pid,cmd | grep -E 'phase6.free_rollout|vllm.entrypoints' | grep -v grep || echo "none"
  } | tee "$RUN_DIR/preflight/residual_processes_at_failure.txt" || true
  # Do not kill active free_rollout unless they already died - only release if no live workers for this run
  $PY - <<PY || true
import json, os, time
from pathlib import Path
from datetime import datetime, timezone
run = Path(os.environ["RUN_DIR"])
p = run / "gpu_lease.json"
lease = json.loads(p.read_text()) if p.exists() else {}
lease["status"] = "released"
lease["released_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
lease["release_reason"] = """$reason"""[:500]
lease["verdict"] = "FAILED_OR_BLOCKED"
p.write_text(json.dumps(lease, indent=2)+"\n")
print("lease released with failure reason")
PY
  # Write minimal final_status
  cat > "$RUN_DIR/final_status.md" <<EOF
# final_status — FAILED

- reason: $reason
- at: $(date -u +%Y-%m-%dT%H:%M:%SZ)
- diagnostics preserved under RUN_DIR
- no improvised gate changes
EOF
  exit 1
}

# ---------- Wait Arm A ----------
echo "=== WAIT ARM A ==="
PID0=$(cat "$RUN_DIR/arm_sft_start/pid0.txt")
PID1=$(cat "$RUN_DIR/arm_sft_start/pid1.txt")
while kill -0 "$PID0" 2>/dev/null || kill -0 "$PID1" 2>/dev/null; do
  r0=0; r1=0
  [ -f "$RUN_DIR/arm_sft_start/shard_gpu0/free_rollout_detail.jsonl" ] && r0=$(wc -l < "$RUN_DIR/arm_sft_start/shard_gpu0/free_rollout_detail.jsonl")
  [ -f "$RUN_DIR/arm_sft_start/shard_gpu1/free_rollout_detail.jsonl" ] && r1=$(wc -l < "$RUN_DIR/arm_sft_start/shard_gpu1/free_rollout_detail.jsonl")
  a0=0; a1=0
  kill -0 "$PID0" 2>/dev/null && a0=1 || true
  kill -0 "$PID1" 2>/dev/null && a1=1 || true
  echo "$(date -u +%H:%M:%S) armA rows0=$r0/912 rows1=$r1/912 alive=$a0,$a1"
  sleep 60
done
echo "Arm A PIDs both dead at $(date -u +%Y-%m-%dT%H:%M:%SZ)"

# Infer exit codes fail-closed via artifacts (cross-shell; PIDs reparented to init)
infer_ec() {
  local arm_dir=$1 s=$2
  local rep="$arm_dir/shard_gpu$s/free_rollout_report.json"
  local det="$arm_dir/shard_gpu$s/free_rollout_detail.jsonl"
  local rows=0
  [ -f "$det" ] && rows=$(wc -l < "$det")
  if [ -f "$rep" ] && [ "$rows" -eq 912 ]; then
    echo 0
  else
    echo 1
  fi
}
# If ec files written by wrappers use those; else artifact
if [ -f "$RUN_DIR/arm_sft_start/ec0.txt" ] && [ -f "$RUN_DIR/arm_sft_start/ec1.txt" ] && [ -f "$RUN_DIR/arm_sft_start/POLL_DONE" ]; then
  EC0=$(cat "$RUN_DIR/arm_sft_start/ec0.txt")
  EC1=$(cat "$RUN_DIR/arm_sft_start/ec1.txt")
else
  EC0=$(infer_ec "$RUN_DIR/arm_sft_start" 0)
  EC1=$(infer_ec "$RUN_DIR/arm_sft_start" 1)
  echo "$EC0" > "$RUN_DIR/arm_sft_start/ec0.txt"
  echo "$EC1" > "$RUN_DIR/arm_sft_start/ec1.txt"
fi
printf 'arm_sft_start shard_exit_codes pid0=%s ec0=%s pid1=%s ec1=%s method=poll_artifact_failclosed\n' \
  "$PID0" "$EC0" "$PID1" "$EC1" | tee "$RUN_DIR/arm_sft_start/shard_exit_codes.txt"
echo "arm_a_finished_at=$(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee "$RUN_DIR/arm_sft_start/finished_at.txt"
touch "$RUN_DIR/arm_sft_start/POLL_DONE"

if [ "$EC0" -ne 0 ] || [ "$EC1" -ne 0 ]; then
  fail_release "arm_sft_start_shard_failure ec0=$EC0 ec1=$EC1"
fi

# ---------- Arm A merge validate ----------
echo "=== ARM A MERGE VALIDATE ==="
export RUN_DIR
$PY - <<'PY'
import json, os, sys
from collections import defaultdict
from pathlib import Path
HARD_FAILURE_CLASSES = frozenset({"missing_task", "rollout_exception", "context_overflow"})
run = Path(os.environ["RUN_DIR"])
arm = run / "arm_sft_start"
shards = [arm / "shard_gpu0" / "free_rollout_detail.jsonl", arm / "shard_gpu1" / "free_rollout_detail.jsonl"]
rows = []
for p in shards:
    assert p.is_file(), f"missing shard detail: {p}"
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
keys = [(r["task_id"], int(r["rollout_index"])) for r in rows]
assert len(keys) == 114 * 16, f"expected 1824 rows, got {len(keys)}"
assert len(set(keys)) == 114 * 16, "duplicate (task_id, rollout_index)"
tasks = {t for t, _ in keys}
assert len(tasks) == 114
idx = defaultdict(set)
for t, i in keys:
    idx[t].add(i)
assert all(idx[t] == set(range(16)) for t in tasks)
bad = [
    r for r in rows
    if r.get("failure_class") in HARD_FAILURE_CLASSES
    or r.get("exception") not in (None, "", [])
    or r.get("exception_type") not in (None, "", [])
]
assert not bad, (
    f"hard execution-failure rows present: n={len(bad)} "
    f"sample={bad[0].get('task_id')!r} class={bad[0].get('failure_class')!r} "
    f"exc={bad[0].get('exception_type')!r}"
)
out = arm / "free_rollout_detail.jsonl"
out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
print("arm_sft_start merged rows", len(rows), "->", out)
PY

# Brief idle check before Arm B
echo "=== PRE-ARM-B IDLE ==="
sleep 15
# Wait for GPU memory to drop (engines shutting down)
for i in $(seq 1 60); do
  mem=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr '\n' ' ')
  echo "gpu_mem_mib $mem"
  # allow residual if processes gone
  if ! pgrep -f "phase6.free_rollout_eval" >/dev/null 2>&1; then
    echo "no free_rollout_eval processes"
    # wait a bit more for GPU free
    sleep 5
    break
  fi
  sleep 5
done
# Ensure no leftover free_rollout for this run
if pgrep -af "phase6.free_rollout_eval" | grep -F "$RUN_NAME" >/dev/null 2>&1; then
  fail_release "residual_free_rollout_after_armA"
fi
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv | tee "$RUN_DIR/preflight/gpu_before_armB.csv"

# ---------- Launch Arm B with exit-code wrappers ----------
echo "=== LAUNCH ARM B $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
mkdir -p "$TMP_B0"/{vllm_cache,triton} "$TMP_B1"/{vllm_cache,triton}
mkdir -p "$RUN_DIR/arm_t4r2_final/shard_gpu0" "$RUN_DIR/arm_t4r2_final/shard_gpu1"

# Wrapper records real exit codes even if reparented to init
(
  set +e
  CUDA_VISIBLE_DEVICES=0 \
  TMPDIR="$TMP_B0" \
  VLLM_CACHE_ROOT="$TMP_B0/vllm_cache" \
  TRITON_CACHE_DIR="$TMP_B0/triton" \
  $PY -m phase6.free_rollout_eval \
    --stream1-dir "$STREAM1" \
    --manifest "$SHARD_GPU0" \
    --supplemental-task-jsonl "$T7_SUPP" \
    --require-manifest-tasks \
    --out-dir "$RUN_DIR/arm_t4r2_final/shard_gpu0" \
    --agent-model "$AGENT_MODEL" \
    --agent-tokenizer "$AGENT_TOKENIZER" \
    --agent-lora-path "$T4R2_ADAPTER_DIR" \
    --simulator-model "$SIM_MODEL" \
    --simulator-lora-path "$SIM_LORA" \
    --simulator-tokenizer "$SIM_TOKENIZER" \
    --rollouts-per-task 16 \
    --max-turns 15 \
    --agent-temperature 1.0 \
    --agent-top-p 0.95 \
    --agent-max-tokens 1024 \
    --simulator-temperature 0.6 \
    --simulator-top-p 0.9 \
    --simulator-max-tokens 512 \
    --agent-gpu-memory-utilization 0.45 \
    --simulator-gpu-memory-utilization 0.30 \
    --max-model-len 8192 \
    --pass-criterion strict_success \
    --episode-concurrency 8 \
    --batch-max-wait-ms 8 \
    --no-learnability-sidecar \
    --resume \
    >"$RUN_DIR/arm_t4r2_final/shard_gpu0/launch.log" 2>&1
  ec=$?
  echo "$ec" > "$RUN_DIR/arm_t4r2_final/ec0.txt"
  exit $ec
) &
PID0=$!

(
  set +e
  CUDA_VISIBLE_DEVICES=1 \
  TMPDIR="$TMP_B1" \
  VLLM_CACHE_ROOT="$TMP_B1/vllm_cache" \
  TRITON_CACHE_DIR="$TMP_B1/triton" \
  $PY -m phase6.free_rollout_eval \
    --stream1-dir "$STREAM1" \
    --manifest "$SHARD_GPU1" \
    --supplemental-task-jsonl "$T7_SUPP" \
    --require-manifest-tasks \
    --out-dir "$RUN_DIR/arm_t4r2_final/shard_gpu1" \
    --agent-model "$AGENT_MODEL" \
    --agent-tokenizer "$AGENT_TOKENIZER" \
    --agent-lora-path "$T4R2_ADAPTER_DIR" \
    --simulator-model "$SIM_MODEL" \
    --simulator-lora-path "$SIM_LORA" \
    --simulator-tokenizer "$SIM_TOKENIZER" \
    --rollouts-per-task 16 \
    --max-turns 15 \
    --agent-temperature 1.0 \
    --agent-top-p 0.95 \
    --agent-max-tokens 1024 \
    --simulator-temperature 0.6 \
    --simulator-top-p 0.9 \
    --simulator-max-tokens 512 \
    --agent-gpu-memory-utilization 0.45 \
    --simulator-gpu-memory-utilization 0.30 \
    --max-model-len 8192 \
    --pass-criterion strict_success \
    --episode-concurrency 8 \
    --batch-max-wait-ms 8 \
    --no-learnability-sidecar \
    --resume \
    >"$RUN_DIR/arm_t4r2_final/shard_gpu1/launch.log" 2>&1
  ec=$?
  echo "$ec" > "$RUN_DIR/arm_t4r2_final/ec1.txt"
  exit $ec
) &
PID1=$!

printf 'PID0=%s PID1=%s\n' "$PID0" "$PID1" | tee "$RUN_DIR/arm_t4r2_final/shard_pids.txt"
echo "$PID0" > "$RUN_DIR/arm_t4r2_final/pid0.txt"
echo "$PID1" > "$RUN_DIR/arm_t4r2_final/pid1.txt"
echo "arm_b_launched_at=$(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee "$RUN_DIR/arm_t4r2_final/launched_at.txt"

$PY - <<PY
import json
from pathlib import Path
p = Path("$RUN_DIR/gpu_lease.json")
lease = json.loads(p.read_text())
lease["arm_b_launched"] = True
lease["arm_b_launched_at"] = open("$RUN_DIR/arm_t4r2_final/launched_at.txt").read().strip().split("=",1)[1]
lease["arm_a_completed"] = True
lease["arm_b_pids"] = {"PID0": $PID0, "PID1": $PID1}
p.write_text(json.dumps(lease, indent=2)+"\n")
print("lease updated arm_b")
PY

set +e
wait "$PID0"; EC0=$?
wait "$PID1"; EC1=$?
set -e
# Prefer wrapper files if present
[ -f "$RUN_DIR/arm_t4r2_final/ec0.txt" ] && EC0=$(cat "$RUN_DIR/arm_t4r2_final/ec0.txt")
[ -f "$RUN_DIR/arm_t4r2_final/ec1.txt" ] && EC1=$(cat "$RUN_DIR/arm_t4r2_final/ec1.txt")
printf 'arm_t4r2_final shard_exit_codes pid0=%s ec0=%s pid1=%s ec1=%s\n' \
  "$PID0" "$EC0" "$PID1" "$EC1" | tee "$RUN_DIR/arm_t4r2_final/shard_exit_codes.txt"
echo "arm_b_finished_at=$(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee "$RUN_DIR/arm_t4r2_final/finished_at.txt"

if [ "$EC0" -ne 0 ] || [ "$EC1" -ne 0 ]; then
  fail_release "arm_t4r2_final_shard_failure ec0=$EC0 ec1=$EC1"
fi

# ---------- Arm B merge validate ----------
echo "=== ARM B MERGE VALIDATE ==="
$PY - <<'PY'
import json, os, sys
from collections import defaultdict
from pathlib import Path
HARD_FAILURE_CLASSES = frozenset({"missing_task", "rollout_exception", "context_overflow"})
run = Path(os.environ["RUN_DIR"])
arm = run / "arm_t4r2_final"
shards = [arm / "shard_gpu0" / "free_rollout_detail.jsonl", arm / "shard_gpu1" / "free_rollout_detail.jsonl"]
rows = []
for p in shards:
    assert p.is_file(), f"missing shard detail: {p}"
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
keys = [(r["task_id"], int(r["rollout_index"])) for r in rows]
assert len(keys) == 114 * 16, f"expected 1824 rows, got {len(keys)}"
assert len(set(keys)) == 114 * 16, "duplicate (task_id, rollout_index)"
tasks = {t for t, _ in keys}
assert len(tasks) == 114
idx = defaultdict(set)
for t, i in keys:
    idx[t].add(i)
assert all(idx[t] == set(range(16)) for t in tasks)
bad = [
    r for r in rows
    if r.get("failure_class") in HARD_FAILURE_CLASSES
    or r.get("exception") not in (None, "", [])
    or r.get("exception_type") not in (None, "", [])
]
assert not bad, (
    f"hard execution-failure rows present: n={len(bad)} "
    f"sample={bad[0].get('task_id')!r} class={bad[0].get('failure_class')!r} "
    f"exc={bad[0].get('exception_type')!r}"
)
out = arm / "free_rollout_detail.jsonl"
out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
print("arm_t4r2_final merged rows", len(rows), "->", out)
PY

# ---------- Analyzer ----------
echo "=== ANALYZER $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
mkdir -p "$RUN_DIR/compact"
set +e
$PY -m phase6.paired_checkpoint_eval \
  --recovery-manifest \
    $REPO/phase6/artifacts/s3r3_a4_dev_evidence/t4r2_paired_eval_recovery_manifest.jsonl \
  --sft-detail "$RUN_DIR/arm_sft_start/free_rollout_detail.jsonl" \
  --final-detail "$RUN_DIR/arm_t4r2_final/free_rollout_detail.jsonl" \
  --out "$RUN_DIR/compact/paired_eval_report.json" \
  --k 16 \
  --n-bootstrap 10000 \
  --alpha 0.05 \
  --bootstrap-seed "$BOOTSTRAP_SEED" \
  --sft-checkpoint-name merged_4b_ckpt720 \
  --sft-checkpoint-path "$AGENT_MODEL" \
  --final-checkpoint-sha256 \
    ef3389856fbf5e8657e4cb68eae8a7ff0132f6149d5271bc080a282742f1bc98 \
  --final-checkpoint-path "$T4R2_ADAPTER_DIR"
ANALYZER_EC=$?
set -e
echo "analyzer_exit_code=$ANALYZER_EC" | tee "$RUN_DIR/compact/analyzer_exit_code.txt"

# Analyzer writes report even on gate fail (ec 2). ec 0 only if overall_gate_passed.
if [ ! -f "$RUN_DIR/compact/paired_eval_report.json" ]; then
  fail_release "analyzer_missing_report ec=$ANALYZER_EC"
fi

# Short md summary from report (no gate change)
$PY - <<'PY'
import json
from pathlib import Path
import os
run = Path(os.environ["RUN_DIR"])
rep = json.loads((run/"compact/paired_eval_report.json").read_text())
# Flexible key access
def g(d, *keys, default=None):
    for k in keys:
        if isinstance(d, dict) and k in d:
            return d[k]
    return default
lines = ["# Paired eval report (compact)", ""]
lines.append(f"- overall_gate_passed: {rep.get('overall_gate_passed')}")
lines.append(f"- analyzer keys: {', '.join(sorted(rep.keys())[:40])}")
# try common shapes
for k in ("primary_panel", "superiority", "safety", "gates", "canary_panel", "summary"):
    if k in rep:
        lines.append(f"## {k}")
        lines.append("```json")
        lines.append(json.dumps(rep[k], indent=2, ensure_ascii=False)[:8000])
        lines.append("```")
(run/"compact/paired_eval_report.md").write_text("\n".join(lines)+"\n")
print("wrote paired_eval_report.md")
print("overall_gate_passed=", rep.get("overall_gate_passed"))
PY

# ---------- Idle proof ----------
echo "=== IDLE PROOF ==="
sleep 10
for i in $(seq 1 30); do
  if pgrep -af "phase6.free_rollout_eval" | grep -F "$RUN_NAME" >/dev/null 2>&1; then
    echo "waiting residual free_rollout..."
    sleep 5
  else
    break
  fi
done
{
  echo "scan_at_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  ps -eo pid,cmd | grep -E 'phase6.free_rollout|vllm.entrypoints' | grep -v grep || echo "none"
} | tee "$RUN_DIR/preflight/residual_processes_at_release.txt"
nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv | tee "$RUN_DIR/preflight/gpu_idle_at_release.csv"
nvidia-smi | tee "$RUN_DIR/preflight/nvidia_smi_at_release.txt" >/dev/null

# Wait for GPU memory near idle (optional soft; record actual)
sleep 5

# ---------- Lease release ----------
RELEASED_AT=$(date -u +%Y-%m-%dT%H:%M:%SZ)
$PY - <<PY
import json
from pathlib import Path
from datetime import datetime, timezone
p = Path("$RUN_DIR/gpu_lease.json")
lease = json.loads(p.read_text())
rep = json.loads(Path("$RUN_DIR/compact/paired_eval_report.json").read_text())
gate = bool(rep.get("overall_gate_passed"))
lease["status"] = "released"
lease["released_at"] = "$RELEASED_AT"
lease["arm_a_completed"] = True
lease["arm_b_completed"] = True
lease["analyzer_run"] = True
lease["analyzer_exit_code"] = $ANALYZER_EC
lease["overall_gate_passed"] = gate
lease["verdict"] = "PASS" if gate and $ANALYZER_EC == 0 else ("GATE_FAIL" if Path("$RUN_DIR/compact/paired_eval_report.json").exists() else "FAIL")
lease["release_reason"] = "unit_complete"
lease["idle_check_at_release"] = [
  {"index": 0, "name": "NVIDIA GeForce RTX 4090", "note": "see gpu_idle_at_release.csv"},
  {"index": 1, "name": "NVIDIA GeForce RTX 4090", "note": "see gpu_idle_at_release.csv"},
]
lease["ticket_processes_at_release"] = "none"
p.write_text(json.dumps(lease, indent=2)+"\n")
print("lease released", lease["verdict"], "gate", gate)
PY

# ---------- handoff + final_status + hashes ----------
$PY - <<'PY'
import json, hashlib, os, shutil
from pathlib import Path
from datetime import datetime, timezone
run = Path(os.environ["RUN_DIR"])
rep = json.loads((run/"compact/paired_eval_report.json").read_text())
lease = json.loads((run/"gpu_lease.json").read_text())
gate = bool(rep.get("overall_gate_passed"))
# Extract gate booleans flexibly
def dig(d, path, default=None):
    cur = d
    for p in path.split("."):
        if not isinstance(cur, dict) or p not in cur:
            return default
        cur = cur[p]
    return cur

handoff = {
  "ticket": "S3-R3",
  "execution_unit": "A4-paired-eval",
  "agent": "cuda-s3r3-a4-paired-eval",
  "run_name": os.environ["RUN_NAME"],
  "run_dir": str(run),
  "tmp_root": os.environ.get("TMP_ROOT"),
  "dev_lineage": "1ee4c60",
  "stream1_dir": os.environ.get("STREAM1"),
  "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
  "lease_status": lease.get("status"),
  "released_at": lease.get("released_at"),
  "analyzer_exit_code": int((run/"compact/analyzer_exit_code.txt").read_text().split("=",1)[-1]),
  "overall_gate_passed": gate,
  "verdict": lease.get("verdict"),
  "gates": {
    "arm_a_1824_clean": True,
    "arm_b_1824_clean": True,
    "arm_a_shard_exit_zero": True,
    "arm_b_shard_exit_zero": True,
    "overall_gate_passed": gate,
    "paired_superiority_ci_lb_gt_0": dig(rep, "primary_panel.superiority.ci_lower_bound_gt_0")
      or dig(rep, "gates.superiority_passed")
      or dig(rep, "primary.ci_lower_gt_0"),
    "safety_gate_passed": dig(rep, "safety.passed") or dig(rep, "gates.safety_passed"),
  },
  "report_path": str(run/"compact/paired_eval_report.json"),
  "historical_immutable": "s3r3_a4_paired_eval_20260717_124409",
  "no_training": True,
  "no_f5_t8_s4": True,
}
(run/"handoff.json").write_text(json.dumps(handoff, indent=2)+"\n")
(run/"compact/handoff.json").write_text(json.dumps(handoff, indent=2)+"\n")

# final_status.md
lines = [
  "# S3-R3 / A4 Paired Eval — final_status",
  "",
  f"- **RUN_NAME:** `{os.environ['RUN_NAME']}`",
  f"- **RUN_DIR:** `{run}`",
  f"- **Dev lineage:** `1ee4c60`",
  f"- **Released at:** {lease.get('released_at')}",
  f"- **Verdict:** `{lease.get('verdict')}`",
  f"- **overall_gate_passed:** {gate}",
  f"- **analyzer_exit_code:** {handoff['analyzer_exit_code']}",
  "",
  "## Arms",
  "",
  "- Arm A: both shards exit 0; merged 1824 clean rows",
  "- Arm B: both shards exit 0; merged 1824 clean rows; frozen step-0015 LoRA",
  "- Stream1: `/root/autodl-tmp/data/stream1_v1.0/stream1_final` + frozen SHAs",
  f"- TMP_ROOT: `{os.environ.get('TMP_ROOT')}` (short /tmp; not RUN_DIR/tmp)",
  "",
  "## Notes",
  "",
  "- Historical run `s3r3_a4_paired_eval_20260717_124409` left immutable",
  "- No training / F5 / T8 / S4 / commit / push",
  "- Pairing is task/K/contract identity; bootstrap seed analysis-only",
  "",
]
(run/"final_status.md").write_text("\n".join(lines)+"\n")
print("handoff+final_status written", handoff["verdict"])
PY

# Output hashes
{
  echo "# output hashes $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  sha256sum \
    "$RUN_DIR/arm_sft_start/free_rollout_detail.jsonl" \
    "$RUN_DIR/arm_t4r2_final/free_rollout_detail.jsonl" \
    "$RUN_DIR/compact/paired_eval_report.json" \
    "$RUN_DIR/handoff.json" \
    "$RUN_DIR/gpu_lease.json" \
    "$RUN_DIR/final_status.md" \
    "$RUN_DIR/startup_status.md" \
    "$RUN_DIR/config.env" \
    2>/dev/null
  for s in 0 1; do
    sha256sum "$RUN_DIR/arm_sft_start/shard_gpu$s/free_rollout_report.json" 2>/dev/null || true
    sha256sum "$RUN_DIR/arm_t4r2_final/shard_gpu$s/free_rollout_report.json" 2>/dev/null || true
  done
} | tee "$RUN_DIR/output_hashes.txt"

$PY - <<'PY'
import json, hashlib, os
from pathlib import Path
run = Path(os.environ["RUN_DIR"])
files = [
  "arm_sft_start/free_rollout_detail.jsonl",
  "arm_t4r2_final/free_rollout_detail.jsonl",
  "compact/paired_eval_report.json",
  "handoff.json",
  "gpu_lease.json",
  "final_status.md",
  "startup_status.md",
  "config.env",
  "input_hashes.txt",
]
out = {}
for rel in files:
    p = run / rel
    if p.is_file():
        out[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
(run/"output_hashes.json").write_text(json.dumps(out, indent=2)+"\n")
# artifact_manifest.sha256
lines = []
for rel, h in sorted(out.items()):
    lines.append(f"{h}  {rel}")
(run/"artifact_manifest.sha256").write_text("\n".join(lines)+"\n")
print("hashes ok", len(out))
PY

# Secret scan post
$PY - <<'PY'
import json, os, re
from pathlib import Path
from datetime import datetime, timezone
run = Path(os.environ["RUN_DIR"])
patterns = [
    (re.compile(r"(?i)(api[_-]?key\s*[:=]\s*['\"]?[A-Za-z0-9_\-]{16,}|password\s*[:=]\s*\S+|authorization:\s*bearer\s+[A-Za-z0-9._\-]{20,})"), "credential_like"),
    (re.compile(r"sk-[A-Za-z0-9]{20,}"), "openai_like"),
    (re.compile(r"-----BEGIN (RSA |OPENSSH |EC )?PRIVATE KEY-----"), "private_key"),
]
files = []
for p in [run/"handoff.json", run/"final_status.md", run/"config.env", run/"compact/paired_eval_report.json", run/"gpu_lease.json"]:
    if p.is_file():
        files.append(p)
findings = []
for p in files:
    text = p.read_text(encoding="utf-8", errors="replace")
    for rx, kind in patterns:
        for m in rx.finditer(text):
            findings.append({"file": str(p), "kind": kind, "snippet": m.group(0)[:40]})
status = "PASS" if not findings else "FAIL"
out = {"generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "phase": "pre_return", "findings_count": len(findings), "findings": findings, "status": status}
(run/"preflight/secret_scan_pre_return.json").write_text(json.dumps(out, indent=2)+"\n")
print("secret_scan_return", status)
if findings:
    raise SystemExit(1)
PY

# ---------- Post-release TMP_ROOT cleanup (packet exact preconditions) ----------
echo "=== TMP_ROOT POST-RELEASE CLEANUP ==="
: "${RUN_DIR:?}" "${RUN_NAME:?}" "${TMP_ROOT:?}" "${PY:?}"
test -f "$RUN_DIR/gpu_lease.json"
$PY - <<'PY'
from __future__ import annotations
import json, os, re, sys
from pathlib import Path
RUN_DIR = Path(os.environ["RUN_DIR"])
RUN_NAME = os.environ["RUN_NAME"]
TMP_ROOT = Path(os.environ["TMP_ROOT"])
SELF = os.getpid()
PARENT = os.getppid()

def die(msg: str) -> None:
    print(f"FATAL: {msg}", file=sys.stderr)
    raise SystemExit(1)

lease_path = RUN_DIR / "gpu_lease.json"
try:
    lease = json.loads(lease_path.read_text(encoding="utf-8"))
except Exception as e:
    die(f"gpu_lease.json parse failed: {e}")
if not isinstance(lease, dict):
    die("gpu_lease.json root must be an object")
status = lease.get("status")
if status != "released":
    die(f"gpu_lease.json status must be exactly 'released', got {status!r}")
released_at = lease.get("released_at")
if not isinstance(released_at, str) or not released_at.strip():
    die(f"gpu_lease.json released_at must be non-empty string, got {released_at!r}")
print(f"lease_ok status={status!r} released_at={released_at!r}")

pid_sources = [
    RUN_DIR / "arm_sft_start" / "shard_pids.txt",
    RUN_DIR / "arm_t4r2_final" / "shard_pids.txt",
    RUN_DIR / "arm_sft_start" / "shard_exit_codes.txt",
    RUN_DIR / "arm_t4r2_final" / "shard_exit_codes.txt",
]
pid_re = re.compile(r"(?i)\bPID[01]=(\d+)\b|\bpid[01]=(\d+)\b")
pids: set[int] = set()
for src in pid_sources:
    if not src.is_file():
        continue
    text = src.read_text(encoding="utf-8", errors="replace")
    for m in pid_re.finditer(text):
        pids.add(int(m.group(1) or m.group(2)))
live_stored: list[int] = []
for pid in sorted(pids):
    if pid in (SELF, PARENT) or pid <= 1:
        continue
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        continue
    except PermissionError:
        live_stored.append(pid)
    else:
        live_stored.append(pid)
if live_stored:
    die(f"stored shard PIDs still live: {live_stored}")
print(f"stored_pids_dead n_checked={len(pids)}")

interesting_needles = (
    "phase6.free_rollout_eval",
    "phase6/free_rollout_eval",
    "vllm.entrypoints",
    "VLLM",
    "/vllm/",
)
run_markers = (RUN_NAME, str(RUN_DIR), str(TMP_ROOT))
exclude_pids = {SELF, PARENT, 0, 1}
offenders: list[str] = []
proc = Path("/proc")
if proc.is_dir():
    for ent in proc.iterdir():
        if not ent.name.isdigit():
            continue
        pid = int(ent.name)
        if pid in exclude_pids:
            continue
        try:
            raw_cmd = (ent / "cmdline").read_bytes()
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        if not raw_cmd:
            continue
        cmd = raw_cmd.replace(b"\x00", b" ").decode("utf-8", errors="replace")
        env_blob = ""
        try:
            env_blob = (ent / "environ").read_bytes().replace(b"\x00", b" ").decode("utf-8", errors="replace")
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            pass
        associated = any(m in cmd or m in env_blob for m in run_markers)
        if not associated:
            continue
        is_worker = any(n in cmd for n in interesting_needles)
        if is_worker:
            offenders.append(f"pid={pid} cmd={cmd[:240]}")
if offenders:
    die("live free_rollout/vLLM processes for this RUN_NAME remain:\n  " + "\n  ".join(offenders))
print("process_scan_ok")

if not TMP_ROOT.is_dir():
    print(f"tmp_root_already_absent path={TMP_ROOT}")
    raise SystemExit(0)
owner = TMP_ROOT / "OWNER"
if not owner.is_file():
    die(f"missing OWNER file under {TMP_ROOT}")
owner_txt = owner.read_text(encoding="utf-8", errors="replace")
if f"run_name={RUN_NAME}" not in owner_txt.splitlines():
    die(f"TMP_ROOT OWNER run_name mismatch under {TMP_ROOT}")
if f"run_dir={RUN_DIR}" not in owner_txt.splitlines():
    die(f"TMP_ROOT OWNER run_dir mismatch under {TMP_ROOT}")
print(f"owner_ok tmp_root={TMP_ROOT}")
PY

rm -rf -- "$TMP_ROOT"
printf 'tmp_root_post_release_cleaned=%s at_utc=%s\n' \
  "$TMP_ROOT" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
  | tee -a "$RUN_DIR/preflight/tmp_root_cleanup.txt"

# ---------- Compact evidence return ----------
echo "=== COMPACT EVIDENCE ==="
EVID="$REPO/phase6/artifacts/s3r3_cuda_evidence/a4_paired_eval"
mkdir -p "$EVID"
# Copy packet + key artifacts (no multi-GB weights)
cp -a "$REPO/phase6/cuda-packets/S3-R3-A4-PAIRED-EVAL/task_packet.md" "$EVID/task_packet.md"
cp -a "$RUN_DIR/startup_status.md" "$RUN_DIR/final_status.md" "$RUN_DIR/config.env" \
  "$RUN_DIR/gpu_lease.json" "$RUN_DIR/handoff.json" \
  "$RUN_DIR/input_hashes.txt" "$RUN_DIR/output_hashes.txt" "$RUN_DIR/output_hashes.json" \
  "$RUN_DIR/artifact_manifest.sha256" "$EVID/" 2>/dev/null || true
mkdir -p "$EVID/preflight" "$EVID/compact" \
  "$EVID/arm_sft_start/shard_gpu0" "$EVID/arm_sft_start/shard_gpu1" \
  "$EVID/arm_t4r2_final/shard_gpu0" "$EVID/arm_t4r2_final/shard_gpu1"
cp -a "$RUN_DIR/preflight/." "$EVID/preflight/" 2>/dev/null || true
cp -a "$RUN_DIR/compact/." "$EVID/compact/" 2>/dev/null || true
# Per-arm merged detail + reports/logs (detail jsonl can be large but required)
cp -a "$RUN_DIR/arm_sft_start/free_rollout_detail.jsonl" "$EVID/arm_sft_start/" 2>/dev/null || true
cp -a "$RUN_DIR/arm_t4r2_final/free_rollout_detail.jsonl" "$EVID/arm_t4r2_final/" 2>/dev/null || true
for arm in arm_sft_start arm_t4r2_final; do
  cp -a "$RUN_DIR/$arm/shard_exit_codes.txt" "$RUN_DIR/$arm/shard_pids.txt" "$EVID/$arm/" 2>/dev/null || true
  for s in 0 1; do
    cp -a "$RUN_DIR/$arm/shard_gpu$s/free_rollout_report.json" "$EVID/$arm/shard_gpu$s/" 2>/dev/null || true
    cp -a "$RUN_DIR/$arm/shard_gpu$s/launch.log" "$EVID/$arm/shard_gpu$s/" 2>/dev/null || true
  done
done
# Secret-free command summary
cat > "$EVID/launch_commands.txt" <<EOF
# Arm A GPU0
CUDA_VISIBLE_DEVICES=0 TMPDIR=$TMP_A0 VLLM_CACHE_ROOT=$TMP_A0/vllm_cache TRITON_CACHE_DIR=$TMP_A0/triton
# Arm A GPU1
CUDA_VISIBLE_DEVICES=1 TMPDIR=$TMP_A1 VLLM_CACHE_ROOT=$TMP_A1/vllm_cache TRITON_CACHE_DIR=$TMP_A1/triton
# Arm B GPU0 (+ --agent-lora-path)
CUDA_VISIBLE_DEVICES=0 TMPDIR=$TMP_B0 VLLM_CACHE_ROOT=$TMP_B0/vllm_cache TRITON_CACHE_DIR=$TMP_B0/triton
# Arm B GPU1
CUDA_VISIBLE_DEVICES=1 TMPDIR=$TMP_B1 VLLM_CACHE_ROOT=$TMP_B1/vllm_cache TRITON_CACHE_DIR=$TMP_B1/triton
STREAM1=$STREAM1
TMP_ROOT=$TMP_ROOT
RUN_NAME=$RUN_NAME
EOF

echo "=== ORCHESTRATE COMPLETE $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
cat "$RUN_DIR/handoff.json"
echo "EVIDENCE=$EVID"
