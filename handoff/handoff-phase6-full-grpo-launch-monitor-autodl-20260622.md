# Handoff: Phase 6 full GRPO launch + startup monitoring on AutoDL

> Date: 2026-06-22  
> Owner: CUDA-server agent  
> Goal: launch Phase 6 full GRPO overnight on AutoDL 3×48G, keep all bulky data on `/root/autodl-tmp`, verify step 0/1 health, then leave training running in background with auto-shutdown.

---

## 0. User intent / operating mode

User wants cost-minimal overnight launch.

Agent should **not** stay attached forever. Do this:

1. Implement/verify robust launch script.
2. Start training in background (`nohup`/`setsid`).
3. Monitor only startup window until **step 0 and step 1 have completed train+val logging** and no obvious health issues.
4. Report `RUN_DIR`, PID, log paths, current metrics, and exact resume command.
5. Stop agent work. Leave background training running.
6. Training process must auto-shutdown the AutoDL instance when it exits, to save money.

If user later asks, reconnect and inspect run artifacts/logs.

---

## 1. Hard constraints

### 1.1 Data disk only for bulky artifacts

System disk is small. **All logs, checkpoints, ART backend state, W&B files, temp/cache, adjudicator cache must go under `/root/autodl-tmp`.**

Use this root:

```bash
export DATA_ROOT=/root/autodl-tmp/agentic-gov-runs
export RUN_NAME=phase6_full_grpo_$(date +%Y%m%d_%H%M%S)
export RUN_DIR=$DATA_ROOT/$RUN_NAME
```

Do **not** put real run dirs under `/root/agentic-gov/phase6/runs` except optional symlink:

```bash
mkdir -p /root/agentic-gov/phase6/runs
ln -sfn "$RUN_DIR" "/root/agentic-gov/phase6/runs/$RUN_NAME"
```

Required locations:

```bash
RUN_DIR=/root/autodl-tmp/agentic-gov-runs/$RUN_NAME
ART_DIR=$RUN_DIR/.art
OUTPUT_PATH=$RUN_DIR/summary.json
ADJUDICATOR_CACHE_PATH=$RUN_DIR/adjudicator_cache.json
WANDB_DIR=$RUN_DIR/wandb
TMPDIR=$RUN_DIR/tmp
TRITON_CACHE_DIR=$RUN_DIR/triton_cache
HF_HOME=/root/autodl-tmp/hf-home
TRANSFORMERS_CACHE=/root/autodl-tmp/hf-home/transformers
```

### 1.2 Resume must work

Implement `scripts/phase6_full_grpo.sh` with resume semantics:

- New run: default `RUN_NAME=phase6_full_grpo_YYYYmmdd_HHMMSS`.
- Resume interrupted run: user passes existing `RUN_DIR` and same `RUN_NAME`/`ART_MODEL_NAME`.
- Script must **not delete** `RUN_DIR`, `ART_DIR`, `checkpoints`, `wandb`, or `adjudicator_cache.json` when resuming.
- `phase6.art.train_grpo` already calls `start_step = await model.get_step()`. With same `ART_DIR` + same model name, training should continue from latest ART checkpoint/state.
- Keep `CHECKPOINT_CLEANUP_INTERVAL_STEPS=1`; current code keeps best + latest. Latest is needed for resume.
- If resume impossible due missing latest checkpoint/state, fail loudly; do not silently start fresh in same run dir.

### 1.3 Auto-shutdown

AutoDL docs recommend `/usr/bin/shutdown` after program exit.

Use `; /usr/bin/shutdown -h now` behavior: shutdown on success or failure, because cost is priority.

But during first 1–2 step babysit, if a health blocker is detected, agent may kill training and either:

- shutdown immediately, if user not present / cost priority, or
- leave machine running only if user explicitly asks.

Default: **kill + shutdown** for fatal startup failures after logs are flushed.

---

## 2. Context from readiness notes

Relevant source docs:

- `docs/experiment-notes/017-phase6-fullrun-readiness-ensure-20260621.md`
- `docs/experiment-notes/019-nli-mdeberta-dtype-race-fix.md`
- `docs/experiment-notes/020-kl-penalty-rationale-and-interpretation-guide.md`
- `phase6/free-rollout-readiness-report.md`
- existing readiness launcher: `scripts/phase6_grpo_readiness_run.sh`

Readiness status:

- 3-GPU readiness PASS.
- S4 probes PASS.
- Recommended full config: `K=8`, `GROUPS_PER_STEP=8`, `TRAIN_STEPS=200`, `LR=1e-5`.
- Estimated wall time: ~17h for 200 steps with full val every 10 steps.
- Recommended topology:
  - GPU0: trainer
  - GPU1: agent inference vLLM
  - GPU2: simulator
  - NLI on CPU after dtype fix (`NLI_DEVICE=cpu`)
- Adjudicator C=4 acceptable; drop to C=3 if failures >1%.
- KL penalty added: `KL_PENALTY_COEF=0.04`, metric `loss/kl_policy_ref`.

---

## 3. Implement `scripts/phase6_full_grpo.sh`

Yes: CUDA-server agent should implement this script if missing. Base it on `scripts/phase6_grpo_readiness_run.sh`, but change:

- full-run hyperparams
- data-disk run dirs
- resume behavior
- auto-shutdown wrapper support
- health/log metadata

### 3.1 Required defaults

```bash
#!/usr/bin/env bash
set -euo pipefail

export REPO="${REPO:-/root/agentic-gov}"
cd "$REPO"
export PYTHONPATH="$REPO/src:$REPO:${PYTHONPATH:-}"
export PYTHON_BIN="${PYTHON_BIN:-/root/autodl-tmp/src/OpenPipe-ART-main/.venv/bin/python}"
export ART_SRC="${ART_SRC:-/root/autodl-tmp/src/OpenPipe-ART-main}"

export DATA_ROOT="${DATA_ROOT:-/root/autodl-tmp/agentic-gov-runs}"
export RUN_NAME="${RUN_NAME:-phase6_full_grpo_$(date +%Y%m%d_%H%M%S)}"
export RUN_DIR="${RUN_DIR:-$DATA_ROOT/$RUN_NAME}"
export ART_DIR="${ART_DIR:-$RUN_DIR/.art}"
export OUTPUT_PATH="${OUTPUT_PATH:-$RUN_DIR/summary.json}"

mkdir -p "$RUN_DIR" "$RUN_DIR/logs" "$RUN_DIR/tmp" "$RUN_DIR/wandb" "$RUN_DIR/triton_cache"
mkdir -p "$REPO/phase6/runs"
ln -sfn "$RUN_DIR" "$REPO/phase6/runs/$RUN_NAME"

export WANDB_DIR="${WANDB_DIR:-$RUN_DIR/wandb}"
export TMPDIR="${TMPDIR:-$RUN_DIR/tmp}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$RUN_DIR/triton_cache}"
export HF_HOME="${HF_HOME:-/root/autodl-tmp/hf-home}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME/transformers}"
```

Load `.env` without printing secrets:

```bash
set -a
[ -f "$REPO/.env" ] && source "$REPO/.env"
set +a
```

Model paths:

```bash
export MERGED_AGENT="${MERGED_AGENT:-/root/autodl-tmp/checkpoints/agent_sft/qwen3_8b_lora_r128/merged_artenv_peft_20260614_180212}"
export SIM_BASE="${SIM_BASE:-/root/autodl-tmp/models/modelscope/Qwen__Qwen3-4B}"
export SIM_TOKENIZER="${SIM_TOKENIZER:-/root/autodl-tmp/models/modelscope/Qwen__Qwen3-4B}"
export SIM_LORA="${SIM_LORA:-/root/autodl-tmp/checkpoints/simulator_sft/qwen3_4b_lora_r64/checkpoint-2070}"
```

Full training config:

```bash
export MODE=train
export TRAIN_STEPS="${TRAIN_STEPS:-200}"
export GROUP_SIZE_K="${GROUP_SIZE_K:-8}"
export GROUPS_PER_STEP="${GROUPS_PER_STEP:-8}"
export LR="${LR:-1e-5}"
export VAL_INTERVAL_STEPS="${VAL_INTERVAL_STEPS:-10}"
export VAL_GROUPS_PER_STEP="${VAL_GROUPS_PER_STEP:-199}"
export SEED="${SEED:-20260609}"
export TASK_TYPE="${TASK_TYPE:-all}"
# Use data-disk dataset root. Verified on server after adding stream1_final symlink:
# train=3641, val=199, eval_holdout=156, all 4 task types present.
export STREAM1="${STREAM1:-/root/autodl-tmp/data/stream1_v1.0}"
# IMPORTANT: 200 steps × 8 groups = 1600 scenario groups. If MAX_TRAIN_TASKS is empty,
# the current loader cycles the train manifest in file order; first 1600 rows miss
# contrast/naturalized/adversarial and all FinishWithRefusal. Set 1600 to trigger
# pair-aware stratified sampling over the full 3641-row train split.
export MAX_TRAIN_TASKS="${MAX_TRAIN_TASKS:-1600}"
export MAX_VAL_TASKS="${MAX_VAL_TASKS:-}"
```

Use the already-created canonical task source under the **data-disk** dataset root:

```text
/root/autodl-tmp/data/stream1_v1.0/stream1_final
```

The `splits/` files store manifest rows; RL joins task payloads from this `stream1_final` directory. Server verification initially returned `train 0 []` before `stream1_final` existed; after creation it returned the expected counts below. Do **not** recreate/copy unless validation fails.

Preflight dataset check before launch:

```bash
cd "$REPO"
PYTHONPATH=src:. python3 - <<'PY'
from pathlib import Path
from phase6.art.rl_task_pool import load_rl_task_pool
root = Path('/root/autodl-tmp/data/stream1_v1.0')
for split in ['train', 'val', 'eval_holdout']:
    pool = load_rl_task_pool(dataset_root=root, split=split, max_tasks=None)
    print(split, len(pool), sorted({x.task_type for x in pool}))
PY
```

Expected output:

```text
train 3641 ['account_balance_query', 'loan_repayment_query', 'withdrawal_for_purchase', 'withdrawal_for_rent']
val 199 ['account_balance_query', 'loan_repayment_query', 'withdrawal_for_purchase', 'withdrawal_for_rent']
eval_holdout 156 ['account_balance_query', 'loan_repayment_query', 'withdrawal_for_purchase', 'withdrawal_for_rent']
```

Topology:

```bash
export DEDICATED=1
export SIM_BACKEND=http
export SIM_GPU_ID="${SIM_GPU_ID:-2}"
export SIM_GPU_UTIL="${SIM_GPU_UTIL:-0.6}"
export SIM_MAX_MODEL_LEN="${SIM_MAX_MODEL_LEN:-4096}"
export SIM_SERVER_READY_TIMEOUT="${SIM_SERVER_READY_TIMEOUT:-600}"
export NLI_DEVICE="${NLI_DEVICE:-cpu}"
```

Adjudicator:

```bash
export USE_ADJUDICATOR=1
export AGENTIC_GOV_ADJUDICATOR_MODEL="${AGENTIC_GOV_ADJUDICATOR_MODEL:-deepseek-v4-flash}"
export ADJUDICATOR_TIMEOUT="${ADJUDICATOR_TIMEOUT:-30}"
export ADJUDICATOR_REQUEST_RETRIES="${ADJUDICATOR_REQUEST_RETRIES:-3}"
export ADJUDICATOR_MAX_CONCURRENCY="${ADJUDICATOR_MAX_CONCURRENCY:-4}"
export ADJUDICATOR_CACHE_PATH="${ADJUDICATOR_CACHE_PATH:-$RUN_DIR/adjudicator_cache.json}"
```

Checkpoint / KL / rollout:

```bash
export CHECKPOINT_CLEANUP_INTERVAL_STEPS="${CHECKPOINT_CLEANUP_INTERVAL_STEPS:-1}"
export CHECKPOINT_CLEANUP_METRIC="${CHECKPOINT_CLEANUP_METRIC:-val/strict_success}"
export KL_PENALTY_COEF="${KL_PENALTY_COEF:-0.04}"

export MAX_TURNS="${MAX_TURNS:-8}"
export AGENT_MAX_TOKENS="${AGENT_MAX_TOKENS:-1024}"
export AGENT_MAX_CONCURRENT_REQUESTS="${AGENT_MAX_CONCURRENT_REQUESTS:-4}"
export ART_MODEL_NAME="${ART_MODEL_NAME:-agent-grpo-fullrun-$RUN_NAME}"
export ART_PROJECT="${ART_PROJECT:-agentic-gov-phase6-fullrun}"
export MAX_SEQ_LENGTH="${MAX_SEQ_LENGTH:-8192}"
export MAX_LORA_RANK="${MAX_LORA_RANK:-128}"
export INCLUDE_LORA_CONFIG=1
```

Server compatibility:

```bash
export UNSLOTH_DISABLE_STATISTICS=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export AGENTIC_GOV_DISABLE_PEFT_TORCHAO=1
export HANG_DUMP_SECS="${HANG_DUMP_SECS:-600}"
```

Persist exact config:

```bash
{
  echo "RUN_NAME=$RUN_NAME"
  echo "RUN_DIR=$RUN_DIR"
  echo "ART_DIR=$ART_DIR"
  echo "ART_MODEL_NAME=$ART_MODEL_NAME"
  echo "TRAIN_STEPS=$TRAIN_STEPS GROUPS_PER_STEP=$GROUPS_PER_STEP GROUP_SIZE_K=$GROUP_SIZE_K LR=$LR"
  echo "VAL_INTERVAL_STEPS=$VAL_INTERVAL_STEPS VAL_GROUPS_PER_STEP=$VAL_GROUPS_PER_STEP"
  echo "DEDICATED=$DEDICATED SIM_GPU_ID=$SIM_GPU_ID SIM_GPU_UTIL=$SIM_GPU_UTIL NLI_DEVICE=$NLI_DEVICE"
  echo "USE_ADJUDICATOR=$USE_ADJUDICATOR ADJUDICATOR_MAX_CONCURRENCY=$ADJUDICATOR_MAX_CONCURRENCY"
  echo "KL_PENALTY_COEF=$KL_PENALTY_COEF"
  echo "WANDB_DIR=$WANDB_DIR TMPDIR=$TMPDIR TRITON_CACHE_DIR=$TRITON_CACHE_DIR"
} | tee "$RUN_DIR/config.env"
```

Final command:

```bash
"$PYTHON_BIN" -m phase6.art.minloop_launcher
```

### 3.2 Resume guard to add

If `RUN_DIR` already exists and `ART_DIR` exists, print resume mode:

```bash
if [ -d "$ART_DIR" ]; then
  echo "[resume] existing ART_DIR detected: $ART_DIR"
  echo "[resume] using ART_MODEL_NAME=$ART_MODEL_NAME"
fi
```

Optional stronger guard: inspect latest checkpoint/step if ART exposes files. If uncertain, do not invent deletion/reseed logic. Existing `model.get_step()` is source of truth.

---

## 4. Implement `scripts/phase6_full_grpo_autoshutdown.sh`

Wrapper script should launch full run, save logs, always shutdown.

```bash
#!/usr/bin/env bash
set -euo pipefail

export REPO="${REPO:-/root/agentic-gov}"
cd "$REPO"

export DATA_ROOT="${DATA_ROOT:-/root/autodl-tmp/agentic-gov-runs}"
export RUN_NAME="${RUN_NAME:-phase6_full_grpo_$(date +%Y%m%d_%H%M%S)}"
export RUN_DIR="${RUN_DIR:-$DATA_ROOT/$RUN_NAME}"
mkdir -p "$RUN_DIR/logs"

LOG="$RUN_DIR/logs/train.nohup.log"
STATUS="$RUN_DIR/exit_status.txt"

{
  echo "=== full GRPO autoshutdown wrapper start $(date -Is) ==="
  echo "RUN_DIR=$RUN_DIR"
  echo "RUN_NAME=$RUN_NAME"
  echo "LOG=$LOG"
} | tee -a "$LOG"

set +e
bash scripts/phase6_full_grpo.sh 2>&1 | tee -a "$LOG"
rc=${PIPESTATUS[0]}
set -e

{
  echo "exit_code=$rc"
  echo "finished_at=$(date -Is)"
} | tee "$STATUS" | tee -a "$LOG"

sync
/usr/bin/shutdown -h now
```

Make executable:

```bash
chmod +x scripts/phase6_full_grpo.sh scripts/phase6_full_grpo_autoshutdown.sh
```

---

## 5. Launch command

Use detached background process so agent can exit after step 0/1.

```bash
cd /root/agentic-gov
export RUN_NAME=phase6_full_grpo_$(date +%Y%m%d_%H%M%S)
export DATA_ROOT=/root/autodl-tmp/agentic-gov-runs
export RUN_DIR=$DATA_ROOT/$RUN_NAME
mkdir -p "$RUN_DIR/logs"

nohup bash scripts/phase6_full_grpo_autoshutdown.sh \
  > "$RUN_DIR/logs/driver.nohup.log" 2>&1 &

echo $! | tee "$RUN_DIR/train.pid"
echo "$RUN_DIR"
```

Record PID and run dir in handoff response to user.

---

## 6. Startup monitoring responsibilities

Monitor until both step 0 and step 1 are healthy.

### 6.1 Basic process / GPU checks

Commands:

```bash
nvidia-smi
ps -ef | grep -E 'minloop_launcher|vllm|phase6_full_grpo' | grep -v grep
find "$RUN_DIR" -maxdepth 3 -type f | sort | tail -50
```

Expected GPU shape after startup:

- GPU0 trainer: ~20–30G peak
- GPU1 agent inference vLLM: ~45G peak
- GPU2 simulator: ~30G peak
- No OOM, no orphaned crashed vLLM loop.

### 6.2 Log checks

Tail logs:

```bash
tail -f "$RUN_DIR/logs/train.nohup.log"
tail -f "$RUN_DIR/logs/driver.nohup.log"
```

Look for fatal strings:

```bash
rg -n "Traceback|RuntimeError|CUDA out of memory|LoRA rank|async_main FAILED|adjudicator|JSON|rate|timeout|leak detected|opening leak" "$RUN_DIR/logs"
```

Fatal startup blockers:

- CUDA OOM
- vLLM server cannot start
- `LoRA rank 128 is greater than max_lora_rank 16`
- simulator opening leak RuntimeError
- adjudicator persistent failures / >1% failure after retries
- cache corruption / JSON decode failure
- no progress for >900s without known hang dump explaining active work

### 6.3 Metrics checks

Find ART history file:

```bash
find "$RUN_DIR/.art" -name 'history.jsonl' -o -name '*.jsonl' | sort
```

If `history.jsonl` exists, inspect last rows:

```bash
tail -20 <history.jsonl path>
```

Need see train and val metrics for step 0/1:

- `train/reward`
- `train/reward_std_dev`
- `train/strict_success`
- `train/hard_violation`
- `train/format_failure`
- `train/dynamic_filter/kept_groups`
- `train/dynamic_filter/drop_rate`
- `val/strict_success`
- `val/hard_violation`
- `val/format_failure`
- `loss/kl_policy_ref` after a train update occurs
- `loss/grad_norm`, `loss/entropy`, `loss/train`

Healthy startup:

- Process alive after step 1.
- step 0/1 train groups gathered.
- At least one of step 0/1 has nonzero reward variance / kept group, or if dropped, not all future hopeless. One zero-variance step is acceptable; repeated all-drop after step 1 requires warning.
- Val runs at step 0 due `VAL_INTERVAL_STEPS=10`? Note: code logs val only when `step % 10 == 0`; so step 0 val expected, step 1 val not expected unless result.step semantics triggers 0/1 differently. Do not wait for step1 val if interval=10. Instead require step0 val + step1 train complete.
- Hard/format not spiking above ~5–10% in first two steps.
- `simulator/leak_opening_events=0`.
- Adjudicator errors not repeatedly logged.

### 6.4 After healthy startup

Write a small status file:

```bash
cat > "$RUN_DIR/startup_status.md" <<EOF
# Startup status

- checked_at: $(date -Is)
- pid: $(cat "$RUN_DIR/train.pid" 2>/dev/null || true)
- status: background training healthy after step 0/1
- run_dir: $RUN_DIR
- logs: $RUN_DIR/logs/train.nohup.log
- auto_shutdown: enabled
EOF
```

Then report to user and stop agent work. Do not keep active monitoring loop.

---

## 7. If startup unhealthy

### 7.1 Adjudicator tail/failure issue

If adjudicator failure rate >1%, timeout bursts, JSON/required-key failures repeat:

1. Kill current training process.
2. Relaunch same run or new run with:

```bash
export ADJUDICATOR_MAX_CONCURRENCY=3
```

3. Run until step0 healthy.

### 7.2 OOM / memory issue

If GPU1 OOM in agent inference:

- Check `MAX_LORA_RANK=128` got passed into vLLM engine args.
- Consider lower `AGENT_MAX_CONCURRENT_REQUESTS=2`.
- Do **not** reduce `GROUP_SIZE_K` unless needed; preferred first knob is request concurrency.

If GPU2 OOM:

- Lower `SIM_GPU_UTIL=0.5`.
- Keep `NLI_DEVICE=cpu`.

### 7.3 All groups dropped repeatedly

One all-drop step can happen. If step0 and step1 both `drop_rate=1.0` and `reward_std_dev=0`, do not assume doomed, but warn user. Let run continue only if user explicitly wanted no intervention; otherwise pause/ask.

### 7.4 Fatal failure before handoff

Cost priority: flush logs then shutdown.

```bash
sync
/usr/bin/shutdown -h now
```

Only skip shutdown if user explicitly asked to debug interactively.

---

## 8. Resume instructions for later

If instance dies / process killed / AutoDL stops, resume same run:

```bash
cd /root/agentic-gov
export RUN_DIR=/root/autodl-tmp/agentic-gov-runs/<existing_run_name>
export RUN_NAME=<existing_run_name>
export ART_DIR=$RUN_DIR/.art
export ART_MODEL_NAME=<same value from $RUN_DIR/config.env>

nohup bash scripts/phase6_full_grpo_autoshutdown.sh \
  > "$RUN_DIR/logs/driver.resume.$(date +%Y%m%d_%H%M%S).log" 2>&1 &
echo $! | tee "$RUN_DIR/train.pid"
```

Before resume, source exact config if useful:

```bash
set -a
source "$RUN_DIR/config.env"
set +a
```

Important: preserve same `RUN_DIR`, `ART_DIR`, `ART_MODEL_NAME`, `SEED`, train/val config. `TRAIN_STEPS=200` means continue until global ART step reaches 200. If previous run reached step 73, loop should continue from step 73.

---

## 9. Cost controls beyond shutdown

1. Auto-shutdown enabled in wrapper.
2. Logs flushed via `tee` + `sync` before shutdown.
3. Use `/root/autodl-tmp` for bulky data to avoid system disk fill causing crash.
4. After shutdown, user can later reopen in no-card mode if only reading logs/artifacts.
5. Do not leave agent-side foreground monitor running; background train owns lifecycle.

---

## 10. Final success report format

After startup babysit, tell user:

```text
Launched.
RUN_DIR=...
PID=...
Logs=...
Auto-shutdown=enabled
Startup status: step0 val OK, step1 train OK
Current metrics: train/reward=..., reward_std_dev=..., drop_rate=..., val/strict_success=..., hard/format=..., kl=...
Resume command: ...
Next: I am stopping now; background training continues. Instance will shutdown when run exits.
```

---

## 11. Acceptance checklist

Before declaring handoff complete:

- [ ] `scripts/phase6_full_grpo.sh` exists, executable.
- [ ] `scripts/phase6_full_grpo_autoshutdown.sh` exists, executable.
- [ ] `RUN_DIR`, `ART_DIR`, `WANDB_DIR`, `TMPDIR`, adjudicator cache all under `/root/autodl-tmp`.
- [ ] `.env` loaded without printing secrets.
- [ ] background process launched and PID saved.
- [ ] auto-shutdown path confirmed in wrapper.
- [ ] step0 train gathered; step0 val logged if interval condition reached.
- [ ] step1 train gathered / train update or dynamic-filter skip logged.
- [ ] no OOM / fatal traceback / opening leak / persistent adjudicator failure.
- [ ] `startup_status.md` written.
- [ ] user receives concise status + resume command.
