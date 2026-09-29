# Handoff: Phase 6 GRPO rollout throughput optimization专项

> Date: 2026-06-25  
> Owner: next implementation agent  
> Status: accepted implementation plan  
> Scope: improve Phase 6 GRPO rollout throughput / GPU utilization without changing trainer, sampler, reward semantics, or training config intent.

---

## 0. Background

Phase 6 GRPO full-run throughput is currently dominated by rollout collection, not training.

Confirmed runtime config:

```text
GROUPS_PER_STEP=8
GROUP_SIZE_K=8
AGENT_MAX_CONCURRENT_REQUESTS=64
ADJUDICATOR_MAX_CONCURRENCY=8
```

Observed behavior:

```text
wall/step ≈ 8–11 min
trainer/step ≈ 1.5–2.5 min
rollout gather+reward ≈ 7–8 min
agent vLLM Running: 0–2
agent vLLM Waiting: 0
GPU util oscillates / starvation
```

Static review conclusion:

```text
The code already submits 8 × 8 = 64 rollout coroutines per train step.
The remaining starvation is caused by rollout-internal turn ping-pong and reward-tail serialization.
```

Why this handoff exists:

```text
Previous fixes raised rollout concurrency to 64.
That removed the obvious cap.
GPU is still starved.
Therefore this专项 targets hidden serialization inside rollout execution and reward attachment.
```

---

## 1. Goal

Build the Phase 6 rollout throughput path that keeps agent/simulator/NLI GPUs fed while preserving training semantics.

Concrete goal:

```text
Reduce rollout gather+reward wall time.
Increase sustained agent vLLM request concurrency.
Eliminate reward-tail serialization caused by whole-path reward limiter and local NLI lock.
Keep GRPO training data semantically equivalent.
```

Non-goal:

```text
Do not improve apparent throughput by weakening training, reward, sampler, or trajectory semantics.
```

Success means:

```text
same 64-rollout train-step workload
same reward semantics
same ART trainable Choice/logprob payloads
less vLLM starvation
shorter rollout gather+reward phase
```

---

## 2. Executive decision

The High findings are **must-do**.

Primary diagnosis:

```text
collect_train_groups already launches 8 × 8 = 64 rollout coroutines.
The bottleneck is not group/K gather serialization.
The bottleneck is per-rollout agent ⇄ simulator ping-pong plus reward tail serialization.
```

This handoff splits work into only two classes:

```text
DO NOW
DO NOT DO NOW
```

No ambiguous optional work.

---

## 3. Hard constraints

Do not change:

```text
GROUPS_PER_STEP
GROUP_SIZE_K
trainer semantics
sampler semantics
reward formula semantics
trajectory/reward correctness
ART logprob / Choice preservation
```

Do not use shortcuts:

```text
do not reduce K
not K=4
not disabling reward
not disabling NLI
not disabling adjudicator semantics
not disabling logprobs
not changing task distribution to hide throughput issues
```

All implementation must preserve rollout-visible behavior:

```text
same task opening
same agent prompt/messages/tools
same simulator prompt/history semantics
same sandbox semantics
same terminal action semantics
same reward result for same completed episode
same ART trajectory trainable assistant Choice payloads
```

---

## 4. Current confirmed facts

### 4.1 Gather is not the main bottleneck

Location:

```text
phase6/art/train_grpo.py::collect_train_groups
```

Current behavior:

```text
8 scenarios per step
8 rollouts per scenario
64 rollout coroutines submitted to ART gather
AGENT_MAX_CONCURRENT_REQUESTS=64
```

ART behavior from upstream source:

```text
gather_trajectory_groups uses asyncio.gather across groups
TrajectoryGroup uses asyncio.as_completed across K trajectories
```

Conclusion:

```text
Do not spend this专项 trying to make collect_train_groups launch 64 rollouts.
It already does.
```

### 4.2 Agent vLLM starvation is caused by request arrival pattern

Location:

```text
phase6/art/rollout.py::rollout_spec
```

Current per-rollout loop:

```text
agent completion
→ parse action
→ Call_API sandbox OR Ask_User simulator
→ next agent completion
→ ...
→ terminal
→ reward attach
→ return trajectory
```

Observed runtime symptom:

```text
agent vLLM Running: 0–2
agent vLLM Waiting: 0
GPU util oscillates
```

Conclusion:

```text
There are 64 live rollouts, but not 64 ready agent requests.
Each rollout waits on simulator/tool/reward at different times.
vLLM receives sparse small waves.
```

### 4.3 Reward tail is a real barrier

Locations:

```text
phase6/art/rollout.py::_attach_reward_breakdown_async
src/agentic_gov/runtime/reward_glue.py::attach_reward_breakdown
src/agentic_gov/reward/disclosure.py::compute_r_disclosure
src/agentic_gov/verifier/nli.py::LocalTransformersNliChecker
src/agentic_gov/reward/cache.py::CachedAdjudicator
src/agentic_gov/verifier/adjudicator.py::OpenAIAdjudicator
```

Current behavior:

```text
rollout cannot return trajectory until reward attach finishes
ADJUDICATOR_MAX_CONCURRENCY=8 currently limits the whole reward path
LocalTransformersNliChecker serializes model forward with self._lock
adjudicator live call is sync and runs in worker thread
```

Conclusion:

```text
Reward work can create a gather tail where agent GPU has no useful work.
```

---

## 5. DO NOW

## 5.1 Implement batched turn-boundary rollout runner

This is the top-priority deliverable.

### Goal

Replace independent per-rollout ping-pong scheduling with a central runner that batches ready turns across trajectories.

Required queues:

```text
ready_for_agent_queue
ready_for_simulator_queue
ready_for_tool_queue
ready_for_reward_queue
completed_queue
```

Required scheduling model:

```text
Many trajectory states live inside one runner.
The runner advances each trajectory only when its dependency is ready.
All ready agent turns are submitted in a centralized wave.
All ready simulator turns are submitted in a centralized wave.
Reward work is scheduled after terminal episode completion.
```

### Required semantics

For each individual trajectory, preserve strict order:

```text
user/tool observation N
→ agent turn N
→ simulator/tool result N
→ agent turn N+1
```

No trajectory may see future information.

### Required ART compatibility

The runner must still produce ART trajectories equivalent to current `rollout(...)` output:

```text
messages_and_choices preserves original OpenAI Choice objects
assistant choices keep logprobs
masked user/tool messages stay masked
reward is attached before to_art_trajectory
monitoring payload still attaches
```

### Required implementation shape

Add a new code path, do not destructively rewrite old path first.

Required structure:

```text
phase6/art/rollout.py keeps existing rollout_spec for compatibility/tests
new runner module or new explicit function handles batched rollout groups
collect_train_groups calls the batched runner for train/val collection
legacy rollout path remains available for smoke/debug until replacement is validated
```

Required batching behavior:

```text
batch all currently ready agent requests
batch all currently ready simulator requests when supported
keep sandbox/tool execution deterministic per trajectory
schedule reward tasks without blocking unrelated active trajectories
```

### Required acceptance

Implementation is not complete until:

```text
same number of groups returned as before
same group size K returned as before, except existing exception policy if any
ART Trajectory objects still trainable
reward metrics present
monitoring payload present
unit tests cover terminal, Call_API, Ask_User, hard violation, reward attach
```

---

## 5.2 Split reward concurrency limiting

Current bug/design problem:

```text
ADJUDICATOR_MAX_CONCURRENCY limits the entire reward path.
```

Required new behavior:

```text
ADJUDICATOR_MAX_CONCURRENCY limits only adjudicator live calls.
NLI / deterministic reward computation must not be blocked by adjudicator semaphore.
```

Required implementation:

```text
Introduce adjudicator-only limiter at the adjudicator call boundary.
Do not wrap attach_reward_breakdown as a whole with this limiter.
Keep a separate reward worker limit only if explicitly named as reward-wide concurrency.
```

Required naming:

```text
ADJUDICATOR_MAX_CONCURRENCY = adjudicator live calls only
REWARD_MAX_CONCURRENCY = whole reward task cap only if used
```

Required semantics:

```text
same reward values
same fallback behavior
same cache behavior
same adjudicator request payloads
```

---

## 5.3 Remove NLI forward serialization from training hot path by service + batching

Current problem:

```text
LocalTransformersNliChecker has a global forward lock.
Reward jobs enter to_thread concurrently but NLI forward is effectively serial.
```

Required decision on the lock:

```text
The current LocalTransformersNliChecker forward lock must not be in the Phase 6 throughput hot path.
Do not keep per-request NLI forward serialization for throughput runs.
Keep the old lock only inside LocalTransformersNliChecker as local/dev fallback safety.
```

Allowed locking in the new service:

```text
A short queue lock for collecting micro-batch requests is allowed.
A model/executor lock is allowed only around one batched forward at a time.
A per-request global forward lock that runs one reward premise at a time is not allowed.
```

Required direction:

```text
Use NLI HTTP service for Phase 6 training.
The service must batch or micro-batch requests.
The service must replace LocalTransformersNliChecker in throughput runs via NLI_ENDPOINT.
```

Existing hook:

```text
phase6/art/minloop_launcher.py::make_nli uses NLI_ENDPOINT
src/agentic_gov/verifier/nli.py::HttpNliChecker exists
```

Required implementation:

```text
Provide or wire an NLI service compatible with existing HttpNliChecker.
Add batch/micro-batch server-side execution.
Keep response contract compatible with NliHit fields: id, score, hit.
```

Required batching behavior:

```text
collect multiple premise/hypothesis checks over a short micro-batch window
run model forward as batch
return per-request results
```

Required deployment behavior:

```text
Phase 6 training uses NLI_ENDPOINT by default for throughput runs.
LocalTransformersNliChecker remains for local/dev fallback only.
```

Required semantics:

```text
same thresholds
same runtime hypothesis text
same hit decision for same score/threshold
same reward output within normal numeric tolerance
```

---

## 5.4 Put NLI service on GPU with batching

This is part of the专项, not optional.

Required behavior:

```text
NLI service supports GPU device placement.
Training launch can place NLI on a GPU with available memory.
NLI batching must remain enabled when on GPU.
```

Reason:

```text
CPU single-model NLI service only moves the lock out of process.
GPU + batching is required to reduce reward tail materially.
```

Required guard:

```text
If GPU placement is unavailable, service must fail clearly or use explicitly configured CPU fallback.
No silent fallback during throughput validation.
```

---

## 5.5 Set explicit vLLM serving args for agent and simulator

This is required as supporting work.

Agent location:

```text
phase6/art/model_config.py::register_model_with_backend
```

Simulator location:

```text
phase6/art/sim_server.py::start_sim_server
```

Required settings:

```text
enable_prefix_caching
max_num_seqs
max_num_batched_tokens
```

Required behavior:

```text
agent vLLM gets explicit values suitable for 64 rollout turns
simulator vLLM gets explicit values suitable for concurrent simulator turns
values are configurable by env
defaults are documented in code/handoff follow-up
```

Required caution:

```text
These settings support batching.
They do not replace the batched turn-boundary runner.
```

---

## 6. DO NOT DO NOW

Record only. Do not implement in this专项.

### 6.1 Do not change K or rollout batch geometry

```text
Do not change GROUP_SIZE_K.
Do not discuss K=4.
Do not reduce groups_per_step to hide wall time.
```

### 6.2 Do not change reward formula or reward semantics

```text
Do not remove NLI.
Do not remove adjudicator.
Do not change reward weights.
Do not change disclosure logic.
Do not change hard violation logic.
Do not change terminal correctness logic.
```

### 6.3 Do not change sampler/trainer semantics

```text
Do not alter variance-aware sampler behavior.
Do not alter dynamic filter semantics.
Do not alter GRPO trainer inputs except preserving equivalent trajectory groups.
```

### 6.4 Do not optimize monitoring/parquet first

```text
Monitoring/logging can affect wall time after rollout.
It does not explain agent vLLM Running 0–2 during rollout.
Do not prioritize it before runner/reward/NLI work.
```

### 6.5 Do not build an NLI HTTP wrapper without batching

```text
Single HTTP NLI server + one local model + one lock is not enough.
It only moves serialization to another process.
Batching/micro-batching is mandatory.
Per-request global NLI forward lock is not allowed in throughput mode.
```

### 6.6 Do not rely only on vLLM args

```text
Prefix caching and max_num_seqs help server efficiency.
They do not fix sparse request arrival by themselves.
Do not stop after only changing vLLM flags.
```

---

## 7. Required validation checklist

Validation must prove correctness and throughput separately.

### Correctness checks

Required:

```text
existing rollout unit tests pass
new batched-runner unit tests pass
smoke rollout produces valid ART trajectory
reward fields present
monitoring payload present
no observation-role regression
tool message shape preserved
logprobs/Choice preservation verified
```

### Throughput checks

Required runtime signals:

```text
agent vLLM Running should stay materially above 0–2 during rollout waves
agent vLLM Waiting may become nonzero during waves; that is acceptable
rollout gather+reward wall time decreases
reward tail duration decreases after NLI service batching
GPU utilization has fewer starvation troughs
```

### Failure checks

Required:

```text
clear failure if NLI_ENDPOINT unavailable in throughput mode
clear failure if NLI GPU placement requested but unavailable
clear failure if batched runner drops/duplicates trajectories
clear failure if group size differs from expected K without recorded exception policy
```

---

## 8. Suggested implementation order

Do exactly this order:

```text
1. Add batched turn-boundary runner behind explicit code path.
2. Add tests proving trajectory equivalence and ART compatibility.
3. Split reward limiter so adjudicator limit applies only to adjudicator live calls.
4. Add/enable NLI HTTP service with micro-batching.
5. Enable NLI GPU placement for throughput runs.
6. Add explicit agent/simulator vLLM serving args.
7. Run smoke correctness.
8. Run short throughput validation.
```

---

## 9. Success definition

This专项 is successful only if all are true:

```text
64 rollout workload still collected per train step
trajectory/reward/trainer semantics preserved
agent request arrival becomes batched at turn boundaries
reward tail no longer serializes through local NLI lock
ADJUDICATOR_MAX_CONCURRENCY no longer throttles full reward path
NLI service uses batching/micro-batching
NLI can run on GPU for throughput mode
vLLM serving args are explicit
rollout gather+reward wall time improves in short validation
```

If only vLLM flags are changed, this专项 is not complete.

If only NLI HTTP wrapper is added without batching, this专项 is not complete.

If batched runner breaks ART Choice/logprob preservation, this专项 is not complete.

---

## 10. ADR-interim (2026-06-28): batched turn-boundary runner reverted

> Status: accepted (interim — a full standalone ADR will be written later)  
> Context date: 2026-06-28  
> Supersedes the throughput mechanism in section 5.1.

### Decision

Revert Phase 6 training collection to the legacy per-rollout ART gather path
(`PHASE6_LEGACY_ROLLOUT=1`). Deprecate the **batched turn-boundary runner**
(section 5.1) as a throughput mechanism. Keep the other directions (5.2 reward
limiter split, 5.3/5.4 NLI micro-batching service, 5.5 vLLM serving args).

### What happened — practice contradicted the plan

Short validation on the 2-GPU CUDA box (run
`phase6_grpo_varmix_rewardv2_diag_20260625_114108`) measured the batched runner
**strictly slower** than baseline, not faster:

| Stage    | Steps | NLI             | Runner         | regular step wall | vs baseline |
|----------|-------|-----------------|----------------|-------------------|-------------|
| Baseline | 1-30  | CPU in-process  | legacy serial  | ~538s             | 1.0x        |
| Node A   | 32-39 | GPU0 HTTP batch | batched (new)  | ~1127s            | 2.1x slower |
| Node B   | 42-43 | CPU HTTP batch  | batched (same) | ~846s             | 1.57x slower|

### Why the batched runner lost (root cause)

1. **No batching benefit to capture.** `_run_agent_wave` issues N concurrent
   `chat.completions.create` calls — exactly like the legacy 64 independent
   rollout coroutines. vLLM already does continuous batching server-side, so
   co-submitting turns adds nothing on the agent side.
2. **It added a barrier the legacy path never had.** `await _run_agent_wave`
   blocks the single scheduler loop until the *slowest* completion in the wave
   returns; finished simulator/reward background tasks are not harvested or
   advanced during that await. This serializes cross-stage work that the legacy
   independent coroutines overlapped freely.
3. **It synchronizes trajectories into same-phase waves** (all-agent, then
   all-simulator, then all-reward). The legacy path kept trajectories phase-
   desynchronized, which is exactly what keeps a multi-stage pipeline
   (agent GPU / simulator GPU / reward tail) fed. The batched runner produced
   anti-phased utilization and deeper starvation troughs — the opposite of the
   goal.

### Diagnosis correction (GPU topology)

The earlier "agent vs simulator GPU contention" framing was **wrong**. Confirmed
2-GPU topology for this run (`scripts/launch_phase6_varmix_rewardv2_diag.sh`,
`model_config.py` `trainer_gpu_ids=(0,)` / `inference_gpu_ids=(1,)`):

- **GPU1**: agent policy vLLM, alone. It is the *underutilized* card
  ("Running 0-2") — it waits on other stages.
- **GPU0**: trainer + simulator (`--gpu-memory-utilization 0.25`) + NLI (Node A).

Because GRPO is **on-policy, train and rollout phases do not overlap**, so there
is no trainer↔simulator *compute* contention during rollout. The contention the
data actually confirmed (Node A→B, 1127→846s when NLI left GPU0) was
**simulator↔NLI on GPU0**, not anything involving the agent. The residual
simulator throughput limit is **memory coexistence**: `SIM_GPU_UTIL=0.25` is a
static KV-cache memory cap forced low because the trainer is memory-resident on
GPU0 — a constraint independent of compute overlap.

### What we keep (correct directions, NOT reverted)

- **NLI micro-batching service (5.3/5.4)** — architecturally sound: the NLI model
  has no continuous-batching server underneath, the micro-batch window is a
  bounded in-process coalesce (≤ `NLI_MICRO_BATCH_WINDOW_MS`), and it matches the
  allowed pattern (one batched forward, no per-request global lock). The Node-A
  slowdown was GPU *placement*, not batching. Keep — on CPU, or on a
  non-contended GPU.
- **Split reward limiter (5.2)** — adjudicator limiter at the live-call boundary
  only.
- **Explicit agent/simulator vLLM serving args (5.5)**.

### Next step — measure before optimizing again

Before any new throughput change, measure per-stage **busy-time**
(agent / simulator / sandbox / reward) under the legacy path via the new
`PHASE6_STAGE_BREAKDOWN` instrumentation (`phase6/art/stage_timing.py`,
default-on; one summary line per train step + `rollout_stage/*` wandb metrics).
Target the dominant stage — expected to be **simulator throughput** (GPU0 memory
cap) and the **adjudicator reward tail**, not agent batching.

---

## 11. DO NOW (2026-06-29): split the agent stage + capture agent vLLM log

> Status: accepted — this is a **one-shot diagnostic**, not a new optimization
> campaign. Scope: pure instrumentation. Do not change rollout/reward/trainer
> semantics. See ADR §12 for why this is the last cheap action before stopping.

### 11.0 Why this is needed (data that reframed the problem)

The `PHASE6_STAGE_BREAKDOWN` run
(`phase6/runs/phase6_stage_breakdown_legacy_cpunli_20260629_171304`, 2×A6000,
legacy path, CPU NLI) overturned the §10 "simulator/reward tail" expectation:

```text
[step N] rollout stage busy-time: agent=98% simulator=3% sandbox=0% reward=1%
```

But busy-time is the **sum of per-trajectory `await chat.completions.create`
wall**, not GPU saturation. Conditioning the GPU sampler on phase (GPU0<80% =
rollout) shows the agent card (GPU1) is **idle 63% of rollout time, mean util
17.9%, ≥60% util only 15% of samples**. So the agent stage dominates wall time
yet the agent GPU is starved — the time is hidden *inside* the single `agent`
bucket. Root structure is **serial 8-turn rollout + heavy completion skew (long
tail)**: 9/64 trajectories finish by 00:38, but 64/64 only at 14:13. Concurrency
starts at 64 and collapses to a few long episodes that decode alone at ~0% util.

The current `agent` bucket conflates everything below, so we cannot tell a
config/serving bug from the fundamental serial+tail structure:

```text
client-side asyncio queue (AGENT_MAX_CONCURRENT_REQUESTS semaphore)
HTTP connection wait
vLLM server-side queue (Waiting)
prefill (grows every turn — full history re-sent)
decode
LoRA adapter load / hot-switch on step boundary
response serialization
retry / timeout
```

### 11.1 New per-call agent metrics (in `rollout.py` / `stage_timing.py`)

Record around each `client.chat.completions.create(...)` and aggregate per step:

```text
agent_call_count
agent_latency_p50 / p90 / p99           (per-call wall, seconds)
agent_prompt_tokens_sum                 (from usage.prompt_tokens)
agent_completion_tokens_sum             (from usage.completion_tokens)
agent_time_per_completion_token         (decode-side proxy)
agent_time_per_prompt_token             (prefill-side proxy)
agent_inflight_at_submit                (live agent coroutines when call starts)
agent_inflight_at_return                (live agent coroutines when call returns)
```

Notes:

```text
inflight_* needs a shared counter incremented before / decremented after the
create() await on the rollout event loop (no lock needed — single loop).
prompt/completion tokens come from the OpenAI usage payload; if usage is absent,
fall back to len(choice token ids) and the message token estimate.
Keep these additive to StageBreakdown so val/train accumulators stay isolated.
```

### 11.2 Capture the AGENT vLLM server log (current gap)

Today only `sim_vllm_server.log` is captured. The ART-managed agent vLLM
subprocess log is **not** persisted — this is the biggest blind spot. Wire the
launcher (`scripts/phase6_full_grpo*.sh` / `minloop_launcher.py` /
`model_config.py::register_model_with_backend` serving path) to tee the agent
vLLM stdout/stderr to `logs/agent_vllm_server.log`. We need its periodic
scheduler line:

```text
Running reqs
Waiting reqs
Avg prompt throughput (tok/s)
Avg generation throughput (tok/s)
GPU KV cache usage (%)
Prefix cache hit rate (%)
LoRA cache hit / adapter load events (if exposed)
```

### 11.3 Decision rule (binary — this is the whole point)

```text
World A — config/serving bug (CHEAP fix, zero semantic risk, worth doing):
  - Running stays 0-2 in step1+              → request entry / serving / LoRA path
  - Waiting high but GPU util low            → scheduler / chunked prefill / KV config
  - Prefix cache hit rate ~0 in step1+       → adapter reload wipes cache every step
  - adapter load events on each step boundary blocking submits

World B — fundamental serial + tail (NOT worth deep infra at 2-GPU scale):
  - Running high but tok/s low               → model/LoRA serving perf (borderline)
  - Running=0 most of rollout + long tail    → structural completion skew (matches §11.0)
```

### 11.4 Acceptance

```text
agent per-call metrics present in the per-step summary line + wandb
logs/agent_vllm_server.log captured for a >=2-step run
one written verdict: World A or World B, with the deciding signal quoted
NO semantic change to rollout / reward / sampler / trainer
```

---

## 12. ADR-interim (2026-06-29): instrument the agent stage once, then stop unless World A

> Status: accepted (interim — folds into the eventual standalone ADR).
> Context date: 2026-06-29. Builds on §10's ADR-interim and the
> `phase6_stage_breakdown_legacy_cpunli_20260629_171304` run.

### Context

Stage breakdown + phase-conditioned GPU sampling proved the bottleneck is the
**serial multi-turn rollout + completion long tail**, not simulator/reward/NLI
(<4% combined) and not raw agent compute (agent GPU idle 63% of rollout). The
semantics-preserving cheap levers are now exhausted:

```text
batched turn-boundary runner   → reverted (§10), made it slower
dual-GPU rollout               → dedicated mode forbids it (ART dev/validate.py:60,
                                 "Multi-GPU inference not yet supported");
                                 shared mode = TP=2 but pays sleep/wake + sim
                                 placement cost; and a card idle 63% of the time
                                 gains little from a sibling
tail-prefetch of next step     → breaks strict on-policy (= bounded-staleness
                                 async RL, == PipelineTrainer max_steps_off_policy>=1)
sim / reward / NLI tuning      → <4% of busy-time, no material wall gain
```

The remaining real ~2x levers (bounded-staleness async via ART PipelineTrainer;
PivotRL-style turn reduction) **change training semantics** and belong in a
research branch, not this throughput专项. See `docs/rl-rollout-throughput-survey.md`.

### Decision

1. Do **§11** (split the agent stage + capture agent vLLM log). This is pure
   instrumentation and the **last cheap action** in this专项.
2. Apply the §11.3 binary decision rule:
   - **World A (config/serving bug)** — fix it (prefix-cache / LoRA-reload /
     scheduler / chunked-prefill config). Potentially a free ~2x, no semantic
     change. Then stop.
   - **World B (structural serial+tail)** — **stop infra optimization**. Do not
     self-build AReaL/Laminar-style infra at 2-GPU single-job scale. Escalate to
     a research-scope decision, not an engineering patch:
     - if the current wall/step fits the experiment budget → run strict GRPO as-is;
     - if not → stand up `PipelineTrainer(max_steps_off_policy=1)` as a deliberate
       research branch (an existing ART feature + a convergence/metric ablation,
       NOT custom infra), per survey §5.

### Consequences

```text
+ One bounded diagnostic separates a free config fix from a fundamental limit.
+ Avoids open-ended infra work the 2-GPU scale does not justify.
+ Reframes the success metric: not "max GPU util" but "is wall/step within the
  experiment time budget".
- If World B, accept that strict on-policy rollout cost is largely irreducible
  here without a semantic (async) or training-paradigm (turn-reduction) change.
```

### Status of prior directions

```text
§10 ADR-interim (batched runner reverted)         : unchanged, still in force
§5.2 split reward limiter / §5.3-5.4 NLI batching  : keep (correct, low priority)
§5.5 explicit vLLM serving args                    : keep
§11 agent-stage instrumentation                    : DO NOW (one-shot)
```
