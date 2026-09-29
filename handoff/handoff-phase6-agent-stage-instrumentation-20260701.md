# Handoff: Phase 6 agent-stage instrumentation (World A vs World B diagnostic)

> Date: 2026-07-01
> Owner: implementation agents (two roles below)
> Status: accepted implementation plan
> Scope: pure instrumentation. Implement §11 of the throughput-optimization handoff ONLY — split
> the single `agent` stage into per-call metrics and capture the agent vLLM server log, then run a
> 4B profile and produce the World A / World B verdict. Zero semantic change to rollout / reward /
> sampler / trainer.
> Hardware: 2×A6000 (48GB each) on the autodl CUDA box.

> What this is NOT:
> - Do NOT implement §5.1 (batched turn-boundary runner) — reverted, see §10 ADR-interim.
> - Do NOT implement §5.2–5.5 here (split reward limiter / NLI batching / vLLM serving args) — out
>   of scope, already deprioritized (note 022 §3.4: sim+reward+NLI <4% of busy-time).
> - Do NOT change concurrency, K, GROUPS_PER_STEP, reward formula, or sampler semantics.

> Background reading (do not re-derive):
> - `handoff/handoff-phase6-grpo-rollout-throughput-optimization-20260625.md` §11 + §12 ADR-interim
>   (the only sections of that doc that apply here).
> - `docs/experiment-notes/022-phase6-rollout-throughput-bottleneck-diagnosis-and-levers.md` §2–§3
>   (the decisive data: agent = 98% busy-time but GPU1 idle 63% of rollout; root = serial 8-turn +
>   completion long tail).
> - `handoff/handoff-phase6-4b-agent-sft-vs-8b-eval-comparison-20260629.md` §9 (4B ADOPTED).

---

## 0. Why this handoff exists (one screen)

Phase 6 rollout wall time is dominated by the agent stage, but the agent GPU sits idle 63% of the
rollout phase (note 022 §2.2). The previous `agent` busy-time bucket conflates everything — client
queue, HTTP, vLLM server queue, prefill, decode, LoRA hot-switch, retry — so we cannot tell a cheap
config/serving bug from the fundamental serial+tail structure. §11 prescribes one bounded
instrumentation pass to separate them, and the World A / World B verdict decides whether a free ~2×
fix exists before any further throughput investment. **This instrumentation was specified in §11
but never implemented** (code grep for `agent_call_count` / `agent_latency` / `inflight_at_submit` /
`agent_vllm_server.log` returns nothing). The §11 verdict has therefore never been produced.

Critical premise change since §11 was written: the agent base is now **Qwen3-4B**
(`merged_4b_ckpt720`), not 8B. The original note-022 diagnosis was on 8B. The profile and verdict
must be produced on the 4B agent — the long-tail shape, drop rate, and concurrency-collapse point
all change with model size.

---

## 1. Hard constraints

Do not change:
```
rollout semantics (turn order, observation/tool message shape, ART Choice/logprob preservation)
reward formula / NLI / adjudicator semantics
sampler / variance-aware filter / boundary canary behavior
trainer / GRPO loss / KL settings
GROUPS_PER_STEP (8), GROUP_SIZE_K (8), AGENT_MAX_CONCURRENT_REQUESTS (64)
max_turns (8), AGENT_MAX_TOKENS
```

Do not:
```
resurrect the batched turn-boundary runner (§5.1, reverted)
change vLLM serving args as part of this task (that's §5.5, separate)
attempt any throughput optimization — this is measurement only
```

All instrumentation must be additive and default-on but cheap. If a metric cannot be collected
without changing semantics, skip it and record the gap.

---

## 2. Two roles

This handoff is split across two agents:

```
Role A — Dev-machine agent : writes the instrumentation code + tests, commits to the branch,
                             hands a runnable revision to Role B. Never runs on the CUDA box.
Role B — CUDA-server agent : pulls Role A's revision, launches a ≥2-step 4B run, collects the
                             agent vLLM log + per-step metrics, writes the World A/B verdict.
```

Role A and Role B communicate via this branch's git revision (Role A commits, Role B checks out).
Do not exchange code out-of-band.

---

## 3. Role A — Dev-machine agent (write code + tests)

### 3.1 Deliverable 1 — agent per-call metrics

Around the two `await client.chat.completions.create(...)` calls in `phase6/art/rollout.py`
(currently lines ~155 and ~167 — re-confirm before editing), record per call and aggregate per
train step into the existing `StageBreakdown` accumulator in `phase6/art/stage_timing.py`.

Per-call fields to record:
```
agent_call_count
agent_latency_p50 / p90 / p99            (per-call wall, seconds)
agent_prompt_tokens_sum                  (usage.prompt_tokens; fallback to token-id/len estimate if usage absent)
agent_completion_tokens_sum              (usage.completion_tokens)
agent_time_per_completion_token          (decode proxy = sum latency / sum completion tokens)
agent_time_per_prompt_token              (prefill proxy = sum latency / sum prompt tokens)
agent_inflight_at_submit                 (live agent coroutines when the create() call starts)
agent_inflight_at_return                 (live agent coroutines when the create() call returns)
```

Implementation notes:
- `agent_inflight_*` needs a shared int counter incremented before / decremented after the
  `create()` await, on the rollout event loop (single loop, no lock needed).
- `prompt_tokens` / `completion_tokens` come from the OpenAI usage payload. If usage is absent,
  fall back to `len(choice token ids)` / the message token estimate used elsewhere in the repo.
- Keep these additive to `StageBreakdown` so val/train accumulators stay isolated (do not mix val
  per-call samples into the train summary, and vice versa).
- Add a new sub-accumulator (e.g. `AgentCallStats`) holding the latency samples list + token sums +
  inflight samples; compute p50/p90/p99 at summary time, not per call (avoid sorting on the hot
  path if the sample count is large — reservoir or streaming-quantile is acceptable but not
  required at this scale).
- Emit on the existing per-step stage summary line (extend `summary_line()`) AND as wandb metrics
  under the same `rollout_stage/*` prefix used by the current `PHASE6_STAGE_BREAKDOWN` output.

### 3.2 Deliverable 2 — capture the AGENT vLLM server log (current gap)

Today only `sim_vllm_server.log` is captured (`phase6/art/minloop_launcher.py:182`, sim subprocess
pattern in `phase6/art/sim_server.py:116-120`). The agent vLLM subprocess is launched **inside
ART's backend** via `register_model_with_backend` (`phase6/art/model_config.py:251`) / ART
`LocalBackend`, and its stdout/stderr is not persisted — this is the biggest blind spot.

Wire it so the agent vLLM process log is tee'd to `logs/agent_vllm_server.log` under the run dir.
We specifically need its periodic vLLM scheduler line:
```
Running reqs
Waiting reqs
Avg prompt throughput (tok/s)
Avg generation throughput (tok/s)
GPU KV cache usage (%)
Prefix cache hit rate (%)
LoRA adapter load / hot-switch events (if exposed)
```

Approach (pick whichever is least invasive, do NOT fork ART training semantics):
1. Preferred: if ART exposes a log-path / stdout-redirect hook on `LocalBackend` or the vLLM
   engine args (check the installed ART version's `src/art/local/` for a log/stdout kwarg), pass
   the run-dir `logs/agent_vllm_server.log` path through `register_model_with_backend` /
   `Phase6BackendConfig`.
2. Fallback: if no hook exists, wrap the subprocess ART spawns (or the process group) so its
   inherited stdout/stderr is tee'd to the log file. Keep this best-effort and clearly commented;
   do not change which model/adapter is served.
3. Ensure the log path is under `$RUN_DIR/logs/` (the launcher already creates that dir, see
   `scripts/phase6_full_grpo.sh:24`) and is printed at startup so Role B can find it.

### 3.3 Deliverable 3 — tests

Add/extend tests so the instrumentation is covered without needing the CUDA box:
- A unit test for the new `AgentCallStats` accumulator (p50/p90/p99 correctness on a known sample
  list; inflight counter inc/dec; token-sum / time-per-token math).
- A unit test asserting the per-call wrapper records one sample per `create()` call and does not
  change the trajectory/Choice payload returned (use a mocked client).
- Assert the existing rollout tests still pass (no semantic regression): run the phase-6 rollout
  unit tests under `tests/phase6/`.
- If feasible without the box: assert the agent-log-path wiring is exercised in a smoke/launcher
  unit path. If not feasible, record this as a gap for Role B to verify at runtime.

### 3.4 Acceptance for Role A

```
agent per-call metrics implemented and aggregated into StageBreakdown + summary_line + wandb
agent_vllm_server.log capture wired through the launcher/backend path
unit tests pass locally (no CUDA); existing rollout tests green
no semantic change to rollout / reward / sampler / trainer (diff is instrumentation only)
code committed to the working branch with a clear commit message
hand off the commit SHA to Role B
```

Do not run the CUDA training in Role A. Do not change `MERGED_AGENT` defaults in the scripts —
Role B sets that at launch.

---

## 4. Role B — CUDA-server agent (run the 4B profile + verdict)

### 4.1 Preconditions

- Use Role A's committed revision (check out the SHA Role A hands over).
- Agent base = the adopted 4B checkpoint: `MERGED_AGENT=/root/autodl-tmp/checkpoints/agent_sft/
  qwen3_4b_lora_r128/merged_4b_ckpt720` (from the 4B SFT handoff §9.6). Override the default in
  `scripts/phase6_full_grpo.sh` (which still defaults to the 8B merged checkpoint) via env.
- 2-GPU topology unchanged: trainer=GPU0, agent policy vLLM=GPU1, simulator=GPU0
  (`SIM_GPU_UTIL=0.25`), NLI per existing config. Do NOT change placement for this run.
- Keep `PHASE6_LEGACY_ROLLOUT=1` (legacy per-rollout path — the batched runner is reverted).
- `PHASE6_STAGE_BREAKDOWN` is default-on; confirm it stays on.

### 4.2 Launch a ≥2-step run

Run a short 4B GRPO run (≥2 train steps, ideally 3–5 so step-boundary LoRA-reload behavior is
visible). Example (adapt to the actual launcher your box uses):
```bash
RUN_DIR=/root/autodl-tmp/runs/phase6_agent_stage_instr_4b_$(date +%Y%m%d_%H%M%S) \
MERGED_AGENT=/root/autodl-tmp/checkpoints/agent_sft/qwen3_4b_lora_r128/merged_4b_ckpt720 \
PHASE6_LEGACY_ROLLOUT=1 \
bash scripts/phase6_full_grpo.sh
```
Record the `RUN_DIR` for the verdict report.

### 4.3 Collect

After the run, confirm these exist under `$RUN_DIR`:
- `logs/agent_vllm_server.log` — must contain the periodic vLLM scheduler lines (Running/Waiting
  reqs, prompt/generation throughput, KV cache usage, prefix-cache hit rate, any adapter-load
  events). If the log is empty or missing the scheduler lines, that itself is a finding — record it
  and do not fake the verdict.
- The per-step stage summary line(s) including the new agent per-call metrics
  (`agent_call_count`, `agent_latency_p50/p90/p99`, token sums, time-per-token, inflight-at-submit/
  return).
- The corresponding `rollout_stage/*` wandb metrics (or the local wandb run dump if offline).

### 4.4 Apply the §11.3 decision rule — produce ONE written verdict

Read the agent vLLM log + per-call metrics and classify into exactly one world, quoting the
deciding signal:

```
World A — config/serving bug (CHEAP fix, zero semantic risk, worth doing):
  - Running stays 0-2 in step 1+               → request entry / serving / LoRA path
  - Waiting high but GPU util low               → scheduler / chunked prefill / KV config
  - Prefix cache hit rate ~0 in step 1+         → adapter reload wipes cache every step  ← PRIMARY HYPOTHESIS
  - adapter load events on each step boundary blocking submits

World B — fundamental serial + tail (NOT worth deep infra at 2-GPU scale):
  - Running high but tok/s low                  → model/LoRA serving perf (borderline)
  - Running=0 most of rollout + long tail       → structural completion skew (matches note 022 §2.3)
```

The single most likely World-A signal to check first: **does `Prefix cache hit rate` drop to ~0 in
step 1+ after the LoRA adapter reload?** (each train step loads a new adapter; if that wipes the
prefix cache, every turn re-prefills full history — a config-level fix, not an infra rebuild).

### 4.5 Deliverable — verdict report

Write a short report file under `phase6/runs/` (or `docs/experiment-notes/`) named
`phase6_agent_stage_instr_4b_<timestamp>/verdict.md` containing:
```
1. Run provenance: RUN_DIR, commit SHA from Role A, MERGED_AGENT path, steps run, GPU topology.
2. Agent vLLM log excerpt: quote the scheduler lines for step 0 and step 1+ (Running/Waiting,
   prompt+gen tok/s, KV cache %, prefix-cache hit rate %, adapter-load events).
3. Per-call metrics table: agent_call_count, latency p50/p90/p99, prompt+completion token sums,
   time-per-token, inflight-at-submit/return, per step.
4. Verdict: World A or World B (exactly one), with the deciding signal quoted.
5. If World A: the specific config/serving fix to attempt next (do NOT implement it in this
   handoff — record only).
6. If World B: confirm this means strict-on-policy rollout cost is largely irreducible here
   without a semantic (async) or paradigm (turn-reduction) change; the next decision is whether
   wall/step fits the experiment budget (per note 022 §6.3 / survey §5).
```

### 4.6 Acceptance for Role B

```
≥2-step 4B run completed with Role A's revision
logs/agent_vllm_server.log captured and non-empty (scheduler lines present, or gap recorded)
per-step agent per-call metrics present in summary line + wandb
verdict.md written with a single World A or World B call + quoted deciding signal
NO semantic change made on the box (instrumentation only; if anything was hot-patched, revert)
run artifacts saved; RUN_DIR + verdict path reported back
```

---

## 5. What happens after this handoff (record only, do not do here)

```
World A → a follow-on handoff implements the specific config/serving fix (prefix-cache /
          LoRA-reload / scheduler / chunked-prefill), then re-profiles to confirm the gain.
          Potentially a free ~2× stacked on top of the 4B ~1.5×.
World B → stop infra optimization. Decision becomes: does wall/step fit the experiment budget?
            yes → run strict 4B GRPO as-is (the §9.8 follow-on from the 4B SFT handoff).
            no  → stand up PipelineTrainer(max_steps_off_policy=1) + CISPO/GSPO as a research
                  branch (survey §5, note 022 §6.3). Start at k=1, never k≥2.
```

Neither branch is started inside this handoff.

---

## 6. Quick reference — code anchors (verified 2026-07-01)

```
phase6/art/rollout.py:155, :167    two await client.chat.completions.create(...) calls to wrap
phase6/art/stage_timing.py         StageBreakdown accumulator (extend with AgentCallStats)
phase6/art/minloop_launcher.py:182 sim_vllm_server.log path (pattern to mirror for agent log)
phase6/art/sim_server.py:116-120   sim subprocess stdout->log (reference pattern)
phase6/art/model_config.py:251     register_model_with_backend — agent vLLM launch entry point
scripts/phase6_full_grpo.sh:24     creates $RUN_DIR/logs/ (agent log target dir)
scripts/phase6_full_grpo.sh:41     MERGED_AGENT default (still 8B — Role B overrides to 4B)
```
