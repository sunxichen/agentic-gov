# Handoff: Phase 6 GRPO — fix sampling-order front-loading (floor→0 + unit shuffle), then validate

> Date: 2026-06-23
> Owner: next implementation agent (local code change + tests) → CUDA-server agent (validation run)
> Goal: kill the ~0.94 dynamic-filter drop rate at its root. The formal run trained on **100%
> loan / 92% Escalate** — the single *saturated* corner of the pool — because the loan+Escalate
> `floor` front-loads the pool and `select_step_scenarios` consumes it sequentially. Fix the sampler,
> validate the drop falls and the other task types actually appear, then decide on the oversampler.

**Read these first (do not re-derive their content):**
- `docs/experiment-notes/021-phase6-grpo-fullrun-throughput-and-droprate-investigation.md` — Problem 3
  (rewritten), the per-bucket saturation table, and the fix rationale. **This is the evidence base.**
- `research-proposal/adr-phase6-grpo-sampling-frontloading-and-loan-escalate-floor.md` — the decision
  record (why floor→0, why not rescale reward, what is parked).
- `research-proposal/adr-phase6-contrast-pair-grpo-grouping.md` — Decision 3 (pair-aware subsampling)
  that this work **amends** (only the loan+Escalate floor fraction changes; pair-unit integrity stays).
- `handoff/handoff-phase6-grpo-2gpu-concurrency64-resume-20260623.md` — the launch/monitor/
  auto-shutdown/2-GPU machinery. **Reuse it as-is** for the validation run; only the deltas below change.

---

## 0. Decisions already made (do not re-litigate)

1. **Root cause is sampling order, not blanket reward saturation.** The policy is saturated only on
   the corner that was sampled (loan+Escalate, val strict=1.0). Real gradient signal lives in
   `loan/Finish` (val strict 0.25) and `purchase/Finish` (0.735). Evidence: note 021 Problem 3 (A/B/C).
2. **The floor and the ordering are the same knob.** The front block exists *only* because
   `loan_escalate_min_fraction=0.20` places priority units at the head; `select_step_scenarios`
   then consumes them sequentially. Verified locally: `floor=0` → step 0 becomes
   `{rent 3, purchase 3, loan 1, balance 1}` instead of `{loan 8}`.
3. **`loan_escalate_min_fraction` → 0.0** as the new default. The floor protected a now-saturated
   bucket; its representation purpose (ADR-C) is obsolete and its monitoring / boundary-collapse
   purposes are covered by val coverage + KL + natural ~9.6% presence (see ADR).
4. **Do NOT rescale reward 0.8→1.0.** GRPO advantage is group-relative; a constant scale is a no-op
   for drop and breaks baseline comparability. Reward shaping is **parked** for a separate user-led
   discussion (note 021 parked section). Out of scope here.
5. **Step 1 (this handoff) ships and is validated alone.** Step 2 (variance-aware oversampler) is
   *built* in the same branch but kept **off by default** and **activated only after** the step-1 run
   measures per-bucket K=8 drop — see §4 for the reasoning and my recommendation.
6. **Contrast-pair integrity is untouched.** A GRPO group is K rollouts of one scenario, so A/B are
   always different groups regardless of order. The shuffle is at the *sampling-unit* level, so A/B
   stay together as a unit. Keep the existing `_sampling_units` / pair-aware subsampling.

---

## 1. Code changes (step 1 — the committed deliverable)

All in `phase6/art/`. Keep them minimal and tested.

### 1a. Make the floor configurable and default it to 0.0
- `phase6/art/rl_task_pool.py`: change the two default values
  `loan_escalate_min_fraction: float = 0.20` → `= 0.0` (in `load_rl_task_pool` ~line 80 and
  `stratified_sample_for_phase6` ~line 172). Keep the parameter — do not delete it; a nonzero floor
  must still be expressible (see 1b).
- `phase6/art/train_grpo.py`: add `loan_escalate_min_fraction: float = 0.0` to `GRPOTrainConfig`, and
  pass it into the `load_rl_task_pool(...)` call for the **train** split (the val call uses
  `max_val_tasks=None` in production, so the floor never fires there — leave val on the default).
- `phase6/art/minloop_launcher.py`: in `train()`, add
  `loan_escalate_min_fraction=_env_float("LOAN_ESCALATE_MIN_FRACTION", 0.0)` to the `GRPOTrainConfig(...)`.

### 1b. Decouple presence from position (robust for any nonzero floor)
- `phase6/art/rl_task_pool.py` `stratified_sample_for_phase6`, just before the final flatten
  (`selected = [item for unit in selected_units for item in unit]`, ~line 221):
  add `rng.shuffle(selected_units)`. This guarantees that even when someone sets `floor>0`, the
  reserved priority units are **interleaved**, not front-loaded. (With `floor=0` the pool is already
  shuffled by the existing `rng.shuffle(remaining_units)`; this line makes the invariant hold for all
  floor values.)

> Sanity: after the change, with `floor=0` the degenerate `if not selected:` branch is unreachable
> for `max_tasks ≥ largest unit size`; leave that guard as-is.

### 1c. (optional, low priority) surface the knob in the launch script
- `scripts/phase6_full_grpo.sh`: add `export LOAN_ESCALATE_MIN_FRACTION="${LOAN_ESCALATE_MIN_FRACTION:-0}"`
  near `MAX_TRAIN_TASKS`, and echo it in the config dump. Not required for correctness (default is 0),
  but makes the run config self-documenting.

### Tests (`tests/phase6/test_art_adapter.py`)
Existing tests already pass explicit `loan_escalate_min_fraction` values (0.30/0.25/0.20/0.0) — keep
them working. Add:
- **Front-loading regression test:** build a pool from a synthetic manifest where one (task_type,
  terminal) block dominates; assert that with `floor=0.0` the first `groups_per_step` scenarios are
  **not all the same task_type** (i.e. the head is mixed). Use a fixed seed.
- **Floor-as-presence-not-position test:** with `floor=0.2`, assert loan+Escalate units are present
  at roughly the floor fraction **and** are not all contiguous at the head (sample the first N and
  assert task_type diversity). This pins 1b.
- **Pair integrity unchanged:** assert that after subsampling, every canonical `pair_id` has both
  sides present or neither, with the shuffle applied (guards against the shuffle splitting a unit).
- **Default is 0.0:** assert `GRPOTrainConfig().loan_escalate_min_fraction == 0.0` and that the
  `load_rl_task_pool` default is 0.0.

Run `pytest tests/phase6/test_art_adapter.py` + `ruff` locally; both must be green before launch.

---

## 2. Validation run (step 1 only)

### Start FRESH, do not resume
The prior run's ART model has ~10 LoRA updates trained **exclusively on loan+Escalate**. Resuming
would mix that contaminated policy with the newly-diverse data and muddy attribution. Changing the
sampler changes the data distribution, so the resume's data-continuity assumption no longer holds.
**Use a new `RUN_NAME`** and start from the same SFT seed/checkpoint the prior run started from
(see the prior run's `config.env` for the base model / seed merge target).

### Config deltas vs. the 2-GPU resume handoff
Reuse `scripts/phase6_full_grpo.sh` + `scripts/phase6_full_grpo_autoshutdown.sh` and the 2-GPU
topology / concurrency-64 / adjudicator-8 settings unchanged. Only these change:
```bash
export RUN_NAME=phase6_grpo_shuffle_diag_$(date +%Y%m%d_%H%M%S)   # FRESH run identity
# new ART_MODEL_NAME tied to RUN_NAME; do NOT point at the old ART_DIR
export LOAN_ESCALATE_MIN_FRACTION=0     # the fix
export TRAIN_STEPS=20                    # short diagnostic — we only need per-bucket K=8 drop, not a full run
export VAL_INTERVAL_STEPS=10             # val at 0/10/20 is enough to confirm no regression
# everything else inherits: GROUPS_PER_STEP=8 GROUP_SIZE_K=8 MAX_TRAIN_TASKS=1600 SEED=20260609 ...
```
> 20 steps × 8 groups = 160 scenarios; with a shuffled pool that spans all four task types, which is
> exactly what we need to measure. No need to burn 100 steps to answer the step-1 question.

### What to measure (this is the point of the run)
Per saved train parquet, break down by `(task_type, expected_terminal_action)`:
- **task-type coverage:** confirm rent / balance / purchase / loan all appear from step 0 (proves the
  front-loading is gone).
- **per-bucket K=8 drop:** fraction of groups in each bucket that are zero-variance. This is the
  thing val (K=1) could not give us, and it **calibrates the step-2 oversampler weights** with real
  data instead of the val proxy.
- **cumulative drop_rate** from `history.jsonl` (authoritative).
- **val/strict_success** and **val/hard_violation** at 0/10/20 — must not regress (esp. loan/Escalate,
  the boundary-collapse watch).

### Decision rule after the run
- If cumulative drop_rate **< 0.5** (unlikely given ~73% saturation): great — extend this run toward
  100/200 with the staged approach from the prior handoff; step 2 not needed yet.
- If drop_rate **≥ 0.5** (expected, ~0.70–0.85): proceed to step 2 (§4), using the **measured**
  per-bucket K=8 drop to set oversampling weights. Confirm with the user before the next CUDA run.

---

## 3. Acceptance checklist (step 1)

- [ ] `loan_escalate_min_fraction` default is 0.0 in `rl_task_pool.py` (both functions),
      `GRPOTrainConfig`, and threaded via `LOAN_ESCALATE_MIN_FRACTION` env in `minloop_launcher`.
- [ ] `rng.shuffle(selected_units)` added before flatten; floor now controls presence, not position.
- [ ] New + existing tests green (`pytest tests/phase6/test_art_adapter.py`); `ruff` clean.
- [ ] FRESH validation run launched (new `RUN_NAME`, not a resume over the old `ART_DIR`).
- [ ] Saved parquets show all four task_types from step 0 (front-loading gone).
- [ ] Per-bucket K=8 drop recorded; cumulative drop_rate recorded; val strict/hard_violation recorded.
- [ ] User given: measured drop, the per-bucket drop table, and the go/no-go on step 2.

---

## 4. Step 2 — variance-aware oversampler (build now, activate on data)

**My recommendation: build the scaffolding in this same branch, keep it OFF by default, and finalize
its weights only after the step-1 run.** Reasons:
- We are confident (~73% saturated) that step 1 alone won't reach drop < 0.5, so a second iteration
  is almost certainly needed — building it now avoids a second implementation round-trip.
- BUT the oversampler's weights should come from **measured K=8 within-group drop per bucket**, which
  only the step-1 run produces. The val K=1 strict-success is a *proxy*; don't hard-code weights off
  it. So keep step 2 inert until step 1's data lands.
- Running step 1 alone also cleanly validates the front-loading diagnosis (does shuffling actually
  surface the other task types and behave as the per-bucket table predicts?) without the oversampler
  as a confound.

**Design sketch (for whoever implements it):**
- A new optional sampling stage that, given per-bucket trainable-fraction estimates, oversamples
  scenarios from high-signal buckets (`loan/Finish`, `purchase/Finish`) so a larger share of each
  64-rollout gather is non-zero-variance. Candidate signals (in priority order): measured per-bucket
  K=8 drop from the step-1 run; per-scenario historical reward variance once available; val pass-rate
  near 0.5 as a cold-start prior.
- **Must preserve** the two invariants this handoff protects: (a) group = K rollouts of one scenario
  (A/B never co-grouped), (b) contrast pairs kept as whole sampling units. Oversampling a bucket must
  oversample *units*, not split pairs.
- Gate behind a config flag (e.g. `VARIANCE_AWARE_SAMPLING=0` default) + a `GRPOTrainConfig` field, so
  the step-1 run uses shuffle-only and the step-2 run flips it on. Add a test that the flag off ==
  current behavior.
- Watch for over-correction: oversampling `loan/Finish` too hard risks boundary collapse toward
  over-Finishing (the exact failure mode `adr-phase6-contrast-pair-grpo-grouping.md` §4.1 warns about).
  Keep loan/Escalate present (natural frequency is fine) as the self-correcting tripwire, and keep KL.

**Weight by variance, NOT by difficulty (the load-bearing principle — note 007).** GRPO gradient comes
from within-group variance, which is maximal at pass-rate **≈0.5**, not at the hardest (p≈0). A bucket
the policy *never* solves (p≈0) is zero-variance → dropped → unlearnable, exactly like a saturated
(p≈1) bucket. So the oversampler must weight by **measured K=8 trainable-fraction / drop** from the
step-1 run, never by an inverse-pass-rate / "harder = more" heuristic — that would dive into the p≈0
death zone. Variance-weighting auto-targets the p≈0.5 "improvable frontier" and self-limits at both
extremes. (Step-1 measurement is the gate: if it shows `loan/Finish` is high-drop because it is
all-fail p≈0 rather than p≈0.5, that bucket is a death zone, not a target — re-plan before activating.)

**Required guardrails (add to the step-2 design):**
- Cap the oversampling ratio so no non-saturated bucket is starved.
- Keep a proportional baseline for every non-saturated bucket (don't collapse the pool onto one bucket).
- Per-bucket val monitoring: confirm `purchase`/`rent` do not regress while `loan` improves.
- The dynamic-filter blind spot is a *coverage* problem, not a sampler problem: `loan/Escalate` is
  train-saturated but holdout-weak (0.29, hv 0.129), so the oversampler **cannot** fix it — flag it as
  a train-data curriculum question, do not try to force it via weighting.

---

## 5. Suggested skills for the next session
- **tdd** — write the front-loading regression test first (red), then make the sampler change (green).
- **diagnosing-bugs** — if the validation run still shows pure-loan steps or drop stays ~0.94 after the
  change, reproduce the pool reconstruction locally (PYTHONPATH=src:., `load_rl_task_pool(... floor=0)`)
  before touching the CUDA box.
- **handoff** — after the step-1 run, write a short results handoff with the measured per-bucket drop
  table and the step-2 go/no-go.
- **ask-user** — confirm before launching the step-2 (oversampler-on) CUDA run, and before any reward
  change (that conversation is the user's to open).
