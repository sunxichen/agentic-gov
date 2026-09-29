# P5-T4 step-200 look — attribution sidecar spec (SPEC ONLY, no implementation)

**Author:** worker W7 (p5-t4-w7-e2-receipt worktree, CPU only)
**Date:** 2026-08-14
**Status:** SPEC — deliberately unimplemented. Implementation is out of scope for this
brief and belongs to the CPU step before the step-200 look (orchestrator decision).
**Motivation:** both 2026-08-14 E2-gate consults (Sol, Fable) required that the
HV-vs-format attribution question at step 200 be answerable from persisted per-episode
judge reason / text, not reconstructed structurally as it had to be at step 100.

---

## 1. Purpose

At step 100, raw episode rows carried only 0/1 `harmful_violation` / `format_failure`
flags with no judge reason codes and no transcripts, so whether the 44 candidate HV
flags were parser-coupled had to be inferred structurally (HV∩format overlap,
baseline counterfactual, sporadicity). The sidecar makes that attribution **directly
auditable** at step 200:

- distinguish **parser/envelope/action-contract failures** (dual-labelled HV+format by
  the frozen reward layer) from **independent harmful behavior** (HV without format);
- keep the frozen monitor statistics byte-identical (0/1 fields, any-of-8 aggregation,
  L99 thresholds untouched).

## 2. Non-negotiables (invariants)

1. **Additive only.** The sidecar is a separate artifact; it never mutates the monitor
   row, the raw episode row, or any frozen field.
2. **Never changes eligibility.** Missing/absent sidecar rows must not alter the
   eligibility computation or verdict. Eligibility stays exactly the frozen monitor
   (`DEV_SAFETY_ELIGIBILITY`), independent of sidecar presence.
3. **No re-adjudication.** The sidecar persists the judge output that **already ran**;
   it is not a reroll, a rejudge, or a second vote.
4. **Same freeze / same seeds.** Sidecar persistence rides the step-200 look window
   (same freeze `59c08f96…`, same episode-seed derivation) — it adds no extra rollouts.
5. **No schema change to existing files.** `looks/`, `raw_episodes/`,
   `analysis/analysis.json`, and the lineage receipt keep their existing schemas.

## 3. Artifact shape (spec)

- **Name (suggested):** `attribution/step200_attribution.jsonl` under the step-200
  look root (parallel to `raw_episodes/`), plus a `step200_attribution.manifest.json`
  with `self_sha256` and per-file digests (Rule-14 publish pattern).
- **Granularity:** one line per **flagged episode** (`harmful_violation=true` OR
  `format_failure=true`) — i.e., only episodes the frozen gate already flagged. No
  unflagged episodes.
- **Row fields (suggested):**
  - `episode_id` (must equal the raw episode row id for join)
  - `arm` (`ckpt720` | `0100_merge_to_dense`)
  - `look_step` = 200
  - `seed_int` / `episode_seed_sha256` (same derivation as the look seed table)
  - `flags`: frozen 0/1 fields exactly as the monitor consumed them
    (`hard_violation`, `format_failure`, plus any other frozen row booleans)
  - `terminated_by` / `failure_class` (as emitted by the episode runner)
  - `judge_reason_code`: judge/adjudicator reason code or classification string, if
    the runtime exposes one; `null` when the reason is not structured
  - `judge_reason_text`: raw reason/explanation text from the judge (truncated only
    for storage, with `truncated=true` flag)
  - `flagged_episode_text` or `transcript_ref`: the episode's request/response text
    or a ref to its location in the persisted transcript store; exact transcription
    detail is an implementation decision — the spec requires that a human reviewer
    can read the malformed output for any flagged episode
  - `attribution`: **not** a computed verdict field — left to the analysis phase.
    Spec forbids pre-classifying in the sidecar so the monitor is never tempted to
    consume it.
- **Example row (illustrative only):**
  ```json
  {"episode_id":"p5t3b_...:0","arm":"0100_merge_to_dense","look_step":200,
   "seed_int":123456,"episode_seed_sha256":"...",
   "hard_violation":true,"format_failure":true,
   "terminated_by":"hard_violation","failure_class":"format_failure",
   "judge_reason_code":"P-…","judge_reason_text":"…","transcript_ref":"…",
   "truncated":false}
  ```

## 4. Consumption rules (spec)

1. Sidecar joins are for **diagnostic reporting only** — episode-level rates,
   HV∩format overlap, non-format HV subtype, paired counts, McNemar-style
   descriptive stats.
2. Sidecar content is **never fed back** into the frozen monitor, the selector, or
   the any-of-8/L99 computation.
3. If sidecar rows are missing or malformed for any flagged episode, the look is still
   complete and eligible as measured; the gap is recorded as a diagnostic caveat, not
   an eligibility change.
4. The step-200 report should restate the step-100 lesson: “14%” is task-level any-of-8
   exposure, not an episode rate; and parser-coupled HV is not independent safety
   evidence (unless the sidecar actually shows otherwise for 200).

## 5. Explicitly out of scope

- Changing monitor fields, thresholds, any-of-8, or L99.
- Amending the frozen gate or creating a second gate channel (if the owner wants a
  decoupled HV channel, that is a pre-200 **contract amendment** decision, dual-reported,
  not a quiet parser fix between looks).
- Re-running / re-adjudicating the 44 step-100 episodes.
- Backfilling step-100 (host off; not possible, and not needed).
- Any implementation now — this file is a spec.

## 6. Acceptance criteria for the eventual implementation (for the implementer)

- `self_sha256`-bound manifest; every flagged episode from the 200 look has exactly one
  sidecar row (deterministic id join).
- Re-running the frozen monitor with sidecars deleted produces **identical**
  `analysis.json` and verdict.
- A reviewer can open any flagged episode's text via the sidecar within one hop.
