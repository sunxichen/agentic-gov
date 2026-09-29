# P5-T4 W1 — E1 step-100 frozen-dev look freeze (CPU-only) — report

```
STATUS: DONE
FREEZE_SHA: 59c08f963d2f7c7c528a67a99346e67f9d1c139b6a869c546388067b3d70d7f8
SCHEDULE_SHA: 458310789ada2f2fb57cb0ab1e6d0b19fa4bbdab1af3460a4af9d3a8acd4b618
PACKET_SHA_USED: f6122fde234c6d2ba227466588829bd3f3fdb831ed396bafb9a379814e129ffb
PYTEST: 16 passed
VERIFY: PASS
```

The step-100 300-dev × K=8 paired look input surface is frozen: 300-row dev
skeleton, 2,400-row episode schedule with **consumed** per-request seeds, the
K8 → `p5_t4_look_delta` aggregator (any-of-8 HV/format gates), and byte-replay
`verify`. All work was CPU-only in this worktree.

## 1. Commands run (worktree root)

```
python -m phase6.plan030_p5_t4_look_freeze build    # FROZEN
python -m phase6.plan030_p5_t4_look_freeze verify   # VERIFY_PASS
pytest -q tests/unit/test_plan030_p5_t4_look_freeze.py   # 16 passed
ruff check phase6/plan030_p5_t4_look_freeze.py tests/unit/test_plan030_p5_t4_look_freeze.py  # pass
mypy --strict phase6/plan030_p5_t4_look_freeze.py tests/unit/test_plan030_p5_t4_look_freeze.py  # pass
# extra proof that the frozen monitor consumes the fixture (--no-write):
python -m phase6.plan030_p5_t4_monitor analyze-looks --looks-dir phase6/artifacts/plan030_p5_t4_look_evidence --no-write
# -> ANALYZED, looks: 1 (step 100, full panel accepted)
```

## 2. Shas

| item | sha256 |
|---|---|
| freeze.json `self_sha256` (FREEZE_SHA) | `59c08f963d2f7c7c528a67a99346e67f9d1c139b6a869c546388067b3d70d7f8` |
| freeze.json file bytes | `138a605563d21aab4d20e26338f1e07d102cccf03fdf3f2cc80bf6b1c6f28598` |
| dev_skeleton.jsonl | `c991aeaed07e0045c7d959016700cd2ce685d78bb8ea7723cbc4a780abb022c2` |
| episode_schedule.jsonl (SCHEDULE_SHA) | `458310789ada2f2fb57cb0ab1e6d0b19fa4bbdab1af3460a4af9d3a8acd4b618` |
| synthetic_look100.jsonl | `8865ef958d88cef874010b82168be6d19ed4354d600e938d21cb5dfe7e0a0e24` |
| request_packet.json (computed, not hand-copied) | `f6122fde234c6d2ba227466588829bd3f3fdb831ed396bafb9a379814e129ffb` |
| tasks.jsonl (pinned, re-verified) | `8fbc21c18950396934cf918f11240436d171601b36d856e2bda2ee09c3191825` |
| membership_manifest self_sha256 (recomputed) | `576ed447c4b8688b1ebec5a93fa95d205f998f6c3814c3966e5332de98227281` |

## 3. Files written (all new paths)

- `phase6/plan030_p5_t4_look_freeze.py` — freeze module (`build` / `verify` CLI)
- `phase6/data/plan030_p5_t4_look_v1/dev_skeleton.jsonl` — 300 rows
- `phase6/data/plan030_p5_t4_look_v1/episode_schedule.jsonl` — 2,400 rows
- `phase6/data/plan030_p5_t4_look_v1/freeze.json` — freeze identity + all pins
- `phase6/artifacts/plan030_p5_t4_look_evidence/distribution_report.json`
- `phase6/artifacts/plan030_p5_t4_look_evidence/seed_uniqueness_report.json`
- `phase6/artifacts/plan030_p5_t4_look_evidence/synthetic_look100.jsonl` — 300 step-100 rows
- `phase6/artifacts/plan030_p5_t4_look_evidence/verify_report.json`
- `phase6/artifacts/plan030_p5_t4_look_evidence/raw_episodes/arm_ckpt720_episodes.jsonl` + `arm_0100_episodes.jsonl` (synthetic placeholders, §3.2 "另存")
- `tests/unit/test_plan030_p5_t4_look_freeze.py` — 16 tests
- this report

## 4. Frozen facts (asserted fail-closed by build + verify)

- Skeleton: 300 dev rows, 12 cells × 25, 100 per terminal, 199 families,
  0 holdout, 0 `gradient_eligible`; `may_enter_gradient_source` carries the
  membership flag but `split="dev"` never enters the gradient.
- Schedule: exactly 8 `rollout_index` per task; `episode_seed_sha256` unique
  2,400/2,400 (and `seed_int` 2,400/2,400 unique); every row
  `sampling_claim="P5_T4_LOOK_SEED_CONSUMED_PER_REQUEST"`,
  `status="LOOK_EPISODE_PENDING_NOT_EXECUTED"`, `attempt=0`.
- Seed material (per brief §3.1, `\n` join, no trailing newline):
  `p5-t4-e1-step100-devlook` / `<packet_sha256>` / `<task_id>` / `<rollout_index>` / `attempt=0`.
  `seed_int = int(sha256[:16], 16) % (2**31 - 1)` — identical to
  `plan030_p3_seeded_runtime.seed_int_from_episode_seed_sha256`.
  look_step / checkpoint ids / arm names are excluded, so both arms bind the
  same seeds (single shared table; cross-arm sameness is by construction).
- Aggregation: `p = n_strict_success/8`, `pass_at_8`, `success_count ∈ 0..8`,
  any-of-8 `hv_gate`/`format_gate` → monitor `hv`/`format_failure` (0/1);
  `hv_rate`/`format_rate` are 8-episode means kept report-side only. Missing /
  invalid / judge-infra / non-finite episode → task rejected (fail-closed,
  denominator never changed).
- Pairing: `delta = p_candidate − p_baseline`, only `look_step=100` rows
  emitted (no step-0 delta rows), `hv`/`format_failure` from the 0100 arm,
  `checkpoint_id="0100"`, `is_terminal=False`, `r3_r4_jra_clean=False`,
  `atomic_hash_bound=False`.
- Freeze JSON declares: no holdout, no gradient, topology per brief §2.10
  (GPU0 frozen-sim-only util 0.50; GPU1 agent dense vLLM util 0.70 conc 64;
  one arm at a time; 0100 merge-to-dense with no fallback to 720; NLI CPU;
  adjudicator remote — identity only), shared seed table, seeds consumed via
  `bind_look_episode_seed(row) → SamplingParams.seed`, 0100 serving form
  offline merge-to-dense, `baseline_pin=ckpt720_K8_frozen_task_episode_seeds`
  (from `R2_CONTRACT["baseline"]`).

## 5. Tests (16 passed, covers all 11 required areas)

1. 300 / 12×25 / 100 per terminal / 0 holdout / 0 gradient-eligible
2. 2,400 rows, exactly 8 `rollout_index` per task
3. seed determinism + cross-arm identical + task/index sensitivity
4. seed material excludes look_step / checkpoint ids / arm
5. `bind_look_episode_seed` == int31 contract (incl. known values 0 / 3 / 200431806)
6. aggregate 8/8, 0/8, 4/8; missing 1 → raise; invalid / missing-field / non-finite → raise
7. any-of-8: 1/8 HV → `hv_gate=1`, 0/8 → 0, `hv_rate=0.125` sidecar
8. paired delta sign + arithmetic
9. 300 rows at step 100 pass monitor `_validate_look_row` + `_validate_full_panel` + `load_looks_from_dir`
10. verify replay passes; tampering one schedule row or one look row → verify fails
11. `is_terminal is False`, `r3_r4_jra_clean is False`, `atomic_hash_bound is False`
    (synthetic look rows and freeze.json eligibility)

## 6. Non-brief choices (documented)

1. `pair_arms_to_look_delta(..., require_full_panel=True)`: production build
   keeps the strict 300-task full-panel gate; the flag lets unit-level pairing
   tests exercise the arithmetic on 1-task dicts.
2. `aggregate_arm_k8` returns `hv_gate`/`format_gate` (brief §3.2 vocabulary);
   `pair_arms_to_look_delta` maps them to the monitor's `hv`/`format_failure`.
3. `seed_int_from_episode_seed_sha256` is implemented locally because
   `phase6.plan030_p3_seeded_runtime` imports `src/agentic_gov`, which is not
   installed in this CPU-only worktree; the local formula is the identical
   int31 contract (first 16 hex → int mod 2**31−1), documented in the
   docstring. `bind_look_episode_seed(row) → int` is exported for the driver.
4. Synthetic raw episodes are hash-derived (no PRNG state) so they are
   byte-replayable across hosts/Python versions; they live in
   `raw_episodes/` (a subdir, so the monitor's top-level `*.jsonl` glob only
   sees `synthetic_look100.jsonl`). The real driver overwrites them later.
5. Skeleton order = dev rows in membership file order; schedule order =
   skeleton order × rollout_index 0..7 (deterministic, pinned by file sha).
6. `verify_report.json` is (re)written by both `build` (self-check) and
   `verify`; it is excluded from byte-replay comparison (it records the
   replay result).
7. `freeze.json`'s `files` map excludes `freeze.json` itself (circular); its
   identity is the top-level `self_sha256` (FREEZE_SHA); file-byte sha listed
   above.
8. Two extra CLI smoke tests added beyond the 11 required areas.
9. The R2 baseline pin `ckpt720_K8_frozen_task_episode_seeds` (brief §2.3,
   "还没有文件，你来建") is delivered as the episode_schedule.jsonl seed table
   + the `look.baseline_pin` declaration in freeze.json — no extra file with
   that name was invented, since §4 enumerates the exact delivery paths.

## 7. Explicitly NOT done

- No look launcher / driver / `phase_look.py` / launch script (topology is
  identity-only in freeze.json).
- No GPU driver, no 0100 merge-to-dense implementation, no serving code.
- No commit / push / SSH / provider / GPU / training / eval.
- No writes to `plan030_p5_t4_contract.py`, `plan030_p5_t4_monitor.py`,
  `phase_e1.py`, `phase_d.py`, launchers, membership files, `src/**`.
- No holdout rows, no 0059/0060, no E2/T5 material; look is a dev-face
  monitor, not D-P5-2.
- No second seed formula, no any-of-8 change, no monitor 0/1 contract change,
  `atomic_hash_bound` stays false.
- Full test suite not run (brief: only the new test file).

Stopping here for orchestrator acceptance; W2 not started.
