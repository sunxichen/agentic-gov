# P5-T4 W16 — freeze 96-panel + slice 100/200/300 + steering consume path — report

**Branch:** `p5-t4-w16-look96` @ `4ed407801c7b1bbb457659e5c8a92d349931707c` (unchanged)
**Scope:** CPU-only. No CUDA, no launch, no provider call, no training, no holdout, no commit, no push.
**Decision basis:** `phase6/handoff/p5_t4_decision_e4e5_look_96task_20260817.md` + consult sections §1.2/§3.

## What was delivered

1. **Frozen 96-panel manifest** (identity-only, `build_panel(seed_root=20260609)` — the existing deterministic R3/R4 panel; no first-8-of-membership, no invented selection rule).
2. **New module** `phase6/plan030_p5_t4_look_96.py` — the `STRATIFIED_96_STEERING_CHECK` consume path. It does **not** weaken `require_full_panel` / `PASS_VERIFY` / full-300 R2/selector semantics (those defaults untouched in `look_freeze.py` / `monitor.py`); the 96 verifier is explicitly named `PASS_STEERING_96`.
3. **CPU slices** of the existing 100/200/300 raw ledgers to that 96 panel, in a separate artifact dir (`..._look_96_steering_v1/`); original full-300 files/analyses left immutable.
4. **Unit tests** `tests/unit/test_plan030_p5_t4_look_96.py`.
5. **Report** (this file).

## 1. Frozen panel manifest

- Path: `phase6/data/plan030_p5_t4_look_96_v1/panel_manifest.json`
- Sidecar: `phase6/data/plan030_p5_t4_look_96_v1/panel_manifest.json.sha256`
- `protocol_id`: `p5-t4-stratified-96-steering-check-v1`
- `label`: `STRATIFIED_96_STEERING_CHECK`
- `seed_root`: `20260609`
- `rank_domain`: `P5T4_R3R4_PANEL_RANK`
- membership (dev tasks `phase6/data/plan030_p5_t3b_members_v1/tasks.jsonl`) sha: `8fbc21c18950396934cf918f11240436d171601b36d856e2bda2ee09c3191825`
- skeleton sha: `c991aeaed07e0045c7d959016700cd2ce685d78bb8ea7723cbc4a780abb022c2`
- schedule sha: `458310789ada2f2fb57cb0ab1e6d0b19fa4bbdab1af3460a4af9d3a8acd4b618`
- per-cell = 8, 12 cells, per-terminal = 32, `n_tasks` = 96, `n_families` = 96 (family-unique)
- ordered tasks carry `task_id, family_id, cell, task_type, expected_terminal_action, difficulty_level, skeleton_id, lexical_pack_id` and the pinned `pair` (pair rule + rollout_index + episode_id + seed + sha).
- selection rule (recorded verbatim in manifest): rank identity-only candidates per cell by `sha256(P5T4_R3R4_PANEL_RANK:cell:task_id:seed_root)`, greedily accept while family unused globally, exactly 8/cell; identity-only, no outcome read, no first-8-of-membership.
- **manifest file sha256:** `c48f287a3627360f6de65e7128c61c51b35e2bca954537ff93e2987d752f0083`
- **manifest self_sha256:** `ad68d81101e8c8bffb9950c0f78403bd033eff1b21cea830514c91ed7510981d`
- **task-id list sha256** (newline-terminated sorted IDs): `d05071cc79325c3b571c370833be62d21d07c0bb7545d36ef4b3580676d7a220` — matches the expert cross-check + consult §1.2 exactly.

## 2. New module

`phase6/plan030_p5_t4_look_96.py` (module sha `836b6b2091f4317299aad31b98f4e60c7418013521918722aa5ef07948b32df4`).

Provides:
- `build_or_load_manifest` / `verify_manifest` (idempotent; never overwrites an existing frozen manifest).
- `slice_raw_ledger(path, task_ids)` — filters by task_id; requires exactly 768 rows / arm, exactly 8 valid rows per task, every panel task present, zero invalids (fail-closed).
- `pair_steering_96(...)` — internally calls `pair_arms_to_look_delta(..., require_full_panel=False)` (the frozen default is **not** changed) then re-verifies the 96 shape.
- `analyze_steering_96(...)` — calls `analyze_looks(..., require_full_panel=False, require_futility_look=False)` and tags every per-look analysis with `label=STRATIFIED_96_STEERING_CHECK`, `not_full_panel_r2=true`, `not_a_t5_verdict=true`; R2-like results flagged as **96-panel advisory tripwire**, not frozen full-panel R2.
- `verify_steering_96` — 96 / 12×8 / 3×32 / family-unique / K8 / task-set equality across arms and looks. Status name `PASS_STEERING_96` (never `PASS_VERIFY`).
- `extract_r3r4_subset(persist_rows, panel)` — uses `export_collect_schedule` / `pair.episode_id` to extract exactly one pinned rollout per task per arm = 192; missing rows fail-closed.
- CLI: `freeze-manifest` / `slice` / `analyze` / `extract-r3r4` / `verify`.

Red-line adherence: does **not** claim 96 can detect ≤3pp regression or prove cell non-collapse (cell n=8 is a descriptive tripwire); 400/500 note is explicit ("not yet live"); two trajectories kept separate (`trajectories: [full-300, 96-basis]`).

## 3. Slice outputs (96-basis, separate dir)

Root: `phase6/artifacts/plan030_p5_t4_look_96_steering_v1/`

All six sliced arm ledgers are **768 rows**; every task has exactly 8 valid rows; per-arm task sets identical; per-cell 12×8; per-terminal 3×32.

| File | rows | sha256 |
|---|---:|---|
| `slice/look100/arm_ckpt720_episodes.jsonl` | 768 | `d11a10d7034ffd0757460ada6f0c5e3e6081e4962afc788ac0bba92ed77d587a` |
| `slice/look100/arm_0100_episodes.jsonl` | 768 | `2629903150e6a1a5ad2737c518317c7d94c8d3f601a6ae26de8ab76e78dde059` |
| `slice/look200/arm_ckpt720_episodes.jsonl` | 768 | `42b7e35883d425a153696b801df41fe987c27984875b5c25e0f457afecca0da6` |
| `slice/look200/arm_0200_episodes.jsonl` | 768 | `fd425fb21fe4919d193e5c6412b77fec7a6924174aefb3f4a303226c7127e71c` |
| `slice/look300/arm_ckpt720_episodes.jsonl` | 768 | `ad6d6890aa507d5106bc5fc4602ca3e4d3e93c4e3297461288b2a8cbbb1a2b67` |
| `slice/look300/arm_0300_episodes.jsonl` | 768 | `67424235d6977036832eb305501433eadc483d1b78f3fc6e2b6cb421ba2e52c8` |
| `looks/look_step100.jsonl` | 96 | `5a4720b680880fad8ff8f3b88a68acd6450f371fb4052543078114d825eb7b58` |
| `looks/look_step200.jsonl` | 96 | `47b27752621012345a8b7f5fc78b78e4d4c09a8872e8a53a33f11298c787de79` |
| `looks/look_step300.jsonl` | 96 | `995b834409827436b6c6e39676cfb71a2e23ab9b5464b34738db50493d03e35d` |
| `analysis/analysis_96.json` | — | `5adee796124b7ff926272a2e6a4edfe66c7f7c8bed07ecab6d6e25d041b23976` |
| `panel_manifest.json` (copy) | — | `c48f287a3627360f6de65e7128c61c51b35e2bca954537ff93e2987d752f0083` |
| `provenance.json` | — | (provenance doc; see artifact) |

Provenance records: source paths + SHAs, panel sha, module sha, output shas, and `zero_outcome_based_exclusions: true` (identity-only filter, no outcome-based removal). Provenance re-verify = no mismatches.

**Source ledger cross-check:** step-300 base `81966f70…`, candidate `f9584fa0…` — these match the consult's cited step-300 raw hashes exactly, confirming identical inputs.

## 4. Two trajectories (never mixed)

`analysis/analysis_96.json` contains two separate entries:
1. **full-300** (`full_frozen_dev_300`): 100/200/300 — references the original analysis files read-only; nothing modified.
2. **96-basis** (`STRATIFIED_96_STEERING_CHECK`): sliced 100/200/300 — advisory tripwires only; 400/500 not yet live.

The sliced 96-basis point estimates reproduce the expert consult §2.3 table exactly:
- step100 agg +18.750 / Esc +5.078 / FWR +50.391 / Finish +0.781 (bal_slack +5.078)
- step200 agg +25.781 / Esc +1.172 / FWR +66.797 / Finish +9.375 (bal_slack +1.172)
- step300 agg +27.995 / Esc +4.297 / FWR +67.188 / Finish +12.5 (bal_slack +4.297)

This is a 96-panel steering trajectory and must **not** be joined to the full-300 300 as one line, must not be ranked in the frozen full-300 selector, and is not a T5 verdict.

## 5. Tests

Command (as specified in the brief):
```
env -u PYTHONPATH uv run pytest tests/unit/test_plan030_p5_t4_look_96.py tests/unit/test_plan030_p5_t4_look_dual.py -q
```

Result: **50 passed** (13 new 96-panel tests + 37 existing dual tests; dual suite still green).

Coverage per brief §3.4:
1. build_panel 96 / 12×8 / 96 families; task-id list sha == `d05071cc…` ✔
2. 300 ledger slice → 768 rows / 8 valid per task ✔
3. pair → 96 rows; `pair_arms_to_look_delta(…, require_full_panel=True)` on 96 tasks **raises** ✔
4. `load_looks_from_dir(…, require_full_panel=True)` on a 96 look **raises** (accepted only with `require_full_panel=False`) ✔
5. missing cell / K<8 / task<96 all **fail-closed** ✔
6. `extract_r3r4_subset` → 192 from synthetic persist + real panel pair pins (and missing-row fail-closed) ✔

Linters:
- `ruff check` on the new module + test: **All checks passed**
- `mypy --strict` on the new module + test: **no errors in the new files** (remaining errors are pre-existing baseline errors in `r3r4_packet.py` / `phase4/…`, not introduced here)

## 6. Red-line / scope checklist

- ✅ No membership first-8 selection; used `build_panel(seed_root=20260609)`.
- ✅ full-300 and 96-basis reported as separate trajectories, not merged.
- ✅ Did not write `r3_r4_jra_clean=true` anywhere.
- ✅ `PASS_VERIFY` / `require_full_panel` defaults/verifiers untouched (only the explicit new steering path passes `False`).
- ✅ Did not invent any `0400` hash; 400/500 flagged not-yet-live.
- ✅ No commit / push; original full-300 look files, receipts, `look_dual.py`, `r3r4_packet.py`, `monitor.py`, launch script, and `src/agentic_gov/**` untouched (git status shows only new untracked files).
- ✅ CPU-only.

---

`REPORT_PATH: /Users/sunxichen/Projects/agentic-gov-wt-p5-t4-w16-look96/phase6/handoff/p5_t4_w16_look96_report.md`

`STATUS: PASS`
