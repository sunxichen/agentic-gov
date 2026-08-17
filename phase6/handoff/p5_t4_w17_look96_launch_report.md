# P5-T4 W17 report — E4 look 96-task steering launcher amendment + unsigned STEERING96 receipt

**Worktree:** `/Users/sunxichen/Projects/agentic-gov-wt-p5-t4-w17-launch` (branch `p5-t4-w17-launch`)
**Role:** sole implementer, CPU only. No CUDA / SSH / train / commit / push / holdout.
**No `r3_r4_jra_clean=true` was written.** The signed 4800 full-300 E4 look receipt was **not** modified.

## Scope delivered

Unexecuted E4 (step-400) look re-scoped from full-300×K8 (4,800 eps) to the frozen
**96-task×K8 steering panel** (768 per arm, **1,536** total, −68%), label
`STRATIFIED_96_STEERING_CHECK`, both arms fresh (`fresh_both_arms=1`,
`baseline_reuse=0`). The 200/300 default path (`300 / 150+150 / 1200`) is untouched.
`execution_authorized=false` until the owner signs the STEERING96 receipt.

## 1. `phase6/plan030_p5_t4_look_dual.py` — additive 96-filter

- New constants: `STEERING_96_TASKS_PER_SHARD=48`, `STEERING_96_EPISODES_PER_SHARD=384`,
  `STEERING_96_PANEL_TASKS=96`, `STEERING_96_PANEL_EPISODES=768`, `PANEL_FULL="full"`,
  `PANEL_STEERING_96="96"`.
- `resolve_dual_panel(look_step, panel)`: explicit `--panel full|96` wins; default
  `400 → 96`, else `full` (200/300 unchanged).
- `filter_steering_96_schedule(rows)`: filters the full 2,400-row schedule to the frozen
  96 task_ids (read from `plan030_p5_t4_look_96.build_or_load_manifest()`, read-only),
  fail-closed on 96 tasks × exact K=8 (768 rows).
- `run_shard(..., panel=None)`: when `rows is None` and resolved panel is `96`
  (default for `look_step==400`) filters the schedule **before** partitioning →
  48+48 tasks / 384+384 episodes; `panel` recorded in the summary. Full path (200/300)
  unchanged.
- `dual_topology_identity(panel=None)` and `preflight(..., panel=None)`: partition
  identity is 96 / 48+48 / 384+384 for steering-96, 300 / 150+150 / 1200 for full.
- CLI `--panel full|96` added to `preflight` and `run-shard`.
- `look_96` was **not rewritten**; `r3r4_packet` not touched; the signed 4800 receipt file intact.

Verified on CPU:
```
preflight --look-step 400  -> panel 96, partition total_tasks=96 episodes=768, shard0 48/384, shard1 48/384
preflight --look-step 200  -> panel full, partition total_tasks=300 episodes=2400, shard0 150/1200
run-shard --look-step 400 --arm 0400 --shard 0 -> panel 96, shard_tasks=48, shard_episodes=384
```

## 2. `phase6/cuda-packets/P5-T4-GRPO/launch_p5_t4_phase_look_400.sh`

- READY copy now reports `dev_tasks=96`, `768+768=1536`, `shards=48_tasks+384_episodes_per_card`,
  `label=STRATIFIED_96_STEERING_CHECK not_full_dev_look=1`, `fresh_both_arms=1 baseline_reuse=0`.
- `off_peak=preferred` note (Beijing peak 09–12 / 14–18 excluded; no hour/DeepSeek cap).
- Receipt L2 still requires `look_step400=true`, keeps `t5_holdout=false`/`holdout_access=false`,
  rejects `train_from_dense_merge=true`/`promote_0300_to_t5=true`/`promote_0400_to_t5=true`, and
  does **not** require the step-300 flag or `training=false`.
- **W17 steering-96 addendum (backward compatible):** when the receipt declares the STEERING96
  amendment (`steering_96=true` or `document_type` contains `STEERING96`) it validates
  `label=STRATIFIED_96_STEERING_CHECK`, `baseline_reuse!=true`, `fresh_both_arms!=false`, and
  `budget.look_episodes==1536`. Legacy full-400 receipts without those keys remain acceptable,
  so the existing `test_plan030_p5_t4_phase_look_400.py` (OLD DRAFT) still passes.
- `--execute` still runs `look_dual run-shard --look-step 400` (picks up the 96 filter by default).
- `full_trajectory` persist fail-closed preserved. Dry-run prints `PHASE_LOOK_400_READY` (0 CUDA).

## 3. New unsigned STEERING96 receipt + sha sidecar

- `phase6/artifacts/plan030_p5_t4_packet_evidence/owner_phase_e4_look_step400_receipt.STEERING96.DRAFT.json`
  sha256 `dfa9cdb84798a4b14453619f7f037f1a5b4e12eaa1186692b67ca1b7a7681f44`
- `...STEERING96.DRAFT.json.sha256` sidecar matches.
- `execution_authorized=false`, `owner_signature=NOT_PRESENT_NOT_FORGED`,
  `status=DRAFT_NOT_SIGNED_EXECUTION_NOT_AUTHORIZED`.
- `document_type=..._STEP400_RECEIPT_STEERING96_DRAFT` (carries `STEERING96` + `DRAFT`).
- `supersedes_receipt_sha256=2ded3dbc5c5104ee58112822c15bf86cb83e480510139ba1ed264d366a59327d`
  (the signed 4800 file, unmodified).
- `look_step400=true`, `training=false`, t5/holdout/401+/phase_E4_and_beyond all false.
- `label=STRATIFIED_96_STEERING_CHECK`, `not_full_dev_look=true`, `steering_96=true`.
- `look_episodes=1536`, `episodes_per_arm=768`, `n_tasks=96`, `k=8`.
- Panel pinned: manifest file sha `c48f287a…`, manifest self sha `ad68d811…`,
  task-id-list sha `d05071cc79325c3b571c370833be62d21d07c0bb7545d36ef4b3580676d7a220`.
- `fresh_both_arms=true`, `baseline_reuse=false`.
- `r3_r4_at_400=true` (obligation note), `r3_r4_executed_by_this_receipt=false`,
  `r3_r4_extract=export_collect_schedule` → 192 pinned rows from persisted K8.
- 0400 hashes remain `TO_BE_MEASURED_AFTER_MERGE_AT_POWER_ON`.
- `off_peak_preferred=true`; hour / DeepSeek / RMB caps all `null`.
- `not_authorized` covers: launch under this draft, reuse 300 baseline, T5, holdout,
  write `r3_r4_jra_clean=true`, treat 96 as full-300 R2/selector, commit/push.

## 4. Tests

Appended to `tests/unit/test_plan030_p5_t4_phase_look_400.py`:
1. look_step=400 preflight partition = 96 tasks / 48+48 / 384+384 ✓
2. look_step=200 preflight still 300 / 150+150 ✓
3. STEERING96 DRAFT `execution_authorized` is not true (+ all receipt shape guards) ✓
4. launcher dry-run prints `96` / `1536` / `STRATIFIED_96_STEERING_CHECK` / `STEERING96` ✓

Full run:
```
env -u PYTHONPATH uv run pytest tests/unit/test_plan030_p5_t4_phase_look_400.py tests/unit/test_plan030_p5_t4_look_dual.py tests/unit/test_plan030_p5_t4_look_96.py -q
67 passed
```

## Constraints honoured

- Signed 4800 receipt not edited (sha unchanged `2ded3dbc…`).
- `look_96` not rewritten; `r3r4_packet` not changed; no threshold/membership/contract edits.
- No CUDA / SSH / train / holdout / commit / push. No `r3_r4_jra_clean=true`.

REPORT_PATH: phase6/handoff/p5_t4_w17_look96_launch_report.md
STATUS: COMPLETE
