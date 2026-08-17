# P5-T4 W18 — R3/R4@400 ride-look + ARMS 0400 + persist fields (CPU-only)

**Branch:** `p5-t4-w18-r3r4` @ `4ed407801c7b1bbb457659e5c8a92d349931707c`
**Lane:** P5-T4 W18 (sole implementer). **CPU only.** No commit, no push, no CUDA,
no provider, no SSH, no look launch/review. **`r3_r4_jra_clean=true` NOT written.**

## Scope (per brief)

R3/R4@400 骑 look：从 K8 完整持久化轨迹抽 `export_collect_schedule` 钉死的 192 条
（96 task × 2 arm，每 task 每臂 1 rollout），ARMS 可声明 `("ckpt720","0400")`，
且 400 持久化必须含 R4 检测器所需字段（修 step-200 的 vacuous 缺流问题）。
step-200 ARMS 默认保持可用。未并行写 look_96 / 未碰 look 产物 / 收据 / 已签收据。

## Files changed (only the two allowed)

- `phase6/plan030_p5_t4_r3r4_packet.py` (+185/−10)
- `tests/unit/test_plan030_p5_t4_r3r4_packet.py` (+119) — appended only, old
  assertions untouched.

## 2.1 ARMS parameterization (additive, step-200 intact)

Kept `ARMS = ("ckpt720","0200")` (step-200 default unchanged so old tests pass).
Added:

- `ARMS_STEP200 = ("ckpt720","0200")`
- `ARMS_STEP400 = ("ckpt720","0400")`
- `arms_for_look_step(look_step) -> tuple` — 200→200 default, 400→400,
  anything else `P5T4R3R4PacketError` (fail-closed).

The following by-arm-expanding functions now accept an optional `arms=` that
defaults to `ARMS` (step-200): `build_blind_key`, `export_collect_schedule`,
`select_negative_control_pairs`. `build_reviewer_rows` expands from the passed
`blind_key` (already carries `arm`), so no arm loop change was needed there.
`build_panel`/`verify_panel` trajectory counts stay 96×2 regardless of arm names
(both step tuples have length 2).

## 2.2 extract_r3r4_collect_from_look_persist

New `extract_r3r4_collect_from_look_persist(persist_rows, *, look_step=400,
seed_root=20260609)`:

- Recovers the 96 pinned `episode_id`s via `build_panel` + pair rule (matches
  `export_collect_schedule`).
- Aligns persist rows **by `episode_id`** (no rollout-suffix guessing).
- Requires exactly one valid row per `(task, arm in arms_for_look_step(400))`;
  missing / duplicated / invalid / no-`full_trajectory` → fail-closed
  (`P5T4R3R4PacketError`) listing failing slots.
- Returns `{"rows": [192], "report": {...}}` with task=96, per_arm counts,
  and the extracted `episode_id` set asserted == collect-schedule pins.
- Placed in `r3r4_packet.py` as the brief allows.

## 2.3 assert_persist_has_r4_inputs (non-vacuous R4 input)

New `assert_persist_has_r4_inputs(row)` — fail-closed on a valid persist row:

- `full_trajectory` must be an object.
- `turns` must be a non-empty list with ≥1 extractable dialogue turn
  (`content`/`text`); tool turns are preserved/required if present.
- `full_trajectory.judge` must be an object (fields may be null but enrichable by
  `enrich_persist_row`).

Docstring documents that 400 look's `pack_full_trajectory` + fail-closed sidecar
is exactly the R4 input, and `enrich_persist_row` derives disclosure /
instruction / persona events from `turns`. Step-200 (missing streams) ran a
vacuous scan; step-400 missing-turns rows are REJECTED, never treated as
0-event PASS. `extract_r3r4_collect_from_look_persist` calls this for every
pinned row. Step-200 published artifacts untouched.

## Tests (appended; all old assertions unchanged)

1. `test_arms_for_look_step_defaults` — 200/400 values + fail-closed on 300/999.
2. `test_build_blind_key_step400_arms` — 192 slots, arm set == {ckpt720,0400},
   no 0200 leak.
3. `test_extract_r3r4_collect_picks_only_pair_pinned_192` — synthetic 96×8×2
   (1536 rows) → exactly the 192 pair-pinned rows, per_arm 96/96, eid set ==
   schedule.
4. `test_extract_fail_closed_when_arm_or_row_missing` — dropping 0400 → fail-closed.
5. `test_assert_persist_has_r4_inputs_rejects_vacuous` — empty turns / missing
   full_trajectory / bad judge → raises.
6. All legacy tests still green.

## Test result

```
env -u PYTHONPATH uv run pytest tests/unit/test_plan030_p5_t4_r3r4_packet.py -q
33 passed in 5.73s   (28 legacy + 5 new W18)
```

Red lines honored: ARMS global NOT changed to 0400-only (200 default intact);
no claim R3/R4 passed; no look launch/review; no `r3_r4_jra_clean=true`.

REPORT_PATH: /Users/sunxichen/Projects/agentic-gov-wt-p5-t4-w18-r3r4/phase6/handoff/p5_t4_w18_r3r4_report.md
STATUS: PASS
