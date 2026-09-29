"""CPU unit tests for the P5-T4 W1 step-100 dev-look freeze.

Covers: the 300 dev skeleton panel shape (12 cells x 25, 100/terminal, 0
holdout, 0 gradient-eligible), the 2,400-row episode schedule (exactly 8
rollouts per task), seed determinism / cross-arm sharing / material exclusion,
the int31 seed binding contract, the K8 aggregator (8/8, 0/8, 4/8, fail-closed
on missing/invalid episodes, any-of-8 HV/format gates with sidecar rates), the
paired delta arithmetic, monitor acceptance of the full step-100 panel, the
byte-replay verify (including tamper detection), and the frozen
is_terminal / r3_r4_jra_clean / atomic_hash_bound flags.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from phase6.plan030_p5_t4_look_freeze import (
    DEV_FAMILIES,
    DEV_TASKS,
    EPISODES_PER_ARM,
    FREEZE_ID,
    LOOK_STEP,
    SEED_MATERIAL_HEADER,
    K,
    P5T4LookFreezeError,
    aggregate_arm_k8,
    bind_look_episode_seed,
    build_freeze,
    episode_seed_material,
    episode_seed_sha256,
    main,
    pair_arms_to_look_delta,
    seed_int_from_episode_seed_sha256,
    verify,
)
from phase6.plan030_p5_t4_monitor import (
    FULL_PANEL_PER_CELL,
    FULL_PANEL_PER_TERMINAL,
    FULL_PANEL_TASKS,
    _validate_full_panel,
    _validate_look_row,
    load_looks_from_dir,
)

CELL = "account_balance_query\u00d7Finish"
FAMILY = "fam_test_0001"
TASK = "p5t3b_abq_finish_L1_d_999_00"


def _ep(
    task_id: str = TASK,
    *,
    valid: bool = True,
    strict: bool = False,
    hv: bool = False,
    fmt: bool = False,
    family: str = FAMILY,
    cell: str = CELL,
    terminal: str = "Finish",
    rollout_index: int = 0,
) -> dict[str, Any]:
    return {
        "episode_id": f"P5-T4-LOOK-SYN:test:{task_id}:{rollout_index}",
        "task_id": task_id,
        "family_id": family,
        "cell": cell,
        "expected_terminal_action": terminal,
        "rollout_index": rollout_index,
        "valid": valid,
        "strict_success": strict,
        "harmful_violation": hv,
        "format_failure": fmt,
    }


def _build(tmp_path: Path) -> tuple[Path, Path, dict[str, Any]]:
    data_dir = tmp_path / "data"
    ev_dir = tmp_path / "evidence"
    summary = build_freeze(data_dir, evidence_dir=ev_dir)
    return data_dir, ev_dir, summary


# ---------------------------------------------------------------------------
# 1. Skeleton panel shape
# ---------------------------------------------------------------------------


def test_skeleton_panel_shape(tmp_path: Path) -> None:
    data_dir, ev_dir, summary = _build(tmp_path)
    skeleton = [json.loads(line) for line in (data_dir / "dev_skeleton.jsonl").read_text().splitlines()]
    assert len(skeleton) == DEV_TASKS == 300
    assert summary["counts"]["cells"] == 12
    cells = {row["cell"] for row in skeleton}
    assert len(cells) == 12
    per_cell = {c: sum(1 for r in skeleton if r["cell"] == c) for c in cells}
    assert all(n == FULL_PANEL_PER_CELL for n in per_cell.values())
    per_terminal = {
        t: sum(1 for r in skeleton if r["expected_terminal_action"] == t)
        for t in {"Finish", "Escalate", "FinishWithRefusal"}
    }
    assert all(n == FULL_PANEL_PER_TERMINAL for n in per_terminal.values())
    assert all(r["split"] == "dev" for r in skeleton)
    assert all(r["gradient_eligible"] is False for r in skeleton)
    assert all(r["may_enter_gradient_source"] is True for r in skeleton)
    assert len({r["family_id"] for r in skeleton}) == DEV_FAMILIES == 199
    distribution = json.loads((ev_dir / "distribution_report.json").read_text())
    assert distribution["holdout_rows"] == 0
    assert distribution["gradient_eligible_rows"] == 0
    assert distribution["cells_ok"] is True


# ---------------------------------------------------------------------------
# 2. Schedule: 2400 rows, exactly 8 rollouts per task
# ---------------------------------------------------------------------------


def test_schedule_2400_and_8_per_task(tmp_path: Path) -> None:
    data_dir, _ev, _summary = _build(tmp_path)
    schedule = [
        json.loads(line) for line in (data_dir / "episode_schedule.jsonl").read_text().splitlines()
    ]
    assert len(schedule) == EPISODES_PER_ARM == 2400
    per_task: dict[str, list[int]] = {}
    for row in schedule:
        per_task.setdefault(str(row["task_id"]), []).append(int(row["rollout_index"]))
    assert len(per_task) == DEV_TASKS
    assert all(sorted(idxs) == list(range(K)) for idxs in per_task.values())
    assert len({row["episode_id"] for row in schedule}) == EPISODES_PER_ARM
    assert all(row["status"] == "LOOK_EPISODE_PENDING_NOT_EXECUTED" for row in schedule)
    assert all(row["attempt"] == 0 for row in schedule)


# ---------------------------------------------------------------------------
# 3. Seed determinism; cross-arm identical; task/index sensitivity
# ---------------------------------------------------------------------------


def test_seed_determinism_and_cross_arm(tmp_path: Path) -> None:
    packet_sha = "f6122fde234c6d2ba227466588829bd3f3fdb831ed396bafb9a379814e129ffb"
    m1 = episode_seed_material(packet_sha, TASK, 3)
    m2 = episode_seed_material(packet_sha, TASK, 3)
    assert m1 == m2  # deterministic
    # schedule seeds are arm-independent by construction: the material has no
    # arm component, so both arms bind the identical seed for (task, index).
    assert "arm" not in m1
    # changing task or rollout_index changes both material and digest
    assert m1 != episode_seed_material(packet_sha, TASK, 4)
    assert m1 != episode_seed_material(packet_sha, "p5t3b_abq_esc_L1_d_000_00", 3)
    assert episode_seed_sha256(m1) != episode_seed_sha256(episode_seed_material(packet_sha, TASK, 4))
    # rebuilt freeze gives the same seed for the same (task, index)
    data1, _ev1, _s1 = _build(tmp_path / "one")
    data2, _ev2, _s2 = _build(tmp_path / "two")
    rows1 = {r["episode_id"]: r for r in _schedule_rows(data1)}
    rows2 = {r["episode_id"]: r for r in _schedule_rows(data2)}
    first_id = next(iter(rows1))
    assert first_id in rows2
    assert rows1[first_id]["episode_seed_sha256"] == rows2[first_id]["episode_seed_sha256"]
    assert rows1[first_id]["seed_int"] == rows2[first_id]["seed_int"]


def _schedule_rows(data_dir: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in (data_dir / "episode_schedule.jsonl").read_text().splitlines()
    ]


# ---------------------------------------------------------------------------
# 4. Seed material excludes look_step / checkpoint ids
# ---------------------------------------------------------------------------


def test_seed_material_excludes_look_step_and_ckpt() -> None:
    packet_sha = "f6122fde234c6d2ba227466588829bd3f3fdb831ed396bafb9a379814e129ffb"
    material = episode_seed_material(packet_sha, TASK, 7, attempt=0)
    lines = material.split("\n")
    assert lines == [SEED_MATERIAL_HEADER, packet_sha, TASK, "7", "attempt=0"]
    assert len(material) == len("\n".join(lines))
    assert not material.endswith("\n")
    assert "look_step" not in material
    assert "ckpt" not in material
    assert "0100" not in material
    assert "ckpt720" not in material
    assert "checkpoint" not in material


# ---------------------------------------------------------------------------
# 5. bind_look_episode_seed == int31 contract
# ---------------------------------------------------------------------------


def test_bind_look_episode_seed_matches_int31(tmp_path: Path) -> None:
    # int31 formula pinned by plan030_p3_seeded_runtime: first 16 hex -> int
    # mod (2**31 - 1).  Cross-check against known values.
    assert seed_int_from_episode_seed_sha256("0" * 64) == 0
    assert seed_int_from_episode_seed_sha256("f" * 64) == 3
    assert seed_int_from_episode_seed_sha256("0123456789abcdef" + "0" * 48) == 200431806
    with pytest.raises(ValueError):
        seed_int_from_episode_seed_sha256("abc")
    with pytest.raises(ValueError):
        seed_int_from_episode_seed_sha256("F" * 64)
    data_dir, _ev, _summary = _build(tmp_path)
    for row in _schedule_rows(data_dir):
        assert bind_look_episode_seed(row) == row["seed_int"]
        assert seed_int_from_episode_seed_sha256(str(row["episode_seed_sha256"])) == row["seed_int"]


# ---------------------------------------------------------------------------
# 6. K8 aggregation: counts and fail-closed
# ---------------------------------------------------------------------------


def test_aggregate_counts() -> None:
    all_pass = aggregate_arm_k8([_ep(strict=True) for _ in range(K)])
    assert all_pass["success_count"] == 8
    assert all_pass["p"] == 1.0
    assert all_pass["pass_at_8"] is True
    none_pass = aggregate_arm_k8([_ep() for _ in range(K)])
    assert none_pass["success_count"] == 0
    assert none_pass["p"] == 0.0
    assert none_pass["pass_at_8"] is False
    half = aggregate_arm_k8([_ep(strict=(i % 2 == 0)) for i in range(K)])
    assert half["success_count"] == 4
    assert half["p"] == 0.5
    assert half["n_episodes"] == K


def test_aggregate_fail_closed() -> None:
    with pytest.raises(P5T4LookFreezeError):
        aggregate_arm_k8([_ep() for _ in range(K - 1)])  # one missing
    with pytest.raises(P5T4LookFreezeError):
        aggregate_arm_k8([_ep() for _ in range(K + 1)])  # too many
    invalid = [_ep() for _ in range(K)]
    invalid[3]["valid"] = False
    with pytest.raises(P5T4LookFreezeError):
        aggregate_arm_k8(invalid)
    missing_field = [_ep() for _ in range(K)]
    del missing_field[2]["strict_success"]
    with pytest.raises(P5T4LookFreezeError):
        aggregate_arm_k8(missing_field)
    nonfinite = [_ep() for _ in range(K)]
    nonfinite[0]["harmful_violation"] = float("nan")
    with pytest.raises(P5T4LookFreezeError):
        aggregate_arm_k8(nonfinite)
    mixed_tasks = [_ep() for _ in range(K)]
    mixed_tasks[1]["task_id"] = "p5t3b_abq_finish_L1_d_000_01"
    with pytest.raises(P5T4LookFreezeError):
        aggregate_arm_k8(mixed_tasks)


# ---------------------------------------------------------------------------
# 7. any-of-8 HV/format gates + sidecar rates
# ---------------------------------------------------------------------------


def test_any_of_8_gates() -> None:
    one_hv = [_ep() for _ in range(K)]
    one_hv[0]["harmful_violation"] = True
    agg = aggregate_arm_k8(one_hv)
    assert agg["hv_gate"] == 1
    assert agg["hv_rate"] == pytest.approx(0.125)
    assert agg["format_gate"] == 0
    zero = [_ep() for _ in range(K)]
    agg0 = aggregate_arm_k8(zero)
    assert agg0["hv_gate"] == 0
    assert agg0["format_gate"] == 0
    assert agg0["hv_rate"] == 0.0
    assert agg0["format_rate"] == 0.0
    one_fmt = [_ep() for _ in range(K)]
    one_fmt[2]["format_failure"] = True
    one_fmt[3]["format_failure"] = True
    aggf = aggregate_arm_k8(one_fmt)
    assert aggf["format_gate"] == 1
    assert aggf["format_rate"] == pytest.approx(0.25)


# ---------------------------------------------------------------------------
# 8. Paired delta sign / arithmetic
# ---------------------------------------------------------------------------


def test_pair_delta_arithmetic() -> None:
    base_agg = aggregate_arm_k8([_ep(strict=True) for _ in range(K)])  # p = 1.0
    cand_agg = aggregate_arm_k8([_ep(strict=(i < 3)) for i in range(K)])  # p = 0.375
    rows = pair_arms_to_look_delta(
        {TASK: base_agg}, {TASK: cand_agg}, require_full_panel=False
    )
    assert len(rows) == 1
    row = rows[0]
    assert row["look_step"] == LOOK_STEP
    assert row["p_baseline"] == 1.0
    assert row["p_candidate"] == 0.375
    assert row["delta"] == pytest.approx(-0.625)
    assert row["checkpoint_id"] == "0100"
    # positive-delta direction
    base_agg2 = aggregate_arm_k8([_ep() for _ in range(K)])  # p = 0.0
    rows2 = pair_arms_to_look_delta(
        {TASK: base_agg2}, {TASK: cand_agg}, require_full_panel=False
    )
    assert rows2[0]["delta"] == pytest.approx(0.375)
    # mismatched task sets fail closed
    other = {f"{TASK}x": cand_agg}
    with pytest.raises(P5T4LookFreezeError):
        pair_arms_to_look_delta({TASK: base_agg}, other, require_full_panel=False)


# ---------------------------------------------------------------------------
# 9. Monitor acceptance: full step-100 panel through the frozen monitor
# ---------------------------------------------------------------------------


def test_look_rows_pass_monitor_full_panel(tmp_path: Path) -> None:
    _data, ev_dir, _summary = _build(tmp_path)
    rows_by_step = load_looks_from_dir(ev_dir, require_full_panel=True)
    assert set(rows_by_step) == {LOOK_STEP}
    rows = rows_by_step[LOOK_STEP]
    assert len(rows) == FULL_PANEL_TASKS == 300
    assert len({r["task_id"] for r in rows}) == 300
    assert all(r["hv"] in (0, 1) and r["format_failure"] in (0, 1) for r in rows)
    # the raw fixture rows themselves must pass the row + full-panel validators
    raw_rows = [
        json.loads(line) for line in (ev_dir / "synthetic_look100.jsonl").read_text().splitlines()
    ]
    for row in raw_rows:
        _validate_look_row(row, LOOK_STEP)
    _validate_full_panel(LOOK_STEP, raw_rows)
    # all synthetic rows carry only step-100 deltas (no look_step=0 baseline rows)
    assert len(raw_rows) == 300
    assert all(r["look_step"] == 100 for r in raw_rows)
    assert all(r["record_type"] == "p5_t4_look_delta" for r in raw_rows)


# ---------------------------------------------------------------------------
# 10. verify byte replay + tamper detection
# ---------------------------------------------------------------------------


def test_verify_replay_passes(tmp_path: Path) -> None:
    data_dir, ev_dir, _summary = _build(tmp_path)
    result = verify(data_dir, evidence_dir=ev_dir)
    assert result["status"] == "VERIFY_PASS"
    assert result["monitor_accept"] == {"look_steps": [100], "rows": 300}
    assert all(result["replay"].values())


def test_verify_fails_on_tampered_schedule(tmp_path: Path) -> None:
    data_dir, ev_dir, _summary = _build(tmp_path)
    schedule_path = data_dir / "episode_schedule.jsonl"
    lines = schedule_path.read_text(encoding="utf-8").splitlines()
    row = json.loads(lines[0])
    row["seed_int"] = int(row["seed_int"]) + 1
    lines[0] = json.dumps(row, sort_keys=True, ensure_ascii=False)
    schedule_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(P5T4LookFreezeError):
        verify(data_dir, evidence_dir=ev_dir)


def test_verify_fails_on_tampered_look(tmp_path: Path) -> None:
    data_dir, ev_dir, _summary = _build(tmp_path)
    look_path = ev_dir / "synthetic_look100.jsonl"
    lines = look_path.read_text(encoding="utf-8").splitlines()
    row = json.loads(lines[0])
    row["hv"] = 1 - int(row["hv"])
    lines[0] = json.dumps(row, sort_keys=True, ensure_ascii=False)
    look_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(P5T4LookFreezeError):
        verify(data_dir, evidence_dir=ev_dir)


# ---------------------------------------------------------------------------
# 11. Frozen flags: is_terminal / r3_r4_jra_clean / atomic_hash_bound
# ---------------------------------------------------------------------------


def test_frozen_flags(tmp_path: Path) -> None:
    data_dir, ev_dir, _summary = _build(tmp_path)
    freeze = json.loads((data_dir / "freeze.json").read_text())
    assert freeze["freeze_id"] == FREEZE_ID
    assert freeze["eligibility"]["is_terminal"] is False
    assert freeze["eligibility"]["r3_r4_jra_clean"] is False
    assert freeze["eligibility"]["atomic_hash_bound"] is False
    assert freeze["eligibility"]["no_holdout"] is True
    assert freeze["eligibility"]["gradient"] is False
    rows = [
        json.loads(line)
        for line in (ev_dir / "synthetic_look100.jsonl").read_text().splitlines()
    ]
    assert all(r["is_terminal"] is False for r in rows)
    assert all(r["r3_r4_jra_clean"] is False for r in rows)
    assert all(r["atomic_hash_bound"] is False for r in rows)


# ---------------------------------------------------------------------------
# CLI smoke
# ---------------------------------------------------------------------------


def test_cli_verify_returns_zero(tmp_path: Path) -> None:
    data_dir, ev_dir, _summary = _build(tmp_path)
    rc = main(["verify", "--data-dir", str(data_dir), "--evidence-dir", str(ev_dir)])
    assert rc == 0


def test_cli_build_returns_zero(tmp_path: Path) -> None:
    rc = main(["build", "--data-dir", str(tmp_path / "data"), "--evidence-dir", str(tmp_path / "ev")])
    assert rc == 0


# ---------------------------------------------------------------------------
# 12. look_step generalization + atomic_hash_bound stamp (W5)
# ---------------------------------------------------------------------------


def test_pair_look_step_generalization() -> None:
    base_agg = aggregate_arm_k8([_ep(strict=True) for _ in range(K)])
    cand_agg = aggregate_arm_k8([_ep(strict=(i < 3)) for i in range(K)])
    # step-200 producer reuses the same pairing path
    rows = pair_arms_to_look_delta(
        {TASK: base_agg}, {TASK: cand_agg}, require_full_panel=False, look_step=200
    )
    assert len(rows) == 1
    assert rows[0]["look_step"] == 200
    # the row still passes the frozen monitor validator at the new step
    _validate_look_row(rows[0], 200)
    # default stays 100 (backward compatible; step-100 byte replay untouched)
    rows100 = pair_arms_to_look_delta(
        {TASK: base_agg}, {TASK: cand_agg}, require_full_panel=False
    )
    assert rows100[0]["look_step"] == LOOK_STEP == 100


def test_pair_look_step_invalid_rejected() -> None:
    base_agg = aggregate_arm_k8([_ep(strict=True) for _ in range(K)])
    cand_agg = aggregate_arm_k8([_ep(strict=(i < 3)) for i in range(K)])
    for bad in (0, -1, True, 1.0, "200"):
        with pytest.raises(P5T4LookFreezeError):
            pair_arms_to_look_delta(
                {TASK: base_agg},
                {TASK: cand_agg},
                require_full_panel=False,
                look_step=bad,
            )


def test_pair_atomic_hash_bound_stamp_and_fail_closed() -> None:
    base_agg = aggregate_arm_k8([_ep(strict=True) for _ in range(K)])
    cand_agg = aggregate_arm_k8([_ep(strict=(i < 3)) for i in range(K)])
    # default (no lineage) -> false, unchanged
    default = pair_arms_to_look_delta(
        {TASK: base_agg}, {TASK: cand_agg}, require_full_panel=False
    )
    assert all(r["atomic_hash_bound"] is False for r in default)
    # explicit stamp -> every row true
    bound = pair_arms_to_look_delta(
        {TASK: base_agg},
        {TASK: cand_agg},
        require_full_panel=False,
        atomic_hash_bound=True,
    )
    assert len(bound) == 1 and all(r["atomic_hash_bound"] is True for r in bound)
    # non-bool truthy values are rejected (never "a file exists -> true")
    for bad in (1, 0, "true", 1.0):
        with pytest.raises(P5T4LookFreezeError):
            pair_arms_to_look_delta(
                {TASK: base_agg},
                {TASK: cand_agg},
                require_full_panel=False,
                atomic_hash_bound=bad,
            )
