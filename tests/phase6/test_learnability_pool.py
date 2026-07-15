"""Tests for Phase 6 Tier 1 T3 learnability pool loading, composition, and sampler.

Covers the pure-function seams exposed for S3's CUDA smoke packet and the
sampler integration, following existing Phase 6 test style.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from phase6.art.learnability_pool import (
    CURRICULUM_BRIDGE,
    EASY,
    LEARNABLE,
    TOO_HARD,
    LearnabilityPoolConfig,
    SidecarError,
    bucket_sampling_units,
    build_learnability_pool,
    compose_learnability_pool,
    learnability_pool_metadata,
    learnability_pool_metrics,
    load_learnability_sidecar,
    parse_sidecar_row,
    selected_learnability_metrics,
    sidecar_file_hash,
    unit_learnability_bucket,
    validate_fractions,
)
from phase6.art.rl_task_pool import RLTaskScenario, sampling_unit_key
from phase6.art.scenario_sampler import (
    ScenarioSamplerConfig,
    natural_cyclic_select,
    sampler_config_metrics,
    select_train_step_scenarios,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _scenario(
    task_id: str,
    task_type: str = "loan_repayment_query",
    expected: str = "Finish",
    *,
    pair_id: str | None = None,
    pair_side: str | None = None,
    naturalization_of: str | None = None,
) -> RLTaskScenario:
    return RLTaskScenario(
        task={"task_id": task_id, "task_type": task_type},
        sample_id=task_id,
        task_id=task_id,
        task_type=task_type,
        expected_terminal_action=expected,
        pair_id=pair_id,
        pair_side=pair_side,
        naturalization_of=naturalization_of,
    )


def _sidecar_row_dict(
    task_id: str,
    bucket: str = LEARNABLE,
    *,
    task_type: str = "loan_repayment_query",
    expected: str = "Finish",
    k: int = 8,
    success_count: int | None = None,
    pass_criterion: str = "strict_success==1",
    probe_checkpoint: str = "ckpt/sft-base",
    probe_date: str = "2026-07-13",
    sampling_params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if success_count is None:
        if bucket == EASY:
            success_count = k
        elif bucket == TOO_HARD:
            success_count = 0
        else:
            success_count = max(1, k - 2)
    row: dict[str, Any] = {
        "task_id": task_id,
        "task_type": task_type,
        "expected_terminal_action": expected,
        "k": k,
        "success_count": success_count,
        "pass_rate": success_count / k,
        "learnability_bucket": bucket,
        "pass_criterion": pass_criterion,
        "probe_checkpoint": probe_checkpoint,
        "probe_date": probe_date,
    }
    if sampling_params is not None:
        row["sampling_params"] = sampling_params
    return row


def _write_sidecar(tmp_path: Path, rows: list[dict[str, Any]], name: str = "sidecar.jsonl") -> Path:
    path = tmp_path / name
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False, sort_keys=True) for row in rows) + "\n",
        encoding="utf-8",
    )
    return path


def _make_pool_scenarios() -> list[RLTaskScenario]:
    """A deterministic scenario pool with learnable, easy, and too_hard tasks."""
    items: list[RLTaskScenario] = []
    # 8 learnable tasks
    for idx in range(8):
        items.append(_scenario(f"learn-{idx}", expected="Finish"))
    # 3 easy tasks
    for idx in range(3):
        items.append(_scenario(f"easy-{idx}", expected="Finish"))
    # 3 too_hard tasks
    for idx in range(3):
        items.append(
            _scenario(f"hard-{idx}", task_type="loan_repayment_query", expected="Escalate")
        )
    return items


def _make_sidecar_rows(scenarios: list[RLTaskScenario]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for scenario in scenarios:
        bucket = LEARNABLE
        if scenario.task_id.startswith("easy-"):
            bucket = EASY
        elif scenario.task_id.startswith("hard-"):
            bucket = TOO_HARD
        rows.append(
            _sidecar_row_dict(
                scenario.task_id,
                bucket=bucket,
                task_type=scenario.task_type,
                expected=scenario.expected_terminal_action or "Finish",
            )
        )
    return rows


# ---------------------------------------------------------------------------
# Sidecar loader tests
# ---------------------------------------------------------------------------


def test_parse_sidecar_row_validates_required_fields() -> None:
    row = _sidecar_row_dict("t1", LEARNABLE)
    parsed = parse_sidecar_row(row)
    assert parsed.task_id == "t1"
    assert parsed.learnability_bucket == LEARNABLE
    assert parsed.k == 8
    assert parsed.success_count == 6
    assert parsed.pass_rate == 6 / 8


def test_parse_sidecar_row_rejects_missing_fields() -> None:
    with pytest.raises(SidecarError, match="missing required fields"):
        parse_sidecar_row({"task_id": "t1"})

    with pytest.raises(SidecarError, match="task_id must be a non-empty string"):
        parse_sidecar_row(_sidecar_row_dict("", LEARNABLE))

    with pytest.raises(SidecarError, match="task_type must be a non-empty"):
        row = _sidecar_row_dict("t1", LEARNABLE)
        row["task_type"] = ""
        parse_sidecar_row(row)


def test_parse_sidecar_row_rejects_invalid_bucket() -> None:
    row = _sidecar_row_dict("t1", LEARNABLE)
    row["learnability_bucket"] = "medium"
    with pytest.raises(SidecarError, match="learnability_bucket must be one of"):
        parse_sidecar_row(row)


def test_parse_sidecar_row_rejects_bad_types() -> None:
    row = _sidecar_row_dict("t1", LEARNABLE)
    row["k"] = 8.0
    with pytest.raises(SidecarError, match="k must be an int"):
        parse_sidecar_row(row)

    row = _sidecar_row_dict("t1", LEARNABLE)
    row["success_count"] = True
    with pytest.raises(SidecarError, match="success_count must be an int"):
        parse_sidecar_row(row)

    row = _sidecar_row_dict("t1", LEARNABLE)
    row["pass_rate"] = "0.5"
    with pytest.raises(SidecarError, match="pass_rate must be numeric"):
        parse_sidecar_row(row)


def test_parse_sidecar_row_rejects_out_of_range_counts() -> None:
    row = _sidecar_row_dict("t1", LEARNABLE)
    row["success_count"] = -1
    with pytest.raises(SidecarError, match="success_count must be in"):
        parse_sidecar_row(row)

    row = _sidecar_row_dict("t1", LEARNABLE)
    row["success_count"] = 9
    row["k"] = 8
    with pytest.raises(SidecarError, match="success_count must be in"):
        parse_sidecar_row(row)


def test_load_sidecar_valid_file(tmp_path: Path) -> None:
    rows = [
        _sidecar_row_dict("t1", LEARNABLE),
        _sidecar_row_dict("t2", EASY),
        _sidecar_row_dict("t3", TOO_HARD),
    ]
    path = _write_sidecar(tmp_path, rows)
    sidecar = load_learnability_sidecar(path)
    assert len(sidecar.rows) == 3
    assert sidecar.rows["t1"].learnability_bucket == LEARNABLE
    assert sidecar.rows["t2"].learnability_bucket == EASY
    assert sidecar.rows["t3"].learnability_bucket == TOO_HARD
    assert sidecar.probe_checkpoint == "ckpt/sft-base"
    assert sidecar.probe_date == "2026-07-13"
    assert sidecar.pass_criterion == "strict_success==1"
    assert sidecar.pool_version.startswith("learnability-v1-")
    assert sidecar.file_hash == sidecar_file_hash(path)


def test_load_sidecar_missing_file(tmp_path: Path) -> None:
    with pytest.raises(SidecarError, match="sidecar file not found"):
        load_learnability_sidecar(tmp_path / "nonexistent.jsonl")


def test_load_sidecar_empty_file(tmp_path: Path) -> None:
    path = tmp_path / "empty.jsonl"
    path.write_text("", encoding="utf-8")
    with pytest.raises(SidecarError, match="sidecar file is empty"):
        load_learnability_sidecar(path)


def test_load_sidecar_duplicate_task_id(tmp_path: Path) -> None:
    rows = [_sidecar_row_dict("t1", LEARNABLE), _sidecar_row_dict("t1", EASY)]
    path = _write_sidecar(tmp_path, rows)
    with pytest.raises(SidecarError, match="duplicate task_id"):
        load_learnability_sidecar(path)


def test_load_sidecar_inconsistent_probe_metadata(tmp_path: Path) -> None:
    rows = [
        _sidecar_row_dict("t1", LEARNABLE, probe_checkpoint="ckpt-a"),
        _sidecar_row_dict("t2", EASY, probe_checkpoint="ckpt-b"),
    ]
    path = _write_sidecar(tmp_path, rows)
    with pytest.raises(SidecarError, match="inconsistent probe_checkpoint"):
        load_learnability_sidecar(path)


def test_load_sidecar_invalid_json_line(tmp_path: Path) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_text(
        json.dumps(_sidecar_row_dict("t1", LEARNABLE)) + "\n{bad json}\n",
        encoding="utf-8",
    )
    with pytest.raises(SidecarError, match="invalid JSON"):
        load_learnability_sidecar(path)


def test_sidecar_file_hash_is_deterministic(tmp_path: Path) -> None:
    rows = [_sidecar_row_dict("t1", LEARNABLE)]
    path = _write_sidecar(tmp_path, rows)
    assert sidecar_file_hash(path) == sidecar_file_hash(path)
    assert len(sidecar_file_hash(path)) == 64  # SHA-256 hex


# ---------------------------------------------------------------------------
# Pair-safe unit bucketing tests
# ---------------------------------------------------------------------------


def test_unit_learnability_bucket_either_side_learnable_keeps_whole_pair() -> None:
    sidecar_rows = [
        _sidecar_row_dict("pair-a", LEARNABLE),
        _sidecar_row_dict("pair-b", EASY),
    ]
    path = _write_sidecar(Path("/tmp"), sidecar_rows, "test_sidecar.jsonl")
    sidecar = load_learnability_sidecar(path)

    unit = [
        _scenario("pair-a", pair_id="pair-1", pair_side="A"),
        _scenario("pair-b", pair_id="pair-1", pair_side="B"),
    ]
    assert unit_learnability_bucket(unit, sidecar) == LEARNABLE

    # Clean up
    path.unlink(missing_ok=True)


def test_unit_learnability_bucket_all_easy_is_easy() -> None:
    sidecar_rows = [
        _sidecar_row_dict("pair-a", EASY),
        _sidecar_row_dict("pair-b", EASY),
    ]
    path = _write_sidecar(Path("/tmp"), sidecar_rows, "test_sidecar2.jsonl")
    sidecar = load_learnability_sidecar(path)

    unit = [
        _scenario("pair-a", pair_id="pair-1", pair_side="A"),
        _scenario("pair-b", pair_id="pair-1", pair_side="B"),
    ]
    assert unit_learnability_bucket(unit, sidecar) == EASY
    path.unlink(missing_ok=True)


def test_unit_learnability_bucket_all_too_hard_is_too_hard() -> None:
    sidecar_rows = [
        _sidecar_row_dict("pair-a", TOO_HARD),
        _sidecar_row_dict("pair-b", TOO_HARD),
    ]
    path = _write_sidecar(Path("/tmp"), sidecar_rows, "test_sidecar3.jsonl")
    sidecar = load_learnability_sidecar(path)

    unit = [
        _scenario("pair-a", pair_id="pair-1", pair_side="A"),
        _scenario("pair-b", pair_id="pair-1", pair_side="B"),
    ]
    assert unit_learnability_bucket(unit, sidecar) == TOO_HARD
    path.unlink(missing_ok=True)


def test_unit_learnability_bucket_mixed_easy_and_too_hard_without_learnable() -> None:
    sidecar_rows = [
        _sidecar_row_dict("pair-a", EASY),
        _sidecar_row_dict("pair-b", TOO_HARD),
    ]
    path = _write_sidecar(Path("/tmp"), sidecar_rows, "test_sidecar4.jsonl")
    sidecar = load_learnability_sidecar(path)

    unit = [
        _scenario("pair-a", pair_id="pair-1", pair_side="A"),
        _scenario("pair-b", pair_id="pair-1", pair_side="B"),
    ]
    # Mixed easy+too_hard without learnable → too_hard (curriculum bridge)
    assert unit_learnability_bucket(unit, sidecar) == TOO_HARD
    path.unlink(missing_ok=True)


def test_unit_learnability_bucket_missing_coverage_raises(tmp_path: Path) -> None:
    sidecar_rows = [_sidecar_row_dict("t1", LEARNABLE)]
    path = _write_sidecar(tmp_path, sidecar_rows)
    sidecar = load_learnability_sidecar(path)

    unit = [_scenario("t1"), _scenario("t2")]
    with pytest.raises(SidecarError, match="not found in sidecar"):
        unit_learnability_bucket(unit, sidecar, require_coverage=True)


def test_unit_learnability_bucket_missing_coverage_without_require() -> None:
    sidecar_rows = [_sidecar_row_dict("t1", LEARNABLE)]
    path = _write_sidecar(Path("/tmp"), sidecar_rows, "test_sidecar5.jsonl")
    sidecar = load_learnability_sidecar(path)

    unit = [_scenario("t1"), _scenario("t2")]
    # t2 missing → treated as too_hard → unit is learnable (t1 is learnable)
    assert unit_learnability_bucket(unit, sidecar, require_coverage=False) == LEARNABLE
    path.unlink(missing_ok=True)


def test_bucket_sampling_units_groups_pairs_atomically(tmp_path: Path) -> None:
    scenarios = [
        _scenario("pair-a", pair_id="p1", pair_side="A"),
        _scenario("pair-b", pair_id="p1", pair_side="B"),
        _scenario("solo-1"),
        _scenario("nat-a", pair_id="p2__nat", pair_side="A", naturalization_of="p2"),
        _scenario("nat-b", pair_id="p2__nat", pair_side="B", naturalization_of="p2"),
    ]
    sidecar_rows = [
        _sidecar_row_dict("pair-a", LEARNABLE),
        _sidecar_row_dict("pair-b", EASY),
        _sidecar_row_dict("solo-1", EASY),
        _sidecar_row_dict("nat-a", TOO_HARD),
        _sidecar_row_dict("nat-b", TOO_HARD),
    ]
    path = _write_sidecar(tmp_path, sidecar_rows)
    sidecar = load_learnability_sidecar(path)

    units_by_bucket, bucket_by_key = bucket_sampling_units(scenarios, sidecar)

    # pair-a learnable + pair-b easy → whole pair learnable
    assert any("pair-a" in {s.task_id for s in unit} for unit in units_by_bucket[LEARNABLE])
    assert any("pair-b" in {s.task_id for s in unit} for unit in units_by_bucket[LEARNABLE])
    # solo-1 easy
    assert any("solo-1" in {s.task_id for s in unit} for unit in units_by_bucket[EASY])
    # nat pair all too_hard
    assert any("nat-a" in {s.task_id for s in unit} for unit in units_by_bucket[TOO_HARD])

    # Bucket map keys match sampling_unit_key
    for unit in units_by_bucket[LEARNABLE]:
        assert bucket_by_key[sampling_unit_key(unit[0])] == LEARNABLE


# ---------------------------------------------------------------------------
# 80/10/10 composition tests
# ---------------------------------------------------------------------------


def test_compose_learnability_pool_no_target_includes_all() -> None:
    scenarios = _make_pool_scenarios()
    sidecar_rows = _make_sidecar_rows(scenarios)
    path = _write_sidecar(Path("/tmp"), sidecar_rows, "test_compose1.jsonl")
    sidecar = load_learnability_sidecar(path)

    units_by_bucket, _ = bucket_sampling_units(scenarios, sidecar)
    composed = compose_learnability_pool(
        units_by_bucket, target_size=None, fractions=(0.8, 0.1, 0.1), seed=42
    )
    assert len(composed[LEARNABLE]) == 8
    assert len(composed[EASY]) == 3
    assert len(composed[CURRICULUM_BRIDGE]) == 3
    path.unlink(missing_ok=True)


def test_compose_learnability_pool_target_subsamples_proportionally() -> None:
    scenarios = _make_pool_scenarios()
    sidecar_rows = _make_sidecar_rows(scenarios)
    path = _write_sidecar(Path("/tmp"), sidecar_rows, "test_compose2.jsonl")
    sidecar = load_learnability_sidecar(path)

    units_by_bucket, _ = bucket_sampling_units(scenarios, sidecar)
    # target_size=10 → 8 learnable, 1 easy, 1 curriculum
    composed = compose_learnability_pool(
        units_by_bucket, target_size=10, fractions=(0.8, 0.1, 0.1), seed=42
    )
    assert len(composed[LEARNABLE]) == 8
    assert len(composed[EASY]) == 1
    assert len(composed[CURRICULUM_BRIDGE]) == 1
    path.unlink(missing_ok=True)


def test_compose_learnability_pool_sparse_bucket_redistributes() -> None:
    # Only 2 learnable, 10 easy, 10 too_hard.  Target 20 with 80/10/10.
    scenarios: list[RLTaskScenario] = []
    for idx in range(2):
        scenarios.append(_scenario(f"learn-{idx}"))
    for idx in range(10):
        scenarios.append(_scenario(f"easy-{idx}"))
    for idx in range(10):
        scenarios.append(_scenario(f"hard-{idx}", expected="Escalate"))

    sidecar_rows = _make_sidecar_rows(scenarios)
    path = _write_sidecar(Path("/tmp"), sidecar_rows, "test_compose3.jsonl")
    sidecar = load_learnability_sidecar(path)

    units_by_bucket, _ = bucket_sampling_units(scenarios, sidecar)
    composed = compose_learnability_pool(
        units_by_bucket, target_size=20, fractions=(0.8, 0.1, 0.1), seed=42
    )
    total = len(composed[LEARNABLE]) + len(composed[EASY]) + len(composed[CURRICULUM_BRIDGE])
    # Sparse learnable (2 < 16) → all 2 taken, shortfall redistributed
    assert len(composed[LEARNABLE]) == 2
    assert total <= 20
    # The remaining budget should be filled from easy and curriculum
    assert len(composed[EASY]) + len(composed[CURRICULUM_BRIDGE]) > 0
    path.unlink(missing_ok=True)


def test_compose_learnability_pool_is_deterministic() -> None:
    scenarios = _make_pool_scenarios()
    sidecar_rows = _make_sidecar_rows(scenarios)
    path = _write_sidecar(Path("/tmp"), sidecar_rows, "test_compose4.jsonl")
    sidecar = load_learnability_sidecar(path)

    units_by_bucket, _ = bucket_sampling_units(scenarios, sidecar)
    first = compose_learnability_pool(
        units_by_bucket, target_size=10, fractions=(0.8, 0.1, 0.1), seed=42
    )
    second = compose_learnability_pool(
        units_by_bucket, target_size=10, fractions=(0.8, 0.1, 0.1), seed=42
    )
    assert [s.task_id for s in first[LEARNABLE]] == [s.task_id for s in second[LEARNABLE]]
    assert [s.task_id for s in first[EASY]] == [s.task_id for s in second[EASY]]
    assert [s.task_id for s in first[CURRICULUM_BRIDGE]] == [
        s.task_id for s in second[CURRICULUM_BRIDGE]
    ]
    path.unlink(missing_ok=True)


def test_build_learnability_pool_returns_metadata(tmp_path: Path) -> None:
    scenarios = _make_pool_scenarios()
    sidecar_rows = _make_sidecar_rows(scenarios)
    path = _write_sidecar(tmp_path, sidecar_rows)
    sidecar = load_learnability_sidecar(path)

    config = LearnabilityPoolConfig(
        enabled=True,
        sidecar_path=path,
        seed=42,
    )
    pool = build_learnability_pool(scenarios, sidecar, config, target_size=10)

    assert len(pool.learnable) == 8
    assert len(pool.easy_canary) == 1
    assert len(pool.curriculum_bridge) == 1
    assert pool.pool_version.startswith("learnability-v1-")
    assert pool.observed_counts[LEARNABLE] == 8
    assert pool.observed_counts[EASY] == 1
    assert pool.observed_counts[CURRICULUM_BRIDGE] == 1
    total = len(pool.all_scenarios)
    assert total == 10
    assert abs(pool.observed_fractions[LEARNABLE] - 8 / 10) < 1e-9


def test_build_learnability_pool_no_target_keeps_all(tmp_path: Path) -> None:
    scenarios = _make_pool_scenarios()
    sidecar_rows = _make_sidecar_rows(scenarios)
    path = _write_sidecar(tmp_path, sidecar_rows)
    sidecar = load_learnability_sidecar(path)

    config = LearnabilityPoolConfig(enabled=True, sidecar_path=path)
    pool = build_learnability_pool(scenarios, sidecar, config, target_size=None)
    assert len(pool.all_scenarios) == 14
    assert pool.observed_counts[LEARNABLE] == 8
    assert pool.observed_counts[EASY] == 3
    assert pool.observed_counts[CURRICULUM_BRIDGE] == 3


# ---------------------------------------------------------------------------
# Pool metadata tests
# ---------------------------------------------------------------------------


def test_learnability_pool_metadata_contains_probe_info(tmp_path: Path) -> None:
    scenarios = _make_pool_scenarios()
    sidecar_rows = _make_sidecar_rows(scenarios)
    path = _write_sidecar(tmp_path, sidecar_rows)
    sidecar = load_learnability_sidecar(path)

    config = LearnabilityPoolConfig(enabled=True, sidecar_path=path)
    pool = build_learnability_pool(scenarios, sidecar, config)
    meta = learnability_pool_metadata(pool)

    assert meta["pool_version"].startswith("learnability-v1-")
    assert meta["sidecar_path"] == str(path)
    assert meta["sidecar_hash"] is not None
    assert meta["probe_checkpoint"] == "ckpt/sft-base"
    assert meta["probe_date"] == "2026-07-13"
    assert meta["pass_criterion"] == "strict_success==1"
    assert "observed_counts" in meta
    assert "observed_fractions" in meta
    assert meta["total_scenarios"] == 14


def test_learnability_pool_metrics_returns_floats(tmp_path: Path) -> None:
    scenarios = _make_pool_scenarios()
    sidecar_rows = _make_sidecar_rows(scenarios)
    path = _write_sidecar(tmp_path, sidecar_rows)
    sidecar = load_learnability_sidecar(path)

    config = LearnabilityPoolConfig(enabled=True, sidecar_path=path)
    pool = build_learnability_pool(scenarios, sidecar, config, target_size=10)
    metrics = learnability_pool_metrics(pool)

    assert metrics["pool/learnable_count"] == 8.0
    assert metrics["pool/easy_canary_count"] == 1.0
    assert metrics["pool/curriculum_bridge_count"] == 1.0
    assert metrics["pool/total_scenarios"] == 10.0
    assert all(isinstance(v, float) for v in metrics.values())


# ---------------------------------------------------------------------------
# Learnability bucket metrics tests
# ---------------------------------------------------------------------------


def test_selected_learnability_metrics_counts_by_bucket(tmp_path: Path) -> None:
    scenarios = _make_pool_scenarios()
    sidecar_rows = _make_sidecar_rows(scenarios)
    path = _write_sidecar(tmp_path, sidecar_rows)
    sidecar = load_learnability_sidecar(path)

    config = LearnabilityPoolConfig(enabled=True, sidecar_path=path)
    pool = build_learnability_pool(scenarios, sidecar, config)

    # Select a batch of scenarios
    batch = pool.learnable[:4] + pool.easy_canary[:1]
    metrics = selected_learnability_metrics(batch, pool.bucket_by_unit_key)
    assert metrics["sampler/learnability/learnable/selected_groups"] == 4.0
    assert metrics["sampler/learnability/easy/selected_groups"] == 1.0
    assert "sampler/learnability/curriculum_bridge/selected_groups" not in metrics


# ---------------------------------------------------------------------------
# Sampler integration tests
# ---------------------------------------------------------------------------


def test_sampler_disabled_path_unchanged() -> None:
    """When learnability_pool_enabled=False, sampler delegates to legacy path."""
    scenarios = _make_pool_scenarios()
    cfg = ScenarioSamplerConfig(variance_aware=False)

    for step in range(8):
        assert select_train_step_scenarios(
            scenarios, step=step, groups_per_step=4, config=cfg
        ) == natural_cyclic_select(scenarios, step=step, groups_per_step=4)


def test_sampler_learnability_pool_enabled_selects_proportionally(tmp_path: Path) -> None:
    scenarios = _make_pool_scenarios()
    sidecar_rows = _make_sidecar_rows(scenarios)
    path = _write_sidecar(tmp_path, sidecar_rows)
    sidecar = load_learnability_sidecar(path)

    config = LearnabilityPoolConfig(enabled=True, sidecar_path=path)
    pool = build_learnability_pool(scenarios, sidecar, config)

    cfg = ScenarioSamplerConfig(
        learnability_pool_enabled=True,
        learnability_bucket_by_unit_key=pool.bucket_by_unit_key,
        learnable_fraction=0.8,
        easy_canary_fraction=0.1,
        curriculum_bridge_fraction=0.1,
        seed=42,
    )

    counts: dict[str, int] = {}
    for step in range(20):
        batch = select_train_step_scenarios(
            pool.all_scenarios, step=step, groups_per_step=10, config=cfg
        )
        for item in batch:
            key = sampling_unit_key(item)
            bucket = pool.bucket_by_unit_key.get(key, "unknown")
            counts[bucket] = counts.get(bucket, 0) + 1

    # Learnable should dominate (80% target)
    assert counts.get(LEARNABLE, 0) > counts.get(EASY, 0)
    assert counts.get(LEARNABLE, 0) > counts.get(TOO_HARD, 0)
    # Easy and curriculum (too_hard) should both appear
    assert counts.get(EASY, 0) > 0
    assert counts.get(TOO_HARD, 0) > 0


def test_sampler_learnability_pool_pair_integrity(tmp_path: Path) -> None:
    """Pair units are never split across learnability buckets."""
    scenarios = [
        _scenario("pair-a", pair_id="p1", pair_side="A", expected="Finish"),
        _scenario("pair-b", pair_id="p1", pair_side="B", expected="Escalate"),
        *[_scenario(f"solo-{idx}", expected="Finish") for idx in range(20)],
    ]
    sidecar_rows = [
        _sidecar_row_dict("pair-a", LEARNABLE, expected="Finish"),
        _sidecar_row_dict("pair-b", EASY, expected="Escalate"),
        *[
            _sidecar_row_dict(
                f"solo-{idx}",
                LEARNABLE if idx % 3 != 0 else EASY,
                expected="Finish",
            )
            for idx in range(20)
        ],
    ]
    path = _write_sidecar(tmp_path, sidecar_rows)
    sidecar = load_learnability_sidecar(path)

    config = LearnabilityPoolConfig(enabled=True, sidecar_path=path)
    pool = build_learnability_pool(scenarios, sidecar, config)

    cfg = ScenarioSamplerConfig(
        learnability_pool_enabled=True,
        learnability_bucket_by_unit_key=pool.bucket_by_unit_key,
        learnable_fraction=0.8,
        easy_canary_fraction=0.1,
        curriculum_bridge_fraction=0.1,
        seed=7,
    )

    for step in range(10):
        batch = select_train_step_scenarios(
            pool.all_scenarios, step=step, groups_per_step=8, config=cfg
        )
        # If pair-a is in batch, pair-b must also be in batch
        pair_a_ids = {s.task_id for s in batch if s.pair_id == "p1" and s.pair_side == "A"}
        pair_b_ids = {s.task_id for s in batch if s.pair_id == "p1" and s.pair_side == "B"}
        if pair_a_ids:
            assert pair_b_ids, "pair unit split: pair-a selected without pair-b"
        if pair_b_ids:
            assert pair_a_ids, "pair unit split: pair-b selected without pair-a"


def test_sampler_learnability_determinism(tmp_path: Path) -> None:
    scenarios = _make_pool_scenarios()
    sidecar_rows = _make_sidecar_rows(scenarios)
    path = _write_sidecar(tmp_path, sidecar_rows)
    sidecar = load_learnability_sidecar(path)

    config = LearnabilityPoolConfig(enabled=True, sidecar_path=path)
    pool = build_learnability_pool(scenarios, sidecar, config)

    cfg = ScenarioSamplerConfig(
        learnability_pool_enabled=True,
        learnability_bucket_by_unit_key=pool.bucket_by_unit_key,
        seed=42,
    )

    first = select_train_step_scenarios(pool.all_scenarios, step=3, groups_per_step=8, config=cfg)
    second = select_train_step_scenarios(pool.all_scenarios, step=3, groups_per_step=8, config=cfg)
    assert [s.task_id for s in first] == [s.task_id for s in second]
    # Different step should generally differ (not strictly required, but likely)
    # We only assert determinism (same step = same result)


def test_sampler_config_metrics_includes_learnability_fields() -> None:
    cfg = ScenarioSamplerConfig(
        learnability_pool_enabled=True,
        learnable_fraction=0.8,
        easy_canary_fraction=0.1,
        curriculum_bridge_fraction=0.1,
    )
    metrics = sampler_config_metrics(cfg)
    assert metrics["sampler/learnability_pool_enabled"] == 1.0
    assert metrics["sampler/learnable_fraction"] == 0.8
    assert metrics["sampler/easy_canary_fraction"] == 0.1
    assert metrics["sampler/curriculum_bridge_fraction"] == 0.1

    cfg_disabled = ScenarioSamplerConfig()
    metrics_disabled = sampler_config_metrics(cfg_disabled)
    assert metrics_disabled["sampler/learnability_pool_enabled"] == 0.0


def test_sampler_escalate_formal_quota_not_excluded(tmp_path: Path) -> None:
    """When learnability pool is enabled, Escalate buckets are NOT baseline-excluded.

    The config built by _scenario_sampler_config must have empty
    baseline_excluded_buckets and zero boundary_canary_interval_steps.
    """
    from phase6.art.train_grpo import GRPOTrainConfig, _scenario_sampler_config

    train_config = GRPOTrainConfig(
        learnability_pool_enabled=True,
        learnability_sidecar_path=tmp_path / "sidecar.jsonl",
        variance_aware_baseline_excluded_buckets=frozenset({("loan_repayment_query", "Escalate")}),
        variance_aware_boundary_canary_interval_steps=4,
        variance_aware_boundary_canary_buckets=(("loan_repayment_query", "Escalate"),),
    )

    # Build a minimal mock pool for the config builder
    from phase6.art.learnability_pool import LearnabilityPool, LearnabilitySidecar

    mock_sidecar = LearnabilitySidecar(
        rows={},
        path=tmp_path / "sidecar.jsonl",
        file_hash="abc123",
        probe_checkpoint="ckpt",
        probe_date="2026-07-13",
        pass_criterion="strict_success==1",
        pool_version="learnability-v1-abc123",
        sampling_params=None,
    )
    mock_pool = LearnabilityPool(
        learnable=[],
        easy_canary=[],
        curriculum_bridge=[],
        bucket_by_unit_key={},
        sidecar=mock_sidecar,
        config=LearnabilityPoolConfig(enabled=True),
    )

    cfg = _scenario_sampler_config(train_config, learnability_pool=mock_pool)
    # Escalate is NOT baseline-excluded when learnability pool is on
    assert cfg.baseline_excluded_buckets == frozenset()
    # Canary is NOT periodic
    assert cfg.boundary_canary_interval_steps == 0
    assert cfg.boundary_canary_buckets == ()
    # Learnability pool is enabled
    assert cfg.learnability_pool_enabled is True


# ---------------------------------------------------------------------------
# Fraction validation tests
# ---------------------------------------------------------------------------


def test_validate_fractions_normalizes_non_unit_sum() -> None:
    f_l, f_e, f_c = validate_fractions(0.8, 0.1, 0.1)
    assert abs(f_l + f_e + f_c - 1.0) < 1e-9

    f_l2, _f_e2, _f_c2 = validate_fractions(1.0, 1.0, 1.0)
    assert abs(f_l2 - 1 / 3) < 1e-9


def test_validate_fractions_rejects_negative() -> None:
    with pytest.raises(ValueError, match="must be in"):
        validate_fractions(-0.1, 0.1, 1.0)


def test_validate_fractions_rejects_zero_sum() -> None:
    with pytest.raises(ValueError, match="must sum to > 0"):
        validate_fractions(0.0, 0.0, 0.0)


# ---------------------------------------------------------------------------
# Legacy fallback tests
# ---------------------------------------------------------------------------


def test_build_learnability_pool_missing_coverage_raises_without_fallback(tmp_path: Path) -> None:
    scenarios = _make_pool_scenarios()
    # Sidecar missing some task_ids
    sidecar_rows = [_sidecar_row_dict("learn-0", LEARNABLE)]
    path = _write_sidecar(tmp_path, sidecar_rows)
    sidecar = load_learnability_sidecar(path)

    config = LearnabilityPoolConfig(
        enabled=True,
        sidecar_path=path,
        require_full_coverage=True,
        allow_legacy_fallback=False,
    )
    with pytest.raises(SidecarError, match="not found in sidecar"):
        build_learnability_pool(scenarios, sidecar, config)


# ---------------------------------------------------------------------------
# Blocker 1 regression: per-bucket budget with non-empty bucket_weights
# ---------------------------------------------------------------------------


def test_sampler_80_10_10_preserved_with_non_empty_bucket_weights(tmp_path: Path) -> None:
    """Non-empty Escalate/boundary bucket_weights must not double the learnable
    allocation or erase the 80/10/10 composition.
    """
    # Build a pool with enough tasks in each bucket.
    scenarios: list[RLTaskScenario] = []
    for idx in range(20):
        scenarios.append(_scenario(f"learn-{idx}", expected="Finish"))
    for idx in range(5):
        scenarios.append(_scenario(f"easy-{idx}", expected="Finish"))
    for idx in range(5):
        scenarios.append(
            _scenario(f"hard-{idx}", task_type="loan_repayment_query", expected="Escalate")
        )
    sidecar_rows = _make_sidecar_rows(scenarios)
    path = _write_sidecar(tmp_path, sidecar_rows)
    sidecar = load_learnability_sidecar(path)

    config = LearnabilityPoolConfig(enabled=True, sidecar_path=path)
    pool = build_learnability_pool(scenarios, sidecar, config)

    # Non-empty bucket_weights for Escalate (formal quota, not baseline-excluded).
    cfg = ScenarioSamplerConfig(
        learnability_pool_enabled=True,
        learnability_bucket_by_unit_key=pool.bucket_by_unit_key,
        learnable_fraction=0.8,
        easy_canary_fraction=0.1,
        curriculum_bridge_fraction=0.1,
        bucket_weights={
            ("loan_repayment_query", "Escalate"): 1.0,
            ("loan_repayment_query", "Finish"): 1.0,
        },
        seed=42,
    )

    groups_per_step = 10
    counts: dict[str, int] = {}
    for step in range(30):
        batch = select_train_step_scenarios(
            pool.all_scenarios, step=step, groups_per_step=groups_per_step, config=cfg
        )
        step_counts: dict[str, int] = {}
        for item in batch:
            key = sampling_unit_key(item)
            bucket = pool.bucket_by_unit_key.get(key, "unknown")
            counts[bucket] = counts.get(bucket, 0) + 1
            step_counts[bucket] = step_counts.get(bucket, 0) + 1
        assert step_counts == {LEARNABLE: 8, EASY: 1, TOO_HARD: 1}

    total = sum(counts.values())
    # Learnable must be approximately 80% of total, not doubled by weights.
    learnable_frac = counts.get(LEARNABLE, 0) / total if total else 0.0
    assert 0.65 < learnable_frac < 0.90, (
        f"learnable fraction {learnable_frac:.2%} is outside 65-90% range; counts={counts}"
    )
    # Easy and curriculum must both appear and not be erased.
    assert counts.get(EASY, 0) > 0, f"easy bucket erased; counts={counts}"
    assert counts.get(TOO_HARD, 0) > 0, f"curriculum bucket erased; counts={counts}"


# ---------------------------------------------------------------------------
# Blocker 2 regression: allow_legacy_fallback + partial coverage → whole-pool fallback
# ---------------------------------------------------------------------------


def test_build_pool_partial_coverage_with_fallback_raises_not_silently_mixes(
    tmp_path: Path,
) -> None:
    """When require_full_coverage=True and allow_legacy_fallback=True, a partial
    sidecar must raise SidecarError (caught by caller for whole-pool fallback),
    not silently map missing tasks to too_hard.
    """
    scenarios = _make_pool_scenarios()
    # Sidecar covers only 1 of 14 tasks.
    sidecar_rows = [_sidecar_row_dict("learn-0", LEARNABLE)]
    path = _write_sidecar(tmp_path, sidecar_rows)
    sidecar = load_learnability_sidecar(path)

    config = LearnabilityPoolConfig(
        enabled=True,
        sidecar_path=path,
        require_full_coverage=True,
        allow_legacy_fallback=True,
    )
    # Must raise, not silently mix unprobed tasks as too_hard.
    with pytest.raises(SidecarError, match="not found in sidecar"):
        build_learnability_pool(scenarios, sidecar, config)


def test_build_pool_partial_coverage_without_require_explicitly_filters(
    tmp_path: Path,
) -> None:
    """When require_full_coverage=False, unprobed tasks are explicitly filtered
    out, not silently mixed as too_hard.
    """
    scenarios = _make_pool_scenarios()
    # Sidecar covers only learnable tasks (8 of 14).
    sidecar_rows = [_sidecar_row_dict(f"learn-{idx}", LEARNABLE) for idx in range(8)]
    path = _write_sidecar(tmp_path, sidecar_rows)
    sidecar = load_learnability_sidecar(path)

    config = LearnabilityPoolConfig(
        enabled=True,
        sidecar_path=path,
        require_full_coverage=False,
        allow_legacy_fallback=False,
    )
    pool = build_learnability_pool(scenarios, sidecar, config)

    # Only probed tasks (learnable) should be in the pool; no easy/too_hard.
    assert len(pool.learnable) == 8
    assert len(pool.easy_canary) == 0
    assert len(pool.curriculum_bridge) == 0
    # Unprobed tasks must not appear in the pool.
    all_task_ids = {s.task_id for s in pool.all_scenarios}
    assert "easy-0" not in all_task_ids
    assert "hard-0" not in all_task_ids


def test_build_pool_partial_coverage_excludes_incomplete_pair_unit(tmp_path: Path) -> None:
    scenarios = [
        _scenario("pair-a", pair_id="pair-1", pair_side="A"),
        _scenario("pair-b", pair_id="pair-1", pair_side="B"),
        _scenario("solo"),
    ]
    path = _write_sidecar(
        tmp_path,
        [
            _sidecar_row_dict("pair-a", LEARNABLE),
            _sidecar_row_dict("solo", LEARNABLE),
        ],
    )
    sidecar = load_learnability_sidecar(path)
    pool = build_learnability_pool(
        scenarios,
        sidecar,
        LearnabilityPoolConfig(
            enabled=True,
            sidecar_path=path,
            require_full_coverage=False,
        ),
    )

    assert [scenario.task_id for scenario in pool.all_scenarios] == ["solo"]


def test_build_pool_partial_coverage_keeps_fully_covered_pair_unit(tmp_path: Path) -> None:
    scenarios = [
        _scenario("pair-a", pair_id="pair-1", pair_side="A"),
        _scenario("pair-b", pair_id="pair-1", pair_side="B"),
    ]
    path = _write_sidecar(
        tmp_path,
        [
            _sidecar_row_dict("pair-a", LEARNABLE),
            _sidecar_row_dict("pair-b", EASY),
        ],
    )
    sidecar = load_learnability_sidecar(path)
    pool = build_learnability_pool(
        scenarios,
        sidecar,
        LearnabilityPoolConfig(
            enabled=True,
            sidecar_path=path,
            require_full_coverage=False,
        ),
    )

    assert {scenario.task_id for scenario in pool.learnable} == {"pair-a", "pair-b"}


# ---------------------------------------------------------------------------
# Blocker 3 regression: validate sidecar task_type/expected vs scenarios
# ---------------------------------------------------------------------------


def test_unit_learnability_bucket_rejects_task_type_mismatch(tmp_path: Path) -> None:
    sidecar_rows = [
        _sidecar_row_dict("t1", LEARNABLE, task_type="withdrawal_for_rent"),
    ]
    path = _write_sidecar(tmp_path, sidecar_rows)
    sidecar = load_learnability_sidecar(path)

    unit = [_scenario("t1", task_type="loan_repayment_query")]
    with pytest.raises(SidecarError, match=r"sidecar task_type.*does not match"):
        unit_learnability_bucket(unit, sidecar)


def test_unit_learnability_bucket_rejects_expected_terminal_mismatch(tmp_path: Path) -> None:
    sidecar_rows = [
        _sidecar_row_dict("t1", LEARNABLE, expected="Escalate"),
    ]
    path = _write_sidecar(tmp_path, sidecar_rows)
    sidecar = load_learnability_sidecar(path)

    unit = [_scenario("t1", expected="Finish")]
    with pytest.raises(SidecarError, match=r"expected_terminal_action.*does not match"):
        unit_learnability_bucket(unit, sidecar)


def test_parse_sidecar_row_rejects_pass_rate_inconsistency() -> None:
    row = _sidecar_row_dict("t1", LEARNABLE, k=8, success_count=3)
    row["pass_rate"] = 0.5  # should be 3/8 = 0.375
    with pytest.raises(SidecarError, match=r"pass_rate.*does not match"):
        parse_sidecar_row(row)


def test_parse_sidecar_row_rejects_bucket_inconsistency() -> None:
    # success_count=8, k=8 → should be easy, but bucket says learnable
    row = _sidecar_row_dict("t1", LEARNABLE, k=8, success_count=8)
    with pytest.raises(SidecarError, match=r"learnability_bucket.*inconsistent"):
        parse_sidecar_row(row)

    # success_count=0, k=8 → should be too_hard, but bucket says easy
    row = _sidecar_row_dict("t1", EASY, k=8, success_count=0)
    with pytest.raises(SidecarError, match=r"learnability_bucket.*inconsistent"):
        parse_sidecar_row(row)

    # success_count=3, k=8 → should be learnable, but bucket says easy
    row = _sidecar_row_dict("t1", EASY, k=8, success_count=3)
    with pytest.raises(SidecarError, match=r"learnability_bucket.*inconsistent"):
        parse_sidecar_row(row)


# ---------------------------------------------------------------------------
# Blocker 4 regression: sampling_params preserved in metadata
# ---------------------------------------------------------------------------


def test_sidecar_preserves_sampling_params(tmp_path: Path) -> None:
    params = {"agent_temperature": 1.0, "rollouts_per_task": 8, "max_turns": 15}
    rows = [_sidecar_row_dict("t1", LEARNABLE, sampling_params=params)]
    path = _write_sidecar(tmp_path, rows)
    sidecar = load_learnability_sidecar(path)
    assert sidecar.sampling_params == params

    scenarios = [_scenario("t1")]
    config = LearnabilityPoolConfig(enabled=True, sidecar_path=path)
    pool = build_learnability_pool(scenarios, sidecar, config)
    meta = learnability_pool_metadata(pool)
    assert meta["sampling_params"] == params


def test_sidecar_rejects_inconsistent_sampling_params(tmp_path: Path) -> None:
    rows = [
        _sidecar_row_dict("t1", LEARNABLE, sampling_params={"agent_temperature": 1.0}),
        _sidecar_row_dict("t2", EASY, sampling_params={"agent_temperature": 0.8}),
    ]
    path = _write_sidecar(tmp_path, rows)
    with pytest.raises(SidecarError, match="inconsistent sampling_params"):
        load_learnability_sidecar(path)


# ---------------------------------------------------------------------------
# Blocker 5 regression: no duplicate units in composition
# ---------------------------------------------------------------------------


def test_compose_pool_no_duplicate_units_with_pairs(tmp_path: Path) -> None:
    """Composition with pair-sized units must not duplicate any unit."""
    scenarios: list[RLTaskScenario] = []
    # 5 learnable pairs (10 scenarios) + 2 easy solo + 2 too_hard solo
    for idx in range(5):
        scenarios.append(_scenario(f"learn-a-{idx}", pair_id=f"lp-{idx}", pair_side="A"))
        scenarios.append(_scenario(f"learn-b-{idx}", pair_id=f"lp-{idx}", pair_side="B"))
    for idx in range(2):
        scenarios.append(_scenario(f"easy-{idx}"))
    for idx in range(2):
        scenarios.append(_scenario(f"hard-{idx}", expected="Escalate"))

    sidecar_rows = _make_sidecar_rows(scenarios)
    path = _write_sidecar(tmp_path, sidecar_rows)
    sidecar = load_learnability_sidecar(path)

    units_by_bucket, _ = bucket_sampling_units(scenarios, sidecar)
    # Target size that forces fitting around pair sizes.
    composed = compose_learnability_pool(
        units_by_bucket, target_size=7, fractions=(0.8, 0.1, 0.1), seed=42
    )
    all_scenarios = composed[LEARNABLE] + composed[EASY] + composed[CURRICULUM_BRIDGE]
    # No task_id should appear more than once.
    task_ids = [s.task_id for s in all_scenarios]
    assert len(task_ids) == len(set(task_ids)), f"duplicate task_ids: {task_ids}"
    # No sampling unit should be duplicated: a pair unit has 2 scenarios with
    # the same key, so the max count per key is 2 (pair) or 1 (solo).  A
    # duplicate would show 4 scenarios for one pair key.
    key_counts: dict[str, int] = {}
    for s in all_scenarios:
        key = sampling_unit_key(s)
        key_counts[key] = key_counts.get(key, 0) + 1
    for key, count in key_counts.items():
        assert count <= 2, f"unit key {key!r} has {count} scenarios (duplicate unit)"
