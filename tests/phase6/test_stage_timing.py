"""Contract tests for the Phase 6 per-stage rollout timing accumulator."""

from __future__ import annotations

from phase6.art.stage_timing import STAGES, StageBreakdown


def test_add_accumulates_seconds_and_counts() -> None:
    breakdown = StageBreakdown()
    breakdown.add("agent", 1.0)
    breakdown.add("agent", 0.5)
    breakdown.add("simulator", 2.0)

    assert breakdown.seconds["agent"] == 1.5
    assert breakdown.counts["agent"] == 2
    assert breakdown.seconds["simulator"] == 2.0
    assert breakdown.counts["simulator"] == 1
    assert breakdown.total == 3.5


def test_metrics_emits_fraction_and_calls_for_every_stage() -> None:
    breakdown = StageBreakdown()
    breakdown.add("agent", 3.0)
    breakdown.add("reward", 1.0)

    metrics = breakdown.metrics()
    for stage in STAGES:
        assert f"rollout_stage/{stage}_s" in metrics
        assert f"rollout_stage/{stage}_frac" in metrics
        assert f"rollout_stage/{stage}_calls" in metrics
    assert metrics["rollout_stage/agent_frac"] == 0.75
    assert metrics["rollout_stage/reward_frac"] == 0.25
    assert metrics["rollout_stage/total_busy_s"] == 4.0


def test_empty_breakdown_is_safe() -> None:
    breakdown = StageBreakdown()
    assert breakdown.total == 0.0
    # No division-by-zero on empty totals.
    metrics = breakdown.metrics()
    assert metrics["rollout_stage/agent_frac"] == 0.0
    assert "total=0.0s" in breakdown.summary_line()
