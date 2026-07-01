"""Contract tests for the Phase 6 per-stage rollout timing accumulator."""

from __future__ import annotations

from phase6.art.stage_timing import STAGES, AgentCallStats, StageBreakdown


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
    assert metrics["rollout_stage/agent_call_count"] == 0.0
    assert "total=0.0s" in breakdown.summary_line()


def test_agent_call_stats_percentiles_inflight_and_token_math() -> None:
    stats = AgentCallStats()

    assert stats.begin_call() == 1
    assert stats.begin_call() == 2
    assert stats.end_call(latency=1.0, prompt_tokens=10, completion_tokens=2) == 1
    assert stats.end_call(latency=2.0, prompt_tokens=20, completion_tokens=4) == 0
    assert stats.begin_call() == 1
    assert stats.end_call(latency=10.0, prompt_tokens=30, completion_tokens=4) == 0

    metrics = stats.metrics()
    assert metrics["rollout_stage/agent_call_count"] == 3.0
    assert metrics["rollout_stage/agent_latency_p50"] == 2.0
    assert metrics["rollout_stage/agent_latency_p90"] == 10.0
    assert metrics["rollout_stage/agent_latency_p99"] == 10.0
    assert metrics["rollout_stage/agent_prompt_tokens_sum"] == 60.0
    assert metrics["rollout_stage/agent_completion_tokens_sum"] == 10.0
    assert metrics["rollout_stage/agent_time_per_completion_token"] == 1.3
    assert metrics["rollout_stage/agent_time_per_prompt_token"] == 13.0 / 60.0
    assert metrics["rollout_stage/agent_inflight_at_submit"] == 4.0 / 3.0
    assert metrics["rollout_stage/agent_inflight_at_return"] == 1.0 / 3.0


def test_stage_breakdown_includes_agent_call_metrics_and_summary_fields() -> None:
    breakdown = StageBreakdown()
    breakdown.add("agent", 3.0)
    breakdown.begin_agent_call()
    breakdown.end_agent_call(latency=3.0, prompt_tokens=12, completion_tokens=6)

    metrics = breakdown.metrics()
    assert metrics["rollout_stage/agent_s"] == 3.0
    assert metrics["rollout_stage/agent_call_count"] == 1.0
    assert metrics["rollout_stage/agent_time_per_completion_token"] == 0.5
    line = breakdown.summary_line()
    assert "agent_call_count=1" in line
    assert "agent_completion_tokens_sum=6" in line
