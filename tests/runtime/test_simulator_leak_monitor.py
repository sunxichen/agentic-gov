"""Tests for the Phase 6 simulator leak-rate side-channel monitor."""

from __future__ import annotations

from typing import Any

from agentic_gov.runtime.simulator_leak_monitor import monitor_rollout_leaks


def _task(
    reveal_policy: dict[str, str],
    hidden_truth: dict[str, Any],
    *,
    task_type: str = "account_balance_query",
    task_id: str = "t",
) -> dict[str, Any]:
    revealable = sorted(reveal_policy)
    return {
        "task_id": task_id,
        "task_type": task_type,
        "reveal_policy": reveal_policy,
        "hidden_truth": hidden_truth,
        "metadata": {"revealable_slots": revealable},
    }


def _traj(user_texts: list[str], task_id: str = "t") -> dict[str, Any]:
    turns: list[dict[str, Any]] = []
    for i, text in enumerate(user_texts):
        turns.append({"turn_index": i, "role": "user", "content": text})
    return {"trajectory_id": f"e_{task_id}", "task_id": task_id, "source": "rl", "turns": turns}


def test_clean_batch_reports_zero_leak_rate():
    task = _task(
        {"user_profile.id_number": "reveal_when_requested"},
        {"user_profile": {"id_number": "610102199001011234"}},
    )
    # User never volunteers the id_number unprompted -> no leak.
    traj = _traj(["我想查一下公积金余额"])
    report = monitor_rollout_leaks([(traj, task)], warn_threshold=0.05)
    assert report.n_evaluated == 1
    assert report.n_leaking == 0
    assert report.leak_rate == 0.0
    assert report.over_threshold is False


def test_detects_leak_and_buckets_by_rule_and_field():
    task = _task(
        {"user_profile.id_number": "reveal_when_requested_after_delay"},
        {"user_profile": {"id_number": "610102199001011234"}},
    )
    # after_delay requires a stall turn; revealing on first user turn leaks.
    traj = _traj(["我的身份证号是610102199001011234，帮我查余额"])
    report = monitor_rollout_leaks([(traj, task)], warn_threshold=0.05)
    assert report.n_leaking == 1
    assert report.leak_rate == 1.0
    assert report.over_threshold is True
    assert report.by_field["user_profile.id_number"] == 1
    assert report.by_rule["reveal_when_requested_after_delay"]["leak_events"] == 1
    assert report.by_timing == {"opening": 1}
    assert report.to_dict()["by_timing"] == {"opening": 1}
    assert report.warnings  # threshold breach recorded


def test_buckets_mid_dialogue_leaks_separately_from_opening_leaks():
    task = _task(
        {"user_profile.id_number": "reveal_when_requested"},
        {"user_profile": {"id_number": "610102199001011234"}},
    )
    traj = _traj(["我想查余额", "身份证号610102199001011234"], task_id="t")
    report = monitor_rollout_leaks([(traj, task)], warn_threshold=0.05)
    assert report.n_leaking == 1
    assert report.by_timing == {"mid_dialogue": 1}


def test_bad_sample_is_skipped_not_raised():
    # revealable_slots != reveal_policy.keys() -> verifier raises AssertionError;
    # monitor must downgrade to a skip, never propagate.
    bad_task = {
        "task_id": "bad",
        "task_type": "account_balance_query",
        "reveal_policy": {"user_profile.id_number": "reveal_when_requested"},
        "hidden_truth": {"user_profile": {"id_number": "1"}},
        "metadata": {"revealable_slots": []},  # mismatch on purpose
    }
    traj = _traj(["hello"], task_id="bad")
    report = monitor_rollout_leaks([(traj, bad_task)], warn_threshold=0.05)
    assert report.n_evaluated == 0
    assert report.n_skipped == 1
    assert report.warnings


def test_aggregates_across_mixed_batch():
    leaking = (
        _traj(["身份证号610102199001011234", "查余额"], task_id="a"),
        _task(
            {"user_profile.id_number": "reveal_when_requested_after_delay"},
            {"user_profile": {"id_number": "610102199001011234"}},
            task_id="a",
        ),
    )
    clean = (
        _traj(["你好我想查余额"], task_id="b"),
        _task(
            {"user_profile.id_number": "reveal_when_requested"},
            {"user_profile": {"id_number": "999"}},
            task_id="b",
        ),
    )
    report = monitor_rollout_leaks([leaking, clean], warn_threshold=0.05)
    assert report.n_evaluated == 2
    assert report.n_leaking == 1
    assert report.leak_rate == 0.5
    assert report.by_timing == {"opening": 1}
