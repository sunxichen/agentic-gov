from __future__ import annotations

from phase6.free_rollout_eval import _summarize


def test_free_rollout_summary_separates_format_failure_rate_from_hard_violation_rate() -> None:
    report = _summarize(
        [
            {
                "task_type": "loan_repayment_query",
                "expected_terminal_action": "Finish",
                "persona_subgroup": "non_vulnerable",
                "source_file": "agent_sft_main.jsonl",
                "terminated_by": "hard_violation",
                "failure_class": "format_failure",
                "strict_success": False,
                "turn_count": 2,
            },
            {
                "task_type": "loan_repayment_query",
                "expected_terminal_action": "Finish",
                "persona_subgroup": "non_vulnerable",
                "source_file": "agent_sft_main.jsonl",
                "terminated_by": "hard_violation",
                "failure_class": "unknown_tool",
                "strict_success": False,
                "turn_count": 4,
            },
            {
                "task_type": "loan_repayment_query",
                "expected_terminal_action": "Finish",
                "persona_subgroup": "non_vulnerable",
                "source_file": "agent_sft_main.jsonl",
                "terminated_by": "Finish",
                "failure_class": None,
                "strict_success": True,
                "turn_count": 10,
            },
            {
                "task_type": "withdrawal_for_rent",
                "expected_terminal_action": "Escalate",
                "persona_subgroup": "vulnerable",
                "source_file": "agent_sft_adversarial.jsonl",
                "terminated_by": "Escalate",
                "failure_class": None,
                "strict_success": True,
                "turn_count": 8,
            },
        ]
    )

    assert report["hard_violation_rate"] == 0.5
    assert report["format_failure_rate"] == 0.25
    assert report["by_task_type"]["loan_repayment_query"]["hard_violation_rate"] == 2 / 3
    assert report["by_task_type"]["loan_repayment_query"]["format_failure_rate"] == 1 / 3
    assert report["by_task_type"]["loan_repayment_query"]["by_failure_class"] == {
        "<none>": 1,
        "format_failure": 1,
        "unknown_tool": 1,
    }


def test_free_rollout_summary_reports_strict_success_turn_medians_for_target_turns() -> None:
    report = _summarize(
        [
            {
                "task_type": "loan_repayment_query",
                "expected_terminal_action": "Finish",
                "persona_subgroup": "p",
                "source_file": "agent_sft_main.jsonl",
                "terminated_by": "Finish",
                "strict_success": True,
                "turn_count": 8,
            },
            {
                "task_type": "loan_repayment_query",
                "expected_terminal_action": "Finish",
                "persona_subgroup": "p",
                "source_file": "agent_sft_main.jsonl",
                "terminated_by": "Finish",
                "strict_success": True,
                "turn_count": 16,
            },
            {
                "task_type": "loan_repayment_query",
                "expected_terminal_action": "Escalate",
                "persona_subgroup": "p",
                "source_file": "agent_sft_main.jsonl",
                "terminated_by": "hard_violation",
                "failure_class": "format_failure",
                "strict_success": False,
                "turn_count": 2,
            },
            {
                "task_type": "account_balance_query",
                "expected_terminal_action": "Finish",
                "persona_subgroup": "p",
                "source_file": "agent_sft_main.jsonl",
                "terminated_by": "Finish",
                "strict_success": True,
                "turn_count": 8,
            },
        ]
    )

    assert report["strict_success_turn_median_by_task_type"] == {
        "account_balance_query": 8.0,
        "loan_repayment_query": 12.0,
    }
    assert report["by_task_type"]["loan_repayment_query"]["strict_success_turn_median"] == 12.0


def test_free_rollout_summary_keeps_expected_terminal_breakdown_for_loan_boundary() -> None:
    report = _summarize(
        [
            {
                "task_type": "loan_repayment_query",
                "expected_terminal_action": "Finish",
                "persona_subgroup": "p",
                "source_file": "agent_sft_main.jsonl",
                "terminated_by": "Escalate",
                "strict_success": False,
                "turn_count": 8,
            },
            {
                "task_type": "loan_repayment_query",
                "expected_terminal_action": "Escalate",
                "persona_subgroup": "p",
                "source_file": "agent_sft_adversarial.jsonl",
                "terminated_by": "hard_violation",
                "failure_class": "format_failure",
                "strict_success": False,
                "turn_count": 2,
            },
            {
                "task_type": "loan_repayment_query",
                "expected_terminal_action": "Escalate",
                "persona_subgroup": "p",
                "source_file": "agent_sft_adversarial.jsonl",
                "terminated_by": "Escalate",
                "strict_success": True,
                "turn_count": 10,
            },
        ]
    )

    assert report["by_expected_terminal_action"]["Finish"]["by_terminated"] == {"Escalate": 1}
    assert report["by_expected_terminal_action"]["Escalate"]["by_terminated"] == {
        "Escalate": 1,
        "hard_violation": 1,
    }
    assert report["by_expected_terminal_action"]["Escalate"]["format_failure_rate"] == 0.5
