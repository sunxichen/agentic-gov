from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from phase6.free_rollout_eval import (
    PASS_CRITERION_REWARD_THRESHOLD,
    PASS_CRITERION_STRICT_SUCCESS,
    _summarize,
    aggregate_detail_rows_to_sidecar,
    build_sampling_params_summary,
    learnability_bucket,
    merge_pass_at_32_into_sidecar,
    row_passes_criterion,
    write_learnability_sidecar,
)


def _detail_rows(
    task_id: str,
    successes: list[bool],
    *,
    task_type: str = "loan_repayment_query",
    expected_terminal_action: str = "Escalate",
    rewards: list[float] | None = None,
    failure_classes: list[str | None] | None = None,
    terminated_bys: list[str] | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for index, ok in enumerate(successes):
        reward = 1.0 if ok else 0.0
        if rewards is not None:
            reward = rewards[index]
        failure_class = None if ok else "state_mismatch"
        if failure_classes is not None:
            failure_class = failure_classes[index]
        terminated_by = expected_terminal_action if ok else "Finish"
        if terminated_bys is not None:
            terminated_by = terminated_bys[index]
        rows.append(
            {
                "task_id": task_id,
                "rollout_index": index,
                "task_type": task_type,
                "expected_terminal_action": expected_terminal_action,
                "strict_success": ok,
                "reward": reward,
                "r_complete": 1.0 if ok else 0.0,
                "failure_class": failure_class,
                "terminated_by": terminated_by,
            }
        )
    return rows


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


# ---------------------------------------------------------------------------
# Learnability sidecar aggregation (Phase 6 T1 / D3–D5)
# ---------------------------------------------------------------------------


def test_learnability_bucket_maps_full_zero_and_intermediate() -> None:
    assert learnability_bucket(8, 8) == "easy"
    assert learnability_bucket(0, 8) == "too_hard"
    assert learnability_bucket(1, 8) == "learnable"
    assert learnability_bucket(7, 8) == "learnable"


def test_aggregate_detail_rows_buckets_easy_too_hard_and_learnable() -> None:
    detail = (
        _detail_rows("task-easy", [True] * 8)
        + _detail_rows("task-hard", [False] * 8)
        + _detail_rows("task-mid", [True, True, False, False, True, False, False, False])
    )
    sampling = build_sampling_params_summary(
        rollouts_per_task=8,
        max_turns=15,
        agent_temperature=1.0,
        agent_top_p=0.95,
        agent_max_tokens=1024,
        simulator_temperature=0.6,
        simulator_top_p=0.9,
        simulator_max_tokens=512,
    )
    rows = aggregate_detail_rows_to_sidecar(
        detail,
        probe_checkpoint="ckpt/sft-base",
        probe_date="2026-07-13",
        sampling_params=sampling,
        pass_criterion=PASS_CRITERION_STRICT_SUCCESS,
        expected_k=8,
    )
    by_id = {row["task_id"]: row for row in rows}
    assert by_id["task-easy"]["learnability_bucket"] == "easy"
    assert by_id["task-easy"]["success_count"] == 8
    assert by_id["task-easy"]["pass_rate"] == 1.0
    assert by_id["task-hard"]["learnability_bucket"] == "too_hard"
    assert by_id["task-hard"]["success_count"] == 0
    assert by_id["task-hard"]["pass_rate"] == 0.0
    assert by_id["task-mid"]["learnability_bucket"] == "learnable"
    assert by_id["task-mid"]["success_count"] == 3
    assert by_id["task-mid"]["pass_rate"] == 3 / 8
    for row in rows:
        assert row["k"] == 8
        assert row["pass_criterion"] == "strict_success==1"
        assert row["probe_checkpoint"] == "ckpt/sft-base"
        assert row["probe_date"] == "2026-07-13"
        assert row["sampling_params"]["agent_temperature"] == 1.0
        assert row["sampling_params"]["rollouts_per_task"] == 8
        assert row["task_type"] == "loan_repayment_query"
        assert row["expected_terminal_action"] == "Escalate"


def test_pass_criterion_recorded_exactly_and_never_mixed_with_threshold() -> None:
    detail = _detail_rows("t1", [True, False])
    rows = aggregate_detail_rows_to_sidecar(
        detail,
        probe_checkpoint="ckpt",
        probe_date="2026-07-13",
        pass_criterion=PASS_CRITERION_STRICT_SUCCESS,
    )
    assert rows[0]["pass_criterion"] == "strict_success==1"
    with pytest.raises(ValueError, match="must not be set"):
        aggregate_detail_rows_to_sidecar(
            detail,
            probe_checkpoint="ckpt",
            probe_date="2026-07-13",
            pass_criterion=PASS_CRITERION_STRICT_SUCCESS,
            reward_threshold=0.5,
        )


def test_fallback_reward_threshold_criterion_and_guards() -> None:
    # strict_success false, but reward above threshold without format/hv → pass under fallback
    # format failure / hard violation → fail even with high reward
    detail = [
        {
            "task_id": "sparse",
            "rollout_index": 0,
            "task_type": "loan_repayment_query",
            "expected_terminal_action": "Escalate",
            "strict_success": False,
            "reward": 0.9,
            "failure_class": None,
            "terminated_by": "Escalate",
        },
        {
            "task_id": "sparse",
            "rollout_index": 1,
            "task_type": "loan_repayment_query",
            "expected_terminal_action": "Escalate",
            "strict_success": False,
            "reward": 0.9,
            "failure_class": "format_failure",
            "terminated_by": "hard_violation",
        },
        {
            "task_id": "sparse",
            "rollout_index": 2,
            "task_type": "loan_repayment_query",
            "expected_terminal_action": "Escalate",
            "strict_success": False,
            "reward": 0.2,
            "failure_class": None,
            "terminated_by": "Finish",
        },
        {
            "task_id": "sparse",
            "rollout_index": 3,
            "task_type": "loan_repayment_query",
            "expected_terminal_action": "Escalate",
            "strict_success": True,
            "reward": 1.0,
            "failure_class": None,
            "terminated_by": "Escalate",
        },
    ]
    assert row_passes_criterion(
        detail[0],
        pass_criterion=PASS_CRITERION_REWARD_THRESHOLD,
        reward_threshold=0.5,
    )
    assert not row_passes_criterion(
        detail[1],
        pass_criterion=PASS_CRITERION_REWARD_THRESHOLD,
        reward_threshold=0.5,
    )
    assert not row_passes_criterion(
        detail[2],
        pass_criterion=PASS_CRITERION_REWARD_THRESHOLD,
        reward_threshold=0.5,
    )

    with pytest.raises(ValueError, match="reward_threshold is required"):
        aggregate_detail_rows_to_sidecar(
            detail,
            probe_checkpoint="ckpt",
            probe_date="2026-07-13",
            pass_criterion=PASS_CRITERION_REWARD_THRESHOLD,
        )

    rows = aggregate_detail_rows_to_sidecar(
        detail,
        probe_checkpoint="ckpt",
        probe_date="2026-07-13",
        pass_criterion=PASS_CRITERION_REWARD_THRESHOLD,
        reward_threshold=0.5,
    )
    assert rows[0]["success_count"] == 2  # indices 0 and 3
    assert rows[0]["pass_criterion"] == "reward>=0.5&no_format_failure&no_hard_violation"
    assert rows[0]["learnability_bucket"] == "learnable"

    # Fallback never consults strict_success alone: high-reward format fail is still fail.
    assert not row_passes_criterion(
        {
            "strict_success": True,
            "reward": 1.0,
            "failure_class": "format_failure",
            "terminated_by": "hard_violation",
        },
        pass_criterion=PASS_CRITERION_REWARD_THRESHOLD,
        reward_threshold=0.5,
    )


def test_merge_pass_at_32_into_zero_pass8_sidecar_row() -> None:
    primary_detail = _detail_rows("zero-task", [False] * 8) + _detail_rows(
        "mid-task", [True, False] * 4
    )
    sidecar = aggregate_detail_rows_to_sidecar(
        primary_detail,
        probe_checkpoint="ckpt",
        probe_date="2026-07-13",
        expected_k=8,
    )
    k32_detail = _detail_rows("zero-task", [False] * 30 + [True, True])
    # rewrite rollout_index 0..31
    for index, row in enumerate(k32_detail):
        row["rollout_index"] = index

    merged = merge_pass_at_32_into_sidecar(sidecar, k32_detail, expected_k32=32)
    by_id = {row["task_id"]: row for row in merged}
    assert by_id["zero-task"]["success_count"] == 0
    assert by_id["zero-task"]["learnability_bucket"] == "too_hard"
    assert by_id["zero-task"]["k32"] == 32
    assert by_id["zero-task"]["success_count_k32"] == 2
    assert by_id["zero-task"]["pass_rate_k32"] == 2 / 32
    assert "k32" not in by_id["mid-task"]

    with pytest.raises(ValueError, match="only for pass@8=0"):
        merge_pass_at_32_into_sidecar(
            sidecar,
            _detail_rows("mid-task", [False] * 32),
            expected_k32=32,
        )


def test_write_learnability_sidecar_is_deterministic(tmp_path: Path) -> None:
    detail = _detail_rows("b-task", [True] * 8, task_type="withdrawal_for_purchase") + _detail_rows(
        "a-task", [False] * 8, task_type="loan_repayment_query"
    )
    rows = aggregate_detail_rows_to_sidecar(
        detail,
        probe_checkpoint="ckpt/sft",
        probe_date="2026-07-13",
        sampling_params={"agent_temperature": 1.0, "rollouts_per_task": 8},
        expected_k=8,
    )
    path_a = tmp_path / "a.jsonl"
    path_b = tmp_path / "b.jsonl"
    write_learnability_sidecar(path_a, rows)
    write_learnability_sidecar(path_b, rows)
    assert path_a.read_text(encoding="utf-8") == path_b.read_text(encoding="utf-8")
    lines = path_a.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    parsed = [json.loads(line) for line in lines]
    assert [row["task_id"] for row in parsed] == ["a-task", "b-task"]
    # sort_keys makes field order stable in the JSON text
    assert list(json.loads(lines[0]).keys()) == sorted(json.loads(lines[0]).keys())
    assert '"agent_temperature": 1.0' in lines[0] or '"agent_temperature": 1.0' in lines[1]


def test_malformed_and_incomplete_inputs_fail_explicitly() -> None:
    # missing task_id
    with pytest.raises(ValueError, match="task_id"):
        aggregate_detail_rows_to_sidecar(
            [{"rollout_index": 0, "strict_success": True}],
            probe_checkpoint="ckpt",
            probe_date="2026-07-13",
        )

    # incomplete k
    incomplete = _detail_rows("t-incomplete", [True, False, True])
    with pytest.raises(ValueError, match="expected_k"):
        aggregate_detail_rows_to_sidecar(
            incomplete,
            probe_checkpoint="ckpt",
            probe_date="2026-07-13",
            expected_k=8,
        )

    # duplicate rollout_index
    dup = _detail_rows("t-dup", [True, False])
    dup[1]["rollout_index"] = 0
    with pytest.raises(ValueError, match="duplicate rollout_index"):
        aggregate_detail_rows_to_sidecar(
            dup,
            probe_checkpoint="ckpt",
            probe_date="2026-07-13",
        )

    # inconsistent task_type within task
    mixed = _detail_rows("t-mixed", [True, False])
    mixed[1]["task_type"] = "withdrawal_for_rent"
    with pytest.raises(ValueError, match="inconsistent task_type"):
        aggregate_detail_rows_to_sidecar(
            mixed,
            probe_checkpoint="ckpt",
            probe_date="2026-07-13",
        )

    # missing strict_success under primary criterion
    missing_ss = _detail_rows("t-ss", [True])
    del missing_ss[0]["strict_success"]
    with pytest.raises(ValueError, match="strict_success"):
        aggregate_detail_rows_to_sidecar(
            missing_ss,
            probe_checkpoint="ckpt",
            probe_date="2026-07-13",
        )

    # missing reward under fallback criterion
    missing_reward = _detail_rows("t-rw", [True, False])
    for row in missing_reward:
        del row["reward"]
        del row["r_complete"]
    with pytest.raises(ValueError, match="reward"):
        aggregate_detail_rows_to_sidecar(
            missing_reward,
            probe_checkpoint="ckpt",
            probe_date="2026-07-13",
            pass_criterion=PASS_CRITERION_REWARD_THRESHOLD,
            reward_threshold=0.5,
        )

    # empty probe metadata
    with pytest.raises(ValueError, match="probe_checkpoint"):
        aggregate_detail_rows_to_sidecar(
            _detail_rows("t1", [True]),
            probe_checkpoint="",
            probe_date="2026-07-13",
        )


def test_missing_or_empty_task_type_and_expected_terminal_rejected() -> None:
    missing_type = _detail_rows("t-type", [True, False])
    for row in missing_type:
        del row["task_type"]
    with pytest.raises(ValueError, match="task_type"):
        aggregate_detail_rows_to_sidecar(
            missing_type,
            probe_checkpoint="ckpt",
            probe_date="2026-07-13",
        )

    empty_type = _detail_rows("t-empty-type", [True, False])
    for row in empty_type:
        row["task_type"] = ""
    with pytest.raises(ValueError, match="task_type"):
        aggregate_detail_rows_to_sidecar(
            empty_type,
            probe_checkpoint="ckpt",
            probe_date="2026-07-13",
        )

    missing_expected = _detail_rows("t-exp", [True, False])
    for row in missing_expected:
        del row["expected_terminal_action"]
    with pytest.raises(ValueError, match="expected_terminal_action"):
        aggregate_detail_rows_to_sidecar(
            missing_expected,
            probe_checkpoint="ckpt",
            probe_date="2026-07-13",
        )

    empty_expected = _detail_rows("t-empty-exp", [True, False])
    for row in empty_expected:
        row["expected_terminal_action"] = ""
    with pytest.raises(ValueError, match="expected_terminal_action"):
        aggregate_detail_rows_to_sidecar(
            empty_expected,
            probe_checkpoint="ckpt",
            probe_date="2026-07-13",
        )

    null_type = _detail_rows("t-null-type", [True, False])
    for row in null_type:
        row["task_type"] = None
    with pytest.raises(ValueError, match="task_type"):
        aggregate_detail_rows_to_sidecar(
            null_type,
            probe_checkpoint="ckpt",
            probe_date="2026-07-13",
        )


def test_rollout_index_must_be_non_negative_ints_covering_0_to_k_minus_1() -> None:
    # float index must not be silently coerced
    float_idx = _detail_rows("t-float", [True, False])
    float_idx[1]["rollout_index"] = 1.0
    with pytest.raises(ValueError, match="rollout_index"):
        aggregate_detail_rows_to_sidecar(
            float_idx,
            probe_checkpoint="ckpt",
            probe_date="2026-07-13",
        )

    # string index must not be silently coerced
    str_idx = _detail_rows("t-str", [True, False])
    str_idx[1]["rollout_index"] = "1"
    with pytest.raises(ValueError, match="rollout_index"):
        aggregate_detail_rows_to_sidecar(
            str_idx,
            probe_checkpoint="ckpt",
            probe_date="2026-07-13",
        )

    # bool is rejected (bool is a subclass of int)
    bool_idx = _detail_rows("t-bool", [True, False])
    bool_idx[0]["rollout_index"] = False
    with pytest.raises(ValueError, match="rollout_index"):
        aggregate_detail_rows_to_sidecar(
            bool_idx,
            probe_checkpoint="ckpt",
            probe_date="2026-07-13",
        )

    # negative index
    neg = _detail_rows("t-neg", [True, False])
    neg[0]["rollout_index"] = -1
    neg[1]["rollout_index"] = 0
    with pytest.raises(ValueError, match="rollout_index"):
        aggregate_detail_rows_to_sidecar(
            neg,
            probe_checkpoint="ckpt",
            probe_date="2026-07-13",
        )

    # shifted range 1..k instead of 0..k-1
    shifted = _detail_rows("t-shift", [True, False, True])
    for index, row in enumerate(shifted, start=1):
        row["rollout_index"] = index
    with pytest.raises(ValueError, match=r"exactly 0\.\."):
        aggregate_detail_rows_to_sidecar(
            shifted,
            probe_checkpoint="ckpt",
            probe_date="2026-07-13",
        )

    # gapped indices
    gapped = _detail_rows("t-gap", [True, False, True])
    gapped[0]["rollout_index"] = 0
    gapped[1]["rollout_index"] = 1
    gapped[2]["rollout_index"] = 3
    with pytest.raises(ValueError, match=r"exactly 0\.\."):
        aggregate_detail_rows_to_sidecar(
            gapped,
            probe_checkpoint="ckpt",
            probe_date="2026-07-13",
        )


def test_k32_merge_requires_matching_task_type_and_expected_terminal() -> None:
    primary_detail = _detail_rows(
        "zero-task",
        [False] * 8,
        task_type="loan_repayment_query",
        expected_terminal_action="Escalate",
    )
    sidecar = aggregate_detail_rows_to_sidecar(
        primary_detail,
        probe_checkpoint="ckpt",
        probe_date="2026-07-13",
        expected_k=8,
    )

    wrong_type = _detail_rows(
        "zero-task",
        [False] * 32,
        task_type="withdrawal_for_rent",
        expected_terminal_action="Escalate",
    )
    with pytest.raises(ValueError, match="task_type"):
        merge_pass_at_32_into_sidecar(sidecar, wrong_type, expected_k32=32)

    wrong_expected = _detail_rows(
        "zero-task",
        [False] * 32,
        task_type="loan_repayment_query",
        expected_terminal_action="Finish",
    )
    with pytest.raises(ValueError, match="expected_terminal_action"):
        merge_pass_at_32_into_sidecar(sidecar, wrong_expected, expected_k32=32)

    # Matching identity still succeeds
    matching = _detail_rows(
        "zero-task",
        [False] * 30 + [True, True],
        task_type="loan_repayment_query",
        expected_terminal_action="Escalate",
    )
    merged = merge_pass_at_32_into_sidecar(sidecar, matching, expected_k32=32)
    assert merged[0]["success_count_k32"] == 2
    assert merged[0]["task_type"] == "loan_repayment_query"
    assert merged[0]["expected_terminal_action"] == "Escalate"
