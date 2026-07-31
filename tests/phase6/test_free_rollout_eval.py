from __future__ import annotations

import asyncio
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
    run_free_rollout_eval,
    write_learnability_sidecar,
)

from agentic_gov.runtime.batch_generate_queue import BatchedGenerateQueue
from agentic_gov.schemas.trajectory import AssistantTurn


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


# ---------------------------------------------------------------------------
# True micro-batching + episode concurrency (CPU fake backends)
# ---------------------------------------------------------------------------


class _CountingBatchAgent:
    """AgentBackend that records true generate_batch sizes via BatchedGenerateQueue."""

    def __init__(self, *, reply: str, delay_s: float = 0.02) -> None:
        self.reply = reply
        self.delay_s = delay_s
        self.batch_sizes: list[int] = []
        self.in_flight_generate = 0
        self.max_in_flight_generate = 0
        self._batch_queue: BatchedGenerateQueue | None = None

    def enable_request_batching(
        self, *, max_batch_size: int = 8, max_wait_ms: float = 5.0
    ) -> BatchedGenerateQueue:
        if self._batch_queue is None:
            self._batch_queue = BatchedGenerateQueue(
                self.generate_batch,
                max_batch_size=max_batch_size,
                max_wait_ms=max_wait_ms,
                name="test_agent_queue",
            )
        return self._batch_queue

    def generate_batch(self, prompts: list[str]) -> list[str]:
        import time

        self.in_flight_generate += 1
        self.max_in_flight_generate = max(self.max_in_flight_generate, self.in_flight_generate)
        try:
            self.batch_sizes.append(len(prompts))
            time.sleep(self.delay_s)
            return [self.reply for _ in prompts]
        finally:
            self.in_flight_generate -= 1

    async def generate(
        self, messages: list[dict[str, str]], tools: list[dict[str, Any]]
    ) -> AssistantTurn:
        del tools
        prompt = json.dumps(messages, ensure_ascii=False)
        if self._batch_queue is not None:
            text = await self._batch_queue.submit(prompt)
        else:
            texts = self.generate_batch([prompt])
            text = texts[0]
        return AssistantTurn(turn_index=len(messages), content=text)

    async def aclose_batch_queue(self) -> None:
        if self._batch_queue is not None:
            await self._batch_queue.stop()
            self._batch_queue = None


class _CountingBatchSimulator:
    def __init__(self, *, reply: str = "好的", delay_s: float = 0.01) -> None:
        self.reply = reply
        self.delay_s = delay_s
        self.batch_sizes: list[int] = []
        self.in_flight_generate = 0
        self.max_in_flight_generate = 0
        self._batch_queue: BatchedGenerateQueue | None = None

    def enable_request_batching(
        self, *, max_batch_size: int = 8, max_wait_ms: float = 5.0
    ) -> BatchedGenerateQueue:
        if self._batch_queue is None:
            self._batch_queue = BatchedGenerateQueue(
                self.generate_batch,
                max_batch_size=max_batch_size,
                max_wait_ms=max_wait_ms,
                name="test_sim_queue",
            )
        return self._batch_queue

    def generate_batch(self, prompts: list[str]) -> list[str]:
        import time

        self.in_flight_generate += 1
        self.max_in_flight_generate = max(self.max_in_flight_generate, self.in_flight_generate)
        try:
            self.batch_sizes.append(len(prompts))
            time.sleep(self.delay_s)
            return [self.reply for _ in prompts]
        finally:
            self.in_flight_generate -= 1

    async def respond(self, task: Any, history: list[dict[str, str]]) -> str:
        del task
        prompt = json.dumps(history, ensure_ascii=False)
        if self._batch_queue is not None:
            return await self._batch_queue.submit(prompt)
        return self.generate_batch([prompt])[0]

    async def aclose_batch_queue(self) -> None:
        if self._batch_queue is not None:
            await self._batch_queue.stop()
            self._batch_queue = None


def test_batched_generate_queue_coalesces_and_serializes_llm_generate() -> None:
    async def _run() -> None:
        batches: list[int] = []
        in_flight = 0
        max_in_flight = 0

        def gen(prompts: list[str]) -> list[str]:
            nonlocal in_flight, max_in_flight
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
            try:
                import time

                batches.append(len(prompts))
                time.sleep(0.03)
                return [f"out:{p}" for p in prompts]
            finally:
                in_flight -= 1

        q = BatchedGenerateQueue(gen, max_batch_size=8, max_wait_ms=40.0, name="t")
        await q.start()
        outs = await asyncio.gather(*[q.submit(f"p{i}") for i in range(8)])
        await q.stop()
        assert outs == [f"out:p{i}" for i in range(8)]
        assert max(batches) > 1
        assert q.stats.max_batch_size > 1
        assert max_in_flight == 1  # single in-flight generate

    asyncio.run(_run())


def test_batched_generate_queue_seeds_optional_legacy_and_seeded_paths() -> None:
    """Legacy generate_fn(prompts) stays valid; seeds= path works when accepted."""

    async def _legacy() -> None:
        seen: list[list[str]] = []

        def gen(prompts: list[str]) -> list[str]:
            seen.append(list(prompts))
            return [f"L:{p}" for p in prompts]

        q = BatchedGenerateQueue(gen, max_batch_size=4, max_wait_ms=20.0, name="legacy")
        await q.start()
        outs = await asyncio.gather(
            q.submit("a", seed=None),
            q.submit("b"),
        )
        await q.stop()
        assert outs == ["L:a", "L:b"]
        assert seen  # at least one batch

    async def _seeded() -> None:
        captured: list[tuple[list[str], list[int | None]]] = []

        def gen(prompts: list[str], *, seeds: list[int | None] | None = None) -> list[str]:
            captured.append((list(prompts), list(seeds or [])))
            return [f"S:{p}:{s}" for p, s in zip(prompts, seeds or [], strict=True)]

        q = BatchedGenerateQueue(gen, max_batch_size=4, max_wait_ms=20.0, name="seeded")
        await q.start()
        outs = await asyncio.gather(
            q.submit("x", seed=7),
            q.submit("y", seed=8),
        )
        await q.stop()
        assert outs == ["S:x:7", "S:y:8"]
        assert any(any(s is not None for s in seeds) for _prompts, seeds in captured)

    async def _refuse_drop() -> None:
        def gen(prompts: list[str]) -> list[str]:
            return [f"D:{p}" for p in prompts]

        q = BatchedGenerateQueue(gen, max_batch_size=2, max_wait_ms=10.0, name="refuse")
        await q.start()
        with pytest.raises(TypeError, match="does not accept seeds"):
            await q.submit("z", seed=1)
        await q.stop()

    asyncio.run(_legacy())
    asyncio.run(_seeded())
    asyncio.run(_refuse_drop())


def _write_stream1_and_manifest(
    tmp_path: Path,
    tasks: list[dict[str, Any]],
) -> tuple[Path, Path]:
    stream1 = tmp_path / "stream1"
    stream1.mkdir(parents=True, exist_ok=True)
    # STREAM1_FILES maps task_type -> file; write all into agent_sft_main.jsonl
    main = stream1 / "agent_sft_main.jsonl"
    # also create empty others referenced by STREAM1_FILES if needed
    for name in (
        "agent_sft_main.jsonl",
        "agent_sft_adversarial.jsonl",
        "agent_sft_contrast_pairs.jsonl",
        "agent_sft_naturalized_pairs.jsonl",
    ):
        p = stream1 / name
        if not p.exists():
            p.write_text("", encoding="utf-8")
    with main.open("w", encoding="utf-8") as fh:
        for task in tasks:
            fh.write(json.dumps({"task": task}, ensure_ascii=False) + "\n")
    manifest = tmp_path / "manifest.jsonl"
    with manifest.open("w", encoding="utf-8") as fh:
        for task in tasks:
            fh.write(
                json.dumps(
                    {
                        "sample_id": f"traj_{task['task_id']}",
                        "task_id": task["task_id"],
                        "task_type": task["task_type"],
                        "expected_terminal_action": task.get("expected_terminal_action", "Finish"),
                        "source_file": "agent_sft_main.jsonl",
                        "persona_subgroup": "non_vulnerable",
                        "decision_concept_primary": "DC-01",
                        "flow_variant": None,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    return stream1, manifest


def _minimal_balance_task(task_id: str) -> dict[str, Any]:
    """Minimal account_balance_query-shaped task that CanonicalTask accepts."""
    # Load a real fixture and rewrite task_id for isolation.
    fixture = Path(__file__).resolve().parents[1] / "fixtures/tasks/hf_balance_happy.json"
    data = json.loads(fixture.read_text(encoding="utf-8"))
    # fixture may be the task itself or wrap it
    task = data.get("task", data)
    task = dict(task)
    task["task_id"] = task_id
    task.pop("expected_terminal_action", None)  # not a CanonicalTask field
    if "opening_message" not in task or not task["opening_message"]:
        task["opening_message"] = "你好，我想查一下公积金余额。"
    return task


def test_episode_concurrency_true_batch_gt1_order_exception_missing_resume(tmp_path: Path) -> None:
    # Finish-on-first-assistant-turn so episodes are short and turns align for batching.
    finish_xml = '<analysis>done</analysis><action type="Finish">已办结</action>'
    # Use a deliberately incomplete final_state; strict_success may be False but
    # rollout should complete without exception.
    agent = _CountingBatchAgent(reply=finish_xml, delay_s=0.02)
    simulator = _CountingBatchSimulator(reply="嗯", delay_s=0.01)

    tasks = [_minimal_balance_task(f"t{i}") for i in range(4)]
    # Missing task id present only in manifest
    stream1, manifest = _write_stream1_and_manifest(tmp_path, tasks)
    with manifest.open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {
                    "sample_id": "traj_missing",
                    "task_id": "missing_task_xyz",
                    "task_type": "account_balance_query",
                    "expected_terminal_action": "Finish",
                    "source_file": "agent_sft_main.jsonl",
                    "persona_subgroup": "non_vulnerable",
                    "decision_concept_primary": "DC-01",
                    "flow_variant": None,
                }
            )
            + "\n"
        )

    out1 = tmp_path / "out1"
    report = asyncio.run(
        run_free_rollout_eval(
            stream1_dir=stream1,
            split_manifest=manifest,
            out_dir=out1,
            agent_model_name_or_path="unused",
            agent_lora_path=None,
            simulator_model_name_or_path="unused",
            simulator_lora_path=None,
            rollouts_per_task=2,
            max_turns=3,
            episode_concurrency=4,
            batch_max_wait_ms=50.0,
            agent=agent,
            simulator=simulator,
            write_learnability_sidecar_file=True,
            probe_checkpoint="test-ckpt",
            probe_date="2026-07-14",
            pass_criterion="strict_success",
        )
    )

    detail = [
        json.loads(line)
        for line in (out1 / "free_rollout_detail.jsonl").read_text().splitlines()
        if line
    ]
    # 4 tasks * 2 + 1 missing * 2 = 10 rows
    assert len(detail) == 10
    # Deterministic write order: missing jobs are after real tasks in job list
    # (manifest order). Check no duplicate keys.
    keys = [(r["task_id"], r["rollout_index"]) for r in detail]
    assert len(keys) == len(set(keys))
    assert ("missing_task_xyz", 0) in keys
    assert ("missing_task_xyz", 1) in keys
    missing_rows = [r for r in detail if r["task_id"] == "missing_task_xyz"]
    assert all(r["failure_class"] == "missing_task" for r in missing_rows)

    # True batching: at least one multi-prompt generate_batch
    assert max(agent.batch_sizes) > 1, agent.batch_sizes
    assert agent.max_in_flight_generate == 1
    assert report["run_config"]["episode_concurrency"] == 4
    assert report["run_config"]["batch_queue_stats"]["agent"]["max_batch_size"] > 1

    # Exception isolation: poison agent after resume baseline
    class _BoomAgent(_CountingBatchAgent):
        async def generate(self, messages, tools):
            if "boom" in json.dumps(messages):
                raise RuntimeError("boom")
            return await super().generate(messages, tools)

    # Resume: re-run same out dir should skip completed, add nothing new
    n_before = len(detail)
    agent2 = _CountingBatchAgent(reply=finish_xml, delay_s=0.01)
    sim2 = _CountingBatchSimulator(delay_s=0.005)
    asyncio.run(
        run_free_rollout_eval(
            stream1_dir=stream1,
            split_manifest=manifest,
            out_dir=out1,
            agent_model_name_or_path="unused",
            agent_lora_path=None,
            simulator_model_name_or_path="unused",
            simulator_lora_path=None,
            rollouts_per_task=2,
            max_turns=3,
            episode_concurrency=4,
            batch_max_wait_ms=30.0,
            agent=agent2,
            simulator=sim2,
            resume=True,
            write_learnability_sidecar_file=True,
            probe_checkpoint="test-ckpt",
            probe_date="2026-07-14",
        )
    )
    detail2 = [
        json.loads(line)
        for line in (out1 / "free_rollout_detail.jsonl").read_text().splitlines()
        if line
    ]
    assert len(detail2) == n_before  # no duplicates on resume

    # Exception isolation with concurrent jobs: one bad task does not kill others
    boom_task = _minimal_balance_task("boom_task")
    boom_task["opening_message"] = "boom please fail"  # not actually used by agent check
    tasks_b = [_minimal_balance_task("ok1"), boom_task, _minimal_balance_task("ok2")]
    stream1b, manifest_b = _write_stream1_and_manifest(tmp_path / "b", tasks_b)

    class _SelectiveBoom(_CountingBatchAgent):
        async def generate(self, messages, tools):
            # Fail only for boom_task by checking trajectory id not available;
            # fail on second concurrent call counter for boom via task open msg in history
            blob = json.dumps(messages, ensure_ascii=False)
            if "boom please fail" in blob or any(
                "boom" in str(m.get("content", "")) for m in messages if isinstance(m, dict)
            ):
                # first user is opening from task_opening_message source
                if messages and messages[0].get("content") == "boom please fail":
                    raise RuntimeError("isolated-boom")
            return await super().generate(messages, tools)

    agent_b = _SelectiveBoom(reply=finish_xml, delay_s=0.02)
    sim_b = _CountingBatchSimulator(delay_s=0.01)
    out_b = tmp_path / "out_boom"
    asyncio.run(
        run_free_rollout_eval(
            stream1_dir=stream1b,
            split_manifest=manifest_b,
            out_dir=out_b,
            agent_model_name_or_path="unused",
            agent_lora_path=None,
            simulator_model_name_or_path="unused",
            simulator_lora_path=None,
            rollouts_per_task=1,
            max_turns=3,
            episode_concurrency=3,
            batch_max_wait_ms=40.0,
            agent=agent_b,
            simulator=sim_b,
            write_learnability_sidecar_file=False,
            probe_checkpoint="test-ckpt",
            probe_date="2026-07-14",
        )
    )
    rows_b = [
        json.loads(line)
        for line in (out_b / "free_rollout_detail.jsonl").read_text().splitlines()
        if line
    ]
    assert len(rows_b) == 3
    by_id = {r["task_id"]: r for r in rows_b}
    assert by_id["boom_task"]["failure_class"] == "rollout_exception"
    assert by_id["ok1"]["failure_class"] in (None, "state_mismatch") or by_id["ok1"][
        "terminated_by"
    ] in {"Finish", "hard_violation", "max_turns"}
    assert by_id["ok2"]["task_id"] == "ok2"


def test_episode_concurrency_default_one_no_batch_queue_stats_required(tmp_path: Path) -> None:
    finish_xml = '<analysis>done</analysis><action type="Finish">已办结</action>'
    agent = _CountingBatchAgent(reply=finish_xml, delay_s=0.0)
    sim = _CountingBatchSimulator(delay_s=0.0)
    tasks = [_minimal_balance_task("solo")]
    stream1, manifest = _write_stream1_and_manifest(tmp_path, tasks)
    out = tmp_path / "out_seq"
    report = asyncio.run(
        run_free_rollout_eval(
            stream1_dir=stream1,
            split_manifest=manifest,
            out_dir=out,
            agent_model_name_or_path="unused",
            agent_lora_path=None,
            simulator_model_name_or_path="unused",
            simulator_lora_path=None,
            rollouts_per_task=2,
            max_turns=2,
            episode_concurrency=1,
            agent=agent,
            simulator=sim,
            write_learnability_sidecar_file=False,
            probe_checkpoint="c",
            probe_date="2026-07-14",
        )
    )
    assert report["run_config"]["episode_concurrency"] == 1
    # sequential path does not enable batch queue
    assert report["run_config"]["batch_queue_stats"] == {}
    assert agent.batch_sizes  # still called single-prompt
    assert max(agent.batch_sizes) == 1


def test_load_canonical_task_jsonl_top_level_and_nested(tmp_path: Path) -> None:
    from phase6.free_rollout_eval import load_canonical_task_jsonl, merge_task_corpora

    top = _minimal_balance_task("supp_top")
    nested = {"task": _minimal_balance_task("supp_nested"), "source_file": "extra.jsonl"}
    path = tmp_path / "supp.jsonl"
    path.write_text(
        json.dumps(top, ensure_ascii=False) + "\n" + json.dumps(nested, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    loaded = load_canonical_task_jsonl(path)
    assert set(loaded) == {"supp_top", "supp_nested"}
    assert isinstance(loaded["supp_top"]["task"], dict)
    primary = {"supp_nested": nested}  # collide on merge
    with pytest.raises(ValueError, match="already present"):
        merge_task_corpora(primary, loaded)


def test_supplemental_task_jsonl_resolves_missing_manifest_task(tmp_path: Path) -> None:
    finish_xml = '<analysis>done</analysis><action type="Finish">已办结</action>'
    agent = _CountingBatchAgent(reply=finish_xml, delay_s=0.0)
    simulator = _CountingBatchSimulator(reply="嗯", delay_s=0.0)

    stream_tasks = [_minimal_balance_task("stream_only")]
    stream1, manifest = _write_stream1_and_manifest(tmp_path, stream_tasks)
    # Manifest also requests a hard-style task only present in supplemental JSONL.
    hard_task = _minimal_balance_task("hard_only_t7")
    with manifest.open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {
                    "sample_id": "traj_hard",
                    "task_id": "hard_only_t7",
                    "task_type": hard_task["task_type"],
                    "expected_terminal_action": "Finish",
                    "source_file": "hard_tasks_v1.jsonl",
                },
                ensure_ascii=False,
            )
            + "\n"
        )
    supp = tmp_path / "t7_supp.jsonl"
    supp.write_text(json.dumps(hard_task, ensure_ascii=False) + "\n", encoding="utf-8")

    # Without supplemental + require: missing would emit missing_task rows.
    # With supplemental + require: must resolve both tasks.
    report = asyncio.run(
        run_free_rollout_eval(
            stream1_dir=stream1,
            split_manifest=manifest,
            out_dir=tmp_path / "out_supp",
            agent_model_name_or_path="unused",
            agent_lora_path=None,
            simulator_model_name_or_path="unused",
            simulator_lora_path=None,
            rollouts_per_task=1,
            max_turns=2,
            episode_concurrency=1,
            agent=agent,
            simulator=simulator,
            write_learnability_sidecar_file=False,
            supplemental_task_jsonl=supp,
            require_manifest_tasks=True,
            probe_checkpoint="c",
            probe_date="2026-07-17",
        )
    )
    detail = [
        json.loads(line)
        for line in (tmp_path / "out_supp" / "free_rollout_detail.jsonl").read_text().splitlines()
        if line
    ]
    assert {r["task_id"] for r in detail} == {"stream_only", "hard_only_t7"}
    assert all(r.get("failure_class") != "missing_task" for r in detail)
    assert report["run_config"]["supplemental_task_jsonl"] == [str(supp)]
    assert report["run_config"]["require_manifest_tasks"] is True
    assert report["run_config"]["rng_seed_consumed"] is False


def test_require_manifest_tasks_fail_closed_without_supplemental(tmp_path: Path) -> None:
    stream1, manifest = _write_stream1_and_manifest(tmp_path, [_minimal_balance_task("t0")])
    with manifest.open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {
                    "task_id": "missing_hard",
                    "task_type": "account_balance_query",
                    "expected_terminal_action": "Finish",
                }
            )
            + "\n"
        )
    with pytest.raises(ValueError, match="missing from merged"):
        asyncio.run(
            run_free_rollout_eval(
                stream1_dir=stream1,
                split_manifest=manifest,
                out_dir=tmp_path / "out_fail",
                agent_model_name_or_path="unused",
                agent_lora_path=None,
                simulator_model_name_or_path="unused",
                simulator_lora_path=None,
                rollouts_per_task=1,
                max_turns=1,
                agent=_CountingBatchAgent(
                    reply='<analysis>x</analysis><action type="Finish">ok</action>'
                ),
                simulator=_CountingBatchSimulator(),
                write_learnability_sidecar_file=False,
                require_manifest_tasks=True,
            )
        )


def test_frozen_t7_supplemental_has_exactly_17_canonical_tasks() -> None:
    from phase6.free_rollout_eval import load_canonical_task_jsonl

    repo = Path(__file__).resolve().parents[2]
    path = repo / "phase6/artifacts/s3r3_a4_dev_evidence/t4r2_t7_hard_tasks_supplemental.jsonl"
    if not path.is_file():
        pytest.skip("t7 supplemental freeze missing")
    rows = load_canonical_task_jsonl(path)
    assert len(rows) == 17
    assert all(tid.startswith("hard_v1_") for tid in rows)
