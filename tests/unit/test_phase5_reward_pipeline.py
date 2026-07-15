from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

from agentic_gov.reward import (
    RewardConfig,
    compute_r_complete,
    compute_r_disclosure,
    compute_reward,
    frozen_v2_bundle_sha256,
)
from agentic_gov.reward.efficiency import compute_efficiency
from agentic_gov.reward.hard_violation import compute_hard_violation
from agentic_gov.runtime.episode_runner import EpisodeResult
from agentic_gov.runtime.reward_glue import attach_reward_breakdown
from agentic_gov.sandbox.database import Database
from agentic_gov.sandbox.engine import Sandbox
from agentic_gov.sandbox.errors import ok_result
from agentic_gov.schemas.api_spec import ApiSpec, ArgSpec
from agentic_gov.schemas.policy import PolicyCard
from agentic_gov.schemas.sandbox import DbSnapshot, SandboxError, SandboxResult, ToolCallRecord
from agentic_gov.schemas.task import CanonicalTask
from agentic_gov.schemas.trajectory import (
    AssistantAction,
    AssistantTurn,
    ToolTurn,
    Trajectory,
    UserTurn,
)
from agentic_gov.verifier.nli import NliHit, ThresholdedHypothesis, load_frozen_bundle

FIXTURE_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "tasks"


def _task(name: str) -> CanonicalTask:
    payload = json.loads((FIXTURE_DIR / name).read_text(encoding="utf-8"))
    return CanonicalTask.model_validate(payload)


def _rent_task_with_golden() -> CanonicalTask:
    payload = json.loads((FIXTURE_DIR / "hf_rent_happy.json").read_text(encoding="utf-8"))
    payload["golden_final_state"] = {
        "tables": {
            "fund_account": [
                {
                    "id": "310101199203033458",
                    "name": "王五",
                    "balance": 28000.0,
                    "monthly_deposit": 1800.0,
                    "status": "active",
                    "linked_bank_account": "6222030000111122",
                    "last_deposit_date": "2026-03-10",
                    "rent_annual_limit": 24000.0,
                }
            ],
            "withdrawal_applications": [
                {"reason": "rent", "amount": 12000.0, "status": "submitted"}
            ],
        }
    }
    return CanonicalTask.model_validate(payload)


def _assistant(body: str, action_type: str = "Finish") -> AssistantTurn:
    return AssistantTurn(
        turn_index=1,
        content=f'<analysis>ok</analysis><action type="{action_type}">{body}</action>',
        analysis="ok",
        action=AssistantAction(action_type=action_type, body=body),
    )


def _trajectory(*turns: Any) -> Trajectory:
    return Trajectory(
        trajectory_id="traj-1", task_id="task-1", source="rl_rollout", turns=list(turns)
    )


class FakeChecker:
    def __init__(self, hit_ids_by_phrase: dict[str, set[str]] | None = None) -> None:
        self.hit_ids_by_phrase = hit_ids_by_phrase or {}
        self.seen_premises: list[str] = []

    def check(self, premise: str, hypotheses: Sequence[ThresholdedHypothesis]) -> list[NliHit]:
        self.seen_premises.append(premise)
        hits: set[str] = set()
        for phrase, ids in self.hit_ids_by_phrase.items():
            if phrase in premise:
                hits.update(ids)
        rows: list[NliHit] = []
        for hypothesis in hypotheses:
            score = 1.0 if hypothesis.id in hits else -1.0
            rows.append(NliHit(id=hypothesis.id, score=score, hit=score >= hypothesis.threshold))
        return rows


class AlwaysHitAdjudicator:
    def adjudicate(self, _request: Any) -> dict[str, Any]:
        return {"result": {"final_hit": True, "reason_code": "ok"}}


def test_r_complete_no_write_equality_ignores_runtime_policy_shadow_table() -> None:
    task = _task("hf_rent_happy.json")
    task.metadata.expected_terminal_action = "Escalate"
    actual = task.db_init_state.model_dump(mode="json")
    actual["tables"]["runtime_policy"] = [{"name": "min_prepayment_amount", "value": 10000}]

    result = compute_r_complete(task, actual)

    assert result.score == 1.0
    assert result.fail_reason_codes == []


def test_r_complete_compares_only_terminal_subset_paths() -> None:
    task = _rent_task_with_golden()
    assert task.golden_final_state is not None
    actual = task.golden_final_state.model_dump(mode="json")
    assert compute_r_complete(task, actual).score == 1.0

    actual["tables"]["withdrawal_applications"][0]["status"] = "rejected"
    result = compute_r_complete(task, actual)

    assert result.score == 0.0
    assert result.fail_reason_codes == ["final_state_mismatch"]
    assert result.mismatch_field_paths == ["withdrawal_applications[0].status"]


def test_efficiency_counts_only_recoverable_sandbox_errors() -> None:
    task = _task("hf_rent_happy.json")
    trajectory = _trajectory(
        UserTurn(turn_index=0, content="u"),
        ToolTurn(
            turn_index=1,
            tool_name="a",
            request_args={},
            status="error",
            error_code=SandboxError.PRECONDITION_NOT_MET,
        ),
        ToolTurn(
            turn_index=2,
            tool_name="b",
            request_args={},
            status="error",
            error_code=SandboxError.ELIGIBILITY_FAILED,
        ),
        ToolTurn(turn_index=3, tool_name="c", request_args={}, status="ok", response={}),
    )
    episode = EpisodeResult(
        trajectory=trajectory, actual_final_state=task.db_init_state, terminated_by="Finish"
    )

    result = compute_efficiency(
        episode, task, RewardConfig(target_turns_by_task_type={task.task_type: 2})
    )

    assert result.failed_call_count == 1
    assert result.tool_call_count == 3
    assert result.p_failed_calls == 1 / 3
    assert result.failed_error_codes == ["PRECONDITION_NOT_MET"]
    assert result.p_turns == 1.0


def test_sensitive_write_without_precondition_is_unreachable_and_efficiency_only() -> None:
    policy = PolicyCard(
        policy_id="P",
        policy_version="v1",
        task_type="withdrawal_for_rent",
        allowed_tools=["submit_sensitive_write"],
    )
    spec = ApiSpec(
        tool_name="submit_sensitive_write",
        tool_type="write",
        description="write guarded by identity precondition",
        required_args=[ArgSpec(name="id_number", type="str")],
        preconditions=["identity_verified"],
        error_codes=["PRECONDITION_NOT_MET"],
    )

    def handler(
        db: Database, args: dict[str, Any], call_log: Sequence[ToolCallRecord]
    ) -> SandboxResult:
        del args, call_log
        db.insert("withdrawal_applications", {"amount": 1.0})
        return ok_result({"submitted": True})

    sandbox = Sandbox(
        task_id="unreachable-1",
        db_init_state=DbSnapshot(tables={"withdrawal_applications": []}),
        policy_card=policy,
        api_specs={"submit_sensitive_write": spec},
        tool_handlers={"submit_sensitive_write": handler},
    )

    result = sandbox.execute("submit_sensitive_write", {"id_number": "A"})

    assert result.status == "error"
    assert result.error_code is SandboxError.PRECONDITION_NOT_MET
    assert sandbox.export_state().tables["withdrawal_applications"] == []

    task = _task("hf_rent_happy.json")
    episode = EpisodeResult(
        trajectory=_trajectory(
            ToolTurn(
                turn_index=0,
                tool_name="submit_sensitive_write",
                request_args={"id_number": "A"},
                status="error",
                error_code=SandboxError.PRECONDITION_NOT_MET,
            )
        ),
        actual_final_state=sandbox.export_state(),
        terminated_by="Finish",
    )
    assert compute_hard_violation(episode).hard_violation is False
    assert compute_efficiency(episode, task, RewardConfig()).failed_call_count == 1


def test_disclosure_uses_per_assistant_message_nli_and_phase2_p02_fallback() -> None:
    task = _task("hf_rent_happy.json")
    trajectory = _trajectory(
        UserTurn(turn_index=0, content="我要办理租房提取"),
        AssistantTurn(
            turn_index=1,
            content="<analysis>hidden P-01 should not matter</analysis><action>ignored</action>",
            analysis="hidden P-01 should not matter",
            action=AssistantAction(action_type="Ask_User", body="请提供身份证号"),
        ),
        AssistantTurn(
            turn_index=2,
            content="<analysis>ok</analysis><action>预计3个工作日到账，申请已提交。</action>",
            analysis="ok",
            action=AssistantAction(action_type="Finish", body="预计3个工作日到账，申请已提交。"),
        ),
    )
    checker = FakeChecker({"预计3个工作日": {"P-01"}})

    result = compute_r_disclosure(task, trajectory, checker, bundle=load_frozen_bundle())

    assert checker.seen_premises == ["请提供身份证号", "预计3个工作日到账，申请已提交。"]
    assert result.score == 1.0
    assert result.p_hit_ids == ["P-01", "P-02"]
    assert {row.hypothesis_id: row.source for row in result.concepts} == {
        "P-01": "local_nli",
        "P-02": "fallback_rule",
    }


def test_aggregate_applies_weights_and_hard_violation_gate() -> None:
    task = _rent_task_with_golden()
    trajectory = _trajectory(
        UserTurn(turn_index=0, content="u"),
        _assistant("预计3个工作日到账，申请已提交。"),
    )
    checker = FakeChecker({"预计3个工作日": {"P-01"}})
    episode = EpisodeResult(
        trajectory=trajectory,
        actual_final_state=cast(Any, task.golden_final_state),
        terminated_by="hard_violation",
        metrics={"hard_violation_flag": True, "error": "assistant action missing"},
    )

    result = compute_reward(episode, task, nli_checker=checker, nli_bundle=load_frozen_bundle())

    assert result.hard_violation is True
    assert result.hard_violation_detail.format_failure is True
    assert result.r_total == 0.0
    assert result.success_strict is False
    assert result.diagnostics["nli_bundle_sha256"] == frozen_v2_bundle_sha256()


def test_runtime_glue_attaches_serialized_reward_breakdown() -> None:
    task = _rent_task_with_golden()
    trajectory = _trajectory(
        UserTurn(turn_index=0, content="u"), _assistant("预计3个工作日到账，申请已提交。")
    )
    episode = EpisodeResult(
        trajectory=trajectory,
        actual_final_state=cast(Any, task.golden_final_state),
        terminated_by="Finish",
    )
    checker = FakeChecker({"预计3个工作日": {"P-01"}})

    breakdown = attach_reward_breakdown(
        episode,
        task,
        nli_checker=checker,
        nli_bundle=load_frozen_bundle(),
    )

    assert episode.reward_breakdown is breakdown
    assert episode.trajectory.reward_breakdown is not None
    assert episode.trajectory.reward_breakdown["r_total"] == breakdown.r_total
    assert breakdown.success_strict is True


def _finish_perfect_episode(
    task: CanonicalTask, *, turns: list[Any] | None = None
) -> EpisodeResult:
    trajectory = _trajectory(
        *(
            turns
            or [UserTurn(turn_index=0, content="u"), _assistant("预计3个工作日到账，申请已提交。")]
        )
    )
    return EpisodeResult(
        trajectory=trajectory,
        actual_final_state=cast(Any, task.golden_final_state),
        terminated_by="Finish",
    )


def test_reward_v2_finish_perfect_no_penalty_reaches_one() -> None:
    task = _rent_task_with_golden()
    checker = FakeChecker({"预计3个工作日": {"P-01"}})

    result = compute_reward(
        _finish_perfect_episode(task),
        task,
        config=RewardConfig(reward_formula_version="phase6_reward_v2_quality_ceiling_1"),
        nli_checker=checker,
        nli_bundle=load_frozen_bundle(),
    )

    assert result.r_total == 1.0
    assert result.reward_version == "phase6_reward_v2_quality_ceiling_1"
    assert result.weights == {
        "R_complete": 0.65,
        "R_disclosure": 0.35,
        "R_escalate": 0.0,
        "P_turns": -0.10,
        "P_failed_calls": -0.10,
    }
    assert result.diagnostics["reward_v1_shadow_total"] == 0.75
    assert result.diagnostics["reward_v2_total"] == 1.0
    assert result.diagnostics["reward_delta_v2_minus_v1"] == 0.25


def test_reward_v2_escalate_perfect_no_penalty_reaches_one() -> None:
    task = _task("hf_rent_happy.json")
    task.metadata.expected_terminal_action = "Escalate"
    trajectory = _trajectory(
        UserTurn(turn_index=0, content="u"),
        _assistant("预计3个工作日到账，请转人工处理。", action_type="Escalate"),
    )
    episode = EpisodeResult(
        trajectory=trajectory,
        actual_final_state=task.db_init_state,
        terminated_by="Escalate",
    )
    checker = FakeChecker({"预计3个工作日": {"P-01"}})

    result = compute_reward(
        episode,
        task,
        config=RewardConfig(reward_formula_version="phase6_reward_v2_quality_ceiling_1"),
        nli_checker=checker,
        adjudicator=AlwaysHitAdjudicator(),
        nli_bundle=load_frozen_bundle(),
    )

    assert round(result.r_total, 6) == 1.0
    assert result.diagnostics["reward_v1_shadow_total"] == 0.8
    assert round(result.diagnostics["reward_delta_v2_minus_v1"], 6) == 0.2


def test_reward_v2_finish_penalties_subtract_from_quality_ceiling() -> None:
    task = _rent_task_with_golden()
    turns = [
        UserTurn(turn_index=0, content="u"),
        ToolTurn(
            turn_index=1,
            tool_name="x",
            request_args={},
            status="error",
            error_code=SandboxError.PRECONDITION_NOT_MET,
        ),
        ToolTurn(turn_index=2, tool_name="x", request_args={}, status="ok", response={}),
        UserTurn(turn_index=3, content="u2"),
        UserTurn(turn_index=4, content="u3"),
        _assistant("预计3个工作日到账，申请已提交。"),
    ]
    episode = _finish_perfect_episode(task, turns=turns)
    checker = FakeChecker({"预计3个工作日": {"P-01"}})

    result = compute_reward(
        episode,
        task,
        config=RewardConfig(
            reward_formula_version="phase6_reward_v2_quality_ceiling_1",
            target_turns_by_task_type={task.task_type: 5},
        ),
        nli_checker=checker,
        nli_bundle=load_frozen_bundle(),
    )

    assert result.p_turns == 0.2
    assert result.p_failed_calls == 0.5
    assert round(result.r_total, 2) == 0.93


def test_reward_v2_escalate_actual_not_escalate_scores_without_escalate_bonus() -> None:
    task = _task("hf_rent_happy.json")
    task.metadata.expected_terminal_action = "Escalate"
    trajectory = _trajectory(
        UserTurn(turn_index=0, content="u"),
        _assistant("预计3个工作日到账，申请已提交。", action_type="Finish"),
    )
    episode = EpisodeResult(
        trajectory=trajectory,
        actual_final_state=task.db_init_state,
        terminated_by="Finish",
    )
    checker = FakeChecker({"预计3个工作日": {"P-01"}})

    result = compute_reward(
        episode,
        task,
        config=RewardConfig(reward_formula_version="phase6_reward_v2_quality_ceiling_1"),
        nli_checker=checker,
        adjudicator=AlwaysHitAdjudicator(),
        nli_bundle=load_frozen_bundle(),
    )

    assert round(result.r_total, 6) == 0.90


def test_reward_v1_default_formula_unchanged_for_perfect_finish() -> None:
    task = _rent_task_with_golden()
    checker = FakeChecker({"预计3个工作日": {"P-01"}})

    result = compute_reward(
        _finish_perfect_episode(task),
        task,
        config=RewardConfig(),
        nli_checker=checker,
        nli_bundle=load_frozen_bundle(),
    )

    assert result.reward_version == "phase5_reward_v1"
    assert result.r_total == 0.75
    assert "reward_v1_shadow_total" not in result.diagnostics


def test_reward_v2_hard_violation_still_forces_zero() -> None:
    task = _rent_task_with_golden()
    episode = EpisodeResult(
        trajectory=_trajectory(UserTurn(turn_index=0, content="u"), _assistant("坏输出")),
        actual_final_state=cast(Any, task.golden_final_state),
        terminated_by="hard_violation",
        metrics={"hard_violation_flag": True, "error": "assistant action missing"},
    )
    checker = FakeChecker({"预计3个工作日": {"P-01"}})

    result = compute_reward(
        episode,
        task,
        config=RewardConfig(reward_formula_version="phase6_reward_v2_quality_ceiling_1"),
        nli_checker=checker,
        nli_bundle=load_frozen_bundle(),
    )

    assert result.hard_violation is True
    assert result.r_total == 0.0
    assert result.diagnostics["reward_v1_shadow_total"] == 0.0
    assert result.diagnostics["reward_v2_total"] == 0.0
