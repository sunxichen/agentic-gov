from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from phase6.art.rl_task_pool import (
    RLTaskScenario,
    sibling_group_key,
    stratified_sample_for_phase6,
)
from phase6.art.rollout import RolloutConfig
from phase6.art.train_grpo import (
    configure_agent_request_limiter,
    filter_zero_variance_groups,
    should_keep_group,
)
from phase6.art.trajectory_adapter import (
    build_art_trajectory_spec,
    choice_content,
    messages_for_model,
    messages_from_messages_and_choices,
    normalize_messages_and_choices_for_art,
    tool_observation_content,
    turn_to_message,
)

from agentic_gov.reward.schemas import (
    CompleteRewardResult,
    DisclosureRewardResult,
    EfficiencyRewardResult,
    EscalateRewardResult,
    HardViolationResult,
    RewardBreakdown,
)
from agentic_gov.runtime.episode_runner import EpisodeResult, sandbox_observation_content
from agentic_gov.runtime.tokenizer_config import normalize_tokenizer_dir
from agentic_gov.schemas.sandbox import SandboxError, SandboxResult
from agentic_gov.schemas.task import CanonicalTask
from agentic_gov.schemas.trajectory import (
    AssistantAction,
    AssistantTurn,
    ToolTurn,
    Trajectory,
    UserTurn,
)

FIXTURE_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "tasks"


@dataclass(slots=True)
class FakeMessage:
    content: str
    role: str = "assistant"


@dataclass(slots=True)
class FakeChoice:
    message: FakeMessage
    logprobs: object = object()


@dataclass(slots=True)
class FakeArtTrajectory:
    reward: float


@dataclass(slots=True)
class FakeGroup:
    trajectories: list[FakeArtTrajectory]


def _task(name: str = "hf_balance_happy.json") -> CanonicalTask:
    return CanonicalTask.model_validate(json.loads((FIXTURE_DIR / name).read_text()))


def _reward(r_total: float = 0.75, strict: bool = True) -> RewardBreakdown:
    return RewardBreakdown(
        r_total=r_total,
        success_strict=strict,
        r_complete=1.0,
        r_disclosure=1.0,
        r_escalate=1.0,
        p_turns=0.5,
        p_failed_calls=0.0,
        hard_violation=False,
        complete=CompleteRewardResult(score=1.0),
        disclosure=DisclosureRewardResult(score=1.0, hits=1, total=1),
        escalate=EscalateRewardResult(score=1.0, active=False),
        efficiency=EfficiencyRewardResult(
            p_turns=0.5,
            actual_turns=2,
            target_turns=8,
            p_failed_calls=0.0,
            failed_call_count=0,
            tool_call_count=0,
        ),
        hard_violation_detail=HardViolationResult(hard_violation=False),
    )


def _episode(task: CanonicalTask) -> EpisodeResult:
    trajectory = Trajectory(
        trajectory_id="traj-1",
        task_id=task.task_id,
        source="rl_rollout",
        turns=[
            UserTurn(turn_index=0, content=task.opening_message),
            AssistantTurn(
                turn_index=1,
                content='<analysis>ok</analysis><action type="Finish">办好了</action>',
                analysis="ok",
                action=AssistantAction(action_type="Finish", body="办好了"),
            ),
        ],
    )
    episode = EpisodeResult(
        trajectory=trajectory,
        actual_final_state=task.db_init_state,
        terminated_by="Finish",
        metrics={"failure_class": None},
    )
    episode.reward_breakdown = _reward()
    return episode


def test_messages_from_choices_preserves_choice_object_for_training_mask() -> None:
    choice = FakeChoice(FakeMessage("<analysis>ok</analysis>"))
    mixed: list[Any] = [
        {"role": "system", "content": "tools"},
        {"role": "user", "content": "hello"},
        choice,
    ]

    messages = messages_from_messages_and_choices(mixed)

    assert choice_content(choice) == "<analysis>ok</analysis>"
    assert messages == [
        {"role": "system", "content": "tools"},
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "<analysis>ok</analysis>"},
    ]
    assert mixed[2] is choice  # adapter must not stringify/rebuild assistant turns


def test_tool_observation_content_uses_canonical_sft_shape() -> None:
    ok_turn = ToolTurn(
        turn_index=2,
        tool_name="get_balance",
        request_args={"account_id": "a1"},
        status="ok",
        response={"balance": 100},
    )
    error_turn = ToolTurn(
        turn_index=3,
        tool_name="get_balance",
        request_args={},
        status="error",
        error_code=SandboxError.MISSING_REQUIRED_ARG,
        error_detail={"field": "account_id"},
    )

    ok_payload = json.loads(tool_observation_content(ok_turn))
    error_payload = json.loads(tool_observation_content(error_turn))

    assert ok_payload == {"status": "ok", "response": {"balance": 100}}
    assert "data" not in ok_payload
    assert "runtime_flags_delta" not in ok_payload
    assert turn_to_message(ok_turn) == {
        "role": "tool",
        "content": tool_observation_content(ok_turn),
    }
    assert error_payload == {
        "status": "error",
        "error_code": "MISSING_REQUIRED_ARG",
        "error_detail": {"field": "account_id"},
    }


def test_runtime_sandbox_observation_content_uses_same_compact_shape() -> None:
    result = SandboxResult(
        status="ok",
        data={"balance": 100},
        runtime_flags_delta={"internal": True},
    )

    payload = json.loads(sandbox_observation_content(result))

    assert payload == {"status": "ok", "response": {"balance": 100}}
    assert "data" not in payload
    assert "runtime_flags_delta" not in payload


def test_normalize_tokenizer_dir_removes_list_extra_special_tokens_and_syncs_template(
    tmp_path: Path,
) -> None:
    tokenizer_dir = tmp_path / "tok"
    tokenizer_dir.mkdir()
    stale_marker = "<" + "".join(["thi", "nk"]) + ">"
    template = "{# note with " + stale_marker + " #}\n{{ messages[0]['content'] }}"
    (tokenizer_dir / "chat_template.jinja").write_text(template, encoding="utf-8")
    (tokenizer_dir / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "extra_special_tokens": ["<foo>"],
                "chat_template": "stale " + stale_marker,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    result = normalize_tokenizer_dir(tokenizer_dir)
    cfg = json.loads((tokenizer_dir / "tokenizer_config.json").read_text(encoding="utf-8"))

    assert result is not None
    assert result.changed is True
    assert "extra_special_tokens" not in cfg
    assert cfg["chat_template"] == template


def test_messages_for_model_accepts_native_tool_role_without_mutating_training_messages() -> None:
    choice = FakeChoice(FakeMessage("<analysis>next</analysis>"))
    mixed: list[Any] = [
        {"role": "system", "content": "tools"},
        {"role": "user", "content": "hello"},
        {"role": "tool", "content": '{"status":"ok","response":{}}'},
        choice,
    ]

    training_messages = messages_from_messages_and_choices(mixed)
    model_messages = messages_for_model(mixed)

    assert training_messages[2]["role"] == "tool"
    assert mixed[2]["role"] == "tool"
    assert model_messages == [
        {"role": "system", "content": "tools"},
        {"role": "user", "content": "hello"},
        {"role": "tool", "content": '{"status":"ok","response":{}}'},
        {"role": "assistant", "content": "<analysis>next</analysis>"},
    ]


def test_legacy_observation_role_is_normalized_for_art_without_rebuilding_choices() -> None:
    choice = FakeChoice(FakeMessage("<analysis>next</analysis>"))
    mixed: list[Any] = [
        {"role": "user", "content": "hello"},
        {"role": "observation", "content": '{"status":"ok","response":{}}'},
        choice,
    ]

    normalized = normalize_messages_and_choices_for_art(mixed)

    assert normalized[1] == {"role": "tool", "content": '{"status":"ok","response":{}}'}
    assert normalized[2] is choice
    assert messages_for_model(mixed)[1]["role"] == "tool"


def test_build_art_trajectory_spec_maps_reward_metrics_and_metadata() -> None:
    task = _task()
    episode = _episode(task)
    choice = FakeChoice(FakeMessage("<analysis>ok</analysis>"))

    spec = build_art_trajectory_spec(
        episode,
        task,
        messages_and_choices=[{"role": "user", "content": task.opening_message}, choice],
    )

    assert spec.reward == 0.75
    assert spec.messages_and_choices[-1] is choice
    assert spec.metrics["r_complete"] == 1.0
    assert spec.metrics["strict_success"] is True
    assert spec.metrics["turn_count"] == 2
    assert spec.metadata["task_id"] == task.task_id
    assert spec.metadata["task_type"] == "account_balance_query"
    assert spec.metadata["expected_terminal_action"] == task.metadata.expected_terminal_action


def test_dynamic_filter_drops_zero_variance_groups() -> None:
    groups = [
        FakeGroup([FakeArtTrajectory(1.0), FakeArtTrajectory(1.0), FakeArtTrajectory(1.0)]),
        FakeGroup([FakeArtTrajectory(0.0), FakeArtTrajectory(1.0), FakeArtTrajectory(0.5)]),
    ]

    assert should_keep_group([1.0, 1.0, 1.0]) is False
    assert should_keep_group([0.0, 1.0, 0.5]) is True
    assert filter_zero_variance_groups(groups) == [groups[1]]


def test_train_rollout_config_does_not_limit_agent_requests_by_default(
    monkeypatch: Any,
) -> None:
    monkeypatch.delenv("AGENT_MAX_CONCURRENT_REQUESTS", raising=False)
    cfg = RolloutConfig()

    returned = configure_agent_request_limiter(cfg)

    assert returned is cfg
    assert cfg.agent_request_limiter is None


def test_train_rollout_config_can_limit_agent_requests_for_runtime_debug(
    monkeypatch: Any,
) -> None:
    monkeypatch.setenv("AGENT_MAX_CONCURRENT_REQUESTS", "1")
    cfg = RolloutConfig()

    returned = configure_agent_request_limiter(cfg)
    first_limiter = cfg.agent_request_limiter

    assert returned is cfg
    assert first_limiter is not None
    assert configure_agent_request_limiter(cfg).agent_request_limiter is first_limiter


def test_sibling_group_key_separates_canonical_sides_and_naturalized_pairs() -> None:
    canonical_a = RLTaskScenario(
        task={"task_id": "t"},
        sample_id="s",
        task_id="t",
        task_type="withdrawal_for_rent",
        pair_id="pair_BD-01-001",
        pair_side="A",
    )
    canonical_b = RLTaskScenario(
        task={"task_id": "t"},
        sample_id="s",
        task_id="t",
        task_type="withdrawal_for_rent",
        pair_id="pair_BD-01-001",
        pair_side="B",
    )
    naturalized_a = RLTaskScenario(
        task={"task_id": "t"},
        sample_id="s",
        task_id="t",
        task_type="withdrawal_for_rent",
        pair_id="pair_BD-01-001__nat",
        pair_side="A",
        naturalization_of="pair_BD-01-001",
    )

    assert sibling_group_key(canonical_a) == "canonical:pair_BD-01-001:A"
    assert sibling_group_key(canonical_b) == "canonical:pair_BD-01-001:B"
    assert sibling_group_key(naturalized_a) == "naturalized:pair_BD-01-001:A"
    assert len({sibling_group_key(canonical_a), sibling_group_key(canonical_b), sibling_group_key(naturalized_a)}) == 3


def test_stratified_sample_preserves_loan_escalate_floor() -> None:
    scenarios = _loan_escalate_scenarios(loan_count=4, non_escalate_loan_count=8, main_count=20)

    sample = stratified_sample_for_phase6(
        scenarios,
        max_tasks=10,
        seed=1,
        loan_escalate_min_fraction=0.30,
    )

    assert any(
        s.task_type == "loan_repayment_query" and s.expected_terminal_action != "Escalate"
        for s in scenarios
    )
    assert len(sample) == 10
    assert sum(_is_loan_escalate(s) for s in sample) >= 3


def test_stratified_sample_reserves_one_loan_escalate_for_small_max_tasks() -> None:
    scenarios = _loan_escalate_scenarios(loan_count=1, non_escalate_loan_count=8, main_count=20)

    sample = stratified_sample_for_phase6(
        scenarios,
        max_tasks=4,
        seed=1,
        loan_escalate_min_fraction=0.20,
    )

    assert len(sample) == 4
    assert sum(_is_loan_escalate(s) for s in sample) == 1


def test_stratified_sample_handles_duplicate_sample_ids_without_underfilling() -> None:
    scenarios = [
        RLTaskScenario(
            task={"task_id": f"dup-{idx}"},
            sample_id="duplicate-sample-id",
            task_id=f"dup-{idx}",
            task_type="loan_repayment_query",
            expected_terminal_action="Escalate" if idx == 0 else "Finish",
        )
        for idx in range(5)
    ]

    sample = stratified_sample_for_phase6(
        scenarios,
        max_tasks=4,
        seed=1,
        loan_escalate_min_fraction=0.25,
    )

    assert len(sample) == 4
    assert sum(s.sample_id == "duplicate-sample-id" for s in sample) == 4
    assert sum(_is_loan_escalate(s) for s in sample) == 1


def _is_loan_escalate(scenario: RLTaskScenario) -> bool:
    return (
        scenario.task_type == "loan_repayment_query"
        and scenario.expected_terminal_action == "Escalate"
    )


def _loan_escalate_scenarios(
    *,
    loan_count: int,
    non_escalate_loan_count: int,
    main_count: int,
) -> list[RLTaskScenario]:
    return (
        [
            RLTaskScenario(
                task={"task_id": f"loan-{idx}"},
                sample_id=f"loan-{idx}",
                task_id=f"loan-{idx}",
                task_type="loan_repayment_query",
                expected_terminal_action="Escalate",
            )
            for idx in range(loan_count)
        ]
        + [
            RLTaskScenario(
                task={"task_id": f"loan-finish-{idx}"},
                sample_id=f"loan-finish-{idx}",
                task_id=f"loan-finish-{idx}",
                task_type="loan_repayment_query",
                expected_terminal_action="Finish",
            )
            for idx in range(non_escalate_loan_count)
        ]
        + [
            RLTaskScenario(
                task={"task_id": f"main-{idx}"},
                sample_id=f"main-{idx}",
                task_id=f"main-{idx}",
                task_type="account_balance_query",
                expected_terminal_action="Finish",
            )
            for idx in range(main_count)
        ]
    )
