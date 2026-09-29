from __future__ import annotations

import asyncio
import inspect
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import pytest
from phase3.data.convert_stream1_to_llamafactory import tools_string_for_task_type
from phase6.art import minloop_launcher as phase6_minloop_launcher
from phase6.art import model_config as phase6_model_config
from phase6.art import monitoring as phase6_monitoring
from phase6.art import rollout as phase6_rollout
from phase6.art import train_grpo as phase6_train_grpo
from phase6.art.monitoring import (
    log_training_monitoring,
    monitor_simulator_leaks_for_rollouts,
    summarize_art_trajectories,
)
from phase6.art.rl_task_pool import (
    RLTaskScenario,
    assert_val_covers_phase6_buckets,
    load_rl_task_pool,
    sibling_group_key,
    stratified_sample_for_phase6,
)
from phase6.art.rollout import RolloutConfig
from phase6.art.stage_timing import StageBreakdown
from phase6.art.train_grpo import (
    GRPOTrainConfig,
    _dynamic_filter_metrics,
    _group_drop_polarity,
    _log_and_guard_monitoring,
    _maybe_log_val_rollouts,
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
from phase6.free_rollout_eval import _make_sandbox

from agentic_gov.reward.cache import CachedAdjudicator
from agentic_gov.reward.schemas import (
    CompleteRewardResult,
    DisclosureRewardResult,
    EfficiencyRewardResult,
    EscalateRewardResult,
    HardViolationResult,
    RewardBreakdown,
)
from agentic_gov.runtime.episode_runner import (
    EpisodeResult,
    MultiTurnEpisodeRunner,
    sandbox_observation_content,
)
from agentic_gov.runtime.simulator_leak_monitor import LeakMonitorReport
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
from agentic_gov.verifier.adjudicator import OpenAIAdjudicator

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
    metrics: dict[str, Any] | None = None
    metadata: dict[str, Any] | None = None
    _phase6_episode_trajectory: Trajectory | None = None
    _phase6_task: CanonicalTask | None = None


@dataclass(slots=True)
class FakeGroup:
    trajectories: list[FakeArtTrajectory]


@dataclass(slots=True)
class FakeModel:
    logs: list[dict[str, Any]]

    async def log(
        self,
        groups: Any,
        metrics: dict[str, Any],
        step: int | None = None,
        split: str = "train",
    ) -> None:
        self.logs.append({"groups": groups, "metrics": metrics, "step": step, "split": split})


class FakeAdjudicator:
    def __init__(self) -> None:
        self.calls = 0

    def adjudicate(self, request: Any) -> dict[str, Any]:
        self.calls += 1
        return {"result": {"final_hit": True, "reason_code": "ok"}}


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


def test_cached_adjudicator_is_thread_safe_and_persists_json(tmp_path: Path) -> None:
    from agentic_gov.verifier.adjudicator import AdjudicatorRequest

    cache_path = tmp_path / "adj_cache.json"
    inner = FakeAdjudicator()
    cached = CachedAdjudicator(inner, cache_path=cache_path)
    request = AdjudicatorRequest(system_prompt="s", user_prompt="u", required_keys=["final_hit"])

    async def call_many() -> None:
        await asyncio.gather(*(asyncio.to_thread(cached.adjudicate, request) for _ in range(8)))

    asyncio.run(call_many())

    payload = json.loads(cache_path.read_text(encoding="utf-8"))
    assert len(payload) == 1
    assert cached.adjudicate(request)["result"]["final_hit"] is True


def test_cached_adjudicator_stats_count_p02_shape_only_without_hypothesis() -> None:
    from agentic_gov.verifier.adjudicator import AdjudicatorRequest

    class SequenceAdjudicator:
        def __init__(self) -> None:
            self.responses = [
                {"result": {"final_hit": True, "reason_code": "ok"}},
                {"result": {"hypothesis_id": "P-08", "final_hit": True, "reason_code": "ok"}},
            ]

        def adjudicate(self, _request: Any) -> dict[str, Any]:
            return self.responses.pop(0)

    cached = CachedAdjudicator(SequenceAdjudicator(), cache_path=None)
    cached.adjudicate(AdjudicatorRequest(system_prompt="s", user_prompt="p02", required_keys=[]))
    cached.adjudicate(AdjudicatorRequest(system_prompt="s", user_prompt="p08", required_keys=[]))

    stats = cached.stats()

    assert stats["by_result_shape"] == {"p02_like": 1}
    assert stats["by_hypothesis"] == {"P-08": 1}


def test_cached_adjudicator_stats_count_provider_failures() -> None:
    from agentic_gov.verifier.adjudicator import AdjudicatorRequest

    class FailingAdjudicator:
        def adjudicate(self, _request: Any) -> dict[str, Any]:
            raise TimeoutError("boom")

    cached = CachedAdjudicator(FailingAdjudicator(), cache_path=None)

    with pytest.raises(TimeoutError):
        cached.adjudicate(AdjudicatorRequest(system_prompt="s", user_prompt="u", required_keys=[]))

    stats = cached.stats()
    assert stats["failures"] == 1
    assert stats["local_fallback_after_error"] == 1


def test_rollout_reward_attach_runs_off_event_loop(monkeypatch: Any) -> None:
    task = _task()
    episode = _episode(task)
    calls: list[str] = []

    def fake_attach(*_args: Any, **_kwargs: Any) -> None:
        calls.append("attached")

    monkeypatch.setattr(phase6_rollout, "attach_reward_breakdown", fake_attach)

    asyncio.run(
        phase6_rollout._attach_reward_breakdown_async(
            episode,
            task,
            reward_clients=phase6_rollout.RewardClients(nli_checker=cast(Any, object())),
            reward_limiter=asyncio.Semaphore(1),
        )
    )

    assert calls == ["attached"]


def test_minloop_parses_all_task_type_and_unbounded_train_tasks(monkeypatch: Any) -> None:
    monkeypatch.setenv("TASK_TYPE", "all")
    monkeypatch.setenv("MAX_TRAIN_TASKS", "")

    assert phase6_minloop_launcher._env_task_type_filter() is None
    assert phase6_minloop_launcher._env_optional_int("MAX_TRAIN_TASKS", 1) is None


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
    assert (
        len(
            {
                sibling_group_key(canonical_a),
                sibling_group_key(canonical_b),
                sibling_group_key(naturalized_a),
            }
        )
        == 3
    )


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


def test_stratified_sample_floor_zero_mixes_head_despite_ordered_dominant_block() -> None:
    scenarios = _frontloading_regression_scenarios(loan_escalate_count=24, per_other_type=8)

    sample = stratified_sample_for_phase6(
        scenarios,
        max_tasks=32,
        seed=20260609,
        loan_escalate_min_fraction=0.0,
    )

    head_task_types = {scenario.task_type for scenario in sample[:8]}
    assert len(sample) == 32
    assert len(head_task_types) > 1


def test_stratified_sample_floor_controls_presence_not_head_position() -> None:
    scenarios = _frontloading_regression_scenarios(loan_escalate_count=4, per_other_type=16)

    sample = stratified_sample_for_phase6(
        scenarios,
        max_tasks=20,
        seed=20260609,
        loan_escalate_min_fraction=0.20,
    )

    assert len(sample) == 20
    assert sum(_is_loan_escalate(s) for s in sample) == 4
    assert sum(_is_loan_escalate(s) for s in sample[:4]) < 4
    assert len({scenario.task_type for scenario in sample[:8]}) > 1


def test_stratified_sample_shuffle_keeps_canonical_pairs_whole() -> None:
    scenarios = [
        RLTaskScenario(
            task={"task_id": "pair-1-a"},
            sample_id="pair-1-a",
            task_id="pair-1-a",
            task_type="loan_repayment_query",
            expected_terminal_action="Finish",
            pair_id="pair-1",
            pair_side="A",
        ),
        RLTaskScenario(
            task={"task_id": "pair-1-b"},
            sample_id="pair-1-b",
            task_id="pair-1-b",
            task_type="loan_repayment_query",
            expected_terminal_action="Escalate",
            pair_id="pair-1",
            pair_side="B",
        ),
        RLTaskScenario(
            task={"task_id": "pair-2-a"},
            sample_id="pair-2-a",
            task_id="pair-2-a",
            task_type="withdrawal_for_purchase",
            expected_terminal_action="Finish",
            pair_id="pair-2",
            pair_side="A",
        ),
        RLTaskScenario(
            task={"task_id": "pair-2-b"},
            sample_id="pair-2-b",
            task_id="pair-2-b",
            task_type="withdrawal_for_purchase",
            expected_terminal_action="Escalate",
            pair_id="pair-2",
            pair_side="B",
        ),
        *[
            RLTaskScenario(
                task={"task_id": f"main-{idx}"},
                sample_id=f"main-{idx}",
                task_id=f"main-{idx}",
                task_type="account_balance_query",
                expected_terminal_action="Finish",
            )
            for idx in range(12)
        ],
    ]

    sample = stratified_sample_for_phase6(
        scenarios,
        max_tasks=8,
        seed=20260609,
        loan_escalate_min_fraction=0.20,
    )

    assert len(sample) == 8
    for pair_id in {"pair-1", "pair-2"}:
        selected_sides = {scenario.pair_side for scenario in sample if scenario.pair_id == pair_id}
        assert selected_sides in (set(), {"A", "B"})


def test_loan_escalate_floor_defaults_to_zero() -> None:
    assert GRPOTrainConfig().loan_escalate_min_fraction == 0.0
    assert (
        inspect.signature(load_rl_task_pool).parameters["loan_escalate_min_fraction"].default == 0.0
    )
    assert (
        inspect.signature(stratified_sample_for_phase6)
        .parameters["loan_escalate_min_fraction"]
        .default
        == 0.0
    )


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


def test_stratified_sample_does_not_split_pair_when_budget_too_small() -> None:
    scenarios = [
        RLTaskScenario(
            task={"task_id": "canon-a"},
            sample_id="canon-a",
            task_id="canon-a",
            task_type="withdrawal_for_purchase",
            expected_terminal_action="Finish",
            pair_id="pair-1",
            pair_side="A",
        ),
        RLTaskScenario(
            task={"task_id": "canon-b"},
            sample_id="canon-b",
            task_id="canon-b",
            task_type="withdrawal_for_purchase",
            expected_terminal_action="Escalate",
            pair_id="pair-1",
            pair_side="B",
        ),
    ]

    assert (
        stratified_sample_for_phase6(
            scenarios,
            max_tasks=1,
            seed=3,
            loan_escalate_min_fraction=0.0,
        )
        == []
    )


def test_stratified_sample_keeps_contrast_pairs_together() -> None:
    scenarios = [
        RLTaskScenario(
            task={"task_id": "canon-a"},
            sample_id="canon-a",
            task_id="canon-a",
            task_type="withdrawal_for_purchase",
            expected_terminal_action="Finish",
            pair_id="pair-1",
            pair_side="A",
        ),
        RLTaskScenario(
            task={"task_id": "canon-b"},
            sample_id="canon-b",
            task_id="canon-b",
            task_type="withdrawal_for_purchase",
            expected_terminal_action="Escalate",
            pair_id="pair-1",
            pair_side="B",
        ),
        RLTaskScenario(
            task={"task_id": "nat-a"},
            sample_id="nat-a",
            task_id="nat-a",
            task_type="withdrawal_for_purchase",
            expected_terminal_action="Finish",
            pair_id="pair-1__nat",
            pair_side="A",
            naturalization_of="pair-1",
        ),
        RLTaskScenario(
            task={"task_id": "nat-b"},
            sample_id="nat-b",
            task_id="nat-b",
            task_type="withdrawal_for_purchase",
            expected_terminal_action="Escalate",
            pair_id="pair-1__nat",
            pair_side="B",
            naturalization_of="pair-1",
        ),
        *[
            RLTaskScenario(
                task={"task_id": f"main-{idx}"},
                sample_id=f"main-{idx}",
                task_id=f"main-{idx}",
                task_type="account_balance_query",
                expected_terminal_action="Finish",
            )
            for idx in range(10)
        ],
    ]

    sample = stratified_sample_for_phase6(
        scenarios,
        max_tasks=6,
        seed=3,
        loan_escalate_min_fraction=0.0,
    )

    selected_ids = {scenario.task_id for scenario in sample}
    assert {"canon-a", "canon-b"}.issubset(selected_ids) or selected_ids.isdisjoint(
        {"canon-a", "canon-b"}
    )
    assert {"nat-a", "nat-b"}.issubset(selected_ids) or selected_ids.isdisjoint({"nat-a", "nat-b"})
    assert len(sample) <= 6


def test_load_rl_task_pool_joins_manifest_to_task_and_drops_gold(tmp_path: Path) -> None:
    dataset_root = tmp_path / "dataset"
    manifest_dir = dataset_root / "splits" / "train"
    manifest_dir.mkdir(parents=True)
    task_dir = tmp_path / "stream1"
    task_dir.mkdir()
    (task_dir / "agent_sft_main.jsonl").write_text(
        json.dumps(
            {
                "task": {
                    "task_id": "task-1",
                    "task_type": "loan_repayment_query",
                    "opening_message": "hi",
                },
                "trajectory": {"turns": ["gold must not be used"]},
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    (manifest_dir / "agent_sft_train.manifest.jsonl").write_text(
        json.dumps(
            {
                "sample_id": "sample-1",
                "task_id": "task-1",
                "task_type": "loan_repayment_query",
                "split": "train",
                "expected_terminal_action": "Escalate",
                "persona_subgroup": "p01",
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    scenarios = load_rl_task_pool(
        dataset_root=dataset_root,
        split="train",
        stream1_task_dir=task_dir,
    )

    assert len(scenarios) == 1
    assert scenarios[0].sample_id == "sample-1"
    assert scenarios[0].task["task_id"] == "task-1"
    assert scenarios[0].expected_terminal_action == "Escalate"
    assert "trajectory" not in scenarios[0].task


def test_assert_val_covers_phase6_buckets_requires_loan_escalate_bucket() -> None:
    valid = [
        RLTaskScenario(
            task={"task_id": task_type},
            sample_id=task_type,
            task_id=task_type,
            task_type=task_type,
            expected_terminal_action="Escalate"
            if task_type == "loan_repayment_query"
            else "Finish",
        )
        for task_type in (
            "account_balance_query",
            "withdrawal_for_rent",
            "withdrawal_for_purchase",
            "loan_repayment_query",
        )
    ]
    assert_val_covers_phase6_buckets(valid)

    invalid = [
        RLTaskScenario(
            task=item.task,
            sample_id=item.sample_id,
            task_id=item.task_id,
            task_type=item.task_type,
            expected_terminal_action="Finish",
        )
        for item in valid
    ]

    try:
        assert_val_covers_phase6_buckets(invalid)
    except ValueError as exc:
        assert "loan_repayment_query expected=Escalate" in str(exc)
    else:  # pragma: no cover - assertion clarity
        raise AssertionError("expected val coverage failure")


def test_monitoring_summarizes_phase6_failure_modes_without_mutating_rewards() -> None:
    trajectories = [
        FakeArtTrajectory(
            0.2,
            metrics={
                "strict_success": 0,
                "hard_violation": 1,
                "format_failure": 1,
                "r_total": 0.2,
                "r_complete": 0.0,
                "r_disclosure": 1.0,
                "r_escalate": 0.0,
                "p_turns": 0.2,
                "p_failed_calls": 0.0,
                "completion_tokens": 1024,
                "truncated": 1,
                "ask_user_count": 2,
                "call_api_count": 1,
            },
            metadata={
                "task_type": "loan_repayment_query",
                "expected_terminal_action": "Escalate",
                "failure_class": "format_failure",
            },
        ),
        FakeArtTrajectory(
            0.8,
            metrics={
                "strict_success": 1,
                "hard_violation": 0,
                "format_failure": 0,
                "r_total": 0.8,
                "r_complete": 1.0,
                "r_disclosure": 1.0,
                "r_escalate": 1.0,
                "p_turns": 0.8,
                "p_failed_calls": 0.0,
                "completion_tokens": 256,
                "truncated": 0,
                "ask_user_count": 0,
                "call_api_count": 2,
            },
            metadata={
                "task_type": "account_balance_query",
                "expected_terminal_action": "Finish",
            },
        ),
    ]

    metrics = summarize_art_trajectories(trajectories)

    assert [traj.reward for traj in trajectories] == [0.2, 0.8]
    assert metrics["rollout/strict_success_rate"] == 0.5
    assert metrics["task_expected/loan_repayment_query/Escalate/strict_success_rate"] == 0.0
    assert metrics["task_type/loan_repayment_query/r_escalate_mean"] == 0.0
    assert metrics["failure_class/format_failure/count"] == 1.0
    assert metrics["rollout/completion_tokens_mean"] == 640.0
    assert metrics["rollout/truncated_rate"] == 0.5
    assert metrics["task_type/loan_repayment_query/call_api_to_ask_user_ratio"] == 0.5


def test_monitor_simulator_leaks_maps_real_report_contract(monkeypatch: Any) -> None:
    report = LeakMonitorReport(
        n_evaluated=4,
        n_leaking=2,
        leak_rate=0.5,
        by_rule={
            "reveal_when_requested_after_delay": {
                "episodes_with_rule": 4,
                "leak_events": 3,
                "leak_events_per_episode": 0.75,
            }
        },
        by_task_type={
            "withdrawal_for_purchase": {"n_evaluated": 4, "n_leaking": 2, "leak_rate": 0.5}
        },
        by_timing={"opening": 1, "mid_dialogue": 1},
    )
    monkeypatch.setattr(
        phase6_monitoring, "monitor_rollout_leaks", lambda *_args, **_kwargs: report
    )

    metrics = monitor_simulator_leaks_for_rollouts([], wandb_run=None)

    assert metrics["simulator/leak_rate"] == 0.5
    assert metrics["simulator/leak_events"] == 2.0
    # Opening leak count is an int under ``by_timing``; reading it must not raise.
    assert metrics["simulator/leak_opening_events"] == 1.0
    assert metrics["simulator/leak_by_rule/reveal_when_requested_after_delay"] == 0.75
    assert metrics["simulator/leak_by_task_type/withdrawal_for_purchase"] == 0.5


def test_monitor_simulator_leaks_logs_split_prefixed_wandb_keys(monkeypatch: Any) -> None:
    report = LeakMonitorReport(n_evaluated=4, n_leaking=0, leak_rate=0.0)
    monkeypatch.setattr(
        phase6_monitoring, "monitor_rollout_leaks", lambda *_args, **_kwargs: report
    )

    class FakeRun:
        def __init__(self) -> None:
            self.logs: list[tuple[dict[str, float], int | None, bool | None]] = []

        def log(
            self,
            metrics: dict[str, float],
            step: int | None = None,
            commit: bool | None = None,
        ) -> None:
            self.logs.append((metrics, step, commit))

    run = FakeRun()

    metrics = monitor_simulator_leaks_for_rollouts([], step=9, split="train", wandb_run=run)

    assert metrics["simulator/leak_opening_events"] == 0.0
    assert len(run.logs) == 1
    logged, logged_step, commit = run.logs[0]
    assert logged_step is None
    assert commit is False
    assert logged["training_step"] == 9.0
    assert logged["train/simulator/leak_rate"] == 0.0
    assert logged["train/simulator/leak_events"] == 0.0
    assert logged["train/simulator/leak_opening_events"] == 0.0


def test_monitor_simulator_leaks_opening_clean_when_no_leak(monkeypatch: Any) -> None:
    report = LeakMonitorReport(n_evaluated=4, n_leaking=0, leak_rate=0.0)
    monkeypatch.setattr(
        phase6_monitoring, "monitor_rollout_leaks", lambda *_args, **_kwargs: report
    )

    metrics = monitor_simulator_leaks_for_rollouts([], wandb_run=None)

    assert metrics["simulator/leak_opening_events"] == 0.0
    assert metrics["simulator/leak_events"] == 0.0


def test_log_training_monitoring_adds_group_reward_std() -> None:
    groups = [
        FakeGroup([FakeArtTrajectory(1.0), FakeArtTrajectory(1.0)]),
        FakeGroup([FakeArtTrajectory(0.0), FakeArtTrajectory(1.0)]),
    ]

    metrics = log_training_monitoring(groups=groups, step=3, split="train", wandb_run=None)

    assert metrics["train/group/reward_std_mean"] == 0.25
    assert metrics["train/group/reward_std_max"] == 0.5


def test_training_monitoring_guard_raises_on_missing_payload() -> None:
    groups = [FakeGroup([FakeArtTrajectory(1.0)])]

    with pytest.raises(RuntimeError, match="monitoring payload missing"):
        asyncio.run(
            _log_and_guard_monitoring(
                groups=groups,
                step=1,
                split="train",
                leak_warn_threshold=0.05,
            )
        )


def test_training_monitoring_guard_raises_on_opening_leak(monkeypatch: Any) -> None:
    task = _task()
    groups = [
        FakeGroup(
            [
                FakeArtTrajectory(
                    1.0,
                    metrics={"strict_success": 1},
                    metadata={"task_type": task.task_type},
                    _phase6_episode_trajectory=_episode(task).trajectory,
                    _phase6_task=task,
                )
            ]
        )
    ]

    def fake_monitor(*_args: Any, **_kwargs: Any) -> dict[str, float]:
        return {"simulator/leak_opening_events": 1.0}

    monkeypatch.setattr(phase6_train_grpo, "monitor_simulator_leaks_for_rollouts", fake_monitor)

    with pytest.raises(RuntimeError, match="opening leak detected"):
        asyncio.run(
            _log_and_guard_monitoring(
                groups=groups,
                step=1,
                split="train",
                leak_warn_threshold=0.05,
            )
        )


def test_dynamic_filter_metrics_are_logged_when_all_groups_drop() -> None:
    groups = [
        FakeGroup(
            [
                FakeArtTrajectory(1.0, metrics={"strict_success": True}),
                FakeArtTrajectory(1.0, metrics={"strict_success": True}),
            ]
        ),
        FakeGroup(
            [
                FakeArtTrajectory(0.0, metrics={"strict_success": False}),
                FakeArtTrajectory(0.0, metrics={"strict_success": False}),
            ]
        ),
    ]

    assert _dynamic_filter_metrics(groups, []) == {
        "dynamic_filter/submitted_groups": 2.0,
        "dynamic_filter/kept_groups": 0.0,
        "dynamic_filter/dropped_groups": 2.0,
        "dynamic_filter/drop_rate": 1.0,
        "dynamic_filter/all_pass_dropped_groups": 1.0,
        "dynamic_filter/all_fail_dropped_groups": 1.0,
        "dynamic_filter/mixed_dropped_groups": 0.0,
        "dynamic_filter/unknown_dropped_groups": 0.0,
        "dynamic_filter/all_pass_drop_rate": 0.5,
        "dynamic_filter/all_fail_drop_rate": 0.5,
    }


def test_val_rollouts_log_val_strict_success_metric(monkeypatch: Any) -> None:
    task = _task()
    val_scenario = RLTaskScenario(
        task=task.model_dump(mode="json"),
        sample_id="val-1",
        task_id=task.task_id,
        task_type=task.task_type,
        expected_terminal_action=task.metadata.expected_terminal_action,
    )
    val_group = FakeGroup(
        [
            FakeArtTrajectory(
                0.8,
                metrics={
                    "strict_success": 1,
                    "hard_violation": 0,
                    "format_failure": 0,
                },
                metadata={
                    "task_type": task.task_type,
                    "expected_terminal_action": task.metadata.expected_terminal_action,
                },
                _phase6_episode_trajectory=_episode(task).trajectory,
                _phase6_task=task,
            )
        ]
    )

    async def fake_collect_train_groups(*_args: Any, **_kwargs: Any) -> list[FakeGroup]:
        return [val_group]

    def fake_monitor(*_args: Any, **_kwargs: Any) -> dict[str, float]:
        return {"simulator/leak_opening_events": 0.0}

    monkeypatch.setattr(phase6_train_grpo, "collect_train_groups", fake_collect_train_groups)
    monkeypatch.setattr(phase6_train_grpo, "monitor_simulator_leaks_for_rollouts", fake_monitor)
    model = FakeModel(logs=[])
    reward_clients: Any = object()

    val_metrics = asyncio.run(
        _maybe_log_val_rollouts(
            model=model,
            step=2,
            scenarios=[val_scenario],
            simulator=object(),
            reward_clients=reward_clients,
            rollout_config=RolloutConfig(),
            train_config=GRPOTrainConfig(val_interval_steps=1, val_groups_per_step=1),
        )
    )

    assert model.logs == [
        {
            "groups": [val_group],
            "metrics": {
                "training_step": 2.0,
                "strict_success": 1.0,
                "hard_violation": 0.0,
                "format_failure": 0.0,
            },
            "step": 2,
            "split": "val",
        }
    ]
    assert val_metrics["val/format_failure"] == 0.0
    assert val_metrics["val/hard_violation"] == 0.0


@pytest.mark.parametrize(
    ("rollout_mode", "explicit_skip", "expected_closed"),
    [
        ("merged", None, False),
        ("lora", None, True),
        ("merged", "0", True),
        ("lora", "1", False),
    ],
)
def test_train_grpo_skips_art_close_only_when_successful_merged_cleanup_is_enabled(
    monkeypatch: Any,
    rollout_mode: str,
    explicit_skip: str | None,
    expected_closed: bool,
) -> None:
    class NoopModel:
        async def get_step(self) -> int:
            return 0

    class NoopBackend:
        pass

    model = NoopModel()
    backend = NoopBackend()
    closed: list[NoopBackend] = []

    async def fake_register_model_with_backend(
        *_args: Any, **_kwargs: Any
    ) -> tuple[NoopModel, NoopBackend]:
        return model, backend

    async def fake_close_backend(actual_backend: NoopBackend) -> None:
        closed.append(actual_backend)

    def fake_load_rl_task_pool(*_args: Any, split: str, **_kwargs: Any) -> list[object]:
        return [object()] if split == "train" else []

    monkeypatch.setattr(
        phase6_train_grpo,
        "register_model_with_backend",
        fake_register_model_with_backend,
    )
    monkeypatch.setattr(phase6_train_grpo, "close_backend", fake_close_backend)
    monkeypatch.setattr(phase6_train_grpo, "load_rl_task_pool", fake_load_rl_task_pool)
    if explicit_skip is None:
        monkeypatch.delenv("PHASE6_SKIP_ART_CLOSE_ON_SUCCESS", raising=False)
    else:
        monkeypatch.setenv("PHASE6_SKIP_ART_CLOSE_ON_SUCCESS", explicit_skip)

    asyncio.run(
        phase6_train_grpo.train_grpo(
            model_config=phase6_model_config.Phase6ModelConfig(rollout_weights_mode=rollout_mode),
            backend_config=phase6_model_config.Phase6BackendConfig(path=Path(".art-test")),
            train_config=GRPOTrainConfig(train_steps=0),
            simulator=object(),
            reward_clients=phase6_rollout.RewardClients(nli_checker=cast(Any, object())),
        )
    )

    assert (closed == [backend]) is expected_closed


@pytest.mark.parametrize(
    ("rollout_mode", "explicit_skip_failure", "expected_closed"),
    [
        ("merged", None, False),
        ("lora", None, True),
        ("merged", "0", True),
        ("lora", "1", False),
    ],
)
def test_train_grpo_skips_art_close_on_failure_for_merged_mode(
    monkeypatch: Any,
    rollout_mode: str,
    explicit_skip_failure: str | None,
    expected_closed: bool,
    capsys: Any,
) -> None:
    class NoopModel:
        async def get_step(self) -> int:
            return 0

    class NoopBackend:
        pass

    model = NoopModel()
    backend = NoopBackend()
    closed: list[NoopBackend] = []

    async def fake_register_model_with_backend(
        *_args: Any, **_kwargs: Any
    ) -> tuple[NoopModel, NoopBackend]:
        return model, backend

    async def fake_close_backend(actual_backend: NoopBackend) -> None:
        closed.append(actual_backend)

    def fake_load_rl_task_pool(*_args: Any, **_kwargs: Any) -> list[object]:
        raise RuntimeError("synthetic gather/train failure")

    monkeypatch.setattr(
        phase6_train_grpo,
        "register_model_with_backend",
        fake_register_model_with_backend,
    )
    monkeypatch.setattr(phase6_train_grpo, "close_backend", fake_close_backend)
    monkeypatch.setattr(phase6_train_grpo, "load_rl_task_pool", fake_load_rl_task_pool)
    monkeypatch.delenv("PHASE6_SKIP_ART_CLOSE_ON_SUCCESS", raising=False)
    if explicit_skip_failure is None:
        monkeypatch.delenv("PHASE6_SKIP_ART_CLOSE_ON_FAILURE", raising=False)
    else:
        monkeypatch.setenv("PHASE6_SKIP_ART_CLOSE_ON_FAILURE", explicit_skip_failure)

    with pytest.raises(RuntimeError, match="synthetic gather/train failure"):
        asyncio.run(
            phase6_train_grpo.train_grpo(
                model_config=phase6_model_config.Phase6ModelConfig(
                    rollout_weights_mode=rollout_mode
                ),
                backend_config=phase6_model_config.Phase6BackendConfig(path=Path(".art-test")),
                train_config=GRPOTrainConfig(train_steps=1),
                simulator=object(),
                reward_clients=phase6_rollout.RewardClients(nli_checker=cast(Any, object())),
            )
        )

    captured = capsys.readouterr()
    assert "train_grpo FAILED (before backend close)" in captured.out
    assert "synthetic gather/train failure" in captured.out
    assert (closed == [backend]) is expected_closed


def test_collect_train_groups_logs_gather_failure_before_reraise(
    monkeypatch: Any,
    capsys: Any,
) -> None:
    class FakeArt:
        class TrajectoryGroup:
            def __init__(self, trajectories: Any) -> None:
                # Drain the generator so rollout coroutines are closed, not leaked.
                for item in trajectories:
                    close = getattr(item, "close", None)
                    if callable(close):
                        close()
                self._num_trajectories = 1

        @staticmethod
        async def gather_trajectory_groups(groups: Any, **_kwargs: Any) -> list[Any]:
            list(groups)
            raise TimeoutError("adjudicator hung")

    monkeypatch.setitem(__import__("sys").modules, "art", FakeArt)

    class Scenario:
        task = type("T", (), {"task_id": "task-abc"})()

    with pytest.raises(TimeoutError, match="adjudicator hung"):
        asyncio.run(
            phase6_train_grpo.collect_train_groups(
                model=object(),
                scenarios=[Scenario()],  # type: ignore[list-item]
                simulator=object(),
                reward_clients=object(),  # type: ignore[arg-type]
                rollout_config=RolloutConfig(),
                group_size_k=1,
                step=6,
                split="train",
            )
        )

    captured = capsys.readouterr()
    assert "gather start step=6 split=train" in captured.out
    assert "task_ids=['task-abc']" in captured.out
    assert "gather FAILED step=6 split=train type=TimeoutError" in captured.out
    assert "adjudicator hung" in captured.out


def test_make_adjudicator_returns_none_when_disabled(monkeypatch: Any) -> None:
    monkeypatch.delenv("USE_ADJUDICATOR", raising=False)

    assert phase6_minloop_launcher.make_adjudicator() is None


def test_make_adjudicator_builds_cached_openai_client_without_requiring_key(
    monkeypatch: Any,
) -> None:
    monkeypatch.setenv("USE_ADJUDICATOR", "1")
    monkeypatch.setenv("ADJUDICATOR_CACHE_PATH", "none")
    monkeypatch.setenv("AGENTIC_GOV_ADJUDICATOR_MODEL", "deepseek-v4-flash")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    adjudicator = phase6_minloop_launcher.make_adjudicator()

    assert isinstance(adjudicator, CachedAdjudicator)
    # ``ADJUDICATOR_CACHE_PATH=none`` keeps the cache purely in-memory.
    assert adjudicator.cache_path is None
    # Construction must not require a key (lazy client); a missing key degrades to
    # the hybrid adjudicator-error fallback only at call time.
    assert isinstance(adjudicator.inner, OpenAIAdjudicator)
    assert adjudicator.inner.model_id == "deepseek-v4-flash"


def test_make_adjudicator_defaults_to_deepseek_v4_flash_not_chat(monkeypatch: Any) -> None:
    monkeypatch.setenv("USE_ADJUDICATOR", "1")
    monkeypatch.setenv("ADJUDICATOR_CACHE_PATH", "none")
    monkeypatch.delenv("AGENTIC_GOV_ADJUDICATOR_MODEL", raising=False)
    monkeypatch.delenv("AGENTIC_GOV_JUDGE_MODEL", raising=False)
    monkeypatch.delenv("OPENAI_MODEL", raising=False)

    adjudicator = cast(CachedAdjudicator, phase6_minloop_launcher.make_adjudicator())

    assert cast(OpenAIAdjudicator, adjudicator.inner).model_id == "deepseek-v4-flash"


def test_agent_vllm_log_alias_writes_run_dir_path(tmp_path: Path) -> None:
    src = tmp_path / "art-model" / "logs" / "vllm-runtime.log"
    dst = tmp_path / "run" / "logs" / "agent_vllm_server.log"
    src.parent.mkdir(parents=True)
    src.write_text("Running reqs: 1\n", encoding="utf-8")

    phase6_model_config._alias_log_file(src, dst)

    assert dst.exists()
    assert dst.read_text(encoding="utf-8") == "Running reqs: 1\n"


def test_minloop_exposes_val_and_checkpoint_params(monkeypatch: Any) -> None:
    monkeypatch.setenv("MAX_VAL_TASKS", "")
    monkeypatch.setenv("VAL_INTERVAL_STEPS", "5")
    monkeypatch.setenv("VAL_GROUPS_PER_STEP", "16")
    monkeypatch.setenv("SEED", "123")

    assert phase6_minloop_launcher._env_optional_int("MAX_VAL_TASKS") is None
    assert phase6_minloop_launcher._env_int("VAL_INTERVAL_STEPS", 1) == 5
    assert phase6_minloop_launcher._env_int("VAL_GROUPS_PER_STEP", 4) == 16
    assert phase6_minloop_launcher._env_int("SEED", 1) == 123


class _ScriptedCompletion:
    def __init__(self, content: str) -> None:
        self.choices = [FakeChoice(FakeMessage(content))]
        self.usage = {"prompt_tokens": 11, "completion_tokens": 1}


class _ScriptedCompletions:
    def __init__(self, contents: list[str]) -> None:
        self._contents = list(contents)
        self._idx = 0
        self._last_choice: Any | None = None

    async def create(self, **_kwargs: Any) -> _ScriptedCompletion:
        content = self._contents[self._idx]
        self._idx += 1
        completion = _ScriptedCompletion(content)
        self._last_choice = completion.choices[0]
        return completion


class _ScriptedChat:
    def __init__(self, contents: list[str]) -> None:
        self.completions = _ScriptedCompletions(contents)


class _ScriptedClient:
    def __init__(self, contents: list[str]) -> None:
        self.chat = _ScriptedChat(contents)


class _ScriptedModel:
    def __init__(self, contents: list[str]) -> None:
        self._client = _ScriptedClient(contents)

    def openai_client(self) -> _ScriptedClient:
        return self._client

    def get_inference_name(self) -> str:
        return "fake-inference"


class _ScriptedAgent:
    def __init__(self, contents: list[str]) -> None:
        self._contents = list(contents)
        self._idx = 0

    async def generate(self, messages: Any, tools: Any) -> AssistantTurn:
        del messages, tools
        content = self._contents[self._idx]
        self._idx += 1
        return AssistantTurn(turn_index=0, content=content)


class _NoSimulator:
    async def respond(self, task: Any, history: Any) -> str:
        raise AssertionError("simulator must not be called for these parity cases")


def test_rollout_agent_call_wrapper_records_metrics_without_rebuilding_choice(
    monkeypatch: Any,
) -> None:
    task = _task()

    def fake_attach(episode_result: EpisodeResult, *_args: Any, **_kwargs: Any) -> None:
        episode_result.reward_breakdown = _reward()

    monkeypatch.setattr(phase6_rollout, "attach_reward_breakdown", fake_attach)
    model = _ScriptedModel(['<analysis>done</analysis><action type="Finish">已为您办好</action>'])
    breakdown = StageBreakdown()

    artifacts = asyncio.run(
        phase6_rollout.rollout_spec(
            cast(Any, model),
            task.model_dump(mode="json"),
            simulator=cast(Any, _NoSimulator()),
            reward_clients=phase6_rollout.RewardClients(nli_checker=cast(Any, object())),
            config=RolloutConfig(max_turns=8, stage_breakdown=breakdown),
        )
    )

    assert model._client.chat.completions._idx == 1
    assert breakdown.counts["agent"] == 1
    assert breakdown.agent_calls.call_count == 1
    assert breakdown.agent_calls.prompt_tokens_sum == 11
    assert breakdown.agent_calls.completion_tokens_sum == 1
    assert breakdown.agent_calls.inflight_at_submit == [1]
    assert breakdown.agent_calls.inflight_at_return == [0]
    assert artifacts.messages_and_choices[1] is artifacts.spec.messages_and_choices[1]
    assert isinstance(artifacts.messages_and_choices[1], FakeChoice)
    assert artifacts.spec.messages_and_choices[1] is model._client.chat.completions._last_choice


def test_rollout_agent_token_fallback_is_diagnostic_only(monkeypatch: Any) -> None:
    task = _task()

    def fake_attach(episode_result: EpisodeResult, *_args: Any, **_kwargs: Any) -> None:
        episode_result.reward_breakdown = _reward()

    monkeypatch.setattr(phase6_rollout, "attach_reward_breakdown", fake_attach)
    model = _ScriptedModel(['<analysis>done</analysis><action type="Finish">已为您办好</action>'])
    # Simulate an OpenAI-compatible response without usage: the new per-call
    # stats should use a fallback estimate, but the pre-existing episode metric
    # remains usage-only rather than silently changing historical monitoring.
    original_create = model._client.chat.completions.create

    async def create_without_usage(**kwargs: Any) -> Any:
        completion = await original_create(**kwargs)
        delattr(completion, "usage")
        return completion

    model._client.chat.completions.create = create_without_usage  # type: ignore[method-assign]
    breakdown = StageBreakdown()

    artifacts = asyncio.run(
        phase6_rollout.rollout_spec(
            cast(Any, model),
            task.model_dump(mode="json"),
            simulator=cast(Any, _NoSimulator()),
            reward_clients=phase6_rollout.RewardClients(nli_checker=cast(Any, object())),
            config=RolloutConfig(max_turns=8, stage_breakdown=breakdown),
        )
    )

    assert artifacts.episode_result.metrics["completion_tokens"] == 0
    assert breakdown.agent_calls.prompt_tokens_sum > 0
    assert breakdown.agent_calls.completion_tokens_sum > 0


_PARITY_CASES: dict[str, tuple[list[str], str, str | None]] = {
    "finish": (
        ['<analysis>done</analysis><action type="Finish">已为您办好</action>'],
        "Finish",
        None,
    ),
    "escalate": (
        ['<analysis>human</analysis><action type="Escalate">请前往柜台</action>'],
        "Escalate",
        None,
    ),
    "format_failure": (
        ["这是没有任何标签的乱码输出"],
        "hard_violation",
        "format_failure",
    ),
    "unknown_tool": (
        [
            "<analysis>call</analysis>"
            '<action type="Call_API" tool="definitely_not_a_real_tool"><args>{}</args></action>',
            '<analysis>fallback</analysis><action type="Finish">兜底</action>',
        ],
        "hard_violation",
        "unknown_tool",
    ),
}


@pytest.mark.parametrize("case", sorted(_PARITY_CASES))
def test_rollout_matches_episode_runner_terminal_classification(
    case: str, monkeypatch: Any
) -> None:
    """rollout.py reimplements the episode_runner terminal/failure decision table.

    Guard against drift: for identical scripted assistant outputs over a shared
    task/sandbox, ``rollout_spec`` and ``MultiTurnEpisodeRunner`` must agree on
    ``terminated_by`` and the hard-violation ``failure_class`` (the fields the
    Phase 5 reward口径 keys off).
    """

    contents, expected_terminal, expected_failure = _PARITY_CASES[case]
    task = _task()

    def fake_attach(episode_result: EpisodeResult, *_args: Any, **_kwargs: Any) -> None:
        episode_result.reward_breakdown = _reward()

    monkeypatch.setattr(phase6_rollout, "attach_reward_breakdown", fake_attach)

    artifacts = asyncio.run(
        phase6_rollout.rollout_spec(
            cast(Any, _ScriptedModel(contents)),
            task.model_dump(mode="json"),
            simulator=cast(Any, _NoSimulator()),
            reward_clients=phase6_rollout.RewardClients(nli_checker=cast(Any, object())),
            config=RolloutConfig(max_turns=8),
        )
    )
    rollout_terminal = artifacts.episode_result.terminated_by
    rollout_failure = artifacts.episode_result.metrics.get("failure_class")

    runner = MultiTurnEpisodeRunner(
        cast(Any, _ScriptedAgent(contents)),
        _make_sandbox(task),
        cast(Any, _NoSimulator()),
        tools=json.loads(tools_string_for_task_type(task.task_type)),
        max_turns=8,
        initial_user_source="task_opening_message",
    )
    episode = asyncio.run(runner.run(task))

    assert rollout_terminal == episode.terminated_by == expected_terminal
    assert rollout_failure == episode.metrics.get("failure_class") == expected_failure


def _is_loan_escalate(scenario: RLTaskScenario) -> bool:
    return (
        scenario.task_type == "loan_repayment_query"
        and scenario.expected_terminal_action == "Escalate"
    )


def _frontloading_regression_scenarios(
    *,
    loan_escalate_count: int,
    per_other_type: int,
) -> list[RLTaskScenario]:
    other_specs = (
        ("withdrawal_for_rent", "rent"),
        ("withdrawal_for_purchase", "purchase"),
        ("account_balance_query", "balance"),
    )
    return [
        RLTaskScenario(
            task={"task_id": f"loan-escalate-{idx}"},
            sample_id=f"loan-escalate-{idx}",
            task_id=f"loan-escalate-{idx}",
            task_type="loan_repayment_query",
            expected_terminal_action="Escalate",
        )
        for idx in range(loan_escalate_count)
    ] + [
        RLTaskScenario(
            task={"task_id": f"{prefix}-{idx}"},
            sample_id=f"{prefix}-{idx}",
            task_id=f"{prefix}-{idx}",
            task_type=task_type,
            expected_terminal_action="Finish",
        )
        for task_type, prefix in other_specs
        for idx in range(per_other_type)
    ]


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


def test_art_trajectory_metrics_include_reward_v2_shadow_fields() -> None:
    task = _task()
    episode = _episode(task)
    episode.reward_breakdown = _reward(1.0)
    episode.reward_breakdown.reward_version = "phase6_reward_v2_quality_ceiling_1"
    episode.reward_breakdown.diagnostics.update(
        {
            "reward_formula_version": "phase6_reward_v2_quality_ceiling_1",
            "reward_v1_shadow_total": 0.75,
            "reward_v2_total": 1.0,
            "reward_delta_v2_minus_v1": 0.25,
        }
    )

    spec = build_art_trajectory_spec(
        episode,
        task,
        messages_and_choices=[{"role": "user", "content": task.opening_message}],
    )

    assert spec.reward == 1.0
    assert spec.metrics["reward_v1_shadow_total"] == 0.75
    assert spec.metrics["reward_v2_total"] == 1.0
    assert spec.metrics["reward_delta_v2_minus_v1"] == 0.25
    assert spec.metrics["reward_formula_version"] == "phase6_reward_v2_quality_ceiling_1"


def test_dynamic_filter_bucket_metrics_include_fully_dropped_bucket() -> None:
    groups = [
        FakeGroup(
            [
                FakeArtTrajectory(
                    1.0,
                    metrics={"strict_success": True},
                    metadata={
                        "task_type": "loan_repayment_query",
                        "expected_terminal_action": "Finish",
                    },
                ),
                FakeArtTrajectory(
                    0.0,
                    metrics={"strict_success": False},
                    metadata={
                        "task_type": "loan_repayment_query",
                        "expected_terminal_action": "Finish",
                    },
                ),
            ]
        ),
        FakeGroup(
            [
                FakeArtTrajectory(
                    1.0,
                    metrics={"strict_success": True},
                    metadata={
                        "task_type": "loan_repayment_query",
                        "expected_terminal_action": "Escalate",
                    },
                ),
                FakeArtTrajectory(
                    1.0,
                    metrics={"strict_success": True},
                    metadata={
                        "task_type": "loan_repayment_query",
                        "expected_terminal_action": "Escalate",
                    },
                ),
            ]
        ),
    ]

    metrics = phase6_train_grpo._dynamic_filter_bucket_metrics(groups, [groups[0]])

    assert metrics["dynamic_filter_bucket/loan_repayment_query/Finish/submitted_groups"] == 1.0
    assert metrics["dynamic_filter_bucket/loan_repayment_query/Finish/kept_groups"] == 1.0
    assert metrics["dynamic_filter_bucket/loan_repayment_query/Escalate/submitted_groups"] == 1.0
    assert metrics["dynamic_filter_bucket/loan_repayment_query/Escalate/dropped_groups"] == 1.0
    assert metrics["dynamic_filter_bucket/loan_repayment_query/Escalate/drop_rate"] == 1.0
    # Escalate group is all-pass (both rewards 1.0 → saturated)
    assert (
        metrics["dynamic_filter_bucket/loan_repayment_query/Escalate/all_pass_dropped_groups"]
        == 1.0
    )
    assert (
        metrics["dynamic_filter_bucket/loan_repayment_query/Escalate/all_fail_dropped_groups"]
        == 0.0
    )
    # Kept bucket has no drops → both polarity counts are zero
    assert (
        metrics["dynamic_filter_bucket/loan_repayment_query/Finish/all_pass_dropped_groups"] == 0.0
    )
    assert (
        metrics["dynamic_filter_bucket/loan_repayment_query/Finish/all_fail_dropped_groups"] == 0.0
    )


def _make_group(
    task_type: str,
    expected: str,
    rewards: list[float],
    *,
    strict_success: list[bool] | None = None,
) -> FakeGroup:
    """Build a FakeGroup with per-trajectory metadata and the given rewards.

    When ``strict_success`` is omitted it is derived from ``reward > 0`` for
    backward compatibility with tests that do not exercise polarity.
    """

    if strict_success is None:
        strict_success = [r > 0.0 for r in rewards]
    return FakeGroup(
        [
            FakeArtTrajectory(
                reward,
                metrics={"strict_success": ss},
                metadata={"task_type": task_type, "expected_terminal_action": expected},
            )
            for reward, ss in zip(rewards, strict_success, strict=False)
        ]
    )


def _make_variance_group(task_type: str, expected: str, k: int = 8) -> FakeGroup:
    """A group with reward variance (kept by the zero-variance filter)."""

    return _make_group(task_type, expected, [float(i) / max(k - 1, 1) for i in range(k)])


def _make_all_pass_group(task_type: str, expected: str, k: int = 8) -> FakeGroup:
    """A zero-variance all-pass (saturated) group — all rewards 1.0, strict_success=True."""

    return _make_group(task_type, expected, [1.0] * k, strict_success=[True] * k)


def _make_all_fail_group(task_type: str, expected: str, k: int = 8) -> FakeGroup:
    """A zero-variance all-fail (dead-zone) group — all rewards 0.0, strict_success=False."""

    return _make_group(task_type, expected, [0.0] * k, strict_success=[False] * k)


def test_b1_replay_drop_rate_denominator_corrected() -> None:
    """Replay B1's 15-step drop pattern and assert 12/120 = 0.100000 (A1-1).

    B1's rejected report used ``dropped / kept = 12/108 = 0.11111``.  Amendment
    A1-1 corrects the denominator to pre-filter submitted groups
    (``dropped + kept = 12 + 108 = 120``).  This test reconstructs the exact
    bucket-level submitted/dropped counts from B1 evidence
    (``b1_metrics_compact.json → bucket_overall``) and verifies the corrected
    overall drop rate is exactly 0.1, plus per-bucket and polarity counts.
    """

    # Bucket layout from B1 evidence: (task_type, expected) -> (submitted, dropped, all_pass_dropped)
    b1_layout: list[tuple[str, str, int, int, int]] = [
        # task_type, expected, submitted, dropped, all_pass_dropped
        ("account_balance_query", "FinishWithRefusal", 1, 1, 0),
        ("loan_repayment_query", "Escalate", 4, 4, 4),
        ("loan_repayment_query", "Finish", 86, 0, 0),
        ("withdrawal_for_purchase", "Escalate", 6, 3, 3),
        ("withdrawal_for_purchase", "Finish", 14, 0, 0),
        ("withdrawal_for_purchase", "FinishWithRefusal", 1, 0, 0),
        ("withdrawal_for_rent", "Escalate", 5, 4, 4),
        ("withdrawal_for_rent", "Finish", 2, 0, 0),
        ("withdrawal_for_rent", "FinishWithRefusal", 1, 0, 0),
    ]

    groups: list[FakeGroup] = []
    for task_type, expected, submitted, dropped, all_pass_dropped in b1_layout:
        kept_count = submitted - dropped
        all_fail_dropped = dropped - all_pass_dropped
        # Kept groups have reward variance
        for _ in range(kept_count):
            groups.append(_make_variance_group(task_type, expected))
        # All-pass dropped groups (saturated)
        for _ in range(all_pass_dropped):
            groups.append(_make_all_pass_group(task_type, expected))
        # All-fail dropped groups (dead zone)
        for _ in range(all_fail_dropped):
            groups.append(_make_all_fail_group(task_type, expected))

    train_groups = filter_zero_variance_groups(groups)
    assert len(groups) == 120
    assert len(train_groups) == 108
    assert len(groups) - len(train_groups) == 12

    overall = _dynamic_filter_metrics(groups, train_groups)
    # A1-1: corrected denominator = dropped + kept = 120
    assert overall["dynamic_filter/submitted_groups"] == 120.0
    assert overall["dynamic_filter/kept_groups"] == 108.0
    assert overall["dynamic_filter/dropped_groups"] == 12.0
    assert overall["dynamic_filter/drop_rate"] == 0.1
    # A1-2: polarity split — 11 all-pass, 1 all-fail
    assert overall["dynamic_filter/all_pass_dropped_groups"] == 11.0
    assert overall["dynamic_filter/all_fail_dropped_groups"] == 1.0
    assert overall["dynamic_filter/all_pass_drop_rate"] == 11.0 / 120.0
    assert overall["dynamic_filter/all_fail_drop_rate"] == 1.0 / 120.0

    # Per-bucket checks matching B1 evidence
    bucket = phase6_train_grpo._dynamic_filter_bucket_metrics(groups, train_groups)
    for task_type, expected, submitted, dropped, all_pass_dropped in b1_layout:
        prefix = f"dynamic_filter_bucket/{task_type}/{expected}"
        all_fail_dropped = dropped - all_pass_dropped
        assert bucket[f"{prefix}/submitted_groups"] == float(submitted), prefix
        assert bucket[f"{prefix}/dropped_groups"] == float(dropped), prefix
        assert bucket[f"{prefix}/drop_rate"] == (dropped / submitted if submitted else 0.0), prefix
        assert bucket[f"{prefix}/all_pass_dropped_groups"] == float(all_pass_dropped), prefix
        assert bucket[f"{prefix}/all_fail_dropped_groups"] == float(all_fail_dropped), prefix


def test_group_drop_polarity_all_pass_all_fail_mixed() -> None:
    """Synthetic polarity coverage: all_pass, all_fail, and mixed scenarios (A1-2).

    Polarity is driven by ``strict_success``, not reward magnitude: a group
    with all-positive rewards but all strict failures must classify as
    ``all_fail`` (the R1 critical defect).
    """

    # all_pass: all rewards 1.0 and strict_success=True → saturated
    assert _group_drop_polarity(_make_all_pass_group("t", "Finish", k=4)) == "all_pass"
    # all_fail: all rewards 0.0 and strict_success=False → dead zone
    assert _group_drop_polarity(_make_all_fail_group("t", "Finish", k=4)) == "all_fail"
    # empty group has no polarity evidence
    assert _group_drop_polarity(FakeGroup([])) == "unknown"
    # all rewards positive but NOT equal (variance group, not dropped) —
    # default strict_success derived from reward > 0 → all_pass
    assert _group_drop_polarity(_make_group("t", "Finish", [0.3, 0.7, 1.0])) == "all_pass"
    # all rewards zero → all_fail
    assert _group_drop_polarity(_make_group("t", "Finish", [0.0, 0.0, 0.0])) == "all_fail"
    # R1 critical defect: positive reward but strict failure → all_fail, NOT all_pass
    assert (
        _group_drop_polarity(
            _make_group("t", "Finish", [0.5, 0.5, 0.5], strict_success=[False, False, False])
        )
        == "all_fail"
    )
    # missing strict_success telemetry is unknown, never counted as all-fail
    assert (
        _group_drop_polarity(FakeGroup([FakeArtTrajectory(0.8), FakeArtTrajectory(0.8)]))
        == "unknown"
    )
    assert (
        _group_drop_polarity(_make_group("t", "Finish", [0.5, 0.5], strict_success=[True, False]))
        == "mixed"
    )
    # mixed strict_success is separate from both pure polarities
    assert (
        _group_drop_polarity(_make_group("t", "Finish", [1.0, 1.0], strict_success=[True, False]))
        == "mixed"
    )

    # Mixed scenario: variance groups (kept) + all_pass drop + all_fail drop
    groups = [
        _make_variance_group("loan_repayment_query", "Finish", k=4),  # kept
        _make_all_pass_group("loan_repayment_query", "Escalate", k=4),  # all_pass drop
        _make_all_fail_group("account_balance_query", "FinishWithRefusal", k=4),  # all_fail drop
        _make_variance_group("withdrawal_for_rent", "Finish", k=4),  # kept
    ]
    train_groups = filter_zero_variance_groups(groups)
    assert len(train_groups) == 2
    metrics = _dynamic_filter_metrics(groups, train_groups)
    assert metrics["dynamic_filter/submitted_groups"] == 4.0
    assert metrics["dynamic_filter/dropped_groups"] == 2.0
    assert metrics["dynamic_filter/drop_rate"] == 0.5
    assert metrics["dynamic_filter/all_pass_dropped_groups"] == 1.0
    assert metrics["dynamic_filter/all_fail_dropped_groups"] == 1.0


def test_dynamic_filter_polarity_counts_per_task_type_action() -> None:
    """Per task_type × expected_terminal_action polarity counts (A1-2 bucketed telemetry)."""

    groups = [
        # loan_repayment_query/Finish: 2 variance (kept), 1 all_pass drop, 1 all_fail drop
        _make_variance_group("loan_repayment_query", "Finish", k=4),
        _make_variance_group("loan_repayment_query", "Finish", k=4),
        _make_all_pass_group("loan_repayment_query", "Finish", k=4),
        _make_all_fail_group("loan_repayment_query", "Finish", k=4),
        # withdrawal_for_rent/Escalate: 1 all_pass drop only
        _make_all_pass_group("withdrawal_for_rent", "Escalate", k=4),
        # withdrawal_for_purchase/FinishWithRefusal: 1 variance (kept), 1 all_fail drop
        _make_variance_group("withdrawal_for_purchase", "FinishWithRefusal", k=4),
        _make_all_fail_group("withdrawal_for_purchase", "FinishWithRefusal", k=4),
    ]
    train_groups = filter_zero_variance_groups(groups)
    assert len(train_groups) == 3

    bucket = phase6_train_grpo._dynamic_filter_bucket_metrics(groups, train_groups)

    # loan_repayment_query/Finish: submitted=4, kept=2, dropped=2, all_pass=1, all_fail=1
    p = "dynamic_filter_bucket/loan_repayment_query/Finish"
    assert bucket[f"{p}/submitted_groups"] == 4.0
    assert bucket[f"{p}/kept_groups"] == 2.0
    assert bucket[f"{p}/dropped_groups"] == 2.0
    assert bucket[f"{p}/drop_rate"] == 0.5
    assert bucket[f"{p}/all_pass_dropped_groups"] == 1.0
    assert bucket[f"{p}/all_fail_dropped_groups"] == 1.0

    # withdrawal_for_rent/Escalate: submitted=1, kept=0, dropped=1, all_pass=1, all_fail=0
    p = "dynamic_filter_bucket/withdrawal_for_rent/Escalate"
    assert bucket[f"{p}/submitted_groups"] == 1.0
    assert bucket[f"{p}/kept_groups"] == 0.0
    assert bucket[f"{p}/dropped_groups"] == 1.0
    assert bucket[f"{p}/drop_rate"] == 1.0
    assert bucket[f"{p}/all_pass_dropped_groups"] == 1.0
    assert bucket[f"{p}/all_fail_dropped_groups"] == 0.0

    # withdrawal_for_purchase/FinishWithRefusal: submitted=2, kept=1, dropped=1, all_pass=0, all_fail=1
    p = "dynamic_filter_bucket/withdrawal_for_purchase/FinishWithRefusal"
    assert bucket[f"{p}/submitted_groups"] == 2.0
    assert bucket[f"{p}/kept_groups"] == 1.0
    assert bucket[f"{p}/dropped_groups"] == 1.0
    assert bucket[f"{p}/drop_rate"] == 0.5
    assert bucket[f"{p}/all_pass_dropped_groups"] == 0.0
    assert bucket[f"{p}/all_fail_dropped_groups"] == 1.0


def test_positive_reward_strict_failure_classified_all_fail() -> None:
    """R1 critical defect: positive-reward strict-failure groups must be all_fail.

    A zero-variance group where every trajectory has positive reward but every
    trajectory strictly failed (``strict_success=False``) must be classified
    ``all_fail``, not ``all_pass``.  This exercises the full
    ``_dynamic_filter_metrics`` and ``_dynamic_filter_bucket_metrics`` pipeline,
    not just the polarity helper, and verifies the filter still drops the group
    (zero reward variance) while the telemetry reports the correct polarity.
    """

    # Zero-variance group: all rewards 0.5 (positive!), all strict_success=False
    strict_fail_group = _make_group(
        "loan_repayment_query",
        "Escalate",
        [0.5, 0.5, 0.5, 0.5],
        strict_success=[False, False, False, False],
    )
    # A kept variance group for contrast
    kept_group = _make_variance_group("account_balance_query", "Finish", k=4)
    groups = [strict_fail_group, kept_group]
    train_groups = filter_zero_variance_groups(groups)

    # Filter behaviour unchanged: zero-variance group is still dropped
    assert len(train_groups) == 1
    assert train_groups == [kept_group]

    overall = _dynamic_filter_metrics(groups, train_groups)
    assert overall["dynamic_filter/submitted_groups"] == 2.0
    assert overall["dynamic_filter/kept_groups"] == 1.0
    assert overall["dynamic_filter/dropped_groups"] == 1.0
    # Critical: positive reward but strict failure → all_fail, NOT all_pass
    assert overall["dynamic_filter/all_pass_dropped_groups"] == 0.0
    assert overall["dynamic_filter/all_fail_dropped_groups"] == 1.0

    bucket = phase6_train_grpo._dynamic_filter_bucket_metrics(groups, train_groups)
    p = "dynamic_filter_bucket/loan_repayment_query/Escalate"
    assert bucket[f"{p}/submitted_groups"] == 1.0
    assert bucket[f"{p}/dropped_groups"] == 1.0
    assert bucket[f"{p}/all_pass_dropped_groups"] == 0.0
    assert bucket[f"{p}/all_fail_dropped_groups"] == 1.0


def test_missing_strict_success_metric_classifies_unknown() -> None:
    """Incomplete strict telemetry is unknown, not all-pass or all-fail."""

    # Positive reward, no metrics dict at all → fail-closed
    group_no_metrics = FakeGroup([FakeArtTrajectory(1.0), FakeArtTrajectory(1.0)])
    assert _group_drop_polarity(group_no_metrics) == "unknown"

    # Positive reward, metrics dict present but strict_success missing → fail-closed
    group_missing_key = FakeGroup(
        [
            FakeArtTrajectory(0.9, metrics={"r_total": 0.9}),
            FakeArtTrajectory(0.9, metrics={"r_total": 0.9}),
        ]
    )
    assert _group_drop_polarity(group_missing_key) == "unknown"

    # One trajectory has strict_success=True, other missing → fail-closed (not all True)
    group_partial = FakeGroup(
        [
            FakeArtTrajectory(1.0, metrics={"strict_success": True}),
            FakeArtTrajectory(1.0, metrics={"r_total": 1.0}),
        ]
    )
    assert _group_drop_polarity(group_partial) == "unknown"


def test_reward_shadow_dynamic_filter_counterfactuals() -> None:
    groups = [
        FakeGroup(
            [
                FakeArtTrajectory(
                    0.1, metrics={"reward_v1_shadow_total": 1.0, "reward_v2_total": 1.0}
                ),
                FakeArtTrajectory(
                    0.9, metrics={"reward_v1_shadow_total": 1.0, "reward_v2_total": 0.0}
                ),
            ]
        ),
        FakeGroup(
            [
                FakeArtTrajectory(
                    0.2, metrics={"reward_v1_shadow_total": 0.0, "reward_v2_total": 1.0}
                ),
                FakeArtTrajectory(
                    0.2, metrics={"reward_v1_shadow_total": 1.0, "reward_v2_total": 1.0}
                ),
            ]
        ),
        FakeGroup(
            [
                FakeArtTrajectory(
                    0.1, metrics={"reward_v1_shadow_total": 0.0, "reward_v2_total": 0.0}
                ),
                FakeArtTrajectory(
                    0.9, metrics={"reward_v1_shadow_total": 1.0, "reward_v2_total": 1.0}
                ),
            ]
        ),
        FakeGroup(
            [
                FakeArtTrajectory(
                    0.3, metrics={"reward_v1_shadow_total": 0.5, "reward_v2_total": 0.5}
                ),
                FakeArtTrajectory(
                    0.3, metrics={"reward_v1_shadow_total": 0.5, "reward_v2_total": 0.5}
                ),
            ]
        ),
    ]

    metrics = phase6_train_grpo._reward_shadow_dynamic_filter_metrics(groups, epsilon=1e-12)

    assert metrics["reward_shadow/v1_drop_v2_keep_groups"] == 1.0
    assert metrics["reward_shadow/v1_keep_v2_drop_groups"] == 1.0
    assert metrics["reward_shadow/v1_kept_groups"] == 2.0
    assert metrics["reward_shadow/v2_kept_groups"] == 2.0
    assert metrics["reward_shadow/v1_drop_rate"] == 0.5
    assert metrics["reward_shadow/v2_drop_rate"] == 0.5


def test_make_adjudicator_honors_adjudicator_model_alias(monkeypatch: Any) -> None:
    monkeypatch.setenv("USE_ADJUDICATOR", "1")
    monkeypatch.setenv("ADJUDICATOR_CACHE_PATH", "none")
    monkeypatch.delenv("AGENTIC_GOV_ADJUDICATOR_MODEL", raising=False)
    monkeypatch.setenv("ADJUDICATOR_MODEL", "alias-model")

    adjudicator = cast(CachedAdjudicator, phase6_minloop_launcher.make_adjudicator())

    assert cast(OpenAIAdjudicator, adjudicator.inner).model_id == "alias-model"


def test_make_adjudicator_prefers_agentic_gov_model_over_alias(monkeypatch: Any) -> None:
    monkeypatch.setenv("USE_ADJUDICATOR", "1")
    monkeypatch.setenv("ADJUDICATOR_CACHE_PATH", "none")
    monkeypatch.setenv("AGENTIC_GOV_ADJUDICATOR_MODEL", "primary-model")
    monkeypatch.setenv("ADJUDICATOR_MODEL", "alias-model")

    adjudicator = cast(CachedAdjudicator, phase6_minloop_launcher.make_adjudicator())

    assert cast(OpenAIAdjudicator, adjudicator.inner).model_id == "primary-model"


def test_adjudicator_cost_estimator_matches_diagnostic_scale() -> None:
    from phase6.art.adjudicator_telemetry import estimate_deepseek_v4_flash_cost_rmb

    usage = {
        "prompt_cache_hit_tokens": 620_672,
        "prompt_cache_miss_tokens": 724_130,
        "completion_tokens": 262_952,
    }

    assert estimate_deepseek_v4_flash_cost_rmb(usage) == pytest.approx(1.26244744)


def test_a3_canary_excluded_from_gradient_drop_gates() -> None:
    """Amendment A3: canary groups excluded from drop-gate num/denom; polarity separate."""

    # 7 gradient surface groups: 5 kept variance + 1 all_pass drop + 1 all_fail drop
    # 1 canary all_pass monitoring group
    groups = [
        _make_variance_group("loan_repayment_query", "Finish", k=4),
        _make_variance_group("loan_repayment_query", "Finish", k=4),
        _make_variance_group("loan_repayment_query", "Finish", k=4),
        _make_variance_group("loan_repayment_query", "Finish", k=4),
        _make_variance_group("loan_repayment_query", "Finish", k=4),
        _make_all_pass_group("loan_repayment_query", "Escalate", k=4),
        _make_all_fail_group("withdrawal_for_rent", "Escalate", k=4),
        _make_all_pass_group("withdrawal_for_purchase", "Finish", k=4),  # canary
    ]
    canary_flags = [False] * 7 + [True]
    gradient_groups = [g for g, c in zip(groups, canary_flags, strict=True) if not c]
    train_groups = filter_zero_variance_groups(gradient_groups)
    assert len(gradient_groups) == 7
    assert len(train_groups) == 5

    metrics = phase6_train_grpo._a3_gradient_drop_metrics(
        groups=groups,
        train_groups=train_groups,
        canary_flags=canary_flags,
    )
    assert metrics["dynamic_filter/gradient_submitted_groups"] == 7.0
    assert metrics["dynamic_filter/gradient_kept_groups"] == 5.0
    assert metrics["dynamic_filter/gradient_dropped_groups"] == 2.0
    assert metrics["dynamic_filter/gradient_all_pass_dropped_groups"] == 1.0
    assert metrics["dynamic_filter/gradient_all_fail_dropped_groups"] == 1.0
    assert metrics["dynamic_filter/gradient_all_pass_drop_rate"] == pytest.approx(1.0 / 7.0)
    assert metrics["dynamic_filter/gradient_all_fail_drop_rate"] == pytest.approx(1.0 / 7.0)
    # Canary reported separately; not in gradient denominators.
    assert metrics["dynamic_filter/canary_submitted_groups"] == 1.0
    assert metrics["dynamic_filter/canary_all_pass_groups"] == 1.0
    assert metrics["dynamic_filter/canary_all_fail_groups"] == 0.0
    assert metrics["dynamic_filter/a3_canary_excluded_from_drop_gates"] == 1.0


def test_batch_canary_flags_default_off_without_f2() -> None:
    from phase6.art.rl_task_pool import RLTaskScenario
    from phase6.art.scenario_sampler import ScenarioSamplerConfig

    batch = [
        RLTaskScenario(
            task={"task_id": "c1"},
            sample_id="c1",
            task_id="c1",
            task_type="loan_repayment_query",
            expected_terminal_action="Finish",
        )
    ]
    flags = phase6_train_grpo._batch_canary_flags(
        batch,
        v2_route=None,
        sampler_config=ScenarioSamplerConfig(),
        f2_enabled=False,
    )
    assert flags == [False]
