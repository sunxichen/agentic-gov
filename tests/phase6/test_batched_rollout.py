from __future__ import annotations

import asyncio
import json
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from phase6.art import batched_rollout as phase6_batched_rollout
from phase6.art import minloop_launcher as phase6_minloop_launcher
from phase6.art import rollout as phase6_rollout
from phase6.art.rollout import RolloutConfig

from agentic_gov.reward.schemas import (
    CompleteRewardResult,
    DisclosureRewardResult,
    EfficiencyRewardResult,
    EscalateRewardResult,
    HardViolationResult,
    RewardBreakdown,
)
from agentic_gov.runtime.episode_runner import EpisodeResult
from agentic_gov.schemas.task import CanonicalTask

FIXTURE_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "tasks"


@dataclass(slots=True)
class _FakeMessage:
    content: str
    role: str = "assistant"


@dataclass(slots=True)
class _FakeChoice:
    message: _FakeMessage
    finish_reason: str | None = None
    logprobs: object = object()


class _FakeArtTrajectory:
    def __init__(self, **kwargs: Any) -> None:
        self.__dict__.update(kwargs)


class _FakeArtGroup:
    def __init__(self, trajectories: list[Any]) -> None:
        self.trajectories = list(trajectories)


class _FakeCompletion:
    def __init__(self, content: str) -> None:
        self.choices = [_FakeChoice(_FakeMessage(content))]
        self.usage = {"completion_tokens": 1}


class _ConcurrentScriptedCompletions:
    def __init__(self, contents: list[str], *, expected_first_wave: int = 1) -> None:
        self._contents = list(contents)
        self._idx = 0
        self.active = 0
        self.max_active = 0
        self.expected_first_wave = expected_first_wave
        self.first_wave_event = asyncio.Event()

    async def create(self, **_kwargs: Any) -> _FakeCompletion:
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            if self._idx < self.expected_first_wave:
                if self.active >= self.expected_first_wave:
                    self.first_wave_event.set()
                await asyncio.wait_for(self.first_wave_event.wait(), timeout=1.0)
            content = self._contents[self._idx]
            self._idx += 1
            await asyncio.sleep(0)
            return _FakeCompletion(content)
        finally:
            self.active -= 1


class _ScriptedModel:
    def __init__(self, contents: list[str], *, expected_first_wave: int = 1) -> None:
        completions = _ConcurrentScriptedCompletions(
            contents, expected_first_wave=expected_first_wave
        )
        self.completions = completions
        self._client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=completions))

    def openai_client(self) -> Any:
        return self._client

    def get_inference_name(self) -> str:
        return "fake-inference"


class _EchoSimulator:
    def __init__(self) -> None:
        self.calls: list[list[dict[str, str]]] = []

    async def respond(self, _task: Any, history: list[dict[str, str]]) -> str:
        self.calls.append(list(history))
        await asyncio.sleep(0)
        return "我的身份证号是110101199001011237。"


def _task(name: str = "hf_balance_happy.json") -> CanonicalTask:
    return CanonicalTask.model_validate(json.loads((FIXTURE_DIR / name).read_text()))


def _reward(r_total: float = 0.75) -> RewardBreakdown:
    return RewardBreakdown(
        r_total=r_total,
        success_strict=True,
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


def _install_fake_art(monkeypatch: Any) -> None:
    fake_art = types.SimpleNamespace(Trajectory=_FakeArtTrajectory, TrajectoryGroup=_FakeArtGroup)
    monkeypatch.setitem(sys.modules, "art", fake_art)


def test_batched_rollout_submits_ready_agent_turns_in_one_wave(
    monkeypatch: Any,
) -> None:
    _install_fake_art(monkeypatch)
    rewards: list[str] = []

    def fake_attach(episode_result: EpisodeResult, *_args: Any, **_kwargs: Any) -> None:
        rewards.append(episode_result.trajectory.trajectory_id)
        episode_result.reward_breakdown = _reward()

    monkeypatch.setattr(phase6_rollout, "attach_reward_breakdown", fake_attach)
    task = _task().model_dump(mode="json")
    model = _ScriptedModel(
        [
            '<analysis>ask</analysis><action type="Ask_User">请提供身份证号</action>',
            '<analysis>ask</analysis><action type="Ask_User">请提供身份证号</action>',
            '<analysis>done</analysis><action type="Finish">已为您查询</action>',
            '<analysis>done</analysis><action type="Finish">已为您查询</action>',
        ],
        expected_first_wave=2,
    )
    simulator = _EchoSimulator()

    result = asyncio.run(
        phase6_batched_rollout.collect_batched_rollout_groups(
            model=cast(Any, model),
            scenarios=(cast(Any, task),),
            simulator=cast(Any, simulator),
            reward_clients=phase6_rollout.RewardClients(nli_checker=cast(Any, object())),
            config=RolloutConfig(max_turns=4),
            group_size_k=2,
        )
    )

    assert model.completions.max_active == 2
    assert len(simulator.calls) == 2
    assert len(rewards) == 2
    assert len(result.trajectories_by_group) == 1
    assert len(result.trajectories_by_group[0]) == 2
    for trajectory in result.trajectories_by_group[0]:
        assert trajectory.reward == 0.75
        assert trajectory.messages_and_choices[-1].logprobs is not None
        assert trajectory._phase6_episode_trajectory is not None
        assert trajectory._phase6_task is not None


def test_batched_rollout_preserves_call_api_and_hard_violation_semantics(
    monkeypatch: Any,
) -> None:
    _install_fake_art(monkeypatch)

    def fake_attach(episode_result: EpisodeResult, *_args: Any, **_kwargs: Any) -> None:
        episode_result.reward_breakdown = _reward()

    monkeypatch.setattr(phase6_rollout, "attach_reward_breakdown", fake_attach)
    task = _task().model_dump(mode="json")
    model = _ScriptedModel(
        [
            '<analysis>verify</analysis><action type="Call_API" tool="verify_identity"><args>{"id_number":"110101199001011237"}</args></action>',
            "not valid xml",
            '<analysis>done</analysis><action type="Finish">已核验</action>',
        ],
        expected_first_wave=2,
    )

    result = asyncio.run(
        phase6_batched_rollout.collect_batched_rollout_groups(
            model=cast(Any, model),
            scenarios=(cast(Any, task),),
            simulator=cast(Any, _EchoSimulator()),
            reward_clients=phase6_rollout.RewardClients(nli_checker=cast(Any, object())),
            config=RolloutConfig(max_turns=4),
            group_size_k=2,
        )
    )

    trajectories = result.trajectories_by_group[0]
    by_failure = {traj.metadata.get("failure_class"): traj for traj in trajectories}
    assert None in by_failure
    assert "format_failure" in by_failure
    assert by_failure[None].metrics["call_api_count"] == 1
    assert by_failure["format_failure"].metadata["terminated_by"] == "hard_violation"


def test_adjudicator_concurrency_is_not_whole_reward_limiter(monkeypatch: Any) -> None:
    monkeypatch.setenv("ADJUDICATOR_MAX_CONCURRENCY", "8")
    monkeypatch.delenv("REWARD_MAX_CONCURRENCY", raising=False)

    cfg = phase6_minloop_launcher.rollout_config()

    assert cfg.reward_limiter is None


def test_train_mode_requires_nli_endpoint_by_default(monkeypatch: Any) -> None:
    monkeypatch.setenv("MODE", "train")
    monkeypatch.delenv("NLI_ENDPOINT", raising=False)

    try:
        phase6_minloop_launcher.make_nli()
    except RuntimeError as exc:
        assert "NLI_ENDPOINT is required" in str(exc)
    else:  # pragma: no cover - assertion readability.
        raise AssertionError("make_nli should require NLI_ENDPOINT in train mode")
