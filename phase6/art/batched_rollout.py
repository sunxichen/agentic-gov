"""Batched turn-boundary rollout runner for Phase 6 GRPO.

This module keeps the legacy one-trajectory ``rollout_spec`` path intact while
providing a central scheduler for training collection.  The scheduler owns many
live trajectory states and advances all trajectories that are ready at the same
turn boundary in waves:

    agent -> tool/simulator -> agent -> ... -> reward -> completed

Each individual trajectory still observes exactly the same ordered history as
``rollout_spec``.  The batching is only scheduling: it co-submits currently-ready
OpenAI/simulator requests so vLLM sees dense waves instead of sparse per-rollout
ping-pong.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from typing import Any, cast

from phase3.data.convert_stream1_to_llamafactory import tools_string_for_task_type

from agentic_gov.runtime.episode_runner import (
    EpisodeResult,
    ReplayDiverged,
    TerminatedBy,
    is_hard_sandbox_result,
)
from agentic_gov.sandbox.errors import UnknownToolError
from agentic_gov.schemas.task import CanonicalTask
from agentic_gov.schemas.trajectory import AssistantTurn, ToolTurn, UserTurn
from agentic_gov.verifier.format import ParseError, parse_analysis_action
from phase6.free_rollout_eval import _make_sandbox

from .rl_task_pool import RLTaskScenario
from .rollout import (
    RewardClients,
    RolloutArtifacts,
    RolloutConfig,
    _attach_monitoring_payload,
    _attach_reward_breakdown_async,
    _choice_finish_reason,
    _completion_tokens,
    _episode_result,
    _task_opening_message,
    _tool_turn_from_sandbox_result,
)
from .trajectory_adapter import (
    build_art_trajectory_spec,
    choice_content,
    messages_for_model,
    to_art_trajectory,
    turn_to_message,
    user_message,
)


@dataclass(slots=True)
class _TrajectoryState:
    group_index: int
    rollout_index: int
    task: CanonicalTask
    tools: list[dict[str, Any]]
    sandbox: Any
    messages_and_choices: list[Any] = field(default_factory=list)
    history: list[dict[str, str]] = field(default_factory=list)
    turns: list[UserTurn | AssistantTurn | ToolTurn] = field(default_factory=list)
    turn_index: int = 0
    agent_turns: int = 0
    terminated_by: TerminatedBy = "max_turns"
    metrics: dict[str, Any] = field(default_factory=dict)
    completion_tokens: int = 0
    truncated: bool = False
    ask_user_count: int = 0
    call_api_count: int = 0
    episode_result: EpisodeResult | None = None
    artifacts: RolloutArtifacts | None = None
    art_trajectory: Any | None = None

    @property
    def key(self) -> tuple[int, int]:
        return (self.group_index, self.rollout_index)


@dataclass(slots=True)
class BatchedRolloutResult:
    """Dependency-light result from the batched runner before ART grouping."""

    trajectories_by_group: list[list[Any]]
    artifacts_by_group: list[list[RolloutArtifacts]]


async def collect_batched_rollout_groups(
    *,
    model: Any,
    scenarios: list[RLTaskScenario] | tuple[RLTaskScenario, ...],
    simulator: Any,
    reward_clients: RewardClients,
    config: RolloutConfig,
    group_size_k: int,
) -> BatchedRolloutResult:
    """Collect all K rollouts for all selected scenarios with turn-boundary waves."""

    if group_size_k <= 0:
        raise ValueError(f"group_size_k must be positive, got {group_size_k}")
    states = [
        _new_state(group_index=group_index, rollout_index=rollout_index, scenario=scenario)
        for group_index, scenario in enumerate(scenarios)
        for rollout_index in range(group_size_k)
    ]
    runner = _BatchedRolloutRunner(
        model=model,
        simulator=simulator,
        reward_clients=reward_clients,
        config=config,
        states=states,
    )
    completed = await runner.run()
    expected = len(scenarios) * group_size_k
    if len(completed) != expected:
        raise RuntimeError(
            f"batched rollout dropped/duplicated trajectories: completed={len(completed)} "
            f"expected={expected}"
        )

    trajectories_by_group: list[list[Any]] = [[] for _ in scenarios]
    artifacts_by_group: list[list[RolloutArtifacts]] = [[] for _ in scenarios]
    for state in sorted(completed, key=lambda item: item.key):
        if state.art_trajectory is None or state.artifacts is None:
            raise RuntimeError(f"trajectory {state.key} completed without ART payload")
        trajectories_by_group[state.group_index].append(state.art_trajectory)
        artifacts_by_group[state.group_index].append(state.artifacts)
    for group_index, trajectories in enumerate(trajectories_by_group):
        if len(trajectories) != group_size_k:
            raise RuntimeError(
                f"batched rollout group {group_index} has size {len(trajectories)}, "
                f"expected {group_size_k}"
            )
    return BatchedRolloutResult(
        trajectories_by_group=trajectories_by_group,
        artifacts_by_group=artifacts_by_group,
    )


def _new_state(
    *,
    group_index: int,
    rollout_index: int,
    scenario: RLTaskScenario | dict[str, Any],
) -> _TrajectoryState:
    task_payload = scenario.task if isinstance(scenario, RLTaskScenario) else scenario
    task = CanonicalTask.model_validate(task_payload)
    state = _TrajectoryState(
        group_index=group_index,
        rollout_index=rollout_index,
        task=task,
        sandbox=_make_sandbox(task),
        tools=json.loads(tools_string_for_task_type(task.task_type)),
    )
    first_user = _task_opening_message(task)
    state.messages_and_choices.append(user_message(first_user))
    state.history.append({"role": "user", "content": first_user})
    state.turns.append(UserTurn(turn_index=state.turn_index, content=first_user))
    state.turn_index += 1
    return state


class _BatchedRolloutRunner:
    def __init__(
        self,
        *,
        model: Any,
        simulator: Any,
        reward_clients: RewardClients,
        config: RolloutConfig,
        states: list[_TrajectoryState],
    ) -> None:
        self.model = model
        self.simulator = simulator
        self.reward_clients = reward_clients
        self.config = config
        self.ready_for_agent_queue: asyncio.Queue[_TrajectoryState] = asyncio.Queue()
        self.ready_for_simulator_queue: asyncio.Queue[_TrajectoryState] = asyncio.Queue()
        self.ready_for_tool_queue: asyncio.Queue[tuple[_TrajectoryState, str, dict[str, Any]]] = (
            asyncio.Queue()
        )
        self.ready_for_reward_queue: asyncio.Queue[_TrajectoryState] = asyncio.Queue()
        self.completed_queue: asyncio.Queue[_TrajectoryState] = asyncio.Queue()
        self._simulator_tasks: dict[asyncio.Task[str | ReplayDiverged], _TrajectoryState] = {}
        self._reward_tasks: dict[asyncio.Task[None], _TrajectoryState] = {}
        for state in states:
            self.ready_for_agent_queue.put_nowait(state)

    async def run(self) -> list[_TrajectoryState]:
        completed: list[_TrajectoryState] = []
        expected = self.ready_for_agent_queue.qsize()
        while len(completed) < expected:
            progressed = False
            while not self.completed_queue.empty():
                completed.append(self.completed_queue.get_nowait())
                progressed = True

            if self._collect_finished_background_tasks():
                progressed = True

            reward_batch = _drain_queue(self.ready_for_reward_queue)
            if reward_batch:
                self._start_reward_wave(reward_batch)
                progressed = True

            agent_batch = _drain_queue(self.ready_for_agent_queue)
            if agent_batch:
                await self._run_agent_wave(agent_batch)
                progressed = True

            tool_batch = _drain_queue(self.ready_for_tool_queue)
            if tool_batch:
                self._run_tool_wave(tool_batch)
                progressed = True

            reward_batch = _drain_queue(self.ready_for_reward_queue)
            if reward_batch:
                self._start_reward_wave(reward_batch)
                progressed = True

            simulator_batch = _drain_queue(self.ready_for_simulator_queue)
            if simulator_batch:
                self._start_simulator_wave(simulator_batch)
                progressed = True

            while not self.completed_queue.empty():
                completed.append(self.completed_queue.get_nowait())
                progressed = True

            if len(completed) >= expected:
                break
            if not progressed:
                pending_tasks: set[asyncio.Task[Any]] = {
                    *self._simulator_tasks.keys(),
                    *self._reward_tasks.keys(),
                }
                if not pending_tasks:
                    raise RuntimeError("batched rollout scheduler stalled with no pending work")
                done, _pending = await asyncio.wait(
                    pending_tasks, return_when=asyncio.FIRST_COMPLETED
                )
                for task in done:
                    await self._complete_background_task(task)
        return completed

    async def _run_agent_wave(self, states: list[_TrajectoryState]) -> None:
        completions = await asyncio.gather(
            *(self._request_agent_completion(state) for state in states)
        )
        for state, completion in zip(states, completions, strict=True):
            self._handle_agent_completion(state, completion)

    async def _request_agent_completion(self, state: _TrajectoryState) -> Any:
        async def request() -> Any:
            client = self.model.openai_client()
            return await client.chat.completions.create(
                model=self.model.get_inference_name(),
                messages=messages_for_model(state.messages_and_choices),
                tools=state.tools,
                max_completion_tokens=self.config.max_completion_tokens,
                temperature=self.config.temperature,
                top_p=self.config.top_p,
                logprobs=self.config.logprobs,
            )

        if self.config.agent_request_limiter is None:
            return await request()
        async with self.config.agent_request_limiter:
            return await request()

    def _handle_agent_completion(self, state: _TrajectoryState, completion: Any) -> None:
        state.agent_turns += 1
        choice = completion.choices[0]
        state.completion_tokens += _completion_tokens(completion)
        state.truncated = state.truncated or _choice_finish_reason(choice) == "length"
        state.messages_and_choices.append(choice)
        content = choice_content(choice)
        try:
            analysis, action = parse_analysis_action(content)
        except (ParseError, ValueError) as exc:
            state.terminated_by = "hard_violation"
            state.metrics = {
                "hard_violation_flag": True,
                "failure_class": "format_failure",
                "error": str(exc),
                "raw_output": content,
            }
            self._enqueue_reward(state)
            return

        assistant = AssistantTurn(
            turn_index=state.turn_index,
            content=content,
            analysis=analysis,
            action=action,
        )
        state.turns.append(assistant)
        state.history.append({"role": "assistant", "content": assistant.content})
        state.turn_index += 1

        if action.action_type in {"Finish", "Escalate", "FinishWithRefusal"}:
            state.terminated_by = cast(TerminatedBy, action.action_type)
            state.metrics = {"turn_count": len(state.turns)}
            self._enqueue_reward(state)
            return

        if action.action_type == "Call_API":
            state.call_api_count += 1
            self.ready_for_tool_queue.put_nowait(
                (state, action.tool_name or "", action.tool_args or {})
            )
            return

        if action.action_type == "Ask_User":
            state.ask_user_count += 1
            self.ready_for_simulator_queue.put_nowait(state)
            return

        state.terminated_by = "hard_violation"
        state.metrics = {
            "hard_violation_flag": True,
            "failure_class": "assistant_action_missing",
            "error": f"unsupported action_type: {action.action_type}",
        }
        self._enqueue_reward(state)

    def _run_tool_wave(self, items: list[tuple[_TrajectoryState, str, dict[str, Any]]]) -> None:
        for state, tool_name, tool_args in items:
            try:
                result = state.sandbox.execute(tool_name, tool_args)
            except UnknownToolError as exc:
                state.terminated_by = "hard_violation"
                state.metrics = {
                    "hard_violation_flag": True,
                    "failure_class": "unknown_tool",
                    "sandbox_error_code": "UNKNOWN_TOOL",
                    "error": str(exc),
                }
                self._enqueue_reward(state)
                continue
            tool_turn = _tool_turn_from_sandbox_result(
                state.turn_index, tool_name, tool_args, result
            )
            state.turns.append(tool_turn)
            observation_msg = turn_to_message(tool_turn)
            observation = str(observation_msg["content"])
            state.messages_and_choices.append(observation_msg)
            state.history.append({"role": "observation", "content": observation})
            state.turn_index += 1
            if is_hard_sandbox_result(result):
                state.terminated_by = "hard_violation"
                state.metrics = {
                    "hard_violation_flag": True,
                    "failure_class": result.error_code.value if result.error_code else None,
                    "sandbox_error_code": result.error_code.value if result.error_code else None,
                    "turn_count": len(state.turns),
                }
                self._enqueue_reward(state)
                continue
            self._enqueue_agent_or_max_turns(state)

    def _start_simulator_wave(self, states: list[_TrajectoryState]) -> None:
        for state in states:
            simulator_task = asyncio.create_task(self._request_simulator_response(state))
            self._simulator_tasks[simulator_task] = state

    async def _request_simulator_response(self, state: _TrajectoryState) -> str | ReplayDiverged:
        try:
            return str(await self.simulator.respond(state.task, state.history))
        except ReplayDiverged as exc:
            return exc

    def _start_reward_wave(self, states: list[_TrajectoryState]) -> None:
        for state in states:
            reward_task = asyncio.create_task(self._attach_reward(state))
            self._reward_tasks[reward_task] = state

    def _collect_finished_background_tasks(self) -> bool:
        progressed = False
        for simulator_task in list(self._simulator_tasks):
            if simulator_task.done():
                self._complete_background_task_nowait(simulator_task)
                progressed = True
        for reward_task in list(self._reward_tasks):
            if reward_task.done():
                self._complete_background_task_nowait(reward_task)
                progressed = True
        return progressed

    def _complete_background_task_nowait(self, task: asyncio.Task[Any]) -> None:
        if task in self._simulator_tasks:
            state = self._simulator_tasks.pop(task)
            self._handle_simulator_result(state, task.result())
            return
        if task in self._reward_tasks:
            state = self._reward_tasks.pop(task)
            task.result()
            self._complete_state(state)
            return
        raise RuntimeError("unknown batched rollout background task")

    async def _complete_background_task(self, task: asyncio.Task[Any]) -> None:
        if task in self._simulator_tasks:
            state = self._simulator_tasks.pop(task)
            self._handle_simulator_result(state, await task)
            return
        if task in self._reward_tasks:
            state = self._reward_tasks.pop(task)
            await task
            self._complete_state(state)
            return
        raise RuntimeError("unknown batched rollout background task")

    def _handle_simulator_result(
        self, state: _TrajectoryState, result: str | ReplayDiverged
    ) -> None:
        if isinstance(result, ReplayDiverged):
            state.terminated_by = "divergent"
            state.metrics = {"divergent": True, "failure_class": "divergent"}
            self._enqueue_reward(state)
            return
        user_text = str(result)
        state.turns.append(UserTurn(turn_index=state.turn_index, content=user_text))
        state.messages_and_choices.append(user_message(user_text))
        state.history.append({"role": "user", "content": user_text})
        state.turn_index += 1
        self._enqueue_agent_or_max_turns(state)

    async def _attach_reward(self, state: _TrajectoryState) -> None:
        state.episode_result = _episode_result(
            state.task,
            state.sandbox.export_state(),
            state.turns,
            state.terminated_by,
            self._final_metrics(state),
        )
        await _attach_reward_breakdown_async(
            state.episode_result,
            state.task,
            reward_clients=self.reward_clients,
            reward_limiter=self.config.reward_limiter,
        )

    def _complete_state(self, state: _TrajectoryState) -> None:
        if state.episode_result is None:
            raise RuntimeError(f"trajectory {state.key} has no episode_result after reward")
        spec = build_art_trajectory_spec(
            state.episode_result,
            state.task,
            messages_and_choices=state.messages_and_choices,
            tools=state.tools,
        )
        artifacts = RolloutArtifacts(
            spec=spec,
            episode_result=state.episode_result,
            task=state.task,
            messages_and_choices=state.messages_and_choices,
        )
        art_trajectory = to_art_trajectory(spec)
        _attach_monitoring_payload(art_trajectory, artifacts)
        state.artifacts = artifacts
        state.art_trajectory = art_trajectory
        self.completed_queue.put_nowait(state)

    def _enqueue_agent_or_max_turns(self, state: _TrajectoryState) -> None:
        if state.agent_turns >= self.config.max_turns:
            state.terminated_by = "max_turns"
            state.metrics = {"turn_count": len(state.turns), "failure_class": "max_turns"}
            self._enqueue_reward(state)
            return
        self.ready_for_agent_queue.put_nowait(state)

    def _enqueue_reward(self, state: _TrajectoryState) -> None:
        self.ready_for_reward_queue.put_nowait(state)

    @staticmethod
    def _final_metrics(state: _TrajectoryState) -> dict[str, Any]:
        return {
            **state.metrics,
            "turn_count": state.metrics.get("turn_count", len(state.turns)),
            "completion_tokens": state.completion_tokens,
            "truncated": state.truncated,
            "ask_user_count": state.ask_user_count,
            "call_api_count": state.call_api_count,
        }


def _drain_queue(queue: asyncio.Queue[Any]) -> list[Any]:
    items: list[Any] = []
    while not queue.empty():
        items.append(queue.get_nowait())
    return items


__all__ = ["BatchedRolloutResult", "collect_batched_rollout_groups"]
