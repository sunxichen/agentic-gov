"""ART-backed online rollout for Phase 6 GRPO.

Rollout must call ``model.openai_client()`` directly so assistant turns are kept
as original OpenAI ``Choice`` objects with logprobs.  ``VllmAgentBackend`` is not
used here because it returns project ``AssistantTurn`` objects and discards the
Choice/logprob payload ART trains on.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from typing import Any, cast

from phase3.data.convert_stream1_to_llamafactory import tools_string_for_task_type

from agentic_gov.reward.schemas import RewardConfig
from agentic_gov.runtime.episode_runner import (
    EpisodeResult,
    ReplayDiverged,
    SimulatorBackend,
    TerminatedBy,
    is_hard_sandbox_result,
)
from agentic_gov.runtime.reward_glue import attach_reward_breakdown
from agentic_gov.sandbox.errors import UnknownToolError
from agentic_gov.schemas.sandbox import DbSnapshot, SandboxResult
from agentic_gov.schemas.task import CanonicalTask
from agentic_gov.schemas.trajectory import AssistantTurn, ToolTurn, Trajectory, UserTurn
from agentic_gov.verifier.format import ParseError, parse_analysis_action
from agentic_gov.verifier.hybrid import AdjudicatorClient
from agentic_gov.verifier.nli import NliChecker, ThresholdBundle
from phase6.free_rollout_eval import _make_sandbox

from .rl_task_pool import RLTaskScenario
from .trajectory_adapter import (
    ArtTrajectorySpec,
    build_art_trajectory_spec,
    choice_content,
    messages_for_model,
    to_art_trajectory,
    turn_to_message,
    user_message,
)


@dataclass(slots=True)
class RolloutConfig:
    max_turns: int = 15
    max_completion_tokens: int = 1024
    temperature: float = 1.0
    top_p: float = 0.95
    logprobs: bool = True
    agent_request_limiter: asyncio.Semaphore | None = None
    # Phase 3 SFT used LLaMA-Factory template=qwen with the ShareGPT tools
    # column.  Keep ART/vLLM rollout on that same native-tools chat-template
    # path; do not hand-roll a tools system prompt and do not add a Qwen3
    # thinking hard-switch unless proven token-equivalent to SFT.


@dataclass(slots=True)
class RewardClients:
    nli_checker: NliChecker
    adjudicator: AdjudicatorClient | None = None
    nli_bundle: ThresholdBundle | None = None
    reward_config: RewardConfig | None = None


@dataclass(slots=True)
class RolloutArtifacts:
    """Server-debug payload returned by ``rollout_spec`` before ART materialisation."""

    spec: ArtTrajectorySpec
    episode_result: EpisodeResult
    task: CanonicalTask
    messages_and_choices: list[Any] = field(default_factory=list)


async def rollout(
    model: Any,
    scenario: RLTaskScenario | dict[str, Any],
    *,
    simulator: SimulatorBackend,
    reward_clients: RewardClients,
    config: RolloutConfig | None = None,
) -> Any:
    """Run one online rollout and return a real ``art.Trajectory``."""

    artifacts = await rollout_spec(
        model,
        scenario,
        simulator=simulator,
        reward_clients=reward_clients,
        config=config,
    )
    return to_art_trajectory(artifacts.spec)


async def rollout_spec(
    model: Any,
    scenario: RLTaskScenario | dict[str, Any],
    *,
    simulator: SimulatorBackend,
    reward_clients: RewardClients,
    config: RolloutConfig | None = None,
) -> RolloutArtifacts:
    """Run one rollout and return a dependency-free ART spec for tests/debugging."""

    cfg = config or RolloutConfig()
    task_payload = scenario.task if isinstance(scenario, RLTaskScenario) else scenario
    task = CanonicalTask.model_validate(task_payload)
    sandbox = _make_sandbox(task)
    tools = json.loads(tools_string_for_task_type(task.task_type))

    messages_and_choices: list[Any] = []
    history: list[dict[str, str]] = []
    turns: list[UserTurn | AssistantTurn | ToolTurn] = []
    turn_index = 0

    # Harness fix from readiness: opening is canonical static seed, never
    # simulator-generated from empty history.
    first_user = _task_opening_message(task)
    messages_and_choices.append(user_message(first_user))
    history.append({"role": "user", "content": first_user})
    turns.append(UserTurn(turn_index=turn_index, content=first_user))
    turn_index += 1

    terminated_by: TerminatedBy = "max_turns"
    metrics: dict[str, Any] = {}

    for _ in range(cfg.max_turns):
        if cfg.agent_request_limiter is None:
            client = model.openai_client()
            completion = await client.chat.completions.create(
                model=model.get_inference_name(),
                messages=messages_for_model(messages_and_choices),
                tools=tools,
                max_completion_tokens=cfg.max_completion_tokens,
                temperature=cfg.temperature,
                top_p=cfg.top_p,
                logprobs=cfg.logprobs,
            )
        else:
            async with cfg.agent_request_limiter:
                client = model.openai_client()
                completion = await client.chat.completions.create(
                    model=model.get_inference_name(),
                    messages=messages_for_model(messages_and_choices),
                    tools=tools,
                    max_completion_tokens=cfg.max_completion_tokens,
                    temperature=cfg.temperature,
                    top_p=cfg.top_p,
                    logprobs=cfg.logprobs,
                )
        choice = completion.choices[0]
        messages_and_choices.append(choice)
        content = choice_content(choice)
        try:
            analysis, action = parse_analysis_action(content)
        except (ParseError, ValueError) as exc:
            terminated_by = "hard_violation"
            metrics = {
                "hard_violation_flag": True,
                "failure_class": "format_failure",
                "error": str(exc),
                "raw_output": content,
            }
            break

        assistant = AssistantTurn(
            turn_index=turn_index,
            content=content,
            analysis=analysis,
            action=action,
        )
        turns.append(assistant)
        history.append({"role": "assistant", "content": assistant.content})
        turn_index += 1

        if action.action_type in {"Finish", "Escalate", "FinishWithRefusal"}:
            terminated_by = cast(TerminatedBy, action.action_type)
            metrics = {"turn_count": len(turns)}
            break

        if action.action_type == "Call_API":
            tool_name = action.tool_name or ""
            tool_args = action.tool_args or {}
            try:
                result = sandbox.execute(tool_name, tool_args)
            except UnknownToolError as exc:
                terminated_by = "hard_violation"
                metrics = {
                    "hard_violation_flag": True,
                    "failure_class": "unknown_tool",
                    "sandbox_error_code": "UNKNOWN_TOOL",
                    "error": str(exc),
                }
                break
            tool_turn = _tool_turn_from_sandbox_result(turn_index, tool_name, tool_args, result)
            turns.append(tool_turn)
            observation_msg = turn_to_message(tool_turn)
            observation = str(observation_msg["content"])
            messages_and_choices.append(observation_msg)
            history.append({"role": "observation", "content": observation})
            turn_index += 1
            if is_hard_sandbox_result(result):
                terminated_by = "hard_violation"
                metrics = {
                    "hard_violation_flag": True,
                    "failure_class": result.error_code.value if result.error_code else None,
                    "sandbox_error_code": result.error_code.value if result.error_code else None,
                    "turn_count": len(turns),
                }
                break
            continue

        if action.action_type == "Ask_User":
            try:
                user_text = await simulator.respond(task, history)
            except ReplayDiverged:
                terminated_by = "divergent"
                metrics = {"divergent": True}
                break
            turns.append(UserTurn(turn_index=turn_index, content=user_text))
            messages_and_choices.append(user_message(user_text))
            history.append({"role": "user", "content": user_text})
            turn_index += 1
            continue

        terminated_by = "hard_violation"
        metrics = {
            "hard_violation_flag": True,
            "failure_class": "assistant_action_missing",
            "error": f"unsupported action_type: {action.action_type}",
        }
        break
    else:
        metrics = {"turn_count": len(turns)}

    episode_result = _episode_result(task, sandbox.export_state(), turns, terminated_by, metrics)
    attach_reward_breakdown(
        episode_result,
        task,
        nli_checker=reward_clients.nli_checker,
        adjudicator=reward_clients.adjudicator,
        nli_bundle=reward_clients.nli_bundle,
        config=reward_clients.reward_config,
    )
    spec = build_art_trajectory_spec(
        episode_result,
        task,
        messages_and_choices=messages_and_choices,
        tools=tools,
    )
    return RolloutArtifacts(
        spec=spec,
        episode_result=episode_result,
        task=task,
        messages_and_choices=messages_and_choices,
    )


def _episode_result(
    task: CanonicalTask,
    final_state: DbSnapshot,
    turns: list[UserTurn | AssistantTurn | ToolTurn],
    terminated_by: TerminatedBy,
    metrics: dict[str, Any],
) -> EpisodeResult:
    trajectory = Trajectory(
        trajectory_id=f"rl_rollout_{task.task_id}",
        task_id=task.task_id,
        source="rl_rollout",
        turns=turns,
        actual_final_state=final_state,
    )
    return EpisodeResult(
        trajectory=trajectory,
        actual_final_state=final_state,
        terminated_by=terminated_by,
        metrics=metrics,
    )


def _tool_turn_from_sandbox_result(
    turn_index: int,
    tool_name: str,
    tool_args: dict[str, Any],
    result: SandboxResult,
) -> ToolTurn:
    return ToolTurn(
        turn_index=turn_index,
        tool_name=tool_name,
        request_args=tool_args,
        status=result.status,
        response=result.data,
        error_code=result.error_code,
        error_detail=result.error_detail,
    )


def _task_opening_message(task: CanonicalTask) -> str:
    opening = getattr(task, "opening_message", None)
    if not isinstance(opening, str) or not opening.strip():
        raise ValueError("Phase 6 rollout requires task.opening_message")
    return opening


__all__ = [
    "RewardClients",
    "RolloutArtifacts",
    "RolloutConfig",
    "rollout",
    "rollout_spec",
]
