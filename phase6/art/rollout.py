"""ART-backed online rollout for Phase 6 GRPO.

Rollout must call ``model.openai_client()`` directly so assistant turns are kept
as original OpenAI ``Choice`` objects with logprobs.  ``VllmAgentBackend`` is not
used here because it returns project ``AssistantTurn`` objects and discards the
Choice/logprob payload ART trains on.
"""

from __future__ import annotations

import asyncio
import json
import time
import traceback
from dataclasses import dataclass, field
from typing import Any, cast

from phase3.data.convert_stream1_to_llamafactory import tools_string_for_task_type

from agentic_gov.reward.schemas import RewardConfig, RewardV3ConfigBinding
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
from .stage_timing import StageBreakdown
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
    reward_limiter: asyncio.Semaphore | None = None
    # Optional per-step stage timing accumulator (PHASE6_STAGE_BREAKDOWN). When
    # set, rollout_spec records agent/simulator/sandbox/reward busy-time into it.
    stage_breakdown: StageBreakdown | None = None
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
    v3_config_binding: RewardV3ConfigBinding | None = None
    expected_v3_config_binding_id: str | None = None


@dataclass(slots=True)
class RolloutArtifacts:
    """Server-debug payload returned by ``rollout_spec`` before ART materialisation."""

    spec: ArtTrajectorySpec
    episode_result: EpisodeResult
    task: CanonicalTask
    messages_and_choices: list[Any] = field(default_factory=list)


def _record_stage(cfg: RolloutConfig, stage: str, start: float) -> None:
    """Add elapsed busy-time for ``stage`` to the optional breakdown accumulator."""

    if cfg.stage_breakdown is not None:
        cfg.stage_breakdown.add(stage, time.perf_counter() - start)


def _scenario_task_id(scenario: RLTaskScenario | dict[str, Any]) -> str:
    if isinstance(scenario, dict):
        task = scenario.get("task")
        if isinstance(task, dict):
            return str(task.get("task_id", "?"))
        if task is not None:
            return str(getattr(task, "task_id", "?"))
        return str(scenario.get("task_id", "?"))
    task = getattr(scenario, "task", None)
    if task is not None:
        return str(getattr(task, "task_id", "?"))
    return str(getattr(scenario, "task_id", "?"))


async def rollout(
    model: Any,
    scenario: RLTaskScenario | dict[str, Any],
    *,
    simulator: SimulatorBackend,
    reward_clients: RewardClients,
    config: RolloutConfig | None = None,
) -> Any:
    """Run one online rollout and return a real ``art.Trajectory``."""

    task_id = _scenario_task_id(scenario)
    try:
        artifacts = await rollout_spec(
            model,
            scenario,
            simulator=simulator,
            reward_clients=reward_clients,
            config=config,
        )
        art_trajectory = to_art_trajectory(artifacts.spec)
        _attach_monitoring_payload(art_trajectory, artifacts)
        return art_trajectory
    except Exception as exc:
        # Log at the rollout boundary so ART gather's max_exceptions=0 re-raise
        # still leaves a durable type/message/task_id in the run log before any
        # later NCCL close hang can mask the traceback.
        print(
            f"[phase6] rollout FAILED task_id={task_id} type={type(exc).__name__} message={exc!s}",
            flush=True,
        )
        traceback.print_exc()
        raise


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
    completion_tokens = 0
    truncated = False
    ask_user_count = 0
    call_api_count = 0

    for _ in range(cfg.max_turns):
        completion = await _create_agent_completion(
            cfg,
            model=model,
            messages_and_choices=messages_and_choices,
            tools=tools,
        )
        choice = completion.choices[0]
        completion_tokens += _completion_tokens(completion)
        truncated = truncated or _choice_finish_reason(choice) == "length"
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
            call_api_count += 1
            tool_name = action.tool_name or ""
            tool_args = action.tool_args or {}
            _sandbox_t0 = time.perf_counter()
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
            _record_stage(cfg, "sandbox", _sandbox_t0)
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
            ask_user_count += 1
            _sim_t0 = time.perf_counter()
            try:
                user_text = await simulator.respond(task, history)
            except ReplayDiverged:
                terminated_by = "divergent"
                metrics = {"divergent": True, "failure_class": "divergent"}
                break
            _record_stage(cfg, "simulator", _sim_t0)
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
        metrics = {"turn_count": len(turns), "failure_class": "max_turns"}

    metrics = {
        **metrics,
        "turn_count": metrics.get("turn_count", len(turns)),
        "completion_tokens": completion_tokens,
        "truncated": truncated,
        "ask_user_count": ask_user_count,
        "call_api_count": call_api_count,
    }
    episode_result = _episode_result(task, sandbox.export_state(), turns, terminated_by, metrics)
    _reward_t0 = time.perf_counter()
    await _attach_reward_breakdown_async(
        episode_result,
        task,
        reward_clients=reward_clients,
        reward_limiter=cfg.reward_limiter,
    )
    _record_stage(cfg, "reward", _reward_t0)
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


async def _attach_reward_breakdown_async(
    episode_result: EpisodeResult,
    task: CanonicalTask,
    *,
    reward_clients: RewardClients,
    reward_limiter: asyncio.Semaphore | None,
) -> None:
    """Run blocking NLI/adjudicator reward work off the event loop."""

    async def run() -> None:
        await asyncio.to_thread(
            attach_reward_breakdown,
            episode_result,
            task,
            nli_checker=reward_clients.nli_checker,
            adjudicator=reward_clients.adjudicator,
            nli_bundle=reward_clients.nli_bundle,
            config=reward_clients.reward_config,
            v3_config_binding=reward_clients.v3_config_binding,
            expected_v3_config_binding_id=reward_clients.expected_v3_config_binding_id,
        )

    if reward_limiter is None:
        await run()
    else:
        async with reward_limiter:
            await run()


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


async def _create_agent_completion(
    cfg: RolloutConfig,
    *,
    model: Any,
    messages_and_choices: list[Any],
    tools: list[Any],
) -> Any:
    """Call ART/OpenAI agent generation and record additive diagnostics only."""

    # Preserve the pre-existing StageBreakdown semantics: the coarse ``agent``
    # bucket includes local message conversion and any wait on
    # AGENT_MAX_CONCURRENT_REQUESTS.  The new per-call latency/inflight metrics
    # below intentionally wrap only the actual OpenAI/vLLM create() await.
    stage_start = time.perf_counter()
    model_messages = messages_for_model(messages_and_choices)

    async def _call() -> Any:
        client = model.openai_client()
        if cfg.stage_breakdown is not None:
            cfg.stage_breakdown.begin_agent_call()
        start = time.perf_counter()
        try:
            completion = await client.chat.completions.create(
                model=model.get_inference_name(),
                messages=model_messages,
                tools=tools,
                max_completion_tokens=cfg.max_completion_tokens,
                temperature=cfg.temperature,
                top_p=cfg.top_p,
                logprobs=cfg.logprobs,
            )
        except Exception:
            if cfg.stage_breakdown is not None:
                cfg.stage_breakdown.end_agent_call(latency=time.perf_counter() - start)
            raise
        latency = time.perf_counter() - start
        if cfg.stage_breakdown is not None:
            cfg.stage_breakdown.end_agent_call(
                latency=latency,
                prompt_tokens=_prompt_tokens(completion, model_messages),
                completion_tokens=_agent_completion_tokens(completion),
            )
        return completion

    if cfg.agent_request_limiter is None:
        completion = await _call()
    else:
        async with cfg.agent_request_limiter:
            completion = await _call()
    if cfg.stage_breakdown is not None:
        cfg.stage_breakdown.add("agent", time.perf_counter() - stage_start)
    return completion


def _completion_tokens(completion: Any) -> int:
    """Original rollout completion-token metric: provider usage only."""

    value = _usage_int_or_none(completion, "completion_tokens")
    return value if value is not None else 0


def _agent_completion_tokens(completion: Any) -> int:
    """Diagnostic completion-token count with fallbacks for agent-call stats."""

    value = _usage_int_or_none(completion, "completion_tokens")
    if value is not None:
        return value
    choices = getattr(completion, "choices", None)
    if not choices:
        return 0
    choice = choices[0]
    logprobs = getattr(choice, "logprobs", None)
    token_logprobs = getattr(logprobs, "content", None) or getattr(logprobs, "refusal", None) or []
    if token_logprobs:
        return len(token_logprobs)
    return _rough_token_estimate(choice_content(choice))


def _prompt_tokens(completion: Any, messages: list[dict[str, Any]]) -> int:
    value = _usage_int_or_none(completion, "prompt_tokens")
    if value is not None:
        return value
    return _rough_token_estimate(json.dumps(messages, ensure_ascii=False, separators=(",", ":")))


def _usage_int_or_none(completion: Any, key: str) -> int | None:
    usage = getattr(completion, "usage", None)
    if usage is None:
        return None
    value = usage.get(key) if isinstance(usage, dict) else getattr(usage, key, None)
    return int(value) if isinstance(value, int) else None


def _rough_token_estimate(text: str) -> int:
    # Last-resort diagnostic fallback only.  Prefer provider usage; otherwise
    # approximate mixed Chinese/JSON prompts at roughly four chars per token.
    return max(1, (len(text) + 3) // 4) if text else 0


def _choice_finish_reason(choice: Any) -> str | None:
    value = getattr(choice, "finish_reason", None)
    if value is None and isinstance(choice, dict):
        value = choice.get("finish_reason")
    return str(value) if value else None


def _attach_monitoring_payload(art_trajectory: Any, artifacts: RolloutArtifacts) -> None:
    """Attach telemetry-only payloads required by A7 leak monitoring."""

    payload = {
        "_phase6_episode_trajectory": artifacts.episode_result.trajectory,
        "_phase6_task": artifacts.task,
    }
    for name, value in payload.items():
        attached = False
        try:
            setattr(art_trajectory, name, value)
            attached = True
        except Exception:  # pragma: no cover - depends on ART pydantic settings
            try:
                object.__setattr__(art_trajectory, name, value)
                attached = True
            except Exception:  # pragma: no cover - last-resort guard
                attached = False
        if not attached or getattr(art_trajectory, name, None) is not value:
            raise RuntimeError(
                "ART trajectory rejected Phase 6 monitoring payload; "
                "opening-leak guard would be bypassed"
            )


__all__ = [
    "RewardClients",
    "RolloutArtifacts",
    "RolloutConfig",
    "rollout",
    "rollout_spec",
]
