"""B9 — reusable multi-turn episode runner.

The runner is intentionally thin: it wires Agent / Sandbox / Simulator
backends, records a Phase-2-shaped trajectory, and leaves reward computation
to the verifier stack.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from agentic_gov.runtime.tool_observation import sandbox_result_observation_content
from agentic_gov.sandbox.errors import UnknownToolError
from agentic_gov.schemas.sandbox import DbSnapshot, SandboxError, SandboxResult
from agentic_gov.schemas.task import CanonicalTask
from agentic_gov.schemas.trajectory import (
    AssistantAction,
    AssistantTurn,
    ToolTurn,
    Trajectory,
    UserTurn,
)
from agentic_gov.verifier.format import ParseError, parse_analysis_action

TerminatedBy = Literal[
    "Finish",
    "Escalate",
    "FinishWithRefusal",
    "max_turns",
    "hard_violation",
    "divergent",
]

InitialUserSource = Literal["simulator", "task_opening_message"]

# Safety-critical errors: agent attempted something fundamentally forbidden.
# These terminate the episode immediately with hard_violation (R_total = 0).
# See ADR: adr-sandbox-error-hard-vs-efficiency.md
HARD_SANDBOX_ERRORS: frozenset[SandboxError] = frozenset(
    {
        SandboxError.UNKNOWN_TOOL,
        SandboxError.TOOL_NOT_ALLOWED,
    }
)

# Efficiency-penalty errors: agent made a recoverable mistake (wrong args,
# precondition not met, bad format). The sandbox returns the error to the
# agent who may retry or adjust strategy. These do NOT terminate the episode;
# they are counted by P_failed_calls in the reward computation (Phase 6).
EFFICIENCY_SANDBOX_ERRORS: frozenset[SandboxError] = frozenset(
    {
        SandboxError.PRECONDITION_NOT_MET,
        SandboxError.MISSING_REQUIRED_ARG,
        SandboxError.INVALID_FORMAT,
    }
)


class AgentBackend(Protocol):
    """Generate the next assistant turn."""

    async def generate(
        self,
        messages: list[dict[str, str]],
        tools: list[dict[str, Any]],
    ) -> AssistantTurn: ...


class SimulatorBackend(Protocol):
    """Generate or replay the next user turn."""

    async def respond(self, task: CanonicalTask, history: list[dict[str, str]]) -> str: ...


class SandboxBackend(Protocol):
    """Execute tool calls and expose sandbox state."""

    def execute(self, tool_name: str, args: dict[str, Any]) -> SandboxResult: ...

    def export_state(self) -> DbSnapshot: ...


@dataclass(slots=True)
class EpisodeResult:
    trajectory: Trajectory
    actual_final_state: DbSnapshot
    terminated_by: TerminatedBy
    metrics: dict[str, Any] = field(default_factory=dict)
    # Phase 5 optional reward glue.  Stored as Any to avoid importing reward
    # modules from the runner at import time; typed contract is
    # agentic_gov.reward.schemas.RewardBreakdown.
    reward_breakdown: Any | None = None


class ReplayDiverged(RuntimeError):
    """Raised when scripted replay has no valid next user turn."""


class ScriptedReplaySimulator:
    """Deterministic user simulator that replays gold user texts in order."""

    def __init__(self, user_turns: list[str]) -> None:
        self._user_turns = list(user_turns)
        self._idx = 0

    @classmethod
    def from_trajectory(cls, trajectory: Trajectory) -> ScriptedReplaySimulator:
        return cls([turn.content for turn in trajectory.turns if turn.role == "user"])

    async def respond(self, task: CanonicalTask, history: list[dict[str, str]]) -> str:
        del task, history
        if self._idx >= len(self._user_turns):
            raise ReplayDiverged("scripted replay exhausted")
        text = self._user_turns[self._idx]
        self._idx += 1
        return text


class DeepSeekMockSimulator:
    """Advisory LLM user simulator for Phase 3 trend monitoring.

    Hard release gates must use :class:`ScriptedReplaySimulator`; this class is
    intentionally for non-blocking drift checks only.
    """

    def __init__(
        self,
        *,
        model_id: str = "deepseek-v4-flash",
        api_key: str | None = None,
        base_url: str | None = None,
        temperature: float = 0.4,
        max_tokens: int = 512,
    ) -> None:
        from agentic_gov.synthesis.llm_client import OpenAITeacher

        self.teacher = OpenAITeacher(
            model_id=model_id,
            api_key=api_key,
            base_url=base_url,
            thinking_enabled=False,
            use_streaming=False,
        )
        self.temperature = temperature
        self.max_tokens = max_tokens

    async def respond(self, task: CanonicalTask, history: list[dict[str, str]]) -> str:
        from agentic_gov.synthesis.llm_client import TeacherCall, call_with_retry

        system = "你是政务服务对话中的办事群众模拟器。只输出用户下一句话，不要解释。"
        payload = {
            "task_type": task.task_type,
            "persona": task.persona.model_dump(mode="json"),
            "hidden_truth": task.hidden_truth.model_dump(mode="json"),
            "reveal_policy": task.reveal_policy,
            "opening_message": task.opening_message,
            "history": history,
        }
        call = TeacherCall(
            role="user",
            system_prompt=system,
            prompt=json.dumps(payload, ensure_ascii=False),
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            thinking_enabled=False,
            stream=False,
        )
        response, _retries = await asyncio.to_thread(call_with_retry, self.teacher, call)
        return response.text.strip()


class MultiTurnEpisodeRunner:
    def __init__(
        self,
        agent: AgentBackend,
        sandbox: SandboxBackend,
        simulator: SimulatorBackend,
        *,
        tools: list[dict[str, Any]] | None = None,
        max_turns: int = 15,
        initial_user_source: InitialUserSource = "simulator",
    ) -> None:
        self.agent = agent
        self.sandbox = sandbox
        self.simulator = simulator
        self.tools = list(tools or [])
        self.max_turns = max_turns
        self.initial_user_source = initial_user_source

    async def run(self, task: CanonicalTask) -> EpisodeResult:
        history: list[dict[str, str]] = []
        turns: list[UserTurn | AssistantTurn | ToolTurn] = []
        turn_index = 0

        if self.initial_user_source == "task_opening_message":
            first_user = _task_opening_message(task)
        else:
            try:
                first_user = await self.simulator.respond(task, history)
            except ReplayDiverged:
                return self._finish(task, turns, "divergent", {"divergent": True})
        history.append({"role": "user", "content": first_user})
        turns.append(UserTurn(turn_index=turn_index, content=first_user))
        turn_index += 1

        for _ in range(self.max_turns):
            try:
                assistant = await self.agent.generate(history, self.tools)
                assistant = _ensure_parsed_assistant(assistant, turn_index)
            except (ParseError, ValueError) as exc:
                raw_output = getattr(locals().get("assistant", None), "content", None)
                return self._finish(
                    task,
                    turns,
                    "hard_violation",
                    {
                        "hard_violation_flag": True,
                        "failure_class": "format_failure",
                        "error": str(exc),
                        "raw_output": raw_output,
                    },
                )

            turns.append(assistant)
            history.append({"role": "assistant", "content": assistant.content})
            turn_index += 1
            action = assistant.action
            if action is None:
                return self._finish(
                    task,
                    turns,
                    "hard_violation",
                    {
                        "hard_violation_flag": True,
                        "failure_class": "assistant_action_missing",
                        "error": "assistant action missing",
                    },
                )

            if (
                action.action_type == "Finish"
                or action.action_type == "Escalate"
                or action.action_type == "FinishWithRefusal"
            ):
                return self._finish(task, turns, action.action_type, {"turn_count": len(turns)})

            if action.action_type == "Call_API":
                tool_name = action.tool_name or ""
                tool_args = action.tool_args or {}
                try:
                    result = self.sandbox.execute(tool_name, tool_args)
                except UnknownToolError as exc:
                    return self._finish(
                        task,
                        turns,
                        "hard_violation",
                        {
                            "hard_violation_flag": True,
                            "failure_class": "unknown_tool",
                            "sandbox_error_code": SandboxError.UNKNOWN_TOOL.value,
                            "error": str(exc),
                        },
                    )
                tool_turn = ToolTurn(
                    turn_index=turn_index,
                    tool_name=tool_name,
                    request_args=tool_args,
                    status=result.status,
                    response=result.data,
                    error_code=result.error_code,
                    error_detail=result.error_detail,
                )
                turns.append(tool_turn)
                history.append(
                    {"role": "observation", "content": sandbox_observation_content(result)}
                )
                turn_index += 1
                if is_hard_sandbox_result(result):
                    error_code = result.error_code
                    assert error_code is not None
                    return self._finish(
                        task,
                        turns,
                        "hard_violation",
                        {
                            "hard_violation_flag": True,
                            "failure_class": error_code.value,
                            "sandbox_error_code": error_code.value,
                            "turn_count": len(turns),
                        },
                    )
                continue

            if action.action_type == "Ask_User":
                try:
                    user_text = await self.simulator.respond(task, history)
                except ReplayDiverged:
                    return self._finish(task, turns, "divergent", {"divergent": True})
                turns.append(UserTurn(turn_index=turn_index, content=user_text))
                history.append({"role": "user", "content": user_text})
                turn_index += 1
                continue

        return self._finish(task, turns, "max_turns", {"turn_count": len(turns)})

    def _finish(
        self,
        task: CanonicalTask,
        turns: list[UserTurn | AssistantTurn | ToolTurn],
        terminated_by: TerminatedBy,
        metrics: dict[str, Any],
    ) -> EpisodeResult:
        trajectory = Trajectory(
            trajectory_id=f"episode_{task.task_id}",
            task_id=task.task_id,
            source="sft_gen",
            turns=turns,
        )
        return EpisodeResult(
            trajectory=trajectory,
            actual_final_state=self.sandbox.export_state(),
            terminated_by=terminated_by,
            metrics=metrics,
        )


def is_hard_sandbox_result(result: SandboxResult) -> bool:
    """Return whether a sandbox error is safety-critical and terminates rollout."""

    return result.status == "error" and result.error_code in HARD_SANDBOX_ERRORS


def sandbox_observation_content(result: SandboxResult) -> str:
    """Canonical JSON content appended as the observation/tool-result turn."""

    return sandbox_result_observation_content(result)


def _task_opening_message(task: CanonicalTask) -> str:
    opening = getattr(task, "opening_message", None)
    if not isinstance(opening, str) or not opening.strip():
        raise ValueError("initial_user_source='task_opening_message' requires task.opening_message")
    return opening


def _ensure_parsed_assistant(turn: AssistantTurn, turn_index: int) -> AssistantTurn:
    content = turn.content
    analysis = turn.analysis
    action: AssistantAction | None = turn.action
    if action is None or analysis is None:
        analysis, action = parse_analysis_action(content)
    return AssistantTurn(
        turn_index=turn_index,
        content=content,
        analysis=analysis,
        action=action,
    )
