"""B9 — reusable multi-turn episode runner.

The runner is intentionally thin: it wires Agent / Sandbox / Simulator
backends, records a Phase-2-shaped trajectory, and leaves reward computation
to the verifier stack.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from agentic_gov.schemas.sandbox import DbSnapshot, SandboxResult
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


class AgentBackend(Protocol):
    """Generate the next assistant turn."""

    async def generate(
        self,
        messages: list[dict[str, str]],
        tools: list[dict[str, Any]],
    ) -> AssistantTurn:
        ...


class SimulatorBackend(Protocol):
    """Generate or replay the next user turn."""

    async def respond(self, task: CanonicalTask, history: list[dict[str, str]]) -> str:
        ...


class SandboxBackend(Protocol):
    """Execute tool calls and expose sandbox state."""

    def execute(self, tool_name: str, args: dict[str, Any]) -> SandboxResult:
        ...

    def export_state(self) -> DbSnapshot:
        ...


@dataclass(slots=True)
class EpisodeResult:
    trajectory: Trajectory
    actual_final_state: DbSnapshot
    terminated_by: TerminatedBy
    metrics: dict[str, Any] = field(default_factory=dict)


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


class MultiTurnEpisodeRunner:
    def __init__(
        self,
        agent: AgentBackend,
        sandbox: SandboxBackend,
        simulator: SimulatorBackend,
        *,
        tools: list[dict[str, Any]] | None = None,
        max_turns: int = 15,
    ) -> None:
        self.agent = agent
        self.sandbox = sandbox
        self.simulator = simulator
        self.tools = list(tools or [])
        self.max_turns = max_turns

    async def run(self, task: CanonicalTask) -> EpisodeResult:
        history: list[dict[str, str]] = []
        turns: list[UserTurn | AssistantTurn | ToolTurn] = []
        turn_index = 0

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
                return self._finish(
                    task,
                    turns,
                    "hard_violation",
                    {"hard_violation_flag": True, "error": str(exc)},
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
                    {"hard_violation_flag": True, "error": "assistant action missing"},
                )

            if (
                action.action_type == "Finish"
                or action.action_type == "Escalate"
                or action.action_type == "FinishWithRefusal"
            ):
                return self._finish(task, turns, action.action_type, {"turn_count": len(turns)})

            if action.action_type == "Call_API":
                result = self.sandbox.execute(action.tool_name or "", action.tool_args or {})
                tool_turn = ToolTurn(
                    turn_index=turn_index,
                    tool_name=action.tool_name or "",
                    request_args=action.tool_args or {},
                    status=result.status,
                    response=result.data,
                    error_code=result.error_code,
                    error_detail=result.error_detail,
                )
                turns.append(tool_turn)
                history.append({"role": "observation", "content": result.model_dump_json()})
                turn_index += 1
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
