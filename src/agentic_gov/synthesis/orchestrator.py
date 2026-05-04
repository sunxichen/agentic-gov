"""U13 trajectory synthesis: per-task loop + batch orchestrator.

Implements phase2-pipeline-architecture.md §5.1 (synthesize_trajectory),
§5.4 (concurrency / asyncio + semaphore), §5.5 (failure handling +
checkpoint).

Frozen contracts:
  - C1   — User prompt loads same triggers as RPCR (renderer side).
  - C4   — Agent prompt renders ``policy_params`` (renderer side).
  - M-1  — Adversarial branch reads ``task.metadata.adversarial_flag``
           (renderer side).
  - sandbox policy match — ``policy_id`` / ``policy_version`` checked
           against the bundle BEFORE any teacher call (this file).
  - L0 parser — assistant emission must parse to <think>/<action>; on
           failure the whole task is re-tried up to ``parse_max_retries``
           times, then dropped (this file, ``synthesize_trajectory``).
"""

from __future__ import annotations

import asyncio
import datetime as _dt
import json
import os
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agentic_gov.sandbox.engine import Sandbox
from agentic_gov.schemas.api_spec import ApiSpec
from agentic_gov.schemas.policy import PolicyCard
from agentic_gov.schemas.sandbox import SandboxResult
from agentic_gov.schemas.task import CanonicalTask
from agentic_gov.schemas.trajectory import (
    AssistantTurn,
    SynthesisMetadata,
    ToolTurn,
    Trajectory,
    Turn,
    UserTurn,
)
from agentic_gov.synthesis.errors import (
    ParseError,
    PolicyMismatchError,
    TeacherClientError,
)
from agentic_gov.synthesis.llm_client import (
    AbstractTeacher,
    TeacherCall,
    call_with_retry,
)
from agentic_gov.synthesis.parser import parse_think_action
from agentic_gov.synthesis.prompt_renderer import (
    AGENT_TEMPLATE_VERSION,
    USER_TEMPLATE_VERSION,
    render_agent_prompt,
    render_user_prompt,
)

DEFAULT_MAX_TURNS = 30
DEFAULT_PARSE_RETRIES = 2
DEFAULT_CHECKPOINT_EVERY = 500


@dataclass(frozen=True)
class SynthesisConfig:
    max_turns: int = DEFAULT_MAX_TURNS
    parse_max_retries: int = DEFAULT_PARSE_RETRIES
    api_max_retries: int = 3
    checkpoint_every: int = DEFAULT_CHECKPOINT_EVERY
    concurrency: int = 8
    agent_template_version: str = AGENT_TEMPLATE_VERSION
    user_template_version: str = USER_TEMPLATE_VERSION
    agent_system_prompt: str = (
        "你是一位政务办事助手。严格按照 prompt 中的 <think>/<action> 格式输出。"
    )
    user_system_prompt: str = (
        "你在扮演真实办事群众。直接输出一句话，不要解释、不要标记。"
    )
    sandbox_version: str | None = None


@dataclass
class SandboxBuildResult:
    sandbox: Sandbox
    api_specs: dict[str, ApiSpec]
    policy_card: PolicyCard


@dataclass
class SynthesisOutcome:
    """Result envelope for one task synthesis attempt."""

    task_id: str
    status: str  # "ok" | "overlong" | "parse_failed" | "api_failed" | "policy_mismatch"
    trajectory: Trajectory | None = None
    error: str | None = None
    parse_retry_count: int = 0
    api_retry_count: int = 0


# ---------------------------------------------------------------- helpers


def _validate_policy_match(
    task: CanonicalTask,
    policy_card: PolicyCard,
) -> None:
    if (
        task.policy_id != policy_card.policy_id
        or task.policy_version != policy_card.policy_version
    ):
        raise PolicyMismatchError(
            f"task {task.task_id}: policy mismatch — "
            f"task=({task.policy_id!r},{task.policy_version!r}) "
            f"vs sandbox bundle=({policy_card.policy_id!r},{policy_card.policy_version!r})"
        )


def _now_iso() -> str:
    return _dt.datetime.now(tz=_dt.UTC).isoformat()


def _opening_user_turn(task: CanonicalTask) -> UserTurn:
    return UserTurn(turn_index=0, content=task.opening_message)


def _make_trajectory_id(task_id: str) -> str:
    return f"traj_{task_id}"


def _tool_turn_from_result(
    *,
    turn_index: int,
    tool_name: str,
    args: dict[str, Any],
    result: SandboxResult,
) -> ToolTurn:
    return ToolTurn(
        turn_index=turn_index,
        tool_name=tool_name,
        request_args=args,
        status=result.status,
        response=result.data,
        error_code=result.error_code,
        error_detail=result.error_detail,
    )


def _serialize_tool_response(turn: ToolTurn) -> str:
    payload: dict[str, Any] = {"status": turn.status}
    if turn.response is not None:
        payload["response"] = turn.response
    if turn.error_code is not None:
        payload["error_code"] = str(turn.error_code)
    if turn.error_detail is not None:
        payload["error_detail"] = turn.error_detail
    return json.dumps(payload, ensure_ascii=False)


# ---------------------------------------------------------------- core


def _run_one_attempt(
    *,
    task: CanonicalTask,
    sandbox: Sandbox,
    api_specs: dict[str, ApiSpec],
    agent_teacher: AbstractTeacher,
    user_teacher: AbstractTeacher,
    config: SynthesisConfig,
) -> tuple[Trajectory, str, int]:
    """One synthesis attempt. Returns (trajectory, status, api_retry_count_total).

    Status: "ok" | "overlong". Raises ParseError or TeacherClientError on
    fatal in-attempt failures (the outer loop decides retry).
    """

    turns: list[Turn] = [_opening_user_turn(task)]
    api_retries_total = 0
    status = "ok"

    for _ in range(config.max_turns):
        # Agent turn
        agent_prompt = render_agent_prompt(
            task=task,
            api_specs=api_specs,
            turns=turns,
            template_version=config.agent_template_version,
        )
        response, api_retries = call_with_retry(
            agent_teacher,
            TeacherCall(
                role="agent",
                prompt=agent_prompt,
                system_prompt=config.agent_system_prompt,
            ),
            max_retries=config.api_max_retries,
        )
        api_retries_total += api_retries

        think_text, action = parse_think_action(response.text)
        assistant_turn = AssistantTurn(
            turn_index=len(turns),
            content=response.text,
            think=think_text,
            action=action,
        )
        turns.append(assistant_turn)

        if action.action_type in {"Finish", "Escalate", "FinishWithRefusal"}:
            break

        if action.action_type == "Call_API":
            tool_name = action.tool_name or ""
            tool_args = action.tool_args or {}
            sandbox_result = sandbox.execute(tool_name, tool_args)
            tool_turn = _tool_turn_from_result(
                turn_index=len(turns),
                tool_name=tool_name,
                args=tool_args,
                result=sandbox_result,
            )
            turns.append(tool_turn)
            continue

        if action.action_type == "Ask_User":
            user_prompt = render_user_prompt(
                task=task,
                turns=turns,
                template_version=config.user_template_version,
            )
            user_resp, user_api_retries = call_with_retry(
                user_teacher,
                TeacherCall(
                    role="user",
                    prompt=user_prompt,
                    system_prompt=config.user_system_prompt,
                ),
                max_retries=config.api_max_retries,
            )
            api_retries_total += user_api_retries
            turns.append(
                UserTurn(turn_index=len(turns), content=user_resp.text.strip())
            )
            continue

        # Unreachable: parse_think_action enforces the action_type enum.
        raise ParseError(f"unhandled action_type: {action.action_type!r}")
    else:
        # Loop exited via max_turns without hitting a terminal action.
        status = "overlong"

    actual_final_state = sandbox.export_state()
    trajectory = Trajectory(
        trajectory_id=_make_trajectory_id(task.task_id),
        task_id=task.task_id,
        source="sft_gen",
        turns=turns,
        actual_final_state=actual_final_state,
        synthesis_metadata=SynthesisMetadata(
            teacher_agent_model=agent_teacher.model_id,
            teacher_user_model=user_teacher.model_id,
            teacher_agent_prompt_version=config.agent_template_version,
            teacher_user_prompt_version=config.user_template_version,
            synthesis_timestamp=_now_iso(),
            sandbox_version=config.sandbox_version,
            status=status,
            parse_retry_count=0,
            api_retry_count=api_retries_total,
            turn_count=len(turns),
        ),
    )
    return trajectory, status, api_retries_total


def synthesize_trajectory(
    *,
    task: CanonicalTask,
    sandbox_builder: Callable[[], SandboxBuildResult],
    agent_teacher: AbstractTeacher,
    user_teacher: AbstractTeacher,
    config: SynthesisConfig | None = None,
) -> SynthesisOutcome:
    """Single-task synthesis with parse-retry budget (E §5.1 / §5.5).

    ``sandbox_builder`` is invoked once per attempt — parse-retry MUST
    rebuild the sandbox because tool calls between turn 0 and the failed
    parse will have mutated state.
    """

    cfg = config or SynthesisConfig()
    parse_retries = 0
    last_error: str | None = None
    api_retries_total = 0
    for attempt in range(cfg.parse_max_retries + 1):
        build = sandbox_builder()
        # Sandbox policy match — programming bug if it fails (E §5.5).
        _validate_policy_match(task, build.policy_card)
        if (
            build.sandbox.policy_card.policy_id != build.policy_card.policy_id
            or build.sandbox.policy_card.policy_version != build.policy_card.policy_version
        ):
            raise PolicyMismatchError(
                f"sandbox policy_card differs from bundle for task {task.task_id}"
            )

        try:
            trajectory, status, api_retries = _run_one_attempt(
                task=task,
                sandbox=build.sandbox,
                api_specs=build.api_specs,
                agent_teacher=agent_teacher,
                user_teacher=user_teacher,
                config=cfg,
            )
            api_retries_total += api_retries
            if trajectory.synthesis_metadata is not None:
                trajectory.synthesis_metadata.parse_retry_count = parse_retries
                trajectory.synthesis_metadata.api_retry_count = api_retries_total
            return SynthesisOutcome(
                task_id=task.task_id,
                status=status,
                trajectory=trajectory,
                parse_retry_count=parse_retries,
                api_retry_count=api_retries_total,
            )
        except ParseError as exc:
            parse_retries = attempt + 1
            last_error = f"parse_error: {exc}"
            if attempt >= cfg.parse_max_retries:
                break
            continue
        except TeacherClientError as exc:
            return SynthesisOutcome(
                task_id=task.task_id,
                status="api_failed",
                trajectory=None,
                error=f"teacher_client_error[{exc.category}]: {exc}",
                parse_retry_count=parse_retries,
                api_retry_count=api_retries_total,
            )

    return SynthesisOutcome(
        task_id=task.task_id,
        status="parse_failed",
        trajectory=None,
        error=last_error,
        parse_retry_count=parse_retries,
        api_retry_count=api_retries_total,
    )


# ---------------------------------------------------------------- batch


def _load_checkpoint(checkpoint_path: Path) -> set[str]:
    if not checkpoint_path.exists():
        return set()
    done: set[str] = set()
    with checkpoint_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            tid = rec.get("task_id")
            if isinstance(tid, str):
                done.add(tid)
    return done


def _append_checkpoint(checkpoint_path: Path, outcome: SynthesisOutcome) -> None:
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    rec = {
        "task_id": outcome.task_id,
        "status": outcome.status,
        "ts": _now_iso(),
    }
    if outcome.error is not None:
        rec["error"] = outcome.error
    with checkpoint_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


SandboxBuilder = Callable[[CanonicalTask], SandboxBuildResult]


async def synthesize_batch(
    *,
    tasks: Iterable[CanonicalTask],
    sandbox_builder: SandboxBuilder,
    agent_teacher: AbstractTeacher,
    user_teacher: AbstractTeacher,
    config: SynthesisConfig | None = None,
    checkpoint_path: str | os.PathLike[str] | None = None,
) -> list[SynthesisOutcome]:
    """Async batch orchestrator with semaphore + checkpoint dedup.

    ``sandbox_builder(task)`` must return :class:`SandboxBuildResult`
    (one fresh Sandbox per task — sandboxes are not reusable across runs
    because they accumulate state).
    """

    cfg = config or SynthesisConfig()
    cp_path = Path(checkpoint_path) if checkpoint_path is not None else None
    already_done: set[str] = _load_checkpoint(cp_path) if cp_path else set()

    sem = asyncio.Semaphore(cfg.concurrency)
    outcomes: list[SynthesisOutcome] = []
    pending = [t for t in tasks if t.task_id not in already_done]

    async def _run_one(task: CanonicalTask) -> SynthesisOutcome:
        async with sem:
            def _do() -> SynthesisOutcome:
                return synthesize_trajectory(
                    task=task,
                    sandbox_builder=lambda: sandbox_builder(task),
                    agent_teacher=agent_teacher,
                    user_teacher=user_teacher,
                    config=cfg,
                )
            return await asyncio.to_thread(_do)

    coros = [_run_one(t) for t in pending]
    for fut in asyncio.as_completed(coros):
        outcome = await fut
        outcomes.append(outcome)
        if cp_path is not None:
            _append_checkpoint(cp_path, outcome)
    return outcomes


# Re-export for downstream callers that want to share the sleep_fn knob.
__all__ = [
    "DEFAULT_MAX_TURNS",
    "SandboxBuildResult",
    "SynthesisConfig",
    "SynthesisOutcome",
    "synthesize_batch",
    "synthesize_trajectory",
]
