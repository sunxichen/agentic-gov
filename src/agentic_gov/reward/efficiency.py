"""Efficiency penalties: P_turns and P_failed_calls."""

from __future__ import annotations

from agentic_gov.runtime.episode_runner import EFFICIENCY_SANDBOX_ERRORS, EpisodeResult
from agentic_gov.schemas.task import CanonicalTask

from .schemas import EfficiencyRewardResult, RewardConfig


def _clamp01(value: float) -> float:
    return min(1.0, max(0.0, value))


def _target_turns(task: CanonicalTask, config: RewardConfig) -> int:
    configured = config.target_turns_by_task_type.get(task.task_type, config.default_target_turns)
    return max(1, int(configured))


def compute_efficiency(
    episode_result: EpisodeResult,
    task: CanonicalTask,
    config: RewardConfig,
) -> EfficiencyRewardResult:
    actual_turns = len(episode_result.trajectory.turns)
    target_turns = _target_turns(task, config)
    p_turns = _clamp01(max(0, actual_turns - target_turns) / target_turns)

    tool_call_count = 0
    failed_call_count = 0
    failed_error_codes: list[str] = []
    for turn in episode_result.trajectory.turns:
        if turn.role != "tool":
            continue
        tool_call_count += 1
        if turn.status != "error" or turn.error_code not in EFFICIENCY_SANDBOX_ERRORS:
            continue
        failed_call_count += 1
        failed_error_codes.append(turn.error_code.value)
    p_failed_calls = 0.0 if tool_call_count == 0 else failed_call_count / tool_call_count
    return EfficiencyRewardResult(
        p_turns=p_turns,
        actual_turns=actual_turns,
        target_turns=target_turns,
        p_failed_calls=p_failed_calls,
        failed_call_count=failed_call_count,
        tool_call_count=tool_call_count,
        failed_error_codes=failed_error_codes,
    )
