"""ART trajectory adapter for Phase 6 GRPO.

This module is deliberately import-safe on CPU/Mac development machines: it
contains no top-level ``art`` / ``torch`` / ``vllm`` imports.  The pure
``ArtTrajectorySpec`` shape is used by tests and by rollout code while the real
``art.Trajectory`` object is materialised only inside ``to_art_trajectory``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Protocol, cast

from agentic_gov.reward.schemas import RewardBreakdown
from agentic_gov.runtime.episode_runner import EpisodeResult
from agentic_gov.runtime.tool_observation import tool_turn_observation_content
from agentic_gov.schemas.task import CanonicalTask
from agentic_gov.schemas.trajectory import ToolTurn, UserTurn

Message = dict[str, Any]
MessageOrChoice = Message | Any


class ChoiceLike(Protocol):
    """Small structural protocol for OpenAI/ART chat completion choices."""

    message: Any


@dataclass(slots=True)
class ArtTrajectorySpec:
    """Dependency-free representation of the data passed to ``art.Trajectory``."""

    messages_and_choices: list[MessageOrChoice]
    reward: float
    metrics: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    tools: list[dict[str, Any]] | None = None

    def messages(self) -> list[Message]:
        """Return ART training messages, converting Choice objects to assistant messages."""

        return messages_from_messages_and_choices(self.messages_and_choices)


def _art_safe_metadata_value(value: Any) -> Any:
    """Coerce nested diagnostics into ART Trajectory.metadata scalar types.

    ART's Trajectory metadata accepts only float/int/str/bool.  Reward-v3 may
    emit nested dict/list evidence (e.g. raw_structured_terminal_action
    fail-closed categories).  Preserve evidence via compact JSON strings.
    """

    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    except (TypeError, ValueError):
        return str(value)


def _art_safe_metadata(raw: dict[str, Any]) -> dict[str, Any]:
    return {key: _art_safe_metadata_value(value) for key, value in raw.items()}


def to_art_trajectory(spec: ArtTrajectorySpec) -> Any:
    """Materialise a real ``art.Trajectory`` from a dependency-free spec.

    ``import art`` is intentionally inside this function so local lint/tests can
    run without the CUDA training environment.
    """

    try:
        import art  # type: ignore[import-not-found]
    except ImportError as exc:  # pragma: no cover - server-only dependency
        raise RuntimeError(
            "to_art_trajectory requires `openpipe-art` in the CUDA training venv."
        ) from exc

    # ``art.Trajectory.metrics`` only accepts numeric values.  Categorical
    # fields (e.g. ``terminated_by``, ``failure_class``) are folded into
    # metadata so they are preserved without breaking pydantic validation.
    raw_metrics = spec.metrics or {}
    numeric_metrics = {k: v for k, v in raw_metrics.items() if isinstance(v, (int, float))}
    non_numeric_metrics = {k: v for k, v in raw_metrics.items() if not isinstance(v, (int, float))}
    metadata = _art_safe_metadata({**non_numeric_metrics, **spec.metadata})

    kwargs: dict[str, Any] = {
        "messages_and_choices": normalize_messages_and_choices_for_art(spec.messages_and_choices),
        "reward": spec.reward,
        "metrics": numeric_metrics,
        "metadata": metadata,
    }
    if spec.tools is not None:
        kwargs["tools"] = spec.tools
    return art.Trajectory(**kwargs)


def build_art_trajectory_spec(
    episode_result: EpisodeResult,
    task: CanonicalTask,
    *,
    messages_and_choices: list[MessageOrChoice],
    tools: list[dict[str, Any]] | None = None,
) -> ArtTrajectorySpec:
    """Map an ``EpisodeResult`` and preserved Choices to an ART trajectory spec.

    Assistant turns must be represented by the original OpenAI ``Choice``
    objects in ``messages_and_choices``.  Reconstructing assistant messages from
    strings would drop rollout logprobs and make ART mask them out.
    """

    if episode_result.reward_breakdown is None:
        raise ValueError("episode_result.reward_breakdown is required before ART adaptation")
    breakdown = _coerce_reward_breakdown(episode_result.reward_breakdown)
    return ArtTrajectorySpec(
        messages_and_choices=normalize_messages_and_choices_for_art(messages_and_choices),
        reward=breakdown.r_total,
        metrics=reward_metrics(breakdown, episode_result),
        metadata={**task_metadata(task, episode_result), **reward_metadata(breakdown)},
        tools=tools,
    )


def reward_metrics(breakdown: RewardBreakdown, episode_result: EpisodeResult) -> dict[str, Any]:
    """Flatten Phase 5 reward fields into ART metrics."""

    metrics: dict[str, Any] = {
        "r_total": breakdown.r_total,
        "r_complete": breakdown.r_complete,
        "r_disclosure": breakdown.r_disclosure,
        "r_escalate": breakdown.r_escalate,
        "p_turns": breakdown.p_turns,
        "p_failed_calls": breakdown.p_failed_calls,
        "hard_violation": breakdown.hard_violation,
        "strict_success": breakdown.success_strict,
        "turn_count": len(episode_result.trajectory.turns),
        "format_failure": breakdown.hard_violation_detail.format_failure,
        "terminated_by": episode_result.terminated_by,
        "failure_class": episode_result.metrics.get("failure_class"),
        "sandbox_error_code": episode_result.metrics.get("sandbox_error_code"),
    }
    for key in ("completion_tokens", "truncated", "ask_user_count", "call_api_count"):
        if key in episode_result.metrics:
            metrics[key] = episode_result.metrics[key]
    for key in (
        "reward_formula_version",
        "reward_v1_shadow_total",
        "reward_v2_total",
        "reward_delta_v2_minus_v1",
    ):
        if key in breakdown.diagnostics:
            metrics[key] = breakdown.diagnostics[key]
    if breakdown.reward_version == "phase6_reward_v3_terminal_gated_outcome":
        for key in (
            "r_state",
            "r_terminal",
            "reward_v2_shadow_total",
            "reward_v3_total",
            "reward_delta_v3_minus_v1",
            "reward_delta_v3_minus_v2",
        ):
            if key in breakdown.diagnostics:
                metrics[key] = breakdown.diagnostics[key]
    return metrics


def reward_metadata(breakdown: RewardBreakdown) -> dict[str, Any]:
    """Return v3 categorical reward evidence for ART metadata."""

    if breakdown.reward_version != "phase6_reward_v3_terminal_gated_outcome":
        return {}
    return {
        key: breakdown.diagnostics[key]
        for key in (
            "reward_formula_version",
            "expected_terminal_action",
            "actual_terminal_action",
            "terminal_validity_reason",
            "terminal_raw_actual_type",
            "raw_actual_terminal_action",
            "raw_structured_terminal_action",
            "terminal_structured_evidence_status",
            "config_sha256",
            "v3_config_binding_id",
        )
        if key in breakdown.diagnostics
    }


def task_metadata(
    task: CanonicalTask, episode_result: EpisodeResult | None = None
) -> dict[str, Any]:
    """Return task metadata used for slicing Phase 6 training metrics."""

    metadata = task.metadata
    out: dict[str, Any] = {
        "task_id": task.task_id,
        "task_type": task.task_type,
        "expected_terminal_action": metadata.expected_terminal_action,
        "pair_id": metadata.pair_id,
        "pair_side": metadata.pair_side,
        "naturalization_of": metadata.naturalization_of,
        "persona_subgroup": metadata.persona_subgroup,
        "flow_variant": metadata.flow_variant,
        "decision_concept_primary": metadata.concept_primary,
        "behavior_concept_primary": metadata.behavior_concept_primary,
    }
    if episode_result is not None:
        out["terminated_by"] = episode_result.terminated_by
    return out


def messages_from_messages_and_choices(items: list[MessageOrChoice]) -> list[Message]:
    """Convert mixed ART messages/choices to plain ART training messages."""

    messages: list[Message] = []
    for item in items:
        if isinstance(item, dict) and "role" in item:
            messages.append(dict(item))
            continue
        messages.append(choice_to_message(item))
    return messages


def messages_for_model(items: list[MessageOrChoice]) -> list[Message]:
    """Convert mixed ART messages/choices to model-native OpenAI chat messages.

    Legacy project trajectories may use the ShareGPT ``observation`` role for
    tool results.  The ART/OpenAI chat boundary must use the model-native
    ``tool`` role so chat templates do not drop tool observations.
    """

    return [
        {**message, "role": "tool"} if message.get("role") == "observation" else message
        for message in messages_from_messages_and_choices(items)
    ]


def normalize_messages_and_choices_for_art(items: list[MessageOrChoice]) -> list[MessageOrChoice]:
    """Use model-native tool roles while preserving Choice objects for ART masking."""

    out: list[MessageOrChoice] = []
    for item in items:
        if isinstance(item, dict) and item.get("role") == "observation":
            out.append({**item, "role": "tool"})
        else:
            out.append(item)
    return out


def choice_to_message(choice: Any) -> Message:
    """Extract an assistant message from an OpenAI Choice-like object."""

    message = _read_attr_or_key(choice, "message")
    if message is None:
        raise TypeError(f"object is neither chat message nor Choice-like: {type(choice)!r}")
    role = _read_attr_or_key(message, "role") or "assistant"
    content = _read_attr_or_key(message, "content")
    if content is None:
        content = ""
    return {"role": str(role), "content": str(content)}


def choice_content(choice: Any) -> str:
    """Return ``choice.message.content`` as text."""

    return cast(str, choice_to_message(choice)["content"])


def user_message(content: str) -> Message:
    return {"role": "user", "content": content}


def observation_message(content: str) -> Message:
    return {"role": "observation", "content": content}


def tool_message(content: str) -> Message:
    return {"role": "tool", "content": content}


def tool_observation_content(turn: ToolTurn) -> str:
    """Return the canonical SFT/tool-turn observation JSON content for a tool turn."""

    return tool_turn_observation_content(turn)


def turn_to_message(turn: UserTurn | ToolTurn) -> Message:
    """Convert a non-assistant project trajectory turn to a masked ART message."""

    if isinstance(turn, UserTurn):
        return user_message(turn.content)
    return tool_message(tool_observation_content(turn))


def _coerce_reward_breakdown(value: Any) -> RewardBreakdown:
    if isinstance(value, RewardBreakdown):
        return value
    if isinstance(value, dict):
        return RewardBreakdown.model_validate(value)
    raise TypeError(f"unsupported reward_breakdown type: {type(value)!r}")


def _read_attr_or_key(obj: Any, key: str) -> Any:
    if isinstance(obj, dict):
        return obj.get(key)
    return getattr(obj, key, None)


__all__ = [
    "ArtTrajectorySpec",
    "build_art_trajectory_spec",
    "choice_content",
    "choice_to_message",
    "messages_for_model",
    "messages_from_messages_and_choices",
    "normalize_messages_and_choices_for_art",
    "observation_message",
    "reward_metadata",
    "reward_metrics",
    "task_metadata",
    "to_art_trajectory",
    "tool_message",
    "tool_observation_content",
    "turn_to_message",
    "user_message",
]
