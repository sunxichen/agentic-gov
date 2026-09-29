"""Canonical tool-observation rendering for runtime and GRPO paths."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from agentic_gov.schemas.sandbox import SandboxResult
from agentic_gov.schemas.trajectory import ToolTurn


def tool_observation_content_from_parts(
    *,
    status: str,
    response: Mapping[str, Any] | None = None,
    error_code: Any | None = None,
    error_detail: Mapping[str, Any] | None = None,
) -> str:
    """Render the SFT-compatible tool observation JSON."""

    payload: dict[str, Any] = {"status": status}
    if status == "ok":
        payload["response"] = dict(response or {})
    else:
        payload["error_code"] = _error_code_value(error_code)
        payload["error_detail"] = dict(error_detail) if error_detail is not None else None
    return json.dumps(payload, ensure_ascii=False)


def tool_turn_observation_content(turn: ToolTurn | Mapping[str, Any]) -> str:
    """Render a project ``ToolTurn`` as compact SFT-compatible observation content."""

    if isinstance(turn, Mapping):
        return tool_observation_content_from_parts(
            status=str(turn.get("status")),
            response=_mapping_or_none(turn.get("response")),
            error_code=turn.get("error_code"),
            error_detail=_mapping_or_none(turn.get("error_detail")),
        )
    return tool_observation_content_from_parts(
        status=turn.status,
        response=turn.response,
        error_code=turn.error_code,
        error_detail=turn.error_detail,
    )


def sandbox_result_observation_content(result: SandboxResult) -> str:
    """Render a sandbox result for agent-visible history without runtime-only fields."""

    return tool_observation_content_from_parts(
        status=result.status,
        response=result.data,
        error_code=result.error_code,
        error_detail=result.error_detail,
    )


def _mapping_or_none(value: Any) -> Mapping[str, Any] | None:
    return value if isinstance(value, Mapping) else None


def _error_code_value(value: Any) -> str | None:
    if value is None:
        return None
    enum_value = getattr(value, "value", None)
    return str(enum_value if enum_value is not None else value)


__all__ = [
    "sandbox_result_observation_content",
    "tool_observation_content_from_parts",
    "tool_turn_observation_content",
]
