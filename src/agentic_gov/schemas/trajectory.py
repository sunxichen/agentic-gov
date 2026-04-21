"""Trajectory schema — Phase 1 only ever produces ToolTurns.

Phase 3/6 will extend the Turn union with UserTurn / AssistantTurn. The
schema is already shaped so those additions are non-breaking.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from agentic_gov.schemas.sandbox import SandboxError


class ToolTurn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    turn_index: int
    role: Literal["tool"] = "tool"
    tool_name: str
    request_args: dict[str, Any]
    status: Literal["ok", "error"]
    response: dict[str, Any] | None = None
    error_code: SandboxError | None = None
    error_detail: dict[str, Any] | None = None


class Trajectory(BaseModel):
    model_config = ConfigDict(extra="forbid")

    trajectory_id: str
    task_id: str
    source: Literal["manual", "sft_gen", "rl_rollout"]
    turns: list[ToolTurn] = Field(default_factory=list)
