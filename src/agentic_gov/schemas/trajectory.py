"""Trajectory schema with Phase 2 L3 post-hoc tagging support."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from agentic_gov.schemas.sandbox import SandboxError
from agentic_gov.schemas.task import L3Tags, L3TagsMeta


class UserTurn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    turn_index: int
    role: Literal["user"] = "user"
    content: str


class AssistantTurn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    turn_index: int
    role: Literal["assistant"] = "assistant"
    content: str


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


Turn = Annotated[UserTurn | AssistantTurn | ToolTurn, Field(discriminator="role")]


class Trajectory(BaseModel):
    model_config = ConfigDict(extra="forbid")

    trajectory_id: str
    task_id: str
    source: Literal["manual", "sft_gen", "rl_rollout"]
    turns: list[Turn] = Field(default_factory=list)
    l3_tags: L3Tags | None = None
    # Reviewer A B4 / 2026-05-03 (typed in round-3 B1/W1): per-output
    # backend/model/threshold metadata. Pydantic model so downstream schema
    # validators can verify required keys.
    l3_tags_meta: L3TagsMeta | None = None
