"""Trajectory schema with Phase 2 L3 post-hoc tagging support."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from agentic_gov.schemas.sandbox import DbSnapshot, SandboxError
from agentic_gov.schemas.task import L3Tags, L3TagsMeta


class UserTurn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    turn_index: int
    role: Literal["user"] = "user"
    content: str


class AssistantAction(BaseModel):
    """Parsed `<action>` element of an assistant turn (U13 / L0 contract).

    Body semantics by action_type (post-2026-05-04 schema, see B1 fix):
      - Ask_User / Finish / Escalate / FinishWithRefusal: ``body`` is the
        natural-language text shown to the user (no nested tags).
      - Call_API: ``tool_args`` is the parsed JSON from a required
        ``<args>`` body block; ``body`` carries the optional ``<message>``
        block (a user-visible status update such as "正在为您验证身份").
    """

    model_config = ConfigDict(extra="forbid")

    action_type: Literal[
        "Ask_User",
        "Call_API",
        "Finish",
        "Escalate",
        "FinishWithRefusal",
    ]
    body: str = ""
    tool_name: str | None = None
    tool_args: dict[str, Any] | None = None


class AssistantTurn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    turn_index: int
    role: Literal["assistant"] = "assistant"
    content: str
    analysis: str | None = None
    action: AssistantAction | None = None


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


class SynthesisMetadata(BaseModel):
    """U13 synthesis provenance / version snapshot per E §11.2.

    PR-6.2.5: expanded with current-turn repair / retry / semantic-guard
    counters and ``semantic_failed`` outcome status.  Failed trajectories
    (``parse_failed``, ``semantic_failed``) are not persisted in
    SynthesisMetadata — the counters are still tracked in SynthesisOutcome
    for batch-level reporting and diagnosis.
    """

    model_config = ConfigDict(extra="forbid")

    teacher_agent_model: str
    teacher_user_model: str
    teacher_agent_prompt_version: str
    teacher_user_prompt_version: str
    synthesis_timestamp: str
    synthesis_config_hash: str | None = None
    sampling_plan_hash: str | None = None
    checkpoint_key: str | None = None
    sandbox_version: str | None = None
    status: Literal["ok", "overlong", "parse_failed", "semantic_failed"] = "ok"
    parse_retry_count: int = 0
    api_retry_count: int = 0
    turn_count: int = 0
    # PR-6.2.5: current-turn repair / retry / semantic-guard counters.
    turn_repair_attempt_count: int = 0
    turn_repair_success_count: int = 0
    turn_retry_count: int = 0
    semantic_retry_count: int = 0
    full_task_retry_count: int = 0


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
    # U13: terminal sandbox snapshot + synthesis provenance.
    actual_final_state: DbSnapshot | None = None
    synthesis_metadata: SynthesisMetadata | None = None
    # Phase 5: optional serialized RewardBreakdown.  Kept as a plain JSON
    # object here to avoid a schema-level import cycle; the typed contract lives
    # in agentic_gov.reward.schemas.RewardBreakdown.
    reward_breakdown: dict[str, Any] | None = None
