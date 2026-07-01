"""Phase 5 reward data contracts.

The reward package maps one runtime EpisodeResult into a structured reward
breakdown.  The schema is intentionally domain-agnostic: domain-specific
meaning stays in CanonicalTask.compare_spec / mandatory_disclosures and the
sandbox state.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

DEFAULT_TARGET_TURNS_BY_TASK_TYPE: dict[str, int] = {
    # Frozen from successful Phase 3 scripted-replay medians (checkpoint-720):
    # account_balance_query=8, withdrawal_for_rent=10,
    # withdrawal_for_purchase=13, loan_repayment_query=16.  These defaults are
    # config-overridable for Phase 6 experiments but provide a deterministic
    # Phase 5 denominator without reading simulator-side signals.
    "account_balance_query": 8,
    "withdrawal_for_rent": 10,
    "withdrawal_for_purchase": 13,
    "loan_repayment_query": 16,
}


class RewardConfig(BaseModel):
    """Reward weights and pinned verifier/runtime knobs."""

    model_config = ConfigDict(extra="forbid")

    reward_formula_version: Literal[
        "phase5_reward_v1",
        "phase6_reward_v2_quality_ceiling_1",
    ] = "phase5_reward_v1"

    weight_complete: float = 0.50
    weight_disclosure: float = 0.25
    weight_escalate: float = 0.05
    weight_turns: float = -0.10
    weight_failed_calls: float = -0.10

    target_turns_by_task_type: dict[str, int] = Field(
        default_factory=lambda: dict(DEFAULT_TARGET_TURNS_BY_TASK_TYPE)
    )
    default_target_turns: int = 10

    nli_stage: Literal["frozen"] = "frozen"
    nli_threshold_version: str = "frozen_v2"
    nli_runtime_hypothesis_version: str = "runtime_paraphrase_v2_stage_a_hybrid"
    nli_bundle_sha256: str | None = None

    adjudicator_model: str = "deepseek-v4-flash"
    adjudicator_temperature: float = 0.0
    adjudicator_enable_thinking: bool = False
    adjudicator_response_format: str = "json_object"
    adjudicator_prompt_version: str = "adjudicator_prompt_v1"
    premise_strategy: str = "per_assistant_message_max"


class CompleteRewardResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    score: float
    terminal: str | None = None
    compare_spec: dict[str, str] = Field(default_factory=dict)
    mismatch_field_paths: list[str] = Field(default_factory=list)
    fail_reason_codes: list[str] = Field(default_factory=list)


class DisclosureConceptResult(BaseModel):
    model_config = ConfigDict(extra="allow")

    concept: str | None = None
    hypothesis_id: str
    category: Literal["P", "N1"]
    score: float = 0.0
    threshold: float = 0.0
    hit: bool = False
    source: str | None = None
    reason_code: str | None = None
    runtime_hypothesis_text: str | None = None


class DisclosureRewardResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    score: float
    hits: int
    total: int
    p_hit_ids: list[str] = Field(default_factory=list)
    p_miss_ids: list[str] = Field(default_factory=list)
    n1_hit_ids: list[str] = Field(default_factory=list)
    fail_reason_codes: list[str] = Field(default_factory=list)
    concepts: list[DisclosureConceptResult] = Field(default_factory=list)
    stage: str = "frozen"
    threshold_version: str = "frozen_v2"
    runtime_hypothesis_version: str = "runtime_paraphrase_v2_stage_a_hybrid"


class EscalateRewardResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    score: float
    active: bool
    expected_terminal_action: str | None = None
    actual_terminal_action: str | None = None


class EfficiencyRewardResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    p_turns: float
    actual_turns: int
    target_turns: int
    p_failed_calls: float
    failed_call_count: int
    tool_call_count: int
    failed_error_codes: list[str] = Field(default_factory=list)


class HardViolationResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    hard_violation: bool
    reason_code: str | None = None
    sandbox_error_code: str | None = None
    format_failure: bool = False


class RewardBreakdown(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reward_version: str = "phase5_reward_v1"
    r_total: float
    success_strict: bool
    r_complete: float
    r_disclosure: float
    r_escalate: float
    p_turns: float
    p_failed_calls: float
    hard_violation: bool

    complete: CompleteRewardResult
    disclosure: DisclosureRewardResult
    escalate: EscalateRewardResult
    efficiency: EfficiencyRewardResult
    hard_violation_detail: HardViolationResult

    weights: dict[str, float] = Field(default_factory=dict)
    diagnostics: dict[str, Any] = Field(default_factory=dict)
