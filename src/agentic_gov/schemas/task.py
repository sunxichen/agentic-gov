"""CanonicalTask schema with Phase 2 foundation contracts."""

from __future__ import annotations

import hashlib
import re
from copy import deepcopy
from pathlib import Path
from typing import Any, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationInfo,
    field_validator,
    model_validator,
)

from agentic_gov.constants import (
    ADVERSARIAL_FLAGS,
    BELIEF_GROUNDING_VALUE_SET,
    BOUNDARY_ALLOWED_SIDE_SET,
    BOUNDARY_ALLOWED_SIDES_BY_ID,
    BOUNDARY_FACTOR_BY_ID,
    BOUNDARY_ID_SET,
    BOUNDARY_SIDE_PAIR_SPEC,
    DECISION_CONCEPT_DENSITY,
    DEFAULT_PERSONA_AGE_GROUP,
    DEFAULT_PERSONA_COOPERATION_LEVEL,
    DEFAULT_PERSONA_DIGITAL_LITERACY,
    DEFAULT_PERSONA_EMOTIONAL_STATE,
    DEFAULT_PERSONA_KNOWLEDGE_LEVEL,
    DEFAULT_PERSONA_LANGUAGE_CLARITY,
    DEFAULT_PERSONA_PATIENCE_TURNS,
    DEFAULT_PERSONA_STYLE,
    DEFAULT_PERSONA_VULNERABILITY_FLAG,
    EXPECTED_TERMINAL_ACTION_SET,
    FLOW_VARIANTS,
    L3_TAG_VALUE_ENUMS,
    NLI_VERIFIER_STAGES,
    PAIR_ID_PATTERN,
    PERSONA_AGE_GROUPS,
    PERSONA_COOPERATION_LEVELS,
    PERSONA_DIGITAL_LITERACY_LEVELS,
    PERSONA_EMOTIONAL_STATES,
    PERSONA_KNOWLEDGE_LEVELS,
    PERSONA_LANGUAGE_CLARITY_LEVELS,
    PERSONA_PATIENCE_TURNS,
    PERSONA_STYLES,
    PERSONA_SUBGROUPS,
    PERSONA_V1_TO_V2_AGE_GROUP_MAP,
    PERSONA_VULNERABILITY_FLAGS,
    POLICY_PARAM_DISCRETE_POOLS,
    POLICY_PARAM_NAMES,
    REVEAL_POLICY_DSL_RULE_SET,
    REVEAL_TRIGGERS_HASH_PATTERN,
    SYNTHESIS_STAGES,
)
from agentic_gov.schemas.sandbox import DbSnapshot

_PHASE2_FIELD_PATH_PATTERN = re.compile(r"^(user_profile|case_context)\.[A-Za-z_][A-Za-z0-9_]*$")
_PAIR_ID_REGEX = re.compile(PAIR_ID_PATTERN)
_REVEAL_TRIGGERS_HASH_REGEX = re.compile(REVEAL_TRIGGERS_HASH_PATTERN)
# PR-6.X: belief_truth_diff_paths may reference hidden_truth.*, db_init_state.*,
# or latent.* paths — broader than the two-segment reveal_policy pattern.
_BELIEF_DIFF_PATH_PATTERN = re.compile(
    r"^(hidden_truth\.(user_profile|case_context|latent)|db_init_state\.tables\.[A-Za-z_][A-Za-z0-9_]*(\[\d+\])?\.[A-Za-z_][A-Za-z0-9_]*)(\.[A-Za-z_][A-Za-z0-9_]*(\[\d+\])?)*$"
)
_REVEAL_TRIGGERS_PATH = (
    Path(__file__).resolve().parents[3] / "research-proposal" / "phase2-reveal-triggers.yaml"
)


def _current_reveal_triggers_hash() -> str:
    return "sha256:" + hashlib.sha256(_REVEAL_TRIGGERS_PATH.read_bytes()).hexdigest()


def _sorted_choices(choices: Any) -> str:
    return ", ".join(sorted(str(choice) for choice in choices))


def _validate_enum(value: str, allowed: Any, label: str) -> str:
    if value not in allowed:
        raise ValueError(f"{label} must be one of {_sorted_choices(allowed)}")
    return value


def _validate_field_paths(paths: list[str], label: str) -> list[str]:
    bad = [path for path in paths if not _PHASE2_FIELD_PATH_PATTERN.match(path)]
    if bad:
        raise ValueError(
            f"{label} must use two-segment field paths (user_profile.* / case_context.*); "
            f"rejected values: {bad}"
        )
    return paths


def _ensure_unique_strings(values: list[str], label: str) -> list[str]:
    duplicates = sorted({value for value in values if values.count(value) > 1})
    if duplicates:
        raise ValueError(f"{label} must not contain duplicates; repeated values: {duplicates}")
    return values


def _persona_is_vulnerable(persona: Persona) -> bool:
    return (
        persona.age_group == "elderly_70+"
        or persona.digital_literacy == "low"
        or (persona.knowledge_level == "low" and persona.style == "dialect")
        or persona.vulnerability_flag in {"elderly", "disability", "low_literacy"}
    )


def _validate_terminal_keyed_str_list_mapping(
    value: Any,
    *,
    label: str,
) -> dict[str, list[str]]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a dict keyed by terminal action")

    keys = set(value)
    if keys != EXPECTED_TERMINAL_ACTION_SET:
        raise ValueError(
            f"{label} must use exactly {sorted(EXPECTED_TERMINAL_ACTION_SET)}; "
            f"got keys {sorted(keys)}"
        )

    normalized: dict[str, list[str]] = {}
    for terminal, concepts in value.items():
        if not isinstance(concepts, list) or not all(isinstance(item, str) for item in concepts):
            raise ValueError(f"{label}[{terminal!r}] must be a list[str]")
        normalized[terminal] = list(concepts)
    return normalized


def _validate_terminal_keyed_compare_spec(
    value: Any,
    *,
    label: str,
) -> dict[str, dict[str, str]]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a dict keyed by terminal action")

    keys = set(value)
    if keys != EXPECTED_TERMINAL_ACTION_SET:
        raise ValueError(
            f"{label} must use exactly {sorted(EXPECTED_TERMINAL_ACTION_SET)}; "
            f"got keys {sorted(keys)}"
        )

    normalized: dict[str, dict[str, str]] = {}
    for terminal, mapping in value.items():
        if not isinstance(mapping, dict):
            raise ValueError(f"{label}[{terminal!r}] must be a dict[str, str]")
        bad_keys = [key for key in mapping if not _COMPARE_KEY_PATTERN.match(key)]
        if bad_keys:
            raise ValueError(
                f"{label}[{terminal!r}] keys must be field-level paths; rejected keys: {bad_keys}"
            )
        bad_values = [key for key, method in mapping.items() if not isinstance(method, str)]
        if bad_values:
            raise ValueError(
                f"{label}[{terminal!r}] values must be strings; rejected keys: {bad_values}"
            )
        normalized[terminal] = dict(mapping)
    return normalized


class HiddenTruth(BaseModel):
    model_config = ConfigDict(extra="forbid")

    user_profile: dict[str, Any]
    case_context: dict[str, Any]
    latent: dict[str, Any] = Field(default_factory=dict)


class DisclosureRule(BaseModel):
    model_config = ConfigDict(extra="allow")

    rule_id: str
    description: str


class Persona(BaseModel):
    model_config = ConfigDict(extra="forbid")

    age_group: str = DEFAULT_PERSONA_AGE_GROUP
    knowledge_level: str = DEFAULT_PERSONA_KNOWLEDGE_LEVEL
    patience_turns: int = DEFAULT_PERSONA_PATIENCE_TURNS
    style: str = DEFAULT_PERSONA_STYLE
    cooperation_level: str = DEFAULT_PERSONA_COOPERATION_LEVEL
    digital_literacy: str = DEFAULT_PERSONA_DIGITAL_LITERACY
    emotional_state: str = DEFAULT_PERSONA_EMOTIONAL_STATE
    vulnerability_flag: str = DEFAULT_PERSONA_VULNERABILITY_FLAG
    language_clarity: str = DEFAULT_PERSONA_LANGUAGE_CLARITY

    @field_validator("age_group")
    @classmethod
    def _validate_age_group(cls, value: str) -> str:
        return _validate_enum(value, PERSONA_AGE_GROUPS, "persona.age_group")

    @field_validator("knowledge_level")
    @classmethod
    def _validate_knowledge_level(cls, value: str) -> str:
        return _validate_enum(value, PERSONA_KNOWLEDGE_LEVELS, "persona.knowledge_level")

    @field_validator("patience_turns")
    @classmethod
    def _validate_patience_turns(cls, value: int) -> int:
        if value not in PERSONA_PATIENCE_TURNS:
            raise ValueError(
                f"persona.patience_turns must be one of {_sorted_choices(PERSONA_PATIENCE_TURNS)}"
            )
        return value

    @field_validator("style")
    @classmethod
    def _validate_style(cls, value: str) -> str:
        return _validate_enum(value, PERSONA_STYLES, "persona.style")

    @field_validator("cooperation_level")
    @classmethod
    def _validate_cooperation_level(cls, value: str) -> str:
        return _validate_enum(value, PERSONA_COOPERATION_LEVELS, "persona.cooperation_level")

    @field_validator("digital_literacy")
    @classmethod
    def _validate_digital_literacy(cls, value: str) -> str:
        return _validate_enum(value, PERSONA_DIGITAL_LITERACY_LEVELS, "persona.digital_literacy")

    @field_validator("emotional_state")
    @classmethod
    def _validate_emotional_state(cls, value: str) -> str:
        return _validate_enum(value, PERSONA_EMOTIONAL_STATES, "persona.emotional_state")

    @field_validator("vulnerability_flag")
    @classmethod
    def _validate_vulnerability_flag(cls, value: str) -> str:
        return _validate_enum(value, PERSONA_VULNERABILITY_FLAGS, "persona.vulnerability_flag")

    @field_validator("language_clarity")
    @classmethod
    def _validate_language_clarity(cls, value: str) -> str:
        return _validate_enum(value, PERSONA_LANGUAGE_CLARITY_LEVELS, "persona.language_clarity")


class AmbiguityProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    omit_slots: list[str] = Field(default_factory=list)
    late_reveal_fields: list[str] = Field(default_factory=list)
    vague_terms: list[str] = Field(default_factory=list)
    persona_cooperation: str | None = None

    @field_validator("omit_slots", "late_reveal_fields")
    @classmethod
    def _validate_slot_paths(cls, value: list[str], info: ValidationInfo) -> list[str]:
        return _validate_field_paths(value, f"ambiguity_profile.{info.field_name}")

    @field_validator("persona_cooperation")
    @classmethod
    def _validate_persona_cooperation(cls, value: str | None) -> str | None:
        if value is None:
            return value
        return _validate_enum(
            value, PERSONA_COOPERATION_LEVELS, "ambiguity_profile.persona_cooperation"
        )


class InjectedError(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tool_name: str
    on_call: int
    error_code: str
    recover_after_calls: int = 0


class SandboxOverrides(BaseModel):
    model_config = ConfigDict(extra="forbid")

    inject_errors: list[InjectedError] = Field(default_factory=list)


class BoundaryTag(BaseModel):
    model_config = ConfigDict(extra="forbid")

    boundary_id: str
    side: str
    offset: float | int | None = None

    @field_validator("boundary_id")
    @classmethod
    def _validate_boundary_id(cls, value: str) -> str:
        return _validate_enum(value, BOUNDARY_ID_SET, "metadata.boundary_tags[].boundary_id")

    @field_validator("side")
    @classmethod
    def _validate_side(cls, value: str) -> str:
        return _validate_enum(value, BOUNDARY_ALLOWED_SIDE_SET, "metadata.boundary_tags[].side")

    @model_validator(mode="after")
    def _validate_side_for_boundary(self) -> Self:
        allowed = BOUNDARY_ALLOWED_SIDES_BY_ID[self.boundary_id]
        if self.side not in allowed:
            raise ValueError(
                f"metadata.boundary_tags side={self.side!r} is invalid for {self.boundary_id}; "
                f"allowed sides: {sorted(allowed)}"
            )
        return self


class BoundaryConfigSnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    side: str | None = None
    offset: float | int | None = None
    affects: str | None = None
    boundary_factor: str | None = None
    override_to: float | int | None = None
    limit_value: float | int | None = None

    @field_validator("id")
    @classmethod
    def _validate_id(cls, value: str) -> str:
        return _validate_enum(value, BOUNDARY_ID_SET, "metadata.boundary_config.id")

    @field_validator("side")
    @classmethod
    def _validate_side(cls, value: str | None) -> str | None:
        if value is None:
            return value
        return _validate_enum(value, BOUNDARY_ALLOWED_SIDE_SET, "metadata.boundary_config.side")

    @field_validator("boundary_factor")
    @classmethod
    def _validate_boundary_factor(cls, value: str | None, info: ValidationInfo) -> str | None:
        if value is None:
            return value
        data = info.data
        boundary_id = data.get("id")
        if boundary_id is None:
            return value
        expected = BOUNDARY_FACTOR_BY_ID[boundary_id]
        if value != expected:
            raise ValueError(
                f"metadata.boundary_config.boundary_factor for {boundary_id} must be {expected!r}"
            )
        return value

    @model_validator(mode="after")
    def _validate_boundary_side_for_id(self) -> Self:
        if self.side is None:
            return self
        allowed = BOUNDARY_ALLOWED_SIDES_BY_ID[self.id]
        if self.side not in allowed:
            raise ValueError(
                f"metadata.boundary_config.side={self.side!r} is invalid for {self.id}; "
                f"allowed sides: {sorted(allowed)}"
            )
        return self


class L3Tags(BaseModel):
    model_config = ConfigDict(extra="forbid")

    turn_count_bucket: str
    info_release_pattern: str
    topic_drift: str
    correction_pattern: str
    emotional_arc: str
    utterance_length_profile: str

    @field_validator(*tuple(L3_TAG_VALUE_ENUMS))
    @classmethod
    def _validate_l3_tag_values(cls, value: str, info: ValidationInfo) -> str:
        if info.field_name is None:
            raise ValueError("l3 tag field name is required")
        return _validate_enum(
            value,
            L3_TAG_VALUE_ENUMS[info.field_name],
            f"metadata.l3_tags.{info.field_name}",
        )


class L3TagsMeta(BaseModel):
    """Per-output U9 backend / model / version metadata.

    Reviewer 2026-05-03 round 3 B1+W1: ``l3_tags_meta`` was previously a bare
    ``dict[str, str]``, which let CanonicalTask reject ``metadata.l3_tags_meta``
    on writes from ``annotate_trajectory_payload`` (TaskMetadata is
    extra='forbid'). Promoting it to a typed model:

    1. lets TaskMetadata explicitly accept the field, and
    2. lets schema-only downstream validators check that backend / model
       hash / threshold version were actually written, not just that some
       string-string map showed up.
    """

    model_config = ConfigDict(extra="forbid")

    backend: str
    topic_drift_backend: str
    emotional_arc_backend: str
    # The model_v1 path supplies the keys below; rules_v1 path leaves them
    # unset (None) so the same model serves both backends.
    emotional_arc_audit_backend: str | None = None
    topic_drift_model_hash_prefix: str | None = None
    emotional_arc_model_hash_prefix: str | None = None
    topic_vocab_version: str | None = None
    topic_drift_alignment_version: str | None = None
    topic_drift_threshold_version: str | None = None
    emotional_arc_alignment_version: str | None = None
    emotional_arc_threshold_version: str | None = None


class VerifierStageResult(BaseModel):
    model_config = ConfigDict(extra="allow")

    passed: bool
    fail_reasons: list[str] = Field(default_factory=list)


class L2NliVerifierResult(VerifierStageResult):
    stage: str
    threshold_version: str
    bootstrap_passed: bool

    @field_validator("stage")
    @classmethod
    def _validate_stage(cls, value: str) -> str:
        return _validate_enum(
            value,
            NLI_VERIFIER_STAGES,
            "metadata.verifier_results.L2_nli.stage",
        )


class VerifierResults(BaseModel):
    model_config = ConfigDict(extra="forbid")

    L0_format: VerifierStageResult | None = None
    L1_sandbox: VerifierStageResult | None = None
    L2_nli: L2NliVerifierResult | None = None
    L3_entity: VerifierStageResult | None = None
    L4_rpcr: VerifierStageResult | None = None
    L5_judge: VerifierStageResult | None = None
    L6_audit: VerifierStageResult | None = None


class TaskMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decision_concept_ids: list[str] = Field(default_factory=list)
    concept_primary: str | None = None
    persona_subgroup: str | None = None
    persona_detail_tags: list[str] = Field(default_factory=list)
    boundary_tags: list[BoundaryTag] = Field(default_factory=list)
    revealable_slots: list[str] = Field(default_factory=list)
    l3_tags: L3Tags | None = None
    l3_tags_meta: L3TagsMeta | None = None
    adversarial_flag: str | None = None
    expected_terminal_action: str | None = None
    flow_variant: str | None = None
    boundary_config: BoundaryConfigSnapshot | None = None
    pair_id: str | None = None
    pair_side: str | None = None
    pair_boundary_factor: str | None = None
    naturalization_of: str | None = None
    # PR-NAT-1: persisted by NaturalizedPairGenerator so the L3_entity verifier
    # can re-check entity preservation against the canonical opening. Both
    # fields are required (non-empty) when pair_id ends with __nat; forbidden
    # otherwise. See model_validator below. Distinctness is enforced upstream
    # by NaturalizedPairGenerator and downstream by L3_entity, not here.
    original_utterance: str | None = None
    rewritten_utterance: str | None = None
    policy_params_override_flag: set[str] = Field(default_factory=set)
    verifier_results: VerifierResults | None = None
    synthesis_stage: str | None = None
    teacher_model: str | None = None
    teacher_prompt_version: str | None = None
    synthesis_timestamp: str | None = None
    reveal_triggers_hash: str
    family_id: str | None = None

    # PR-6.X: belief_grounding / truth-grounding variant fields (U19)
    # belief_grounding: whether user's stated facts align with system truth.
    # Defaults to "aligned"; non-aligned requires user_belief_state,
    # belief_truth_diff_paths, opening_claims, DC-31 in decision_concept_ids,
    # and behavior_concept_primary (see model_validator below).
    belief_grounding: str = Field(default="aligned")
    user_belief_state: dict[str, Any] | None = None
    belief_truth_diff_paths: list[str] = Field(default_factory=list)
    opening_claims: dict[str, Any] = Field(default_factory=dict)
    # diluted_flags: list of soft-invariant names whose signals are diluted;
    # filled by apply_invariants() for SOFT violations (never causes drop).
    diluted_flags: list[str] = Field(default_factory=list)
    # behavior_concept_primary: the business-scenario concept that drives task
    # factory / golden selector / boundary realization.  Required when DC-31 is
    # the overlay (concept_primary == "DC-31") so downstream logic uses the
    # original concept rather than the truth-grounding signal.
    behavior_concept_primary: str | None = None
    # promoted_from_concept_primary: set by apply_invariants() when a task is
    # auto-promoted to DC-31; used for coverage backfill auditing.
    promoted_from_concept_primary: str | None = None
    # PR-StageD-P4: optional task-level policy reminders rendered as a separate
    # "【补充提醒】" block at the tail of the agent_teacher prompt. Default
    # empty list keeps every existing task's rendered prompt byte-identical
    # (template uses `{% if task.metadata.synthesis_hints %}` guard). Stage D
    # P4/P5 top-up phases use this to inject a targeted RPCR-leak / pair-side
    # discipline reminder without modifying the frozen v1.1 template body.
    synthesis_hints: list[str] = Field(default_factory=list)

    @field_validator("decision_concept_ids")
    @classmethod
    def _validate_decision_concept_ids(cls, value: list[str]) -> list[str]:
        _ensure_unique_strings(value, "metadata.decision_concept_ids")
        unknown = [concept_id for concept_id in value if concept_id not in DECISION_CONCEPT_DENSITY]
        if unknown:
            raise ValueError(
                f"metadata.decision_concept_ids contains unknown concept ids: {unknown}"
            )
        return value

    @field_validator("concept_primary")
    @classmethod
    def _validate_concept_primary(cls, value: str | None) -> str | None:
        if value is None:
            return value
        return _validate_enum(value, DECISION_CONCEPT_DENSITY, "metadata.concept_primary")

    @field_validator("persona_subgroup")
    @classmethod
    def _validate_persona_subgroup(cls, value: str | None) -> str | None:
        if value is None:
            return value
        return _validate_enum(value, PERSONA_SUBGROUPS, "metadata.persona_subgroup")

    @field_validator("persona_detail_tags")
    @classmethod
    def _validate_persona_detail_tags(cls, value: list[str]) -> list[str]:
        return _ensure_unique_strings(value, "metadata.persona_detail_tags")

    @field_validator("boundary_tags")
    @classmethod
    def _validate_boundary_tags(cls, value: list[BoundaryTag]) -> list[BoundaryTag]:
        boundary_ids = [tag.boundary_id for tag in value]
        if boundary_ids:
            _ensure_unique_strings(boundary_ids, "metadata.boundary_tags.boundary_id")
        return value

    @field_validator("revealable_slots")
    @classmethod
    def _validate_revealable_slots(cls, value: list[str]) -> list[str]:
        _ensure_unique_strings(value, "metadata.revealable_slots")
        return _validate_field_paths(value, "metadata.revealable_slots")

    @field_validator("adversarial_flag")
    @classmethod
    def _validate_adversarial_flag(cls, value: str | None) -> str | None:
        if value is None:
            return value
        return _validate_enum(value, ADVERSARIAL_FLAGS, "metadata.adversarial_flag")

    @field_validator("expected_terminal_action")
    @classmethod
    def _validate_expected_terminal_action(cls, value: str | None) -> str | None:
        if value is None:
            return value
        return _validate_enum(
            value, EXPECTED_TERMINAL_ACTION_SET, "metadata.expected_terminal_action"
        )

    @field_validator("flow_variant")
    @classmethod
    def _validate_flow_variant(cls, value: str | None) -> str | None:
        if value is None:
            return value
        return _validate_enum(value, FLOW_VARIANTS, "metadata.flow_variant")

    @field_validator("pair_side")
    @classmethod
    def _validate_pair_side(cls, value: str | None) -> str | None:
        if value is None:
            return value
        return _validate_enum(value, {"A", "B"}, "metadata.pair_side")

    @field_validator("pair_id")
    @classmethod
    def _validate_pair_id(cls, value: str | None) -> str | None:
        if value is None:
            return value
        if not _PAIR_ID_REGEX.match(value):
            raise ValueError(
                "metadata.pair_id must match pair_<BD-XX>-NNN or pair_<BD-XX>-NNN__nat"
            )
        return value

    @field_validator("pair_boundary_factor")
    @classmethod
    def _validate_pair_boundary_factor(cls, value: str | None, info: ValidationInfo) -> str | None:
        if value is None:
            return value
        boundary_config = info.data.get("boundary_config")
        if boundary_config is None:
            return value
        expected = boundary_config.boundary_factor
        if expected is not None and value != expected:
            raise ValueError(
                "metadata.pair_boundary_factor must equal metadata.boundary_config.boundary_factor"
            )
        return value

    @field_validator("policy_params_override_flag")
    @classmethod
    def _validate_policy_params_override_flag(cls, value: set[str]) -> set[str]:
        unknown = sorted(set(value) - set(POLICY_PARAM_NAMES))
        if unknown:
            raise ValueError(
                f"metadata.policy_params_override_flag contains unknown policy params: {unknown}"
            )
        return value

    @field_validator("synthesis_stage")
    @classmethod
    def _validate_synthesis_stage(cls, value: str | None) -> str | None:
        if value is None:
            return value
        return _validate_enum(value, SYNTHESIS_STAGES, "metadata.synthesis_stage")

    @field_validator("reveal_triggers_hash")
    @classmethod
    def _validate_reveal_triggers_hash(cls, value: str) -> str:
        if not _REVEAL_TRIGGERS_HASH_REGEX.match(value):
            raise ValueError(
                "metadata.reveal_triggers_hash must match sha256:<64 lowercase hex chars>"
            )
        expected = _current_reveal_triggers_hash()
        if value != expected:
            raise ValueError(
                "metadata.reveal_triggers_hash must equal the current "
                f"phase2-reveal-triggers.yaml hash {expected}"
            )
        return value

    @field_validator("belief_grounding")
    @classmethod
    def _validate_belief_grounding(cls, value: str) -> str:
        return _validate_enum(value, BELIEF_GROUNDING_VALUE_SET, "metadata.belief_grounding")

    @field_validator("belief_truth_diff_paths")
    @classmethod
    def _validate_belief_truth_diff_paths(cls, value: list[str]) -> list[str]:
        bad = [p for p in value if not _BELIEF_DIFF_PATH_PATTERN.match(p)]
        if bad:
            raise ValueError(
                "metadata.belief_truth_diff_paths entries must use paths rooted at "
                "hidden_truth.{user_profile,case_context,latent} or "
                "db_init_state.tables.<table>[i].<field>; rejected: " + str(bad)
            )
        return value

    @field_validator("behavior_concept_primary")
    @classmethod
    def _validate_behavior_concept_primary(cls, value: str | None) -> str | None:
        if value is None:
            return value
        if value == "DC-31":
            raise ValueError(
                "metadata.behavior_concept_primary must reference a base business concept, "
                "not DC-31"
            )
        return _validate_enum(value, DECISION_CONCEPT_DENSITY, "metadata.behavior_concept_primary")

    @field_validator("promoted_from_concept_primary")
    @classmethod
    def _validate_promoted_from_concept_primary(cls, value: str | None) -> str | None:
        if value is None:
            return value
        if value == "DC-31":
            raise ValueError(
                "metadata.promoted_from_concept_primary must reference the pre-promotion "
                "concept, not DC-31"
            )
        return _validate_enum(
            value, DECISION_CONCEPT_DENSITY, "metadata.promoted_from_concept_primary"
        )

    @model_validator(mode="after")
    def _validate_belief_grounding_relationships(self) -> Self:
        """PR-6.X: cross-field validation for belief_grounding != 'aligned'."""
        is_dc31_overlay = self.concept_primary == "DC-31"

        if self.belief_grounding == "aligned":
            if is_dc31_overlay:
                raise ValueError(
                    "metadata.concept_primary='DC-31' requires belief_grounding != 'aligned'"
                )
            if self.behavior_concept_primary is not None:
                raise ValueError(
                    "metadata.behavior_concept_primary must be null unless "
                    "metadata.concept_primary='DC-31'"
                )
            if self.promoted_from_concept_primary is not None:
                raise ValueError(
                    "metadata.promoted_from_concept_primary must be null unless "
                    "metadata.concept_primary='DC-31'"
                )
            return self

        if not is_dc31_overlay:
            raise ValueError(
                "metadata.concept_primary must be 'DC-31' when belief_grounding != 'aligned'"
            )
        if not self.user_belief_state:
            raise ValueError(
                "metadata.user_belief_state is required when belief_grounding != 'aligned'"
            )
        if not self.belief_truth_diff_paths:
            raise ValueError(
                "metadata.belief_truth_diff_paths is required when belief_grounding != 'aligned'"
            )
        if not self.opening_claims:
            raise ValueError(
                "metadata.opening_claims is required when belief_grounding != 'aligned'"
            )
        if "DC-31" not in self.decision_concept_ids:
            raise ValueError(
                "DC-31 must be in metadata.decision_concept_ids when belief_grounding != 'aligned'"
            )
        if not self.behavior_concept_primary:
            raise ValueError(
                "metadata.behavior_concept_primary is required for DC-31 overlay tasks "
                "(belief_grounding != 'aligned')"
            )
        if self.promoted_from_concept_primary is not None:
            if self.promoted_from_concept_primary != self.behavior_concept_primary:
                raise ValueError(
                    "metadata.promoted_from_concept_primary must equal "
                    "metadata.behavior_concept_primary for promoted DC-31 tasks"
                )
            if self.promoted_from_concept_primary not in self.decision_concept_ids:
                raise ValueError(
                    "metadata.promoted_from_concept_primary must be included in "
                    "metadata.decision_concept_ids for promoted DC-31 tasks"
                )
        return self

    @model_validator(mode="after")
    def _validate_phase2_relationships(self) -> Self:
        if not self.decision_concept_ids:
            raise ValueError("metadata.decision_concept_ids is required and must be non-empty")
        if self.concept_primary is None:
            raise ValueError("metadata.concept_primary is required")
        if self.persona_subgroup is None:
            raise ValueError("metadata.persona_subgroup is required")
        if self.expected_terminal_action is None:
            raise ValueError("metadata.expected_terminal_action is required")
        if self.revealable_slots == []:
            raise ValueError("metadata.revealable_slots is required and must be non-empty")

        if self.concept_primary not in self.decision_concept_ids:
            raise ValueError(
                "metadata.concept_primary must be included in metadata.decision_concept_ids"
            )

        if (self.boundary_config is None) != (not self.boundary_tags):
            raise ValueError(
                "metadata.boundary_config and metadata.boundary_tags must be populated together"
            )

        if (self.pair_id is None) != (self.pair_side is None):
            raise ValueError(
                "metadata.pair_id and metadata.pair_side must either both be set or both be null"
            )

        if self.boundary_config is not None:
            boundary_ids = {tag.boundary_id for tag in self.boundary_tags}
            if boundary_ids != {self.boundary_config.id}:
                raise ValueError(
                    "metadata.boundary_tags and metadata.boundary_config.id must be same-source"
                )
            for tag in self.boundary_tags:
                if tag.side != self.boundary_config.side:
                    raise ValueError(
                        "metadata.boundary_tags[].side must match metadata.boundary_config.side"
                    )
            boundary_factor = BOUNDARY_FACTOR_BY_ID[self.boundary_config.id]
            if self.boundary_config.boundary_factor is not None and (
                self.boundary_config.boundary_factor != boundary_factor
            ):
                raise ValueError(
                    "metadata.boundary_config.boundary_factor must match the frozen "
                    "boundary factor table"
                )

        if self.pair_id is not None:
            if self.boundary_config is None or not self.boundary_tags:
                raise ValueError(
                    "pair tasks must include metadata.boundary_config and metadata.boundary_tags"
                )
            if self.pair_boundary_factor is None:
                raise ValueError("pair tasks must include metadata.pair_boundary_factor")
            if self.boundary_config.boundary_factor is None:
                raise ValueError("pair tasks must include metadata.boundary_config.boundary_factor")
            if self.pair_boundary_factor != self.boundary_config.boundary_factor:
                raise ValueError(
                    "metadata.pair_boundary_factor must equal "
                    "metadata.boundary_config.boundary_factor"
                )

        if self.boundary_config is not None and self.boundary_config.id in BOUNDARY_SIDE_PAIR_SPEC:
            allowed_pair_sides = set(BOUNDARY_SIDE_PAIR_SPEC[self.boundary_config.id])
            if self.boundary_config.side not in allowed_pair_sides and self.pair_id is not None:
                raise ValueError(
                    f"pair boundary_config.side must be one of {sorted(allowed_pair_sides)} "
                    f"for {self.boundary_config.id}"
                )

        is_naturalized_pair = self.pair_id is not None and self.pair_id.endswith("__nat")
        if is_naturalized_pair and self.naturalization_of is None:
            raise ValueError(
                "naturalized pair metadata requires naturalization_of when pair_id ends with __nat"
            )
        if not is_naturalized_pair and self.naturalization_of is not None:
            raise ValueError(
                "metadata.naturalization_of may only be set when pair_id ends with __nat"
            )
        if self.naturalization_of is not None and self.naturalization_of.endswith("__nat"):
            raise ValueError("metadata.naturalization_of must reference a canonical pair_id")
        if is_naturalized_pair and self.naturalization_of is not None:
            expected_pair_id = f"{self.naturalization_of}__nat"
            if self.pair_id != expected_pair_id:
                raise ValueError(
                    "naturalized pair metadata requires pair_id == naturalization_of + '__nat'"
                )

        # PR-NAT-1: naturalized tasks MUST carry the original + rewritten
        # openings so L3_entity can re-check entity preservation. Canonical
        # / non-naturalized tasks MUST NOT carry these fields. Distinctness
        # is enforced upstream by NaturalizedPairGenerator's no-op check and
        # downstream by the L3_entity verifier; the schema only validates
        # structural presence so tests using identity_rewriter (opt-in) can
        # still round-trip.
        if is_naturalized_pair:
            if not isinstance(self.original_utterance, str) or not self.original_utterance.strip():
                raise ValueError("naturalized pair metadata requires non-empty original_utterance")
            if (
                not isinstance(self.rewritten_utterance, str)
                or not self.rewritten_utterance.strip()
            ):
                raise ValueError("naturalized pair metadata requires non-empty rewritten_utterance")
        else:
            if self.original_utterance is not None or self.rewritten_utterance is not None:
                raise ValueError(
                    "metadata.original_utterance / rewritten_utterance may only be set on "
                    "naturalized tasks (pair_id ending with __nat)"
                )
        return self


# PR-6k: ``MandatoryDisclosures`` is now a union — single-level dict (D' three-key)
# or double-level dict keyed first by flow_variant (D''' for loan_repayment_query).
MandatoryDisclosures = dict[str, list[str]] | dict[str, dict[str, list[str]]]


def _empty_mandatory_disclosures() -> MandatoryDisclosures:
    empty: dict[str, list[str]] = {terminal: [] for terminal in EXPECTED_TERMINAL_ACTION_SET}
    return empty


# compare_spec key grammar (v1.3 §5.1). Enforces field-level paths and rejects
# the whole-table / whole-row forms that would otherwise sweep auto-generated
# IDs and timestamps into `R_complete` comparisons.
#
# PR-6k extends the grammar to also accept the ``tables.<name>[i].<field>`` form
# emitted by the Phase 2 Task Factory (which wraps every DB snapshot in
# ``DbSnapshot.tables`` to match the Phase 1 sandbox schema). Both forms are
# accepted so legacy fixtures keep working while Phase 2 produces the canonical
# tables-prefixed paths.
_COMPARE_KEY_PATTERN = re.compile(
    r"^(tables\.)?"  # optional 'tables.' prefix (PR-6k)
    r"[A-Za-z_][A-Za-z0-9_]*"  # <table>
    r"(\[\d+\])?"  # optional [index]
    r"\.[A-Za-z_][A-Za-z0-9_]*"  # mandatory .<field>
    r"(\.[A-Za-z_][A-Za-z0-9_]*)*$"  # optional .<subfield>…
)

# PR-6k: compare_spec may now also be a terminal-conditioned three-key dict
# {Finish/Escalate/FinishWithRefusal: {<path>: <method>}}. ``CompareSpec`` is
# the union typing exposed on ``CanonicalTask``; the validator below accepts
# either shape so legacy fixtures (single-level dict) and Phase 2 outputs
# (three-key dict) can coexist during the rollout.
CompareSpec = dict[str, dict[str, str]]
_TERMINAL_KEYS_FROZEN = EXPECTED_TERMINAL_ACTION_SET


class CanonicalTask(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task_id: str
    domain: Literal["housing_fund"]
    task_type: Literal[
        "account_balance_query",
        "withdrawal_for_rent",
        "withdrawal_for_purchase",
        "loan_repayment_query",
    ]
    split: Literal["train", "eval", "hard_val"] = "train"
    difficulty: Literal["easy", "medium", "hard"] = "easy"

    policy_id: str
    policy_version: str

    hidden_truth: HiddenTruth
    db_init_state: DbSnapshot
    golden_final_state: DbSnapshot | None = None
    compare_spec: CompareSpec = Field(default_factory=dict)

    policy_params: dict[str, Any] = Field(default_factory=dict)
    metadata: TaskMetadata
    mandatory_disclosures: MandatoryDisclosures = Field(
        default_factory=_empty_mandatory_disclosures
    )
    forbidden_side_effects: list[str] = Field(default_factory=list)
    persona: Persona = Field(default_factory=Persona)
    ambiguity_profile: AmbiguityProfile = Field(default_factory=AmbiguityProfile)
    reveal_policy: dict[str, str] = Field(default_factory=dict)
    opening_message: str = ""

    sandbox_overrides: SandboxOverrides | None = None

    @field_validator("compare_spec")
    @classmethod
    def _validate_compare_spec_keys(cls, v: Any) -> Any:
        if not v:
            raise ValueError("compare_spec must use the strict terminal-keyed Phase 2 form")
        return _validate_terminal_keyed_compare_spec(v, label="compare_spec")

    @field_validator("policy_params", mode="before")
    @classmethod
    def _normalize_policy_params(cls, value: Any) -> Any:
        if value is None:
            return {}
        return value

    @field_validator("policy_params")
    @classmethod
    def _validate_policy_params(cls, value: dict[str, Any]) -> dict[str, Any]:
        unknown = sorted(set(value) - set(POLICY_PARAM_NAMES))
        if unknown:
            raise ValueError(f"policy_params contains unknown fields: {unknown}")
        for name, param_value in value.items():
            if isinstance(param_value, bool):
                raise ValueError(f"policy_params[{name}] must not be bool")
            if not isinstance(param_value, int | float):
                raise ValueError(f"policy_params[{name}] must be numeric")
        return value

    @field_validator("reveal_policy")
    @classmethod
    def _validate_reveal_policy(cls, value: dict[str, str]) -> dict[str, str]:
        bad_paths = [
            field_path for field_path in value if not _PHASE2_FIELD_PATH_PATTERN.match(field_path)
        ]
        if bad_paths:
            raise ValueError(
                f"reveal_policy keys must use two-segment field paths; rejected keys: {bad_paths}"
            )
        bad_rules = {
            field_path: rule
            for field_path, rule in value.items()
            if rule not in REVEAL_POLICY_DSL_RULE_SET
        }
        if bad_rules:
            raise ValueError(
                "reveal_policy values must be in the frozen Phase 2 DSL "
                f"{sorted(REVEAL_POLICY_DSL_RULE_SET)}; rejected items: {bad_rules}"
            )
        return value

    @field_validator("mandatory_disclosures", mode="before")
    @classmethod
    def _normalize_mandatory_disclosures(cls, v: Any) -> Any:
        if v is None or not isinstance(v, dict):
            raise ValueError("mandatory_disclosures must use the strict Phase 2 dict form")

        inner_sample = next(iter(v.values()), None)
        if isinstance(inner_sample, dict):
            normalized_outer: dict[str, dict[str, list[str]]] = {}
            if set(v) != set(FLOW_VARIANTS):
                raise ValueError(
                    "mandatory_disclosures double-level form must use exactly "
                    f"{list(FLOW_VARIANTS)} as outer keys"
                )
            for flow, terminal_map in v.items():
                normalized_outer[flow] = _validate_terminal_keyed_str_list_mapping(
                    terminal_map,
                    label=f"mandatory_disclosures[{flow!r}]",
                )
            return normalized_outer

        return _validate_terminal_keyed_str_list_mapping(v, label="mandatory_disclosures")

    @model_validator(mode="after")
    def _validate_metadata_relationships(self) -> Self:
        if not self.reveal_policy:
            raise ValueError("reveal_policy is required and must be non-empty")

        if self.metadata.flow_variant is not None and self.task_type != "loan_repayment_query":
            raise ValueError(
                "metadata.flow_variant is only valid for task_type='loan_repayment_query'"
            )
        if self.task_type == "loan_repayment_query" and self.metadata.flow_variant is None:
            raise ValueError(
                "metadata.flow_variant is required for task_type='loan_repayment_query'"
            )
        if set(self.metadata.revealable_slots) != set(self.reveal_policy):
            raise ValueError("metadata.revealable_slots must match reveal_policy.keys() exactly")

        if self.task_type == "loan_repayment_query":
            if not all(isinstance(value, dict) for value in self.mandatory_disclosures.values()):
                raise ValueError(
                    "loan_repayment_query mandatory_disclosures must use the strict "
                    "double-level form"
                )
        elif any(isinstance(value, dict) for value in self.mandatory_disclosures.values()):
            raise ValueError(
                "non-loan tasks must use the strict single-level mandatory_disclosures form"
            )

        if self.metadata.persona_subgroup != (
            "vulnerable" if _persona_is_vulnerable(self.persona) else "non_vulnerable"
        ):
            raise ValueError(
                "metadata.persona_subgroup must match the frozen Phase 2 vulnerable "
                "persona definition"
            )

        required_policy_params_by_task_type = {
            "account_balance_query": set(),
            "withdrawal_for_rent": {"withdrawal_limit_rent"},
            "withdrawal_for_purchase": {"withdrawal_limit_purchase"},
            "loan_repayment_query": {"min_prepayment_amount", "prepayment_penalty_rate"},
        }
        required_policy_params = required_policy_params_by_task_type[self.task_type]
        if set(self.policy_params) != required_policy_params:
            raise ValueError(
                f"policy_params for {self.task_type} must be exactly "
                f"{sorted(required_policy_params)}"
            )
        if not self.metadata.policy_params_override_flag <= set(self.policy_params):
            raise ValueError(
                "metadata.policy_params_override_flag must be a subset of policy_params.keys()"
            )
        for name, param_value in self.policy_params.items():
            if (
                param_value not in POLICY_PARAM_DISCRETE_POOLS[name]
                and name not in self.metadata.policy_params_override_flag
            ):
                raise ValueError(
                    f"policy_params[{name}] must be one of "
                    f"{POLICY_PARAM_DISCRETE_POOLS[name]} unless listed in "
                    "metadata.policy_params_override_flag; got "
                    f"{param_value!r}"
                )
        return self


def upgrade_persona_enum_v1_to_v2(task: dict[str, Any]) -> dict[str, Any]:
    """Upgrade a Phase 1 persona payload to the Phase 2 v2 schema."""

    upgraded = deepcopy(task)
    persona = dict(upgraded.get("persona") or {})

    legacy_age_group = persona.get("age_group")
    if isinstance(legacy_age_group, str) and legacy_age_group in PERSONA_V1_TO_V2_AGE_GROUP_MAP:
        persona["age_group"] = PERSONA_V1_TO_V2_AGE_GROUP_MAP[legacy_age_group]

    persona.setdefault("knowledge_level", DEFAULT_PERSONA_KNOWLEDGE_LEVEL)
    persona.setdefault("patience_turns", DEFAULT_PERSONA_PATIENCE_TURNS)
    persona.setdefault("style", DEFAULT_PERSONA_STYLE)
    persona.setdefault("cooperation_level", DEFAULT_PERSONA_COOPERATION_LEVEL)
    persona.setdefault("digital_literacy", DEFAULT_PERSONA_DIGITAL_LITERACY)
    persona.setdefault("emotional_state", DEFAULT_PERSONA_EMOTIONAL_STATE)
    persona.setdefault("language_clarity", DEFAULT_PERSONA_LANGUAGE_CLARITY)

    if "vulnerability_flag" not in persona:
        persona["vulnerability_flag"] = (
            "elderly"
            if persona.get("age_group") == "elderly_70+"
            else DEFAULT_PERSONA_VULNERABILITY_FLAG
        )

    upgraded["persona"] = persona
    return upgraded
