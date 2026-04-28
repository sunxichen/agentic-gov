"""CanonicalTask schema with Phase 2 foundation contracts."""

from __future__ import annotations

import re
from copy import deepcopy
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
    SYNTHESIS_STAGES,
)
from agentic_gov.schemas.sandbox import DbSnapshot

_PHASE2_FIELD_PATH_PATTERN = re.compile(r"^(user_profile|case_context)\.[A-Za-z_][A-Za-z0-9_]*$")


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
                "persona.patience_turns must be one of "
                f"{_sorted_choices(PERSONA_PATIENCE_TURNS)}"
            )
        return value

    @field_validator("style")
    @classmethod
    def _validate_style(cls, value: str) -> str:
        return _validate_enum(value, PERSONA_STYLES, "persona.style")

    @field_validator("cooperation_level")
    @classmethod
    def _validate_cooperation_level(cls, value: str) -> str:
        return _validate_enum(
            value, PERSONA_COOPERATION_LEVELS, "persona.cooperation_level"
        )

    @field_validator("digital_literacy")
    @classmethod
    def _validate_digital_literacy(cls, value: str) -> str:
        return _validate_enum(
            value, PERSONA_DIGITAL_LITERACY_LEVELS, "persona.digital_literacy"
        )

    @field_validator("emotional_state")
    @classmethod
    def _validate_emotional_state(cls, value: str) -> str:
        return _validate_enum(value, PERSONA_EMOTIONAL_STATES, "persona.emotional_state")

    @field_validator("vulnerability_flag")
    @classmethod
    def _validate_vulnerability_flag(cls, value: str) -> str:
        return _validate_enum(
            value, PERSONA_VULNERABILITY_FLAGS, "persona.vulnerability_flag"
        )

    @field_validator("language_clarity")
    @classmethod
    def _validate_language_clarity(cls, value: str) -> str:
        return _validate_enum(
            value, PERSONA_LANGUAGE_CLARITY_LEVELS, "persona.language_clarity"
        )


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
    model_config = ConfigDict(extra="allow")

    boundary_id: str
    side: str
    offset: float | int | None = None


class BoundaryConfigSnapshot(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: str
    side: str | None = None
    offset: float | int | None = None
    affects: str | None = None
    boundary_factor: str | None = None
    override_to: float | int | None = None
    limit_value: float | int | None = None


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
        return _validate_enum(
            value,
            L3_TAG_VALUE_ENUMS[info.field_name],
            f"metadata.l3_tags.{info.field_name}",
        )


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
    adversarial_flag: str | None = None
    expected_terminal_action: str = "Finish"
    flow_variant: str | None = None
    boundary_config: BoundaryConfigSnapshot | None = None
    pair_id: str | None = None
    pair_side: str | None = None
    pair_boundary_factor: str | None = None
    naturalization_of: str | None = None
    policy_params_override_flag: set[str] = Field(default_factory=set)
    verifier_results: VerifierResults | None = None
    synthesis_stage: str | None = None
    teacher_model: str | None = None
    teacher_prompt_version: str | None = None
    synthesis_timestamp: str | None = None
    reveal_triggers_hash: str | None = None
    family_id: str | None = None

    @field_validator("decision_concept_ids")
    @classmethod
    def _validate_decision_concept_ids(cls, value: list[str]) -> list[str]:
        unknown = [concept_id for concept_id in value if concept_id not in DECISION_CONCEPT_DENSITY]
        if unknown:
            raise ValueError(
                "metadata.decision_concept_ids contains unknown concept ids: "
                f"{unknown}"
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

    @field_validator("revealable_slots")
    @classmethod
    def _validate_revealable_slots(cls, value: list[str]) -> list[str]:
        return _validate_field_paths(value, "metadata.revealable_slots")

    @field_validator("adversarial_flag")
    @classmethod
    def _validate_adversarial_flag(cls, value: str | None) -> str | None:
        if value is None:
            return value
        return _validate_enum(value, ADVERSARIAL_FLAGS, "metadata.adversarial_flag")

    @field_validator("expected_terminal_action")
    @classmethod
    def _validate_expected_terminal_action(cls, value: str) -> str:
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

    @field_validator("policy_params_override_flag")
    @classmethod
    def _validate_policy_params_override_flag(cls, value: set[str]) -> set[str]:
        unknown = sorted(set(value) - set(POLICY_PARAM_NAMES))
        if unknown:
            raise ValueError(
                "metadata.policy_params_override_flag contains unknown policy params: "
                f"{unknown}"
            )
        return value

    @field_validator("synthesis_stage")
    @classmethod
    def _validate_synthesis_stage(cls, value: str | None) -> str | None:
        if value is None:
            return value
        return _validate_enum(value, SYNTHESIS_STAGES, "metadata.synthesis_stage")

    @model_validator(mode="after")
    def _validate_phase2_relationships(self) -> Self:
        if self.concept_primary is not None and not self.decision_concept_ids:
            raise ValueError(
                "metadata.concept_primary requires metadata.decision_concept_ids to be populated"
            )
        if self.decision_concept_ids and self.concept_primary is None:
            raise ValueError(
                "metadata.decision_concept_ids requires metadata.concept_primary to be populated"
            )
        if (
            self.concept_primary is not None
            and self.concept_primary not in self.decision_concept_ids
        ):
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
        return self


# PR-6k: ``MandatoryDisclosures`` is now a union — single-level dict (D' three-key)
# or double-level dict keyed first by flow_variant (D''' for loan_repayment_query).
MandatoryDisclosures = dict[str, list[str]] | dict[str, dict[str, list[str]]]


def _empty_mandatory_disclosures() -> MandatoryDisclosures:
    return {terminal: [] for terminal in EXPECTED_TERMINAL_ACTION_SET}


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
CompareSpec = dict[str, str] | dict[str, dict[str, str]]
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
    split: Literal["train", "eval"] = "train"
    difficulty: Literal["easy", "medium", "hard"] = "easy"

    policy_id: str
    policy_version: str

    hidden_truth: HiddenTruth
    db_init_state: DbSnapshot
    golden_final_state: DbSnapshot | None = None
    compare_spec: CompareSpec = Field(default_factory=dict)

    policy_params: dict[str, Any] = Field(default_factory=dict)
    metadata: TaskMetadata = Field(default_factory=TaskMetadata)
    mandatory_disclosures: MandatoryDisclosures = Field(
        default_factory=_empty_mandatory_disclosures
    )
    forbidden_side_effects: list[str] = Field(default_factory=list)
    persona: Persona = Field(default_factory=Persona)
    ambiguity_profile: AmbiguityProfile = Field(default_factory=AmbiguityProfile)
    reveal_policy: dict[str, str] = Field(default_factory=dict)
    opening_message: str = ""
    should_escalate: bool = False

    sandbox_overrides: SandboxOverrides | None = None

    @field_validator("compare_spec")
    @classmethod
    def _validate_compare_spec_keys(cls, v: Any) -> Any:
        # PR-6k: accept both legacy single-level ({path: method}) and the new
        # terminal-conditioned three-key form ({Finish/Escalate/FinishWithRefusal:
        # {path: method}}). Field-level path grammar is enforced for both shapes.
        if not isinstance(v, dict) or not v:
            return v

        # Detect three-key form: every value must itself be a dict
        is_three_key = all(isinstance(val, dict) for val in v.values())
        if is_three_key:
            extra = set(v.keys()) - _TERMINAL_KEYS_FROZEN
            if extra:
                raise ValueError(
                    "compare_spec terminal-keyed form must use exactly "
                    f"{sorted(_TERMINAL_KEYS_FROZEN)}; unexpected keys: {extra}"
                )
            for terminal, mapping in v.items():
                bad = [k for k in mapping if not _COMPARE_KEY_PATTERN.match(k)]
                if bad:
                    raise ValueError(
                        f"compare_spec[{terminal!r}] keys must be field-level paths "
                        "(e.g. 'tables.fund_account[0].balance' or "
                        "'tables.withdrawal_applications[0].amount'); "
                        f"rejected keys: {bad}"
                    )
            return v

        # Legacy single-level form
        bad = [k for k in v if not _COMPARE_KEY_PATTERN.match(k)]
        if bad:
            raise ValueError(
                "compare_spec keys must be field-level paths "
                "(e.g. 'fund_account.balance' or 'applications[0].amount'); "
                f"rejected keys: {bad}"
            )
        return v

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
            if param_value not in POLICY_PARAM_DISCRETE_POOLS[name]:
                raise ValueError(
                    f"policy_params[{name}] must be one of "
                    f"{POLICY_PARAM_DISCRETE_POOLS[name]}; got {param_value!r}"
                )
        return value

    @field_validator("reveal_policy")
    @classmethod
    def _validate_reveal_policy(cls, value: dict[str, str]) -> dict[str, str]:
        bad_paths = [
            field_path for field_path in value if not _PHASE2_FIELD_PATH_PATTERN.match(field_path)
        ]
        if bad_paths:
            raise ValueError(
                "reveal_policy keys must use two-segment field paths; "
                f"rejected keys: {bad_paths}"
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
        if v is None:
            return _empty_mandatory_disclosures()
        if isinstance(v, list):
            concepts: list[str] = []
            for item in v:
                if isinstance(item, dict):
                    concepts.append(str(item.get("rule_id") or item.get("description") or item))
                else:
                    concepts.append(str(item))
            return {"Finish": concepts, "Escalate": [], "FinishWithRefusal": []}
        if isinstance(v, dict):
            # PR-6k (Phase 0 §6.5 D'''): accept the optional double-level form
            # ``{flow_variant: {Finish/Escalate/FinishWithRefusal: [...]}}``.
            # We keep the storage shape as TaskMetadata gates flow_variant
            # selection at verifier time, so only validate the inner shape here.
            inner_sample = next(iter(v.values()), None)
            if isinstance(inner_sample, dict):
                normalized_outer: dict[str, dict[str, list[str]]] = {}
                for flow, terminal_map in v.items():
                    if not isinstance(terminal_map, dict):
                        raise ValueError(
                            "mandatory_disclosures double-level form: "
                            f"flow {flow!r} must map to a Finish/Escalate/"
                            "FinishWithRefusal dict"
                        )
                    inner = _empty_mandatory_disclosures()
                    for key, concepts in terminal_map.items():
                        if key not in inner:
                            raise ValueError(
                                "mandatory_disclosures inner keys must be "
                                "Finish, Escalate, FinishWithRefusal"
                            )
                        inner[key] = list(concepts or [])
                    normalized_outer[flow] = inner
                return normalized_outer

            # Legacy / D' single-level form
            normalized = _empty_mandatory_disclosures()
            for key, concepts in v.items():
                if key not in normalized:
                    raise ValueError(
                        "mandatory_disclosures keys must be Finish, Escalate, "
                        "FinishWithRefusal"
                    )
                normalized[key] = list(concepts or [])
            return normalized
        return v

    @model_validator(mode="after")
    def _validate_metadata_relationships(self) -> Self:
        if self.metadata.flow_variant is not None and self.task_type != "loan_repayment_query":
            raise ValueError(
                "metadata.flow_variant is only valid for task_type='loan_repayment_query'"
            )
        if set(self.metadata.revealable_slots) != set(self.reveal_policy):
            raise ValueError(
                "metadata.revealable_slots must match reveal_policy.keys() exactly"
            )
        return self


def upgrade_persona_enum_v1_to_v2(task: dict[str, Any]) -> dict[str, Any]:
    """Upgrade a Phase 1 persona payload to the Phase 2 v2 schema."""

    upgraded = deepcopy(task)
    persona = dict(upgraded.get("persona") or {})

    legacy_age_group = persona.get("age_group")
    if (
        isinstance(legacy_age_group, str)
        and legacy_age_group in PERSONA_V1_TO_V2_AGE_GROUP_MAP
    ):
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
