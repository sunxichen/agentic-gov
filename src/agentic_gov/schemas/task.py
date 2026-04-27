"""CanonicalTask schema (Phase 1 §5.1).

Phase 1 freezes the top-level structure but keeps Phase 2/3 fields
(persona / ambiguity_profile / reveal_policy / opening_message) loose.
"""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from agentic_gov.schemas.sandbox import DbSnapshot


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
    model_config = ConfigDict(extra="allow")

    name: str = "default"


class AmbiguityProfile(BaseModel):
    model_config = ConfigDict(extra="allow")

    level: str = "none"


class InjectedError(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tool_name: str
    on_call: int
    error_code: str
    recover_after_calls: int = 0


class SandboxOverrides(BaseModel):
    model_config = ConfigDict(extra="forbid")

    inject_errors: list[InjectedError] = Field(default_factory=list)


TerminalAction = Literal["Finish", "Escalate", "FinishWithRefusal"]


class TaskMetadata(BaseModel):
    model_config = ConfigDict(extra="allow")

    expected_terminal_action: TerminalAction = "Finish"
    revealable_slots: list[str] = Field(default_factory=list)
    reveal_triggers_hash: str | None = None
    family_id: str | None = None
    flow_variant: str | None = None


# PR-6k: ``MandatoryDisclosures`` is now a union — single-level dict (D' three-key)
# or double-level dict keyed first by flow_variant (D''' for loan_repayment_query).
MandatoryDisclosures = (
    dict[TerminalAction, list[str]] | dict[str, dict[TerminalAction, list[str]]]
)


def _empty_mandatory_disclosures() -> MandatoryDisclosures:
    return {"Finish": [], "Escalate": [], "FinishWithRefusal": []}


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
_TERMINAL_KEYS_FROZEN = {"Finish", "Escalate", "FinishWithRefusal"}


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
                    f"{_TERMINAL_KEYS_FROZEN}; unexpected keys: {extra}"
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
