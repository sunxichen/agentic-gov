"""PolicyCard schema (Phase 1 §5.2).

`allowed_tools` is the sandbox-level whitelist that blocks cross-event
tool calls (e.g. invoking `submit_purchase_withdrawal` under HF-WD-RENT).

`mandatory_disclosures` accepts either form (PR-6k, Phase 0 §6.5 D' / D'''):
  - single-level: ``{Finish/Escalate/FinishWithRefusal: [<concept>...]}``
  - double-level: ``{flow_variant: {Finish/Escalate/FinishWithRefusal: [...]}}``
The double-level form is used when a task_type has internal flow branches that
require different disclosure subsets (currently only loan_repayment_query, with
``query_only`` / ``with_prepayment``). Phase 2 verifier picks the inner subset
by ``task.metadata.flow_variant`` then ``expected_terminal_action``.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator

from agentic_gov.constants import EXPECTED_TERMINAL_ACTION_SET, POLICY_PARAM_DISCRETE_POOLS


class PolicyCard(BaseModel):
    model_config = ConfigDict(extra="forbid")

    policy_id: str
    policy_version: str
    task_type: str
    required_slots: list[str] = Field(default_factory=list)
    preconditions: list[str] = Field(default_factory=list)
    hard_rules: list[str] = Field(default_factory=list)
    escalation_conditions: list[str] = Field(default_factory=list)
    policy_limit_declarations: dict[str, dict[str, object]] = Field(default_factory=dict)
    mandatory_disclosures: dict[str, list[str] | dict[str, list[str]]] = Field(
        default_factory=dict
    )
    allowed_tools: list[str] = Field(default_factory=list)

    @field_validator("policy_limit_declarations")
    @classmethod
    def _validate_policy_limit_declarations(
        cls, value: dict[str, dict[str, object]]
    ) -> dict[str, dict[str, object]]:
        unknown = sorted(set(value) - set(POLICY_PARAM_DISCRETE_POOLS))
        if unknown:
            raise ValueError(
                "policy_limit_declarations contains unknown Phase 2 policy params: "
                f"{unknown}"
            )

        for name, declaration in value.items():
            default_range = declaration.get("default_range")
            if not isinstance(default_range, (list, tuple)) or len(default_range) != 2:
                raise ValueError(
                    f"policy_limit_declarations[{name}] must define a two-value default_range"
                )
            lower, upper = default_range
            pool = POLICY_PARAM_DISCRETE_POOLS[name]
            if min(pool) < lower or max(pool) > upper:
                raise ValueError(
                    f"policy_limit_declarations[{name}].default_range={default_range} "
                    f"does not cover the frozen discrete pool {pool}"
                )
        return value

    @field_validator("mandatory_disclosures")
    @classmethod
    def _validate_mandatory_disclosures(
        cls, value: dict[str, list[str] | dict[str, list[str]]]
    ) -> dict[str, list[str] | dict[str, list[str]]]:
        if not value:
            return value

        sample = next(iter(value.values()))
        if isinstance(sample, dict):
            for flow_variant, terminal_map in value.items():
                if not isinstance(terminal_map, dict):
                    raise ValueError(
                        f"mandatory_disclosures[{flow_variant!r}] must be a terminal-keyed dict"
                    )
                extra = sorted(set(terminal_map) - EXPECTED_TERMINAL_ACTION_SET)
                if extra:
                    raise ValueError(
                        "mandatory_disclosures inner keys must be Finish, Escalate, "
                        f"FinishWithRefusal; unexpected keys: {extra}"
                    )
            return value

        extra = sorted(set(value) - EXPECTED_TERMINAL_ACTION_SET)
        if extra:
            raise ValueError(
                "mandatory_disclosures keys must be Finish, Escalate, FinishWithRefusal; "
                f"unexpected keys: {extra}"
            )
        return value
