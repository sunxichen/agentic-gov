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

from typing import cast

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from agentic_gov.constants import (
    EXPECTED_TERMINAL_ACTION_SET,
    FLOW_VARIANTS,
    POLICY_PARAM_DISCRETE_POOLS,
)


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
            if isinstance(lower, bool) or isinstance(upper, bool):
                raise ValueError(
                    f"policy_limit_declarations[{name}].default_range must not contain bool values"
                )
            if not isinstance(lower, (int, float)) or not isinstance(upper, (int, float)):
                raise ValueError(
                    f"policy_limit_declarations[{name}].default_range must contain numeric values"
                )
            if lower > upper:
                raise ValueError(
                    f"policy_limit_declarations[{name}].default_range must satisfy lower <= upper"
                )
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
            double_value = cast(dict[str, dict[str, list[str]]], value)
            if set(double_value) != set(FLOW_VARIANTS):
                raise ValueError(
                    "mandatory_disclosures double-level form must use exactly "
                    f"{list(FLOW_VARIANTS)} as outer keys"
                )
            for flow_variant, terminal_map in double_value.items():
                if set(terminal_map) != EXPECTED_TERMINAL_ACTION_SET:
                    raise ValueError(
                        "mandatory_disclosures inner keys must be Finish, Escalate, "
                        "FinishWithRefusal"
                    )
                for terminal, disclosures in terminal_map.items():
                    if not isinstance(disclosures, list) or not all(
                        isinstance(item, str) for item in disclosures
                    ):
                        raise ValueError(
                            f"mandatory_disclosures[{flow_variant!r}]"
                            f"[{terminal!r}] must be a list[str]"
                        )
            return value

        single_value = cast(dict[str, list[str]], value)
        if set(single_value) != EXPECTED_TERMINAL_ACTION_SET:
            raise ValueError(
                "mandatory_disclosures keys must be exactly Finish, Escalate, FinishWithRefusal"
            )
        for terminal, disclosures in single_value.items():
            if not isinstance(disclosures, list) or not all(
                isinstance(item, str) for item in disclosures
            ):
                raise ValueError(f"mandatory_disclosures[{terminal!r}] must be a list[str]")
        return value

    @model_validator(mode="after")
    def _validate_task_type_shape(self) -> PolicyCard:
        is_double_level = any(
            isinstance(value, dict) for value in self.mandatory_disclosures.values()
        )
        if self.task_type == "loan_repayment_query" and not is_double_level:
            raise ValueError(
                "loan_repayment_query policy cards must use double-level mandatory_disclosures"
            )
        if self.task_type != "loan_repayment_query" and is_double_level:
            raise ValueError(
                "non-loan policy cards must use single-level mandatory_disclosures"
            )
        return self
