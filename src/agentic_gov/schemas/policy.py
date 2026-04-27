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

from pydantic import BaseModel, ConfigDict, Field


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
