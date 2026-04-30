"""Housing fund (公积金) domain: 4 task types.

Import-time side effect: registers each task type's bundle with the
global `TaskTypeRegistry` so downstream `task_loader.build_sandbox` can
look them up by name.

- account_balance_query (HF-BAL-QUERY): identity -> query account.
- withdrawal_for_rent (HF-WD-RENT): identity -> eligibility -> submit rent.
- withdrawal_for_purchase (HF-WD-PURCHASE): identity -> eligibility -> contract -> submit purchase.
- loan_repayment_query (HF-LOAN-REPAY): identity -> query loan -> [calc -> submit prepayment].
"""

from agentic_gov.task_types.housing_fund import (
    account_balance_query,
    loan_repayment_query,
    withdrawal_for_purchase,
    withdrawal_for_rent,
)
from agentic_gov.task_types.registry import TaskTypeBundle, TaskTypeRegistry


def _register_all() -> None:
    modules = (
        account_balance_query,
        withdrawal_for_rent,
        withdrawal_for_purchase,
        loan_repayment_query,
    )
    for mod in modules:
        task_type = mod.POLICY_CARD.task_type
        if task_type in TaskTypeRegistry.all():
            continue  # idempotent: tolerate re-imports (e.g. in pytest reruns)
        TaskTypeRegistry.register(
            TaskTypeBundle(
                task_type=task_type,
                policy_card=mod.POLICY_CARD,
                api_specs=mod.API_SPECS,
                tool_handlers=mod.HANDLERS,
                compare_spec_by_flow=mod.COMPARE_SPEC_BY_FLOW,
                forbidden_side_effects=list(mod.FORBIDDEN_SIDE_EFFECTS),
            )
        )


_register_all()
