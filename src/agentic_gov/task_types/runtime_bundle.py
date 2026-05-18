"""Task-scoped runtime bundle helpers.

The registry stores one static bundle per ``task_type``. Some task types,
notably ``loan_repayment_query``, still need a narrower runtime tool surface
for specific flow variants. These helpers derive the effective
``policy_card.allowed_tools`` / ``api_specs`` / ``tool_handlers`` that should
be exposed for one concrete :class:`CanonicalTask`.
"""

from __future__ import annotations

from agentic_gov.schemas.api_spec import ApiSpec
from agentic_gov.schemas.task import CanonicalTask
from agentic_gov.task_types.registry import TaskTypeBundle, TaskTypeRegistry

_QUERY_ONLY_BLOCKED_TOOLS: frozenset[str] = frozenset({"submit_prepayment_request"})


def filter_tool_names_for_task(
    task: CanonicalTask,
    tool_names: list[str] | tuple[str, ...] | set[str],
) -> list[str]:
    """Return the task-scoped visible tool list.

    ``loan_repayment_query`` uses the same task_type bundle for both
    ``query_only`` and ``with_prepayment`` flows. Only the latter may expose
    the write tool ``submit_prepayment_request``. The read-only calculator
    remains available in both flows.
    """

    ordered = list(tool_names)
    if task.task_type == "loan_repayment_query" and task.metadata.flow_variant == "query_only":
        return [name for name in ordered if name not in _QUERY_ONLY_BLOCKED_TOOLS]
    return ordered


def filter_api_specs_for_task(
    task: CanonicalTask,
    api_specs: dict[str, ApiSpec],
) -> dict[str, ApiSpec]:
    allowed = set(filter_tool_names_for_task(task, list(api_specs.keys())))
    return {name: spec for name, spec in api_specs.items() if name in allowed}


def effective_bundle_for_task(
    task: CanonicalTask,
    *,
    bundle: TaskTypeBundle | None = None,
) -> TaskTypeBundle:
    """Return the runtime bundle that should back ``task``.

    For most task types this is the registry bundle unchanged. For
    ``loan_repayment_query/query_only`` we narrow the visible tool surface so
    synthesis, prompt rendering, and sandbox replay all agree that submit is
    not legal in the pure-query flow.
    """

    base = bundle or TaskTypeRegistry.get(task.task_type)
    allowed_tools = filter_tool_names_for_task(task, base.policy_card.allowed_tools)
    if allowed_tools == list(base.policy_card.allowed_tools):
        return base
    return TaskTypeBundle(
        task_type=base.task_type,
        policy_card=base.policy_card.model_copy(update={"allowed_tools": allowed_tools}),
        api_specs=dict(base.api_specs),
        tool_handlers=dict(base.tool_handlers),
        compare_spec_by_flow=dict(base.compare_spec_by_flow),
        forbidden_side_effects=list(base.forbidden_side_effects),
    )
