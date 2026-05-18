"""CanonicalTask JSON loader + Sandbox factory.

v1.5 additions (Issue 5 of the phase-1 code review):

- `build_sandbox` now checks that the CanonicalTask's `policy_id` and
  `policy_version` agree with the bundle registered under its
  `task_type`. A mismatch is fatal because downstream Phase 2 + Phase 5
  assume the policy artefact served to the Agent is exactly the one that
  authorised the sandbox run. The previous implementation silently
  ignored `task.policy_id` / `task.policy_version`, which would have
  masked drift once Phase 2 started producing tasks against a newer
  policy revision.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from agentic_gov.sandbox.engine import Sandbox
from agentic_gov.schemas.task import CanonicalTask

# Importing the domain package triggers TaskTypeRegistry registration.
from agentic_gov.task_types import (
    TaskTypeRegistry,
    housing_fund,  # noqa: F401
)
from agentic_gov.task_types.runtime_bundle import effective_bundle_for_task


class PolicyMismatchError(ValueError):
    """Task references a (policy_id, policy_version) the registry does not serve."""


def load_task(path: str | Path) -> CanonicalTask:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return CanonicalTask.model_validate(data)


def build_sandbox(task: CanonicalTask) -> Sandbox:
    bundle = TaskTypeRegistry.get(task.task_type)
    _assert_policy_match(task, bundle.policy_card.policy_id, bundle.policy_card.policy_version)
    runtime_bundle = effective_bundle_for_task(task, bundle=bundle)
    overrides: dict[str, Any] | None = None
    if task.sandbox_overrides is not None:
        overrides = {
            "inject_errors": [ie.model_dump() for ie in task.sandbox_overrides.inject_errors]
        }
    return Sandbox(
        task_id=task.task_id,
        db_init_state=task.db_init_state,
        policy_card=runtime_bundle.policy_card,
        api_specs=runtime_bundle.api_specs,
        tool_handlers=runtime_bundle.tool_handlers,
        policy_params=task.policy_params,
        sandbox_overrides=overrides,
    )


def _assert_policy_match(task: CanonicalTask, registered_id: str, registered_version: str) -> None:
    if task.policy_id != registered_id:
        raise PolicyMismatchError(
            f"task {task.task_id!r} declares policy_id={task.policy_id!r} "
            f"but task_type {task.task_type!r} is registered under "
            f"policy_id={registered_id!r}"
        )
    if task.policy_version != registered_version:
        raise PolicyMismatchError(
            f"task {task.task_id!r} declares policy_version={task.policy_version!r} "
            f"but the registered bundle for {task.task_type!r} is at "
            f"policy_version={registered_version!r}"
        )
