"""Per-task_type bundle of policy_card + api_specs + tool_handlers.

Phase 1 keeps the registry intentionally simple: a process-wide dict, one
`TaskTypeBundle` per task_type, populated on import of the domain package.
Phase 13 of the final research spec anticipates a more elaborate plugin
system; that extension plugs in behind this interface without disturbing
the sandbox engine or test harness.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from agentic_gov.sandbox.tool_registry import Handler
from agentic_gov.schemas.api_spec import ApiSpec
from agentic_gov.schemas.policy import PolicyCard


@dataclass(frozen=True)
class TaskTypeBundle:
    task_type: str
    policy_card: PolicyCard
    api_specs: dict[str, ApiSpec]
    tool_handlers: dict[str, Handler]


class TaskTypeRegistry:
    """Module-level singleton registry. Import-time side effect writes to it."""

    _bundles: ClassVar[dict[str, TaskTypeBundle]] = {}

    @classmethod
    def register(cls, bundle: TaskTypeBundle) -> None:
        if bundle.task_type in cls._bundles:
            raise ValueError(f"TaskType {bundle.task_type!r} already registered")
        cls._bundles[bundle.task_type] = bundle

    @classmethod
    def get(cls, task_type: str) -> TaskTypeBundle:
        try:
            return cls._bundles[task_type]
        except KeyError as exc:
            raise KeyError(f"TaskType {task_type!r} not registered") from exc

    @classmethod
    def all(cls) -> dict[str, TaskTypeBundle]:
        return dict(cls._bundles)
