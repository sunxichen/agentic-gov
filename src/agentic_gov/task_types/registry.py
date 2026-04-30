"""Per-task_type bundle of policy_card + api_specs + tool_handlers.

Phase 1 keeps the registry intentionally simple: a process-wide dict, one
`TaskTypeBundle` per task_type, populated on import of the domain package.
Phase 13 of the final research spec anticipates a more elaborate plugin
system; that extension plugs in behind this interface without disturbing
the sandbox engine or test harness.

Phase 2 amendment (2026-04-29, U6 review):
  - ``compare_spec_by_flow`` carries the **frozen** Phase 0 §6.5 D''
    terminal-keyed compare_spec subsets per ``flow_variant``. The outer key
    is the ``flow_variant`` (``None`` for non-loan task_types that do not
    have flow branches). The inner dict is exactly the canonical
    Finish/Escalate/FinishWithRefusal three-key compare_spec; U6 copies
    the appropriate slice into the per-task ``CanonicalTask.compare_spec``.
  - ``forbidden_side_effects`` mirrors the negative form of policy_card
    hard_rules at the task_type level (final-research §13.1, attached on
    every task instance via deepcopy in §10 / §11).
"""

from __future__ import annotations

from dataclasses import dataclass, field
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
    compare_spec_by_flow: dict[str | None, dict[str, dict[str, str]]] = field(
        default_factory=dict
    )
    forbidden_side_effects: list[str] = field(default_factory=list)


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
