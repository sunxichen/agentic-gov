"""Task-type plugins. Domain-specific policy cards, API specs, and tool handlers.

Importing this package triggers registration of all first-party domains so
`TaskTypeRegistry.get(task_type)` works without any manual bootstrap.
"""

from agentic_gov.task_types import housing_fund  # noqa: F401  (side-effect import)
from agentic_gov.task_types.registry import TaskTypeBundle, TaskTypeRegistry

__all__ = ["TaskTypeBundle", "TaskTypeRegistry"]
