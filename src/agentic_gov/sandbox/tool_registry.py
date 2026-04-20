"""Tool handler type alias.

The registry object itself (per-task_type bundle) lives in
`agentic_gov.task_types.registry`. This module only exposes the handler
signature so core sandbox code does not depend on domain code.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from agentic_gov.sandbox.database import Database
from agentic_gov.schemas.sandbox import SandboxResult, ToolCallRecord

# Phase 1 v1.3 handler contract: (db, args, call_log_view) -> SandboxResult.
# `call_log_view` is a read-only tuple of records for the current episode.
Handler = Callable[[Database, dict[str, Any], Sequence[ToolCallRecord]], SandboxResult]
