"""Sandbox exception classes + error-result factory helpers.

The engine raises these exceptions only for programming errors that the
handler layer is *not* expected to hit (unknown tool, schema violation).
All anticipated business failures flow through `SandboxResult(status='error')`.
"""

from __future__ import annotations

from typing import Any

from agentic_gov.schemas.sandbox import SandboxError, SandboxResult


class SandboxBugError(Exception):
    """Base class for internal sandbox invariants violations."""


class UnknownToolError(SandboxBugError):
    """Raised when `sandbox.execute` is called with an unregistered tool_name."""

    def __init__(self, tool_name: str) -> None:
        super().__init__(f"Unknown tool: {tool_name!r}")
        self.tool_name = tool_name


def error_result(code: SandboxError, **detail: Any) -> SandboxResult:
    """Build an error SandboxResult. Extra kwargs populate `error_detail`."""
    return SandboxResult(
        status="error",
        error_code=code,
        error_detail=dict(detail) if detail else None,
    )


def ok_result(data: dict[str, Any] | None = None) -> SandboxResult:
    """Build a success SandboxResult with optional payload."""
    return SandboxResult(status="ok", data=data)
