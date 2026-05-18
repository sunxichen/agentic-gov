"""U13 synthesis error types.

Distinguishes:
- ParseError: teacher output failed ``<analysis>/<action>`` parsing (L0
  drop / per-task retry budget).
- TeacherClientError: API-side failure (timeout, rate limit, 5xx);
  caller decides retry vs fatal via ``retryable``.
- PolicyMismatchError: sandbox / task policy version disagreement —
  programming bug per E §5.5, propagate.
- SynthesisError: misc envelope.
"""

from __future__ import annotations

from enum import StrEnum


class SynthesisMode(StrEnum):
    """Step 5.1 B1: synthesis execution mode (env var AGENTIC_GOV_SYNTHESIS_MODE).

    Controls whether production guards, offline stubs, and fallback
    behavior are permitted.
    """

    LLM_REQUIRED = "llm_required"
    OFFLINE_TEST = "offline_test"
    LLM_THEN_OFFLINE_METERED = "llm_then_offline_metered"


class SynthesisError(Exception):
    """Base error for U13 synthesis failures."""


class ParseError(SynthesisError):
    """Teacher output could not be parsed into <analysis>/<action>."""


class PolicyMismatchError(SynthesisError):
    """task.policy_id / policy_version disagrees with the sandbox bundle."""


class TeacherClientError(SynthesisError):
    """Teacher LLM API call failed."""

    def __init__(
        self,
        message: str,
        *,
        retryable: bool,
        category: str,
        retry_count: int = 0,
        metadata: dict[str, object] | None = None,
    ) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.category = category
        self.retry_count = retry_count
        self.metadata = metadata or {}
