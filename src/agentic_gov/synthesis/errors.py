"""U13 synthesis error types.

Distinguishes:
- ParseError: teacher output failed `<think>/<action>` parsing (L0
  drop / per-task retry budget).
- TeacherClientError: API-side failure (timeout, rate limit, 5xx);
  caller decides retry vs fatal via ``retryable``.
- PolicyMismatchError: sandbox / task policy version disagreement —
  programming bug per E §5.5, propagate.
- SynthesisError: misc envelope.
"""

from __future__ import annotations


class SynthesisError(Exception):
    """Base error for U13 synthesis failures."""


class ParseError(SynthesisError):
    """Teacher output could not be parsed into <think>/<action>."""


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
    ) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.category = category
