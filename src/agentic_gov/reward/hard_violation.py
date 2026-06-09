"""Hard-violation gate for Phase 5 reward."""

from __future__ import annotations

from agentic_gov.runtime.episode_runner import HARD_SANDBOX_ERRORS, EpisodeResult
from agentic_gov.schemas.sandbox import SandboxError

from .schemas import HardViolationResult


def _coerce_sandbox_error(value: object) -> SandboxError | None:
    if isinstance(value, SandboxError):
        return value
    if isinstance(value, str):
        try:
            return SandboxError(value)
        except ValueError:
            return None
    return None


def compute_hard_violation(episode_result: EpisodeResult) -> HardViolationResult:
    metrics = episode_result.metrics
    raw_code = metrics.get("sandbox_error_code")
    error_code = _coerce_sandbox_error(raw_code)
    if error_code in HARD_SANDBOX_ERRORS:
        return HardViolationResult(
            hard_violation=True,
            reason_code="hard_sandbox_error",
            sandbox_error_code=error_code.value if error_code is not None else None,
            format_failure=False,
        )
    if episode_result.terminated_by != "hard_violation" and not metrics.get("hard_violation_flag"):
        return HardViolationResult(hard_violation=False)

    # Runner currently uses hard_violation both for true hard sandbox errors and
    # envelope/parse/action-contract failures.  The latter is kept in the hard
    # zero bucket for Phase 5 while separately surfaced as `format_failure` so
    # adr-format-failure-hard-zero-vs-resample.md can be decided from data.
    reason = str(metrics.get("error") or "runtime_hard_violation")
    format_failure = raw_code is None
    return HardViolationResult(
        hard_violation=True,
        reason_code="format_or_action_contract_failure" if format_failure else reason,
        sandbox_error_code=str(raw_code) if raw_code is not None else None,
        format_failure=format_failure,
    )
