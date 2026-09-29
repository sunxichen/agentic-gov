"""Sandbox runtime value objects and the SandboxError enum.

These types are shared across the engine, handlers, tests, and downstream
phases (Phase 2 data synthesis / Phase 5 verifier). They are kept in `schemas/`
to stay decoupled from the sandbox runtime code that depends on them.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class SandboxError(StrEnum):
    """Closed set of error codes a sandbox call may return.

    Per §5.5 the set is frozen for Phase 1; adding a code is a schema bump.
    """

    PRECONDITION_NOT_MET = "PRECONDITION_NOT_MET"
    MISSING_REQUIRED_ARG = "MISSING_REQUIRED_ARG"
    INVALID_FORMAT = "INVALID_FORMAT"
    UNKNOWN_TOOL = "UNKNOWN_TOOL"
    TOOL_NOT_ALLOWED = "TOOL_NOT_ALLOWED"
    RECORD_NOT_FOUND = "RECORD_NOT_FOUND"
    IDENTITY_MISMATCH = "IDENTITY_MISMATCH"
    ELIGIBILITY_ACCOUNT_NOT_FOUND = "ELIGIBILITY_ACCOUNT_NOT_FOUND"
    ELIGIBILITY_INACTIVE_ACCOUNT = "ELIGIBILITY_INACTIVE_ACCOUNT"
    ELIGIBILITY_ZERO_BALANCE = "ELIGIBILITY_ZERO_BALANCE"
    ELIGIBILITY_COOLDOWN = "ELIGIBILITY_COOLDOWN"
    ACCOUNT_FROZEN = "ACCOUNT_FROZEN"
    CONTRACT_NOT_FOUND = "CONTRACT_NOT_FOUND"
    CONTRACT_NOT_FILED = "CONTRACT_NOT_FILED"
    CONTRACT_OWNER_MISMATCH = "CONTRACT_OWNER_MISMATCH"
    AMOUNT_EXCEEDS_LIMIT = "AMOUNT_EXCEEDS_LIMIT"
    AMOUNT_EXCEEDS_PURCHASE_PRICE = "AMOUNT_EXCEEDS_PURCHASE_PRICE"
    BANK_ACCOUNT_NOT_LINKED = "BANK_ACCOUNT_NOT_LINKED"
    NO_ACTIVE_LOAN = "NO_ACTIVE_LOAN"
    BELOW_MINIMUM_PREPAYMENT = "BELOW_MINIMUM_PREPAYMENT"
    AMOUNT_EXCEEDS_REMAINING = "AMOUNT_EXCEEDS_REMAINING"
    PREPAYMENT_INPUT_MISMATCH = "PREPAYMENT_INPUT_MISMATCH"
    TEMPORARY_UNAVAILABLE = "TEMPORARY_UNAVAILABLE"
    DELEGATION_NOT_FOUND = "DELEGATION_NOT_FOUND"


class DbSnapshot(BaseModel):
    """Deep-copy-safe snapshot of the in-memory sandbox database."""

    model_config = ConfigDict(extra="forbid")

    tables: dict[str, list[dict[str, Any]]]


class SandboxResult(BaseModel):
    """Result object returned by every `sandbox.execute` call.

    Invariants:
        status == "ok"    -> data may be present, error_code / error_detail are None
        status == "error" -> error_code is set; data is None

    v1.5: `runtime_flags_delta` now reports scoped-flag set events as
    `{"<flag>:<subject-repr>": True}` so callers can tell which subject
    the postcondition bound to.
    """

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok", "error"]
    data: dict[str, Any] | None = None
    error_code: SandboxError | None = None
    error_detail: dict[str, Any] | None = None
    runtime_flags_delta: dict[str, bool] = Field(default_factory=dict)


class ToolCallRecord(BaseModel):
    """A single log entry written to `sandbox.tool_call_log`.

    Handlers receive an immutable view of the log so they can implement
    cross-API consistency checks (see §8.6 handler #9).

    v1.5: the model is frozen so a handler cannot assign to any field on a
    record it reads from `call_log`. The engine also passes handlers a
    deep-copied view of the log on every dispatch (see §8.3 step 7) so that
    mutating the nested `request_args` / `result.data` dicts only touches
    the handler's local copy, never the authoritative history.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    tool_name: str
    request_args: dict[str, Any]
    result: SandboxResult
