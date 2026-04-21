"""Unit tests for the generic sandbox engine.

Each test uses a minimal synthetic tool set so the engine is exercised in
isolation from domain handlers.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pytest

from agentic_gov.sandbox.database import Database
from agentic_gov.sandbox.engine import Sandbox
from agentic_gov.sandbox.errors import UnknownToolError, error_result, ok_result
from agentic_gov.schemas.api_spec import ApiSpec, ArgSpec
from agentic_gov.schemas.policy import PolicyCard
from agentic_gov.schemas.sandbox import (
    DbSnapshot,
    SandboxError,
    SandboxResult,
    ToolCallRecord,
)


def _make_sandbox(
    *,
    policy_allowed: list[str] | None = None,
    extra_overrides: dict[str, Any] | None = None,
    extra_initial_rows: list[dict[str, Any]] | None = None,
) -> Sandbox:
    policy = PolicyCard(
        policy_id="TEST",
        policy_version="v0",
        task_type="account_balance_query",
        allowed_tools=policy_allowed or ["a_read", "a_write", "forbidden_tool"],
    )
    spec_read = ApiSpec(
        tool_name="a_read",
        tool_type="read",
        description="test read",
        required_args=[
            ArgSpec(name="id", type="str"),
            ArgSpec(name="n", type="int", constraint=">= 0"),
        ],
        preconditions=[],
        postconditions=["identity_verified"],
        error_codes=["MISSING_REQUIRED_ARG", "INVALID_FORMAT"],
        recoverable_errors=["MISSING_REQUIRED_ARG", "INVALID_FORMAT"],
    )
    spec_write = ApiSpec(
        tool_name="a_write",
        tool_type="write",
        description="test write",
        required_args=[ArgSpec(name="id", type="str")],
        preconditions=["identity_verified"],
        postconditions=[],
        error_codes=["PRECONDITION_NOT_MET", "TEMPORARY_UNAVAILABLE"],
        recoverable_errors=["PRECONDITION_NOT_MET", "TEMPORARY_UNAVAILABLE"],
    )
    spec_forbidden = ApiSpec(
        tool_name="forbidden_tool",
        tool_type="read",
        description="always fails",
        required_args=[],
        preconditions=[],
        postconditions=[],
        error_codes=["ELIGIBILITY_FAILED"],
        unrecoverable_errors=["ELIGIBILITY_FAILED"],
    )

    def handle_read(
        db: Database, args: dict[str, Any], call_log: Sequence[ToolCallRecord]
    ) -> SandboxResult:
        return ok_result({"echo": args})

    def handle_write(
        db: Database, args: dict[str, Any], call_log: Sequence[ToolCallRecord]
    ) -> SandboxResult:
        return ok_result({"wrote": True})

    def handle_forbidden(
        db: Database, args: dict[str, Any], call_log: Sequence[ToolCallRecord]
    ) -> SandboxResult:
        return error_result(SandboxError.ELIGIBILITY_FAILED)

    snap = DbSnapshot(tables={"dummy": extra_initial_rows or []})
    return Sandbox(
        task_id="unit-1",
        db_init_state=snap,
        policy_card=policy,
        api_specs={
            "a_read": spec_read,
            "a_write": spec_write,
            "forbidden_tool": spec_forbidden,
        },
        tool_handlers={
            "a_read": handle_read,
            "a_write": handle_write,
            "forbidden_tool": handle_forbidden,
        },
        sandbox_overrides=extra_overrides,
    )


def test_unknown_tool_raises():
    sb = _make_sandbox()
    with pytest.raises(UnknownToolError):
        sb.execute("does_not_exist", {})


def test_tool_not_allowed_returns_error():
    sb = _make_sandbox(policy_allowed=["a_read"])
    r = sb.execute("a_write", {"id": "x"})
    assert r.status == "error"
    assert r.error_code is SandboxError.TOOL_NOT_ALLOWED


def test_missing_required_arg_returns_error():
    sb = _make_sandbox()
    r = sb.execute("a_read", {"n": 1})
    assert r.status == "error"
    assert r.error_code is SandboxError.MISSING_REQUIRED_ARG
    assert r.error_detail == {"field": "id"}


def test_invalid_format_type():
    sb = _make_sandbox()
    r = sb.execute("a_read", {"id": 123, "n": 0})
    assert r.status == "error"
    assert r.error_code is SandboxError.INVALID_FORMAT
    assert r.error_detail is not None
    assert r.error_detail["field"] == "id"


def test_invalid_format_numeric_constraint():
    sb = _make_sandbox()
    r = sb.execute("a_read", {"id": "x", "n": -1})
    assert r.status == "error"
    assert r.error_code is SandboxError.INVALID_FORMAT
    assert r.error_detail is not None
    assert r.error_detail["field"] == "n"


def test_precondition_not_met():
    sb = _make_sandbox()
    r = sb.execute("a_write", {"id": "x"})
    assert r.status == "error"
    assert r.error_code is SandboxError.PRECONDITION_NOT_MET
    # The synthetic spec used by these unit tests declares `identity_verified`
    # without a subject_ref so it stays a global flag; the payload should be
    # the minimal form.
    assert r.error_detail == {"missing_precondition": "identity_verified"}


def test_postcondition_set_only_on_ok():
    sb = _make_sandbox()
    ok = sb.execute("a_read", {"id": "x", "n": 1})
    assert ok.status == "ok"
    # a_read declares `identity_verified` as a global flag (no subject ref),
    # so the delta uses the bare flag name.
    assert ok.runtime_flags_delta == {"identity_verified": True}
    assert sb.runtime_flags.has("identity_verified") is True


def test_postcondition_not_set_on_error():
    sb = _make_sandbox()
    err = sb.execute("forbidden_tool", {})
    assert err.status == "error"
    # forbidden_tool has no postconditions, but this also verifies the engine
    # does not set any flag when status=='error'.
    assert sb.runtime_flags.all() == {}


def test_inject_error_fires_then_recovers():
    overrides = {
        "inject_errors": [
            {"tool_name": "a_write", "on_call": 1, "error_code": "TEMPORARY_UNAVAILABLE"}
        ]
    }
    sb = _make_sandbox(extra_overrides=overrides)
    sb.execute("a_read", {"id": "x", "n": 1})  # lift identity_verified
    r1 = sb.execute("a_write", {"id": "x"})
    assert r1.status == "error"
    assert r1.error_code is SandboxError.TEMPORARY_UNAVAILABLE
    r2 = sb.execute("a_write", {"id": "x"})
    assert r2.status == "ok"


def test_finalize_prevents_further_execute():
    sb = _make_sandbox()
    sb.finalize()
    with pytest.raises(RuntimeError):
        sb.execute("a_read", {"id": "x", "n": 1})


def test_inject_error_with_unknown_code_raises():
    sb = _make_sandbox(
        extra_overrides={
            "inject_errors": [{"tool_name": "a_read", "on_call": 1, "error_code": "BOGUS_CODE"}]
        }
    )
    with pytest.raises(ValueError, match="unknown error_code"):
        sb.execute("a_read", {"id": "x", "n": 1})


def test_constraint_in_rejects_out_of_set():
    """Exercise the enum-style constraint path."""
    policy = PolicyCard(
        policy_id="P",
        policy_version="v0",
        task_type="account_balance_query",
        allowed_tools=["pick"],
    )
    spec = ApiSpec(
        tool_name="pick",
        tool_type="read",
        description="",
        required_args=[ArgSpec(name="choice", type="str", constraint="in:a,b,c")],
        error_codes=["INVALID_FORMAT"],
        recoverable_errors=["INVALID_FORMAT"],
    )

    def h(db, args, log):
        return ok_result({"chose": args["choice"]})

    sb = Sandbox(
        task_id="t",
        db_init_state=DbSnapshot(tables={}),
        policy_card=policy,
        api_specs={"pick": spec},
        tool_handlers={"pick": h},
    )
    assert sb.execute("pick", {"choice": "a"}).status == "ok"
    bad = sb.execute("pick", {"choice": "z"})
    assert bad.status == "error"
    assert bad.error_code is SandboxError.INVALID_FORMAT


def test_export_state_does_not_terminate():
    sb = _make_sandbox()
    sb.export_state()  # should not flip `_terminated`
    r = sb.execute("a_read", {"id": "x", "n": 1})
    assert r.status == "ok"


def test_ctor_rejects_specs_without_handlers():
    policy = PolicyCard(
        policy_id="P",
        policy_version="v0",
        task_type="account_balance_query",
        allowed_tools=["a"],
    )
    spec = ApiSpec(
        tool_name="a",
        tool_type="read",
        description="",
        required_args=[],
    )
    with pytest.raises(ValueError, match="API specs without handlers"):
        Sandbox(
            task_id="t",
            db_init_state=DbSnapshot(tables={}),
            policy_card=policy,
            api_specs={"a": spec},
            tool_handlers={},
        )


def test_tool_call_log_is_tuple_and_records_all_calls():
    sb = _make_sandbox()
    sb.execute("a_write", {"id": "x"})  # precondition fail
    sb.execute("a_read", {"id": "x", "n": 1})
    sb.execute("a_write", {"id": "x"})
    log = sb.tool_call_log
    assert isinstance(log, tuple)
    assert len(log) == 3
    assert [r.tool_name for r in log] == ["a_write", "a_read", "a_write"]
