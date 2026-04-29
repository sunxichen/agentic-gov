"""Regression tests for v1.5 subject-binding fixes (Issues 1 / 2 / 3 / 5).

Each test maps to one of the review findings baked into the v1.5 PRD
changelog. They exercise the engine directly so failures localise
without help from the loader or fixtures.
"""

from __future__ import annotations

import copy
from collections.abc import Sequence
from typing import Any

import pytest
from pydantic import ValidationError

from agentic_gov.sandbox.database import Database
from agentic_gov.sandbox.engine import Sandbox
from agentic_gov.sandbox.errors import ok_result
from agentic_gov.schemas.api_spec import ApiSpec, ArgSpec
from agentic_gov.schemas.policy import PolicyCard
from agentic_gov.schemas.sandbox import (
    DbSnapshot,
    SandboxError,
    SandboxResult,
    ToolCallRecord,
)
from agentic_gov.task_factory.reveal import current_reveal_triggers_hash


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _build_identity_sandbox() -> Sandbox:
    """Minimal 2-tool sandbox: verify → read, both scoped by id_number."""
    verify_spec = ApiSpec(
        tool_name="verify",
        tool_type="read",
        description="",
        required_args=[ArgSpec(name="id_number", type="str")],
        postconditions=["identity_verified"],
        postcondition_subject_refs={"identity_verified": ("args.id_number",)},
    )
    read_spec = ApiSpec(
        tool_name="read",
        tool_type="read",
        description="",
        required_args=[ArgSpec(name="id_number", type="str")],
        preconditions=["identity_verified"],
        precondition_subject_refs={"identity_verified": ("args.id_number",)},
        error_codes=["PRECONDITION_NOT_MET"],
        recoverable_errors=["PRECONDITION_NOT_MET"],
    )

    def handle_verify(
        db: Database, args: dict[str, Any], call_log: Sequence[ToolCallRecord]
    ) -> SandboxResult:
        return ok_result({"id_number": args["id_number"]})

    def handle_read(
        db: Database, args: dict[str, Any], call_log: Sequence[ToolCallRecord]
    ) -> SandboxResult:
        return ok_result({"payload": args["id_number"]})

    policy = PolicyCard(
        policy_id="P",
        policy_version="v0",
        task_type="account_balance_query",
        allowed_tools=["verify", "read"],
    )
    return Sandbox(
        task_id="t",
        db_init_state=DbSnapshot(tables={}),
        policy_card=policy,
        api_specs={"verify": verify_spec, "read": read_spec},
        tool_handlers={"verify": handle_verify, "read": handle_read},
    )


# ---------------------------------------------------------------------------
# Issue 1: verifying one identity must not authorise reads on another
# ---------------------------------------------------------------------------
def test_issue1_identity_scoped_blocks_cross_subject_read():
    sb = _build_identity_sandbox()
    assert sb.execute("verify", {"id_number": "A"}).status == "ok"
    cross = sb.execute("read", {"id_number": "B"})
    assert cross.status == "error"
    assert cross.error_code is SandboxError.PRECONDITION_NOT_MET
    assert cross.error_detail is not None
    assert cross.error_detail["missing_precondition"] == "identity_verified"
    assert cross.error_detail["required_subject"] == ["B"]
    # Same-subject access still works.
    assert sb.execute("read", {"id_number": "A"}).status == "ok"


def test_issue1_multiple_identities_remain_verified_monotonically():
    """Verifying B after A must not evict A's verification."""
    sb = _build_identity_sandbox()
    assert sb.execute("verify", {"id_number": "A"}).status == "ok"
    assert sb.execute("verify", {"id_number": "B"}).status == "ok"
    # Both are still usable — RL试错 shouldn't lose earlier facts.
    assert sb.execute("read", {"id_number": "A"}).status == "ok"
    assert sb.execute("read", {"id_number": "B"}).status == "ok"


# ---------------------------------------------------------------------------
# Issue 2: contract verification must bind (id_number, contract_number)
# ---------------------------------------------------------------------------
def _build_purchase_sandbox() -> Sandbox:
    verify_ident = ApiSpec(
        tool_name="verify_identity",
        tool_type="read",
        description="",
        required_args=[ArgSpec(name="id_number", type="str")],
        postconditions=["identity_verified"],
        postcondition_subject_refs={"identity_verified": ("args.id_number",)},
    )
    verify_contract = ApiSpec(
        tool_name="verify_contract",
        tool_type="read",
        description="",
        required_args=[
            ArgSpec(name="id_number", type="str"),
            ArgSpec(name="contract_number", type="str"),
        ],
        preconditions=["identity_verified"],
        precondition_subject_refs={"identity_verified": ("args.id_number",)},
        postconditions=["contract_verified"],
        postcondition_subject_refs={
            "contract_verified": ("args.id_number", "args.contract_number"),
        },
    )
    submit = ApiSpec(
        tool_name="submit",
        tool_type="write",
        description="",
        required_args=[
            ArgSpec(name="id_number", type="str"),
            ArgSpec(name="contract_number", type="str"),
        ],
        preconditions=["identity_verified", "contract_verified"],
        precondition_subject_refs={
            "identity_verified": ("args.id_number",),
            "contract_verified": ("args.id_number", "args.contract_number"),
        },
        error_codes=["PRECONDITION_NOT_MET"],
        recoverable_errors=["PRECONDITION_NOT_MET"],
    )

    def noop(
        db: Database, args: dict[str, Any], call_log: Sequence[ToolCallRecord]
    ) -> SandboxResult:
        return ok_result({"echo": dict(args)})

    policy = PolicyCard(
        policy_id="P",
        policy_version="v0",
        task_type="withdrawal_for_purchase",
        allowed_tools=["verify_identity", "verify_contract", "submit"],
    )
    return Sandbox(
        task_id="t",
        db_init_state=DbSnapshot(tables={}),
        policy_card=policy,
        api_specs={
            "verify_identity": verify_ident,
            "verify_contract": verify_contract,
            "submit": submit,
        },
        tool_handlers={
            "verify_identity": noop,
            "verify_contract": noop,
            "submit": noop,
        },
    )


def test_issue2_submit_rejects_different_contract_than_verified():
    sb = _build_purchase_sandbox()
    assert sb.execute("verify_identity", {"id_number": "A"}).status == "ok"
    assert sb.execute("verify_contract", {"id_number": "A", "contract_number": "C1"}).status == "ok"
    # Submit for an UNverified contract must be blocked at precondition layer.
    bad = sb.execute("submit", {"id_number": "A", "contract_number": "C2"})
    assert bad.status == "error"
    assert bad.error_code is SandboxError.PRECONDITION_NOT_MET
    assert bad.error_detail is not None
    assert bad.error_detail["missing_precondition"] == "contract_verified"
    assert bad.error_detail["required_subject"] == ["A", "C2"]
    # Same pair still works.
    assert sb.execute("submit", {"id_number": "A", "contract_number": "C1"}).status == "ok"


def test_issue2_submit_rejects_different_buyer_than_verified():
    """If contract C1 was verified for A, B cannot piggy-back even if B is
    identity-verified."""
    sb = _build_purchase_sandbox()
    sb.execute("verify_identity", {"id_number": "A"})
    sb.execute("verify_identity", {"id_number": "B"})
    sb.execute("verify_contract", {"id_number": "A", "contract_number": "C1"})
    bad = sb.execute("submit", {"id_number": "B", "contract_number": "C1"})
    assert bad.status == "error"
    assert bad.error_code is SandboxError.PRECONDITION_NOT_MET
    assert bad.error_detail is not None
    assert bad.error_detail["required_subject"] == ["B", "C1"]


# ---------------------------------------------------------------------------
# Issue 3: call_log passed into handlers must be truly read-only
# ---------------------------------------------------------------------------
def test_issue3_handler_cannot_mutate_shared_call_log():
    """A handler that tries to mutate its `call_log` view must not poison
    the authoritative history held on the sandbox."""

    captured: list[ToolCallRecord] = []

    verify_spec = ApiSpec(
        tool_name="verify",
        tool_type="read",
        description="",
        required_args=[ArgSpec(name="id_number", type="str")],
    )
    mutator_spec = ApiSpec(
        tool_name="mutator",
        tool_type="read",
        description="Simulate a buggy handler mutating the supposedly read-only log.",
        required_args=[],
    )

    def handle_verify(
        db: Database, args: dict[str, Any], call_log: Sequence[ToolCallRecord]
    ) -> SandboxResult:
        return ok_result({"payload": args["id_number"]})

    def handle_mutator(
        db: Database, args: dict[str, Any], call_log: Sequence[ToolCallRecord]
    ) -> SandboxResult:
        # Frozen model: direct field assignment must fail.
        with pytest.raises(ValidationError):
            call_log[0].tool_name = "TAMPERED"  # type: ignore[misc]
        # `request_args` is still a dict, but deep-copied by the engine;
        # mutating it here must not leak back to the sandbox.
        call_log[0].request_args["id_number"] = "HIJACK"
        captured.append(call_log[0])
        return ok_result({})

    policy = PolicyCard(
        policy_id="P",
        policy_version="v0",
        task_type="account_balance_query",
        allowed_tools=["verify", "mutator"],
    )
    sb = Sandbox(
        task_id="t",
        db_init_state=DbSnapshot(tables={}),
        policy_card=policy,
        api_specs={"verify": verify_spec, "mutator": mutator_spec},
        tool_handlers={"verify": handle_verify, "mutator": handle_mutator},
    )
    sb.execute("verify", {"id_number": "A"})
    sb.execute("mutator", {})
    # Authoritative log is untouched.
    assert sb.tool_call_log[0].tool_name == "verify"
    assert sb.tool_call_log[0].request_args == {"id_number": "A"}


def test_issue3_tool_call_log_public_view_is_defensively_copied():
    sb = _build_identity_sandbox()
    sb.execute("verify", {"id_number": "A"})
    snap1 = sb.tool_call_log
    snap1[0].request_args["id_number"] = "TAMPERED"
    snap2 = sb.tool_call_log
    assert snap2[0].request_args == {"id_number": "A"}


# ---------------------------------------------------------------------------
# Issue 5: build_sandbox must reject policy_id / policy_version drift
# ---------------------------------------------------------------------------
def _phase2_minimal_task_dict(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "task_id": "T",
        "domain": "housing_fund",
        "task_type": "account_balance_query",
        "policy_id": "HF-BAL-QUERY",
        "policy_version": "v1.0",
        "hidden_truth": {
            "user_profile": {"id_number": "x"},
            "case_context": {"intent": "q"},
        },
        "db_init_state": {"tables": {"fund_account": []}},
        "compare_spec": {
            "Finish": {"fund_account[0].balance": "exact"},
            "Escalate": {},
            "FinishWithRefusal": {},
        },
        "mandatory_disclosures": {
            "Finish": ["result_data_freshness", "result_or_next_step"],
            "Escalate": ["result_or_next_step"],
            "FinishWithRefusal": ["result_or_next_step"],
        },
        "metadata": {
            "decision_concept_ids": ["DC-01"],
            "concept_primary": "DC-01",
            "persona_subgroup": "non_vulnerable",
            "expected_terminal_action": "Finish",
            "revealable_slots": ["user_profile.id_number"],
            "reveal_triggers_hash": current_reveal_triggers_hash(),
        },
        "reveal_policy": {"user_profile.id_number": "reveal_when_requested"},
    }
    base.update(overrides)
    return base


def test_issue5_build_sandbox_rejects_policy_id_mismatch():
    from agentic_gov.schemas.task import CanonicalTask
    from agentic_gov.task_loader import PolicyMismatchError, build_sandbox

    base = _phase2_minimal_task_dict(policy_id="HF-BAL-QUERY-WRONG")
    task = CanonicalTask.model_validate(base)
    with pytest.raises(PolicyMismatchError, match="policy_id"):
        build_sandbox(task)


def test_issue5_build_sandbox_rejects_policy_version_mismatch():
    from agentic_gov.schemas.task import CanonicalTask
    from agentic_gov.task_loader import PolicyMismatchError, build_sandbox

    base = _phase2_minimal_task_dict(policy_version="v2.999")
    task = CanonicalTask.model_validate(base)
    with pytest.raises(PolicyMismatchError, match="policy_version"):
        build_sandbox(task)


# ---------------------------------------------------------------------------
# ApiSpec validation: subject_refs must reference declared flags + valid grammar
# ---------------------------------------------------------------------------
def test_api_spec_rejects_precondition_ref_to_undeclared_flag():
    with pytest.raises(ValidationError, match="precondition_subject_refs"):
        ApiSpec(
            tool_name="t",
            tool_type="read",
            description="",
            preconditions=["identity_verified"],
            precondition_subject_refs={"foo": ("args.x",)},
        )


def test_api_spec_rejects_result_ref_in_precondition_context():
    with pytest.raises(ValidationError, match=r"result\.\*"):
        ApiSpec(
            tool_name="t",
            tool_type="read",
            description="",
            preconditions=["flag"],
            precondition_subject_refs={"flag": ("result.loan_id",)},
        )


def test_api_spec_accepts_result_ref_in_postcondition_context():
    spec = ApiSpec(
        tool_name="t",
        tool_type="read",
        description="",
        postconditions=["flag"],
        postcondition_subject_refs={"flag": ("args.id_number", "result.loan_id")},
    )
    assert spec.postcondition_subject_refs["flag"] == ("args.id_number", "result.loan_id")


def test_api_spec_rejects_bad_ref_grammar():
    with pytest.raises(ValidationError, match="subject ref"):
        ApiSpec(
            tool_name="t",
            tool_type="read",
            description="",
            preconditions=["flag"],
            precondition_subject_refs={"flag": ("not_a_namespace",)},
        )


def test_engine_rejects_specs_that_disagree_on_flag_arity():
    """Two specs using the same flag name with different arity -> ValueError."""
    verify_spec = ApiSpec(
        tool_name="verify",
        tool_type="read",
        description="",
        required_args=[ArgSpec(name="id_number", type="str")],
        postconditions=["identity_verified"],
        postcondition_subject_refs={"identity_verified": ("args.id_number",)},
    )
    bogus_spec = ApiSpec(
        tool_name="bogus",
        tool_type="read",
        description="",
        required_args=[
            ArgSpec(name="id_number", type="str"),
            ArgSpec(name="extra", type="str"),
        ],
        preconditions=["identity_verified"],
        precondition_subject_refs={"identity_verified": ("args.id_number", "args.extra")},
    )
    policy = PolicyCard(
        policy_id="P",
        policy_version="v0",
        task_type="account_balance_query",
        allowed_tools=["verify", "bogus"],
    )

    def noop(
        db: Database, args: dict[str, Any], call_log: Sequence[ToolCallRecord]
    ) -> SandboxResult:
        return ok_result()

    with pytest.raises(ValueError, match="inconsistent subject scope"):
        Sandbox(
            task_id="t",
            db_init_state=DbSnapshot(tables={}),
            policy_card=policy,
            api_specs={"verify": verify_spec, "bogus": bogus_spec},
            tool_handlers={"verify": noop, "bogus": noop},
        )


# ---------------------------------------------------------------------------
# Scoped postcondition delta keys expose the subject for debugging
# ---------------------------------------------------------------------------
def test_runtime_flags_delta_keys_include_subject_for_scoped_flags():
    sb = _build_identity_sandbox()
    r = sb.execute("verify", {"id_number": "A"})
    assert r.status == "ok"
    # The delta uses "flag:<subject-repr>" so log readers can tell which
    # subject was newly bound.
    assert any(k.startswith("identity_verified:") for k in r.runtime_flags_delta)


# ---------------------------------------------------------------------------
# Keep a canary on deepcopy cost: call_log deepcopy must not leak back
# to previous snapshots either.
# ---------------------------------------------------------------------------
def test_deepcopy_handler_view_is_disjoint_from_engine_storage():
    """Belt-and-suspenders: verify the handler view is a fresh deep copy
    per dispatch, not a shared reference across turns."""
    seen: list[int] = []

    spec_a = ApiSpec(
        tool_name="a",
        tool_type="read",
        description="",
        required_args=[ArgSpec(name="x", type="str")],
    )
    spec_b = ApiSpec(
        tool_name="b",
        tool_type="read",
        description="",
    )

    def h_a(
        db: Database, args: dict[str, Any], call_log: Sequence[ToolCallRecord]
    ) -> SandboxResult:
        return ok_result({"x": args["x"]})

    def h_b(
        db: Database, args: dict[str, Any], call_log: Sequence[ToolCallRecord]
    ) -> SandboxResult:
        # Snapshot the ids of dict objects we see; engine must hand us a
        # different instance than what it stores.
        seen.append(id(call_log[0].request_args))
        return ok_result()

    policy = PolicyCard(
        policy_id="P",
        policy_version="v0",
        task_type="account_balance_query",
        allowed_tools=["a", "b"],
    )
    sb = Sandbox(
        task_id="t",
        db_init_state=DbSnapshot(tables={}),
        policy_card=policy,
        api_specs={"a": spec_a, "b": spec_b},
        tool_handlers={"a": h_a, "b": h_b},
    )
    sb.execute("a", {"x": "v"})
    sb.execute("b", {})
    # Sanity: at least the handler saw *a* dict id, and engine's own dict
    # remains untouched after the handler returns.
    assert seen, "handler should have observed call_log[0]"
    # Stored dict and handler-observed dict must NOT share identity.
    stored_args_id = id(sb.tool_call_log[0].request_args)
    # The handler's observation stored in `seen[0]` is from a prior
    # deepcopy; comparing against a fresh `tool_call_log` snapshot (also
    # deep-copied) gives us the guarantee that neither leaks references.
    assert seen[0] != stored_args_id
    # Fresh snapshot again: also a different id.
    snap = sb.tool_call_log
    assert id(snap[0].request_args) != stored_args_id


# ---------------------------------------------------------------------------
# Sanity: `(id_number, loan_id)` binding blocks loan_id fabrication
# (Issue-1-style motivation, applied to the loan branch).
# ---------------------------------------------------------------------------
def test_loan_id_binding_blocks_fabricated_loan_ids(tmp_path):
    """Through the real housing-fund registry: if calculate_prepayment is
    invoked with a `loan_id` that was never actually returned by
    query_loan_info, the engine rejects it on the precondition layer."""
    import json
    from pathlib import Path

    from agentic_gov.schemas.task import CanonicalTask
    from agentic_gov.task_loader import build_sandbox

    raw = json.loads(
        (
            Path(__file__).resolve().parent.parent
            / "fixtures"
            / "tasks"
            / "hf_loan_prepayment_happy.json"
        ).read_text()
    )
    task = CanonicalTask.model_validate(copy.deepcopy(raw))
    sb = build_sandbox(task)
    id_number = "210101198909095555"
    real_loan = "L-2024-020002"
    fake_loan = "L-FABRICATED"
    sb.execute("verify_identity", {"id_number": id_number})
    sb.execute("query_loan_info", {"id_number": id_number})
    bad = sb.execute(
        "calculate_prepayment",
        {
            "id_number": id_number,
            "loan_id": fake_loan,
            "prepayment_amount": 100000.0,
            "prepayment_type": "partial",
        },
    )
    assert bad.status == "error"
    assert bad.error_code is SandboxError.PRECONDITION_NOT_MET
    assert bad.error_detail is not None
    assert bad.error_detail["missing_precondition"] == "loan_info_retrieved"
    assert bad.error_detail["required_subject"] == [id_number, fake_loan]
    # Real loan_id still works.
    assert (
        sb.execute(
            "calculate_prepayment",
            {
                "id_number": id_number,
                "loan_id": real_loan,
                "prepayment_amount": 100000.0,
                "prepayment_type": "partial",
            },
        ).status
        == "ok"
    )
