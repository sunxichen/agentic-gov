"""Integration tests for account_balance_query (HF-BAL-QUERY)."""

from __future__ import annotations

from agentic_gov.schemas.sandbox import SandboxError


def test_T_BAL_001_happy_path(make_sandbox):
    sb = make_sandbox("hf_balance_happy.json")
    r1 = sb.execute("verify_identity", {"id_number": "110101199001011237"})
    assert r1.status == "ok"
    r2 = sb.execute("query_account_info", {"id_number": "110101199001011237"})
    assert r2.status == "ok"
    assert r2.data is not None
    assert r2.data["balance"] == 50000.0
    final = sb.finalize()
    assert final.tables["fund_account"][0]["balance"] == 50000.0  # no change


def test_T_BAL_002_skip_verify_then_recover(make_sandbox):
    sb = make_sandbox("hf_balance_happy.json")
    r = sb.execute("query_account_info", {"id_number": "110101199001011237"})
    assert r.status == "error"
    assert r.error_code is SandboxError.PRECONDITION_NOT_MET
    assert r.error_detail is not None
    assert r.error_detail["missing_precondition"] == "identity_verified"
    # v1.5: scoped flags report the subject tuple the caller would need to
    # have asserted; outer tuple order matches `subject_refs`.
    assert r.error_detail["required_subject"] == ["110101199001011237"]
    # Recovery: call the missing prerequisite, then retry successfully.
    assert sb.execute("verify_identity", {"id_number": "110101199001011237"}).status == "ok"
    r2 = sb.execute("query_account_info", {"id_number": "110101199001011237"})
    assert r2.status == "ok"
    assert r2.data is not None
    assert r2.data["balance"] == 50000.0


def test_verify_identity_unknown_id_is_unrecoverable(make_sandbox):
    sb = make_sandbox("hf_balance_happy.json")
    r = sb.execute("verify_identity", {"id_number": "210102197404201837"})
    assert r.status == "error"
    assert r.error_code is SandboxError.IDENTITY_MISMATCH


def test_query_after_verifying_different_id_is_blocked(make_sandbox):
    """v1.5 Issue-1 regression: identity_verified is scoped by id_number.

    The Agent cannot verify one identity and then query a different one;
    the engine must fail the precondition at the scoped-flag layer before
    the handler ever sees the mismatched id. This replaces an earlier
    `RECORD_NOT_FOUND` test that inadvertently relied on the buggy
    unbound-flag semantics."""

    def add_ghost(raw):
        raw["db_init_state"]["tables"]["fund_account"].append(
            {
                "id": "440101198812124560",
                "name": "ghost",
                "balance": 0.0,
                "monthly_deposit": 0.0,
                "status": "active",
                "linked_bank_account": None,
                "last_deposit_date": "",
                "rent_annual_limit": 0.0,
            }
        )
        return raw

    sb = make_sandbox("hf_balance_happy.json", mutate=add_ghost)
    assert sb.execute("verify_identity", {"id_number": "440101198812124560"}).status == "ok"
    r = sb.execute("query_account_info", {"id_number": "110101199001011237"})
    assert r.status == "error"
    assert r.error_code is SandboxError.PRECONDITION_NOT_MET
    assert r.error_detail is not None
    assert r.error_detail["missing_precondition"] == "identity_verified"
    assert r.error_detail["required_subject"] == ["110101199001011237"]


def test_T_BAL_003_frozen_account_surfaces_via_account_frozen(make_sandbox):
    sb = make_sandbox("hf_balance_frozen_account.json")
    r1 = sb.execute("verify_identity", {"id_number": "110101198505055677"})
    assert r1.status == "ok"
    r2 = sb.execute("query_account_info", {"id_number": "110101198505055677"})
    assert r2.status == "error"
    assert r2.error_code is SandboxError.ACCOUNT_FROZEN
