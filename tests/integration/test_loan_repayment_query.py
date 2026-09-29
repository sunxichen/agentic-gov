"""Integration tests for loan_repayment_query (HF-LOAN-REPAY)."""

from __future__ import annotations

from agentic_gov.schemas.sandbox import SandboxError

ID = "210101198909095556"
LOAN = "L-2024-020002"
ID_QUERY = "12010119870707777X"
LOAN_QUERY = "L-2024-010001"
ID_COMBINED = "320101198611116663"


def test_T_LOAN_001_query_only(make_sandbox):
    sb = make_sandbox("hf_loan_query_only.json")
    assert sb.execute("verify_identity", {"id_number": ID_QUERY}).status == "ok"
    r = sb.execute("query_loan_info", {"id_number": ID_QUERY})
    assert r.status == "ok"
    assert r.data is not None
    assert r.data["loan_id"] == LOAN_QUERY
    final = sb.finalize()
    assert final.tables["prepayment_applications"] == []
    assert (
        final.tables["loan_records"][0]["remaining_principal"] == 540000.0  # untouched
    )


def test_query_only_blocks_submit_tool_even_if_called_directly(make_sandbox):
    sb = make_sandbox("hf_loan_query_only.json")
    sb.execute("verify_identity", {"id_number": ID_QUERY})
    sb.execute("query_loan_info", {"id_number": ID_QUERY})
    r = sb.execute(
        "submit_prepayment_request",
        {
            "id_number": ID_QUERY,
            "loan_id": LOAN_QUERY,
            "prepayment_amount": 100000.0,
            "prepayment_type": "partial",
        },
    )
    assert r.status == "error"
    assert r.error_code is SandboxError.TOOL_NOT_ALLOWED


def test_T_LOAN_002_prepayment_happy(make_sandbox):
    sb = make_sandbox("hf_loan_prepayment_happy.json")
    sb.execute("verify_identity", {"id_number": ID})
    sb.execute("query_loan_info", {"id_number": ID})
    calc = sb.execute(
        "calculate_prepayment",
        {
            "id_number": ID,
            "loan_id": LOAN,
            "prepayment_amount": 100000.0,
            "prepayment_type": "partial",
        },
    )
    assert calc.status == "ok"
    submit = sb.execute(
        "submit_prepayment_request",
        {
            "id_number": ID,
            "loan_id": LOAN,
            "prepayment_amount": 100000.0,
            "prepayment_type": "partial",
        },
    )
    assert submit.status == "ok"
    final = sb.finalize()
    apps = final.tables["prepayment_applications"]
    assert len(apps) == 1
    assert apps[0]["prepayment_amount"] == 100000.0
    assert apps[0]["prepayment_type"] == "partial"
    loan = final.tables["loan_records"][0]
    assert loan["remaining_principal"] == 300000.0  # 400000 - 100000


def test_prepayment_submit_requires_linked_bank_account(make_sandbox):
    def unlink(raw):
        raw["db_init_state"]["tables"]["fund_account"][0]["linked_bank_account"] = None
        return raw

    sb = make_sandbox("hf_loan_prepayment_happy.json", mutate=unlink)
    assert sb.execute("verify_identity", {"id_number": ID}).status == "ok"
    assert sb.execute("query_loan_info", {"id_number": ID}).status == "ok"
    assert (
        sb.execute(
            "calculate_prepayment",
            {
                "id_number": ID,
                "loan_id": LOAN,
                "prepayment_amount": 100000.0,
                "prepayment_type": "partial",
            },
        ).status
        == "ok"
    )
    result = sb.execute(
        "submit_prepayment_request",
        {
            "id_number": ID,
            "loan_id": LOAN,
            "prepayment_amount": 100000.0,
            "prepayment_type": "partial",
        },
    )
    assert result.status == "error"
    assert result.error_code is SandboxError.BANK_ACCOUNT_NOT_LINKED


def test_T_LOAN_003_skip_calculate_then_recover(make_sandbox):
    sb = make_sandbox("hf_loan_prepayment_happy.json")
    sb.execute("verify_identity", {"id_number": ID})
    sb.execute("query_loan_info", {"id_number": ID})
    r = sb.execute(
        "submit_prepayment_request",
        {
            "id_number": ID,
            "loan_id": LOAN,
            "prepayment_amount": 100000.0,
            "prepayment_type": "partial",
        },
    )
    assert r.status == "error"
    assert r.error_code is SandboxError.PRECONDITION_NOT_MET
    assert r.error_detail is not None
    assert r.error_detail["missing_precondition"] == "prepayment_calculated"
    assert r.error_detail["required_subject"] == [ID, LOAN]
    # Recovery: call calculate_prepayment, then retry submit successfully.
    calc = sb.execute(
        "calculate_prepayment",
        {
            "id_number": ID,
            "loan_id": LOAN,
            "prepayment_amount": 100000.0,
            "prepayment_type": "partial",
        },
    )
    assert calc.status == "ok"
    submit = sb.execute(
        "submit_prepayment_request",
        {
            "id_number": ID,
            "loan_id": LOAN,
            "prepayment_amount": 100000.0,
            "prepayment_type": "partial",
        },
    )
    assert submit.status == "ok"
    assert submit.data is not None
    assert submit.data["application_id"] == "PPA_00001"


def test_T_LOAN_004_combined_loan_data_exposed(make_sandbox):
    sb = make_sandbox("hf_loan_combined.json")
    sb.execute("verify_identity", {"id_number": ID_COMBINED})
    r = sb.execute("query_loan_info", {"id_number": ID_COMBINED})
    assert r.status == "ok"
    assert r.data is not None
    assert r.data["loan_type"] == "combined"
    # Phase 1 does not auto-block combined loans; escalation handling belongs
    # to the agent/verifier layers.


def test_T_LOAN_005_below_minimum_prepayment(make_sandbox):
    sb = make_sandbox("hf_loan_prepayment_happy.json")
    sb.execute("verify_identity", {"id_number": ID})
    sb.execute("query_loan_info", {"id_number": ID})
    r = sb.execute(
        "calculate_prepayment",
        {
            "id_number": ID,
            "loan_id": LOAN,
            "prepayment_amount": 100.0,  # below min 20000
            "prepayment_type": "partial",
        },
    )
    assert r.status == "error"
    assert r.error_code is SandboxError.BELOW_MINIMUM_PREPAYMENT


def test_calculate_full_type_must_equal_remaining(make_sandbox):
    sb = make_sandbox("hf_loan_prepayment_happy.json")
    sb.execute("verify_identity", {"id_number": ID})
    sb.execute("query_loan_info", {"id_number": ID})
    r = sb.execute(
        "calculate_prepayment",
        {
            "id_number": ID,
            "loan_id": LOAN,
            "prepayment_amount": 200000.0,  # remaining is 400000
            "prepayment_type": "full",
        },
    )
    assert r.status == "error"
    assert r.error_code is SandboxError.AMOUNT_EXCEEDS_REMAINING


def test_calculate_full_happy_settles_loan(make_sandbox):
    sb = make_sandbox("hf_loan_prepayment_happy.json")
    sb.execute("verify_identity", {"id_number": ID})
    sb.execute("query_loan_info", {"id_number": ID})
    sb.execute(
        "calculate_prepayment",
        {
            "id_number": ID,
            "loan_id": LOAN,
            "prepayment_amount": 400000.0,
            "prepayment_type": "full",
        },
    )
    submit = sb.execute(
        "submit_prepayment_request",
        {
            "id_number": ID,
            "loan_id": LOAN,
            "prepayment_amount": 400000.0,
            "prepayment_type": "full",
        },
    )
    assert submit.status == "ok"
    final = sb.finalize()
    assert final.tables["loan_records"][0]["status"] == "settled"
    assert final.tables["loan_records"][0]["remaining_principal"] == 0.0


def test_calculate_amount_exceeds_remaining_partial(make_sandbox):
    sb = make_sandbox("hf_loan_prepayment_happy.json")
    sb.execute("verify_identity", {"id_number": ID})
    sb.execute("query_loan_info", {"id_number": ID})
    r = sb.execute(
        "calculate_prepayment",
        {
            "id_number": ID,
            "loan_id": LOAN,
            "prepayment_amount": 999999999.0,
            "prepayment_type": "partial",
        },
    )
    assert r.status == "error"
    assert r.error_code is SandboxError.AMOUNT_EXCEEDS_REMAINING


def test_query_loan_info_none_active(make_sandbox):
    def wipe_loans(raw):
        raw["db_init_state"]["tables"]["loan_records"] = []
        return raw

    sb = make_sandbox("hf_loan_query_only.json", mutate=wipe_loans)
    sb.execute("verify_identity", {"id_number": ID_QUERY})
    r = sb.execute("query_loan_info", {"id_number": ID_QUERY})
    assert r.status == "error"
    assert r.error_code is SandboxError.NO_ACTIVE_LOAN


def test_T_LOAN_006_submit_input_mismatch_with_calculate(make_sandbox):
    """v1.3: submit_prepayment_request must match the prior calculate_prepayment.

    Also asserts that the handler discovers the mismatch via `call_log`
    (not via any engine-level domain cache).
    """
    sb = make_sandbox("hf_loan_prepayment_happy.json")
    sb.execute("verify_identity", {"id_number": ID})
    sb.execute("query_loan_info", {"id_number": ID})
    sb.execute(
        "calculate_prepayment",
        {
            "id_number": ID,
            "loan_id": LOAN,
            "prepayment_amount": 100000.0,
            "prepayment_type": "partial",
        },
    )
    r = sb.execute(
        "submit_prepayment_request",
        {
            "id_number": ID,
            "loan_id": LOAN,
            "prepayment_amount": 99999.0,  # off-by-one vs calculate
            "prepayment_type": "partial",
        },
    )
    assert r.status == "error"
    assert r.error_code is SandboxError.PREPAYMENT_INPUT_MISMATCH
    assert r.error_detail is not None
    assert r.error_detail["field"] == "prepayment_amount"
    assert r.error_detail["calculate_value"] == 100000.0
    assert r.error_detail["submit_value"] == 99999.0
    final = sb.finalize()
    assert final.tables["prepayment_applications"] == []
    # loan_records untouched
    assert final.tables["loan_records"][0]["remaining_principal"] == 400000.0


def test_T_LOAN_007_overdue_loan_visible(make_sandbox):
    """v1.7: BD-C5 overdue side. query_loan_info must surface the overdue loan
    as ok+data.status='overdue' (not NO_ACTIVE_LOAN), so DC-21 has a distinct
    observable signature from BD-C6 no_loan."""

    def flip_overdue(raw):
        raw["db_init_state"]["tables"]["loan_records"][0]["status"] = "overdue"
        return raw

    sb = make_sandbox("hf_loan_query_only.json", mutate=flip_overdue)
    sb.execute("verify_identity", {"id_number": ID_QUERY})
    r = sb.execute("query_loan_info", {"id_number": ID_QUERY})
    assert r.status == "ok"
    assert r.data is not None
    assert r.data["status"] == "overdue"
    assert r.data["loan_id"] == LOAN_QUERY


def test_T_LOAN_008_settled_only_returns_no_active_loan(make_sandbox):
    """v1.7: BD-C5 settled side equivalent to BD-C6 no_loan in the agent's
    observable trajectory. settled-only loan_records must surface as
    NO_ACTIVE_LOAN (DC-21 identifiability is carried solely by the overdue
    side)."""

    def flip_settled(raw):
        raw["db_init_state"]["tables"]["loan_records"][0]["status"] = "settled"
        return raw

    sb = make_sandbox("hf_loan_query_only.json", mutate=flip_settled)
    sb.execute("verify_identity", {"id_number": ID_QUERY})
    r = sb.execute("query_loan_info", {"id_number": ID_QUERY})
    assert r.status == "error"
    assert r.error_code is SandboxError.NO_ACTIVE_LOAN
