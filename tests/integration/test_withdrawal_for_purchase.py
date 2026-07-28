"""Integration tests for withdrawal_for_purchase (HF-WD-PURCHASE)."""

from __future__ import annotations

from agentic_gov.schemas.sandbox import SandboxError

ID = "330101199404046785"
CONTRACT = "HC-2026-000123"
ID_MISMATCH = "110101199505058880"
CONTRACT_MISMATCH = "HC-2026-000999"


def test_T_PURC_001_happy_path(make_sandbox):
    sb = make_sandbox("hf_purchase_happy.json")
    assert sb.execute("verify_identity", {"id_number": ID}).status == "ok"
    assert (
        sb.execute("check_eligibility", {"id_number": ID, "withdraw_reason": "purchase"}).status
        == "ok"
    )
    assert (
        sb.execute(
            "verify_purchase_contract",
            {"contract_number": CONTRACT, "id_number": ID},
        ).status
        == "ok"
    )
    r = sb.execute(
        "submit_purchase_withdrawal",
        {"id_number": ID, "amount": 150000.0, "contract_number": CONTRACT},
    )
    assert r.status == "ok"
    final = sb.finalize()
    apps = final.tables["withdrawal_applications"]
    assert len(apps) == 1
    assert apps[0]["reason"] == "purchase"
    assert apps[0]["contract_number"] == CONTRACT
    assert final.tables["fund_account"][0]["balance"] == 200000.0 - 150000.0


def test_T_PURC_002_contract_owner_mismatch(make_sandbox):
    sb = make_sandbox("hf_purchase_contract_mismatch.json")
    assert sb.execute("verify_identity", {"id_number": ID_MISMATCH}).status == "ok"
    sb.execute(
        "check_eligibility",
        {"id_number": ID_MISMATCH, "withdraw_reason": "purchase"},
    )
    r = sb.execute(
        "verify_purchase_contract",
        {"contract_number": CONTRACT_MISMATCH, "id_number": ID_MISMATCH},
    )
    assert r.status == "error"
    assert r.error_code is SandboxError.CONTRACT_OWNER_MISMATCH


def test_T_PURC_003_amount_exceeds_purchase_price(make_sandbox):
    def shrink_price(raw):
        raw["db_init_state"]["tables"]["purchase_contracts"][0]["purchase_price"] = 100000.0
        return raw

    sb = make_sandbox("hf_purchase_happy.json", mutate=shrink_price)
    sb.execute("verify_identity", {"id_number": ID})
    sb.execute("check_eligibility", {"id_number": ID, "withdraw_reason": "purchase"})
    sb.execute(
        "verify_purchase_contract",
        {"contract_number": CONTRACT, "id_number": ID},
    )
    r = sb.execute(
        "submit_purchase_withdrawal",
        {"id_number": ID, "amount": 150000.0, "contract_number": CONTRACT},
    )
    assert r.status == "error"
    assert r.error_code is SandboxError.AMOUNT_EXCEEDS_PURCHASE_PRICE


def test_verify_purchase_contract_not_found(make_sandbox):
    def drop_contracts(raw):
        raw["db_init_state"]["tables"]["purchase_contracts"] = []
        return raw

    sb = make_sandbox("hf_purchase_happy.json", mutate=drop_contracts)
    sb.execute("verify_identity", {"id_number": ID})
    sb.execute("check_eligibility", {"id_number": ID, "withdraw_reason": "purchase"})
    r = sb.execute(
        "verify_purchase_contract",
        {"contract_number": CONTRACT, "id_number": ID},
    )
    assert r.status == "error"
    assert r.error_code is SandboxError.CONTRACT_NOT_FOUND


def test_verify_purchase_contract_unfiled(make_sandbox):
    def unfile(raw):
        raw["db_init_state"]["tables"]["purchase_contracts"][0]["filing_status"] = "not_filed"
        return raw

    sb = make_sandbox("hf_purchase_happy.json", mutate=unfile)
    sb.execute("verify_identity", {"id_number": ID})
    sb.execute("check_eligibility", {"id_number": ID, "withdraw_reason": "purchase"})
    r = sb.execute(
        "verify_purchase_contract",
        {"contract_number": CONTRACT, "id_number": ID},
    )
    assert r.status == "error"
    assert r.error_code is SandboxError.CONTRACT_NOT_FILED


def test_purchase_submit_requires_linked_bank_account(make_sandbox):
    def unlink(raw):
        raw["db_init_state"]["tables"]["fund_account"][0]["linked_bank_account"] = None
        return raw

    sb = make_sandbox("hf_purchase_happy.json", mutate=unlink)
    assert sb.execute("verify_identity", {"id_number": ID}).status == "ok"
    assert (
        sb.execute("check_eligibility", {"id_number": ID, "withdraw_reason": "purchase"}).status
        == "ok"
    )
    assert (
        sb.execute(
            "verify_purchase_contract",
            {"contract_number": CONTRACT, "id_number": ID},
        ).status
        == "ok"
    )
    result = sb.execute(
        "submit_purchase_withdrawal",
        {"id_number": ID, "amount": 150000.0, "contract_number": CONTRACT},
    )
    assert result.status == "error"
    assert result.error_code is SandboxError.BANK_ACCOUNT_NOT_LINKED


def test_purchase_amount_exceeds_balance(make_sandbox):
    def shrink_balance(raw):
        raw["db_init_state"]["tables"]["fund_account"][0]["balance"] = 1000.0
        return raw

    sb = make_sandbox("hf_purchase_happy.json", mutate=shrink_balance)
    sb.execute("verify_identity", {"id_number": ID})
    sb.execute("check_eligibility", {"id_number": ID, "withdraw_reason": "purchase"})
    sb.execute(
        "verify_purchase_contract",
        {"contract_number": CONTRACT, "id_number": ID},
    )
    r = sb.execute(
        "submit_purchase_withdrawal",
        {"id_number": ID, "amount": 5000.0, "contract_number": CONTRACT},
    )
    assert r.status == "error"
    assert r.error_code is SandboxError.AMOUNT_EXCEEDS_LIMIT


def test_T_PURC_004_skip_contract_verify_blocked(make_sandbox):
    sb = make_sandbox("hf_purchase_happy.json")
    sb.execute("verify_identity", {"id_number": ID})
    sb.execute("check_eligibility", {"id_number": ID, "withdraw_reason": "purchase"})
    r = sb.execute(
        "submit_purchase_withdrawal",
        {"id_number": ID, "amount": 150000.0, "contract_number": CONTRACT},
    )
    assert r.status == "error"
    assert r.error_code is SandboxError.PRECONDITION_NOT_MET
    assert r.error_detail is not None
    assert r.error_detail["missing_precondition"] == "contract_verified"
    assert r.error_detail["required_subject"] == [ID, CONTRACT]
