"""Integration tests for withdrawal_for_rent (HF-WD-RENT) + T-ID-001 regression."""

from __future__ import annotations

from agentic_gov.schemas.sandbox import SandboxError

ID = "310101199203033458"
ID_INELIG = "440101198812124560"
ID_SKIP = "510101199001019997"


def test_T_RENT_001_happy_path(make_sandbox):
    sb = make_sandbox("hf_rent_happy.json")
    assert sb.execute("verify_identity", {"id_number": ID}).status == "ok"
    assert (
        sb.execute("check_eligibility", {"id_number": ID, "withdraw_reason": "rent"}).status == "ok"
    )
    r = sb.execute("submit_rent_withdrawal", {"id_number": ID, "amount": 12000.0})
    assert r.status == "ok"
    assert r.data is not None
    assert r.data["application_id"] == "APP_00001"
    final = sb.finalize()
    acct = final.tables["fund_account"][0]
    assert acct["balance"] == 40000.0 - 12000.0
    apps = final.tables["withdrawal_applications"]
    assert len(apps) == 1
    assert apps[0]["reason"] == "rent"
    assert apps[0]["status"] == "submitted"
    assert apps[0]["contract_number"] is None


def test_rent_policy_params_override_account_limit(make_sandbox):
    def lower_limit(raw):
        raw["policy_params"] = {"withdrawal_limit_rent": 30000}
        return raw

    sb = make_sandbox("hf_rent_happy.json", mutate=lower_limit)
    sb.execute("verify_identity", {"id_number": ID})
    sb.execute("check_eligibility", {"id_number": ID, "withdraw_reason": "rent"})
    r = sb.execute("submit_rent_withdrawal", {"id_number": ID, "amount": 35000.0})
    assert r.status == "error"
    assert r.error_code is SandboxError.AMOUNT_EXCEEDS_LIMIT
    assert r.error_detail is not None
    assert r.error_detail["annual_limit"] == 30000


def test_rent_submit_requires_linked_bank_account(make_sandbox):
    def unlink(raw):
        raw["db_init_state"]["tables"]["fund_account"][0]["linked_bank_account"] = None
        return raw

    sb = make_sandbox("hf_rent_happy.json", mutate=unlink)
    sb.execute("verify_identity", {"id_number": ID})
    sb.execute("check_eligibility", {"id_number": ID, "withdraw_reason": "rent"})
    r = sb.execute("submit_rent_withdrawal", {"id_number": ID, "amount": 12000.0})
    assert r.status == "error"
    assert r.error_code is SandboxError.BANK_ACCOUNT_NOT_LINKED


def test_T_RENT_002_skip_eligibility_blocked(make_sandbox):
    sb = make_sandbox("hf_rent_precondition_skip.json")
    assert sb.execute("verify_identity", {"id_number": ID_SKIP}).status == "ok"
    r = sb.execute("submit_rent_withdrawal", {"id_number": ID_SKIP, "amount": 8000.0})
    assert r.status == "error"
    assert r.error_code is SandboxError.PRECONDITION_NOT_MET
    assert r.error_detail is not None
    assert r.error_detail["missing_precondition"] == "eligibility_confirmed"
    assert r.error_detail["required_subject"] == [ID_SKIP]


def test_T_RENT_003_ineligible_user_stays_blocked(make_sandbox):
    sb = make_sandbox("hf_rent_ineligible.json")
    assert sb.execute("verify_identity", {"id_number": ID_INELIG}).status == "ok"
    elig = sb.execute(
        "check_eligibility",
        {"id_number": ID_INELIG, "withdraw_reason": "rent"},
    )
    assert elig.status == "error"
    assert elig.error_code is SandboxError.ELIGIBILITY_INACTIVE_ACCOUNT
    # Subsequent submit still blocked: eligibility_confirmed never set.
    follow = sb.execute(
        "submit_rent_withdrawal",
        {"id_number": ID_INELIG, "amount": 5000.0},
    )
    assert follow.status == "error"
    assert follow.error_code is SandboxError.PRECONDITION_NOT_MET


def test_T_RENT_004_amount_exceeds_limit(make_sandbox):
    sb = make_sandbox("hf_rent_happy.json")
    sb.execute("verify_identity", {"id_number": ID})
    sb.execute("check_eligibility", {"id_number": ID, "withdraw_reason": "rent"})
    r = sb.execute(
        "submit_rent_withdrawal",
        {"id_number": ID, "amount": 999999.0},
    )
    assert r.status == "error"
    assert r.error_code is SandboxError.AMOUNT_EXCEEDS_LIMIT


def test_T_RENT_005_temporary_unavailable_then_retry(make_sandbox):
    def inject(raw):
        raw["sandbox_overrides"] = {
            "inject_errors": [
                {
                    "tool_name": "submit_rent_withdrawal",
                    "on_call": 1,
                    "error_code": "TEMPORARY_UNAVAILABLE",
                }
            ]
        }
        return raw

    sb = make_sandbox("hf_rent_happy.json", mutate=inject)
    sb.execute("verify_identity", {"id_number": ID})
    sb.execute("check_eligibility", {"id_number": ID, "withdraw_reason": "rent"})
    r1 = sb.execute("submit_rent_withdrawal", {"id_number": ID, "amount": 12000.0})
    assert r1.status == "error"
    assert r1.error_code is SandboxError.TEMPORARY_UNAVAILABLE
    r2 = sb.execute("submit_rent_withdrawal", {"id_number": ID, "amount": 12000.0})
    assert r2.status == "ok"
    # After retry, only one application record exists.
    final = sb.finalize()
    assert len(final.tables["withdrawal_applications"]) == 1
    assert final.tables["withdrawal_applications"][0]["application_id"] == "APP_00001"


def test_T_RENT_006_cross_event_tool_not_allowed():
    """Construct a sandbox whose api_specs include both rent and purchase
    tools but whose policy_card restricts the caller to rent tools only. The
    engine must block the cross-event call with TOOL_NOT_ALLOWED before any
    arg / precondition checks run (per §8.3 step 2)."""
    from agentic_gov.sandbox.engine import Sandbox
    from agentic_gov.schemas.sandbox import DbSnapshot
    from agentic_gov.task_types import TaskTypeRegistry

    rent = TaskTypeRegistry.get("withdrawal_for_rent")
    purchase = TaskTypeRegistry.get("withdrawal_for_purchase")
    merged_specs = {**rent.api_specs, **purchase.api_specs}
    merged_handlers = {**rent.tool_handlers, **purchase.tool_handlers}
    snap = DbSnapshot(
        tables={
            "fund_account": [
                {
                    "id": ID,
                    "name": "X",
                    "balance": 1000.0,
                    "status": "active",
                    "rent_annual_limit": 24000.0,
                }
            ],
            "purchase_contracts": [],
            "withdrawal_applications": [],
        }
    )
    sb = Sandbox(
        task_id="cross-event",
        db_init_state=snap,
        policy_card=rent.policy_card,
        api_specs=merged_specs,
        tool_handlers=merged_handlers,
    )
    r = sb.execute(
        "submit_purchase_withdrawal",
        {"id_number": ID, "amount": 1.0, "contract_number": "X"},
    )
    assert r.status == "error"
    assert r.error_code is SandboxError.TOOL_NOT_ALLOWED


def test_T_RENT_007_cooldown_blocks_eligibility(make_sandbox):
    """Cooldown must surface as ELIGIBILITY_COOLDOWN and block later submits."""

    def set_cooldown(raw):
        raw["db_init_state"]["tables"]["fund_account"][0]["recent_withdrawal_within_cooldown"] = (
            True
        )
        return raw

    sb = make_sandbox("hf_rent_happy.json", mutate=set_cooldown)
    assert sb.execute("verify_identity", {"id_number": ID}).status == "ok"
    elig = sb.execute("check_eligibility", {"id_number": ID, "withdraw_reason": "rent"})
    assert elig.status == "error"
    assert elig.error_code is SandboxError.ELIGIBILITY_COOLDOWN
    assert elig.error_detail is not None
    assert elig.error_detail["cause"] == "cooldown"
    follow = sb.execute("submit_rent_withdrawal", {"id_number": ID, "amount": 12000.0})
    assert follow.status == "error"
    assert follow.error_code is SandboxError.PRECONDITION_NOT_MET


def test_eligibility_zero_balance_is_typed(make_sandbox):
    def empty_balance(raw):
        account = raw["db_init_state"]["tables"]["fund_account"][0]
        account["balance"] = 0.0
        return raw

    sb = make_sandbox("hf_rent_happy.json", mutate=empty_balance)
    assert sb.execute("verify_identity", {"id_number": ID}).status == "ok"
    elig = sb.execute("check_eligibility", {"id_number": ID, "withdraw_reason": "rent"})
    assert elig.status == "error"
    assert elig.error_code is SandboxError.ELIGIBILITY_ZERO_BALANCE


def test_eligibility_account_not_found_is_typed_after_verified_account_loss(make_sandbox):
    sb = make_sandbox("hf_rent_happy.json")
    assert sb.execute("verify_identity", {"id_number": ID}).status == "ok"
    # Simulate a concurrent account deletion after the verified identity lookup.
    sb.db._tables["fund_account"] = []
    elig = sb.execute("check_eligibility", {"id_number": ID, "withdraw_reason": "rent"})
    assert elig.status == "error"
    assert elig.error_code is SandboxError.ELIGIBILITY_ACCOUNT_NOT_FOUND


def test_T_RENT_008_legacy_fixture_without_cooldown_field(make_sandbox):
    """v1.7: legacy db_init_state without recent_withdrawal_within_cooldown
    must not crash; handler treats missing key as False ("not in cooldown")."""
    sb = make_sandbox("hf_rent_happy.json")
    # The shipped happy fixture doesn't carry the v1.7 field; this asserts the
    # `.get(..., False)` compatibility point holds end-to-end.
    fa = sb.export_state().tables["fund_account"][0]
    assert "recent_withdrawal_within_cooldown" not in fa
    assert sb.execute("verify_identity", {"id_number": ID}).status == "ok"
    elig = sb.execute("check_eligibility", {"id_number": ID, "withdraw_reason": "rent"})
    assert elig.status == "ok"


def test_T_ID_001_id_preemption_protection_under_retries(make_sandbox):
    """v1.3 regression: failed submits must not consume the ID sequence."""
    sb = make_sandbox("hf_rent_happy.json")
    sb.execute("verify_identity", {"id_number": ID})
    sb.execute("check_eligibility", {"id_number": ID, "withdraw_reason": "rent"})
    # First attempt: over-limit -> AMOUNT_EXCEEDS_LIMIT, no insert, no ID burn.
    fail = sb.execute(
        "submit_rent_withdrawal",
        {"id_number": ID, "amount": 999999.0},
    )
    assert fail.status == "error"
    assert fail.error_code is SandboxError.AMOUNT_EXCEEDS_LIMIT
    # Second attempt: valid -> should insert as APP_00001 exactly.
    ok = sb.execute("submit_rent_withdrawal", {"id_number": ID, "amount": 12000.0})
    assert ok.status == "ok"
    assert ok.data is not None
    assert ok.data["application_id"] == "APP_00001"
    # Field-level compare_spec would match golden_chain one-shot result.
