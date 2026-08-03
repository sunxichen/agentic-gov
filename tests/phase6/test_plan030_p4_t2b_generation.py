"""Focused tests for Plan 030 P4-T2B live disclosure generation."""

from __future__ import annotations

import json
import re
from pathlib import Path

import phase6.plan030_p4_t2b_generation as gen
import phase6.plan030_p4_t2b_no_active_loan as t2b
import pytest
from phase6.plan030_p4_contract import canonical, sha256_bytes

from agentic_gov.task_factory.expression import LlmOpeningResponse


def _stub_provider(prompt: str) -> LlmOpeningResponse:
    """Single-sentence live-style opening that satisfies reveal checks."""

    match = re.search(r"\b(\d{17}[\dXx])\b", prompt)
    id_number = match.group(1) if match else "110101199001011234"
    digest = sha256_bytes(prompt.encode("utf-8"))[:8]
    text = f"你好我想咨询公积金贷款还款，我的身份证号是{id_number}，备注{digest}"
    return LlmOpeningResponse(
        text=text,
        model=gen.EXPECTED_MODEL,
        prompt_tokens=12,
        completion_tokens=8,
        total_tokens=20,
    )


def _authorized_receipt(tmp_path: Path) -> Path:
    freeze = t2b.build_freeze_payload()
    content = t2b.build_owner_generation_receipt_content(
        freeze=freeze,
        owner_decision_id="TEST-T2B-AUTH",
        decision_source="unit-test",
        decision_recorded_by="pytest",
    )
    path = tmp_path / "owner_generation_receipt.json"
    path.write_bytes(canonical(content))
    return path


def test_require_authorization_matches_repo_receipt() -> None:
    receipt = gen.require_authorization()
    assert receipt["status"] == t2b.AUTHORIZED_STATUS
    assert receipt["exact_bindings"]["target_rows"] == 24
    digest = sha256_bytes(Path(t2b.DEFAULT_OWNER_RECEIPT_PATH).read_bytes())
    assert digest == "bb7cb59045614b9e4638e85f808f9d6608777645e8bbf40efa726e8abdab012f"


def test_fail_closed_without_receipt(tmp_path: Path) -> None:
    missing = tmp_path / "missing.json"
    with pytest.raises(t2b.P4T2BError, match="owner generation receipt missing"):
        gen.require_authorization(missing)


def test_template_receipt_rejected(tmp_path: Path) -> None:
    freeze = t2b.build_freeze_payload()
    template = t2b.build_owner_receipt_template(
        freeze=freeze, provider_gate=t2b.build_provider_gate()
    )
    path = tmp_path / "owner_generation_receipt.json"
    path.write_bytes(canonical(template))
    with pytest.raises(t2b.P4T2BError, match="template"):
        gen.require_authorization(path, freeze=freeze)


def test_refuse_nonempty_destination(tmp_path: Path) -> None:
    receipt = _authorized_receipt(tmp_path)
    data_dir = tmp_path / "gen_data"
    evidence_dir = tmp_path / "gen_ev"
    data_dir.mkdir()
    (data_dir / "stale.txt").write_text("nope", encoding="utf-8")
    with pytest.raises(gen.P4T2BGenerationError, match="nonempty live destination"):
        gen.execute_live_generation(
            receipt_path=receipt,
            data_dir=data_dir,
            evidence_dir=evidence_dir,
            skip_dotenv=True,
            provider_call=_stub_provider,
        )


def test_disclosure_body_contains_both_concepts() -> None:
    body = gen._terminal_disclosure_body(reason="no_active_loan")
    assert "result_or_next_step" in body or ("办理结果" in body and "下一步" in body)
    assert "loan_info_data_freshness" in body or "数据时效" in body or "实时查询" in body
    check = t2b.validate_disclosure_terminal_contract(
        terminal="FinishWithRefusal",
        tool_events=[{"tool": "query_loan_info", "expect_code": "NO_ACTIVE_LOAN"}],
        terminal_body=body,
    )
    assert check["ok"] is True


def test_stub_live_generation_24_accepted(tmp_path: Path) -> None:
    receipt = _authorized_receipt(tmp_path)
    data_dir = tmp_path / "plan030_p4_t2b_generated_v1"
    evidence_dir = tmp_path / "plan030_p4_t2b_generation_evidence"
    result = gen.execute_live_generation(
        receipt_path=receipt,
        data_dir=data_dir,
        evidence_dir=evidence_dir,
        skip_dotenv=True,
        provider_call=_stub_provider,
        run_id="TEST-RUN-T2B",
    )
    assert result["status"] == "PASS_24_ACCEPTED"
    assert result["accepted_rows"] == 24
    assert 1 <= result["provider_calls"] <= 72
    assert result["model"] == "deepseek-v4-flash"

    lines = [
        ln
        for ln in (data_dir / "accepted_rows.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert len(lines) == 24
    rows = [json.loads(ln) for ln in lines]
    slots = t2b.build_slot_table()
    for row, slot in zip(rows, slots, strict=True):
        assert row["task_id"] == slot["task_id"]
        assert row["semantic_family_id"] == "no_active_loan"
        assert row["terminal_action"] == "FinishWithRefusal"
        assert row["disclosure_check"]["ok"] is True
        assert row["s0_entailment"]["ok"] is True
        assert row["no_write_verified"] is True
        assert row["golden_verified"] is True
        assert row["provider"]["model"] == "deepseek-v4-flash"

    ledger = [
        ln
        for ln in (evidence_dir / "provider_call_ledger.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if ln.strip()
    ]
    assert len(ledger) == result["provider_calls"]
    for line in ledger:
        entry = json.loads(line)
        assert entry["model_observed"] == "deepseek-v4-flash"
        assert "secret" not in json.dumps(entry).lower() or entry.get("secret_redaction")

    attempts = [
        ln
        for ln in (evidence_dir / "target_attempt_ledger.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if ln.strip()
    ]
    assert len(attempts) >= 24
    assert any(json.loads(a)["outcome"] == "ACCEPTED" for a in attempts)

    verified = gen.verify_generation(
        data_dir=data_dir, evidence_dir=evidence_dir, receipt_path=receipt
    )
    assert verified["status"] == "PASS"
    assert verified["accepted_rows"] == 24

    # Second publish must refuse nonempty destination.
    with pytest.raises(gen.P4T2BGenerationError, match="nonempty"):
        gen.execute_live_generation(
            receipt_path=receipt,
            data_dir=data_dir,
            evidence_dir=evidence_dir,
            skip_dotenv=True,
            provider_call=_stub_provider,
        )


def test_model_mismatch_fail_closed(tmp_path: Path) -> None:
    receipt = _authorized_receipt(tmp_path)
    data_dir = tmp_path / "data"
    evidence_dir = tmp_path / "ev"

    def bad_model(prompt: str) -> LlmOpeningResponse:
        return LlmOpeningResponse(
            text="hello",
            model="not-the-model",
            prompt_tokens=1,
            completion_tokens=1,
            total_tokens=2,
        )

    with pytest.raises(gen.P4T2BGenerationError, match="observed_model_mismatch"):
        gen.execute_live_generation(
            receipt_path=receipt,
            data_dir=data_dir,
            evidence_dir=evidence_dir,
            skip_dotenv=True,
            provider_call=bad_model,
        )
    # No accepted rows published.
    assert not (data_dir / "accepted_rows.jsonl").exists()


# ---------------------------------------------------------------------------
# Cross-run cumulative attempt accounting (CPU remediation)
# ---------------------------------------------------------------------------


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gen._jsonl_bytes(rows))


def test_aggregate_cross_run_attempts_detects_slot_cap_violation(tmp_path: Path) -> None:
    fail = tmp_path / "fail" / "target_attempt_ledger.jsonl"
    ok = tmp_path / "ok" / "target_attempt_ledger.jsonl"
    _write_jsonl(
        fail,
        [
            {
                "slot_id": "p4t2b_slot_00",
                "task_id": "p4t2b_no_active_loan_00",
                "request_id": "p4t2b_req_00",
                "ordinal": 0,
                "run_id": "RUN-FAIL",
                "outcome": "ACCEPTED",
                "provider_calls_before": 0,
                "provider_calls_after": 1,
                "provider_calls_used": 1,
                "attempt_index": 1,
            },
            {
                "slot_id": "p4t2b_slot_01",
                "task_id": "p4t2b_no_active_loan_01",
                "request_id": "p4t2b_req_01",
                "ordinal": 1,
                "run_id": "RUN-FAIL",
                "outcome": "ACCEPTED",
                "provider_calls_before": 1,
                "provider_calls_after": 2,
                "provider_calls_used": 1,
                "attempt_index": 1,
            },
            {
                "slot_id": "p4t2b_slot_02",
                "task_id": "p4t2b_no_active_loan_02",
                "request_id": "p4t2b_req_02",
                "ordinal": 2,
                "run_id": "RUN-FAIL",
                "outcome": "REJECTED",
                "provider_calls_before": 2,
                "provider_calls_after": 5,
                "provider_calls_used": 3,
                "attempt_index": 1,
            },
        ],
    )
    success_rows = []
    for i in range(24):
        success_rows.append(
            {
                "slot_id": f"p4t2b_slot_{i:02d}",
                "task_id": f"p4t2b_no_active_loan_{i:02d}",
                "request_id": f"p4t2b_req_{i:02d}",
                "ordinal": i,
                "run_id": "RUN-OK",
                "outcome": "ACCEPTED",
                "provider_calls_before": i,
                "provider_calls_after": i + 1,
                "provider_calls_used": 1,
                "attempt_index": 1,
            }
        )
    _write_jsonl(ok, success_rows)

    accounting = gen.aggregate_cross_run_attempts(
        [("fail", fail), ("success", ok)],
        max_attempts_per_request=3,
    )
    assert accounting["total_provider_calls"] == 29
    assert accounting["per_slot_provider_calls"]["p4t2b_slot_02"] == 4
    assert accounting["attempt_cap_violation"] is True
    assert "p4t2b_slot_02" in accounting["violating_slots"]
    assert accounting["violating_slots"]["p4t2b_slot_02"]["excess"] == 1
    # Slots 00/01 are cumulative 2 (fail 1 + success 1) — within cap.
    assert accounting["per_slot_provider_calls"]["p4t2b_slot_00"] == 2
    assert accounting["per_slot_provider_calls"]["p4t2b_slot_01"] == 2


def test_evaluate_admission_not_admitted_on_cap_violation() -> None:
    accounting = {
        "total_provider_calls": 29,
        "violating_slots": {
            "p4t2b_slot_02": {
                "provider_calls": 4,
                "max_allowed": 3,
                "excess": 1,
                "run_ids": ["RUN-FAIL", "RUN-OK"],
            }
        },
        "attempt_cap_violation": True,
    }
    decision = gen.evaluate_admission_from_cross_run(accounting)
    assert decision["admission_status"] == gen.ADMISSION_STATUS_NOT_ADMITTED
    assert decision["admitted_to_train"] is False
    assert decision["quarantine_required"] is True
    assert decision["total_provider_calls"] == 29


def test_evaluate_admission_admitted_when_within_caps() -> None:
    accounting = {
        "total_provider_calls": 24,
        "violating_slots": {},
        "attempt_cap_violation": False,
    }
    decision = gen.evaluate_admission_from_cross_run(accounting)
    assert decision["admission_status"] == gen.ADMISSION_STATUS_ADMITTED
    assert decision["admitted_to_train"] is True
    assert decision["quarantine_required"] is False


def test_live_accounting_remediation_artifacts_if_present() -> None:
    """When fail + success ledgers exist, remediation classifies set not admitted."""
    fail_dir = gen.DEFAULT_PRIOR_FAIL_EVIDENCE_DIR
    evidence_dir = gen.DEFAULT_EVIDENCE_DIR
    data_dir = gen.DEFAULT_DATA_DIR
    if not (fail_dir / "provider_call_ledger.jsonl").is_file():
        pytest.skip("prior fail ledger not present")
    if not (evidence_dir / "provider_call_ledger.jsonl").is_file():
        pytest.skip("success generation evidence not present")

    # Pure aggregate against live ledgers (no writes).
    accounting = gen.aggregate_cross_run_attempts(
        [
            ("prior_fail", fail_dir / "target_attempt_ledger.jsonl"),
            ("success", evidence_dir / "target_attempt_ledger.jsonl"),
        ]
    )
    assert accounting["total_provider_calls"] == 29
    assert accounting["per_slot_provider_calls"]["p4t2b_slot_02"] == 4
    assert accounting["attempt_cap_violation"] is True

    decision = gen.evaluate_admission_from_cross_run(accounting)
    assert decision["admission_status"] == "NOT_ADMITTED_ATTEMPT_CAP_VIOLATION"

    # If remediation already written, verify integrity + historical pin.
    if (evidence_dir / "admission_decision.json").is_file():
        verified = gen.verify_accounting_remediation(
            data_dir=data_dir, evidence_dir=evidence_dir, prior_fail_dir=fail_dir
        )
        assert verified["status"] == "PASS_ACCOUNTING_REMEDIATION"
        assert verified["total_provider_calls"] == 29
        assert verified["quarantined_rows"] == 24
        # Accepted rows bytes must still match published hash.
        assert (
            gen.file_sha256(data_dir / "accepted_rows.jsonl")
            == "42a7b9dd2aabbb5d3a7cc0e18fb2c72f91c5225be7551f9d4156daa06a9350f2"
        )
