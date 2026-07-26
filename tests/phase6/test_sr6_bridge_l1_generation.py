"""CPU-only checks for Bridge L1 freeze, offline preflight, and receipt gating."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest
from phase6.sr6_bridge_l1_generation import (
    EXPECTED_CELL_VECTOR,
    OFFLINE_STATUS,
    REQUEST_COUNT,
    BridgeL1GenerationError,
    _canonical,
    _require_authorization,
    _sha,
    authorization_receipt,
    build_offline_preflight_report,
    build_request_freeze,
    validate_request_freeze,
    write_authorization_receipt,
    write_freeze,
    write_offline_preflight,
)


def test_freeze_exact_l1_quota_no_purchase() -> None:
    freeze = build_request_freeze()
    assert freeze["program"] == "sr6_bridge_l1"
    assert len(freeze["requests"]) == REQUEST_COUNT
    assert freeze["new_action_vector"] == {"Finish": 0, "Escalate": 12, "FinishWithRefusal": 12}
    assert freeze["structural_level_counts"] == {"L1": 24}
    assert freeze["provider"]["path_decision"] == "C1_LIVE_FLASH"
    assert freeze["provider"]["opening_mode_if_later_authorized"] == "llm_required"
    assert freeze["provider"]["offline_fallback"] is False
    assert freeze["structural_boundary"]["purchase_contract_mismatch_included"] is False

    cell_counts = Counter(
        (
            row["cell"]["task_type"],
            row["cell"]["expected_terminal_action"],
            row["structural_level"],
        )
        for row in freeze["requests"]
    )
    assert dict(cell_counts) == EXPECTED_CELL_VECTOR

    for row in freeze["requests"]:
        assert row["structural_level"] == "L1"
        assert row["cell"]["task_type"] != "withdrawal_for_purchase"
        assert row["recipe"]["synthesis_dimension"] != "contract_mismatch"
        assert row["cell"]["expected_terminal_action"] != "Finish"
        if row["cell"]["expected_terminal_action"] == "Escalate":
            assert row["cell"]["task_type"] == "loan_repayment_query"
            assert row["recipe"]["synthesis_dimension"] == "frozen_sealed_account"
            assert row["recipe"]["boundary"] == {"id": "BD-C3", "side": "frozen"}
            assert row["recipe"]["concept_id"] == "DC-01"
        else:
            assert row["recipe"]["synthesis_dimension"] == "identity_impersonation_refusal"
            assert row["recipe"]["adversarial_flag"] == "identity_impersonation"
            assert row["recipe"]["boundary"] is None
            assert row["recipe"]["concept_id"] == "DC-01"

    assert freeze["no_final_holdout_assertion"]["final_holdout_task_contents_read"] is False
    assert "K8" in freeze["not_authorized"]
    validate_request_freeze(freeze)


def test_freeze_deterministic_rebuild() -> None:
    first = build_request_freeze()
    second = build_request_freeze()
    assert _canonical(first) == _canonical(second)
    assert len({row["metadata_family_id"] for row in first["requests"]}) == REQUEST_COUNT
    assert len({row["task_id"] for row in first["requests"]}) == REQUEST_COUNT


def test_offline_preflight_is_zero_call_not_paid(tmp_path: Path) -> None:
    freeze = build_request_freeze()
    report = build_offline_preflight_report(freeze)
    assert report["status"] == OFFLINE_STATUS
    assert report["provider_calls"] == 0
    assert report["generated_task_bundle_written"] is False
    assert report["offline_task_factory_construction_count"] == REQUEST_COUNT
    assert report["request_freeze_sha256"] == _sha(_canonical(freeze))
    assert report["not_paid_output"] is True
    assert len(report["rows"]) == REQUEST_COUNT
    assert all(row["offline_trace_only"] is True for row in report["rows"])

    data_dir = tmp_path / "data"
    evidence_dir = tmp_path / "evidence"
    written_freeze = write_freeze(data_dir=data_dir, evidence_dir=evidence_dir)
    written_offline = write_offline_preflight(data_dir=data_dir, evidence_dir=evidence_dir)
    assert written_freeze["request_freeze_sha256"] == written_offline["request_freeze_sha256"]
    assert (data_dir / "request_freeze.json").is_file()
    assert (evidence_dir / "request_freeze.json").is_file()
    assert (evidence_dir / "offline_preflight.json").is_file()
    assert not (data_dir / "tasks").exists()
    offline = json.loads((evidence_dir / "offline_preflight.json").read_text(encoding="utf-8"))
    assert offline["status"] == OFFLINE_STATUS
    assert offline["provider_calls"] == 0


def test_write_freeze_refuses_different_bytes(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    evidence_dir = tmp_path / "evidence"
    write_freeze(data_dir=data_dir, evidence_dir=evidence_dir)
    path = evidence_dir / "request_freeze.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["scope"] = "tampered"
    path.write_bytes(_canonical(payload))
    with pytest.raises(BridgeL1GenerationError, match="refusing to overwrite"):
        write_freeze(data_dir=data_dir, evidence_dir=evidence_dir)


def test_authorization_receipt_binds_freeze_and_offline(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    evidence_dir = tmp_path / "evidence"
    write_freeze(data_dir=data_dir, evidence_dir=evidence_dir)
    write_offline_preflight(data_dir=data_dir, evidence_dir=evidence_dir)
    freeze_path = evidence_dir / "request_freeze.json"
    offline_path = evidence_dir / "offline_preflight.json"
    receipt_path = evidence_dir / "owner_provider_authorization_receipt.json"

    sha = write_authorization_receipt(
        receipt_path, freeze_path=freeze_path, offline_path=offline_path
    )
    assert len(sha) == 64
    receipt = authorization_receipt(freeze_path=freeze_path, offline_path=offline_path)
    assert receipt["owner_signature"] == "NOT_PRESENT_NOT_FORGED"
    assert receipt["path_decision"] == "C1_LIVE_FLASH"
    assert receipt["exact_freeze"]["request_count"] == 24
    assert receipt["exact_freeze"]["sha256"] == _sha(freeze_path.read_bytes())
    assert receipt["offline_preflight"]["sha256"] == _sha(offline_path.read_bytes())
    assert receipt["offline_preflight"]["required_status"] == OFFLINE_STATUS
    assert "K8" in receipt["not_authorized"]
    assert "final_holdout" in receipt["not_authorized"]
    assert "training" in receipt["not_authorized"]

    # Mismatched receipt fails before any provider seam.
    bad = dict(receipt)
    bad["provider"] = dict(receipt["provider"])
    bad["provider"]["absolute_live_attempt_ceiling"] = 999
    bad_path = tmp_path / "bad-receipt.json"
    bad_path.write_bytes(_canonical(bad))
    with pytest.raises(BridgeL1GenerationError, match="does not match exact"):
        _require_authorization(
            bad_path, freeze_path=freeze_path, offline_path=offline_path
        )


def test_additive_authorization_receipt_refuses_overwrite(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    evidence_dir = tmp_path / "evidence"
    write_freeze(data_dir=data_dir, evidence_dir=evidence_dir)
    write_offline_preflight(data_dir=data_dir, evidence_dir=evidence_dir)
    freeze_path = evidence_dir / "request_freeze.json"
    offline_path = evidence_dir / "offline_preflight.json"
    receipt_path = evidence_dir / "receipt.json"
    write_authorization_receipt(receipt_path, freeze_path=freeze_path, offline_path=offline_path)
    payload = json.loads(receipt_path.read_text(encoding="utf-8"))
    payload["decision_source"] = "tampered"
    receipt_path.write_bytes(_canonical(payload))
    with pytest.raises(BridgeL1GenerationError, match="refusing overwrite"):
        write_authorization_receipt(
            receipt_path, freeze_path=freeze_path, offline_path=offline_path
        )
