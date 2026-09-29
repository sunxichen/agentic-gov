"""Focused regression tests for the immutable Plan 030 P2 corrected K8 freeze."""

from __future__ import annotations

import json
from collections import Counter
from copy import deepcopy
from pathlib import Path

import phase6.plan030_p2_admission as admission
import phase6.plan030_p2_corrected_membership as membership
import pytest


def _rows() -> list[dict[str, object]]:
    source, _, owner_sha = membership.verify_immutable_inputs()
    return membership.build_disposition_rows(source, owner_sha=owner_sha)


def _rehash(row: dict[str, object]) -> None:
    row["row_self_sha256"] = membership._row_self_hash(row)


def test_exact_corrected_counts_families_and_terminals() -> None:
    rows = _rows()
    assert len(rows) == 76
    partitions = membership._partitions(rows)
    assert len(partitions["admitted_fwr"]) == 24
    assert len(partitions["escalate_anchor"]) == 8
    assert len(partitions["quarantined"]) == 16
    assert len(partitions["eval_reserved"]) == 28
    assert Counter(row["source_trigger_family"] for row in partitions["admitted_fwr"]) == {
        "contract_not_filed": 8,
        "no_active_loan": 8,
        "cooldown": 8,
    }
    assert Counter(row["source_trigger_family"] for row in partitions["escalate_anchor"]) == {
        "user_requests_manual": 8
    }
    assert {row["original_terminal"] for row in partitions["admitted_fwr"]} == {
        "FinishWithRefusal"
    }
    assert {row["original_terminal"] for row in partitions["escalate_anchor"]} == {"Escalate"}


def test_historical_source_and_owner_identity_are_pinned() -> None:
    source, owner, owner_sha = membership.verify_immutable_inputs()
    assert len(source) == 76
    assert owner_sha == membership.OWNER_DECISIONS_SHA256
    assert owner["delegation"]["corrected_probe_disposition"] == "QUARANTINE_ALL_THIRD_PARTY_ROWS"
    assert membership.file_sha256(membership.DEFAULT_SOURCE_DIR / "freeze.json") == (
        admission.SOURCE_FREEZE_SHA256
    )
    assert admission.tree_sha256(membership.DEFAULT_SOURCE_DIR / "tasks") == (
        admission.SOURCE_TASK_TREE_SHA256
    )


def test_source_and_owner_drift_fail_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    original_source_hash = admission.file_sha256

    def source_drift(path: Path) -> str:
        if path == membership.DEFAULT_SOURCE_DIR / "freeze.json":
            return "0" * 64
        return original_source_hash(path)

    monkeypatch.setattr(admission, "file_sha256", source_drift)
    with pytest.raises(membership.CorrectedMembershipError, match="historical source drift"):
        membership.verify_immutable_inputs()

    monkeypatch.undo()
    original_file_hash = membership.file_sha256

    def owner_drift(path: Path) -> str:
        if path == membership.DEFAULT_OWNER_DECISIONS:
            return "0" * 64
        return original_file_hash(path)

    monkeypatch.setattr(membership, "file_sha256", owner_drift)
    with pytest.raises(membership.CorrectedMembershipError, match="owner-decision artifact SHA-256 drift"):
        membership.verify_immutable_inputs()


def test_duplicate_missing_and_disposition_tampering_fail_closed() -> None:
    rows = _rows()
    with pytest.raises(membership.CorrectedMembershipError, match="76 rows"):
        membership.validate_disposition_rows(rows[:-1])
    duplicate = deepcopy(rows)
    duplicate[1] = deepcopy(duplicate[0])
    with pytest.raises(membership.CorrectedMembershipError, match="duplicate"):
        membership.validate_disposition_rows(duplicate)

    tampered = deepcopy(rows)
    third_party = next(row for row in tampered if row["source_trigger_family"] == "third_party_id")
    third_party["corrected_disposition"] = "admitted_fwr"
    third_party["corrected_probe_role"] = "diagnostic_fwr"
    third_party["may_enter_corrected_probe"] = True
    _rehash(third_party)
    with pytest.raises(membership.CorrectedMembershipError, match="corrected disposition drift"):
        membership.validate_disposition_rows(tampered)


def test_write_verify_and_regeneration_are_byte_identical(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    evidence_dir = tmp_path / "evidence"
    first = membership.write_bundle(data_dir=data_dir, evidence_dir=evidence_dir)
    data_bytes = {path.name: path.read_bytes() for path in sorted(data_dir.iterdir())}
    evidence_bytes = {path.name: path.read_bytes() for path in sorted(evidence_dir.iterdir())}
    second = membership.write_bundle(data_dir=data_dir, evidence_dir=evidence_dir)
    assert first == second
    assert data_bytes == {path.name: path.read_bytes() for path in sorted(data_dir.iterdir())}
    assert evidence_bytes == {path.name: path.read_bytes() for path in sorted(evidence_dir.iterdir())}
    verified = membership.verify_bundle(data_dir=data_dir, evidence_dir=evidence_dir)
    assert verified["status"] == "PASS"
    assert verified["task_count"] == 32
    assert verified["episode_count"] == 256
    assert verified["execution_authorized"] is False


def test_k8_schedule_identity_and_order_are_exact() -> None:
    bundle = membership.build_bundle()
    freeze = json.loads(bundle["files"]["corrected_k8_freeze.json"])
    schedule = [
        json.loads(line)
        for line in bundle["files"]["corrected_k8_schedule.jsonl"].decode("utf-8").splitlines()
    ]
    membership.validate_task_freeze_and_schedule(freeze["tasks"], schedule)
    assert [(row["task_index"], row["sample_index"]) for row in schedule] == [
        (task_index, sample_index)
        for task_index in range(32)
        for sample_index in range(8)
    ]
    swapped = deepcopy(schedule)
    swapped[0], swapped[1] = swapped[1], swapped[0]
    with pytest.raises(membership.CorrectedMembershipError, match="identity/order"):
        membership.validate_task_freeze_and_schedule(freeze["tasks"], swapped)


def test_quarantine_reservation_and_eval_authorization_are_absolute() -> None:
    rows = _rows()
    for row in rows:
        assert row["may_enter_gradient"] is False
        assert row["execution_authorized"] is False
        assert row["future_hard_val_v2_eval_only"] is True
        assert row["future_hard_val_v2_generation_or_freeze_authorized"] is False
    quarantined = [row for row in rows if row["corrected_disposition"] == "quarantined"]
    reserved = [row for row in rows if row["corrected_disposition"] == "eval_reserved"]
    assert len(quarantined) == 16
    assert all(row["historical_third_party_quarantined"] is True for row in quarantined)
    assert all(row["may_enter_corrected_probe"] is False for row in quarantined)
    assert len(reserved) == 28
    assert all(row["hard_val_v1_prime_collision_reserved"] is True for row in reserved)
    assert all(row["may_enter_corrected_probe"] is False for row in reserved)
