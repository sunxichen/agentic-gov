"""CPU-only regression tests for the Plan 030 P2 additive admission layer."""

from __future__ import annotations

import json
from collections import Counter
from copy import deepcopy
from pathlib import Path

import phase6.plan030_p2_admission as admission
import pytest


def _rehash(row: dict[str, object]) -> None:
    row["row_self_sha256"] = admission._row_self_hash(row)


def _rows() -> list[dict[str, object]]:
    return admission.build_admission_rows(admission.verify_source())


def test_real_source_builds_exact_d_p2_1_partition() -> None:
    source_rows = admission.verify_source()
    rows = admission.build_admission_rows(source_rows)
    assert len(source_rows) == len(rows) == 76
    admitted = [row for row in rows if row["p2_admission_disposition"] == "admitted"]
    reserved = [row for row in rows if row["p2_admission_disposition"] == "eval_reserved"]
    assert len(admitted) == 48
    assert len(reserved) == 28
    assert Counter(row["source_trigger_family"] for row in admitted) == admission.ADMITTED_COUNTS
    assert Counter(row["source_trigger_family"] for row in reserved) == admission.RESERVED_COUNTS
    for row in admitted:
        assert row["may_enter_s3_probe"] is True
        assert row["may_enter_gradient"] is True
        assert row["may_enter_range_n"] is True
        assert row["may_enter_bridge32"] is True
        assert row["may_be_anchor"] is True
        assert row["hard_val_v1_prime_collision_reserved"] is False
    for row in reserved:
        assert row["may_enter_s3_probe"] is False
        assert row["may_enter_gradient"] is False
        assert row["may_enter_range_n"] is False
        assert row["may_enter_bridge32"] is False
        assert row["may_be_anchor"] is False
        assert row["hard_val_v1_prime_collision_reserved"] is True


def test_source_identity_pins_are_unchanged() -> None:
    source = admission.DEFAULT_SOURCE_DIR
    assert admission.file_sha256(source / "freeze.json") == admission.SOURCE_FREEZE_SHA256
    assert admission.file_sha256(source / "split_proof.json") == admission.SOURCE_SPLIT_PROOF_SHA256
    assert admission.file_sha256(source / "generation_manifest.json") == admission.SOURCE_MANIFEST_SHA256
    assert admission.tree_sha256(source / "tasks") == admission.SOURCE_TASK_TREE_SHA256


def test_write_verify_and_rebuild_are_byte_identical(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    evidence_dir = tmp_path / "evidence"
    first = admission.write_bundle(data_dir=data_dir, evidence_dir=evidence_dir)
    initial = {path.name: path.read_bytes() for path in sorted(data_dir.iterdir())}
    receipt = (evidence_dir / "cpu_admission_receipt.json").read_bytes()
    second = admission.write_bundle(data_dir=data_dir, evidence_dir=evidence_dir)
    assert first == second
    assert initial == {path.name: path.read_bytes() for path in sorted(data_dir.iterdir())}
    assert receipt == (evidence_dir / "cpu_admission_receipt.json").read_bytes()
    assert admission.verify_bundle(data_dir=data_dir, evidence_dir=evidence_dir)["status"] == "PASS"
    freeze = json.loads((data_dir / "freeze.json").read_text(encoding="utf-8"))
    core = dict(freeze)
    contract = core.pop("freeze_contract_sha256")
    assert contract == admission.sha256_bytes(admission.canonical(core))
    assert freeze["authorization_boundary"]["admission_is_not_training_or_gpu_authorization"] is True


def test_tampered_source_hash_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    original_file_sha = admission.file_sha256
    target = admission.DEFAULT_SOURCE_DIR / "tasks" / "sr6s2min_000.json"

    def tampered_file_sha(path: Path) -> str:
        if path == target:
            return "0" * 64
        return original_file_sha(path)

    monkeypatch.setattr(admission, "file_sha256", tampered_file_sha)
    monkeypatch.setattr(admission, "tree_sha256", lambda _: admission.SOURCE_TASK_TREE_SHA256)
    with pytest.raises(admission.P2AdmissionError, match="task hash ledger drift"):
        admission.verify_source()


def test_missing_and_duplicate_rows_fail_closed() -> None:
    source_rows = admission.verify_source()
    with pytest.raises(admission.P2AdmissionError, match="exactly 76"):
        admission.build_admission_rows(source_rows[:-1])
    duplicate = list(source_rows)
    duplicate[1] = duplicate[0]
    with pytest.raises(admission.P2AdmissionError, match="duplicate admission task ID"):
        admission.build_admission_rows(duplicate)


def test_unknown_family_and_family_count_drift_fail_closed() -> None:
    source_rows = admission.verify_source()
    unknown = deepcopy(source_rows)
    unknown[0]["source_trigger_family"] = "not_a_policy_family"
    with pytest.raises(admission.P2AdmissionError, match="unknown or unauthorized"):
        admission.build_admission_rows(unknown)

    rows = _rows()
    drift = deepcopy(rows)
    row = next(row for row in drift if row["source_trigger_family"] == "third_party_id")
    row["source_trigger_family"] = "cooldown"
    _rehash(row)
    with pytest.raises(admission.P2AdmissionError, match="admitted family count drift"):
        admission.validate_admission_rows(drift)


def test_overlap_and_collision_family_admission_fail_closed() -> None:
    rows = _rows()
    admitted = [row for row in rows if row["p2_admission_disposition"] == "admitted"]
    reserved = [row for row in rows if row["p2_admission_disposition"] == "eval_reserved"]
    overlap = [*admitted, reserved[0]]
    with pytest.raises(admission.P2AdmissionError, match="partition differs"):
        admission.validate_output_partitions(rows, overlap, reserved)

    collision_attempt = deepcopy(rows)
    collision = next(
        row for row in collision_attempt if row["source_trigger_family"] == "contract_buyer_mismatch"
    )
    collision["p2_admission_disposition"] = "admitted"
    collision["may_enter_s3_probe"] = True
    collision["may_enter_gradient"] = True
    collision["may_enter_range_n"] = True
    collision["may_enter_bridge32"] = True
    collision["may_be_anchor"] = True
    collision["hard_val_v1_prime_collision_reserved"] = False
    _rehash(collision)
    with pytest.raises(admission.P2AdmissionError, match="unexpected disposition"):
        admission.validate_admission_rows(collision_attempt)
