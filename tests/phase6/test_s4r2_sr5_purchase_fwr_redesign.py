from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import phase6.s4r2_sr5_purchase_fwr_redesign as redesign
import pytest
from phase6.s4r2_sr5_purchase_fwr_redesign import (
    PurchaseFwrRedesignError,
    _canonical,
    _sha,
    build_request_freeze,
    execute,
    materialize_preflight,
    preflight,
    validate_persisted_purchase_bundle,
    validate_request_freeze,
)

from agentic_gov.task_factory.expression import OpeningAttemptRecord, OpeningGenerationResult


def test_freeze_is_deterministic_balanced_and_exactly_controlled() -> None:
    first = build_request_freeze()
    assert _canonical(first) == _canonical(build_request_freeze())
    validate_request_freeze(first)
    assert len(first["requests"]) == 16
    assert {row["level"] for row in first["requests"]} == {"L1", "L2"}
    counts: dict[str, int] = {}
    for row in first["requests"]:
        parent = row["parent_raw_remediation_candidate_id"]
        counts[parent] = counts.get(parent, 0) + 1
    assert len(counts) == 14
    assert max(counts.values()) - min(counts.values()) <= 1


def test_offline_preflight_proves_exact_controls_and_canonical_materialization(
    tmp_path: Path,
) -> None:
    report = preflight(build_request_freeze())
    assert report["provider_calls"] == 0
    assert report["checks"]["exact_l1_all_opening"]
    assert report["checks"]["exact_l2_contract_only_ordinary_clarification"]
    assert report["checks"]["old_l1_l2_excluded"]
    paths = [tmp_path / name for name in ("freeze.json", "report.json", "hashes.json")]
    _, _, hashes = materialize_preflight(
        freeze_path=paths[0], report_path=paths[1], hashes_path=paths[2]
    )
    assert bool(hashes["deterministic_rerun_byte_identity"])
    assert _canonical(json.loads(paths[0].read_bytes())) == paths[0].read_bytes()
    assert _canonical(json.loads(paths[1].read_bytes())) == paths[1].read_bytes()


def _receipt(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    standards = path.parent / "standards-result.md"
    scientific = path.parent / "scientific-result.md"
    standards.write_bytes(b"independent standards ACCEPT\n")
    scientific.write_bytes(b"independent scientific ACCEPT\n")
    freeze = build_request_freeze()
    report = preflight(freeze)
    path.write_bytes(
        _canonical(
            {
                "schema_version": 1,
                "request_freeze_sha256": _sha(_canonical(freeze)),
                "preflight_report_sha256": _sha(_canonical(report)),
                "standards": {
                    "verdict": "ACCEPT",
                    "result_path": str(standards),
                    "result_sha256": _sha(standards.read_bytes()),
                },
                "scientific_governance": {
                    "verdict": "ACCEPT",
                    "result_path": str(scientific),
                    "result_sha256": _sha(scientific.read_bytes()),
                },
                "owner_authorization_scope": "设计并授权生成 16 个任务",
                "explicit_boundaries": redesign._RECEIPT_BOUNDARIES,
            }
        )
    )
    return path


def _fake_live(request: dict[str, Any]) -> tuple[Any, OpeningGenerationResult]:
    task = redesign._build_offline(request)
    trace = OpeningGenerationResult(
        opening_message=task.opening_message,
        mode="llm_required",
        source="llm",
        cache_key_hash="test-cache-key",
        cache_hit=False,
        fallback_used=False,
        prompt_hash="test-prompt",
        model="deepseek-v4-flash",
        base_url="test",
        prompt_version="test-v1",
        reveal_triggers_hash="test-reveal",
        attempts=[
            OpeningAttemptRecord(
                1,
                "llm",
                "success",
                True,
                2,
                prompt_tokens=2,
                completion_tokens=3,
                total_tokens=5,
            )
        ],
        prompt_tokens=2,
        completion_tokens=3,
        total_tokens=5,
    )
    return task, trace


def _clean_locks(data: Path, evidence: Path) -> None:
    redesign._lock_path(data).unlink(missing_ok=True)
    redesign._lock_path(evidence).unlink(missing_ok=True)


def test_receipt_pin_and_preflight_gate_precede_paid_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data, evidence = tmp_path / "data", tmp_path / "evidence"
    receipt = _receipt(tmp_path / "receipt.json")
    calls = 0

    def must_not_call(_: dict[str, Any]) -> object:
        nonlocal calls
        calls += 1
        raise AssertionError("provider call must not occur")

    monkeypatch.setattr(redesign, "_materialize_live", must_not_call)
    assert redesign.ACCEPTED_RECEIPT_SHA256 == (
        "d423be167e3269e05976146faa6d4df6601216b75b56daddcaa8d4dfb71b0ec4"
    )
    with pytest.raises(PurchaseFwrRedesignError, match="receipt bytes do not match"):
        execute(receipt_path=receipt, data_dir=data, evidence_dir=evidence)
    assert calls == 0
    _clean_locks(data, evidence)

    payload = json.loads(receipt.read_bytes())
    payload["preflight_report_sha256"] = "0" * 64
    receipt.write_bytes(_canonical(payload))
    monkeypatch.setattr(
        redesign, "ACCEPTED_RECEIPT_SHA256", hashlib.sha256(receipt.read_bytes()).hexdigest()
    )
    with pytest.raises(PurchaseFwrRedesignError, match="exact reviewed"):
        execute(receipt_path=receipt, data_dir=data, evidence_dir=evidence)
    assert calls == 0
    _clean_locks(data, evidence)

    valid_receipt = _receipt(tmp_path / "valid-receipt.json")
    monkeypatch.setattr(redesign, "ACCEPTED_RECEIPT_SHA256", _sha(valid_receipt.read_bytes()))
    (tmp_path / "standards-result.md").write_bytes(b"tampered reviewer bytes\n")
    with pytest.raises(PurchaseFwrRedesignError, match="reviewer result bytes"):
        execute(receipt_path=valid_receipt, data_dir=data, evidence_dir=evidence)
    assert calls == 0
    _clean_locks(data, evidence)


def test_existing_destinations_and_locks_never_reach_paid_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data, evidence = tmp_path / "data", tmp_path / "evidence"
    receipt = _receipt(tmp_path / "receipt.json")
    monkeypatch.setattr(redesign, "ACCEPTED_RECEIPT_SHA256", _sha(receipt.read_bytes()))
    calls = 0

    def must_not_call(_: dict[str, Any]) -> object:
        nonlocal calls
        calls += 1
        raise AssertionError("provider call must not occur")

    monkeypatch.setattr(redesign, "_materialize_live", must_not_call)
    data.mkdir()
    with pytest.raises(PurchaseFwrRedesignError, match="existing destination"):
        execute(receipt_path=receipt, data_dir=data, evidence_dir=evidence)
    assert calls == 0
    data.rmdir()
    redesign._lock_path(evidence).write_text("operator state\n", encoding="utf-8")
    with pytest.raises(PurchaseFwrRedesignError, match="lock exists"):
        execute(receipt_path=receipt, data_dir=data, evidence_dir=evidence)
    assert calls == 0
    _clean_locks(data, evidence)


def _publish_fake_bundle(destination: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    data, evidence = destination / "data", destination / "evidence"
    receipt = _receipt(destination / "receipt.json")
    monkeypatch.setattr(redesign, "ACCEPTED_RECEIPT_SHA256", _sha(receipt.read_bytes()))
    monkeypatch.setattr(redesign, "_materialize_live", _fake_live)
    result = execute(receipt_path=receipt, data_dir=data, evidence_dir=evidence)
    assert result["accepted_count"] == 16
    assert (
        validate_persisted_purchase_bundle(data_dir=data, evidence_dir=evidence)["comparison_count"]
        == 32
    )
    return data, evidence


def test_fake_paid_execution_is_deterministic_atomic_and_no_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first_data, first_evidence = _publish_fake_bundle(tmp_path / "first", monkeypatch)
    second_data, second_evidence = _publish_fake_bundle(tmp_path / "second", monkeypatch)
    for left, right in ((first_data, second_data), (first_evidence, second_evidence)):
        assert {path.name for path in left.iterdir()} == {path.name for path in right.iterdir()}
        for name in (path.name for path in left.iterdir()):
            assert (left / name).read_bytes() == (right / name).read_bytes()
    with pytest.raises(PurchaseFwrRedesignError, match="existing destination"):
        execute(
            receipt_path=tmp_path / "first" / "receipt.json",
            data_dir=first_data,
            evidence_dir=first_evidence,
        )


def test_validator_fails_closed_on_canonical_mutation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data, evidence = _publish_fake_bundle(tmp_path / "bundle", monkeypatch)
    tasks = data / "tasks.jsonl"
    tasks.write_bytes(tasks.read_bytes().replace(b"\n", b" \n", 1))
    with pytest.raises(PurchaseFwrRedesignError):
        validate_persisted_purchase_bundle(data_dir=data, evidence_dir=evidence)


def test_budget_fails_closed_before_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data, evidence = tmp_path / "data", tmp_path / "evidence"
    receipt = _receipt(tmp_path / "receipt.json")
    monkeypatch.setattr(redesign, "ACCEPTED_RECEIPT_SHA256", _sha(receipt.read_bytes()))

    def too_many(request: dict[str, Any]) -> tuple[Any, OpeningGenerationResult]:
        task, trace = _fake_live(request)
        trace = OpeningGenerationResult(
            **{
                **trace.__dict__,
                "attempts": [
                    OpeningAttemptRecord(
                        index + 1,
                        "llm",
                        "success",
                        True,
                        1,
                        prompt_tokens=1,
                        completion_tokens=1,
                        total_tokens=2,
                    )
                    for index in range(4)
                ],
                "prompt_tokens": 4,
                "completion_tokens": 4,
                "total_tokens": 8,
            }
        )
        return task, trace

    monkeypatch.setattr(redesign, "_materialize_live", too_many)
    with pytest.raises(PurchaseFwrRedesignError, match="bounded"):
        execute(receipt_path=receipt, data_dir=data, evidence_dir=evidence)
    assert not data.exists() and not evidence.exists()
    assert redesign._lock_path(data).exists() and redesign._lock_path(evidence).exists()
    _clean_locks(data, evidence)
