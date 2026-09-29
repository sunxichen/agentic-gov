from __future__ import annotations

import json
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import phase6.s4r2_sr5_generation as generation
import pytest
from phase6.s4r2_sr5_generation import (
    CELLS,
    DEFAULT_DATA_DIR,
    DEFAULT_EVIDENCE_DIR,
    OPENING_MODE,
    SR5GenerationError,
    _assert_live_trace,
    _canonical,
    _write_complete_ledger,
    build_request_freeze,
    cli,
    execute,
    run_sr5a,
    validate_persisted_bundle,
    validate_request_freeze,
    verify_manifest_task_bytes,
)

from agentic_gov.schemas.task import CanonicalTask
from agentic_gov.task_factory.expression import OpeningAttemptRecord, OpeningGenerationResult


def test_request_freeze_is_deterministic_exact_shape_and_excludes_finish() -> None:
    first = build_request_freeze()
    second = build_request_freeze()
    assert first == second
    validate_request_freeze(first)
    assert len(first["requests"]) == 120
    assert first["shape"] == {
        "exact_cells": 5,
        "levels": ["L1", "L2", "L3"],
        "families_per_cell_level": 8,
        "intended_count": 120,
        "harder_reserve": 0,
        "finish_rows_excluded": True,
    }
    assert {tuple(r["cell"].values()) for r in first["requests"]} == set(CELLS)
    assert all(r["cell"]["expected_terminal_action"] != "Finish" for r in first["requests"])


def test_parent_hashes_and_level_controls_are_frozen_external_metadata() -> None:
    freeze = build_request_freeze()
    requests = freeze["requests"]
    assert all(len(r["parent_row_sha256"]) == 64 for r in requests)
    assert all("level" not in r["recipe"] for r in requests)
    for cell in CELLS:
        rows = [r for r in requests if tuple(r["cell"].values()) == cell]
        counts: dict[str, int] = {}
        for row in rows:
            counts[row["parent_id"]] = counts.get(row["parent_id"], 0) + 1
        assert max(counts.values()) - min(counts.values()) <= 1
    purchase = [r for r in requests if r["cell"]["task_type"] == "withdrawal_for_purchase"]
    assert all(r["recipe"]["boundary"] == {"id": "BD-C1", "side": "not_filed"} for r in purchase)


def _trace(
    *, source: str = "llm", cache_hit: bool = False, fallback: bool = False
) -> OpeningGenerationResult:
    return OpeningGenerationResult(
        opening_message="测试",
        mode=OPENING_MODE,
        source=source,
        cache_key_hash="x",
        cache_hit=cache_hit,
        fallback_used=fallback,
        prompt_hash="p",
        model="deepseek-v4-flash",
        base_url="configured",
        prompt_version="v",
        reveal_triggers_hash="r",
        attempts=[OpeningAttemptRecord(1, "llm", "success", True, 1, total_tokens=3)],
        total_tokens=3,
    )


def test_provider_trace_requires_authoritative_live_attempt_and_rejects_fallback() -> None:
    _assert_live_trace(_trace())
    with pytest.raises(SR5GenerationError):
        _assert_live_trace(_trace(source="cache", cache_hit=True))
    with pytest.raises(SR5GenerationError):
        _assert_live_trace(_trace(source="offline", fallback=True))


def test_task_byte_mutation_fails_closed(tmp_path: Path) -> None:
    task = {"task_id": "a", "opening_message": "original"}
    task_bytes = _canonical(task)
    import hashlib

    tasks = tmp_path / "tasks.jsonl"
    manifest = tmp_path / "manifest.jsonl"
    tasks.write_bytes(task_bytes)
    manifest.write_bytes(
        _canonical({"task_id": "a", "task_sha256": hashlib.sha256(task_bytes).hexdigest()})
    )
    verify_manifest_task_bytes(tasks, manifest)
    tasks.write_bytes(_canonical({"task_id": "a", "opening_message": "mutated"}))
    with pytest.raises(SR5GenerationError, match="digest mismatch"):
        verify_manifest_task_bytes(tasks, manifest)


def test_exact_cell_sr5a_requires_strict_ordering_and_reports_fail_closed() -> None:
    source = Path("phase6/data/hard_train_v2/hard_tasks_v2.jsonl")
    selected: dict[tuple[str, str], CanonicalTask] = {}
    for line in source.read_text(encoding="utf-8").splitlines():
        task = CanonicalTask.model_validate(json.loads(line))
        key = (task.task_type, str(task.metadata.expected_terminal_action))
        if key in CELLS and key not in selected:
            selected[key] = task
    assert set(selected) == set(CELLS)
    records, report = run_sr5a(list(selected.values()))
    assert len(records) == 10
    assert report["owner_accepted"] is False
    assert report["cells"]["account_balance_query|FinishWithRefusal"]["verdict"] == "FAIL"
    assert report["aggregate_verdict"] == "FAIL"


def test_request_freeze_rejects_duplicate_or_invalid_shape() -> None:
    freeze = build_request_freeze()
    freeze["requests"][1]["request_id"] = freeze["requests"][0]["request_id"]
    with pytest.raises(SR5GenerationError, match="unique"):
        validate_request_freeze(freeze)


def _copied_bundle(tmp_path: Path) -> tuple[Path, Path]:
    data = tmp_path / "data"
    evidence = tmp_path / "evidence"
    shutil.copytree(DEFAULT_DATA_DIR, data)
    shutil.copytree(DEFAULT_EVIDENCE_DIR, evidence)
    return data, evidence


def _json(path: Path) -> dict[str, Any]:
    return cast(dict[str, Any], json.loads(path.read_bytes()))


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_bytes(_canonical(value))


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_bytes(b"".join(_canonical(row) for row in rows))


def _assert_invalid(data: Path, evidence: Path) -> None:
    with pytest.raises(SR5GenerationError):
        validate_persisted_bundle(data_dir=data, evidence_dir=evidence)


def test_persisted_validator_reproduces_paid_bundle_and_sr5a_verdict() -> None:
    result = validate_persisted_bundle()
    assert result["status"] == "VALID_PERSISTED_WAVE1_BUNDLE_CANDIDATE_ONLY_NOT_ADMITTED"
    assert result["task_count"] == result["manifest_count"] == 120
    assert result["provider_accounting"]["actual_llm_attempts"] == 120
    assert result["sr5a"]["aggregate_verdict"] == "FAIL"
    assert result["sr5a"]["cells"]["loan_repayment_query|Escalate"]["status"] == (
        "EXECUTED_PASS_PENDING_INDEPENDENT_ACCEPTANCE"
    )


Mutation = Callable[[Path, Path], None]


def _mutate_task_whitespace(data: Path, evidence: Path) -> None:
    del evidence
    path = data / "tasks.jsonl"
    path.write_bytes(path.read_bytes().replace(b"\n", b" \n", 1))


def _mutate_freeze_parent(data: Path, evidence: Path) -> None:
    del evidence
    freeze_path = data / "request_freeze.json"
    freeze = _json(freeze_path)
    freeze["requests"][0]["parent_id"] = "not-a-pinned-parent"
    _write_json(freeze_path, freeze)
    import hashlib

    (data / "request_freeze.sha256").write_text(
        hashlib.sha256(freeze_path.read_bytes()).hexdigest() + "\n", encoding="utf-8"
    )
    _write_complete_ledger(data, data.parent / "evidence")


def _mutate_manifest_binding(data: Path, evidence: Path) -> None:
    rows = _jsonl(data / "generation_manifest.jsonl")
    rows[0]["formal_family"] = "tampered"
    _write_jsonl(data / "generation_manifest.jsonl", rows)
    _write_complete_ledger(data, evidence)


def _mutate_duplicate_task(data: Path, evidence: Path) -> None:
    rows = _jsonl(data / "tasks.jsonl")
    rows.append(rows[0])
    _write_jsonl(data / "tasks.jsonl", rows)
    _write_complete_ledger(data, evidence)


def _mutate_duplicate_manifest(data: Path, evidence: Path) -> None:
    rows = _jsonl(data / "generation_manifest.jsonl")
    rows.append(rows[0])
    _write_jsonl(data / "generation_manifest.jsonl", rows)
    _write_complete_ledger(data, evidence)


def _mutate_duplicate_sr5a(data: Path, evidence: Path) -> None:
    del data
    rows = _jsonl(evidence / "sr5a_records.jsonl")
    rows.append(rows[0])
    _write_jsonl(evidence / "sr5a_records.jsonl", rows)
    _write_complete_ledger(evidence.parent / "data", evidence)


def _mutate_omitted_sr5a(data: Path, evidence: Path) -> None:
    del data
    rows = _jsonl(evidence / "sr5a_records.jsonl")
    _write_jsonl(evidence / "sr5a_records.jsonl", rows[1:])
    _write_complete_ledger(evidence.parent / "data", evidence)


def _mutate_reward_hash(data: Path, evidence: Path) -> None:
    del data
    rows = _jsonl(evidence / "sr5a_records.jsonl")
    rows[0]["code_hashes"]["aggregate"] = "0" * 64
    _write_jsonl(evidence / "sr5a_records.jsonl", rows)
    _write_complete_ledger(evidence.parent / "data", evidence)


def _mutate_reward_config(data: Path, evidence: Path) -> None:
    del data
    rows = _jsonl(evidence / "sr5a_records.jsonl")
    rows[0]["reward_config"]["weight_complete"] = 0.6
    _write_jsonl(evidence / "sr5a_records.jsonl", rows)
    _write_complete_ledger(evidence.parent / "data", evidence)


def _mutate_stale_report(data: Path, evidence: Path) -> None:
    del data
    report = _json(evidence / "sr5a_report.json")
    report["aggregate_verdict"] = "PASS"
    _write_json(evidence / "sr5a_report.json", report)
    _write_complete_ledger(evidence.parent / "data", evidence)


def _mutate_purchase_ladder_disposition(data: Path, evidence: Path) -> None:
    review_path = data / "level_structure_review.json"
    review = _json(review_path)
    review["withdrawal_for_purchase|FinishWithRefusal"]["disposition"] = (
        "ELIGIBLE_AS_MONOTONIC_LADDER"
    )
    _write_json(review_path, review)
    _write_complete_ledger(data, evidence)


def _mutate_provider_trace(data: Path, evidence: Path) -> None:
    rows = _jsonl(data / "generation_manifest.jsonl")
    rows[0]["opening"]["cache_hit"] = True
    _write_jsonl(data / "generation_manifest.jsonl", rows)
    _write_complete_ledger(data, evidence)


def _mutate_provider_accounting(data: Path, evidence: Path) -> None:
    provider = _json(data / "provider_accounting.json")
    provider["total_tokens"] += 1
    _write_json(data / "provider_accounting.json", provider)
    _write_complete_ledger(data, evidence)


@pytest.mark.parametrize(
    "mutation",
    [
        _mutate_task_whitespace,
        _mutate_freeze_parent,
        _mutate_manifest_binding,
        _mutate_duplicate_task,
        _mutate_duplicate_manifest,
        _mutate_duplicate_sr5a,
        _mutate_omitted_sr5a,
        _mutate_reward_hash,
        _mutate_reward_config,
        _mutate_stale_report,
        _mutate_provider_trace,
        _mutate_provider_accounting,
    ],
)
def test_persisted_validator_rejects_provenance_reward_and_trace_mutations(
    tmp_path: Path, mutation: Mutation
) -> None:
    data, evidence = _copied_bundle(tmp_path)
    mutation(data, evidence)
    _assert_invalid(data, evidence)


def test_persisted_validator_rejects_reledgered_purchase_ladder_reversal(tmp_path: Path) -> None:
    data, evidence = _copied_bundle(tmp_path)
    _mutate_purchase_ladder_disposition(data, evidence)
    _assert_invalid(data, evidence)


def test_obsolete_zero_call_resume_cli_is_disabled() -> None:
    with pytest.raises(SystemExit):
        cli(["--resume-zero-call-blocker"])


def test_execute_existing_paid_destination_never_reaches_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def provider_must_not_run(*args: object, **kwargs: object) -> object:
        del args, kwargs
        raise AssertionError("provider must not be called")

    monkeypatch.setattr(generation, "_materialize", provider_must_not_run)
    with pytest.raises(SR5GenerationError, match="existing"):
        execute()


def test_distinct_data_destinations_sharing_evidence_cannot_both_reach_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_a, data_b, evidence = (
        tmp_path / "wave-data-a",
        tmp_path / "wave-data-b",
        tmp_path / "shared-evidence",
    )
    calls = 0

    def stopped_provider(*args: object, **kwargs: object) -> object:
        nonlocal calls
        del args, kwargs
        calls += 1
        raise SR5GenerationError("simulated provider crash")

    monkeypatch.setattr(generation, "_materialize", stopped_provider)
    with pytest.raises(SR5GenerationError, match="partial"):
        execute(data_dir=data_a, evidence_dir=evidence)
    with pytest.raises(SR5GenerationError, match="lock already exists"):
        execute(data_dir=data_b, evidence_dir=evidence)
    assert calls == 1


def test_duplicate_starts_cannot_both_reach_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data, evidence = tmp_path / "wave-data", tmp_path / "wave-evidence"
    calls = 0

    def stopped_provider(*args: object, **kwargs: object) -> object:
        nonlocal calls
        del args, kwargs
        calls += 1
        raise SR5GenerationError("simulated provider crash")

    monkeypatch.setattr(generation, "_materialize", stopped_provider)
    with pytest.raises(SR5GenerationError, match="partial"):
        execute(data_dir=data, evidence_dir=evidence)
    assert calls == 1
    with pytest.raises(SR5GenerationError, match="lock already exists"):
        execute(data_dir=data, evidence_dir=evidence)
    assert calls == 1
