from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, cast

import pytest
from phase6.s4r2_sr5_reward_v3_sr5a import (
    BINDING_ID,
    CONFIG_SHA256,
    SR5ARewardV3Error,
    _canonical,
    build_records,
    execute,
    validate_persisted_v3_sr5a_bundle,
)


def _json(path: Path) -> dict[str, Any]:
    return cast(dict[str, Any], json.loads(path.read_bytes()))


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_bytes(_canonical(value))


def _write_jsonl(path: Path, values: list[dict[str, Any]]) -> None:
    path.write_bytes(b"".join(_canonical(value) for value in values))


def _reledger(directory: Path) -> None:
    import hashlib

    hashes = {
        name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
        for name in (
            "sr5a_v3_records.jsonl",
            "sr5a_v3_report.json",
            "manifest.json",
            "validation_report.json",
        )
    }
    _write_json(directory / "hashes.json", hashes)


@pytest.fixture(scope="module")
def published_bundle(tmp_path_factory: pytest.TempPathFactory) -> Path:
    destination = tmp_path_factory.mktemp("reward-v3-sr5a") / "evidence"
    result = execute(evidence_dir=destination)
    assert result["status"] == "VALID_PERSISTED_REWARD_V3_SR5A_BUNDLE_CANDIDATE_ONLY_NOT_ADMITTED"
    return destination


def test_rebuilds_all_exact_cells_with_terminal_gate_ordering() -> None:
    records = build_records()

    assert len(records) == 240
    assert {
        (record["task_id"], record["incorrect_terminal_action"]) for record in records
    }.__len__() == 240
    assert all(record["strictly_ordered"] for record in records)
    assert all(record["correct"]["visible_outcome"]["R_complete"] == 1.0 for record in records)
    assert all(record["incorrect"]["visible_outcome"]["R_complete"] == 0.0 for record in records)
    assert all(
        record["matched_input_invariants"]["non_terminal_input_sha256_equal"] for record in records
    )


def test_published_bundle_replays_and_preserves_governance_status(published_bundle: Path) -> None:
    result = validate_persisted_v3_sr5a_bundle(evidence_dir=published_bundle)
    report = _json(published_bundle / "sr5a_v3_report.json")
    manifest = _json(published_bundle / "manifest.json")

    assert result["pair_count"] == result["unique_task_wrong_terminal_keys"] == 240
    assert set(result["pairs_per_exact_cell"].values()) == {48}
    assert report["aggregate_verdict"] == "PASS"
    assert report["aggregate_strictly_ordered_count"] == 240
    assert all(cell["verdict"] == "PASS" for cell in report["cells"].values())
    assert report["owner_accepted"] is False
    assert report["not_admitted"] is True
    assert report["withdrawal_for_purchase_finish_with_refusal"]["disposition"] == (
        "NOT_ELIGIBLE_AS_MONOTONIC_LADDER"
    )
    assert manifest["v3_config_binding_id"] == BINDING_ID
    assert manifest["config_sha256"] == CONFIG_SHA256


def test_reruns_are_byte_identical_in_separate_destinations(tmp_path: Path) -> None:
    first, second = tmp_path / "first", tmp_path / "second"
    execute(evidence_dir=first)
    execute(evidence_dir=second)

    assert sorted(path.name for path in first.iterdir()) == sorted(
        path.name for path in second.iterdir()
    )
    for name in sorted(path.name for path in first.iterdir()):
        assert (first / name).read_bytes() == (second / name).read_bytes()


def test_execute_refuses_existing_destination_without_mutation(published_bundle: Path) -> None:
    before = {path.name: path.read_bytes() for path in published_bundle.iterdir()}
    with pytest.raises(SR5ARewardV3Error, match="overwrite or resume"):
        execute(evidence_dir=published_bundle)
    assert {path.name: path.read_bytes() for path in published_bundle.iterdir()} == before


Mutation = Any


def _mutate_record_raw_terminal(directory: Path) -> None:
    records = _jsonl(directory / "sr5a_v3_records.jsonl")
    records[0]["correct"]["visible_outcome"]["raw_structured_terminal_action"] = "Escalate"
    _write_jsonl(directory / "sr5a_v3_records.jsonl", records)


def _mutate_source_identity(directory: Path) -> None:
    manifest = _json(directory / "manifest.json")
    manifest["immutable_source_identities"]["phase6/data/sr5_curriculum_wave1/tasks.jsonl"] = (
        "0" * 64
    )
    _write_json(directory / "manifest.json", manifest)


def _mutate_config_bytes(directory: Path) -> None:
    manifest = _json(directory / "manifest.json")
    manifest["canonical_config_json"] = "{}"
    _write_json(directory / "manifest.json", manifest)


def _mutate_config_hash_or_id(directory: Path) -> None:
    manifest = _json(directory / "manifest.json")
    manifest["v3_config_binding_id"] = "wrong-binding"
    _write_json(directory / "manifest.json", manifest)


def _mutate_code_identity(directory: Path) -> None:
    manifest = _json(directory / "manifest.json")
    key = next(iter(manifest["reward_v3_code_identities"]))
    manifest["reward_v3_code_identities"][key] = "0" * 64
    _write_json(directory / "manifest.json", manifest)


def _mutate_frozen_bundle_identity(directory: Path) -> None:
    manifest = _json(directory / "manifest.json")
    manifest["frozen_nli_bundle"]["sha256"] = "sha256:" + "0" * 64
    _write_json(directory / "manifest.json", manifest)


def _mutate_missing_row(directory: Path) -> None:
    _write_jsonl(
        directory / "sr5a_v3_records.jsonl", _jsonl(directory / "sr5a_v3_records.jsonl")[1:]
    )


def _mutate_duplicate_row(directory: Path) -> None:
    rows = _jsonl(directory / "sr5a_v3_records.jsonl")
    _write_jsonl(directory / "sr5a_v3_records.jsonl", [*rows, rows[0]])


def _mutate_stale_report(directory: Path) -> None:
    report = _json(directory / "sr5a_v3_report.json")
    report["aggregate_verdict"] = "FAIL"
    _write_json(directory / "sr5a_v3_report.json", report)


@pytest.mark.parametrize(
    "mutation",
    [
        _mutate_record_raw_terminal,
        _mutate_source_identity,
        _mutate_config_bytes,
        _mutate_config_hash_or_id,
        _mutate_code_identity,
        _mutate_frozen_bundle_identity,
        _mutate_missing_row,
        _mutate_duplicate_row,
        _mutate_stale_report,
    ],
)
def test_validator_fails_closed_on_required_mutations(
    tmp_path: Path, published_bundle: Path, mutation: Mutation
) -> None:
    candidate = tmp_path / "tampered"
    shutil.copytree(published_bundle, candidate)
    mutation(candidate)
    _reledger(candidate)

    with pytest.raises(SR5ARewardV3Error):
        validate_persisted_v3_sr5a_bundle(evidence_dir=candidate)
