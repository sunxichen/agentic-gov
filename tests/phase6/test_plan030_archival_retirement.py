"""CPU-only tests for Plan 030 T8 archival retirement (exact-hash binding)."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from phase6.plan030_archival_retirement import (
    DEFAULT_FREEZE_REQUEST_MANIFEST_PATH,
    DEFAULT_MANIFEST_PATH,
    DEFAULT_SUMMARY_PATH,
    DISPOSITION_ACTIVE,
    DISPOSITION_RETIRED,
    REASON_FROZEN_UNOBSERVABLE_LOAN_QUERY,
    REASON_IMPERSONATION_GHOST,
    ArchivalRetirementError,
    archival_source_path_for_file_sha,
    clear_retirement_index_cache,
    freeze_request_projection,
    historical_validate_jsonl,
    load_freeze_request_index,
    load_retirement_index,
    resolve_retired_freeze_request,
    resolve_retired_row,
    summary_payload_sha256,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
WAVE1_TASKS = REPO_ROOT / "phase6/data/sr5_curriculum_wave1/tasks.jsonl"
HARD_VAL_TASKS = REPO_ROOT / "phase6/data/hard_val_v1/hard_val_tasks_v1.jsonl"
BRIDGE_FREEZE = REPO_ROOT / "phase6/data/sr6_bridge_l1_candidates/request_freeze.json"

pytestmark = pytest.mark.skipif(
    not (
        DEFAULT_MANIFEST_PATH.is_file()
        and DEFAULT_FREEZE_REQUEST_MANIFEST_PATH.is_file()
        and WAVE1_TASKS.is_file()
    ),
    reason="archival retirement manifests or wave1 tasks missing",
)


@pytest.fixture(autouse=True)
def _clear_index_cache() -> Iterator[None]:
    clear_retirement_index_cache()
    yield
    clear_retirement_index_cache()


def _sha_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_manifest_loads_and_covers_both_reasons() -> None:
    index = load_retirement_index()
    reasons = {row.reason for row in index.by_source_task.values()}
    assert reasons == {REASON_IMPERSONATION_GHOST, REASON_FROZEN_UNOBSERVABLE_LOAN_QUERY}
    assert len(index.by_source_task) >= 96  # wave1 alone


def test_wave1_exact_row_resolves_and_hash_mismatch_fails_closed() -> None:
    source_sha = _sha_file(WAVE1_TASKS)
    with WAVE1_TASKS.open("rb") as handle:
        raw = next(line for line in handle if line.strip())
    payload = json.loads(raw)
    task_id = str(payload["task_id"])
    row_sha = hashlib.sha256(raw).hexdigest()

    retired = resolve_retired_row(
        source_path="phase6/data/sr5_curriculum_wave1/tasks.jsonl",
        source_sha256=source_sha,
        task_id=task_id,
        row_sha256=row_sha,
    )
    assert retired is not None
    assert retired.reason in {
        REASON_IMPERSONATION_GHOST,
        REASON_FROZEN_UNOBSERVABLE_LOAN_QUERY,
    }

    with pytest.raises(ArchivalRetirementError, match="row_sha256 mismatch"):
        resolve_retired_row(
            source_path="phase6/data/sr5_curriculum_wave1/tasks.jsonl",
            source_sha256=source_sha,
            task_id=task_id,
            row_sha256="0" * 64,
        )

    with pytest.raises(ArchivalRetirementError, match="source_sha256 mismatch"):
        resolve_retired_row(
            source_path="phase6/data/sr5_curriculum_wave1/tasks.jsonl",
            source_sha256="0" * 64,
            task_id=task_id,
            row_sha256=row_sha,
        )


def test_historical_validate_jsonl_wave1_and_hard_val() -> None:
    wave1 = historical_validate_jsonl(WAVE1_TASKS, repo_root=REPO_ROOT)
    assert wave1["row_count"] == 120
    assert wave1["retired"] == 96
    assert wave1["active_strict_validated"] == 24
    assert {d["disposition"] for d in wave1["dispositions"]} == {
        DISPOSITION_ACTIVE,
        DISPOSITION_RETIRED,
    }

    if HARD_VAL_TASKS.is_file():
        hard_val = historical_validate_jsonl(HARD_VAL_TASKS, repo_root=REPO_ROOT)
        assert hard_val["retired"] == 4
        assert hard_val["active_strict_validated"] == hard_val["row_count"] - 4
        assert all(
            d["reason"] == REASON_FROZEN_UNOBSERVABLE_LOAN_QUERY
            for d in hard_val["dispositions"]
            if d["disposition"] == DISPOSITION_RETIRED
        )


def test_freeze_request_retirement_is_hash_bound_not_metadata() -> None:
    assert BRIDGE_FREEZE.is_file()
    freeze = json.loads(BRIDGE_FREEZE.read_text(encoding="utf-8"))
    loan = next(
        req
        for req in freeze["requests"]
        if req["cell"]["task_type"] == "loan_repayment_query"
        and req["cell"]["expected_terminal_action"] == "Escalate"
    )
    source_sha = _sha_file(BRIDGE_FREEZE)

    full = resolve_retired_freeze_request(
        loan,
        freeze_source_path="phase6/data/sr6_bridge_l1_candidates/request_freeze.json",
        freeze_source_sha256=source_sha,
    )
    assert full is not None
    assert full.reason == REASON_FROZEN_UNOBSERVABLE_LOAN_QUERY
    assert full.request_id == loan["request_id"]

    # Rebuild projection (no metadata_family_id) still matches uniquely.
    proj = freeze_request_projection(loan)
    rebuilt = resolve_retired_freeze_request(proj)
    assert rebuilt is not None
    assert rebuilt.request_id == full.request_id

    # Metadata-only lookalike must not match without exact projection/request hash.
    forged = dict(proj)
    forged["construction_rng_seed"] = int(forged["construction_rng_seed"]) + 1
    with pytest.raises(ArchivalRetirementError, match="projection_sha256 mismatched"):
        resolve_retired_freeze_request(forged)

    # Identity FWR freeze requests are not freeze-retired.
    identity = next(
        req
        for req in freeze["requests"]
        if req["recipe"].get("adversarial_flag") == "identity_impersonation"
    )
    assert resolve_retired_freeze_request(identity) is None


def test_archival_source_path_ambiguous_sha_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    index = load_retirement_index()
    paths = list(index.source_sha_by_path.items())
    assert paths
    path_a, digest = paths[0]
    path_b = path_a + ".__ambiguous_mirror__"
    ambiguous = type(index)(
        by_source_task=index.by_source_task,
        source_sha_by_path={path_a: digest, path_b: digest},
    )
    monkeypatch.setattr(
        "phase6.plan030_archival_retirement.load_retirement_index",
        lambda manifest_path=None: ambiguous,
    )
    with pytest.raises(ArchivalRetirementError, match="ambiguous source_sha256"):
        archival_source_path_for_file_sha(digest)


def test_summary_payload_digest_excludes_self_field() -> None:
    summary = json.loads(DEFAULT_SUMMARY_PATH.read_text(encoding="utf-8"))
    assert "summary_payload_sha256" in summary
    assert "summary_sha256" not in summary
    declared = summary["summary_payload_sha256"]
    recomputed = summary_payload_sha256(summary)
    assert declared == recomputed
    # Mutating any other field must change the payload digest.
    mutated = dict(summary)
    mutated["retired_count"] = int(mutated["retired_count"]) + 1
    assert summary_payload_sha256(mutated) != declared


def test_freeze_request_index_counts() -> None:
    index = load_freeze_request_index()
    assert len(index.by_source_request) == 28  # 12 bridge + 16 supplemental C
    assert all(
        row.reason == REASON_FROZEN_UNOBSERVABLE_LOAN_QUERY
        for row in index.by_source_request.values()
    )
