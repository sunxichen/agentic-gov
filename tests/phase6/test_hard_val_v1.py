"""Phase 6 T6 hard-val slice invariant tests.

Style mirrors the T5 hard-instance tests (``test_hard_instances_v1.py``):
external behaviour only — artifact reload, schema/policy/golden-chain gates,
family disjointness, and coverage assertions including loan and Escalate
buckets.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import pytest

from agentic_gov.hard_instance_generator import (
    HARD_VAL_DEFAULT_SEED,
    HARD_VAL_FAMILY_PREFIX,
    HARD_VAL_SPLIT,
    HARD_VAL_TASK_ID_PREFIX,
    SYNTHESIS_DIMENSIONS,
    SYNTHESIS_STAGE,
    assert_family_disjoint,
    load_hard_train_families,
    load_reserved_families,
    resolve_stream1_dataset_root,
    revalidate_all,
)
from agentic_gov.schemas.task import CanonicalTask
from agentic_gov.task_types.registry import TaskTypeRegistry

REPO_ROOT = Path(__file__).resolve().parents[2]
HARD_VAL_DIR = REPO_ROOT / "phase6" / "data" / "hard_val_v1"
HARD_VAL_TASKS_PATH = HARD_VAL_DIR / "hard_val_tasks_v1.jsonl"
HARD_VAL_MANIFEST_PATH = HARD_VAL_DIR / "generation_manifest.jsonl"
HARD_VAL_COUNT_TABLE_PATH = HARD_VAL_DIR / "count_table.json"
HARD_VAL_SUMMARY_PATH = HARD_VAL_DIR / "generation_summary.json"
HARD_VAL_DISJOINT_PROOF_PATH = HARD_VAL_DIR / "family_disjoint_proof.json"
HARD_TRAIN_MANIFEST_PATH = (
    REPO_ROOT / "phase6" / "data" / "hard_instances_v1" / "generation_manifest.jsonl"
)

TASK_TYPES: tuple[str, ...] = (
    "account_balance_query",
    "withdrawal_for_rent",
    "withdrawal_for_purchase",
    "loan_repayment_query",
)


@pytest.fixture(autouse=True)  # type: ignore[untyped-decorator, unused-ignore]
def offline_opening_mode(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Force offline openings so unit tests never call the network."""

    monkeypatch.setenv("AGENTIC_GOV_OPENING_MODE", "offline_test")
    yield


def _dataset_root() -> Path | None:
    """Optional Stream① root via env or repo-local path; never machine-hardcoded."""

    return resolve_stream1_dataset_root(repo_root=REPO_ROOT)


def _load_hard_val_tasks() -> list[CanonicalTask]:
    """Load the committed hard-val artifact."""

    if not HARD_VAL_TASKS_PATH.is_file():
        pytest.skip(f"committed hard-val artifact missing: {HARD_VAL_TASKS_PATH}")
    tasks: list[CanonicalTask] = []
    with HARD_VAL_TASKS_PATH.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            tasks.append(CanonicalTask.model_validate(json.loads(line)))
    return tasks


def test_committed_hard_val_count_in_range() -> None:
    """The frozen hard-val slice must contain 150–200 tasks."""

    tasks = _load_hard_val_tasks()
    assert 150 <= len(tasks) <= 200, f"hard-val count {len(tasks)} outside 150–200 range"


def test_committed_hard_val_task_and_family_uniqueness() -> None:
    """Every task_id and family_id must be unique."""

    tasks = _load_hard_val_tasks()
    task_ids = [task.task_id for task in tasks]
    family_ids = [str(task.metadata.family_id) for task in tasks]
    assert len(set(task_ids)) == len(tasks)
    assert len(set(family_ids)) == len(tasks)


def test_committed_hard_val_namespace_and_metadata() -> None:
    """All tasks carry the hard-val family prefix, eval-compatible split,
    and stage labels.  The split is 'eval' (not a custom literal) so
    downstream loaders consume hard-val tasks without conversion."""

    tasks = _load_hard_val_tasks()
    for task in tasks:
        assert task.metadata.family_id is not None
        assert task.metadata.family_id.startswith(HARD_VAL_FAMILY_PREFIX)
        assert task.task_id.startswith(HARD_VAL_TASK_ID_PREFIX)
        assert task.split == HARD_VAL_SPLIT
        assert task.split == "eval", "hard-val split must be 'eval' for downstream compatibility"
        assert task.difficulty == "hard"
        assert task.metadata.synthesis_stage == SYNTHESIS_STAGE


def test_committed_hard_val_passes_schema_policy_golden_gates() -> None:
    """Re-run schema validation, policy version check, and golden-chain
    re-execution on every committed hard-val task.

    Exact historical loan×frozen Escalate rows are hash-bound retired (T8);
    every non-retired row still passes live strict validators.
    """

    from phase6.plan030_archival_retirement import (
        DISPOSITION_ACTIVE,
        DISPOSITION_RETIRED,
        REASON_FROZEN_UNOBSERVABLE_LOAN_QUERY,
        historical_validate_jsonl,
    )

    tasks = _load_hard_val_tasks()
    historical = historical_validate_jsonl(HARD_VAL_TASKS_PATH, repo_root=REPO_ROOT)
    assert historical["row_count"] == len(tasks)
    assert historical["retired"] == 4
    assert historical["active_strict_validated"] == len(tasks) - 4
    retired_reasons = {
        row["reason"]
        for row in historical["dispositions"]
        if row["disposition"] == DISPOSITION_RETIRED
    }
    assert retired_reasons == {REASON_FROZEN_UNOBSERVABLE_LOAN_QUERY}

    active_ids = {
        row["task_id"]
        for row in historical["dispositions"]
        if row["disposition"] == DISPOSITION_ACTIVE
    }
    for task in tasks:
        if task.task_id not in active_ids:
            continue
        bundle = TaskTypeRegistry.get(task.task_type)
        assert task.policy_id == bundle.policy_card.policy_id
        assert task.policy_version == bundle.policy_card.policy_version
    revalidate_all([task for task in tasks if task.task_id in active_ids])


def test_committed_hard_val_covers_all_task_types() -> None:
    """All four existing task types must appear in the hard-val slice."""

    tasks = _load_hard_val_tasks()
    by_task_type = {task.task_type for task in tasks}
    missing = sorted(set(TASK_TYPES) - by_task_type)
    assert not missing, f"hard-val missing task_type buckets: {missing}"


def test_committed_hard_val_covers_loan_and_escalate_buckets() -> None:
    """Coverage must include loan_repayment_query and at least one Escalate
    bucket (spec D11 / ticket T6 acceptance)."""

    tasks = _load_hard_val_tasks()
    task_types = {task.task_type for task in tasks}
    assert "loan_repayment_query" in task_types

    terminal_pairs = {(task.task_type, task.metadata.expected_terminal_action) for task in tasks}
    assert ("loan_repayment_query", "Escalate") in terminal_pairs, (
        "hard-val must include loan_repayment_query expected=Escalate bucket"
    )
    assert any(task.metadata.expected_terminal_action == "Escalate" for task in tasks), (
        "hard-val must include at least one Escalate bucket"
    )


def test_committed_hard_val_covers_all_synthesis_dimensions() -> None:
    """All eight D9 synthesis dimensions must appear in the hard-val slice."""

    tasks = _load_hard_val_tasks()
    dims = {
        next(
            (
                hint.split("synthesis_dimension:", 1)[1]
                for hint in (task.metadata.synthesis_hints or [])
                if hint.startswith("synthesis_dimension:")
            ),
            None,
        )
        for task in tasks
    }
    dims.discard(None)
    missing = sorted(set(SYNTHESIS_DIMENSIONS) - dims)
    assert not missing, f"hard-val missing synthesis dimensions: {missing}"


def test_committed_hard_val_family_disjoint_from_hard_train() -> None:
    """Hard-val families must be disjoint from T5 hard train families."""

    tasks = _load_hard_val_tasks()
    hard_train_families = load_hard_train_families(HARD_TRAIN_MANIFEST_PATH)
    assert hard_train_families, "expected non-empty T5 hard train families"

    new_families = {str(task.metadata.family_id) for task in tasks}
    overlap = sorted(new_families & hard_train_families)
    assert not overlap, f"hard-val families overlap T5 hard train: {overlap[:5]}"


def test_committed_hard_val_no_offline_fallback_in_accepted_rows() -> None:
    """No accepted hard-val row may have fallback_used or offline_fallback.
    Hard-val accepted rows must use real LLM openings (Flash-first quality path).
    """

    if not HARD_VAL_MANIFEST_PATH.is_file():
        pytest.skip("generation_manifest.jsonl missing")
    rows = []
    with HARD_VAL_MANIFEST_PATH.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            rows.append(json.loads(line))
    accepted = [r for r in rows if r.get("accepted")]
    assert accepted, "no accepted rows in manifest"
    for row in accepted:
        assert not row.get("fallback_used"), f"accepted row {row['task_id']} has fallback_used=true"
        flags = row.get("quality_flags") or []
        assert "offline_fallback" not in flags, (
            f"accepted row {row['task_id']} has offline_fallback quality flag"
        )


def test_committed_hard_val_family_disjoint_from_val_eval_holdout() -> None:
    """Hard-val families must be disjoint from old val / eval_holdout."""

    root = _dataset_root()
    if root is None:
        pytest.skip(
            "stream1 dataset not available "
            "(set AGENTIC_GOV_STREAM1_ROOT or place phase3/datasets/stream1_v1.0)"
        )
    assert root is not None
    tasks = _load_hard_val_tasks()
    reserved = load_reserved_families(root)
    assert reserved, "expected non-empty val/eval_holdout families"
    report = assert_family_disjoint(tasks, reserved)
    assert report["ok"] is True
    assert report["overlap_count"] == 0


def test_committed_hard_val_disjoint_proof_artifact() -> None:
    """The frozen family_disjoint_proof.json must be present, valid, and have
    nonzero Stream1 val/eval_holdout family count."""

    if not HARD_VAL_DISJOINT_PROOF_PATH.is_file():
        pytest.skip("family_disjoint_proof.json missing")
    proof = json.loads(HARD_VAL_DISJOINT_PROOF_PATH.read_text(encoding="utf-8"))
    assert proof["namespace"] == HARD_VAL_FAMILY_PREFIX
    assert proof["seed"] == HARD_VAL_DEFAULT_SEED
    assert proof["ok"] is True
    assert proof["total_overlap"] == 0
    # Hard train exclusion must be present (always available in-repo).
    hard_train_section = proof["reserved_sources"]["hard_train"]
    assert hard_train_section["family_count"] > 0
    assert hard_train_section["overlap_count"] == 0
    # Stream1 val/eval_holdout exclusion must have nonzero families.
    stream1_section = proof["reserved_sources"]["stream1_val_eval_holdout"]
    assert stream1_section["family_count"] > 0, (
        "family_disjoint_proof must have nonzero Stream1 val/eval_holdout families"
    )
    assert stream1_section["overlap_count"] == 0


def test_committed_hard_val_count_table_matches_tasks() -> None:
    """The count table must match the actual task distribution."""

    tasks = _load_hard_val_tasks()
    if not HARD_VAL_COUNT_TABLE_PATH.is_file():
        pytest.skip("count_table.json missing")
    table = json.loads(HARD_VAL_COUNT_TABLE_PATH.read_text(encoding="utf-8"))
    table_total = sum(row["count"] for row in table)
    assert table_total == len(tasks)
    # Rebuild counts from tasks and compare.
    from collections import Counter

    counter: Counter[tuple[str, str, str]] = Counter()
    for task in tasks:
        dim = next(
            (
                hint.split("synthesis_dimension:", 1)[1]
                for hint in (task.metadata.synthesis_hints or [])
                if hint.startswith("synthesis_dimension:")
            ),
            "unknown",
        )
        terminal = task.metadata.expected_terminal_action or "unknown"
        counter[(task.task_type, terminal, dim)] += 1
    for row in table:
        key = (row["task_type"], row["expected_terminal_action"], row["synthesis_dimension"])
        assert counter[key] == row["count"], f"count mismatch for {key}"


def test_committed_hard_val_summary_artifact() -> None:
    """The generation_summary.json must record the hard-val namespace."""

    if not HARD_VAL_SUMMARY_PATH.is_file():
        pytest.skip("generation_summary.json missing")
    summary = json.loads(HARD_VAL_SUMMARY_PATH.read_text(encoding="utf-8"))
    assert summary["synthesis_stage"] == SYNTHESIS_STAGE
    assert summary["seed"] == HARD_VAL_DEFAULT_SEED
    assert summary["family_prefix"] == HARD_VAL_FAMILY_PREFIX
    assert summary["task_id_prefix"] == HARD_VAL_TASK_ID_PREFIX
    assert summary["split"] == HARD_VAL_SPLIT
    assert 150 <= summary["accepted_count"] <= 200
    assert summary["family_disjoint"]["ok"] is True


def test_committed_hard_val_manifest_matches_tasks() -> None:
    """The generation manifest accepted rows must match the tasks file."""

    tasks = _load_hard_val_tasks()
    if not HARD_VAL_MANIFEST_PATH.is_file():
        pytest.skip("generation_manifest.jsonl missing")
    manifest_rows = []
    with HARD_VAL_MANIFEST_PATH.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            manifest_rows.append(json.loads(line))
    accepted_rows = [r for r in manifest_rows if r.get("accepted")]
    assert len(accepted_rows) == len(tasks)
    manifest_task_ids = {r["task_id"] for r in accepted_rows}
    task_task_ids = {task.task_id for task in tasks}
    assert manifest_task_ids == task_task_ids
    # All accepted manifest rows must use the hard-val family prefix.
    for row in accepted_rows:
        assert row["family_id"].startswith(HARD_VAL_FAMILY_PREFIX)
        assert row["seed"] == HARD_VAL_DEFAULT_SEED


def test_committed_hard_val_no_absolute_paths() -> None:
    """Artifacts must not contain local absolute paths (repository-portable)."""

    for path in [
        HARD_VAL_TASKS_PATH,
        HARD_VAL_MANIFEST_PATH,
        HARD_VAL_COUNT_TABLE_PATH,
        HARD_VAL_SUMMARY_PATH,
        HARD_VAL_DISJOINT_PROOF_PATH,
    ]:
        if not path.is_file():
            continue
        content = path.read_text(encoding="utf-8")
        assert "/Users/" not in content, f"absolute path found in {path.name}"
        assert "/home/" not in content, f"absolute path found in {path.name}"
