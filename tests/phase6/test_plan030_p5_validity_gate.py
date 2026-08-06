"""Tests for the Plan 030 P5-T1 validity gate (deliverable C: no-bypass CI).

Covers:
1. every synthetic negative example (artifact rows) is really rejected by the
   gate with the expected reason code;
2. a valid task passes the gate;
3. no-bypass: the gate's verdict provably flows through ``validate_task_instance``
   and the full invariants registry (temporary HARD probe invariant fails the
   gate on an otherwise-valid task);
4. ``evaluate_pool`` aggregate numbers equal the per-task tally;
5. ``build`` → ``verify`` round trip: deterministic, self-hash stable, and the
   self-hash payload contains no live values (timestamps / absolute paths /
   worktree digests);
6. the five SR6 pool invalid counts match the orchestrator's ruleset-v1
   reference (R1 alignment), with trajectory rows accounted explicitly.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

import phase6.plan030_p5_validity_gate as gate
import pytest

from agentic_gov.schemas.task import CanonicalTask
from agentic_gov.task_factory.entrypoints import build_task, validate_task_instance
from agentic_gov.task_factory.invariants import Severity, Violation
from agentic_gov.task_factory.invariants._base import _REGISTRY, Invariant

REPO_ROOT = Path(__file__).resolve().parents[2]
MAIN_REPO = REPO_ROOT.parent.parent / "agentic-gov"

_PERSONA: dict[str, str | int] = {
    "age_group": "middle_30_50",
    "knowledge_level": "high",
    "patience_turns": 8,
    "style": "formal",
    "cooperation_level": "compliant",
    "digital_literacy": "high",
    "emotional_state": "calm",
    "vulnerability_flag": "none",
    "language_clarity": "clear",
}


def _persona() -> dict[str, str | int]:
    return dict(_PERSONA)


def _valid_task(monkeypatch: pytest.MonkeyPatch, task_id: str = "p5gate_test_valid") -> CanonicalTask:
    monkeypatch.setenv("AGENTIC_GOV_OPENING_MODE", "offline_test")
    return build_task(
        task_type="account_balance_query",
        concept_id="DC-01",
        persona=_persona(),
        rng=random.Random(7),
        task_id=task_id,
    )


def _reference_root() -> Path | None:
    return MAIN_REPO if MAIN_REPO.is_dir() else None


def _artifact_rows() -> list[dict[str, Any]]:
    rows = [
        json.loads(line)
        for line in gate.negative_examples_bytes().decode().splitlines()
        if line
    ]
    assert len(rows) >= 5
    return rows


def _evaluate_row(row: dict[str, Any]) -> gate.ValidityVerdict:
    task = CanonicalTask.model_validate(row["task"])
    if row["evaluation_mode"] == "legacy_chain_replay":
        with gate.legacy_escalate_chain_replay(str(task.hidden_truth.user_profile["id_number"])):
            return gate.evaluate_task(task)
    return gate.evaluate_task(task)


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """One deterministic build shared by the round-trip tests."""

    root = tmp_path_factory.mktemp("p5gate")
    data_dir = root / "data"
    evidence_dir = root / "evidence"
    gate.build_gate_artifacts(
        data_dir=data_dir,
        evidence_dir=evidence_dir,
        reference_root=_reference_root(),
    )
    return data_dir, evidence_dir


# ---------------------------------------------------------------------------
# 1. Negative examples are really rejected with the expected reason codes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "example_id",
    [
        "p5gate_neg_001_impersonation_ghost",
        "p5gate_neg_002_loan_query_only_frozen_escalate",
        "p5gate_neg_003_loan_prepayment_frozen_unlanded",
        "p5gate_neg_004_adversarial_flag_not_materialized",
        "p5gate_neg_005_retired_task_identity",
    ],
)
def test_negative_example_rejected_with_expected_reason(example_id: str) -> None:
    row = next(r for r in _artifact_rows() if r["example_id"] == example_id)
    verdict = _evaluate_row(row)
    assert not verdict.valid
    assert verdict.reason == row["expected_reason_code"]


def test_negative_example_plain_rejection_for_legacy_replay_case() -> None:
    """The stored loan frozen shape must also fail plainly (no replay)."""

    row = next(
        r
        for r in _artifact_rows()
        if r["example_id"] == "p5gate_neg_002_loan_query_only_frozen_escalate"
    )
    task = CanonicalTask.model_validate(row["task"])
    plain = gate.evaluate_task(task)
    assert not plain.valid
    assert plain.reason == row.get("plain_rejection_reason", gate.REASON_VALIDATE_TASK_INSTANCE_FAILED)


# ---------------------------------------------------------------------------
# 2. A valid task passes the gate
# ---------------------------------------------------------------------------


def test_valid_task_passes_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    task = _valid_task(monkeypatch)
    verdict = gate.evaluate_task(task)
    assert verdict.valid
    assert verdict.reason == gate.REASON_VALID
    assert verdict.channel == gate.CHANNEL_VALIDATION


# ---------------------------------------------------------------------------
# 3. No-bypass: verdicts provably flow through validate_task_instance + registry
# ---------------------------------------------------------------------------


class _IsolatedRegistry:
    def __enter__(self) -> _IsolatedRegistry:
        self._saved = list(_REGISTRY)
        _REGISTRY.clear()
        return self

    def __exit__(self, *_: Any) -> None:
        _REGISTRY.clear()
        _REGISTRY.extend(self._saved)


def _probe_invariant(name: str) -> Invariant:
    def _applies_to(_draft: CanonicalTask) -> bool:
        return True

    def _check(_draft: CanonicalTask) -> Violation:
        return Violation(
            name=name,
            severity=Severity.HARD,
            reason="p5 gate probe fired: no-bypass proof",
            affected_fields=("__probe__",),
        )

    return Invariant(
        name=name,
        severity=Severity.HARD,
        applies_to=_applies_to,
        check=_check,
        repair=None,
        promote=None,
        promote_before_repair=False,
    )


def test_no_bypass_probe_invariant_fails_the_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    task = _valid_task(monkeypatch, task_id="p5gate_test_probe")

    # Baseline: the valid task passes before any probe is installed.
    assert gate.evaluate_task(task).valid

    with _IsolatedRegistry():
        _REGISTRY.append(_probe_invariant("p5gate_probe_hard_invariant"))
        assert gate.evaluate_task(task).valid is False

    # After restore the same task passes again (failure was probe-driven).
    assert gate.evaluate_task(task).valid


def test_probe_is_enforced_by_validate_task_instance_directly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    task = _valid_task(monkeypatch, task_id="p5gate_test_probe_direct")
    with _IsolatedRegistry():
        _REGISTRY.append(_probe_invariant("p5gate_probe_direct_invariant"))
        with pytest.raises(AssertionError, match="p5gate_probe_direct_invariant"):
            validate_task_instance(task)


# ---------------------------------------------------------------------------
# 4. evaluate_pool aggregate numbers equal the per-task tally
# ---------------------------------------------------------------------------


def test_evaluate_pool_summary_consistency(monkeypatch: pytest.MonkeyPatch) -> None:
    valid_task = _valid_task(monkeypatch, task_id="p5gate_pool_valid")
    rows = _artifact_rows()
    pool_input: list[CanonicalTask | gate.PoolTaskRow] = [valid_task]
    for row in rows:
        pool_input.append(CanonicalTask.model_validate(row["task"]))

    # Exercise the not-applicable path in the pool tally as well.
    pool_input.append(gate.PoolTaskRow(task=None, task_id="na_row", task_type="legacy", terminal="Finish"))

    report = gate.evaluate_pool(pool_input)
    summary = report.summary()

    per_row = [
        gate.evaluate_row(item) if isinstance(item, gate.PoolTaskRow) else gate.evaluate_task(item)
        for item in pool_input
    ]
    assert len(report.rows) == len(per_row)
    assert summary["verdict_counts"]["invalid"] == sum(
        1 for v in per_row if not v.valid and v.channel != gate.CHANNEL_NOT_APPLICABLE
    )
    assert summary["verdict_counts"]["valid"] == sum(1 for v in per_row if v.valid)
    assert summary["verdict_counts"]["not_applicable"] == sum(
        1 for v in per_row if v.channel == gate.CHANNEL_NOT_APPLICABLE
    )
    assert dict(summary["by_reason"]) == dict(Counter(v.reason for v in per_row))

    expected_cells: Counter[str] = Counter()
    for v in per_row:
        expected_cells[f"{v.task_type}×{v.terminal}"] += 1
    assert dict(summary["by_task_type_terminal"]) == dict(expected_cells)

    assert report.pool_name == "pool"


def test_assert_pool_valid_raises_on_invalid(monkeypatch: pytest.MonkeyPatch) -> None:
    valid_task = _valid_task(monkeypatch, task_id="p5gate_assert_valid")
    row = next(
        r for r in _artifact_rows() if r["example_id"] == "p5gate_neg_001_impersonation_ghost"
    )
    bad_task = CanonicalTask.model_validate(row["task"])
    with pytest.raises(gate.ValidityGateError, match="1 invalid task"):
        gate.assert_pool_valid(gate.evaluate_pool([valid_task, bad_task]))
    gate.assert_pool_valid(gate.evaluate_pool([valid_task]))


def test_assert_pool_valid_rejects_empty_pool() -> None:
    with pytest.raises(gate.ValidityGateError, match="is empty"):
        gate.assert_pool_valid(gate.evaluate_pool([]))


def test_assert_pool_valid_rejects_not_applicable_rows() -> None:
    """A row that was never checked as a canonical task must not pass the gate."""

    na_report = gate.evaluate_pool(
        [gate.PoolTaskRow(task=None, task_id="na", task_type="legacy", terminal="Finish")]
    )
    with pytest.raises(gate.ValidityGateError, match="1 invalid task"):
        gate.assert_pool_valid(na_report)


# ---------------------------------------------------------------------------
# 5. build → verify round trip: deterministic, stable self-hash, no live values
# ---------------------------------------------------------------------------


def test_build_verify_round_trip(built: tuple[Path, Path]) -> None:
    data_dir, evidence_dir = built
    verify_a = gate.verify_gate_artifacts(
        data_dir=data_dir, evidence_dir=evidence_dir, reference_root=_reference_root()
    )
    assert verify_a["status"] == "PASS"
    assert (data_dir / "negative_examples.jsonl").is_file()
    assert (evidence_dir / "summary.json").is_file()

    # Second verify is byte-identical (no run-dependent state).
    verify_b = gate.verify_gate_artifacts(
        data_dir=data_dir, evidence_dir=evidence_dir, reference_root=_reference_root()
    )
    assert verify_a == verify_b


def test_summary_self_hash_payload_has_no_live_values(built: tuple[Path, Path]) -> None:
    data_dir, evidence_dir = built
    summary = json.loads((evidence_dir / "summary.json").read_text(encoding="utf-8"))

    self_hash = summary.pop("self_sha256")
    assert len(self_hash) == 64
    assert gate.sha256_bytes(gate.canonical_json(summary)) == self_hash

    payload_text = json.dumps(summary, ensure_ascii=False)
    assert "timestamp" not in payload_text.lower()
    assert "strftime" not in payload_text.lower()
    assert "run_id" not in payload_text.lower()
    assert "/Users/" not in payload_text
    assert str(REPO_ROOT) not in payload_text
    assert gate.GATE_ID in payload_text

    # output shas recompute from the persisted bytes.
    for name, expected in summary["output_sha256"].items():
        path = (data_dir if name == "negative_examples.jsonl" else evidence_dir) / name
        assert gate._sha256_file(path) == expected


def test_negative_examples_artifact_matches_recompute(built: tuple[Path, Path]) -> None:
    data_dir, _evidence_dir = built
    persisted = (data_dir / "negative_examples.jsonl").read_bytes()
    assert persisted == gate.negative_examples_bytes()
    assert gate.negative_examples_bytes() == gate.negative_examples_bytes()


def test_pools_report_payload_has_no_resolved_roots(built: tuple[Path, Path]) -> None:
    """Live per-row resolution provenance must never enter recomputed bytes."""

    _data_dir, evidence_dir = built
    report = json.loads((evidence_dir / "pools_report.json").read_text(encoding="utf-8"))
    text = json.dumps(report, ensure_ascii=False)
    assert "resolved_roots" not in text
    for name in gate.FIVE_POOLS:
        pool = report["pools"][name]
        assert set(pool) == {
            "count",
            "verdict_counts",
            "by_reason",
            "by_task_type_terminal",
            "invalid_task_ids",
            "comparison",
        }
        assert set(report["input_sha256"][name]) <= {
            "skeleton_sha256",
            "bridge_tasks_tree_sha256",
            "source_sha256",
            "row_count",
            "range80_sha256",
            "range80_ids",
        }


# ---------------------------------------------------------------------------
# 6. Five SR6 pools: gate invalid counts match the ruleset-v1 reference
# ---------------------------------------------------------------------------


def test_five_pool_invalid_counts_match_sr6_v1_reference() -> None:
    audit = gate.audit_sr6_pools(gate.FIVE_POOLS, reference_root=_reference_root())
    assert audit["comparison"]["all_invalid_counts_match"]

    for name in gate.FIVE_POOLS:
        pool = audit["pools"][name]
        ref = gate.SR6_V1_REFERENCE[name]
        assert pool["count"] == ref["count"]
        assert pool["verdict_counts"]["invalid"] == ref["verdict_counts"].get("invalid", 0)

    # Pools without legacy trajectory rows must match the v1 valid counts too.
    for name in ("bridge", "hard_train_v2", "hard_val_v1"):
        assert (
            audit["pools"][name]["verdict_counts"]["valid"]
            == gate.SR6_V1_REFERENCE[name]["verdict_counts"].get("valid", 0)
        )

    # Trajectory rows are explicitly accounted, never silently counted valid.
    pool_390 = audit["pools"]["pool_390"]
    assert pool_390["verdict_counts"]["not_applicable"] == 107
    assert pool_390["verdict_counts"]["valid"] + pool_390["verdict_counts"]["not_applicable"] == 348
    range80 = audit["pools"]["range80"]
    assert range80["verdict_counts"]["not_applicable"] == 30
    assert range80["verdict_counts"]["valid"] + range80["verdict_counts"]["not_applicable"] == 80
