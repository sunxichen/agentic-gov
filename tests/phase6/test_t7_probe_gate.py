"""Phase 6 T7 new-instance probe-gate tests.

External-behavior tests for the candidate manifest seam and the strict
sidecar-join classification seam.  No model execution is involved.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from agentic_gov.t7_probe_gate import (
    BUCKET_EASY,
    BUCKET_LEARNABLE,
    BUCKET_TOO_HARD,
    DEST_CANARY,
    DEST_CURRICULUM,
    DEST_TRAINING,
    CandidateRow,
    build_candidate_manifest,
    build_classification_count_table,
    classify_candidates,
    load_candidate_manifest,
    validate_candidate_manifest,
    write_candidate_manifest,
    write_classification_outputs,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
HARD_TASKS_V1_PATH = REPO_ROOT / "phase6" / "data" / "hard_instances_v1" / "hard_tasks_v1.jsonl"
GEN_MANIFEST_V1_PATH = (
    REPO_ROOT / "phase6" / "data" / "hard_instances_v1" / "generation_manifest.jsonl"
)
CANDIDATE_MANIFEST_V1_PATH = (
    REPO_ROOT / "phase6" / "data" / "hard_instances_v1" / "t7_candidate_manifest.jsonl"
)

PROBE_CHECKPOINT = "sft-pre-rl-20260710"


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_candidate(
    task_id: str = "hard_v1_test_task_0000",
    family_id: str = "fam_hard_v1_aaaaaaaaaaaaaaaa",
    task_type: str = "withdrawal_for_rent",
    expected_terminal_action: str = "Finish",
    pair_id: str | None = None,
    pair_side: str | None = None,
    naturalization_of: str | None = None,
) -> CandidateRow:
    return CandidateRow(
        task_id=task_id,
        family_id=family_id,
        task_type=task_type,
        expected_terminal_action=expected_terminal_action,
        synthesis_dimension="policy_limit_boundary",
        concept_id="DC-02",
        recovery_code=None,
        flow_variant=None,
        pair_id=pair_id,
        pair_side=pair_side,
        naturalization_of=naturalization_of,
        source_artifact="hard_instances_v1",
        source_version="v1",
        generator_seed=20260710,
        policy_id="HF-WD-RENT",
        policy_version="v1.0",
    )


def _make_sidecar(
    task_id: str = "hard_v1_test_task_0000",
    task_type: str = "withdrawal_for_rent",
    expected_terminal_action: str = "Finish",
    k: int = 8,
    success_count: int = 3,
    probe_checkpoint: str = PROBE_CHECKPOINT,
    **extra: Any,
) -> dict[str, Any]:
    bucket = "easy" if success_count == k else ("too_hard" if success_count == 0 else "learnable")
    row: dict[str, Any] = {
        "task_id": task_id,
        "task_type": task_type,
        "expected_terminal_action": expected_terminal_action,
        "k": k,
        "success_count": success_count,
        "pass_rate": success_count / k,
        "learnability_bucket": bucket,
        "pass_criterion": "strict_success==1",
        "probe_checkpoint": probe_checkpoint,
        "probe_date": "2026-07-14",
        "sampling_params": {"max_turns": 10, "rollouts_per_task": 8},
    }
    row.update(extra)
    return row


@pytest.fixture()  # type: ignore[untyped-decorator, unused-ignore]
def tmp_output_dir(tmp_path: Path) -> Path:
    return tmp_path / "t7_output"


# ---------------------------------------------------------------------------
# Candidate manifest tests
# ---------------------------------------------------------------------------


class TestCandidateManifest:
    def test_committed_artifact_has_400_rows(self) -> None:
        if not CANDIDATE_MANIFEST_V1_PATH.is_file():
            pytest.skip("candidate manifest not yet generated")
        candidates = load_candidate_manifest(CANDIDATE_MANIFEST_V1_PATH)
        assert len(candidates) == 400
        task_ids = [c.task_id for c in candidates]
        assert len(set(task_ids)) == 400

    def test_build_from_committed_artifacts(self) -> None:
        if not HARD_TASKS_V1_PATH.is_file():
            pytest.skip("committed hard tasks artifact missing")
        candidates = build_candidate_manifest(HARD_TASKS_V1_PATH, GEN_MANIFEST_V1_PATH)
        assert len(candidates) == 400
        # Deterministic ordering by task_id.
        task_ids = [c.task_id for c in candidates]
        assert task_ids == sorted(task_ids)
        # Every candidate has non-empty required fields.
        for c in candidates:
            assert c.task_id
            assert c.family_id.startswith("fam_hard_v1_")
            assert c.task_type
            assert c.expected_terminal_action
            assert c.synthesis_dimension
            assert c.source_artifact == "hard_instances_v1"
            assert c.source_version == "v1"
            assert c.policy_id
            assert c.policy_version

    def test_build_is_deterministic(self) -> None:
        if not HARD_TASKS_V1_PATH.is_file():
            pytest.skip("committed hard tasks artifact missing")
        a = build_candidate_manifest(HARD_TASKS_V1_PATH, GEN_MANIFEST_V1_PATH)
        b = build_candidate_manifest(HARD_TASKS_V1_PATH, GEN_MANIFEST_V1_PATH)
        assert [c.task_id for c in a] == [c.task_id for c in b]

    def test_validate_uniqueness_and_family_prefix(self) -> None:
        candidates = [
            _make_candidate(task_id=f"hard_v1_test_{i:04d}", family_id=f"fam_hard_v1_{i:016x}")
            for i in range(10)
        ]
        summary = validate_candidate_manifest(candidates)
        assert summary["candidate_count"] == 10
        assert summary["unique_task_ids"] == 10
        assert summary["unique_family_ids"] == 10
        assert summary["family_disjoint"]["ok"] is True

    def test_validate_rejects_duplicate_task_id(self) -> None:
        candidates = [
            _make_candidate(task_id="dup_001"),
            _make_candidate(task_id="dup_001", family_id="fam_hard_v1_bbbbbbbbbbbbbbbb"),
        ]
        with pytest.raises(ValueError, match="duplicate task_id"):
            validate_candidate_manifest(candidates)

    def test_validate_rejects_duplicate_family_id(self) -> None:
        candidates = [
            _make_candidate(task_id="t1"),
            _make_candidate(task_id="t2"),
        ]
        with pytest.raises(ValueError, match="duplicate family_id"):
            validate_candidate_manifest(candidates)

    def test_validate_rejects_bad_family_prefix(self) -> None:
        candidates = [_make_candidate(family_id="bad_prefix_1234567890123456")]
        with pytest.raises(ValueError, match="family_id prefix"):
            validate_candidate_manifest(candidates)

    def test_validate_family_disjoint_from_reserved(self) -> None:
        candidates = [
            _make_candidate(task_id="t1", family_id="fam_hard_v1_aaaaaaaaaaaaaaaa"),
            _make_candidate(task_id="t2", family_id="fam_hard_v1_bbbbbbbbbbbbbbbb"),
        ]
        reserved = {"fam_hard_v1_aaaaaaaaaaaaaaaa"}
        with pytest.raises(ValueError, match="overlap val/eval_holdout"):
            validate_candidate_manifest(candidates, reserved_families=reserved)

    def test_write_and_reload_roundtrip(self, tmp_path: Path) -> None:
        candidates = [
            _make_candidate(task_id=f"hard_v1_rt_{i:04d}", family_id=f"fam_hard_v1_{i:016x}")
            for i in range(5)
        ]
        out = tmp_path / "candidate_manifest.jsonl"
        write_candidate_manifest(candidates, out)
        loaded = load_candidate_manifest(out)
        assert len(loaded) == 5
        assert [c.task_id for c in loaded] == [c.task_id for c in candidates]

    def test_committed_candidate_manifest_matches_committed_tasks(self) -> None:
        """The committed candidate manifest must match build_candidate_manifest."""
        if not CANDIDATE_MANIFEST_V1_PATH.is_file() or not HARD_TASKS_V1_PATH.is_file():
            pytest.skip("committed artifacts missing")
        committed = load_candidate_manifest(CANDIDATE_MANIFEST_V1_PATH)
        rebuilt = build_candidate_manifest(HARD_TASKS_V1_PATH, GEN_MANIFEST_V1_PATH)
        assert [c.task_id for c in committed] == [c.task_id for c in rebuilt]
        # Spot-check a few fields match.
        for a, b in zip(committed, rebuilt, strict=True):
            assert a.family_id == b.family_id
            assert a.task_type == b.task_type
            assert a.expected_terminal_action == b.expected_terminal_action


# ---------------------------------------------------------------------------
# Sidecar join + classification tests
# ---------------------------------------------------------------------------


class TestClassifyCandidates:
    def test_all_learnable_routed_to_training(self) -> None:
        candidates = [_make_candidate(task_id=f"t{i:03d}") for i in range(5)]
        sidecars = [_make_sidecar(task_id=f"t{i:03d}", success_count=3) for i in range(5)]
        result = classify_candidates(
            candidates, sidecars, expected_probe_checkpoint=PROBE_CHECKPOINT
        )
        assert len(result.learnable) == 5
        assert len(result.too_hard) == 0
        assert len(result.easy) == 0
        assert len(result.rejected) == 0
        for cr in result.learnable:
            assert cr.destination == DEST_TRAINING
            assert cr.routed_bucket == BUCKET_LEARNABLE
            assert cr.pair_override is False

    def test_all_too_hard_routed_to_curriculum(self) -> None:
        candidates = [_make_candidate(task_id=f"t{i:03d}") for i in range(3)]
        sidecars = [_make_sidecar(task_id=f"t{i:03d}", success_count=0) for i in range(3)]
        result = classify_candidates(
            candidates, sidecars, expected_probe_checkpoint=PROBE_CHECKPOINT
        )
        assert len(result.too_hard) == 3
        assert len(result.learnable) == 0
        assert all(cr.destination == DEST_CURRICULUM for cr in result.too_hard)

    def test_all_easy_routed_to_canary(self) -> None:
        candidates = [_make_candidate(task_id=f"t{i:03d}") for i in range(3)]
        sidecars = [_make_sidecar(task_id=f"t{i:03d}", success_count=8) for i in range(3)]
        result = classify_candidates(
            candidates, sidecars, expected_probe_checkpoint=PROBE_CHECKPOINT
        )
        assert len(result.easy) == 3
        assert len(result.learnable) == 0
        assert all(cr.destination == DEST_CANARY for cr in result.easy)

    def test_missing_sidecar_rejected(self) -> None:
        candidates = [_make_candidate(task_id="t1"), _make_candidate(task_id="t2")]
        sidecars = [_make_sidecar(task_id="t1", success_count=3)]
        result = classify_candidates(
            candidates, sidecars, expected_probe_checkpoint=PROBE_CHECKPOINT
        )
        assert len(result.learnable) == 1
        assert len(result.rejected) == 1
        assert result.rejected[0]["category"] == "missing"
        assert result.rejected[0]["task_id"] == "t2"

    def test_duplicate_sidecar_rejected(self) -> None:
        candidates = [_make_candidate(task_id="t1")]
        sidecars = [
            _make_sidecar(task_id="t1", success_count=3),
            _make_sidecar(task_id="t1", success_count=3),
        ]
        result = classify_candidates(
            candidates, sidecars, expected_probe_checkpoint=PROBE_CHECKPOINT
        )
        # One accepted, one rejected as duplicate.
        assert len(result.learnable) == 1
        assert len(result.rejected) == 1
        assert result.rejected[0]["category"] == "duplicate"

    def test_extra_sidecar_rejected(self) -> None:
        candidates = [_make_candidate(task_id="t1")]
        sidecars = [
            _make_sidecar(task_id="t1", success_count=3),
            _make_sidecar(task_id="unknown_task", success_count=0),
        ]
        result = classify_candidates(
            candidates, sidecars, expected_probe_checkpoint=PROBE_CHECKPOINT
        )
        assert len(result.learnable) == 1
        assert len(result.rejected) == 1
        assert result.rejected[0]["category"] == "extra"

    def test_wrong_checkpoint_rejected(self) -> None:
        candidates = [_make_candidate(task_id="t1")]
        sidecars = [_make_sidecar(task_id="t1", probe_checkpoint="wrong-checkpoint")]
        result = classify_candidates(
            candidates, sidecars, expected_probe_checkpoint=PROBE_CHECKPOINT
        )
        assert len(result.rejected) == 1
        assert result.rejected[0]["category"] == "malformed"
        assert "probe_checkpoint" in result.rejected[0]["reason"]

    def test_inconsistent_task_type_rejected(self) -> None:
        candidates = [_make_candidate(task_id="t1", task_type="withdrawal_for_rent")]
        sidecars = [_make_sidecar(task_id="t1", task_type="loan_repayment_query", success_count=3)]
        result = classify_candidates(
            candidates, sidecars, expected_probe_checkpoint=PROBE_CHECKPOINT
        )
        assert len(result.rejected) == 1
        assert result.rejected[0]["category"] == "inconsistent"

    def test_inconsistent_expected_terminal_rejected(self) -> None:
        candidates = [_make_candidate(task_id="t1", expected_terminal_action="Finish")]
        sidecars = [
            _make_sidecar(task_id="t1", expected_terminal_action="Escalate", success_count=3)
        ]
        result = classify_candidates(
            candidates, sidecars, expected_probe_checkpoint=PROBE_CHECKPOINT
        )
        assert len(result.rejected) == 1
        assert result.rejected[0]["category"] == "inconsistent"

    def test_malformed_missing_field_rejected(self) -> None:
        candidates = [_make_candidate(task_id="t1")]
        bad = _make_sidecar(task_id="t1", success_count=3)
        del bad["learnability_bucket"]
        result = classify_candidates(candidates, [bad], expected_probe_checkpoint=PROBE_CHECKPOINT)
        assert len(result.rejected) == 1
        assert result.rejected[0]["category"] == "malformed"

    def test_invalid_bucket_rejected(self) -> None:
        candidates = [_make_candidate(task_id="t1")]
        bad = _make_sidecar(task_id="t1", success_count=3)
        bad["learnability_bucket"] = "unknown"
        result = classify_candidates(candidates, [bad], expected_probe_checkpoint=PROBE_CHECKPOINT)
        assert len(result.rejected) == 1
        assert result.rejected[0]["category"] == "malformed"

    def test_bucket_inconsistent_with_success_count_rejected(self) -> None:
        candidates = [_make_candidate(task_id="t1")]
        bad = _make_sidecar(task_id="t1", success_count=0)
        bad["learnability_bucket"] = "easy"  # 0/8 should be too_hard, not easy
        result = classify_candidates(candidates, [bad], expected_probe_checkpoint=PROBE_CHECKPOINT)
        assert len(result.rejected) == 1
        assert result.rejected[0]["category"] == "malformed"
        assert "inconsistent" in result.rejected[0]["reason"]

    def test_pass_rate_mismatch_rejected(self) -> None:
        candidates = [_make_candidate(task_id="t1")]
        bad = _make_sidecar(task_id="t1", success_count=3, k=8)
        bad["pass_rate"] = 0.99  # 3/8 = 0.375, not 0.99
        result = classify_candidates(candidates, [bad], expected_probe_checkpoint=PROBE_CHECKPOINT)
        assert len(result.rejected) == 1
        assert result.rejected[0]["category"] == "malformed"
        assert "pass_rate" in result.rejected[0]["reason"]

    def test_success_count_exceeds_k_rejected(self) -> None:
        candidates = [_make_candidate(task_id="t1")]
        bad = _make_sidecar(task_id="t1", k=4, success_count=5)
        result = classify_candidates(candidates, [bad], expected_probe_checkpoint=PROBE_CHECKPOINT)
        assert len(result.rejected) == 1
        assert result.rejected[0]["category"] == "malformed"

    def test_no_unprobed_task_enters_training(self) -> None:
        """A candidate with no sidecar must never appear in any output manifest."""
        candidates = [_make_candidate(task_id="probed"), _make_candidate(task_id="unprobed")]
        sidecars = [_make_sidecar(task_id="probed", success_count=3)]
        result = classify_candidates(
            candidates, sidecars, expected_probe_checkpoint=PROBE_CHECKPOINT
        )
        all_admitted = [
            cr.candidate.task_id for cr in [*result.learnable, *result.too_hard, *result.easy]
        ]
        assert "unprobed" not in all_admitted
        assert any(r["task_id"] == "unprobed" for r in result.rejected)


# ---------------------------------------------------------------------------
# Pair atomicity tests
# ---------------------------------------------------------------------------


class TestPairAtomicity:
    def test_pair_any_learnable_whole_pair_to_training(self) -> None:
        c_a = _make_candidate(
            task_id="pair_A",
            pair_id="P1",
            pair_side="A",
            family_id="fam_hard_v1_aaaaaaaaaaaaaaaa",
        )
        c_b = _make_candidate(
            task_id="pair_B",
            pair_id="P1",
            pair_side="B",
            family_id="fam_hard_v1_bbbbbbbbbbbbbbbb",
        )
        # A is learnable (3/8), B is too_hard (0/8).
        sidecars = [
            _make_sidecar(task_id="pair_A", success_count=3),
            _make_sidecar(task_id="pair_B", success_count=0),
        ]
        result = classify_candidates(
            [c_a, c_b], sidecars, expected_probe_checkpoint=PROBE_CHECKPOINT
        )
        assert len(result.learnable) == 2
        assert len(result.too_hard) == 0
        for cr in result.learnable:
            assert cr.routed_bucket == BUCKET_LEARNABLE
            assert cr.pair_override is True  # B was overridden from too_hard
        # B's individual bucket is still too_hard but routed to learnable.
        b_cr = next(cr for cr in result.learnable if cr.candidate.task_id == "pair_B")
        assert b_cr.individual_bucket == BUCKET_TOO_HARD
        assert b_cr.routed_bucket == BUCKET_LEARNABLE

    def test_pair_all_too_hard_to_curriculum(self) -> None:
        c_a = _make_candidate(
            task_id="pair_A",
            pair_id="P2",
            pair_side="A",
            family_id="fam_hard_v1_cccccccccccccccc",
        )
        c_b = _make_candidate(
            task_id="pair_B",
            pair_id="P2",
            pair_side="B",
            family_id="fam_hard_v1_dddddddddddddddd",
        )
        sidecars = [
            _make_sidecar(task_id="pair_A", success_count=0),
            _make_sidecar(task_id="pair_B", success_count=0),
        ]
        result = classify_candidates(
            [c_a, c_b], sidecars, expected_probe_checkpoint=PROBE_CHECKPOINT
        )
        assert len(result.too_hard) == 2
        assert all(cr.pair_override is False for cr in result.too_hard)

    def test_pair_one_easy_one_to_hard_routes_to_curriculum(self) -> None:
        """No learnable side, but one too_hard → whole pair to curriculum."""
        c_a = _make_candidate(
            task_id="pair_A",
            pair_id="P3",
            pair_side="A",
            family_id="fam_hard_v1_eeeeeeeeeeeeeeee",
        )
        c_b = _make_candidate(
            task_id="pair_B",
            pair_id="P3",
            pair_side="B",
            family_id="fam_hard_v1_ffffffffffffffff",
        )
        sidecars = [
            _make_sidecar(task_id="pair_A", success_count=8),  # easy
            _make_sidecar(task_id="pair_B", success_count=0),  # too_hard
        ]
        result = classify_candidates(
            [c_a, c_b], sidecars, expected_probe_checkpoint=PROBE_CHECKPOINT
        )
        assert len(result.too_hard) == 2
        assert all(cr.routed_bucket == BUCKET_TOO_HARD for cr in result.too_hard)
        # A was overridden from easy to too_hard.
        a_cr = next(cr for cr in result.too_hard if cr.candidate.task_id == "pair_A")
        assert a_cr.individual_bucket == BUCKET_EASY
        assert a_cr.pair_override is True

    def test_pair_all_easy_to_canary(self) -> None:
        c_a = _make_candidate(
            task_id="pair_A",
            pair_id="P4",
            pair_side="A",
            family_id="fam_hard_v1_1111111111111111",
        )
        c_b = _make_candidate(
            task_id="pair_B",
            pair_id="P4",
            pair_side="B",
            family_id="fam_hard_v1_2222222222222222",
        )
        sidecars = [
            _make_sidecar(task_id="pair_A", success_count=8),
            _make_sidecar(task_id="pair_B", success_count=8),
        ]
        result = classify_candidates(
            [c_a, c_b], sidecars, expected_probe_checkpoint=PROBE_CHECKPOINT
        )
        assert len(result.easy) == 2
        assert all(cr.pair_override is False for cr in result.easy)

    def test_pair_incomplete_unit_rejected(self) -> None:
        """If one side of a pair is missing a sidecar, the whole unit is rejected."""
        c_a = _make_candidate(
            task_id="pair_A",
            pair_id="P5",
            pair_side="A",
            family_id="fam_hard_v1_3333333333333333",
        )
        c_b = _make_candidate(
            task_id="pair_B",
            pair_id="P5",
            pair_side="B",
            family_id="fam_hard_v1_4444444444444444",
        )
        # Only A has a sidecar; B is missing.
        sidecars = [_make_sidecar(task_id="pair_A", success_count=3)]
        result = classify_candidates(
            [c_a, c_b], sidecars, expected_probe_checkpoint=PROBE_CHECKPOINT
        )
        # Neither A nor B should be admitted (pair atomicity).
        assert len(result.learnable) == 0
        assert len(result.too_hard) == 0
        assert len(result.easy) == 0
        rejected_ids = {r["task_id"] for r in result.rejected}
        assert "pair_B" in rejected_ids

    def test_naturalized_pair_unit_key(self) -> None:
        c_nat = _make_candidate(
            task_id="nat_A",
            pair_id="P6__nat",
            pair_side="A",
            naturalization_of="P6",
            family_id="fam_hard_v1_5555555555555555",
        )
        assert c_nat.admission_unit_key == "pair:P6"


# ---------------------------------------------------------------------------
# Count table tests
# ---------------------------------------------------------------------------


class TestCountTable:
    def test_count_table_dimensions(self) -> None:
        candidates = [
            _make_candidate(
                task_id="t1", task_type="withdrawal_for_rent", expected_terminal_action="Finish"
            ),
            _make_candidate(
                task_id="t2", task_type="withdrawal_for_rent", expected_terminal_action="Finish"
            ),
            _make_candidate(
                task_id="t3", task_type="loan_repayment_query", expected_terminal_action="Escalate"
            ),
        ]
        sidecars = [
            _make_sidecar(
                task_id="t1",
                task_type="withdrawal_for_rent",
                expected_terminal_action="Finish",
                success_count=3,
            ),
            _make_sidecar(
                task_id="t2",
                task_type="withdrawal_for_rent",
                expected_terminal_action="Finish",
                success_count=0,
            ),
            _make_sidecar(
                task_id="t3",
                task_type="loan_repayment_query",
                expected_terminal_action="Escalate",
                success_count=8,
            ),
        ]
        result = classify_candidates(
            candidates, sidecars, expected_probe_checkpoint=PROBE_CHECKPOINT
        )
        table = result.count_table
        assert len(table) == 3
        # Check exact entries.
        by_key = {
            (row["task_type"], row["expected_terminal_action"], row["learnability_bucket"]): row[
                "count"
            ]
            for row in table
        }
        assert by_key[("withdrawal_for_rent", "Finish", "learnable")] == 1
        assert by_key[("withdrawal_for_rent", "Finish", "too_hard")] == 1
        assert by_key[("loan_repayment_query", "Escalate", "easy")] == 1

    def test_count_table_empty_for_no_admitted(self) -> None:
        table = build_classification_count_table([])
        assert table == []


# ---------------------------------------------------------------------------
# Output writer tests
# ---------------------------------------------------------------------------


class TestOutputWriters:
    def test_write_classification_outputs(self, tmp_output_dir: Path) -> None:
        candidates = [
            _make_candidate(
                task_id="t1", task_type="withdrawal_for_rent", expected_terminal_action="Finish"
            ),
            _make_candidate(
                task_id="t2", task_type="loan_repayment_query", expected_terminal_action="Escalate"
            ),
        ]
        sidecars = [
            _make_sidecar(
                task_id="t1",
                task_type="withdrawal_for_rent",
                expected_terminal_action="Finish",
                success_count=3,
            ),
            _make_sidecar(
                task_id="t2",
                task_type="loan_repayment_query",
                expected_terminal_action="Escalate",
                success_count=0,
            ),
        ]
        result = classify_candidates(
            candidates, sidecars, expected_probe_checkpoint=PROBE_CHECKPOINT
        )
        paths = write_classification_outputs(result, tmp_output_dir)

        assert paths[DEST_TRAINING].is_file()
        assert paths[DEST_CURRICULUM].is_file()
        assert paths[DEST_CANARY].is_file()
        assert paths["count_table"].is_file()
        assert paths["rejected_report"].is_file()
        assert paths["summary"].is_file()

        # Training manifest has 1 row (t1 learnable).
        training_lines = paths[DEST_TRAINING].read_text(encoding="utf-8").splitlines()
        assert len(training_lines) == 1
        t1 = json.loads(training_lines[0])
        assert t1["task_id"] == "t1"
        assert t1["routed_bucket"] == "learnable"

        # Curriculum has 1 row (t2 too_hard).
        curriculum_lines = paths[DEST_CURRICULUM].read_text(encoding="utf-8").splitlines()
        assert len(curriculum_lines) == 1
        t2 = json.loads(curriculum_lines[0])
        assert t2["task_id"] == "t2"
        assert t2["routed_bucket"] == "too_hard"

        # Canary is empty.
        canary_lines = paths[DEST_CANARY].read_text(encoding="utf-8").splitlines()
        assert len(canary_lines) == 0

        # Count table is valid JSON.
        ct = json.loads(paths["count_table"].read_text(encoding="utf-8"))
        assert isinstance(ct, list)
        assert len(ct) == 2

        # Summary is valid JSON.
        summary = json.loads(paths["summary"].read_text(encoding="utf-8"))
        assert summary["learnable_count"] == 1
        assert summary["too_hard_count"] == 1
        assert summary["easy_count"] == 0

    def test_candidate_manifest_summary_sidecar(self, tmp_path: Path) -> None:
        candidates = [
            _make_candidate(task_id="t1", family_id="fam_hard_v1_aaaaaaaaaaaaaaaa"),
        ]
        out = tmp_path / "candidate_manifest.jsonl"
        summary = validate_candidate_manifest(candidates)
        write_candidate_manifest(candidates, out, validation_summary=summary)
        summary_path = out.with_suffix(".summary.json")
        assert summary_path.is_file()
        data = json.loads(summary_path.read_text(encoding="utf-8"))
        assert data["candidate_count"] == 1


# ---------------------------------------------------------------------------
# Classification summary tests
# ---------------------------------------------------------------------------


class TestClassificationSummary:
    def test_summary_has_all_fields(self) -> None:
        candidates = [_make_candidate(task_id="t1")]
        sidecars = [_make_sidecar(task_id="t1", success_count=3)]
        result = classify_candidates(
            candidates, sidecars, expected_probe_checkpoint=PROBE_CHECKPOINT
        )
        s = result.summary
        assert s["expected_probe_checkpoint"] == PROBE_CHECKPOINT
        assert s["total_admitted"] == 1
        assert s["learnable_count"] == 1
        assert s["too_hard_count"] == 0
        assert s["easy_count"] == 0
        assert s["rejected_count"] == 0
        assert s["destinations"][DEST_TRAINING] == 1
        assert s["destinations"][DEST_CURRICULUM] == 0
        assert s["destinations"][DEST_CANARY] == 0
        assert s["pair_override_count"] == 0


# ---------------------------------------------------------------------------
# Mixed bucket integration test
# ---------------------------------------------------------------------------


class TestMixedBuckets:
    def test_mixed_buckets_routed_correctly(self) -> None:
        candidates = [
            _make_candidate(task_id="learnable_1", family_id="fam_hard_v1_aaaaaaaa00000001"),
            _make_candidate(task_id="learnable_2", family_id="fam_hard_v1_aaaaaaaa00000002"),
            _make_candidate(task_id="too_hard_1", family_id="fam_hard_v1_aaaaaaaa00000003"),
            _make_candidate(task_id="easy_1", family_id="fam_hard_v1_aaaaaaaa00000004"),
        ]
        sidecars = [
            _make_sidecar(task_id="learnable_1", success_count=3),
            _make_sidecar(task_id="learnable_2", success_count=5),
            _make_sidecar(task_id="too_hard_1", success_count=0),
            _make_sidecar(task_id="easy_1", success_count=8),
        ]
        result = classify_candidates(
            candidates, sidecars, expected_probe_checkpoint=PROBE_CHECKPOINT
        )
        assert len(result.learnable) == 2
        assert len(result.too_hard) == 1
        assert len(result.easy) == 1
        assert {cr.candidate.task_id for cr in result.learnable} == {
            "learnable_1",
            "learnable_2",
        }
        assert result.too_hard[0].candidate.task_id == "too_hard_1"
        assert result.easy[0].candidate.task_id == "easy_1"

    def test_empty_sidecar_list_rejects_all(self) -> None:
        candidates = [_make_candidate(task_id="t1")]
        result = classify_candidates(candidates, [], expected_probe_checkpoint=PROBE_CHECKPOINT)
        assert len(result.learnable) == 0
        assert len(result.rejected) == 1
        assert result.rejected[0]["category"] == "missing"

    def test_empty_candidates_raises(self) -> None:
        with pytest.raises(ValueError, match="candidates must be non-empty"):
            classify_candidates([], [], expected_probe_checkpoint=PROBE_CHECKPOINT)
