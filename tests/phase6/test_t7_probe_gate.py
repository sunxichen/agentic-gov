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
GEN_SUMMARY_V1_PATH = (
    REPO_ROOT / "phase6" / "data" / "hard_instances_v1" / "generation_summary.json"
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


def _make_candidates(n: int, prefix: str = "t") -> list[CandidateRow]:
    return [
        _make_candidate(task_id=f"{prefix}{i:03d}", family_id=f"fam_hard_v1_{i:016x}")
        for i in range(n)
    ]


def _make_sidecars_for(
    candidates: list[CandidateRow], success_counts: list[int] | None = None
) -> list[dict[str, Any]]:
    if success_counts is None:
        success_counts = [3] * len(candidates)
    return [
        _make_sidecar(
            task_id=c.task_id,
            task_type=c.task_type,
            expected_terminal_action=c.expected_terminal_action,
            success_count=success_counts[i],
        )
        for i, c in enumerate(candidates)
    ]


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
        task_ids = [c.task_id for c in candidates]
        assert task_ids == sorted(task_ids)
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
        reserved: set[str] = {"fam_hard_v1_ffffffffffffffff"}
        summary = validate_candidate_manifest(candidates, reserved_families=reserved)
        assert summary["candidate_count"] == 10
        assert summary["unique_task_ids"] == 10
        assert summary["unique_family_ids"] == 10
        assert summary["family_disjoint"]["ok"] is True
        assert summary["family_disjoint"]["reserved_family_count"] == 1

    def test_validate_rejects_duplicate_task_id(self) -> None:
        candidates = [
            _make_candidate(task_id="dup_001"),
            _make_candidate(task_id="dup_001", family_id="fam_hard_v1_bbbbbbbbbbbbbbbb"),
        ]
        with pytest.raises(ValueError, match="duplicate task_id"):
            validate_candidate_manifest(candidates, reserved_families=set())

    def test_validate_rejects_duplicate_family_id(self) -> None:
        candidates = [
            _make_candidate(task_id="t1"),
            _make_candidate(task_id="t2"),
        ]
        with pytest.raises(ValueError, match="duplicate family_id"):
            validate_candidate_manifest(candidates, reserved_families=set())

    def test_validate_rejects_bad_family_prefix(self) -> None:
        candidates = [_make_candidate(family_id="bad_prefix_1234567890123456")]
        with pytest.raises(ValueError, match="family_id prefix"):
            validate_candidate_manifest(candidates, reserved_families=set())

    def test_validate_family_disjoint_from_reserved(self) -> None:
        candidates = [
            _make_candidate(task_id="t1", family_id="fam_hard_v1_aaaaaaaaaaaaaaaa"),
            _make_candidate(task_id="t2", family_id="fam_hard_v1_bbbbbbbbbbbbbbbb"),
        ]
        reserved = {"fam_hard_v1_aaaaaaaaaaaaaaaa"}
        with pytest.raises(ValueError, match="overlap val/eval_holdout"):
            validate_candidate_manifest(candidates, reserved_families=reserved)

    def test_validate_requires_family_proof(self) -> None:
        """Without reserved_families or generation_summary, validation must fail."""
        candidates = [_make_candidate(task_id="t1")]
        with pytest.raises(ValueError, match="family disjointness proof required"):
            validate_candidate_manifest(candidates)

    def test_validate_with_generation_summary_fallback(self) -> None:
        """When Stream1 is unavailable, generation_summary provides family proof."""
        if not GEN_SUMMARY_V1_PATH.is_file():
            pytest.skip("generation_summary.json not available")
        candidates = [
            _make_candidate(task_id=f"hard_v1_test_{i:04d}", family_id=f"fam_hard_v1_{i:016x}")
            for i in range(10)
        ]
        summary = validate_candidate_manifest(
            candidates, generation_summary_path=GEN_SUMMARY_V1_PATH
        )
        assert summary["family_disjoint"]["ok"] is True
        assert summary["family_disjoint"]["reserved_family_count"] > 0
        assert summary["family_disjoint"]["evidence_source"] == "generation_summary"

    def test_validate_rejects_zero_reserved_in_generation_summary(self, tmp_path: Path) -> None:
        bad_summary = tmp_path / "bad_summary.json"
        bad_summary.write_text(
            json.dumps(
                {"family_disjoint": {"reserved_family_count": 0, "overlap_count": 0, "ok": True}}
            )
        )
        candidates = [_make_candidate(task_id="t1")]
        with pytest.raises(ValueError, match="reserved_family_count=0"):
            validate_candidate_manifest(candidates, generation_summary_path=bad_summary)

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
        if not CANDIDATE_MANIFEST_V1_PATH.is_file() or not HARD_TASKS_V1_PATH.is_file():
            pytest.skip("committed artifacts missing")
        committed = load_candidate_manifest(CANDIDATE_MANIFEST_V1_PATH)
        rebuilt = build_candidate_manifest(HARD_TASKS_V1_PATH, GEN_MANIFEST_V1_PATH)
        assert [c.task_id for c in committed] == [c.task_id for c in rebuilt]
        for a, b in zip(committed, rebuilt, strict=True):
            assert a.family_id == b.family_id
            assert a.task_type == b.task_type
            assert a.expected_terminal_action == b.expected_terminal_action

    def test_committed_summary_has_nonzero_reserved_families(self) -> None:
        """The committed artifact summary must prove disjointness with real families."""
        if not CANDIDATE_MANIFEST_V1_PATH.is_file():
            pytest.skip("candidate manifest not yet generated")
        summary_path = CANDIDATE_MANIFEST_V1_PATH.with_suffix(".summary.json")
        if not summary_path.is_file():
            pytest.skip("candidate manifest summary not yet generated")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        fd = summary["family_disjoint"]
        assert fd["ok"] is True
        assert fd["reserved_family_count"] > 0, "reserved_family_count must be nonzero"
        assert fd["overlap_count"] == 0


# ---------------------------------------------------------------------------
# Candidate field validation tests (Fix 5)
# ---------------------------------------------------------------------------


class TestCandidateFieldValidation:
    def test_build_rejects_empty_task_type(self, tmp_path: Path) -> None:
        task = {
            "task_id": "bad_001",
            "task_type": "",
            "policy_id": "HF-WD-RENT",
            "policy_version": "v1.0",
            "metadata": {"family_id": "fam_hard_v1_aaaaaaaaaaaaaaaa"},
        }
        manifest = {
            "task_id": "bad_001",
            "accepted": True,
            "synthesis_dimension": "test",
            "concept_id": "DC-01",
            "seed": 1,
        }
        tasks_path = tmp_path / "tasks.jsonl"
        manifest_path = tmp_path / "manifest.jsonl"
        tasks_path.write_text(json.dumps(task) + "\n")
        manifest_path.write_text(json.dumps(manifest) + "\n")
        with pytest.raises(ValueError, match="empty required fields"):
            build_candidate_manifest(tasks_path, manifest_path)

    def test_build_rejects_empty_policy_id(self, tmp_path: Path) -> None:
        task = {
            "task_id": "bad_002",
            "task_type": "withdrawal_for_rent",
            "policy_id": "",
            "policy_version": "v1.0",
            "metadata": {
                "family_id": "fam_hard_v1_aaaaaaaaaaaaaaaa",
                "expected_terminal_action": "Finish",
            },
        }
        manifest = {
            "task_id": "bad_002",
            "accepted": True,
            "synthesis_dimension": "test",
            "concept_id": "DC-01",
            "seed": 1,
        }
        tasks_path = tmp_path / "tasks.jsonl"
        manifest_path = tmp_path / "manifest.jsonl"
        tasks_path.write_text(json.dumps(task) + "\n")
        manifest_path.write_text(json.dumps(manifest) + "\n")
        with pytest.raises(ValueError, match="empty required fields"):
            build_candidate_manifest(tasks_path, manifest_path)


# ---------------------------------------------------------------------------
# Sidecar join + classification tests
# ---------------------------------------------------------------------------


class TestClassifyCandidates:
    def test_all_learnable_routed_to_training(self) -> None:
        candidates = _make_candidates(5)
        sidecars = _make_sidecars_for(candidates)
        result = classify_candidates(
            candidates, sidecars, expected_probe_checkpoint=PROBE_CHECKPOINT
        )
        assert result.ok is True
        assert len(result.learnable) == 5
        assert len(result.too_hard) == 0
        assert len(result.easy) == 0
        assert len(result.rejected) == 0
        for cr in result.learnable:
            assert cr.destination == DEST_TRAINING

    def test_all_too_hard_routed_to_curriculum(self) -> None:
        candidates = _make_candidates(3)
        sidecars = _make_sidecars_for(candidates, success_counts=[0, 0, 0])
        result = classify_candidates(
            candidates, sidecars, expected_probe_checkpoint=PROBE_CHECKPOINT
        )
        assert result.ok is True
        assert len(result.too_hard) == 3
        assert all(cr.destination == DEST_CURRICULUM for cr in result.too_hard)

    def test_all_easy_routed_to_canary(self) -> None:
        candidates = _make_candidates(3)
        sidecars = _make_sidecars_for(candidates, success_counts=[8, 8, 8])
        result = classify_candidates(
            candidates, sidecars, expected_probe_checkpoint=PROBE_CHECKPOINT
        )
        assert result.ok is True
        assert len(result.easy) == 3
        assert all(cr.destination == DEST_CANARY for cr in result.easy)

    # --- strict fail-closed tests (Fix 2) ---

    def test_strict_missing_sidecar_admits_nothing(self) -> None:
        candidates = _make_candidates(2)
        sidecars = [_make_sidecar(task_id="t000", success_count=3)]
        result = classify_candidates(
            candidates, sidecars, expected_probe_checkpoint=PROBE_CHECKPOINT, strict=True
        )
        assert result.ok is False
        assert len(result.learnable) == 0
        assert len(result.too_hard) == 0
        assert len(result.easy) == 0
        assert len(result.rejected) == 1
        assert result.rejected[0]["category"] == "missing"

    def test_partial_missing_sidecar_admits_joinable(self) -> None:
        candidates = _make_candidates(2)
        sidecars = [_make_sidecar(task_id="t000", success_count=3)]
        result = classify_candidates(
            candidates, sidecars, expected_probe_checkpoint=PROBE_CHECKPOINT, strict=False
        )
        assert result.ok is False
        assert result.strict is False
        assert len(result.learnable) == 1
        assert len(result.rejected) == 1
        assert result.rejected[0]["category"] == "missing"

    def test_strict_extra_sidecar_admits_nothing(self) -> None:
        candidates = _make_candidates(1)
        sidecars = [
            _make_sidecar(task_id="t000", success_count=3),
            _make_sidecar(task_id="unknown", success_count=0),
        ]
        result = classify_candidates(
            candidates, sidecars, expected_probe_checkpoint=PROBE_CHECKPOINT, strict=True
        )
        assert result.ok is False
        assert len(result.learnable) == 0
        assert len(result.rejected) == 1
        assert result.rejected[0]["category"] == "extra"

    def test_strict_pair_incomplete_admits_nothing(self) -> None:
        c_a = _make_candidate(
            task_id="pair_A",
            pair_id="P1",
            pair_side="A",
            family_id="fam_hard_v1_3333333333333333",
        )
        c_b = _make_candidate(
            task_id="pair_B",
            pair_id="P1",
            pair_side="B",
            family_id="fam_hard_v1_4444444444444444",
        )
        sidecars = [_make_sidecar(task_id="pair_A", success_count=3)]
        result = classify_candidates(
            [c_a, c_b], sidecars, expected_probe_checkpoint=PROBE_CHECKPOINT, strict=True
        )
        assert result.ok is False
        assert len(result.learnable) == 0
        assert len(result.too_hard) == 0
        assert len(result.easy) == 0

    def test_strict_malformed_admits_nothing(self) -> None:
        candidates = _make_candidates(1)
        bad = _make_sidecar(task_id="t000", probe_checkpoint="wrong")
        result = classify_candidates(
            candidates, [bad], expected_probe_checkpoint=PROBE_CHECKPOINT, strict=True
        )
        assert result.ok is False
        assert len(result.learnable) == 0
        assert len(result.rejected) == 1
        assert result.rejected[0]["category"] == "malformed"

    def test_strict_duplicate_admits_nothing(self) -> None:
        candidates = _make_candidates(1)
        sidecars = [
            _make_sidecar(task_id="t000", success_count=3),
            _make_sidecar(task_id="t000", success_count=3),
        ]
        result = classify_candidates(
            candidates, sidecars, expected_probe_checkpoint=PROBE_CHECKPOINT, strict=True
        )
        assert result.ok is False
        assert len(result.learnable) == 0

    # --- duplicate sidecar tests (Fix 3) ---

    def test_duplicate_sidecar_rejects_both_copies(self) -> None:
        """Fix 3: a duplicate must not leave the first copy admitted."""
        candidates = _make_candidates(1)
        sidecars = [
            _make_sidecar(task_id="t000", success_count=3),
            _make_sidecar(task_id="t000", success_count=3),
        ]
        result = classify_candidates(
            candidates, sidecars, expected_probe_checkpoint=PROBE_CHECKPOINT, strict=False
        )
        # Both copies rejected; no valid sidecar for t000.
        assert len(result.learnable) == 0
        dup_rejections = [r for r in result.rejected if r["category"] == "duplicate"]
        assert len(dup_rejections) >= 1
        # The task_id should not be in the admitted set.
        all_admitted_ids = {
            cr.candidate.task_id for cr in [*result.learnable, *result.too_hard, *result.easy]
        }
        assert "t000" not in all_admitted_ids

    def test_duplicate_sidecar_strict_rejects_all(self) -> None:
        candidates = _make_candidates(1)
        sidecars = [
            _make_sidecar(task_id="t000", success_count=3),
            _make_sidecar(task_id="t000", success_count=3),
        ]
        result = classify_candidates(
            candidates, sidecars, expected_probe_checkpoint=PROBE_CHECKPOINT, strict=True
        )
        assert result.ok is False
        assert len(result.learnable) == 0
        assert len(result.too_hard) == 0
        assert len(result.easy) == 0

    # --- remaining rejection tests (all candidates rejected → strict OK) ---

    def test_wrong_checkpoint_rejected(self) -> None:
        candidates = _make_candidates(1)
        sidecars = [_make_sidecar(task_id="t000", probe_checkpoint="wrong-checkpoint")]
        result = classify_candidates(
            candidates, sidecars, expected_probe_checkpoint=PROBE_CHECKPOINT
        )
        assert result.ok is False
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
        candidates = _make_candidates(1)
        bad = _make_sidecar(task_id="t000", success_count=3)
        del bad["learnability_bucket"]
        result = classify_candidates(candidates, [bad], expected_probe_checkpoint=PROBE_CHECKPOINT)
        assert len(result.rejected) == 1
        assert result.rejected[0]["category"] == "malformed"

    def test_invalid_bucket_rejected(self) -> None:
        candidates = _make_candidates(1)
        bad = _make_sidecar(task_id="t000", success_count=3)
        bad["learnability_bucket"] = "unknown"
        result = classify_candidates(candidates, [bad], expected_probe_checkpoint=PROBE_CHECKPOINT)
        assert len(result.rejected) == 1
        assert result.rejected[0]["category"] == "malformed"

    def test_bucket_inconsistent_with_success_count_rejected(self) -> None:
        candidates = _make_candidates(1)
        bad = _make_sidecar(task_id="t000", success_count=0)
        bad["learnability_bucket"] = "easy"
        result = classify_candidates(candidates, [bad], expected_probe_checkpoint=PROBE_CHECKPOINT)
        assert len(result.rejected) == 1
        assert result.rejected[0]["category"] == "malformed"
        assert "inconsistent" in result.rejected[0]["reason"]

    def test_pass_rate_mismatch_rejected(self) -> None:
        candidates = _make_candidates(1)
        bad = _make_sidecar(task_id="t000", success_count=3, k=8)
        bad["pass_rate"] = 0.99
        result = classify_candidates(candidates, [bad], expected_probe_checkpoint=PROBE_CHECKPOINT)
        assert len(result.rejected) == 1
        assert result.rejected[0]["category"] == "malformed"
        assert "pass_rate" in result.rejected[0]["reason"]

    def test_success_count_exceeds_k_rejected(self) -> None:
        candidates = _make_candidates(1)
        bad = _make_sidecar(task_id="t000", k=4, success_count=5)
        result = classify_candidates(candidates, [bad], expected_probe_checkpoint=PROBE_CHECKPOINT)
        assert len(result.rejected) == 1
        assert result.rejected[0]["category"] == "malformed"

    def test_no_unprobed_task_enters_training_strict(self) -> None:
        """In strict mode, a missing candidate blocks all admission."""
        candidates = [
            _make_candidate(task_id="probed", family_id="fam_hard_v1_aaaaaaaa00000001"),
            _make_candidate(task_id="unprobed", family_id="fam_hard_v1_aaaaaaaa00000002"),
        ]
        sidecars = [_make_sidecar(task_id="probed", success_count=3)]
        result = classify_candidates(
            candidates, sidecars, expected_probe_checkpoint=PROBE_CHECKPOINT, strict=True
        )
        all_admitted = [
            cr.candidate.task_id for cr in [*result.learnable, *result.too_hard, *result.easy]
        ]
        assert "unprobed" not in all_admitted
        assert "probed" not in all_admitted
        assert result.ok is False

    def test_no_unprobed_task_enters_training_partial(self) -> None:
        """In partial mode, unprobed is rejected but probed is admitted."""
        candidates = [
            _make_candidate(task_id="probed", family_id="fam_hard_v1_aaaaaaaa00000001"),
            _make_candidate(task_id="unprobed", family_id="fam_hard_v1_aaaaaaaa00000002"),
        ]
        sidecars = [_make_sidecar(task_id="probed", success_count=3)]
        result = classify_candidates(
            candidates, sidecars, expected_probe_checkpoint=PROBE_CHECKPOINT, strict=False
        )
        all_admitted = [
            cr.candidate.task_id for cr in [*result.learnable, *result.too_hard, *result.easy]
        ]
        assert "unprobed" not in all_admitted
        assert "probed" in all_admitted
        assert any(r["task_id"] == "unprobed" for r in result.rejected)


# ---------------------------------------------------------------------------
# Cross-row consistency tests (Fix 4)
# ---------------------------------------------------------------------------


class TestCrossRowConsistency:
    def test_inconsistent_pass_criterion_rejected(self) -> None:
        candidates = _make_candidates(2)
        sidecars = _make_sidecars_for(candidates)
        sidecars[1]["pass_criterion"] = "reward>=0.5&no_format_failure&no_hard_violation"
        result = classify_candidates(
            candidates, sidecars, expected_probe_checkpoint=PROBE_CHECKPOINT, strict=False
        )
        assert result.ok is False
        # The second row should be rejected for inconsistent pass_criterion.
        inconsistent = [r for r in result.rejected if r["category"] == "inconsistent"]
        assert len(inconsistent) >= 1
        assert "pass_criterion" in inconsistent[0]["reason"]

    def test_inconsistent_probe_date_rejected(self) -> None:
        candidates = _make_candidates(2)
        sidecars = _make_sidecars_for(candidates)
        sidecars[1]["probe_date"] = "2026-07-15"
        result = classify_candidates(
            candidates, sidecars, expected_probe_checkpoint=PROBE_CHECKPOINT, strict=False
        )
        assert result.ok is False
        inconsistent = [r for r in result.rejected if r["category"] == "inconsistent"]
        assert len(inconsistent) >= 1
        assert "probe_date" in inconsistent[0]["reason"]

    def test_inconsistent_sampling_params_rejected(self) -> None:
        candidates = _make_candidates(2)
        sidecars = _make_sidecars_for(candidates)
        sidecars[1]["sampling_params"] = {"max_turns": 12, "rollouts_per_task": 8}
        result = classify_candidates(
            candidates, sidecars, expected_probe_checkpoint=PROBE_CHECKPOINT, strict=False
        )
        assert result.ok is False
        inconsistent = [r for r in result.rejected if r["category"] == "inconsistent"]
        assert len(inconsistent) >= 1
        assert "sampling_params_match" in inconsistent[0]["reason"]

    def test_consistent_contract_all_admitted(self) -> None:
        candidates = _make_candidates(3)
        sidecars = _make_sidecars_for(candidates)
        result = classify_candidates(
            candidates, sidecars, expected_probe_checkpoint=PROBE_CHECKPOINT
        )
        assert result.ok is True
        assert len(result.learnable) == 3
        assert len(result.rejected) == 0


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
        sidecars = [
            _make_sidecar(task_id="pair_A", success_count=3),
            _make_sidecar(task_id="pair_B", success_count=0),
        ]
        result = classify_candidates(
            [c_a, c_b], sidecars, expected_probe_checkpoint=PROBE_CHECKPOINT
        )
        assert result.ok is True
        assert len(result.learnable) == 2
        b_cr = next(cr for cr in result.learnable if cr.candidate.task_id == "pair_B")
        assert b_cr.individual_bucket == BUCKET_TOO_HARD
        assert b_cr.routed_bucket == BUCKET_LEARNABLE
        assert b_cr.pair_override is True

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
            _make_sidecar(task_id="pair_A", success_count=8),
            _make_sidecar(task_id="pair_B", success_count=0),
        ]
        result = classify_candidates(
            [c_a, c_b], sidecars, expected_probe_checkpoint=PROBE_CHECKPOINT
        )
        assert len(result.too_hard) == 2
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
        sidecars = [_make_sidecar(task_id="pair_A", success_count=3)]
        result = classify_candidates(
            [c_a, c_b], sidecars, expected_probe_checkpoint=PROBE_CHECKPOINT, strict=False
        )
        assert len(result.learnable) == 0
        assert len(result.too_hard) == 0
        assert len(result.easy) == 0
        rejected_ids = {r["task_id"] for r in result.rejected}
        assert "pair_B" in rejected_ids
        assert "pair_A" in rejected_ids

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
        assert result.ok is True
        table = result.count_table
        assert len(table) == 3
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
    def test_write_classification_outputs_ok(self, tmp_output_dir: Path) -> None:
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
        assert result.ok is True
        paths = write_classification_outputs(result, tmp_output_dir)

        training_lines = paths[DEST_TRAINING].read_text(encoding="utf-8").splitlines()
        assert len(training_lines) == 1
        curriculum_lines = paths[DEST_CURRICULUM].read_text(encoding="utf-8").splitlines()
        assert len(curriculum_lines) == 1
        canary_lines = paths[DEST_CANARY].read_text(encoding="utf-8").splitlines()
        assert len(canary_lines) == 0

    def test_write_classification_outputs_fail_closed_empty_manifests(
        self, tmp_output_dir: Path
    ) -> None:
        """Fix 2: strict fail-closed writes empty admitted manifests."""
        candidates = _make_candidates(2)
        sidecars = [_make_sidecar(task_id="t000", success_count=3)]  # t001 missing
        result = classify_candidates(
            candidates, sidecars, expected_probe_checkpoint=PROBE_CHECKPOINT, strict=True
        )
        assert result.ok is False
        paths = write_classification_outputs(result, tmp_output_dir)

        # Admitted manifests must be empty (no partial pool).
        for dest in (DEST_TRAINING, DEST_CURRICULUM, DEST_CANARY):
            lines = paths[dest].read_text(encoding="utf-8").splitlines()
            assert len(lines) == 0, f"{dest} should be empty in fail-closed mode"

        # Diagnostics files are still written.
        assert paths["rejected_report"].is_file()
        assert paths["summary"].is_file()
        summary = json.loads(paths["summary"].read_text(encoding="utf-8"))
        assert summary["ok"] is False
        assert summary["strict"] is True

    def test_candidate_manifest_summary_sidecar(self, tmp_path: Path) -> None:
        candidates = [
            _make_candidate(task_id="t1", family_id="fam_hard_v1_aaaaaaaaaaaaaaaa"),
        ]
        out = tmp_path / "candidate_manifest.jsonl"
        summary = validate_candidate_manifest(candidates, reserved_families=set())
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
        candidates = _make_candidates(1)
        sidecars = _make_sidecars_for(candidates)
        result = classify_candidates(
            candidates, sidecars, expected_probe_checkpoint=PROBE_CHECKPOINT
        )
        s = result.summary
        assert s["expected_probe_checkpoint"] == PROBE_CHECKPOINT
        assert s["ok"] is True
        assert s["strict"] is True
        assert s["total_admitted"] == 1
        assert s["learnable_count"] == 1
        assert s["rejected_count"] == 0

    def test_summary_fail_closed(self) -> None:
        candidates = _make_candidates(2)
        sidecars = [_make_sidecar(task_id="t000", success_count=3)]
        result = classify_candidates(
            candidates, sidecars, expected_probe_checkpoint=PROBE_CHECKPOINT, strict=True
        )
        s = result.summary
        assert s["ok"] is False
        assert s["strict"] is True
        assert s["total_admitted"] == 0
        assert s["rejected_count"] == 1


# ---------------------------------------------------------------------------
# Mixed bucket integration tests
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
        assert result.ok is True
        assert len(result.learnable) == 2
        assert len(result.too_hard) == 1
        assert len(result.easy) == 1

    def test_empty_sidecar_list_rejects_all_strict(self) -> None:
        candidates = _make_candidates(1)
        result = classify_candidates(
            candidates, [], expected_probe_checkpoint=PROBE_CHECKPOINT, strict=True
        )
        assert result.ok is False
        assert len(result.learnable) == 0
        assert len(result.rejected) == 1
        assert result.rejected[0]["category"] == "missing"

    def test_empty_sidecar_list_partial(self) -> None:
        candidates = _make_candidates(1)
        result = classify_candidates(
            candidates, [], expected_probe_checkpoint=PROBE_CHECKPOINT, strict=False
        )
        assert result.ok is False
        assert len(result.learnable) == 0
        assert len(result.rejected) == 1

    def test_empty_candidates_raises(self) -> None:
        with pytest.raises(ValueError, match="candidates must be non-empty"):
            classify_candidates([], [], expected_probe_checkpoint=PROBE_CHECKPOINT)
