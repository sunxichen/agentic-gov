"""CPU-only tests for Plan 030 S0.3 isolation labeling (T4)."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pytest
from phase6.plan030_s0_isolation import (
    FAMILY_MAX_SHARE,
    SOURCE_GENHARD,
    STATUS_INVALID,
    TARGET_BRIDGE_INVALID,
    TARGET_GENHARD_INVALID,
    TARGET_HARD_TRAIN_FROZEN,
    TARGET_HARD_TRAIN_GHOST,
    TARGET_HARD_TRAIN_INVALID,
    TARGET_HARD_TRAIN_USABLE,
    TARGET_PROMOTION_PANEL_SIZE,
    build_bridge_isolation,
    build_generated_hard_isolation,
    build_hard_train_family_distribution,
    build_hard_train_isolation,
    build_promotion_panel,
    fine_family_for_task,
    load_c15_membership,
    load_skeleton_index,
    load_t3b_verdicts,
    run_isolation,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
T3B_DIR = REPO_ROOT / "phase6/artifacts/plan030_entailment_audit_evidence/plan030_t3b_20260727"
SKELETON = (
    REPO_ROOT / "phase6/data/sr5_final_prepared_pool_k8_preflight/balanced_candidate_skeleton.jsonl"
)
C15_SKELETON = REPO_ROOT / "phase6/data/sr6_c15_rek8_curriculum/c15_rek8_candidate_skeleton.jsonl"
BRIDGE_TASKS = REPO_ROOT / "phase6/data/sr6_bridge_l1_candidates/tasks"
HARD_TRAIN = REPO_ROOT / "phase6/data/hard_train_v2/hard_tasks_v2.jsonl"

pytestmark = pytest.mark.skipif(
    not (
        T3B_DIR.is_dir()
        and SKELETON.is_file()
        and C15_SKELETON.is_file()
        and BRIDGE_TASKS.is_dir()
        and HARD_TRAIN.is_file()
    ),
    reason="T3b evidence or frozen pool inputs missing",
)


def _sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _line_sha_at(path: Path, line_no: int) -> str:
    with path.open("rb") as fh:
        for i, raw in enumerate(fh, start=1):
            if i == line_no:
                return hashlib.sha256(raw).hexdigest()
    raise AssertionError(f"line {line_no} out of range in {path}")


@pytest.fixture(scope="module")
def verdicts() -> list[dict[str, Any]]:
    return load_t3b_verdicts(T3B_DIR)


@pytest.fixture(scope="module")
def skeleton_by_tid() -> dict[str, dict[str, Any]]:
    return load_skeleton_index(SKELETON)


@pytest.fixture(scope="module")
def c15_roles() -> dict[str, str]:
    return load_c15_membership(C15_SKELETON)


def test_generated_hard_isolation_42_and_pool_only_c016(
    verdicts: list[dict[str, Any]],
    skeleton_by_tid: dict[str, dict[str, Any]],
    c15_roles: dict[str, str],
) -> None:
    rows = build_generated_hard_isolation(
        verdicts,
        skeleton_by_tid=skeleton_by_tid,
        c15_roles=c15_roles,
        repo_root=REPO_ROOT,
    )
    assert len(rows) == TARGET_GENHARD_INVALID == 42
    assert all(r["status"] == STATUS_INVALID for r in rows)
    assert "valid" not in {r["status"] for r in rows}
    assert all(r["scope_390_pool"] is True for r in rows)
    pool_only = [r for r in rows if r["caliber"] == "pool_only"]
    assert [r["task_id"] for r in pool_only] == ["sr5sup_c_016"]
    assert sum(1 for r in rows if r["scope_c15_panel"]) == 41
    assert sum(1 for r in rows if r["scope_promotion_queue"]) == 41
    # No valid/check status values in isolation layer.
    assert {r["status"] for r in rows} == {STATUS_INVALID}


def test_bridge_isolation_24(
    verdicts: list[dict[str, Any]],
) -> None:
    rows = build_bridge_isolation(verdicts, bridge_tasks_dir=BRIDGE_TASKS)
    assert len(rows) == TARGET_BRIDGE_INVALID == 24
    assert all(r["status"] == STATUS_INVALID for r in rows)
    assert all(r["task_file_sha256"] and len(r["task_file_sha256"]) == 64 for r in rows)
    for r in rows:
        path = REPO_ROOT / r["task_file_path"]
        assert path.is_file()
        assert _sha_file(path) == r["task_file_sha256"]


def test_hard_train_isolation_72_split_52_20(
    verdicts: list[dict[str, Any]],
) -> None:
    before = _sha_file(HARD_TRAIN)
    rows, meta = build_hard_train_isolation(verdicts, hard_train_path=HARD_TRAIN)
    after = _sha_file(HARD_TRAIN)
    assert before == after
    assert len(rows) == TARGET_HARD_TRAIN_INVALID == 72
    assert meta["impersonation_ghost"] == TARGET_HARD_TRAIN_GHOST == 52
    assert meta["frozen_unobservable"] == TARGET_HARD_TRAIN_FROZEN == 20
    assert meta["usable_after_isolation"] == TARGET_HARD_TRAIN_USABLE == 228
    assert all(r["status"] == STATUS_INVALID for r in rows)
    # Line sha recomputable from source file.
    for r in rows:
        assert _line_sha_at(HARD_TRAIN, int(r["source_line_no"])) == r["source_line_sha256"]


def test_promotion_panel_37_zero_invalid(
    verdicts: list[dict[str, Any]],
    c15_roles: dict[str, str],
) -> None:
    rows, report = build_promotion_panel(
        verdicts,
        skeleton_path=SKELETON,
        c15_roles=c15_roles,
    )
    assert len(rows) == TARGET_PROMOTION_PANEL_SIZE == 37
    assert report["zero_invalid_in_panel"] is True
    assert all(r["verdict"] == "valid" for r in rows)
    assert report["composition"]["generated_hard_valid"] == 6
    assert report["composition"]["non_generated_hard_valid"] == 31
    assert len(report["composition"]["generated_hard_task_ids"]) == 6
    assert all(
        tid.startswith("sr5sup_c_03") for tid in report["composition"]["generated_hard_task_ids"]
    )
    # Caliber arithmetic in packet/report.
    pq = report["calibers"]["promotion_queue_generated_hard"]
    assert pq["total"] == 47
    assert pq["invalid"] == 41
    assert pq["valid"] == 6
    assert report["calibers"]["pool_390_valid_0_1"]["total"] == 37
    # Unique pids.
    pids = [r["prepared_candidate_id"] for r in rows]
    assert len(pids) == len(set(pids)) == 37


def test_hard_train_family_228_and_gate_logic(
    verdicts: list[dict[str, Any]],
) -> None:
    report = build_hard_train_family_distribution(verdicts, hard_train_path=HARD_TRAIN)
    final = report["calibers"]["final_usable_228"]
    assert final["denominator"] == TARGET_HARD_TRAIN_USABLE == 228
    assert report["calibers"]["pre_isolation_300"]["denominator"] == 300
    assert report["calibers"]["after_ghost_only_248"]["denominator"] == 248
    # Must not treat coarse other as a single reported family at 76%.
    families = final["families"]
    assert "other" not in families
    # Owner D-7 mapping rules documented.
    assert "synthesis_dimension_x_task_type" in report["mapping_rules"]
    assert "audit_trigger_family" in report["mapping_rules"]
    # Gate: all resulting families ≤ 30% (D-7 must pass).
    max_share = float(final["max_family_share"])
    assert max_share <= FAMILY_MAX_SHARE + 1e-12
    assert report["family_gate"]["passed"] is True
    # Catch-all rows use dim×task_type form.
    catchall = [
        r
        for r in report["final_usable_228_per_task"]
        if r["mapping_rule"] == "synthesis_dimension_x_task_type"
    ]
    assert catchall
    assert all("@" in r["fine_family"] for r in catchall)
    # Named audit families have no @ suffix from dim×type.
    named = [
        r
        for r in report["final_usable_228_per_task"]
        if r["mapping_rule"] == "audit_trigger_family"
    ]
    assert named
    assert all("@" not in r["fine_family"] for r in named)
    # Per-task coverage.
    assert len(report["final_usable_228_per_task"]) == 228
    # Unknown list present.
    assert "unknown_task_ids" in final


def test_fine_family_mapping_rules() -> None:
    # Owner D-7: audit catch-all → synthesis_dimension × task_type.
    fam, rule = fine_family_for_task(
        {
            "task_type": "loan_repayment_query",
            "metadata": {"synthesis_hints": ["synthesis_dimension:low_clarity_persona"]},
        },
        audit_family="other",
    )
    assert fam == "synth:low_clarity_persona@loan_repayment_query"
    assert rule == "synthesis_dimension_x_task_type"

    # Named audit families unchanged.
    fam2, rule2 = fine_family_for_task(
        {
            "task_type": "loan_repayment_query",
            "metadata": {"synthesis_hints": ["synthesis_dimension:low_clarity_persona"]},
        },
        audit_family="bank_not_linked",
    )
    assert fam2 == "bank_not_linked"
    assert rule2 == "audit_trigger_family"

    fam3, rule3 = fine_family_for_task(
        {"task_type": "loan_repayment_query", "metadata": {}},
        audit_family="other",
    )
    assert fam3 == "unknown"
    assert rule3 == "unknown"


def test_run_isolation_end_to_end_and_input_hashes(tmp_path: Path) -> None:
    hard_before = _sha_file(HARD_TRAIN)
    skel_before = _sha_file(SKELETON)
    t3b_before = _sha_file(T3B_DIR / "per_task_verdicts.jsonl")

    data_dir = tmp_path / "data"
    evidence_dir = tmp_path / "evidence"

    # Owner D-7: family gate must pass with dim×task_type mapping.
    result = run_isolation(
        t3b_dir=T3B_DIR,
        skeleton_path=SKELETON,
        c15_skeleton_path=C15_SKELETON,
        bridge_tasks_dir=BRIDGE_TASKS,
        hard_train_path=HARD_TRAIN,
        data_dir=data_dir,
        evidence_dir=evidence_dir,
        repo_root=REPO_ROOT,
        fail_on_family_gate=True,
    )
    summary = result["summary"]
    assert summary["counts"]["generated_hard_isolation"] == 42
    assert summary["counts"]["bridge_isolation"] == 24
    assert summary["counts"]["hard_train_v2_isolation"] == 72
    assert summary["counts"]["effective_promotion_panel"] == 37
    assert summary["counts"]["hard_train_v2_usable"] == 228
    assert summary["gates"]["promotion_panel_size_ok"] is True
    assert summary["gates"]["promotion_panel_zero_invalid"] is True
    assert summary["gates"]["generated_hard_pool_only_is_c016"] is True
    assert summary["gates"]["hard_train_split_52_20"] is True
    assert summary["gates"]["input_hashes_unchanged"] is True
    assert summary["gates"]["family_max_share_ok"] is True

    assert _sha_file(HARD_TRAIN) == hard_before
    assert _sha_file(SKELETON) == skel_before
    assert _sha_file(T3B_DIR / "per_task_verdicts.jsonl") == t3b_before

    # Byte-identical re-run.
    data_dir2 = tmp_path / "data2"
    evidence_dir2 = tmp_path / "evidence2"
    run_isolation(
        t3b_dir=T3B_DIR,
        skeleton_path=SKELETON,
        c15_skeleton_path=C15_SKELETON,
        bridge_tasks_dir=BRIDGE_TASKS,
        hard_train_path=HARD_TRAIN,
        data_dir=data_dir2,
        evidence_dir=evidence_dir2,
        repo_root=REPO_ROOT,
        fail_on_family_gate=True,
    )
    for name in [
        "generated_hard_isolation_manifest.jsonl",
        "bridge_isolation_manifest.jsonl",
        "hard_train_v2_isolation_manifest.jsonl",
        "effective_promotion_panel_skeleton.jsonl",
        "effective_promotion_panel_report.json",
        "hard_train_v2_family_distribution.json",
    ]:
        a = (data_dir / name).read_bytes()
        b = (data_dir2 / name).read_bytes()
        assert a == b, f"non-deterministic output: {name}"

    fam_share = float(result["family_report"]["calibers"]["final_usable_228"]["max_family_share"])
    assert fam_share <= FAMILY_MAX_SHARE + 1e-12
    assert result["family_report"]["family_gate"]["passed"] is True


def test_family_gate_passes_under_d7_mapping() -> None:
    """Owner D-7 dim×task_type mapping must keep every family ≤ 30% on 228."""

    report = build_hard_train_family_distribution(
        load_t3b_verdicts(T3B_DIR), hard_train_path=HARD_TRAIN
    )
    assert report["family_gate"]["passed"] is True
    assert float(report["family_gate"]["final_max_family_share"]) <= FAMILY_MAX_SHARE
    assert report["calibers"]["final_usable_228"]["denominator"] == 228


def test_genhard_source_constant() -> None:
    assert SOURCE_GENHARD == "authorized_live_supplemental_generation"
