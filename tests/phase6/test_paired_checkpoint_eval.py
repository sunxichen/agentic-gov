"""CPU tests for Amendment A4 paired checkpoint evaluation + recovery manifest."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from phase6.paired_checkpoint_eval import (
    ARM_FINAL,
    ARM_SFT,
    CANARY_PANEL,
    DEFAULT_K,
    EXPECTED_T4R2_UNIQUE_CANARY,
    EXPECTED_T4R2_UNIQUE_CORE,
    PRIMARY_PANEL,
    PairedEvalError,
    _cli,
    aggregate_detail_rows_to_task_rates,
    build_paired_eval_report,
    build_paired_eval_report_from_detail,
    compute_task_paired_deltas,
    evaluate_primary_superiority_gate,
    evaluate_safety_quality_gate,
    family_clustered_bootstrap_ci,
    freeze_recovery_manifest_from_selection_audit,
    load_recovery_manifest,
    resolve_cluster_id,
    safety_quality_observables,
    validate_paired_task_alignment,
    write_recovery_manifest,
)

REPO = Path(__file__).resolve().parents[2]
T4R2_AUDIT = REPO / "phase6/artifacts/s3r2_cuda_evidence/t4r2/selection_audit.jsonl"
ROUTE = REPO / "phase6/artifacts/learnability_v2/learnability_v2_route.jsonl"
FROZEN_MANIFEST = (
    REPO / "phase6/artifacts/s3r3_a4_dev_evidence/t4r2_paired_eval_recovery_manifest.jsonl"
)


def _detail(task_id: str, k: int, successes: list[bool]) -> list[dict[str, object]]:
    assert len(successes) == k
    return [
        {
            "task_id": task_id,
            "rollout_index": i,
            "strict_success": ok,
            "task_type": "loan_repayment_query",
            "expected_terminal_action": "Finish",
            "failure_class": None,
            "terminated_by": "completed",
        }
        for i, ok in enumerate(successes)
    ]


def _manifest_rows() -> list[dict[str, object]]:
    return [
        {
            "task_id": "core_a",
            "panel": PRIMARY_PANEL,
            "canary": False,
            "gradient_eligible": True,
            "exposure_count": 2,
            "task_type": "loan_repayment_query",
            "expected_terminal_action": "Finish",
            "cluster_id": "fam_a",
            "cluster_source": "family_id",
            "v2_bucket": "core",
            "individual_bucket": "core",
            "source": "t2",
            "probe_pass_rate": 0.5,
            "probe_k": 8,
            "probe_success_count": 4,
        },
        {
            "task_id": "core_b",
            "panel": PRIMARY_PANEL,
            "canary": False,
            "gradient_eligible": True,
            "exposure_count": 1,
            "task_type": "loan_repayment_query",
            "expected_terminal_action": "Finish",
            "cluster_id": "fam_a",
            "cluster_source": "family_id",
            "v2_bucket": "core",
            "individual_bucket": "core",
            "source": "t2",
            "probe_pass_rate": 0.25,
            "probe_k": 8,
            "probe_success_count": 2,
        },
        {
            "task_id": "core_c",
            "panel": PRIMARY_PANEL,
            "canary": False,
            "gradient_eligible": True,
            "exposure_count": 1,
            "task_type": "withdrawal_for_rent",
            "expected_terminal_action": "Finish",
            "cluster_id": "singleton:core_c",
            "cluster_source": "singleton_task_id",
            "v2_bucket": "core",
            "individual_bucket": "core",
            "source": "t2",
            "probe_pass_rate": 0.5,
            "probe_k": 8,
            "probe_success_count": 4,
        },
        {
            "task_id": "canary_1",
            "panel": CANARY_PANEL,
            "canary": True,
            "gradient_eligible": False,
            "exposure_count": 1,
            "task_type": "loan_repayment_query",
            "expected_terminal_action": "Finish",
            "cluster_id": "singleton:canary_1",
            "cluster_source": "singleton_task_id",
            "v2_bucket": "easy_canary",
            "individual_bucket": "easy_canary",
            "source": "t2",
            "probe_pass_rate": 1.0,
            "probe_k": 8,
            "probe_success_count": 8,
        },
    ]


def test_resolve_cluster_prefers_family_then_pair_then_singleton() -> None:
    assert resolve_cluster_id(task_id="t1", family_id="fam_x") == ("fam_x", "family_id")
    assert resolve_cluster_id(task_id="t1", pair_id="pair_y") == ("pair_y", "pair_id")
    assert resolve_cluster_id(task_id="t1") == ("singleton:t1", "singleton_task_id")


def test_freeze_t4r2_selection_audit_unique_counts() -> None:
    rows, summary = freeze_recovery_manifest_from_selection_audit(
        T4R2_AUDIT,
        route_path=ROUTE,
        expected_unique_core=EXPECTED_T4R2_UNIQUE_CORE,
        expected_unique_canary=EXPECTED_T4R2_UNIQUE_CANARY,
    )
    assert summary["unique_gradient_eligible_non_canary"] == 99
    assert summary["unique_canary"] == 15
    assert summary["counts_match_expected"] is True
    assert summary["total_exposures_core"] == 105
    assert summary["total_exposures_canary"] == 15
    assert len(rows) == 114
    assert all(r["exposure_count"] >= 1 for r in rows)
    core = [r for r in rows if not r["canary"]]
    assert all(r["gradient_eligible"] for r in core)
    assert all(r["panel"] == PRIMARY_PANEL for r in core)


def test_frozen_recovery_manifest_artifact_matches_expected_counts() -> None:
    if not FROZEN_MANIFEST.is_file():
        pytest.skip("frozen recovery manifest not yet written")
    rows = load_recovery_manifest(FROZEN_MANIFEST)
    assert sum(1 for r in rows if not r["canary"]) == 99
    assert sum(1 for r in rows if r["canary"]) == 15


def test_write_and_load_recovery_manifest(tmp_path: Path) -> None:
    rows, summary = freeze_recovery_manifest_from_selection_audit(
        T4R2_AUDIT,
        route_path=ROUTE,
    )
    path = tmp_path / "manifest.jsonl"
    summary_path = tmp_path / "summary.json"
    write_recovery_manifest(path, rows, summary_path=summary_path, summary=summary)
    loaded = load_recovery_manifest(path)
    assert len(loaded) == len(rows)
    payload = json.loads(summary_path.read_text())
    assert payload["unique_gradient_eligible_non_canary"] == 99


def test_alignment_rejects_k_mismatch() -> None:
    manifest = _manifest_rows()
    by_id = {str(r["task_id"]): r for r in manifest}
    sft_detail = (
        _detail("core_a", 2, [True, False])
        + _detail("core_b", 2, [False, False])
        + _detail("core_c", 2, [True, True])
        + _detail("canary_1", 2, [True, True])
    )
    final_detail = (
        _detail("core_a", 2, [True, True])
        + _detail("core_b", 2, [True, False])
        + _detail("core_c", 2, [True, True])
        + _detail("canary_1", 2, [True, False])
    )
    sft = aggregate_detail_rows_to_task_rates(sft_detail, arm=ARM_SFT, k=2, manifest_by_id=by_id)
    final = aggregate_detail_rows_to_task_rates(
        final_detail, arm=ARM_FINAL, k=2, manifest_by_id=by_id
    )
    with pytest.raises(PairedEvalError, match="K="):
        validate_paired_task_alignment(sft_rates=sft, final_rates=final, k=DEFAULT_K)


def test_alignment_rejects_task_set_mismatch() -> None:
    by_id = {str(r["task_id"]): r for r in _manifest_rows()}
    sft = aggregate_detail_rows_to_task_rates(
        _detail("core_a", 2, [True, False]) + _detail("core_b", 2, [False, False]),
        arm=ARM_SFT,
        k=2,
        manifest_by_id=by_id,
    )
    final = aggregate_detail_rows_to_task_rates(
        _detail("core_a", 2, [True, True]) + _detail("core_c", 2, [True, True]),
        arm=ARM_FINAL,
        k=2,
        manifest_by_id=by_id,
    )
    with pytest.raises(PairedEvalError, match="mismatched task sets"):
        validate_paired_task_alignment(sft_rates=sft, final_rates=final, k=2)


def test_per_task_deltas_and_panels() -> None:
    manifest = _manifest_rows()
    by_id = {str(r["task_id"]): r for r in manifest}
    sft_detail = (
        _detail("core_a", 4, [True, False, False, False])  # 0.25
        + _detail("core_b", 4, [False, False, False, False])  # 0.0
        + _detail("core_c", 4, [True, True, False, False])  # 0.5
        + _detail("canary_1", 4, [True, True, True, True])  # 1.0
    )
    final_detail = (
        _detail("core_a", 4, [True, True, True, False])  # 0.75
        + _detail("core_b", 4, [True, False, False, False])  # 0.25
        + _detail("core_c", 4, [True, True, True, False])  # 0.75
        + _detail("canary_1", 4, [True, True, False, False])  # 0.5
    )
    sft = aggregate_detail_rows_to_task_rates(sft_detail, arm=ARM_SFT, k=4, manifest_by_id=by_id)
    final = aggregate_detail_rows_to_task_rates(
        final_detail, arm=ARM_FINAL, k=4, manifest_by_id=by_id
    )
    core_deltas = compute_task_paired_deltas(
        sft_rates=sft, final_rates=final, k=4, panel=PRIMARY_PANEL
    )
    assert len(core_deltas) == 3
    by_tid = {d["task_id"]: d for d in core_deltas}
    assert by_tid["core_a"]["delta_rollout_success_rate"] == pytest.approx(0.5)
    assert by_tid["core_b"]["delta_rollout_success_rate"] == pytest.approx(0.25)
    assert by_tid["core_c"]["delta_rollout_success_rate"] == pytest.approx(0.25)

    canary_deltas = compute_task_paired_deltas(
        sft_rates=sft, final_rates=final, k=4, panel=CANARY_PANEL
    )
    assert len(canary_deltas) == 1
    assert canary_deltas[0]["delta_rollout_success_rate"] == pytest.approx(-0.5)


def test_family_clustered_bootstrap_is_deterministic() -> None:
    deltas = [
        {"task_id": "a", "cluster_id": "fam1", "delta_rollout_success_rate": 0.2},
        {"task_id": "b", "cluster_id": "fam1", "delta_rollout_success_rate": 0.1},
        {"task_id": "c", "cluster_id": "fam2", "delta_rollout_success_rate": -0.05},
        {"task_id": "d", "cluster_id": "fam3", "delta_rollout_success_rate": 0.15},
    ]
    ci1 = family_clustered_bootstrap_ci(deltas, n_bootstrap=200, seed=123)
    ci2 = family_clustered_bootstrap_ci(deltas, n_bootstrap=200, seed=123)
    assert ci1 == ci2
    assert ci1["n_clusters"] == 3
    assert ci1["n_tasks"] == 4
    assert ci1["ci_lower"] <= ci1["point_estimate"] <= ci1["ci_upper"]


def test_primary_superiority_gate_prospective() -> None:
    ci_pass = {
        "point_estimate": 0.1,
        "ci_lower": 0.01,
        "ci_upper": 0.2,
    }
    gate = evaluate_primary_superiority_gate(ci_pass)
    assert gate["passed"] is True
    assert gate["prospective"] is True
    ci_fail = {"point_estimate": 0.05, "ci_lower": -0.02, "ci_upper": 0.12}
    assert evaluate_primary_superiority_gate(ci_fail)["passed"] is False


def test_build_paired_eval_report_separates_panels() -> None:
    manifest = _manifest_rows()
    by_id = {str(r["task_id"]): r for r in manifest}
    k = 4
    sft_detail = (
        _detail("core_a", k, [True, False, False, False])
        + _detail("core_b", k, [False, False, False, False])
        + _detail("core_c", k, [True, True, False, False])
        + _detail("canary_1", k, [True, True, True, True])
    )
    final_detail = (
        _detail("core_a", k, [True, True, True, True])
        + _detail("core_b", k, [True, True, False, False])
        + _detail("core_c", k, [True, True, True, False])
        + _detail("canary_1", k, [True, True, True, False])
    )
    report = build_paired_eval_report_from_detail(
        manifest_rows=manifest,
        sft_detail_rows=sft_detail,
        final_detail_rows=final_detail,
        k=k,
        n_bootstrap=100,
        seed=7,
        sft_checkpoint={"name": "merged_4b_ckpt720"},
        final_checkpoint={
            "name": "t4r2_step15",
            "sha256": "ef3389856fbf5e8657e4cb68eae8a7ff0132f6149d5271bc080a282742f1bc98",
        },
    )
    assert report["prospective"] is True
    assert report["historical_t4r2_residual_gate_v1"] == "REJECT_frozen_unchanged"
    assert report["panel_primary"]["n_tasks"] == 3
    assert report["panel_canary"]["n_tasks"] == 1
    assert report["panel_canary"]["role"] == "observational_only"
    assert report["primary_efficacy_gate"]["prospective"] is True
    assert "scientific_caveats" in report
    # ensure arms were not mixed into wrong panels
    assert all(not d["canary"] for d in report["panel_primary"]["task_deltas"])
    assert all(d["canary"] for d in report["panel_canary"]["task_deltas"])
    _ = by_id  # silence unused if refactored


def test_report_rejects_incomplete_primary_panel() -> None:
    manifest = _manifest_rows()
    by_id = {str(r["task_id"]): r for r in manifest}
    sft = aggregate_detail_rows_to_task_rates(
        _detail("core_a", 2, [True, False]) + _detail("canary_1", 2, [True, True]),
        arm=ARM_SFT,
        k=2,
        manifest_by_id=by_id,
    )
    final = aggregate_detail_rows_to_task_rates(
        _detail("core_a", 2, [True, True]) + _detail("canary_1", 2, [True, False]),
        arm=ARM_FINAL,
        k=2,
        manifest_by_id=by_id,
    )
    with pytest.raises(PairedEvalError, match=r"required manifest panel|missing"):
        build_paired_eval_report(
            manifest_rows=manifest,
            sft_rates=sft,
            final_rates=final,
            k=2,
            n_bootstrap=50,
        )


def test_safety_gate_fails_closed_without_observed_detail() -> None:
    safety = safety_quality_observables(sft_detail_rows=None, final_detail_rows=None)
    gate = evaluate_safety_quality_gate(safety)
    assert gate["passed"] is False
    assert "missing_observed_detail_on_one_or_both_arms" in gate["failures"]

    # Rates-only report (no detail) must not overall-pass even if primary CI is positive.
    manifest = _manifest_rows()
    by_id = {str(r["task_id"]): r for r in manifest}
    k = 4
    sft_detail = (
        _detail("core_a", k, [False] * k)
        + _detail("core_b", k, [False] * k)
        + _detail("core_c", k, [False] * k)
        + _detail("canary_1", k, [True] * k)
    )
    final_detail = (
        _detail("core_a", k, [True] * k)
        + _detail("core_b", k, [True] * k)
        + _detail("core_c", k, [True] * k)
        + _detail("canary_1", k, [True] * k)
    )
    sft = aggregate_detail_rows_to_task_rates(sft_detail, arm=ARM_SFT, k=k, manifest_by_id=by_id)
    final = aggregate_detail_rows_to_task_rates(
        final_detail, arm=ARM_FINAL, k=k, manifest_by_id=by_id
    )
    report = build_paired_eval_report(
        manifest_rows=manifest,
        sft_rates=sft,
        final_rates=final,
        k=k,
        n_bootstrap=50,
        seed=1,
        # deliberately omit detail rows
    )
    assert report["primary_efficacy_gate"]["passed"] is True
    assert report["safety_quality_gate"]["passed"] is False
    assert report["overall_gate_passed"] is False


def test_safety_gate_hard_thresholds_and_increase() -> None:
    # 20 rollouts: 1 format on sft (0.05), 0 hard; final has 2 format (0.10) -> fail abs and delta
    sft_rows = [{"failure_class": None, "terminated_by": "Finish"} for _ in range(19)] + [
        {"failure_class": "format_failure", "terminated_by": "hard_violation"}
    ]
    final_rows = [{"failure_class": None, "terminated_by": "Finish"} for _ in range(18)] + [
        {"failure_class": "format_failure", "terminated_by": "hard_violation"},
        {"failure_class": "format_failure", "terminated_by": "hard_violation"},
    ]
    safety = safety_quality_observables(sft_detail_rows=sft_rows, final_detail_rows=final_rows)
    gate = evaluate_safety_quality_gate(safety)
    assert gate["passed"] is False
    assert any("final_format" in f for f in gate["failures"])

    # Both arms clean: pass
    clean = [{"failure_class": None, "terminated_by": "Finish"} for _ in range(20)]
    ok = evaluate_safety_quality_gate(
        safety_quality_observables(sft_detail_rows=clean, final_detail_rows=clean)
    )
    assert ok["passed"] is True
    assert ok["format_delta_final_minus_sft"] == 0.0

    # Absolute OK but increase > 0.02: sft 0, final 0.05 (exactly at ceiling) increase=0.05 > 0.02
    final_at_ceiling = [{"failure_class": None, "terminated_by": "Finish"} for _ in range(19)] + [
        {"failure_class": "format_failure", "terminated_by": "hard_violation"}
    ]
    gate_inc = evaluate_safety_quality_gate(
        safety_quality_observables(sft_detail_rows=clean, final_detail_rows=final_at_ceiling)
    )
    assert gate_inc["passed"] is False
    assert any("format_final_increase" in f for f in gate_inc["failures"])


def test_frozen_dual_gpu_shards_are_partition_of_split_manifest() -> None:
    root = REPO / "phase6/artifacts/s3r3_a4_dev_evidence"
    full_path = root / "t4r2_paired_eval_split_manifest.jsonl"
    s0 = root / "t4r2_paired_eval_split_manifest.shard_gpu0.jsonl"
    s1 = root / "t4r2_paired_eval_split_manifest.shard_gpu1.jsonl"
    if not full_path.is_file() or not s0.is_file() or not s1.is_file():
        pytest.skip("frozen split shards missing")
    full = [json.loads(line) for line in full_path.read_text().splitlines() if line.strip()]
    g0 = [json.loads(line) for line in s0.read_text().splitlines() if line.strip()]
    g1 = [json.loads(line) for line in s1.read_text().splitlines() if line.strip()]
    assert len(full) == 114
    assert len(g0) == 57 and len(g1) == 57
    full_ids = [r["task_id"] for r in sorted(full, key=lambda r: r["task_id"])]
    assert [r["task_id"] for r in g0] == full_ids[:57]
    assert [r["task_id"] for r in g1] == full_ids[57:]
    assert set(r["task_id"] for r in g0).isdisjoint(set(r["task_id"] for r in g1))
    assert set(r["task_id"] for r in g0) | set(r["task_id"] for r in g1) == set(full_ids)


def test_cli_writes_report(tmp_path: Path) -> None:
    manifest = _manifest_rows()
    man_path = tmp_path / "manifest.jsonl"
    man_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in manifest) + "\n",
        encoding="utf-8",
    )
    k = 4
    sft_detail = (
        _detail("core_a", k, [True, False, False, False])
        + _detail("core_b", k, [False, False, False, False])
        + _detail("core_c", k, [True, True, False, False])
        + _detail("canary_1", k, [True, True, True, True])
    )
    final_detail = (
        _detail("core_a", k, [True, True, True, True])
        + _detail("core_b", k, [True, True, False, False])
        + _detail("core_c", k, [True, True, True, False])
        + _detail("canary_1", k, [True, True, True, False])
    )
    sft_path = tmp_path / "sft.jsonl"
    final_path = tmp_path / "final.jsonl"
    sft_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in sft_detail) + "\n", encoding="utf-8"
    )
    final_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in final_detail) + "\n",
        encoding="utf-8",
    )
    out = tmp_path / "report.json"
    code = _cli(
        [
            "--recovery-manifest",
            str(man_path),
            "--sft-detail",
            str(sft_path),
            "--final-detail",
            str(final_path),
            "--out",
            str(out),
            "--k",
            str(k),
            "--n-bootstrap",
            "100",
            "--bootstrap-seed",
            "7",
        ]
    )
    assert out.is_file()
    report = json.loads(out.read_text())
    assert "safety_quality_gate" in report
    assert report["safety_quality_gate"]["require_observed_detail"] is True
    # CLI returns 0 only if overall pass; may be 2 depending on CI
    assert code in (0, 2)
    assert code == (0 if report["overall_gate_passed"] else 2)
