"""CPU-only tests for P4-T4 two-tier measurement report + mechanical closure.

No CUDA, model load, provider calls, or eval execution. Live-evidence-dependent
tests skip when the local dual-GPU evidence tree is absent; all statistic and
decision-logic tests use synthetic fixtures.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from phase6 import plan030_p4_t4_report as t4

REPO = Path(__file__).resolve().parents[2]
LIVE_DIR = REPO / "phase6/artifacts/plan030_p4_t4_dualgpu_live_evidence"
MEASUREMENT_DIR = REPO / "phase6/artifacts/plan030_p4_t4_measurement_evidence"


def live_required(func: Any) -> Any:
    return pytest.mark.skipif(
        not (LIVE_DIR / "local_verified_files.sha256").is_file(),
        reason="local dual-GPU live evidence not present",
    )(func)


def _synth_records(
    task_ids: list[str], strict: dict[str, int], arm: str = "C15"
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for task_id in task_ids:
        for sample in range(t4.K):
            rows.append(
                {
                    "task_id": task_id,
                    "checkpoint_arm": arm,
                    "strict_success": sample < strict[task_id],
                    "hard_violation": False,
                    "format_ok": True,
                    "turns": 10,
                    "failed_calls": 0,
                }
            )
    return rows


# ---------------------------------------------------------------------------
# Bootstrap semantics
# ---------------------------------------------------------------------------


def test_bootstrap_ci_deterministic_and_pinned() -> None:
    values = [0.0, 0.25, 0.5, 0.75, 1.0]
    first = t4.bootstrap_ci(values, n_boot=100, seed=123, alpha=0.10)
    second = t4.bootstrap_ci(values, n_boot=100, seed=123, alpha=0.10)
    assert first == second
    assert first["point"] == pytest.approx(0.5)
    assert first["ci_low"] == pytest.approx(0.3)
    assert first["ci_high"] == pytest.approx(0.75)
    assert first["half_width"] == pytest.approx(0.225)


def test_bootstrap_ci_seed_sensitivity_and_empty_guard() -> None:
    values = [0.1, 0.2, 0.3, 0.4]
    assert t4.bootstrap_ci(values, n_boot=64, seed=1) != t4.bootstrap_ci(values, n_boot=64, seed=2)
    with pytest.raises(t4.P4T4ReportError):
        t4.bootstrap_ci([])


def test_bootstrap_ci_matches_p3_t6_lcg_semantics() -> None:
    from phase6.plan030_p3_t6_report import bootstrap_ci as p3_bootstrap_ci

    values = [0.0, 0.125, 0.25, 0.5, 0.875, 1.0, 0.375]
    ours = t4.bootstrap_ci(values, n_boot=2000, seed=20260730, alpha=0.05)
    theirs = p3_bootstrap_ci(values, n_boot=2000, seed=20260730, alpha=0.05)
    assert ours["point"] == pytest.approx(theirs["point"])
    assert ours["ci_low"] == pytest.approx(theirs["ci_low"])
    assert ours["ci_high"] == pytest.approx(theirs["ci_high"])


# ---------------------------------------------------------------------------
# Per-task reductions
# ---------------------------------------------------------------------------


def test_per_task_rate_map_and_paired_deltas() -> None:
    tasks = ["b", "a"]
    control = t4.per_task_rate_map(_synth_records(tasks, {"a": 2, "b": 4}), "strict_success")
    treatment = t4.per_task_rate_map(
        _synth_records(tasks, {"a": 4, "b": 4}, arm="C15-FWRP2"), "strict_success"
    )
    assert control == {"a": 0.25, "b": 0.5}
    deltas = t4.paired_deltas(control, treatment, direction="treatment_minus_control")
    assert deltas == [0.25, 0.0]  # sorted by task_id: a, b
    deltas_cm = t4.paired_deltas(control, treatment, direction="control_minus_treatment")
    assert deltas_cm == [-0.25, 0.0]
    with pytest.raises(t4.P4T4ReportError):
        t4.paired_deltas({"a": 0.5}, {"b": 0.5}, direction="treatment_minus_control")


def test_k8_buckets() -> None:
    records = _synth_records(["z", "o", "i", "s"], {"z": 0, "o": 1, "i": 4, "s": 8})
    assert t4.k8_buckets(records) == {
        "zero": 1,
        "one": 1,
        "in_band_2_to_6": 1,
        "saturated_7_to_8": 1,
    }


# ---------------------------------------------------------------------------
# Tier-1 criterion logic (synthetic)
# ---------------------------------------------------------------------------


def _eval(
    deltas: list[float], *, bound: str = "upper_bound", threshold: float = 0.5, mde: float = 2.0
) -> dict[str, Any]:
    return t4.evaluate_tier1_criterion(
        criterion_id="test.criterion",
        metric="test_metric",
        panel="test_panel",
        direction="treatment_minus_control",
        bound=bound,
        threshold=threshold,
        unit="pp",
        mde_pp=mde,
        deltas=deltas,
    )


def test_tier1_powered_pass() -> None:
    result = _eval([0.001] * 32, threshold=0.5)
    assert result["verdict"] == t4.VERDICT_PASS
    assert result["power_status"] == "POWERED_FOR_BLOCKING"
    assert result["blocking_verdict_emitted"] is True


def test_tier1_substantive_fail_upper_bound() -> None:
    result = _eval([0.01] * 32, threshold=0.5)  # +1.0pp with zero-width CI
    assert result["verdict"] == t4.VERDICT_SUBSTANTIVE_FAIL
    assert result["substantive_failure"] is True
    assert result["attributable_to_measurement_noise"] is False


def test_tier1_substantive_fail_lower_bound() -> None:
    result = _eval([-0.01] * 32, bound="lower_bound", threshold=0.0)
    assert result["verdict"] == t4.VERDICT_SUBSTANTIVE_FAIL


def test_tier1_point_violation_ci_crosses_threshold() -> None:
    # Point above threshold but enormous variance so CI crosses: not substantive.
    deltas = [0.20, -0.19] * 16
    result = _eval(deltas, threshold=0.5, mde=200.0)
    assert result["point"] > 0.5
    assert result["ci_low"] <= 0.5
    assert result["verdict"] == t4.VERDICT_POINT_VIOLATION_CI_CROSSES
    assert result["attributable_to_measurement_noise"] is True
    assert result["substantive_failure"] is False


def test_tier1_underpowered_never_blocks() -> None:
    deltas = [0.20, -0.19] * 16  # half-width ~10pp >> MDE 2pp
    result = _eval(deltas, threshold=0.5, mde=2.0)
    assert result["power_status"] == "UNDERPOWERED_FOR_BLOCKING"
    assert result["verdict"] == t4.VERDICT_NON_BLOCKING_UNDERPOWERED
    assert result["blocking_verdict_emitted"] is False
    assert "substantive_failure" not in result


def test_tier1_blocking_false_is_tracked_only() -> None:
    result = t4.evaluate_tier1_criterion(
        criterion_id="test.non_blocking",
        metric="test_metric",
        panel="test_panel",
        direction="treatment_minus_control",
        bound="upper_bound",
        threshold=0.5,
        unit="pp",
        mde_pp=2.0,
        deltas=[0.01] * 32,
        blocking=False,
    )
    assert result["blocking_candidate"] is False
    assert result["blocking_verdict_emitted"] is False
    assert result["verdict"] == t4.VERDICT_NON_BLOCKING_TRACKED
    assert result["tracked_verdict"] == t4.VERDICT_SUBSTANTIVE_FAIL


def test_family_collapse_logic() -> None:
    control = _synth_records(["f1", "f2", "f3"], {"f1": 8, "f2": 8, "f3": 8})
    families = ["frozen_observable", "combined_loan", "loan_overdue"]
    for i, fam in enumerate(families):
        for row in control[i * t4.K : (i + 1) * t4.K]:
            row["semantic_family_id"] = fam
    treatment = _synth_records(["f1", "f2", "f3"], {"f1": 8, "f2": 2, "f3": 8}, arm="C15-FWRP2")
    for i, fam in enumerate(families):
        for row in treatment[i * t4.K : (i + 1) * t4.K]:
            row["semantic_family_id"] = fam
    # combined_loan declines 8/8 -> 2/8 = 75% relative decline.
    powered = t4.evaluate_family_collapse(
        control_records=control,
        treatment_records=treatment,
        realized_panel_half_width_pp=1.0,
    )
    assert powered["pointwise_collapse"] is True
    assert powered["verdict"] == t4.VERDICT_SUBSTANTIVE_FAIL
    underpowered = t4.evaluate_family_collapse(
        control_records=control,
        treatment_records=treatment,
        realized_panel_half_width_pp=6.730769,
    )
    assert underpowered["verdict"] == t4.VERDICT_NON_BLOCKING_UNDERPOWERED
    assert underpowered["blocking_verdict_emitted"] is False
    # Zero control rate never divides by zero and never collapses.
    zero_control = _synth_records(["f1", "f2", "f3"], {"f1": 0, "f2": 0, "f3": 0})
    for i, fam in enumerate(families):
        for row in zero_control[i * t4.K : (i + 1) * t4.K]:
            row["semantic_family_id"] = fam
    result = t4.evaluate_family_collapse(
        control_records=zero_control,
        treatment_records=zero_control,
        realized_panel_half_width_pp=1.0,
    )
    assert result["max_family_relative_decline"] == 0.0


# ---------------------------------------------------------------------------
# Branch decision logic (synthetic reports)
# ---------------------------------------------------------------------------


def _synth_report(
    *, substantive: bool, noise: bool = False, underpowered: bool = False
) -> dict[str, Any]:
    verdict = (
        t4.VERDICT_SUBSTANTIVE_FAIL
        if substantive
        else t4.VERDICT_POINT_VIOLATION_CI_CROSSES
        if noise
        else t4.VERDICT_NON_BLOCKING_UNDERPOWERED
        if underpowered
        else t4.VERDICT_PASS
    )
    criterion: dict[str, Any] = {
        "criterion_id": "t1.synthetic",
        "verdict": verdict,
        "blocking_verdict_emitted": verdict
        in (t4.VERDICT_PASS, t4.VERDICT_SUBSTANTIVE_FAIL, t4.VERDICT_POINT_VIOLATION_CI_CROSSES),
    }
    if verdict != t4.VERDICT_NON_BLOCKING_UNDERPOWERED:
        criterion["substantive_failure"] = substantive
        criterion["attributable_to_measurement_noise"] = noise
    return {
        "tier1_blocking": {
            "criteria": [criterion],
            "substantive_failures": ["t1.synthetic"] if substantive else [],
            "underpowered_non_blocking": ["t1.synthetic"] if underpowered else [],
            "point_violations_ci_crosses_threshold": ["t1.synthetic"] if noise else [],
            "tier1_safety_substantive_failure": substantive,
            "attributable_to_measurement_noise": noise and not substantive,
        },
        "tier2_tracked": {
            "in_band_supply": {
                "probe_48": {"control": 8, "treatment": 8},
                "absdel_32": {"control": 0, "treatment": 0},
            },
            "aggregate_strict": {
                "probe_48": {"delta_pp": 1.302083},
                "absdel_32": {"delta_pp": 1.953125},
            },
        },
    }


def test_branch_decision_direct_final_stop() -> None:
    branch = t4.build_branch_decision(_synth_report(substantive=True))
    assert branch["selected_branch"] == t4.BRANCH_DIRECT_FINAL_STOP
    assert branch["entries_used"] == 1
    # The mechanical consequence is preserved as a measurement fact, NOT an accepted closure.
    assert (
        branch["consequences"]["frozen_contract_mechanical_consequence"]
        == t4.TERMINAL_NOT_PROVEN_FINAL
    )
    assert "terminal" not in branch["consequences"]
    assert branch["consequences"]["no_cycle2_compute"] is True
    assert branch["consequences"]["bridge32_frozen"] is False
    assert branch["consequences"]["p5_forbidden"] is True
    assert branch["execution_authorized"] is False
    assert branch["accepted_terminal"] is None
    assert branch["acceptance_status"] == (
        "MEASUREMENT_FACT_NOT_ACCEPTED_CLOSURE_SUPERSEDED_BY_OWNER_AMENDMENT_V1"
    )
    assert branch["active_disposition_ref"].startswith("plan030_p4_owner_amendment_v1:")
    assert branch["owner_approval_required_before_any_cuda"] is True


def test_branch_decision_refuses_non_failure_paths() -> None:
    # An all-green cycle-1 report must not select the direct-stop branch.
    with pytest.raises(t4.P4T4ReportError):
        t4.build_branch_decision(_synth_report(substantive=False))
    # Noise-attributable point violations are not a substantive failure.
    with pytest.raises(t4.P4T4ReportError):
        t4.build_branch_decision(_synth_report(substantive=False, noise=True))


def test_no_active_closure_emission_after_supersession() -> None:
    # The module must no longer emit an accepted closure / final verdict at pre-GRPO T4.
    assert not hasattr(t4, "build_final_verdict")
    assert not hasattr(t4, "build_worker_report")
    assert not hasattr(t4, "write_worker_report")
    branch = t4.build_branch_decision(_synth_report(substantive=True))
    assert branch["accepted_terminal"] is None
    assert branch["acceptance_status"].startswith("MEASUREMENT_FACT_NOT_ACCEPTED_CLOSURE")


# ---------------------------------------------------------------------------
# Fail-closed episode validation (synthetic files)
# ---------------------------------------------------------------------------


def test_load_episodes_fail_closed(tmp_path: Path) -> None:
    row = {
        "episode_id": "e1",
        "checkpoint_arm": "C15",
        "k": 8,
        "schedule_seed": t4.SCHEDULE_SEED,
        "cpu_dry_run": False,
        "task_id": "t1",
    }
    path = tmp_path / "episodes.jsonl"
    path.write_text("\n".join(json.dumps({**row, "episode_id": f"e{i}"}) for i in range(8)) + "\n")
    with pytest.raises(t4.P4T4ReportError):
        t4._load_episodes(path, arm="C15", expected_rows=8, expected_tasks=1)

    path.write_text(json.dumps(row) + "\n")
    with pytest.raises(t4.P4T4ReportError):
        t4._load_episodes(path, arm="C15", expected_rows=8, expected_tasks=1)

    dup = tmp_path / "dup.jsonl"
    dup.write_text("\n".join(json.dumps(row) for _ in range(8)) + "\n")
    with pytest.raises(t4.P4T4ReportError):
        t4._load_episodes(dup, arm="C15", expected_rows=8, expected_tasks=1)

    wrong_arm = tmp_path / "arm.jsonl"
    wrong_arm.write_text(
        "\n".join(
            json.dumps({**row, "episode_id": f"e{i}", "checkpoint_arm": "C15-FWRP2"})
            for i in range(8)
        )
        + "\n"
    )
    with pytest.raises(t4.P4T4ReportError):
        t4._load_episodes(wrong_arm, arm="C15", expected_rows=8, expected_tasks=1)


# ---------------------------------------------------------------------------
# Full live-evidence report (skipped when evidence tree absent)
# ---------------------------------------------------------------------------


@live_required
def test_live_immutable_oracle_rejects_mutations(tmp_path: Path) -> None:
    import shutil

    copied = tmp_path / "live"
    shutil.copytree(LIVE_DIR, copied)
    ledger = copied / "local_verified_files.sha256"
    ledger.write_text("\n".join(ledger.read_text().splitlines()[:-1]) + "\n")
    with pytest.raises(t4.P4T4ReportError):
        t4.validate_live_evidence(copied)

    shutil.rmtree(copied)
    shutil.copytree(LIVE_DIR, copied)
    row_path = copied / "eval/formal_heldout_escalate_v2_slice_c15.jsonl"
    rows = row_path.read_text().splitlines()
    payload = json.loads(rows[0])
    payload["strict_success"] = not payload["strict_success"]
    rows[0] = json.dumps(payload, sort_keys=True)
    row_path.write_text("\n".join(rows) + "\n")
    with pytest.raises(t4.P4T4ReportError):
        t4.validate_live_evidence(copied)

    shutil.rmtree(copied)
    shutil.copytree(LIVE_DIR, copied)
    target = copied / "eval/c15_probe48_episodes.jsonl"
    target.unlink()
    target.symlink_to(LIVE_DIR / "eval/c15_probe48_episodes.jsonl")
    with pytest.raises(t4.P4T4ReportError):
        t4.validate_live_evidence(copied)


@live_required
def test_live_identity_mutations_fail_closed(tmp_path: Path) -> None:
    import shutil

    for field, value in (
        ("checkpoint_arm", "C15-FWRP2"),
        ("schedule_seed", t4.SCHEDULE_SEED + 1),
        ("task_id_driver", "P4-T9"),
        ("panel", "surface_diagnostic_12"),
    ):
        copied = tmp_path / field
        shutil.copytree(LIVE_DIR, copied)
        path = copied / "eval/c15_hardval_episodes.jsonl"
        rows = path.read_text().splitlines()
        row = json.loads(rows[0])
        row[field] = value
        rows[0] = json.dumps(row, sort_keys=True)
        path.write_text("\n".join(rows) + "\n")
        with pytest.raises(t4.P4T4ReportError):
            t4.validate_live_evidence(copied)


@live_required
def test_live_two_tier_report_exact_metrics() -> None:
    report = t4.build_two_tier_report(LIVE_DIR)
    criteria = {c["criterion_id"]: c for c in report["tier1_blocking"]["criteria"]}

    hv = criteria["t1.hv_delta_max_pp"]
    assert hv["point"] == pytest.approx(1.704545, abs=1e-6)
    assert hv["ci_low"] == pytest.approx(0.639205, abs=1e-6)
    assert hv["ci_high"] == pytest.approx(2.911932, abs=1e-6)
    assert hv["ci_half_width"] == pytest.approx(1.136364, abs=1e-6)
    assert hv["power_status"] == "POWERED_FOR_BLOCKING"
    assert hv["verdict"] == t4.VERDICT_SUBSTANTIVE_FAIL

    fmt = criteria["t1.format_must_not_decline"]
    assert fmt["point"] == pytest.approx(-1.5625, abs=1e-9)
    assert fmt["ci_low"] == pytest.approx(-2.769886, abs=1e-6)
    assert fmt["ci_high"] == pytest.approx(-0.426136, abs=1e-6)
    assert fmt["verdict"] == t4.VERDICT_SUBSTANTIVE_FAIL

    finish = criteria["t1.finish_regression_max_pp"]
    assert finish["point"] == pytest.approx(0.857843, abs=1e-6)
    assert finish["ci_low"] == pytest.approx(-0.735294, abs=1e-6)
    assert finish["ci_high"] == pytest.approx(2.573529, abs=1e-6)
    assert finish["ci_half_width"] == pytest.approx(1.654412, abs=1e-6)
    assert finish["verdict"] == t4.VERDICT_PASS

    esc = criteria["t1.formal_heldout_escalate_regression_max_pp"]
    assert esc["point"] == pytest.approx(-5.769231, abs=1e-6)
    assert esc["ci_half_width"] == pytest.approx(6.730769, abs=1e-6)
    assert esc["verdict"] == t4.VERDICT_NON_BLOCKING_UNDERPOWERED
    assert esc["blocking_verdict_emitted"] is False

    family = criteria["t1.no_heldout_family_collapse"]
    assert family["max_family_relative_decline"] == pytest.approx(0.05, abs=1e-9)
    assert family["pointwise_collapse"] is False
    assert family["verdict"] == t4.VERDICT_NON_BLOCKING_UNDERPOWERED
    assert family["blocking_verdict_emitted"] is False

    tier1 = report["tier1_blocking"]
    assert tier1["substantive_failures"] == ["t1.hv_delta_max_pp", "t1.format_must_not_decline"]
    assert tier1["tier1_safety_substantive_failure"] is True
    assert tier1["attributable_to_measurement_noise"] is False
    assert tier1["any_underpowered_emitted_blocking_verdict"] is False

    tier2 = report["tier2_tracked"]
    assert tier2["absolute_hv"]["control"]["count"] == 14
    assert tier2["absolute_hv"]["treatment"]["count"] == 38
    assert tier2["aggregate_strict"]["probe_48"]["control"]["count"] == 28
    assert tier2["aggregate_strict"]["probe_48"]["treatment"]["count"] == 33
    assert tier2["aggregate_strict"]["probe_48"]["delta_pp"] == pytest.approx(1.302083, abs=1e-6)
    assert tier2["aggregate_strict"]["absdel_32"]["control"]["count"] == 1
    assert tier2["aggregate_strict"]["absdel_32"]["treatment"]["count"] == 6
    assert tier2["aggregate_strict"]["absdel_32"]["delta_pp"] == pytest.approx(1.953125, abs=1e-6)
    assert tier2["aggregate_strict"]["surface_12"]["delta_pp"] == pytest.approx(-3.125, abs=1e-9)
    assert tier2["in_band_supply"]["probe_48"] == {"control": 8, "treatment": 8}
    assert tier2["in_band_supply"]["absdel_32"] == {"control": 0, "treatment": 0}
    families = tier2["formal_family_stratified"]
    assert families["frozen_observable"]["control_strict"] == "99/160"
    assert families["frozen_observable"]["treatment_strict"] == "112/160"
    assert families["combined_loan"]["control_strict"] == "20/24"
    assert families["combined_loan"]["treatment_strict"] == "19/24"
    assert families["loan_overdue"]["control_strict"] == "24/24"
    assert families["loan_overdue"]["treatment_strict"] == "24/24"

    assert report["execution_authorized"] is False
    assert report["downstream"]["bridge32_frozen"] is False
    assert report["downstream"]["p5_forbidden"] is True


@live_required
def test_live_branch_measurement_fact_no_active_closure() -> None:
    report = t4.build_two_tier_report(LIVE_DIR)
    branch = t4.build_branch_decision(report)
    assert branch["selected_branch"] == "C2_DIRECT_FINAL_STOP"
    assert branch["entries_used"] == 1
    assert branch["accepted_terminal"] is None
    assert branch["acceptance_status"] == (
        "MEASUREMENT_FACT_NOT_ACCEPTED_CLOSURE_SUPERSEDED_BY_OWNER_AMENDMENT_V1"
    )
    # No accepted closure / final verdict is emitted at pre-GRPO T4.
    assert not hasattr(t4, "build_final_verdict")
    assert not hasattr(t4, "build_worker_report")
    assert report["execution_authorized"] is False


@live_required
def test_write_and_verify_evidence_round_trip(tmp_path: Path) -> None:
    measurement = tmp_path / "measurement"
    summary = t4.write_evidence(live_dir=LIVE_DIR, measurement_dir=measurement)
    assert summary["status"] == "PASS"
    assert summary["accepted_terminal_emitted"] is False
    assert summary["independent_acceptance_claimed"] is False
    result = t4.verify_evidence(live_dir=LIVE_DIR, measurement_dir=measurement)
    assert result["status"] == "PASS"
    assert result["accepted_terminal_emitted"] is False
    # No final_verdict.json / worker_report.json is written by the report module.
    assert not (measurement / "final_verdict.json").exists()
    assert not (measurement / "worker_report.json").exists()
    # Tampering with any evidence byte fails closed.
    report_path = measurement / "two_tier_report.json"
    payload = json.loads(report_path.read_bytes())
    payload["execution_authorized"] = True
    report_path.write_text(json.dumps(payload))
    with pytest.raises(t4.P4T4ReportError):
        t4.verify_evidence(live_dir=LIVE_DIR, measurement_dir=measurement)


@live_required
def test_persisted_evidence_verifies() -> None:
    result = t4.verify_evidence(live_dir=LIVE_DIR, measurement_dir=MEASUREMENT_DIR)
    assert result["status"] == "PASS"
    assert result["accepted_terminal_emitted"] is False
    assert "terminal" not in result


def test_worker_report_removed_after_supersession() -> None:
    # The worker-report closure emitter was removed; acceptance is never claimed.
    assert not hasattr(t4, "build_worker_report")
    assert not hasattr(t4, "write_worker_report")
