"""CPU-only regression tests for the Plan 030 P5-T2 realized-precision calculator."""

from __future__ import annotations

import itertools
import math
from pathlib import Path

import phase6.plan030_p5_precision as precision
import pytest


# 1. required_n / realized_half_width are inverses (rounding tolerance allowed).
def test_required_n_and_realized_half_width_are_inverses() -> None:
    for n in (10, 37, 45, 50, 100, 385):
        hw = precision.realized_half_width(n, 0.2)
        # Round-trip: ceil((z*sd/hw)^2) lands on n (allow +1 float-jitter at
        # perfect-square boundaries) and never undershoots.
        n2 = precision.required_n(0.2, hw)
        assert n2 in (n, n + 1)
        back = precision.realized_half_width(n2, 0.2)
        assert back <= hw * (1.0 + 1e-9)
        assert back >= hw * 0.95
    sd, hw = 0.192, 0.05
    n = precision.required_n(sd, hw)
    realized = precision.realized_half_width(n, sd)
    assert realized <= hw * (1.0 + 1e-9)
    assert realized >= hw * 0.99


# 2. Closed-form known example: sd_delta=0.5, half_width=0.05, z=1.96 -> n=385.
def test_closed_form_known_example() -> None:
    assert precision.required_n(0.5, 0.05) == 385
    assert precision.required_n(0.5, 0.05, z=1.96) == 385


# 3. Monotonicity: h decreases in n; required_n decreases in half_width.
def test_half_width_decreases_in_n() -> None:
    for n in range(1, 100):
        assert precision.realized_half_width(n, 0.2) > precision.realized_half_width(n + 1, 0.2)
    assert precision.realized_half_width(45, 0.192) > precision.realized_half_width(50, 0.192)


def test_required_n_decreases_in_half_width() -> None:
    sd = 0.192
    hws = [0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.15, 0.20]
    for a, b in itertools.pairwise(hws):
        assert precision.required_n(sd, a) >= precision.required_n(sd, b)


# 4. sd_delta_bound(0.5) == sqrt(2)*0.5 (bound, not estimate).
def test_sd_delta_bound_formula() -> None:
    assert precision.sd_delta_bound(0.5) == math.sqrt(2.0) * 0.5
    assert precision.sd_delta_bound(0.0) == 0.0


# 5. Variance decomposition on synthetic data.
def test_variance_decomposition_all_tasks_same_p() -> None:
    # All tasks at the same true p -> between-task heterogeneity is ~0.
    est = precision.estimate_sd_from_counts([4, 4, 4, 4, 4, 4, 4, 4], 8)
    assert est["sd_rate"] == 0.0
    assert est["total_variance"] == 0.0
    assert est["between_task_variance"] == 0.0
    assert est["between_truncated_to_zero"] is True


def test_variance_decomposition_half_zero_half_one() -> None:
    # Half p=0, half p=1 -> heterogeneity near its maximum (0.25 for rates).
    est = precision.estimate_sd_from_counts([0, 0, 0, 0, 8, 8, 8, 8], 8)
    assert est["between_task_variance"] == pytest.approx(0.25)
    assert est["within_binomial_variance"] == 0.0
    assert est["between_truncated_to_zero"] is False
    assert est["between_fraction"] == pytest.approx(1.0)


def test_variance_decomposition_delta_zero_between() -> None:
    # Identical arms with identical per-task rates -> zero delta variance.
    est = precision.estimate_sd_delta_empirical([4, 4, 4, 4], [4, 4, 4, 4], 8)
    assert est["mean_delta"] == 0.0
    assert est["sd_delta"] == 0.0
    assert est["between_task_variance"] == 0.0


# 6. floor_governs: computed n=12 and floor 45 -> 45.
def test_floor_governs() -> None:
    assert precision.floor_governs(12, 45) == 45
    assert precision.floor_governs(45, 45) == 45
    assert precision.floor_governs(80, 45) == 80
    assert precision.floor_governs(12) == 45  # default floor


def test_attainability_reports_both_directions() -> None:
    at = precision.attainability(n_per_cell=50, sd_delta=0.192, target_effect=[0.09, 0.206])
    assert at["half_width_pp"] == pytest.approx(5.32, abs=0.01)
    assert at["ni_direction"]["point_estimate_required_pp"] == pytest.approx(0.32, abs=0.01)
    assert at["superiority_direction"]["point_estimate_required_pp"] == pytest.approx(5.32, abs=0.01)
    assert at["floor_governs"]["final_n"] == 50


# 7. Loader reads the real report: 158 candidates, paired counts in 0..8.
def test_load_classification_report_real_data() -> None:
    load = precision.load_classification_report()
    assert load["total_candidates"] == 158
    assert load["complete_pair_count"] == 148
    assert load["incomplete_record_count"] == 10
    assert "NOT_SEED_PAIRED" in load["sampling_claim"]
    for rec in load["complete_pairs"]:
        assert 0 <= int(rec["a_count"]) <= 8
        assert 0 <= int(rec["b_count"]) <= 8
        assert rec["k"] == 8
    for rec in load["incomplete_records"]:
        assert rec["b_count"] is None  # arm B lacks a full K8 count


# 8. build -> verify roundtrip stable; tampering fails verification.
def test_build_verify_roundtrip_and_tamper(tmp_path: Path) -> None:
    result = precision.write_evidence(evidence_dir=tmp_path)
    assert result["status"] == "PASS"
    verified = precision.verify_evidence(evidence_dir=tmp_path)
    assert verified["status"] == "PASS"
    target = tmp_path / "k_leverage.json"
    original = target.read_bytes()
    target.write_bytes(b'{"tampered": true}')
    with pytest.raises(precision.PrecisionError):
        precision.verify_evidence(evidence_dir=tmp_path)
    target.write_bytes(original)
    assert precision.verify_evidence(evidence_dir=tmp_path)["status"] == "PASS"


# 9. Determinism: two builds are byte-identical.
def test_deterministic_build(tmp_path: Path) -> None:
    d1 = tmp_path / "a"
    d2 = tmp_path / "b"
    precision.write_evidence(evidence_dir=d1)
    precision.write_evidence(evidence_dir=d2)
    names = (
        "precision_estimates.json",
        "realized_precision_table.json",
        "board_assertion_recheck.json",
        "breadth_attainability.json",
        "k_leverage.json",
        "precision_summary.md",
        "sizing_decision_v2.json",
        "methodological_revisions_v2.json",
        "finish_ni_sensitivity.json",
        "sizing_summary_v2.md",
        "manifest.json",
    )
    for name in names:
        assert (d1 / name).read_bytes() == (d2 / name).read_bytes()


# ---------------------------------------------------------------------------
# Power functions (acceptance sizing v2): closed-form known examples
# ---------------------------------------------------------------------------

def test_n_for_ni_closed_form_examples() -> None:
    # Key regression: delta=0, SD=0.252, one-sided 95%, 80% power -> n=158.
    assert precision.n_for_ni(0.252, 0.05, 0.0) == 158
    assert precision.n_for_ni(0.252, 0.05, -0.0164) == 348
    assert precision.n_for_ni(0.252, 0.05, 0.0, deff=1.25) == 197
    assert precision.n_for_ni(0.252, 0.05, -0.0164, deff=1.25) == 435
    assert precision.n_for_ni(0.252, 0.05, -0.01, deff=1.5) == 369


def test_power_ni_closed_form_examples() -> None:
    assert precision.power_ni(50, 0.252, 0.05, 0.0) == pytest.approx(0.4044, abs=1e-3)
    assert precision.power_ni(50, 0.252, 0.05, -0.0164) == pytest.approx(0.2413, abs=1e-3)
    assert precision.power_ni(100, 0.252, 0.05, 0.0) == pytest.approx(0.6327, abs=1e-3)
    assert precision.power_ni(100, 0.252, 0.05, -0.0164) == pytest.approx(0.3776, abs=1e-3)
    assert precision.power_ni(400, 0.252, 0.05, 0.0) == pytest.approx(0.9899, abs=1e-3)
    assert precision.power_ni(400, 0.252, 0.05, -0.0164) == pytest.approx(0.8465, abs=1e-3)


def test_n_for_superiority_and_power_closed_form() -> None:
    assert precision.n_for_superiority(0.319, 0.09) == 99  # pessimistic FWR SD
    assert precision.power_superiority(50, 0.158, 0.09) == pytest.approx(0.9807, abs=1e-3)
    assert precision.power_superiority(50, 0.201, 0.09) == pytest.approx(0.8861, abs=1e-3)
    assert precision.power_superiority(100, 0.201, 0.09) == pytest.approx(0.9941, abs=1e-3)


def test_power_collapse_detect_closed_form() -> None:
    assert precision.power_collapse_detect(50, 0.252, 0.10) == pytest.approx(0.8012, abs=1e-3)
    assert precision.power_collapse_detect(75, 0.252, 0.10) == pytest.approx(0.9301, abs=1e-3)
    assert precision.power_collapse_detect(100, 0.252, 0.10) == pytest.approx(0.9777, abs=1e-3)


def test_n_for_collapse_detect_closed_form() -> None:
    assert precision.n_for_collapse_detect(0.252, 0.10) == 83  # 95% detect power
    assert precision.n_for_collapse_detect(0.252, 0.10, target_power=0.80) == 50
    assert precision.n_for_collapse_detect(0.252, 0.10, z=1.96, target_power=0.95) == 83
    assert precision.n_for_collapse_detect(0.252, 0.10, deff=1.25) == 104


def test_n_for_ni_unreachable_returns_none() -> None:
    # margin + delta_assumed <= 0 -> the NI gate is unreachable under that effect.
    assert precision.n_for_ni(0.252, 0.05, -0.05) is None
    assert precision.n_for_ni(0.252, 0.05, -0.06) is None


def test_power_ni_monotonicity() -> None:
    # Power increases in n at fixed delta.
    powers = [precision.power_ni(n, 0.252, 0.05, 0.0) for n in (20, 40, 80, 160, 320)]
    assert all(a < b for a, b in itertools.pairwise(powers))
    # Power decreases as |delta| (decline) grows at fixed n.
    p_mild = precision.power_ni(100, 0.252, 0.05, -0.01)
    p_bad = precision.power_ni(100, 0.252, 0.05, -0.03)
    assert p_mild > p_bad
    assert precision.power_ni(100, 0.252, 0.05, 0.0) > p_mild


def test_resize_panel_floor_governs() -> None:
    # Tiny SD -> formula n far below floor -> floor wins (floor never shrinks).
    panel = precision.resize_panel(
        sd_delta={"Escalate": 0.05, "FinishWithRefusal": 0.05, "Finish": 0.05},
        deff=1.0,
    )
    assert panel["per_terminal"]["Escalate"]["cell_n"] == 50
    assert panel["per_terminal"]["FinishWithRefusal"]["cell_n"] == 100
    assert panel["per_terminal"]["Finish"]["cell_n"] == 100
    assert panel["holdout_total"] == 1000
    # Planning SD (v2 §5 fix) -> exactly the owner quota 50/100/100 -> 1,000.
    panel2 = precision.resize_panel(
        sd_delta=precision.V2_PLAN_SD_DELTA,
        deff=1.0,
        superiority_sd={"FinishWithRefusal": precision.V2_PLAN_FWR_PESSIMISTIC_SD},
    )
    assert panel2["per_terminal"]["Escalate"]["cell_n"] == 50
    assert panel2["per_terminal"]["FinishWithRefusal"]["cell_n"] == 100
    assert panel2["per_terminal"]["Finish"]["cell_n"] == 100
    assert panel2["holdout_total"] == 1000
    assert panel2["t5_episodes"] == 16000
    # Finish internals: collapse-detect sizes the cell; NI lives on the merged layer.
    fin = panel2["per_terminal"]["Finish"]
    assert fin["formula_cell_n_collapse_detect"] == 83  # < floor 100
    assert fin["ni_required_merged_n"] == 275  # < merged 400, floor binds
    assert fin["terminal_merged_n"] == 400
    assert fin["collapse_detect_power_at_cell_n"] == pytest.approx(0.9777, abs=1e-3)
    assert fin["ni_power_at_merged_n"] == pytest.approx(0.9899, abs=1e-3)


def test_resize_panel_accepts_contract_floors() -> None:
    # Floors come from the caller (canonical home: phase6/plan030_p5_contract.py).
    custom = {"Escalate": 60, "FinishWithRefusal": 120, "Finish": 120}
    panel = precision.resize_panel(
        sd_delta={"Escalate": 0.05, "FinishWithRefusal": 0.05, "Finish": 0.05},
        deff=1.0,
        floors=custom,
    )
    assert panel["per_terminal"]["Escalate"]["cell_n"] == 60
    assert panel["per_terminal"]["FinishWithRefusal"]["cell_n"] == 120
    assert panel["per_terminal"]["Finish"]["cell_n"] == 120


def test_defaults_come_from_contract() -> None:
    import phase6.plan030_p5_contract as contract_mod

    # Business numbers (margin, z quantiles, layer floors) bind to the contract.
    assert precision.CONTRACT_ID == contract_mod.CONTRACT_ID == "plan030_p5_contract_v2"
    assert precision.NI_MARGIN == abs(float(contract_mod.NI_MARGIN)) == 0.05
    assert precision.Z_NI == float(contract_mod.Z_NI_ONE_SIDED)
    assert precision.Z == float(contract_mod.Z_SUPERIORITY_TWO_SIDED)
    assert precision.Z_POWER == float(contract_mod.Z_POWER_80)
    assert precision.Z_POWER_95 == float(contract_mod.Z_POWER_95)
    assert precision.V2_FLOORS == dict(contract_mod.CELL_N_FLOOR_BY_TERMINAL)
    assert precision.V2_TERMINAL_MARGINAL_MIN_N == dict(contract_mod.TERMINAL_MARGINAL_MIN_N)
    assert precision.V2_HOLDOUT_TOTAL == int(contract_mod.HOLDOUT_TOTAL) == 1000
    assert precision.V2_T5_EPISODES == int(contract_mod.T5_EPISODES) == 16000
    assert precision.V2_FAMILY_UNIQUE is bool(contract_mod.HOLDOUT_FAMILY_UNIQUE) is True
    # resize_panel defaults (no explicit floors/margin/z) resolve from the contract.
    resolved = precision.resolve_contract_constants()
    assert resolved["layer_floors"]["escalate_cell"] == 50
    assert resolved["layer_floors"]["finish_terminal"] == 400
    assert resolved["ni_margin"] == 0.05
    panel = precision.resize_panel(
        sd_delta=precision.V2_PLAN_SD_DELTA, deff=1.0
    )
    assert panel["per_terminal"]["Escalate"]["cell_n"] == 50
    assert panel["per_terminal"]["FinishWithRefusal"]["cell_n"] == 100
    assert panel["per_terminal"]["Finish"]["cell_n"] == 100
    assert panel["holdout_total"] == 1000
    # Explicit per-call overrides still win over the contract defaults.
    over = precision.resize_panel(
        sd_delta=precision.V2_PLAN_SD_DELTA,
        deff=1.0,
        floors={"Escalate": 60, "FinishWithRefusal": 100, "Finish": 100},
        ni_floor_merged=480,
    )
    assert over["per_terminal"]["Escalate"]["cell_n"] == 60
    assert over["per_terminal"]["Finish"]["cell_n"] == 120  # raised to satisfy merged 480
