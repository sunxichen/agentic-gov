"""CPU-only unit tests for the P5-T2 headroom analyzer + SD/DEFF re-estimator +
pre-registered re-n executor (w3_probe).

Anti-drift focus: with the contract planning SDs the resize rule must parse
back EXACTLY to holdout 1,000 / T5 16,000 episodes; an inflated layer SD must
raise n above its floor and set requires_owner_decision. Band classification
boundaries and the kill-point (7 vs 8 non-Finish cells) are pinned as tests.
"""

from __future__ import annotations

import json
from pathlib import Path

import phase6.plan030_p5_contract as contract
import phase6.plan030_p5_t2_headroom as headroom
import pytest
from phase6.plan030_p5_t2_headroom import (
    BAND_DEAD_POOL,
    BAND_LEARNABLE,
    BAND_ONE_OF_EIGHT,
    BAND_SATURATED,
    analyze_headroom,
    band_counts,
    classify_count,
    estimate_deff,
    execute_resize_rule,
    load_probe_results,
    probe_sd_delta_position,
    reestimate_sds,
)

# ---------------------------------------------------------------------------
# Band classification boundaries (0 / 1 / 2-6 / 7-8 for K=8).
# ---------------------------------------------------------------------------


def test_band_classification_boundaries() -> None:
    assert classify_count(0) == BAND_DEAD_POOL
    assert classify_count(1) == BAND_ONE_OF_EIGHT
    for count in (2, 3, 4, 5, 6):
        assert classify_count(count) == BAND_LEARNABLE
    for count in (7, 8):
        assert classify_count(count) == BAND_SATURATED


def test_band_classification_rejects_out_of_range() -> None:
    with pytest.raises(headroom.HeadroomError):
        classify_count(-1)
    with pytest.raises(headroom.HeadroomError):
        classify_count(9)
    with pytest.raises(headroom.HeadroomError):
        classify_count(4, k=0)


def test_band_counts_histogram() -> None:
    counts = [0, 1, 2, 6, 7, 8, 3]
    bands = band_counts(counts)
    assert bands[BAND_DEAD_POOL] == 1
    assert bands[BAND_ONE_OF_EIGHT] == 1
    assert bands[BAND_LEARNABLE] == 3
    assert bands[BAND_SATURATED] == 2


# ---------------------------------------------------------------------------
# Results loading (both historical shapes + verdict-shaped reports).
# ---------------------------------------------------------------------------


def _row(task_id: str, task_type: str, terminal: str, count: int, family: str | None = None) -> dict[str, object]:
    # Normalized row shape (what load_probe_results emits).
    return {
        "task_id": task_id,
        "task_type": task_type,
        "terminal": terminal,
        "cell": f"{task_type}×{terminal}",
        "k": 8,
        "count": count,
        "family_id": family,
        "difficulty_level": None,
    }


def test_load_probe_results_classification_report_shape(tmp_path: Path) -> None:
    # Raw classification-report-style rows (the historical shape).
    payload = {
        "candidates": [
            {
                "task_id": "t1",
                "task_type": "account_balance_query",
                "expected_terminal_action": "Finish",
                "k": 8,
                "r_complete_one_count": 3,
                "family_id": "fam1",
            },
            {
                "task_id": "t2",
                "task_type": "loan_repayment_query",
                "expected_terminal_action": "Escalate",
                "k": 8,
                "r_complete_one_count": 8,
                "family_id": "fam1",
            },
        ]
    }
    path = tmp_path / "results.json"
    path.write_text(json.dumps(payload))
    results = load_probe_results(path)
    assert results["n_tasks"] == 2
    assert results["rows"][0]["cell"] == "account_balance_query×Finish"
    assert results["rows"][1]["count"] == 8
    assert results["source_sha256"] == headroom.sha256_bytes(path.read_bytes())


def test_load_probe_results_sft_k8_shape(tmp_path: Path) -> None:
    payload = {
        "candidates": [
            {
                "task_id": "t1",
                "task_type": "withdrawal_for_rent",
                "expected_terminal_action": "FinishWithRefusal",
                "sft_k8": {"k": 8, "r_complete_one_count": 5},
            }
        ]
    }
    path = tmp_path / "results.json"
    path.write_text(json.dumps(payload))
    results = load_probe_results(path)
    assert results["rows"][0]["count"] == 5


def test_load_probe_results_rejects_bad_rows(tmp_path: Path) -> None:
    # k mismatch row
    payload = {"candidates": [{"task_id": "t1", "task_type": "account_balance_query",
                               "expected_terminal_action": "Finish", "k": 4, "r_complete_one_count": 2}]}
    path = tmp_path / "k4.json"
    path.write_text(json.dumps(payload))
    with pytest.raises(headroom.HeadroomError, match="k=4 != probe K=8"):
        load_probe_results(path)

    unknown_terminal = {"candidates": [{"task_id": "t1", "task_type": "account_balance_query",
                                        "expected_terminal_action": "Nope", "k": 8, "r_complete_one_count": 2}]}
    path2 = tmp_path / "term.json"
    path2.write_text(json.dumps(unknown_terminal))
    with pytest.raises(headroom.HeadroomError, match="unknown terminal"):
        load_probe_results(path2)


# ---------------------------------------------------------------------------
# Headroom analysis + kill-point.
# ---------------------------------------------------------------------------


def _headroom_results(per_cell: dict[str, list[int]]) -> dict[str, object]:
    rows: list[dict[str, object]] = []
    for cell, counts in per_cell.items():
        task_type, terminal = cell.split("×")
        for i, count in enumerate(counts):
            rows.append(_row(f"{cell}_{i}", task_type, terminal, count))
    return {"schema_version": 1, "evidence_id": "x", "source": "synthetic",
            "source_sha256": "0" * 64, "k": 8, "n_tasks": len(rows), "rows": rows}


def _all_non_finish_cells(counts_per_cell: list[list[int]]) -> dict[str, list[int]]:
    cells: dict[str, list[int]] = {}
    for task_type in ("account_balance_query", "loan_repayment_query",
                      "withdrawal_for_rent", "withdrawal_for_purchase"):
        for terminal in ("Escalate", "FinishWithRefusal"):
            cells[f"{task_type}×{terminal}"] = counts_per_cell.pop(0) if counts_per_cell else [3]
    return cells


def test_kill_point_false_at_seven_true_at_eight() -> None:
    # 7 of 8 non-Finish cells have >= 1 task in the 2-6/8 band -> false.
    seven_signal = [ [3] * 7 + [8] ] * 7 + [[0] * 8]  # 7 cells signal, 1 cell dead
    cells_7 = _all_non_finish_cells(seven_signal)
    analysis_7 = analyze_headroom(_headroom_results(cells_7))
    assert analysis_7["kill_point"]["cells_with_signal_count"] == 7
    assert analysis_7["kill_point"]["pass"] is False

    # 8 of 8 -> true.
    eight_signal = [[3] * 8] * 8
    cells_8 = _all_non_finish_cells(eight_signal)
    analysis_8 = analyze_headroom(_headroom_results(cells_8))
    assert analysis_8["kill_point"]["cells_with_signal_count"] == 8
    assert analysis_8["kill_point"]["pass"] is True


def test_kill_point_requires_saturations_and_dead_pools_not_to_count() -> None:
    # A cell with only 0/8 tasks must not count as signal; only learnable tasks count.
    cells = _all_non_finish_cells([])
    cells["account_balance_query×Escalate"] = [8] * 8  # saturated only
    cells["account_balance_query×FinishWithRefusal"] = [0] * 8  # dead only
    analysis = analyze_headroom(_headroom_results(cells))
    signal = analysis["kill_point"]["cells_with_signal"]
    assert "account_balance_query×Escalate" not in signal
    assert "account_balance_query×FinishWithRefusal" not in signal
    assert analysis["per_cell"]["account_balance_query×Escalate"]["headroom_verdict"] == BAND_SATURATED
    assert analysis["per_cell"]["account_balance_query×FinishWithRefusal"]["headroom_verdict"] == BAND_DEAD_POOL


def test_difficulty_suggestion_archetypes() -> None:
    dead = headroom.difficulty_suggestion({BAND_DEAD_POOL: 10, BAND_ONE_OF_EIGHT: 2, BAND_LEARNABLE: 0, BAND_SATURATED: 0})
    assert dead["level"] == "L1"
    saturated = headroom.difficulty_suggestion({BAND_DEAD_POOL: 0, BAND_ONE_OF_EIGHT: 1, BAND_LEARNABLE: 0, BAND_SATURATED: 11})
    assert saturated["level"] == "L3"
    one = headroom.difficulty_suggestion({BAND_DEAD_POOL: 0, BAND_ONE_OF_EIGHT: 6, BAND_LEARNABLE: 3, BAND_SATURATED: 1})
    assert one["level"] == "L2"
    keep = headroom.difficulty_suggestion({BAND_DEAD_POOL: 0, BAND_ONE_OF_EIGHT: 0, BAND_LEARNABLE: 8, BAND_SATURATED: 0})
    assert keep["level"] == "KEEP"
    # C2 red line is attached to every suggestion.
    assert "evidence reachability" in dead["red_line"]
    assert "never" in saturated["red_line"]


def test_per_cell_pass_at_8_and_band_counts() -> None:
    results = _headroom_results({"account_balance_query×Escalate": [2, 8, 0]})
    analysis = analyze_headroom(results)
    cell = analysis["per_cell"]["account_balance_query×Escalate"]
    assert cell["n_tasks"] == 3
    assert cell["pass_at_8"] == pytest.approx((2 + 8 + 0) / 24)
    assert cell["band_counts"][BAND_LEARNABLE] == 1
    assert cell["band_counts"][BAND_SATURATED] == 1
    assert cell["band_counts"][BAND_DEAD_POOL] == 1
    assert cell["difficulty_suggestion"]["level"] == "L1"  # dead share present


# ---------------------------------------------------------------------------
# SD / DEFF re-estimation.
# ---------------------------------------------------------------------------


def test_reestimate_sds_labels_caliber_and_n() -> None:
    results = _headroom_results(
        {"account_balance_query×Finish": [2, 4, 6, 8] * 4,
         "loan_repayment_query×Escalate": [0, 1, 3, 5] * 4}
    )
    sd = reestimate_sds(results)
    assert sd["layers"]["overall"]["n_tasks"] == 32
    assert "caliber" in sd["layers"]["overall"]
    assert sd["layers"]["Escalate"]["n_tasks"] == 16
    assert sd["layers"]["Finish"]["n_tasks"] == 16
    assert sd["layers"]["midband_2_6_8"]["n_tasks"] > 0
    assert "not SD of deltas" in sd["layers"]["overall"]["caliber"]


def test_estimate_deff_holdout_always_one() -> None:
    # No family ids -> not estimable, holdout DEFF stays 1.0 (contract target).
    rows = [_row(f"t{i}", "account_balance_query", "Finish", 3) for i in range(6)]
    results = {"schema_version": 1, "evidence_id": "x", "source": "s", "source_sha256": "0" * 64,
               "k": 8, "n_tasks": 6, "rows": rows}
    deff = estimate_deff(results)
    assert deff["estimable"] is False
    assert deff["holdout_deff"] == 1.0
    assert contract.DEFF_TARGET == 1.0


def test_estimate_deff_family_clustering() -> None:
    # Two tight families: fam_a all rate 3/8, fam_b all rate 7/8 -> high ICC.
    rows = [_row(f"a{i}", "account_balance_query", "Finish", 3, "fam_a") for i in range(5)]
    rows += [_row(f"b{i}", "loan_repayment_query", "Finish", 7, "fam_b") for i in range(5)]
    results = {"schema_version": 1, "evidence_id": "x", "source": "s", "source_sha256": "0" * 64,
               "k": 8, "n_tasks": 10, "rows": rows}
    deff = estimate_deff(results)
    assert deff["estimable"] is True
    assert deff["pilot_deff"] > 1.0
    assert deff["holdout_deff"] == 1.0
    assert "NEVER" in deff["holdout_deff_note"] or "never" in deff["holdout_deff_note"]


# ---------------------------------------------------------------------------
# Pre-registered re-n executor (anti-drift regressions).
# ---------------------------------------------------------------------------


def test_resize_rule_planning_sds_parse_to_owner_quota() -> None:
    out = execute_resize_rule()
    layers = {row["layer_id"]: row for row in out["layers"]}
    assert layers["escalate_cell"]["final_n"] == 50
    assert layers["fwr_cell"]["final_n"] == 100
    assert layers["finish_cell"]["final_n"] == 100
    assert layers["finish_terminal"]["final_n"] == 400
    assert out["holdout_total"] == 1000
    assert out["t5_episodes"] == 16000
    assert out["layers_raised_above_floor"] == []
    assert out["requires_owner_decision"] is False
    # The power layer at the final n matches the acceptance's recorded facts.
    finish_cell_power = layers["finish_cell"]["power_at_final_n"]
    finish_terminal_power = layers["finish_terminal"]["power_at_final_n"]
    assert finish_cell_power == pytest.approx(0.978, abs=5e-3)
    assert finish_terminal_power == pytest.approx(0.990, abs=5e-3)
    # Cross-check with the contract's own rule: no drift.
    assert all(v["matches"] for v in out["contract_crosscheck"].values())


def test_resize_rule_inflated_sd_raises_and_requires_owner(tmp_path: Path) -> None:
    inflated = {
        "fwr_cell": {
            "sd": 0.5,
            "caliber": "test-inflated pessimistic FWR SD",
            "source": "synthetic test",
            "n": 8,
        }
    }
    out = execute_resize_rule(sd_by_layer=inflated)
    fwr = next(row for row in out["layers"] if row["layer_id"] == "fwr_cell")
    assert fwr["final_n"] > fwr["floor"]
    assert out["requires_owner_decision"] is True
    assert out["layers_raised_above_floor"] == ["fwr_cell"]
    assert out["holdout_total"] > 1000
    assert out["t5_episodes"] > 16000
    assert "test-inflated" in fwr["sd_caliber"]


def test_resize_rule_requires_caliber_tags(tmp_path: Path) -> None:
    untagged = {"escalate_cell": {"sd": 0.2}}  # no caliber / source
    with pytest.raises(headroom.HeadroomError, match="caliber"):
        execute_resize_rule(sd_by_layer=untagged)
    with pytest.raises(headroom.HeadroomError, match="deff"):
        execute_resize_rule(deff=0.9)
    with pytest.raises(headroom.HeadroomError, match="unknown sd_by_layer"):
        execute_resize_rule(sd_by_layer={"bogus_layer": {"sd": 0.2, "caliber": "c", "source": "s"}})


def test_resize_rule_sensitivity_grid() -> None:
    out = execute_resize_rule()
    points = out["sensitivity"]["points"]
    assert set(points) == {
        "delta_+0.00pp_deff_1.00",
        "delta_+0.00pp_deff_1.25",
        "delta_-1.64pp_deff_1.00",
        "delta_-1.64pp_deff_1.25",
    }
    # The -1.64pp / DEFF 1.25 cell is the documented tripwire sensitivity.
    assert points["delta_-1.64pp_deff_1.25"]["n_per_finish_cell"] >= 700
    assert points["delta_+0.00pp_deff_1.00"]["n_per_finish_cell"] < 400


def test_sd_delta_position_is_honest() -> None:
    results = _headroom_results({"account_balance_query×Finish": [3] * 8})
    pos = probe_sd_delta_position(results)
    assert "sd_delta" in pos["probe_cannot_give"]
    assert "sqrt(2)*SD_A" in pos["probe_cannot_give"]["voided_bound"]
    assert "never used" in pos["probe_cannot_give"]["voided_bound"]
    assert "adopted_position" in pos
    assert pos["probe_can_give"]["sd_a_per_layer"]["overall"] is not None


# ---------------------------------------------------------------------------
# Self-check over the historical two-arm data (labeled, not probe results).
# ---------------------------------------------------------------------------


def test_self_check_planning_column_matches_owner_quota() -> None:
    out = headroom.run_self_check()
    assert out["label"] == "SELF_CHECK_NOT_PROBE_RESULTS"
    assert out["complete_pair_count"] == 148
    planning = out["resize_with_planning_sds"]
    assert planning["holdout_total"] == 1000
    assert planning["t5_episodes"] == 16000
    # Single-arm path gives SD_A per layer, never SD_delta.
    assert "sd_a" in out["sd_a_single_arm_path"]["layers"]["overall"]
    assert "sd_delta_observed" in out["sd_delta_two_arm_path"]["overall"]
    # Historical data has no family field -> DEFF not estimable (honest).
    assert out["deff"]["estimable"] is False


# ---------------------------------------------------------------------------
# CLI surface smoke (commands return status PASS / exit code 0).
# ---------------------------------------------------------------------------


def test_cli_schema_and_self_check(tmp_path: Path) -> None:
    evidence_dir = tmp_path / "evidence"
    assert headroom.main(["schema", "--evidence-dir", str(evidence_dir)]) == 0
    assert headroom.main(["self-check", "--evidence-dir", str(evidence_dir)]) == 0
    assert (evidence_dir / "headroom_report_schema.json").is_file()
    assert (evidence_dir / "resize_rule_execution.json").is_file()
    assert (evidence_dir / "summary.json").is_file()


# ---------------------------------------------------------------------------
# Pre-probe predictions (addendum A) + prediction-vs-observed comparison.
# ---------------------------------------------------------------------------


def test_pre_probe_predictions_table() -> None:
    preds = headroom.build_pre_probe_predictions()
    assert len(preds["per_cell"]) == 12
    # Matrix aggregation cross-checks the orchestrator's addendum A2 numbers.
    assert all(
        out["addendum_crosscheck_match"] for out in preds["per_cell"].values()
    )
    # Pre-registered predictions reproduce the addendum A5 wording.
    assert preds["per_cell"]["account_balance_query×Escalate"]["predicted_band"] == "dead_or_rare"
    assert preds["per_cell"]["account_balance_query×FinishWithRefusal"]["predicted_band"] == "dead_or_rare"
    assert preds["per_cell"]["withdrawal_for_rent×FinishWithRefusal"]["predicted_band"] == "rare_1_3_of_8"
    assert preds["per_cell"]["loan_repayment_query×FinishWithRefusal"]["predicted_band"] == "learnable_2_6_of_8"
    assert preds["per_cell"]["withdrawal_for_rent×Finish"]["predicted_band"] == "saturated_7_8_of_8"
    # G5/B4 consequence preview: two dead non-Finish cells -> slack 0, B4 fails.
    preview = preds["consequence_preview"]
    assert preview["predicted_dead_or_rare_nonfinish_cells"] == [
        "account_balance_query×Escalate",
        "account_balance_query×FinishWithRefusal",
    ]
    assert preview["g5_slack_cells_if_prediction_holds"] == 0
    assert "g5_required_of_8" in preview and preview["g5_required_of_8"] == 6
    assert "b4" in preview["b4_kill_point_consequence"].lower()


def test_kill_point_g5_slack_and_b4_dead_fields() -> None:
    # Two dead non-Finish cells among the 8.
    cells = _all_non_finish_cells([])
    cells["account_balance_query×Escalate"] = [0] * 8
    cells["account_balance_query×FinishWithRefusal"] = [0] * 8
    analysis = analyze_headroom(_headroom_results(cells))
    kp = analysis["kill_point"]
    assert kp["b4_dead_nonfinish_cells"] == [
        "account_balance_query×Escalate",
        "account_balance_query×FinishWithRefusal",
    ]
    assert kp["g5_slack_cells"] == 0  # 8 - 2 dead - 6 required
    assert kp["pass"] is False

    # No dead cells -> slack 2.
    clean = analyze_headroom(_headroom_results(_all_non_finish_cells([[3] * 8] * 8)))
    assert clean["kill_point"]["b4_dead_nonfinish_cells"] == []
    assert clean["kill_point"]["g5_slack_cells"] == 2


def test_prediction_comparison() -> None:
    preds = headroom.build_pre_probe_predictions()
    # Observed: rent×Finish saturated (matches prediction), abq×Escalate
    # learnable (diverges from the dead_or_rare prediction).
    cells = {
        "withdrawal_for_rent×Finish": [8] * 8,
        "account_balance_query×Escalate": [4] * 8,
    }
    results = _headroom_results(cells)
    comparison = headroom.compare_predictions(results, preds)
    per_cell = comparison["per_cell"]
    assert per_cell["withdrawal_for_rent×Finish"]["match"] is True
    assert per_cell["account_balance_query×Escalate"]["match"] is False
    assert comparison["matched_cells"] == 1
    assert "written before probe data" in comparison["pre_registration_note"]
    assert comparison["per_cell"]["withdrawal_for_rent×Finish"]["observed_dominant_band"] == BAND_SATURATED


def test_cli_predictions(tmp_path: Path) -> None:
    evidence_dir = tmp_path / "evidence"
    assert headroom.main(["predictions", "--evidence-dir", str(evidence_dir)]) == 0
    assert (evidence_dir / "pre_probe_predictions.json").is_file()
