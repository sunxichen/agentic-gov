"""Focused assertions for the S4-R1 frozen exposure audit."""

from __future__ import annotations

import json
from pathlib import Path

from phase6.s4r1_exposure_audit import EXPECTED, SEVEN_PREFIXES, audit, prefix, write_evidence


def test_frozen_counts_and_terminal_margins() -> None:
    data = audit()
    facts = data["facts"]
    assert data["checks"]["all_pass"] is True
    assert facts["total_selected_rows"] == EXPECTED["selected"]
    assert facts["gradient_eligible_noncanary"] == EXPECTED["gradient"]
    assert facts["loan"] == 294
    assert facts["t7_hard"] == 60
    assert (facts["finish"], facts["escalate"], facts["finish_with_refusal"]) == (322, 20, 7)
    assert facts["seven_prefix"] == 206
    assert facts["route_core"] == 858
    assert facts["route_seven_prefix_core"] == 437
    assert facts["route_hard_v1_core"] == 207


def test_sr1_status_has_no_stale_sr2_approval_blocker() -> None:
    reason = audit()["status_reason"].lower()
    assert "owner must approve sr2" not in reason
    assert "sr2 is owner-approved" in reason
    assert "future s4-r2 feasibility/data generation, not started" in reason


def test_formal_family_and_prefix_are_separate() -> None:
    data = audit()
    concentration = data["concentration"]
    assert data["join_coverage"]["formal_family_id"] == 400
    assert concentration["formal_family"]["namespace"] == "manifest_family_id"
    assert concentration["concept_prefix"]["namespace"] == "task_id_prefix_not_formal_family"
    for row in data["rows"]:
        if row["concept_template_prefix"]:
            assert row["formal_family_id"] != row["concept_template_prefix"]
            assert row["formal_family_source"] in {"stream1_train_manifest", "t7_training_manifest"}


def test_prefix_concentration_has_both_denominators() -> None:
    values = audit()["concentration"]["concept_prefix"]
    assert values["prefix_bearing_groups"] < EXPECTED["gradient"]
    assert values["top1_share_all_gradient_349"] < values["top1_share_conditional_prefix_bearing"]
    assert values["top7_share_all_gradient_349"] < values["top7_share_conditional_prefix_bearing"]
    assert "all-gradient denominator" in values["denominator_status"].lower()


def test_r3_effective_probe_semantics() -> None:
    check = audit()["r3_effective_probe_check"]
    assert check["overlay_route_rows"] == 35
    assert check["selected_overlay_rows"] >= 1
    assert check["route_fields_match_r3_sidecar"] is True
    assert check["selected_effective_probe_matches_r3_sidecar"] is True
    assert check["pass"] is True


def test_residual_reports_primary_and_alternatives() -> None:
    result = audit()["residual"]
    assert result["status"] == "observational_only_under_A4_1"
    assert result["primary"]["name"] == "uniform_gradient_noncanary"
    assert len(result["alternatives"]) == 2
    assert result["difference_reported"] is True


def test_prefix_parser_and_designated_prefixes() -> None:
    assert prefix("stage_d_p3_main_main_DC-05_000814") == "stage_d_p3_main_main_DC-05"
    assert prefix("hard_v1_bank_not_linked_loan_repayment_query_0002") is None
    assert len(SEVEN_PREFIXES) == 7


def test_evidence_is_deterministic(tmp_path: Path) -> None:
    first = write_evidence(tmp_path / "one")
    second = write_evidence(tmp_path / "two")
    assert first == second
    summary = json.loads((tmp_path / "one" / "sr1_exposure_audit_summary.json").read_text())
    assert summary["status"] == "ACCEPT_WITH_ACTION"
    assert (
        len((tmp_path / "one" / "sr1_enriched_selection_rows.jsonl").read_text().splitlines())
        == 400
    )
