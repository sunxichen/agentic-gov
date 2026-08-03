"""Tests for the additive P4-T2B/T2C owner admission exception."""

from __future__ import annotations

import json
from pathlib import Path

import phase6.plan030_p4_t2bc_owner_exception as exc


def test_owner_exception_preserves_violations_and_admits_final_rows() -> None:
    decision = exc.build_owner_exception()
    assert decision["status"] == "AUTHORIZED_ADMISSION_OF_EXISTING_FINAL_ROWS_BY_TRANSPARENT_EXCEPTION"
    assert decision["scientific_interpretation"]["original_receipts_remain_noncompliant"] is True
    assert decision["scientific_interpretation"]["original_cap_violations_preserved"] is True
    assert decision["t2b"]["admitted_row_count"] == 24
    assert decision["t2b"]["waivers"]["known_violating_slot_calls"] == 4
    assert decision["t2c"]["admitted_row_count"] == 40
    assert decision["t2c"]["waivers"]["known_violating_target_outer_attempts"] == 8
    assert decision["t2c"]["waivers"]["provider_calls_preferred"] == 79
    assert decision["t2c"]["waivers"]["provider_calls_upper_bound"] == 155
    assert decision["t2c"]["may_enter_gradient"] is False


def test_exception_does_not_authorize_compute_or_incident_outputs() -> None:
    boundaries = exc.build_owner_exception()["boundaries"]
    assert boundaries["provider_calls_newly_authorized"] == 0
    assert boundaries["deepseek_v4_pro_authorized"] is False
    assert boundaries["cuda_authorized"] is False
    assert boundaries["k8_authorized"] is False
    assert boundaries["eval_execution_authorized"] is False
    assert boundaries["training_execution_authorized"] is False
    assert boundaries["incident_era_outputs_admitted"] is False
    assert boundaries["incident_era_provider_accounting"] == "UNKNOWN_HISTORICAL_ONLY"
    assert boundaries["intermediate_failed_run_rows_admitted"] is False


def test_written_exception_bundle_verifies() -> None:
    result = exc.verify_exception_bundle()
    assert result["status"] == "PASS_OWNER_EXCEPTION_BUNDLE"
    assert result["t2b_admitted_rows"] == 24
    assert result["t2c_admitted_rows"] == 40
    assert result["t2c_may_enter_gradient"] is False
    assert result["new_provider_calls_authorized"] == 0

    t2b_rows = [
        json.loads(line)
        for line in Path(exc.T2B_ROWS_OVERRIDE_PATH).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(t2b_rows) == 24
    assert all(row["admitted_to_train"] is True for row in t2b_rows)
    assert all(row["admission_status"] == "ADMITTED_BY_OWNER_EXCEPTION" for row in t2b_rows)

    t2c = json.loads(Path(exc.T2C_OVERRIDE_PATH).read_text(encoding="utf-8"))
    assert t2c["admissible_for_formal_panel_use"] is True
    assert t2c["may_enter_gradient"] is False
    assert t2c["provider_calls_newly_authorized"] == 0
