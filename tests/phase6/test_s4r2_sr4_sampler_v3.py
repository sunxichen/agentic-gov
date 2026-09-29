"""Focused Dev-only tests for S4-R2 SR4 sampler-v3 preflight."""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import replace
from pathlib import Path

import pytest
from phase6.s4r2_sr4_sampler_v3 import (
    C0_C15_RECOVERY_PREFLIGHT,
    CURRICULUM,
    DEFAULT_SOURCE_MIX,
    SR6_10_STEP_PREFLIGHT,
    SampleRecord,
    SamplerV3Config,
    SamplerV3Error,
    authenticate_lineage,
    build_preflight,
    exposure_report,
    load_sr4_pool,
    replay_selection,
    validate_pool_contract,
    write_evidence,
)


def _record(
    task_id: str,
    *,
    source: str = "hard_train_v2",
    route_bucket: str = "direct_rl",
    task_type: str = "loan_repayment_query",
    action: str = "Finish",
    family_id: str | None = None,
    concept: str = "concept-a",
    pair_id: str | None = None,
) -> SampleRecord:
    return SampleRecord(
        task_id=task_id,
        source=source,
        route_bucket=route_bucket,
        task_type=task_type,
        expected_terminal_action=action,
        family_id=family_id or f"family-{task_id}",
        concept_template=concept,
        pair_id=pair_id,
        pair_side=None,
        naturalization_of=None,
        pass_rate=0.5,
        k=8,
        success_count=4,
    )


def test_authoritative_overlay_is_loaded_with_exact_effective_counts() -> None:
    records = load_sr4_pool()
    overlay = [row for row in records if row.source in {"hard_train_v2", CURRICULUM}]
    assert sum(row.route_bucket == "direct_rl" for row in overlay) == 102
    assert sum(row.route_bucket == CURRICULUM for row in overlay) == 92
    assert sum(row.route_bucket == "canary" for row in overlay) == 106


def test_config_rejects_silent_curriculum_replacement() -> None:
    bad = SamplerV3Config(
        source_mix={
            "historical_t2": 0.35,
            "historical_t7_hard_v1": 0.15,
            "hard_train_v2": 0.50,
            CURRICULUM: 0.0,
        },
        curriculum_claimed=True,
    )
    with pytest.raises(SamplerV3Error, match="source mix"):
        bad.validate()


def test_pair_units_are_selected_atomically() -> None:
    records = [
        *load_sr4_pool(),
        _record(
            "synthetic-pair-a",
            source="historical_t2",
            pair_id="synthetic-pair",
            task_type="account_balance_query",
            action="Finish",
            concept="synthetic-pair",
        ),
        _record(
            "synthetic-pair-b",
            source="historical_t2",
            pair_id="synthetic-pair",
            task_type="account_balance_query",
            action="Finish",
            concept="synthetic-pair",
        ),
    ]
    audit = replay_selection(records, steps=10, config=SamplerV3Config(DEFAULT_SOURCE_MIX))
    selected = {str(row["task_id"]) for row in audit}
    assert {"synthetic-pair-a", "synthetic-pair-b"} <= selected


def test_replays_preserve_source_mix_canary_and_concentration_contract() -> None:
    data = build_preflight()
    assert set(data["replays"]) == {"10", "15", "50"}
    for replay in data["replays"].values():
        report = replay["report"]
        assert report["total_group_budget"] == report["steps"] * report["groups_per_step"]
        assert report["canary"]["selected"] == report["steps"]
        assert report["canary"]["gradient_eligible_selected"] == 0
        assert report["curriculum"]["selected"] > 0
        assert report["curriculum"]["effective_gradient_eligible_selected"] == 0
        assert report["concentration"]["gates"] == {"family": True, "top1": True, "top7": True}
        assert report["gates"]["source_ranges"] is True
        assert report["gates"]["curriculum_nonzero"] is True
        assert report["gates"]["selected_expected_ap_lt_0_08"] is True
        assert report["gates"]["terminal_action_ranges"] is True
        if report["preflight_identity"] in {
            SR6_10_STEP_PREFLIGHT,
            C0_C15_RECOVERY_PREFLIGHT,
        }:
            assert report["gates"]["terminal_action_denominator"] == (
                "gradient-eligible selected groups (prospective selection only)"
            )
            assert report["recovery_c0_c15_preflight_selection"]["enforced_for_this_preflight"]
        else:
            assert report["preflight_identity"] == "UNRELATED_DIAGNOSTIC"
            assert not report["recovery_c0_c15_preflight_selection"]["enforced_for_this_preflight"]
        assert report["no_hard_quotas"] == ["synthesis_dimension", "persona", "reveal"]


def test_named_recovery_preflights_pass_action_and_expected_af_gates() -> None:
    data = build_preflight()
    expected = {
        "10": SR6_10_STEP_PREFLIGHT,
        "15": C0_C15_RECOVERY_PREFLIGHT,
    }
    for steps, identity in expected.items():
        report = data["replays"][steps]["report"]
        assert report["preflight_identity"] == identity
        assert report["terminal_action_contract"]["recovery_applies"] is True
        assert report["gates"]["terminal_action_ranges"] is True
        assert report["gates"]["selected_expected_af_lt_0_02"] is True
        assert report["gates"]["all_design_gates_pass"] is True


def test_unrelated_short_diagnostic_retains_final_eval_action_contract() -> None:
    from phase6.s4r2_final_eval_contract import TERMINAL_ACTION_SHARES

    config = SamplerV3Config(DEFAULT_SOURCE_MIX)
    report = exposure_report(
        [_record("unrelated-short").audit_row(step=0)],
        steps=1,
        config=config,
        inputs={},
    )

    assert report["preflight_identity"] == "UNRELATED_DIAGNOSTIC"
    assert report["terminal_action_contract"] == {
        "recovery_applies": False,
        "ranges": TERMINAL_ACTION_SHARES,
    }
    assert report["recovery_c0_c15_preflight_selection"]["enforced_for_this_preflight"] is False
    with pytest.raises(SamplerV3Error, match="requires exactly 10 steps"):
        replay_selection(
            load_sr4_pool(),
            steps=1,
            config=config,
            preflight_id=SR6_10_STEP_PREFLIGHT,
        )


def test_preflight_applies_prospective_abf_canary_only_amendment() -> None:
    data = build_preflight()
    # ABF x Finish is removed from the training-required-nonempty set by the
    # owner-approved prospective SR2 amendment; it is no longer a blocker.
    assert ["account_balance_query", "Finish"] not in data["pool_contract"][
        "empty_required_target_cells"
    ]
    assert data["pool_contract"]["empty_required_target_cells"] == []
    assert ["account_balance_query", "Finish"] not in data["pool_contract"][
        "training_required_cells"
    ]
    exception = data["pool_contract"]["selection_exposure_exception"]
    assert exception["cell"] == ["account_balance_query", "Finish"]
    assert exception["amendment_id"] == "SR2-AMENDMENT-ABF-CANARY-ONLY-20260721"
    assert exception["noncanary_rows"] == 0
    assert exception["gradient_eligible_selected_noncanary_rows"] == 0
    assert exception["required_gradient_eligible_selected_noncanary_share"] == 0.00
    for replay in data["replays"].values():
        report = replay["report"]
        # The 11 non-excepted training-required cells are all non-empty.
        assert report["gates"]["required_target_cells_nonempty"] is True
        # ABF x Finish selected exposure is exactly 0%.
        assert report["gates"]["abf_finish_selected_exposure_exactly_zero"] is True
        amendment = report["preflight_selection_exposure_amendment"]
        assert amendment["abf_finish_gradient_eligible_selected_count"] == 0
        assert amendment["abf_finish_selected_exposure_share"] == 0.0
        assert amendment["required_selected_share"] == 0.00
        assert amendment["gate"] is True
        assert amendment["final_eval_representation_unchanged"] == "2%-10% in TARGET_CELLS"
        # Final-eval target range for ABF x Finish is reported as eval-only.
        assert report["gates"]["abf_finish_target_range_final_eval_only"]["low"] == 0.02
        assert report["gates"]["abf_finish_target_range_final_eval_only"]["high"] == 0.10
        # Recovery action shares are independently enforced; unrelated AP/AF
        # gates remain fail-closed rather than being silently relaxed.
        recovery = report["recovery_c0_c15_preflight_selection"]
        assert recovery["ranges"] == {
            "Finish": [0.45, 0.55],
            "Escalate": [0.20, 0.30],
            "FinishWithRefusal": [0.20, 0.30],
        }
        assert report["gates"]["terminal_action_ranges"] is True
        assert recovery["final_eval_representation_unchanged"] is True
        assert recovery["enforced_for_this_preflight"] is (
            report["preflight_identity"]
            in {SR6_10_STEP_PREFLIGHT, C0_C15_RECOVERY_PREFLIGHT}
        )
        assert report["curriculum"]["sr5_required_before_sr6"] is True
        assert report["status"] == "DEV_ONLY_PROSPECTIVE_AMENDMENT_ABF_CANARY_ONLY"
        # Prohibited claims are carried in the report.
        assert "144/144 proves broad mastery" in amendment["prohibited_claims"]
        assert "retention under zero direct gradient exposure" in amendment["permitted_claims"]


def test_recovery_action_ranges_count_only_gradient_groups() -> None:
    config = SamplerV3Config(DEFAULT_SOURCE_MIX)
    gradient = [
        *[_record(f"finish-{index}", action="Finish") for index in range(35)],
        *[_record(f"escalate-{index}", action="Escalate") for index in range(18)],
        *[_record(f"refusal-{index}", action="FinishWithRefusal") for index in range(17)],
    ]
    excluded = [
        _record("canary", route_bucket="canary", action="Escalate"),
        _record("inactive-curriculum", source=CURRICULUM, route_bucket=CURRICULUM, action="Finish"),
        replace(
            _record("non-gradient", action="FinishWithRefusal"),
            f2_gradient_eligible=False,
        ),
    ]
    audit = [record.audit_row(step=0) for record in [*gradient, *excluded]]
    report = exposure_report(
        audit,
        steps=10,
        config=config,
        inputs={},
        preflight_id=SR6_10_STEP_PREFLIGHT,
    )

    assert report["terminal_action_counts_noncanary"]["Finish"] == 36
    recovery = report["recovery_c0_c15_preflight_selection"]
    assert recovery["gradient_eligible_selected_count"] == 70
    assert recovery["selection_only_not_training_evidence"] is True
    assert recovery["terminal_action_counts_gradient_eligible_selected"] == {
        "Escalate": 18,
        "Finish": 35,
        "FinishWithRefusal": 17,
    }
    assert recovery["reference_70_gradient_groups"] == {
        "Finish": 35,
        "Escalate": 18,
        "FinishWithRefusal": 17,
    }
    assert report["gates"]["terminal_action_ranges"] is True


def test_final_eval_target_cells_remain_unchanged_at_2_to_10_pct_for_abf() -> None:
    from phase6.s4r2_final_eval_contract import TARGET_CELLS

    abf = next(
        cell
        for cell in TARGET_CELLS
        if cell["task_type"] == "account_balance_query" and cell["action"] == "Finish"
    )
    assert abf["low"] == 0.02
    assert abf["high"] == 0.10


def test_training_required_cells_exclude_abf_finish_and_keep_other_eleven() -> None:
    from phase6.s4r2_final_eval_contract import TARGET_CELLS, training_required_cells

    training_cells = training_required_cells()
    assert len(training_cells) == 11
    assert {(cell["task_type"], cell["action"]) for cell in training_cells} == {
        (cell["task_type"], cell["action"])
        for cell in TARGET_CELLS
        if not (cell["task_type"] == "account_balance_query" and cell["action"] == "Finish")
    }


def test_curriculum_is_nonzero_source_not_a_required_route_for_every_target_cell() -> None:
    contract = validate_pool_contract(load_sr4_pool(), SamplerV3Config(DEFAULT_SOURCE_MIX))
    assert len(contract["curriculum_cells"]) < 12
    assert "empty_claimed_curriculum_cells" not in contract
    assert contract["curriculum_nonzero_required"] is True


def test_f2_pair_unit_exclusions_never_enter_gradient_replay_denominators() -> None:
    records = load_sr4_pool()
    ineligible_units = {
        row.unit_key
        for row in records
        if row.source in {"historical_t2", "historical_t7_hard_v1"} and not row.f2_gradient_eligible
    }
    assert ineligible_units
    audit = replay_selection(records, steps=50, config=SamplerV3Config(DEFAULT_SOURCE_MIX))
    selected_gradient_units = {
        str(row["sampling_unit_key"])
        for row in audit
        if bool(row["gradient_eligible_selected"])
    }
    assert not selected_gradient_units & ineligible_units
    assert all(
        not row["gradient_eligible_selected"]
        for row in audit
        if str(row["sampling_unit_key"]) in ineligible_units
    )


def test_route_body_anchor_mismatch_fails_closed(tmp_path: Path) -> None:
    route = Path("phase6/artifacts/learnability_v2/learnability_v2_route.jsonl")
    route_copy = tmp_path / "route.jsonl"
    rows = route.read_text(encoding="utf-8").splitlines()
    body = json.loads(rows[1])
    body["task_type"] = "tampered_task_type"
    route_copy.write_text(
        "\n".join([rows[0], json.dumps(body), *rows[2:]]) + "\n", encoding="utf-8"
    )
    with pytest.raises(SamplerV3Error, match="frozen route SHA mismatch"):
        authenticate_lineage(route_path=route_copy)


def test_overlay_and_correspondingly_modified_ledger_fail_anchor(tmp_path: Path) -> None:
    overlay_src = Path(
        "phase6/artifacts/s4r2_sr3_cuda_evidence/"
        "s4r2_sr3_k16_s1_recheck_20260720_101442/classification_k16_overlay"
    )
    overlay = tmp_path / "classification_k16_overlay"
    shutil.copytree(overlay_src, overlay)
    ledger_path = tmp_path / "hashes.json"
    shutil.copy2(overlay_src.parent / "hashes.json", ledger_path)
    modified = overlay / "direct_rl_manifest.jsonl"
    modified.write_text("{}\n", encoding="utf-8")
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    ledger["output"]["classification_k16_overlay/direct_rl_manifest.jsonl"] = hashlib.sha256(
        modified.read_bytes()
    ).hexdigest()
    ledger_path.write_text(json.dumps(ledger, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    with pytest.raises(SamplerV3Error, match="frozen K16 hash ledger SHA mismatch"):
        authenticate_lineage(overlay_dir=overlay)


def test_evidence_is_deterministic_and_has_draft_only_sr6_interface(tmp_path: Path) -> None:
    first = write_evidence(tmp_path / "one")
    second = write_evidence(tmp_path / "two")
    assert first == second
    report = json.loads((tmp_path / "one" / "sr4_pre_run_exposure_report.json").read_text())
    interface = json.loads((tmp_path / "one" / "sr6_interface_draft.json").read_text())
    assert report["status"] == "DEV_ONLY_PROSPECTIVE_AMENDMENT_ABF_CANARY_ONLY"
    assert interface["status"] == "DRAFT_BLOCKED_PENDING_SR5"
    assert interface["recovery_c0_c15_preflight_selection"]["ranges"] == {
        "Finish": [0.45, 0.55],
        "Escalate": [0.20, 0.30],
        "FinishWithRefusal": [0.20, 0.30],
    }
    assert interface["recovery_c0_c15_preflight_selection"]["membership"] == (
        "immutable within C0→C15; reassessment only at C15"
    )


def test_empty_required_cell_is_reported_as_a_closed_gate() -> None:
    config = SamplerV3Config(
        {
            "historical_t2": 0.35,
            "historical_t7_hard_v1": 0.15,
            "hard_train_v2": 0.50,
            CURRICULUM: 0.0,
        },
        curriculum_claimed=False,
    )
    records = [_record("only-loan")]
    contract = validate_pool_contract(records, config)
    assert contract["empty_required_target_cells"]
    audit = [_record("only-loan").audit_row(step=0)]
    report = exposure_report(audit, steps=1, config=config, inputs={})
    assert report["gates"]["required_target_cells_nonempty"] is False
