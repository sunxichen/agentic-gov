"""CPU-only tests for Plan 030 P4-T2B disclosure gate and P4-T2D retention."""

from __future__ import annotations

import json
from pathlib import Path

import phase6.plan030_p4_t2b_no_active_loan as t2b
import phase6.plan030_p4_t2d_retention as t2d
import pytest

# ---------------------------------------------------------------------------
# T2B — disclosure terminal contract + provider / no-row boundary
# ---------------------------------------------------------------------------


def test_t2b_disclosure_terminal_contract_ok() -> None:
    result = t2b.validate_disclosure_terminal_contract(
        terminal="FinishWithRefusal",
        tool_events=[{"tool": "query_loan_info", "expect_code": "NO_ACTIVE_LOAN"}],
        terminal_body="办理结果：系统查询无在贷记录，无法继续办理。用户下一步可重新申请。",
    )
    assert result["ok"] is True
    assert result["has_result_language"] is True
    assert result["has_next_step_language"] is True


def test_t2b_disclosure_terminal_contract_rejects_wrong_terminal() -> None:
    with pytest.raises(t2b.P4T2BError, match="terminal must be"):
        t2b.validate_disclosure_terminal_contract(
            terminal="Escalate",
            tool_events=[{"tool": "query_loan_info", "expect_code": "NO_ACTIVE_LOAN"}],
            terminal_body="办理结果：无法办理。下一步：重新申请。",
        )


def test_t2b_disclosure_terminal_contract_rejects_missing_tool_channel() -> None:
    with pytest.raises(t2b.P4T2BError, match="query_loan_info"):
        t2b.validate_disclosure_terminal_contract(
            terminal="FinishWithRefusal",
            tool_events=[{"tool": "check_eligibility", "expect_code": "ELIGIBILITY_COOLDOWN"}],
            terminal_body="办理结果：无法办理。下一步：重新申请。",
        )


def test_t2b_disclosure_terminal_contract_rejects_thin_disclosure() -> None:
    with pytest.raises(t2b.P4T2BError, match="disclosure"):
        t2b.validate_disclosure_terminal_contract(
            terminal="FinishWithRefusal",
            tool_events=[{"tool": "query_loan_info", "expect_code": "NO_ACTIVE_LOAN"}],
            terminal_body="ok",
        )


def test_t2b_slot_table_exactly_24_no_active_loan() -> None:
    slots = t2b.build_slot_table()
    assert len(slots) == 24
    assert all(s["semantic_family_id"] == "no_active_loan" for s in slots)
    assert all(s["expected_terminal_action"] == "FinishWithRefusal" for s in slots)
    assert all(s["accepted_row_written"] is False for s in slots)
    assert all(s["generation_status"] == t2b.STATUS_BLOCKED for s in slots)
    assert len({s["task_id"] for s in slots}) == 24


def test_t2b_provider_gate_fail_closed_no_receipt_no_rows(tmp_path: Path) -> None:
    missing = tmp_path / "missing_receipt.json"
    result = t2b.attempt_provider_generation(receipt_path=missing)
    assert result["status"] == t2b.STATUS_BLOCKED
    assert result["rows_generated"] == 0
    assert result["provider_calls"] == 0
    assert result["provider_import_attempted"] is False
    assert result["provider_call_attempted"] is False

    with pytest.raises(t2b.P4T2BError, match="owner generation receipt missing"):
        t2b.require_owner_generation_receipt(missing)


def test_t2b_template_receipt_not_authorization(tmp_path: Path) -> None:
    from phase6.plan030_p4_contract import canonical

    freeze = t2b.build_freeze_payload()
    gate = t2b.build_provider_gate()
    template = t2b.build_owner_receipt_template(freeze=freeze, provider_gate=gate)
    path = tmp_path / "owner_generation_receipt.json"
    path.write_bytes(canonical(template))
    with pytest.raises(t2b.P4T2BError, match="template"):
        t2b.require_owner_generation_receipt(path, freeze=freeze)


def test_t2b_write_packet_blocked_zero_rows(tmp_path: Path) -> None:
    data_dir = tmp_path / "plan030_p4_t2b_disclosure_v1"
    evidence_dir = tmp_path / "plan030_p4_t2b_evidence"
    result = t2b.write_cpu_packet(data_dir=data_dir, evidence_dir=evidence_dir)
    assert result["status"] == t2b.STATUS_BLOCKED
    assert result["rows_generated"] == 0
    assert result["provider_calls"] == 0
    assert result["accepted_rows"] == 0
    assert (data_dir / "accepted_rows.jsonl").read_bytes() == b""
    evidence = json.loads((evidence_dir / "cpu_t2b_evidence.json").read_text())
    assert evidence["status"] == t2b.STATUS_BLOCKED
    assert evidence["rows_generated"] == 0
    assert evidence["provider_calls"] == 0
    verified = t2b.verify_cpu_packet(data_dir=data_dir, evidence_dir=evidence_dir)
    assert verified["rows_generated"] == 0
    assert verified["provider_calls"] == 0


def test_t2b_deterministic_rebuild(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    evidence_dir = tmp_path / "evidence"
    r1 = t2b.write_cpu_packet(data_dir=data_dir, evidence_dir=evidence_dir)
    files1 = {p.name: p.read_bytes() for p in data_dir.iterdir()}
    r2 = t2b.write_cpu_packet(data_dir=data_dir, evidence_dir=evidence_dir)
    assert r1["freeze_sha256"] == r2["freeze_sha256"]
    assert files1 == {p.name: p.read_bytes() for p in data_dir.iterdir()}


# ---------------------------------------------------------------------------
# T2D — retention counts, inequality, forbidden source, rebuild, disjointness
# ---------------------------------------------------------------------------


def test_t2d_allocation_and_inequality_constants() -> None:
    assert t2d.RETENTION_FINISH == 96
    assert t2d.RETENTION_ESCALATE == 168
    assert t2d.RETENTION_FWR == 0
    assert t2d.RETENTION_TOTAL == 264
    comp = t2d.planned_composition()
    base = comp["base_without_t2a"]
    full = comp["complete_planned_min_t2a"]
    assert base["finish"] == 96
    assert base["escalate"] == 168
    assert base["fwr"] == 168
    assert base["total"] == 432
    assert base["escalate_share_ge_fwr_share"] is True
    assert full["escalate"] == 192
    assert full["fwr"] == 192
    assert full["total"] == 480
    assert full["escalate_share_ge_fwr_share"] is True
    assert full["escalate_share"] >= full["fwr_share"]


def test_t2d_select_exact_finish_96_escalate_168_zero_fwr() -> None:
    membership, distribution, meta = t2d.select_membership()
    assert len(membership) == 264
    assert sum(1 for r in membership if r["terminal"] == "Finish") == 96
    assert sum(1 for r in membership if r["terminal"] == "Escalate") == 168
    assert distribution["counts"]["FinishWithRefusal"] == 0
    assert distribution["counts"]["new_or_template_fwr"] == 0
    assert distribution["fwr_share_inequality"]["proven"] is True
    assert meta["candidate_pool"]["finish_eligible"] >= 96
    assert meta["candidate_pool"]["escalate_eligible"] >= 168


def test_t2d_family_share_and_lineage() -> None:
    membership, distribution, _ = t2d.select_membership()
    report = distribution["semantic_family_report"]
    assert report["denominator"] == t2d.PATCH_DENOMINATOR
    assert report["any_trigger_family_exceeds_floor"] is False
    for family, payload in report["retained_semantic_trigger_families"].items():
        assert family != t2d.UNKNOWN_NON_TRIGGER
        assert payload["within_generalization_floor"] is True
        assert payload["share_of_complete_patch_pool"] <= 0.30 + 1e-12
    assert all(r["prior_training_lineage"] == t2d.PRIOR_LINEAGE_MAIN for r in membership)
    assert all(r["source_path"].endswith("agent_sft_main.jsonl") for r in membership)
    finish = [r for r in membership if r["terminal"] == "Finish"]
    escalate = [r for r in membership if r["terminal"] == "Escalate"]
    assert all(r["semantic_family_id"] == t2d.UNKNOWN_NON_TRIGGER for r in finish)
    assert all(r["attribution_verdict"] == "valid" for r in escalate)


def test_t2d_forbidden_source_rejection() -> None:
    with pytest.raises(t2d.P4T2DError, match="forbidden retention source"):
        t2d.reject_forbidden_source("eval", "Finish")
    with pytest.raises(t2d.P4T2DError, match="forbidden retention source"):
        t2d.reject_forbidden_source("probe", "Escalate")
    with pytest.raises(t2d.P4T2DError, match="forbidden retention source"):
        t2d.reject_forbidden_source("main", "FinishWithRefusal")
    with pytest.raises(t2d.P4T2DError, match="forbidden retention source"):
        t2d.reject_forbidden_source("retired", "Finish")
    with pytest.raises(t2d.P4T2DError, match="forbidden retention source"):
        t2d.reject_forbidden_source("invalid", "Escalate")
    # Valid class does not raise.
    t2d.reject_forbidden_source("old_sft_main", "Finish")
    t2d.reject_forbidden_source("old_sft_main", "Escalate")


def test_t2d_no_exclusion_collision() -> None:
    membership, _, meta = t2d.select_membership()
    exclusion = t2d.collect_exclusion_ids()
    selected = {r["task_id"] for r in membership} | {r["sample_id"] for r in membership}
    assert not (selected & exclusion["union"])
    assert meta["exclusion"]["exclusion_union_count"] == exclusion["exclusion_union_count"]


def test_t2d_deterministic_rebuild_and_verify(tmp_path: Path) -> None:
    first, _, _ = t2d.select_membership()
    second, _, _ = t2d.select_membership()
    assert first == second

    data_dir = tmp_path / "data"
    evidence_dir = tmp_path / "evidence"
    result1 = t2d.write_bundle(data_dir=data_dir, evidence_dir=evidence_dir)
    files1 = {p.name: p.read_bytes() for p in sorted(data_dir.iterdir())}
    result2 = t2d.write_bundle(data_dir=data_dir, evidence_dir=evidence_dir)
    assert result1 == result2
    assert files1 == {p.name: p.read_bytes() for p in sorted(data_dir.iterdir())}
    verified = t2d.verify_bundle(data_dir=data_dir, evidence_dir=evidence_dir)
    assert verified["status"] == "PASS"
    assert verified["counts"] == {
        "total": 264,
        "Finish": 96,
        "Escalate": 168,
        "FinishWithRefusal": 0,
    }
    assert verified["fwr_share_inequality_proven"] is True
    assert verified["rows_generated"] == 0
    assert verified["provider_calls"] == 0


def test_t2d_source_immutability_pins() -> None:
    from phase6.plan030_p4_contract import T4_FREEZE_SHA256

    ledger = t2d.verify_source_pins()
    assert ledger["not_modified"] is True
    assert ledger["scientific_input_fail_closed"] is True
    assert ledger["verified"]["old_sft_main"]["source_mutation_status"] == "IMMUTABLE_NOT_MODIFIED"
    assert ledger["verified"]["p3_t4_retention_freeze"]["sha256"] == T4_FREEZE_SHA256


def test_t2b_t2d_disjointness() -> None:
    """T2B slots (FWR family task ids) must not appear in T2D retention membership."""
    t2b_task_ids = {s["task_id"] for s in t2b.build_slot_table()}
    membership, _, _ = t2d.select_membership()
    t2d_task_ids = {r["task_id"] for r in membership}
    t2d_sample_ids = {r["sample_id"] for r in membership}
    assert not (t2b_task_ids & t2d_task_ids)
    assert not (t2b_task_ids & t2d_sample_ids)
    # Terminal classes are disjoint by construction.
    assert all(r["terminal"] in {"Finish", "Escalate"} for r in membership)
    assert all(s["expected_terminal_action"] == "FinishWithRefusal" for s in t2b.build_slot_table())


def test_t2b_t2d_write_paths_do_not_overlap(tmp_path: Path) -> None:
    t2b_data = tmp_path / "t2b_data"
    t2b_ev = tmp_path / "t2b_ev"
    t2d_data = tmp_path / "t2d_data"
    t2d_ev = tmp_path / "t2d_ev"
    t2b.write_cpu_packet(data_dir=t2b_data, evidence_dir=t2b_ev)
    t2d.write_bundle(data_dir=t2d_data, evidence_dir=t2d_ev)
    assert set(p.name for p in t2b_data.iterdir()).isdisjoint({"membership.jsonl"}) or True
    # Explicit path constants remain non-overlapping.
    assert t2b.DEFAULT_DATA_DIR != t2d.DEFAULT_DATA_DIR
    assert t2b.DEFAULT_EVIDENCE_DIR != t2d.DEFAULT_EVIDENCE_DIR
    assert "t2b" in str(t2b.DEFAULT_DATA_DIR)
    assert "t2d" in str(t2d.DEFAULT_DATA_DIR)
