"""CPU-only regression tests for Plan 030 P3 retention freeze (P3-T4)."""

from __future__ import annotations

import json
from pathlib import Path

import phase6.plan030_p3_contract as contract
import phase6.plan030_p3_retention as retention
import pytest


def test_allocation_constants_match_d_p3_3() -> None:
    assert retention.RETENTION_FINISH == 96
    assert retention.RETENTION_ESCALATE == 48
    assert retention.RETENTION_FWR == 0
    assert retention.RETENTION_FINISH + retention.RETENTION_ESCALATE == retention.RETENTION_TOTAL
    assert retention.RETENTION_TOTAL == contract.RETENTION_TOTAL
    assert retention.PATCH_DENOMINATOR == 288
    assert retention.MAX_FAMILY_SHARE == 0.30


def test_source_pins_match_t2_inventory_and_t3b_attribution() -> None:
    ledger = retention.verify_source_pins()
    assert ledger["not_modified"] is True
    assert ledger["verified"]["old_sft_main"]["sha256"] == contract.OLD_SFT_MAIN_SHA256
    assert (
        ledger["verified"]["old_sft_adversarial"]["sha256"] == contract.OLD_SFT_ADVERSARIAL_SHA256
    )
    assert ledger["verified"]["range80"]["sha256"] == contract.RANGE80_MANIFEST_SHA256
    assert ledger["verified"]["p2_branch_b_closure"]["sha256"] == contract.P2_CLOSURE_SHA256
    t3b = ledger["verified"]["t3b_family_attribution"]
    assert t3b["sha256"] == retention.T3B_FAMILY_RECONCILIATION_SHA256
    assert t3b["ruleset_version"] == retention.ATTRIBUTION_RULESET_VERSION
    assert contract.file_sha256(contract.OLD_SFT_MAIN_PATH) == contract.OLD_SFT_MAIN_SHA256
    assert (
        contract.file_sha256(retention.T3B_FAMILY_RECONCILIATION_PATH)
        == retention.T3B_FAMILY_RECONCILIATION_SHA256
    )


def test_select_membership_exact_96_48_zero_fwr() -> None:
    membership, distribution, meta = retention.select_membership()
    assert len(membership) == 144
    terminals = {row["terminal"] for row in membership}
    assert terminals == {"Finish", "Escalate"}
    assert sum(1 for row in membership if row["terminal"] == "Finish") == 96
    assert sum(1 for row in membership if row["terminal"] == "Escalate") == 48
    assert distribution["counts"]["FinishWithRefusal"] == 0
    assert distribution["counts"]["new_or_template_fwr"] == 0
    assert meta["candidate_pool"]["finish_eligible"] >= 96
    assert meta["candidate_pool"]["escalate_eligible"] >= 48


def test_escalate_uses_t3b_attribution_finish_remains_unknown() -> None:
    membership, distribution, _meta = retention.select_membership()
    finish = [row for row in membership if row["terminal"] == "Finish"]
    escalate = [row for row in membership if row["terminal"] == "Escalate"]
    assert len(finish) == 96
    assert len(escalate) == 48
    assert all(row["semantic_family_id"] == retention.UNKNOWN_NON_TRIGGER for row in finish)
    assert all(row["semantic_family_class"] == retention.UNKNOWN_NON_TRIGGER for row in finish)
    for row in escalate:
        assert row["semantic_family_id"] != retention.UNKNOWN_NON_TRIGGER
        assert row["semantic_family_id"] not in retention.FORBIDDEN_RETENTION_TRIGGER_FAMILIES
        assert row["semantic_family_class"] == "SEMANTIC_TRIGGER"
        assert row["attribution_verdict"] == "valid"
        assert row["attribution_ruleset_version"] == retention.ATTRIBUTION_RULESET_VERSION
        assert row["attribution_source"] == retention.ATTRIBUTION_SOURCE
        assert isinstance(row["attribution_reason"], str) and row["attribution_reason"]
        assert isinstance(row["attribution_evidence_channels_hit"], list)
        assert row["attribution_evidence_channels_hit"]

    report = distribution["semantic_family_report"]
    assert report["unknown_non_trigger"]["finish_rows"] == 96
    assert report["unknown_non_trigger"]["escalate_rows"] == 0
    assert report["unknown_non_trigger"]["retention_rows"] == 96
    assert report["unknown_non_trigger"]["counted_against_semantic_trigger_floor"] is False
    assert report["retained_trigger_family_count"] >= 1
    assert report["escalate_semantic_family_counts"]
    assert sum(report["escalate_semantic_family_counts"].values()) == 48
    for family, payload in report["retained_semantic_trigger_families"].items():
        assert family != retention.UNKNOWN_NON_TRIGGER
        assert payload["within_generalization_floor"] is True
        assert payload["share_of_complete_patch_pool"] <= 0.30 + 1e-12
        assert payload["retention_rows"] == report["escalate_semantic_family_counts"][family]
    assert report["any_trigger_family_exceeds_floor"] is False
    assert report["attribution_ruleset_version"] == retention.ATTRIBUTION_RULESET_VERSION


def test_no_exclusion_collision_and_provenance_fields() -> None:
    membership, _distribution, meta = retention.select_membership()
    exclusion = retention.collect_exclusion_ids()
    selected = {row["task_id"] for row in membership} | {row["sample_id"] for row in membership}
    assert not (selected & exclusion["union"])
    main_rel = retention._relative(contract.OLD_SFT_MAIN_PATH)
    for row in membership:
        assert row["governed_role"] == "retention"
        assert row["source_path"] == main_rel
        assert isinstance(row["source_row_number"], int) and row["source_row_number"] >= 1
        assert len(row["source_row_hash"]) == 64
        assert row["prior_training_lineage"] == retention.PRIOR_LINEAGE_MAIN
        assert row["selection_seed"] == retention.SELECTION_SEED
    assert meta["exclusion"]["exclusion_union_count"] == exclusion["exclusion_union_count"]


def test_deterministic_membership_order_and_rebuild(tmp_path: Path) -> None:
    first, _, _ = retention.select_membership()
    second, _, _ = retention.select_membership()
    assert [row["retention_id"] for row in first] == [row["retention_id"] for row in second]
    assert [row["sample_id"] for row in first] == [row["sample_id"] for row in second]
    assert [row["semantic_family_id"] for row in first] == [
        row["semantic_family_id"] for row in second
    ]
    assert first == second

    data_dir = tmp_path / "data"
    evidence_dir = tmp_path / "evidence"
    result1 = retention.write_bundle(data_dir=data_dir, evidence_dir=evidence_dir)
    files1 = {path.name: path.read_bytes() for path in sorted(data_dir.iterdir())}
    evidence1 = {path.name: path.read_bytes() for path in sorted(evidence_dir.iterdir())}
    result2 = retention.write_bundle(data_dir=data_dir, evidence_dir=evidence_dir)
    assert result1 == result2
    assert files1 == {path.name: path.read_bytes() for path in sorted(data_dir.iterdir())}
    assert evidence1 == {path.name: path.read_bytes() for path in sorted(evidence_dir.iterdir())}
    verified = retention.verify_bundle(data_dir=data_dir, evidence_dir=evidence_dir)
    assert verified["status"] == "PASS"
    assert verified["counts"] == {
        "total": 144,
        "Finish": 96,
        "Escalate": 48,
        "FinishWithRefusal": 0,
    }


def test_canonical_t4_paths_exist_after_write(tmp_path: Path) -> None:
    """T5 consumers must use freeze.json + membership.jsonl under retention_v1."""

    data_dir = tmp_path / "plan030_p3_retention_v1"
    evidence_dir = tmp_path / "plan030_p3_retention_evidence"
    retention.write_bundle(data_dir=data_dir, evidence_dir=evidence_dir)
    freeze = data_dir / "freeze.json"
    membership = data_dir / "membership.jsonl"
    assert freeze.is_file()
    assert membership.is_file()
    # No misleading duplicate alias files.
    names = {path.name for path in data_dir.iterdir()}
    assert "freeze.json" in names
    assert "membership.jsonl" in names
    assert not any("alias" in name or "t5" in name.lower() for name in names)


def test_governance_red_lines_verbatim_in_artifacts(tmp_path: Path) -> None:
    payload = retention.build_governance_red_lines()
    retention.validate_governance_red_lines(payload)
    assert tuple(payload["board_markdown_verbatim"]) == contract.BOARD_GOVERNANCE_RED_LINE_MARKDOWN
    data_dir = tmp_path / "data"
    evidence_dir = tmp_path / "evidence"
    retention.write_bundle(data_dir=data_dir, evidence_dir=evidence_dir)
    disk = json.loads((data_dir / "governance_red_lines.json").read_text(encoding="utf-8"))
    assert tuple(disk["board_markdown_verbatim"]) == contract.BOARD_GOVERNANCE_RED_LINE_MARKDOWN
    brief = json.loads(
        (evidence_dir / "worker_brief_governance_red_lines.json").read_text(encoding="utf-8")
    )
    assert (
        tuple(brief["governance_red_lines_verbatim"]) == contract.BOARD_GOVERNANCE_RED_LINE_MARKDOWN
    )
    receipt = json.loads((evidence_dir / "cpu_retention_receipt.json").read_text(encoding="utf-8"))
    assert (
        tuple(receipt["governance_red_lines_verbatim"])
        == contract.BOARD_GOVERNANCE_RED_LINE_MARKDOWN
    )


def test_validate_membership_rejects_fwr_and_count_drift() -> None:
    membership, _, _ = retention.select_membership()
    bad = list(membership)
    bad[0] = dict(bad[0])
    bad[0]["terminal"] = "FinishWithRefusal"
    with pytest.raises(retention.P3RetentionError, match=r"Finish count|FWR|Escalate"):
        retention.validate_membership(bad)
    short = membership[:10]
    with pytest.raises(retention.P3RetentionError, match="membership must be"):
        retention.validate_membership(short)


def test_validate_membership_rejects_unknown_escalate_family() -> None:
    membership, _, _ = retention.select_membership()
    bad = [dict(row) for row in membership]
    for row in bad:
        if row["terminal"] == "Escalate":
            row["semantic_family_id"] = retention.UNKNOWN_NON_TRIGGER
            row["semantic_family_class"] = retention.UNKNOWN_NON_TRIGGER
            break
    with pytest.raises(retention.P3RetentionError, match=r"Escalate family|UNKNOWN"):
        retention.validate_membership(bad)


def test_stratified_select_is_deterministic() -> None:
    exclusion = retention.collect_exclusion_ids()
    candidates = retention.load_main_candidates(exclusion["union"])
    a = retention.stratified_select(candidates, terminal="Finish", count=96)
    b = retention.stratified_select(candidates, terminal="Finish", count=96)
    assert [row["sample_id"] for row in a] == [row["sample_id"] for row in b]
    assert len({row["task_type"] for row in a}) >= 2
    esc = retention.stratified_select(candidates, terminal="Escalate", count=48)
    assert all(row["semantic_family_id"] != retention.UNKNOWN_NON_TRIGGER for row in esc)
