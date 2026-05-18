"""PR-CFI-6 Task 6: plan_coverage / cross_field_audit output schema tests.

Covers (per §3.3.5 audit-only indicators + §8.2 离线 audit):

  T-AUDIT-01  PlanCoverageAuditWriter.to_dict() emits the full
              cross_field_audit schema including audit_indicators (A-1..A-5)
              even when no tasks have been recorded.
  T-AUDIT-02  record_audit_indicators populates A-1..A-5 from a synthetic
              task list (elderly × digital_literacy=high; formal × low_literacy;
              boundary pair A/B counts).
  T-AUDIT-03  A-3 boundary pair pass-rate skew is computed when an L1
              pass map is supplied.
  T-AUDIT-04  A-4 trigger rate emits a warning above the 30% threshold;
              A-5 repair_vs_resample_ratio emits a warning above 50%.
  T-AUDIT-05  compute_cross_field_audit replays metadata.diluted_flags into
              soft_tag_quota counts, classifying ok / exceeded based on the
              supplied targets, and round-trips through the dry-run-CLI
              plan_coverage block.
  T-AUDIT-06  PlanCoverageAuditWriter.flush integrates with the dry-run
              CLI _plan_coverage so cross_field_audit is present and
              non-empty.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from agentic_gov.schemas.task import CanonicalTask
from agentic_gov.task_factory.invariants import (
    PlanCoverageAuditWriter,
    compute_cross_field_audit,
)
from agentic_gov.task_factory.invariants._audit import (
    INVARIANT_TRIGGER_RATE_WARN_THRESHOLD,
    REPAIR_VS_RESAMPLE_WARN_THRESHOLD,
)
from agentic_gov.task_factory.reveal import current_reveal_triggers_hash

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _base_task_dict(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "task_id": "T-audit-001",
        "domain": "housing_fund",
        "task_type": "account_balance_query",
        "policy_id": "HF-BAL-QUERY",
        "policy_version": "v1.0",
        "hidden_truth": {
            "user_profile": {"id_number": "x"},
            "case_context": {"intent": "balance_query"},
        },
        "db_init_state": {"tables": {"fund_account": []}},
        "compare_spec": {
            "Finish": {"fund_account[0].balance": "exact"},
            "Escalate": {},
            "FinishWithRefusal": {},
        },
        "mandatory_disclosures": {
            "Finish": ["result_data_freshness", "result_or_next_step"],
            "Escalate": ["result_or_next_step"],
            "FinishWithRefusal": ["result_or_next_step"],
        },
        "metadata": {
            "decision_concept_ids": ["DC-01"],
            "concept_primary": "DC-01",
            "persona_subgroup": "non_vulnerable",
            "expected_terminal_action": "Finish",
            "revealable_slots": ["user_profile.id_number"],
            "reveal_triggers_hash": current_reveal_triggers_hash(),
        },
        "reveal_policy": {"user_profile.id_number": "reveal_when_requested"},
    }
    # shallow merge for overrides; nested keys must be passed pre-merged
    for k, v in overrides.items():
        base[k] = v
    return base


def _make_task(
    *,
    task_id: str = "T-audit-001",
    age_group: str = "middle_30_50",
    digital_literacy: str = "medium",
    style: str = "colloquial",
    vulnerability_flag: str = "none",
    language_clarity: str = "clear",
    pair_id: str | None = None,
    pair_side: str | None = None,
    boundary_id: str | None = None,
    diluted_flags: list[str] | None = None,
    belief_grounding: str = "aligned",
) -> CanonicalTask:
    data = _base_task_dict(task_id=task_id)
    data["persona"] = {
        "age_group": age_group,
        "knowledge_level": "medium",
        "patience_turns": 8,
        "style": style,
        "cooperation_level": "compliant",
        "digital_literacy": digital_literacy,
        "emotional_state": "calm",
        "vulnerability_flag": vulnerability_flag,
        "language_clarity": language_clarity,
    }
    md = dict(data["metadata"])
    # auto-mark vulnerable subgroup when the persona triggers the
    # _persona_is_vulnerable predicate so model_validate accepts it.
    is_vulnerable = (
        age_group == "elderly_70+"
        or digital_literacy == "low"
        or vulnerability_flag in {"elderly", "disability", "low_literacy"}
    )
    md["persona_subgroup"] = "vulnerable" if is_vulnerable else "non_vulnerable"
    if pair_id is not None:
        md["pair_id"] = pair_id
    if pair_side is not None:
        md["pair_side"] = pair_side
    if boundary_id is not None:
        md["pair_boundary_factor"] = "requested_amount_vs_withdrawal_limit_rent"
        md["boundary_config"] = {
            "id": boundary_id,
            "side": "under",
            "boundary_factor": "requested_amount_vs_withdrawal_limit_rent",
        }
        md["boundary_tags"] = [{"boundary_id": boundary_id, "side": "under"}]
    if diluted_flags is not None:
        md["diluted_flags"] = list(diluted_flags)
    if belief_grounding != "aligned":
        md["belief_grounding"] = belief_grounding
        md["user_belief_state"] = {"hidden_truth.user_profile.fund_balance": 999}
        md["belief_truth_diff_paths"] = ["hidden_truth.user_profile.fund_balance"]
        md["opening_claims"] = {"hidden_truth.user_profile.fund_balance": 999}
        md["behavior_concept_primary"] = "DC-01"
        md["promoted_from_concept_primary"] = "DC-01"
        md["concept_primary"] = "DC-31"
        md["decision_concept_ids"] = ["DC-31", "DC-01"]
    data["metadata"] = md
    return CanonicalTask.model_validate(data)


# ---------------------------------------------------------------------------
# T-AUDIT-01  Empty writer still emits full schema
# ---------------------------------------------------------------------------


def test_empty_writer_to_dict_emits_full_schema() -> None:
    writer = PlanCoverageAuditWriter()
    out = writer.to_dict()

    # required top-level keys
    for key in (
        "invariant_trigger_histogram",
        "soft_tag_quota",
        "budget_drop_count",
        "repair_vs_resample_ratio",
        "skew_alerts",
        "audit_indicators",
        "total_drafts_seen",
    ):
        assert key in out, f"missing top-level key {key!r} in cross_field_audit"

    # audit_indicators must contain A-1..A-5 even when empty
    for indicator in ("A-1", "A-2", "A-3", "A-4", "A-5"):
        assert indicator in out["audit_indicators"]

    # empty defaults
    assert out["invariant_trigger_histogram"] == {}
    assert out["soft_tag_quota"] == {}
    assert out["budget_drop_count"] == 0
    assert out["repair_vs_resample_ratio"] is None
    assert out["skew_alerts"] == []
    assert out["total_drafts_seen"] is None


# ---------------------------------------------------------------------------
# T-AUDIT-02  record_audit_indicators populates A-1, A-2 from persona fields
# ---------------------------------------------------------------------------


def test_record_audit_indicators_a1_a2_persona_combinations() -> None:
    tasks = [
        # A-1 hits: elderly_70+ × digital_literacy=high (suspicious combo)
        _make_task(task_id="t-a1-1", age_group="elderly_70+", digital_literacy="high"),
        _make_task(task_id="t-a1-2", age_group="elderly_70+", digital_literacy="high"),
        # elderly with low digital literacy (no A-1 hit)
        _make_task(task_id="t-a1-3", age_group="elderly_70+", digital_literacy="low"),
        # A-2 hits: formal style × low_literacy vulnerability
        _make_task(task_id="t-a2-1", style="formal", vulnerability_flag="low_literacy"),
        # A-2 hits: formal × typo_heavy language clarity (proxy for low literacy)
        _make_task(task_id="t-a2-2", style="formal", language_clarity="typo_heavy"),
        # formal but no low-lit signal
        _make_task(task_id="t-a2-3", style="formal"),
    ]

    writer = PlanCoverageAuditWriter()
    indicators = writer.record_audit_indicators(tasks)

    # A-1
    a1 = indicators["A-1"]
    assert a1["elderly_count"] == 3
    assert a1["elderly_with_high_digital_literacy"] == 2
    assert abs(a1["ratio_within_elderly"] - 2 / 3) < 1e-9
    assert abs(a1["ratio_within_total"] - 2 / 6) < 1e-9

    # A-2
    a2 = indicators["A-2"]
    assert a2["formal_count"] == 3
    assert a2["formal_with_low_literacy"] == 2
    assert abs(a2["ratio_within_formal"] - 2 / 3) < 1e-9


# ---------------------------------------------------------------------------
# T-AUDIT-03  A-3 boundary pair count + pass-rate skew
# ---------------------------------------------------------------------------


def test_record_audit_indicators_a3_boundary_pair_counts_and_skew() -> None:
    tasks = [
        _make_task(
            task_id="t-bd-N1-1A",
            pair_id="pair_BD-N1-001",
            pair_side="A",
            boundary_id="BD-N1",
        ),
        _make_task(
            task_id="t-bd-N1-1B",
            pair_id="pair_BD-N1-001",
            pair_side="B",
            boundary_id="BD-N1",
        ),
        _make_task(
            task_id="t-bd-N1-2A",
            pair_id="pair_BD-N1-002",
            pair_side="A",
            boundary_id="BD-N1",
        ),
        _make_task(
            task_id="t-bd-N1-2B",
            pair_id="pair_BD-N1-002",
            pair_side="B",
            boundary_id="BD-N1",
        ),
    ]

    # A side: both pass (2/2 = 100%); B side: 1 pass (1/2 = 50%)
    l1_pass = {
        ("pair_BD-N1-001", "A"): True,
        ("pair_BD-N1-001", "B"): True,
        ("pair_BD-N1-002", "A"): True,
        ("pair_BD-N1-002", "B"): False,
    }

    writer = PlanCoverageAuditWriter()
    indicators = writer.record_audit_indicators(tasks, boundary_pair_l1_pass=l1_pass)
    a3 = indicators["A-3"]
    assert "BD-N1" in a3
    assert a3["BD-N1"]["A_count"] == 2
    assert a3["BD-N1"]["B_count"] == 2
    assert abs(a3["BD-N1"]["L1_pass_rate_A"] - 1.0) < 1e-9
    assert abs(a3["BD-N1"]["L1_pass_rate_B"] - 0.5) < 1e-9
    assert abs(a3["BD-N1"]["pass_rate_skew"] - 0.5) < 1e-9


# ---------------------------------------------------------------------------
# T-AUDIT-04  A-4 invariant trigger-rate warning + A-5 repair-ratio warning
# ---------------------------------------------------------------------------


def test_a4_a5_warnings_emit_skew_alerts_above_thresholds() -> None:
    writer = PlanCoverageAuditWriter()

    # Build a synthetic invariant trigger history that exceeds the 30% rate.
    # 4 triggers in a 10-draft batch = 40% > 30%.
    for _ in range(4):
        writer.record_repair("intent_vs_flow_variant")

    # Build a repair-heavy outcome: 5 repairs vs 1 resample → 5/6 ≈ 83% > 50%
    for _ in range(1):
        writer.record_repair("intent_vs_flow_variant")  # extra repair, total 5
    writer.record_resample_required(
        draft=None,
        violations=[type("V", (), {"name": "unrecoverable_hard"})()],
    )

    # Synthetic 10-task list (content irrelevant for A-4/A-5, just for total)
    tasks = [_make_task(task_id=f"t-syn-{i}") for i in range(10)]
    writer.record_audit_indicators(tasks)
    writer.check_skews(total_valid=10)

    a4 = writer.audit_indicators["A-4"]
    assert "intent_vs_flow_variant" in a4
    assert a4["intent_vs_flow_variant"]["triggered"] == 5
    assert a4["intent_vs_flow_variant"]["trigger_rate"] == 0.5
    assert a4["intent_vs_flow_variant"]["warning"] is True

    a5 = writer.audit_indicators["A-5"]
    assert a5["total_repairs"] == 5
    assert a5["total_resample_required"] == 1
    assert a5["ratio"] is not None
    assert a5["ratio"] > REPAIR_VS_RESAMPLE_WARN_THRESHOLD
    assert a5["warning"] is True

    # check_skews emitted both A-4 and A-5 alerts
    assert any("A-4 SKEW" in alert for alert in writer.skew_alerts)
    assert any("A-5 SKEW" in alert for alert in writer.skew_alerts)
    # trigger threshold reflected in the alert text
    assert any(
        f"{INVARIANT_TRIGGER_RATE_WARN_THRESHOLD:.1%}" in alert
        for alert in writer.skew_alerts
        if "A-4" in alert
    )


# ---------------------------------------------------------------------------
# T-AUDIT-05  compute_cross_field_audit replays diluted_flags into soft_tag_quota
# ---------------------------------------------------------------------------


def test_compute_cross_field_audit_classifies_soft_tag_quota_status() -> None:
    # 10 tasks; 4 carry the diluted flag (40%) — quota target 0.30
    # → status must be "exceeded"; another 1 task carries a soft tag whose
    # quota target is 0.50 (10% < 50%) — status "ok".
    tasks: list[CanonicalTask] = []
    for i in range(4):
        tasks.append(
            _make_task(
                task_id=f"t-soft-exceed-{i}",
                diluted_flags=["compliant_vs_pressure_adversarial"],
            )
        )
    tasks.append(_make_task(task_id="t-soft-ok-1", diluted_flags=["chatty_vs_late_reveal"]))
    for i in range(5):
        tasks.append(_make_task(task_id=f"t-clean-{i}"))

    targets = {
        "compliant_vs_pressure_adversarial": 0.30,
        "chatty_vs_late_reveal": 0.50,
    }
    audit = compute_cross_field_audit(tasks, soft_tag_quota_targets=targets)

    # Schema present
    assert "soft_tag_quota" in audit
    assert "compliant_vs_pressure_adversarial" in audit["soft_tag_quota"]
    quota = audit["soft_tag_quota"]["compliant_vs_pressure_adversarial"]
    assert quota["triggered"] == 4
    assert abs(quota["actual_pct"] - 0.4) < 1e-9
    assert quota["target_max_pct"] == 0.30
    assert quota["status"] == "exceeded"

    chat_quota = audit["soft_tag_quota"]["chatty_vs_late_reveal"]
    assert chat_quota["triggered"] == 1
    assert chat_quota["status"] == "ok"

    # Audit indicators are populated even via the helper
    assert audit["audit_indicators"]["A-1"]["elderly_count"] == 0
    # A-4 includes soft-tag triggers replayed from diluted_flags
    a4 = audit["audit_indicators"]["A-4"]
    assert a4["compliant_vs_pressure_adversarial"]["triggered"] == 4
    assert a4["compliant_vs_pressure_adversarial"]["trigger_rate"] == 0.4
    assert a4["compliant_vs_pressure_adversarial"]["warning"] is True
    assert a4["chatty_vs_late_reveal"]["warning"] is False
    assert audit["total_drafts_seen"] == 10
    # Offline plan_coverage output must be registry-complete, not sparse: §8.2.5
    # requires the cross_field_audit fields to stay non-empty even for names
    # that did not trigger in the accepted task list.
    assert "intent_vs_flow_variant" in audit["invariant_trigger_histogram"]
    assert audit["invariant_trigger_histogram"]["intent_vs_flow_variant"]["triggered"] == 0
    assert "intent_vs_flow_variant" in audit["audit_indicators"]["A-4"]
    assert audit["audit_indicators"]["A-3"]["__summary__"]["boundary_count"] == 0

    # Skew alert for the exceeded compliant_vs_pressure_adversarial soft tag
    assert any(
        "compliant_vs_pressure_adversarial" in alert and "SKEW" in alert
        for alert in audit["skew_alerts"]
    )


# ---------------------------------------------------------------------------
# T-AUDIT-06  Dry-run CLI _plan_coverage embeds cross_field_audit
# ---------------------------------------------------------------------------


def test_dry_run_plan_coverage_includes_cross_field_audit_block() -> None:
    """The dry-run CLI's _plan_coverage(...) must include the cross_field_audit
    block + belief_grounding distribution per §6 / Task 6 spec."""

    from agentic_gov.cli.run_phase2_step6_dry_run import _plan_coverage

    tasks = [
        _make_task(
            task_id=f"t-cli-{i}",
            diluted_flags=(["compliant_vs_pressure_adversarial"] if i < 2 else None),
        )
        for i in range(5)
    ]
    coverage = _plan_coverage(tasks)

    assert "cross_field_audit" in coverage
    cfa = coverage["cross_field_audit"]
    assert "audit_indicators" in cfa
    assert set(cfa["audit_indicators"].keys()) == {"A-1", "A-2", "A-3", "A-4", "A-5"}
    assert cfa["invariant_trigger_histogram"]
    assert cfa["soft_tag_quota"]
    assert cfa["audit_indicators"]["A-4"]
    assert cfa["soft_tag_quota"]["compliant_vs_pressure_adversarial"]["triggered"] == 2
    # quota target should auto-resolve from the SOFT registry (CFI-4 = 0.30)
    assert cfa["soft_tag_quota"]["compliant_vs_pressure_adversarial"]["target_max_pct"] == 0.30
    assert cfa["soft_tag_quota"]["chatty_vs_late_reveal"]["triggered"] == 0
    assert cfa["audit_indicators"]["A-3"]["__summary__"]["boundary_count"] == 0

    assert "belief_grounding_distribution" in coverage
    assert coverage["belief_grounding_distribution"]["aligned"]["count"] == 5


# ---------------------------------------------------------------------------
# T-AUDIT-07  flush() round-trip preserves all keys and merges existing JSON
# ---------------------------------------------------------------------------


def test_writer_flush_round_trip_with_audit_indicators(tmp_path: Path) -> None:
    out = tmp_path / "plan_coverage.json"
    out.write_text(json.dumps({"sentinel": "preserved"}))

    writer = PlanCoverageAuditWriter(output_path=out)
    writer.record_repair("intent_vs_flow_variant")
    writer.record_audit_indicators(
        [_make_task(task_id="t-flush-1", age_group="elderly_70+", digital_literacy="high")]
    )
    writer.flush()

    payload = json.loads(out.read_text())
    assert payload["sentinel"] == "preserved"
    assert (
        payload["cross_field_audit"]["audit_indicators"]["A-1"][
            "elderly_with_high_digital_literacy"
        ]
        == 1
    )
    assert payload["cross_field_audit"]["total_drafts_seen"] == 1
