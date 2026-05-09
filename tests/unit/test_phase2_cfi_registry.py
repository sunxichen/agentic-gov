"""PR-CFI-2: Tests for the cross-field invariants registry skeleton.

Covers _base.py / _audit.py / __init__.py main loop paths:

1.  Registry structure — register(), get_invariants(), duplicate-name guard.
2.  ApplyResult factories (ok / repaired / promoted / resample_required / dropped).
3.  Main loop: no violations → ApplyStatus.OK.
4.  Main loop: HARD with repair → ApplyStatus.REPAIRED; re-check passes.
5.  Main loop: HARD repair fail → promote → ApplyStatus.PROMOTED.
6.  Main loop: HARD no repair, no promote → ApplyStatus.RESAMPLE_REQUIRED.
7.  Main loop: CONSISTENCY promote → ApplyStatus.PROMOTED.
8.  Main loop: CONSISTENCY no promote callable → ApplyStatus.RESAMPLE_REQUIRED.
9.  Main loop: SOFT tag → ApplyStatus.OK with diluted_flags set.
10. Main loop: SOFT quota_exceeded → ApplyStatus.RESAMPLE_REQUIRED.
11. Main loop: BUDGET violation → ApplyStatus.DROPPED.
12. Main loop: promote_before_repair HARD → promote attempted before repair.
13. Main loop: max_local_repairs exceeded → RESAMPLE_REQUIRED.
14. PlanCoverageAuditWriter: all record methods + to_dict schema.
15. PlanCoverageAuditWriter: repair_vs_resample_ratio calculation.
16. PlanCoverageAuditWriter: flush writes cross_field_audit JSON.
17. PlanCoverageAuditWriter: flush merges into existing JSON.
18. is_pure_main predicate — pair / adversarial / clean cases.
19. BatchInvariantContext: quota_exceeded logic.
20. Invariant constructor: affects_distribution_quota without quota_owner raises.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from agentic_gov.schemas.task import CanonicalTask

# We import from the package __init__ to verify the public surface.
from agentic_gov.task_factory.invariants import (
    INVARIANTS,
    ApplyResult,
    ApplyStatus,
    BatchInvariantContext,
    Invariant,
    PlanCoverageAuditWriter,
    Severity,
    Violation,
    apply_invariants,
    get_invariants,
    is_pure_main,
    register,
)
from agentic_gov.task_factory.invariants._base import _REGISTRY
from agentic_gov.task_factory.reveal import current_reveal_triggers_hash

# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------


def _valid_task_dict() -> dict[str, Any]:
    """Minimal valid CanonicalTask dict for testing."""
    return {
        "task_id": "T-cfi-test-001",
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


def _make_task(**overrides: Any) -> CanonicalTask:
    data = _valid_task_dict()
    data.update(overrides)
    return CanonicalTask.model_validate(data)


def _make_pair_task() -> CanonicalTask:
    """Return a task that is a contrast pair (pair_id set)."""
    data = _valid_task_dict()
    data["task_id"] = "T-pair-001"
    data["metadata"] = dict(data["metadata"])
    data["metadata"]["pair_id"] = "pair_BD-N1-001"
    data["metadata"]["pair_side"] = "A"
    data["metadata"]["pair_boundary_factor"] = "requested_amount_vs_withdrawal_limit_rent"
    data["metadata"]["boundary_config"] = {
        "id": "BD-N1",
        "side": "under",
        "boundary_factor": "requested_amount_vs_withdrawal_limit_rent",
    }
    data["metadata"]["boundary_tags"] = [{"boundary_id": "BD-N1", "side": "under"}]
    return CanonicalTask.model_validate(data)


def _make_adversarial_task() -> CanonicalTask:
    """Adversarial task; kept as account_balance_query to avoid policy_params complexity."""
    data = _valid_task_dict()
    data["task_id"] = "T-adv-001"
    data["metadata"] = dict(data["metadata"])
    data["metadata"]["adversarial_flag"] = "info_extraction"  # applies to DC-01 (balance query)
    return CanonicalTask.model_validate(data)


# ---------------------------------------------------------------------------
# Helper: isolated registry context
# ---------------------------------------------------------------------------

class _IsolatedRegistry:
    """Context manager that saves/restores the global _REGISTRY.

    Allows tests to register dummy invariants without polluting other tests.
    """

    def __enter__(self) -> _IsolatedRegistry:
        self._saved = list(_REGISTRY)
        _REGISTRY.clear()
        return self

    def __exit__(self, *_: Any) -> None:
        _REGISTRY.clear()
        _REGISTRY.extend(self._saved)


# ---------------------------------------------------------------------------
# 1. Registry structure
# ---------------------------------------------------------------------------


def test_register_and_get_invariants_round_trips() -> None:
    """register() adds the invariant; get_invariants() and INVARIANTS reflect it."""
    with _IsolatedRegistry():
        dummy = Invariant(
            name="dummy_pass",
            severity=Severity.SOFT,
            applies_to=lambda _draft: True,
            check=lambda _draft: None,
            affects_distribution_quota=False,
        )
        register(dummy)
        registry = get_invariants()
        assert len(registry) == 1
        assert registry[0].name == "dummy_pass"
        assert INVARIANTS[0].name == "dummy_pass"


def test_register_duplicate_name_raises() -> None:
    with _IsolatedRegistry():
        inv = Invariant(
            name="dup_test",
            severity=Severity.SOFT,
            applies_to=lambda _d: True,
            check=lambda _d: None,
        )
        register(inv)
        with pytest.raises(ValueError, match="already registered"):
            register(inv)


# ---------------------------------------------------------------------------
# 2. ApplyResult factories
# ---------------------------------------------------------------------------


def test_apply_result_ok_factory() -> None:
    draft = _make_task()
    result = ApplyResult.ok(draft, soft_tags=["tag_a"])
    assert result.status == ApplyStatus.OK
    assert result.draft is draft
    assert result.soft_tags == ["tag_a"]
    assert result.violations == []


def test_apply_result_resample_required_has_no_draft() -> None:
    v = Violation(name="x", severity=Severity.HARD, reason="fail")
    result = ApplyResult.resample_required([v])
    assert result.status == ApplyStatus.RESAMPLE_REQUIRED
    assert result.draft is None
    assert len(result.violations) == 1


def test_apply_result_dropped_has_no_draft() -> None:
    v = Violation(name="budget_v", severity=Severity.BUDGET, reason="budget fail")
    result = ApplyResult.dropped([v])
    assert result.status == ApplyStatus.DROPPED
    assert result.draft is None


# ---------------------------------------------------------------------------
# 3. Main loop: no violations → OK
# ---------------------------------------------------------------------------


def test_apply_invariants_no_violations_returns_ok() -> None:
    draft = _make_task()
    rng = random.Random(42)
    with _IsolatedRegistry():
        inv = Invariant(
            name="always_pass",
            severity=Severity.HARD,
            applies_to=lambda _d: True,
            check=lambda _d: None,  # never violated
        )
        register(inv)
        result = apply_invariants(draft, rng)
    assert result.status == ApplyStatus.OK
    assert result.draft is not None


# ---------------------------------------------------------------------------
# 4. Main loop: HARD with repair → REPAIRED; re-check passes
# ---------------------------------------------------------------------------


def test_apply_invariants_hard_repair_succeeds() -> None:
    """HARD violation on first pass; repair makes it pass on second."""
    draft = _make_task()
    rng = random.Random(0)
    call_count = {"n": 0}

    def _check(d: CanonicalTask) -> Violation | None:
        call_count["n"] += 1
        if call_count["n"] == 1:
            return Violation(name="hard_repairable", severity=Severity.HARD, reason="fail once")
        return None

    _repaired_draft = draft.model_copy(deep=True)

    with _IsolatedRegistry():
        inv = Invariant(
            name="hard_repairable",
            severity=Severity.HARD,
            applies_to=lambda _d: True,
            check=_check,
            repair=lambda _d, _rng: _repaired_draft,
        )
        register(inv)
        result = apply_invariants(draft, rng)

    assert result.status == ApplyStatus.REPAIRED
    assert result.draft is _repaired_draft
    assert any(e.action == "repair" for e in result.trace)


# ---------------------------------------------------------------------------
# 5. Main loop: HARD repair fail → promote → PROMOTED
# ---------------------------------------------------------------------------


def test_apply_invariants_hard_repair_fail_then_promote() -> None:
    """Repair raises; promote succeeds → PROMOTED."""
    draft = _make_task()
    rng = random.Random(0)
    promoted_draft = draft.model_copy(deep=True)
    promoted_ids = {id(promoted_draft)}

    def _bad_repair(d: CanonicalTask, _rng: Any) -> CanonicalTask:
        raise RuntimeError("repair exploded")

    def _check(d: CanonicalTask) -> Violation | None:
        if id(d) in promoted_ids:
            return None
        return Violation(
            name="hard_repair_fail_promote", severity=Severity.HARD, reason="always"
        )

    with _IsolatedRegistry():
        inv = Invariant(
            name="hard_repair_fail_promote",
            severity=Severity.HARD,
            applies_to=lambda _d: True,
            check=_check,
            repair=_bad_repair,
            promote=lambda _d, _rng: promoted_draft,
        )
        register(inv)
        result = apply_invariants(draft, rng)

    assert result.status == ApplyStatus.PROMOTED
    assert result.draft is promoted_draft
    assert any(e.action == "promote" for e in result.trace)


# ---------------------------------------------------------------------------
# 5b. promote_before_repair=True: HARD promote before repair
# ---------------------------------------------------------------------------


def test_apply_invariants_promote_before_repair_flag() -> None:
    """promote_before_repair=True: promote is tried before repair.

    After promotion the check must pass (promoted_draft is "fixed"), so
    the loop terminates with PROMOTED rather than looping indefinitely.
    """
    draft = _make_task()
    rng = random.Random(0)
    promoted_draft = draft.model_copy(deep=True)
    repair_called = {"called": False}
    promoted_ids = {id(promoted_draft)}

    def _check(d: CanonicalTask) -> Violation | None:
        # Once the promoted draft is in play, return None (check passes).
        if id(d) in promoted_ids:
            return None
        return Violation(name="pbr_invariant", severity=Severity.HARD, reason="mismatch")

    def _repair(d: CanonicalTask, _rng: Any) -> CanonicalTask:
        repair_called["called"] = True
        return d

    with _IsolatedRegistry():
        inv = Invariant(
            name="pbr_invariant",
            severity=Severity.HARD,
            applies_to=lambda _d: True,
            check=_check,
            repair=_repair,
            promote=lambda _d, _rng: promoted_draft,
            promote_before_repair=True,
        )
        register(inv)
        result = apply_invariants(draft, rng)

    assert result.status == ApplyStatus.PROMOTED
    assert result.draft is promoted_draft
    # repair should NOT have been called because promote succeeded first
    assert not repair_called["called"]


# ---------------------------------------------------------------------------
# 6. Main loop: HARD no repair, no promote → RESAMPLE_REQUIRED
# ---------------------------------------------------------------------------


def test_apply_invariants_hard_no_repair_no_promote_resample() -> None:
    draft = _make_task()
    rng = random.Random(0)
    with _IsolatedRegistry():
        inv = Invariant(
            name="hard_no_fix",
            severity=Severity.HARD,
            applies_to=lambda _d: True,
            check=lambda _d: Violation(
                name="hard_no_fix", severity=Severity.HARD, reason="unrecoverable"
            ),
            repair=None,
            promote=None,
        )
        register(inv)
        result = apply_invariants(draft, rng)
    assert result.status == ApplyStatus.RESAMPLE_REQUIRED
    assert result.draft is None
    assert any(v.name == "hard_no_fix" for v in result.violations)


# ---------------------------------------------------------------------------
# 7. Main loop: CONSISTENCY promote → PROMOTED
# ---------------------------------------------------------------------------


def test_apply_invariants_consistency_promotes() -> None:
    """CONSISTENCY violation → promote → check passes on promoted draft → PROMOTED."""
    draft = _make_task()
    rng = random.Random(0)
    promoted_draft = draft.model_copy(deep=True)
    promoted_ids = {id(promoted_draft)}

    def _check(d: CanonicalTask) -> Violation | None:
        if id(d) in promoted_ids:
            return None  # check passes after promotion
        return Violation(
            name="belief_grounding_consistency",
            severity=Severity.CONSISTENCY,
            reason="silent contradiction",
            suggested_promote_variant="outdated_belief",
        )

    with _IsolatedRegistry():
        inv = Invariant(
            name="belief_grounding_consistency",
            severity=Severity.CONSISTENCY,
            applies_to=lambda _d: True,
            check=_check,
            promote=lambda _d, _rng: promoted_draft,
        )
        register(inv)
        result = apply_invariants(draft, rng)

    assert result.status == ApplyStatus.PROMOTED
    assert result.draft is promoted_draft
    assert any(e.action == "promote" for e in result.trace)


# ---------------------------------------------------------------------------
# 8. Main loop: CONSISTENCY no promote callable → RESAMPLE_REQUIRED
# ---------------------------------------------------------------------------


def test_apply_invariants_consistency_no_promote_resample() -> None:
    draft = _make_task()
    rng = random.Random(0)
    with _IsolatedRegistry():
        inv = Invariant(
            name="consistency_no_promote",
            severity=Severity.CONSISTENCY,
            applies_to=lambda _d: True,
            check=lambda _d: Violation(
                name="consistency_no_promote",
                severity=Severity.CONSISTENCY,
                reason="unresolvable consistency",
            ),
            promote=None,
        )
        register(inv)
        result = apply_invariants(draft, rng)

    assert result.status == ApplyStatus.RESAMPLE_REQUIRED
    assert result.draft is None


# ---------------------------------------------------------------------------
# 9. Main loop: SOFT tag → OK with diluted_flags set
# ---------------------------------------------------------------------------


def test_apply_invariants_soft_tags_draft() -> None:
    draft = _make_task()
    rng = random.Random(0)
    with _IsolatedRegistry():
        inv = Invariant(
            name="chatty_vs_late_reveal",
            severity=Severity.SOFT,
            applies_to=lambda _d: True,
            check=lambda _d: Violation(
                name="chatty_vs_late_reveal",
                severity=Severity.SOFT,
                reason="signal diluted",
            ),
            affects_distribution_quota=False,
        )
        register(inv)
        result = apply_invariants(draft, rng)

    assert result.status == ApplyStatus.OK
    assert result.draft is not None
    assert "chatty_vs_late_reveal" in result.draft.metadata.diluted_flags
    assert "chatty_vs_late_reveal" in result.soft_tags


# ---------------------------------------------------------------------------
# 10. Main loop: SOFT quota_exceeded → RESAMPLE_REQUIRED
# ---------------------------------------------------------------------------


def test_apply_invariants_soft_quota_exceeded_resample() -> None:
    draft = _make_task()
    rng = random.Random(0)
    ctx = BatchInvariantContext(quota_headroom={"adv_cooperation_30pct": 0.0})

    with _IsolatedRegistry():
        inv = Invariant(
            name="compliant_vs_pressure_adversarial",
            severity=Severity.SOFT,
            applies_to=lambda _d: True,
            check=lambda _d: Violation(
                name="compliant_vs_pressure_adversarial",
                severity=Severity.SOFT,
                reason="over quota",
            ),
            affects_distribution_quota=True,
            quota_owner="adv_cooperation_30pct",
            quota_max_pct=0.30,
        )
        register(inv)
        result = apply_invariants(draft, rng, context=ctx)

    assert result.status == ApplyStatus.RESAMPLE_REQUIRED
    assert result.draft is None


# ---------------------------------------------------------------------------
# 11. Main loop: BUDGET violation → DROPPED
# ---------------------------------------------------------------------------


def test_apply_invariants_budget_violation_drops() -> None:
    draft = _make_task()
    rng = random.Random(0)
    with _IsolatedRegistry():
        inv = Invariant(
            name="patience_vs_min_required_turns",
            severity=Severity.BUDGET,
            applies_to=lambda _d: True,
            check=lambda _d: Violation(
                name="patience_vs_min_required_turns",
                severity=Severity.BUDGET,
                reason="patience < min_required",
            ),
        )
        register(inv)
        result = apply_invariants(draft, rng)

    assert result.status == ApplyStatus.DROPPED
    assert result.draft is None


# ---------------------------------------------------------------------------
# 12. promote_before_repair: promote attempted before repair (already in test 5b)
# 13. max_local_repairs exceeded → RESAMPLE_REQUIRED
# ---------------------------------------------------------------------------


def test_apply_invariants_max_local_repairs_exceeded() -> None:
    """Always-failing repair loops until max_local_repairs exceeded."""
    draft = _make_task()
    rng = random.Random(0)
    ctx = BatchInvariantContext(max_local_repairs=2)
    repair_count = {"n": 0}

    def _repair(d: CanonicalTask, _rng: Any) -> CanonicalTask:
        repair_count["n"] += 1
        return d  # repair "succeeds" but check still fails → infinite loop

    with _IsolatedRegistry():
        inv = Invariant(
            name="always_failing",
            severity=Severity.HARD,
            applies_to=lambda _d: True,
            check=lambda _d: Violation(
                name="always_failing", severity=Severity.HARD, reason="persists"
            ),
            repair=_repair,
        )
        register(inv)
        result = apply_invariants(draft, rng, context=ctx)

    assert result.status == ApplyStatus.RESAMPLE_REQUIRED
    # The loop runs max_local_repairs + 1 iterations total; repair is called
    # once per iteration → max_local_repairs + 1 calls.
    assert repair_count["n"] == ctx.max_local_repairs + 1


# ---------------------------------------------------------------------------
# 14. PlanCoverageAuditWriter: all record methods + to_dict schema
# ---------------------------------------------------------------------------


def test_audit_writer_to_dict_structure() -> None:
    writer = PlanCoverageAuditWriter()
    writer.record_repair("inv_a")
    writer.record_promote("inv_b")
    writer.record_soft_tag("inv_c")
    mock_draft = MagicMock()
    writer.record_resample_required(mock_draft, [
        Violation(name="inv_d", severity=Severity.HARD, reason="x")
    ])
    writer.record_budget_drop(mock_draft, [
        Violation(name="inv_e", severity=Severity.BUDGET, reason="y")
    ])
    writer.record_ok(mock_draft, attempt=0, trace=[])

    data = writer.to_dict()

    assert "invariant_trigger_histogram" in data
    assert "soft_tag_quota" in data
    assert "budget_drop_count" in data
    assert "repair_vs_resample_ratio" in data
    assert "skew_alerts" in data
    assert "audit_indicators" in data
    assert set(data["audit_indicators"]) == {"A-1", "A-2", "A-3", "A-4", "A-5"}

    hist = data["invariant_trigger_histogram"]
    assert hist["inv_a"]["repaired"] == 1
    assert hist["inv_b"]["promoted"] == 1
    assert hist["inv_c"]["triggered"] == 1
    assert hist["inv_d"]["dropped"] == 1
    assert hist["inv_d"]["dropped_resample"] == 1
    assert hist["inv_e"]["triggered"] == 1

    assert data["soft_tag_quota"]["inv_c"]["triggered"] == 1
    assert data["soft_tag_quota"]["inv_c"]["actual_pct"] == 1.0
    assert data["soft_tag_quota"]["inv_c"]["target_max_pct"] is None
    assert data["soft_tag_quota"]["inv_c"]["status"] == "unbounded"
    assert data["budget_drop_count"] == 1
    assert writer.total_ok == 1


# ---------------------------------------------------------------------------
# 15. PlanCoverageAuditWriter: repair_vs_resample_ratio
# ---------------------------------------------------------------------------


def test_audit_writer_repair_vs_resample_ratio() -> None:
    writer = PlanCoverageAuditWriter()
    # 2 repairs, 3 resample → ratio = 2/5 = 0.4
    writer.record_repair("x")
    writer.record_repair("x")
    mock_draft = MagicMock()
    for _ in range(3):
        writer.record_resample_required(mock_draft, [
            Violation(name="y", severity=Severity.HARD, reason="r")
        ])
    data = writer.to_dict()
    assert abs(data["repair_vs_resample_ratio"] - 0.4) < 1e-9


def test_audit_writer_ratio_null_when_no_hard_violations() -> None:
    writer = PlanCoverageAuditWriter()
    writer.record_soft_tag("s")
    data = writer.to_dict()
    assert data["repair_vs_resample_ratio"] is None


def test_audit_writer_soft_tag_quota_reports_actual_target_and_status() -> None:
    writer = PlanCoverageAuditWriter(skew_alert_thresholds={"quota_tag": 0.30})
    writer.record_soft_tag("quota_tag", target_max_pct=0.30)
    writer.record_soft_tag("quota_tag", target_max_pct=0.30)
    writer.check_skews(total_valid=10)

    data = writer.to_dict()

    assert data["soft_tag_quota"]["quota_tag"] == {
        "triggered": 2,
        "actual_pct": 0.2,
        "target_max_pct": 0.30,
        "status": "ok",
    }
    assert writer.skew_alerts == []


def test_soft_quota_resample_does_not_record_prior_soft_tags() -> None:
    draft = _make_task()
    rng = random.Random(0)
    writer = PlanCoverageAuditWriter()
    ctx = BatchInvariantContext(quota_headroom={"quota_owner": 0.0})

    with _IsolatedRegistry():
        register(
            Invariant(
                name="soft_before_quota_failure",
                severity=Severity.SOFT,
                applies_to=lambda _d: True,
                check=lambda _d: Violation(
                    name="soft_before_quota_failure",
                    severity=Severity.SOFT,
                    reason="would be accepted if quota passed",
                ),
            )
        )
        register(
            Invariant(
                name="quota_limited_soft",
                severity=Severity.SOFT,
                applies_to=lambda _d: True,
                check=lambda _d: Violation(
                    name="quota_limited_soft",
                    severity=Severity.SOFT,
                    reason="quota exhausted",
                ),
                affects_distribution_quota=True,
                quota_owner="quota_owner",
                quota_max_pct=0.05,
            )
        )
        result = apply_invariants(draft, rng, context=ctx, audit_writer=writer)

    assert result.status == ApplyStatus.RESAMPLE_REQUIRED
    assert "soft_before_quota_failure" not in writer.soft_tag_counts
    assert "quota_limited_soft" not in writer.soft_tag_counts
    assert writer.dropped_resample_counts["quota_limited_soft"] == 1


# ---------------------------------------------------------------------------
# 16. PlanCoverageAuditWriter: flush writes cross_field_audit JSON
# ---------------------------------------------------------------------------


def test_audit_writer_flush_writes_json(tmp_path: Path) -> None:
    out = tmp_path / "plan_coverage.json"
    writer = PlanCoverageAuditWriter(output_path=out)
    writer.record_soft_tag("test_inv")
    writer.flush()

    assert out.exists()
    content = json.loads(out.read_text())
    assert "cross_field_audit" in content
    assert "invariant_trigger_histogram" in content["cross_field_audit"]


# ---------------------------------------------------------------------------
# 17. PlanCoverageAuditWriter: flush merges into existing JSON
# ---------------------------------------------------------------------------


def test_audit_writer_flush_merges_existing_json(tmp_path: Path) -> None:
    out = tmp_path / "plan_coverage.json"
    existing = {"some_other_key": "preserved_value", "cross_field_audit": {"old": True}}
    out.write_text(json.dumps(existing))

    writer = PlanCoverageAuditWriter(output_path=out)
    writer.record_repair("merge_inv")
    writer.flush()

    content = json.loads(out.read_text())
    assert content["some_other_key"] == "preserved_value"
    assert "merge_inv" in content["cross_field_audit"]["invariant_trigger_histogram"]


# ---------------------------------------------------------------------------
# 18. is_pure_main predicate
# ---------------------------------------------------------------------------


def test_is_pure_main_clean_task() -> None:
    draft = _make_task()
    assert is_pure_main(draft) is True


def test_is_pure_main_pair_task_is_false() -> None:
    draft = _make_pair_task()
    assert is_pure_main(draft) is False


def test_is_pure_main_adversarial_task_is_false() -> None:
    draft = _make_adversarial_task()
    assert is_pure_main(draft) is False


# ---------------------------------------------------------------------------
# 19. BatchInvariantContext: quota_exceeded logic
# ---------------------------------------------------------------------------


def test_batch_context_quota_exceeded_when_zero() -> None:
    ctx = BatchInvariantContext(quota_headroom={"q": 0.0})
    assert ctx.quota_exceeded("q") is True


def test_batch_context_quota_not_exceeded_when_positive() -> None:
    ctx = BatchInvariantContext(quota_headroom={"q": 0.05})
    assert ctx.quota_exceeded("q") is False


def test_batch_context_quota_not_exceeded_when_absent() -> None:
    ctx = BatchInvariantContext(quota_headroom={})
    # Absent key defaults to full headroom (1.0 > 0.0)
    assert ctx.quota_exceeded("unknown_owner") is False


# ---------------------------------------------------------------------------
# 20. Invariant constructor guard: affects_distribution_quota without quota_owner
# ---------------------------------------------------------------------------


def test_invariant_affects_quota_without_owner_raises() -> None:
    with pytest.raises(ValueError, match="quota_owner"):
        Invariant(
            name="bad_invariant",
            severity=Severity.SOFT,
            applies_to=lambda _d: True,
            check=lambda _d: None,
            affects_distribution_quota=True,
            quota_owner=None,  # missing!
        )


# ---------------------------------------------------------------------------
# 21. applies_to=False: invariant is skipped entirely
# ---------------------------------------------------------------------------


def test_apply_invariants_applies_to_false_skips_invariant() -> None:
    """Invariant that never applies should not affect the result."""
    draft = _make_task()
    rng = random.Random(0)
    with _IsolatedRegistry():
        inv = Invariant(
            name="never_applies",
            severity=Severity.HARD,
            applies_to=lambda _d: False,  # skip always
            check=lambda _d: Violation(
                name="never_applies", severity=Severity.HARD, reason="should not run"
            ),
        )
        register(inv)
        result = apply_invariants(draft, rng)

    assert result.status == ApplyStatus.OK
    assert result.draft is not None


# ---------------------------------------------------------------------------
# 22. Audit writer called from apply_invariants
# ---------------------------------------------------------------------------


def test_audit_writer_receives_soft_tag_event() -> None:
    draft = _make_task()
    rng = random.Random(0)
    writer = PlanCoverageAuditWriter()

    with _IsolatedRegistry():
        inv = Invariant(
            name="clarity_vs_strict_keys",
            severity=Severity.SOFT,
            applies_to=lambda _d: True,
            check=lambda _d: Violation(
                name="clarity_vs_strict_keys",
                severity=Severity.SOFT,
                reason="typo_heavy with strict key",
            ),
            affects_distribution_quota=False,
        )
        register(inv)
        apply_invariants(draft, rng, audit_writer=writer)

    assert writer.soft_tag_counts.get("clarity_vs_strict_keys", 0) == 1


def test_audit_writer_receives_resample_event() -> None:
    draft = _make_task()
    rng = random.Random(0)
    writer = PlanCoverageAuditWriter()

    with _IsolatedRegistry():
        inv = Invariant(
            name="unrecoverable_hard",
            severity=Severity.HARD,
            applies_to=lambda _d: True,
            check=lambda _d: Violation(
                name="unrecoverable_hard", severity=Severity.HARD, reason="fail"
            ),
        )
        register(inv)
        result = apply_invariants(draft, rng, audit_writer=writer)

    assert result.status == ApplyStatus.RESAMPLE_REQUIRED
    assert writer.dropped_resample_counts.get("unrecoverable_hard", 0) == 1


# ---------------------------------------------------------------------------
# 23. Multiple soft violations in one pass — all tagged, none dropped
# ---------------------------------------------------------------------------


def test_multiple_soft_violations_all_tagged() -> None:
    draft = _make_task()
    rng = random.Random(0)

    def _make_soft_inv(n: str) -> Invariant:
        def _check(d: CanonicalTask) -> Violation | None:
            return Violation(name=n, severity=Severity.SOFT, reason="diluted")

        return Invariant(
            name=n,
            severity=Severity.SOFT,
            applies_to=lambda _d: True,
            check=_check,
            affects_distribution_quota=False,
        )

    with _IsolatedRegistry():
        for inv_name in ("soft_a", "soft_b", "soft_c"):
            register(_make_soft_inv(inv_name))
        result = apply_invariants(draft, rng)

    assert result.status == ApplyStatus.OK
    assert set(result.soft_tags) == {"soft_a", "soft_b", "soft_c"}
    assert result.draft is not None
    for tag in ("soft_a", "soft_b", "soft_c"):
        assert tag in result.draft.metadata.diluted_flags
