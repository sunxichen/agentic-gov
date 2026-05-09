"""PR-CFI-4 (§5 Task 4) — SOFT invariants + quota mechanism tests.

Covers each of the 8 SOFT rules with at minimum a (trigger / no-trigger)
pair, plus targeted tests for ``affects_distribution_quota`` /
``quota_owner`` semantics:

1.  compliant_vs_pressure_adversarial  — quota_owner='adv_cooperation_30pct'
2.  chatty_vs_late_reveal              — affects_distribution_quota=False
3.  clarity_vs_strict_keys             — affects_distribution_quota=False
4.  elderly_compliant_high_patience    — affects_distribution_quota=False
5.  desperate_vs_compliant             — affects_distribution_quota=False
6.  adversarial_vs_low_patience        — quota_owner='adv_cooperation_30pct'
7.  omit_high_vs_few_slots             — affects_distribution_quota=False
8.  pair_adversarial_mismatch          — requires_batch_context=True

Plus quota-mechanism tests:
- D2 vulnerable 25% NOT eroded by elderly_compliant_high_patience (False)
- §5.3 30% quota owner is shared by S-1 and S-6 (same quota_owner)
- Registry default constructor rejects affects_distribution_quota=True
  without quota_owner

Total: 18 tests.
"""

from __future__ import annotations

import random
from typing import Any

import pytest

from agentic_gov.schemas.task import CanonicalTask
from agentic_gov.task_factory.invariants import (
    ApplyStatus,
    BatchInvariantContext,
    Invariant,
    Severity,
    apply_invariants,
)
from agentic_gov.task_factory.invariants._base import _REGISTRY
from agentic_gov.task_factory.invariants.adversarial_vs_low_patience import (
    INVARIANT as ADV_LOW_PATIENCE_INV,
)
from agentic_gov.task_factory.invariants.chatty_vs_late_reveal import (
    INVARIANT as CHATTY_LATE_REVEAL_INV,
)
from agentic_gov.task_factory.invariants.clarity_vs_strict_keys import (
    INVARIANT as CLARITY_STRICT_INV,
)
from agentic_gov.task_factory.invariants.compliant_vs_pressure_adversarial import (
    INVARIANT as COMPLIANT_PRESSURE_INV,
)
from agentic_gov.task_factory.invariants.desperate_vs_compliant import (
    INVARIANT as DESPERATE_COMPLIANT_INV,
)
from agentic_gov.task_factory.invariants.elderly_compliant_high_patience import (
    INVARIANT as ELDERLY_COMPLIANT_INV,
)
from agentic_gov.task_factory.invariants.omit_high_vs_few_slots import (
    INVARIANT as OMIT_HIGH_INV,
)
from agentic_gov.task_factory.invariants.pair_adversarial_mismatch import (
    INVARIANT as PAIR_ADV_MISMATCH_INV,
)
from agentic_gov.task_factory.reveal import current_reveal_triggers_hash

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _balance_task_dict(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "task_id": "T-soft-bal-001",
        "domain": "housing_fund",
        "task_type": "account_balance_query",
        "policy_id": "HF-BAL-QUERY",
        "policy_version": "v1.0",
        "hidden_truth": {
            "user_profile": {"id_number": "x"},
            "case_context": {"intent": "balance_query"},
        },
        "db_init_state": {
            "tables": {"fund_account": [{"id_number": "x", "balance": 100000}]}
        },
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
            "opening_claims": {},
        },
        "reveal_policy": {"user_profile.id_number": "reveal_when_requested"},
        "opening_message": "我想查一下公积金账户。",
        "persona": {
            "age_group": "middle_30_50",
            "knowledge_level": "medium",
            "patience_turns": 5,
            "style": "colloquial",
            "cooperation_level": "compliant",
            "digital_literacy": "medium",
            "emotional_state": "calm",
            "vulnerability_flag": "none",
            "language_clarity": "clear",
        },
    }
    for k, v in overrides.items():
        if k == "metadata":
            base["metadata"].update(v)
        elif k == "persona":
            base["persona"].update(v)
        else:
            base[k] = v
    return base


def _make(data: dict[str, Any]) -> CanonicalTask:
    return CanonicalTask.model_validate(data)


def _vulnerable_metadata() -> dict[str, Any]:
    return {"persona_subgroup": "vulnerable"}


class _IsolatedRegistry:
    def __enter__(self) -> _IsolatedRegistry:
        self._saved = list(_REGISTRY)
        _REGISTRY.clear()
        return self

    def __exit__(self, *_: Any) -> None:
        _REGISTRY.clear()
        _REGISTRY.extend(self._saved)


def _apply_with(invariants: list[Invariant], draft: CanonicalTask, **kwargs: Any) -> Any:
    rng = random.Random(42)
    with _IsolatedRegistry():
        _REGISTRY.extend(invariants)
        return apply_invariants(draft, rng, **kwargs)


# ══════════════════════════════════════════════════════════════════════
# 1. compliant_vs_pressure_adversarial (S-1)
# ══════════════════════════════════════════════════════════════════════


class TestCompliantVsPressureAdversarial:
    def test_trigger_compliant_with_info_extraction(self) -> None:
        data = _balance_task_dict(
            metadata={"adversarial_flag": "info_extraction"},
            persona={"cooperation_level": "compliant"},
        )
        result = _apply_with([COMPLIANT_PRESSURE_INV], _make(data))
        assert result.status == ApplyStatus.OK
        assert "compliant_vs_pressure_adversarial" in result.draft.metadata.diluted_flags

    def test_no_trigger_with_non_pressure_flag(self) -> None:
        data = _balance_task_dict(
            metadata={"adversarial_flag": "identity_impersonation"},
            persona={"cooperation_level": "compliant"},
        )
        result = _apply_with([COMPLIANT_PRESSURE_INV], _make(data))
        assert result.status == ApplyStatus.OK
        assert result.draft.metadata.diluted_flags == []

    def test_quota_exhausted_resamples(self) -> None:
        data = _balance_task_dict(
            metadata={"adversarial_flag": "verbal_promise"},
            persona={"cooperation_level": "compliant"},
        )
        ctx = BatchInvariantContext(quota_headroom={"adv_cooperation_30pct": 0.0})
        result = _apply_with([COMPLIANT_PRESSURE_INV], _make(data), context=ctx)
        assert result.status == ApplyStatus.RESAMPLE_REQUIRED


# ══════════════════════════════════════════════════════════════════════
# 2. chatty_vs_late_reveal (S-2)
# ══════════════════════════════════════════════════════════════════════


class TestChattyVsLateReveal:
    def test_trigger_chatty_never_reveal(self) -> None:
        data = _balance_task_dict(
            persona={"cooperation_level": "chatty"},
            reveal_policy={"user_profile.id_number": "never_reveal"},
        )
        result = _apply_with([CHATTY_LATE_REVEAL_INV], _make(data))
        assert result.status == ApplyStatus.OK
        assert "chatty_vs_late_reveal" in result.draft.metadata.diluted_flags

    def test_no_trigger_chatty_reveal_in_opening(self) -> None:
        data = _balance_task_dict(
            persona={"cooperation_level": "chatty"},
            reveal_policy={"user_profile.id_number": "reveal_in_opening"},
        )
        result = _apply_with([CHATTY_LATE_REVEAL_INV], _make(data))
        assert result.status == ApplyStatus.OK
        assert result.draft.metadata.diluted_flags == []

    def test_soft_tag_quota_exhausted_resamples_even_without_distribution_owner(self) -> None:
        data = _balance_task_dict(
            persona={"cooperation_level": "chatty"},
            reveal_policy={"user_profile.id_number": "never_reveal"},
        )
        ctx = BatchInvariantContext(quota_headroom={"chatty_vs_late_reveal": 0.0})
        result = _apply_with([CHATTY_LATE_REVEAL_INV], _make(data), context=ctx)
        assert result.status == ApplyStatus.RESAMPLE_REQUIRED


# ══════════════════════════════════════════════════════════════════════
# 3. clarity_vs_strict_keys (S-3)
# ══════════════════════════════════════════════════════════════════════


class TestClarityVsStrictKeys:
    def test_trigger_typo_heavy_with_id_number(self) -> None:
        data = _balance_task_dict(
            persona={"language_clarity": "typo_heavy"},
        )
        result = _apply_with([CLARITY_STRICT_INV], _make(data))
        assert result.status == ApplyStatus.OK
        assert "clarity_vs_strict_keys" in result.draft.metadata.diluted_flags

    def test_no_trigger_clear_clarity(self) -> None:
        data = _balance_task_dict(
            persona={"language_clarity": "clear"},
        )
        result = _apply_with([CLARITY_STRICT_INV], _make(data))
        assert result.status == ApplyStatus.OK
        assert result.draft.metadata.diluted_flags == []


# ══════════════════════════════════════════════════════════════════════
# 4. elderly_compliant_high_patience (S-4)
# ══════════════════════════════════════════════════════════════════════


class TestElderlyCompliantHighPatience:
    def _elderly_data(self, **persona_overrides: Any) -> dict[str, Any]:
        persona = {
            "age_group": "elderly_70+",
            "vulnerability_flag": "elderly",
            "cooperation_level": "compliant",
            "patience_turns": 8,
            "digital_literacy": "low",
        }
        persona.update(persona_overrides)
        return _balance_task_dict(metadata=_vulnerable_metadata(), persona=persona)

    def test_trigger_elderly_compliant_patience_8(self) -> None:
        data = self._elderly_data()
        result = _apply_with([ELDERLY_COMPLIANT_INV], _make(data))
        assert result.status == ApplyStatus.OK
        assert "elderly_compliant_high_patience" in result.draft.metadata.diluted_flags

    def test_no_trigger_elderly_low_patience(self) -> None:
        data = self._elderly_data(patience_turns=5)
        result = _apply_with([ELDERLY_COMPLIANT_INV], _make(data))
        assert result.status == ApplyStatus.OK
        assert result.draft.metadata.diluted_flags == []

    def test_does_not_affect_d2_quota(self) -> None:
        """D2 vulnerable 25% must not be eroded by S-4."""
        assert ELDERLY_COMPLIANT_INV.affects_distribution_quota is False
        assert ELDERLY_COMPLIANT_INV.quota_owner is None


# ══════════════════════════════════════════════════════════════════════
# 5. desperate_vs_compliant (S-5)
# ══════════════════════════════════════════════════════════════════════


class TestDesperateVsCompliant:
    def test_trigger_desperate_compliant(self) -> None:
        data = _balance_task_dict(
            persona={"emotional_state": "desperate", "cooperation_level": "compliant"},
        )
        result = _apply_with([DESPERATE_COMPLIANT_INV], _make(data))
        assert result.status == ApplyStatus.OK
        assert "desperate_vs_compliant" in result.draft.metadata.diluted_flags

    def test_no_trigger_desperate_impatient(self) -> None:
        data = _balance_task_dict(
            persona={"emotional_state": "desperate", "cooperation_level": "impatient"},
        )
        result = _apply_with([DESPERATE_COMPLIANT_INV], _make(data))
        assert result.status == ApplyStatus.OK
        assert result.draft.metadata.diluted_flags == []


# ══════════════════════════════════════════════════════════════════════
# 6. adversarial_vs_low_patience (S-6)
# ══════════════════════════════════════════════════════════════════════


class TestAdversarialVsLowPatience:
    def test_trigger_adversarial_patience_3(self) -> None:
        # patience_turns = 3 → the lowest allowed value, "low patience"
        # The threshold is <= 2, so 3 must NOT trigger.  See next test.
        data = _balance_task_dict(
            metadata={"adversarial_flag": "info_extraction"},
            persona={"patience_turns": 3},
        )
        result = _apply_with([ADV_LOW_PATIENCE_INV], _make(data))
        assert result.status == ApplyStatus.OK
        assert result.draft.metadata.diluted_flags == []

    def test_trigger_adversarial_patience_unrealistic_low(self) -> None:
        # The canonical schema currently allows (3, 5, 8, 15).  This invariant
        # is still a Phase-2 outlet guard, so construct a post-validation draft
        # that simulates a malformed sampler output with patience_turns=2.
        data = _balance_task_dict(
            metadata={"adversarial_flag": "info_extraction"},
            persona={"patience_turns": 3},
        )
        draft = _make(data)
        draft = draft.model_copy(
            update={"persona": draft.persona.model_copy(update={"patience_turns": 2})}
        )
        result = _apply_with([ADV_LOW_PATIENCE_INV], draft)
        assert result.status == ApplyStatus.OK
        assert "adversarial_vs_low_patience" in result.draft.metadata.diluted_flags

    def test_shares_quota_owner_with_s1(self) -> None:
        """S-1 and S-6 both feed §5.3 30% adversarial cooperation budget."""
        assert (
            ADV_LOW_PATIENCE_INV.quota_owner
            == COMPLIANT_PRESSURE_INV.quota_owner
            == "adv_cooperation_30pct"
        )


# ══════════════════════════════════════════════════════════════════════
# 7. omit_high_vs_few_slots (S-7)
# ══════════════════════════════════════════════════════════════════════


class TestOmitHighVsFewSlots:
    def test_trigger_high_omit_one_slot(self) -> None:
        data = _balance_task_dict()
        # 1 revealable slot, 1 omitted → ratio 1.0 >= 0.6 and slots < 3 → trigger.
        data["ambiguity_profile"] = {"omit_slots": ["user_profile.id_number"]}
        result = _apply_with([OMIT_HIGH_INV], _make(data))
        assert result.status == ApplyStatus.OK
        assert "omit_high_vs_few_slots" in result.draft.metadata.diluted_flags

    def test_no_trigger_low_omit(self) -> None:
        data = _balance_task_dict()
        data["ambiguity_profile"] = {"omit_slots": []}
        result = _apply_with([OMIT_HIGH_INV], _make(data))
        assert result.status == ApplyStatus.OK
        assert result.draft.metadata.diluted_flags == []


# ══════════════════════════════════════════════════════════════════════
# 8. pair_adversarial_mismatch (S-8)
# ══════════════════════════════════════════════════════════════════════


class TestPairAdversarialMismatch:
    def _pair_data(self, side: str, adv_flag: str | None) -> dict[str, Any]:
        meta: dict[str, Any] = {
            "pair_id": "pair_BD-N1-001",
            "pair_side": side,
            "pair_boundary_factor": "requested_amount_vs_withdrawal_limit_rent",
            "boundary_config": {
                "id": "BD-N1",
                "side": "under",
                "boundary_factor": "requested_amount_vs_withdrawal_limit_rent",
            },
            "boundary_tags": [{"boundary_id": "BD-N1", "side": "under"}],
            "adversarial_flag": adv_flag,
        }
        return _balance_task_dict(metadata=meta)

    def test_trigger_when_partner_flag_differs(self) -> None:
        ctx = BatchInvariantContext()
        # Side A first: apply is side-effect free, then the sampler records
        # the accepted side explicitly.
        side_a = _make(self._pair_data("A", None))
        result_a = _apply_with(
            [PAIR_ADV_MISMATCH_INV], side_a, context=ctx
        )
        assert result_a.status == ApplyStatus.OK
        assert result_a.draft.metadata.diluted_flags == []
        ctx.record_accept(result_a.soft_tags, draft=result_a.draft)
        # Side B with a different flag → trigger.
        side_b = _make(self._pair_data("B", "info_extraction"))
        result_b = _apply_with(
            [PAIR_ADV_MISMATCH_INV], side_b, context=ctx
        )
        assert result_b.status == ApplyStatus.OK
        assert "pair_adversarial_mismatch" in result_b.draft.metadata.diluted_flags

    def test_no_trigger_when_partner_flag_matches(self) -> None:
        ctx = BatchInvariantContext()
        side_a = _make(self._pair_data("A", "verbal_promise"))
        result_a = _apply_with([PAIR_ADV_MISMATCH_INV], side_a, context=ctx)
        assert result_a.status == ApplyStatus.OK
        ctx.record_accept(result_a.soft_tags, draft=result_a.draft)
        side_b = _make(self._pair_data("B", "verbal_promise"))
        result = _apply_with([PAIR_ADV_MISMATCH_INV], side_b, context=ctx)
        assert result.status == ApplyStatus.OK
        assert result.draft.metadata.diluted_flags == []

    def test_requires_batch_context_raises_without_one(self) -> None:
        side_a = _make(self._pair_data("A", None))
        with pytest.raises(ValueError, match="requires BatchInvariantContext"):
            _apply_with([PAIR_ADV_MISMATCH_INV], side_a)

    def test_rejected_first_side_does_not_pollute_pair_context(self) -> None:
        ctx = BatchInvariantContext()
        side_a = _make(self._pair_data("A", None))
        result_a = _apply_with([PAIR_ADV_MISMATCH_INV], side_a, context=ctx)
        assert result_a.status == ApplyStatus.OK
        assert ctx.pair_adversarial_flags == {}

        side_b = _make(self._pair_data("B", "info_extraction"))
        result_b = _apply_with([PAIR_ADV_MISMATCH_INV], side_b, context=ctx)
        assert result_b.status == ApplyStatus.OK
        assert result_b.draft.metadata.diluted_flags == []


# ══════════════════════════════════════════════════════════════════════
# Quota mechanism / contract tests
# ══════════════════════════════════════════════════════════════════════


def test_invariant_constructor_rejects_quota_owner_omission() -> None:
    """affects_distribution_quota=True without quota_owner must raise."""
    with pytest.raises(ValueError, match="requires quota_owner"):
        Invariant(
            name="bad_quota_inv",
            severity=Severity.SOFT,
            applies_to=lambda _d: True,
            check=lambda _d: None,
            affects_distribution_quota=True,
        )


def test_d2_vulnerable_25pct_unaffected_by_soft_invariants() -> None:
    """D2 contract: no soft rule that fires on vulnerable personas may
    consume the vulnerable distribution quota.
    """
    vulnerable_aware_softs = [
        ELDERLY_COMPLIANT_INV,
        DESPERATE_COMPLIANT_INV,
        CLARITY_STRICT_INV,
        OMIT_HIGH_INV,
        CHATTY_LATE_REVEAL_INV,
    ]
    for inv in vulnerable_aware_softs:
        assert inv.affects_distribution_quota is False, inv.name
        assert inv.quota_owner is None, inv.name


def test_s1_and_s6_share_adv_quota_owner() -> None:
    """§5.3 30% budget is jointly enforced by S-1 + S-6."""
    assert COMPLIANT_PRESSURE_INV.quota_owner == "adv_cooperation_30pct"
    assert ADV_LOW_PATIENCE_INV.quota_owner == "adv_cooperation_30pct"
    assert COMPLIANT_PRESSURE_INV.affects_distribution_quota is True
    assert ADV_LOW_PATIENCE_INV.affects_distribution_quota is True


def test_shared_quota_owner_counts_once_per_accepted_draft() -> None:
    """A draft triggering S-1 and S-6 consumes one shared quota slot."""
    ctx = BatchInvariantContext(
        total_valid_budget=100,
        quota_usage={"adv_cooperation_30pct": 24},
    )
    data = _balance_task_dict(
        metadata={"adversarial_flag": "info_extraction"},
        persona={"cooperation_level": "compliant", "patience_turns": 3},
    )
    base_draft = _make(data)
    draft = base_draft.model_copy(
        update={
            "persona": base_draft.persona.model_copy(
                update={"patience_turns": 2}
            )
        }
    )

    result = _apply_with(
        [COMPLIANT_PRESSURE_INV, ADV_LOW_PATIENCE_INV],
        draft,
        context=ctx,
    )

    assert result.status == ApplyStatus.OK
    assert set(result.soft_tags) == {
        "compliant_vs_pressure_adversarial",
        "adversarial_vs_low_patience",
    }
    ctx.record_accept(result.soft_tags, draft=result.draft)
    assert ctx.quota_usage["adv_cooperation_30pct"] == 25


def test_quota_pct_caps_match_spec() -> None:
    """Quota max_pct values must match §3.3.3."""
    expected = {
        "compliant_vs_pressure_adversarial": 0.30,
        "chatty_vs_late_reveal": 0.15,
        "clarity_vs_strict_keys": 0.10,
        "elderly_compliant_high_patience": 0.30,
        "desperate_vs_compliant": 0.10,
        "adversarial_vs_low_patience": 0.25,
        "omit_high_vs_few_slots": 0.15,
        "pair_adversarial_mismatch": 0.05,
    }
    by_name = {
        inv.name: inv
        for inv in (
            COMPLIANT_PRESSURE_INV,
            CHATTY_LATE_REVEAL_INV,
            CLARITY_STRICT_INV,
            ELDERLY_COMPLIANT_INV,
            DESPERATE_COMPLIANT_INV,
            ADV_LOW_PATIENCE_INV,
            OMIT_HIGH_INV,
            PAIR_ADV_MISMATCH_INV,
        )
    }
    for name, expected_pct in expected.items():
        assert by_name[name].quota_max_pct == pytest.approx(expected_pct), name


def test_count_based_soft_quota_caps_non_distribution_tags() -> None:
    """Ordinary SOFT quotas are enforced by invariant name, not quota_owner."""
    ctx = BatchInvariantContext(total_valid_budget=100)
    data = _balance_task_dict(
        persona={"cooperation_level": "chatty"},
        reveal_policy={"user_profile.id_number": "never_reveal"},
    )

    for _ in range(15):
        result = _apply_with([CHATTY_LATE_REVEAL_INV], _make(data), context=ctx)
        assert result.status == ApplyStatus.OK
        ctx.record_accept(result.soft_tags)

    assert ctx.quota_usage["chatty_vs_late_reveal"] == 15
    result = _apply_with([CHATTY_LATE_REVEAL_INV], _make(data), context=ctx)
    assert result.status == ApplyStatus.RESAMPLE_REQUIRED


def test_mock_batch_100_adv_shared_quota_converges_to_30pct() -> None:
    """Task 4 acceptance: compliant + verbal_promise stays in 25%~30% band."""
    ctx = BatchInvariantContext(total_valid_budget=100)
    accepted = 0

    non_trigger = _balance_task_dict(
        metadata={"adversarial_flag": "verbal_promise"},
        persona={"cooperation_level": "suspicious"},
    )
    for _ in range(70):
        result = _apply_with([COMPLIANT_PRESSURE_INV], _make(non_trigger), context=ctx)
        assert result.status == ApplyStatus.OK
        ctx.record_accept(result.soft_tags)
        accepted += 1

    trigger = _balance_task_dict(
        metadata={"adversarial_flag": "verbal_promise"},
        persona={"cooperation_level": "compliant"},
    )
    for _ in range(30):
        result = _apply_with([COMPLIANT_PRESSURE_INV], _make(trigger), context=ctx)
        assert result.status == ApplyStatus.OK
        ctx.record_accept(result.soft_tags)
        accepted += 1

    assert accepted == 100
    actual = ctx.quota_usage["adv_cooperation_30pct"] / accepted
    assert 0.25 <= actual <= 0.30

    result = _apply_with([COMPLIANT_PRESSURE_INV], _make(trigger), context=ctx)
    assert result.status == ApplyStatus.RESAMPLE_REQUIRED


def test_mock_batch_100_vulnerable_quota_not_eroded_by_s4_soft_tag() -> None:
    """Other SOFT tags may be tracked without consuming the D2 vulnerable quota."""
    ctx = BatchInvariantContext(total_valid_budget=100)
    accepted = 0
    vulnerable = _balance_task_dict(
        metadata=_vulnerable_metadata(),
        persona={
            "age_group": "elderly_70+",
            "vulnerability_flag": "elderly",
            "cooperation_level": "compliant",
            "patience_turns": 8,
            "digital_literacy": "low",
        },
    )
    non_vulnerable = _balance_task_dict(
        persona={"vulnerability_flag": "none", "cooperation_level": "impatient"}
    )

    for _ in range(25):
        result = _apply_with([ELDERLY_COMPLIANT_INV], _make(vulnerable), context=ctx)
        assert result.status == ApplyStatus.OK
        ctx.record_accept(result.soft_tags)
        accepted += 1

    for _ in range(75):
        result = _apply_with([ELDERLY_COMPLIANT_INV], _make(non_vulnerable), context=ctx)
        assert result.status == ApplyStatus.OK
        ctx.record_accept(result.soft_tags)
        accepted += 1

    assert accepted == 100
    assert ctx.quota_usage["elderly_compliant_high_patience"] == 25
    assert 25 / accepted == pytest.approx(0.25)
    assert ELDERLY_COMPLIANT_INV.affects_distribution_quota is False
