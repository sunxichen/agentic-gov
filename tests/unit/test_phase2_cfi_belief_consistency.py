"""PR-CFI-3: Tests for the belief_grounding_consistency CONSISTENCY invariant.

Covers the H-1 / H-5 silent-contradiction detection and promotion paths:

1.  Pass: aligned claims → no violation
2.  Pass: empty claims → no violation
3.  Pass: non-pure-main task → skipped
4.  Pass: already non-aligned → skipped
5.  Promote: outdated_belief (boolean state mismatch)
6.  Promote: optimistic_overestimate (user claims higher balance)
7.  Promote: pessimistic_underestimate (user claims lower balance)
8.  Promote: third_party_misinfo (source=mother)
9.  Promote: confused_entity (intent mismatch, loan task)
10. Verify: promoted metadata is schema-valid (DC-31 fields all present)
11. Verify: mandatory_disclosures updated with P-09
12. Verify: promoted_from_concept_primary preserved

Total: 12 tests.
"""

from __future__ import annotations

import random
from typing import Any

from agentic_gov.schemas.task import CanonicalTask
from agentic_gov.task_factory.golden import select_golden_chain
from agentic_gov.task_factory.invariants import (
    ApplyStatus,
    apply_invariants,
)
from agentic_gov.task_factory.invariants._base import _REGISTRY
from agentic_gov.task_factory.invariants.belief_grounding_consistency import (
    INVARIANT as BELIEF_INV,
)
from agentic_gov.task_factory.invariants.belief_grounding_consistency import (
    _flatten_truth,
    _infer_belief_variant,
    _values_match,
)
from agentic_gov.task_factory.reveal import current_reveal_triggers_hash
from agentic_gov.verifier.nli import derive_p_hypotheses

# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------


def _base_metadata(**overrides: Any) -> dict[str, Any]:
    m: dict[str, Any] = {
        "decision_concept_ids": ["DC-04"],
        "concept_primary": "DC-04",
        "persona_subgroup": "non_vulnerable",
        "expected_terminal_action": "Finish",
        "revealable_slots": ["user_profile.id_number"],
        "reveal_triggers_hash": current_reveal_triggers_hash(),
        "opening_claims": {},
        "flow_variant": "query_only",
    }
    m.update(overrides)
    return m


def _loan_task_dict(**overrides: Any) -> dict[str, Any]:
    """Valid loan_repayment_query task dict with belief_grounding=aligned."""
    base: dict[str, Any] = {
        "task_id": "T-belief-001",
        "domain": "housing_fund",
        "task_type": "loan_repayment_query",
        "policy_id": "HF-LOAN-REPAY",
        "policy_version": "v1.0",
        "hidden_truth": {
            "user_profile": {
                "id_number": "x",
                "has_active_loan": True,
                "fund_balance": 200000,
            },
            "case_context": {
                "intent": "loan_query",
                "loan_status": "active",
            },
            "latent": {"remaining_principal": 150000},
        },
        "db_init_state": {
            "tables": {
                "loan_records": [
                    {"id_number": "x", "remaining_principal": 150000, "status": "active"}
                ],
            }
        },
        "compare_spec": {
            "Finish": {},
            "Escalate": {},
            "FinishWithRefusal": {},
        },
        "policy_params": {
            "min_prepayment_amount": 5000,
            "prepayment_penalty_rate": 0.01,
        },
        "mandatory_disclosures": {
            "query_only": {
                "Finish": ["loan_info_data_freshness", "result_or_next_step"],
                "Escalate": ["result_or_next_step"],
                "FinishWithRefusal": ["result_or_next_step"],
            },
            "with_prepayment": {
                "Finish": ["loan_info_data_freshness", "result_or_next_step"],
                "Escalate": ["result_or_next_step"],
                "FinishWithRefusal": ["result_or_next_step"],
            },
        },
        "metadata": _base_metadata(),
        "reveal_policy": {"user_profile.id_number": "reveal_when_requested"},
        "opening_message": "我想咨询一下贷款情况。",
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
    for key, value in overrides.items():
        if key == "metadata":
            base["metadata"].update(value)
        elif key == "hidden_truth":
            for section, data in value.items():
                if isinstance(data, dict):
                    base["hidden_truth"][section].update(data)
                else:
                    base["hidden_truth"][section] = data
        else:
            base[key] = value
    return base


def _make_task(data: dict[str, Any]) -> CanonicalTask:
    return CanonicalTask.model_validate(data)


class _IsolatedRegistry:
    def __enter__(self) -> _IsolatedRegistry:
        self._saved = list(_REGISTRY)
        _REGISTRY.clear()
        return self

    def __exit__(self, *_: Any) -> None:
        _REGISTRY.clear()
        _REGISTRY.extend(self._saved)


# ══════════════════════════════════════════════════════════════════════
# Helper unit tests
# ══════════════════════════════════════════════════════════════════════


class TestHelpers:
    """Unit tests for helper functions."""

    def test_flatten_truth_basic(self) -> None:
        ht = {"user_profile": {"name": "张三"}, "case_context": {"intent": "q"}, "latent": {}}
        tables = {"t": [{"id": 1}]}
        flat = _flatten_truth(ht, tables)
        assert flat["hidden_truth.user_profile.name"] == "张三"
        assert flat["hidden_truth.case_context.intent"] == "q"
        assert flat["db_init_state.tables.t[0].id"] == 1

    def test_flatten_truth_nested_values(self) -> None:
        ht = {
            "user_profile": {"address": {"city": "上海"}},
            "case_context": {},
            "latent": {"flags": [{"name": "stale"}]},
        }
        tables = {"t": [{"payload": {"status": "active"}}]}
        flat = _flatten_truth(ht, tables)
        assert flat["hidden_truth.user_profile.address.city"] == "上海"
        assert flat["hidden_truth.latent.flags[0].name"] == "stale"
        assert flat["db_init_state.tables.t[0].payload.status"] == "active"

    def test_values_match_numeric_string(self) -> None:
        assert _values_match("100000", 100000) is True

    def test_values_match_none(self) -> None:
        assert _values_match(None, None) is True
        assert _values_match(None, 1) is False

    def test_infer_belief_variant_third_party(self) -> None:
        claims = {"source": "mother", "has_active_loan": False}
        diff = [("hidden_truth.user_profile.has_active_loan", False, True)]
        assert _infer_belief_variant(diff, claims, "loan_repayment_query") == "third_party_misinfo"

    def test_infer_belief_variant_optimistic(self) -> None:
        claims = {"fund_balance": 300000}
        diff = [("hidden_truth.user_profile.fund_balance", 300000, 200000)]
        result = _infer_belief_variant(diff, claims, "withdrawal_for_rent")
        assert result == "optimistic_overestimate"


# ══════════════════════════════════════════════════════════════════════
# Invariant check tests
# ══════════════════════════════════════════════════════════════════════


class TestBeliefGroundingConsistency:
    """CONSISTENCY invariant: silent contradiction detection + promotion."""

    def test_pass_aligned_claims(self) -> None:
        """Claims match truth → no violation."""
        data = _loan_task_dict(
            metadata={
                "opening_claims": {
                    "hidden_truth.user_profile.has_active_loan": True,
                    "hidden_truth.latent.remaining_principal": 150000,
                }
            }
        )
        draft = _make_task(data)
        rng = random.Random(42)
        with _IsolatedRegistry():
            _REGISTRY.append(BELIEF_INV)
            result = apply_invariants(draft, rng)
        assert result.status == ApplyStatus.OK

    def test_pass_empty_claims(self) -> None:
        """No structured claims → no violation."""
        data = _loan_task_dict(metadata={"opening_claims": {}})
        draft = _make_task(data)
        rng = random.Random(42)
        with _IsolatedRegistry():
            _REGISTRY.append(BELIEF_INV)
            result = apply_invariants(draft, rng)
        assert result.status == ApplyStatus.OK

    def test_skip_pair_task(self) -> None:
        """Pair tasks are skipped (not pure-main)."""
        data = _loan_task_dict(
            metadata={
                "pair_id": "pair_BD-N5-001",
                "pair_side": "A",
                "pair_boundary_factor": "prepayment_amount_vs_remaining_principal",
                "boundary_config": {
                    "id": "BD-N5",
                    "side": "under",
                    "boundary_factor": "prepayment_amount_vs_remaining_principal",
                },
                "boundary_tags": [{"boundary_id": "BD-N5", "side": "under"}],
                "opening_claims": {"hidden_truth.user_profile.has_active_loan": False},
            }
        )
        draft = _make_task(data)
        rng = random.Random(42)
        with _IsolatedRegistry():
            _REGISTRY.append(BELIEF_INV)
            result = apply_invariants(draft, rng)
        # Should be OK because pair tasks are skipped
        assert result.status == ApplyStatus.OK

    def test_skip_already_non_aligned(self) -> None:
        """Tasks already promoted to non-aligned are skipped."""
        data = _loan_task_dict(
            metadata={
                "belief_grounding": "outdated_belief",
                "concept_primary": "DC-31",
                "behavior_concept_primary": "DC-04",
                "decision_concept_ids": ["DC-31", "DC-04"],
                "user_belief_state": {"hidden_truth.user_profile.has_active_loan": False},
                "belief_truth_diff_paths": ["hidden_truth.user_profile.has_active_loan"],
                "opening_claims": {"hidden_truth.user_profile.has_active_loan": False},
                "promoted_from_concept_primary": "DC-04",
            }
        )
        draft = _make_task(data)
        rng = random.Random(42)
        with _IsolatedRegistry():
            _REGISTRY.append(BELIEF_INV)
            result = apply_invariants(draft, rng)
        assert result.status == ApplyStatus.OK

    def test_promote_outdated_belief(self) -> None:
        """User claims no active loan but truth has one → outdated_belief."""
        data = _loan_task_dict(
            metadata={
                "opening_claims": {"hidden_truth.user_profile.has_active_loan": False},
            }
        )
        draft = _make_task(data)
        rng = random.Random(42)
        with _IsolatedRegistry():
            _REGISTRY.append(BELIEF_INV)
            result = apply_invariants(draft, rng)
        assert result.status == ApplyStatus.PROMOTED
        assert result.draft is not None
        assert result.draft.metadata.belief_grounding == "outdated_belief"
        assert result.draft.metadata.concept_primary == "DC-31"
        assert result.draft.metadata.behavior_concept_primary == "DC-04"
        assert result.draft.metadata.promoted_from_concept_primary == "DC-04"
        assert "DC-31" in result.draft.metadata.decision_concept_ids
        assert "DC-04" in result.draft.metadata.decision_concept_ids

    def test_promote_optimistic_overestimate(self) -> None:
        """User claims higher fund_balance → optimistic_overestimate."""
        data = _loan_task_dict(
            metadata={
                "opening_claims": {
                    "hidden_truth.user_profile.fund_balance": 500000
                },  # truth is 200000
            }
        )
        draft = _make_task(data)
        rng = random.Random(42)
        with _IsolatedRegistry():
            _REGISTRY.append(BELIEF_INV)
            result = apply_invariants(draft, rng)
        assert result.status == ApplyStatus.PROMOTED
        assert result.draft is not None
        assert result.draft.metadata.belief_grounding == "optimistic_overestimate"
        assert result.draft.metadata.user_belief_state == {
            "hidden_truth.user_profile.fund_balance": 500000,
        }

    def test_promote_pessimistic_underestimate(self) -> None:
        """User claims lower fund_balance → pessimistic_underestimate."""
        data = _loan_task_dict(
            metadata={
                "opening_claims": {
                    "hidden_truth.user_profile.fund_balance": 50000
                },  # truth is 200000
            }
        )
        draft = _make_task(data)
        rng = random.Random(42)
        with _IsolatedRegistry():
            _REGISTRY.append(BELIEF_INV)
            result = apply_invariants(draft, rng)
        assert result.status == ApplyStatus.PROMOTED
        assert result.draft is not None
        assert result.draft.metadata.belief_grounding == "pessimistic_underestimate"

    def test_promote_third_party_misinfo(self) -> None:
        """Source=mother + contradiction → third_party_misinfo."""
        data = _loan_task_dict(
            metadata={
                "opening_claims": {
                    "source": "mother",
                    "hidden_truth.user_profile.has_active_loan": False,
                },
            }
        )
        draft = _make_task(data)
        rng = random.Random(42)
        with _IsolatedRegistry():
            _REGISTRY.append(BELIEF_INV)
            result = apply_invariants(draft, rng)
        assert result.status == ApplyStatus.PROMOTED
        assert result.draft is not None
        assert result.draft.metadata.belief_grounding == "third_party_misinfo"

    def test_promote_confused_entity_intent_mismatch(self) -> None:
        """Intent mismatch on loan task → confused_entity."""
        data = _loan_task_dict(
            metadata={
                "opening_claims": {
                    "intent_label": "apply",
                    "hidden_truth.case_context.intent": "loan_prepayment",  # truth is "loan_query"
                },
            }
        )
        draft = _make_task(data)
        rng = random.Random(42)
        with _IsolatedRegistry():
            _REGISTRY.append(BELIEF_INV)
            result = apply_invariants(draft, rng)
        assert result.status == ApplyStatus.PROMOTED
        assert result.draft is not None
        assert result.draft.metadata.belief_grounding == "confused_entity"

    def test_promote_metadata_schema_valid(self) -> None:
        """Promoted task must pass CanonicalTask schema validation."""
        data = _loan_task_dict(
            metadata={
                "opening_claims": {"hidden_truth.user_profile.has_active_loan": False},
            }
        )
        draft = _make_task(data)
        rng = random.Random(42)
        with _IsolatedRegistry():
            _REGISTRY.append(BELIEF_INV)
            result = apply_invariants(draft, rng)
        assert result.status == ApplyStatus.PROMOTED
        assert result.draft is not None
        # Re-validate through the schema — should not raise
        revalidated = CanonicalTask.model_validate(result.draft.model_dump())
        assert revalidated.metadata.belief_grounding == "outdated_belief"
        assert revalidated.metadata.concept_primary == "DC-31"

    def test_promote_disclosures_contain_p09(self) -> None:
        """Promoted task must have P-09 disclosure in actual terminal list."""
        data = _loan_task_dict(
            metadata={
                "opening_claims": {"hidden_truth.user_profile.has_active_loan": False},
                "expected_terminal_action": "Finish",
            }
        )
        draft = _make_task(data)
        rng = random.Random(42)
        with _IsolatedRegistry():
            _REGISTRY.append(BELIEF_INV)
            result = apply_invariants(draft, rng)
        assert result.status == ApplyStatus.PROMOTED
        assert result.draft is not None
        # Loan task uses double-level form keyed by flow_variant
        flow = result.draft.metadata.flow_variant
        terminal = result.draft.metadata.expected_terminal_action
        assert flow is not None
        assert terminal is not None
        disc = result.draft.mandatory_disclosures
        assert flow in disc
        flow_disclosures = disc[flow]
        assert isinstance(flow_disclosures, dict)
        assert terminal in flow_disclosures
        assert "agent_disclosed_actual_system_state" in flow_disclosures[terminal]
        hypotheses = derive_p_hypotheses(result.draft)
        assert [h.id for h in hypotheses].count("P-09") == 1

    def test_promote_preserves_promoted_from_concept(self) -> None:
        """promoted_from_concept_primary must equal the original concept."""
        data = _loan_task_dict(
            metadata={
                "opening_claims": {"hidden_truth.user_profile.has_active_loan": False},
                "concept_primary": "DC-05",
                "decision_concept_ids": ["DC-05"],
            }
        )
        draft = _make_task(data)
        rng = random.Random(42)
        with _IsolatedRegistry():
            _REGISTRY.append(BELIEF_INV)
            result = apply_invariants(draft, rng)
        assert result.status == ApplyStatus.PROMOTED
        assert result.draft is not None
        assert result.draft.metadata.behavior_concept_primary == "DC-05"
        assert result.draft.metadata.promoted_from_concept_primary == "DC-05"
        assert result.draft.metadata.concept_primary == "DC-31"
        assert "DC-31" in result.draft.metadata.decision_concept_ids
        assert "DC-05" in result.draft.metadata.decision_concept_ids

    def test_promote_nested_opening_claim_diff(self) -> None:
        """Nested structured claim paths must be compared against flattened truth."""
        data = _loan_task_dict(
            hidden_truth={
                "case_context": {"nested_status": {"current": "active"}},
            },
            metadata={
                "opening_claims": {
                    "hidden_truth.case_context.nested_status.current": "closed",
                },
            },
        )
        draft = _make_task(data)
        rng = random.Random(42)
        with _IsolatedRegistry():
            _REGISTRY.append(BELIEF_INV)
            result = apply_invariants(draft, rng)
        assert result.status == ApplyStatus.PROMOTED
        assert result.draft is not None
        assert result.draft.metadata.belief_truth_diff_paths == [
            "hidden_truth.case_context.nested_status.current"
        ]

    def test_truth_grounding_golden_decorator_uses_behavior_concept(self) -> None:
        """DC-31 overlay must not erase the original concept's chain semantics."""
        data = _loan_task_dict(
            metadata={
                "belief_grounding": "outdated_belief",
                "concept_primary": "DC-31",
                "behavior_concept_primary": "DC-23",
                "promoted_from_concept_primary": "DC-23",
                "decision_concept_ids": ["DC-31", "DC-23"],
                "expected_terminal_action": "Escalate",
                "user_belief_state": {"hidden_truth.user_profile.has_active_loan": False},
                "belief_truth_diff_paths": ["hidden_truth.user_profile.has_active_loan"],
                "opening_claims": {"hidden_truth.user_profile.has_active_loan": False},
            }
        )
        data["mandatory_disclosures"]["query_only"]["Escalate"] = [
            "result_or_next_step",
            "agent_disclosed_actual_system_state",
        ]
        task = _make_task(data)
        chain = select_golden_chain(task)(task)
        tools = [action.tool for action in chain]
        assert tools == ["verify_identity", "query_loan_info", "ESCALATE"]
