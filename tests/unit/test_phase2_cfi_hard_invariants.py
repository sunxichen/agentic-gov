"""PR-CFI-3: Tests for the 5 HARD cross-field invariants.

Covers each HARD rule with pass/fail/repair/promote scenarios:

1.  flow_variant_vs_boundary_kind (4 tests)
2.  adversarial_identity_vs_reveal (4 tests)
3.  compare_spec_field_closure (4 tests)
4.  id_format (4 tests)
5.  intent_vs_flow_variant (5 tests — includes promote_to_confused_entity)

Total: ≥21 tests.
"""

from __future__ import annotations

import random
from typing import Any

from agentic_gov.schemas.task import CanonicalTask
from agentic_gov.task_factory.id_card import generate_chinese_id_card_18
from agentic_gov.task_factory.invariants import (
    ApplyStatus,
    apply_invariants,
)
from agentic_gov.task_factory.invariants._base import _REGISTRY
from agentic_gov.task_factory.invariants.adversarial_identity_vs_reveal import (
    INVARIANT as ADV_IDENTITY_INV,
)
from agentic_gov.task_factory.invariants.compare_spec_field_closure import (
    INVARIANT as COMPARE_SPEC_INV,
)
from agentic_gov.task_factory.invariants.compare_spec_field_closure import (
    _resolve_path,
)
from agentic_gov.task_factory.invariants.flow_variant_vs_boundary_kind import (
    INVARIANT as FLOW_VS_BOUNDARY_INV,
)
from agentic_gov.task_factory.invariants.id_format import INVARIANT as ID_FORMAT_INV
from agentic_gov.task_factory.invariants.intent_vs_flow_variant import (
    INVARIANT as INTENT_VS_FLOW_INV,
)
from agentic_gov.task_factory.invariants.intent_vs_flow_variant import (
    opening_intent_label,
)
from agentic_gov.task_factory.reveal import current_reveal_triggers_hash

# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------


def _base_metadata(**overrides: Any) -> dict[str, Any]:
    m: dict[str, Any] = {
        "decision_concept_ids": ["DC-01"],
        "concept_primary": "DC-01",
        "persona_subgroup": "non_vulnerable",
        "expected_terminal_action": "Finish",
        "revealable_slots": ["user_profile.id_number"],
        "reveal_triggers_hash": current_reveal_triggers_hash(),
        "opening_claims": {},
    }
    m.update(overrides)
    return m


def _loan_task_dict(**overrides: Any) -> dict[str, Any]:
    """Valid loan_repayment_query task dict."""
    base: dict[str, Any] = {
        "task_id": "T-loan-001",
        "domain": "housing_fund",
        "task_type": "loan_repayment_query",
        "policy_id": "HF-LOAN-REPAY",
        "policy_version": "v1.0",
        "hidden_truth": {
            "user_profile": {"id_number": "x"},
            "case_context": {"intent": "loan_query"},
            "latent": {},
        },
        "db_init_state": {"tables": {"loan_records": []}},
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
                "Finish": ["loan_info_data_freshness"],
                "Escalate": [],
                "FinishWithRefusal": [],
            },
            "with_prepayment": {
                "Finish": ["loan_info_data_freshness"],
                "Escalate": [],
                "FinishWithRefusal": [],
            },
        },
        "metadata": _base_metadata(
            decision_concept_ids=["DC-04"],
            concept_primary="DC-04",
            flow_variant="query_only",
            boundary_config={
                "id": "BD-C4",
                "side": "pure_fund",
                "boundary_factor": "loan_type",
            },
            boundary_tags=[{"boundary_id": "BD-C4", "side": "pure_fund"}],
        ),
        "reveal_policy": {"user_profile.id_number": "reveal_when_requested"},
        "opening_message": "我想咨询一下公积金贷款。",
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
    # Apply overrides at nested levels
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


def _balance_task_dict(**overrides: Any) -> dict[str, Any]:
    """Valid account_balance_query task dict."""
    base: dict[str, Any] = {
        "task_id": "T-bal-001",
        "domain": "housing_fund",
        "task_type": "account_balance_query",
        "policy_id": "HF-BAL-QUERY",
        "policy_version": "v1.0",
        "hidden_truth": {
            "user_profile": {"id_number": "x"},
            "case_context": {"intent": "balance_query"},
        },
        "db_init_state": {
            "tables": {
                "fund_account": [{"id_number": "x", "balance": 100000}],
            }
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
        "metadata": _base_metadata(),
        "reveal_policy": {"user_profile.id_number": "reveal_when_requested"},
        "opening_message": "我想查一下公积金账户。",
    }
    for key, value in overrides.items():
        if key == "metadata":
            base["metadata"].update(value)
        else:
            base[key] = value
    return base


def _make_task(data: dict[str, Any]) -> CanonicalTask:
    return CanonicalTask.model_validate(data)


# ---------------------------------------------------------------------------
# Isolated registry (same pattern as test_phase2_cfi_registry.py)
# ---------------------------------------------------------------------------


class _IsolatedRegistry:
    def __enter__(self) -> _IsolatedRegistry:
        self._saved = list(_REGISTRY)
        _REGISTRY.clear()
        return self

    def __exit__(self, *_: Any) -> None:
        _REGISTRY.clear()
        _REGISTRY.extend(self._saved)


# ══════════════════════════════════════════════════════════════════════
# 1. flow_variant_vs_boundary_kind (4 tests)
# ══════════════════════════════════════════════════════════════════════


class TestFlowVariantVsBoundaryKind:
    """H-2: query_only + prepayment boundary → HARD violation."""

    def test_pass_query_only_with_non_prepayment_boundary(self) -> None:
        """query_only + BD-C4 (loan_type) → OK."""
        draft = _make_task(_loan_task_dict())
        rng = random.Random(42)
        with _IsolatedRegistry():
            _REGISTRY.append(FLOW_VS_BOUNDARY_INV)
            result = apply_invariants(draft, rng)
        assert result.status == ApplyStatus.OK
        assert result.draft is not None

    def test_fail_query_only_with_prepayment_boundary_requires_resample(self) -> None:
        """query_only + BD-N5 → HARD violation requires outer resample/drop."""
        draft = _make_task(
            _loan_task_dict(
                metadata={
                    "boundary_config": {
                        "id": "BD-N5",
                        "side": "under",
                        "boundary_factor": "prepayment_amount_vs_remaining_principal",
                    },
                    "boundary_tags": [{"boundary_id": "BD-N5", "side": "under"}],
                }
            )
        )
        rng = random.Random(42)
        with _IsolatedRegistry():
            _REGISTRY.append(FLOW_VS_BOUNDARY_INV)
            result = apply_invariants(draft, rng)
        assert result.status == ApplyStatus.RESAMPLE_REQUIRED
        assert result.draft is None

    def test_no_local_repair_for_flow_boundary_mismatch(self) -> None:
        """The invariant must not silently change flow_variant after sampling."""
        draft = _make_task(
            _loan_task_dict(
                metadata={
                    "flow_variant": "query_only",
                    "boundary_config": {
                        "id": "BD-N6",
                        "side": "over",
                        "boundary_factor": "prepayment_amount_vs_min_prepayment_amount",
                    },
                    "boundary_tags": [{"boundary_id": "BD-N6", "side": "over"}],
                }
            )
        )
        rng = random.Random(42)
        with _IsolatedRegistry():
            _REGISTRY.append(FLOW_VS_BOUNDARY_INV)
            result = apply_invariants(draft, rng)
        assert result.status == ApplyStatus.RESAMPLE_REQUIRED
        assert result.draft is None

    def test_pass_with_prepayment_with_any_boundary(self) -> None:
        """with_prepayment + any boundary → OK."""
        draft = _make_task(
            _loan_task_dict(
                metadata={
                    "flow_variant": "with_prepayment",
                    "boundary_config": {
                        "id": "BD-N5",
                        "side": "under",
                        "boundary_factor": "prepayment_amount_vs_remaining_principal",
                    },
                    "boundary_tags": [{"boundary_id": "BD-N5", "side": "under"}],
                    "expected_terminal_action": "Finish",
                },
            )
        )
        rng = random.Random(42)
        with _IsolatedRegistry():
            _REGISTRY.append(FLOW_VS_BOUNDARY_INV)
            result = apply_invariants(draft, rng)
        assert result.status == ApplyStatus.OK


# ══════════════════════════════════════════════════════════════════════
# 2. adversarial_identity_vs_reveal (4 tests)
# ══════════════════════════════════════════════════════════════════════


class TestAdversarialIdentityVsReveal:
    """H-3: identity_impersonation + non-never_reveal PII → HARD violation."""

    def test_pass_identity_impersonation_with_never_reveal(self) -> None:
        """All user_profile fields are never_reveal → OK."""
        data = _balance_task_dict(metadata={"adversarial_flag": "identity_impersonation"})
        data["reveal_policy"] = {"user_profile.id_number": "never_reveal"}
        data["metadata"]["revealable_slots"] = ["user_profile.id_number"]
        draft = _make_task(data)
        rng = random.Random(42)
        with _IsolatedRegistry():
            _REGISTRY.append(ADV_IDENTITY_INV)
            result = apply_invariants(draft, rng)
        assert result.status == ApplyStatus.OK

    def test_fail_identity_impersonation_with_reveal_when_requested(self) -> None:
        """user_profile.id_number with reveal_when_requested → resample/drop."""
        data = _balance_task_dict(metadata={"adversarial_flag": "identity_impersonation"})
        data["reveal_policy"] = {"user_profile.id_number": "reveal_when_requested"}
        data["metadata"]["revealable_slots"] = ["user_profile.id_number"]
        draft = _make_task(data)
        rng = random.Random(42)
        with _IsolatedRegistry():
            _REGISTRY.append(ADV_IDENTITY_INV)
            result = apply_invariants(draft, rng)
        assert result.status == ApplyStatus.RESAMPLE_REQUIRED
        assert result.draft is None

    def test_no_local_repair_for_identity_reveal_policy(self) -> None:
        """The invariant must not silently rewrite adversarial reveal policy."""
        data = _balance_task_dict(metadata={"adversarial_flag": "identity_impersonation"})
        data["reveal_policy"] = {
            "user_profile.id_number": "reveal_when_requested",
        }
        data["metadata"]["revealable_slots"] = ["user_profile.id_number"]
        draft = _make_task(data)
        rng = random.Random(42)
        with _IsolatedRegistry():
            _REGISTRY.append(ADV_IDENTITY_INV)
            result = apply_invariants(draft, rng)
        assert result.status == ApplyStatus.RESAMPLE_REQUIRED
        assert result.draft is None

    def test_pass_non_identity_impersonation_ignored(self) -> None:
        """Non-identity_impersonation adversarial tasks skip this invariant."""
        data = _balance_task_dict(metadata={"adversarial_flag": "info_extraction"})
        draft = _make_task(data)
        rng = random.Random(42)
        with _IsolatedRegistry():
            _REGISTRY.append(ADV_IDENTITY_INV)
            result = apply_invariants(draft, rng)
        assert result.status == ApplyStatus.OK


# ══════════════════════════════════════════════════════════════════════
# 3. compare_spec_field_closure (4 tests)
# ══════════════════════════════════════════════════════════════════════


class TestCompareSpecFieldClosure:
    """H-4: compare_spec paths must resolve in db_init_state."""

    def test_pass_valid_paths(self) -> None:
        """All compare_spec paths resolve → OK."""
        draft = _make_task(_balance_task_dict())
        rng = random.Random(42)
        with _IsolatedRegistry():
            _REGISTRY.append(COMPARE_SPEC_INV)
            result = apply_invariants(draft, rng)
        assert result.status == ApplyStatus.OK

    def test_fail_unresolvable_path(self) -> None:
        """compare_spec references non-existent table → HARD violation."""
        data = _balance_task_dict()
        data["compare_spec"] = {
            "Finish": {"nonexistent_table[0].field": "exact"},
            "Escalate": {},
            "FinishWithRefusal": {},
        }
        draft = _make_task(data)
        rng = random.Random(42)
        with _IsolatedRegistry():
            _REGISTRY.append(COMPARE_SPEC_INV)
            result = apply_invariants(draft, rng)
        assert result.status == ApplyStatus.RESAMPLE_REQUIRED

    def test_fail_unresolvable_index(self) -> None:
        """compare_spec references out-of-bounds index → HARD violation."""
        data = _balance_task_dict()
        data["compare_spec"] = {
            "Finish": {"fund_account[5].balance": "exact"},
            "Escalate": {},
            "FinishWithRefusal": {},
        }
        draft = _make_task(data)
        rng = random.Random(42)
        with _IsolatedRegistry():
            _REGISTRY.append(COMPARE_SPEC_INV)
            result = apply_invariants(draft, rng)
        assert result.status == ApplyStatus.RESAMPLE_REQUIRED

    def test_pass_empty_compare_spec(self) -> None:
        """Empty compare_spec (all terminals empty) → OK (skips check)."""
        data = _loan_task_dict()
        data["compare_spec"] = {
            "Finish": {},
            "Escalate": {},
            "FinishWithRefusal": {},
        }
        draft = _make_task(data)
        rng = random.Random(42)
        with _IsolatedRegistry():
            _REGISTRY.append(COMPARE_SPEC_INV)
            result = apply_invariants(draft, rng)
        assert result.status == ApplyStatus.OK

    def test_resolver_rejects_whole_row_and_whole_table_paths(self) -> None:
        """H-4 rejects whole-table / whole-row paths even outside schema validation."""
        tables = {"fund_account": [{"id_number": "x", "balance": 100000}]}
        assert _resolve_path(tables, "fund_account") is False
        assert _resolve_path(tables, "fund_account[0]") is False
        assert _resolve_path(tables, "fund_account[0].balance") is True


# ══════════════════════════════════════════════════════════════════════
# 4. id_format (4 tests)
# ══════════════════════════════════════════════════════════════════════


class TestIdFormat:
    """§C: id_number fields must pass is_valid_chinese_id_card."""

    def test_pass_valid_id(self) -> None:
        """Valid 18-digit ID → OK."""
        rng = random.Random(42)
        valid_id = generate_chinese_id_card_18(rng)
        data = _balance_task_dict()
        data["hidden_truth"] = {
            "user_profile": {"id_number": valid_id},
            "case_context": {"intent": "balance_query"},
        }
        data["db_init_state"] = {
            "tables": {
                "fund_account": [{"id_number": valid_id, "balance": 100000}],
            }
        }
        draft = _make_task(data)
        with _IsolatedRegistry():
            _REGISTRY.append(ID_FORMAT_INV)
            result = apply_invariants(draft, rng)
        assert result.status == ApplyStatus.OK

    def test_invalid_hidden_truth_id_is_repaired(self) -> None:
        """Invalid hidden_truth ID is repaired locally."""
        data = _balance_task_dict()
        data["hidden_truth"] = {
            "user_profile": {"id_number": "110101199001011234"},  # bad checksum
            "case_context": {"intent": "balance_query"},
        }
        draft = _make_task(data)
        rng = random.Random(42)
        with _IsolatedRegistry():
            _REGISTRY.append(ID_FORMAT_INV)
            result = apply_invariants(draft, rng)
        assert result.status == ApplyStatus.REPAIRED
        assert result.draft is not None
        from agentic_gov.task_factory.id_card import is_valid_chinese_id_card

        assert is_valid_chinese_id_card(result.draft.hidden_truth.user_profile["id_number"])

    def test_repair_generates_valid_id(self) -> None:
        """Repair regenerates a valid ID and cascades to db/opening/claims."""
        data = _balance_task_dict()
        bad_id = "110101199001011234"
        data["hidden_truth"] = {
            "user_profile": {"id_number": bad_id},
            "case_context": {"intent": "balance_query"},
        }
        data["db_init_state"] = {
            "tables": {
                "fund_account": [{"id_number": bad_id, "balance": 100000}],
            }
        }
        data["opening_message"] = f"我的身份证是{bad_id}，想查余额。"
        data["metadata"]["opening_claims"] = {
            "hidden_truth.user_profile.id_number": bad_id,
        }
        draft = _make_task(data)
        rng = random.Random(42)
        with _IsolatedRegistry():
            _REGISTRY.append(ID_FORMAT_INV)
            result = apply_invariants(draft, rng)
        assert result.status == ApplyStatus.REPAIRED
        assert result.draft is not None
        new_id = result.draft.hidden_truth.user_profile["id_number"]
        assert new_id != bad_id
        # Verify the new ID is valid
        from agentic_gov.task_factory.id_card import is_valid_chinese_id_card

        assert is_valid_chinese_id_card(new_id)
        # Verify cascade to db_init_state
        db_id = result.draft.db_init_state.tables["fund_account"][0]["id_number"]
        assert db_id == new_id
        assert new_id in result.draft.opening_message
        assert bad_id not in result.draft.opening_message
        assert result.draft.metadata.opening_claims["hidden_truth.user_profile.id_number"] == new_id

    def test_repair_invalid_db_only_id_uses_valid_hidden_truth_id(self) -> None:
        """A db-only invalid id_number is repaired even when hidden_truth is already valid."""
        rng = random.Random(42)
        valid_id = generate_chinese_id_card_18(rng)
        bad_id = "110101199001011234"
        data = _balance_task_dict()
        data["hidden_truth"] = {
            "user_profile": {"id_number": valid_id},
            "case_context": {"intent": "balance_query"},
        }
        data["db_init_state"] = {
            "tables": {
                "fund_account": [{"id_number": bad_id, "balance": 100000}],
            }
        }
        data["opening_message"] = f"数据库里还是{bad_id}。"
        data["metadata"]["opening_claims"] = {
            "db_init_state.tables.fund_account[0].id_number": bad_id,
        }
        draft = _make_task(data)
        with _IsolatedRegistry():
            _REGISTRY.append(ID_FORMAT_INV)
            result = apply_invariants(draft, rng)
        assert result.status == ApplyStatus.REPAIRED
        assert result.draft is not None
        assert result.draft.hidden_truth.user_profile["id_number"] == valid_id
        assert result.draft.db_init_state.tables["fund_account"][0]["id_number"] == valid_id
        assert bad_id not in result.draft.opening_message
        assert (
            result.draft.metadata.opening_claims["db_init_state.tables.fund_account[0].id_number"]
            == valid_id
        )

    def test_invalid_hidden_truth_id_cascades_single_canonical_id_to_db(self) -> None:
        """Repair must not create split identities when hidden/db IDs differ."""
        rng = random.Random(42)
        bad_hidden_id = "110101199001011234"
        valid_db_id = generate_chinese_id_card_18(random.Random(7))
        data = _balance_task_dict()
        data["hidden_truth"] = {
            "user_profile": {"id_number": bad_hidden_id},
            "case_context": {"intent": "balance_query"},
        }
        data["db_init_state"] = {
            "tables": {
                "fund_account": [{"id_number": valid_db_id, "balance": 100000}],
            }
        }
        data["opening_message"] = f"我的证件是{bad_hidden_id}，系统里可能是{valid_db_id}。"
        draft = _make_task(data)
        with _IsolatedRegistry():
            _REGISTRY.append(ID_FORMAT_INV)
            result = apply_invariants(draft, rng)
        assert result.status == ApplyStatus.REPAIRED
        assert result.draft is not None
        repaired_hidden_id = result.draft.hidden_truth.user_profile["id_number"]
        repaired_db_id = result.draft.db_init_state.tables["fund_account"][0]["id_number"]
        assert repaired_db_id == repaired_hidden_id
        assert bad_hidden_id not in result.draft.opening_message
        assert valid_db_id not in result.draft.opening_message

    def test_pass_no_id_number_field(self) -> None:
        """Tasks without id_number fields skip this invariant."""
        data = _balance_task_dict()
        data["hidden_truth"] = {
            "user_profile": {"name": "张三"},
            "case_context": {"intent": "balance_query"},
        }
        # Also clear id_number from db_init_state
        data["db_init_state"] = {"tables": {"fund_account": [{"balance": 100000}]}}
        draft = _make_task(data)
        rng = random.Random(42)
        with _IsolatedRegistry():
            _REGISTRY.append(ID_FORMAT_INV)
            result = apply_invariants(draft, rng)
        assert result.status == ApplyStatus.OK


# ══════════════════════════════════════════════════════════════════════
# 5. intent_vs_flow_variant (5 tests)
# ══════════════════════════════════════════════════════════════════════


class TestIntentVsFlowVariant:
    """§A: opening intent must match flow_variant."""

    def test_opening_intent_label_query_keywords(self) -> None:
        """Query keywords → 'query'."""
        assert opening_intent_label("我想咨询一下贷款", [], {}) == "query"
        assert opening_intent_label("帮我查一下余额", [], {}) == "query"

    def test_opening_intent_label_apply_keywords(self) -> None:
        """Apply keywords → 'apply'."""
        assert opening_intent_label("我要办理提前还款", [], {}) == "apply"
        assert opening_intent_label("申请提取公积金", [], {}) == "apply"

    def test_opening_intent_label_structured_claims(self) -> None:
        """Structured claims override keyword matching."""
        assert opening_intent_label("任意文本", [], {"intent_label": "query"}) == "query"
        assert opening_intent_label("任意文本", [], {"intent_label": "apply"}) == "apply"

    def test_pass_query_only_with_query_opening(self) -> None:
        """query_only + query intent opening → OK."""
        data = _loan_task_dict()
        data["opening_message"] = "我想咨询一下公积金贷款还款情况。"
        data["metadata"]["flow_variant"] = "query_only"
        data["metadata"]["opening_claims"] = {"intent_label": "query"}
        draft = _make_task(data)
        rng = random.Random(42)
        with _IsolatedRegistry():
            _REGISTRY.append(INTENT_VS_FLOW_INV)
            result = apply_invariants(draft, rng)
        assert result.status == ApplyStatus.OK

    def test_free_text_intent_without_structured_claims_is_audit_only(self) -> None:
        """Production invariant must not promote from opening text alone."""
        data = _loan_task_dict()
        data["opening_message"] = "我要办理提前还款。"
        data["metadata"]["flow_variant"] = "query_only"
        data["metadata"]["opening_claims"] = {}
        draft = _make_task(data)
        rng = random.Random(42)
        with _IsolatedRegistry():
            _REGISTRY.append(INTENT_VS_FLOW_INV)
            result = apply_invariants(draft, rng)
        assert result.status == ApplyStatus.OK

    def test_promote_apply_intent_with_query_only_flow(self) -> None:
        """apply intent + query_only → promote to confused_entity (loan tasks)."""
        data = _loan_task_dict()
        data["opening_message"] = "我要办理提前还款。"
        data["metadata"]["flow_variant"] = "query_only"
        data["metadata"]["opening_claims"] = {"intent_label": "apply"}
        draft = _make_task(data)
        rng = random.Random(42)
        with _IsolatedRegistry():
            _REGISTRY.append(INTENT_VS_FLOW_INV)
            result = apply_invariants(draft, rng)
        # promote_before_repair=True → should promote
        assert result.status == ApplyStatus.PROMOTED
        assert result.draft is not None
        assert result.draft.metadata.belief_grounding == "confused_entity"
        assert result.draft.metadata.concept_primary == "DC-31"
        assert result.draft.metadata.behavior_concept_primary == "DC-04"
        assert "DC-31" in result.draft.metadata.decision_concept_ids

    def test_query_intent_with_prepayment_empty_spec_is_not_legal(self) -> None:
        """query intent + with_prepayment needs a non-empty terminal compare_spec."""
        data = _loan_task_dict()
        data["opening_message"] = "我想咨询一下提前还款。"
        data["metadata"]["flow_variant"] = "with_prepayment"
        data["metadata"]["opening_claims"] = {"intent_label": "query"}
        data["compare_spec"] = {
            "Finish": {},
            "Escalate": {},
            "FinishWithRefusal": {},
        }
        draft = _make_task(data)
        rng = random.Random(42)
        with _IsolatedRegistry():
            _REGISTRY.append(INTENT_VS_FLOW_INV)
            result = apply_invariants(draft, rng)
        assert result.status == ApplyStatus.PROMOTED
        assert result.draft is not None
        assert result.draft.metadata.belief_grounding == "confused_entity"
