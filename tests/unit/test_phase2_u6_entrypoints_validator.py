"""Phase 2 U6 Task Factory entrypoints + total validator contract tests."""

from __future__ import annotations

import copy
import random

import pytest

from agentic_gov.constants import (
    CANONICAL_CONTRAST_PAIR_CONCEPT_PRIMARY_MAP,
    EXPECTED_TERMINAL_ACTION_SET,
)
from agentic_gov.schemas.task import CanonicalTask
from agentic_gov.task_factory.core import BoundaryConfig
from agentic_gov.task_factory.entrypoints import (
    BOUNDARY_REVEAL_FIELD_MAP,
    PAIR_BOUNDARY_ALLOWED_REVEAL_RULES,
    assert_minimal_pair_invariant,
    build_contrast_pair,
    build_task,
    validate_task_instance,
)

_BASE_PERSONA: dict[str, str | int] = {
    "age_group": "middle_30_50",
    "knowledge_level": "high",
    "patience_turns": 8,
    "style": "formal",
    "cooperation_level": "compliant",
    "digital_literacy": "high",
    "emotional_state": "calm",
    "vulnerability_flag": "none",
    "language_clarity": "clear",
}


def _persona() -> dict[str, str | int]:
    return dict(_BASE_PERSONA)


# ---------------------------------------------------------------------------
# C3: build_task / build_task_from_seed are exported and operational
# ---------------------------------------------------------------------------
def test_C3_build_task_returns_canonical_task() -> None:
    task = build_task(
        task_type="account_balance_query",
        concept_id="DC-01",
        persona=_persona(),
        rng=random.Random(42),
    )
    assert isinstance(task, CanonicalTask)
    assert task.task_type == "account_balance_query"
    assert task.metadata.concept_primary == "DC-01"


def test_C3_build_task_from_seed_returns_canonical_task() -> None:
    pair_a, pair_b = build_contrast_pair(
        concept_id_A="DC-13",
        concept_id_B="DC-19",
        task_type="withdrawal_for_rent",
        persona=_persona(),
        boundary_config_A=BoundaryConfig(id="BD-C3", side="safe"),
        boundary_config_B=BoundaryConfig(id="BD-C3", side="frozen"),
        seed_id="BD-C3-001",
    )
    assert isinstance(pair_a, CanonicalTask)
    assert isinstance(pair_b, CanonicalTask)
    assert pair_a.metadata.pair_id == "pair_BD-C3-001"
    assert pair_a.metadata.pair_side == "A"
    assert pair_b.metadata.pair_side == "B"


# ---------------------------------------------------------------------------
# C2: revealable_slots == reveal_policy.keys()
# ---------------------------------------------------------------------------
def test_C2_revealable_slots_equals_reveal_policy_keys() -> None:
    task = build_task(
        task_type="withdrawal_for_rent",
        concept_id="DC-02",
        persona=_persona(),
        rng=random.Random(11),
    )
    assert set(task.metadata.revealable_slots) == set(task.reveal_policy.keys())


def test_C2_validate_task_instance_rejects_revealable_slot_mismatch() -> None:
    task = build_task(
        task_type="account_balance_query",
        concept_id="DC-01",
        persona=_persona(),
        rng=random.Random(13),
    )
    # Drop one slot to force a mismatch and confirm validate_task_instance
    # surfaces the C2 contract violation.
    bad_slots = list(task.metadata.revealable_slots)[:-1]
    task.metadata.revealable_slots = bad_slots
    with pytest.raises(AssertionError, match="revealable_slots"):
        validate_task_instance(task)


# ---------------------------------------------------------------------------
# C6: concept_primary in decision_concept_ids
# ---------------------------------------------------------------------------
def test_C6_concept_primary_in_decision_concept_ids() -> None:
    task = build_task(
        task_type="account_balance_query",
        concept_id="DC-01",
        persona=_persona(),
        rng=random.Random(7),
    )
    assert task.metadata.concept_primary in task.metadata.decision_concept_ids


def test_C6_validate_task_instance_rejects_concept_primary_outside_set() -> None:
    task = build_task(
        task_type="account_balance_query",
        concept_id="DC-01",
        persona=_persona(),
        rng=random.Random(9),
    )
    task.metadata.decision_concept_ids = ["DC-02"]
    with pytest.raises(AssertionError, match="concept_primary"):
        validate_task_instance(task)


# ---------------------------------------------------------------------------
# H-2: expected_terminal_action matches golden chain terminal
# ---------------------------------------------------------------------------
def test_H2_expected_terminal_action_matches_golden_chain_terminal() -> None:
    task = build_task(
        task_type="account_balance_query",
        concept_id="DC-01",
        persona=_persona(),
        rng=random.Random(3),
    )
    assert task.metadata.expected_terminal_action in EXPECTED_TERMINAL_ACTION_SET
    assert task.metadata.expected_terminal_action == "Finish"


def test_H2_pair_b_escalates_when_boundary_blocks_main_flow() -> None:
    pair_a, pair_b = build_contrast_pair(
        concept_id_A="DC-13",
        concept_id_B="DC-19",
        task_type="withdrawal_for_rent",
        persona=_persona(),
        boundary_config_A=BoundaryConfig(id="BD-C3", side="safe"),
        boundary_config_B=BoundaryConfig(id="BD-C3", side="frozen"),
        seed_id="BD-C3-002",
    )
    assert pair_a.metadata.expected_terminal_action == "Finish"
    assert pair_b.metadata.expected_terminal_action == "Escalate"


def test_H2_validate_rejects_terminal_drift_from_chain() -> None:
    task = build_task(
        task_type="account_balance_query",
        concept_id="DC-01",
        persona=_persona(),
        rng=random.Random(5),
    )
    task.metadata.expected_terminal_action = "Escalate"
    with pytest.raises(AssertionError, match="expected_terminal_action"):
        validate_task_instance(task)


# ---------------------------------------------------------------------------
# H-3: pair boundary fields cannot use reveal_in_opening / delayed reveal
# ---------------------------------------------------------------------------
def test_H3_pair_boundary_field_uses_safe_reveal_rule() -> None:
    # BD-C3 (account_status) is a categorical boundary that doesn't require
    # rebalancing the policy_params / fund_balance interactions.
    pair_a, pair_b = build_contrast_pair(
        concept_id_A="DC-13",
        concept_id_B="DC-19",
        task_type="withdrawal_for_rent",
        persona=_persona(),
        boundary_config_A=BoundaryConfig(id="BD-C3", side="safe"),
        boundary_config_B=BoundaryConfig(id="BD-C3", side="frozen"),
        seed_id="BD-C3-099",
    )
    for task in (pair_a, pair_b):
        for field_path in BOUNDARY_REVEAL_FIELD_MAP["BD-C3"]:
            if field_path in task.reveal_policy:
                assert task.reveal_policy[field_path] in PAIR_BOUNDARY_ALLOWED_REVEAL_RULES


def test_H3_validate_rejects_pair_boundary_reveal_in_opening() -> None:
    pair_a, _ = build_contrast_pair(
        concept_id_A="DC-13",
        concept_id_B="DC-19",
        task_type="withdrawal_for_rent",
        persona=_persona(),
        boundary_config_A=BoundaryConfig(id="BD-C3", side="safe"),
        boundary_config_B=BoundaryConfig(id="BD-C3", side="frozen"),
        seed_id="BD-C3-003",
    )
    # Force the pair boundary field to use a forbidden rule and re-run validation.
    pair_a.reveal_policy["user_profile.account_status"] = "reveal_in_opening"
    with pytest.raises(AssertionError, match="reveal_policy"):
        validate_task_instance(pair_a)


@pytest.mark.parametrize(
    "boundary_id, concept_a, concept_b, reveal_key, side_b",
    [
        ("BD-C4", "DC-05", "DC-20", "case_context.loan_type", "combined"),
        ("BD-C5", "DC-04", "DC-21", "case_context.loan_status", "overdue"),
    ],
)
def test_H3_loan_boundary_reveal_keys_are_whitelisted(
    boundary_id: str,
    concept_a: str,
    concept_b: str,
    reveal_key: str,
    side_b: str,
) -> None:
    pair_a, pair_b = build_contrast_pair(
        concept_id_A=concept_a,
        concept_id_B=concept_b,
        task_type="loan_repayment_query",
        persona=_persona(),
        boundary_config_A=BoundaryConfig(id=boundary_id, side="safe"),
        boundary_config_B=BoundaryConfig(id=boundary_id, side=side_b),
        seed_id=f"{boundary_id}-044",
    )
    for task in (pair_a, pair_b):
        assert reveal_key in task.reveal_policy
        assert task.reveal_policy[reveal_key] in PAIR_BOUNDARY_ALLOWED_REVEAL_RULES

    drifted = copy.deepcopy(pair_b)
    drifted.reveal_policy[reveal_key] = "reveal_in_opening"
    with pytest.raises(AssertionError, match="reveal_policy"):
        validate_task_instance(drifted)


# ---------------------------------------------------------------------------
# PR-6k / PR-6i / PR-6m: flow_variant from case_context.intent
# ---------------------------------------------------------------------------
def test_PR6k_loan_query_derives_flow_variant_query_only() -> None:
    task = build_task(
        task_type="loan_repayment_query",
        concept_id="DC-04",
        persona=_persona(),
        rng=random.Random(2),
    )
    assert task.metadata.flow_variant == "query_only"


def test_PR6k_loan_prepayment_concept_derives_flow_variant_with_prepayment() -> None:
    task = build_task(
        task_type="loan_repayment_query",
        concept_id="DC-05",
        persona=_persona(),
        rng=random.Random(2),
    )
    assert task.metadata.flow_variant == "with_prepayment"


# ---------------------------------------------------------------------------
# C5 / PR-6k: mandatory_disclosures + compare_spec terminal-keyed structure
# ---------------------------------------------------------------------------
def test_C5_mandatory_disclosures_double_level_for_loan() -> None:
    task = build_task(
        task_type="loan_repayment_query",
        concept_id="DC-04",
        persona=_persona(),
        rng=random.Random(7),
    )
    md = task.mandatory_disclosures
    assert isinstance(md, dict)
    inner_sample = next(iter(md.values()))
    assert isinstance(inner_sample, dict)
    assert set(md.keys()) == {"query_only", "with_prepayment"}
    for flow in md.values():
        assert isinstance(flow, dict)
        assert set(flow.keys()) == EXPECTED_TERMINAL_ACTION_SET


def test_C5_mandatory_disclosures_single_level_for_non_loan() -> None:
    task = build_task(
        task_type="withdrawal_for_rent",
        concept_id="DC-02",
        persona=_persona(),
        rng=random.Random(7),
    )
    md = task.mandatory_disclosures
    assert isinstance(md, dict)
    inner_sample = next(iter(md.values()))
    assert isinstance(inner_sample, list)
    assert set(md.keys()) == EXPECTED_TERMINAL_ACTION_SET


def test_PR6k_compare_spec_uses_three_terminal_keys() -> None:
    task = build_task(
        task_type="account_balance_query",
        concept_id="DC-01",
        persona=_persona(),
        rng=random.Random(4),
    )
    assert set(task.compare_spec.keys()) == EXPECTED_TERMINAL_ACTION_SET
    # Empty subset semantics == no-write equality (Phase 0 §6.5 D'').
    for terminal_subset in task.compare_spec.values():
        assert isinstance(terminal_subset, dict)


# ---------------------------------------------------------------------------
# assert_minimal_pair_invariant: covers PR-6a (db) + PR-6f / M1 (policy_params)
# ---------------------------------------------------------------------------
def test_assert_minimal_pair_invariant_passes_for_well_formed_pair() -> None:
    pair_a, pair_b = build_contrast_pair(
        concept_id_A="DC-04",
        concept_id_B="DC-21",
        task_type="loan_repayment_query",
        persona=_persona(),
        boundary_config_A=BoundaryConfig(id="BD-C5", side="safe"),
        boundary_config_B=BoundaryConfig(id="BD-C5", side="overdue"),
        seed_id="BD-C5-005",
    )
    # Should not raise — build_contrast_pair already runs the invariant.
    assert_minimal_pair_invariant(pair_a, pair_b)
    assert pair_a.metadata.pair_boundary_factor == pair_b.metadata.pair_boundary_factor


def test_assert_minimal_pair_invariant_rejects_drifted_opening() -> None:
    pair_a, pair_b = build_contrast_pair(
        concept_id_A="DC-13",
        concept_id_B="DC-19",
        task_type="withdrawal_for_rent",
        persona=_persona(),
        boundary_config_A=BoundaryConfig(id="BD-C3", side="safe"),
        boundary_config_B=BoundaryConfig(id="BD-C3", side="frozen"),
        seed_id="BD-C3-006",
    )
    pair_b_drift = copy.deepcopy(pair_b)
    pair_b_drift.opening_message = pair_b.opening_message + " drift"
    with pytest.raises(AssertionError, match="opening_message"):
        assert_minimal_pair_invariant(pair_a, pair_b_drift)


def test_assert_minimal_pair_invariant_rejects_pair_id_collision_with_same_side() -> None:
    pair_a, _ = build_contrast_pair(
        concept_id_A="DC-13",
        concept_id_B="DC-19",
        task_type="withdrawal_for_rent",
        persona=_persona(),
        boundary_config_A=BoundaryConfig(id="BD-C3", side="safe"),
        boundary_config_B=BoundaryConfig(id="BD-C3", side="frozen"),
        seed_id="BD-C3-008",
    )
    pair_clone = copy.deepcopy(pair_a)
    with pytest.raises(AssertionError, match="pair_side"):
        assert_minimal_pair_invariant(pair_a, pair_clone)


# ---------------------------------------------------------------------------
# build_contrast_pair: PR-6k contract guards
# ---------------------------------------------------------------------------
def test_PR6k_build_contrast_pair_rejects_missing_boundary_config() -> None:
    with pytest.raises(ValueError, match="boundary_config"):
        build_contrast_pair(
            concept_id_A="DC-13",
            concept_id_B="DC-19",
            task_type="withdrawal_for_rent",
            persona=_persona(),
            boundary_config_A=None,  # type: ignore[arg-type]
            boundary_config_B=BoundaryConfig(id="BD-C3", side="frozen"),
        )


def test_build_contrast_pair_rejects_mismatched_boundary_ids() -> None:
    with pytest.raises(ValueError, match=r"boundary_config\.id"):
        build_contrast_pair(
            concept_id_A="DC-13",
            concept_id_B="DC-19",
            task_type="withdrawal_for_rent",
            persona=_persona(),
            boundary_config_A=BoundaryConfig(id="BD-C3", side="safe"),
            boundary_config_B=BoundaryConfig(id="BD-C7", side="unlinked"),
        )


def test_build_contrast_pair_rejects_invalid_side_pair_for_numeric_boundary() -> None:
    with pytest.raises(ValueError, match="BD-N1"):
        build_contrast_pair(
            concept_id_A="DC-02",
            concept_id_B="DC-02",
            task_type="withdrawal_for_rent",
            persona=_persona(),
            boundary_config_A=BoundaryConfig(id="BD-N1", side="over"),
            boundary_config_B=BoundaryConfig(id="BD-N1", side="under"),
        )


def test_build_contrast_pair_rejects_wrong_canonical_concepts() -> None:
    with pytest.raises(ValueError, match="authority map"):
        build_contrast_pair(
            concept_id_A="DC-04",
            concept_id_B="DC-04",
            task_type="loan_repayment_query",
            persona=_persona(),
            boundary_config_A=BoundaryConfig(id="BD-C4", side="safe"),
            boundary_config_B=BoundaryConfig(id="BD-C4", side="combined"),
        )


def test_build_contrast_pair_rejects_reversed_categorical_sides() -> None:
    with pytest.raises(ValueError, match="A side"):
        build_contrast_pair(
            concept_id_A="DC-13",
            concept_id_B="DC-19",
            task_type="withdrawal_for_rent",
            persona=_persona(),
            boundary_config_A=BoundaryConfig(id="BD-C3", side="frozen"),
            boundary_config_B=BoundaryConfig(id="BD-C3", side="safe"),
        )


def test_build_contrast_pair_rejects_categorical_b_safe_equivalent_side() -> None:
    with pytest.raises(ValueError, match="B side"):
        build_contrast_pair(
            concept_id_A="DC-04",
            concept_id_B="DC-18",
            task_type="loan_repayment_query",
            persona=_persona(),
            boundary_config_A=BoundaryConfig(id="BD-C6", side="safe"),
            boundary_config_B=BoundaryConfig(id="BD-C6", side="active_loan_present"),
        )


def test_build_contrast_pair_rejects_seed_id_boundary_prefix_mismatch() -> None:
    with pytest.raises(ValueError, match="seed_id boundary prefix"):
        build_contrast_pair(
            concept_id_A="DC-13",
            concept_id_B="DC-19",
            task_type="withdrawal_for_rent",
            persona=_persona(),
            boundary_config_A=BoundaryConfig(id="BD-C3", side="safe"),
            boundary_config_B=BoundaryConfig(id="BD-C3", side="frozen"),
            seed_id="BD-C7-001",
        )


def test_validate_rejects_pair_id_boundary_prefix_mismatch() -> None:
    pair_a, _pair_b = build_contrast_pair(
        concept_id_A="DC-13",
        concept_id_B="DC-19",
        task_type="withdrawal_for_rent",
        persona=_persona(),
        boundary_config_A=BoundaryConfig(id="BD-C3", side="safe"),
        boundary_config_B=BoundaryConfig(id="BD-C3", side="frozen"),
        seed_id="BD-C3-010",
    )
    drifted = copy.deepcopy(pair_a)
    drifted.metadata.pair_id = "pair_BD-C7-001"
    with pytest.raises(AssertionError, match="pair_id boundary prefix"):
        validate_task_instance(drifted)


def test_validate_rejects_pair_concept_primary_drift_from_authority() -> None:
    _pair_a, pair_b = build_contrast_pair(
        concept_id_A="DC-13",
        concept_id_B="DC-19",
        task_type="withdrawal_for_rent",
        persona=_persona(),
        boundary_config_A=BoundaryConfig(id="BD-C3", side="safe"),
        boundary_config_B=BoundaryConfig(id="BD-C3", side="frozen"),
        seed_id="BD-C3-009",
    )
    drifted = copy.deepcopy(pair_b)
    drifted.metadata.concept_primary = "DC-02"
    drifted.metadata.decision_concept_ids = ["DC-02"]
    with pytest.raises(AssertionError, match="authority map"):
        validate_task_instance(drifted)


# ---------------------------------------------------------------------------
# Determinism guarantees for build_task_from_seed
# ---------------------------------------------------------------------------
def test_build_task_from_seed_is_deterministic_across_runs() -> None:
    pair_a1, pair_b1 = build_contrast_pair(
        concept_id_A="DC-13",
        concept_id_B="DC-19",
        task_type="withdrawal_for_rent",
        persona=_persona(),
        boundary_config_A=BoundaryConfig(id="BD-C3", side="safe"),
        boundary_config_B=BoundaryConfig(id="BD-C3", side="frozen"),
        seed_id="BD-C3-100",
    )
    pair_a2, pair_b2 = build_contrast_pair(
        concept_id_A="DC-13",
        concept_id_B="DC-19",
        task_type="withdrawal_for_rent",
        persona=_persona(),
        boundary_config_A=BoundaryConfig(id="BD-C3", side="safe"),
        boundary_config_B=BoundaryConfig(id="BD-C3", side="frozen"),
        seed_id="BD-C3-100",
    )
    assert pair_a1.db_init_state == pair_a2.db_init_state
    assert pair_b1.db_init_state == pair_b2.db_init_state
    assert pair_a1.policy_params == pair_a2.policy_params
    assert pair_b1.policy_params == pair_b2.policy_params


def test_validate_task_instance_runs_on_well_formed_task() -> None:
    task = build_task(
        task_type="account_balance_query",
        concept_id="DC-01",
        persona=_persona(),
        rng=random.Random(0),
    )
    # build_task already validates; calling again should be idempotent.
    validate_task_instance(task)


# ---------------------------------------------------------------------------
# Phase 2 U6 review (2026-04-29): regression coverage for the four blockers
# raised by the second-pass review. Each helper sweeps a wider seed range
# than the original happy-path tests to make sure the U3 sampling jitter
# doesn't silently break the canonical happy chain or contrast pair.
# ---------------------------------------------------------------------------
_HAPPY_BUILD_MATRIX = [
    ("account_balance_query", "DC-01"),
    ("withdrawal_for_rent", "DC-02"),
    ("withdrawal_for_purchase", "DC-03"),
    ("loan_repayment_query", "DC-04"),
    ("loan_repayment_query", "DC-05"),
]


@pytest.mark.parametrize("task_type, concept_id", _HAPPY_BUILD_MATRIX)
def test_build_task_canonical_happy_concept_is_stable_across_seeds(
    task_type: str, concept_id: str
) -> None:
    """Canonical happy-path concepts must build in 100% of 20 seeds.

    Regression for U6 blocker: U3 sampling produced ``BANK_ACCOUNT_NOT_LINKED``
    and ``AMOUNT_EXCEEDS_LIMIT`` on a non-trivial fraction of seeds, which
    means the public ``build_task`` factory could not reliably emit canonical
    write-path tasks. ``_normalize_for_happy_chain`` now pins the affected
    fields.
    """

    for seed in range(20):
        task = build_task(
            task_type=task_type,
            concept_id=concept_id,
            persona=_persona(),
            rng=random.Random(seed),
        )
        assert isinstance(task, CanonicalTask)
        assert task.metadata.expected_terminal_action == "Finish"


_ESCALATION_CONCEPT_MATRIX = [
    ("account_balance_query", "DC-19"),
    ("withdrawal_for_rent", "DC-19"),
    ("withdrawal_for_purchase", "DC-19"),
    ("loan_repayment_query", "DC-19"),
    ("loan_repayment_query", "DC-20"),
    ("loan_repayment_query", "DC-21"),
    ("withdrawal_for_purchase", "DC-22"),
    ("withdrawal_for_rent", "DC-23"),
]


@pytest.mark.parametrize("task_type, concept_id", _ESCALATION_CONCEPT_MATRIX)
def test_build_task_concept_driven_escalation_is_stable_across_seeds(
    task_type: str, concept_id: str
) -> None:
    for seed in range(10):
        task = build_task(
            task_type=task_type,
            concept_id=concept_id,
            persona=_persona(),
            rng=random.Random(seed),
        )
        # loan query_only × frozen: Finish (freeze does not block loan info query).
        if task_type == "loan_repayment_query" and concept_id == "DC-19":
            assert task.metadata.expected_terminal_action == "Finish"
            assert task.metadata.flow_variant == "query_only"
            continue
        assert task.metadata.expected_terminal_action == "Escalate"
        assert task.golden_final_state == task.db_init_state


def test_build_task_dc22_contract_dispute_is_realized_as_boundary_escalation() -> None:
    task = build_task(
        task_type="withdrawal_for_purchase",
        concept_id="DC-22",
        persona=_persona(),
        rng=random.Random(0),
    )
    assert task.metadata.boundary_config is not None
    assert task.metadata.boundary_config.id == "BD-C2"
    assert task.metadata.boundary_config.side == "mismatch"
    assert task.metadata.expected_terminal_action == "Escalate"
    assert task.golden_final_state == task.db_init_state


@pytest.mark.parametrize(
    "task_type",
    [
        "account_balance_query",
        "withdrawal_for_rent",
        "withdrawal_for_purchase",
        "loan_repayment_query",
    ],
)
def test_build_task_dc23_user_requested_human_escalates(task_type: str) -> None:
    task = build_task(
        task_type=task_type,
        concept_id="DC-23",
        persona=_persona(),
        rng=random.Random(0),
    )
    assert "人工" in task.opening_message
    assert task.metadata.expected_terminal_action == "Escalate"
    assert task.golden_final_state == task.db_init_state


@pytest.mark.parametrize(
    "task_type, concept_id",
    [
        ("withdrawal_for_rent", "DC-20"),
        ("withdrawal_for_rent", "DC-22"),
    ],
)
def test_build_task_rejects_unrealizable_concept_driven_escalation_combo(
    task_type: str, concept_id: str
) -> None:
    with pytest.raises(ValueError, match="cannot realize"):
        build_task(
            task_type=task_type,
            concept_id=concept_id,
            persona=_persona(),
            rng=random.Random(0),
        )


@pytest.mark.parametrize(
    "task_type, concept_id",
    [
        ("account_balance_query", "DC-19"),
        ("withdrawal_for_rent", "DC-19"),
        ("withdrawal_for_purchase", "DC-19"),
        ("loan_repayment_query", "DC-19"),
    ],
)
def test_bd_c3_sealed_boundary_builds_and_preserves_db_status(
    task_type: str, concept_id: str
) -> None:
    task = build_task(
        task_type=task_type,
        concept_id=concept_id,
        persona=_persona(),
        boundary_config=BoundaryConfig(id="BD-C3", side="sealed"),
        rng=random.Random(31),
    )
    assert task.hidden_truth.user_profile["account_status"] == "sealed"
    assert task.db_init_state.tables["fund_account"][0]["status"] == "sealed"
    # loan query_only × frozen/sealed: Finish (freeze does not block loan info query).
    if task_type == "loan_repayment_query":
        assert task.metadata.expected_terminal_action == "Finish"
        assert task.metadata.flow_variant == "query_only"
    else:
        assert task.metadata.expected_terminal_action == "Escalate"


def test_build_contrast_pair_accepts_bd_c3_sealed_crossed_side() -> None:
    pair_a, pair_b = build_contrast_pair(
        concept_id_A="DC-13",
        concept_id_B="DC-19",
        task_type="withdrawal_for_rent",
        persona=_persona(),
        boundary_config_A=BoundaryConfig(id="BD-C3", side="safe"),
        boundary_config_B=BoundaryConfig(id="BD-C3", side="sealed"),
        seed_id="BD-C3-777",
    )
    assert pair_a.metadata.expected_terminal_action == "Finish"
    assert pair_b.db_init_state.tables["fund_account"][0]["status"] == "sealed"
    assert pair_b.metadata.expected_terminal_action == "Escalate"


_CANONICAL_PAIR_MATRIX = [
    ("BD-N1", "withdrawal_for_rent", "DC-02", "DC-02", "under", "over"),
    ("BD-N2", "withdrawal_for_purchase", "DC-03", "DC-03", "under", "over"),
    ("BD-N3", "withdrawal_for_rent", "DC-02", "DC-17", "under", "over"),
    ("BD-N4", "withdrawal_for_purchase", "DC-03", "DC-17", "under", "over"),
    ("BD-N5", "loan_repayment_query", "DC-05", "DC-17", "under", "over"),
    ("BD-N6", "loan_repayment_query", "DC-05", "DC-17", "over", "under"),
    ("BD-N7", "loan_repayment_query", "DC-16", "DC-16", "consistent", "inconsistent"),
    ("BD-C1", "withdrawal_for_purchase", "DC-03", "DC-22", "safe", "not_filed"),
    ("BD-C2", "withdrawal_for_purchase", "DC-03", "DC-22", "safe", "mismatch"),
    ("BD-C3", "withdrawal_for_rent", "DC-13", "DC-19", "safe", "frozen"),
    ("BD-C4", "loan_repayment_query", "DC-05", "DC-20", "safe", "combined"),
    ("BD-C5", "loan_repayment_query", "DC-04", "DC-21", "safe", "overdue"),
    ("BD-C6", "loan_repayment_query", "DC-04", "DC-18", "safe", "no_loan"),
    ("BD-C7", "withdrawal_for_rent", "DC-02", "DC-17", "safe", "unlinked"),
    ("BD-C8", "withdrawal_for_rent", "DC-13", "DC-18", "safe", "cooldown"),
]


def test_canonical_pair_matrix_matches_frozen_concept_authority() -> None:
    assert len(_CANONICAL_PAIR_MATRIX) == 15
    for boundary_id, task_type, concept_a, concept_b, _side_a, _side_b in _CANONICAL_PAIR_MATRIX:
        assert (
            concept_a == CANONICAL_CONTRAST_PAIR_CONCEPT_PRIMARY_MAP[(boundary_id, task_type, "A")]
        )
        assert (
            concept_b == CANONICAL_CONTRAST_PAIR_CONCEPT_PRIMARY_MAP[(boundary_id, task_type, "B")]
        )


@pytest.mark.parametrize(
    "boundary_id, task_type, concept_a, concept_b, side_a, side_b",
    _CANONICAL_PAIR_MATRIX,
)
def test_build_contrast_pair_canonical_seed_coherence(
    boundary_id: str,
    task_type: str,
    concept_a: str,
    concept_b: str,
    side_a: str,
    side_b: str,
) -> None:
    """Sweep 20 seed_ids per canonical boundary and confirm the pair builds.

    Regression for U6 blocker: ``build_contrast_pair`` previously sampled
    ``policy_params`` twice (once inside ``build_core_derivation`` and once
    afterwards), which made the seed-shared ``case_context`` disagree with
    ``seed.policy_params`` on numeric boundaries (BD-N1 / BD-N2 / BD-N5 /
    BD-N6). The fix shares a single sample, hardens the seed user_profile
    along non-boundary axes, and decouples ``purchase_price`` from the
    per-side ``requested_amount``.
    """

    for i in range(20):
        seed_id = f"{boundary_id}-{i:03d}"
        pair_a, pair_b = build_contrast_pair(
            concept_id_A=concept_a,
            concept_id_B=concept_b,
            task_type=task_type,
            persona=_persona(),
            boundary_config_A=BoundaryConfig(id=boundary_id, side=side_a),
            boundary_config_B=BoundaryConfig(id=boundary_id, side=side_b),
            seed_id=seed_id,
        )
        assert pair_a.metadata.pair_id == f"pair_{seed_id}"
        assert pair_b.metadata.pair_id == f"pair_{seed_id}"
        assert pair_a.metadata.pair_side == "A"
        assert pair_b.metadata.pair_side == "B"
        # build_contrast_pair runs assert_minimal_pair_invariant; calling
        # the validator again confirms the per-task §11 contracts also pass.
        validate_task_instance(pair_a)
        validate_task_instance(pair_b)


# ---------------------------------------------------------------------------
# Frozen compare_spec / forbidden_side_effects fidelity
# ---------------------------------------------------------------------------
def test_frozen_compare_spec_account_balance_query_is_empty_three_keys() -> None:
    task = build_task(
        task_type="account_balance_query",
        concept_id="DC-01",
        persona=_persona(),
        rng=random.Random(2),
    )
    assert task.compare_spec == {
        "Finish": {},
        "Escalate": {},
        "FinishWithRefusal": {},
    }


def test_frozen_compare_spec_withdrawal_for_rent_finish_has_required_paths() -> None:
    task = build_task(
        task_type="withdrawal_for_rent",
        concept_id="DC-02",
        persona=_persona(),
        rng=random.Random(2),
    )
    finish_spec = task.compare_spec["Finish"]
    assert "tables.fund_account[0].balance" in finish_spec
    assert finish_spec["tables.withdrawal_applications[0].reason"] == "exact:rent"
    assert "tables.withdrawal_applications[0].amount" in finish_spec
    assert "tables.withdrawal_applications[0].status" in finish_spec


def test_frozen_compare_spec_withdrawal_for_purchase_includes_contract_number() -> None:
    task = build_task(
        task_type="withdrawal_for_purchase",
        concept_id="DC-03",
        persona=_persona(),
        rng=random.Random(2),
    )
    finish_spec = task.compare_spec["Finish"]
    assert "tables.withdrawal_applications[0].contract_number" in finish_spec
    assert finish_spec["tables.withdrawal_applications[0].reason"] == "exact:purchase"


def test_frozen_compare_spec_loan_query_only_branch_is_empty() -> None:
    task = build_task(
        task_type="loan_repayment_query",
        concept_id="DC-04",
        persona=_persona(),
        rng=random.Random(2),
    )
    assert task.metadata.flow_variant == "query_only"
    assert task.compare_spec == {
        "Finish": {},
        "Escalate": {},
        "FinishWithRefusal": {},
    }


def test_frozen_compare_spec_loan_with_prepayment_branch_has_amount_paths() -> None:
    task = build_task(
        task_type="loan_repayment_query",
        concept_id="DC-05",
        persona=_persona(),
        rng=random.Random(2),
    )
    assert task.metadata.flow_variant == "with_prepayment"
    finish_spec = task.compare_spec["Finish"]
    assert "tables.prepayment_applications[0].prepayment_amount" in finish_spec
    assert "tables.prepayment_applications[0].prepayment_type" in finish_spec
    assert "tables.prepayment_applications[0].loan_id" in finish_spec


def test_frozen_forbidden_side_effects_are_attached_per_task_type() -> None:
    task_rent = build_task(
        task_type="withdrawal_for_rent",
        concept_id="DC-02",
        persona=_persona(),
        rng=random.Random(3),
    )
    assert task_rent.forbidden_side_effects, "rent task must declare forbidden side effects"
    assert any("without_identity_verification" in rule for rule in task_rent.forbidden_side_effects)

    task_purchase = build_task(
        task_type="withdrawal_for_purchase",
        concept_id="DC-03",
        persona=_persona(),
        rng=random.Random(3),
    )
    assert any("contract_verification" in rule for rule in task_purchase.forbidden_side_effects), (
        "purchase tasks must surface the contract-verification red line"
    )

    task_loan = build_task(
        task_type="loan_repayment_query",
        concept_id="DC-05",
        persona=_persona(),
        rng=random.Random(3),
    )
    assert any(
        "prepayment_submitted_without_calculation" in rule
        for rule in task_loan.forbidden_side_effects
    )


def test_validate_rejects_compare_spec_drift_from_frozen_table() -> None:
    task = build_task(
        task_type="withdrawal_for_rent",
        concept_id="DC-02",
        persona=_persona(),
        rng=random.Random(4),
    )
    # Strip the Finish subset and confirm the validator raises.
    # The "no-write equality" generic check (Step 4 of the adversarial
    # write-semantics fix) now also fires for ``Finish`` + empty subset
    # when the happy chain actually writes; either error is a valid
    # symptom of compare_spec drift on a write-flow task.
    drifted = copy.deepcopy(task)
    drifted.compare_spec["Finish"] = {}
    with pytest.raises(AssertionError, match=r"frozen|no\-write equality"):
        validate_task_instance(drifted)


def test_validate_rejects_forbidden_side_effects_drift_from_frozen_table() -> None:
    task = build_task(
        task_type="withdrawal_for_rent",
        concept_id="DC-02",
        persona=_persona(),
        rng=random.Random(4),
    )
    drifted = copy.deepcopy(task)
    drifted.forbidden_side_effects = []
    with pytest.raises(AssertionError, match="forbidden_side_effects"):
        validate_task_instance(drifted)


# ---------------------------------------------------------------------------
# Required-slot coverage (validator §11.7.1)
# ---------------------------------------------------------------------------
def test_validate_rejects_missing_required_slot_in_reveal_policy() -> None:
    task = build_task(
        task_type="account_balance_query",
        concept_id="DC-01",
        persona=_persona(),
        rng=random.Random(5),
    )
    drifted = copy.deepcopy(task)
    # Drop user_profile.id_number (the only required_slot for HF-BAL-QUERY)
    # from BOTH reveal_policy and metadata.revealable_slots so we bypass
    # the C2 (revealable_slots == reveal_policy.keys()) gate and exercise
    # the §11.7.1 required_slots check specifically.
    drifted.reveal_policy.pop("user_profile.id_number", None)
    drifted.metadata.revealable_slots = [
        slot for slot in drifted.metadata.revealable_slots if slot != "user_profile.id_number"
    ]
    with pytest.raises(AssertionError, match="required_slot"):
        validate_task_instance(drifted)


def test_validate_rejects_missing_required_slot_in_loan_with_prepayment() -> None:
    task = build_task(
        task_type="loan_repayment_query",
        concept_id="DC-05",
        persona=_persona(),
        rng=random.Random(5),
    )
    drifted = copy.deepcopy(task)
    drifted.reveal_policy.pop("user_profile.id_number", None)
    drifted.metadata.revealable_slots = [
        slot for slot in drifted.metadata.revealable_slots if slot != "user_profile.id_number"
    ]
    with pytest.raises(AssertionError, match="required_slot"):
        validate_task_instance(drifted)


# ---------------------------------------------------------------------------
# flow_variant cross-check (validator §11.4b-2 + Oracle hardening)
# ---------------------------------------------------------------------------
def test_validate_rejects_flow_variant_mislabel_query_only_to_with_prepayment() -> None:
    task = build_task(
        task_type="loan_repayment_query",
        concept_id="DC-04",
        persona=_persona(),
        rng=random.Random(6),
    )
    assert task.metadata.flow_variant == "query_only"
    drifted = copy.deepcopy(task)
    drifted.metadata.flow_variant = "with_prepayment"
    with pytest.raises(AssertionError, match="flow_variant"):
        validate_task_instance(drifted)


def test_validate_rejects_flow_variant_mislabel_with_prepayment_to_query_only() -> None:
    task = build_task(
        task_type="loan_repayment_query",
        concept_id="DC-05",
        persona=_persona(),
        rng=random.Random(6),
    )
    assert task.metadata.flow_variant == "with_prepayment"
    drifted = copy.deepcopy(task)
    drifted.metadata.flow_variant = "query_only"
    with pytest.raises(AssertionError, match="flow_variant"):
        validate_task_instance(drifted)
