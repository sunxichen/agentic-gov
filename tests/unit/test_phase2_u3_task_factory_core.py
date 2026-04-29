"""Phase 2 Step 2 Subagent A — U3 task-factory core contracts."""

from __future__ import annotations

import inspect
import random

import pytest

from agentic_gov import constants
from agentic_gov.task_factory import core
from agentic_gov.task_factory.core import (
    BoundaryConfig,
    PairSeed,
    SideConfig,
    _assert_db_init_state_equal_except,
    _collect_boundary_affected_db_paths,
    _discrete_limit_pool,
    build_core_derivation,
    build_task_from_seed,
    derive_db_init_state,
    deterministic_sample,
    sample_policy_params,
    validate_policy_params_override_flag,
)
from agentic_gov.task_types import TaskTypeRegistry


def _purchase_hidden_truth() -> dict[str, object]:
    return {
        "user_profile": {
            "name": "张三",
            "id_number": "ID_12345678",
            "fund_balance": 120000,
            "account_status": "active",
            "linked_bank_account": True,
            "has_active_loan": False,
            "recent_withdrawal_within_cooldown": False,
        },
        "case_context": {
            "requested_amount": 80000,
            "contract_number": "CONTRACT_2026_0001",
        },
        "latent": {"remaining_principal": None},
    }


def _loan_hidden_truth() -> dict[str, object]:
    return {
        "user_profile": {
            "name": "李四",
            "id_number": "ID_87654321",
            "fund_balance": 90000,
            "account_status": "active",
            "linked_bank_account": True,
            "has_active_loan": True,
            "recent_withdrawal_within_cooldown": False,
        },
        "case_context": {
            "intent": "loan_prepayment",
            "prepayment_amount": 20000,
            "prepayment_type": "partial",
        },
        "latent": {"remaining_principal": 280000},
    }


def test_C_2_deterministic_sample_uses_determinism_key_and_field_name() -> None:
    first = deterministic_sample("seed.seed_id", "bank_account_number").randint(1, 10**9)
    second = deterministic_sample("seed.seed_id", "bank_account_number").randint(1, 10**9)
    different_field = deterministic_sample("seed.seed_id", "last_deposit_date").randint(
        1, 10**9
    )

    assert first == second
    assert first != different_field


def test_C_2_pair_path_uses_seed_id_and_db_fields_match_after_boundary_strip() -> None:
    seed = PairSeed(
        seed_id="BD-C1-007",
        task_type="withdrawal_for_purchase",
        concept_primary="DC-03",
        persona={"age_group": "middle_30_50"},
        opening_message="我要办购房提取。",
        hidden_truth_base=_purchase_hidden_truth(),
        ambiguity_profile={"omit_slots": []},
        reveal_policy={"user_profile.id_number": "reveal_when_requested"},
        revealable_slots=["user_profile.id_number"],
        vague_terms=[],
        policy_params={"withdrawal_limit_purchase": 1000000},
    )

    task_a = build_task_from_seed(
        seed,
        SideConfig(
            side="A",
            boundary_config=BoundaryConfig(id="BD-C1", side="filed"),
            concept_primary="DC-03",
        ),
    )
    task_b = build_task_from_seed(
        seed,
        SideConfig(
            side="B",
            boundary_config=BoundaryConfig(id="BD-C1", side="not_filed"),
            concept_primary="DC-22",
        ),
    )

    exclude_paths = _collect_boundary_affected_db_paths(task_a.metadata["boundary_config"]) | (
        _collect_boundary_affected_db_paths(task_b.metadata["boundary_config"])
    )
    _assert_db_init_state_equal_except(
        task_a.db_init_state,
        task_b.db_init_state,
        exclude_paths=exclude_paths,
    )
    assert task_a.task_id == "BD-C1-007_A"
    assert task_b.task_id == "BD-C1-007_B"
    assert task_a.db_init_state["tables"]["fund_account"][0]["linked_bank_account"] == (
        task_b.db_init_state["tables"]["fund_account"][0]["linked_bank_account"]
    )


def test_C4_sample_policy_params_precedes_case_context_by_api_shape_and_build_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    signature = inspect.signature(core.sample_case_context)
    assert signature.parameters["policy_params"].kind is inspect.Parameter.KEYWORD_ONLY
    assert signature.parameters["policy_params"].default is inspect.Parameter.empty

    calls: list[str] = []

    def fake_sample_policy_params(
        *args: object, **kwargs: object
    ) -> tuple[dict[str, int], set[str]]:
        del args, kwargs
        calls.append("policy")
        return {"withdrawal_limit_rent": 50000}, set()

    def fake_sample_case_context(*args: object, **kwargs: object) -> dict[str, int]:
        del args
        assert calls == ["policy"]
        assert kwargs["policy_params"] == {"withdrawal_limit_rent": 50000}
        calls.append("case_context")
        return {"requested_amount": 10000}

    monkeypatch.setattr(core, "sample_policy_params", fake_sample_policy_params)
    monkeypatch.setattr(core, "sample_case_context", fake_sample_case_context)

    build_core_derivation(
        "withdrawal_for_rent",
        "DC-02",
        {"age_group": "middle_30_50"},
        rng=random.Random(7),
    )

    assert calls == ["policy", "case_context"]


def test_C4_policy_params_override_flag_can_be_derived_and_validated() -> None:
    policy_card = TaskTypeRegistry.get("withdrawal_for_rent").policy_card
    params, override_flag = sample_policy_params(
        policy_card,
        BoundaryConfig(
            id="BD-N1",
            side="over",
            affects="withdrawal_limit_rent",
            override_to=90000,
        ),
        rng=random.Random(1),
    )

    assert params["withdrawal_limit_rent"] == 90000
    assert override_flag == {"withdrawal_limit_rent"}
    validate_policy_params_override_flag(policy_card, params, override_flag)
    with pytest.raises(ValueError, match="without override flag"):
        validate_policy_params_override_flag(policy_card, params, set())


def test_F3_discrete_limit_pool_reads_constants_policy_param_discrete_pools() -> None:
    for name, pool in constants.POLICY_PARAM_DISCRETE_POOLS.items():
        assert _discrete_limit_pool(name, min(pool), max(pool)) == list(pool)

    source = inspect.getsource(core._discrete_limit_pool)
    assert "POLICY_PARAM_DISCRETE_POOLS" in source
    assert "KNOWN_POOLS" not in source


def test_DB_shape_derive_db_init_state_uses_tables_and_withdrawal_applications() -> None:
    db_init_state = derive_db_init_state(
        "task-001",
        _purchase_hidden_truth(),
        "withdrawal_for_purchase",
        "DC-03",
        {"withdrawal_limit_purchase": 1000000},
    )

    assert set(db_init_state) == {"tables"}
    assert "applications" not in db_init_state
    assert "applications" not in db_init_state["tables"]
    assert isinstance(db_init_state["tables"], dict)
    assert isinstance(db_init_state["tables"]["withdrawal_applications"], list)


def test_latent_coherence_remaining_principal_matches_loan_record() -> None:
    hidden_truth = _loan_hidden_truth()
    db_init_state = derive_db_init_state(
        "loan-task-001",
        hidden_truth,
        "loan_repayment_query",
        "DC-05",
        {"min_prepayment_amount": 10000, "prepayment_penalty_rate": 0.01},
    )

    assert db_init_state["tables"]["loan_records"][0]["remaining_principal"] == (
        hidden_truth["latent"]["remaining_principal"]  # type: ignore[index]
    )
