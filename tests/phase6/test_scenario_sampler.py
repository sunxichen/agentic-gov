from __future__ import annotations

from phase6.art.learnability_pool import EASY, LEARNABLE
from phase6.art.rl_task_pool import RLTaskScenario, sampling_unit_key
from phase6.art.scenario_sampler import (
    ScenarioSamplerConfig,
    natural_cyclic_select,
    parse_bucket_list,
    parse_bucket_weights,
    select_train_step_scenarios,
)


def _scenario(
    task_id: str,
    task_type: str,
    expected: str,
    *,
    pair_id: str | None = None,
    pair_side: str | None = None,
    naturalization_of: str | None = None,
) -> RLTaskScenario:
    return RLTaskScenario(
        task={"task_id": task_id, "task_type": task_type},
        sample_id=task_id,
        task_id=task_id,
        task_type=task_type,
        expected_terminal_action=expected,
        pair_id=pair_id,
        pair_side=pair_side,
        naturalization_of=naturalization_of,
    )


def _pool() -> list[RLTaskScenario]:
    items: list[RLTaskScenario] = []
    for idx in range(40):
        items.append(_scenario(f"loan-f-{idx}", "loan_repayment_query", "Finish"))
    for idx in range(24):
        items.append(_scenario(f"purchase-f-{idx}", "withdrawal_for_purchase", "Finish"))
    for idx in range(40):
        items.append(_scenario(f"rent-f-{idx}", "withdrawal_for_rent", "Finish"))
    for idx, task_type in enumerate(
        ["loan_repayment_query", "withdrawal_for_rent", "withdrawal_for_purchase"] * 8
    ):
        items.append(_scenario(f"esc-{idx}", task_type, "Escalate"))
    return items


def _enabled_config() -> ScenarioSamplerConfig:
    return ScenarioSamplerConfig(
        variance_aware=True,
        target_fraction=0.375,
        baseline_mode="reduced_zero_signal",
        bucket_weights={
            ("loan_repayment_query", "Finish"): 0.74,
            ("withdrawal_for_purchase", "Finish"): 0.26,
        },
        baseline_excluded_buckets=frozenset(
            {
                ("loan_repayment_query", "Escalate"),
                ("withdrawal_for_rent", "Escalate"),
                ("withdrawal_for_purchase", "Escalate"),
            }
        ),
        boundary_canary_interval_steps=4,
        boundary_canary_buckets=(
            ("loan_repayment_query", "Escalate"),
            ("withdrawal_for_rent", "Escalate"),
            ("withdrawal_for_purchase", "Escalate"),
        ),
        seed=7,
    )


def test_disabled_equivalence_matches_legacy_selection() -> None:
    scenarios = _pool()[:17]
    cfg = ScenarioSamplerConfig(variance_aware=False)

    for step in range(8):
        assert select_train_step_scenarios(
            scenarios, step=step, groups_per_step=8, config=cfg
        ) == natural_cyclic_select(scenarios, step=step, groups_per_step=8)


def test_targeted_mixture_prefers_loan_and_purchase_not_rent_or_escalate() -> None:
    scenarios = _pool()
    cfg = _enabled_config()
    counts: dict[tuple[str, str], int] = {}
    for step in range(32):
        batch = select_train_step_scenarios(scenarios, step=step, groups_per_step=8, config=cfg)
        for item in batch:
            key = (item.task_type, item.expected_terminal_action or "unknown")
            counts[key] = counts.get(key, 0) + 1

    assert (
        counts[("loan_repayment_query", "Finish")] > counts[("withdrawal_for_purchase", "Finish")]
    )
    assert counts[("withdrawal_for_purchase", "Finish")] > 0
    assert counts[("withdrawal_for_rent", "Finish")] > 0  # baseline coverage remains


def test_reduced_baseline_excludes_escalate_except_canary_rotation() -> None:
    scenarios = _pool()
    cfg = _enabled_config()

    non_canary_step = select_train_step_scenarios(scenarios, step=1, groups_per_step=8, config=cfg)
    assert all(item.expected_terminal_action != "Escalate" for item in non_canary_step)

    canary_buckets = []
    for step in (0, 4, 8):
        batch = select_train_step_scenarios(scenarios, step=step, groups_per_step=8, config=cfg)
        escalates = [item for item in batch if item.expected_terminal_action == "Escalate"]
        assert len(escalates) == 1
        canary_buckets.append(escalates[0].task_type)
    assert canary_buckets == [
        "loan_repayment_query",
        "withdrawal_for_rent",
        "withdrawal_for_purchase",
    ]


def test_pair_unit_integrity_and_no_duplicate_unit_within_step() -> None:
    scenarios = [
        _scenario("pair-a", "loan_repayment_query", "Finish", pair_id="pair-1", pair_side="A"),
        _scenario("pair-b", "loan_repayment_query", "Escalate", pair_id="pair-1", pair_side="B"),
        _scenario(
            "nat-a",
            "withdrawal_for_purchase",
            "Finish",
            pair_id="pair-1__nat",
            pair_side="A",
            naturalization_of="pair-1",
        ),
        _scenario(
            "nat-b",
            "withdrawal_for_purchase",
            "Escalate",
            pair_id="pair-1__nat",
            pair_side="B",
            naturalization_of="pair-1",
        ),
        *_pool(),
    ]
    cfg = _enabled_config()

    batch = select_train_step_scenarios(scenarios, step=0, groups_per_step=8, config=cfg)
    selected_keys = [sampling_unit_key(item) for item in batch]

    assert len(set(selected_keys)) == len(selected_keys) or any(
        selected_keys.count(key) == 2 for key in set(selected_keys)
    )
    for pair_key in {"canonical:pair-1", "naturalized:pair-1"}:
        selected_pair_ids = {item.task_id for item in batch if sampling_unit_key(item) == pair_key}
        assert selected_pair_ids in (set(), {"pair-a", "pair-b"}, {"nat-a", "nat-b"})


def test_determinism_same_seed_same_step_and_step_advances() -> None:
    scenarios = _pool()
    cfg = _enabled_config()

    first = select_train_step_scenarios(scenarios, step=3, groups_per_step=8, config=cfg)
    second = select_train_step_scenarios(scenarios, step=3, groups_per_step=8, config=cfg)
    other_step = select_train_step_scenarios(scenarios, step=4, groups_per_step=8, config=cfg)

    assert [item.task_id for item in first] == [item.task_id for item in second]
    assert [item.task_id for item in first] != [item.task_id for item in other_step]


def test_env_bucket_parsers() -> None:
    assert parse_bucket_weights(
        "loan_repayment_query|Finish=0.74,withdrawal_for_purchase|Finish=0.26"
    ) == {
        ("loan_repayment_query", "Finish"): 0.74,
        ("withdrawal_for_purchase", "Finish"): 0.26,
    }
    assert parse_bucket_list("loan_repayment_query|Escalate, withdrawal_for_rent|Escalate") == (
        ("loan_repayment_query", "Escalate"),
        ("withdrawal_for_rent", "Escalate"),
    )
    assert parse_bucket_weights("") == {}
    assert parse_bucket_list(None) == ()


def test_empty_curriculum_lane_underflows_deterministically_to_runtime_units() -> None:
    scenarios = [_scenario(f"core-{idx}", "loan_repayment_query", "Finish") for idx in range(8)] + [
        _scenario(f"easy-{idx}", "withdrawal_for_rent", "Finish") for idx in range(8)
    ]
    bucket_by_unit_key = {
        sampling_unit_key(scenario): LEARNABLE if scenario.task_id.startswith("core") else EASY
        for scenario in scenarios
    }
    config = ScenarioSamplerConfig(
        seed=20260609,
        learnability_pool_enabled=True,
        learnability_bucket_by_unit_key=bucket_by_unit_key,
        learnable_fraction=0.8,
        easy_canary_fraction=0.1,
        curriculum_bridge_fraction=0.1,
    )

    first = select_train_step_scenarios(scenarios, step=0, groups_per_step=8, config=config)
    second = select_train_step_scenarios(scenarios, step=0, groups_per_step=8, config=config)

    assert [scenario.task_id for scenario in first] == [scenario.task_id for scenario in second]
    assert len(first) == 8
    assert {scenario.task_id for scenario in first} <= {scenario.task_id for scenario in scenarios}
    assert config.learnable_fraction == 0.8
    assert config.easy_canary_fraction == 0.1
    assert config.curriculum_bridge_fraction == 0.1
