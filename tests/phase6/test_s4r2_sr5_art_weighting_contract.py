"""Focused tests for the Dev-only SR5 ART heterogeneous-K weighting reference."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import pytest
from phase6.s4r2_sr5_art_weighting_contract import (
    ADDITIONAL_HISTORY_PARTIAL_RETENTION,
    ADDITIONAL_HISTORY_RESULT,
    F1_DOCUMENTED_N_NORM,
    LONG_RESULT_TOKENIZATION_REMOVED,
    OWNER_DECISION_REQUIRED,
    RUNTIME_BLOCKER,
    STATUS_PROPOSED,
    TRAJECTORY_WEIGHT_EPSILON,
    ZERO_ADVANTAGE_REMOVED,
    SyntheticGroup,
    SyntheticResult,
    SyntheticTrajectory,
    WeightingContractError,
    art_group_advantages,
    art_packed_batch_mean,
    art_unsloth_singleton_updates,
    assert_equal_group_mean_source_coefficient,
    assert_uniform_source_trajectory_coefficient,
    build_proposed_contract,
    build_synthetic_comparison,
    compare_weighting_policies,
    group_coefficient_ratio,
    is_dropped_zero_advantage,
    owner_choice_requested_k_partial_mass,
    owner_choice_requested_k_strict_complete,
    owner_choice_retained_k_equal_survivor_group,
    owner_choice_singleton_raw_weight,
    source_group_coefficient_summaries,
    source_trajectory_coefficients,
    validate_groups,
    write_dev_evidence,
)


def _groups(
    *,
    k8_tokens: int = 100,
    k16_tokens: int = 100,
    k8_loss_tokens: int | None = None,
    k16_loss_tokens: int | None = None,
) -> tuple[SyntheticGroup, ...]:
    return (
        SyntheticGroup(
            "k8",
            tuple(SyntheticTrajectory(k8_tokens, 1.0, k8_loss_tokens) for _ in range(8)),
            requested_k=8,
        ),
        SyntheticGroup(
            "k16",
            tuple(SyntheticTrajectory(k16_tokens, 1.0, k16_loss_tokens) for _ in range(16)),
            requested_k=16,
        ),
    )


def _heterogeneous_equal_group_mean_groups() -> tuple[SyntheticGroup, ...]:
    low = SyntheticTrajectory(1, 1.0, 1)
    high = SyntheticTrajectory(2, 1.0, 1)
    return (
        SyntheticGroup("k8", (low,) * 4 + (high,) * 4, 8),
        SyntheticGroup("k16", (low,) * 8 + (high,) * 8, 16),
    )


def _partial_retained_equal_group_mean_groups() -> tuple[SyntheticGroup, ...]:
    removed = (
        SyntheticTrajectory(100, 1.0, eligible=False, retention_reason=ZERO_ADVANTAGE_REMOVED),
        SyntheticTrajectory(
            100, 1.0, eligible=False, retention_reason=LONG_RESULT_TOKENIZATION_REMOVED
        ),
    )
    return (
        SyntheticGroup("k8", tuple(SyntheticTrajectory(100, 1.0) for _ in range(8)), 8),
        SyntheticGroup("k16", (*(SyntheticTrajectory(100, 1.0) for _ in range(14)), *removed), 16),
    )


def _mixed_history_trajectory() -> SyntheticTrajectory:
    return SyntheticTrajectory(
        results=(
            SyntheticResult(100, 0.2, 100),
            SyntheticResult(
                9_000,
                1.0,
                None,
                eligible=False,
                retention_reason=LONG_RESULT_TOKENIZATION_REMOVED,
                history_role=ADDITIONAL_HISTORY_RESULT,
            ),
        )
    )


def _partial_groups() -> tuple[SyntheticGroup, ...]:
    removed = (
        SyntheticTrajectory(100, 1.0, eligible=False, retention_reason=ZERO_ADVANTAGE_REMOVED),
        SyntheticTrajectory(
            100, 1.0, eligible=False, retention_reason=LONG_RESULT_TOKENIZATION_REMOVED
        ),
    )
    return (
        SyntheticGroup("k8", tuple(SyntheticTrajectory(100, 1.0) for _ in range(8)), 8),
        SyntheticGroup(
            "k16",
            (
                *(SyntheticTrajectory(100, 1.0) for _ in range(13)),
                _mixed_history_trajectory(),
                *removed,
            ),
            16,
        ),
    )


def test_art_reward_normalization_is_group_local_population_std_and_zero_drop() -> None:
    advantages = art_group_advantages((0.0, 1.0, 2.0))

    assert advantages == pytest.approx((-1.224743, 0.0, 1.224743), abs=1e-6)
    assert art_group_advantages((1.0, 1.0), scale_rewards=False) == (0.0, 0.0)
    assert all(is_dropped_zero_advantage(value) for value in art_group_advantages((1.0, 1.0)))


def test_whole_packed_exact_two_x_guard_uses_epsilon_source_coefficient() -> None:
    exact = _groups()
    approximately_two = _groups(
        k8_tokens=10_000, k16_tokens=10, k8_loss_tokens=5_000, k16_loss_tokens=5
    )
    mismatched = _groups(k8_loss_tokens=50, k16_loss_tokens=100)

    assert assert_uniform_source_trajectory_coefficient(exact) == pytest.approx(
        100 / (100 + TRAJECTORY_WEIGHT_EPSILON)
    )
    assert_equal_group_mean_source_coefficient(exact, numerator="k16", denominator="k8")
    approximate_ratio = group_coefficient_ratio(
        art_packed_batch_mean(approximately_two), numerator="k16", denominator="k8"
    )
    assert approximate_ratio == pytest.approx(1.99999980020002)
    assert approximate_ratio != 2.0
    coefficients = source_trajectory_coefficients(approximately_two)
    assert coefficients[0] == pytest.approx(("k8", 0, 5_000 / (10_000 + TRAJECTORY_WEIGHT_EPSILON)))
    with pytest.raises(WeightingContractError, match=r"M_retained/\(T_total\+1e-6\)"):
        assert_uniform_source_trajectory_coefficient(approximately_two)
    with pytest.raises(WeightingContractError, match="whole-packed exact group comparison"):
        assert_equal_group_mean_source_coefficient(
            approximately_two, numerator="k16", denominator="k8"
        )
    with pytest.raises(WeightingContractError, match="whole-packed exact group comparison"):
        assert_equal_group_mean_source_coefficient(mismatched, numerator="k16", denominator="k8")
    assert group_coefficient_ratio(
        art_packed_batch_mean(mismatched), numerator="k16", denominator="k8"
    ) == pytest.approx(4.0)


def test_group_mean_source_guard_allows_heterogeneous_coefficients_with_exact_two_x() -> None:
    groups = _heterogeneous_equal_group_mean_groups()

    with pytest.raises(WeightingContractError, match="uniform sufficient simplification"):
        assert_uniform_source_trajectory_coefficient(groups)
    k16_mean, k8_mean = assert_equal_group_mean_source_coefficient(
        groups, numerator="k16", denominator="k8"
    )
    summaries = source_group_coefficient_summaries(groups)
    assert k16_mean == k8_mean
    assert (
        summaries["k16"]["source_coefficient_sum"] == 2 * summaries["k8"]["source_coefficient_sum"]
    )
    assert (
        group_coefficient_ratio(art_packed_batch_mean(groups), numerator="k16", denominator="k8")
        == 2.0
    )


def test_equal_group_means_with_fourteen_vs_eight_retained_rows_yield_one_point_seven_five() -> (
    None
):
    groups = _partial_retained_equal_group_mean_groups()

    assert_equal_group_mean_source_coefficient(groups, numerator="k16", denominator="k8")
    summaries = source_group_coefficient_summaries(groups)
    assert summaries["k16"]["retained_trajectory_count"] == 14
    assert summaries["k8"]["retained_trajectory_count"] == 8
    assert (
        group_coefficient_ratio(art_packed_batch_mean(groups), numerator="k16", denominator="k8")
        == 1.75
    )


def test_result_history_aggregation_uses_all_pre_filter_t_and_only_retained_m() -> None:
    trajectory = _mixed_history_trajectory()
    group = SyntheticGroup("mixed", (trajectory,), requested_k=1)

    validate_groups((group,))
    assert trajectory.is_eligible is True
    assert trajectory.effective_retention_reason == ADDITIONAL_HISTORY_PARTIAL_RETENTION
    assert trajectory.total_result_count == 2
    assert trajectory.retained_result_count == 1
    assert trajectory.total_assistant_tokens == 9_100
    assert trajectory.loss_tokens == 100
    assert trajectory.effective_token_mean_loss == pytest.approx(0.2)
    assert source_trajectory_coefficients((group,))[0][2] == pytest.approx(
        100 / (9_100 + TRAJECTORY_WEIGHT_EPSILON)
    )


def test_actual_singleton_path_is_length_sensitive_and_f1_floor_changes_equation() -> None:
    equal = art_unsloth_singleton_updates(_groups())
    unequal = art_unsloth_singleton_updates(_groups(k8_tokens=10_000, k16_tokens=10))
    floored = art_unsloth_singleton_updates(
        _groups(k8_tokens=10_000, k16_tokens=10),
        policy_denominator_floor=F1_DOCUMENTED_N_NORM,
    )

    assert group_coefficient_ratio(equal, numerator="k16", denominator="k8") == pytest.approx(2.0)
    assert group_coefficient_ratio(unequal, numerator="k16", denominator="k8") == pytest.approx(
        2000.0
    )
    assert group_coefficient_ratio(floored, numerator="k16", denominator="k8") == pytest.approx(
        7.8125
    )


def test_three_owner_semantics_compare_mixed_history_partial_trajectory() -> None:
    groups = _partial_groups()
    retained_k = owner_choice_retained_k_equal_survivor_group(groups)
    partial_mass = owner_choice_requested_k_partial_mass(groups)
    strict_complete = owner_choice_requested_k_strict_complete(groups)

    assert group_coefficient_ratio(retained_k, numerator="k16", denominator="k8") == pytest.approx(
        1.0
    )
    assert group_coefficient_ratio(
        partial_mass, numerator="k16", denominator="k8"
    ) == pytest.approx(14 / 16)
    assert group_coefficient_ratio(strict_complete, numerator="k16", denominator="k8") == 0.0
    assert strict_complete.excluded_groups == (("k16", "partial_retention_rejected_fail_closed"),)
    assert all(
        result.policy.endswith("UNACCEPTED")
        for result in (retained_k, partial_mass, strict_complete)
    )


def test_owner_choice_singleton_weight_requires_owner_denominator_but_cancels_active_floor() -> (
    None
):
    short = SyntheticTrajectory(10, 1.0)
    long = SyntheticTrajectory(10_000, 1.0)

    raw_short = owner_choice_singleton_raw_weight(
        short, owner_selected_group_denominator=16, policy_denominator_floor=F1_DOCUMENTED_N_NORM
    )
    raw_long = owner_choice_singleton_raw_weight(
        long, owner_selected_group_denominator=8, policy_denominator_floor=F1_DOCUMENTED_N_NORM
    )

    assert raw_short * short.loss_tokens / F1_DOCUMENTED_N_NORM == pytest.approx(1 / 16)
    assert raw_long * long.loss_tokens / long.loss_tokens == pytest.approx(1 / 8)


@pytest.mark.parametrize(
    ("field", "bad_value"),
    (
        ("assistant_tokens", True),
        ("assistant_tokens", 0),
        ("assistant_tokens", -1),
        ("assistant_tokens", 1.5),
        ("assistant_tokens", float("nan")),
        ("assistant_tokens", float("inf")),
        ("aligned_loss_tokens", True),
        ("aligned_loss_tokens", 0),
        ("aligned_loss_tokens", -1),
        ("aligned_loss_tokens", 1.5),
        ("aligned_loss_tokens", float("nan")),
        ("aligned_loss_tokens", float("inf")),
    ),
)
def test_legacy_token_count_mutations_fail_closed(field: str, bad_value: Any) -> None:
    values: dict[str, Any] = {"assistant_tokens": 1, "aligned_loss_tokens": None}
    values[field] = bad_value
    group = SyntheticGroup("bad", (SyntheticTrajectory(token_mean_loss=1.0, **values),), 1)

    with pytest.raises(WeightingContractError, match=field):
        validate_groups((group,))


def test_result_token_count_mutations_fail_closed() -> None:
    malformed = SyntheticTrajectory(
        results=(
            SyntheticResult(True, 1.0),
            SyntheticResult(1, 1.0, cast(Any, 1.5), history_role=ADDITIONAL_HISTORY_RESULT),
        )
    )

    with pytest.raises(WeightingContractError, match="assistant_tokens"):
        validate_groups((SyntheticGroup("bad", (malformed,), 1),))


@pytest.mark.parametrize("bad_floor", (True, 0, -1, float("nan"), float("inf"), float("-inf")))
def test_documented_floor_mutations_fail_closed_but_fractional_is_allowed(bad_floor: Any) -> None:
    with pytest.raises(WeightingContractError, match="documented_floor"):
        compare_weighting_policies(_groups(), documented_floor=bad_floor)

    assert compare_weighting_policies(_groups(), documented_floor=512.5)
    assert compare_weighting_policies(_groups(), documented_floor=1.5)


@pytest.mark.parametrize("bad_floor", (True, 0, -1, float("nan"), float("inf"), float("-inf")))
def test_policy_denominator_floor_mutations_fail_closed_but_fractional_is_allowed(
    bad_floor: Any,
) -> None:
    with pytest.raises(WeightingContractError, match="policy_denominator_floor"):
        art_unsloth_singleton_updates(_groups(), policy_denominator_floor=bad_floor)

    assert art_unsloth_singleton_updates(_groups(), policy_denominator_floor=512.5)
    assert art_unsloth_singleton_updates(_groups(), policy_denominator_floor=1.5)


@pytest.mark.parametrize(
    "groups",
    (
        (),
        (SyntheticGroup("empty", ()),),
        (SyntheticGroup("same", (SyntheticTrajectory(1, 1.0),)),) * 2,
        (SyntheticGroup("bad_reason", (SyntheticTrajectory(1, 1.0, retention_reason="unknown"),)),),
        (SyntheticGroup("bad_requested_k", (SyntheticTrajectory(1, 1.0),), requested_k=2),),
        (
            SyntheticGroup(
                "whole_trajectory_additional_history",
                (
                    SyntheticTrajectory(
                        1,
                        1.0,
                        eligible=False,
                        retention_reason=ADDITIONAL_HISTORY_PARTIAL_RETENTION,
                    ),
                ),
                1,
            ),
        ),
        (SyntheticGroup("no_results", (SyntheticTrajectory(results=()),), 1),),
    ),
)
def test_malformed_groups_fail_closed(groups: tuple[SyntheticGroup, ...]) -> None:
    with pytest.raises(WeightingContractError):
        validate_groups(groups)


def test_synthetic_comparison_records_exact_condition_and_mixed_history_quality_effect() -> None:
    comparison = build_synthetic_comparison()
    cases = {case["case"]: case for case in comparison["cases"]}

    assert comparison["status"] == STATUS_PROPOSED
    assert comparison["owner_decision_status"] == OWNER_DECISION_REQUIRED
    approximate = cases["unequal_assistant_lengths_equal_half_aligned_loss_ratios"]
    assert approximate["whole_packed_two_x_claim"]["exact_group_mean_condition_satisfied"] is False
    assert approximate["results"]["art_packed_batch_mean"][
        "k16_to_k8_coefficient_ratio"
    ] == pytest.approx(1.99999980020002)
    heterogeneous = cases["heterogeneous_source_coefficients_equal_group_means"]
    claim = heterogeneous["whole_packed_two_x_claim"]
    assert claim["exact_group_mean_condition_satisfied"] is True
    assert claim["uniform_per_trajectory_coefficient_sufficient_simplification"] is False
    assert heterogeneous["results"]["art_packed_batch_mean"]["k16_to_k8_coefficient_ratio"] == 2.0
    partial_count = cases["partial_retained_k14_equal_group_means"]
    partial_count_claim = partial_count["whole_packed_two_x_claim"]
    assert partial_count_claim["exact_group_mean_condition_satisfied"] is True
    assert partial_count_claim["exact_two_x_condition_satisfied"] is False
    assert partial_count_claim["retained_count_ratio_when_equal_means"] == 1.75
    assert partial_count["results"]["art_packed_batch_mean"]["k16_to_k8_coefficient_ratio"] == 1.75
    partial = cases["partial_retention_zero_advantage_long_result_and_additional_history"]
    assert partial["retention"][1]["requested_k"] == 16
    assert partial["retention"][1]["retained_k"] == 14
    mixed = partial["retention"][1]["trajectories"][13]
    assert mixed["eligible"] is True
    assert mixed["retention_reason"] == ADDITIONAL_HISTORY_PARTIAL_RETENTION
    assert (mixed["total_result_count"], mixed["retained_result_count"]) == (2, 1)
    assert mixed["pre_filter_assistant_tokens_total"] == 9_100
    assert mixed["retained_aligned_loss_tokens_total"] == 100
    assert mixed["results"][1]["history_role"] == ADDITIONAL_HISTORY_RESULT
    assert mixed["results"][1]["retention_reason"] == LONG_RESULT_TOKENIZATION_REMOVED
    effect = partial["trajectory_retention_quality_effects"][1]
    assert effect["mixed_result_trajectory_count"] == 1
    assert effect["mixed_to_complete_source_coefficient_ratio"] == pytest.approx(100 / 9_100)
    assert partial["results"]["owner_choice_B_requested_k_partial_mass"][
        "k16_to_k8_coefficient_ratio"
    ] == pytest.approx(14 / 16)


def test_contract_is_owner_decision_not_retained_k_recommendation() -> None:
    contract = build_proposed_contract()

    assert contract["status"] == STATUS_PROPOSED
    assert contract["owner_decision_status"] == OWNER_DECISION_REQUIRED
    assert contract["runtime_status"] == RUNTIME_BLOCKER
    assert "recommendation" not in contract
    assert len(contract["decision_matrix"]) == 3
    condition = contract["whole_packed_counterfactual_condition"]
    assert "M_retained_i / (T_total_i + 1e-6)" in condition["trajectory_equation"]
    assert "sum(c_k16)=2*sum(c_k8)" in condition["actual_group_condition"]
    assert "retained counts 16/8" in condition["actual_group_condition"]
    assert "retained_k16/retained_k8" in condition["partial_retention_rule"]
    assert "sufficient but not necessary" in condition["uniform_sufficient_simplification"]
    assert "approximate" in condition["approximation_note"]


def test_evidence_regeneration_is_deterministic_and_discloses_blocker(tmp_path: Path) -> None:
    first = write_dev_evidence(tmp_path / "first")
    second = write_dev_evidence(tmp_path / "second")

    for key in first:
        assert first[key].read_bytes() == second[key].read_bytes()
    contract = json.loads(first["contract"].read_text(encoding="utf-8"))
    lineage = json.loads(first["lineage"].read_text(encoding="utf-8"))
    analysis = first["analysis"].read_text(encoding="utf-8")
    assert contract["status"] == STATUS_PROPOSED
    assert contract["owner_decision_status"] == OWNER_DECISION_REQUIRED
    assert contract["runtime_status"] == RUNTIME_BLOCKER
    assert lineage["status"] == STATUS_PROPOSED
    assert lineage["lineage_verification_status"].startswith("LIMITED_")
    assert lineage["local_reference_checkout"]["dirty"] is False
    assert OWNER_DECISION_REQUIRED in analysis
    assert "approximate" in analysis
    assert "K16 runtime remains" in first["readme"].read_text(encoding="utf-8")


def test_module_does_not_touch_runtime_trainer() -> None:
    source = Path("phase6/s4r2_sr5_art_weighting_contract.py").read_text(encoding="utf-8")

    assert "train_grpo import" not in source
    assert "import art" not in source
    assert RUNTIME_BLOCKER in source
    assert STATUS_PROPOSED in source
