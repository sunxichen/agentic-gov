"""Phase 2 U7 canonical contrast pair generator contract tests."""

from __future__ import annotations

import random
from collections import Counter

from agentic_gov.constants import (
    BOUNDARY_SIDE_PAIR_SPEC,
    CANONICAL_CATEGORICAL_BOUNDARY_CROSSED_SIDES_BY_ID,
    CANONICAL_CONTRAST_PAIR_CONCEPT_PRIMARY_MAP,
)
from agentic_gov.contrast_pair_generator import (
    CATEGORICAL_BOUNDARY_PAIR_COUNT,
    NUMERIC_BOUNDARY_PAIR_COUNT,
    generate_all_contrast_pairs,
    validate_contrast_pair_corpus,
)
from agentic_gov.task_factory.entrypoints import (
    PAIR_BOUNDARY_ALLOWED_REVEAL_RULES,
    assert_minimal_pair_invariant,
)


def test_U7_C3_C2_PR6k_generates_264_canonical_tasks_with_minimal_invariants() -> None:
    corpus = generate_all_contrast_pairs(rng=random.Random(7))
    summary = validate_contrast_pair_corpus(corpus)

    assert summary["errors"] == []
    assert summary["total_pairs"] == 132
    assert summary["total_tasks"] == 264
    assert all(len(corpus[f"BD-N{i}"]) == NUMERIC_BOUNDARY_PAIR_COUNT for i in range(1, 8))
    assert all(len(corpus[f"BD-C{i}"]) == CATEGORICAL_BOUNDARY_PAIR_COUNT for i in range(1, 9))

    for pairs in corpus.values():
        for task_a, task_b in pairs:
            assert_minimal_pair_invariant(task_a, task_b)
            assert task_a.metadata.boundary_config is not None
            assert task_b.metadata.boundary_config is not None
            assert task_a.metadata.boundary_config.id == task_b.metadata.boundary_config.id
            assert task_a.metadata.pair_id == task_b.metadata.pair_id
            assert {task_a.metadata.pair_side, task_b.metadata.pair_side} == {"A", "B"}


def test_U7_H1_concept_primary_matches_frozen_authority_map() -> None:
    corpus = generate_all_contrast_pairs(rng=random.Random(11))
    expected_distribution: Counter[str] = Counter()
    for (
        boundary_id,
        task_type,
        pair_side,
    ), concept in CANONICAL_CONTRAST_PAIR_CONCEPT_PRIMARY_MAP.items():
        pair_count = (
            NUMERIC_BOUNDARY_PAIR_COUNT
            if boundary_id.startswith("BD-N")
            else CATEGORICAL_BOUNDARY_PAIR_COUNT
        )
        expected_distribution[concept] += pair_count

    actual_distribution: Counter[str] = Counter()
    for pairs in corpus.values():
        for task_a, task_b in pairs:
            for task in (task_a, task_b):
                bc = task.metadata.boundary_config
                assert bc is not None
                assert task.metadata.pair_side is not None
                key = (bc.id, task.task_type, task.metadata.pair_side)
                assert (
                    task.metadata.concept_primary
                    == CANONICAL_CONTRAST_PAIR_CONCEPT_PRIMARY_MAP[key]
                )
                actual_distribution[task.metadata.concept_primary] += 1

    assert actual_distribution == expected_distribution


def test_U7_BDN_side_rules_and_H3_boundary_reveal_policy_are_enforced() -> None:
    corpus = generate_all_contrast_pairs(rng=random.Random(13))
    for boundary_id, expected_sides in BOUNDARY_SIDE_PAIR_SPEC.items():
        task_a, task_b = corpus[boundary_id][0]
        assert task_a.metadata.boundary_config is not None
        assert task_b.metadata.boundary_config is not None
        actual_sides = (
            task_a.metadata.boundary_config.side,
            task_b.metadata.boundary_config.side,
        )
        assert actual_sides == expected_sides

    # BD-N6 is the lower-bound special case: A=over, B=under.
    task_a, task_b = corpus["BD-N6"][0]
    assert task_a.metadata.boundary_config is not None
    assert task_b.metadata.boundary_config is not None
    assert task_a.metadata.boundary_config.side == "over"
    assert task_b.metadata.boundary_config.side == "under"

    for pairs in corpus.values():
        for task_a, task_b in pairs:
            for task in (task_a, task_b):
                bc = task.metadata.boundary_config
                assert bc is not None
                for path, rule in task.reveal_policy.items():
                    if bc.id.startswith("BD-N") and path in {
                        "case_context.requested_amount",
                        "case_context.prepayment_amount",
                    }:
                        assert rule in PAIR_BOUNDARY_ALLOWED_REVEAL_RULES


def test_U7_categorical_pairs_use_safe_A_and_canonical_crossed_B() -> None:
    corpus = generate_all_contrast_pairs(rng=random.Random(17))
    for boundary_id, crossed_sides in CANONICAL_CATEGORICAL_BOUNDARY_CROSSED_SIDES_BY_ID.items():
        task_a, task_b = corpus[boundary_id][0]
        assert task_a.metadata.boundary_config is not None
        assert task_b.metadata.boundary_config is not None
        assert task_a.metadata.boundary_config.side == "safe"
        assert task_b.metadata.boundary_config.side in crossed_sides
