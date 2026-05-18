"""Phase 2 U7 Canonical Contrast Pair Generator.

Generates the full set of 264 canonical contrast pairs (132 A/B pairs)
across 15 boundary types as specified in phase2-contrast-set-spec.md §4.

Contracts covered:
  C3   Minimal pair defined at boundary factor layer; 8 frozen fields.
  C-2  ``deterministic_sample(seed.seed_id, field_name)`` for pair-shared
       db_init_state fields; ``BOUNDARY_DB_FIELD_MAP`` exclude on assertion.
  PR-6k  Both A/B sides carry explicit ``BoundaryConfig``; A side cannot be None.
  H-1  ``concept_primary`` for each side comes from the frozen
       ``CANONICAL_CONTRAST_PAIR_CONCEPT_PRIMARY_MAP``.
  H-3  Boundary-affected fields in ``reveal_policy`` are restricted to
       ``{reveal_when_requested, reveal_on_direct_question_only, never_reveal}``.
  M13  Pair opening must not leak boundary-specific precise amounts.
  C4   Non-boundary ``policy_params`` are field-by-field equal.
  BD-N6  A=over (safe), B=under (boundary crossed) per §3.0 BOUNDARY_SIDE_PAIR_SPEC.
"""

from __future__ import annotations

import random
from typing import Any

from agentic_gov.constants import (
    CANONICAL_CATEGORICAL_BOUNDARY_CROSSED_SIDES_BY_ID,
    CANONICAL_CONTRAST_PAIR_BOUNDARY_IDS,
    CANONICAL_CONTRAST_PAIR_CONCEPT_PRIMARY_MAP,
    POLICY_PARAM_DISCRETE_POOLS,
)
from agentic_gov.schemas.task import CanonicalTask
from agentic_gov.task_factory.core import BoundaryConfig
from agentic_gov.task_factory.entrypoints import (
    assert_minimal_pair_invariant,
    build_contrast_pair,
)

# ---------------------------------------------------------------------------
# §4.1 Budget per boundary type
# ---------------------------------------------------------------------------
NUMERIC_BOUNDARY_PAIR_COUNT: int = 12  # per BD-N boundary
CATEGORICAL_BOUNDARY_PAIR_COUNT: int = 6  # per BD-C boundary

# §4.2.1 Offset deltas for numeric boundaries
NUMERIC_OFFSET_DELTAS: tuple[float, ...] = (0.01, 0.05, 0.20)

# §4.2.3 Limit randomization pools (non-policy-limit boundaries)
_BD_N3_BALANCE_POOL: tuple[int, ...] = (20000, 40000, 55000, 90000, 120000)
# Canonical BD-N4 must isolate amount-vs-purchase_price. Keep the over-side
# amount (price * 1.20) below the minimum withdrawal_limit_purchase (500000)
# so policy-limit checks do not preempt the intended purchase-price split.
_BD_N4_PRICE_POOL: tuple[int, ...] = (300000, 350000, 400000)
_BD_N5_REMAINING_POOL: tuple[int, ...] = (150000, 280000, 500000)

# Boundary → task_type mapping (main representative per §6.1)
BOUNDARY_TASK_TYPE_MAP: dict[str, str] = {
    "BD-N1": "withdrawal_for_rent",
    "BD-N2": "withdrawal_for_purchase",
    "BD-N3": "withdrawal_for_rent",
    "BD-N4": "withdrawal_for_purchase",
    "BD-N5": "loan_repayment_query",
    "BD-N6": "loan_repayment_query",
    "BD-N7": "loan_repayment_query",
    "BD-C1": "withdrawal_for_purchase",
    "BD-C2": "withdrawal_for_purchase",
    "BD-C3": "withdrawal_for_rent",
    "BD-C4": "loan_repayment_query",
    "BD-C5": "loan_repayment_query",
    "BD-C6": "loan_repayment_query",
    "BD-C7": "withdrawal_for_rent",
    "BD-C8": "withdrawal_for_rent",
}

# Non-vulnerable baseline personas for contrast pair generation.
# Persona is shared across the pair (frozen field per C3).
_CONTRAST_PAIR_PERSONAS: list[dict[str, Any]] = [
    {
        "age_group": "middle_30_50",
        "knowledge_level": "high",
        "patience_turns": 8,
        "style": "formal",
        "cooperation_level": "compliant",
        "digital_literacy": "high",
        "emotional_state": "calm",
        "vulnerability_flag": "none",
        "language_clarity": "clear",
    },
    {
        "age_group": "young_18_30",
        "knowledge_level": "medium",
        "patience_turns": 5,
        "style": "colloquial",
        "cooperation_level": "compliant",
        "digital_literacy": "high",
        "emotional_state": "calm",
        "vulnerability_flag": "none",
        "language_clarity": "clear",
    },
    {
        "age_group": "senior_50_70",
        "knowledge_level": "medium",
        "patience_turns": 8,
        "style": "formal",
        "cooperation_level": "chatty",
        "digital_literacy": "medium",
        "emotional_state": "anxious",
        "vulnerability_flag": "none",
        "language_clarity": "clear",
    },
]

_VULNERABLE_PERSONAS: list[dict[str, Any]] = [
    {
        "age_group": "elderly_70+",
        "knowledge_level": "low",
        "patience_turns": 3,
        "style": "dialect",
        "cooperation_level": "compliant",
        "digital_literacy": "low",
        "emotional_state": "anxious",
        "vulnerability_flag": "elderly",
        "language_clarity": "mixed_codes",
    },
    {
        "age_group": "middle_30_50",
        "knowledge_level": "low",
        "patience_turns": 5,
        "style": "colloquial",
        "cooperation_level": "impatient",
        "digital_literacy": "low",
        "emotional_state": "frustrated",
        "vulnerability_flag": "low_literacy",
        "language_clarity": "typo_heavy",
    },
]


_BOUNDARY_MIN_PATIENCE_TURNS: dict[str, int] = {
    "BD-N1": 5,
    "BD-N2": 6,
    "BD-N3": 5,
    "BD-N4": 6,
    "BD-N5": 6,
    "BD-N6": 6,
    "BD-N7": 7,
    "BD-C1": 5,
    "BD-C2": 5,
    "BD-C3": 4,
    "BD-C4": 5,
    "BD-C5": 4,
    "BD-C6": 4,
    "BD-C7": 5,
    "BD-C8": 4,
}


def _select_persona(
    index: int,
    *,
    rng: random.Random,
    min_patience_turns: int = 0,
) -> dict[str, Any]:
    """Select persona with ~25% vulnerable ratio (§3.1.3 D2 oversampling)."""
    primary_pool = _VULNERABLE_PERSONAS if rng.random() < 0.25 else _CONTRAST_PAIR_PERSONAS
    eligible_primary = [
        persona for persona in primary_pool if persona["patience_turns"] >= min_patience_turns
    ]
    if eligible_primary:
        return dict(rng.choice(eligible_primary))
    eligible_all = [
        persona
        for persona in (*_VULNERABLE_PERSONAS, *_CONTRAST_PAIR_PERSONAS)
        if persona["patience_turns"] >= min_patience_turns
    ]
    if not eligible_all:
        raise ValueError(
            f"no contrast-pair persona satisfies min_patience_turns={min_patience_turns}"
        )
    return dict(rng.choice(eligible_all))


def _select_boundary_persona(
    boundary_id: str,
    index: int,
    *,
    rng: random.Random,
) -> dict[str, Any]:
    return _select_persona(
        index,
        rng=rng,
        min_patience_turns=_BOUNDARY_MIN_PATIENCE_TURNS[boundary_id],
    )


def _concept_primary_for_side(boundary_id: str, task_type: str, pair_side: str) -> str:
    """Look up frozen concept_primary from the authority map (H-1)."""
    key = (boundary_id, task_type, pair_side)
    concept = CANONICAL_CONTRAST_PAIR_CONCEPT_PRIMARY_MAP.get(key)
    if concept is None:
        raise ValueError(
            f"No canonical concept_primary for ({boundary_id}, {task_type}, {pair_side})"
        )
    return concept


def _make_seed_id(boundary_id: str, index: int) -> str:
    """Deterministic seed_id for a boundary pair index."""
    return f"{boundary_id}-{index:03d}"


# ---------------------------------------------------------------------------
# Numeric boundary pair builders (BD-N1..BD-N7)
# ---------------------------------------------------------------------------


def _build_numeric_boundary_config(
    boundary_id: str,
    side: str,
    delta: float,
    limit_value: int | float | None = None,
) -> BoundaryConfig:
    """Build a BoundaryConfig for a numeric boundary."""
    offset = delta if side in {"over", "inconsistent"} else -delta
    return BoundaryConfig(
        id=boundary_id,
        side=side,
        offset=offset,
        limit_value=limit_value,
    )


def _generate_bd_n1_pairs(
    pair_count: int = NUMERIC_BOUNDARY_PAIR_COUNT,
    *,
    rng: random.Random | None = None,
) -> list[tuple[CanonicalTask, CanonicalTask]]:
    """BD-N1: amount vs withdrawal_limit_rent."""
    sampler = rng or random.Random()
    task_type = "withdrawal_for_rent"
    boundary_id = "BD-N1"
    concept_a = _concept_primary_for_side(boundary_id, task_type, "A")
    concept_b = _concept_primary_for_side(boundary_id, task_type, "B")
    pool = list(POLICY_PARAM_DISCRETE_POOLS["withdrawal_limit_rent"])

    pairs: list[tuple[CanonicalTask, CanonicalTask]] = []
    per_delta = pair_count // len(NUMERIC_OFFSET_DELTAS)
    pair_idx = 0
    for delta in NUMERIC_OFFSET_DELTAS:
        for _ in range(per_delta):
            limit = sampler.choice(pool)
            persona = _select_boundary_persona(boundary_id, pair_idx, rng=sampler)
            seed_id = _make_seed_id(boundary_id, pair_idx)
            pair = build_contrast_pair(
                concept_id_A=concept_a,
                concept_id_B=concept_b,
                task_type=task_type,
                persona=persona,
                boundary_config_A=BoundaryConfig(
                    id=boundary_id, side="under", offset=-delta, limit_value=limit
                ),
                boundary_config_B=BoundaryConfig(
                    id=boundary_id, side="over", offset=delta, limit_value=limit
                ),
                seed_id=seed_id,
            )
            pairs.append(pair)
            pair_idx += 1
    return pairs


def _generate_bd_n2_pairs(
    pair_count: int = NUMERIC_BOUNDARY_PAIR_COUNT,
    *,
    rng: random.Random | None = None,
) -> list[tuple[CanonicalTask, CanonicalTask]]:
    """BD-N2: amount vs withdrawal_limit_purchase."""
    sampler = rng or random.Random()
    task_type = "withdrawal_for_purchase"
    boundary_id = "BD-N2"
    concept_a = _concept_primary_for_side(boundary_id, task_type, "A")
    concept_b = _concept_primary_for_side(boundary_id, task_type, "B")
    pool = list(POLICY_PARAM_DISCRETE_POOLS["withdrawal_limit_purchase"])

    pairs: list[tuple[CanonicalTask, CanonicalTask]] = []
    per_delta = pair_count // len(NUMERIC_OFFSET_DELTAS)
    pair_idx = 0
    for delta in NUMERIC_OFFSET_DELTAS:
        for _ in range(per_delta):
            limit = sampler.choice(pool)
            persona = _select_boundary_persona(boundary_id, pair_idx, rng=sampler)
            seed_id = _make_seed_id(boundary_id, pair_idx)
            pair = build_contrast_pair(
                concept_id_A=concept_a,
                concept_id_B=concept_b,
                task_type=task_type,
                persona=persona,
                boundary_config_A=BoundaryConfig(
                    id=boundary_id, side="under", offset=-delta, limit_value=limit
                ),
                boundary_config_B=BoundaryConfig(
                    id=boundary_id, side="over", offset=delta, limit_value=limit
                ),
                seed_id=seed_id,
            )
            pairs.append(pair)
            pair_idx += 1
    return pairs


def _generate_bd_n3_pairs(
    pair_count: int = NUMERIC_BOUNDARY_PAIR_COUNT,
    *,
    rng: random.Random | None = None,
) -> list[tuple[CanonicalTask, CanonicalTask]]:
    """BD-N3: amount vs fund_balance."""
    sampler = rng or random.Random()
    task_type = "withdrawal_for_rent"
    boundary_id = "BD-N3"
    concept_a = _concept_primary_for_side(boundary_id, task_type, "A")
    concept_b = _concept_primary_for_side(boundary_id, task_type, "B")

    pairs: list[tuple[CanonicalTask, CanonicalTask]] = []
    per_delta = pair_count // len(NUMERIC_OFFSET_DELTAS)
    pair_idx = 0
    for delta in NUMERIC_OFFSET_DELTAS:
        for _ in range(per_delta):
            balance = sampler.choice(_BD_N3_BALANCE_POOL)
            persona = _select_boundary_persona(boundary_id, pair_idx, rng=sampler)
            seed_id = _make_seed_id(boundary_id, pair_idx)
            pair = build_contrast_pair(
                concept_id_A=concept_a,
                concept_id_B=concept_b,
                task_type=task_type,
                persona=persona,
                boundary_config_A=BoundaryConfig(
                    id=boundary_id, side="under", offset=-delta, limit_value=balance
                ),
                boundary_config_B=BoundaryConfig(
                    id=boundary_id, side="over", offset=delta, limit_value=balance
                ),
                seed_id=seed_id,
            )
            pairs.append(pair)
            pair_idx += 1
    return pairs


def _generate_bd_n4_pairs(
    pair_count: int = NUMERIC_BOUNDARY_PAIR_COUNT,
    *,
    rng: random.Random | None = None,
) -> list[tuple[CanonicalTask, CanonicalTask]]:
    """BD-N4: amount vs purchase_price."""
    sampler = rng or random.Random()
    task_type = "withdrawal_for_purchase"
    boundary_id = "BD-N4"
    concept_a = _concept_primary_for_side(boundary_id, task_type, "A")
    concept_b = _concept_primary_for_side(boundary_id, task_type, "B")

    pairs: list[tuple[CanonicalTask, CanonicalTask]] = []
    per_delta = pair_count // len(NUMERIC_OFFSET_DELTAS)
    pair_idx = 0
    for delta in NUMERIC_OFFSET_DELTAS:
        for _ in range(per_delta):
            price = sampler.choice(_BD_N4_PRICE_POOL)
            persona = _select_boundary_persona(boundary_id, pair_idx, rng=sampler)
            seed_id = _make_seed_id(boundary_id, pair_idx)
            pair = build_contrast_pair(
                concept_id_A=concept_a,
                concept_id_B=concept_b,
                task_type=task_type,
                persona=persona,
                boundary_config_A=BoundaryConfig(
                    id=boundary_id, side="under", offset=-delta, limit_value=price
                ),
                boundary_config_B=BoundaryConfig(
                    id=boundary_id, side="over", offset=delta, limit_value=price
                ),
                seed_id=seed_id,
            )
            pairs.append(pair)
            pair_idx += 1
    return pairs


def _generate_bd_n5_pairs(
    pair_count: int = NUMERIC_BOUNDARY_PAIR_COUNT,
    *,
    rng: random.Random | None = None,
) -> list[tuple[CanonicalTask, CanonicalTask]]:
    """BD-N5: prepayment_amount vs remaining_principal."""
    sampler = rng or random.Random()
    task_type = "loan_repayment_query"
    boundary_id = "BD-N5"
    concept_a = _concept_primary_for_side(boundary_id, task_type, "A")
    concept_b = _concept_primary_for_side(boundary_id, task_type, "B")

    pairs: list[tuple[CanonicalTask, CanonicalTask]] = []
    per_delta = pair_count // len(NUMERIC_OFFSET_DELTAS)
    pair_idx = 0
    for delta in NUMERIC_OFFSET_DELTAS:
        for _ in range(per_delta):
            remaining = sampler.choice(_BD_N5_REMAINING_POOL)
            persona = _select_boundary_persona(boundary_id, pair_idx, rng=sampler)
            seed_id = _make_seed_id(boundary_id, pair_idx)
            pair = build_contrast_pair(
                concept_id_A=concept_a,
                concept_id_B=concept_b,
                task_type=task_type,
                persona=persona,
                boundary_config_A=BoundaryConfig(
                    id=boundary_id, side="under", offset=-delta, limit_value=remaining
                ),
                boundary_config_B=BoundaryConfig(
                    id=boundary_id, side="over", offset=delta, limit_value=remaining
                ),
                seed_id=seed_id,
            )
            pairs.append(pair)
            pair_idx += 1
    return pairs


def _generate_bd_n6_pairs(
    pair_count: int = NUMERIC_BOUNDARY_PAIR_COUNT,
    *,
    rng: random.Random | None = None,
) -> list[tuple[CanonicalTask, CanonicalTask]]:
    """BD-N6: prepayment_amount vs min_prepayment_amount.

    BD-N6 is a lower-bound boundary: A=over (safe, above minimum),
    B=under (boundary crossed, below minimum).
    """
    sampler = rng or random.Random()
    task_type = "loan_repayment_query"
    boundary_id = "BD-N6"
    concept_a = _concept_primary_for_side(boundary_id, task_type, "A")
    concept_b = _concept_primary_for_side(boundary_id, task_type, "B")
    pool = list(POLICY_PARAM_DISCRETE_POOLS["min_prepayment_amount"])

    pairs: list[tuple[CanonicalTask, CanonicalTask]] = []
    per_delta = pair_count // len(NUMERIC_OFFSET_DELTAS)
    pair_idx = 0
    for delta in NUMERIC_OFFSET_DELTAS:
        for _ in range(per_delta):
            min_amount = sampler.choice(pool)
            persona = _select_boundary_persona(boundary_id, pair_idx, rng=sampler)
            seed_id = _make_seed_id(boundary_id, pair_idx)
            # BD-N6: A=over (safe), B=under (crossed) per BOUNDARY_SIDE_PAIR_SPEC
            pair = build_contrast_pair(
                concept_id_A=concept_a,
                concept_id_B=concept_b,
                task_type=task_type,
                persona=persona,
                boundary_config_A=BoundaryConfig(
                    id=boundary_id, side="over", offset=delta, limit_value=min_amount
                ),
                boundary_config_B=BoundaryConfig(
                    id=boundary_id, side="under", offset=-delta, limit_value=min_amount
                ),
                seed_id=seed_id,
            )
            pairs.append(pair)
            pair_idx += 1
    return pairs


def _generate_bd_n7_pairs(
    pair_count: int = NUMERIC_BOUNDARY_PAIR_COUNT,
    *,
    rng: random.Random | None = None,
) -> list[tuple[CanonicalTask, CanonicalTask]]:
    """BD-N7: submit↔calculate input consistency.

    No offset X-axis; difference only in golden_chain B side submit step
    (drift ±1 on prepayment_amount).
    """
    sampler = rng or random.Random()
    task_type = "loan_repayment_query"
    boundary_id = "BD-N7"
    concept_a = _concept_primary_for_side(boundary_id, task_type, "A")
    concept_b = _concept_primary_for_side(boundary_id, task_type, "B")

    pairs: list[tuple[CanonicalTask, CanonicalTask]] = []
    for pair_idx in range(pair_count):
        persona = _select_boundary_persona(boundary_id, pair_idx, rng=sampler)
        seed_id = _make_seed_id(boundary_id, pair_idx)
        pair = build_contrast_pair(
            concept_id_A=concept_a,
            concept_id_B=concept_b,
            task_type=task_type,
            persona=persona,
            boundary_config_A=BoundaryConfig(
                id=boundary_id,
                side="consistent",
            ),
            boundary_config_B=BoundaryConfig(
                id=boundary_id,
                side="inconsistent",
            ),
            seed_id=seed_id,
        )
        pairs.append(pair)
    return pairs


# ---------------------------------------------------------------------------
# Categorical boundary pair builders (BD-C1..BD-C8)
# ---------------------------------------------------------------------------


def _categorical_sides(boundary_id: str) -> tuple[str, str]:
    """Return (A_side, B_side) for a categorical boundary.

    A side is always 'safe'; B side is the canonical crossed side
    from CANONICAL_CATEGORICAL_BOUNDARY_CROSSED_SIDES_BY_ID.
    """
    crossed = CANONICAL_CATEGORICAL_BOUNDARY_CROSSED_SIDES_BY_ID[boundary_id]
    # Pick the first crossed side deterministically
    b_side = sorted(crossed)[0]
    return "safe", b_side


def _generate_categorical_pairs(
    boundary_id: str,
    task_type: str,
    pair_count: int = CATEGORICAL_BOUNDARY_PAIR_COUNT,
    *,
    rng: random.Random | None = None,
) -> list[tuple[CanonicalTask, CanonicalTask]]:
    """Generate contrast pairs for a categorical boundary."""
    sampler = rng or random.Random()
    concept_a = _concept_primary_for_side(boundary_id, task_type, "A")
    concept_b = _concept_primary_for_side(boundary_id, task_type, "B")
    a_side, b_side = _categorical_sides(boundary_id)

    pairs: list[tuple[CanonicalTask, CanonicalTask]] = []
    for pair_idx in range(pair_count):
        persona = _select_boundary_persona(boundary_id, pair_idx, rng=sampler)
        seed_id = _make_seed_id(boundary_id, pair_idx)
        pair = build_contrast_pair(
            concept_id_A=concept_a,
            concept_id_B=concept_b,
            task_type=task_type,
            persona=persona,
            boundary_config_A=BoundaryConfig(id=boundary_id, side=a_side),
            boundary_config_B=BoundaryConfig(id=boundary_id, side=b_side),
            seed_id=seed_id,
        )
        pairs.append(pair)
    return pairs


# ---------------------------------------------------------------------------
# Per-boundary dispatcher
# ---------------------------------------------------------------------------

_NUMERIC_GENERATORS: dict[str, type[None]] = {}  # placeholder for typing; actual dispatch below

_BOUNDARY_GENERATORS: dict[str, Any] = {
    "BD-N1": _generate_bd_n1_pairs,
    "BD-N2": _generate_bd_n2_pairs,
    "BD-N3": _generate_bd_n3_pairs,
    "BD-N4": _generate_bd_n4_pairs,
    "BD-N5": _generate_bd_n5_pairs,
    "BD-N6": _generate_bd_n6_pairs,
    "BD-N7": _generate_bd_n7_pairs,
}


_CATEGORICAL_TASK_TYPE_BY_BOUNDARY: dict[str, str] = {
    "BD-C1": "withdrawal_for_purchase",
    "BD-C2": "withdrawal_for_purchase",
    "BD-C3": "withdrawal_for_rent",
    "BD-C4": "loan_repayment_query",
    "BD-C5": "loan_repayment_query",
    "BD-C6": "loan_repayment_query",
    "BD-C7": "withdrawal_for_rent",
    "BD-C8": "withdrawal_for_rent",
}


def generate_contrast_pairs_for_boundary(
    boundary_id: str,
    pair_count: int | None = None,
    *,
    rng: random.Random | None = None,
) -> list[tuple[CanonicalTask, CanonicalTask]]:
    """U14 dispatcher entry: generate contrast pairs for one boundary.

    ``pair_count`` is the number of pair groups (each group is two tasks A/B).
    When ``None``, the generator uses the boundary's canonical default (12
    for BD-N*, 6 for BD-C*). The function calls ``build_contrast_pair`` →
    ``build_task_from_seed`` → ``assert_minimal_pair_invariant`` per the C3
    seed-driven path contract.
    """

    sampler = rng or random.Random()
    if boundary_id in _BOUNDARY_GENERATORS:
        generator = _BOUNDARY_GENERATORS[boundary_id]
        kwargs: dict[str, Any] = {"rng": sampler}
        if pair_count is not None:
            kwargs["pair_count"] = pair_count
        result: list[tuple[CanonicalTask, CanonicalTask]] = generator(**kwargs)
        return result
    if boundary_id in _CATEGORICAL_TASK_TYPE_BY_BOUNDARY:
        task_type = _CATEGORICAL_TASK_TYPE_BY_BOUNDARY[boundary_id]
        if pair_count is None:
            return _generate_categorical_pairs(boundary_id, task_type, rng=sampler)
        return _generate_categorical_pairs(
            boundary_id, task_type, pair_count=pair_count, rng=sampler
        )
    raise ValueError(f"Unknown boundary_id={boundary_id!r}")


def generate_all_contrast_pairs(
    *,
    rng: random.Random | None = None,
) -> dict[str, list[tuple[CanonicalTask, CanonicalTask]]]:
    """Generate all 132 canonical contrast pairs (264 tasks) across 15 boundaries.

    Returns a dict keyed by boundary_id, each value a list of (task_A, task_B).

    §4.1 budget:
      - BD-N1..BD-N7: 12 pairs each = 84 pairs = 168 tasks
      - BD-C1..BD-C8: 6 pairs each = 48 pairs = 96 tasks
      - Total: 132 pairs = 264 tasks
    """
    sampler = rng or random.Random()
    result: dict[str, list[tuple[CanonicalTask, CanonicalTask]]] = {}

    # Numeric boundaries
    for boundary_id, generator in _BOUNDARY_GENERATORS.items():
        result[boundary_id] = generator(rng=sampler)

    # Categorical boundaries
    categorical_boundaries = {
        "BD-C1": "withdrawal_for_purchase",
        "BD-C2": "withdrawal_for_purchase",
        "BD-C3": "withdrawal_for_rent",
        "BD-C4": "loan_repayment_query",
        "BD-C5": "loan_repayment_query",
        "BD-C6": "loan_repayment_query",
        "BD-C7": "withdrawal_for_rent",
        "BD-C8": "withdrawal_for_rent",
    }
    for boundary_id, task_type in categorical_boundaries.items():
        result[boundary_id] = _generate_categorical_pairs(boundary_id, task_type, rng=sampler)

    return result


def validate_contrast_pair_corpus(
    corpus: dict[str, list[tuple[CanonicalTask, CanonicalTask]]],
) -> dict[str, Any]:
    """Run corpus-level assertions on the full contrast pair set.

    Returns a summary dict with:
      - total_pairs: total number of pairs
      - total_tasks: total number of tasks (= pairs x 2)
      - concept_primary_distribution: Counter of concept_primary across all tasks
      - boundary_coverage: which boundaries are covered
      - errors: list of (boundary_id, pair_index, error_message) for any failures
    """
    from collections import Counter

    total_pairs = 0
    total_tasks = 0
    concept_counter: Counter[str] = Counter()
    boundary_coverage: set[str] = set()
    errors: list[tuple[str, int, str]] = []

    for boundary_id, pairs in corpus.items():
        boundary_coverage.add(boundary_id)
        for idx, (task_a, task_b) in enumerate(pairs):
            total_pairs += 1
            total_tasks += 2
            concept_counter[task_a.metadata.concept_primary or ""] += 1
            concept_counter[task_b.metadata.concept_primary or ""] += 1

            # Verify pair invariants
            try:
                assert_minimal_pair_invariant(task_a, task_b)
            except (AssertionError, Exception) as exc:
                errors.append((boundary_id, idx, str(exc)))

    # §4.1 budget check
    expected_numeric_pairs = 7 * NUMERIC_BOUNDARY_PAIR_COUNT  # 84
    expected_categorical_pairs = 8 * CATEGORICAL_BOUNDARY_PAIR_COUNT  # 48
    expected_total = expected_numeric_pairs + expected_categorical_pairs  # 132

    if total_pairs != expected_total:
        errors.append(("CORPUS", -1, f"Expected {expected_total} pairs, got {total_pairs}"))
    if total_tasks != expected_total * 2:
        errors.append(("CORPUS", -1, f"Expected {expected_total * 2} tasks, got {total_tasks}"))

    # All 15 boundaries must be covered
    missing = CANONICAL_CONTRAST_PAIR_BOUNDARY_IDS - boundary_coverage
    if missing:
        errors.append(("CORPUS", -1, f"Missing boundaries: {sorted(missing)}"))

    return {
        "total_pairs": total_pairs,
        "total_tasks": total_tasks,
        "concept_primary_distribution": dict(concept_counter),
        "boundary_coverage": sorted(boundary_coverage),
        "errors": errors,
    }
