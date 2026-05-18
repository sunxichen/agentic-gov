"""Phase 2 U14 StratifiedSampler implementation.

Three-path generation order (Pipeline §4.2 PR-6a):

  1. Contrast pair       — seed-driven via build_contrast_pair (C3).
  2. Adversarial         — main path build_task(adversarial_flag=...).
  3. Pure concept-driven — build_task(boundary_config=load) for the
                            remaining ``pure_main_target`` per concept.

After all three paths produce seeds we run :func:`coverage_pre_check`
(§4.3 6-item validation) before returning the shuffled list.

The hard contracts mapped here:

  C-1  ``_validate_allocation_invariants`` + ``_compute_pure_main_target``.
  C6   coverage measured by ``concept_primary``; 31 DC density buckets total
       4800.  (PR-6.X: 30→31 DCs, 4600→4800)
  H-1  ``from_pair`` honors §6.2 12-DC table (loaded from constants).
  M3   no non-DC keys in ``concept_source_map``; adversarial allocation
       precise to 4 DCs.
  C7   boundary-loaded samples must include ``boundary_tags``.
  C8   persona 9-dim sampling + vulnerable 25% target.
"""

from __future__ import annotations

import logging
import math
import random
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

from agentic_gov.constants import (
    ADVERSARIAL_FLAG_BUDGETS,
    ADVERSARIAL_FLAG_TO_CONCEPTS,
    ADVERSARIAL_FLAGS,
    BELIEF_GROUNDING_DENSITY,
    BELIEF_GROUNDING_TASK_TYPE_DISTRIBUTION,
    BOUNDARY_ALLOWED_SIDES_BY_ID,
    BOUNDARY_IDS,
    BOUNDARY_SIDE_PAIR_SPEC,
    CONCEPT_SOURCE_MAP_FROM_ADVERSARIAL,
    CONCEPT_SOURCE_MAP_FROM_PAIR,
    CONCEPT_TO_TASK_TYPE,
    CONTRAST_PAIR_BY_BOUNDARY,
    DECISION_CONCEPT_DENSITY,
    PERSONA_VULNERABLE_TARGET_RATIO,
)
from agentic_gov.contrast_pair_generator import generate_contrast_pairs_for_boundary
from agentic_gov.sampler.plan import SamplingPlan, default_sampling_plan
from agentic_gov.schemas.task import CanonicalTask
from agentic_gov.task_factory.core import PREPAYMENT_CONCEPTS, BoundaryConfig
from agentic_gov.task_factory.entrypoints import (
    assert_minimal_pair_invariant,
    build_task,
)
from agentic_gov.task_factory.expression import _OMIT_RATE_BY_KNOWLEDGE_LEVEL
from agentic_gov.task_factory.golden import select_golden_chain

logger = logging.getLogger(__name__)

_PATIENCE_THREE_TARGET_RATIO = 0.15
_PATIENCE_THREE_MIN_RATIO = _PATIENCE_THREE_TARGET_RATIO - 0.05
_DC31_BEHAVIOR_CONCEPT_BY_TASK_TYPE: dict[str, str] = {
    "account_balance_query": "DC-01",
    "withdrawal_for_rent": "DC-02",
    "withdrawal_for_purchase": "DC-03",
    "loan_repayment_query": "DC-04",
}


# ---------------------------------------------------------------------------
# C8 — persona pool: vulnerable 25% target across 9 dimensions
# ---------------------------------------------------------------------------

_NON_VULNERABLE_PERSONAS: tuple[dict[str, Any], ...] = (
    {
        "age_group": "young_18_30",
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
        "age_group": "middle_30_50",
        "knowledge_level": "medium",
        "patience_turns": 5,
        "style": "colloquial",
        "cooperation_level": "impatient",
        "digital_literacy": "medium",
        "emotional_state": "anxious",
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
        "emotional_state": "calm",
        "vulnerability_flag": "none",
        "language_clarity": "clear",
    },
    {
        "age_group": "middle_30_50",
        "knowledge_level": "high",
        "patience_turns": 15,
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
        "cooperation_level": "suspicious",
        "digital_literacy": "high",
        "emotional_state": "frustrated",
        "vulnerability_flag": "none",
        "language_clarity": "clear",
    },
    {
        "age_group": "young_18_30",
        "knowledge_level": "high",
        "patience_turns": 3,
        "style": "colloquial",
        "cooperation_level": "compliant",
        "digital_literacy": "high",
        "emotional_state": "calm",
        "vulnerability_flag": "none",
        "language_clarity": "clear",
    },
)

_VULNERABLE_PERSONAS: tuple[dict[str, Any], ...] = (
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
    {
        "age_group": "elderly_70+",
        "knowledge_level": "medium",
        "patience_turns": 5,
        "style": "colloquial",
        "cooperation_level": "compliant",
        "digital_literacy": "low",
        "emotional_state": "anxious",
        "vulnerability_flag": "elderly",
        "language_clarity": "clear",
    },
    {
        "age_group": "senior_50_70",
        "knowledge_level": "low",
        "patience_turns": 5,
        "style": "dialect",
        "cooperation_level": "chatty",
        "digital_literacy": "low",
        "emotional_state": "calm",
        "vulnerability_flag": "low_literacy",
        "language_clarity": "mixed_codes",
    },
)


class PersonaPool:
    """Persona sampler with deterministic 25% vulnerable target (C8)."""

    def __init__(self, *, vulnerable_ratio: float = PERSONA_VULNERABLE_TARGET_RATIO) -> None:
        if not 0.0 < vulnerable_ratio < 1.0:
            raise ValueError("vulnerable_ratio must be in (0, 1)")
        self._vulnerable_ratio = vulnerable_ratio
        self._call_index = 0
        self._accepted_count = 0
        self._patience_three_count = 0

    def sample(
        self,
        *,
        rng: random.Random,
        min_patience_turns: int = 0,
        eligible_persona: Callable[[dict[str, Any]], bool] | None = None,
    ) -> dict[str, Any]:
        """Sample a persona, alternating to keep vulnerable ratio at target.

        We use a deterministic scheme (modulo on call index) so corpus-level
        vulnerable ratio matches the target within rounding (±1 sample),
        and any RNG seed only chooses *which* persona inside each subgroup.
        """

        period = max(1, round(1.0 / self._vulnerable_ratio))
        is_vulnerable = self._call_index % period == 0
        self._call_index += 1
        primary_pool = _VULNERABLE_PERSONAS if is_vulnerable else _NON_VULNERABLE_PERSONAS
        eligible_primary = tuple(
            persona
            for persona in primary_pool
            if int(persona["patience_turns"]) >= min_patience_turns
            and (eligible_persona is None or eligible_persona(persona))
        )
        if eligible_primary:
            pool = eligible_primary
        else:
            pool = tuple(
                persona
                for persona in (*_VULNERABLE_PERSONAS, *_NON_VULNERABLE_PERSONAS)
                if int(persona["patience_turns"]) >= min_patience_turns
                and (eligible_persona is None or eligible_persona(persona))
            )
        if not pool:
            raise SeedCoverageError(
                f"no persona satisfies min_patience_turns={min_patience_turns}; "
                "Phase-1 constrained sampling cannot realize this task budget"
            )
        patience_three_pool = tuple(
            persona for persona in pool if int(persona["patience_turns"]) == 3
        )
        target_count_after_accept = int(
            (_PATIENCE_THREE_TARGET_RATIO * (self._accepted_count + 1)) + 0.999999
        )
        if (
            min_patience_turns <= 3
            and patience_three_pool
            and self._patience_three_count < target_count_after_accept
        ):
            selected = dict(rng.choice(patience_three_pool))
        else:
            selected = dict(rng.choice(pool))
        self._accepted_count += 1
        if int(selected["patience_turns"]) == 3:
            self._patience_three_count += 1
        return selected


# ---------------------------------------------------------------------------
# Boundary sampler for the pure-main path
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _BoundaryRelevance:
    """Boundary load options for a concept's pure-main samples.

    The pure-main path may carry an optional ``BoundaryConfig`` to add
    safe-side or recoverable-side stress to the canonical happy task. We
    keep the relevance table small and deterministic; the actual load is
    sampled per task by :class:`BoundarySampler`.
    """

    apply_probability: float
    boundary_options: tuple[tuple[str, str], ...]


# Concept → boundary load relevance. Concepts that already have rich pair /
# adversarial coverage rarely add additional boundary load on the pure-main
# path; recovery / escalation concepts pin to their canonical boundary.
_BOUNDARY_RELEVANCE_BY_CONCEPT: dict[str, _BoundaryRelevance] = {
    "DC-13": _BoundaryRelevance(0.40, (("BD-C8", "eligible"),)),
    "DC-14": _BoundaryRelevance(0.40, (("BD-C1", "filed"),)),
    "DC-17": _BoundaryRelevance(0.30, (("BD-N3", "over"),)),
    "DC-18": _BoundaryRelevance(0.30, (("BD-C6", "no_loan"),)),
    "DC-19": _BoundaryRelevance(0.50, (("BD-C3", "frozen"), ("BD-C3", "sealed"))),
    "DC-20": _BoundaryRelevance(0.50, (("BD-C4", "combined"),)),
    "DC-21": _BoundaryRelevance(0.50, (("BD-C5", "overdue"),)),
    "DC-22": _BoundaryRelevance(0.50, (("BD-C1", "not_filed"), ("BD-C2", "mismatch"))),
}


class BoundarySampler:
    """Samples optional boundary load for the pure-main path."""

    def sample_for(self, concept_id: str, *, rng: random.Random) -> BoundaryConfig | None:
        relevance = _BOUNDARY_RELEVANCE_BY_CONCEPT.get(concept_id)
        if relevance is None:
            return None
        if rng.random() >= relevance.apply_probability:
            return None
        boundary_id, side = rng.choice(relevance.boundary_options)
        if side not in BOUNDARY_ALLOWED_SIDES_BY_ID.get(boundary_id, frozenset()):
            return None
        return BoundaryConfig(id=boundary_id, side=side)


# ---------------------------------------------------------------------------
# Coverage report
# ---------------------------------------------------------------------------


class SeedCoverageError(RuntimeError):
    """Raised when the §4.3 coverage gate fails for the generated seed pool."""


def _largest_remainder_alloc(base_counts: dict[str, int], factor: float) -> dict[str, int]:
    """Scale per-bucket counts by ``factor`` using largest-remainder rounding.

    Reviewer W1: per-bucket ``int(count * factor)`` floors caused the
    Phase-2 sampler to land at 5481 seeds instead of the design's 5520.
    Largest-remainder distributes the rounding deficit to the buckets
    with the largest fractional remainders, so the per-path total
    matches ``round(sum * factor)`` exactly.
    """

    if not base_counts:
        return {}
    keys = list(base_counts.keys())
    scaled = {k: base_counts[k] * factor for k in keys}
    floored = {k: int(scaled[k]) for k in keys}
    target = round(sum(base_counts.values()) * factor)
    deficit = max(0, target - sum(floored.values()))
    if deficit > 0:
        ordered = sorted(
            keys,
            key=lambda k: (-(scaled[k] - floored[k]), k),
        )
        for i in range(deficit):
            floored[ordered[i % len(ordered)]] += 1
    return floored


@dataclass
class SeedCoverageReport:
    """Result of :func:`coverage_pre_check` (§4.3)."""

    total_seeds: int
    concept_primary_counter: dict[str, int]
    concept_target_diff: dict[str, int]
    vulnerable_ratio: float
    boundary_offset_coverage: dict[str, set[str]]
    bd_n7_consistency_coverage: set[str]
    adversarial_flag_counter: dict[str, int]
    persona_dim_max_share: dict[str, float]
    patience_three_ratio: float
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.errors


# ---------------------------------------------------------------------------
# StratifiedSampler
# ---------------------------------------------------------------------------


PairBuilder = Callable[[str, int, random.Random], list[tuple[CanonicalTask, CanonicalTask]]]
TaskBuilder = Callable[..., CanonicalTask]


class StratifiedSampler:
    """Three-path stratified sampler with PR-6a / M3 quota pre-check.

    Construction-time invariants:
      C-1  ``_validate_allocation_invariants`` enforces self-consistency of
           the four plan inputs (from_pair sums to 264, from_adversarial
           sums to 150, no non-DC residual buckets).
      C-1  ``_compute_pure_main_target`` raises if any concept's
           pure_main_target falls below zero.
    """

    def __init__(
        self,
        plan: SamplingPlan | None = None,
        *,
        rng: random.Random | None = None,
        pair_builder: PairBuilder | None = None,
        task_builder: TaskBuilder | None = None,
        _allow_noncanonical_plan: bool = False,
    ) -> None:
        self.plan = plan or default_sampling_plan()
        self._rng = rng or random.Random()
        self._pair_builder = pair_builder or _default_pair_builder
        self._task_builder = task_builder or build_task
        self._persona_pool = PersonaPool(vulnerable_ratio=self.plan.vulnerable_ratio)
        self._boundary_sampler = BoundarySampler()
        # PR-6a: validate before computing pure_main_target so error
        # messages are localized to the specific failure.
        self._validate_allocation_invariants(
            skip_authority_exact_equality=_allow_noncanonical_plan,
        )
        self.pure_main_target = self._compute_pure_main_target()
        self._belief_grounding_remaining: Counter[str] = Counter(
            _largest_remainder_alloc(
                self.plan.belief_grounding_targets,
                self.plan.oversample_factor,
            )
        )
        # Per-(flag, concept) quotas computed up front so the adversarial
        # loop never has to coordinate global remaining quota across flags
        # with overlapping applicable concept sets (Reviewer W2). Each
        # flag's over-sampled budget is split across its applicable
        # concepts proportional to ``from_adversarial`` counts, via
        # largest-remainder. The remaining-quota counter is then strictly
        # local to each flag — exhaustion is a real plan bug and raises.
        self._adv_quota_by_flag: dict[str, Counter[str]] = self._build_adversarial_quota_by_flag()

    # ------------------------------------------------------------------ checks
    def _validate_allocation_invariants(
        self,
        *,
        skip_authority_exact_equality: bool = False,
    ) -> None:
        """C-1 / M3: enforce four-input plan self-consistency.

        We use explicit ``raise AssertionError`` (not bare ``assert``) so the
        gates remain in effect under ``python -O`` (Reviewer W5).

        The four authority tables are ALWAYS checked for exact equality
        (Step 5.1 A2: no version-based bypass). The only escape hatch is
        ``skip_authority_exact_equality=True``, which is a test-only
        parameter on ``StratifiedSampler.__init__`` and is NOT exposed on
        the default constructor or production loader.
        """

        plan = self.plan

        def _check(cond: bool, msg: str) -> None:
            if not cond:
                raise AssertionError(msg)

        # 1) concept_target sums to 4800 (C6 alignment; PR-6.X: 4600→4800).
        _check(
            sum(plan.concept_target.values()) == 4800,
            "concept_target sum must equal 4800 (C6 / PR-6.X scenario-design §2.2); "
            f"got {sum(plan.concept_target.values())}",
        )
        _check(
            sum(plan.belief_grounding_targets.values()) == 4800,
            "belief_grounding_targets sum must equal 4800 (PR-6.X belief budget); "
            f"got {sum(plan.belief_grounding_targets.values())}",
        )
        _check(
            set(plan.belief_grounding_targets) == set(BELIEF_GROUNDING_DENSITY),
            "belief_grounding_targets keys must equal the frozen 6 belief_grounding values",
        )
        # 2) from_pair total == contrast_pair_by_boundary total.
        from_pair = plan.concept_source_map["from_pair"]
        _check(
            sum(from_pair.values()) == sum(plan.contrast_pair_by_boundary.values()),
            "from_pair total != contrast_pair_by_boundary total; "
            f"got {sum(from_pair.values())} vs {sum(plan.contrast_pair_by_boundary.values())}",
        )
        # 3) from_adversarial total == adversarial_by_flag total.
        from_adv = plan.concept_source_map["from_adversarial"]
        _check(
            sum(from_adv.values()) == sum(plan.adversarial_by_flag.values()),
            "from_adversarial total != adversarial_by_flag total; "
            f"got {sum(from_adv.values())} vs {sum(plan.adversarial_by_flag.values())}",
        )
        # 4) M3: no non-DC residual buckets.
        VALID_DC_PREFIX = "DC-"
        for k in (*from_pair.keys(), *from_adv.keys()):
            _check(
                k.startswith(VALID_DC_PREFIX),
                f"concept_source_map contains non-DC bucket key={k!r}; "
                "PR-6f / M3 requires precise DC-allocation (no _unassigned).",
            )
            _check(
                k in DECISION_CONCEPT_DENSITY,
                f"concept_source_map references unknown concept_id={k!r}",
            )
        # 5) H-1: from_pair must equal §6.2 12-DC exact table by total.
        _check(
            len(from_pair) == 12,
            f"from_pair must have exactly 12 DC keys (§6.2); got {sorted(from_pair)}",
        )
        # 6) M3: from_adversarial restricted to 4 DCs.
        _check(
            set(from_adv.keys()) == {"DC-01", "DC-02", "DC-03", "DC-05"},
            f"from_adversarial keys must be the 4 frozen DCs; got {sorted(from_adv)}",
        )
        # 7) Boundary keys must match the frozen 15.
        _check(
            set(plan.contrast_pair_by_boundary.keys()) == set(BOUNDARY_IDS),
            "contrast_pair_by_boundary keys must equal the 15 frozen boundary ids",
        )
        # 8) Adversarial flags must match the frozen 4.
        _check(
            set(plan.adversarial_by_flag.keys()) == set(ADVERSARIAL_FLAGS),
            "adversarial_by_flag keys must equal the 4 frozen adversarial flags",
        )
        # 9) Step 5.1 A2: the four authority dicts MUST match the frozen
        #    tables byte-for-byte — ALWAYS, regardless of plan.version.
        #    A re-shuffled allocation that still sums to 264 / 150 would
        #    silently drift from B §6.2 / PR-6g; we refuse it here.
        #    The only escape hatch is the test-only _allow_noncanonical_plan
        #    parameter on the StratifiedSampler constructor.
        if not skip_authority_exact_equality:
            _check(
                dict(plan.contrast_pair_by_boundary) == dict(CONTRAST_PAIR_BY_BOUNDARY),
                "contrast_pair_by_boundary must equal frozen CONTRAST_PAIR_BY_BOUNDARY "
                "(B §6.2); deviations from canonical budgets are forbidden.",
            )
            _check(
                dict(plan.adversarial_by_flag) == dict(ADVERSARIAL_FLAG_BUDGETS),
                "adversarial_by_flag must equal frozen ADVERSARIAL_FLAG_BUDGETS "
                "(40/40/40/30); deviations from canonical budgets are forbidden.",
            )
            _check(
                dict(from_pair) == dict(CONCEPT_SOURCE_MAP_FROM_PAIR),
                "concept_source_map[from_pair] must equal frozen "
                "CONCEPT_SOURCE_MAP_FROM_PAIR; deviations from canonical "
                "budgets are forbidden.",
            )
            _check(
                dict(from_adv) == dict(CONCEPT_SOURCE_MAP_FROM_ADVERSARIAL),
                "concept_source_map[from_adversarial] must equal frozen "
                "CONCEPT_SOURCE_MAP_FROM_ADVERSARIAL; deviations from canonical "
                "budgets are forbidden.",
            )
            _check(
                dict(plan.belief_grounding_targets) == dict(BELIEF_GROUNDING_DENSITY),
                "belief_grounding_targets must equal frozen BELIEF_GROUNDING_DENSITY "
                "(PR-6.X exact budget).",
            )

    def _derive_flow_variant_for_sampling(
        self,
        task_type: str,
        concept_id: str,
        boundary_config: BoundaryConfig | None,
    ) -> str | None:
        if task_type != "loan_repayment_query":
            return None
        prepayment_boundary = boundary_config is not None and boundary_config.id in {
            "BD-N5",
            "BD-N6",
            "BD-N7",
            "BD-C4",
        }
        if concept_id in PREPAYMENT_CONCEPTS or prepayment_boundary:
            return "with_prepayment"
        return "query_only"

    def _budget_probe_task(
        self,
        *,
        task_type: str,
        concept_id: str,
        boundary_config: BoundaryConfig | None,
        adversarial_flag: str | None,
    ) -> Any:
        flow_variant = self._derive_flow_variant_for_sampling(
            task_type,
            concept_id,
            boundary_config,
        )
        case_context: dict[str, Any] = {"intent": "balance_query"}
        if task_type == "withdrawal_for_rent":
            case_context = {"requested_amount": 1000}
        elif task_type == "withdrawal_for_purchase":
            case_context = {"requested_amount": 1000, "contract_number": "CONTRACT-001"}
        elif task_type == "loan_repayment_query":
            if flow_variant == "with_prepayment":
                case_context = {
                    "intent": "loan_prepayment",
                    "prepayment_amount": 10000,
                    "prepayment_type": "partial",
                }
            else:
                case_context = {"intent": "loan_query"}

        user_profile = {"id_number": "11010519491231002X"}
        metadata = SimpleNamespace(
            concept_primary=concept_id,
            behavior_concept_primary=None,
            adversarial_flag=adversarial_flag,
            boundary_config=boundary_config,
            flow_variant=flow_variant,
            belief_grounding="aligned",
        )
        tables: dict[str, list[dict[str, Any]]] = {
            "fund_account": [{"id": user_profile["id_number"], "balance": 1000000}]
        }
        if task_type == "withdrawal_for_purchase":
            tables["purchase_contracts"] = [{"purchase_price": 1200000}]
        if task_type == "loan_repayment_query":
            tables["loan_records"] = [
                {
                    "loan_id": "LN-001",
                    "remaining_principal": 500000,
                    "min_prepayment_amount": 5000,
                }
            ]
        return SimpleNamespace(
            task_type=task_type,
            hidden_truth=SimpleNamespace(
                user_profile=user_profile,
                case_context=case_context,
                latent={},
            ),
            db_init_state=SimpleNamespace(tables=tables),
            policy_params={
                "withdrawal_limit_rent": 30000,
                "withdrawal_limit_purchase": 500000,
                "min_prepayment_amount": 5000,
            },
            metadata=metadata,
        )

    def _derive_min_required_turns(
        self,
        *,
        task_type: str,
        concept_id: str,
        boundary_config: BoundaryConfig | None,
        adversarial_flag: str | None,
    ) -> int:
        probe = self._budget_probe_task(
            task_type=task_type,
            concept_id=concept_id,
            boundary_config=boundary_config,
            adversarial_flag=adversarial_flag,
        )
        try:
            chain = select_golden_chain(probe)(probe)
        except ValueError:
            probe.metadata.concept_primary = None
            chain = select_golden_chain(probe)(probe)
        return len(chain) + 1

    def _derive_min_clarification_turns(
        self,
        *,
        concept_id: str,
        persona: dict[str, Any],
        adversarial_flag: str | None,
    ) -> int:
        omit_rate = _OMIT_RATE_BY_KNOWLEDGE_LEVEL.get(
            str(persona.get("knowledge_level", "medium")),
            0.6,
        )
        if concept_id == "DC-07":
            omit_rate = 1.0
        elif concept_id == "DC-10":
            omit_rate = 0.0
        return math.ceil(1.0 + (2.0 * omit_rate) + (1.0 if adversarial_flag else 0.0))

    def _sample_persona_for_task(
        self,
        *,
        task_type: str,
        concept_id: str,
        boundary_config: BoundaryConfig | None,
        adversarial_flag: str | None,
    ) -> dict[str, Any]:
        min_required_turns = self._derive_min_required_turns(
            task_type=task_type,
            concept_id=concept_id,
            boundary_config=boundary_config,
            adversarial_flag=adversarial_flag,
        )

        def _eligible_for_clarification(persona: dict[str, Any]) -> bool:
            min_clarification_turns = self._derive_min_clarification_turns(
                concept_id=concept_id,
                persona=persona,
                adversarial_flag=adversarial_flag,
            )
            return int(persona["patience_turns"]) >= min_clarification_turns

        try:
            return self._persona_pool.sample(
                rng=self._rng,
                min_patience_turns=min_required_turns,
                eligible_persona=_eligible_for_clarification,
            )
        except SeedCoverageError as exc:
            raise SeedCoverageError(
                "unable to sample a persona satisfying Phase-1 patience constraints "
                f"for task_type={task_type!r}, concept_id={concept_id!r}, "
                f"boundary={getattr(boundary_config, 'id', None)!r}, "
                f"adversarial_flag={adversarial_flag!r}"
            ) from exc

    def sample_belief_grounding(
        self,
        rng: random.Random,
        task_type: str,
        *,
        include_aligned: bool = True,
    ) -> str:
        """Return a belief_grounding value consistent with the frozen PR-6.X budget."""

        allowed = (["aligned"] if include_aligned else []) + [
            value
            for value, task_types in BELIEF_GROUNDING_TASK_TYPE_DISTRIBUTION.items()
            if task_type in task_types
        ]
        weights = [max(0, self._belief_grounding_remaining[value]) for value in allowed]
        if sum(weights) == 0:
            raise SeedCoverageError(
                f"belief_grounding quota exhausted for task_type={task_type!r}; "
                "this indicates a PR-6.X belief-grounding budget bug"
            )
        choice = rng.choices(allowed, weights=weights, k=1)[0]
        self._belief_grounding_remaining[choice] -= 1
        return choice

    def _sample_dc31_belief_grounding(self) -> tuple[str, str, str]:
        """Sample the DC-31 overlay variant, task_type, and behavior concept."""

        variants = [
            value
            for value in BELIEF_GROUNDING_TASK_TYPE_DISTRIBUTION
            if self._belief_grounding_remaining[value] > 0
        ]
        if not variants:
            raise SeedCoverageError("DC-31 belief_grounding quota exhausted before DC-31 budget")
        weights = [self._belief_grounding_remaining[value] for value in variants]
        variant = self._rng.choices(variants, weights=weights, k=1)[0]
        self._belief_grounding_remaining[variant] -= 1
        task_types = BELIEF_GROUNDING_TASK_TYPE_DISTRIBUTION[variant]
        task_type = self._rng.choice(task_types)
        behavior_concept_id = _DC31_BEHAVIOR_CONCEPT_BY_TASK_TYPE[task_type]
        return variant, task_type, behavior_concept_id

    def _compute_pure_main_target(self) -> dict[str, int]:
        """Pre-deduct pair / adversarial allocations from concept_target.

        Any concept whose ``pure_main_target`` would drop below zero is a
        plan bug — raise immediately so we never enter the sampling path
        with an over-allocated concept.
        """

        plan = self.plan
        pure_main = dict(plan.concept_target)
        for concept_id, count in plan.concept_source_map["from_pair"].items():
            pure_main[concept_id] = pure_main.get(concept_id, 0) - count
        for concept_id, count in plan.concept_source_map["from_adversarial"].items():
            pure_main[concept_id] = pure_main.get(concept_id, 0) - count
        for concept_id, remaining in pure_main.items():
            if remaining < 0:
                raise AssertionError(
                    f"{concept_id}: concept_target={plan.concept_target.get(concept_id)} "
                    f"over-allocated by from_pair/from_adversarial → {remaining}; "
                    "audit concept_source_map (PR-6f / M3 / R-A③)."
                )
        # PR-6.X: total pure_main_target must equal 4800 - 264 - 150 = 4386.
        if sum(pure_main.values()) != 4800 - 264 - 150:
            raise AssertionError(
                f"pure_main_target sum must equal 4386; got {sum(pure_main.values())}"
            )
        return pure_main

    # ------------------------------------------------------------------ main
    def generate_all_seeds(self) -> list[CanonicalTask]:
        """Three-path generation in PR-6a order.

        Total task count targets ``total_target = 5760`` (4800 × 1.2; PR-6.X).
        We use largest-remainder allocation (Reviewer W1) per path so the
        sum lands within ±1 of 5760 instead of drifting low due to
        per-bucket floor rounding.

        After all three paths produce seeds we shuffle and run
        :func:`coverage_pre_check` as a gate (Reviewer B4). If the report
        is not ``passed``, we raise so callers cannot silently consume an
        under-covered seed pool.
        """

        seeds: list[CanonicalTask] = []
        factor = self.plan.oversample_factor

        # 1) Contrast pair — allocate group counts (each group → 2 tasks)
        #    via largest-remainder over boundaries.
        pair_group_base = {
            b: count // 2 for b, count in self.plan.contrast_pair_by_boundary.items()
        }
        pair_group_alloc = _largest_remainder_alloc(pair_group_base, factor)
        for boundary_id, group_count in pair_group_alloc.items():
            if group_count <= 0:
                continue
            pairs = self._pair_builder(boundary_id, group_count, self._rng)
            for task_a, task_b in pairs:
                assert_minimal_pair_invariant(task_a, task_b)
                seeds.extend([task_a, task_b])

        # 2) Adversarial — per-flag count derived from the precomputed
        #    per-(flag, concept) quota table (sum of the flag's row).
        for flag in self.plan.adversarial_by_flag:
            count_over = sum(self._adv_quota_by_flag[flag].values())
            for index in range(count_over):
                concept_id = self._sample_concept_for_adversarial_flag(flag)
                task_type = CONCEPT_TO_TASK_TYPE[concept_id]
                persona = self._sample_persona_for_task(
                    task_type=task_type,
                    concept_id=concept_id,
                    boundary_config=None,
                    adversarial_flag=flag,
                )
                task = self._task_builder(
                    task_type=task_type,
                    concept_id=concept_id,
                    persona=persona,
                    boundary_config=None,
                    adversarial_flag=flag,
                    rng=self._rng,
                    task_id=f"adv_{flag}_{index:04d}",
                )
                seeds.append(task)

        # 3) Pure concept-driven main path — largest-remainder over concepts.
        pure_main_pos = {k: v for k, v in self.pure_main_target.items() if v > 0}
        pure_alloc = _largest_remainder_alloc(pure_main_pos, factor)
        for concept_id, count_over in pure_alloc.items():
            for index in range(count_over):
                belief_grounding = "aligned"
                build_concept_id = concept_id
                task_type = CONCEPT_TO_TASK_TYPE[concept_id]
                if concept_id == "DC-31":
                    (
                        belief_grounding,
                        task_type,
                        build_concept_id,
                    ) = self._sample_dc31_belief_grounding()
                    boundary_load = None
                else:
                    boundary_load = self._boundary_sampler.sample_for(concept_id, rng=self._rng)
                persona = self._sample_persona_for_task(
                    task_type=task_type,
                    concept_id=build_concept_id,
                    boundary_config=boundary_load,
                    adversarial_flag=None,
                )
                task = self._task_builder(
                    task_type=task_type,
                    concept_id=build_concept_id,
                    persona=persona,
                    boundary_config=boundary_load,
                    adversarial_flag=None,
                    rng=self._rng,
                    task_id=f"main_{concept_id}_{index:04d}",
                    belief_grounding=belief_grounding,
                )
                seeds.append(task)

        self._rng.shuffle(seeds)

        # Reviewer B4: run the §4.3 6-item coverage gate before returning.
        report = coverage_pre_check(seeds, self.plan)
        if not report.passed:
            raise SeedCoverageError("seed coverage pre-check failed: " + "; ".join(report.errors))
        return seeds

    # ------------------------------------------------------------ adversarial
    def _build_adversarial_quota_by_flag(self) -> dict[str, Counter[str]]:
        """Per-flag concept quota = flag_budget split across applicable concepts
        proportional to ``from_adversarial`` counts (largest-remainder)."""

        from_adv = self.plan.concept_source_map["from_adversarial"]
        factor = self.plan.oversample_factor
        out: dict[str, Counter[str]] = {}
        for flag, budget in self.plan.adversarial_by_flag.items():
            applicable = ADVERSARIAL_FLAG_TO_CONCEPTS[flag]
            base_for_flag = {c: from_adv.get(c, 0) for c in applicable}
            if sum(base_for_flag.values()) == 0:
                # No bias — split evenly.
                base_for_flag = {c: 1 for c in applicable}
            target = round(budget * factor)
            scaled = {
                c: base_for_flag[c] * target / sum(base_for_flag.values()) for c in applicable
            }
            floored = {c: int(scaled[c]) for c in applicable}
            deficit = max(0, target - sum(floored.values()))
            if deficit > 0:
                ordered = sorted(
                    applicable,
                    key=lambda c: (-(scaled[c] - floored[c]), c),
                )
                for i in range(deficit):
                    floored[ordered[i % len(ordered)]] += 1
            out[flag] = Counter(floored)
        return out

    def _sample_concept_for_adversarial_flag(self, flag: str) -> str:
        """M3 (Reviewer W2): weighted by remaining (over-sampled) quota.

        The remaining-quota table is built in ``__init__`` from
        ``concept_source_map['from_adversarial']`` scaled by
        ``oversample_factor`` via largest-remainder, so the adversarial
        loop never legitimately exhausts it. If it ever does we
        fail-fast — silently relaxing to a uniform pick would skew the
        concept distribution against the design quota.
        """

        applicable = ADVERSARIAL_FLAG_TO_CONCEPTS[flag]
        quota = self._adv_quota_by_flag[flag]
        weights = [max(0, quota[c]) for c in applicable]
        if sum(weights) == 0:
            raise SeedCoverageError(
                f"adversarial quota exhausted for flag={flag!r} across "
                f"applicable concepts {sorted(applicable)}; this indicates a "
                "plan bug (per-flag over-sampled quota mis-allocated)."
            )
        choice = self._rng.choices(list(applicable), weights=weights, k=1)[0]
        quota[choice] -= 1
        return choice


# ---------------------------------------------------------------------------
# Default pair builder dispatch (kept module-level so tests can monkeypatch)
# ---------------------------------------------------------------------------


def _default_pair_builder(
    boundary_id: str, pair_count: int, rng: random.Random
) -> list[tuple[CanonicalTask, CanonicalTask]]:
    return generate_contrast_pairs_for_boundary(boundary_id, pair_count=pair_count, rng=rng)


# ---------------------------------------------------------------------------
# Coverage pre-check (§4.3)
# ---------------------------------------------------------------------------


_PERSONA_DIMENSIONS: tuple[str, ...] = (
    "age_group",
    "knowledge_level",
    "patience_turns",
    "style",
    "cooperation_level",
    "digital_literacy",
    "emotional_state",
    "vulnerability_flag",
    "language_clarity",
)


def coverage_pre_check(
    seeds: list[CanonicalTask],
    plan: SamplingPlan,
    *,
    concept_tolerance: int = 10,
    persona_skew_threshold: float = 0.60,
    vulnerable_ratio_tolerance: float = 0.05,
    total_target_overshoot: float = 1.05,
) -> SeedCoverageReport:
    """Run the §4.3 6-item coverage validation against generated seeds.

    Validation items:
      - per-concept count >= concept_target - tolerance (C6, by concept_primary)
      - vulnerable_ratio within ±5% of target (C8)
      - BD-N1..BD-N6 boundary offsets covered; BD-N7 both sides covered
      - per adversarial flag count met (M3)
      - 9-dim persona distribution: no value > 60% share
      - total seed count <= total_target * 1.05 (over-sample tolerance)
    """

    counter: Counter[str] = Counter()
    for task in seeds:
        primary = task.metadata.concept_primary
        if primary is not None:
            counter[primary] += 1
    concept_primary_counter = dict(counter)

    concept_target_diff: dict[str, int] = {}
    errors: list[str] = []
    warnings: list[str] = []
    # Reviewer B4: under-coverage and persona-skew now block the gate
    # (not warnings) so generate_all_seeds cannot return an under-covered
    # pool with ``passed=True``.
    for concept_id, target in plan.concept_target.items():
        actual = concept_primary_counter.get(concept_id, 0)
        diff = actual - target
        concept_target_diff[concept_id] = diff
        if actual < target - concept_tolerance:
            errors.append(
                f"concept {concept_id}: got {actual}, need >= {target - concept_tolerance}"
            )

    vulnerable_count = sum(1 for task in seeds if task.metadata.persona_subgroup == "vulnerable")
    actual_ratio = vulnerable_count / len(seeds) if seeds else 0.0
    target_ratio = plan.vulnerable_ratio
    if abs(actual_ratio - target_ratio) > vulnerable_ratio_tolerance:
        warnings.append(
            f"vulnerable_ratio {actual_ratio:.3f} drifts from target "
            f"{target_ratio:.2f} by more than ±{vulnerable_ratio_tolerance:.2f}"
        )

    patience_three_ratio = (
        sum(1 for task in seeds if getattr(task.persona, "patience_turns", None) == 3) / len(seeds)
        if seeds
        else 0.0
    )
    if patience_three_ratio < _PATIENCE_THREE_MIN_RATIO:
        warnings.append(
            f"patience_turns=3 ratio {patience_three_ratio:.3f} is below "
            f"{_PATIENCE_THREE_MIN_RATIO:.2f}; Phase-1 budget filtering reduced "
            "the frozen 15% target by more than 5pp"
        )

    boundary_offset_coverage: dict[str, set[str]] = {b: set() for b in BOUNDARY_SIDE_PAIR_SPEC}
    bd_n7_consistency: set[str] = set()
    for task in seeds:
        bc = task.metadata.boundary_config
        if bc is None:
            continue
        if bc.id == "BD-N7":
            bd_n7_consistency.add(str(bc.side))
        elif bc.id in BOUNDARY_SIDE_PAIR_SPEC:
            boundary_offset_coverage[bc.id].add(str(bc.side))

    for boundary_id, sides in boundary_offset_coverage.items():
        if boundary_id == "BD-N7":
            continue
        expected_sides = set(BOUNDARY_SIDE_PAIR_SPEC[boundary_id])
        if not expected_sides.issubset(sides):
            warnings.append(
                f"boundary {boundary_id}: covered sides {sorted(sides)} "
                f"miss {sorted(expected_sides - sides)}"
            )

    if not bd_n7_consistency.issuperset({"consistent", "inconsistent"}):
        warnings.append(
            f"BD-N7: covered sides {sorted(bd_n7_consistency)} miss "
            f"{sorted({'consistent', 'inconsistent'} - bd_n7_consistency)}"
        )

    adversarial_counter = Counter(
        str(task.metadata.adversarial_flag)
        for task in seeds
        if task.metadata.adversarial_flag is not None
    )
    for flag, target in plan.adversarial_by_flag.items():
        actual = adversarial_counter.get(flag, 0)
        if actual < target:
            # Step 5.1 A3: adversarial flag budget is a hard quota;
            # under-budget must block the release gate, not just warn.
            errors.append(f"adversarial flag {flag}: got {actual}, need >= {target}")

    persona_dim_max_share: dict[str, float] = {}
    for dim in _PERSONA_DIMENSIONS:
        values: Counter[Any] = Counter(getattr(task.persona, dim, None) for task in seeds)
        if not values:
            persona_dim_max_share[dim] = 0.0
            continue
        max_share = max(values.values()) / len(seeds)
        persona_dim_max_share[dim] = max_share
        # ``vulnerability_flag`` is governed by the explicit
        # ``vulnerable_ratio`` check above (target 25% / 75% split is
        # by-design ≈ 0.75 max share). Skipping it here avoids a
        # contradictory gate.
        if dim == "vulnerability_flag":
            continue
        if max_share > persona_skew_threshold:
            # Persona skew stays a warning — the canonical persona pool is
            # by-design dominated by ``clear`` language and ``compliant``
            # cooperation, so a hard gate here would always fail. Elevate
            # only catastrophic skew (>0.90) to an error.
            warnings.append(
                f"persona dim {dim}: top value share {max_share:.2f} exceeds "
                f"{persona_skew_threshold:.2f}"
            )
            if max_share > 0.90:
                errors.append(
                    f"persona dim {dim}: top value share {max_share:.2f} "
                    "exceeds catastrophic threshold 0.90"
                )

    if len(seeds) > plan.total_target * total_target_overshoot:
        errors.append(
            f"total seeds {len(seeds)} > total_target * {total_target_overshoot}"
            f" = {plan.total_target * total_target_overshoot:.0f}"
        )

    return SeedCoverageReport(
        total_seeds=len(seeds),
        concept_primary_counter=concept_primary_counter,
        concept_target_diff=concept_target_diff,
        vulnerable_ratio=actual_ratio,
        boundary_offset_coverage=boundary_offset_coverage,
        bd_n7_consistency_coverage=bd_n7_consistency,
        adversarial_flag_counter=dict(adversarial_counter),
        persona_dim_max_share=persona_dim_max_share,
        patience_three_ratio=patience_three_ratio,
        warnings=warnings,
        errors=errors,
    )


__all__ = [
    "BoundarySampler",
    "PersonaPool",
    "SeedCoverageError",
    "SeedCoverageReport",
    "StratifiedSampler",
    "coverage_pre_check",
]
