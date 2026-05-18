"""Phase 2 U14 unit tests: StratifiedSampler + quota pre-check.

Test names embed the U14 contract numbers:
- ``C1``  three-path budgets do not double-count; pure_main_target ≥ 0.
- ``C6``  31 DC density buckets sum to 4800; coverage by concept_primary.
         (PR-6.X: 30→31 DCs, 4600→4800 total)
- ``H1``  pair contribution exact 12-DC (§6.2 table).
- ``M3``  no non-DC residual; adversarial allocation precise to 4 DCs.
- ``C7``  boundary-loaded samples carry boundary_tags.
- ``C8``  persona vulnerable ratio ≈ 25% target.
- ``C3``  contrast pair path goes through assert_minimal_pair_invariant.
"""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import replace
from typing import Any

import pytest

from agentic_gov.constants import (
    ADVERSARIAL_FLAGS,
    BELIEF_GROUNDING_DENSITY,
    BELIEF_GROUNDING_TASK_TYPE_DISTRIBUTION,
    BOUNDARY_IDS,
    CONCEPT_TO_TASK_TYPE,
    DECISION_CONCEPT_DENSITY,
)
from agentic_gov.sampler import (
    BoundarySampler,
    PersonaPool,
    SamplingPlan,
    StratifiedSampler,
    coverage_pre_check,
    default_sampling_plan,
)
from agentic_gov.sampler.plan import load_sampling_plan_yaml


def _build_plan_with(**overrides) -> SamplingPlan:
    plan = default_sampling_plan()
    return replace(plan, **overrides)


# ---------------------------------------------------------------------------
# C1 / C6 / H1 / M3: invariant validation at construction
# ---------------------------------------------------------------------------


class TestSamplingPlanInvariantsC1:
    def test_C1_default_plan_passes_construction(self) -> None:
        sampler = StratifiedSampler()
        assert sampler.pure_main_target is not None
        # PR-6.X: 4600→4800 total; pure_main = 4800 - 264 - 150 = 4386
        assert sum(sampler.pure_main_target.values()) == 4800 - 264 - 150

    def test_C1_pure_main_target_per_concept_non_negative(self) -> None:
        sampler = StratifiedSampler()
        for concept_id, value in sampler.pure_main_target.items():
            assert value >= 0, f"{concept_id} pure_main_target {value} < 0"

    def test_C1_canonical_v1_2_plan_must_match_frozen_authority_tables(self) -> None:
        """Reviewer 2026-05-04 finding 3: a re-shuffled plan that still
        sums to 264 / 150 / 4800 but moves allocations across DCs must
        be rejected when version=v1.2.  (PR-6.X: 4600→4800)
        """

        plan = default_sampling_plan()
        bad_pair_by_boundary = dict(plan.contrast_pair_by_boundary)
        # Move 4 pair allocations between two boundaries (still sums to 264).
        boundaries = list(bad_pair_by_boundary.keys())
        donor, recipient = boundaries[0], boundaries[1]
        bad_pair_by_boundary[donor] -= 4
        bad_pair_by_boundary[recipient] += 4
        # Note: from_pair must still equal contrast_pair_by_boundary total
        # (264) so this drift specifically tests the equality check.
        new_plan = SamplingPlan(
            version="v1.2",
            total_target=plan.total_target,
            oversample_factor=plan.oversample_factor,
            concept_target=dict(plan.concept_target),
            belief_grounding_targets=dict(plan.belief_grounding_targets),
            contrast_pair_by_boundary=bad_pair_by_boundary,
            adversarial_by_flag=dict(plan.adversarial_by_flag),
            concept_source_map={
                "from_pair": dict(plan.concept_source_map["from_pair"]),
                "from_adversarial": dict(plan.concept_source_map["from_adversarial"]),
            },
            vulnerable_ratio=plan.vulnerable_ratio,
        )
        with pytest.raises(AssertionError, match="contrast_pair_by_boundary must equal frozen"):
            StratifiedSampler(new_plan)

    def test_C1_non_canonical_version_bypasses_equality_check(self) -> None:
        """Non-canonical version MUST raise unless _allow_noncanonical_plan=True.

        Step 5.1 A2: the version-based bypass is removed. The only escape
        hatch is the test-only _allow_noncanonical_plan parameter.
        """

        plan = default_sampling_plan()
        bad_pair_by_boundary = dict(plan.contrast_pair_by_boundary)
        boundaries = list(bad_pair_by_boundary.keys())
        bad_pair_by_boundary[boundaries[0]] -= 4
        bad_pair_by_boundary[boundaries[1]] += 4
        new_plan = SamplingPlan(
            version="non-canonical-test",
            total_target=plan.total_target,
            oversample_factor=plan.oversample_factor,
            concept_target=dict(plan.concept_target),
            belief_grounding_targets=dict(plan.belief_grounding_targets),
            contrast_pair_by_boundary=bad_pair_by_boundary,
            adversarial_by_flag=dict(plan.adversarial_by_flag),
            concept_source_map={
                "from_pair": dict(plan.concept_source_map["from_pair"]),
                "from_adversarial": dict(plan.concept_source_map["from_adversarial"]),
            },
            vulnerable_ratio=plan.vulnerable_ratio,
        )
        # Without escape hatch: must fail (authority exact equality is always enforced).
        with pytest.raises(AssertionError):
            StratifiedSampler(new_plan)
        # With escape hatch: passes.
        sampler = StratifiedSampler(new_plan, _allow_noncanonical_plan=True)
        assert sampler.pure_main_target is not None

    def test_C1_pure_main_target_overflow_raises(self) -> None:
        # Force from_pair to grossly exceed concept_target for DC-19 (only 120
        # available; from_pair currently 6, adversarial 0 → set from_pair=200).
        plan = default_sampling_plan()
        bad_from_pair = dict(plan.concept_source_map["from_pair"])
        # Move 144 pair allocations from DC-17 (54) and DC-18 (12) and DC-04 (12)
        # — any combination — into DC-19 to push 6 → 144 (target 120).
        delta = 200 - bad_from_pair["DC-19"]
        bad_from_pair["DC-19"] = 200
        bad_from_pair["DC-17"] -= delta
        # Reviewer 2026-05-04 finding 3: the canonical v1.2 plan now
        # exact-equality-checks the four authority dicts. This test is
        # exercising a separate (downstream) overflow gate, so we tag
        # the mutated plan with a non-canonical version to bypass the
        # equality check and reach ``_compute_pure_main_target``.
        new_plan = SamplingPlan(
            version="test-overflow",
            total_target=plan.total_target,
            oversample_factor=plan.oversample_factor,
            concept_target=dict(plan.concept_target),
            belief_grounding_targets=dict(plan.belief_grounding_targets),
            contrast_pair_by_boundary=dict(plan.contrast_pair_by_boundary),
            adversarial_by_flag=dict(plan.adversarial_by_flag),
            concept_source_map={
                "from_pair": bad_from_pair,
                "from_adversarial": dict(plan.concept_source_map["from_adversarial"]),
            },
            vulnerable_ratio=plan.vulnerable_ratio,
        )
        with pytest.raises(AssertionError, match="over-allocated"):
            StratifiedSampler(new_plan, _allow_noncanonical_plan=True)

    def test_C1_concept_target_must_sum_to_4800(self) -> None:
        """PR-6.X: 4600→4800."""
        plan = default_sampling_plan()
        bad_target = dict(plan.concept_target)
        bad_target["DC-01"] = bad_target["DC-01"] + 100
        new_plan = SamplingPlan(
            version=plan.version,
            total_target=plan.total_target,
            oversample_factor=plan.oversample_factor,
            concept_target=bad_target,
            belief_grounding_targets=dict(plan.belief_grounding_targets),
            contrast_pair_by_boundary=dict(plan.contrast_pair_by_boundary),
            adversarial_by_flag=dict(plan.adversarial_by_flag),
            concept_source_map=plan.concept_source_map,
            vulnerable_ratio=plan.vulnerable_ratio,
        )
        with pytest.raises(AssertionError, match="concept_target sum"):
            StratifiedSampler(new_plan)

    def test_C1_belief_grounding_targets_must_sum_to_4800(self) -> None:
        plan = default_sampling_plan()
        bad_bg = dict(plan.belief_grounding_targets)
        bad_bg["aligned"] += 1
        new_plan = SamplingPlan(
            version=plan.version,
            total_target=plan.total_target,
            oversample_factor=plan.oversample_factor,
            concept_target=dict(plan.concept_target),
            belief_grounding_targets=bad_bg,
            contrast_pair_by_boundary=dict(plan.contrast_pair_by_boundary),
            adversarial_by_flag=dict(plan.adversarial_by_flag),
            concept_source_map=plan.concept_source_map,
            vulnerable_ratio=plan.vulnerable_ratio,
        )
        with pytest.raises(AssertionError, match="belief_grounding_targets sum"):
            StratifiedSampler(new_plan, _allow_noncanonical_plan=True)


class TestSamplingPlanContractsM3:
    def test_M3_no_non_DC_residual_in_concept_source_map(self) -> None:
        plan = default_sampling_plan()
        bad = dict(plan.concept_source_map["from_pair"])
        # Re-balance: move 50 from DC-17 (54) into a legacy "_unassigned"
        # residual bucket so the from_pair total stays exactly 264 and we
        # can isolate the M3 non-DC residual check.
        bad["DC-17"] = bad["DC-17"] - 50
        bad["_unassigned"] = 50
        new_plan = SamplingPlan(
            version=plan.version,
            total_target=plan.total_target,
            oversample_factor=plan.oversample_factor,
            concept_target=dict(plan.concept_target),
            belief_grounding_targets=dict(plan.belief_grounding_targets),
            contrast_pair_by_boundary=dict(plan.contrast_pair_by_boundary),
            adversarial_by_flag=dict(plan.adversarial_by_flag),
            concept_source_map={
                "from_pair": bad,
                "from_adversarial": dict(plan.concept_source_map["from_adversarial"]),
            },
            vulnerable_ratio=plan.vulnerable_ratio,
        )
        with pytest.raises(AssertionError, match="non-DC bucket"):
            StratifiedSampler(new_plan)

    def test_M3_adversarial_restricted_to_four_DCs(self) -> None:
        plan = default_sampling_plan()
        bad_adv = dict(plan.concept_source_map["from_adversarial"])
        bad_adv["DC-30"] = bad_adv.pop("DC-05")
        new_plan = SamplingPlan(
            version=plan.version,
            total_target=plan.total_target,
            oversample_factor=plan.oversample_factor,
            concept_target=dict(plan.concept_target),
            belief_grounding_targets=dict(plan.belief_grounding_targets),
            contrast_pair_by_boundary=dict(plan.contrast_pair_by_boundary),
            adversarial_by_flag=dict(plan.adversarial_by_flag),
            concept_source_map={
                "from_pair": dict(plan.concept_source_map["from_pair"]),
                "from_adversarial": bad_adv,
            },
            vulnerable_ratio=plan.vulnerable_ratio,
        )
        with pytest.raises(AssertionError, match="from_adversarial keys"):
            StratifiedSampler(new_plan)


class TestSamplingPlanContractsH1:
    def test_H1_from_pair_is_exact_12DC_table(self) -> None:
        plan = default_sampling_plan()
        from_pair = plan.concept_source_map["from_pair"]
        assert sorted(from_pair) == [
            "DC-02",
            "DC-03",
            "DC-04",
            "DC-05",
            "DC-13",
            "DC-16",
            "DC-17",
            "DC-18",
            "DC-19",
            "DC-20",
            "DC-21",
            "DC-22",
        ]
        assert sum(from_pair.values()) == 264

    def test_H1_contrast_pair_by_boundary_keys_match_15_boundaries(self) -> None:
        plan = default_sampling_plan()
        assert set(plan.contrast_pair_by_boundary) == set(BOUNDARY_IDS)
        assert sum(plan.contrast_pair_by_boundary.values()) == 264


# ---------------------------------------------------------------------------
# C8: persona pool + vulnerable ratio
# ---------------------------------------------------------------------------


class TestPersonaPoolC8:
    def test_C8_vulnerable_ratio_close_to_25pct_over_n_samples(self) -> None:
        pool = PersonaPool()
        rng = random.Random(0)
        vulnerable_count = 0
        n = 200
        for _ in range(n):
            persona = pool.sample(rng=rng)
            if persona["vulnerability_flag"] != "none" or persona["age_group"] == "elderly_70+":
                vulnerable_count += 1
        ratio = vulnerable_count / n
        assert 0.20 <= ratio <= 0.30, f"vulnerable ratio {ratio:.3f} outside [0.20, 0.30]"

    def test_C8_persona_carries_all_9_dims(self) -> None:
        pool = PersonaPool()
        rng = random.Random(0)
        persona = pool.sample(rng=rng)
        for dim in (
            "age_group",
            "knowledge_level",
            "patience_turns",
            "style",
            "cooperation_level",
            "digital_literacy",
            "emotional_state",
            "vulnerability_flag",
            "language_clarity",
        ):
            assert dim in persona

    def test_C8_min_patience_filter_respects_floor(self) -> None:
        pool = PersonaPool()
        rng = random.Random(0)
        for _ in range(20):
            persona = pool.sample(rng=rng, min_patience_turns=5)
            assert persona["patience_turns"] >= 5


class TestBeliefGroundingBudget:
    def test_default_plan_carries_frozen_belief_grounding_targets(self) -> None:
        plan = default_sampling_plan()
        assert plan.belief_grounding_targets == BELIEF_GROUNDING_DENSITY

    def test_sample_belief_grounding_obeys_task_type_support(self) -> None:
        sampler = StratifiedSampler(
            rng=random.Random(0),
            pair_builder=_stub_pair_builder,
            task_builder=_stub_task,
        )
        seen_purchase: set[str] = set()
        seen_loan: set[str] = set()
        for _ in range(200):
            seen_purchase.add(
                sampler.sample_belief_grounding(random.Random(1), "withdrawal_for_purchase")
            )
            seen_loan.add(sampler.sample_belief_grounding(random.Random(2), "loan_repayment_query"))
        assert seen_purchase <= {
            "aligned",
            "optimistic_overestimate",
            "pessimistic_underestimate",
            "third_party_misinfo",
        }
        loan_allowed = {
            k
            for k, v in BELIEF_GROUNDING_TASK_TYPE_DISTRIBUTION.items()
            if "loan_repayment_query" in v
        }
        assert seen_loan <= ({"aligned"} | loan_allowed)

    def test_dc31_sampler_path_emits_non_aligned_overlay_tasks(self, sampler_with_stubs) -> None:
        seeds = sampler_with_stubs.generate_all_seeds()
        dc31 = [task for task in seeds if task.metadata.concept_primary == "DC-31"]
        assert dc31
        assert all(task.metadata.belief_grounding != "aligned" for task in dc31)
        assert all(task.metadata.behavior_concept_primary != "DC-31" for task in dc31)

    def test_phase1_persona_sampling_enforces_min_required_turns_for_prepayment(self) -> None:
        sampler = StratifiedSampler(
            rng=random.Random(0),
            pair_builder=_stub_pair_builder,
            task_builder=_stub_task,
        )
        persona = sampler._sample_persona_for_task(
            task_type="loan_repayment_query",
            concept_id="DC-05",
            boundary_config=None,
            adversarial_flag=None,
        )
        assert (
            sampler._derive_min_required_turns(
                task_type="loan_repayment_query",
                concept_id="DC-05",
                boundary_config=None,
                adversarial_flag=None,
            )
            == 5
        )
        assert persona["patience_turns"] >= 5


# ---------------------------------------------------------------------------
# Integration test using mocked pair_builder / task_builder
# ---------------------------------------------------------------------------


def _stub_task(
    *,
    task_type: str,
    concept_id: str,
    persona: dict[str, Any],
    boundary_config: Any = None,
    adversarial_flag: str | None = None,
    rng: random.Random | None = None,
    task_id: str | None = None,
    belief_grounding: str = "aligned",
):
    """Build a stub object that quacks like CanonicalTask for coverage tests.

    We deliberately skip pydantic / sandbox / golden-chain because the
    sampler logic only reads persona / metadata.* fields.
    """

    from types import SimpleNamespace

    persona_ns = SimpleNamespace(**persona)
    is_vulnerable = persona["vulnerability_flag"] != "none" or persona["age_group"] == "elderly_70+"
    concept_primary = "DC-31" if belief_grounding != "aligned" else concept_id
    decision_concept_ids = ["DC-31", concept_id] if belief_grounding != "aligned" else [concept_id]
    metadata = SimpleNamespace(
        concept_primary=concept_primary,
        decision_concept_ids=decision_concept_ids,
        behavior_concept_primary=concept_id if belief_grounding != "aligned" else None,
        belief_grounding=belief_grounding,
        adversarial_flag=adversarial_flag,
        boundary_config=(
            SimpleNamespace(id=boundary_config.id, side=boundary_config.side)
            if boundary_config is not None
            else None
        ),
        boundary_tags=(
            [SimpleNamespace(boundary_id=boundary_config.id, side=boundary_config.side)]
            if boundary_config is not None
            else []
        ),
        persona_subgroup="vulnerable" if is_vulnerable else "non_vulnerable",
        expected_terminal_action="Finish",
    )
    return SimpleNamespace(
        task_id=task_id or "stub_task",
        task_type=task_type,
        persona=persona_ns,
        metadata=metadata,
    )


def _stub_pair_builder(boundary_id, pair_count, rng):
    """Build (A, B) stubs that satisfy the sampler's per-pair invariant call.

    The sampler immediately calls assert_minimal_pair_invariant(...) so we
    monkeypatch that as well; tests that need real pair invariants run
    integration paths separately.
    """

    from types import SimpleNamespace

    from agentic_gov.constants import (
        BOUNDARY_FACTOR_BY_ID,
        CANONICAL_CONTRAST_PAIR_CONCEPT_PRIMARY_MAP,
    )

    # Find a (boundary_id, task_type, side) triple in the authority map for
    # this boundary so concept_primary stays valid.
    candidates = [
        key for key in CANONICAL_CONTRAST_PAIR_CONCEPT_PRIMARY_MAP if key[0] == boundary_id
    ]
    assert candidates, boundary_id
    _, task_type, _ = candidates[0]
    persona = {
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
    out = []
    for i in range(pair_count):
        boundary_config_a = SimpleNamespace(
            id=boundary_id, side="A_side_stub", boundary_factor=BOUNDARY_FACTOR_BY_ID[boundary_id]
        )
        boundary_config_b = SimpleNamespace(
            id=boundary_id, side="B_side_stub", boundary_factor=BOUNDARY_FACTOR_BY_ID[boundary_id]
        )
        task_a = _stub_task(
            task_type=task_type,
            concept_id=CANONICAL_CONTRAST_PAIR_CONCEPT_PRIMARY_MAP[(boundary_id, task_type, "A")],
            persona=persona,
            boundary_config=boundary_config_a,
            task_id=f"pair_{boundary_id}_{i:03d}_A",
        )
        task_b = _stub_task(
            task_type=task_type,
            concept_id=CANONICAL_CONTRAST_PAIR_CONCEPT_PRIMARY_MAP[(boundary_id, task_type, "B")],
            persona=persona,
            boundary_config=boundary_config_b,
            task_id=f"pair_{boundary_id}_{i:03d}_B",
        )
        out.append((task_a, task_b))
    return out


@pytest.fixture
def sampler_with_stubs(monkeypatch) -> StratifiedSampler:
    monkeypatch.setattr(
        "agentic_gov.sampler.stratified.assert_minimal_pair_invariant",
        lambda task_a, task_b: None,
    )
    return StratifiedSampler(
        rng=random.Random(0),
        pair_builder=_stub_pair_builder,
        task_builder=_stub_task,
    )


class TestStratifiedSamplerC3IntegrationStubbed:
    def test_C3_three_path_total_within_total_target(self, sampler_with_stubs) -> None:
        seeds = sampler_with_stubs.generate_all_seeds()
        # PR-6.X: 5520→5760 (4800 × 1.2). Hard upper bound with 5% tolerance.
        assert len(seeds) <= 5760 * 1.05

    def test_C6_concept_primary_coverage_meets_target(self, sampler_with_stubs) -> None:
        seeds = sampler_with_stubs.generate_all_seeds()
        report = coverage_pre_check(seeds, sampler_with_stubs.plan)
        # Coverage measured by concept_primary, not decision_concept_ids.
        actual = Counter(t.metadata.concept_primary for t in seeds)
        for concept_id, target in DECISION_CONCEPT_DENSITY.items():
            assert actual[concept_id] >= target - 10, (
                f"{concept_id}: got {actual[concept_id]}, target {target}"
            )
        # No fatal coverage errors (non-fatal warnings allowed).
        assert report.errors == []

    def test_C6_adversarial_under_budget_is_hard_error(self, sampler_with_stubs) -> None:
        """Step 5.1 A3: adversarial flag under-budget must block release gate."""
        # Create seeds with zero adversarial flags.
        from types import SimpleNamespace

        seeds_no_adv: list[Any] = []
        for i in range(100):
            persona = {
                "age_group": "young_18_30",
                "knowledge_level": "high",
                "patience_turns": 8,
                "style": "formal",
                "cooperation_level": "compliant",
                "digital_literacy": "high",
                "emotional_state": "calm",
                "vulnerability_flag": "none",
                "language_clarity": "clear",
            }
            seeds_no_adv.append(
                SimpleNamespace(
                    task_id=f"no_adv_{i}",
                    persona=SimpleNamespace(**persona),
                    metadata=SimpleNamespace(
                        concept_primary="DC-01",
                        decision_concept_ids=["DC-01"],
                        adversarial_flag=None,
                        boundary_config=None,
                        boundary_tags=[],
                        persona_subgroup="non_vulnerable",
                        expected_terminal_action="Finish",
                    ),
                )
            )
        report = coverage_pre_check(seeds_no_adv, sampler_with_stubs.plan)
        assert not report.passed
        assert any("adversarial flag" in err for err in report.errors)

    def test_M3_adversarial_distribution_meets_each_flag_budget(self, sampler_with_stubs) -> None:
        seeds = sampler_with_stubs.generate_all_seeds()
        adv_counter = Counter(
            t.metadata.adversarial_flag for t in seeds if t.metadata.adversarial_flag is not None
        )
        for flag in ADVERSARIAL_FLAGS:
            target = sampler_with_stubs.plan.adversarial_by_flag[flag]
            assert adv_counter[flag] >= target

    def test_C7_boundary_loaded_seeds_have_boundary_tags(self, sampler_with_stubs) -> None:
        seeds = sampler_with_stubs.generate_all_seeds()
        for task in seeds:
            if task.metadata.boundary_config is not None:
                assert task.metadata.boundary_tags

    def test_seeds_are_shuffled_not_sorted_by_category(self, sampler_with_stubs) -> None:
        seeds = sampler_with_stubs.generate_all_seeds()
        first_50_concepts = [t.metadata.concept_primary for t in seeds[:50]]
        # If shuffle worked, the first 50 should not be all the same concept.
        assert len(set(first_50_concepts)) > 5

    def test_C8_vulnerable_ratio_close_to_25pct(self, sampler_with_stubs) -> None:
        seeds = sampler_with_stubs.generate_all_seeds()
        vulnerable = sum(1 for t in seeds if t.metadata.persona_subgroup == "vulnerable")
        ratio = vulnerable / len(seeds)
        assert 0.20 <= ratio <= 0.30

    def test_phase1_patience_three_ratio_drop_stays_within_5pp(self, sampler_with_stubs) -> None:
        seeds = sampler_with_stubs.generate_all_seeds()
        report = coverage_pre_check(seeds, sampler_with_stubs.plan)
        assert report.patience_three_ratio >= 0.10
        assert not any("patience_turns=3 ratio" in warning for warning in report.warnings)


# ---------------------------------------------------------------------------
# YAML / dict loader
# ---------------------------------------------------------------------------


class TestSamplingPlanLoader:
    def test_dict_loader_round_trip(self) -> None:
        plan = default_sampling_plan()
        raw = {
            "version": plan.version,
            "total_target": plan.total_target,
            "oversample_factor": plan.oversample_factor,
            "concept_target": plan.concept_target,
            "belief_grounding_targets": plan.belief_grounding_targets,
            "contrast_pair_by_boundary": plan.contrast_pair_by_boundary,
            "adversarial_by_flag": plan.adversarial_by_flag,
            "concept_source_map": plan.concept_source_map,
            "persona_constraints": {"vulnerable_ratio": plan.vulnerable_ratio},
        }
        loaded = load_sampling_plan_yaml(raw=raw)
        assert loaded.total_target == plan.total_target
        assert loaded.concept_target == plan.concept_target
        assert loaded.belief_grounding_targets == plan.belief_grounding_targets


# ---------------------------------------------------------------------------
# BoundarySampler — pure-main load only
# ---------------------------------------------------------------------------


class TestBoundarySampler:
    def test_no_relevance_returns_none(self) -> None:
        sampler = BoundarySampler()
        rng = random.Random(0)
        # DC-30 has no boundary relevance entry.
        assert sampler.sample_for("DC-30", rng=rng) is None

    def test_dc19_can_sample_frozen_or_sealed(self) -> None:
        sampler = BoundarySampler()
        rng = random.Random(1)
        seen_sides: set[str] = set()
        for _ in range(60):
            cfg = sampler.sample_for("DC-19", rng=rng)
            if cfg is not None:
                seen_sides.add(cfg.side)
        # We should observe at least one of the two BD-C3 sides.
        assert seen_sides & {"frozen", "sealed"}


# ---------------------------------------------------------------------------
# CONCEPT_TO_TASK_TYPE authority
# ---------------------------------------------------------------------------


class TestConceptToTaskTypeMap:
    def test_31_concepts_all_mapped(self) -> None:
        """PR-6.X: 30→31 DCs; DC-31 must be in CONCEPT_TO_TASK_TYPE."""
        assert set(CONCEPT_TO_TASK_TYPE) == set(DECISION_CONCEPT_DENSITY)
        assert len(CONCEPT_TO_TASK_TYPE) == 31

    def test_intent_recognition_family_matches_design(self) -> None:
        assert CONCEPT_TO_TASK_TYPE["DC-01"] == "account_balance_query"
        assert CONCEPT_TO_TASK_TYPE["DC-02"] == "withdrawal_for_rent"
        assert CONCEPT_TO_TASK_TYPE["DC-03"] == "withdrawal_for_purchase"
        assert CONCEPT_TO_TASK_TYPE["DC-04"] == "loan_repayment_query"
        assert CONCEPT_TO_TASK_TYPE["DC-05"] == "loan_repayment_query"
        assert CONCEPT_TO_TASK_TYPE["DC-06"] == "loan_repayment_query"
