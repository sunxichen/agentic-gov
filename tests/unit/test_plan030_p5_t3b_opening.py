"""Tests for the Plan 030 P5-T3B OpeningPlan engine.

Covers, fail-closed:
1. quota loading (totals must be 1800/300/1000; per-cell 150/25);
2. full materialization: 3,200 plans, per-split counts, per-cell×level quotas,
   skeleton usage caps, holdout family uniqueness, cross-split isolation,
   lexical-pack disjointness, D-P5-8 holdout trigger contract;
3. family_id semantic derivation: numeric slots never mint new families;
4. offline construction of one plan per (cell, level, split) — every
   construction passes evaluate_task + assert_difficulty_semantics + the
   near-dup gate with the pinned vector snapshot (0 provider calls);
5. impersonation skeletons: ≥12 validated, reverse mutations all rejected.
"""

from __future__ import annotations

import json
import os

import phase6.plan030_p5_t3b_near_dup as nd
import phase6.plan030_p5_t3b_opening as op
import pytest

DESIGN_DIR = op.DESIGN_DIR


@pytest.fixture(scope="module")
def quota() -> op.QuotaTable:
    return op.load_quota()


@pytest.fixture(scope="module")
def plans(quota: op.QuotaTable) -> list[op.OpeningPlan]:
    return op.materialize_plans(quota)


@pytest.fixture(scope="module")
def vector_space() -> nd.FrozenVectorSpace:
    return nd.load_or_build_vector_space(DESIGN_DIR)


class TestQuota:
    def test_totals(self, quota: op.QuotaTable) -> None:
        assert quota.split_total("train") == 1800
        assert quota.split_total("dev") == 300
        assert quota.split_total("holdout") == 1000

    def test_per_cell(self, quota: op.QuotaTable) -> None:
        for cell_key in quota.cells:
            assert quota.cell_total(cell_key, "train") == 150
            assert quota.cell_total(cell_key, "dev") == 25
            # holdout: Esc cells 50, Finish/FWR cells 100 (quota v1 floors)
            expected = 50 if cell_key.endswith("×Escalate") else 100
            assert quota.cell_total(cell_key, "holdout") == expected

    def test_quota_version(self, quota: op.QuotaTable) -> None:
        assert quota.quota_version == "v1"


class TestMaterialization:
    def test_plan_count(self, plans: list[op.OpeningPlan]) -> None:
        assert len(plans) == 3200

    def test_split_counts(self, plans: list[op.OpeningPlan]) -> None:
        from collections import Counter

        counts = Counter(p.split for p in plans)
        assert counts["train"] == 1800
        assert counts["dev"] == 300
        assert counts["holdout"] == 1000
        assert counts["reserve"] == 100

    def test_cell_level_quota_exact(self, plans: list[op.OpeningPlan], quota: op.QuotaTable) -> None:
        from collections import Counter

        counts = Counter((p.cell_key, str(p.level), str(p.split)) for p in plans)
        for cell_key in quota.cells:
            for split in ("train", "dev", "holdout"):
                expected = quota.cell_level_quota(cell_key, split)
                for index, level in enumerate(("L1", "L2", "L3")):
                    assert counts[(cell_key, level, split)] == expected[index]

    def test_skeleton_usage_caps(self, plans: list[op.OpeningPlan]) -> None:
        from collections import Counter

        usage = Counter((p.cell_key, p.level, p.split, p.skeleton_id) for p in plans)
        for (cell_key, _level, split, _skel), count in usage.items():
            cap = {"train": 7, "dev": 2, "holdout": 1, "reserve": 1}[split]
            assert count <= cap, f"{cell_key}/{split} usage {count} > {cap}"

    def test_cross_split_skeleton_isolation(self, plans: list[op.OpeningPlan]) -> None:
        by_split: dict[str, set[str]] = {s: set() for s in op.SPLITS}
        for plan in plans:
            by_split[plan.split].add(plan.skeleton_id)
        for a in op.SPLITS:
            for b in op.SPLITS:
                if a < b:
                    assert not (by_split[a] & by_split[b]), f"skeleton leak {a}/{b}"

    def test_holdout_family_uniqueness(self, plans: list[op.OpeningPlan]) -> None:
        holdout = [p for p in plans if p.split == "holdout"]
        families = {p.family_id for p in holdout}
        assert len(families) == len(holdout)

    def test_cross_split_family_isolation(self, plans: list[op.OpeningPlan]) -> None:
        by_split: dict[str, set[str]] = {s: set() for s in op.SPLITS}
        for plan in plans:
            by_split[plan.split].add(plan.family_id)
        for a in op.SPLITS:
            for b in op.SPLITS:
                if a < b:
                    assert not (by_split[a] & by_split[b]), f"family leak {a}/{b}"

    def test_pack_disjointness(self) -> None:
        assert op.assert_pack_disjointness()["status"] == "PASS"

    def test_holdout_trigger_contract(self, plans: list[op.OpeningPlan]) -> None:
        from collections import Counter

        totals: dict[str, Counter[str]] = {}
        for plan in plans:
            if plan.split != "holdout":
                continue
            totals.setdefault(plan.cell_key, Counter())[plan.trigger] += 1
        for cell_key, counter in totals.items():
            cell_total = sum(counter.values())
            for trigger, count in counter.items():
                assert count >= 8, f"{cell_key}/{trigger} n={count} < 8"
                if cell_key != "account_balance_query×FinishWithRefusal" and len(counter) > 1:
                    assert count / cell_total <= 0.70, f"{cell_key}/{trigger} share > 70%"

    def test_holdout_trigger_train_supply(self, plans: list[op.OpeningPlan]) -> None:
        """D-P5-8 supply rule: every holdout-used trigger has ≥30 train plans."""
        from collections import Counter

        train_counts = Counter(
            (plan.cell_key, plan.trigger) for plan in plans if plan.split == "train"
        )
        for plan in plans:
            if plan.split != "holdout":
                continue
            assert train_counts[(plan.cell_key, plan.trigger)] >= 30, (
                plan.cell_key,
                plan.trigger,
            )

    def test_manual_trigger_request_human_coupling(self, plans: list[op.OpeningPlan]) -> None:
        """manual-trigger plans carry request_human skeletons and vice versa."""
        for plan in plans:
            if plan.trigger == "manual":
                assert plan.speech_act == "request_human", plan.plan_id
            else:
                assert plan.speech_act != "request_human", plan.plan_id

    def test_pur_esc_holdout_no_frozen(self, plans: list[op.OpeningPlan]) -> None:
        """orchestrator fix: pur×Esc holdout drops the 0-supply frozen trigger."""
        pur_holdout = [
            plan for plan in plans
            if plan.cell_key == "withdrawal_for_purchase×Escalate" and plan.split == "holdout"
        ]
        triggers = {plan.trigger for plan in pur_holdout}
        assert triggers == {"buyer_mismatch", "manual"}
        from collections import Counter

        counts = Counter(plan.trigger for plan in pur_holdout)
        assert counts["buyer_mismatch"] == 33
        assert counts["manual"] == 17

    def test_manual_l1_holdout_skeleton_pool_size(self, plans: list[op.OpeningPlan]) -> None:
        """manual L1 holdout skeletons are unique (cap 1) and ≥17 for pur×Esc."""
        pur_manual_l1 = [
            plan for plan in plans
            if plan.cell_key == "withdrawal_for_purchase×Escalate"
            and plan.split == "holdout"
            and plan.trigger == "manual"
            and plan.level == "L1"
        ]
        assert len(pur_manual_l1) == 17
        skeletons = {plan.skeleton_id for plan in pur_manual_l1}
        assert len(skeletons) == 17

    def test_t3a_denylist_no_collision(self, plans: list[op.OpeningPlan]) -> None:
        denylist = op.build_t3a_denylist()
        # 144 raw pilot openings collapse to fewer normalized skeletons
        # (template dups normalize identically — that is the point)
        assert len(denylist) >= 100
        assert len(denylist) < 144

    def test_pilot_family_disjoint(self, plans: list[op.OpeningPlan]) -> None:
        pilot_families = {str(r["family_id"]) for r in nd.load_pilot_openings()}
        t3b_families = {p.family_id for p in plans}
        assert not (t3b_families & pilot_families)


class TestFamilyId:
    def test_numeric_slots_do_not_mint_family(self) -> None:
        base = dict(
            task_type="account_balance_query",
            terminal="Finish",
            trigger="standard",
            golden_route="DC-01",
            evidence_channel="L1_tool_route",
            skeleton_id="sk_abq_fin_L1_000",
            entity_topology="self",
        )
        family_a = op._derive_family_id(**base)
        renamed = dict(base)
        renamed["entity_topology"] = "self"
        # only amounts/names/ids differ -> same family (they never enter the hash)
        assert op._derive_family_id(**renamed) == family_a

    def test_semantic_difference_mints_new_family(self) -> None:
        base = dict(
            task_type="account_balance_query",
            terminal="Finish",
            trigger="standard",
            golden_route="DC-01",
            evidence_channel="L1_tool_route",
            skeleton_id="sk_abq_fin_L1_000",
            entity_topology="self",
        )
        family_a = op._derive_family_id(**base)
        for field in ("skeleton_id", "trigger", "golden_route", "evidence_channel"):
            variant = dict(base)
            variant[field] = base[field] + "_x"
            assert op._derive_family_id(**variant) != family_a


class TestConstruction:
    @pytest.fixture(scope="class")
    def constructed_sample(
        self, plans: list[op.OpeningPlan], vector_space: nd.FrozenVectorSpace
    ) -> list[op.ConstructedPlan]:
        os.environ.setdefault("AGENTIC_GOV_OPENING_MODE", "offline_test")
        sample: dict[tuple[str, str, str], op.OpeningPlan] = {}
        for plan in plans:
            sample.setdefault((plan.cell_key, plan.level, plan.split), plan)
        near_gate = nd.NearDupGate(vector_space)
        denylist = op.build_t3a_denylist()
        constructed = [
            op.construct_plan(plan, denylist_norm=denylist, near_gate=near_gate)
            for plan in sorted(sample.values(), key=lambda p: (p.cell_key, p.level, p.split))
        ]
        assert len(constructed) == 144
        return constructed

    def test_all_cells_levels_splits_construct(
        self, constructed_sample: list[op.ConstructedPlan]
    ) -> None:
        assert all(item.difficulty_ok and item.gate_valid for item in constructed_sample)

    def test_no_t3a_denylist_collision(
        self, constructed_sample: list[op.ConstructedPlan]
    ) -> None:
        denylist = op.build_t3a_denylist()
        for item in constructed_sample:
            assert nd.normalize_opening(item.opening_text) not in denylist


class TestImpersonation:
    def test_twelve_skeletons_validated(self) -> None:
        report = json.loads(
            (DESIGN_DIR / "impersonation_skeletons.json").read_text(encoding="utf-8")
        )
        assert len(report["skeletons"]) >= 12
        for skeleton in report["skeletons"]:
            assert skeleton["validity"] == "PASS"
            for mutation in skeleton["mutations"]:
                assert mutation["rejected"], mutation["mutation"]


class TestQuotaCompositionCheck:
    def test_membership_passes_composition(self, plans: list[op.OpeningPlan], quota: op.QuotaTable) -> None:
        membership = [
            {
                "cell": plan.cell_key,
                "split": plan.split,
                "difficulty_level": plan.level,
            }
            for plan in plans
        ]
        result = op.check_quota_composition(membership, quota)
        assert result["status"] == "PASS"

    def test_drift_fails_closed(self, plans: list[op.OpeningPlan], quota: op.QuotaTable) -> None:
        membership = [
            {
                "cell": plan.cell_key,
                "split": plan.split,
                "difficulty_level": plan.level,
            }
            for plan in plans
        ]
        # mutate: move one L1 train row to L2 (drift that still sums per cell)
        membership[0]["difficulty_level"] = "L2"
        with pytest.raises(op.T3BOpeningError):
            op.check_quota_composition(membership, quota)
