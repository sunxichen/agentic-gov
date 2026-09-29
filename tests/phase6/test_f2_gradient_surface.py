"""S3-R2 F2 — gradient eligibility, difficulty weights, 15-step replay."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from phase6.art.learnability_pool import EASY, LEARNABLE
from phase6.art.learnability_pool_v2 import (
    CORE,
    DIFFICULTY_W_FLOOR_RATIO,
    EASY_CANARY,
    F2_EVIDENCE_SOURCES_NOTE,
    GRADIENT_ELIGIBLE_MIN_P,
    V2Route,
    V2RouteRow,
    derive_d6_promoted_counts,
    derive_f2_gradient_surface,
    difficulty_raw_weight,
    difficulty_weights_for_pass_rates,
    is_gradient_eligible,
    load_v2_route,
    replay_f2_sampling_surface,
    selected_v2_audit_rows,
)
from phase6.art.rl_task_pool import RLTaskScenario
from phase6.art.scenario_sampler import ScenarioSamplerConfig, select_train_step_scenarios

FROZEN_ROUTE = Path("phase6/artifacts/learnability_v2/learnability_v2_route.jsonl")


def _row(
    task_id: str,
    *,
    success_count: int,
    k: int = 8,
    v2_bucket: str = CORE,
    individual_bucket: str | None = None,
    pair_id: str | None = None,
    pair_side: str | None = None,
    naturalization_of: str | None = None,
    source: str = "t2",
) -> V2RouteRow:
    return V2RouteRow(
        task_id=task_id,
        task_type="loan_repayment_query",
        expected_terminal_action="Finish",
        k=k,
        success_count=success_count,
        pass_rate=success_count / k,
        v2_bucket=v2_bucket,
        source=source,
        probe_checkpoint="ckpt",
        probe_date="2026-07-14",
        pass_criterion="strict_success==1",
        pair_id=pair_id,
        pair_side=pair_side,
        naturalization_of=naturalization_of,
        individual_bucket=individual_bucket or v2_bucket,
    )


def _route(rows: list[V2RouteRow]) -> V2Route:
    return V2Route(
        rows={r.task_id: r for r in rows},
        path=Path("synthetic.jsonl"),
        file_hash="0" * 64,
        pool_version="learnability-v2-test",
        t2_sidecar_sha="t2",
        t7_sidecar_sha="t7",
    )


def _scenario(row: V2RouteRow) -> RLTaskScenario:
    return RLTaskScenario(
        task={"task_id": row.task_id},
        sample_id=row.task_id,
        task_id=row.task_id,
        task_type=row.task_type,
        expected_terminal_action=row.expected_terminal_action,
        pair_id=row.pair_id,
        pair_side=row.pair_side,
        naturalization_of=row.naturalization_of,
    )


class TestGradientEligibility:
    def test_true_core_always_eligible(self) -> None:
        assert is_gradient_eligible(_row("c1", success_count=4, individual_bucket=CORE))
        assert is_gradient_eligible(_row("c2", success_count=8, individual_bucket=CORE))

    def test_d6_promoted_high_p_ineligible(self) -> None:
        row = _row(
            "easy_promoted",
            success_count=8,
            v2_bucket=CORE,
            individual_bucket=EASY_CANARY,
        )
        assert row.effective_probe_evidence[2] >= GRADIENT_ELIGIBLE_MIN_P
        assert is_gradient_eligible(row) is False

    def test_d6_promoted_low_p_still_eligible(self) -> None:
        # Diagnostic individual with low p promoted into core remains eligible.
        row = _row(
            "diag_promoted",
            success_count=2,
            v2_bucket=CORE,
            individual_bucket="diagnostic_queue",
        )
        assert is_gradient_eligible(row) is True

    def test_rule_not_hardcoded_task_ids(self) -> None:
        # Same rule for any task_id — derived from individual_bucket + p only.
        a = _row("arbitrary_a", success_count=7, v2_bucket=CORE, individual_bucket=EASY_CANARY)
        b = _row("arbitrary_b", success_count=7, v2_bucket=CORE, individual_bucket=EASY_CANARY)
        assert is_gradient_eligible(a) is False
        assert is_gradient_eligible(b) is False


class TestDifficultyWeights:
    def test_formula_and_floor(self) -> None:
        rates = [0.0, 0.5, 1.0]
        raw = [difficulty_raw_weight(p) for p in rates]
        assert raw == [0.0, 0.25, 0.0]
        weights = difficulty_weights_for_pass_rates(rates, w_floor_ratio=0.1)
        floor = 0.1 * 0.25
        assert weights[0] == pytest.approx(floor)
        assert weights[1] == pytest.approx(0.25 + floor)
        assert weights[2] == pytest.approx(floor)

    def test_all_extreme_p_uniform_fallback(self) -> None:
        weights = difficulty_weights_for_pass_rates([0.0, 1.0, 0.0])
        assert weights == [1.0, 1.0, 1.0]


class TestSurfaceAndPairAtomicity:
    def test_mixed_pair_unit_excluded_entirely(self) -> None:
        rows = [
            _row(
                "pair_core",
                success_count=4,
                v2_bucket=CORE,
                individual_bucket=CORE,
                pair_id="P1",
                pair_side="A",
            ),
            _row(
                "pair_easy",
                success_count=8,
                v2_bucket=CORE,
                individual_bucket=EASY_CANARY,
                pair_id="P1",
                pair_side="B",
            ),
            _row("solo_core", success_count=3, v2_bucket=CORE, individual_bucket=CORE),
        ]
        route = _route(rows)
        surface = derive_f2_gradient_surface(route)
        assert "pair_easy" in surface["ineligible_task_ids"]
        # Whole pair unit blocked (pair-atomic), solo remains.
        assert len(surface["ineligible_unit_keys"]) == 1
        assert "canonical:P1" in surface["ineligible_unit_keys"]
        assert "task:solo_core" in surface["unit_sampling_weights"]
        assert "canonical:P1" not in surface["unit_sampling_weights"]

    def test_sampler_never_selects_ineligible_unit(self) -> None:
        rows = [
            _row(
                "pair_core",
                success_count=4,
                v2_bucket=CORE,
                individual_bucket=CORE,
                pair_id="P1",
                pair_side="A",
            ),
            _row(
                "pair_easy",
                success_count=8,
                v2_bucket=CORE,
                individual_bucket=EASY_CANARY,
                pair_id="P1",
                pair_side="B",
            ),
            _row("solo_core", success_count=3, v2_bucket=CORE, individual_bucket=CORE),
            _row(
                "canary",
                success_count=8,
                v2_bucket=EASY_CANARY,
                individual_bucket=EASY_CANARY,
            ),
        ]
        route = _route(rows)
        surface = derive_f2_gradient_surface(route)
        scenarios = [_scenario(r) for r in rows]
        config = ScenarioSamplerConfig(
            seed=123,
            learnability_pool_enabled=True,
            learnability_bucket_by_unit_key={
                "canonical:P1": LEARNABLE,
                "task:solo_core": LEARNABLE,
                "task:canary": EASY,
            },
            learnable_fraction=0.8,
            easy_canary_fraction=0.1,
            curriculum_bridge_fraction=0.1,
            f2_desat_surface_enabled=True,
            unit_sampling_weights=dict(surface["unit_sampling_weights"]),
            gradient_ineligible_unit_keys=frozenset(surface["ineligible_unit_keys"]),
        )
        for step in range(20):
            batch = select_train_step_scenarios(
                scenarios, step=step, groups_per_step=2, config=config
            )
            ids = {s.task_id for s in batch}
            assert "pair_easy" not in ids
            assert "pair_core" not in ids  # whole unit excluded
            # pair never split
            if "pair_core" in ids or "pair_easy" in ids:
                assert {"pair_core", "pair_easy"} <= ids

    def test_difficulty_sampling_deterministic(self) -> None:
        rows = [
            _row(f"t{i}", success_count=2 + (i % 5), v2_bucket=CORE, individual_bucket=CORE)
            for i in range(12)
        ]
        route = _route(rows)
        surface = derive_f2_gradient_surface(route)
        scenarios = [_scenario(r) for r in rows]
        config = ScenarioSamplerConfig(
            seed=20260609,
            learnability_pool_enabled=True,
            learnability_bucket_by_unit_key={f"task:t{i}": LEARNABLE for i in range(12)},
            learnable_fraction=1.0,
            easy_canary_fraction=0.0,
            curriculum_bridge_fraction=0.0,
            f2_desat_surface_enabled=True,
            unit_sampling_weights=dict(surface["unit_sampling_weights"]),
            gradient_ineligible_unit_keys=frozenset(),
        )
        a = [
            [
                s.task_id
                for s in select_train_step_scenarios(
                    scenarios, step=step, groups_per_step=4, config=config
                )
            ]
            for step in range(5)
        ]
        b = [
            [
                s.task_id
                for s in select_train_step_scenarios(
                    scenarios, step=step, groups_per_step=4, config=config
                )
            ]
            for step in range(5)
        ]
        assert a == b


class TestAuditFields:
    def test_audit_includes_f2_fields(self) -> None:
        rows = [
            _row("core1", success_count=4, v2_bucket=CORE, individual_bucket=CORE),
            _row(
                "canary1",
                success_count=8,
                v2_bucket=EASY_CANARY,
                individual_bucket=EASY_CANARY,
            ),
        ]
        route = _route(rows)
        surface = derive_f2_gradient_surface(route)
        batch = [_scenario(r) for r in rows]
        audit = selected_v2_audit_rows(batch, route, step=3, f2_surface=surface)
        by_id = {r["task_id"]: r for r in audit}
        assert by_id["core1"]["gradient_eligible"] is True
        assert by_id["core1"]["canary"] is False
        assert by_id["core1"]["sampling_weight"] > 0
        assert by_id["canary1"]["canary"] is True
        assert by_id["canary1"]["sampling_weight"] == 0.0


@pytest.mark.skipif(not FROZEN_ROUTE.exists(), reason="frozen post-R3 route missing")
class TestFrozenRouteReplay:
    def test_d6_26_vs_25_explicit_derivation(self) -> None:
        """Ticket/RCA '26' is D6-promoted total; p>=7/8 rule yields 25."""

        route = load_v2_route(FROZEN_ROUTE)
        d6 = derive_d6_promoted_counts(route)
        surface = derive_f2_gradient_surface(route)
        assert d6["d6_promoted_total"] == 26
        assert d6["rca_d6_promoted_total_matches_26"] is True
        assert d6["d6_promoted_by_individual_bucket"] == {
            "diagnostic_queue": 1,
            "easy_canary": 25,
        }
        assert d6["d6_promoted_p_ge_7_8"] == 25
        assert d6["ticket_p_ge_7_8_count_is_25_not_26"] is True
        assert d6["d6_promoted_p_lt_7_8"] == 1
        assert len(d6["d6_promoted_p_lt_7_8_task_ids"]) == 1
        # Surface ineligible list follows the p>=7/8 rule, not a hard-coded 26.
        assert len(surface["ineligible_task_ids"]) == 25
        assert surface["ineligible_task_ids"] == sorted(
            task_id
            for task_id, row in route.rows.items()
            if row.v2_bucket == CORE and not is_gradient_eligible(row)
        )

    def test_15_step_replay_a3_accepts_gradient_surface(self) -> None:
        route = load_v2_route(FROZEN_ROUTE)
        report = replay_f2_sampling_surface(route, train_steps=15, seed=20260609)
        assert report["route_sha256"] == route.file_hash
        assert report["pool_version"] == "learnability-v2-6dcd1ed7-r3-2af03118"
        assert report["amendment"] == "A3"
        # Independent verification targets (approx).
        assert report["gradient_expected_all_pass"] == pytest.approx(0.05730387313247082)
        assert report["gradient_expected_all_fail"] == pytest.approx(0.015037152031436563)
        assert report["overall_expected_all_pass"] == pytest.approx(0.15873111188605737)
        assert report["overall_expected_all_fail"] == pytest.approx(0.013157509517623112)
        # A3: accepted tracks gradient-surface only.
        assert report["gradient_expected_all_pass"] < 0.08
        assert report["gradient_expected_all_fail"] < 0.02
        assert report["accepted"] is True
        assert report["accepted_gradient_surface"] is True
        assert report["blocker"] is None
        # Overall remains observational (structurally high AP with canary).
        assert report["overall_expected_all_pass"] >= 0.08
        assert report["observational_overall"]["role"] == "observational_only_per_amendment_a3"
        assert F2_EVIDENCE_SOURCES_NOTE in report["evidence_note"]
        assert report["selection_counts"]["easy_canary"] == 15
        assert report["selection_counts"]["core"] == 105
        assert report["w_floor_ratio"] == DIFFICULTY_W_FLOOR_RATIO
        assert report["d6_derivation"]["d6_promoted_total"] == 26
        assert report["d6_derivation"]["d6_promoted_p_ge_7_8"] == 25
        assert report["d6_derivation"]["d6_promoted_p_lt_7_8_task_ids"] == ["BD-N2-007_A"]

    def test_f2_evidence_note_forbids_t4r_results(self) -> None:
        assert "no T4-R" in F2_EVIDENCE_SOURCES_NOTE

    def test_f2_script_runs_under_plain_python3(self) -> None:
        import subprocess
        import sys

        script = Path("scripts/phase6_s3r2_f2_sampling_replay.py")
        result = subprocess.run(
            [sys.executable, str(script)],
            cwd=Path.cwd(),
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr or result.stdout
        payload = json.loads(result.stdout)
        assert payload["accepted"] is True
        assert payload["blocker"] is None
        assert payload["amendment"] == "A3"
