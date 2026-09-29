"""Amendment A4 matched residual telemetry + fail-closed guards."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, cast

import pytest
from phase6.art import train_grpo as phase6_train_grpo
from phase6.art.learnability_pool import SidecarError
from phase6.art.learnability_pool_v2 import (
    CORE,
    EASY_CANARY,
    V2Route,
    V2RouteRow,
)
from phase6.art.rl_task_pool import RLTaskScenario
from phase6.art.scenario_sampler import ScenarioSamplerConfig
from phase6.art.train_grpo import GRPOTrainConfig, filter_zero_variance_groups


class FakeArtTrajectory:
    def __init__(
        self,
        reward: float,
        *,
        metrics: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.reward = reward
        self.metrics = metrics or {}
        self.metadata = metadata or {}


class FakeGroup:
    def __init__(self, trajectories: list[FakeArtTrajectory]) -> None:
        self.trajectories = trajectories


def _scenario(task_id: str, task_type: str = "loan_repayment_query") -> RLTaskScenario:
    return RLTaskScenario(
        task={"task_id": task_id},
        sample_id=task_id,
        task_id=task_id,
        task_type=task_type,
        expected_terminal_action="Finish",
    )


def _route_row(
    task_id: str,
    *,
    success_count: int,
    k: int = 8,
    v2_bucket: str = CORE,
    individual_bucket: str | None = None,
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
        probe_checkpoint="pre-rl-sft:qwen3-4b:ckpt720",
        probe_date="2026-07-14",
        pass_criterion="strict_success==1",
        individual_bucket=individual_bucket or v2_bucket,
    )


def _route(rows: list[V2RouteRow]) -> V2Route:
    return V2Route(
        rows={r.task_id: r for r in rows},
        path=Path("test-route"),
        file_hash="routehash",
        pool_version="learnability-v2-test",
        t2_sidecar_sha="t2",
        t7_sidecar_sha="t7",
    )


def _group(successes: list[bool]) -> FakeGroup:
    return FakeGroup(
        [
            FakeArtTrajectory(
                1.0 if ok else 0.0,
                metrics={"strict_success": ok},
                metadata={
                    "task_type": "loan_repayment_query",
                    "expected_terminal_action": "Finish",
                },
            )
            for ok in successes
        ]
    )


def test_a4_config_defaults_disabled() -> None:
    cfg = GRPOTrainConfig()
    assert cfg.a4_residual_accounting_enabled is False
    assert cfg.learnability_outcome_audit_path is None


def test_a4_fail_closed_without_f2() -> None:
    with pytest.raises(SidecarError, match="requires the F2 gradient surface"):
        asyncio.run(
            phase6_train_grpo.train_grpo(
                model_config=cast(Any, object()),
                backend_config=cast(Any, object()),
                train_config=GRPOTrainConfig(
                    train_steps=1,
                    a4_residual_accounting_enabled=True,
                    f2_desat_surface_enabled=False,
                    learnability_v2_route_path=Path("route.jsonl"),
                    learnability_outcome_audit_path=Path("outcome.jsonl"),
                    learnability_selection_audit_path=Path("selection.jsonl"),
                    learnability_pool_enabled=True,
                ),
                simulator=object(),
                reward_clients=cast(Any, object()),
            )
        )


def test_a4_fail_closed_without_outcome_audit_path() -> None:
    with pytest.raises(SidecarError, match="learnability_outcome_audit_path"):
        asyncio.run(
            phase6_train_grpo.train_grpo(
                model_config=cast(Any, object()),
                backend_config=cast(Any, object()),
                train_config=GRPOTrainConfig(
                    train_steps=1,
                    a4_residual_accounting_enabled=True,
                    f2_desat_surface_enabled=True,
                    learnability_v2_route_path=Path("route.jsonl"),
                    learnability_selection_audit_path=Path("selection.jsonl"),
                    learnability_pool_enabled=True,
                ),
                simulator=object(),
                reward_clients=cast(Any, object()),
            )
        )


def test_a4_population_excludes_canary_includes_dropped() -> None:
    """Canary out of num/den; dropped all-pass/all-fail stay in population."""

    # probe rates: core_var 4/8=0.5, core_ap 6/8=0.75, core_af 2/8=0.25, canary 8/8=1.0
    route = _route(
        [
            _route_row("core_var", success_count=4, v2_bucket=CORE),
            _route_row("core_ap", success_count=6, v2_bucket=CORE),
            _route_row("core_af", success_count=2, v2_bucket=CORE),
            _route_row(
                "canary_1",
                success_count=8,
                v2_bucket=EASY_CANARY,
                individual_bucket=EASY_CANARY,
            ),
        ]
    )
    batch = [
        _scenario("core_var"),
        _scenario("core_ap"),
        _scenario("core_af"),
        _scenario("canary_1"),
    ]
    groups = [
        _group([True, False, True, False]),  # mixed, kept
        _group([True, True, True, True]),  # all-pass dropped
        _group([False, False, False, False]),  # all-fail dropped
        _group([True, True, True, True]),  # canary
    ]
    canary_flags = [False, False, False, True]
    gradient_groups = [g for g, c in zip(groups, canary_flags, strict=True) if not c]
    train_groups = filter_zero_variance_groups(gradient_groups)
    assert len(train_groups) == 1

    rows = phase6_train_grpo._a4_outcome_rows(
        groups=groups,
        train_groups=train_groups,
        batch=batch,
        route=route,
        canary_flags=canary_flags,
        step=3,
    )
    by_id = {r["task_id"]: r for r in rows}
    assert by_id["core_var"]["a4_residual_population_member"] is True
    assert by_id["core_ap"]["a4_residual_population_member"] is True
    assert by_id["core_af"]["a4_residual_population_member"] is True
    assert by_id["canary_1"]["a4_residual_population_member"] is False
    assert by_id["core_ap"]["retained_for_gradient"] is False
    assert by_id["core_af"]["retained_for_gradient"] is False
    assert by_id["core_ap"]["drop_polarity"] == "all_pass"
    assert by_id["core_af"]["drop_polarity"] == "all_fail"
    assert by_id["canary_1"]["probe_role"] == "legacy_selection_probe_diagnostic_only"

    metrics = phase6_train_grpo._a4_residual_metrics(
        groups=groups,
        train_groups=train_groups,
        batch=batch,
        route=route,
        canary_flags=canary_flags,
    )
    # population = 3 groups × 4 traj; successes = 2 + 4 + 0 = 6
    # expected = 0.5*4 + 0.75*4 + 0.25*4 = 2+3+1 = 6
    assert metrics["a4_residual/submitted_groups"] == 3.0
    assert metrics["a4_residual/submitted_trajectories"] == 12.0
    assert metrics["a4_residual/strict_success_count"] == 6.0
    assert metrics["a4_residual/strict_success_rate"] == pytest.approx(0.5)
    assert metrics["a4_residual/probe_pass_rate_mean"] == pytest.approx(0.5)
    assert metrics["a4_residual/value"] == pytest.approx(0.0)
    assert metrics["a4_residual/canary_excluded"] == 1.0
    assert metrics["a4_residual/pre_filter_population"] == 1.0
    assert metrics["a4_residual/includes_dropped_all_pass_all_fail"] == 1.0
    assert metrics["a4_residual/legacy_selection_probe_reused"] == 1.0
    assert metrics["a4_residual/diagnostic_only"] == 1.0


def test_a4_numerator_denominator_exact_from_audit_rows() -> None:
    route = _route(
        [
            _route_row("t1", success_count=4),
            _route_row("t2", success_count=6),
        ]
    )
    batch = [_scenario("t1"), _scenario("t2")]
    groups = [
        _group([True, True, False, False]),  # 2/4
        _group([True, False, False, False]),  # 1/4
    ]
    canary_flags = [False, False]
    train_groups = filter_zero_variance_groups(groups)
    metrics = phase6_train_grpo._a4_residual_metrics(
        groups=groups,
        train_groups=train_groups,
        batch=batch,
        route=route,
        canary_flags=canary_flags,
    )
    # successes 3/8; expected 0.5*4 + 0.75*4 = 5; residual = 3/8 - 5/8 = -0.25
    assert metrics["a4_residual/strict_success_count"] == 3.0
    assert metrics["a4_residual/submitted_trajectories"] == 8.0
    assert metrics["a4_residual/strict_success_rate"] == pytest.approx(3 / 8)
    assert metrics["a4_residual/probe_pass_rate_mean"] == pytest.approx(5 / 8)
    assert metrics["a4_residual/value"] == pytest.approx(3 / 8 - 5 / 8)


def test_a4_outcome_audit_append_and_recompute(tmp_path: Path) -> None:
    route = _route([_route_row("t1", success_count=4)])
    batch = [_scenario("t1")]
    groups = [_group([True, False, True, False])]
    canary_flags = [False]
    train_groups = filter_zero_variance_groups(groups)
    audit_path = tmp_path / "outcome_audit.jsonl"
    phase6_train_grpo._append_a4_outcome_audit(
        groups=groups,
        train_groups=train_groups,
        batch=batch,
        route=route,
        canary_flags=canary_flags,
        step=2,
        audit_path=audit_path,
    )
    phase6_train_grpo._append_a4_outcome_audit(
        groups=groups,
        train_groups=train_groups,
        batch=batch,
        route=route,
        canary_flags=canary_flags,
        step=3,
        audit_path=audit_path,
    )
    lines = [json.loads(line) for line in audit_path.read_text().splitlines() if line]
    assert len(lines) == 2
    assert lines[0]["outer_step"] == 2
    assert lines[1]["outer_step"] == 3
    assert lines[0]["a4_residual_population_member"] is True
    # exact recompute from audit rows
    traj = sum(int(r["trajectory_count"]) for r in lines)
    succ = sum(int(r["strict_success_count"]) for r in lines)
    exp = sum(float(r["probe_pass_rate"]) * int(r["trajectory_count"]) for r in lines)
    assert traj == 8
    assert succ == 4
    assert exp == pytest.approx(4.0)


def test_a4_disabled_metrics_path_omits_a4_keys() -> None:
    route = _route([_route_row("t1", success_count=4)])
    batch = [_scenario("t1")]
    groups = [_group([True, False, True, False])]
    train_groups = filter_zero_variance_groups(groups)
    metrics = phase6_train_grpo._train_step_metrics(
        groups=groups,
        train_groups=train_groups,
        batch=batch,
        sampler_config=ScenarioSamplerConfig(),
        epsilon=1e-12,
        v2_route=route,
        canary_flags=[False],
        a4_residual_accounting_enabled=False,
    )
    assert not any(k.startswith("a4_residual/") for k in metrics)


def test_a4_enabled_metrics_require_route_and_canary_flags() -> None:
    batch = [_scenario("t1")]
    groups = [_group([True, False])]
    train_groups = groups
    with pytest.raises(SidecarError, match="requires v2 route and canary flags"):
        phase6_train_grpo._train_step_metrics(
            groups=groups,
            train_groups=train_groups,
            batch=batch,
            sampler_config=ScenarioSamplerConfig(),
            epsilon=1e-12,
            v2_route=None,
            canary_flags=[False],
            a4_residual_accounting_enabled=True,
        )


def test_a4_empty_population_fail_closed() -> None:
    # Only canary submitted → residual population empty
    route = _route(
        [
            _route_row(
                "canary_1",
                success_count=8,
                v2_bucket=EASY_CANARY,
                individual_bucket=EASY_CANARY,
            )
        ]
    )
    batch = [_scenario("canary_1")]
    groups = [_group([True, True])]
    with pytest.raises(SidecarError, match="A4 residual population is empty"):
        phase6_train_grpo._a4_residual_metrics(
            groups=groups,
            train_groups=[],
            batch=batch,
            route=route,
            canary_flags=[True],
        )


def test_a4_gradient_ineligible_excluded_from_population() -> None:
    # individual easy + p>=7/8 → not gradient eligible under F2
    route = _route(
        [
            _route_row(
                "d6_sat",
                success_count=7,
                v2_bucket=CORE,
                individual_bucket=EASY_CANARY,
            ),
            _route_row("core_ok", success_count=4, v2_bucket=CORE),
        ]
    )
    batch = [_scenario("d6_sat"), _scenario("core_ok")]
    groups = [_group([True] * 4), _group([True, False, True, False])]
    canary_flags = [False, False]
    train_groups = filter_zero_variance_groups(groups)
    rows = phase6_train_grpo._a4_outcome_rows(
        groups=groups,
        train_groups=train_groups,
        batch=batch,
        route=route,
        canary_flags=canary_flags,
        step=0,
    )
    by_id = {r["task_id"]: r for r in rows}
    assert by_id["d6_sat"]["gradient_eligible"] is False
    assert by_id["d6_sat"]["a4_residual_population_member"] is False
    assert by_id["core_ok"]["a4_residual_population_member"] is True
    metrics = phase6_train_grpo._a4_residual_metrics(
        groups=groups,
        train_groups=train_groups,
        batch=batch,
        route=route,
        canary_flags=canary_flags,
    )
    assert metrics["a4_residual/submitted_groups"] == 1.0


def test_a4_run_metadata_records_flags() -> None:
    route = _route([_route_row("t1", success_count=4, v2_bucket=CORE)])
    meta = phase6_train_grpo._train_run_metadata(
        v2_route=route,
        learnability_pool=None,
        a4_residual_accounting_enabled=True,
        learnability_outcome_audit_path=Path("/tmp/outcome.jsonl"),
    )
    assert meta["a4_residual_accounting_enabled"] is True
    assert meta["a4_residual_population"] == "gradient_eligible_non_canary_pre_filter"
    assert meta["a4_legacy_selection_probe_role"] == "diagnostic_only"
    assert meta["learnability_outcome_audit_path"] == "/tmp/outcome.jsonl"


def test_a4_unknown_strict_success_fail_closed_for_population() -> None:
    route = _route([_route_row("t1", success_count=4)])
    batch = [_scenario("t1")]
    groups = [
        FakeGroup(
            [
                FakeArtTrajectory(0.5, metrics={}),  # missing strict_success
                FakeArtTrajectory(0.0, metrics={"strict_success": False}),
            ]
        )
    ]
    with pytest.raises(SidecarError, match="unknown_strict_success"):
        phase6_train_grpo._a4_outcome_rows(
            groups=groups,
            train_groups=[],
            batch=batch,
            route=route,
            canary_flags=[False],
            step=0,
        )


def test_disabled_mode_compat_grpo_defaults_unchanged() -> None:
    """Existing runs keep metric namespace when A4 flag is off."""

    cfg = GRPOTrainConfig(
        f2_desat_surface_enabled=True,
        learnability_v2_route_path=Path("route.jsonl"),
        learnability_selection_audit_path=Path("sel.jsonl"),
    )
    assert cfg.a4_residual_accounting_enabled is False
    meta = phase6_train_grpo._train_run_metadata(
        v2_route=None, learnability_pool=None, a4_residual_accounting_enabled=False
    )
    assert "a4_residual_accounting_enabled" not in meta
