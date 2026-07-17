"""Focused tests for the R2 -> T4-R learnability-v2 runtime integration.

Covers:
* env parsing for ``LEARNABILITY_V2_ROUTE_PATH`` /
  ``LEARNABILITY_SELECTION_AUDIT_PATH``.
* ``GRPOTrainConfig`` v2 field defaults (v1 path unchanged when absent).
* v2 route load + pool build through ``_load_v2_learnability_pool_or_fallback``.
* per-rollout JSONL audit rows (fields, mean, append behaviour).
* numeric selected probe-pass-rate mean metric in ``_train_step_metrics``.
* fail-closed raise when a selected task lacks v2 route metadata.
* v1 sidecar path remaining unchanged when no v2 route is set.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, cast

import pytest
from phase6.art import minloop_launcher as phase6_minloop_launcher
from phase6.art import train_grpo as phase6_train_grpo
from phase6.art.learnability_pool import (
    EASY as V1_EASY,
)
from phase6.art.learnability_pool import (
    LEARNABLE as V1_LEARNABLE,
)
from phase6.art.learnability_pool import (
    TOO_HARD as V1_TOO_HARD,
)
from phase6.art.learnability_pool import SidecarError
from phase6.art.learnability_pool_v2 import (
    CORE,
    DIAGNOSTIC_QUEUE,
    EASY_CANARY,
    V2Route,
    V2RouteRow,
    build_v2_learnability_pool,
    selected_v2_audit_rows,
    selected_v2_probe_pass_rate_mean,
    serialize_v2_route,
)
from phase6.art.rl_task_pool import RLTaskScenario
from phase6.art.scenario_sampler import ScenarioSamplerConfig
from phase6.art.train_grpo import GRPOTrainConfig, _train_run_metadata

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _scenario(
    task_id: str,
    *,
    task_type: str = "loan_repayment_query",
    expected: str = "Finish",
) -> RLTaskScenario:
    return RLTaskScenario(
        task={"task_id": task_id},
        sample_id=task_id,
        task_id=task_id,
        task_type=task_type,
        expected_terminal_action=expected,
    )


def _v2_route_row(
    task_id: str,
    success_count: int,
    *,
    source: str = "t2",
    task_type: str = "loan_repayment_query",
    expected: str = "Finish",
    k: int = 8,
) -> V2RouteRow:
    bucket = CORE if source == "t7" else _bucket_for(success_count, k)
    return V2RouteRow(
        task_id=task_id,
        task_type=task_type,
        expected_terminal_action=expected,
        k=k,
        success_count=success_count,
        pass_rate=success_count / k,
        v2_bucket=bucket,
        source=source,
        probe_checkpoint="pre-rl-sft:qwen3-4b:ckpt720",
        probe_date="2026-07-14",
        pass_criterion="strict_success==1",
    )


def _bucket_for(success_count: int, k: int) -> str:
    if success_count <= 0:
        return DIAGNOSTIC_QUEUE
    if success_count == 1:
        return "r3_queue"
    if success_count >= k or success_count == k - 1:
        return EASY_CANARY
    return CORE


def _make_route(rows: list[V2RouteRow], *, path: Path | None = None) -> V2Route:
    return V2Route(
        rows={r.task_id: r for r in rows},
        path=path or Path("test"),
        file_hash="test_hash_0123456789abcdef",
        pool_version="learnability-v2-test",
        t2_sidecar_sha="t2_hash",
        t7_sidecar_sha="t7_hash",
    )


def _write_route_jsonl(tmp_path: Path, rows: list[V2RouteRow]) -> Path:
    route = _make_route(rows)
    route_path = tmp_path / "learnability_v2_route.jsonl"
    serialize_v2_route(route, route_path)
    return route_path


def _sidecar_dict(
    task_id: str,
    success_count: int,
    *,
    task_type: str = "loan_repayment_query",
    expected: str = "Finish",
    k: int = 8,
) -> dict[str, Any]:
    if success_count == k:
        bucket = V1_EASY
    elif success_count == 0:
        bucket = V1_TOO_HARD
    else:
        bucket = V1_LEARNABLE
    return {
        "task_id": task_id,
        "task_type": task_type,
        "expected_terminal_action": expected,
        "k": k,
        "success_count": success_count,
        "pass_rate": success_count / k,
        "learnability_bucket": bucket,
        "pass_criterion": "strict_success==1",
        "probe_checkpoint": "pre-rl-sft:qwen3-4b:ckpt720",
        "probe_date": "2026-07-14",
    }


def _write_sidecar(tmp_path: Path, rows: list[dict[str, Any]], name: str) -> Path:
    path = tmp_path / name
    path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False, sort_keys=True) for r in rows) + "\n",
        encoding="utf-8",
    )
    return path


# ---------------------------------------------------------------------------
# Env parsing
# ---------------------------------------------------------------------------


class TestEnvParsing:
    def test_optional_path_none_when_unset(self, monkeypatch: Any) -> None:
        monkeypatch.delenv("LEARNABILITY_V2_ROUTE_PATH", raising=False)
        monkeypatch.delenv("LEARNABILITY_SELECTION_AUDIT_PATH", raising=False)
        assert phase6_minloop_launcher._env_optional_path("LEARNABILITY_V2_ROUTE_PATH") is None
        assert (
            phase6_minloop_launcher._env_optional_path("LEARNABILITY_SELECTION_AUDIT_PATH") is None
        )

    def test_optional_path_returns_path(self, monkeypatch: Any) -> None:
        monkeypatch.setenv("LEARNABILITY_V2_ROUTE_PATH", "/tmp/route.jsonl")
        monkeypatch.setenv("LEARNABILITY_SELECTION_AUDIT_PATH", "/tmp/audit.jsonl")
        assert phase6_minloop_launcher._env_optional_path("LEARNABILITY_V2_ROUTE_PATH") == Path(
            "/tmp/route.jsonl"
        )
        assert phase6_minloop_launcher._env_optional_path(
            "LEARNABILITY_SELECTION_AUDIT_PATH"
        ) == Path("/tmp/audit.jsonl")

    def test_optional_path_none_for_empty_or_null(self, monkeypatch: Any) -> None:
        for raw in ("", "  ", "none", "None", "null"):
            monkeypatch.setenv("LEARNABILITY_V2_ROUTE_PATH", raw)
            assert (
                phase6_minloop_launcher._env_optional_path("LEARNABILITY_V2_ROUTE_PATH") is None
            ), f"raw={raw!r}"

    def test_grpo_config_defaults_v2_fields_none(self) -> None:
        cfg = GRPOTrainConfig()
        assert cfg.learnability_v2_route_path is None
        assert cfg.learnability_selection_audit_path is None

    def test_unset_bucket_weights_remain_none_for_route_derivation(self, monkeypatch: Any) -> None:
        monkeypatch.delenv("VARIANCE_AWARE_BUCKET_WEIGHTS", raising=False)
        assert (
            phase6_minloop_launcher._env_optional_bucket_weights("VARIANCE_AWARE_BUCKET_WEIGHTS")
            is None
        )
        monkeypatch.setenv(
            "VARIANCE_AWARE_BUCKET_WEIGHTS",
            "loan_repayment_query|Finish=1",
        )
        assert phase6_minloop_launcher._env_optional_bucket_weights(
            "VARIANCE_AWARE_BUCKET_WEIGHTS"
        ) == {("loan_repayment_query", "Finish"): 1.0}

    def test_v2_training_requires_selection_audit_path(self) -> None:
        with pytest.raises(SidecarError, match="requires learnability_selection_audit_path"):
            asyncio.run(
                phase6_train_grpo.train_grpo(
                    model_config=cast(Any, object()),
                    backend_config=cast(Any, object()),
                    train_config=GRPOTrainConfig(
                        train_steps=1,
                        learnability_pool_enabled=True,
                        learnability_v2_route_path=Path("route.jsonl"),
                    ),
                    simulator=object(),
                    reward_clients=cast(Any, object()),
                )
            )


class TestV2SamplerWeights:
    def test_route_weights_are_used_without_operator_override(self) -> None:
        route = _make_route(
            [
                _v2_route_row("core-1", 4, task_type="loan_repayment_query"),
                _v2_route_row("canary-1", 8, task_type="withdrawal_for_rent"),
            ]
        )
        scenarios = [
            _scenario("core-1", task_type="loan_repayment_query"),
            _scenario("canary-1", task_type="withdrawal_for_rent"),
        ]
        pool = build_v2_learnability_pool(scenarios, route)
        config = phase6_train_grpo._scenario_sampler_config(
            GRPOTrainConfig(), learnability_pool=pool, v2_route=route
        )
        assert config.bucket_weights == {
            ("loan_repayment_query", "Finish"): 0.5,
            ("withdrawal_for_rent", "Finish"): 0.5,
        }

    def test_operator_weights_override_route_weights(self) -> None:
        route = _make_route([_v2_route_row("core-1", 4)])
        pool = build_v2_learnability_pool([_scenario("core-1")], route)
        override = {("loan_repayment_query", "Escalate"): 1.0}
        config = phase6_train_grpo._scenario_sampler_config(
            GRPOTrainConfig(variance_aware_bucket_weights=override),
            learnability_pool=pool,
            v2_route=route,
        )
        assert config.bucket_weights == override


# ---------------------------------------------------------------------------
# Audit rows + mean metric (pure functions)
# ---------------------------------------------------------------------------


class TestV2AuditRows:
    def test_audit_rows_contain_all_required_fields(self) -> None:
        route = _make_route(
            [
                _v2_route_row("t1", 4, source="t2"),
                _v2_route_row("t7-1", 5, source="t7"),
            ]
        )
        batch = [_scenario("t1"), _scenario("t7-1")]
        rows = selected_v2_audit_rows(batch, route, step=3)

        assert len(rows) == 2
        for row in rows:
            assert set(row) == {
                "outer_step",
                "task_id",
                "source",
                "v2_bucket",
                "probe_pass_rate",
                "effective_probe_k",
                "effective_probe_success_count",
                "mean_selected_pass_rate",
                # S3-R2 F2 audit fields (always present; sampling_weight may be 0)
                "gradient_eligible",
                "canary",
                "sampling_weight",
                "individual_bucket",
            }
            assert row["outer_step"] == 3
            assert isinstance(row["gradient_eligible"], bool)
            assert isinstance(row["canary"], bool)
            assert isinstance(row["sampling_weight"], float)

    def test_audit_rows_mean_is_batch_mean(self) -> None:
        route = _make_route(
            [
                _v2_route_row("t1", 4),  # 0.5
                _v2_route_row("t2", 6),  # 0.75
                _v2_route_row("t3", 2),  # 0.25
            ]
        )
        batch = [_scenario("t1"), _scenario("t2"), _scenario("t3")]
        rows = selected_v2_audit_rows(batch, route, step=0)

        mean = (0.5 + 0.75 + 0.25) / 3
        for row in rows:
            assert row["mean_selected_pass_rate"] == pytest.approx(mean)
        assert rows[0]["probe_pass_rate"] == 0.5
        assert rows[1]["probe_pass_rate"] == 0.75
        assert rows[2]["probe_pass_rate"] == 0.25
        assert {r["task_id"] for r in rows} == {"t1", "t2", "t3"}
        assert {r["source"] for r in rows} == {"t2"}
        assert {r["v2_bucket"] for r in rows} == {CORE}

    def test_audit_rows_preserve_source_and_bucket(self) -> None:
        route = _make_route(
            [
                _v2_route_row("core-1", 4, source="t2"),
                _v2_route_row("canary-1", 8, source="t2"),
                _v2_route_row("diagnostic-1", 0, source="t2"),
                _v2_route_row("t7-1", 7, source="t7"),
            ]
        )
        batch = [
            _scenario("core-1"),
            _scenario("canary-1"),
            _scenario("diagnostic-1"),
            _scenario("t7-1"),
        ]
        rows = selected_v2_audit_rows(batch, route, step=1)
        by_id = {r["task_id"]: r for r in rows}
        assert by_id["core-1"]["v2_bucket"] == CORE
        assert by_id["canary-1"]["v2_bucket"] == EASY_CANARY
        assert by_id["diagnostic-1"]["v2_bucket"] == DIAGNOSTIC_QUEUE
        assert by_id["t7-1"]["v2_bucket"] == CORE
        assert by_id["t7-1"]["source"] == "t7"
        assert by_id["core-1"]["source"] == "t2"


class TestV2ProbePassRateMean:
    def test_mean_over_selected_batch(self) -> None:
        route = _make_route(
            [
                _v2_route_row("t1", 4),
                _v2_route_row("t2", 6),
            ]
        )
        batch = [_scenario("t1"), _scenario("t2")]
        assert selected_v2_probe_pass_rate_mean(batch, route) == pytest.approx(0.625)

    def test_mean_empty_batch_is_zero(self) -> None:
        route = _make_route([_v2_route_row("t1", 4)])
        assert selected_v2_probe_pass_rate_mean([], route) == 0.0


class TestMissingMetadata:
    def test_audit_rows_fail_closed_on_missing_route_metadata(self) -> None:
        route = _make_route([_v2_route_row("t1", 4)])
        batch = [_scenario("t1"), _scenario("not-in-route")]
        with pytest.raises(Exception, match="v2 route missing metadata"):
            selected_v2_audit_rows(batch, route, step=0)

    def test_mean_fail_closed_on_missing_route_metadata(self) -> None:
        route = _make_route([_v2_route_row("t1", 4)])
        batch = [_scenario("not-in-route")]
        with pytest.raises(Exception, match="v2 route missing metadata"):
            selected_v2_probe_pass_rate_mean(batch, route)


# ---------------------------------------------------------------------------
# _append_v2_selection_audit (train_grpo helper)
# ---------------------------------------------------------------------------


class TestAppendV2SelectionAudit:
    def test_appends_jsonl_rows_and_returns_mean(self, tmp_path: Path) -> None:
        route = _make_route(
            [
                _v2_route_row("t1", 4),
                _v2_route_row("t2", 6),
            ]
        )
        audit_path = tmp_path / "audit.jsonl"
        batch = [_scenario("t1"), _scenario("t2")]

        mean = phase6_train_grpo._append_v2_selection_audit(
            batch, route, step=7, audit_path=audit_path
        )

        assert mean == pytest.approx(0.625)
        lines = audit_path.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 2
        rows = [json.loads(line) for line in lines]
        for row in rows:
            assert row["outer_step"] == 7
            assert row["mean_selected_pass_rate"] == pytest.approx(0.625)
        assert {r["task_id"] for r in rows} == {"t1", "t2"}

    def test_appends_across_steps(self, tmp_path: Path) -> None:
        route = _make_route([_v2_route_row("t1", 4)])
        audit_path = tmp_path / "audit.jsonl"
        batch = [_scenario("t1")]

        phase6_train_grpo._append_v2_selection_audit(batch, route, step=0, audit_path=audit_path)
        phase6_train_grpo._append_v2_selection_audit(batch, route, step=1, audit_path=audit_path)

        rows = [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines()]
        assert [r["outer_step"] for r in rows] == [0, 1]

    def test_no_write_when_path_none(self, tmp_path: Path) -> None:
        route = _make_route([_v2_route_row("t1", 4)])
        batch = [_scenario("t1")]

        mean = phase6_train_grpo._append_v2_selection_audit(batch, route, step=0, audit_path=None)
        assert mean == 0.5
        # No file should have been created.
        assert list(tmp_path.iterdir()) == []

    def test_fail_closed_on_missing_metadata(self, tmp_path: Path) -> None:
        route = _make_route([_v2_route_row("t1", 4)])
        audit_path = tmp_path / "audit.jsonl"
        batch = [_scenario("missing")]
        with pytest.raises(Exception, match="v2 route missing metadata"):
            phase6_train_grpo._append_v2_selection_audit(
                batch, route, step=0, audit_path=audit_path
            )
        assert not audit_path.exists()


# ---------------------------------------------------------------------------
# _train_step_metrics v2 mean metric
# ---------------------------------------------------------------------------


class TestTrainStepMetricsV2Mean:
    def _sampler_config(self) -> ScenarioSamplerConfig:
        return ScenarioSamplerConfig(seed=20260609)

    def test_metrics_include_v2_mean_when_route_set(self) -> None:
        route = _make_route(
            [
                _v2_route_row("t1", 4),
                _v2_route_row("t2", 6),
            ]
        )
        batch = [_scenario("t1"), _scenario("t2")]
        metrics = phase6_train_grpo._train_step_metrics(
            groups=[],
            train_groups=[],
            batch=batch,
            sampler_config=self._sampler_config(),
            epsilon=1e-12,
            v2_route=route,
        )
        assert metrics["sampler/learnability/v2_selected_probe_pass_rate_mean"] == pytest.approx(
            0.625
        )

    def test_metrics_skip_v2_mean_when_no_route(self) -> None:
        batch = [_scenario("t1")]
        metrics = phase6_train_grpo._train_step_metrics(
            groups=[],
            train_groups=[],
            batch=batch,
            sampler_config=self._sampler_config(),
            epsilon=1e-12,
            v2_route=None,
        )
        assert "sampler/learnability/v2_selected_probe_pass_rate_mean" not in metrics

    def test_metrics_fail_closed_on_missing_metadata(self) -> None:
        route = _make_route([_v2_route_row("t1", 4)])
        batch = [_scenario("missing")]
        with pytest.raises(Exception, match="v2 route missing metadata"):
            phase6_train_grpo._train_step_metrics(
                groups=[],
                train_groups=[],
                batch=batch,
                sampler_config=self._sampler_config(),
                epsilon=1e-12,
                v2_route=route,
            )


# ---------------------------------------------------------------------------
# _train_run_metadata (route SHA / pool version preservation)
# ---------------------------------------------------------------------------


class TestTrainRunMetadata:
    def test_v2_route_metadata_preserved(self) -> None:
        route = _make_route([_v2_route_row("t1", 4)], path=Path("/x/route.jsonl"))
        meta = _train_run_metadata(v2_route=route, learnability_pool=None)
        assert meta["learnability_v2_route_path"] == "/x/route.jsonl"
        assert meta["learnability_v2_route_sha"] == route.file_hash
        assert meta["learnability_v2_pool_version"] == route.pool_version

    def test_empty_metadata_without_learnability(self) -> None:
        assert _train_run_metadata(v2_route=None, learnability_pool=None) == {}


# ---------------------------------------------------------------------------
# v2 route load + pool build (loader dispatch)
# ---------------------------------------------------------------------------


class TestV2LoadAndV1Unchanged:
    def test_v2_load_builds_pool_from_route(self, monkeypatch: Any, tmp_path: Path) -> None:
        route_rows = [
            _v2_route_row("core-1", 4, source="t2"),
            _v2_route_row("canary-1", 8, source="t2"),
            _v2_route_row("diagnostic-1", 0, source="t2"),
            _v2_route_row("r3-1", 1, source="t2"),
            _v2_route_row("t7-1", 5, source="t7"),
        ]
        route_path = _write_route_jsonl(tmp_path, route_rows)

        scenarios = [
            _scenario("core-1"),
            _scenario("canary-1"),
            _scenario("diagnostic-1"),
            _scenario("r3-1"),
            _scenario("t7-1"),
        ]

        def fake_load_rl_task_pool(*_args: Any, **_kwargs: Any) -> list[RLTaskScenario]:
            return scenarios

        monkeypatch.setattr(phase6_train_grpo, "load_rl_task_pool", fake_load_rl_task_pool)

        train_config = GRPOTrainConfig(
            learnability_pool_enabled=True,
            learnability_v2_route_path=route_path,
            learnability_require_full_coverage=False,
        )
        v2_route, pool = phase6_train_grpo._load_v2_learnability_pool_or_fallback(train_config)

        assert v2_route is not None
        assert v2_route.file_hash  # populated by load_v2_route
        assert v2_route.pool_version.startswith("learnability-v2-")
        assert pool is not None
        all_ids = {s.task_id for s in pool.all_scenarios}
        assert "core-1" in all_ids
        assert "canary-1" in all_ids
        assert "diagnostic-1" not in all_ids
        assert "t7-1" in all_ids
        assert "r3-1" not in all_ids  # r3_queue excluded from training pool

    def test_v2_load_fail_closed_on_missing_route(self, monkeypatch: Any, tmp_path: Path) -> None:
        train_config = GRPOTrainConfig(
            learnability_pool_enabled=True,
            learnability_v2_route_path=tmp_path / "does_not_exist.jsonl",
            learnability_allow_legacy_fallback=False,
        )
        monkeypatch.setattr(
            phase6_train_grpo,
            "load_rl_task_pool",
            lambda *_a, **_k: [_scenario("core-1")],
        )
        with pytest.raises(Exception, match="v2 route file not found"):
            phase6_train_grpo._load_v2_learnability_pool_or_fallback(train_config)

    def test_v1_sidecar_path_unchanged_when_route_absent(
        self, monkeypatch: Any, tmp_path: Path
    ) -> None:
        """When learnability_v2_route_path is None, the v1 sidecar loader is used."""
        sidecar_path = _write_sidecar(
            tmp_path,
            [
                _sidecar_dict("learn-1", 4),
                _sidecar_dict("easy-1", 8),
                _sidecar_dict("hard-1", 0),
            ],
            "sidecar.jsonl",
        )

        scenarios = [
            _scenario("learn-1"),
            _scenario("easy-1"),
            _scenario("hard-1"),
        ]
        monkeypatch.setattr(
            phase6_train_grpo,
            "load_rl_task_pool",
            lambda *_a, **_k: scenarios,
        )

        v2_calls: list[int] = []
        original_v2 = phase6_train_grpo._load_v2_learnability_pool_or_fallback

        def spy_v2(config: Any) -> Any:
            v2_calls.append(1)
            return original_v2(config)

        monkeypatch.setattr(phase6_train_grpo, "_load_v2_learnability_pool_or_fallback", spy_v2)

        train_config = GRPOTrainConfig(
            learnability_pool_enabled=True,
            learnability_sidecar_path=sidecar_path,
            learnability_v2_route_path=None,
            learnability_require_full_coverage=False,
        )
        pool = phase6_train_grpo._load_learnability_pool_or_fallback(train_config)

        # v1 path produces a pool; v2 loader was not dispatched by the v1 loader.
        assert pool is not None
        assert v2_calls == []
        assert {s.task_id for s in pool.all_scenarios} == {"learn-1", "easy-1", "hard-1"}

    def test_train_grpo_dispatches_v2_loader_when_route_set(
        self, monkeypatch: Any, tmp_path: Path
    ) -> None:
        """train_grpo routes to the v2 loader when v2 route path is set."""
        from phase6.art import model_config as phase6_model_config
        from phase6.art import rollout as phase6_rollout

        route_rows = [_v2_route_row("core-1", 4, source="t2")]
        route_path = _write_route_jsonl(tmp_path, route_rows)

        class NoopModel:
            async def get_step(self) -> int:
                return 0

        class NoopBackend:
            pass

        model = NoopModel()
        backend = NoopBackend()

        async def fake_register(*_a: Any, **_k: Any) -> tuple[Any, Any]:
            return model, backend

        async def fake_close(_b: Any) -> None:
            return None

        monkeypatch.setattr(phase6_train_grpo, "register_model_with_backend", fake_register)
        monkeypatch.setattr(phase6_train_grpo, "close_backend", fake_close)
        monkeypatch.setattr(
            phase6_train_grpo,
            "load_rl_task_pool",
            lambda *_a, **_k: [_scenario("core-1")],
        )

        v2_calls: list[int] = []
        original_v2 = phase6_train_grpo._load_v2_learnability_pool_or_fallback

        def spy_v2(config: Any) -> Any:
            v2_calls.append(1)
            return original_v2(config)

        monkeypatch.setattr(phase6_train_grpo, "_load_v2_learnability_pool_or_fallback", spy_v2)

        metadata = asyncio.run(
            phase6_train_grpo.train_grpo(
                model_config=phase6_model_config.Phase6ModelConfig(),
                backend_config=phase6_model_config.Phase6BackendConfig(path=Path(".art-test")),
                train_config=GRPOTrainConfig(
                    train_steps=0,
                    max_val_tasks=1,
                    learnability_pool_enabled=True,
                    learnability_v2_route_path=route_path,
                    learnability_require_full_coverage=False,
                ),
                simulator=object(),
                reward_clients=phase6_rollout.RewardClients(nli_checker=cast(Any, object())),
            )
        )

        assert v2_calls == [1]
        assert metadata["learnability_v2_route_sha"] is not None
        assert metadata["learnability_v2_pool_version"].startswith("learnability-v2-")

    def test_train_grpo_uses_v1_loader_when_route_absent(
        self, monkeypatch: Any, tmp_path: Path
    ) -> None:
        """train_grpo routes to the v1 loader (not v2) when no v2 route is set."""
        from phase6.art import model_config as phase6_model_config
        from phase6.art import rollout as phase6_rollout

        sidecar_path = _write_sidecar(tmp_path, [_sidecar_dict("learn-1", 4)], "sidecar.jsonl")

        class NoopModel:
            async def get_step(self) -> int:
                return 0

        class NoopBackend:
            pass

        model = NoopModel()
        backend = NoopBackend()

        async def fake_register(*_a: Any, **_k: Any) -> tuple[Any, Any]:
            return model, backend

        async def fake_close(_b: Any) -> None:
            return None

        monkeypatch.setattr(phase6_train_grpo, "register_model_with_backend", fake_register)
        monkeypatch.setattr(phase6_train_grpo, "close_backend", fake_close)
        monkeypatch.setattr(
            phase6_train_grpo,
            "load_rl_task_pool",
            lambda *_a, **_k: [_scenario("learn-1")],
        )

        v2_calls: list[int] = []

        def fake_v2_loader(_config: Any) -> tuple[None, None]:
            v2_calls.append(1)
            return None, None

        monkeypatch.setattr(
            phase6_train_grpo,
            "_load_v2_learnability_pool_or_fallback",
            fake_v2_loader,
        )

        asyncio.run(
            phase6_train_grpo.train_grpo(
                model_config=phase6_model_config.Phase6ModelConfig(),
                backend_config=phase6_model_config.Phase6BackendConfig(path=Path(".art-test")),
                train_config=GRPOTrainConfig(
                    train_steps=0,
                    max_val_tasks=1,
                    learnability_pool_enabled=True,
                    learnability_sidecar_path=sidecar_path,
                    learnability_v2_route_path=None,
                    learnability_require_full_coverage=False,
                ),
                simulator=object(),
                reward_clients=phase6_rollout.RewardClients(nli_checker=cast(Any, object())),
            )
        )

        assert v2_calls == []
