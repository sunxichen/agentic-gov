"""Tests for Phase 6 S3-R R2 learnability-v2 pool recomposition (Amendment A1-3).

Covers individual v2 bucketing rules, pair-safe unit keying from actual
manifest metadata, v2 route build/serialize/load, T2+T7 merge, composition
table, binomial expected all-fail drop, stratified weights, pass_rate
preservation, runtime loader (build_v2_learnability_pool), and SHA-bearing
report reproducibility.

All tests use synthetic fixtures except the integration test which
exercises the real frozen artifacts.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from phase3.data.convert_stream1_to_llamafactory import STREAM1_FILES
from phase6.art import train_grpo as phase6_train_grpo
from phase6.art.learnability_pool import (
    CURRICULUM_BRIDGE as V1_CURRICULUM_BRIDGE,
)
from phase6.art.learnability_pool import (
    EASY as V1_EASY,
)
from phase6.art.learnability_pool import (
    LEARNABLE as V1_LEARNABLE,
)
from phase6.art.learnability_pool import (
    TOO_HARD as V1_TOO_HARD,
)
from phase6.art.learnability_pool import (
    SidecarError,
    SidecarRow,
)
from phase6.art.learnability_pool_v2 import (
    CORE,
    CURRICULUM,
    DIAGNOSTIC_QUEUE,
    EASY_CANARY,
    FROZEN_T2_SIDECAR_SHA,
    R3_PROBE_CHECKPOINT,
    R3_QUEUE,
    R3_SAMPLING_PARAMS,
    V2Route,
    V2RouteRow,
    build_composition_table,
    build_v2_learnability_pool,
    build_v2_pool_composition,
    build_v2_route,
    collect_pass_rates,
    compute_expected_drop,
    compute_stratified_weights,
    load_r3_overlay_sidecar,
    load_t2_sidecar,
    load_t7_learnable_sidecar,
    load_v2_route,
    selected_v2_audit_rows,
    selected_v2_probe_pass_rate_mean,
    serialize_v2_route,
    v2_bucket_for_success_count,
    v2_composition_report,
    v2_pass_rate_map,
    v2_unit_bucket_for_sampler,
    v2_unit_key_from_metadata,
)
from phase6.art.rl_task_pool import RLTaskScenario
from phase6.free_rollout_eval import LEARNABILITY_SIDECAR_FILE, load_stream1_task_corpus

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _sidecar_row(
    task_id: str,
    success_count: int,
    *,
    task_type: str = "loan_repayment_query",
    expected: str = "Finish",
    k: int = 8,
    probe_checkpoint: str = "pre-rl-sft:qwen3-4b:checkpoint-720:merged_4b_ckpt720",
    probe_date: str = "2026-07-14",
    pass_criterion: str = "strict_success==1",
    sampling_params: dict[str, Any] | None = None,
) -> SidecarRow:
    if success_count == k:
        bucket = V1_EASY
    elif success_count == 0:
        bucket = V1_TOO_HARD
    else:
        bucket = V1_LEARNABLE
    raw: dict[str, Any] = {
        "task_id": task_id,
        "task_type": task_type,
        "expected_terminal_action": expected,
        "k": k,
        "success_count": success_count,
        "pass_rate": success_count / k,
        "learnability_bucket": bucket,
        "pass_criterion": pass_criterion,
        "probe_checkpoint": probe_checkpoint,
        "probe_date": probe_date,
    }
    if sampling_params is not None:
        raw["sampling_params"] = sampling_params
    from phase6.art.learnability_pool import parse_sidecar_row

    return parse_sidecar_row(raw)


def _v2_route_row(
    task_id: str,
    success_count: int,
    *,
    source: str = "t2",
    task_type: str = "loan_repayment_query",
    expected: str = "Finish",
    k: int = 8,
    pair_id: str | None = None,
    pair_side: str | None = None,
    naturalization_of: str | None = None,
) -> V2RouteRow:
    row = _sidecar_row(task_id, success_count, task_type=task_type, expected=expected, k=k)
    if source == "t7":
        bucket = CORE  # T7 learnable always core
    else:
        bucket = v2_bucket_for_success_count(success_count, k)
    return V2RouteRow(
        task_id=row.task_id,
        task_type=row.task_type,
        expected_terminal_action=row.expected_terminal_action,
        k=row.k,
        success_count=row.success_count,
        pass_rate=row.pass_rate,
        v2_bucket=bucket,
        source=source,
        probe_checkpoint=row.probe_checkpoint,
        probe_date=row.probe_date,
        pass_criterion=row.pass_criterion,
        pair_id=pair_id,
        pair_side=pair_side,
        naturalization_of=naturalization_of,
    )


def _write_sidecar(
    tmp_path: Path,
    rows: list[dict[str, Any]],
    name: str = "sidecar.jsonl",
) -> Path:
    path = tmp_path / name
    path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False, sort_keys=True) for r in rows) + "\n",
        encoding="utf-8",
    )
    return path


def _write_manifest(
    tmp_path: Path,
    rows: list[dict[str, Any]],
    name: str = "manifest.jsonl",
) -> Path:
    path = tmp_path / name
    path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False, sort_keys=True) for r in rows) + "\n",
        encoding="utf-8",
    )
    return path


def _sidecar_dict(
    task_id: str,
    success_count: int,
    *,
    task_type: str = "loan_repayment_query",
    expected: str = "Finish",
    k: int = 8,
    probe_checkpoint: str = "pre-rl-sft:qwen3-4b:checkpoint-720:merged_4b_ckpt720",
    probe_date: str = "2026-07-14",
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
        "probe_checkpoint": probe_checkpoint,
        "probe_date": probe_date,
    }


def _manifest_row(
    task_id: str,
    *,
    pair_id: str | None = None,
    pair_side: str | None = None,
    naturalization_of: str | None = None,
    task_type: str = "loan_repayment_query",
    expected: str = "Finish",
) -> dict[str, Any]:
    return {
        "sample_id": f"sample_{task_id}",
        "task_id": task_id,
        "task_type": task_type,
        "split": "train",
        "expected_terminal_action": expected,
        "pair_id": pair_id,
        "pair_side": pair_side,
        "naturalization_of": naturalization_of,
    }


def _make_route(rows: list[V2RouteRow]) -> V2Route:
    """Build a minimal V2Route from V2RouteRow list for testing."""
    return V2Route(
        rows={r.task_id: r for r in rows},
        path=Path("test"),
        file_hash="test_hash",
        pool_version="learnability-v2-test",
        t2_sidecar_sha="t2_hash",
        t7_sidecar_sha="t7_hash",
    )


def _scenario(
    task_id: str,
    *,
    task_type: str = "loan_repayment_query",
    expected: str = "Finish",
    pair_id: str | None = None,
    pair_side: str | None = None,
    naturalization_of: str | None = None,
) -> RLTaskScenario:
    return RLTaskScenario(
        task={"task_id": task_id},
        sample_id=task_id,
        task_id=task_id,
        task_type=task_type,
        expected_terminal_action=expected,
        pair_id=pair_id,
        pair_side=pair_side,
        naturalization_of=naturalization_of,
    )


def _r3_sidecar_row(row: V2RouteRow, success_count: int) -> dict[str, Any]:
    return {
        "task_id": row.task_id,
        "task_type": row.task_type,
        "expected_terminal_action": row.expected_terminal_action,
        "k": 16,
        "success_count": success_count,
        "pass_rate": success_count / 16,
        "learnability_bucket": V1_LEARNABLE if success_count else V1_TOO_HARD,
        "pass_criterion": "strict_success==1",
        "probe_checkpoint": R3_PROBE_CHECKPOINT,
        "probe_date": "2026-07-16",
        "sampling_params": R3_SAMPLING_PARAMS,
    }


# ---------------------------------------------------------------------------
# v2 bucket assignment tests (individual)
# ---------------------------------------------------------------------------


class TestV2BucketForSuccessCount:
    def test_s0_is_diagnostic_queue(self) -> None:
        assert v2_bucket_for_success_count(0, k=8) == DIAGNOSTIC_QUEUE

    def test_s1_is_r3_queue(self) -> None:
        assert v2_bucket_for_success_count(1, k=8) == R3_QUEUE

    @pytest.mark.parametrize("s", [2, 3, 4, 5, 6])
    def test_s2_to_6_is_core(self, s: int) -> None:
        assert v2_bucket_for_success_count(s, k=8) == CORE

    def test_s7_is_easy_canary(self) -> None:
        assert v2_bucket_for_success_count(7, k=8) == EASY_CANARY

    def test_s8_is_easy_canary(self) -> None:
        assert v2_bucket_for_success_count(8, k=8) == EASY_CANARY

    def test_s0_k4_is_diagnostic_queue(self) -> None:
        assert v2_bucket_for_success_count(0, k=4) == DIAGNOSTIC_QUEUE

    def test_s1_k4_is_r3_queue(self) -> None:
        assert v2_bucket_for_success_count(1, k=4) == R3_QUEUE

    def test_s2_k4_is_core(self) -> None:
        assert v2_bucket_for_success_count(2, k=4) == CORE

    def test_s3_k4_is_easy_canary(self) -> None:
        assert v2_bucket_for_success_count(3, k=4) == EASY_CANARY

    def test_s4_k4_is_easy_canary(self) -> None:
        assert v2_bucket_for_success_count(4, k=4) == EASY_CANARY


# ---------------------------------------------------------------------------
# Pair-safe unit key from actual metadata tests
# ---------------------------------------------------------------------------


class TestV2UnitKeyFromMetadata:
    def test_solo_task(self) -> None:
        assert v2_unit_key_from_metadata(None, None, None, "hard_v1_001") == "task:hard_v1_001"

    def test_canonical_pair_a(self) -> None:
        assert (
            v2_unit_key_from_metadata("pair_BD-C1-004", "A", None, "BD-C1-004_A")
            == "canonical:pair_BD-C1-004"
        )

    def test_canonical_pair_b(self) -> None:
        assert (
            v2_unit_key_from_metadata("pair_BD-C1-004", "B", None, "BD-C1-004_B")
            == "canonical:pair_BD-C1-004"
        )

    def test_naturalized_pair(self) -> None:
        key = v2_unit_key_from_metadata(
            "pair_BD-C2-001__nat", "A", "pair_BD-C2-001", "BD-C2-001_A__nat"
        )
        assert key == "naturalized:pair_BD-C2-001"

    def test_naturalized_pair_without_nat_of(self) -> None:
        key = v2_unit_key_from_metadata("pair_BD-C2-001__nat", "A", None, "BD-C2-001_A__nat")
        assert key == "naturalized:pair_BD-C2-001"

    def test_canonical_and_naturalized_are_distinct(self) -> None:
        canon = v2_unit_key_from_metadata("pair_BD-C1-004", "A", None, "BD-C1-004_A")
        nat = v2_unit_key_from_metadata(
            "pair_BD-C1-004__nat", "A", "pair_BD-C1-004", "BD-C1-004_A__nat"
        )
        assert canon != nat

    def test_uses_actual_metadata_not_task_id_suffix(self) -> None:
        """The key must come from pair_id, not from stripping _A/_B from task_id."""
        # Even if task_id doesn't follow the _A/_B convention, the key
        # should use the actual pair_id from the manifest.
        key = v2_unit_key_from_metadata("pair_XYZ", "A", None, "some_weird_name")
        assert key == "canonical:pair_XYZ"


# ---------------------------------------------------------------------------
# Unit bucket for sampler tests
# ---------------------------------------------------------------------------


class TestV2UnitBucketForSampler:
    def test_any_core_dominates(self) -> None:
        members = [
            _v2_route_row("pair_a", 4),
            _v2_route_row("pair_b", 8),
        ]
        assert v2_unit_bucket_for_sampler(members) == CORE

    def test_any_core_with_r3_queue_dominates(self) -> None:
        members = [
            _v2_route_row("pair_a", 3),
            _v2_route_row("pair_b", 1),
        ]
        assert v2_unit_bucket_for_sampler(members) == CORE

    def test_any_core_with_s0_diagnostic_dominates(self) -> None:
        members = [
            _v2_route_row("pair_a", 3),
            _v2_route_row("pair_b", 0),
        ]
        assert v2_unit_bucket_for_sampler(members) == CORE

    def test_no_core_easy_canary_dominates(self) -> None:
        members = [
            _v2_route_row("pair_a", 7),
            _v2_route_row("pair_b", 8),
        ]
        assert v2_unit_bucket_for_sampler(members) == EASY_CANARY

    def test_unresolved_unit_is_diagnostic(self) -> None:
        members = [
            _v2_route_row("pair_a", 0),
            _v2_route_row("pair_b", 1),
        ]
        assert v2_unit_bucket_for_sampler(members) == DIAGNOSTIC_QUEUE

    def test_easy_and_s0_routes_to_diagnostic(self) -> None:
        members = [
            _v2_route_row("pair_a", 8),
            _v2_route_row("pair_b", 0),
        ]
        assert v2_unit_bucket_for_sampler(members) == DIAGNOSTIC_QUEUE

    def test_all_easy_canary(self) -> None:
        members = [
            _v2_route_row("pair_a", 7),
            _v2_route_row("pair_b", 8),
        ]
        assert v2_unit_bucket_for_sampler(members) == EASY_CANARY

    def test_empty_unit_raises(self) -> None:
        with pytest.raises(ValueError, match="cannot bucket an empty unit"):
            v2_unit_bucket_for_sampler([])


# ---------------------------------------------------------------------------
# Sidecar loading tests
# ---------------------------------------------------------------------------


class TestSidecarLoadMerge:
    def test_load_t2_sidecar_sha_mismatch(self, tmp_path: Path) -> None:
        rows = [_sidecar_dict("t1", 4)]
        path = _write_sidecar(tmp_path, rows)
        with pytest.raises(SidecarError, match="SHA mismatch"):
            load_t2_sidecar(path, expected_sha="0" * 64)

    def test_load_t7_learnable_filters_to_learnable_only(self, tmp_path: Path) -> None:
        rows = [
            _sidecar_dict("easy-1", 8),
            _sidecar_dict("learn-1", 4),
            _sidecar_dict("hard-1", 0),
        ]
        path = _write_sidecar(tmp_path, rows, "t7.jsonl")
        t7_rows, sha = load_t7_learnable_sidecar(path)
        assert len(t7_rows) == 1
        assert t7_rows[0].task_id == "learn-1"
        assert len(sha) == 64


# ---------------------------------------------------------------------------
# V2 route build / serialize / load tests
# ---------------------------------------------------------------------------


class TestV2Route:
    def test_build_route_preserves_individual_and_routes_pairs_atomically(
        self, tmp_path: Path
    ) -> None:
        t2_rows = [
            _sidecar_dict("pair_a", 4),  # core
            _sidecar_dict("pair_b", 8),  # easy_canary (NOT pulled into core)
            _sidecar_dict("pair_c", 1),  # unresolved R3 evidence
            _sidecar_dict("pair_d", 0),  # raw diagnostic evidence
        ]
        t7_rows = [
            _sidecar_dict("t7-1", 7),  # T7 learnable -> core (not easy_canary)
        ]
        t2_path = _write_sidecar(tmp_path, t2_rows, "t2.jsonl")
        t7_path = _write_sidecar(tmp_path, t7_rows, "t7.jsonl")
        stream1_manifest = _write_manifest(
            tmp_path,
            [
                _manifest_row("pair_a", pair_id="pair_1", pair_side="A"),
                _manifest_row("pair_b", pair_id="pair_1", pair_side="B"),
                _manifest_row("pair_c", pair_id="pair_2", pair_side="A"),
                _manifest_row("pair_d", pair_id="pair_2", pair_side="B"),
            ],
            "stream1.jsonl",
        )
        t7_manifest = _write_manifest(tmp_path, [_manifest_row("t7-1")], "t7_manifest.jsonl")

        route = build_v2_route(
            t2_sidecar_path=t2_path,
            t7_sidecar_path=t7_path,
            t2_expected_sha=None,
            stream1_manifest_path=stream1_manifest,
            t7_manifest_path=t7_manifest,
        )

        # Runtime buckets are atomic by pair.
        assert route.rows["pair_a"].v2_bucket == CORE
        assert route.rows["pair_b"].v2_bucket == CORE
        assert route.rows["pair_c"].v2_bucket == DIAGNOSTIC_QUEUE
        assert route.rows["pair_d"].v2_bucket == DIAGNOSTIC_QUEUE
        # Raw Amendment A1-3 buckets remain auditable.
        assert route.rows["pair_b"].individual_bucket == EASY_CANARY
        assert route.rows["pair_c"].individual_bucket == R3_QUEUE
        assert route.rows["pair_d"].individual_bucket == DIAGNOSTIC_QUEUE
        # T7 learnable always core
        assert route.rows["t7-1"].v2_bucket == CORE
        assert route.rows["t7-1"].source == "t7"

        # Pair metadata from manifest
        assert route.rows["pair_a"].pair_id == "pair_1"
        assert route.rows["pair_a"].pair_side == "A"
        assert route.rows["pair_b"].pair_id == "pair_1"
        assert route.rows["pair_b"].pair_side == "B"

    def test_route_preserves_actual_pass_rate(self, tmp_path: Path) -> None:
        """pass_rate must be the actual probe value, never falsified."""
        t2_rows = [_sidecar_dict("t1", 3, k=8)]  # pass_rate = 3/8 = 0.375
        t7_rows = [_sidecar_dict("t7-1", 5, k=8)]  # pass_rate = 5/8 = 0.625
        t2_path = _write_sidecar(tmp_path, t2_rows, "t2.jsonl")
        t7_path = _write_sidecar(tmp_path, t7_rows, "t7.jsonl")
        stream1_manifest = _write_manifest(tmp_path, [_manifest_row("t1")], "s1.jsonl")
        t7_manifest = _write_manifest(tmp_path, [_manifest_row("t7-1")], "t7m.jsonl")

        route = build_v2_route(
            t2_sidecar_path=t2_path,
            t7_sidecar_path=t7_path,
            t2_expected_sha=None,
            stream1_manifest_path=stream1_manifest,
            t7_manifest_path=t7_manifest,
        )

        assert route.rows["t1"].pass_rate == 0.375
        assert route.rows["t7-1"].pass_rate == 0.625
        assert route.rows["t1"].success_count == 3
        assert route.rows["t7-1"].success_count == 5

    def test_serialize_and_load_roundtrip(self, tmp_path: Path) -> None:
        """v2 route JSONL serialize -> load roundtrip preserves all fields."""
        t2_rows = [
            _sidecar_dict("t1", 4),
            _sidecar_dict("t2", 8),
        ]
        t7_rows = [_sidecar_dict("t7-1", 3)]
        t2_path = _write_sidecar(tmp_path, t2_rows, "t2.jsonl")
        t7_path = _write_sidecar(tmp_path, t7_rows, "t7.jsonl")
        stream1_manifest = _write_manifest(
            tmp_path,
            [
                _manifest_row("t1", pair_id="pair_1", pair_side="A"),
                _manifest_row("t2", pair_id="pair_1", pair_side="B"),
            ],
            "s1.jsonl",
        )
        t7_manifest = _write_manifest(tmp_path, [_manifest_row("t7-1")], "t7m.jsonl")

        route = build_v2_route(
            t2_sidecar_path=t2_path,
            t7_sidecar_path=t7_path,
            t2_expected_sha=None,
            stream1_manifest_path=stream1_manifest,
            t7_manifest_path=t7_manifest,
        )

        route_path = tmp_path / "route.jsonl"
        sha = serialize_v2_route(route, route_path)
        assert len(sha) == 64

        loaded = load_v2_route(route_path)
        assert set(loaded.rows.keys()) == {"t1", "t2", "t7-1"}
        assert loaded.rows["t1"].v2_bucket == CORE
        assert loaded.rows["t2"].v2_bucket == CORE
        assert loaded.rows["t2"].individual_bucket == EASY_CANARY
        assert loaded.rows["t7-1"].v2_bucket == CORE
        assert loaded.rows["t1"].pair_id == "pair_1"
        assert loaded.rows["t1"].pair_side == "A"
        assert loaded.rows["t1"].pass_rate == 0.5
        assert loaded.rows["t7-1"].source == "t7"
        assert loaded.file_hash == sha

    def test_route_rejects_duplicate_task_id(self, tmp_path: Path) -> None:
        t2_rows = [_sidecar_dict("dup-1", 4)]
        t7_rows = [_sidecar_dict("dup-1", 3)]
        t2_path = _write_sidecar(tmp_path, t2_rows, "t2.jsonl")
        t7_path = _write_sidecar(tmp_path, t7_rows, "t7.jsonl")

        with pytest.raises(SidecarError, match="duplicate task_id"):
            build_v2_route(
                t2_sidecar_path=t2_path,
                t7_sidecar_path=t7_path,
                t2_expected_sha=None,
            )


# ---------------------------------------------------------------------------
# Composition table tests
# ---------------------------------------------------------------------------


class TestCompositionTable:
    def test_table_counts_by_task_type_action_bucket(self) -> None:
        route = _make_route(
            [
                _v2_route_row("t1", 4, task_type="loan_repayment_query", expected="Finish"),
                _v2_route_row("t2", 5, task_type="loan_repayment_query", expected="Finish"),
                _v2_route_row("t3", 3, task_type="withdrawal_for_rent", expected="Escalate"),
                _v2_route_row(
                    "t7-1", 4, source="t7", task_type="loan_repayment_query", expected="Escalate"
                ),
            ]
        )
        table = build_composition_table(route)

        assert table.counts[("loan_repayment_query", "Finish", CORE)] == 2
        assert table.counts[("withdrawal_for_rent", "Escalate", CORE)] == 1
        assert table.counts[("loan_repayment_query", "Escalate", CORE)] == 1
        assert table.total_for_bucket(CORE) == 4

    def test_table_uses_individual_buckets(self) -> None:
        """A pair where one side is core and the other is easy should
        have each in its own bucket (individual, not pair-safe)."""
        route = _make_route(
            [
                _v2_route_row("pair_A", 4, expected="Finish"),
                _v2_route_row("pair_B", 8, expected="Escalate"),
            ]
        )
        table = build_composition_table(route)

        assert table.counts[("loan_repayment_query", "Finish", CORE)] == 1
        assert table.counts[("loan_repayment_query", "Escalate", EASY_CANARY)] == 1
        assert table.total_for_bucket(CORE) == 1
        assert table.total_for_bucket(EASY_CANARY) == 1


# ---------------------------------------------------------------------------
# Binomial expected drop tests
# ---------------------------------------------------------------------------


class TestExpectedDrop:
    def test_all_fail_for_s2(self) -> None:
        """s=2, k=8: P(all-fail) = (6/8)^8 = 0.75^8."""
        route = _make_route([_v2_route_row("t1", 2)])
        drop = compute_expected_drop(route, k=8)
        assert drop.core_count == 1
        expected_p = (6 / 8) ** 8
        assert abs(float(drop.bucket_components[CORE]["expected_all_fail"]) - expected_p) < 1e-9

    def test_all_fail_for_s6(self) -> None:
        """s=6, k=8: P(all-fail) = (2/8)^8 = 0.25^8."""
        route = _make_route([_v2_route_row("t1", 6)])
        drop = compute_expected_drop(route, k=8)
        expected_p = (2 / 8) ** 8
        assert abs(float(drop.bucket_components[CORE]["expected_all_fail"]) - expected_p) < 1e-9

    def test_all_pass_for_s6(self) -> None:
        """s=6, k=8: P(all-pass) = (6/8)^8 = 0.75^8."""
        route = _make_route([_v2_route_row("t1", 6)])
        drop = compute_expected_drop(route, k=8)
        expected_p = (6 / 8) ** 8
        assert abs(float(drop.bucket_components[CORE]["expected_all_pass"]) - expected_p) < 1e-9

    def test_mixed_core_tasks(self) -> None:
        route = _make_route(
            [
                _v2_route_row("t1", 2),
                _v2_route_row("t2", 4),
                _v2_route_row("t3", 6),
            ]
        )
        drop = compute_expected_drop(route, k=8)
        assert drop.core_count == 3
        expected = ((6 / 8) ** 8 + (4 / 8) ** 8 + (2 / 8) ** 8) / 3
        assert abs(float(drop.bucket_components[CORE]["expected_all_fail"]) - expected) < 1e-9

    def test_non_core_excluded_from_drop(self) -> None:
        route = _make_route(
            [
                _v2_route_row("t1", 4),  # core
                _v2_route_row("t2", 8),  # easy_canary
                _v2_route_row("t3", 0),  # curriculum
                _v2_route_row("t4", 1),  # r3_queue
            ]
        )
        drop = compute_expected_drop(route, k=8)
        assert drop.core_count == 1

    def test_empty_core_zero_drop(self) -> None:
        route = _make_route([_v2_route_row("t1", 8)])
        drop = compute_expected_drop(route, k=8)
        assert drop.core_count == 0
        assert drop.expected_all_fail == 0.0

    def test_t7_learnable_included_in_core_drop(self) -> None:
        """T7 learnable with s=7 should be in core and contribute to drop."""
        route = _make_route(
            [
                _v2_route_row("t7-1", 7, source="t7"),  # T7 -> core
                _v2_route_row("t2-1", 4),  # T2 -> core
            ]
        )
        drop = compute_expected_drop(route, k=8)
        assert drop.core_count == 2
        # T7 s=7: P(all-fail) = (1/8)^8, T2 s=4: P(all-fail) = (4/8)^8
        expected = ((1 / 8) ** 8 + (4 / 8) ** 8) / 2
        assert abs(float(drop.bucket_components[CORE]["expected_all_fail"]) - expected) < 1e-9


# ---------------------------------------------------------------------------
# Stratified weights tests
# ---------------------------------------------------------------------------


class TestStratifiedWeights:
    def test_weights_proportional_to_core_count(self) -> None:
        route = _make_route(
            [
                _v2_route_row("t1", 4, task_type="loan_repayment_query", expected="Finish"),
                _v2_route_row("t2", 5, task_type="loan_repayment_query", expected="Finish"),
                _v2_route_row("t3", 3, task_type="withdrawal_for_rent", expected="Escalate"),
                _v2_route_row("t4", 8, task_type="loan_repayment_query", expected="Finish"),
            ]
        )
        weights = compute_stratified_weights(route)
        assert weights.total == 4
        assert abs(weights.weights[("loan_repayment_query", "Finish")] - 3 / 4) < 1e-9
        assert abs(weights.weights[("withdrawal_for_rent", "Escalate")] - 1 / 4) < 1e-9

    def test_weights_include_t7_core(self) -> None:
        route = _make_route(
            [
                _v2_route_row("t2-1", 4, task_type="loan_repayment_query", expected="Finish"),
                _v2_route_row(
                    "t7-1", 7, source="t7", task_type="withdrawal_for_rent", expected="Escalate"
                ),
            ]
        )
        weights = compute_stratified_weights(route)
        assert weights.total == 2
        assert abs(weights.weights[("loan_repayment_query", "Finish")] - 0.5) < 1e-9
        assert abs(weights.weights[("withdrawal_for_rent", "Escalate")] - 0.5) < 1e-9


# ---------------------------------------------------------------------------
# Pass-rate metadata tests
# ---------------------------------------------------------------------------


class TestPassRates:
    def test_collect_pass_rates_all_tasks(self) -> None:
        route = _make_route(
            [
                _v2_route_row("t2-1", 4, source="t2"),
                _v2_route_row("t7-1", 3, source="t7"),
            ]
        )
        rates = collect_pass_rates(route)
        assert len(rates) == 2
        assert rates["t2-1"] == 4 / 8
        assert rates["t7-1"] == 3 / 8

    def test_pass_rate_map_alias(self) -> None:
        route = _make_route([_v2_route_row("t1", 5)])
        assert v2_pass_rate_map(route) == collect_pass_rates(route)


# ---------------------------------------------------------------------------
# Report generation and reproducibility tests
# ---------------------------------------------------------------------------


class TestReport:
    def test_report_contains_sha_and_no_b1(self, tmp_path: Path) -> None:
        t2_rows = [_sidecar_dict("t1", 4), _sidecar_dict("t2", 8)]
        t7_rows = [_sidecar_dict("t7-1", 3)]
        t2_path = _write_sidecar(tmp_path, t2_rows, "t2.jsonl")
        t7_path = _write_sidecar(tmp_path, t7_rows, "t7.jsonl")
        s1_manifest = _write_manifest(
            tmp_path, [_manifest_row("t1"), _manifest_row("t2")], "s1.jsonl"
        )
        t7_manifest = _write_manifest(tmp_path, [_manifest_row("t7-1")], "t7m.jsonl")

        comp = build_v2_pool_composition(
            t2_sidecar_path=t2_path,
            t7_sidecar_path=t7_path,
            t2_expected_sha=None,
            stream1_manifest_path=s1_manifest,
            t7_manifest_path=t7_manifest,
        )
        report = v2_composition_report(comp)
        assert "report_sha256" not in report
        assert report["no_b1_result_used"] is True
        assert report["pool_version"].startswith("learnability-v2-")
        assert len(report["inputs"]["t2_sidecar_sha256"]) == 64
        assert len(report["inputs"]["t7_sidecar_sha256"]) == 64

    def test_report_expected_drop_passes_threshold(self, tmp_path: Path) -> None:
        t2_rows = [_sidecar_dict(f"t2-{i}", 4) for i in range(10)]
        t7_rows = [_sidecar_dict(f"t7-{i}", 3) for i in range(5)]
        t2_path = _write_sidecar(tmp_path, t2_rows, "t2.jsonl")
        t7_path = _write_sidecar(tmp_path, t7_rows, "t7.jsonl")
        s1_manifest = _write_manifest(
            tmp_path, [_manifest_row(f"t2-{i}") for i in range(10)], "s1.jsonl"
        )
        t7_manifest = _write_manifest(
            tmp_path, [_manifest_row(f"t7-{i}") for i in range(5)], "t7m.jsonl"
        )

        comp = build_v2_pool_composition(
            t2_sidecar_path=t2_path,
            t7_sidecar_path=t7_path,
            t2_expected_sha=None,
            stream1_manifest_path=s1_manifest,
            t7_manifest_path=t7_manifest,
        )
        report = v2_composition_report(comp)
        assert report["expected_drop"]["all_fail_passes"] is True
        assert report["expected_drop"]["expected_all_fail"] <= 0.06

    def test_report_reproducible_hash(self, tmp_path: Path) -> None:
        t2_rows = [_sidecar_dict("t1", 4), _sidecar_dict("t2", 8)]
        t7_rows = [_sidecar_dict("t7-1", 3)]
        t2_path = _write_sidecar(tmp_path, t2_rows, "t2.jsonl")
        t7_path = _write_sidecar(tmp_path, t7_rows, "t7.jsonl")
        s1_manifest = _write_manifest(
            tmp_path, [_manifest_row("t1"), _manifest_row("t2")], "s1.jsonl"
        )
        t7_manifest = _write_manifest(tmp_path, [_manifest_row("t7-1")], "t7m.jsonl")

        comp1 = build_v2_pool_composition(
            t2_sidecar_path=t2_path,
            t7_sidecar_path=t7_path,
            t2_expected_sha=None,
            stream1_manifest_path=s1_manifest,
            t7_manifest_path=t7_manifest,
        )
        comp2 = build_v2_pool_composition(
            t2_sidecar_path=t2_path,
            t7_sidecar_path=t7_path,
            t2_expected_sha=None,
            stream1_manifest_path=s1_manifest,
            t7_manifest_path=t7_manifest,
        )
        report1 = v2_composition_report(comp1)
        report2 = v2_composition_report(comp2)
        assert report1 == report2
        assert comp1.report_hash == comp2.report_hash

    def test_report_composition_table_present(self, tmp_path: Path) -> None:
        t2_rows = [
            _sidecar_dict("t1", 4, task_type="loan_repayment_query", expected="Finish"),
            _sidecar_dict("t2", 8, task_type="loan_repayment_query", expected="Finish"),
        ]
        t7_rows = [
            _sidecar_dict("t7-1", 3, task_type="withdrawal_for_rent", expected="Escalate"),
        ]
        t2_path = _write_sidecar(tmp_path, t2_rows, "t2.jsonl")
        t7_path = _write_sidecar(tmp_path, t7_rows, "t7.jsonl")
        s1_manifest = _write_manifest(
            tmp_path, [_manifest_row("t1"), _manifest_row("t2")], "s1.jsonl"
        )
        t7_manifest = _write_manifest(tmp_path, [_manifest_row("t7-1")], "t7m.jsonl")

        comp = build_v2_pool_composition(
            t2_sidecar_path=t2_path,
            t7_sidecar_path=t7_path,
            t2_expected_sha=None,
            stream1_manifest_path=s1_manifest,
            t7_manifest_path=t7_manifest,
        )
        report = v2_composition_report(comp)
        assert len(report["runtime_composition_table"]) > 0
        entry = report["runtime_composition_table"][0]
        assert "task_type" in entry
        assert "expected_terminal_action" in entry
        assert "bucket" in entry
        assert "count" in entry

    def test_report_task_lists_present(self, tmp_path: Path) -> None:
        t2_rows = [
            _sidecar_dict("t1", 4),
            _sidecar_dict("t2", 1),  # r3_queue
            _sidecar_dict("t3", 8),  # easy_canary
            _sidecar_dict("t4", 0),  # diagnostic
        ]
        t7_rows = [_sidecar_dict("t7-1", 3)]
        t2_path = _write_sidecar(tmp_path, t2_rows, "t2.jsonl")
        t7_path = _write_sidecar(tmp_path, t7_rows, "t7.jsonl")
        s1_manifest = _write_manifest(
            tmp_path, [_manifest_row(r["task_id"]) for r in t2_rows], "s1.jsonl"
        )
        t7_manifest = _write_manifest(tmp_path, [_manifest_row("t7-1")], "t7m.jsonl")

        comp = build_v2_pool_composition(
            t2_sidecar_path=t2_path,
            t7_sidecar_path=t7_path,
            t2_expected_sha=None,
            stream1_manifest_path=s1_manifest,
            t7_manifest_path=t7_manifest,
        )
        report = v2_composition_report(comp)
        assert report["task_lists"]["r3_queue_count"] == 1
        assert "t2" in report["task_lists"]["r3_queue_task_ids"]
        assert report["task_lists"]["core_count"] == 2  # t1 + t7-1
        assert report["task_lists"]["easy_canary_count"] == 1
        assert report["task_lists"]["curriculum_count"] == 0
        assert report["task_lists"]["diagnostic_queue_count"] == 2
        assert report["task_lists"]["diagnostic_queue_task_ids"] == ["t2", "t4"]


# ---------------------------------------------------------------------------
# Runtime loader tests (build_v2_learnability_pool)
# ---------------------------------------------------------------------------


class TestV2LearnabilityPool:
    def test_pool_excludes_unresolved_diagnostic_evidence(self) -> None:
        """Raw s=0/s=1 evidence must not enter normal-K runtime training."""
        route = _make_route(
            [
                _v2_route_row("core-1", 4),
                _v2_route_row("canary-1", 8),
                _v2_route_row("r3-1", 1),
                _v2_route_row("curr-1", 0),
            ]
        )
        scenarios = [_scenario(tid) for tid in ["core-1", "canary-1", "r3-1", "curr-1"]]
        pool = build_v2_learnability_pool(scenarios, route)

        all_ids = {s.task_id for s in pool.all_scenarios}
        assert "core-1" in all_ids
        assert "canary-1" in all_ids
        assert "curr-1" not in all_ids
        assert "r3-1" not in all_ids

    def test_pool_bucket_assignment(self) -> None:
        route = _make_route(
            [
                _v2_route_row("core-1", 4),
                _v2_route_row("canary-1", 8),
                _v2_route_row("curr-1", 0),
            ]
        )
        scenarios = [_scenario(tid) for tid in ["core-1", "canary-1", "curr-1"]]
        pool = build_v2_learnability_pool(scenarios, route)

        assert len(pool.learnable) == 1
        assert len(pool.easy_canary) == 1
        assert len(pool.curriculum_bridge) == 0
        assert pool.learnable[0].task_id == "core-1"
        assert pool.easy_canary[0].task_id == "canary-1"
        assert {scenario.task_id for scenario in pool.all_scenarios} == {"core-1", "canary-1"}

    def test_pool_preserves_pass_rate_via_route(self) -> None:
        """The route's pass_rate values are accessible and not falsified."""
        route = _make_route(
            [
                _v2_route_row("t1", 3),  # pass_rate = 3/8
                _v2_route_row("t7-1", 5, source="t7"),  # pass_rate = 5/8
            ]
        )
        rates = v2_pass_rate_map(route)
        assert rates["t1"] == 3 / 8
        assert rates["t7-1"] == 5 / 8

    def test_pool_bucket_by_unit_key_uses_actual_metadata(self) -> None:
        """bucket_by_unit_key uses actual pair_id metadata, not task-id suffix."""
        route = _make_route(
            [
                _v2_route_row("pair_A", 4, pair_id="pair_1", pair_side="A"),
                _v2_route_row("pair_B", 8, pair_id="pair_1", pair_side="B"),
            ]
        )
        scenarios = [
            _scenario("pair_A", pair_id="pair_1", pair_side="A"),
            _scenario("pair_B", pair_id="pair_1", pair_side="B"),
        ]
        pool = build_v2_learnability_pool(scenarios, route)

        # Both members of the pair should be in the pool
        assert len(pool.all_scenarios) == 2
        # The unit key should be "canonical:pair_1" (actual metadata)
        assert "canonical:pair_1" in pool.bucket_by_unit_key
        # The unit bucket is CORE (highest priority among pool members)
        assert pool.bucket_by_unit_key["canonical:pair_1"] == V1_LEARNABLE

    def test_pool_missing_task_skipped(self) -> None:
        """Scenarios not in the v2 route are silently skipped."""
        route = _make_route([_v2_route_row("t1", 4)])
        scenarios = [_scenario("t1"), _scenario("not-in-route")]
        pool = build_v2_learnability_pool(scenarios, route)
        assert len(pool.all_scenarios) == 1
        assert pool.all_scenarios[0].task_id == "t1"

    def test_pool_observed_counts(self) -> None:
        route = _make_route(
            [_v2_route_row(f"core-{i}", 4) for i in range(5)]
            + [_v2_route_row(f"canary-{i}", 8) for i in range(3)]
            + [_v2_route_row(f"curr-{i}", 0) for i in range(2)]
        )
        scenarios = [
            _scenario(tid)
            for tid in [f"core-{i}" for i in range(5)]
            + [f"canary-{i}" for i in range(3)]
            + [f"curr-{i}" for i in range(2)]
        ]
        pool = build_v2_learnability_pool(scenarios, route)

        assert pool.observed_counts[V1_LEARNABLE] == 5
        assert pool.observed_counts[V1_EASY] == 3
        assert pool.observed_counts[V1_CURRICULUM_BRIDGE] == 0
        assert pool.pool_version == "learnability-v2-test"


# ---------------------------------------------------------------------------
# Integration test with real frozen artifacts
# ---------------------------------------------------------------------------


_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_T2_SIDECAR = (
    _REPO_ROOT / "phase6/runs/t2_full_pool_probe_20260714_195755/learnability_sidecar_merged.jsonl"
)
_T7_SIDECAR = (
    _REPO_ROOT
    / "phase6/runs/s3_control/cuda-t7-hard-probe/evidence/merged/learnability_sidecar.jsonl"
)
_T7_MANIFEST = (
    _REPO_ROOT
    / "phase6/runs/s3_control/cuda-t7-hard-probe/evidence/classification/training_manifest.jsonl"
)
_STREAM1_MANIFEST = (
    _REPO_ROOT / "phase3/datasets/stream1_v1.0/splits/train/agent_sft_train.manifest.jsonl"
)
_ARTIFACT_DIR = _REPO_ROOT / "phase6/artifacts/learnability_v2"
_R3_SIDECAR = _ARTIFACT_DIR / "r3_overlay_sidecar.jsonl"

_INTEGRATION_AVAILABLE = all(
    p.exists() for p in [_T2_SIDECAR, _T7_SIDECAR, _T7_MANIFEST, _STREAM1_MANIFEST]
)


@pytest.mark.skipif(not _INTEGRATION_AVAILABLE, reason="frozen artifacts not found")
class TestIntegrationFrozenArtifacts:
    """Integration tests using the real frozen pre-B1 T2 sidecar and T7 evidence."""

    def test_t2_sidecar_sha_matches_frozen(self) -> None:
        t2_sidecar, t2_hash = load_t2_sidecar(_T2_SIDECAR, expected_sha=FROZEN_T2_SIDECAR_SHA)
        assert t2_hash == FROZEN_T2_SIDECAR_SHA
        assert len(t2_sidecar.rows) == 2585

    def test_t7_learnable_count_is_207(self) -> None:
        t7_rows, _ = load_t7_learnable_sidecar(_T7_SIDECAR)
        assert len(t7_rows) == 207

    def test_v2_pool_core_count_after_pair_atomicity(self) -> None:
        comp = build_v2_pool_composition(
            t2_sidecar_path=_T2_SIDECAR,
            t7_sidecar_path=_T7_SIDECAR,
            stream1_manifest_path=_STREAM1_MANIFEST,
            t7_manifest_path=_T7_MANIFEST,
        )
        assert comp.bucket_counts[CORE] == 827

    def test_v2_pool_r3_queue_count_is_exactly_35(self) -> None:
        """The execution queue preserves all 35 raw s=1 tasks."""
        comp = build_v2_pool_composition(
            t2_sidecar_path=_T2_SIDECAR,
            t7_sidecar_path=_T7_SIDECAR,
            stream1_manifest_path=_STREAM1_MANIFEST,
            t7_manifest_path=_T7_MANIFEST,
        )
        assert comp.bucket_counts[R3_QUEUE] == 0
        assert len(comp.r3_queue_task_ids) == 35

    def test_v2_pool_easy_canary_count(self) -> None:
        """Pair-unit routing pulls mixed core/easy units into core."""
        comp = build_v2_pool_composition(
            t2_sidecar_path=_T2_SIDECAR,
            t7_sidecar_path=_T7_SIDECAR,
            stream1_manifest_path=_STREAM1_MANIFEST,
            t7_manifest_path=_T7_MANIFEST,
        )
        assert comp.bucket_counts[EASY_CANARY] == 1915

    def test_v2_pool_diagnostic_count_and_empty_runtime_curriculum(self) -> None:
        """Unresolved s=0/s=1 evidence is diagnostic-only at R2."""
        comp = build_v2_pool_composition(
            t2_sidecar_path=_T2_SIDECAR,
            t7_sidecar_path=_T7_SIDECAR,
            stream1_manifest_path=_STREAM1_MANIFEST,
            t7_manifest_path=_T7_MANIFEST,
        )
        assert comp.bucket_counts[CURRICULUM] == 0
        assert comp.bucket_counts[DIAGNOSTIC_QUEUE] == 50
        assert len(comp.curriculum_task_ids) == 0
        assert len(comp.diagnostic_queue_task_ids) == 50

    def test_v2_pool_total_matches_t2_plus_t7(self) -> None:
        comp = build_v2_pool_composition(
            t2_sidecar_path=_T2_SIDECAR,
            t7_sidecar_path=_T7_SIDECAR,
            stream1_manifest_path=_STREAM1_MANIFEST,
            t7_manifest_path=_T7_MANIFEST,
        )
        total = sum(comp.bucket_counts.values())
        assert total == 2585 + 207  # T2 + T7 = 2792

    def test_report_distinguishes_individual_and_runtime_bucket_counts(self) -> None:
        comp = build_v2_pool_composition(
            t2_sidecar_path=_T2_SIDECAR,
            t7_sidecar_path=_T7_SIDECAR,
            stream1_manifest_path=_STREAM1_MANIFEST,
            t7_manifest_path=_T7_MANIFEST,
        )
        report = v2_composition_report(comp)
        assert report["raw_bucket_counts"] == {
            CORE: 799,
            CURRICULUM: 0,
            DIAGNOSTIC_QUEUE: 15,
            EASY_CANARY: 1943,
            R3_QUEUE: 35,
        }
        assert report["runtime_bucket_counts"] == comp.bucket_counts

    def test_expected_all_fail_drop_passes_unchanged_frozen_gate(self) -> None:
        comp = build_v2_pool_composition(
            t2_sidecar_path=_T2_SIDECAR,
            t7_sidecar_path=_T7_SIDECAR,
            stream1_manifest_path=_STREAM1_MANIFEST,
            t7_manifest_path=_T7_MANIFEST,
        )
        assert comp.expected_drop.expected_all_fail == pytest.approx(0.00984663317600886)
        assert comp.expected_drop.fractions == pytest.approx((0.875, 0.125, 0.0))
        assert comp.expected_drop.selection_counts == {
            CORE: 105,
            EASY_CANARY: 15,
            CURRICULUM: 0,
        }
        assert comp.expected_drop.seed == 20260609
        assert comp.expected_drop.gate_passes is True
        report = v2_composition_report(comp)
        assert report["expected_drop"]["all_fail_passes"] is True
        assert report["expected_drop"]["blocker"] is None

    def test_stratified_weights_sum_to_one(self) -> None:
        comp = build_v2_pool_composition(
            t2_sidecar_path=_T2_SIDECAR,
            t7_sidecar_path=_T7_SIDECAR,
            stream1_manifest_path=_STREAM1_MANIFEST,
            t7_manifest_path=_T7_MANIFEST,
        )
        total_weight = sum(comp.stratified_weights.weights.values())
        assert abs(total_weight - 1.0) < 1e-9

    def test_pass_rate_count_is_2792(self) -> None:
        """Pass_rate preserved for every task (2585 T2 + 207 T7 = 2792)."""
        comp = build_v2_pool_composition(
            t2_sidecar_path=_T2_SIDECAR,
            t7_sidecar_path=_T7_SIDECAR,
            stream1_manifest_path=_STREAM1_MANIFEST,
            t7_manifest_path=_T7_MANIFEST,
        )
        assert len(comp.pass_rates) == 2792

    def test_t7_pass_rates_preserved(self) -> None:
        """T7 pass_rates are the actual probe values, not falsified."""
        comp = build_v2_pool_composition(
            t2_sidecar_path=_T2_SIDECAR,
            t7_sidecar_path=_T7_SIDECAR,
            stream1_manifest_path=_STREAM1_MANIFEST,
            t7_manifest_path=_T7_MANIFEST,
        )
        t7_rates = {
            tid: rate
            for tid, rate in comp.pass_rates.items()
            if comp.route.rows[tid].source == "t7"
        }
        assert len(t7_rates) == 207
        # All T7 pass_rates should match actual success_count / k
        for tid, rate in t7_rates.items():
            row = comp.route.rows[tid]
            assert abs(rate - row.success_count / row.k) < 1e-9

    def test_report_declares_no_b1_result(self) -> None:
        comp = build_v2_pool_composition(
            t2_sidecar_path=_T2_SIDECAR,
            t7_sidecar_path=_T7_SIDECAR,
            stream1_manifest_path=_STREAM1_MANIFEST,
            t7_manifest_path=_T7_MANIFEST,
        )
        report = v2_composition_report(comp)
        assert report["no_b1_result_used"] is True
        assert "B1" not in json.dumps(report["evidence_sources"])

    def test_pool_version_uses_frozen_t2_sha(self) -> None:
        comp = build_v2_pool_composition(
            t2_sidecar_path=_T2_SIDECAR,
            t7_sidecar_path=_T7_SIDECAR,
            stream1_manifest_path=_STREAM1_MANIFEST,
            t7_manifest_path=_T7_MANIFEST,
        )
        assert comp.route.pool_version == "learnability-v2-6dcd1ed7"

    def test_pair_metadata_from_actual_manifests(self) -> None:
        """Pair metadata comes from Stream1/T7 manifests, not task-id suffix guesses."""
        comp = build_v2_pool_composition(
            t2_sidecar_path=_T2_SIDECAR,
            t7_sidecar_path=_T7_SIDECAR,
            stream1_manifest_path=_STREAM1_MANIFEST,
            t7_manifest_path=_T7_MANIFEST,
        )
        # Find a T2 task with pair_id
        pair_tasks = [
            row
            for row in comp.route.rows.values()
            if row.pair_id is not None and row.source == "t2"
        ]
        assert len(pair_tasks) > 0
        # Verify the pair_id is the actual manifest value (e.g., "pair_BD-C1-004")
        # not a task-id suffix guess (e.g., "BD-C1-004")
        for row in pair_tasks:
            pair_id = row.pair_id
            assert pair_id is not None
            assert pair_id.startswith("pair_"), (
                f"pair_id should be from manifest (pair_...), got {pair_id!r}"
            )

    def test_pair_units_have_one_runtime_bucket(self) -> None:
        comp = build_v2_pool_composition(
            t2_sidecar_path=_T2_SIDECAR,
            t7_sidecar_path=_T7_SIDECAR,
            stream1_manifest_path=_STREAM1_MANIFEST,
            t7_manifest_path=_T7_MANIFEST,
        )
        units: dict[str, set[str]] = {}
        for row in comp.route.rows.values():
            unit = v2_unit_key_from_metadata(
                row.pair_id, row.pair_side, row.naturalization_of, row.task_id
            )
            units.setdefault(unit, set()).add(row.v2_bucket)
            if row.source == "t2":
                assert row.individual_bucket == v2_bucket_for_success_count(
                    row.success_count, row.k
                )
        assert all(len(buckets) == 1 for buckets in units.values())

    def test_v2_route_serialize_load_roundtrip(self, tmp_path: Path) -> None:
        """Route serialize -> load preserves all data on real artifacts."""
        comp = build_v2_pool_composition(
            t2_sidecar_path=_T2_SIDECAR,
            t7_sidecar_path=_T7_SIDECAR,
            stream1_manifest_path=_STREAM1_MANIFEST,
            t7_manifest_path=_T7_MANIFEST,
        )
        route_path = tmp_path / "route.jsonl"
        sha = serialize_v2_route(comp.route, route_path)
        loaded = load_v2_route(route_path)

        assert len(loaded.rows) == 2792
        assert loaded.file_hash == sha
        assert loaded.pool_version == comp.route.pool_version
        assert loaded.t2_sidecar_sha == comp.route.t2_sidecar_sha
        assert loaded.t7_sidecar_sha == comp.route.t7_sidecar_sha
        # Spot-check a few rows
        for tid in comp.route.rows:
            assert loaded.rows[tid].v2_bucket == comp.route.rows[tid].v2_bucket
            assert loaded.rows[tid].pass_rate == comp.route.rows[tid].pass_rate
            assert loaded.rows[tid].success_count == comp.route.rows[tid].success_count

    def test_runtime_pool_loads_all_207_t7_task_definitions(self, tmp_path: Path) -> None:
        comp = build_v2_pool_composition(
            t2_sidecar_path=_T2_SIDECAR,
            t7_sidecar_path=_T7_SIDECAR,
            stream1_manifest_path=_STREAM1_MANIFEST,
            t7_manifest_path=_T7_MANIFEST,
        )
        route_path = tmp_path / "route.jsonl"
        serialize_v2_route(comp.route, route_path)
        route, pool = phase6_train_grpo._load_v2_learnability_pool_or_fallback(
            phase6_train_grpo.GRPOTrainConfig(
                learnability_pool_enabled=True,
                learnability_v2_route_path=route_path,
            )
        )
        assert route is not None
        assert pool is not None
        runtime_ids = {scenario.task_id for scenario in pool.all_scenarios}
        t7_ids = {row.task_id for row in route.rows.values() if row.source == "t7"}
        assert len(t7_ids) == 207
        assert t7_ids <= runtime_ids

    def test_checked_in_artifacts_preserve_route_queue_report_and_checksums(self) -> None:
        comp = build_v2_pool_composition(
            t2_sidecar_path=_T2_SIDECAR,
            t7_sidecar_path=_T7_SIDECAR,
            stream1_manifest_path=_STREAM1_MANIFEST,
            t7_manifest_path=_T7_MANIFEST,
            r3_sidecar_path=_R3_SIDECAR,
        )
        checksums = json.loads((_ARTIFACT_DIR / "checksums.json").read_text(encoding="utf-8"))
        for filename, expected_sha in checksums.items():
            content = (_ARTIFACT_DIR / filename).read_bytes()
            assert hashlib.sha256(content).hexdigest() == expected_sha

        route = load_v2_route(_ARTIFACT_DIR / "learnability_v2_route.jsonl")
        assert route.bucket_counts() == comp.bucket_counts
        expected_report = v2_composition_report(comp)
        for key in (
            "t2_sidecar_path",
            "t7_sidecar_path",
            "stream1_manifest_path",
            "t7_manifest_path",
            "r3_sidecar_path",
        ):
            value = expected_report["inputs"][key]
            if value is not None:
                expected_report["inputs"][key] = str(Path(value).relative_to(_REPO_ROOT))
        expected_report["r3_overlay"]["sidecar_path"] = expected_report["inputs"]["r3_sidecar_path"]
        assert (
            json.loads(
                (_ARTIFACT_DIR / "learnability_v2_composition_report.json").read_text(
                    encoding="utf-8"
                )
            )
            == expected_report
        )
        assert [
            json.loads(line)["task_id"]
            for line in (_ARTIFACT_DIR / "r3_queue.jsonl").read_text(encoding="utf-8").splitlines()
        ] == comp.r3_queue_task_ids
        assert len(comp.r3_queue_task_ids) == 35
        assert (_ARTIFACT_DIR / "curriculum_task_list.jsonl").read_text(
            encoding="utf-8"
        ).splitlines() == []
        assert [
            json.loads(line)["task_id"]
            for line in (_ARTIFACT_DIR / "diagnostic_queue.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ] == comp.diagnostic_queue_task_ids
        raw_s0_rows = [
            json.loads(line)
            for line in (_ARTIFACT_DIR / "raw_s0_evidence.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        assert [row["task_id"] for row in raw_s0_rows] == comp.raw_s0_task_ids
        assert len(raw_s0_rows) == 15
        assert next(row for row in raw_s0_rows if row["task_id"] == "BD-N2-007_A") == {
            "final_runtime_bucket": CORE,
            "individual_bucket": DIAGNOSTIC_QUEUE,
            "k": 8,
            "pass_rate": 0.0,
            "success_count": 0,
            "task_id": "BD-N2-007_A",
        }
        contract = json.loads((_ARTIFACT_DIR / "r3_cuda_contract.json").read_text(encoding="utf-8"))
        assert contract["evaluator"]["expected_output_sidecar"] == LEARNABILITY_SIDECAR_FILE
        assert contract["evaluator"]["fixed_cli_args"]["--pass-criterion"] == "strict_success"
        assert set(contract["packaged_stream1"]["files"]) == set(STREAM1_FILES.values())
        corpus = load_stream1_task_corpus(
            _ARTIFACT_DIR / contract["evaluator"]["stream1_dir"],
            set(comp.r3_queue_task_ids),
        )
        assert set(corpus) == set(comp.r3_queue_task_ids)
        assert sum(info["count"] for info in contract["packaged_stream1"]["files"].values()) == 35


class TestR3OverlayContract:
    def test_expected_drop_uses_effective_probability_with_runtime_group_k(self) -> None:
        one_of_sixteen = replace(
            _v2_route_row("r3-one", 2),
            r3_k=16,
            r3_success_count=1,
            r3_pass_rate=1 / 16,
        )
        zero_of_sixteen = replace(
            _v2_route_row("r3-zero", 2),
            r3_k=16,
            r3_success_count=0,
            r3_pass_rate=0.0,
            individual_bucket=DIAGNOSTIC_QUEUE,
        )
        drop = compute_expected_drop(_make_route([one_of_sixteen, zero_of_sixteen]))
        per_task = {row["task_id"]: row for row in drop.per_task}
        assert per_task["r3-one"]["effective_k"] == 16
        assert per_task["r3-one"]["runtime_group_k"] == 8
        assert per_task["r3-one"]["p_all_fail"] == pytest.approx((15 / 16) ** 8)
        assert per_task["r3-one"]["p_all_pass"] == pytest.approx((1 / 16) ** 8)
        assert per_task["r3-zero"]["p_all_fail"] == 1.0
        assert per_task["r3-zero"]["p_all_pass"] == 0.0

    @pytest.mark.parametrize(
        ("parameter", "invalid_value"),
        [
            ("agent_temperature", 0.0),
            ("agent_top_p", 0.1),
            ("agent_max_tokens", 1),
            ("simulator_temperature", 0.0),
            ("simulator_top_p", 0.1),
            ("simulator_max_tokens", 1),
            ("max_turns", 1),
            ("rollouts_per_task", 8),
        ],
    )
    def test_rejects_each_sampling_contract_mismatch(
        self, tmp_path: Path, parameter: str, invalid_value: float | int
    ) -> None:
        source_rows = {
            f"r3-{index:02d}": _v2_route_row(f"r3-{index:02d}", 1) for index in range(35)
        }
        rows = [_r3_sidecar_row(row, 1) for row in source_rows.values()]
        rows[0]["sampling_params"] = {**R3_SAMPLING_PARAMS, parameter: invalid_value}
        sidecar = _write_sidecar(tmp_path, rows)
        with pytest.raises(SidecarError, match="sampling_params"):
            load_r3_overlay_sidecar(sidecar, source_rows)

    def test_validates_exact_sources_and_contract(self, tmp_path: Path) -> None:
        source_rows = {
            f"r3-{index:02d}": _v2_route_row(f"r3-{index:02d}", 1) for index in range(35)
        }
        sidecar = _write_sidecar(
            tmp_path,
            [_r3_sidecar_row(row, 1) for row in source_rows.values()],
            "r3.jsonl",
        )
        results, sha = load_r3_overlay_sidecar(sidecar, source_rows)
        assert len(results) == 35
        assert sha == hashlib.sha256(sidecar.read_bytes()).hexdigest()

        valid_rows = [_r3_sidecar_row(row, 1) for row in source_rows.values()]
        missing = _write_sidecar(tmp_path, valid_rows[:-1], "missing-r3.jsonl")
        with pytest.raises(SidecarError, match="exactly match"):
            load_r3_overlay_sidecar(missing, source_rows)
        duplicate = _write_sidecar(tmp_path, [*valid_rows, valid_rows[0]], "duplicate-r3.jsonl")
        with pytest.raises(SidecarError, match="duplicate"):
            load_r3_overlay_sidecar(duplicate, source_rows)
        extra_rows = [*valid_rows[:-1], {**valid_rows[-1], "task_id": "unexpected-r3"}]
        extra = _write_sidecar(tmp_path, extra_rows, "extra-r3.jsonl")
        with pytest.raises(SidecarError, match="unexpected"):
            load_r3_overlay_sidecar(extra, source_rows)

    def test_overlay_preserves_raw_r3_sources_and_serializes_lineage(self, tmp_path: Path) -> None:
        base = build_v2_pool_composition(
            _T2_SIDECAR,
            _T7_SIDECAR,
            stream1_manifest_path=_STREAM1_MANIFEST,
            t7_manifest_path=_T7_MANIFEST,
        )
        sidecar = _write_sidecar(
            tmp_path,
            [
                _r3_sidecar_row(base.route.rows[task_id], index % 2)
                for index, task_id in enumerate(base.r3_queue_task_ids)
            ],
            "r3.jsonl",
        )
        overlaid = build_v2_pool_composition(
            _T2_SIDECAR,
            _T7_SIDECAR,
            stream1_manifest_path=_STREAM1_MANIFEST,
            t7_manifest_path=_T7_MANIFEST,
            r3_sidecar_path=sidecar,
        )
        assert overlaid.r3_queue_task_ids == base.r3_queue_task_ids
        assert overlaid.route.r3_sidecar_sha == hashlib.sha256(sidecar.read_bytes()).hexdigest()
        assert overlaid.route.r3_outcome_counts == {CORE: 17, DIAGNOSTIC_QUEUE: 18}
        sample = overlaid.route.rows[base.r3_queue_task_ids[0]]
        assert (sample.k, sample.success_count, sample.r3_k) == (8, 1, 16)
        route_path = tmp_path / "overlaid-route.jsonl"
        serialize_v2_route(overlaid.route, route_path)
        loaded = load_v2_route(route_path)
        assert loaded.r3_source_task_ids == tuple(base.r3_queue_task_ids)
        assert loaded.r3_sidecar_sha == overlaid.route.r3_sidecar_sha
        one_id = base.r3_queue_task_ids[1]
        zero_id = base.r3_queue_task_ids[0]
        assert loaded.rows[one_id].effective_probe_evidence == (16, 1, 1 / 16)
        assert loaded.rows[zero_id].effective_probe_evidence == (16, 0, 0.0)
        assert collect_pass_rates(loaded)[one_id] == 1 / 16
        selected = [_scenario(one_id), _scenario(zero_id)]
        assert selected_v2_probe_pass_rate_mean(selected, loaded) == 1 / 32
        audit = selected_v2_audit_rows(selected, loaded, step=1)
        assert [(row["effective_probe_k"], row["probe_pass_rate"]) for row in audit] == [
            (16, 1 / 16),
            (16, 0.0),
        ]
        assert (
            compute_expected_drop(loaded).expected_all_fail
            != compute_expected_drop(base.route).expected_all_fail
        )

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("r3_k", 8),
            ("r3_success_count", 17),
            ("r3_pass_rate", 0.5),
        ],
    )
    def test_loaded_route_rejects_corrupt_r3_row(
        self, tmp_path: Path, field: str, value: int | float
    ) -> None:
        route = _overlaid_route(tmp_path)
        route_path = tmp_path / "route.jsonl"
        serialize_v2_route(route, route_path)
        records = [json.loads(line) for line in route_path.read_text(encoding="utf-8").splitlines()]
        records[1][field] = value
        route_path.write_text(
            "\n".join(json.dumps(record, sort_keys=True) for record in records) + "\n"
        )
        with pytest.raises(SidecarError):
            load_v2_route(route_path)

    def test_loaded_route_rejects_corrupt_r3_metadata(self, tmp_path: Path) -> None:
        route = _overlaid_route(tmp_path)
        route_path = tmp_path / "route.jsonl"
        serialize_v2_route(route, route_path)
        records = [json.loads(line) for line in route_path.read_text(encoding="utf-8").splitlines()]
        records[0]["_meta"]["r3_source_task_ids"].append("duplicate")
        records[0]["_meta"]["r3_source_task_ids"][1] = records[0]["_meta"]["r3_source_task_ids"][0]
        route_path.write_text(
            "\n".join(json.dumps(record, sort_keys=True) for record in records) + "\n"
        )
        with pytest.raises(SidecarError, match="35 unique"):
            load_v2_route(route_path)


def _overlaid_route(tmp_path: Path) -> V2Route:
    base = build_v2_pool_composition(
        _T2_SIDECAR,
        _T7_SIDECAR,
        stream1_manifest_path=_STREAM1_MANIFEST,
        t7_manifest_path=_T7_MANIFEST,
    )
    sidecar = _write_sidecar(
        tmp_path,
        [_r3_sidecar_row(base.route.rows[task_id], 1) for task_id in base.r3_queue_task_ids],
        "complete-r3.jsonl",
    )
    return build_v2_pool_composition(
        _T2_SIDECAR,
        _T7_SIDECAR,
        stream1_manifest_path=_STREAM1_MANIFEST,
        t7_manifest_path=_T7_MANIFEST,
        r3_sidecar_path=sidecar,
    ).route
