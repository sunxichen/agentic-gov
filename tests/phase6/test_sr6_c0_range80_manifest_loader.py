"""CPU tests for SR6 C0 Range-80 exact-manifest loader and dry preflight."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from phase6.sr6_c0_range80_manifest_loader import (
    EXPECTED_ACTIONS,
    EXPECTED_BINDING_ID,
    EXPECTED_CONFIG_SHA256,
    EXPECTED_FREEZE_SHA256,
    EXPECTED_MANIFEST_SHA256,
    Range80LoaderError,
    default_stream1_task_dir,
    dry_preflight,
    load_range80_scenarios,
    plan_exact_exposure,
    read_range80_manifest,
    validate_manifest_population,
)

REPO = Path(__file__).resolve().parents[2]
MANIFEST = (
    REPO
    / "phase6/data/sr5_final_reward_v3_k8_cpu_training_readiness_preflight"
    / "range80_unique_candidate_skeleton.jsonl"
)


def test_manifest_sha_and_population_invariants() -> None:
    rows, digest = read_range80_manifest(MANIFEST)
    assert digest == EXPECTED_MANIFEST_SHA256
    population = validate_manifest_population(rows)
    assert population["actions"] == EXPECTED_ACTIONS
    assert population["abf_account_balance_query_x_finish"] == 0.0
    assert population["monitoring_inclusion"] == 0
    assert all(row["freeze_sha256"] == EXPECTED_FREEZE_SHA256 for row in rows)
    assert all(
        row["reward_v3_identity"]["binding_id"] == EXPECTED_BINDING_ID
        and row["reward_v3_identity"]["config_sha256"] == EXPECTED_CONFIG_SHA256
        for row in rows
    )


def test_dry_preflight_exact_10x8_once_each() -> None:
    stream1 = default_stream1_task_dir()
    report = dry_preflight(manifest_path=MANIFEST, stream1_task_dir=stream1)
    assert report["status"] == "SR6_C0_RANGE80_10STEP_MECHANICAL_DRY_PREFLIGHT_PASS"
    assert report["mechanical"]["train_steps"] == 10
    assert report["mechanical"]["groups_per_step"] == 8
    assert report["mechanical"]["group_size_k"] == 8
    assert report["mechanical"]["unique_group_exposures"] == 80
    assert report["mechanical"]["rollout_trajectories"] == 640
    assert report["mechanical"]["actions"] == EXPECTED_ACTIONS
    assert report["mechanical"]["each_candidate_exact_once"] is True
    assert report["authorization_boundary"]["c0_c15_auto_start"] is False
    assert report["authorization_boundary"]["admission"] is False
    assert report["identity"]["manifest_sha256"] == EXPECTED_MANIFEST_SHA256

    loaded = load_range80_scenarios(manifest_path=MANIFEST, stream1_task_dir=stream1)
    assert len(loaded.scenarios) == 80
    planned = plan_exact_exposure(loaded.scenarios)
    seen = [tid for step in planned for tid in step["selected_task_ids"]]
    assert len(seen) == 80
    assert len(set(seen)) == 80
    assert Counter(action for step in planned for action in step["selected_actions"]) == EXPECTED_ACTIONS


def test_rejects_wrong_mechanical_shape() -> None:
    stream1 = default_stream1_task_dir()
    with pytest.raises(Range80LoaderError):
        dry_preflight(
            manifest_path=MANIFEST,
            stream1_task_dir=stream1,
            train_steps=11,
        )
