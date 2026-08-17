"""CPU-only unit tests for the P5-T4 Phase E5 adapter (resume 0400 → 500)."""

from __future__ import annotations

from pathlib import Path

import phase6.art.minloop_launcher as minloop
import phase6.art.train_grpo as train_grpo
import phase6.plan030_p5_t4_phase_e5 as phase_e5
import pytest
from phase6.art.scenario_sampler import natural_cyclic_select
from phase6.art.tier0_stability import LRScheduleConfig, compute_learning_rate

FULL_ENV = {
    "REWARD_FORMULA_VERSION": "phase6_reward_v3_terminal_gated_outcome",
    "PHASE6_REWARD_V3_RUNTIME_AUTHORIZATION": phase_e5.T4_PHASE_E5_V3_RUNTIME_TOKEN,
    "REWARD_V3_BINDING_ID": phase_e5.REWARD_BINDING_ID,
    "REWARD_V3_CONFIG_SHA256": phase_e5.REWARD_CONFIG_SHA256,
    "REWARD_V3_FREEZE_SHA256": "",
    "EXACT_CANDIDATE_MANIFEST_SHA256": phase_e5.PHASE_E5_MANIFEST_SHA256,
    "EXACT_CANDIDATE_MANIFEST_PATH": "/tmp/phase_e5_exact_manifest.jsonl",
    "EXACT_MANIFEST_MODE": phase_e5.EXACT_MANIFEST_MODE,
    "EXACT_FORMAL_SCHEDULE_SHA256": phase_e5.PHASE_E5_SCHEDULE_SHA256,
    "EXACT_FORMAL_SCHEDULE_PATH": "phase6/data/plan030_p5_t4_schedule_v1/schedule_groups.jsonl",
}


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> dict:
    out = tmp_path_factory.mktemp("phase_e5_manifest")
    return phase_e5.build_phase_e5_manifest(out)


def test_build_manifest_shape(built: dict) -> None:
    assert built["freeze_id"] == "p5-t4-phase-e5-manifest-v1"
    assert built["first_step"] == 401
    assert built["last_step"] == 500
    assert built["art_train_steps"] == 500
    assert built["total_groups"] == 800
    assert built["total_rollouts"] == 6400
    assert built["manifest_sha256"] == phase_e5.PHASE_E5_MANIFEST_SHA256
    assert built["role_counts"] == {
        "breadth_bridge": 200,
        "finish_anchor": 200,
        "rare_action_core": 400,
    }


def test_build_manifest_deterministic(tmp_path: Path) -> None:
    first = phase_e5.build_phase_e5_manifest(tmp_path / "a")
    second = phase_e5.build_phase_e5_manifest(tmp_path / "b")
    assert first["manifest_sha256"] == second["manifest_sha256"] == phase_e5.PHASE_E5_MANIFEST_SHA256


def test_load_scenarios_cyclic_art_step400_is_schedule_401(built: dict) -> None:
    loaded = phase_e5.load_t4_phase_e5_scenarios(Path(built["manifest_path"]))
    assert len(loaded.scenarios) == 800
    assert loaded.train_steps == 500
    first = natural_cyclic_select(loaded.scenarios, step=400, groups_per_step=8)
    last = natural_cyclic_select(loaded.scenarios, step=499, groups_per_step=8)
    assert first == list(loaded.scenarios[:8])
    assert last == list(loaded.scenarios[-8:])
    # ART step 399 (end of E4) would wrap onto this 800-list; E5 never starts there.
    wrap = natural_cyclic_select(loaded.scenarios, step=399, groups_per_step=8)
    assert wrap == list(loaded.scenarios[-8:])


def test_gate_passes_with_full_env() -> None:
    report = phase_e5.verify_phase_e5_runtime_gate(FULL_ENV)
    assert report["status"] == "PASS"
    assert report["mode"] == "t4_phase_e5"


def test_gate_refuses_e4_token() -> None:
    env = dict(FULL_ENV)
    env["PHASE6_REWARD_V3_RUNTIME_AUTHORIZATION"] = "p5-t4-phase-e4-wave-steps-301-400-v1"
    with pytest.raises(phase_e5.P5T4PhaseE5Error):
        phase_e5.verify_phase_e5_runtime_gate(env)


def test_minloop_gate_t4_e5_surface_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    for key, value in FULL_ENV.items():
        monkeypatch.setenv(key, value)
    binding, binding_id = minloop._assert_v3_runtime_gate()
    assert binding_id == phase_e5.REWARD_BINDING_ID
    assert binding is not None


class _E5Cfg:
    exact_manifest_mode = "t4_phase_e5"
    train_steps = 500
    learning_rate = 1e-5
    lr_schedule = "cosine_decay"
    lr_start = 1e-5
    lr_end = 3e-6


def test_absolute_lr_art_step400_not_local_cosine_midpoint() -> None:
    lr_cfg = LRScheduleConfig(schedule="cosine_decay", base_lr=1e-5, start_lr=1e-5, end_lr=3e-6)
    # ART step 400 is the FIRST E5 training step. It must map to absolute
    # schedule step 401 (lifetime cosine 1..500), NOT a re-zeroed local wave
    # start (~1e-5) and NOT the lifetime cosine midpoint (~6.49e-6).
    legacy = compute_learning_rate(lr_cfg, step=400, train_steps=500)
    absolute = train_grpo._absolute_step_lr(
        _E5Cfg(), lr_config=lr_cfg, step=400, default_lr=legacy
    )
    assert absolute == pytest.approx(3.6581148968780034e-06)
    # Past the lifetime cosine midpoint; clearly not restarted near 1e-5.
    assert absolute < 6.0e-6
    assert absolute != pytest.approx(compute_learning_rate(lr_cfg, step=250, train_steps=500))
    assert absolute != pytest.approx(1e-5)


def test_env_block_pins() -> None:
    env = phase_e5.phase_e5_env()
    assert env["TRAIN_STEPS"] == "500"
    assert env["EXACT_MANIFEST_MODE"] == "t4_phase_e5"
    assert env["HANG_DUMP_SECS"] == "0"
    assert env["PHASE6_FUSE_QUALITY_CONSECUTIVE_STEPS"] == "1000000"
    assert env["PHASE6_FUSE_PROBE_ENABLED"] == "1"
    assert env["DEDICATED"] == "1"
    assert env["ART_ROLLOUT_WEIGHTS_MODE"] == "merged"
    assert env["PHASE6_REWARD_V3_RUNTIME_AUTHORIZATION"] == phase_e5.T4_PHASE_E5_V3_RUNTIME_TOKEN
