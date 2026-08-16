"""CPU-only unit tests for the P5-T4 Phase E3 adapter (resume 0200 → 300)."""

from __future__ import annotations

from pathlib import Path

import phase6.art.minloop_launcher as minloop
import phase6.art.train_grpo as train_grpo
import phase6.plan030_p5_t4_phase_e3 as phase_e3
import pytest
from phase6.art.scenario_sampler import natural_cyclic_select
from phase6.art.tier0_stability import LRScheduleConfig, compute_learning_rate

FULL_ENV = {
    "REWARD_FORMULA_VERSION": "phase6_reward_v3_terminal_gated_outcome",
    "PHASE6_REWARD_V3_RUNTIME_AUTHORIZATION": phase_e3.T4_PHASE_E3_V3_RUNTIME_TOKEN,
    "REWARD_V3_BINDING_ID": phase_e3.REWARD_BINDING_ID,
    "REWARD_V3_CONFIG_SHA256": phase_e3.REWARD_CONFIG_SHA256,
    "REWARD_V3_FREEZE_SHA256": "",
    "EXACT_CANDIDATE_MANIFEST_SHA256": phase_e3.PHASE_E3_MANIFEST_SHA256,
    "EXACT_CANDIDATE_MANIFEST_PATH": "/tmp/phase_e3_exact_manifest.jsonl",
    "EXACT_MANIFEST_MODE": phase_e3.EXACT_MANIFEST_MODE,
    "EXACT_FORMAL_SCHEDULE_SHA256": phase_e3.PHASE_E3_SCHEDULE_SHA256,
    "EXACT_FORMAL_SCHEDULE_PATH": "phase6/data/plan030_p5_t4_schedule_v1/schedule_groups.jsonl",
}


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> dict:
    out = tmp_path_factory.mktemp("phase_e3_manifest")
    return phase_e3.build_phase_e3_manifest(out)


def test_build_manifest_shape(built: dict) -> None:
    assert built["freeze_id"] == "p5-t4-phase-e3-manifest-v1"
    assert built["first_step"] == 201
    assert built["last_step"] == 300
    assert built["art_train_steps"] == 300
    assert built["total_groups"] == 800
    assert built["total_rollouts"] == 6400
    assert built["manifest_sha256"] == phase_e3.PHASE_E3_MANIFEST_SHA256
    assert built["role_counts"] == {
        "breadth_bridge": 200,
        "finish_anchor": 200,
        "rare_action_core": 400,
    }


def test_build_manifest_deterministic(tmp_path: Path) -> None:
    first = phase_e3.build_phase_e3_manifest(tmp_path / "a")
    second = phase_e3.build_phase_e3_manifest(tmp_path / "b")
    assert first["manifest_sha256"] == second["manifest_sha256"] == phase_e3.PHASE_E3_MANIFEST_SHA256


def test_load_scenarios_cyclic_art_step200_is_schedule_201(built: dict) -> None:
    loaded = phase_e3.load_t4_phase_e3_scenarios(Path(built["manifest_path"]))
    assert len(loaded.scenarios) == 800
    assert loaded.train_steps == 300
    first = natural_cyclic_select(loaded.scenarios, step=200, groups_per_step=8)
    last = natural_cyclic_select(loaded.scenarios, step=299, groups_per_step=8)
    assert first == list(loaded.scenarios[:8])
    assert last == list(loaded.scenarios[-8:])
    # ART step 199 (end of E2) would wrap onto this 800-list; E3 never starts there.
    wrap = natural_cyclic_select(loaded.scenarios, step=199, groups_per_step=8)
    assert wrap == list(loaded.scenarios[-8:])


def test_gate_passes_with_full_env() -> None:
    report = phase_e3.verify_phase_e3_runtime_gate(FULL_ENV)
    assert report["status"] == "PASS"
    assert report["mode"] == "t4_phase_e3"


def test_gate_refuses_e2_token() -> None:
    env = dict(FULL_ENV)
    env["PHASE6_REWARD_V3_RUNTIME_AUTHORIZATION"] = "p5-t4-phase-e2-wave-steps-101-200-v1"
    with pytest.raises(phase_e3.P5T4PhaseE3Error):
        phase_e3.verify_phase_e3_runtime_gate(env)


def test_minloop_gate_t4_e3_surface_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    for key, value in FULL_ENV.items():
        monkeypatch.setenv(key, value)
    binding, binding_id = minloop._assert_v3_runtime_gate()
    assert binding_id == phase_e3.REWARD_BINDING_ID
    assert binding is not None


class _E3Cfg:
    exact_manifest_mode = "t4_phase_e3"
    train_steps = 300
    learning_rate = 1e-5
    lr_schedule = "cosine_decay"
    lr_start = 1e-5
    lr_end = 3e-6


def test_absolute_lr_art_step200_not_local_cosine() -> None:
    lr_cfg = LRScheduleConfig(schedule="cosine_decay", base_lr=1e-5, start_lr=1e-5, end_lr=3e-6)
    legacy = compute_learning_rate(lr_cfg, step=200, train_steps=300)
    absolute = train_grpo._absolute_step_lr(
        _E3Cfg(), lr_config=lr_cfg, step=200, default_lr=legacy
    )
    # Absolute schedule step 201 stays near the absolute cosine position
    # (lr_for_step(201) ~ 7.57e-6), not the local 300-step cosine (~4.73e-6).
    assert absolute > 7.4e-6
    assert absolute != pytest.approx(legacy)


def test_env_block_pins() -> None:
    env = phase_e3.phase_e3_env()
    assert env["TRAIN_STEPS"] == "300"
    assert env["EXACT_MANIFEST_MODE"] == "t4_phase_e3"
    assert env["HANG_DUMP_SECS"] == "0"
    assert env["PHASE6_FUSE_QUALITY_CONSECUTIVE_STEPS"] == "1000000"
    assert env["PHASE6_FUSE_PROBE_ENABLED"] == "1"
    assert env["DEDICATED"] == "1"
    assert env["ART_ROLLOUT_WEIGHTS_MODE"] == "merged"
    assert env["PHASE6_REWARD_V3_RUNTIME_AUTHORIZATION"] == phase_e3.T4_PHASE_E3_V3_RUNTIME_TOKEN
