"""CPU-only unit tests for the P5-T4 Phase E1 adapter (100-step wave)."""

from __future__ import annotations

import json
from pathlib import Path

import phase6.art.minloop_launcher as minloop
import phase6.art.train_grpo as train_grpo
import phase6.plan030_p5_t4_phase_e1 as phase_e1
import pytest
from phase6.art.scenario_sampler import natural_cyclic_select
from phase6.art.tier0_stability import LRScheduleConfig, compute_learning_rate
from phase6.plan030_p5_t4_contract import KL_PENALTY_COEF

FULL_ENV = {
    "REWARD_FORMULA_VERSION": "phase6_reward_v3_terminal_gated_outcome",
    "PHASE6_REWARD_V3_RUNTIME_AUTHORIZATION": phase_e1.T4_PHASE_E1_V3_RUNTIME_TOKEN,
    "REWARD_V3_BINDING_ID": phase_e1.REWARD_BINDING_ID,
    "REWARD_V3_CONFIG_SHA256": phase_e1.REWARD_CONFIG_SHA256,
    "REWARD_V3_FREEZE_SHA256": "",
    "EXACT_CANDIDATE_MANIFEST_SHA256": phase_e1.PHASE_E1_MANIFEST_SHA256,
    "EXACT_CANDIDATE_MANIFEST_PATH": "/tmp/phase_e1_exact_manifest.jsonl",
    "EXACT_MANIFEST_MODE": phase_e1.EXACT_MANIFEST_MODE,
    "EXACT_FORMAL_SCHEDULE_SHA256": phase_e1.PHASE_E1_SCHEDULE_SHA256,
    "EXACT_FORMAL_SCHEDULE_PATH": "phase6/data/plan030_p5_t4_schedule_v1/schedule_groups.jsonl",
}


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> dict:
    out = tmp_path_factory.mktemp("phase_e1_manifest")
    return phase_e1.build_phase_e1_manifest(out)


def test_build_manifest_shape(built: dict) -> None:
    assert built["freeze_id"] == "p5-t4-phase-e1-manifest-v1"
    assert built["steps"] == 100
    assert built["groups_per_step"] == 8
    assert built["group_size_k"] == 8
    assert built["total_groups"] == 800
    assert built["total_rollouts"] == 6400
    assert built["manifest_sha256"] == phase_e1.PHASE_E1_MANIFEST_SHA256
    assert built["role_counts"] == {
        "breadth_bridge": 200,
        "finish_anchor": 200,
        "rare_action_core": 400,
    }
    assert built["scientific_wave"] is True


def test_build_manifest_deterministic(tmp_path: Path) -> None:
    first = phase_e1.build_phase_e1_manifest(tmp_path / "a")
    second = phase_e1.build_phase_e1_manifest(tmp_path / "b")
    assert first["manifest_sha256"] == second["manifest_sha256"] == phase_e1.PHASE_E1_MANIFEST_SHA256


def test_load_scenarios_order_and_cyclic(built: dict) -> None:
    loaded = phase_e1.load_t4_phase_e1_scenarios(Path(built["manifest_path"]))
    assert len(loaded.scenarios) == 800
    assert loaded.train_steps == 100
    # Spot-check first/mid/last ART steps map cleanly.
    for step in (0, 49, 99):
        batch = natural_cyclic_select(loaded.scenarios, step=step, groups_per_step=8)
        assert len(batch) == 8
        assert len({s.task_id for s in batch}) == 8


def test_gate_passes_with_full_env() -> None:
    report = phase_e1.verify_phase_e1_runtime_gate(FULL_ENV)
    assert report["status"] == "PASS"
    assert report["mode"] == "t4_phase_e1"


@pytest.mark.parametrize(
    "mutation",
    [
        {"EXACT_MANIFEST_MODE": "t4_phase_d"},
        {"PHASE6_REWARD_V3_RUNTIME_AUTHORIZATION": "p5-t4-phase-d-disposable-10step-v1"},
        {"EXACT_CANDIDATE_MANIFEST_SHA256": "0" * 64},
        {"REWARD_FORMULA_VERSION": "phase5_reward_v1"},
    ],
)
def test_gate_refuses_each_mutation(mutation: dict[str, str]) -> None:
    env = dict(FULL_ENV)
    env.update(mutation)
    with pytest.raises(phase_e1.P5T4PhaseE1Error):
        phase_e1.verify_phase_e1_runtime_gate(env)


def test_minloop_gate_t4_e1_surface_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    for key, value in FULL_ENV.items():
        monkeypatch.setenv(key, value)
    binding, binding_id = minloop._assert_v3_runtime_gate()
    assert binding_id == phase_e1.REWARD_BINDING_ID
    assert binding is not None


def test_minloop_gate_refuses_phase_d_token_on_e1(monkeypatch: pytest.MonkeyPatch) -> None:
    for key, value in FULL_ENV.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv(
        "PHASE6_REWARD_V3_RUNTIME_AUTHORIZATION", "p5-t4-phase-d-disposable-10step-v1"
    )
    with pytest.raises(RuntimeError):
        minloop._assert_v3_runtime_gate()


class _E1Cfg:
    exact_manifest_mode = "t4_phase_e1"
    train_steps = 100
    learning_rate = 1e-5
    lr_schedule = "cosine_decay"
    lr_start = 1e-5
    lr_end = 3e-6


def test_absolute_lr_step100_uses_absolute_schedule() -> None:
    lr_cfg = LRScheduleConfig(schedule="cosine_decay", base_lr=1e-5, start_lr=1e-5, end_lr=3e-6)
    # Local cosine over 100 would hit ~LR_END; absolute schedule step 100 stays near start.
    legacy = compute_learning_rate(lr_cfg, step=99, train_steps=100)
    absolute = train_grpo._absolute_step_lr(
        _E1Cfg(), lr_config=lr_cfg, step=99, default_lr=legacy
    )
    assert absolute == pytest.approx(9.341885103121997e-06)
    assert absolute > 9.3e-6
    assert absolute != pytest.approx(legacy)


def test_env_block_expert_pins() -> None:
    env = phase_e1.phase_e1_env()
    assert env["TRAIN_STEPS"] == "100"
    assert env["GROUPS_PER_STEP"] == "8"
    assert env["GROUP_SIZE_K"] == "8"
    assert env["DEDICATED"] == "1"
    assert env["ART_ROLLOUT_WEIGHTS_MODE"] == "merged"
    assert env["EXACT_MANIFEST_MODE"] == "t4_phase_e1"
    assert env["PHASE6_FUSE_PROBE_ENABLED"] == "1"
    assert env["PHASE6_FUSE_QUALITY_CONSECUTIVE_STEPS"] == "1000000"
    assert env["PHASE6_FUSE_PROBE_TASK_COUNT"] == "60"
    assert env["KL_PENALTY_COEF"] == str(KL_PENALTY_COEF)
    assert env["PHASE6_REWARD_V3_RUNTIME_AUTHORIZATION"] == phase_e1.T4_PHASE_E1_V3_RUNTIME_TOKEN
    assert env["NLI_DEVICE"] == "cpu"
    assert env["VLLM_WORKER_MULTIPROC_METHOD"] == "spawn"


def test_cli_print_env(capsys: pytest.CaptureFixture[str]) -> None:
    assert phase_e1.main(["print-env"]) == 0
    out = capsys.readouterr().out
    assert "export TRAIN_STEPS='100'" in out
    assert "export ART_ROLLOUT_WEIGHTS_MODE='merged'" in out
